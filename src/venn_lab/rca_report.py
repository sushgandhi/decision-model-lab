import html
from pathlib import Path

import numpy as np

from .jev import latest_events
from .rca_data import load_prepared
from .storage import fingerprint, read_json, read_jsonl, write_json, write_jsonl

NAMES = {
    "venn": "Trained Venn candidate head",
    "trees": "Numeric features + boosted trees",
    "gpt": "GPT zero-shot",
    "jev": "Jev zero-shot",
    "decision": "Azure Decision-1.1 zero-shot",
}


def score(test, gold, predictions):
    expected = {c["id"] for c in test}
    if not set(predictions) <= expected:
        raise ValueError("Predictions contain non-test incidents")
    completed = {k: v for k, v in predictions.items() if v.get("status", "ok") == "ok"}
    for identifier, prediction in completed.items():
        case = next(c for c in test if c["id"] == identifier)
        if prediction["component"] not in {c["component"] for c in case["candidates"]}:
            raise ValueError("Prediction names an invalid candidate")
    component = np.asarray(
        [
            completed[i]["component"] == gold[i]["component"] if i in completed else False
            for i in sorted(expected)
        ]
    )
    fault = np.asarray(
        [
            completed[i]["fault"] == gold[i]["fault"] if i in completed else False
            for i in sorted(expected)
        ]
    )
    joint = component & fault
    rng = np.random.default_rng(42)
    samples = np.mean(joint[rng.integers(0, len(joint), size=(1000, len(joint)))], axis=1)
    times = [p["latency_seconds"] * 1000 for p in completed.values()]
    return {
        "status": "pending" if len(predictions) < len(expected) else "complete",
        "n": len(expected),
        "attempted": len(predictions),
        "successful": len(completed),
        "failed_or_uncertain": len(predictions) - len(completed),
        "missing": len(expected) - len(predictions),
        "component_correct": int(component.sum()),
        "fault_correct": int(fault.sum()),
        "joint_correct": int(joint.sum()),
        "component_accuracy": float(component.mean()),
        "fault_accuracy": float(fault.mean()),
        "joint_accuracy": float(joint.mean()),
        "joint_ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "latency_ms_p50": float(np.median(times)) if times else None,
        "latency_ms_p95": float(np.quantile(times, 0.95)) if times else None,
        "test_ids": sorted(expected),
    }


def evaluate(data, modeling, api, output, *, gpt_api=None, decision_api=None):
    manifest, cases, gold = load_prepared(data)
    test = [c for c in cases if c["split"] == "test"]
    modeling, output = Path(modeling), Path(output)
    model_info = read_json(modeling / "modeling.json")
    if model_info["prepared_sha256"] != fingerprint(manifest):
        raise ValueError("Local results belong to a different experiment")
    methods = {"venn": {}, "trees": {}}
    for row in read_jsonl(modeling / "local-predictions.jsonl"):
        for name, prediction in row["methods"].items():
            if row["id"] in methods[name]:
                raise ValueError("Duplicate local prediction")
            methods[name][row["id"]] = prediction
    execution = {"providers": {}, "runs": {}}
    sources = {"gpt": gpt_api or api, "jev": api}
    if decision_api is not None:
        sources["decision"] = decision_api
    for provider, source in sources.items():
        if source is None:
            continue
        source = Path(source)
        plan = read_json(source / "plan.json")
        if plan["prepared_sha256"] != fingerprint(manifest) or set(plan["test_ids"]) != {
            c["id"] for c in test
        }:
            raise ValueError("API run uses different data or test IDs")
        requests = list(read_jsonl(source / "requests.jsonl"))
        if fingerprint(requests) != plan["request_fingerprint"]:
            raise ValueError("API request plan changed")
        expected = {r["key"]: r for r in requests}
        events = latest_events(source / "results.jsonl")
        for event in events.values():
            item = expected.get(event.get("request_key", event["key"]))
            if item is None or any(event[k] != item[k] for k in ("id", "provider")):
                raise ValueError("Journal contains results from another plan")
        selected = {e["id"]: e for e in events.values() if e["provider"] == provider}
        resolved = sorted({e["resolved_model"] for e in selected.values() if e["status"] == "ok"})
        if provider in ("gpt", "decision") and len(resolved) > 1:
            raise ValueError(f"{provider.upper()} run mixes resolved models; use one model cohort")
        methods[provider] = selected
        provider_events = [e for e in events.values() if e["provider"] == provider]
        execution["providers"][provider] = {
            "resolved_models": resolved,
            "directory": str(source),
            "backend": plan.get(f"{provider}_backend"),
            "attempted_including_uncertain": len(provider_events),
            "successful": sum(e["status"] == "ok" for e in provider_events),
            "usage": {
                key: sum(e.get("usage", {}).get(key, 0) for e in provider_events)
                for key in ("input_tokens", "output_tokens")
            },
        }
        if (source / "execution.json").exists():
            execution["runs"][str(source)] = read_json(source / "execution.json")
    metrics = {name: score(test, gold, predictions) for name, predictions in methods.items()}
    report = {
        "dataset": manifest,
        "modeling": model_info,
        "execution": execution,
        "metrics": metrics,
        "cost": {
            "usd_consumed": None,
            "basis": "Recorded attempts and provider-reported tokens, not a billing invoice. No verified dollar cost is available. Usage can be missing for failed/interrupted calls. Local compute is not costed.",
        },
        "scoring": "All test incidents; failed/uncertain predictions count as wrong. Incomplete runs are pending, not ranked; their JSON accuracy values are full-denominator lower bounds, not completed benchmark results. Timings cover successful calls only.",
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "metrics.json", report)
    write_jsonl(
        output / "predictions.jsonl",
        [
            {
                "id": c["id"],
                "gold": gold[c["id"]],
                "methods": {name: values.get(c["id"]) for name, values in methods.items()},
            }
            for c in test
        ],
    )
    body = ""
    for name, m in metrics.items():
        resolved = (execution or {}).get("providers", {}).get(name, {}).get("resolved_models", [])
        display_name = NAMES[name] + (f" ({', '.join(resolved)})" if resolved else "")
        p50 = f"{m['latency_ms_p50']:.2f}" if m["latency_ms_p50"] is not None else "n/a"
        p95 = f"{m['latency_ms_p95']:.2f}" if m["latency_ms_p95"] is not None else "n/a"
        accuracies = (
            "<td>pending</td>" * 3
            if m["status"] == "pending"
            else (
                f"<td>{m['component_accuracy']:.1%}</td><td>{m['fault_accuracy']:.1%}</td>"
                f"<td>{m['joint_accuracy']:.1%}</td>"
            )
        )
        body += (
            f"<tr><td>{html.escape(display_name)}</td><td>{m['successful']}/{m['n']}</td>"
            f"<td>{m['failed_or_uncertain']}</td><td>{m['missing']}</td>"
            f"{accuracies}<td>{p50}</td><td>{p95}</td></tr>"
        )
    usage_rows = "".join(
        f"<tr><td>{html.escape(NAMES[name])}</td>"
        f"<td>{values['attempted_including_uncertain']}</td><td>{values['successful']}</td>"
        f"<td>{values['usage']['input_tokens']:,}</td>"
        f"<td>{values['usage']['output_tokens']:,}</td><td>not measured</td></tr>"
        for name, values in execution["providers"].items()
    )
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>RCAEval fixed-evidence comparison</title><style>
body{{font:16px/1.6 system-ui;max-width:1200px;margin:40px auto;padding:20px}}
table{{border-collapse:collapse}}td,th{{padding:12px;border-bottom:1px solid #999;text-align:left}}
</style><h1>RCAEval: component + fault diagnosis</h1>
<p>Same {len(test)} held-out incidents. Training/calibration: Online Boutique and Sock Shop;
test: {html.escape(manifest["config"]["test_system"])}. No tools or retrieved demonstrations.</p>
<table><tr><th>Method</th><th>Completed</th><th>Failed / uncertain</th><th>Unattempted</th>
<th>Component</th><th>Fault family</th>
<th>Both correct</th><th>Median ms</th><th>p95 ms</th></tr>{body}</table>
<p>{html.escape(report["scoring"])}</p>
<h2>Usage and cost accounting</h2>
<table><tr><th>Selected hosted run</th><th>Attempts</th><th>Successful calls</th>
<th>Input tokens</th><th>Output tokens</th><th>USD consumed</th></tr>{usage_rows}</table>
<p>{html.escape(report["cost"]["basis"])}</p>
<p>These counts cover only the selected run for each provider, not discarded pilots,
earlier experiments or other account activity. Account-credit observations and historical
RCA usage are documented separately in the project README's cost section.</p>
<h2>Interpretation boundaries</h2>
<ul><li>{html.escape(manifest["timing"])}</li><li>{html.escape(manifest["scope"])}</li>
<li>{html.escape(manifest["split_caveat"])}</li>
<li>Candidate rows are not independent incidents. Train/test systems are disjoint.</li>
<li>All incidents contain one known-family fault. No healthy/OOD or abstention test is included;
not_root rejects a candidate, not the complete incident.</li>
<li>Incident-bootstrap intervals may be optimistic for repeated fault/service configurations.</li>
<li>Service IDs are anonymized. The trained head scores candidates, not fixed service labels.</li>
<li>Numeric summaries are lossy; this evaluates decisions conditional on the extractor, not unrestricted RCA.</li>
<li>Delay and packet loss can be observationally ambiguous in these summaries.</li>
<li>Local latency begins at prepared evidence, excludes startup and telemetry preparation;
Venn includes fresh embedding of every candidate. API latency includes network/provider processing,
but excludes client rate-limit pacing waits. Azure request wall time also includes
per-request Entra token acquisition overhead.</li>
<li>No remediation, recovery or online detection is tested. Public-data pretraining exposure is unknown.</li>
<li>Tree class balancing and Venn regularization/temperature differ; this is a pipeline comparison.</li></ul>
<p>Prepared data fingerprint: <code>{fingerprint(manifest)}</code></p></html>"""
    (output / "report.html").write_text(page, encoding="utf-8")
    return report
