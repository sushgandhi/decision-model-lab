import html

DISPLAY_NAMES = {
    "tfidf_linear": "TF-IDF + logistic regression",
    "venn_trained": "Frozen embeddings + trained Venn head",
    "venn_generic": "Venn generic head",
    "knn": "Embedding + k-nearest-neighbor voting",
    "venn_nearest_reference": "Venn NearestReference",
    "jev_zero-shot": "Jev zero-shot",
    "jev_retrieval": "Jev + retrieved training examples",
}


def percentage(value):
    return f"{100 * value:.1f}%" if value is not None else "n/a"


def metric_table(metrics, *, include_latency=True):
    body = ""
    for name, metric in metrics.items():
        low, high = metric["accuracy_ci95"]
        body += (
            f"<tr><td>{html.escape(DISPLAY_NAMES.get(name, name))}</td><td>{metric['n']}</td>"
            f"<td><strong>{percentage(metric['accuracy'])}</strong></td>"
            f"<td>{percentage(low)}–{percentage(high)}</td>"
            f"<td>{metric['macro_f1']:.3f}</td><td>{metric['log_loss']:.3f}</td>"
            f"<td>{metric['ece_10_equal_width_bins']:.3f}</td>"
        )
        if include_latency:
            body += f"<td>{metric['latency_ms_p50']:.2f}</td>"
        body += "</tr>"
    latency_header = "<th>p50 ms*</th>" if include_latency else ""
    return (
        "<div class='scroll'><table><thead><tr><th>Method</th><th>Cases</th><th>Accuracy</th>"
        "<th>95% bootstrap CI</th><th>Macro F1</th><th>Log loss</th><th>ECE</th>"
        + latency_header
        + "</tr></thead><tbody>"
        + body
        + "</tbody></table></div>"
    )


def response_time_table(report, metrics):
    fresh = report.get("fresh_input_timing")
    expected = set(report["test_ids"])
    full_fresh = (
        fresh
        and fresh["n"] == len(expected)
        and len(fresh["test_ids"]) == len(expected)
        and set(fresh["test_ids"]) == expected
    )
    body = ""
    for name, metric in metrics.items():
        if name == "venn_trained":
            p50, p95 = (fresh["p50_ms"], fresh["p95_ms"]) if full_fresh else (None, None)
            scope = (
                f"Warm reader + head ({fresh['device']}); no embedding cache"
                if full_fresh
                else "Fresh-text timing not measured on this complete test set"
            )
        else:
            p50, p95 = metric["latency_ms_p50"], metric["latency_ms_p95"]
            scope = (
                "CPU text vectorization + classifier"
                if name == "tfidf_linear"
                else "Remote API request, including network"
            )
        timing = "".join(
            f"<td>{value:.2f}</td>" if value is not None else "<td>n/a</td>" for value in (p50, p95)
        )
        body += (
            f"<tr><td>{html.escape(DISPLAY_NAMES.get(name, name))}</td>{timing}"
            f"<td>{html.escape(scope)}</td></tr>"
        )
    return (
        "<h3>Response times</h3><div class='scroll'><table><thead><tr><th>Method</th>"
        "<th>Median (p50), ms</th><th>p95, ms</th><th>Measured scope</th></tr></thead>"
        "<tbody>" + body + "</tbody></table></div>"
        "<p class='note'>Single-case observations, not matched-hardware benchmarks. "
        "Local timings exclude model startup and HTTP serving. Jev includes network "
        "and provider processing; retrieval examples were prepared beforehand, so "
        "the retrieval condition excludes local embedding/search time. "
        "p95 means 95% of observed requests finished within that time.</p>"
    )


def full_comparison(report):
    entries = report["jev"]["matched"]
    expected = set(report["test_ids"])
    planned_ids = report["jev"].get("plan", {}).get("test_ids", [])
    if (
        not entries
        or not expected
        or set(planned_ids) != expected
        or len(planned_ids) != len(expected)
    ):
        return ""
    primary = {name: report["metrics"][name] for name in ("tfidf_linear", "venn_trained")}
    if any(metric["n"] != len(expected) for metric in primary.values()):
        return ""
    for condition, entry in entries.items():
        name = f"jev_{condition}"
        if (
            entry["planned_cases"] != len(expected)
            or entry["successful"] != len(expected)
            or entry["attempted"] != len(expected)
            or entry["failed_or_uncertain"]
            or name not in entry["metrics"]
            or entry["metrics"][name]["n"] != len(expected)
        ):
            return ""
        primary[name] = entry["metrics"][name]
    return (
        f"<h2>All approaches: the same {len(expected)} held-out cases</h2>"
        "<p>Three approaches; each Jev condition is shown separately.</p>"
        + metric_table(primary, include_latency=False)
        + response_time_table(report, primary)
    )


def render(report):
    dataset, training = report["dataset"], report["training"]
    cards = (
        f"<article><span>Frozen reader</span><strong>EmbeddingGemma 2</strong><p>270M text parameters; "
        f"768-dimensional Classification vectors</p></article>"
        f"<article><span>Local head</span><strong>{html.escape(training['form'])}</strong>"
        f"<p>{training['seconds']:.2f} seconds fitting; reload verified: "
        f"{training['reload_verified']}</p></article>"
        f"<article><span>Decision API</span><strong>{html.escape(report['jev']['status'])}</strong>"
        f"<p>No API result is inferred or fabricated.</p></article>"
    )
    matched = ""
    for name, entry in report["jev"]["matched"].items():
        matched += (
            f"<h3>Jev {html.escape(name)} — identical successful test IDs</h3>"
            f"<p>Planned {entry['planned_cases']}; attempted {entry['attempted']}; "
            f"successful {entry['successful']}; failed/uncertain {entry['failed_or_uncertain']}. "
            "Successful-only scores must be read with these completion counts.</p>"
        )
        matched += (
            metric_table(entry["metrics"])
            if entry["metrics"]
            else "<p>No scored API responses.</p>"
        )
        if entry["paired"]:
            pair = entry["paired"]
            low, high = pair["paired_group_bootstrap_ci95"]
            matched += (
                f"<p>Venn trained minus Jev accuracy: "
                f"{100 * pair['accuracy_delta_first_minus_second']:+.1f} percentage points; "
                f"paired 95% CI [{100 * low:+.1f}, {100 * high:+.1f}].</p>"
            )
    if not matched:
        matched = "<p>Prepare and explicitly execute a bounded public-data Jev run to populate this section.</p>"
    risks = ""
    for name, metric in report["metrics"].items():
        risks += f"<h3>{html.escape(DISPLAY_NAMES.get(name, name))}</h3><div class='scroll'><table><tr><th>Threshold</th><th>Coverage</th><th>Accuracy on answered</th></tr>"
        for point in metric["risk_coverage"]:
            risks += (
                f"<tr><td>{point['threshold']}</td><td>{percentage(point['coverage'])}</td>"
                f"<td>{percentage(point['accuracy_on_answered'])}</td></tr>"
            )
        risks += "</table></div>"
    limitations = "".join(f"<li>{html.escape(item)}</li>" for item in report["limitations"])
    scopes = "".join(
        f"<li><b>{html.escape(DISPLAY_NAMES.get(name, name))}:</b> {html.escape(scope)}</li>"
        for name, scope in report["timing_scope"].items()
    )
    source_url = html.escape(dataset["source"].get("source_url", ""), quote=True)
    source = (
        f"<a href='{source_url}'>Official archive provenance</a>"
        if source_url
        else "Private local data"
    )
    fresh = report.get("fresh_input_timing")
    fresh_section = (
        f"<p class='note'><b>Fresh-text check:</b> {fresh['n']} single-case requests on "
        f"{html.escape(fresh['device'])}, p50 {fresh['p50_ms']:.1f} ms, "
        f"p95 {fresh['p95_ms']:.1f} ms. Reader load {fresh['reader_load_seconds']:.2f} s is "
        f"separate. {html.escape(fresh['scope'])}.</p>"
        if fresh
        else "<p>No fresh-text serving benchmark was requested for this report.</p>"
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Venn Lab — {html.escape(dataset["name"])}</title>
<style>
:root{{color-scheme:dark;font:16px/1.6 system-ui;background:#0b1220;color:#e3eaf5}}
body{{max-width:1180px;margin:auto;padding:36px 22px}}h1{{font-size:clamp(2rem,5vw,3.8rem);line-height:1.12}}
h2{{margin-top:42px}}a{{color:#70d9cb}}.tag{{color:#70d9cb;text-transform:uppercase;letter-spacing:.14em}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:18px}}
article{{background:#152238;border:1px solid #2d435e;border-radius:12px;padding:22px}}article span{{display:block;color:#a6bad1}}
article strong{{font-size:1.4rem}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;margin:16px 0}}
th,td{{padding:12px;text-align:left;border-bottom:1px solid #2d435e;white-space:nowrap}}th{{color:#9fc4e5}}
.note{{border-left:4px solid #e6b968;padding:12px 20px;background:#1a2535}}small{{color:#a6bad1}}
details{{margin:20px 0}}code{{overflow-wrap:anywhere}}@media print{{:root{{color-scheme:light;background:white;color:black}}article,.note{{background:white}}}}
</style></head><body>
<p class="tag">Local-first · train · export · compare</p>
<h1>Venn: what does learning from your archive buy?</h1>
<p>{html.escape(dataset["name"])}. Narrative-only product classification with chronological train/calibration/test splits.
{source}. No response fields, company metadata, or query labels enter model inputs.</p>
<div class="cards">{cards}</div>
{full_comparison(report)}
<h2>Full held-out local comparison</h2>{metric_table(report["metrics"])}
<p class="note"><b>*Not an end-to-end latency race:</b> Venn and kNN timings consume cached vectors.
Fresh text also pays reader cost. Jev includes the network. A small head is not a free text reader.</p>
<h2>Venn versus the decision API</h2>{matched}
{fresh_section}
<p>Archive-trained Venn and retrieval-assisted Jev have access to the same permitted training archive,
but use it differently. Zero-shot Jev is a separate condition. This is not a claim of architecture-only superiority.</p>
<details><summary>Timing definitions and embedding work</summary><ul>{scopes}</ul>
<p>Embedding pass: {report["embedding"]["telemetry"]["wall_seconds_including_load"]:.2f} s for
{report["embedding"]["telemetry"]["rows"]} rows plus question/options; includes cache misses and model load.
Cache hits: {report["embedding"]["telemetry"]["cache_hits"]}.</p></details>
<details><summary>Risk / coverage curves — descriptive, not threshold tuning</summary>{risks}</details>
<h2>Interpretation boundaries</h2><ul>{limitations}</ul>
<p><small>Dataset SHA256: <code>{dataset["rows_sha256"]}</code><br>
Venn revision: <code>{training["venn_commit"]}</code><br>
Machine-readable metrics and per-case predictions are saved beside this report. No raw narratives are embedded here.</small></p>
</body></html>"""
