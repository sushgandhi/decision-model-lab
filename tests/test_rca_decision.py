import io
import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from venn_lab import cli, rca_api
from venn_lab.jev import append_event
from venn_lab.rca_api import DECISION_SCOPE, execute, plan, requests_for, validate
from venn_lab.rca_data import REPOSITORY, REVISION, TASK, evidence, load_prepared
from venn_lab.rca_report import evaluate
from venn_lab.storage import (
    file_digest,
    fingerprint,
    read_jsonl,
    write_json,
    write_jsonl,
)

AZURE = "https://fixture.openai.azure.com/openai/v1"


@pytest.fixture
def decision_data(tmp_path):
    root = tmp_path / "prepared"
    root.mkdir()
    cases, gold = [], []
    for identifier, split in (
        ("train", "train"),
        ("cal", "calibration"),
        ("a", "test"),
        ("b", "test"),
    ):
        candidates, mapping = evidence(
            {"time": list(range(10)), "private_cpu": [1] * 5 + [4] * 5, "other_cpu": [1] * 10},
            None,
            anchor=5,
            baseline_seconds=5,
            observation_seconds=4,
            namespace=identifier,
        )
        cases.append({"id": identifier, "split": split, "system": "tt", "candidates": candidates})
        gold.append({"id": identifier, "component": mapping["private"], "fault": "cpu"})
    write_jsonl(root / "cases.jsonl", cases)
    write_jsonl(root / "answers.jsonl", gold)
    write_json(root / "source-lock.json", {})
    write_json(
        root / "manifest.json",
        {
            "format": "rcaeval-fixed-evidence-v1",
            "privacy": "public",
            "source": {"kind": "pinned_rcaeval", "repository": REPOSITORY, "revision": REVISION},
            "instructions": TASK,
            "timing": "Authored timing",
            "scope": "Authored evidence",
            "split_caveat": "Authored split",
            "config": {
                "test_system": "tt",
                "openai_model": "authored-gpt",
                "reasoning_effort": "high",
                "max_output_tokens": 100,
                "jev_model": "authored-jev",
                "seed": 42,
            },
            "checksums": {
                name: file_digest(root / name)
                for name in ("cases.jsonl", "answers.jsonl", "source-lock.json")
            },
        },
    )
    return root


def native_plan(data, output, **options):
    return plan(data, output, azure_endpoint=AZURE, decision_model="Decision-1.1", **options)


def response(provider, request):
    if provider == "gpt":
        answer = {
            key: value["enum"][0]
            for key, value in request["text"]["format"]["schema"]["properties"].items()
        }
        return {
            "status": "completed",
            "model": "authored-gpt-v1",
            "usage": {"input_tokens": 17, "output_tokens": 3},
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": json.dumps(answer)}],
                }
            ],
        }
    return {
        "model": "microsoft-decision-1.1" if provider == "decision" else "authored-jev-v1",
        "usage": {"input_tokens": 17, "output_tokens": 0},
        "answers": {
            name: {
                "type": "choice",
                "choice": next(iter(question["criteria"])),
                "probabilities": {
                    label: float(i == 0) for i, label in enumerate(question["criteria"])
                },
            }
            for name, question in request["questions"].items()
        },
    }


def test_native_plan_reuses_exact_jev_evidence_and_preserves_identity(decision_data, tmp_path):
    output = tmp_path / "decision"
    metadata = native_plan(decision_data, output)
    manifest, cases, _ = load_prepared(decision_data)
    cases = {case["id"]: case for case in cases}
    requests = list(read_jsonl(output / "requests.jsonl"))
    assert metadata["planned_requests"] == 2
    assert "gpt_backend" not in metadata
    assert metadata["decision_backend"] == {
        "type": "azure_entra",
        "endpoint": "https://fixture.openai.azure.com/providers/microsoft/v1/systemone",
        "scope": DECISION_SCOPE,
    }
    for item in requests:
        expected = requests_for(cases[item["id"]], manifest)["jev"] | {"model": "Decision-1.1"}
        assert item["provider"] == "decision" and item["request"] == expected
        assert set(item["request"]) == {"model", "state", "questions"}
        assert "private" not in json.dumps(item)
        assert item["key"] == fingerprint(
            [item["id"], "decision", expected, metadata["decision_backend"]]
        )
    assert native_plan(decision_data, output) == metadata
    with pytest.raises(ValueError, match="differs"):
        plan(decision_data, output, azure_endpoint=AZURE, decision_model="different-deployment")


@pytest.mark.parametrize(
    "change",
    [
        {"azure_endpoint": None},
        {"gpt_model": "gpt"},
        {"reasoning_effort": "omit"},
        {"max_output_tokens": 32},
    ],
)
def test_decision_rejects_missing_endpoint_and_gpt_options(decision_data, tmp_path, change):
    options = {"azure_endpoint": AZURE, "decision_model": "Decision-1.1"} | change
    with pytest.raises(ValueError, match="no GPT-specific options"):
        plan(decision_data, tmp_path / "invalid", **options)
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("provider", ["gpt", "decision"])
def test_azure_entra_transport_uses_provider_scope_without_keys(
    decision_data, tmp_path, monkeypatch, provider
):
    output = tmp_path / provider
    if provider == "decision":
        native_plan(decision_data, output)
        scope, endpoint = DECISION_SCOPE, rca_api.azure_decision_endpoint(AZURE)
    else:
        plan(decision_data, output, azure_endpoint=AZURE, gpt_model="authored-gpt-deployment")
        scope, endpoint = rca_api.AZURE_SCOPE, rca_api.azure_response_endpoint(AZURE)
    scopes, closed, calls = [], [], []

    @contextmanager
    def credential():
        def token(scope):
            scopes.append(scope)
            return SimpleNamespace(token="authored-token-never-save")

        try:
            yield SimpleNamespace(get_token=token)
        finally:
            closed.append(True)

    def send(request, timeout):
        calls.append(request.full_url)
        assert request.get_header("Authorization") == "Bearer authored-token-never-save"
        assert timeout == 600
        return io.BytesIO(json.dumps(response(provider, json.loads(request.data))).encode())

    monkeypatch.setattr(rca_api, "entra_credential", credential)
    monkeypatch.setattr(rca_api, "load_api_key", lambda *a: pytest.fail("API key read"))
    monkeypatch.setattr(
        rca_api, "load_api_key_from_environment", lambda: pytest.fail("GPT key read")
    )

    def opener(handler):
        assert isinstance(handler, rca_api.NoRedirect)
        return SimpleNamespace(open=send)

    monkeypatch.setattr(rca_api.urllib.request, "build_opener", opener)
    result = execute(output, max_requests=1, allow_public_api=True, providers=(provider,))
    assert result["successful"] == 1 and scopes == [scope, scope]
    assert calls == [endpoint] and closed == [True]
    assert result["providers"][provider]["attempted"] == 1
    assert result["providers"]["jev"]["attempted"] == 0
    expected_model = "microsoft-decision-1.1" if provider == "decision" else "authored-gpt-v1"
    assert result["providers"][provider]["resolved_models"] == [expected_model]
    assert "authored-token" not in (output / "results.jsonl").read_text()
    monkeypatch.setattr(
        rca_api, "entra_credential", lambda: pytest.fail("Budgeted resume acquired credentials")
    )
    assert (
        execute(output, max_requests=1, allow_public_api=True, providers=(provider,))["successful"]
        == 1
    )


def test_native_budget_and_resume_never_replay_uncertain_requests(decision_data, tmp_path):
    output = tmp_path / "decision"
    native_plan(decision_data, output)
    item = next(read_jsonl(output / "requests.jsonl"))
    append_event(
        output / "results.jsonl",
        {key: item[key] for key in ("key", "id", "provider")} | {"status": "started"},
    )
    calls = []

    def send(provider, body):
        calls.append(body)
        return response(provider, body)

    for cap in (1, 2, 2, 3):
        result = execute(
            output,
            max_requests=cap,
            allow_public_api=True,
            providers=("decision",),
            retry_rate_limits=True,
            transport=send,
        )
    assert len(calls) == 1 and result["attempted_including_uncertain"] == 2
    assert result["successful"] == result["failed_or_uncertain"] == 1


@pytest.mark.parametrize("bad", ["missing-label", "negative", "nan", "wrong-choice"])
def test_native_responses_require_valid_choice_probabilities(decision_data, tmp_path, bad):
    output = tmp_path / "decision"
    native_plan(decision_data, output)
    item = next(read_jsonl(output / "requests.jsonl"))
    payload = response("decision", item["request"])
    answer = payload["answers"]["fault"]
    labels = list(answer["probabilities"])
    if bad == "missing-label":
        del answer["probabilities"][labels[-1]]
    elif bad == "negative":
        answer["probabilities"][labels[0]] = -1
    elif bad == "nan":
        answer["probabilities"][labels[0]] = float("nan")
    else:
        answer["choice"] = labels[1]
    with pytest.raises(ValueError):
        validate(payload, item)


def test_combined_report_keeps_native_cohort_usage_latency_and_pending_status(
    decision_data, tmp_path
):
    manifest, cases, gold = load_prepared(decision_data)
    modeling = tmp_path / "models"
    modeling.mkdir()
    write_json(modeling / "modeling.json", {"prepared_sha256": fingerprint(manifest)})
    write_jsonl(
        modeling / "local-predictions.jsonl",
        [
            {
                "id": case["id"],
                "methods": {
                    name: gold[case["id"]] | {"latency_seconds": 0.1} for name in ("venn", "trees")
                },
            }
            for case in cases
            if case["split"] == "test"
        ],
    )
    original, gpt, decision = (tmp_path / name for name in ("original", "gpt", "decision"))
    plan(decision_data, original)
    execute(original, max_requests=2, allow_public_api=True, providers=("jev",), transport=response)
    plan(decision_data, gpt, azure_endpoint=AZURE, gpt_model="authored-gpt-deployment")
    execute(gpt, max_requests=2, allow_public_api=True, providers=("gpt",), transport=response)
    baseline = evaluate(decision_data, modeling, original, tmp_path / "baseline", gpt_api=gpt)
    native_plan(decision_data, decision)
    execute(
        decision, max_requests=1, allow_public_api=True, providers=("decision",), transport=response
    )
    output = tmp_path / "combined"
    report = evaluate(decision_data, modeling, original, output, gpt_api=gpt, decision_api=decision)
    for name in baseline["metrics"]:
        assert report["metrics"][name] == baseline["metrics"][name]
    assert report["metrics"]["decision"]["status"] == "pending"
    assert report["metrics"]["decision"]["missing"] == 1
    assert report["execution"]["providers"]["decision"]["usage"] == {
        "input_tokens": 17,
        "output_tokens": 0,
    }
    page = (output / "report.html").read_text()
    assert "Azure Decision-1.1" in page and "<td>pending</td>" in page
    assert "p95 ms" in page and "Failed / uncertain" in page
    execute(
        decision, max_requests=2, allow_public_api=True, providers=("decision",), transport=response
    )
    report = evaluate(decision_data, modeling, original, output, gpt_api=gpt, decision_api=decision)
    assert report["metrics"]["decision"]["status"] == "complete"
    assert (
        report["metrics"]["decision"]["latency_ms_p95"]
        >= report["metrics"]["decision"]["latency_ms_p50"]
        > 0
    )
    events = list(read_jsonl(decision / "results.jsonl"))
    events[-1]["resolved_model"] = "different-decision-model"
    write_jsonl(decision / "results.jsonl", events)
    with pytest.raises(ValueError, match="DECISION run mixes resolved models"):
        evaluate(decision_data, modeling, original, output, gpt_api=gpt, decision_api=decision)


def test_config_plans_native_provider_without_reading_credentials(
    decision_data, tmp_path, monkeypatch
):
    config = tmp_path / "run.json"
    write_json(
        config,
        {
            "api": {
                "data": str(decision_data),
                "output": str(tmp_path / "decision"),
                "providers": "decision",
                "azure_endpoint": AZURE,
                "decision_model": "Decision-1.1",
                "max_requests": 2,
            }
        },
    )
    monkeypatch.setattr(
        rca_api, "entra_credential", lambda: pytest.fail("Plan acquired credentials")
    )
    result = cli.run(cli.parser().parse_args(["rca-run", "plan", "--config", str(config)]))
    assert result["planned_requests"] == 2 and result["status"].startswith("dry run")
    args = cli.parser().parse_args(
        [
            "rca-api",
            "--data",
            str(decision_data),
            "--output",
            str(tmp_path / "bad"),
            "--providers",
            "decision",
        ]
    )
    with pytest.raises(ValueError, match="together"):
        cli.run(args)
