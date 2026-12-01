import argparse
import io
import json
import urllib.error
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from venn_lab.azure import rca_training_job
from venn_lab.jev import append_event, load_api_key
from venn_lab.rca_api import (
    AZURE_SCOPE,
    NoRedirect,
    azure_response_endpoint,
    execute,
    plan,
    validate,
)
from venn_lab.rca_data import (
    FAULTS,
    REPOSITORY,
    REVISION,
    TASK,
    evidence,
    load_prepared,
    summarize,
    supervised,
)
from venn_lab.rca_models import choose
from venn_lab.rca_report import evaluate, score
from venn_lab.storage import (
    file_digest,
    fingerprint,
    load_dataset,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)


@pytest.fixture
def rca_data(tmp_path):
    root = tmp_path / "prepared"
    root.mkdir()
    cases, gold = [], []
    for split in ("train", "calibration", "test"):
        candidates, mapping = evidence(
            {
                "time": list(range(15)),
                "secret-service_cpu": [1] * 5 + [4] * 10,
                "other_cpu": [1] * 15,
            },
            None,
            anchor=5,
            baseline_seconds=5,
            observation_seconds=4,
            namespace=split,
        )
        cases.append(
            {
                "id": split,
                "split": split,
                "system": "tt" if split == "test" else "ob",
                "candidates": candidates,
            }
        )
        gold.append({"id": split, "component": mapping["secret-service"], "fault": "cpu"})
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
            "scope": "Authored scope",
            "split_caveat": "Authored split",
            "config": {
                "test_system": "tt",
                "openai_model": "authored-model",
                "reasoning_effort": "high",
                "max_output_tokens": 100,
                "jev_model": "authored-model",
                "seed": 42,
            },
            "checksums": {
                name: file_digest(root / name)
                for name in ("cases.jsonl", "answers.jsonl", "source-lock.json")
            },
        },
    )
    return root


def response(provider, request):
    if provider == "gpt":
        properties = request["text"]["format"]["schema"]["properties"]
        answer = {name: value["enum"][0] for name, value in properties.items()}
        return {
            "status": "completed",
            "model": "authored-model-v1",
            "usage": {"input_tokens": 10, "output_tokens": 5},
            "output": [
                {
                    "type": "message",
                    "content": [
                        {"type": "output_text", "text": json.dumps(answer)},
                    ],
                }
            ],
        }
    return {
        "model": "authored-model-v1",
        "usage": {"input_tokens": 10, "output_tokens": 5},
        "answers": {
            name: {
                "choice": next(iter(q["criteria"])),
                "probabilities": {label: float(i == 0) for i, label in enumerate(q["criteria"])},
            }
            for name, q in request["questions"].items()
        },
    }


def test_evidence_is_blind_to_service_names_and_future_measurements():
    metrics = {"time": list(range(15)), "private-name_cpu": [1] * 5 + [4] * 5 + [1e9] * 5}
    first, mapping = evidence(metrics, None, anchor=5, baseline_seconds=5, observation_seconds=4)
    metrics["private-name_cpu"][10:] = [-1e9] * 5
    second, _ = evidence(metrics, None, anchor=5, baseline_seconds=5, observation_seconds=4)
    assert first == second
    assert "private-name" not in json.dumps(first)
    assert mapping["private-name"] == first[0]["component"]
    assert np.isfinite(first[0]["features"]).all()
    assert summarize([None, 1], [1, 2, 3]) == [0, 0, 0, 0]


def test_trace_null_status_is_missing_not_an_error():
    traces = {
        "startTimeMillis": [1000, 2000, 3000, 6000, 7000, 8000],
        "duration": [10] * 3 + [20] * 3,
        "serviceName": ["a"] * 6,
        "traceID": [str(i) for i in range(6)],
        "spanID": ["span"] * 6,
        "parentSpanID": [None] * 6,
        "statusCode": [None] * 6,
    }
    candidates, _ = evidence(
        {"time": list(range(10)), "a_cpu": [1] * 10},
        traces,
        anchor=5,
        baseline_seconds=5,
        observation_seconds=4,
    )
    packet = json.loads(candidates[0]["text"])
    assert packet["measurements"]["trace_error"][-1] == 0
    assert packet["measurements"]["trace_duration"][-1] == 1


@pytest.mark.parametrize("crossing", ["anchor", "cutoff"])
def test_unfinished_spans_cannot_leak_across_time_boundaries(crossing):
    duration = [10] * 6
    duration[2 if crossing == "anchor" else 5] = 10_000_000
    traces = {
        "startTimeMillis": [1000, 2000, 3000, 6000, 7000, 8000],
        "duration": duration,
        "serviceName": ["a"] * 6,
        "traceID": [str(i) for i in range(6)],
        "spanID": ["span"] * 6,
        "parentSpanID": [None] * 6,
        "statusCode": [0] * 6,
    }
    candidates, _ = evidence(
        {"time": list(range(10)), "a_cpu": [1] * 10},
        traces,
        anchor=5,
        baseline_seconds=5,
        observation_seconds=4,
    )
    packet = json.loads(candidates[0]["text"])
    assert packet["measurements"]["trace_duration"] == [0, 0, 0, 0]


def test_candidate_training_keeps_incidents_grouped_and_reference_out_of_text(rca_data, tmp_path):
    path = supervised(rca_data, tmp_path / "candidate-data")
    _, rows = load_dataset(path)
    assert len(rows) == 6
    for split in ("train", "calibration", "test"):
        selected = [r for r in rows if r["split"] == split]
        assert {r["group_id"] for r in selected} == {split}
        assert sorted(r["label"] for r in selected) == ["cpu", "not_root"]
        assert all("secret-service" not in r["text"] for r in selected)


def test_joint_ranking_can_localize_unseen_component_ids():
    labels = [*FAULTS, "not_root"]
    p = np.zeros((2, len(labels)))
    p[0, -1], p[0, 0], p[1, 2] = 0.8, 0.2, 0.9
    result = choose([{"component": "unseen-a"}, {"component": "unseen-b"}], p, labels)
    assert (result["component"], result["fault"]) == ("unseen-b", "disk")


def test_api_budget_resume_and_exact_same_numeric_evidence(rca_data, tmp_path):
    output = tmp_path / "api"
    plan(rca_data, output)
    requests = list(read_jsonl(output / "requests.jsonl"))
    gpt, jev = requests
    assert json.loads(gpt["request"]["input"]) == jev["request"]["state"]
    assert "secret-service" not in json.dumps(requests)
    calls = []

    def transport(provider, request):
        calls.append(provider)
        return response(provider, request)

    execute(output, max_requests=1, allow_public_api=True, transport=transport)
    result = execute(output, max_requests=2, allow_public_api=True, transport=transport)
    execute(output, max_requests=2, allow_public_api=True, transport=transport)
    assert calls == ["gpt", "jev"]
    assert result["successful"] == 2
    assert result["providers"]["gpt"]["usage"]["input_tokens"] == 10


def test_uncertain_call_and_failures_are_not_replayed_or_logged_verbatim(rca_data, tmp_path):
    output = tmp_path / "api"
    plan(rca_data, output)
    item = next(read_jsonl(output / "requests.jsonl"))
    append_event(
        output / "results.jsonl",
        {k: item[k] for k in ("key", "id", "provider")} | {"status": "started"},
    )
    result = execute(
        output,
        max_requests=1,
        allow_public_api=True,
        retry_rate_limits=True,
        transport=lambda *args: pytest.fail("uncertain request repeated"),
    )
    assert result["failed_or_uncertain"] == 1

    def failing(*args):
        raise ValueError("sensitive-example-must-not-be-logged")

    result = execute(output, max_requests=2, allow_public_api=True, transport=failing)
    assert result["failed_or_uncertain"] == 2
    assert "sensitive-example" not in (output / "results.jsonl").read_text()


def test_rate_limit_retry_is_explicit_and_counts_against_total_budget(rca_data, tmp_path):
    output = tmp_path / "api"
    plan(rca_data, output)
    calls = []

    def transport(provider, request):
        calls.append(provider)
        if len(calls) == 1:
            raise urllib.error.HTTPError("https://example.invalid", 429, "rate limit", {}, None)
        return response(provider, request)

    execute(output, max_requests=3, allow_public_api=True, transport=transport)
    result = execute(output, max_requests=3, allow_public_api=True, transport=transport)
    assert calls == ["gpt", "jev"] and result["failed_or_uncertain"] == 1
    result = execute(
        output, max_requests=2, allow_public_api=True, retry_rate_limits=True, transport=transport
    )
    assert len(calls) == 2
    result = execute(
        output, max_requests=3, allow_public_api=True, retry_rate_limits=True, transport=transport
    )
    assert calls == ["gpt", "jev", "gpt"]
    assert result["successful"] == 2 and result["attempted_including_uncertain"] == 3
    assert result["failed_or_uncertain_attempts"] == 1
    assert result["providers"]["gpt"]["attempted"] == 2


def test_modified_data_and_missing_consent_refused(rca_data, tmp_path):
    output = tmp_path / "api"
    plan(rca_data, output)
    with pytest.raises(ValueError, match="consent"):
        execute(output, max_requests=2, transport=response)
    (rca_data / "cases.jsonl").write_text("modified")
    with pytest.raises(ValueError, match="changed"):
        load_prepared(rca_data)


def test_openai_incomplete_and_out_of_schema_outputs_rejected(rca_data, tmp_path):
    output = tmp_path / "api"
    plan(rca_data, output)
    item = next(read_jsonl(output / "requests.jsonl"))
    value = response("gpt", item["request"])
    value["status"] = "incomplete"
    with pytest.raises(ValueError, match="incomplete"):
        validate(value, item)
    value["status"] = "completed"
    value["output"][0]["content"][0]["text"] = '{"component":"not-a-candidate","fault":"cpu"}'
    with pytest.raises(ValueError, match="candidates"):
        validate(value, item)


def test_failed_and_missing_predictions_stay_in_accuracy_denominator():
    cases = [
        {"id": "a", "candidates": [{"component": "x"}]},
        {"id": "b", "candidates": [{"component": "x"}]},
    ]
    gold = {i: {"component": "x", "fault": "cpu"} for i in ("a", "b")}
    prediction = {"a": {"component": "x", "fault": "cpu", "latency_seconds": 0.1}}
    assert score(cases, gold, prediction)["joint_accuracy"] == 0.5
    prediction["b"] = {"status": "started"}
    result = score(cases, gold, prediction)
    assert result["joint_accuracy"] == 0.5 and result["failed_or_uncertain"] == 1


@pytest.mark.parametrize("gpu", [False, True])
def test_azure_rca_modeling_plan_uses_only_prepared_public_data(rca_data, tmp_path, gpu):
    ml = pytest.importorskip("azure.ai.ml")
    (rca_data / "openai_key.py").write_text("authored-secret")
    args = argparse.Namespace(
        data=rca_data,
        output=tmp_path / "azure.json",
        compute="existing-cluster",
        gpu=gpu,
        execute=False,
        allow_public_cloud=False,
    )
    rca_training_job(args)
    spec = read_json(args.output)
    job = ml.load_job(source=str(args.output))
    from pathlib import Path

    assert not list(Path(spec["inputs"]["data"]["path"]).rglob("*key*"))
    assert "rca-fit" in job.command and "rca-api" not in job.command
    assert "openai" not in json.dumps(spec).lower()


def test_openai_key_assignment_is_parsed_not_executed(tmp_path):
    key = tmp_path / "openai_key.py"
    key.write_text("OPENAI_API_KEY = 'authored-key'\nraise RuntimeError('must not execute')")
    assert load_api_key(key) == "authored-key"


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://example.openai.azure.com",
        "https://example.openai.azure.com.evil.invalid",
        "https://user:password@example.openai.azure.com",
        "https://example.openai.azure.com:443",
        "https://example.openai.azure.com/other",
        "https://example.openai.azure.com?query=x",
        "https://example.openai.azure.com/#fragment",
    ],
)
def test_azure_endpoint_rejects_untrusted_or_ambiguous_urls(endpoint):
    with pytest.raises(ValueError):
        azure_response_endpoint(endpoint)


def test_azure_entra_live_transport_uses_deployment_scope_and_no_api_keys(
    rca_data, tmp_path, monkeypatch
):
    from venn_lab import rca_api

    output = tmp_path / "azure"
    plan(
        rca_data,
        output,
        azure_endpoint="https://authored.openai.azure.com/openai/v1/",
        gpt_model="authored-deployment",
        reasoning_effort="omit",
    )
    item = next(read_jsonl(output / "requests.jsonl"))
    assert item["request"]["model"] == "authored-deployment"
    assert "reasoning" not in item["request"]
    assert read_json(output / "plan.json")["planned_requests"] == 1
    scopes, closed, calls = [], [], []

    @contextmanager
    def credential():
        def token(scope):
            scopes.append(scope)
            return SimpleNamespace(token="authored-token-never-persist")

        try:
            yield SimpleNamespace(get_token=token)
        finally:
            closed.append(True)

    def open_request(request, timeout):
        calls.append(request.full_url)
        assert request.get_header("Authorization") == "Bearer authored-token-never-persist"
        assert timeout == 600
        return io.BytesIO(json.dumps(response("gpt", json.loads(request.data))).encode())

    def opener(handler):
        assert isinstance(handler, NoRedirect)
        return SimpleNamespace(open=open_request)

    monkeypatch.setattr(rca_api, "entra_credential", credential)
    monkeypatch.setattr(rca_api, "load_api_key", lambda *a: pytest.fail("API key read"))
    monkeypatch.setattr(
        rca_api, "load_api_key_from_environment", lambda: pytest.fail("OpenAI key read")
    )
    monkeypatch.setattr(rca_api.urllib.request, "build_opener", opener)
    result = execute(output, max_requests=1, allow_public_api=True)
    assert result["successful"] == 1
    assert calls == ["https://authored.openai.azure.com/openai/v1/responses"]
    assert scopes == [AZURE_SCOPE, AZURE_SCOPE] and closed == [True]
    assert "authored-token" not in (output / "results.jsonl").read_text()
    monkeypatch.setattr(
        rca_api, "entra_credential", lambda: pytest.fail("completed resume acquired credentials")
    )
    assert execute(output, max_requests=1, allow_public_api=True)["successful"] == 1
    with pytest.raises(ValueError, match="differs"):
        plan(
            rca_data,
            output,
            azure_endpoint="https://other.openai.azure.com",
            gpt_model="authored-deployment",
            reasoning_effort="omit",
        )
    with pytest.raises(ValueError, match="redirect"):
        NoRedirect().redirect_request(None, None, 302, "", {}, "https://evil.invalid")


def test_jev_only_does_not_load_openai_credentials(rca_data, tmp_path, monkeypatch):
    from venn_lab import rca_api

    output = tmp_path / "api"
    plan(rca_data, output)
    monkeypatch.setattr(
        rca_api, "load_api_key_from_environment", lambda: pytest.fail("OpenAI key read")
    )
    monkeypatch.setattr(rca_api, "load_api_key", lambda path: "authored-jev-key")
    calls = []

    def send(endpoint, body, bearer):
        calls.append(endpoint)
        assert bearer == "authored-jev-key"
        return response("jev", body)

    monkeypatch.setattr(rca_api, "post_json", send)
    result = execute(output, max_requests=2, allow_public_api=True, providers=("jev",))
    assert result["successful"] == 1 and calls == [rca_api.ENDPOINT]


def test_entra_auth_failure_does_not_reserve_or_log_a_paid_attempt(rca_data, tmp_path, monkeypatch):
    from venn_lab import rca_api

    output = tmp_path / "azure"
    plan(
        rca_data,
        output,
        azure_endpoint="https://authored.openai.azure.com",
        gpt_model="authored-deployment",
    )
    closed = []

    @contextmanager
    def credential():
        def token(scope):
            raise RuntimeError("sensitive-authentication-detail")

        try:
            yield SimpleNamespace(get_token=token)
        finally:
            closed.append(True)

    monkeypatch.setattr(rca_api, "entra_credential", credential)
    with pytest.raises(ValueError, match="Entra authentication failed") as error:
        execute(output, max_requests=1, allow_public_api=True)
    assert "sensitive" not in str(error.value)
    assert not (output / "results.jsonl").exists() and closed == [True]


def test_separate_azure_report_replaces_gpt_cohort_and_marks_pending(rca_data, tmp_path):
    manifest, cases, gold = load_prepared(rca_data)
    modeling = tmp_path / "models"
    modeling.mkdir()
    write_json(modeling / "modeling.json", {"prepared_sha256": fingerprint(manifest)})
    test = next(c for c in cases if c["split"] == "test")
    prediction = {**gold[test["id"]], "latency_seconds": 0.1}
    write_jsonl(
        modeling / "local-predictions.jsonl",
        [{"id": test["id"], "methods": {"venn": prediction, "trees": prediction}}],
    )
    original, azure = tmp_path / "original", tmp_path / "azure"
    plan(rca_data, original)

    def rate_limited(provider, body):
        raise urllib.error.HTTPError("https://example.invalid", 429, "", {}, None)

    execute(
        original, max_requests=3, allow_public_api=True, providers=("jev",), transport=rate_limited
    )
    execute(
        original,
        max_requests=3,
        allow_public_api=True,
        providers=("jev",),
        transport=response,
        retry_rate_limits=True,
    )
    report = evaluate(rca_data, modeling, original, tmp_path / "report")
    assert report["metrics"]["gpt"]["status"] == "pending"
    assert report["cost"]["usd_consumed"] is None
    usage = report["execution"]["providers"]["jev"]
    assert usage["attempted_including_uncertain"] == 2 and usage["successful"] == 1
    assert usage["usage"] == {"input_tokens": 10, "output_tokens": 5}
    assert "<td>pending</td>" in (tmp_path / "report/report.html").read_text()
    assert "USD consumed" in (tmp_path / "report/report.html").read_text()
    plan(
        rca_data,
        azure,
        azure_endpoint="https://authored.services.ai.azure.com",
        gpt_model="different-deployment",
    )

    def azure_response(provider, body):
        result = response(provider, body)
        result["model"] = "different-resolved-model"
        return result

    execute(azure, max_requests=1, allow_public_api=True, transport=azure_response)
    report = evaluate(rca_data, modeling, original, tmp_path / "combined", gpt_api=azure)
    assert all(m["status"] == "complete" for m in report["metrics"].values())
    assert report["execution"]["providers"]["gpt"]["resolved_models"] == [
        "different-resolved-model"
    ]
    assert report["execution"]["providers"]["jev"]["resolved_models"] == ["authored-model-v1"]
    assert report["execution"]["providers"]["gpt"]["usage"] == {
        "input_tokens": 10,
        "output_tokens": 5,
    }
    changed = read_json(azure / "plan.json") | {"prepared_sha256": "different-data"}
    write_json(azure / "plan.json", changed)
    with pytest.raises(ValueError, match="different data"):
        evaluate(rca_data, modeling, original, tmp_path / "bad", gpt_api=azure)


def test_config_workflow_plans_without_auth_and_keeps_consent_explicit(
    rca_data, tmp_path, monkeypatch
):
    from venn_lab import cli, rca_api

    config = tmp_path / "run.json"
    output = tmp_path / "api"
    options = {"data": str(rca_data), "output": str(output), "providers": "jev", "max_requests": 2}
    write_json(config, {"api": options})
    monkeypatch.setattr(rca_api, "load_api_key", lambda *a: pytest.fail("dry-run read key"))
    args = cli.parser().parse_args(["rca-run", "plan", "--config", str(config)])
    result = cli.run(args)
    assert result["status"].startswith("dry run")
    args = cli.parser().parse_args(["rca-run", "api", "--config", str(config), "--execute"])
    with pytest.raises(ValueError, match="consent"):
        cli.run(args)
    write_json(config, {"api": options | {"execute": True}})
    with pytest.raises(ValueError, match="explicit CLI"):
        cli.run(args)


def test_billing_quota_is_not_retried_even_if_http_code_is_generic(rca_data, tmp_path):
    output = tmp_path / "api"
    plan(rca_data, output)

    def failing(provider, request):
        body = io.BytesIO(
            json.dumps(
                {"error": {"code": "429", "type": "insufficient_quota", "message": "do-not-log"}}
            ).encode()
        )
        raise urllib.error.HTTPError("https://example.invalid", 429, "", {}, body)

    execute(output, max_requests=2, allow_public_api=True, transport=failing, providers=("gpt",))
    result = execute(
        output,
        max_requests=2,
        allow_public_api=True,
        retry_rate_limits=True,
        transport=lambda *a: pytest.fail("billing quota was retried"),
        providers=("gpt",),
    )
    assert result["attempted_including_uncertain"] == 1
    assert result["errors"][0]["provider_error_code"] == "insufficient_quota"
    assert "do-not-log" not in (output / "results.jsonl").read_text()
