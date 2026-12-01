import copy

import pytest

from venn_lab.jev import append_event, execute, latest_events, load_api_key, plan, validate_answer
from venn_lab.storage import load_dataset, read_json, write_json


def response(request):
    labels = list(request["questions"]["category"]["criteria"])
    return {
        "model": "authored-api-fixture",
        "answers": {
            "category": {
                "choice": labels[0],
                "probabilities": {labels[0]: 0.75, labels[1]: 0.25},
            }
        },
        "usage": {"input_tokens": 10, "output_tokens": 3},
    }


def test_private_data_cannot_prepare_external_calls(tmp_path, prepared):
    with pytest.raises(ValueError, match="local-only"):
        plan(prepared, tmp_path / "missing", tmp_path / "jev", model="unused")


def test_retrieval_uses_train_only_and_never_query_label(tmp_path, public_data, embedded):
    _, rows = load_dataset(public_data)
    training = {row["id"] for row in rows if row["split"] == "train"}
    test = {row["id"] for row in rows if row["split"] == "test"}
    metadata, requests = plan(public_data, embedded, tmp_path / "jev", model="fixture", limit=3)
    assert metadata["planned_requests"] == 6
    for item in requests:
        assert item["id"] in test
        assert set(item["evidence_ids"]) <= training
        assert set(item["request"]["state"]) <= {"query_complaint", "historical_examples"}
        assert "gold" not in item["request"]
        if item["condition"] == "retrieval":
            assert item["id"] not in item["evidence_ids"]


def test_budget_and_resume_never_repeat_paid_requests(tmp_path, public_data, embedded, monkeypatch):
    output = tmp_path / "jev"
    plan(public_data, embedded, output, model="fixture", limit=3)
    monkeypatch.setenv("TYPESAFE_API_KEY", "authored-not-a-real-key")
    calls = []

    def transport(request):
        calls.append(request)
        return response(request)

    first = execute(output, allow_public_api=True, max_requests=2, transport=transport)
    second = execute(output, allow_public_api=True, max_requests=2, transport=transport)
    assert len(calls) == 2
    assert first["successful"] == second["successful"] == 2
    third = execute(output, allow_public_api=True, max_requests=6, transport=transport)
    assert len(calls) == third["successful"] == 6


def test_uncertain_started_call_is_not_replayed(tmp_path, public_data, embedded, monkeypatch):
    output = tmp_path / "jev"
    _, requests = plan(public_data, embedded, output, model="fixture", limit=1)
    monkeypatch.setenv("TYPESAFE_API_KEY", "authored-not-a-real-key")
    item = requests[0]
    append_event(
        output / "results.jsonl",
        {**{key: item[key] for key in ("key", "id", "condition")}, "status": "started"},
    )
    result = execute(
        output,
        allow_public_api=True,
        max_requests=1,
        transport=lambda request: pytest.fail("uncertain request replayed"),
    )
    assert result["failed_or_uncertain"] == 1


def test_failures_count_against_budget_without_secret_logs(
    tmp_path, public_data, embedded, monkeypatch
):
    output = tmp_path / "jev"
    plan(public_data, embedded, output, model="fixture", limit=1)
    monkeypatch.setenv("TYPESAFE_API_KEY", "sensitive-fixture-value")

    def failing(request):
        raise ValueError("sensitive-fixture-value")

    result = execute(output, allow_public_api=True, max_requests=1, transport=failing)
    assert result["failed_or_uncertain"] == 1
    assert "sensitive-fixture-value" not in (output / "results.jsonl").read_text()


def test_modified_plan_and_missing_consent_refused(tmp_path, public_data, embedded, monkeypatch):
    output = tmp_path / "jev"
    plan(public_data, embedded, output, model="fixture", limit=1)
    monkeypatch.setenv("TYPESAFE_API_KEY", "authored-not-a-real-key")
    with pytest.raises(ValueError, match="allow-public-api"):
        execute(output, max_requests=1)
    info = read_json(output / "plan.json")
    info["request_fingerprint"] = "modified"
    write_json(output / "plan.json", info)
    with pytest.raises(ValueError, match="modified"):
        execute(output, allow_public_api=True, max_requests=1)
    assert not latest_events(output / "results.jsonl")


@pytest.mark.parametrize("bad", ["missing-label", "negative", "nan", "wrong-choice"])
def test_invalid_api_distributions_rejected(bad):
    request = {"questions": {"category": {"criteria": {"a": "A", "b": "B"}}}}
    value = copy.deepcopy(response(request))
    answer = value["answers"]["category"]
    if bad == "missing-label":
        del answer["probabilities"]["b"]
    elif bad == "negative":
        answer["probabilities"] = {"a": 1.1, "b": -0.1}
    elif bad == "nan":
        answer["probabilities"] = {"a": float("nan"), "b": 0.5}
    else:
        answer["choice"] = "b"
    with pytest.raises(ValueError):
        validate_answer(value, {"a": "A", "b": "B"})


def test_key_file_is_parsed_not_executed(tmp_path):
    path = tmp_path / "key.py"
    path.write_text("API_KEY = 'authored-key'\nraise RuntimeError('must never execute')\n")
    assert load_api_key(path) == "authored-key"
    path.write_text("authored_raw_key")
    assert load_api_key(path) == "authored_raw_key"
