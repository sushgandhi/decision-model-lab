import copy

import pytest

from venn_lab.data import content_group, prepare
from venn_lab.storage import load_dataset


def test_temporal_splits_ignore_future_fields(tmp_path, task, records):
    rows = copy.deepcopy(records)
    for row in rows:
        row.pop("split")
        row["company_response"] = "FUTURE_INFORMATION"
    path = tmp_path / "dataset"
    manifest = prepare(rows, task, path, source={"kind": "private_import"})
    _, saved = load_dataset(path)
    assert manifest["privacy"] == "local-only"
    assert all("company_response" not in row for row in saved)
    assert {row["split"] for row in saved if row["date"] < "2024-02-01"} == {"train"}
    assert {row["split"] for row in saved if row["date"] >= "2024-03-01"} == {"test"}


def test_private_template_leakage_rejected(tmp_path, task, records):
    task["deduplication"] = "templates"
    records[-1]["text"] = records[0]["text"].replace("request", "request 123").upper()
    records[0]["text"] = records[0]["text"].replace("request", "request 456")
    records[-1]["label"] = records[0]["label"]
    with pytest.raises(ValueError, match="crosses splits"):
        prepare(records, task, tmp_path / "data", source={"kind": "private_import"})


def test_public_templates_keep_earliest_and_quarantine_conflicts(tmp_path, task, records):
    public = copy.deepcopy(records)
    repeated = dict(records[0], id="repeat", date="2024-03-05", split="test")
    conflicting = dict(records[1], id="conflict", label="billing")
    public.extend([repeated, conflicting])
    path = tmp_path / "data"
    manifest = prepare(
        public, task, path, source={"kind": "official_cfpb_archive"}, privacy="public"
    )
    _, saved = load_dataset(path)
    assert "repeat" not in {row["id"] for row in saved}
    assert records[1]["id"] not in {row["id"] for row in saved}
    assert manifest["statistics"]["conflicting_template_rows_removed"] == 2
    assert manifest["statistics"]["duplicate_template_rows_removed"] == 1


def test_explicit_entity_groups_cannot_cross_splits(tmp_path, task, records):
    records[0]["group_id"] = "same-customer"
    records[-1]["group_id"] = "same-customer"
    with pytest.raises(ValueError, match="group_id crosses splits"):
        prepare(records, task, tmp_path / "data", source={"kind": "private_import"})


@pytest.mark.parametrize(
    "change", ["duplicate-id", "null-id", "unknown-label", "null-text", "split-date"]
)
def test_invalid_input_fails_before_output(tmp_path, task, records, change):
    if change == "duplicate-id":
        records[-1]["id"] = records[0]["id"]
    elif change == "null-id":
        records[0]["id"] = None
    elif change == "unknown-label":
        records[0]["label"] = "not-in-task"
    elif change == "null-text":
        records[0]["text"] = None
    else:
        records[0]["split"] = "test"
    with pytest.raises(ValueError):
        prepare(records, task, tmp_path / "data", source={"kind": "private_import"})
    assert not (tmp_path / "data").exists()


def test_sampling_is_reproducible_without_replacement(tmp_path, task, records):
    counts = {"train": 5, "calibration": 2, "test": 2}
    prepare(records, task, tmp_path / "first", source={}, counts=counts)
    prepare(list(reversed(records)), task, tmp_path / "second", source={}, counts=counts)
    first, a = load_dataset(tmp_path / "first")
    second, b = load_dataset(tmp_path / "second")
    assert a == b
    assert first["rows_sha256"] == second["rows_sha256"]
    assert len({row["id"] for row in a}) == 18


def test_template_normalization_catches_redactions_and_numbers():
    assert content_group("Account XXXX paid 123 dollars") == content_group(
        "ACCOUNT XXXXXX paid 456 dollars"
    )


def test_private_exact_mode_preserves_decision_relevant_numbers(tmp_path, task, records):
    records[0]["text"] = "The transaction amount was 50 dollars."
    records[-1]["text"] = "The transaction amount was 500 dollars."
    path = tmp_path / "data"
    prepare(records, task, path, source={"kind": "private_import"})
    _, saved = load_dataset(path)
    assert len(saved) == len(records)


def test_checksum_prevents_silent_dataset_mutation(prepared):
    path = prepared / "rows.jsonl"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="changed after preparation"):
        load_dataset(prepared)
