import numpy as np
import pytest
from conftest import FakeReader

from venn_lab.embedding import embed_dataset, load_embeddings
from venn_lab.storage import load_dataset, read_json, write_json
from venn_lab.training import Predictor, export_model, load_model_metadata, train


def test_cache_reuses_vectors_and_checks_task(tmp_path, prepared, embedded, monkeypatch):
    monkeypatch.setattr("venn_lab.embedding.Reader", lambda **kwargs: pytest.fail("cache missed"))
    info = embed_dataset(
        prepared, tmp_path / "second", cache=tmp_path / "cache.sqlite", offline=True
    )
    assert info["telemetry"]["cache_misses"] == 0
    manifest, rows = load_dataset(prepared)
    load_embeddings(embedded, manifest, rows)
    manifest["task"]["instructions"] = "Changed meaning"
    with pytest.raises(ValueError, match="does not match"):
        load_embeddings(embedded, manifest, rows)


@pytest.mark.parametrize("form", ["linear", "residual"])
def test_actual_venn_fit_export_reload_without_test_examples(
    tmp_path, prepared, embedded, synthetic_head, monkeypatch, form
):
    from venn import DecisionService

    manifest, rows = load_dataset(prepared)
    _, vectors = load_embeddings(embedded, manifest, rows)
    test_vectors = [vectors["states"][i] for i, row in enumerate(rows) if row["split"] == "test"]
    original = DecisionService.register_family
    inspected = []

    def checked(self, name, examples, **kwargs):
        assert len(examples) == 20
        assert kwargs["split"]["report"] == []
        assert len(kwargs["split"]["train"]) == 16
        assert len(kwargs["split"]["selection"]) == 4
        for example in examples:
            assert not any(np.allclose(example["state"], vector) for vector in test_vectors)
        inspected.append(True)
        return original(self, name, examples, **kwargs)

    monkeypatch.setattr(DecisionService, "register_family", checked)
    model = tmp_path / "model"
    result = train(prepared, embedded, model, form=form, folds=2, max_epochs=1, offline=True)
    assert inspected and result["reload_verified"]
    assert result["training_report"]["split_counts"] == [16, 4, 0]
    export = tmp_path / "inference"
    export_model(model, export)
    assert not (export / "rows.jsonl").exists()
    assert not (export / "vectors.npz").exists()
    assert not (export / "runtime").exists()
    monkeypatch.setattr("venn_lab.training.Reader", FakeReader)
    predictor = Predictor(export)
    output = predictor.predict(["access request alpha requires a response."])
    assert output["predictions"][0]["prediction"] in {"access", "billing", "none"}
    assert result["privacy"] == load_model_metadata(export)["privacy"] == "local-only"


def test_artifact_tampering_is_rejected(tmp_path, prepared, embedded, synthetic_head):
    model = tmp_path / "model"
    train(prepared, embedded, model, folds=2, offline=True)
    metadata = read_json(model / "model.json")
    weights = next(name for name in metadata["checksums"] if name.endswith(".npz"))
    with (model / weights).open("ab") as target:
        target.write(b"altered")
    with pytest.raises(ValueError, match="checksum"):
        load_model_metadata(model)


def test_label_definition_mutation_is_rejected(tmp_path, prepared, embedded, synthetic_head):
    model = tmp_path / "model"
    train(prepared, embedded, model, folds=2, offline=True)
    metadata = read_json(model / "model.json")
    metadata["task"]["labels"]["billing"] = "Different business meaning"
    write_json(model / "model.json", metadata)
    with pytest.raises(ValueError, match="version mismatch"):
        load_model_metadata(model)
