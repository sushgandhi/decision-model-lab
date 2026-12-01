import hashlib
import json

import numpy as np
import pytest

from venn_lab import READER_ID, READER_REVISION
from venn_lab.data import prepare
from venn_lab.embedding import embed_dataset
from venn_lab.storage import file_digest, write_json


@pytest.fixture
def task():
    return {
        "name": "authored-test-fixture",
        "instructions": "Choose the responsible team.",
        "labels": {"access": "Account access", "billing": "Invoices and charges"},
        "max_chars": 4000,
        "seed": 42,
        "train_before": "2024-02-01",
        "test_from": "2024-03-01",
    }


@pytest.fixture
def records():
    words = [
        "alpha",
        "bravo",
        "charlie",
        "delta",
        "echo",
        "foxtrot",
        "golf",
        "hotel",
        "india",
        "juliet",
        "kilo",
        "lima",
        "mike",
    ]
    rows = []
    for label in ("access", "billing"):
        for i, word in enumerate(words):
            split, date = (
                ("train", "2024-01-05")
                if i < 8
                else ("calibration", "2024-02-05")
                if i < 10
                else ("test", "2024-03-05")
            )
            rows.append(
                {
                    "id": f"{label}-{word}",
                    "text": f"{label} request {word} requires a response.",
                    "label": label,
                    "date": date,
                    "split": split,
                }
            )
    return rows


class FakeReader:
    calls = 0

    def __init__(self, *, device="auto", **kwargs):
        self.device = "cpu" if device == "auto" else device
        self.load_seconds = 0.0

    def encode(self, texts, batch_size=8):
        type(self).calls += 1
        output = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
            vector = np.random.default_rng(seed).normal(0, 0.01, 768).astype(np.float32)
            vector[0 if text.startswith("access") else 1] += 1.0
            output.append(vector / np.linalg.norm(vector))
        return np.stack(output)


@pytest.fixture
def prepared(tmp_path, task, records):
    path = tmp_path / "data"
    prepare(records, task, path, source={"kind": "private_import"})
    return path


@pytest.fixture
def embedded(tmp_path, prepared, monkeypatch):
    monkeypatch.setattr("venn_lab.embedding.Reader", FakeReader)
    path = tmp_path / "embeddings"
    embed_dataset(prepared, path, cache=tmp_path / "cache.sqlite", offline=True)
    return path


@pytest.fixture
def synthetic_head(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from venn.heads.abstention import CosineAbstention

    parent = tmp_path / "authored-head"
    assets = parent / "assets"
    assets.mkdir(parents=True)
    config = {
        "reader": {"id": READER_ID, "revision": READER_REVISION, "dimensions": 768},
        "baseline": {"temperature": 0.1, "none_logit": -0.5},
        "choice_temperature": 1.0,
    }
    write_json(assets / "config.json", config)
    save_file(CosineAbstention(0.1, -0.5).state_dict(), str(assets / "universal.safetensors"))
    write_json(
        assets / "manifest.json",
        {
            "sha256": {
                name: file_digest(assets / name)
                for name in ("config.json", "universal.safetensors")
            }
        },
    )
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *args, **kwargs: str(parent))
    return parent


@pytest.fixture
def public_data(prepared):
    path = prepared / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["privacy"] = "public"
    manifest["source"] = {"kind": "official_cfpb_archive"}
    write_json(path, manifest)
    return prepared
