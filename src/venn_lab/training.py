import contextlib
import importlib.metadata
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from . import HEAD_ID, HEAD_REVISION, VENN_COMMIT
from .embedding import Reader, load_embeddings, profile
from .storage import file_digest, fingerprint, load_dataset, read_json, write_json


@contextlib.contextmanager
def isolated_home(model):
    previous = os.environ.get("VENN_HOME")
    os.environ["VENN_HOME"] = str(Path(model) / "runtime")
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("VENN_HOME", None)
        else:
            os.environ["VENN_HOME"] = previous


def service_for(model):
    from venn import DecisionService

    model = Path(model)
    temporary = tempfile.TemporaryDirectory(prefix="venn-lab-runtime-")
    with isolated_home(temporary.name):
        service = DecisionService(
            model_dir=model / "base_head",
            cache_path=Path(temporary.name) / "cache.sqlite",
            registry_path=model / "registry.json",
        )
    service._lab_runtime = temporary
    return service


def question_for(metadata, *, generic=False):
    return {
        "type": "Choice",
        "instructions_vec": metadata["question"],
        "options": [
            {"label": label, "vector": vector}
            for label, vector in zip(metadata["task"]["labels"], metadata["options"], strict=True)
        ],
        **({} if generic else {"family": "specialist"}),
    }


def answers(service, metadata, vectors, *, generic=False):
    question = question_for(metadata, generic=generic)
    output = []
    for vector in vectors:
        start = time.perf_counter()
        answer = service.decide(
            {"state": {"vector": vector.tolist()}, "questions": {"category": question}}
        )["answers"]["category"]
        output.append(
            {
                "prediction": answer["answer"],
                "probabilities": answer["probabilities"],
                "latency_seconds": time.perf_counter() - start,
            }
        )
    return output


def seal_model(model, metadata):
    model = Path(model)
    metadata["checksums"] = {
        str(path.relative_to(model)): file_digest(path)
        for folder in ("base_head", "families", "reader")
        for path in sorted((model / folder).rglob("*"))
        if path.is_file()
    }
    if (model / "registry.json").exists():
        metadata["checksums"]["registry.json"] = file_digest(model / "registry.json")
    write_json(model / "model.json", metadata)


def load_model_metadata(model):
    model = Path(model)
    metadata = read_json(model / "model.json")
    if (
        metadata["profile"] != profile()
        or metadata["venn_commit"] != VENN_COMMIT
        or fingerprint(metadata["task"]) != metadata["task_sha256"]
    ):
        raise ValueError("Model/profile version mismatch")
    for relative, expected in metadata["checksums"].items():
        path = model / relative
        if (
            Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or file_digest(path) != expected
        ):
            raise ValueError("Exported model checksum mismatch")
    return metadata


def export_model(source, output, *, bundle_reader=False, offline=True):
    source, output = Path(source), Path(output)
    metadata = load_model_metadata(source)
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("base_head", "families"):
        shutil.copytree(source / folder, output / folder)
    if (source / "registry.json").exists():
        shutil.copy2(source / "registry.json", output / "registry.json")
    if bundle_reader:
        from huggingface_hub import snapshot_download

        from . import READER_ID, READER_REVISION

        reader = source / "reader"
        if not reader.exists():
            reader = Path(
                snapshot_download(READER_ID, revision=READER_REVISION, local_files_only=offline)
            )
        shutil.copytree(reader, output / "reader")
        metadata["bundled_reader"] = "reader"
    else:
        metadata.pop("bundled_reader", None)
    seal_model(output, metadata)
    return metadata


def train(dataset, embeddings, output, *, form="linear", folds=5, max_epochs=24, offline=False):
    if form not in ("linear", "residual"):
        raise ValueError("form must be linear or residual")
    if not 2 <= folds <= 20 or not 1 <= max_epochs <= 100:
        raise ValueError("folds must be 2..20 and max_epochs must be 1..100")
    manifest, rows = load_dataset(dataset)
    embedding_info, vectors = load_embeddings(embeddings, manifest, rows)
    fit_indices = [i for i, row in enumerate(rows) if row["split"] != "test"]
    examples = [
        {
            "state": vectors["states"][i].tolist(),
            "label": rows[i]["label"],
            "group_id": rows[i]["group_id"],
        }
        for i in fit_indices
    ]
    split = {
        "train": [j for j, i in enumerate(fit_indices) if rows[i]["split"] == "train"],
        "selection": [j for j, i in enumerate(fit_indices) if rows[i]["split"] == "calibration"],
        "report": [],
    }
    if len(split["train"]) < 2 * len(manifest["task"]["labels"]):
        raise ValueError("Insufficient training examples")
    from huggingface_hub import snapshot_download

    head = (
        Path(
            snapshot_download(
                HEAD_ID,
                revision=HEAD_REVISION,
                allow_patterns=["assets/*"],
                local_files_only=offline,
            )
        )
        / "assets"
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(head, output / "base_head")
    metadata = {
        "format": 1,
        "privacy": manifest["privacy"],
        "source": manifest["source"],
        "task": manifest["task"],
        "profile": profile(),
        "venn_commit": VENN_COMMIT,
        "dataset_sha256": manifest["rows_sha256"],
        "task_sha256": fingerprint(manifest["task"]),
        "embedding_manifest": embedding_info,
        "form": form,
        "question": vectors["question"].tolist(),
        "options": vectors["options"].tolist(),
        "training_scope": "train weights; calibration temperature; test never passed to fitting",
        "generic_head_exposure": (
            "retained in residual" if form == "residual" else "not used by fresh linear predictor"
        ),
        "versions": {
            package: importlib.metadata.version(package)
            for package in (
                "venn-vdm",
                "torch",
                "numpy",
                "sentence-transformers",
                "transformers",
                "scikit-learn",
            )
        },
    }
    service = service_for(output)
    options = [
        {"label": label, "vector": vector}
        for label, vector in zip(manifest["task"]["labels"], metadata["options"], strict=True)
    ]
    start = time.perf_counter()
    report = service.register_family(
        "specialist",
        examples,
        options=options,
        instructions=metadata["question"],
        seed=manifest["seed"],
        form=form,
        split=split,
        cv={"folds": folds, "max_epochs": max_epochs},
    )
    metadata["training_seconds"] = time.perf_counter() - start
    metadata["training_report"] = report
    probes = vectors["states"][[fit_indices[0], fit_indices[-1]]]
    before = answers(service, metadata, probes)
    after = answers(service_for(output), metadata, probes)
    for first, second in zip(before, after, strict=True):
        if first["prediction"] != second["prediction"] or not np.allclose(
            list(first["probabilities"].values()),
            list(second["probabilities"].values()),
            rtol=0,
            atol=1e-7,
        ):
            raise RuntimeError("Persisted family changed after reload")
    metadata["reload_verified"] = True
    seal_model(output, metadata)
    return metadata


class Predictor:
    def __init__(self, model, *, device="auto", offline=True):
        self.metadata = load_model_metadata(model)
        self.service = service_for(model)
        self.reader = Reader(
            device=device,
            offline=offline,
            model_path=Path(model) / "reader" if self.metadata.get("bundled_reader") else None,
        )

    def predict(self, texts):
        if not isinstance(texts, list) or not 1 <= len(texts) <= 32:
            raise ValueError("Provide 1..32 text strings")
        if any(
            not isinstance(text, str) or not text.strip() or len(text) > 100000 for text in texts
        ):
            raise ValueError("Each text must contain 1..100000 characters")
        limit = self.metadata["task"]["max_chars"]
        truncated = [len(text.strip()) > limit for text in texts]
        start = time.perf_counter()
        values = self.reader.encode([text.strip()[:limit] for text in texts])
        embedding_seconds = time.perf_counter() - start
        output = answers(self.service, self.metadata, values)
        return {
            "predictions": [
                {**answer, "input_truncated": shortened}
                for answer, shortened in zip(output, truncated, strict=True)
            ],
            "embedding_seconds": embedding_seconds,
            "reader_load_seconds": self.reader.load_seconds,
            "profile": self.metadata["profile"],
            "form": self.metadata["form"],
        }
