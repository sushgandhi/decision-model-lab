import os
import sqlite3
import time
from pathlib import Path

import numpy as np

from . import HEAD_ID, HEAD_REVISION, READER_ID, READER_REVISION
from .storage import file_digest, fingerprint, load_dataset, read_json, write_json


def profile():
    return {
        "reader": READER_ID,
        "revision": READER_REVISION,
        "prompt": "Classification",
        "dimensions": 768,
        "normalization": "l2-float32",
        "weight_dtype": "float32",
    }


def download_models():
    from huggingface_hub import snapshot_download

    reader = snapshot_download(READER_ID, revision=READER_REVISION)
    head = snapshot_download(HEAD_ID, revision=HEAD_REVISION, allow_patterns=["assets/*"])
    return {"reader": reader, "head": str(Path(head) / "assets")}


class Reader:
    def __init__(self, *, device="auto", offline=False, threads=4, model_path=None):
        import torch
        from sentence_transformers import SentenceTransformer

        if threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(threads)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        start = time.perf_counter()
        self.model = SentenceTransformer(
            str(model_path) if model_path else READER_ID,
            revision=READER_REVISION,
            device=device,
            config_kwargs={"vision_config": None, "audio_config": None},
            model_kwargs={"dtype": torch.float32},
            local_files_only=offline,
        )
        self.load_seconds = time.perf_counter() - start

    def encode(self, texts, batch_size=8):
        if batch_size < 1 or not texts:
            raise ValueError("Provide nonempty texts and a positive batch size")
        tokenizer = self.model.tokenizer
        prompt = self.model.prompts["Classification"]
        for text in texts:
            tokens = tokenizer(prompt + text, truncation=False, add_special_tokens=True)[
                "input_ids"
            ]
            if len(tokens) > self.model.max_seq_length:
                raise ValueError(
                    "Reader token limit exceeded; lower task max_chars and reprepare. "
                    "Silent truncation is disabled."
                )
        values = self.model.encode(
            texts,
            prompt_name="Classification",
            batch_size=batch_size,
            normalize_embeddings=False,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        if values.shape != (len(texts), 768) or not np.isfinite(values).all() or (norms == 0).any():
            raise ValueError("Invalid reader output")
        return values / norms


def embed_dataset(dataset, output, *, cache, device="auto", offline=False, batch_size=8, threads=4):
    manifest, rows = load_dataset(dataset)
    output, cache = Path(output), Path(cache)
    if output.exists():
        raise ValueError("Embedding output already exists; choose a fresh path")
    cache.parent.mkdir(parents=True, exist_ok=True)
    texts = [row["text"] for row in rows]
    labels = manifest["task"]["labels"]
    extras = [manifest["task"]["instructions"], *labels.values()]
    all_texts = [*texts, *extras]
    keys = [fingerprint([profile(), text]) for text in all_texts]
    unique = dict(zip(keys, all_texts, strict=True))
    start = time.perf_counter()
    reader = None
    with sqlite3.connect(cache) as db:
        db.execute("CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, value BLOB)")
        known = {}
        for key in unique:
            found = db.execute("SELECT value FROM embeddings WHERE key=?", (key,)).fetchone()
            if found:
                known[key] = np.frombuffer(found[0], dtype=np.float32).copy()
        missing = [key for key in unique if key not in known]
        if missing:
            reader = Reader(device=device, offline=offline, threads=threads)
        for offset in range(0, len(missing), batch_size):
            batch = missing[offset : offset + batch_size]
            values = reader.encode([unique[key] for key in batch], batch_size=batch_size)
            for key, vector in zip(batch, values, strict=True):
                db.execute("INSERT INTO embeddings VALUES (?,?)", (key, vector.tobytes()))
                known[key] = vector
            db.commit()
        vectors = np.stack([known[key] for key in keys])
    output.mkdir(parents=True)
    np.savez(
        output / "vectors.npz",
        states=vectors[: len(rows)],
        question=vectors[len(rows)],
        options=vectors[len(rows) + 1 :],
        ids=np.asarray([row["id"] for row in rows]),
    )
    info = {
        "format": 1,
        "dataset_sha256": manifest["rows_sha256"],
        "task_sha256": fingerprint(manifest["task"]),
        "profile": profile(),
        "vectors_sha256": file_digest(output / "vectors.npz"),
        "telemetry": {
            "rows": len(rows),
            "unique_texts": len(unique),
            "cache_hits": len(unique) - len(missing),
            "cache_misses": len(missing),
            "device": reader.device if reader else "cache-only",
            "load_seconds": reader.load_seconds if reader else 0,
            "wall_seconds_including_load": time.perf_counter() - start,
            "batch_size": batch_size,
        },
    }
    write_json(output / "manifest.json", info)
    return info


def load_embeddings(path, manifest, rows):
    path = Path(path)
    info = read_json(path / "manifest.json")
    if (
        info["dataset_sha256"] != manifest["rows_sha256"]
        or info["task_sha256"] != fingerprint(manifest["task"])
        or info["profile"] != profile()
        or file_digest(path / "vectors.npz") != info["vectors_sha256"]
    ):
        raise ValueError("Embedding artifact does not match the dataset/task/profile/checksum")
    with np.load(path / "vectors.npz", allow_pickle=False) as archive:
        values = {key: archive[key] for key in archive.files}
    if values["ids"].tolist() != [row["id"] for row in rows]:
        raise ValueError("Embedding rows do not match dataset row order")
    return info, values
