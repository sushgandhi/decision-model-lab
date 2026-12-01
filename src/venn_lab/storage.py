import hashlib
import json
import os
from pathlib import Path


def digest(value):
    return hashlib.sha256(value).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON at {Path(path).name}:{number}") from error


def write_jsonl(path, rows):
    path = Path(path)
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def load_dataset(path):
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    if file_digest(path / "rows.jsonl") != manifest["rows_sha256"]:
        raise ValueError("Dataset rows changed after preparation; prepare a new dataset")
    rows = list(read_jsonl(path / "rows.jsonl"))
    return manifest, rows


def require_public(manifest):
    if (
        manifest.get("privacy") != "public"
        or manifest.get("source", {}).get("kind") != "official_cfpb_archive"
    ):
        raise ValueError(
            "External transfer refused: this dataset/model is local-only. "
            "The public demo permits only the explicitly prepared CFPB archive."
        )
