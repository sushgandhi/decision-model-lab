import csv
import io
import re
import subprocess
import zipfile
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path

from .storage import digest, file_digest, fingerprint, write_json, write_jsonl

ARCHIVE_PREFIX = "https://files.consumerfinance.gov/f/documents/CCDB_Export_"
SPLITS = ("train", "calibration", "test")


def day(value):
    value = str(value).strip()
    try:
        return date.fromisoformat(value[:10]).isoformat()
    except ValueError:
        return datetime.strptime(value, "%m/%d/%Y").date().isoformat()


def content_group(text, mode="templates"):
    if mode == "exact":
        return digest(text.encode())
    # Collapse redaction lengths and numbers to catch common complaint templates.
    text = re.sub(r"\bx{2,}\b", "<redacted>", text.casefold())
    text = re.sub(r"\d+", "<number>", text)
    return digest(" ".join(text.split()).encode())


def validate_task(task):
    labels = task.get("labels")
    if (
        not isinstance(labels, dict)
        or not 2 <= len(labels) <= 256
        or any(
            not isinstance(k, str)
            or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", k)
            or k == "none"
            or not isinstance(v, str)
            or not v.strip()
            for k, v in labels.items()
        )
    ):
        raise ValueError(
            "Task needs 2..256 described labels with lowercase identifier keys, not none"
        )
    if not isinstance(task.get("instructions"), str) or not task["instructions"].strip():
        raise ValueError("Task needs nonempty instructions")
    if task.get("deduplication", "exact") not in ("exact", "templates"):
        raise ValueError("deduplication must be exact or templates")
    if (
        not isinstance(task.get("max_chars", 4000), int)
        or not 100 <= task.get("max_chars", 4000) <= 32768
    ):
        raise ValueError("max_chars must be 100..32768")


def download_archive(task, output):
    url = task["archive_url"]
    if not url.startswith(ARCHIVE_PREFIX) or not url.endswith(".zip"):
        raise ValueError("Only official CFPB archive ZIP URLs are supported")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    expected = task.get("archive_sha256")
    if not output.exists():
        temporary = output.with_suffix(".zip.part")
        # CFPB's CDN rejects Python's HTTP client on some networks; curl works there.
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--max-redirs",
                "2",
                "--max-time",
                "300",
                "--max-filesize",
                str(512 * 1024 * 1024),
                "--silent",
                "--show-error",
                "--output",
                str(temporary),
                url,
            ],
            check=True,
        )
        temporary.replace(output)
    actual = file_digest(output)
    if expected and actual != expected:
        raise ValueError("CFPB archive checksum mismatch")
    return actual


def archive_rows(path, products):
    with zipfile.ZipFile(path) as archive:
        members = [
            member for member in archive.infolist() if member.filename.lower().endswith(".csv")
        ]
        if not members:
            raise ValueError("Archive has no CSV member")
        csv.field_size_limit(8 * 1024 * 1024)
        for member in members:
            with archive.open(member) as binary:
                reader = csv.DictReader(io.TextIOWrapper(binary, encoding="utf-8-sig"))
                for source in reader:
                    row = {key.strip().casefold(): value for key, value in source.items() if key}
                    label = products.get(row.get("product", "").strip())
                    text = row.get("consumer complaint narrative", "").strip()
                    if label and text:
                        yield {
                            "id": row["complaint id"].strip(),
                            "text": text,
                            "label": label,
                            "date": day(row["date received"]),
                        }


def import_rows(path):
    path = Path(path)
    if path.suffix.casefold() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)
    elif path.suffix.casefold() == ".jsonl":
        from .storage import read_jsonl

        yield from read_jsonl(path)
    else:
        raise ValueError("Use CSV or JSONL with id,text,label and date or split")


def prepare(rows, task, output, *, source, counts=None, privacy="local-only"):
    validate_task(task)
    max_chars = task.get("max_chars", 4000)
    deduplication = task.get("deduplication", "templates" if privacy == "public" else "exact")
    train_before, test_from = task.get("train_before"), task.get("test_from")
    if train_before or test_from:
        if not train_before or not test_from or day(train_before) >= day(test_from):
            raise ValueError("Set both train_before and test_from, with train_before < test_from")
        train_before, test_from = day(train_before), day(test_from)
    stats = Counter()
    candidates = []
    seen_ids = set()
    for raw in rows:
        stats["input_rows"] += 1
        identifier = raw.get("id")
        if isinstance(identifier, bool) or not isinstance(identifier, (str, int)):
            raise ValueError("id must be a nonempty string or integer")
        identifier = str(identifier).strip()
        if not isinstance(raw.get("text"), str):
            raise ValueError("text must be a nonempty string, not null or another JSON type")
        text = raw["text"].strip()
        label = raw.get("label")
        if not identifier or not text or not isinstance(label, str) or label not in task["labels"]:
            raise ValueError(
                "Every row needs a unique nonempty id, nonempty text and a declared label"
            )
        if identifier in seen_ids:
            raise ValueError(f"Repeated record ID: {identifier}")
        seen_ids.add(identifier)
        when = day(raw["date"]) if raw.get("date") else None
        split = raw.get("split") or None
        if split is None:
            if not when or not train_before or not test_from:
                raise ValueError("Provide split on every row or dates and both temporal cutoffs")
            split = (
                "train" if when < train_before else "calibration" if when < test_from else "test"
            )
        if split not in SPLITS:
            raise ValueError("split must be train, calibration or test")
        if when and train_before:
            expected = (
                "train" if when < train_before else "calibration" if when < test_from else "test"
            )
            if split != expected:
                raise ValueError("Explicit split conflicts with temporal cutoffs")
        stats["truncated_rows"] += len(text) > max_chars
        text = text[:max_chars]
        key = content_group(text, deduplication)
        candidates.append(
            {
                "id": identifier,
                "text": text,
                "label": label,
                "date": when,
                "split": split,
                "group_id": str(raw.get("group_id") or key),
                "content_group": key,
            }
        )
    if not candidates:
        raise ValueError("No usable narratives; inspect the archive and product mapping")
    by_content = defaultdict(list)
    for row in candidates:
        by_content[row["content_group"]].append(row)
    unique = []
    for group in by_content.values():
        if len({row["label"] for row in group}) > 1:
            if privacy == "local-only":
                raise ValueError("Conflicting labels for duplicate/template text; adjudicate first")
            stats["conflicting_template_rows_removed"] += len(group)
            continue
        if privacy == "local-only" and len({row["split"] for row in group}) > 1:
            raise ValueError("Duplicate/template text crosses splits; repair the private split")
        group.sort(key=lambda row: (SPLITS.index(row["split"]), row["date"] or "", row["id"]))
        unique.append(group[0])
        stats["duplicate_template_rows_removed"] += len(group) - 1
    groups = defaultdict(set)
    for row in candidates:
        groups[row["group_id"]].add(row["split"])
    if any(len(splits) > 1 for splits in groups.values()):
        # Derived template groups may cross dates and were deduplicated above.
        explicit = {
            row["group_id"] for row in candidates if row["group_id"] != row["content_group"]
        }
        if any(len(groups[group]) > 1 for group in explicit):
            raise ValueError("An explicit group_id crosses splits; keep entities together")
    if counts:
        buckets = defaultdict(list)
        for row in unique:
            buckets[row["split"], row["label"]].append(row)
        selected = []
        for split in SPLITS:
            for label in sorted(task["labels"]):
                bucket = buckets[split, label]
                cap = counts[split]
                if cap < 1 or len(bucket) < cap:
                    raise ValueError(
                        f"Need {cap} {split} rows for {label}; only {len(bucket)} available"
                    )
                bucket.sort(key=lambda row: fingerprint([task.get("seed", 42), row["id"]]))
                selected.extend(bucket[:cap])
        unique = selected
    unique.sort(key=lambda row: (SPLITS.index(row["split"]), row["id"]))
    split_counts = {
        split: dict(Counter(row["label"] for row in unique if row["split"] == split))
        for split in SPLITS
    }
    if any(set(values) != set(task["labels"]) for values in split_counts.values()):
        raise ValueError("Every split must contain every declared label")
    if min(split_counts["train"].values()) < 5:
        raise ValueError("Venn needs at least five distinct training examples per label")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / "rows.jsonl", unique)
    manifest = {
        "format": 1,
        "name": task.get("name", "private-data"),
        "privacy": privacy,
        "source": source,
        "task": {
            "instructions": task["instructions"],
            "labels": dict(sorted(task["labels"].items())),
            "max_chars": max_chars,
        },
        "seed": task.get("seed", 42),
        "split_counts": split_counts,
        "temporal_cutoffs": {"train_before": train_before, "test_from": test_from},
        "sampling": "balanced deterministic hash sample" if counts else "all valid unique rows",
        "deduplication": (
            "casefolded whitespace, redaction-length and digit-normalized templates"
            if deduplication == "templates"
            else "exact projected text; explicit group_id for related entities"
        ),
        "statistics": dict(stats),
        "rows_sha256": file_digest(output / "rows.jsonl"),
    }
    write_json(output / "manifest.json", manifest)
    return manifest
