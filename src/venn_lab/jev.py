import ast
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from .embedding import load_embeddings
from .retrieval import nearest_indices
from .storage import (
    fingerprint,
    load_dataset,
    read_json,
    read_jsonl,
    require_public,
    write_json,
    write_jsonl,
)

ENDPOINT = "https://api.typesafe.ai/v1/systemone"


def load_api_key(path=None):
    if path:
        text = Path(path).read_text(encoding="utf-8").strip()
        try:
            nodes = ast.parse(text).body
        except SyntaxError:
            nodes = []
        candidates = []
        for node in nodes:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                if any(
                    isinstance(target, ast.Name)
                    and target.id.lower()
                    in ("api_key", "jev_api_key", "typesafe_api_key", "openai_api_key")
                    for target in node.targets
                ):
                    candidates.append(node.value.value)
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                candidates.append(node.value.value)
        if len(candidates) == 1 and isinstance(candidates[0], str):
            key = candidates[0]
        else:
            key = text
    else:
        key = os.environ.get("TYPESAFE_API_KEY") or os.environ.get("JEV_API_KEY") or ""
    if not key or any(character.isspace() for character in key) or len(key) > 8192:
        raise ValueError(
            "Provide a raw key file, a constant API_KEY assignment, or TYPESAFE_API_KEY"
        )
    return key


def available_models(key_file=None):
    key = load_api_key(key_file)
    request = urllib.request.Request(
        "https://api.typesafe.ai/v1/models", headers={"Authorization": f"Bearer {key}"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def validate_answer(response, labels):
    answer = response["answers"]["category"]
    p = answer["probabilities"]
    if set(p) != set(labels):
        raise ValueError("Jev probability keys do not match the requested labels")
    values = list(p.values())
    if (
        any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values)
        or not np.isfinite(values).all()
        or any(v < 0 or v > 1 for v in values)
        or abs(sum(values) - 1) > 1e-5
    ):
        raise ValueError("Invalid Jev probabilities")
    choice = answer["choice"]
    if choice not in labels or p[choice] < max(values) - 1e-7:
        raise ValueError("Jev choice disagrees with its probability distribution")
    if not isinstance(response.get("model"), str) or not response["model"]:
        raise ValueError("Jev did not identify its resolved model")
    usage = response.get("usage", {})
    if any(
        type(usage.get(key)) is not int or usage[key] < 0
        for key in ("input_tokens", "output_tokens")
    ):
        raise ValueError("Jev returned invalid token usage")
    return {
        "prediction": choice,
        "probabilities": p,
        "resolved_model": response["model"],
        "usage": usage,
    }


def latest_events(path):
    if not Path(path).exists():
        return {}
    return {row["key"]: row for row in read_jsonl(path)}


def append_event(path, row):
    with Path(path).open("a", encoding="utf-8") as target:
        target.write(json.dumps(row, allow_nan=False) + "\n")
        target.flush()
        os.fsync(target.fileno())


def plan(dataset, embeddings, output, *, model, mode="both", limit=20, neighbors=3):
    manifest, rows = load_dataset(dataset)
    require_public(manifest)
    if not model or not 1 <= limit <= 10000 or mode not in ("both", "zero-shot", "retrieval"):
        raise ValueError("Specify a model, a positive limit <=10000, and a valid mode")
    embedding_info, vectors = load_embeddings(embeddings, manifest, rows)
    train_indices = [i for i, row in enumerate(rows) if row["split"] == "train"]
    test_indices = [i for i, row in enumerate(rows) if row["split"] == "test"]
    test_indices.sort(key=lambda i: fingerprint([manifest["seed"], "jev-test", rows[i]["id"]]))
    test_indices = test_indices[:limit]
    train_vectors = vectors["states"][train_indices]
    modes = ("zero-shot", "retrieval") if mode == "both" else (mode,)
    requests = []
    for index in test_indices:
        for condition in modes:
            state = {"query_complaint": rows[index]["text"]}
            evidence = []
            if condition == "retrieval":
                selected = nearest_indices(vectors["states"][index], train_vectors, neighbors)
                evidence = [rows[train_indices[i]]["id"] for i in selected]
                state["historical_examples"] = [
                    {
                        "id": rows[train_indices[i]]["id"],
                        "text": rows[train_indices[i]]["text"],
                        "label": rows[train_indices[i]]["label"],
                    }
                    for i in selected
                ]
            request = {
                "model": model,
                "state": state,
                "questions": {
                    "category": {
                        "type": "choice",
                        "instructions": manifest["task"]["instructions"],
                        "criteria": manifest["task"]["labels"],
                    }
                },
            }
            requests.append(
                {
                    "key": fingerprint([rows[index]["id"], condition, request]),
                    "id": rows[index]["id"],
                    "condition": condition,
                    "evidence_ids": evidence,
                    "request": request,
                }
            )
    metadata = {
        "format": 1,
        "privacy": manifest["privacy"],
        "source": manifest["source"],
        "dataset_sha256": manifest["rows_sha256"],
        "task_sha256": fingerprint(manifest["task"]),
        "embedding_sha256": embedding_info["vectors_sha256"],
        "requested_model": model,
        "mode": mode,
        "neighbors": neighbors,
        "test_ids": [rows[i]["id"] for i in test_indices],
        "planned_requests": len(requests),
        "request_fingerprint": fingerprint(requests),
        "information_access": (
            "Venn is fitted on train archive; retrieval-Jev can retrieve from the same archive. "
            "This compares deployment strategies, not isolated architecture under identical adaptation."
        ),
    }
    output = Path(output)
    if (output / "plan.json").exists():
        if read_json(output / "plan.json") != metadata:
            raise ValueError("Existing Jev plan differs; choose another output directory")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_jsonl(output / "requests.jsonl", requests)
        write_json(output / "plan.json", metadata)
    return metadata, requests


def execute(output, *, allow_public_api=False, max_requests=0, key_file=None, transport=None):
    output = Path(output)
    metadata = read_json(output / "plan.json")
    require_public(metadata)
    if not allow_public_api or max_requests < 1:
        raise ValueError(
            "Live Jev needs --allow-public-api and an explicit positive --max-requests"
        )
    requests = list(read_jsonl(output / "requests.jsonl"))
    if fingerprint(requests) != metadata["request_fingerprint"]:
        raise ValueError("Jev request plan was modified")
    key = load_api_key(key_file)
    events_path = output / "results.jsonl"
    previous = latest_events(events_path)
    labels = requests[0]["request"]["questions"]["category"]["criteria"]
    for item in requests:
        if item["key"] in previous:
            continue
        if len(previous) >= max_requests:
            break
        event = {
            "key": item["key"],
            "id": item["id"],
            "condition": item["condition"],
            "evidence_ids": item["evidence_ids"],
            "status": "started",
        }
        # Reserve before transmission: an interrupted/uncertain request is never silently billed again.
        append_event(events_path, event)
        start = time.perf_counter()
        try:
            if transport:
                response = transport(item["request"])
            else:
                request = urllib.request.Request(
                    ENDPOINT,
                    data=json.dumps(item["request"]).encode(),
                    headers={
                        "Authorization": f"Bearer {key}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=90) as result:
                    response = json.load(result)
            answer = validate_answer(response, labels)
            event = {**event, **answer, "status": "ok"}
        except urllib.error.HTTPError as error:
            event = {**event, "status": "error", "error": f"HTTP {error.code}"}
        except (OSError, ValueError, KeyError, TypeError) as error:
            event = {**event, "status": "error", "error": type(error).__name__}
        event["latency_seconds"] = time.perf_counter() - start
        append_event(events_path, event)
        previous[item["key"]] = event
    summary = {
        "planned": len(requests),
        "attempted_including_uncertain": len(previous),
        "successful": sum(event["status"] == "ok" for event in previous.values()),
        "failed_or_uncertain": sum(event["status"] != "ok" for event in previous.values()),
        "max_requests_total": max_requests,
        "usage": {
            key: sum(event.get("usage", {}).get(key, 0) for event in previous.values())
            for key in ("input_tokens", "output_tokens")
        },
        "resolved_models": sorted(
            {event["resolved_model"] for event in previous.values() if event["status"] == "ok"}
        ),
        "pricing": "Not estimated. Check provider billing; errors/timeouts may also incur charges.",
    }
    write_json(output / "execution.json", summary)
    return summary
