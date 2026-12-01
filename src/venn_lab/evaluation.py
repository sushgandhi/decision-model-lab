import time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .embedding import load_embeddings
from .jev import latest_events
from .metrics import classification_metrics, paired_accuracy
from .retrieval import knn_predictions
from .storage import fingerprint, load_dataset, read_json, write_json, write_jsonl
from .training import answers, load_model_metadata, service_for


def tfidf_predictions(train_rows, test_rows, labels, seed):
    start = time.perf_counter()
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True)
    train_vectors = vectorizer.fit_transform([row["text"] for row in train_rows])
    model = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    model.fit(train_vectors, [row["label"] for row in train_rows])
    fit_seconds = time.perf_counter() - start
    result = []
    for row in test_rows:
        start = time.perf_counter()
        p = dict(zip(model.classes_, model.predict_proba(vectorizer.transform([row["text"]]))[0]))
        result.append(
            {
                "prediction": max(p, key=p.get),
                "probabilities": {label: float(p[label]) for label in labels},
                "latency_seconds": time.perf_counter() - start,
            }
        )
    return result, fit_seconds


def evaluate(
    dataset, embeddings, model, output, *, neighbors=3, jev=None, fresh_device=None, fresh_limit=20
):
    manifest, rows = load_dataset(dataset)
    embedding_info, vectors = load_embeddings(embeddings, manifest, rows)
    metadata = load_model_metadata(model)
    if metadata["dataset_sha256"] != manifest["rows_sha256"] or metadata[
        "task_sha256"
    ] != fingerprint(manifest["task"]):
        raise ValueError("Model was fitted on a different dataset or task")
    labels = manifest["task"]["labels"]
    train_indices = [i for i, row in enumerate(rows) if row["split"] == "train"]
    test_indices = [i for i, row in enumerate(rows) if row["split"] == "test"]
    train_rows = [rows[i] for i in train_indices]
    test_rows = [rows[i] for i in test_indices]
    test_vectors = vectors["states"][test_indices]
    train_vectors = vectors["states"][train_indices]
    service = service_for(model)
    predictions = {
        "venn_trained": answers(service, metadata, test_vectors),
        "venn_generic": answers(service, metadata, test_vectors, generic=True),
        "knn": knn_predictions(test_vectors, train_vectors, train_rows, labels, neighbors),
    }
    predictions["tfidf_linear"], tfidf_seconds = tfidf_predictions(
        train_rows, test_rows, labels, manifest["seed"]
    )
    handle = service.register_index(
        train_vectors.tolist(),
        [row["id"] for row in train_rows],
        [row["label"] for row in train_rows],
    )
    nearest = []
    for vector in test_vectors:
        start = time.perf_counter()
        result = service.decide(
            {
                "state": {"vector": vector.tolist()},
                "questions": {
                    "category": {"type": "NearestReference", "index_ref": handle, "k": neighbors}
                },
            }
        )["answers"]["category"]
        nearest.append(
            {
                "prediction": result["answer"],
                "probabilities": result["probabilities"],
                "latency_seconds": time.perf_counter() - start,
                "evidence_ids": result["evidence_ids"],
            }
        )
    predictions["venn_nearest_reference"] = nearest
    report = {
        "format": 1,
        "dataset": manifest,
        "embedding": embedding_info,
        "training": {
            "form": metadata["form"],
            "seconds": metadata["training_seconds"],
            "reload_verified": metadata["reload_verified"],
            "report": metadata["training_report"],
            "venn_commit": metadata["venn_commit"],
            "versions": metadata["versions"],
        },
        "test_ids": [row["id"] for row in test_rows],
        "metrics": {
            name: classification_metrics(test_rows, items, labels)
            for name, items in predictions.items()
        },
        "timing_scope": {
            "venn_trained": "CPU head and Python request overhead; cached vectors; reader excluded",
            "venn_generic": "CPU head and Python request overhead; cached vectors; reader excluded",
            "knn": "CPU exact vector lookup and voting; cached vectors; reader excluded",
            "venn_nearest_reference": "CPU reference lookup; cached vectors; reader excluded",
            "tfidf_linear": "CPU text vectorization and linear prediction",
            "jev": "remote request wall time including network, provider compute, and retrieval context",
        },
        "tfidf_fit_seconds": tfidf_seconds,
        "paired": {
            "trained_minus_generic": paired_accuracy(
                test_rows, predictions["venn_trained"], predictions["venn_generic"]
            ),
            "trained_minus_knn": paired_accuracy(
                test_rows, predictions["venn_trained"], predictions["knn"]
            ),
            "trained_minus_tfidf": paired_accuracy(
                test_rows, predictions["venn_trained"], predictions["tfidf_linear"]
            ),
        },
        "jev": {"status": "not run", "matched": {}},
        "limitations": [
            "Balanced four-product archive sample; not natural traffic prevalence or general reasoning.",
            "Gold labels are consumer-selected products, not independently adjudicated semantic truth.",
            "Template deduplication is heuristic; it cannot establish that all related people/cases are disjoint.",
            "Receipt dates define splits; the archive does not prove historical narrative/label availability dates.",
            "Raw narratives are prefix-limited identically for all methods; truncation counts are recorded.",
            "Public benchmark/pretraining exposure remains unknown; this is not a clean unseen-task claim.",
            "Venn's generic head was trained on other public classification datasets; residual retains it.",
            "Temperature is fitted on calibration rows; no universal calibration or OOD guarantee is claimed.",
            "kNN vote fractions and nearest-reference confidence are not calibrated probabilities.",
            "Head-only timing is NOT end-to-end text timing; compare fresh-input timings separately.",
            "Test risk/coverage curves are descriptive, not a basis for choosing production thresholds.",
            "Jev comparisons are deployment comparisons with archive access, not adaptation-matched model ablations.",
        ],
    }
    if jev:
        plan = read_json(Path(jev) / "plan.json")
        if (
            plan["dataset_sha256"] != manifest["rows_sha256"]
            or plan["task_sha256"] != fingerprint(manifest["task"])
            or plan["embedding_sha256"] != embedding_info["vectors_sha256"]
        ):
            raise ValueError("Jev run does not match this dataset, task and embedding artifact")
        events = latest_events(Path(jev) / "results.jsonl")
        by_id = {row["id"]: i for i, row in enumerate(test_rows)}
        if not set(plan["test_ids"]) <= set(by_id):
            raise ValueError("Jev plan contains non-test IDs")
        report["jev"] = {
            "status": "executed" if events else "planned only; no API calls",
            "plan": plan,
            "matched": {},
            "execution": (
                read_json(Path(jev) / "execution.json")
                if (Path(jev) / "execution.json").exists()
                else None
            ),
        }
        modes = ("zero-shot", "retrieval") if plan["mode"] == "both" else (plan["mode"],)
        for condition in modes:
            attempted = [e for e in events.values() if e["condition"] == condition]
            successful = [e for e in attempted if e["status"] == "ok"]
            successful.sort(key=lambda e: plan["test_ids"].index(e["id"]))
            indices = [by_id[e["id"]] for e in successful]
            subset = [test_rows[i] for i in indices]
            entry = {
                "planned_cases": len(plan["test_ids"]),
                "attempted": len(attempted),
                "successful": len(successful),
                "failed_or_uncertain": len(attempted) - len(successful),
                "resolved_models": sorted({e["resolved_model"] for e in successful}),
                "metrics": {},
                "paired": None,
            }
            if successful:
                entry["metrics"] = {
                    **{
                        name: classification_metrics(subset, [items[i] for i in indices], labels)
                        for name, items in predictions.items()
                    },
                    f"jev_{condition}": classification_metrics(subset, successful, labels),
                }
                entry["paired"] = paired_accuracy(
                    subset, [predictions["venn_trained"][i] for i in indices], successful
                )
                entry["accuracy_counting_failed_attempts_as_wrong"] = sum(
                    e["prediction"] == test_rows[by_id[e["id"]]]["label"] for e in successful
                ) / len(attempted)
            report["jev"]["matched"][condition] = entry
    if fresh_device:
        if not 1 <= fresh_limit <= len(test_rows):
            raise ValueError("fresh-limit must be between 1 and the test row count")
        from .training import Predictor

        predictor = Predictor(model, device=fresh_device, offline=True)
        predictor.predict(["A consumer reports an unexpected credit card fee."])
        if jev:
            selected = [by_id[identifier] for identifier in plan["test_ids"][:fresh_limit]]
        else:
            selected = sorted(
                range(len(test_rows)),
                key=lambda i: fingerprint([manifest["seed"], "fresh-timing", test_rows[i]["id"]]),
            )[:fresh_limit]
        times = []
        for index in selected:
            start = time.perf_counter()
            predictor.predict([test_rows[index]["text"]])
            times.append(time.perf_counter() - start)
        import numpy as np

        report["fresh_input_timing"] = {
            "device": predictor.reader.device,
            "n": len(times),
            "test_ids": [test_rows[i]["id"] for i in selected],
            "batch_size": 1,
            "reader_load_seconds": predictor.reader.load_seconds,
            "p50_ms": float(np.median(times) * 1000),
            "p95_ms": float(np.quantile(times, 0.95) * 1000),
            "scope": "Warm reader, no embedding cache: text embedding plus head and Python overhead; excludes network and startup",
        }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "metrics.json", report)
    write_jsonl(
        output / "predictions.jsonl",
        [
            {
                "id": row["id"],
                "gold": row["label"],
                "methods": {name: p[i] for name, p in predictions.items()},
            }
            for i, row in enumerate(test_rows)
        ],
    )
    from .report import render

    (output / "report.html").write_text(render(report), encoding="utf-8")
    return report
