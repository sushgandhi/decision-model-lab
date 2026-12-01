import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .embedding import Reader, embed_dataset, load_embeddings
from .rca_data import FAULTS, load_prepared, supervised
from .storage import file_digest, fingerprint, load_dataset, read_json, write_json, write_jsonl
from .training import answers, load_model_metadata, service_for, train


def choose(candidates, probabilities, labels):
    fault_indices = [labels.index(fault) for fault in FAULTS]
    scores = probabilities[:, fault_indices]
    component_index, fault_index = np.unravel_index(np.argmax(scores), scores.shape)
    return {
        "component": candidates[component_index]["component"],
        "fault": list(FAULTS)[fault_index],
        "component_ranking": [
            candidates[i]["component"] for i in np.argsort(-scores.max(axis=1), kind="stable")[:3]
        ],
    }


def fit(data, output, *, device="auto", offline=False):
    manifest, cases, gold = load_prepared(data)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    identity = fingerprint(manifest)
    identity_path = output / "input.json"
    if identity_path.exists() and read_json(identity_path)["prepared_sha256"] != identity:
        raise ValueError("Modeling output belongs to different prepared data")
    write_json(identity_path, {"prepared_sha256": identity})
    candidate_data = supervised(data, output / "candidate-data")
    dataset, rows = load_dataset(candidate_data)
    if dataset["prepared_sha256"] != identity:
        raise ValueError("Candidate dataset belongs to another prepared dataset")
    embedding_path = output / "embeddings"
    if not embedding_path.exists():
        embed_dataset(
            candidate_data,
            embedding_path,
            cache=output / "embedding-cache.sqlite",
            device=device,
            offline=offline,
            batch_size=8,
        )
    _, vectors = load_embeddings(embedding_path, dataset, rows)
    model_path = output / "venn"
    if not model_path.exists():
        train(candidate_data, embedding_path, model_path, folds=3, offline=offline)
    metadata = load_model_metadata(model_path)
    if metadata["dataset_sha256"] != dataset["rows_sha256"]:
        raise ValueError("Venn model belongs to another candidate dataset")
    service = service_for(model_path)
    flattened = [candidate for case in cases for candidate in case["candidates"]]
    features = np.asarray([c["features"] for c in flattened], dtype=float)
    y = np.asarray([r["label"] for r in rows])
    train_mask = np.asarray([r["split"] == "train" for r in rows])
    tree_path = output / "trees.joblib"
    tree_meta_path = output / "trees.json"
    if tree_path.exists():
        tree_meta = read_json(tree_meta_path)
        if (
            tree_meta["prepared_sha256"] != identity
            or file_digest(tree_path) != tree_meta["sha256"]
        ):
            raise ValueError("Tree artifact changed or belongs to different data")
        trees = joblib.load(tree_path)
    else:
        trees = HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=15,
            min_samples_leaf=10,
            learning_rate=0.1,
            early_stopping=False,
            class_weight="balanced",
            random_state=manifest["config"]["seed"],
        )
        start = time.perf_counter()
        trees.fit(features[train_mask], y[train_mask])
        tree_meta = {
            "prepared_sha256": identity,
            "fit_seconds": time.perf_counter() - start,
            "parameters": trees.get_params(),
        }
        joblib.dump(trees, tree_path)
        tree_meta["sha256"] = file_digest(tree_path)
        write_json(tree_meta_path, tree_meta)
        restored = joblib.load(tree_path)
        if not np.allclose(trees.predict_proba(features[:3]), restored.predict_proba(features[:3])):
            raise RuntimeError("Tree reload changed predictions")
    labels = list(dataset["task"]["labels"])
    predictions = []
    offset = 0
    reader = Reader(device=device, offline=offline)
    reader.encode(["warm reader"])
    for case in cases:
        count = len(case["candidates"])
        if case["split"] == "test":
            start = time.perf_counter()
            p = trees.predict_proba(features[offset : offset + count])
            tree_answer = choose(case["candidates"], p, list(trees.classes_))
            tree_answer["latency_seconds"] = time.perf_counter() - start
            start = time.perf_counter()
            fresh = reader.encode([c["text"] for c in case["candidates"]], batch_size=8)
            items = answers(service, metadata, fresh)
            venn_answer = choose(
                case["candidates"],
                np.asarray([[item["probabilities"][label] for label in labels] for item in items]),
                labels,
            )
            venn_answer["latency_seconds"] = time.perf_counter() - start
            if not np.allclose(fresh, vectors["states"][offset : offset + count], atol=1e-5):
                raise RuntimeError("Fresh vectors differ from the pinned cached reader")
            predictions.append(
                {
                    "id": case["id"],
                    "methods": {
                        "venn": venn_answer,
                        "trees": tree_answer,
                    },
                }
            )
        offset += count
    write_jsonl(output / "local-predictions.jsonl", predictions)
    summary = {
        "prepared_sha256": identity,
        "test_cases": len(predictions),
        "venn_fit_seconds": metadata["training_seconds"],
        "trees": tree_meta,
        "reader_load_seconds": reader.load_seconds,
        "device": reader.device,
        "selection_rule": "Largest fault-class probability over all candidate components; not_root excluded.",
        "timing": "From prepared numeric/text evidence: trees CPU predict; Venn fresh warm-reader embeddings + all candidate heads. Raw telemetry preparation, startup and HTTP excluded.",
    }
    write_json(output / "modeling.json", summary)
    return summary
