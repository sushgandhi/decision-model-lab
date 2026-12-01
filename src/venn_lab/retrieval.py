import time

import numpy as np


def nearest_indices(query, train_vectors, k):
    if not 1 <= k <= len(train_vectors):
        raise ValueError("neighbors must be between 1 and the number of training rows")
    return np.argsort(-(train_vectors @ query), kind="stable")[:k]


def knn_predictions(queries, train_vectors, train_rows, labels, k=3):
    predictions = []
    for query in queries:
        start = time.perf_counter()
        selected = nearest_indices(query, train_vectors, k)
        p = {label: 0.0 for label in labels}
        for index in selected:
            p[train_rows[index]["label"]] += 1 / k
        winner = max(p, key=p.get)
        predictions.append(
            {
                "prediction": winner,
                "probabilities": p,
                "latency_seconds": time.perf_counter() - start,
                "evidence_ids": [train_rows[index]["id"] for index in selected],
            }
        )
    return predictions
