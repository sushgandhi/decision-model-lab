import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, log_loss


def bootstrap_values(values, groups, seed=42, repetitions=1000):
    values = np.asarray(values, dtype=float)
    if not len(values):
        raise ValueError("Cannot bootstrap an empty evaluation")
    groups = np.asarray(groups)
    unique = np.unique(groups)
    indices = [np.flatnonzero(groups == group) for group in unique]
    rng = np.random.default_rng(seed)
    means = [
        float(
            values[
                np.concatenate([indices[i] for i in rng.integers(len(unique), size=len(unique))])
            ].mean()
        )
        for _ in range(repetitions)
    ]
    return [float(value) for value in np.quantile(means, [0.025, 0.975])]


def classification_metrics(rows, predictions, labels):
    if not rows or len(rows) != len(predictions):
        raise ValueError("Predictions must cover a nonempty evaluation slice")
    names = [*labels, "none"]
    lookup = {name: index for index, name in enumerate(names)}
    gold = np.asarray([lookup[row["label"]] for row in rows])
    predicted = np.asarray([lookup[item["prediction"]] for item in predictions])
    p = np.asarray(
        [[item["probabilities"].get(name, 0.0) for name in names] for item in predictions]
    )
    if (
        not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
        or not np.allclose(p.sum(1), 1.0, atol=1e-5, rtol=0)
    ):
        raise ValueError("Invalid probability distribution")
    correct = predicted == gold
    confidence = p[np.arange(len(p)), predicted]
    ece = 0.0
    bins = np.minimum((confidence * 10).astype(int), 9)
    for index in range(10):
        mask = bins == index
        if mask.any():
            ece += float(mask.mean() * abs(correct[mask].mean() - confidence[mask].mean()))
    latencies = [item["latency_seconds"] for item in predictions]
    curve = []
    for threshold in (0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
        answered = (predicted != lookup["none"]) & (confidence >= threshold)
        curve.append(
            {
                "threshold": threshold,
                "coverage": float(answered.mean()),
                "accuracy_on_answered": float(correct[answered].mean()) if answered.any() else None,
                "answered": int(answered.sum()),
            }
        )
    return {
        "n": len(rows),
        "accuracy": float(correct.mean()),
        "accuracy_ci95": bootstrap_values(correct, [row["group_id"] for row in rows]),
        "macro_f1": float(
            f1_score(
                gold, predicted, labels=list(range(len(labels))), average="macro", zero_division=0
            )
        ),
        "log_loss": float(
            log_loss(gold, p / p.sum(1, keepdims=True), labels=list(range(len(names))))
        ),
        "brier": float(np.square(p - np.eye(len(names))[gold]).sum(1).mean()),
        "ece_10_equal_width_bins": ece,
        "latency_ms_p50": float(np.median(latencies) * 1000),
        "latency_ms_p95": float(np.quantile(latencies, 0.95) * 1000),
        "risk_coverage": curve,
        "confusion_labels": names,
        "confusion_matrix": confusion_matrix(gold, predicted, labels=range(len(names))).tolist(),
    }


def paired_accuracy(rows, first, second):
    delta = [
        float(a["prediction"] == row["label"]) - float(b["prediction"] == row["label"])
        for row, a, b in zip(rows, first, second, strict=True)
    ]
    return {
        "n": len(rows),
        "accuracy_delta_first_minus_second": float(np.mean(delta)),
        "paired_group_bootstrap_ci95": bootstrap_values(delta, [row["group_id"] for row in rows]),
    }
