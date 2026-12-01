import pytest

from venn_lab.metrics import bootstrap_values, classification_metrics, paired_accuracy


def test_abstention_is_an_error_but_not_automatic_coverage():
    rows = [
        {"label": "a", "group_id": "first"},
        {"label": "b", "group_id": "second"},
    ]
    predictions = [
        {
            "prediction": "none",
            "probabilities": {"a": 0.1, "b": 0.1, "none": 0.8},
            "latency_seconds": 0.01,
        },
        {
            "prediction": "b",
            "probabilities": {"a": 0.3, "b": 0.7},
            "latency_seconds": 0.02,
        },
    ]
    result = classification_metrics(rows, predictions, ["a", "b"])
    assert result["accuracy"] == 0.5
    assert result["risk_coverage"][0]["coverage"] == 0.5
    assert result["risk_coverage"][0]["accuracy_on_answered"] == 1
    assert result["ece_10_equal_width_bins"] == pytest.approx(0.55)


def test_group_bootstrap_keeps_related_rows_together():
    assert bootstrap_values([0, 1], ["same", "same"]) == [0.5, 0.5]


def test_paired_comparison_uses_same_cases():
    rows = [{"label": "a", "group_id": "one"}, {"label": "b", "group_id": "two"}]
    first = [{"prediction": "a"}, {"prediction": "b"}]
    second = [{"prediction": "b"}, {"prediction": "a"}]
    result = paired_accuracy(rows, first, second)
    assert result["accuracy_delta_first_minus_second"] == 1
    with pytest.raises(ValueError):
        paired_accuracy(rows, first[:1], second)
