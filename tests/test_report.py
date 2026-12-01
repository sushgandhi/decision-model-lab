import pytest

from venn_lab.report import full_comparison, response_time_table


@pytest.mark.parametrize("difference", [None, "partial", "different-ids"])
def test_full_comparison_never_mixes_test_slices(difference):
    metric = {
        "n": 2,
        "accuracy": 0.5,
        "accuracy_ci95": [0.0, 1.0],
        "macro_f1": 0.5,
        "log_loss": 0.7,
        "ece_10_equal_width_bins": 0.1,
        "latency_ms_p50": 1.0,
        "latency_ms_p95": 2.0,
    }
    entry = {
        "planned_cases": 2,
        "successful": 2,
        "attempted": 2,
        "failed_or_uncertain": 0,
        "metrics": {"jev_zero-shot": metric},
    }
    report = {
        "test_ids": ["one", "two"],
        "metrics": {"tfidf_linear": metric, "venn_trained": metric},
        "jev": {
            "plan": {"test_ids": ["one", "two"]},
            "matched": {"zero-shot": entry},
        },
    }
    if difference == "partial":
        entry["successful"] = 1
    elif difference == "different-ids":
        report["jev"]["plan"]["test_ids"] = ["one", "another"]
    result = full_comparison(report)
    if difference:
        assert result == ""
    else:
        assert "TF-IDF + logistic regression" in result
        assert "Jev zero-shot" in result
        assert "the same 2 held-out cases" in result


@pytest.mark.parametrize("fresh_case", ["complete", "missing", "partial", "different-ids"])
def test_response_times_require_complete_matching_fresh_inputs(fresh_case):
    fresh = {
        "n": 2,
        "test_ids": ["one", "two"],
        "device": "cuda",
        "p50_ms": 24.75,
        "p95_ms": 56.41,
    }
    report = {"test_ids": ["one", "two"], "fresh_input_timing": fresh}
    if fresh_case == "missing":
        report.pop("fresh_input_timing")
    elif fresh_case == "partial":
        fresh.update(n=1, test_ids=["one"])
    elif fresh_case == "different-ids":
        fresh["test_ids"] = ["one", "another"]
    result = response_time_table(
        report,
        {
            "venn_trained": {"latency_ms_p50": 999, "latency_ms_p95": 999},
            "tfidf_linear": {"latency_ms_p50": 0.25, "latency_ms_p95": 0.78},
            "jev_zero-shot": {"latency_ms_p50": 157.15, "latency_ms_p95": 193.71},
        },
    )
    assert "999" not in result
    assert "<td>0.25</td><td>0.78</td>" in result
    assert "<td>157.15</td><td>193.71</td>" in result
    assert "excludes local embedding/search time" in result
    if fresh_case == "complete":
        assert "<td>24.75</td><td>56.41</td>" in result
        assert "Warm reader + head (cuda)" in result
    else:
        assert "<td>n/a</td><td>n/a</td>" in result
        assert "24.75" not in result
