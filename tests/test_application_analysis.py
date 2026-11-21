import numpy as np
import pandas as pd
import pytest

from application_analysis import paired_case_bootstrap


def test_bootstrap_counts_repeated_seeds_as_same_cases():
    a = pd.DataFrame({"seed": np.repeat([0, 1, 2], 4), "fold": 0,
                      "sample_index": np.tile(np.arange(4), 3),
                      "label": np.tile([1, 1, -1, -1], 3),
                      "prediction_p": np.tile([1, -1, -1, -1], 3)})
    b = a.copy()
    b.prediction_p = np.tile([-1, -1, -1, -1], 3)
    result = paired_case_bootstrap(a, b, policy="p", metric="recall", draws=100)
    assert result["n_unique_cases"] == 2
    assert result["n_prediction_pairs"] == 12
    assert result["difference"] == .5
    assert 0 <= result["ci_low"] <= result["ci_high"] <= 1


def test_unpaired_predictions_cannot_silently_enter_comparison():
    a = pd.DataFrame({"seed": [0, 0], "fold": [0, 0], "sample_index": [0, 1],
                      "label": [1, -1], "prediction_p": [1, -1]})
    with pytest.raises(ValueError, match="identical"):
        paired_case_bootstrap(a, a.iloc[:1], policy="p", metric="recall")


def test_temporal_blocks_retain_negative_cases_and_normalize_recall_by_positives():
    a = pd.DataFrame({"seed": 0, "fold": 0, "sample_index": range(12),
                      "label": [1, -1, -1] * 4, "prediction_p": [1, -1, -1] * 4})
    b = a.copy()
    b.prediction_p = -1
    result = paired_case_bootstrap(a, b, policy="p", metric="recall", block_size=3, draws=100)
    assert result["n_unique_cases"] == 12
    assert result["difference"] == 1
    assert result["ci_low"] == result["ci_high"] == 1
    assert "block_size=3" in result["method"]
