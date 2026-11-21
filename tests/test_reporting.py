import json

import numpy as np
import pandas as pd
import pytest

from decisions import decision_metrics
from make_application_report import load_results, primary_table


def test_operational_recall_weights_cases_instead_of_unequal_folds():
    rows = []
    for y, pred in [(np.r_[1, -np.ones(9)], np.r_[1, -np.ones(9)]),
                    (np.r_[np.ones(9), -1], -np.ones(10))]:
        rows.append({"model": "fixture", "seed": 0, "test_set": "cv_fold", "policy": "recall95",
                     "n_test": len(y), **decision_metrics(y, pred.astype(float), pred)})
    table = primary_table("clinical", pd.DataFrame(rows))
    assert table.loc["fixture", "recall"] == .1
    assert table.loc["fixture", "cost_per_case"] == .45


def test_submission_builder_rejects_quick_results_before_drawing_figures(tmp_path):
    directory = tmp_path / "clinical"
    directory.mkdir()
    (directory / "manifest.json").write_text(json.dumps({"quick": True}))
    with pytest.raises(ValueError, match="quick"):
        load_results(tmp_path)
