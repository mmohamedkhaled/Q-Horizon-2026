"""Fairness check: would standardizing D2 have helped the classical models?

D2 features are passed to every model unchanged (see ``data.make_preprocessor``).
Classical models often like standardized inputs, so this script checks whether
that choice held them back. It also gives the RBF SVM a full grid search, which
is more tuning than the 10 random trials every model gets in the main runs.

    python -m experiments.check_d2_standardization
"""

from __future__ import annotations

import warnings

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import load_d2
from experiments.common import ROOT

MODELS = {
    "logistic_regression": lambda: LogisticRegression(max_iter=1000),
    "svm_rbf_grid_search": lambda: GridSearchCV(
        SVC(), {"C": [0.1, 1, 10, 100, 1000], "gamma": [0.01, 0.1, 1, 10]}, cv=3),
    "mlp_2_hidden": lambda: MLPClassifier((2,), max_iter=2000, random_state=0),
    "mlp_64_hidden": lambda: MLPClassifier((64,), max_iter=3000, random_state=0),
}


def main() -> None:
    warnings.filterwarnings("ignore")
    rows = []
    for n in (2, 3):
        X, y = load_d2(n_features=n, seed=0)
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        for name, make in MODELS.items():
            rows.append({
                "n_features": n, "model": name,
                "accuracy_raw": cross_val_score(make(), X, y, cv=cv).mean(),
                "accuracy_standardized": cross_val_score(
                    make_pipeline(StandardScaler(), make()), X, y, cv=cv).mean(),
            })
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "check_d2_standardization.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
