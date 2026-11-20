"""Diagnostic: why is the VQC's accuracy on D1 lower than its ROC-AUC suggests?

The VQC ranks samples almost as well as the classical models (high AUC) but
its accuracy is several points lower. This script tests one explanation: the
decision threshold. We train with squared error on an output bounded in
[-1, 1], with unbalanced classes (37% malignant), so the natural cut at 0 may
be misplaced. For each fold we compare:

  * accuracy with the usual threshold of 0
  * accuracy with the threshold that is best on the TRAINING scores
    (chosen without looking at test data)
  * the VQC's built-in fixes (``NEW_SETTINGS``): logistic loss, balanced class
    weights, and the training-chosen threshold (which maximizes balanced
    accuracy rather than accuracy)

Default VQC (4 qubits, angle encoding, 2 layers, 30 epochs), seed 0, 5 folds.

    python -m experiments.check_vqc_threshold
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from data import load_d1, make_preprocessor
from experiments.common import ROOT
from models_quantum import VQCClassifier

NEW_SETTINGS = {
    "mse_train_threshold": {"threshold": "train"},
    "logistic": {"loss": "logistic"},
    "logistic_balanced": {"loss": "logistic", "class_weight": "balanced"},
    "logistic_balanced_train_threshold": {"loss": "logistic", "class_weight": "balanced",
                                          "threshold": "train"},
}


def main() -> None:
    X, y = load_d1()
    rows = []
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)):
        prep = make_preprocessor(4).fit(X[tr])
        Ztr, Zte = prep.transform(X[tr]), prep.transform(X[te])
        vqc = VQCClassifier(n_qubits=4, n_layers=2, epochs=30, seed=0).fit(Ztr, y[tr])
        s_tr, s_te = vqc.decision_function(Ztr), vqc.decision_function(Zte)
        cuts = np.sort(s_tr)
        best = cuts[int(np.argmax([accuracy_score(y[tr], np.where(s_tr >= c, 1, -1)) for c in cuts]))]
        row = {
            "fold": fold,
            "accuracy_threshold_0": accuracy_score(y[te], np.where(s_te >= 0, 1, -1)),
            "accuracy_train_chosen_threshold": accuracy_score(y[te], np.where(s_te >= best, 1, -1)),
            "train_chosen_threshold": best,
            "roc_auc": roc_auc_score(y[te], s_te),
            "final_training_loss": vqc.loss_history_[-1],
            "balanced_accuracy_threshold_0": balanced_accuracy_score(y[te], np.where(s_te >= 0, 1, -1)),
        }
        # The built-in options (same circuit and hyperparameters), one at a time and combined.
        for tag, kw in NEW_SETTINGS.items():
            m = VQCClassifier(n_qubits=4, n_layers=2, epochs=30, seed=0, **kw).fit(Ztr, y[tr])
            s = m.decision_function(Zte)
            row[f"accuracy_{tag}"] = accuracy_score(y[te], np.where(s >= 0, 1, -1))
            row[f"balanced_accuracy_{tag}"] = balanced_accuracy_score(y[te], np.where(s >= 0, 1, -1))
            row[f"roc_auc_{tag}"] = roc_auc_score(y[te], s)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "check_vqc_threshold.csv", index=False)
    print(df.round(3).to_string(index=False))
    print("\nmean:", df.drop(columns="fold").mean().round(3).to_dict())


if __name__ == "__main__":
    main()
