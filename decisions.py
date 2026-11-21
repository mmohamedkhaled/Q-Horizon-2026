"""Operational decisions from ranking scores, without treating scores as probabilities.

Thresholds are selected on a separate calibration partition. Capacity policies
rank an incoming batch without using its labels. Ties use stable input order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


@dataclass(frozen=True)
class DecisionPolicy:
    name: str
    kind: str = "threshold"
    value: float = 0.0
    fp_cost: float = 1.0
    fn_cost: float = 1.0

    def __post_init__(self):
        if self.kind not in {"threshold", "capacity", "recall", "cost"}:
            raise ValueError(f"unknown policy kind: {self.kind}")
        if not np.isfinite(self.value):
            raise ValueError("policy value must be finite")
        if self.kind in {"capacity", "recall"} and not 0 <= self.value <= 1:
            raise ValueError("capacity/recall must be between zero and one")
        if not all(np.isfinite(c) and c >= 0 for c in (self.fp_cost, self.fn_cost)):
            raise ValueError("costs must be finite and nonnegative")


def _validated(y, scores):
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    if y.ndim != 1 or scores.shape != y.shape or not len(y):
        raise ValueError("labels and scores must be nonempty vectors of equal length")
    if not np.isin(y, [-1, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("labels must be +/-1 and scores must be finite")
    return y, scores


def threshold_table(y, scores):
    """All distinct >= threshold decisions, including inspecting nobody.

    Equal scores are always kept together; complexity is O(N log N).
    """
    y, scores = _validated(y, scores)
    order = np.argsort(-scores, kind="stable")
    s, positive = scores[order], (y[order] == 1)
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    tp = np.r_[0, np.cumsum(positive)[ends]]
    selected = np.r_[0, ends + 1]
    thresholds = np.r_[np.nextafter(s[0], np.inf), s[ends]]
    fp, fn = selected - tp, positive.sum() - tp
    return thresholds, tp, fp, fn


def select_threshold(y, scores, policy: DecisionPolicy) -> float:
    if policy.kind == "threshold":
        return policy.value
    if policy.kind == "capacity":
        return float("nan")  # batch ranking has no frozen numerical threshold
    y, scores = _validated(y, scores)
    if len(np.unique(y)) != 2:
        raise ValueError("threshold calibration requires both classes")
    cuts, tp, fp, fn = threshold_table(y, scores)
    if policy.kind == "cost":
        # Thresholds descend: an equal-cost tie chooses fewer interventions.
        return float(cuts[np.argmin(policy.fp_cost * fp + policy.fn_cost * fn)])
    eligible = np.flatnonzero(tp / np.sum(y == 1) >= policy.value)
    return float(cuts[eligible[0]])


def apply_policy(scores, policy: DecisionPolicy, threshold: float) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("scores must be a finite vector")
    if policy.kind == "capacity":
        # Never exceed the stated capacity, even for small batches.
        count = int(np.floor(policy.value * len(scores) + 1e-12))
        pred = np.full(len(scores), -1)
        pred[np.argsort(-scores, kind="stable")[:count]] = 1
        return pred
    return np.where(scores >= threshold, 1, -1)


def decision_metrics(y, scores, pred, *, fp_cost=1.0, fn_cost=1.0) -> dict:
    y, scores = _validated(y, scores)
    pred = np.asarray(pred)
    if pred.shape != y.shape or not np.isin(pred, [-1, 1]).all():
        raise ValueError("predictions must be +/-1 with one prediction per label")
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[-1, 1]).ravel()
    recall = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    precision = tp / (tp + fp) if tp + fp else 0.0
    both = len(np.unique(y)) == 2
    return {
        "accuracy": float(np.mean(y == pred)),
        "f1": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0,
        "roc_auc": float(roc_auc_score(y, scores)) if both else float("nan"),
        "average_precision": float(average_precision_score(y == 1, scores)) if both else float("nan"),
        "balanced_accuracy": float((recall + specificity) / 2),
        "recall": float(recall), "specificity": float(specificity),
        "precision": float(precision), "tn": int(tn), "fp": int(fp),
        "fn": int(fn), "tp": int(tp), "positive_rate": float(np.mean(y == 1)),
        "inspection_rate": float(np.mean(pred == 1)),
        "cost": float(fp_cost * fp + fn_cost * fn),
        "cost_per_case": float((fp_cost * fp + fn_cost * fn) / len(y)),
    }


def selection_score(y, scores, metric: str) -> float:
    if metric == "average_precision":
        return float(average_precision_score(np.asarray(y) == 1, scores))
    if metric == "roc_auc":
        return float(roc_auc_score(y, scores))
    m = decision_metrics(y, scores, np.where(np.asarray(scores) >= 0, 1, -1))
    if metric not in {"accuracy", "balanced_accuracy", "f1"}:
        raise ValueError(f"unsupported selection metric: {metric}")
    return m[metric]
