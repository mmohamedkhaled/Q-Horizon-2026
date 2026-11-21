import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

from decisions import DecisionPolicy, apply_policy, decision_metrics, select_threshold
from evaluate import evaluate


def test_capacity_respects_budget_even_when_scores_tie():
    policy = DecisionPolicy("inspect", "capacity", .25)
    scores = np.ones(7)
    pred = apply_policy(scores, policy, float("nan"))
    assert np.flatnonzero(pred == 1).tolist() == [0]
    assert np.all(apply_policy(scores, DecisionPolicy("none", "capacity", 0), 0) == -1)
    assert np.all(apply_policy(scores, DecisionPolicy("all", "capacity", 1), 0) == 1)


def test_recall_threshold_keeps_tied_cases_together():
    y = np.array([1, -1, 1, -1])
    scores = np.array([.9, .5, .5, .1])
    p = DecisionPolicy("sensitive", "recall", 1)
    cut = select_threshold(y, scores, p)
    assert cut == .5
    assert apply_policy(scores, p, cut).tolist() == [1, 1, 1, -1]


def test_workshop_threshold_minimizes_actual_cost_including_extreme_decisions():
    y = np.array([-1, 1, -1, 1, -1])
    scores = np.array([.8, .4, .4, -.3, -.8])
    policy = DecisionPolicy("workshop", "cost", fp_cost=10, fn_cost=500)
    cut = select_threshold(y, scores, policy)
    chosen = decision_metrics(y, scores, apply_policy(scores, policy, cut), fp_cost=10, fn_cost=500)["cost"]
    possible = [decision_metrics(y, scores, np.where(scores >= t, 1, -1), fp_cost=10, fn_cost=500)["cost"]
                for t in [-np.inf, -.8, -.3, .4, .8, np.inf]]
    assert chosen == min(possible)


def test_metrics_expose_high_accuracy_with_zero_failure_detection():
    y = np.r_[np.ones(2), -np.ones(98)]
    m = decision_metrics(y, np.zeros(100), -np.ones(100), fp_cost=10, fn_cost=500)
    assert m["accuracy"] == .98
    assert m["recall"] == 0
    assert m["average_precision"] == .02
    assert m["cost"] == 1000
    assert m["tp"] + m["fp"] + m["fn"] + m["tn"] == 100


FIT_ROWS = []


class RecordedClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, seed=0, offset=0):
        self.seed, self.offset = seed, offset

    def fit(self, X, y):
        FIT_ROWS.append(set(np.asarray(X)[:, 0].astype(int)))
        self.classes_ = np.array([-1, 1])
        return self

    def decision_function(self, X):
        return np.sin(np.asarray(X)[:, 0]) + self.offset


def test_test_labels_cannot_change_tuning_thresholds_or_fitted_rows():
    FIT_ROWS.clear()
    X = np.arange(100, dtype=float).reshape(-1, 1)
    y = np.where(np.arange(100) % 3 == 0, 1, -1)
    kwargs = dict(name="recorded", dataset="fixture", n_components=None, preprocess=False,
                  seeds=(0,), split_factory=lambda seed: [(np.arange(80), np.arange(80, 100))],
                  param_space={"offset": [-.2, .2]}, n_trials=2,
                  policies=(DecisionPolicy("recall", "recall", .9),))
    a = evaluate(RecordedClassifier, X, y, **kwargs)
    mutated = y.copy()
    mutated[80:] *= -1
    b = evaluate(RecordedClassifier, X, mutated, **kwargs)
    assert a.threshold.tolist() == b.threshold.tolist()
    assert a.params.tolist() == b.params.tolist()
    assert all(rows.isdisjoint(range(80, 100)) for rows in FIT_ROWS)
    # Calibration IDs are absent even from the final fit; no post-threshold refit.
    assert max(map(len, FIT_ROWS)) == 64


def test_overlapping_and_future_training_splits_are_rejected():
    X = np.arange(40.).reshape(-1, 1)
    y = np.tile([-1, 1], 20)
    kw = dict(name="x", dataset="x", n_components=None, preprocess=False, seeds=(0,))
    with pytest.raises(ValueError, match="overlap"):
        evaluate(RecordedClassifier, X, y,
                 split_factory=lambda seed: [(np.arange(30), np.arange(20, 40))], **kw)
    with pytest.raises(ValueError, match="chronological"):
        evaluate(RecordedClassifier, X, y, time_ordered=True,
                 split_factory=lambda seed: [(np.arange(20, 40), np.arange(20))], **kw)


@pytest.mark.parametrize("kind,value", [("capacity", 1.1), ("recall", -.1), ("unknown", 0)])
def test_invalid_policies_fail_before_training(kind, value):
    with pytest.raises(ValueError):
        DecisionPolicy("bad", kind, value)
