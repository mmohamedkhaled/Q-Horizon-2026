"""The shared evaluation protocol. Every reported number comes from here.

For each seed, the data is split with stratified K-fold. Inside every fold:

1. (optional) tuning: ``n_trials`` random hyperparameter draws, each trained on
   75% of the TRAINING fold and scored on the other 25%. The test fold is never
   seen. Every model gets the same ``n_trials``.
2. the preprocessor (scaling, PCA, rescaling to angles) is fitted on the
   training fold only;
3. the model is trained with the chosen hyperparameters and scored on the test fold.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import ParameterSampler, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from data import make_preprocessor
from decisions import DecisionPolicy, apply_policy, decision_metrics, select_threshold, selection_score
from resources import estimate_resources

DEFAULT_SEEDS = (0, 1, 2)
DEFAULT_N_TRIALS = 10


def count_params(model: BaseEstimator) -> float:
    """Trainable-parameter count where it is well defined, else NaN."""
    if hasattr(model, "n_params_"):
        return float(model.n_params_)
    if hasattr(model, "coef_") and hasattr(model, "intercept_") and not hasattr(model, "support_"):
        return float(np.size(model.coef_) + np.size(model.intercept_))
    return float("nan")  # e.g. kernel SVMs are non-parametric


def _pipeline(model_factory, seed, n_components, angle_max, params=None,
              preprocess: bool = True, preprocessor_factory=None) -> Pipeline:
    model = model_factory(seed)
    if params:
        model.set_params(**params)
    prep = (preprocessor_factory() if preprocessor_factory is not None else
            make_preprocessor(n_components, angle_max) if preprocess else "passthrough")
    return Pipeline([("prep", prep), ("model", model)])


def tune(model_factory, X, y, *, seed, n_components, angle_max, param_space, n_trials,
         preprocess: bool = True, preprocessor_factory=None, selection_metric="accuracy",
         time_ordered: bool = False):
    """Random search on an inner split of the training data. Returns the best params."""
    fit_idx, val_idx = _holdout_indices(y, 0.25, seed, time_ordered)
    X_in, X_val, y_in, y_val = X[fit_idx], X[val_idx], y[fit_idx], y[val_idx]
    best, best_score = None, -float("inf")
    for params in ParameterSampler(param_space, n_iter=n_trials, random_state=seed):
        pipe = _pipeline(model_factory, seed, n_components, angle_max, params, preprocess,
                         preprocessor_factory)
        pipe.fit(X_in, y_in)
        score = selection_score(y_val, pipe.decision_function(X_val), selection_metric)
        if score > best_score:
            best, best_score = params, score
    return best


def _holdout_indices(y, fraction, seed, time_ordered=False):
    indices = np.arange(len(y))
    if time_ordered:
        boundary = int(np.floor(len(y) * (1 - fraction)))
        a, b = indices[:boundary], indices[boundary:]
    else:
        a, b = train_test_split(indices, test_size=fraction, stratify=y, random_state=seed)
    if not len(a) or not len(b) or len(np.unique(y[a])) != 2 or len(np.unique(y[b])) != 2:
        raise ValueError("fit and validation/calibration partitions must each contain both classes")
    return a, b


def _subsample(train_idx, y, size, seed):
    """Stratified subsample of the training indices (for learning curves)."""
    if size is None or size >= len(train_idx):
        return train_idx
    sub, _ = train_test_split(train_idx, train_size=size, stratify=y[train_idx], random_state=seed)
    return sub


def evaluate(
    model_factory: Callable[[int], BaseEstimator],
    X: np.ndarray,
    y: np.ndarray,
    *,
    name: str,
    dataset: str,
    n_components: int | None,
    angle_max: float = np.pi,
    seeds=DEFAULT_SEEDS,
    n_splits: int = 5,
    param_space: dict | None = None,
    n_trials: int = DEFAULT_N_TRIALS,
    train_size: int | None = None,
    eval_modes: tuple | None = None,
    preprocess: bool = True,
    extra_test: dict | None = None,
    selection_metric: str = "accuracy",
    preprocessor_factory=None,
    policies: tuple[DecisionPolicy, ...] | None = None,
    calibration_fraction: float = 0.2,
    split_factory=None,
    time_ordered: bool = False,
    test_perturbations: dict | None = None,
    prediction_rows: list | None = None,
) -> pd.DataFrame:
    """Score one model under the shared protocol. Returns one row per (seed, fold).

    ``eval_modes`` (quantum models only): after training once, score the same
    trained model under each mode ("exact", "shots", "noisy"); one row per mode.
    ``preprocess=False`` passes X to the model untouched (D3: X holds quantum
    states, and each model does its own measuring).
    ``extra_test`` = {"name": (X, y)}: also score each trained model on these
    fixed extra sets (never used for training); rows get ``test_set=name``.

    Application policies reserve a calibration partition, never refit on it,
    and freeze their thresholds before seeing test outcomes. ``split_factory``
    takes a seed and returns disjoint (train, test) index pairs; chronological
    datasets must be sorted before calling with ``time_ordered=True``.
    ``prediction_rows`` optionally collects individual held-out predictions.
    """
    X, y = np.asarray(X), np.asarray(y)
    if X.ndim != 2 or y.shape != (len(X),) or set(np.unique(y)) != {-1, 1}:
        raise ValueError("expected a feature matrix and binary +/-1 labels")
    if policies is not None and (not policies or len({p.name for p in policies}) != len(policies)):
        raise ValueError("policies must have distinct names and cannot be empty")
    if not 0 < calibration_fraction < 1:
        raise ValueError("calibration_fraction must be between zero and one")
    active_policies = policies or (DecisionPolicy("default"),)
    rows = []
    for seed in seeds:
        splits = (split_factory(seed) if split_factory is not None else
                  StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, y))
        for fold, (tr, te) in enumerate(splits):
            tr, te = np.asarray(tr, dtype=int), np.asarray(te, dtype=int)
            if np.intersect1d(tr, te).size:
                raise ValueError("training and test indices overlap")
            if time_ordered and (np.any(np.diff(tr) < 0) or tr.max() >= te.min()):
                raise ValueError("chronological split must put all training rows before test rows")
            tr = _subsample(tr, y, train_size, seed)
            if time_ordered:
                tr = np.sort(tr)
            outer_train = tr.copy()
            cal = None
            if policies is not None:
                fit_idx, cal_idx = _holdout_indices(y[tr], calibration_fraction, seed, time_ordered)
                tr, cal = tr[fit_idx], tr[cal_idx]

            t0 = time.perf_counter()
            params = None
            if param_space:
                params = tune(model_factory, X[tr], y[tr], seed=seed, n_components=n_components,
                              angle_max=angle_max, param_space=param_space, n_trials=n_trials,
                              preprocess=preprocess, preprocessor_factory=preprocessor_factory,
                              selection_metric=selection_metric, time_ordered=time_ordered)
            tune_time = time.perf_counter() - t0

            pipe = _pipeline(model_factory, seed, n_components, angle_max, params, preprocess,
                             preprocessor_factory)
            t0 = time.perf_counter()
            pipe.fit(X[tr], y[tr])
            train_time = time.perf_counter() - t0

            cal_scores = pipe.decision_function(X[cal]) if cal is not None else None
            thresholds = {p.name: select_threshold(y[cal], cal_scores, p)
                          if cal is not None else p.value for p in active_policies}

            test_sets = {"cv_fold": (X[te], y[te]), **(extra_test or {})}
            for condition, transform in (test_perturbations or {}).items():
                if condition in test_sets:
                    raise ValueError(f"duplicate test condition: {condition}")
                test_sets[condition] = (transform(X[te], X[tr], seed + 1009 * fold), y[te])
            for mode in eval_modes or (None,):
                if mode is not None:
                    pipe.set_params(model__eval_mode=mode)
                for test_name, (X_te, y_te) in test_sets.items():
                    t0 = time.perf_counter()
                    scores = pipe.decision_function(X_te)
                    infer_time = time.perf_counter() - t0
                    model = pipe.named_steps["model"]
                    batch_predictions = []
                    if prediction_rows is not None and test_name == "cv_fold":
                        batch_predictions = [
                            {"dataset": dataset, "model": name, "seed": seed, "fold": fold,
                             "eval_mode": mode or "exact", "test_set": test_name,
                             "sample_index": int(idx), "label": int(label), "score": float(score)}
                            for idx, label, score in zip(te, y_te, scores)]
                    for policy in active_policies:
                        threshold = thresholds[policy.name]
                        y_pred = apply_policy(scores, policy, threshold)
                        row = {
                            "dataset": dataset,
                            "model": name,
                            "n_features": n_components if n_components is not None else X.shape[1],
                            "seed": seed,
                            "fold": fold,
                            "eval_mode": mode or "exact",
                            "test_set": test_name,
                            "n_train": len(tr),
                            "n_test": len(y_te),
                            **decision_metrics(y_te, scores, y_pred, fp_cost=policy.fp_cost,
                                               fn_cost=policy.fn_cost),
                            "train_time_s": train_time,
                            "tune_time_s": tune_time,
                            "infer_time_s": infer_time,
                            "n_params": count_params(model),
                            "n_trials": n_trials if param_space else 0,
                            "params": repr(params) if params else "",
                            "selection_metric": selection_metric,
                            "policy": policy.name, "policy_kind": policy.kind,
                            "policy_value": policy.value, "threshold": threshold,
                            "fp_cost": policy.fp_cost, "fn_cost": policy.fn_cost,
                            "n_calibration": 0 if cal is None else len(cal),
                            "time_ordered": time_ordered,
                            **estimate_resources(model, len(tr), len(y_te)),
                        }
                        rows.append(row)
                        for record, prediction in zip(batch_predictions, y_pred):
                            record[f"prediction_{policy.name}"] = int(prediction)
                    if prediction_rows is not None:
                        prediction_rows.extend(batch_predictions)
    return pd.DataFrame(rows)


def learning_curve(model_factory, X, y, *, sizes, **kwargs) -> pd.DataFrame:
    """``evaluate`` at several training-set sizes. The test folds stay the same."""
    frames = []
    for size in sizes:
        df = evaluate(model_factory, X, y, train_size=size, **kwargs)
        df["train_size"] = size
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def summarize(df: pd.DataFrame, extra_keys=()) -> pd.DataFrame:
    """Mean +/- std per (dataset, model, n_features) across all seeds and folds."""
    keys = ["dataset", "model", "n_features", *extra_keys]
    metrics = ["accuracy", "f1", "roc_auc", "train_time_s"]
    agg = df.groupby(keys)[metrics].agg(["mean", "std"])
    out = pd.DataFrame(index=agg.index)
    for m in metrics:
        out[m] = [f"{mu:.3f} +/- {sd:.3f}" for mu, sd in zip(agg[(m, "mean")], agg[(m, "std")])]
    out["n_params"] = df.groupby(keys)["n_params"].median()
    return out.reset_index()
