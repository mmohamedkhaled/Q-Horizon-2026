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
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from data import make_preprocessor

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
              preprocess: bool = True) -> Pipeline:
    model = model_factory(seed)
    if params:
        model.set_params(**params)
    prep = make_preprocessor(n_components, angle_max) if preprocess else "passthrough"
    return Pipeline([("prep", prep), ("model", model)])


def tune(model_factory, X, y, *, seed, n_components, angle_max, param_space, n_trials,
         preprocess: bool = True):
    """Random search on an inner split of the training data. Returns the best params."""
    X_in, X_val, y_in, y_val = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )
    best, best_acc = None, -1.0
    for params in ParameterSampler(param_space, n_iter=n_trials, random_state=seed):
        pipe = _pipeline(model_factory, seed, n_components, angle_max, params, preprocess)
        pipe.fit(X_in, y_in)
        acc = accuracy_score(y_val, pipe.predict(X_val))
        if acc > best_acc:
            best, best_acc = params, acc
    return best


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
) -> pd.DataFrame:
    """Score one model under the shared protocol. Returns one row per (seed, fold).

    ``eval_modes`` (quantum models only): after training once, score the same
    trained model under each mode ("exact", "shots", "noisy"); one row per mode.
    ``preprocess=False`` passes X to the model untouched (D3: X holds quantum
    states, and each model does its own measuring).
    ``extra_test`` = {"name": (X, y)}: also score each trained model on these
    fixed extra sets (never used for training); rows get ``test_set=name``.
    """
    rows = []
    for seed in seeds:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            tr = _subsample(tr, y, train_size, seed)

            t0 = time.perf_counter()
            params = None
            if param_space:
                params = tune(model_factory, X[tr], y[tr], seed=seed, n_components=n_components,
                              angle_max=angle_max, param_space=param_space, n_trials=n_trials,
                              preprocess=preprocess)
            tune_time = time.perf_counter() - t0

            pipe = _pipeline(model_factory, seed, n_components, angle_max, params, preprocess)
            t0 = time.perf_counter()
            pipe.fit(X[tr], y[tr])
            train_time = time.perf_counter() - t0

            test_sets = {"cv_fold": (X[te], y[te]), **(extra_test or {})}
            for mode in eval_modes or (None,):
                if mode is not None:
                    pipe.set_params(model__eval_mode=mode)
                for test_name, (X_te, y_te) in test_sets.items():
                    t0 = time.perf_counter()
                    scores = pipe.decision_function(X_te)
                    y_pred = np.where(scores >= 0, 1, -1)
                    infer_time = time.perf_counter() - t0

                    rows.append(
                        {
                            "dataset": dataset,
                            "model": name,
                            "n_features": n_components if n_components is not None else X.shape[1],
                            "seed": seed,
                            "fold": fold,
                            "eval_mode": mode or "exact",
                            "test_set": test_name,
                            "n_train": len(tr),
                            "n_test": len(y_te),
                            "accuracy": accuracy_score(y_te, y_pred),
                            "f1": f1_score(y_te, y_pred, pos_label=1),
                            "roc_auc": roc_auc_score(y_te, scores),
                            "train_time_s": train_time,
                            "tune_time_s": tune_time,
                            "infer_time_s": infer_time,
                            "n_params": count_params(pipe.named_steps["model"]),
                            "n_trials": n_trials if param_space else 0,
                            "params": repr(params) if params else "",
                        }
                    )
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
