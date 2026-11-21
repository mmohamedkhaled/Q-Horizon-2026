"""Analysis of saved held-out predictions; never fits or selects a model.

Bootstrap intervals condition on fitted models and the observed test population.
Repeated seeds are averaged within each case before resampling, so repeated
predictions are not falsely counted as independent patients or trucks. Optional
circular time blocks allow local dependence in the chronological SECOM holdout.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def paired_case_bootstrap(candidate, reference, *, policy, metric, fp_cost=1, fn_cost=1,
                          draws=2000, seed=0, block_size=None):
    keys = ["seed", "fold", "sample_index"]
    column = f"prediction_{policy}"
    cols = [*keys, "label", column]
    merged = candidate[cols].merge(reference[cols], on=keys, how="outer",
                                    validate="one_to_one", suffixes=("_a", "_b"), indicator=True)
    if not (merged._merge == "both").all() or not np.array_equal(merged.label_a, merged.label_b):
        raise ValueError("paired comparison requires identical held-out cases and labels")
    y = merged.label_a.to_numpy()
    a, b = merged[f"{column}_a"].to_numpy(), merged[f"{column}_b"].to_numpy()
    if metric == "recall":
        delta = ((a == 1).astype(float) - (b == 1).astype(float)) * (y == 1)
        keep = y == 1 if block_size is None else np.ones(len(y), dtype=bool)
    elif metric == "cost_per_case":
        cost_a = fp_cost * ((a == 1) & (y == -1)) + fn_cost * ((a == -1) & (y == 1))
        cost_b = fp_cost * ((b == 1) & (y == -1)) + fn_cost * ((b == -1) & (y == 1))
        delta, keep = cost_a - cost_b, np.ones(len(y), dtype=bool)
    else:
        raise ValueError("supported paired metrics: recall, cost_per_case")
    cases = (pd.DataFrame({"case": merged.sample_index.to_numpy()[keep], "label": y[keep],
                           "delta": delta[keep]}).groupby("case").agg({"label": "first", "delta": "mean"}))
    if cases.empty:
        raise ValueError("no eligible paired cases")
    rng = np.random.default_rng(seed)
    groups = [g.delta.to_numpy() for _, g in cases.groupby("label")]
    estimates = np.empty(draws)
    if block_size is None:
        for i in range(draws):
            estimates[i] = sum(rng.choice(values, len(values), replace=True).sum() for values in groups) / len(cases)
        method = "paired_stratified_case_bootstrap"
    else:
        if not isinstance(block_size, int) or not 1 <= block_size <= len(cases):
            raise ValueError("block_size must be an integer between 1 and the number of cases")
        values, positive = cases.delta.to_numpy(), (cases.label.to_numpy() == 1)
        for i in range(draws):
            starts = rng.integers(0, len(cases), size=int(np.ceil(len(cases) / block_size)))
            indices = ((starts[:, None] + np.arange(block_size)) % len(cases)).ravel()[:len(cases)]
            denominator = positive[indices].sum() if metric == "recall" else len(indices)
            estimates[i] = values[indices].sum() / denominator if denominator else np.nan
        method = f"paired_circular_block_bootstrap; block_size={block_size}"
    valid = estimates[np.isfinite(estimates)]
    if not len(valid):
        raise ValueError("no bootstrap samples contain eligible cases")
    low, high = np.quantile(valid, [.025, .975])
    point = cases.loc[cases.label == 1, "delta"].mean() if metric == "recall" else cases.delta.mean()
    return {"difference": float(point), "ci_low": float(low), "ci_high": float(high),
            "n_unique_cases": len(cases), "n_prediction_pairs": len(merged),
            "method": method + "; seeds averaged within case; conditional on fitted models"}


def capture_curve(predictions, fractions):
    """Rank each operational test batch separately; aggregate counts per seed."""
    rows = []
    for (model, seed), run in predictions.groupby(["model", "seed"]):
        positives = int((run.label == 1).sum())
        for fraction in fractions:
            detected, inspected, total = 0, 0, 0
            for _, batch in run.groupby("fold"):
                ordered = batch.sort_values("score", ascending=False, kind="stable")
                k = int(np.floor(fraction * len(batch) + 1e-12))
                detected += int((ordered.head(k).label == 1).sum())
                inspected += k
                total += len(batch)
            rows.append({"model": model, "seed": seed, "capacity": fraction,
                         "inspection_rate": inspected / total,
                         "recall": detected / positives if positives else np.nan})
    return pd.DataFrame(rows)
