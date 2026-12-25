"""A3: corrected significance tests for the H1-H6 comparisons, and compute cost.

Pre-registered in ``docs/preregistration_extra.md``. Reads the frozen CSVs only;
nothing is retrained.

Test: Nadeau & Bengio (2003) corrected resampled t-test on paired (seed, fold)
differences. The variance is inflated by (1/J + n_test/n_train) because the
training sets of different folds overlap. Holm correction over the whole family.

    python -m experiments.significance
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "significance"
ALPHA = 0.05
KEYS = ["seed", "fold"]
CLASSICAL = ("logistic_regression", "svm_rbf", "mlp_matched")
SHOTS = 1024


def load(name: str, **filters) -> pd.DataFrame:
    df = pd.read_csv(RES / f"{name}.csv")
    if "eval_mode" in df:
        df = df[df.eval_mode == "exact"]
    if "test_set" in df and "test_set" not in filters:
        df = df[df.test_set == "cv_fold"]
    for k, v in filters.items():
        df = df[df[k] == v]
    return df


def runs(df: pd.DataFrame, model: str) -> pd.DataFrame:
    sub = df[df.model == model]
    if sub.empty:
        raise KeyError(f"no rows for {model}")
    if sub.duplicated(KEYS).any():
        raise ValueError(f"duplicate (seed, fold) rows for {model}")
    return sub.set_index(KEYS)


def corrected_test(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Paired corrected resampled t-test of accuracy(a) - accuracy(b)."""
    joined = a[["accuracy", "n_train", "n_test"]].rename(columns={"accuracy": "accuracy_a"}).join(
        b[["accuracy"]].rename(columns={"accuracy": "accuracy_b"}), how="inner")
    if len(joined) != len(a) or len(joined) != len(b):
        raise ValueError("runs do not pair one to one")
    d = (joined.accuracy_a - joined.accuracy_b).to_numpy()
    J = len(d)
    ratio = float((joined.n_test / joined.n_train).mean())
    mean, var = d.mean(), d.var(ddof=1)
    se = np.sqrt((1.0 / J + ratio) * var)
    if se == 0:
        t, p = (0.0, 1.0) if mean == 0 else (np.inf * np.sign(mean), 0.0)
    else:
        t = mean / se
        p = float(2 * stats.t.sf(abs(t), df=J - 1))
    half = stats.t.ppf(0.975, df=J - 1) * se
    return {"n_runs": J, "test_train_ratio": ratio, "mean_a": joined.accuracy_a.mean(),
            "mean_b": joined.accuracy_b.mean(), "mean_diff": mean,
            "ci_low": mean - half, "ci_high": mean + half, "t": t, "p_raw": p,
            "wins_a": int(np.sum(d > 0)), "ties": int(np.sum(d == 0)),
            "wins_b": int(np.sum(d < 0))}


def family() -> list[dict]:
    """The pre-registered comparisons: (hypothesis, label, frame_a, model_a, frame_b, model_b)."""
    rows = []

    def add(h, setting, fa, ma, fb, mb, test_set="cv_fold"):
        rows.append({"hypothesis": h, "setting": setting, "model_a": ma, "model_b": mb,
                     "test_set": test_set, **corrected_test(runs(fa, ma), runs(fb, mb))})

    s1 = load("silver_d1")
    for nf in (4, 8):
        d = s1[s1.n_features == nf]
        for q in ("qkernel_angle", "vqc_angle"):
            for c in CLASSICAL:
                add("H1", f"D1 {nf} features", d, q, d, c)
    s2 = load("silver_d2")
    for nf in (2, 3):
        d = s2[s2.n_features == nf]
        for q in ("qkernel_zz", "vqc_zz"):
            for c in CLASSICAL:
                add("H2", f"D2 {nf} features", d, q, d, c)

    enc = load("gold_encodings")
    abl = load("ablation_scale")
    e1, e2 = enc[enc.dataset == "D1"], enc[enc.dataset == "D2"]
    for kind in ("vqc", "qkernel"):
        add("H3", "D1, ZZ at input scale 1", abl, f"{kind}_zz", e1, f"{kind}_angle")
        add("H3", "D1, ZZ with tuned input scale", e1, f"{kind}_zz", e1, f"{kind}_angle")
        add("H3", "D2", e2, f"{kind}_zz", e2, f"{kind}_angle")

    four = load("gold_fourier_accuracy", dataset="D1")
    four_s = load("gold_fourier_scaled", dataset="D1")
    scale_all = load("scale_all_encodings", dataset="D1")
    for enc_name in ("angle", "reupload"):
        add("H5", "D1, both at input scale 1", four, f"fourier_{enc_name}", e1, f"vqc_{enc_name}")
        add("H5", "D1, both tune their own scale", four_s, f"fourier_{enc_name}",
            scale_all, f"vqc_{enc_name}")

    d3_all = pd.read_csv(RES / "stretch_d3.csv")
    for test_set in ("cv_fold", "critical"):
        d3 = d3_all[d3_all.test_set == test_set]
        for copies in sorted(d3.n_copies.unique()):
            d = d3[d3.n_copies == copies]
            classical = d[d.model != "qcnn"].groupby("model").accuracy.mean()
            best = classical.idxmax()  # strongest classical opponent at this budget
            label = "exact expectation values" if np.isinf(copies) else f"{int(copies)} copies"
            add("H6", f"D3, {label}, best classical = {best}", d, "qcnn", d, best,
                test_set=test_set)
    return rows


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


# --------------------------------------------------------------------------- #
# Compute cost                                                                #
# --------------------------------------------------------------------------- #
def _epochs(params: str) -> float:
    try:
        return float(ast.literal_eval(params.replace("np.float64", "")).get("epochs", 30))
    except (ValueError, SyntaxError, AttributeError):
        return 30.0


def compute_table() -> pd.DataFrame:
    """Mean cost per (seed, fold) of the final fit, plus hardware circuit estimates.

    Hardware estimates count circuit executions for the final fit only (tuning
    multiplies them by roughly the number of trials):
      VQC training   = epochs x N_train x (2P + 1)   parameter-shift gradient per sample
      VQC inference  = N_test
      kernel train   = N_train (N_train - 1) / 2     one circuit per distinct pair
      kernel infer   = N_test x N_train
    Each execution uses 1,024 shots. Classical models need no circuits.
    """
    frames = [load("silver_d1"), load("silver_d2")]
    df = pd.concat(frames, ignore_index=True)
    out = []
    for (ds, nf, model), g in df.groupby(["dataset", "n_features", "model"]):
        n_tr, n_te, P = g.n_train.mean(), g.n_test.mean(), g.n_params.mean()
        row = {"dataset": ds, "n_features": nf, "model": model, "accuracy": g.accuracy.mean(),
               "n_params": P, "tune_time_s": g.tune_time_s.mean(),
               "train_time_s": g.train_time_s.mean(), "infer_time_s": g.infer_time_s.mean(),
               "hw_train_circuits": 0.0, "hw_infer_circuits": 0.0}
        if model.startswith("vqc"):
            ep = g.params.map(_epochs).mean()
            row["hw_train_circuits"] = ep * n_tr * (2 * P + 1)
            row["hw_infer_circuits"] = n_te
        elif model.startswith("qkernel"):
            row["hw_train_circuits"] = n_tr * (n_tr - 1) / 2
            row["hw_infer_circuits"] = n_te * n_tr
        row["hw_train_shots"] = row["hw_train_circuits"] * SHOTS
        out.append(row)
    return pd.DataFrame(out)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tests = pd.DataFrame(family())
    tests["p_holm"] = holm(tests.p_raw.to_numpy())
    tests["significant_holm"] = tests.p_holm < ALPHA
    tests.to_csv(OUT / "corrected_tests.csv", index=False)
    cost = compute_table()
    cost.to_csv(OUT / "compute_cost.csv", index=False)

    pd.set_option("display.width", 200)
    cols = ["hypothesis", "setting", "model_a", "model_b", "test_set", "mean_diff",
            "ci_low", "ci_high", "p_raw", "p_holm", "wins_a", "wins_b"]
    print(tests[cols].round(4).to_string(index=False))
    print(f"\n{len(tests)} comparisons, {int(tests.significant_holm.sum())} significant after Holm")
    print("\n" + cost.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
