"""Kernel geometry: geometric difference (A1) and concentration (A2).

Pre-registered in ``docs/preregistration_extra.md`` before running. No model is
trained: everything here is computed from kernel matrices.

A1 follows Huang et al. (2021), "Power of data in quantum machine learning":
    g(K_C || K_Q) = sqrt(|| sqrt(K_Q) sqrt(K_C) (K_C + lam I)^-2 sqrt(K_C) sqrt(K_Q) ||_inf)
with every kernel normalised to trace N, and the model complexity
    s_K = y^T (K + lam I)^-1 K (K + lam I)^-1 y.

A2 measures how the off-diagonal kernel values spread as qubits are added.

    python -m experiments.kernel_geometry [--quick]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.metrics.pairwise import rbf_kernel

from classical_density import density_features
from data import load_d1, load_d2, make_preprocessor
from models_quantum import QuantumKernelSVC

ROOT = Path(__file__).resolve().parent.parent
LAMBDAS = (1e-3, 1e-2, 1e-1)
HEADLINE_LAMBDA = 1e-2
GAMMAS = 10.0 ** np.arange(-3.0, 1.0 + 1e-9, 1.0 / 3.0)  # 13 bandwidths
SHOT_LEVEL = 1.0 / np.sqrt(1024)


# --------------------------------------------------------------------------- #
# Linear algebra                                                              #
# --------------------------------------------------------------------------- #
def normalise(K: np.ndarray) -> np.ndarray:
    """Symmetrise and rescale so that trace(K) = N."""
    K = (K + K.T) / 2.0
    return K * (len(K) / np.trace(K))


def psd_sqrt(K: np.ndarray) -> np.ndarray:
    w, V = eigh(K)
    return (V * np.sqrt(np.clip(w, 0.0, None))) @ V.T


def geometric_difference(K_c: np.ndarray, K_q: np.ndarray, lam: float) -> float:
    """Regularised g(K_C || K_Q); both kernels already normalised."""
    n = len(K_c)
    sq_q, sq_c = psd_sqrt(K_q), psd_sqrt(K_c)
    inv = np.linalg.inv(K_c + lam * np.eye(n))
    M = sq_q @ sq_c @ inv @ inv @ sq_c @ sq_q
    return float(np.sqrt(np.max(eigh((M + M.T) / 2.0, eigvals_only=True))))


def train_mse(K: np.ndarray, y: np.ndarray, lam: float) -> float:
    """Training MSE of kernel ridge regression: lam^2 ||(K + lam I)^-1 y||^2 / N."""
    a = np.linalg.solve(K + lam * np.eye(len(K)), y.astype(float))
    return float(lam ** 2 * (a @ a) / len(K))


def model_complexity(K: np.ndarray, y: np.ndarray, lam: float) -> float:
    """s_K = y^T (K + lam I)^-1 K (K + lam I)^-1 y (squared RKHS norm of ridge solution)."""
    a = np.linalg.solve(K + lam * np.eye(len(K)), y.astype(float))
    return float(a @ K @ a)


# --------------------------------------------------------------------------- #
# Kernels                                                                      #
# --------------------------------------------------------------------------- #
def quantum_kernel(X, encoding: str, scale: float = 1.0) -> np.ndarray:
    qk = QuantumKernelSVC(n_qubits=X.shape[1], encoding=encoding, scale=scale)
    return qk.kernel(X, X)


def classical_kernels(X, include_density: bool) -> dict[str, np.ndarray]:
    out = {f"rbf_gamma={g:.4g}": rbf_kernel(X, X, gamma=g) for g in GAMMAS}
    out["rbf_scale"] = rbf_kernel(X, X, gamma=1.0 / (X.shape[1] * X.var()))
    out["linear"] = X @ X.T
    if include_density:
        F = density_features(X, "zz")
        out["density_zz"] = F @ F.T
    return out


# --------------------------------------------------------------------------- #
# A1                                                                           #
# --------------------------------------------------------------------------- #
def geometry_rows(dataset: str, X, y, quantum: dict, include_density: bool) -> list[dict]:
    n = len(X)
    classical = {k: normalise(v) for k, v in classical_kernels(X, include_density).items()}
    rows = []
    for q_name, K_q_raw in quantum.items():
        K_q = normalise(K_q_raw)
        for lam in LAMBDAS:
            s_q, mse_q = model_complexity(K_q, y, lam), train_mse(K_q, y, lam)
            per = pd.DataFrame([{
                "classical_kernel": c_name,
                "g": geometric_difference(K_c, K_q, lam),
                "s_c": model_complexity(K_c, y, lam),
                "mse_c": train_mse(K_c, y, lam),
            } for c_name, K_c in classical.items()])
            # Amendment 1: opponents must fit the training labels about as well as K_Q.
            per["eligible"] = (per.classical_kernel != "density_zz") & (per.mse_c <= mse_q + 0.05)
            fair = per[per.eligible]
            fixed = per[per.classical_kernel == "rbf_scale"].iloc[0]
            row = {
                "dataset": dataset, "n": n, "sqrt_n": np.sqrt(n), "quantum_kernel": q_name,
                "lambda": lam, "s_q_over_n": s_q / n, "train_mse_q": mse_q,
                "n_eligible": len(fair),
                "g_min": fair.g.min() if len(fair) else np.nan,
                "closest_classical": fair.loc[fair.g.idxmin()].classical_kernel if len(fair) else "",
                "s_c_best_over_n": fair.s_c.min() / n if len(fair) else np.nan,
                "simplest_classical": fair.loc[fair.s_c.idxmin()].classical_kernel if len(fair) else "",
                "complexity_ratio_c_over_q": fair.s_c.min() / s_q if len(fair) else np.nan,
                "g_rbf_scale": fixed.g, "s_rbf_scale_over_n": fixed.s_c / n,
                "train_mse_rbf_scale": fixed.mse_c,
            }
            if include_density:
                row["g_density_sanity"] = per[per.classical_kernel == "density_zz"].iloc[0].g
            rows.append(row)
            for _, r in per.iterrows():
                rows_detail.append({"dataset": dataset, "quantum_kernel": q_name, "lambda": lam,
                                    "classical_kernel": r.classical_kernel, "g": r.g,
                                    "s_c_over_n": r.s_c / n, "train_mse_c": r.mse_c,
                                    "eligible": bool(r.eligible), "s_q_over_n": s_q / n,
                                    "train_mse_q": mse_q})
            print(f"  {dataset:<6} {q_name:<9} lam={lam:<6g} elig={len(fair):2d} "
                  f"g_min={row['g_min']:6.2f} g_rbfscale={fixed.g:6.2f} (sqrtN={np.sqrt(n):4.1f}) "
                  f"s_q/N={s_q / n:7.3f} s_c/N={row['s_c_best_over_n']:7.3f} "
                  f"mse_q={mse_q:.3f}", flush=True)
    return rows


rows_detail: list[dict] = []


def run_geometry(quick: bool) -> pd.DataFrame:
    rows = []
    X1, y1 = load_d1()
    if quick:
        idx = np.random.default_rng(0).choice(len(X1), 120, replace=False)
        X1, y1 = X1[idx], y1[idx]
    Z1 = make_preprocessor(4, np.pi).fit_transform(X1)
    rows += geometry_rows("D1_4f", Z1, y1, {
        "angle_s1": quantum_kernel(Z1, "angle", 1.0),
        "zz_s1": quantum_kernel(Z1, "zz", 1.0),
        "zz_s0.1": quantum_kernel(Z1, "zz", 0.1),
    }, include_density=False)
    for nf in (2, 3):
        X2, y2 = load_d2(n_features=nf, seed=0)
        if quick:
            X2, y2 = X2[::3], y2[::3]
        rows += geometry_rows(f"D2_{nf}f", X2, y2, {
            "zz_s1": quantum_kernel(X2, "zz", 1.0),
            "angle_s1": quantum_kernel(X2, "angle", 1.0),
        }, include_density=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# A2                                                                           #
# --------------------------------------------------------------------------- #
def off_diagonal(K: np.ndarray) -> np.ndarray:
    return K[~np.eye(len(K), dtype=bool)]


def run_concentration(quick: bool) -> pd.DataFrame:
    n_rows = 60 if quick else 200
    qubits = (2, 4) if quick else tuple(range(2, 11))
    X_raw, _ = load_d1()
    rng = np.random.default_rng(0)
    pick = rng.choice(len(X_raw), n_rows, replace=False)
    rows = []
    for n in qubits:
        inputs = {
            "D1_pca": make_preprocessor(n, np.pi).fit(X_raw).transform(X_raw[pick]),
            "uniform": np.random.default_rng(100 + n).uniform(0.0, np.pi, size=(n_rows, n)),
        }
        for source, X in inputs.items():
            kernels = {("rbf_scale", 1.0): rbf_kernel(X, X, gamma=1.0 / (n * X.var()))}
            for enc in ("angle", "zz"):
                for scale in (1.0, 0.25):
                    kernels[(enc, scale)] = quantum_kernel(X, enc, scale)
            for (kernel, scale), K in kernels.items():
                v = off_diagonal(K)
                rows.append({"inputs": source, "n_qubits": n, "kernel": kernel, "scale": scale,
                             "mean_offdiag": v.mean(), "var_offdiag": v.var(),
                             "frac_below_shot_level": float(np.mean(v < SHOT_LEVEL))})
        print(f"  concentration n={n} done", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    quick = p.parse_args().quick
    out = ROOT / "results" / ("tmp/kernel_geometry_quick" if quick else "kernel_geometry")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    geo = run_geometry(quick)
    geo.to_csv(out / "geometric_difference.csv", index=False)
    pd.DataFrame(rows_detail).to_csv(out / "geometric_difference_all_pairs.csv", index=False)
    conc = run_concentration(quick)
    conc.to_csv(out / "concentration.csv", index=False)
    (out / "manifest.json").write_text(json.dumps({
        "preregistration": "docs/preregistration_extra.md (A1, A2)",
        "quick": quick, "lambdas": LAMBDAS, "headline_lambda": HEADLINE_LAMBDA,
        "gammas": GAMMAS.tolist(), "shot_level": SHOT_LEVEL,
        "d1_preprocessing": "standardise -> PCA -> [0, pi], fitted on all rows (no training)",
        "d2": "ad_hoc_data seed 0, features unchanged",
    }, indent=2) + "\n")
    print(f"\nWall-clock time: {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
