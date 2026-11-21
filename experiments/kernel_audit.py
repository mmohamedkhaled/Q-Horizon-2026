"""Audit exact classical kernel equivalents and D2 data-generation sensitivity.

    python -m experiments.kernel_audit [--quick]

D2 is regenerated independently, then exact duplicate input rows are removed
before cross-validation. The density-feature SVM exposes the same fidelity
geometry through an explicit, classically simulated feature vector.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from application_data import ROOT
from classical_density import DensityFeatureSVC, density_features
from data import load_d2
from evaluate import evaluate
from models_classical import FourierKernelSVC, fourier_features, fourier_kernel
from models_quantum import QuantumKernelSVC


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    output = ROOT / "results" / ("tmp/kernel_audit_quick" if args.quick else "kernel_audit")
    output.mkdir(parents=True, exist_ok=True)
    rng, rows = np.random.default_rng(47), []
    for n in (2, 4, 8, 10):
        X = rng.uniform(0, np.pi, (32, n))
        for freq in (1, 2, 3):
            start = time.perf_counter()
            kernel = fourier_kernel(X, X, freq)
            seconds = time.perf_counter() - start
            count = (2 * freq + 1) ** n
            explicit_error = np.nan
            if count <= 10000:
                features = fourier_features(X, freq)
                explicit_error = np.max(np.abs(kernel - features @ features.T / (freq + 1) ** n))
            quantum_error = np.nan
            if freq == 1:
                quantum = QuantumKernelSVC(n_qubits=n).kernel(X, X)
                quantum_error = np.max(np.abs(kernel - quantum))
            rows.append(dict(qubits=n, max_freq=freq, explicit_feature_count=count,
                             explicit_matrix_bytes=32 * count * 8,
                             implicit_matrix_bytes=kernel.nbytes, implicit_seconds=seconds,
                             explicit_max_error=explicit_error, quantum_angle_max_error=quantum_error))
    pd.DataFrame(rows).to_csv(output / "equivalence.csv", index=False)
    frames = []
    for nf in (2, 3):
        for data_seed in ((0,) if args.quick else (0, 11, 23)):
            X, y = load_d2(n_features=nf, seed=data_seed)
            _, keep = np.unique(X, axis=0, return_index=True)
            keep.sort()
            removed, X, y = len(X) - len(keep), X[keep], y[keep]
            c_space = {"C": loguniform(.01, 1000)}
            models = {
                "svm_rbf": (lambda seed: SVC(random_state=seed),
                            {**c_space, "gamma": loguniform(.001, 10)}),
                "qkernel_zz": (lambda seed: QuantumKernelSVC(n_qubits=nf, encoding="zz", seed=seed), c_space),
                "density_classical": (lambda seed: DensityFeatureSVC(seed=seed), c_space),
                "fourier_l3": (lambda seed: FourierKernelSVC(max_freq=3, seed=seed), c_space),
            }
            for name, (factory, space) in models.items():
                df = evaluate(factory, X, y, name=name, dataset="D2_audit", n_components=None,
                              angle_max=None, seeds=(0,), n_splits=2 if args.quick else 5,
                              param_space=space, n_trials=2 if args.quick else 10)
                df["data_seed"], df["duplicates_removed"] = data_seed, removed
                frames.append(df)
            # Independently verify the explicit density inner product identity.
            F = density_features(X[:10])
            K = QuantumKernelSVC(n_qubits=nf, encoding="zz").kernel(X[:10], X[:10])
            if not np.allclose(F @ F.T, K, atol=1e-12):
                raise AssertionError("density/fidelity identity failed")
            pd.concat(frames, ignore_index=True).to_csv(output / "d2_metrics.csv", index=False)
            print(f"  D2 audit: n={nf}, data_seed={data_seed}, duplicates_removed={removed}", flush=True)
    (output / "manifest.json").write_text(json.dumps({
        "quick": args.quick, "data_seeds": [0] if args.quick else [0, 11, 23],
        "split_seed": 0, "duplicate_policy": "deduplicate exact input rows before splitting",
        "density_reference": "explicit real/imaginary density features from classical state simulation",
        "interpretation": "encoding comparison; no computational quantum advantage demonstrated",
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
