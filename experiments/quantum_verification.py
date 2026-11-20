"""Quantum experiment verification: phase acceptance under coherent control drift.

This is a simulated laboratory application, not a public real-world dataset or
evidence of computational advantage. The accepted phase is h<1 of a finite
eight-spin chain. Compare QCNN processing with Z/X measurements at equal TEST
copy budgets. Training expectations remain exact; total-copy advantage is not
claimed. Coherent local RY drift is applied only to held-out states.

    python -m experiments.quantum_verification [--quick]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from application_data import ROOT
from data import load_d3
from evaluate import evaluate
from models_classical import ShotFeatureClassifier
from models_quantum import QCNNClassifier


def coherent_drift(states, angle, seed=0):
    """One fixed calibration error per qubit, shared across a test batch."""
    n = int(np.log2(states.shape[1]))
    if 2 ** n != states.shape[1]:
        raise ValueError("state dimension must be a power of two")
    rng = np.random.default_rng(seed)
    rotations = rng.choice([-1, 1], n) * angle
    unitary = np.array([[1.]])
    for theta in rotations:
        c, s = np.cos(theta / 2), np.sin(theta / 2)
        unitary = np.kron(unitary, [[c, -s], [s, c]])
    return np.asarray(states) @ unitary.T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    n = 8
    states, y, h = load_d3(n_spins=n, n_samples=80 if args.quick else 240)
    critical, yc, _ = load_d3(n_spins=n, n_samples=40 if args.quick else 200,
                              seed=1, band_only=True)
    seeds, folds = ((0,), 2) if args.quick else ((0, 1, 2), 5)
    budgets = (4, 64) if args.quick else (4, 16, 64, 256)
    modes = ("exact", *[f"S={c}" for c in budgets])
    conditions = {
        "control_drift_0.05rad": lambda X, training, seed: coherent_drift(X, .05, seed),
        "control_drift_0.20rad": lambda X, training, seed: coherent_drift(X, .20, seed),
    }
    kw = dict(dataset="quantum_verification", n_components=None, preprocess=False,
              seeds=seeds, n_splits=folds, extra_test={"critical": (critical, yc)},
              test_perturbations=conditions)
    frames = []
    df = evaluate(lambda seed: QCNNClassifier(n_qubits=n, epochs=5 if args.quick else 40, seed=seed),
                  states, y, name="qcnn", eval_modes=modes, **kw)
    df["n_copies"] = [np.inf if m == "exact" else int(m[2:]) for m in df.eval_mode]
    # The general tabular resource estimator does not model this shared-parameter
    # QCNN. Unknown training work is NaN rather than an invented zero budget.
    df["qubits"] = n
    df["two_qubit_gates_per_circuit"] = 36
    df["hardware_train_circuits_est"] = np.nan
    df["hardware_train_shots_est"] = np.nan
    df["hardware_infer_circuits_est"] = df.n_test
    df["hardware_infer_shots_est"] = df.n_test * df.n_copies
    df["resource_scope"] = "test_copies_only; exact_training_work_not_estimated"
    frames.append(df)
    print("  quantum_verification/qcnn complete", flush=True)
    for features in ("physics", "histogram"):
        for budget in (*budgets, None):
            df = evaluate(lambda seed, budget=budget, features=features: ShotFeatureClassifier(
                              n_qubits=n, n_copies=budget, features=features, base="logreg", seed=seed),
                          states, y, name=f"measurements_{features}", **kw)
            df["n_copies"] = np.inf if budget is None else budget
            df["hardware_infer_shots_est"] = df.n_test * df.n_copies
            df["resource_scope"] = "test_state_measurements_only; training_copies_not_limited"
            frames.append(df)
        print(f"  quantum_verification/measurements_{features} complete", flush=True)
    output = ROOT / "results" / ("tmp/quantum_verification_quick" if args.quick else "quantum_verification")
    output.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(output / "metrics.csv", index=False)
    manifest = {"task": "simulated phase acceptance under coherent control drift",
                "source": "data.load_d3; exact diagonalization, open Ising chain",
                "qubits": n, "seeds": seeds, "folds": folds, "quick": args.quick,
                "budgets": budgets, "positive": "h<1 accepted phase", "negative": "h>1 rejected phase",
                "training": "exact QCNN expectations; resampled classical measurements",
                "limitation": "equal test copies only; no total-training-copy or computational advantage claim",
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
