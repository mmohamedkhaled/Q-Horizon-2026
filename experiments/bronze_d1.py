"""Bronze: logistic regression, RBF SVM and the VQC on D1 with 4 PCA features.

Run from the repo root:
    python -m experiments.bronze_d1          # full: 3 seeds x 5 folds
    python -m experiments.bronze_d1 --quick  # smoke test: 1 seed x 2 folds
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from data import load_d1, load_d2
from evaluate import evaluate, summarize
from models_classical import logistic_regression, svm_rbf
from models_quantum import VQCClassifier

N_QUBITS = 4
ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="1 seed, 2 folds, 5 epochs")
    args = parser.parse_args()

    seeds = (0,) if args.quick else (0, 1, 2)
    n_splits = 2 if args.quick else 5
    epochs = 5 if args.quick else 30

    models = {
        "logistic_regression": logistic_regression,
        "svm_rbf": svm_rbf,
        "vqc_angle_L2": lambda s: VQCClassifier(n_qubits=N_QUBITS, n_layers=2, epochs=epochs, seed=s),
    }

    X, y = load_d1()
    start = time.perf_counter()
    frames = []
    for name, factory in models.items():
        t0 = time.perf_counter()
        frames.append(
            evaluate(factory, X, y, name=name, dataset="D1", n_components=N_QUBITS,
                     seeds=seeds, n_splits=n_splits)
        )
        print(f"  {name:<22} done in {time.perf_counter() - t0:6.1f} s")
    wall = time.perf_counter() - start

    df = pd.concat(frames, ignore_index=True)
    out = ROOT / "results" / ("tmp/bronze_d1_quick.csv" if args.quick else "bronze_d1.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print()
    print(summarize(df).to_string(index=False))
    print(f"\nWall-clock time: {wall:.1f} s  ->  results written to {out.relative_to(ROOT)}")

    # D2 load check only; the D2 experiments are in silver_d2.py.
    X2, y2 = load_d2(n_features=2)
    print(f"D2 load check: X={X2.shape}, labels={sorted(set(y2.tolist()))}")


if __name__ == "__main__":
    main()
