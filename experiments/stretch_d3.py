"""Stretch (H6): classifying quantum states directly (D3, Ising phases).

How many copies of an unknown quantum state does each model need to classify
its phase?

  * QCNN: processes each copy on 8 qubits and measures ONE qubit (1 bit per copy).
  * Classical: measures each copy in the Z or X basis (8 bits per copy), then
    learns from either hand-made physics features or raw outcome frequencies.

Both sides get the same number of copies of every test state. Training copies
are treated as unlimited for both sides (see docs/design_choices.md). Default
hyperparameters everywhere, so the tuning budget is equal (zero).

Each trained model is also scored on a separate "critical" set of states with
|h - 1| < 0.1, which is never used for training.

    python -m experiments.stretch_d3 [--quick]
"""

from __future__ import annotations

import time

import pandas as pd

from data import load_d3
from evaluate import evaluate, summarize
from experiments.common import Settings
from models_classical import ShotFeatureClassifier
from models_quantum import QCNNClassifier

N_SPINS = 8


def main() -> None:
    s = Settings.from_args(__doc__)
    start = time.perf_counter()
    copies = (4, 64) if s.quick else (2, 4, 16, 64, 256, 1024)
    states, y, _ = load_d3(n_spins=N_SPINS, n_samples=80 if s.quick else 240, seed=0)
    Xc, yc, _ = load_d3(n_spins=N_SPINS, n_samples=40 if s.quick else 200, band_only=True, seed=1)
    kw = dict(dataset="D3", n_components=None, preprocess=False, seeds=s.seeds,
              n_splits=s.n_splits, extra_test={"critical": (Xc, yc)})

    frames = []
    t0 = time.perf_counter()
    df = evaluate(lambda seed: QCNNClassifier(n_qubits=N_SPINS, epochs=5 if s.quick else 40,
                                              seed=seed),
                  states, y, name="qcnn", eval_modes=("exact", *[f"S={c}" for c in copies]), **kw)
    df["n_copies"] = [float("inf") if m == "exact" else int(m[2:]) for m in df["eval_mode"]]
    frames.append(df)
    print(f"  D3 qcnn                      done in {time.perf_counter() - t0:6.1f} s", flush=True)

    for features in ("physics", "histogram"):
        for base in ("logreg", "mlp"):
            t0 = time.perf_counter()
            for c in (*copies, None):
                df = evaluate(lambda seed, c=c: ShotFeatureClassifier(
                                  n_qubits=N_SPINS, n_copies=c, features=features, base=base,
                                  seed=seed),
                              states, y, name=f"classical_{features}_{base}", **kw)
                df["n_copies"] = float("inf") if c is None else c
                frames.append(df)
            print(f"  D3 classical_{features}_{base:<7} done in {time.perf_counter() - t0:6.1f} s",
                  flush=True)

    df = pd.concat(frames, ignore_index=True)
    df["n_features"] = N_SPINS
    df.to_csv(s.out("stretch_d3"), index=False)
    table = (df.groupby(["test_set", "model", "n_copies"])["accuracy"].mean()
               .unstack("n_copies").round(3))
    print("\nMean accuracy by number of copies of each test state:\n" + table.to_string())
    print(f"\nWall-clock time: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
