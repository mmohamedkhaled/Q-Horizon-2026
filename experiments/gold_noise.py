"""Gold: how much accuracy would finite shots and hardware noise cost?

Each model is trained once on the exact simulator, then the SAME trained model
is scored three ways: exact, 1,024 shots, and the noise model plus 1,024 shots
(see ``models_quantum.NOISE``). Default hyperparameters, so only the evaluation
mode changes.

    python -m experiments.gold_noise [--quick]
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from data import load_d1, load_d2
from evaluate import evaluate, summarize
from experiments.common import Settings
from models_quantum import QuantumKernelSVC, VQCClassifier

MODES = ("exact", "shots", "noisy")


def main() -> None:
    s = Settings.from_args(__doc__)
    start = time.perf_counter()
    X1, y1 = load_d1()
    X2, y2 = load_d2(n_features=2, seed=0)
    setups = [
        ("D1", X1, y1, 4, np.pi, "angle"),
        ("D2", X2, y2, None, None, "zz"),
    ]
    frames = []
    for dataset, X, y, n_comp, amax, enc in setups:
        nq = n_comp or X.shape[1]
        models = {
            f"vqc_{enc}": lambda seed, nq=nq, enc=enc: VQCClassifier(
                n_qubits=nq, encoding=enc, epochs=s.vqc_epochs, seed=seed),
            f"qkernel_{enc}": lambda seed, nq=nq, enc=enc: QuantumKernelSVC(
                n_qubits=nq, encoding=enc, seed=seed),
        }
        for name, factory in models.items():
            t0 = time.perf_counter()
            frames.append(evaluate(factory, X, y, name=name, dataset=dataset, n_components=n_comp,
                                   angle_max=amax, seeds=s.seeds, n_splits=s.n_splits,
                                   eval_modes=MODES, train_size=100 if s.quick else None))
            print(f"  {dataset} {name:<16} done in {time.perf_counter() - t0:6.1f} s", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(s.out("gold_noise"), index=False)
    print("\n" + summarize(df, extra_keys=("eval_mode",)).to_string(index=False))
    print(f"\nWall-clock time: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
