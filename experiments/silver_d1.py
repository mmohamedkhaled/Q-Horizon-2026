"""Silver on D1: every core model, tuned with an equal budget, at 4 and 8 qubits,
plus learning curves at 4 qubits (default hyperparameters for every model).

    python -m experiments.silver_d1 [--quick]
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from data import load_d1
from evaluate import summarize
from experiments.common import Settings, roster, run_all


def main() -> None:
    s = Settings.from_args(__doc__)
    X, y = load_d1()
    start = time.perf_counter()

    frames = []
    for nq in (4, 8):
        models = roster(nq, s)
        frames.append(run_all(models, X, y, s, dataset="D1", n_components=nq, angle_max=np.pi))
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(s.out("silver_d1"), index=False)
    print("\n" + summarize(df).to_string(index=False))

    sizes = (20, 100) if s.quick else (20, 50, 100, 200, 400)
    lc = run_all(roster(4, s), X, y, s, dataset="D1", n_components=4, angle_max=np.pi,
                 sizes=sizes)
    lc.to_csv(s.out("learning_curve_d1"), index=False)
    print("\n" + summarize(lc, extra_keys=("train_size",)).to_string(index=False))
    print(f"\nWall-clock time: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
