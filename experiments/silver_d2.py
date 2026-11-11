"""Silver on D2 (quantum-structured ad hoc data): every core model, tuned with an
equal budget, at 2 and 3 features, plus learning curves at 2 features.

D2 features are used unchanged (they already are angles in [0, 2*pi); see
``data.make_preprocessor``). Quantum models use the ZZ encoding,
which matches how the labels were generated; the angle-encoded kernel is kept
as a reference point.

    python -m experiments.silver_d2 [--quick]
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from data import load_d2
from evaluate import summarize
from experiments.common import Settings, roster, run_all


def main() -> None:
    s = Settings.from_args(__doc__)
    start = time.perf_counter()

    frames = []
    for nf in (2, 3):
        X, y = load_d2(n_features=nf, seed=0)
        models = roster(nf, s, quantum_encodings=("zz",), kernel_encodings=("zz", "angle"))
        frames.append(run_all(models, X, y, s, dataset="D2", n_components=None,
                              angle_max=None))
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(s.out("silver_d2"), index=False)
    print("\n" + summarize(df).to_string(index=False))

    X, y = load_d2(n_features=2, seed=0)
    sizes = (20, 100) if s.quick else (20, 50, 100, 200)
    models = roster(2, s, quantum_encodings=("zz",), kernel_encodings=("zz", "angle"))
    lc = run_all(models, X, y, s, dataset="D2", n_components=None, angle_max=None,
                 sizes=sizes)
    lc.to_csv(s.out("learning_curve_d2"), index=False)
    print("\n" + summarize(lc, extra_keys=("train_size",)).to_string(index=False))
    print(f"\nWall-clock time: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
