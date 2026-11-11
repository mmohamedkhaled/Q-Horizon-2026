"""Gold (H4): VQC accuracy vs circuit depth and entanglement pattern.

This is an ablation, so hyperparameters are FIXED (lr 0.05, 30 epochs) rather
than tuned: only depth and entanglement change. D1 uses 4 qubits with angle
encoding. D2 uses 2 features with ZZ encoding; with 2 qubits "linear" and
"ring" are the same circuit, so only "none" and "linear" are run there.

    python -m experiments.gold_depth [--quick]
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from data import load_d1, load_d2
from evaluate import evaluate, summarize
from experiments.common import Settings
from models_quantum import VQCClassifier


def main() -> None:
    s = Settings.from_args(__doc__)
    start = time.perf_counter()
    depths = (1, 2) if s.quick else (1, 2, 3, 4)
    X1, y1 = load_d1()
    X2, y2 = load_d2(n_features=2, seed=0)
    setups = [
        ("D1", X1, y1, 4, "angle", np.pi, ("none", "linear", "ring")),
        ("D2", X2, y2, None, "zz", None, ("none", "linear")),
    ]
    frames = []
    for dataset, X, y, n_comp, enc, amax, ents in setups:
        nq = n_comp or X.shape[1]
        for ent in ents:
            for L in depths:
                t0 = time.perf_counter()
                factory = (lambda seed, L=L, ent=ent, nq=nq, enc=enc:
                           VQCClassifier(n_qubits=nq, n_layers=L, encoding=enc, entanglement=ent,
                                         epochs=s.vqc_epochs, seed=seed))
                df = evaluate(factory, X, y, name=f"vqc_{enc}", dataset=dataset,
                              n_components=n_comp, angle_max=amax, seeds=s.seeds,
                              n_splits=s.n_splits)
                df["n_layers"], df["entanglement"] = L, ent
                frames.append(df)
                print(f"  {dataset} {ent:<6} L={L} done in {time.perf_counter() - t0:6.1f} s",
                      flush=True)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(s.out("gold_depth"), index=False)
    print("\n" + summarize(df, extra_keys=("entanglement", "n_layers")).to_string(index=False))
    print(f"\nWall-clock time: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
