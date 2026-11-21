"""Gold (H3): does the encoding matter, and does it matter differently on real
vs quantum-structured data?

Every encoding is run on both datasets with the same equal tuning budget:
VQC with angle / zz / reupload, and the quantum kernel with angle / zz
(re-uploading needs trainable layers between encodings, so it does not apply
to a kernel). D1 uses 4 qubits, D2 uses 2 features.

    python -m experiments.gold_encodings [--quick]
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from data import load_d1, load_d2
from evaluate import summarize
from experiments.common import Settings, run_all
from models_quantum import QuantumKernelSVC, VQCClassifier


def quantum_roster(n_qubits: int, s: Settings, scale_encodings=()):
    """name -> (factory(seed), space). Encodings in ``scale_encodings`` also tune the input scale."""
    sfx = lambda enc: "_scale" if enc in scale_encodings else ""
    models = {}
    for enc in ("angle", "zz", "reupload"):
        models[f"vqc_{enc}"] = (
            lambda seed, enc=enc: VQCClassifier(n_qubits=n_qubits, encoding=enc,
                                                epochs=s.vqc_epochs, seed=seed),
            s.spaces["vqc" + sfx(enc)],
        )
    for enc in ("angle", "zz"):
        models[f"qkernel_{enc}"] = (
            lambda seed, enc=enc: QuantumKernelSVC(n_qubits=n_qubits, encoding=enc, seed=seed),
            s.spaces["qkernel" + sfx(enc)],
        )
    return models


def main() -> None:
    s = Settings.from_args(__doc__)
    start = time.perf_counter()
    X1, y1 = load_d1()
    X2, y2 = load_d2(n_features=2, seed=0)
    df = pd.concat([
        # Scale tuned for ZZ on D1 only (docs/design_choices.md, "Input scale").
        run_all(quantum_roster(4, s, scale_encodings=("zz",)), X1, y1, s, dataset="D1",
                n_components=4, angle_max=np.pi),
        run_all(quantum_roster(2, s), X2, y2, s, dataset="D2", n_components=None,
                angle_max=None),
    ], ignore_index=True)
    df.to_csv(s.out("gold_encodings"), index=False)
    print("\n" + summarize(df).to_string(index=False))
    print(f"\nWall-clock time: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
