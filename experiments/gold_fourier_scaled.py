"""H5, second comparison: the Fourier model with its own tuned input scale (D1).

A VQC that encodes scale * x computes a trigonometric polynomial in scale * x,
so its classical twin is the Fourier model on scale * x. This tunes that scale
exactly as the VQC's (same space, same 10 trials, validation split of the
training fold only) on the same seeds and folds as gold_fourier and
ablation_scale. Compare with the tuned-scale VQC rows in
results/scale_all_encodings.csv; the scale-1 pair is gold_fourier_accuracy vs
gold_encodings / ablation_scale. Writes results/gold_fourier_scaled.csv.

    python -m experiments.gold_fourier_scaled [--quick]
"""

from __future__ import annotations

import time

import numpy as np

from data import load_d1
from evaluate import summarize
from experiments.common import Settings, run_all
from models_classical import FourierFeatureClassifier


class ScaledFourier(FourierFeatureClassifier):
    """FourierFeatureClassifier on scale * x (models_classical.py stays unchanged)."""

    def __init__(self, max_freq: int = 1, C: float = 1.0, seed: int = 0, scale: float = 1.0):
        super().__init__(max_freq=max_freq, C=C, seed=seed)
        self.scale = scale

    def fit(self, X, y):
        return super().fit(self.scale * np.asarray(X, dtype=float), y)

    def decision_function(self, X):
        return super().decision_function(self.scale * np.asarray(X, dtype=float))


def main() -> None:
    s = Settings.from_args(__doc__)
    start = time.perf_counter()
    X, y = load_d1()
    models = {
        "fourier_angle": (lambda seed: ScaledFourier(max_freq=1, seed=seed),
                          s.spaces["fourier_angle_scale"]),
        "fourier_reupload": (lambda seed: ScaledFourier(seed=seed),
                             s.spaces["fourier_reupload_scale"]),
    }
    df = run_all(models, X, y, s, dataset="D1", n_components=4, angle_max=np.pi)
    df.to_csv(s.out("gold_fourier_scaled"), index=False)
    print("\n" + summarize(df).to_string(index=False))
    print(f"\nWall-clock time: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
