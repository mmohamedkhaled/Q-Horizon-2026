"""Ablation for the tuned input scale on D1 (Stage 2).

Runs gold_encodings' D1 quantum roster twice, with the scale in the search
space of EVERY encoding:

* results/scale_all_encodings.csv: scale tuned (loguniform 0.02-2).
* results/ablation_scale.csv: scale fixed at 1 with the SAME space keys, hence
  the same 10 candidates for every other hyperparameter.

The difference between the two is the effect of tuning the scale alone. It
showed a gain for ZZ only, so gold_encodings tunes the scale for ZZ only; its
ZZ rows equal the ZZ rows of scale_all_encodings.csv. The angle and
re-uploading rows here are the evidence for leaving them at scale 1, and the
tuned-scale VQCs that gold_fourier_scaled compares with.

    python -m experiments.ablation_scale [--quick]
"""

from __future__ import annotations

import time

import numpy as np
from scipy.stats import rv_discrete

from data import load_d1
from evaluate import summarize
from experiments.common import Settings, run_all
from experiments.gold_encodings import quantum_roster

# A one-point distribution consumes the sampler's random stream exactly like the
# loguniform it replaces, so every other hyperparameter gets the same draws.
SCALE_ONE = rv_discrete(values=([1.0], [1.0]))


def main() -> None:
    s = Settings.from_args(__doc__)
    start = time.perf_counter()
    X, y = load_d1()
    tuned = quantum_roster(4, s, scale_encodings=("angle", "zz", "reupload"))
    fixed = {name: (factory, {**space, "scale": SCALE_ONE}) for name, (factory, space) in tuned.items()}
    for out, models in (("scale_all_encodings", tuned), ("ablation_scale", fixed)):
        df = run_all(models, X, y, s, dataset="D1", n_components=4, angle_max=np.pi)
        df.to_csv(s.out(out), index=False)
        print(f"\n{out}\n" + summarize(df).to_string(index=False))
    print(f"\nWall-clock time: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
