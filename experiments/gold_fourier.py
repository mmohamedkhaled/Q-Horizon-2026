"""Gold (H5): can a classical model copy our quantum model?

Part A (accuracy): Fourier-feature logistic regression, i.e. a classical model
on a Fourier span containing the VQC's functions, tuned with the same budget. Its scores
are compared with the VQC rows in results/gold_encodings.csv, which use the
same seeds and therefore the same folds.

Part B (copying): train a VQC, then fit a linear model on the Fourier
features to the VQC's OWN outputs on the training fold, and measure R^2 on
the test fold. R^2 = 1 means the classical model reproduces the quantum model
exactly on unseen data.

    python -m experiments.gold_fourier [--quick]
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import StratifiedKFold

from data import load_d1, load_d2, make_preprocessor
from evaluate import summarize
from experiments.common import Settings, run_all
from models_classical import FourierFeatureClassifier, fourier_features
from models_quantum import VQCClassifier


def copy_test(X, y, *, dataset, n_components, angle_max, encoding, n_layers, s: Settings):
    max_freq = 1 if encoding == "angle" else n_layers
    rows = []
    for seed in s.seeds:
        skf = StratifiedKFold(n_splits=s.n_splits, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            prep = make_preprocessor(n_components, angle_max).fit(X[tr])
            Ztr, Zte = prep.transform(X[tr]), prep.transform(X[te])
            vqc = VQCClassifier(n_qubits=Ztr.shape[1], n_layers=n_layers, encoding=encoding,
                                epochs=s.vqc_epochs, seed=seed).fit(Ztr, y[tr])
            Ftr, Fte = fourier_features(Ztr, max_freq), fourier_features(Zte, max_freq)
            copy = Ridge(alpha=1e-10, fit_intercept=False).fit(Ftr, vqc.decision_function(Ztr))
            rows.append({
                "dataset": dataset, "encoding": encoding, "n_layers": n_layers,
                "max_freq": max_freq, "n_qubits": Ztr.shape[1], "seed": seed, "fold": fold,
                "n_fourier_features": Ftr.shape[1], "n_train": len(tr),
                "r2_test": r2_score(vqc.decision_function(Zte), copy.predict(Fte)),
                "agree_test": float(np.mean(np.sign(vqc.decision_function(Zte))
                                            == np.sign(copy.predict(Fte)))),
            })
    return rows


def main() -> None:
    s = Settings.from_args(__doc__)
    start = time.perf_counter()
    X1, y1 = load_d1()
    X2, y2 = load_d2(n_features=2, seed=0)
    setups = [("D1", X1, y1, 4, np.pi), ("D2", X2, y2, None, None)]

    frames = []
    for dataset, X, y, n_comp, amax in setups:
        models = {
            "fourier_angle": (lambda seed: FourierFeatureClassifier(max_freq=1, seed=seed),
                              s.spaces["fourier_angle"]),
            "fourier_reupload": (lambda seed: FourierFeatureClassifier(seed=seed),
                                 s.spaces["fourier_reupload"]),
        }
        frames.append(run_all(models, X, y, s, dataset=dataset, n_components=n_comp,
                              angle_max=amax))
    acc = pd.concat(frames, ignore_index=True)
    acc.to_csv(s.out("gold_fourier_accuracy"), index=False)
    print("\n" + summarize(acc).to_string(index=False))

    rows = []
    for dataset, X, y, n_comp, amax in setups:
        for encoding, layers in (("angle", 2), ("reupload", 2), ("reupload", 3)):
            rows += copy_test(X, y, dataset=dataset, n_components=n_comp, angle_max=amax,
                              encoding=encoding, n_layers=layers, s=s)
            print(f"  copy test {dataset} {encoding} L={layers} done", flush=True)
    cp = pd.DataFrame(rows)
    cp.to_csv(s.out("gold_fourier_copy"), index=False)
    print("\n" + cp.groupby(["dataset", "encoding", "n_layers", "n_fourier_features"])
          [["r2_test", "agree_test"]].agg(["mean", "std"]).round(4).to_string())
    print(f"\nWall-clock time: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
