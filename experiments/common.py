"""Shared helpers for experiment scripts: run settings and the model roster."""

from __future__ import annotations

import argparse
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from evaluate import DEFAULT_N_TRIALS, evaluate, learning_curve
from experiments.search_spaces import QUICK_SPACES, SPACES
from models_classical import MatchedMLP, logistic_regression, mlp_hidden_for_budget, svm_rbf
from models_quantum import QuantumKernelSVC, VQCClassifier

ROOT = Path(__file__).resolve().parent.parent
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


@dataclass
class Settings:
    quick: bool
    seeds: tuple
    n_splits: int
    n_trials: int
    vqc_epochs: int
    spaces: dict

    @classmethod
    def from_args(cls, description: str) -> "Settings":
        p = argparse.ArgumentParser(description=description)
        p.add_argument("--quick", action="store_true", help="smoke test: 1 seed, 2 folds, 2 trials")
        quick = p.parse_args().quick
        if quick:
            return cls(True, (0,), 2, 2, 3, QUICK_SPACES)
        return cls(False, (0, 1, 2), 5, DEFAULT_N_TRIALS, 30, SPACES)

    def out(self, name: str) -> Path:
        path = ROOT / "results" / (f"tmp/{name}_quick.csv" if self.quick else f"{name}.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


def vqc_params(n_qubits: int, n_layers: int = 2) -> int:
    return n_layers * n_qubits * 2 + 1


def roster(n_qubits: int, s: Settings, quantum_encodings=("angle",), kernel_encodings=("angle",)):
    """name -> (factory(seed), search space). The MLP is sized to match a 2-layer VQC."""
    hidden = mlp_hidden_for_budget(n_qubits, vqc_params(n_qubits))
    models = {
        "logistic_regression": (logistic_regression, s.spaces["logistic_regression"]),
        "svm_rbf": (svm_rbf, s.spaces["svm_rbf"]),
        "mlp_matched": (lambda seed: MatchedMLP(hidden=hidden, seed=seed), s.spaces["mlp"]),
    }
    for enc in quantum_encodings:
        models[f"vqc_{enc}"] = (
            lambda seed, enc=enc: VQCClassifier(n_qubits=n_qubits, encoding=enc,
                                                epochs=s.vqc_epochs, seed=seed),
            s.spaces["vqc"],
        )
    for enc in kernel_encodings:
        models[f"qkernel_{enc}"] = (
            lambda seed, enc=enc: QuantumKernelSVC(n_qubits=n_qubits, encoding=enc, seed=seed),
            s.spaces["qkernel"],
        )
    return models


def run_all(models, X, y, s: Settings, *, dataset, n_components, angle_max, tuned=True,
            sizes=None) -> pd.DataFrame:
    frames = []
    for name, (factory, space) in models.items():
        t0 = time.perf_counter()
        kw = dict(name=name, dataset=dataset, n_components=n_components, angle_max=angle_max,
                  seeds=s.seeds, n_splits=s.n_splits)
        if sizes is None:
            df = evaluate(factory, X, y, param_space=space if tuned else None,
                          n_trials=s.n_trials, **kw)
        else:
            df = learning_curve(factory, X, y, sizes=sizes, **kw)
        frames.append(df)
        print(f"  {dataset} {name:<22} done in {time.perf_counter() - t0:7.1f} s", flush=True)
    return pd.concat(frames, ignore_index=True)
