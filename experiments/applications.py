"""Real application benchmarks: pathology review, production inspection, truck diagnosis.

    python -m experiments.applications --dataset clinical --quick
    python -m experiments.applications --dataset all
    python -m experiments.applications --dataset all --resume

Full runs use 10 tuning trials and seeds 0/1/2. The matched comparisons share
training samples and a four-component representation. Deployment references
use all raw features and (for Scania) the full official training population.
Calibration is held out before tuning; no calibration rows are used for fitting.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from application_data import ROOT, application_preprocessor, fetch_archive, load_application
from decisions import DecisionPolicy
from evaluate import evaluate
from models_classical import FourierKernelSVC, MatchedMLP
from models_quantum import QuantumKernelSVC, VQCClassifier


def sensor_noise(X, training, seed):
    """5% training-standard-deviation additive noise on available measurements."""
    rng = np.random.default_rng(seed + 4241)
    scales = pd.DataFrame(training).std(ddof=0).fillna(0).to_numpy()
    return np.asarray(X).copy() + rng.normal(size=X.shape) * (0.05 * scales)


def missing_measurements(X, training, seed):
    rng = np.random.default_rng(seed + 8039)
    result = np.asarray(X).copy()
    result[rng.random(X.shape) < 0.05] = np.nan
    return result


def policies_for(dataset):
    policies = [DecisionPolicy("default"), DecisionPolicy("capacity10", "capacity", .10),
                DecisionPolicy("capacity25", "capacity", .25),
                DecisionPolicy("recall95", "recall", .95)]
    if dataset == "scania":
        policies.append(DecisionPolicy("workshop_cost", "cost", fp_cost=10, fn_cost=500))
    return tuple(policies)


def model_roster(quick=False, n_qubits=4):
    C = {"C": loguniform(1e-2, 1e3)}
    log_space = {**C, "class_weight": [None, "balanced"]}
    boost_space = {"learning_rate": loguniform(.025, .2), "max_leaf_nodes": [7, 15, 31],
                   "l2_regularization": loguniform(.01, 10), "class_weight": [None, "balanced"]}
    boost = lambda seed: HistGradientBoostingClassifier(max_iter=50 if quick else 150,
                                                       early_stopping=False, random_state=seed)
    return {
        "logreg_pca": (lambda seed: LogisticRegression(max_iter=3000, random_state=seed), log_space, False),
        "svm_pca": (lambda seed: SVC(random_state=seed), {**C, "gamma": loguniform(1e-3, 10)}, False),
        "boost_pca": (boost, boost_space, False),
        "mlp_matched": (lambda seed: MatchedMLP(hidden=3, seed=seed),
                        {"alpha": loguniform(1e-5, .1), "learning_rate_init": loguniform(.001, .1)}, False),
        "vqc_angle": (lambda seed: VQCClassifier(n_qubits=n_qubits, seed=seed),
                      {"lr": loguniform(.005, .2), "n_layers": [1, 2, 3],
                       "epochs": [3] if quick else [20, 30, 40]}, False),
        "qkernel_angle": (lambda seed: QuantumKernelSVC(n_qubits=n_qubits, seed=seed), C, False),
        "fourier_kernel_l1": (lambda seed: FourierKernelSVC(max_freq=1, seed=seed), C, False),
        "fourier_kernel_l3": (lambda seed: FourierKernelSVC(max_freq=3, seed=seed), C, False),
        "logreg_full": (lambda seed: LogisticRegression(max_iter=3000, random_state=seed), log_space, True),
        "boost_full": (boost, boost_space, True),
    }


def split_protocol(data, quick):
    if data.name == "scania":
        boundary = data.official_train_count
        return lambda seed: [(np.arange(boundary), np.arange(boundary, len(data.y)))], False, "official_holdout"
    if data.name == "secom":
        boundary = int(.75 * len(data.y))
        cutoff = data.timestamps[boundary]
        tr, te = np.flatnonzero(data.timestamps < cutoff), np.flatnonzero(data.timestamps >= cutoff)
        return lambda seed: [(tr, te)], True, "chronological_75_25"
    return None, False, "stratified_2_fold" if quick else "stratified_5_fold"


def code_hash():
    digest = hashlib.sha256()
    for name in ("application_data.py", "decisions.py", "evaluate.py", "models_classical.py",
                 "models_quantum.py", "resources.py", "experiments/applications.py"):
        digest.update(name.encode())
        digest.update((ROOT / name).read_bytes())
    return digest.hexdigest()


def run_application(name, args):
    data = load_application(name, download=not args.offline)
    split_factory, chronological, split_name = split_protocol(data, args.quick)
    seeds = tuple(args.seeds) if args.seeds else ((0,) if args.quick else (0, 1, 2))
    trials = args.trials if args.trials is not None else (2 if args.quick else 10)
    if trials < 1:
        raise ValueError("trials must be positive")
    policies = policies_for(name)
    base = Path(args.output) if args.output else ROOT / "results" / ("tmp/applications_quick" if args.quick else "applications")
    output = base / name
    output.mkdir(parents=True, exist_ok=True)
    (output / "models").mkdir(exist_ok=True)
    metadata = {
        "dataset": name, "source": data.metadata, "split": split_name,
        "seeds": list(seeds), "trials": trials, "quick": args.quick,
        "selection_metric": "average_precision", "calibration_fraction": .2,
        "n_qubits": 4, "matched_train_cap": args.max_train,
        "policies": [asdict(p) for p in policies], "code_sha256": code_hash(),
        "data_sha256": hashlib.sha256(data.X.tobytes() + data.y.tobytes()).hexdigest(),
        "n_samples": len(data.y), "n_positive": int(np.sum(data.y == 1)),
        "n_raw_features": data.X.shape[1], "python": platform.python_version(),
        "versions": {package: version(package) for package in
                     ("numpy", "pandas", "scikit-learn", "pennylane", "threadpoolctl")},
        "cpu_threads_per_process": 1,
        "primary_policy": {"clinical": "recall95", "secom": "capacity10", "scania": "workshop_cost"}[name],
        "limitations": ["simulators only", "threshold targets refer to calibration, not guaranteed test performance",
                        "holdout seed repetitions are not independent test datasets",
                        "sensor perturbations are illustrative stress tests, not measured hardware noise"],
    }
    manifest_path = output / "manifest.json"
    if args.resume and manifest_path.exists():
        prior = json.loads(manifest_path.read_text())
        if prior != metadata:
            raise ValueError(f"Cannot resume changed data/code/configuration: {manifest_path}")
    manifest_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    frames = []
    for model_name, (factory, space, full_features) in model_roster(args.quick).items():
        metrics_path = output / "models" / f"{model_name}.csv"
        pred_path = output / "models" / f"{model_name}_predictions.csv.gz"
        if args.resume and metrics_path.exists() and pred_path.exists():
            frames.append(pd.read_csv(metrics_path))
            print(f"  {name}/{model_name}: resumed", flush=True)
            continue
        start = time.perf_counter()
        predictions = []
        cap = (240 if args.quick else args.max_train)
        if full_features and not args.quick:
            cap = None
        df = evaluate(factory, data.X, data.y, name=model_name, dataset=name,
                      n_components=None if full_features else 4,
                      preprocessor_factory=lambda full=full_features: application_preprocessor(None if full else 4),
                      seeds=seeds, n_splits=2 if args.quick else 5,
                      param_space=space, n_trials=trials, train_size=cap,
                      selection_metric="average_precision", policies=policies,
                      split_factory=split_factory, time_ordered=chronological,
                      test_perturbations={"sensor_noise_5pct": sensor_noise,
                                          "missing_5pct": missing_measurements},
                      prediction_rows=predictions)
        df["representation"] = "all_features" if full_features else "shared_pca4"
        df["comparison"] = "deployment_reference" if full_features else "matched_inputs"
        df["split_protocol"] = split_name
        df.to_csv(metrics_path, index=False)
        pd.DataFrame(predictions).to_csv(pred_path, index=False, compression="gzip")
        frames.append(df)
        pd.concat(frames, ignore_index=True).to_csv(output / "metrics.csv", index=False)
        print(f"  {name}/{model_name}: {time.perf_counter() - start:.1f}s", flush=True)
    metrics = pd.concat(frames, ignore_index=True)
    metrics.to_csv(output / "metrics.csv", index=False)
    clean = metrics[(metrics.test_set == "cv_fold") & (metrics.policy == metadata["primary_policy"])]
    columns = ["average_precision", "recall", "precision", "inspection_rate", "cost_per_case",
               "train_time_s", "infer_time_s", "n_train", "n_calibration"]
    summary = clean.groupby(["model", "comparison"])[columns].agg(["mean", "std"])
    summary.to_csv(output / "summary.csv")
    print(f"\n{name}: {metadata['primary_policy']}\n{summary.round(4).to_string()}\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", "clinical", "secom", "scania"), default="all")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--offline", action="store_true", help="require cached public datasets")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--trials", type=int)
    parser.add_argument("--max-train", type=int, default=2400)
    args = parser.parse_args()
    if args.max_train < 100:
        parser.error("--max-train must be at least 100")
    names = ("clinical", "secom", "scania") if args.dataset == "all" else (args.dataset,)
    for name in names:
        if args.download_only:
            if name != "clinical":
                print(fetch_archive(name, download=not args.offline))
        else:
            with threadpool_limits(limits=1):
                run_application(name, args)


if __name__ == "__main__":
    main()
