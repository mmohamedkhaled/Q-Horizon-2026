"""Re-evaluate ONLY the two equivalent angle kernels; preserve original runs.

    python -m experiments.correct_angle_kernels --dataset all

Writes results/kernel_correction/<dataset> rather than overwriting historical
benchmarks. The same splits, tuning draws, calibration and policies are reused.
No VQC, boosting or QCNN training is performed.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from threadpoolctl import threadpool_limits

from application_data import ROOT, load_application, application_preprocessor
from evaluate import evaluate
from experiments.applications import policies_for, split_protocol
from stable_angle_kernel import AnalyticAngleQuantumKernelSVC, ClassicalAngleKernelSVC


def correction_hash():
    digest = hashlib.sha256()
    for name in ("stable_angle_kernel.py", "experiments/correct_angle_kernels.py"):
        digest.update(name.encode())
        digest.update((ROOT / name).read_bytes())
    return digest.hexdigest()


def run(name):
    original = json.loads((ROOT / "results/applications" / name / "manifest.json").read_text())
    if original["quick"]:
        raise ValueError("correction requires the original full-run manifest")
    data = load_application(name, download=False)
    if hashlib.sha256(data.X.tobytes() + data.y.tobytes()).hexdigest() != original["data_sha256"]:
        raise ValueError("dataset differs from original run")
    split_factory, chronological, split_name = split_protocol(data, False)
    output = ROOT / "results/kernel_correction" / name
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"original_manifest": original, "correction_sha256": correction_hash(),
                "backend": "analytic product cos(delta/2)^2; ideal angle fidelity = normalized Fourier L1",
                "scope": "two angle models only; no change to original VQC or other model results"}
    path = output / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError(f"correction configuration changed: use a separate output snapshot: {output}")
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    frames, predictions = [], []
    models = {"qkernel_angle": lambda seed: AnalyticAngleQuantumKernelSVC(n_qubits=4, seed=seed),
              "fourier_kernel_l1": lambda seed: ClassicalAngleKernelSVC(seed=seed)}
    for model, factory in models.items():
        metrics_path, pred_path = output / f"{model}.csv", output / f"{model}_predictions.csv.gz"
        if not (metrics_path.exists() and pred_path.exists()):
            start, rows = time.perf_counter(), []
            df = evaluate(factory, data.X, data.y, name=model, dataset=name, n_components=4,
                          preprocessor_factory=lambda: application_preprocessor(4),
                          seeds=tuple(original["seeds"]), n_splits=5,
                          param_space={"C": loguniform(.01, 1000)}, n_trials=original["trials"],
                          train_size=original["matched_train_cap"], selection_metric="average_precision",
                          policies=policies_for(name), split_factory=split_factory,
                          time_ordered=chronological,
                          test_perturbations=_perturbations(), prediction_rows=rows)
            df["representation"], df["comparison"] = "shared_pca4", "matched_inputs"
            df["split_protocol"], df["kernel_backend"] = split_name, "analytic_angle"
            pred = pd.DataFrame(rows)
            metrics_tmp = metrics_path.with_suffix(".csv.tmp")
            predictions_tmp = pred_path.with_suffix(".gz.tmp")
            df.to_csv(metrics_tmp, index=False)
            pred.to_csv(predictions_tmp, index=False, compression="gzip")
            predictions_tmp.replace(pred_path)
            metrics_tmp.replace(metrics_path)
            print(f"  corrected {name}/{model}: {time.perf_counter()-start:.1f}s", flush=True)
        pred = pd.read_csv(pred_path)
        df = pd.read_csv(metrics_path)
        frames.append(df)
        predictions.append(pred)
    keys = ["seed", "fold", "sample_index"]
    a, b = [p.sort_values(keys).reset_index(drop=True) for p in predictions]
    cols = [c for c in a if c == "score" or c.startswith("prediction_")]
    if not a[keys + ["label"]].equals(b[keys + ["label"]]) or not np.array_equal(a[cols].to_numpy(), b[cols].to_numpy()):
        raise AssertionError("equivalent kernels produced different scores or operational decisions")
    metric_keys = ["seed", "fold", "test_set", "policy"]
    checked = metric_keys + ["threshold", "accuracy", "average_precision", "roc_auc",
                             "tp", "fp", "fn", "tn", "recall", "precision", "inspection_rate"]
    ma, mb = [f.sort_values(metric_keys).reset_index(drop=True)[checked] for f in frames]
    if not ma.equals(mb):
        raise AssertionError("equivalent kernels disagree on clean or stressed evaluation metrics")
    pd.concat(frames, ignore_index=True).to_csv(output / "metrics.csv", index=False)
    (output / "equivalence.json").write_text(json.dumps({
        "identical_scores_and_decisions": True, "identical_clean_and_stressed_metrics": True,
        "prediction_pairs": len(a),
        "correction_sha256": correction_hash()}, indent=2) + "\n", encoding="utf-8")
    print(f"  {name}: identical held-out scores and decisions verified", flush=True)


def _perturbations():
    from experiments.applications import sensor_noise, missing_measurements
    return {"sensor_noise_5pct": sensor_noise, "missing_5pct": missing_measurements}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", "clinical", "secom", "scania"), default="all")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for name in (("clinical", "secom", "scania") if args.dataset == "all" else (args.dataset,)):
            run(name)


if __name__ == "__main__":
    main()
