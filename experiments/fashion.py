"""Leakage-controlled Fashion-MNIST QCNN learning curves.

Run download, pilot and full training explicitly; no training runs on import.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from fashion_data import HASHES, ROOT, angle_preprocessor, budget_indices, fetch_fashion, load_fashion
from fashion_models import FashionNeuralClassifier

MODEL_NAMES = ("qcnn", "cnn_matched", "mlp_matched", "logistic", "rbf_svm",
               "angle_kernel", "pixel_rbf_svm")
NEURAL = {"qcnn": "qcnn", "cnn_matched": "cnn", "mlp_matched": "mlp"}
PROTOCOL = {
    "task": "Fashion-MNIST 0 (T-shirt/top) versus 1 (trouser)",
    "hypothesis": "QCNN test accuracy exceeds strong matched-input baselines at small label budgets",
    "labels": "0=T-shirt/top; 1=trouser",
    "primary_metric": "test accuracy; select by validation accuracy, ties use first candidate",
    "label_budget": "80% fitting + 20% validation; PCA/scaling fit only on fitting images",
    "preprocessing": "pixels/255; flatten row-major; PCA8; component-wise train-only minmax to [0,pi], clipped",
    "architecture": "Hur et al. circuit 9b; 3 shared SU(4) filters; 45 parameters; measure wire 4",
    "comparison": "PCA-angle inputs identical except explicitly separate full-pixel RBF SVM",
    "optimizer": "persistent Adam; cross entropy; 200 updates by default; batch size 25 with replacement",
    "measurement": "ideal exact simulator; no hardware, shot/noise or speedup claim",
    "reference": "https://arxiv.org/abs/2108.00661",
    "test_policy": "official test split used only after candidate selection; no test-selected class pair",
}


def angle_kernel(a, b):
    # Explicit classical evaluation of the product-RY fidelity kernel.
    # Block rows/features to avoid an N*M*8 temporary for the largest budget.
    out = np.empty((len(a), len(b)))
    for start in range(0, len(a), 64):
        block = np.ones((min(64, len(a) - start), len(b)))
        for feature in range(a.shape[1]):
            delta = a[start:start + 64, feature, None] - b[None, :, feature]
            block *= np.cos(delta / 2.) ** 2
        out[start:start + 64] = block
    return out


def candidates(name, seed, steps):
    if name in NEURAL:
        return [(dict(lr=lr), FashionNeuralClassifier(NEURAL[name], lr=lr, steps=steps, seed=seed, verbose=True))
                for lr in (.003, .01, .03)]
    if name == "logistic":
        return [(dict(C=c), LogisticRegression(C=c, max_iter=2000, random_state=seed)) for c in (.1, 1., 10.)]
    if name == "angle_kernel":
        return [(dict(C=c), SVC(C=c, kernel=angle_kernel)) for c in (.1, 1., 10.)]
    if name in ("rbf_svm", "pixel_rbf_svm"):
        return [(dict(C=c, gamma=g), SVC(C=c, gamma=g, cache_size=512))
                for c, g in ((1., "scale"), (10., "scale"), (10., .01))]
    raise ValueError(name)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance(config):
    sources = ("fashion_data.py", "fashion_models.py", "experiments/fashion.py")
    return {
        "config": config, "protocol": PROTOCOL, "data_sha256": HASHES,
        "source_sha256": {p: sha256(ROOT / p) for p in sources},
        "python": sys.version,
        "packages": {p: importlib.metadata.version(p) for p in
                     ("numpy", "pennylane", "autograd", "scikit-learn", "scipy", "pandas", "threadpoolctl")},
    }


def scores(model, x):
    return np.asarray(model.decision_function(x), dtype=float).reshape(-1)


def measurements(y, prediction, score):
    return {"accuracy": float(accuracy_score(y, prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
            "roc_auc": float(roc_auc_score(y, score))}


def fit_cell(name, seed, steps, xf, yf, xv, yv, xt, yt):
    """No test evaluation occurs until the candidate has been frozen."""
    trials, best, best_accuracy = [], None, -1.
    total_start = time.perf_counter()
    for trial, (settings, model) in enumerate(candidates(name, seed, steps)):
        started = time.perf_counter()
        model.fit(xf, yf)
        seconds = time.perf_counter() - started
        val_pred = model.predict(xv)
        accuracy = float(accuracy_score(yv, val_pred))
        trials.append({"trial": trial, "settings": settings, "validation_accuracy": accuracy,
                       "fit_seconds": seconds,
                       "loss_history": getattr(model, "loss_history_", [])})
        print(f"    trial {trial + 1}/3: validation={accuracy:.3f}, fit={seconds:.1f}s", flush=True)
        if accuracy > best_accuracy:
            best, best_accuracy = (model, settings, trial), accuracy
    tuning_seconds = time.perf_counter() - total_start
    model, settings, selected = best
    started = time.perf_counter()
    test_score = scores(model, xt)
    # SVC's predict uses its own decision convention; preserve that implementation.
    if name in NEURAL or name == "logistic":
        test_pred = (test_score >= 0).astype(int)
    else:
        test_pred = model.predict(xt)
    inference_seconds = time.perf_counter() - started
    result = {
        "model": name, "seed": seed, "n_fit": len(yf), "n_validation": len(yv), "n_test": len(yt),
        "input_features": xf.shape[1], "qubits": 8 if name == "qcnn" else 0,
        "n_params": getattr(model, "n_params_", None),
        "selected_settings": settings, "selected_trial": selected,
        "validation_accuracy": best_accuracy,
        "training_accuracy": float(accuracy_score(yf, model.predict(xf))),
        "test": measurements(yt, test_pred, test_score), "trials": trials,
        "tuning_seconds": tuning_seconds, "selected_fit_seconds": trials[selected]["fit_seconds"],
        "test_inference_seconds": inference_seconds,
        "test_inference_note": "simulator/CPU wall time, including prediction calls; not quantum hardware runtime",
    }
    return result, dict(test_score=test_score, test_prediction=test_pred,
                        validation_prediction=model.predict(xv))


def config_from_args(args):
    sizes = [50, 200, 1000] if args.pilot else [50, 100, 200, 500, 1000, 4000, 12000]
    seeds = [0, 1, 2] if args.pilot else [0, 1, 2, 3, 4]
    sizes = args.sizes if args.sizes is not None else sizes
    seeds = args.seeds if args.seeds is not None else seeds
    if len(set(sizes)) != len(sizes) or any(s < 20 or s > 12000 or s % 10 for s in sizes):
        raise ValueError("Sizes must be unique multiples of 10 between 20 and 12000")
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds) or args.steps < 1:
        raise ValueError("Need unique nonnegative seeds and positive steps")
    return {"sizes": sorted(sizes), "seeds": seeds, "steps": args.steps,
            "models": list(MODEL_NAMES), "pilot": args.pilot}


def prepare_output(output, expected, resume):
    manifest = output / "manifest.json"
    if manifest.exists():
        actual = json.loads(manifest.read_text(encoding="utf-8"))
        if actual != expected:
            raise ValueError("Configuration, source or environment changed. Use a new --output directory.")
        if not resume:
            raise ValueError("Output already exists; use --resume or a new --output directory")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Refusing to use a nonempty output directory without a manifest")
        write_json(manifest, expected)


def run(args):
    config = config_from_args(args)
    output = Path(args.output) if args.output else ROOT / "results" / ("fashion_pilot" if args.pilot else "fashion")
    prepare_output(output, provenance(config), args.resume)
    (x, y, ids), (xt, yt, test_ids) = load_fashion()
    with threadpool_limits(limits=1):
        for seed in config["seeds"]:
            for size in config["sizes"]:
                fit, validation = budget_indices(y, size, seed)
                started = time.perf_counter()
                prep = angle_preprocessor(seed).fit(x[fit])
                xf, xv, x_test = (prep.transform(a) for a in (x[fit], x[validation], xt))
                prep_seconds = time.perf_counter() - started
                pca, scale = prep.steps[0][1], prep.steps[1][1]
                folder = output / f"seed_{seed}" / f"budget_{size}"
                atomic_npz(folder / "split.npz", fit_ids=ids[fit], validation_ids=ids[validation],
                           test_ids=test_ids, test_labels=yt, pca_components=pca.components_,
                           pca_mean=pca.mean_, scale=scale.scale_, offset=scale.min_)
                for name in MODEL_NAMES:
                    checkpoint, predictions = folder / f"{name}.json", folder / f"{name}.npz"
                    if checkpoint.exists():
                        record = json.loads(checkpoint.read_text(encoding="utf-8"))
                        if not predictions.exists() or sha256(predictions) != record["predictions_sha256"]:
                            raise ValueError(f"Damaged prediction checkpoint: {predictions}")
                        print(f"Skip completed {seed=} {size=} {name}", flush=True)
                        continue
                    print(f"Training {seed=} labels={size} fit={len(fit)} validation={len(validation)} {name}", flush=True)
                    pixel = name == "pixel_rbf_svm"
                    a, b, c = (x[fit], x[validation], xt) if pixel else (xf, xv, x_test)
                    result, pred = fit_cell(name, seed, args.steps, a, y[fit], b, y[validation], c, yt)
                    result.update(label_budget=size, preprocessing_seconds=0. if pixel else prep_seconds,
                                  pca_explained_variance=None if pixel else float(pca.explained_variance_ratio_.sum()))
                    atomic_npz(predictions, **pred, test_ids=test_ids, test_labels=yt)
                    result["predictions_sha256"] = sha256(predictions)
                    write_json(checkpoint, result)
    summarize(output)
    print(f"Completed. Read {output / 'summary.md'}", flush=True)


def summarize(output):
    """Summaries require a complete, intact run; never report a partial sweep."""
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    rows, predictions = [], {}
    for seed in config["seeds"]:
        for size in config["sizes"]:
            for name in config["models"]:
                folder = output / f"seed_{seed}" / f"budget_{size}"
                record = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
                path = folder / f"{name}.npz"
                if sha256(path) != record["predictions_sha256"]:
                    raise ValueError(f"Prediction checksum mismatch: {path}")
                with np.load(path, allow_pickle=False) as saved:
                    predictions[seed, size, name] = {k: saved[k] for k in saved.files}
                rows.append({**{k: record[k] for k in ("model", "seed", "label_budget", "n_fit", "n_validation",
                             "validation_accuracy", "training_accuracy", "tuning_seconds", "selected_fit_seconds",
                             "test_inference_seconds", "pca_explained_variance")}, **record["test"]})
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "metrics.csv", index=False)
    summary = frame.groupby(["label_budget", "model"], sort=False).agg(
        accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
        train_accuracy_mean=("training_accuracy", "mean"), tuning_seconds_mean=("tuning_seconds", "mean"))
    summary.to_csv(output / "learning_curves.csv")
    # Paired case bootstrap, averaging correctness across the SAME fixed seeds.
    # This is conditional on fitted models; it excludes retraining uncertainty.
    intervals = []
    for size in config["sizes"]:
        for name in config["models"]:
            if name == "qcnn":
                continue
            delta = []
            for seed in config["seeds"]:
                q, c = predictions[seed, size, "qcnn"], predictions[seed, size, name]
                if not np.array_equal(q["test_ids"], c["test_ids"]) or not np.array_equal(q["test_labels"], c["test_labels"]):
                    raise ValueError("Paired comparison has mismatched test cases")
                labels = q["test_labels"]
                delta.append((q["test_prediction"] == labels).astype(float) -
                             (c["test_prediction"] == labels).astype(float))
            difference = np.mean(delta, axis=0)
            rng = np.random.default_rng(8237)
            means = np.zeros(2000)
            for label in (0, 1):
                values = difference[labels == label]
                # Chunk to avoid a large bootstrap allocation.
                for start in range(0, len(means), 100):
                    idx = rng.integers(0, len(values), (100, len(values)))
                    means[start:start + 100] += values[idx].mean(axis=1) * len(values) / len(labels)
            low, high = np.quantile(means, [.025, .975])
            intervals.append(dict(label_budget=size, comparator=name, qcnn_minus_classical=float(difference.mean()),
                                  low=float(low), high=float(high)))
    pd.DataFrame(intervals).to_csv(output / "paired_accuracy.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    for name in config["models"]:
        values = summary.xs(name, level="model").sort_index()
        ax.errorbar(values.index, values.accuracy_mean, yerr=values.accuracy_std.fillna(0),
                    marker="o", capsize=3, label=name)
    ax.set(xscale="log", xlabel="Total labeled images (80% fit + 20% validation)",
           ylabel="Official-test accuracy", title="Fashion-MNIST: T-shirt/top versus trouser")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=180)
    fig.savefig(output / "learning_curves.pdf")
    plt.close(fig)
    lines = ["# Fashion-MNIST QCNN learning curves", "", PROTOCOL["task"], "",
             "PILOT: exploratory results; not confirmatory evidence." if config["pilot"] else
             "Predefined sweep. Report every size and baseline, including unfavorable outcomes.", "",
             "Accuracy is mean across seeds; error bars are seed standard deviations, not confidence intervals.",
             "Paired intervals condition on fitted models, exclude retraining uncertainty, and are not adjusted for multiple comparisons.",
             "The full-pixel SVM receives additional features and is a separate application reference.",
             "Training and inference times are classical CPU/simulator measurements; no hardware speedup claim.", "",
             "| Label budget | Model | Test accuracy | Seed SD |", "| --- | --- | --- | --- |"]
    for (size, name), row in summary.iterrows():
        sd = f"{row.accuracy_std:.4f}" if np.isfinite(row.accuracy_std) else "n/a"
        lines.append(f"| {size} | {name} | {row.accuracy_mean:.4f} | {sd} |")
    lines.extend(["", "See metrics.csv for training/validation accuracy and timings; paired_accuracy.csv for paired differences.",
                  "No conclusion about quantum superiority is generated automatically."])
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--sizes", type=int, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.download_only:
        fetch_fashion(download=True)
    elif args.summary_only:
        summarize(Path(args.output) if args.output else ROOT / "results" / ("fashion_pilot" if args.pilot else "fashion"))
    else:
        run(args)


if __name__ == "__main__":
    main()
