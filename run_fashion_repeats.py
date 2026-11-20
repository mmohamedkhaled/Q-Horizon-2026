"""Extend the completed three-run Fashion pilot to ten runs without retraining it.

Usage: python -u run_fashion_repeats.py
       python run_fashion_repeats.py --prepare-only
"""
from __future__ import annotations

import argparse
from argparse import Namespace
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from scipy.stats import t

from experiments import fashion

ROOT = Path(__file__).resolve().parent


def validate_pilot(source):
    """Reuse only the agreed complete pilot from the unchanged training code."""
    source = Path(source)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    expected_config = dict(sizes=[50, 200, 1000], seeds=[0, 1, 2], steps=200,
                           models=list(fashion.MODEL_NAMES), pilot=True)
    if manifest["config"] != expected_config:
        raise ValueError("Expected the original three-seed, three-budget, 200-update pilot")
    if manifest != fashion.provenance(expected_config):
        raise ValueError("Pilot training source, protocol or environment changed; cannot reuse it")
    # Validate everything before copying a single model.
    for seed in expected_config["seeds"]:
        for size in expected_config["sizes"]:
            folder = source / f"seed_{seed}" / f"budget_{size}"
            with np.load(folder / "split.npz", allow_pickle=False) as split:
                if len(split["fit_ids"]) + len(split["validation_ids"]) != size:
                    raise ValueError(f"Invalid label budget in {folder}")
                if set(split["fit_ids"]) & set(split["validation_ids"]):
                    raise ValueError(f"Overlapping fit/validation examples in {folder}")
                test_ids, labels = split["test_ids"], split["test_labels"]
            for name in expected_config["models"]:
                record = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
                prediction = folder / f"{name}.npz"
                if fashion.sha256(prediction) != record["predictions_sha256"]:
                    raise ValueError(f"Prediction checksum mismatch: {prediction}")
                if record["seed"] != seed or record["label_budget"] != size or record["model"] != name:
                    raise ValueError(f"Mislabeled checkpoint: {prediction}")
                with np.load(prediction, allow_pickle=False) as saved:
                    if not np.array_equal(test_ids, saved["test_ids"]) or not np.array_equal(labels, saved["test_labels"]):
                        raise ValueError(f"Mismatched held-out examples: {prediction}")
                    accuracy = float(np.mean(saved["test_prediction"] == labels))
                    if abs(accuracy - record["test"]["accuracy"]) > 1e-12:
                        raise ValueError(f"Recorded accuracy mismatch: {prediction}")
    return manifest


def prepare(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output:
        raise ValueError("Expanded results need a separate output directory")
    old = validate_pilot(source)
    config = {**old["config"], "seeds": list(range(10))}
    fashion.prepare_output(output, fashion.provenance(config), resume=True)
    expansion = {
        "source_pilot": str(source), "pilot_manifest_sha256": fashion.sha256(source / "manifest.json"),
        "reused_seeds": [0, 1, 2], "new_seeds": list(range(3, 10)),
        "wrapper_sha256": fashion.sha256(Path(__file__)),
        "interpretation": "Expanded exploratory study after inspecting pilot test results",
        "low_accuracy_threshold": .80,
        "low_accuracy_note": "Descriptive threshold chosen after pilot, before seven additional runs",
    }
    expansion_path = output / "expansion.json"
    if expansion_path.exists():
        if json.loads(expansion_path.read_text(encoding="utf-8")) != expansion:
            raise ValueError("Expansion provenance changed; use a new output directory")
    else:
        fashion.write_json(expansion_path, expansion)
    for seed in old["config"]["seeds"]:
        for size in old["config"]["sizes"]:
            relative = Path(f"seed_{seed}") / f"budget_{size}"
            files = ["split.npz"] + [f"{name}.{ext}" for name in old["config"]["models"] for ext in ("json", "npz")]
            for filename in files:
                original, copied = source / relative / filename, output / relative / filename
                if copied.exists():
                    if fashion.sha256(original) != fashion.sha256(copied):
                        raise ValueError(f"Existing reused checkpoint differs: {copied}")
                else:
                    copied.parent.mkdir(parents=True, exist_ok=True)
                    temporary = copied.with_suffix(copied.suffix + ".tmp")
                    shutil.copyfile(original, temporary)
                    temporary.replace(copied)
    return config


def repetition_report(output):
    """Show run-to-run reliability separately from test-case uncertainty."""
    output = Path(output)
    data = pd.read_csv(output / "metrics.csv")
    rows, paired_rows = [], []
    for budget, group in data.groupby("label_budget"):
        paired = group.pivot(index="seed", columns="model", values="accuracy").sort_index()
        if list(paired.index) != list(range(10)) or paired.isna().any().any():
            raise ValueError("Repeat report requires all ten runs and all models")
        delta = paired.qcnn - paired.cnn_matched
        margin = float(t.ppf(.975, len(delta) - 1) * delta.std(ddof=1) / np.sqrt(len(delta)))
        rows.append(dict(label_budget=int(budget), qcnn_mean=float(paired.qcnn.mean()),
                         qcnn_sd=float(paired.qcnn.std()), cnn_mean=float(paired.cnn_matched.mean()),
                         cnn_sd=float(paired.cnn_matched.std()), mean_difference=float(delta.mean()),
                         seed_interval_low=float(delta.mean() - margin),
                         seed_interval_high=float(delta.mean() + margin),
                         qcnn_wins=int((delta > 1e-12).sum()), cnn_wins=int((delta < -1e-12).sum()),
                         ties=int((np.abs(delta) <= 1e-12).sum()),
                         qcnn_below_80_percent=int((paired.qcnn < .8).sum()),
                         cnn_below_80_percent=int((paired.cnn_matched < .8).sum())))
        for seed, row in paired.iterrows():
            paired_rows.append(dict(label_budget=int(budget), seed=int(seed), qcnn=row.qcnn,
                                    cnn=row.cnn_matched, difference=row.qcnn - row.cnn_matched))
    pd.DataFrame(rows).to_csv(output / "repeated_comparison.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(output / "paired_runs.csv", index=False)
    lines = ["# QCNN versus matched CNN: ten training runs", "",
             "All original runs are included. Same image counts, architectures, tuning choices and training updates.",
             "Each seed changes initialization, minibatches and the paired training/validation image selection, as in the pilot.",
             "This expands an inspected pilot; it is exploratory, not independent confirmation.", "",
             "| Labeled images | QCNN average | CNN average | QCNN wins | CNN wins | Ties |",
             "| --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        lines.append(f"| {row['label_budget']} | {row['qcnn_mean']:.2%} | {row['cnn_mean']:.2%} | "
                     f"{row['qcnn_wins']} | {row['cnn_wins']} | {row['ties']} |")
    lines.extend(["", "`paired_runs.csv` shows every individual result; no poorly performing run is discarded.",
                  "`repeated_comparison.csv` includes variability, counts below 80% accuracy, and approximate paired t intervals across seeds.",
                  "Those intervals condition on this dataset/test set, assume independent seed runs, and can be sensitive to skewed results with only ten runs.",
                  "The 80% threshold is descriptive, chosen after the pilot; it does not diagnose a training failure.",
                  "Test-case bootstrap intervals remain separately available in `paired_accuracy.csv`.",
                  "See `summary.md` for ALL classical baselines; QCNN-versus-CNN results alone do not establish superiority over classical classification."])
    (output / "repeated_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "results" / "fashion_pilot")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "fashion_repeats")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    config = prepare(args.source, args.output)
    print("Original runs 0-2 verified and reused. Additional runs: 3-9. Settings unchanged.", flush=True)
    if args.prepare_only:
        print(f"Prepared {args.output}; no training executed.", flush=True)
        return
    if args.summary_only:
        fashion.summarize(args.output)
    else:
        fashion.run(Namespace(sizes=config["sizes"], seeds=config["seeds"], steps=config["steps"],
                              pilot=True, output=str(args.output), resume=True))
    repetition_report(args.output)
    print(f"Read {args.output / 'repeated_comparison.md'}", flush=True)


if __name__ == "__main__":
    main()
