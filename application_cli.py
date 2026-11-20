"""Train a local application bundle, then rank new measurement CSVs for review.

    python application_cli.py train --dataset secom --model boost_full --offline
    python application_cli.py predict --bundle artifacts/secom/boost_full --input artifacts/secom/boost_full/heldout_example.csv --policy capacity10 --output artifacts/secom/boost_full/decisions.csv

The bundle retains the fitted pipeline and frozen calibration thresholds. This
is a local research prototype; scores are rankings, not calibrated probabilities.
Only load bundles produced locally by this project (Python pickle format).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from application_data import ROOT, application_preprocessor, load_application
from decisions import DecisionPolicy, apply_policy, decision_metrics, select_threshold
from evaluate import _holdout_indices, _pipeline, _subsample, tune
from experiments.applications import model_roster, policies_for, split_protocol
from models_quantum import VQCClassifier
from stable_angle_kernel import AnalyticAngleQuantumKernelSVC, ClassicalAngleKernelSVC


def deployment_model_spec(name):
    """Use corrected ideal angle arithmetic for newly trained local bundles."""
    factory, space, full = model_roster()[name]
    if name == "qkernel_angle":
        factory = lambda seed: AnalyticAngleQuantumKernelSVC(n_qubits=4, seed=seed)
    elif name == "fourier_kernel_l1":
        factory = lambda seed: ClassicalAngleKernelSVC(seed=seed)
    return factory, space, full


def serialize_bundle(bundle):
    """Persist numerical VQC state rather than a simulator QNode closure."""
    model = bundle["pipeline"].named_steps["model"]
    if not isinstance(model, VQCClassifier):
        return pickle.dumps(bundle, protocol=5)
    circuit = model.__dict__.pop("circuit_", None)
    try:
        return pickle.dumps({**bundle, "rebuild_vqc_circuit": True}, protocol=5)
    finally:
        if circuit is not None:
            model.circuit_ = circuit


def deserialize_bundle(content):
    bundle = pickle.loads(content)
    if bundle.get("rebuild_vqc_circuit", False):
        model = bundle["pipeline"].named_steps["model"]
        model.circuit_ = model._build_qnode("exact")
    return bundle


def train(args):
    data = load_application(args.dataset, download=not args.offline)
    splits, chronological, protocol = split_protocol(data, False)
    if splits is None:
        tr, te = next(StratifiedKFold(5, shuffle=True, random_state=args.seed).split(data.X, data.y))
    else:
        tr, te = next(iter(splits(args.seed)))
    factory, space, full = deployment_model_spec(args.model)
    if not full:
        tr = np.sort(_subsample(tr, data.y, 2400, args.seed)) if chronological else _subsample(tr, data.y, 2400, args.seed)
    fit_idx, cal_idx = _holdout_indices(data.y[tr], .2, args.seed, chronological)
    fitting, calibration = tr[fit_idx], tr[cal_idx]
    prep = lambda: application_preprocessor(None if full else 4)
    start = time.perf_counter()
    best = tune(factory, data.X[fitting], data.y[fitting], seed=args.seed,
                n_components=None if full else 4, angle_max=np.pi, param_space=space, n_trials=10,
                preprocessor_factory=prep, selection_metric="average_precision", time_ordered=chronological)
    pipe = _pipeline(factory, args.seed, None if full else 4, np.pi, best,
                     preprocessor_factory=prep)
    pipe.fit(data.X[fitting], data.y[fitting])
    cal_scores = pipe.decision_function(data.X[calibration])
    policies = policies_for(args.dataset)
    thresholds = {p.name: select_threshold(data.y[calibration], cal_scores, p) for p in policies}
    output = Path(args.output) if args.output else ROOT / "artifacts" / args.dataset / args.model
    output.mkdir(parents=True, exist_ok=True)
    feature_names = [f"feature_{i:03d}" for i in range(data.X.shape[1])]
    bundle = {"pipeline": pipe, "policies": policies, "thresholds": thresholds,
              "feature_names": feature_names, "dataset": args.dataset, "model": args.model}
    content = serialize_bundle(bundle)
    (output / "pipeline.pkl").write_bytes(content)
    pd.DataFrame(columns=feature_names).to_csv(output / "input_template.csv", index=False)
    example = pd.DataFrame(data.X[te[:20]], columns=feature_names)
    example.insert(0, "case_id", [f"heldout_{i}" for i in te[:20]])
    example.to_csv(output / "heldout_example.csv", index=False)
    pd.DataFrame({"case_id": example.case_id, "heldout_label": data.y[te[:20]]}).to_csv(output / "heldout_example_labels.csv", index=False)
    serializable_params = {key: value.item() if isinstance(value, np.generic) else value for key, value in best.items()}
    metadata = {"dataset": args.dataset, "model": args.model, "seed": args.seed,
                "source": data.metadata, "split_protocol": protocol, "n_fit": len(fitting),
                "n_calibration": len(calibration), "n_heldout": len(te),
                "selection_metric": "average_precision", "trials": 10, "params": serializable_params,
                "thresholds": {key: value if np.isfinite(value) else None for key, value in thresholds.items()},
                "policies": [asdict(p) for p in policies], "n_raw_features": len(feature_names),
                "feature_order": "original source measurement order; timestamps, labels and IDs excluded",
                "fit_and_tune_seconds": time.perf_counter() - start,
                "bundle_sha256": hashlib.sha256(content).hexdigest(),
                "kernel_backend": "analytic_angle" if args.model in {"qkernel_angle", "fourier_kernel_l1"} else "model_default",
                "scope": "local retrospective research prototype; no clinical or production validation"}
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    # A diagnostic holdout check uses the already frozen model and policies.
    scores = pipe.decision_function(data.X[te])
    rows = [{"policy": p.name, **decision_metrics(data.y[te], scores,
                    apply_policy(scores, p, thresholds[p.name]), fp_cost=p.fp_cost, fn_cost=p.fn_cost)}
            for p in policies]
    pd.DataFrame(rows).to_csv(output / "holdout_metrics.csv", index=False)
    print(f"Saved {output}; fit={len(fitting)}, calibration={len(calibration)}, held-out={len(te)}")


def rank_measurements(bundle, frame, policy_name):
    expected = bundle["feature_names"]
    supplied = [c for c in frame.columns if c != "case_id"]
    if supplied != expected:
        raise ValueError("Input schema/order differs from input_template.csv; labels and timestamps are not inputs")
    if frame.empty:
        raise ValueError("Input contains no measurement rows")
    numeric = frame[expected].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if np.isinf(numeric).any():
        raise ValueError("Infinite measurement values are not supported; missing entries may be blank")
    policies = {p.name: p for p in bundle["policies"]}
    if policy_name not in policies:
        raise ValueError(f"Unknown policy {policy_name}; choose from {sorted(policies)}")
    policy = policies[policy_name]
    scores = bundle["pipeline"].decision_function(numeric)
    pred = apply_policy(scores, policy, bundle["thresholds"][policy_name])
    return pd.DataFrame({"case_id": frame.case_id.to_numpy() if "case_id" in frame else np.arange(len(frame)),
                         "ranking_score": scores, "selected_for_review": pred == 1,
                         "policy": policy_name})


def predict(args):
    bundle_dir = Path(args.bundle)
    content = (bundle_dir / "pipeline.pkl").read_bytes()
    metadata = json.loads((bundle_dir / "manifest.json").read_text())
    if hashlib.sha256(content).hexdigest() != metadata["bundle_sha256"]:
        raise ValueError("Model bundle checksum mismatch")
    if Path(args.input).resolve() == Path(args.output).resolve():
        raise ValueError("Input and output paths must differ")
    bundle = deserialize_bundle(content)
    frame = pd.read_csv(args.input)
    decisions = rank_measurements(bundle, frame, args.policy)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    decisions.to_csv(args.output, index=False)
    print(f"Ranked {len(decisions)} cases; {int(decisions.selected_for_review.sum())} selected for review. Wrote {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    training = sub.add_parser("train")
    training.add_argument("--dataset", choices=("clinical", "secom", "scania"), required=True)
    training.add_argument("--model", choices=tuple(model_roster()), default="boost_full")
    training.add_argument("--seed", type=int, default=0)
    training.add_argument("--offline", action="store_true")
    training.add_argument("--output")
    inference = sub.add_parser("predict")
    inference.add_argument("--bundle", required=True)
    inference.add_argument("--input", required=True)
    inference.add_argument("--policy", default="capacity10")
    inference.add_argument("--output", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        train(args) if args.action == "train" else predict(args)


if __name__ == "__main__":
    main()
