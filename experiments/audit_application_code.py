"""Audit that later code changes leave the saved application results valid.

    python -m experiments.audit_application_code [--recorded-ref 85f3592]

The application manifests fingerprint the code that produced them
(experiments.applications.code_hash). Stage 1 and Stage 2 of the quantum-model
work changed models_quantum.py (new VQC loss/threshold/class-weight options and
an input scale), so the fingerprint no longer matches, although the
applications only use the defaults, which were kept identical. Rather than
rerunning hours of benchmarks or weakening the check, this audit:

1. recovers the recorded sources from git and verifies they hash exactly to the
   fingerprint stored in every application manifest;
2. requires that the only fingerprinted file that changed is models_quantum.py;
3. fits the recorded and the current VQCClassifier / QuantumKernelSVC on the
   same inputs, with the applications' own search spaces and candidate draws,
   and requires bit-identical held-out scores, decisions and fitted parameters.

It writes results/applications/code_equivalence.json, which
make_application_report.py accepts only while the current code still hashes to
the audited value. Any further code change invalidates it.
"""

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.model_selection import ParameterSampler, StratifiedKFold

from application_data import ROOT, application_preprocessor, load_application
from experiments.applications import code_hash, model_roster

OUTPUT = ROOT / "results/applications/code_equivalence.json"
# The files experiments.applications.code_hash fingerprints, in its order; checked in run().
FINGERPRINTED = ("application_data.py", "decisions.py", "evaluate.py", "models_classical.py",
                 "models_quantum.py", "resources.py", "experiments/applications.py")
ALLOWED_CHANGES = {"models_quantum.py"}
APPLICATIONS = ("clinical", "secom", "scania")


def fingerprint(sources):
    digest = hashlib.sha256()
    for name in FINGERPRINTED:
        digest.update(name.encode())
        digest.update(sources[name])
    return digest.hexdigest()


def audit_hash():
    return hashlib.sha256((ROOT / "experiments/audit_application_code.py").read_bytes()).hexdigest()


def recorded_hashes():
    hashes = {json.loads((ROOT / "results/applications" / name / "manifest.json").read_text())["code_sha256"]
              for name in APPLICATIONS}
    if len(hashes) != 1:
        raise ValueError(f"application manifests disagree on the code fingerprint: {sorted(hashes)}")
    return hashes.pop()


def recorded_sources(ref):
    return {name: subprocess.check_output(["git", "show", f"{ref}:{name}"], cwd=ROOT) for name in FINGERPRINTED}


def load_recorded_models(source: bytes):
    """Import the recorded models_quantum.py as a separate module."""
    path = Path(tempfile.mkdtemp()) / "models_quantum_recorded.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("models_quantum_recorded", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def audit_inputs():
    """Real clinical data in the applications' representation, plus random angles."""
    data = load_application("clinical", download=False)
    tr, te = next(StratifiedKFold(5, shuffle=True, random_state=0).split(data.X, data.y))
    prep = application_preprocessor(4).fit(data.X[tr])
    rng = np.random.default_rng(0)
    yield "clinical", prep.transform(data.X[tr])[:80], data.y[tr][:80], prep.transform(data.X[te])[:40]
    X = rng.uniform(0, np.pi, (120, 4))
    X[:4] = [[0, 0, 0, 0], [np.pi] * 4, [0, np.pi, 0, np.pi], [np.pi, 0, np.pi, 0]]  # range edges
    y = np.where(np.sin(X[:, 0]) + np.cos(X[:, 1]) > 0.5, 1, -1)
    yield "random_angles", X[:80], y[:80], X[80:]


def compare(old_model, new_model, X, y, Xt):
    old_model.fit(X, y)
    new_model.fit(X, y)
    pairs = [(old_model.decision_function(Xt), new_model.decision_function(Xt)),
             (old_model.predict(Xt), new_model.predict(Xt))]
    for attr in ("weights_", "bias_", "n_params_"):
        if hasattr(old_model, attr):
            pairs.append((np.asarray(getattr(old_model, attr)), np.asarray(getattr(new_model, attr))))
    return all(np.array_equal(a, b) for a, b in pairs)


def run(ref, n_candidates):
    recorded = recorded_hashes()
    if fingerprint({n: (ROOT / n).read_bytes() for n in FINGERPRINTED}) != code_hash():
        raise ValueError("FINGERPRINTED no longer matches experiments.applications.code_hash")
    sources = recorded_sources(ref)
    if fingerprint(sources) != recorded:
        raise ValueError(f"{ref} does not reproduce the recorded fingerprint {recorded}")
    changed = sorted(n for n in FINGERPRINTED if sources[n] != (ROOT / n).read_bytes())
    if not set(changed) <= ALLOWED_CHANGES:
        raise ValueError(f"fingerprinted files changed beyond {sorted(ALLOWED_CHANGES)}: {changed}")

    import models_quantum as current
    old = load_recorded_models(sources["models_quantum.py"])
    roster = model_roster()
    classes = {"vqc_angle": "VQCClassifier", "qkernel_angle": "QuantumKernelSVC"}
    checks = []
    for label, X, y, Xt in audit_inputs():
        for model, cls in classes.items():
            space = roster[model][1]
            for seed in (0, 1):
                for params in ParameterSampler(space, n_iter=n_candidates, random_state=seed):
                    kwargs = dict(n_qubits=4, seed=seed, **params)
                    same = compare(getattr(old, cls)(**kwargs), getattr(current, cls)(**kwargs), X, y, Xt)
                    checks.append({"inputs": label, "model": model, "seed": seed,
                                   "params": {k: float(v) if isinstance(v, (float, np.floating)) else v
                                              for k, v in params.items()},
                                   "identical": bool(same)})
                    print(f"  {label:13s} {model:13s} seed {seed} {params}: "
                          f"{'identical' if same else 'DIFFERENT'}", flush=True)
    if not all(c["identical"] for c in checks):
        raise AssertionError("recorded and current model code disagree; rerun the applications")
    record = {
        "recorded_code_sha256": recorded, "recorded_ref": ref,
        "current_code_sha256": code_hash(), "changed_files": changed,
        "identical_outputs": True, "n_checks": len(checks),
        "scope": "VQCClassifier and QuantumKernelSVC as built by experiments.applications.model_roster "
                 "(default loss, threshold, class weight, encoding and scale; tuned lr, n_layers, epochs, C); "
                 "held-out scores, decisions and fitted parameters compared bit for bit",
        "audit_sha256": audit_hash(), "checks": checks,
    }
    OUTPUT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT.relative_to(ROOT)}: {len(checks)} identical checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recorded-ref", default="85f3592",
                        help="git revision holding the code the application results were produced with")
    parser.add_argument("--candidates", type=int, default=5,
                        help="search-space draws per model and seed (5 covers every epochs and n_layers value)")
    args = parser.parse_args()
    run(args.recorded_ref, args.candidates)


if __name__ == "__main__":
    main()
