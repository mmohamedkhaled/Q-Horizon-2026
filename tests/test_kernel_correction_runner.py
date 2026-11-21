import hashlib
import json
from types import SimpleNamespace

import numpy as np

import experiments.correct_angle_kernels as correction


def test_correction_persists_matching_metrics_and_resumes_without_refitting(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    X, y = rng.normal(size=(80, 6)), np.tile([-1, 1], 40)
    original = {"quick": False, "data_sha256": hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest(),
                "seeds": [0], "trials": 1, "matched_train_cap": 24}
    source = tmp_path / "results/applications/clinical"
    source.mkdir(parents=True)
    (source / "manifest.json").write_text(json.dumps(original))
    monkeypatch.setattr(correction, "ROOT", tmp_path)
    monkeypatch.setattr(correction, "correction_hash", lambda: "fixture")
    monkeypatch.setattr(correction, "load_application", lambda *args, **kwargs:
                        SimpleNamespace(name="clinical", X=X, y=y))
    correction.run("clinical")
    output = tmp_path / "results/kernel_correction/clinical"
    proof = json.loads((output / "equivalence.json").read_text())
    assert proof["identical_scores_and_decisions"]
    assert proof["identical_clean_and_stressed_metrics"]
    assert proof["prediction_pairs"] == 80

    def forbidden(*args, **kwargs):
        raise AssertionError("complete correction checkpoints must not retrain")
    monkeypatch.setattr(correction, "evaluate", forbidden)
    correction.run("clinical")
