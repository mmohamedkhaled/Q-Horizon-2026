import json

import numpy as np
import pandas as pd
import pytest

from experiments import fashion
from run_fashion_repeats import prepare, repetition_report


def fake_pilot(path):
    config = dict(sizes=[50, 200, 1000], seeds=[0, 1, 2], steps=200,
                  models=list(fashion.MODEL_NAMES), pilot=True)
    fashion.write_json(path / "manifest.json", fashion.provenance(config))
    labels, test_ids = np.array([0, 1]), np.array([1001, 1002])
    for seed in config["seeds"]:
        for size in config["sizes"]:
            folder = path / f"seed_{seed}" / f"budget_{size}"
            fashion.atomic_npz(folder / "split.npz", fit_ids=np.arange(size * 4 // 5),
                               validation_ids=np.arange(size * 4 // 5, size),
                               test_ids=test_ids, test_labels=labels)
            for name in config["models"]:
                prediction = folder / f"{name}.npz"
                fashion.atomic_npz(prediction, test_ids=test_ids, test_labels=labels, test_prediction=labels)
                fashion.write_json(folder / f"{name}.json", dict(
                    model=name, seed=seed, label_budget=size, test=dict(accuracy=1.),
                    predictions_sha256=fashion.sha256(prediction)))


def test_extension_reuses_original_runs_without_changing_source(tmp_path):
    source, target = tmp_path / "pilot", tmp_path / "extended"
    fake_pilot(source)
    original_hash = fashion.sha256(source / "manifest.json")
    config = prepare(source, target)
    assert config["seeds"] == list(range(10))
    assert fashion.sha256(source / "manifest.json") == original_hash
    assert not (target / "seed_3").exists()
    for path in source.glob("seed_*/*/*"):
        assert fashion.sha256(path) == fashion.sha256(target / path.relative_to(source))
    prepare(source, target)  # interruption/resumption is idempotent
    (target / "seed_0" / "budget_50" / "qcnn.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="differs"):
        prepare(source, target)


def test_extension_rejects_corrupt_source_before_copying(tmp_path):
    source, target = tmp_path / "pilot", tmp_path / "extended"
    fake_pilot(source)
    (source / "seed_2" / "budget_1000" / "qcnn.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        prepare(source, target)
    assert not target.exists()


def test_extension_rejects_changed_training_protocol(tmp_path):
    source = tmp_path / "pilot"
    fake_pilot(source)
    path = source / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["source_sha256"]["fashion_models.py"] = "changed"
    fashion.write_json(path, manifest)
    with pytest.raises(ValueError, match="changed"):
        prepare(source, tmp_path / "extended")


def test_repeat_summary_retains_bad_runs_and_counts_wins(tmp_path):
    rows = []
    for seed in range(10):
        for name in fashion.MODEL_NAMES:
            accuracy = .94 if name == "qcnn" else (.65 if seed == 2 else .945)
            rows.append(dict(seed=seed, model=name, label_budget=50, accuracy=accuracy))
    pd.DataFrame(rows).to_csv(tmp_path / "metrics.csv", index=False)
    repetition_report(tmp_path)
    result = pd.read_csv(tmp_path / "repeated_comparison.csv").iloc[0]
    assert result.qcnn_wins == 1
    assert result.cnn_wins == 9
    assert result.cnn_below_80_percent == 1
    assert result.cnn_mean == pytest.approx((9 * .945 + .65) / 10)
    assert result.qcnn_mean > result.cnn_mean
    assert len(pd.read_csv(tmp_path / "paired_runs.csv")) == 10
    pd.DataFrame(rows[:-7]).to_csv(tmp_path / "metrics.csv", index=False)
    with pytest.raises(ValueError, match="ten"):
        repetition_report(tmp_path)
