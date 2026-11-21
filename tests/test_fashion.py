import gzip
import json
import struct
from argparse import Namespace

import numpy as np
import pennylane as qml
from pennylane import numpy as anp
import pytest

from fashion_data import angle_preprocessor, budget_indices, fetch_fashion, read_idx
from fashion_models import FashionNeuralClassifier, qcnn_circuit
from experiments import fashion


def test_idx_rejects_bad_size_and_preserves_pixels(tmp_path):
    path = tmp_path / "images.gz"
    pixels = np.arange(2 * 784, dtype=np.uint8).reshape(2, 784)
    header = struct.pack(">IIII", 2051, 2, 28, 28)
    path.write_bytes(gzip.compress(header + pixels.tobytes()))
    assert np.array_equal(read_idx(path), pixels)
    path.write_bytes(gzip.compress(header + pixels.tobytes()[:-1]))
    with pytest.raises(ValueError, match="payload"):
        read_idx(path)


def test_download_cache_rejects_corruption_without_network(tmp_path):
    (tmp_path / next(iter(fashion.HASHES))).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        fetch_fashion(tmp_path)


def test_budgets_are_nested_balanced_and_include_validation():
    y = np.repeat([0, 1], 100)
    fit_small, val_small = budget_indices(y, 50, 3)
    fit_large, val_large = budget_indices(y, 100, 3)
    assert len(fit_small) + len(val_small) == 50
    assert set(fit_small) <= set(fit_large)
    assert set(val_small) <= set(val_large)
    assert not set(fit_large) & set(val_large)
    assert y[fit_small].sum() == len(fit_small) // 2
    assert np.array_equal(fit_small, budget_indices(y, 50, 3)[0])


def test_preprocessing_has_no_heldout_batch_dependence():
    rng = np.random.default_rng(3)
    prep = angle_preprocessor(0).fit(rng.random((30, 784)))
    point = rng.random((1, 784))
    before = prep.transform(point)
    with_extreme = prep.transform(np.concatenate((point, np.full((1, 784), 1e5))))
    # BLAS may choose a different multiplication path for one versus two rows.
    assert np.allclose(before, with_extreme[:1], atol=1e-13, rtol=0)
    assert np.array_equal(before, prep.transform(point))
    assert np.isfinite(with_extreme).all()
    assert with_extreme.min() >= 0 and with_extreme.max() <= np.pi + 1e-12


def test_qcnn_gradient_matches_finite_difference_and_supports_batches():
    circuit = qcnn_circuit()
    rng = np.random.default_rng(1)
    x = rng.uniform(0, np.pi, (3, 8))
    weights = anp.array(rng.normal(size=45), requires_grad=True)
    batch = circuit(x, weights)
    assert np.allclose(batch, [circuit(row, weights) for row in x])
    gradient = qml.grad(lambda w: anp.mean(circuit(x, w)))(weights)
    direction = rng.normal(size=45)
    eps = 1e-5
    numerical = (np.mean(circuit(x, weights + eps * direction)) -
                 np.mean(circuit(x, weights - eps * direction))) / (2 * eps)
    assert np.linalg.norm(gradient) > 1e-5
    assert np.dot(gradient, direction) == pytest.approx(numerical, abs=1e-7)


@pytest.mark.parametrize("kind,count", [("qcnn", 45), ("cnn", 44), ("mlp", 41)])
def test_neural_training_changes_predictions_and_is_reproducible(kind, count):
    rng = np.random.default_rng(7)
    x, y = rng.uniform(0, np.pi, (10, 8)), np.tile([0, 1], 5)
    a = FashionNeuralClassifier(kind, steps=2, batch_size=4, seed=2).fit(x, y)
    b = FashionNeuralClassifier(kind, steps=2, batch_size=4, seed=2).fit(x, y)
    one_step = FashionNeuralClassifier(kind, steps=1, batch_size=4, seed=2).fit(x, y)
    assert a.n_params_ == count
    assert np.allclose(a.predict_proba(x).sum(axis=1), 1)
    assert np.array_equal(a.weights_, b.weights_)
    assert not np.array_equal(a.weights_, one_step.weights_)
    assert np.isfinite(a.loss_history_).all()


def test_angle_kernel_matches_independent_state_overlap():
    rng = np.random.default_rng(4)
    a, b = rng.uniform(0, np.pi, (3, 8)), rng.uniform(0, np.pi, (4, 8))

    def state(row):
        result = np.ones(1)
        for theta in row:
            result = np.kron(result, [np.cos(theta / 2), np.sin(theta / 2)])
        return result

    expected = np.array([[np.dot(state(x), state(y)) ** 2 for y in b] for x in a])
    assert np.allclose(fashion.angle_kernel(a, b), expected, atol=1e-14)


def test_end_to_end_resume_and_corruption_detection(tmp_path, monkeypatch):
    rng = np.random.default_rng(9)
    train = (rng.random((60, 784)), np.repeat([0, 1], 30), np.arange(60))
    test = (rng.random((10, 784)), np.tile([0, 1], 5), np.arange(100, 110))
    monkeypatch.setattr(fashion, "load_fashion", lambda: (train, test))
    args = Namespace(sizes=[20], seeds=[0], steps=1, pilot=True, output=str(tmp_path), resume=False)
    fashion.run(args)
    assert (tmp_path / "summary.md").exists()
    assert (tmp_path / "learning_curves.png").exists()
    folder = tmp_path / "seed_0" / "budget_20"
    before = (folder / "qcnn.json").read_bytes()
    args.resume = True
    monkeypatch.setattr(fashion, "fit_cell", lambda *args: pytest.fail("Completed model was retrained"))
    fashion.run(args)
    assert before == (folder / "qcnn.json").read_bytes()
    record = json.loads(before)
    assert record["n_fit"] + record["n_validation"] == 20
    assert record["n_params"] == 45
    (folder / "qcnn.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Damaged"):
        fashion.run(args)


def test_changed_config_cannot_resume(tmp_path):
    fashion.prepare_output(tmp_path, {"steps": 200}, False)
    with pytest.raises(ValueError, match="changed"):
        fashion.prepare_output(tmp_path, {"steps": 1}, True)
