import numpy as np
import pytest

from application_data import application_preprocessor, fetch_archive, parse_scania_csv
from models_classical import FourierKernelSVC, fourier_features, fourier_kernel
from models_quantum import QuantumKernelSVC
from resources import estimate_resources


@pytest.mark.parametrize("frequency", [1, 2, 3])
def test_implicit_kernel_matches_explicit_features_and_is_psd(frequency):
    X = np.random.default_rng(3).uniform(-3, 3, (17, 4))
    F = fourier_features(X, frequency)
    K = fourier_kernel(X, X, frequency, normalize=False)
    assert np.allclose(K, F @ F.T, atol=1e-10)
    assert np.linalg.eigvalsh(K).min() >= -1e-10
    assert np.allclose(np.diag(fourier_kernel(X, X, frequency)), 1)


def test_classical_angle_kernel_reproduces_quantum_predictions():
    X = np.random.default_rng(9).uniform(0, np.pi, (40, 4))
    y = np.tile([-1, 1], 20)
    classical = FourierKernelSVC(C=2).fit(X[:30], y[:30])
    quantum = QuantumKernelSVC(n_qubits=4, C=2).fit(X[:30], y[:30])
    assert np.allclose(classical.decision_function(X[30:]), quantum.decision_function(X[30:]), atol=1e-6)
    assert np.array_equal(classical.predict(X[30:]), quantum.predict(X[30:]))


def test_large_fourier_space_never_calls_explicit_feature_expansion(monkeypatch):
    import models_classical
    def forbidden(*args, **kwargs):
        raise AssertionError("explicit expansion would have 7**10 columns")
    monkeypatch.setattr(models_classical, "fourier_features", forbidden)
    X = np.random.default_rng(0).normal(size=(20, 10))
    model = FourierKernelSVC(max_freq=3).fit(X, np.tile([-1, 1], 10))
    assert model.decision_function(X[:3]).shape == (3,)


def test_imputation_and_scaling_ignore_future_measurements():
    train = np.array([[0, 1, np.nan], [2, 3, 5], [4, 5, 5]], dtype=float)
    prep = application_preprocessor(1).fit(train)
    assert prep["impute"].statistics_.tolist() == [2, 3, 5]
    assert prep.transform([[1e6, np.nan, 99]]).shape == (1, 1)
    assert prep["impute"].statistics_.tolist() == [2, 3, 5]


def test_source_cache_corruption_is_rejected_without_network(tmp_path):
    (tmp_path / "secom.zip").write_bytes(b"damaged archive")
    with pytest.raises(ValueError, match="checksum"):
        fetch_archive("secom", tmp_path, download=False)


def test_kernel_resource_estimate_counts_pairwise_measurements():
    model = QuantumKernelSVC(n_qubits=4)
    cost = estimate_resources(model, 10, 3, shots=100)
    assert cost["hardware_train_circuits_est"] == 45
    assert cost["hardware_infer_shots_est"] == 3000
    assert cost["two_qubit_gates_per_circuit"] == 0


def test_scania_license_preamble_and_nonstandard_line_endings_are_preserved_correctly():
    content = b"Copyright example, not a data row\r\r\nGPL notice\r\r\nclass,aa_000,ab_000\r\r\npos,12,na\r\r\nneg,3,7\r\r\n"
    frame = parse_scania_csv(content)
    assert frame.shape == (2, 3)
    assert frame["class"].tolist() == ["pos", "neg"]
    assert np.isnan(frame.ab_000.iloc[0])
