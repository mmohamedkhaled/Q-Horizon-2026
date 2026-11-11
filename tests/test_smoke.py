"""Fast checks that the core pieces work. Run with: python -m pytest -q"""

import numpy as np
import pytest

from data import load_d1, make_preprocessor
from evaluate import evaluate
from models_quantum import MAX_QUBITS, VQCClassifier


def test_d1_shape_and_labels():
    X, y = load_d1()
    assert X.shape == (569, 30)
    assert set(np.unique(y)) == {-1, 1}


def test_preprocessor_outputs_angles():
    X, _ = load_d1()
    Z = make_preprocessor(4).fit_transform(X)
    assert Z.shape == (569, 4)
    assert Z.min() >= 0.0 and Z.max() <= np.pi + 1e-9


def test_qubit_cap_enforced():
    X = np.zeros((4, MAX_QUBITS + 1))
    with pytest.raises(ValueError):
        VQCClassifier(n_qubits=MAX_QUBITS + 1, epochs=1).fit(X, np.array([1, -1, 1, -1]))


def test_vqc_runs_end_to_end():
    X, y = load_d1()
    df = evaluate(lambda s: VQCClassifier(n_qubits=2, n_layers=1, epochs=1, seed=s),
                  X[:120], y[:120], name="vqc", dataset="D1", n_components=2,
                  seeds=(0,), n_splits=2)
    assert len(df) == 2
    assert df["accuracy"].between(0, 1).all()
    assert (df["n_params"] == 1 * 2 * 2 + 1).all()


def test_kernel_methods_agree():
    """The fast statevector kernel equals the hardware-style compute-uncompute circuit."""
    from models_quantum import QuantumKernelSVC

    rng = np.random.default_rng(0)
    A, B = rng.uniform(0, np.pi, (5, 3)), rng.uniform(0, np.pi, (4, 3))
    for enc in ("angle", "zz"):
        fast = QuantumKernelSVC(n_qubits=3, encoding=enc).kernel(A, B)
        circ = QuantumKernelSVC(n_qubits=3, encoding=enc, method="compute_uncompute").kernel(A, B)
        assert np.allclose(fast, circ, atol=1e-8)


def test_mlp_param_budget_close_to_vqc():
    from models_classical import MatchedMLP, mlp_hidden_for_budget

    X, y = load_d1()
    target = 2 * 4 * 2 + 1  # 2-layer, 4-qubit VQC
    mlp = MatchedMLP(hidden=mlp_hidden_for_budget(4, target)).fit(make_preprocessor(4).fit_transform(X), y)
    assert abs(mlp.n_params_ - target) <= 4


def test_d2_features_are_not_rescaled():
    """D2 angles must reach the models unchanged (rescaling destroys its structure)."""
    X = np.random.default_rng(0).uniform(0, 2 * np.pi, (20, 3))
    assert np.array_equal(make_preprocessor(None, None).fit_transform(X), X)


def test_fourier_model_reproduces_angle_vqc_exactly():
    """An angle-encoded VQC is a sum of 3^d sine/cosine terms, so a linear model
    on those terms must reproduce it on unseen inputs."""
    from sklearn.linear_model import Ridge

    from models_classical import fourier_features

    rng = np.random.default_rng(1)
    X = rng.uniform(0, np.pi, (160, 3))
    y = np.where(np.sin(X).sum(axis=1) > 1.9, 1, -1)
    vqc = VQCClassifier(n_qubits=3, n_layers=2, epochs=2).fit(X[:120], y[:120])
    F = fourier_features(X, max_freq=1)
    assert F.shape[1] == 3 ** 3
    copy = Ridge(alpha=1e-10, fit_intercept=False).fit(F[:120], vqc.decision_function(X[:120]))
    assert np.allclose(copy.predict(F[120:]), vqc.decision_function(X[120:]), atol=1e-6)


def test_qubo_matches_direct_energy():
    """w^T Q w + 1 equals the QBoost energy computed straight from its definition."""
    from qboost import all_teams, build_qubo, energies

    rng = np.random.default_rng(0)
    H = rng.choice([-1.0, 1.0], size=(40, 5))
    y = rng.choice([-1.0, 1.0], size=40)
    lam = 0.03
    E = energies(build_qubo(H, y, lam)) + 1.0
    for w, e in zip(all_teams(5), E):
        direct = np.mean((H @ w / 5 - y) ** 2) + lam * w.sum()
        assert np.isclose(e, direct)


def test_ising_states_and_qcnn_layout():
    from data import load_d3
    from models_quantum import qcnn_layout

    states, y, h = load_d3(n_spins=4, n_samples=10, seed=0)
    assert states.shape == (10, 16)
    assert np.allclose((states ** 2).sum(axis=1), 1.0)
    assert set(np.unique(y)) == {-1, 1} and np.all((h < 1) == (y == 1))
    assert qcnn_layout(8) == [[0, 1, 2, 3, 4, 5, 6, 7], [1, 3, 5, 7], [3, 7]]
