import numpy as np
from sklearn.base import clone
from sklearn.metrics import average_precision_score

from stable_angle_kernel import angle_fidelity, AnalyticAngleQuantumKernelSVC, ClassicalAngleKernelSVC
from models_quantum import QuantumKernelSVC
from models_classical import fourier_features


def test_identity_is_independently_verified_against_statevectors_circuits_and_features():
    X = np.random.default_rng(18).uniform(0, np.pi, (12, 4))
    analytic = angle_fidelity(X, X)
    raw = QuantumKernelSVC(n_qubits=4)
    circuit = QuantumKernelSVC(n_qubits=4, method="compute_uncompute")
    features = fourier_features(X, 1) / 4  # norm^2 = 2^4
    assert np.allclose(analytic, raw.kernel(X, X), atol=1e-12, rtol=0)
    assert np.allclose(analytic, circuit.kernel(X, X), atol=1e-12, rtol=0)
    assert np.allclose(analytic, features @ features.T, atol=1e-12, rtol=0)


def test_nearly_constant_imbalanced_kernel_has_identical_rankings_and_scores():
    rng = np.random.default_rng(51)
    X = .4 + rng.normal(0, .003, (300, 4))
    y = np.full(240, -1)
    y[::16] = 1
    q = clone(AnalyticAngleQuantumKernelSVC(C=5.3)).fit(X[:240], y)
    c = clone(ClassicalAngleKernelSVC(C=5.3)).fit(X[:240], y)
    qs, cs = q.decision_function(X[240:]), c.decision_function(X[240:])
    assert np.array_equal(qs, cs)
    assert np.array_equal(np.argsort(qs, kind="stable"), np.argsort(cs, kind="stable"))
    test_labels = np.where(np.arange(60) % 10 == 0, 1, -1)
    assert average_precision_score(test_labels, qs) == average_precision_score(test_labels, cs)


def test_analytic_backend_does_not_replace_finite_shot_circuits(monkeypatch):
    q = AnalyticAngleQuantumKernelSVC(eval_mode="shots")
    q.X_train_ = np.zeros((4, 4))
    calls = []
    def overlap(A, B, noisy=False):
        calls.append(noisy)
        return np.ones((len(A), len(B))) * .5
    monkeypatch.setattr(q, "_overlap_circuit", overlap)
    q._test_kernel(np.zeros((2, 4)))
    assert calls == [False]
