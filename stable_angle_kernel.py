"""Canonical ideal angle fidelity, with independent circuit validation in tests.

RY product states have fidelity product_i cos((x_i-z_i)/2)^2. Evaluating this
identity directly avoids roundoff introduced by constructing statevectors and
then taking overlaps. Using the same arithmetic for equivalent ideal kernels
prevents the SVM solver from amplifying backend-dependent roundoff. This does
not promise stability to changes in the data or solve arbitrary ill-conditioning.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.svm import SVC

from models_quantum import QuantumKernelSVC


def angle_fidelity(A, B):
    A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[1] or not A.shape[1]:
        raise ValueError("inputs must have the same nonzero feature count")
    if not np.isfinite(A).all() or not np.isfinite(B).all():
        raise ValueError("kernel inputs must be finite")
    result = np.ones((len(A), len(B)))
    for column in range(A.shape[1]):
        # This also avoids cancellation in (1+cos(delta))/2 near delta=pi.
        delta = A[:, column, None] - B[None, :, column]
        result *= np.cos(delta / 2) ** 2
    return result


class AnalyticAngleQuantumKernelSVC(QuantumKernelSVC):
    """Ideal quantum angle kernel evaluated analytically, not on hardware.

    Shots/noisy evaluation still uses the inherited independent overlap circuit.
    ZZ and other encodings remain in the original QuantumKernelSVC class.
    """

    def __init__(self, n_qubits=4, C=1.0, eval_mode="exact", seed=0):
        super().__init__(n_qubits=n_qubits, encoding="angle", C=C,
                         method="analytic_angle", eval_mode=eval_mode, seed=seed)

    def kernel(self, A, B):
        return angle_fidelity(A, B)


class ClassicalAngleKernelSVC(ClassifierMixin, BaseEstimator):
    """The normalized L=1 Fourier kernel, using its exact angle identity."""

    def __init__(self, C=1.0, seed=0):
        self.C, self.seed = C, seed

    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=float).copy()
        self.svc_ = SVC(kernel="precomputed", C=self.C, random_state=self.seed)
        self.svc_.fit(angle_fidelity(self.X_train_, self.X_train_), y)
        self.classes_ = self.svc_.classes_
        return self

    def decision_function(self, X):
        return self.svc_.decision_function(angle_fidelity(X, self.X_train_))

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)
