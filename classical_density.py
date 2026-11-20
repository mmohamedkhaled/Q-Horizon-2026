"""Explicit classical density-matrix features for small quantum feature maps.

This is a classical simulation reference, feasible here because D2 uses only
two or three qubits. It makes no claim of efficient simulation at large n.
"""

from __future__ import annotations

import numpy as np
import pennylane as qml
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.svm import SVC

from models_quantum import ENCODINGS


def density_features(X, encoding="zz"):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not 1 <= X.shape[1] <= 6:
        raise ValueError("explicit density features support 1 to 6 qubits only")
    if encoding not in ENCODINGS:
        raise ValueError(f"unknown encoding: {encoding}")
    wires = list(range(X.shape[1]))
    device = qml.device("default.qubit", wires=wires)

    @qml.qnode(device)
    def circuit(x):
        ENCODINGS[encoding](x, wires)
        return qml.state()

    states = np.asarray(circuit(X)).reshape(len(X), -1)
    rho = (states[:, :, None] * states[:, None, :].conj()).reshape(len(X), -1)
    # The real Euclidean inner product equals Tr(rho_x rho_z), the fidelity.
    return np.hstack([rho.real, rho.imag])


class DensityFeatureSVC(ClassifierMixin, BaseEstimator):
    def __init__(self, encoding="zz", C=1.0, seed=0):
        self.encoding, self.C, self.seed = encoding, C, seed

    def fit(self, X, y):
        self.svc_ = SVC(kernel="linear", C=self.C, random_state=self.seed)
        self.svc_.fit(density_features(X, self.encoding), y)
        self.classes_ = self.svc_.classes_
        return self

    def decision_function(self, X):
        return self.svc_.decision_function(density_features(X, self.encoding))

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)
