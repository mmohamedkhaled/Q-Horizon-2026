# SPDX-License-Identifier: Apache-2.0
"""Eight-qubit QCNN and small classical controls for Fashion-MNIST.

Circuit 9b and the 44-parameter CNN architecture follow Hur, Kim & Park
(2022), arXiv:2108.00661, and the authors' Apache-2.0 repository:
https://github.com/takh04/QCNN (QCNN_circuit.py, unitary.py, CNN.py).
This implementation uses persistent Adam state for ALL neural models.
Architecture adapted and implementation rewritten by QHorizon contributors,
2026. See docs/third_party/QCNN_LICENSE.txt and QCNN_NOTICE.md.
"""
from __future__ import annotations

import numpy as np
import autograd.numpy as anp
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


def su4_filter(p, a, b):
    # U3(theta,phi,lambda) up to an irrelevant global phase. Primitive
    # rotations avoid an Autograd complex-to-real warning in U3's matrix VJP.
    def u3(t, wire):
        qml.RZ(t[2], wires=wire)
        qml.RY(t[0], wires=wire)
        qml.RZ(t[1], wires=wire)

    u3(p[:3], a)
    u3(p[3:6], b)
    qml.CNOT(wires=[a, b])
    qml.RY(p[6], wires=a)
    qml.RZ(p[7], wires=b)
    qml.CNOT(wires=[b, a])
    qml.RY(p[8], wires=a)
    qml.CNOT(wires=[a, b])
    u3(p[9:12], a)
    u3(p[12:15], b)


PAIRS = (((0, 7), (0, 1), (2, 3), (4, 5), (6, 7), (1, 2), (3, 4), (5, 6)),
         ((0, 6), (0, 2), (4, 6), (2, 4)), ((0, 4),))


def qcnn_circuit():
    dev = qml.device("default.qubit", wires=8)

    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def circuit(x, weights):
        for wire in range(8):
            qml.RY(x[..., wire], wires=wire)
        for level, pairs in enumerate(PAIRS):
            for a, b in pairs:
                su4_filter(weights[level * 15:(level + 1) * 15], a, b)
        # Pooling is implicit: discarded wires are never acted on again.
        return qml.expval(qml.PauliZ(4))
    return circuit


def cnn_logits(x, w):
    """Conv(1->3,k=2,pad=1), maxpool2, Conv(3->3), maxpool2, Dense(6->2).

    9 + 21 + 14 = 44 parameters. PCA order, not pixel adjacency, is used.
    """
    h = x[:, :, None]
    cursor, channels = 0, 1
    for _ in range(2):
        kernel = anp.reshape(w[cursor:cursor + 2 * channels * 3], (2, channels, 3))
        cursor += 2 * channels * 3
        bias = w[cursor:cursor + 3]
        cursor += 3
        pad = anp.zeros((len(x), 1, channels))
        h = anp.concatenate((pad, h, pad), axis=1)
        h = anp.maximum(0., anp.dot(h[:, :-1], kernel[0]) +
                        anp.dot(h[:, 1:], kernel[1]) + bias)
        length = h.shape[1] // 2 * 2
        h = anp.maximum(h[:, :length:2], h[:, 1:length:2])
        channels = 3
    h = anp.reshape(h, (len(x), 6))
    return anp.dot(h, anp.reshape(w[cursor:cursor + 12], (6, 2))) + w[cursor + 12:]


class FashionNeuralClassifier(ClassifierMixin, BaseEstimator):
    """Shared cross-entropy/Adam/minibatch protocol; y is {0,1}."""
    def __init__(self, kind="qcnn", lr=.01, steps=200, batch_size=25, seed=0, verbose=False):
        self.kind = kind
        self.lr = lr
        self.steps = steps
        self.batch_size = batch_size
        self.seed = seed
        self.verbose = verbose

    def _probability(self, x, w):
        if self.kind == "qcnn":
            return (1. - self.circuit_(x, w)) / 2.
        if self.kind == "cnn":
            logits = cnn_logits(x, w)
            delta = logits[:, 1] - logits[:, 0]
        else:
            h = anp.tanh(anp.dot(x, anp.reshape(w[:32], (8, 4))) + w[32:36])
            delta = anp.dot(h, w[36:40]) + w[40]
        return .5 * (anp.tanh(delta / 2.) + 1.)

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        if self.kind not in ("qcnn", "cnn", "mlp"):
            raise ValueError("kind must be qcnn, cnn or mlp")
        if X.ndim != 2 or X.shape[1] != 8 or not np.isfinite(X).all():
            raise ValueError("Expected finite (N,8) angle features")
        if y.shape != (len(X),) or set(np.unique(y)) != {0, 1}:
            raise ValueError("Expected both binary labels 0 and 1")
        if self.steps < 1 or self.batch_size < 1 or self.lr <= 0:
            raise ValueError("Training settings must be positive")
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = 8
        self.n_params_ = {"qcnn": 45, "cnn": 44, "mlp": 41}[self.kind]
        self.circuit_ = qcnn_circuit() if self.kind == "qcnn" else None
        # Separate initialization and sampling streams: ALL models see the same batches.
        rng = np.random.default_rng(self.seed)
        initial = rng.uniform(0., 2 * np.pi, self.n_params_) if self.kind == "qcnn" else rng.normal(0., .3, self.n_params_)
        weights = pnp.array(initial, requires_grad=True)
        batch_rng = np.random.default_rng(self.seed + 100003)
        optimizer = qml.AdamOptimizer(stepsize=self.lr)
        self.loss_history_ = []
        for step in range(self.steps):
            ids = batch_rng.integers(0, len(X), size=self.batch_size)
            xb, yb = X[ids], y[ids]

            def loss(w):
                p = anp.clip(self._probability(xb, w), 1e-9, 1. - 1e-9)
                return -anp.mean(yb * anp.log(p) + (1 - yb) * anp.log(1 - p))

            weights, value = optimizer.step_and_cost(loss, weights)
            if not np.isfinite(value) or not np.isfinite(weights).all():
                raise FloatingPointError("Non-finite neural training loss/weights")
            self.loss_history_.append(float(value))
            if self.verbose and ((step + 1) % 50 == 0 or step + 1 == self.steps):
                print(f"      update {step + 1}/{self.steps}, batch loss={float(value):.4f}", flush=True)
        self.weights_ = np.asarray(weights)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "weights_")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != 8 or not np.isfinite(X).all():
            raise ValueError("Expected finite (N,8) angle features")
        p = np.concatenate([np.asarray(self._probability(
            X[i:i + 64], self.weights_)).reshape(-1)
            for i in range(0, len(X), 64)])
        p = np.clip(p, 0., 1.)
        return np.column_stack((1 - p, p))

    def decision_function(self, X):
        return self.predict_proba(X)[:, 1] - .5

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)
