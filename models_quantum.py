"""Quantum models.

``VQCClassifier`` is a variational quantum classifier with a scikit-learn
interface, so ``evaluate.py`` treats it exactly like a classical model.

Circuit layout (n qubits, L layers):

    encoding(x)  ->  [ RY(t) RZ(t) on every qubit, then a CNOT ring ] x L  ->  <Z_0>

The prediction is sign(<Z_0> + b), where b is a trainable bias.
"""

from __future__ import annotations

import time

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.svm import SVC

MAX_QUBITS = 10  # competition rule


# --------------------------------------------------------------------------- #
# Encodings: functions (x, wires) -> None. ``x`` may be a single sample (n,)   #
# or a batch (B, n); PennyLane broadcasts over the batch dimension.            #
# --------------------------------------------------------------------------- #
def angle_encoding(x, wires) -> None:
    """One RY rotation per feature: qubit i is turned by angle x_i."""
    for i, w in enumerate(wires):
        qml.RY(x[..., i], wires=w)


def zz_encoding(x, wires, reps: int = 2) -> None:
    """ZZ / IQP feature map (Havlicek et al., 2019), as in Qiskit's ZZFeatureMap.

    Each repetition: Hadamard on every qubit, phase 2*x_i on qubit i, then for every
    pair (i, j) a ZZ phase 2*(pi - x_i)*(pi - x_j). The pair terms entangle qubits
    using products of features, which plain angle encoding cannot express.
    """
    n = len(wires)
    for _ in range(reps):
        for i, w in enumerate(wires):
            qml.Hadamard(wires=w)
            qml.RZ(2.0 * x[..., i], wires=w)
        for i in range(n):
            for j in range(i + 1, n):
                phi = 2.0 * (np.pi - x[..., i]) * (np.pi - x[..., j])
                qml.CNOT(wires=[wires[i], wires[j]])
                qml.RZ(phi, wires=wires[j])
                qml.CNOT(wires=[wires[i], wires[j]])


ENCODINGS = {
    "angle": angle_encoding,
    "zz": zz_encoding,
}


ENTANGLEMENTS = ("none", "linear", "ring")

# Illustrative noise model, applied at EVALUATION only (training is always exact).
# Per-qubit depolarizing after every circuit block (encoding, each layer), plus
# readout bit-flips. Order of magnitude of today's superconducting devices, not
# a model of any specific machine.
NOISE = {"depolarizing": 0.01, "readout": 0.02}
SHOTS = 1024


def ansatz_layer(weights_layer, wires, entanglement: str = "ring") -> None:
    """Trainable RY and RZ on every qubit, then CNOTs for entanglement.

    ``linear``: 0-1, 1-2, ..., (n-2)-(n-1). ``ring``: linear plus (n-1)-0.
    ``none``: no CNOTs (a product-state circuit).
    """
    n = len(wires)
    for i, w in enumerate(wires):
        qml.RY(weights_layer[i, 0], wires=w)
        qml.RZ(weights_layer[i, 1], wires=w)
    if entanglement == "none" or n == 1:
        return
    for i in range(n - 1):
        qml.CNOT(wires=[wires[i], wires[i + 1]])
    if entanglement == "ring" and n > 2:
        qml.CNOT(wires=[wires[n - 1], wires[0]])


def _depolarize(wires) -> None:
    for w in wires:
        qml.DepolarizingChannel(NOISE["depolarizing"], wires=w)


def _device(n_qubits: int, eval_mode: str, seed: int = 0):
    """Simulator for one evaluation mode. Seeded, so shot sampling is reproducible."""
    if eval_mode in ("exact", "shots"):
        return qml.device("default.qubit", wires=n_qubits, seed=seed)
    if eval_mode == "noisy":
        return qml.device("default.mixed", wires=n_qubits, seed=seed)
    raise ValueError(f"unknown eval_mode {eval_mode!r}; options: exact, shots, noisy")


def _balanced_cut(scores, y) -> float:
    """Cut c maximizing balanced accuracy of ``scores >= c`` on (training) labels y.

    Candidates are midpoints between consecutive distinct scores, plus one below
    all of them. Ties go to the cut closest to 0, so a cut that does not help
    leaves the model's own decision rule in place.
    """
    s = np.unique(scores)
    cuts = np.concatenate([[s[0] - 1.0], (s[:-1] + s[1:]) / 2.0])
    pred = scores[None, :] >= cuts[:, None]
    tpr = (pred & (y > 0)).sum(axis=1) / max(np.sum(y > 0), 1)
    tnr = (~pred & (y < 0)).sum(axis=1) / max(np.sum(y < 0), 1)
    best = np.flatnonzero(tpr + tnr == np.max(tpr + tnr))
    return float(cuts[best[np.argmin(np.abs(cuts[best]))]])


def _check_scale(scale) -> None:
    if not (np.isfinite(scale) and scale > 0):
        raise ValueError(f"scale must be a positive finite number, got {scale!r}")


class VQCClassifier(ClassifierMixin, BaseEstimator):
    """Variational quantum classifier with labels in {-1, +1}.

    Parameters
    ----------
    n_qubits : number of qubits; must equal the number of input features.
    n_layers : number of trainable layers.
    encoding : "angle", "zz", or "reupload" (angle encoding repeated before
        every trainable layer, which widens the set of functions it can express).
    entanglement : CNOT pattern in each layer: "none", "linear" or "ring".
    lr, epochs, batch_size : Adam optimizer settings.
    init_scale : std of the normal distribution used for initial angles.
    eval_mode : how ``decision_function`` runs the circuit: "exact"
        (statevector), "shots" (1,024 samples) or "noisy" (noise model + shots).
        Training is always exact.
    seed : controls initialization and mini-batch order.
    loss : "mse" (squared error against {-1, +1}) or "logistic"
        (mean log(1 + exp(-y * a * (out + b))), with a trainable output scale
        ``a`` starting at 3 so the bounded output can give confident predictions).
    class_weight : None or "balanced" (each sample's loss weighted by the inverse
        frequency of its class in the training data).
    threshold : "zero" (predict sign of the score) or "train" (the cut that
        maximizes balanced accuracy on the TRAINING scores, stored in
        ``threshold_`` and subtracted in ``decision_function``).
    scale : features are multiplied by this before every encoding (x -> scale * x).
    """

    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 2,
        encoding: str = "angle",
        entanglement: str = "ring",
        lr: float = 0.05,
        epochs: int = 30,
        batch_size: int = 32,
        init_scale: float = 0.1,
        eval_mode: str = "exact",
        seed: int = 0,
        loss: str = "mse",
        class_weight: str | None = None,
        threshold: str = "zero",
        scale: float = 1.0,
    ):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.encoding = encoding
        self.entanglement = entanglement
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.init_scale = init_scale
        self.eval_mode = eval_mode
        self.seed = seed
        self.loss = loss
        self.class_weight = class_weight
        self.threshold = threshold
        self.scale = scale

    # -- circuit ------------------------------------------------------------ #
    def _build_qnode(self, eval_mode: str = "exact"):
        if self.n_qubits > MAX_QUBITS:
            raise ValueError(f"n_qubits={self.n_qubits} exceeds the {MAX_QUBITS}-qubit cap")
        if self.encoding not in (*ENCODINGS, "reupload"):
            raise ValueError(f"unknown encoding {self.encoding!r}")
        if self.entanglement not in ENTANGLEMENTS:
            raise ValueError(f"unknown entanglement {self.entanglement!r}")
        _check_scale(self.scale)
        reupload = self.encoding == "reupload"
        encode = angle_encoding if reupload else ENCODINGS[self.encoding]
        wires = list(range(self.n_qubits))
        noisy = eval_mode == "noisy"
        dev = _device(self.n_qubits, eval_mode, self.seed)
        kw = {"interface": "autograd", "diff_method": "backprop"} if eval_mode == "exact" else {}
        shots = None if eval_mode == "exact" else SHOTS

        @qml.qnode(dev, shots=shots, **kw)
        def circuit(x, weights):
            for layer in range(self.n_layers):
                if layer == 0 or reupload:
                    encode(self.scale * x, wires)
                    if noisy:
                        _depolarize(wires)
                ansatz_layer(weights[layer], wires, self.entanglement)
                if noisy:
                    _depolarize(wires)
            if noisy:
                qml.BitFlip(NOISE["readout"], wires=0)
            return qml.expval(qml.PauliZ(0))

        return circuit

    # -- scikit-learn API --------------------------------------------------- #
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.shape[1] != self.n_qubits:
            raise ValueError(f"got {X.shape[1]} features for {self.n_qubits} qubits")
        if not set(np.unique(y)) <= {-1.0, 1.0}:
            raise ValueError("labels must be in {-1, +1}")
        if self.loss not in ("mse", "logistic"):
            raise ValueError(f"unknown loss {self.loss!r}; options: mse, logistic")
        if self.class_weight not in (None, "balanced"):
            raise ValueError(f"unknown class_weight {self.class_weight!r}; options: None, balanced")
        if self.threshold not in ("zero", "train"):
            raise ValueError(f"unknown threshold {self.threshold!r}; options: zero, train")

        self.classes_ = np.array([-1, 1])
        self.circuit_ = self._build_qnode()
        rng = np.random.default_rng(self.seed)
        logistic = self.loss == "logistic"

        # Per-sample loss weights, n / (2 * n_class) as in scikit-learn's "balanced".
        if self.class_weight == "balanced":
            n_pos, n_neg = np.sum(y > 0), np.sum(y < 0)
            sample_w = np.where(y > 0, len(y) / (2.0 * n_pos), len(y) / (2.0 * n_neg))
        else:
            sample_w = np.ones(len(y))

        weights = pnp.array(
            rng.normal(0.0, self.init_scale, size=(self.n_layers, self.n_qubits, 2)),
            requires_grad=True,
        )
        bias = pnp.array(0.0, requires_grad=True)
        params = [weights, bias] + ([pnp.array(3.0, requires_grad=True)] if logistic else [])
        opt = qml.AdamOptimizer(stepsize=self.lr)

        def cost(w, b, *a, Xb, yb, sb):
            out = self.circuit_(Xb, w) + b
            if logistic:
                # log(1 + exp(-m)) written as logaddexp so large margins cannot overflow
                return pnp.mean(sb * pnp.logaddexp(0.0, -yb * a[0] * out))
            return pnp.mean(sb * (out - yb) ** 2)

        self.loss_history_ = []
        start = time.perf_counter()
        n = len(X)
        for _ in range(self.epochs):
            order = rng.permutation(n)
            epoch_losses = []
            for i in range(0, n, self.batch_size):
                idx = order[i : i + self.batch_size]
                Xb = pnp.array(X[idx], requires_grad=False)
                yb = pnp.array(y[idx], requires_grad=False)
                sb = pnp.array(sample_w[idx], requires_grad=False)
                params, loss = opt.step_and_cost(
                    lambda *p: cost(*p, Xb=Xb, yb=yb, sb=sb), *params
                )
                params = list(params)
                epoch_losses.append(float(loss))
            self.loss_history_.append(float(np.mean(epoch_losses)))
        self.train_time_ = time.perf_counter() - start

        self.weights_ = np.array(params[0])
        self.bias_ = float(params[1])
        self.a_ = float(params[2]) if logistic else 1.0
        self.n_params_ = int(self.weights_.size + 1 + logistic)

        self.threshold_ = 0.0
        if self.threshold == "train":
            self.threshold_ = _balanced_cut(self._score(X, self.circuit_), y)
        return self

    def _score(self, X, circuit):
        out = circuit(pnp.array(X, requires_grad=False), self.weights_)
        return self.a_ * (np.asarray(out, dtype=float).reshape(-1) + self.bias_)

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        circuit = self.circuit_ if self.eval_mode == "exact" else self._build_qnode(self.eval_mode)
        return self._score(X, circuit) - self.threshold_

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)


class QuantumKernelSVC(ClassifierMixin, BaseEstimator):
    """SVM whose kernel is the overlap of encoded quantum states.

    k(x, x') = |<psi(x)|psi(x')>|^2, with |psi(x)> = encoding(x)|0...0>.

    ``method="compute_uncompute"`` runs the circuit you would run on hardware:
    encode x, apply the inverse encoding of x', and read the probability of
    measuring all zeros. It needs n qubits (a swap test would need 2n + 1) but
    N^2 circuit runs.

    ``method="statevector"`` (default) computes the same number exactly from the
    N simulated states. It is only possible in simulation, and it is why we do not
    need to cap the training-set size. A test checks that both methods agree.

    ``eval_mode`` sets how the TEST kernel is estimated (training is always exact):
    "exact"; "shots" (each entry estimated from 1,024 compute-uncompute runs);
    "noisy" (compute-uncompute under the noise model, then 1,024 shots).

    ``scale`` multiplies features before encoding (x -> scale * x) in every
    method. For angle encoding it sets the kernel's bandwidth, as gamma does for
    the RBF SVM. For ZZ it also changes the pair phases 2(pi - s x_i)(pi - s x_j).
    """

    def __init__(self, n_qubits: int = 4, encoding: str = "angle", C: float = 1.0,
                 method: str = "statevector", eval_mode: str = "exact", seed: int = 0,
                 scale: float = 1.0):
        self.n_qubits = n_qubits
        self.encoding = encoding
        self.C = C
        self.method = method
        self.eval_mode = eval_mode
        self.seed = seed
        self.scale = scale

    def _check(self):
        if self.n_qubits > MAX_QUBITS:
            raise ValueError(f"n_qubits={self.n_qubits} exceeds the {MAX_QUBITS}-qubit cap")
        if self.encoding not in ENCODINGS:
            raise ValueError(f"unknown encoding {self.encoding!r}")
        _check_scale(self.scale)

    def _states(self, X):
        encode = ENCODINGS[self.encoding]
        wires = list(range(self.n_qubits))
        dev = qml.device("default.qubit", wires=self.n_qubits)

        @qml.qnode(dev)
        def state(x):
            encode(self.scale * x, wires)
            return qml.state()

        return np.asarray(state(np.asarray(X, dtype=float))).reshape(len(X), -1)

    def _overlap_circuit(self, A, B, noisy: bool = False, chunk: int = 4096):
        encode = ENCODINGS[self.encoding]
        wires = list(range(self.n_qubits))
        dev = qml.device("default.mixed" if noisy else "default.qubit", wires=self.n_qubits)

        @qml.qnode(dev)
        def circuit(x1, x2):
            encode(self.scale * x1, wires)
            if noisy:
                _depolarize(wires)
            qml.adjoint(encode)(self.scale * x2, wires)
            if noisy:
                _depolarize(wires)
                for w in wires:
                    qml.BitFlip(NOISE["readout"], wires=w)
            return qml.probs(wires=wires)

        A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
        ia, ib = np.meshgrid(np.arange(len(A)), np.arange(len(B)), indexing="ij")
        ia, ib = ia.ravel(), ib.ravel()
        p0 = np.concatenate([
            np.asarray(circuit(A[ia[i:i + chunk]], B[ib[i:i + chunk]])).reshape(-1, 2 ** self.n_qubits)[:, 0]
            for i in range(0, len(ia), chunk)
        ])
        return p0.reshape(len(A), len(B))

    def kernel(self, A, B):
        if self.method == "statevector":
            Sa, Sb = self._states(A), self._states(B)
            return np.abs(Sa.conj() @ Sb.T) ** 2
        if self.method == "compute_uncompute":
            return self._overlap_circuit(A, B)
        raise ValueError(f"unknown method {self.method!r}")

    def fit(self, X, y):
        self._check()
        X = np.asarray(X, dtype=float)
        if X.shape[1] != self.n_qubits:
            raise ValueError(f"got {X.shape[1]} features for {self.n_qubits} qubits")
        start = time.perf_counter()
        self.X_train_ = X
        self.svc_ = SVC(kernel="precomputed", C=self.C, random_state=self.seed)
        self.svc_.fit(self.kernel(X, X), y)
        self.classes_ = self.svc_.classes_
        self.train_time_ = time.perf_counter() - start
        return self

    def _test_kernel(self, X):
        if self.eval_mode == "exact":
            return self.kernel(X, self.X_train_)
        if self.eval_mode not in ("shots", "noisy"):
            raise ValueError(f"unknown eval_mode {self.eval_mode!r}")
        p0 = self._overlap_circuit(X, self.X_train_, noisy=self.eval_mode == "noisy")
        rng = np.random.default_rng(self.seed)
        return rng.binomial(SHOTS, np.clip(p0, 0.0, 1.0)) / SHOTS

    def decision_function(self, X):
        return self.svc_.decision_function(self._test_kernel(np.asarray(X, dtype=float)))

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)


# --------------------------------------------------------------------------- #
# QCNN for quantum-native data (D3)                                            #
# --------------------------------------------------------------------------- #
def _conv_block(p, a, b) -> None:
    """Two-qubit convolution block (6 parameters, shared across a layer)."""
    qml.RY(p[0], wires=a)
    qml.RY(p[1], wires=b)
    qml.IsingZZ(p[2], wires=[a, b])
    qml.IsingXX(p[3], wires=[a, b])
    qml.RY(p[4], wires=a)
    qml.RY(p[5], wires=b)


def _pool(p, source, target) -> None:
    """Pooling: rotate ``target`` conditioned on ``source``, then ignore ``source``.

    Equivalent to measuring ``source`` and applying a rotation that depends on
    the outcome (2 parameters, shared across a layer).
    """
    qml.CRZ(p[0], wires=[source, target])
    qml.CRX(p[1], wires=[source, target])


def qcnn_layout(n_qubits: int) -> list[list[int]]:
    """Active qubits at each level, for example 8 -> 4 -> 2 for 8 qubits."""
    levels, active = [], list(range(n_qubits))
    while len(active) > 1:
        levels.append(active)
        active = active[1::2] + ([active[-1]] if len(active) % 2 else [])
    return levels


class QCNNClassifier(ClassifierMixin, BaseEstimator):
    """Quantum convolutional neural network (Cong, Choi & Lukin, 2019).

    Input X holds quantum STATES (rows of 2**n_qubits amplitudes), loaded with
    ``qml.StatePrep``. On real hardware the state would arrive from a quantum
    experiment or sensor; loading a vector is a simulation convenience.

    Each level applies the same 2-qubit block to neighbouring pairs
    (convolution), then halves the qubits (pooling): 8 -> 4 -> 2 -> 1. The last
    qubit is measured: prediction = sign(<Z> + bias).

    ``eval_mode``: "exact", or "S=<int>" to estimate <Z> from S copies of the
    state (one single-qubit measurement per copy). The S-shot estimate is drawn
    from the exact binomial distribution of that measurement, which is
    statistically identical to sampling the circuit S times.
    """

    def __init__(self, n_qubits: int = 8, lr: float = 0.05, epochs: int = 40,
                 batch_size: int = 32, eval_mode: str = "exact", seed: int = 0):
        self.n_qubits = n_qubits
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.eval_mode = eval_mode
        self.seed = seed

    def _build_qnode(self):
        if self.n_qubits > MAX_QUBITS:
            raise ValueError(f"n_qubits={self.n_qubits} exceeds the {MAX_QUBITS}-qubit cap")
        levels = qcnn_layout(self.n_qubits)
        all_wires = list(range(self.n_qubits))
        last_level = levels[-1]
        out = last_level[1::2][-1] if len(last_level) > 1 else last_level[0]
        dev = qml.device("default.qubit", wires=self.n_qubits)

        @qml.qnode(dev, interface="autograd", diff_method="backprop")
        def circuit(states, conv, pool, last):
            qml.StatePrep(states, wires=all_wires)
            for lvl, active in enumerate(levels):
                for start in (0, 1):  # even pairs, then odd pairs
                    for i in range(start, len(active) - 1, 2):
                        _conv_block(conv[lvl], active[i], active[i + 1])
                for i in range(0, len(active) - 1, 2):
                    _pool(pool[lvl], active[i], active[i + 1])
            qml.RY(last[0], wires=out)
            return qml.expval(qml.PauliZ(out))

        return circuit, len(levels)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.shape[1] != 2 ** self.n_qubits:
            raise ValueError(f"expected states of length {2 ** self.n_qubits}, got {X.shape[1]}")
        self.classes_ = np.array([-1, 1])
        self.circuit_, n_levels = self._build_qnode()
        rng = np.random.default_rng(self.seed)
        params = [
            pnp.array(rng.uniform(-np.pi, np.pi, (n_levels, 6)), requires_grad=True),  # conv
            pnp.array(rng.uniform(-np.pi, np.pi, (n_levels, 2)), requires_grad=True),  # pool
            pnp.array(rng.uniform(-np.pi, np.pi, (1,)), requires_grad=True),           # last RY
            pnp.array(0.0, requires_grad=True),                                        # bias
        ]
        opt = qml.AdamOptimizer(stepsize=self.lr)

        def cost(conv, pool, last, bias, Xb, yb):
            return pnp.mean((self.circuit_(Xb, conv, pool, last) + bias - yb) ** 2)

        self.loss_history_ = []
        start = time.perf_counter()
        n = len(X)
        for _ in range(self.epochs):
            order = rng.permutation(n)
            losses = []
            for i in range(0, n, self.batch_size):
                idx = order[i:i + self.batch_size]
                Xb = pnp.array(X[idx], requires_grad=False)
                yb = pnp.array(y[idx], requires_grad=False)
                params, loss = opt.step_and_cost(
                    lambda c, p, l, b: cost(c, p, l, b, Xb, yb), *params)
                params = list(params)
                losses.append(float(loss))
            self.loss_history_.append(float(np.mean(losses)))
        self.train_time_ = time.perf_counter() - start
        self.conv_, self.pool_, self.last_ = (np.array(p) for p in params[:3])
        self.bias_ = float(params[3])
        self.n_params_ = int(self.conv_.size + self.pool_.size + self.last_.size + 1)
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        exp = np.asarray(self.circuit_(pnp.array(X, requires_grad=False),
                                       self.conv_, self.pool_, self.last_), dtype=float).reshape(-1)
        if self.eval_mode != "exact":
            if not self.eval_mode.startswith("S="):
                raise ValueError(f"unknown eval_mode {self.eval_mode!r}")
            copies = int(self.eval_mode[2:])
            rng = np.random.default_rng(self.seed + 7919)
            ups = rng.binomial(copies, np.clip((1.0 + exp) / 2.0, 0.0, 1.0))
            exp = 2.0 * ups / copies - 1.0
        return exp + self.bias_

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)
