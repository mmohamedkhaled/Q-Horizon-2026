"""Classical baseline models. Each factory takes a seed and returns an
unfitted scikit-learn estimator with fit / predict / decision_function."""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def logistic_regression(seed: int = 0) -> LogisticRegression:
    return LogisticRegression(max_iter=1000, random_state=seed)


def svm_rbf(seed: int = 0) -> SVC:
    return SVC(kernel="rbf", random_state=seed)


def mlp_hidden_for_budget(n_inputs: int, n_params_target: int) -> int:
    """Hidden width h so a 1-hidden-layer MLP has about ``n_params_target`` parameters.

    Parameters = n_inputs*h + h (hidden biases) + h (output weights) + 1 (output bias).
    """
    return max(1, round((n_params_target - 1) / (n_inputs + 2)))


class MatchedMLP(ClassifierMixin, BaseEstimator):
    """A one-hidden-layer MLP sized to match the VQC's parameter count.

    Wraps scikit-learn's MLPClassifier to add ``decision_function`` and ``n_params_``.
    """

    def __init__(self, hidden: int = 3, alpha: float = 1e-4,
                 learning_rate_init: float = 1e-2, seed: int = 0):
        self.hidden = hidden
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.seed = seed

    def fit(self, X, y):
        # tanh + standardized inputs: with only a few hidden units, ReLU units can
        # "die" at initialization and the network then predicts one class for everyone.
        self.mlp_ = make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(self.hidden,), activation="tanh", alpha=self.alpha,
            learning_rate_init=self.learning_rate_init, max_iter=2000, random_state=self.seed,
        ))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.mlp_.fit(X, y)
        self.classes_ = self.mlp_.classes_
        net = self.mlp_[-1]
        self.n_params_ = int(sum(w.size for w in net.coefs_) + sum(b.size for b in net.intercepts_))
        return self

    def decision_function(self, X):
        pos = list(self.classes_).index(1)
        return self.mlp_.predict_proba(X)[:, pos] - 0.5

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)


def fourier_features(X, max_freq: int) -> np.ndarray:
    """All products over features of {1, cos(k x_i), sin(k x_i) : k = 1..max_freq}.

    This basis contains the outputs of circuits encoding each feature through
    Pauli rotations ``max_freq`` times. Circuit architectures constrain which
    coefficients they can realize (Schuld, Sweke & Meyer, 2021).
    Returns (n_samples, (2*max_freq + 1) ** n_features) columns.
    """
    X = np.asarray(X, dtype=float)
    per_feature = []
    for i in range(X.shape[1]):
        cols = [np.ones(len(X))]
        for k in range(1, max_freq + 1):
            cols += [np.cos(k * X[:, i]), np.sin(k * X[:, i])]
        per_feature.append(np.stack(cols, axis=1))
    out = per_feature[0]
    for B in per_feature[1:]:
        out = (out[:, :, None] * B[:, None, :]).reshape(len(X), -1)
    return out


class FourierFeatureClassifier(ClassifierMixin, BaseEstimator):
    """Logistic regression on a Fourier space containing the VQC's functions."""

    def __init__(self, max_freq: int = 1, C: float = 1.0, seed: int = 0):
        self.max_freq = max_freq
        self.C = C
        self.seed = seed

    def fit(self, X, y):
        F = fourier_features(X, self.max_freq)
        self.lr_ = LogisticRegression(C=self.C, max_iter=5000, random_state=self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.lr_.fit(F, y)
        self.classes_ = self.lr_.classes_
        self.n_params_ = int(self.lr_.coef_.size + self.lr_.intercept_.size)
        return self

    def decision_function(self, X):
        return self.lr_.decision_function(fourier_features(X, self.max_freq))

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)


def fourier_kernel(A, B, max_freq: int = 1, normalize: bool = True) -> np.ndarray:
    """Exact inner product of tensor Fourier features in O(N*M*d*L) time.

    K(x,z) = product_i [1 + sum_{k=1}^L cos(k*(x_i-z_i))]. Normalization
    divides each factor by L+1, giving unit diagonal. At L=1 this equals the
    angle-encoded quantum fidelity kernel, including its normalization.
    Only N*M temporary matrices are allocated, never exponential features.
    """
    if isinstance(max_freq, bool) or not isinstance(max_freq, (int, np.integer)) or max_freq < 1:
        raise ValueError("max_freq must be a positive integer")
    A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[1] or not A.shape[1]:
        raise ValueError("inputs must be matrices with the same nonzero feature count")
    if not np.isfinite(A).all() or not np.isfinite(B).all():
        raise ValueError("kernel inputs must be finite")
    result = np.ones((len(A), len(B)))
    for i in range(A.shape[1]):
        delta = A[:, i, None] - B[None, :, i]
        factor = np.ones_like(delta)
        for k in range(1, max_freq + 1):
            factor += np.cos(k * delta)
        if normalize:
            factor /= max_freq + 1
        result *= factor
    return result


class FourierKernelSVC(ClassifierMixin, BaseEstimator):
    """Classical SVM over the entire Fourier basis without materializing it."""

    def __init__(self, max_freq: int = 1, C: float = 1.0, seed: int = 0):
        self.max_freq, self.C, self.seed = max_freq, C, seed

    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=float).copy()
        self.svc_ = SVC(kernel="precomputed", C=self.C, random_state=self.seed)
        self.svc_.fit(fourier_kernel(self.X_train_, self.X_train_, self.max_freq), y)
        self.classes_ = self.svc_.classes_
        return self

    def decision_function(self, X):
        return self.svc_.decision_function(fourier_kernel(X, self.X_train_, self.max_freq))

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)


# --------------------------------------------------------------------------- #
# Classical learner for quantum-native data (D3)                               #
# --------------------------------------------------------------------------- #
def _hadamard_n(n: int) -> np.ndarray:
    H = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
    out = np.array([[1.0]])
    for _ in range(n):
        out = np.kron(out, H)
    return out


def _spin_table(n: int) -> np.ndarray:
    """(2**n, n) table of +1/-1 spin values for every measurement outcome."""
    idx = np.arange(2 ** n)
    return np.array([1 - 2 * ((idx >> (n - 1 - q)) & 1) for q in range(n)]).T.astype(float)


class ShotFeatureClassifier(ClassifierMixin, BaseEstimator):
    """Classical classifier that only sees MEASUREMENT RESULTS of quantum states.

    Input X holds states, but the model never reads the amplitudes directly. For
    each state it "measures" ``n_copies`` copies: half in the Z basis, half in the
    X basis, and learns from those outcomes. ``n_copies=None`` gives the
    infinite-copy limit (exact probabilities), as a reference.

    features="physics":   mean spin per site and nearest-neighbour correlations,
                          in both bases (hand-made features that need physics insight).
    features="histogram": the raw frequency of every measured bitstring in both
                          bases (no physics insight).

    Training copies are treated as cheap for every model (the QCNN trains on exact
    expectations), so each training state is measured ``n_resamples`` times.
    """

    def __init__(self, n_qubits: int = 8, n_copies: int | None = 64, features: str = "physics",
                 base: str = "logreg", n_resamples: int = 4, seed: int = 0):
        self.n_qubits = n_qubits
        self.n_copies = n_copies
        self.features = features
        self.base = base
        self.n_resamples = n_resamples
        self.seed = seed

    def _measure(self, states, rng) -> np.ndarray:
        """Outcome frequencies in the Z and X bases, shape (N, 2 * 2**n)."""
        pz = states ** 2
        px = (states @ _hadamard_n(self.n_qubits)) ** 2
        z_shots = None if self.n_copies is None else self.n_copies // 2
        x_shots = None if self.n_copies is None else self.n_copies - self.n_copies // 2
        freqs = []
        for probs, shots in ((pz, z_shots), (px, x_shots)):
            probs = probs / probs.sum(axis=1, keepdims=True)
            if shots is None:
                freqs.append(probs)
            elif shots == 0:
                freqs.append(np.zeros_like(probs))
            else:
                freqs.append(rng.multinomial(shots, probs) / shots)
        return np.hstack(freqs)

    def _featurize(self, freqs) -> np.ndarray:
        if self.features == "histogram":
            return freqs
        if self.features != "physics":
            raise ValueError(f"unknown features {self.features!r}")
        spins = _spin_table(self.n_qubits)
        table = np.hstack([spins, spins[:, :-1] * spins[:, 1:]])  # means, then neighbour products
        dim = 2 ** self.n_qubits
        return np.hstack([freqs[:, :dim] @ table, freqs[:, dim:] @ table])

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.seed)
        reps = 1 if self.n_copies is None else self.n_resamples
        F = np.vstack([self._featurize(self._measure(X, rng)) for _ in range(reps)])
        Y = np.tile(np.asarray(y), reps)
        if self.base == "logreg":
            clf = LogisticRegression(max_iter=2000, random_state=self.seed)
        elif self.base == "mlp":
            clf = MLPClassifier(hidden_layer_sizes=(16,), max_iter=1000, random_state=self.seed)
        else:
            raise ValueError(f"unknown base {self.base!r}")
        self.clf_ = make_pipeline(StandardScaler(), clf)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.clf_.fit(F, Y)
        self.classes_ = self.clf_.classes_
        return self

    def decision_function(self, X):
        rng = np.random.default_rng(self.seed + 104729)
        F = self._featurize(self._measure(np.asarray(X, dtype=float), rng))
        pos = list(self.classes_).index(1)
        return self.clf_.predict_proba(F)[:, pos] - 0.5

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)
