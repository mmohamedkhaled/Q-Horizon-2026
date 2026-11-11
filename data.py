"""Dataset loaders and the shared preprocessing pipeline.

Loaders return RAW features. Scaling and PCA are fitted inside each training
fold by ``evaluate.py`` (via ``make_preprocessor``) so no test information leaks
into training.

Labels are always in {-1, +1}.
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler


def load_d1() -> tuple[np.ndarray, np.ndarray]:
    """D1: Breast Cancer Wisconsin (Diagnostic), 569 samples x 30 features.

    Label +1 = malignant, -1 = benign.
    """
    X, y = load_breast_cancer(return_X_y=True)
    # scikit-learn encodes 0 = malignant, 1 = benign.
    y = np.where(y == 0, 1, -1)
    return X.astype(float), y.astype(int)


def load_d2(
    n_features: int = 2,
    train_size: int = 100,
    test_size: int = 50,
    gap: float = 0.3,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """D2: quantum-structured ``ad_hoc_data`` from qiskit-machine-learning.

    The labels are produced by a quantum circuit (Havlicek et al., 2019), so this
    dataset is built to favour quantum kernels. We use it as a control.

    ``train_size`` and ``test_size`` are samples PER CLASS, as in the qiskit
    function. Train and test parts are merged and returned as one pool, because
    ``evaluate.py`` makes its own cross-validation splits.
    """
    from qiskit_machine_learning.datasets import ad_hoc_data
    from qiskit_machine_learning.utils import algorithm_globals

    algorithm_globals.random_seed = seed
    X_tr, y_tr, X_te, y_te = ad_hoc_data(
        training_size=train_size,
        test_size=test_size,
        n=n_features,
        gap=gap,
        plot_data=False,
        one_hot=False,
    )
    X = np.vstack([X_tr, X_te]).astype(float)
    y = np.concatenate([y_tr, y_te])
    y = np.where(y == 1, 1, -1)
    return X, y.astype(int)


def make_preprocessor(n_components: int | None, angle_max: float | None = np.pi) -> Pipeline:
    """Standardize -> PCA -> rescale to [0, angle_max] so features become rotation angles.

    D1 uses ``angle_max = pi`` with PCA.

    ``angle_max=None`` returns the features UNCHANGED (used for D2). D2's features
    already are angles in [0, 2*pi), and its labels depend on them through fast
    oscillating functions, so even a few-percent rescaling (which a per-fold
    min-max scaler introduces) destroys the pattern we want to test.
    """
    if angle_max is None:
        if n_components is not None:
            raise ValueError("PCA without rescaling to angles is not supported")
        return Pipeline([("identity", FunctionTransformer())])
    steps = [("scale", StandardScaler())]
    if n_components is not None:
        steps.append(("pca", PCA(n_components=n_components, random_state=0)))
    steps.append(("angle", MinMaxScaler(feature_range=(0.0, angle_max), clip=True)))
    return Pipeline(steps)


# --------------------------------------------------------------------------- #
# D3: quantum-native data (ground states of a transverse-field Ising chain)    #
# --------------------------------------------------------------------------- #
def _kron_all(ops) -> np.ndarray:
    out = np.array([[1.0]])
    for op in ops:
        out = np.kron(out, op)
    return out


def ising_terms(n_spins: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (sum_i Z_i Z_{i+1}, sum_i X_i) as dense matrices, open boundaries."""
    I, X, Z = np.eye(2), np.array([[0.0, 1.0], [1.0, 0.0]]), np.diag([1.0, -1.0])
    dim = 2 ** n_spins
    zz, xs = np.zeros((dim, dim)), np.zeros((dim, dim))
    for i in range(n_spins - 1):
        zz += _kron_all([Z if k in (i, i + 1) else I for k in range(n_spins)])
    for i in range(n_spins):
        xs += _kron_all([X if k == i else I for k in range(n_spins)])
    return zz, xs


def ising_ground_states(h_values, n_spins: int = 8, J: float = 1.0) -> np.ndarray:
    """Ground state of H = -J sum Z_i Z_{i+1} - h sum X_i for each h (rows).

    H is real and symmetric, so the states are real vectors of length 2**n_spins.
    For h > 0 the ground state of a finite chain is unique.
    """
    zz, xs = ising_terms(n_spins)
    states = []
    for h in h_values:
        _, vecs = np.linalg.eigh(-J * zz - h * xs)
        v = vecs[:, 0]
        states.append(v * np.sign(v[np.argmax(np.abs(v))]))  # fix the arbitrary sign
    return np.array(states)


def load_d3(
    n_spins: int = 8,
    n_samples: int = 240,
    h_range: tuple[float, float] = (0.2, 2.0),
    exclude_band: float = 0.1,
    band_only: bool = False,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """D3: Ising ground states labelled by phase. Returns (states, y, h).

    Label +1 = ordered phase (h < 1), -1 = disordered phase (h > 1). Classes are
    balanced: half the samples are drawn uniformly from each side of h = 1.
    Samples within ``exclude_band`` of h = 1 are left out of the main set.
    ``band_only=True`` instead returns samples from inside that band only (the
    hard cases, kept for analysis).

    Note: the phase transition is only sharp for an infinite chain. With 8 spins
    it is a smooth crossover, so "phase" near h = 1 is a convention, not a fact.
    """
    if n_spins > 10:
        raise ValueError("n_spins exceeds the 10-qubit cap")
    rng = np.random.default_rng(seed)
    half = n_samples // 2
    lo, hi = h_range
    if band_only:
        h = np.concatenate([rng.uniform(1.0 - exclude_band, 1.0, half),
                            rng.uniform(1.0, 1.0 + exclude_band, n_samples - half)])
    else:
        h = np.concatenate([rng.uniform(lo, 1.0 - exclude_band, half),
                            rng.uniform(1.0 + exclude_band, hi, n_samples - half)])
    h = rng.permutation(h)
    y = np.where(h < 1.0, 1, -1)
    return ising_ground_states(h, n_spins), y.astype(int), h
