"""QBoost (bonus): pick a team of weak classifiers by minimising a QUBO.

This uses quantum computing as an OPTIMIZER, not as the model. Each of the 10
qubits answers one yes/no question: is stump i on the team? Prediction is an
ordinary majority vote with no quantum step (Neven et al., 2008).

Energy of a team w in {0,1}^N, for N stumps with outputs h_i(x) in {-1,+1}:

    E(w) = mean_s [ (1/N) sum_i w_i h_i(x_s) - y_s ]^2  +  lam * sum_i w_i

Expanding (and using w_i^2 = w_i, h_i^2 = 1) gives the QUBO matrix Q:

    Q_ii = 1/N^2 - (2/N) * mean_s[h_i y]  + lam    accuracy (lowers energy) + size fee
    Q_ij = (2/N^2) * mean_s[h_i h_j]   (i < j)     redundancy (raises energy)

plus a constant mean_s[y^2] = 1 that does not affect which team is best.

Tie-break, fixed in advance: when the vote is tied (possible for even-sized
teams) we predict +1 (malignant), because a false alarm is the safer mistake
in a screening setting.
"""

from __future__ import annotations

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeClassifier

from models_quantum import MAX_QUBITS


# ------------------------------- weak learners ------------------------------ #
def train_stumps(X, y, n_stumps: int, seed: int):
    """Decision stumps made diverse on purpose: each one sees a bootstrap sample
    and a single randomly chosen feature."""
    rng = np.random.default_rng(seed)
    stumps = []
    for _ in range(n_stumps):
        rows = rng.integers(0, len(X), len(X))
        feature = int(rng.integers(0, X.shape[1]))
        tree = DecisionTreeClassifier(max_depth=1).fit(X[rows][:, [feature]], y[rows])
        stumps.append((feature, tree))
    return stumps


def stump_outputs(stumps, X) -> np.ndarray:
    """(n_samples, n_stumps) matrix of votes in {-1, +1}."""
    return np.column_stack([tree.predict(X[:, [f]]) for f, tree in stumps]).astype(float)


# ----------------------------------- QUBO ----------------------------------- #
def build_qubo(H: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Upper-triangular Q with E(w) = w^T Q w (+ a constant)."""
    n = H.shape[1]
    Q = np.triu((2.0 / n ** 2) * (H.T @ H) / len(y), k=1)
    Q[np.diag_indices(n)] = 1.0 / n ** 2 - (2.0 / n) * (H.T @ y) / len(y) + lam
    return Q


def all_teams(n: int) -> np.ndarray:
    """Every w in {0,1}^n; row k is the binary form of k, qubit 0 first."""
    idx = np.arange(2 ** n)
    return np.array([(idx >> (n - 1 - q)) & 1 for q in range(n)]).T.astype(float)


def energies(Q: np.ndarray) -> np.ndarray:
    W = all_teams(len(Q))
    return np.einsum("ki,ij,kj->k", W, Q, W)


# ---------------------------------- solvers --------------------------------- #
def solve_brute(Q: np.ndarray) -> np.ndarray:
    """Check all 2^n teams. Exact. For n = 10 that is 1,024 energies."""
    E = energies(Q)
    return all_teams(len(Q))[int(np.argmin(E))]


def solve_sa(Q: np.ndarray, rng, n_sweeps: int = 20, t_start: float = 0.05,
             t_end: float = 0.001) -> np.ndarray:
    """One run of simulated annealing with single-bit flips."""
    n = len(Q)
    sym = Q + Q.T - np.diag(np.diag(Q))
    w = rng.integers(0, 2, n).astype(float)
    for temp in np.geomspace(t_start, t_end, n_sweeps):
        for i in rng.permutation(n):
            others = sym[i] @ w - sym[i, i] * w[i]
            delta = (1.0 - 2.0 * w[i]) * (Q[i, i] + others)
            if delta < 0 or rng.random() < np.exp(-delta / temp):
                w[i] = 1.0 - w[i]
    return w


def qubo_to_ising(Q: np.ndarray):
    """w_i = (1 - z_i)/2 turns the QUBO into sum_i h_i z_i + sum_{i<j} J_ij z_i z_j."""
    J = np.triu(Q, k=1) / 4.0
    sym = J + J.T
    h = -np.diag(Q) / 2.0 - sym.sum(axis=1)
    scale = max(np.abs(h).max(), np.abs(J).max())
    return h / scale, J / scale


def solve_qaoa(Q: np.ndarray, p: int = 1, steps: int = 150, lr: float = 0.05, seed: int = 0):
    """QAOA with p layers on len(Q) qubits. Returns the probability of every team.

    Circuit: Hadamards, then p x [cost layer exp(-i*gamma*H_C), mixer RX(2*beta)].
    gamma and beta are trained to minimise the expected energy.
    """
    n = len(Q)
    if n > MAX_QUBITS:
        raise ValueError(f"{n} qubits exceeds the {MAX_QUBITS}-qubit cap")
    h, J = qubo_to_ising(Q)
    Z = 1.0 - 2.0 * all_teams(n)
    e_ising = Z @ h + np.einsum("ki,ij,kj->k", Z, J, Z)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if J[i, j] != 0.0]
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def circuit(gammas, betas):
        for w in range(n):
            qml.Hadamard(wires=w)
        for layer in range(p):
            for i in range(n):
                qml.RZ(2.0 * gammas[layer] * h[i], wires=i)
            for i, j in pairs:
                qml.IsingZZ(2.0 * gammas[layer] * J[i, j], wires=[i, j])
            for w in range(n):
                qml.RX(2.0 * betas[layer], wires=w)
        return qml.probs(wires=range(n))

    rng = np.random.default_rng(seed)
    gammas = pnp.array(rng.uniform(0.0, 0.5, p), requires_grad=True)
    betas = pnp.array(rng.uniform(0.0, 0.5, p), requires_grad=True)
    opt = qml.AdamOptimizer(stepsize=lr)
    e_const = pnp.array(e_ising, requires_grad=False)
    for _ in range(steps):
        gammas, betas = opt.step(lambda g, b: pnp.sum(circuit(g, b) * e_const), gammas, betas)
    return np.asarray(circuit(gammas, betas), dtype=float)


# --------------------------------- estimator -------------------------------- #
class StumpEnsemble(ClassifierMixin, BaseEstimator):
    """A voting team drawn from one fixed pool of stumps.

    The pool depends only on the training data and ``seed``, so every method is
    compared on exactly the same 10 stumps.

    method="qboost":   team chosen by minimising the QUBO (``solver``: brute | sa | qaoa)
    method="adaboost": AdaBoost restricted to the pool (``n_rounds`` weighted picks)
    method="all":      all stumps vote
    method="best":     the single most accurate stump on the training data
    """

    def __init__(self, method: str = "qboost", n_stumps: int = 10, lam: float = 0.05,
                 solver: str = "brute", qaoa_p: int = 1, n_rounds: int = 10, seed: int = 0):
        self.method = method
        self.n_stumps = n_stumps
        self.lam = lam
        self.solver = solver
        self.qaoa_p = qaoa_p
        self.n_rounds = n_rounds
        self.seed = seed

    def _select(self, H, y) -> np.ndarray:
        """Return one voting weight per stump."""
        n = H.shape[1]
        train_acc = (H == y[:, None]).mean(axis=0)
        if self.method == "all":
            return np.ones(n)
        if self.method == "best":
            return np.eye(n)[int(np.argmax(train_acc))]
        if self.method == "adaboost":
            d = np.full(len(y), 1.0 / len(y))
            alpha = np.zeros(n)
            for _ in range(self.n_rounds):
                err = np.clip(((H != y[:, None]) * d[:, None]).sum(axis=0), 1e-10, 1 - 1e-10)
                i = int(np.argmin(err))
                if err[i] >= 0.5:
                    break
                a = 0.5 * np.log((1 - err[i]) / err[i])
                alpha[i] += a
                d *= np.exp(-a * y * H[:, i])
                d /= d.sum()
            return alpha if alpha.sum() > 0 else np.eye(n)[int(np.argmax(train_acc))]
        if self.method != "qboost":
            raise ValueError(f"unknown method {self.method!r}")
        self.Q_ = build_qubo(H, y, self.lam)
        if self.solver == "brute":
            w = solve_brute(self.Q_)
        elif self.solver == "sa":
            w = solve_sa(self.Q_, np.random.default_rng(self.seed))
        elif self.solver == "qaoa":
            probs = solve_qaoa(self.Q_, p=self.qaoa_p, seed=self.seed)
            w = all_teams(n)[int(np.argmax(probs))]
        else:
            raise ValueError(f"unknown solver {self.solver!r}")
        # An empty team cannot vote; fall back to the best single stump.
        return w if w.sum() > 0 else np.eye(n)[int(np.argmax(train_acc))]

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        self.classes_ = np.array([-1, 1])
        self.stumps_ = train_stumps(X, y, self.n_stumps, self.seed)
        self.weights_ = self._select(stump_outputs(self.stumps_, X), y)
        self.n_params_ = int(np.count_nonzero(self.weights_))  # team size
        return self

    def decision_function(self, X):
        H = stump_outputs(self.stumps_, np.asarray(X, dtype=float))
        return H @ self.weights_ / self.weights_.sum()

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)  # ties -> +1
