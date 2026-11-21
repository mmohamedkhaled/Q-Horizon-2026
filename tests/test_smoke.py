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
        for scale in (1.0, 0.3):
            fast = QuantumKernelSVC(n_qubits=3, encoding=enc, scale=scale).kernel(A, B)
            circ = QuantumKernelSVC(n_qubits=3, encoding=enc, scale=scale,
                                    method="compute_uncompute").kernel(A, B)
            assert np.allclose(fast, circ, atol=1e-8)
            # scale multiplies the features before encoding, nothing else
            ref = QuantumKernelSVC(n_qubits=3, encoding=enc).kernel(scale * A, scale * B)
            assert np.allclose(fast, ref, atol=1e-12)


def test_kernel_scale_one_reproduces_old_kernels():
    """Reference values recorded from QuantumKernelSVC before ``scale`` existed."""
    from models_quantum import QuantumKernelSVC

    rng = np.random.default_rng(0)
    A, B = rng.uniform(0, np.pi, (3, 2)), rng.uniform(0, np.pi, (2, 2))
    ref = {"angle": [0.561841920415, 0.24650534366, 0.075491970273, 0.008073159847,
                     0.825891888678, 0.830052859749],
           "zz": [0.116791808182, 0.424335784132, 0.419612691079, 0.058225483191,
                  0.278274904936, 0.31874771625]}
    for enc, expected in ref.items():
        for kw in ({}, {"scale": 1.0}):
            K = QuantumKernelSVC(n_qubits=2, encoding=enc, **kw).kernel(A, B)
            assert np.allclose(K.ravel(), expected, atol=1e-11)


@pytest.mark.parametrize("encoding", ["angle", "zz", "reupload"])
def test_vqc_scale_equals_scaled_inputs(encoding):
    """Training (incl. the train threshold) and scoring with scale s equals feeding
    s * X to an unscaled VQC; 2 layers so re-uploading's second encoding counts."""
    X, y = _toy()
    kw = dict(n_qubits=2, n_layers=2, epochs=2, encoding=encoding, threshold="train")
    a = VQCClassifier(**kw, scale=0.3).fit(X[:30], y[:30])
    b = VQCClassifier(**kw).fit(0.3 * X[:30], y[:30])
    assert a.threshold_ == b.threshold_
    assert np.allclose(a.decision_function(X[30:]), b.decision_function(0.3 * X[30:]), atol=1e-12)
    a.eval_mode = b.eval_mode = "shots"  # the rebuilt shots circuit is scaled too
    assert np.allclose(a.decision_function(X[30:]), b.decision_function(0.3 * X[30:]))


def test_kernel_shots_path_is_scaled():
    from models_quantum import QuantumKernelSVC

    X, y = _toy(20)
    a = QuantumKernelSVC(n_qubits=2, encoding="zz", scale=0.3, eval_mode="shots").fit(X, y)
    b = QuantumKernelSVC(n_qubits=2, encoding="zz", eval_mode="shots").fit(0.3 * X, y)
    assert np.allclose(a.decision_function(X[:5]), b.decision_function(0.3 * X[:5]))


@pytest.mark.parametrize("bad", [0.0, -1.0, np.inf, np.nan])
def test_invalid_scale_rejected(bad):
    from models_quantum import QuantumKernelSVC

    X, y = _toy(8)
    for model in (VQCClassifier(n_qubits=2, epochs=1, scale=bad), QuantumKernelSVC(n_qubits=2, scale=bad)):
        with pytest.raises(ValueError, match="scale"):
            model.fit(X, y)


def test_scale_ablation_keeps_other_draws():
    """The ablation fixes scale = 1 without changing any other sampled hyperparameter."""
    from sklearn.model_selection import ParameterSampler

    from experiments.ablation_scale import SCALE_ONE
    from experiments.search_spaces import SPACES

    for name in ("vqc_scale", "qkernel_scale"):
        for seed in (0, 1, 2):
            tuned = list(ParameterSampler(SPACES[name], 10, random_state=seed))
            fixed = list(ParameterSampler({**SPACES[name], "scale": SCALE_ONE}, 10, random_state=seed))
            assert all(f.pop("scale") == 1.0 for f in fixed)
            assert [{k: v for k, v in t.items() if k != "scale"} for t in tuned] == fixed


def test_scale_tuned_for_zz_on_d1_only():
    """gold_encodings tunes the scale for the ZZ models on D1 only; silver_d1/d2 never do."""
    import inspect

    from evaluate import DEFAULT_N_TRIALS
    from experiments import common, gold_encodings, silver_d1, silver_d2
    from experiments.common import Settings
    from experiments.gold_encodings import quantum_roster
    from experiments.search_spaces import QUICK_SPACES, SPACES

    for mod in (common, silver_d1, silver_d2):
        assert "scale" not in inspect.getsource(mod), mod.__name__
    src = inspect.getsource(gold_encodings.main)
    assert 'quantum_roster(4, s, scale_encodings=("zz",)), X1' in src
    assert "quantum_roster(2, s), X2" in src
    for spaces in (SPACES, QUICK_SPACES):
        s = Settings(False, (0,), 5, DEFAULT_N_TRIALS, 30, spaces)
        assert not any("scale" in sp for _, sp in quantum_roster(2, s).values())
        tuned = {n for n, (_, sp) in quantum_roster(4, s, scale_encodings=("zz",)).items() if "scale" in sp}
        assert tuned == {"vqc_zz", "qkernel_zz"}
        for name in ("vqc", "qkernel", "fourier_angle", "fourier_reupload"):
            assert spaces[f"{name}_scale"] == {**spaces[name], "scale": spaces[f"{name}_scale"]["scale"]}
            assert spaces[f"{name}_scale"]["scale"].support() == pytest.approx((0.02, 2.0))


def test_scaled_fourier_equals_fourier_on_scaled_inputs():
    from experiments.gold_fourier_scaled import ScaledFourier
    from models_classical import FourierFeatureClassifier

    rng = np.random.default_rng(0)
    X, y = rng.uniform(0, np.pi, (40, 2)), np.where(rng.random(40) > 0.5, 1, -1)
    a = ScaledFourier(max_freq=2, scale=0.3).fit(X, y)
    b = FourierFeatureClassifier(max_freq=2).fit(0.3 * X, y)
    np.testing.assert_allclose(a.decision_function(X), b.decision_function(0.3 * X))
    assert a.get_params()["scale"] == 0.3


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


@pytest.mark.parametrize("loss", ["mse", "logistic"])
def test_fourier_model_reproduces_angle_vqc_exactly(loss):
    """An angle-encoded VQC is a sum of 3^d sine/cosine terms, so a linear model
    on those terms must reproduce it on unseen inputs. The loss changes training,
    not the circuit's function class, so the copy targets the raw circuit output."""
    from sklearn.linear_model import Ridge

    from models_classical import fourier_features

    rng = np.random.default_rng(1)
    X = rng.uniform(0, np.pi, (160, 3))
    y = np.where(np.sin(X).sum(axis=1) > 1.9, 1, -1)
    vqc = VQCClassifier(n_qubits=3, n_layers=2, epochs=2, loss=loss).fit(X[:120], y[:120])
    raw = np.asarray(vqc.circuit_(X, vqc.weights_), dtype=float)
    F = fourier_features(X, max_freq=1)
    assert F.shape[1] == 3 ** 3
    copy = Ridge(alpha=1e-10, fit_intercept=False).fit(F[:120], raw[:120])
    assert np.allclose(copy.predict(F[120:]), raw[120:], atol=1e-6)


def _toy(n=40, seed=3):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, np.pi, (n, 2))
    return X, np.where(X[:, 0] > X[:, 1], 1, -1)


def test_vqc_defaults_reproduce_old_outputs():
    """Reference values recorded from the VQC before loss/threshold options existed."""
    X, y = _toy()
    ref = {"angle": [0.969274209737, -0.566352654641, -0.862422792927, -0.767693085644],
           "zz": [-0.301223576769, -0.165935568339, 0.247684501903, -0.539231834474]}
    for enc, expected in ref.items():
        for kw in ({}, {"scale": 1.0}):
            v = VQCClassifier(n_qubits=2, n_layers=1, epochs=2, encoding=enc, **kw).fit(X[:30], y[:30])
            assert v.n_params_ == 5 and v.threshold_ == 0.0
            assert np.allclose(v.decision_function(X[30:34]), expected, atol=1e-10)


@pytest.mark.parametrize("bad", [{"loss": "hinge"}, {"class_weight": "auto"}, {"threshold": "test"}])
def test_invalid_vqc_options_rejected(bad):
    X, y = _toy(20)
    with pytest.raises(ValueError, match=next(iter(bad))):
        VQCClassifier(n_qubits=2, n_layers=1, epochs=1, **bad).fit(X, y)


def test_balanced_class_weight_equals_resampling():
    """With 10 positives and 30 negatives, 'balanced' weights are 2 and 2/3. On a full
    batch, that weighted MSE equals the unweighted MSE with every positive repeated 3 times."""
    X, _ = _toy(40)
    y = np.where(np.arange(40) < 10, 1, -1)
    kw = dict(n_qubits=2, n_layers=1, epochs=3, batch_size=100, seed=0)
    weighted = VQCClassifier(**kw, class_weight="balanced").fit(X, y)
    Xr, yr = np.vstack([X] + [X[:10]] * 2), np.concatenate([y] + [y[:10]] * 2)
    repeated = VQCClassifier(**kw).fit(Xr, yr)
    np.testing.assert_allclose(weighted.decision_function(X), repeated.decision_function(X), atol=1e-9)


def test_logistic_loss_trains():
    X, y = _toy(80)
    v = VQCClassifier(n_qubits=2, n_layers=2, epochs=8, lr=0.1, loss="logistic",
                      class_weight="balanced").fit(X, y)
    assert v.loss_history_[-1] < v.loss_history_[0]
    assert v.n_params_ == 2 * 2 * 2 + 2  # weights + bias + output scale a
    assert v.a_ != 3.0  # the scale was trained


def test_train_threshold_uses_training_scores_only():
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    X, y = _toy(80)
    kw = dict(n_qubits=2, n_layers=1, epochs=3, seed=0)
    zero = VQCClassifier(**kw).fit(X[:60], y[:60])
    train = VQCClassifier(**kw, threshold="train").fit(X[:60], y[:60])
    # Same model, shifted score: ROC-AUC is unchanged on unseen data.
    diff = zero.decision_function(X[60:]) - train.decision_function(X[60:])
    assert np.allclose(diff, train.threshold_)
    assert roc_auc_score(y[60:], zero.decision_function(X[60:])) == roc_auc_score(
        y[60:], train.decision_function(X[60:]))
    # The cut is computed from the training scores alone, and is the best one there.
    from models_quantum import _balanced_cut

    assert train.threshold_ == _balanced_cut(zero.decision_function(X[:60]), y[:60])
    assert balanced_accuracy_score(y[:60], train.predict(X[:60])) >= balanced_accuracy_score(
        y[:60], zero.predict(X[:60]))
    # Refitting on different test data cannot happen through decision_function.
    t = train.threshold_
    train.decision_function(X[60:] + 0.5)
    assert train.threshold_ == t


def test_balanced_cut_ties_prefer_zero():
    from models_quantum import _balanced_cut

    # Cuts -4 (all +1) and -1.5 both give tpr + tnr = 1; the one nearer 0 wins.
    assert _balanced_cut(np.array([-3.0, -2.0, -1.0, 0.0]), np.array([1, -1, 1, -1])) == -1.5
    assert _balanced_cut(np.array([-1.0, 0.2, 0.4, 2.0]), np.array([-1, -1, 1, 1])) == pytest.approx(0.3)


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
