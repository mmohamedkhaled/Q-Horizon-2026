import numpy as np

from experiments.quantum_verification import coherent_drift


def test_control_drift_preserves_state_norm_and_is_reproducible():
    states = np.random.default_rng(2).normal(size=(5, 16))
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    drifted = coherent_drift(states, .2, seed=7)
    assert np.allclose(np.linalg.norm(drifted, axis=1), 1)
    assert np.array_equal(drifted, coherent_drift(states, .2, seed=7))
    assert np.allclose(coherent_drift(states, 0), states)
