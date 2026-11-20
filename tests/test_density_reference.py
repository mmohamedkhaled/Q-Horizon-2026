import numpy as np
import pytest

from classical_density import density_features
from models_quantum import QuantumKernelSVC


@pytest.mark.parametrize("encoding", ["angle", "zz"])
def test_explicit_classical_density_inner_product_equals_fidelity(encoding):
    X = np.random.default_rng(2).uniform(0, 6, (13, 3))
    F = density_features(X, encoding)
    K = QuantumKernelSVC(n_qubits=3, encoding=encoding).kernel(X, X)
    assert np.allclose(F @ F.T, K, atol=1e-12)
