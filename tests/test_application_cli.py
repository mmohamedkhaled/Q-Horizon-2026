import numpy as np
import pandas as pd
import pytest

from application_cli import rank_measurements, serialize_bundle, deserialize_bundle
from decisions import DecisionPolicy


class ScoreOnly:
    def decision_function(self, X):
        return np.nan_to_num(X[:, 0])


def fixture_bundle():
    return {"pipeline": ScoreOnly(), "feature_names": ["feature_000", "feature_001"],
            "policies": [DecisionPolicy("capacity", "capacity", .5)], "thresholds": {"capacity": np.nan}}


def test_csv_inference_respects_capacity_and_keeps_case_ids():
    frame = pd.DataFrame({"case_id": ["a", "b", "c", "d"],
                          "feature_000": [1., 4., np.nan, 2.], "feature_001": 0.})
    result = rank_measurements(fixture_bundle(), frame, "capacity")
    assert result.case_id.tolist() == ["a", "b", "c", "d"]
    assert result[result.selected_for_review].case_id.tolist() == ["b", "d"]


def test_csv_schema_rejects_reordered_features_and_outcome_labels():
    bundle = fixture_bundle()
    with pytest.raises(ValueError, match="schema"):
        rank_measurements(bundle, pd.DataFrame({"feature_001": [0], "feature_000": [1]}), "capacity")
    with pytest.raises(ValueError, match="schema"):
        rank_measurements(bundle, pd.DataFrame({"feature_000": [1], "feature_001": [0], "label": [1]}), "capacity")


def test_quantum_bundle_roundtrip_rebuilds_simulator_without_changing_scores():
    from sklearn.pipeline import Pipeline
    from models_quantum import VQCClassifier
    X = np.random.default_rng(8).uniform(0, np.pi, (16, 2))
    y = np.tile([-1, 1], 8)
    pipe = Pipeline([("model", VQCClassifier(n_qubits=2, epochs=1, seed=3))]).fit(X, y)
    expected = pipe.decision_function(X)
    payload = serialize_bundle({"pipeline": pipe})
    assert np.allclose(pipe.decision_function(X), expected)
    loaded = deserialize_bundle(payload)
    assert np.allclose(loaded["pipeline"].decision_function(X), expected)


def test_new_angle_bundles_use_the_corrected_backend():
    from application_cli import deployment_model_spec
    from stable_angle_kernel import AnalyticAngleQuantumKernelSVC, ClassicalAngleKernelSVC
    q, _, full = deployment_model_spec("qkernel_angle")
    c, _, _ = deployment_model_spec("fourier_kernel_l1")
    assert isinstance(q(0), AnalyticAngleQuantumKernelSVC)
    assert isinstance(c(0), ClassicalAngleKernelSVC)
    assert not full
