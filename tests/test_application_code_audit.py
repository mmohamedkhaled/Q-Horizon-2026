import json

import numpy as np
import pytest

import experiments.audit_application_code as audit
import make_application_report as report
from application_data import ROOT
from experiments.applications import code_hash
from models_quantum import QuantumKernelSVC, VQCClassifier


def test_fingerprinted_list_matches_application_code_hash():
    assert audit.fingerprint({n: (ROOT / n).read_bytes() for n in audit.FINGERPRINTED}) == code_hash()


@pytest.fixture
def proof_file(tmp_path, monkeypatch):
    path = tmp_path / "code_equivalence.json"
    monkeypatch.setattr(audit, "OUTPUT", path)

    def write(**overrides):
        proof = {"identical_outputs": True, "recorded_code_sha256": "recorded",
                 "current_code_sha256": code_hash(), "audit_sha256": audit.audit_hash(),
                 "n_checks": 40, "checks": [{"identical": True}] * 40, **overrides}
        path.write_text(json.dumps(proof))
    return write


def test_report_accepts_current_code_without_an_audit(proof_file):
    assert report.code_matches(code_hash())


def test_report_accepts_audited_equivalent_code(proof_file):
    proof_file()
    assert report.code_matches("recorded")


def test_report_rejects_unaudited_or_stale_equivalence(proof_file):
    assert not report.code_matches("recorded")  # no audit record
    for stale in ({"recorded_code_sha256": "other"}, {"current_code_sha256": "older code"},
                  {"audit_sha256": "older audit"}, {"identical_outputs": False},
                  {"n_checks": 0, "checks": []}, {"n_checks": 40, "checks": [{"identical": True}] * 39},
                  {"checks": [{"identical": True}] * 39 + [{"identical": False}]}):
        proof_file(**stale)
        assert not report.code_matches("recorded"), stale


def test_audit_comparison_detects_a_behaviour_change():
    rng = np.random.default_rng(0)
    X, Xt = rng.uniform(0, np.pi, (30, 4)), rng.uniform(0, np.pi, (10, 4))
    y = np.where(X[:, 0] > np.pi / 2, 1, -1)
    vqc = dict(n_qubits=4, epochs=2, seed=0)
    assert audit.compare(VQCClassifier(**vqc), VQCClassifier(**vqc), X, y, Xt)
    assert not audit.compare(VQCClassifier(**vqc), VQCClassifier(**vqc, scale=0.9), X, y, Xt)
    assert not audit.compare(QuantumKernelSVC(n_qubits=4), QuantumKernelSVC(n_qubits=4, scale=0.9), X, y, Xt)
