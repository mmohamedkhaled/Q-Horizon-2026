import pytest

import prepare_submission as package


def test_frozen_fashion_cases_and_original_pilot_are_intact():
    result = package.audit_fashion()
    assert result["completed_models"] == 210
    assert result["original_pilot_preserved"] is True


def test_draft_cannot_be_mistaken_for_a_final_package():
    with pytest.raises(ValueError, match="draft"):
        package.archive_final({"build_mode": "draft", "checks_passed": True}, {})


def test_package_requires_current_passing_tests():
    meta = {"team_name": "Unit test team", "repository_url": package.build.REPOSITORY_URL,
            "ai_review": "We checked the numerical results.",
            "members": [{"name": "Test Person", "role": "Evaluation", "contribution": "Reviewed the results."}]}
    with pytest.raises(ValueError, match="test suite"):
        package.archive_final({"build_mode": "final", "checks_passed": True, "tests": "not run"}, meta)


def test_failed_packaging_never_leaves_a_ready_status(tmp_path, monkeypatch):
    import json
    import sys
    monkeypatch.setattr(package, "ROOT", tmp_path)
    monkeypatch.setattr(package, "OUTPUT", tmp_path / "submission")
    meta = {"team_name": "Unit test team", "repository_url": package.build.REPOSITORY_URL,
            "ai_review": "We checked the numerical results.",
            "members": [{"name": "Test Person", "role": "Evaluation", "contribution": "Reviewed the results."}]}
    monkeypatch.setattr(package.build, "load_metadata", lambda *args: meta)
    monkeypatch.setattr(package.build, "check_numbers", lambda: [])
    monkeypatch.setattr(package.build, "check_assets", lambda: [])
    monkeypatch.setattr(package.build, "number_claims", lambda: {})
    monkeypatch.setattr(package, "audit_fashion", lambda: {"completed_models": 210})
    monkeypatch.setattr(package, "run_tests", lambda: None)
    monkeypatch.setattr(package.subprocess, "run", lambda *args, **kwargs: None)
    for name in ("report/submission.pdf", "slides/presentation.pdf"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"/Type /Page")
    def fail(*args):
        raise OSError("simulated ZIP write failure")
    monkeypatch.setattr(package, "archive_final", fail)
    monkeypatch.setattr(sys, "argv", ["prepare_submission.py", "--final"])
    assert package.main() == 1
    record = json.loads((tmp_path / "submission/validation.json").read_text())
    assert record["checks_passed"] is False
    assert record["ready_for_external_submission"] is False
    assert "archive" not in record


def test_final_archive_contains_required_files_but_not_student_ids(tmp_path, monkeypatch):
    import json
    import zipfile
    monkeypatch.setattr(package, "ROOT", tmp_path)
    monkeypatch.setattr(package, "OUTPUT", tmp_path / "submission")
    for name in ("report/submission.pdf", "slides/presentation.pdf", "slides/speaker_notes.md",
                 "submission/README.md"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"unit-test validated file")
    meta = {"team_name": "Unit test team", "repository_url": package.build.REPOSITORY_URL,
            "ai_review": "We checked the results.",
            "members": [{"name": "Test Person", "student_id": "PRIVATE-ID-123",
                         "role": "Evaluation", "contribution": "Checked the saved outputs."}]}
    status = {"build_mode": "final", "checks_passed": True, "tests": "passed",
              "ready_for_external_submission": False}
    target = package.archive_final(status, meta)
    with zipfile.ZipFile(target) as archive:
        assert {"submission.pdf", "presentation.pdf", "README.md", "TEAM.md", "validation.json"} <= set(archive.namelist())
        assert b"PRIVATE-ID-123" not in b"".join(archive.read(name) for name in archive.namelist())
        assert json.loads(archive.read("validation.json"))["ready_for_external_submission"] is True
