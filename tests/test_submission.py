"""The competition report and slides quote numbers that must match the saved results."""

import pytest

import build_submission as b


def test_every_quoted_number_matches_saved_results():
    assert b.check_numbers() == []


def test_missing_team_metadata_is_visible_not_invented():
    values = b.fields({})
    assert all("[TEAM:" in v for v in values.values())


def test_team_metadata_is_escaped_and_used():
    meta = {"team_name": "A & B", "repository_url": "https://example.org/r",
            "ai_review": "We checked it.",
            "members": [{"name": "X", "role": "r", "contribution": "did <things>"}]}
    values = b.fields(meta)
    assert values["TEAM_NAME"] == "A &amp; B"
    assert "did &lt;things&gt;" in values["CONTRIBUTIONS"]
    assert not any("[TEAM:" in v for v in values.values())


def test_unknown_template_field_fails():
    with pytest.raises(KeyError):
        b.fill("{{NOT_A_FIELD}}", {})


def test_sources_only_use_known_fields():
    known = set(b.fields({}))
    for doc in ("report/submission.html", "slides/slides.html"):
        text = (b.ROOT / doc).read_text(encoding="utf-8")
        b.fill(text, {k: "" for k in known})  # raises on an unknown field


def valid_metadata():
    return {"team_name": "Unit test team", "repository_url": b.REPOSITORY_URL,
            "ai_review": "We reviewed the split handling and checked the reported metrics.",
            "members": [{"name": "Test Person", "role": "Evaluation",
                         "contribution": "Checked split separation and reported outputs."}]}


def test_final_metadata_rejects_example_text_and_whitespace():
    meta = valid_metadata()
    assert b.metadata_errors(meta) == []
    meta["team_name"] = "Your registered team name"
    assert any("team_name" in error for error in b.metadata_errors(meta))
    meta["team_name"] = " "
    assert any("team_name" in error for error in b.metadata_errors(meta))


def test_final_metadata_cannot_silently_drop_an_incomplete_member():
    meta = valid_metadata()
    meta["members"].append({"name": "", "role": "", "contribution": ""})
    assert any("members[1].name" in error for error in b.metadata_errors(meta))
    assert "[TEAM:" in b.fields(meta)["CONTRIBUTIONS"]


def test_final_metadata_enforces_registered_team_size_and_unique_people():
    meta = valid_metadata()
    meta["members"] *= 5
    assert any("1 to 4" in error for error in b.metadata_errors(meta))
    meta["members"] = meta["members"][:2]
    assert any("distinct" in error for error in b.metadata_errors(meta))


def test_known_repository_does_not_need_to_be_asked_again(tmp_path):
    assert b.load_metadata(tmp_path / "missing.json")["repository_url"] == b.REPOSITORY_URL


def test_fresh_clone_uses_the_public_attribution_snapshot(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(b, "ROOT", tmp_path)
    (tmp_path / "submission").mkdir()
    meta = valid_metadata()
    (tmp_path / "submission/team_public.json").write_text(json.dumps(meta))
    assert b.load_metadata()["team_name"] == "Unit test team"
    meta["team_name"] = "Local override"
    (tmp_path / "submission_metadata.json").write_text(json.dumps(meta))
    assert b.load_metadata()["team_name"] == "Local override"


def test_missing_source_and_image_are_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "ROOT", tmp_path)
    assert any("Missing required source" in error for error in b.check_numbers())
    (tmp_path / "report").mkdir()
    (tmp_path / "report/submission.html").write_text('<img src="figures/missing.png">')
    assert b.check_assets() == ["Missing or nonlocal image asset: figures/missing.png"]


def test_failed_page_check_preserves_both_existing_pdfs(tmp_path, monkeypatch):
    import sys
    monkeypatch.setattr(b, "ROOT", tmp_path)
    monkeypatch.setattr(b, "check_numbers", lambda: [])
    monkeypatch.setattr(b, "check_assets", lambda: [])
    monkeypatch.setattr(b, "load_metadata", lambda *args: valid_metadata())
    monkeypatch.setattr(b, "find_browser", lambda: "fake")
    monkeypatch.setattr(sys, "argv", ["build_submission.py", "--final"])
    for name in ("report/submission.pdf", "slides/presentation.pdf"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"previous valid output")

    def overflow(source, target, values, browser):
        target.write_bytes(b"new invalid output")
        return 5 if source.name == "submission.html" else 8

    monkeypatch.setattr(b, "print_pdf", overflow)
    assert b.main() == 1
    assert (tmp_path / "report/submission.pdf").read_bytes() == b"previous valid output"
    assert (tmp_path / "slides/presentation.pdf").read_bytes() == b"previous valid output"


def test_final_check_cannot_bypass_team_metadata(monkeypatch):
    import sys
    monkeypatch.setattr(b, "check_numbers", lambda: [])
    monkeypatch.setattr(b, "check_assets", lambda: [])
    monkeypatch.setattr(b, "load_metadata", lambda *args: {})
    monkeypatch.setattr(sys, "argv", ["build_submission.py", "--check", "--final"])
    assert b.main() == 1
