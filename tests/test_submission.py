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
