"""Tests for the cognitive reframing card."""

from importlib.resources import files


def test_reframe_card_references_paper_and_license() -> None:
    text = (
        files("clear_head.cbt.reframe").joinpath("card.md").read_text(encoding="utf-8")
    )

    assert "Sharma" in text
    assert "CC BY-NC-ND 4.0" in text
    assert "NoDerivatives" in text
    assert "clear_head.cbt.thought_record" in text
    assert "dot/card.md" in text
