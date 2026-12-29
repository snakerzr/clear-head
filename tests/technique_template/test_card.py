"""Tests for the technique template card."""

from importlib.resources import files


def test_template_card_includes_external_dataset_list() -> None:
    card = files("clear_head.technique_template").joinpath("card.md")
    text = card.read_text(encoding="utf-8")

    assert "### External datasets" in text
    assert "`dataset-name`" in text
    assert "License" in text
