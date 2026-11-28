"""Tests for WER and chrF metrics."""
from speechtranslate.metrics import chrf, wer


def test_wer_identical_is_zero():
    assert wer("the report is ready", "the report is ready") == 0.0


def test_wer_one_substitution():
    assert wer("the report is ready", "the report is late") == 0.25


def test_wer_empty_reference():
    assert wer("", "") == 0.0
    assert wer("", "hello") == 1.0


def test_chrf_identical_is_one():
    assert chrf("Gracias por su tiempo.", "Gracias por su tiempo.") == 1.0


def test_chrf_partial_match_between_zero_and_one():
    score = chrf("Gracias por su tiempo.", "Gracias por tu tiempo.")
    assert 0.0 < score < 1.0


def test_chrf_unrelated_is_low():
    assert chrf("Gracias por su tiempo.", "El precio es bajo.") < 0.5
