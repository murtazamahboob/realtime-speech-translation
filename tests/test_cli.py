"""Tests for the latency dashboard and the CLI demo."""
from speechtranslate.cli import main
from speechtranslate.dashboard import render_markdown, render_text, summarize
from speechtranslate.pipeline import StageLatency


def _latency(words=5):
    return StageLatency(chunk_ms=320.0, vad_ms=30.0,
                        asr_ms=400.0 + 25.0 * words, mt_ms=80.0 + 12.0 * words,
                        tts_ms=250.0 + 30.0 * words, buffer_ms=150.0)


def test_summarize_empty():
    assert summarize([]) == {"utterances": 0}


def test_summarize_p95_and_budget():
    summary = summarize([_latency(3), _latency(8), _latency(5)])
    assert summary["utterances"] == 3
    assert summary["within_budget"]
    assert summary["end_to_end_p95_ms"] <= 2400.0


def test_render_text_empty():
    assert "No utterances" in render_text(summarize([]))


def test_render_markdown_has_table():
    md = render_markdown(summarize([_latency()]), 0.0, 1.0)
    assert "| Stage | Mean (ms) |" in md
    assert "PASS" in md


def test_cli_demo_writes_outputs(tmp_path, monkeypatch):
    # The demo writes into the project outputs/ dir; just check it succeeds.
    assert main(["demo"]) == 0
    out = __import__("pathlib").Path(__file__).resolve().parents[1] / "outputs"
    assert (out / "report.md").exists()
    assert (out / "captions.txt").exists()
    assert (out / "latency.json").exists()
    assert (out / "translated.wav").exists()
    assert main(["dashboard"]) == 0


def test_cli_translate_one_sentence(capsys):
    assert main(["translate", "--from-lang", "en", "--to-lang", "es",
                 "Thank you for your time."]) == 0
    assert "Gracias por su tiempo." in capsys.readouterr().out
