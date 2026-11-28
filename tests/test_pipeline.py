"""Tests for the end-to-end streaming pipeline."""
import json
from pathlib import Path

from speechtranslate import Speaker, ToneCodec, TranslationPipeline, Translator, load_voice
from speechtranslate.dashboard import render_text, summarize

ROOT = Path(__file__).resolve().parents[1]
GLOSSARY = json.loads((ROOT / "examples" / "glossary.json").read_text())


def _pipeline(source="en", target="es"):
    voice = load_voice(ROOT / "voices" / "ana.json")
    return TranslationPipeline(Translator(source, target, GLOSSARY), Speaker(voice))


def test_full_utterance_end_to_end():
    pipe = _pipeline()
    audio = ToneCodec().encode_text("Good morning everyone.")
    results = pipe.process_audio(audio, source_text="Good morning everyone.",
                                 reference="Buenos días a todos.")
    assert len(results) == 1
    r = results[0]
    assert r.translation == "Buenos días a todos."
    assert r.asr_wer == 0.0
    assert r.chrf == 1.0
    assert r.latency.end_to_end_ms < 2400.0
    assert pipe.captions[0].source == "good morning everyone."
    assert pipe.captions[0].target == "Buenos días a todos."


def test_spanish_to_english_direction():
    pipe = _pipeline("es", "en")
    audio = ToneCodec().encode_text("Buenos días, ¿cómo están?")
    results = pipe.process_audio(audio, source_text="Buenos días, ¿cómo están?",
                                 reference="Good morning, how are you?")
    assert len(results) == 1
    assert results[0].translation == "Good morning, how are you?"


def test_numbers_land_in_side_panel():
    pipe = _pipeline()
    pipe.process_text("The price is 40 dollars per month.",
                      reference="El precio es 40 dólares al mes.")
    assert any("40" in item for item in pipe.numbers_panel)


def test_echo_control_drops_chunks_while_playing():
    pipe = _pipeline()
    pipe.playback_active = True  # TTS audio is playing back
    audio = ToneCodec().encode_text("Good morning everyone.")
    results = pipe.process_audio(audio, source_text="Good morning everyone.")
    assert results == []
    assert pipe.dropped_while_playing > 0
    pipe.playback_active = False
    results = pipe.process_audio(audio, source_text="Good morning everyone.")
    assert len(results) == 1


def test_latency_p95_within_budget_across_demo():
    pipe = _pipeline()
    for sentence in [
        "Good morning everyone.",
        "Today we will review the Meridian launch plan.",
        "The price is 40 dollars per month.",
        "Please send the report before Friday.",
        "Thank you for your time.",
        "We will meet again next week.",
    ]:
        pipe.process_text(sentence)
    summary = summarize(pipe.latencies)
    assert summary["utterances"] == 6
    assert summary["within_budget"]
    assert summary["end_to_end_p95_ms"] <= 2400.0


def test_two_column_captions_record_both_languages():
    pipe = _pipeline()
    pipe.process_text("Thank you for your time.")
    row = pipe.captions[0]
    assert row.source == "Thank you for your time."
    assert row.target == "Gracias por su tiempo."
    assert row.confidence == "high"


def test_dashboard_render_mentions_budget():
    pipe = _pipeline()
    pipe.process_text("Thank you for your time.")
    text = render_text(summarize(pipe.latencies), 0.0, 1.0)
    assert "WITHIN" in text
    assert "end-to-end p95" in text


def test_exported_audio_decodes_back_to_translations():
    from speechtranslate.audio import ToneCodec

    pipe = _pipeline()
    pipe.process_text("Good morning everyone.")
    pipe.process_text("Thank you for your time.")
    audio = pipe.speak_all_captions()  # pinned to base rate: uniform frames
    decoded = ToneCodec(base_freq=520.0).decode_audio(audio)
    assert "buenos días a todos" in decoded
    assert "gracias por su tiempo" in decoded
