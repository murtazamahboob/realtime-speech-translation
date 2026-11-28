"""Tests for voice activity detection and phrase cutting."""
import numpy as np

from speechtranslate.audio import CHUNK_SAMPLES, ToneCodec, chunk_audio
from speechtranslate.vad import detect_phrases, is_speech

SILENCE = np.zeros(CHUNK_SAMPLES, dtype=np.float32)


def _speech_chunks(n: int) -> list:
    codec = ToneCodec()
    audio = codec.encode_text("x" * (n * 4))  # 4 chars per 320 ms chunk
    return list(chunk_audio(audio))


def test_is_speech_tone_vs_silence():
    assert is_speech(_speech_chunks(1)[0])
    assert not is_speech(SILENCE)


def test_two_utterances_separated_by_silence():
    chunks = _speech_chunks(3) + [SILENCE] * 3 + _speech_chunks(3)
    phrases = detect_phrases(chunks)
    assert len(phrases) == 2
    assert phrases[0].start_chunk == 0
    assert phrases[1].start_chunk == 6


def test_short_silence_does_not_split():
    # One silent chunk (320 ms) is below the 400 ms min-silence rule.
    chunks = _speech_chunks(3) + [SILENCE] + _speech_chunks(3)
    assert len(detect_phrases(chunks)) == 1


def test_all_silence_gives_no_phrases():
    assert detect_phrases([SILENCE] * 5) == []


def test_phrase_times_are_seconds():
    phrases = detect_phrases(_speech_chunks(3))
    assert len(phrases) == 1
    assert phrases[0].start_s == 0.0
    assert abs(phrases[0].end_s - 0.96) < 1e-9
    assert abs(phrases[0].duration_s - 0.96) < 1e-9
