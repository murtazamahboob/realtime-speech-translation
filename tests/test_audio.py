"""Tests for audio primitives and the tone codec."""
import numpy as np

from speechtranslate.audio import (
    CHUNK_SAMPLES,
    SAMPLE_RATE,
    ToneCodec,
    chunk_audio,
    normalize_text,
    read_wav,
    rms,
    write_wav,
)


def test_codec_round_trip_english():
    codec = ToneCodec()
    text = "Good morning everyone."
    assert codec.decode_audio(codec.encode_text(text)) == normalize_text(text)


def test_codec_round_trip_spanish_accents():
    codec = ToneCodec()
    text = "Buenos días a todos."
    assert codec.decode_audio(codec.encode_text(text)) == normalize_text(text)


def test_codec_empty_text():
    codec = ToneCodec()
    assert len(codec.encode_text("")) == 0
    assert codec.decode_audio(np.zeros(0, dtype=np.float32)) == ""


def test_normalize_drops_unknown_characters():
    assert normalize_text("Hello! @World#") == "hello! world"


def test_chunk_audio_sizes():
    samples = np.zeros(SAMPLE_RATE, dtype=np.float32)
    chunks = list(chunk_audio(samples))
    assert all(len(c) == CHUNK_SAMPLES for c in chunks)
    assert len(chunks) == -(-SAMPLE_RATE // CHUNK_SAMPLES)  # ceil: last chunk padded


def test_rms_silence_vs_tone():
    assert rms(np.zeros(1000, dtype=np.float32)) == 0.0
    codec = ToneCodec()
    assert rms(codec.encode_text("a")) > 0.2


def test_wav_write_read_round_trip(tmp_path):
    codec = ToneCodec()
    audio = codec.encode_text("hola")
    path = str(tmp_path / "out.wav")
    write_wav(path, audio)
    back = read_wav(path)
    assert len(back) == len(audio)
    assert codec.decode_audio(back) == "hola"


def test_voice_profile_transposes_pitch():
    ana = ToneCodec(base_freq=520.0)
    plain = ToneCodec()
    text = "gracias"
    assert ana.decode_audio(ana.encode_text(text)) == text
    assert plain.decode_audio(plain.encode_text(text)) == text
    # The two encodings really differ (different pitch family).
    assert not np.allclose(ana.encode_text(text), plain.encode_text(text))
