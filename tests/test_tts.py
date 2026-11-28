"""Tests for voice-preserving TTS and the consent gate."""
import json

import pytest

from speechtranslate.audio import ToneCodec
from speechtranslate.tts import ConsentError, Speaker, VoiceProfile, load_voice

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def test_load_consented_voice():
    voice = load_voice(ROOT / "voices" / "ana.json")
    assert voice.consented
    assert voice.name == "Ana"
    assert voice.base_freq == 520.0


def test_unconsented_voice_is_refused(tmp_path):
    path = tmp_path / "nobody.json"
    path.write_text(json.dumps({"name": "Nobody", "base_freq": 440.0,
                                "consent": {"granted": False}}))
    with pytest.raises(ConsentError):
        load_voice(path)


def test_missing_consent_record_is_refused(tmp_path):
    path = tmp_path / "nobody.json"
    path.write_text(json.dumps({"name": "Nobody", "base_freq": 440.0}))
    with pytest.raises(ConsentError):
        load_voice(path)


def test_speaker_rate_normal_and_sped_up():
    voice = VoiceProfile(name="Ana", base_freq=520.0, consented=True)
    speaker = Speaker(voice)
    assert speaker.rate == 1.0
    speaker.enqueue("one.")
    speaker.enqueue("two.")
    speaker.enqueue("three.")
    assert speaker.backlog == 3
    assert speaker.rate == 1.25  # backlog over 2 sentences speeds speech up


def test_spoken_audio_decodes_back_with_matching_voice():
    voice = load_voice(ROOT / "voices" / "ana.json")
    speaker = Speaker(voice)
    speaker.enqueue("gracias por su tiempo.")
    audio = speaker.speak_next()
    assert len(audio) > 0
    assert speaker.backlog == 0
    codec = ToneCodec(base_freq=520.0)
    assert codec.decode_audio(audio) == "gracias por su tiempo."


def test_speak_all_empties_queue():
    voice = VoiceProfile(name="Ana", base_freq=520.0, consented=True)
    speaker = Speaker(voice)
    speaker.enqueue("hola.")
    speaker.enqueue("gracias.")
    combined = speaker.speak_all()
    assert len(combined) > 0
    assert speaker.backlog == 0


def test_speak_next_empty_queue_is_silent():
    voice = VoiceProfile(name="Ana", base_freq=520.0, consented=True)
    assert len(Speaker(voice).speak_next()) == 0
