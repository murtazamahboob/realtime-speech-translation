"""Real-Time Speech Translation — speak in one language, hear/read it in
another within about two seconds.

Offline, deterministic, stdlib + NumPy only, no model/API key: the ASR and
TTS run over a deterministic tone codec (a stand-in for a real microphone +
Whisper/Piper pair), and translation is rule-based over a bundled EN<->ES
lexicon. The streaming machinery is real: VAD phrase cutting, the
local-agreement commit rule, glossary forcing, duration-aware dubbing,
voice-preserving consented TTS, echo control and a latency dashboard.
"""
from __future__ import annotations

from .asr import StreamingASR
from .audio import ToneCodec
from .dashboard import render_markdown, render_text, summarize
from .metrics import chrf, wer
from .pipeline import TranslationPipeline
from .translate import Translator, translate_text
from .tts import ConsentError, Speaker, VoiceProfile, load_voice
from .vad import detect_phrases

__all__ = [
    "StreamingASR",
    "ToneCodec",
    "Translator",
    "translate_text",
    "TranslationPipeline",
    "Speaker",
    "VoiceProfile",
    "load_voice",
    "ConsentError",
    "detect_phrases",
    "wer",
    "chrf",
    "summarize",
    "render_text",
    "render_markdown",
]

__version__ = "1.0.0"
