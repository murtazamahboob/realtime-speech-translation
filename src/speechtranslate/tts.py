"""Text-to-speech over the tone codec, with voice-preserving profiles.

The translated text is spoken in the original speaker's own voice profile
(same pitch family, blueprint Part 3 upgrade "voice-preserving
translation"), and only for voices with a signed consent record — a voice
without consent is refused, the same safeguard Project 5 (consent-based
cloning, #23) will enforce in full. Speaking rate rises from 1.0 to 1.25
when the playback backlog exceeds two sentences, so delay does not grow
(blueprint 3.5). Echo control lives in the pipeline: the mic is muted while
TTS is playing so the system never translates itself.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import ToneCodec

BACKLOG_SPEEDUP_THRESHOLD = 2  # sentences queued before speeding up
SPEEDUP_RATE = 1.25


class ConsentError(ValueError):
    """Raised when a voice profile has no signed consent record."""


@dataclass
class VoiceProfile:
    name: str
    base_freq: float  # Hz: the speaker's pitch family
    rate: float = 1.0  # speaking rate multiplier
    consent_scope: str = ""
    consented: bool = False

    def codec(self) -> ToneCodec:
        frame_ms = max(20, int(80 / self.rate))
        return ToneCodec(base_freq=self.base_freq, frame_ms=frame_ms)


def load_voice(path: str | Path) -> VoiceProfile:
    """Load a voice profile; refuse it unless consent was signed."""
    data = json.loads(Path(path).read_text())
    consent = data.get("consent", {})
    if not consent.get("granted") or not consent.get("signed"):
        raise ConsentError(
            f"voice '{data.get('name', path)}' has no signed consent record — "
            "refusing to speak in that voice (consent required)"
        )
    return VoiceProfile(
        name=data["name"],
        base_freq=float(data["base_freq"]),
        rate=float(data.get("rate", 1.0)),
        consent_scope=consent.get("scope", ""),
        consented=True,
    )


class Speaker:
    """Speaks translated text in a consented voice, with a playback queue."""

    def __init__(self, voice: VoiceProfile):
        self.voice = voice
        self._queue: list[str] = []
        self.playing = False

    def enqueue(self, text: str) -> None:
        self._queue.append(text)

    @property
    def backlog(self) -> int:
        return len(self._queue)

    @property
    def rate(self) -> float:
        """1.0 normally, 1.25 while the backlog is over the threshold."""
        return SPEEDUP_RATE if self.backlog > BACKLOG_SPEEDUP_THRESHOLD else self.voice.rate

    def speak_next(self, rate: float | None = None) -> np.ndarray:
        """Render the next queued sentence to audio (mic muted while playing).

        ``rate`` overrides the backlog-driven rate: the live path leaves it
        unset (speeds up under backlog), while the offline WAV export pins
        it so the whole file has one uniform frame size and decodes cleanly.
        """
        if not self._queue:
            return np.zeros(0, dtype=np.float32)
        text = self._queue.pop(0)
        self.playing = True
        try:
            use_rate = self.rate if rate is None else rate
            codec = ToneCodec(base_freq=self.voice.base_freq,
                              frame_ms=max(20, int(80 / use_rate)))
            return codec.encode_text(text)
        finally:
            self.playing = False

    def speak_all(self, rate: float | None = None) -> np.ndarray:
        """Render the whole queue to one audio buffer."""
        parts = []
        while self._queue:
            parts.append(self.speak_next(rate=rate))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
