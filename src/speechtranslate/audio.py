"""Audio primitives: 16 kHz mono PCM, 320 ms streaming chunks, tone codec.

The tone codec is the offline stand-in for a microphone + speech recogniser
pair: each character is encoded as a short sine tone at a character-specific
frequency (``encode_text``) and decoded back by spectral peak-picking
(``decode_audio``). It is a toy codec, not a speech recogniser — but the
streaming, VAD, commit-rule and translation logic built on top of it is real,
and the round trip is exact, so the whole pipeline can be tested end to end
with no microphone, no network and no paid API. A real faster-whisper /
microphone adapter can replace :class:`ToneCodec` behind the same interface.

Chunk size follows the blueprint (Project 3, section 3.5): 320 ms.
"""
from __future__ import annotations

import wave

import numpy as np

SAMPLE_RATE = 16000
CHUNK_MS = 320
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_MS // 1000  # 5120 samples
CHAR_MS = 80
CHAR_SAMPLES = SAMPLE_RATE * CHAR_MS // 1000  # 1280 samples

# Characters the tone codec can carry. Anything else is normalised away.
# Note the extra accented letters so Spanish text survives the round trip.
CHARSET = " abcdefghijklmnopqrstuvwxyz0123456789.,?'!¡¿áéíóúñ-:/%"
BASE_FREQ = 400.0
FREQ_STEP = 36.0


def normalize_text(text: str) -> str:
    """Lower-case and drop characters outside the codec alphabet."""
    return "".join(ch for ch in text.lower() if ch in CHARSET)


def char_freq(ch: str) -> float:
    return BASE_FREQ + CHARSET.index(ch) * FREQ_STEP


def chunk_audio(samples: np.ndarray, chunk_samples: int = CHUNK_SAMPLES):
    """Yield fixed-size chunks, zero-padding the final partial chunk."""
    samples = np.asarray(samples, dtype=np.float32)
    for start in range(0, len(samples), chunk_samples):
        chunk = samples[start : start + chunk_samples]
        if len(chunk) < chunk_samples:
            chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))
        yield chunk


def rms(chunk: np.ndarray) -> float:
    chunk = np.asarray(chunk, dtype=np.float32)
    return float(np.sqrt(np.mean(chunk**2))) if len(chunk) else 0.0


class ToneCodec:
    """Encode text as tones and decode tones back to text."""

    def __init__(self, base_freq: float = BASE_FREQ, frame_ms: int = CHAR_MS):
        self.base_freq = base_freq
        self.frame_ms = frame_ms
        self.frame_samples = SAMPLE_RATE * frame_ms // 1000

    def _freq(self, ch: str) -> float:
        # Voice-preserving shift: the same character set, transposed so a
        # speaker's translated voice keeps their own pitch family.
        return self.base_freq + CHARSET.index(ch) * FREQ_STEP

    def encode_text(self, text: str) -> np.ndarray:
        text = normalize_text(text)
        if not text:
            return np.zeros(0, dtype=np.float32)
        n = self.frame_samples
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        window = np.hanning(n).astype(np.float32)
        out = np.empty(len(text) * n, dtype=np.float32)
        for i, ch in enumerate(text):
            tone = 0.5 * np.sin(2 * np.pi * self._freq(ch) * t) * window
            out[i * n : (i + 1) * n] = tone
        return out

    def decode_frame(self, frame: np.ndarray) -> str:
        """Decode one character frame to its character (nearest tone)."""
        frame = np.asarray(frame, dtype=np.float32)
        if rms(frame) < 0.05:
            return " "  # silence inside an utterance reads as a space
        spectrum = np.abs(np.fft.rfft(frame * np.hanning(len(frame)), n=4096))
        freqs = np.fft.rfftfreq(4096, d=1.0 / SAMPLE_RATE)
        best, best_mag = " ", -1.0
        for ch in CHARSET:
            idx = int(np.argmin(np.abs(freqs - self._freq(ch))))
            if spectrum[idx] > best_mag:
                best, best_mag = ch, spectrum[idx]
        return best

    def decode_audio(self, samples: np.ndarray) -> str:
        samples = np.asarray(samples, dtype=np.float32)
        n = self.frame_samples
        chars = []
        for start in range(0, len(samples) - n + 1, n):
            chars.append(self.decode_frame(samples[start : start + n]))
        return "".join(chars).strip()


def write_wav(path: str, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str:
    """Write float32 mono audio (-1..1) as a 16-bit PCM WAV file."""
    pcm = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm = (pcm * 32767).astype(np.int16)
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(pcm.tobytes())
    return path


def read_wav(path: str) -> np.ndarray:
    """Read a 16-bit mono WAV file back to float32 samples."""
    with wave.open(path, "rb") as f:
        frames = f.readframes(f.getnframes())
    pcm = np.frombuffer(frames, dtype=np.int16)
    return pcm.astype(np.float32) / 32767.0
