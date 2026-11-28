"""Voice activity detection over 320 ms chunks.

Blueprint (Project 3, section 3.5) starting values: VAD threshold 0.5,
minimum speech 250 ms, minimum silence 400 ms to end a phrase. The energy
threshold here is an RMS value on the tone-codec audio (tones sit near
RMS 0.35, silence at 0.0), so 0.05 separates the two cleanly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .audio import CHUNK_MS, rms

DEFAULT_THRESHOLD = 0.05
MIN_SPEECH_MS = 250
MIN_SILENCE_MS = 400


@dataclass
class Phrase:
    """One detected phrase: chunk indices and start/end times in seconds."""

    start_chunk: int
    end_chunk: int  # exclusive
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def is_speech(chunk: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> bool:
    """Energy VAD: loud enough to be speech, or silence."""
    return rms(chunk) > threshold


def detect_phrases(
    chunks,
    threshold: float = DEFAULT_THRESHOLD,
    min_speech_ms: int = MIN_SPEECH_MS,
    min_silence_ms: int = MIN_SILENCE_MS,
) -> list[Phrase]:
    """Return phrase boundaries over a chunk stream.

    A phrase starts at the first speech chunk and ends after
    ``min_silence_ms`` of continuous silence. Runs shorter than
    ``min_speech_ms`` are discarded as noise. Short silences inside a
    phrase (below ``min_silence_ms``) do not split it.
    """
    chunks = list(chunks)
    flags = [is_speech(c, threshold) for c in chunks]
    min_speech_chunks = max(1, -(-min_speech_ms // CHUNK_MS))  # ceil
    min_silence_chunks = max(1, -(-min_silence_ms // CHUNK_MS))
    phrases: list[Phrase] = []
    start = None
    silence_run = 0
    for i, flag in enumerate(flags):
        if flag:
            if start is None:
                start = i
            silence_run = 0
        elif start is not None:
            silence_run += 1
            if silence_run >= min_silence_chunks:
                end = i - silence_run + 1
                if end - start >= min_speech_chunks:
                    phrases.append(_make(start, end))
                start, silence_run = None, 0
    if start is not None:
        end = len(flags)
        if end - start >= min_speech_chunks:
            phrases.append(_make(start, end))
    return phrases


def _make(start: int, end: int) -> Phrase:
    return Phrase(
        start_chunk=start,
        end_chunk=end,
        start_s=start * CHUNK_MS / 1000.0,
        end_s=end * CHUNK_MS / 1000.0,
    )
