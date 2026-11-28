"""Streaming ASR over the tone codec, with the blueprint's commit rule.

The recogniser re-decodes the growing audio buffer every second of new
audio (blueprint section 3.5: ASR re-run interval 1 s) and commits only the
words that stay unchanged across two consecutive hypotheses — the "local
agreement" idea (section 3.2, step 3). Words that only appear in the latest
hypothesis are shown as provisional (faint) captions and may still change.
``finalize`` commits everything left at the end of a phrase.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .audio import CHAR_SAMPLES, CHUNK_SAMPLES, SAMPLE_RATE, ToneCodec, chunk_audio

RERUN_INTERVAL_S = 1.0  # re-decode every 1 s of new audio (blueprint 3.5)


@dataclass
class Hypothesis:
    """One ASR pass: provisional text plus the newly committed words."""

    provisional_text: str
    committed_text: str
    newly_committed: list[str] = field(default_factory=list)
    is_final: bool = False


def _common_word_prefix(a: list[str], b: list[str]) -> list[str]:
    out = []
    for x, y in zip(a, b):
        if x != y:
            break
        out.append(x)
    return out


class StreamingASR:
    """Chunk-streaming ASR with a two-pass local-agreement commit rule."""

    def __init__(self, codec: ToneCodec | None = None):
        self.codec = codec or ToneCodec()
        self._buffer = np.zeros(0, dtype=np.float32)  # audio since phrase start
        self._prev_words: list[str] = []  # previous hypothesis, word by word
        self._committed: list[str] = []  # words agreed by two passes
        self._since_rerun = 0  # samples since the last re-decode
        self._heard_speech = False

    def feed(self, chunk: np.ndarray):
        """Feed one 320 ms chunk; yields a Hypothesis per re-decode pass."""
        chunk = np.asarray(chunk, dtype=np.float32)
        if len(chunk) and float(np.sqrt(np.mean(chunk**2))) > 0.05:
            self._heard_speech = True
        self._buffer = np.concatenate([self._buffer, chunk])
        self._since_rerun += len(chunk)
        if self._since_rerun >= int(RERUN_INTERVAL_S * SAMPLE_RATE):
            self._since_rerun = 0
            yield self._run_pass(final=False)

    def _run_pass(self, final: bool) -> Hypothesis:
        text = self.codec.decode_audio(self._buffer)
        words = text.split()
        if final:
            newly = words[len(self._committed) :]
            self._committed = words
            self._prev_words = words
            return Hypothesis(
                provisional_text=text,
                committed_text=" ".join(words),
                newly_committed=newly,
                is_final=True,
            )
        agreed = _common_word_prefix(words, self._prev_words)
        newly = agreed[len(self._committed) :]
        self._committed = agreed
        self._prev_words = words
        return Hypothesis(
            provisional_text=text,
            committed_text=" ".join(agreed),
            newly_committed=newly,
            is_final=False,
        )

    def finalize(self) -> Hypothesis:
        """End of phrase: commit every remaining word."""
        return self._run_pass(final=True)

    @property
    def heard_speech(self) -> bool:
        return self._heard_speech

    @property
    def committed_text(self) -> str:
        return " ".join(self._committed)


def transcribe_stream(samples: np.ndarray, codec: ToneCodec | None = None):
    """Stream whole audio through the ASR; returns hypotheses + final."""
    asr = StreamingASR(codec)
    out = []
    for chunk in chunk_audio(np.asarray(samples, dtype=np.float32)):
        out.extend(asr.feed(chunk))
    out.append(asr.finalize())
    return out
