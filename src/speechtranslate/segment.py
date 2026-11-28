"""Phrase segmentation: cut committed text into translatable phrases.

Cut at sentence punctuation (. ! ?) or at a pause marker, so the translator
receives meaningful phrases instead of single words (blueprint section 3.2,
step 4). A buffer longer than ``MAX_BUFFER_S`` is flushed at the last
committed word so memory and compute stay bounded (blueprint 3.5).
"""
from __future__ import annotations

import re

MAX_BUFFER_S = 15.0
# Rough speaking rate used to estimate how long a buffer is: ~2.5 words/s.
WORDS_PER_SECOND = 2.5

_SENTENCE_END = re.compile(r"([.!?])\s+")


def split_sentences(text: str) -> list[str]:
    """Split committed text into sentences, keeping the end punctuation."""
    text = " ".join(text.split())
    if not text:
        return []
    parts = _SENTENCE_END.split(text)
    # split() with a group returns [text, punct, text, punct, ...]
    out: list[str] = []
    for i in range(0, len(parts), 2):
        sentence = parts[i].strip()
        if i + 1 < len(parts):
            sentence = (sentence + parts[i + 1]).strip()
        if sentence:
            out.append(sentence)
    return out


class Segmenter:
    """Accumulates committed words and emits whole sentences as they close."""

    def __init__(self, max_buffer_s: float = MAX_BUFFER_S):
        self.max_buffer_s = max_buffer_s
        self._pending = ""  # committed text not yet emitted

    def feed(self, committed_text: str) -> list[str]:
        """Feed newly committed text; returns sentences ready to translate."""
        self._pending = " ".join((self._pending + " " + committed_text).split())
        sentences = split_sentences(self._pending)
        if not sentences:
            return self._flush_if_overfull()
        complete, tail = sentences[:-1], sentences[-1]
        # The last sentence is only complete if it ends with punctuation.
        if tail and tail[-1] in ".!?":
            complete, tail = sentences, ""
        self._pending = tail
        return complete + self._flush_if_overfull()

    def _flush_if_overfull(self) -> list[str]:
        words = self._pending.split()
        if words and len(words) / WORDS_PER_SECOND >= self.max_buffer_s:
            flushed, self._pending = self._pending, ""
            return [flushed]
        return []

    def finalize(self) -> list[str]:
        """End of phrase: emit whatever is left, even without punctuation."""
        tail, self._pending = self._pending, ""
        return [tail] if tail else []
