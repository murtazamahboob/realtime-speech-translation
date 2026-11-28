"""Evaluation metrics: word error rate (ASR) and chrF (translation).

chrF is the character n-gram F-score used for translation quality
(blueprint section 3.7): the average F1 over character n-grams of order
1..6, exactly 1.0 when the hypothesis matches the reference.
"""
from __future__ import annotations

from collections import Counter


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate: edit distance over words / reference word count."""
    ref = reference.lower().split()
    hyp = hypothesis.lower().split()
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, rw in enumerate(ref, 1):
        cur = [i]
        for j, hw in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (0 if rw == hw else 1)))
        prev = cur
    return prev[-1] / len(ref)


def _char_ngrams(text: str, n: int) -> Counter:
    text = " ".join(text.lower().split())
    if len(text) < n:
        return Counter([text]) if text else Counter()
    return Counter(text[i : i + n] for i in range(len(text) - n + 1))


def chrf(reference: str, hypothesis: str, max_n: int = 6) -> float:
    """chrF score (0..1): mean character n-gram F1 for n = 1..max_n."""
    scores = []
    for n in range(1, max_n + 1):
        ref = _char_ngrams(reference, n)
        hyp = _char_ngrams(hypothesis, n)
        overlap = sum((ref & hyp).values())
        total_ref = sum(ref.values())
        total_hyp = sum(hyp.values())
        if total_ref == 0 or total_hyp == 0:
            continue
        precision = overlap / total_hyp
        recall = overlap / total_ref
        if precision + recall == 0:
            scores.append(0.0)
        else:
            scores.append(2 * precision * recall / (precision + recall))
    return sum(scores) / len(scores) if scores else 0.0
