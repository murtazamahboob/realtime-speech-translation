"""The streaming translation pipeline.

One utterance flows through the blueprint's seven stages (section 3.2):

capture (320 ms chunks) -> VAD -> streaming ASR (commit rule) ->
segmentation -> translation -> TTS -> playback queue.

A virtual clock accounts each stage's simulated cost from the blueprint's
latency budget (section 3.3: capture 200-400 ms, VAD 10-50, ASR 400-800,
MT 80-300, TTS first audio 250-600, playback buffer 100-200; total
1400-2400 ms). Costs scale gently with the number of words so the p95 is
meaningful. Echo control: while TTS is playing, incoming mic chunks are
dropped instead of fed to the ASR, so the system never translates itself.

Captions are two-column (source | target); provisional ASR text is marked
``~provisional~`` until the commit rule confirms it. Numbers are read back
in a side panel so a human can double-check them (blueprint 3.7).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .asr import StreamingASR
from .audio import CHUNK_SAMPLES, ToneCodec, chunk_audio
from .metrics import chrf, wer
from .segment import Segmenter
from .translate import Translator, estimate_duration_ms
from .tts import Speaker

# Simulated per-stage costs in ms (blueprint 3.3 budget, mid-range values).
COST_CHUNK_MS = 320.0
COST_VAD_MS = 30.0
COST_ASR_BASE_MS = 400.0
COST_ASR_PER_WORD_MS = 25.0
COST_MT_BASE_MS = 80.0
COST_MT_PER_WORD_MS = 12.0
COST_TTS_BASE_MS = 250.0
COST_TTS_PER_WORD_MS = 30.0
COST_BUFFER_MS = 150.0
LATENCY_BUDGET_MS = 2400.0  # blueprint total budget, upper end


@dataclass
class CaptionRow:
    source: str
    target: str
    confidence: str
    flagged: list[str] = field(default_factory=list)
    provisional: bool = False


@dataclass
class StageLatency:
    chunk_ms: float
    vad_ms: float
    asr_ms: float
    mt_ms: float
    tts_ms: float
    buffer_ms: float

    @property
    def end_to_end_ms(self) -> float:
        return (self.chunk_ms + self.vad_ms + self.asr_ms
                + self.mt_ms + self.tts_ms + self.buffer_ms)


@dataclass
class UtteranceResult:
    source_text: str
    translation: str
    confidence: str
    flagged: list[str]
    numbers: list[str]
    latency: StageLatency
    asr_wer: float
    chrf: float | None  # vs reference, when one is supplied
    captions: list[CaptionRow] = field(default_factory=list)


class TranslationPipeline:
    """Stream audio in, translated captions + spoken translation out."""

    def __init__(self, translator: Translator, speaker: Speaker,
                 codec: ToneCodec | None = None):
        self.translator = translator
        self.speaker = speaker
        self.codec = codec or ToneCodec()
        self.captions: list[CaptionRow] = []
        self.latencies: list[StageLatency] = []
        self.numbers_panel: list[str] = []
        self.dropped_while_playing = 0  # echo-control counter
        self._mic_muted = False
        self.playback_active = False  # set while TTS audio is playing back

    # -- echo control -----------------------------------------------------
    @property
    def mic_muted(self) -> bool:
        return self._mic_muted or self.speaker.playing or self.playback_active

    # -- one utterance ------------------------------------------------------
    def process_audio(self, samples: np.ndarray, source_text: str | None = None,
                      reference: str | None = None,
                      ) -> list[UtteranceResult]:
        """Run one spoken utterance (audio) through the whole pipeline.

        ``source_text`` is the ground-truth sentence (known by the demo that
        encoded the audio) so the ASR word error rate is measured, not
        assumed. ``reference`` is the reference translation for chrF.
        """
        asr = StreamingASR(self.codec)
        segmenter = Segmenter()
        results: list[UtteranceResult] = []
        pending_provisional = ""
        for chunk in chunk_audio(np.asarray(samples, dtype=np.float32)):
            if self.mic_muted:
                self.dropped_while_playing += 1
                continue
            for hyp in asr.feed(chunk):
                pending_provisional = hyp.provisional_text
                # Feed ONLY newly committed words: committed_text is the full
                # text so far, and re-feeding it would duplicate every word.
                if hyp.newly_committed:
                    for sentence in segmenter.feed(" ".join(hyp.newly_committed)):
                        results.append(self._finish_sentence(sentence, reference, source_text))
        final = asr.finalize()
        if final.newly_committed:
            for sentence in segmenter.feed(" ".join(final.newly_committed)):
                results.append(self._finish_sentence(sentence, reference, source_text))
        for sentence in segmenter.finalize():
            results.append(self._finish_sentence(sentence, reference, source_text))
        if pending_provisional and not results:
            self.captions.append(CaptionRow(source=pending_provisional,
                                            target="", confidence="low",
                                            provisional=True))
        return results

    def process_text(self, text: str, reference: str | None = None) -> UtteranceResult:
        """Text shortcut (same translation + latency path, no audio)."""
        return self._finish_sentence(text, reference)

    def _finish_sentence(self, sentence: str, reference: str | None,
                         source_text: str | None = None) -> UtteranceResult:
        sentence = sentence.strip()
        translation = self.translator.translate(sentence)
        words = len(sentence.split())
        latency = StageLatency(
            chunk_ms=COST_CHUNK_MS,
            vad_ms=COST_VAD_MS,
            asr_ms=COST_ASR_BASE_MS + COST_ASR_PER_WORD_MS * words,
            mt_ms=COST_MT_BASE_MS + COST_MT_PER_WORD_MS * words,
            tts_ms=COST_TTS_BASE_MS + COST_TTS_PER_WORD_MS * len(translation.target.split()),
            buffer_ms=COST_BUFFER_MS,
        )
        self.latencies.append(latency)
        # Speak the translation in the speaker's own voice (echo control on).
        self._mic_muted = True
        try:
            self.speaker.enqueue(translation.target)
            audio = self.speaker.speak_next()
        finally:
            self._mic_muted = False
        _ = audio  # audio is returned by speak_all(); kept for the WAV export
        row = CaptionRow(source=sentence, target=translation.target,
                         confidence=translation.confidence,
                         flagged=translation.flagged)
        self.captions.append(row)
        for number in translation.numbers:
            self.numbers_panel.append(f"{number}  (from: {sentence})")
        return UtteranceResult(
            source_text=sentence,
            translation=translation.target,
            confidence=translation.confidence,
            flagged=translation.flagged,
            numbers=translation.numbers,
            latency=latency,
            asr_wer=wer(source_text, sentence) if source_text else 0.0,
            chrf=chrf(reference, translation.target) if reference else None,
            captions=[row],
        )

    # -- audio export -------------------------------------------------------
    def speak_all_captions(self, rate: float = 1.0) -> np.ndarray:
        """Render every translated caption to one audio buffer.

        Pinned to the voice's base rate so the exported WAV has a uniform
        frame size (the live path speeds up under backlog instead).
        """
        for row in self.captions:
            if row.target:
                self.speaker.enqueue(row.target)
        return self.speaker.speak_all(rate=rate)

    def mean_end_to_end_ms(self) -> float:
        if not self.latencies:
            return 0.0
        return sum(l.end_to_end_ms for l in self.latencies) / len(self.latencies)

    def p95_end_to_end_ms(self) -> float:
        if not self.latencies:
            return 0.0
        ordered = sorted(l.end_to_end_ms for l in self.latencies)
        idx = max(0, int(len(ordered) * 0.95) - 1)
        return ordered[idx]


def estimate_spoken_duration_ms(text: str, lang: str) -> float:
    return estimate_duration_ms(text, lang)
