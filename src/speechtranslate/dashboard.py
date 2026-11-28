"""Live latency dashboard: per-stage delays and the 95th percentile.

Renders the blueprint's latency report (section 3.3) as text and Markdown:
each stage's average, the end-to-end average and p95, and whether the p95
stays inside the 1400-2400 ms budget — plus translation quality (mean chrF)
and ASR quality (mean WER) over the same utterances.
"""
from __future__ import annotations

from .pipeline import LATENCY_BUDGET_MS, StageLatency


def summarize(latencies: list[StageLatency]) -> dict:
    """Per-stage averages + end-to-end mean/p95 for a list of utterances."""
    if not latencies:
        return {"utterances": 0}
    n = len(latencies)
    totals = [lat.end_to_end_ms for lat in latencies]
    ordered = sorted(totals)
    p95 = ordered[max(0, int(n * 0.95) - 1)]
    return {
        "utterances": n,
        "chunk_ms": sum(lat.chunk_ms for lat in latencies) / n,
        "vad_ms": sum(lat.vad_ms for lat in latencies) / n,
        "asr_ms": sum(lat.asr_ms for lat in latencies) / n,
        "mt_ms": sum(lat.mt_ms for lat in latencies) / n,
        "tts_ms": sum(lat.tts_ms for lat in latencies) / n,
        "buffer_ms": sum(lat.buffer_ms for lat in latencies) / n,
        "end_to_end_mean_ms": sum(totals) / n,
        "end_to_end_p95_ms": p95,
        "budget_ms": LATENCY_BUDGET_MS,
        "within_budget": p95 <= LATENCY_BUDGET_MS,
    }


def render_text(summary: dict, mean_wer: float = 0.0, mean_chrf: float = 0.0) -> str:
    if not summary.get("utterances"):
        return "No utterances yet — run the demo first."
    lines = [
        "Latency dashboard (virtual clock, blueprint budget 1400-2400 ms)",
        f"  utterances:        {summary['utterances']}",
        f"  capture/chunking:  {summary['chunk_ms']:.0f} ms",
        f"  VAD:               {summary['vad_ms']:.0f} ms",
        f"  streaming ASR:     {summary['asr_ms']:.0f} ms",
        f"  translation:       {summary['mt_ms']:.0f} ms",
        f"  TTS first audio:   {summary['tts_ms']:.0f} ms",
        f"  playback buffer:   {summary['buffer_ms']:.0f} ms",
        f"  end-to-end mean:   {summary['end_to_end_mean_ms']:.0f} ms",
        f"  end-to-end p95:    {summary['end_to_end_p95_ms']:.0f} ms "
        f"({'WITHIN' if summary['within_budget'] else 'OVER'} budget)",
        f"  ASR mean WER:      {mean_wer:.3f}",
        f"  translation chrF:  {mean_chrf:.3f}",
    ]
    return "\n".join(lines)


def render_markdown(summary: dict, mean_wer: float = 0.0, mean_chrf: float = 0.0) -> str:
    if not summary.get("utterances"):
        return "# Latency dashboard\n\nNo utterances yet — run the demo first.\n"
    status = "PASS" if summary["within_budget"] else "FAIL"
    return (
        "# Latency dashboard\n\n"
        f"Budget: end-to-end p95 <= {summary['budget_ms']:.0f} ms — **{status}**\n\n"
        "| Stage | Mean (ms) |\n|---|---|\n"
        f"| Capture / chunking | {summary['chunk_ms']:.0f} |\n"
        f"| VAD | {summary['vad_ms']:.0f} |\n"
        f"| Streaming ASR | {summary['asr_ms']:.0f} |\n"
        f"| Translation | {summary['mt_ms']:.0f} |\n"
        f"| TTS first audio | {summary['tts_ms']:.0f} |\n"
        f"| Playback buffer | {summary['buffer_ms']:.0f} |\n"
        f"| **End-to-end mean** | **{summary['end_to_end_mean_ms']:.0f}** |\n"
        f"| **End-to-end p95** | **{summary['end_to_end_p95_ms']:.0f}** |\n\n"
        f"- ASR mean WER: {mean_wer:.3f}\n"
        f"- Translation mean chrF: {mean_chrf:.3f}\n"
        f"- Utterances: {summary['utterances']}\n"
    )
