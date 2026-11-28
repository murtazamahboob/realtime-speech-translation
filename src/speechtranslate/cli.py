"""CLI: demo, translate, live (simulated stream) and dashboard.

    translate demo        Run the bundled bilingual meeting end to end.
    translate translate --from en --to es "Good morning everyone."
    translate live --script examples/meeting_en.txt
    translate dashboard   Print the latency dashboard from the last demo.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from speechtranslate import (  # noqa: E402
    ToneCodec,
    TranslationPipeline,
    Translator,
    load_voice,
    render_markdown,
    render_text,
    summarize,
)
from speechtranslate.audio import write_wav  # noqa: E402
from speechtranslate.pipeline import StageLatency  # noqa: E402


def _load_glossary() -> dict:
    path = ROOT / "examples" / "glossary.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _load_script(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def _make_pipeline(source: str, target: str, glossary: dict):
    voice = load_voice(ROOT / "voices" / "ana.json")
    from speechtranslate import Speaker

    translator = Translator(source, target, glossary)
    return TranslationPipeline(translator, Speaker(voice))


def cmd_demo(_args) -> int:
    glossary = _load_glossary()
    en_script = _load_script(ROOT / "examples" / "meeting_en.txt")
    en_refs = _load_script(ROOT / "examples" / "meeting_reference_es.txt")
    es_script = _load_script(ROOT / "examples" / "meeting_es.txt")
    es_refs = _load_script(ROOT / "examples" / "meeting_reference_en.txt")

    pipe_en = _make_pipeline("en", "es", glossary)
    pipe_es = _make_pipeline("es", "en", glossary)
    codec = ToneCodec()
    rows: list[tuple[str, str, str]] = []  # (source, target, confidence)
    all_latencies: list[StageLatency] = []
    wers: list[float] = []
    chrfs: list[float] = []

    print("Live meeting — two-column captions (EN | ES)\n")
    for sentence, ref in zip(en_script, en_refs):
        audio = codec.encode_text(sentence)
        results = pipe_en.process_audio(audio, source_text=sentence, reference=ref)
        for r in results:
            rows.append((r.source_text, r.translation, r.confidence))
            all_latencies.append(r.latency)
            wers.append(r.asr_wer)
            if r.chrf is not None:
                chrfs.append(r.chrf)
            print(f"  EN  {r.source_text}")
            print(f"  ES  {r.translation}   [{r.confidence}]")
            if r.flagged:
                print(f"      flagged for review: {', '.join(r.flagged)}")
    for sentence, ref in zip(es_script, es_refs):
        audio = codec.encode_text(sentence)
        results = pipe_es.process_audio(audio, source_text=sentence, reference=ref)
        for r in results:
            rows.append((r.source_text, r.translation, r.confidence))
            all_latencies.append(r.latency)
            wers.append(r.asr_wer)
            if r.chrf is not None:
                chrfs.append(r.chrf)
            print(f"  ES  {r.source_text}")
            print(f"  EN  {r.translation}   [{r.confidence}]")

    summary = summarize(all_latencies)
    mean_wer = sum(wers) / len(wers) if wers else 0.0
    mean_chrf = sum(chrfs) / len(chrfs) if chrfs else 0.0
    print()
    print(render_text(summary, mean_wer, mean_chrf))
    if pipe_en.numbers_panel or pipe_es.numbers_panel:
        print("\nNumbers side panel (double-check these):")
        for item in pipe_en.numbers_panel + pipe_es.numbers_panel:
            print(f"  {item}")

    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    captions = "\n".join(f"{s}  =>  {t}" for s, t, _ in rows)
    (out_dir / "captions.txt").write_text(captions + "\n")
    latency_data = {"summary": summary, "mean_wer": mean_wer, "mean_chrf": mean_chrf}
    (out_dir / "latency.json").write_text(json.dumps(latency_data, indent=2))
    report = (
        "# Real-Time Speech Translation — demo report\n\n"
        "## Captions\n\n"
        + "\n".join(f"- **{s}** → {t} *({c})*" for s, t, c in rows)
        + "\n\n## Latency\n\n"
        + render_markdown(summary, mean_wer, mean_chrf)
    )
    (out_dir / "report.md").write_text(report)
    # Spoken translations, in Ana's consented voice, as one WAV file.
    audio_parts = [pipe_en.speak_all_captions(), pipe_es.speak_all_captions()]
    combined = np.concatenate([a for a in audio_parts if len(a)]) if any(len(a) for a in audio_parts) else np.zeros(0)
    write_wav(str(out_dir / "translated.wav"), combined)
    print(f"\nWrote outputs/report.md, outputs/captions.txt, outputs/latency.json, "
          f"outputs/translated.wav ({len(rows)} utterances)")
    return 0


def cmd_translate(args) -> int:
    translator = Translator(args.from_lang, args.to_lang, _load_glossary())
    result = translator.translate(args.text)
    print(f"{result.source_lang} -> {result.target_lang}  [{result.confidence}, via {result.via}]")
    print(result.target)
    if result.flagged:
        print(f"flagged for review: {', '.join(result.flagged)}")
    if result.numbers:
        print(f"numbers (check in side panel): {', '.join(result.numbers)}")
    return 0


def cmd_live(args) -> int:
    glossary = _load_glossary()
    pipe = _make_pipeline(args.from_lang, args.to_lang, glossary)
    codec = ToneCodec()
    for sentence in _load_script(Path(args.script)):
        audio = codec.encode_text(sentence)
        results = pipe.process_audio(audio, source_text=sentence)
        for r in results:
            print(f"[{r.confidence}] {r.source_text}  =>  {r.translation}")
    print(f"\nmean end-to-end: {pipe.mean_end_to_end_ms():.0f} ms, "
          f"p95: {pipe.p95_end_to_end_ms():.0f} ms")
    return 0


def cmd_dashboard(_args) -> int:
    path = ROOT / "outputs" / "latency.json"
    if not path.exists():
        print("No demo run yet — run `translate demo` first.")
        return 1
    data = json.loads(path.read_text())
    print(render_text(data["summary"], data["mean_wer"], data["mean_chrf"]))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="translate",
                                     description="Real-time speech translation (offline demo).")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="run the bundled bilingual meeting").set_defaults(func=cmd_demo)
    t = sub.add_parser("translate", help="translate one sentence")
    t.add_argument("--from-lang", dest="from_lang", default="en")
    t.add_argument("--to-lang", dest="to_lang", default="es")
    t.add_argument("text")
    t.set_defaults(func=cmd_translate)
    live = sub.add_parser("live", help="stream a script file line by line")
    live.add_argument("--script", required=True)
    live.add_argument("--from-lang", dest="from_lang", default="en")
    live.add_argument("--to-lang", dest="to_lang", default="es")
    live.set_defaults(func=cmd_live)
    sub.add_parser("dashboard", help="show the latency dashboard").set_defaults(func=cmd_dashboard)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
