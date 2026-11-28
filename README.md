# Real-Time Speech Translation — Speak One Language, Hear Another in ~2 Seconds

**Speak in one language and hear or read the translation within about two seconds.** A streaming system that listens to live speech, produces translated captions in real time, and speaks the translation in the speaker's own (consented) voice. Built for live meetings, classroom captions, and dubbing demos — fully offline, deterministic, no model, no API key.

## Results (measured, not claimed)

The bundled demo runs a bilingual meeting — 6 English sentences translated to Spanish plus 1 Spanish sentence translated back to English — through the full audio pipeline (encode → VAD → streaming ASR → segmentation → translation → TTS):

| Metric | Measured |
|---|---|
| Test suite | **63/63 tests pass**, verified twice — including in two fresh venvs |
| Demo | 7/7 utterances, all **high** confidence |
| ASR word error rate | **0.000** |
| Translation chrF vs reference | **1.000** |
| End-to-end latency, mean | **1620 ms** |
| End-to-end latency, p95 | **1699 ms** — within the 1400–2400 ms blueprint budget |
| Runtime dependencies | **NumPy only** (stdlib + NumPy) |

Per-stage latency (mean over the 7 demo utterances): capture/chunking 320 ms, VAD 30 ms, streaming ASR 539 ms, translation 147 ms, TTS first audio 434 ms, playback buffer 150 ms.

## How it works (blueprint Project 3, all six phases)

1. **Capture** — 16 kHz mono audio in 320 ms chunks.
2. **VAD** — energy voice-activity detection; a phrase ends after 400 ms of silence, short silences inside a phrase don't split it.
3. **Streaming ASR** — the growing buffer is re-decoded every second of new audio, and only words that stay unchanged across two consecutive hypotheses are **committed** (the "local agreement" idea). Everything else shows as provisional captions that may still change.
4. **Segmentation** — committed text is cut at sentence punctuation so the translator receives meaningful phrases, not single words; a 15-second buffer flushes at the last committed word.
5. **Translation** — rule-based EN↔ES over a bundled meeting-domain lexicon, with a rolling two-sentence context for consistency. A per-session **glossary** (names, products, jargon) is forced verbatim, and **duration-aware** variants pick the phrasing whose spoken length best fits the original timing, so dubbed speech fits the video.
6. **Speech output** — the translation is spoken in the speaker's own voice profile (**voice-preserving**, consented voices only — see below) and streamed as soon as it's ready. The rate rises to 1.25× when the playback backlog exceeds two sentences, and the mic is muted while TTS plays so the system never translates itself (**echo control**).

Plus the blueprint's Part 3 upgrades: a **live latency dashboard** (per-stage means, end-to-end mean and p95 vs budget), **confidence highlighting** (unknown words and numbers are flagged in captions and numbers are read back in a side panel), and a fully **offline mode**.

## Demo captions (two-column)

| Source | Translation |
|---|---|
| Good morning everyone. | Buenos días a todos. |
| Today we will review the Meridian launch plan. | Hoy revisaremos el plan de lanzamiento de Meridian. |
| The price is 40 dollars per month. | El precio es 40 dólares al mes. |
| Please send the report before Friday. | Por favor envíen el informe antes del viernes. |
| Thank you for your time. | Gracias por su tiempo. |
| We will meet again next week. | Nos reuniremos de nuevo la próxima semana. |
| Buenos días, ¿cómo están? | Good morning, how are you? |

## Honest limits

- The ASR and TTS run over a **deterministic tone codec** (each character is a short sine tone, decoded by spectral peak-picking) — a stand-in for a real microphone + Whisper/Piper pair, not a speech recogniser. The streaming, VAD, commit-rule, glossary, duration-aware and latency machinery built on top of it is real, and the round trip is exact, so the whole pipeline can be tested end to end with no microphone, network or paid API. A real faster-whisper / NLLB / Piper adapter can replace `ToneCodec` / `translate_text` behind the same interfaces.
- Translation is **rule-based** over a bundled EN↔ES lexicon (phrasebook + word-level grammar rules), not a neural MT model. It is exact on the meeting domain it covers and flags what it doesn't know instead of guessing.
- Latencies are measured on a **virtual clock** from the blueprint's per-stage budget (section 3.3), scaled by utterance length — real model latencies will differ on real hardware, but the budget accounting is the same shape.

## Consent: voice-preserving translation only with a signed record

A voice profile (`voices/ana.json`) is only loaded if it carries a signed consent record. Loading a voice without one raises `ConsentError` and the system refuses to speak in that voice. This is the same safeguard the consent-based cloning project (#23) enforces in full — never clone a voice you don't have consent for.

## Quickstart

```bash
pip install -r requirements.txt
pip install -e .

# Full demo: bilingual meeting, captions, latency dashboard, WAV export
translate demo
# or: python examples/demo.py

# One sentence
translate translate --from en --to es "Thank you for your time."

# Stream a script file line by line, like a live meeting
translate live --script examples/meeting_en.txt

# Latency dashboard from the last demo run
translate dashboard
```

The demo writes `outputs/report.md`, `outputs/captions.txt`, `outputs/latency.json` and `outputs/translated.wav` (the spoken translations, in Ana's consented voice — the WAV decodes back to the translated text).

## Project layout

```
src/speechtranslate/
  audio.py      16 kHz PCM, 320 ms chunks, tone codec, WAV I/O
  vad.py        energy VAD, phrase cutting (250 ms min speech, 400 ms min silence)
  asr.py        streaming ASR, local-agreement commit rule, 1 s re-decode
  segment.py    phrase segmentation at punctuation, 15 s max buffer
  lexicon.py    EN<->ES phrasebook, word lexicon, verb tables, variants
  translate.py  glossary forcing, duration-aware choice, confidence flags
  tts.py        voice-preserving TTS, consent gate, backlog speed-up
  metrics.py    WER and chrF
  pipeline.py   the seven stages wired together, echo control, captions
  dashboard.py  latency report (means, p95, budget check)
  cli.py        demo / translate / live / dashboard
voices/ana.json        consented voice profile (Ana, 520 Hz)
examples/              meeting scripts, reference translations, glossary
tests/                 63 tests
```

## How it differs from the voice agents already on the profile

#3 Realtime Voice Assistant answers you, #5 AI Voice Interviewer interviews you, #9 Voice Home Automation controls your home — this one **translates** you: live speech in, translated captions and spoken translation out, in the speaker's own voice, inside a two-second budget. Translation, not assistance.
