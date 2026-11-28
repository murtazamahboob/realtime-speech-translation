"""Tests for streaming ASR and the local-agreement commit rule."""
from speechtranslate.asr import StreamingASR, transcribe_stream
from speechtranslate.audio import ToneCodec, chunk_audio
from speechtranslate.metrics import wer


def _audio(text: str):
    return ToneCodec().encode_text(text)


def test_transcribe_stream_exact():
    hyps = transcribe_stream(_audio("good morning everyone."))
    assert hyps[-1].is_final
    assert hyps[-1].provisional_text == "good morning everyone."


def test_commit_rule_lags_provisional():
    asr = StreamingASR()
    committed_seen, provisional_seen = [], []
    for chunk in chunk_audio(
        _audio("good morning everyone today we will review the plan.")
    ):
        for hyp in asr.feed(chunk):
            committed_seen.append(hyp.committed_text)
            provisional_seen.append(hyp.provisional_text)
    final = asr.finalize()
    # Provisional text grows ahead of committed text (nothing is committed
    # until a second pass agrees with it).
    assert any(len(p) > len(c) for p, c in zip(provisional_seen, committed_seen))
    assert final.committed_text == "good morning everyone today we will review the plan."


def test_finalize_commits_everything():
    asr = StreamingASR()
    for chunk in chunk_audio(_audio("thank you.")):
        list(asr.feed(chunk))
    assert asr.finalize().committed_text == "thank you."


def test_silence_only_stays_empty():
    import numpy as np

    asr = StreamingASR()
    for chunk in chunk_audio(np.zeros(16000, dtype=np.float32)):
        list(asr.feed(chunk))
    assert asr.finalize().provisional_text == ""
    assert not asr.heard_speech


def test_wer_zero_on_clean_audio():
    hyps = transcribe_stream(_audio("the price is low."))
    assert wer("the price is low.", hyps[-1].provisional_text) == 0.0
