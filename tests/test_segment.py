"""Tests for phrase segmentation at punctuation and the 15 s flush."""
from speechtranslate.segment import Segmenter, split_sentences


def test_split_sentences_keeps_punctuation():
    assert split_sentences("hello world. how are you? fine!") == [
        "hello world.", "how are you?", "fine!"]


def test_split_empty():
    assert split_sentences("") == []
    assert split_sentences("   ") == []


def test_segmenter_emits_closed_sentences_only():
    seg = Segmenter()
    assert seg.feed("good morning everyone") == []
    assert seg.feed(". thank you") == ["good morning everyone."]
    assert seg.finalize() == ["thank you"]


def test_segmenter_finalize_flushes_tail():
    seg = Segmenter()
    seg.feed("the report is ready")
    assert seg.finalize() == ["the report is ready"]


def test_segmenter_flushes_overfull_buffer():
    seg = Segmenter(max_buffer_s=2.0)  # ~5 words at 2.5 words/s
    out = seg.feed("one two three four five six seven eight")
    assert out == ["one two three four five six seven eight"]
