"""Tests for the Whisper hallucination filter."""

from __future__ import annotations

from app.transcriber import (
    Segment,
    Word,
    filter_hallucinated_segments,
    is_hallucination,
)


def _seg(text: str) -> Segment:
    return Segment(start=0.0, end=2.0, text=text, words=[])


# ---------------------------------------------------------------------------
# is_hallucination
# ---------------------------------------------------------------------------

def test_known_english_youtube_boilerplate_flagged():
    assert is_hallucination("Thanks for watching!")
    assert is_hallucination("Subscribe to my channel")
    assert is_hallucination("Don't forget to subscribe")


def test_russian_whisper_artifacts_flagged():
    assert is_hallucination("Редактор субтитров А.Семкин")
    assert is_hallucination("Субтитры подготовил Семкин")
    assert is_hallucination("Продолжение следует")


def test_empty_segment_flagged():
    assert is_hallucination("")
    assert is_hallucination("   ")


def test_super_short_segment_flagged():
    """A 1-2 char segment is almost always noise."""
    assert is_hallucination("a")
    assert is_hallucination("...")
    assert is_hallucination("???")


def test_repeating_word_loop_flagged():
    """Whisper's classic zalgo loop."""
    assert is_hallucination("the the the the the the")
    assert is_hallucination("hello hello hello hello")


def test_real_speech_not_flagged():
    """Normal speech must NOT be filtered."""
    assert not is_hallucination("Привет, меня зовут Кристиан")
    assert not is_hallucination("So I was walking down the street and saw")
    assert not is_hallucination("это очень интересный момент в истории")


def test_short_real_phrase_not_flagged():
    """Don't be too aggressive — short legit phrases should pass."""
    # "Не знаю" — 7 chars, 2 words — should pass
    assert not is_hallucination("Не знаю.")
    assert not is_hallucination("Hello there friend")


def test_music_marker_flagged():
    assert is_hallucination("[music]")
    assert is_hallucination("♪♪")


def test_substring_match_catches_embedded_phrase():
    """Even when boilerplate is embedded in longer text."""
    assert is_hallucination(
        "Hey guys thanks for watching this video"
    )


# ---------------------------------------------------------------------------
# filter_hallucinated_segments
# ---------------------------------------------------------------------------

def test_filter_drops_hallucinated_keeps_real():
    segments = [
        _seg("Привет, как дела?"),
        _seg("Thanks for watching!"),
        _seg("Сегодня поговорим о Python"),
        _seg("Редактор субтитров А.Семкин"),
    ]
    out = filter_hallucinated_segments(segments)
    assert len(out) == 2
    assert out[0].text == "Привет, как дела?"
    assert out[1].text == "Сегодня поговорим о Python"


def test_filter_empty_list_returns_empty():
    assert filter_hallucinated_segments([]) == []
