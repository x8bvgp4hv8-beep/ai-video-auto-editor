"""Tests for ASS animated-subtitles generator."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.animated_subs import (
    PRESETS,
    build_word_pop_ass,
    format_ass_time,
    remap_words_to_edited,
    write_animated_subs,
)
from app.editor import Clip
from app.transcriber import Segment, TranscriptionResult, Word


def w(start: float, end: float, text: str) -> Word:
    return Word(start=start, end=end, text=text, confidence=1.0)


# ---------------------------------------------------------------------------
# format_ass_time
# ---------------------------------------------------------------------------

def test_format_ass_time_zero():
    assert format_ass_time(0.0) == "0:00:00.00"


def test_format_ass_time_basic():
    assert format_ass_time(3.5) == "0:00:03.50"


def test_format_ass_time_hour_boundary():
    t = 3600 + 2 * 60 + 3 + 0.42
    assert format_ass_time(t) == "1:02:03.42"


def test_format_ass_time_uses_centiseconds_not_ms():
    # 1.234s = 1.23 in centiseconds (rounded down? actually round())
    assert format_ass_time(1.234) == "0:00:01.23"


# ---------------------------------------------------------------------------
# remap_words_to_edited
# ---------------------------------------------------------------------------

def test_remap_word_inside_clip_shifts_offset():
    # clip 0: 0-2s on edited; clip 1: source 5-8 → edited 2-5
    clips = [Clip(0.0, 2.0), Clip(5.0, 8.0)]
    words = [w(6.0, 6.5, "hi")]
    out = remap_words_to_edited(words, clips)
    assert len(out) == 1
    # Source 6.0 → edited (offset 2.0) + (6.0 - 5.0) = 3.0
    assert out[0].start == 3.0
    assert out[0].end == 3.5
    assert out[0].text == "hi"


def test_remap_word_in_cut_region_is_dropped():
    clips = [Clip(0.0, 2.0), Clip(5.0, 8.0)]
    # Word in 3-4 = cut region
    words = [w(3.0, 4.0, "ghost")]
    assert remap_words_to_edited(words, clips) == []


def test_remap_word_straddling_cut_is_truncated():
    clips = [Clip(0.0, 2.0), Clip(5.0, 8.0)]
    # Word 1.5-3.0 straddles end of clip 0
    words = [w(1.5, 3.0, "stretched")]
    out = remap_words_to_edited(words, clips)
    assert len(out) == 1
    # Word piece in clip 0 goes from 1.5-2.0 → edited 1.5-2.0
    assert out[0].start == 1.5
    assert out[0].end == 2.0


def test_remap_drops_too_short_pieces():
    clips = [Clip(0.0, 2.0)]
    # Word 1.99-2.5 → only 0.01s visible in clip → dropped
    words = [w(1.99, 2.5, "blip")]
    assert remap_words_to_edited(words, clips) == []


# ---------------------------------------------------------------------------
# build_word_pop_ass
# ---------------------------------------------------------------------------

def test_build_ass_contains_header_and_events():
    words = [w(0.0, 0.5, "hi"), w(0.6, 1.0, "world")]
    text = build_word_pop_ass(words, PRESETS["tiktok"], width=1920, height=1080)
    assert "[Script Info]" in text
    assert "[V4+ Styles]" in text
    assert "[Events]" in text
    # Both words present as Dialogue lines
    assert "hi" in text
    assert "world" in text
    assert text.count("Dialogue:") == 2


def test_build_ass_scales_fontsize_with_resolution():
    words = [w(0.0, 0.5, "x")]
    text_1080 = build_word_pop_ass(words, PRESETS["tiktok"], 1920, 1080)
    text_2160 = build_word_pop_ass(words, PRESETS["tiktok"], 3840, 2160)
    # Look for fontsize after "Default,fontname,"
    # Should be different (2x) at 4K
    assert text_1080 != text_2160


def test_build_ass_holds_word_until_next():
    # Gap is 1.2s (0.3 → 1.5) — within max_hold default (1.0s), so word
    # actually does NOT hold all the way; it ends ~1s after its own end.
    words = [w(0.0, 0.3, "hi"), w(1.5, 2.0, "world")]
    text = build_word_pop_ass(
        words, PRESETS["tiktok"], hold_until_next_word=True,
        max_hold_after_word_sec=1.0,
    )
    # With cap=1.0: first word holds until 0.3 + 1.0 = 1.3 sec.
    # NOT until next word's start (1.5). NOT just its own end (0.3).
    assert "0:00:00.30,Default" not in text


def test_subtitle_disappears_after_long_pause():
    """Regression: don't let a word hang on screen for 5+ sec of silence.

    Gap between words is HUGE (10 sec). Without a cap, the first word's
    subtitle would display from 0..10s. With cap=1.0, it should
    disappear ~1 sec after the word's own end.
    """
    words = [w(0.0, 1.0, "first"), w(10.0, 11.0, "second")]
    text = build_word_pop_ass(
        words, PRESETS["tiktok"],
        hold_until_next_word=True,
        max_hold_after_word_sec=1.0,
    )
    # First word should END at 1.0 + 1.0 = 2.0s (NOT 10.0s where next starts)
    # The Dialogue line for "first" should end at 0:00:02.00
    import re
    first_dialogue = next(
        line for line in text.splitlines()
        if line.startswith("Dialogue:") and "first" in line
    )
    # Format: Dialogue: 0,START,END,...
    parts = first_dialogue.split(",", 4)
    end_time = parts[2]
    assert end_time == "0:00:02.00", (
        f"Subtitle for 'first' should end at 2.00s, got {end_time}"
    )


def test_short_gap_still_holds_smoothly():
    """When gap is shorter than the cap, transition is smooth (no flicker)."""
    words = [w(0.0, 0.3, "hi"), w(0.5, 1.0, "there")]
    text = build_word_pop_ass(
        words, PRESETS["tiktok"],
        hold_until_next_word=True,
        max_hold_after_word_sec=1.0,
    )
    # Gap = 0.2s < cap 1.0s → "hi" holds until "there" starts (0.48s)
    first_dialogue = next(
        line for line in text.splitlines()
        if line.startswith("Dialogue:") and "hi" in line
    )
    parts = first_dialogue.split(",", 4)
    end_time = parts[2]
    # 0.5 - 0.02 (small gap before next word) = 0.48 → "0:00:00.48"
    assert end_time == "0:00:00.48"


def test_last_word_doesnt_linger_forever():
    """Last word should disappear after a short tail, not stick around."""
    words = [w(0.0, 1.0, "lonely")]
    text = build_word_pop_ass(
        words, PRESETS["tiktok"],
        hold_until_next_word=True,
        max_hold_after_word_sec=1.0,
    )
    dlg = next(l for l in text.splitlines() if l.startswith("Dialogue:"))
    parts = dlg.split(",", 4)
    end_time = parts[2]
    # Last word: end + cap*0.5 = 1.0 + 0.5 = 1.5
    assert end_time == "0:00:01.50"


def test_build_ass_escapes_curly_braces_in_text():
    words = [w(0.0, 0.5, "weird {brace}")]
    text = build_word_pop_ass(words, PRESETS["tiktok"])
    assert "{brace}" not in text   # should have been escaped
    assert "(brace)" in text       # we replace with parens


def test_animation_override_block_has_balanced_parens():
    """Regression test for the 'eaten closing paren' bug.

    Earlier code did `anim[:-1] + "\\fad…}"` which sliced off the
    closing ')' of the previous \\t(...) tag, producing
    `\\t(120,200,\\fscx100\\fscy100\\fad(0,80)}` — malformed, libass
    silently rendered NOTHING. Subtitle test on the real video
    revealed the bug. This test catches the regression statically.
    """
    import re
    words = [w(0.0, 0.5, "hi")]
    ass_text = build_word_pop_ass(words, PRESETS["tiktok"])
    dialogue = next(
        line for line in ass_text.splitlines() if line.startswith("Dialogue:")
    )
    # Extract the {...} override block at the start of the text field.
    match = re.search(r"\{([^}]+)\}", dialogue)
    assert match is not None, f"No override block found in: {dialogue}"
    body = match.group(1)
    # ( and ) must be balanced — the bug created an unbalanced extra '('.
    assert body.count("(") == body.count(")"), (
        f"Unbalanced parentheses in animation block: {body!r}"
    )
    # Sanity: the expected tags should all be present and closed.
    assert "\\fscx0" in body
    assert "\\t(0," in body         # first \t() opens
    assert "\\fscx100\\fscy100)" in body  # last \t() closes properly
    # Fade is also present for default preset
    assert "\\fad(0," in body


def test_animation_block_works_with_zero_fade():
    """If a style has fade_out_ms=0, the block must still be balanced."""
    from app.animated_subs import SubStyle
    no_fade = SubStyle(
        name="test", fontname="Arial", fontsize=50,
        fade_out_ms=0,
    )
    words = [w(0.0, 0.5, "hi")]
    ass_text = build_word_pop_ass(words, no_fade)
    dialogue = next(l for l in ass_text.splitlines() if l.startswith("Dialogue:"))
    import re
    body = re.search(r"\{([^}]+)\}", dialogue).group(1)
    assert body.count("(") == body.count(")")
    assert "\\fad" not in body


# ---------------------------------------------------------------------------
# write_animated_subs end-to-end
# ---------------------------------------------------------------------------

def test_write_animated_subs_creates_file(tmp_path: Path):
    transcript = TranscriptionResult(
        language="en",
        language_probability=0.99,
        duration=5.0,
        segments=[
            Segment(start=0.0, end=2.5, text="hello world",
                    words=[w(0.0, 1.0, "hello"), w(1.2, 2.5, "world")])
        ],
    )
    out = tmp_path / "subs.ass"
    write_animated_subs(transcript, out, style="tiktok", width=1920, height=1080)
    assert out.exists()
    content = out.read_text(encoding="utf-8")
    assert "hello" in content and "world" in content


def test_write_animated_subs_rejects_unknown_style(tmp_path: Path):
    transcript = TranscriptionResult(
        language="en", language_probability=0.99, duration=1.0, segments=[],
    )
    with pytest.raises(ValueError, match="Unknown style"):
        write_animated_subs(transcript, tmp_path / "out.ass", style="rainbow")


def test_write_animated_subs_remaps_when_clips_provided(tmp_path: Path):
    transcript = TranscriptionResult(
        language="en", language_probability=0.99, duration=10.0,
        segments=[
            Segment(start=6.0, end=7.0, text="future",
                    words=[w(6.0, 7.0, "future")])
        ],
    )
    clips = [Clip(0.0, 2.0), Clip(5.0, 8.0)]
    out = tmp_path / "remapped.ass"
    write_animated_subs(transcript, out, clips=clips, style="tiktok")
    content = out.read_text(encoding="utf-8")
    # Word in source 6.0-7.0 → edited 3.0-4.0 → ASS time 0:00:03.00 → 0:00:04.00
    assert "0:00:03.00" in content
