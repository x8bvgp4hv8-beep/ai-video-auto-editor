"""Generate animated subtitles in ASS (Advanced SubStation Alpha) format.

Whisper gives us per-word start/end times. ASS lets us animate those
words individually (scale-pop, fade, color shift, slide…). FFmpeg can
burn an ASS file into video with one command:

    ffmpeg -i in.mp4 -vf "ass=subs.ass" out.mp4

WHY ASS and not srt / drawtext / MoviePy:
    - SRT has no animation at all.
    - FFmpeg's drawtext filter is verbose and animations are clumsy.
    - MoviePy is slow and a heavy dependency.
    - ASS is the industry standard for animated/karaoke subtitles —
      anime fansubs, professional TikTok templates, all use it.

How animation works in ASS:
    Between { } you put override tags. \t(t1,t2,tags) animates the
    given tags between times t1 and t2 (in ms relative to the event
    start). So a "pop-in" on entry is:
        {\fscx0\fscy0\t(0,150,\fscx110\fscy110)\t(150,250,\fscx100\fscy100)}word
    -- scales from 0 to 110% over 150ms (overshoot for bounce), then
    settles to 100% over the next 100ms.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

from .editor import Clip
from .transcriber import TranscriptionResult, Word


# ---------------------------------------------------------------------------
# Style presets
# ---------------------------------------------------------------------------

@dataclass
class SubStyle:
    """One ASS-style preset.

    Colors are BGR-hex (NOT RGB) because that's what ASS uses.
    `&H00BBGGRR` — the 00 is alpha (00 = opaque).
    """
    name: str = "tiktok"
    fontname: str = "Arial Black"
    fontsize: int = 90               # for 1080p; we'll scale by resolution
    primary_color: str = "FFFFFF"    # white text
    outline_color: str = "000000"    # black stroke
    shadow_color: str = "000000"
    outline_width: float = 5.0
    shadow_depth: float = 2.0
    bold: bool = True
    margin_v: int = 180              # px from bottom (1080p reference)
    # Animation tags applied to every word. Keep simple here; the
    # generator inserts them between { }.
    word_anim_in_ms: int = 120       # entry pop duration
    overshoot_pct: int = 112         # scale up briefly past 100% for bounce
    fade_out_ms: int = 80            # gentle fade-out


# Three built-in presets. More can be added by users.
#
# Font choice notes:
#   - "Helvetica" + Bold=1 is the SAFEST default on macOS — it ships
#     with every Mac out of the box (in /System/Library/Fonts/) AND
#     covers the Cyrillic block.
#   - "Arial Black" looks nicer but is ONLY present on Macs with
#     Microsoft Office installed. libass silently fails to render
#     when the font is missing.
#   - For Russian/English mixed content, Helvetica handles both
#     scripts without needing a fallback chain.
PRESETS: dict[str, SubStyle] = {
    "tiktok": SubStyle(
        name="tiktok",
        fontname="Helvetica",
        fontsize=90,
        primary_color="FFFFFF",
        outline_color="000000",
        outline_width=5.0,
        bold=True,
        margin_v=180,
        overshoot_pct=115,
    ),
    "neon": SubStyle(
        name="neon",
        fontname="Helvetica",
        fontsize=85,
        primary_color="00FFFF",     # yellow text (BGR encoding)
        outline_color="800080",     # purple stroke
        outline_width=4.0,
        bold=True,
        margin_v=200,
        overshoot_pct=110,
    ),
    "minimal": SubStyle(
        name="minimal",
        fontname="Helvetica",
        fontsize=60,
        primary_color="FFFFFF",
        outline_color="000000",
        outline_width=2.0,
        bold=False,
        margin_v=140,
        word_anim_in_ms=60,
        overshoot_pct=104,
        fade_out_ms=50,
    ),
}


# ---------------------------------------------------------------------------
# Time formatting
# ---------------------------------------------------------------------------

def format_ass_time(t: float) -> str:
    """ASS uses H:MM:SS.cc (centiseconds, NOT milliseconds)."""
    if t < 0:
        t = 0.0
    total_cs = int(round(t * 100))
    hours, rem = divmod(total_cs, 3600 * 100)
    minutes, rem = divmod(rem, 60 * 100)
    seconds, centiseconds = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{centiseconds:02d}"


# ---------------------------------------------------------------------------
# Word remap to edited timeline
# ---------------------------------------------------------------------------

def remap_words_to_edited(
    words: Sequence[Word],
    clips: Sequence[Clip],
) -> List[Word]:
    """Translate source-time words to edited-timeline times.

    Word fully inside a kept clip → shifted by that clip's offset.
    Word inside a removed region → dropped.
    Word straddling a cut → truncated to the clip-overlap.
    """
    offsets: List[float] = []
    cum = 0.0
    for c in clips:
        offsets.append(cum)
        cum += c.duration

    out: List[Word] = []
    for w in words:
        for clip, offset in zip(clips, offsets):
            overlap_start = max(w.start, clip.source_start)
            overlap_end = min(w.end, clip.source_end)
            if overlap_end <= overlap_start:
                continue
            new_start = offset + (overlap_start - clip.source_start)
            new_end = offset + (overlap_end - clip.source_start)
            # Skip if word piece is too short to be visible (< 50ms)
            if new_end - new_start < 0.05:
                continue
            out.append(Word(
                start=new_start,
                end=new_end,
                text=w.text,
                confidence=w.confidence,
            ))
            break  # word goes into the first clip that contains its start
    return out


# ---------------------------------------------------------------------------
# ASS file building
# ---------------------------------------------------------------------------

def _build_header(style: SubStyle, width: int, height: int) -> str:
    """ASS file header — script info + style definition.

    We scale fontsize and margin_v by height/1080 so the style looks
    consistent across resolutions.
    """
    scale = height / 1080.0
    fontsize = max(20, int(style.fontsize * scale))
    margin_v = max(40, int(style.margin_v * scale))
    outline_w = max(1.0, style.outline_width * scale)
    shadow_d = max(0.0, style.shadow_depth * scale)
    bold = -1 if style.bold else 0

    return (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n"
        "YCbCr Matrix: TV.709\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{style.fontname},{fontsize},"
        f"&H00{style.primary_color}&,&H000000FF&,"
        f"&H00{style.outline_color}&,&H00{style.shadow_color}&,"
        f"{bold},0,0,0,100,100,0,0,1,{outline_w:.1f},{shadow_d:.1f},2,80,80,{margin_v},1\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
        "Effect, Text\n"
    )


def _build_word_event(word: Word, style: SubStyle) -> str:
    """One Dialogue line with pop-in animation for a single word.

    Animation timeline (relative to event start, in ms):
        0   → scale 0%   (invisible, queued to pop)
        pop_to            → overshoot_pct (e.g. 115%) — the "bounce"
        settle_to         → back to 100% — settles
        end - fade_out_ms → start fading out

    Final override block looks like::

        {\\fscx0\\fscy0\\t(0,120,\\fscx115\\fscy115)\\t(120,200,\\fscx100\\fscy100)\\fad(0,80)}

    We build it from a list of tag strings rather than concatenating
    f-strings — earlier code did ``anim[:-1] + "\\fad…}"`` which
    accidentally ate the closing ``)`` of the previous ``\\t()`` and
    silently broke libass rendering. Lesson: never slice off the
    *last char* and assume it's the brace you meant.
    """
    start = format_ass_time(word.start)
    end = format_ass_time(word.end)

    pop_to = style.word_anim_in_ms
    settle_to = pop_to + 80
    # Escape any stray braces from the transcript text (Whisper rarely
    # produces them but defensive code costs nothing).
    text = word.text.replace("{", "(").replace("}", ")")

    tags: List[str] = [
        "\\fscx0\\fscy0",
        f"\\t(0,{pop_to},\\fscx{style.overshoot_pct}\\fscy{style.overshoot_pct})",
        f"\\t({pop_to},{settle_to},\\fscx100\\fscy100)",
    ]
    if style.fade_out_ms > 0:
        tags.append(f"\\fad(0,{style.fade_out_ms})")

    anim = "{" + "".join(tags) + "}"
    return f"Dialogue: 0,{start},{end},Default,,0,0,0,,{anim}{text}"


def build_word_pop_ass(
    words: Sequence[Word],
    style: SubStyle,
    width: int = 1920,
    height: int = 1080,
    hold_until_next_word: bool = True,
    max_hold_after_word_sec: float = 1.0,
) -> str:
    """Generate an ASS file showing one word at a time with pop animation.

    Args:
        words: flat list of words (use TranscriptionResult.all_words()).
        style: visual preset.
        width, height: video resolution — used for scaling and PlayRes.
        hold_until_next_word: if True, each word stays on screen until
            the next word starts. If False, word disappears at its own
            end-time (looks staccato; only useful for very dense speech).
        max_hold_after_word_sec: maximum time the subtitle is allowed
            to linger after the word actually ends. Prevents a word from
            hanging on screen during a long pause to the next word.
            1.0 second is the sweet spot — short pauses stay smooth,
            long silences clear the screen.
    """
    parts = [_build_header(style, width, height)]
    n = len(words)
    for i, w in enumerate(words):
        if hold_until_next_word and i + 1 < n:
            # Hold until next word — but cap so we don't stick on screen
            # through a 5-second silence.
            next_start = words[i + 1].start - 0.02
            capped_end = w.end + max_hold_after_word_sec
            extended_end = max(w.end, min(next_start, capped_end))
            display_word = Word(
                start=w.start, end=extended_end,
                text=w.text, confidence=w.confidence,
            )
        elif hold_until_next_word and i + 1 == n:
            # Last word — short tail then disappear (half the cap).
            display_word = Word(
                start=w.start,
                end=w.end + max_hold_after_word_sec * 0.5,
                text=w.text, confidence=w.confidence,
            )
        else:
            display_word = w
        parts.append(_build_word_event(display_word, style))
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# High-level convenience
# ---------------------------------------------------------------------------

def write_animated_subs(
    transcript: TranscriptionResult,
    output_path: Path,
    style: str = "tiktok",
    width: int = 1920,
    height: int = 1080,
    clips: Optional[Sequence[Clip]] = None,
) -> Path:
    """Write an animated ASS file for the (optionally edited) transcript.

    Args:
        transcript: source transcript from app.transcriber.
        output_path: where to write the .ass file.
        style: preset name from PRESETS.
        width, height: video resolution.
        clips: if provided, words are remapped to the edited timeline;
            otherwise the ASS aligns with the original source video.
    """
    if style not in PRESETS:
        raise ValueError(
            f"Unknown style {style!r}. Available: {list(PRESETS)}"
        )
    preset = PRESETS[style]

    words = transcript.all_words()
    if clips is not None:
        words = remap_words_to_edited(words, clips)

    ass_text = build_word_pop_ass(words, preset, width=width, height=height)
    output_path.write_text(ass_text, encoding="utf-8")
    return output_path
