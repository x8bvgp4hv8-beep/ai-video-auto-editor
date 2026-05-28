"""Export the transcript as SubRip (.srt) subtitles.

Two outputs are produced:
    foo.source.srt — times match the ORIGINAL video (untouched).
    foo.srt        — times match the EDITED timeline (skips cut-out regions,
                     uses the keep-clip layout produced by editor.py).

Why two:
    Source-aligned is what you want if you ever publish the raw video.
    Edited-aligned is what you want if you publish the rough-cut FCPXML
    (the times in the SRT line up with the cut video).

Splitting strategy:
    Whisper segments can be 15-20 seconds long — too much for readable
    subtitles. We split each segment into chunks of `max_duration` /
    `max_chars` using word-level timestamps as break points.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

from .editor import Clip
from .transcriber import Segment, TranscriptionResult, Word


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

@dataclass
class SrtEntry:
    """One subtitle block. `index` is 1-based per SRT convention."""
    index: int
    start: float       # seconds
    end: float         # seconds
    text: str          # already wrapped; may contain "\n" for 2-line subs


# ---------------------------------------------------------------------------
# Time formatting
# ---------------------------------------------------------------------------

def format_srt_time(t: float) -> str:
    """Convert seconds → 'HH:MM:SS,mmm' (SRT spec uses comma for ms)."""
    if t < 0:
        t = 0.0
    total_ms = int(round(t * 1000))
    hours, rem = divmod(total_ms, 3600 * 1000)
    minutes, rem = divmod(rem, 60 * 1000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


# ---------------------------------------------------------------------------
# Building entries from Whisper segments
# ---------------------------------------------------------------------------

def _wrap_two_lines(text: str, max_chars_per_line: int = 42) -> str:
    """Soft-wrap to at most 2 lines, breaking on word boundaries.

    42 chars/line is the YouTube/Netflix convention. Longer than that
    starts truncating on phones.
    """
    text = text.strip()
    if len(text) <= max_chars_per_line:
        return text
    words = text.split()
    line1: List[str] = []
    line2: List[str] = []
    length = 0
    for w in words:
        if length + len(w) + (1 if line1 else 0) <= max_chars_per_line:
            line1.append(w)
            length += len(w) + (1 if length else 0)
        else:
            line2.append(w)
    return " ".join(line1) + "\n" + " ".join(line2)


def split_segment_into_entries(
    seg: Segment,
    starting_index: int,
    max_chars: int = 80,
    max_duration: float = 6.0,
) -> List[SrtEntry]:
    """Split one Whisper segment into reader-friendly subtitle entries.

    If the segment is already short enough, returns a single entry.
    Long segments are broken at word boundaries; if no word-level
    timestamps exist (shouldn't happen with our pipeline), emits the
    whole segment as-is.
    """
    text = seg.text.strip()
    duration = seg.end - seg.start
    if len(text) <= max_chars and duration <= max_duration:
        return [SrtEntry(
            index=starting_index,
            start=seg.start,
            end=seg.end,
            text=_wrap_two_lines(text),
        )]

    # Fallback if word-level timestamps missing
    if not seg.words:
        return [SrtEntry(
            index=starting_index,
            start=seg.start,
            end=seg.end,
            text=_wrap_two_lines(text),
        )]

    entries: List[SrtEntry] = []
    idx = starting_index
    chunk: List[Word] = []
    chunk_chars = 0
    chunk_start: Optional[float] = None

    def flush() -> None:
        nonlocal idx, chunk, chunk_chars, chunk_start
        if not chunk:
            return
        body = " ".join(w.text for w in chunk).strip()
        entries.append(SrtEntry(
            index=idx,
            start=chunk[0].start if chunk_start is None else chunk_start,
            end=chunk[-1].end,
            text=_wrap_two_lines(body),
        ))
        idx += 1
        chunk = []
        chunk_chars = 0
        chunk_start = None

    for w in seg.words:
        w_len = len(w.text) + (1 if chunk else 0)
        if chunk and (
            chunk_chars + w_len > max_chars
            or (w.end - chunk[0].start) > max_duration
        ):
            flush()
        if not chunk:
            chunk_start = w.start
        chunk.append(w)
        chunk_chars += w_len

    flush()
    return entries


def build_entries(
    segments: Sequence[Segment],
    max_chars: int = 80,
    max_duration: float = 6.0,
) -> List[SrtEntry]:
    """Build subtitle entries from a list of transcript segments."""
    entries: List[SrtEntry] = []
    idx = 1
    for seg in segments:
        chunks = split_segment_into_entries(
            seg, starting_index=idx,
            max_chars=max_chars, max_duration=max_duration,
        )
        entries.extend(chunks)
        idx += len(chunks)
    return entries


# ---------------------------------------------------------------------------
# Remap source-aligned entries onto the edited timeline
# ---------------------------------------------------------------------------

def remap_entries_to_edited(
    entries: Sequence[SrtEntry],
    clips: Sequence[Clip],
) -> List[SrtEntry]:
    """Translate source-time entries to edited-timeline times.

    Strategy: for each entry, find the keep-clip(s) it overlaps with.
    - Fully inside one clip → shift by that clip's offset.
    - Partially overlapping a clip → clip the entry to the clip's bounds.
    - Wholly inside a removed region → drop the entry.
    - Crossing a cut → emit one entry per overlapping clip (keeps text
      visible whenever the underlying frame is visible).

    Returns a new list with consecutive 1-based `index` values.
    """
    # Pre-compute each clip's offset on the edited timeline.
    offsets: List[float] = []
    cum = 0.0
    for c in clips:
        offsets.append(cum)
        cum += c.duration

    out: List[SrtEntry] = []
    new_idx = 1
    for e in entries:
        for clip, clip_offset in zip(clips, offsets):
            overlap_start = max(e.start, clip.source_start)
            overlap_end = min(e.end, clip.source_end)
            if overlap_end <= overlap_start:
                continue
            mapped_start = clip_offset + (overlap_start - clip.source_start)
            mapped_end = clip_offset + (overlap_end - clip.source_start)
            if mapped_end - mapped_start < 0.10:
                # Too tiny to be useful — skip
                continue
            out.append(SrtEntry(
                index=new_idx,
                start=mapped_start,
                end=mapped_end,
                text=e.text,
            ))
            new_idx += 1
    return out


# ---------------------------------------------------------------------------
# Render / write
# ---------------------------------------------------------------------------

def render_srt(entries: Sequence[SrtEntry]) -> str:
    """Serialize entries to a single SRT string.

    Uses `\\r\\n` line endings — the most compatible variant for
    Windows-era players. Modern players accept `\\n` too.
    """
    lines: List[str] = []
    for e in entries:
        lines.append(str(e.index))
        lines.append(f"{format_srt_time(e.start)} --> {format_srt_time(e.end)}")
        lines.append(e.text)
        lines.append("")  # blank line between entries
    return "\r\n".join(lines)


def write_srt(entries: Sequence[SrtEntry], path: Path) -> None:
    """Write SRT to disk in UTF-8."""
    path.write_text(render_srt(entries), encoding="utf-8")


# ---------------------------------------------------------------------------
# High-level convenience
# ---------------------------------------------------------------------------

def export_source_srt(
    transcript: TranscriptionResult,
    output_path: Path,
    max_chars: int = 80,
    max_duration: float = 6.0,
) -> int:
    """Write a SRT with times aligned to the SOURCE video. Returns entry count."""
    entries = build_entries(
        transcript.segments,
        max_chars=max_chars, max_duration=max_duration,
    )
    write_srt(entries, output_path)
    return len(entries)


def export_edited_srt(
    transcript: TranscriptionResult,
    clips: Sequence[Clip],
    output_path: Path,
    max_chars: int = 80,
    max_duration: float = 6.0,
) -> int:
    """Write a SRT with times aligned to the EDITED timeline."""
    source_entries = build_entries(
        transcript.segments,
        max_chars=max_chars, max_duration=max_duration,
    )
    edited = remap_entries_to_edited(source_entries, clips)
    write_srt(edited, output_path)
    return len(edited)
