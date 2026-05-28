"""Build the edit-decision list (EDL) from a transcript.

Pipeline inside this module:

    transcript ──▶ detect_pauses     ┐
              └──▶ detect_fillers   ─┴──▶ merge_removals ─▶ build_keep_clips ─▶ EditDecisionList

This module is PURE PYTHON — no FFmpeg, no Whisper imports. That makes
it trivially unit-testable with synthetic word lists.

Design contract:
    All times are floats in seconds, in the SOURCE timeline (the
    original video's clock). The exporter is responsible for converting
    these to FCPXML rational time.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Iterable, List, Optional, Sequence

from .silence import SilenceInterval
from .transcriber import TranscriptionResult, Word


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class RemovalDecision:
    """An interval (seconds) we want to cut out of the source."""
    start: float
    end: float
    reason: str          # "pause" | "filler:um" | "llm:repetition" | ...

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Clip:
    """A keep-segment that survives onto the final timeline."""
    source_start: float
    source_end: float

    @property
    def duration(self) -> float:
        return self.source_end - self.source_start


@dataclass
class EditDecisionList:
    """Everything the exporter needs to render a timeline."""
    source_path: str
    source_duration: float
    frame_rate: float
    removals: List[RemovalDecision] = field(default_factory=list)
    clips: List[Clip] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @property
    def total_kept(self) -> float:
        return sum(c.duration for c in self.clips)

    @property
    def total_removed(self) -> float:
        return self.source_duration - self.total_kept


# ---------------------------------------------------------------------------
# Pause detection
# ---------------------------------------------------------------------------

def detect_pauses(
    words: Sequence[Word],
    threshold_sec: float,
    cut_padding_sec: float = 0.0,
) -> List[RemovalDecision]:
    """LEGACY: pause detection from Whisper word-gaps.

    Kept for backward compat / unit tests. In production prefer
    `detect_pauses_from_silences` because Whisper word timestamps
    drift hundreds of milliseconds — actual audio silence is the
    ground truth.
    """
    out: List[RemovalDecision] = []
    for i in range(len(words) - 1):
        gap_start = words[i].end + cut_padding_sec
        gap_end = words[i + 1].start - cut_padding_sec
        gap = gap_end - gap_start
        if gap >= threshold_sec:
            out.append(RemovalDecision(
                start=gap_start,
                end=gap_end,
                reason="pause",
            ))
    return out


def detect_pauses_from_silences(
    silences: Sequence[SilenceInterval],
    threshold_sec: float,
    cut_padding_sec: float = 0.0,
    source_duration: Optional[float] = None,
    trim_head_tail: bool = True,
) -> List[RemovalDecision]:
    """Convert raw audio silences into RemovalDecision pauses.

    Args:
        silences: from `app.silence.detect_silences`.
        threshold_sec: only silences >= this duration become removals.
        cut_padding_sec: keep this many seconds on each side of the
            silence so we don't chop consonants. Acts on the CUT, not
            on the silence itself.
        source_duration: total media duration (used only when
            `trim_head_tail=True`).
        trim_head_tail: if True, head silence (before first speech) and
            tail silence (after last speech) are also removed —
            otherwise the final cut starts with awkward dead air.

    Example:
        silences = [SilenceInterval(0, 4.9), SilenceInterval(11.0, 11.6)]
        threshold_sec = 0.5
        -> [
              RemovalDecision(0, 4.82, "head"),       # head trim with padding
              RemovalDecision(11.08, 11.52, "pause"), # mid pause with padding
           ]
    """
    out: List[RemovalDecision] = []
    n = len(silences)
    for i, s in enumerate(silences):
        if s.duration < threshold_sec:
            continue

        is_head = trim_head_tail and i == 0 and s.start <= 0.05
        is_tail = (
            trim_head_tail
            and source_duration is not None
            and s.end >= source_duration - 0.05
        )

        # Don't pad head/tail trims at the absolute boundary — there's
        # nothing to protect there.
        pad_start = 0.0 if is_head else cut_padding_sec
        pad_end = 0.0 if is_tail else cut_padding_sec

        cut_start = s.start + pad_start
        cut_end = s.end - pad_end
        if cut_end <= cut_start:
            continue

        if is_head:
            reason = "head"
        elif is_tail:
            reason = "tail"
        else:
            reason = "pause"

        out.append(RemovalDecision(
            start=cut_start,
            end=cut_end,
            reason=reason,
        ))
    return out


# ---------------------------------------------------------------------------
# Filler-word detection
# ---------------------------------------------------------------------------

# Regex that strips punctuation but preserves Cyrillic/Latin letters/digits.
# `\w` in Python already matches Cyrillic when UNICODE is on (it is, by
# default in Python 3), so this is mostly for safety vs hyphens etc.
_PUNCT_RE = re.compile(r"[^\w'-]", flags=re.UNICODE)


def _normalize_token(token: str) -> str:
    """Lowercase + strip punctuation from ONE word."""
    return _PUNCT_RE.sub("", token).lower()


def _normalize_filler(phrase: str) -> str:
    """Normalize a filler entry token-by-token so spaces survive.

    Without this, ``"you know"`` would be stripped to ``"youknow"`` and
    we'd never match it as a multi-word phrase.
    """
    parts = phrase.split()
    return " ".join(_normalize_token(p) for p in parts if p)


def detect_fillers(
    words: Sequence[Word],
    filler_list: Iterable[str],
) -> List[RemovalDecision]:
    """Find occurrences of filler words/phrases.

    Handles:
      - single-word fillers ("ну", "um")
      - multi-word fillers  ("you know", "это самое")

    Multi-word matches take precedence: if "you know" matches, we don't
    also fire a single-word "you" match.
    """
    normalized = [_normalize_filler(f) for f in filler_list if f and f.strip()]
    singles = {f for f in normalized if " " not in f and f}
    multis = sorted({f for f in normalized if " " in f}, key=len, reverse=True)

    out: List[RemovalDecision] = []
    n = len(words)
    i = 0
    while i < n:
        # --- try multi-word fillers first (greedy, longest first) ----------
        matched = False
        for phrase in multis:
            parts = phrase.split()
            k = len(parts)
            if i + k > n:
                continue
            window = " ".join(_normalize_token(words[i + j].text) for j in range(k))
            if window == phrase:
                out.append(RemovalDecision(
                    start=words[i].start,
                    end=words[i + k - 1].end,
                    reason=f"filler:{phrase}",
                ))
                i += k
                matched = True
                break
        if matched:
            continue

        # --- single-word filler --------------------------------------------
        token = _normalize_token(words[i].text)
        if token and token in singles:
            out.append(RemovalDecision(
                start=words[i].start,
                end=words[i].end,
                reason=f"filler:{token}",
            ))
        i += 1
    return out


# ---------------------------------------------------------------------------
# Quality v2: snap filler cuts to nearest silence boundary
# ---------------------------------------------------------------------------

def snap_fillers_to_silence(
    removals: Sequence[RemovalDecision],
    silences: Sequence[SilenceInterval],
    snap_window_sec: float = 0.25,
) -> List[RemovalDecision]:
    """Extend filler cuts to absorb adjacent silences for click-free edits.

    For each removal whose reason starts with "filler:", look up to
    `snap_window_sec` on either side. If a silence boundary is within
    that window, extend the cut to consume the whole silence — so the
    NLE splice point lands inside a tiny gap of true silence instead
    of a Whisper-jittery word boundary.

    Non-filler removals (pause/head/tail/llm:*) pass through unchanged
    — pauses already are silence by construction; head/tail are at the
    extremes; LLM cuts deserve their own snapping logic later.

    Args:
        removals: any list of RemovalDecision (mixed reasons OK).
        silences: ALL silences from FFmpeg (not just pause-sized ones).
        snap_window_sec: how far around each filler edge to look.

    Returns:
        New list with filler reasons suffixed with "+snap" when the
        boundary actually moved.
    """
    if snap_window_sec <= 0 or not silences:
        return list(removals)

    out: List[RemovalDecision] = []
    for r in removals:
        if not r.reason.startswith("filler:"):
            out.append(r)
            continue

        new_start = r.start
        new_end = r.end

        # Left edge: silence ending near r.start → extend back to its start.
        # Right edge: silence starting near r.end → extend forward to its end.
        # A silence that straddles a boundary qualifies on both ends.
        for s in silences:
            if abs(s.end - r.start) <= snap_window_sec:
                new_start = min(new_start, s.start)
            if abs(s.start - r.end) <= snap_window_sec:
                new_end = max(new_end, s.end)

        moved = (new_start != r.start) or (new_end != r.end)
        out.append(RemovalDecision(
            start=new_start,
            end=new_end,
            reason=r.reason + "+snap" if moved else r.reason,
        ))
    return out


# ---------------------------------------------------------------------------
# Merge + invert
# ---------------------------------------------------------------------------

def merge_removals(
    removals: Sequence[RemovalDecision],
    bridge_gap_sec: float = 0.05,
) -> List[RemovalDecision]:
    """Sort & merge overlapping or near-touching removals.

    Two removals that touch within `bridge_gap_sec` become one cut.
    This avoids leaving 30 ms slivers between adjacent fillers/pauses.
    """
    if not removals:
        return []
    ordered = sorted(removals, key=lambda r: r.start)
    merged: List[RemovalDecision] = [ordered[0]]
    for r in ordered[1:]:
        last = merged[-1]
        if r.start <= last.end + bridge_gap_sec:
            merged[-1] = RemovalDecision(
                start=last.start,
                end=max(last.end, r.end),
                reason=(
                    last.reason
                    if last.reason == r.reason
                    else f"{last.reason}+{r.reason}"
                ),
            )
        else:
            merged.append(r)
    return merged


def build_keep_clips(
    total_duration: float,
    removals: Sequence[RemovalDecision],
    min_clip_sec: float = 0.05,
) -> List[Clip]:
    """Invert a list of removals into the keep-clips that remain.

    Edge cases:
      - clip below `min_clip_sec` is dropped (avoids zero-frame clips
        that crash some NLEs).
      - removals starting before 0 or ending after total_duration are
        clamped.
    """
    cursor = 0.0
    clips: List[Clip] = []
    for r in removals:
        rs = max(0.0, r.start)
        re_ = min(total_duration, r.end)
        if rs > cursor:
            clips.append(Clip(source_start=cursor, source_end=rs))
        cursor = max(cursor, re_)
    if cursor < total_duration:
        clips.append(Clip(source_start=cursor, source_end=total_duration))
    return [c for c in clips if c.duration >= min_clip_sec]


# ---------------------------------------------------------------------------
# Top-level convenience
# ---------------------------------------------------------------------------

def build_edl(
    transcript: TranscriptionResult,
    source_path: str,
    pause_threshold_sec: float,
    cut_padding_sec: float,
    filler_words: Iterable[str],
    frame_rate: float,
    silences: Optional[Sequence[SilenceInterval]] = None,
    source_duration: Optional[float] = None,
    merge_bridge_gap_sec: float = 0.15,
    min_clip_sec: float = 0.25,
    filler_snap_window_sec: float = 0.25,
) -> EditDecisionList:
    """Run the full Stage-1 editing logic and return the EDL.

    If `silences` is provided, pauses are detected from the audio
    waveform (ground truth). Otherwise we fall back to Whisper
    word-gap detection (less accurate, kept for backward compat).
    """
    words = transcript.all_words()
    duration = source_duration if source_duration is not None else transcript.duration

    if silences is not None:
        pauses = detect_pauses_from_silences(
            silences,
            threshold_sec=pause_threshold_sec,
            cut_padding_sec=cut_padding_sec,
            source_duration=duration,
            trim_head_tail=True,
        )
    else:
        pauses = detect_pauses(
            words,
            threshold_sec=pause_threshold_sec,
            cut_padding_sec=cut_padding_sec,
        )
    fillers = detect_fillers(words, filler_words)

    # Quality v2: snap filler cuts to nearby silence boundaries so the
    # splice point lands in a quiet zone, not mid-syllable.
    if silences is not None and filler_snap_window_sec > 0:
        fillers = snap_fillers_to_silence(
            fillers,
            silences,
            snap_window_sec=filler_snap_window_sec,
        )

    removals = merge_removals(
        pauses + fillers,
        bridge_gap_sec=merge_bridge_gap_sec,
    )
    clips = build_keep_clips(
        total_duration=duration,
        removals=removals,
        min_clip_sec=min_clip_sec,
    )

    return EditDecisionList(
        source_path=source_path,
        source_duration=duration,
        frame_rate=frame_rate,
        removals=removals,
        clips=clips,
    )
