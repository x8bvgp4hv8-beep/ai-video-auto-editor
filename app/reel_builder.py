"""Multi-video reel builder.

Given a bag of short clips, produce ONE polished short-form video that
strings together the best moments from each, with optional animated
subtitles. The pipeline is:

    each source.mp4 ─┬─▶ extract_audio
                    ├─▶ transcribe (faster-whisper)
                    ├─▶ detect_silences + build_edl (cuts pauses/fillers)
                    └─▶ extract_highlights (LLM)
                                │
                                ▼
                Collect ALL highlights from all sources
                                │
                                ▼
                select_clips_for_reel  → ReelPlan
                                │
                                ▼
                render_reel:
                  - re-encode each ReelClip
                  - concat into one MP4
                  - (optional) burn animated subs with shifted timestamps
                                │
                                ▼
                            best_reel.mp4

Subtitle remapping is the subtle bit: each source has its own word-time
clock. When we splice clip A (originally at source[10s..18s] in v1) onto
position 0..8s in the final reel, every word inside that range needs
its timestamp shifted by `-10s` (its source_start). We do that at ASS
generation time.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

from .animated_subs import PRESETS as ANIM_SUB_PRESETS, build_word_pop_ass
from .clip_extractor import Highlight, extract_highlights, edl_for_highlight
from .editor import Clip, EditDecisionList, build_edl
from .renderer import (
    QUALITY_PRESETS,
    burn_subtitles,
    build_clip_cmd,
    build_concat_cmd,
)
from .silence import detect_silences
from .transcriber import TranscriptionResult, Word, transcribe
from .utils import FFmpegError, check_ffmpeg_available, extract_audio, get_media_duration

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class SourceVideo:
    """One uploaded video after the per-source pipeline has run."""
    path: Path
    transcript: TranscriptionResult
    edl: EditDecisionList
    highlights: List[Highlight] = field(default_factory=list)


@dataclass
class ReelClip:
    """One clip chosen for inclusion in the final reel.

    `source_start`/`source_end` refer to the ORIGINAL video's timeline.
    The `words` list is filtered to only those words whose times fall
    inside that range, with their original timestamps preserved (the
    final ASS file shifts them to the reel timeline).
    """
    source_path: Path
    source_start: float
    source_end: float
    title: str
    reason: str
    confidence: float
    words: List[Word] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.source_end - self.source_start


@dataclass
class ReelPlan:
    """The full plan for assembling the final reel."""
    clips: List[ReelClip]

    @property
    def total_duration(self) -> float:
        return sum(c.duration for c in self.clips)


# ---------------------------------------------------------------------------
# Per-source processing
# ---------------------------------------------------------------------------

ProgressCallback = Callable[[int, int, str], None]
"""Signature: (current_index, total, status_message)"""


def process_one_source(
    video_path: Path,
    work_dir: Path,
    pause_threshold_sec: float,
    silence_threshold_db: float,
    silence_min_duration_sec: float,
    cut_padding_sec: float,
    filler_words: Sequence[str],
    frame_rate: float,
    whisper_model: str,
    whisper_language: Optional[str],
    whisper_device: str,
    whisper_compute_type: str,
    merge_bridge_gap_sec: float,
    min_clip_sec: float,
    filler_snap_window_sec: float,
    analyzer=None,
    highlights_per_source: int = 3,
    highlight_min_dur: float = 8.0,
    highlight_max_dur: float = 30.0,
) -> SourceVideo:
    """Run the full single-video pipeline on one input.

    Returns a `SourceVideo` carrying transcript, EDL (with pauses/fillers
    removed), and highlights. If the source is mostly non-speech (sports
    footage, landscape, music videos…), we DETECT THAT and skip
    silence-based trimming — silences in non-speech video are content,
    not dead air.
    """
    check_ffmpeg_available()
    wav = work_dir / (video_path.stem + ".wav")
    if not wav.exists():
        extract_audio(video_path, wav)

    transcript = transcribe(
        audio_path=wav,
        model_size=whisper_model,
        language=whisper_language,
        device=whisper_device,
        compute_type=whisper_compute_type,
        progress_print=False,
    )

    source_duration = get_media_duration(video_path)

    # ---- Non-speech detection ------------------------------------------
    # Count actual recognized speech: sum of segment durations.
    # If less than 15% of the clip is speech, this is non-speech footage
    # (tennis match, landscape, ambient). Skip silence-trim: the
    # "silences" ARE the content.
    speech_duration = sum(
        max(0.0, s.end - s.start) for s in transcript.segments
    )
    speech_ratio = speech_duration / source_duration if source_duration > 0 else 0.0
    is_mostly_silent = speech_ratio < 0.15

    if is_mostly_silent:
        log.info(
            "Source %s has only %.0f%% speech — skipping silence-trim, "
            "using full video as one clip.",
            video_path.name, speech_ratio * 100,
        )
        edl = EditDecisionList(
            source_path=str(video_path),
            source_duration=source_duration,
            frame_rate=frame_rate,
            removals=[],
            clips=[Clip(source_start=0.0, source_end=source_duration)],
        )
    else:
        silences = detect_silences(
            audio_path=wav,
            min_duration_sec=silence_min_duration_sec,
            threshold_db=silence_threshold_db,
        )
        edl = build_edl(
            transcript=transcript,
            source_path=str(video_path),
            pause_threshold_sec=pause_threshold_sec,
            cut_padding_sec=cut_padding_sec,
            filler_words=filler_words,
            frame_rate=frame_rate,
            silences=silences,
            source_duration=source_duration,
            merge_bridge_gap_sec=merge_bridge_gap_sec,
            min_clip_sec=min_clip_sec,
            filler_snap_window_sec=filler_snap_window_sec,
        )

    highlights: List[Highlight] = []
    if analyzer is not None:
        try:
            highlights = extract_highlights(
                transcript=transcript,
                analyzer=analyzer,
                target_count=highlights_per_source,
                min_duration_sec=highlight_min_dur,
                max_duration_sec=highlight_max_dur,
            )
        except Exception as e:
            log.warning("Highlights failed for %s: %s", video_path.name, e)

    return SourceVideo(
        path=video_path,
        transcript=transcript,
        edl=edl,
        highlights=highlights,
    )


# ---------------------------------------------------------------------------
# Clip selection
# ---------------------------------------------------------------------------

def _words_in_range(
    words: Sequence[Word], start: float, end: float,
) -> List[Word]:
    """Return words whose timestamps lie inside [start, end]."""
    return [
        w for w in words
        if w.start >= start and w.end <= end
    ]


def _highlight_to_reel_clip(
    source: SourceVideo, h: Highlight,
) -> ReelClip:
    """Convert a Highlight + its source into a ReelClip.

    The clip's content is what the EDL (already pause-/filler-trimmed)
    leaves inside the highlight range. If a highlight straddles cuts,
    we DON'T try to be clever — we just take its outer envelope from
    the source. The pause cuts will get re-applied at render time.
    """
    # Words within the highlight range, taken from the FULL transcript.
    all_words = source.transcript.all_words()
    clip_words = _words_in_range(all_words, h.start, h.end)
    return ReelClip(
        source_path=source.path,
        source_start=h.start,
        source_end=h.end,
        title=h.title,
        reason=h.reason,
        confidence=h.confidence,
        words=clip_words,
    )


def select_clips_for_reel(
    sources: Sequence[SourceVideo],
    target_duration_sec: float = 60.0,
    ordering: str = "confidence",
    max_per_source: int = 2,
) -> ReelPlan:
    """Pick the best clips from all sources to fit `target_duration_sec`.

    Algorithm:
      1. Gather (source, highlight) pairs from every source.
      2. Cap to `max_per_source` highlights per source so one chatty
         video doesn't dominate.
      3. Sort by confidence descending.
      4. Add clips one by one until total duration meets the target.
      5. Re-order according to `ordering`:
            "confidence"     → best first (TikTok flow)
            "chronological"  → preserves upload order (story flow)

    If no highlights exist (no LLM was used), fall back to using each
    source's whole first kept-clip as a stand-in highlight.
    """
    # Step 1+2: build candidate list with per-source cap.
    candidates: List[Tuple[SourceVideo, Highlight]] = []
    for src in sources:
        hl = src.highlights[:max_per_source]
        if not hl and src.edl.clips:
            # No LLM-found highlights → fallback: pick the LONGEST kept-clip's
            # middle ~20s. The "longest" matters because the first clip is
            # often a tiny opening fragment, especially after silence-trim.
            longest = max(src.edl.clips, key=lambda c: c.duration)
            chunk = min(20.0, longest.duration)
            # Center the chunk inside the longest clip.
            mid = (longest.source_start + longest.source_end) / 2
            start = max(longest.source_start, mid - chunk / 2)
            end = min(longest.source_end, start + chunk)
            # Sanity: if even the longest is < 1s, skip this source.
            if end - start < 1.0:
                log.warning(
                    "Source %s yielded no usable clip (longest only %.2fs) — dropping",
                    src.path.name, longest.duration,
                )
                continue
            hl = [Highlight(
                start=start,
                end=end,
                title=src.path.stem,
                reason="key_insight",
                confidence=0.3,
            )]
        for h in hl:
            candidates.append((src, h))

    if not candidates:
        return ReelPlan(clips=[])

    # Step 3: sort by confidence desc.
    candidates.sort(key=lambda x: x[1].confidence, reverse=True)

    # Step 4: greedy fit to target duration. We prefer CONFIDENCE
    # over precise duration matching — better to overshoot by 50%
    # with strong picks than hit the target with a weak filler clip.
    picked: List[Tuple[SourceVideo, Highlight]] = []
    total = 0.0
    for src, h in candidates:
        dur = h.end - h.start
        if total + dur > target_duration_sec * 1.5 and picked:
            # Hard ceiling at 1.5× target. Below that, we add even
            # if we'd nominally overshoot — confidence trumps length.
            continue
        picked.append((src, h))
        total += dur
        if total >= target_duration_sec:
            break

    # Step 5: optional reordering.
    if ordering == "chronological":
        # Order by source upload order, then by highlight start time.
        source_order = {src.path: i for i, src in enumerate(sources)}
        picked.sort(key=lambda x: (source_order.get(x[0].path, 999), x[1].start))
    # else "confidence" — already in that order

    clips = [_highlight_to_reel_clip(src, h) for src, h in picked]
    return ReelPlan(clips=clips)


# ---------------------------------------------------------------------------
# Subtitle generation for the reel timeline
# ---------------------------------------------------------------------------

def _shift_words_to_reel_timeline(plan: ReelPlan) -> List[Word]:
    """Build a single word list whose timestamps match the FINAL reel.

    Walk through the plan's clips in order. For each clip, take its
    words (which still have ORIGINAL source timestamps) and shift them
    so that clip.source_start maps to the reel cursor.
    """
    out: List[Word] = []
    cursor = 0.0  # reel-timeline seconds elapsed
    for clip in plan.clips:
        for w in clip.words:
            new_start = cursor + (w.start - clip.source_start)
            new_end = cursor + (w.end - clip.source_start)
            if new_end <= new_start:
                continue
            out.append(Word(
                start=new_start,
                end=new_end,
                text=w.text,
                confidence=w.confidence,
            ))
        cursor += clip.duration
    return out


def write_reel_ass(
    plan: ReelPlan,
    output_path: Path,
    style: str = "tiktok",
    width: int = 1920,
    height: int = 1080,
) -> Path:
    """Generate an ASS file aligned to the final reel timeline."""
    preset = ANIM_SUB_PRESETS[style]
    words = _shift_words_to_reel_timeline(plan)
    ass_text = build_word_pop_ass(words, preset, width=width, height=height)
    output_path.write_text(ass_text, encoding="utf-8")
    return output_path


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_reel(
    plan: ReelPlan,
    output_path: Path,
    work_dir: Path,
    quality: str = "normal",
    use_hw: bool = False,
    burn_subs: bool = True,
    subs_style: str = "tiktok",
    sequence_width: int = 1920,
    sequence_height: int = 1080,
    progress_callback: Optional[ProgressCallback] = None,
) -> Path:
    """Render the final reel mp4.

    Steps:
      1. For each ReelClip → render as a temp mp4 part (re-encoded).
      2. Concat all parts with stream-copy (instant).
      3. (optional) Burn animated subtitles via libass over the concat.
    """
    import subprocess

    check_ffmpeg_available()
    if not plan.clips:
        raise ValueError("Plan has no clips to render.")
    if quality not in QUALITY_PRESETS:
        raise ValueError(f"Unknown quality {quality!r}")

    q = QUALITY_PRESETS[quality]
    parts_dir = work_dir / "__reel_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    list_lines: List[str] = []
    total = len(plan.clips)
    for i, clip in enumerate(plan.clips):
        part = parts_dir / f"reel_{i:04d}.mp4"
        cmd = build_clip_cmd(
            source_video=clip.source_path,
            clip_start=clip.source_start,
            clip_end=clip.source_end,
            out_part=part,
            quality=q,
            use_hw=use_hw,
        )
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise FFmpegError(
                f"Reel clip {i+1}/{total} failed:\n{result.stderr.strip()}"
            )
        list_lines.append(f"file '{part.name}'")
        if progress_callback:
            progress_callback(i + 1, total, f"Рендерю кусок {i+1}/{total}")

    # Concat
    list_file = parts_dir / "concat.txt"
    list_file.write_text("\n".join(list_lines), encoding="utf-8")
    concat_path = work_dir / (output_path.stem + "__concat.mp4")
    cmd = build_concat_cmd(list_file=list_file, output_path=concat_path)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise FFmpegError(f"Reel concat failed:\n{result.stderr.strip()}")

    if progress_callback:
        progress_callback(total, total, "Склейка готова")

    # Subtitle burn (optional)
    if burn_subs:
        ass_path = work_dir / (output_path.stem + ".ass")
        write_reel_ass(
            plan, ass_path,
            style=subs_style,
            width=sequence_width,
            height=sequence_height,
        )
        if progress_callback:
            progress_callback(total, total, "Вшиваю субтитры…")
        try:
            burn_subtitles(
                input_video=concat_path,
                ass_file=ass_path,
                output_path=output_path,
                quality=quality,
                use_hw=use_hw,
            )
            concat_path.unlink()
        except FFmpegError as e:
            # No libass — keep concat as the final output and let the
            # caller handle the warning.
            log.warning("Subs burn failed (%s); keeping subless concat.", e)
            concat_path.rename(output_path)
    else:
        concat_path.rename(output_path)

    # Cleanup parts directory.
    import shutil
    shutil.rmtree(parts_dir, ignore_errors=True)

    return output_path
