"""Long-form video assembler.

Use case: someone (e.g. a creator with smart-glasses POV footage) drops
20-30 raw clips and wants ONE coherent 3-20 minute video. Different
from `reel_builder`:

    reel_builder    → cherry-pick ~60s of best moments → TikTok/Reels
    longform_builder → preserve most content, just order it sensibly,
                       drop only redundant/weak clips → coherent vlog/film

Architecture — two-stage LLM:

    Stage A. Per-source summarization
        For each clip, ask LLM (cheaply) for a 1-line topic summary
        + a 0..1 quality_score + scene_type label.

    Stage B. Edit planning
        Show LLM ALL summaries at once. Ask it to:
          - propose a title for the final video
          - pick which clips to keep
          - order them into a coherent narrative
          - target N minutes total

    Stage C. Render
        Concat the picked clips' EDLs (each already trimmed of pauses
        and fillers in Stage 1 of the per-source pipeline). Optional
        animated subtitles over the final timeline.

Why two stages instead of one big prompt:
    A single "give the LLM every transcript" prompt blows token usage
    for 30 long clips (100K+ tokens). Summarizing first reduces Stage B
    to ~3K tokens — well within free-tier limits.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from .analyzer import BaseAnalyzer, LLMParseError, extract_json_blob
from .reel_builder import ReelClip, ReelPlan, SourceVideo
from .transcriber import Word

# Visual features are optional — import is guarded so the app loads
# even if sentence-transformers isn't installed.
try:
    from .visual_analyzer import VisualFeatures  # type: ignore
except ImportError:
    VisualFeatures = None  # type: ignore

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class SourceSummary:
    """LLM-produced summary of one source video.

    `kept_duration` is the duration AFTER the per-source pipeline trimmed
    silences and fillers — it's how long this clip would be on the final
    timeline.

    `visual_tags` and `visual_cluster_id` come from the optional
    CLIP-based visual_analyzer. When None, the planner ignores them.
    """
    source: SourceVideo
    topic: str = ""                  # 1-2 sentence summary
    scene_type: str = "talking"      # talking | action | landscape | mixed
    quality_score: float = 0.5       # 0..1
    keywords: List[str] = field(default_factory=list)
    visual_tags: List[str] = field(default_factory=list)
    visual_cluster_id: int = -1

    @property
    def kept_duration(self) -> float:
        return sum(c.duration for c in self.source.edl.clips)

    @property
    def name(self) -> str:
        return self.source.path.name


@dataclass
class LongformPlan:
    """A planned long-form edit."""
    title: str
    summary: str                     # 1-sentence elevator pitch
    clips: List[ReelClip]            # in display order
    dropped: List[SourceSummary] = field(default_factory=list)  # what LLM cut

    @property
    def total_duration(self) -> float:
        return sum(c.duration for c in self.clips)


# ---------------------------------------------------------------------------
# Stage A — per-source summarization
# ---------------------------------------------------------------------------

SUMMARIZE_SYSTEM = """You are a video producer's assistant. You receive a
transcript of ONE clip from a creator's footage. Produce a JSON object
describing what this clip is about, so a planner can decide whether to
include it in a final edit.

Output ONE JSON object (no array, no prose, no markdown fences):
{
  "topic": "<1-2 sentence summary in the SAME LANGUAGE as the transcript>",
  "scene_type": "<one of: talking, action, landscape, mixed>",
  "quality_score": <float 0..1; how watchable / clear this clip is>,
  "keywords": ["<3-7 short tags>"]
}

If the transcript is empty or near-empty, scene_type is likely "action"
or "landscape" (no speech). Set quality_score to 0.3 by default for
non-speech clips, higher if filename hints at intent (e.g. "sunset").
"""


def _summarize_one(
    summary: SourceSummary,
    analyzer: BaseAnalyzer,
) -> SourceSummary:
    """Fill in topic/scene_type/quality_score/keywords via LLM call."""
    transcript_text = " ".join(s.text for s in summary.source.transcript.segments)
    # Cap transcript at 1500 chars — we just need the gist.
    if len(transcript_text) > 1500:
        transcript_text = transcript_text[:1500] + "…"

    user_prompt = (
        f"Filename: {summary.name}\n"
        f"Duration after trim: {summary.kept_duration:.1f} seconds\n"
        f"Language: {summary.source.transcript.language}\n\n"
        f"Transcript:\n{transcript_text or '[no speech detected]'}\n\n"
        f"Return the JSON object."
    )

    try:
        raw = analyzer.call_llm(user_prompt, system_prompt=SUMMARIZE_SYSTEM)
        blob = extract_json_blob(raw)
        data = json.loads(blob)
        summary.topic = str(data.get("topic", "")).strip()
        summary.scene_type = str(data.get("scene_type", "talking")).strip()
        summary.quality_score = max(0.0, min(1.0, float(data.get("quality_score", 0.5))))
        kws = data.get("keywords", [])
        if isinstance(kws, list):
            summary.keywords = [str(k).strip() for k in kws if str(k).strip()][:7]
    except (LLMParseError, json.JSONDecodeError, ValueError, TypeError) as e:
        log.warning("Summary parse failed for %s: %s", summary.name, e)
        # Defaults: name as topic, mid quality.
        summary.topic = summary.name
        summary.scene_type = "mixed"
        summary.quality_score = 0.5

    return summary


def summarize_sources(
    sources: Sequence[SourceVideo],
    analyzer: Optional[BaseAnalyzer],
    visual_features: Optional[Sequence] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> List[SourceSummary]:
    """Stage A: summarize each source.

    Args:
        sources: post-pipeline source videos.
        analyzer: if None, fall back to shallow summary (no LLM call).
        visual_features: optional list of VisualFeatures (same order as
            `sources`). When provided, tags + cluster ID are attached
            to each SourceSummary so Stage B can use them.
    """
    out: List[SourceSummary] = []
    vis_by_index = visual_features or []
    for i, src in enumerate(sources):
        summary = SourceSummary(source=src)
        if analyzer is not None:
            summary = _summarize_one(summary, analyzer)
        else:
            summary.topic = src.path.name
        # Attach optional visual features.
        if i < len(vis_by_index):
            vf = vis_by_index[i]
            if vf is not None and getattr(vf, "auto_tags", None):
                summary.visual_tags = list(vf.auto_tags)
                summary.visual_cluster_id = int(
                    getattr(vf, "cluster_id", -1)
                )
        out.append(summary)
        if progress_callback:
            progress_callback(i + 1, len(sources))
    return out


# ---------------------------------------------------------------------------
# Stage B — edit planning
# ---------------------------------------------------------------------------

PLAN_SYSTEM = """You are a documentary editor. You receive summaries of
many raw clips and must plan a coherent {target_min}-minute final video
from them.

For each summary you see:
  [N] FILENAME (DURATIONs, SCENE_TYPE, score QUALITY)
  topic: "..."
  keywords: [k1, k2, ...]
  visual: [v1, v2, v3]   ← optional CLIP-based visual tags
  cluster: C             ← optional visual-similarity cluster id

Your job:
  1. Choose a TITLE for the final video (3-7 words, same language as topics).
  2. Write a 1-sentence SUMMARY for the final video.
  3. Pick which clips to include and in what ORDER, so the result is:
     - A coherent narrative or theme
     - Roughly {target_min} minutes total (use kept_duration values)
     - Avoids redundant clips on the same micro-topic
     - When `cluster` IDs are present: avoid picking too many clips from
       the same cluster in a row — variety in visuals keeps the viewer
       engaged. It's OK to pick multiple from one cluster if needed,
       just don't put them all together.
     - Begins with a strong opener and ends with closure

Use clip indices (1-based, as shown). Don't sub-cut — each picked
index includes the full duration of that source.

Return STRICT JSON only:
{{
  "title": "<3-7 words>",
  "summary": "<1 sentence>",
  "ordered_picks": [<int>, <int>, <int>, ...]
}}

If a clip has quality_score < 0.3 OR its topic seems off-tone, skip it.
You don't have to use every clip. But aim for the target duration.
"""


@dataclass
class _PlanResponse:
    title: str
    summary: str
    ordered_picks: List[int]  # 1-based indices into the summaries list


def _format_summaries_for_prompt(summaries: Sequence[SourceSummary]) -> str:
    lines = []
    for i, s in enumerate(summaries, start=1):
        lines.append(
            f"[{i}] {s.name} ({s.kept_duration:.0f}s, {s.scene_type}, "
            f"score {s.quality_score:.2f})"
        )
        lines.append(f'    topic: "{s.topic}"')
        if s.keywords:
            lines.append(f"    keywords: {', '.join(s.keywords)}")
        if s.visual_tags:
            lines.append(f"    visual: {', '.join(s.visual_tags)}")
        if s.visual_cluster_id >= 0:
            lines.append(f"    cluster: {s.visual_cluster_id}")
    return "\n".join(lines)


def _parse_plan_response(raw: str, n_summaries: int) -> _PlanResponse:
    """Parse the planner LLM response into a structured _PlanResponse.

    Drops indices that are out-of-range. If parsing fails, returns
    an empty plan (caller falls back to "use everything chronologically").
    """
    try:
        blob = extract_json_blob(raw)
        data = json.loads(blob)
    except (LLMParseError, json.JSONDecodeError) as e:
        log.warning("Plan parse failed: %s", e)
        return _PlanResponse(title="", summary="", ordered_picks=[])

    title = str(data.get("title", "")).strip()
    summary = str(data.get("summary", "")).strip()
    picks_raw = data.get("ordered_picks", [])
    if not isinstance(picks_raw, list):
        return _PlanResponse(title=title, summary=summary, ordered_picks=[])

    picks: List[int] = []
    for p in picks_raw:
        try:
            idx = int(p)
        except (TypeError, ValueError):
            continue
        if 1 <= idx <= n_summaries and idx not in picks:
            picks.append(idx)
    return _PlanResponse(title=title, summary=summary, ordered_picks=picks)


def plan_longform_edit(
    summaries: Sequence[SourceSummary],
    analyzer: Optional[BaseAnalyzer],
    target_minutes: float = 10.0,
) -> LongformPlan:
    """Stage B: plan the final edit.

    If analyzer is None or the LLM call fails, falls back to "keep all
    clips in upload order" — not optimal but always works.
    """
    if not summaries:
        return LongformPlan(title="(empty)", summary="", clips=[])

    # Fallback used when LLM is unavailable.
    def _fallback_plan() -> LongformPlan:
        clips = [_source_to_full_clip(s.source) for s in summaries]
        return LongformPlan(
            title="Полный монтаж", summary="", clips=clips, dropped=[],
        )

    if analyzer is None:
        return _fallback_plan()

    user_prompt = _format_summaries_for_prompt(summaries)
    system_prompt = PLAN_SYSTEM.format(target_min=target_minutes)

    try:
        raw = analyzer.call_llm(user_prompt, system_prompt=system_prompt)
    except Exception as e:
        log.warning("Plan LLM call failed: %s — using fallback", e)
        return _fallback_plan()

    parsed = _parse_plan_response(raw, n_summaries=len(summaries))
    if not parsed.ordered_picks:
        log.warning("Plan returned no picks — using fallback")
        return _fallback_plan()

    # Build clips in LLM-decided order.
    picked_indices = set(parsed.ordered_picks)
    clips: List[ReelClip] = []
    for idx in parsed.ordered_picks:
        s = summaries[idx - 1]
        clips.append(_source_to_full_clip(s.source))
    dropped = [s for i, s in enumerate(summaries, start=1) if i not in picked_indices]
    return LongformPlan(
        title=parsed.title or "Монтаж",
        summary=parsed.summary,
        clips=clips,
        dropped=dropped,
    )


def _source_to_full_clip(source: SourceVideo) -> ReelClip:
    """Convert a fully-trimmed source into a single ReelClip.

    For longform, each source becomes ONE clip — we don't sub-cut.
    The clip covers the union of all kept-clips in its EDL, with words
    from the full transcript inside that range (for subtitle remap).
    """
    if not source.edl.clips:
        # Pathological: no kept content at all. Skip silently.
        return ReelClip(
            source_path=source.path,
            source_start=0.0,
            source_end=0.0,
            title=source.path.stem,
            reason="key_insight",
            confidence=0.5,
            words=[],
        )

    # Span = first clip's start … last clip's end.
    start = source.edl.clips[0].source_start
    end = source.edl.clips[-1].source_end
    words = [
        w for w in source.transcript.all_words()
        if start <= w.start and w.end <= end
    ]
    return ReelClip(
        source_path=source.path,
        source_start=start,
        source_end=end,
        title=source.path.stem,
        reason="key_insight",
        confidence=0.5,
        words=words,
    )


# ---------------------------------------------------------------------------
# Stage C — render
# ---------------------------------------------------------------------------

def render_longform(
    plan: LongformPlan,
    output_path: Path,
    work_dir: Path,
    quality: str = "normal",
    use_hw: bool = False,
    burn_subs: bool = False,
    subs_style: str = "minimal",
    sequence_width: int = 1920,
    sequence_height: int = 1080,
    progress_callback=None,
) -> Path:
    """Render the planned longform edit.

    Delegates to the existing reel rendering pipeline since the data
    model is the same (`ReelClip` list). Default subs OFF — for a
    10-minute video, animated TikTok subs are usually overkill; user
    can turn on if they want.
    """
    from .reel_builder import render_reel
    # Build an equivalent ReelPlan for the existing renderer.
    reel_plan = ReelPlan(clips=plan.clips)
    return render_reel(
        plan=reel_plan,
        output_path=output_path,
        work_dir=work_dir,
        quality=quality,
        use_hw=use_hw,
        burn_subs=burn_subs,
        subs_style=subs_style,
        sequence_width=sequence_width,
        sequence_height=sequence_height,
        progress_callback=progress_callback,
    )
