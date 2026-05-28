"""AI Video Auto-Editor — CLI entry point (Stage 1).

Typical usage:

    # one-shot: transcribe + edit + export FCPXML
    python main.py edit samples/intro.mp4 --out work/intro

    # transcribe only (cache the heavy step)
    python main.py transcribe samples/intro.mp4 --out work/intro.transcript.json

    # re-run editing from a cached transcript (fast iteration)
    python main.py edit-from-transcript samples/intro.mp4 \
        --transcript work/intro.transcript.json --out work/intro

Why three subcommands instead of one?
    Transcription is the slow step (minutes). When tweaking thresholds
    or the filler list you do NOT want to re-transcribe each time.
    Splitting the commands gives you a free caching layer.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.config import Config
from app.editor import build_edl, merge_removals, build_keep_clips
from app.exporter import export_edl, export_fcpxml
from app.renderer import render_video
from app.silence import detect_silences
from app.srt import export_edited_srt, export_source_srt
from app.transcriber import (
    TranscriptionResult,
    load_transcript_json,
    transcribe,
)
from app.utils import (
    FFmpegError,
    check_ffmpeg_available,
    ensure_dir,
    extract_audio,
    get_media_duration,
)

# .env loader (optional — we only call it if python-dotenv is installed,
# so unit tests work without the package).
try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv()
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Logging helpers (no logging library — keep it small)
# ---------------------------------------------------------------------------

def info(msg: str) -> None:
    print(f"[i] {msg}")


def warn(msg: str) -> None:
    print(f"[!] {msg}", file=sys.stderr)


def fail(msg: str, code: int = 1) -> None:
    print(f"[x] {msg}", file=sys.stderr)
    sys.exit(code)


# ---------------------------------------------------------------------------
# Subcommand implementations
# ---------------------------------------------------------------------------

def cmd_transcribe(args: argparse.Namespace) -> None:
    cfg = _config_from_args(args)
    video = Path(args.video).expanduser().resolve()
    if not video.exists():
        fail(f"Video not found: {video}")

    out_json = Path(args.out).expanduser().resolve()
    ensure_dir(out_json.parent)

    work = ensure_dir(cfg.work_dir)
    wav = work / (video.stem + ".wav")

    info(f"Extracting audio → {wav}")
    extract_audio(video, wav)

    info(f"Transcribing with faster-whisper ({cfg.whisper_model_size}, "
         f"device={cfg.whisper_device}, compute_type={cfg.whisper_compute_type})")
    result = transcribe(
        audio_path=wav,
        model_size=cfg.whisper_model_size,
        language=cfg.whisper_language,
        device=cfg.whisper_device,
        compute_type=cfg.whisper_compute_type,
    )

    out_json.write_text(result.to_json(), encoding="utf-8")
    info(f"Transcript written: {out_json}  "
         f"(lang={result.language} p={result.language_probability:.2f}, "
         f"{len(result.segments)} segments, "
         f"{sum(len(s.words) for s in result.segments)} words)")


def cmd_edit(args: argparse.Namespace) -> None:
    """transcribe + edit + export in one go."""
    cfg = _config_from_args(args)
    video = Path(args.video).expanduser().resolve()
    if not video.exists():
        fail(f"Video not found: {video}")

    out_dir = ensure_dir(Path(args.out).expanduser().resolve())
    work = ensure_dir(cfg.work_dir)
    wav = work / (video.stem + ".wav")

    info(f"Extracting audio → {wav}")
    extract_audio(video, wav)

    info(f"Transcribing with faster-whisper ({cfg.whisper_model_size})")
    transcript = transcribe(
        audio_path=wav,
        model_size=cfg.whisper_model_size,
        language=cfg.whisper_language,
        device=cfg.whisper_device,
        compute_type=cfg.whisper_compute_type,
    )

    transcript_path = out_dir / (video.stem + ".transcript.json")
    transcript_path.write_text(transcript.to_json(), encoding="utf-8")
    info(f"Transcript cached: {transcript_path}")

    _edit_and_export(transcript, video, wav, out_dir, cfg, args)


def cmd_edit_from_transcript(args: argparse.Namespace) -> None:
    """Skip transcription. Useful when iterating on thresholds."""
    cfg = _config_from_args(args)
    video = Path(args.video).expanduser().resolve()
    transcript_path = Path(args.transcript).expanduser().resolve()
    if not transcript_path.exists():
        fail(f"Transcript not found: {transcript_path}")

    out_dir = ensure_dir(Path(args.out).expanduser().resolve())
    work = ensure_dir(cfg.work_dir)
    wav = work / (video.stem + ".wav")
    if not wav.exists():
        info(f"Re-extracting audio (cached WAV missing) → {wav}")
        extract_audio(video, wav)

    transcript = load_transcript_json(transcript_path)
    _edit_and_export(transcript, video, wav, out_dir, cfg, args)


def cmd_reel(args: argparse.Namespace) -> None:
    """Build one reel from multiple source videos."""
    from app.reel_builder import (
        process_one_source, select_clips_for_reel, render_reel,
    )

    cfg = _config_from_args(args)
    inputs: list[Path] = [Path(p).expanduser().resolve() for p in args.inputs]
    for p in inputs:
        if not p.exists():
            fail(f"Source not found: {p}")
    if len(inputs) < 2:
        warn("`reel` works best with 2+ sources, but proceeding with 1.")

    out_path = Path(args.out).expanduser().resolve()
    ensure_dir(out_path.parent)
    work = ensure_dir(cfg.work_dir / "reel")

    # Set up analyzer if LLM is enabled.
    analyzer = None
    if cfg.use_llm:
        try:
            from app.analyzer import get_analyzer
            analyzer = get_analyzer(provider=cfg.llm_provider)
        except (RuntimeError, ImportError) as e:
            warn(f"LLM analyzer unavailable: {e}. Continuing without highlights.")

    # Step 1: process each source.
    sources = []
    for i, video in enumerate(inputs, 1):
        info(f"[{i}/{len(inputs)}] Processing {video.name}…")
        sv = process_one_source(
            video_path=video,
            work_dir=work,
            pause_threshold_sec=cfg.pause_threshold_sec,
            silence_threshold_db=cfg.silence_threshold_db,
            silence_min_duration_sec=cfg.silence_min_duration_sec,
            cut_padding_sec=cfg.cut_padding_sec,
            filler_words=cfg.filler_words,
            frame_rate=cfg.frame_rate,
            whisper_model=cfg.whisper_model_size,
            whisper_language=cfg.whisper_language,
            whisper_device=cfg.whisper_device,
            whisper_compute_type=cfg.whisper_compute_type,
            merge_bridge_gap_sec=cfg.merge_bridge_gap_sec,
            min_clip_sec=cfg.min_clip_sec,
            filler_snap_window_sec=cfg.filler_snap_window_sec,
            analyzer=analyzer,
        )
        info(f"  {video.name}: {len(sv.highlights)} highlights, "
             f"{len(sv.edl.clips)} kept-clips")
        sources.append(sv)

    # Step 2: select clips.
    info(f"Selecting clips for target {args.target:.0f}s reel…")
    plan = select_clips_for_reel(
        sources=sources,
        target_duration_sec=args.target,
        ordering=args.ordering,
        max_per_source=args.max_per_source,
    )
    if not plan.clips:
        fail("No clips selected. Did highlights come back empty?")
    info(f"  picked {len(plan.clips)} clips, total {plan.total_duration:.1f}s")

    # Step 3: render.
    info(f"Rendering → {out_path}")
    def _on(done, total, msg):
        print(f"  {msg}")
    render_reel(
        plan=plan,
        output_path=out_path,
        work_dir=work,
        quality=getattr(args, "render_quality", None) or "normal",
        use_hw=getattr(args, "render_hw", False),
        burn_subs=getattr(args, "burn_subs", False),
        subs_style=getattr(args, "subs_style", "tiktok"),
        sequence_width=cfg.sequence_width,
        sequence_height=cfg.sequence_height,
        progress_callback=_on,
    )
    size_mb = out_path.stat().st_size / 1024 / 1024
    info(f"Reel ready → {out_path} ({size_mb:.1f} MB)")


def cmd_longform(args: argparse.Namespace) -> None:
    """Build one long-form coherent edit from many raw clips."""
    from app.longform_builder import (
        plan_longform_edit, render_longform, summarize_sources,
    )
    from app.reel_builder import process_one_source

    cfg = _config_from_args(args)
    inputs: list[Path] = [Path(p).expanduser().resolve() for p in args.inputs]
    for p in inputs:
        if not p.exists():
            fail(f"Source not found: {p}")
    if len(inputs) < 2:
        warn("`longform` works best with multiple sources, but proceeding.")

    out_path = Path(args.out).expanduser().resolve()
    ensure_dir(out_path.parent)
    work = ensure_dir(cfg.work_dir / "longform")

    analyzer = None
    if cfg.use_llm:
        try:
            from app.analyzer import get_analyzer
            analyzer = get_analyzer(provider=cfg.llm_provider)
        except (RuntimeError, ImportError) as e:
            warn(f"LLM unavailable ({e}). Falling back to chronological order, no smart selection.")

    info(f"[Stage 1] Processing {len(inputs)} sources…")
    sources = []
    for i, video in enumerate(inputs, 1):
        info(f"  ({i}/{len(inputs)}) {video.name}")
        sv = process_one_source(
            video_path=video, work_dir=work,
            pause_threshold_sec=cfg.pause_threshold_sec,
            silence_threshold_db=cfg.silence_threshold_db,
            silence_min_duration_sec=cfg.silence_min_duration_sec,
            cut_padding_sec=cfg.cut_padding_sec,
            filler_words=cfg.filler_words,
            frame_rate=cfg.frame_rate,
            whisper_model=cfg.whisper_model_size,
            whisper_language=cfg.whisper_language,
            whisper_device=cfg.whisper_device,
            whisper_compute_type=cfg.whisper_compute_type,
            merge_bridge_gap_sec=cfg.merge_bridge_gap_sec,
            min_clip_sec=cfg.min_clip_sec,
            filler_snap_window_sec=cfg.filler_snap_window_sec,
            analyzer=None,  # no per-source highlights — we plan later
        )
        sources.append(sv)

    # Optional visual analysis (CLIP).
    visual_features = None
    if getattr(args, "visual", False):
        info("[Stage 1.5] Visual analysis (CLIP)…")
        try:
            from app.visual_analyzer import analyze_batch
            visual_features = analyze_batch(
                video_paths=inputs,
                work_dir=work,
                n_keyframes=2,
                progress_callback=lambda d, t: print(f"  visual {d}/{t}"),
            )
        except Exception as e:
            warn(f"Visual analysis skipped: {e}")

    info(f"[Stage 2] Summarizing each source with LLM…")
    summaries = summarize_sources(
        sources, analyzer=analyzer,
        visual_features=visual_features,
    )
    for i, s in enumerate(summaries, 1):
        info(f"  [{i}] {s.name}: {s.topic[:60]} "
             f"({s.kept_duration:.0f}s, score {s.quality_score:.2f})")

    info(f"[Stage 3] Planning {args.target_min}-min edit…")
    plan = plan_longform_edit(
        summaries, analyzer=analyzer, target_minutes=args.target_min,
    )
    info(f'  title: "{plan.title}"')
    info(f"  picked {len(plan.clips)} clip(s) "
         f"(~{plan.total_duration:.0f}s, dropped {len(plan.dropped)})")

    info(f"[Stage 4] Rendering → {out_path}")
    def _on(done, total, msg):
        print(f"    {msg}")
    render_longform(
        plan=plan,
        output_path=out_path,
        work_dir=work,
        quality=getattr(args, "render_quality", None) or "normal",
        use_hw=getattr(args, "render_hw", False),
        burn_subs=getattr(args, "burn_subs", False),
        subs_style=getattr(args, "subs_style", "minimal"),
        sequence_width=cfg.sequence_width,
        sequence_height=cfg.sequence_height,
        progress_callback=_on,
    )
    size_mb = out_path.stat().st_size / 1024 / 1024
    info(f"Done → {out_path} ({size_mb:.1f} MB)")


def _edit_and_export(
    transcript: TranscriptionResult,
    video: Path,
    wav: Path,
    out_dir: Path,
    cfg: Config,
    args: argparse.Namespace,
) -> None:
    # Audio-based silence detection — ground truth for pauses.
    silence_threshold_db = getattr(args, "silence_db", None) or cfg.silence_threshold_db
    use_silences = not getattr(args, "no_silence_detect", False)

    silences = None
    if use_silences:
        info(f"Scanning audio for silences (threshold={silence_threshold_db} dB)")
        # Detect short silences too — they're not pauses themselves, but
        # they serve as snap targets for filler-word cuts.
        silences = detect_silences(
            audio_path=wav,
            min_duration_sec=cfg.silence_min_duration_sec,
            threshold_db=silence_threshold_db,
        )
        long_count = sum(1 for s in silences if s.duration >= cfg.pause_threshold_sec)
        info(f"  found {len(silences)} silence interval(s) "
             f">= {cfg.silence_min_duration_sec}s "
             f"({long_count} of those count as pauses >= {cfg.pause_threshold_sec}s)")

    # Trust the container's duration, not Whisper's (Whisper sometimes
    # under-reports if the clip starts/ends with long silence).
    source_duration = get_media_duration(video)

    info("Building edit decision list (pauses + fillers)")
    edl = build_edl(
        transcript=transcript,
        source_path=str(video),
        pause_threshold_sec=cfg.pause_threshold_sec,
        cut_padding_sec=cfg.cut_padding_sec,
        filler_words=cfg.filler_words,
        frame_rate=cfg.frame_rate,
        silences=silences,
        source_duration=source_duration,
        merge_bridge_gap_sec=cfg.merge_bridge_gap_sec,
        min_clip_sec=cfg.min_clip_sec,
        filler_snap_window_sec=cfg.filler_snap_window_sec,
    )

    # ---- Stage 2: LLM analysis (optional) -------------------------------
    if cfg.use_llm:
        info(f"Running LLM analysis (provider={cfg.llm_provider}, "
             f"model={cfg.llm_model or 'default'})")
        try:
            from app.analyzer import get_analyzer
            analyzer = get_analyzer(
                provider=cfg.llm_provider,
                model=cfg.llm_model,
            )
            llm_decisions = analyzer.analyze_transcript(
                transcript,
                chunk_size=cfg.llm_chunk_size,
                overlap=cfg.llm_chunk_overlap,
            )
            info(f"  LLM proposed {len(llm_decisions)} additional removal(s)")
            if llm_decisions:
                # Merge LLM decisions with existing removals, rebuild clips.
                combined = merge_removals(
                    list(edl.removals) + llm_decisions,
                    bridge_gap_sec=cfg.merge_bridge_gap_sec,
                )
                new_clips = build_keep_clips(
                    total_duration=edl.source_duration,
                    removals=combined,
                    min_clip_sec=cfg.min_clip_sec,
                )
                edl.removals = combined
                edl.clips = new_clips
                info(f"  after merge: {len(combined)} total removal(s), "
                     f"{edl.total_kept:.2f}s kept "
                     f"({(edl.total_kept / edl.source_duration) * 100:.1f}%)")
        except (RuntimeError, ValueError) as e:
            # E.g. missing API key, unknown provider.
            warn(f"LLM analysis skipped: {e}")
        except ImportError as e:
            warn(f"LLM analysis skipped (SDK missing — pip install -r requirements.txt): {e}")

    info(f"  removals: {len(edl.removals)}   "
         f"removed: {edl.total_removed:.2f}s   "
         f"kept: {edl.total_kept:.2f}s / {edl.source_duration:.2f}s "
         f"({(edl.total_kept / edl.source_duration) * 100:.1f}%)")

    edl_json_path = out_dir / (video.stem + ".edl.json")
    edl_json_path.write_text(edl.to_json(), encoding="utf-8")
    info(f"EDL JSON  → {edl_json_path}")

    fcpxml_path = out_dir / (video.stem + ".fcpxml")
    export_fcpxml(
        edl,
        fcpxml_path,
        sequence_width=cfg.sequence_width,
        sequence_height=cfg.sequence_height,
    )
    info(f"FCPXML    → {fcpxml_path}")

    edl_text_path = out_dir / (video.stem + ".edl")
    export_edl(edl, edl_text_path)
    info(f"CMX EDL   → {edl_text_path}")

    # ---- SRT subtitles --------------------------------------------------
    if cfg.write_srt:
        src_srt = out_dir / (video.stem + ".source.srt")
        n_src = export_source_srt(
            transcript, src_srt,
            max_chars=cfg.srt_max_chars,
            max_duration=cfg.srt_max_duration,
        )
        info(f"SRT (src) → {src_srt}  ({n_src} entries)")

        edit_srt = out_dir / (video.stem + ".srt")
        n_edit = export_edited_srt(
            transcript, edl.clips, edit_srt,
            max_chars=cfg.srt_max_chars,
            max_duration=cfg.srt_max_duration,
        )
        info(f"SRT (cut) → {edit_srt}  ({n_edit} entries)")

    # ---- Find top short-clip moments (optional, needs LLM) -------------
    find_n = getattr(args, "find_shorts", 0) or 0
    if find_n > 0:
        if not cfg.use_llm:
            warn("--find-shorts needs --use-llm. Skipping.")
        else:
            from app.analyzer import get_analyzer
            from app.clip_extractor import extract_highlights
            import json as _json
            try:
                analyzer = get_analyzer(provider=cfg.llm_provider)
                info(f"LLM: looking for top {find_n} highlight clip(s)…")
                highlights = extract_highlights(
                    transcript=transcript,
                    analyzer=analyzer,
                    target_count=find_n,
                )
                hi_path = out_dir / (video.stem + ".highlights.json")
                hi_path.write_text(
                    _json.dumps(
                        [h.to_dict() for h in highlights],
                        ensure_ascii=False, indent=2,
                    ),
                    encoding="utf-8",
                )
                info(f"  found {len(highlights)} highlight(s)")
                for i, h in enumerate(highlights, 1):
                    info(f"  #{i}. [{h.reason}] {h.title} "
                         f"({h.start:.1f}-{h.end:.1f}, conf {h.confidence:.0%})")
                info(f"Highlights → {hi_path}")
            except Exception as e:
                warn(f"Find-shorts failed: {e}")

    # ---- Render the final MP4 (optional) --------------------------------
    if getattr(args, "render", False):
        quality = getattr(args, "render_quality", None) or "normal"
        use_hw = getattr(args, "render_hw", False)
        burn_subs = getattr(args, "burn_subs", False)
        subs_style = getattr(args, "subs_style", "tiktok")
        rendered = out_dir / (video.stem + "_edited.mp4")
        info(f"Rendering MP4 (quality={quality}, hw={use_hw}) → {rendered}")

        def _on(done: int, total: int) -> None:
            print(f"  rendered {done}/{total}")

        render_video(
            edl=edl,
            source_video=video,
            output_path=rendered,
            work_dir=cfg.work_dir,
            quality=quality,
            use_hw=use_hw,
            progress_callback=_on,
        )

        if burn_subs:
            from app.animated_subs import write_animated_subs
            from app.renderer import burn_subtitles as _burn

            info(f"Generating animated subtitles (style={subs_style})")
            ass = out_dir / (video.stem + ".ass")
            write_animated_subs(
                transcript=transcript,
                output_path=ass,
                style=subs_style,
                width=cfg.sequence_width,
                height=cfg.sequence_height,
                clips=edl.clips,
            )
            with_subs = out_dir / (video.stem + "_edited_subs.mp4")
            info(f"Burning subs into video → {with_subs}")
            _burn(
                input_video=rendered,
                ass_file=ass,
                output_path=with_subs,
                quality=quality,
                use_hw=use_hw,
            )
            rendered.unlink()
            with_subs.rename(rendered)
            info(f"MP4 + subs → {rendered}")
        else:
            info(f"MP4       → {rendered} "
                 f"({rendered.stat().st_size / 1024 / 1024:.1f} MB)")


# ---------------------------------------------------------------------------
# argparse plumbing
# ---------------------------------------------------------------------------

def _add_common_args(p: argparse.ArgumentParser) -> None:
    """Args shared by `edit`/`edit-from-transcript`/`transcribe`."""
    p.add_argument("--pause", type=float, default=None,
                   help="Pause threshold in seconds (default 0.5)")
    p.add_argument("--pad", type=float, default=None,
                   help="Cut padding in seconds (default 0.08)")
    p.add_argument("--model", type=str, default=None,
                   help="Whisper model size: tiny/base/small/medium/large-v3")
    p.add_argument("--lang", type=str, default=None,
                   help="Force language code (e.g. ru, en). Omit = auto.")
    p.add_argument("--device", type=str, default=None,
                   help="cpu | cuda | auto")
    p.add_argument("--compute-type", type=str, default=None,
                   help="int8 (CPU) | float16 (GPU) | float32")
    p.add_argument("--fps", type=float, default=None,
                   help="Frame rate for FCPXML/EDL (default 25)")
    p.add_argument("--width", type=int, default=None,
                   help="Sequence width (default 1920)")
    p.add_argument("--height", type=int, default=None,
                   help="Sequence height (default 1080)")
    p.add_argument("--silence-db", type=float, default=None,
                   help="Silence threshold in dB (default -35). "
                        "Lower (e.g. -45) catches more; higher (-25) is stricter.")
    p.add_argument("--no-silence-detect", action="store_true",
                   help="Use Whisper word-gaps for pauses instead of "
                        "audio silencedetect (less accurate).")
    p.add_argument("--snap", type=float, default=None,
                   help="Snap filler cuts to silence within this window in seconds "
                        "(default 0.25). 0 = disable snapping.")
    p.add_argument("--no-srt", action="store_true",
                   help="Don't write .srt subtitle files.")
    p.add_argument("--render", action="store_true",
                   help="Render the final MP4 (default: only FCPXML/EDL). "
                        "Slower — re-encodes each kept clip.")
    p.add_argument("--render-quality", type=str, default=None,
                   choices=["draft", "normal", "high"],
                   help="Render quality preset (default: normal)")
    p.add_argument("--render-hw", action="store_true",
                   help="Use Mac videotoolbox hardware encoder (faster, lower quality)")
    p.add_argument("--burn-subs", action="store_true",
                   help="Burn animated word-by-word subtitles into the rendered MP4 "
                        "(requires --render). Pop-in animation, TikTok-style.")
    p.add_argument("--subs-style", type=str, default="tiktok",
                   choices=["tiktok", "neon", "minimal"],
                   help="Animated subs visual preset (default: tiktok)")
    p.add_argument("--find-shorts", type=int, default=0, metavar="N",
                   help="Use LLM to find top N short-clip moments and write "
                        "highlights.json with start/end/title/reason/confidence. "
                        "Requires --use-llm and an LLM key.")
    p.add_argument("--srt-max-chars", type=int, default=None,
                   help="Max characters per SRT entry (default 80, "
                        "use ~42 for shorts/TikTok)")
    p.add_argument("--srt-max-duration", type=float, default=None,
                   help="Max seconds per SRT entry (default 6.0, "
                        "use ~3.0 for fast-paced shorts)")
    p.add_argument("--use-llm", action="store_true",
                   help="Run LLM analysis on transcript to remove repetitions, "
                        "restarts, self-corrections, weak takes. "
                        "Default provider is Gemini (free).")
    p.add_argument("--llm-provider", type=str, default=None,
                   choices=["gemini", "claude"],
                   help="LLM provider: gemini (free, default) or claude (paid)")
    p.add_argument("--llm-model", type=str, default=None,
                   help="Model name (defaults: gemini-2.5-flash / claude-sonnet-4-5)")
    p.add_argument("--llm-chunk", type=int, default=None,
                   help="Segments per LLM chunk (default 60)")
    p.add_argument("--llm-overlap", type=int, default=None,
                   help="LLM chunk overlap in segments (default 5)")


def _config_from_args(args: argparse.Namespace) -> Config:
    """Build a Config, overriding defaults from CLI flags."""
    cfg = Config()
    if getattr(args, "pause", None) is not None:
        cfg.pause_threshold_sec = args.pause
    if getattr(args, "pad", None) is not None:
        cfg.cut_padding_sec = args.pad
    if getattr(args, "model", None):
        cfg.whisper_model_size = args.model
    if getattr(args, "lang", None):
        cfg.whisper_language = args.lang
    if getattr(args, "device", None):
        cfg.whisper_device = args.device
    if getattr(args, "compute_type", None):
        cfg.whisper_compute_type = args.compute_type
    if getattr(args, "fps", None):
        cfg.frame_rate = args.fps
    if getattr(args, "width", None):
        cfg.sequence_width = args.width
    if getattr(args, "height", None):
        cfg.sequence_height = args.height
    if getattr(args, "snap", None) is not None:
        cfg.filler_snap_window_sec = args.snap
    if getattr(args, "no_srt", False):
        cfg.write_srt = False
    if getattr(args, "srt_max_chars", None) is not None:
        cfg.srt_max_chars = args.srt_max_chars
    if getattr(args, "srt_max_duration", None) is not None:
        cfg.srt_max_duration = args.srt_max_duration
    if getattr(args, "use_llm", False):
        cfg.use_llm = True
    if getattr(args, "llm_provider", None):
        cfg.llm_provider = args.llm_provider
    if getattr(args, "llm_model", None):
        cfg.llm_model = args.llm_model
    if getattr(args, "llm_chunk", None):
        cfg.llm_chunk_size = args.llm_chunk
    if getattr(args, "llm_overlap", None) is not None:
        cfg.llm_chunk_overlap = args.llm_overlap
    return cfg


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="auto-editor",
        description="AI Video Auto-Editor — Stage 1 CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_t = sub.add_parser("transcribe", help="Transcribe a video → JSON")
    p_t.add_argument("video", help="Input video file")
    p_t.add_argument("--out", required=True, help="Output transcript .json path")
    _add_common_args(p_t)
    p_t.set_defaults(func=cmd_transcribe)

    p_e = sub.add_parser("edit", help="Transcribe + edit + export")
    p_e.add_argument("video", help="Input video file")
    p_e.add_argument("--out", required=True, help="Output directory")
    _add_common_args(p_e)
    p_e.set_defaults(func=cmd_edit)

    p_ef = sub.add_parser("edit-from-transcript",
                          help="Edit + export using a cached transcript")
    p_ef.add_argument("video", help="Original video file (for paths/duration)")
    p_ef.add_argument("--transcript", required=True,
                      help="Cached transcript .json")
    p_ef.add_argument("--out", required=True, help="Output directory")
    _add_common_args(p_ef)
    p_ef.set_defaults(func=cmd_edit_from_transcript)

    p_r = sub.add_parser("reel",
                         help="Build ONE reel from MULTIPLE source videos")
    p_r.add_argument("--in", nargs="+", required=True, dest="inputs",
                     metavar="VIDEO",
                     help="2+ source video files to mine highlights from")
    p_r.add_argument("--out", required=True, help="Output reel mp4 path")
    p_r.add_argument("--target", type=float, default=60.0,
                     help="Target reel duration in seconds (default 60)")
    p_r.add_argument("--max-per-source", type=int, default=2,
                     help="Max highlights pulled from any single source")
    p_r.add_argument("--ordering", choices=["confidence", "chronological"],
                     default="confidence",
                     help="Clip order in final reel")
    _add_common_args(p_r)
    p_r.set_defaults(func=cmd_reel)

    p_lf = sub.add_parser("longform",
                          help="Build one LONG-FORM coherent edit (3-20 min) "
                               "from a pile of raw clips")
    p_lf.add_argument("--in", nargs="+", required=True, dest="inputs",
                      metavar="VIDEO",
                      help="2+ source video files")
    p_lf.add_argument("--out", required=True, help="Output mp4 path")
    p_lf.add_argument("--target-min", type=float, default=10.0,
                      help="Target final duration in MINUTES (default 10)")
    p_lf.add_argument("--visual", action="store_true",
                      help="Run CLIP visual analysis on each clip so the "
                           "planner sees what's on screen + groups by visual "
                           "similarity (avoids stacking similar shots). "
                           "Adds ~10-30 sec per clip; downloads ~600 MB on "
                           "first run.")
    _add_common_args(p_lf)
    p_lf.set_defaults(func=cmd_longform)

    return parser


def main() -> None:
    try:
        check_ffmpeg_available()
    except FFmpegError as e:
        fail(str(e))

    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except FFmpegError as e:
        fail(f"FFmpeg error: {e}")
    except FileNotFoundError as e:
        fail(f"File not found: {e}")
    except KeyboardInterrupt:
        warn("Interrupted by user")
        sys.exit(130)


if __name__ == "__main__":
    main()
