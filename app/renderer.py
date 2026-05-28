"""Render the edited timeline as a single MP4 via FFmpeg.

Two-pass strategy:
    1. For each keep-clip: extract with re-encoding (libx264 + AAC).
       Re-encoding is what gives us frame-accurate cuts — `-c copy`
       trims only to the nearest keyframe and would skew the result
       by 0.5-2 seconds per cut.

    2. Concatenate the re-encoded parts with `-c copy` so the second
       pass is virtually instant.

Quality presets (libx264):
    draft   → -preset veryfast -crf 28   (~2x faster, visibly softer)
    normal  → -preset fast     -crf 23   (default, broadcast-friendly)
    high    → -preset slow     -crf 18   (~3x slower, archival)

Why not the hardware encoder (`h264_videotoolbox`) by default on Mac?
    It's faster but produces noticeably worse quality at the same bitrate
    than libx264 at the same crf. For a rough cut tool, frame quality
    matters more than encoder speed. We expose `use_hw=True` for those
    who want speed.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from .editor import EditDecisionList
from .utils import FFmpegError, check_ffmpeg_available


# ---------------------------------------------------------------------------
# Quality presets
# ---------------------------------------------------------------------------

@dataclass
class RenderQuality:
    preset: str   # libx264 preset name
    crf: int      # constant rate factor (lower = better, larger file)
    name: str = ""


QUALITY_PRESETS = {
    "draft": RenderQuality(preset="veryfast", crf=28, name="draft"),
    "normal": RenderQuality(preset="fast", crf=23, name="normal"),
    "high": RenderQuality(preset="slow", crf=18, name="high"),
}


# ---------------------------------------------------------------------------
# Command builders (split out so we can unit-test them without invoking ffmpeg)
# ---------------------------------------------------------------------------

def build_clip_cmd(
    source_video: Path,
    clip_start: float,
    clip_end: float,
    out_part: Path,
    quality: RenderQuality,
    use_hw: bool = False,
    audio_bitrate: str = "192k",
) -> List[str]:
    """Build the FFmpeg command for extracting & re-encoding ONE clip."""
    video_args: List[str]
    if use_hw:
        # Mac hardware encoder — fast, lower quality per bit
        video_args = ["-c:v", "h264_videotoolbox", "-b:v", "8M"]
    else:
        video_args = [
            "-c:v", "libx264",
            "-preset", quality.preset,
            "-crf", str(quality.crf),
            "-pix_fmt", "yuv420p",   # broad player compatibility
        ]
    return [
        "ffmpeg",
        "-y", "-hide_banner", "-loglevel", "error",
        # NOTE: -ss BEFORE -i is fast-seek. Inaccurate alone, but combined
        # with re-encoding below, frame accuracy is restored. Much faster
        # than -ss after -i for sources with sparse keyframes.
        "-ss", f"{max(0.0, clip_start):.3f}",
        "-to", f"{clip_end:.3f}",
        "-i", str(source_video),
        *video_args,
        "-c:a", "aac",
        "-b:a", audio_bitrate,
        "-movflags", "+faststart",
        str(out_part),
    ]


def build_concat_cmd(list_file: Path, output_path: Path) -> List[str]:
    """Build the FFmpeg command that concats parts via the concat demuxer."""
    return [
        "ffmpeg",
        "-y", "-hide_banner", "-loglevel", "error",
        "-f", "concat",
        "-safe", "0",
        "-i", str(list_file),
        "-c", "copy",       # no re-encoding — instant concat
        "-movflags", "+faststart",
        str(output_path),
    ]


def build_burn_subs_cmd(
    input_video: Path,
    ass_filename: str,
    output_path: Path,
    quality: "RenderQuality",
    use_hw: bool = False,
    fontsdir: Optional[str] = None,
) -> List[str]:
    """Build the FFmpeg command that burns an ASS subtitle file into video.

    **IMPORTANT**: `ass_filename` MUST be a basename (e.g. ``"subs.ass"``),
    NOT an absolute path. The caller has to run the resulting command
    with cwd set to the directory containing that file.

    Three constraints we wrestle with:

    1. FFmpeg's filter-graph parser is fragile with absolute paths —
       long `/var/folders/...` Mac tmpdir paths can confuse the
       multi-level escaping (shell → argv → filtergraph → option).
    2. FFmpeg 7.x tightened the filter option parser. The short form
       ``ass=path`` (positional filename) no longer works in some
       builds — the parser now requires an explicit ``filename=...``
       named option.
    3. Some Homebrew FFmpeg builds ship the ``ass`` filter (which uses
       libass directly) but NOT the ``subtitles`` filter (which would
       go through libavformat's subtitle demuxers). So we deliberately
       use ``ass`` here — it's the leanest path through FFmpeg for ASS
       files.

    Final command form: ``-vf ass=filename=name.ass`` with ``cwd``
    set to the .ass file's directory. Works on FFmpeg 4 → 7, with or
    without libavformat subtitle demuxers.
    """
    if "/" in ass_filename or "\\" in ass_filename:
        raise ValueError(
            "ass_filename must be a basename, not a path. "
            "Use Path.name and run with cwd=Path.parent."
        )

    video_args: List[str]
    if use_hw:
        video_args = ["-c:v", "h264_videotoolbox", "-b:v", "8M"]
    else:
        video_args = [
            "-c:v", "libx264",
            "-preset", quality.preset,
            "-crf", str(quality.crf),
            "-pix_fmt", "yuv420p",
        ]
    # `ass` filter + explicit `filename=` named option. Optionally add
    # `fontsdir=` so libass scans the directory for system fonts —
    # essential on macOS where libass's default fontconfig setup
    # sometimes misses /System/Library/Fonts.
    filter_parts = [f"ass=filename={ass_filename}"]
    if fontsdir:
        filter_parts[0] += f":fontsdir={fontsdir}"

    return [
        "ffmpeg",
        "-y", "-hide_banner",
        # bump from "error" to "warning" — libass font-lookup messages
        # are warnings, not errors, and we want to see them.
        "-loglevel", "warning",
        "-i", str(input_video),
        "-vf", filter_parts[0],
        *video_args,
        "-c:a", "copy",
        "-movflags", "+faststart",
        str(output_path),
    ]


def has_filter(filter_name: str) -> bool:
    """Check if a given FFmpeg filter is available in the installed build.

    Runs ``ffmpeg -filters`` once and scans for the name. Used as a
    pre-flight check before features that need a specific filter
    (libass for subtitle burning, etc).
    """
    try:
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-filters"],
            capture_output=True, text=True, timeout=15,
        )
    except Exception:
        return False
    for line in result.stdout.splitlines():
        # Lines look like " T.. ass V->V Render ASS subtitles..."
        parts = line.split()
        if len(parts) >= 2 and parts[1] == filter_name:
            return True
    return False


def _default_fontsdir() -> Optional[str]:
    """Default font directory hint per platform (macOS only for now)."""
    if sys.platform == "darwin":
        # System fonts including Helvetica, Arial, Geneva live here.
        return "/System/Library/Fonts"
    return None


def burn_subtitles(
    input_video: Path,
    ass_file: Path,
    output_path: Path,
    quality: str = "normal",
    use_hw: bool = False,
    return_stderr: bool = False,
) -> "Path | Tuple[Path, str]":
    """Run a one-shot FFmpeg pass that burns ASS subtitles into `input_video`.

    Args:
        input_video: source MP4 (typically the output of `render_video`).
        ass_file: subtitle file produced by `app.animated_subs`. The
            file must already exist on disk; we CD into its directory
            and pass it to FFmpeg as a basename.
        output_path: where to write the new MP4 with embedded subs.
        quality: same presets as `render_video`.
        use_hw: enable Mac videotoolbox hardware encoder.

    Raises:
        FFmpegError: if the installed FFmpeg lacks the `ass` filter
            (i.e. was built without libass), with a helpful hint.
    """
    check_ffmpeg_available()

    # Pre-flight: this whole feature needs libass. Without a clear
    # check, FFmpeg would emit "No such filter: 'ass'" which is
    # cryptic for non-developers.
    if not has_filter("ass"):
        raise FFmpegError(
            "Твой FFmpeg собран без поддержки субтитров (libass).\n"
            "Это не баг приложения — нужно переустановить FFmpeg.\n"
            "В Терминале выполни:\n"
            "    brew reinstall ffmpeg\n"
            "После этого попробуй ещё раз."
        )

    if quality not in QUALITY_PRESETS:
        raise ValueError(
            f"Unknown quality {quality!r}. Choose: {list(QUALITY_PRESETS)}"
        )
    if not input_video.exists():
        raise FileNotFoundError(input_video)
    if not ass_file.exists():
        raise FileNotFoundError(ass_file)

    cmd = build_burn_subs_cmd(
        input_video=input_video,
        ass_filename=ass_file.name,   # basename only — avoid path escaping
        output_path=output_path,
        quality=QUALITY_PRESETS[quality],
        use_hw=use_hw,
        fontsdir=_default_fontsdir(),
    )
    # Crucial: cwd is the directory containing the .ass file, so the
    # filter sees just a basename and doesn't have to parse a path.
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=str(ass_file.parent),
    )
    if result.returncode != 0:
        raise FFmpegError(f"Burn-subs failed:\n{result.stderr.strip()}")
    if return_stderr:
        return output_path, result.stderr
    return output_path


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

ProgressCallback = Callable[[int, int], None]


def render_video(
    edl: EditDecisionList,
    source_video: Path,
    output_path: Path,
    work_dir: Path,
    quality: str = "normal",
    use_hw: bool = False,
    cleanup_parts: bool = True,
    progress_callback: Optional[ProgressCallback] = None,
) -> Path:
    """Render the edited timeline as a single MP4.

    Args:
        edl: EditDecisionList — its `clips` list defines what to keep.
        source_video: the original video file.
        output_path: where to write the final MP4.
        work_dir: scratch directory for intermediate part-files.
        quality: "draft" | "normal" | "high".
        use_hw: if True, use Mac videotoolbox (faster, lower quality).
        cleanup_parts: delete the parts/ subfolder when done.
        progress_callback: called as (current_clip_idx, total_clips)
            after each clip is rendered.

    Returns:
        `output_path` (for convenience).

    Raises:
        FFmpegError: if any underlying ffmpeg call returns non-zero.
        ValueError: if `quality` isn't a known preset, or the EDL has
            no clips to render.
    """
    check_ffmpeg_available()

    if quality not in QUALITY_PRESETS:
        raise ValueError(
            f"Unknown quality {quality!r}. Choose: {list(QUALITY_PRESETS)}"
        )
    if not edl.clips:
        raise ValueError("EDL has no clips — nothing to render.")

    q = QUALITY_PRESETS[quality]
    parts_dir = work_dir / f"{source_video.stem}__render_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    list_file = parts_dir / "concat.txt"
    list_lines: List[str] = []

    total = len(edl.clips)
    for i, clip in enumerate(edl.clips):
        part = parts_dir / f"part_{i:04d}.mp4"
        cmd = build_clip_cmd(
            source_video=source_video,
            clip_start=clip.source_start,
            clip_end=clip.source_end,
            out_part=part,
            quality=q,
            use_hw=use_hw,
        )
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise FFmpegError(
                f"Clip {i+1}/{total} render failed:\n{result.stderr.strip()}"
            )
        # concat demuxer wants relative or escaped paths — use names only
        list_lines.append(f"file '{part.name}'")
        if progress_callback:
            progress_callback(i + 1, total)

    # Write the concat list file
    list_file.write_text("\n".join(list_lines), encoding="utf-8")

    # Final concat pass
    cmd = build_concat_cmd(list_file=list_file, output_path=output_path)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise FFmpegError(f"Concat failed:\n{result.stderr.strip()}")

    if cleanup_parts:
        shutil.rmtree(parts_dir, ignore_errors=True)

    return output_path
