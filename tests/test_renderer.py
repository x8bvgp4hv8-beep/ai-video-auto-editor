"""Tests for the video renderer.

We mock out `subprocess.run` so the tests don't actually invoke FFmpeg.
Goal here is to verify the FFmpeg commands are built correctly and the
orchestration (parts → concat → cleanup) does what we expect.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.editor import Clip, EditDecisionList
from app.renderer import (
    QUALITY_PRESETS,
    build_burn_subs_cmd,
    build_clip_cmd,
    build_concat_cmd,
    has_filter,
    render_video,
)


# ---------------------------------------------------------------------------
# build_clip_cmd
# ---------------------------------------------------------------------------

def test_build_clip_cmd_uses_libx264_by_default():
    cmd = build_clip_cmd(
        source_video=Path("/x/video.mp4"),
        clip_start=1.5,
        clip_end=5.0,
        out_part=Path("/tmp/part_0001.mp4"),
        quality=QUALITY_PRESETS["normal"],
        use_hw=False,
    )
    assert cmd[0] == "ffmpeg"
    assert "-c:v" in cmd
    libx_idx = cmd.index("-c:v") + 1
    assert cmd[libx_idx] == "libx264"
    # CRF for "normal" preset is 23
    assert "23" in cmd
    # Both -ss and -to set
    assert "-ss" in cmd
    assert "-to" in cmd


def test_build_clip_cmd_hardware_uses_videotoolbox():
    cmd = build_clip_cmd(
        source_video=Path("/x/v.mp4"),
        clip_start=0.0,
        clip_end=1.0,
        out_part=Path("/tmp/p.mp4"),
        quality=QUALITY_PRESETS["normal"],
        use_hw=True,
    )
    assert "h264_videotoolbox" in cmd
    # videotoolbox path doesn't use -crf
    assert "-crf" not in cmd


def test_build_clip_cmd_negative_start_clamped():
    cmd = build_clip_cmd(
        source_video=Path("/x/v.mp4"),
        clip_start=-0.5,  # invalid, should clamp to 0
        clip_end=1.0,
        out_part=Path("/tmp/p.mp4"),
        quality=QUALITY_PRESETS["normal"],
    )
    ss_idx = cmd.index("-ss") + 1
    assert float(cmd[ss_idx]) == 0.0


def test_quality_presets_have_expected_keys():
    assert set(QUALITY_PRESETS.keys()) == {"draft", "normal", "high"}
    assert QUALITY_PRESETS["draft"].crf > QUALITY_PRESETS["normal"].crf
    assert QUALITY_PRESETS["high"].crf < QUALITY_PRESETS["normal"].crf


# ---------------------------------------------------------------------------
# build_concat_cmd
# ---------------------------------------------------------------------------

def test_build_concat_cmd_uses_stream_copy():
    cmd = build_concat_cmd(Path("/tmp/list.txt"), Path("/tmp/out.mp4"))
    assert "-f" in cmd and "concat" in cmd
    assert "-c" in cmd and "copy" in cmd
    assert str(Path("/tmp/out.mp4")) in cmd


def test_build_burn_subs_cmd_uses_ass_filter_with_named_option():
    cmd = build_burn_subs_cmd(
        input_video=Path("/tmp/in.mp4"),
        ass_filename="subs.ass",
        output_path=Path("/tmp/out.mp4"),
        quality=QUALITY_PRESETS["normal"],
    )
    vf_idx = cmd.index("-vf") + 1
    # MUST use `ass=filename=...` — survives both FFmpeg 7.x's stricter
    # parser AND Homebrew builds that don't ship the `subtitles` filter.
    assert cmd[vf_idx] == "ass=filename=subs.ass"
    # Audio is stream-copied (no re-encode)
    a_codec_idx = cmd.index("-c:a") + 1
    assert cmd[a_codec_idx] == "copy"


def test_build_burn_subs_cmd_rejects_path_in_filename():
    """Regression test — basename only, no directory parts."""
    with pytest.raises(ValueError, match="basename"):
        build_burn_subs_cmd(
            input_video=Path("/tmp/in.mp4"),
            ass_filename="/tmp/subs.ass",
            output_path=Path("/tmp/out.mp4"),
            quality=QUALITY_PRESETS["normal"],
        )


def test_build_burn_subs_cmd_passes_just_basename():
    """Filter should NEVER contain a directory part."""
    cmd = build_burn_subs_cmd(
        input_video=Path("/tmp/in.mp4"),
        ass_filename="weird_name_with-stuff.ass",
        output_path=Path("/tmp/out.mp4"),
        quality=QUALITY_PRESETS["normal"],
    )
    vf_idx = cmd.index("-vf") + 1
    assert "/" not in cmd[vf_idx]
    assert cmd[vf_idx] == "ass=filename=weird_name_with-stuff.ass"


def test_build_burn_subs_cmd_uses_named_option_form():
    """Regression test for FFmpeg 7.x: explicit `filename=...` is required.

    The short positional form (e.g. ``subtitles=path.ass``) breaks
    silently with 'No option name near ...' in newer FFmpeg builds.
    We always emit the named-option form.
    """
    cmd = build_burn_subs_cmd(
        input_video=Path("/tmp/in.mp4"),
        ass_filename="s.ass",
        output_path=Path("/tmp/out.mp4"),
        quality=QUALITY_PRESETS["normal"],
    )
    vf_idx = cmd.index("-vf") + 1
    assert "filename=" in cmd[vf_idx]


# ---------------------------------------------------------------------------
# render_video orchestration
# ---------------------------------------------------------------------------

def _edl(tmp_video: Path) -> EditDecisionList:
    return EditDecisionList(
        source_path=str(tmp_video),
        source_duration=10.0,
        frame_rate=25.0,
        removals=[],
        clips=[Clip(0.0, 2.0), Clip(3.0, 5.0), Clip(5.5, 10.0)],
    )


def test_render_video_invokes_ffmpeg_once_per_clip_plus_concat(tmp_path):
    src = tmp_path / "video.mp4"
    src.write_bytes(b"")
    out = tmp_path / "out.mp4"
    edl = _edl(src)

    progress_calls = []

    def _on(done: int, total: int) -> None:
        progress_calls.append((done, total))

    with patch("app.renderer.subprocess.run") as mock_run, \
         patch("app.renderer.check_ffmpeg_available"):
        # Pretend ffmpeg always succeeded.
        mock_run.return_value = MagicMock(returncode=0, stderr="")
        render_video(
            edl=edl,
            source_video=src,
            output_path=out,
            work_dir=tmp_path,
            quality="normal",
            cleanup_parts=False,
            progress_callback=_on,
        )
        # 3 clip-renders + 1 concat = 4 ffmpeg calls
        assert mock_run.call_count == 4
        # Progress was reported for each clip
        assert progress_calls == [(1, 3), (2, 3), (3, 3)]


def test_render_video_rejects_unknown_quality(tmp_path):
    src = tmp_path / "video.mp4"
    src.write_bytes(b"")
    with pytest.raises(ValueError, match="Unknown quality"):
        render_video(
            edl=_edl(src),
            source_video=src,
            output_path=tmp_path / "out.mp4",
            work_dir=tmp_path,
            quality="ultra",
        )


def test_render_video_rejects_empty_clips(tmp_path):
    src = tmp_path / "video.mp4"
    src.write_bytes(b"")
    edl = EditDecisionList(
        source_path=str(src), source_duration=1.0, frame_rate=25.0,
        removals=[], clips=[],
    )
    with pytest.raises(ValueError, match="no clips"):
        render_video(
            edl=edl,
            source_video=src,
            output_path=tmp_path / "out.mp4",
            work_dir=tmp_path,
        )


def test_has_filter_parses_ffmpeg_filters_output():
    """Mock the ffmpeg -filters call and check we find 'ass' correctly."""
    sample_output = (
        "Filters:\n"
        "  T.. acrossover       AV->A   Split audio stream\n"
        "  T.. ass              V->V    Render ASS subtitles\n"
        "  T.. atempo           A->A    Adjust audio tempo\n"
    )
    with patch("app.renderer.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout=sample_output, stderr="")
        assert has_filter("ass") is True
        assert has_filter("acrossover") is True
        assert has_filter("subtitles") is False  # absent in our sample
        assert has_filter("totally_made_up") is False


def test_burn_subtitles_clear_error_when_ass_filter_missing(tmp_path):
    """Without libass, give a friendly hint instead of cryptic FFmpeg output."""
    from app.utils import FFmpegError
    ass = tmp_path / "subs.ass"
    ass.write_text("dummy", encoding="utf-8")
    src = tmp_path / "in.mp4"
    src.write_bytes(b"")
    out = tmp_path / "out.mp4"

    with patch("app.renderer.check_ffmpeg_available"), \
         patch("app.renderer.has_filter", return_value=False):
        from app.renderer import burn_subtitles
        with pytest.raises(FFmpegError, match="libass"):
            burn_subtitles(src, ass, out)


def test_render_video_raises_on_ffmpeg_failure(tmp_path):
    from app.utils import FFmpegError
    src = tmp_path / "video.mp4"
    src.write_bytes(b"")
    with patch("app.renderer.subprocess.run") as mock_run, \
         patch("app.renderer.check_ffmpeg_available"):
        mock_run.return_value = MagicMock(returncode=1, stderr="oops")
        with pytest.raises(FFmpegError, match="render failed"):
            render_video(
                edl=_edl(src),
                source_video=src,
                output_path=tmp_path / "out.mp4",
                work_dir=tmp_path,
            )
