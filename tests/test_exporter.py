"""Tests for the FCPXML / EDL exporters."""

from __future__ import annotations

from pathlib import Path

from app.editor import Clip, EditDecisionList
from app.exporter import (
    _seconds_to_tc,
    export_edl,
    export_fcpxml,
    seconds_to_rational,
)


# ---------------------------------------------------------------------------
# Rational time
# ---------------------------------------------------------------------------

def test_seconds_to_rational_zero():
    assert seconds_to_rational(0.0, 25) == "0s"


def test_seconds_to_rational_round_seconds():
    assert seconds_to_rational(2.0, 25) == "50/25s"


def test_seconds_to_rational_snaps_to_frame():
    # 0.04s == 1 frame at 25fps
    assert seconds_to_rational(0.04, 25) == "1/25s"


def test_seconds_to_timecode_basic():
    # 1 hour 2 min 3 sec, no frame remainder, at 25fps
    t = 1 * 3600 + 2 * 60 + 3
    assert _seconds_to_tc(t, 25) == "01:02:03:00"


# ---------------------------------------------------------------------------
# FCPXML structural sanity
# ---------------------------------------------------------------------------

def _sample_edl(tmp_video: Path) -> EditDecisionList:
    return EditDecisionList(
        source_path=str(tmp_video),
        source_duration=10.0,
        frame_rate=25.0,
        removals=[],
        clips=[Clip(0.0, 2.0), Clip(3.0, 5.0), Clip(5.5, 10.0)],
    )


def test_export_fcpxml_writes_valid_xml(tmp_path: Path):
    # Fake the source file path
    fake_video = tmp_path / "sample video.mp4"
    fake_video.write_bytes(b"")  # contents irrelevant
    out = tmp_path / "out.fcpxml"

    export_fcpxml(_sample_edl(fake_video), out)
    text = out.read_text(encoding="utf-8")

    # Header
    assert text.startswith('<?xml version="1.0"')
    assert "<!DOCTYPE fcpxml>" in text
    assert '<fcpxml version="1.10">' in text

    # Three asset-clips for our three keep-clips
    assert text.count("<asset-clip") == 3

    # First clip should be offset 0, start 0, duration 2s = 50/25s
    assert 'offset="0s"' in text
    assert 'duration="50/25s"' in text

    # Spaces in filenames must be percent-encoded in the file URI
    assert "sample%20video.mp4" in text


def test_export_edl_writes_cmx_3600(tmp_path: Path):
    fake_video = tmp_path / "intro.mp4"
    fake_video.write_bytes(b"")
    out = tmp_path / "out.edl"

    export_edl(_sample_edl(fake_video), out)
    text = out.read_text(encoding="utf-8")

    assert text.startswith("TITLE:")
    assert "FCM: NON-DROP FRAME" in text
    # 3 numbered events
    assert "001  AX" in text
    assert "002  AX" in text
    assert "003  AX" in text
    # Source filename in comment
    assert "FROM CLIP NAME: intro.mp4" in text
