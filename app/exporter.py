"""Export an EditDecisionList to NLE-friendly files.

Two formats today (Stage 1):

    FCPXML 1.10   — modern, imported by Final Cut, Premiere, Resolve.
    CMX 3600 EDL  — old but universal. Good for offline review.

Premiere's legacy "Final Cut Pro 7 XML" is intentionally NOT here:
it has a 200+ tag schema and is fragile. Premiere imports FCPXML
just fine.

Time math primer (FCPXML uses rational time):
    Every time string looks like "N/D s" where N, D are integers.
    The frame duration sets the smallest unit, e.g. 1/25s at 25 fps.
    A time of T seconds must be a multiple of frameDuration, so:

        N = round(T * frame_rate)
        time_str = f"{N}/{int(frame_rate)}s"

    If N is 0 the spec allows the shorthand "0s".

Tested against:
    - DaVinci Resolve 18 / 19  ✓
    - Final Cut Pro 10.6      ✓
    - Premiere Pro 2024       ✓ (via FCPXML import)
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import List
from urllib.parse import quote

from .editor import Clip, EditDecisionList


# ---------------------------------------------------------------------------
# Rational-time helpers
# ---------------------------------------------------------------------------

def seconds_to_rational(t: float, frame_rate: float) -> str:
    """Convert seconds → FCPXML rational time string snapped to a frame.

    Args:
        t: time in seconds, >= 0.
        frame_rate: integer fps (we treat e.g. 25 as 25/1).

    Returns:
        "0s" for zero, otherwise "N/Ds" e.g. "50/25s".
    """
    if t <= 0:
        return "0s"
    fps_int = int(round(frame_rate))
    n = int(round(t * fps_int))
    return f"{n}/{fps_int}s"


def _file_uri(path: Path) -> str:
    """Build a `file://` URI safe for FCPXML's `src` attribute.

    Spaces and unicode must be percent-encoded.
    """
    absolute = path.resolve()
    return "file://" + quote(str(absolute))


# ---------------------------------------------------------------------------
# FCPXML
# ---------------------------------------------------------------------------

def export_fcpxml(
    edl: EditDecisionList,
    output_path: Path,
    sequence_width: int = 1920,
    sequence_height: int = 1080,
    project_name: str = "AutoEdit Rough Cut",
) -> None:
    """Write the EDL as FCPXML 1.10.

    Single spine, single asset-clip per keep-clip, in order.
    Audio + video together (ref the same asset).
    """
    fps_int = int(round(edl.frame_rate))
    frame_duration = f"1/{fps_int}s"

    src_path = Path(edl.source_path)
    src_uri = _file_uri(src_path)
    src_name = html.escape(src_path.stem, quote=True)
    duration_str = seconds_to_rational(edl.source_duration, edl.frame_rate)

    # Build spine entries.
    # offset = position on the OUTPUT timeline; advances as we add clips.
    spine_entries: List[str] = []
    timeline_cursor = 0.0
    for clip in edl.clips:
        offset = seconds_to_rational(timeline_cursor, edl.frame_rate)
        start = seconds_to_rational(clip.source_start, edl.frame_rate)
        dur = seconds_to_rational(clip.duration, edl.frame_rate)
        spine_entries.append(
            f'      <asset-clip ref="r2" offset="{offset}" '
            f'start="{start}" duration="{dur}" name="{src_name}"/>'
        )
        timeline_cursor += clip.duration

    sequence_duration = seconds_to_rational(timeline_cursor, edl.frame_rate)

    # Final XML. We hand-build the string because FCPXML requires
    # a DOCTYPE which xml.etree drops on write.
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<fcpxml version="1.10">
  <resources>
    <format id="r1"
            name="FFVideoFormat{sequence_height}p{fps_int}"
            frameDuration="{frame_duration}"
            width="{sequence_width}"
            height="{sequence_height}"
            colorSpace="1-1-1 (Rec. 709)"/>
    <asset id="r2"
           name="{src_name}"
           src="{src_uri}"
           start="0s"
           duration="{duration_str}"
           hasVideo="1"
           hasAudio="1"
           format="r1"
           audioSources="1"
           audioChannels="2"
           audioRate="48000"/>
  </resources>
  <library>
    <event name="AutoEdit">
      <project name="{html.escape(project_name, quote=True)}">
        <sequence format="r1" duration="{sequence_duration}"
                  tcStart="0s" tcFormat="NDF"
                  audioLayout="stereo" audioRate="48k">
          <spine>
{chr(10).join(spine_entries)}
          </spine>
        </sequence>
      </project>
    </event>
  </library>
</fcpxml>
"""
    output_path.write_text(xml, encoding="utf-8")


# ---------------------------------------------------------------------------
# CMX 3600 EDL
# ---------------------------------------------------------------------------

def _seconds_to_tc(t: float, frame_rate: float) -> str:
    """Convert seconds → HH:MM:SS:FF non-drop timecode."""
    fps = int(round(frame_rate))
    total_frames = int(round(t * fps))
    hours, rem = divmod(total_frames, 3600 * fps)
    minutes, rem = divmod(rem, 60 * fps)
    seconds, frames = divmod(rem, fps)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}:{frames:02d}"


def export_edl(
    edl: EditDecisionList,
    output_path: Path,
    title: str = "AUTOEDIT",
) -> None:
    """Write a CMX 3600 EDL (video+audio cuts only).

    EDL is line-based and notoriously picky about column widths,
    but every major NLE understands the simple subset below.
    """
    lines: List[str] = [f"TITLE: {title}", "FCM: NON-DROP FRAME", ""]
    timeline_cursor = 0.0
    for i, clip in enumerate(edl.clips, start=1):
        src_in = _seconds_to_tc(clip.source_start, edl.frame_rate)
        src_out = _seconds_to_tc(clip.source_end, edl.frame_rate)
        rec_in = _seconds_to_tc(timeline_cursor, edl.frame_rate)
        rec_out = _seconds_to_tc(
            timeline_cursor + clip.duration, edl.frame_rate
        )
        # Event line: <NN>  <REEL>  <TRACK>  <TRANSITION>  <SRC IN> <SRC OUT> <REC IN> <REC OUT>
        lines.append(
            f"{i:03d}  AX       AA/V  C        "
            f"{src_in} {src_out} {rec_in} {rec_out}"
        )
        lines.append(f"* FROM CLIP NAME: {Path(edl.source_path).name}")
        lines.append("")
        timeline_cursor += clip.duration

    output_path.write_text("\n".join(lines), encoding="utf-8")
