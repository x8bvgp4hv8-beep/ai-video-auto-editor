"""Central configuration for the AI Video Auto-Editor.

Everything tunable lives here so we never sprinkle "magic numbers"
across the codebase. Later we'll load these from a YAML/UI; for now
plain dataclass defaults are enough.

WHY dataclass:
    - free __init__, __repr__, __eq__
    - easy to override per-run from the CLI
    - mypy/IDEs see the field types

If you're new to Python:
    @dataclass turns a class into a "struct-like" object —
    you list fields with type hints and Python generates the
    boilerplate for you.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


# ---------------------------------------------------------------------------
# Filler-word lists.
# Keep these as plain module-level constants so they're easy to import,
# diff, and replace from a YAML/JSON file later.
# ---------------------------------------------------------------------------

RUSSIAN_FILLERS: List[str] = [
    # Hesitation sounds
    "эээ", "ээ", "э",
    "ммм", "мм", "м-м",
    "аа", "а-а",
    # Discourse particles / parasites
    "ну",
    "короче",
    "это самое",
    "типа",
    "как бы",
    "значит",
    "вот",
    "в общем",
    "в принципе",
    "понимаешь",
    "слушай",
    "как сказать",
    "ну вот",
    "ну как бы",
]

ENGLISH_FILLERS: List[str] = [
    # Hesitation
    "uh", "uhh", "uhhh",
    "um", "umm", "uhm",
    "er", "err",
    "ah", "ahh",
    # Discourse parasites
    "like",
    "you know",
    "i mean",
    "sort of",
    "kind of",
    "basically",
    "literally",
    "actually",
    "right",
    "so",
    "well",
]


@dataclass
class Config:
    """Runtime configuration for one editing pass."""

    # ---- Pause detection -------------------------------------------------
    # Any silence between adjacent words longer than this is treated as a
    # pause and queued for removal. 0.5s is conservative — tweak in tests.
    pause_threshold_sec: float = 0.5

    # Safety padding: when we cut a pause, keep this many seconds on each
    # side so we don't chop the tail of a consonant. Whisper word-timestamps
    # have ~200ms jitter — without padding the cuts feel "snipped".
    cut_padding_sec: float = 0.08

    # FFmpeg silencedetect threshold in dB. Anything quieter is silence.
    # -35 dB suits typical speech; lower (-25) is aggressive; higher
    # (-45) catches breaths/room tone.
    silence_threshold_db: float = -35.0

    # Minimum silence length we even detect. Used for both pause cuts
    # (further filtered by pause_threshold_sec) and filler-snap. Lower
    # = more silence boundaries available for snapping.
    silence_min_duration_sec: float = 0.15

    # Quality v2: when removing a filler, extend the cut to absorb any
    # silence within this window of either edge. Cleaner cuts on the
    # NLE timeline, no clicks. 0 disables snapping.
    filler_snap_window_sec: float = 0.25

    # When two removals are within this gap, merge them into one cut.
    # Bigger value = no tiny "tk-tk-tk" slivers between adjacent fillers
    # and pauses. 0.15s is generous but safe for speech.
    merge_bridge_gap_sec: float = 0.15

    # Drop keep-clips shorter than this — they're nearly always
    # Whisper-timestamp jitter, not real content.
    min_clip_sec: float = 0.25

    # ---- LLM (Stage 2) --------------------------------------------------
    # Enable LLM-based repetition/weak-take detection.
    use_llm: bool = False
    # Provider: "gemini" (free) or "claude" (paid).
    llm_provider: str = "gemini"
    # Model name — None means "provider default" (gemini-2.5-flash or
    # claude-sonnet-4-5). Override via --llm-model.
    llm_model: Optional[str] = None
    llm_chunk_size: int = 60        # segments per chunk
    llm_chunk_overlap: int = 5      # overlap segments between chunks

    # ---- Filler detection ------------------------------------------------
    filler_words: List[str] = field(
        default_factory=lambda: RUSSIAN_FILLERS + ENGLISH_FILLERS
    )

    # If True, we only remove filler when it appears as a STANDALONE word
    # (i.e. surrounded by pauses or sentence boundaries). Off by default
    # because Whisper rarely surrounds them with pauses — but useful if
    # you find we're killing real "like" in "I like coffee".
    fillers_only_when_standalone: bool = False

    # ---- Whisper / faster-whisper ---------------------------------------
    # Model sizes (slowest → fastest): large-v3, medium, small, base, tiny
    # `small` is the sweet spot for RU+EN on a Mac CPU.
    whisper_model_size: str = "small"

    # None = auto-detect language per segment. For known-content speed up:
    # "ru" or "en".
    whisper_language: Optional[str] = None

    # "auto" picks CUDA if available, else CPU. On Mac you get CPU.
    whisper_device: str = "auto"

    # int8 = 4× smaller, 2× faster on CPU, almost identical quality.
    # On NVIDIA GPU switch to "float16".
    whisper_compute_type: str = "int8"

    # ---- Paths ----------------------------------------------------------
    work_dir: Path = field(default_factory=lambda: Path("./work"))

    # ---- Timeline / export ----------------------------------------------
    # Frame rate used in the FCPXML. Most podcast/interview footage is 25
    # or 30. We default to 25 because it's a clean integer for FCPXML's
    # rational time math. Override from CLI if your source is different.
    frame_rate: float = 25.0

    # Resolution declared in the FCPXML. Doesn't change pixels — NLEs use
    # this to set the sequence size. 1080p is a safe default.
    sequence_width: int = 1920
    sequence_height: int = 1080

    # ---- SRT subtitles --------------------------------------------------
    # Emit .srt files (one source-aligned, one edited-aligned).
    write_srt: bool = True
    # Max characters and seconds per subtitle entry. 80/6 is comfortable
    # for general audiences; tighten to 42/4 for shorts/TikTok.
    srt_max_chars: int = 80
    srt_max_duration: float = 6.0
