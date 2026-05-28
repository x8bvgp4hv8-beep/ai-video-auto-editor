"""Speech-to-text via faster-whisper.

WHY faster-whisper (not openai/whisper):
    - 4× faster on CPU, identical quality
    - int8 quantization works out of the box
    - returns word-level timestamps natively

WHY word-level timestamps (vs segment-level only):
    Pause detection needs to know exactly when each word
    starts and ends — segment-level (~5–15s chunks) is far
    too coarse.

WHY hallucination filtering:
    Whisper was trained on YouTube + audiobook captions. When it
    hears silence or noise, it sometimes "remembers" common
    captions and outputs them — "Thanks for watching", "Subscribe",
    or notorious Russian-language artifacts like
    "Редактор субтитров А.Семкин". We filter these out, and also
    enable Silero VAD upstream so Whisper doesn't even SEE silent
    regions.

Data model:
    Word and Segment are simple dataclasses convertible to
    JSON via dataclasses.asdict. We deliberately avoid pydantic
    here to keep dependencies light.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional


@dataclass
class Word:
    """One transcribed word with timing."""
    start: float
    end: float
    text: str
    confidence: float = 1.0


@dataclass
class Segment:
    """A logical chunk of speech (Whisper groups words into segments)."""
    start: float
    end: float
    text: str
    words: List[Word] = field(default_factory=list)


@dataclass
class TranscriptionResult:
    """Top-level result returned from `transcribe`."""
    language: str            # detected (or forced) language code, e.g. "ru"
    language_probability: float
    duration: float          # seconds, as reported by Whisper
    segments: List[Segment]

    def all_words(self) -> List[Word]:
        """Flatten segments → list of words (handy for pause detection)."""
        return [w for seg in self.segments for w in seg.words]

    def to_json(self) -> str:
        """Serialize to pretty UTF-8 JSON."""
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Known Whisper hallucinations — sub-strings (lowercased) that, when they
# make up most of a segment's text, mean "Whisper was hallucinating".
#
# Sources: Whisper YouTube-caption training set. Adding entries here is
# safe — the worst case is dropping a legit segment that exactly says
# "thanks for watching", which is rare in everyday footage.
# ---------------------------------------------------------------------------

HALLUCINATION_PHRASES: List[str] = [
    # English YouTube boilerplate
    "thanks for watching",
    "thank you for watching",
    "subscribe to my channel",
    "subscribe and like",
    "don't forget to subscribe",
    "see you next time",
    "like and subscribe",
    "subtitles by",
    "captions by",
    # Russian common Whisper artifacts
    "продолжение следует",
    "субтитры подготовил",
    "редактор субтитров",
    "корректор",
    "семкин",
    "а.егорова",
    "субтитры сделал",
    # Sound markers Whisper sometimes injects
    "[music]", "[applause]", "[laughter]",
    "♪♪", "♪",
]

# Compile once: lowercase phrase → fragment of segment text we'll match against.
_HALLU_RE = re.compile(
    "|".join(re.escape(p) for p in HALLUCINATION_PHRASES),
    flags=re.IGNORECASE,
)


def is_hallucination(text: str) -> bool:
    """True if a segment text looks like a Whisper hallucination.

    Heuristics:
      - Contains a known boilerplate phrase as a substring.
      - Is very short (<= 4 chars after stripping non-alphanumeric).
      - Is the same character/word repeated many times (zalgo loop).
    """
    s = text.strip().lower()
    if not s:
        return True  # empty segment = no information, drop it
    if _HALLU_RE.search(s):
        return True
    # Short / mostly-punctuation noise.
    alnum = re.sub(r"[^\wа-яА-ЯёЁ]+", "", s)
    if len(alnum) <= 3:
        return True
    # Repeating-word loop: "the the the the the".
    words = s.split()
    if len(words) >= 4 and len(set(words)) <= 2:
        return True
    return False


def filter_hallucinated_segments(segments: List["Segment"]) -> List["Segment"]:
    """Drop segments whose text is almost certainly a Whisper artifact."""
    return [s for s in segments if not is_hallucination(s.text)]


def transcribe(
    audio_path: Path,
    model_size: str = "small",
    language: Optional[str] = None,
    device: str = "auto",
    compute_type: str = "int8",
    progress_print: bool = True,
    drop_hallucinations: bool = True,
) -> TranscriptionResult:
    """Run faster-whisper on an audio file.

    Args:
        audio_path: path to mono 16 kHz WAV (use utils.extract_audio first).
        model_size: tiny / base / small / medium / large-v3.
        language: ISO code ("ru", "en"). None → auto-detect.
        device: "cpu", "cuda", or "auto".
        compute_type: "int8" (CPU), "float16" (GPU), "float32" (max quality).
        progress_print: print "[xx.x%] ..." while transcribing.

    Returns:
        TranscriptionResult with word-level timing.

    Implementation note:
        We import faster-whisper INSIDE the function so importing
        this module does not pay the cost of loading torch/ctranslate2.
        That makes unit-testing the pure-Python parts (editor.py) instant.
    """
    # Lazy import — see docstring.
    from faster_whisper import WhisperModel  # type: ignore

    model = WhisperModel(
        model_size_or_path=model_size,
        device=device,
        compute_type=compute_type,
    )

    # `transcribe` returns a generator + an info struct.
    # We MUST iterate to actually do the work — generators are lazy.
    #
    # Defensive parameters against Whisper hallucinations:
    #   vad_filter=True:
    #       Run Silero VAD upstream. Whisper only sees regions with
    #       actual voice activity — no more "Thanks for watching" on
    #       30 seconds of silence.
    #   condition_on_previous_text=False:
    #       Stop Whisper from anchoring on its own (possibly bad)
    #       previous output. Prevents zalgo loops like "the the the".
    #   no_speech_threshold=0.6:
    #       When Whisper's no-speech probability is >0.6, segment is
    #       discarded. Default; we keep it for transparency.
    segments_iter, info = model.transcribe(
        str(audio_path),
        language=language,
        word_timestamps=True,             # word-level timing
        vad_filter=True,                  # skip silent regions
        vad_parameters={"min_silence_duration_ms": 300},
        condition_on_previous_text=False, # don't anchor on bad context
        no_speech_threshold=0.6,
        beam_size=5,
    )

    out_segments: List[Segment] = []
    for seg in segments_iter:
        words: List[Word] = []
        if seg.words:
            for w in seg.words:
                words.append(Word(
                    start=float(w.start),
                    end=float(w.end),
                    # `w.word` includes leading space from the tokenizer
                    text=w.word.strip(),
                    confidence=float(w.probability) if w.probability is not None else 1.0,
                ))
        out_segments.append(Segment(
            start=float(seg.start),
            end=float(seg.end),
            text=seg.text.strip(),
            words=words,
        ))
        if progress_print:
            pct = (seg.end / info.duration) * 100 if info.duration else 0
            print(f"  [{pct:5.1f}%] {seg.text.strip()[:80]}")

    if drop_hallucinations:
        before = len(out_segments)
        out_segments = filter_hallucinated_segments(out_segments)
        dropped = before - len(out_segments)
        if dropped > 0 and progress_print:
            print(f"  filtered {dropped} hallucinated segment(s)")

    return TranscriptionResult(
        language=info.language,
        language_probability=float(info.language_probability),
        duration=float(info.duration),
        segments=out_segments,
    )


def load_transcript_json(path: Path) -> TranscriptionResult:
    """Inverse of `to_json()`. Useful for re-running editing without
    re-transcribing (transcription is the slow step)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    segments = [
        Segment(
            start=s["start"],
            end=s["end"],
            text=s["text"],
            words=[Word(**w) for w in s["words"]],
        )
        for s in data["segments"]
    ]
    return TranscriptionResult(
        language=data["language"],
        language_probability=data["language_probability"],
        duration=data["duration"],
        segments=segments,
    )
