"""LLM-driven analysis of the transcript (Stage 2).

Detects "semantic noise" that pause + filler removal can't catch:
    - repetitions / sentence restarts
    - self-corrections
    - weak takes vs better takes of the same thought

How it works:

    transcript ─▶ _chunk_segments ─▶ for each chunk:
                                       build_prompt ─▶ Claude API
                                       ─▶ parse_llm_response (with retry on bad JSON)
                                       ─▶ map_items_to_decisions
                                  ─▶ concat → List[RemovalDecision]

The output is just more `RemovalDecision`s with `reason="llm:repetition"`
etc., merged into the existing pipeline by `editor.build_edl`. Nothing
else has to know LLM was involved.

WHY segment-level (not word-level) input/output:
    Word-level would 3-5x the prompt size and confuse Claude with
    timestamp noise. Segments are already coherent chunks of thought.
    We pay a small precision cost — cuts land on segment boundaries
    instead of mid-segment — and we make up for it later with
    snap-to-silence.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from .editor import RemovalDecision
from .transcriber import Segment, TranscriptionResult

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------

VALID_REASONS = (
    "repetition",
    "restart",
    "self_correction",
    "weak_take",
    "filler_phrase",   # multi-word fillers Whisper missed
    "off_topic",
)


@dataclass
class LLMItem:
    """One LLM-flagged interval, addressed by segment indices."""
    start_segment: int
    end_segment: int
    reason: str
    evidence: str = ""

    def to_removal(
        self,
        segments: Sequence[Segment],
        confidence_threshold: float = 0.0,
    ) -> Optional[RemovalDecision]:
        """Map segment-index range → RemovalDecision in seconds."""
        if not (0 <= self.start_segment < len(segments)):
            return None
        if not (0 <= self.end_segment < len(segments)):
            return None
        if self.end_segment < self.start_segment:
            return None
        start_sec = segments[self.start_segment].start
        end_sec = segments[self.end_segment].end
        if end_sec <= start_sec:
            return None
        return RemovalDecision(
            start=float(start_sec),
            end=float(end_sec),
            reason=f"llm:{self.reason}",
        )


@dataclass
class Chunk:
    """A contiguous slice of segments sent to the LLM as one prompt.

    `global_offset` is the index of `segments[0]` in the original
    transcript — we need it to translate LLM's local segment indices
    back to global ones.
    """
    global_offset: int
    segments: List[Segment]


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_segments(
    segments: Sequence[Segment],
    chunk_size: int = 60,
    overlap: int = 5,
) -> List[Chunk]:
    """Split segments into overlapping windows.

    Why overlap: a "restart" might span the boundary; without overlap
    we'd see only one half and miss the pattern.

    Args:
        segments: full transcript segments.
        chunk_size: max segments per chunk.
        overlap: segments shared with the next chunk.

    Returns:
        List of Chunk objects ordered by start.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")

    out: List[Chunk] = []
    n = len(segments)
    i = 0
    while i < n:
        end = min(i + chunk_size, n)
        out.append(Chunk(global_offset=i, segments=list(segments[i:end])))
        if end >= n:
            break
        i = end - overlap
    return out


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

# The prompt is intentionally short and example-driven.
SYSTEM_PROMPT = """You are an expert video editor's assistant.
You receive a transcript of a talking-head video, segment by segment.
Your job: find segments that should be CUT because they're semantic noise.

Cut these:
- repetition: the speaker says the same thing twice in a row; cut the FIRST take if the second is cleaner.
- restart: speaker starts a sentence, abandons it, and starts over.
- self_correction: speaker corrects themselves; cut the wrong version, keep the corrected one.
- weak_take: a take cluttered with hesitation, lost train of thought, and there's a cleaner take of the same idea nearby.
- filler_phrase: a multi-word filler that adds nothing ("в общем", "ну как сказать", "you know what I mean").
- off_topic: a clear digression that breaks the flow.

DO NOT cut:
- single-word fillers (handled separately).
- pauses (handled separately).
- meaningful content even if imperfectly phrased.
- anything you're unsure about.

When in doubt: KEEP IT. We err on the side of less aggressive cuts.

Return STRICT JSON only, no prose, no markdown fences. Schema:
{
  "removals": [
    {"start_segment": <int>, "end_segment": <int>, "reason": "<one of the labels above>", "evidence": "<short reason in English>"}
  ]
}

Indices refer to the [N] numbers in the input. Inclusive on both ends.
If nothing should be cut, return {"removals": []}.
"""


def build_user_prompt(chunk: Chunk, language_hint: str = "") -> str:
    """Format chunk segments into the prompt body."""
    lines = []
    if language_hint:
        lines.append(f"Language: {language_hint}")
        lines.append("")
    lines.append("Transcript segments:")
    for i, seg in enumerate(chunk.segments):
        # Local index within the chunk (0..len-1). The mapping back to
        # global index happens via chunk.global_offset.
        text = seg.text.strip().replace("\n", " ")
        lines.append(f"[{i}] ({seg.start:.2f}-{seg.end:.2f}) {text}")
    lines.append("")
    lines.append("Return JSON only.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Response parsing (the hardest part, has its own tests)
# ---------------------------------------------------------------------------

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


class LLMParseError(ValueError):
    """Could not extract valid JSON from the LLM response."""


def extract_json_blob(text: str) -> str:
    """Heuristically pull a JSON object out of free-form LLM output.

    Handles three common cases:
      - clean JSON  → return as-is
      - JSON wrapped in markdown ```json fences
      - JSON with prose before/after
    """
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped

    # ```json ... ``` or ``` ... ```
    fence_match = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL
    )
    if fence_match:
        return fence_match.group(1)

    # Greedy first-{-to-last-}
    m = _JSON_OBJECT_RE.search(text)
    if m:
        return m.group(0)

    raise LLMParseError("No JSON object found in response")


def parse_llm_response(text: str) -> List[LLMItem]:
    """Parse the JSON body into LLMItem list. Raises LLMParseError on failure."""
    blob = extract_json_blob(text)
    try:
        data: Any = json.loads(blob)
    except json.JSONDecodeError as e:
        raise LLMParseError(f"Invalid JSON: {e}") from e

    if not isinstance(data, dict) or "removals" not in data:
        raise LLMParseError("Response missing top-level 'removals' key")

    raw_items = data["removals"]
    if not isinstance(raw_items, list):
        raise LLMParseError("'removals' is not a list")

    items: List[LLMItem] = []
    for i, raw in enumerate(raw_items):
        if not isinstance(raw, dict):
            log.warning("Skipping non-object removal #%d: %r", i, raw)
            continue
        try:
            start = int(raw["start_segment"])
            end = int(raw["end_segment"])
            reason = str(raw.get("reason", "")).strip().lower()
            evidence = str(raw.get("evidence", "")).strip()
        except (KeyError, TypeError, ValueError) as e:
            log.warning("Skipping malformed removal #%d (%s): %r", i, e, raw)
            continue
        if reason not in VALID_REASONS:
            log.warning("Skipping unknown reason %r in removal #%d", reason, i)
            continue
        items.append(LLMItem(
            start_segment=start,
            end_segment=end,
            reason=reason,
            evidence=evidence,
        ))
    return items


def map_items_to_decisions(
    items: Sequence[LLMItem],
    chunk: Chunk,
    full_segments: Sequence[Segment],
) -> List[RemovalDecision]:
    """Translate LLMItem (local chunk indices) → RemovalDecision (seconds).

    `chunk.global_offset` lets us find the absolute segment in the
    transcript.
    """
    out: List[RemovalDecision] = []
    chunk_n = len(chunk.segments)
    for it in items:
        if not (0 <= it.start_segment < chunk_n and 0 <= it.end_segment < chunk_n):
            log.warning(
                "Item out of chunk range (start=%d, end=%d, size=%d): dropping",
                it.start_segment, it.end_segment, chunk_n,
            )
            continue
        absolute = LLMItem(
            start_segment=it.start_segment + chunk.global_offset,
            end_segment=it.end_segment + chunk.global_offset,
            reason=it.reason,
            evidence=it.evidence,
        )
        decision = absolute.to_removal(full_segments)
        if decision is not None:
            out.append(decision)
    return out


# ---------------------------------------------------------------------------
# Provider-agnostic base class
# ---------------------------------------------------------------------------

# Default model per provider — beginner-friendly choices that are cheap
# (Claude) or free (Gemini).
DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-5"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


class BaseAnalyzer:
    """Shared chunking → prompt → parse → map → retry logic.

    Subclasses only have to implement `call_llm(user_prompt) -> str` and
    pick a default model. Everything else (the actually-hard parts) lives
    here, so adding a new provider takes ~20 lines.
    """

    DEFAULT_MODEL: str = ""  # overridden by subclasses

    def __init__(
        self,
        model: Optional[str] = None,
        max_retries: int = 2,
        retry_delay_sec: float = 1.5,
    ) -> None:
        self.model = model or self.DEFAULT_MODEL
        self.max_retries = max_retries
        self.retry_delay_sec = retry_delay_sec

    # --- to be implemented by subclasses ------------------------------------
    def call_llm(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None,
    ) -> str:  # pragma: no cover - abstract
        """One round-trip to the LLM.

        Args:
            user_prompt: user-message content.
            system_prompt: override the analyzer's default system prompt
                for this call. When None, uses the module-level
                SYSTEM_PROMPT (the Stage-2 "find removals" instruction).
                Other features (highlights, future modes) pass their
                own system prompt here.
        """
        raise NotImplementedError("Subclass must implement call_llm")

    # --- shared logic -------------------------------------------------------
    def analyze_chunk(self, chunk: Chunk, language_hint: str = "") -> List[LLMItem]:
        """Send one chunk to the LLM, parse + retry on bad JSON."""
        prompt = build_user_prompt(chunk, language_hint=language_hint)
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                raw = self.call_llm(prompt)
                return parse_llm_response(raw)
            except LLMParseError as e:
                last_err = e
                log.warning(
                    "Chunk @ %d: LLM JSON parse failed (attempt %d/%d): %s",
                    chunk.global_offset, attempt + 1, self.max_retries + 1, e,
                )
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay_sec)
                    prompt = build_user_prompt(chunk, language_hint=language_hint) + (
                        "\n\nIMPORTANT: previous response was not valid JSON. "
                        "Respond with JSON only, no prose, no markdown fences."
                    )
        log.error(
            "Chunk @ %d: giving up after retries. Last error: %s",
            chunk.global_offset, last_err,
        )
        return []

    def analyze_transcript(
        self,
        transcript: TranscriptionResult,
        chunk_size: int = 60,
        overlap: int = 5,
        progress_print: bool = True,
    ) -> List[RemovalDecision]:
        """Full pipeline: chunk → analyze → map → list of RemovalDecisions."""
        chunks = chunk_segments(
            transcript.segments,
            chunk_size=chunk_size,
            overlap=overlap,
        )
        if progress_print:
            print(
                f"  LLM: {len(chunks)} chunk(s) over "
                f"{len(transcript.segments)} segments "
                f"({self.__class__.__name__} / {self.model})"
            )

        all_decisions: List[RemovalDecision] = []
        for i, chunk in enumerate(chunks):
            if progress_print:
                print(
                    f"  LLM: chunk {i+1}/{len(chunks)} "
                    f"(segments {chunk.global_offset}…"
                    f"{chunk.global_offset + len(chunk.segments) - 1})"
                )
            items = self.analyze_chunk(chunk, language_hint=transcript.language)
            decisions = map_items_to_decisions(items, chunk, transcript.segments)
            all_decisions.extend(decisions)
        return all_decisions


# ---------------------------------------------------------------------------
# Anthropic / Claude
# ---------------------------------------------------------------------------

class ClaudeAnalyzer(BaseAnalyzer):
    """Claude API wrapper. Needs ANTHROPIC_API_KEY in env or as kwarg."""

    DEFAULT_MODEL = DEFAULT_CLAUDE_MODEL

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_retries: int = 2,
        retry_delay_sec: float = 1.5,
    ) -> None:
        super().__init__(
            model=model, max_retries=max_retries, retry_delay_sec=retry_delay_sec
        )
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY missing. Set it in your environment or .env "
                "(see .env.example) or pass api_key=... directly."
            )
        self._client = None

    def _get_client(self):
        if self._client is None:
            from anthropic import Anthropic  # lazy import
            self._client = Anthropic(api_key=self.api_key)
        return self._client

    def call_llm(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        client = self._get_client()
        resp = client.messages.create(
            model=self.model,
            max_tokens=2000,
            system=system_prompt or SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )
        parts = []
        for block in resp.content:
            if getattr(block, "type", None) == "text":
                parts.append(block.text)
        return "".join(parts)


# ---------------------------------------------------------------------------
# Google Gemini (free tier)
# ---------------------------------------------------------------------------

class GeminiAnalyzer(BaseAnalyzer):
    """Google Gemini API wrapper.

    Free tier: 15 req/min, ~1500 req/day on gemini-2.5-flash, no card.
    Needs GEMINI_API_KEY (preferred) or GOOGLE_API_KEY in env.

    Uses `response_mime_type="application/json"` so Gemini returns
    structured JSON without us having to wrestle markdown fences —
    parse_llm_response is still applied as a belt-and-suspenders.
    """

    DEFAULT_MODEL = DEFAULT_GEMINI_MODEL

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_retries: int = 2,
        retry_delay_sec: float = 1.5,
    ) -> None:
        super().__init__(
            model=model, max_retries=max_retries, retry_delay_sec=retry_delay_sec
        )
        self.api_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )
        if not self.api_key:
            raise RuntimeError(
                "GEMINI_API_KEY missing. Get a free key at "
                "https://aistudio.google.com/app/apikey, then put it in your "
                ".env as `GEMINI_API_KEY=...` (or `GOOGLE_API_KEY=...`)."
            )
        self._model_obj = None

    def _get_model(self, system_instruction: str = SYSTEM_PROMPT):
        """Return a GenerativeModel bound to a specific system instruction.

        We cache the *default* model (with Stage-2 SYSTEM_PROMPT) so the
        common path stays fast. Calls that override the system prompt
        (e.g. highlights extraction) get a fresh model instance — the
        cost is one HTTP-less object construction, no extra API calls.
        """
        import google.generativeai as genai  # lazy import
        genai.configure(api_key=self.api_key)
        generation_config = {
            "response_mime_type": "application/json",
            "temperature": 0.2,
            "max_output_tokens": 2000,
        }
        if system_instruction == SYSTEM_PROMPT:
            if self._model_obj is None:
                self._model_obj = genai.GenerativeModel(
                    model_name=self.model,
                    system_instruction=system_instruction,
                    generation_config=generation_config,
                )
            return self._model_obj
        # Custom system prompt — build a one-shot model. Cheap (no I/O).
        return genai.GenerativeModel(
            model_name=self.model,
            system_instruction=system_instruction,
            generation_config=generation_config,
        )

    def call_llm(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        model = self._get_model(system_instruction=system_prompt or SYSTEM_PROMPT)
        resp = model.generate_content(user_prompt)
        # Gemini may return empty parts on safety-block. Coerce defensively.
        return (resp.text or "").strip()


# ---------------------------------------------------------------------------
# Provider factory
# ---------------------------------------------------------------------------

PROVIDER_ALIASES = {
    "claude": ClaudeAnalyzer,
    "anthropic": ClaudeAnalyzer,
    "gemini": GeminiAnalyzer,
    "google": GeminiAnalyzer,
}


def get_analyzer(
    provider: str = "gemini",
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> BaseAnalyzer:
    """Build an analyzer for the requested provider.

    Args:
        provider: "gemini" (default, free) or "claude" (paid).
        model: override model name; None = provider default.
        api_key: override API key; None = read from env / .env.

    Raises:
        ValueError: unknown provider.
        RuntimeError: API key missing for the requested provider.
    """
    key = provider.lower().strip()
    if key not in PROVIDER_ALIASES:
        raise ValueError(
            f"Unknown LLM provider {provider!r}. "
            f"Choose one of: {sorted(set(PROVIDER_ALIASES.keys()))}"
        )
    cls = PROVIDER_ALIASES[key]
    return cls(api_key=api_key, model=model)
