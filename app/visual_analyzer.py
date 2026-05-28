"""Visual scene analysis via CLIP embeddings.

For each clip:
    1. Pull N keyframes via FFmpeg.
    2. Embed each keyframe with CLIP (ViT-B-32 by default).
    3. Average them → one 512-dim vector representing the clip.
    4. Tag the clip by matching against a vocabulary of text labels.

Across clips:
    - Compute pairwise similarity.
    - K-means cluster into a few visual groups.
    - The longform planner uses cluster IDs to avoid putting many
      visually-identical clips in a row.

Design choices:
    - sentence-transformers handles the model + tokenizer + GPU/MPS.
      One line: `SentenceTransformer("clip-ViT-B-32")`.
    - Lazy import — the rest of the app must still load if torch isn't
      installed. Visual features are an OPT-IN enhancement.
    - Pure-numpy math (cosine sim, k-means via sklearn) — testable
      without the heavyweight model.
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from .utils import FFmpegError, check_ffmpeg_available

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Default vocab — visual tags we auto-suggest. Mix of English (CLIP was
# trained mostly on English captions) + a few scene types relevant to
# everyday footage. Russian works in CLIP too but English is more robust.
# ---------------------------------------------------------------------------

DEFAULT_VISUAL_TAGS: List[str] = [
    # People / faces
    "a person talking to the camera",
    "a close-up of a face",
    "two people having a conversation",
    "a group of people",
    # Indoor / outdoor
    "an indoor room",
    "outdoor street scene",
    "a kitchen",
    "an office workspace",
    "a cafe or restaurant",
    "a bedroom",
    # Nature / landscape
    "a landscape with sky",
    "a sunset",
    "trees and forest",
    "a body of water",
    "a city street with buildings",
    # Activity / pose
    "POV walking outdoors",
    "POV walking indoors",
    "POV driving in a car",
    "a hand holding an object",
    # Screens / text / things
    "a computer screen",
    "a phone screen",
    "food on a plate",
    "a vehicle",
    # Lighting
    "bright daylight scene",
    "dim or low-light scene",
    "night scene with artificial lights",
]


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class VisualFeatures:
    """Visual fingerprint of one clip."""
    source_path: Path
    keyframe_paths: List[Path] = field(default_factory=list)
    embedding: Optional[np.ndarray] = None    # shape (D,) — clip-mean embedding
    auto_tags: List[str] = field(default_factory=list)
    tag_scores: List[float] = field(default_factory=list)
    cluster_id: int = -1                       # -1 means "not clustered yet"

    @property
    def has_embedding(self) -> bool:
        return self.embedding is not None and self.embedding.size > 0


# ---------------------------------------------------------------------------
# Keyframe extraction (no CLIP needed — pure FFmpeg)
# ---------------------------------------------------------------------------

def extract_keyframes(
    video_path: Path,
    out_dir: Path,
    n: int = 3,
) -> List[Path]:
    """Pull `n` keyframes evenly distributed across the video.

    We use FFmpeg's `-vf select` filter with timestamps spaced across the
    duration. JPEGs are saved as `<stem>_kf_001.jpg`, etc.
    """
    check_ffmpeg_available()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = video_path.stem

    # Get duration first.
    from .utils import get_media_duration
    duration = get_media_duration(video_path)
    if duration <= 0.1:
        return []

    # Position each frame at (i + 0.5) / n of duration — so even with
    # n=1 we get a mid-frame, not a black opening frame.
    timestamps = [(i + 0.5) / n * duration for i in range(n)]
    out_paths: List[Path] = []
    for i, ts in enumerate(timestamps):
        out_path = out_dir / f"{stem}_kf_{i:03d}.jpg"
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{ts:.3f}",
            "-i", str(video_path),
            "-vframes", "1",
            "-q:v", "3",  # JPEG quality (2 = best, 31 = worst)
            str(out_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            log.warning("Keyframe %d failed for %s: %s",
                        i, video_path.name, result.stderr.strip()[:200])
            continue
        if out_path.exists():
            out_paths.append(out_path)
    return out_paths


# ---------------------------------------------------------------------------
# CLIP model — lazy-loaded singleton
# ---------------------------------------------------------------------------

_MODEL_CACHE = {}


def load_clip_model(model_name: str = "clip-ViT-B-32"):
    """Return a cached SentenceTransformer CLIP model.

    Imports sentence-transformers lazily so this module can be imported
    even when the dep isn't installed.
    """
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "sentence-transformers not installed. Run:\n"
            "    pip install -r requirements.txt"
        ) from e
    model = SentenceTransformer(model_name)
    _MODEL_CACHE[model_name] = model
    return model


def encode_images(
    image_paths: Sequence[Path],
    model=None,
    batch_size: int = 8,
) -> np.ndarray:
    """Run CLIP on a list of images → (N, D) embedding matrix.

    Returns an empty (0, 0) array on empty input or model failures.
    """
    if not image_paths:
        return np.empty((0, 0))
    if model is None:
        model = load_clip_model()

    try:
        from PIL import Image  # comes with sentence-transformers
    except ImportError as e:
        raise RuntimeError("PIL/Pillow required for image encoding") from e

    images = [Image.open(str(p)).convert("RGB") for p in image_paths]
    embeddings = model.encode(
        images,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,  # important: lets us use dot product as cosine
    )
    return embeddings


def encode_texts(texts: Sequence[str], model=None) -> np.ndarray:
    """Run CLIP on text labels → (N, D) embeddings."""
    if not texts:
        return np.empty((0, 0))
    if model is None:
        model = load_clip_model()
    return model.encode(
        list(texts),
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )


# ---------------------------------------------------------------------------
# Tag matching — pure numpy math
# ---------------------------------------------------------------------------

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity between rows of a and rows of b.

    Both inputs must already be L2-normalized (which encode_* does
    when normalize_embeddings=True). Then cosine = dot product.
    """
    if a.size == 0 or b.size == 0:
        return np.empty((a.shape[0] if a.ndim > 1 else 0,
                         b.shape[0] if b.ndim > 1 else 0))
    return a @ b.T


def match_tags(
    clip_embedding: np.ndarray,
    tag_embeddings: np.ndarray,
    tag_labels: Sequence[str],
    top_k: int = 3,
    min_score: float = 0.18,
) -> tuple[List[str], List[float]]:
    """Return top-K most similar tags for a single clip embedding.

    Args:
        clip_embedding: shape (D,) — already normalized.
        tag_embeddings: shape (N_tags, D) — already normalized.
        tag_labels: human-readable labels matching tag_embeddings rows.
        top_k: how many tags to return.
        min_score: floor — anything below this is too weak to keep.

    Returns:
        (selected_labels, selected_scores) in descending-similarity order.
    """
    if clip_embedding.size == 0 or tag_embeddings.size == 0:
        return [], []

    sims = clip_embedding @ tag_embeddings.T  # shape (N_tags,)
    # argsort returns ascending; take last top_k.
    order = np.argsort(sims)[::-1][:top_k]
    labels: List[str] = []
    scores: List[float] = []
    for idx in order:
        s = float(sims[idx])
        if s < min_score:
            continue
        labels.append(tag_labels[int(idx)])
        scores.append(s)
    return labels, scores


# ---------------------------------------------------------------------------
# Clustering — uses sklearn k-means
# ---------------------------------------------------------------------------

def cluster_clips(
    features: Sequence[VisualFeatures],
    n_clusters: Optional[int] = None,
) -> List[int]:
    """Assign each clip a cluster ID based on its embedding.

    Args:
        features: list of VisualFeatures (must all have embedding).
        n_clusters: desired clusters. None → auto pick min(N_clips, max(2, N//3)).

    Returns:
        List of cluster IDs (same order as `features`). Clips without
        embeddings get -1.
    """
    valid = [(i, f) for i, f in enumerate(features) if f.has_embedding]
    if len(valid) < 2:
        # Nothing to cluster meaningfully.
        return [-1] * len(features)

    matrix = np.stack([f.embedding for _, f in valid])

    if n_clusters is None:
        # Heuristic: 1 cluster per ~3 clips, min 2, max 8.
        n_clusters = max(2, min(8, len(valid) // 3))
    n_clusters = min(n_clusters, len(valid))

    try:
        from sklearn.cluster import KMeans  # lazy import
    except ImportError as e:
        raise RuntimeError(
            "scikit-learn not installed. Run:\n"
            "    pip install -r requirements.txt"
        ) from e

    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    labels = km.fit_predict(matrix)

    out: List[int] = [-1] * len(features)
    for (orig_idx, _), cid in zip(valid, labels):
        out[orig_idx] = int(cid)
    return out


# ---------------------------------------------------------------------------
# High-level entry point
# ---------------------------------------------------------------------------

def analyze_clip(
    video_path: Path,
    work_dir: Path,
    n_keyframes: int = 2,
    tag_embeddings: Optional[np.ndarray] = None,
    tag_labels: Optional[Sequence[str]] = None,
    model=None,
) -> VisualFeatures:
    """Full per-clip pipeline: keyframes → CLIP → tags.

    Args:
        video_path: the video file.
        work_dir: where to save keyframe JPEGs.
        n_keyframes: how many keyframes to extract (default 2).
        tag_embeddings: precomputed (N, D) text-tag embeddings.
            If None, we compute from DEFAULT_VISUAL_TAGS.
        tag_labels: matching labels for tag_embeddings.
        model: optional pre-loaded SentenceTransformer (re-use across clips).
    """
    kf_dir = work_dir / "keyframes"
    keyframes = extract_keyframes(video_path, kf_dir, n=n_keyframes)
    features = VisualFeatures(
        source_path=video_path,
        keyframe_paths=keyframes,
    )
    if not keyframes:
        return features

    if model is None:
        model = load_clip_model()

    image_embs = encode_images(keyframes, model=model)
    if image_embs.size == 0:
        return features

    # Mean embedding across keyframes → one vector per clip.
    mean_emb = image_embs.mean(axis=0)
    # Re-normalize after averaging (cosine math requires unit vectors).
    norm = np.linalg.norm(mean_emb)
    if norm > 0:
        mean_emb = mean_emb / norm
    features.embedding = mean_emb

    # Tag matching.
    if tag_embeddings is None or tag_labels is None:
        tag_labels = DEFAULT_VISUAL_TAGS
        tag_embeddings = encode_texts(tag_labels, model=model)

    labels, scores = match_tags(
        clip_embedding=features.embedding,
        tag_embeddings=tag_embeddings,
        tag_labels=tag_labels,
    )
    features.auto_tags = labels
    features.tag_scores = scores
    return features


def analyze_batch(
    video_paths: Sequence[Path],
    work_dir: Path,
    n_keyframes: int = 2,
    progress_callback=None,
) -> List[VisualFeatures]:
    """Analyze many clips, reusing model and tag embeddings."""
    if not video_paths:
        return []

    model = load_clip_model()
    tag_labels = DEFAULT_VISUAL_TAGS
    tag_embeddings = encode_texts(tag_labels, model=model)

    out: List[VisualFeatures] = []
    for i, vp in enumerate(video_paths):
        f = analyze_clip(
            video_path=vp,
            work_dir=work_dir,
            n_keyframes=n_keyframes,
            tag_embeddings=tag_embeddings,
            tag_labels=tag_labels,
            model=model,
        )
        out.append(f)
        if progress_callback:
            progress_callback(i + 1, len(video_paths))

    # Cluster after we have all embeddings.
    cluster_ids = cluster_clips(out)
    for f, cid in zip(out, cluster_ids):
        f.cluster_id = cid

    return out
