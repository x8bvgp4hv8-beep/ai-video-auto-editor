"""Tests for the CLIP-based visual analyzer.

We DON'T load the real model — fake embeddings let us test the pure-numpy
logic (tag matching, clustering, batch orchestration) in milliseconds.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from app.visual_analyzer import (
    DEFAULT_VISUAL_TAGS,
    VisualFeatures,
    cluster_clips,
    cosine_similarity,
    match_tags,
)


# ---------------------------------------------------------------------------
# cosine_similarity
# ---------------------------------------------------------------------------

def test_cosine_similarity_identical_vectors():
    a = np.array([[1.0, 0.0, 0.0]])
    b = np.array([[1.0, 0.0, 0.0]])
    sim = cosine_similarity(a, b)
    assert sim.shape == (1, 1)
    assert sim[0, 0] == pytest.approx(1.0)


def test_cosine_similarity_orthogonal_vectors():
    a = np.array([[1.0, 0.0]])
    b = np.array([[0.0, 1.0]])
    assert cosine_similarity(a, b)[0, 0] == pytest.approx(0.0)


def test_cosine_similarity_empty_inputs():
    assert cosine_similarity(np.empty((0, 0)), np.array([[1.0]])).size == 0


# ---------------------------------------------------------------------------
# match_tags
# ---------------------------------------------------------------------------

def test_match_tags_returns_top_k_in_descending_order():
    # Clip embedding closest to tag #2.
    clip = np.array([0.0, 0.0, 1.0])
    tags = np.array([
        [1.0, 0.0, 0.0],   # "outdoor"
        [0.0, 1.0, 0.0],   # "indoor"
        [0.0, 0.0, 1.0],   # "person"   ← best match
        [0.0, 0.5, 0.5],   # "talking"
    ])
    labels = ["outdoor", "indoor", "person", "talking"]
    selected, scores = match_tags(clip, tags, labels, top_k=2, min_score=0.0)
    assert selected[0] == "person"
    assert scores[0] > scores[1]


def test_match_tags_respects_min_score():
    clip = np.array([1.0, 0.0])
    tags = np.array([
        [0.0, 1.0],   # sim = 0
        [0.5, 0.5],   # sim = 0.5
        [1.0, 0.0],   # sim = 1.0
    ])
    labels = ["a", "b", "c"]
    selected, _ = match_tags(clip, tags, labels, top_k=3, min_score=0.4)
    # "a" (sim=0) is below 0.4, drop it.
    assert "a" not in selected
    assert set(selected) == {"b", "c"}


def test_match_tags_empty_inputs():
    s, scores = match_tags(np.array([]), np.array([]), [])
    assert s == [] and scores == []


# ---------------------------------------------------------------------------
# cluster_clips
# ---------------------------------------------------------------------------

def _fake_features(*embeddings) -> list:
    out = []
    for i, emb in enumerate(embeddings):
        f = VisualFeatures(source_path=Path(f"/v{i}.mp4"))
        f.embedding = np.array(emb, dtype=float)
        out.append(f)
    return out


def test_cluster_two_far_groups():
    # 4 clips: 2 near (1,0), 2 near (0,1) — should split into 2 clusters.
    features = _fake_features(
        [0.99, 0.01],
        [0.98, 0.02],
        [0.01, 0.99],
        [0.02, 0.98],
    )
    ids = cluster_clips(features, n_clusters=2)
    # First two should share a cluster ID, last two share the other.
    assert ids[0] == ids[1]
    assert ids[2] == ids[3]
    assert ids[0] != ids[2]


def test_cluster_with_too_few_clips_returns_minus_one():
    features = _fake_features([1.0, 0.0])  # only one clip
    assert cluster_clips(features) == [-1]


def test_cluster_skips_features_without_embedding():
    feat_with = VisualFeatures(source_path=Path("/a"))
    feat_with.embedding = np.array([1.0, 0.0])
    feat_without = VisualFeatures(source_path=Path("/b"))
    feat_with_other = VisualFeatures(source_path=Path("/c"))
    feat_with_other.embedding = np.array([0.0, 1.0])

    ids = cluster_clips([feat_with, feat_without, feat_with_other], n_clusters=2)
    # The middle one has no embedding → must be -1.
    assert ids[1] == -1
    assert ids[0] != -1
    assert ids[2] != -1


def test_cluster_auto_picks_n():
    """Without n_clusters, falls back to a heuristic min/max."""
    feats = _fake_features(*[[1.0 if i % 2 else 0.0, 0.5] for i in range(6)])
    ids = cluster_clips(feats)
    # All clips should have valid cluster IDs (0..n-1).
    assert all(cid >= 0 for cid in ids)


# ---------------------------------------------------------------------------
# VisualFeatures dataclass
# ---------------------------------------------------------------------------

def test_has_embedding_flag():
    f = VisualFeatures(source_path=Path("/v.mp4"))
    assert not f.has_embedding
    f.embedding = np.array([1.0, 0.0])
    assert f.has_embedding


# ---------------------------------------------------------------------------
# Sanity check on the default vocab
# ---------------------------------------------------------------------------

def test_default_vocab_is_reasonable():
    """The default tag list should cover common scenes without being huge."""
    assert 10 <= len(DEFAULT_VISUAL_TAGS) <= 60
    # No duplicates.
    assert len(set(DEFAULT_VISUAL_TAGS)) == len(DEFAULT_VISUAL_TAGS)
    # All strings, all non-empty.
    for tag in DEFAULT_VISUAL_TAGS:
        assert isinstance(tag, str) and tag.strip()
