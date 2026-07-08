"""Tests for asset-gen/tools/find_loop_frame.py."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

import find_loop_frame as flf


# --- embed ---


def test_embed_is_unit_norm(tmp_path):
    p = tmp_path / "f.png"
    Image.new("RGB", (64, 48), (120, 30, 200)).save(p)
    v = flf.embed(p)
    assert v.shape == (flf.EMBED_SIZE * flf.EMBED_SIZE * 3,)
    assert np.isclose(np.linalg.norm(v), 1.0, atol=1e-4)


def test_embed_all_black_no_nan(tmp_path):
    p = tmp_path / "black.png"
    Image.new("RGB", (10, 10), (0, 0, 0)).save(p)
    v = flf.embed(p)
    assert not np.isnan(v).any()
    assert np.linalg.norm(v) == pytest.approx(0.0, abs=1e-3)


# --- window_similarity ---


def test_window_similarity_identical_is_one():
    embs = [np.array([1.0, 0.0]), np.array([1.0, 0.0]),
            np.array([1.0, 0.0]), np.array([1.0, 0.0])]
    assert flf.window_similarity(embs, 0, 2, 2) == pytest.approx(1.0)


def test_window_similarity_orthogonal_is_zero():
    embs = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    assert flf.window_similarity(embs, 0, 1, 1) == pytest.approx(0.0)


def test_window_similarity_averages_over_window():
    embs = [
        np.array([1.0, 0.0]),  # ref[0]
        np.array([1.0, 0.0]),  # ref[1]
        np.array([1.0, 0.0]),  # cand[0] -> dot 1
        np.array([0.0, 1.0]),  # cand[1] -> dot 0
    ]
    assert flf.window_similarity(embs, 0, 2, 2) == pytest.approx(0.5)


# --- dedupe ---


def test_dedupe_empty():
    assert flf.dedupe([], 5) == []


def test_dedupe_keeps_highest_sim_in_cluster():
    cands = [(10, 0.9), (12, 0.95), (13, 0.8)]
    kept = flf.dedupe(cands, min_gap=5)
    assert kept == [(12, 0.95)]


def test_dedupe_keeps_distant_frames():
    cands = [(10, 0.9), (20, 0.85), (30, 0.8)]
    kept = flf.dedupe(cands, min_gap=5)
    assert sorted(kept) == [(10, 0.9), (20, 0.85), (30, 0.8)]


def test_dedupe_boundary_gap_is_inclusive():
    # exactly min_gap apart is kept (uses >= min_gap)
    kept = flf.dedupe([(10, 0.9), (15, 0.8)], min_gap=5)
    assert sorted(kept) == [(10, 0.9), (15, 0.8)]


# --- find_loop ---


def _unit(vec):
    v = np.array(vec, dtype=np.float64)
    return v / np.linalg.norm(v)


def test_find_loop_too_short_returns_none():
    embs = [_unit([1, 0])] * 3
    idx, sim, peaks = flf.find_loop(embs, skip=10, window=7, min_gap=5)
    assert idx is None
    assert sim == 0.0
    assert peaks == []


def test_find_loop_finds_matching_tail():
    # 20 frames; frames 15-16 mirror frames 0-1 exactly (window=2 match)
    base_a, base_b = _unit([1, 0, 0]), _unit([0, 1, 0])
    filler = _unit([0, 0, 1])
    embs = [base_a, base_b] + [filler] * 13 + [base_a, base_b] + [filler] * 3
    idx, sim, peaks = flf.find_loop(embs, skip=2, window=2, min_gap=3)
    assert idx == 15
    assert sim == pytest.approx(1.0)
    assert peaks


def test_find_loop_prefers_latest_when_sims_close():
    # two near-perfect loop points; the later one should win (within 0.01)
    a, b = _unit([1, 0]), _unit([0, 1])
    filler = _unit([1, 1])
    embs = [a, b] + [filler] * 4 + [a, b] + [filler] * 4 + [a, b] + [filler] * 2
    idx, sim, peaks = flf.find_loop(embs, skip=1, window=2, min_gap=3)
    # latest matching start index among near-equal peaks
    assert idx == max(p[0] for p in peaks)
