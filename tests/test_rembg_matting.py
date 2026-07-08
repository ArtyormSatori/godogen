"""Tests for asset-gen/tools/rembg_matting.py.

The module imports ``rembg`` (which pulls in onnxruntime) at import time. We
stub it with a lightweight fake so the pure image-math functions can be tested
without the heavy ML dependency.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest
from PIL import Image

# --- stub the rembg dependency before importing the module under test ---
if "rembg" not in sys.modules:
    fake_rembg = types.ModuleType("rembg")
    fake_rembg.remove = lambda *a, **k: None
    fake_rembg.new_session = lambda *a, **k: object()
    sys.modules["rembg"] = fake_rembg

import rembg_matting as rm  # noqa: E402


# --- sample_bg_color ---


def test_sample_bg_color_uniform():
    img = np.full((10, 10, 3), 0.4, dtype=np.float64)
    assert np.allclose(rm.sample_bg_color(img), [0.4, 0.4, 0.4])


def test_sample_bg_color_averages_corners():
    img = np.zeros((10, 10, 3), dtype=np.float64)
    # set the four 2x2 corners to a known value; center stays 0
    img[:2, :2] = 1.0
    img[:2, -2:] = 1.0
    img[-2:, :2] = 1.0
    img[-2:, -2:] = 1.0
    assert np.allclose(rm.sample_bg_color(img), [1.0, 1.0, 1.0])


# --- compute_alpha_color ---


def test_compute_alpha_color_black_bg_is_max_channel():
    bg = np.array([0.0, 0.0, 0.0])
    img = np.array([[[0.5, 0.2, 0.0]]])
    alpha = rm.compute_alpha_color(img, bg)
    assert alpha[0, 0] == pytest.approx(0.5)


def test_compute_alpha_color_white_bg():
    bg = np.array([1.0, 1.0, 1.0])
    img = np.array([[[0.3, 0.6, 0.9]]])
    alpha = rm.compute_alpha_color(img, bg)
    # 1 - min(channel)
    assert alpha[0, 0] == pytest.approx(0.7)


def test_compute_alpha_color_pixel_equals_bg_is_zero():
    bg = np.array([0.2, 0.4, 0.6])
    img = np.array([[[0.2, 0.4, 0.6]]])
    alpha = rm.compute_alpha_color(img, bg)
    assert alpha[0, 0] == pytest.approx(0.0)


def test_compute_alpha_color_clipped_to_unit_range():
    bg = np.array([0.0, 0.0, 0.0])
    img = np.array([[[2.0, 0.0, 0.0]]])  # out-of-range on purpose
    alpha = rm.compute_alpha_color(img, bg)
    assert alpha[0, 0] == 1.0


# --- detect_regime ---


def _mask(pct_true, size=400):
    n_true = int(round(size * pct_true / 100))
    flat = np.zeros(size, dtype=np.float64)
    flat[:n_true] = 1.0
    return flat.reshape(20, 20)


def test_detect_regime_color_when_too_few_pixels():
    assert rm.detect_regime(_mask(1)) == "color"  # ~4 px, < MASK_MIN_PX


def test_detect_regime_adapt_when_too_large():
    assert rm.detect_regime(_mask(80)) == "adapt"


def test_detect_regime_trust_in_middle():
    assert rm.detect_regime(_mask(50)) == "trust"


def test_detect_regime_color_below_min_pct():
    # >100 px but below 5% requires a larger canvas
    big = np.zeros((200, 200), dtype=np.float64)  # 40000 px
    big.flat[:150] = 1.0  # 150 px -> 0.375% < 5%
    assert rm.detect_regime(big) == "color"


# --- recover_foreground ---


def test_recover_foreground_full_alpha_returns_pixel():
    img = np.full((1, 1, 3), 0.5)
    alpha = np.ones((1, 1))
    bg = np.array([0.0, 0.0, 0.0])
    fg = rm.recover_foreground(img, alpha, bg)
    assert np.allclose(fg[0, 0], [0.5, 0.5, 0.5])


def test_recover_foreground_half_alpha_undoes_bg():
    img = np.full((1, 1, 3), 0.25)
    alpha = np.full((1, 1), 0.5)
    bg = np.array([0.0, 0.0, 0.0])
    fg = rm.recover_foreground(img, alpha, bg)
    assert np.allclose(fg[0, 0], [0.5, 0.5, 0.5])


def test_recover_foreground_zero_alpha_is_black():
    img = np.full((1, 1, 3), 0.9)
    alpha = np.zeros((1, 1))
    bg = np.array([0.5, 0.5, 0.5])
    fg = rm.recover_foreground(img, alpha, bg)
    assert np.allclose(fg[0, 0], [0.0, 0.0, 0.0])


# --- get_soft_mask ---


def test_get_soft_mask_normalizes(monkeypatch):
    mask_img = Image.fromarray(np.array([[0, 255], [128, 0]], dtype=np.uint8))
    monkeypatch.setattr(rm, "remove", lambda *a, **k: mask_img)
    out = rm.get_soft_mask(Image.new("RGBA", (2, 2)), session=object())
    assert out.max() == pytest.approx(1.0)
    assert out.min() == pytest.approx(0.0)


# --- make_qa_preview ---


def test_make_qa_preview_light_bg_uses_black(tmp_path):
    rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    rgba[..., 3] = 255
    out = tmp_path / "img.png"
    preview = rm.make_qa_preview(rgba, out, bg_color=np.array([1.0, 1.0, 1.0]))
    assert preview.name == "img_qa.png"
    assert preview.exists()


def test_make_qa_preview_dark_bg_uses_white(tmp_path):
    rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    out = tmp_path / "shot.png"
    preview = rm.make_qa_preview(rgba, out, bg_color=np.array([0.0, 0.0, 0.0]))
    assert preview.exists()
    # fully-transparent input over white bg -> white preview
    arr = np.array(Image.open(preview).convert("RGB"))
    assert (arr == 255).all()


# --- detect_regime wiring inside remove_background ---


def test_remove_background_trust_regime(monkeypatch):
    # solid non-bg foreground with a confident mask -> RGBA output, mostly opaque
    img = np.full((20, 20, 3), 0.9, dtype=np.float64)  # bg corners ~0.9
    img[5:15, 5:15] = 0.1  # dark object
    mask = np.zeros((20, 20), dtype=np.float64)
    mask[5:15, 5:15] = 1.0
    monkeypatch.setattr(rm, "get_soft_mask", lambda pil, session=None: mask)

    out = rm.remove_background(img, Image.new("RGBA", (20, 20)),
                               regime="auto", session=object())
    assert out.shape == (20, 20, 4)
    assert out.dtype == np.uint8
    # object region should be opaque
    assert out[10, 10, 3] == 255


def test_remove_background_honors_bg_color_override(monkeypatch):
    img = np.full((20, 20, 3), 0.5, dtype=np.float64)
    mask = np.ones((20, 20), dtype=np.float64)
    monkeypatch.setattr(rm, "get_soft_mask", lambda pil, session=None: mask)
    out = rm.remove_background(
        img, Image.new("RGBA", (20, 20)), regime="trust",
        session=object(), bg_color_override=np.array([0.5, 0.5, 0.5]))
    # pixels equal to the (overridden) bg color -> transparent
    assert out[10, 10, 3] == 0


# --- session helpers ---


def test_has_nvidia_gpu_false_without_binary(monkeypatch):
    monkeypatch.setattr(rm.shutil, "which", lambda name: None)
    assert rm._has_nvidia_gpu() is False


def test_has_nvidia_gpu_true(monkeypatch):
    monkeypatch.setattr(rm.shutil, "which", lambda name: "/usr/bin/nvidia-smi")

    class R:
        returncode = 0
        stdout = "Tesla T4\n"

    monkeypatch.setattr(rm.subprocess, "run", lambda *a, **k: R())
    assert rm._has_nvidia_gpu() is True


def test_create_session_cpu_fallback(monkeypatch):
    monkeypatch.setattr(rm, "_has_nvidia_gpu", lambda: False)
    captured = {}

    def fake_new_session(model, providers=None):
        captured["model"] = model
        captured["providers"] = providers
        return "session"

    monkeypatch.setattr(rm, "new_session", fake_new_session)
    assert rm.create_session("birefnet-general") == "session"
    assert captured["providers"] == ["CPUExecutionProvider"]


def test_create_session_uses_gpu_when_available(monkeypatch):
    monkeypatch.setattr(rm, "_has_nvidia_gpu", lambda: True)
    monkeypatch.setattr(rm, "_check_cuda_available", lambda: True)
    captured = {}
    monkeypatch.setattr(
        rm, "new_session",
        lambda model, providers=None: captured.update(providers=providers) or "s")
    rm.create_session()
    assert "CUDAExecutionProvider" in captured["providers"]
