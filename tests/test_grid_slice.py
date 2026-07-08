"""Tests for asset-gen/tools/grid_slice.py."""

from __future__ import annotations

import json

from PIL import Image

import grid_slice


def _grid_image(path, w=40, h=20):
    Image.new("RGBA", (w, h), (255, 0, 0, 255)).save(path)


def test_slice_grid_default_names(tmp_path, capsys):
    src = tmp_path / "grid.png"
    _grid_image(src, 40, 20)
    out = tmp_path / "out"
    grid_slice.slice_grid(src, out, cols=2, rows=2, names=None)

    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is True
    assert result["cells"] == 4
    assert result["cell_size"] == "20x10"
    for name in ("01", "02", "03", "04"):
        p = out / f"{name}.png"
        assert p.exists()
        assert Image.open(p).size == (20, 10)


def test_slice_grid_custom_names(tmp_path, capsys):
    src = tmp_path / "grid.png"
    _grid_image(src, 40, 20)
    out = tmp_path / "out"
    grid_slice.slice_grid(src, out, cols=2, rows=2,
                          names=["sword", "shield", "potion", "helm"])

    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is True
    assert (out / "sword.png").exists()
    assert (out / "helm.png").exists()


def test_slice_grid_name_count_mismatch_errors(tmp_path, capsys):
    src = tmp_path / "grid.png"
    _grid_image(src, 40, 20)
    out = tmp_path / "out"
    grid_slice.slice_grid(src, out, cols=2, rows=2, names=["only", "two"])

    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is False
    assert "2 entries" in result["error"]
    # no files written on mismatch
    assert not any(out.glob("*.png"))


def test_slice_grid_single_column(tmp_path, capsys):
    src = tmp_path / "grid.png"
    _grid_image(src, 10, 30)
    out = tmp_path / "out"
    grid_slice.slice_grid(src, out, cols=1, rows=3, names=None)

    result = json.loads(capsys.readouterr().out)
    assert result["cells"] == 3
    assert result["cell_size"] == "10x10"


def test_slice_grid_creates_output_dir(tmp_path):
    src = tmp_path / "grid.png"
    _grid_image(src)
    out = tmp_path / "deep" / "nested" / "out"
    grid_slice.slice_grid(src, out, cols=2, rows=2, names=None)
    assert out.is_dir()
