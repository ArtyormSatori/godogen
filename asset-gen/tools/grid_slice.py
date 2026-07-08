#!/usr/bin/env python3
"""Slice a grid image into individual PNGs.

Usage:
    python3 grid_slice.py <input> -o <output_dir> [--grid 2x2] [--names "sword,shield,potion,helm"]

Output: individual PNGs saved to output_dir, named 01.png..N.png or by --names.
"""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image


def _fail(error: str) -> None:
    print(json.dumps({"ok": False, "error": error}))
    sys.exit(1)


def parse_grid(spec: str) -> tuple[int, int]:
    parts = spec.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"invalid --grid {spec!r}, expected ColsxRows, e.g. 2x2")
    try:
        cols, rows = int(parts[0]), int(parts[1])
    except ValueError:
        raise ValueError(f"invalid --grid {spec!r}, expected integer ColsxRows, e.g. 2x2")
    if cols < 1 or rows < 1:
        raise ValueError(f"invalid --grid {spec!r}, cols and rows must be >= 1")
    return cols, rows


def slice_grid(src: Path, output_dir: Path, cols: int, rows: int, names: list[str] | None):
    img = Image.open(src).convert("RGBA")
    w, h = img.size
    cell_w, cell_h = w // cols, h // rows
    output_dir.mkdir(parents=True, exist_ok=True)

    total = cols * rows
    if names and len(names) != total:
        _fail(f"--names has {len(names)} entries, grid is {total} cells")

    paths = []
    for i in range(total):
        row, col = divmod(i, cols)
        x0, y0 = col * cell_w, row * cell_h
        cell = img.crop((x0, y0, x0 + cell_w, y0 + cell_h))
        name = names[i] if names else f"{i + 1:02d}"
        path = output_dir / f"{name}.png"
        cell.save(path)
        paths.append(str(path))

    print(json.dumps({"ok": True, "cells": total, "cell_size": f"{cell_w}x{cell_h}", "paths": paths}))


def main():
    p = argparse.ArgumentParser(description="Slice grid image into individual PNGs")
    p.add_argument("input", help="Input grid image")
    p.add_argument("-o", "--output", required=True, help="Output directory")
    p.add_argument("--grid", default="2x2", help="Grid layout, e.g. 2x2, 3x3, 2x4 (ColsxRows). Default: 2x2")
    p.add_argument("--names", default=None, help="Comma-separated names (without .png). Default: 01, 02, ...")
    args = p.parse_args()

    try:
        cols, rows = parse_grid(args.grid)
    except ValueError as e:
        _fail(str(e))
    names = [n.strip() for n in args.names.split(",")] if args.names else None
    slice_grid(Path(args.input), Path(args.output), cols, rows, names)


if __name__ == "__main__":
    main()
