"""Tests for scripts/render_dir.py."""

from __future__ import annotations

import os

import render_dir


def test_main_too_few_args_returns_2(capsys):
    assert render_dir.main(["render_dir.py"]) == 2
    assert "usage:" in capsys.readouterr().err


def test_main_replaces_tokens(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("hello ${NAME}, engine=${ENGINE}")
    rc = render_dir.main(["render_dir.py", str(tmp_path), "NAME=world", "ENGINE=godot"])
    assert rc == 0
    assert f.read_text() == "hello world, engine=godot"


def test_main_value_may_contain_equals(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("${KV}")
    render_dir.main(["render_dir.py", str(tmp_path), "KV=a=b=c"])
    assert f.read_text() == "a=b=c"


def test_main_recurses_subdirectories(tmp_path):
    sub = tmp_path / "nested" / "deep"
    sub.mkdir(parents=True)
    f = sub / "b.txt"
    f.write_text("val=${X}")
    render_dir.main(["render_dir.py", str(tmp_path), "X=42"])
    assert f.read_text() == "val=42"


def test_main_leaves_unrelated_files_untouched(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("no tokens here")
    mtime_before = f.stat().st_mtime_ns
    render_dir.main(["render_dir.py", str(tmp_path), "X=1"])
    assert f.read_text() == "no tokens here"
    # file was not rewritten when nothing changed
    assert f.stat().st_mtime_ns == mtime_before


def test_main_skips_binary_files(tmp_path):
    binary = tmp_path / "img.bin"
    binary.write_bytes(b"\xff\xfe\x00\x01\x80")
    text = tmp_path / "t.txt"
    text.write_text("${X}")
    rc = render_dir.main(["render_dir.py", str(tmp_path), "X=ok"])
    assert rc == 0
    assert binary.read_bytes() == b"\xff\xfe\x00\x01\x80"
    assert text.read_text() == "ok"


def test_main_skips_symlinks(tmp_path):
    target = tmp_path / "real.txt"
    target.write_text("${X}")
    link = tmp_path / "link.txt"
    os.symlink(target, link)
    render_dir.main(["render_dir.py", str(tmp_path), "X=done"])
    # symlink is skipped explicitly; target still gets rendered
    assert target.read_text() == "done"


def test_main_multiple_occurrences(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("${X}-${X}-${X}")
    render_dir.main(["render_dir.py", str(tmp_path), "X=z"])
    assert f.read_text() == "z-z-z"
