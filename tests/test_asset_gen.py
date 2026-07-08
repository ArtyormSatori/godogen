"""Tests for asset-gen/tools/asset_gen.py.

The module imports the ``xai_sdk`` and ``google.genai`` SDKs at import time.
Those are network SDKs not needed for the pure-logic units under test, so we
stub them before importing the module.
"""

from __future__ import annotations

import json
import sys
import types
from argparse import Namespace
from pathlib import Path

import pytest

# --- stub the heavy SDK imports before importing the module under test ---
if "xai_sdk" not in sys.modules:
    fake_xai = types.ModuleType("xai_sdk")
    fake_xai.Client = object
    sys.modules["xai_sdk"] = fake_xai

if "google" not in sys.modules:
    google_pkg = types.ModuleType("google")
    genai_mod = types.ModuleType("google.genai")
    genai_types = types.ModuleType("google.genai.types")
    genai_mod.Client = object
    genai_mod.types = genai_types
    google_pkg.genai = genai_mod
    sys.modules["google"] = google_pkg
    sys.modules["google.genai"] = genai_mod
    sys.modules["google.genai.types"] = genai_types

import asset_gen as ag  # noqa: E402


# --- result_json ---


def test_result_json_success(capsys):
    ag.result_json(True, path="/tmp/x.png", cost_cents=5)
    d = json.loads(capsys.readouterr().out)
    assert d == {"ok": True, "cost_cents": 5, "path": "/tmp/x.png"}


def test_result_json_error(capsys):
    ag.result_json(False, error="boom")
    d = json.loads(capsys.readouterr().out)
    assert d == {"ok": False, "cost_cents": 0, "error": "boom"}


# --- _mime_for_image ---


@pytest.mark.parametrize(
    "name,mime",
    [
        ("a.png", "image/png"),
        ("a.PNG", "image/png"),
        ("a.jpg", "image/jpeg"),
        ("a.jpeg", "image/jpeg"),
        ("a.webp", "image/webp"),
        ("a.gif", "image/png"),  # unknown -> png default
    ],
)
def test_mime_for_image(name, mime):
    assert ag._mime_for_image(Path(name)) == mime


# --- _image_data_uri ---


def test_image_data_uri(tmp_path):
    p = tmp_path / "x.png"
    p.write_bytes(b"\x89PNG\r\n")
    uri = ag._image_data_uri(p)
    assert uri.startswith("data:image/png;base64,")


# --- sidecar helpers ---


def test_sidecar_path_appends_suffix():
    assert ag._sidecar_path(Path("out.glb")) == Path("out.glb.tripo.json")


def test_write_and_read_sidecar_roundtrip(tmp_path):
    out = tmp_path / "model.glb"
    ag._write_sidecar(out, {"kind": "mesh", "status": "pending"})
    assert ag._read_sidecar(out) == {"kind": "mesh", "status": "pending"}


def test_read_sidecar_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Sidecar not found"):
        ag._read_sidecar(tmp_path / "nope.glb")


# --- _resolve_preset ---


def test_resolve_preset_known():
    assert ag._resolve_preset("hd") == ag.QUALITY_PRESETS["hd"]


def test_resolve_preset_unknown_exits(capsys):
    with pytest.raises(SystemExit):
        ag._resolve_preset("ultra")
    assert json.loads(capsys.readouterr().out)["ok"] is False


# --- _resume_hint ---


def test_resume_hint_mentions_resume(tmp_path):
    hint = ag._resume_hint(tmp_path / "o.glb")
    assert "resume" in hint
    assert "o.glb" in hint


# --- cmd_image validation ---


def test_cmd_image_gemini_bad_size_exits(capsys):
    args = Namespace(model="gemini", size="2K", aspect_ratio="1:1",
                     image=None, output="/tmp/o.png")
    args.size = "9K"
    with pytest.raises(SystemExit):
        ag.cmd_image(args)
    assert "does not support size" in json.loads(capsys.readouterr().out)["error"]


def test_cmd_image_grok_bad_size_exits(capsys):
    args = Namespace(model="grok", size="4K", aspect_ratio="1:1",
                     image=None, output="/tmp/o.png")
    with pytest.raises(SystemExit):
        ag.cmd_image(args)
    assert "does not support size" in json.loads(capsys.readouterr().out)["error"]


# --- cmd_glb ---


def _stub_tripo(monkeypatch, *, poll_result=None, submit_id="t-1"):
    monkeypatch.setattr(ag, "create_image_to_model_task",
                        lambda *a, **k: submit_id)
    monkeypatch.setattr(ag, "poll_task",
                        lambda *a, **k: poll_result or {"output": {}})
    downloaded = {}
    monkeypatch.setattr(
        ag, "download_model",
        lambda result, out: downloaded.update(out=out) or out)
    return downloaded


def test_cmd_glb_missing_image_exits(tmp_path, capsys):
    args = Namespace(image=str(tmp_path / "missing.png"), quality="default",
                     pbr=True, face_limit=30000, output=str(tmp_path / "o.glb"))
    with pytest.raises(SystemExit):
        ag.cmd_glb(args)
    assert "Image not found" in json.loads(capsys.readouterr().out)["error"]


def test_cmd_glb_success_writes_sidecar(tmp_path, monkeypatch, capsys):
    img = tmp_path / "in.png"
    img.write_bytes(b"x")
    out = tmp_path / "o.glb"
    _stub_tripo(monkeypatch)
    args = Namespace(image=str(img), quality="default", pbr=True,
                     face_limit=30000, output=str(out))
    ag.cmd_glb(args)
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is True
    assert result["cost_cents"] == ag.QUALITY_PRESETS["default"]["cost_cents"]
    sidecar = json.loads((out.with_suffix(".glb.tripo.json")).read_text())
    assert sidecar["status"] == "complete"
    assert sidecar["kind"] == "mesh"


def test_cmd_glb_timeout_emits_resume_hint(tmp_path, monkeypatch, capsys):
    img = tmp_path / "in.png"
    img.write_bytes(b"x")
    out = tmp_path / "o.glb"
    monkeypatch.setattr(ag, "create_image_to_model_task", lambda *a, **k: "t-1")

    def boom(*a, **k):
        raise TimeoutError("timed out after 600s")

    monkeypatch.setattr(ag, "poll_task", boom)
    args = Namespace(image=str(img), quality="default", pbr=True,
                     face_limit=30000, output=str(out))
    with pytest.raises(SystemExit):
        ag.cmd_glb(args)
    err = json.loads(capsys.readouterr().out)["error"]
    assert "resume" in err


# --- cmd_resume ---


def test_cmd_resume_missing_sidecar_exits(tmp_path, capsys):
    args = Namespace(output=str(tmp_path / "o.glb"))
    with pytest.raises(SystemExit):
        ag.cmd_resume(args)
    assert "Sidecar not found" in json.loads(capsys.readouterr().out)["error"]


def test_cmd_resume_already_complete(tmp_path, capsys):
    out = tmp_path / "o.glb"
    ag._write_sidecar(out, {"kind": "mesh", "status": "complete"})
    ag.cmd_resume(Namespace(output=str(out)))
    d = json.loads(capsys.readouterr().out)
    assert d["ok"] is True and d["cost_cents"] == 0


def test_cmd_resume_mesh_downloads(tmp_path, monkeypatch, capsys):
    out = tmp_path / "o.glb"
    ag._write_sidecar(out, {"kind": "mesh", "status": "pending",
                            "image_to_model_task_id": "t-1"})
    monkeypatch.setattr(ag, "poll_task", lambda *a, **k: {"output": {}})
    got = {}
    monkeypatch.setattr(ag, "download_model",
                        lambda result, o: got.update(o=o) or o)
    ag.cmd_resume(Namespace(output=str(out)))
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert json.loads(out.with_suffix(".glb.tripo.json").read_text())["status"] == "complete"


def test_cmd_resume_unknown_kind_exits(tmp_path, capsys):
    out = tmp_path / "o.glb"
    ag._write_sidecar(out, {"kind": "bogus", "status": "pending"})
    with pytest.raises(SystemExit):
        ag.cmd_resume(Namespace(output=str(out)))
    assert "Unknown sidecar kind" in json.loads(capsys.readouterr().out)["error"]


def test_cmd_resume_anim_downloads(tmp_path, monkeypatch, capsys):
    out = tmp_path / "anim.glb"
    ag._write_sidecar(out, {"kind": "anim", "status": "pending",
                            "animate_retarget_task_id": "r-1"})
    monkeypatch.setattr(ag, "poll_task", lambda *a, **k: {"output": {}})
    monkeypatch.setattr(ag, "download_model", lambda result, o: o)
    ag.cmd_resume(Namespace(output=str(out)))
    assert json.loads(capsys.readouterr().out)["ok"] is True


# --- cmd_retarget ---


def test_cmd_retarget_missing_rigged_exits(tmp_path, capsys):
    args = Namespace(rigged=str(tmp_path / "missing.glb"),
                     animation="walk", output=str(tmp_path / "o.glb"))
    with pytest.raises(SystemExit):
        ag.cmd_retarget(args)
    assert "not found" in json.loads(capsys.readouterr().out)["error"]


def test_cmd_retarget_rejects_non_rig_sidecar(tmp_path, capsys):
    rigged = tmp_path / "mesh.glb"
    rigged.write_bytes(b"x")
    ag._write_sidecar(rigged, {"kind": "mesh", "status": "complete"})
    args = Namespace(rigged=str(rigged), animation="walk",
                     output=str(tmp_path / "o.glb"))
    with pytest.raises(SystemExit):
        ag.cmd_retarget(args)
    assert "not a rig output" in json.loads(capsys.readouterr().out)["error"]


def test_cmd_retarget_success(tmp_path, monkeypatch, capsys):
    rigged = tmp_path / "rig.glb"
    rigged.write_bytes(b"x")
    ag._write_sidecar(rigged, {"kind": "rig", "status": "complete",
                               "animate_rig_task_id": "rig-1"})
    monkeypatch.setattr(ag, "create_retarget_task", lambda *a, **k: "rt-1")
    monkeypatch.setattr(ag, "poll_task", lambda *a, **k: {"output": {}})
    monkeypatch.setattr(ag, "download_model", lambda result, o: o)
    out = tmp_path / "walk.glb"
    ag.cmd_retarget(Namespace(rigged=str(rigged), animation="walk",
                              output=str(out)))
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is True
    assert result["cost_cents"] == ag.RETARGET_COST_CENTS
