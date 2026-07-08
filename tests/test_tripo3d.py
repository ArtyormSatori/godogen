"""Tests for asset-gen/tools/tripo3d.py (API client, no real network)."""

from __future__ import annotations

import pytest

import tripo3d


class FakeResponse:
    def __init__(self, *, json_data=None, ok=True, status_code=200,
                 text="", content=b""):
        self._json = json_data or {}
        self.ok = ok
        self.status_code = status_code
        self.text = text
        self.content = content

    def json(self):
        return self._json

    def raise_for_status(self):
        if not self.ok:
            raise RuntimeError(f"HTTP {self.status_code}")


@pytest.fixture(autouse=True)
def _api_key(monkeypatch):
    monkeypatch.setenv("TRIPO3D_API_KEY", "test-key")


# --- get_api_key / _headers ---


def test_get_api_key_reads_env(monkeypatch):
    monkeypatch.setenv("TRIPO3D_API_KEY", "abc123")
    assert tripo3d.get_api_key() == "abc123"


def test_get_api_key_missing_raises(monkeypatch):
    monkeypatch.delenv("TRIPO3D_API_KEY", raising=False)
    with pytest.raises(ValueError, match="TRIPO3D_API_KEY"):
        tripo3d.get_api_key()


def test_headers_bearer_token():
    assert tripo3d._headers() == {"Authorization": "Bearer test-key"}


# --- upload_image / _submit_task ---


def test_upload_image_returns_token(monkeypatch, tmp_path):
    img = tmp_path / "in.png"
    img.write_bytes(b"pngbytes")
    captured = {}

    def fake_post(url, headers=None, files=None, **kw):
        captured["url"] = url
        captured["headers"] = headers
        return FakeResponse(json_data={"data": {"image_token": "tok-1"}})

    monkeypatch.setattr(tripo3d.requests, "post", fake_post)
    assert tripo3d.upload_image(img) == "tok-1"
    assert captured["url"].endswith("/upload")
    assert captured["headers"]["Authorization"] == "Bearer test-key"


def test_submit_task_returns_task_id(monkeypatch):
    def fake_post(url, headers=None, json=None, **kw):
        assert json == {"type": "x"}
        return FakeResponse(json_data={"data": {"task_id": "task-9"}})

    monkeypatch.setattr(tripo3d.requests, "post", fake_post)
    assert tripo3d._submit_task({"type": "x"}) == "task-9"


def test_submit_task_error_raises(monkeypatch):
    def fake_post(url, headers=None, json=None, **kw):
        return FakeResponse(ok=False, status_code=400, text="bad payload")

    monkeypatch.setattr(tripo3d.requests, "post", fake_post)
    with pytest.raises(RuntimeError, match="HTTP 400: bad payload"):
        tripo3d._submit_task({"type": "x"})


# --- task-creation payload builders ---


def test_create_image_to_model_task_payload(monkeypatch, tmp_path):
    img = tmp_path / "in.png"
    img.write_bytes(b"x")
    monkeypatch.setattr(tripo3d, "upload_image", lambda p: "img-tok")
    seen = {}

    def fake_submit(payload):
        seen.update(payload)
        return "t"

    monkeypatch.setattr(tripo3d, "_submit_task", fake_submit)
    tripo3d.create_image_to_model_task(img, face_limit=12345)
    assert seen["type"] == "image_to_model"
    assert seen["model_version"] == tripo3d.MODEL_V31
    assert seen["file"] == {"type": "png", "file_token": "img-tok"}
    assert seen["face_limit"] == 12345


def test_create_image_to_model_task_omits_face_limit_when_none(monkeypatch, tmp_path):
    img = tmp_path / "in.png"
    img.write_bytes(b"x")
    monkeypatch.setattr(tripo3d, "upload_image", lambda p: "img-tok")
    seen = {}
    monkeypatch.setattr(tripo3d, "_submit_task", lambda p: seen.update(p) or "t")
    tripo3d.create_image_to_model_task(img, face_limit=None)
    assert "face_limit" not in seen


def test_create_prerigcheck_task_payload(monkeypatch):
    seen = {}
    monkeypatch.setattr(tripo3d, "_submit_task", lambda p: seen.update(p) or "t")
    tripo3d.create_prerigcheck_task("model-1")
    assert seen == {
        "type": "animate_prerigcheck",
        "original_model_task_id": "model-1",
    }


def test_create_rig_task_payload(monkeypatch):
    seen = {}
    monkeypatch.setattr(tripo3d, "_submit_task", lambda p: seen.update(p) or "t")
    tripo3d.create_rig_task("model-1")
    assert seen["type"] == "animate_rig"
    assert seen["rig_type"] == "biped"
    assert "model_version" not in seen  # server picks biped-tuned default


def test_create_retarget_task_payload(monkeypatch):
    seen = {}
    monkeypatch.setattr(tripo3d, "_submit_task", lambda p: seen.update(p) or "t")
    tripo3d.create_retarget_task("rig-1", "walk")
    assert seen["type"] == "animate_retarget"
    assert seen["animation"] == "walk"
    assert seen["bake_animation"] is True


# --- poll_task ---


def test_poll_task_success(monkeypatch):
    monkeypatch.setattr(
        tripo3d.requests, "get",
        lambda url, headers=None: FakeResponse(
            json_data={"data": {"status": "success", "output": {"model": "u"}}}),
    )
    result = tripo3d.poll_task("t1")
    assert result["status"] == "success"


@pytest.mark.parametrize("status", ["failed", "cancelled", "unknown"])
def test_poll_task_terminal_failure_raises(monkeypatch, status):
    monkeypatch.setattr(
        tripo3d.requests, "get",
        lambda url, headers=None: FakeResponse(
            json_data={"data": {"status": status}}),
    )
    with pytest.raises(RuntimeError, match=status):
        tripo3d.poll_task("t1")


def test_poll_task_polls_until_success(monkeypatch):
    statuses = iter(["queued", "running", "success"])
    monkeypatch.setattr(
        tripo3d.requests, "get",
        lambda url, headers=None: FakeResponse(
            json_data={"data": {"status": next(statuses)}}),
    )
    monkeypatch.setattr(tripo3d.time, "sleep", lambda s: None)
    assert tripo3d.poll_task("t1", interval=0)["status"] == "success"


def test_poll_task_timeout(monkeypatch):
    # time advances past the timeout on the second check
    times = iter([0, 0, 100])
    monkeypatch.setattr(tripo3d.time, "time", lambda: next(times))
    monkeypatch.setattr(tripo3d.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        tripo3d.requests, "get",
        lambda url, headers=None: FakeResponse(
            json_data={"data": {"status": "running"}}),
    )
    with pytest.raises(TimeoutError, match="timed out"):
        tripo3d.poll_task("t1", timeout=10, interval=0)


# --- download_model ---


def test_download_model_prefers_pbr_url(monkeypatch, tmp_path):
    captured = {}

    def fake_get(url):
        captured["url"] = url
        return FakeResponse(content=b"GLBDATA")

    monkeypatch.setattr(tripo3d.requests, "get", fake_get)
    out = tmp_path / "model.glb"
    result = tripo3d.download_model(
        {"output": {"pbr_model": "PBR", "model": "PLAIN"}}, out)
    assert captured["url"] == "PBR"
    assert out.read_bytes() == b"GLBDATA"
    assert result == out


def test_download_model_falls_back_to_base_model(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(
        tripo3d.requests, "get",
        lambda url: captured.update(url=url) or FakeResponse(content=b"x"))
    tripo3d.download_model({"output": {"base_model": "BASE"}}, tmp_path / "m.glb")
    assert captured["url"] == "BASE"


def test_download_model_no_url_raises(tmp_path):
    with pytest.raises(ValueError, match="No model URL"):
        tripo3d.download_model({"output": {}}, tmp_path / "m.glb")
