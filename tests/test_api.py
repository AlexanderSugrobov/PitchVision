from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from pitchvision import api, e7_filter, video


@pytest.fixture()
def client() -> TestClient:
    return TestClient(api.app)


@pytest.fixture()
def tracked_tmpdirs(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    created: list[Path] = []
    real_mkdtemp = tempfile.mkdtemp

    def _tracking_mkdtemp(*args: Any, **kwargs: Any) -> str:
        path_str = real_mkdtemp(*args, **kwargs)
        created.append(Path(path_str))
        return path_str

    monkeypatch.setattr(api.tempfile, "mkdtemp", _tracking_mkdtemp)
    return created


def _install_mock_process_video(
    monkeypatch: pytest.MonkeyPatch,
    mp4_bytes: bytes = b"\x00\x00\x00\x18ftypmp42mock",
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def _fake_process_video(
        input_path: str | Path,
        weights_path: str | Path,
        output_path: str | Path,
        conf: float = 0.25,
        progress_cb: Any = None,
        referee_filter: bool = False,
    ) -> dict[str, Any]:
        in_p = Path(input_path)
        w_p = Path(weights_path)
        out_mp4 = Path(output_path)
        out_json = out_mp4.with_suffix(".json")
        calls.append(
            {
                "input_path": in_p,
                "weights_path": w_p,
                "output_path": out_mp4,
                "conf": conf,
                "referee_filter": referee_filter,
                "input_size": in_p.stat().st_size,
            }
        )
        out_mp4.write_bytes(mp4_bytes)
        payload: dict[str, Any] = {
            "input": str(in_p),
            "weights": str(w_p),
            "conf": conf,
            "fps": 25.0,
            "width": 640,
            "height": 360,
            "frame_count": 2,
            "total_detections": 3,
            "processing_fps": 12.5,
            "frames": [
                {
                    "frame": 0,
                    "time_sec": 0.0,
                    "width": 640,
                    "height": 360,
                    "count": 2,
                    "detections": [
                        {
                            "class_id": 0,
                            "class": "player",
                            "confidence": 0.91,
                            "xyxy": [10.0, 20.0, 50.0, 90.0],
                        },
                        {
                            "class_id": 0,
                            "class": "player",
                            "confidence": 0.84,
                            "xyxy": [100.0, 20.0, 140.0, 90.0],
                        },
                    ],
                },
                {
                    "frame": 1,
                    "time_sec": 0.04,
                    "width": 640,
                    "height": 360,
                    "count": 1,
                    "detections": [
                        {
                            "class_id": 0,
                            "class": "player",
                            "confidence": 0.88,
                            "xyxy": [12.0, 22.0, 52.0, 92.0],
                        }
                    ],
                },
            ],
        }
        if referee_filter:
            payload["referee_filter"] = {
                "enabled": True,
                "weights": str(e7_filter.DEFAULT_WEIGHTS),
                "threshold": 0.75,
                "min_detections": 6,
                "filtered_detections": 1,
            }
        out_json.write_text(json.dumps(payload), encoding="utf-8")
        return {
            "output_mp4": str(out_mp4),
            "output_json": str(out_json),
            "frame_count": 2,
            "total_detections": 3,
            "avg_detections": 1.5,
            "fps": 25.0,
            "processing_fps": 12.5,
            "elapsed_sec": 0.16,
            "width": 640,
            "height": 360,
        }

    monkeypatch.setattr(video, "process_video", _fake_process_video)
    return calls


def test_health_models_and_openapi_docs(client: TestClient) -> None:
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health_body = health_resp.json()
    assert health_body["status"] in {"ok", "degraded"}
    assert health_body["device"] == "cpu"
    assert health_body["default_model"] == "E7b"
    assert health_body["max_upload_bytes"] == 50 * 1024 * 1024
    assert set(health_body["models_available"]) == {"E7b", "E6", "E0"}

    models_resp = client.get("/models")
    assert models_resp.status_code == 200
    models_body = models_resp.json()
    assert models_body["default_model"] == "E7b"
    assert models_body["default_conf"] == 0.25
    assert models_body["max_upload_bytes"] == 50 * 1024 * 1024
    by_id = {item["id"]: item for item in models_body["models"]}
    assert list(by_id.keys()) == ["E7b", "E6", "E0"]
    assert by_id["E7b"]["referee_filter"] is True
    assert by_id["E7b"]["referee_filter_weights"] == "weights/e7b_filter.pt"
    assert by_id["E7b"]["default"] is True
    assert by_id["E6"]["referee_filter"] is False
    assert by_id["E6"]["referee_filter_weights"] is None
    assert by_id["E0"]["referee_filter"] is False
    assert by_id["E0"]["weights"] == "weights/yolov8n.pt"

    assert client.get("/openapi.json").status_code == 200
    assert client.get("/docs").status_code == 200


def test_predict_default_e7b_json_sanitizes_paths_and_cleans_up(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tracked_tmpdirs: list[Path],
) -> None:
    calls = _install_mock_process_video(monkeypatch)
    resp = client.post(
        "/predict",
        files={"file": ("../../secret/match clip.MP4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")},
    )
    assert resp.status_code == 200
    assert len(calls) == 1
    call = calls[0]
    assert call["weights_path"] == Path("weights/e6.pt")
    assert call["conf"] == pytest.approx(0.25)
    assert call["referee_filter"] is True
    assert call["input_path"].name == "input.mp4"
    assert call["output_path"].name == "output.mp4"

    body = resp.json()
    assert body["model"] == "E7b"
    assert body["input"] == "match_clip.mp4"
    assert body["weights"] == "weights/e6.pt"
    assert body["conf"] == pytest.approx(0.25)
    assert body["frame_count"] == 2
    assert body["total_detections"] == 3
    assert body["avg_detections"] == pytest.approx(1.5)
    assert body["referee_filter"]["enabled"] is True
    assert body["referee_filter"]["weights"] == "weights/e7b_filter.pt"
    assert len(body["frames"]) == 2

    assert len(tracked_tmpdirs) == 1
    tmp_dir = tracked_tmpdirs[0]
    assert str(tmp_dir) not in resp.text
    assert not tmp_dir.exists()


@pytest.mark.parametrize(
    ("model_id", "expected_weights", "conf_value"),
    [
        ("E6", Path("weights/e6.pt"), 0.4),
        ("E0", Path("weights/yolov8n.pt"), 0.35),
    ],
)
def test_predict_e6_and_e0_disable_referee_filter(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tracked_tmpdirs: list[Path],
    model_id: str,
    expected_weights: Path,
    conf_value: float,
) -> None:
    calls = _install_mock_process_video(monkeypatch)
    resp = client.post(
        "/predict",
        files={"file": ("clip.mp4", b"fake-mp4-data", "video/mp4")},
        data={"model": model_id, "conf": str(conf_value), "output": "json"},
    )
    assert resp.status_code == 200
    assert len(calls) == 1
    assert calls[0]["weights_path"] == expected_weights
    assert calls[0]["conf"] == pytest.approx(conf_value)
    assert calls[0]["referee_filter"] is False

    body = resp.json()
    assert body["model"] == model_id
    assert body["referee_filter"] == {"enabled": False}
    assert all(not d.exists() for d in tracked_tmpdirs)


def test_predict_output_mp4_streams_and_cleans_up(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tracked_tmpdirs: list[Path],
) -> None:
    expected_bytes = b"\x00\x00\x00\x18ftypmp42rendered-video-payload"
    calls = _install_mock_process_video(monkeypatch, mp4_bytes=expected_bytes)

    resp = client.post(
        "/predict",
        files={"file": ("C:\\private\\demo clip.mp4", b"input-bytes", "video/mp4")},
        data={"model": "E7b", "output": "mp4"},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("video/mp4")
    assert "demo_clip_e7b.mp4" in resp.headers.get("content-disposition", "")
    assert resp.headers["x-pitchvision-model"] == "E7b"
    assert resp.headers["x-pitchvision-frames"] == "2"
    assert resp.headers["x-pitchvision-detections"] == "3"
    assert resp.content == expected_bytes
    assert len(calls) == 1 and calls[0]["referee_filter"] is True
    assert len(tracked_tmpdirs) == 1 and not tracked_tmpdirs[0].exists()


def test_predict_rejects_invalid_inputs_with_4xx(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tracked_tmpdirs: list[Path],
) -> None:
    assert api.MAX_UPLOAD_BYTES == 50 * 1024 * 1024

    # Unsupported model names (E2/E4/unknown)
    for bad_model in ("E2", "E4", "unknown"):
        r = client.post(
            "/predict",
            files={"file": ("demo.mp4", b"data", "video/mp4")},
            data={"model": bad_model},
        )
        assert 400 <= r.status_code < 500

    # Invalid confidence values
    for bad_conf in ("-0.01", "1.01", "nan", "abc"):
        r = client.post(
            "/predict",
            files={"file": ("demo.mp4", b"data", "video/mp4")},
            data={"conf": bad_conf},
        )
        assert 400 <= r.status_code < 500

    # Invalid output mode
    r = client.post(
        "/predict",
        files={"file": ("demo.mp4", b"data", "video/mp4")},
        data={"output": "avi"},
    )
    assert 400 <= r.status_code < 500

    # Invalid extension
    r = client.post(
        "/predict",
        files={"file": ("clip.avi", b"data", "video/mp4")},
    )
    assert r.status_code == 400

    # Unsupported content type
    r = client.post(
        "/predict",
        files={"file": ("clip.mp4", b"data", "text/plain")},
    )
    assert r.status_code == 415

    # Empty file
    r = client.post(
        "/predict",
        files={"file": ("empty.mp4", b"", "video/mp4")},
    )
    assert r.status_code == 400

    # Exceeds size cap (monkeypatched to 16 bytes for fast unit test)
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 16)
    r = client.post(
        "/predict",
        files={"file": ("big.mp4", b"x" * 17, "video/mp4")},
    )
    assert r.status_code == 413

    assert all(not d.exists() for d in tracked_tmpdirs)


def test_predict_corrupt_video_and_missing_weights(
    caplog: pytest.LogCaptureFixture,
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tracked_tmpdirs: list[Path],
) -> None:
    def _raise_corrupt(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise ValueError("Не удалось открыть видео: /secret/temp/input.mp4")

    monkeypatch.setattr(video, "process_video", _raise_corrupt)
    r = client.post(
        "/predict",
        files={"file": ("corrupt.mp4", b"not-a-video", "video/mp4")},
    )
    assert r.status_code == 400
    assert "/secret/temp" not in r.text
    assert "/secret/temp" not in caplog.text
    assert "reason=ValueError" in caplog.text

    def _raise_missing(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise FileNotFoundError("weights/e6.pt")

    monkeypatch.setattr(video, "process_video", _raise_missing)
    r = client.post(
        "/predict",
        files={"file": ("valid.mp4", b"video-bytes", "video/mp4")},
    )
    assert r.status_code == 503
    assert all(not d.exists() for d in tracked_tmpdirs)
