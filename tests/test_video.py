from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from pitchvision import video

_REAL_VERIFY_VIDEO = video._verify_video


@pytest.fixture(autouse=True)
def _mock_verify_video(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(video, "_verify_video", lambda path, expected: None)


class FakeCap:
    def __init__(self, frames: list[np.ndarray], fps: float = 20.0, opened: bool = True):
        self.frames, self.fps, self.opened, self.i = frames, fps, opened, 0

    def isOpened(self) -> bool:
        return self.opened

    def get(self, prop: int) -> float:
        return self.fps if prop == cv2.CAP_PROP_FPS else float(len(self.frames)) if prop == cv2.CAP_PROP_FRAME_COUNT else 0.0

    def read(self):
        if not self.opened or self.i >= len(self.frames):
            return False, None
        frame = self.frames[self.i]
        self.i += 1
        return True, frame.copy()

    def release(self) -> None:
        pass


class FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = np.array(xyxy), np.array(conf), np.array(cls)

    def __len__(self) -> int:
        return len(self.cls)


class FakeResult:
    def __init__(self, boxes, names=None):
        self.boxes, self.names = boxes, names or {0: "player"}


def make_writer(meta: dict, written: list[np.ndarray]):
    def _write(path, size, **kw):
        meta.update(path=path, size=size, **kw)

        def _gen():
            try:
                while True:
                    written.append((yield))
            finally:
                Path(path).write_bytes(b"ftypmp42")

        return _gen()
    return _write


def test_normal_video_odd_padding_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog):
    monkeypatch.setenv("PITCHVISION_LOG_LEVEL", "DEBUG")
    in_mp4, weights, out_mp4 = tmp_path / "in.mp4", tmp_path / "player.pt", tmp_path / "out.mp4"
    in_mp4.write_bytes(b"x")
    weights.write_bytes(b"w")
    frames = [np.zeros((47, 63, 3), dtype=np.uint8), np.zeros((47, 63, 3), dtype=np.uint8)]
    calls, meta, written = [], {}, []
    outputs = [FakeResult(FakeBoxes([[10, 5, 30, 40], [1, 1, 5, 5]], [0.91, 0.99], [0, 2])), FakeResult(None)]

    class FakeYOLO:
        def __init__(self, _):
            self.k = 0

        def predict(self, frame, **kw):
            calls.append(kw)
            r = outputs[self.k]
            self.k += 1
            return [r]

    monkeypatch.setattr(video, "YOLO", FakeYOLO)
    monkeypatch.setattr(video.cv2, "VideoCapture", lambda _: FakeCap(frames, fps=25.0))
    monkeypatch.setattr(video.imageio_ffmpeg, "write_frames", make_writer(meta, written))

    assert video.main(["--input", str(in_mp4), "--weights", str(weights), "--output", str(out_mp4), "--conf", "0.3"]) == 0
    assert "Video metadata" in caplog.text
    assert "Finished inference frames=2 detections=1" in caplog.text
    assert out_mp4.is_file() and out_mp4.with_suffix(".json").is_file()
    assert meta["size"] == (64, 48) and meta["codec"] == "libx264" and meta["pix_fmt_out"] == "yuv420p"
    assert len(written) == 2 and all(f.shape == (48, 64, 3) for f in written)
    assert calls[0]["classes"] == [0] and calls[0]["imgsz"] == 640 and calls[0]["device"] == "cpu" and calls[0]["iou"] == 0.6
    data = json.loads(out_mp4.with_suffix(".json").read_text(encoding="utf-8"))
    assert data["frame_count"] == 2 and data["width"] == 64 and data["height"] == 48
    assert len(data["frames"][0]["detections"]) == 1 and data["frames"][0]["detections"][0]["class"] == "player"
    assert data["frames"][1]["detections"] == [] and data["frames"][1]["time_sec"] == 0.04


def test_empty_detections_and_zero_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    in_mp4, weights, out_mp4 = tmp_path / "e.mp4", tmp_path / "yolov8n.pt", tmp_path / "e_out.mp4"
    in_mp4.write_bytes(b"x")
    weights.write_bytes(b"w")
    meta, written, ticks = {}, [], []

    class EmptyYOLO:
        def __init__(self, _):
            pass

        def predict(self, frame, **kw):
            return [FakeResult(FakeBoxes([], [], []), {0: "person"})]

    monkeypatch.setattr(video, "YOLO", EmptyYOLO)
    monkeypatch.setattr(video.cv2, "VideoCapture", lambda _: FakeCap([np.zeros((32, 32, 3), dtype=np.uint8)] * 3))
    monkeypatch.setattr(video.imageio_ffmpeg, "write_frames", make_writer(meta, written))

    stats = video.process_video(in_mp4, weights, out_mp4, progress_cb=lambda i, t, f: ticks.append((i, t)))
    assert stats["frame_count"] == 3 and stats["total_detections"] == 0 and len(ticks) == 3
    data = json.loads(out_mp4.with_suffix(".json").read_text(encoding="utf-8"))
    assert [fr["count"] for fr in data["frames"]] == [0, 0, 0]

    monkeypatch.setattr(video.cv2, "VideoCapture", lambda _: FakeCap([], opened=True))
    with pytest.raises(ValueError, match="не содержит"):
        video.process_video(in_mp4, weights, tmp_path / "zero.mp4")


def test_corrupt_video_and_bad_weights_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog):
    in_mp4, weights, out_mp4 = tmp_path / "bad.mp4", tmp_path / "bad.pt", tmp_path / "bad_out.mp4"
    in_mp4.write_bytes(b"corrupt")
    weights.write_bytes(b"w")

    monkeypatch.setattr(video, "YOLO", lambda _: object())
    monkeypatch.setattr(video.cv2, "VideoCapture", lambda _: FakeCap([], opened=False))
    assert video.main(["--input", str(in_mp4), "--weights", str(weights), "--output", str(out_mp4)]) != 0
    assert "Ошибка" in caplog.text

    assert video.main(["--input", str(in_mp4), "--weights", str(tmp_path / "missing.pt"), "--output", str(out_mp4)]) != 0
    assert "не найден" in caplog.text

    def broken_yolo(_):
        raise RuntimeError("corrupt weights")

    monkeypatch.setattr(video, "YOLO", broken_yolo)
    assert video.main(["--input", str(in_mp4), "--weights", str(weights), "--output", str(out_mp4)]) != 0
    assert "Не удалось загрузить веса" in caplog.text


def test_output_guards_and_atomic_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    in_mp4, weights = tmp_path / "in.mp4", tmp_path / "player.pt"
    out_mp4, out_json = tmp_path / "out.mp4", tmp_path / "out.json"
    in_mp4.write_bytes(b"in")
    weights.write_bytes(b"w")
    out_mp4.write_bytes(b"prev_mp4")
    out_json.write_text("prev_json", encoding="utf-8")

    with pytest.raises(ValueError, match=r"\.mp4"):
        video.process_video(in_mp4, weights, tmp_path / "out.avi")
    with pytest.raises(ValueError, match="входным"):
        video.process_video(in_mp4, weights, in_mp4)
    alias_mp4 = tmp_path / "alias.mp4"
    try:
        alias_mp4.hardlink_to(in_mp4)
    except OSError:
        alias_mp4 = tmp_path / "." / "in.mp4"
    with pytest.raises(ValueError, match="входным"):
        video.process_video(in_mp4, weights, alias_mp4)
    in_json = tmp_path / "j.json"
    in_json.write_bytes(b"x")
    with pytest.raises(ValueError, match="входным"):
        video.process_video(in_json, weights, tmp_path / "j.mp4")
    w_mp4 = tmp_path / "w.mp4"
    w_mp4.write_bytes(b"w")
    with pytest.raises(ValueError, match="весов"):
        video.process_video(in_mp4, w_mp4, w_mp4)

    class DummyYOLO:
        def __init__(self, _):
            pass

        def predict(self, frame, **kw):
            return [FakeResult(None)]

    def failing_writer(path, size, **kw):
        def _gen():
            try:
                while True:
                    yield
            finally:
                Path(path).write_bytes(b"broken")
                raise RuntimeError("ffmpeg encode error")
        return _gen()

    monkeypatch.setattr(video, "YOLO", DummyYOLO)
    monkeypatch.setattr(video.cv2, "VideoCapture", lambda _: FakeCap([np.zeros((32, 32, 3), dtype=np.uint8)]))
    monkeypatch.setattr(video.imageio_ffmpeg, "write_frames", failing_writer)

    with pytest.raises(RuntimeError, match="ffmpeg encode error"):
        video.process_video(in_mp4, weights, out_mp4)
    assert out_mp4.read_bytes() == b"prev_mp4"
    assert out_json.read_text(encoding="utf-8") == "prev_json"
    assert not any(p.is_dir() for p in tmp_path.iterdir())


def test_verify_video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mp4 = tmp_path / "v.mp4"
    mp4.write_bytes(b"")
    with pytest.raises(RuntimeError, match="пуст"):
        _REAL_VERIFY_VIDEO(mp4, 1)

    mp4.write_bytes(b"data")
    monkeypatch.setattr(video.cv2, "VideoCapture", lambda _: FakeCap([], opened=False))
    with pytest.raises(RuntimeError, match="открыть"):
        _REAL_VERIFY_VIDEO(mp4, 1)

    frames = [np.zeros((16, 16, 3), dtype=np.uint8), np.zeros((16, 16, 3), dtype=np.uint8)]
    monkeypatch.setattr(video.cv2, "VideoCapture", lambda _: FakeCap(frames, opened=True))
    with pytest.raises(RuntimeError, match="Несовпадение"):
        _REAL_VERIFY_VIDEO(mp4, 3)
    _REAL_VERIFY_VIDEO(mp4, 2)
