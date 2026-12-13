import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import close_train
import compare_four
import e3_inputs


class _Arr:
    def __init__(self, data):
        self._data = data

    def cpu(self):
        return self

    def tolist(self):
        return self._data


class _Boxes:
    def __init__(self, xyxy, conf):
        self.xyxy = _Arr(xyxy)
        self.conf = _Arr(conf)

    def __len__(self):
        return len(self.conf._data)


class _FakeYOLO:
    def __init__(self, weights):
        self.weights = weights

    def predict(self, *args, **kwargs):
        return [SimpleNamespace(boxes=_Boxes([[20.0, 20.0, 180.0, 320.0]], [0.9]))]


def _patch_close_paths(monkeypatch, tmp_path: Path):
    weights = tmp_path / "weights/yolov8n.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    weights.write_bytes(b"stub")
    photos_dir = tmp_path / "data/e3raw/photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (200, 400), (120, 140, 160)).save(photos_dir / "gold0001.jpg")

    close_dir = tmp_path / "data/close"
    img_dir = close_dir / "train/images"
    lbl_dir = close_dir / "train/labels"
    data_yaml = close_dir / "data.yaml"
    manifest = tmp_path / "reports/close_manifest.json"

    monkeypatch.setattr(close_train, "ROOT", tmp_path)
    monkeypatch.setattr(close_train, "WEIGHTS", weights)
    monkeypatch.setattr(close_train, "PHOTOS_DIR", photos_dir)
    monkeypatch.setattr(close_train, "CLOSE_DIR", close_dir)
    monkeypatch.setattr(close_train, "IMG_DIR", img_dir)
    monkeypatch.setattr(close_train, "LBL_DIR", lbl_dir)
    monkeypatch.setattr(close_train, "DATA_YAML", data_yaml)
    monkeypatch.setattr(close_train, "MANIFEST", manifest)
    monkeypatch.setattr(close_train, "YOLO", _FakeYOLO)
    return img_dir, lbl_dir, data_yaml, manifest


def _make_video(path: Path, size=(64, 64), frames=1) -> None:
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h))
    assert writer.isOpened()
    for _ in range(frames):
        writer.write(np.zeros((h, w, 3), dtype=np.uint8))
    writer.release()
    assert path.is_file() and path.stat().st_size > 0


def test_to_yolo_and_make_social_letterbox():
    assert close_train.to_yolo((100, 50, 300, 250), 400, 500) == pytest.approx(
        [0.5, 0.3, 0.5, 0.4]
    )
    clamped = close_train.to_yolo((-50, -20, 500, 600), 400, 500)
    assert all(0.0 <= v <= 1.0 for v in clamped)
    assert clamped[2] == 1.0 and clamped[3] == 1.0

    wide = Image.new("RGB", (1152, 576), (200, 200, 200))
    canvas, boxes = close_train.make_social(wide, [(100, 40, 500, 240)])
    assert canvas.size == (576, 1024)
    assert canvas.getpixel((288, 0)) == (0, 0, 0)
    assert canvas.getpixel((288, 367)) == (0, 0, 0)
    assert canvas.getpixel((288, 656)) == (0, 0, 0)
    assert canvas.getpixel((288, 1023)) == (0, 0, 0)
    center = canvas.getpixel((288, 512))
    assert all(165 <= c <= 175 for c in center)
    assert boxes[0] == pytest.approx([150 / 576, 438 / 1024, 200 / 576, 100 / 1024])

    tall = Image.new("RGB", (256, 1024), (200, 200, 200))
    t_canvas, t_boxes = close_train.make_social(tall, [(0, 0, 128, 512)])
    assert t_canvas.getpixel((0, 512)) == (0, 0, 0)
    assert t_canvas.getpixel((159, 512)) == (0, 0, 0)
    assert t_canvas.getpixel((416, 512)) == (0, 0, 0)
    assert t_canvas.getpixel((575, 512)) == (0, 0, 0)
    assert t_boxes[0] == pytest.approx([224 / 576, 256 / 1024, 128 / 576, 512 / 1024])


def test_close_train_prepare_excludes_test_and_clip(monkeypatch, tmp_path):
    img_dir, lbl_dir, data_yaml, manifest = _patch_close_paths(monkeypatch, tmp_path)
    close_train.prepare()

    assert (img_dir / "gold0001_orig.jpg").is_file()
    assert (img_dir / "gold0001_social.jpg").is_file()
    assert (lbl_dir / "gold0001_orig.txt").is_file()
    assert (lbl_dir / "gold0001_social.txt").is_file()
    assert manifest.is_file()

    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    all_splits = cfg["train"] + cfg["val"]
    for entry in all_splits:
        rel = Path(entry).relative_to(tmp_path.resolve()).as_posix().lower()
        assert "test" not in rel
        assert "second" not in rel
        assert "clip" not in rel
        assert ".mp4" not in rel
    assert [
        Path(p).relative_to(tmp_path.resolve()).as_posix() for p in cfg["train"]
    ] == [
        "data/player/train/images",
        "data/zoom/train/images",
        "data/close/train/images",
    ]
    assert [Path(p).relative_to(tmp_path.resolve()).as_posix() for p in cfg["val"]] == [
        "data/player/valid/images",
        "data/zoom/valid/images",
    ]


@pytest.mark.parametrize(
    "target,fname", [("img", "stale_orig.jpg"), ("lbl", "stale_orig.txt")]
)
def test_close_train_prepare_rejects_stale_files(monkeypatch, tmp_path, target, fname):
    img_dir, lbl_dir, data_yaml, manifest = _patch_close_paths(monkeypatch, tmp_path)
    stale_dir = img_dir if target == "img" else lbl_dir
    stale_dir.mkdir(parents=True, exist_ok=True)
    stale_file = stale_dir / fname
    stale_file.write_text("keep", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Stale"):
        close_train.prepare()

    assert stale_file.is_file()
    assert not (img_dir / "gold0001_orig.jpg").exists()
    assert not data_yaml.exists()
    assert not manifest.exists()


def test_compare_four_run_render_sha_mismatch_before_write(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "clip.mp4"
    _make_video(video)
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    real_sha = compare_four.file_sha256(video)
    for model in compare_four.MODELS:
        sha = "0" * 64 if model == "E3" else real_sha
        (logs_dir / f"sample_{model}_boxes.json").write_text(
            json.dumps({"sha256": sha, "fps": 25.0, "frames": [[]]}),
            encoding="utf-8",
        )

    before = {p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises((ValueError, RuntimeError)) as exc:
        compare_four.run_render(video, "sample")

    msg = str(exc.value).lower()
    assert any(k in msg for k in ("sha", "hash", "mismatch"))
    after = {p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()}
    assert after == before


def test_e3_inputs_sha_mismatch_and_extra_files_before_write(monkeypatch, tmp_path):
    photos_out = tmp_path / "data/e3raw/photos"
    golden = tmp_path / "reports/golden_rows.json"
    golden.parent.mkdir(parents=True, exist_ok=True)
    golden.write_text("[0]", encoding="utf-8")
    sec_img = tmp_path / "data/second/valid/images"
    sec_lbl = tmp_path / "data/second/valid/labels"
    sec_boxes = tmp_path / "reports/second_boxes.json"
    sec_boxes.write_text(json.dumps({"0": [[10, 20, 110, 220]]}), encoding="utf-8")

    monkeypatch.setattr(e3_inputs, "PHOTOS_OUT", photos_out)
    monkeypatch.setattr(e3_inputs, "GOLDEN_ROWS", golden)
    monkeypatch.setattr(e3_inputs, "SECOND_IMG_DIR", sec_img)
    monkeypatch.setattr(e3_inputs, "SECOND_LBL_DIR", sec_lbl)
    monkeypatch.setattr(e3_inputs, "SECOND_BOXES", sec_boxes)

    bad_pq = tmp_path / "bad.parquet"
    bad_pq.write_bytes(b"not-valid-parquet")
    with pytest.raises(ValueError, match="SHA256"):
        e3_inputs.extract_photos(bad_pq)
    assert not photos_out.exists()

    bad_mp4 = tmp_path / "bad.mp4"
    bad_mp4.write_bytes(b"not-valid-mp4")
    with pytest.raises(ValueError, match="SHA256"):
        e3_inputs.extract_second(bad_mp4)
    assert not sec_img.exists() and not sec_lbl.exists()

    monkeypatch.setattr(e3_inputs, "PHOTOS_SHA256", e3_inputs.file_sha256(bad_pq))
    photos_out.mkdir(parents=True)
    extra_photo = photos_out / "extra.jpg"
    extra_photo.write_bytes(b"keep")
    with pytest.raises(RuntimeError, match="Extra files"):
        e3_inputs.extract_photos(bad_pq)
    assert extra_photo.is_file() and not (photos_out / "gold0000.jpg").exists()

    monkeypatch.setattr(e3_inputs, "SECOND_SHA256", e3_inputs.file_sha256(bad_mp4))
    sec_img.mkdir(parents=True)
    extra_frame = sec_img / "extra.png"
    extra_frame.write_bytes(b"keep")
    with pytest.raises(RuntimeError, match="Extra files"):
        e3_inputs.extract_second(bad_mp4)
    assert extra_frame.is_file() and not (sec_img / "f0.png").exists()
