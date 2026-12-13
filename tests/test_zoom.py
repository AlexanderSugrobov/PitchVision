import random
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import zoom


def _sample_img() -> Image.Image:
    img = Image.new("RGB", (1280, 720), (40, 110, 50))
    for x in range(0, 1280, 160):
        img.paste((x // 5, 80, 200 - x // 8), (x, 0, x + 80, 720))
    return img


def test_clip_labels_threshold_outside_and_yolo() -> None:
    boxes = [
        (150.0, 75.0, 250.0, 125.0),
        (35.0, 50.0, 135.0, 150.0),
        (34.0, 50.0, 134.0, 150.0),
        (0.0, 0.0, 80.0, 40.0),
        (320.0, 60.0, 360.0, 110.0),
    ]
    assert zoom.clip_labels(boxes, 100, 50, 200, 100) == [
        "0 0.500000 0.500000 0.500000 0.500000",
        "0 0.087500 0.500000 0.175000 1.000000",
    ]


def test_make_crop_determinism_size_and_min_objects() -> None:
    img = _sample_img()
    boxes = [(600 + i * 20, 340, 618 + i * 20, 380) for i in range(4)]
    res1 = zoom.make_crop(img, boxes, "train", random.Random(zoom.SEED))
    res2 = zoom.make_crop(img, boxes, "train", random.Random(zoom.SEED))
    assert res1 is not None and res2 is not None
    assert res1[0].size == (zoom.OUT_W, zoom.OUT_H)
    assert len(res1[1]) >= zoom.MIN_PLAYERS
    assert res1[1] == res2[1] and res1[0].tobytes() == res2[0].tobytes()
    assert zoom.make_crop(img, boxes[:2], "train", random.Random(zoom.SEED)) is None
    spread = [
        (0.0, 0.0, 20.0, 20.0),
        (1260.0, 0.0, 1280.0, 20.0),
        (0.0, 700.0, 20.0, 720.0),
    ]
    assert zoom.make_crop(img, spread, "valid", random.Random(zoom.SEED)) is None


def test_main_splits_yaml_excludes_test_and_disjoint_prefixes(
    tmp_path: Path, monkeypatch
) -> None:
    src, dst = tmp_path / "player", tmp_path / "zoom"
    lbl = "\n".join(f"0 {0.49 + i * 0.01:.2f} 0.50 0.02 0.06" for i in range(4)) + "\n"
    spec = {"train": ["tr_01", "tr_02"], "valid": ["va_01"], "test": ["te_01"]}
    for split, stems in spec.items():
        (src / split / "images").mkdir(parents=True)
        (src / split / "labels").mkdir(parents=True)
        for stem in stems:
            _sample_img().save(src / split / "images" / f"{stem}.jpg", format="JPEG")
            (src / split / "labels" / f"{stem}.txt").write_text(lbl, encoding="utf-8")
    monkeypatch.setattr(zoom, "SRC", src)
    monkeypatch.setattr(zoom, "DST", dst)
    zoom.main()
    assert not (dst / "test").exists()
    for split in ("train", "valid"):
        stems = spec[split]
        assert sorted(p.stem for p in (src / split / "images").glob("*.jpg")) == stems
        assert sorted(p.stem for p in (dst / split / "images").glob("*.jpg")) == stems
        assert sorted(p.stem for p in (dst / split / "labels").glob("*.txt")) == stems
        for stem in stems:
            with (
                Image.open(src / split / "images" / f"{stem}.jpg") as orig,
                Image.open(dst / split / "images" / f"{stem}.jpg") as crop,
            ):
                assert orig.size == (1280, 720) and crop.size == (
                    zoom.OUT_W,
                    zoom.OUT_H,
                )
            assert (src / split / "labels" / f"{stem}.txt").read_text(
                encoding="utf-8"
            ) == lbl
            assert (
                len(
                    (dst / split / "labels" / f"{stem}.txt")
                    .read_text(encoding="utf-8")
                    .splitlines()
                )
                >= zoom.MIN_PLAYERS
            )
    paths = lambda s: [
        f'  - "{(b / s / "images").resolve().as_posix()}"' for b in (src, dst)
    ]
    assert (dst / "data.yaml").read_text(encoding="utf-8").splitlines() == [
        "train:",
        *paths("train"),
        "val:",
        *paths("valid"),
        "names: [player]",
    ]
    pref = lambda d: {p.stem.split("_")[0] for p in d.glob("*.jpg")}
    tr_p, va_p, te_p = (
        pref(dst / "train" / "images"),
        pref(dst / "valid" / "images"),
        pref(src / "test" / "images"),
    )
    assert tr_p and va_p and te_p
    assert tr_p.isdisjoint(va_p) and tr_p.isdisjoint(te_p) and va_p.isdisjoint(te_p)
