from pathlib import Path

import cv2
import numpy as np
import pytest

from pitchvision.adaptive import Adaptive


class FakeBoxes:
    def __init__(self, xyxy, conf):
        self.xyxy, self.conf = (
            np.asarray(xyxy, dtype=float).reshape(-1, 4),
            np.asarray(conf, dtype=float).reshape(-1),
        )

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, mask):
        return FakeBoxes(self.xyxy[mask], self.conf[mask])


class FakeResults:
    def __init__(self, boxes, tag):
        self.boxes, self.tag = boxes, tag

    def __getitem__(self, mask):
        return FakeResults(self.boxes[mask], self.tag)


class FakeModel:
    def __init__(self, tag):
        self.tag, self.dets, self.calls = tag, [], []

    def predict(self, frame, **kwargs):
        self.calls.append(dict(kwargs))
        arr = np.asarray(self.dets, dtype=float).reshape(-1, 5)
        keep = arr[:, 4] >= kwargs.get("conf", 0.25)
        return [FakeResults(FakeBoxes(arr[keep, :4], arr[keep, 4]), self.tag)]


def box(h, conf=0.9):
    return (0.0, 0.0, 10.0, float(h), float(conf))


def frame_of(v, h=100, w=100):
    return np.full((h, w, 3), v, dtype=np.uint8)


def make_adaptive(directory=Path("w")):
    loaded, models = [], {}

    def load(p):
        assert isinstance(p, Path)
        loaded.append(p)
        models[p.stem] = FakeModel(p.stem.upper())
        return models[p.stem]

    return Adaptive(load, directory=directory), models["e2"], models["e3"], loaded


def test_load_kwargs_and_user_conf():
    m, e2, e3, loaded = make_adaptive(Path("weights"))
    assert loaded == [Path("weights/e2.pt"), Path("weights/e3.pt")]
    assert m.names == {0: "player"} and m.expert == "E2"
    e2.dets, e3.dets = [box(10, 0.9)], [box(45, 0.30), box(45, 0.80)]
    kw = {
        "conf": 0.5,
        "iou": 0.6,
        "classes": [0],
        "imgsz": 640,
        "device": "cpu",
        "verbose": False,
    }
    out = m.predict(frame_of(10, 100, 200), **kw)
    assert m.expert == "E3" and len(out) == 1 and out[0].tag == "E3"
    assert out[0].boxes.conf.tolist() == pytest.approx([0.80])
    assert e2.calls[-1] == e3.calls[-1] == {**kw, "conf": 0.25}
    m.reset()
    e2.dets, e3.dets = [box(10, 0.05)], [box(50, 0.24)]
    out = m.predict(frame_of(10), conf=0.001)
    assert e2.calls[-1]["conf"] == e3.calls[-1]["conf"] == 0.001
    assert (
        m.expert == "E2"
        and out[0].tag == "E2"
        and out[0].boxes.conf.tolist() == pytest.approx([0.05])
    )


def test_boundaries_empty_and_crowd():
    m, e2, e3, _ = make_adaptive()
    out = m.predict(frame_of(0))
    assert m.expert == "E2" and out[0].tag == "E2" and len(out[0].boxes) == 0
    for d2, d3, exp, dims in [
        ([], [box(39.9)], "E2", (100, 100)),
        ([], [box(40.0, 0.249)], "E2", (100, 100)),
        ([], [box(40.0, 0.25)], "E3", (100, 100)),
        ([], [box(40.0)], "E3", (200, 100)),
        ([box(19.9)] * 5, [box(45)], "E3", (100, 100)),
        ([box(20.0)] * 6, [box(45)], "E3", (100, 100)),
        ([box(19.9, 0.24)] * 6, [box(45)], "E3", (100, 100)),
        ([box(19.9, 0.25)] * 6, [box(45)], "E2", (100, 100)),
        ([box(19.9, 0.25)] * 6, [box(65.0, 0.60)], "E3", (100, 100)),
        ([box(19.9, 0.25)] * 6, [box(65.0, 0.59)], "E2", (100, 100)),
        ([box(19.9, 0.25)] * 6, [box(64.9, 0.90)], "E2", (100, 100)),
        ([box(19.9, 0.25)] * 6, [box(70.0, 0.59), box(50.0, 0.90)], "E2", (100, 100)),
    ]:
        m.reset()
        e2.dets, e3.dets = d2, d3
        m.predict(frame_of(0, *dims), conf=0.1)
        assert m.expert == exp


def test_hysteresis_and_scene_cut():
    m, e2, e3, _ = make_adaptive()
    for v, d2, d3, exp in [
        (10, [], [box(40)], "E3"),
        (45, [], [box(30)], "E3"),
        (81, [], [box(35)], "E2"),
        (81, [], [box(40)], "E3"),
        (81, [], [box(29.9)], "E2"),
        (81, [], [box(35)], "E2"),
        (81, [], [box(40)], "E3"),
        (81, [box(15)] * 6, [box(35)], "E2"),
    ]:
        e2.dets, e3.dets = d2, d3
        m.predict(frame_of(v))
        assert m.expert == exp


def test_predict_stills_reset_and_corrupt(tmp_path):
    p1, p2, bad = tmp_path / "a.png", tmp_path / "b.png", tmp_path / "bad.png"
    for p in (p1, p2):
        cv2.imwrite(str(p), frame_of(10))
    bad.write_bytes(b"bad")
    m, _, e3, _ = make_adaptive()
    gen = m.predict_stills([p1, p2])
    e3.dets = [box(45)]
    r1 = next(gen)
    assert (
        isinstance(r1, FakeResults)
        and r1.tag == "E3"
        and m.expert == "E3"
        and e3.calls[-1]["conf"] == 0.001
    )
    e3.dets = [box(35)]
    r2 = next(gen)
    assert r2.tag == "E2" and m.expert == "E2"
    with pytest.raises(ValueError):
        list(m.predict_stills([bad]))
