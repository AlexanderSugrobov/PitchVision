from pathlib import Path

import cv2
import numpy as np


def _to_np(v):
    v = v.detach() if hasattr(v, "detach") else v
    v = v.cpu() if hasattr(v, "cpu") else v
    return np.asarray(v.numpy() if hasattr(v, "numpy") else v, dtype=float)


def _thumb(frame):
    g = (
        frame
        if frame.ndim == 2
        else (
            frame[:, :, 0]
            if frame.shape[2] == 1
            else cv2.cvtColor(
                frame,
                cv2.COLOR_BGRA2GRAY if frame.shape[2] == 4 else cv2.COLOR_BGR2GRAY,
            )
        )
    )
    return cv2.resize(g, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)


def _heights(res, scale, min_conf=0.25):
    boxes = getattr(res, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return np.empty(0, dtype=float)
    keep = _to_np(boxes.conf).reshape(-1) >= min_conf
    xyxy = _to_np(boxes.xyxy).reshape(-1, 4)[keep]
    return (xyxy[:, 3] - xyxy[:, 1]) / float(scale)


def _filter(res, conf):
    boxes = getattr(res, "boxes", None)
    if boxes is None:
        return res
    s = boxes.conf
    return res[s >= conf if hasattr(s, "shape") else np.asarray(s, dtype=float) >= conf]


class Adaptive:
    def __init__(self, load, directory=Path("weights")):
        d = Path(directory)
        self.e2, self.e3 = load(d / "e2.pt"), load(d / "e3.pt")
        self.names = {0: "player"}
        self.reset()

    def reset(self):
        self.expert, self._prev = "E2", None

    def predict(self, frame, **kwargs):
        scale = min(frame.shape[0], frame.shape[1])
        if scale <= 0:
            raise ValueError("Empty frame")
        conf = 0.25 if kwargs.get("conf") is None else float(kwargs["conf"])
        kw = {**kwargs, "conf": min(conf, 0.25)}
        thumb = _thumb(frame)
        if self._prev is not None and float(np.mean(np.abs(thumb - self._prev))) > 35.0:
            self.reset()
        self._prev = thumb
        r2, r3 = self.e2.predict(frame, **kw)[0], self.e3.predict(frame, **kw)[0]
        h2, h3, hi3 = (
            _heights(r2, scale),
            _heights(r3, scale),
            _heights(r3, scale, 0.60),
        )
        thresh = 0.30 if self.expert == "E3" else 0.40
        self.expert = (
            "E3"
            if (
                (float(hi3.max()) if hi3.size else 0.0) >= 0.65
                or (
                    (float(h3.max()) if h3.size else 0.0) >= thresh
                    and int(np.sum(h2 < 0.20)) < 6
                )
            )
            else "E2"
        )
        return [_filter(r3 if self.expert == "E3" else r2, conf)]

    def predict_stills(self, paths, **kwargs):
        kw = {**kwargs, "conf": 0.001 if kwargs.get("conf") is None else kwargs["conf"]}
        for path in paths:
            self.reset()
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f"Unreadable image: {path}")
            yield self.predict(frame, **kw)[0]
