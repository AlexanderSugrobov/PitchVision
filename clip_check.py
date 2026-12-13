import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

W, H = 604, 576
BOXES_PATH, OUT_VIDEO = Path("reports/clip_boxes.json"), Path("logs/e1_vs_e2.mp4")
IMG_DIR, LBL_DIR, W1_PATH, W2_PATH = (
    Path("data/clip/valid/images"),
    Path("data/clip/valid/labels"),
    Path("weights/e1.pt"),
    Path("weights/e2.pt"),
)
is_num = lambda v: (
    isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
)


def load_boxes(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or len(data) != 4:
        raise ValueError("clip_boxes.json must be a dict with 4 frames")
    parsed = {}
    for k, raw in data.items():
        if (
            not isinstance(k, str)
            or not k.isdigit()
            or str(int(k)) != k
            or not isinstance(raw, list)
        ):
            raise ValueError(f"Invalid key/value for {k!r}")
        boxes = [raw] if len(raw) == 4 and all(is_num(x) for x in raw) else raw
        if not all(
            isinstance(b, list) and len(b) == 4 and all(is_num(x) for x in b)
            for b in boxes
        ):
            raise ValueError(f"Invalid boxes for frame {k}")
        if any(
            not (0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H) for x1, y1, x2, y2 in boxes
        ):
            raise ValueError(f"Box out of {W}x{H} in frame {k}")
        parsed[int(k)] = [[float(x) for x in b] for b in boxes]
    return parsed


def export_clip(inp):
    boxes_map, frames, cap = load_boxes(BOXES_PATH), {}, cv2.VideoCapture(str(inp))
    try:
        for idx in range(max(boxes_map) + 1):
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Cannot read requested frames from video")
            if frame.ndim != 3 or frame.shape[:2] != (H, W):
                raise ValueError(f"Video must be strictly {W}x{H}")
            if idx in boxes_map:
                frames[idx] = frame
    finally:
        cap.release()
    for d, ext in ((IMG_DIR, ".jpg"), (LBL_DIR, ".txt")):
        if d.exists():
            if not d.is_dir():
                raise ValueError(f"Unexpected entry: {d}")
            for p in d.iterdir():
                s = p.stem
                if (
                    p.is_symlink()
                    or not p.is_file()
                    or p.suffix != ext
                    or s not in {f"f{i}" for i in boxes_map}
                ):
                    raise ValueError(f"Unexpected entry in {d}: {p.name}")
    for d in (IMG_DIR, LBL_DIR):
        d.mkdir(parents=True, exist_ok=True)
    for idx in sorted(boxes_map):
        stem = f"f{idx}"
        if not cv2.imwrite(str(IMG_DIR / f"{stem}.jpg"), frames[idx]):
            raise OSError(f"Failed to write {stem}.jpg")
        lines = [
            f"0 {(x1 + x2) / (2 * W):.6f} {(y1 + y2) / (2 * H):.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"
            for x1, y1, x2, y2 in boxes_map[idx]
        ]
        (LBL_DIR / f"{stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
    stems = {f"f{idx}" for idx in boxes_map}
    if {p.name for p in IMG_DIR.iterdir()} != {f"{s}.jpg" for s in stems} or {
        p.name for p in LBL_DIR.iterdir()
    } != {f"{s}.txt" for s in stems}:
        raise ValueError("Unexpected files in dataset directories")


def draw_boxes(img, res, color):
    out = img.copy()
    for x1, y1, x2, y2 in (
        res.boxes.xyxy.cpu().numpy() if res.boxes is not None and len(res.boxes) else ()
    ):
        cv2.rectangle(out, (round(x1), round(y1)), (round(x2), round(y2)), color, 2)
    return out


def render_video(inp):
    if inp.resolve() == OUT_VIDEO.resolve() or not (
        W1_PATH.is_file() and W2_PATH.is_file()
    ):
        raise ValueError("Output matches input or weights/e1.pt, weights/e2.pt missing")
    import imageio_ffmpeg
    from ultralytics import YOLO

    m1, m2, cap, writer = (
        YOLO(str(W1_PATH)),
        YOLO(str(W2_PATH)),
        cv2.VideoCapture(str(inp)),
        None,
    )
    kw = {
        "conf": 0.25,
        "iou": 0.6,
        "classes": [0],
        "imgsz": 640,
        "device": "cpu",
        "verbose": False,
    }
    try:
        ok, frame = cap.read()
        if not ok or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Input video has no valid BGR frames")
        h, w, bar_h = frame.shape[0], frame.shape[1], 32 + (frame.shape[0] % 2)
        bar = np.full((bar_h, w * 2, 3), 24, dtype=np.uint8)
        cv2.line(bar, (w, 0), (w, bar_h - 1), (90, 90, 90), 1)
        cv2.putText(
            bar,
            "E1",
            (12, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            bar,
            "E2",
            (w + 12, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 80, 255),
            2,
            cv2.LINE_AA,
        )
        fps = next(
            (v for v in (cap.get(cv2.CAP_PROP_FPS),) if math.isfinite(v) and v > 0),
            25.0,
        )
        OUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio_ffmpeg.write_frames(
            str(OUT_VIDEO),
            (w * 2, h + bar_h),
            fps=fps,
            pix_fmt_in="bgr24",
            codec="libx264",
            macro_block_size=1,
            quality=5,
            output_params=["-preset", "fast", "-movflags", "+faststart"],
        )
        writer.send(None)
        while ok:
            if frame.shape[:2] != (h, w):
                raise ValueError("Inconsistent frame size")
            pair = np.hstack(
                (
                    draw_boxes(frame, m1.predict(frame, **kw)[0], (255, 255, 0)),
                    draw_boxes(frame, m2.predict(frame, **kw)[0], (0, 80, 255)),
                )
            )
            writer.send(np.ascontiguousarray(np.vstack((bar, pair))))
            ok, frame = cap.read()
    finally:
        writer and writer.close()
        cap.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--video", action="store_true")
    args = p.parse_args()
    inp = Path(args.input)
    if not inp.is_file() or inp.suffix.lower() != ".mp4":
        raise ValueError(f"Expected existing .mp4 file: {inp}")
    (render_video if args.video else export_clip)(inp)
