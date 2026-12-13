import argparse
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"


def build_demo():
    imgs = sorted(
        (ROOT / "data/player/test/images").glob("08fd33_0_*_png*.jpg"),
        key=lambda p: int(p.stem.split("_")[2]),
    )
    if not imgs:
        raise FileNotFoundError("No images found in data/player/test/images")
    ASSETS.mkdir(parents=True, exist_ok=True)
    first = cv2.imread(str(imgs[0]))
    if first is None:
        raise RuntimeError(f"Cannot read {imgs[0]}")
    cv2.imwrite(str(ASSETS / "preview.jpg"), first, [cv2.IMWRITE_JPEG_QUALITY, 95])
    h, w = first.shape[:2]
    w, h = w - w % 2, h - h % 2
    writer = imageio_ffmpeg.write_frames(
        str(ASSETS / "demo.mp4"),
        (w, h),
        pix_fmt_in="bgr24",
        pix_fmt_out="yuv420p",
        fps=2,
        codec="libx264",
        macro_block_size=1,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for p in imgs:
            frame = cv2.imread(str(p))
            if frame is None:
                continue
            if frame.shape[1] != w or frame.shape[0] != h:
                frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
            writer.send(frame.tobytes())
    finally:
        writer.close()


def read_frame(path: Path, idx: int = 2):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open {path}")
    frame = None
    for i in range(idx + 1):
        ok, f = cap.read()
        if not ok:
            break
        if i == idx:
            frame = f
    cap.release()
    if frame is None:
        raise RuntimeError(f"Frame {idx} not found in {path}")
    return frame


def build_compare():
    ASSETS.mkdir(parents=True, exist_ok=True)
    f0, f1 = read_frame(ASSETS / "E0.mp4", 2), read_frame(ASSETS / "E1.mp4", 2)
    if f1.shape[0] != f0.shape[0]:
        nw = round(f1.shape[1] * f0.shape[0] / f1.shape[0])
        f1 = cv2.resize(f1, (nw, f0.shape[0]), interpolation=cv2.INTER_AREA)
    h, w0, w1 = f0.shape[0], f0.shape[1], f1.shape[1]
    pad, bar = max(12, h // 45), max(48, h // 11)
    canvas = np.full((bar + h + pad, w0 + w1 + pad * 3, 3), (32, 28, 24), dtype=np.uint8)
    canvas[bar:bar + h, pad:pad + w0] = f0
    canvas[bar:bar + h, pad * 2 + w0:pad * 2 + w0 + w1] = f1
    canvas[bar - 3:bar, pad:pad + w0] = (184, 226, 78)
    canvas[bar - 3:bar, pad * 2 + w0:pad * 2 + w0 + w1] = (184, 226, 78)
    scale = max(0.7, bar / 52.0)
    thick = max(2, round(scale * 2))
    for title, x0, wi in [("E0", pad, w0), ("E1", pad * 2 + w0, w1)]:
        (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.putText(
            canvas, title, (x0 + (wi - tw) // 2, (bar + th) // 2 - 2),
            cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 248, 250), thick, cv2.LINE_AA,
        )
    cv2.imwrite(str(ASSETS / "comparison.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    build_compare() if args.compare else build_demo()


if __name__ == "__main__":
    main()
