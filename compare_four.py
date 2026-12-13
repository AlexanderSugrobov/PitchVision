import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

MODELS = ("E0", "E1", "E2", "E3")
WEIGHTS = {
    "E0": "weights/yolov8n.pt",
    "E1": "weights/e1.pt",
    "E2": "weights/e2.pt",
    "E3": "weights/e3.pt",
}
COLORS = {
    "E0": (70, 70, 255),
    "E1": (0, 200, 255),
    "E2": (255, 160, 60),
    "E3": (190, 245, 100),
}
TILE_W, TILE_H, HDR_H, CROP_Y = 604, 576, 40, 224


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_infer(video: Path, tag: str, model_name: str) -> None:
    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    model, frames = YOLO(WEIGHTS[model_name]), []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = model.predict(
                frame,
                imgsz=640,
                device="cpu",
                conf=0.25,
                iou=0.6,
                classes=[0],
                verbose=False,
            )[0]
            boxes = []
            if res.boxes is not None and len(res.boxes):
                xyxy, confs = res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()
                boxes = [
                    [
                        round(float(x1), 2),
                        round(float(y1), 2),
                        round(float(x2), 2),
                        round(float(y2), 2),
                        round(float(c), 4),
                    ]
                    for (x1, y1, x2, y2), c in zip(xyxy, confs)
                ]
            frames.append(boxes)
    finally:
        cap.release()
    out = Path("logs") / f"{tag}_{model_name}_boxes.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"sha256": file_sha256(video), "fps": fps, "frames": frames}),
        encoding="utf-8",
    )


def run_render(video: Path, tag: str) -> None:
    import imageio_ffmpeg

    sha, data = file_sha256(video), {}
    for m in MODELS:
        p = Path("logs") / f"{tag}_{m}_boxes.json"
        data[m] = json.loads(p.read_text(encoding="utf-8"))
        if data[m].get("sha256") != sha:
            raise ValueError(f"SHA mismatch in {p}")
    counts = {len(data[m]["frames"]) for m in MODELS}
    if len(counts) != 1:
        raise ValueError(f"Frame count mismatch: {counts}")
    n_frames = counts.pop()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or data["E0"].get("fps") or 25.0
    cell_h = TILE_H + HDR_H
    out_mp4 = Path("logs") / f"{tag}_four.mp4"
    if video.resolve() == out_mp4.resolve() or (
        out_mp4.exists() and video.exists() and video.samefile(out_mp4)
    ):
        raise ValueError(f"Output path matches input video: {out_mp4}")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(out_mp4),
        (TILE_W * 2, cell_h * 2),
        fps=fps,
        codec="libx264",
        pix_fmt_in="bgr24",
        pix_fmt_out="yuv420p",
        macro_block_size=2,
        output_params=["-an"],
    )
    writer.send(None)
    rows, idx = [], 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx >= n_frames:
                raise ValueError("Video has more frames than JSON files")
            t = idx / fps
            base, y_off = (
                (frame[CROP_Y : frame.shape[0] - CROP_Y], CROP_Y)
                if tag == "second"
                else (frame, 0)
            )
            bh, bw = base.shape[:2]
            ox, oy = (TILE_W - bw) // 2, (TILE_H - bh) // 2
            canvas = np.zeros((cell_h * 2, TILE_W * 2, 3), dtype=np.uint8)
            row = [idx, f"{t:.3f}"]
            for k, m in enumerate(MODELS):
                boxes, color = data[m]["frames"][idx], COLORS[m]
                row.extend([len(boxes), sum(1 for b in boxes if b[3] - b[1] >= 288)])
                view = base.copy()
                for x1, y1, x2, y2, conf in boxes:
                    ny1, ny2 = y1 - y_off, y2 - y_off
                    if ny2 <= 0 or ny1 >= bh:
                        continue
                    p1 = (max(0, round(x1)), max(0, round(ny1)))
                    p2 = (min(bw - 1, round(x2)), min(bh - 1, round(ny2)))
                    cv2.rectangle(view, p1, p2, color, 2)
                    cv2.putText(
                        view,
                        f"{conf:.2f}",
                        (p1[0] + 2, max(14, p1[1] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color,
                        1,
                        cv2.LINE_AA,
                    )
                gx, gy = (k % 2) * TILE_W, (k // 2) * cell_h
                canvas[gy : gy + HDR_H, gx : gx + TILE_W] = (28, 28, 28)
                canvas[gy + HDR_H - 2 : gy + HDR_H, gx : gx + TILE_W] = color
                cv2.putText(
                    canvas,
                    f"{m}  {t:06.2f}s  boxes:{len(boxes)}",
                    (gx + 10, gy + 27),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                    cv2.LINE_AA,
                )
                canvas[
                    gy + HDR_H + oy : gy + HDR_H + oy + bh, gx + ox : gx + ox + bw
                ] = view
            writer.send(canvas.tobytes())
            rows.append(row)
            idx += 1
    finally:
        cap.release()
        writer.close()
    if idx != n_frames:
        raise ValueError(f"Video frame count {idx} != JSON frame count {n_frames}")
    out_csv = Path("reports") / f"{tag}_coverage.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "frame",
                "time_s",
                *(f"{m}_{s}" for m in MODELS for s in ("boxes", "ge288")),
            ]
        )
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--tag", required=True, choices=("first", "second"))
    ap.add_argument("--model", required=True, choices=(*MODELS, "render"))
    args = ap.parse_args()
    run_render(args.input, args.tag) if args.model == "render" else run_infer(
        args.input, args.tag, args.model
    )


if __name__ == "__main__":
    main()
