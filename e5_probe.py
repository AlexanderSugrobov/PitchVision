import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from pitchvision.adaptive import Adaptive

PREDICT_KW = {
    "device": "cpu",
    "imgsz": 640,
    "conf": 0.25,
    "iou": 0.6,
    "classes": [0],
    "verbose": False,
}


def _to_np(val):
    val = val.detach() if hasattr(val, "detach") else val
    val = val.cpu() if hasattr(val, "cpu") else val
    return np.asarray(val.numpy() if hasattr(val, "numpy") else val, dtype=float)


def _sample_gray_frames(video_path, num_samples=16):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unreadable video: {video_path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        grays = []
        if total > 0:
            if total > 20:
                indices = np.linspace(
                    int(0.05 * total), int(0.95 * (total - 1)), num_samples, dtype=int
                )
            else:
                indices = np.linspace(0, total - 1, min(total, num_samples), dtype=int)
            for idx in np.unique(indices):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    grays.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if len(grays) < 2:
            grays.clear()
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            stride = max(1, total // num_samples) if total > num_samples else 10
            i = 0
            while len(grays) < num_samples:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if i % stride == 0 and frame.size > 0:
                    grays.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                i += 1
        return grays
    finally:
        cap.release()


def detect_crop_bounds(video_path):
    grays = _sample_gray_frames(video_path)
    if len(grays) < 2:
        return None
    height = grays[0].shape[0]
    lit = [g for g in grays if g.shape[0] == height and float(np.percentile(g, 95)) >= 25.0]
    if len(lit) < 2:
        return None

    means, tops, bottoms = [], [], []
    for g in lit:
        row_mean = g.mean(axis=1)
        row_p95 = np.percentile(g, 95, axis=1)
        non_dark = np.flatnonzero(~((row_mean <= 12.0) & (row_p95 <= 20.0)))
        if non_dark.size == 0:
            continue
        means.append(row_mean)
        tops.append(int(non_dark[0]))
        bottoms.append(int(non_dark[-1]) + 1)

    if len(means) < 2:
        return None

    med_mean = np.median(np.stack(means, axis=0), axis=0)
    tops_arr = np.asarray(tops, dtype=int)
    bottoms_arr = np.asarray(bottoms, dtype=int)
    min_bar = max(4, int(0.01 * height))

    def _has_sharp_edge(bar_band, lit_band, edge_band):
        if bar_band.size == 0 or lit_band.size == 0 or edge_band.size == 0:
            return False
        bar_lvl = float(np.median(bar_band))
        lit_lvl = float(np.median(lit_band))
        edge_peak = float(np.max(edge_band))
        return (
            bar_lvl <= 12.0
            and lit_lvl >= 25.0
            and (lit_lvl - bar_lvl) >= 20.0
            and (edge_peak - bar_lvl) >= 20.0
        )

    top = int(tops_arr.min())
    top_ok = (
        top >= min_bar
        and float(np.mean(tops_arr <= top + 4)) >= 0.75
        and _has_sharp_edge(
            med_mean[max(0, top - 8) : top],
            med_mean[top : min(height, top + 8)],
            med_mean[top : min(height, top + 4)],
        )
    )

    bottom = int(bottoms_arr.max())
    bottom_ok = (
        (height - bottom) >= min_bar
        and float(np.mean(bottoms_arr >= bottom - 4)) >= 0.75
        and _has_sharp_edge(
            med_mean[bottom : min(height, bottom + 8)],
            med_mean[max(0, bottom - 8) : bottom],
            med_mean[max(0, bottom - 4) : bottom],
        )
    )

    y0 = top if top_ok else 0
    y1 = bottom if bottom_ok else height
    if (y1 - y0) < max(32, int(0.15 * height)):
        return None
    return y0, y1


def _extract_boxes(res, y_offset):
    boxes = getattr(res, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = _to_np(boxes.xyxy).reshape(-1, 4)
    conf = _to_np(boxes.conf).reshape(-1)
    return [
        {
            "xyxy": [float(x1), float(y1 + y_offset), float(x2), float(y2 + y_offset)],
            "score": float(score),
        }
        for (x1, y1, x2, y2), score in zip(xyxy, conf)
    ]


def _load_model(weights):
    if weights.upper() == "E4":
        return Adaptive(YOLO)
    return YOLO(weights)


def run_probe(input_path, weights, output_path, crop=False):
    detected = detect_crop_bounds(input_path) if crop else None
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise ValueError(f"Unreadable video: {input_path}")
    try:
        ok, first = cap.read()
        if not ok or first is None or first.size == 0:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            payload = {
                "input": str(input_path),
                "weights": weights,
                "width": width,
                "height": height,
                "crop_enabled": bool(crop),
                "crop_bounds": {"x0": 0, "y0": 0, "x1": width, "y1": height},
                "prediction_seconds": 0.0,
                "frames": [],
            }
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            return payload

        height, width = first.shape[:2]
        if detected is not None and 0 <= detected[0] < detected[1] <= height:
            y0, y1 = detected
        else:
            y0, y1 = 0, height
        model = _load_model(weights)

        model.predict(first[y0:y1], **PREDICT_KW)
        if hasattr(model, "reset"):
            model.reset()

        frames = []
        predict_seconds = 0.0
        idx = 0
        frame = first
        while True:
            cropped = frame[y0:y1]
            t0 = time.perf_counter()
            res = model.predict(cropped, **PREDICT_KW)[0]
            predict_seconds += time.perf_counter() - t0
            frames.append(
                {
                    "frame": idx,
                    "expert": getattr(model, "expert", None),
                    "boxes": _extract_boxes(res, y0),
                }
            )
            idx += 1
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                break
    finally:
        cap.release()

    payload = {
        "input": str(input_path),
        "weights": weights,
        "width": int(width),
        "height": int(height),
        "crop_enabled": bool(crop),
        "crop_bounds": {"x0": 0, "y0": int(y0), "x1": int(width), "y1": int(y1)},
        "prediction_seconds": round(predict_seconds, 6),
        "frames": frames,
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Sequential CPU video probe for E4 or YOLO .pt weights.")
    parser.add_argument("--input", required=True, help="Path to input MP4 video.")
    parser.add_argument("--weights", required=True, help="E4 or path to .pt weights.")
    parser.add_argument("--output", required=True, help="Path to output JSON file.")
    parser.add_argument("--crop", action="store_true", help="Detect and crop stable near-black top/bottom bars.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_probe(args.input, args.weights, args.output, crop=args.crop)


if __name__ == "__main__":
    main()
