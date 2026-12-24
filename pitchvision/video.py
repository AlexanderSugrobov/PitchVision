from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np

from pitchvision.adaptive import Adaptive
from pitchvision.e7_filter import DEFAULT_WEIGHTS as E7B_FILTER_WEIGHTS
from pitchvision.e7_filter import RefereeFilter
from pitchvision.log_config import configure_logging

logger = logging.getLogger("pitchvision.video")

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

MODELS = {
    "E0": {"title": "E0 · YOLOv8n (COCO person)", "weights": "weights/yolov8n.pt", "label": "person"},
    "E2": {"title": "E2 · PitchVision (player)", "weights": "weights/e2.pt", "label": "player"},
    "E4": {"title": "E4 · Adaptive (E2 + E3)", "weights": "E4", "label": "player"},
    "E6": {"title": "E6 · PitchVision (player)", "weights": "weights/e6.pt", "label": "player"},
    "E7b": {"title": "E7b · PitchVision (player + referee filter)", "weights": "weights/e6.pt", "label": "player"},
}
MINT_BGR = (157, 229, 46)
DARK_BGR = (20, 24, 28)


def _to_list(val: Any) -> list[Any]:
    if val is None:
        return []
    if hasattr(val, "cpu"):
        val = val.cpu()
    if hasattr(val, "numpy"):
        val = val.numpy()
    return val.tolist() if hasattr(val, "tolist") else list(val)


def pad_even(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    pb, pr = h % 2, w % 2
    if pb or pr:
        return cv2.copyMakeBorder(frame, 0, pb, 0, pr, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return frame


def load_model(weights_path: Path) -> Any:
    if not weights_path.is_file():
        raise FileNotFoundError(f"Файл весов не найден: {weights_path}")
    if YOLO is None:
        raise RuntimeError("Библиотека ultralytics не установлена")
    try:
        return YOLO(str(weights_path))
    except Exception as exc:
        raise RuntimeError(f"Не удалось загрузить веса '{weights_path}': {exc}") from exc


def _extract_detections(result: Any, conf: float, fallback_label: str) -> list[dict[str, Any]]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    names = getattr(result, "names", None)
    label = names.get(0, fallback_label) if isinstance(names, dict) else fallback_label
    dets: list[dict[str, Any]] = []
    for box, score, cid in zip(_to_list(boxes.xyxy), _to_list(boxes.conf), _to_list(boxes.cls)):
        if int(cid) != 0 or float(score) < conf:
            continue
        dets.append({
            "class_id": 0, "class": str(label), "confidence": round(float(score), 4),
            "xyxy": [round(float(v), 2) for v in box[:4]],
        })
    return dets


def draw_annotations(frame: np.ndarray, detections: list[dict[str, Any]], expert: str | None = None) -> np.ndarray:
    for det in detections:
        x1, y1, x2, y2 = (round(v) for v in det["xyxy"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), MINT_BGR, 2)
        tag = f"{det['class']} {det['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(y1, th + 8)
        cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 8, ty), MINT_BGR, -1)
        cv2.putText(frame, tag, (x1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, DARK_BGR, 1, cv2.LINE_AA)
    badge = f"Count: {len(detections)} | {expert}" if expert else f"Count: {len(detections)}"
    (bw, bh), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.rectangle(frame, (12, 12), (28 + bw, 28 + bh), DARK_BGR, -1)
    cv2.rectangle(frame, (12, 12), (28 + bw, 28 + bh), MINT_BGR, 2)
    cv2.putText(frame, badge, (20, 20 + bh), cv2.FONT_HERSHEY_SIMPLEX, 0.65, MINT_BGR, 2, cv2.LINE_AA)
    return frame


def _same_path(a: Path, b: Path) -> bool:
    try:
        if a.exists() and b.exists() and os.path.samefile(a, b):
            return True
    except OSError:
        pass
    try:
        return os.path.normcase(str(a.resolve())) == os.path.normcase(str(b.resolve()))
    except OSError:
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _verify_video(video_path: Path, expected_frames: int) -> None:
    if not video_path.is_file() or video_path.stat().st_size == 0:
        raise RuntimeError(f"Выходной MP4 отсутствует или пуст: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Не удалось открыть записанный MP4: {video_path}")
    count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            count += 1
    finally:
        cap.release()
    if count != expected_frames:
        raise RuntimeError(f"Несовпадение числа кадров в MP4: {count} вместо {expected_frames}")


def process_video(
    input_path: str | Path,
    weights_path: str | Path,
    output_path: str | Path,
    conf: float = 0.25,
    progress_cb: Callable[[int, int, float], None] | None = None,
    referee_filter: bool = False,
) -> dict[str, Any]:
    in_path, w_path, out_mp4 = Path(input_path), Path(weights_path), Path(output_path)
    if not 0.0 <= conf <= 1.0:
        raise ValueError(f"Порог уверенности должен быть в диапазоне [0, 1], получено: {conf}")
    if out_mp4.suffix.lower() != ".mp4":
        raise ValueError(f"Выходной файл должен иметь расширение .mp4: {out_mp4}")
    out_json = out_mp4.with_suffix(".json")
    if out_mp4.is_dir() or out_json.is_dir():
        raise ValueError(f"Выходной путь является каталогом: {out_mp4}")
    is_e4 = w_path in (Path("E4"), Path("E4").resolve())
    protected_weights = (Path("weights/e2.pt"), Path("weights/e3.pt")) if is_e4 else (w_path,)
    if referee_filter:
        protected_weights = (*protected_weights, E7B_FILTER_WEIGHTS)
    for target, label in ((out_mp4, "выходной MP4"), (out_json, "выходной JSON")):
        if _same_path(target, in_path):
            raise ValueError(f"Путь ({label}) совпадает с входным видео: {target}")
        if any(_same_path(target, p) for p in protected_weights):
            raise ValueError(f"Путь ({label}) совпадает с файлом весов: {target}")
    if _same_path(out_mp4, out_json):
        raise ValueError(f"Путь выходного MP4 совпадает с путём JSON: {out_mp4}")
    if not in_path.is_file():
        raise FileNotFoundError(f"Входное видео не найдено: {in_path}")
    logger.info("Starting inference weights=%s conf=%.2f referee_filter=%s", w_path.name, conf, referee_filter)
    model = Adaptive(load_model) if is_e4 else load_model(w_path)
    ref_filter = RefereeFilter() if referee_filter else None
    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Не удалось открыть видео (повреждённый файл или формат): {in_path}")
    raw_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = float(raw_fps) if raw_fps and math.isfinite(raw_fps) and raw_fps > 0 else 25.0
    total_est = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    logger.debug("Video metadata fps=%.2f estimated_frames=%d", fps, total_est)
    try:
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix=f".{out_mp4.stem}_", dir=out_mp4.parent))
    except BaseException:
        cap.release()
        raise
    tmp_mp4 = tmp_dir / out_mp4.name
    tmp_json = tmp_dir / out_json.name
    fallback_label = "player" if is_e4 or "player" in w_path.stem.lower() else "person"
    writer, out_w, out_h, frames_meta, total_dets, filtered_dets, idx = None, 0, 0, [], 0, 0, 0
    t0 = time.perf_counter()
    try:
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if frame.ndim != 3 or frame.shape[2] != 3:
                    raise ValueError(f"Некорректный формат кадра #{idx}")
                frame = pad_even(frame)
                h, w = frame.shape[:2]
                if writer is None:
                    out_w, out_h = w, h
                    writer = imageio_ffmpeg.write_frames(
                        str(tmp_mp4), (out_w, out_h), fps=fps, codec="libx264",
                        pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=1,
                        output_params=["-movflags", "+faststart"],
                    )
                    writer.send(None)
                elif (w, h) != (out_w, out_h):
                    frame = cv2.resize(frame, (out_w, out_h))
                res = model.predict(frame, conf=conf, iou=0.6, classes=[0], imgsz=640, device="cpu", verbose=False)
                expert = model.expert if is_e4 else None
                dets = _extract_detections(res[0], conf, fallback_label) if res else []
                removed = 0
                if ref_filter is not None:
                    before_count = len(dets)
                    dets = ref_filter.filter(frame, dets)
                    removed = before_count - len(dets)
                    filtered_dets += removed
                total_dets += len(dets)
                frames_meta.append({
                    "frame": idx, "time_sec": round(idx / fps, 4), "width": out_w, "height": out_h,
                    "count": len(dets), "detections": dets,
                    **({"expert": expert} if is_e4 else {}),
                    **({"referee_filtered": removed} if ref_filter is not None else {}),
                })
                annotated = draw_annotations(frame, dets, expert=expert)
                writer.send(np.ascontiguousarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)))
                idx += 1
                if progress_cb is not None:
                    progress_cb(idx, total_est, idx / max(time.perf_counter() - t0, 1e-6))
        except BaseException:
            if writer is not None:
                with contextlib.suppress(Exception):
                    writer.close()
            raise
        finally:
            cap.release()
        if writer is not None:
            writer.close()
        if idx == 0:
            raise ValueError(f"Видео повреждено или не содержит читаемых кадров: {in_path}")
        _verify_video(tmp_mp4, idx)
        elapsed = max(time.perf_counter() - t0, 1e-6)
        proc_fps = idx / elapsed
        payload = {
            "input": str(in_path), "weights": str(w_path), "conf": conf, "fps": round(fps, 3),
            "width": out_w, "height": out_h, "frame_count": idx, "total_detections": total_dets,
            "processing_fps": round(proc_fps, 2),
            **({
                "referee_filter": {
                    "enabled": True,
                    "weights": str(ref_filter.weights_path),
                    "threshold": ref_filter.threshold,
                    "min_detections": ref_filter.min_detections,
                    "filtered_detections": filtered_dets,
                }
            } if ref_filter is not None else {}),
            "frames": frames_meta,
        }
        tmp_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_mp4, out_mp4)
        os.replace(tmp_json, out_json)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    logger.info("Finished inference frames=%d detections=%d fps=%.2f", idx, total_dets, proc_fps)
    return {
        "output_mp4": str(out_mp4), "output_json": str(out_json), "frame_count": idx,
        "total_detections": total_dets, "avg_detections": round(total_dets / idx, 2),
        "fps": round(fps, 3), "processing_fps": round(proc_fps, 2),
        "elapsed_sec": round(elapsed, 2), "width": out_w, "height": out_h,
        **({
            "referee_filter": True,
            "referee_filter_weights": str(ref_filter.weights_path),
            "filtered_detections": filtered_dets,
        } if ref_filter is not None else {}),
    }


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description="PitchVision — потоковая детекция игроков на видео")
    parser.add_argument("--input", required=True, help="Путь к входному MP4")
    parser.add_argument("--weights", required=True, help="Путь к весам YOLO (.pt)")
    parser.add_argument("--output", required=True, help="Путь к выходному MP4 (рядом сохранится JSON)")
    parser.add_argument("--conf", type=float, default=0.25, help="Порог уверенности [0..1]")
    parser.add_argument("--referee-filter", action="store_true", help="Включить фильтр арбитра E7b")
    args = parser.parse_args(argv)
    try:
        stats = process_video(
            args.input, args.weights, args.output, conf=args.conf,
            **({"referee_filter": True} if args.referee_filter else {}),
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("Ошибка: %s", exc)
        return 1
    print(f"Готово: {stats['output_mp4']} | {stats['output_json']} ({stats['frame_count']} кадр., {stats['processing_fps']} FPS)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
