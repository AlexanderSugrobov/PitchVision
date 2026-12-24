from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np

from pitchvision import e7_filter, evaluate, video
from pitchvision.log_config import configure_logging

logger = logging.getLogger("pitchvision.final_eval")

DEFAULT_IMAGES_DIR = Path("data/grouped/test/images")
DEFAULT_E6_WEIGHTS = Path("weights/e6.pt")
DEFAULT_OUTPUT = Path("reports/final_test.json")
IMG_EXTS = {".jpg", ".jpeg", ".png"}
PLAYER_CLASSES = {1, 2}
REFEREE_CLASS = 3
IGNORED_CLASS = 0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_yolo_labels(
    label_path: Path,
) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]], int]:
    players: list[tuple[float, float, float, float]] = []
    refs: list[tuple[float, float, float, float]] = []
    ignored = 0
    if not label_path.is_file():
        return players, refs, ignored
    for line_no, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = raw_line.split()
        if not parts:
            continue
        if len(parts) < 5:
            raise ValueError(f"Malformed YOLO label at {label_path}:{line_no}: {raw_line!r}")
        cls_id = int(float(parts[0]))
        box = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        if cls_id in PLAYER_CLASSES:
            players.append(box)
        elif cls_id == REFEREE_CLASS:
            refs.append(box)
        elif cls_id == IGNORED_CLASS:
            ignored += 1
    return players, refs, ignored


def yolo_to_xyxy(
    norm_boxes: list[tuple[float, float, float, float]],
    width: int,
    height: int,
) -> np.ndarray:
    if not norm_boxes:
        return np.zeros((0, 4), dtype=np.float32)
    rows = [
        [
            (xc - bw / 2.0) * width,
            (yc - bh / 2.0) * height,
            (xc + bw / 2.0) * width,
            (yc + bh / 2.0) * height,
        ]
        for xc, yc, bw, bh in norm_boxes
    ]
    return np.asarray(rows, dtype=np.float32)


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def eval_image_variant(
    dets: list[dict[str, Any]],
    gt_players: np.ndarray,
    gt_refs: np.ndarray,
    match_iou: float = 0.5,
) -> dict[str, Any]:
    ordered = sorted(dets, key=lambda d: float(d["confidence"]), reverse=True)
    pred_boxes = (
        np.asarray([d["xyxy"] for d in ordered], dtype=np.float32)
        if ordered
        else np.zeros((0, 4), dtype=np.float32)
    )

    iou_players = evaluate.box_iou(pred_boxes, gt_players)
    matched_gt = np.zeros(len(gt_players), dtype=bool)
    tp = 0
    fp = 0
    for pi in range(len(pred_boxes)):
        if len(gt_players) == 0:
            fp += 1
            continue
        unmatched = np.where(matched_gt, -1.0, iou_players[pi])
        gi = int(np.argmax(unmatched))
        if unmatched[gi] >= match_iou:
            matched_gt[gi] = True
            tp += 1
        else:
            fp += 1
    fn = len(gt_players) - tp

    refs_hit = 0
    if len(pred_boxes) > 0 and len(gt_refs) > 0:
        if len(gt_players) > 0:
            non_player_preds = pred_boxes[~np.any(iou_players >= match_iou, axis=1)]
        else:
            non_player_preds = pred_boxes
        if len(non_player_preds) > 0:
            iou_refs = evaluate.box_iou(non_player_preds, gt_refs)
            refs_hit = int(np.sum(np.any(iou_refs >= match_iou, axis=0)))

    precision, recall, f1 = _prf(tp, fp, fn)
    return {
        "predictions": len(ordered),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "refs_hit": refs_hit,
    }


def run_eval(
    images_dir: Path = DEFAULT_IMAGES_DIR,
    labels_dir: Path | None = None,
    e6_weights: Path = DEFAULT_E6_WEIGHTS,
    filter_weights: Path = e7_filter.DEFAULT_WEIGHTS,
    output_path: Path = DEFAULT_OUTPUT,
    conf: float = 0.25,
    nms_iou: float = 0.6,
    match_iou: float = 0.5,
    imgsz: int = 640,
    expected_images: int = 50,
    expected_players: int = 1019,
) -> dict[str, Any]:
    lbl_dir = labels_dir if labels_dir is not None else images_dir.parent / "labels"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not lbl_dir.is_dir():
        raise FileNotFoundError(f"Labels directory not found: {lbl_dir}")

    imgs = sorted(
        (p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS),
        key=lambda p: p.name,
    )
    if len(imgs) != expected_images:
        raise AssertionError(f"Expected {expected_images} images in {images_dir}, found {len(imgs)}")

    parsed_labels: list[
        tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]], int]
    ] = []
    gt_players_total = 0
    gt_refs_total = 0
    gt_ignored_total = 0
    for img_path in imgs:
        players_norm, refs_norm, ignored = parse_yolo_labels(lbl_dir / f"{img_path.stem}.txt")
        parsed_labels.append((players_norm, refs_norm, ignored))
        gt_players_total += len(players_norm)
        gt_refs_total += len(refs_norm)
        gt_ignored_total += ignored

    if gt_players_total != expected_players:
        raise AssertionError(
            f"Expected {expected_players} GT players in {lbl_dir}, found {gt_players_total}"
        )

    model = video.load_model(e6_weights)
    ref_filter = e7_filter.RefereeFilter(weights_path=filter_weights)

    weights_info = {
        "e6": {
            "path": str(e6_weights),
            "sha256": sha256_file(e6_weights),
            "bytes": e6_weights.stat().st_size,
        },
        "e7b_filter": {
            "path": str(filter_weights),
            "sha256": sha256_file(filter_weights),
            "bytes": filter_weights.stat().st_size,
        },
    }

    totals: dict[str, dict[str, int]] = {
        "E6": {"predictions": 0, "tp": 0, "fp": 0, "fn": 0, "refs_hit": 0, "removed": 0},
        "E7b": {"predictions": 0, "tp": 0, "fp": 0, "fn": 0, "refs_hit": 0, "removed": 0},
    }
    per_image: list[dict[str, Any]] = []

    for img_path, (players_norm, refs_norm, ignored) in zip(imgs, parsed_labels):
        frame = cv2.imread(str(img_path))
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Failed to read BGR image: {img_path}")
        h, w = frame.shape[:2]
        gt_players = yolo_to_xyxy(players_norm, w, h)
        gt_refs = yolo_to_xyxy(refs_norm, w, h)

        res = model.predict(
            frame,
            conf=conf,
            iou=nms_iou,
            classes=[0],
            imgsz=imgsz,
            device="cpu",
            verbose=False,
        )
        e6_dets = video._extract_detections(res[0], conf, "player") if res else []
        e7b_dets = ref_filter.filter(frame, e6_dets)
        removed = len(e6_dets) - len(e7b_dets)

        e6_row = eval_image_variant(e6_dets, gt_players, gt_refs, match_iou=match_iou)
        e7b_row = eval_image_variant(e7b_dets, gt_players, gt_refs, match_iou=match_iou)

        for name, row, rem in (("E6", e6_row, 0), ("E7b", e7b_row, removed)):
            totals[name]["predictions"] += row["predictions"]
            totals[name]["tp"] += row["tp"]
            totals[name]["fp"] += row["fp"]
            totals[name]["fn"] += row["fn"]
            totals[name]["refs_hit"] += row["refs_hit"]
            totals[name]["removed"] += rem

        per_image.append({
            "image": img_path.name,
            "width": w,
            "height": h,
            "gt_players": len(gt_players),
            "gt_refs": len(gt_refs),
            "gt_ignored": ignored,
            "removed": removed,
            "E6": e6_row,
            "E7b": e7b_row,
        })

    variants: dict[str, dict[str, Any]] = {}
    for name in ("E6", "E7b"):
        t = totals[name]
        prec, rec, f1 = _prf(t["tp"], t["fp"], t["fn"])
        variants[name] = {
            "predictions": t["predictions"],
            "tp": t["tp"],
            "fp": t["fp"],
            "fn": t["fn"],
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "refs_hit": t["refs_hit"],
            "removed": t["removed"],
        }

    delta = {
        "tp": variants["E7b"]["tp"] - variants["E6"]["tp"],
        "fp": variants["E7b"]["fp"] - variants["E6"]["fp"],
        "fn": variants["E7b"]["fn"] - variants["E6"]["fn"],
        "precision": round(variants["E7b"]["precision"] - variants["E6"]["precision"], 6),
        "recall": round(variants["E7b"]["recall"] - variants["E6"]["recall"], 6),
        "f1": round(variants["E7b"]["f1"] - variants["E6"]["f1"], 6),
        "refs_hit": variants["E7b"]["refs_hit"] - variants["E6"]["refs_hit"],
        "removed": variants["E7b"]["removed"],
    }

    report: dict[str, Any] = {
        "config": {
            "images_dir": str(images_dir),
            "labels_dir": str(lbl_dir),
            "conf": conf,
            "nms_iou": nms_iou,
            "match_iou": match_iou,
            "imgsz": imgsz,
            "classes": [0],
            "device": "cpu",
            "referee_filter": {
                "threshold": ref_filter.threshold,
                "min_detections": ref_filter.min_detections,
            },
        },
        "weights": weights_info,
        "gt": {
            "images": len(imgs),
            "players": gt_players_total,
            "referees": gt_refs_total,
            "ignored_class0": gt_ignored_total,
        },
        "removed": variants["E7b"]["removed"],
        "totals": variants,
        "delta_e7b_minus_e6": delta,
        "per_image": per_image,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "Evaluation finished images=%d e6_f1=%.4f e7b_f1=%.4f output=%s",
        len(per_image),
        variants["E6"]["f1"],
        variants["E7b"]["f1"],
        output_path,
    )
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Final test-set evaluation for PitchVision E6 vs E7b (no AP for postfilter)."
    )
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--labels-dir", type=Path, default=None)
    parser.add_argument("--e6-weights", type=Path, default=DEFAULT_E6_WEIGHTS)
    parser.add_argument("--filter-weights", type=Path, default=e7_filter.DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.6)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--expected-images", type=int, default=50)
    parser.add_argument("--expected-players", type=int, default=1019)
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = _build_parser().parse_args(argv)
    report = run_eval(
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        e6_weights=args.e6_weights,
        filter_weights=args.filter_weights,
        output_path=args.output,
        conf=args.conf,
        nms_iou=args.nms_iou,
        match_iou=args.match_iou,
        imgsz=args.imgsz,
        expected_images=args.expected_images,
        expected_players=args.expected_players,
    )
    gt = report["gt"]
    print(
        f"GT: images={gt['images']} players={gt['players']} "
        f"referees={gt['referees']} ignored_class0={gt['ignored_class0']}"
    )
    for name in ("E6", "E7b"):
        m = report["totals"][name]
        print(
            f"{name:3s} | TP={m['tp']:4d} FP={m['fp']:3d} FN={m['fn']:3d} "
            f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
            f"refs_hit={m['refs_hit']:2d} removed={m['removed']:2d}"
        )
    print(f"E6 weights sha256:  {report['weights']['e6']['sha256']}")
    print(f"E7b filter sha256:  {report['weights']['e7b_filter']['sha256']}")
    print(f"Saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
