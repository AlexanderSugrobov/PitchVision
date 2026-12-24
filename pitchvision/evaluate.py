import argparse
import json
import logging
import os
from pathlib import Path

from pitchvision.adaptive import Adaptive
from pitchvision.log_config import configure_logging

logger = logging.getLogger("pitchvision.evaluate")

os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils import checks, plotting

checks.check_font = plotting.check_font = lambda *a, **k: None
IOU_THRS = np.linspace(0.5, 0.95, 10)
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0.0, None), axis=2)
    aa = np.prod(np.clip(a[:, 2:] - a[:, :2], 0.0, None), axis=1)
    ab = np.prod(np.clip(b[:, 2:] - b[:, :2], 0.0, None), axis=1)
    return inter / np.clip(aa[:, None] + ab[None, :] - inter, 1e-16, None)


def load_gt(path: Path, h: int, w: int) -> np.ndarray:
    if not path.is_file():
        return np.zeros((0, 4), dtype=np.float32)
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 5 and int(parts[0]) == 0:
            xc, yc, bw, bh = map(float, parts[1:])
            rows.append([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
    return np.array(rows, dtype=np.float32) if rows else np.zeros((0, 4), dtype=np.float32)


def compute_metrics(scores: np.ndarray, tp_mat: np.ndarray, total_gt: int):
    aps = np.zeros(len(IOU_THRS), dtype=np.float64)
    best = {"f1": 0.0, "conf": 0.0, "precision": 0.0, "recall": 0.0}
    if not len(scores) or total_gt == 0:
        return aps, best
    order = np.argsort(-scores)
    scores, tp_mat = scores[order], tp_mat[order]
    r_grid = np.linspace(0.0, 1.0, 101)
    for ti in range(len(IOU_THRS)):
        tpc = np.cumsum(tp_mat[:, ti])
        fpc = np.cumsum(1 - tp_mat[:, ti])
        rec = tpc / total_gt
        prec = tpc / np.maximum(tpc + fpc, 1e-16)
        p_env = np.concatenate((np.flip(np.maximum.accumulate(np.flip(prec))), [0.0]))
        aps[ti] = float(np.mean(p_env[np.searchsorted(rec, r_grid, side="left")]))
        if ti == 0:
            f1s = 2 * prec * rec / np.maximum(prec + rec, 1e-16)
            bi = int(np.argmax(f1s))
            best = {"f1": float(f1s[bi]), "conf": float(scores[bi]), "precision": float(prec[bi]), "recall": float(rec[bi])}
    return aps, best


def main():
    configure_logging()
    p = argparse.ArgumentParser(description="Unified class-0 evaluator for E0 person and E1 player")
    p.add_argument("--weights", required=True)
    p.add_argument("--split", default="valid")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--output", default="")
    p.add_argument("--data", default="data/player")
    p.add_argument("--device", default="")
    p.add_argument("--conf", type=float, default=0.25)
    args = p.parse_args()
    data_root = Path(args.data)
    data_root = data_root.parent if data_root.is_file() else data_root
    split = "valid" if args.split == "val" and not (data_root / "val").exists() else args.split
    img_dir, lbl_dir = data_root / split / "images", data_root / split / "labels"
    imgs = sorted(f for f in img_dir.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTS)
    if not imgs:
        raise FileNotFoundError(f"No images found in {img_dir}")
    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    model = Adaptive(lambda p: YOLO(str(p))) if str(args.weights) == "E4" else YOLO(str(Path(args.weights).resolve()))
    cls0_name = model.names[0] if isinstance(model.names, (list, tuple)) else model.names.get(0, "0")
    all_scores, all_tp, total_gt = [], [], 0
    tot = {"tp": 0, "fp": 0, "fn": 0, "fp_background": 0, "fp_localization": 0, "fp_duplicate": 0}
    by_size = {k: {"gt": 0, "tp": 0, "fn": 0} for k in ("small", "medium", "large")}
    err_imgs = []
    stream = (model.predict_stills(imgs, conf=0.001, iou=0.6, imgsz=args.imgsz, classes=[0],
                                   device=device, verbose=False, max_det=300)
              if str(args.weights) == "E4" else
              model.predict(source=[str(f) for f in imgs], imgsz=args.imgsz, conf=0.001, iou=0.6,
                            max_det=300, classes=[0], device=device, verbose=False, stream=True))
    for img_path, res in zip(imgs, stream):
        h, w = res.orig_shape
        gt = load_gt(lbl_dir / f"{img_path.stem}.txt", h, w)
        total_gt += len(gt)
        b = res.boxes
        if b is not None and len(b):
            m = b.cls.cpu().numpy().astype(int) == 0
            px, pc = b.xyxy.cpu().numpy()[m].astype(np.float32), b.conf.cpu().numpy()[m].astype(np.float32)
            idx = np.argsort(-pc)
            px, pc = px[idx], pc[idx]
        else:
            px, pc = np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        iou_mat = box_iou(px, gt)
        tp_img = np.zeros((len(pc), len(IOU_THRS)), dtype=np.uint8)
        for ti, thr in enumerate(IOU_THRS):
            matched = np.zeros(len(gt), dtype=bool)
            for pi in range(len(pc)):
                if not len(gt):
                    break
                ious = np.where(matched, -1.0, iou_mat[pi])
                gi = int(np.argmax(ious))
                if ious[gi] >= thr:
                    matched[gi] = True
                    tp_img[pi, ti] = 1
        all_scores.append(pc)
        all_tp.append(tp_img)
        op_n = int(np.sum(pc >= args.conf))
        m_op = np.zeros(len(gt), dtype=bool)
        tp_i = fp_i = fp_bg = fp_loc = fp_dup = 0
        for pi in range(op_n):
            if not len(gt):
                fp_i += 1
                fp_bg += 1
                continue
            u = np.where(m_op, -1.0, iou_mat[pi])
            gi = int(np.argmax(u))
            if u[gi] >= 0.5:
                m_op[gi] = True
                tp_i += 1
            else:
                fp_i += 1
                mx = float(np.max(iou_mat[pi]))
                if mx >= 0.5:
                    fp_dup += 1
                elif mx >= 0.1:
                    fp_loc += 1
                else:
                    fp_bg += 1
        fn_i = len(gt) - tp_i
        for gi, box in enumerate(gt):
            area = float((box[2] - box[0]) * (box[3] - box[1]))
            bk = "small" if area < 1024 else ("medium" if area < 9216 else "large")
            by_size[bk]["gt"] += 1
            by_size[bk]["tp" if m_op[gi] else "fn"] += 1
        for k, v in (("tp", tp_i), ("fp", fp_i), ("fn", fn_i), ("fp_background", fp_bg), ("fp_localization", fp_loc), ("fp_duplicate", fp_dup)):
            tot[k] += v
        if fp_i + fn_i:
            err_imgs.append({"image": img_path.name, "gt": len(gt), "tp": tp_i, "fp": fp_i, "fn": fn_i,
                             "fp_bg": fp_bg, "fp_loc": fp_loc, "fp_dup": fp_dup})
    scores = np.concatenate(all_scores) if all_scores else np.zeros((0,), dtype=np.float32)
    tp_mat = np.concatenate(all_tp) if all_tp else np.zeros((0, len(IOU_THRS)), dtype=np.uint8)
    aps, best = compute_metrics(scores, tp_mat, total_gt)
    prec = tot["tp"] / (tot["tp"] + tot["fp"]) if (tot["tp"] + tot["fp"]) else 0.0
    rec = tot["tp"] / total_gt if total_gt else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    for d in by_size.values():
        d["recall"] = round(d["tp"] / d["gt"], 4) if d["gt"] else 0.0
    err_imgs.sort(key=lambda x: (x["fp"] + x["fn"], x["fn"]), reverse=True)
    report = {
        "weights": str(args.weights), "split": split, "imgsz": args.imgsz, "device": device,
        "eval_class": 0, "model_class0_name": str(cls0_name), "conf_ap": 0.001, "conf_op": args.conf, "nms_iou": 0.6,
        "images": len(imgs), "gt_total": total_gt,
        "metrics": {
            "ap50": round(float(aps[0]), 4), "ap75": round(float(aps[5]), 4), "ap50_95": round(float(np.mean(aps)), 4),
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "best_f1": {k: round(v, 4) for k, v in best.items()},
        },
        "errors": {**tot, "images_with_errors": len(err_imgs), "by_gt_size": by_size, "worst_images": err_imgs[:10]},
    }
    logger.info("Evaluated weights=%s split=%s images=%d f1=%.4f", args.weights, split, len(imgs), f1)
    text = json.dumps(report, indent=2)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
