from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
from pathlib import Path

os.environ.update(
    {
        "YOLO_AUTOINSTALL": "false",
        "ULTRALYTICS_OFFLINE": "true",
        "YOLO_OFFLINE": "true",
        "MPLBACKEND": "Agg",
    }
)

import torch
import yaml
from PIL import Image
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import checks, plotting

import zoom

checks.check_font = plotting.check_font = lambda *a, **k: None

SEED = 42
OUT_W, OUT_H = 604, 576
CROP_W_MIN, CROP_W_MAX = 720, 880
CROP_JITTER = 0.25
MAX_CROP_TRIES = 20
REF_BIAS_OFFSET = 2.0

CLASS_MAP = {1: 0, 2: 0, 3: 1}  # 1/2 (goalkeeper/player) -> 0 player, 3 -> 1 referee; 0 ball ignored
CLASS_NAMES = ["player", "referee"]
SPLITS = ("train", "valid")
IMG_EXTS = {".jpg", ".jpeg", ".png"}
RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "grouped"
CLOSE_TRAIN_IMG = ROOT / "data" / "close" / "train" / "images"
E7_DIR = ROOT / "data" / "e7"
ZOOM_DIR = E7_DIR / "zoom"
DATA_YAML = E7_DIR / "data.yaml"
STATS_JSON = E7_DIR / "stats.json"
WEIGHTS = ROOT / "weights" / "e6.pt"
RUN_DIR = ROOT / "runs" / "e7"


def parse_grouped_labels(
    lbl_path: Path,
) -> tuple[list[tuple[int, float, float, float, float]], int]:
    if not lbl_path.is_file():
        return [], 0
    kept: list[tuple[int, float, float, float, float]] = []
    ignored = 0
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            ignored += 1
            continue
        try:
            raw_cls = int(float(parts[0]))
            xc, yc, bw, bh = (float(v) for v in parts[1:5])
        except ValueError:
            ignored += 1
            continue
        valid = (
            all(math.isfinite(v) for v in (xc, yc, bw, bh))
            and 0.0 <= xc <= 1.0
            and 0.0 <= yc <= 1.0
            and 0.0 < bw <= 1.0
            and 0.0 < bh <= 1.0
        )
        if not valid:
            ignored += 1
            continue
        mapped = CLASS_MAP.get(raw_cls)
        if mapped is None:
            ignored += 1
            continue
        kept.append((mapped, xc, yc, bw, bh))
    return kept, ignored


def format_yolo_lines(boxes: list[tuple[int, float, float, float, float]]) -> list[str]:
    return [f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for cls_id, xc, yc, bw, bh in boxes]


def split_pixel_boxes(
    boxes: list[tuple[int, float, float, float, float]], w: int, h: int
) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
    player_boxes: list[tuple[float, float, float, float]] = []
    ref_boxes: list[tuple[float, float, float, float]] = []
    for cls_id, xc, yc, bw, bh in boxes:
        xyxy = (
            (xc - bw / 2.0) * w,
            (yc - bh / 2.0) * h,
            (xc + bw / 2.0) * w,
            (yc + bh / 2.0) * h,
        )
        if cls_id == 0:
            player_boxes.append(xyxy)
        elif cls_id == 1:
            ref_boxes.append(xyxy)
    return player_boxes, ref_boxes


def clip_class_labels(
    boxes: list[tuple[float, float, float, float]],
    cls_id: int,
    x1: int,
    y1: int,
    cw: int,
    ch: int,
) -> list[str]:
    lines = zoom.clip_labels(boxes, x1, y1, cw, ch)
    if cls_id == 0:
        return lines
    return [f"{cls_id} {line.split(maxsplit=1)[1]}" for line in lines]


def make_zoom_crop(
    img: Image.Image,
    player_boxes: list[tuple[float, float, float, float]],
    ref_boxes: list[tuple[float, float, float, float]],
    rng: random.Random,
) -> tuple[Image.Image, list[str], int, int] | None:
    w, h = img.size
    anchors = ref_boxes if ref_boxes else player_boxes
    if not anchors:
        return None

    bx1, by1, bx2, by2 = rng.choice(anchors)
    acx, acy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0

    cw = min(rng.randint(CROP_W_MIN, CROP_W_MAX), w)
    ch = round(cw * OUT_H / OUT_W)
    if ch > h:
        ch = h
        cw = min(w, round(ch * OUT_W / OUT_H))
    cw = max(1, min(cw, w))
    ch = max(1, min(ch, h))

    best: tuple[int, int, list[str], int, int] | None = None
    for attempt in range(MAX_CROP_TRIES):
        if attempt < MAX_CROP_TRIES - 1:
            px = acx + rng.uniform(-CROP_JITTER, CROP_JITTER) * cw
            py = acy + rng.uniform(-CROP_JITTER, CROP_JITTER) * ch
        else:
            px, py = acx, acy
        x1 = max(0, min(w - cw, round(px - cw / 2.0)))
        y1 = max(0, min(h - ch, round(py - ch / 2.0)))
        p_labels = clip_class_labels(player_boxes, 0, x1, y1, cw, ch)
        r_labels = clip_class_labels(ref_boxes, 1, x1, y1, cw, ch)
        labels = p_labels + r_labels
        candidate = (x1, y1, labels, len(p_labels), len(r_labels))
        if labels and (not ref_boxes or r_labels):
            best = candidate
            break
        if best is None or (labels and not best[2]):
            best = candidate

    assert best is not None
    x1, y1, labels, n_players, n_refs = best
    crop = img.crop((x1, y1, x1 + cw, y1 + ch)).resize((OUT_W, OUT_H), RESAMPLE)
    return crop, labels, n_players, n_refs


def write_lines(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def prepare() -> None:
    split_images: dict[str, list[Path]] = {}
    for split in SPLITS:
        in_img = RAW_DIR / split / "images"
        in_lbl = RAW_DIR / split / "labels"
        if not in_img.is_dir():
            raise FileNotFoundError(f"Missing grouped images directory: {in_img}")
        if not in_lbl.is_dir():
            raise FileNotFoundError(f"Missing grouped labels directory: {in_lbl}")
        imgs = sorted(p for p in in_img.glob("*.jpg") if p.is_file())
        if not imgs:
            raise FileNotFoundError(f"No .jpg images found in {in_img}")
        split_images[split] = imgs

    if not CLOSE_TRAIN_IMG.is_dir() or not any(
        p.is_file() and p.suffix.lower() in IMG_EXTS for p in CLOSE_TRAIN_IMG.iterdir()
    ):
        raise FileNotFoundError(f"Missing close-up training images in {CLOSE_TRAIN_IMG}")

    if E7_DIR.exists():
        raise FileExistsError(f"Dataset directory already exists: {E7_DIR}")

    rng = random.Random(SEED)
    stats: dict[str, dict[str, int]] = {}

    for split in SPLITS:
        in_lbl = RAW_DIR / split / "labels"
        full_img_dir = E7_DIR / split / "images"
        full_lbl_dir = E7_DIR / split / "labels"
        zoom_img_dir = ZOOM_DIR / split / "images"
        zoom_lbl_dir = ZOOM_DIR / split / "labels"
        for d in (full_img_dir, full_lbl_dir, zoom_img_dir, zoom_lbl_dir):
            d.mkdir(parents=True, exist_ok=True)

        st = {
            "full_images": 0,
            "full_player_boxes": 0,
            "full_referee_boxes": 0,
            "ignored_boxes": 0,
            "zoom_images": 0,
            "zoom_ref_anchored": 0,
            "zoom_player_boxes": 0,
            "zoom_referee_boxes": 0,
        }

        for img_path in split_images[split]:
            lbl_path = in_lbl / f"{img_path.stem}.txt"
            boxes, ignored = parse_grouped_labels(lbl_path)

            shutil.copy2(img_path, full_img_dir / img_path.name)
            write_lines(full_lbl_dir / f"{img_path.stem}.txt", format_yolo_lines(boxes))

            st["full_images"] += 1
            st["full_player_boxes"] += sum(1 for c, *_ in boxes if c == 0)
            st["full_referee_boxes"] += sum(1 for c, *_ in boxes if c == 1)
            st["ignored_boxes"] += ignored

            with Image.open(img_path) as raw_im:
                rgb = raw_im.convert("RGB")
                player_boxes, ref_boxes = split_pixel_boxes(boxes, *rgb.size)
                res = make_zoom_crop(rgb, player_boxes, ref_boxes, rng)

            if res is not None:
                crop, zoom_lines, n_p, n_r = res
                crop.save(zoom_img_dir / f"{img_path.stem}.jpg", format="JPEG", quality=95)
                write_lines(zoom_lbl_dir / f"{img_path.stem}.txt", zoom_lines)
                st["zoom_images"] += 1
                st["zoom_ref_anchored"] += int(bool(ref_boxes))
                st["zoom_player_boxes"] += n_p
                st["zoom_referee_boxes"] += n_r

        stats[split] = st

    cfg = {
        "train": [
            (E7_DIR / "train" / "images").resolve().as_posix(),
            (ZOOM_DIR / "train" / "images").resolve().as_posix(),
            CLOSE_TRAIN_IMG.resolve().as_posix(),
        ],
        "val": (E7_DIR / "valid" / "images").resolve().as_posix(),
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    DATA_YAML.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    STATS_JSON.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared E7 dataset -> {DATA_YAML}")
    print(json.dumps(stats, indent=2))


class E7DetectionTrainer(DetectionTrainer):
    """DetectionTrainer subclass transferring E6 1-class head into E7 2-class head."""

    def get_model(
        self,
        cfg: str | dict | None = None,
        weights: torch.nn.Module | dict | None = None,
        verbose: bool = True,
    ):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        if weights is None:
            return model

        src_model = (weights.get("ema") or weights["model"]) if isinstance(weights, dict) else weights
        src_head = getattr(src_model, "model", [None])[-1]
        dst_head = getattr(model, "model", [None])[-1]
        if not (hasattr(src_head, "cv3") and hasattr(dst_head, "cv3")):
            raise RuntimeError("Expected YOLOv8 Detect heads with cv3 branches for class-head transfer")
        if len(src_head.cv3) != len(dst_head.cv3):
            raise RuntimeError(
                f"Detect head branch count mismatch: source={len(src_head.cv3)} vs target={len(dst_head.cv3)}"
            )

        with torch.no_grad():
            for i in range(len(dst_head.cv3)):
                src_conv = src_head.cv3[i][-1]
                dst_conv = dst_head.cv3[i][-1]
                if src_conv.weight.shape[0] != 1 or dst_conv.weight.shape[0] != 2:
                    raise RuntimeError(
                        f"Expected 1->2 channel class head at cv3[{i}][-1], "
                        f"got {src_conv.weight.shape[0]}->{dst_conv.weight.shape[0]}"
                    )
                if src_conv.weight.shape[1:] != dst_conv.weight.shape[1:]:
                    raise RuntimeError(
                        f"Class head shape mismatch at cv3[{i}][-1]: "
                        f"{tuple(src_conv.weight.shape)} vs {tuple(dst_conv.weight.shape)}"
                    )
                if src_conv.bias is None or dst_conv.bias is None:
                    raise RuntimeError(f"Expected Conv2d bias at cv3[{i}][-1]")

                src_w = src_conv.weight[0].to(device=dst_conv.weight.device, dtype=dst_conv.weight.dtype)
                dst_conv.weight[0].copy_(src_w)
                dst_conv.weight[1].copy_(src_w)

                src_b = src_conv.bias[0].to(device=dst_conv.bias.device, dtype=dst_conv.bias.dtype)
                dst_conv.bias[0].copy_(src_b)
                dst_conv.bias[1].copy_(src_b)
                dst_conv.bias[1].sub_(REF_BIAS_OFFSET)

        return model


def train() -> None:
    if RUN_DIR.exists():
        raise FileExistsError(f"Run directory already exists: {RUN_DIR}")
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Missing E6 base weights: {WEIGHTS}")
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Missing dataset YAML: {DATA_YAML}; run --prepare first")

    for req_dir in (
        E7_DIR / "train" / "images",
        ZOOM_DIR / "train" / "images",
        CLOSE_TRAIN_IMG,
        E7_DIR / "valid" / "images",
    ):
        if not req_dir.is_dir():
            raise FileNotFoundError(f"Missing required dataset directory: {req_dir}; run --prepare first")

    YOLO(str(WEIGHTS)).train(
        trainer=E7DetectionTrainer,
        data=str(DATA_YAML),
        epochs=4,
        imgsz=512,
        batch=8,
        freeze=10,
        optimizer="AdamW",
        lr0=0.0005,
        warmup_epochs=0.5,
        mosaic=0.0,
        close_mosaic=0,
        seed=SEED,
        workers=0,
        device="cpu",
        amp=False,
        plots=False,
        project=str(ROOT / "runs"),
        name="e7",
        exist_ok=False,
    )

    best_pt = RUN_DIR / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Checkpoint not found after training: {best_pt}")
    print(f"Best weights: {best_pt}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="E7 two-class (player + referee) YOLOv8n data preparation and training"
    )
    parser.add_argument("--prepare", action="store_true", help="Build fresh data/e7 dataset and YAML")
    parser.add_argument("--train", action="store_true", help="Train E7 from weights/e6.pt into runs/e7")
    args = parser.parse_args(argv)
    if not args.prepare and not args.train:
        parser.error("Specify --prepare and/or --train")
    if args.prepare:
        prepare()
    if args.train:
        train()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
