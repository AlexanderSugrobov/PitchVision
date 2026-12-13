import argparse
import json
import os
from pathlib import Path

os.environ.update(
    {
        "YOLO_AUTOINSTALL": "false",
        "ULTRALYTICS_OFFLINE": "true",
        "YOLO_OFFLINE": "true",
        "MPLBACKEND": "Agg",
    }
)

import yaml
from PIL import Image, ImageEnhance, ImageOps
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
WEIGHTS, PHOTOS_DIR = ROOT / "weights/yolov8n.pt", ROOT / "data/e3raw/photos"
CLOSE_DIR = ROOT / "data/close"
IMG_DIR, LBL_DIR = CLOSE_DIR / "train/images", CLOSE_DIR / "train/labels"
DATA_YAML, MANIFEST, RUN_DIR = (
    CLOSE_DIR / "data.yaml",
    ROOT / "reports/close_manifest.json",
    ROOT / "runs/close12",
)
CANVAS_W, CANVAS_H, DARKEN = 576, 1024, 0.85
RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS


def to_yolo(box, w, h):
    x1, y1, x2, y2 = box
    vals = (((x1 + x2) / 2.0) / w, ((y1 + y2) / 2.0) / h, (x2 - x1) / w, (y2 - y1) / h)
    return [max(0.0, min(1.0, v)) for v in vals]


def expected_names(stems):
    return (
        {f"{s}_{t}.jpg" for s in stems for t in ("orig", "social")},
        {f"{s}_{t}.txt" for s in stems for t in ("orig", "social")},
    )


def write_labels(path, yolo_boxes):
    path.write_text(
        "\n".join(f"0 {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}" for b in yolo_boxes)
        + "\n",
        encoding="utf-8",
    )


def make_social(img, boxes):
    w, h = img.size
    scale = min(CANVAS_W / w, CANVAS_H / h)
    nw, nh = (
        max(1, min(CANVAS_W, round(w * scale))),
        max(1, min(CANVAS_H, round(h * scale))),
    )
    ox, oy = (CANVAS_W - nw) // 2, (CANVAS_H - nh) // 2
    dark = ImageEnhance.Brightness(img.resize((nw, nh), RESAMPLE)).enhance(DARKEN)
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), (0, 0, 0))
    canvas.paste(dark, (ox, oy))
    sx, sy = nw / w, nh / h
    soc_yolo = [
        to_yolo(
            (ox + x1 * sx, oy + y1 * sy, ox + x2 * sx, oy + y2 * sy), CANVAS_W, CANVAS_H
        )
        for x1, y1, x2, y2 in boxes
    ]
    return canvas, soc_yolo


def prepare():
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Missing weights: {WEIGHTS}")
    photos = sorted(p for p in PHOTOS_DIR.glob("*.jpg") if p.is_file())
    if not photos:
        raise FileNotFoundError(f"No .jpg photos in {PHOTOS_DIR}")
    model = YOLO(str(WEIGHTS))
    accepted = []
    for src in photos:
        with Image.open(src) as raw:
            img = ImageOps.exif_transpose(raw).convert("RGB")
        w, h = img.size
        res = model.predict(
            img, classes=[0], imgsz=640, iou=0.6, conf=0.30, device="cpu", verbose=False
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            continue
        boxes, confs = [], []
        for (x1, y1, x2, y2), c in zip(
            res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist()
        ):
            x1, y1 = max(0.0, min(float(w), x1)), max(0.0, min(float(h), y1))
            x2, y2 = max(0.0, min(float(w), x2)), max(0.0, min(float(h), y2))
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2))
                confs.append(float(c))
        if any(c >= 0.75 and (b[3] - b[1]) / h >= 0.45 for b, c in zip(boxes, confs)):
            accepted.append((src, w, h, boxes, confs))
    if not accepted:
        raise RuntimeError("No frames met conf>=0.75 and height>=45% criteria")
    exp_imgs, exp_lbls = expected_names([src.stem for src, *_ in accepted])
    stale = [
        p.name
        for d, exp in ((IMG_DIR, exp_imgs), (LBL_DIR, exp_lbls))
        if d.exists()
        for p in d.iterdir()
        if p.name not in exp
    ]
    if stale:
        raise RuntimeError(
            f"Stale files detected (refusing to delete): {sorted(stale)[:10]}"
        )
    for d in (IMG_DIR, LBL_DIR, MANIFEST.parent):
        d.mkdir(parents=True, exist_ok=True)
    entries = []
    for src, w, h, boxes, confs in accepted:
        with Image.open(src) as raw:
            img = ImageOps.exif_transpose(raw).convert("RGB")
        orig_yolo = [to_yolo(b, w, h) for b in boxes]
        soc_img, soc_yolo = make_social(img, boxes)
        img.save(IMG_DIR / f"{src.stem}_orig.jpg", quality=95)
        soc_img.save(IMG_DIR / f"{src.stem}_social.jpg", quality=95)
        write_labels(LBL_DIR / f"{src.stem}_orig.txt", orig_yolo)
        write_labels(LBL_DIR / f"{src.stem}_social.txt", soc_yolo)
        entries.append(
            {
                "source": src.relative_to(ROOT).as_posix(),
                "size": [w, h],
                "boxes": [
                    {
                        "conf": round(c, 4),
                        "xyxy": [round(v, 2) for v in b],
                        "yolo": [round(v, 6) for v in oy],
                        "social_yolo": [round(v, 6) for v in sy],
                    }
                    for b, c, oy, sy in zip(boxes, confs, orig_yolo, soc_yolo)
                ],
            }
        )
    MANIFEST.write_text(
        json.dumps(
            {
                "weights": WEIGHTS.relative_to(ROOT).as_posix(),
                "scanned": len(photos),
                "accepted": len(entries),
                "entries": entries,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = {
        "train": [
            (ROOT / p).resolve().as_posix()
            for p in (
                "data/player/train/images",
                "data/zoom/train/images",
                "data/close/train/images",
            )
        ],
        "val": [
            (ROOT / p).resolve().as_posix()
            for p in ("data/player/valid/images", "data/zoom/valid/images")
        ],
        "names": ["player"],
    }
    DATA_YAML.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(
        f"Prepared {len(entries)}/{len(photos)} sources ({len(entries) * 2} samples) -> {DATA_YAML}"
    )


def train(device):
    if RUN_DIR.exists():
        raise FileExistsError(f"Run directory already exists: {RUN_DIR}")
    if not (WEIGHTS.is_file() and DATA_YAML.is_file() and MANIFEST.is_file()):
        raise FileNotFoundError(
            "Missing weights, data.yaml, or manifest; run --prepare first"
        )
    entries = json.loads(MANIFEST.read_text(encoding="utf-8")).get("entries", [])
    exp_imgs, exp_lbls = expected_names([Path(e["source"]).stem for e in entries])
    if (
        not entries
        or ({p.name for p in IMG_DIR.iterdir()} if IMG_DIR.exists() else set())
        != exp_imgs
        or ({p.name for p in LBL_DIR.iterdir()} if LBL_DIR.exists() else set())
        != exp_lbls
    ):
        raise RuntimeError(
            "Dataset mismatch or stale files detected against close_manifest.json"
        )
    YOLO(str(WEIGHTS)).train(
        data=str(DATA_YAML),
        epochs=12,
        batch=8,
        imgsz=512,
        freeze=10,
        mosaic=0.2,
        close_mosaic=3,
        workers=0,
        seed=42,
        optimizer="AdamW",
        lr0=0.001,
        device=device,
        project=str(ROOT / "runs"),
        name="close12",
        exist_ok=False,
        plots=False,
    )
    best_pt = RUN_DIR / "weights/best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {best_pt}")
    print(f"Best weights: {best_pt}")


def main():
    p = argparse.ArgumentParser(
        description="E3 close-up YOLOv8n pseudo-labeling and fine-tuning"
    )
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if not args.prepare and not args.train:
        p.error("Specify --prepare and/or --train")
    if args.prepare:
        prepare()
    if args.train:
        train(args.device)


if __name__ == "__main__":
    main()
