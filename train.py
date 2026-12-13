import argparse
import os
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import torch
from ultralytics import YOLO
from ultralytics.utils import checks, plotting

checks.check_font = plotting.check_font = lambda *a, **k: None


def main():
    p = argparse.ArgumentParser(description="Train YOLOv8n player detector")
    p.add_argument("--data", default="data/player/data.yaml")
    p.add_argument("--weights", default="weights/yolov8n.pt")
    p.add_argument("--project", default="runs")
    p.add_argument("--name", default="e1_player")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--device", default="")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2)
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", nargs="?", const=True, default=False)
    args = p.parse_args()
    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    project = Path(args.project).resolve()
    if args.resume:
        ckpt = (project / args.name / "weights" / "last.pt") if args.resume is True else Path(args.resume).resolve()
        if not ckpt.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {ckpt}")
        kw = {"resume": True}
        if args.device:
            kw["device"] = args.device
        YOLO(str(ckpt)).train(**kw)
        best = ckpt.parent / "best.pt"
    else:
        weights, data = Path(args.weights).resolve(), Path(args.data).resolve()
        if not weights.is_file():
            raise FileNotFoundError(f"Weights not found: {weights}")
        if not data.is_file():
            raise FileNotFoundError(f"Dataset YAML not found: {data}")
        YOLO(str(weights)).train(
            data=str(data), epochs=args.epochs, device=device, batch=args.batch, imgsz=args.imgsz,
            workers=args.workers, fraction=args.fraction, seed=args.seed, project=str(project),
            name=args.name, exist_ok=True, deterministic=True, amp=(device != "cpu"), plots=False,
        )
        best = project / args.name / "weights" / "best.pt"
    print(f"Best weights: {best}")


if __name__ == "__main__":
    main()
