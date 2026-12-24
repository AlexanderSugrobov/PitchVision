from __future__ import annotations

import argparse
import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn

from pitchvision.log_config import configure_logging

logger = logging.getLogger("pitchvision.e7_filter")

DEFAULT_WEIGHTS = Path("weights/e7b_filter.pt")
DEFAULT_DATA_DIR = Path("data/e7")
MIN_DETECTIONS = 6
SCORE_THRESHOLD = 0.75
FEATURE_DIM = 24


def _build_model() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(24, 48),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(48, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
    )


def _crop_bounds(box: Any, width: int, height: int) -> tuple[int, int, int, int] | None:
    if box is None:
        return None
    try:
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    except (TypeError, ValueError, IndexError):
        return None
    if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    ix1 = max(0, min(width, int(x1)))
    iy1 = max(0, min(height, int(y1)))
    ix2 = max(0, min(width, int(x2) + 1))
    iy2 = max(0, min(height, int(y2) + 1))
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    return ix1, iy1, ix2, iy2


def _box_lab_medians(frame: np.ndarray, bounds: tuple[int, int, int, int]) -> np.ndarray:
    ix1, iy1, ix2, iy2 = bounds
    crop = frame[iy1:iy2, ix1:ix2]
    lab = cv2.cvtColor(cv2.resize(crop, (12, 24)), cv2.COLOR_BGR2LAB).astype(float)
    return np.r_[
        np.median(lab[5:11, 3:9], axis=(0, 1)),
        np.median(lab[11:15, 3:9], axis=(0, 1)),
        np.median(lab[16:22, 2:10], axis=(0, 1)),
    ]


def extract_features(frame: np.ndarray, boxes: Sequence[Sequence[float]]) -> np.ndarray:
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Кадр должен быть BGR-изображением формы (H, W, 3)")
    h, w = frame.shape[:2]
    if h <= 0 or w <= 0 or len(boxes) == 0:
        return np.empty((0, FEATURE_DIM), dtype=np.float32)

    arr: list[np.ndarray] = []
    fallback = np.array([0.0, 128.0, 128.0] * 3, dtype=float)
    for box in boxes:
        bounds = _crop_bounds(box, w, h)
        arr.append(_box_lab_medians(frame, bounds) if bounds is not None else fallback)

    a = np.asarray(arr, dtype=float)
    parts = [
        np.c_[
            a[:, 0] - a[:, 3],
            a[:, 0] - a[:, 6],
            a[:, 3] - a[:, 6],
            np.linalg.norm(a[:, :3] - a[:, 3:6], axis=1),
            np.linalg.norm(a[:, :3] - a[:, 6:9], axis=1),
            np.linalg.norm(a[:, 3:6] - a[:, 6:9], axis=1),
            a[:, 3],
            a[:, 6],
            np.linalg.norm(a[:, 4:6] - 128, axis=1),
        ]
    ]
    n = len(a)
    for k in (a[:, :3], a[:, 3:6], a[:, 6:], a[:, :6], a[:, 1:3]):
        dist = np.linalg.norm(k[:, None] - k[None, :], axis=2)
        sorted_dist = np.sort(dist, axis=1)[:, 1:4] / (dist.mean() + 1)
        if sorted_dist.shape[1] < 3:
            pad = np.zeros((n, 3 - sorted_dist.shape[1]), dtype=float)
            sorted_dist = np.hstack([sorted_dist, pad])
        parts.append(sorted_dist)
    return np.hstack(parts).astype(np.float32)


class RefereeFilter:
    def __init__(
        self,
        weights_path: str | Path = DEFAULT_WEIGHTS,
        threshold: float = SCORE_THRESHOLD,
        min_detections: int = MIN_DETECTIONS,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.threshold = float(threshold)
        self.min_detections = int(min_detections)
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"Файл весов фильтра арбитра не найден: {self.weights_path}")
        ckpt = torch.load(str(self.weights_path), map_location="cpu", weights_only=True)
        self.model = _build_model()
        self.model.load_state_dict(ckpt["state"])
        self.model.eval()
        self.mu = ckpt["mu"].to(device="cpu", dtype=torch.float32)
        self.sd = ckpt["sd"].to(device="cpu", dtype=torch.float32)

    def score_features(self, feats: np.ndarray) -> np.ndarray:
        if len(feats) == 0:
            return np.empty(0, dtype=np.float32)
        x = (torch.as_tensor(feats, dtype=torch.float32) - self.mu) / self.sd
        with torch.no_grad():
            return torch.sigmoid(self.model(x)).cpu().numpy().ravel()

    def filter(self, frame: np.ndarray, dets: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(dets) < self.min_detections:
            return dets
        if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
            return dets
        h, w = frame.shape[:2]
        if h <= 0 or w <= 0:
            return dets

        valid_indices: list[int] = []
        valid_boxes: list[Sequence[Any]] = []
        for idx, det in enumerate(dets):
            raw_box = det.get("xyxy") if isinstance(det, dict) else det
            if _crop_bounds(raw_box, w, h) is not None:
                valid_indices.append(idx)
                valid_boxes.append(raw_box)

        if len(valid_boxes) < self.min_detections:
            return dets

        feats = extract_features(frame, valid_boxes)
        scores = self.score_features(feats)
        finite_mask = np.isfinite(scores)
        if not np.any(finite_mask):
            return dets

        safe_scores = np.where(finite_mask, scores, -np.inf)
        best_pos = int(np.argmax(safe_scores))
        if float(safe_scores[best_pos]) < self.threshold:
            return dets

        drop_idx = valid_indices[best_pos]
        return [det for idx, det in enumerate(dets) if idx != drop_idx]


def load_dataset(split: str, data_dir: str | Path = DEFAULT_DATA_DIR) -> tuple[np.ndarray, np.ndarray]:
    images_dir = Path(data_dir) / split / "images"
    labels_dir = Path(data_dir) / split / "labels"
    xs: list[np.ndarray] = []
    ys: list[float] = []
    for img_path in sorted(images_dir.glob("*.jpg")):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.is_file() or label_path.stat().st_size == 0:
            continue
        labels = np.loadtxt(label_path, ndmin=2)
        if labels.size == 0 or len(labels) < 4:
            continue
        h, w = frame.shape[:2]
        boxes = [
            [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
            for _, cx, cy, bw, bh in labels
        ]
        xs.extend(extract_features(frame, boxes))
        ys.extend(labels[:, 0])
    if not xs:
        return np.empty((0, FEATURE_DIM), dtype=np.float32), np.empty(0, dtype=np.int32)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int32)


def train(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    output_path: str | Path = DEFAULT_WEIGHTS,
    overwrite: bool = False,
) -> Path:
    out_path = Path(output_path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"Файл весов уже существует: {out_path}. Передайте overwrite=True для перезаписи."
        )
    cv2.setRNGSeed(42)
    torch.manual_seed(42)
    torch.set_num_threads(2)

    x_np, y_np = load_dataset("train", data_dir=data_dir)
    if len(x_np) == 0:
        raise ValueError(f"Обучающая выборка пуста: {Path(data_dir) / 'train'}")

    mu = x_np.mean(0)
    sd = x_np.std(0) + 1e-5
    model = _build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=0.006)
    x = torch.tensor((x_np - mu) / sd)
    y = torch.tensor(y_np, dtype=torch.float32)

    model.train()
    for _ in range(120):
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(model(x).flatten(), y)
        loss.backward()
        opt.step()

    model.eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state": model.state_dict(), "mu": torch.from_numpy(mu), "sd": torch.from_numpy(sd)},
        str(out_path),
    )
    logger.info("Saved referee filter weights path=%s samples=%d", out_path, len(x_np))
    return out_path


def _main(argv: list[str] | None = None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description="Обучение классификатора арбитра E7b")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="Каталог датасета data/e7")
    parser.add_argument("--output", default=str(DEFAULT_WEIGHTS), help="Путь сохранения весов (.pt)")
    parser.add_argument("--overwrite", action="store_true", help="Разрешить перезапись существующего файла весов")
    args = parser.parse_args(argv)
    out = train(data_dir=args.data_dir, output_path=args.output, overwrite=args.overwrite)
    print(f"Сохранено: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
