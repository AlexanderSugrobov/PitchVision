import math
import shutil
from pathlib import Path

import yaml
from PIL import Image, ImageOps

SPLITS = ("train", "valid")
REFEREE_ID = 3
PLAYER_IDS = {1, 2}

Box = tuple[float, float, float, float]


def default_root() -> Path:
    cwd = Path.cwd()
    return cwd if (cwd / "data" / "grouped").exists() else Path(__file__).resolve().parent


def parse_labels(path: Path) -> tuple[list[Box], list[Box]]:
    referees: list[Box] = []
    players: list[Box] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cid = int(parts[0])
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
        except ValueError:
            continue
        if not (
            all(math.isfinite(v) for v in (cx, cy, bw, bh))
            and 0.0 <= cx <= 1.0
            and 0.0 <= cy <= 1.0
            and 0.0 < bw <= 1.0
            and 0.0 < bh <= 1.0
        ):
            continue
        if cid == REFEREE_ID:
            referees.append((cx, cy, bw, bh))
        elif cid in PLAYER_IDS:
            players.append((cx, cy, bw, bh))
    return referees, players


def proposed_crop(
    cx: float, cy: float, bh: float, w: int, h: int
) -> tuple[int, int, int, int] | None:
    rcx, rcy = cx * w, cy * h
    half = bh * h  # half of 2x referee height
    x1 = max(0, round(rcx - half))
    y1 = max(0, round(rcy - half))
    x2 = min(w, round(rcx + half))
    y2 = min(h, round(rcy + half))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def boxes_overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def select_referee_crop(
    referees: list[Box], players: list[Box], w: int, h: int
) -> tuple[int, int, int, int] | None:
    player_xyxy = [
        (
            (cx - bw / 2.0) * w,
            (cy - bh / 2.0) * h,
            (cx + bw / 2.0) * w,
            (cy + bh / 2.0) * h,
        )
        for cx, cy, bw, bh in players
    ]
    for cx, cy, _bw, bh in sorted(
        referees, key=lambda b: (b[2] * b[3], b[3]), reverse=True
    ):
        crop = proposed_crop(cx, cy, bh, w, h)
        if crop is not None and not any(boxes_overlap(crop, pb) for pb in player_xyxy):
            return crop
    return None


def prepare_yaml_cfg(close_yaml: Path, dst: Path, root: Path) -> dict:
    cfg = yaml.safe_load(close_yaml.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or "train" not in cfg or "val" not in cfg:
        raise ValueError(f"Invalid data.yaml format: {close_yaml}")
    raw_train = cfg["train"]
    if isinstance(raw_train, str):
        train_entries = [raw_train]
    elif isinstance(raw_train, list):
        train_entries = list(raw_train)
    else:
        raise ValueError(f"Invalid 'train' entry in {close_yaml}")
    train_paths = [
        (Path(p) if Path(p).is_absolute() else root / p).resolve().as_posix()
        for p in train_entries
    ]
    e6_train = (dst / "train" / "images").resolve().as_posix()
    if e6_train not in train_paths:
        train_paths.append(e6_train)
    out_cfg = dict(cfg)
    out_cfg["train"] = train_paths
    return out_cfg


def build(root: Path | None = None) -> dict[str, dict[str, int]]:
    base = (Path(root) if root is not None else default_root()).resolve()
    src = base / "data" / "grouped"
    extra = base / "data" / "e6_extra"
    close_yaml = base / "data" / "close" / "data.yaml"
    dst = base / "data" / "e6"

    if dst.exists():
        raise FileExistsError(f"Output directory already exists: {dst}")
    if not close_yaml.is_file():
        raise FileNotFoundError(f"Missing base data.yaml: {close_yaml}")
    out_cfg = prepare_yaml_cfg(close_yaml, dst, base)
    for split in SPLITS:
        for sub in ("images", "labels"):
            d = src / split / sub
            if not d.is_dir():
                raise FileNotFoundError(f"Missing source directory: {d}")

    counts: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        in_img = src / split / "images"
        in_lbl = src / split / "labels"
        out_img = dst / split / "images"
        out_lbl = dst / split / "labels"
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)

        sources = ref_crops = skipped = extra_copied = 0
        for lbl_path in sorted(p for p in in_lbl.glob("*.txt") if p.is_file()):
            sources += 1
            referees, players = parse_labels(lbl_path)
            if not referees:
                skipped += 1
                continue
            img_path = in_img / f"{lbl_path.stem}.jpg"
            if not img_path.is_file():
                skipped += 1
                continue
            with Image.open(img_path) as raw:
                img = ImageOps.exif_transpose(raw).convert("RGB")
                crop_box = select_referee_crop(referees, players, *img.size)
                if crop_box is None:
                    skipped += 1
                    continue
                crop = img.crop(crop_box)
            crop.save(
                out_img / f"ref_{lbl_path.stem}.jpg", format="JPEG", quality=95
            )
            (out_lbl / f"ref_{lbl_path.stem}.txt").write_text("", encoding="utf-8")
            ref_crops += 1

        extra_img_dir = extra / split / "images"
        if extra_img_dir.is_dir():
            for extra_img in sorted(
                p for p in extra_img_dir.glob("*.jpg") if p.is_file()
            ):
                dst_img = out_img / extra_img.name
                dst_lbl = out_lbl / f"{extra_img.stem}.txt"
                if dst_img.exists() or dst_lbl.exists():
                    raise FileExistsError(
                        f"Duplicate output filename in {split}: {extra_img.name}"
                    )
                shutil.copy2(extra_img, dst_img)
                dst_lbl.write_text("", encoding="utf-8")
                extra_copied += 1

        counts[split] = {
            "sources": sources,
            "ref_crops": ref_crops,
            "skipped": skipped,
            "extra": extra_copied,
            "total": ref_crops + extra_copied,
        }
        print(
            f"{split}: ref_crops={ref_crops}/{sources} (skipped={skipped}), "
            f"extra={extra_copied}, total={ref_crops + extra_copied}"
        )

    out_yaml = dst / "data.yaml"
    out_yaml.write_text(yaml.safe_dump(out_cfg, sort_keys=False), encoding="utf-8")
    tot_ref = sum(c["ref_crops"] for c in counts.values())
    tot_extra = sum(c["extra"] for c in counts.values())
    tot_imgs = sum(c["total"] for c in counts.values())
    print(f"total: ref_crops={tot_ref}, extra={tot_extra}, images={tot_imgs} -> {out_yaml.as_posix()}")
    return counts


def main() -> None:
    build()


if __name__ == "__main__":
    main()
