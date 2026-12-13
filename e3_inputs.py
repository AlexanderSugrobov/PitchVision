import argparse
import hashlib
import io
import json
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
PHOTOS_SHA256 = "28B22257C4EA52CB9172A9BAB81AE8200CDC27391CBA7B78B214A802649F6D66"
SECOND_SHA256 = "A7B5A6382C2D852E8D841C0F224C4F267099FBF6E639F7115FD9097A6451D2B2"
GOLDEN_ROWS = ROOT / "reports/golden_rows.json"
PHOTOS_OUT = ROOT / "data/e3raw/photos"
SECOND_BOXES = ROOT / "reports/second_boxes.json"
SECOND_IMG_DIR = ROOT / "data/second/valid/images"
SECOND_LBL_DIR = ROOT / "data/second/valid/labels"
SECOND_W, SECOND_H = 576, 1024


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    actual = file_sha256(path)
    if actual.lower() != expected.lower():
        raise ValueError(f"{label} SHA256 mismatch: expected {expected}, got {actual}")


def check_no_extra_files(directory: Path, expected: set[str]) -> None:
    if not directory.exists():
        return
    extra = sorted(p.name for p in directory.iterdir() if p.name not in expected)
    if extra:
        raise RuntimeError(
            f"Extra files in {directory} (refusing to delete): {extra[:10]}"
        )


def box_to_yolo(box, w: int, h: int) -> tuple[float, float, float, float]:
    l, t, r, b = (float(v) for v in box)
    l, r = max(0.0, min(float(w), l)), max(0.0, min(float(w), r))
    t, b = max(0.0, min(float(h), t)), max(0.0, min(float(h), b))
    if r <= l or b <= t:
        raise ValueError(f"Invalid box: {box}")
    return (
        ((l + r) / 2.0) / w,
        ((t + b) / 2.0) / h,
        (r - l) / w,
        (b - t) / h,
    )


def _is_num(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _parse_second_boxes(path: Path) -> dict[int, list[list[float]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Invalid boxes mapping in {path}")
    parsed: dict[int, list[list[float]]] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or not key.isdigit():
            raise ValueError(f"Invalid frame index key: {key!r}")
        if not isinstance(val, list):
            raise TypeError(f"Invalid boxes for frame {key}")
        if len(val) == 4 and all(_is_num(x) for x in val):
            boxes = [val]
        elif all(
            isinstance(b, list) and len(b) == 4 and all(_is_num(x) for x in b)
            for b in val
        ):
            boxes = val
        else:
            raise ValueError(f"Invalid box coordinates for frame {key}")
        parsed[int(key)] = boxes
    return parsed


def extract_photos(parquet_path: Path) -> None:
    verify_sha256(parquet_path, PHOTOS_SHA256, "photos parquet")
    rows = json.loads(GOLDEN_ROWS.read_text(encoding="utf-8"))
    if (
        not isinstance(rows, list)
        or not rows
        or not all(
            isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in rows
        )
    ):
        raise ValueError(f"Invalid row indices in {GOLDEN_ROWS}")
    check_no_extra_files(PHOTOS_OUT, {f"gold{i:04d}.jpg" for i in rows})

    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    col = table["image"]
    decoded = []
    for i in rows:
        if i >= table.num_rows:
            raise IndexError(f"Row {i} out of range ({table.num_rows})")
        raw_bytes = col[i].as_py()["bytes"]
        with Image.open(io.BytesIO(raw_bytes)) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        img.thumbnail((1280, 1280))
        decoded.append((i, img))

    PHOTOS_OUT.mkdir(parents=True, exist_ok=True)
    for i, img in decoded:
        img.save(PHOTOS_OUT / f"gold{i:04d}.jpg", format="JPEG", quality=95)


def extract_second(video_path: Path) -> None:
    verify_sha256(video_path, SECOND_SHA256, "second video")
    parsed = _parse_second_boxes(SECOND_BOXES)
    check_no_extra_files(SECOND_IMG_DIR, {f"f{i}.png" for i in parsed})
    check_no_extra_files(SECOND_LBL_DIR, {f"f{i}.txt" for i in parsed})

    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frames = []
    try:
        for idx in sorted(parsed):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"Failed to read frame {idx} from {video_path}")
            h, w = frame.shape[:2]
            if (w, h) != (SECOND_W, SECOND_H):
                raise ValueError(
                    f"Expected {SECOND_W}x{SECOND_H}, got {w}x{h} at frame {idx}"
                )
            yolo_boxes = [box_to_yolo(b, w, h) for b in parsed[idx]]
            frames.append((idx, frame, yolo_boxes))
    finally:
        cap.release()

    SECOND_IMG_DIR.mkdir(parents=True, exist_ok=True)
    SECOND_LBL_DIR.mkdir(parents=True, exist_ok=True)
    for idx, frame, yolo_boxes in frames:
        img_path = SECOND_IMG_DIR / f"f{idx}.png"
        if not cv2.imwrite(str(img_path), frame):
            raise RuntimeError(f"Failed to write image: {img_path}")
        lbl_text = (
            "\n".join(
                f"0 {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}" for x, y, bw, bh in yolo_boxes
            )
            + "\n"
            if yolo_boxes
            else ""
        )
        (SECOND_LBL_DIR / f"f{idx}.txt").write_text(lbl_text, encoding="utf-8")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Prepare reproducible E3 inputs")
    parser.add_argument("--photos", type=Path, help="Local parquet with photos")
    parser.add_argument(
        "--second", type=Path, help="Local MP4 for second validation set"
    )
    args = parser.parse_args(argv)
    if not args.photos and not args.second:
        parser.error("Specify --photos and/or --second")
    if args.photos:
        extract_photos(args.photos)
    if args.second:
        extract_second(args.second)


if __name__ == "__main__":
    main()
