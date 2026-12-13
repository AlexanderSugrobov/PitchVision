import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFont

SEED, OUT_W, OUT_H = 42, 604, 576
MIN_W, MAX_W, MIN_VIS, MIN_PLAYERS, MAX_TRIES = 530, 990, 0.35, 3, 50
CAPTIONS = (
    "GOAL!",
    "COUNTER",
    "TOP BINS",
    "1V1",
    "PRESSING",
    "REPLAY",
    "BIG CHANCE",
    "ASSIST",
)
ROOT = (
    Path.cwd()
    if (Path.cwd() / "data" / "player").exists()
    else Path(__file__).resolve().parent
)
SRC, DST = ROOT / "data" / "player", ROOT / "data" / "zoom"


def load_font(size: int) -> ImageFont.ImageFont:
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def read_boxes(
    lbl_path: Path, w: int, h: int
) -> list[tuple[float, float, float, float]]:
    if not lbl_path.exists():
        return []
    boxes = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 5 and int(float(parts[0])) == 0:
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
            boxes.append(
                (
                    (cx - bw / 2) * w,
                    (cy - bh / 2) * h,
                    (cx + bw / 2) * w,
                    (cy + bh / 2) * h,
                )
            )
    return boxes


def clip_labels(
    boxes: list[tuple[float, float, float, float]], x1: int, y1: int, cw: int, ch: int
) -> list[str]:
    x2, y2, out = x1 + cw, y1 + ch, []
    for bx1, by1, bx2, by2 in boxes:
        area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        nx1, ny1, nx2, ny2 = max(bx1, x1), max(by1, y1), min(bx2, x2), min(by2, y2)
        nw, nh = max(0.0, nx2 - nx1), max(0.0, ny2 - ny1)
        if area > 0 and (nw * nh) / area >= MIN_VIS:
            out.append(
                f"0 {((nx1 + nx2) / 2 - x1) / cw:.6f} {((ny1 + ny2) / 2 - y1) / ch:.6f} {nw / cw:.6f} {nh / ch:.6f}"
            )
    return out


def make_crop(
    img: Image.Image,
    boxes: list[tuple[float, float, float, float]],
    split: str,
    rng: random.Random,
):
    w, h = img.size
    if len(boxes) < MIN_PLAYERS:
        return None
    for _ in range(MAX_TRIES):
        cw = min(rng.randint(MIN_W, MAX_W), w)
        ch = round(cw * OUT_H / OUT_W)
        if ch > h:
            ch, cw = h, round(h * OUT_W / OUT_H)
        bx1, by1, bx2, by2 = rng.choice(boxes)
        px = (bx1 + bx2) / 2 + rng.uniform(-0.35, 0.35) * cw
        py = (by1 + by2) / 2 + rng.uniform(-0.35, 0.35) * ch
        x1, y1 = (
            max(0, min(w - cw, round(px - cw / 2))),
            max(0, min(h - ch, round(py - ch / 2))),
        )
        labels = clip_labels(boxes, x1, y1, cw, ch)
        if len(labels) >= MIN_PLAYERS:
            crop = img.crop((x1, y1, x1 + cw, y1 + ch)).resize(
                (OUT_W, OUT_H), Image.Resampling.LANCZOS
            )
            if rng.random() < 0.65:
                crop = ImageEnhance.Brightness(crop).enhance(rng.uniform(0.5, 0.92))
            if split == "train" and rng.random() < 0.25:
                draw, text, font = (
                    ImageDraw.Draw(crop),
                    rng.choice(CAPTIONS),
                    load_font(rng.randint(34, 48)),
                )
                l, t, r, b = draw.textbbox((0, 0), text, font=font)
                tx = (OUT_W - (r - l)) // 2 + rng.randint(-25, 25) - l
                ty = (OUT_H - (b - t)) // 2 + rng.randint(-45, 45) - t
                draw.text((tx + 2, ty + 2), text, fill=(0, 0, 0), font=font)
                draw.text((tx, ty), text, fill=(255, 255, 255), font=font)
            return crop, labels
    return None


def main() -> None:
    rng = random.Random(SEED)
    for split in ("train", "valid"):
        out_img, out_lbl = DST / split / "images", DST / split / "labels"
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)
        for p in sorted((SRC / split / "images").glob("*.jpg")):
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                res = make_crop(
                    rgb,
                    read_boxes(SRC / split / "labels" / f"{p.stem}.txt", *rgb.size),
                    split,
                    rng,
                )
            if res:
                res[0].save(
                    out_img / f"{p.stem}.jpg",
                    format="JPEG",
                    quality=rng.randint(80, 95),
                )
                (out_lbl / f"{p.stem}.txt").write_text(
                    "\n".join(res[1]) + "\n", encoding="utf-8"
                )
    paths = lambda s: [
        f'  - "{(base / s / "images").resolve().as_posix()}"' for base in (SRC, DST)
    ]
    yaml_text = "\n".join(
        ["train:", *paths("train"), "val:", *paths("valid"), "names: [player]", ""]
    )
    (DST / "data.yaml").write_text(yaml_text, encoding="utf-8")


if __name__ == "__main__":
    main()
