import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

SPLITS = ("train", "valid", "test")
PLAYER_IDS = {1, 2}
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def parse_label(path: Path):
    kept, invalid, dropped, orig_cls = [], [], 0, {}
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            invalid.append(f"{path.name}:{ln}")
            continue
        try:
            cid = int(parts[0])
            xc, yc, w, h = map(float, parts[1:])
        except ValueError:
            invalid.append(f"{path.name}:{ln}")
            continue
        ok = (
            cid >= 0
            and all(math.isfinite(v) for v in (xc, yc, w, h))
            and 0.0 <= xc <= 1.0
            and 0.0 <= yc <= 1.0
            and 0.0 < w <= 1.0
            and 0.0 < h <= 1.0
        )
        if not ok:
            invalid.append(f"{path.name}:{ln}")
            continue
        k = str(cid)
        orig_cls[k] = orig_cls.get(k, 0) + 1
        if cid in PLAYER_IDS:
            kept.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
        else:
            dropped += 1
    return kept, dropped, invalid, orig_cls


def main():
    p = argparse.ArgumentParser(description="Prepare PitchVision player dataset")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--out", default="data/player")
    args = p.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seen, manifest, stats = {}, {"splits": {}, "duplicates": [], "invalid_labels": [], "invalid_images": []}, {}
    for split in SPLITS:
        in_img, in_lbl = raw / split / "images", raw / split / "labels"
        if not in_img.is_dir():
            raise FileNotFoundError(f"Missing raw split directory: {in_img}")
        out_img, out_lbl = out / split / "images", out / split / "labels"
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)
        st = {"images_total": 0, "images_kept": 0, "background_images": 0, "player_boxes": 0, "dropped_boxes": 0,
              "invalid_lines": 0, "missing_labels": 0, "duplicates_within_split": 0, "duplicates_cross_split": 0, "orig_class_counts": {}}
        items = []
        for img in sorted(f for f in in_img.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTS):
            st["images_total"] += 1
            data = img.read_bytes()
            if not data:
                manifest["invalid_images"].append(f"{split}/{img.name}")
                continue
            sha = hashlib.sha256(data).hexdigest()
            if sha in seen:
                prev_s, prev_f = seen[sha]
                st["duplicates_within_split" if prev_s == split else "duplicates_cross_split"] += 1
                manifest["duplicates"].append({"split": split, "file": img.name, "duplicate_of": f"{prev_s}/{prev_f}", "sha256": sha})
                continue
            seen[sha] = (split, img.name)
            lbl = in_lbl / f"{img.stem}.txt"
            if lbl.is_file():
                kept, dropped, inv, ocls = parse_label(lbl)
            else:
                kept, dropped, inv, ocls = [], 0, [], {}
                st["missing_labels"] += 1
            st["images_kept"] += 1
            st["background_images"] += int(not kept)
            st["player_boxes"] += len(kept)
            st["dropped_boxes"] += dropped
            st["invalid_lines"] += len(inv)
            for k, v in ocls.items():
                st["orig_class_counts"][k] = st["orig_class_counts"].get(k, 0) + v
            manifest["invalid_labels"].extend(f"{split}/{x}" for x in inv)
            shutil.copy2(img, out_img / img.name)
            (out_lbl / f"{img.stem}.txt").write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
            items.append({"image": f"{split}/images/{img.name}", "label": f"{split}/labels/{img.stem}.txt", "sha256": sha, "player_boxes": len(kept)})
        manifest["splits"][split] = items
        stats[split] = st
    yaml_text = f"path: {out.resolve().as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 1\nnames:\n  0: player\n"
    (out / "data.yaml").write_text(yaml_text, encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
