import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "martinjolif/football-player-detection"
REVISION = "e8b8cea002692efd74c945fcdad63e729adc5671"
ALLOW_PATTERNS = ["data/*/images/*.jpg", "data/*/labels/*.txt"]

TEST_PREFIXES = {"08fd33", "40cd38"}
VALID_PREFIXES = {"42ba34", "573e61"}
EXPECTED_COUNTS = {"train": 267, "valid": 55, "test": 50}


def split_for_stem(stem: str) -> str:
    prefix = stem.split("_", 1)[0]
    if prefix in TEST_PREFIXES:
        return "test"
    if prefix in VALID_PREFIXES:
        return "valid"
    return "train"


def main() -> None:
    root = Path(__file__).resolve().parent
    grouped_dir = root / "data" / "grouped"

    snap_dir = Path(
        snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            revision=REVISION,
            allow_patterns=ALLOW_PATTERNS,
        )
    )

    images = sorted((snap_dir / "data").glob("*/images/*.jpg"))
    pairs: list[tuple[str, Path, Path]] = []
    for img_path in images:
        lbl_path = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            raise FileNotFoundError(f"Missing label file for {img_path.name}: {lbl_path}")
        pairs.append((split_for_stem(img_path.stem), img_path, lbl_path))

    for split in EXPECTED_COUNTS:
        (grouped_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (grouped_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    counts = {split: 0 for split in EXPECTED_COUNTS}
    for split, img_path, lbl_path in pairs:
        shutil.copy2(img_path, grouped_dir / split / "images" / img_path.name)
        shutil.copy2(lbl_path, grouped_dir / split / "labels" / lbl_path.name)
        counts[split] += 1

    if counts != EXPECTED_COUNTS:
        raise RuntimeError(f"Split counts mismatch: got {counts}, expected {EXPECTED_COUNTS}")

    print(f"Grouped dataset ready: {counts}")
    subprocess.run(
        [sys.executable, str(root / "prepare.py"), "--raw", "data/grouped"],
        cwd=root,
        check=True,
    )


if __name__ == "__main__":
    main()
