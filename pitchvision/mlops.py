from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from pitchvision import final_eval
from pitchvision.log_config import configure_logging

logger = logging.getLogger("pitchvision.mlops")

os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

DEFAULT_MANIFEST = Path("reports/weights.sha256")
DEFAULT_BASELINE = Path("reports/final_test.json")
DEFAULT_IMAGES_DIR = Path("data/grouped/test/images")
DEFAULT_ARTIFACTS_DIR = Path("artifacts")
DEFAULT_EVAL_FILENAME = "eval_test.json"
DEFAULT_METRICS_FILENAME = "mlops_metrics.json"

REQUIRED_WEIGHTS: tuple[str, ...] = (
    "weights/e6.pt",
    "weights/e7b_filter.pt",
    "weights/yolov8n.pt",
)
EVAL_VARIANTS: tuple[str, ...] = ("E6", "E7b")

DEFAULT_F1_TOLERANCE = 0.005
DEFAULT_RECALL_TOLERANCE = 0.005
DEFAULT_REFS_HIT_TOLERANCE = 2

_MANIFEST_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$")


def _same_path(a: Path, b: Path) -> bool:
    try:
        if a.exists() and b.exists() and os.path.samefile(a, b):
            return True
    except OSError:
        pass
    try:
        return os.path.normcase(str(a.resolve())) == os.path.normcase(str(b.resolve()))
    except OSError:
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _resolve_under(root_dir: Path, path: Path) -> Path:
    return path if path.is_absolute() else root_dir / path


def _normalize_manifest_relpath(raw_path: str) -> str:
    norm = raw_path.strip().replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    posix = PurePosixPath(norm)
    if not norm or posix.is_absolute() or ".." in posix.parts:
        raise ValueError(f"Unsafe relative path in SHA256 manifest: {raw_path!r}")
    return posix.as_posix()


def parse_sha256_manifest(manifest_path: Path) -> dict[str, str]:
    """Parse a sha256sum-compatible manifest into {posix_relpath: lowercase_sha256}."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Weights SHA256 manifest not found: {manifest_path}")
    entries: dict[str, str] = {}
    for line_no, raw_line in enumerate(
        manifest_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _MANIFEST_LINE_RE.match(line)
        if match is None:
            raise ValueError(f"Malformed SHA256 manifest line {line_no} in {manifest_path}")
        digest = match.group(1).lower()
        rel_path = _normalize_manifest_relpath(match.group(2))
        if rel_path in entries:
            raise ValueError(f"Duplicate entry for {rel_path!r} in {manifest_path}")
        entries[rel_path] = digest
    if not entries:
        raise ValueError(f"SHA256 manifest is empty: {manifest_path}")
    return entries


def verify_weights(
    manifest_path: Path = DEFAULT_MANIFEST,
    root_dir: Path = Path("."),
    required_weights: tuple[str, ...] = REQUIRED_WEIGHTS,
) -> dict[str, Any]:
    """Verify SHA256 digests of all weights listed in manifest and all required weights."""
    resolved_root = root_dir.resolve()
    manifest_file = _resolve_under(root_dir, manifest_path)
    expected_map = parse_sha256_manifest(manifest_file)

    errors: list[str] = []
    results: dict[str, dict[str, Any]] = {}

    for req in required_weights:
        if req not in expected_map:
            errors.append(f"Missing required weight entry in manifest: {req}")

    for rel_path, expected_sha in expected_map.items():
        candidate = (resolved_root / rel_path).resolve()
        if not candidate.is_relative_to(resolved_root):
            errors.append(f"Weight path escapes repository root: {rel_path}")
            results[rel_path] = {
                "path": rel_path,
                "expected_sha256": expected_sha,
                "actual_sha256": None,
                "bytes": None,
                "ok": False,
                "error": "Path escapes repository root",
            }
            continue
        if not candidate.is_file():
            errors.append(f"Weight file not found: {rel_path}")
            results[rel_path] = {
                "path": rel_path,
                "expected_sha256": expected_sha,
                "actual_sha256": None,
                "bytes": None,
                "ok": False,
                "error": "File not found",
            }
            continue

        actual_sha = final_eval.sha256_file(candidate).lower()
        size_bytes = candidate.stat().st_size
        ok = actual_sha == expected_sha
        if not ok:
            errors.append(
                f"SHA256 mismatch for {rel_path}: expected {expected_sha}, got {actual_sha}"
            )
        results[rel_path] = {
            "path": rel_path,
            "expected_sha256": expected_sha,
            "actual_sha256": actual_sha,
            "bytes": size_bytes,
            "ok": ok,
            **({} if ok else {"error": "SHA256 mismatch"}),
        }

    return {
        "passed": len(errors) == 0,
        "manifest": manifest_path.as_posix(),
        "required_weights": list(required_weights),
        "weights": results,
        "errors": errors,
    }


def compare_metrics(
    current_report: dict[str, Any],
    baseline_report: dict[str, Any],
    f1_tolerance: float = DEFAULT_F1_TOLERANCE,
    recall_tolerance: float = DEFAULT_RECALL_TOLERANCE,
    refs_hit_tolerance: int = DEFAULT_REFS_HIT_TOLERANCE,
) -> dict[str, Any]:
    """Compare current eval metrics against baseline for F1, player recall, and refs_hit."""
    if not math.isfinite(f1_tolerance) or f1_tolerance < 0.0:
        raise ValueError(f"f1_tolerance must be finite and >= 0, got {f1_tolerance}")
    if not math.isfinite(recall_tolerance) or recall_tolerance < 0.0:
        raise ValueError(f"recall_tolerance must be finite and >= 0, got {recall_tolerance}")
    if refs_hit_tolerance < 0:
        raise ValueError(f"refs_hit_tolerance must be >= 0, got {refs_hit_tolerance}")

    comparisons: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    eps = 1e-12

    for variant in EVAL_VARIANTS:
        base_totals = baseline_report["totals"][variant]
        cur_totals = current_report["totals"][variant]

        base_f1 = float(base_totals["f1"])
        cur_f1 = float(cur_totals["f1"])
        f1_min = round(base_f1 - f1_tolerance, 6)
        f1_delta = round(cur_f1 - base_f1, 6)
        f1_ok = cur_f1 + eps >= base_f1 - f1_tolerance
        if not f1_ok:
            failures.append(
                f"{variant} F1 regression: current={cur_f1:.6f} < "
                f"min_allowed={f1_min:.6f} (baseline={base_f1:.6f}, tol={f1_tolerance})"
            )

        base_recall = float(base_totals["recall"])
        cur_recall = float(cur_totals["recall"])
        recall_min = round(base_recall - recall_tolerance, 6)
        recall_delta = round(cur_recall - base_recall, 6)
        recall_ok = cur_recall + eps >= base_recall - recall_tolerance
        if not recall_ok:
            failures.append(
                f"{variant} player recall regression: current={cur_recall:.6f} < "
                f"min_allowed={recall_min:.6f} "
                f"(baseline={base_recall:.6f}, tol={recall_tolerance})"
            )

        base_refs = int(base_totals["refs_hit"])
        cur_refs = int(cur_totals["refs_hit"])
        refs_max = base_refs + refs_hit_tolerance
        refs_delta = cur_refs - base_refs
        refs_ok = cur_refs <= refs_max
        if not refs_ok:
            failures.append(
                f"{variant} refs_hit regression: current={cur_refs} > "
                f"max_allowed={refs_max} (baseline={base_refs}, tol={refs_hit_tolerance})"
            )

        comparisons[variant] = {
            "f1": {
                "baseline": base_f1,
                "current": cur_f1,
                "delta": f1_delta,
                "tolerance": f1_tolerance,
                "min_allowed": f1_min,
                "passed": f1_ok,
            },
            "recall": {
                "baseline": base_recall,
                "current": cur_recall,
                "delta": recall_delta,
                "tolerance": recall_tolerance,
                "min_allowed": recall_min,
                "passed": recall_ok,
            },
            "refs_hit": {
                "baseline": base_refs,
                "current": cur_refs,
                "delta": refs_delta,
                "tolerance": refs_hit_tolerance,
                "max_allowed": refs_max,
                "passed": refs_ok,
            },
        }

    return {
        "passed": len(failures) == 0,
        "tolerances": {
            "f1": f1_tolerance,
            "recall": recall_tolerance,
            "refs_hit": refs_hit_tolerance,
        },
        "comparisons": comparisons,
        "failures": failures,
    }


def run_validation(
    manifest_path: Path = DEFAULT_MANIFEST,
    baseline_path: Path = DEFAULT_BASELINE,
    images_dir: Path = DEFAULT_IMAGES_DIR,
    labels_dir: Path | None = None,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    root_dir: Path = Path("."),
    f1_tolerance: float = DEFAULT_F1_TOLERANCE,
    recall_tolerance: float = DEFAULT_RECALL_TOLERANCE,
    refs_hit_tolerance: int = DEFAULT_REFS_HIT_TOLERANCE,
    eval_output_path: Path | None = None,
    metrics_output_path: Path | None = None,
    expected_images: int | None = None,
    expected_players: int | None = None,
) -> dict[str, Any]:
    """Verify weights SHA256, run test evaluation, apply regression gate, and save artifacts."""
    resolved_baseline = _resolve_under(root_dir, baseline_path)
    if not resolved_baseline.is_file():
        raise FileNotFoundError(f"Baseline report not found: {resolved_baseline}")

    resolved_artifacts = _resolve_under(root_dir, artifacts_dir)
    eval_out = (
        _resolve_under(root_dir, eval_output_path)
        if eval_output_path is not None
        else resolved_artifacts / DEFAULT_EVAL_FILENAME
    )
    metrics_out = (
        _resolve_under(root_dir, metrics_output_path)
        if metrics_output_path is not None
        else resolved_artifacts / DEFAULT_METRICS_FILENAME
    )

    if _same_path(eval_out, resolved_baseline) or _same_path(metrics_out, resolved_baseline):
        raise ValueError(
            f"Validation output path must not overwrite baseline report: {resolved_baseline}"
        )

    baseline_report = json.loads(resolved_baseline.read_text(encoding="utf-8"))
    base_cfg = baseline_report.get("config", {})
    base_gt = baseline_report.get("gt", {})

    weights_check = verify_weights(manifest_path=manifest_path, root_dir=root_dir)
    failures: list[str] = list(weights_check["errors"])

    current_report: dict[str, Any] | None = None
    gate: dict[str, Any] = {
        "passed": False,
        "skipped": True,
        "tolerances": {
            "f1": f1_tolerance,
            "recall": recall_tolerance,
            "refs_hit": refs_hit_tolerance,
        },
        "comparisons": {},
        "failures": [],
    }

    if weights_check["passed"]:
        resolved_images = _resolve_under(root_dir, images_dir)
        resolved_labels = (
            _resolve_under(root_dir, labels_dir) if labels_dir is not None else None
        )
        e6_weights = _resolve_under(root_dir, Path("weights/e6.pt"))
        filter_weights = _resolve_under(root_dir, Path("weights/e7b_filter.pt"))

        current_report = final_eval.run_eval(
            images_dir=resolved_images,
            labels_dir=resolved_labels,
            e6_weights=e6_weights,
            filter_weights=filter_weights,
            output_path=eval_out,
            conf=float(base_cfg.get("conf", 0.25)),
            nms_iou=float(base_cfg.get("nms_iou", 0.6)),
            match_iou=float(base_cfg.get("match_iou", 0.5)),
            imgsz=int(base_cfg.get("imgsz", 640)),
            expected_images=(
                int(expected_images)
                if expected_images is not None
                else int(base_gt.get("images", 50))
            ),
            expected_players=(
                int(expected_players)
                if expected_players is not None
                else int(base_gt.get("players", 1019))
            ),
        )
        gate = compare_metrics(
            current_report=current_report,
            baseline_report=baseline_report,
            f1_tolerance=f1_tolerance,
            recall_tolerance=recall_tolerance,
            refs_hit_tolerance=refs_hit_tolerance,
        )
        failures.extend(gate["failures"])

    passed = bool(weights_check["passed"] and gate["passed"])
    summary: dict[str, Any] = {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "baseline_path": baseline_path.as_posix(),
        "eval_report_path": eval_out.as_posix(),
        "metrics_path": metrics_out.as_posix(),
        "tolerances": {
            "f1": f1_tolerance,
            "recall": recall_tolerance,
            "refs_hit": refs_hit_tolerance,
        },
        "weights_verification": weights_check,
        "baseline_totals": baseline_report["totals"],
        "current_totals": current_report["totals"] if current_report is not None else None,
        "comparisons": gate.get("comparisons", {}),
        "failures": failures,
    }

    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PitchVision MLOps CLI: weight SHA256 verification and CPU regression gate."
    )
    sub = parser.add_subparsers(dest="command")

    p_verify = sub.add_parser(
        "verify-weights",
        help="Verify SHA256 hashes of required model weights against manifest.",
    )
    p_verify.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p_verify.add_argument("--root", type=Path, default=Path("."))

    p_val = sub.add_parser(
        "validate",
        help="Verify weights, run test evaluation into artifacts, and enforce regression gate.",
    )
    p_val.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p_val.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    p_val.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    p_val.add_argument("--labels-dir", type=Path, default=None)
    p_val.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    p_val.add_argument("--root", type=Path, default=Path("."))
    p_val.add_argument("--f1-tolerance", type=float, default=DEFAULT_F1_TOLERANCE)
    p_val.add_argument("--recall-tolerance", type=float, default=DEFAULT_RECALL_TOLERANCE)
    p_val.add_argument("--refs-hit-tolerance", type=int, default=DEFAULT_REFS_HIT_TOLERANCE)
    p_val.add_argument("--eval-output", type=Path, default=None)
    p_val.add_argument("--metrics-output", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list:
        args_list = ["validate"]
    args = _build_parser().parse_args(args_list)

    logger.info("Running %s", args.command)
    try:
        if args.command == "verify-weights":
            result = verify_weights(manifest_path=args.manifest, root_dir=args.root)
            for rel_path, info in result["weights"].items():
                tag = "OK" if info["ok"] else "FAIL"
                print(f"[{tag}] {rel_path} sha256={info['actual_sha256']}")
            for err in result["errors"]:
                logger.error("%s", err)
            return 0 if result["passed"] else 1

        summary = run_validation(
            manifest_path=args.manifest,
            baseline_path=args.baseline,
            images_dir=args.images_dir,
            labels_dir=args.labels_dir,
            artifacts_dir=args.artifacts_dir,
            root_dir=args.root,
            f1_tolerance=args.f1_tolerance,
            recall_tolerance=args.recall_tolerance,
            refs_hit_tolerance=args.refs_hit_tolerance,
            eval_output_path=args.eval_output,
            metrics_output_path=args.metrics_output,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("%s", exc)
        return 1

    for rel_path, info in summary["weights_verification"]["weights"].items():
        tag = "OK" if info["ok"] else "FAIL"
        print(f"[{tag}] {rel_path} sha256={info['actual_sha256']}")
    for variant, comp in summary["comparisons"].items():
        print(
            f"{variant:3s} | F1={comp['f1']['current']:.6f} (base {comp['f1']['baseline']:.6f}) "
            f"| Recall={comp['recall']['current']:.6f} (base {comp['recall']['baseline']:.6f}) "
            f"| refs_hit={comp['refs_hit']['current']} (base {comp['refs_hit']['baseline']})"
        )
    print(f"Status: {summary['status'].upper()} | Metrics saved: {summary['metrics_path']}")
    for err in summary["failures"]:
        logger.error("%s", err)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
