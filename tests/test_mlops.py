from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from pitchvision import final_eval, mlops


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_report(
    e6_f1: float = 0.893597,
    e6_recall: float = 0.951914,
    e6_refs_hit: int = 58,
    e7b_f1: float = 0.905431,
    e7b_recall: float = 0.94897,
    e7b_refs_hit: int = 30,
) -> dict[str, Any]:
    return {
        "config": {
            "images_dir": "data/grouped/test/images",
            "labels_dir": "data/grouped/test/labels",
            "conf": 0.25,
            "nms_iou": 0.6,
            "match_iou": 0.5,
            "imgsz": 640,
            "classes": [0],
            "device": "cpu",
        },
        "gt": {
            "images": 50,
            "players": 1019,
            "referees": 109,
            "ignored_class0": 46,
        },
        "totals": {
            "E6": {
                "predictions": 1152,
                "tp": 970,
                "fp": 182,
                "fn": 49,
                "precision": 0.842014,
                "recall": e6_recall,
                "f1": e6_f1,
                "refs_hit": e6_refs_hit,
                "removed": 0,
            },
            "E7b": {
                "predictions": 1117,
                "tp": 967,
                "fp": 150,
                "fn": 52,
                "precision": 0.865712,
                "recall": e7b_recall,
                "f1": e7b_f1,
                "refs_hit": e7b_refs_hit,
                "removed": 35,
            },
        },
    }


def _setup_workspace(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    weights_dir = tmp_path / "weights"
    reports_dir = tmp_path / "reports"
    weights_dir.mkdir(parents=True)
    reports_dir.mkdir(parents=True)

    payloads = {
        "weights/e6.pt": b"e6-weight-bytes",
        "weights/e7b_filter.pt": b"e7b-filter-bytes",
        "weights/yolov8n.pt": b"yolov8n-weight-bytes",
    }
    hashes: dict[str, str] = {}
    manifest_lines: list[str] = []
    for rel, content in payloads.items():
        (tmp_path / rel).write_bytes(content)
        digest = _sha256_bytes(content)
        hashes[rel] = digest
        manifest_lines.append(f"{digest.upper()}  {rel}")

    manifest_path = reports_dir / "weights.sha256"
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    baseline_path = reports_dir / "final_test.json"
    baseline_path.write_text(json.dumps(_make_report(), indent=2) + "\n", encoding="utf-8")
    return manifest_path, baseline_path, hashes


def test_verify_weights_valid_tampered_missing_and_traversal(tmp_path: Path) -> None:
    _, _, hashes = _setup_workspace(tmp_path)

    ok_res = mlops.verify_weights(manifest_path=Path("reports/weights.sha256"), root_dir=tmp_path)
    assert ok_res["passed"] is True
    assert ok_res["errors"] == []
    for rel, expected in hashes.items():
        assert ok_res["weights"][rel]["ok"] is True
        assert ok_res["weights"][rel]["actual_sha256"] == expected

    # Tampered file
    (tmp_path / "weights/e6.pt").write_bytes(b"corrupted-e6")
    bad_res = mlops.verify_weights(manifest_path=Path("reports/weights.sha256"), root_dir=tmp_path)
    assert bad_res["passed"] is False
    assert bad_res["weights"]["weights/e6.pt"]["ok"] is False
    assert any("SHA256 mismatch" in err for err in bad_res["errors"])

    # Missing file
    (tmp_path / "weights/yolov8n.pt").unlink()
    miss_res = mlops.verify_weights(manifest_path=Path("reports/weights.sha256"), root_dir=tmp_path)
    assert miss_res["passed"] is False
    assert miss_res["weights"]["weights/yolov8n.pt"]["ok"] is False
    assert any("not found" in err for err in miss_res["errors"])

    # Manifest missing a required weight entry
    partial_manifest = tmp_path / "reports/partial.sha256"
    partial_manifest.write_text(f"{hashes['weights/e6.pt']}  weights/e6.pt\n", encoding="utf-8")
    part_res = mlops.verify_weights(
        manifest_path=Path("reports/partial.sha256"),
        root_dir=tmp_path,
    )
    assert part_res["passed"] is False
    assert any("Missing required weight entry" in err for err in part_res["errors"])

    # Unsafe path traversal rejected at parse time
    unsafe_manifest = tmp_path / "reports/unsafe.sha256"
    unsafe_manifest.write_text(f"{hashes['weights/e6.pt']}  ../outside.pt\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe relative path"):
        mlops.parse_sha256_manifest(unsafe_manifest)


def test_compare_metrics_tolerance_and_regressions() -> None:
    baseline = _make_report()

    # Exact match passes
    exact = mlops.compare_metrics(baseline, baseline)
    assert exact["passed"] is True
    assert exact["failures"] == []

    # Small drift within tolerances passes
    within = _make_report(
        e7b_f1=0.905431 - 0.004,
        e7b_recall=0.94897 - 0.004,
        e7b_refs_hit=32,
    )
    within_res = mlops.compare_metrics(
        within,
        baseline,
        f1_tolerance=0.005,
        recall_tolerance=0.005,
        refs_hit_tolerance=2,
    )
    assert within_res["passed"] is True

    # F1 regression fails
    f1_bad = _make_report(e7b_f1=0.895)
    f1_res = mlops.compare_metrics(f1_bad, baseline, f1_tolerance=0.005)
    assert f1_res["passed"] is False
    assert f1_res["comparisons"]["E7b"]["f1"]["passed"] is False
    assert any("E7b F1 regression" in msg for msg in f1_res["failures"])

    # Player recall regression fails
    rec_bad = _make_report(e7b_recall=0.93)
    rec_res = mlops.compare_metrics(rec_bad, baseline, recall_tolerance=0.005)
    assert rec_res["passed"] is False
    assert rec_res["comparisons"]["E7b"]["recall"]["passed"] is False
    assert any("E7b player recall regression" in msg for msg in rec_res["failures"])

    # Referee hits regression fails
    refs_bad = _make_report(e7b_refs_hit=33)
    refs_res = mlops.compare_metrics(refs_bad, baseline, refs_hit_tolerance=2)
    assert refs_res["passed"] is False
    assert refs_res["comparisons"]["E7b"]["refs_hit"]["passed"] is False
    assert any("E7b refs_hit regression" in msg for msg in refs_res["failures"])


def test_run_validation_saves_artifacts_and_never_overwrites_baseline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, baseline_path, hashes = _setup_workspace(tmp_path)
    original_baseline_text = baseline_path.read_text(encoding="utf-8")
    eval_calls: list[dict[str, Any]] = []

    def _fake_run_eval(**kwargs: Any) -> dict[str, Any]:
        eval_calls.append(kwargs)
        report = _make_report()
        out_path = Path(kwargs["output_path"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    monkeypatch.setattr(final_eval, "run_eval", _fake_run_eval)

    # Guard against overwriting baseline
    with pytest.raises(ValueError, match="overwrite baseline"):
        mlops.run_validation(
            root_dir=tmp_path,
            eval_output_path=Path("reports/final_test.json"),
        )
    assert baseline_path.read_text(encoding="utf-8") == original_baseline_text

    # Normal validation writes under artifacts/ and preserves baseline
    summary = mlops.run_validation(root_dir=tmp_path)
    assert summary["passed"] is True
    assert summary["status"] == "passed"
    assert len(eval_calls) == 1
    assert eval_calls[0]["output_path"] == tmp_path / "artifacts/eval_test.json"
    assert baseline_path.read_text(encoding="utf-8") == original_baseline_text

    metrics_file = tmp_path / "artifacts/mlops_metrics.json"
    assert metrics_file.is_file()
    assert (tmp_path / "artifacts/eval_test.json").is_file()
    saved = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert saved["status"] == "passed"
    for rel, expected in hashes.items():
        assert saved["weights_verification"]["weights"][rel]["actual_sha256"] == expected


def test_cli_fails_on_regression_and_hash_mismatch_while_saving_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _setup_workspace(tmp_path)

    # 1. Regression gate failure returns exit code 1 and saves metrics artifact
    def _regressed_eval(**kwargs: Any) -> dict[str, Any]:
        report = _make_report(e7b_f1=0.87, e7b_recall=0.91, e7b_refs_hit=45)
        out_path = Path(kwargs["output_path"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report), encoding="utf-8")
        return report

    monkeypatch.setattr(final_eval, "run_eval", _regressed_eval)
    rc = mlops.main(["validate", "--root", str(tmp_path)])
    assert rc == 1
    saved = json.loads((tmp_path / "artifacts/mlops_metrics.json").read_text(encoding="utf-8"))
    assert saved["status"] == "failed"
    assert saved["passed"] is False
    assert len(saved["failures"]) == 3

    # 2. verify-weights CLI passes on intact weights, fails on tampered weights
    assert mlops.main(["verify-weights", "--root", str(tmp_path)]) == 0
    (tmp_path / "weights/e7b_filter.pt").write_bytes(b"tampered")
    assert mlops.main(["verify-weights", "--root", str(tmp_path)]) == 1

    # 3. Hash mismatch during validate skips eval, returns 1, and records hash failure
    called = False

    def _should_not_run(**kwargs: Any) -> dict[str, Any]:
        nonlocal called
        called = True
        return _make_report()

    monkeypatch.setattr(final_eval, "run_eval", _should_not_run)
    rc_hash = mlops.main(["validate", "--root", str(tmp_path)])
    assert rc_hash == 1
    assert called is False
    saved_hash = json.loads((tmp_path / "artifacts/mlops_metrics.json").read_text(encoding="utf-8"))
    assert saved_hash["status"] == "failed"
    assert saved_hash["current_totals"] is None
    assert any("SHA256 mismatch" in msg for msg in saved_hash["failures"])
