import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pitchvision.evaluate import box_iou, compute_metrics
from prepare import parse_label


def test_parse_label_filters_remaps_and_flags_invalid(tmp_path: Path) -> None:
    label_file = tmp_path / "sample.txt"
    label_file.write_text(
        "\n".join(  # noqa: FLY002
            [
                "0 0.5 0.5 0.1 0.1",
                "1 0.25 0.5 0.1 0.2",
                "2 0.75 0.4 0.15 0.25",
                "3 0.6 0.6 0.1 0.2",
                "bad line",
                "1 0.5 0.5",
                "2 1.5 -0.2 -0.1 0.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    kept, dropped, invalid, counts = parse_label(label_file)

    assert isinstance(kept, list)
    assert len(kept) == 2
    expected_coords = [
        [0.25, 0.5, 0.1, 0.2],
        [0.75, 0.4, 0.15, 0.25],
    ]
    for line, coords in zip(kept, expected_coords):
        parts = line.split()
        assert len(parts) == 5
        assert parts[0] == "0"
        assert [float(x) for x in parts[1:]] == pytest.approx(coords)

    assert isinstance(dropped, int)
    assert dropped == 2
    assert isinstance(invalid, list)
    assert len(invalid) == 3
    assert isinstance(counts, dict)
    assert sum(counts.values()) >= len(kept)


def test_parse_label_empty_file(tmp_path: Path) -> None:
    label_file = tmp_path / "empty.txt"
    label_file.write_text("", encoding="utf-8")

    kept, dropped, invalid, counts = parse_label(label_file)

    assert kept == []
    assert dropped == 0
    assert invalid == []
    assert isinstance(counts, dict)
    assert sum(counts.values()) == 0


def test_box_iou_basic_and_shapes() -> None:
    a = np.array(
        [
            [0.0, 0.0, 10.0, 10.0],
            [20.0, 20.0, 30.0, 30.0],
        ],
        dtype=np.float32,
    )
    b = np.array(
        [
            [0.0, 0.0, 10.0, 10.0],
            [5.0, 0.0, 15.0, 10.0],
            [50.0, 50.0, 60.0, 60.0],
        ],
        dtype=np.float32,
    )

    iou = box_iou(a, b)

    assert iou.shape == (2, 3)
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] == pytest.approx(1.0 / 3.0)
    assert iou[0, 2] == pytest.approx(0.0)
    assert np.allclose(iou[1], 0.0)


def test_box_iou_empty() -> None:
    empty = np.zeros((0, 4), dtype=np.float32)
    boxes = np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32)

    assert box_iou(empty, boxes).shape == (0, 1)
    assert box_iou(boxes, empty).shape == (1, 0)


def test_compute_metrics_perfect_and_zero() -> None:
    scores = np.array([0.9, 0.8], dtype=np.float32)
    tp_perfect = np.ones((2, 10), dtype=np.uint8)
    aps, best = compute_metrics(scores, tp_perfect, total_gt=2)

    assert len(aps) == 10
    assert np.allclose(aps, 1.0)
    assert isinstance(best, dict)
    assert len(best) > 0
    if "f1" in best:
        assert best["f1"] == pytest.approx(1.0)

    tp_zero = np.zeros((2, 10), dtype=np.uint8)
    aps_zero, best_zero = compute_metrics(scores, tp_zero, total_gt=2)

    assert len(aps_zero) == 10
    assert np.allclose(aps_zero, 0.0)
    assert isinstance(best_zero, dict)
    if "f1" in best_zero:
        assert best_zero["f1"] == pytest.approx(0.0)


def test_compute_metrics_unsorted_and_partial() -> None:
    scores = np.array([0.4, 0.9, 0.7], dtype=np.float32)
    tp_mat = np.array(
        [
            [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=np.uint8,
    )

    aps, best = compute_metrics(scores, tp_mat, total_gt=2)

    assert len(aps) == 10
    assert np.all((aps >= 0.0) & (aps <= 1.0))
    assert aps[0] > aps[5]
    assert 0.75 <= float(aps[0]) <= 0.90
    assert 0.45 <= float(aps[5]) <= 0.55
    assert isinstance(best, dict)


def test_compute_metrics_empty_predictions() -> None:
    scores = np.zeros((0,), dtype=np.float32)
    tp_mat = np.zeros((0, 10), dtype=np.uint8)

    aps, best = compute_metrics(scores, tp_mat, total_gt=3)

    assert len(aps) == 10
    assert np.allclose(aps, 0.0)
    assert isinstance(best, dict)
