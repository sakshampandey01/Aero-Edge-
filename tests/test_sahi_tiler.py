"""Unit tests for AeroEdge SAHI overlapping tile slicer and NMM merger."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.sahi_tiler import (
    DetectionSet,
    SahiTiler,
    compute_ios,
    compute_iou,
    compute_tile_windows,
    merge_detections,
    shift_boxes_to_global,
    slice_image,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Zero-PyTorch guardrail
# ---------------------------------------------------------------------------


def test_zero_pytorch_imports_in_sahi_tiler() -> None:
    code = (
        "import sys; import src.sahi_tiler; "
        "assert 'torch' not in sys.modules, 'torch leaked!'; "
        "assert 'torchvision' not in sys.modules, 'torchvision leaked!'; "
        "assert 'ultralytics' not in sys.modules, 'ultralytics leaked!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed: {proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Tile coverage, overlap, and edge geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("img_h", "img_w", "tile_size", "overlap"),
    [
        (1080, 1920, (640, 640), 0.20),
        (2160, 3840, (640, 640), 0.20),
        (1000, 1000, (640, 640), 0.25),
        (640, 640, (640, 640), 0.20),
        (480, 500, (640, 640), 0.20),   # smaller than tile
        (1333, 799, (512, 512), 0.15),  # odd dimensions
    ],
)
def test_tile_windows_full_coverage(
    img_h: int,
    img_w: int,
    tile_size: tuple[int, int],
    overlap: float,
) -> None:
    windows = compute_tile_windows(img_h, img_w, tile_size=tile_size, overlap_ratio=overlap)
    assert len(windows) >= 1

    covered = np.zeros((img_h, img_w), dtype=bool)
    th, tw = tile_size
    for w in windows:
        assert 0 <= w.x1 < w.x2 <= img_w
        assert 0 <= w.y1 < w.y2 <= img_h
        if img_w >= tw:
            assert w.width == tw
        if img_h >= th:
            assert w.height == th
        covered[w.y1 : w.y2, w.x1 : w.x2] = True

    assert bool(np.all(covered)), "Tile grid left uncovered pixels"


def test_slice_image_and_shift_boxes() -> None:
    img = np.arange(1080 * 1920 * 3, dtype=np.uint8).reshape(1080, 1920, 3)
    slices = slice_image(img, tile_size=(640, 640), overlap_ratio=0.20, copy_tiles=False)
    assert len(slices) >= 6

    target = slices[-1]
    assert np.array_equal(
        target.image,
        img[target.window.y1 : target.window.y2, target.window.x1 : target.window.x2],
    )

    local_boxes = np.array([[10.0, 20.0, 50.0, 60.0]], dtype=np.float32)
    global_boxes = shift_boxes_to_global(local_boxes, target.window, clip_shape=(1080, 1920))
    assert global_boxes[0, 0] == pytest.approx(target.window.x1 + 10.0)
    assert global_boxes[0, 1] == pytest.approx(target.window.y1 + 20.0)
    assert global_boxes[0, 2] == pytest.approx(target.window.x1 + 50.0)
    assert global_boxes[0, 3] == pytest.approx(target.window.y1 + 60.0)


# ---------------------------------------------------------------------------
# 3. Overlap metrics & Non-Maximum Merging (NMM) vs. NMS
# ---------------------------------------------------------------------------


def test_iou_and_ios_math() -> None:
    whole = np.array([100.0, 100.0, 200.0, 200.0], dtype=np.float32)
    nested = np.array([[120.0, 120.0, 160.0, 160.0]], dtype=np.float32)
    disjoint = np.array([[300.0, 300.0, 350.0, 350.0]], dtype=np.float32)

    assert compute_ios(whole, nested)[0] == pytest.approx(1.0)
    assert compute_iou(whole, nested)[0] == pytest.approx(1600.0 / 10000.0)
    assert compute_ios(whole, disjoint)[0] == pytest.approx(0.0)
    assert compute_iou(whole, disjoint)[0] == pytest.approx(0.0)


def test_nmm_union_recovers_full_seam_spanning_object() -> None:
    # Left fragment from tile A + full/right fragment from overlapping tile B
    det = DetectionSet(
        boxes=np.array(
            [
                [490.0, 100.0, 512.0, 140.0],  # clipped left piece
                [490.0, 100.0, 540.0, 140.0],  # full box from adjacent tile
            ],
            dtype=np.float32,
        ),
        scores=np.array([0.82, 0.78], dtype=np.float32),
        class_ids=np.array([3, 3], dtype=np.int64),
    )

    merged_union = merge_detections(
        det, postprocess_type="NMM", match_metric="ios", match_threshold=0.50, merge_strategy="union"
    )
    assert len(merged_union) == 1
    assert np.allclose(merged_union.boxes[0], [490.0, 100.0, 540.0, 140.0])
    assert merged_union.scores[0] == pytest.approx(0.82)

    # Standard NMS keeps only the higher-scoring clipped box (loses right edge)
    merged_nms = merge_detections(
        det, postprocess_type="NMS", match_metric="ios", match_threshold=0.50
    )
    assert len(merged_nms) == 1
    assert merged_nms.boxes[0, 2] == pytest.approx(512.0)


def test_nmm_preserves_distinct_classes_unless_class_agnostic() -> None:
    det = DetectionSet(
        boxes=np.array(
            [
                [100.0, 100.0, 150.0, 150.0],
                [102.0, 102.0, 152.0, 152.0],
            ],
            dtype=np.float32,
        ),
        scores=np.array([0.9, 0.8], dtype=np.float32),
        class_ids=np.array([0, 1], dtype=np.int64),
    )
    assert len(merge_detections(det, class_agnostic=False)) == 2
    assert len(merge_detections(det, class_agnostic=True)) == 1


# ---------------------------------------------------------------------------
# 4. SAHI small-object recall advantage over full-frame inference
# ---------------------------------------------------------------------------


def test_sahi_tiler_recovers_small_targets_missed_by_full_frame() -> None:
    """Simulate a 4K frame containing 20x20 px targets that vanish at 640x640."""
    img = np.zeros((2160, 3840, 3), dtype=np.uint8)
    # Paint 3 bright 20x20 px targets (including one right near a tile seam)
    gt_boxes = np.array(
        [
            [200, 200, 220, 220],
            [505, 505, 525, 525],   # sits inside overlap seam of 640x640 @ 20%
            [3100, 1800, 3120, 1820],
        ],
        dtype=np.float32,
    )
    for x1, y1, x2, y2 in gt_boxes.astype(int):
        img[y1:y2, x1:x2] = (255, 255, 255)

    def scale_aware_detector(crop: np.ndarray) -> DetectionSet:
        """Detects bright regions only when their effective size at 640px >= 12px."""
        ch, cw = crop.shape[:2]
        scale = min(640.0 / ch, 640.0 / cw)
        mask = crop[:, :, 0] > 200
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            return DetectionSet.empty()

        # Simple connected-component extraction via numpy grid (zero cv2 needed)
        boxes: list[list[float]] = []
        scores: list[float] = []
        classes: list[int] = []
        visited = np.zeros_like(mask)
        for y, x in zip(ys.tolist(), xs.tolist()):
            if visited[y, x]:
                continue
            stack = [(y, x)]
            visited[y, x] = True
            min_x = max_x = x
            min_y = max_y = y
            while stack:
                cy, cx = stack.pop()
                min_x, max_x = min(min_x, cx), max(max_x, cx)
                min_y, max_y = min(min_y, cy), max(max_y, cy)
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < ch and 0 <= nx < cw and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
            w_eff = (max_x - min_x + 1) * scale
            h_eff = (max_y - min_y + 1) * scale
            if w_eff >= 12.0 and h_eff >= 12.0:
                boxes.append([float(min_x), float(min_y), float(max_x + 1), float(max_y + 1)])
                scores.append(0.9)
                classes.append(3)

        if not boxes:
            return DetectionSet.empty()
        return DetectionSet(
            boxes=np.asarray(boxes, dtype=np.float32),
            scores=np.asarray(scores, dtype=np.float32),
            class_ids=np.asarray(classes, dtype=np.int64),
        )

    # Full-frame misses all 3 targets (20px * 640/3840 = 3.3px < 12px)
    full_only = scale_aware_detector(img)
    assert len(full_only) == 0

    # SAHI recovers all 3 targets and merges duplicates cleanly to exact count=3
    tiler = SahiTiler(
        tile_size=(640, 640),
        overlap_ratio=0.20,
        postprocess_type="NMM",
        match_metric="ios",
        match_threshold=0.50,
    )
    sahi_out = tiler.predict(img, detector=scale_aware_detector)
    assert len(sahi_out) == 3

    for gt in gt_boxes:
        assert float(np.max(compute_iou(gt, sahi_out.boxes))) == pytest.approx(1.0)
