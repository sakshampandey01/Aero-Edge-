"""SAHI-style overlapping tile slicer and Non-Maximum Merging (NMM).

ZERO-PYTORCH GUARANTEE:
Depends strictly on the Python standard library and NumPy. Must never import
``torch``, ``torchvision``, or ``ultralytics``.

Provides:
1. Overlapping tile window generation covering arbitrary high-resolution frames
   with exact edge-aligned clamping (no empty border waste, full coverage).
2. ``slice_image()`` returning tile views/copies paired with global ``(x0, y0)``
   offsets.
3. Global box projection from local tile coordinates back into raw image space.
4. Intersection-over-Union (IoU) and Intersection-over-Smaller (IoS) matrices.
5. **Non-Maximum Merging (NMM)** (primary SAHI merger — fuses clipped or split
   detections across overlapping tile seams) and standard greedy **NMS**.
6. ``SahiTiler.predict()`` orchestrator accepting any zero-PyTorch detector
   callable ``detector(tile_bgr) -> (boxes_xyxy, scores, class_ids)`` with
   optional full-frame pass fused into the merge step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TileWindow:
    """Pixel bounds of a single tile inside the source image."""

    index: int
    row: int
    col: int
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1


@dataclass(frozen=True)
class TileSlice:
    """Extracted tile image array paired with its source window."""

    window: TileWindow
    image: np.ndarray


@dataclass(frozen=True)
class DetectionSet:
    """Standardized axis-aligned detection bundle in global image space."""

    boxes: np.ndarray      # (N, 4) float32 [x1, y1, x2, y2]
    scores: np.ndarray     # (N,) float32
    class_ids: np.ndarray  # (N,) int64

    def __len__(self) -> int:
        return int(self.boxes.shape[0])

    @classmethod
    def empty(cls) -> "DetectionSet":
        return cls(
            boxes=np.empty((0, 4), dtype=np.float32),
            scores=np.empty((0,), dtype=np.float32),
            class_ids=np.empty((0,), dtype=np.int64),
        )


class DetectorFn(Protocol):
    """Callable signature plugged into ``SahiTiler.predict``."""

    def __call__(self, image: np.ndarray) -> DetectionSet | tuple[np.ndarray, np.ndarray, np.ndarray]:
        ...


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _normalize_detection_output(
    output: DetectionSet | tuple[np.ndarray, np.ndarray, np.ndarray],
) -> DetectionSet:
    if isinstance(output, DetectionSet):
        boxes, scores, class_ids = output.boxes, output.scores, output.class_ids
    else:
        boxes, scores, class_ids = output

    boxes_arr = np.asarray(boxes, dtype=np.float32)
    scores_arr = np.asarray(scores, dtype=np.float32).reshape(-1)
    class_arr = np.asarray(class_ids, dtype=np.int64).reshape(-1)

    if boxes_arr.size == 0:
        return DetectionSet.empty()
    if boxes_arr.ndim != 2 or boxes_arr.shape[1] != 4:
        raise ValueError(f"Expected boxes shape (N, 4), got {boxes_arr.shape}.")
    n = boxes_arr.shape[0]
    if scores_arr.shape[0] != n or class_arr.shape[0] != n:
        raise ValueError(
            f"Mismatched detection counts: boxes={n}, "
            f"scores={scores_arr.shape[0]}, class_ids={class_arr.shape[0]}."
        )
    return DetectionSet(boxes=boxes_arr, scores=scores_arr, class_ids=class_arr)


def _compute_axis_starts(length: int, tile_dim: int, overlap_ratio: float) -> list[int]:
    """Compute sorted tile start coordinates covering ``[0, length]``."""
    if length <= tile_dim:
        return [0]

    step = max(1, int(round(tile_dim * (1.0 - overlap_ratio))))
    starts: list[int] = []
    pos = 0
    last_valid = length - tile_dim

    while pos < last_valid:
        starts.append(pos)
        pos += step

    if not starts or starts[-1] != last_valid:
        starts.append(last_valid)
    return starts


# ---------------------------------------------------------------------------
# Tile grid generation & slicing
# ---------------------------------------------------------------------------


def compute_tile_windows(
    image_height: int,
    image_width: int,
    tile_size: tuple[int, int] = (640, 640),
    overlap_ratio: float = 0.20,
) -> list[TileWindow]:
    """Generate overlapping ``TileWindow`` coordinates covering the full image.

    Edge tiles shift inward so they retain full ``tile_size`` dimensions
    whenever the source image is at least as large as the tile.
    """
    if image_height <= 0 or image_width <= 0:
        raise ValueError(
            f"Image dimensions must be positive, got ({image_height}, {image_width})."
        )
    tile_h, tile_w = int(tile_size[0]), int(tile_size[1])
    if tile_h <= 0 or tile_w <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}.")
    if not (0.0 <= overlap_ratio < 1.0):
        raise ValueError(f"overlap_ratio must be in [0.0, 1.0), got {overlap_ratio}.")

    y_starts = _compute_axis_starts(image_height, tile_h, overlap_ratio)
    x_starts = _compute_axis_starts(image_width, tile_w, overlap_ratio)

    windows: list[TileWindow] = []
    idx = 0
    for row, y1 in enumerate(y_starts):
        y2 = min(y1 + tile_h, image_height)
        for col, x1 in enumerate(x_starts):
            x2 = min(x1 + tile_w, image_width)
            windows.append(
                TileWindow(index=idx, row=row, col=col, x1=x1, y1=y1, x2=x2, y2=y2)
            )
            idx += 1
    return windows


def slice_image(
    image: np.ndarray,
    tile_size: tuple[int, int] = (640, 640),
    overlap_ratio: float = 0.20,
    copy_tiles: bool = False,
) -> list[TileSlice]:
    """Slice a 2D/3D NumPy image into overlapping tiles with global offsets."""
    if not isinstance(image, np.ndarray) or image.ndim < 2:
        raise ValueError("Expected image as a NumPy array with at least 2 dimensions.")

    h, w = int(image.shape[0]), int(image.shape[1])
    windows = compute_tile_windows(h, w, tile_size=tile_size, overlap_ratio=overlap_ratio)

    slices: list[TileSlice] = []
    for win in windows:
        crop = image[win.y1 : win.y2, win.x1 : win.x2]
        if copy_tiles:
            crop = crop.copy()
        slices.append(TileSlice(window=win, image=crop))
    return slices


def shift_boxes_to_global(
    boxes_xyxy: np.ndarray,
    window: TileWindow,
    clip_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Translate local tile ``xyxy`` boxes to global image coordinates."""
    arr = np.asarray(boxes_xyxy, dtype=np.float32)
    if arr.size == 0:
        return np.empty((0, 4), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"Expected boxes shape (N, 4), got {arr.shape}.")

    shifted = arr.copy()
    shifted[:, [0, 2]] += float(window.x1)
    shifted[:, [1, 3]] += float(window.y1)

    if clip_shape is not None:
        img_h, img_w = int(clip_shape[0]), int(clip_shape[1])
        shifted[:, [0, 2]] = np.clip(shifted[:, [0, 2]], 0.0, float(img_w))
        shifted[:, [1, 3]] = np.clip(shifted[:, [1, 3]], 0.0, float(img_h))

    return shifted


# ---------------------------------------------------------------------------
# Overlap metrics: IoU & IoS (Intersection-over-Smaller)
# ---------------------------------------------------------------------------


def _box_areas(boxes: np.ndarray) -> np.ndarray:
    widths = np.maximum(0.0, boxes[:, 2] - boxes[:, 0])
    heights = np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return widths * heights


def _pairwise_overlap(
    box: np.ndarray,
    others: np.ndarray,
    metric: str = "ios",
) -> np.ndarray:
    """Compute IoU or IoS between one ``(4,)`` box and ``(M, 4)`` boxes."""
    if others.shape[0] == 0:
        return np.empty((0,), dtype=np.float32)

    ix1 = np.maximum(box[0], others[:, 0])
    iy1 = np.maximum(box[1], others[:, 1])
    ix2 = np.minimum(box[2], others[:, 2])
    iy2 = np.minimum(box[3], others[:, 3])

    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = float(max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]))
    area_b = _box_areas(others)

    if metric == "iou":
        denom = np.maximum(area_a + area_b - inter, 1e-9)
    elif metric == "ios":
        denom = np.maximum(np.minimum(area_a, area_b), 1e-9)
    else:
        raise ValueError(f"Unsupported metric '{metric}'. Use 'iou' or 'ios'.")

    return (inter / denom).astype(np.float32)


def compute_iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Compute Intersection-over-Union between ``box`` and ``others``."""
    return _pairwise_overlap(box, others, metric="iou")


def compute_ios(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Compute Intersection-over-Smaller between ``box`` and ``others``."""
    return _pairwise_overlap(box, others, metric="ios")


# ---------------------------------------------------------------------------
# Non-Maximum Merging (NMM) & standard greedy NMS
# ---------------------------------------------------------------------------


def _nmm_single_class(
    boxes: np.ndarray,
    scores: np.ndarray,
    match_threshold: float,
    match_metric: str,
    merge_strategy: str = "union",
) -> tuple[np.ndarray, np.ndarray]:
    """Run Non-Maximum Merging on single-class detections.

    ``merge_strategy="union"`` (canonical SAHI NMM) merges overlapping/clipped
    tile-seam fragments into their enclosing box so split objects are recovered
    whole. ``merge_strategy="weighted"`` computes a score-weighted average.
    """
    order = np.argsort(-scores, kind="mergesort")
    boxes_sorted = boxes[order].astype(np.float64)
    scores_sorted = scores[order].astype(np.float64)

    keep_boxes: list[np.ndarray] = []
    keep_scores: list[float] = []
    suppressed = np.zeros(len(order), dtype=bool)

    for i in range(len(order)):
        if suppressed[i]:
            continue

        seed_box = boxes_sorted[i]
        active_indices = np.flatnonzero(~suppressed[i + 1 :]) + (i + 1)

        if active_indices.size > 0:
            overlaps = _pairwise_overlap(
                seed_box, boxes_sorted[active_indices], metric=match_metric
            )
            matched = active_indices[overlaps >= match_threshold]
        else:
            matched = np.empty((0,), dtype=np.int64)

        cluster = np.concatenate(([i], matched))
        suppressed[cluster] = True

        cluster_boxes = boxes_sorted[cluster]
        cluster_scores = scores_sorted[cluster]

        if merge_strategy == "union":
            merged_box = np.array(
                [
                    np.min(cluster_boxes[:, 0]),
                    np.min(cluster_boxes[:, 1]),
                    np.max(cluster_boxes[:, 2]),
                    np.max(cluster_boxes[:, 3]),
                ],
                dtype=np.float64,
            )
        elif merge_strategy == "weighted":
            weight_sum = float(np.sum(cluster_scores))
            if weight_sum > 1e-12:
                merged_box = (
                    np.sum(cluster_boxes * cluster_scores[:, np.newaxis], axis=0)
                    / weight_sum
                )
            else:
                merged_box = seed_box
        else:
            raise ValueError(
                f"Unsupported merge_strategy '{merge_strategy}'. Use 'union' or 'weighted'."
            )

        merged_score = float(np.max(cluster_scores))
        keep_boxes.append(merged_box.astype(np.float32))
        keep_scores.append(merged_score)

    return np.stack(keep_boxes, axis=0), np.asarray(keep_scores, dtype=np.float32)


def _nms_single_class(
    boxes: np.ndarray,
    scores: np.ndarray,
    match_threshold: float,
    match_metric: str,
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-scores, kind="mergesort")
    boxes_sorted = boxes[order]
    scores_sorted = scores[order]

    keep_indices: list[int] = []
    suppressed = np.zeros(len(order), dtype=bool)

    for i in range(len(order)):
        if suppressed[i]:
            continue
        keep_indices.append(i)
        active = np.flatnonzero(~suppressed[i + 1 :]) + (i + 1)
        if active.size == 0:
            break
        overlaps = _pairwise_overlap(
            boxes_sorted[i], boxes_sorted[active], metric=match_metric
        )
        suppressed[active[overlaps >= match_threshold]] = True

    idx = np.asarray(keep_indices, dtype=np.int64)
    return boxes_sorted[idx].astype(np.float32), scores_sorted[idx].astype(np.float32)


def merge_detections(
    detections: DetectionSet,
    postprocess_type: str = "NMM",
    match_metric: str = "ios",
    match_threshold: float = 0.50,
    class_agnostic: bool = False,
    merge_strategy: str = "union",
) -> DetectionSet:
    """Merge overlapping tile detections using ``NMM`` (default) or ``NMS``.

    Args:
        detections: Combined global-space ``DetectionSet`` across slices.
        postprocess_type: ``"NMM"`` (Non-Maximum Merging) or ``"NMS"``.
        match_metric: ``"ios"`` (Intersection-over-Smaller, ideal for clipped
            boxes across tile seams) or ``"iou"``.
        match_threshold: Overlap threshold in ``(0, 1]`` for merging/suppressing.
        class_agnostic: If True, merges boxes regardless of class label.
        merge_strategy: ``"union"`` (default SAHI NMM) or ``"weighted"``.
    """
    if len(detections) == 0:
        return DetectionSet.empty()

    mode = postprocess_type.upper()
    if mode not in ("NMM", "NMS"):
        raise ValueError(f"Unsupported postprocess_type '{postprocess_type}'. Use 'NMM' or 'NMS'.")
    metric = match_metric.lower()
    if metric not in ("ios", "iou"):
        raise ValueError(f"Unsupported match_metric '{match_metric}'. Use 'ios' or 'iou'.")
    if not (0.0 < match_threshold <= 1.0):
        raise ValueError(f"match_threshold must be in (0, 1], got {match_threshold}.")

    if mode == "NMM":
        fn = lambda b, s, t, m: _nmm_single_class(b, s, t, m, merge_strategy=merge_strategy)
    else:
        fn = _nms_single_class

    if class_agnostic:
        out_boxes, out_scores = fn(
            detections.boxes, detections.scores, match_threshold, metric
        )
        # Recover representative class from highest-scoring matching box
        out_classes = np.empty(out_boxes.shape[0], dtype=np.int64)
        for i, b in enumerate(out_boxes):
            ious = _pairwise_overlap(b, detections.boxes, metric="iou")
            best = int(np.argmax(ious * detections.scores))
            out_classes[i] = int(detections.class_ids[best])
        return DetectionSet(boxes=out_boxes, scores=out_scores, class_ids=out_classes)

    merged_boxes: list[np.ndarray] = []
    merged_scores: list[np.ndarray] = []
    merged_classes: list[np.ndarray] = []

    for cls_id in np.unique(detections.class_ids):
        mask = detections.class_ids == cls_id
        b_out, s_out = fn(
            detections.boxes[mask], detections.scores[mask], match_threshold, metric
        )
        merged_boxes.append(b_out)
        merged_scores.append(s_out)
        merged_classes.append(np.full(b_out.shape[0], int(cls_id), dtype=np.int64))

    boxes_all = np.concatenate(merged_boxes, axis=0)
    scores_all = np.concatenate(merged_scores, axis=0)
    classes_all = np.concatenate(merged_classes, axis=0)

    sort_idx = np.argsort(-scores_all, kind="mergesort")
    return DetectionSet(
        boxes=boxes_all[sort_idx],
        scores=scores_all[sort_idx],
        class_ids=classes_all[sort_idx],
    )


def concatenate_detections(sets: Sequence[DetectionSet]) -> DetectionSet:
    """Concatenate multiple global-space ``DetectionSet`` objects."""
    non_empty = [s for s in sets if len(s) > 0]
    if not non_empty:
        return DetectionSet.empty()
    return DetectionSet(
        boxes=np.concatenate([s.boxes for s in non_empty], axis=0),
        scores=np.concatenate([s.scores for s in non_empty], axis=0),
        class_ids=np.concatenate([s.class_ids for s in non_empty], axis=0),
    )


# ---------------------------------------------------------------------------
# High-level SAHI orchestrator
# ---------------------------------------------------------------------------


class SahiTiler:
    """Reusable SAHI overlapping tile inference & merging runner."""

    def __init__(
        self,
        tile_size: tuple[int, int] = (640, 640),
        overlap_ratio: float = 0.20,
        postprocess_type: str = "NMM",
        match_metric: str = "ios",
        match_threshold: float = 0.50,
        class_agnostic: bool = False,
        perform_standard_pred: bool = True,
        merge_strategy: str = "union",
    ) -> None:
        self.tile_size = (int(tile_size[0]), int(tile_size[1]))
        self.overlap_ratio = float(overlap_ratio)
        self.postprocess_type = postprocess_type
        self.match_metric = match_metric
        self.match_threshold = float(match_threshold)
        self.class_agnostic = bool(class_agnostic)
        self.perform_standard_pred = bool(perform_standard_pred)
        self.merge_strategy = merge_strategy

    def slice(self, image: np.ndarray, copy_tiles: bool = False) -> list[TileSlice]:
        return slice_image(
            image,
            tile_size=self.tile_size,
            overlap_ratio=self.overlap_ratio,
            copy_tiles=copy_tiles,
        )

    def predict(
        self,
        image: np.ndarray,
        detector: DetectorFn,
        perform_standard_pred: bool | None = None,
    ) -> DetectionSet:
        """Run tiled inference (plus optional full-frame pass) and merge results."""
        if not isinstance(image, np.ndarray) or image.ndim < 2:
            raise ValueError("Expected image as a NumPy array with at least 2 dimensions.")

        h, w = int(image.shape[0]), int(image.shape[1])
        use_full = (
            self.perform_standard_pred
            if perform_standard_pred is None
            else bool(perform_standard_pred)
        )

        collected: list[DetectionSet] = []
        slices = self.slice(image, copy_tiles=False)

        for tile in slices:
            det = _normalize_detection_output(detector(tile.image))
            if len(det) > 0:
                global_boxes = shift_boxes_to_global(
                    det.boxes, tile.window, clip_shape=(h, w)
                )
                collected.append(
                    DetectionSet(
                        boxes=global_boxes,
                        scores=det.scores,
                        class_ids=det.class_ids,
                    )
                )

        # Skip redundant full-frame pass if image already fits inside a single tile
        if use_full and len(slices) > 1:
            full_det = _normalize_detection_output(detector(image))
            if len(full_det) > 0:
                collected.append(full_det)

        combined = concatenate_detections(collected)
        return merge_detections(
            combined,
            postprocess_type=self.postprocess_type,
            match_metric=self.match_metric,
            match_threshold=self.match_threshold,
            class_agnostic=self.class_agnostic,
            merge_strategy=self.merge_strategy,
        )
