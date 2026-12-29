"""Zero-PyTorch ONNX Runtime inference engine for AeroEdge.

ZERO-PYTORCH GUARANTEE:
Depends strictly on stdlib, NumPy, OpenCV, ONNX Runtime, and internal zero-PyTorch
modules (``src.preprocess``, ``src.sahi_tiler``). Must never import ``torch``,
``torchvision``, or ``ultralytics``.

Supports all three exported AeroEdge models out of the box:
1. ``yolo26n_visdrone_fp32.onnx``     -> ``[1, 3, 640, 640]`` -> ``[1, 14, 8400]``
2. ``yolo26n_visdrone_960_fp32.onnx`` -> ``[1, 3, 960, 960]`` -> ``[1, 14, 18900]``
3. ``yolo26n_visdrone_int8*.onnx``    -> same ``[1, 14, A]`` layout (S8S8 QDQ)
4. ``yolo26n_obb_dota_fp32.onnx``     -> ``[1, 3, 640, 640]`` -> ``[1, 20, 8400]``
   (``[cx, cy, w, h, 15 DOTA class probs, angle_rad]``)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import onnxruntime as ort

from src.preprocess import (
    ClaheConfig,
    LetterboxMeta,
    PreprocessConfig,
    PreprocessPipeline,
    inverse_map_boxes,
    inverse_map_obb_boxes,
)
from src.sahi_tiler import (
    DetectionSet,
    SahiTiler,
    concatenate_detections,
    merge_detections,
    shift_boxes_to_global,
)

# ---------------------------------------------------------------------------
# Class vocabularies
# ---------------------------------------------------------------------------

VISDRONE_CLASSES: tuple[str, ...] = (
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
)

DOTA_OBB_CLASSES: tuple[str, ...] = (
    "plane",
    "ship",
    "storage tank",
    "baseball diamond",
    "tennis court",
    "basketball court",
    "ground track field",
    "harbor",
    "bridge",
    "large vehicle",
    "small vehicle",
    "helicopter",
    "roundabout",
    "soccer ball field",
    "swimming pool",
)

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StageTimings:
    """Honest stage-wise wall-clock latency breakdown (milliseconds)."""

    pre_ms: float
    inf_ms: float
    post_ms: float
    total_ms: float
    haze_score: float = 0.0
    clahe_alpha: float = 0.0


@dataclass(frozen=True)
class ObbDetectionSet:
    """Oriented bounding-box detection bundle in raw image coordinates."""

    boxes_xywhr: np.ndarray  # (N, 5) float32 [cx, cy, w, h, angle_rad]
    scores: np.ndarray       # (N,) float32
    class_ids: np.ndarray    # (N,) int64

    def __len__(self) -> int:
        return int(self.boxes_xywhr.shape[0])

    @classmethod
    def empty(cls) -> "ObbDetectionSet":
        return cls(
            boxes_xywhr=np.empty((0, 5), dtype=np.float32),
            scores=np.empty((0,), dtype=np.float32),
            class_ids=np.empty((0,), dtype=np.int64),
        )


@dataclass(frozen=True)
class InferenceOutput:
    """Complete single-frame or SAHI inference result with stage timings."""

    detections: DetectionSet | ObbDetectionSet
    timings: StageTimings
    meta: LetterboxMeta
    enhanced_bgr: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Decoding & NMS helpers (pure NumPy + OpenCV DNN C++ NMS)
# ---------------------------------------------------------------------------


def _xywh_to_xyxy(xywh: np.ndarray) -> np.ndarray:
    """Convert center-format ``(N, 4)`` ``[cx, cy, w, h]`` to ``[x1, y1, x2, y2]``."""
    out = np.empty_like(xywh, dtype=np.float32)
    half_w = xywh[:, 2] * 0.5
    half_h = xywh[:, 3] * 0.5
    out[:, 0] = xywh[:, 0] - half_w
    out[:, 1] = xywh[:, 1] - half_h
    out[:, 2] = xywh[:, 0] + half_w
    out[:, 3] = xywh[:, 1] + half_h
    return out


def _class_aware_nms_xyxy(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float,
    max_det: int,
    max_wh_offset: float = 7680.0,
) -> np.ndarray:
    """Fast single-pass class-aware NMS using OpenCV's C++ ``NMSBoxes``."""
    if boxes_xyxy.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    offsets = class_ids.astype(np.float32) * max_wh_offset
    x = boxes_xyxy[:, 0] + offsets
    y = boxes_xyxy[:, 1] + offsets
    w = np.maximum(0.0, boxes_xyxy[:, 2] - boxes_xyxy[:, 0])
    h = np.maximum(0.0, boxes_xyxy[:, 3] - boxes_xyxy[:, 1])

    bboxes_xywh = np.stack((x, y, w, h), axis=1).tolist()
    idxs = cv2.dnn.NMSBoxes(
        bboxes=bboxes_xywh,
        scores=scores.tolist(),
        score_threshold=0.0,
        nms_threshold=float(iou_threshold),
    )
    if idxs is None or len(idxs) == 0:
        return np.empty((0,), dtype=np.int64)

    keep = np.asarray(idxs, dtype=np.int64).reshape(-1)
    # Sort descending by confidence and cap at max_det
    keep = keep[np.argsort(-scores[keep], kind="mergesort")]
    if max_det > 0 and keep.shape[0] > max_det:
        keep = keep[:max_det]
    return keep


def _class_aware_nms_obb(
    boxes_xywhr: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float,
    max_det: int,
    max_wh_offset: float = 7680.0,
) -> np.ndarray:
    """Fast class-aware Rotated NMS using OpenCV's ``NMSBoxesRotated``."""
    if boxes_xywhr.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    offsets = class_ids.astype(np.float32) * max_wh_offset
    rotated_rects = [
        (
            (float(boxes_xywhr[i, 0] + offsets[i]), float(boxes_xywhr[i, 1] + offsets[i])),
            (float(max(1e-3, boxes_xywhr[i, 2])), float(max(1e-3, boxes_xywhr[i, 3]))),
            float(np.degrees(boxes_xywhr[i, 4])),
        )
        for i in range(boxes_xywhr.shape[0])
    ]
    idxs = cv2.dnn.NMSBoxesRotated(
        bboxes=rotated_rects,
        scores=scores.tolist(),
        score_threshold=0.0,
        nms_threshold=float(iou_threshold),
    )
    if idxs is None or len(idxs) == 0:
        return np.empty((0,), dtype=np.int64)

    keep = np.asarray(idxs, dtype=np.int64).reshape(-1)
    keep = keep[np.argsort(-scores[keep], kind="mergesort")]
    if max_det > 0 and keep.shape[0] > max_det:
        keep = keep[:max_det]
    return keep


def decode_standard_output(
    raw_output: np.ndarray,
    meta: LetterboxMeta,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    max_det: int = 600,
    pre_nms_topk: int = 3000,
    clip_boxes: bool = True,
) -> DetectionSet:
    """Decode raw ``(1, 4 + nc, A)`` detection tensor into raw-frame ``DetectionSet``."""
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] <= 4:
        raise ValueError(
            f"Expected raw detection output shape (1, 4+nc, A) or (4+nc, A), got {raw_output.shape}."
        )

    # Transpose (4 + nc, A) -> (A, 4 + nc)
    preds = arr.T
    boxes_xywh = preds[:, :4]
    cls_scores = preds[:, 4:]

    class_ids = np.argmax(cls_scores, axis=1).astype(np.int64)
    scores = cls_scores[np.arange(preds.shape[0]), class_ids]

    mask = scores >= float(conf_threshold)
    if not np.any(mask):
        return DetectionSet.empty()

    boxes_xywh = boxes_xywh[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]

    if pre_nms_topk > 0 and scores.shape[0] > pre_nms_topk:
        top_idx = np.argpartition(-scores, pre_nms_topk)[:pre_nms_topk]
        boxes_xywh = boxes_xywh[top_idx]
        scores = scores[top_idx]
        class_ids = class_ids[top_idx]

    boxes_xyxy = _xywh_to_xyxy(boxes_xywh)
    keep = _class_aware_nms_xyxy(
        boxes_xyxy, scores, class_ids, iou_threshold=iou_threshold, max_det=max_det
    )
    if keep.shape[0] == 0:
        return DetectionSet.empty()

    mapped_boxes = inverse_map_boxes(boxes_xyxy[keep], meta, clip=clip_boxes)
    return DetectionSet(
        boxes=mapped_boxes,
        scores=scores[keep].astype(np.float32),
        class_ids=class_ids[keep].astype(np.int64),
    )


def decode_obb_output(
    raw_output: np.ndarray,
    meta: LetterboxMeta,
    num_classes: int = 15,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    max_det: int = 600,
    pre_nms_topk: int = 3000,
) -> ObbDetectionSet:
    """Decode raw ``(1, 4 + nc + 1, A)`` OBB tensor into raw-frame ``ObbDetectionSet``."""
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    expected_c = 4 + int(num_classes) + 1
    if arr.ndim != 2 or arr.shape[0] != expected_c:
        raise ValueError(
            f"Expected OBB output with {expected_c} channels (4+{num_classes}+1), "
            f"got shape {raw_output.shape}."
        )

    preds = arr.T
    boxes_xywh = preds[:, :4]
    cls_scores = preds[:, 4 : 4 + num_classes]
    angles_rad = preds[:, 4 + num_classes]

    class_ids = np.argmax(cls_scores, axis=1).astype(np.int64)
    scores = cls_scores[np.arange(preds.shape[0]), class_ids]

    mask = scores >= float(conf_threshold)
    if not np.any(mask):
        return ObbDetectionSet.empty()

    boxes_xywh = boxes_xywh[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]
    angles_rad = angles_rad[mask]

    if pre_nms_topk > 0 and scores.shape[0] > pre_nms_topk:
        top_idx = np.argpartition(-scores, pre_nms_topk)[:pre_nms_topk]
        boxes_xywh = boxes_xywh[top_idx]
        scores = scores[top_idx]
        class_ids = class_ids[top_idx]
        angles_rad = angles_rad[top_idx]

    boxes_xywhr = np.concatenate(
        (boxes_xywh, angles_rad[:, np.newaxis]), axis=1
    ).astype(np.float32)

    keep = _class_aware_nms_obb(
        boxes_xywhr, scores, class_ids, iou_threshold=iou_threshold, max_det=max_det
    )
    if keep.shape[0] == 0:
        return ObbDetectionSet.empty()

    mapped = inverse_map_obb_boxes(boxes_xywhr[keep], meta)
    return ObbDetectionSet(
        boxes_xywhr=mapped,
        scores=scores[keep].astype(np.float32),
        class_ids=class_ids[keep].astype(np.int64),
    )


# ---------------------------------------------------------------------------
# Reusable ONNX Runtime detector
# ---------------------------------------------------------------------------


class OnnxDetector:
    """Zero-PyTorch ONNX Runtime detector supporting standard and OBB YOLO26 models."""

    def __init__(
        self,
        model_path: str | Path,
        task: str | None = None,
        num_classes: int | None = None,
        class_names: Sequence[str] | None = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_det: int = 600,
        pre_nms_topk: int = 3000,
        providers: Sequence[str] | None = None,
        intra_op_num_threads: int | None = None,
        clahe_config: ClaheConfig | None = None,
        pad_value: tuple[int, int, int] = (114, 114, 114),
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_num_threads is not None and intra_op_num_threads > 0:
            sess_opts.intra_op_num_threads = int(intra_op_num_threads)

        chosen_providers = list(providers) if providers is not None else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=sess_opts, providers=chosen_providers
        )

        inp = self.session.get_inputs()[0]
        out = self.session.get_outputs()[0]
        self.input_name: str = inp.name
        self.output_name: str = out.name
        self.input_shape = tuple(inp.shape)
        self.output_shape = tuple(out.shape)

        # Infer static H, W (fallback 640x640 if dynamic)
        in_h = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 640
        in_w = int(inp.shape[3]) if isinstance(inp.shape[3], int) else 640
        self.input_size: tuple[int, int] = (in_h, in_w)

        out_channels = int(out.shape[1]) if len(out.shape) >= 2 and isinstance(out.shape[1], int) else 14

        # Auto-infer task & class count from exported AeroEdge models when omitted
        if task is None:
            if "obb" in self.model_path.name.lower() or out_channels == 20:
                task = "obb"
            else:
                task = "detect"
        self.task = task.lower()
        if self.task not in ("detect", "obb"):
            raise ValueError(f"Unsupported task '{task}'. Use 'detect' or 'obb'.")

        if num_classes is None:
            self.num_classes = out_channels - 5 if self.task == "obb" else out_channels - 4
        else:
            self.num_classes = int(num_classes)

        if class_names is not None:
            self.class_names: tuple[str, ...] = tuple(class_names)
        elif self.task == "obb" and self.num_classes == len(DOTA_OBB_CLASSES):
            self.class_names = DOTA_OBB_CLASSES
        elif self.num_classes == len(VISDRONE_CLASSES):
            self.class_names = VISDRONE_CLASSES
        else:
            self.class_names = tuple(f"cls_{i}" for i in range(self.num_classes))

        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.max_det = int(max_det)
        self.pre_nms_topk = int(pre_nms_topk)

        prep_cfg = PreprocessConfig(
            input_size=self.input_size,
            pad_value=pad_value,
            allow_upscale=True,
            normalize=True,
            clahe=clahe_config if clahe_config is not None else ClaheConfig(),
        )
        self.pipeline = PreprocessPipeline(prep_cfg)

    def warmup(self, iterations: int = 25) -> None:
        """Execute dummy warm-up inferences to eliminate cold-start skew."""
        dummy = np.zeros((1, 3, self.input_size[0], self.input_size[1]), dtype=np.float32)
        for _ in range(max(0, int(iterations))):
            self.session.run([self.output_name], {self.input_name: dummy})

    def predict(
        self,
        bgr: np.ndarray,
        enable_clahe: bool | None = None,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
        return_enhanced: bool = False,
    ) -> InferenceOutput:
        """Run full ``pre -> inf -> post`` pipeline with honest stage timings."""
        conf = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        iou = self.iou_threshold if iou_threshold is None else float(iou_threshold)

        t0 = time.perf_counter()
        prep = self.pipeline(bgr, enable_clahe=enable_clahe)
        t1 = time.perf_counter()

        raw_out = self.session.run([self.output_name], {self.input_name: prep.blob})[0]
        t2 = time.perf_counter()

        if self.task == "obb":
            dets: DetectionSet | ObbDetectionSet = decode_obb_output(
                raw_out,
                meta=prep.meta,
                num_classes=self.num_classes,
                conf_threshold=conf,
                iou_threshold=iou,
                max_det=self.max_det,
                pre_nms_topk=self.pre_nms_topk,
            )
        else:
            dets = decode_standard_output(
                raw_out,
                meta=prep.meta,
                conf_threshold=conf,
                iou_threshold=iou,
                max_det=self.max_det,
                pre_nms_topk=self.pre_nms_topk,
            )
        t3 = time.perf_counter()

        pre_ms = (t1 - t0) * 1000.0
        inf_ms = (t2 - t1) * 1000.0
        post_ms = (t3 - t2) * 1000.0
        timings = StageTimings(
            pre_ms=pre_ms,
            inf_ms=inf_ms,
            post_ms=post_ms,
            total_ms=pre_ms + inf_ms + post_ms,
            haze_score=prep.haze_score,
            clahe_alpha=prep.clahe_alpha,
        )

        return InferenceOutput(
            detections=dets,
            timings=timings,
            meta=prep.meta,
            enhanced_bgr=prep.enhanced_bgr if return_enhanced else None,
        )

    def predict_sahi(
        self,
        bgr: np.ndarray,
        tiler: SahiTiler | None = None,
        enable_clahe: bool | None = None,
        conf_threshold: float | None = None,
        perform_standard_pred: bool | None = None,
    ) -> InferenceOutput:
        """Run overlapping-tile SAHI + NMM inference (``detect`` task only)."""
        if self.task != "detect":
            raise ValueError("predict_sahi currently supports standard 'detect' models only.")

        active_tiler = (
            tiler
            if tiler is not None
            else SahiTiler(tile_size=self.input_size, overlap_ratio=0.20)
        )
        h, w = int(bgr.shape[0]), int(bgr.shape[1])
        use_full = (
            active_tiler.perform_standard_pred
            if perform_standard_pred is None
            else bool(perform_standard_pred)
        )

        pre_sum = 0.0
        inf_sum = 0.0
        post_sum = 0.0
        haze_scores: list[float] = []
        alphas: list[float] = []
        collected: list[DetectionSet] = []

        t_slice_start = time.perf_counter()
        slices = active_tiler.slice(bgr, copy_tiles=False)
        pre_sum += (time.perf_counter() - t_slice_start) * 1000.0

        for tile in slices:
            out = self.predict(
                tile.image,
                enable_clahe=enable_clahe,
                conf_threshold=conf_threshold,
            )
            pre_sum += out.timings.pre_ms
            inf_sum += out.timings.inf_ms
            post_sum += out.timings.post_ms
            haze_scores.append(out.timings.haze_score)
            alphas.append(out.timings.clahe_alpha)

            det = out.detections
            assert isinstance(det, DetectionSet)
            if len(det) > 0:
                shifted = shift_boxes_to_global(det.boxes, tile.window, clip_shape=(h, w))
                collected.append(
                    DetectionSet(boxes=shifted, scores=det.scores, class_ids=det.class_ids)
                )

        if use_full and len(slices) > 1:
            full_out = self.predict(
                bgr, enable_clahe=enable_clahe, conf_threshold=conf_threshold
            )
            pre_sum += full_out.timings.pre_ms
            inf_sum += full_out.timings.inf_ms
            post_sum += full_out.timings.post_ms
            haze_scores.append(full_out.timings.haze_score)
            alphas.append(full_out.timings.clahe_alpha)
            assert isinstance(full_out.detections, DetectionSet)
            if len(full_out.detections) > 0:
                collected.append(full_out.detections)

        t_merge_start = time.perf_counter()
        merged = merge_detections(
            concatenate_detections(collected),
            postprocess_type=active_tiler.postprocess_type,
            match_metric=active_tiler.match_metric,
            match_threshold=active_tiler.match_threshold,
            class_agnostic=active_tiler.class_agnostic,
            merge_strategy=active_tiler.merge_strategy,
        )
        # Enforce the same per-image max_det cap as predict() so SAHI outputs
        # match pycocotools evaluation limits cleanly.
        if self.max_det > 0 and len(merged) > self.max_det:
            top_idx = np.argsort(-merged.scores, kind="mergesort")[: self.max_det]
            merged = DetectionSet(
                boxes=merged.boxes[top_idx],
                scores=merged.scores[top_idx],
                class_ids=merged.class_ids[top_idx],
            )
        post_sum += (time.perf_counter() - t_merge_start) * 1000.0

        meta = LetterboxMeta(
            orig_h=h,
            orig_w=w,
            target_h=self.input_size[0],
            target_w=self.input_size[1],
            new_h=h,
            new_w=w,
            scale=1.0,
            scale_x=1.0,
            scale_y=1.0,
            pad_x=0,
            pad_y=0,
            pad_right=0,
            pad_bottom=0,
        )
        timings = StageTimings(
            pre_ms=pre_sum,
            inf_ms=inf_sum,
            post_ms=post_sum,
            total_ms=pre_sum + inf_sum + post_sum,
            haze_score=float(np.mean(haze_scores)) if haze_scores else 0.0,
            clahe_alpha=float(np.mean(alphas)) if alphas else 0.0,
        )
        return InferenceOutput(detections=merged, timings=timings, meta=meta)
