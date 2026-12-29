"""Reproducible zero-PyTorch benchmarking & pycocotools audit suite for AeroEdge.

Enforces Phase 1 honesty & evaluation standards:
1. Evaluates on **all 548** VisDrone2019-DET ``val`` images by default (no hidden
   60/80-image subsets anywhere; every result records ``num_images``).
2. Headline mAP uses ``conf=0.001`` (explicitly logs ``conf_threshold``,
   ``iou_threshold`` [NMS IoU], ``max_det``, and ``pre_nms_topk``).
3. Parses VisDrone ignored regions (``cat == 0``, ``cat == 11``, ``score == 0``)
   and reports **both** ``with_ignored_regions`` and ``without_ignored_regions``
   (explicitly noting that ``without_ignored_regions`` matches Ultralytics YOLO
   label conversion, which drops ``cat 0`` and ``cat 11``).
4. Matches ``pycocotools``' IoU-threshold-dependent crowd/ignore rule: at each
   IoU threshold ``t``, an unmatched detection whose ``IoF = inter / pred_area >= t``
   with any ignored region is excluded from both TP and FP.
5. Cross-checks against ``pycocotools.cocoeval.COCOeval`` with ``maxDets=[1,100,600]``,
   reading ``mAP@0.5:0.95``, ``mAP@0.5``, and ``AR_small`` directly from
   ``eval['precision']`` / ``eval['recall']`` at ``maxDets=600`` (NOT
   ``summarize()``, which defaults to ``maxDets=100``).
6. Mandatory 25 warm-up inferences and honest stage-wise latency breakdown
   (``T_pre``, ``T_inf``, ``T_post``, ``T_total``).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import io
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.engine_onnx import OnnxDetector, VISDRONE_CLASSES
from src.preprocess import ClaheConfig, apply_degradation
from src.sahi_tiler import DetectionSet, SahiTiler

# ---------------------------------------------------------------------------
# Constants & data structures
# ---------------------------------------------------------------------------

IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10, dtype=np.float32)
SMALL_AREA_PX = 32.0 * 32.0


@dataclass(frozen=True)
class GroundTruthSample:
    """Single validation image paired with raw VisDrone valid & ignored boxes."""

    image_path: Path
    boxes: np.ndarray            # (M, 4) float32 [x1, y1, x2, y2] (cat 1..10, score > 0)
    class_ids: np.ndarray        # (M,) int64 in [0, 9]
    ignored_boxes: np.ndarray = field(
        default_factory=lambda: np.empty((0, 4), dtype=np.float32)
    )                            # (K, 4) float32 (cat==0, cat==11, or score==0)
    width: int = 0
    height: int = 0


def load_visdrone_val_samples(
    val_dir: Path,
    max_images: int = 0,
) -> list[GroundTruthSample]:
    """Load raw VisDrone2019-DET ``val`` images, valid GT, and ignored regions."""
    img_dir = val_dir / "images"
    ann_dir = val_dir / "annotations"
    if not img_dir.exists() or not ann_dir.exists():
        raise FileNotFoundError(
            f"Expected raw VisDrone val layout under {val_dir} "
            "(with images/ and annotations/ subdirectories)."
        )

    ann_files = sorted(ann_dir.glob("*.txt"))
    samples: list[GroundTruthSample] = []

    for ann_path in ann_files:
        img_path = img_dir / f"{ann_path.stem}.jpg"
        if not img_path.exists():
            img_path = img_dir / f"{ann_path.stem}.png"
        if not img_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_h, img_w = int(img.shape[0]), int(img.shape[1])

        boxes: list[list[float]] = []
        cls_ids: list[int] = []
        ignored: list[list[float]] = []

        for line in ann_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",") if p.strip() != ""]
            if len(parts) < 8:
                continue
            x, y, w, h, score, cat = map(float, parts[:6])
            if w <= 0.0 or h <= 0.0:
                continue
            cat_i = int(cat)
            score_i = int(score)
            xyxy = [x, y, x + w, y + h]
            if cat_i == 0 or cat_i == 11 or (1 <= cat_i <= 10 and score_i == 0):
                ignored.append(xyxy)
            elif 1 <= cat_i <= 10:
                boxes.append(xyxy)
                cls_ids.append(cat_i - 1)

        samples.append(
            GroundTruthSample(
                image_path=img_path,
                boxes=np.asarray(boxes, dtype=np.float32)
                if boxes
                else np.empty((0, 4), dtype=np.float32),
                class_ids=np.asarray(cls_ids, dtype=np.int64)
                if cls_ids
                else np.empty((0,), dtype=np.int64),
                ignored_boxes=np.asarray(ignored, dtype=np.float32)
                if ignored
                else np.empty((0, 4), dtype=np.float32),
                width=img_w,
                height=img_h,
            )
        )
        if max_images > 0 and len(samples) >= max_images:
            break

    return samples


# ---------------------------------------------------------------------------
# Pure-NumPy evaluator (matched to pycocotools IoU-dependent crowd rule)
# ---------------------------------------------------------------------------


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Vectorized pairwise IoU matrix ``(N, M)`` between ``xyxy`` boxes."""
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)

    ix1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    iy1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    ix2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    iy2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    denom = np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)
    return (inter / denom).astype(np.float32)


def _iof_matrix(pred_boxes: np.ndarray, ignore_boxes: np.ndarray) -> np.ndarray:
    """Vectorized ``IoF = intersection / pred_area`` matrix ``(N, K)``."""
    if pred_boxes.shape[0] == 0 or ignore_boxes.shape[0] == 0:
        return np.zeros((pred_boxes.shape[0], ignore_boxes.shape[0]), dtype=np.float32)

    ix1 = np.maximum(pred_boxes[:, None, 0], ignore_boxes[None, :, 0])
    iy1 = np.maximum(pred_boxes[:, None, 1], ignore_boxes[None, :, 1])
    ix2 = np.minimum(pred_boxes[:, None, 2], ignore_boxes[None, :, 2])
    iy2 = np.minimum(pred_boxes[:, None, 3], ignore_boxes[None, :, 3])

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    pred_area = np.maximum(0.0, pred_boxes[:, 2] - pred_boxes[:, 0]) * np.maximum(
        0.0, pred_boxes[:, 3] - pred_boxes[:, 1]
    )
    return (inter / np.maximum(pred_area[:, None], 1e-9)).astype(np.float32)


def _compute_ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """COCO-style 101-point interpolated Average Precision."""
    if recalls.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    recall_points = np.linspace(0.0, 1.0, 101)
    q = np.zeros(101, dtype=np.float64)
    inds = np.searchsorted(mrec, recall_points, side="left")
    valid = inds < mpre.size
    q[valid] = mpre[inds[valid]]
    return float(np.mean(q))


def evaluate_predictions(
    samples: Sequence[GroundTruthSample],
    predictions: Sequence[DetectionSet],
    num_classes: int = len(VISDRONE_CLASSES),
    class_names: Sequence[str] = VISDRONE_CLASSES,
    ignore_regions: bool = True,
) -> dict[str, object]:
    """Fast per-image vectorized COCO-style evaluator matching ``pycocotools``.

    Uses exact IoU-threshold-dependent crowd/ignore rule: at IoU threshold ``t``,
    an unmatched detection whose ``IoF = inter / pred_area >= t`` against any
    ignored region is excluded from both TP and FP.
    """
    if len(samples) != len(predictions):
        raise ValueError("samples and predictions must have identical lengths.")

    num_t = len(IOU_THRESHOLDS)
    ap_matrix = np.full((num_classes, num_t), np.nan, dtype=np.float64)
    total_small_gt = 0
    matched_small_per_iou = np.zeros(num_t, dtype=np.int64)
    cls_small_gt = np.zeros(num_classes, dtype=np.int64)
    cls_matched_small_per_iou = np.zeros((num_classes, num_t), dtype=np.int64)

    for gt in samples:
        if gt.boxes.shape[0] > 0:
            areas = (gt.boxes[:, 2] - gt.boxes[:, 0]) * (gt.boxes[:, 3] - gt.boxes[:, 1])
            s_mask = areas < SMALL_AREA_PX
            total_small_gt += int(np.sum(s_mask))
            for c_val in gt.class_ids[s_mask]:
                ci = int(c_val)
                if 0 <= ci < num_classes:
                    cls_small_gt[ci] += 1

    # Accumulate per-class matched results across images (1 vectorized matrix/img/cls)
    cls_scores_list: list[list[np.ndarray]] = [[] for _ in range(num_classes)]
    cls_tp_list: list[list[np.ndarray]] = [[] for _ in range(num_classes)]
    cls_fp_list: list[list[np.ndarray]] = [[] for _ in range(num_classes)]
    cls_gt_count = np.zeros(num_classes, dtype=np.int64)

    for img_idx, (gt, pred) in enumerate(zip(samples, predictions)):
        has_gt = gt.boxes.shape[0] > 0
        has_pred = len(pred) > 0
        ign_boxes = gt.ignored_boxes if (ignore_regions and gt.ignored_boxes.shape[0] > 0) else None

        if not has_gt and not has_pred:
            continue

        # Precompute class-agnostic IoF once per image when ignored boxes exist
        pred_max_iof: np.ndarray | None = None
        if has_pred and ign_boxes is not None:
            pred_max_iof = np.max(_iof_matrix(pred.boxes, ign_boxes), axis=1)

        present_classes = set()
        if has_gt:
            present_classes.update(int(c) for c in np.unique(gt.class_ids))
        if has_pred:
            present_classes.update(int(c) for c in np.unique(pred.class_ids))

        for cls_id in present_classes:
            if not (0 <= cls_id < num_classes):
                continue

            g_mask = (gt.class_ids == cls_id) if has_gt else None
            g_boxes = gt.boxes[g_mask] if (g_mask is not None and np.any(g_mask)) else None
            n_gt = int(g_boxes.shape[0]) if g_boxes is not None else 0
            cls_gt_count[cls_id] += n_gt

            p_mask = (pred.class_ids == cls_id) if has_pred else None
            if p_mask is None or not np.any(p_mask):
                continue

            p_boxes = pred.boxes[p_mask]
            p_scores = pred.scores[p_mask]
            order = np.argsort(-p_scores, kind="mergesort")
            p_boxes = p_boxes[order]
            p_scores = p_scores[order]
            p_iof = pred_max_iof[p_mask][order] if pred_max_iof is not None else None
            n_p = int(p_boxes.shape[0])

            tp_mat = np.zeros((num_t, n_p), dtype=np.float64)
            fp_mat = np.zeros((num_t, n_p), dtype=np.float64)

            if g_boxes is not None:
                iou_mat = _iou_matrix(p_boxes, g_boxes)
                g_areas = (g_boxes[:, 2] - g_boxes[:, 0]) * (g_boxes[:, 3] - g_boxes[:, 1])
                g_small = g_areas < SMALL_AREA_PX
                for t_idx, thr in enumerate(IOU_THRESHOLDS):
                    thr_f = float(thr)
                    matched = np.zeros(n_gt, dtype=bool)
                    for i in range(n_p):
                        row = iou_mat[i]
                        # Pick best unmatched regular GT
                        best_j = -1
                        best_iou = thr_f
                        for j in range(n_gt):
                            if not matched[j] and row[j] >= best_iou:
                                best_iou = float(row[j])
                                best_j = j
                        if best_j >= 0:
                            matched[best_j] = True
                            tp_mat[t_idx, i] = 1.0
                            if g_small[best_j]:
                                matched_small_per_iou[t_idx] += 1
                                cls_matched_small_per_iou[cls_id, t_idx] += 1
                        elif p_iof is None or p_iof[i] < thr_f:
                            fp_mat[t_idx, i] = 1.0
            else:
                if p_iof is None:
                    fp_mat[:, :] = 1.0
                else:
                    for t_idx, thr in enumerate(IOU_THRESHOLDS):
                        fp_mat[t_idx, p_iof < float(thr)] = 1.0

            cls_scores_list[cls_id].append(p_scores)
            cls_tp_list[cls_id].append(tp_mat)
            cls_fp_list[cls_id].append(fp_mat)

    for cls_id in range(num_classes):
        n_gt = int(cls_gt_count[cls_id])
        if n_gt == 0:
            continue
        if not cls_scores_list[cls_id]:
            ap_matrix[cls_id, :] = 0.0
            continue

        all_scores = np.concatenate(cls_scores_list[cls_id], axis=0)
        all_tp = np.concatenate(cls_tp_list[cls_id], axis=1)  # (T, total_p)
        all_fp = np.concatenate(cls_fp_list[cls_id], axis=1)  # (T, total_p)
        sort_idx = np.argsort(-all_scores, kind="mergesort")
        all_tp = all_tp[:, sort_idx]
        all_fp = all_fp[:, sort_idx]

        for t_idx in range(num_t):
            tp_cum = np.cumsum(all_tp[t_idx])
            fp_cum = np.cumsum(all_fp[t_idx])
            recalls = tp_cum / float(n_gt)
            precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
            ap_matrix[cls_id, t_idx] = _compute_ap_101(recalls, precisions)

    valid_classes = ~np.isnan(ap_matrix[:, 0])
    map50 = float(np.mean(ap_matrix[valid_classes, 0])) if np.any(valid_classes) else 0.0
    map50_95 = (
        float(np.mean(ap_matrix[valid_classes, :])) if np.any(valid_classes) else 0.0
    )
    ar_small_micro = (
        float(np.mean(matched_small_per_iou / float(total_small_gt)))
        if total_small_gt > 0
        else 0.0
    )
    ar_small_50_micro = (
        float(matched_small_per_iou[0] / float(total_small_gt))
        if total_small_gt > 0
        else 0.0
    )

    valid_small_cls = cls_small_gt > 0
    if np.any(valid_small_cls):
        per_cls_recall = (
            cls_matched_small_per_iou[valid_small_cls, :]
            / cls_small_gt[valid_small_cls, np.newaxis].astype(np.float64)
        )
        ar_small_macro = float(np.mean(per_cls_recall))
        ar_small_50_macro = float(np.mean(per_cls_recall[:, 0]))
    else:
        ar_small_macro = 0.0
        ar_small_50_macro = 0.0

    per_class_ap50: dict[str, float] = {}
    per_class_ap50_95: dict[str, float] = {}
    for cls_id in range(num_classes):
        name = class_names[cls_id] if cls_id < len(class_names) else f"cls_{cls_id}"
        if not np.isnan(ap_matrix[cls_id, 0]):
            per_class_ap50[name] = round(float(ap_matrix[cls_id, 0]), 4)
            per_class_ap50_95[name] = round(float(np.mean(ap_matrix[cls_id, :])), 4)

    return {
        "num_images": len(samples),
        "ignore_regions": bool(ignore_regions),
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "ar_small": round(ar_small_micro, 4),
        "ar_small_micro": round(ar_small_micro, 4),
        "ar_small_macro": round(ar_small_macro, 4),
        "ar_small_50": round(ar_small_50_micro, 4),
        "ar_small_50_micro": round(ar_small_50_micro, 4),
        "ar_small_50_macro": round(ar_small_50_macro, 4),
        "total_small_gt": int(total_small_gt),
        "per_class_ap50": per_class_ap50,
        "per_class_ap50_95": per_class_ap50_95,
    }


# ---------------------------------------------------------------------------
# pycocotools independent cross-check (reads eval['precision'] at maxDets=600)
# ---------------------------------------------------------------------------


def evaluate_with_pycocotools(
    samples: Sequence[GroundTruthSample],
    predictions: Sequence[DetectionSet],
    num_classes: int = len(VISDRONE_CLASSES),
    class_names: Sequence[str] = VISDRONE_CLASSES,
    ignore_regions: bool = True,
    max_dets: tuple[int, int, int] = (1, 100, 600),
) -> dict[str, object]:
    """Cross-check detections using ``pycocotools.cocoeval.COCOeval``.

    Reads precision/recall arrays directly from ``coco_eval.eval`` at the
    explicit ``maxDets=600`` index (NOT ``summarize()``, which reads
    ``maxDets=100`` for ``AP@0.5:0.95`` even when 600 is in ``maxDets``).
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images = []
    annotations = []
    ann_id = 1
    for img_idx, gt in enumerate(samples):
        img_id = img_idx + 1
        images.append(
            {
                "id": img_id,
                "width": max(1, gt.width),
                "height": max(1, gt.height),
                "file_name": gt.image_path.name,
            }
        )
        for box, cls_id in zip(gt.boxes, gt.class_ids):
            x1, y1, x2, y2 = map(float, box)
            w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": int(cls_id),
                    "bbox": [x1, y1, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

        if ignore_regions and gt.ignored_boxes.shape[0] > 0:
            # Replicate class-agnostic VisDrone ignored regions across all 10 classes
            # because pycocotools checks iscrowd=1 only within matching category_id.
            for ibox in gt.ignored_boxes:
                x1, y1, x2, y2 = map(float, ibox)
                w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
                for c_id in range(num_classes):
                    annotations.append(
                        {
                            "id": ann_id,
                            "image_id": img_id,
                            "category_id": c_id,
                            "bbox": [x1, y1, w, h],
                            "area": w * h,
                            "iscrowd": 1,
                        }
                    )
                    ann_id += 1

    categories = [
        {"id": i, "name": class_names[i] if i < len(class_names) else f"cls_{i}"}
        for i in range(num_classes)
    ]

    coco_gt_dict = {"images": images, "annotations": annotations, "categories": categories}
    dts = []
    for img_idx, pred in enumerate(predictions):
        img_id = img_idx + 1
        for box, score, cls_id in zip(pred.boxes, pred.scores, pred.class_ids):
            x1, y1, x2, y2 = map(float, box)
            dts.append(
                {
                    "image_id": img_id,
                    "category_id": int(cls_id),
                    "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                    "score": float(score),
                }
            )

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = coco_gt_dict
        coco_gt.createIndex()

        if not dts:
            return {
                "num_images": len(samples),
                "ignore_regions": bool(ignore_regions),
                "map50_max600": 0.0,
                "map50_95_max600": 0.0,
                "ap_small_max600": 0.0,
                "ar_small_max600": 0.0,
                "map50_max100": 0.0,
                "map50_95_max100": 0.0,
            }

        coco_dt = coco_gt.loadRes(dts)
        coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
        coco_eval.params.maxDets = list(max_dets)
        coco_eval.evaluate()
        coco_eval.accumulate()

    prec = coco_eval.eval["precision"]  # [T, R, K, A, M]
    rec = coco_eval.eval["recall"]      # [T, K, A, M]

    def _safe_mean(arr: np.ndarray) -> float:
        valid = arr[arr > -1]
        return float(np.mean(valid)) if valid.size > 0 else 0.0

    md100 = list(max_dets).index(100)
    md600 = list(max_dets).index(600)
    a_all, a_small = 0, 1

    per_class_ap50_600: dict[str, float] = {}
    for k in range(num_classes):
        val = prec[0, :, k, a_all, md600]
        if np.any(val > -1):
            cname = class_names[k] if k < len(class_names) else f"cls_{k}"
            per_class_ap50_600[cname] = round(_safe_mean(val), 4)

    return {
        "num_images": len(samples),
        "ignore_regions": bool(ignore_regions),
        "max_dets_evaluated": list(max_dets),
        "map50_max600": round(_safe_mean(prec[0, :, :, a_all, md600]), 4),
        "map50_95_max600": round(_safe_mean(prec[:, :, :, a_all, md600]), 4),
        "ap_small_max600": round(_safe_mean(prec[:, :, :, a_small, md600]), 4),
        "ar_small_max600": round(_safe_mean(rec[:, :, a_small, md600]), 4),
        "map50_max100": round(_safe_mean(prec[0, :, :, a_all, md100]), 4),
        "map50_95_max100": round(_safe_mean(prec[:, :, :, a_all, md100]), 4),
        "per_class_ap50_max600": per_class_ap50_600,
    }


# ---------------------------------------------------------------------------
# Benchmark runners
# ---------------------------------------------------------------------------


def _summarize_timings(
    pre_ms: list[float],
    inf_ms: list[float],
    post_ms: list[float],
    total_ms: list[float],
) -> dict[str, float]:
    def _stats(vals: list[float]) -> tuple[float, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return float(np.percentile(arr, 50)), float(np.percentile(arr, 95))

    pre_p50, pre_p95 = _stats(pre_ms)
    inf_p50, inf_p95 = _stats(inf_ms)
    post_p50, post_p95 = _stats(post_ms)
    tot_p50, tot_p95 = _stats(total_ms)
    mean_tot = float(np.mean(total_ms))

    return {
        "pre_p50_ms": round(pre_p50, 2),
        "pre_p95_ms": round(pre_p95, 2),
        "inf_p50_ms": round(inf_p50, 2),
        "inf_p95_ms": round(inf_p95, 2),
        "post_p50_ms": round(post_p50, 2),
        "post_p95_ms": round(post_p95, 2),
        "total_p50_ms": round(tot_p50, 2),
        "total_p95_ms": round(tot_p95, 2),
        "fps_sustained": round(1000.0 / max(mean_tot, 1e-6), 2),
    }


def run_model_predictions(
    model_path: Path,
    samples: Sequence[GroundTruthSample],
    warmup_iters: int = 25,
    conf_threshold: float = 0.001,
    iou_threshold: float = 0.60,
    max_det: int = 600,
    pre_nms_topk: int = 30000,
    enable_clahe: bool = False,
    clahe_config: ClaheConfig | None = None,
    use_sahi: bool = False,
    sahi_tile_size: tuple[int, int] = (640, 640),
    sahi_overlap: float = 0.20,
    intra_op_num_threads: int | None = None,
) -> tuple[list[DetectionSet], dict[str, float], list[int]]:
    """Run inference over ``samples`` once and return detections + stage timings."""
    detector = OnnxDetector(
        model_path=model_path,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        max_det=max_det,
        pre_nms_topk=pre_nms_topk,
        clahe_config=clahe_config,
        intra_op_num_threads=intra_op_num_threads,
    )
    detector.warmup(warmup_iters)

    tiler = (
        SahiTiler(
            tile_size=sahi_tile_size,
            overlap_ratio=sahi_overlap,
            postprocess_type="NMM",
            match_metric="ios",
            match_threshold=0.50,
        )
        if use_sahi
        else None
    )

    preds: list[DetectionSet] = []
    pre_ms: list[float] = []
    inf_ms: list[float] = []
    post_ms: list[float] = []
    tot_ms: list[float] = []

    for i_idx, gt in enumerate(samples):
        bgr = cv2.imread(str(gt.image_path))
        if bgr is None:
            preds.append(DetectionSet.empty())
            continue
        out = (
            detector.predict_sahi(bgr, tiler=tiler, enable_clahe=enable_clahe)
            if use_sahi
            else detector.predict(bgr, enable_clahe=enable_clahe)
        )
        assert isinstance(out.detections, DetectionSet)
        preds.append(out.detections)
        pre_ms.append(out.timings.pre_ms)
        inf_ms.append(out.timings.inf_ms)
        post_ms.append(out.timings.post_ms)
        tot_ms.append(out.timings.total_ms)
        if (i_idx + 1) % 100 == 0 or (i_idx + 1) == len(samples):
            print(f"    ... {i_idx + 1}/{len(samples)} images", flush=True)

    input_size = list(detector.input_size)
    del detector
    gc.collect()
    return preds, _summarize_timings(pre_ms, inf_ms, post_ms, tot_ms), input_size


def benchmark_model(
    label: str,
    model_path: Path,
    samples: Sequence[GroundTruthSample],
    warmup_iters: int = 25,
    conf_threshold: float = 0.001,
    iou_threshold: float = 0.60,
    max_det: int = 600,
    pre_nms_topk: int = 30000,
    enable_clahe: bool = False,
    clahe_config: ClaheConfig | None = None,
    use_sahi: bool = False,
    sahi_tile_size: tuple[int, int] = (640, 640),
    sahi_overlap: float = 0.20,
    intra_op_num_threads: int | None = None,
    run_coco_crosscheck: bool = True,
) -> dict[str, object]:
    """Run warm-up, timed inference, custom eval (+/- ignored), and pycocotools check."""
    print(
        f"[bench] {label}: n={len(samples)}, conf={conf_threshold}, iou={iou_threshold}, "
        f"max_det={max_det}, pre_nms_topk={pre_nms_topk}, warmup={warmup_iters} ...",
        flush=True,
    )
    preds, lat, input_size = run_model_predictions(
        model_path=model_path,
        samples=samples,
        warmup_iters=warmup_iters,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        max_det=max_det,
        pre_nms_topk=pre_nms_topk,
        enable_clahe=enable_clahe,
        clahe_config=clahe_config,
        use_sahi=use_sahi,
        sahi_tile_size=sahi_tile_size,
        sahi_overlap=sahi_overlap,
        intra_op_num_threads=intra_op_num_threads,
    )

    acc_with_ign = evaluate_predictions(samples, preds, ignore_regions=True)
    acc_no_ign = evaluate_predictions(samples, preds, ignore_regions=False)
    print(
        f"    OURS done -> no_ign={acc_no_ign['map50']:.4f}/{acc_no_ign['map50_95']:.4f} | "
        f"with_ign={acc_with_ign['map50']:.4f}/{acc_with_ign['map50_95']:.4f} | "
        f"P50={lat['total_p50_ms']:.1f}ms | FPS={lat['fps_sustained']:.1f}",
        flush=True,
    )

    coco_with_ign: dict[str, object] = {}
    coco_no_ign: dict[str, object] = {}
    if run_coco_crosscheck and float(acc_no_ign["map50"]) > 0.01:
        print(f"    running pycocotools cross-check (maxDets=600) ...", flush=True)
        coco_no_ign = evaluate_with_pycocotools(samples, preds, ignore_regions=False)
        coco_with_ign = evaluate_with_pycocotools(samples, preds, ignore_regions=True)
        print(
            f"    COCO done -> no_ign={coco_no_ign['map50_max600']:.4f}/{coco_no_ign['map50_95_max600']:.4f} | "
            f"with_ign={coco_with_ign['map50_max600']:.4f}/{coco_with_ign['map50_95_max600']:.4f}",
            flush=True,
        )
    elif run_coco_crosscheck:
        skip_msg = {"skipped": True, "reason": "map50 <= 0.01 (model collapsed)"}
        coco_no_ign = dict(skip_msg)
        coco_with_ign = dict(skip_msg)

    size_mb = round(model_path.stat().st_size / (1024 * 1024), 3)
    stat = model_path.stat()

    result: dict[str, object] = {
        "label": label,
        "model_path": str(model_path),
        "model_size_bytes": int(stat.st_size),
        "model_mtime_ns": int(stat.st_mtime_ns),
        "input_size": input_size,
        "size_mb": size_mb,
        "num_images": len(samples),
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "max_det": max_det,
        "pre_nms_topk": pre_nms_topk,
        "use_sahi": use_sahi,
        "sahi_max_det_cap_applied": bool(use_sahi),
        "enable_clahe": enable_clahe,
        # Headline metrics (no ignored regions -> matches Ultralytics YOLO format)
        "map50": acc_no_ign["map50"],
        "map50_95": acc_no_ign["map50_95"],
        "ar_small": acc_no_ign["ar_small"],
        "ar_small_micro": acc_no_ign["ar_small_micro"],
        "ar_small_macro": acc_no_ign["ar_small_macro"],
        "ar_small_50": acc_no_ign["ar_small_50"],
        "total_small_gt": acc_no_ign["total_small_gt"],
        "without_ignored_regions": acc_no_ign,
        "with_ignored_regions": acc_with_ign,
        "pycocotools_without_ignored": coco_no_ign,
        "pycocotools_with_ignored": coco_with_ign,
        **lat,
    }
    coco_str = (
        f" | coco_no_ign={coco_no_ign.get('map50_max600'):.4f}/{coco_no_ign.get('map50_95_max600'):.4f}"
        f" | coco_ign={coco_with_ign.get('map50_max600'):.4f}/{coco_with_ign.get('map50_95_max600'):.4f}"
        if (run_coco_crosscheck and "map50_max600" in coco_no_ign and "map50_max600" in coco_with_ign)
        else ""
    )
    print(
        f"  -> no_ign={acc_no_ign['map50']:.4f}/{acc_no_ign['map50_95']:.4f} | "
        f"with_ign={acc_with_ign['map50']:.4f}/{acc_with_ign['map50_95']:.4f}"
        f"{coco_str} | P50={lat['total_p50_ms']:.1f}ms | FPS={lat['fps_sustained']:.1f}",
        flush=True,
    )
    return result


def benchmark_degradation_robustness(
    model_path: Path,
    samples: Sequence[GroundTruthSample],
    clahe_low_threshold: float = 0.48,
    conf_threshold: float = 0.001,
    iou_threshold: float = 0.60,
    max_det: int = 600,
    pre_nms_topk: int = 30000,
    intra_op_num_threads: int | None = None,
) -> dict[str, object]:
    """Compare clean vs. hazy/blur/noise mAP@0.5 retention +/- Adaptive CLAHE on ALL samples."""
    clahe_cfg = ClaheConfig(enabled=True, low_threshold=clahe_low_threshold, high_threshold=0.72)
    detector = OnnxDetector(
        model_path=model_path,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        max_det=max_det,
        pre_nms_topk=pre_nms_topk,
        clahe_config=clahe_cfg,
        intra_op_num_threads=intra_op_num_threads,
    )
    detector.warmup(25)

    scenarios = [
        ("Clean", dict(haze_severity=0.0, blur_kernel=0, noise_sigma=0.0)),
        ("Haze 0.25", dict(haze_severity=0.25, blur_kernel=0, noise_sigma=0.0)),
        ("Haze 0.45", dict(haze_severity=0.45, blur_kernel=0, noise_sigma=0.0)),
        ("Haze 0.65", dict(haze_severity=0.65, blur_kernel=0, noise_sigma=0.0)),
        ("Blur k=9", dict(haze_severity=0.0, blur_kernel=9, blur_angle=15.0, noise_sigma=0.0)),
        ("Noise σ=20", dict(haze_severity=0.0, blur_kernel=0, noise_sigma=20.0)),
    ]

    without_clahe: list[dict[str, object]] = []
    with_clahe: list[dict[str, object]] = []

    for name, deg_kwargs in scenarios:
        preds_off: list[DetectionSet] = []
        preds_on: list[DetectionSet] = []
        alphas: list[float] = []

        for idx, gt in enumerate(samples):
            bgr = cv2.imread(str(gt.image_path))
            if bgr is None:
                preds_off.append(DetectionSet.empty())
                preds_on.append(DetectionSet.empty())
                continue
            degraded = apply_degradation(bgr, seed=1000 + idx, **deg_kwargs)
            o_off = detector.predict(degraded, enable_clahe=False)
            o_on = detector.predict(degraded, enable_clahe=True)
            assert isinstance(o_off.detections, DetectionSet)
            assert isinstance(o_on.detections, DetectionSet)
            preds_off.append(o_off.detections)
            preds_on.append(o_on.detections)
            alphas.append(o_on.timings.clahe_alpha)

        m_off = evaluate_predictions(samples, preds_off, ignore_regions=False)
        m_on = evaluate_predictions(samples, preds_on, ignore_regions=False)
        m_off_ign = evaluate_predictions(samples, preds_off, ignore_regions=True)
        m_on_ign = evaluate_predictions(samples, preds_on, ignore_regions=True)
        without_clahe.append(
            {
                "scenario": name,
                "num_images": len(samples),
                "map50": m_off["map50"],
                "map50_95": m_off["map50_95"],
                "ar_small": m_off["ar_small"],
                "map50_with_ignored": m_off_ign["map50"],
                "map50_95_with_ignored": m_off_ign["map50_95"],
            }
        )
        with_clahe.append(
            {
                "scenario": name,
                "num_images": len(samples),
                "mean_clahe_alpha": round(float(np.mean(alphas)) if alphas else 0.0, 3),
                "map50": m_on["map50"],
                "map50_95": m_on["map50_95"],
                "ar_small": m_on["ar_small"],
                "map50_with_ignored": m_on_ign["map50"],
                "map50_95_with_ignored": m_on_ign["map50_95"],
            }
        )
        print(
            f"[robust n={len(samples)}] {name:10s} | Raw mAP50={m_off['map50']:.4f} | "
            f"+CLAHE mAP50={m_on['map50']:.4f} (α={np.mean(alphas):.2f})",
            flush=True,
        )

    del detector
    gc.collect()
    stat = model_path.stat()
    return {
        "model_path": str(model_path),
        "model_size_bytes": int(stat.st_size),
        "model_mtime_ns": int(stat.st_mtime_ns),
        "num_images": len(samples),
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "max_det": max_det,
        "pre_nms_topk": pre_nms_topk,
        "clahe_low_threshold": clahe_low_threshold,
        "without_clahe": without_clahe,
        "with_clahe": with_clahe,
    }


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------


def _plot_pareto(
    model_rows: list[dict[str, object]],
    pt_metrics: dict[str, dict[str, float]],
    num_images: int,
    out_path: Path,
) -> None:
    plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    for row in model_rows:
        is_int8 = "int8" in str(row["label"]).lower()
        color = "#dc2626" if is_int8 else "#2563eb"
        marker = "s" if is_int8 else "o"
        axes[0].scatter(float(row["total_p50_ms"]), float(row["map50"]), s=110, color=color, marker=marker, zorder=4)
        axes[0].annotate(str(row["label"]), (float(row["total_p50_ms"]), float(row["map50"])), xytext=(6, 5), textcoords="offset points", fontsize=7.5)
    axes[0].set_title(f"Latency vs. mAP@0.5 (n={num_images}, no ignored)", fontweight="bold")
    axes[0].set_xlabel("End-to-End P50 Latency (ms, lower = faster)")
    axes[0].set_ylabel("mAP@0.5 (conf=0.001)")

    for row in model_rows:
        is_int8 = "int8" in str(row["label"]).lower()
        color = "#dc2626" if is_int8 else "#0f766e"
        axes[1].scatter(float(row["size_mb"]), float(row["map50"]), s=110, color=color, zorder=4)
        axes[1].annotate(f"{row['label']}\n({row['size_mb']:.2f} MB)", (float(row["size_mb"]), float(row["map50"])), xytext=(6, -6), textcoords="offset points", fontsize=7.5)
    if "baseline_640" in pt_metrics:
        axes[1].axhline(float(pt_metrics["baseline_640"]["map50"]), color="#64748b", linestyle="--", linewidth=1.1, label=f"PyTorch 640 ref ({pt_metrics['baseline_640']['map50']:.3f})")
    if "highres" in pt_metrics:
        axes[1].axhline(float(pt_metrics["highres"]["map50"]), color="#334155", linestyle=":", linewidth=1.2, label=f"PyTorch 960 ref ({pt_metrics['highres']['map50']:.3f})")
    axes[1].set_title(f"Model Footprint vs. mAP@0.5 (n={num_images})", fontweight="bold")
    axes[1].set_xlabel("Model File Size (MB)")
    axes[1].set_ylabel("mAP@0.5 (conf=0.001)")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_latency_breakdown(model_rows: list[dict[str, object]], num_images: int, out_path: Path) -> None:
    labels = [str(r["label"]) for r in model_rows]
    pre = np.array([float(r["pre_p50_ms"]) for r in model_rows])
    inf = np.array([float(r["inf_p50_ms"]) for r in model_rows])
    post = np.array([float(r["post_p50_ms"]) for r in model_rows])
    p95 = np.array([float(r["total_p95_ms"]) for r in model_rows])

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.bar(x, pre, color="#f59e0b", label="T_pre (Letterbox + Blob)")
    ax.bar(x, inf, bottom=pre, color="#2563eb", label="T_inf (ONNX Runtime)")
    ax.bar(x, post, bottom=pre + inf, color="#10b981", label="T_post (Decode + NMS + InvMap)")
    ax.plot(x, p95, "ko--", linewidth=1.2, markersize=5, label="Total P95 (ms)")

    for i in range(len(labels)):
        tot = pre[i] + inf[i] + post[i]
        ax.text(i, max(tot, p95[i]) + 2.0, f"P50={tot:.1f}\nP95={p95[i]:.1f}", ha="center", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("Latency (ms)")
    ax.set_title(f"Stage-Wise CPU Latency Breakdown (n={num_images}, P50 Stack + P95)", fontweight="bold")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_sahi_comparison(full_row: dict[str, object], sahi_row: dict[str, object], num_images: int, out_path: Path) -> None:
    metrics = ["mAP@0.5", "mAP@0.5:0.95", "AR_small\n(<32×32)", "AR_small@0.5\n(<32×32)"]
    keys = ["map50", "map50_95", "ar_small", "ar_small_50"]
    full_vals = [float(full_row[k]) for k in keys]
    sahi_vals = [float(sahi_row[k]) for k in keys]

    x = np.arange(len(metrics))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    b1 = ax.bar(x - w / 2, full_vals, w, color="#64748b", label="Full-Frame 640×640")
    b2 = ax.bar(x + w / 2, sahi_vals, w, color="#0d9488", label="SAHI-NMM 640×640 (20% overlap)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Score")
    ax.set_title(f"Full-Frame vs. SAHI-NMM Tiling (n={num_images}, no ignored)", fontweight="bold")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_degradation_robustness(robustness: dict[str, object], out_path: Path) -> None:
    raw = robustness["without_clahe"]  # type: ignore[index]
    enh = robustness["with_clahe"]     # type: ignore[index]
    n_imgs = int(robustness["num_images"])  # type: ignore[arg-type]
    names = [str(r["scenario"]) for r in raw]
    raw_map = [float(r["map50"]) for r in raw]
    enh_map = [float(r["map50"]) for r in enh]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10.0, 4.6))
    ax.plot(x, raw_map, "o--", color="#64748b", linewidth=2.0, markersize=7, label="Without CLAHE")
    ax.plot(x, enh_map, "s-", color="#0284c7", linewidth=2.2, markersize=7, label="With Adaptive LAB CLAHE")
    for i in range(len(names)):
        delta = enh_map[i] - raw_map[i]
        ax.annotate(f"{delta:+.3f}", (x[i], max(raw_map[i], enh_map[i])), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color="#0369a1" if delta >= 0 else "#dc2626", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylabel("mAP@0.5 (conf=0.001)")
    ax.set_title(f"Degradation Robustness: Adaptive LAB CLAHE Ablation (n={n_imgs})", fontweight="bold")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def _save_json(path: Path, payload: dict[str, object]) -> None:
    """Atomically write JSON via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    data = json.dumps(payload, indent=2)
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _load_json_safe(path: Path) -> dict[str, object]:
    """Load existing summary JSON safely; return ``{}`` if missing or invalid."""
    if not path.exists():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except Exception as exc:
        print(f"[resume] Ignoring unreadable existing JSON ({path.name}): {exc}", flush=True)
        return {}


def _write_audit_json(
    path: Path,
    rows: Sequence[dict[str, object]],
    num_images: int,
    conf_threshold: float,
    iou_threshold: float,
    max_det: int,
    pre_nms_topk: int,
) -> None:
    """Atomically write custom-vs-pycocotools delta audit JSON."""
    audit_rows = []
    for row in rows:
        c_no = row["without_ignored_regions"]      # type: ignore[index]
        p_no = row["pycocotools_without_ignored"]  # type: ignore[index]
        c_ig = row["with_ignored_regions"]         # type: ignore[index]
        p_ig = row["pycocotools_with_ignored"]     # type: ignore[index]
        if "map50_max600" not in p_no or "map50_max600" not in p_ig:
            audit_rows.append(
                {
                    "label": row["label"],
                    "num_images": row["num_images"],
                    "skipped_reason": p_no.get("reason", "skipped"),
                }
            )
            continue
        d_50_no = round(float(c_no["map50"]) - float(p_no["map50_max600"]), 4)
        d_95_no = round(float(c_no["map50_95"]) - float(p_no["map50_95_max600"]), 4)
        d_50_ig = round(float(c_ig["map50"]) - float(p_ig["map50_max600"]), 4)
        d_95_ig = round(float(c_ig["map50_95"]) - float(p_ig["map50_95_max600"]), 4)
        audit_rows.append(
            {
                "label": row["label"],
                "num_images": row["num_images"],
                "delta_map50_no_ign": d_50_no,
                "delta_map50_95_no_ign": d_95_no,
                "delta_map50_with_ign": d_50_ig,
                "delta_map50_95_with_ign": d_95_ig,
                "ours_ar_small_micro": c_no.get("ar_small_micro", c_no.get("ar_small")),
                "ours_ar_small_macro": c_no.get("ar_small_macro"),
                "coco_ar_small_max600": p_no.get("ar_small_max600"),
                "gap_gt_0_005": any(abs(v) > 0.005 for v in (d_50_no, d_95_no, d_50_ig, d_95_ig)),
            }
        )

    audit = {
        "num_images": num_images,
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "max_det": max_det,
        "pre_nms_topk": pre_nms_topk,
        "ultralytics_comparable_setting": "without_ignored_regions",
        "ar_small_note": (
            "ar_small_micro pools small GTs (<32x32 px) across all classes; "
            "ar_small_macro averages recall per class (matches pycocotools macro convention)."
        ),
        "comparisons": audit_rows,
    }
    _save_json(path, audit)


def _model_row_matches(
    row: dict[str, object],
    model_path: Path,
    num_images: int,
    conf_threshold: float,
    iou_threshold: float,
    max_det: int,
    pre_nms_topk: int,
    use_sahi: bool = False,
    enable_clahe: bool = False,
) -> bool:
    """Return True only when saved row matches model file and every eval setting."""
    required_keys = (
        "without_ignored_regions",
        "with_ignored_regions",
        "pycocotools_without_ignored",
        "pycocotools_with_ignored",
    )
    if not all(k in row for k in required_keys):
        return False
    stat = model_path.stat()
    try:
        return (
            Path(str(row.get("model_path", ""))).resolve() == model_path.resolve()
            and int(row.get("model_size_bytes", -1)) == int(stat.st_size)
            and int(row.get("model_mtime_ns", -1)) == int(stat.st_mtime_ns)
            and int(row.get("num_images", -1)) == int(num_images)
            and float(row.get("conf_threshold", -1.0)) == float(conf_threshold)
            and float(row.get("iou_threshold", -1.0)) == float(iou_threshold)
            and int(row.get("max_det", -1)) == int(max_det)
            and int(row.get("pre_nms_topk", -1)) == int(pre_nms_topk)
            and bool(row.get("use_sahi", False)) == bool(use_sahi)
            and (not use_sahi or bool(row.get("sahi_max_det_cap_applied", False)))
            and bool(row.get("enable_clahe", False)) == bool(enable_clahe)
        )
    except Exception:
        return False


def _robust_matches(
    rob: object,
    model_path: Path,
    num_images: int,
    conf_threshold: float,
    iou_threshold: float,
    max_det: int,
    pre_nms_topk: int,
    clahe_low_threshold: float,
) -> bool:
    if not isinstance(rob, dict):
        return False
    wo = rob.get("without_clahe")
    wi = rob.get("with_clahe")
    if not (isinstance(wo, list) and isinstance(wi, list) and len(wo) == 6 and len(wi) == 6):
        return False
    stat = model_path.stat()
    try:
        return (
            Path(str(rob.get("model_path", ""))).resolve() == model_path.resolve()
            and int(rob.get("model_size_bytes", -1)) == int(stat.st_size)
            and int(rob.get("model_mtime_ns", -1)) == int(stat.st_mtime_ns)
            and int(rob.get("num_images", -1)) == int(num_images)
            and float(rob.get("conf_threshold", -1.0)) == float(conf_threshold)
            and float(rob.get("iou_threshold", -1.0)) == float(iou_threshold)
            and int(rob.get("max_det", -1)) == int(max_det)
            and int(rob.get("pre_nms_topk", -1)) == int(pre_nms_topk)
            and float(rob.get("clahe_low_threshold", -1.0)) == float(clahe_low_threshold)
        )
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="AeroEdge Full-Val Benchmark & Audit Suite")
    parser.add_argument("--val-dir", type=Path, default=Path("data/visdrone/VisDrone2019-DET-val"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--max-eval-images", type=int, default=0, help="0 = ALL val images (548).")
    parser.add_argument("--robust-images", type=int, default=0, help="0 = ALL loaded val images (548).")
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--conf", type=float, default=0.001, help="Headline AP confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.60, help="NMS IoU threshold.")
    parser.add_argument("--max-det", type=int, default=600)
    parser.add_argument("--pre-nms-topk", type=int, default=30000)
    parser.add_argument("--clahe-low-threshold", type=float, default=0.48)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="Reuse matching saved sections safely.")
    parser.add_argument("--skip-sahi", action="store_true")
    parser.add_argument("--skip-degradation", action="store_true")
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    samples = load_visdrone_val_samples(args.val_dir, max_images=args.max_eval_images)
    total_valid = sum(len(s.boxes) for s in samples)
    total_ignored = sum(len(s.ignored_boxes) for s in samples)
    print(f"[bench] Loaded {len(samples)} VisDrone val images (valid_gt={total_valid}, ignored_boxes={total_ignored})", flush=True)

    pt_metrics: dict[str, dict[str, float]] = {}
    manifest_path = args.models_dir / "export_manifest.json"
    if manifest_path.exists():
        pt_metrics = json.loads(manifest_path.read_text(encoding="utf-8")).get("pytorch_val_metrics", {})

    candidates = [
        ("FP32 640", args.models_dir / "yolo26n_visdrone_fp32.onnx"),
        ("FP32 960", args.models_dir / "yolo26n_visdrone_960_fp32.onnx"),
        ("INT8 MinMax", args.models_dir / "yolo26n_visdrone_int8_minmax.onnx"),
        ("INT8 Entropy", args.models_dir / "yolo26n_visdrone_int8_entropy.onnx"),
        ("INT8 Percentile", args.models_dir / "yolo26n_visdrone_int8_percentile.onnx"),
        ("INT8 Mixed (last-12)", args.models_dir / "yolo26n_visdrone_int8_mixed.onnx"),
    ]

    out_json = args.results_dir / "benchmark_summary.json"
    existing = _load_json_safe(out_json) if args.resume else {}
    existing_models_by_label: dict[str, dict[str, object]] = {
        str(r.get("label", "")): r
        for r in existing.get("models", [])  # type: ignore[union-attr]
        if isinstance(r, dict)
    }

    summary: dict[str, object] = {
        "num_images": len(samples),
        "total_valid_gt": total_valid,
        "total_ignored_boxes": total_ignored,
        "warmup_iters": args.warmup,
        "conf_threshold": args.conf,
        "iou_threshold": args.iou,
        "max_det": args.max_det,
        "pre_nms_topk": args.pre_nms_topk,
        "ultralytics_comparable_setting": "without_ignored_regions (Ultralytics YOLO conversion drops cat=0 and cat=11)",
        "pytorch_reference_val": pt_metrics,
        "models": [],
    }

    model_rows: list[dict[str, object]] = []
    for label, path in candidates:
        if not path.exists():
            continue
        prev = existing_models_by_label.get(label)
        if args.resume and prev is not None and _model_row_matches(
            prev, path, len(samples), args.conf, args.iou, args.max_det, args.pre_nms_topk
        ):
            print(f"[resume] skipping {label} (matching saved result)", flush=True)
            row = prev
        else:
            row = benchmark_model(
                label=label,
                model_path=path,
                samples=samples,
                warmup_iters=args.warmup,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                max_det=args.max_det,
                pre_nms_topk=args.pre_nms_topk,
                intra_op_num_threads=args.threads,
                run_coco_crosscheck=True,
            )
        model_rows.append(row)
        summary["models"] = model_rows
        _save_json(out_json, summary)  # Atomic checkpoint after every model!

    if not model_rows:
        raise FileNotFoundError(f"No ONNX detection models found under {args.models_dir}.")

    audit_path = args.results_dir / "eval_audit_548.json"
    audit_source_rows = list(model_rows)
    _write_audit_json(
        audit_path, audit_source_rows, len(samples), args.conf, args.iou, args.max_det, args.pre_nms_topk
    )

    _plot_pareto(model_rows, pt_metrics, len(samples), args.results_dir / "benchmark_pareto.png")
    _plot_latency_breakdown(model_rows, len(samples), args.results_dir / "benchmark_latency_breakdown.png")

    fp32_640 = args.models_dir / "yolo26n_visdrone_fp32.onnx"
    if not args.skip_sahi and fp32_640.exists():
        full_all = next((r for r in model_rows if r["label"] == "FP32 640"), None)
        if full_all is None:
            full_all = benchmark_model(
                label="Full-Frame 640",
                model_path=fp32_640,
                samples=samples,
                warmup_iters=args.warmup,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                max_det=args.max_det,
                pre_nms_topk=args.pre_nms_topk,
                use_sahi=False,
                intra_op_num_threads=args.threads,
                run_coco_crosscheck=True,
            )
        prev_sahi = existing.get("sahi_comparison")
        prev_sahi_row = prev_sahi.get("sahi_nmm") if isinstance(prev_sahi, dict) else None
        if args.resume and isinstance(prev_sahi_row, dict) and _model_row_matches(
            prev_sahi_row,
            fp32_640,
            len(samples),
            args.conf,
            args.iou,
            args.max_det,
            args.pre_nms_topk,
            use_sahi=True,
        ):
            print("[resume] skipping SAHI-NMM 640 (matching saved result)", flush=True)
            sahi_all = prev_sahi_row
        else:
            sahi_all = benchmark_model(
                label="SAHI-NMM 640",
                model_path=fp32_640,
                samples=samples,
                warmup_iters=args.warmup,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                max_det=args.max_det,
                pre_nms_topk=args.pre_nms_topk,
                use_sahi=True,
                intra_op_num_threads=args.threads,
                run_coco_crosscheck=True,
            )
        summary["sahi_comparison"] = {
            "num_images": len(samples),
            "conf_threshold": args.conf,
            "iou_threshold": args.iou,
            "max_det": args.max_det,
            "full_frame": full_all,
            "sahi_nmm": sahi_all,
        }
        audit_source_rows.append(sahi_all)
        _write_audit_json(
            audit_path, audit_source_rows, len(samples), args.conf, args.iou, args.max_det, args.pre_nms_topk
        )
        _save_json(out_json, summary)  # Atomic checkpoint after SAHI!
        _plot_sahi_comparison(full_all, sahi_all, len(samples), args.results_dir / "benchmark_sahi_ar_small.png")

    if not args.skip_degradation and fp32_640.exists():
        robust_samples = samples if args.robust_images <= 0 else samples[: args.robust_images]
        prev_rob = existing.get("degradation_robustness")
        if args.resume and _robust_matches(
            prev_rob,
            fp32_640,
            len(robust_samples),
            args.conf,
            args.iou,
            args.max_det,
            args.pre_nms_topk,
            args.clahe_low_threshold,
        ):
            print("[resume] skipping CLAHE degradation robustness (matching saved result)", flush=True)
            robust = prev_rob  # type: ignore[assignment]
        else:
            robust = benchmark_degradation_robustness(
                model_path=fp32_640,
                samples=robust_samples,
                clahe_low_threshold=args.clahe_low_threshold,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                max_det=args.max_det,
                pre_nms_topk=args.pre_nms_topk,
                intra_op_num_threads=args.threads,
            )
        summary["degradation_robustness"] = robust
        _save_json(out_json, summary)  # Atomic checkpoint after CLAHE robustness!
        _plot_degradation_robustness(robust, args.results_dir / "benchmark_degradation_robustness.png")

    _write_audit_json(
        audit_path, audit_source_rows, len(samples), args.conf, args.iou, args.max_det, args.pre_nms_topk
    )
    _save_json(out_json, summary)
    print(f"[bench] Saved summary -> {out_json}", flush=True)
    print(f"[bench] Saved audit   -> {audit_path}", flush=True)


if __name__ == "__main__":
    main()
