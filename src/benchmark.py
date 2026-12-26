"""Reproducible zero-PyTorch benchmarking & publication-plot suite for AeroEdge.

Enforces Section 5 scientific guardrails:
1. Mandatory 25 warm-up inferences before timing starts.
2. Honest stage-wise latency breakdown: ``T_pre``, ``T_inf``, ``T_post``, and
   ``T_total`` (reported as P50/P95 ms and sustained FPS).
3. Pure-NumPy 101-point COCO-style evaluation on raw VisDrone2019-DET ``val``
   annotations (``mAP@0.5``, ``mAP@0.5:0.95``, and ``AR_small`` for targets with
   native area < 32x32 px).
4. Generates publication-grade charts in ``results/``:
   - ``benchmark_pareto.png`` (Speed/Size vs. mAP@0.5 Pareto frontier)
   - ``benchmark_sahi_ar_small.png`` (Full-frame vs. SAHI-NMM small-object recall)
   - ``benchmark_degradation_robustness.png`` (Haze/Noise/Blur +/- Adaptive CLAHE)
   - ``benchmark_latency_breakdown.png`` (Stacked T_pre / T_inf / T_post P50/P95)
   - ``benchmark_summary.json`` (Exact metrics table for IEEE brief & README)

Usage:
    python -m src.benchmark \\
        --val-dir data/visdrone/VisDrone2019-DET-val \\
        --max-eval-images 100
"""

from __future__ import annotations

import argparse
import gc
import json
from dataclasses import dataclass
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
# Pure-NumPy VisDrone validation loader & COCO-style mAP / AR_small evaluator
# ---------------------------------------------------------------------------

IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10, dtype=np.float32)
SMALL_AREA_PX = 32.0 * 32.0


@dataclass(frozen=True)
class GroundTruthSample:
    """Single validation image paired with raw VisDrone GT boxes."""

    image_path: Path
    boxes: np.ndarray      # (M, 4) float32 [x1, y1, x2, y2]
    class_ids: np.ndarray  # (M,) int64 in [0, 9]


def load_visdrone_val_samples(
    val_dir: Path,
    max_images: int = 0,
) -> list[GroundTruthSample]:
    """Load raw VisDrone2019-DET ``val`` images & annotations (excl. 0 & 11)."""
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

        boxes: list[list[float]] = []
        cls_ids: list[int] = []
        for line in ann_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",") if p.strip() != ""]
            if len(parts) < 8:
                continue
            x, y, w, h, _score, cat = map(float, parts[:6])
            cat_i = int(cat)
            if cat_i < 1 or cat_i > 10 or w <= 0.0 or h <= 0.0:
                continue
            boxes.append([x, y, x + w, y + h])
            cls_ids.append(cat_i - 1)

        if boxes:
            samples.append(
                GroundTruthSample(
                    image_path=img_path,
                    boxes=np.asarray(boxes, dtype=np.float32),
                    class_ids=np.asarray(cls_ids, dtype=np.int64),
                )
            )
        else:
            samples.append(
                GroundTruthSample(
                    image_path=img_path,
                    boxes=np.empty((0, 4), dtype=np.float32),
                    class_ids=np.empty((0,), dtype=np.int64),
                )
            )
        if max_images > 0 and len(samples) >= max_images:
            break

    return samples


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Vectorized pairwise IoU matrix ``(N, M)`` between ``xyxy`` boxes."""
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)

    ix1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    iy1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    ix2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    iy2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    denom = np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)
    return (inter / denom).astype(np.float32)


def _compute_ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """COCO-style 101-point interpolated Average Precision."""
    # Append sentinel recall 1.01 (matches Ultralytics / pycocotools) so
    # linear interpolation at recall=1.0 retains the precision at full recall.
    mrec = np.concatenate(([0.0], recalls, [1.01]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    recall_points = np.linspace(0.0, 1.0, 101)
    return float(np.mean(np.interp(recall_points, mrec, mpre)))


def evaluate_predictions(
    samples: Sequence[GroundTruthSample],
    predictions: Sequence[DetectionSet],
    num_classes: int = len(VISDRONE_CLASSES),
) -> dict[str, float]:
    """Compute ``mAP@0.5``, ``mAP@0.5:0.95``, and ``AR_small`` (< 32x32 px)."""
    if len(samples) != len(predictions):
        raise ValueError("samples and predictions must have identical lengths.")

    ap_matrix = np.full((num_classes, len(IOU_THRESHOLDS)), np.nan, dtype=np.float64)

    total_small_gt = 0
    matched_small_per_iou = np.zeros(len(IOU_THRESHOLDS), dtype=np.int64)

    # Pre-count small targets across dataset
    for gt in samples:
        if gt.boxes.shape[0] > 0:
            areas = (gt.boxes[:, 2] - gt.boxes[:, 0]) * (gt.boxes[:, 3] - gt.boxes[:, 1])
            total_small_gt += int(np.sum(areas < SMALL_AREA_PX))

    for cls_id in range(num_classes):
        gt_by_img: dict[int, np.ndarray] = {}
        small_mask_by_img: dict[int, np.ndarray] = {}
        num_gt_cls = 0

        for idx, gt in enumerate(samples):
            mask = gt.class_ids == cls_id
            if np.any(mask):
                c_boxes = gt.boxes[mask]
                gt_by_img[idx] = c_boxes
                areas = (c_boxes[:, 2] - c_boxes[:, 0]) * (c_boxes[:, 3] - c_boxes[:, 1])
                small_mask_by_img[idx] = areas < SMALL_AREA_PX
                num_gt_cls += int(c_boxes.shape[0])

        if num_gt_cls == 0:
            continue

        # Gather all predictions of this class across validation images
        pred_img_idx: list[int] = []
        pred_scores: list[float] = []
        pred_boxes: list[np.ndarray] = []

        for idx, pred in enumerate(predictions):
            if len(pred) == 0:
                continue
            pmask = pred.class_ids == cls_id
            if not np.any(pmask):
                continue
            b = pred.boxes[pmask]
            s = pred.scores[pmask]
            pred_img_idx.extend([idx] * int(b.shape[0]))
            pred_scores.extend(s.tolist())
            pred_boxes.extend(b)

        if not pred_scores:
            ap_matrix[cls_id, :] = 0.0
            continue

        order = np.argsort(-np.asarray(pred_scores, dtype=np.float32), kind="mergesort")
        pred_img_arr = np.asarray(pred_img_idx, dtype=np.int64)[order]
        pred_box_arr = np.stack(pred_boxes, axis=0)[order]

        for t_idx, iou_thr in enumerate(IOU_THRESHOLDS):
            matched_flags = {
                idx: np.zeros(boxes.shape[0], dtype=bool)
                for idx, boxes in gt_by_img.items()
            }
            tp = np.zeros(len(order), dtype=np.float64)
            fp = np.zeros(len(order), dtype=np.float64)

            for p_i in range(len(order)):
                img_i = int(pred_img_arr[p_i])
                gt_boxes = gt_by_img.get(img_i)
                if gt_boxes is None:
                    fp[p_i] = 1.0
                    continue
                ious = _iou_matrix(pred_box_arr[p_i : p_i + 1], gt_boxes)[0]
                best_j = int(np.argmax(ious))
                if ious[best_j] >= iou_thr and not matched_flags[img_i][best_j]:
                    tp[p_i] = 1.0
                    matched_flags[img_i][best_j] = True
                else:
                    fp[p_i] = 1.0

            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            recalls = tp_cum / float(num_gt_cls)
            precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
            ap_matrix[cls_id, t_idx] = _compute_ap_101(recalls, precisions)

            for img_i, flags in matched_flags.items():
                matched_small_per_iou[t_idx] += int(
                    np.sum(flags & small_mask_by_img[img_i])
                )

    valid_classes = ~np.isnan(ap_matrix[:, 0])
    map50 = float(np.mean(ap_matrix[valid_classes, 0])) if np.any(valid_classes) else 0.0
    map50_95 = (
        float(np.mean(ap_matrix[valid_classes, :])) if np.any(valid_classes) else 0.0
    )
    ar_small = (
        float(np.mean(matched_small_per_iou / float(total_small_gt)))
        if total_small_gt > 0
        else 0.0
    )
    ar_small_50 = (
        float(matched_small_per_iou[0] / float(total_small_gt))
        if total_small_gt > 0
        else 0.0
    )

    return {
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "ar_small": round(ar_small, 4),
        "ar_small_50": round(ar_small_50, 4),
        "total_small_gt": int(total_small_gt),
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


def benchmark_model(
    label: str,
    model_path: Path,
    samples: Sequence[GroundTruthSample],
    warmup_iters: int = 25,
    conf_threshold: float = 0.05,
    iou_threshold: float = 0.60,
    enable_clahe: bool = False,
    clahe_config: ClaheConfig | None = None,
    use_sahi: bool = False,
    sahi_tile_size: tuple[int, int] = (640, 640),
    sahi_overlap: float = 0.20,
    intra_op_num_threads: int | None = None,
) -> dict[str, object]:
    """Run warm-up + full stage-timed evaluation for one ONNX model."""
    detector = OnnxDetector(
        model_path=model_path,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        clahe_config=clahe_config,
        intra_op_num_threads=intra_op_num_threads,
    )
    print(
        f"[bench] {label}: warming up ({warmup_iters} iters) on "
        f"{model_path.name} ({detector.input_size[0]}x{detector.input_size[1]}) ..."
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

    for gt in samples:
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

    acc = evaluate_predictions(samples, preds)
    lat = _summarize_timings(pre_ms, inf_ms, post_ms, tot_ms)
    size_mb = round(model_path.stat().st_size / (1024 * 1024), 3)
    input_size = list(detector.input_size)
    del detector
    gc.collect()

    result = {
        "label": label,
        "model_path": str(model_path),
        "input_size": input_size,
        "size_mb": size_mb,
        "use_sahi": use_sahi,
        "enable_clahe": enable_clahe,
        **acc,
        **lat,
    }
    print(
        f"  -> mAP@0.5={acc['map50']:.4f} | mAP@0.5:0.95={acc['map50_95']:.4f} | "
        f"AR_small={acc['ar_small']:.4f} | P50={lat['total_p50_ms']:.1f}ms | "
        f"P95={lat['total_p95_ms']:.1f}ms | FPS={lat['fps_sustained']:.1f}"
    )
    return result


def benchmark_degradation_robustness(
    model_path: Path,
    samples: Sequence[GroundTruthSample],
    clahe_low_threshold: float = 0.48,
    conf_threshold: float = 0.05,
    iou_threshold: float = 0.60,
    max_images: int = 80,
    intra_op_num_threads: int | None = None,
) -> dict[str, list[dict[str, object]]]:
    """Compare clean vs. hazy/blur/noise mAP@0.5 retention +/- Adaptive CLAHE."""
    subset = list(samples[:max_images])
    clahe_cfg = ClaheConfig(enabled=True, low_threshold=clahe_low_threshold, high_threshold=0.72)
    detector = OnnxDetector(
        model_path=model_path,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        clahe_config=clahe_cfg,
        intra_op_num_threads=intra_op_num_threads,
    )
    detector.warmup(15)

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

        for idx, gt in enumerate(subset):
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

        m_off = evaluate_predictions(subset, preds_off)
        m_on = evaluate_predictions(subset, preds_on)
        without_clahe.append({"scenario": name, **m_off})
        with_clahe.append(
            {
                "scenario": name,
                "mean_clahe_alpha": round(float(np.mean(alphas)) if alphas else 0.0, 3),
                **m_on,
            }
        )
        print(
            f"[robust] {name:10s} | Raw mAP50={m_off['map50']:.4f} | "
            f"+CLAHE mAP50={m_on['map50']:.4f} (α={np.mean(alphas):.2f})"
        )

    return {"without_clahe": without_clahe, "with_clahe": with_clahe}


# ---------------------------------------------------------------------------
# Publication-grade chart generators
# ---------------------------------------------------------------------------


def _plot_pareto(
    model_rows: list[dict[str, object]],
    pt_metrics: dict[str, dict[str, float]],
    out_path: Path,
) -> None:
    plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left: P50 Latency vs mAP@0.5
    for row in model_rows:
        color = "#dc2626" if "int8" in str(row["label"]).lower() else "#2563eb"
        marker = "s" if "int8" in str(row["label"]).lower() else "o"
        axes[0].scatter(
            float(row["total_p50_ms"]),
            float(row["map50"]),
            s=110,
            color=color,
            marker=marker,
            zorder=4,
        )
        axes[0].annotate(
            str(row["label"]),
            (float(row["total_p50_ms"]), float(row["map50"])),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=7.5,
        )
    axes[0].set_title("Latency vs. Accuracy (Pareto Frontier)", fontweight="bold")
    axes[0].set_xlabel("End-to-End P50 Latency (ms, lower = faster)")
    axes[0].set_ylabel("mAP@0.5 (higher = better)")

    # Right: Model Size vs mAP@0.5 (including PyTorch FP32 reference lines)
    for row in model_rows:
        color = "#dc2626" if "int8" in str(row["label"]).lower() else "#0f766e"
        axes[1].scatter(
            float(row["size_mb"]),
            float(row["map50"]),
            s=110,
            color=color,
            zorder=4,
        )
        axes[1].annotate(
            f"{row['label']}\n({row['size_mb']:.2f} MB)",
            (float(row["size_mb"]), float(row["map50"])),
            xytext=(6, -6),
            textcoords="offset points",
            fontsize=7.5,
        )
    if "baseline_640" in pt_metrics:
        axes[1].axhline(
            float(pt_metrics["baseline_640"]["map50"]),
            color="#64748b",
            linestyle="--",
            linewidth=1.1,
            label=f"PyTorch 640 ref ({pt_metrics['baseline_640']['map50']:.3f})",
        )
    if "highres" in pt_metrics:
        axes[1].axhline(
            float(pt_metrics["highres"]["map50"]),
            color="#334155",
            linestyle=":",
            linewidth=1.2,
            label=f"PyTorch 960 ref ({pt_metrics['highres']['map50']:.3f})",
        )
    axes[1].set_title("Model Footprint vs. Accuracy", fontweight="bold")
    axes[1].set_xlabel("Model File Size (MB, lower = smaller)")
    axes[1].set_ylabel("mAP@0.5")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_latency_breakdown(model_rows: list[dict[str, object]], out_path: Path) -> None:
    labels = [str(r["label"]) for r in model_rows]
    pre = np.array([float(r["pre_p50_ms"]) for r in model_rows])
    inf = np.array([float(r["inf_p50_ms"]) for r in model_rows])
    post = np.array([float(r["post_p50_ms"]) for r in model_rows])
    p95 = np.array([float(r["total_p95_ms"]) for r in model_rows])

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.bar(x, pre, color="#f59e0b", label="T_pre (CLAHE + Letterbox + Blob)")
    ax.bar(x, inf, bottom=pre, color="#2563eb", label="T_inf (ONNX Runtime)")
    ax.bar(x, post, bottom=pre + inf, color="#10b981", label="T_post (Decode + NMS + InvMap)")
    ax.plot(x, p95, "ko--", linewidth=1.2, markersize=5, label="Total P95 (ms)")

    for i in range(len(labels)):
        tot = pre[i] + inf[i] + post[i]
        ax.text(i, max(tot, p95[i]) + 2.0, f"P50={tot:.1f}\nP95={p95[i]:.1f}", ha="center", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Honest Stage-Wise CPU Latency Breakdown (P50 Stack + P95)", fontweight="bold")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_sahi_comparison(
    full_row: dict[str, object],
    sahi_row: dict[str, object],
    out_path: Path,
) -> None:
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
    ax.set_title("Small-Object Recovery: Full-Frame vs. SAHI-NMM Tiling", fontweight="bold")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_degradation_robustness(
    robustness: dict[str, list[dict[str, object]]],
    out_path: Path,
) -> None:
    raw = robustness["without_clahe"]
    enh = robustness["with_clahe"]
    names = [str(r["scenario"]) for r in raw]
    raw_map = [float(r["map50"]) for r in raw]
    enh_map = [float(r["map50"]) for r in enh]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10.0, 4.6))
    ax.plot(x, raw_map, "o--", color="#64748b", linewidth=2.0, markersize=7, label="Without CLAHE")
    ax.plot(x, enh_map, "s-", color="#0284c7", linewidth=2.2, markersize=7, label="With Adaptive LAB CLAHE")

    for i in range(len(names)):
        delta = enh_map[i] - raw_map[i]
        ax.annotate(
            f"{delta:+.3f}",
            (x[i], max(raw_map[i], enh_map[i])),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color="#0369a1" if delta >= 0 else "#dc2626",
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylabel("mAP@0.5")
    ax.set_title("Degradation Robustness: Adaptive LAB CLAHE Ablation", fontweight="bold")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="AeroEdge Zero-PyTorch Benchmark Suite")
    parser.add_argument(
        "--val-dir",
        type=Path,
        default=Path("data/visdrone/VisDrone2019-DET-val"),
    )
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--max-eval-images", type=int, default=120)
    parser.add_argument("--robust-images", type=int, default=80)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--iou", type=float, default=0.60)
    parser.add_argument("--clahe-low-threshold", type=float, default=0.48)
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="ORT intra-op CPU threads (keeps laptop responsive & timings consistent).",
    )
    parser.add_argument("--skip-sahi", action="store_true")
    parser.add_argument("--skip-degradation", action="store_true")
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    samples = load_visdrone_val_samples(args.val_dir, max_images=args.max_eval_images)
    print(f"[bench] Loaded {len(samples)} VisDrone val images from {args.val_dir}")

    # Optional PyTorch reference metrics from Phase 2 manifest
    pt_metrics: dict[str, dict[str, float]] = {}
    manifest_path = args.models_dir / "export_manifest.json"
    if manifest_path.exists():
        pt_metrics = json.loads(manifest_path.read_text(encoding="utf-8")).get(
            "pytorch_val_metrics", {}
        )

    candidates = [
        ("FP32 640", args.models_dir / "yolo26n_visdrone_fp32.onnx"),
        ("FP32 960", args.models_dir / "yolo26n_visdrone_960_fp32.onnx"),
        ("INT8 MinMax", args.models_dir / "yolo26n_visdrone_int8_minmax.onnx"),
        ("INT8 Entropy", args.models_dir / "yolo26n_visdrone_int8_entropy.onnx"),
        ("INT8 Percentile", args.models_dir / "yolo26n_visdrone_int8_percentile.onnx"),
        ("INT8 Mixed", args.models_dir / "yolo26n_visdrone_int8_mixed.onnx"),
    ]

    model_rows: list[dict[str, object]] = []
    for label, path in candidates:
        if path.exists():
            row = benchmark_model(
                label=label,
                model_path=path,
                samples=samples,
                warmup_iters=args.warmup,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                intra_op_num_threads=args.threads,
            )
            model_rows.append(row)

    if not model_rows:
        raise FileNotFoundError(f"No ONNX detection models found under {args.models_dir}.")

    summary: dict[str, object] = {
        "num_eval_images": len(samples),
        "warmup_iters": args.warmup,
        "conf_threshold": args.conf,
        "iou_threshold": args.iou,
        "pytorch_reference_val": pt_metrics,
        "models": model_rows,
    }

    _plot_pareto(model_rows, pt_metrics, args.results_dir / "benchmark_pareto.png")
    _plot_latency_breakdown(model_rows, args.results_dir / "benchmark_latency_breakdown.png")

    fp32_640 = args.models_dir / "yolo26n_visdrone_fp32.onnx"
    if not args.skip_sahi and fp32_640.exists():
        sahi_samples = samples[: min(len(samples), 60)]
        full_sub = benchmark_model(
            label="Full-Frame 640",
            model_path=fp32_640,
            samples=sahi_samples,
            warmup_iters=args.warmup,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            use_sahi=False,
            intra_op_num_threads=args.threads,
        )
        sahi_sub = benchmark_model(
            label="SAHI-NMM 640",
            model_path=fp32_640,
            samples=sahi_samples,
            warmup_iters=args.warmup,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            use_sahi=True,
            intra_op_num_threads=args.threads,
        )
        summary["sahi_comparison"] = {
            "num_images": len(sahi_samples),
            "full_frame": full_sub,
            "sahi_nmm": sahi_sub,
        }
        _plot_sahi_comparison(
            full_sub, sahi_sub, args.results_dir / "benchmark_sahi_ar_small.png"
        )

    if not args.skip_degradation and fp32_640.exists():
        robust = benchmark_degradation_robustness(
            model_path=fp32_640,
            samples=samples,
            clahe_low_threshold=args.clahe_low_threshold,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            max_images=min(len(samples), args.robust_images),
            intra_op_num_threads=args.threads,
        )
        summary["degradation_robustness"] = robust
        _plot_degradation_robustness(
            robust, args.results_dir / "benchmark_degradation_robustness.png"
        )

    out_json = args.results_dir / "benchmark_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[bench] Saved summary -> {out_json}")


if __name__ == "__main__":
    main()
