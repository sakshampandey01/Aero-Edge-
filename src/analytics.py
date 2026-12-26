"""Real-time tracking, decaying Gaussian heatmap, ROI geofencing & telemetry.

ZERO-PYTORCH GUARANTEE:
Pure NumPy + OpenCV + Python stdlib (no ``torch``, ``ultralytics``, or ``scipy``).
"""

from __future__ import annotations

import csv
import io
import json
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

from src.engine_onnx import DOTA_OBB_CLASSES, ObbDetectionSet, VISDRONE_CLASSES
from src.preprocess import draw_obb_polygons
from src.sahi_tiler import DetectionSet

# ---------------------------------------------------------------------------
# Color palette (distinct high-contrast tactical hues in BGR)
# ---------------------------------------------------------------------------

CLASS_PALETTE: tuple[tuple[int, int, int], ...] = (
    (90, 220, 255),   # pedestrian
    (40, 180, 255),   # people
    (120, 255, 120),  # bicycle
    (255, 180, 50),   # car
    (255, 130, 60),   # van
    (80, 110, 255),   # truck
    (210, 120, 255),  # tricycle
    (255, 80, 200),   # awning-tricycle
    (40, 220, 180),   # bus
    (0, 255, 255),    # motor
)

# ---------------------------------------------------------------------------
# Pure-NumPy ByteTrack-style two-stage IoU + constant-velocity tracker
# ---------------------------------------------------------------------------


@dataclass
class TrackState:
    """State of a single persistently tracked target."""

    track_id: int
    box: np.ndarray            # (4,) float32 [x1, y1, x2, y2]
    velocity: np.ndarray       # (4,) float32 per-frame velocity
    score: float
    class_id: int
    hits: int = 1
    age: int = 0
    history: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=24))

    @property
    def centroid(self) -> tuple[float, float]:
        return (
            float((self.box[0] + self.box[2]) * 0.5),
            float((self.box[1] + self.box[3]) * 0.5),
        )


def _pairwise_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)

    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    denom = np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)
    return (inter / denom).astype(np.float32)


class ByteIoUTracker:
    """Lightweight two-stage (high/low confidence) IoU + velocity tracker."""

    def __init__(
        self,
        high_thresh: float = 0.35,
        low_thresh: float = 0.15,
        iou_thresh: float = 0.25,
        max_age: int = 12,
        min_hits: int = 1,
    ) -> None:
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh)
        self.iou_thresh = float(iou_thresh)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)

        self._next_id = 1
        self._tracks: list[TrackState] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def _greedy_match(
        self,
        track_indices: list[int],
        det_boxes: np.ndarray,
        det_classes: np.ndarray,
        iou_thresh: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not track_indices or det_boxes.shape[0] == 0:
            return [], list(track_indices), list(range(det_boxes.shape[0]))

        trk_boxes = np.stack([self._tracks[i].box for i in track_indices], axis=0)
        trk_cls = np.asarray([self._tracks[i].class_id for i in track_indices], dtype=np.int64)
        iou_mat = _pairwise_iou(trk_boxes, det_boxes)

        # Restrict association to matching classes to avoid ID swaps between car/pedestrian
        cls_mismatch = trk_cls[:, None] != det_classes[None, :]
        iou_mat[cls_mismatch] = 0.0

        matches: list[tuple[int, int]] = []
        used_t: set[int] = set()
        used_d: set[int] = set()

        flat_order = np.argsort(-iou_mat.reshape(-1))
        n_det = det_boxes.shape[0]
        for flat_idx in flat_order:
            ti = int(flat_idx // n_det)
            di = int(flat_idx % n_det)
            if iou_mat[ti, di] < iou_thresh:
                break
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            matches.append((track_indices[ti], di))

        unmatched_t = [track_indices[i] for i in range(len(track_indices)) if i not in used_t]
        unmatched_d = [j for j in range(det_boxes.shape[0]) if j not in used_d]
        return matches, unmatched_t, unmatched_d

    def _apply_update(self, trk: TrackState, box: np.ndarray, score: float) -> None:
        alpha = 0.45
        delta = box - trk.box
        trk.velocity = (alpha * delta + (1.0 - alpha) * trk.velocity).astype(np.float32)
        trk.box = box.astype(np.float32)
        trk.score = float(score)
        trk.hits += 1
        trk.age = 0
        trk.history.append(trk.centroid)

    def update(self, detections: DetectionSet) -> list[TrackState]:
        """Advance tracks by one frame and return confirmed active tracks."""
        # Predict step (damped constant velocity)
        for trk in self._tracks:
            trk.box = (trk.box + 0.65 * trk.velocity).astype(np.float32)
            trk.age += 1

        if len(detections) == 0:
            self._tracks = [t for t in self._tracks if t.age <= self.max_age]
            return [t for t in self._tracks if t.age == 0 and t.hits >= self.min_hits]

        hi_mask = detections.scores >= self.high_thresh
        lo_mask = (detections.scores >= self.low_thresh) & (~hi_mask)

        hi_boxes = detections.boxes[hi_mask]
        hi_scores = detections.scores[hi_mask]
        hi_cls = detections.class_ids[hi_mask]

        lo_boxes = detections.boxes[lo_mask]
        lo_scores = detections.scores[lo_mask]
        lo_cls = detections.class_ids[lo_mask]

        all_trk_idx = list(range(len(self._tracks)))

        # Stage 1: match high-confidence detections to all tracks
        matches_1, unm_trk_1, unm_hi = self._greedy_match(
            all_trk_idx, hi_boxes, hi_cls, self.iou_thresh
        )
        for ti, di in matches_1:
            self._apply_update(self._tracks[ti], hi_boxes[di], float(hi_scores[di]))

        # Stage 2: recover occluded tracks using low-confidence detections
        matches_2, _unm_trk_2, _unm_lo = self._greedy_match(
            unm_trk_1, lo_boxes, lo_cls, max(0.15, self.iou_thresh * 0.8)
        )
        for ti, di in matches_2:
            self._apply_update(self._tracks[ti], lo_boxes[di], float(lo_scores[di]))

        # Spawn new tracks only from unmatched high-confidence detections
        for di in unm_hi:
            new_box = hi_boxes[di].astype(np.float32)
            trk = TrackState(
                track_id=self._next_id,
                box=new_box,
                velocity=np.zeros(4, dtype=np.float32),
                score=float(hi_scores[di]),
                class_id=int(hi_cls[di]),
            )
            trk.history.append(trk.centroid)
            self._tracks.append(trk)
            self._next_id += 1

        # Prune stale tracks
        self._tracks = [t for t in self._tracks if t.age <= self.max_age]
        return [t for t in self._tracks if t.age == 0 and t.hits >= self.min_hits]


# ---------------------------------------------------------------------------
# Decaying 2D Gaussian spatial density heatmap
# ---------------------------------------------------------------------------


class DensityHeatmap:
    """Decaying spatial accumulation heatmap highlighting congestion hotspots."""

    def __init__(self, decay: float = 0.94, sigma: float = 18.0, alpha: float = 0.42) -> None:
        self.decay = float(np.clip(decay, 0.50, 0.999))
        self.sigma = float(max(3.0, sigma))
        self.alpha = float(np.clip(alpha, 0.05, 0.90))
        self._buffer: np.ndarray | None = None
        self._scale = 0.25  # quarter-res buffer for real-time speed

    def reset(self) -> None:
        self._buffer = None

    def update(self, frame_shape: tuple[int, ...], centroids: Sequence[tuple[float, float]]) -> None:
        fh, fw = int(frame_shape[0]), int(frame_shape[1])
        bh = max(16, int(round(fh * self._scale)))
        bw = max(16, int(round(fw * self._scale)))

        if self._buffer is None or self._buffer.shape != (bh, bw):
            self._buffer = np.zeros((bh, bw), dtype=np.float32)

        self._buffer *= self.decay
        if not centroids:
            return

        splat = np.zeros((bh, bw), dtype=np.float32)
        for cx, cy in centroids:
            px = int(np.clip(round(cx * self._scale), 0, bw - 1))
            py = int(np.clip(round(cy * self._scale), 0, bh - 1))
            splat[py, px] += 1.0

        k_sigma = max(1.0, self.sigma * self._scale)
        ksize = int(round(k_sigma * 4.0)) | 1
        blurred = cv2.GaussianBlur(splat, (ksize, ksize), sigmaX=k_sigma, sigmaY=k_sigma)
        self._buffer = np.clip(self._buffer + blurred * 8.0, 0.0, 12.0)

    def overlay(self, bgr: np.ndarray) -> np.ndarray:
        if self._buffer is None:
            return bgr
        peak = float(self._buffer.max())
        if peak < 1e-3:
            return bgr

        norm = np.clip(self._buffer / max(peak, 2.0), 0.0, 1.0)
        u8 = (norm * 255.0).astype(np.uint8)
        resized = cv2.resize(u8, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
        colored = cv2.applyColorMap(resized, cv2.COLORMAP_TURBO)

        mask = (resized.astype(np.float32) / 255.0)[:, :, np.newaxis] * self.alpha
        blended = bgr.astype(np.float32) * (1.0 - mask) + colored.astype(np.float32) * mask
        return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Polygon ROI geofencing & dwell-time alerts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoiZone:
    """Named normalized polygon geofence (vertices in ``[0, 1]`` coords)."""

    name: str
    points_norm: list[tuple[float, float]]

    def to_pixel_polygon(self, width: int, height: int) -> np.ndarray:
        pts = np.array(
            [[int(round(x * width)), int(round(y * height))] for x, y in self.points_norm],
            dtype=np.int32,
        )
        return pts.reshape((-1, 1, 2))


@dataclass(frozen=True)
class GeofenceAlert:
    """Timestamped intrusion / dwell-time alert emitted by ``RoiGeofence``."""

    timestamp: float
    frame_id: int
    track_id: int
    class_name: str
    zone_name: str
    dwell_sec: float


class RoiGeofence:
    """Tracks polygon zone occupancy and dwell time per persistent track ID."""

    def __init__(self, zones: Sequence[RoiZone] | None = None) -> None:
        self.zones: list[RoiZone] = list(zones) if zones else []
        self._entry_times: dict[tuple[int, str], float] = {}
        self.recent_alerts: deque[GeofenceAlert] = deque(maxlen=60)

    def set_zones(self, zones: Sequence[RoiZone]) -> None:
        self.zones = list(zones)
        self._entry_times.clear()

    def clear(self) -> None:
        self.zones.clear()
        self._entry_times.clear()
        self.recent_alerts.clear()

    def evaluate(
        self,
        tracks: Sequence[TrackState],
        frame_shape: tuple[int, ...],
        frame_id: int,
        class_names: Sequence[str] = VISDRONE_CLASSES,
        now: float | None = None,
    ) -> tuple[dict[int, str], list[GeofenceAlert]]:
        """Check which tracks sit inside configured ROI polygons."""
        ts = time.time() if now is None else float(now)
        fh, fw = int(frame_shape[0]), int(frame_shape[1])

        in_zone_map: dict[int, str] = {}
        frame_alerts: list[GeofenceAlert] = []
        active_keys: set[tuple[int, str]] = set()

        for zone in self.zones:
            if len(zone.points_norm) < 3:
                continue
            poly = zone.to_pixel_polygon(fw, fh)
            for trk in tracks:
                cx, cy = trk.centroid
                inside = cv2.pointPolygonTest(poly, (cx, cy), False) >= 0.0
                if inside:
                    key = (trk.track_id, zone.name)
                    active_keys.add(key)
                    if key not in self._entry_times:
                        self._entry_times[key] = ts
                    dwell = ts - self._entry_times[key]
                    in_zone_map[trk.track_id] = zone.name
                    cls_name = (
                        class_names[trk.class_id]
                        if 0 <= trk.class_id < len(class_names)
                        else f"cls_{trk.class_id}"
                    )
                    alert = GeofenceAlert(
                        timestamp=ts,
                        frame_id=frame_id,
                        track_id=trk.track_id,
                        class_name=cls_name,
                        zone_name=zone.name,
                        dwell_sec=round(dwell, 2),
                    )
                    frame_alerts.append(alert)
                    self.recent_alerts.appendleft(alert)

        # Clean exited tracks so re-entry resets dwell timer
        self._entry_times = {
            k: v for k, v in self._entry_times.items() if k in active_keys
        }
        return in_zone_map, frame_alerts

    def draw(self, bgr: np.ndarray, alerted_zones: set[str] | None = None) -> np.ndarray:
        if not self.zones:
            return bgr
        canvas = bgr.copy()
        fh, fw = canvas.shape[:2]
        active = alerted_zones or set()

        for zone in self.zones:
            if len(zone.points_norm) < 3:
                continue
            poly = zone.to_pixel_polygon(fw, fh)
            color = (40, 60, 255) if zone.name in active else (0, 215, 255)
            tint = canvas.copy()
            cv2.fillPoly(tint, [poly], color)
            cv2.addWeighted(tint, 0.14, canvas, 0.86, 0.0, canvas)
            cv2.polylines(canvas, [poly], True, color, 2, lineType=cv2.LINE_AA)
            pt = poly[0, 0]
            cv2.putText(
                canvas,
                f"ROI: {zone.name}",
                (int(pt[0]) + 6, max(18, int(pt[1]) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                lineType=cv2.LINE_AA,
            )
        return canvas


# ---------------------------------------------------------------------------
# Structured mission telemetry logger (JSON / CSV export)
# ---------------------------------------------------------------------------


class TelemetryLogger:
    """Bounded ring buffer storing structured per-object mission logs."""

    FIELDS = (
        "timestamp",
        "frame_id",
        "track_id",
        "class",
        "confidence",
        "centroid_x",
        "centroid_y",
        "in_roi_zone",
        "latency_ms",
        "mode",
    )

    def __init__(self, max_records: int = 20000) -> None:
        self._records: deque[dict[str, object]] = deque(maxlen=int(max_records))

    def reset(self) -> None:
        self._records.clear()

    def __len__(self) -> int:
        return len(self._records)

    def log_tracks(
        self,
        frame_id: int,
        tracks: Sequence[TrackState],
        in_zone_map: dict[int, str],
        latency_ms: float,
        mode: str = "INT8_MIXED+CLAHE",
        class_names: Sequence[str] = VISDRONE_CLASSES,
        timestamp: float | None = None,
    ) -> None:
        ts = time.time() if timestamp is None else float(timestamp)
        for trk in tracks:
            cx, cy = trk.centroid
            cls_name = (
                class_names[trk.class_id]
                if 0 <= trk.class_id < len(class_names)
                else f"cls_{trk.class_id}"
            )
            self._records.append(
                {
                    "timestamp": round(ts, 3),
                    "frame_id": int(frame_id),
                    "track_id": int(trk.track_id),
                    "class": cls_name,
                    "confidence": round(float(trk.score), 4),
                    "centroid_x": round(cx, 1),
                    "centroid_y": round(cy, 1),
                    "in_roi_zone": in_zone_map.get(trk.track_id, ""),
                    "latency_ms": round(float(latency_ms), 2),
                    "mode": mode,
                }
            )

    def to_json_str(self) -> str:
        return json.dumps(list(self._records), indent=2)

    def to_csv_str(self) -> str:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=self.FIELDS)
        writer.writeheader()
        for row in self._records:
            writer.writerow(row)
        return buf.getvalue()


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------


def draw_detections_basic(
    bgr: np.ndarray,
    detections: DetectionSet,
    class_names: Sequence[str] = VISDRONE_CLASSES,
    color: tuple[int, int, int] = (235, 160, 50),
) -> np.ndarray:
    """Render raw axis-aligned detections (used on Baseline Left Panel)."""
    canvas = bgr.copy()
    for i in range(len(detections)):
        x1, y1, x2, y2 = detections.boxes[i].astype(int)
        cls_id = int(detections.class_ids[i])
        score = float(detections.scores[i])
        label = class_names[cls_id] if 0 <= cls_id < len(class_names) else f"c{cls_id}"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1, lineType=cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"{label} {score:.2f}",
            (x1, max(12, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            color,
            1,
            lineType=cv2.LINE_AA,
        )
    return canvas


def draw_tracked_overlay(
    bgr: np.ndarray,
    tracks: Sequence[TrackState],
    in_zone_map: dict[int, str],
    class_names: Sequence[str] = VISDRONE_CLASSES,
) -> np.ndarray:
    """Render persistent Track IDs, motion trails, and ROI breach coloring."""
    canvas = bgr.copy()
    for trk in tracks:
        x1, y1, x2, y2 = np.rint(trk.box).astype(int)
        alerted = trk.track_id in in_zone_map
        color = (40, 50, 255) if alerted else CLASS_PALETTE[trk.class_id % len(CLASS_PALETTE)]

        # Motion trail
        if len(trk.history) >= 2:
            pts = np.array(
                [[int(round(px)), int(round(py))] for px, py in trk.history],
                dtype=np.int32,
            ).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts], False, color, 1, lineType=cv2.LINE_AA)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2 if alerted else 1, lineType=cv2.LINE_AA)
        cls_name = (
            class_names[trk.class_id]
            if 0 <= trk.class_id < len(class_names)
            else f"c{trk.class_id}"
        )
        tag = f"#{trk.track_id} {cls_name} {trk.score:.2f}"
        if alerted:
            tag += " [!]"
        cv2.putText(
            canvas,
            tag,
            (x1, max(13, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            color,
            1,
            lineType=cv2.LINE_AA,
        )
    return canvas


def draw_obb_detections(
    bgr: np.ndarray,
    detections: ObbDetectionSet,
    class_names: Sequence[str] = DOTA_OBB_CLASSES,
) -> np.ndarray:
    """Render rotated satellite OBB detections with class + confidence tags."""
    labels = [
        f"{class_names[int(c)] if 0 <= int(c) < len(class_names) else c} {float(s):.2f}"
        for c, s in zip(detections.class_ids, detections.scores)
    ]
    return draw_obb_polygons(
        bgr, detections.boxes_xywhr, color=(0, 255, 180), thickness=2, labels=labels
    )
