"""Unit & integration tests for Phase 4 ingest, analytics, and FastAPI console."""

from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.analytics import (
    ByteIoUTracker,
    DensityHeatmap,
    RoiGeofence,
    RoiZone,
    TelemetryLogger,
)
from src.ingest import FrameReader
from src.sahi_tiler import DetectionSet

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Zero-PyTorch runtime isolation guardrails
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module_name", ["src.ingest", "src.analytics", "src.app"])
def test_zero_pytorch_imports_phase4(module_name: str) -> None:
    code = (
        f"import sys; import {module_name}; "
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
    assert proc.returncode == 0, f"{module_name} failed: {proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Tracker persistence & occlusion survival
# ---------------------------------------------------------------------------


def test_tracker_maintains_id_and_survives_occlusion() -> None:
    tracker = ByteIoUTracker(high_thresh=0.35, low_thresh=0.15, iou_thresh=0.25, max_age=5)

    det1 = DetectionSet(
        boxes=np.array([[100, 100, 150, 140]], dtype=np.float32),
        scores=np.array([0.90], dtype=np.float32),
        class_ids=np.array([3], dtype=np.int64),
    )
    t1 = tracker.update(det1)
    assert len(t1) == 1
    tid = t1[0].track_id

    # Slight shift on frame 2 -> same ID
    det2 = DetectionSet(
        boxes=np.array([[106, 102, 156, 142]], dtype=np.float32),
        scores=np.array([0.85], dtype=np.float32),
        class_ids=np.array([3], dtype=np.int64),
    )
    t2 = tracker.update(det2)
    assert len(t2) == 1 and t2[0].track_id == tid

    # Complete occlusion for 1 frame
    t3 = tracker.update(DetectionSet.empty())
    assert len(t3) == 0

    # Reappears with low confidence on frame 4 -> recovered with SAME track ID
    det4 = DetectionSet(
        boxes=np.array([[112, 104, 162, 144]], dtype=np.float32),
        scores=np.array([0.22], dtype=np.float32),
        class_ids=np.array([3], dtype=np.int64),
    )
    t4 = tracker.update(det4)
    assert len(t4) == 1 and t4[0].track_id == tid


# ---------------------------------------------------------------------------
# 3. Heatmap decay, ROI geofence dwell alerts & telemetry exports
# ---------------------------------------------------------------------------


def test_heatmap_accumulates_and_decays() -> None:
    hm = DensityHeatmap(decay=0.5, sigma=12.0, alpha=0.5)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    hm.update(frame.shape, [(160.0, 120.0)])
    over = hm.overlay(frame)
    assert np.any(over > 0)
    peak_before = float(hm._buffer.max())  # type: ignore[union-attr]
    hm.update(frame.shape, [])
    peak_after = float(hm._buffer.max())  # type: ignore[union-attr]
    assert peak_after == pytest.approx(peak_before * 0.5, rel=1e-3)


def test_geofence_dwell_and_telemetry_export() -> None:
    tracker = ByteIoUTracker()
    det = DetectionSet(
        boxes=np.array([[140, 100, 180, 140]], dtype=np.float32),  # centroid (160, 120)
        scores=np.array([0.88], dtype=np.float32),
        class_ids=np.array([3], dtype=np.int64),
    )
    tracks = tracker.update(det)
    zone = RoiZone(name="Runway", points_norm=[(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)])
    gf = RoiGeofence(zones=[zone])

    in_z1, a1 = gf.evaluate(tracks, (240, 320, 3), frame_id=1, now=100.0)
    assert in_z1[tracks[0].track_id] == "Runway"
    assert a1[0].dwell_sec == pytest.approx(0.0)

    _, a2 = gf.evaluate(tracks, (240, 320, 3), frame_id=2, now=103.5)
    assert a2[0].dwell_sec == pytest.approx(3.5)

    logger = TelemetryLogger()
    logger.log_tracks(frame_id=2, tracks=tracks, in_zone_map=in_z1, latency_ms=34.2, timestamp=103.5)
    parsed = json.loads(logger.to_json_str())
    assert len(parsed) == 1 and parsed[0]["in_roi_zone"] == "Runway"

    rows = list(csv.DictReader(io.StringIO(logger.to_csv_str())))
    assert len(rows) == 1 and rows[0]["class"] == "car"


# ---------------------------------------------------------------------------
# 4. FrameReader image sequence & FastAPI endpoints
# ---------------------------------------------------------------------------


def test_frame_reader_image_sequence(tmp_path: Path) -> None:
    for i in range(3):
        img = np.full((64, 96, 3), i * 50, dtype=np.uint8)
        cv2.imwrite(str(tmp_path / f"f_{i:02d}.png"), img)

    with FrameReader(tmp_path, loop=False) as reader:
        pkts = list(reader)
    assert len(pkts) == 3
    assert pkts[0].frame_id == 1 and pkts[2].frame_id == 3


def test_fastapi_routes_smoke() -> None:
    import asyncio
    from src.app import api_status, export_telemetry, serve_index, state

    index_resp = asyncio.run(serve_index())
    assert index_resp.status_code == 200
    assert Path(index_resp.path).exists()

    status_data = asyncio.run(api_status())
    assert "models" in status_data and "sources" in status_data
    assert status_data["opt_model_key"] == "fp32_640"
    assert status_data["conf_threshold"] == pytest.approx(0.25)
    assert "is_continuous_video" in status_data

    html = Path(index_resp.path).read_text(encoding="utf-8")
    assert "LEFT — Detection only" in html
    assert "RIGHT — Detection + analytics" in html
    assert 'value="fp32_640" selected' in html
    assert 'id="still-banner"' in html
    assert "Extras (experimental / non-core)" in html

    json_resp = asyncio.run(export_telemetry(format="json"))
    assert json_resp.status_code == 200
    assert isinstance(json.loads(json_resp.body.decode("utf-8")), list)

    csv_resp = asyncio.run(export_telemetry(format="csv"))
    assert csv_resp.status_code == 200
    assert "track_id" in csv_resp.body.decode("utf-8")

    # End-to-end single-frame split-screen inference smoke check (when models/val exist)
    if state.available_models() and status_data["sources"]:
        payload = state.process_frame(force_sahi=False, reuse_last=False)
        assert payload is not None
        assert payload["type"] == "frame"
        assert "is_continuous_video" in payload
        assert len(payload["left_jpg"]) > 100
        assert len(payload["right_jpg"]) > 100
        assert "p50_ms" in payload["right"] and "p95_ms" in payload["right"]
        if not payload["is_continuous_video"]:
            assert payload["right"]["track_count"] == 0
            assert payload["alerts"] == []
            assert not state.tracker._tracks
            assert not state.geofence._entry_times
            assert len(state.telemetry) == 0
