"""AeroEdge Split-Screen Mission Console — FastAPI + WebSocket Backend.

ZERO-PYTORCH GUARANTEE:
Depends strictly on ``fastapi``, ``uvicorn``, ``opencv-python``, ``numpy``,
``onnxruntime``, and AeroEdge's zero-PyTorch ``src.*`` modules.

Launch locally:
    uvicorn src.app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from src.analytics import (
    ByteIoUTracker,
    DensityHeatmap,
    RoiGeofence,
    RoiZone,
    TelemetryLogger,
    draw_detections_basic,
    draw_obb_detections,
    draw_tracked_overlay,
)
from src.engine_onnx import (
    DOTA_OBB_CLASSES,
    ObbDetectionSet,
    OnnxDetector,
    VISDRONE_CLASSES,
)
from src.ingest import FrameReader, IMAGE_EXTS, VIDEO_EXTS
from src.preprocess import ClaheConfig, add_atmospheric_haze
from src.sahi_tiler import DetectionSet, SahiTiler

# ---------------------------------------------------------------------------
# Paths & application setup
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
SAMPLES_DIR = REPO_ROOT / "data" / "samples"
VISDRONE_VAL_DIR = REPO_ROOT / "data" / "visdrone" / "VisDrone2019-DET-val" / "images"
FRONTEND_DIR = REPO_ROOT / "frontend"

app = FastAPI(title="AeroEdge Mission Console", version="1.0.0")
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

DEFAULT_ROI = RoiZone(
    name="Sector-Alpha",
    points_norm=[(0.25, 0.30), (0.75, 0.30), (0.78, 0.80), (0.22, 0.80)],
)


# ---------------------------------------------------------------------------
# Console runtime state
# ---------------------------------------------------------------------------


def _encode_jpeg_b64(bgr: np.ndarray, max_width: int = 800, quality: int = 78) -> str:
    h, w = bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        bgr = cv2.resize(
            bgr, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _discover_sources() -> list[dict[str, str]]:
    sources: list[dict[str, str]] = []
    if SAMPLES_DIR.exists():
        for p in sorted(SAMPLES_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS + IMAGE_EXTS:
                kind = "video" if p.suffix.lower() in VIDEO_EXTS else "image"
                sources.append({"id": f"sample:{p.name}", "label": p.name, "kind": kind, "path": str(p)})
    if VISDRONE_VAL_DIR.exists() and any(VISDRONE_VAL_DIR.iterdir()):
        sources.append(
            {
                "id": "visdrone_val",
                "label": "VisDrone2019-DET val (548 unrelated still frames — tracking N/A)",
                "kind": "image_seq",
                "path": str(VISDRONE_VAL_DIR),
            }
        )
    return sources


class ConsoleState:
    """Lazy-loading orchestrator backing REST endpoints & WebSocket stream."""

    def __init__(self, intra_op_threads: int = 4) -> None:
        self.intra_op_threads = intra_op_threads
        self.clahe_cfg = ClaheConfig(enabled=True, low_threshold=0.48, high_threshold=0.72)

        self.models: dict[str, OnnxDetector] = {}
        self.model_sizes_mb: dict[str, float] = {}

        self.tracker = ByteIoUTracker(high_thresh=0.35, low_thresh=0.15, iou_thresh=0.25, max_age=10)
        self.heatmap = DensityHeatmap(decay=0.92, sigma=18.0, alpha=0.40)
        self.geofence = RoiGeofence(zones=[DEFAULT_ROI])
        self.telemetry = TelemetryLogger(max_records=20000)

        self.lat_hist_base: deque[float] = deque(maxlen=120)
        self.lat_hist_opt: deque[float] = deque(maxlen=120)

        self.reader: FrameReader | None = None
        self.active_source_id: str = ""
        self.last_frame_bgr: np.ndarray | None = None
        self.last_frame_id: int = 0

        self.playing: bool = True
        self.enable_clahe: bool = True
        self.show_heatmap: bool = True
        self.obb_mode: bool = False
        self.opt_model_key: str = "fp32_640"
        self.conf_threshold: float = 0.25
        self.haze_severity: float = 0.0

    def _model_paths(self) -> dict[str, Path]:
        return {
            "fp32_640": MODELS_DIR / "yolo26n_visdrone_fp32.onnx",
            "fp32_960": MODELS_DIR / "yolo26n_visdrone_960_fp32.onnx",
            "int8_mixed": MODELS_DIR / "yolo26n_visdrone_int8.onnx",
            "obb_dota": MODELS_DIR / "yolo26n_obb_dota_fp32.onnx",
        }

    def available_models(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for key, path in self._model_paths().items():
            if path.exists():
                out[key] = {
                    "filename": path.name,
                    "size_mb": round(path.stat().st_size / (1024 * 1024), 3),
                }
        return out

    def get_detector(self, key: str) -> OnnxDetector | None:
        if key in self.models:
            return self.models[key]
        path = self._model_paths().get(key)
        if path is None or not path.exists():
            return None
        det = OnnxDetector(
            model_path=path,
            conf_threshold=self.conf_threshold,
            iou_threshold=0.45,
            intra_op_num_threads=self.intra_op_threads,
            clahe_config=self.clahe_cfg,
        )
        det.warmup(5)
        self.models[key] = det
        self.model_sizes_mb[key] = round(path.stat().st_size / (1024 * 1024), 3)
        return det

    def is_continuous_video(self) -> bool:
        """True only when active source is a continuous video clip."""
        return self.reader is not None and self.reader.mode == "video"

    def ensure_reader(self) -> FrameReader | None:
        if self.reader is not None:
            return self.reader
        sources = _discover_sources()
        if not sources:
            return None
        self.switch_source(sources[0]["id"])
        return self.reader

    def switch_source(self, source_id: str) -> bool:
        sources = _discover_sources()
        target = next((s for s in sources if s["id"] == source_id), None)
        if target is None:
            return False
        if self.reader is not None:
            self.reader.release()
        self.reader = FrameReader(target["path"], loop=True)
        self.active_source_id = target["id"]
        self.tracker.reset()
        self.heatmap.reset()
        self.lat_hist_base.clear()
        self.lat_hist_opt.clear()
        self.last_frame_bgr = None
        return True

    def reset_analytics(self) -> None:
        self.tracker.reset()
        self.heatmap.reset()
        self.telemetry.reset()
        self.lat_hist_base.clear()
        self.lat_hist_opt.clear()

    def process_frame(self, force_sahi: bool = False, reuse_last: bool = False) -> dict[str, Any] | None:
        reader = self.ensure_reader()
        if reader is None and self.last_frame_bgr is None:
            return None

        if reuse_last and self.last_frame_bgr is not None:
            raw_bgr = self.last_frame_bgr
            frame_id = self.last_frame_id
            source_name = self.active_source_id
        else:
            assert reader is not None
            pkt = reader.read()
            if pkt is None:
                return None
            raw_bgr = pkt.bgr
            frame_id = pkt.frame_id
            source_name = pkt.source_name
            self.last_frame_bgr = raw_bgr
            self.last_frame_id = frame_id

        # Optional live synthetic atmospheric haze so user can visually verify Adaptive CLAHE
        scene_bgr = (
            add_atmospheric_haze(raw_bgr, severity=self.haze_severity)
            if self.haze_severity > 0.01
            else raw_bgr
        )

        # ---- Left Panel: Naive Baseline FP32 (no CLAHE, no tracking, no heatmap) ----
        base_det = self.get_detector("fp32_640")
        if base_det is not None:
            base_out = base_det.predict(
                scene_bgr, enable_clahe=False, conf_threshold=self.conf_threshold
            )
            assert isinstance(base_out.detections, DetectionSet)
            left_canvas = draw_detections_basic(scene_bgr, base_out.detections, VISDRONE_CLASSES)
            left_ms = base_out.timings.total_ms
            self.lat_hist_base.append(left_ms)
            left_count = len(base_out.detections)
            left_timings = base_out.timings
        else:
            left_canvas = scene_bgr.copy()
            left_ms = 0.0
            left_count = 0
            left_timings = None

        # ---- Right Panel: Optimized INT8 Mixed (or 960 / OBB / SAHI Deep Scan) ----
        active_key = "obb_dota" if self.obb_mode else self.opt_model_key
        opt_det = self.get_detector(active_key) or base_det
        active_mode = active_key.upper()
        active_alerts: list[dict[str, Any]] = []
        class_counts: dict[str, int] = {}
        right_count = 0
        track_count = 0
        right_ms = 0.0
        right_pre = 0.0
        right_inf = 0.0
        right_post = 0.0
        haze_score = 0.0
        clahe_alpha = 0.0

        if opt_det is not None:
            if self.obb_mode and opt_det.task == "obb":
                opt_out = opt_det.predict(
                    scene_bgr,
                    enable_clahe=self.enable_clahe,
                    conf_threshold=self.conf_threshold,
                    return_enhanced=True,
                )
                assert isinstance(opt_out.detections, ObbDetectionSet)
                base_right = opt_out.enhanced_bgr if opt_out.enhanced_bgr is not None else scene_bgr
                right_canvas = draw_obb_detections(base_right, opt_out.detections, DOTA_OBB_CLASSES)
                right_count = len(opt_out.detections)
                class_counts = dict(
                    Counter(
                        DOTA_OBB_CLASSES[int(c)] if 0 <= int(c) < len(DOTA_OBB_CLASSES) else str(c)
                        for c in opt_out.detections.class_ids
                    )
                )
                active_mode = "OBB_DOTA" + ("+CLAHE" if self.enable_clahe else "")
            else:
                if force_sahi:
                    tiler = SahiTiler(
                        tile_size=opt_det.input_size,
                        overlap_ratio=0.20,
                        postprocess_type="NMM",
                        match_metric="ios",
                        match_threshold=0.55,
                    )
                    opt_out = opt_det.predict_sahi(
                        scene_bgr,
                        tiler=tiler,
                        enable_clahe=self.enable_clahe,
                        conf_threshold=self.conf_threshold,
                    )
                    base_right = scene_bgr
                    active_mode = f"SAHI_{active_key.upper()}" + ("+CLAHE" if self.enable_clahe else "")
                else:
                    opt_out = opt_det.predict(
                        scene_bgr,
                        enable_clahe=self.enable_clahe,
                        conf_threshold=self.conf_threshold,
                        return_enhanced=True,
                    )
                    base_right = opt_out.enhanced_bgr if opt_out.enhanced_bgr is not None else scene_bgr
                    active_mode = active_key.upper() + ("+CLAHE" if self.enable_clahe else "")

                assert isinstance(opt_out.detections, DetectionSet)
                right_count = len(opt_out.detections)
                continuous = self.is_continuous_video()
                if continuous:
                    tracks = self.tracker.update(opt_out.detections)
                    track_count = len(tracks)

                    centroids = [t.centroid for t in tracks]
                    self.heatmap.update(base_right.shape, centroids)
                    in_zone_map, alerts = self.geofence.evaluate(
                        tracks, base_right.shape, frame_id=frame_id, class_names=VISDRONE_CLASSES
                    )
                    self.telemetry.log_tracks(
                        frame_id=frame_id,
                        tracks=tracks,
                        in_zone_map=in_zone_map,
                        latency_ms=opt_out.timings.total_ms,
                        mode=active_mode,
                        class_names=VISDRONE_CLASSES,
                    )

                    right_canvas = self.heatmap.overlay(base_right) if self.show_heatmap else base_right.copy()
                    right_canvas = self.geofence.draw(right_canvas, alerted_zones=set(in_zone_map.values()))
                    right_canvas = draw_tracked_overlay(right_canvas, tracks, in_zone_map, VISDRONE_CLASSES)

                    active_alerts = [
                        {
                            "time": time.strftime("%H:%M:%S", time.localtime(a.timestamp)),
                            "track_id": a.track_id,
                            "class": a.class_name,
                            "zone": a.zone_name,
                            "dwell_sec": a.dwell_sec,
                        }
                        for a in alerts[:12]
                    ]
                else:
                    # Do not fabricate persistent track IDs, heatmaps, or dwell timers
                    # across unrelated still images (e.g. VisDrone-DET val sequence).
                    self.tracker.reset()
                    self.heatmap.reset()
                    self.geofence._entry_times.clear()
                    track_count = 0
                    right_canvas = self.geofence.draw(base_right.copy(), alerted_zones=set())
                    right_canvas = draw_detections_basic(
                        right_canvas, opt_out.detections, VISDRONE_CLASSES, color=(52, 211, 153)
                    )
                    active_alerts = []

                class_counts = dict(
                    Counter(
                        VISDRONE_CLASSES[int(c)] if 0 <= int(c) < len(VISDRONE_CLASSES) else str(c)
                        for c in opt_out.detections.class_ids
                    )
                )

            right_ms = opt_out.timings.total_ms
            right_pre = opt_out.timings.pre_ms
            right_inf = opt_out.timings.inf_ms
            right_post = opt_out.timings.post_ms
            haze_score = opt_out.timings.haze_score
            clahe_alpha = opt_out.timings.clahe_alpha
            self.lat_hist_opt.append(right_ms)
        else:
            right_canvas = scene_bgr.copy()

        def _p50_p95(hist: deque[float]) -> tuple[float, float, float]:
            if not hist:
                return 0.0, 0.0, 0.0
            arr = np.asarray(hist, dtype=np.float64)
            p50 = float(np.percentile(arr, 50))
            p95 = float(np.percentile(arr, 95))
            fps = 1000.0 / max(float(np.mean(arr)), 1e-6)
            return round(p50, 1), round(p95, 1), round(fps, 1)

        l_p50, l_p95, l_fps = _p50_p95(self.lat_hist_base)
        r_p50, r_p95, r_fps = _p50_p95(self.lat_hist_opt)

        return {
            "type": "frame",
            "frame_id": frame_id,
            "source_name": source_name,
            "is_continuous_video": self.is_continuous_video(),
            "mode": active_mode,
            "is_sahi": force_sahi,
            "left_jpg": _encode_jpeg_b64(left_canvas),
            "right_jpg": _encode_jpeg_b64(right_canvas),
            "left": {
                "model": "fp32_640",
                "size_mb": self.model_sizes_mb.get("fp32_640", 0.0),
                "det_count": left_count,
                "ms": round(left_ms, 1),
                "p50_ms": l_p50,
                "p95_ms": l_p95,
                "fps": l_fps,
                "pre_ms": round(left_timings.pre_ms, 1) if left_timings else 0.0,
                "inf_ms": round(left_timings.inf_ms, 1) if left_timings else 0.0,
                "post_ms": round(left_timings.post_ms, 1) if left_timings else 0.0,
            },
            "right": {
                "model": active_key,
                "size_mb": self.model_sizes_mb.get(active_key, 0.0),
                "det_count": right_count,
                "track_count": track_count,
                "ms": round(right_ms, 1),
                "p50_ms": r_p50,
                "p95_ms": r_p95,
                "fps": r_fps,
                "pre_ms": round(right_pre, 1),
                "inf_ms": round(right_inf, 1),
                "post_ms": round(right_post, 1),
                "haze_score": round(haze_score, 3),
                "clahe_alpha": round(clahe_alpha, 2),
                "class_counts": class_counts,
            },
            "alerts": active_alerts,
            "telemetry_records": len(self.telemetry),
        }


state = ConsoleState()


# ---------------------------------------------------------------------------
# HTTP Routes
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
async def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="frontend/index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/status")
async def api_status() -> dict[str, Any]:
    return {
        "models": state.available_models(),
        "sources": _discover_sources(),
        "active_source": state.active_source_id,
        "is_continuous_video": state.is_continuous_video(),
        "opt_model_key": state.opt_model_key,
        "playing": state.playing,
        "enable_clahe": state.enable_clahe,
        "show_heatmap": state.show_heatmap,
        "obb_mode": state.obb_mode,
        "conf_threshold": state.conf_threshold,
        "haze_severity": state.haze_severity,
        "telemetry_records": len(state.telemetry),
        "roi_zones": [
            {"name": z.name, "points_norm": z.points_norm} for z in state.geofence.zones
        ],
    }


@app.get("/api/telemetry/export")
async def export_telemetry(format: str = Query("json", pattern="^(json|csv)$")) -> Response:
    if format == "csv":
        return Response(
            content=state.telemetry.to_csv_str(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="aeroedge_telemetry.csv"'},
        )
    return Response(
        content=state.telemetry.to_json_str(),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="aeroedge_telemetry.json"'},
    )


@app.post("/api/upload")
async def upload_media(request: Request) -> dict[str, Any]:
    raw_name = request.headers.get("X-Filename", "upload.mp4")
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(raw_name).name)
    ext = Path(safe_name).suffix.lower()
    if ext not in VIDEO_EXTS + IMAGE_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="Empty upload payload.")

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    dst = SAMPLES_DIR / safe_name
    dst.write_bytes(body)

    source_id = f"sample:{safe_name}"
    state.switch_source(source_id)
    return {"status": "ok", "source_id": source_id, "size_bytes": len(body)}


# ---------------------------------------------------------------------------
# WebSocket Live Stream & Bidirectional Control
# ---------------------------------------------------------------------------


def _handle_control(msg: dict[str, Any]) -> str | None:
    action = str(msg.get("action", "")).lower()
    if action == "play":
        state.playing = True
    elif action == "pause":
        state.playing = False
    elif action == "step":
        state.playing = False
        return "step"
    elif action == "deep_scan_sahi":
        return "sahi"
    elif action == "toggle_clahe":
        state.enable_clahe = bool(msg.get("value", not state.enable_clahe))
    elif action == "toggle_heatmap":
        state.show_heatmap = bool(msg.get("value", not state.show_heatmap))
    elif action == "toggle_obb":
        state.obb_mode = bool(msg.get("value", not state.obb_mode))
    elif action == "set_opt_model":
        key = str(msg.get("value", "fp32_640"))
        if key in state.available_models():
            state.opt_model_key = key
            state.lat_hist_opt.clear()
    elif action == "set_conf":
        state.conf_threshold = float(np.clip(float(msg.get("value", 0.25)), 0.05, 0.90))
    elif action == "set_haze":
        state.haze_severity = float(np.clip(float(msg.get("value", 0.0)), 0.0, 0.70))
    elif action == "switch_source":
        state.switch_source(str(msg.get("value", "")))
        return "step"
    elif action == "set_roi":
        pts_raw = msg.get("points", [])
        if isinstance(pts_raw, list) and len(pts_raw) >= 3:
            pts = [
                (float(np.clip(p[0], 0.0, 1.0)), float(np.clip(p[1], 0.0, 1.0)))
                for p in pts_raw
            ]
            name = str(msg.get("name", "Custom-Zone"))[:24]
            state.geofence.set_zones([RoiZone(name=name, points_norm=pts)])
            return "rerender"
    elif action == "clear_roi":
        state.geofence.clear()
        return "rerender"
    elif action == "reset_telemetry":
        state.reset_analytics()
    return None


@app.websocket("/ws/stream")
async def websocket_stream(ws: WebSocket) -> None:
    await ws.accept()
    await ws.send_json({"type": "status", "data": await api_status()})

    pending_cmd: str | None = "step"  # Always push initial frame immediately
    try:
        while True:
            # Drain any queued control messages without blocking frame loop
            while True:
                try:
                    raw = await asyncio.wait_for(ws.receive_text(), timeout=0.015)
                    msg = json.loads(raw)
                    res = _handle_control(msg)
                    if res is not None:
                        pending_cmd = res
                except asyncio.TimeoutError:
                    break
                except json.JSONDecodeError:
                    continue

            if pending_cmd == "sahi":
                payload = await asyncio.to_thread(state.process_frame, True, True)
                pending_cmd = None
                if payload is not None:
                    await ws.send_json(payload)
            elif pending_cmd == "rerender":
                payload = await asyncio.to_thread(state.process_frame, False, True)
                pending_cmd = None
                if payload is not None:
                    await ws.send_json(payload)
            elif pending_cmd == "step" or state.playing:
                payload = await asyncio.to_thread(state.process_frame, False, False)
                pending_cmd = None
                if payload is not None:
                    await ws.send_json(payload)
                await asyncio.sleep(0.02)
            else:
                await asyncio.sleep(0.08)
    except WebSocketDisconnect:
        return
