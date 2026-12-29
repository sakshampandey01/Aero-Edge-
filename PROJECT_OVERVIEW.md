# AeroEdge — Complete Project State & Honest Technical Audit (For External LLM Evaluation)

> **Purpose:** Single self-contained, zero-hype technical brief describing **every file, architecture decision, real verified result, negative finding, bug/gap caught, and unfinished item** in **AeroEdge** as of **2026-12-29**. Every numeric metric below comes verbatim from a JSON file produced by a script in this repo; stale or incomplete runs are explicitly flagged as such.  
> **Repository:** `https://github.com/sakshampandey01/Aero-Edge-.git`  
> **Active Branch:** `main` (`phase1-honesty` merged and deleted)  
> **Live Console Status:** Stopped (ready to launch via `uvicorn src.app:app --host 127.0.0.1 --port 8000`).

---

## 1. Research Pivot & Current Goal

Originally built as a broad multi-pillar edge-CV portfolio system (CLAHE + YOLO26 + SAHI + Static INT8 + Satellite OBB + Analytics Console), AeroEdge is now pivoting to a **focused, research-grade question**:

> **"Does camera-motion compensation make drone multi-object tracking and ground-zone alerts more reliable?"**

### Planned 4-Phase Research Roadmap
| Phase | Scope | Status as of 2026-12-29 |
| :--- | :--- | :--- |
| **Phase 1: Honesty & Evaluation** | Full 548-val VisDrone-DET eval, `pycocotools` cross-check (`maxDets=600`), ignored regions, no hidden subsets, remove false `qdq_loss_debug` claim, default console to FP32, rename panels, independent Ultralytics ONNX val | **~80% complete** (code & commits done; 6 models + SAHI completed on all 548 imgs; **CLAHE robustness on 548 imgs, `eval_audit_548.json`, and `scripts/eval_ultralytics_onnx.py` NOT yet finished**) |
| **Phase 2: Baseline** | Colab notebook: `yolo26n`, `640`, 100 epochs, `batch=16`, then `960`; save curves/args/per-class AP; retest SAHI across NMS vs. NMM, IoU vs. IoS, thresholds & tiled training (drop SAHI if it still fails) | **Not started** |
| **Phase 3: Core Contribution** | Camera-motion compensation (features/optical flow + RANSAC homography + fallback) in tracker; scene-anchored ROI zones (drift & out-of-view handling); VisDrone-MOT evaluation with TrackEval (`HOTA`, `IDF1`, `IDSW`); overlap check with detector train data; ablations vs. ByteTrack & BoT-SORT split by camera-motion magnitude; hand-labeled 5-clip zone entry/exit event tool (false/missed alerts) | **Not started** |
| **Phase 4: Packaging** | Honest README (problem, method, results, failures, limitations), GitHub Release weights + download script, Dockerfile, offline frontend assets (no CDN), demo video script, move OBB & INT8 to "extras" | **Not started** |

---

## 2. Engineering Rules & Guardrails

1. **Zero PyTorch in production/inference:** `src/preprocess.py`, `src/sahi_tiler.py`, `src/engine_onnx.py`, `src/ingest.py`, `src/analytics.py`, and `src/app.py` never import `torch`, `torchvision`, or `ultralytics` (enforced via subprocess import tests in `pytest`).
2. **No calibration data leakage:** `data/calibration/` holds `250` images taken strictly from `VisDrone2019-DET-train` (`results/calibration_candidates_train.txt`). `VisDrone2019-DET-val` (`548` images) is strictly evaluation-only; `test-dev` is never touched. `src/quantize.py` programmatically rejects overlapping filenames or `test-dev` names.
3. **Never invent or estimate metrics:** Every number in docs must come from a script writing to `results/`. Negative results are reported as negative.
4. **Honest latency accounting:** All benchmark timings execute 25 warm-ups and separate `T_pre`, `T_inf`, `T_post`, and `T_total` (`P50`, `P95`, sustained FPS).
5. **No hidden subsets:** `--max-eval-images` and `--robust-images` default to `0` (all `548` val images), and every result object records `num_images`.

---

## 3. Tech Stack & Host Hardware

| Layer | Packages / Tools | Notes |
| :--- | :--- | :--- |
| **Edge Runtime** (`.venv`, Python `3.13.7`, `requirements-edge.txt`) | `numpy==2.5.5`, `opencv-python==4.14.0.94`, `onnxruntime==1.32.0`, `PyYAML==6.0.5`, `fastapi==0.168.5`, `uvicorn==0.58.0`, `websockets==15.0.1` | Zero `torch`, zero `ultralytics`, zero `scipy`. Uses `CPUExecutionProvider`. |
| **Dev / Quant / Eval** (`.venv`, `requirements-dev.txt`) | `pytest==9.2.0`, `onnx==1.24.0`, `pycocotools>=2.0.7`, `matplotlib`, `pandas`, `jupyter`, `ipykernel` | Not required for inference runtime. `pycocotools` added in Phase 1 honesty branch. |
| **Training (Colab GPU only)** (`requirements-train.txt`) | `ultralytics>=8.4.0`, `torch>=2.3.0`, `torchvision>=0.18.0`, `albumentations>=1.4.0`, `onnx>=1.16.0`, `onnxslim>=0.1.34`, `onnxruntime>=1.19.0`, `tensorboard>=2.16.0` | **Only stage using PyTorch.** |
| **Frontend UI** (`frontend/`) | HTML5 `<canvas>`, Tailwind CSS (**CDN — not offline yet**), Chart.js `4.4.4` (**CDN — not offline yet**), Vanilla JS WebSocket client | Phase 4 will vendor offline assets. |

**Local Host:** Windows, Python 3.13.7 `.venv` (Python 3.14 also installed globally), NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM, CUDA 12.9 driver — unused by CPU ONNX Runtime benchmarks/console).

---

## 4. Complete Repository Map

```text
c:\AeroEdge Project\
├── configs/
│   ├── app_config.yaml               # Default inference.model_path -> yolo26n_visdrone_fp32.onnx (updated in 60e5ffe)
│   └── visdrone_train.yaml           # Colab T4 training config (30ep 640 + 15ep 960, max_det=600)
├── data/
│   ├── README.md                     # VisDrone2019-DET formats & no-leakage guardrail
│   ├── calibration/                  # 250 train-only VisDrone JPEGs (git-ignored)
│   ├── samples/                      # Empty (.gitkeep only); accepts uploaded MP4/images (git-ignored)
│   └── visdrone/VisDrone2019-DET-val/# 548 val images + raw CSV annotations (git-ignored)
├── frontend/
│   ├── index.html                    # Split-screen console ("Detection only" vs "Detection + analytics")
│   └── app.js                        # WebSocket client, Chart.js graphs, ROI polygon drawing, upload
├── models/                           # ONNX binaries git-ignored; export_manifest.json tracked
│   ├── export_manifest.json
│   ├── yolo26n_visdrone_fp32.onnx            # 9.404 MB (640x640, opset 17)
│   ├── yolo26n_visdrone_960_fp32.onnx        # 9.605 MB (960x960, opset 17)
│   ├── yolo26n_obb_dota_fp32.onnx            # 9.569 MB (640x640 OBB, opset 17)
│   ├── yolo26n_visdrone_int8_minmax.onnx     # 2.942 MB (S8S8 QDQ, n=250)
│   ├── yolo26n_visdrone_int8_entropy.onnx    # 2.942 MB (S8S8 QDQ, n=24 strided)
│   ├── yolo26n_visdrone_int8_percentile.onnx # 2.942 MB (S8S8 QDQ, n=24 strided)
│   ├── yolo26n_visdrone_int8_mixed.onnx      # 3.008 MB (S8S8 QDQ, last-12-node heuristic)
│   └── yolo26n_visdrone_int8.onnx            # Canonical alias -> copy of int8_mixed
├── notebooks/
│   ├── 01_visdrone_eda.ipynb         # Executed Colab EDA (train+val only)
│   └── 02_colab_train_yolo26.ipynb   # Executed Colab T4 training & ONNX export
├── results/
│   ├── eda_summary.json              # Verified Phase 1 EDA stats (train+val = 7,019 imgs)
│   ├── eda_*.png (5 plots)           # BBox area hist, class dist, AR scatter, heatmap, CLAHE preview
│   ├── calibration_candidates_train.txt # 250 train-only image names
│   ├── phase2_training_metrics.json  # Ultralytics PyTorch val ref (640 & 960) + ONNX signatures
│   ├── quantization_report.json      # INT8 sweep metadata + qdq_loss_debug SQNR diagnostics
│   ├── benchmark_summary.json        # PARTIAL 548-image run: 6 models + SAHI done; degradation NOT done yet
│   ├── benchmark_pareto.png          # Updated from 548-image run (2026-12-26 22:37)
│   ├── benchmark_latency_breakdown.png # Updated from 548-image run (2026-12-26 22:37)
│   ├── benchmark_sahi_ar_small.png   # Updated from 548-image run (2026-12-26 22:48)
│   └── benchmark_degradation_robustness.png # STALE! From old 40-image subset (2026-12-26 19:44)
├── scripts/
│   └── eval_ultralytics_onnx.py      # Dev-only Ultralytics val() wrapper for ONNX (NOT RUN YET)
├── src/
│   ├── __init__.py                   # __version__ = "0.1.0"
│   ├── preprocess.py                 # Adaptive LAB CLAHE, letterbox, inv-map, OBB draw, degradations
│   ├── sahi_tiler.py                 # Tile slicer, shift_boxes, IoU/IoS, NMM/NMS, SahiTiler
│   ├── engine_onnx.py                # OnnxDetector (standard + OBB + SAHI, configurable pre_nms_topk)
│   ├── quantize.py                   # CalibrationDataReader, S8S8 QDQ, last-12 heuristic, SQNR logger
│   ├── benchmark.py                  # Full-548 resumable atomic evaluator + pycocotools cross-check
│   ├── ingest.py                     # FrameReader & ThreadedFrameIngestor
│   ├── analytics.py                  # ByteIoUTracker, DensityHeatmap, RoiGeofence, TelemetryLogger
│   └── app.py                        # FastAPI + WebSocket backend
├── tests/
│   ├── test_preprocess.py            # 24 tests
│   ├── test_sahi_tiler.py            # 12 tests
│   ├── test_engine.py                # 11 tests (incl. ignored-region & IoF=0.65 boundary tests)
│   └── test_analytics_and_app.py     # 8 tests  (incl. FP32 default & panel rename checks) -> 55 total
├── PROJECT_OVERVIEW.md               # This document (currently untracked)
├── requirements-edge.txt
├── requirements-dev.txt
├── requirements-train.txt
└── .gitignore
```

**`eval_audit_548.json` (generated 2026-12-29):** Confirms `gap_gt_0_005: false` across all 3 non-collapsed models (`FP32 640`: `Δ0.0011/0.0030`, `FP32 960`: `Δ0.0004/0.0015`, `INT8 Mixed`: `Δ0.0005/0.0024`). `ours_ar_small_macro` is `null` on those resumed pre-`9e1d4a5` rows. `sahi_comparison` (capped at `max_det=600`), 548-img `degradation_robustness`, and `scripts/eval_ultralytics_onnx.py` are deferred.

---

## 5. How the System Works End-to-End

```text
Media Source (data/samples/*.mp4|*.jpg OR default: 548 VisDrone-DET val images)
   │
   ▼ FrameReader (src/ingest.py)
Raw BGR uint8 Frame
   │
   ▼ Optional live synthetic haze (0%–70% slider via add_atmospheric_haze)
Scene BGR Frame
   │
   ├──► LEFT PANEL ("Detection only")
   │      OnnxDetector("yolo26n_visdrone_fp32.onnx", enable_clahe=False, conf=0.25)
   │        → letterbox 640×640 → RGB NCHW float32 [0,1]
   │        → ORT session.run() → decode (1,14,8400) → class-offset cv2.dnn.NMSBoxes
   │        → inverse_map_boxes(clip=True) → draw_detections_basic()
   │
   └──► RIGHT PANEL ("Detection + analytics") — default model: FP32 640 (selectable: 960 / INT8 Mixed / OBB)
          1. Optional Adaptive LAB CLAHE (src/preprocess.py, low_threshold=0.48, high_threshold=0.72)
               score = 0.5 * mean(min(B,G,R)/255) + 0.5 * (1 - (P95(L)-P5(L))/255)
               alpha = clip((score - 0.48) / (0.72 - 0.48), 0, 1)
               L_out = (1 - alpha) * L + alpha * CLAHE(L)     [A, B untouched; skipped if alpha == 0]
          2. ONNX Inference (zero PyTorch)
               • Normal: 1 forward pass per frame
               • Deep Scan (SAHI): 640×640 overlapping tiles (20%) + 1 full-frame → NMM (IoS>=0.55)
               • Satellite OBB: decode (1,20,8400) → NMSBoxesRotated → cv2.boxPoints/drawContours
          3. Spatial Analytics (src/analytics.py — currently NO camera-motion compensation!)
               • ByteIoUTracker: 2-stage IoU (high≥0.35, low≥0.15) + damped constant velocity (0.65·v)
               • DensityHeatmap: quarter-res float32 buffer, decay=0.92, Gaussian splat, TURBO colormap
               • RoiGeofence: STATIC image-coordinate normalized polygons (NOT scene-anchored!)
               • TelemetryLogger: 20,000-record ring buffer → CSV / JSON download
   │
   ▼ Base64 JPEG + JSON telemetry over WebSocket (/ws/stream)
Browser Console (frontend/index.html + frontend/app.js)
```

**Critical limitation relevant to the new research goal:** Both `ByteIoUTracker` and `RoiGeofence` operate **purely in 2D image-pixel coordinates**. There is **no** camera-motion compensation (no optical flow / feature matching / RANSAC homography) yet — when a drone pans, rotates, or tilts, tracked boxes drift and static ROI polygons slide off their ground regions. That is Phase 3's core contribution.

---

## 6. Module-by-Module Technical Details

- **`src/preprocess.py`** (`stdlib + numpy + cv2`, lazy `yaml`): Adaptive LAB CLAHE (`compute_haze_contrast_score`, `compute_adaptive_alpha`, `apply_adaptive_clahe`), aspect-ratio-preserving `letterbox` returning frozen `LetterboxMeta` with exact per-axis `scale_x, scale_y` and asymmetric integer padding (`< 1e-3 px` round-trip error), `forward_map_boxes`/`inverse_map_boxes`, `forward_map_obb_boxes`/`inverse_map_obb_boxes`, `obb_to_polygon`/`draw_obb_polygons`, `image_to_nchw_blob`, `PreprocessPipeline`, and seeded synthetic degradations (`add_atmospheric_haze`, `add_motion_blur`, `add_gaussian_noise`, `apply_degradation`).
- **`src/sahi_tiler.py`** (`stdlib + numpy`): Edge-aligned `compute_tile_windows`, `slice_image`, `shift_boxes_to_global`, `compute_iou`/`compute_ios`, `merge_detections` (`NMM` with `union` or `weighted` strategy, or `NMS`; class-aware or class-agnostic), and `SahiTiler`. Default `union` strategy caused severe precision/mAP degradation on dense VisDrone scenes (see Section 8.3).
- **`src/engine_onnx.py`** (`onnxruntime + cv2 + numpy`): `OnnxDetector` auto-detects `input_size`, `task` (`detect`/`obb`), and `num_classes`. Exported YOLO26 ONNX models emit **raw dense anchor tensors** (no embedded NMS node), with sigmoid already applied to class probabilities and box coords in pixel space. Uses class-offset `cv2.dnn.NMSBoxes` / `cv2.dnn.NMSBoxesRotated`. Configurable `pre_nms_topk` (default `3000` for console; `30000` in benchmark at `conf=0.001`) and `max_det=600`.
- **`src/quantize.py`** (`onnx + onnxruntime.quantization`): `VisDroneCalibrationReader` with programmatic `val`/`test-dev` leakage check; `quant_pre_process(..., skip_symbolic_shape=True)`; `S8S8 QDQ` symmetric per-channel quantization across `MinMax` (`n=250`), `Entropy` (`n=24` strided to avoid ORT histogram OOM), `Percentile` (`n=24` strided). Logs `qdq_loss_debug` worst-SQNR tensors **for inspection only**; builds `int8_mixed` using the fixed **`last-12-node heuristic`** (`infer_tail_exclude_nodes(..., last_n_convs=12)`, explicitly labeled `"qdq_debug_used_for_exclusion": false`).
- **`src/benchmark.py`** (`numpy + cv2 + pycocotools + matplotlib`, zero PyTorch):
  - Evaluates **all `548`** VisDrone-DET `val` images by default (`--max-eval-images 0`, `--robust-images 0`, no hard-coded SAHI subset).
  - Parses VisDrone ignored regions (`cat == 0`, `cat == 11`, or `score == 0` in `1..10`) — verified dataset scan across all 548 `val` files found **`38,759`** valid GT boxes, **`1,378`** `cat==0`, **`32`** `cat==11`, `0` `score==0` in `1..10` (`1,410` ignored boxes total).
  - Per-image vectorized matching implementing `pycocotools`' exact IoU-threshold-dependent crowd/ignore rule (`IoF = inter / pred_area >= t` for unmatched detections at each IoU threshold `t`).
  - Independent `pycocotools.cocoeval.COCOeval` cross-check with `maxDets=[1, 100, 600]`, reading precision/recall **directly from `coco_eval.eval["precision"]` / `["recall"]` at `maxDets=600`** (NOT `summarize()`, which reads `maxDets=100`). Skips `COCOeval` when `map50 <= 0.01` (collapsed models).
  - Atomically writes JSON (`*.tmp` → `flush` → `fsync` → `os.replace`) after every model, SAHI, and robustness section.
  - Strict `--resume` checks `model_path`, `model_size_bytes`, `model_mtime_ns`, `num_images`, `conf_threshold`, `iou_threshold`, `max_det`, `pre_nms_topk`, `use_sahi`, `enable_clahe`, and `clahe_low_threshold` before skipping any section.
- **`src/ingest.py`** (`stdlib + numpy + cv2`): `FrameReader` (video, single image, or directory sequence) and `ThreadedFrameIngestor`.
- **`src/analytics.py`** (`stdlib + numpy + cv2`): `ByteIoUTracker`, `DensityHeatmap`, `RoiGeofence`, `TelemetryLogger` (JSON/CSV export), and overlay renderers.
- **`src/app.py`** (`fastapi + uvicorn`): Default `opt_model_key="fp32_640"`, `conf_threshold=0.25`, `intra_op_threads=4`, default ROI `Sector-Alpha`. Routes: `GET /`, `GET /static/*`, `GET /api/status`, `GET /api/telemetry/export?format=json|csv`, `POST /api/upload` (raw bytes + `X-Filename`, no `python-multipart`), `WS /ws/stream`.
- **`scripts/eval_ultralytics_onnx.py`**: Dev-only script to run Ultralytics `val()` independently on the exported `.onnx` file (**not yet executed** because `ultralytics`/`torch` are absent from `.venv`).

---

## 7. Exported Models & Verified ONNX Signatures (`models/export_manifest.json`)

| File (`models/`) | Size | Input | Output | Role |
| :--- | :--- | :--- | :--- | :--- |
| `yolo26n_visdrone_fp32.onnx` | `9.404 MB` | `images [1,3,640,640]` float32 | `output0 [1,14,8400]` (`4 xywh + 10 cls`) | Console default (both panels) |
| `yolo26n_visdrone_960_fp32.onnx` | `9.605 MB` | `images [1,3,960,960]` float32 | `output0 [1,14,18900]` (`4 xywh + 10 cls`) | High-res option |
| `yolo26n_obb_dota_fp32.onnx` | `9.569 MB` | `images [1,3,640,640]` float32 | `output0 [1,20,8400]` (`4 xywh + 15 cls + 1 rad`) | Pretrained DOTAv1 Satellite OBB (extra) |
| `yolo26n_visdrone_int8_minmax.onnx` | `2.942 MB` | `images [1,3,640,640]` float32 | `output0 [1,14,8400]` | Pure S8S8 QDQ (`n=250`, collapsed) |
| `yolo26n_visdrone_int8_entropy.onnx` | `2.942 MB` | `images [1,3,640,640]` float32 | `output0 [1,14,8400]` | Pure S8S8 QDQ (`n=24`, collapsed) |
| `yolo26n_visdrone_int8_percentile.onnx` | `2.942 MB` | `images [1,3,640,640]` float32 | `output0 [1,14,8400]` | Pure S8S8 QDQ (`n=24`, collapsed) |
| `yolo26n_visdrone_int8_mixed.onnx` | `3.008 MB` | `images [1,3,640,640]` float32 | `output0 [1,14,8400]` | Last-12-node heuristic (extra) |
| `yolo26n_visdrone_int8.onnx` | `3.008 MB` | Same as `int8_mixed` | Same as `int8_mixed` | Copy of `int8_mixed` |

---

## 8. Verified Quantitative Results (Exact From Saved JSON Only)

### 8.1 Dataset EDA (`results/eda_summary.json`, `train=6,471` + `val=548`, `test-dev` excluded)
- **Annotations:** `381,963` • **Boxes/image:** mean `54.42`, median `43.0`, P95 `135.0`, max `902`.
- **Small objects:** Native `<32×32 px` = `61.29%`, `<16×16 px` = `26.48%`. After `640×640` letterbox: **`90.74%` `<32×32 px`**, **`68.43%` `<16×16 px`**, **`33.00%` `<8×8 px`**.
- **Class counts (~42× imbalance):** `car` `158,930`, `pedestrian` `88,181`, `motor` `34,533`, `people` `32,184`, `van` `26,931`, `truck` `13,625`, `bicycle` `11,767`, `bus` `6,177`, `tricycle` `5,857`, `awning-tricycle` `3,778`.

### 8.2 Phase 2 PyTorch Training Validation Reference (`models/export_manifest.json`, 548 val images, Ultralytics)
- Schedule (`configs/visdrone_train.yaml`): `640` (`30` ep, `batch=64`, `cache=ram`, `deterministic=false`, `mixup=0`, `copy_paste=0`, `close_mosaic=10`) → warm-start `960` (`15` ep, `batch=16`, `cache=disk`, `close_mosaic=5`).
  - **`baseline_640`:** `mAP@0.5 = 0.2128` | `mAP@0.5:0.95 = 0.1162` | `P = 0.3121` | `R = 0.2583`
  - **`highres (960)`:** `mAP@0.5 = 0.3765` | `mAP@0.5:0.95 = 0.2183` | `P = 0.4875` | `R = 0.3788`
  - *Caveat:* Per-class AP and training loss curves were not saved in `export_manifest.json` (planned for Phase 2 redo).

### 8.3 Full 548-Image Zero-PyTorch ONNX Benchmark (`results/benchmark_summary.json`)
**Exact settings:** `num_images=548`, `valid_gt=38,759`, `ignored_boxes=1,410`, `total_small_gt=26,575` (`<32×32 px`), `warmup=25`, **`conf=0.001`**, **`iou=0.60` (NMS)**, **`max_det=600`**, **`pre_nms_topk=30000`**, `threads=4`.

| Model / Mode | Size | `OURS no_ign` `mAP50 / 50-95` | `OURS with_ign` `mAP50 / 50-95` | `pycocotools no_ign @600` | `pycocotools with_ign @600` | `OURS AR_small` (`coco AR_s@600`) | `T_pre / T_inf / T_post` P50 (ms) | Total `P50 / P95` (ms) | FPS |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`FP32 640`** | `9.404 MB` | `0.1892 / 0.1064` | `0.1920 / 0.1073` | `0.1881 / 0.1034` | `0.1909 / 0.1043` | `0.1536` (`0.0860`) | `5.61 / 25.30 / 2.37` | **`34.36 / 41.19`** | **`28.55`** |
| **`FP32 960`** | `9.605 MB` | **`0.3562 / 0.2064`** | **`0.3637 / 0.2092`** | **`0.3558 / 0.2049`** | **`0.3632 / 0.2078`** | **`0.2924`** (`0.2043`) | `17.82 / 131.82 / 5.60` | `155.92 / 172.00` | `6.34` |
| **`INT8 MinMax`** | `2.942 MB` | `0.0000 / 0.0000` | `0.0000 / 0.0000` | *skipped (≤0.01)* | *skipped (≤0.01)* | `0.0000` | `9.33 / 130.75 / 0.43` | `140.69 / 158.69` | `6.92` |
| **`INT8 Entropy`** | `2.942 MB` | `0.0000 / 0.0000` | `0.0000 / 0.0000` | *skipped (≤0.01)* | *skipped (≤0.01)* | `0.0000` | `9.11 / 132.53 / 0.44` | `141.67 / 221.62` | `6.30` |
| **`INT8 Percentile`** | `2.942 MB` | `0.0000 / 0.0000` | `0.0000 / 0.0000` | *skipped (≤0.01)* | *skipped (≤0.01)* | `0.0000` | `10.67 / 134.13 / 0.43` | `144.94 / 226.97` | `5.80` |
| **`INT8 Mixed (last-12)`** | `3.008 MB` | `0.1737 / 0.0956` | `0.1762 / 0.0965` | `0.1732 / 0.0932` | `0.1757 / 0.0941` | `0.1381` (`0.0723`) | `10.47 / 131.33 / 2.81` | `145.10 / 155.59` | `6.80` |
| **`SAHI-NMM 640`** | `9.404 MB` | **`0.0942 / 0.0512`** | **`0.0953 / 0.0516`** | **`0.0894 / 0.0451`** | **`0.0906 / 0.0455`** | **`0.0760`** (`0.0793`) | `41.90 / 386.99 / 80.96` | **`517.32 / 615.86`** | **`2.13`** |

**Which setting is comparable to Ultralytics?** **`without_ignored_regions`** — Ultralytics' YOLO converter drops VisDrone `cat==0` and `cat==11` boxes during label conversion.  
**`pycocotools` `maxDets=100` vs `600` (`no_ign`):**
- `FP32 640`: `0.1865 / 0.1029` (`@100`) vs `0.1881 / 0.1034` (`@600`)
- `FP32 960`: `0.3535 / 0.2041` (`@100`) vs `0.3558 / 0.2049` (`@600`)

### 8.4 Per-Class `AP@0.5` (`pycocotools_without_ignored @ maxDets=600`, `n=548`, `conf=0.001`)

| Class | `FP32 640` | `FP32 960` | `INT8 Mixed (last-12)` | `SAHI-NMM 640` |
| :--- | :--- | :--- | :--- | :--- |
| `pedestrian` | `0.2368` | `0.4467` | `0.2133` | `0.0268` |
| `people` | `0.0985` | `0.3150` | `0.0769` | `0.0761` |
| `bicycle` | `0.0239` | `0.1265` | `0.0195` | `0.0045` |
| `car` | `0.6387` | `0.7874` | `0.6183` | `0.3190` |
| `van` | `0.1353` | `0.3279` | `0.1391` | `0.1647` |
| `truck` | `0.1809` | `0.3281` | `0.1720` | `0.0249` |
| `tricycle` | `0.0775` | `0.2406` | `0.0749` | `0.0128` |
| `awning-tricycle` | `0.0223` | `0.1104` | `0.0164` | `0.0305` |
| `bus` | `0.2697` | `0.4431` | `0.2452` | `0.2111` |
| `motor` | `0.1978` | `0.4323` | `0.1565` | `0.0239` |

### 8.5 `qdq_loss_debug` Worst-SQNR Tensors (`results/quantization_report.json`) — **Diagnostic Only**
Lowest activation SQNR (dB; lower = worse distortion): `/model.10/m/m.0/attn/Softmax_output_0` (`15.68 dB`), `/model.23/cv3.1/cv3.1.1/cv3.1.1.0/act/Mul_output_0` (`16.45 dB`), `/model.23/cv3.1/cv3.1.1/cv3.1.1.1/act/Mul_output_0` (`20.28 dB`), `/model.23/cv3.1/cv3.1.1/cv3.1.1.0/conv/Conv_output_0` (`20.43 dB`), `/model.22/m.0/m.0.1/attn/Softmax_output_0` (`20.66 dB`).  
**Actual exclusion list used for `int8_mixed` (`"qdq_debug_used_for_exclusion": false`, fixed `"last-12-node heuristic"`):** `/model.23/Sub`, `/model.23/Add_1`, `/model.23/cv3.2/cv3.2.1/cv3.2.1.1/act/Mul`, `/model.23/Add_2`, `/model.23/Sub_1`, `/model.23/cv3.2/cv3.2.2/Conv`, `/model.23/Div_1`, `/model.23/Concat_2`, `/model.23/Concat_1`, `/model.23/Mul_2`, `/model.23/Sigmoid`, `/model.23/Concat_3`.

### 8.6 Missing / Stale Results (DO NOT CITE AS FULL-VAL)
- **CLAHE Degradation Robustness (`degradation_robustness`):** **NOT yet present** in the new `548`-image `results/benchmark_summary.json`. The PNG currently on disk (`results/benchmark_degradation_robustness.png`, timestamp `19:44`) is **stale** from an earlier **40-image subset at `conf=0.05`** (not reproduced here as headline metrics).
- **`results/eval_audit_548.json`:** **NOT generated yet** (writes at end of `src/benchmark.py` after `degradation_robustness`).
- **`scripts/eval_ultralytics_onnx.py`:** **NOT run yet** (needs `ultralytics` in Colab or separate dev venv).

---

## 9. Honest Negative Findings, Gaps & Unexplained Discrepancies

1. **`SAHI-NMM 640` performed catastrophically worse than full-frame on all 548 images:** `mAP@0.5` collapsed **`0.1892 → 0.0942` (`−50.2%`)**, `AR_small` collapsed **`0.1536 → 0.0760` (`−50.5%`)**, and latency spiked **15×** (`34.4 → 517.3 ms`, `2.1 FPS`). Root cause hypothesis to test in Phase 2: `merge_strategy="union"` with `match_metric="ios"` at `0.50` aggressively merges dense overlapping `conf=0.001` predictions into giant boxes (also explaining why `pedestrian`/`car`/`motor` collapsed far more than `van`/`bus`!).
2. **`SAHI-NMM 640` `OURS` vs. `pycocotools` gap exceeds `0.005`:**
   - `FP32 640`: `ΔmAP50=+0.0011`, `ΔmAP50-95=+0.0030` (both `≤ 0.005` ✅)
   - `FP32 960`: `ΔmAP50=+0.0004`, `ΔmAP50-95=+0.0015` (both `≤ 0.005` ✅)
   - `INT8 Mixed`: `ΔmAP50=+0.0005`, `ΔmAP50-95=+0.0024` (both `≤ 0.005` ✅)
   - **`SAHI-NMM 640`:** `ΔmAP50=+0.0048`, **`ΔmAP50-95=+0.0061` (> `0.005` ⚠️)** — uninvestigated yet; likely because `predict_sahi()` merges multiple tiles without applying a final `max_det=600` cap, while `pycocotools` truncates at `maxDets=600`.
3. **`OURS AR_small` vs. `pycocotools AR_small@600` differ in definition:** `0.1536` vs. `0.0860` on `FP32 640` (`0.2924` vs. `0.2043` on `FP32 960`). `OURS` pools all small GTs across classes without `maxDets` per-image cap; `pycocotools` macro-averages per-class recall at `maxDets=600`. Always specify which definition is cited.
4. **Pure `S8S8` INT8 collapsed to `0.0000` mAP** across all 3 calibration methods (`MinMax`, `Entropy`, `Percentile`). Last-12-node heuristic (`int8_mixed`) recovered `0.1737` `mAP@0.5` (**−0.0155 / −8.2% relative** vs. `0.1892` FP32), **not** "near lossless" as an earlier 60-image run suggested.
5. **INT8 Mixed is ~4.2× slower than FP32 640 on this non-VNNI laptop CPU:** `145.10 ms` (`6.8 FPS`) vs. `34.36 ms` (`28.6 FPS`) — dequant/requant overhead dominates without AVX-512 VNNI. *(This is why the console default was switched back to `FP32 640`.)*
6. **ONNX `FP32 640` (`0.1892 / 0.1064`) vs. Phase 2 PyTorch `val` (`0.2128 / 0.1162`):** Gap of `~0.0236 mAP@0.5` (`0.0098 mAP@0.5:0.95`) — NOT yet conclusively isolated because `scripts/eval_ultralytics_onnx.py` hasn't run yet. Likely contributors: Ultralytics defaults (`iou=0.70`, `rect=True` minimal padding, `max_det=300`) vs. our square `640×640` letterbox + `iou=0.60`.
7. **Old 60-image alphabetical subset was severely biased:** Earlier runs on the first 60 val frames inflated `FP32 640` from `0.1892 → 0.3163` (+67% relative!).
8. **`quantization_report.json` manual provenance edit:** Commit `92eaf73` added `"exclusion_method": "last-12-node heuristic"` and `"qdq_debug_used_for_exclusion": false` by hand (no metrics changed). Ideally regenerate via `python -m src.quantize` so nothing in `results/` is hand-edited.
9. **Console UI still uses CDN Tailwind & Chart.js** (requires internet; offline bundling planned for Phase 4).
10. **Core research question (camera-motion compensation) is NOT implemented yet:** Tracker and ROI geofence are still purely 2D image-space; VisDrone-MOT & TrackEval are not integrated yet.

---

## 10. Console API, Tests & Commands

### FastAPI Endpoints (`src/app.py`)
- `GET /` → serves `frontend/index.html` (`Detection only` vs `Detection + analytics`, default `fp32_640`, `conf=0.25`)
- `GET /static/*` → `frontend/` assets
- `GET /api/status` → available models, sources, active settings, ROI zones, buffered telemetry count
- `GET /api/telemetry/export?format=json|csv` → downloads `aeroedge_telemetry.json` or `.csv`
- `POST /api/upload` → raw binary body upload with `X-Filename` header saved to `data/samples/`
- `WS /ws/stream` → streams base64 Left/Right JPEGs, stage timings, rolling `P50`/`P95`/`FPS`, `haze_score`, `clahe_alpha`, `alerts`; accepts `play`, `pause`, `step`, `deep_scan_sahi`, `toggle_clahe`, `toggle_heatmap`, `toggle_obb`, `set_opt_model`, `set_conf`, `set_haze`, `switch_source`, `set_roi`, `clear_roi`, `reset_telemetry`.

### Automated Tests (`tests/`, 55 tests total; last run green on branch `phase1-honesty`)
- `test_preprocess.py` (24), `test_sahi_tiler.py` (12), `test_engine.py` (11 — includes ignored-region `pycocotools` agreement and `IoF=0.65` threshold-boundary tests), `test_analytics_and_app.py` (8 — includes `fp32_640` default & panel rename checks).

### Exact PowerShell Commands (`c:\AeroEdge Project`)
```powershell
# Run full test suite (zero PyTorch)
.\.venv\Scripts\python.exe -m pytest tests -v

# Launch Split-Screen Mission Console
.\.venv\Scripts\python.exe -m uvicorn src.app:app --host 127.0.0.1 --port 8000

# Resume full 548-image benchmark (skips 6 completed models + SAHI, runs CLAHE robustness + eval_audit_548.json)
.\.venv\Scripts\python.exe -u -m src.benchmark `
  --val-dir 'data\visdrone\VisDrone2019-DET-val' `
  --max-eval-images 0 --robust-images 0 --warmup 25 `
  --conf 0.001 --iou 0.60 --max-det 600 --pre-nms-topk 30000 `
  --threads 4 --resume

# Independent Ultralytics ONNX val (run in Colab / separate training venv with ultralytics)
python scripts/eval_ultralytics_onnx.py --model models/yolo26n_visdrone_fp32.onnx --imgsz 640 --conf 0.001 --iou 0.60 --max-det 600 --out results/ultralytics_onnx_val_640.json
```

---

## 11. Git History & Uncommitted State (`phase1-honesty`)

| Commit | Branch | Summary |
| :--- | :--- | :--- |
| `ff56dbd` | `main` | Phase 1 scaffold, `preprocess.py`, `test_preprocess.py`, EDA notebook |
| `41e8895` | `main` | VisDrone EDA plots, `eda_summary.json`, `calibration_candidates_train.txt` |
| `dad4ba0` | `main` | `sahi_tiler.py`, `test_sahi_tiler.py`, training config & notebook |
| `2286e66`–`fc83eff` | `main` | Colab T4 schedule tuning (`30ep 640` + `15ep 960`, `batch=64@640`) |
| `346ed73` | `main` | Phase 2 PyTorch metrics (`640`/`960`) & `models/export_manifest.json` |
| `c2a8659` | `main` | `engine_onnx.py`, `quantize.py`, `benchmark.py`, `test_engine.py`, old 60-img charts |
| `0b374fa` | `main` | `ingest.py`, `analytics.py`, `app.py`, `frontend/{index.html,app.js}`, Phase 4 tests |
| `60e5ffe` | `phase1-honesty` | Default console to `FP32 640`, rename panels `"Detection only"` / `"Detection + analytics"` |
| `92eaf73` | `phase1-honesty` | Label `int8_mixed` honestly as `"last-12-node heuristic"` (not `qdq_loss_debug`-guided) |
| `a723cb3` | `phase1-honesty` | Full 548-val eval, ignored-region IoF rule, `pycocotools` cross-check `@maxDets=600`, `eval_ultralytics_onnx.py` |
| `404aab7` | `phase1-honesty` | Vectorized IoU/IoF matching, live flushed progress, `IoF=0.65` boundary test |
| `0240745` | `phase1-honesty` | Flush `OURS` before `pycocotools`, skip `COCOeval` on collapsed `≤0.01` mAP models |
| `e532e1e` | `phase1-honesty` | Atomic JSON saves (`tmp`+`fsync`+`os.replace`) & strict `--resume` signature checking |

**Uncommitted working-tree files right now:**
- Modified: `results/benchmark_summary.json` (contains the completed 548-image 6-model + SAHI results; missing `degradation_robustness`), `results/benchmark_pareto.png`, `results/benchmark_latency_breakdown.png`, `results/benchmark_sahi_ar_small.png`.
- Untracked: `PROJECT_OVERVIEW.md` (this file).
- Stale vs. new run: `results/benchmark_degradation_robustness.png` (from old 40-image run, pending `--resume` completion).
