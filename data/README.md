# AeroEdge Data Directory

## Directory Layout

- `data/calibration/` — 200–300 representative images sampled **strictly from `train`/`val`** splits for ONNX Static `INT8` quantization (Phase 3).
- `data/samples/` — Public unseen drone videos and satellite harbor/airfield tiles for live demos and benchmarking.
- `data/visdrone/` — Optional local copy of **VisDrone2019-DET** (git-ignored).

## VisDrone2019-DET Dataset

- **Official splits:** 6,471 `train` / 548 `val` / 1,610 `test-dev` images across 10 target classes:
  `pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, `motor`.
- **Raw annotation format** (`*.txt`, CSV per line):
  `bbox_left, bbox_top, bbox_width, bbox_height, score, object_category, truncation, occlusion`
  - Category `0` = ignored regions (excluded)
  - Categories `1..10` = the 10 valid target classes
  - Category `11` = others (excluded)
- **YOLO-converted format** (`labels/train/*.txt`, `labels/val/*.txt`):
  `class_id x_center y_center width height` (normalized `[0, 1]`, `class_id` in `0..9`).

`notebooks/01_visdrone_eda.ipynb` supports **both** raw VisDrone and YOLO-converted directory layouts and runs cleanly on Google Colab without needing to download the dataset locally.

## Calibration Leakage Guardrail

> **Never place `test-dev` images inside `data/calibration/`.**  
> All INT8 calibration images and exploratory statistics used for threshold tuning must come strictly from `train` or `val`.

## DOTAv1 (Satellite OBB Mode)

Used via pretrained `yolo26n-obb` weights (Phase 2) for rotated aerial/satellite targets (`plane`, `ship`, `storage-tank`, `harbor`, etc.). Academic/non-commercial use only.
