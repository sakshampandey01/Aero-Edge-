"""Smoke & contract tests for AeroEdge ONNX engine, quantizer, and evaluator."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.benchmark import GroundTruthSample, evaluate_predictions, evaluate_with_pycocotools
from src.engine_onnx import (
    DOTA_OBB_CLASSES,
    VISDRONE_CLASSES,
    ObbDetectionSet,
    OnnxDetector,
    decode_obb_output,
    decode_standard_output,
)
from src.preprocess import draw_obb_polygons, letterbox
from src.quantize import verify_no_calibration_leakage
from src.sahi_tiler import DetectionSet, SahiTiler

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"


# ---------------------------------------------------------------------------
# 1. Zero-PyTorch runtime isolation guardrails
# ---------------------------------------------------------------------------


def test_zero_pytorch_imports_in_engine_onnx() -> None:
    code = (
        "import sys; import src.engine_onnx; "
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
# 2. Raw ONNX decoder unit tests
# ---------------------------------------------------------------------------


def test_decode_standard_output_and_nms() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    _, meta = letterbox(frame, target_size=(640, 640))

    raw = np.zeros((1, 14, 4), dtype=np.float32)
    # Two overlapping class-3 (car) anchors -> NMS should collapse to 1
    raw[0, :4, 0] = [320.0, 320.0, 60.0, 40.0]
    raw[0, 4 + 3, 0] = 0.85
    raw[0, :4, 1] = [322.0, 321.0, 60.0, 40.0]
    raw[0, 4 + 3, 1] = 0.72
    # One distinct class-0 (pedestrian) anchor -> preserved
    raw[0, :4, 2] = [100.0, 260.0, 20.0, 40.0]
    raw[0, 4 + 0, 2] = 0.65
    # Below threshold -> dropped
    raw[0, :4, 3] = [500.0, 300.0, 30.0, 30.0]
    raw[0, 4 + 1, 3] = 0.10

    det = decode_standard_output(raw, meta, conf_threshold=0.25, iou_threshold=0.45)
    assert len(det) == 2
    assert set(det.class_ids.tolist()) == {0, 3}
    assert np.all(det.boxes[:, [0, 2]] >= 0.0) and np.all(det.boxes[:, [0, 2]] <= 1280.0)
    assert np.all(det.boxes[:, [1, 3]] >= 0.0) and np.all(det.boxes[:, [1, 3]] <= 720.0)


def test_decode_obb_output_preserves_angle_and_renders() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    _, meta = letterbox(frame, target_size=(640, 640))

    raw = np.zeros((1, 20, 2), dtype=np.float32)
    raw[0, :4, 0] = [320.0, 320.0, 80.0, 24.0]
    raw[0, 4 + 1, 0] = 0.91  # ship
    raw[0, 19, 0] = 0.52     # ~30 deg radians

    raw[0, :4, 1] = [150.0, 260.0, 40.0, 40.0]
    raw[0, 4 + 0, 1] = 0.77  # plane
    raw[0, 19, 1] = -0.40

    obb = decode_obb_output(raw, meta, num_classes=15, conf_threshold=0.25)
    assert isinstance(obb, ObbDetectionSet)
    assert len(obb) == 2
    assert obb.boxes_xywhr[0, 4] == pytest.approx(0.52, abs=1e-4)

    rendered = draw_obb_polygons(frame, obb.boxes_xywhr)
    assert rendered.shape == frame.shape
    assert np.any(rendered != frame)


# ---------------------------------------------------------------------------
# 3. Live smoke tests against exported Phase 2 ONNX models
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "expected_task", "expected_size", "expected_classes"),
    [
        ("yolo26n_visdrone_fp32.onnx", "detect", (640, 640), VISDRONE_CLASSES),
        ("yolo26n_visdrone_960_fp32.onnx", "detect", (960, 960), VISDRONE_CLASSES),
        ("yolo26n_obb_dota_fp32.onnx", "obb", (640, 640), DOTA_OBB_CLASSES),
    ],
)
def test_exported_onnx_models_smoke(
    filename: str,
    expected_task: str,
    expected_size: tuple[int, int],
    expected_classes: tuple[str, ...],
) -> None:
    model_path = MODELS_DIR / filename
    if not model_path.exists():
        pytest.skip(f"{filename} not present locally")

    det = OnnxDetector(model_path, conf_threshold=0.25)
    assert det.task == expected_task
    assert det.input_size == expected_size
    assert det.class_names == expected_classes

    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    out = det.predict(frame, enable_clahe=True)
    assert out.timings.pre_ms >= 0.0
    assert out.timings.inf_ms > 0.0
    assert out.timings.post_ms >= 0.0
    assert out.timings.total_ms == pytest.approx(
        out.timings.pre_ms + out.timings.inf_ms + out.timings.post_ms, abs=1e-3
    )

    if expected_task == "detect":
        assert isinstance(out.detections, DetectionSet)
    else:
        assert isinstance(out.detections, ObbDetectionSet)


def test_onnx_detector_sahi_integration() -> None:
    model_path = MODELS_DIR / "yolo26n_visdrone_fp32.onnx"
    if not model_path.exists():
        pytest.skip("yolo26n_visdrone_fp32.onnx not present locally")

    det = OnnxDetector(model_path, conf_threshold=0.35)
    frame = np.full((900, 1400, 3), 110, dtype=np.uint8)
    tiler = SahiTiler(tile_size=(640, 640), overlap_ratio=0.20)
    out = det.predict_sahi(frame, tiler=tiler, enable_clahe=False)
    assert isinstance(out.detections, DetectionSet)
    assert out.timings.inf_ms > 0.0


# ---------------------------------------------------------------------------
# 4. Calibration leakage guardrail & pure-NumPy evaluator sanity
# ---------------------------------------------------------------------------


def test_calibration_leakage_guardrail(tmp_path: Path) -> None:
    calib_dir = tmp_path / "calib"
    val_dir = tmp_path / "val"
    calib_dir.mkdir()
    val_dir.mkdir()

    ok_file = calib_dir / "0000001_train.jpg"
    ok_file.write_bytes(b"img")
    verify_no_calibration_leakage([ok_file], forbidden_dirs=[val_dir])

    leaked_val = calib_dir / "overlap.jpg"
    leaked_val.write_bytes(b"img")
    (val_dir / "overlap.jpg").write_bytes(b"img")
    with pytest.raises(ValueError, match="leakage"):
        verify_no_calibration_leakage([leaked_val], forbidden_dirs=[val_dir])

    leaked_test = calib_dir / "visdrone_test-dev_001.jpg"
    leaked_test.write_bytes(b"img")
    with pytest.raises(ValueError, match="test-dev"):
        verify_no_calibration_leakage([leaked_test], forbidden_dirs=[val_dir])


def test_evaluate_predictions_perfect_score() -> None:
    gt = [
        GroundTruthSample(
            image_path=Path("dummy.jpg"),
            boxes=np.array(
                [
                    [10.0, 10.0, 30.0, 30.0],    # 20x20 (< 32x32 small!)
                    [100.0, 100.0, 200.0, 180.0],
                ],
                dtype=np.float32,
            ),
            class_ids=np.array([0, 3], dtype=np.int64),
        )
    ]
    preds = [
        DetectionSet(
            boxes=gt[0].boxes.copy(),
            scores=np.array([0.95, 0.90], dtype=np.float32),
            class_ids=gt[0].class_ids.copy(),
        )
    ]
    metrics = evaluate_predictions(gt, preds)
    assert metrics["map50"] == pytest.approx(1.0)
    assert metrics["map50_95"] == pytest.approx(1.0)
    assert metrics["ar_small"] == pytest.approx(1.0)
    assert metrics["total_small_gt"] == 1


def test_ignored_regions_and_pycocotools_agreement() -> None:
    """Custom evaluator matches pycocotools eval['precision'] at maxDets=600."""
    gt = [
        GroundTruthSample(
            image_path=Path("img1.jpg"),
            boxes=np.array(
                [
                    [10.0, 10.0, 50.0, 50.0],     # class 0
                    [100.0, 100.0, 180.0, 160.0], # class 3
                    [200.0, 200.0, 220.0, 220.0], # class 3 (small)
                ],
                dtype=np.float32,
            ),
            class_ids=np.array([0, 3, 3], dtype=np.int64),
            ignored_boxes=np.array(
                [
                    [300.0, 300.0, 420.0, 420.0],  # ignored region (cat=0)
                ],
                dtype=np.float32,
            ),
            width=640,
            height=480,
        )
    ]
    preds = [
        DetectionSet(
            boxes=np.array(
                [
                    [12.0, 12.0, 50.0, 50.0],     # TP class 0 (high IoU)
                    [100.0, 100.0, 180.0, 160.0], # TP class 3 (exact)
                    [310.0, 310.0, 370.0, 370.0], # inside ignored box (IoF=1.0), ranked ABOVE 2nd TP
                    [200.0, 200.0, 220.0, 220.0], # 2nd TP class 3 (small) -> affected by ignored box!
                    [500.0, 50.0, 550.0, 100.0],  # real FP class 3
                ],
                dtype=np.float32,
            ),
            scores=np.array([0.95, 0.90, 0.85, 0.70, 0.40], dtype=np.float32),
            class_ids=np.array([0, 3, 3, 3, 3], dtype=np.int64),
        )
    ]

    for ign in (False, True):
        ours = evaluate_predictions(gt, preds, ignore_regions=ign)
        coco = evaluate_with_pycocotools(gt, preds, ignore_regions=ign)
        assert abs(float(ours["map50"]) - float(coco["map50_max600"])) <= 0.005
        assert abs(float(ours["map50_95"]) - float(coco["map50_95_max600"])) <= 0.005

    # Ignoring the high-scoring prediction inside the ignored region must raise AP
    ours_no = evaluate_predictions(gt, preds, ignore_regions=False)
    ours_ig = evaluate_predictions(gt, preds, ignore_regions=True)
    assert float(ours_ig["map50"]) > float(ours_no["map50"])


def test_ignored_region_iou_threshold_boundary() -> None:
    """IoF=0.65 box must be ignored at t=0.50/0.60 and penalized as FP at t>=0.70."""
    gt = [
        GroundTruthSample(
            image_path=Path("img_b.jpg"),
            boxes=np.array(
                [
                    [0.0, 0.0, 40.0, 40.0],    # TP #1
                    [100.0, 0.0, 140.0, 40.0], # TP #2 (ranked below partial-ignore box)
                ],
                dtype=np.float32,
            ),
            class_ids=np.array([3, 3], dtype=np.int64),
            # Ignored box covers x=[200..265], y=[200..300] (65% of pred [200..300, 200..300])
            ignored_boxes=np.array([[200.0, 200.0, 265.0, 300.0]], dtype=np.float32),
            width=400,
            height=400,
        )
    ]
    preds = [
        DetectionSet(
            boxes=np.array(
                [
                    [0.0, 0.0, 40.0, 40.0],     # exact TP #1 (score 0.95)
                    [200.0, 200.0, 300.0, 300.0], # IoF=0.65 with ignored region (score 0.85)
                    [100.0, 0.0, 140.0, 40.0],  # exact TP #2 (score 0.70)
                ],
                dtype=np.float32,
            ),
            scores=np.array([0.95, 0.85, 0.70], dtype=np.float32),
            class_ids=np.array([3, 3, 3], dtype=np.int64),
        )
    ]

    ours_ig = evaluate_predictions(gt, preds, ignore_regions=True)
    coco_ig = evaluate_with_pycocotools(gt, preds, ignore_regions=True)
    # At IoU=0.50 (IoF 0.65 >= 0.50), box is ignored -> AP@0.5 == 1.0
    assert ours_ig["map50"] == pytest.approx(1.0)
    assert coco_ig["map50_max600"] == pytest.approx(1.0)
    # Across 0.50..0.95, box becomes FP at t>=0.70 -> AP@0.5:0.95 strictly < 1.0 and matches pycocotools
    assert float(ours_ig["map50_95"]) < 1.0
    assert abs(float(ours_ig["map50_95"]) - float(coco_ig["map50_95_max600"])) <= 0.005


def test_ar_small_micro_vs_macro() -> None:
    """Common class with 9 hits + rare class with 1 miss -> micro=0.9, macro=0.5."""
    boxes_common = [[i * 30.0, 0.0, i * 30.0 + 20.0, 20.0] for i in range(9)]
    box_rare = [[0.0, 100.0, 20.0, 120.0]]
    gt = [
        GroundTruthSample(
            image_path=Path("ar.jpg"),
            boxes=np.asarray(boxes_common + box_rare, dtype=np.float32),
            class_ids=np.asarray([3] * 9 + [7], dtype=np.int64),
            width=400,
            height=400,
        )
    ]
    preds = [
        DetectionSet(
            boxes=np.asarray(boxes_common, dtype=np.float32),
            scores=np.full((9,), 0.9, dtype=np.float32),
            class_ids=np.full((9,), 3, dtype=np.int64),
        )
    ]
    m = evaluate_predictions(gt, preds, ignore_regions=False)
    assert m["ar_small_micro"] == pytest.approx(0.9)
    assert m["ar_small_macro"] == pytest.approx(0.5)


def test_predict_sahi_enforces_max_det_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """predict_sahi() must cap merged detections at self.max_det."""
    model_path = MODELS_DIR / "yolo26n_visdrone_fp32.onnx"
    if not model_path.exists():
        pytest.skip("yolo26n_visdrone_fp32.onnx not present locally")

    from src.engine_onnx import InferenceOutput, StageTimings
    from src.preprocess import letterbox

    det = OnnxDetector(model_path, max_det=2)
    frame = np.zeros((900, 900, 3), dtype=np.uint8)
    _, meta = letterbox(frame, target_size=(640, 640))

    def fake_predict(bgr: np.ndarray, **_: object) -> InferenceOutput:
        # Return 5 disjoint detections per call
        boxes = np.array(
            [[10 + i * 60, 10, 40 + i * 60, 40] for i in range(5)],
            dtype=np.float32,
        )
        scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5], dtype=np.float32)
        cls = np.zeros((5,), dtype=np.int64)
        return InferenceOutput(
            detections=DetectionSet(boxes=boxes, scores=scores, class_ids=cls),
            timings=StageTimings(0.1, 0.1, 0.1, 0.3),
            meta=meta,
        )

    monkeypatch.setattr(det, "predict", fake_predict)
    out = det.predict_sahi(frame, tiler=SahiTiler(tile_size=(640, 640), overlap_ratio=0.20))
    assert isinstance(out.detections, DetectionSet)
    assert len(out.detections) == 2
    assert float(out.detections.scores[0]) >= float(out.detections.scores[1])
