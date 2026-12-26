"""Static INT8 (S8S8 QDQ) quantization pipeline & loss debugger for AeroEdge.

DEV-TIME TOOL (zero PyTorch required; requires ``onnx`` + ``onnxruntime``):
1. ``VisDroneCalibrationReader`` feeds 200-300 representative images sampled
   strictly from ``train`` (programmatic leakage guard rejects ``val`` /
   ``test-dev`` filenames!).
2. Runs ``quant_pre_process`` shape inference before quantization.
3. Sweeps ``MinMax``, ``Entropy``, and ``Percentile`` (99.99%) calibration
   methods producing ``S8S8`` QDQ static INT8 ONNX models.
4. Logs ``qdq_loss_debug`` tensor SQNR diagnostics (for inspection only) and
   separately builds a **last-12-node heuristic** mixed-precision INT8/FP32
   variant keeping the final 12 eligible detection-head ops in FP32.

Usage:
    python -m src.quantize \\
        --model models/yolo26n_visdrone_fp32.onnx \\
        --calib-dir data/calibration \\
        --val-dir data/visdrone/VisDrone2019-DET-val/images \\
        --methods minmax entropy percentile
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    qdq_loss_debug,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from src.preprocess import ClaheConfig, PreprocessConfig, PreprocessPipeline

# ---------------------------------------------------------------------------
# Constants & helpers
# ---------------------------------------------------------------------------

CALIB_METHODS: dict[str, CalibrationMethod] = {
    "minmax": CalibrationMethod.MinMax,
    "entropy": CalibrationMethod.Entropy,
    "percentile": CalibrationMethod.Percentile,
}

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def list_calibration_images(calib_dir: Path, max_samples: int = 300) -> list[Path]:
    """Return sorted calibration image paths from ``calib_dir``."""
    if not calib_dir.exists():
        raise FileNotFoundError(f"Calibration directory does not exist: {calib_dir}")
    paths = sorted(
        p for p in calib_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not paths:
        raise ValueError(
            f"No calibration images found in {calib_dir}. "
            "Populate 200-300 train-only images before running quantization."
        )
    if max_samples > 0:
        paths = paths[:max_samples]
    return paths


def verify_no_calibration_leakage(
    calib_paths: Sequence[Path],
    forbidden_dirs: Iterable[Path] = (),
) -> None:
    """Abort if any calibration filename matches ``val`` or ``test-dev`` splits."""
    forbidden_names: set[str] = set()
    for d in forbidden_dirs:
        if d.exists():
            for p in d.iterdir():
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    forbidden_names.add(p.name.lower())

    for p in calib_paths:
        lower_name = p.name.lower()
        if "test-dev" in lower_name or "test_dev" in lower_name:
            raise ValueError(f"Calibration leakage detected (test-dev file): {p.name}")
        if lower_name in forbidden_names:
            raise ValueError(
                f"Calibration leakage detected: '{p.name}' overlaps forbidden eval split!"
            )


# ---------------------------------------------------------------------------
# CalibrationDataReader (reuses AeroEdge PreprocessPipeline verbatim)
# ---------------------------------------------------------------------------


class VisDroneCalibrationReader(CalibrationDataReader):
    """Feeds preprocessed NCHW float32 tensors to ONNX Runtime calibrators."""

    def __init__(
        self,
        image_paths: Sequence[Path],
        input_name: str,
        input_size: tuple[int, int] = (640, 640),
        enable_clahe: bool = False,
        forbidden_dirs: Iterable[Path] = (),
    ) -> None:
        if not image_paths:
            raise ValueError("image_paths must not be empty.")
        verify_no_calibration_leakage(image_paths, forbidden_dirs=forbidden_dirs)

        self.image_paths = list(image_paths)
        self.input_name = str(input_name)
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.enable_clahe = bool(enable_clahe)
        self.pipeline = PreprocessPipeline(
            PreprocessConfig(
                input_size=self.input_size,
                normalize=True,
                clahe=ClaheConfig(enabled=self.enable_clahe),
            )
        )
        self._iter = iter(self.image_paths)

    def get_next(self) -> dict[str, np.ndarray] | None:
        while True:
            try:
                path = next(self._iter)
            except StopIteration:
                return None
            bgr = cv2.imread(str(path))
            if bgr is None:
                continue
            blob = self.pipeline(bgr, enable_clahe=self.enable_clahe).blob
            return {self.input_name: blob}

    def rewind(self) -> None:
        self._iter = iter(self.image_paths)


def _inspect_model_input(model_path: Path) -> tuple[str, tuple[int, int]]:
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    h = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 640
    w = int(inp.shape[3]) if isinstance(inp.shape[3], int) else 640
    return inp.name, (h, w)


# ---------------------------------------------------------------------------
# Quantization & QDQ loss debugging
# ---------------------------------------------------------------------------


def prepare_preprocessed_model(fp32_path: Path, output_dir: Path) -> Path:
    """Run ONNX Runtime ``quant_pre_process`` shape inference & optimization."""
    output_dir.mkdir(parents=True, exist_ok=True)
    prep_path = output_dir / f"{fp32_path.stem}_prep.onnx"
    quant_pre_process(
        input_model_path=str(fp32_path),
        output_model_path=str(prep_path),
        skip_symbolic_shape=True,
    )
    return prep_path


def find_high_error_nodes(
    fp32_path: Path,
    int8_path: Path,
    calib_paths: Sequence[Path],
    input_name: str,
    input_size: tuple[int, int],
    max_debug_samples: int = 16,
    top_k: int = 8,
    enable_clahe: bool = False,
) -> list[dict[str, float | str]]:
    """Run ``qdq_loss_debug`` to rank activations with the worst QDQ SNR error."""
    sample_paths = list(calib_paths[:max_debug_samples])
    reader_fp32 = VisDroneCalibrationReader(
        sample_paths, input_name=input_name, input_size=input_size, enable_clahe=enable_clahe
    )
    reader_qdq = VisDroneCalibrationReader(
        sample_paths, input_name=input_name, input_size=input_size, enable_clahe=enable_clahe
    )

    tmp_dir = int8_path.parent / "_qdq_debug_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    aug_fp32 = str(tmp_dir / "fp32_aug.onnx")
    aug_qdq = str(tmp_dir / "qdq_aug.onnx")

    try:
        fp32_model = qdq_loss_debug.modify_model_output_intermediate_tensors(
            str(fp32_path), aug_fp32
        )
        qdq_model = qdq_loss_debug.modify_model_output_intermediate_tensors(
            str(int8_path), aug_qdq
        )

        # Save augmented models if function returned model protobufs
        if isinstance(fp32_model, onnx.ModelProto):
            onnx.save(fp32_model, aug_fp32)
        if isinstance(qdq_model, onnx.ModelProto):
            onnx.save(qdq_model, aug_qdq)

        fp32_acts = qdq_loss_debug.collect_activations(aug_fp32, reader_fp32)
        qdq_acts = qdq_loss_debug.collect_activations(aug_qdq, reader_qdq)

        matched = qdq_loss_debug.create_activation_matching(qdq_acts, fp32_acts)
        errors = qdq_loss_debug.compute_activation_error(matched)

        ranked: list[dict[str, float | str]] = []
        for tensor_name, err_info in errors.items():
            qdq_err = err_info.get("qdq_err", float("nan"))
            if isinstance(qdq_err, (list, tuple, np.ndarray)):
                val = float(np.mean(qdq_err))
            else:
                val = float(qdq_err)
            ranked.append({"tensor": str(tensor_name), "qdq_err": round(val, 6)})

        # Lowest SQNR / highest distortion first (ORT reports SQNR in dB; lower = worse)
        ranked.sort(key=lambda item: float(item["qdq_err"]))
        return ranked[:top_k]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def infer_tail_exclude_nodes(model_path: Path, last_n_convs: int = 6) -> list[str]:
    """Select final detection-head Conv/Add/Mul/Concat nodes for mixed precision."""
    model = onnx.load(str(model_path))
    candidates = [
        node.name
        for node in model.graph.node
        if node.name and node.op_type in ("Conv", "Mul", "Add", "Concat", "Sub", "Div", "Sigmoid")
    ]
    return candidates[-last_n_convs:] if last_n_convs > 0 else []


def quantize_model_static_s8s8(
    prep_model_path: Path,
    output_path: Path,
    calib_reader: VisDroneCalibrationReader,
    method_name: str = "minmax",
    percentile: float = 99.99,
    nodes_to_exclude: Sequence[str] | None = None,
    per_channel: bool = True,
) -> Path:
    """Quantize a pre-processed FP32 ONNX model to Static ``S8S8`` QDQ INT8."""
    key = method_name.lower()
    if key not in CALIB_METHODS:
        raise ValueError(
            f"Unsupported calibration method '{method_name}'. Choose from {list(CALIB_METHODS)}."
        )

    calib_reader.rewind()
    extra_options: dict[str, object] = {
        "ActivationSymmetric": True,
        "WeightSymmetric": True,
    }
    if key == "percentile":
        extra_options["CalibMovingAverage"] = False
        extra_options["CalibStridedMinMax"] = False
        extra_options["Percentile"] = float(percentile)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_static(
        model_input=str(prep_model_path),
        model_output=str(output_path),
        calibration_data_reader=calib_reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=bool(per_channel),
        calibrate_method=CALIB_METHODS[key],
        nodes_to_exclude=list(nodes_to_exclude) if nodes_to_exclude else None,
        extra_options=extra_options,
    )
    return output_path


def run_quantization_sweep(
    model_path: Path,
    calib_dir: Path,
    methods: Sequence[str] = ("minmax", "entropy", "percentile"),
    max_samples: int = 250,
    hist_samples: int = 24,
    enable_clahe: bool = False,
    forbidden_dirs: Iterable[Path] = (),
    include_mixed_precision: bool = True,
    report_path: Path = Path("results/quantization_report.json"),
) -> dict[str, object]:
    """Run full S8S8 QDQ calibration sweep + optional mixed-precision head fallback."""
    calib_paths = list_calibration_images(calib_dir, max_samples=max_samples)
    input_name, input_size = _inspect_model_input(model_path)

    # Uniformly stride across the full train-only set for histogram calibrators
    # (Entropy / Percentile) to avoid ORT intermediate-tensor OOM on edge laptops.
    if hist_samples > 0 and len(calib_paths) > hist_samples:
        stride_idx = np.linspace(0, len(calib_paths) - 1, num=hist_samples, dtype=int)
        hist_paths = [calib_paths[int(i)] for i in stride_idx]
    else:
        hist_paths = list(calib_paths)

    tmp_prep_dir = model_path.parent / "_quant_prep"
    prep_path = prepare_preprocessed_model(model_path, tmp_prep_dir)

    fp32_mb = model_path.stat().st_size / (1024 * 1024)
    report: dict[str, object] = {
        "source_model": str(model_path),
        "fp32_size_mb": round(fp32_mb, 3),
        "input_name": input_name,
        "input_size": list(input_size),
        "num_calibration_images": len(calib_paths),
        "num_histogram_calibration_images": len(hist_paths),
        "clahe_during_calibration": enable_clahe,
        "variants": {},
    }

    stem = model_path.stem.replace("_fp32", "")
    reader_full = VisDroneCalibrationReader(
        calib_paths,
        input_name=input_name,
        input_size=input_size,
        enable_clahe=enable_clahe,
        forbidden_dirs=forbidden_dirs,
    )
    reader_hist = VisDroneCalibrationReader(
        hist_paths,
        input_name=input_name,
        input_size=input_size,
        enable_clahe=enable_clahe,
        forbidden_dirs=forbidden_dirs,
    )

    try:
        variants: dict[str, dict[str, object]] = {}
        first_int8_path: Path | None = None

        for method in methods:
            key = method.lower()
            out_path = model_path.parent / f"{stem}_int8_{key}.onnx"
            active_reader = reader_full if key == "minmax" else reader_hist
            print(
                f"[quantize] Running S8S8 QDQ ({key}, n={len(active_reader.image_paths)}) "
                f"-> {out_path.name} ..."
            )
            quantize_model_static_s8s8(
                prep_model_path=prep_path,
                output_path=out_path,
                calib_reader=active_reader,
                method_name=key,
            )
            size_mb = out_path.stat().st_size / (1024 * 1024)
            variants[key] = {
                "path": str(out_path),
                "size_mb": round(size_mb, 3),
                "compression_ratio": round(fp32_mb / max(size_mb, 1e-6), 2),
                "calibration_samples": len(active_reader.image_paths),
                "nodes_excluded": 0,
            }
            if first_int8_path is None:
                first_int8_path = out_path

        if include_mixed_precision and first_int8_path is not None:
            print("[quantize] Running qdq_loss_debug sensitivity check ...")
            try:
                worst_nodes = find_high_error_nodes(
                    fp32_path=prep_path,
                    int8_path=first_int8_path,
                    calib_paths=hist_paths,
                    input_name=input_name,
                    input_size=input_size,
                    max_debug_samples=min(8, len(hist_paths)),
                    top_k=8,
                    enable_clahe=enable_clahe,
                )
            except Exception as exc:
                worst_nodes = [{"tensor": f"debug_unavailable: {exc}", "qdq_err": 0.0}]

            report["qdq_loss_debug_worst_tensors"] = worst_nodes
            # NOTE: Exclusion below is the fixed last-12-node heuristic, NOT
            # driven by qdq_loss_debug_worst_tensors above.
            exclude_nodes = infer_tail_exclude_nodes(prep_path, last_n_convs=12)
            mixed_path = model_path.parent / f"{stem}_int8_mixed.onnx"
            print(
                f"[quantize] Building mixed-precision INT8/FP32 via last-12-node heuristic "
                f"(excluding {len(exclude_nodes)} tail nodes) -> {mixed_path.name} ..."
            )
            quantize_model_static_s8s8(
                prep_model_path=prep_path,
                output_path=mixed_path,
                calib_reader=reader_full,
                method_name="minmax",
                nodes_to_exclude=exclude_nodes,
            )
            m_mb = mixed_path.stat().st_size / (1024 * 1024)
            variants["mixed"] = {
                "path": str(mixed_path),
                "size_mb": round(m_mb, 3),
                "compression_ratio": round(fp32_mb / max(m_mb, 1e-6), 2),
                "calibration_samples": len(reader_full.image_paths),
                "exclusion_method": "last-12-node heuristic",
                "qdq_debug_used_for_exclusion": False,
                "nodes_excluded": len(exclude_nodes),
                "excluded_node_names": exclude_nodes,
            }

        report["variants"] = variants

        # Default active INT8 alias -> models/yolo26n_visdrone_int8.onnx
        default_key = "mixed" if "mixed" in variants else ("entropy" if "entropy" in variants else list(variants.keys())[0])
        canonical = model_path.parent / f"{stem}_int8.onnx"
        shutil.copy2(str(variants[default_key]["path"]), canonical)
        report["canonical_int8_model"] = str(canonical)
        report["canonical_source_variant"] = default_key

        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[quantize] Saved report -> {report_path}")
        return report
    finally:
        shutil.rmtree(tmp_prep_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="AeroEdge Static INT8 (S8S8 QDQ) Quantizer")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/yolo26n_visdrone_fp32.onnx"),
        help="Path to FP32 ONNX model.",
    )
    parser.add_argument(
        "--calib-dir",
        type=Path,
        default=Path("data/calibration"),
        help="Directory containing 200-300 train-only calibration images.",
    )
    parser.add_argument(
        "--val-dir",
        type=Path,
        default=Path("data/visdrone/VisDrone2019-DET-val/images"),
        help="Validation image directory checked to enforce zero calibration leakage.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["minmax", "entropy", "percentile"],
        choices=list(CALIB_METHODS.keys()),
    )
    parser.add_argument("--max-samples", type=int, default=250)
    parser.add_argument(
        "--hist-samples",
        type=int,
        default=24,
        help="Strided calibration subset for Entropy/Percentile histograms (avoids OOM).",
    )
    parser.add_argument("--enable-clahe", action="store_true")
    parser.add_argument("--no-mixed", action="store_true")
    parser.add_argument("--report", type=Path, default=Path("results/quantization_report.json"))
    args = parser.parse_args()

    run_quantization_sweep(
        model_path=args.model,
        calib_dir=args.calib_dir,
        methods=args.methods,
        max_samples=args.max_samples,
        hist_samples=args.hist_samples,
        enable_clahe=args.enable_clahe,
        forbidden_dirs=[args.val_dir],
        include_mixed_precision=not args.no_mixed,
        report_path=args.report,
    )


if __name__ == "__main__":
    main()
