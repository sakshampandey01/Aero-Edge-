"""Dev-only independent reference check: run Ultralytics val() on FP32 ONNX.

NOTE: Requires ``ultralytics`` (NOT installed in the zero-PyTorch edge .venv).
Run this in Google Colab or a separate training venv containing
``requirements-train.txt``:

    python scripts/eval_ultralytics_onnx.py \\
        --model models/yolo26n_visdrone_fp32.onnx \\
        --imgsz 640 --conf 0.001 --iou 0.6 --max-det 600 \\
        --out results/ultralytics_onnx_val_640.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Ultralytics val() on exported ONNX.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=str, default="VisDrone.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.60)
    parser.add_argument("--max-det", type=int, default=600)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out", type=Path, default=Path("results/ultralytics_onnx_val.json"))
    args = parser.parse_args()

    from ultralytics import YOLO  # Dev-only import

    model = YOLO(str(args.model), task="detect")
    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        device=args.device,
        split="val",
        plots=False,
    )
    payload = {
        "model": str(args.model),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "max_det": args.max_det,
        "map50": round(float(metrics.box.map50), 4),
        "map50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "per_class_ap50": {
            metrics.names[i]: round(float(v), 4)
            for i, v in enumerate(metrics.box.ap50)
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
