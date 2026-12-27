#!/usr/bin/env python3
"""
quantize_detector.py - ONNX Runtime INT8 Quantization for YOLOv8n Plate Detector

Exports two quantized variants from the FP32 ONNX detector while keeping the
YOLOv8 Detect head's final regression/classification convs and DFL box-decode
tail in FP32 to prevent IoU and confidence degradation:
  1. Dynamic INT8  -> models/plate_detector_yolo_int8_dyn.onnx
  2. Static  INT8  -> models/plate_detector_yolo_int8_static.onnx (QDQ, per-channel)
"""

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_dynamic,
    quantize_static,
)

from src.yolo_plate_finder import _letterbox


def _preprocess_image(path: Path, imgsz: int = 640) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Unreadable calibration image: {path}")
    padded, _, _ = _letterbox(img, (imgsz, imgsz))
    blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(blob)


class PlateCalibrationReader(CalibrationDataReader):
    """Streams diverse, un-augmented plate images for static INT8 calibration."""

    def __init__(self, image_paths: List[Path], input_name: str, imgsz: int = 640):
        self.image_paths = image_paths
        self.input_name = input_name
        self.imgsz = imgsz
        self._iter = iter(self.image_paths)

    def get_next(self):
        path = next(self._iter, None)
        if path is None:
            return None
        return {self.input_name: _preprocess_image(path, self.imgsz)}

    def rewind(self):
        self._iter = iter(self.image_paths)


def pick_calibration_images(calib_dir: Path, count: int) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    imgs = sorted(p for p in calib_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not imgs:
        raise FileNotFoundError(f"No calibration images found in {calib_dir}")
    if len(imgs) <= count:
        return imgs
    # Evenly sample across sorted filenames for broad visual diversity
    idxs = np.linspace(0, len(imgs) - 1, count, dtype=int)
    return [imgs[i] for i in idxs]


def find_head_exclude_nodes(model_path: Path) -> List[str]:
    """
    Excludes YOLOv8 Detect head final prediction convs (/cv2.*.2/Conv,
    /cv3.*.2/Conv) and the entire DFL / box-decode / Sigmoid tail from
    quantization so bounding-box precision (mAP@50-95 / MeanIoU) stays intact.
    """
    m = onnx.load(str(model_path))
    exclude = []
    tail_markers = (
        "/model.22/cv2.",
        "/model.22/cv3.",
        "/model.22/dfl/",
        "/model.22/Reshape",
        "/model.22/Concat",
        "/model.22/Sigmoid",
        "/model.22/Slice",
        "/model.22/Sub",
        "/model.22/Add",
        "/model.22/Div",
        "/model.22/Mul_2",
    )
    for node in m.graph.node:
        name = node.name or ""
        if any(marker in name for marker in tail_markers):
            # Keep early feature-extracting 3x3 convs (.0/.1) quantized only?
            # Keeping final .2 prediction convs + all decode ops FP32 is safest.
            if (
                ".0/" in name
                or ".1/" in name
            ) and ("/cv2." in name or "/cv3." in name):
                continue
            exclude.append(name)
    return exclude


def main():
    parser = argparse.ArgumentParser(description="Quantize YOLOv8n ONNX detector to INT8.")
    parser.add_argument("--input", default="models/plate_detector_yolo.onnx", help="Source FP32 ONNX path.")
    parser.add_argument("--calib-dir", default="data/indian_plate_yolo_clean/train/images", help="Calibration images directory.")
    parser.add_argument("--calib-count", type=int, default=200, help="Number of calibration images (default: 200).")
    parser.add_argument("--imgsz", type=int, default=640, help="Detector input resolution.")
    parser.add_argument("--out-dyn", default="models/plate_detector_yolo_int8_dyn.onnx", help="Output path for Dynamic INT8.")
    parser.add_argument("--out-static", default="models/plate_detector_yolo_int8_static.onnx", help="Output path for Static INT8 QDQ.")
    parser.add_argument("--skip-dynamic", action="store_true", help="Skip dynamic INT8 export.")
    parser.add_argument("--skip-static", action="store_true", help="Skip static INT8 export.")
    args = parser.parse_args()

    src = Path(args.input)
    if not src.exists():
        raise FileNotFoundError(f"Source ONNX model not found: {src}")

    src_mb = src.stat().st_size / (1024 * 1024)
    print(f"Source FP32 ONNX: {src} ({src_mb:.2f} MiB / {src.stat().st_size / 1e6:.2f} MB)")

    prep_path = Path("output/tmp_plate_prep.onnx")
    prep_path.parent.mkdir(parents=True, exist_ok=True)
    # Upgrade opset 12 -> 13 so per-channel DequantizeLinear(axis=...) is valid in ORT
    m_src = onnx.load(str(src))
    if m_src.opset_import[0].version < 13:
        m_op13 = onnx.version_converter.convert_version(m_src, 13)
        op13_path = Path("output/tmp_plate_op13.onnx")
        onnx.save(m_op13, str(op13_path))
        src_for_prep = op13_path
        print("Upgraded opset 12 -> 13 for per-channel QDQ compatibility.")
    else:
        src_for_prep = src
        op13_path = None

    print("Running quant_pre_process (shape inference & graph cleanup)...")
    quant_pre_process(str(src_for_prep), str(prep_path), skip_symbolic_shape=False)
    if op13_path is not None:
        op13_path.unlink(missing_ok=True)

    exclude_nodes = find_head_exclude_nodes(prep_path)
    print(f"Excluding {len(exclude_nodes)} Detect-head / DFL box-decode nodes (kept FP32).")

    if not args.skip_dynamic:
        out_dyn = Path(args.out_dyn)
        quantize_dynamic(
            model_input=str(prep_path),
            model_output=str(out_dyn),
            weight_type=QuantType.QUInt8,
            per_channel=True,
            nodes_to_exclude=exclude_nodes,
        )
        print(f"Saved Dynamic INT8: {out_dyn} ({out_dyn.stat().st_size / (1024 * 1024):.2f} MiB)")

    if not args.skip_static:
        out_static = Path(args.out_static)
        calib_paths = pick_calibration_images(Path(args.calib_dir), args.calib_count)
        print(f"Calibrating Static INT8 QDQ on {len(calib_paths)} diverse train images...")

        m = onnx.load(str(prep_path))
        input_name = m.graph.input[0].name
        reader = PlateCalibrationReader(calib_paths, input_name=input_name, imgsz=args.imgsz)

        quantize_static(
            model_input=str(prep_path),
            model_output=str(out_static),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=CalibrationMethod.MinMax,
            nodes_to_exclude=exclude_nodes,
            extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
        )
        print(f"Saved Static INT8 QDQ: {out_static} ({out_static.stat().st_size / (1024 * 1024):.2f} MiB)")

    prep_path.unlink(missing_ok=True)
    print("Done.")


if __name__ == "__main__":
    main()
