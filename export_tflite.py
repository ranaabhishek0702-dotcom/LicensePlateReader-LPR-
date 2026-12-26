#!/usr/bin/env python3
"""
export_tflite.py - Model Quantization & TensorFlow Lite Export

Exports a trained Keras character classifier (.keras) to TensorFlow Lite (.tflite)
in three precision profiles for edge deployment analysis:
  - FP32: Unquantized 32-bit floating point baseline
  - FP16: 16-bit half-precision weight quantization
  - INT8: Dynamic-range 8-bit integer weight quantization

Reports exact file size, compression ratio, numerical agreement vs Keras, and
single-patch inference latency measured locally.
"""

import argparse
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

from src.ocr import ALPHANUMERIC_CHARS, preprocess_char_patch


def _get_tflite_interpreter_cls():
    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter
    except ImportError:
        import tensorflow as tf
        return tf.lite.Interpreter


def _load_test_tensors(image_path: str, num_synthetic: int = 16) -> Tuple[np.ndarray, str]:
    """Loads segmented character patches from an image if available, else synthetic tensors."""
    if image_path and os.path.exists(image_path):
        try:
            import cv2
            from src.plate_finder import PlateFinder

            img = cv2.imread(image_path)
            if img is not None:
                finder = PlateFinder()
                candidates = finder.find_possible_plates(img)
                if candidates:
                    box = candidates[0]["box"]
                    h, w = img.shape[:2]
                    x1 = max(0, int(np.min(box[:, 0])))
                    x2 = min(w, int(np.max(box[:, 0])))
                    y1 = max(0, int(np.min(box[:, 1])))
                    y2 = min(h, int(np.max(box[:, 1])))
                    plate_crop = img[y1:y2, x1:x2]
                    cleaned, _ = finder.clean_plate(plate_crop)
                    seg = finder.segment_chars(cleaned)
                    patches = [ch["patch"] for ch in seg["characters"] if ch["patch"].size > 0]
                    if patches:
                        tensors = np.concatenate([preprocess_char_patch(p) for p in patches], axis=0)
                        return tensors, f"{len(patches)} segmented patches from {image_path}"
        except Exception:
            pass

    rng = np.random.default_rng(42)
    tensors = rng.random((num_synthetic, 28, 28, 1), dtype=np.float32)
    return tensors, f"{num_synthetic} synthetic random tensors"


def convert_model(model, variant: str, output_path: str) -> int:
    """Converts a Keras model into a TFLite file and returns file size in bytes."""
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    if variant == "fp32":
        pass
    elif variant == "fp16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
    elif variant == "int8":
        # Dynamic-range quantization: quantizes weights to INT8, activations stay FP32
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    else:
        raise ValueError(f"Unsupported variant: {variant}")

    tflite_bytes = converter.convert()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(tflite_bytes)

    return len(tflite_bytes)


def evaluate_tflite(
    tflite_path: str,
    ref_preds: np.ndarray,
    test_tensors: np.ndarray,
    iterations: int = 50,
    warmup: int = 10,
) -> Dict[str, float]:
    """Evaluates numerical agreement and single-patch inference latency for a TFLite model."""
    Interpreter = _get_tflite_interpreter_cls()
    interpreter = Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    input_idx = input_details[0]["index"]
    output_idx = output_details[0]["index"]
    input_dtype = input_details[0]["dtype"]

    # Accuracy/agreement pass
    tflite_preds = []
    for i in range(len(test_tensors)):
        sample = test_tensors[i : i + 1].astype(input_dtype)
        interpreter.set_tensor(input_idx, sample)
        interpreter.invoke()
        out = interpreter.get_tensor(output_idx)[0]
        tflite_preds.append(out)
    tflite_preds = np.stack(tflite_preds, axis=0)

    ref_classes = np.argmax(ref_preds, axis=1)
    tfl_classes = np.argmax(tflite_preds, axis=1)
    agreement = float(np.mean(ref_classes == tfl_classes)) * 100.0
    max_abs_diff = float(np.max(np.abs(ref_preds - tflite_preds)))

    # Latency measurement (per single 28x28 patch)
    sample = test_tensors[0:1].astype(input_dtype)
    for _ in range(warmup):
        interpreter.set_tensor(input_idx, sample)
        interpreter.invoke()

    times_ms: List[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        interpreter.set_tensor(input_idx, sample)
        interpreter.invoke()
        _ = interpreter.get_tensor(output_idx)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    return {
        "agreement_pct": agreement,
        "max_abs_diff": max_abs_diff,
        "mean_ms": float(np.mean(times_ms)),
        "std_ms": float(np.std(times_ms)),
        "pred_text": "".join(ALPHANUMERIC_CHARS[c] for c in tfl_classes),
    }


def export_all(
    model_path: str,
    output_dir: str,
    image_path: str,
    iterations: int = 50,
    variants: Tuple[str, ...] = ("fp32", "fp16", "int8"),
):
    if not os.path.exists(model_path):
        print(f"Error: Keras model not found at '{model_path}'.", file=sys.stderr)
        print("Train a model first with: python3 train.py", file=sys.stderr)
        sys.exit(1)

    import tensorflow as tf

    print(f"Loading Keras model: {model_path}")
    model = tf.keras.models.load_model(model_path)
    keras_size = os.path.getsize(model_path)

    test_tensors, source_desc = _load_test_tensors(image_path)
    print(f"Validation input: {source_desc}")

    # Reference Keras predictions and single-patch direct call latency
    ref_preds = model(test_tensors, training=False).numpy()
    ref_text = "".join(ALPHANUMERIC_CHARS[c] for c in np.argmax(ref_preds, axis=1))

    sample = test_tensors[0:1]
    for _ in range(5):
        _ = model(sample, training=False).numpy()
    keras_times_ms = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        _ = model(sample, training=False).numpy()
        t1 = time.perf_counter()
        keras_times_ms.append((t1 - t0) * 1000.0)

    print(f"\nKeras baseline: {keras_size / 1024.0:.1f} KB | "
          f"mean={np.mean(keras_times_ms):.3f} ms/patch | "
          f"pred='{ref_text}'\n")

    os.makedirs(output_dir, exist_ok=True)
    header = (
        f"| {'Variant':<10} | {'Size (KB)':>10} | {'Ratio':>8} | "
        f"{'Match %':>8} | {'Max Diff':>10} | {'Latency (ms)':>14} |"
    )
    divider = f"|{'-' * 12}|{'-' * 12}|{'-' * 10}|{'-' * 10}|{'-' * 12}|{'-' * 16}|"
    print("=" * len(header))
    print(header)
    print(divider)

    for variant in variants:
        out_path = os.path.join(output_dir, f"char_cnn_{variant}.tflite")
        size_bytes = convert_model(model, variant, out_path)
        stats = evaluate_tflite(out_path, ref_preds, test_tensors, iterations=iterations)
        ratio = keras_size / float(size_bytes) if size_bytes > 0 else 0.0
        print(
            f"| {variant.upper():<10} | {size_bytes / 1024.0:>10.1f} | {ratio:>7.1f}x | "
            f"{stats['agreement_pct']:>7.1f}% | {stats['max_abs_diff']:>10.2e} | "
            f"{stats['mean_ms']:>6.3f} +/- {stats['std_ms']:<5.3f}|"
        )

    print("=" * len(header))
    print(f"\nExported TFLite artifacts saved to: {output_dir}/")


def main():
    parser = argparse.ArgumentParser(
        description="Export a trained Keras character CNN to TFLite (FP32, FP16, INT8 dynamic range)."
    )
    parser.add_argument(
        "--model",
        default="models/char_cnn.keras",
        help="Path to input Keras model (default: models/char_cnn.keras).",
    )
    parser.add_argument(
        "--output-dir",
        default="output/models",
        help="Directory for exported .tflite files (default: output/models).",
    )
    parser.add_argument(
        "--image",
        default="data/sample_car.jpg",
        help="Sample image used to extract validation character patches.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=50,
        help="Inference timing iterations per variant (default: 50).",
    )
    args = parser.parse_args()

    export_all(
        model_path=args.model,
        output_dir=args.output_dir,
        image_path=args.image,
        iterations=args.iterations,
    )


if __name__ == "__main__":
    main()
