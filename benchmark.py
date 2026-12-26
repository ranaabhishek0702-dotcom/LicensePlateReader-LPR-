#!/usr/bin/env python3
"""
benchmark.py - Stage-by-Stage ANPR Pipeline Latency Profiler

Measures per-stage execution latency (mean, std, min, max, and % share) across:
  1. Preprocessing (grayscale, Gaussian blur, Sobel-X)
  2. Candidate Plate Localization (Otsu, morphology, contours, geometric checks)
  3. Plate Cleaning & Character Segmentation (adaptive thresh, V-channel, CCL)
  4. OCR Inference (per-patch character classification)
  5. Temporal Tracking & Majority Voting

Also compares OCR dispatch strategies (sequential model.predict vs batched direct
call vs TFLite quantized interpreters when available).
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Any, Optional

import cv2
import numpy as np

from src.preprocessor import Preprocessor
from src.plate_finder import PlateFinder
from src.ocr import KerasCNNRecognizer, TesseractRecognizer, TFLiteCNNRecognizer
from src.pipeline import TemporalStabilizer


def _summarize(samples_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def _load_frames(source_path: str, max_frames: int = 30) -> List[np.ndarray]:
    if not os.path.exists(source_path):
        print(f"Error: Input file not found: '{source_path}'", file=sys.stderr)
        sys.exit(1)

    ext = os.path.splitext(source_path)[1].lower()
    if ext in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        cap = cv2.VideoCapture(source_path)
        if not cap.isOpened():
            print(f"Error: OpenCV could not open video: '{source_path}'", file=sys.stderr)
            sys.exit(1)
        frames = []
        while len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
        if not frames:
            print(f"Error: No frames could be read from '{source_path}'", file=sys.stderr)
            sys.exit(1)
        return frames

    img = cv2.imread(source_path)
    if img is None:
        print(f"Error: Could not decode image: '{source_path}'", file=sys.stderr)
        sys.exit(1)
    return [img]


def _benchmark_ocr_modes(
    char_images: List[np.ndarray],
    model_path: str,
    tflite_dir: str,
    iterations: int,
    warmup: int,
) -> List[Dict[str, Any]]:
    """Compares inference latency across OCR dispatch modes on the same character patches."""
    if not char_images:
        return []

    results = []

    # 1. Keras CNN sequential model.predict() vs batched direct call
    keras_rec = KerasCNNRecognizer(model_path=model_path)
    if keras_rec.model is not None:
        # Warmup & time sequential model.predict()
        for _ in range(min(3, warmup)):
            for p in char_images:
                keras_rec.recognize_char(p)
        seq_times = []
        seq_text = ""
        for _ in range(min(iterations, 20)):
            t0 = time.perf_counter()
            seq_text = keras_rec.recognize(char_images)
            t1 = time.perf_counter()
            seq_times.append((t1 - t0) * 1000.0)
        results.append({
            "mode": "Keras model.predict (sequential)",
            "prediction": seq_text,
            **_summarize(seq_times),
        })

        # Warmup & time batched model(batch, training=False)
        for _ in range(warmup):
            keras_rec.recognize_batch(char_images)
        batch_times = []
        batch_text = ""
        for _ in range(iterations):
            t0 = time.perf_counter()
            outs = keras_rec.recognize_batch(char_images)
            t1 = time.perf_counter()
            batch_text = "".join(ch for ch, _ in outs)
            batch_times.append((t1 - t0) * 1000.0)
        results.append({
            "mode": "Keras __call__ (batched)",
            "prediction": batch_text,
            **_summarize(batch_times),
        })

    # 2. TFLite variants (if exported)
    for variant in ("fp32", "fp16", "int8"):
        tflite_path = os.path.join(tflite_dir, f"char_cnn_{variant}.tflite")
        if not os.path.exists(tflite_path):
            continue
        tfl_rec = TFLiteCNNRecognizer(model_path=tflite_path)
        if not tfl_rec.is_available:
            continue
        for _ in range(warmup):
            tfl_rec.recognize(char_images)
        tfl_times = []
        tfl_text = ""
        for _ in range(iterations):
            t0 = time.perf_counter()
            tfl_text = tfl_rec.recognize(char_images)
            t1 = time.perf_counter()
            tfl_times.append((t1 - t0) * 1000.0)
        results.append({
            "mode": f"TFLite {variant.upper()} (per-char)",
            "prediction": tfl_text,
            **_summarize(tfl_times),
        })

    return results


def run_benchmark(
    source_path: str,
    iterations: int = 30,
    warmup: int = 5,
    model_path: str = "models/char_cnn.keras",
    tflite_path: Optional[str] = None,
    use_tesseract: bool = False,
    tesseract_cmd: Optional[str] = None,
    tflite_dir: str = "output/models",
    output_json: Optional[str] = None,
) -> Dict[str, Any]:
    frames = _load_frames(source_path)
    h, w = frames[0].shape[:2]

    preprocessor = Preprocessor()
    finder = PlateFinder()
    stabilizer = TemporalStabilizer(window_size=7)

    # Select active OCR backend for end-to-end stage timing
    if tflite_path:
        recognizer = TFLiteCNNRecognizer(model_path=tflite_path)
        backend_name = f"TFLite ({os.path.basename(tflite_path)})"
        if not recognizer.is_available:
            print(f"Error: TFLite model not found or unreadable: '{tflite_path}'", file=sys.stderr)
            sys.exit(1)
    elif use_tesseract:
        recognizer = TesseractRecognizer(tesseract_cmd=tesseract_cmd)
        backend_name = "Tesseract (--psm 10)"
        if not recognizer.is_available:
            print("Error: Tesseract binary not available on PATH.", file=sys.stderr)
            sys.exit(1)
    else:
        recognizer = KerasCNNRecognizer(model_path=model_path)
        backend_name = f"Keras CNN ({os.path.basename(model_path)})"
        if recognizer.model is None:
            print(f"Error: Keras model not loaded from '{model_path}'.", file=sys.stderr)
            sys.exit(1)

    stage_names = [
        "1. Preprocessing",
        "2. Plate Localization",
        "3. Clean & Segment Chars",
        "4. OCR Inference",
        "5. Tracking & Voting",
    ]
    timings: Dict[str, List[float]] = {name: [] for name in stage_names}
    total_times: List[float] = []
    sample_char_images: List[np.ndarray] = []
    last_pred_text = ""

    def _run_one_frame(frame: np.ndarray, frame_idx: int, record: bool):
        nonlocal sample_char_images, last_pred_text
        fh, fw = frame.shape[:2]
        t_frame_start = time.perf_counter()

        # Stage 1: Preprocessing (visualization branch used in main.py)
        t0 = time.perf_counter()
        _ = preprocessor.process(frame)
        t1 = time.perf_counter()

        # Stage 2: Candidate plate localization
        candidates = finder.find_possible_plates(frame)
        t2 = time.perf_counter()

        # Stage 3: Plate cleaning & character segmentation
        plates_chars = []
        for cand in candidates:
            box = cand["box"]
            rect = cand["rect"]
            (cx, cy), _, _ = rect
            x1 = max(0, int(np.min(box[:, 0])))
            x2 = min(fw, int(np.max(box[:, 0])))
            y1 = max(0, int(np.min(box[:, 1])))
            y2 = min(fh, int(np.max(box[:, 1])))
            if (x2 - x1) <= 10 or (y2 - y1) <= 10:
                continue
            crop = frame[y1:y2, x1:x2]
            cleaned, _ = finder.clean_plate(crop)
            seg = finder.segment_chars(cleaned)
            chars = [ch["patch"] for ch in seg["characters"]]
            if chars:
                plates_chars.append(((cx, cy), chars))
                if not sample_char_images:
                    sample_char_images = chars
        t3 = time.perf_counter()

        # Stage 4: OCR inference
        plate_texts = []
        for center, chars in plates_chars:
            if isinstance(recognizer, KerasCNNRecognizer):
                outs = recognizer.recognize_batch(chars)
                text = "".join(ch for ch, _ in outs)
            else:
                text = recognizer.recognize(chars)
            plate_texts.append((center, text))
            last_pred_text = text
        t4 = time.perf_counter()

        # Stage 5: Temporal tracking & majority voting
        for center, text in plate_texts:
            stabilizer.update(center=center, text=text, frame_idx=frame_idx)
        t5 = time.perf_counter()

        if record:
            timings["1. Preprocessing"].append((t1 - t0) * 1000.0)
            timings["2. Plate Localization"].append((t2 - t1) * 1000.0)
            timings["3. Clean & Segment Chars"].append((t3 - t2) * 1000.0)
            timings["4. OCR Inference"].append((t4 - t3) * 1000.0)
            timings["5. Tracking & Voting"].append((t5 - t4) * 1000.0)
            total_times.append((t5 - t_frame_start) * 1000.0)

    # Warmup passes (exclude JIT/graph setup noise)
    for i in range(warmup):
        _run_one_frame(frames[i % len(frames)], frame_idx=i + 1, record=False)

    # Timed passes
    for i in range(iterations):
        _run_one_frame(frames[i % len(frames)], frame_idx=warmup + i + 1, record=True)

    # Summarize results
    total_summary = _summarize(total_times)
    effective_fps = 1000.0 / total_summary["mean_ms"] if total_summary["mean_ms"] > 0 else 0.0

    print("\n=== ANPR Pipeline Stage-by-Stage Latency Benchmark ===")
    print(f"Source:      {source_path} ({w}x{h}, {len(frames)} frame(s) loaded)")
    print(f"Iterations:  {iterations} timed (+{warmup} warmup)")
    print(f"OCR Backend: {backend_name}")
    print(f"Chars Found: {len(sample_char_images)} | Last Prediction: '{last_pred_text}'\n")

    header = (
        f"| {'Pipeline Stage':<26} | {'Mean (ms)':>10} | {'Std (ms)':>9} | "
        f"{'Min (ms)':>9} | {'P95 (ms)':>9} | {'Share %':>8} |"
    )
    divider = f"|{'-' * 28}|{'-' * 12}|{'-' * 11}|{'-' * 11}|{'-' * 11}|{'-' * 10}|"
    print("=" * len(header))
    print(header)
    print(divider)

    stage_summaries = {}
    for name in stage_names:
        s = _summarize(timings[name])
        share = (s["mean_ms"] / total_summary["mean_ms"] * 100.0) if total_summary["mean_ms"] > 0 else 0.0
        s["share_pct"] = share
        stage_summaries[name] = s
        print(
            f"| {name:<26} | {s['mean_ms']:>10.3f} | {s['std_ms']:>9.3f} | "
            f"{s['min_ms']:>9.3f} | {s['p95_ms']:>9.3f} | {share:>7.1f}% |"
        )

    print(divider)
    print(
        f"| {'TOTAL END-TO-END':<26} | {total_summary['mean_ms']:>10.3f} | {total_summary['std_ms']:>9.3f} | "
        f"{total_summary['min_ms']:>9.3f} | {total_summary['p95_ms']:>9.3f} | {100.0:>7.1f}% |"
    )
    print("=" * len(header))
    print(f"Effective Single-Threaded Throughput: {effective_fps:.1f} FPS\n")

    # OCR dispatch / quantization comparison table
    ocr_modes = _benchmark_ocr_modes(
        char_images=sample_char_images,
        model_path=model_path,
        tflite_dir=tflite_dir,
        iterations=iterations,
        warmup=warmup,
    )
    if ocr_modes:
        baseline_ms = ocr_modes[0]["mean_ms"]
        print(f"=== OCR Backend & Dispatch Comparison ({len(sample_char_images)} characters/plate) ===")
        m_header = f"| {'OCR Execution Mode':<34} | {'Mean (ms)':>10} | {'Speedup':>8} | {'Pred':<12} |"
        m_div = f"|{'-' * 36}|{'-' * 12}|{'-' * 10}|{'-' * 14}|"
        print("=" * len(m_header))
        print(m_header)
        print(m_div)
        for m in ocr_modes:
            speedup = baseline_ms / m["mean_ms"] if m["mean_ms"] > 0 else 0.0
            print(
                f"| {m['mode']:<34} | {m['mean_ms']:>10.3f} | {speedup:>7.2f}x | {m['prediction']:<12} |"
            )
        print("=" * len(m_header))
        print()

    report = {
        "source": source_path,
        "resolution": f"{w}x{h}",
        "iterations": iterations,
        "warmup": warmup,
        "ocr_backend": backend_name,
        "chars_per_plate": len(sample_char_images),
        "last_prediction": last_pred_text,
        "stages": stage_summaries,
        "total": total_summary,
        "effective_fps": effective_fps,
        "ocr_mode_comparison": ocr_modes,
    }

    if output_json:
        os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
        with open(output_json, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Benchmark report saved to: {output_json}")

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Stage-by-stage latency profiler for the ANPR pipeline."
    )
    parser.add_argument(
        "source",
        nargs="?",
        default="data/sample_car.jpg",
        help="Image or video file to benchmark (default: data/sample_car.jpg).",
    )
    parser.add_argument("--iterations", type=int, default=30, help="Timed iterations (default: 30).")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations (default: 5).")
    parser.add_argument("--model", default="models/char_cnn.keras", help="Path to Keras CNN model.")
    parser.add_argument("--tflite", default=None, help="Optional path to a .tflite model to benchmark.")
    parser.add_argument("--tflite-dir", default="output/models", help="Directory containing exported TFLite models.")
    parser.add_argument("--use-tesseract", action="store_true", help="Benchmark Tesseract OCR backend.")
    parser.add_argument("--output-json", default=None, help="Optional path to save JSON benchmark metrics.")
    args = parser.parse_args()

    run_benchmark(
        source_path=args.source,
        iterations=args.iterations,
        warmup=args.warmup,
        model_path=args.model,
        tflite_path=args.tflite,
        use_tesseract=args.use_tesseract,
        tflite_dir=args.tflite_dir,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()
