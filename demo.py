#!/usr/bin/env python3
"""
demo.py - End-to-End ANPR Demo: Classical OpenCV vs YOLOv8 (ONNX) + RapidOCR

Runs both the legacy classical OpenCV PlateFinder and the cross-platform
YOLOv8 (ONNX Runtime) + RapidOCR + Indian plate syntax validator side by side
on unseen Indian vehicles (automatically picking both 1-line and 2-line plates
when no source is passed). Saves comparison grid and cropped plates to output/demo/.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from src.plate_finder import PlateFinder
from src.yolo_plate_finder import YOLOPlateFinder
from src.indian_plate_ocr import RapidOCRRecognizer


def draw_label_bar(img: np.ndarray, title: str, color: tuple) -> np.ndarray:
    canvas = img.copy()
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 34), (20, 20, 20), -1)
    cv2.putText(
        canvas, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA
    )
    return canvas


def _pick_diverse_test_images(count: int) -> list[Path]:
    """Picks a balanced mix of 1-line (car/bus) and 2-line (bike/auto/truck) test images."""
    img_dir = Path("data/indian_plate_yolo_clean/test/images")
    lbl_dir = Path("data/indian_plate_yolo_clean/test/labels")
    one_line, two_line = [], []

    for img_path in sorted(img_dir.glob("*")):
        lbl_path = lbl_dir / (img_path.stem + ".txt")
        if not lbl_path.exists():
            continue
        lines = [l.strip() for l in lbl_path.read_text().splitlines() if l.strip()]
        if not lines:
            continue
        _, _, _, w, h = map(float, lines[0].split())
        ar = w / max(h, 1e-6)
        if ar < 1.85:
            two_line.append(img_path)
        else:
            one_line.append(img_path)

    half = max(1, count // 2)
    picks = []
    if one_line:
        idxs = np.linspace(0, len(one_line) - 1, min(half, len(one_line)), dtype=int)
        picks.extend(one_line[i] for i in idxs)
    rem = max(0, count - len(picks))
    if two_line and rem > 0:
        idxs = np.linspace(0, len(two_line) - 1, min(rem, len(two_line)), dtype=int)
        picks.extend(two_line[i] for i in idxs)
    return picks[:count]


def collect_images(source: str, count: int) -> list[Path]:
    if source:
        p = Path(source)
        if p.is_file():
            return [p]
        if p.is_dir():
            imgs = []
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
                imgs.extend(sorted(p.glob(ext)))
            return imgs[:count] if count > 0 else imgs
        print(f"Error: source not found: {source}", file=sys.stderr)
        sys.exit(1)

    if Path("data/indian_plate_yolo_clean/test/images").is_dir():
        return _pick_diverse_test_images(count)

    fallback = Path("data/sample_car.jpg")
    if fallback.exists():
        return [fallback]

    print("Error: no demo images found. Pass an image or folder path.", file=sys.stderr)
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="End-to-end Indian ANPR demo.")
    parser.add_argument(
        "source",
        nargs="?",
        default="",
        help="Optional image file or folder (defaults to mixed 1-line & 2-line held-out test plates).",
    )
    parser.add_argument(
        "--detector",
        default="models/plate_detector_yolo.onnx",
        help="Path to YOLO detector (.onnx or .pt).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.40,
        help="Confidence threshold for YOLO detector (default: 0.40).",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=4,
        help="Number of images to display when source is omitted or a folder (default: 4).",
    )
    parser.add_argument(
        "--output-dir",
        default="output/demo",
        help="Directory to save comparison images and crops.",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open generated comparison grid automatically on macOS.",
    )
    args = parser.parse_args()

    images = collect_images(args.source, args.count)
    out_dir = Path(args.output_dir)
    crops_dir = out_dir / "crops"
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    classical = PlateFinder()
    yolo = YOLOPlateFinder(model_path=args.detector, conf=args.conf)
    if not yolo.is_available:
        print(f"Error: YOLO model not found at {args.detector}", file=sys.stderr)
        sys.exit(1)

    ocr = RapidOCRRecognizer()
    if not ocr.is_available:
        print("Warning: RapidOCR not installed; showing detection only.", file=sys.stderr)

    print("=== Cross-Platform Indian ANPR Demo (All Vehicles) ===")
    print(f"Detector : {yolo.model_path} ({yolo.backend} / {yolo.device}, conf>={args.conf})")
    print(f"OCR      : {'RapidOCR (ONNX Runtime) + Indian Plate Validator' if ocr.is_available else 'None'}")
    print(f"Images   : {len(images)}")
    print("-" * 88)

    # Warmup once for realistic steady-state latency
    first_img = cv2.imread(str(images[0]))
    if first_img is not None:
        yolo.find_possible_plates(first_img)

    rows = []
    for idx, img_path in enumerate(images, 1):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[{idx}] SKIP unreadable: {img_path}")
            continue

        tile_h = 400
        scale = tile_h / float(img.shape[0])
        tile_w = max(260, int(img.shape[1] * scale))

        # 1. Classical OpenCV PlateFinder
        t0 = time.perf_counter()
        c_cands = classical.find_possible_plates(img)
        c_ms = (time.perf_counter() - t0) * 1000.0
        c_vis = img.copy()
        for c in c_cands:
            cv2.drawContours(c_vis, [c["box"]], 0, (0, 165, 255), 3)
        c_vis = cv2.resize(c_vis, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        c_vis = draw_label_bar(
            c_vis, f"Classical OpenCV: {len(c_cands)} box(es) ({c_ms:.1f} ms)", (0, 200, 255)
        )

        # 2. YOLOv8 (ONNX) + RapidOCR + Indian plate validator
        t1 = time.perf_counter()
        y_cands = yolo.find_possible_plates(img)
        det_ms = (time.perf_counter() - t1) * 1000.0
        ocr_ms = 0.0
        y_vis = img.copy()
        summary_reads = []

        for p_idx, c in enumerate(y_cands, 1):
            box = c["box"]
            x1, y1 = max(0, int(box[:, 0].min())), max(0, int(box[:, 1].min()))
            x2, y2 = min(img.shape[1], int(box[:, 0].max())), min(img.shape[0], int(box[:, 1].max()))
            crop = img[y1:y2, x1:x2]
            if crop.size > 0:
                cv2.imwrite(str(crops_dir / f"sample_{idx}_plate_{p_idx}.jpg"), crop)

            text = f"Plate {c['confidence'] * 100:.0f}%"
            is_valid = False
            is_ml = (x2 - x1) / float(max(y2 - y1, 1)) < 2.0
            if ocr.is_available and crop.size > 0:
                t_o = time.perf_counter()
                o_res = ocr.recognize_plate(crop)
                ocr_ms += (time.perf_counter() - t_o) * 1000.0
                if o_res["text"]:
                    is_valid = o_res["is_valid"]
                    is_ml = o_res["is_multiline"]
                    tag = " [2L]" if is_ml else ""
                    text = f"{o_res['text']}{tag} {o_res['confidence']*100:.0f}%"
                    summary_reads.append(
                        f"{o_res['text']}{'*' if is_valid else ''}{'[2L]' if is_ml else ''}({o_res['confidence']*100:.0f}%)"
                    )

            color = (0, 220, 0) if (is_valid or not ocr.is_available) else (0, 180, 255)
            cv2.rectangle(y_vis, (x1, y1), (x2, y2), color, 3)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
            bx1 = max(4, min(img.shape[1] - tw - 12, x1))
            by1 = max(th + 10, y1 - 8)
            cv2.rectangle(y_vis, (bx1, by1 - th - 8), (bx1 + tw + 10, by1 + 4), (20, 20, 20), -1)
            cv2.rectangle(y_vis, (bx1, by1 - th - 8), (bx1 + tw + 10, by1 + 4), color, 2)
            cv2.putText(y_vis, text, (bx1 + 5, by1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)

        y_vis = cv2.resize(y_vis, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        read_str = ", ".join(summary_reads) if summary_reads else "no plate"
        y_vis = draw_label_bar(
            y_vis,
            f"YOLOv8+RapidOCR: {read_str} (det {det_ms:.0f}ms + ocr {ocr_ms:.0f}ms)",
            (0, 255, 120),
        )

        row = np.hstack([c_vis, y_vis])
        cv2.imwrite(str(out_dir / f"compare_{idx}.jpg"), row)
        rows.append(row)

        short_name = img_path.name[:34]
        print(
            f"[{idx}] {short_name:<34} | Classical:{len(c_cands):2d} ({c_ms:4.1f}ms) "
            f"| ANPR: {read_str:<26} det={det_ms:4.1f}ms ocr={ocr_ms:5.1f}ms"
        )

    if not rows:
        print("No valid images processed.", file=sys.stderr)
        sys.exit(1)

    target_w = max(r.shape[1] for r in rows)
    norm_rows = [
        r if r.shape[1] == target_w
        else cv2.copyMakeBorder(r, 0, 0, 0, target_w - r.shape[1], cv2.BORDER_CONSTANT, value=(20, 20, 20))
        for r in rows
    ]
    grid = np.vstack(norm_rows)
    grid_path = out_dir / "comparison_grid.jpg"
    cv2.imwrite(str(grid_path), grid)

    print("-" * 88)
    print("(* = verified Indian plate syntax, [2L] = two-line plate)")
    print(f"Saved side-by-side grid : {grid_path}")
    print(f"Saved plate crops       : {crops_dir}/")

    if args.open and sys.platform == "darwin":
        subprocess.run(["open", str(grid_path)], check=False)


if __name__ == "__main__":
    main()
