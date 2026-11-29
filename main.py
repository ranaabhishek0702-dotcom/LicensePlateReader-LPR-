#!/usr/bin/env python3
"""
main.py - Real-Time Automatic Number Plate Recognition (ANPR)

Processes video streams in real-time, executing candidate plate localization,
character segmentation, and OCR recognition with temporal stabilization.
"""

import argparse
import os
import sys
import time
import csv

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

from src.preprocessor import Preprocessor
from src.pipeline import ANPRPipeline


def parse_args():
    parser = argparse.ArgumentParser(
        description="Real-time end-to-end video pipeline for Automatic Number Plate Recognition."
    )
    parser.add_argument(
        "video",
        type=str,
        help="Path to the video file to be processed (or camera index like '0')."
    )
    parser.add_argument(
        "--view",
        type=str,
        default="detected",
        choices=["detected", "grid", "original", "gray", "blurred", "edges"],
        help="Initial view mode: 'detected', 'grid', 'original', 'gray', 'blurred', or 'edges' (default: detected)."
    )
    parser.add_argument("--model", type=str, default="models/char_cnn.keras", help="Path to trained Keras CNN model.")
    parser.add_argument("--use-tesseract", action="store_true", help="Use Tesseract OCR backend instead of Keras CNN.")
    parser.add_argument("--min-area", type=float, default=800.0, help="Min plate area in pixels.")
    parser.add_argument("--max-area", type=float, default=50000.0, help="Max plate area in pixels.")
    parser.add_argument("--min-chars", type=int, default=4, help="Min plate character count.")
    parser.add_argument("--max-chars", type=int, default=12, help="Max plate character count.")
    parser.add_argument("--csv", type=str, default="output/detections.csv", help="Path to CSV file for logging unique plates.")
    return parser.parse_args()


def create_annotated_tile(image: "np.ndarray", title: str) -> "np.ndarray":
    """Ensures 3 channels and draws an informative header overlay."""
    if len(image.shape) == 2:
        tile = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        tile = image.copy()

    overlay = tile.copy()
    cv2.rectangle(overlay, (0, 0), (tile.shape[1], 36), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, tile, 0.3, 0, tile)

    cv2.putText(
        tile,
        title,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return tile


def build_grid_view(proc_dict: dict, display_width: int, display_height: int) -> "np.ndarray":
    """Combines all 4 preprocessing stages into an annotated 2x2 comparison grid."""
    t_orig = create_annotated_tile(proc_dict["original"], "Original (BGR)")
    t_gray = create_annotated_tile(proc_dict["gray"], "Grayscale (Y-channel)")
    t_blur = create_annotated_tile(proc_dict["blurred"], "Gaussian Blur (7x7)")
    t_edge = create_annotated_tile(proc_dict["vertical_edges"], "Vertical Edges (Sobel-X)")

    top_row = np.hstack([t_orig, t_gray])
    bottom_row = np.hstack([t_blur, t_edge])
    grid = np.vstack([top_row, bottom_row])

    return cv2.resize(grid, (display_width, display_height), interpolation=cv2.INTER_AREA)


def run_pipeline(
    video_source: str,
    initial_view: str = "detected",
    model_path: str = "models/char_cnn.keras",
    use_tesseract: bool = False,
    min_area: float = 800.0,
    max_area: float = 50000.0,
    min_chars: int = 4,
    max_chars: int = 12,
    csv_log_path: str = "output/detections.csv",
):
    # Support webcam index if digit
    if video_source.isdigit():
        video_source = int(video_source)
    elif not os.path.exists(video_source):
        print(f"Error: Video file not found: '{video_source}'", file=sys.stderr)
        sys.exit(1)

    if cv2 is None or np is None:
        print("Error: Required dependencies (OpenCV/NumPy) are not installed.", file=sys.stderr)
        print("Please install requirements using: pip install -r requirements.txt", file=sys.stderr)
        sys.exit(1)

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"Error: OpenCV could not open video source: '{video_source}'", file=sys.stderr)
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    delay = int(1000 / fps) if fps and fps > 0 else 30

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    scale = min(1.0, 1280 / max(orig_w, 1), 720 / max(orig_h, 1))
    disp_w = int(orig_w * scale)
    disp_h = int(orig_h * scale)

    preprocessor = Preprocessor(blur_ksize=(7, 7), sobel_ksize=3)
    pipeline = ANPRPipeline(
        model_path=model_path,
        use_tesseract=use_tesseract,
        min_plate_area=min_area,
        max_plate_area=max_area,
        min_chars=min_chars,
        max_chars=max_chars,
    )

    # Initialize CSV logger
    if csv_log_path:
        os.makedirs(os.path.dirname(csv_log_path), exist_ok=True)
        if not os.path.exists(csv_log_path):
            with open(csv_log_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Timestamp", "Frame", "LicensePlate", "Confidence", "CharCount"])

    logged_plates = set()
    current_view = initial_view
    paused = False

    print("=== End-to-End ANPR Pipeline Controls ===")
    print(" [d] Detection View (Annotated stabilized plates)")
    print(" [g] 2x2 Multi-Stage Grid View")
    print(" [1] Original BGR View")
    print(" [2] Grayscale View")
    print(" [3] Gaussian Blurred View")
    print(" [4] Vertical Edges (Sobel-X) View")
    print(" [s] Save Snapshot Frame to disk")
    print(" [SPACE] Pause / Resume")
    print(" [q] Quit")
    print("==========================================")

    window_name = "Real-Time License Plate Recognition"
    frame_count = 0
    prev_time = time.time()

    try:
        while cap.isOpened():
            t_start = time.time()

            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print(f"\nEnd of video stream. Processed {frame_count} frames.")
                    break
                frame_count += 1

                # Full end-to-end processing
                annotated_frame, detections = pipeline.process_frame(frame)
                proc = preprocessor.process(frame)

                # Log unique detected plates to CSV
                for det in detections:
                    plate_txt = det.stabilized_text
                    if plate_txt and plate_txt not in logged_plates:
                        logged_plates.add(plate_txt)
                        ts = time.strftime("%Y-%m-%d %H:%M:%S")
                        print(f"[{ts}] Logged New Vehicle Plate: {plate_txt} (Conf: {det.confidence:.2f})")
                        if csv_log_path:
                            with open(csv_log_path, "a", newline="") as f:
                                writer = csv.writer(f)
                                writer.writerow([ts, frame_count, plate_txt, f"{det.confidence:.2f}", det.char_count])

            # Compute real-time FPS
            t_end = time.time()
            fps_live = 1.0 / (t_end - t_start) if (t_end - t_start) > 0 else 30.0

            if current_view == "grid":
                display_img = build_grid_view(proc, disp_w, disp_h)
            elif current_view == "gray":
                display_img = create_annotated_tile(proc["gray"], "Grayscale")
            elif current_view == "blurred":
                display_img = create_annotated_tile(proc["blurred"], "Gaussian Blur")
            elif current_view == "edges":
                display_img = create_annotated_tile(proc["vertical_edges"], "Vertical Edges (Sobel-X)")
            elif current_view == "original":
                display_img = create_annotated_tile(proc["original"], "Original Stream")
            else:
                display_img = annotated_frame.copy()
                # Draw live status banner (top-left)
                banner_txt = f"FPS: {fps_live:.1f} | Frame: {frame_count} | Plates: {len(detections)}"
                cv2.rectangle(display_img, (10, 10), (320, 42), (20, 20, 20), -1)
                cv2.putText(display_img, banner_txt, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

            cv2.imshow(window_name, display_img)

            key = cv2.waitKey(delay if not paused else 50) & 0xFF

            if key == ord('q'):
                print(f"\nPlayback stopped by user at frame {frame_count}.")
                break
            elif key == ord(' '):
                paused = not paused
                status = "PAUSED" if paused else "RESUMED"
                print(f"[{status}] Frame {frame_count}")
            elif key == ord('s'):
                snap_path = f"output/snapshot_frame_{frame_count}.jpg"
                os.makedirs("output", exist_ok=True)
                cv2.imwrite(snap_path, display_img)
                print(f"Saved snapshot to: {snap_path}")
            elif key == ord('d'):
                current_view = "detected"
            elif key == ord('g'):
                current_view = "grid"
            elif key == ord('1') or key == ord('o'):
                current_view = "original"
            elif key == ord('2'):
                current_view = "gray"
            elif key == ord('3'):
                current_view = "blurred"
            elif key == ord('4') or key == ord('e'):
                current_view = "edges"

    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    args = parse_args()
    run_pipeline(
        video_source=args.video,
        initial_view=args.view,
        model_path=args.model,
        use_tesseract=args.use_tesseract,
        min_area=args.min_area,
        max_area=args.max_area,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        csv_log_path=args.csv,
    )


if __name__ == "__main__":
    main()
