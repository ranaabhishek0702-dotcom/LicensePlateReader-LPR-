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
    parser.add_argument("--model", type=str, default="models/char_cnn.keras", help="Path to trained Keras CNN model (legacy OCR).")
    parser.add_argument("--detector", type=str, default="auto", help="Plate detector path (.onnx/.pt), 'auto', or 'classical'.")
    parser.add_argument("--detector-conf", type=float, default=0.40, help="Confidence threshold for YOLO plate detector.")
    parser.add_argument("--ocr", type=str, default="auto", choices=["auto", "rapidocr", "cnn", "tesseract"], help="OCR backend (default: auto -> rapidocr).")
    parser.add_argument("--use-tesseract", action="store_true", help="Alias for --ocr tesseract.")
    parser.add_argument("--require-valid-plate", action="store_true", help="Only keep reads matching Indian plate syntax.")
    parser.add_argument("--min-ocr-conf", type=float, default=0.0, help="Minimum OCR confidence [0.0-1.0].")
    parser.add_argument("--frame-skip", type=int, default=1, help="Process every Nth frame for smoother playback on slower CPUs.")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional cap on processed frames (0 = all).")
    parser.add_argument("--save-video", type=str, default="", help="Optional output .mp4 path (runs headless without opening a GUI window).")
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
    detector_path: str = "auto",
    detector_conf: float = 0.40,
    ocr_backend: str = "auto",
    use_tesseract: bool = False,
    require_valid_plate: bool = False,
    min_ocr_conf: float = 0.0,
    frame_skip: int = 1,
    max_frames: int = 0,
    save_video_path: str = "",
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
        ocr_backend=ocr_backend,
        detector_path=detector_path,
        detector_conf=detector_conf,
        min_plate_area=min_area,
        max_plate_area=max_area,
        min_chars=min_chars,
        max_chars=max_chars,
        require_valid_plate=require_valid_plate,
        min_ocr_conf=min_ocr_conf,
    )

    det_info = (
        f"YOLO ({pipeline.detector.backend}: {pipeline.detector.model_path}, {pipeline.detector.device})"
        if pipeline.detector is not None
        else "Classical OpenCV PlateFinder"
    )
    print(f"Detector : {det_info}")
    print(f"OCR      : {pipeline.ocr_backend_name}")

    writer = None
    headless = bool(save_video_path)
    if save_video_path:
        os.makedirs(os.path.dirname(save_video_path) or ".", exist_ok=True)
        out_fps = (fps / max(frame_skip, 1)) if fps and fps > 0 else 15.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(save_video_path, fourcc, out_fps, (orig_w, orig_h))

    # Initialize CSV logger
    if csv_log_path:
        os.makedirs(os.path.dirname(csv_log_path) or ".", exist_ok=True)
        if not os.path.exists(csv_log_path):
            with open(csv_log_path, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["Timestamp", "Frame", "LicensePlate", "Confidence", "ValidIndianPlate", "Multiline"]
                )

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
    processed_count = 0
    frame_skip = max(1, int(frame_skip))

    try:
        while cap.isOpened():
            t_start = time.time()

            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print(f"\nEnd of video stream. Processed {processed_count}/{frame_count} frames.")
                    break
                frame_count += 1
                if (frame_count - 1) % frame_skip != 0:
                    continue
                processed_count += 1

                # Full end-to-end processing
                annotated_frame, detections = pipeline.process_frame(frame)
                proc = preprocessor.process(frame) if not headless else None

                # Log unique detected plates to CSV
                for det in detections:
                    plate_txt = det.stabilized_text
                    if plate_txt and plate_txt not in logged_plates:
                        logged_plates.add(plate_txt)
                        ts = time.strftime("%Y-%m-%d %H:%M:%S")
                        tag = "VALID" if det.is_valid_plate else "RAW"
                        print(f"[{ts}] {tag} Plate: {plate_txt} (Conf: {det.confidence:.2f}, 2L={det.is_multiline})")
                        if csv_log_path:
                            with open(csv_log_path, "a", newline="") as f:
                                csv.writer(f).writerow([
                                    ts, frame_count, plate_txt, f"{det.confidence:.2f}",
                                    det.is_valid_plate, det.is_multiline
                                ])

            # Compute real-time FPS
            t_end = time.time()
            fps_live = 1.0 / (t_end - t_start) if (t_end - t_start) > 0 else 30.0

            if current_view == "grid" and proc is not None:
                display_img = build_grid_view(proc, disp_w, disp_h)
            elif current_view == "gray" and proc is not None:
                display_img = create_annotated_tile(proc["gray"], "Grayscale")
            elif current_view == "blurred" and proc is not None:
                display_img = create_annotated_tile(proc["blurred"], "Gaussian Blur")
            elif current_view == "edges" and proc is not None:
                display_img = create_annotated_tile(proc["vertical_edges"], "Vertical Edges (Sobel-X)")
            elif current_view == "original" and proc is not None:
                display_img = create_annotated_tile(proc["original"], "Original Stream")
            else:
                display_img = annotated_frame.copy()
                banner_txt = f"FPS: {fps_live:.1f} | Frame: {frame_count} | Plates: {len(detections)}"
                cv2.rectangle(display_img, (10, 10), (360, 42), (20, 20, 20), -1)
                cv2.putText(display_img, banner_txt, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

            if writer is not None:
                writer.write(display_img)
                if max_frames > 0 and processed_count >= max_frames:
                    print(f"\nReached max_frames={max_frames}. Saved video to: {save_video_path}")
                    break
                continue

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

            if max_frames > 0 and processed_count >= max_frames:
                break

    finally:
        if writer is not None:
            writer.release()
        cap.release()
        if not headless:
            cv2.destroyAllWindows()


def main():
    args = parse_args()
    run_pipeline(
        video_source=args.video,
        initial_view=args.view,
        model_path=args.model,
        detector_path=args.detector,
        detector_conf=args.detector_conf,
        ocr_backend=args.ocr,
        use_tesseract=args.use_tesseract,
        require_valid_plate=args.require_valid_plate,
        min_ocr_conf=args.min_ocr_conf,
        frame_skip=args.frame_skip,
        max_frames=args.max_frames,
        save_video_path=args.save_video,
        min_area=args.min_area,
        max_area=args.max_area,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        csv_log_path=args.csv,
    )


if __name__ == "__main__":
    main()
