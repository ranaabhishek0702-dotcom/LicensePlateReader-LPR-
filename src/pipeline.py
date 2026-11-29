"""
src/pipeline.py - End-to-End ANPR Pipeline with Temporal Stabilization

Integrates plate detection, character segmentation, and OCR recognition
with temporal tracking, majority voting, and syntax validation.
"""

from collections import deque, Counter
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any
import os
import time
import re

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

from src.plate_finder import PlateFinder
from src.ocr import Recognizer, KerasCNNRecognizer, TesseractRecognizer


@dataclass
class PlateDetection:
    """Represents a single plate detection event within a video frame."""
    box: Any                           # 4-point polygon coordinates
    rect: Tuple                        # cv2.minAreaRect tuple ((cx, cy), (w, h), angle)
    raw_text: str                      # Raw recognized text string from OCR
    cleaned_text: str                  # Syntax-validated text string
    confidence: float                  # Mean character confidence [0.0 - 1.0]
    char_count: int                    # Number of segmented characters
    stabilized_text: str = ""          # Temporally filtered text string


class TemporalStabilizer:
    """
    Stabilizes flickering text across consecutive frames using spatial proximity
    and sliding-window majority voting.
    """

    def __init__(self, window_size: int = 7, max_distance: float = 60.0):
        """
        Args:
            window_size: Number of recent frames to retain for majority voting.
            max_distance: Max pixel Euclidean distance to associate plate across frames.
        """
        self.window_size = window_size
        self.max_distance = max_distance
        # Track dict: track_id -> {'center': (cx, cy), 'readings': deque([text]), 'last_seen': frame_idx}
        self.tracks: Dict[int, Dict[str, Any]] = {}
        self.next_track_id = 1

    def update(self, center: Tuple[float, float], text: str, frame_idx: int) -> str:
        """
        Associates detection with an existing track or creates a new one,
        then returns the most frequent (majority vote) string in the buffer.
        """
        if not text:
            return ""

        cx, cy = center
        matched_id = None
        min_dist = float("inf")

        for track_id, data in self.tracks.items():
            # Only associate with tracks active in the last 15 frames
            if frame_idx - data["last_seen"] > 15:
                continue

            tcx, tcy = data["center"]
            dist = ((cx - tcx) ** 2 + (cy - tcy) ** 2) ** 0.5
            if dist < min_dist and dist <= self.max_distance:
                min_dist = dist
                matched_id = track_id

        if matched_id is None:
            matched_id = self.next_track_id
            self.next_track_id += 1
            self.tracks[matched_id] = {
                "center": (cx, cy),
                "readings": deque(maxlen=self.window_size),
                "last_seen": frame_idx,
            }

        track = self.tracks[matched_id]
        track["center"] = (cx, cy)
        track["last_seen"] = frame_idx
        track["readings"].append(text)

        # Majority vote: pick the most common reading in recent history
        counts = Counter(track["readings"])
        most_common_text, _ = counts.most_common(1)[0]
        return most_common_text


class ANPRPipeline:
    """
    Production-grade end-to-end Automatic Number Plate Recognition pipeline.
    """

    def __init__(
        self,
        model_path: str = "models/char_cnn.keras",
        use_tesseract: bool = False,
        min_plate_area: float = 800.0,
        max_plate_area: float = 50000.0,
        min_chars: int = 4,
        max_chars: int = 12,
        stabilization_window: int = 7,
    ):
        self.plate_finder = PlateFinder(
            min_area=min_plate_area,
            max_area=max_plate_area,
        )

        # Select recognizer backend
        if use_tesseract:
            self.recognizer = TesseractRecognizer()
        else:
            self.recognizer = KerasCNNRecognizer(model_path=model_path)
            # Fallback to Tesseract if Keras model is not present
            if self.recognizer.model is None:
                tess = TesseractRecognizer()
                if tess.is_available:
                    self.recognizer = tess

        self.min_chars = min_chars
        self.max_chars = max_chars
        self.stabilizer = TemporalStabilizer(window_size=stabilization_window)
        self.frame_count = 0

        # Unique logged plates: set of stabilized texts
        self.logged_plates = set()

    def clean_text_syntax(self, text: str) -> str:
        """
        Cleans alphanumeric string by stripping special chars and applying
        standard alphanumeric filtering.
        """
        # Keep only uppercase letters and digits
        cleaned = re.sub(r"[^A-Z0-9]", "", text.upper())
        return cleaned

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, List[PlateDetection]]:
        """
        Runs full ANPR on a single video frame:
          1. Detects candidate license plates
          2. Refines and segments characters
          3. Recognizes text with OCR engine
          4. Stabilizes predictions across time
          5. Annotates bounding boxes, text badges, and confidence

        Returns:
            Tuple of (annotated_frame, list_of_PlateDetection_objects)
        """
        if frame is None or frame.size == 0 or cv2 is None:
            return frame, []

        self.frame_count += 1
        annotated = frame.copy()
        detections: List[PlateDetection] = []

        # 1. Locate plate candidates
        candidates = self.plate_finder.find_possible_plates(frame)
        h_frame, w_frame = frame.shape[:2]

        for cand in candidates:
            box = cand["box"]
            rect = cand["rect"]
            (cx, cy), (bw, bh), angle = rect

            x1 = max(0, int(np.min(box[:, 0])))
            x2 = min(w_frame, int(np.max(box[:, 0])))
            y1 = max(0, int(np.min(box[:, 1])))
            y2 = min(h_frame, int(np.max(box[:, 1])))

            if (x2 - x1) <= 10 or (y2 - y1) <= 10:
                continue

            plate_crop = frame[y1:y2, x1:x2]

            # 2. Refine plate boundary and segment characters
            cleaned_plate, _ = self.plate_finder.clean_plate(plate_crop)
            seg_res = self.plate_finder.segment_chars(
                cleaned_plate,
                min_chars=self.min_chars,
                max_chars=self.max_chars,
            )

            characters = seg_res["characters"]
            char_count = len(characters)

            # Skip if character count is outside valid range
            if not (self.min_chars <= char_count <= self.max_chars):
                continue

            # 3. OCR Recognition
            char_images = [ch["patch"] for ch in characters]
            recognized_chars = []
            confidences = []

            for patch in char_images:
                try:
                    c, conf = self.recognizer.recognize_char(patch)
                    recognized_chars.append(c)
                    confidences.append(conf)
                except Exception:
                    recognized_chars.append("?")
                    confidences.append(0.0)

            raw_text = "".join(recognized_chars)
            cleaned_text = self.clean_text_syntax(raw_text)
            mean_conf = float(np.mean(confidences)) if confidences else 0.0

            # 4. Temporal Stabilization
            stabilized_text = self.stabilizer.update(
                center=(cx, cy),
                text=cleaned_text,
                frame_idx=self.frame_count,
            )

            detection = PlateDetection(
                box=box,
                rect=rect,
                raw_text=raw_text,
                cleaned_text=cleaned_text,
                confidence=mean_conf,
                char_count=char_count,
                stabilized_text=stabilized_text if stabilized_text else cleaned_text,
            )
            detections.append(detection)

            # 5. Visual Annotations on Frame
            # Draw green bounding box around plate
            cv2.drawContours(annotated, [box], 0, (0, 255, 0), 3)

            # Build sleek text overlay banner above plate
            display_text = detection.stabilized_text
            label = f"{display_text} ({mean_conf * 100:.0f}%)"

            font = cv2.FONT_HERSHEY_DUPLEX
            font_scale = 0.75
            thickness = 2
            (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

            badge_x1 = max(10, int(cx - text_w // 2) - 6)
            badge_y1 = max(text_h + 10, int(cy - max(bw, bh) // 2) - 12)
            badge_x2 = badge_x1 + text_w + 12
            badge_y2 = badge_y1 - text_h - 10

            # Background rectangle for text badge
            cv2.rectangle(annotated, (badge_x1, badge_y1), (badge_x2, badge_y2), (20, 20, 20), -1)
            cv2.rectangle(annotated, (badge_x1, badge_y1), (badge_x2, badge_y2), (0, 255, 0), 2)

            # Draw white text inside badge
            cv2.putText(
                annotated,
                label,
                (badge_x1 + 6, badge_y1 - 6),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )

        return annotated, detections
