"""
src/pipeline.py - End-to-End ANPR Pipeline with Per-Track OCR Caching

Integrates:
  - Stage 1: Cross-platform YOLOv8 plate detector (ONNX Runtime or PyTorch)
             with optional fallback to classical OpenCV PlateFinder
  - Stage 2: RapidOCR (ONNX Runtime) whole-plate reader for 1-line & 2-line
             Indian plates (cars, bikes, scooters, autos, buses, trucks), or
             legacy Keras CNN / Tesseract backends
  - Stage 3: Indian plate syntax validation & position-aware confusion correction
  - Stage 4: Confidence-weighted temporal tracking + per-track OCR caching
             (massive FPS boost on live video without hurting accuracy)
"""

from collections import deque, defaultdict
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any
import os
import re
import time

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

from src.plate_finder import PlateFinder
from src.yolo_plate_finder import YOLOPlateFinder
from src.ocr import Recognizer, KerasCNNRecognizer, TesseractRecognizer
from src.indian_plate_ocr import RapidOCRRecognizer, validate_and_correct_indian_plate


@dataclass
class PlateDetection:
    """Represents a single plate detection event within a frame."""
    box: Any                           # 4-point polygon coordinates
    rect: Tuple                        # ((cx, cy), (w, h), angle)
    raw_text: str                      # Raw recognized text string from OCR
    cleaned_text: str                  # Syntax-validated / corrected text string
    confidence: float                  # OCR confidence [0.0 - 1.0]
    char_count: int                    # Character count
    stabilized_text: str = ""          # Temporally filtered text string
    detector_conf: float = 1.0         # Plate detector confidence [0.0 - 1.0]
    is_valid_plate: bool = False       # Matches Indian plate syntax (std / BH)
    is_multiline: bool = False         # True when 2+ text rows detected
    track_id: int = -1                 # Persistent track identifier (-1 if untracked)
    ocr_cached: bool = False           # True when text was reused from track cache


@dataclass
class FrameMetrics:
    """Per-frame timing breakdown for telemetry & benchmarking."""
    det_ms: float = 0.0
    ocr_ms: float = 0.0
    total_ms: float = 0.0
    ocr_calls: int = 0
    ocr_cache_hits: int = 0


class TemporalStabilizer:
    """
    Associates plate boxes across video frames, performs confidence-weighted
    majority voting (with a 1.5x bonus for valid Indian plate syntax), and
    caches high-confidence reads to avoid redundant OCR on every frame.
    """

    def __init__(
        self,
        window_size: int = 9,
        max_distance: float = 65.0,
        max_gap: int = 12,
        reocr_interval: int = 8,
        cache_min_conf: float = 0.88,
    ):
        self.window_size = window_size
        self.max_distance = max_distance
        self.max_gap = max_gap
        self.reocr_interval = reocr_interval
        self.cache_min_conf = cache_min_conf
        self.tracks: Dict[int, Dict[str, Any]] = {}
        self.next_track_id = 1

    def match_track(self, center: Tuple[float, float], frame_idx: int) -> int:
        """Matches a detection center to an active track ID or allocates a new one."""
        cx, cy = center
        matched_id = None
        min_dist = float("inf")

        for track_id, data in self.tracks.items():
            if frame_idx - data["last_seen"] > self.max_gap:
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
                "last_ocr_frame": -9999,
                "best_valid": None,  # (text, raw_text, conf, is_multiline)
                "last_result": None,  # (raw_text, text, conf, char_count, is_valid, is_multiline)
                "hits": 0,
            }

        track = self.tracks[matched_id]
        track["center"] = (cx, cy)
        track["last_seen"] = frame_idx
        track["hits"] += 1

        if len(self.tracks) > 120:
            stale = [tid for tid, d in self.tracks.items() if frame_idx - d["last_seen"] > 60]
            for tid in stale:
                del self.tracks[tid]

        return matched_id

    def get_cached_ocr(self, track_id: int, frame_idx: int) -> Optional[Tuple[str, str, float, int, bool, bool]]:
        """
        Returns cached OCR result if this track already has a strong valid Indian
        plate read and was OCR'd within the last `reocr_interval` frames.
        """
        track = self.tracks.get(track_id)
        if not track or track["last_result"] is None:
            return None

        frames_since_ocr = frame_idx - track["last_ocr_frame"]
        raw_text, text, conf, char_count, is_valid, is_multiline = track["last_result"]
        if is_valid and conf >= self.cache_min_conf and frames_since_ocr < self.reocr_interval:
            return track["last_result"]
        return None

    def record_ocr(
        self,
        track_id: int,
        frame_idx: int,
        raw_text: str,
        cleaned_text: str,
        confidence: float,
        char_count: int,
        is_valid: bool,
        is_multiline: bool,
    ) -> str:
        """Records a fresh OCR observation into the track and returns stabilized text."""
        track = self.tracks[track_id]
        track["last_ocr_frame"] = frame_idx
        track["last_result"] = (raw_text, cleaned_text, confidence, char_count, is_valid, is_multiline)

        if is_valid:
            prev = track["best_valid"]
            if prev is None or confidence >= prev[2]:
                track["best_valid"] = (cleaned_text, raw_text, confidence, is_multiline)

        if cleaned_text:
            weight = max(0.05, float(confidence)) * (1.5 if is_valid else 1.0)
            track["readings"].append((cleaned_text, weight))

        return self.get_stabilized_text(track_id) or cleaned_text

    def get_stabilized_text(self, track_id: int) -> str:
        track = self.tracks.get(track_id)
        if not track or not track["readings"]:
            return ""
        scores: Dict[str, float] = defaultdict(float)
        for reading_text, reading_weight in track["readings"]:
            scores[reading_text] += reading_weight
        return max(scores.items(), key=lambda kv: kv[1])[0]

    def update(
        self,
        center: Tuple[float, float],
        text: str,
        frame_idx: int,
        confidence: float = 1.0,
        is_valid: bool = False,
    ) -> str:
        """Backwards-compatible single-call API."""
        if not text:
            return ""
        tid = self.match_track(center, frame_idx)
        return self.record_ocr(tid, frame_idx, text, text, confidence, len(text), is_valid, False)


class ANPRPipeline:
    """
    Cross-platform end-to-end Automatic Number Plate Recognition pipeline
    supporting all Indian vehicle types (cars, bikes, scooters, autos, buses, trucks).
    """

    def __init__(
        self,
        model_path: str = "models/char_cnn.keras",
        use_tesseract: bool = False,
        ocr_backend: str = "auto",
        detector_path: Optional[str] = "auto",
        detector_conf: float = 0.40,
        min_plate_area: float = 800.0,
        max_plate_area: float = 50000.0,
        min_chars: int = 4,
        max_chars: int = 12,
        stabilization_window: int = 9,
        require_valid_plate: bool = False,
        min_ocr_conf: float = 0.0,
        enable_ocr_cache: bool = True,
        reocr_interval: int = 8,
    ):
        self.plate_finder = PlateFinder(
            min_area=min_plate_area,
            max_area=max_plate_area,
        )

        # 1. Select Plate Detector (default: auto-prefer ONNX, then .pt, then classical)
        self.detector = None
        if detector_path == "auto":
            for candidate in ("models/plate_detector_yolo.onnx", "models/plate_detector_yolo.pt"):
                if os.path.exists(candidate):
                    yolo_det = YOLOPlateFinder(model_path=candidate, conf=detector_conf)
                    if yolo_det.is_available:
                        self.detector = yolo_det
                        break
        elif detector_path and detector_path.lower() != "classical":
            yolo_det = YOLOPlateFinder(model_path=detector_path, conf=detector_conf)
            if yolo_det.is_available:
                self.detector = yolo_det

        # 2. Select OCR Recognizer
        self.ocr_backend_name = "none"
        if use_tesseract or ocr_backend == "tesseract":
            self.recognizer: Recognizer = TesseractRecognizer()
            self.ocr_backend_name = "tesseract"
        elif ocr_backend == "rapidocr":
            self.recognizer = RapidOCRRecognizer()
            self.ocr_backend_name = "rapidocr"
        elif ocr_backend == "cnn":
            self.recognizer = KerasCNNRecognizer(model_path=model_path)
            self.ocr_backend_name = "cnn"
        else:
            rapid = RapidOCRRecognizer()
            if rapid.is_available:
                self.recognizer = rapid
                self.ocr_backend_name = "rapidocr"
            else:
                cnn = KerasCNNRecognizer(model_path=model_path)
                if cnn.model is not None:
                    self.recognizer = cnn
                    self.ocr_backend_name = "cnn"
                else:
                    self.recognizer = TesseractRecognizer()
                    self.ocr_backend_name = "tesseract"

        self.min_chars = min_chars
        self.max_chars = max_chars
        self.require_valid_plate = require_valid_plate
        self.min_ocr_conf = min_ocr_conf
        self.enable_ocr_cache = enable_ocr_cache
        self.stabilizer = TemporalStabilizer(
            window_size=stabilization_window,
            reocr_interval=reocr_interval,
        )
        self.frame_count = 0
        self.logged_plates = set()
        self.last_metrics = FrameMetrics()

    def reset_tracking(self):
        """Clears tracker state between independent images or video files."""
        self.stabilizer = TemporalStabilizer(
            window_size=self.stabilizer.window_size,
            max_distance=self.stabilizer.max_distance,
            max_gap=self.stabilizer.max_gap,
            reocr_interval=self.stabilizer.reocr_interval,
            cache_min_conf=self.stabilizer.cache_min_conf,
        )
        self.frame_count = 0
        self.logged_plates.clear()

    def clean_text_syntax(self, text: str) -> str:
        """Cleans alphanumeric string by stripping special chars."""
        return re.sub(r"[^A-Z0-9]", "", text.upper())

    def _recognize_crop(self, plate_crop: np.ndarray) -> Tuple[str, str, float, int, bool, bool]:
        """
        Runs OCR on a plate crop using the active backend.
        Returns: (raw_text, cleaned_text, confidence, char_count, is_valid, is_multiline)
        """
        h, w = plate_crop.shape[:2]
        is_multiline = (w / float(max(h, 1))) < 2.0

        if isinstance(self.recognizer, RapidOCRRecognizer) and self.recognizer.is_available:
            res = self.recognizer.recognize_plate(plate_crop)
            return (
                res["raw_text"],
                res["text"],
                res["confidence"],
                len(res["text"]),
                res["is_valid"],
                res["is_multiline"],
            )

        cleaned_plate, _ = self.plate_finder.clean_plate(plate_crop)
        if self.detector is not None and cleaned_plate.size < 0.6 * plate_crop.size:
            cleaned_plate = plate_crop
        seg_min_hr = 0.20 if self.detector is not None else 0.30
        seg_res = self.plate_finder.segment_chars(
            cleaned_plate,
            min_chars=self.min_chars,
            max_chars=self.max_chars,
            min_height_ratio=seg_min_hr,
        )
        characters = seg_res["characters"]
        char_count = len(characters)
        if not (self.min_chars <= char_count <= self.max_chars):
            return "", "", 0.0, char_count, False, is_multiline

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
        cleaned_text, is_valid = validate_and_correct_indian_plate(raw_text)
        mean_conf = float(np.mean(confidences)) if confidences else 0.0
        return raw_text, cleaned_text, mean_conf, char_count, is_valid, is_multiline

    def process_frame(
        self,
        frame: np.ndarray,
        use_tracking: bool = True,
    ) -> Tuple[np.ndarray, List[PlateDetection]]:
        """
        Runs full ANPR on a single frame with optional per-track OCR caching.
        Stores per-frame timing breakdown in `self.last_metrics`.
        """
        if frame is None or frame.size == 0 or cv2 is None:
            return frame, []

        t_total_start = time.perf_counter()
        self.frame_count += 1
        annotated = frame.copy()
        detections: List[PlateDetection] = []
        ocr_ms_total = 0.0
        ocr_calls = 0
        ocr_cache_hits = 0

        # 1. Locate plate candidates (auto-tile high-res still images when full frame misses)
        t_det_start = time.perf_counter()
        if self.detector is not None:
            candidates = self.detector.find_possible_plates(frame, auto_tile=not use_tracking)
        else:
            candidates = self.plate_finder.find_possible_plates(frame)
        det_ms = (time.perf_counter() - t_det_start) * 1000.0
        h_frame, w_frame = frame.shape[:2]

        for cand in candidates:
            box = cand["box"]
            rect = cand["rect"]
            det_conf = float(cand.get("confidence", 1.0))
            (cx, cy), _, _ = rect

            x1 = max(0, int(np.min(box[:, 0])))
            x2 = min(w_frame, int(np.max(box[:, 0])))
            y1 = max(0, int(np.min(box[:, 1])))
            y2 = min(h_frame, int(np.max(box[:, 1])))

            if (x2 - x1) <= 10 or (y2 - y1) <= 10:
                continue

            track_id = -1
            ocr_cached = False
            cached = None
            if use_tracking:
                track_id = self.stabilizer.match_track((cx, cy), self.frame_count)
                if self.enable_ocr_cache:
                    cached = self.stabilizer.get_cached_ocr(track_id, self.frame_count)

            if cached is not None:
                raw_text, cleaned_text, mean_conf, char_count, is_valid, is_multiline = cached
                stabilized_text = self.stabilizer.get_stabilized_text(track_id) or cleaned_text
                ocr_cached = True
                ocr_cache_hits += 1
            else:
                plate_crop = frame[y1:y2, x1:x2]
                t_ocr_start = time.perf_counter()
                raw_text, cleaned_text, mean_conf, char_count, is_valid, is_multiline = (
                    self._recognize_crop(plate_crop)
                )
                ocr_ms_total += (time.perf_counter() - t_ocr_start) * 1000.0
                ocr_calls += 1

                if use_tracking:
                    stabilized_text = self.stabilizer.record_ocr(
                        track_id, self.frame_count,
                        raw_text, cleaned_text, mean_conf, char_count, is_valid, is_multiline,
                    )
                else:
                    stabilized_text = cleaned_text

            if char_count < self.min_chars and not is_valid:
                continue
            if self.require_valid_plate and not is_valid:
                continue
            if mean_conf < self.min_ocr_conf:
                continue

            final_text = stabilized_text if stabilized_text else cleaned_text
            _, final_is_valid = validate_and_correct_indian_plate(final_text)

            detection = PlateDetection(
                box=box,
                rect=rect,
                raw_text=raw_text,
                cleaned_text=cleaned_text,
                confidence=mean_conf,
                char_count=char_count,
                stabilized_text=final_text,
                detector_conf=det_conf,
                is_valid_plate=final_is_valid,
                is_multiline=is_multiline,
                track_id=track_id,
                ocr_cached=ocr_cached,
            )
            detections.append(detection)

            # Visual annotation: emerald = verified Indian plate, amber = unverified read
            box_color = (16, 185, 129) if is_valid else (11, 158, 245)
            # BGR conversion for OpenCV: emerald (129, 185, 16), amber (11, 158, 245)
            bgr_color = (129, 185, 16) if is_valid else (11, 158, 245)
            cv2.drawContours(annotated, [box], 0, bgr_color, 3)

            display_text = detection.stabilized_text or "PLATE"
            tag = " 2L" if is_multiline else ""
            label = f"{display_text}{tag} {mean_conf * 100:.0f}%"

            font = cv2.FONT_HERSHEY_DUPLEX
            font_scale = 0.60
            thickness = 2
            (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)

            badge_x1 = max(6, min(w_frame - text_w - 18, int(cx - text_w // 2) - 6))
            badge_y1 = max(text_h + 12, y1 - 8)
            badge_x2 = badge_x1 + text_w + 12
            badge_y2 = badge_y1 - text_h - 10

            cv2.rectangle(annotated, (badge_x1, badge_y2), (badge_x2, badge_y1), (18, 22, 28), -1)
            cv2.rectangle(annotated, (badge_x1, badge_y2), (badge_x2, badge_y1), bgr_color, 2)
            cv2.putText(
                annotated,
                label,
                (badge_x1 + 6, badge_y1 - 6),
                font,
                font_scale,
                (248, 250, 252),
                thickness,
                cv2.LINE_AA,
            )

        self.last_metrics = FrameMetrics(
            det_ms=round(det_ms, 2),
            ocr_ms=round(ocr_ms_total, 2),
            total_ms=round((time.perf_counter() - t_total_start) * 1000.0, 2),
            ocr_calls=ocr_calls,
            ocr_cache_hits=ocr_cache_hits,
        )
        return annotated, detections
