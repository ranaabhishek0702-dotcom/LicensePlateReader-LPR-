"""
src/indian_plate_ocr.py - Fast Cross-Platform Indian Plate OCR & Syntax Validator

Combines RapidOCR (pure ONNX Runtime — fast on CPU across macOS, Linux, Windows,
Raspberry Pi, and cloud containers without PyTorch/TensorFlow) with Indian license
plate format validation and position-aware character correction.

Speed + Accuracy Strategy (benchmarked on 254 real labeled Indian plates):
  1. Fast path for 1-line plates (w/h >= 2.0): direct recognition (`use_det=False`)
     in ~10-15 ms. If it produces a valid Indian plate at >= 0.90 conf, return immediately!
  2. Accurate DBNet path: proportional white border padding stops DBNet from
     clipping or splitting characters into overlapping sub-boxes. Strict 2D row
     clustering cleanly orders BOTH 1-line (cars/buses) and 2-line (bikes/autos/trucks).
  3. Enhancement fallback: CLAHE luminance boost only when passes 1 & 2 miss.
"""

from typing import Any, Dict, List, Optional, Tuple
import re

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

from src.ocr import Recognizer


# Valid Indian State and Union Territory RTO prefixes
INDIAN_STATE_CODES = frozenset({
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN",
    "GA", "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD",
    "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY",
    "RJ", "SK", "TN", "TR", "TS", "UK", "UP", "WB",
})

_CHAR_TO_DIGIT = {
    "O": "0", "Q": "0", "D": "0", "C": "0",
    "I": "1", "L": "1", "T": "1", "J": "1",
    "Z": "2",
    "E": "3",
    "A": "4",
    "S": "5",
    "G": "6", "b": "6",
    "B": "8",
    "P": "9",
}

_DIGIT_TO_CHAR = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "3": "B",
    "4": "A",
    "5": "S",
    "6": "G",
    "7": "T",
    "8": "B",
    "9": "P",
}

_STD_PATTERN = re.compile(r"^([A-Z]{2})(\d{2})([A-Z]{1,3})(\d{4})$")
_DL_PATTERN = re.compile(r"^(DL)(\d{1,2})([A-Z]{1,3})(\d{4})$")
_BH_PATTERN = re.compile(r"^(\d{2})(BH)(\d{4})([A-Z]{1,2})$")


def _to_letter(ch: str) -> str:
    return _DIGIT_TO_CHAR.get(ch, ch)


def _to_digit(ch: str) -> str:
    return _CHAR_TO_DIGIT.get(ch, ch)


def _strip_ind_prefix(text: str) -> str:
    """Removes leading HSRP 'IND' hologram text if OCR picked it up."""
    if len(text) >= 11 and text.startswith("IND"):
        return text[3:]
    for prefix_len in (3, 2, 1):
        if len(text) - prefix_len >= 8:
            candidate = text[prefix_len:]
            if candidate[:2] in INDIAN_STATE_CODES and text[:prefix_len] in {
                "INO", "1ND", "IND", "ND", "IN", "ID", "MD", "I", "1", "D", "O",
            }:
                return candidate
    return text


def normalize_plate_text(raw: str) -> str:
    """Uppercases and strips everything except A-Z and 0-9."""
    return re.sub(r"[^A-Z0-9]", "", raw.upper())


def _try_standard(s: str) -> Optional[str]:
    """
    Maps a cleaned string (length 8..11) to SS DD [A-Z]{1,3} DDDD (or DL 1-2 digits).
    Always prefers layouts requiring the FEWEST OCR character substitutions so
    already-valid single-digit Delhi plates like 'DL8CX4850' are never corrupted
    into 'DL80X4850'.
    """
    n = len(s)
    if n < 8 or n > 11:
        return None

    best_candidate: Optional[str] = None
    best_edits = 999

    for rto_len in (2, 1):
        series_len = n - 2 - rto_len - 4
        if not (1 <= series_len <= 3):
            continue
        st_len = 2
        st_raw = s[:st_len]
        rto_raw = s[st_len : st_len + rto_len]
        ser_raw = s[st_len + rto_len : st_len + rto_len + series_len]
        num_raw = s[st_len + rto_len + series_len :]

        st = "".join(_to_letter(c) for c in st_raw)
        if st not in INDIAN_STATE_CODES:
            continue
        if rto_len == 1 and st != "DL":
            continue

        rto = "".join(_to_digit(c) for c in rto_raw)
        ser = "".join(_to_letter(c) for c in ser_raw)
        num = "".join(_to_digit(c) for c in num_raw)

        if not (rto.isdigit() and ser.isalpha() and num.isdigit()):
            continue

        candidate = f"{st}{rto}{ser}{num}"
        if rto_len == 2 and not _STD_PATTERN.match(candidate):
            continue
        if rto_len == 1 and not _DL_PATTERN.match(candidate):
            continue

        edits = sum(1 for a, b in zip(s, candidate) if a != b)
        # Prefer fewest edits; break ties in favor of 2-digit RTO (standard nationwide)
        if edits < best_edits or (edits == best_edits and rto_len == 2):
            best_candidate = candidate
            best_edits = edits

    return best_candidate


def _try_bh(s: str) -> Optional[str]:
    """Maps a cleaned string (length 9..10) to BH series: YY BH DDDD [A-Z]{1,2}."""
    n = len(s)
    if n not in (9, 10):
        return None
    yy = "".join(_to_digit(c) for c in s[:2])
    bh = "".join(_to_letter(c) for c in s[2:4])
    num = "".join(_to_digit(c) for c in s[4:8])
    ser = "".join(_to_letter(c) for c in s[8:])
    if yy.isdigit() and bh == "BH" and num.isdigit() and ser.isalpha():
        candidate = f"{yy}{bh}{num}{ser}"
        if _BH_PATTERN.match(candidate):
            return candidate
    return None


def validate_and_correct_indian_plate(raw_text: str) -> Tuple[str, bool]:
    """
    Cleans raw OCR output and applies position-aware correction for Indian plates.

    Returns:
        Tuple of (formatted_plate_text, is_valid_indian_plate).
    """
    cleaned = normalize_plate_text(raw_text)
    if not cleaned:
        return "", False

    candidates = [cleaned]
    stripped = _strip_ind_prefix(cleaned)
    if stripped != cleaned:
        candidates.insert(0, stripped)

    # Also test trimming a stray leading/trailing single char (bolt/frame noise)
    for base in list(candidates):
        if len(base) >= 10:
            candidates.append(base[1:])
            candidates.append(base[:-1])

    for cand in candidates:
        res = _try_standard(cand)
        if res is not None:
            return res, True
        res_bh = _try_bh(cand)
        if res_bh is not None:
            return res_bh, True

    return stripped, False


def _order_ocr_lines_2d(items: List[Any]) -> Tuple[List[Tuple[str, float]], int]:
    """
    Orders RapidOCR text boxes in natural reading order for BOTH 1-line and 2-line plates.
    Uses a tight vertical tolerance (0.45 * min row height) so stacked 2-line plates
    never collapse onto the same row, while dropping heavily overlapping duplicate boxes.
    """
    entries = []
    for item in items:
        poly, text, score = item
        if not text:
            continue
        pts = np.asarray(poly, dtype=np.float32)
        x_min = float(pts[:, 0].min())
        x_max = float(pts[:, 0].max())
        y_min = float(pts[:, 1].min())
        y_max = float(pts[:, 1].max())
        cy = 0.5 * (y_min + y_max)
        h = max(1.0, y_max - y_min)
        area = max(1.0, (x_max - x_min) * h)
        entries.append((cy, h, x_min, x_max, y_min, y_max, area, str(text), float(score)))

    if not entries:
        return [], 0

    # Deduplicate boxes where a smaller box is largely contained inside a higher-scoring box
    entries.sort(key=lambda e: (e[8], len(normalize_plate_text(e[7]))), reverse=True)
    kept = []
    for e in entries:
        duplicate = False
        for k in kept:
            ix1 = max(e[2], k[2])
            iy1 = max(e[4], k[4])
            ix2 = min(e[3], k[3])
            iy2 = min(e[5], k[5])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter / e[6] > 0.65:
                duplicate = True
                break
        if not duplicate:
            kept.append(e)

    # Sort roughly top-to-bottom by vertical center
    kept.sort(key=lambda e: e[0])

    # Cluster into horizontal rows with strict tolerance for 2-line bike/auto/truck plates
    rows: List[List[Any]] = []
    for e in kept:
        cy, h = e[0], e[1]
        placed = False
        for row in rows:
            avg_cy = sum(r[0] for r in row) / len(row)
            min_h = min(min(r[1] for r in row), h)
            if abs(cy - avg_cy) <= 0.45 * min_h:
                row.append(e)
                placed = True
                break
        if not placed:
            rows.append([e])

    rows.sort(key=lambda row: sum(r[0] for r in row) / len(row))
    ordered: List[Tuple[str, float]] = []
    for row in rows:
        row.sort(key=lambda e: e[2])
        for e in row:
            ordered.append((e[7], e[8]))
    return ordered, len(rows)


def _pad_for_dbnet(plate_img: Any, max_width: int = 512) -> Any:
    """
    Adds generous constant white border padding around a tight plate crop so DBNet
    does not split characters or return 0 boxes on edge-to-edge crops.
    """
    bgr = cv2.cvtColor(plate_img, cv2.COLOR_GRAY2BGR) if len(plate_img.shape) == 2 else plate_img
    h, w = bgr.shape[:2]

    # Mildly upscale tiny plates (e.g. 16-28px tall) so strokes remain crisp
    if h < 48:
        scale = min(2.5, 48.0 / float(max(h, 1)))
        if w * scale > max_width:
            scale = max_width / float(max(w, 1))
        if scale > 1.05:
            bgr = cv2.resize(
                bgr,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_CUBIC,
            )
            h, w = bgr.shape[:2]
    elif w > max_width:
        scale = max_width / float(w)
        bgr = cv2.resize(
            bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        h, w = bgr.shape[:2]

    pad = max(16, min(32, int(round(0.22 * h))))
    return cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def _enhance_contrast_clahe(bgr: Any) -> Any:
    """Applies mild CLAHE luminance boost for dark/night/glare plates."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    l_ch = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


class RapidOCRRecognizer(Recognizer):
    """
    Whole-plate OCR backend powered by RapidOCR (ONNX Runtime).
    Combines fast direct recognition for 1-line plates (~10 ms) with padded
    DBNet + 2D row ordering for 2-line and tilted/angled Indian plates.
    """

    def __init__(self, use_angle_cls: bool = False):
        self.engine = None
        self.use_angle_cls = use_angle_cls
        self._init_engine()

    def _init_engine(self):
        try:
            from rapidocr_onnxruntime import RapidOCR
            self.engine = RapidOCR()
        except Exception:
            self.engine = None

    @property
    def is_available(self) -> bool:
        return self.engine is not None

    def _run_rec_only(self, img: Any) -> Tuple[str, float]:
        res, _ = self.engine(img, use_det=False, use_cls=False, use_rec=True)
        if not res or not res[0]:
            return "", 0.0
        text, score = res[0]
        return normalize_plate_text(str(text)), float(score)

    def _run_det_rec(self, img: Any) -> Tuple[str, float, int]:
        res, _ = self.engine(img, use_det=True, use_cls=self.use_angle_cls, use_rec=True)
        if not res:
            return "", 0.0, 0

        ordered, row_count = _order_ocr_lines_2d(res)
        if not ordered:
            return "", 0.0, 0

        filtered = []
        for text, score in ordered:
            clean = normalize_plate_text(text)
            if not clean:
                continue
            # Drop HSRP hologram token when main plate text is present
            if clean in {"IND", "INO", "1ND"} and len(ordered) > 1:
                continue
            filtered.append((clean, score))

        if not filtered:
            return "", 0.0, 0

        combined_text = "".join(t for t, _ in filtered)
        total_len = sum(len(t) for t, _ in filtered)
        weighted_conf = sum(len(t) * s for t, s in filtered) / float(max(total_len, 1))
        return combined_text, float(weighted_conf), row_count

    def _score_candidate(self, is_valid: bool, conf: float, text: str) -> float:
        """Ranks competing OCR passes: strongly prefers valid Indian syntax & high conf."""
        base = conf + (1.0 if is_valid else 0.0)
        if not is_valid and len(text) >= 8:
            base += 0.1
        return base

    def recognize_plate(self, plate_img: Any, enhance_fallback: bool = True) -> Dict[str, Any]:
        """
        Reads a full license plate crop (1-line or 2-line) and returns:
          - 'raw_text': raw OCR text
          - 'text': Indian-syntax-corrected plate string
          - 'confidence': confidence score [0.0, 1.0]
          - 'is_valid': True if text matches standard or BH Indian plate syntax
          - 'is_multiline': True when 2+ text rows were detected
        """
        if self.engine is None:
            raise RuntimeError(
                "rapidocr-onnxruntime is not installed. "
                "Install via: pip install rapidocr-onnxruntime onnxruntime"
            )
        if cv2 is None or np is None or plate_img is None or plate_img.size == 0:
            return {
                "raw_text": "",
                "text": "",
                "confidence": 0.0,
                "is_valid": False,
                "is_multiline": False,
            }

        bgr = cv2.cvtColor(plate_img, cv2.COLOR_GRAY2BGR) if len(plate_img.shape) == 2 else plate_img
        h, w = bgr.shape[:2]
        aspect = w / float(max(h, 1))

        best = ("", "", 0.0, False, 0)  # (raw, corr, conf, is_valid, row_count)
        best_score = -1.0

        def consider(raw: str, conf: float, rows: int):
            nonlocal best, best_score
            if not raw:
                return
            corr, valid = validate_and_correct_indian_plate(raw)
            sc = self._score_candidate(valid, conf, corr)
            if sc > best_score:
                best = (raw, corr, conf, valid, rows)
                best_score = sc

        # Pass 1 (ultra-fast ~10 ms): direct recognition on horizontal 1-line plates
        if aspect >= 2.0:
            r_raw, r_conf = self._run_rec_only(bgr)
            consider(r_raw, r_conf, 1 if r_raw else 0)
            if best[3] and best[2] >= 0.90:
                return {
                    "raw_text": best[0],
                    "text": best[1],
                    "confidence": best[2],
                    "is_valid": best[3],
                    "is_multiline": False,
                }

        # Pass 2: DBNet + Rec with generous white border padding (fixes split/clipped/2-line plates)
        padded = _pad_for_dbnet(bgr)
        d_raw, d_conf, d_rows = self._run_det_rec(padded)
        consider(d_raw, d_conf, d_rows)

        # Pass 3 (only if still invalid or low confidence): CLAHE contrast boost on padded crop
        if enhance_fallback and (not best[3] or best[2] < 0.78):
            enhanced = _enhance_contrast_clahe(padded)
            e_raw, e_conf, e_rows = self._run_det_rec(enhanced)
            consider(e_raw, e_conf, e_rows)

        return {
            "raw_text": best[0],
            "text": best[1],
            "confidence": best[2],
            "is_valid": best[3],
            "is_multiline": best[4] >= 2,
        }

    def recognize_char(self, char_img: Any) -> Tuple[str, float]:
        """Compatibility implementation for the Recognizer base interface."""
        if self.engine is None or char_img is None or char_img.size == 0:
            return "", 0.0
        text, conf = self._run_rec_only(char_img)
        return (text[:1], conf) if text else ("", 0.0)

    def recognize(self, char_images: List[Any]) -> str:
        if len(char_images) == 1:
            return self.recognize_plate(char_images[0])["text"]
        return super().recognize(char_images)
