"""
src/yolo_plate_finder.py - Learned License Plate Localization (ONNX Runtime / YOLOv8)

Drop-in replacement for classical PlateFinder.find_possible_plates() that supports:
  1. Pure ONNX Runtime (.onnx) — runs everywhere (macOS, Windows, Linux, Raspberry Pi,
     cloud CPU) with zero PyTorch or Ultralytics dependency at runtime!
  2. Ultralytics PyTorch (.pt) — optional GPU/MPS backend for training & evaluation.

Returns candidate dictionaries matching PlateFinder ('contour', 'rect', 'box')
plus 'confidence'.
"""

from typing import Any, Dict, List, Optional, Tuple
import os

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None


def _auto_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "0"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _letterbox(
    img: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resizes and pads image to target shape while preserving aspect ratio."""
    h, w = img.shape[:2]
    target_h, target_w = new_shape
    r = min(target_w / float(w), target_h / float(h))
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = (target_w - new_unpad[0]) / 2.0
    dh = (target_h - new_unpad[1]) / 2.0

    if (w, h) != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, r, (dw, dh)


class YOLOPlateFinder:
    """
    Localizes Indian license plates for all vehicle types (cars, bikes, autos,
    buses, trucks) using either a lightweight ONNX model (default, cross-platform)
    or an Ultralytics PyTorch .pt model.
    """

    def __init__(
        self,
        model_path: str = "models/plate_detector_yolo.onnx",
        conf: float = 0.35,
        iou: float = 0.45,
        imgsz: int = 640,
        device: Optional[str] = None,
    ):
        self.model_path = model_path
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        self.backend = None
        self.model = None
        self._ort_session = None
        self._ort_input_name = None
        self.last_used_tiling = False
        self._load_model()

    def _load_model(self):
        # Auto-fallback between .onnx and .pt when using default path
        resolved_path = self.model_path
        if not os.path.exists(resolved_path):
            base, ext = os.path.splitext(resolved_path)
            alt = base + (".pt" if ext.lower() == ".onnx" else ".onnx")
            if os.path.exists(alt):
                resolved_path = alt
            else:
                return
        self.model_path = resolved_path

        if resolved_path.lower().endswith(".onnx"):
            import onnxruntime as ort
            available = ort.get_available_providers()
            providers = [
                p for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider")
                if p in available
            ] or ["CPUExecutionProvider"]
            self._ort_session = ort.InferenceSession(resolved_path, providers=providers)
            self._ort_input_name = self._ort_session.get_inputs()[0].name
            self.backend = "onnx"
            self.device = self._ort_session.get_providers()[0]
            # Infer static input resolution if specified by model
            in_shape = self._ort_session.get_inputs()[0].shape
            if len(in_shape) == 4 and isinstance(in_shape[2], int) and isinstance(in_shape[3], int):
                self.imgsz = in_shape[2]
        else:
            from ultralytics import YOLO
            self.device = self.device if self.device is not None else _auto_device()
            self.model = YOLO(resolved_path)
            self.backend = "pytorch"

    @property
    def is_available(self) -> bool:
        return self._ort_session is not None or self.model is not None

    def _predict_onnx(self, img: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        orig_h, orig_w = img.shape[:2]
        padded, ratio, (dw, dh) = _letterbox(img, (self.imgsz, self.imgsz))

        # BGR -> RGB, HWC -> NCHW float32 [0, 1]
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]

        outputs = self._ort_session.run(None, {self._ort_input_name: blob})[0]
        # YOLOv8 ONNX output shape: (1, 4 + nc, num_anchors) -> transpose to (num_anchors, 4 + nc)
        preds = np.squeeze(outputs, axis=0)
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T

        if preds.shape[1] < 5:
            return []

        boxes_xywh = preds[:, :4]
        scores = preds[:, 4:].max(axis=1)
        keep = scores >= self.conf
        if not np.any(keep):
            return []

        boxes_xywh = boxes_xywh[keep]
        scores = scores[keep]

        # Convert cx, cy, w, h -> x1, y1, w, h for cv2.dnn.NMSBoxes
        cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
        x1 = cx - bw / 2.0
        y1 = cy - bh / 2.0
        nms_boxes = np.stack([x1, y1, bw, bh], axis=1).tolist()

        indices = cv2.dnn.NMSBoxes(
            nms_boxes, scores.tolist(), score_threshold=self.conf, nms_threshold=self.iou
        )
        if len(indices) == 0:
            return []

        results = []
        for idx in np.array(indices).flatten():
            bx, by, w, h = boxes_xywh[idx]
            # Un-letterbox back to original image coordinates
            px1 = int(round(max(0.0, min(orig_w, (bx - w / 2.0 - dw) / ratio))))
            py1 = int(round(max(0.0, min(orig_h, (by - h / 2.0 - dh) / ratio))))
            px2 = int(round(max(0.0, min(orig_w, (bx + w / 2.0 - dw) / ratio))))
            py2 = int(round(max(0.0, min(orig_h, (by + h / 2.0 - dh) / ratio))))
            if px2 > px1 and py2 > py1:
                results.append((px1, py1, px2, py2, float(scores[idx])))
        return results

    def _predict_pytorch(self, img: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        results = self.model.predict(
            source=img,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []
        xyxy_arr = results[0].boxes.xyxy.cpu().numpy()
        conf_arr = results[0].boxes.conf.cpu().numpy()
        return [
            (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)), float(score))
            for (x1, y1, x2, y2), score in zip(xyxy_arr, conf_arr)
        ]

    def _predict_single(self, img: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        return (
            self._predict_onnx(img) if self.backend == "onnx" else self._predict_pytorch(img)
        )

    def _predict_tiled(
        self,
        img: np.ndarray,
        overlap: float = 0.25,
    ) -> List[Tuple[int, int, int, int, float]]:
        """
        Runs overlapping tile inference (adaptive 2x2 up to 3x3 grid depending on
        image size/aspect ratio) to catch small/distant license plates in high-res
        photos that shrink too much when letterboxed straight to 640x640.
        """
        h, w = img.shape[:2]
        # Target ~850px per tile (capped at 3 tiles per axis to keep latency bounded)
        cols = max(1, min(3, int(np.ceil(w / 850.0))))
        rows = max(1, min(3, int(np.ceil(h / 850.0))))
        if cols == 1 and rows == 1:
            return []

        tile_w = int(round(w / (cols - (cols - 1) * overlap)))
        tile_h = int(round(h / (rows - (rows - 1) * overlap)))
        step_x = int(round(tile_w * (1.0 - overlap)))
        step_y = int(round(tile_h * (1.0 - overlap)))

        xs = [min(max(0, c * step_x), max(0, w - tile_w)) for c in range(cols)]
        ys = [min(max(0, r * step_y), max(0, h - tile_h)) for r in range(rows)]
        # Deduplicate tile origins while preserving order
        xs = list(dict.fromkeys(xs))
        ys = list(dict.fromkeys(ys))

        all_boxes: List[List[float]] = []
        all_scores: List[float] = []
        for ty in ys:
            for tx in xs:
                tile = img[ty : ty + tile_h, tx : tx + tile_w]
                if tile.size == 0:
                    continue
                for x1, y1, x2, y2, score in self._predict_single(tile):
                    gx1 = max(0, min(w, x1 + tx))
                    gy1 = max(0, min(h, y1 + ty))
                    gx2 = max(0, min(w, x2 + tx))
                    gy2 = max(0, min(h, y2 + ty))
                    if gx2 > gx1 and gy2 > gy1:
                        all_boxes.append([float(gx1), float(gy1), float(gx2 - gx1), float(gy2 - gy1)])
                        all_scores.append(score)

        if not all_boxes:
            return []

        indices = cv2.dnn.NMSBoxes(
            all_boxes, all_scores, score_threshold=self.conf, nms_threshold=self.iou
        )
        if len(indices) == 0:
            return []

        merged = []
        for idx in np.array(indices).flatten():
            x, y, bw, bh = all_boxes[idx]
            merged.append((int(round(x)), int(round(y)), int(round(x + bw)), int(round(y + bh)), float(all_scores[idx])))
        return merged

    def find_possible_plates(self, img: Any, auto_tile: bool = False) -> List[Dict[str, Any]]:
        """
        Detects license plate bounding boxes in a BGR image.

        When `auto_tile=True` and a high-resolution image (max side > 850px)
        yields zero full-frame detections, automatically retries with
        overlapping tiles + NMS to catch small or distant plates.

        Returns a list of candidate dicts matching PlateFinder:
          - 'contour': 4-point contour array of shape (4, 1, 2)
          - 'rect': ((cx, cy), (w, h), 0.0)
          - 'box': int 4-point corner array of shape (4, 2)
          - 'confidence': float detection confidence [0.0, 1.0]
        """
        if not self.is_available:
            raise RuntimeError(
                f"YOLO detector not loaded from '{self.model_path}'. "
                "Train or export it first using: python3 train_detector.py"
            )
        if cv2 is None or np is None or img is None or img.size == 0:
            return []

        self.last_used_tiling = False
        raw_boxes = self._predict_single(img)

        if auto_tile and not raw_boxes and max(img.shape[:2]) > 850:
            raw_boxes = self._predict_tiled(img)
            self.last_used_tiling = True

        candidates: List[Dict[str, Any]] = []
        for ix1, iy1, ix2, iy2, score in raw_boxes:
            w = max(1.0, float(ix2 - ix1))
            h = max(1.0, float(iy2 - iy1))
            cx = ix1 + w / 2.0
            cy = iy1 + h / 2.0

            box = np.array(
                [[ix1, iy1], [ix2, iy1], [ix2, iy2], [ix1, iy2]],
                dtype=np.intp,
            )
            contour = box.reshape((-1, 1, 2)).astype(np.int32)
            rect = ((cx, cy), (w, h), 0.0)

            candidates.append({
                "contour": contour,
                "rect": rect,
                "box": box,
                "confidence": score,
            })

        candidates.sort(key=lambda c: c["confidence"], reverse=True)
        return candidates
