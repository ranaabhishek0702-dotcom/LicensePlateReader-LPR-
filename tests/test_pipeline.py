"""Integration tests for tracker, OCR caching, and ONNX end-to-end pipeline."""

from pathlib import Path
import cv2
import pytest

from src.pipeline import TemporalStabilizer, ANPRPipeline


def test_temporal_stabilizer_confidence_and_valid_bonus():
    st = TemporalStabilizer(window_size=5, max_distance=50.0, reocr_interval=4, cache_min_conf=0.85)
    tid = st.match_track((100.0, 100.0), frame_idx=1)
    # Weak invalid reading first
    st.record_ocr(tid, 1, "WE10B0442", "WE10B0442", 0.70, 9, False, False)
    # Strong valid reading second -> valid 1.5x bonus should win
    res = st.record_ocr(tid, 2, "WB10B0442", "WB10B0442", 0.92, 9, True, False)
    assert res == "WB10B0442"
    # Should serve cached result on frame 3..5 (< reocr_interval=4)
    assert st.get_cached_ocr(tid, 3) is not None
    assert st.get_cached_ocr(tid, 5) is not None
    # Cache expires at frame 6 (6 - 2 == 4)
    assert st.get_cached_ocr(tid, 6) is None


def test_temporal_stabilizer_separates_distant_vehicles():
    st = TemporalStabilizer(max_distance=50.0)
    t1 = st.match_track((100.0, 100.0), frame_idx=1)
    t2 = st.match_track((300.0, 100.0), frame_idx=1)
    assert t1 != t2


def test_end_to_end_sample_car():
    sample = Path("data/sample_car.jpg")
    onnx = Path("models/plate_detector_yolo.onnx")
    if not sample.exists() or not onnx.exists():
        pytest.skip("Sample image or ONNX model missing")

    pipe = ANPRPipeline(detector_path=str(onnx), ocr_backend="auto", detector_conf=0.40)
    img = cv2.imread(str(sample))
    annotated, dets = pipe.process_frame(img, use_tracking=False)

    assert annotated.shape == img.shape
    assert len(dets) == 1
    d = dets[0]
    assert d.cleaned_text == "DL01AB1234"
    assert d.is_valid_plate is True
    assert d.confidence >= 0.85
    assert pipe.last_metrics.total_ms > 0


def test_tiled_fallback_finds_small_distant_plate():
    import numpy as np
    from src.yolo_plate_finder import YOLOPlateFinder

    sample = Path("data/sample_car.jpg")
    onnx = Path("models/plate_detector_yolo.onnx")
    if not sample.exists() or not onnx.exists():
        pytest.skip("Sample image or ONNX model missing")

    # Place a small copy of sample_car.jpg inside a large 2400x1600 canvas
    # to simulate a distant vehicle in a high-res photo.
    car = cv2.imread(str(sample))
    small_car = cv2.resize(car, (420, 260), interpolation=cv2.INTER_AREA)
    canvas = np.full((1600, 2400, 3), 40, dtype=np.uint8)
    canvas[1000:1260, 1400:1820] = small_car

    yf = YOLOPlateFinder(str(onnx), conf=0.40)
    # Tiled fallback should run automatically on high-res image and detect cleanly
    cands = yf.find_possible_plates(canvas, auto_tile=True)
    assert len(cands) >= 1
    bx1, by1 = int(cands[0]["box"][:, 0].min()), int(cands[0]["box"][:, 1].min())
    bx2, by2 = int(cands[0]["box"][:, 0].max()), int(cands[0]["box"][:, 1].max())
    assert 1380 <= bx1 <= 1840 and 980 <= by1 <= 1280
    assert bx2 > bx1 and by2 > by1
