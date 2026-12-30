> **Archived. Superseded by [platesight-tracker](https://github.com/ranaabhishek0702-dotcom/platesight-tracker).**
> Kept for history: this is the original training and evaluation project, where the YOLOv8n plate detector was trained and benchmarked. Development continues in platesight-tracker.

<div align="center">

# PlateSight IN — Indian Automatic Number Plate Recognition

**Cross-platform, end-to-end Indian ANPR for all vehicle types** — cars, SUVs, bikes, scooters, autos, buses, and trucks (1-line & 2-line plates).  
Powered by a custom-trained **YOLOv8n (ONNX Runtime)** detector + optimized **RapidOCR** + **minimum-edit Indian plate syntax validator** + **FastAPI Web Console**.

![Python](https://img.shields.io/badge/Python-3.10%20to%203.12-3776AB?logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CoreML%20%7C%20CUDA%20%7C%20CPU-005CED?logo=onnx&logoColor=white)
![YOLOv8](https://img.shields.io/badge/Detector-YOLOv8n%20mAP%4050%2099.0%25-10B981)
![FastAPI](https://img.shields.io/badge/API-FastAPI%20%2B%20WebSocket-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-31%20passing-brightgreen)
![License](https://img.shields.io/badge/Code%20MIT%20%C2%B7%20Weights%20AGPL--3.0-blue)

[Demo](#demo) · [Quick Start](#quick-start) · [Use the Model in Python](#use-the-model-in-python) · [Model Card](#model-card) · [Benchmarks](#benchmarks) · [API Reference](#api-reference)

</div>

---

> **▶ Live demo: [platesight-in.onrender.com](https://platesight-in.onrender.com)** — upload a photo and get the plate boxes plus the recognised text in the browser. Demo source: [platesight-in](https://github.com/ranaabhishek0702-dotcom/platesight-in). It runs on a free instance, so the first visit after a quiet spell can take 30-60 seconds to wake.

> **Zero PyTorch / TensorFlow required at runtime.** Runs natively via ONNX Runtime on **Apple Silicon (CoreML)**, **NVIDIA GPUs (CUDA)**, and **CPU** across macOS, Linux, Windows, cloud containers, and Raspberry Pi.

## Demo

<p align="center">
  <img src="docs/assets/demo.gif" width="88%" alt="PlateSight IN tracking an angled 2-line Indian scooter plate in Hyderabad traffic" />
  <br />
  <sub>Tracking an angled 2-line scooter plate in real traffic: occluded amber read (<code>MH49BE55</code>) upgrades to verified emerald (<code>MH49BE5557</code>, 93%, cache hit).</sub>
  <br /><br />
  <a href="https://github.com/ranaabhishek0702-dotcom/LicensePlateReader-LPR-/raw/main/docs/assets/lpr_demo.mp4"><strong>▶ Download / Play Full 62s HD Demo Video (1280×720 MP4, 2.4 MB)</strong></a>
</p>

## Visual Comparison (Classical OpenCV vs. YOLOv8n ONNX + RapidOCR)

Left: legacy Sobel-X + Otsu contour rules (`PlateFinder`).  
Right: trained `plate_detector_yolo.onnx` + RapidOCR + Indian syntax validator (green = verified Indian plate syntax, amber = raw/unverified read).

![Classical OpenCV vs YOLOv8n ONNX + RapidOCR comparison](docs/assets/comparison_grid.jpg)

---

## Benchmarks

**Provenance:** every number in this section is repo-reported. It was measured by this project on
its own held-out splits; it has not been independently reproduced or audited. The detector is a
YOLOv8n fine-tune trained here. The OCR engine is **third-party**: RapidOCR with pretrained PP-OCR
models, not trained by this project, so the OCR accuracy numbers measure RapidOCR plus the
post-processing and syntax validator in `src/indian_plate_ocr.py`.

Evaluated on strictly held-out, zero-leakage test splits (verified 0 MD5 and 0 source-image overlap across `train` / `valid` / `test`).

### Stage 1 — Plate Detection (`169 unseen test images · 171 plates`, CPU-only ORT `threads=4`)

| Detector Variant | Size | TP/FP/FN | P | R | F1 | AP@0.50 | Mean IoU | CPU p50 / p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Classical OpenCV (`PlateFinder`) | — | 80/314/91 | 0.203 | 0.468 | 0.283 | — | 0.380 | — |
| YOLOv8n FP32 ONNX | 12.18 MiB | 170/3/1 | 0.983 | 0.994 | 0.988 | 0.994 | 0.852 | 33.0 / 34.4 ms |
| YOLOv8n INT8 Dynamic | **3.32 MiB** | 170/2/1 | **0.988** | **0.994** | **0.991** | **0.994** | **0.859** | 22.1 / 23.9 ms |
| **YOLOv8n INT8 Static QDQ** *(FP32 head)* | **3.48 MiB** | **170/2/1** | **0.988** | **0.994** | **0.991** | **0.994** | 0.847 | **14.3 / 15.0 ms** |

*Ultralytics FP32 test evaluation: **mAP@0.50 = `0.990`** · **mAP@0.50:0.95 = `0.721`**.*

<p align="center">
  <img src="docs/assets/test_predictions.jpg" width="48%" alt="Held-out test set predictions" />
  <img src="docs/assets/pr_curve.svg" width="48%" alt="Precision-Recall curve" />
</p>

### Stage 2 — Indian Plate OCR + Syntax Validator (`254 real labeled crops`)

| OCR Pipeline | Exact Match (Raw) | Exact Match (+Validator) | Char Error Rate (CER) | Valid Indian Syntax | Median Latency (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| V1 Baseline RapidOCR | 49.6% (126/254) | 52.4% (133/254) | 12.76% | 78.7% | 281.9 ms |
| **V4 Optimized** *(fast `recOnly` + pad + dedup + min-edit validator)* | **70.9% (180/254)** | **71.7% (182/254)** | **6.79% (93.2% char acc)** | **83.1%** | **12.3 ms (22.9× faster)** |

### End-to-End Real Traffic Video (`720p · 30 FPS Delhi traffic`)
- **Throughput:** `7.1 – 8.2 FPS` end-to-end with per-track OCR caching (`reocr_interval=8`, `frame_skip=2`) on Apple M3 (CoreML).
- **Single-image API latency:** `52.6 ms` total (`27.9 ms` det + `10.6 ms` OCR) on `data/sample_car.jpg` → **`DL01AB1234`**.

---

## Model Card

Pretrained weights are included directly in [`models/`](models/):

| Artifact | Size | Format | Purpose |
| :--- | :---: | :---: | :--- |
| [`models/plate_detector_yolo_int8_static.onnx`](models/plate_detector_yolo_int8_static.onnx) | **3.48 MiB** | ONNX INT8 QDQ (`opset=13`) | **Fastest CPU** detector (`14.3 ms` p50, FP32 box-decode head) |
| [`models/plate_detector_yolo_int8_dyn.onnx`](models/plate_detector_yolo_int8_dyn.onnx) | **3.32 MiB** | ONNX INT8 Dynamic | Smallest weights (`0.859` Mean IoU, `22.1 ms` p50) |
| [`models/plate_detector_yolo.onnx`](models/plate_detector_yolo.onnx) | 12.18 MiB | ONNX FP32 (`opset=12`) | Default cross-platform detector (CoreML / CUDA / CPU) |
| [`models/plate_detector_yolo.pt`](models/plate_detector_yolo.pt) | 6.2 MB | PyTorch / Ultralytics | Source weights for fine-tuning, evaluation, or re-export |
| [`models/char_cnn.keras`](models/char_cnn.keras) | 4.9 MB | Keras 3 (legacy) | Optional synthetic-font 36-class character CNN |

### `plate_detector_yolo.onnx` Specification
- **Architecture:** YOLOv8n (`3.13M` params, `8.6 GFLOPs`, 1 class: `IndianNumberPlate`)
- **Input tensor:** `images` — `float32`, shape `[1, 3, 640, 640]` (RGB, letterboxed, normalized `[0.0, 1.0]`)
- **Output tensor:** `output0` — `float32`, shape `[1, 5, 8400]` (`cx, cy, w, h, score` per anchor; apply NMS)
- **Training setup:** `30` epochs (best at epoch `27`), `AdamW` (`lr0=0.001`, `lrf=0.01`, cosine LR), `batch=4`, `imgsz=640`, `fliplr=0.0` (source train split already contained flips), `degrees=10.0`, `perspective=0.0005`, HSV jitter, `close_mosaic=8`
- **Dataset:** Cleaned [Roboflow `indian-number-plate` v3](https://universe.roboflow.com/quobotic/indian-number-plate/dataset/3) (CC BY 4.0) — recovered **275 polygon annotations** normally skipped by YOLOv8 detect training and excluded 1 unannotated validation image (`train`: `2,069` imgs / `2,084` boxes · `val`: `335` imgs / `339` boxes · `test`: `169` imgs / `171` boxes)
- **Coverage:** White private, yellow commercial, green EV, red temp, and black rental Indian plates across cars, SUVs, bikes, scooters, autos, buses, and trucks (1-line & 2-line)

<p align="center">
  <img src="docs/assets/training_curves.svg" width="90%" alt="YOLOv8n training loss and mAP curves" />
</p>

---

## Quick Start

**Python 3.10, 3.11 or 3.12.** Python 3.13 will not work: `rapidocr-onnxruntime` declares
`Requires-Python <3.13` on every published version, so `pip install -r requirements.txt` fails
there before anything else runs. Use 3.12 if you are starting fresh.

### 1. Run the Web Console (Recommended)
```bash
git clone https://github.com/ranaabhishek0702-dotcom/LicensePlateReader-LPR-.git
cd LicensePlateReader-LPR-

python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

uvicorn app:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000**:
- **Image Inspector** — drag & drop photos, view HSRP-styled plate badges, crop thumbnails, `RAW → CORR` diffs, and split `det ms / ocr ms` latency bars.
- **Video Analyzer** — upload `.mp4`/`.mov`/`.avi` or click **Demo: Delhi Traffic Clip** to inspect the annotated video, FPS, OCR cache hit rate, and deduplicated plates table.
- **Live Webcam** — real-time browser camera streaming over WebSocket (`/api/ws/live`) with track IDs and newly spotted plate feed.
- **Benchmarks & Log** — live `/api/metrics` charts + searchable SQLite detection history with CSV export.

### 2. Run with Docker
```bash
docker compose up --build
# Open http://localhost:8000
```

### 3. CLI & Side-by-Side Demo
```bash
# Side-by-side comparison: Classical OpenCV vs YOLOv8n (ONNX) + RapidOCR
python3 demo.py --count 6 --open
python3 demo.py path/to/your_car.jpg --open

# Live webcam or video file (use --save-video for headless MP4 export)
python3 main.py 0 --require-valid-plate
python3 main.py path/to/traffic.mp4 --frame-skip 2 --save-video output/annotated.mp4

# Legacy classical-only fallback
python3 main.py path/to/traffic.mp4 --detector classical --ocr cnn
```

---

## Use the Model in Python

### Option A — Full End-to-End Pipeline (Detector + OCR + Indian Validator)
```python
import cv2
from src.pipeline import ANPRPipeline

pipe = ANPRPipeline(
    detector_path="models/plate_detector_yolo.onnx",  # auto-uses CoreML / CUDA / CPU
    ocr_backend="auto",                               # RapidOCR (1-line & 2-line)
    detector_conf=0.40,
)

frame = cv2.imread("path/to/vehicle.jpg")
annotated, detections = pipe.process_frame(frame, use_tracking=False)

for d in detections:
    print(f"{d.cleaned_text} | valid={d.is_valid_plate} | 2-line={d.is_multiline} | "
          f"ocr={d.confidence:.2f} | det={d.detector_conf:.2f}")
```

### Option B — Plate Detector Only (ONNX Runtime)
```python
import cv2
from src.yolo_plate_finder import YOLOPlateFinder

detector = YOLOPlateFinder("models/plate_detector_yolo.onnx", conf=0.40)
plates = detector.find_possible_plates(cv2.imread("path/to/vehicle.jpg"))

for p in plates:
    print(p["box"].tolist(), f"conf={p['confidence']:.2f}")
```

### Option C — Indian Plate Validator Standalone
```python
from src.indian_plate_ocr import validate_and_correct_indian_plate

print(validate_and_correct_indian_plate("INDMHD3BS7778"))  # ('MH03BS7778', True)
print(validate_and_correct_indian_plate("22BH1234AA"))     # ('22BH1234AA', True)
print(validate_and_correct_indian_plate("DL8CX4850"))      # ('DL8CX4850', True)
```

---

## Architecture

```
Input (Image / Video / Live Webcam)
  │
  ▼
[Stage 1] YOLOv8n Plate Detector (ONNX Runtime · CoreML / CUDA / CPU)
  │        (optional legacy fallback: classical Sobel-X + Otsu PlateFinder)
  ▼
[Stage 2] RapidOCR Whole-Plate Reader
  │        • Fast path: direct recOnly (~12 ms) for 1-line horizontal plates
  │        • Padded DBNet + box dedup + 2D row ordering for 2-line & tilted plates
  │        • CLAHE contrast fallback for dark / glare / low-contrast crops
  ▼
[Stage 3] Indian Plate Syntax Validator (all state/UT codes · BH-series · min-edit fixes)
  │
  ▼
[Stage 4] TemporalStabilizer (confidence-weighted voting · per-track OCR cache)
  │
  ▼
Outputs: Annotated media · HSRP Web Console · SQLite Log · CSV Export · WebSocket
```

### Key Engineering Decisions
- **22.9× faster OCR (`281.9 ms → 12.3 ms` median):** skips text detection (`use_det=False`) when a 1-line crop reads cleanly as a valid Indian plate at ≥ 0.90 confidence; falls back to padded DBNet otherwise.
- **White border padding + overlapping-box deduplication:** prevents DBNet from clipping tight plate edges or duplicating characters (e.g., `MH01DT191917 → MH01DT1917`).
- **Strict 2D row clustering (`0.45 × min_h`):** keeps stacked 2-line bike/auto/truck plates cleanly ordered top-to-bottom, left-to-right (e.g., `TN42R / 2697 → TN42R2697`).
- **Minimum-edit syntax validator:** ranks candidate layouts by character edit count so already-valid single-digit Delhi plates (`DL8CX4850`) are never corrupted into `DL80X4850`.
- **Per-track OCR caching:** reuses high-confidence valid plate reads for `reocr_interval=8` frames, boosting real-time video throughput without hurting accuracy.

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Active detector backend, ONNX execution provider, OCR engine, cache status |
| `POST` | `/api/detect/image` | Multipart image upload → annotated URL, plate crops, timing breakdown |
| `POST` | `/api/detect/sample` | Run inference on `sample_car` or a random held-out test image |
| `POST` | `/api/detect/video` | Multipart video upload → annotated MP4, FPS, cache hit rate, unique plates |
| `POST` | `/api/detect/video/sample` | Run video pipeline on the demo Delhi traffic clip |
| `WS` | `/api/ws/live` | Real-time webcam frame stream returning boxes, tracks, and telemetry |
| `GET` | `/api/metrics` | Real detection & OCR benchmark metrics + dataset sizes |
| `GET` | `/api/detections` | Searchable SQLite history (`?q=&valid_only=`) |
| `GET` | `/api/detections/export.csv` | Download logged detections as CSV |
| `DELETE` | `/api/detections` | Clear detection history |

Interactive OpenAPI docs are available automatically at **http://127.0.0.1:8000/docs**.

---

## Reproduce Training, Quantization & Tests

```bash
# 1. Run automated test suite (31 unit + pipeline + API tests)
pytest -v

# 2. Export Dynamic & Static QDQ INT8 ONNX models (< 3.5 MiB)
python3 quantize_detector.py --calib-count 200

# 3. Run strict CPU-only benchmark & failure classifier
python3 eval_harness.py --conf 0.40 --threads 4

# 4. Train YOLOv8 / YOLO11 detector (requires ultralytics & torch)
pip install ultralytics torch
python3 train_detector.py \
  --data path/to/data.yaml \
  --weights models/pretrained/yolov8n.pt \
  --epochs 30 --batch 4 --workers 0 --imgsz 640 \
  --fliplr 0.0 --degrees 10.0 --perspective 0.0005 --close-mosaic 8 \
  --copy-best-to models/plate_detector_yolo.pt

# 3. Export best.pt -> simplified ONNX
python3 -c "from ultralytics import YOLO; YOLO('models/plate_detector_yolo.pt').export(format='onnx', imgsz=640, simplify=True, opset=12)"
```

---

## Project Structure

```
.
├── app.py                         # FastAPI backend (REST + WebSocket + SQLite log)
├── web/index.html                 # PlateSight IN web dashboard (zero build step)
├── demo.py                        # Side-by-side Classical vs ONNX YOLOv8 + RapidOCR demo
├── main.py                        # CLI real-time video/webcam runner + CSV logger
├── train_detector.py              # YOLOv8 / YOLO11 detector training & evaluation script
├── Dockerfile / docker-compose.yml
├── pytest.ini
├── models/
│   ├── plate_detector_yolo.onnx   # Cross-platform YOLOv8n detector (12 MB)
│   ├── plate_detector_yolo.pt     # PyTorch source weights (6.2 MB)
│   └── char_cnn.keras             # Legacy synthetic-font character CNN
├── src/
│   ├── yolo_plate_finder.py       # Pure ONNX Runtime / PyTorch detector wrapper
│   ├── indian_plate_ocr.py        # Fast RapidOCR + 2D ordering + Indian syntax validator
│   ├── pipeline.py                # End-to-end ANPR pipeline + per-track OCR cache
│   ├── plate_finder.py            # Legacy classical OpenCV PlateFinder & char segmenter
│   └── ocr.py                     # Abstract Recognizer + legacy Keras / TFLite / Tesseract
├── tests/                         # 29 pytest unit, integration, and API contract tests
├── docs/assets/                   # Evaluation plots & side-by-side comparison images
├── DEMO_WORKFLOW.md               # Step-by-step live presenter guide
└── requirements.txt
```

---

## Known Limitations
- **Tiny / heavily blurred plates (< 20 px tall):** difficult for single-frame OCR; multi-frame super-resolution or tracking fusion would improve readability further.
- **Noisy labels in raw OCR test split:** ~5.5% of raw labels in the benchmark dataset contain minor typos (e.g., `WB02W9S3S`, `MH20TC189B`), so true real-world character accuracy is slightly higher than strict exact match.
- **Night / extreme-glare CCTV:** adding dedicated low-light and headlight-glare frames to detector training is the highest-value next step for 24/7 CCTV deployments.

---

## License & Credits

**Code: MIT. Weights: AGPL-3.0.** These are two different things in this repo and the difference matters.

- **Source code** in this repository (`src/`, `app.py`, `main.py`, training and eval scripts) is
  released under the **MIT License** — see [LICENSE](LICENSE). Use it, change it, ship it.
- **Model weights** — `models/plate_detector_yolo.onnx`, `models/plate_detector_yolo.pt` and the
  INT8 variants — are a fine-tune of **Ultralytics YOLOv8**, and Ultralytics licenses YOLOv8 and
  its derivatives under **AGPL-3.0**. The weights therefore carry AGPL-3.0, not MIT. If you run
  them as part of a network service, AGPL-3.0 asks you to offer the corresponding source, and
  redistributing them means passing those terms on. If you need them under other terms, that
  requires a commercial licence from Ultralytics or a detector retrained on a permissive
  architecture.
- **The OCR models** bundled with RapidOCR are third-party pretrained weights under their own
  terms, not trained or licensed by this project.
- Plate detection dataset: [Indian Number Plate v3](https://universe.roboflow.com/quobotic/indian-number-plate/dataset/3) (CC BY 4.0).
- OCR engine: [RapidOCR](https://github.com/RapidAI/RapidOCR) (Apache 2.0, ONNX Runtime).
- Detector architecture: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics).
- Demo traffic footage: *"Traffic in Hyderabad"*, Oleg Yunakov, Wikimedia Commons (CC BY-SA 4.0).
