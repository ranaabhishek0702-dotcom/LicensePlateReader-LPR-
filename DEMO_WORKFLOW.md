# Live Demo Workflow — PlateSight IN (Web Console & CLI)

Use this step-by-step guide whenever someone asks you to show how the project works. All commands run from the project root:

```bash
cd /Users/abhishekrana/NumberPlateDetector
```

---

## Step 1 — Launch the Web Dashboard (Recommended, 10 seconds)

```bash
venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser. No build step, no PyTorch, no TensorFlow required at runtime — runs via ONNX Runtime (**CoreML** on Apple Silicon, **CUDA** on NVIDIA GPUs, **CPU** everywhere else).

Walk through the 4 tabs:
1. **Image Inspector** — Click **`Sample Car (DL01AB1234)`** or **`Random Test Plate`**, or drag & drop any car/bike/auto/bus/truck photo. Point out the HSRP-styled plate badge (blue `IND` stripe = verified Indian plate syntax), `RAW → CORR` correction badge, `1-LINE / 2-LINE` tag, crop preview, and stacked `det ms` vs `ocr ms` latency bar.
2. **Video Analyzer** — Click **`Demo: Delhi Traffic Clip`** (or upload any `.mp4`). Watch the annotated output video, `End-to-End FPS`, `OCR Cache Hit %`, and deduplicated plates table.
3. **Live Webcam** — Click **`Start Camera`** to stream live webcam frames over WebSocket (`/api/ws/live`) with real-time bounding boxes, track IDs, and newly spotted plates feed.
4. **Benchmarks & Log** — Show the live `/api/metrics` comparison (**Classical OpenCV vs. YOLOv8n ONNX**, **V1 vs. V4 OCR**), dataset sizes, honest limitations, and the searchable SQLite detection log with **Export CSV**.

---

## Step 2 — Run with Docker (Optional Deployment Demo)

```bash
docker compose up --build
# Open http://localhost:8000
```

---

## Step 3 — CLI Side-by-Side Comparison & Proof (Optional)

```bash
# Visual comparison: Classical OpenCV vs YOLOv8n (ONNX) + RapidOCR
venv/bin/python demo.py --count 6 --open

# Live webcam or video CLI (headless export via --save-video)
venv/bin/python main.py 0 --require-valid-plate
venv/bin/python main.py data/delhi_traffic.mp4 --frame-skip 2 --save-video output/demo/delhi_demo.mp4

# Run automated test suite (29 unit + API + integration tests)
venv/bin/pytest -v

# Open held-out YOLOv8 evaluation plots
open output/yolo_runs/yolov8n_plate_v1/eval_test/val_batch0_pred.jpg
open output/yolo_runs/yolov8n_plate_v1/results.svg
open output/yolo_runs/yolov8n_plate_v1/eval_test/BoxPR_curve.svg
```

---

## Verified Metrics Cheat Sheet

| Stage | Metric | Before | After |
| :--- | :--- | :---: | :---: |
| **Plate Detection** *(169 unseen test imgs)* | Precision / Recall / F1 (IoU ≥ 0.5) | 0.203 / 0.468 / 0.283 | **0.983 / 0.994 / 0.988** |
| **Plate Detection** *(Ultralytics)* | mAP@0.50 / mAP@0.50:0.95 | — | **0.990 / 0.721** |
| **Indian Plate OCR** *(254 real labeled plates)* | Exact Match (+validator) | 52.4% (133/254) | **71.7% (182/254)** |
| **Indian Plate OCR** | Char Error Rate (CER) | 12.76% | **6.79% (93.2% char acc)** |
| **Indian Plate OCR** | Valid Indian Syntax | 78.7% | **83.1%** |
| **Indian Plate OCR** | Median Latency (CPU) | 281.9 ms | **12.3 ms (22.9× faster)** |
| **Video Pipeline** *(720p Delhi traffic)* | End-to-End Throughput | — | **7.2–8.2 FPS** *(w/ OCR cache)* |

---

## 30-Second Verbal Pitch

> "PlateSight IN is a cross-platform Indian Automatic Number Plate Recognition product supporting all vehicle types — 1-line car/bus plates and 2-line bike/auto/truck plates. Stage 1 is a custom-trained YOLOv8n detector exported to ONNX (99.0% mAP@50, 99.4% recall). Stage 2 combines a fast-path RapidOCR reader with white-border padding, overlapping-box deduplication, and a minimum-edit Indian plate syntax validator — lifting exact match from 52.4% to 71.7% while cutting median OCR latency 22.9× from 282 ms to 12.3 ms. Everything runs in a live FastAPI + WebSocket web console with SQLite logging, CSV export, Docker support, and 29 automated tests."
