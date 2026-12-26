# Real-Time Automatic Number Plate Recognition (ANPR)

A modular, real-time Computer Vision system for vehicle license plate detection and character recognition built with Python and OpenCV.

---

## Overview

This repository provides an end-to-end Automatic Number Plate Recognition (ANPR / ALPR) pipeline. It combines classical image processing (spatial gradient analysis, dynamic thresholding, and morphological operations) with geometric contour validation to isolate vehicle license plates from real-time video streams and still images.

---

## System Architecture

The pipeline processes input frames through sequential image processing stages:

```
[ Input Frame (BGR) ]
          │
          ▼
[ 1. Grayscale & Noise Reduction ]  --> cv2.cvtColor, cv2.GaussianBlur (7x7)
          │
          ▼
[ 2. Vertical Edge Extraction ]    --> Sobel-X operator (dx=1, dy=0)
          │
          ▼
[ 3. Dynamic Binarization ]        --> Otsu's Thresholding
          │
          ▼
[ 4. Morphological Consolidation ] --> Morphological Closing (22x3 rectangular kernel)
          │
          ▼
[ 5. Contour Extraction ]          --> cv2.findContours (RETR_EXTERNAL)
          │
          ▼
[ 6. Geometric Validation ]        --> cv2.minAreaRect (Area, Aspect Ratio, Tilt Filter)
          │
          ▼
[ 7. Candidate Plate Extraction ]  --> Normalized Plate ROI for Character Segmentation
```

### Key Technical Decisions
- **Vertical Edge Isolation (Sobel-X):** Exploits the dense vertical character strokes on vehicle plates while suppressing horizontal vehicle lines (bumpers, grilles, hood lines).
- **Signed 16-Bit Derivative Space (`CV_16S`):** Preserves negative spatial gradients (dark-to-bright and bright-to-dark transitions) prior to absolute scaling.
- **Otsu's Thresholding:** Dynamically computes optimal binarization thresholds based on the image histogram to handle changing lighting and shadow conditions.
- **Asymmetric Morphological Closing ($22 \times 3$):** Fuses adjacent character strokes horizontally into a single cohesive rectangular bounding contour without bleeding into adjacent bumper structures.
- **Rotated Minimum Area Bounding (`minAreaRect`):** Computes accurate dimensions and orientation angles, rejecting false positives based on aspect ratio, surface area, and tilt limits.

---

## Project Structure

```
.
├── main.py                     # Real-time video stream runner & multi-view visualizer
├── debug_plate_finder.py       # Diagnostics tool exporting intermediate plate localization stages
├── debug_char_segmentation.py  # Character segmentation tool exporting individual letter patches
├── train.py                    # Training pipeline for custom Keras character classifier CNN
├── compare_ocr.py              # Side-by-side comparison between Tesseract and Keras CNN backends
├── export_tflite.py            # Export Keras CNN to TFLite (FP32, FP16, dynamic-range INT8)
├── benchmark.py                # Stage-by-stage latency profiler & OCR dispatch benchmark
├── requirements.txt            # Package dependencies
├── src/                        # Core library
│   ├── __init__.py
│   ├── ocr.py                  # Abstract Recognizer & Tesseract / Keras / TFLite backends
│   ├── pipeline.py             # End-to-end ANPR pipeline with temporal tracking & majority voting
│   ├── plate_finder.py         # Plate localization, cleaning, and character segmentation
│   └── preprocessor.py         # Grayscale, Gaussian smoothing, and gradient operations
└── data/                       # Input media (videos, sample frames)
```

---

## Getting Started

### Prerequisites
- Python 3.9 or higher

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/ranaabhishek0702-dotcom/LicensePlateReader-LPR-.git
cd LicensePlateReader-LPR-

# 2. Set up a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

# 3. Install required packages
pip install -r requirements.txt
```

---

## Usage

### 1. Real-Time Video Processing & Recognition
Run the live video pipeline on any recorded video file or stream:

```bash
python3 main.py path/to/video.mp4

# Custom options: specify CNN model and log unique detected plates to CSV
python3 main.py path/to/video.mp4 --model models/char_cnn.keras --csv output/detections.csv
```

#### Interactive Keyboard Controls:
| Key | Action |
| :---: | :--- |
| `d` | Detected plates view with bounding boxes, text badges, and live FPS |
| `g` | 2x2 multi-stage grid view (Original, Gray, Blur, Vertical Edges) |
| `1` | Original BGR stream |
| `2` | Grayscale stream |
| `3` | Gaussian blurred stream |
| `4` | Vertical edges (Sobel-X) stream |
| `s` | Save current frame snapshot to `output/snapshot_frame_<N>.jpg` |
| `SPACE` | Pause / resume playback |
| `q` | Exit application |

### 2. Single-Image Diagnostics & Stage Visualization
To analyze a single image and inspect every intermediate image processing step:

```bash
python3 debug_plate_finder.py path/to/car.jpg --output output/
```

This exports 7 sequential diagnostic artifacts to the output directory:
1. `01_blur.jpg`: Gaussian smoothed frame ($7 \times 7$)
2. `02_gray.jpg`: Grayscale luminance channel
3. `03_sobel.jpg`: Vertical edge gradient magnitude (Sobel-X)
4. `04_threshold.jpg`: Otsu threshold binary mask
5. `05_closed.jpg`: Morphological closing ($22 \times 3$ kernel)
6. `06_all_contours.jpg`: All extracted external contours
7. `07_validated_contours.jpg`: Validated plate candidates annotated with geometry metrics

### 3. Character Segmentation & Patch Extraction
To segment and isolate individual alphanumeric character images from a license plate:

```bash
python3 debug_char_segmentation.py path/to/car.jpg --output output/segmentation/
```

This pipeline generates:
- `01_cropped_plate.jpg`: Isolated license plate crop
- `02_clean_plate.jpg`: Refined plate ROI from adaptive contour detection
- `03_v_channel.jpg`: Extracted HSV Value channel
- `04_adaptive_thresh.jpg`: Inverted adaptive threshold binary mask
- `05_char_candidates_mask.jpg`: Convex hull candidate mask
- `06_annotated_plate.jpg`: Plate image with numbered character bounding boxes
- `chars/char_XX.jpg`: Isolated character patches sorted horizontally left-to-right

### 4. Character Recognition & Backend Comparison
Train the custom Keras CNN character classifier:

```bash
# Trains lightweight CNN on synthetic augmented plate glyphs (zero external download)
python3 train.py --epochs 12
```

Run side-by-side recognition across Tesseract and the trained Keras CNN:

```bash
python3 compare_ocr.py path/to/car.jpg
```

### 5. Edge Model Export & Latency Benchmarking
Export the trained Keras classifier to TensorFlow Lite (FP32, FP16, and dynamic-range INT8):

```bash
python3 export_tflite.py --model models/char_cnn.keras --output-dir output/models
```

Profile stage-by-stage latency across preprocessing, localization, segmentation, OCR inference, and temporal tracking:

```bash
# Profile default Keras CNN (batched forward pass) + compare all OCR modes
python3 benchmark.py data/sample_car.jpg --iterations 30 --output-json output/benchmark.json

# Profile an exported TFLite model end-to-end
python3 benchmark.py data/sample_car.jpg --tflite output/models/char_cnn_fp16.tflite
```

Measured reference snapshot on `data/sample_car.jpg` (800x500, 10 segmented characters, ground truth `DL01AB1234`, CPU, 30 timed iterations after 5 warmup):

| OCR Variant | Artifact Size | Match vs Keras | OCR Latency (10 chars) | End-to-End Throughput |
| :--- | :---: | :---: | :---: | :---: |
| Keras `model.predict` (sequential) | 5,046.1 KB | baseline | 186.10 ms | — |
| Keras `__call__` (batched) | 5,046.1 KB | 100.0% | 4.91 ms | 107.4 FPS (9.31 ms/frame) |
| TFLite FP32 (per-char) | 1,666.7 KB | 100.0% | 1.47 ms | — |
| TFLite FP16 (per-char) | 838.2 KB | 100.0% | 1.43 ms | 230.2 FPS (4.34 ms/frame) |
| TFLite INT8 dynamic range (per-char) | 426.0 KB | 100.0% | 0.70 ms | 284.0 FPS (3.52 ms/frame) |

> **Note:** Dynamic-range INT8 achieved 11.8x compression and 100.0% agreement (`max diff = 1.06e-03`) on the test image after fixing training/inference preprocessing alignment; always validate quantized models on a labeled held-out dataset before deploying.

---

## Configuration & Tuning Parameters

Plate detection thresholds can be configured when initializing `PlateFinder`:

| Parameter | Default | Description |
| :--- | :---: | :--- |
| `min_area` | `800` | Minimum bounding box pixel area |
| `max_area` | `50000` | Maximum bounding box pixel area |
| `min_ratio` | `2.0` | Minimum aspect ratio (width / height) |
| `max_ratio` | `6.0` | Maximum aspect ratio (width / height) |
| `max_tilt` | `15.0` | Maximum allowed angle deviation (degrees) from horizontal |

---

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for more information.
