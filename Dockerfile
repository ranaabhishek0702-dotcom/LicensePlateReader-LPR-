FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Minimal runtime system libs for OpenCV / ONNX Runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Lightweight cross-platform dependencies (no PyTorch or TensorFlow!)
RUN pip install --no-cache-dir \
    opencv-python-headless>=4.8.0 \
    numpy>=1.24.0 \
    onnxruntime>=1.16.0 \
    rapidocr-onnxruntime>=1.3.0 \
    scikit-image>=0.20.0 \
    imutils>=0.5.4 \
    fastapi>=0.115.0 \
    "uvicorn[standard]>=0.30.0" \
    python-multipart>=0.0.12

COPY src/ ./src/
COPY web/ ./web/
COPY app.py main.py demo.py ./
COPY models/plate_detector_yolo.onnx ./models/plate_detector_yolo.onnx
COPY data/sample_car.jpg ./data/sample_car.jpg

RUN mkdir -p /app/output/web_media/crops

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
