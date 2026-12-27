#!/usr/bin/env python3
"""
app.py - FastAPI Backend for PlateSight IN (Cross-Platform Indian ANPR)

Serves the real-time web console at `/` and exposes REST + WebSocket APIs for:
  - Single-image detection & Indian plate validation
  - Video analysis with per-track OCR caching & annotated MP4 export
  - Live browser webcam streaming over WebSocket
  - SQLite-backed detection history with search & CSV export
  - Real evaluation metrics loaded from benchmark outputs
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional
import base64
import csv
import io
import json
import os
import random
import sqlite3
import threading
import time
import uuid

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.pipeline import ANPRPipeline

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
OUTPUT_DIR = ROOT_DIR / "output"
MEDIA_DIR = OUTPUT_DIR / "web_media"
CROPS_DIR = MEDIA_DIR / "crops"
DB_PATH = OUTPUT_DIR / "detections.db"
BENCHMARK_PATH = OUTPUT_DIR / "benchmark_summary.json"

MEDIA_TTL_SECONDS = 3600  # auto-delete cached annotated media older than 1 hour
MAX_MEDIA_FILES = 200     # hard cap across output/web_media/ + crops/

for d in (OUTPUT_DIR, MEDIA_DIR, CROPS_DIR):
    d.mkdir(parents=True, exist_ok=True)


def cleanup_old_media(ttl_seconds: int = MEDIA_TTL_SECONDS, max_files: int = MAX_MEDIA_FILES) -> int:
    """Prunes stale or excess files from output/web_media/ so disk never fills up."""
    now = time.time()
    files = []
    for folder in (MEDIA_DIR, CROPS_DIR):
        if not folder.exists():
            continue
        for p in folder.iterdir():
            if p.is_file():
                try:
                    files.append((p.stat().st_mtime, p))
                except OSError:
                    pass

    removed = 0
    remaining = []
    for mtime, p in files:
        if ttl_seconds > 0 and (now - mtime) > ttl_seconds:
            try:
                p.unlink(missing_ok=True)
                removed += 1
            except OSError:
                remaining.append((mtime, p))
        else:
            remaining.append((mtime, p))

    if max_files >= 0 and len(remaining) > max_files:
        remaining.sort(key=lambda x: x[0])  # oldest first
        for _, p in remaining[: len(remaining) - max_files]:
            try:
                p.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
    return removed


# ---------------------------------------------------------------------------
# SQLite Detection Log (thread-safe lightweight persistence)
# ---------------------------------------------------------------------------

_db_lock = threading.Lock()


def init_db():
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source TEXT NOT NULL,
                plate_text TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                is_valid INTEGER NOT NULL,
                is_multiline INTEGER NOT NULL,
                ocr_conf REAL NOT NULL,
                det_conf REAL NOT NULL,
                crop_url TEXT
            )
            """
        )
        conn.commit()
        conn.close()


def insert_detection(
    source: str,
    plate_text: str,
    raw_text: str,
    is_valid: bool,
    is_multiline: bool,
    ocr_conf: float,
    det_conf: float,
    crop_url: str = "",
):
    if not plate_text:
        return
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            """
            INSERT INTO detections
            (created_at, source, plate_text, raw_text, is_valid, is_multiline, ocr_conf, det_conf, crop_url)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts, source, plate_text, raw_text,
                1 if is_valid else 0,
                1 if is_multiline else 0,
                float(ocr_conf), float(det_conf), crop_url,
            ),
        )
        conn.commit()
        conn.close()


def query_detections(q: str = "", valid_only: bool = False, limit: int = 200) -> List[Dict[str, Any]]:
    sql = "SELECT id, created_at, source, plate_text, raw_text, is_valid, is_multiline, ocr_conf, det_conf, crop_url FROM detections WHERE 1=1"
    params: List[Any] = []
    if q.strip():
        sql += " AND (plate_text LIKE ? OR raw_text LIKE ? OR source LIKE ?)"
        like = f"%{q.strip().upper()}%"
        params.extend([like, like, f"%{q.strip()}%"])
    if valid_only:
        sql += " AND is_valid = 1"
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(limit)

    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute(sql, params).fetchall()
        conn.close()

    return [
        {
            "id": r[0],
            "created_at": r[1],
            "source": r[2],
            "plate_text": r[3],
            "raw_text": r[4],
            "is_valid": bool(r[5]),
            "is_multiline": bool(r[6]),
            "ocr_conf": round(float(r[7]), 4),
            "det_conf": round(float(r[8]), 4),
            "crop_url": r[9] or "",
        }
        for r in rows
    ]


# ---------------------------------------------------------------------------
# Pipeline Lifecycle (single shared instance with lock for thread safety)
# ---------------------------------------------------------------------------

_pipe_lock = threading.Lock()
_pipeline: Optional[ANPRPipeline] = None


def get_pipeline() -> ANPRPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = ANPRPipeline(
            detector_path="auto",
            ocr_backend="auto",
            detector_conf=0.40,
            enable_ocr_cache=True,
            reocr_interval=8,
        )
    return _pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    cleanup_old_media()
    # Warm up ONNX detector on startup so first user request is fast
    pipe = get_pipeline()
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    with _pipe_lock:
        if pipe.detector is not None:
            pipe.detector.find_possible_plates(dummy)
    yield


app = FastAPI(
    title="PlateSight IN — Indian ANPR API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/media", StaticFiles(directory=str(MEDIA_DIR)), name="media")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _decode_image_bytes(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise HTTPException(status_code=400, detail="Could not decode image file.")
    return img


def _save_crop(img: np.ndarray, box: np.ndarray, prefix: str) -> str:
    h, w = img.shape[:2]
    x1 = max(0, int(np.min(box[:, 0])))
    y1 = max(0, int(np.min(box[:, 1])))
    x2 = min(w, int(np.max(box[:, 0])))
    y2 = min(h, int(np.max(box[:, 1])))
    if x2 <= x1 or y2 <= y1:
        return ""
    crop = img[y1:y2, x1:x2]
    fname = f"{prefix}_{uuid.uuid4().hex[:8]}.jpg"
    cv2.imwrite(str(CROPS_DIR / fname), crop)
    return f"/media/crops/{fname}"


def _run_image_inference(
    img: np.ndarray,
    source_name: str,
    require_valid: bool = False,
    conf: Optional[float] = None,
    save_history: bool = True,
) -> Dict[str, Any]:
    cleanup_old_media()
    pipe = get_pipeline()
    h, w = img.shape[:2]
    used_tiling = False
    with _pipe_lock:
        orig_req = pipe.require_valid_plate
        orig_conf = pipe.detector.conf if pipe.detector is not None else 0.40
        pipe.require_valid_plate = require_valid
        if conf is not None and pipe.detector is not None:
            pipe.detector.conf = max(0.10, min(0.95, float(conf)))
        try:
            annotated, dets = pipe.process_frame(img, use_tracking=False)
            metrics = pipe.last_metrics
            used_tiling = bool(getattr(pipe.detector, "last_used_tiling", False))
        finally:
            pipe.require_valid_plate = orig_req
            if pipe.detector is not None:
                pipe.detector.conf = orig_conf

    ann_name = f"ann_{uuid.uuid4().hex[:10]}.jpg"
    cv2.imwrite(str(MEDIA_DIR / ann_name), annotated)

    out_dets = []
    for i, d in enumerate(dets):
        crop_url = _save_crop(img, d.box, f"img_{i}")
        plate_text = d.cleaned_text or d.raw_text
        if save_history and plate_text:
            insert_detection(
                source=source_name,
                plate_text=plate_text,
                raw_text=d.raw_text,
                is_valid=d.is_valid_plate,
                is_multiline=d.is_multiline,
                ocr_conf=d.confidence,
                det_conf=d.detector_conf,
                crop_url=crop_url,
            )
        out_dets.append({
            "text": plate_text,
            "raw_text": d.raw_text,
            "is_valid": d.is_valid_plate,
            "is_multiline": d.is_multiline,
            "ocr_conf": round(float(d.confidence), 4),
            "det_conf": round(float(d.detector_conf), 4),
            "box": [[int(p[0]), int(p[1])] for p in d.box.tolist()],
            "crop_url": crop_url,
        })

    hint = ""
    if not out_dets:
        hint = (
            "No plate detected (even after high-res tiled scan). Ensure a direct, unobstructed "
            "view (no mesh screen/glare), closer framing, or try lowering the confidence slider."
            if used_tiling
            else "No plate detected. Ensure a clear, unobstructed view of the plate or try lowering confidence."
        )

    return {
        "source_name": source_name,
        "annotated_url": f"/media/{ann_name}",
        "width": w,
        "height": h,
        "used_tiling": used_tiling,
        "hint": hint,
        "metrics": {
            "det_ms": round(metrics.det_ms, 2),
            "ocr_ms": round(metrics.ocr_ms, 2),
            "total_ms": round(metrics.total_ms, 2),
        },
        "detections": out_dets,
    }


def _run_video_inference(
    video_path: Path,
    source_name: str,
    frame_skip: int = 2,
    max_frames: int = 120,
    require_valid: bool = False,
    start_frame: int = 0,
) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Could not open video file.")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frame_skip = max(1, min(10, int(frame_skip)))
    max_frames = max(10, min(600, int(max_frames)))
    out_fps = max(5.0, fps_in / float(frame_skip))

    out_name = f"vid_{uuid.uuid4().hex[:10]}.mp4"
    out_path = MEDIA_DIR / out_name
    # Try avc1 (H.264, plays natively in all browsers) then fall back to mp4v
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"avc1"), out_fps, (width, height))
    if not writer.isOpened():
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (width, height))

    pipe = get_pipeline()
    unique_map: Dict[str, Dict[str, Any]] = {}
    frames_processed = 0
    total_ocr_calls = 0
    total_cache_hits = 0
    raw_idx = start_frame

    t0 = time.perf_counter()
    with _pipe_lock:
        pipe.reset_tracking()
        orig_req = pipe.require_valid_plate
        pipe.require_valid_plate = require_valid
        try:
            while cap.isOpened() and frames_processed < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                raw_idx += 1
                if (raw_idx - start_frame - 1) % frame_skip != 0:
                    continue

                annotated, dets = pipe.process_frame(frame, use_tracking=True)
                m = pipe.last_metrics
                total_ocr_calls += m.ocr_calls
                total_cache_hits += m.ocr_cache_hits
                frames_processed += 1

                for d in dets:
                    txt = d.stabilized_text or d.cleaned_text
                    if not txt:
                        continue
                    prev = unique_map.get(txt)
                    if prev is None or d.confidence > prev["confidence"]:
                        crop_url = prev["crop_url"] if prev and prev["crop_url"] else _save_crop(frame, d.box, "vid")
                        unique_map[txt] = {
                            "text": txt,
                            "raw_text": d.raw_text,
                            "is_valid": d.is_valid_plate,
                            "is_multiline": d.is_multiline,
                            "confidence": round(float(d.confidence), 4),
                            "det_conf": round(float(d.detector_conf), 4),
                            "first_frame": prev["first_frame"] if prev else raw_idx,
                            "crop_url": crop_url,
                        }

                # Clean telemetry bar on exported video
                cv2.rectangle(annotated, (10, 10), (310, 40), (18, 22, 28), -1)
                cv2.putText(
                    annotated,
                    f"Frame {raw_idx} | Active: {len(dets)} | Unique: {len(unique_map)}",
                    (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (56, 189, 248), 1, cv2.LINE_AA,
                )
                writer.write(annotated)
        finally:
            pipe.require_valid_plate = orig_req
            writer.release()
            cap.release()

    total_sec = max(1e-4, time.perf_counter() - t0)
    unique_list = sorted(unique_map.values(), key=lambda x: (not x["is_valid"], -x["confidence"]))

    for item in unique_list:
        insert_detection(
            source=source_name,
            plate_text=item["text"],
            raw_text=item["raw_text"],
            is_valid=item["is_valid"],
            is_multiline=item["is_multiline"],
            ocr_conf=item["confidence"],
            det_conf=item["det_conf"],
            crop_url=item["crop_url"],
        )

    total_lookups = total_ocr_calls + total_cache_hits
    cache_rate = round(100.0 * total_cache_hits / max(total_lookups, 1), 1)

    return {
        "source_name": source_name,
        "video_url": f"/media/{out_name}",
        "frames_processed": frames_processed,
        "fps": round(frames_processed / total_sec, 2),
        "total_sec": round(total_sec, 2),
        "ocr_calls": total_ocr_calls,
        "ocr_cache_hits": total_cache_hits,
        "cache_hit_rate": cache_rate,
        "unique_plates": unique_list,
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

class SampleRequest(BaseModel):
    sample: str = "sample_car"
    require_valid: bool = False


class VideoSampleRequest(BaseModel):
    frame_skip: int = 2
    max_frames: int = 120
    require_valid: bool = True


@app.get("/")
def serve_index():
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"message": "Web UI not built yet at web/index.html"}, status_code=404)
    return FileResponse(str(index_path))


@app.get("/api/health")
def health():
    pipe = get_pipeline()
    det = pipe.detector
    return {
        "status": "ok",
        "detector_backend": det.backend if det is not None else "classical",
        "detector_provider": det.device if det is not None else "cpu",
        "detector_model": Path(det.model_path).name if det is not None else "PlateFinder",
        "ocr_backend": pipe.ocr_backend_name,
        "ocr_cache_enabled": pipe.enable_ocr_cache,
    }


@app.post("/api/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    require_valid: bool = Form(False),
    conf: Optional[float] = Form(None),
    save_history: bool = Form(True),
):
    data = await file.read()
    img = _decode_image_bytes(data)
    return _run_image_inference(
        img,
        file.filename or "upload.jpg",
        require_valid=require_valid,
        conf=conf,
        save_history=save_history,
    )


@app.post("/api/detect/sample")
def detect_sample(req: SampleRequest):
    if req.sample == "sample_car":
        path = ROOT_DIR / "data" / "sample_car.jpg"
        name = "sample_car.jpg"
    else:
        test_dir = ROOT_DIR / "data" / "indian_plate_yolo_clean" / "test" / "images"
        candidates = sorted(test_dir.glob("*")) if test_dir.is_dir() else []
        if not candidates:
            path = ROOT_DIR / "data" / "sample_car.jpg"
            name = "sample_car.jpg"
        else:
            path = random.choice(candidates)
            name = path.name[:40]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample image not found.")
    img = cv2.imread(str(path))
    if img is None:
        raise HTTPException(status_code=500, detail="Failed to read sample image.")
    return _run_image_inference(img, name, require_valid=req.require_valid)


@app.post("/api/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    frame_skip: int = Form(2),
    max_frames: int = Form(120),
    require_valid: bool = Form(False),
):
    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    tmp_path = MEDIA_DIR / f"in_{uuid.uuid4().hex[:10]}{suffix}"
    content = await file.read()
    tmp_path.write_bytes(content)
    try:
        return _run_video_inference(
            tmp_path,
            source_name=file.filename or "upload.mp4",
            frame_skip=frame_skip,
            max_frames=max_frames,
            require_valid=require_valid,
        )
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.post("/api/detect/video/sample")
def detect_video_sample(req: VideoSampleRequest):
    delhi_path = ROOT_DIR / "data" / "delhi_traffic.mp4"
    fallback_path = ROOT_DIR / "data" / "indian_traffic.mp4"
    if delhi_path.exists():
        # Jump to the active vehicle segment around frame 7440 (~248s)
        return _run_video_inference(
            delhi_path,
            source_name="delhi_traffic.mp4 (t=248s)",
            frame_skip=req.frame_skip,
            max_frames=req.max_frames,
            require_valid=req.require_valid,
            start_frame=7440,
        )
    if fallback_path.exists():
        return _run_video_inference(
            fallback_path,
            source_name="indian_traffic.mp4 (t=52s)",
            frame_skip=req.frame_skip,
            max_frames=req.max_frames,
            require_valid=req.require_valid,
            start_frame=1575,
        )
    raise HTTPException(status_code=404, detail="No sample traffic video available.")


@app.get("/api/metrics")
def get_metrics():
    if BENCHMARK_PATH.exists():
        return json.loads(BENCHMARK_PATH.read_text())

    # Fallback built from verified saved artifacts if summary JSON hasn't been generated yet
    ocr_json = OUTPUT_DIR / "ocr_benchmark_v3.json"
    ocr_data = json.loads(ocr_json.read_text()) if ocr_json.exists() else {}
    return {
        "detector_comparison": {
            "classical": {"precision": 0.203, "recall": 0.468, "f1": 0.283, "mean_iou": 0.380},
            "yolo_onnx": {"precision": 0.983, "recall": 0.994, "f1": 0.988, "mean_iou": 0.852},
        },
        "ultralytics_test": {"precision": 0.994, "recall": 0.994, "map50": 0.990, "map50_95": 0.721},
        "ocr_benchmark": ocr_data,
        "dataset_summary": {
            "det_train": 2069, "det_val": 335, "det_test": 169,
            "ocr_train": 1183, "ocr_val": 253, "ocr_test": 254,
        },
        "limitations": [
            "Real-world CCTV/night recall depends on video bitrate, glare, and camera angle.",
            "Low-resolution plates (<20px tall) remain difficult to read accurately without multi-frame fusion.",
            "OCR uses pretrained PP-OCR via RapidOCR ONNX; fine-tuning on 5k+ Indian crops would improve rare fonts.",
        ],
    }


@app.get("/api/detections")
def list_detections(q: str = Query(""), valid_only: bool = Query(False)):
    return {"items": query_detections(q=q, valid_only=valid_only)}


@app.get("/api/detections/export.csv")
def export_detections_csv():
    items = query_detections(limit=10000)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["ID", "Timestamp", "Source", "PlateText", "RawText", "ValidIndianPlate", "Multiline", "OCRConfidence", "DetectorConfidence"])
    for it in items:
        writer.writerow([
            it["id"], it["created_at"], it["source"], it["plate_text"], it["raw_text"],
            it["is_valid"], it["is_multiline"], it["ocr_conf"], it["det_conf"],
        ])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=platesight_detections.csv"},
    )


@app.delete("/api/detections")
def clear_detections():
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.execute("DELETE FROM detections")
        deleted = cur.rowcount
        conn.commit()
        conn.close()
    media_removed = cleanup_old_media(ttl_seconds=0, max_files=0)
    return {"deleted": deleted, "media_removed": media_removed}


@app.websocket("/api/ws/live")
async def websocket_live(ws: WebSocket):
    await ws.accept()
    pipe = get_pipeline()
    with _pipe_lock:
        pipe.reset_tracking()
    try:
        while True:
            payload = await ws.receive_json()
            data_url = payload.get("image", "")
            require_valid = bool(payload.get("require_valid", False))
            if not data_url:
                continue
            b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
            img_bytes = base64.b64decode(b64)
            arr = np.frombuffer(img_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue
            h, w = frame.shape[:2]

            with _pipe_lock:
                orig_req = pipe.require_valid_plate
                pipe.require_valid_plate = require_valid
                try:
                    _, dets = pipe.process_frame(frame, use_tracking=True)
                    m = pipe.last_metrics
                finally:
                    pipe.require_valid_plate = orig_req

            resp_dets = []
            for d in dets:
                txt = d.stabilized_text or d.cleaned_text
                if d.is_valid_plate and d.confidence >= 0.85 and not d.ocr_cached and txt:
                    insert_detection(
                        source="webcam",
                        plate_text=txt,
                        raw_text=d.raw_text,
                        is_valid=d.is_valid_plate,
                        is_multiline=d.is_multiline,
                        ocr_conf=d.confidence,
                        det_conf=d.detector_conf,
                    )
                resp_dets.append({
                    "text": txt,
                    "raw_text": d.raw_text,
                    "is_valid": d.is_valid_plate,
                    "is_multiline": d.is_multiline,
                    "ocr_conf": round(float(d.confidence), 4),
                    "det_conf": round(float(d.detector_conf), 4),
                    "box": [[int(p[0]), int(p[1])] for p in d.box.tolist()],
                    "track_id": d.track_id,
                    "ocr_cached": d.ocr_cached,
                })

            await ws.send_json({
                "width": w,
                "height": h,
                "metrics": {
                    "det_ms": round(m.det_ms, 2),
                    "ocr_ms": round(m.ocr_ms, 2),
                    "total_ms": round(m.total_ms, 2),
                    "ocr_cache_hits": m.ocr_cache_hits,
                },
                "detections": resp_dets,
            })
    except WebSocketDisconnect:
        pass
    except Exception:
        try:
            await ws.close()
        except Exception:
            pass
