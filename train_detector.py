#!/usr/bin/env python3
"""
train_detector.py - YOLOv8 Indian Number Plate Detector Training

Trains a single-class Ultralytics YOLO detector on a cleaned YOLOv8 dataset
(with polygon annotations converted to axis-aligned bounding boxes).
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

from ultralytics import YOLO


def select_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 Indian number plate detector.")
    parser.add_argument("--data", default="data/indian_plate_yolo_clean/data.yaml", help="Path to data.yaml.")
    parser.add_argument("--weights", default="yolov8s.pt", help="Pretrained base weights (e.g. yolov8n.pt, yolov8s.pt, yolov8m.pt, yolo11s.pt).")
    parser.add_argument("--epochs", type=int, default=60, help="Number of training epochs.")
    parser.add_argument("--patience", type=int, default=18, help="Early stopping patience.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers.")
    parser.add_argument("--device", default="auto", help="Training device ('auto', 'mps', '0', 'cpu').")
    parser.add_argument("--optimizer", default="AdamW", help="Optimizer (AdamW, SGD, auto).")
    parser.add_argument("--lr0", type=float, default=0.001, help="Initial learning rate.")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final learning rate factor.")
    parser.add_argument("--weight-decay", type=float, default=0.0005, help="Weight decay.")
    parser.add_argument("--close-mosaic", type=int, default=10, help="Disable mosaic for last N epochs.")
    parser.add_argument("--fliplr", type=float, default=0.0, help="Horizontal flip probability (0.0 when train already has flips).")
    parser.add_argument("--degrees", type=float, default=10.0, help="Max rotation augmentation in degrees.")
    parser.add_argument("--perspective", type=float, default=0.0005, help="Perspective augmentation factor.")
    parser.add_argument("--project", default="output/yolo_runs", help="Output runs directory.")
    parser.add_argument("--name", default="yolov8s_plate", help="Run name.")
    parser.add_argument("--copy-best-to", default="", help="Optional path to copy best.pt after training.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--amp", action="store_true", help="Enable AMP (off by default for MPS stability).")
    args = parser.parse_args()

    device = select_device(args.device)
    print(f"=== YOLOv8 Plate Detector Training ===")
    print(f"Weights: {args.weights} | Data: {args.data} | Device: {device}")
    print(f"Epochs: {args.epochs} (patience {args.patience}) | imgsz: {args.imgsz} | batch: {args.batch}")
    print(f"Optimizer: {args.optimizer} lr0={args.lr0} lrf={args.lrf} cos_lr=True amp={args.amp}")
    print(f"Augment: fliplr={args.fliplr} degrees={args.degrees} perspective={args.perspective} close_mosaic={args.close_mosaic}")

    model = YOLO(args.weights)

    t0 = time.time()
    train_results = model.train(
        data=args.data,
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        weight_decay=args.weight_decay,
        cos_lr=True,
        warmup_epochs=3.0,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        degrees=args.degrees,
        translate=0.1,
        scale=0.5,
        shear=2.0,
        perspective=args.perspective,
        fliplr=args.fliplr,
        flipud=0.0,
        mosaic=1.0,
        mixup=0.0,
        close_mosaic=args.close_mosaic,
        amp=args.amp,
        cache=False,
        deterministic=False,
        seed=args.seed,
        project=str(Path(args.project).resolve()),
        name=args.name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )
    elapsed = time.time() - t0

    run_dir = Path(train_results.save_dir)
    best_pt = run_dir / "weights" / "best.pt"
    print(f"\nTraining finished in {elapsed/60:.1f} min. Best weights: {best_pt}")

    best_model = YOLO(str(best_pt))

    summary = {
        "weights": args.weights,
        "run_dir": str(run_dir),
        "best_pt": str(best_pt),
        "device": device,
        "elapsed_sec": round(elapsed, 2),
        "args": vars(args),
        "metrics": {},
    }

    for split in ("val", "test"):
        metrics = best_model.val(
            data=args.data,
            split=split,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            plots=True,
            project=str(run_dir),
            name=f"eval_{split}",
            exist_ok=True,
        )
        summary["metrics"][split] = {
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
            "fitness": float(metrics.fitness),
        }
        m = summary["metrics"][split]
        print(
            f"[{split.upper()}] P={m['precision']:.4f} R={m['recall']:.4f} "
            f"mAP50={m['map50']:.4f} mAP50-95={m['map50_95']:.4f}"
        )

    summary_path = run_dir / "results_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved summary to: {summary_path}")

    if args.copy_best_to:
        dst = Path(args.copy_best_to)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, dst)
        print(f"Copied best weights to: {dst}")


if __name__ == "__main__":
    main()
