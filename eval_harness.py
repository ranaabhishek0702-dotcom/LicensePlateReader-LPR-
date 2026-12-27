#!/usr/bin/env python3
"""
eval_harness.py - Reproducible CPU Eval Harness & Failure Classifier

Benchmarks:
  1. Stage 1 Detector variants strictly on CPUExecutionProvider:
       - FP32 ONNX baseline
       - INT8 Dynamic ONNX (if present)
       - INT8 Static QDQ ONNX (if present)
     Reports: file size (MiB), TP/FP/FN, P/R/F1 (@conf, IoU>=0.5), proper
     single-class AP@0.50 (sweep across conf>=0.05), MeanBestIoU, recall by
     plate pixel height (<25px, 25-50px, >50px), failure buckets (det_miss vs
     det_loose vs det_good), and CPU p50 / p95 / mean latency (ms).
  2. ORT intra_op_num_threads sweep (1, 2, 4, 8) on CPU.
  3. Stage 2 OCR failure breakdown on the 254 real labeled crops
     (height buckets, 1-line vs 2-line, validator fixes & regressions, CER, p50/p95 ms).

Outputs:
  - output/eval_report.json
  - output/eval_report.md
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from src.yolo_plate_finder import _letterbox
from src.indian_plate_ocr import RapidOCRRecognizer, normalize_plate_text


def iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def compute_ap50(all_preds: List[Tuple[int, float, Tuple[float, float, float, float]]], gt_by_img: Dict[int, List[Tuple[float, float, float, float]]]) -> float:
    """Computes single-class VOC/all-point AP@0.50 across all detections."""
    total_gt = sum(len(v) for v in gt_by_img.values())
    if total_gt == 0 or not all_preds:
        return 0.0

    sorted_preds = sorted(all_preds, key=lambda x: x[1], reverse=True)
    matched = {img_id: [False] * len(boxes) for img_id, boxes in gt_by_img.items()}
    tp = np.zeros(len(sorted_preds), dtype=np.float64)
    fp = np.zeros(len(sorted_preds), dtype=np.float64)

    for i, (img_id, _, pbox) in enumerate(sorted_preds):
        gts = gt_by_img.get(img_id, [])
        best_iou, best_j = 0.0, -1
        for j, gbox in enumerate(gts):
            if matched[img_id][j]:
                continue
            ov = iou_xyxy(pbox, gbox)
            if ov > best_iou:
                best_iou, best_j = ov, j
        if best_iou >= 0.50 and best_j >= 0:
            tp[i] = 1.0
            matched[img_id][best_j] = True
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    rec = cum_tp / float(total_gt)
    prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)

    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def make_cpu_session(model_path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


def run_onnx_detect(
    session: ort.InferenceSession,
    input_name: str,
    img: np.ndarray,
    imgsz: int = 640,
    conf_thresh: float = 0.05,
    nms_iou: float = 0.45,
) -> List[Tuple[float, float, float, float, float]]:
    orig_h, orig_w = img.shape[:2]
    padded, ratio, (dw, dh) = _letterbox(img, (imgsz, imgsz))
    blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = np.ascontiguousarray(np.transpose(blob, (2, 0, 1))[None, ...])

    outputs = session.run(None, {input_name: blob})[0]
    preds = np.squeeze(outputs, axis=0)
    if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
        preds = preds.T

    boxes_xywh = preds[:, :4]
    scores = preds[:, 4:].max(axis=1)
    keep = scores >= conf_thresh
    if not np.any(keep):
        return []

    boxes_xywh = boxes_xywh[keep]
    scores = scores[keep]
    cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    nms_boxes = np.stack([cx - bw / 2.0, cy - bh / 2.0, bw, bh], axis=1).tolist()

    indices = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), score_threshold=conf_thresh, nms_threshold=nms_iou)
    if len(indices) == 0:
        return []

    results = []
    for idx in np.array(indices).flatten():
        bx, by, w, h = boxes_xywh[idx]
        x1 = max(0.0, min(orig_w, (bx - w / 2.0 - dw) / ratio))
        y1 = max(0.0, min(orig_h, (by - h / 2.0 - dh) / ratio))
        x2 = max(0.0, min(orig_w, (bx + w / 2.0 - dw) / ratio))
        y2 = max(0.0, min(orig_h, (by + h / 2.0 - dh) / ratio))
        if x2 > x1 and y2 > y1:
            results.append((x1, y1, x2, y2, float(scores[idx])))
    return results


def load_det_dataset(data_dir: Path) -> List[Tuple[Path, np.ndarray, List[Tuple[float, float, float, float]]]]:
    img_dir = data_dir / "images"
    lbl_dir = data_dir / "labels"
    items = []
    for ip in sorted(img_dir.glob("*")):
        lp = lbl_dir / (ip.stem + ".txt")
        if not lp.exists():
            continue
        im = cv2.imread(str(ip))
        if im is None:
            continue
        H, W = im.shape[:2]
        gts = []
        for line in lp.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            _, cx, cy, w, h = map(float, line.split())
            gts.append(((cx - w / 2.0) * W, (cy - h / 2.0) * H, (cx + w / 2.0) * W, (cy + h / 2.0) * H))
        items.append((ip, im, gts))
    return items


def eval_detector(
    label: str,
    model_path: Path,
    dataset: List[Tuple[Path, np.ndarray, List[Tuple[float, float, float, float]]]],
    conf: float = 0.40,
    threads: int = 4,
    warmup: int = 10,
) -> Dict[str, Any]:
    session = make_cpu_session(model_path, threads=threads)
    input_name = session.get_inputs()[0].name
    size_mib = model_path.stat().st_size / (1024 * 1024)

    # Warmup on CPU
    for i in range(min(warmup, len(dataset))):
        run_onnx_detect(session, input_name, dataset[i][1], conf_thresh=conf)

    tp = fp = fn = 0
    best_ious: List[float] = []
    latencies_ms: List[float] = []
    ap_preds = []
    gt_by_img = {}
    buckets = {
        "small_<25px": {"total": 0, "hit": 0, "loose": 0, "miss": 0},
        "med_25_50px": {"total": 0, "hit": 0, "loose": 0, "miss": 0},
        "large_>50px": {"total": 0, "hit": 0, "loose": 0, "miss": 0},
    }
    failure_samples = []

    for img_idx, (ip, im, gts) in enumerate(dataset):
        gt_by_img[img_idx] = gts
        t0 = time.perf_counter()
        raw = run_onnx_detect(session, input_name, im, conf_thresh=0.05)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        for x1, y1, x2, y2, sc in raw:
            ap_preds.append((img_idx, sc, (x1, y1, x2, y2)))

        preds = [(x1, y1, x2, y2) for x1, y1, x2, y2, sc in raw if sc >= conf]
        matched = set()
        for gt in gts:
            gt_h = gt[3] - gt[1]
            bkey = "small_<25px" if gt_h < 25 else ("med_25_50px" if gt_h <= 50 else "large_>50px")
            buckets[bkey]["total"] += 1

            scores = [(iou_xyxy(gt, p), j) for j, p in enumerate(preds) if j not in matched]
            if scores:
                bi, bj = max(scores)
                best_ious.append(bi)
                if bi >= 0.50:
                    tp += 1
                    matched.add(bj)
                    if bi >= 0.75:
                        buckets[bkey]["hit"] += 1
                    else:
                        buckets[bkey]["loose"] += 1
                        if len(failure_samples) < 12:
                            failure_samples.append({"type": "det_loose", "image": ip.name[:40], "iou": round(float(bi), 3), "gt_h": round(float(gt_h), 1)})
                else:
                    fn += 1
                    buckets[bkey]["miss"] += 1
                    failure_samples.append({"type": "det_miss", "image": ip.name[:40], "iou": round(float(bi), 3), "gt_h": round(float(gt_h), 1)})
            else:
                best_ious.append(0.0)
                fn += 1
                buckets[bkey]["miss"] += 1
                failure_samples.append({"type": "det_miss", "image": ip.name[:40], "iou": 0.0, "gt_h": round(float(gt_h), 1)})
        fp += len(preds) - len(matched)

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    ap50 = compute_ap50(ap_preds, gt_by_img)

    return {
        "label": label,
        "model_path": str(model_path),
        "size_mib": round(size_mib, 2),
        "threads": threads,
        "conf": conf,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "ap50": round(ap50, 4),
        "mean_best_iou": round(float(np.mean(best_ious)) if best_ious else 0.0, 4),
        "cpu_p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "cpu_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "cpu_mean_ms": round(float(np.mean(latencies_ms)), 2),
        "height_buckets": buckets,
        "failure_samples": failure_samples[:10],
    }


def thread_sweep(model_path: Path, dataset, thread_counts=(1, 2, 4, 8), sample_n: int = 40) -> List[Dict[str, Any]]:
    subset = dataset[: min(sample_n, len(dataset))]
    results = []
    for t in thread_counts:
        session = make_cpu_session(model_path, threads=t)
        input_name = session.get_inputs()[0].name
        for i in range(5):
            run_onnx_detect(session, input_name, subset[i % len(subset)][1], conf_thresh=0.40)
        times = []
        for _, im, _ in subset:
            t0 = time.perf_counter()
            run_onnx_detect(session, input_name, im, conf_thresh=0.40)
            times.append((time.perf_counter() - t0) * 1000.0)
        results.append({
            "threads": t,
            "p50_ms": round(float(np.percentile(times, 50)), 2),
            "p95_ms": round(float(np.percentile(times, 95)), 2),
            "mean_ms": round(float(np.mean(times)), 2),
        })
    return results


def levenshtein(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (ca != cb))
            prev = cur
    return dp[-1]


def eval_ocr_failures(ocr_root: Path) -> Dict[str, Any]:
    lbl_file = ocr_root / "test_labels.txt"
    if not lbl_file.exists():
        return {}
    lines = [l.strip() for l in lbl_file.read_text().splitlines() if l.strip()]
    ocr = RapidOCRRecognizer()

    buckets = {
        "h_<24px": {"total": 0, "exact": 0, "cer_ed": 0, "cer_chars": 0},
        "h_24_40px": {"total": 0, "exact": 0, "cer_ed": 0, "cer_chars": 0},
        "h_>=40px": {"total": 0, "exact": 0, "cer_ed": 0, "cer_chars": 0},
        "1_line_ar>=2": {"total": 0, "exact": 0, "cer_ed": 0, "cer_chars": 0},
        "2_line_ar<2": {"total": 0, "exact": 0, "cer_ed": 0, "cer_chars": 0},
    }
    raw_exact = val_exact = val_fixes = val_regressions = valid_cnt = 0
    total_ed = total_chars = 0
    times = []

    for line in lines:
        fn, gt_raw = line.split("\t", 1)
        gt = normalize_plate_text(gt_raw)
        im = cv2.imread(str(ocr_root / "images" / "test" / fn))
        if im is None:
            continue
        h, w = im.shape[:2]
        t0 = time.perf_counter()
        res = ocr.recognize_plate(im)
        times.append((time.perf_counter() - t0) * 1000.0)

        raw_p, pred = res["raw_text"], res["text"]
        is_exact = pred == gt
        if raw_p == gt:
            raw_exact += 1
        if is_exact:
            val_exact += 1
        if raw_p != gt and pred == gt:
            val_fixes += 1
        if raw_p == gt and pred != gt:
            val_regressions += 1
        if res["is_valid"]:
            valid_cnt += 1

        ed = levenshtein(pred, gt)
        total_ed += ed
        total_chars += len(gt)

        hkey = "h_<24px" if h < 24 else ("h_24_40px" if h < 40 else "h_>=40px")
        akey = "2_line_ar<2" if (w / max(h, 1)) < 2.0 else "1_line_ar>=2"
        for k in (hkey, akey):
            buckets[k]["total"] += 1
            if is_exact:
                buckets[k]["exact"] += 1
            buckets[k]["cer_ed"] += ed
            buckets[k]["cer_chars"] += len(gt)

    summary_buckets = {}
    for k, v in buckets.items():
        summary_buckets[k] = {
            "total": v["total"],
            "exact": v["exact"],
            "exact_pct": round(100.0 * v["exact"] / max(v["total"], 1), 1),
            "cer_pct": round(100.0 * v["cer_ed"] / max(v["cer_chars"], 1), 2),
        }

    n = len(times)
    return {
        "test_count": n,
        "raw_exact": raw_exact,
        "raw_exact_pct": round(100.0 * raw_exact / max(n, 1), 1),
        "val_exact": val_exact,
        "val_exact_pct": round(100.0 * val_exact / max(n, 1), 1),
        "validator_fixes": val_fixes,
        "validator_regressions": val_regressions,
        "valid_syntax_pct": round(100.0 * valid_cnt / max(n, 1), 1),
        "cer_pct": round(100.0 * total_ed / max(total_chars, 1), 2),
        "p50_ms": round(float(np.percentile(times, 50)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "mean_ms": round(float(np.mean(times)), 2),
        "buckets": summary_buckets,
    }


def write_markdown_report(report: Dict[str, Any], out_path: Path):
    lines = [
        "# PlateSight IN — CPU Eval & INT8 Benchmark Report",
        "",
        "Generated strictly on `CPUExecutionProvider` (no GPU / CoreML).",
        "",
        "## 1. Detector Variants (169 Held-Out Test Images, 171 Plates)",
        "",
        "| Variant | Size (MiB) | TP/FP/FN | Precision | Recall | F1 | AP@0.50 | Mean IoU | CPU p50 (ms) | CPU p95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for d in report["detectors"]:
        lines.append(
            f"| **{d['label']}** | {d['size_mib']:.2f} | {d['tp']}/{d['fp']}/{d['fn']} | "
            f"{d['precision']:.3f} | {d['recall']:.3f} | {d['f1']:.3f} | {d['ap50']:.3f} | "
            f"{d['mean_best_iou']:.3f} | {d['cpu_p50_ms']:.1f} | {d['cpu_p95_ms']:.1f} |"
        )

    lines += ["", "### Detector Height-Stratified Breakdown (FP32 Baseline)", ""]
    if report["detectors"]:
        base = report["detectors"][0]
        lines += [
            "| Height Bucket | Total | Good (IoU≥0.75) | Loose (0.5–0.75) | Miss (<0.5) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for k, v in base["height_buckets"].items():
            lines.append(f"| `{k}` | {v['total']} | {v['hit']} | {v['loose']} | {v['miss']} |")

    if report.get("thread_sweep"):
        lines += [
            "",
            f"## 2. ORT Thread Sweep (`{report['thread_sweep_model']}`, CPU)",
            "",
            "| Threads | p50 (ms) | p95 (ms) | Mean (ms) |",
            "| :---: | :---: | :---: | :---: |",
        ]
        for t in report["thread_sweep"]:
            lines.append(f"| {t['threads']} | {t['p50_ms']:.1f} | {t['p95_ms']:.1f} | {t['mean_ms']:.1f} |")

    ocr = report.get("ocr")
    if ocr:
        lines += [
            "",
            f"## 3. OCR Error Breakdown ({ocr['test_count']} Real Labeled Plates)",
            "",
            f"- **Exact match (raw):** {ocr['raw_exact']}/{ocr['test_count']} (`{ocr['raw_exact_pct']}%`)",
            f"- **Exact match (+validator):** {ocr['val_exact']}/{ocr['test_count']} (`{ocr['val_exact_pct']}%`) — **{ocr['validator_fixes']} fixes, {ocr['validator_regressions']} regressions**",
            f"- **CER:** `{ocr['cer_pct']}%` | **Valid syntax:** `{ocr['valid_syntax_pct']}%`",
            f"- **OCR Latency (CPU):** p50=`{ocr['p50_ms']} ms`, p95=`{ocr['p95_ms']} ms`, mean=`{ocr['mean_ms']} ms`",
            "",
            "| Bucket | Total | Exact | Exact % | CER % |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for k, v in ocr["buckets"].items():
            lines.append(f"| `{k}` | {v['total']} | {v['exact']} | {v['exact_pct']}% | {v['cer_pct']}% |")

    out_path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="CPU eval harness + failure classifier.")
    parser.add_argument("--det-test", default="data/indian_plate_yolo_clean/test")
    parser.add_argument("--ocr-root", default="data/indian_plate_ocr")
    parser.add_argument("--conf", type=float, default=0.40)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument("--out-json", default="output/eval_report.json")
    parser.add_argument("--out-md", default="output/eval_report.md")
    args = parser.parse_args()

    det_dataset = load_det_dataset(Path(args.det_test))
    print(f"Loaded {len(det_dataset)} detector test images from {args.det_test}")

    candidates = [
        ("FP32 ONNX", Path("models/plate_detector_yolo.onnx")),
        ("INT8 Dynamic", Path("models/plate_detector_yolo_int8_dyn.onnx")),
        ("INT8 Static QDQ", Path("models/plate_detector_yolo_int8_static.onnx")),
    ]

    det_results = []
    for label, path in candidates:
        if not path.exists():
            print(f"  [skip] {label}: {path} not found")
            continue
        print(f"Evaluating {label} ({path}) on CPU (threads={args.threads})...")
        res = eval_detector(label, path, det_dataset, conf=args.conf, threads=args.threads)
        det_results.append(res)
        print(
            f"  -> {res['size_mib']:.2f} MiB | P={res['precision']:.3f} R={res['recall']:.3f} "
            f"F1={res['f1']:.3f} AP@50={res['ap50']:.3f} IoU={res['mean_best_iou']:.3f} | "
            f"CPU p50={res['cpu_p50_ms']:.1f}ms p95={res['cpu_p95_ms']:.1f}ms"
        )

    sweep_model = det_results[-1]["model_path"] if det_results else ""
    sweep = []
    if sweep_model:
        print(f"\nRunning CPU thread sweep on {sweep_model}...")
        sweep = thread_sweep(Path(sweep_model), det_dataset)
        for s in sweep:
            print(f"  threads={s['threads']}: p50={s['p50_ms']:.1f}ms p95={s['p95_ms']:.1f}ms mean={s['mean_ms']:.1f}ms")

    ocr_res = {}
    if not args.skip_ocr and Path(args.ocr_root).exists():
        print(f"\nRunning OCR failure breakdown on {args.ocr_root}/test...")
        ocr_res = eval_ocr_failures(Path(args.ocr_root))
        print(
            f"  -> exact={ocr_res['val_exact']}/{ocr_res['test_count']} ({ocr_res['val_exact_pct']}%) "
            f"raw={ocr_res['raw_exact_pct']}% CER={ocr_res['cer_pct']}% "
            f"fixes={ocr_res['validator_fixes']} regressions={ocr_res['validator_regressions']} "
            f"| p50={ocr_res['p50_ms']}ms p95={ocr_res['p95_ms']}ms mean={ocr_res['mean_ms']}ms"
        )

    report = {
        "detectors": det_results,
        "thread_sweep_model": sweep_model,
        "thread_sweep": sweep,
        "ocr": ocr_res,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2))
    write_markdown_report(report, Path(args.out_md))
    print(f"\nSaved JSON: {args.out_json}")
    print(f"Saved MD  : {args.out_md}")


if __name__ == "__main__":
    main()
