# -*- coding: utf-8 -*-
"""
Raspberry Pi 5 Onboard Evaluation Script
Evaluates baseline and CDA ONNX models on a labeled image subset.
Computes TP, FP, FN, Precision, Recall, and Detection Rate using ground truth.

Usage:
  python3 rpi_onboard_eval.py --models baseline.onnx cda.onnx \
                               --images ./onboard_subset/images \
                               --labels ./onboard_subset/labels \
                               --out ./rpi_eval_results
"""

import argparse
import os
import time
import json
import csv
import numpy as np
import cv2
import onnxruntime as ort
from pathlib import Path
from datetime import datetime


# -- Preprocessing ----------------------------------------------------------

def preprocess(img_path, input_size=640):
    img = cv2.imread(img_path)
    if img is None:
        return None, None, None
    orig_h, orig_w = img.shape[:2]
    resized = cv2.resize(img, (input_size, input_size))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))
    tensor = np.expand_dims(tensor, axis=0)
    return tensor, orig_w, orig_h


# -- Postprocessing ----------------------------------------------------------

def postprocess(output, orig_w, orig_h, input_size=640, conf_thresh=0.5):
    """Returns list of [x1, y1, x2, y2, conf] in original image coordinates."""
    preds = output[0][0].T  # (8400, 5): cx, cy, w, h, conf
    mask = preds[:, 4] > conf_thresh
    preds = preds[mask]
    if len(preds) == 0:
        return []

    scale_x = orig_w / input_size
    scale_y = orig_h / input_size

    boxes = []
    for p in preds:
        cx, cy, w, h, conf = p
        cx *= scale_x; cy *= scale_y
        w  *= scale_x; h  *= scale_y
        x1 = cx - w / 2; y1 = cy - h / 2
        x2 = cx + w / 2; y2 = cy + h / 2
        boxes.append([x1, y1, x2, y2, float(conf)])

    # Simple NMS
    boxes = nms(boxes, iou_thresh=0.45)
    return boxes


def nms(boxes, iou_thresh=0.45):
    if not boxes:
        return []
    boxes_np = np.array(boxes)
    scores = boxes_np[:, 4]
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        ious = compute_iou_batch(boxes_np[i], boxes_np[order[1:]])
        order = order[1:][ious < iou_thresh]
    return [boxes[i] for i in keep]


def compute_iou_batch(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    a1 = (box[2] - box[0]) * (box[3] - box[1])
    a2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = a1 + a2 - inter
    return inter / (union + 1e-6)


# -- GT Loading --------------------------------------------------------------

def load_gt(label_path, orig_w, orig_h):
    """Load YOLO-format labels, returns list of [x1, y1, x2, y2]."""
    if not os.path.exists(label_path):
        return []
    boxes = []
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            _, cx, cy, w, h = map(float, parts[:5])
            cx *= orig_w; cy *= orig_h
            w  *= orig_w; h  *= orig_h
            x1 = cx - w / 2; y1 = cy - h / 2
            x2 = cx + w / 2; y2 = cy + h / 2
            boxes.append([x1, y1, x2, y2])
    return boxes


# -- Per-image evaluation ----------------------------------------------------

def compute_iou(b1, b2):
    x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2]); y2 = min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (a1 + a2 - inter + 1e-6)


def evaluate_image(pred_boxes, gt_boxes, iou_thresh=0.5):
    """Returns (tp, fp, fn) for one image."""
    if not gt_boxes and not pred_boxes:
        return 0, 0, 0
    if not gt_boxes:
        return 0, len(pred_boxes), 0
    if not pred_boxes:
        return 0, 0, len(gt_boxes)

    matched_gt = set()
    tp = 0
    fp = 0
    for pred in pred_boxes:
        best_iou = 0
        best_j = -1
        for j, gt in enumerate(gt_boxes):
            if j in matched_gt:
                continue
            iou = compute_iou(pred[:4], gt)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_iou >= iou_thresh:
            tp += 1
            matched_gt.add(best_j)
        else:
            fp += 1
    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn


# -- Save annotated image ----------------------------------------------------

def save_annotated(img_path, pred_boxes, gt_boxes, out_path):
    img = cv2.imread(img_path)
    if img is None:
        return
    # Draw GT in green
    for gt in gt_boxes:
        x1, y1, x2, y2 = [int(v) for v in gt]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    # Draw predictions in red
    for pred in pred_boxes:
        x1, y1, x2, y2 = [int(v) for v in pred[:4]]
        conf = pred[4]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(img, f'{conf:.2f}', (x1, max(y1-5, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.imwrite(out_path, img)


# -- Model evaluation --------------------------------------------------------

def run_model(model_path, image_dir, label_dir, out_dir,
              conf_thresh=0.5, iou_thresh=0.5, save_images=True):

    model_name = Path(model_path).stem
    print(f"\n{'='*60}")
    print(f"Model : {model_path}")
    print(f"{'='*60}")

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    session = ort.InferenceSession(model_path, sess_opts,
                                   providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name

    img_dir = Path(image_dir)
    lbl_dir = Path(label_dir)
    ann_dir = Path(out_dir) / f'{model_name}_annotated'
    if save_images:
        ann_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(img_dir.glob('*.jpg'))
    print(f"Images: {len(images)}")

    total_tp = total_fp = total_fn = 0
    rows = []
    latencies = []

    for img_path in images:
        tensor, orig_w, orig_h = preprocess(str(img_path))
        if tensor is None:
            continue

        gt_boxes = load_gt(str(lbl_dir / (img_path.stem + '.txt')), orig_w, orig_h)
        has_gt = len(gt_boxes) > 0

        t0 = time.perf_counter()
        output = session.run(None, {input_name: tensor})
        t1 = time.perf_counter()
        lat_ms = (t1 - t0) * 1000
        latencies.append(lat_ms)

        pred_boxes = postprocess(output, orig_w, orig_h, conf_thresh=conf_thresh)
        tp, fp, fn = evaluate_image(pred_boxes, gt_boxes, iou_thresh)

        total_tp += tp; total_fp += fp; total_fn += fn

        if save_images and has_gt:
            out_img = ann_dir / img_path.name
            save_annotated(str(img_path), pred_boxes, gt_boxes, str(out_img))

        rows.append({
            'image': img_path.name,
            'has_gt': has_gt,
            'n_gt': len(gt_boxes),
            'n_pred': len(pred_boxes),
            'tp': tp, 'fp': fp, 'fn': fn,
            'latency_ms': round(lat_ms, 2),
        })

    precision = total_tp / (total_tp + total_fp + 1e-9)
    recall    = total_tp / (total_tp + total_fn + 1e-9)
    f1        = 2 * precision * recall / (precision + recall + 1e-9)
    det_rate  = sum(1 for r in rows if r['has_gt'] and r['n_pred'] > 0) / max(1, sum(1 for r in rows if r['has_gt']))
    mean_lat  = float(np.mean(latencies))

    summary = {
        'model': model_name,
        'n_images': len(rows),
        'n_images_with_gt': sum(1 for r in rows if r['has_gt']),
        'total_tp': total_tp, 'total_fp': total_fp, 'total_fn': total_fn,
        'precision': round(precision, 4),
        'recall':    round(recall,    4),
        'f1':        round(f1,        4),
        'detection_rate': round(det_rate, 4),
        'mean_latency_ms': round(mean_lat, 2),
        'timestamp': datetime.now().isoformat(),
    }

    print(f"\n{'-'*50}")
    print(f"Results: {model_name}")
    print(f"{'-'*50}")
    print(f"  TP={total_tp}  FP={total_fp}  FN={total_fn}")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1        : {f1:.4f}")
    print(f"  Det. Rate : {det_rate*100:.1f}%  (images w/ GT that had >=1 detection)")
    print(f"  Latency   : {mean_lat:.1f} ms mean")

    # Save CSV
    csv_path = Path(out_dir) / f'{model_name}_per_image.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    return summary, rows


# -- Comparison --------------------------------------------------------------

def find_differential_cases(rows_a, rows_b, name_a='baseline', name_b='cda'):
    """Find images where model A fails (fn>0) but model B succeeds (fn==0)."""
    dict_a = {r['image']: r for r in rows_a}
    dict_b = {r['image']: r for r in rows_b}

    b_wins = []
    a_wins = []
    both_detect = []
    both_miss = []

    for img, ra in dict_a.items():
        if not ra['has_gt']:
            continue
        rb = dict_b.get(img)
        if rb is None:
            continue
        a_detected = ra['tp'] > 0
        b_detected = rb['tp'] > 0
        if b_detected and not a_detected:
            b_wins.append(img)
        elif a_detected and not b_detected:
            a_wins.append(img)
        elif a_detected and b_detected:
            both_detect.append(img)
        else:
            both_miss.append(img)

    print(f"\n{'='*60}")
    print(f"Differential Analysis: {name_a} vs {name_b}")
    print(f"{'='*60}")
    print(f"  {name_b} detects, {name_a} misses : {len(b_wins)} images")
    print(f"  {name_a} detects, {name_b} misses : {len(a_wins)} images")
    print(f"  Both detect                       : {len(both_detect)} images")
    print(f"  Both miss                          : {len(both_miss)} images")

    if b_wins:
        print(f"\n  [{name_b} only] examples:")
        for img in b_wins[:5]:
            print(f"    {img}")

    return {
        f'{name_b}_only': b_wins,
        f'{name_a}_only': a_wins,
        'both_detect': both_detect,
        'both_miss': both_miss,
    }


# -- Main --------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', required=True,
                        help='ONNX model paths (first=baseline, second=CDA)')
    parser.add_argument('--images', required=True, help='Image directory')
    parser.add_argument('--labels', required=True, help='Label directory (YOLO format)')
    parser.add_argument('--out',    default='rpi_eval_results', help='Output directory')
    parser.add_argument('--conf',   type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--iou',    type=float, default=0.5, help='IoU threshold for TP')
    parser.add_argument('--no_save_images', action='store_true',
                        help='Skip saving annotated images (faster on RPi)')
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    save_images = not args.no_save_images

    all_summaries = []
    all_rows = []

    for model_path in args.models:
        summary, rows = run_model(
            model_path, args.images, args.labels, args.out,
            conf_thresh=args.conf, iou_thresh=args.iou,
            save_images=save_images,
        )
        all_summaries.append(summary)
        all_rows.append(rows)

    # Save combined summary
    summary_path = os.path.join(args.out, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\nSaved: {summary_path}")

    # Comparison table
    if len(all_summaries) >= 2:
        print(f"\n{'='*60}")
        print("COMPARISON TABLE")
        print(f"{'='*60}")
        print(f"{'Metric':<22} {'Baseline':>12} {'CDA':>12} {'Delta':>10}")
        print(f"{'-'*60}")
        metrics = ['precision', 'recall', 'f1', 'detection_rate', 'mean_latency_ms']
        for m in metrics:
            a = all_summaries[0][m]
            b = all_summaries[1][m]
            delta = b - a
            sign = '+' if delta >= 0 else ''
            print(f"  {m:<20} {a:>12.4f} {b:>12.4f} {sign}{delta:>9.4f}")

        # Differential case analysis
        diff = find_differential_cases(all_rows[0], all_rows[1],
                                       name_a=all_summaries[0]['model'],
                                       name_b=all_summaries[1]['model'])
        diff_path = os.path.join(args.out, 'differential_cases.json')
        with open(diff_path, 'w') as f:
            json.dump(diff, f, indent=2)
        print(f"\nSaved: {diff_path}")
