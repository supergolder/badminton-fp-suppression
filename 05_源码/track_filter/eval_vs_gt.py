# -*- coding: utf-8 -*-
"""把检测结果与 11.17 数据集逐帧 GT 对比：原始 top-1 检测 vs 轨迹过滤后"""
import argparse
import csv
import json
from pathlib import Path


def load_labels(label_dir, pattern, n, W, H):
    """返回 {frame: (gx, gy) or None}；box 归一化中心 (cx, cy)"""
    gt = {}
    for f in range(1, n + 1):
        p = Path(label_dir) / f"{pattern}_{f:04d}.txt"
        boxes = []
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 5:
                    cx, cy = float(parts[1]) * W, float(parts[2]) * H
                    w, h = float(parts[3]) * W, float(parts[4]) * H
                    boxes.append((cx, cy, w, h))
        gt[f] = boxes
    return gt


def load_pred(csv_path, mode, n):
    """mode='raw': 任意有坐标行；mode='filtered': status 为接受/补帧"""
    pred = {}
    with open(csv_path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            t = int(r["frame"])
            if mode == "raw":
                if r["source"] != "MISS" and r["cx"] != "":
                    pred[t] = (float(r["cx"]), float(r["cy"]), r["source"])
            else:
                if r["status"] in ("TRACK", "TRACK_BACK", "TRACK_SEED", "TRACK_SEED_WEAK", "INTERP") and r["x"] != "":
                    pred[t] = (float(r["x"]), float(r["y"]), r["status"])
    return pred


def evaluate(gt, pred, n, rad=25.0):
    tp = fn = fp_ball = fp_empty = tn = 0
    errors = []
    for t in range(1, n + 1):
        boxes = gt[t]
        p = pred.get(t)
        if boxes:
            gx, gy = boxes[0][0], boxes[0][1]
            if p is None:
                fn += 1; errors.append((t, "FN", None, (round(gx), round(gy))))
            else:
                d = ((p[0] - gx) ** 2 + (p[1] - gy) ** 2) ** 0.5
                if d <= rad:
                    tp += 1
                else:
                    fp_ball += 1; errors.append((t, "FP_ball", (round(p[0]), round(p[1])), (round(gx), round(gy)), round(d)))
        else:
            if p is None:
                tn += 1
            else:
                fp_empty += 1; errors.append((t, "FP_empty", (round(p[0]), round(p[1])), None))
    fp = fp_ball + fp_empty
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    acc = (tp + tn) / n
    return {"n": n, "gt_ball_frames": tp + fn + fp_ball, "gt_empty_frames": fp_empty + tn,
            "TP": tp, "FN": fn, "FP_ball(mislocalized)": fp_ball, "FP_empty(no-ball frame)": fp_empty, "TN": tn,
            "precision": round(prec, 4), "recall": round(rec, 4), "F1": round(f1, 4),
            "accuracy": round(acc, 4),
            "empty_frame_FP_rate": round(fp_empty / max(fp_empty + tn, 1), 4)}, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--pattern", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--width", type=int, default=1440)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--raw-csv", required=True)
    ap.add_argument("--filtered-csv", required=True)
    ap.add_argument("--rad", type=float, default=25.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    gt = load_labels(args.labels, args.pattern, args.n, args.width, args.height)
    raw = load_pred(args.raw_csv, "raw", args.n)
    flt = load_pred(args.filtered_csv, "filtered", args.n)
    m_raw, e_raw = evaluate(gt, raw, args.n, args.rad)
    m_flt, e_flt = evaluate(gt, flt, args.n, args.rad)
    res = {"video": args.pattern, "match_radius_px": args.rad,
           "raw_top1": m_raw, "track_filtered": m_flt,
           "raw_errors_sample": e_raw[:20], "filtered_errors_sample": e_flt[:20]}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
