# -*- coding: utf-8 -*-
"""汇总 4 段 val 视频的 GT 对比评测结果为一张表（raw top1 vs track filtered）"""
import json
from pathlib import Path

BASE = Path(r"D:\AI-Projects\yolo\demo_11.17\output")
NAMES = ["FL04", "FR05", "LL05", "LR01"]


def row(m):
    return (f"TP={m['TP']:3d} FN={m['FN']:2d} FP错位={m['FP_ball(mislocalized)']:2d} "
            f"FP空帧={m['FP_empty(no-ball frame)']:2d} TN={m['TN']:2d} | "
            f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['F1']:.4f} Acc={m['accuracy']:.4f} "
            f"空帧误检率={m['empty_frame_FP_rate']:.3f}")


def total(ms):
    tp = sum(m["TP"] for m in ms); fn = sum(m["FN"] for m in ms)
    fpb = sum(m["FP_ball(mislocalized)"] for m in ms); fpe = sum(m["FP_empty(no-ball frame)"] for m in ms)
    tn = sum(m["TN"] for m in ms); n = sum(m["n"] for m in ms)
    fp = fpb + fpe
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * p * r / (p + r) if p + r else 0
    return {"n": n, "TP": tp, "FN": fn, "FP_mislocalized": fpb, "FP_empty": fpe, "TN": tn,
            "precision": round(p, 4), "recall": round(r, 4), "F1": round(f1, 4),
            "accuracy": round((tp + tn) / n, 4),
            "empty_FP_rate": round(fpe / max(fpe + tn, 1), 4)}


if __name__ == "__main__":
    raw_all, flt_all = [], []
    for nm in NAMES:
        r = json.loads((BASE / f"eval_{nm}.json").read_text(encoding="utf-8"))
        print(f"== {nm} ==")
        print("  raw:", row(r["raw_top1"]))
        print("  flt:", row(r["track_filtered"]))
        raw_all.append(r["raw_top1"]); flt_all.append(r["track_filtered"])
    t_raw, t_flt = total(raw_all), total(flt_all)
    print("== 合计 (945 帧) ==")
    print("  raw:", t_raw)
    print("  flt:", t_flt)
    (BASE / "eval_val_all_aggregate.json").write_text(
        json.dumps({"raw_top1": t_raw, "track_filtered": t_flt}, ensure_ascii=False, indent=2), encoding="utf-8")
