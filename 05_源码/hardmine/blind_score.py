# -*- coding: utf-8 -*-
"""盲测打分：旧/新权重在未见视频上的 raw top-1 与 track_filtered 对比（GT=人工复核后的盲测标注）
用法：python hardmine/blind_score.py --tags old,new --clips FLB1,FRB1,LLB1,LRB1,FL9S
产物：hardmine/blind_gt/score_{tags}.csv、score_{tags}.json
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\yolo")
sys.path.insert(0, str(ROOT / "track_filter"))
from eval_vs_gt import evaluate, load_pred  # noqa: E402

OUT = ROOT / "hardmine" / "blind_gt"
BLIND = ROOT / "hardmine" / "blind_out"


def load_gt(clip):
    gt, n = {}, 0
    for r in csv.DictReader(open(OUT / f"{clip}_gt.csv", encoding="utf-8")):
        t = int(r["frame"]); n = max(n, t)
        if int(r["has_ball"]) == 1:
            gt[t] = [(float(r["x"]), float(r["y"]), 0, 0)]
        else:
            gt[t] = []
    assert all(t in gt for t in range(1, n + 1)), f"{clip} GT 不完整（有未复核帧）"
    return gt, n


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="old,new")
    ap.add_argument("--clips", default="FLB1,FRB1,LLB1,LRB1,FL9S")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    tags = args.tags.split(","); clips = args.clips.split(",")

    table, agg = {}, {}
    for clip in clips:
        gt, n = load_gt(clip)
        for tg in tags:
            raw = load_pred(BLIND / tg / f"{tg}_{clip}_raw.csv", "raw", n)
            flt = load_pred(BLIND / tg / f"{tg}_{clip}_filtered.csv", "filtered", n)
            m_raw, _ = evaluate(gt, raw, n)
            m_flt, _ = evaluate(gt, flt, n)
            table[(clip, tg, "raw")] = m_raw
            table[(clip, tg, "filtered")] = m_flt
            agg.setdefault((tg, "raw"), []).append(m_raw)
            agg.setdefault((tg, "filtered"), []).append(m_flt)

    rows = []
    print(f"{'clip':6s} {'tag':4s} {'method':9s} {'TP':>4s} {'FN':>3s} {'FPmis':>5s} {'FPemp':>5s} {'TN':>3s} "
          f"{'P':>7s} {'R':>7s} {'F1':>7s} {'Acc':>7s} {'emptyFP':>7s}")
    for clip in clips:
        for tg in tags:
            for mth in ("raw", "filtered"):
                m = table[(clip, tg, mth)]
                print(f"{clip:6s} {tg:4s} {mth:9s} {m['TP']:4d} {m['FN']:3d} {m['FP_ball(mislocalized)']:5d} "
                      f"{m['FP_empty(no-ball frame)']:5d} {m['TN']:3d} {m['precision']:7.4f} {m['recall']:7.4f} "
                      f"{m['F1']:7.4f} {m['accuracy']:7.4f} {m['empty_frame_FP_rate']:7.3f}")
                rows.append([clip, tg, mth, m["n"], m["TP"], m["FN"], m["FP_ball(mislocalized)"],
                             m["FP_empty(no-ball frame)"], m["TN"], m["precision"], m["recall"], m["F1"],
                             m["accuracy"], m["empty_frame_FP_rate"]])
    tots = {}
    for tg in tags:
        for mth in ("raw", "filtered"):
            t = total(agg[(tg, mth)]); tots[f"{tg}_{mth}"] = t
            print(f"{'TOTAL':6s} {tg:4s} {mth:9s} {t['TP']:4d} {t['FN']:3d} {t['FP_mislocalized']:5d} {t['FP_empty']:5d} "
                  f"{t['TN']:3d} {t['precision']:7.4f} {t['recall']:7.4f} {t['F1']:7.4f} {t['accuracy']:7.4f} {t['empty_FP_rate']:7.3f}")
            rows.append(["TOTAL", tg, mth, t["n"], t["TP"], t["FN"], t["FP_mislocalized"], t["FP_empty"], t["TN"],
                         t["precision"], t["recall"], t["F1"], t["accuracy"], t["empty_FP_rate"]])
    name = args.out or f"score_{'_'.join(tags)}"
    with open(OUT / f"{name}.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "tag", "method", "frames", "TP", "FN", "FP_mislocalized", "FP_empty", "TN",
                    "precision", "recall", "F1", "accuracy", "empty_frame_FP_rate"])
        w.writerows(rows)
    (OUT / f"{name}.json").write_text(json.dumps({"totals": tots, "clips": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in table.items()}},
                                                  ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
