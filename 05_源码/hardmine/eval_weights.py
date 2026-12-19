# -*- coding: utf-8 -*-
"""用指定权重在 4 段 val 视频上跑完整评测：raw top-1 与 track_filtered 两种结果，对比 GT。

用法：
  python hardmine/eval_weights.py --weights <pt> --tag <名字> [--skip-run]

产物（默认 hardmine/eval/）：
  {tag}_{CLIP}_raw.mp4/.csv、{tag}_{CLIP}_filtered.mp4/.csv
  eval_{tag}_{CLIP}.json、{tag}_compare.csv、{tag}_aggregate.json
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\yolo")
sys.path.insert(0, str(ROOT / "track_filter"))
from eval_vs_gt import evaluate, load_labels, load_pred  # noqa: E402

PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
INPUT_DIR = ROOT / "demo_11.17" / "input"
LABEL_DIR = ROOT / "dataset_11.17" / "labels" / "eval"
CLIPS = {"FL04": ("FL04.avi", 311), "FR05": ("FR05.mp4", 285), "LL05": ("LL05.avi", 154), "LR01": ("LR01.avi", 195)}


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
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=str(ROOT / "hardmine" / "eval"))
    ap.add_argument("--skip-run", action="store_true")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    rows_all = {"raw_top1": [], "track_filtered": []}
    for clip, (fname, n) in CLIPS.items():
        raw_mp4 = out / f"{args.tag}_{clip}_raw.mp4"
        flt_mp4 = out / f"{args.tag}_{clip}_filtered.mp4"
        if not args.skip_run:
            print(f"[{args.tag}] {clip} raw ...", flush=True)
            subprocess.run([PY, str(ROOT / "track_filter" / "run_demo.py"), "--weights", args.weights,
                            "--input", str(INPUT_DIR / fname), "--output", str(raw_mp4), "--tag", f"{args.tag}-raw"],
                           check=True, stdout=subprocess.DEVNULL)
            print(f"[{args.tag}] {clip} filtered ...", flush=True)
            subprocess.run([PY, str(ROOT / "track_filter" / "track_filter.py"), "--weights", args.weights,
                            "--input", str(INPUT_DIR / fname), "--output", str(flt_mp4)],
                           check=True, stdout=subprocess.DEVNULL)
        gt = load_labels(LABEL_DIR, clip, n, 1440, 1080)
        raw = load_pred(raw_mp4.with_suffix(".csv"), "raw", n)
        flt = load_pred(flt_mp4.with_suffix(".csv"), "filtered", n)
        m_raw, e_raw = evaluate(gt, raw, n)
        m_flt, e_flt = evaluate(gt, flt, n)
        res = {"video": clip, "weights": args.weights, "raw_top1": m_raw, "track_filtered": m_flt,
               "raw_errors_sample": e_raw[:20], "filtered_errors_sample": e_flt[:20]}
        (out / f"eval_{args.tag}_{clip}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        rows_all["raw_top1"].append(m_raw); rows_all["track_filtered"].append(m_flt)
        print(f"  raw: TP={m_raw['TP']} FN={m_raw['FN']} FPmis={m_raw['FP_ball(mislocalized)']} FPempty={m_raw['FP_empty(no-ball frame)']} "
              f"P={m_raw['precision']} R={m_raw['recall']} F1={m_raw['F1']} Acc={m_raw['accuracy']}", flush=True)
        print(f"  flt: TP={m_flt['TP']} FN={m_flt['FN']} FPmis={m_flt['FP_ball(mislocalized)']} FPempty={m_flt['FP_empty(no-ball frame)']} "
              f"P={m_flt['precision']} R={m_flt['recall']} F1={m_flt['F1']} Acc={m_flt['accuracy']}", flush=True)

    agg = {"raw_top1": total(rows_all["raw_top1"]), "track_filtered": total(rows_all["track_filtered"])}
    (out / f"{args.tag}_aggregate.json").write_text(json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8")

    def mk(nm, lab, m):
        return [nm, lab, m["n"], m["TP"], m["FN"], m["FP_ball(mislocalized)"], m["FP_empty(no-ball frame)"], m["TN"],
                m["precision"], m["recall"], m["F1"], m["accuracy"], m["empty_frame_FP_rate"]]

    with open(out / f"{args.tag}_compare.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "method", "frames", "TP", "FN", "FP_mislocalized", "FP_empty", "TN",
                    "precision", "recall", "F1", "accuracy", "empty_frame_FP_rate"])
        for clip in CLIPS:
            r = json.loads((out / f"eval_{args.tag}_{clip}.json").read_text(encoding="utf-8"))
            w.writerow(mk(clip, "raw_top1", r["raw_top1"]))
            w.writerow(mk(clip, "track_filtered", r["track_filtered"]))
        for k, lab in [("raw_top1", "raw_top1"), ("track_filtered", "track_filtered")]:
            m = agg[k]
            w.writerow(mk("TOTAL_945", lab, {"n": m["n"], "TP": m["TP"], "FN": m["FN"], "FP_ball(mislocalized)": m["FP_mislocalized"],
                                             "FP_empty(no-ball frame)": m["FP_empty"], "TN": m["TN"],
                                             "precision": m["precision"], "recall": m["recall"], "F1": m["F1"],
                                             "accuracy": m["accuracy"], "empty_frame_FP_rate": m["empty_FP_rate"]}))
    print(json.dumps(agg, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
