# -*- coding: utf-8 -*-
"""盲测 GT 构建辅助：
  1) consensus: 读取 old/new 两版权重的 filtered/raw CSV，自动判：
       - both  : 两版 filtered 点都给出且相距 <=20px  -> 直接作为 GT（共识）
       - single: 只有一版 filtered 有轨迹点         -> 需人工看图
       - disagree: 两版都给点但相距 >20px           -> 需人工看图
       - raw_only: 两版都没有轨迹点，但任一版 raw top-1 conf>=0.25 -> 需人工看图（可能是漏球/假点）
       - empty : 其余按无球处理
     并生成 review 拼图（每个候选点周围 220x220 裁剪放大），供人工核对。
  2) finalize: 把 auto + 人工复核结果(manual.csv: frame,x,y 空=无球) 合成最终 GT {clip}_gt.csv
用法：
  python hardmine/blind_gt.py consensus --clips FLB1,FRB1,LLB1,LRB1,FL9S
  python hardmine/blind_gt.py finalize  --clips FLB1,FRB1,LLB1,LRB1,FL9S
人工复核结果放在 hardmine/blind_gt/manual/{clip}.csv（frame,x,y；x,y 留空表示该帧无球）
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\AI-Projects\yolo")
OUT = ROOT / "hardmine" / "blind_gt"
BLIND = ROOT / "hardmine" / "blind_out"
CLIPS = {
    "FLB1": ROOT / "hardmine" / "blind_videos" / "Video_20261117070957568.avi",
    "FRB1": ROOT / "hardmine" / "blind_videos" / "Video_20261117070054831.avi",
    "LLB1": ROOT / "hardmine" / "blind_videos" / "Video_20261117071746030.avi",
    "LRB1": ROOT / "hardmine" / "blind_videos" / "Video_20261117073013701.avi",
    "FL9S": ROOT / "demo_11.17" / "input" / "Video_20261117071033365_0-9s.mp4",
}
TAGS = ["old", "new"]
AGREE_PX = 20.0


def read_raw(p):
    d = {}
    if not p.exists():
        return d
    for r in csv.DictReader(open(p, encoding="utf-8")):
        t = int(r["frame"])
        if r["source"] != "MISS" and r["cx"] != "":
            d[t] = (float(r["cx"]), float(r["cy"]), float(r["conf"]), r["source"])
    return d


def read_flt(p):
    d = {}
    if not p.exists():
        return d
    for r in csv.DictReader(open(p, encoding="utf-8")):
        t = int(r["frame"])
        if r["status"] in ("TRACK", "TRACK_BACK", "TRACK_SEED", "TRACK_SEED_WEAK", "INTERP") and r["x"] != "":
            d[t] = (float(r["x"]), float(r["y"]), r["status"], r.get("conf", ""))
    return d


def n_frames(clip):
    c = cv2.VideoCapture(str(CLIPS[clip]))
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    c.release()
    return n


def consensus(clips):
    (OUT / "review").mkdir(parents=True, exist_ok=True)
    for clip in clips:
        n = n_frames(clip)
        raw = {tg: read_raw(BLIND / tg / f"{tg}_{clip}_raw.csv") for tg in TAGS}
        flt = {tg: read_flt(BLIND / tg / f"{tg}_{clip}_filtered.csv") for tg in TAGS}
        cap = cv2.VideoCapture(str(CLIPS[clip]))
        frames = {}
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            i += 1
            frames[i] = fr
        cap.release()
        n = i

        rows, review = [], []
        for t in range(1, n + 1):
            po, pn = flt["old"].get(t), flt["new"].get(t)
            ro, rn = raw["old"].get(t), raw["new"].get(t)
            if po and pn:
                dist = ((po[0] - pn[0]) ** 2 + (po[1] - pn[1]) ** 2) ** 0.5
                if dist <= AGREE_PX:
                    rows.append([t, round((po[0] + pn[0]) / 2, 1), round((po[1] + pn[1]) / 2, 1), "both", round(dist, 1)])
                    continue
                kind = "disagree"
                tx, ty = (po[0] + pn[0]) / 2, (po[1] + pn[1]) / 2
            elif po or pn:
                kind = "single"
                tx, ty = (po or pn)[0], (po or pn)[1]
            else:
                rlist = [r for r in (ro, rn) if r and r[2] >= 0.25]
                if rlist:
                    kind = "raw_only"
                    best = max(rlist, key=lambda r: r[2])
                    tx, ty = best[0], best[1]
                else:
                    rows.append([t, "", "", "empty", ""])
                    continue
            rows.append([t, round(tx, 1), round(ty, 1), kind, ""])
            review.append({"frame": t, "kind": kind, "tx": tx, "ty": ty})

        with open(OUT / f"{clip}_auto.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "x", "y", "state", "agree_dist"])
            w.writerows(rows)

        # 复核拼图
        rdir = OUT / "review" / clip
        rdir.mkdir(parents=True, exist_ok=True)
        for old in rdir.glob("*.jpg"):
            old.unlink()
        TW, TH, PAD = 260, 260, 80  # 裁剪 160x160，放大 1.625 倍
        per_img = 12  # 4 列 x 3 行
        for k in range(0, len(review), per_img):
            tiles = []
            for rv in review[k:k + per_img]:
                t = rv["frame"]
                fr = frames[t]
                cx, cy = int(rv["tx"]), int(rv["ty"])
                x0, y0 = max(0, min(cx - PAD, 1440 - 2 * PAD)), max(0, min(cy - PAD, 1080 - 2 * PAD))
                crop = fr[y0:y0 + 2 * PAD, x0:x0 + 2 * PAD]
                tile = cv2.resize(crop, (TW, TH), interpolation=cv2.INTER_CUBIC)
                sc = TW / (2 * PAD)

                def mp(x, y):
                    return int((x - x0) * sc), int((y - y0) * sc)

                for tg, col in (("old", (255, 255, 0)), ("new", (0, 255, 255))):
                    if t in flt[tg]:
                        px, py = mp(*flt[tg][t][:2])
                        cv2.drawMarker(tile, (px, py), col, cv2.MARKER_CROSS, 22, 2)
                    if t in raw[tg]:
                        px, py = mp(*raw[tg][t][:2])
                        cv2.circle(tile, (px, py), 13, col, 1)
                # 十字准星(目标)
                cv2.line(tile, (TW // 2 - 12, TH // 2), (TW // 2 + 12, TH // 2), (0, 0, 255), 1)
                cv2.line(tile, (TW // 2, TH // 2 - 12), (TW // 2, TH // 2 + 12), (0, 0, 255), 1)
                cv2.rectangle(tile, (0, 0), (TW, 36), (0, 0, 0), -1)
                txt = f"{clip} f{t} {rv['kind']}"
                cv2.putText(tile, txt, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                sub = []
                if t in flt["old"]: sub.append(f"oF({flt['old'][t][0]:.0f},{flt['old'][t][1]:.0f})")
                if t in flt["new"]: sub.append(f"nF({flt['new'][t][0]:.0f},{flt['new'][t][1]:.0f})")
                if t in raw["old"]: sub.append(f"oR{raw['old'][t][2]:.2f}({raw['old'][t][0]:.0f},{raw['old'][t][1]:.0f})")
                if t in raw["new"]: sub.append(f"nR{raw['new'][t][2]:.2f}({raw['new'][t][0]:.0f},{raw['new'][t][1]:.0f})")
                cv2.putText(tile, " ".join(sub), (4, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (200, 255, 200), 1, cv2.LINE_AA)
                tiles.append(tile)
            while len(tiles) % 4:
                tiles.append(np.zeros((TH, TW, 3), np.uint8))
            grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
            cv2.imwrite(str(rdir / f"review_{k // per_img:03d}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])

        stat = {}
        for r in rows:
            stat[r[3]] = stat.get(r[3], 0) + 1
        print(clip, "frames", n, stat, "review frames", len(review),
              "montages", (len(review) + per_img - 1) // per_img, flush=True)


def finalize(clips):
    for clip in clips:
        n = n_frames(clip)
        auto = {int(r["frame"]): r for r in csv.DictReader(open(OUT / f"{clip}_auto.csv", encoding="utf-8"))}
        manual = {}
        mp = OUT / "manual" / f"{clip}.csv"
        if mp.exists():
            for r in csv.DictReader(open(mp, encoding="utf-8")):
                t = int(r["frame"])
                manual[t] = (r.get("has_ball", ""), r.get("x", ""), r.get("y", ""))
        out_rows = []
        for t in range(1, n + 1):
            a = auto[t]
            st = a["state"]
            if st == "both":
                out_rows.append([t, 1, a["x"], a["y"], "auto_both"])
            elif st == "empty":
                out_rows.append([t, 0, "", "", "auto_empty"])
            else:
                if t not in manual:
                    out_rows.append([t, -1, "", "", f"UNREVIEWED_{st}"])
                else:
                    hb, mx, my = manual[t]
                    if str(hb).strip() == "0":
                        out_rows.append([t, 0, "", "", f"manual_empty({st})"])
                    else:
                        x = mx if str(mx).strip() else a["x"]
                        y = my if str(my).strip() else a["y"]
                        out_rows.append([t, 1, x, y, f"manual({st})"])
        with open(OUT / f"{clip}_gt.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "has_ball", "x", "y", "src"])
            w.writerows(out_rows)
        un = sum(1 for r in out_rows if r[1] == -1)
        nb = sum(1 for r in out_rows if r[1] == 1)
        print(clip, "frames", n, "ball", nb, "empty", n - nb - un, "unreviewed", un)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["consensus", "finalize"])
    ap.add_argument("--clips", default="FLB1,FRB1,LLB1,LRB1,FL9S")
    a = ap.parse_args()
    if a.cmd == "consensus":
        consensus(a.clips.split(","))
    else:
        finalize(a.clips.split(","))
