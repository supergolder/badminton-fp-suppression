# -*- coding: utf-8 -*-
"""把「空标签帧（GT 无球）却被检出」直观标在视频上：同一段视频左右并排对比 旧/新 权重。

用法: python hardmine/make_fp_video.py --clip LL05 [--clip FL04 ...]

读取:
  demo_11.17/input/{CLIP}.avi|mp4          原视频
  dataset_11.17/labels/eval/{CLIP}_XXXX.txt 逐帧 GT（空文件 = 空标签帧 = 画面无球）
  hardmine/eval/{old,new}_{CLIP}_raw.csv    raw top-1 检测结果（frame,cx,cy,conf,source）

输出 hardmine/fp_video/:
  {CLIP}_emptyFP_old_vs_new.mp4 / .webm     并排对比视频（25fps 慢放，含末尾统计卡）
  {CLIP}_keyframes.jpg                      关键帧拼图（每行同一帧的 旧|新 并排）
"""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"D:\AI-Projects\yolo")
INPUT_DIR = ROOT / "demo_11.17" / "input"
LBL_DIR = ROOT / "dataset_11.17" / "labels" / "eval"
EVAL_DIR = ROOT / "hardmine" / "eval"
OUT_DIR = ROOT / "hardmine" / "fp_video"
W, H = 1440, 1080
SW, SH = 720, 540          # 每侧缩放后尺寸
TOP = 36                   # 顶部标题栏
FPS_OUT = 25
RAD = 25.0                 # 判对半径(原图 px)

FONT_B = r"C:\Windows\Fonts\msyhbd.ttc"
FONT_R = r"C:\Windows\Fonts\msyh.ttc"


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT_R, size)


F_TITLE = font(21, True)
F_BADGE = font(19, True)
F_SMALL = font(16)
F_TINY = font(14)
F_BIG = font(30, True)
F_STAT = font(22, True)


def load_gt(clip, n):
    gt = {}
    for f in range(1, n + 1):
        p = LBL_DIR / f"{clip}_{f:04d}.txt"
        boxes = []
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 5:
                    boxes.append((float(parts[1]) * W, float(parts[2]) * H))
        gt[f] = boxes
    return gt


def load_raw(tag, clip):
    pred = {}
    with open(EVAL_DIR / f"{tag}_{clip}_raw.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("source") == "MISS" or r.get("cx", "") == "":
                continue
            t = int(r["frame"])
            pred[t] = (float(r["cx"]), float(r["cy"]), float(r["conf"]), r.get("source", ""))
    return pred


def badge(draw, xy, text, bg, fg=(255, 255, 255), fnt=F_BADGE):
    w = draw.textlength(text, font=fnt)
    x, y = xy
    draw.rectangle([x, y, x + w + 14, y + fnt.size + 8], fill=bg)
    draw.text((x + 7, y + 3), text, font=fnt, fill=fg)


def draw_side(img, side, t, n, gt_boxes, pred, cum_fp, cum_empty_pass, cum_empty_total):
    """在 720x540 的 PIL 图上画该侧标记。返回本帧状态 (kind, conf)。"""
    d = ImageDraw.Draw(img, "RGBA")
    has_gt = len(gt_boxes) > 0
    # 帧号
    d.rectangle([SW - 98, 6, SW - 6, 30], fill=(0, 0, 0, 180))
    d.text((SW - 92, 7), f"{t} / {n}", font=F_SMALL, fill=(255, 255, 255))

    gx = gy = None
    if has_gt:
        gx, gy = gt_boxes[0][0] * 0.5, gt_boxes[0][1] * 0.5
        # GT 绿圈
        r = RAD * 0.5
        d.ellipse([gx - r, gy - r, gx + r, gy + r], outline=(50, 230, 90, 235), width=2)
        d.line([gx - 4, gy, gx + 4, gy], fill=(50, 230, 90, 235), width=1)
        d.line([gx, gy - 4, gx, gy + 4], fill=(50, 230, 90, 235), width=1)

    kind = "TN"
    if pred is None:
        if has_gt:
            badge(d, (8, 6), "GT 有球 · 本帧漏检", (160, 110, 20, 225))
            d.text((8, SH - 32), "漏检 (FN)", font=F_SMALL, fill=(255, 220, 120))
            kind = "FN"
        else:
            badge(d, (8, 6), "空标签帧 · GT 无球", (150, 40, 40, 225))
            badge(d, (8, 40), "未误检出", (30, 130, 60, 230), fnt=F_BADGE)
            d.text((8, SH - 32), "正确：空帧不报框", font=F_SMALL, fill=(120, 240, 150))
            kind = "TN"
    else:
        px, py, conf, src = pred
        qx, qy = px * 0.5, py * 0.5
        if not has_gt:
            # 空标签帧上的误检：红圈 + 十字 + 红边框
            d.rectangle([0, 0, SW - 1, SH - 1], outline=(235, 30, 30, 255), width=5)
            for rr, wd in [(16, 4), (27, 2)]:
                d.ellipse([qx - rr, qy - rr, qx + rr, qy + rr], outline=(255, 40, 40, 255), width=wd)
            d.line([qx - 34, qy, qx + 34, qy], fill=(255, 40, 40, 255), width=2)
            d.line([qx, qy - 34, qx, qy + 34], fill=(255, 40, 40, 255), width=2)
            badge(d, (8, 6), "空标签帧 · GT 无球", (150, 40, 40, 225))
            badge(d, (8, 40), "仍检出球（误检）", (210, 20, 20, 240))
            badge(d, (8, 74), f"误检! conf={conf:.2f}", (210, 20, 20, 235), fnt=F_BADGE)
            d.text((8, 110), f"检出点 ({int(px)},{int(py)})  {src}", font=F_TINY, fill=(255, 190, 190))
            kind = "FP_empty"
        else:
            dist = math.hypot(px - gt_boxes[0][0], py - gt_boxes[0][1])
            if dist <= RAD:
                # 命中：青点 + 细青圈
                d.ellipse([qx - 8, qy - 8, qx + 8, qy + 8], outline=(0, 235, 235, 255), width=2)
                d.ellipse([qx - 2, qy - 2, qx + 2, qy + 2], fill=(0, 235, 235, 255))
                badge(d, (8, 6), f"GT 有球 · 命中 conf={conf:.2f}", (25, 115, 60, 220))
                kind = "TP"
            else:
                d.ellipse([qx - 14, qy - 14, qx + 14, qy + 14], outline=(255, 150, 0, 255), width=3)
                d.line([qx - 18, qy, qx + 18, qy], fill=(255, 150, 0, 255), width=2)
                d.line([qx, qy - 18, qx, qy + 18], fill=(255, 150, 0, 255), width=2)
                badge(d, (8, 6), f"GT 有球 · 错位 {dist:.0f}px conf={conf:.2f}", (200, 110, 0, 230))
                kind = "FP_ball"
    return kind


def header_bar(clip, n, n_empty):
    bar = Image.new("RGB", (SW * 2, TOP), (18, 18, 22))
    d = ImageDraw.Draw(bar)
    d.text((10, 6), "旧权重（微调 best.pt）", font=F_TITLE, fill=(255, 180, 180))
    d.text((SW + 10, 6), "新权重（难例重训 best_hard.pt）", font=F_TITLE, fill=(180, 235, 180))
    d.line([SW, 0, SW, TOP], fill=(90, 90, 90), width=1)
    return bar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", action="append", required=True)
    ap.add_argument("--fps-out", type=int, default=FPS_OUT)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for clip in args.clip:
        # 输入视频：.avi 或 .mp4
        vpath = None
        for ext in (".avi", ".mp4"):
            p = INPUT_DIR / f"{clip}{ext}"
            if p.exists():
                vpath = p
                break
        assert vpath is not None, clip
        cap = cv2.VideoCapture(str(vpath))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
        n = len(frames)

        gt = load_gt(clip, n)
        preds = {"old": load_raw("old", clip), "new": load_raw("new", clip)}
        empty_frames = [t for t in range(1, n + 1) if not gt[t]]
        stats = {k: {"fp": 0, "tn": 0} for k in ("old", "new")}
        # 每帧类型
        kinds = {"old": {}, "new": {}}
        for tag in ("old", "new"):
            for t in range(1, n + 1):
                p = preds[tag].get(t)
                if gt[t]:
                    if p is None:
                        kinds[tag][t] = "FN"
                    else:
                        dist = math.hypot(p[0] - gt[t][0][0], p[1] - gt[t][0][1])
                        kinds[tag][t] = "TP" if dist <= RAD else "FP_ball"
                else:
                    kinds[tag][t] = "FP_empty" if p is not None else "TN"
                    stats[tag]["fp" if p is not None else "tn"] += 1

        out_mp4 = OUT_DIR / f"{clip}_emptyFP_old_vs_new.mp4"
        out_webm = OUT_DIR / f"{clip}_emptyFP_old_vs_new.webm"
        vw4 = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), args.fps_out, (SW * 2, SH + TOP))
        vwv = cv2.VideoWriter(str(out_webm), cv2.VideoWriter_fourcc(*"VP80"), args.fps_out, (SW * 2, SH + TOP))
        assert vw4.isOpened() and vwv.isOpened()

        hdr = np.array(header_bar(clip, n, len(empty_frames)))[:, :, ::-1]  # RGB->BGR
        cum = {"old": 0, "new": 0}
        # 关键帧预选：1 个有球帧 + 旧误检新正确 + 新旧都误检
        picks = []
        if empty_frames:
            for t in range(1, n + 1):
                if gt[t]:
                    picks.append(t)
                    break
        diff_ok = [t for t in empty_frames if kinds["old"][t] == "FP_empty" and kinds["new"][t] == "TN"]
        both_fp = [t for t in empty_frames if kinds["old"][t] == "FP_empty" and kinds["new"][t] == "FP_empty"]
        for lst in (both_fp, diff_ok):
            if lst:
                picks.append(lst[len(lst) // 2])
            if len(lst) > 1 and len(picks) < 5:
                picks.append(lst[-1])
        picks = sorted(set(picks))[:5]
        key_tiles = {}
        for idx, fr in enumerate(frames):
            t = idx + 1
            small = cv2.resize(fr, (SW, SH), interpolation=cv2.INTER_AREA)
            sides = []
            for tag in ("old", "new"):
                img = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
                if t in preds[tag] and kinds[tag][t] == "FP_empty":
                    cum[tag] += 1
                draw_side(img, tag, t, n, gt[t], preds[tag].get(t), cum[tag], 0, 0)
                # 底部状态条：本侧累计空帧误检
                d = ImageDraw.Draw(img, "RGBA")
                if not gt[t]:
                    d.rectangle([0, SH - 58, SW, SH - 34], fill=(0, 0, 0, 140))
                    txt = (f"空帧误检累计 {cum[tag]}  (已过空帧 {sum(1 for q in range(1, t + 1) if not gt[q])}/{len(empty_frames)})")
                    d.text((8, SH - 57), txt, font=F_TINY, fill=(255, 210, 210) if tag == "old" else (210, 255, 215))
                sides.append(np.array(img)[:, :, ::-1])
            canvas = np.vstack([hdr, np.hstack(sides)])
            vw4.write(canvas)
            vwv.write(canvas)
            if t in picks:
                key_tiles[t] = canvas.copy()

        # 末尾统计卡(1.6s)
        total = int(round(1.6 * args.fps_out))
        card = Image.new("RGB", (SW * 2, SH + TOP), (16, 16, 20))
        dc = ImageDraw.Draw(card)
        dc.text((20, 40), f"{clip} · 共 {n} 帧，其中空标签帧(GT 无球) {len(empty_frames)} 帧", font=F_BIG, fill=(255, 255, 255))
        e0 = empty_frames[0] if empty_frames else 0
        e1 = empty_frames[-1] if empty_frames else 0
        dc.text((20, 95), f"空标签帧区间：第 {e0}–{e1} 帧（逐帧标注为空文件）", font=F_STAT, fill=(190, 190, 190))
        for i, (tag, label, col) in enumerate([("old", "旧权重（微调 best.pt）", (255, 150, 150)),
                                               ("new", "新权重（难例重训 best_hard.pt）", (150, 240, 170))]):
            s = stats[tag]
            fp, tn = s["fp"], s["tn"]
            y0 = 170 + i * 140
            dc.text((20, y0), label, font=F_STAT, fill=col)
            dc.text((20, y0 + 36), f"空帧误检: {fp} / {fp + tn}   ({fp / max(fp + tn, 1) * 100:.1f}%)   正确未检出: {tn}", font=F_BIG, fill=(255, 255, 255))
        card_np = np.array(card)[:, :, ::-1]
        for _ in range(total):
            vw4.write(card_np)
            vwv.write(card_np)
        vw4.release()
        vwv.release()

        # 关键帧拼图
        tiles = [key_tiles[t] for t in picks if t in key_tiles]
        if tiles:
            grid = np.vstack(tiles)
            sc = min(1.0, 1500 / grid.shape[1])
            if sc < 1:
                grid = cv2.resize(grid, (int(grid.shape[1] * sc), int(grid.shape[0] * sc)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(OUT_DIR / f"{clip}_keyframes.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
        else:
            picks = []

        info = {"clip": clip, "frames": n, "fps_src": round(fps, 2), "fps_out": args.fps_out,
                "empty_frames": len(empty_frames), "empty_range": [e0, e1],
                "old": stats["old"], "new": stats["new"], "keyframes": picks,
                "mp4": str(out_mp4), "webm": str(out_webm)}
        (OUT_DIR / f"{clip}_summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(info, ensure_ascii=False))
        # 抽几帧到 png 用于人工核对
        for t in picks:
            if t in key_tiles:
                cv2.imwrite(str(OUT_DIR / f"{clip}_f{t:04d}.png"), key_tiles[t])


if __name__ == "__main__":
    main()
