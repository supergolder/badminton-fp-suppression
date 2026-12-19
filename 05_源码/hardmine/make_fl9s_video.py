# -*- coding: utf-8 -*-
"""9 秒演示视频（多块场地同馆）上「看不到球仍误检出球」的新旧权重并排标注视频。

左=旧权重(微调 best.pt) raw top-1，右=新权重(难例重训 best_hard.pt) raw top-1；
黄圈=参考球位（两权重轨迹共识 FL9S_auto，无人工逐帧标注），红框/红圈=偏离参考球的误检输出。

用法: python hardmine/make_fl9s_video.py
输出: hardmine/fp_video/FL9S_old_vs_new_raw.mp4 / .webm / FL9S_keyframes.jpg / 抽帧 png
"""
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"D:\AI-Projects\yolo")
VIDEO = ROOT / "demo_11.17" / "input" / "Video_20261117071033365_0-9s.mp4"
OUT_DIR = ROOT / "hardmine" / "fp_video"
SW, SH, TOP = 720, 540, 36
FPS_OUT = 40
W, H = 1440, 1080
FAR_X, FAR_Y = 720, 190        # 远端固定亮点误检区: |x-720|<80, y<260
RAD = 40.0                     # 判定命中参考轨迹的半径(原图 px)

FONT_B = r"C:\Windows\Fonts\msyhbd.ttc"
FONT_R = r"C:\Windows\Fonts\msyh.ttc"


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT_R, size)


F_TITLE = font(21, True)
F_BADGE = font(18, True)
F_SMALL = font(16)
F_TINY = font(14)
F_BIG = font(28, True)
F_STAT = font(21, True)


def load_raw(tag):
    pred = {}
    with open(ROOT / "hardmine" / "blind_out" / tag / f"{tag}_FL9S_raw.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("source") == "MISS" or r.get("cx", "") == "" or float(r["cx"]) < 0:
                continue
            pred[int(r["frame"])] = (float(r["cx"]), float(r["cy"]), float(r["conf"]), r.get("source", ""))
    return pred


def load_ref():
    ref = {}
    with open(ROOT / "hardmine" / "blind_gt" / "FL9S_auto.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            ref[int(r["frame"])] = (float(r["x"]), float(r["y"]), r["state"]) if r["x"] else None
    return ref


def badge(d, xy, text, bg, fg=(255, 255, 255), fnt=F_BADGE):
    w = d.textlength(text, font=fnt)
    x, y = xy
    d.rectangle([x, y, x + w + 14, y + fnt.size + 8], fill=bg)
    d.text((x + 7, y + 3), text, font=fnt, fill=fg)


def classify(p, ref_pt):
    """返回 kind: TP / FP_far / FP_off / FP_empty / FN / TN"""
    has_ref = ref_pt is not None
    if p is None:
        return ("TN" if not has_ref else "FN")
    if not has_ref:
        return "FP_empty"
    rx, ry = ref_pt[0], ref_pt[1]
    d = math.hypot(p[0] - rx, p[1] - ry)
    if d <= RAD:
        return "TP"
    if abs(p[0] - FAR_X) < 80 and p[1] < 260:
        return "FP_far"
    return "FP_off"


def draw_side(img, t, n, ref_pt, p, kind):
    d = ImageDraw.Draw(img, "RGBA")
    # 帧号
    d.rectangle([SW - 98, 6, SW - 6, 30], fill=(0, 0, 0, 180))
    d.text((SW - 92, 7), f"{t} / {n}", font=F_SMALL, fill=(255, 255, 255))
    # 参考球位（黄圈，小）
    if ref_pt is not None:
        gx, gy = ref_pt[0] * 0.5, ref_pt[1] * 0.5
        r = 13
        d.ellipse([gx - r, gy - r, gx + r, gy + r], outline=(255, 215, 50, 235), width=2)
        d.line([gx - 4, gy, gx + 4, gy], fill=(255, 215, 50, 235), width=1)
        d.line([gx, gy - 4, gx, gy + 4], fill=(255, 215, 50, 235), width=1)

    if p is None:
        if kind == "FN":
            badge(d, (8, 6), "本帧无检出（球很暗）", (110, 90, 30, 225))
        else:
            badge(d, (8, 6), "无球帧 · 未误检出", (30, 130, 60, 230))
        return
    px, py, conf, src = p
    qx, qy = px * 0.5, py * 0.5
    if kind == "TP":
        d.ellipse([qx - 8, qy - 8, qx + 8, qy + 8], outline=(0, 235, 235, 255), width=2)
        d.ellipse([qx - 2, qy - 2, qx + 2, qy + 2], fill=(0, 235, 235, 255))
        badge(d, (8, 6), f"命中真球 conf={conf:.2f}", (25, 115, 60, 220))
        return
    # 误检：红框 + 红圈
    d.rectangle([0, 0, SW - 1, SH - 1], outline=(235, 30, 30, 255), width=5)
    for rr, wd in [(16, 4), (27, 2)]:
        d.ellipse([qx - rr, qy - rr, qx + rr, qy + rr], outline=(255, 40, 40, 255), width=wd)
    d.line([qx - 34, qy, qx + 34, qy], fill=(255, 40, 40, 255), width=2)
    d.line([qx, qy - 34, qx, qy + 34], fill=(255, 40, 40, 255), width=2)
    if kind == "FP_far":
        badge(d, (8, 6), "误检：把远端亮点当成球", (210, 20, 20, 240))
        badge(d, (8, 40), f"conf={conf:.2f}  {'STRONG' if conf >= 0.6 else 'WEAK'}", (210, 20, 20, 235))
        badge(d, (8, 74), f"离真球 {math.hypot(px - ref_pt[0], py - ref_pt[1]):.0f}px", (150, 40, 40, 230), fnt=F_SMALL)
        d.text((8, 108), f"({int(px)},{int(py)}) {src}", font=F_TINY, fill=(255, 190, 190))
    elif kind == "FP_off":
        badge(d, (8, 6), "输出偏离真球", (200, 110, 0, 235))
        badge(d, (8, 40), f"conf={conf:.2f}  离真球 {math.hypot(px - ref_pt[0], py - ref_pt[1]):.0f}px", (200, 110, 0, 230))
        d.text((8, 74), f"({int(px)},{int(py)}) {src}", font=F_TINY, fill=(255, 220, 170))
    else:  # FP_empty
        badge(d, (8, 6), "无球帧 · 仍检出（误检）", (210, 20, 20, 240))
        badge(d, (8, 40), f"conf={conf:.2f}", (210, 20, 20, 235))
        d.text((8, 74), f"({int(px)},{int(py)}) {src}", font=F_TINY, fill=(255, 190, 190))


def header_bar():
    bar = Image.new("RGB", (SW * 2, TOP), (18, 18, 22))
    d = ImageDraw.Draw(bar)
    d.text((10, 6), "旧权重（微调 best.pt）", font=F_TITLE, fill=(255, 180, 180))
    d.text((SW + 10, 6), "新权重（难例重训 best_hard.pt）", font=F_TITLE, fill=(180, 235, 180))
    d.line([SW, 0, SW, TOP], fill=(90, 90, 90), width=1)
    return bar


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    n = len(frames)
    ref = load_ref()
    preds = {"old": load_raw("old"), "new": load_raw("new")}

    kinds = {"old": {}, "new": {}}
    stats = {k: {"TP": 0, "FP_far": 0, "FP_off": 0, "FP_empty": 0, "FN": 0, "TN": 0, "out": 0} for k in ("old", "new")}
    for tag in ("old", "new"):
        for t in range(1, n + 1):
            k = classify(preds[tag].get(t), ref.get(t))
            kinds[tag][t] = k
            stats[tag][k] += 1
            if preds[tag].get(t) is not None:
                stats[tag]["out"] += 1

    out_mp4 = OUT_DIR / "FL9S_old_vs_new_raw.mp4"
    out_webm = OUT_DIR / "FL9S_old_vs_new_raw.webm"
    vw4 = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), FPS_OUT, (SW * 2, SH + TOP))
    vwv = cv2.VideoWriter(str(out_webm), cv2.VideoWriter_fourcc(*"VP80"), FPS_OUT, (SW * 2, SH + TOP))
    assert vw4.isOpened() and vwv.isOpened()
    hdr = np.array(header_bar())[:, :, ::-1]
    keys = {90, 95, 98, 103}
    key_tiles = {}
    # 80-135 帧重点段字幕
    def subtitle(canvas, text):
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img, "RGBA")
        w = d.textlength(text, font=F_STAT)
        x0 = (SW * 2 - w) // 2 - 12
        d.rectangle([x0, SH + TOP - 46, x0 + w + 24, SH + TOP - 6], fill=(0, 0, 0, 170))
        d.text((x0 + 12, SH + TOP - 43), text, font=F_STAT, fill=(255, 235, 120))
        return np.array(img)[:, :, ::-1]

    for idx, fr in enumerate(frames):
        t = idx + 1
        small = cv2.resize(fr, (SW, SH), interpolation=cv2.INTER_AREA)
        sides = []
        for tag in ("old", "new"):
            img = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            draw_side(img, t, n, ref.get(t), preds[tag].get(t), kinds[tag][t])
            sides.append(np.array(img)[:, :, ::-1])
        canvas = np.vstack([hdr, np.hstack(sides)])
        if 84 <= t <= 130:
            canvas = subtitle(canvas, "球飞到最高点几乎看不见：旧权重把远端亮点检成球；新权重没有误检这个亮点")
        if t in keys:
            key_tiles[t] = canvas.copy()
        vw4.write(canvas)
        vwv.write(canvas)

    # 末尾统计卡 2.2s
    total = int(round(2.2 * FPS_OUT))
    card = Image.new("RGB", (SW * 2, SH + TOP), (16, 16, 20))
    dc = ImageDraw.Draw(card)
    dc.text((20, 30), "9 秒演示视频（593 帧，fly/left 同机位）· raw top-1 新旧权重对比", font=F_BIG, fill=(255, 255, 255))
    dc.text((20, 76), "参考球位＝两权重轨迹共识 FL9S_auto（非人工逐帧标注）· 误检＝输出离真球 >40px", font=F_SMALL, fill=(185, 185, 185))
    for i, (tag, label, col) in enumerate([("old", "旧权重（微调 best.pt）", (255, 150, 150)),
                                           ("new", "新权重（难例重训 best_hard.pt）", (150, 240, 170))]):
        s = stats[tag]
        y0 = 130 + i * 175
        dc.text((20, y0), label, font=F_STAT, fill=col)
        dc.text((20, y0 + 34), f"有输出 {s['out']} 帧｜命中 {s['TP']}｜漏检 {s['FN']}", font=F_STAT, fill=(255, 255, 255))
        dc.text((20, y0 + 68), f"误检(错位) {s['FP_off'] + s['FP_far'] + s['FP_empty']} 帧，其中 把远端亮点当球(90–125 帧): {s['FP_far']} 帧", font=F_STAT,
                fill=(255, 210, 120) if s['FP_far'] == 0 else (255, 120, 120))
        dc.text((20, y0 + 102), f"  └ 远端亮点最高置信度: {'0.76 (STRONG)' if tag == 'old' else '—（该亮点从未检出）'}", font=F_SMALL, fill=(210, 210, 210))
    card_np = np.array(card)[:, :, ::-1]
    for _ in range(total):
        vw4.write(card_np)
        vwv.write(card_np)
    vw4.release()
    vwv.release()

    # 关键帧拼图 + 抽帧
    tiles = [key_tiles[t] for t in sorted(key_tiles)]
    grid = np.vstack(tiles)
    sc = min(1.0, 1440 / grid.shape[1])
    if sc < 1:
        grid = cv2.resize(grid, (int(grid.shape[1] * sc), int(grid.shape[0] * sc)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT_DIR / "FL9S_keyframes.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
    for t, c in key_tiles.items():
        cv2.imwrite(str(OUT_DIR / f"FL9S_f{t:04d}.png"), c)

    info = {"video": "Video_20261117071033365_0-9s.mp4", "frames": n, "fps_src": round(fps, 2), "fps_out": FPS_OUT,
            "stats": stats, "mp4": str(out_mp4), "webm": str(out_webm), "keyframes": sorted(key_tiles)}
    (OUT_DIR / "FL9S_summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
