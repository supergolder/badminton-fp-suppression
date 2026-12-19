# -*- coding: utf-8 -*-
"""
轨迹一致性过滤原型（短窗 + 置信度确认，不做整段抛物线拟合）
输入：原始视频
流程：
  1. 每帧用微调权重 YOLO 跑出【全部候选框】（原图有框用原图框；原图无框才走 SAHI 2x2 切片，和原项目一致）
  2. 短窗轨迹追踪：
     - 用最近 1~2 个已接受点估计速度，外推下一帧应有位置
     - 门限 gate = base + speed 项（球快则放宽），只接受落在门限内的候选
     - 门限内选分数最高（conf - 距离惩罚）的候选；门限外的高分候选 → 记为离群剔除
     - 连续 max_coast 帧找不到才断轨；重新起轨要求 conf >= seed_conf
  3. 段内短缺口（≤ max_coast 帧）用线性插值补上（标黄），跨段不补
  4. 输出过滤后视频（绿=接受，黄=插值补帧，红叉=被剔除的离群点，青线=轨迹尾迹）+ CSV + 对比指标
"""
import argparse
import csv
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_demo import Detector, make_slices, nms_boxes  # noqa: E402

GREEN, YELLOW, RED, CYAN, WHITE, BLACK = (0, 255, 0), (0, 235, 255), (40, 40, 255), (255, 255, 0), (255, 255, 255), (0, 0, 0)


def extract_candidates(det, frame):
    """返回该帧全部候选：[{cx, cy, xyxy, conf, sahi}]，逻辑对齐原项目触发条件"""
    out = []

    def pack(boxes, sahi):
        for b in boxes:
            x1, y1, x2, y2 = b["xyxy"]
            h, w = frame.shape[:2]
            out.append({
                "cx": int(max(0, min((x1 + x2) / 2, w - 1))),
                "cy": int(max(0, min((y1 + y2) / 2, h - 1))),
                "xyxy": [x1, y1, x2, y2],
                "conf": b["conf"],
                "sahi": sahi,
                "source": ("YOLO_STRONG" if b["conf"] >= det.class_conf else "YOLO_WEAK") + ("_SAHI" if sahi else ""),
            })

    base = det.raw_boxes(frame)
    if base:
        pack(base, False)
        return out
    all_boxes = []
    for crop, x0, y0, x1, y1 in make_slices(frame):
        for b in det.raw_boxes(crop):
            bx = b["xyxy"]
            all_boxes.append({"xyxy": [bx[0] + x0, bx[1] + y0, bx[2] + x0, bx[3] + y0], "conf": b["conf"]})
    pack(nms_boxes(all_boxes, 0.30), True)
    return out


class TrackFilter:
    def __init__(self, gate_base=25.0, gate_speed=0.40, gate_extra=0.0,
                 max_coast=5, seed_conf=0.70, min_accept=0.20, first_gate=65.0):
        self.gate_base, self.gate_speed, self.gate_extra = gate_base, gate_speed, gate_extra
        self.max_coast, self.seed_conf, self.min_accept = max_coast, seed_conf, min_accept
        self.first_gate = first_gate  # 刚起轨只有 1 个点、没有速度，第一步给更宽门限
        self.hist = deque(maxlen=3)  # 最近接受点 (t, x, y)
        self.seg_id = 0
        self.miss = 0
        self.active = False
        self.last_xy = None  # 上一次接受的位置（跨段保留，用于约束弱起轨别乱跳）

    def predict(self, t):
        """返回 (px, py, speed_px_per_frame, dt)"""
        if not self.hist:
            return None
        t0, x0, y0 = self.hist[-1]
        dt = t - t0
        if len(self.hist) >= 2:
            t1, x1, y1 = self.hist[-2]
            vx, vy = (x0 - x1) / (t0 - t1), (y0 - y1) / (t0 - t1)
        else:
            vx = vy = 0.0
        return x0 + vx * dt, y0 + vy * dt, (vx * vx + vy * vy) ** 0.5, dt

    def step(self, t, cands, cands_next=None):
        """处理一帧，返回 (status, accepted_cand, rejected_list, extra)"""
        rejected = []
        if not self.active:
            strong = [c for c in cands if c["conf"] >= self.seed_conf]
            weak = []
            if not strong and cands_next:
                # 低分候选：只要下一帧有个互相靠近（<=40px）的同伴，就允许起轨（两帧互证）
                # 并且起轨点不能离上次接受的位置太远（<=150px），防止断轨后乱跳到别的物体上
                for c in cands:
                    if c["conf"] < 0.25:
                        continue
                    if self.last_xy is not None:
                        if ((c["cx"] - self.last_xy[0]) ** 2 + (c["cy"] - self.last_xy[1]) ** 2) ** 0.5 > 150:
                            continue
                    for c2 in cands_next:
                        if c2["conf"] >= 0.25 and ((c["cx"] - c2["cx"]) ** 2 + (c["cy"] - c2["cy"]) ** 2) ** 0.5 <= 40:
                            weak.append(c)
                            break
            pick = strong or weak
            if pick:
                c = max(pick, key=lambda c: c["conf"])
                self.active, self.miss, self.seg_id = True, 0, self.seg_id + 1
                self.hist.clear(); self.hist.append((t, c["cx"], c["cy"]))
                self.last_xy = (c["cx"], c["cy"])
                return "TRACK_SEED" if strong else "TRACK_SEED_WEAK", c, rejected, {"weak_seed": not strong}
            if cands:
                rejected = [max(cands, key=lambda c: c["conf"])]
            return "MISS", None, rejected, {}

        px, py, speed, dt = self.predict(t)
        gate = self.gate_base + self.gate_speed * speed * dt + self.gate_extra * (dt - 1)
        if len(self.hist) < 2:
            gate = max(gate, self.first_gate)
        inside, outside = [], []
        for c in cands:
            d = ((c["cx"] - px) ** 2 + (c["cy"] - py) ** 2) ** 0.5
            if d <= gate and c["conf"] >= self.min_accept:
                inside.append((d, c))
            else:
                outside.append((d, c))
        if inside:
            d, c = max(inside, key=lambda dc: dc[1]["conf"] - 0.004 * dc[0])
            self.hist.append((t, c["cx"], c["cy"]))
            self.last_xy = (c["cx"], c["cy"])
            self.miss = 0
            # 这一帧被门限挡在外面的离群候选，也记下来（画红叉）
            rejected = [c2 for _, c2 in outside if c2["conf"] >= 0.5]
            beat = [d2 for d2, c2 in outside if c2["conf"] > c["conf"] + 0.1]
            return "TRACK", c, rejected, {"pred": (px, py), "gate": gate, "dist": d,
                                          "overruled": len(beat)}
        # 门限内没有候选 → 记为缺帧/滑行
        self.miss += 1
        if cands:
            rejected = [max(cands, key=lambda c: c["conf"])]
        if self.miss > self.max_coast:
            self.active = False
            self.hist.clear()
            return "LOST", None, rejected, {"pred": (px, py), "gate": gate}
        return "COAST", None, rejected, {"pred": (px, py), "gate": gate}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--iou", type=float, default=0.60)
    ap.add_argument("--keyframes", default="")
    ap.add_argument("--gate-base", type=float, default=25.0)
    ap.add_argument("--gate-speed", type=float, default=0.40)
    ap.add_argument("--gate-extra", type=float, default=0.0)
    ap.add_argument("--max-coast", type=int, default=5)
    ap.add_argument("--seed-conf", type=float, default=0.70)
    ap.add_argument("--min-accept", type=float, default=0.20)
    args = ap.parse_args()

    out_video = Path(args.output); out_video.parent.mkdir(parents=True, exist_ok=True)
    keyframes = {int(x) for x in args.keyframes.split(",") if x.strip()}
    det = Detector(args.weights, args.conf, args.iou, 0.60, args.imgsz, "0")
    tf = TrackFilter(args.gate_base, args.gate_speed, args.gate_extra, args.max_coast, args.seed_conf, args.min_accept)

    cap = cv2.VideoCapture(args.input)
    W, H = int(cap.get(3)), int(cap.get(4))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # ---------- 第 1 遍：提取每帧全部候选 + 跟踪（同时记录原始帧用来写视频） ----------
    frames = []          # 原始帧（内存里放不下 593 帧 1080p → 改为只存状态，第二遍重新读视频画）
    cands_all = []
    raw_top1 = {}        # 原版“只取最高分”的结果，用来对比
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cands = extract_candidates(det, frame)
        cands_all.append(cands)
        if cands:
            c = max(cands, key=lambda c: c["conf"])
            raw_top1[len(cands_all)] = c
    cap.release()
    n = len(cands_all)

    # 跟踪（纯离散，不需要图像）
    status, chosen, rejects, info, chosen_seg = {}, {}, {}, {}, {}
    for t in range(1, n + 1):
        st, c, rej, inf = tf.step(t, cands_all[t - 1], cands_all[t] if t < n else None)
        status[t], chosen[t], rejects[t], info[t] = st, c, rej, inf
        chosen_seg[t] = tf.seg_id if c is not None else None

    # 说明：曾尝试"整段/长段几乎静止就判为假轨迹"，但慢球（如贴地滚、顶点悬停）也会被误杀，
    # 且标注约定不一致，已弃用；静止亮点靠起轨阈值(0.70)+弱起轨距离约束(<=150px)拦住。
    static_drop = []

    # 后向确认：新起的轨迹用开头两帧定速度，往前倒推 1~4 帧，把被门限误杀的真球候选捡回来
    back_frames = []
    tails = {}
    for t in range(1, n + 1):
        if chosen[t] is not None:
            tails.setdefault(chosen_seg[t], []).append(t)
    for seg_id, frames in tails.items():
        frames = list(frames)
        extra = 0
        while len(frames) >= 2 and frames[0] > 1 and extra < 4:
            a, b = frames[0], frames[1]
            ca, cb = chosen[a], chosen[b]
            vx, vy = (cb["cx"] - ca["cx"]) / (b - a), (cb["cy"] - ca["cy"]) / (b - a)
            speed = (vx * vx + vy * vy) ** 0.5
            k = a - 1
            px, py = ca["cx"] - vx * (a - k), ca["cy"] - vy * (a - k)
            gate = args.gate_base + args.gate_speed * speed
            cands = [c for c in cands_all[k - 1] if c["conf"] >= 0.40
                     and ((c["cx"] - px) ** 2 + (c["cy"] - py) ** 2) ** 0.5 <= gate]
            if not cands:
                break
            c = min(cands, key=lambda c: ((c["cx"] - px) ** 2 + (c["cy"] - py) ** 2) ** 0.5)
            chosen[k], status[k], chosen_seg[k] = c, "TRACK_BACK", seg_id
            rejects[k], info[k] = [], {"backfill": True}
            frames.insert(0, k)
            back_frames.append(k)
            extra += 1
    back_frames.sort()

    # 段内缺口线性插值（只在同一段内补，跨段/断轨不补）
    interp = {}
    acc_frames = [t for t in range(1, n + 1) if chosen[t] is not None]
    segs, cur = [], []
    for t in acc_frames:
        if cur and (chosen_seg[t] != chosen_seg[cur[-1]] or t - cur[-1] > args.max_coast + 1):
            segs.append(cur); cur = []
        cur.append(t)
    if cur:
        segs.append(cur)
    for seg in segs:
        for a, b in zip(seg, seg[1:]):
            if b - a > 1:
                ca, cb = chosen[a], chosen[b]
                for m in range(a + 1, b):
                    r = (m - a) / (b - a)
                    interp[m] = (int(round(ca["cx"] + (cb["cx"] - ca["cx"]) * r)),
                                 int(round(ca["cy"] + (cb["cy"] - ca["cy"]) * r)))

    # ---------- 指标 ----------
    def count_jumps(series, thr=150):
        """series: {frame: (x, y)}，只比较相邻帧都有的情况"""
        fs = sorted(series)
        c = 0
        for ta, tb in zip(fs, fs[1:]):
            if tb != ta + 1:
                continue
            a, b = series[ta], series[tb]
            if ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 > thr:
                c += 1
        return c
    raw_series = {t: (raw_top1[t]["cx"], raw_top1[t]["cy"]) for t in raw_top1}
    final_series = {}
    for t in range(1, n + 1):
        if chosen[t] is not None:
            final_series[t] = (chosen[t]["cx"], chosen[t]["cy"])
        elif t in interp:
            final_series[t] = interp[t]
    acc_c = sum(1 for t in range(1, n + 1) if chosen[t] is not None)
    interp_n = len(interp)
    rejected_frames = [t for t in range(1, n + 1) if status[t] in ("MISS", "COAST", "LOST") and rejects[t]]
    rej_conf = [max(rejects[t], key=lambda c: c["conf"])["conf"] for t in rejected_frames]
    rejected_hi = [t for t in rejected_frames if max(rejects[t], key=lambda c: c["conf"])["conf"] >= 0.6]
    overruled = [t for t in range(1, n + 1) if info[t].get("overruled")]
    raw_has = len(raw_top1)

    summary = {
        "input": args.input, "weights": args.weights, "frames": n, "fps": round(float(fps), 2),
        "params": {"imgsz": args.imgsz, "conf": args.conf, "iou": args.iou,
                   "gate_base": args.gate_base, "gate_speed": args.gate_speed,
                   "gate_extra": args.gate_extra, "max_coast": args.max_coast, "seed_conf": args.seed_conf},
        "raw_top1": {"frames_with_box": raw_has, "frames_miss": n - raw_has,
                     "jumps_gt_150px": count_jumps(raw_series)},
        "track_filter": {
            "tracked_frames": acc_c, "interpolated_frames": interp_n,
            "final_covered_frames": acc_c + interp_n,
            "final_coverage": round((acc_c + interp_n) / n, 4),
            "frames_with_outlier_rejected": len(rejected_frames),
            "rejected_conf_ge_0.6_frames": len(rejected_hi),
            "rejected_top_conf_mean": round(float(np.mean(rej_conf)), 3) if rej_conf else 0,
            "rejected_top_conf_max": round(float(max(rej_conf)), 3) if rej_conf else 0,
            "frames_outlier_overruled_by_lower_conf_in_gate": len(overruled),
            "frames_recovered_by_backward_confirmation": len(back_frames),
            "frames_dropped_as_static_fake_track": len(static_drop),
            "jumps_gt_150px_final": count_jumps(final_series),
        },
        "overruled_examples": overruled[:10],
        "backfill_examples": back_frames[:20],
        "rejected_hi_examples": [
            {"frame": t, "x": max(rejects[t], key=lambda c: c["conf"])["cx"],
             "y": max(rejects[t], key=lambda c: c["conf"])["cy"],
             "conf": round(max(rejects[t], key=lambda c: c["conf"])["conf"], 3),
             "source": max(rejects[t], key=lambda c: c["conf"])["source"]}
            for t in rejected_hi[:12]],
        "elapsed_extract_sec": round(time.time() - t0, 1),
    }

    # ---------- 写 CSV ----------
    csv_path = out_video.with_suffix(".csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "status", "x", "y", "conf", "source", "rejected_x", "rejected_y", "rejected_conf", "rejected_source"])
        for t in range(1, n + 1):
            if chosen[t] is not None:
                c = chosen[t]
                row = [t, status[t], c["cx"], c["cy"], round(c["conf"], 4), c["source"], "", "", "", ""]
            elif t in interp:
                row = [t, "INTERP", interp[t][0], interp[t][1], "", "INTERP", "", "", "", ""]
            else:
                row = [t, status[t] if status[t] != "COAST" else "MISS", "", "", "", "", "", "", "", ""]
            if rejects[t]:
                rc = max(rejects[t], key=lambda c: c["conf"])
                row[6:] = [rc["cx"], rc["cy"], round(rc["conf"], 4), rc["source"]]
            wr.writerow(row)

    with open(out_video.with_suffix(".summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # ---------- 第 2 遍：画视频 ----------
    cap = cv2.VideoCapture(args.input)
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    trail = deque(maxlen=45)
    t_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t_idx += 1
        # 红叉：被剔除的离群候选
        if rejects[t_idx]:
            for rc in rejects[t_idx]:
                x, y = rc["cx"], rc["cy"]
                cv2.line(frame, (x - 12, y - 12), (x + 12, y + 12), RED, 3)
                cv2.line(frame, (x - 12, y + 12), (x + 12, y - 12), RED, 3)
            rc = max(rejects[t_idx], key=lambda c: c["conf"])
            cv2.putText(frame, f"OUT {rc['conf']:.2f}", (min(rc["cx"] + 16, W - 110), max(20, rc["cy"] - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2, cv2.LINE_AA)
        # 接受的候选 / 插值补帧
        if chosen[t_idx] is not None:
            c = chosen[t_idx]
            x1, y1, x2, y2 = [int(round(v)) for v in c["xyxy"]]
            cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)
            cv2.circle(frame, (c["cx"], c["cy"]), 5, GREEN, -1)
            cv2.circle(frame, (c["cx"], c["cy"]), 9, WHITE, 1)
            trail.append((c["cx"], c["cy"]))
            cv2.putText(frame, f"{c['conf']:.2f}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2, cv2.LINE_AA)
        elif t_idx in interp:
            x, y = interp[t_idx]
            cv2.circle(frame, (x, y), 6, YELLOW, 2)
            cv2.putText(frame, "filled", (x + 10, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, YELLOW, 1, cv2.LINE_AA)
            trail.append((x, y))
        # 轨迹尾迹
        pts = list(trail)
        for a, b in zip(pts, pts[1:]):
            cv2.line(frame, a, b, CYAN, 2)
        # HUD
        cv2.rectangle(frame, (0, 0), (640, 62), BLACK, -1)
        cv2.putText(frame, f"TrackFilter | Frame {t_idx}/{n}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
        cv2.putText(frame, "GREEN=accept  YELLOW=filled  RED X=outlier rejected", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, WHITE, 1, cv2.LINE_AA)
        if t_idx in keyframes:
            cv2.imwrite(str(out_video.with_name(f"{out_video.stem}_frame{t_idx:04d}.png")), frame)
        writer.write(frame)
    cap.release(); writer.release()

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
