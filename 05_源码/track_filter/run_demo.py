# -*- coding: utf-8 -*-
"""
羽毛球 YOLO 检测演示（只跑 YOLO 这一路，不接 TrackNet）
逻辑对齐原项目 FreeTrack/road/yolo.py：
  - conf=0.20 才输出框；iou=0.6 做 NMS；只保留类别 0 (badminton)
  - 置信度 >= 0.60 记为 YOLO_STRONG（绿），0.20~0.60 记为 YOLO_WEAK（橙）
  - 原图一个框都没有时，才触发 SAHI：整图切 2x2（20% 重叠）各跑一次，
    框映射回原图，合并做 NMS(IoU=0.30)，再选最高分框
输入：一段视频；输出：带框/中心点/置信度的 mp4 + 逐帧结果 csv + 汇总
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


# ---------- 工具函数（和原项目 _box_iou / _nms_boxes 一致） ----------
def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (area_a + area_b - inter + 1e-6)


def nms_boxes(boxes, iou_thr):
    boxes = sorted(boxes, key=lambda b: b["conf"], reverse=True)
    keep = []
    while boxes:
        cur = boxes.pop(0)
        keep.append(cur)
        boxes = [b for b in boxes if box_iou(cur["xyxy"], b["xyxy"]) < iou_thr]
    return keep


def make_slices(img, rows=2, cols=2, overlap=0.20):
    """整图切成 rows x cols，每片向相邻方向多取 overlap 比例的重叠，返回 (crop, x0, y0, x1, y1)"""
    h, w = img.shape[:2]
    th, tw = int(np.ceil(h / rows)), int(np.ceil(w / cols))
    oh, ow = int(th * overlap), int(tw * overlap)
    out = []
    for r in range(rows):
        for c in range(cols):
            y0 = max(0, r * th - (oh if r > 0 else 0))
            x0 = max(0, c * tw - (ow if c > 0 else 0))
            y1 = min(h, (r + 1) * th + (oh if r < rows - 1 else 0))
            x1 = min(w, (c + 1) * tw + (ow if c < cols - 1 else 0))
            out.append((img[y0:y1, x0:x1], x0, y0, x1, y1))
    return out


class Detector:
    def __init__(self, weights, conf=0.20, iou=0.60, class_conf=0.60, imgsz=640, device=0):
        self.model = YOLO(str(weights))
        self.conf, self.iou, self.class_conf = conf, iou, class_conf
        self.imgsz, self.device = imgsz, device
        self.n_pred = 0  # 预测次数（含切片）

    def raw_boxes(self, img):
        """跑一次 YOLO，返回 [{xyxy, conf}]，坐标是传入 img 的像素坐标"""
        res = self.model.predict(img, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                                 classes=[0], device=self.device, verbose=False)
        self.n_pred += 1
        b = res[0].boxes
        if b is None or len(b) == 0:
            return []
        out = []
        for cls_id, conf, xyxy in zip(b.cls.cpu().numpy(), b.conf.cpu().numpy(), b.xyxy.cpu().numpy()):
            if int(cls_id) != 0:
                continue
            out.append({"xyxy": [float(v) for v in xyxy], "conf": float(conf)})
        return out

    def detect(self, frame):
        """返回 (candidate or None)。candidate = {xyxy, conf, cx, cy, source}"""
        h, w = frame.shape[:2]
        base = self.raw_boxes(frame)

        use_sahi = False
        boxes = base
        if not base:
            # 原图没框 → 触发 SAHI 四切片
            use_sahi = True
            all_boxes = []
            for crop, x0, y0, x1, y1 in make_slices(frame):
                for b in self.raw_boxes(crop):
                    bx = b["xyxy"]
                    all_boxes.append({"xyxy": [bx[0] + x0, bx[1] + y0, bx[2] + x0, bx[3] + y0], "conf": b["conf"]})
            boxes = nms_boxes(all_boxes, 0.30)
            if not boxes:
                return None, use_sahi

        best = max(boxes, key=lambda b: b["conf"])
        x1, y1, x2, y2 = best["xyxy"]
        cx = int(max(0, min((x1 + x2) / 2, w - 1)))
        cy = int(max(0, min((y1 + y2) / 2, h - 1)))
        strong = best["conf"] >= self.class_conf
        source = "YOLO_STRONG" if strong else "YOLO_WEAK"
        if use_sahi:
            source += "_SAHI"
        return {"xyxy": [x1, y1, x2, y2], "conf": best["conf"], "cx": cx, "cy": cy, "source": source}, use_sahi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--tag", default="YOLO")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--iou", type=float, default=0.60)
    ap.add_argument("--class-conf", type=float, default=0.60)
    ap.add_argument("--device", default="0")
    ap.add_argument("--keyframes", default="", help="逗号分隔的帧号，保存标注 PNG")
    args = ap.parse_args()

    out_video = Path(args.output)
    out_video.parent.mkdir(parents=True, exist_ok=True)
    csv_path = out_video.with_suffix(".csv")
    det = Detector(args.weights, args.conf, args.iou, args.class_conf, args.imgsz, args.device)

    cap = cv2.VideoCapture(args.input)
    assert cap.isOpened(), f"打不开视频 {args.input}"
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    assert writer.isOpened(), "VideoWriter 打不开"

    keyframes = {int(x) for x in args.keyframes.split(",") if x.strip()}
    green, orange, white, black = (0, 255, 0), (0, 140, 255), (255, 255, 255), (0, 0, 0)

    rows = []
    n_frame = n_hit = n_strong = n_weak = n_sahi_trig = n_sahi_hit = 0
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n_frame += 1
        cand, sahi = det.detect(frame)
        if sahi:
            n_sahi_trig += 1
        if cand:
            n_hit += 1
            if "STRONG" in cand["source"]:
                n_strong += 1
            else:
                n_weak += 1
            if sahi:
                n_sahi_hit += 1
            x1, y1, x2, y2 = [int(round(v)) for v in cand["xyxy"]]
            color = green if "STRONG" in cand["source"] else orange
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, (cand["cx"], cand["cy"]), 5, color, -1)
            cv2.circle(frame, (cand["cx"], cand["cy"]), 8, white, 1)
            label = f'{cand["conf"]:.2f} ' + ("S" if "STRONG" in cand["source"] else "W")
            if sahi:
                label += " SAHI"
            # 文字加黑底，避免在亮背景上看不清
            ty = max(18, y1 - 8)
            (tw_, th_), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (x1, ty - th_ - 4), (x1 + tw_ + 4, ty + 2), black, -1)
            cv2.putText(frame, label, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
            rows.append([n_frame, cand["cx"], cand["cy"], round(cand["conf"], 4), cand["source"]])
        else:
            rows.append([n_frame, -1, -1, "", "MISS"])

        if n_frame in keyframes:
            cv2.imwrite(str(out_video.with_name(f"{out_video.stem}_frame{n_frame:04d}.png")), frame)

        # HUD：左上角半透明条
        cv2.rectangle(frame, (0, 0), (430, 40), black, -1)
        hud = f"{args.tag} | Frame {n_frame}/{total} | hit {n_hit}"
        cv2.putText(frame, hud, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, white, 2, cv2.LINE_AA)
        writer.write(frame)
        if n_frame % 100 == 0:
            print(f"  ... {n_frame}/{total} 帧，命中 {n_hit}", flush=True)

    cap.release()
    writer.release()
    dt = time.time() - t0

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "cx", "cy", "conf", "source"])
        wr.writerows(rows)

    summary = {
        "tag": args.tag, "weights": str(args.weights), "input": str(args.input), "output": str(out_video),
        "video": {"width": W, "height": H, "fps": round(float(fps), 2), "frames": n_frame},
        "params": {"imgsz": args.imgsz, "conf": args.conf, "iou": args.iou, "class_conf": args.class_conf},
        "result": {
            "frames_with_detection": n_hit, "hit_rate": round(n_hit / max(n_frame, 1), 4),
            "strong": n_strong, "weak": n_weak, "miss": n_frame - n_hit,
            "sahi_triggered_frames": n_sahi_trig, "sahi_recovered_frames": n_sahi_hit,
            "mean_conf": round(float(np.mean([r[3] for r in rows if r[3] != ""])) if n_hit else 0, 4),
            "max_conf": round(float(max([r[3] for r in rows if r[3] != ""])) if n_hit else 0, 4),
        },
        "elapsed_sec": round(dt, 1), "fps_effective": round(n_frame / dt, 1), "predict_calls": det.n_pred,
    }
    with open(out_video.with_suffix(".summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n===== 汇总 =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
