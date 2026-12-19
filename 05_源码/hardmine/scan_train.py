# -*- coding: utf-8 -*-
"""用现有 output/best.pt 扫描训练集全部 5987 帧，挖掘难例：
  - 空标签帧却检出框（FP_empty）          -> 难负样本
  - 有标签但 base 漏检/错位、靠 SAHI 才找到 -> 难正样本
  - 有标签且 base 正确                      -> 普通正样本
检测逻辑与原项目一致：base(conf=0.2,iou=0.6) 有框用 base，否则 2x2 SAHI(NMS IoU=0.3)。
输出：hardmine/scan_train.csv + hardmine/scan_summary.json
"""
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(r"D:\AI-Projects\yolo")
sys.path.insert(0, str(ROOT / "track_filter"))
from run_demo import Detector, make_slices, nms_boxes  # noqa: E402

OUT_DIR = ROOT / "hardmine"
OUT_DIR.mkdir(exist_ok=True)
DATA = ROOT / "dataset_11.17"
WEIGHTS = ROOT / "output" / "best.pt"
W, H = 1440, 1080


def load_gt(label_path):
    boxes = []
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) >= 5:
                boxes.append((float(p[1]) * W, float(p[2]) * H))
    return boxes


def main():
    t0 = time.time()
    img_dir = DATA / "images" / "train"
    lbl_dir = DATA / "labels" / "train"
    imgs = sorted(img_dir.glob("*.png"))
    names = [p.name for p in imgs]
    print(f"[scan] {len(imgs)} images", flush=True)

    model = YOLO(str(WEIGHTS))

    # 1) base 全量预测（batch）；记录每个框中心和 conf
    base_res = {}
    B = 32
    for i in range(0, len(imgs), B):
        batch = [str(p) for p in imgs[i:i + B]]
        res = model.predict(batch, conf=0.20, iou=0.60, imgsz=640, classes=[0],
                            device=0, verbose=False)
        for p, r in zip(imgs[i:i + B], res):
            boxes = []
            b = r.boxes
            if b is not None and len(b):
                xyxy = b.xyxy.cpu().numpy()
                conf = b.conf.cpu().numpy()
                for (x1, y1, x2, y2), c in zip(xyxy, conf):
                    boxes.append((float((x1 + x2) / 2), float((y1 + y2) / 2), float(c)))
            base_res[p.name] = boxes
        if (i // B) % 5 == 0:
            print(f"  base {min(i + B, len(imgs))}/{len(imgs)}  {time.time() - t0:.0f}s", flush=True)

    # 2) base 没框的帧，按原项目触发 SAHI 2x2 切片
    det = Detector(str(WEIGHTS), conf=0.20, iou=0.60, class_conf=0.60, imgsz=640, device=0)
    sahi_res = {}
    need = [p for p in imgs if not base_res[p.name]]
    print(f"[scan] base-empty frames needing SAHI: {len(need)}", flush=True)
    for k, p in enumerate(need):
        img = cv2.imread(str(p))
        all_boxes = []
        for crop, x0, y0, x1, y1 in make_slices(img):
            for b in det.raw_boxes(crop):
                bx = b["xyxy"]
                all_boxes.append({"xyxy": [bx[0] + x0, bx[1] + y0, bx[2] + x0, bx[3] + y0], "conf": b["conf"]})
        boxes = nms_boxes(all_boxes, 0.30)
        sahi_res[p.name] = [((b["xyxy"][0] + b["xyxy"][2]) / 2, (b["xyxy"][1] + b["xyxy"][3]) / 2, b["conf"]) for b in boxes]
        if k % 100 == 0:
            print(f"  sahi {k}/{len(need)}  {time.time() - t0:.0f}s", flush=True)

    # 3) 汇总
    rows = []
    stat = defaultdict(lambda: defaultdict(int))
    for p in imgs:
        name = p.name
        clip = name.split("_")[0]
        gt = load_gt(lbl_dir / (p.stem + ".txt"))
        has_gt = len(gt) > 0
        base = base_res[name]
        sahi = sahi_res.get(name, [])
        det_boxes = base if base else sahi
        det_src = "base" if base else ("sahi" if sahi else "none")

        # 与 GT 最近距离
        def min_dist(boxes):
            if not has_gt or not boxes:
                return None
            return min(((bx - gt[0][0]) ** 2 + (by - gt[0][1]) ** 2) ** 0.5 for bx, by, _ in boxes)

        base_top = max(base, key=lambda b: b[2]) if base else None
        det_top = max(det_boxes, key=lambda b: b[2]) if det_boxes else None

        if not has_gt:
            # 空帧：有任何候选就是 FP
            if det_top is not None:
                kind = "FP_empty"
            else:
                kind = "TN"
        else:
            if det_top is None:
                kind = "FN_all"
            else:
                d = ((det_top[0] - gt[0][0]) ** 2 + (det_top[1] - gt[0][1]) ** 2) ** 0.5
                if d > 25:
                    kind = "FP_mis"
                elif det_src == "sahi":
                    kind = "TP_sahi_only"   # base 漏检，SAHI 救回：难正样本
                elif det_top[2] < 0.50:
                    kind = "TP_weak"         # base 低分命中：难正样本
                else:
                    kind = "TP_base"
        stat[clip][kind] += 1
        stat["_ALL"][kind] += 1
        rows.append({
            "image": name, "clip": clip, "has_gt": int(has_gt),
            "gt_x": round(gt[0][0], 1) if has_gt else "", "gt_y": round(gt[0][1], 1) if has_gt else "",
            "base_n": len(base), "base_top_conf": round(base_top[2], 4) if base_top else "",
            "base_dist_to_gt": round(min_dist(base), 1) if min_dist(base) is not None else "",
            "sahi_n": len(sahi), "sahi_top_conf": round(max(sahi, key=lambda b: b[2])[2], 4) if sahi else "",
            "sahi_dist_to_gt": round(min_dist(sahi), 1) if min_dist(sahi) is not None else "",
            "det_src": det_src, "det_x": round(det_top[0], 1) if det_top else "",
            "det_y": round(det_top[1], 1) if det_top else "",
            "det_conf": round(det_top[2], 4) if det_top else "",
            "kind": kind,
        })

    with open(OUT_DIR / "scan_train.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    summary = {k: dict(v) for k, v in stat.items()}
    (OUT_DIR / "scan_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
