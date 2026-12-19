# -*- coding: utf-8 -*-
"""难例增强重训：从 output/best.pt 续训（增量微调）
数据：dataset_11.17_hard（原 train 5987 + 难负样本额外 524 + 难正样本额外 325 = 6836）
参数：SGD, lr0=0.001（上次 0.01 在第 4 轮就达峰，这次降小）, epochs=25, batch=16, imgsz=640
增强：hsv_v 0.4->0.6（高点球变暗）、hsv_s 0.7->0.8、hsv_h 0.015->0.02、scale 0.5->0.6
  （其余 mosaic=1.0 / fliplr=0.5 / erasing=0.4 / close_mosaic=10 默认）
用法：.venv\\Scripts\\python.exe hardmine\\train_hard.py
"""
import os
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(r"D:\AI-Projects\yolo")
START = ROOT / "output" / "best.pt"
DATA_HARD = ROOT / "dataset_11.17_hard" / "data_11.17_hard.yaml"
DATA_ORIG = ROOT / "train_run" / "data_11.17.yaml"


def main():
    epochs = int(os.environ.get("EPOCHS", "25"))
    batch = int(os.environ.get("BATCH", "16"))
    run_name = "badminton_hard_1117"

    model = YOLO(str(START))
    model.train(
        data=str(DATA_HARD),
        imgsz=640,
        epochs=epochs,
        batch=batch,
        workers=4,
        device=0,
        amp=True,
        cache=False,
        project=str(ROOT / "hardmine" / "runs"),
        name=run_name,
        exist_ok=False,
        pretrained=True,
        optimizer="SGD",
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=1.0,
        cos_lr=False,
        patience=epochs,
        verbose=True,
        plots=True,
        seed=0,
        # ---- 数据增强 ----
        hsv_h=0.02,
        hsv_s=0.8,
        hsv_v=0.6,
        degrees=0.0,
        translate=0.1,
        scale=0.6,
        shear=0.0,
        perspective=0.0,
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        mixup=0.0,
        erasing=0.4,
        close_mosaic=10,
    )

    best = ROOT / "hardmine" / "runs" / run_name / "weights" / "best.pt"
    last = ROOT / "hardmine" / "runs" / run_name / "weights" / "last.pt"
    print(f"[INFO] best exists={best.exists()}  last exists={last.exists()}")
    for tag, p in [("best", best), ("last", last)]:
        if not p.exists():
            continue
        metrics = YOLO(str(p)).val(data=str(DATA_ORIG), imgsz=640, batch=batch, device=0, plots=False, verbose=False)
        print(f"\n===== {tag} ({p}) 在原 val 上 =====")
        print(f"mAP50    = {metrics.box.map50:.4f}")
        print(f"mAP50-95 = {metrics.box.map:.4f}")
        print(f"precision= {metrics.box.mp:.4f}")
        print(f"recall   = {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()
