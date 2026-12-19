# -*- coding: utf-8 -*-
"""难例重训第 2 轮（重平衡，找回暗背景小球召回）：
起点：第 1 轮难例模型 hardmine/runs/badminton_hard_1117/weights/best.pt
数据：dataset_11.17_hard2（难负 2 份、难正 3 份：把「暗球/漏检」难正样本权重加倍回来）
参数：SGD lr0=0.0005, epochs=10, batch=16；增强回调 hsv_v=0.5, hsv_s=0.75, scale=0.55（比第 1 轮温和）
"""
import os
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(r"D:\AI-Projects\yolo")
START = ROOT / "hardmine" / "runs" / "badminton_hard_1117" / "weights" / "best.pt"
DATA2 = ROOT / "dataset_11.17_hard2" / "data_11.17_hard2.yaml"
DATA_ORIG = ROOT / "train_run" / "data_11.17.yaml"


def main():
    epochs = int(os.environ.get("EPOCHS", "10"))
    run = "badminton_hard2_1117"
    model = YOLO(str(START))
    model.train(
        data=str(DATA2), imgsz=640, epochs=epochs, batch=16, workers=4, device=0,
        amp=True, cache=False, project=str(ROOT / "hardmine" / "runs"), name=run, exist_ok=False,
        pretrained=True, optimizer="SGD", lr0=0.0005, lrf=0.01, momentum=0.937, weight_decay=0.0005,
        warmup_epochs=0.5, cos_lr=False, patience=epochs, verbose=True, plots=True, seed=0,
        hsv_h=0.02, hsv_s=0.75, hsv_v=0.5, degrees=0.0, translate=0.1, scale=0.55, shear=0.0,
        perspective=0.0, fliplr=0.5, flipud=0.0, mosaic=1.0, mixup=0.0, erasing=0.4, close_mosaic=3,
    )
    for tag in ("best", "last"):
        p = ROOT / "hardmine" / "runs" / run / "weights" / f"{tag}.pt"
        if p.exists():
            m = YOLO(str(p)).val(data=str(DATA_ORIG), imgsz=640, batch=16, device=0, plots=False, verbose=False)
            print(f"[{tag}] mAP50={m.box.map50:.4f} mAP50-95={m.box.map:.4f} P={m.box.mp:.4f} R={m.box.mr:.4f}")


if __name__ == "__main__":
    main()
