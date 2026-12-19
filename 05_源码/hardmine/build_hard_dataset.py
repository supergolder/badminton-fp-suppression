# -*- coding: utf-8 -*-
"""按 scan_train.csv 的扫描结果构建「难例增强」训练集（不修改原数据集）：
  - FP_empty（空标签帧仍误检，262 帧）      -> 难负样本，额外复制 2 份（共 3 份）
  - TP_weak / TP_sahi_only / FN_all（难正样本，325 帧）-> 额外复制 1 份（共 2 份）
  - 其余帧保持 1 份
图片/标签用硬链接（同盘瞬间完成、不占额外空间）；val 仍指向原 dataset_11.17/images/eval（不泄漏）。
输出：D:/AI-Projects/yolo/dataset_11.17_hard/{images,labels}/train + data_11.17_hard.yaml
"""
import csv
import json
import os
from collections import Counter
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\yolo")
SRC = ROOT / "dataset_11.17"
DST = ROOT / "dataset_11.17_hard"
EXTRA = {
    "FP_empty": 2,          # 额外复制份数
    "TP_weak": 1,
    "TP_sahi_only": 1,
    "FN_all": 1,
}


def link(src: Path, dst: Path):
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        from shutil import copy2
        copy2(src, dst)


def main():
    rows = list(csv.DictReader(open(ROOT / "hardmine" / "scan_train.csv", encoding="utf-8")))
    for sub in ["images/train", "labels/train"]:
        (DST / sub).mkdir(parents=True, exist_ok=True)

    added = Counter()
    total = Counter()
    for r in rows:
        name = r["image"]
        stem = Path(name).stem
        src_img = SRC / "images" / "train" / name
        src_lbl = SRC / "labels" / "train" / f"{stem}.txt"
        n_copy = 1 + EXTRA.get(r["kind"], 0)
        for k in range(n_copy):
            suffix = "" if k == 0 else f"_h{k}"
            dst_img = DST / "images" / "train" / f"{stem}{suffix}{src_img.suffix}"
            dst_lbl = DST / "labels" / "train" / f"{stem}{suffix}.txt"
            link(src_img, dst_img)
            link(src_lbl, dst_lbl)
            total[r["kind"]] += 1
            if k > 0:
                added[r["kind"]] += 1

    yaml_txt = f"""# 11.17 useful + 难例过采样数据集
path: {DST.as_posix()}
train: images/train
val: D:/AI-Projects/yolo/dataset_11.17/images/eval

names:
  0: badminton
"""
    (DST / "data_11.17_hard.yaml").write_text(yaml_txt, encoding="utf-8")

    n_img = len(list((DST / "images" / "train").glob("*.png")))
    n_lbl = len(list((DST / "labels" / "train").glob("*.txt")))
    stats = {"src_images": len(rows), "hard_images": n_img, "hard_labels": n_lbl,
             "added_by_kind": dict(added), "total_by_kind": dict(total),
             "extra_rule": EXTRA}
    (ROOT / "hardmine" / "hard_dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
