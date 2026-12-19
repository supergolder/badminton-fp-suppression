# -*- coding: utf-8 -*-
"""在「未参与训练的盲测视频」上跑 raw top-1 与 track_filtered，供新旧权重盲测对比。
用法：python hardmine/blind_eval.py --weights <pt> --tag <old|new>
产物：hardmine/blind_out/{tag}/{CLIP}_raw.mp4/.csv、{tag}_{CLIP}_filtered.mp4/.csv
"""
import argparse
import subprocess
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\yolo")
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
BLIND_DIR = ROOT / "hardmine" / "blind_videos"
CLIPS = {
    "FLB1": BLIND_DIR / "Video_20261117070957568.avi",
    "FRB1": BLIND_DIR / "Video_20261117070054831.avi",
    "LLB1": BLIND_DIR / "Video_20261117071746030.avi",
    "LRB1": BLIND_DIR / "Video_20261117073013701.avi",
    "FL9S": ROOT / "demo_11.17" / "input" / "Video_20261117071033365_0-9s.mp4",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--clips", default="FLB1,FRB1,LLB1,LRB1,FL9S")
    args = ap.parse_args()
    out = ROOT / "hardmine" / "blind_out" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    for clip in args.clips.split(","):
        video = CLIPS[clip]
        raw_mp4 = out / f"{args.tag}_{clip}_raw.mp4"
        flt_mp4 = out / f"{args.tag}_{clip}_filtered.mp4"
        print(f"[{args.tag}] {clip} raw ...", flush=True)
        subprocess.run([PY, str(ROOT / "track_filter" / "run_demo.py"), "--weights", args.weights,
                        "--input", str(video), "--output", str(raw_mp4), "--tag", f"{args.tag}-raw"],
                       check=True, stdout=subprocess.DEVNULL)
        print(f"[{args.tag}] {clip} filtered ...", flush=True)
        subprocess.run([PY, str(ROOT / "track_filter" / "track_filter.py"), "--weights", args.weights,
                        "--input", str(video), "--output", str(flt_mp4)],
                       check=True, stdout=subprocess.DEVNULL)
        print(f"[{args.tag}] {clip} done", flush=True)


if __name__ == "__main__":
    main()
