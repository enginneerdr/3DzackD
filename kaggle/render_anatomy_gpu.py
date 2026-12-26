#!/usr/bin/env python3
"""Optional Kaggle Free Dual-T4 GPU runner for full-motion Cycles 3D anatomy clips.

Why use this?
- GitHub Actions (CPU) renders 6 crisp 1080x1920 Cycles keyframes in ~50s (BLENDER_FRAMES_PER_SCENE=1).
- Kaggle gives ~30 hrs/week of free 2x NVIDIA T4 (16 GB) GPUs (phone verified, no card).
  On a T4 GPU with CUDA/OptiX, Blender Cycles can render TRUE 24-30 fps camera orbits,
  animated boolean cutaways, expanding cavitation bubbles, and bubbling stomach acid!

Usage inside a Kaggle notebook cell (GPU T4 x2 enabled):
  !apt-get -qq update && apt-get -qq install -y blender ffmpeg fonts-dejavu-core
  !git clone https://github.com/enginneerdr/3DzackD.git && cd 3DzackD
  !pip -q install -r requirements.txt
  !python kaggle/render_anatomy_gpu.py --topic-id knuckle-cracking --frames-per-scene 48 --samples 48
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic-id", default="knuckle-cracking")
    parser.add_argument("--num-scenes", type=int, default=6)
    parser.add_argument("--width", type=int, default=1080)
    parser.add_argument("--height", type=int, default=1920)
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--frames-per-scene", type=int, default=48)
    args = parser.parse_args()

    out_dir = ROOT_DIR / "output" / args.topic_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Enable CUDA device automatically via an inline Blender pre-script
    gpu_expr = (
        "import bpy; "
        "prefs = bpy.context.preferences.addons['cycles'].preferences; "
        "prefs.compute_device_type = 'CUDA'; "
        "prefs.get_devices(); "
        "[setattr(d, 'use', True) for d in prefs.devices]; "
        "bpy.context.scene.cycles.device = 'GPU'"
    )

    cmd = [
        "blender",
        "--background",
        "--python-expr",
        gpu_expr,
        "--python",
        str(ROOT_DIR / "scripts" / "render_blender.py"),
        "--",
        "--topic-id",
        args.topic_id,
        "--output-dir",
        str(out_dir),
        "--num-scenes",
        str(args.num_scenes),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--samples",
        str(args.samples),
        "--frames-per-scene",
        str(args.frames_per_scene),
    ]
    print("[kaggle] Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
