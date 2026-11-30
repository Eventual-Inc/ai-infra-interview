# /// script
# dependencies = ["torch", "transformers==5.22.2", "av==19.0.2", "h5py", "pillow"]
# ///
"""Embed a few frames of one clip with SigLIP 2.

    uv run example.py data/validation/0055_round_peg_1_31.7_49.6
    uv run example.py data/validation/0055_round_peg_1_31.7_49.6 --camera hand --n 8 --every 30

Each clip folder holds one MP4 per camera (hand, hama1, hama2, capture_node-camera-image) and
<clip>.h5, whose timestamps/<camera> dataset gives each frame's time in seconds from clip start.
Runs on an NVIDIA GPU, Apple silicon or CPU, whichever is there.
"""

import argparse
from pathlib import Path

import av
import h5py
import torch
from transformers import AutoModel, AutoProcessor

p = argparse.ArgumentParser()
p.add_argument("clip", type=Path)
p.add_argument("--camera", default="hand")
p.add_argument("--n", type=int, default=8, help="frames to embed")
p.add_argument("--every", type=int, default=30, help="take every Nth frame (30 = 1 per second)")
a = p.parse_args()

with h5py.File(a.clip / f"{a.clip.name}.h5", "r") as f:
    ts = f[f"timestamps/{a.camera}"][:]
picked, images = [], []
with av.open(str(a.clip / f"{a.clip.name}_{a.camera}.mp4")) as c:
    for i, frame in enumerate(c.decode(video=0)):
        if i >= len(ts) or len(images) == a.n:
            break
        if i % a.every == 0:
            picked.append(i)
            images.append(frame.to_image())

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
model_id = "google/siglip2-base-patch16-224"
model = AutoModel.from_pretrained(model_id, dtype=torch.float16 if device != "cpu" else torch.float32).to(device).eval()
processor = AutoProcessor.from_pretrained(model_id)
with torch.inference_mode():
    x = processor(images=images, return_tensors="pt").to(device)
    v = model.get_image_features(pixel_values=x["pixel_values"].to(model.dtype))
    v = getattr(v, "pooler_output", v)
    v = torch.nn.functional.normalize(v.float(), dim=-1).cpu()
for i, frame in enumerate(picked):
    print(f"frame {frame}  t={ts[frame]:.3f}s  embedding[:4]={v[i, :4].tolist()}")
