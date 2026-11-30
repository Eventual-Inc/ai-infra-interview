"""Embed a few frames of one clip with SigLIP 2 on a Modal GPU.

    modal run example.py
    modal run example.py --clip validation/0055_round_peg_1_31.7_49.6 --camera hand

Each clip folder on the ev-signal-clips volume holds one MP4 per camera and <clip>.h5, whose
timestamps/<camera> dataset gives each frame's time in seconds from clip start.
"""

import modal

app = modal.App("ev-example")
image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "torch", "transformers==5.22.2", "av==19.0.2", "h5py", "pillow"
)
clips = modal.Volume.from_name("ev-signal-clips")


@app.function(image=image, gpu="A10G", volumes={"/clips": clips}, timeout=600)
def embed(clip: str, camera: str, n: int) -> None:
    from pathlib import Path

    import av
    import h5py
    import torch
    from transformers import AutoModel, AutoProcessor

    d = Path("/clips") / clip
    with h5py.File(d / f"{d.name}.h5", "r") as f:
        ts = f[f"timestamps/{camera}"][:]
    with av.open(str(d / f"{d.name}_{camera}.mp4")) as c:
        images = [frame.to_image() for _, frame in zip(range(n), c.decode(video=0))]

    model_id = "google/siglip2-base-patch16-224"
    model = AutoModel.from_pretrained(model_id, dtype=torch.float16).to("cuda").eval()
    processor = AutoProcessor.from_pretrained(model_id)
    with torch.inference_mode():
        x = processor(images=images, return_tensors="pt").to("cuda")
        v = model.get_image_features(pixel_values=x["pixel_values"].half())
        v = getattr(v, "pooler_output", v)
        v = torch.nn.functional.normalize(v.float(), dim=-1)
    for i in range(len(images)):
        print(f"frame {i}  t={ts[i]:.3f}s  embedding[:4]={v[i, :4].tolist()}")


@app.local_entrypoint()
def main(clip: str = "validation/0055_round_peg_1_31.7_49.6", camera: str = "hand", n: int = 8):
    embed.remote(clip, camera, n)
