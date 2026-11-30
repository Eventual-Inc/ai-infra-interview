# ev-features

## Data

The `validation` split (131 clips, 1.5 GB) is attached to the `data-v1` release:

```bash
curl -LO https://github.com/Eventual-Inc/ai-infra-interview/releases/download/data-v1/validation.tar
mkdir -p data && tar -xf validation.tar -C data
```

Each clip folder holds one MP4 per camera (30 fps, 640×480) and `<clip>.h5` with each camera's
frame timestamps.

## Example

`example.py` reads one clip's frames and timestamps and embeds a few frames with SigLIP 2. It runs
on an NVIDIA GPU, Apple silicon or CPU.

```bash
uv run example.py data/validation/0055_round_peg_1_31.7_49.6
```
