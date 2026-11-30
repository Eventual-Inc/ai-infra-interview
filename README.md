# ev-features

`example.py` reads one clip's frames and timestamps from the Modal volume `ev-signal-clips` and
embeds a few frames with SigLIP 2 on a GPU.

```bash
pip install modal
modal token new          # log in to the eventual-interview workspace
modal run example.py
modal run example.py --clip validation/0055_round_peg_1_31.7_49.6 --camera hand --n 8
```

List clips with `modal volume ls ev-signal-clips validation`. Copy one to your laptop with
`modal volume get ev-signal-clips validation/0055_round_peg_1_31.7_49.6 .`
