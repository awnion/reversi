"""Freeze teacher predictions and a symmetry-disjoint split for the two students."""

import sys
from pathlib import Path

import numpy as np
import torch

from .backend.torch_backend import TorchModel
from .weights import load


def split_key(boards):
    # Take the minimum over D4 so transformed duplicates stay together.
    keys = []
    for reflected in (boards, boards.swapaxes(2, 3)):
        for k in range(4):
            bits = np.packbits(np.rot90(reflected, k, (2, 3)), axis=-1)
            a, b = (
                np.ascontiguousarray(bits).reshape(-1, 16).view("<u8").reshape(-1, 2).T
            )
            keys.append(
                a * np.uint64(0x9E3779B97F4A7C15) + b * np.uint64(0xD1342543DE82EF95)
            )
    return np.minimum.reduce(keys)


def prepare(root):
    teacher = TorchModel(48, 6)
    if teacher.load_weights(load(root / "teacher.npz")) != 98:
        raise ValueError("incomplete teacher")
    teacher.net.eval()
    with np.load(root / "replay_buffer.npz") as replay:
        x = replay["planes"]
        p = replay["policies"]
        v = replay["outcomes"]
    n = len(v)
    print("loaded", n, flush=True)
    keys = np.empty(n, dtype=np.uint64)
    targets = np.empty((n, 65), dtype=np.float16)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, n, 8192):
            s = slice(i, i + 8192)
            batch = teacher._input(x[s])
            logits, value, _ = teacher.net(batch)
            prob = (
                logits.float().masked_fill(batch[:, 2].flatten(1) == 0, -1e9).softmax(1)
            )
            targets[s, :64] = prob.cpu().numpy()
            targets[s, 64] = value.float().cpu().numpy()
            keys[s] = split_key(x[s, :2].astype(np.uint8))
            if i % 1048576 == 0:
                print("labelled", i, flush=True)
    # Keep a fixed validation sample and exclude its entire split from training.
    held = keys % 101 == 0
    rng = np.random.default_rng(42)
    val = rng.choice(np.flatnonzero(held), 16384, replace=False)
    for name, data in dict(
        x=x.astype(np.float16),
        p=p.astype(np.float16),
        v=v,
        teacher=targets,
        train=np.flatnonzero(~held),
        val=val,
    ).items():
        np.save(root / name, data)
    print("ready", (~held).sum(), len(val), flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
