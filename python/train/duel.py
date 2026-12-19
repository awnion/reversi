"""Train NueRev or Int8Rev on a shared frozen ZeroRev search dataset."""

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from torch.nn.utils import parametrize

from .backend.torch_backend import _Net


class NueRev(nn.Module):
    """Two additive accumulators, swapped when the side to move changes."""

    def __init__(self):
        super().__init__()
        self.acc = nn.Linear(128, 256)
        self.hidden = nn.Sequential(nn.Linear(512, 64), nn.ReLU())
        self.policy = nn.Linear(64, 64)
        self.value = nn.Linear(64, 1)

    def forward(self, x):
        pieces = x[:, :2]
        a = self.acc(pieces.flatten(1))
        b = self.acc(pieces.flip(1).flatten(1))
        h = self.hidden(torch.cat((a, b), 1).clamp(0, 1).square())
        return self.policy(h), self.value(h).squeeze(1).tanh(), None


class QuantWeight(nn.Module):
    def forward(self, w):
        scale = w.detach().abs().amax().clamp_min(1e-7) / 127
        return w + ((w / scale).round() * scale - w).detach()


def quant_input(module, args):
    # Input planes, residual outputs and hidden activations are nonnegative.
    (x,) = args
    limit = 1.0 if isinstance(module, nn.Conv2d) and module.in_channels == 4 else 8.0
    return (torch.fake_quantize_per_tensor_affine(x.float(), limit / 255, 0, 0, 255),)


def int8rev():
    model = _Net(32, 4)
    for layer in list(model.modules()):
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            parametrize.register_parametrization(layer, "weight", QuantWeight())
            layer.register_forward_pre_hook(quant_input)
    return model


def metrics(model, data, idx, transform=None):
    x, p, v, t = (a[idx].float() for a in data)
    policy = p / p.sum(1, keepdim=True).clamp_min(1e-7)
    target = 0.5 * (policy + t[:, :64])
    if transform is not None:
        x = x.flatten(2)[:, :, transform].reshape_as(x)
        target = target[:, transform]
        policy = policy[:, transform]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, value, _ = model(x.contiguous(memory_format=torch.channels_last))
    logp = logits.float().masked_fill(x[:, 2].flatten(1) == 0, -1e9).log_softmax(1)
    value = value.float()
    loss = -(target * logp).sum(1).mean() + F.mse_loss(value, (v + t[:, 64]) * 0.5)
    kl = F.kl_div(logp, policy, reduction="batchmean")
    mse = F.mse_loss(value, v)
    top = (logp.argmax(1) == policy.argmax(1)).float().mean()
    return torch.stack((loss, kl, mse, top))


def run(root, name, steps):
    out = root / name
    out.mkdir()
    torch.manual_seed(42)
    model = (NueRev() if name == "NueRev" else int8rev()).cuda()
    if name == "Int8Rev":
        model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, fused=True)
    print(
        name, sum(p.numel() for p in model.parameters()), torch.cuda.get_device_name()
    )
    data = [
        torch.from_numpy(np.load(root / f"{key}.npy")).cuda()
        for key in ("x", "p", "v", "teacher")
    ]
    train, val = [
        torch.from_numpy(np.load(root / f"{key}.npy")).cuda()
        for key in ("train", "val")
    ]
    grid = torch.arange(64, device="cuda").reshape(8, 8)
    transforms = [a.rot90(k).flatten() for a in (grid, grid.T) for k in range(4)]
    rng = torch.Generator(device="cuda").manual_seed(123)
    torch.cuda.synchronize()
    start = time.monotonic()
    best = math.inf
    for step in range(steps + 1):
        if step:
            model.train()
            opt.param_groups[0]["lr"] = 0.0001 + 0.00095 * (
                1 + math.cos(math.pi * step / steps)
            )
            idx = train[
                torch.randint(len(train), (1024,), generator=rng, device="cuda")
            ]
            opt.zero_grad(set_to_none=True)
            metrics(model, data, idx, transforms[step % 8])[0].backward()
            opt.step()
        if step in (0, 100, 250) or step % 500 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                loss, kl, mse, top = (
                    torch.stack([metrics(model, data, i) for i in val.split(1024)])
                    .mean(0)
                    .tolist()
                )
            score = kl + mse
            if not math.isfinite(score):
                raise ValueError("invalid validation score")
            row = dict(
                step=step,
                seconds=round(time.monotonic() - start, 2),
                loss=loss,
                kl=kl,
                mse=mse,
                top1=top,
                score=score,
            )
            print(json.dumps(row), flush=True)
            for tag in (["best"] if score < best else []) + (
                ["last"] if step % 5000 == 0 or step == steps else []
            ):
                tmp = out / "save.tmp"
                torch.save(dict(model=model.state_dict(), metrics=row, name=name), tmp)
                tmp.replace(out / f"{tag}.pt")
            best = min(best, score)
            while (
                int(
                    subprocess.check_output(
                        [
                            "nvidia-smi",
                            "-i",
                            "GPU-"
                            + str(
                                torch.cuda.get_device_properties(0).uuid
                            ).removeprefix("GPU-"),
                            "--query-gpu=temperature.gpu",
                            "--format=csv,noheader,nounits",
                        ]
                    )
                )
                >= 74
            ):
                time.sleep(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("name", choices=["NueRev", "Int8Rev"])
    parser.add_argument("--steps", type=int, default=50000)
    args = parser.parse_args()
    run(args.root, args.name, args.steps)
