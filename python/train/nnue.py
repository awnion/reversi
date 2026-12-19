"""Train the NNUE (NueRev) evaluator for the alpha-beta engine.

Data comes from the Rust self-play (``rust/nnue/examples/selfplay.rs``):
positions searched to a fixed depth, each with its search score, best move
and the game's result. The network learns the value

    target = lam * tanh(score / 1000) + (1 - lam) * sign(result)

(the engine's score is the value head before ``tanh``, times 1 000) and, as a
side task for move ordering, the search's best move.

    uv run python -m train.nnue init  --out gen000.bin [--width 256 --hidden 64]
    uv run python -m train.nnue train --data a.bin b.bin --init gen000.bin \\
        --out gen001.bin [--steps 20000 --lam 0.5]
    uv run python -m train.nnue loop  --run ../weights/nnue-scratch --gens 20

Weights are written as ``.bin`` (Rust) and ``.npz`` (framework-neutral);
names follow NueRev's: ``acc``, ``hidden.0``, ``policy``, ``value``.
"""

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

from . import weights as weights_io

RECORD = np.dtype(
    [("me", "<u8"), ("opp", "<u8"), ("score", "<i2"), ("result", "i1"), ("move", "u1")]
)
REPO = Path(__file__).resolve().parents[2]


class Nnue(nn.Module):
    """Two accumulators with shared weights (side to move first), clipped
    squared ReLU, one hidden layer, policy and value heads."""

    def __init__(self, width=256, hidden=64):
        super().__init__()
        self.acc = nn.Linear(128, width)
        self.hidden = nn.Sequential(nn.Linear(2 * width, hidden), nn.ReLU())
        self.policy = nn.Linear(hidden, 64)
        self.value = nn.Linear(hidden, 1)

    def forward(self, x):
        """``x``: ``(N, 2, 64)`` own and opponent discs. Returns move logits
        and the value before ``tanh``."""
        a = self.acc(x.flatten(1))
        b = self.acc(x.flip(1).flatten(1))
        h = self.hidden(torch.cat((a, b), 1).clamp(0, 1).square())
        return self.policy(h), self.value(h).squeeze(1)


def to_weights(model: Nnue) -> weights_io.Weights:
    return {k: v.detach().float().cpu().numpy() for k, v in model.state_dict().items()}


def from_weights(w: weights_io.Weights) -> Nnue:
    width, hidden = w["acc.weight"].shape[0], w["hidden.0.weight"].shape[0]
    model = Nnue(width, hidden)
    model.load_state_dict({k: torch.from_numpy(np.asarray(v)) for k, v in w.items()})
    return model


def save(model: Nnue, path: Path, meta: dict | None = None) -> None:
    w = to_weights(model)
    weights_io.save_bin(w, path)
    weights_io.save_npz(w, path.with_suffix(".npz"))
    if meta is not None:
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


def symmetries(device):
    """The 8 board symmetries as square permutations and their inverses."""
    grid = torch.arange(64, device=device).reshape(8, 8)
    perms = [g.rot90(k).flatten() for g in (grid, grid.T) for k in range(4)]
    return [(p, torch.argsort(p)) for p in perms]


def planes(me, opp, shifts):
    """``(N, 2, 64)`` float discs from int64 bitboards."""
    bits = torch.stack((me, opp), 1).unsqueeze(2) >> shifts
    return (bits & 1).float()


def load_data(paths, device):
    data = np.concatenate([np.fromfile(p, dtype=RECORD) for p in paths])
    key = data["me"] * np.uint64(0x9E3779B97F4A7C15) ^ data["opp"]
    held = (key >> np.uint64(40)) % np.uint64(100) == 0
    t = {
        "me": torch.from_numpy(np.ascontiguousarray(data["me"]).view(np.int64)).to(
            device
        ),
        "opp": torch.from_numpy(np.ascontiguousarray(data["opp"]).view(np.int64)).to(
            device
        ),
        "score": torch.from_numpy(data["score"].astype(np.float32)).to(device),
        "result": torch.from_numpy(data["result"].astype(np.float32)).to(device),
        "move": torch.from_numpy(data["move"].astype(np.int64)).to(device),
    }
    idx = torch.arange(len(data), device=device)
    held = torch.from_numpy(held).to(device)
    return t, idx[~held], idx[held]


def batch_loss(model, data, idx, lam, policy_weight, shifts, sym=None):
    x = planes(data["me"][idx], data["opp"][idx], shifts)
    move = data["move"][idx]
    if sym is not None:
        perm, inv = sym
        x = x[:, :, perm]
        move = torch.where(move < 64, inv[move.clamp(max=63)], move)
    score = torch.tanh(data["score"][idx] / 1000)
    result = data["result"][idx]
    # -128: the game went on with a random move, the outcome says nothing.
    target = torch.where(
        result == -128, score, lam * score + (1 - lam) * torch.sign(result)
    )
    logits, value = model(x)
    value = torch.tanh(value)
    value_loss = F.mse_loss(value, target)
    has_move = move < 64
    policy_loss = F.cross_entropy(logits[has_move], move[has_move])
    top1 = (logits[has_move].argmax(1) == move[has_move]).float().mean()
    return value_loss + policy_weight * policy_loss, value_loss, policy_loss, top1


def train(
    data_paths,
    init,
    out,
    steps=20000,
    lam=0.5,
    policy_weight=0.1,
    batch=8192,
    lr=1e-3,
    width=256,
    hidden=64,
    log=print,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = from_weights(weights_io.load(init)) if init else Nnue(width, hidden)
    model.to(device)
    data, train_idx, val_idx = load_data(data_paths, device)
    shifts = torch.arange(64, device=device)
    syms = symmetries(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    gen = torch.Generator(device=device).manual_seed(1)
    start = time.monotonic()

    def validate(step):
        model.eval()
        with torch.no_grad():
            parts = [
                torch.stack(batch_loss(model, data, i, lam, policy_weight, shifts)[1:])
                for i in val_idx.split(batch)
            ]
        value_loss, policy_loss, top1 = torch.stack(parts).mean(0).tolist()
        row = dict(
            step=step,
            seconds=round(time.monotonic() - start, 1),
            value_mse=round(value_loss, 5),
            policy_ce=round(policy_loss, 4),
            top1=round(top1, 4),
        )
        log(json.dumps(row))
        model.train()
        return row

    log(
        json.dumps(dict(positions=len(train_idx) + len(val_idx), held_out=len(val_idx)))
    )
    first = validate(0)
    for step in range(1, steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr * (0.1 + 0.45 * (1 + math.cos(math.pi * step / steps)))
        idx = train_idx[
            torch.randint(len(train_idx), (batch,), generator=gen, device=device)
        ]
        loss = batch_loss(model, data, idx, lam, policy_weight, shifts, syms[step % 8])[
            0
        ]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 2000 == 0 and step != steps:
            validate(step)
    last = validate(steps)
    save(
        model.cpu(),
        Path(out),
        dict(
            init=str(init) if init else None,
            data=[str(p) for p in data_paths],
            steps=steps,
            lam=lam,
            before=first,
            after=last,
        ),
    )
    return first, last


def run_json(cmd, log):
    cmd = [str(c) for c in cmd]
    log("$ " + " ".join(cmd))
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def loop(args):
    """Generations of self-play → training → match against the previous
    generation, logged to ``<run>/log.jsonl``."""
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    # Open for the whole loop; every record is flushed as it is written.
    logfile = open(run / "log.jsonl", "a")  # noqa: SIM115

    def log(msg):
        print(msg, flush=True)

    def record(row):
        logfile.write(json.dumps(row) + "\n")
        logfile.flush()

    target = Path(args.target_dir).resolve()
    selfplay = target / "release/examples/selfplay"
    match = target / "release/examples/timed_match"
    reference = Path(args.reference).resolve()
    first = run / "gen000.bin"
    if not first.exists():
        if args.init:
            save(from_weights(weights_io.load(Path(args.init))), first)
        else:
            torch.manual_seed(args.seed)
            save(Nnue(args.width, args.hidden), first)
    gen = max(int(p.stem[3:]) for p in run.glob("gen[0-9][0-9][0-9].bin"))
    while gen < args.gens:
        current = run / f"gen{gen:03d}.bin"
        data = run / f"data{gen:03d}.bin"
        if not data.exists():
            tmp = data.with_suffix(".tmp")
            stats = run_json(
                [
                    selfplay,
                    "--weights",
                    current,
                    "--out",
                    tmp,
                    "--games",
                    args.games,
                    "--depth",
                    args.depth,
                    "--threads",
                    args.threads,
                    "--solve-empties",
                    args.solve_empties,
                    "--seed",
                    1000 * gen + args.seed,
                ],
                log,
            )
            tmp.replace(data)
            record(dict(gen=gen, kind="selfplay", **stats))
        window = [
            run / f"data{g:03d}.bin"
            for g in range(max(0, gen - args.window + 1), gen + 1)
        ]
        nxt = run / f"gen{gen + 1:03d}.bin"
        before, after = train(
            window, current, nxt, steps=args.steps, lam=args.lam, log=log
        )
        record(dict(gen=gen + 1, kind="train", before=before, after=after))
        for kind, opponent in (
            ("match", f"ab:{current}"),
            ("reference", f"ab:{reference}"),
        ):
            result = run_json(
                [
                    match,
                    f"ab:{nxt}",
                    opponent,
                    "--ms",
                    args.match_ms,
                    "--pairs",
                    args.match_pairs,
                    "--parallel",
                    args.threads,
                    "--seed",
                    7000 + gen,
                ],
                log,
            )
            record(dict(gen=gen + 1, kind=kind, **result))
        gen += 1


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init")
    i.add_argument("--out", type=Path, required=True)
    i.add_argument("--width", type=int, default=256)
    i.add_argument("--hidden", type=int, default=64)
    i.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, nargs="+", required=True)
    t.add_argument("--init", type=Path)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--lam", type=float, default=0.5)
    t.add_argument("--width", type=int, default=256)
    t.add_argument("--hidden", type=int, default=64)
    lo = sub.add_parser("loop")
    lo.add_argument("--run", required=True)
    lo.add_argument("--gens", type=int, default=20)
    lo.add_argument("--init", help="start from these weights instead of random ones")
    lo.add_argument("--width", type=int, default=256)
    lo.add_argument("--hidden", type=int, default=64)
    lo.add_argument("--seed", type=int, default=0)
    lo.add_argument("--games", type=int, default=20000)
    lo.add_argument("--depth", type=int, default=6)
    lo.add_argument("--solve-empties", type=int, default=12)
    lo.add_argument(
        "--reference",
        default=str(REPO / "weights/nuerev/champion.bin"),
        help="fixed opponent every generation also plays (default: NueRev)",
    )
    lo.add_argument("--threads", type=int, default=44)
    lo.add_argument("--window", type=int, default=4)
    lo.add_argument("--steps", type=int, default=20000)
    lo.add_argument("--lam", type=float, default=0.5)
    lo.add_argument("--match-ms", type=int, default=50)
    lo.add_argument("--match-pairs", type=int, default=100)
    lo.add_argument("--target-dir", default=str(REPO / "target"))
    a = p.parse_args()
    if a.cmd == "init":
        torch.manual_seed(a.seed)
        save(Nnue(a.width, a.hidden), a.out)
    elif a.cmd == "train":
        train(a.data, a.init, a.out, a.steps, a.lam, width=a.width, hidden=a.hidden)
    else:
        loop(a)


if __name__ == "__main__":
    main()
