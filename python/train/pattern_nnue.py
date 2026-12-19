"""Pattern-NNUE (PNN1) for Othello / Reversi: Edax-style 46-instance symmetric
pattern feature transformer (11 pattern groups, 61 389 canonical states) +
dual-perspective SCReLU accumulators + 8 game-phase MLP heads + policy head.

Train on the saved 8M ZeroRev 6×48 replay buffer (with 15% standard starts and
disc margins) and/or the 8M duel-HouPeA teacher dataset, and export to the
compact quantized ``PNN1`` binary read by ``rust/nnue``.

Usage:
    uv run python -m train.pattern_nnue train \\
        --replay ../weights/zerorev6x48/replay_buffer.npz \\
        --duel ../experiments/duel-HouPeA \\
        --out ../weights/pnnue/champion.bin \\
        --width 48 --h1 64 --h2 32 --steps 60000
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

MAGIC = b"PNN1"
VERSION = 1
N_BUCKETS = 8

# ── Shared pattern specification (must match rust/nnue/src/pattern.rs) ────────
# (name, base squares (row, col), symmetry mode, mirror permutation or None)
PATTERN_SPECS: list[tuple[str, list[tuple[int, int]], str, list[int] | None]] = [
    (
        "edge2x",
        [
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
            (0, 5),
            (0, 6),
            (0, 7),
            (1, 1),
            (1, 6),
        ],
        "rot4",
        [7, 6, 5, 4, 3, 2, 1, 0, 9, 8],
    ),
    (
        "corner3x3",
        [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)],
        "rot4",
        [0, 3, 6, 1, 4, 7, 2, 5, 8],
    ),
    (
        "corner2x4",
        [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3)],
        "d4",
        None,
    ),
    ("row2", [(1, c) for c in range(8)], "rot4", list(reversed(range(8)))),
    ("row3", [(2, c) for c in range(8)], "rot4", list(reversed(range(8)))),
    ("row4", [(3, c) for c in range(8)], "rot4", list(reversed(range(8)))),
    ("diag8", [(i, i) for i in range(8)], "rot2", list(reversed(range(8)))),
    ("diag7", [(i, i + 1) for i in range(7)], "rot4", list(reversed(range(7)))),
    ("diag6", [(i, i + 2) for i in range(6)], "rot4", list(reversed(range(6)))),
    ("diag5", [(i, i + 3) for i in range(5)], "rot4", list(reversed(range(5)))),
    ("diag4", [(i, i + 4) for i in range(4)], "rot4", list(reversed(range(4)))),
]

MAX_PAT_LEN = 10
MAX_RAW_STATES = 3**MAX_PAT_LEN  # 59 049


def _rot90(r: int, c: int) -> tuple[int, int]:
    return (c, 7 - r)


def _apply_rot(sq_list: list[tuple[int, int]], k: int) -> list[tuple[int, int]]:
    out = sq_list
    for _ in range(k):
        out = [_rot90(r, c) for r, c in out]
    return out


def build_pattern_tables():
    """Return canonicalization tables and the 46 pattern instances.

    - ``inst_squares``: ``(46, 10)`` int64 square indices (64 = padding).
    - ``inst_group``: ``(46,)`` int64 group index ``0..10``.
    - ``canon_table``: ``(11, 59049)`` int64 global feature index for each
      ``(group, raw_base3)``.
    - ``group_offsets``: list of ``(offset, count)`` per group.
    - ``total_features``: int (61 389).
    """
    inst_squares = []
    inst_group = []
    canon_table = np.zeros((len(PATTERN_SPECS), MAX_RAW_STATES), dtype=np.int64)
    group_offsets = []
    offset = 0

    for g, (_name, base, mode, mirror) in enumerate(PATTERN_SPECS):
        length = len(base)
        n_raw = 3**length
        if mirror is None:
            canon_table[g, :n_raw] = np.arange(offset, offset + n_raw, dtype=np.int64)
            group_offsets.append((offset, n_raw))
            offset += n_raw
        else:
            # Vectorized mirror base-3 index for all 3^length states.
            idx = np.arange(n_raw, dtype=np.int64)
            digits = np.empty((length, n_raw), dtype=np.int64)
            rem = idx.copy()
            for i in range(length):
                digits[i] = rem % 3
                rem //= 3
            rev = np.zeros(n_raw, dtype=np.int64)
            p = 1
            for i in range(length):
                rev += digits[mirror[i]] * p
                p *= 3
            key = np.minimum(idx, rev)
            uniq, inv = np.unique(key, return_inverse=True)
            canon_table[g, :n_raw] = offset + inv
            group_offsets.append((offset, len(uniq)))
            offset += len(uniq)

        # Generate pattern instances for this group.
        if mode == "rot4":
            orientations = [_apply_rot(base, k) for k in range(4)]
        elif mode == "rot2":
            orientations = [_apply_rot(base, k) for k in range(2)]
        elif mode == "d4":
            tr = [(c, r) for r, c in base]
            orientations = [_apply_rot(base, k) for k in range(4)] + [
                _apply_rot(tr, k) for k in range(4)
            ]
        else:
            raise ValueError(mode)

        for coords in orientations:
            row = [r * 8 + c for r, c in coords] + [64] * (MAX_PAT_LEN - length)
            inst_squares.append(row)
            inst_group.append(g)

    return (
        np.asarray(inst_squares, dtype=np.int64),
        np.asarray(inst_group, dtype=np.int64),
        canon_table,
        group_offsets,
        offset,
    )


class PatternNnue(nn.Module):
    """46-pattern symmetric NNUE with 8 game-phase MLP buckets."""

    def __init__(
        self, width: int = 48, h1: int = 64, h2: int = 32, buckets: int = N_BUCKETS
    ):
        super().__init__()
        inst_sq, inst_grp, canon, group_offsets, total_features = build_pattern_tables()
        self.width = width
        self.h1 = h1
        self.h2 = h2
        self.buckets = buckets
        self.total_features = total_features
        self.group_offsets = group_offsets

        self.register_buffer("inst_sq", torch.from_numpy(inst_sq))  # (46, 10)
        self.register_buffer("inst_grp", torch.from_numpy(inst_grp))  # (46,)
        self.register_buffer("canon_table", torch.from_numpy(canon))  # (11, 59049)
        self.register_buffer(
            "pow3", torch.tensor([3**i for i in range(MAX_PAT_LEN)], dtype=torch.long)
        )

        self.emb = nn.Embedding(total_features, width)
        nn.init.normal_(self.emb.weight, std=0.05)
        self.emb_bias = nn.Parameter(torch.zeros(width))

        # Per-bucket MLP weights stored as stacked tensors for batched indexing.
        in_dim = 2 * width
        self.fc1_w = nn.Parameter(torch.empty(buckets, h1, in_dim))
        self.fc1_b = nn.Parameter(torch.zeros(buckets, h1))
        self.fc2_w = nn.Parameter(torch.empty(buckets, h2, h1))
        self.fc2_b = nn.Parameter(torch.zeros(buckets, h2))
        self.val_w = nn.Parameter(torch.empty(buckets, h2))
        self.val_b = nn.Parameter(torch.zeros(buckets))
        self.skip_w = nn.Parameter(torch.zeros(buckets, in_dim))
        self.margin_w = nn.Parameter(torch.empty(buckets, h2))
        self.margin_b = nn.Parameter(torch.zeros(buckets))
        self.policy = nn.Linear(h1, 64)

        for w, fan in [
            (self.fc1_w, in_dim),
            (self.fc2_w, h1),
            (self.val_w, h2),
            (self.margin_w, h2),
        ]:
            nn.init.kaiming_uniform_(
                w.view(-1, fan) if w.ndim == 3 else w, a=math.sqrt(5)
            )

    def extract_patterns(self, me: torch.Tensor, opp: torch.Tensor):
        """``me, opp``: ``(B, 64)`` binary/uint8/float tensors -> ``(B, 46)``
        global feature IDs for both perspectives."""
        b = me.shape[0]
        zero = torch.zeros((b, 1), device=me.device, dtype=torch.long)
        t_me = torch.cat(((me > 0.5).long() + 2 * (opp > 0.5).long(), zero), dim=1)
        t_opp = torch.cat(((opp > 0.5).long() + 2 * (me > 0.5).long(), zero), dim=1)
        raw_me = (t_me[:, self.inst_sq] * self.pow3).sum(-1)  # (B, 46)
        raw_opp = (t_opp[:, self.inst_sq] * self.pow3).sum(-1)  # (B, 46)
        grp = self.inst_grp.unsqueeze(0)  # (1, 46)
        return self.canon_table[grp, raw_me], self.canon_table[grp, raw_opp]

    def _quant_emb_weight(self, fake_quant: bool) -> torch.Tensor:
        w = self.emb.weight
        if not fake_quant:
            return w
        # Straight-through per-group symmetric int8 quantization so export is exact.
        chunks = []
        for off, cnt in self.group_offsets:
            g = w[off : off + cnt]
            scale = g.detach().abs().amax().clamp_min(1e-6) / 127.0
            q = (g / scale).round().clamp(-127, 127) * scale
            chunks.append(g + (q - g).detach())
        return torch.cat(chunks, dim=0)

    def forward(self, me: torch.Tensor, opp: torch.Tensor, fake_quant: bool = False):
        """Returns ``(policy_logits (B, 64), value_raw (B,), margin (B,))``."""
        idx_me, idx_opp = self.extract_patterns(me, opp)
        w = self._quant_emb_weight(fake_quant)
        acc_me = F.embedding_bag(idx_me, w, mode="sum") + self.emb_bias
        acc_opp = F.embedding_bag(idx_opp, w, mode="sum") + self.emb_bias
        x = torch.cat((acc_me, acc_opp), dim=1).clamp(0.0, 1.0).square()  # (B, 2W)

        discs = ((me > 0.5).long() + (opp > 0.5).long()).sum(dim=1)
        bucket = ((discs - 4) // 8).clamp(0, self.buckets - 1)

        # Batched per-bucket linear layers via bmm.
        h1 = (
            torch.bmm(self.fc1_w[bucket], x.unsqueeze(2)).squeeze(2)
            + self.fc1_b[bucket]
        )
        h1 = F.relu(h1)
        h2 = (
            torch.bmm(self.fc2_w[bucket], h1.unsqueeze(2)).squeeze(2)
            + self.fc2_b[bucket]
        )
        h2 = F.relu(h2)
        val = (
            (h2 * self.val_w[bucket]).sum(1)
            + self.val_b[bucket]
            + (x * self.skip_w[bucket]).sum(1)
        )
        margin = (h2 * self.margin_w[bucket]).sum(1) + self.margin_b[bucket]
        policy = self.policy(h1)
        return policy, val, margin


def export_pnn1(model: PatternNnue, path: Path) -> dict:
    """Write the quantized ``PNN1`` binary read by ``rust/nnue``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w = model.emb.weight.detach().float().cpu().numpy()
    scales = np.zeros(len(model.group_offsets), dtype=np.float32)
    emb_q = np.zeros_like(w, dtype=np.int8)
    for g, (off, cnt) in enumerate(model.group_offsets):
        block = w[off : off + cnt]
        scale = max(float(np.abs(block).max()), 1e-6) / 127.0
        scales[g] = scale
        emb_q[off : off + cnt] = np.clip(np.rint(block / scale), -127, 127).astype(
            np.int8
        )

    with open(path, "wb") as f:
        f.write(
            struct.pack(
                "<4sHHHHHI",
                MAGIC,
                VERSION,
                model.width,
                model.h1,
                model.h2,
                model.buckets,
                model.total_features,
            )
        )
        f.write(scales.tobytes())
        f.write(emb_q.tobytes())
        f.write(model.emb_bias.detach().float().cpu().numpy().tobytes())
        for name in ("fc1_w", "fc1_b", "fc2_w", "fc2_b", "val_w", "val_b", "skip_w"):
            f.write(getattr(model, name).detach().float().cpu().numpy().tobytes())
        f.write(model.policy.weight.detach().float().cpu().numpy().tobytes())
        f.write(model.policy.bias.detach().float().cpu().numpy().tobytes())

    size_kb = path.stat().st_size / 1024
    return dict(bytes=path.stat().st_size, kb=round(size_kb, 1), scales=scales.tolist())


def _pack_u64(plane: np.ndarray) -> np.ndarray:
    """Pack ``(N, 64)`` binary float/uint8 into ``(N,)`` uint64 bitboards."""
    bits = (plane.reshape(-1, 64) > 0.5).astype(np.uint8)
    packed = np.packbits(bits, axis=1, bitorder="little")
    return np.ascontiguousarray(packed).view("<u8").reshape(-1)


def _unpack_u64(bits: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    return ((bits.unsqueeze(1) >> shifts) & 1).float()


def _split_key(me_u64: np.ndarray, opp_u64: np.ndarray) -> np.ndarray:
    """Fast D4-invariant hash for validation split (matches duel_data)."""
    a = me_u64
    b = opp_u64
    return (a * np.uint64(0x9E3779B97F4A7C15)) ^ (b * np.uint64(0xD1342543DE82EF95))


def train_supervised(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Load packed bitboards + targets into GPU/CPU RAM compactly.
    me_list, opp_list, legal_list, pol_list, val_list, mar_list, has_mar_list = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    val_me = val_opp = val_legal = val_pol = val_v = None

    if args.duel:
        d = Path(args.duel)
        print(f"loading duel dataset from {d}...", flush=True)
        x = np.load(d / "x.npy", mmap_mode="r")
        p = np.load(d / "p.npy", mmap_mode="r")
        v = np.load(d / "v.npy", mmap_mode="r")
        t = np.load(d / "teacher.npy", mmap_mode="r")
        tr_idx = np.load(d / "train.npy")
        va_idx = np.load(d / "val.npy")

        # Held-out validation set (exact duel-HouPeA validation split!).
        vx = np.asarray(x[va_idx])
        val_me = torch.from_numpy(_pack_u64(vx[:, 0]).view(np.int64)).to(device)
        val_opp = torch.from_numpy(_pack_u64(vx[:, 1]).view(np.int64)).to(device)
        val_legal = torch.from_numpy(_pack_u64(vx[:, 2]).view(np.int64)).to(device)
        vp = np.asarray(p[va_idx], dtype=np.float32)
        vp /= np.maximum(vp.sum(1, keepdims=True), 1e-7)
        val_pol = torch.from_numpy(vp).to(device)
        val_v = torch.from_numpy(np.asarray(v[va_idx], dtype=np.float32)).to(device)

        # Pack train split in chunks to keep RAM low.
        n = len(tr_idx)
        me_b = np.empty(n, dtype=np.uint64)
        opp_b = np.empty(n, dtype=np.uint64)
        leg_b = np.empty(n, dtype=np.uint64)
        pol_b = np.empty((n, 64), dtype=np.float16)
        val_b = np.empty(n, dtype=np.float16)
        for s in range(0, n, 262144):
            e = min(s + 262144, n)
            idx = tr_idx[s:e]
            xb = np.asarray(x[idx])
            me_b[s:e] = _pack_u64(xb[:, 0])
            opp_b[s:e] = _pack_u64(xb[:, 1])
            leg_b[s:e] = _pack_u64(xb[:, 2])
            pb = np.asarray(p[idx], dtype=np.float32)
            pb /= np.maximum(pb.sum(1, keepdims=True), 1e-7)
            tb = np.asarray(t[idx], dtype=np.float32)
            pol_b[s:e] = (0.5 * (pb + tb[:, :64])).astype(np.float16)
            val_b[s:e] = (
                0.5 * (np.asarray(v[idx], dtype=np.float32) + tb[:, 64])
            ).astype(np.float16)
        me_list.append(me_b)
        opp_list.append(opp_b)
        legal_list.append(leg_b)
        pol_list.append(pol_b)
        val_list.append(val_b)
        mar_list.append(np.zeros(n, dtype=np.float16))
        has_mar_list.append(np.zeros(n, dtype=np.uint8))
        print(f"loaded duel train={n}, val={len(va_idx)}", flush=True)

    if args.replay:
        rp = Path(args.replay)
        print(f"loading replay buffer from {rp}...", flush=True)
        with np.load(rp) as z:
            planes = z["planes"]
            policies = z["policies"]
            outcomes = z["outcomes"]
            margins = z["margins"]
            n = len(outcomes)
            me_b = np.empty(n, dtype=np.uint64)
            opp_b = np.empty(n, dtype=np.uint64)
            leg_b = np.empty(n, dtype=np.uint64)
            pol_b = np.empty((n, 64), dtype=np.float16)
            for s in range(0, n, 262144):
                e = min(s + 262144, n)
                xb = planes[s:e]
                me_b[s:e] = _pack_u64(xb[:, 0])
                opp_b[s:e] = _pack_u64(xb[:, 1])
                leg_b[s:e] = _pack_u64(xb[:, 2])
                pb = policies[s:e]
                pb_sum = np.maximum(pb.sum(1, keepdims=True), 1e-7)
                pol_b[s:e] = (pb / pb_sum).astype(np.float16)
            val_b = outcomes.astype(np.float16)
            mar_b = margins.astype(np.float16)
        # Filter out exact positions matching duel val if duel val is present.
        if val_me is not None:
            val_keys = set(
                _split_key(
                    val_me.cpu().numpy().view(np.uint64),
                    val_opp.cpu().numpy().view(np.uint64),
                ).tolist()
            )
            r_keys = _split_key(me_b, opp_b)
            keep = ~np.isin(r_keys, list(val_keys))
            me_b, opp_b, leg_b, pol_b, val_b, mar_b = (
                me_b[keep],
                opp_b[keep],
                leg_b[keep],
                pol_b[keep],
                val_b[keep],
                mar_b[keep],
            )
        me_list.append(me_b)
        opp_list.append(opp_b)
        legal_list.append(leg_b)
        pol_list.append(pol_b)
        val_list.append(val_b)
        mar_list.append(mar_b)
        has_mar_list.append(np.ones(len(me_b), dtype=np.uint8))
        print(f"loaded replay train={len(me_b)}", flush=True)

    # Concatenate and move the compact tensors to the GPU (16M positions ≈
    # 2.4 GB).
    me_t = torch.from_numpy(np.concatenate(me_list).view(np.int64)).to(device)
    opp_t = torch.from_numpy(np.concatenate(opp_list).view(np.int64)).to(device)
    leg_t = torch.from_numpy(np.concatenate(legal_list).view(np.int64)).to(device)
    pol_t = torch.from_numpy(np.concatenate(pol_list)).to(device)
    val_t = torch.from_numpy(np.concatenate(val_list)).to(device)
    mar_t = torch.from_numpy(np.concatenate(mar_list)).to(device)
    hm_t = torch.from_numpy(np.concatenate(has_mar_list)).to(device)
    total_n = len(me_t)
    print(f"total train positions on {device}: {total_n:,}", flush=True)

    model = PatternNnue(args.width, args.h1, args.h2, N_BUCKETS).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"PatternNnue(width={args.width}, h1={args.h1}, h2={args.h2}, "
        f"buckets={N_BUCKETS}) params={n_params:,}",
        flush=True,
    )

    # Higher LR for sparse embeddings, stronger weight decay to curb
    # rare-pattern overfit.
    opt = torch.optim.AdamW(
        [
            {
                "params": [model.emb.weight],
                "lr": args.lr * 2.0,
                "weight_decay": args.emb_wd,
            },
            {
                "params": [p for n, p in model.named_parameters() if n != "emb.weight"],
                "lr": args.lr,
                "weight_decay": 2e-4,
            },
        ],
        fused=(device == "cuda"),
    )

    shifts = torch.arange(64, device=device)
    grid = torch.arange(64, device=device).reshape(8, 8)
    syms = [g.rot90(k).flatten() for g in (grid, grid.T) for k in range(4)]
    rng = torch.Generator(device=device).manual_seed(args.seed + 1)

    def evaluate(fake_quant: bool = False):
        if val_me is None:
            return {}
        model.eval()
        kls, mses, tops = [], [], []
        with torch.no_grad():
            for s in range(0, len(val_me), 4096):
                e = min(s + 4096, len(val_me))
                me = _unpack_u64(val_me[s:e], shifts)
                opp = _unpack_u64(val_opp[s:e], shifts)
                leg = _unpack_u64(val_legal[s:e], shifts)
                pol = val_pol[s:e]
                v = val_v[s:e]
                logits, vraw, _ = model(me, opp, fake_quant=fake_quant)
                logp = logits.float().masked_fill(leg < 0.5, -1e9).log_softmax(1)
                vhat = torch.tanh(vraw.float())
                kls.append(F.kl_div(logp, pol, reduction="batchmean"))
                mses.append(F.mse_loss(vhat, v))
                tops.append((logp.argmax(1) == pol.argmax(1)).float().mean())
        kl = torch.stack(kls).mean().item()
        mse = torch.stack(mses).mean().item()
        top1 = torch.stack(tops).mean().item()
        model.train()
        return dict(
            kl=round(kl, 5),
            mse=round(mse, 5),
            top1=round(top1, 4),
            score=round(kl + mse, 5),
        )

    start = time.monotonic()
    best = math.inf
    qat_start = int(args.steps * 0.75)

    for step in range(args.steps + 1):
        fake_quant = step >= qat_start
        if step > 0:
            cos = 0.5 * (1.0 + math.cos(math.pi * step / args.steps))
            lr_mult = 0.05 + 0.95 * cos
            opt.param_groups[0]["lr"] = args.lr * 2.0 * lr_mult
            opt.param_groups[1]["lr"] = args.lr * lr_mult

            idx = torch.randint(total_n, (args.batch,), generator=rng, device=device)
            perm = syms[step % 8]
            me = _unpack_u64(me_t[idx], shifts)[:, perm]
            opp = _unpack_u64(opp_t[idx], shifts)[:, perm]
            leg = _unpack_u64(leg_t[idx], shifts)[:, perm]
            pol = pol_t[idx].float()[:, perm]
            v = val_t[idx].float()
            mar = mar_t[idx].float()
            hm = hm_t[idx] > 0

            with torch.autocast(
                device, dtype=torch.bfloat16, enabled=(device == "cuda")
            ):
                logits, vraw, mhat = model(me, opp, fake_quant=fake_quant)
            logp = logits.float().masked_fill(leg < 0.5, -1e9).log_softmax(1)
            vhat = torch.tanh(vraw.float())
            pol_loss = -(pol * logp).sum(1).mean()
            val_loss = F.mse_loss(vhat, v)
            if hm.any():
                mar_loss = F.mse_loss(torch.tanh(mhat.float()[hm]), mar[hm])
            else:
                mar_loss = torch.zeros((), device=device)
            # Pure value + auxiliary disc-margin loss (D4-invariant trunk should
            # not fight an oriented 64-square policy head).
            loss = 2.0 * val_loss + args.policy_weight * pol_loss + 0.5 * mar_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        if step in (0, 500, 1000) or step % 2000 == 0 or step == args.steps:
            ev = evaluate(fake_quant=fake_quant)
            row = dict(
                step=step,
                seconds=round(time.monotonic() - start, 1),
                qat=fake_quant,
                **ev,
            )
            print(json.dumps(row), flush=True)
            score = (
                ev.get("mse", math.inf)
                if args.policy_weight == 0.0
                else ev.get("score", math.inf)
            )
            if score < best:
                best = score
                info = export_pnn1(model, out)
                torch.save(
                    dict(
                        model=model.state_dict(),
                        config=dict(
                            width=args.width, h1=args.h1, h2=args.h2, buckets=N_BUCKETS
                        ),
                        metrics=row,
                    ),
                    out.with_suffix(".pt"),
                )
                meta = dict(
                    run=out.parent.name,
                    date=time.strftime("%Y-%m-%d", time.gmtime()),
                    time=time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
                    step=step,
                    loss=ev.get("mse", 0.0),
                    validation=ev,
                    architecture=(
                        f"PatternNnue(46 pats, 61389 states, W={args.width}, "
                        f"H1={args.h1}, H2={args.h2}, 8 buckets)"
                    ),
                    format="PNN1 v1 int8-emb",
                    size_kb=info["kb"],
                )
                out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")

    ev_q = evaluate(fake_quant=True)
    print("final quantized eval:", json.dumps(ev_q), flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--replay", type=Path, help="ZeroRev replay_buffer.npz")
    tr.add_argument("--duel", type=Path, help="duel-HouPeA directory")
    tr.add_argument("--out", type=Path, required=True)
    tr.add_argument("--width", type=int, default=48)
    tr.add_argument("--h1", type=int, default=64)
    tr.add_argument("--h2", type=int, default=32)
    tr.add_argument("--steps", type=int, default=50000)
    tr.add_argument("--batch", type=int, default=4096)
    tr.add_argument("--lr", type=float, default=1.5e-3)
    tr.add_argument("--emb-wd", type=float, default=5e-4)
    tr.add_argument("--policy-weight", type=float, default=0.0)
    tr.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.cmd == "train":
        train_supervised(a)


if __name__ == "__main__":
    main()
