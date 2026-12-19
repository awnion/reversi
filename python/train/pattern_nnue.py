"""Pattern-NNUE (PNN1) for Othello / Reversi: Edax-style 46-instance symmetric
pattern feature transformer (11 pattern groups, 61 389 canonical states) +
dual-perspective SCReLU accumulators + 8 game-phase MLP heads + policy head.

Supports supervised training on ZeroRev 6×48 replay / duel datasets as well as
fine-tuning or training from scratch on alpha-beta self-play ``.bin`` shards
and GPU MCTS ``.npz`` shards, exporting to the compact quantized ``PNN1``
binary read by ``rust/nnue``.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import shutil
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

MAGIC = b"PNN1"
MAGIC_V2 = b"PNN2"
VERSION = 1
VERSION_V2 = 2
N_BUCKETS = 8
GLOBAL_DIM_V2 = 16
QA = 512.0

AB_RECORD = np.dtype(
    [("me", "<u8"), ("opp", "<u8"), ("score", "<i2"), ("result", "i1"), ("move", "u1")]
)


def _u64_to_i64(v: int) -> int:
    return v - (1 << 64) if v >= (1 << 63) else v


_INNER_COLS = 0x7E7E7E7E7E7E7E7E
_INNER = 0x007E7E7E7E7E7E00
_NOT_H = 0x7F7F7F7F7F7F7F7F
_NOT_A = _u64_to_i64(0xFEFEFEFEFEFEFEFE)
_CORNERS = _u64_to_i64(0x8100000000000081)
_EDGES = _u64_to_i64(0xFF818181818181FF)
_Q0 = 0x000000000F0F0F0F
_Q1 = 0x00000000F0F0F0F0
_Q2 = 0x0F0F0F0F00000000
_Q3 = _u64_to_i64(0xF0F0F0F000000000)


def _lshr(x: torch.Tensor, s: int) -> torch.Tensor:
    return (x >> s) & ((1 << (64 - s)) - 1)


def _popcnt(x: torch.Tensor) -> torch.Tensor:
    x = x - ((x >> 1) & 0x5555555555555555)
    x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
    return (((x * 0x0101010101010101) >> 56) & 0xFF).float()


def _bb_lines(me: torch.Tensor, mask: torch.Tensor, s: int) -> torch.Tensor:
    left = mask & (me << s)
    right = mask & _lshr(me, s)
    for _ in range(5):
        left = left | (mask & (left << s))
        right = right | (mask & _lshr(right, s))
    return (left << s) | _lshr(right, s)


def _bb_moves(me: torch.Tensor, opp: torch.Tensor) -> torch.Tensor:
    empty = ~(me | opp)
    h = opp & _INNER_COLS
    d = opp & _INNER
    return (
        _bb_lines(me, h, 1)
        | _bb_lines(me, opp, 8)
        | _bb_lines(me, d, 7)
        | _bb_lines(me, d, 9)
    ) & empty


def _bb_adj8(x: torch.Tensor) -> torch.Tensor:
    e = (x & _NOT_H) << 1
    w = _lshr(x & _NOT_A, 1)
    h = x | e | w
    return e | w | (h << 8) | _lshr(h, 8)


def global_features(me_u64: torch.Tensor, opp_u64: torch.Tensor) -> torch.Tensor:
    """16 D4-invariant global bitboard features in [0, 1], matching
    ``rust/nnue/src/pattern.rs::global_features_i16`` bit-for-bit."""
    empty = ~(me_u64 | opp_u64)
    my_m = _bb_moves(me_u64, opp_u64)
    op_m = _bb_moves(opp_u64, me_u64)
    my_mob = _popcnt(my_m)
    op_mob = _popcnt(op_m)
    odd_q = (
        (_popcnt(empty & _Q0).long() & 1)
        + (_popcnt(empty & _Q1).long() & 1)
        + (_popcnt(empty & _Q2).long() & 1)
        + (_popcnt(empty & _Q3).long() & 1)
    ).float() / 4.0
    return torch.stack(
        [
            (my_mob / 32.0).clamp(max=1.0),
            (op_mob / 32.0).clamp(max=1.0),
            (4.0 - my_mob.clamp(max=4.0)) / 4.0,
            (4.0 - op_mob.clamp(max=4.0)) / 4.0,
            (my_mob == 0).float(),
            (op_mob == 0).float(),
            _popcnt(my_m & _CORNERS) / 4.0,
            _popcnt(op_m & _CORNERS) / 4.0,
            (_popcnt(my_m & _EDGES) / 16.0).clamp(max=1.0),
            (_popcnt(op_m & _EDGES) / 16.0).clamp(max=1.0),
            (_popcnt(empty & _bb_adj8(opp_u64)) / 32.0).clamp(max=1.0),
            (_popcnt(empty & _bb_adj8(me_u64)) / 32.0).clamp(max=1.0),
            _popcnt(me_u64) / 64.0,
            _popcnt(opp_u64) / 64.0,
            odd_q,
            (_popcnt(empty).long() & 1).float(),
        ],
        dim=1,
    )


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

# Egaroucid-class 12-group pattern set (pat_set=1): replaces corner2x4 with
# corner2x5 (10 sq) and adds triangle10 (10 sq), 50 instances, 143 766 states.
PATTERN_SPECS_V2: list[tuple[str, list[tuple[int, int]], str, list[int] | None]] = [
    s
    if s[0] != "corner2x4"
    else (
        "corner2x5",
        [
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
            (1, 0),
            (1, 1),
            (1, 2),
            (1, 3),
            (1, 4),
        ],
        "d4",
        None,
    )
    for s in PATTERN_SPECS
] + [
    (
        "triangle10",
        [
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 0),
            (1, 1),
            (1, 2),
            (2, 0),
            (2, 1),
            (3, 0),
        ],
        "rot4",
        [0, 4, 7, 9, 1, 5, 8, 2, 6, 3],
    )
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


def build_pattern_tables(pat_set: int = 0):
    """Return canonicalization tables and pattern instances for ``pat_set``."""
    specs = PATTERN_SPECS if pat_set == 0 else PATTERN_SPECS_V2
    inst_squares = []
    inst_group = []
    canon_table = np.zeros((len(specs), MAX_RAW_STATES), dtype=np.int64)
    group_offsets = []
    offset = 0

    for g, (_name, base, mode, mirror) in enumerate(specs):
        length = len(base)
        n_raw = 3**length
        if mirror is None:
            canon_table[g, :n_raw] = np.arange(offset, offset + n_raw, dtype=np.int64)
            group_offsets.append((offset, n_raw))
            offset += n_raw
        else:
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
    """Symmetric pattern NNUE (`PNN1` / `PNN2`) with optional 16 global
    bitboard features and per-phase MLP buckets."""

    def __init__(
        self,
        width: int = 48,
        h1: int = 64,
        h2: int = 32,
        buckets: int = N_BUCKETS,
        pat_set: int = 0,
        global_dim: int = 0,
        pairwise: bool = False,
    ):
        super().__init__()
        if pairwise and width % 2 != 0:
            raise ValueError(f"pairwise requires even width, got {width}")
        inst_sq, inst_grp, canon, group_offsets, total_features = build_pattern_tables(
            pat_set
        )
        self.width = width
        self.h1 = h1
        self.h2 = h2
        self.buckets = buckets
        self.pat_set = pat_set
        self.global_dim = global_dim
        self.pairwise = pairwise
        self.n_pats = len(inst_sq)
        self.total_features = total_features
        self.group_offsets = group_offsets

        self.register_buffer("inst_sq", torch.from_numpy(inst_sq))
        self.register_buffer("inst_grp", torch.from_numpy(inst_grp))
        self.register_buffer("canon_table", torch.from_numpy(canon))
        self.register_buffer(
            "pow3", torch.tensor([3**i for i in range(MAX_PAT_LEN)], dtype=torch.long)
        )
        self.register_buffer("bit_shifts", torch.arange(64, dtype=torch.long))

        self.emb = nn.Embedding(total_features, width)
        nn.init.normal_(self.emb.weight, std=0.05)
        self.emb_bias = nn.Parameter(torch.zeros(width))

        act_dim = width if pairwise else 2 * width
        in_dim = act_dim + global_dim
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
        # Straight-through per-group int8 quantization + Rust's i16 (1/512) rounding.
        chunks = []
        for off, cnt in self.group_offsets:
            g = w[off : off + cnt]
            scale = g.detach().abs().amax().clamp_min(1e-6) / 127.0
            q = (g / scale).round().clamp(-127, 127) * scale
            q = (q * QA).round() / QA
            chunks.append(g + (q - g).detach())
        return torch.cat(chunks, dim=0)

    def _quant_emb_bias(self, fake_quant: bool) -> torch.Tensor:
        b = self.emb_bias
        if not fake_quant:
            return b
        q = (b * QA).round() / QA
        return b + (q - b).detach()

    def forward(
        self,
        me: torch.Tensor,
        opp: torch.Tensor,
        fake_quant: bool = False,
        me_u64: torch.Tensor | None = None,
        opp_u64: torch.Tensor | None = None,
    ):
        """Returns ``(policy_logits (B, 64), value_raw (B,), margin (B,))``."""
        idx_me, idx_opp = self.extract_patterns(me, opp)
        w = self._quant_emb_weight(fake_quant)
        b_emb = self._quant_emb_bias(fake_quant)
        acc_me = (F.embedding_bag(idx_me, w, mode="sum") + b_emb).clamp(0.0, 1.0)
        acc_opp = (F.embedding_bag(idx_opp, w, mode="sum") + b_emb).clamp(0.0, 1.0)
        if self.pairwise:
            hw = self.width // 2
            x = torch.cat(
                (acc_me[:, :hw] * acc_me[:, hw:], acc_opp[:, :hw] * acc_opp[:, hw:]),
                dim=1,
            )
        else:
            x = torch.cat((acc_me.square(), acc_opp.square()), dim=1)
        if self.global_dim == GLOBAL_DIM_V2:
            if me_u64 is None or opp_u64 is None:
                me_u64 = ((me > 0.5).long() << self.bit_shifts).sum(dim=1)
                opp_u64 = ((opp > 0.5).long() << self.bit_shifts).sum(dim=1)
            x = torch.cat((x, global_features(me_u64, opp_u64)), dim=1)

        discs = ((me > 0.5).long() + (opp > 0.5).long()).sum(dim=1)
        d = (discs - 4).clamp(min=0)
        if self.buckets == 8:
            bucket = (d // 8).clamp(0, 7)
        else:
            bucket = (d * self.buckets // 60).clamp(0, self.buckets - 1)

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
    """Write the quantized ``PNN1`` or ``PNN2`` binary read by ``rust/nnue``."""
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

    is_v2 = model.pat_set != 0 or model.global_dim != 0 or model.pairwise
    with open(path, "wb") as f:
        if is_v2:
            flags = 2 if model.pairwise else 0
            f.write(
                struct.pack(
                    "<4sHHHHHHHHI",
                    MAGIC_V2,
                    VERSION_V2,
                    model.width,
                    model.h1,
                    model.h2,
                    model.buckets,
                    model.pat_set,
                    model.global_dim,
                    flags,
                    model.total_features,
                )
            )
        else:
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
        if not is_v2:
            f.write(model.policy.weight.detach().float().cpu().numpy().tobytes())
            f.write(model.policy.bias.detach().float().cpu().numpy().tobytes())

    size_kb = path.stat().st_size / 1024
    return dict(
        bytes=path.stat().st_size,
        kb=round(size_kb, 1),
        scales=scales.tolist(),
        fmt="PNN2 v2 int8-emb" if is_v2 else "PNN1 v1 int8-emb",
    )


def _pack_u64(plane: np.ndarray) -> np.ndarray:
    """Pack ``(N, 64)`` binary float/uint8 into ``(N,)`` uint64 bitboards."""
    bits = (plane.reshape(-1, 64) > 0.5).astype(np.uint8)
    packed = np.packbits(bits, axis=1, bitorder="little")
    return np.ascontiguousarray(packed).view("<u8").reshape(-1)


def _unpack_u64(bits: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    return ((bits.unsqueeze(1) >> shifts) & 1).float()


def _flip_h_u64(x: np.ndarray) -> np.ndarray:
    x = ((x >> np.uint64(1)) & np.uint64(0x5555555555555555)) | (
        (x & np.uint64(0x5555555555555555)) << np.uint64(1)
    )
    x = ((x >> np.uint64(2)) & np.uint64(0x3333333333333333)) | (
        (x & np.uint64(0x3333333333333333)) << np.uint64(2)
    )
    return ((x >> np.uint64(4)) & np.uint64(0x0F0F0F0F0F0F0F0F)) | (
        (x & np.uint64(0x0F0F0F0F0F0F0F0F)) << np.uint64(4)
    )


def _transpose_u64(x: np.ndarray) -> np.ndarray:
    t = (x ^ (x >> np.uint64(7))) & np.uint64(0x00AA00AA00AA00AA)
    x = x ^ t ^ (t << np.uint64(7))
    t = (x ^ (x >> np.uint64(14))) & np.uint64(0x0000CCCC0000CCCC)
    x = x ^ t ^ (t << np.uint64(14))
    t = (x ^ (x >> np.uint64(28))) & np.uint64(0x00000000F0F0F0F0)
    return x ^ t ^ (t << np.uint64(28))


def _split_key(me_u64: np.ndarray, opp_u64: np.ndarray) -> np.ndarray:
    """True D4-invariant hash for train/val splits (no rotated/mirrored leaks)."""
    k1 = np.uint64(0x9E3779B97F4A7C15)
    k2 = np.uint64(0xD1342543DE82EF95)
    out = np.full(len(me_u64), np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    for a0, b0 in (
        (me_u64, opp_u64),
        (_transpose_u64(me_u64), _transpose_u64(opp_u64)),
    ):
        for a1, b1 in ((a0, b0), (a0.byteswap(), b0.byteswap())):
            for a2, b2 in ((a1, b1), (_flip_h_u64(a1), _flip_h_u64(b1))):
                h = (a2 * k1) ^ (b2 * k2)
                h ^= h >> np.uint64(33)
                out = np.minimum(out, h)
    return out


def _expand_paths(specs: list[str]) -> list[Path]:
    paths: list[Path] = []
    for s in specs:
        p = Path(s)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.bin")))
            paths.extend(sorted(p.glob("*.npz")))
        elif any(ch in s for ch in "*?["):
            paths.extend(Path(m) for m in sorted(glob.glob(s)))
        elif p.exists():
            paths.append(p)
    return paths


def _load_ab_shards(
    specs: list[str], lam: float, target_mode: str, val_keys: set[int] | None
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load alpha-beta self-play ``.bin`` shards into train and 1% D4-invariant val."""
    files = [p for p in _expand_paths(specs) if p.suffix == ".bin"]
    if not files:
        raise SystemExit(f"no .bin files matched {specs}")
    chunks = [np.fromfile(p, dtype=AB_RECORD) for p in files]
    data = np.concatenate(chunks)
    me = np.ascontiguousarray(data["me"])
    opp = np.ascontiguousarray(data["opp"])
    score = data["score"].astype(np.float32)
    result = data["result"]

    is_exact = np.abs(score) >= 10000.0
    outcome_valid = result != -128
    res_f = result.astype(np.float32)
    score_tanh = np.tanh(score / 1000.0)
    res_sign = np.sign(res_f)
    exact_diff = np.sign(score) * np.maximum(np.abs(score) - 10000.0, 0.0) / 100.0
    disc_diff = np.where(is_exact, exact_diff, res_f)
    has_mar = (is_exact | outcome_valid).astype(np.uint8)

    if target_mode == "disc":
        # Direct linear disc-diff target (units of 10 discs, so raw*1000 = 100*D).
        # Drop pre-random-move positions whose final disc difference was invalidated.
        keep_valid = has_mar > 0
        me, opp, disc_diff, has_mar, is_exact, outcome_valid = (
            me[keep_valid],
            opp[keep_valid],
            disc_diff[keep_valid],
            has_mar[keep_valid],
            is_exact[keep_valid],
            outcome_valid[keep_valid],
        )
        target = (disc_diff / 10.0).astype(np.float16)
        margin = np.tanh(disc_diff / 16.0).astype(np.float16)
    elif target_mode == "disc_tanh":
        # Smooth disc-difference target in (-1, +1) via tanh(D / 14.0).
        keep_valid = has_mar > 0
        me, opp, disc_diff, has_mar, is_exact, outcome_valid = (
            me[keep_valid],
            opp[keep_valid],
            disc_diff[keep_valid],
            has_mar[keep_valid],
            is_exact[keep_valid],
            outcome_valid[keep_valid],
        )
        target = np.tanh(disc_diff / 14.0).astype(np.float16)
        margin = np.tanh(disc_diff / 16.0).astype(np.float16)
    elif target_mode == "wdl_soft":
        # Blend sign(D) with smooth tanh(D / 14.0) so big wins beat narrow wins.
        soft_res = 0.5 * res_sign + 0.5 * np.tanh(disc_diff / 14.0)
        soft_exact = 0.5 * np.sign(score) + 0.5 * np.tanh(exact_diff / 14.0)
        target = np.where(
            is_exact,
            soft_exact,
            np.where(
                outcome_valid, lam * score_tanh + (1.0 - lam) * soft_res, score_tanh
            ),
        ).astype(np.float16)
        margin = np.where(has_mar > 0, np.tanh(disc_diff / 16.0), 0.0).astype(
            np.float16
        )
    else:
        # Default WDL target: exact win/loss for solved positions, blend in midgame.
        target = np.where(
            is_exact,
            np.sign(score),
            np.where(
                outcome_valid, lam * score_tanh + (1.0 - lam) * res_sign, score_tanh
            ),
        ).astype(np.float16)
        margin = np.where(has_mar > 0, np.tanh(disc_diff / 16.0), 0.0).astype(
            np.float16
        )

    keys = _split_key(me, opp)
    if val_keys:
        not_duel_val = ~np.isin(keys, list(val_keys))
        me, opp, target, margin, has_mar, keys = (
            me[not_duel_val],
            opp[not_duel_val],
            target[not_duel_val],
            margin[not_duel_val],
            has_mar[not_duel_val],
            keys[not_duel_val],
        )

    is_val = (keys % np.uint64(100)) == np.uint64(0)
    # Cap AB validation set at 65 536 positions so periodic eval stays fast.
    val_idx = np.flatnonzero(is_val)
    if len(val_idx) > 65536:
        val_idx = val_idx[:65536]
    tr_mask = ~is_val
    tr = dict(
        me=me[tr_mask],
        opp=opp[tr_mask],
        val=target[tr_mask],
        mar=margin[tr_mask],
        hm=has_mar[tr_mask],
    )
    va = dict(
        me=me[val_idx],
        opp=opp[val_idx],
        val=target[val_idx].astype(np.float32),
    )
    print(
        f"loaded {len(files)} AB shards: train={len(tr['me']):,}, "
        f"ab_val={len(va['me']):,}, exact={is_exact.mean() * 100:.1f}%, "
        f"outcome_valid={outcome_valid.mean() * 100:.1f}%",
        flush=True,
    )
    return tr, va


def _load_sp_npz_shards(
    specs: list[str],
    target_mode: str,
    val_keys: set[int] | None,
    max_positions: int = 0,
) -> dict[str, np.ndarray]:
    """Load GPU ZeroRev 6×48 ``reversi-selfplay`` ``.npz`` shards."""
    files = [p for p in _expand_paths(specs) if p.suffix == ".npz"]
    if not files:
        raise SystemExit(f"no .npz files matched {specs}")
    me_l, opp_l, val_l, mar_l, hm_l = [], [], [], [], []
    total = 0
    for p in files:
        with np.load(p) as z:
            planes = z["planes"]
            outcomes = z["outcomes"].astype(np.float32)
            sv = (
                z["search_values"].astype(np.float32)
                if "search_values" in z.files
                else outcomes
            )
            sv = np.where(np.isfinite(sv), sv, outcomes)
            margins = z["margins"].astype(np.float32)
            me_b = _pack_u64(planes[:, 0])
            opp_b = _pack_u64(planes[:, 1])
            valid_m = np.isfinite(margins)
            disc_d = np.where(valid_m, margins * 64.0, 0.0)
            if target_mode == "disc":
                me_b, opp_b, disc_d = me_b[valid_m], opp_b[valid_m], disc_d[valid_m]
                val_b = (disc_d / 10.0).astype(np.float16)
                mar_b = np.tanh(disc_d / 16.0).astype(np.float16)
                hm_b = np.ones(len(me_b), dtype=np.uint8)
            elif target_mode == "disc_tanh":
                me_b, opp_b, disc_d = me_b[valid_m], opp_b[valid_m], disc_d[valid_m]
                val_b = np.tanh(disc_d / 14.0).astype(np.float16)
                mar_b = np.tanh(disc_d / 16.0).astype(np.float16)
                hm_b = np.ones(len(me_b), dtype=np.uint8)
            elif target_mode == "wdl_soft":
                soft_out = np.where(
                    valid_m, 0.5 * outcomes + 0.5 * np.tanh(disc_d / 14.0), outcomes
                )
                val_b = np.clip(0.5 * sv + 0.5 * soft_out, -1.0, 1.0).astype(np.float16)
                mar_b = np.where(valid_m, np.tanh(disc_d / 16.0), 0.0).astype(
                    np.float16
                )
                hm_b = valid_m.astype(np.uint8)
            else:
                val_b = np.clip(0.5 * sv + 0.5 * outcomes, -1.0, 1.0).astype(np.float16)
                mar_b = np.where(valid_m, np.tanh(disc_d / 16.0), 0.0).astype(
                    np.float16
                )
                hm_b = valid_m.astype(np.uint8)
        me_l.append(me_b)
        opp_l.append(opp_b)
        val_l.append(val_b)
        mar_l.append(mar_b)
        hm_l.append(hm_b)
        total += len(me_b)
        if max_positions and total >= max_positions:
            break
    me = np.concatenate(me_l)
    opp = np.concatenate(opp_l)
    val = np.concatenate(val_l)
    mar = np.concatenate(mar_l)
    hm = np.concatenate(hm_l)
    if val_keys:
        keep = ~np.isin(_split_key(me, opp), list(val_keys))
        me, opp, val, mar, hm = me[keep], opp[keep], val[keep], mar[keep], hm[keep]
    print(
        f"loaded {len(me_l)} GPU MCTS shards: train={len(me):,}",
        flush=True,
    )
    return dict(me=me, opp=opp, val=val, mar=mar, hm=hm)


def train_supervised(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Teacher / MCTS dataset pool (used directly in supervised mode or mixed at
    # `--teacher-frac` when training on alpha-beta self-play data).
    t_me_l, t_opp_l, t_val_l, t_mar_l, t_hm_l = [], [], [], [], []
    val_me = val_opp = val_v = None
    val_keys: set[int] | None = None

    if args.duel:
        d = Path(args.duel)
        print(f"loading duel dataset from {d}...", flush=True)
        x = np.load(d / "x.npy", mmap_mode="r")
        v = np.load(d / "v.npy", mmap_mode="r")
        t = np.load(d / "teacher.npy", mmap_mode="r")
        tr_idx = np.load(d / "train.npy")
        va_idx = np.load(d / "val.npy")

        vx = np.asarray(x[va_idx])
        vme_u64 = _pack_u64(vx[:, 0])
        vopp_u64 = _pack_u64(vx[:, 1])
        val_keys = set(_split_key(vme_u64, vopp_u64).tolist())
        val_me = torch.from_numpy(vme_u64.view(np.int64)).to(device)
        val_opp = torch.from_numpy(vopp_u64.view(np.int64)).to(device)
        val_v = torch.from_numpy(np.asarray(v[va_idx], dtype=np.float32)).to(device)

        if args.target not in ("disc", "disc_tanh"):
            n = len(tr_idx)
            me_b = np.empty(n, dtype=np.uint64)
            opp_b = np.empty(n, dtype=np.uint64)
            val_b = np.empty(n, dtype=np.float16)
            for s in range(0, n, 262144):
                e = min(s + 262144, n)
                idx = tr_idx[s:e]
                xb = np.asarray(x[idx])
                me_b[s:e] = _pack_u64(xb[:, 0])
                opp_b[s:e] = _pack_u64(xb[:, 1])
                tb = np.asarray(t[idx], dtype=np.float32)
                val_b[s:e] = (
                    0.5 * (np.asarray(v[idx], dtype=np.float32) + tb[:, 64])
                ).astype(np.float16)
            t_me_l.append(me_b)
            t_opp_l.append(opp_b)
            t_val_l.append(val_b)
            t_mar_l.append(np.zeros(n, dtype=np.float16))
            t_hm_l.append(np.zeros(n, dtype=np.uint8))
            print(f"loaded duel train={n:,}, val={len(va_idx):,}", flush=True)
        else:
            print(
                f"loaded duel val={len(va_idx):,} (skipping train for {args.target})",
                flush=True,
            )

    if args.replay:
        rp = Path(args.replay)
        print(f"loading replay buffer from {rp}...", flush=True)
        with np.load(rp) as z:
            planes = z["planes"]
            outcomes = z["outcomes"].astype(np.float32)
            margins = z["margins"].astype(np.float32)
            n = len(outcomes)
            me_b = np.empty(n, dtype=np.uint64)
            opp_b = np.empty(n, dtype=np.uint64)
            for s in range(0, n, 262144):
                e = min(s + 262144, n)
                xb = planes[s:e]
                me_b[s:e] = _pack_u64(xb[:, 0])
                opp_b[s:e] = _pack_u64(xb[:, 1])
            valid_m = np.isfinite(margins)
            disc_d = np.where(valid_m, margins * 64.0, 0.0)
            if args.target == "disc":
                me_b, opp_b, disc_d = me_b[valid_m], opp_b[valid_m], disc_d[valid_m]
                val_b = (disc_d / 10.0).astype(np.float16)
                mar_b = np.tanh(disc_d / 16.0).astype(np.float16)
                hm_b = np.ones(len(me_b), dtype=np.uint8)
            elif args.target == "disc_tanh":
                me_b, opp_b, disc_d = me_b[valid_m], opp_b[valid_m], disc_d[valid_m]
                val_b = np.tanh(disc_d / 14.0).astype(np.float16)
                mar_b = np.tanh(disc_d / 16.0).astype(np.float16)
                hm_b = np.ones(len(me_b), dtype=np.uint8)
            elif args.target == "wdl_soft":
                val_b = np.where(
                    valid_m, 0.5 * outcomes + 0.5 * np.tanh(disc_d / 14.0), outcomes
                ).astype(np.float16)
                mar_b = np.where(valid_m, np.tanh(disc_d / 16.0), 0.0).astype(
                    np.float16
                )
                hm_b = valid_m.astype(np.uint8)
            else:
                val_b = outcomes.astype(np.float16)
                mar_b = np.where(valid_m, np.tanh(margins * 4.0), 0.0).astype(
                    np.float16
                )
                hm_b = valid_m.astype(np.uint8)
        if val_keys:
            keep = ~np.isin(_split_key(me_b, opp_b), list(val_keys))
            me_b, opp_b, val_b, mar_b, hm_b = (
                me_b[keep],
                opp_b[keep],
                val_b[keep],
                mar_b[keep],
                hm_b[keep],
            )
        t_me_l.append(me_b)
        t_opp_l.append(opp_b)
        t_val_l.append(val_b)
        t_mar_l.append(mar_b)
        t_hm_l.append(hm_b)
        print(f"loaded replay train={len(me_b):,}", flush=True)

    if args.sp_shards:
        sp = _load_sp_npz_shards(
            args.sp_shards, args.target, val_keys, args.max_sp_positions
        )
        t_me_l.append(sp["me"])
        t_opp_l.append(sp["opp"])
        t_val_l.append(sp["val"])
        t_mar_l.append(sp["mar"])
        t_hm_l.append(sp["hm"])

    ab_pool = None
    ab_val = None
    if args.ab_data:
        ab_tr, ab_va = _load_ab_shards(args.ab_data, args.lam, args.target, val_keys)
        ab_pool = {
            "me": torch.from_numpy(ab_tr["me"].view(np.int64)).to(device),
            "opp": torch.from_numpy(ab_tr["opp"].view(np.int64)).to(device),
            "val": torch.from_numpy(ab_tr["val"]).to(device),
            "mar": torch.from_numpy(ab_tr["mar"]).to(device),
            "hm": torch.from_numpy(ab_tr["hm"]).to(device),
        }
        ab_val = {
            "me": torch.from_numpy(ab_va["me"].view(np.int64)).to(device),
            "opp": torch.from_numpy(ab_va["opp"].view(np.int64)).to(device),
            "val": torch.from_numpy(ab_va["val"]).to(device),
        }

    teacher_pool = None
    if t_me_l:
        teacher_pool = {
            "me": torch.from_numpy(np.concatenate(t_me_l).view(np.int64)).to(device),
            "opp": torch.from_numpy(np.concatenate(t_opp_l).view(np.int64)).to(device),
            "val": torch.from_numpy(np.concatenate(t_val_l)).to(device),
            "mar": torch.from_numpy(np.concatenate(t_mar_l)).to(device),
            "hm": torch.from_numpy(np.concatenate(t_hm_l)).to(device),
        }
        print(f"teacher/MCTS pool on {device}: {len(teacher_pool['me']):,}", flush=True)

    if ab_pool is None and teacher_pool is None:
        raise SystemExit(
            "need at least one of --ab-data, --duel, --replay, --sp-shards"
        )

    pat_set = getattr(args, "pat_set", 0)
    global_dim = GLOBAL_DIM_V2 if getattr(args, "global_feats", False) else 0
    pairwise = getattr(args, "pairwise", False)
    model = PatternNnue(
        args.width, args.h1, args.h2, args.buckets, pat_set, global_dim, pairwise
    ).to(device)
    if args.init:
        ckpt = torch.load(args.init, map_location=device, weights_only=True)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(sd, strict=False)
        print(f"initialized weights from {args.init}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"PatternNnue(pat_set={pat_set}, n_pats={model.n_pats}, "
        f"feats={model.total_features:,}, global={global_dim}, "
        f"pairwise={pairwise}, width={args.width}, h1={args.h1}, h2={args.h2}, "
        f"buckets={args.buckets}) params={n_params:,} target={args.target} "
        f"loss={args.loss} lam={args.lam} teacher_frac={args.teacher_frac}",
        flush=True,
    )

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

    def eval_split(me_s, opp_s, v_s, fake_quant: bool, linear: bool = False) -> float:
        mses = []
        with torch.no_grad():
            for s in range(0, len(me_s), 4096):
                e = min(s + 4096, len(me_s))
                me = _unpack_u64(me_s[s:e], shifts)
                opp = _unpack_u64(opp_s[s:e], shifts)
                _, vraw, _ = model(
                    me, opp, fake_quant=fake_quant, me_u64=me_s[s:e], opp_u64=opp_s[s:e]
                )
                pred = vraw.float() if linear else torch.tanh(vraw.float())
                mses.append(F.mse_loss(pred, v_s[s:e]))
        return torch.stack(mses).mean().item()

    def evaluate(fake_quant: bool = True):
        model.eval()
        out_m = {}
        if val_me is not None:
            out_m["duel_mse"] = round(eval_split(val_me, val_opp, val_v, fake_quant), 5)
        if ab_val is not None:
            out_m["ab_mse"] = round(
                eval_split(
                    ab_val["me"],
                    ab_val["opp"],
                    ab_val["val"],
                    fake_quant,
                    linear=(args.target == "disc"),
                ),
                5,
            )
        model.train()
        return out_m

    def sample_batch(perm: torch.Tensor):
        if ab_pool is not None and teacher_pool is not None and args.teacher_frac > 0:
            n_t = int(round(args.batch * args.teacher_frac))
            n_a = args.batch - n_t
            ia = torch.randint(len(ab_pool["me"]), (n_a,), generator=rng, device=device)
            it = torch.randint(
                len(teacher_pool["me"]), (n_t,), generator=rng, device=device
            )
            me_b = torch.cat((ab_pool["me"][ia], teacher_pool["me"][it]))
            opp_b = torch.cat((ab_pool["opp"][ia], teacher_pool["opp"][it]))
            v = torch.cat((ab_pool["val"][ia], teacher_pool["val"][it])).float()
            mar = torch.cat((ab_pool["mar"][ia], teacher_pool["mar"][it])).float()
            hm = torch.cat((ab_pool["hm"][ia], teacher_pool["hm"][it])) > 0
        else:
            pool = ab_pool if ab_pool is not None else teacher_pool
            assert pool is not None
            idx = torch.randint(
                len(pool["me"]), (args.batch,), generator=rng, device=device
            )
            me_b = pool["me"][idx]
            opp_b = pool["opp"][idx]
            v = pool["val"][idx].float()
            mar = pool["mar"][idx].float()
            hm = pool["hm"][idx] > 0
        me = _unpack_u64(me_b, shifts)[:, perm]
        opp = _unpack_u64(opp_b, shifts)[:, perm]
        return me, opp, me_b, opp_b, v, mar, hm

    start = time.monotonic()
    best = math.inf
    qat_start = int(args.steps * args.qat_frac)

    for step in range(args.steps + 1):
        fake_quant = step >= qat_start
        if step > 0:
            cos = 0.5 * (1.0 + math.cos(math.pi * step / args.steps))
            lr_mult = 0.05 + 0.95 * cos
            opt.param_groups[0]["lr"] = args.lr * 2.0 * lr_mult
            opt.param_groups[1]["lr"] = args.lr * lr_mult

            me, opp, me_b, opp_b, v, mar, hm = sample_batch(syms[step % 8])
            with torch.autocast(
                device, dtype=torch.bfloat16, enabled=(device == "cuda")
            ):
                _, vraw, mhat = model(
                    me, opp, fake_quant=fake_quant, me_u64=me_b, opp_u64=opp_b
                )
            vf = vraw.float()
            if args.target == "disc":
                val_loss = F.huber_loss(vf, v, delta=2.0)
            elif args.loss == "bce":
                # tanh(x) = 2*sigmoid(2x) - 1; BCE avoids vanishing gradients.
                val_loss = F.binary_cross_entropy_with_logits(
                    2.0 * vf, (0.5 * (v + 1.0)).clamp(0.0, 1.0)
                )
            else:
                val_loss = F.mse_loss(torch.tanh(vf), v)
            if hm.any() and args.margin_weight > 0:
                mar_loss = F.mse_loss(torch.tanh(mhat.float()[hm]), mar[hm])
            else:
                mar_loss = torch.zeros((), device=device)
            loss = 2.0 * val_loss + args.margin_weight * mar_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        if step in (0, 500, 1000) or step % 2000 == 0 or step == args.steps:
            # Always evaluate quantized so selection matches Rust export.
            ev = evaluate(fake_quant=True)
            row = dict(
                step=step,
                seconds=round(time.monotonic() - start, 1),
                qat=fake_quant,
                **ev,
            )
            print(json.dumps(row), flush=True)
            metric_key = "ab_mse" if "ab_mse" in ev else "duel_mse"
            score = ev.get(metric_key, math.inf)
            improved = score < best and (step > 0 or not args.init)
            fallback_final = not ev and step == args.steps
            if improved or fallback_final:
                best = score
                info = export_pnn1(model, out)
                torch.save(
                    dict(
                        model=model.state_dict(),
                        config=dict(
                            width=args.width,
                            h1=args.h1,
                            h2=args.h2,
                            buckets=args.buckets,
                            pat_set=pat_set,
                            global_dim=global_dim,
                            pairwise=pairwise,
                            target=args.target,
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
                    loss=ev.get("duel_mse", ev.get("ab_mse", 0.0)),
                    validation=ev,
                    architecture=(
                        f"PatternNnue({model.n_pats} pats, "
                        f"{model.total_features} states, "
                        f"global={global_dim}, "
                        f"{'pairwise, ' if pairwise else ''}W={args.width}, "
                        f"H1={args.h1}, H2={args.h2}, {args.buckets} buckets)"
                    ),
                    format=info["fmt"],
                    size_kb=info["kb"],
                )
                out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")

    ev_q = evaluate(fake_quant=True)
    print("final quantized eval:", json.dumps(ev_q), flush=True)
    return ev_q


def _run_json(cmd: list[str]) -> dict:
    print("$ " + " ".join(cmd), flush=True)
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def _run_proxy(proxy_bin: str, proxy_data: str, net_path: Path) -> dict:
    cmd = [proxy_bin, "score", "--data", proxy_data, str(net_path)]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    line = out.strip().splitlines()[-1].split()
    return dict(
        wld_pct=float(line[1].rstrip("%")),
        mse=float(line[2]),
        corr_d=float(line[3]),
        rmse_d=float(line[4]),
        ns_ev=float(line[5]),
    )


def _pool_matches(m1: dict, m2: dict) -> dict:
    g1, g2 = float(m1["games"]), float(m2["games"])
    g = g1 + g2
    s = (m1["score"] * g1 + m2["score"] * g2) / g
    # Approximate SE from combined pair count (conservative binomial SE per game).
    se = math.sqrt(max(s * (1.0 - s), 1e-6) / g)

    def elo(p: float) -> float:
        return -400.0 * math.log10(1.0 / min(max(p, 1e-3), 1.0 - 1e-3) - 1.0)

    return dict(
        games=int(g),
        score=round(s, 4),
        elo=round(elo(s), 1),
        elo_lo=round(elo(s - 1.96 * se), 1),
        elo_hi=round(elo(s + 1.96 * se), 1),
    )


# A generation with this score against the best network becomes the best.
PROMOTE_SCORE = 0.495


def _finished_generations(run: Path) -> int:
    """The last generation of the loop that is complete (`gen<N>.done`)."""
    done = {int(p.stem[3:]) for p in run.glob("gen[0-9][0-9][0-9].done")}
    marked = run / "done-markers"
    if not marked.exists():
        # A run from before the markers. The old loop started a generation
        # only after the one before it, so all but the last are complete. The
        # last is complete if the log has its match against the anchor and
        # its promotion, or a score against the best that needs no promotion.
        exported = {int(p.stem[3:]) for p in run.glob("gen[0-9][0-9][0-9].bin")}
        last = max(exported, default=0)
        rows: dict[str, dict] = {}
        log = run / "log.jsonl"
        for line in log.read_text().splitlines() if log.exists() else []:
            try:
                row = json.loads(line)
            except ValueError:  # the write of the last record did not finish
                continue
            if row.get("gen") == last:
                rows[row.get("kind", "")] = row
        last_done = "vs_anchor" in rows and (
            "promote" in rows
            or rows.get("vs_best", {}).get("score", 1.0) < PROMOTE_SCORE
        )
        for g in exported:
            if 0 < g < last or (g == last and last_done):
                (run / f"gen{g:03d}.done").write_text("ok\n")
                done.add(g)
        marked.write_text("ok\n")
    return max(done, default=0)


def run_loop(args):
    """Multi-generation alpha-beta self-play → train → proxy → gate loop."""
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    logfile = open(run / "log.jsonl", "a")  # noqa: SIM115

    def record(row: dict):
        logfile.write(json.dumps(row) + "\n")
        logfile.flush()
        print("LOOP:", json.dumps(row), flush=True)

    gen0_bin = run / "gen000.bin"
    gen0_pt = run / "gen000.pt"
    if not gen0_bin.exists():
        shutil.copy2(args.init_bin, gen0_bin)
        if args.init_pt and Path(args.init_pt).exists():
            shutil.copy2(args.init_pt, gen0_pt)
    best_bin = run / "best.bin"
    best_pt = run / "best.pt"
    if not best_bin.exists():
        shutil.copy2(gen0_bin, best_bin)
        if gen0_pt.exists():
            shutil.copy2(gen0_pt, best_pt)

    gen = _finished_generations(run)
    if args.proxy_bin and args.proxy_data and gen == 0:
        record(
            dict(
                gen=0,
                kind="proxy",
                **_run_proxy(args.proxy_bin, args.proxy_data, best_bin),
            )
        )

    while gen < args.gens:
        data_file = run / f"data{gen:03d}.bin"
        if not data_file.exists():
            tmp = data_file.with_suffix(".tmp")
            sp_cmd = [
                args.selfplay_bin,
                "--weights",
                str(best_bin),
                "--out",
                str(tmp),
                "--games",
                str(args.games),
                "--depth",
                str(args.depth),
                "--threads",
                str(args.threads),
                "--solve-empties",
                str(args.solve_empties),
                "--keep-solved",
                str(args.keep_solved),
                "--random-plies",
                args.random_plies,
                "--standard-frac",
                str(args.standard_frac),
                "--midgame-rand",
                str(args.midgame_rand),
                "--seed",
                str(args.seed + gen * 1_000_000),
            ]
            stats = _run_json(sp_cmd)
            tmp.replace(data_file)
            record(dict(gen=gen, kind="selfplay", **stats))

        # Sliding window of recent loop generations + optional seed AB data.
        win_files = [
            str(run / f"data{g:03d}.bin")
            for g in range(max(0, gen - args.window + 1), gen + 1)
            if (run / f"data{g:03d}.bin").exists()
        ]
        if args.seed_ab_data and gen < args.seed_ab_gens:
            win_files = list(args.seed_ab_data) + win_files

        nxt_bin = run / f"gen{gen + 1:03d}.bin"
        nxt_pt = run / f"gen{gen + 1:03d}.pt"
        for stale in (nxt_bin, nxt_pt, nxt_bin.with_suffix(".json")):
            if stale.exists():
                stale.unlink()
        train_args = argparse.Namespace(
            replay=args.replay,
            duel=args.duel,
            ab_data=win_files,
            sp_shards=args.sp_shards,
            max_sp_positions=args.max_sp_positions,
            init=best_pt if (not args.from_scratch and best_pt.exists()) else None,
            out=nxt_bin,
            width=args.width,
            h1=args.h1,
            h2=args.h2,
            buckets=args.buckets,
            pat_set=args.pat_set,
            global_feats=args.global_feats,
            pairwise=args.pairwise,
            steps=args.steps,
            batch=args.batch,
            lr=args.lr,
            emb_wd=args.emb_wd,
            lam=args.lam,
            teacher_frac=args.teacher_frac,
            margin_weight=args.margin_weight,
            qat_frac=args.qat_frac,
            target=args.target,
            loss=args.loss,
            seed=args.seed + gen + 1,
        )
        t0 = time.monotonic()
        ev = train_supervised(train_args)
        record(
            dict(
                gen=gen + 1,
                kind="train",
                seconds=round(time.monotonic() - t0, 1),
                n_ab_files=len(win_files),
                **ev,
            )
        )

        if args.proxy_bin and args.proxy_data:
            px = _run_proxy(args.proxy_bin, args.proxy_data, nxt_bin)
            record(dict(gen=gen + 1, kind="proxy", **px))

        # Gate against current best and against fixed anchor (v3.1).
        m_prev = _run_json(
            [
                args.match_bin,
                f"ab:{nxt_bin}",
                f"ab:{best_bin}",
                "--ms",
                str(args.match_ms),
                "--threads",
                "1",
                "--pairs",
                str(args.match_pairs),
                "--parallel",
                str(args.match_parallel),
                "--seed",
                str(20000 + gen * 1000),
            ]
        )
        record(dict(gen=gen + 1, kind="vs_best", **m_prev))

        m_anc = _run_json(
            [
                args.match_bin,
                f"ab:{nxt_bin}",
                f"ab:{args.anchor}",
                "--ms",
                str(args.match_ms),
                "--threads",
                "1",
                "--pairs",
                str(args.match_pairs),
                "--parallel",
                str(args.match_parallel),
                "--seed",
                str(30000 + gen * 1000),
            ]
        )
        record(dict(gen=gen + 1, kind="vs_anchor", **m_anc))

        # Auto-extend promising anchor matches (>= 52%) to 1000 pooled games.
        if m_anc["score"] >= 0.52 and args.extend_pairs > 0:
            m_ext = _run_json(
                [
                    args.match_bin,
                    f"ab:{nxt_bin}",
                    f"ab:{args.anchor}",
                    "--ms",
                    str(args.match_ms),
                    "--threads",
                    "1",
                    "--pairs",
                    str(args.extend_pairs),
                    "--parallel",
                    str(args.match_parallel),
                    "--seed",
                    str(40000 + gen * 1000),
                ]
            )
            pooled = _pool_matches(m_anc, m_ext)
            record(dict(gen=gen + 1, kind="vs_anchor_1000", **pooled))

        # Promote if not weaker than current best (avoids regressing data gen).
        if m_prev["score"] >= PROMOTE_SCORE:
            # The copies are made first and renamed together, so a stop
            # does not leave a network with the checkpoint of a different one.
            pairs = [(nxt_bin, best_bin)]
            if nxt_pt.exists():
                pairs.append((nxt_pt, best_pt))
            for src, dst in pairs:
                shutil.copy2(src, dst.with_name(dst.name + ".tmp"))
            for _, dst in pairs:
                dst.with_name(dst.name + ".tmp").replace(dst)
            record(dict(gen=gen + 1, kind="promote", score=m_prev["score"]))

        (run / f"gen{gen + 1:03d}.done").write_text("ok\n")
        gen += 1


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--replay", type=Path, help="ZeroRev replay_buffer.npz")
    tr.add_argument("--duel", type=Path, help="duel-HouPeA directory")
    tr.add_argument(
        "--ab-data",
        nargs="+",
        help="alpha-beta self-play .bin files, globs, or directories",
    )
    tr.add_argument(
        "--sp-shards",
        nargs="+",
        help="GPU ZeroRev 6x48 replay_spool .npz files, globs, or directories",
    )
    tr.add_argument("--max-sp-positions", type=int, default=0)
    tr.add_argument("--init", type=Path, help="initial .pt checkpoint for fine-tuning")
    tr.add_argument("--out", type=Path, required=True)
    tr.add_argument("--width", type=int, default=48)
    tr.add_argument("--h1", type=int, default=64)
    tr.add_argument("--h2", type=int, default=32)
    tr.add_argument("--buckets", type=int, default=N_BUCKETS)
    tr.add_argument("--pat-set", type=int, default=0, choices=(0, 1))
    tr.add_argument("--global-feats", action="store_true")
    tr.add_argument("--pairwise", action="store_true")
    tr.add_argument("--steps", type=int, default=30000)
    tr.add_argument("--batch", type=int, default=4096)
    tr.add_argument("--lr", type=float, default=1.5e-3)
    tr.add_argument("--emb-wd", type=float, default=5e-4)
    tr.add_argument("--lam", type=float, default=0.65)
    tr.add_argument("--teacher-frac", type=float, default=0.15)
    tr.add_argument("--margin-weight", type=float, default=0.25)
    tr.add_argument("--qat-frac", type=float, default=0.65)
    tr.add_argument(
        "--target", choices=("wdl", "wdl_soft", "disc", "disc_tanh"), default="wdl"
    )
    tr.add_argument("--loss", choices=("mse", "bce"), default="mse")
    tr.add_argument("--seed", type=int, default=42)

    lo = sub.add_parser("loop")
    lo.add_argument("--run", required=True)
    lo.add_argument("--init-bin", type=Path, required=True)
    lo.add_argument("--init-pt", type=Path)
    lo.add_argument("--anchor", type=Path, required=True)
    lo.add_argument("--selfplay-bin", required=True)
    lo.add_argument("--match-bin", required=True)
    lo.add_argument("--proxy-bin")
    lo.add_argument("--proxy-data")
    lo.add_argument("--replay", type=Path)
    lo.add_argument("--duel", type=Path)
    lo.add_argument("--sp-shards", nargs="+")
    lo.add_argument("--max-sp-positions", type=int, default=0)
    lo.add_argument("--seed-ab-data", nargs="+")
    lo.add_argument("--seed-ab-gens", type=int, default=2)
    lo.add_argument("--gens", type=int, default=10)
    lo.add_argument("--games", type=int, default=65000)
    lo.add_argument("--depth", type=int, default=6)
    lo.add_argument("--solve-empties", type=int, default=18)
    lo.add_argument("--keep-solved", type=float, default=0.45)
    lo.add_argument("--random-plies", default="4..16")
    lo.add_argument("--standard-frac", type=float, default=0.15)
    lo.add_argument("--midgame-rand", type=float, default=0.05)
    lo.add_argument("--threads", type=int, default=40)
    lo.add_argument("--window", type=int, default=6)
    lo.add_argument("--from-scratch", action="store_true")
    lo.add_argument("--width", type=int, default=48)
    lo.add_argument("--h1", type=int, default=64)
    lo.add_argument("--h2", type=int, default=32)
    lo.add_argument("--buckets", type=int, default=N_BUCKETS)
    lo.add_argument("--pat-set", type=int, default=0, choices=(0, 1))
    lo.add_argument("--global-feats", action="store_true")
    lo.add_argument("--pairwise", action="store_true")
    lo.add_argument("--steps", type=int, default=30000)
    lo.add_argument("--batch", type=int, default=4096)
    lo.add_argument("--lr", type=float, default=6e-4)
    lo.add_argument("--emb-wd", type=float, default=8e-4)
    lo.add_argument("--lam", type=float, default=0.50)
    lo.add_argument("--teacher-frac", type=float, default=0.15)
    lo.add_argument("--margin-weight", type=float, default=0.25)
    lo.add_argument("--qat-frac", type=float, default=0.65)
    lo.add_argument(
        "--target", choices=("wdl", "wdl_soft", "disc", "disc_tanh"), default="wdl"
    )
    lo.add_argument("--loss", choices=("mse", "bce"), default="mse")
    lo.add_argument("--match-ms", type=int, default=100)
    lo.add_argument("--match-pairs", type=int, default=100)
    lo.add_argument("--match-parallel", type=int, default=16)
    lo.add_argument("--extend-pairs", type=int, default=400)
    lo.add_argument("--seed", type=int, default=1000)

    a = p.parse_args()
    if a.cmd == "train":
        train_supervised(a)
    else:
        run_loop(a)


if __name__ == "__main__":
    main()
