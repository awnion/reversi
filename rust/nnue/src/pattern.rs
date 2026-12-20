//! Pattern-NNUE (`PNN1` / `PNN2`): Edax-style symmetric pattern feature
//! transformer (11 groups / 46 instances / 61 389 states in `PNN1`, or
//! 12 groups / 50 instances / 143 766 states with `corner2x5` + `triangle10`
//! in `PNN2`) + dual-perspective `i16` SCReLU accumulators + optional 16
//! D4-invariant global bitboard features + per-phase quantized `i16` MLP heads.
//!
//! Pattern definitions, rotations, mirror canonicalization and global features
//! match `python/train/pattern_nnue.py` bit-for-bit.

use crate::board::CORNERS;
use crate::board::moves;
use crate::board::play;

const MAGIC_V1: &[u8; 4] = b"PNN1";
const MAGIC_V2: &[u8; 4] = b"PNN2";
const VERSION_V1: u16 = 1;
const VERSION_V2: u16 = 2;
const N_GROUPS_V1: usize = 11;
const N_GROUPS_V2: usize = 12;
const MAX_GROUPS: usize = 12;
pub const N_PATS_V1: usize = 46;
pub const N_PATS_V2: usize = 50;
pub const MAX_PATS: usize = 50;
const GLOBAL_DIM_V2: usize = 16;
const MAX_PAT_LEN: usize = 10;
const MAX_SQ_PATS: usize = 12;
const MAX_RAW: usize = 59_049; // 3^10
const MAX_W: usize = 128;
const MAX_H1: usize = 256;
const MAX_H2: usize = 128;

const NOT_H: u64 = 0x7F7F_7F7F_7F7F_7F7F;
const NOT_A: u64 = 0xFEFE_FEFE_FEFE_FEFE;
const EDGES: u64 = 0xFF81_8181_8181_81FF;
const QUADS: [u64; 4] =
    [0x0000_0000_0F0F_0F0F, 0x0000_0000_F0F0_F0F0, 0x0F0F_0F0F_0000_0000, 0xF0F0_F0F0_0000_0000];

/// Fixed-point scale for `i16` pattern accumulators (`1.0 == 512`, range `±64`).
const QA: f32 = 512.;
const QA_I16: i16 = 512;
/// Scale of quantized SCReLU outputs (`0..=1024`): `(v² + 128) >> 8`.
const Q_ACT: f32 = 1024.;
const SCRELU_SHIFT: u32 = 8;
const SCRELU_ROUND: i32 = 1 << (SCRELU_SHIFT - 1);

/// Quantization targets for `fc1` and `fc2` weights in `i16`.
/// `fc1`: `1024 * 2048 * 256 = 536M < i32::MAX`.
/// `fc2`: `16000 * 1024 * 128 = 2.09B < i32::MAX`.
const QW1_MAX: f32 = 2048.;
const QW2_MAX: f32 = 1024.;
const H1_Q_MAX: i32 = 16_000;

#[derive(Clone, Copy)]
enum Sym {
    Rot4,
    Rot2,
    D4,
}

#[derive(Clone, Copy)]
struct GroupSpec {
    base: &'static [(usize, usize)],
    sym: Sym,
    mirror: Option<&'static [usize]>,
}

const SPECS_V1: [GroupSpec; N_GROUPS_V1] = [
    GroupSpec {
        base: &[(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (1, 1), (1, 6)],
        sym: Sym::Rot4,
        mirror: Some(&[7, 6, 5, 4, 3, 2, 1, 0, 9, 8]),
    },
    GroupSpec {
        base: &[(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)],
        sym: Sym::Rot4,
        mirror: Some(&[0, 3, 6, 1, 4, 7, 2, 5, 8]),
    },
    GroupSpec {
        base: &[(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3)],
        sym: Sym::D4,
        mirror: None,
    },
    GroupSpec {
        base: &[(1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7)],
        sym: Sym::Rot4,
        mirror: Some(&[7, 6, 5, 4, 3, 2, 1, 0]),
    },
    GroupSpec {
        base: &[(2, 0), (2, 1), (2, 2), (2, 3), (2, 4), (2, 5), (2, 6), (2, 7)],
        sym: Sym::Rot4,
        mirror: Some(&[7, 6, 5, 4, 3, 2, 1, 0]),
    },
    GroupSpec {
        base: &[(3, 0), (3, 1), (3, 2), (3, 3), (3, 4), (3, 5), (3, 6), (3, 7)],
        sym: Sym::Rot4,
        mirror: Some(&[7, 6, 5, 4, 3, 2, 1, 0]),
    },
    GroupSpec {
        base: &[(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7)],
        sym: Sym::Rot2,
        mirror: Some(&[7, 6, 5, 4, 3, 2, 1, 0]),
    },
    GroupSpec {
        base: &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)],
        sym: Sym::Rot4,
        mirror: Some(&[6, 5, 4, 3, 2, 1, 0]),
    },
    GroupSpec {
        base: &[(0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 7)],
        sym: Sym::Rot4,
        mirror: Some(&[5, 4, 3, 2, 1, 0]),
    },
    GroupSpec {
        base: &[(0, 3), (1, 4), (2, 5), (3, 6), (4, 7)],
        sym: Sym::Rot4,
        mirror: Some(&[4, 3, 2, 1, 0]),
    },
    GroupSpec {
        base: &[(0, 4), (1, 5), (2, 6), (3, 7)],
        sym: Sym::Rot4,
        mirror: Some(&[3, 2, 1, 0]),
    },
];

/// Egaroucid-class 12-group pattern set: replaces `corner2x4` (8 sq) with
/// `corner2x5` (10 sq) and adds `triangle10` (10 sq, 4 diagonal-symmetric corners).
const SPECS_V2: [GroupSpec; N_GROUPS_V2] = [
    SPECS_V1[0],
    SPECS_V1[1],
    GroupSpec {
        base: &[(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 0), (1, 1), (1, 2), (1, 3), (1, 4)],
        sym: Sym::D4,
        mirror: None,
    },
    SPECS_V1[3],
    SPECS_V1[4],
    SPECS_V1[5],
    SPECS_V1[6],
    SPECS_V1[7],
    SPECS_V1[8],
    SPECS_V1[9],
    SPECS_V1[10],
    GroupSpec {
        base: &[(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (3, 0)],
        sym: Sym::Rot4,
        mirror: Some(&[0, 4, 7, 9, 1, 5, 8, 2, 6, 3]),
    },
];

const POW3: [u16; MAX_PAT_LEN] = [1, 3, 9, 27, 81, 243, 729, 2187, 6561, 19683];

fn rot90(coords: &[(usize, usize)], k: usize) -> Vec<(usize, usize)> {
    let mut out = coords.to_vec();
    for _ in 0..k {
        for p in &mut out {
            *p = (p.1, 7 - p.0);
        }
    }
    out
}

/// Precomputed flat lookup tables for `PatternNnue`.
struct Tables {
    /// Inline list of `(pat_id, pow3_weight)` for each square `0..64`.
    sq_pats: [[(u8, u16); MAX_SQ_PATS]; 64],
    sq_pat_len: [u8; 64],
    /// Flat offset into `canon0`/`canon1` for each pattern instance.
    inst_canon_base: [usize; MAX_PATS],
    n_pats: usize,
    n_groups: usize,
    /// Flat canonical embedding offset (`feature_id * width`) for perspective 0
    /// (`empty=0, side0=1, side1=2`) and perspective 1 (`empty=0, side1=1, side0=2`).
    canon0: Vec<u32>,
    canon1: Vec<u32>,
    group_offsets: [(usize, usize); MAX_GROUPS],
    total_features: usize,
}

fn build_tables(width: usize, pat_set: u16) -> Result<Tables, String> {
    let specs: &[GroupSpec] = match pat_set {
        0 => &SPECS_V1,
        1 => &SPECS_V2,
        _ => return Err(format!("unsupported pattern set {pat_set}")),
    };
    let mut sq_pats = [[(0u8, 0u16); MAX_SQ_PATS]; 64];
    let mut sq_pat_len = [0u8; 64];
    let mut inst_canon_base = [0usize; MAX_PATS];
    let mut canon0 = Vec::new();
    let mut canon1 = Vec::new();
    let mut group_offsets = [(0usize, 0usize); MAX_GROUPS];
    let mut offset = 0usize;
    let mut pat_id = 0usize;

    for (g, spec) in specs.iter().enumerate() {
        let len = spec.base.len();
        let n_raw = 3usize.pow(len as u32);
        let canon_base = canon0.len();
        let mut c0 = vec![0u32; n_raw];
        if let Some(mirror) = spec.mirror {
            let mut keys = Vec::with_capacity(n_raw);
            for raw in 0..n_raw {
                let mut d = [0usize; MAX_PAT_LEN];
                let mut rem = raw;
                for slot in d.iter_mut().take(len) {
                    *slot = rem % 3;
                    rem /= 3;
                }
                let mut rev = 0usize;
                for (i, &m) in mirror.iter().enumerate() {
                    rev += d[m] * usize::from(POW3[i]);
                }
                keys.push(raw.min(rev));
            }
            let mut uniq = keys.clone();
            uniq.sort_unstable();
            uniq.dedup();
            for (raw, &k) in keys.iter().enumerate() {
                let id = uniq.binary_search(&k).unwrap();
                c0[raw] = (offset + id) as u32;
            }
            group_offsets[g] = (offset, uniq.len());
            offset += uniq.len();
        } else {
            for (raw, slot) in c0.iter_mut().enumerate() {
                *slot = (offset + raw) as u32;
            }
            group_offsets[g] = (offset, n_raw);
            offset += n_raw;
        }

        // Perspective-1 canonical index: swap ternary digits 1 <-> 2.
        let mut c1 = vec![0u32; n_raw];
        for (raw, slot) in c1.iter_mut().enumerate() {
            let mut rem = raw;
            let mut flipped = 0usize;
            for &p3 in POW3.iter().take(len) {
                let dig = rem % 3;
                rem /= 3;
                let fd = match dig {
                    1 => 2,
                    2 => 1,
                    _ => 0,
                };
                flipped += fd * usize::from(p3);
            }
            *slot = c0[flipped];
        }
        // Pre-multiply by `width` so `play()` indexes `emb` directly.
        let w = width as u32;
        canon0.extend(c0.into_iter().map(|id| id * w));
        canon1.extend(c1.into_iter().map(|id| id * w));

        let orientations: Vec<Vec<(usize, usize)>> = match spec.sym {
            Sym::Rot4 => (0..4).map(|k| rot90(spec.base, k)).collect(),
            Sym::Rot2 => (0..2).map(|k| rot90(spec.base, k)).collect(),
            Sym::D4 => {
                let tr: Vec<(usize, usize)> = spec.base.iter().map(|&(r, c)| (c, r)).collect();
                (0..4).map(|k| rot90(spec.base, k)).chain((0..4).map(|k| rot90(&tr, k))).collect()
            }
        };
        for coords in orientations {
            for (i, &(r, c)) in coords.iter().enumerate() {
                let sq = r * 8 + c;
                let idx = usize::from(sq_pat_len[sq]);
                assert!(idx < MAX_SQ_PATS, "square {sq} exceeds MAX_SQ_PATS");
                sq_pats[sq][idx] = (pat_id as u8, POW3[i]);
                sq_pat_len[sq] = (idx + 1) as u8;
            }
            inst_canon_base[pat_id] = canon_base;
            pat_id += 1;
        }
    }
    let expected_pats = if pat_set == 0 { N_PATS_V1 } else { N_PATS_V2 };
    assert_eq!(pat_id, expected_pats);
    assert!(MAX_RAW >= 3usize.pow(MAX_PAT_LEN as u32));
    Ok(Tables {
        sq_pats,
        sq_pat_len,
        inst_canon_base,
        n_pats: pat_id,
        n_groups: specs.len(),
        canon0,
        canon1,
        group_offsets,
        total_features: offset,
    })
}

#[inline(always)]
fn adj8(x: u64) -> u64 {
    let e = (x & NOT_H) << 1;
    let w = (x & NOT_A) >> 1;
    let h = x | e | w;
    e | w | (h << 8) | (h >> 8)
}

/// 16 D4-invariant global bitboard features quantized to `0..=1024` (`Q_ACT`),
/// matching `python/train/pattern_nnue.py::global_features` bit-for-bit.
#[inline(always)]
fn global_features_i16(me: u64, opp: u64) -> [i16; GLOBAL_DIM_V2] {
    let empty = !(me | opp);
    let my_m = moves(me, opp);
    let op_m = moves(opp, me);
    let my_mob = my_m.count_ones();
    let op_mob = op_m.count_ones();
    let odd_q = ((empty & QUADS[0]).count_ones() & 1)
        + ((empty & QUADS[1]).count_ones() & 1)
        + ((empty & QUADS[2]).count_ones() & 1)
        + ((empty & QUADS[3]).count_ones() & 1);
    [
        (my_mob.min(32) * 32) as i16,
        (op_mob.min(32) * 32) as i16,
        ((4 - my_mob.min(4)) * 256) as i16,
        ((4 - op_mob.min(4)) * 256) as i16,
        if my_mob == 0 { 1024 } else { 0 },
        if op_mob == 0 { 1024 } else { 0 },
        ((my_m & CORNERS).count_ones() * 256) as i16,
        ((op_m & CORNERS).count_ones() * 256) as i16,
        ((my_m & EDGES).count_ones().min(16) * 64) as i16,
        ((op_m & EDGES).count_ones().min(16) * 64) as i16,
        ((empty & adj8(opp)).count_ones().min(32) * 32) as i16,
        ((empty & adj8(me)).count_ones().min(32) * 32) as i16,
        (me.count_ones() * 16) as i16,
        (opp.count_ones() * 16) as i16,
        (odd_q * 256) as i16,
        if (empty.count_ones() & 1) != 0 { 1024 } else { 0 },
    ]
}

/// Per-ply incremental state for `PatternNnue` (stored inline without heap allocations).
#[derive(Clone)]
pub struct PatternFrame {
    /// Base-3 indices from perspective 0 (`empty=0, side0=1, side1=2`).
    pat: [u16; MAX_PATS],
    /// `[acc0 (width), acc1 (width)]`, `i16` scaled by `QA`.
    acc: [i16; 2 * MAX_W],
    /// Side-to-move and opponent bitboards (for `PNN2` global features).
    me: u64,
    opp: u64,
    /// `0` if perspective 0 is to move, `1` if perspective 1 is to move.
    side: u8,
    /// Total discs on the board (`4..=64`), for phase bucket selection.
    discs: u8,
}

/// Quantized per-phase MLP head.
struct BucketHead {
    /// `[2*width][h1]` transposed, quantized to `i16` by `s1`.
    fc1_w: Vec<i16>,
    /// `[h1]` quantized to `i32` by `Q_ACT * s1`.
    fc1_b: Vec<i32>,
    /// Right shift applied to `fc1` ReLU output (`h1_i32 >> shift1`) so `1.0` maps to `[128, 256)`.
    shift1: u32,
    /// `[h1][h2]` transposed, quantized to `i16` by `s2`.
    fc2_w: Vec<i16>,
    /// `[h2]` quantized to `i32` by `h1_unit * s2`.
    fc2_b: Vec<i32>,
    /// `val_w / (h1_unit * s2)`.
    val_w_scaled: Vec<f32>,
    val_b: f32,
    /// `[2*width]` quantized to `i16` by `s_skip`.
    skip_w: Vec<i16>,
    /// `1.0 / (Q_ACT * s_skip)`.
    skip_inv_scale: f32,
    /// `1.0 / h1_unit`, for the optional policy head.
    h1_inv_unit: f32,
}

pub struct PatternNnue {
    width: usize,
    h1: usize,
    h2: usize,
    buckets: usize,
    global_dim: usize,
    pairwise: bool,
    tables: Tables,
    /// `[total_features][width]` quantized to `i16` by `QA`.
    emb: Vec<i16>,
    /// `[width]` quantized to `i16` by `QA`.
    emb_bias: Vec<i16>,
    heads: Vec<BucketHead>,
    /// `[h1][64]` transposed (legacy optional policy head).
    policy_w: Vec<f32>,
    policy_b: [f32; 64],
}

fn transpose(w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.; w.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = w[r * cols + c];
        }
    }
    out
}

fn quant_i16(x: f32, scale: f32) -> i16 {
    (x * scale).round().clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16
}

impl PatternNnue {
    pub fn load(bytes: &[u8]) -> Result<Self, String> {
        let mut pos = 0usize;
        let take = |pos: &mut usize, n: usize| -> Result<&[u8], String> {
            let end = *pos + n;
            if end > bytes.len() {
                return Err(format!("PNN1 truncated at {pos}, need {n} bytes"));
            }
            let s = &bytes[*pos..end];
            *pos = end;
            Ok(s)
        };
        let magic = take(&mut pos, 4)?;
        let is_v2 = if magic == MAGIC_V1 {
            false
        } else if magic == MAGIC_V2 {
            true
        } else {
            return Err("bad PNN1/PNN2 magic".into());
        };
        let read_u16 = |pos: &mut usize| -> Result<u16, String> {
            Ok(u16::from_le_bytes(take(pos, 2)?.try_into().unwrap()))
        };
        let read_u32 = |pos: &mut usize| -> Result<u32, String> {
            Ok(u32::from_le_bytes(take(pos, 4)?.try_into().unwrap()))
        };
        let read_f32s = |pos: &mut usize, n: usize| -> Result<Vec<f32>, String> {
            let raw = take(pos, n * 4)?;
            Ok(raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect())
        };

        let ver = read_u16(&mut pos)?;
        let expected_ver = if is_v2 { VERSION_V2 } else { VERSION_V1 };
        if ver != expected_ver {
            return Err(format!("unsupported PNN version {ver}, expected {expected_ver}"));
        }
        let width = usize::from(read_u16(&mut pos)?);
        let h1 = usize::from(read_u16(&mut pos)?);
        let h2 = usize::from(read_u16(&mut pos)?);
        let buckets = usize::from(read_u16(&mut pos)?);
        let (pat_set, global_dim, has_policy, pairwise) = if is_v2 {
            let ps = read_u16(&mut pos)?;
            let gd = usize::from(read_u16(&mut pos)?);
            let flags = read_u16(&mut pos)?;
            (ps, gd, (flags & 1) != 0, (flags & 2) != 0)
        } else {
            (0u16, 0usize, true, false)
        };
        let total_features = read_u32(&mut pos)? as usize;

        if width > MAX_W || h1 > MAX_H1 || h2 > MAX_H2 {
            return Err(format!("PNN dims ({width}, {h1}, {h2}) exceed limits"));
        }
        if width == 0 || h1 == 0 || h2 == 0 || buckets == 0 {
            return Err(format!("PNN dims ({width}, {h1}, {h2}), {buckets} buckets: zero"));
        }
        if pairwise && !width.is_multiple_of(2) {
            return Err(format!("pairwise PNN2 requires even width, got {width}"));
        }
        if global_dim != 0 && global_dim != GLOBAL_DIM_V2 {
            return Err(format!("unsupported global_dim {global_dim}"));
        }
        let tables = build_tables(width, pat_set)?;
        if total_features != tables.total_features {
            return Err(format!(
                "PNN feature count {total_features}, expected {}",
                tables.total_features
            ));
        }

        let scales = read_f32s(&mut pos, tables.n_groups)?;
        let emb_raw = take(&mut pos, total_features * width)?;
        let mut emb = vec![0i16; total_features * width];
        for (g, &(off, cnt)) in tables.group_offsets[..tables.n_groups].iter().enumerate() {
            let s = scales[g] * QA;
            for f in off..off + cnt {
                let base = f * width;
                for i in 0..width {
                    let q = emb_raw[base + i] as i8;
                    emb[base + i] = quant_i16(f32::from(q), s);
                }
            }
        }
        let emb_bias_f = read_f32s(&mut pos, width)?;
        let emb_bias: Vec<i16> = emb_bias_f.iter().map(|&x| quant_i16(x, QA)).collect();

        let act_dim = if pairwise { width } else { 2 * width };
        let in_dim = act_dim + global_dim;
        let fc1_w_all = read_f32s(&mut pos, buckets * h1 * in_dim)?;
        let fc1_b_all = read_f32s(&mut pos, buckets * h1)?;
        let fc2_w_all = read_f32s(&mut pos, buckets * h2 * h1)?;
        let fc2_b_all = read_f32s(&mut pos, buckets * h2)?;
        let val_w_all = read_f32s(&mut pos, buckets * h2)?;
        let val_b = read_f32s(&mut pos, buckets)?;
        let skip_w_all = read_f32s(&mut pos, buckets * in_dim)?;
        let (policy_w, policy_b) = if has_policy {
            let pol_w_raw = read_f32s(&mut pos, 64 * h1)?;
            let pol_b_vec = read_f32s(&mut pos, 64)?;
            let mut pb = [0.; 64];
            pb.copy_from_slice(&pol_b_vec);
            (transpose(&pol_w_raw, 64, h1), pb)
        } else {
            (vec![0.; 64 * h1], [0.; 64])
        };

        let mut heads = Vec::with_capacity(buckets);
        for b in 0..buckets {
            let w1_t = transpose(&fc1_w_all[b * h1 * in_dim..(b + 1) * h1 * in_dim], h1, in_dim);
            let b1_f = &fc1_b_all[b * h1..(b + 1) * h1];
            let max_w1 = w1_t.iter().fold(1e-6_f32, |a, &x| a.max(x.abs()));
            let s1 = QW1_MAX / max_w1;
            let fc1_w: Vec<i16> = w1_t.iter().map(|&x| quant_i16(x, s1)).collect();
            let fc1_b: Vec<i32> = b1_f.iter().map(|&x| (x * Q_ACT * s1).round() as i32).collect();

            // Choose shift1 so `h1_unit = (Q_ACT * s1) / 2^shift1` lies in `[128, 256)`.
            let raw_unit = Q_ACT * s1;
            let mut shift1 = 0u32;
            while raw_unit / ((1u64 << shift1) as f32) >= 256. && shift1 < 24 {
                shift1 += 1;
            }
            let h1_unit = raw_unit / ((1u64 << shift1) as f32);

            let w2_t = transpose(&fc2_w_all[b * h2 * h1..(b + 1) * h2 * h1], h2, h1);
            let b2_f = &fc2_b_all[b * h2..(b + 1) * h2];
            let max_w2 = w2_t.iter().fold(1e-6_f32, |a, &x| a.max(x.abs()));
            let s2 = QW2_MAX / max_w2;
            let fc2_w: Vec<i16> = w2_t.iter().map(|&x| quant_i16(x, s2)).collect();
            let fc2_b: Vec<i32> = b2_f.iter().map(|&x| (x * h1_unit * s2).round() as i32).collect();

            let h2_inv = 1. / (h1_unit * s2);
            let val_w_scaled: Vec<f32> =
                val_w_all[b * h2..(b + 1) * h2].iter().map(|&x| x * h2_inv).collect();
            let sw_raw = &skip_w_all[b * in_dim..(b + 1) * in_dim];
            let max_sw = sw_raw.iter().fold(1e-6_f32, |a, &x| a.max(x.abs()));
            let s_skip = QW1_MAX / max_sw;
            let skip_w: Vec<i16> = sw_raw.iter().map(|&x| quant_i16(x, s_skip)).collect();

            heads.push(BucketHead {
                fc1_w,
                fc1_b,
                shift1,
                fc2_w,
                fc2_b,
                val_w_scaled,
                val_b: val_b[b],
                skip_w,
                skip_inv_scale: 1. / (Q_ACT * s_skip),
                h1_inv_unit: 1. / h1_unit,
            });
        }

        Ok(PatternNnue {
            width,
            h1,
            h2,
            buckets,
            global_dim,
            pairwise,
            tables,
            emb,
            emb_bias,
            heads,
            policy_w,
            policy_b,
        })
    }

    pub fn new_frames(&self, count: usize) -> Vec<PatternFrame> {
        vec![
            PatternFrame {
                pat: [0u16; MAX_PATS],
                acc: [0i16; 2 * MAX_W],
                me: 0,
                opp: 0,
                side: 0,
                discs: 4,
            };
            count
        ]
    }

    /// Recompute patterns and accumulators from scratch (root is perspective 0).
    pub fn refresh(&self, frame: &mut PatternFrame, me: u64, opp: u64) {
        let w = self.width;
        frame.pat = [0u16; MAX_PATS];
        frame.me = me;
        frame.opp = opp;
        frame.side = 0;
        frame.discs = (me | opp).count_ones() as u8;

        let mut bits = me;
        while bits != 0 {
            let sq = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let n = usize::from(self.tables.sq_pat_len[sq]);
            for &(p, p3) in &self.tables.sq_pats[sq][..n] {
                frame.pat[usize::from(p)] += p3;
            }
        }
        let mut bits = opp;
        while bits != 0 {
            let sq = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let n = usize::from(self.tables.sq_pat_len[sq]);
            for &(p, p3) in &self.tables.sq_pats[sq][..n] {
                frame.pat[usize::from(p)] += 2 * p3;
            }
        }

        let (a0, rest) = frame.acc.split_at_mut(w);
        let a1 = &mut rest[..w];
        a0.copy_from_slice(&self.emb_bias);
        a1.copy_from_slice(&self.emb_bias);
        for p in 0..self.tables.n_pats {
            let idx = self.tables.inst_canon_base[p] + usize::from(frame.pat[p]);
            let f0 = self.tables.canon0[idx] as usize;
            let f1 = self.tables.canon1[idx] as usize;
            let r0 = &self.emb[f0..f0 + w];
            let r1 = &self.emb[f1..f1 + w];
            for i in 0..w {
                a0[i] = a0[i].wrapping_add(r0[i]);
                a1[i] = a1[i].wrapping_add(r1[i]);
            }
        }
    }

    /// Apply dirty pattern updates with compile-time width `W` so both
    /// accumulators stay in SIMD registers across the entire loop.
    #[inline(always)]
    fn apply_dirty_fixed<const W: usize>(
        &self,
        parent: &PatternFrame,
        child: &mut PatternFrame,
        mut dirty: u64,
    ) {
        let mut a0 = [0i16; W];
        let mut a1 = [0i16; W];
        a0.copy_from_slice(&parent.acc[..W]);
        a1.copy_from_slice(&parent.acc[W..2 * W]);
        let canon0 = &self.tables.canon0;
        let canon1 = &self.tables.canon1;
        let emb = &self.emb;
        while dirty != 0 {
            let p = dirty.trailing_zeros() as usize;
            dirty &= dirty - 1;
            let base = self.tables.inst_canon_base[p];
            let old_idx = base + usize::from(parent.pat[p]);
            let new_idx = base + usize::from(child.pat[p]);
            let old0 = canon0[old_idx] as usize;
            let new0 = canon0[new_idx] as usize;
            let old1 = canon1[old_idx] as usize;
            let new1 = canon1[new_idx] as usize;
            let eo0: &[i16; W] = (&emb[old0..old0 + W]).try_into().unwrap();
            let en0: &[i16; W] = (&emb[new0..new0 + W]).try_into().unwrap();
            let eo1: &[i16; W] = (&emb[old1..old1 + W]).try_into().unwrap();
            let en1: &[i16; W] = (&emb[new1..new1 + W]).try_into().unwrap();
            for i in 0..W {
                a0[i] = a0[i].wrapping_add(en0[i].wrapping_sub(eo0[i]));
                a1[i] = a1[i].wrapping_add(en1[i].wrapping_sub(eo1[i]));
            }
        }
        child.acc[..W].copy_from_slice(&a0);
        child.acc[W..2 * W].copy_from_slice(&a1);
    }

    /// Incrementally update patterns and accumulators for a move `sq` flipping `flips`.
    #[inline]
    pub fn play(&self, parent: &PatternFrame, child: &mut PatternFrame, sq: u32, flips: u64) {
        let w = self.width;
        child.pat = parent.pat;
        (child.me, child.opp) = play(parent.me, parent.opp, sq, flips);
        child.side = parent.side ^ 1;
        child.discs = parent.discs + 1;

        let mut dirty = 0u64;
        if parent.side == 0 {
            let sq = sq as usize;
            let n = usize::from(self.tables.sq_pat_len[sq]);
            for &(p, p3) in &self.tables.sq_pats[sq][..n] {
                child.pat[usize::from(p)] += p3;
                dirty |= 1u64 << p;
            }
            let mut bits = flips;
            while bits != 0 {
                let f = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let nf = usize::from(self.tables.sq_pat_len[f]);
                for &(p, p3) in &self.tables.sq_pats[f][..nf] {
                    child.pat[usize::from(p)] -= p3;
                    dirty |= 1u64 << p;
                }
            }
        } else {
            let sq = sq as usize;
            let n = usize::from(self.tables.sq_pat_len[sq]);
            for &(p, p3) in &self.tables.sq_pats[sq][..n] {
                child.pat[usize::from(p)] += 2 * p3;
                dirty |= 1u64 << p;
            }
            let mut bits = flips;
            while bits != 0 {
                let f = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let nf = usize::from(self.tables.sq_pat_len[f]);
                for &(p, p3) in &self.tables.sq_pats[f][..nf] {
                    child.pat[usize::from(p)] += p3;
                    dirty |= 1u64 << p;
                }
            }
        }

        match w {
            32 => self.apply_dirty_fixed::<32>(parent, child, dirty),
            48 => self.apply_dirty_fixed::<48>(parent, child, dirty),
            64 => self.apply_dirty_fixed::<64>(parent, child, dirty),
            96 => self.apply_dirty_fixed::<96>(parent, child, dirty),
            128 => self.apply_dirty_fixed::<128>(parent, child, dirty),
            _ => {
                child.acc[..2 * w].copy_from_slice(&parent.acc[..2 * w]);
                let (a0, rest) = child.acc.split_at_mut(w);
                let a1 = &mut rest[..w];
                while dirty != 0 {
                    let p = dirty.trailing_zeros() as usize;
                    dirty &= dirty - 1;
                    let base = self.tables.inst_canon_base[p];
                    let old_idx = base + usize::from(parent.pat[p]);
                    let new_idx = base + usize::from(child.pat[p]);
                    let old0 = self.tables.canon0[old_idx] as usize;
                    let new0 = self.tables.canon0[new_idx] as usize;
                    let old1 = self.tables.canon1[old_idx] as usize;
                    let new1 = self.tables.canon1[new_idx] as usize;
                    let (eo0, en0) = (&self.emb[old0..old0 + w], &self.emb[new0..new0 + w]);
                    let (eo1, en1) = (&self.emb[old1..old1 + w], &self.emb[new1..new1 + w]);
                    for i in 0..w {
                        a0[i] = a0[i].wrapping_add(en0[i].wrapping_sub(eo0[i]));
                        a1[i] = a1[i].wrapping_add(en1[i].wrapping_sub(eo1[i]));
                    }
                }
            }
        }
    }

    #[inline]
    pub fn pass(&self, parent: &PatternFrame, child: &mut PatternFrame) {
        let w2 = 2 * self.width;
        child.pat = parent.pat;
        child.acc[..w2].copy_from_slice(&parent.acc[..w2]);
        child.me = parent.opp;
        child.opp = parent.me;
        child.side = parent.side ^ 1;
        child.discs = parent.discs;
    }

    /// Branchless gather of positive accumulator indices and quantized SCReLU
    /// values (`0..=1024`) for a slice of at most 64 elements.
    #[inline(always)]
    fn gather_chunk(chunk: &[i16], base: usize, idx: &mut [u16; 65], val: &mut [i16; 65]) -> usize {
        let mut count = 0usize;
        for (i, &a) in chunk.iter().enumerate() {
            let v = i32::from(a.clamp(0, QA_I16));
            idx[count] = (base + i) as u16;
            val[count] = ((v * v + SCRELU_ROUND) >> SCRELU_SHIFT) as i16;
            count += usize::from(a > 0);
        }
        count
    }

    /// Branchless gather of positive pairwise products `clamp(lo[i],0,1) *
    /// clamp(hi[i],0,1)` quantized to `0..=1024`: `((v0 * v1) + 128) >> 8`.
    #[inline(always)]
    fn gather_pairwise_chunk(
        lo: &[i16],
        hi: &[i16],
        base: usize,
        idx: &mut [u16; 65],
        val: &mut [i16; 65],
    ) -> usize {
        let mut count = 0usize;
        for (i, (&a, &b)) in lo.iter().zip(hi).enumerate() {
            let v0 = i32::from(a.clamp(0, QA_I16));
            let v1 = i32::from(b.clamp(0, QA_I16));
            let prod = (v0 * v1 + SCRELU_ROUND) >> SCRELU_SHIFT;
            idx[count] = (base + i) as u16;
            val[count] = prod as i16;
            count += usize::from(prod > 0);
        }
        count
    }

    #[inline(always)]
    fn bucket(&self, discs: u8) -> usize {
        let d = usize::from(discs.saturating_sub(4));
        if self.buckets == 8 {
            (d / 8).min(7)
        } else {
            (d * self.buckets / 60).min(self.buckets - 1)
        }
    }

    /// Fused quantized `screlu -> fc1 -> relu -> fc2 -> relu -> val + skip`
    /// for compile-time `(H1, H2)` with chunked branchless gather (zero large
    /// stack buffers, all accumulators in SIMD registers).
    #[inline(always)]
    fn eval_fixed<const H1: usize, const H2: usize>(
        &self,
        frame: &PatternFrame,
        head: &BucketHead,
    ) -> f32 {
        let w = self.width;
        let (first, second) = if frame.side == 0 {
            (&frame.acc[..w], &frame.acc[w..2 * w])
        } else {
            (&frame.acc[w..2 * w], &frame.acc[..w])
        };

        let mut h = [0i32; H1];
        h.copy_from_slice(&head.fc1_b[..H1]);
        let rows1 = head.fc1_w.as_chunks::<H1>().0;
        let sw = &head.skip_w;
        let mut skip_i32 = 0i32;

        let mut idx = [0u16; 65];
        let mut val = [0i16; 65];
        let gbase = if self.pairwise {
            let hw = w / 2;
            for (half_base, slice) in [(0usize, first), (hw, second)] {
                let count = Self::gather_pairwise_chunk(
                    &slice[..hw],
                    &slice[hw..],
                    half_base,
                    &mut idx,
                    &mut val,
                );
                for k in 0..count {
                    let xv = val[k];
                    let ix = idx[k] as usize;
                    skip_i32 += i32::from(xv) * i32::from(sw[ix]);
                    let row = &rows1[ix];
                    for j in 0..H1 {
                        h[j] += i32::from(xv) * i32::from(row[j]);
                    }
                }
            }
            w
        } else {
            for (half_base, slice) in [(0usize, first), (w, second)] {
                for (block, chunk) in slice.chunks(64).enumerate() {
                    let count =
                        Self::gather_chunk(chunk, half_base + block * 64, &mut idx, &mut val);
                    for k in 0..count {
                        let xv = val[k];
                        let ix = idx[k] as usize;
                        skip_i32 += i32::from(xv) * i32::from(sw[ix]);
                        let row = &rows1[ix];
                        for j in 0..H1 {
                            h[j] += i32::from(xv) * i32::from(row[j]);
                        }
                    }
                }
            }
            2 * w
        };
        if self.global_dim == GLOBAL_DIM_V2 {
            let g = global_features_i16(frame.me, frame.opp);
            for (i, &xv) in g.iter().enumerate() {
                if xv == 0 {
                    continue;
                }
                let ix = gbase + i;
                skip_i32 += i32::from(xv) * i32::from(sw[ix]);
                let row = &rows1[ix];
                for j in 0..H1 {
                    h[j] += i32::from(xv) * i32::from(row[j]);
                }
            }
        }

        let sh = head.shift1;
        let half = if sh > 0 { 1i32 << (sh - 1) } else { 0 };
        let mut acc = [0i32; H2];
        acc.copy_from_slice(&head.fc2_b[..H2]);
        let rows2 = head.fc2_w.as_chunks::<H2>().0;
        for (block, chunk) in h.chunks(64).enumerate() {
            let mut count = 0usize;
            let base = block * 64;
            for (i, &v) in chunk.iter().enumerate() {
                idx[count] = (base + i) as u16;
                val[count] = ((v.max(0) + half) >> sh).min(H1_Q_MAX) as i16;
                count += usize::from(v > 0);
            }
            for k in 0..count {
                let xv = val[k];
                let row = &rows2[idx[k] as usize];
                for j in 0..H2 {
                    acc[j] += i32::from(xv) * i32::from(row[j]);
                }
            }
        }

        let mut out = head.val_b + skip_i32 as f32 * head.skip_inv_scale;
        let vw = &head.val_w_scaled;
        for j in 0..H2 {
            out += acc[j].max(0) as f32 * vw[j];
        }
        out
    }

    #[inline]
    pub fn evaluate(&self, frame: &PatternFrame) -> f32 {
        let head = &self.heads[self.bucket(frame.discs)];
        match (self.h1, self.h2) {
            (64, 32) => self.eval_fixed::<64, 32>(frame, head),
            (64, 64) => self.eval_fixed::<64, 64>(frame, head),
            (96, 32) => self.eval_fixed::<96, 32>(frame, head),
            (128, 32) => self.eval_fixed::<128, 32>(frame, head),
            (128, 64) => self.eval_fixed::<128, 64>(frame, head),
            (32, 32) => self.eval_fixed::<32, 32>(frame, head),
            _ => self.eval_generic(frame, head),
        }
    }

    fn eval_generic(&self, frame: &PatternFrame, head: &BucketHead) -> f32 {
        let w = self.width;
        let nh1 = self.h1;
        let nh2 = self.h2;
        let (first, second) = if frame.side == 0 {
            (&frame.acc[..w], &frame.acc[w..2 * w])
        } else {
            (&frame.acc[w..2 * w], &frame.acc[..w])
        };
        let mut h = [0i32; MAX_H1];
        h[..nh1].copy_from_slice(&head.fc1_b[..nh1]);
        let mut skip_i32 = 0i32;
        let mut idx = [0u16; 65];
        let mut val = [0i16; 65];
        let gbase = if self.pairwise {
            let hw = w / 2;
            for (half_base, slice) in [(0usize, first), (hw, second)] {
                let count = Self::gather_pairwise_chunk(
                    &slice[..hw],
                    &slice[hw..],
                    half_base,
                    &mut idx,
                    &mut val,
                );
                for k in 0..count {
                    let xv = i32::from(val[k]);
                    let ix = idx[k] as usize;
                    skip_i32 += xv * i32::from(head.skip_w[ix]);
                    let row = &head.fc1_w[ix * nh1..(ix + 1) * nh1];
                    for j in 0..nh1 {
                        h[j] += xv * i32::from(row[j]);
                    }
                }
            }
            w
        } else {
            for (half_base, slice) in [(0usize, first), (w, second)] {
                for (block, chunk) in slice.chunks(64).enumerate() {
                    let count =
                        Self::gather_chunk(chunk, half_base + block * 64, &mut idx, &mut val);
                    for k in 0..count {
                        let xv = i32::from(val[k]);
                        let ix = idx[k] as usize;
                        skip_i32 += xv * i32::from(head.skip_w[ix]);
                        let row = &head.fc1_w[ix * nh1..(ix + 1) * nh1];
                        for j in 0..nh1 {
                            h[j] += xv * i32::from(row[j]);
                        }
                    }
                }
            }
            2 * w
        };
        if self.global_dim == GLOBAL_DIM_V2 {
            let g = global_features_i16(frame.me, frame.opp);
            for (i, &xv) in g.iter().enumerate() {
                if xv == 0 {
                    continue;
                }
                let ix = gbase + i;
                let xv = i32::from(xv);
                skip_i32 += xv * i32::from(head.skip_w[ix]);
                let row = &head.fc1_w[ix * nh1..(ix + 1) * nh1];
                for j in 0..nh1 {
                    h[j] += xv * i32::from(row[j]);
                }
            }
        }
        let sh = head.shift1;
        let half = if sh > 0 { 1i32 << (sh - 1) } else { 0 };
        let mut acc = [0i32; MAX_H2];
        acc[..nh2].copy_from_slice(&head.fc2_b[..nh2]);
        for (i, &v) in h[..nh1].iter().enumerate() {
            if v <= 0 {
                continue;
            }
            let xv = ((v + half) >> sh).min(H1_Q_MAX);
            let row = &head.fc2_w[i * nh2..(i + 1) * nh2];
            for j in 0..nh2 {
                acc[j] += xv * i32::from(row[j]);
            }
        }
        let mut out = head.val_b + skip_i32 as f32 * head.skip_inv_scale;
        for (&a, &w) in acc[..nh2].iter().zip(&head.val_w_scaled) {
            out += a.max(0) as f32 * w;
        }
        out
    }

    pub fn policy(&self, frame: &PatternFrame, logits: &mut [f32; 64]) -> f32 {
        let w = self.width;
        let nh1 = self.h1;
        let head = &self.heads[self.bucket(frame.discs)];
        let (first, second) = if frame.side == 0 {
            (&frame.acc[..w], &frame.acc[w..2 * w])
        } else {
            (&frame.acc[w..2 * w], &frame.acc[..w])
        };
        let mut h = [0i32; MAX_H1];
        h[..nh1].copy_from_slice(&head.fc1_b[..nh1]);
        let mut idx = [0u16; 65];
        let mut val = [0i16; 65];
        let gbase = if self.pairwise {
            let hw = w / 2;
            for (half_base, slice) in [(0usize, first), (hw, second)] {
                let count = Self::gather_pairwise_chunk(
                    &slice[..hw],
                    &slice[hw..],
                    half_base,
                    &mut idx,
                    &mut val,
                );
                for k in 0..count {
                    let xv = i32::from(val[k]);
                    let ix = idx[k] as usize;
                    let row = &head.fc1_w[ix * nh1..(ix + 1) * nh1];
                    for j in 0..nh1 {
                        h[j] += xv * i32::from(row[j]);
                    }
                }
            }
            w
        } else {
            for (half_base, slice) in [(0usize, first), (w, second)] {
                for (block, chunk) in slice.chunks(64).enumerate() {
                    let count =
                        Self::gather_chunk(chunk, half_base + block * 64, &mut idx, &mut val);
                    for k in 0..count {
                        let xv = i32::from(val[k]);
                        let ix = idx[k] as usize;
                        let row = &head.fc1_w[ix * nh1..(ix + 1) * nh1];
                        for j in 0..nh1 {
                            h[j] += xv * i32::from(row[j]);
                        }
                    }
                }
            }
            2 * w
        };
        if self.global_dim == GLOBAL_DIM_V2 {
            let g = global_features_i16(frame.me, frame.opp);
            for (i, &xv) in g.iter().enumerate() {
                if xv == 0 {
                    continue;
                }
                let ix = gbase + i;
                let xv = i32::from(xv);
                let row = &head.fc1_w[ix * nh1..(ix + 1) * nh1];
                for j in 0..nh1 {
                    h[j] += xv * i32::from(row[j]);
                }
            }
        }
        let sh = head.shift1;
        let half = if sh > 0 { 1i32 << (sh - 1) } else { 0 };
        let inv = head.h1_inv_unit;
        logits.copy_from_slice(&self.policy_b);
        for (&v, row) in h[..nh1].iter().zip(self.policy_w.as_chunks::<64>().0) {
            if v <= 0 {
                continue;
            }
            let vf = f32::from(((v + half) >> sh).min(H1_Q_MAX) as i16) * inv;
            for j in 0..64 {
                logits[j] += vf * row[j];
            }
        }
        self.evaluate(frame)
    }
}
