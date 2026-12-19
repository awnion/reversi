//! Pattern-NNUE (`PNN1`): Edax-style 46-instance symmetric pattern feature
//! transformer (11 pattern groups, 61 389 canonical states) + dual-perspective
//! `i16` SCReLU accumulators + 8 game-phase MLP heads + policy head.
//!
//! Pattern definitions, rotations and mirror canonicalization match
//! `python/train/pattern_nnue.py` bit-for-bit.

const MAGIC: &[u8; 4] = b"PNN1";
const VERSION: u16 = 1;
const N_GROUPS: usize = 11;
pub const N_PATS: usize = 46;
const MAX_PAT_LEN: usize = 10;
const MAX_RAW: usize = 59_049; // 3^10
const MAX_W: usize = 128;
const MAX_H1: usize = 256;
const MAX_H2: usize = 128;

/// Fixed-point scale for `i16` pattern accumulators (`1.0 == 512`, range `±64`).
const QA: f32 = 512.;
const INV_QA: f32 = 1. / QA;

#[derive(Clone, Copy)]
enum Sym {
    Rot4,
    Rot2,
    D4,
}

struct GroupSpec {
    base: &'static [(usize, usize)],
    sym: Sym,
    mirror: Option<&'static [usize]>,
}

const SPECS: [GroupSpec; N_GROUPS] = [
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

/// Precomputed lookup tables shared by all `PatternNnue` instances.
struct Tables {
    /// For each square `0..64`: list of `(pat_id, pow3_weight)`.
    sq_pats: [Vec<(u8, u16)>; 64],
    /// Group index `0..11` for each of the 46 pattern instances.
    inst_group: [u8; N_PATS],
    /// Global canonical feature index for `(group, raw_base3)` from perspective 0
    /// (`empty=0, side0=1, side1=2`) and perspective 1 (`empty=0, side1=1, side0=2`).
    canon0: Vec<Vec<u32>>,
    canon1: Vec<Vec<u32>>,
    group_offsets: [(usize, usize); N_GROUPS],
    total_features: usize,
}

fn build_tables() -> Tables {
    let mut sq_pats: [Vec<(u8, u16)>; 64] = std::array::from_fn(|_| Vec::new());
    let mut inst_group = [0u8; N_PATS];
    let mut canon0 = Vec::with_capacity(N_GROUPS);
    let mut canon1 = Vec::with_capacity(N_GROUPS);
    let mut group_offsets = [(0usize, 0usize); N_GROUPS];
    let mut offset = 0usize;
    let mut pat_id = 0usize;

    for (g, spec) in SPECS.iter().enumerate() {
        let len = spec.base.len();
        let n_raw = 3usize.pow(len as u32);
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
        canon0.push(c0);
        canon1.push(c1);

        // Pattern instances for this group.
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
                sq_pats[r * 8 + c].push((pat_id as u8, POW3[i]));
            }
            inst_group[pat_id] = g as u8;
            pat_id += 1;
        }
    }
    assert_eq!(pat_id, N_PATS);
    assert!(MAX_RAW >= 3usize.pow(MAX_PAT_LEN as u32));
    Tables { sq_pats, inst_group, canon0, canon1, group_offsets, total_features: offset }
}

/// Per-ply incremental state for `PatternNnue`.
#[derive(Clone)]
pub struct PatternFrame {
    /// Base-3 indices from perspective 0 (`empty=0, side0=1, side1=2`).
    pat: [u16; N_PATS],
    /// `[acc0 (width), acc1 (width)]`, `i16` scaled by `QA`.
    acc: Vec<i16>,
    /// `0` if perspective 0 is to move, `1` if perspective 1 is to move.
    side: u8,
    /// Total discs on the board (`4..=64`), for phase bucket selection.
    discs: u8,
}

pub struct PatternNnue {
    width: usize,
    h1: usize,
    h2: usize,
    buckets: usize,
    tables: Tables,
    /// `[total_features][width]` quantized to `i16` by `QA`.
    emb: Vec<i16>,
    /// `[width]` quantized to `i16` by `QA`.
    emb_bias: Vec<i16>,
    /// Per bucket: `[2*width][h1]` transposed for sparse outer-product loop.
    fc1_w: Vec<Vec<f32>>,
    fc1_b: Vec<Vec<f32>>,
    /// Per bucket: `[h1][h2]` transposed.
    fc2_w: Vec<Vec<f32>>,
    fc2_b: Vec<Vec<f32>>,
    val_w: Vec<Vec<f32>>,
    val_b: Vec<f32>,
    skip_w: Vec<Vec<f32>>,
    /// `[h1][64]` transposed.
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
        if take(&mut pos, 4)? != MAGIC {
            return Err("bad PNN1 magic".into());
        }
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
        if ver != VERSION {
            return Err(format!("unsupported PNN1 version {ver}"));
        }
        let width = usize::from(read_u16(&mut pos)?);
        let h1 = usize::from(read_u16(&mut pos)?);
        let h2 = usize::from(read_u16(&mut pos)?);
        let buckets = usize::from(read_u16(&mut pos)?);
        let total_features = read_u32(&mut pos)? as usize;

        let tables = build_tables();
        if total_features != tables.total_features {
            return Err(format!(
                "PNN1 feature count {total_features}, expected {}",
                tables.total_features
            ));
        }
        if width > MAX_W || h1 > MAX_H1 || h2 > MAX_H2 {
            return Err(format!("PNN1 dims ({width}, {h1}, {h2}) exceed limits"));
        }

        let scales = read_f32s(&mut pos, N_GROUPS)?;
        let emb_raw = take(&mut pos, total_features * width)?;
        let mut emb = vec![0i16; total_features * width];
        for (g, &(off, cnt)) in tables.group_offsets.iter().enumerate() {
            let s = scales[g] * QA;
            for f in off..off + cnt {
                let base = f * width;
                for i in 0..width {
                    let q = emb_raw[base + i] as i8;
                    emb[base + i] =
                        (f32::from(q) * s).round().clamp(f32::from(i16::MIN), f32::from(i16::MAX))
                            as i16;
                }
            }
        }
        let emb_bias_f = read_f32s(&mut pos, width)?;
        let emb_bias: Vec<i16> = emb_bias_f
            .iter()
            .map(|&x| (x * QA).round().clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16)
            .collect();

        let in_dim = 2 * width;
        let fc1_w_all = read_f32s(&mut pos, buckets * h1 * in_dim)?;
        let fc1_b_all = read_f32s(&mut pos, buckets * h1)?;
        let fc2_w_all = read_f32s(&mut pos, buckets * h2 * h1)?;
        let fc2_b_all = read_f32s(&mut pos, buckets * h2)?;
        let val_w_all = read_f32s(&mut pos, buckets * h2)?;
        let val_b = read_f32s(&mut pos, buckets)?;
        let skip_w_all = read_f32s(&mut pos, buckets * in_dim)?;
        let pol_w_raw = read_f32s(&mut pos, 64 * h1)?;
        let pol_b_vec = read_f32s(&mut pos, 64)?;
        let mut policy_b = [0.; 64];
        policy_b.copy_from_slice(&pol_b_vec);

        let mut fc1_w = Vec::with_capacity(buckets);
        let mut fc1_b = Vec::with_capacity(buckets);
        let mut fc2_w = Vec::with_capacity(buckets);
        let mut fc2_b = Vec::with_capacity(buckets);
        let mut val_w = Vec::with_capacity(buckets);
        let mut skip_w = Vec::with_capacity(buckets);
        for b in 0..buckets {
            fc1_w.push(transpose(&fc1_w_all[b * h1 * in_dim..(b + 1) * h1 * in_dim], h1, in_dim));
            fc1_b.push(fc1_b_all[b * h1..(b + 1) * h1].to_vec());
            fc2_w.push(transpose(&fc2_w_all[b * h2 * h1..(b + 1) * h2 * h1], h2, h1));
            fc2_b.push(fc2_b_all[b * h2..(b + 1) * h2].to_vec());
            val_w.push(val_w_all[b * h2..(b + 1) * h2].to_vec());
            skip_w.push(skip_w_all[b * in_dim..(b + 1) * in_dim].to_vec());
        }

        Ok(PatternNnue {
            width,
            h1,
            h2,
            buckets,
            tables,
            emb,
            emb_bias,
            fc1_w,
            fc1_b,
            fc2_w,
            fc2_b,
            val_w,
            val_b,
            skip_w,
            policy_w: transpose(&pol_w_raw, 64, h1),
            policy_b,
        })
    }

    pub fn new_frames(&self, count: usize) -> Vec<PatternFrame> {
        vec![
            PatternFrame { pat: [0u16; N_PATS], acc: vec![0i16; 2 * self.width], side: 0, discs: 4 };
            count
        ]
    }

    /// Recompute patterns and accumulators from scratch (root is perspective 0).
    pub fn refresh(&self, frame: &mut PatternFrame, me: u64, opp: u64) {
        let w = self.width;
        frame.pat = [0u16; N_PATS];
        frame.side = 0;
        frame.discs = (me | opp).count_ones() as u8;

        let mut bits = me;
        while bits != 0 {
            let sq = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            for &(p, p3) in &self.tables.sq_pats[sq] {
                frame.pat[usize::from(p)] += p3;
            }
        }
        let mut bits = opp;
        while bits != 0 {
            let sq = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            for &(p, p3) in &self.tables.sq_pats[sq] {
                frame.pat[usize::from(p)] += 2 * p3;
            }
        }

        let (a0, a1) = frame.acc.split_at_mut(w);
        a0.copy_from_slice(&self.emb_bias);
        a1.copy_from_slice(&self.emb_bias);
        for p in 0..N_PATS {
            let raw = usize::from(frame.pat[p]);
            let g = usize::from(self.tables.inst_group[p]);
            let f0 = self.tables.canon0[g][raw] as usize * w;
            let f1 = self.tables.canon1[g][raw] as usize * w;
            let r0 = &self.emb[f0..f0 + w];
            let r1 = &self.emb[f1..f1 + w];
            for i in 0..w {
                a0[i] = a0[i].wrapping_add(r0[i]);
                a1[i] = a1[i].wrapping_add(r1[i]);
            }
        }
    }

    /// Incrementally update patterns and accumulators for a move `sq` flipping `flips`.
    #[inline]
    pub fn play(&self, parent: &PatternFrame, child: &mut PatternFrame, sq: u32, flips: u64) {
        let w = self.width;
        child.pat = parent.pat;
        child.acc.copy_from_slice(&parent.acc);
        child.side = parent.side ^ 1;
        child.discs = parent.discs + 1;

        let mut dirty = 0u64;
        if parent.side == 0 {
            // Side 0 plays: empty(0) -> 1 (+1*p3), flipped 2 -> 1 (-1*p3).
            for &(p, p3) in &self.tables.sq_pats[sq as usize] {
                child.pat[usize::from(p)] += p3;
                dirty |= 1u64 << p;
            }
            let mut bits = flips;
            while bits != 0 {
                let f = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                for &(p, p3) in &self.tables.sq_pats[f] {
                    child.pat[usize::from(p)] -= p3;
                    dirty |= 1u64 << p;
                }
            }
        } else {
            // Side 1 plays: empty(0) -> 2 (+2*p3), flipped 1 -> 2 (+1*p3).
            for &(p, p3) in &self.tables.sq_pats[sq as usize] {
                child.pat[usize::from(p)] += 2 * p3;
                dirty |= 1u64 << p;
            }
            let mut bits = flips;
            while bits != 0 {
                let f = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                for &(p, p3) in &self.tables.sq_pats[f] {
                    child.pat[usize::from(p)] += p3;
                    dirty |= 1u64 << p;
                }
            }
        }

        let (a0, a1) = child.acc.split_at_mut(w);
        while dirty != 0 {
            let p = dirty.trailing_zeros() as usize;
            dirty &= dirty - 1;
            let g = usize::from(self.tables.inst_group[p]);
            let old_raw = usize::from(parent.pat[p]);
            let new_raw = usize::from(child.pat[p]);
            let old0 = self.tables.canon0[g][old_raw] as usize * w;
            let new0 = self.tables.canon0[g][new_raw] as usize * w;
            let old1 = self.tables.canon1[g][old_raw] as usize * w;
            let new1 = self.tables.canon1[g][new_raw] as usize * w;
            let (eo0, en0) = (&self.emb[old0..old0 + w], &self.emb[new0..new0 + w]);
            let (eo1, en1) = (&self.emb[old1..old1 + w], &self.emb[new1..new1 + w]);
            for i in 0..w {
                a0[i] = a0[i].wrapping_add(en0[i].wrapping_sub(eo0[i]));
                a1[i] = a1[i].wrapping_add(en1[i].wrapping_sub(eo1[i]));
            }
        }
    }

    #[inline]
    pub fn pass(&self, parent: &PatternFrame, child: &mut PatternFrame) {
        child.pat = parent.pat;
        child.acc.copy_from_slice(&parent.acc);
        child.side = parent.side ^ 1;
        child.discs = parent.discs;
    }

    #[inline(always)]
    fn screlu_input(&self, frame: &PatternFrame, x: &mut [f32; 2 * MAX_W]) {
        let w = self.width;
        let (first, second) = if frame.side == 0 {
            (&frame.acc[..w], &frame.acc[w..2 * w])
        } else {
            (&frame.acc[w..2 * w], &frame.acc[..w])
        };
        for i in 0..w {
            let v = (f32::from(first[i]) * INV_QA).clamp(0., 1.);
            x[i] = v * v;
        }
        for i in 0..w {
            let v = (f32::from(second[i]) * INV_QA).clamp(0., 1.);
            x[w + i] = v * v;
        }
    }

    #[inline(always)]
    fn bucket(&self, discs: u8) -> usize {
        (usize::from(discs.saturating_sub(4)) / 8).min(self.buckets - 1)
    }

    #[inline]
    fn forward_h1(&self, b: usize, x: &[f32], h1_out: &mut [f32]) {
        let nh1 = self.h1;
        let w1 = &self.fc1_w[b];
        if nh1 == 64 {
            let mut h = [0.; 64];
            h.copy_from_slice(&self.fc1_b[b]);
            for (&xi, row) in x.iter().zip(w1.as_chunks::<64>().0) {
                if xi == 0. {
                    continue;
                }
                for j in 0..64 {
                    h[j] += xi * row[j];
                }
            }
            for j in 0..64 {
                h1_out[j] = h[j].max(0.);
            }
            return;
        }
        h1_out[..nh1].copy_from_slice(&self.fc1_b[b]);
        for (&xi, row) in x.iter().zip(w1.chunks_exact(nh1)) {
            if xi == 0. {
                continue;
            }
            for j in 0..nh1 {
                h1_out[j] += xi * row[j];
            }
        }
        for v in &mut h1_out[..nh1] {
            *v = v.max(0.);
        }
    }

    #[inline]
    fn forward_val(&self, b: usize, x: &[f32], h1: &[f32]) -> f32 {
        let nh2 = self.h2;
        let mut h2 = [0.; MAX_H2];
        h2[..nh2].copy_from_slice(&self.fc2_b[b]);
        let w2 = &self.fc2_w[b];
        if nh2 == 32 {
            let mut acc = [0.; 32];
            acc.copy_from_slice(&self.fc2_b[b]);
            for (&v, row) in h1.iter().zip(w2.as_chunks::<32>().0) {
                if v == 0. {
                    continue;
                }
                for j in 0..32 {
                    acc[j] += v * row[j];
                }
            }
            let mut val = self.val_b[b];
            let vw = &self.val_w[b];
            for j in 0..32 {
                val += acc[j].max(0.) * vw[j];
            }
            let sw = &self.skip_w[b];
            for i in 0..x.len() {
                val += x[i] * sw[i];
            }
            return val;
        }
        for (&v, row) in h1.iter().zip(w2.chunks_exact(nh2)) {
            if v == 0. {
                continue;
            }
            for j in 0..nh2 {
                h2[j] += v * row[j];
            }
        }
        let mut val = self.val_b[b];
        let vw = &self.val_w[b];
        for j in 0..nh2 {
            val += h2[j].max(0.) * vw[j];
        }
        let sw = &self.skip_w[b];
        for i in 0..x.len() {
            val += x[i] * sw[i];
        }
        val
    }

    #[inline]
    pub fn evaluate(&self, frame: &PatternFrame) -> f32 {
        let mut xbuf = [0.; 2 * MAX_W];
        self.screlu_input(frame, &mut xbuf);
        let x = &xbuf[..2 * self.width];
        let b = self.bucket(frame.discs);
        let mut h1 = [0.; MAX_H1];
        self.forward_h1(b, x, &mut h1[..self.h1]);
        self.forward_val(b, x, &h1[..self.h1])
    }

    pub fn policy(&self, frame: &PatternFrame, logits: &mut [f32; 64]) -> f32 {
        let mut xbuf = [0.; 2 * MAX_W];
        self.screlu_input(frame, &mut xbuf);
        let x = &xbuf[..2 * self.width];
        let b = self.bucket(frame.discs);
        let mut h1 = [0.; MAX_H1];
        self.forward_h1(b, x, &mut h1[..self.h1]);
        logits.copy_from_slice(&self.policy_b);
        for (&v, row) in h1[..self.h1].iter().zip(self.policy_w.as_chunks::<64>().0) {
            if v == 0. {
                continue;
            }
            for j in 0..64 {
                logits[j] += v * row[j];
            }
        }
        self.forward_val(b, x, &h1[..self.h1])
    }
}
