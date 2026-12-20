//! NueRev's network with quantized `i16` accumulators and fast SIMD-friendly
//! hidden layer inference.
//!
//! The first layer maps 128 binary inputs (own discs, opponent discs) to
//! `width` sums, stored in `i16` scaled by `QA = 512`. It is applied twice
//! with the same weights: once from the side to move's point of view and once
//! from the opponent's. Both sums are kept per position and updated by the
//! few squares a move changes (using precomputed `own - other` rows, so
//! incremental updates are bit-exact with a refresh):
//!
//! `[screlu(acc_me), screlu(acc_opp)] → hidden (ReLU) → value / policy`
//!
//! with `screlu(x) = clamp(x, 0, 1)²`.

use reversi_nn::WeightStore;

use crate::pattern::PatternFrame;
use crate::pattern::PatternNnue;

/// Widest hidden layer / accumulator the stack buffers hold.
const MAX_HIDDEN: usize = 256;
const MAX_ACC: usize = 2048;

/// Fixed-point scale for `i16` accumulators (`1.0 == 512`, range `±64`).
const QA: f32 = 512.;
const QA_I16: i16 = 512;
/// Scale of quantized SCReLU outputs (`0..=1024`): `(v² + 128) >> 8`.
const Q_ACT: f32 = 1024.;
const SCRELU_SHIFT: u32 = 8;
const SCRELU_ROUND: i32 = 1 << (SCRELU_SHIFT - 1);

/// Quantization target for `hidden.0.weight` in `i16`: keeps products
/// `1024 * 2048 = 2_097_152` safely within `i32` summed over up to 1 024 inputs.
const QW_MAX: f32 = 2048.;

/// Unified NNUE evaluator: either the original 128-square `REVS` network or
/// the 46-pattern `PNN1` network, selected automatically by file magic.
///
/// A program holds one network, so the variants are not boxed: a box would
/// add an indirection to each evaluation.
#[allow(clippy::large_enum_variant)]
pub enum Nnue {
    Squares(SquareNnue),
    Pattern(PatternNnue),
}

/// Per-ply accumulator stack owned by a `Searcher`.
pub enum AccStack {
    Squares { data: Vec<i16>, stride: usize },
    Pattern(Vec<PatternFrame>),
}

impl Nnue {
    pub fn load(bytes: &[u8]) -> Result<Self, String> {
        if bytes.starts_with(b"PNN1") || bytes.starts_with(b"PNN2") {
            PatternNnue::load(bytes).map(Self::Pattern)
        } else {
            SquareNnue::load(bytes).map(Self::Squares)
        }
    }

    /// Whether the network has a directional policy head suitable for move
    /// ordering. D4-invariant pattern networks instead order by 1-ply eval.
    #[inline(always)]
    pub fn has_policy(&self) -> bool {
        matches!(self, Self::Squares(_))
    }

    pub fn new_stack(&self, plies: usize) -> AccStack {
        match self {
            Self::Squares(n) => {
                let stride = n.acc_len();
                AccStack::Squares { data: vec![0i16; stride * plies], stride }
            }
            Self::Pattern(n) => AccStack::Pattern(n.new_frames(plies)),
        }
    }

    pub fn refresh_ply(&self, stack: &mut AccStack, ply: usize, me: u64, opp: u64) {
        match (self, stack) {
            (Self::Squares(n), AccStack::Squares { data, stride }) => {
                let w2 = *stride;
                n.refresh(me, opp, &mut data[ply * w2..(ply + 1) * w2]);
            }
            (Self::Pattern(n), AccStack::Pattern(frames)) => {
                n.refresh(&mut frames[ply], me, opp);
            }
            _ => unreachable!("mismatched AccStack"),
        }
    }

    #[inline]
    pub fn play_ply(&self, stack: &mut AccStack, ply: usize, sq: u32, flips: u64) {
        match (self, stack) {
            (Self::Squares(n), AccStack::Squares { data, stride }) => {
                let w2 = *stride;
                let (a, b) = data.split_at_mut((ply + 1) * w2);
                n.play(&a[ply * w2..], &mut b[..w2], sq, flips);
            }
            (Self::Pattern(n), AccStack::Pattern(frames)) => {
                let (a, b) = frames.split_at_mut(ply + 1);
                n.play(&a[ply], &mut b[0], sq, flips);
            }
            _ => unreachable!("mismatched AccStack"),
        }
    }

    #[inline]
    pub fn pass_ply(&self, stack: &mut AccStack, ply: usize) {
        match (self, stack) {
            (Self::Squares(n), AccStack::Squares { data, stride }) => {
                let w2 = *stride;
                let (a, b) = data.split_at_mut((ply + 1) * w2);
                n.pass(&a[ply * w2..], &mut b[..w2]);
            }
            (Self::Pattern(n), AccStack::Pattern(frames)) => {
                let (a, b) = frames.split_at_mut(ply + 1);
                n.pass(&a[ply], &mut b[0]);
            }
            _ => unreachable!("mismatched AccStack"),
        }
    }

    #[inline]
    pub fn eval_ply(&self, stack: &AccStack, ply: usize) -> f32 {
        match (self, stack) {
            (Self::Squares(n), AccStack::Squares { data, stride }) => {
                let w2 = *stride;
                n.evaluate(&data[ply * w2..(ply + 1) * w2])
            }
            (Self::Pattern(n), AccStack::Pattern(frames)) => n.evaluate(&frames[ply]),
            _ => unreachable!("mismatched AccStack"),
        }
    }

    pub fn policy_ply(&self, stack: &AccStack, ply: usize, logits: &mut [f32; 64]) -> f32 {
        match (self, stack) {
            (Self::Squares(n), AccStack::Squares { data, stride }) => {
                let w2 = *stride;
                n.policy(&data[ply * w2..(ply + 1) * w2], logits)
            }
            (Self::Pattern(n), AccStack::Pattern(frames)) => n.policy(&frames[ply], logits),
            _ => unreachable!("mismatched AccStack"),
        }
    }

    // Legacy direct-slice helpers kept for square-network tests & benchmarks.
    pub fn acc_len(&self) -> usize {
        match self {
            Self::Squares(n) => n.acc_len(),
            Self::Pattern(_) => 0,
        }
    }

    pub fn refresh(&self, me: u64, opp: u64, out: &mut [i16]) {
        match self {
            Self::Squares(n) => n.refresh(me, opp, out),
            Self::Pattern(_) => panic!("use refresh_ply for PatternNnue"),
        }
    }

    pub fn play(&self, parent: &[i16], child: &mut [i16], sq: u32, flips: u64) {
        match self {
            Self::Squares(n) => n.play(parent, child, sq, flips),
            Self::Pattern(_) => panic!("use play_ply for PatternNnue"),
        }
    }

    pub fn pass(&self, parent: &[i16], child: &mut [i16]) {
        match self {
            Self::Squares(n) => n.pass(parent, child),
            Self::Pattern(_) => panic!("use pass_ply for PatternNnue"),
        }
    }

    pub fn evaluate(&self, acc: &[i16]) -> f32 {
        match self {
            Self::Squares(n) => n.evaluate(acc),
            Self::Pattern(_) => panic!("use eval_ply for PatternNnue"),
        }
    }

    pub fn policy(&self, acc: &[i16], logits: &mut [f32; 64]) -> f32 {
        match self {
            Self::Squares(n) => n.policy(acc, logits),
            Self::Pattern(_) => panic!("use policy_ply for PatternNnue"),
        }
    }

    pub fn acc_scale() -> f32 {
        QA
    }
}

pub struct SquareNnue {
    width: usize,
    hidden: usize,
    bias: Vec<i16>,
    /// `[square][width]`: an own disc on `square`.
    own: Vec<i16>,
    /// `[square][width]`: an opponent disc on `square`.
    other: Vec<i16>,
    /// `own - other`: a disc on `square` changing sides (bit-exact with refresh).
    diff: Vec<i16>,
    /// `[2 * width][hidden]` quantized to `i16` by `hidden_scale`.
    hidden_w: Vec<i16>,
    /// `[hidden]` quantized to `i32` by `QA * hidden_scale`.
    hidden_b: Vec<i32>,
    /// `1 / (QA * hidden_scale)` to convert `i32` hidden activations back to `f32`.
    hidden_inv_scale: f32,
    /// `value_w[j] * hidden_inv_scale` so `evaluate` needs no extra multiply.
    value_w_scaled: Vec<f32>,
    value_b: f32,
    /// `[hidden][64]` premultiplied by `hidden_inv_scale`.
    policy_w_scaled: Vec<f32>,
    policy_b: Vec<f32>,
}

fn tensor<'a>(store: &'a WeightStore, name: &str) -> Result<(&'a [f32], &'a [usize]), String> {
    store.get(name).ok_or_else(|| format!("missing weight: '{name}'"))
}

/// `w` stored `[rows][cols]`, returned `[cols][rows]`.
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

impl SquareNnue {
    /// Load the `.bin` written for NueRev (`acc`, `hidden.0`, `policy`,
    /// `value`); the widths come from the weights.
    pub fn load(bytes: &[u8]) -> Result<Self, String> {
        let store = WeightStore::load(bytes)?;
        let (acc_w, shape) = tensor(&store, "acc.weight")?;
        let &[width, 128] = shape else {
            return Err(format!("acc.weight has shape {shape:?}, expected [width, 128]"));
        };
        if 2 * width > MAX_ACC {
            return Err(format!("accumulator width {width} exceeds {}", MAX_ACC / 2));
        }
        let (acc_b, _) = tensor(&store, "acc.bias")?;
        let (hidden_w_raw, shape) = tensor(&store, "hidden.0.weight")?;
        let &[hidden, _] = shape else {
            return Err(format!("hidden.0.weight has shape {shape:?}"));
        };
        if shape != [hidden, 2 * width] || hidden > MAX_HIDDEN || hidden == 0 || width == 0 {
            return Err(format!("hidden.0.weight has shape {shape:?}"));
        }
        let (hidden_b_raw, _) = tensor(&store, "hidden.0.bias")?;
        let (value_w, shape) = tensor(&store, "value.weight")?;
        if shape != [1, hidden] {
            return Err(format!("value.weight has shape {shape:?}"));
        }
        let (value_b, _) = tensor(&store, "value.bias")?;
        let (policy_w, shape) = tensor(&store, "policy.weight")?;
        if shape != [64, hidden] {
            return Err(format!("policy.weight has shape {shape:?}"));
        }
        let (policy_b, _) = tensor(&store, "policy.bias")?;
        for (name, bias, len) in [
            ("acc.bias", acc_b, width),
            ("hidden.0.bias", hidden_b_raw, hidden),
            ("value.bias", value_b, 1),
            ("policy.bias", policy_b, 64),
        ] {
            if bias.len() != len {
                return Err(format!("{name} has {} values, expected {len}", bias.len()));
            }
        }

        // acc.weight is [width][128]: column `sq` is an own disc, `64 + sq`
        // an opponent disc.
        let columns = transpose(acc_w, width, 128);
        let own: Vec<i16> = columns[..64 * width].iter().map(|&x| quant_i16(x, QA)).collect();
        let other: Vec<i16> = columns[64 * width..].iter().map(|&x| quant_i16(x, QA)).collect();
        let diff: Vec<i16> = own.iter().zip(&other).map(|(&a, &b)| a.wrapping_sub(b)).collect();
        let bias: Vec<i16> = acc_b.iter().map(|&x| quant_i16(x, QA)).collect();

        let hidden_t = transpose(hidden_w_raw, hidden, 2 * width);
        let max_hw = hidden_t.iter().fold(1e-6_f32, |a, &x| a.max(x.abs()));
        let hw_scale = QW_MAX / max_hw;
        let hidden_w: Vec<i16> = hidden_t.iter().map(|&x| quant_i16(x, hw_scale)).collect();
        let hidden_b: Vec<i32> =
            hidden_b_raw.iter().map(|&x| (x * Q_ACT * hw_scale).round() as i32).collect();
        let hidden_inv_scale = 1. / (Q_ACT * hw_scale);

        let value_w_scaled: Vec<f32> = value_w.iter().map(|&x| x * hidden_inv_scale).collect();
        let policy_w_scaled: Vec<f32> =
            transpose(policy_w, 64, hidden).into_iter().map(|x| x * hidden_inv_scale).collect();

        Ok(SquareNnue {
            width,
            hidden,
            bias,
            own,
            other,
            diff,
            hidden_w,
            hidden_b,
            hidden_inv_scale,
            value_w_scaled,
            value_b: value_b[0],
            policy_w_scaled,
            policy_b: policy_b.to_vec(),
        })
    }

    /// Length of one position's accumulators: `[me (width), opp (width)]`.
    pub fn acc_len(&self) -> usize {
        2 * self.width
    }

    #[inline(always)]
    fn row<'a>(&self, table: &'a [i16], sq: usize) -> &'a [i16] {
        &table[sq * self.width..(sq + 1) * self.width]
    }

    /// Accumulators of a position from scratch.
    pub fn refresh(&self, me: u64, opp: u64, out: &mut [i16]) {
        let (a, b) = out[..2 * self.width].split_at_mut(self.width);
        a.copy_from_slice(&self.bias);
        b.copy_from_slice(&self.bias);
        for (mut bits, (ta, tb)) in
            [(me, (&self.own, &self.other)), (opp, (&self.other, &self.own))]
        {
            while bits != 0 {
                let sq = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                add_i16(a, self.row(ta, sq));
                add_i16(b, self.row(tb, sq));
            }
        }
    }

    /// The child's accumulators after the side to move plays `sq` flipping
    /// `flips`; the child is seen from the opponent, so the halves swap.
    #[inline]
    pub fn play(&self, parent: &[i16], child: &mut [i16], sq: u32, flips: u64) {
        let w = self.width;
        let (p_me, p_opp) = parent[..2 * w].split_at(w);
        // The opponent moves next: its accumulator comes first.
        let (c_next, c_mover) = child[..2 * w].split_at_mut(w);
        let sq = sq as usize;
        let own = self.row(&self.own, sq);
        let other = self.row(&self.other, sq);
        for i in 0..w {
            c_mover[i] = p_me[i].wrapping_add(own[i]);
            c_next[i] = p_opp[i].wrapping_add(other[i]);
        }
        let mut bits = flips;
        while bits != 0 {
            let f = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let d = self.row(&self.diff, f);
            for i in 0..w {
                c_mover[i] = c_mover[i].wrapping_add(d[i]);
                c_next[i] = c_next[i].wrapping_sub(d[i]);
            }
        }
    }

    /// The child's accumulators after the side to move passes.
    #[inline]
    pub fn pass(&self, parent: &[i16], child: &mut [i16]) {
        let w = self.width;
        child[..w].copy_from_slice(&parent[w..2 * w]);
        child[w..2 * w].copy_from_slice(&parent[..w]);
    }

    /// Branchless gather of positive accumulator indices and their quantized
    /// SCReLU values (`0..=1024`) for a slice of at most 64 elements.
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

    /// Quantized hidden layer with ReLU for `hidden == 64`. Processes the
    /// accumulator in 64-element chunks so scratch stays in L1 with no large
    /// stack zeroing, and keeps the 64 `i32` sums in SIMD registers.
    #[inline(always)]
    fn hidden_64(&self, acc: &[i16]) -> [i32; 64] {
        let mut h = [0i32; 64];
        h.copy_from_slice(&self.hidden_b);
        let rows = self.hidden_w.as_chunks::<64>().0;
        let mut idx = [0u16; 65];
        let mut val = [0i16; 65];
        for (block, chunk) in acc[..2 * self.width].chunks(64).enumerate() {
            let count = Self::gather_chunk(chunk, block * 64, &mut idx, &mut val);
            for k in 0..count {
                let x = i32::from(val[k]);
                let row = &rows[idx[k] as usize];
                for j in 0..64 {
                    h[j] += x * i32::from(row[j]);
                }
            }
        }
        for v in &mut h {
            *v = (*v).max(0);
        }
        h
    }

    /// Generic hidden layer for any `hidden <= MAX_HIDDEN`.
    #[inline]
    fn hidden_i32(&self, acc: &[i16], out: &mut [i32]) {
        let nh = self.hidden;
        if nh == 64 {
            out[..64].copy_from_slice(&self.hidden_64(acc));
            return;
        }
        out[..nh].copy_from_slice(&self.hidden_b);
        let mut idx = [0u16; 65];
        let mut val = [0i16; 65];
        for (block, chunk) in acc[..2 * self.width].chunks(64).enumerate() {
            let count = Self::gather_chunk(chunk, block * 64, &mut idx, &mut val);
            for k in 0..count {
                let x = i32::from(val[k]);
                let base = idx[k] as usize * nh;
                let row = &self.hidden_w[base..base + nh];
                for j in 0..nh {
                    out[j] += x * i32::from(row[j]);
                }
            }
        }
        for v in &mut out[..nh] {
            *v = (*v).max(0);
        }
    }

    /// The value head before its `tanh`: positive favours the side to move.
    #[inline]
    pub fn evaluate(&self, acc: &[i16]) -> f32 {
        if self.hidden == 64 {
            let h = self.hidden_64(acc);
            let mut sum = self.value_b;
            for (&x, &w) in h.iter().zip(&self.value_w_scaled) {
                sum += x as f32 * w;
            }
            return sum;
        }
        let mut buf = [0i32; MAX_HIDDEN];
        let h = &mut buf[..self.hidden];
        self.hidden_i32(acc, h);
        let mut sum = self.value_b;
        for (&a, &w) in h.iter().zip(&self.value_w_scaled) {
            sum += a as f32 * w;
        }
        sum
    }

    /// Move logits of the policy head (no softmax) and the raw value.
    pub fn policy(&self, acc: &[i16], logits: &mut [f32; 64]) -> f32 {
        let mut buf = [0i32; MAX_HIDDEN];
        let h = &mut buf[..self.hidden];
        self.hidden_i32(acc, h);
        logits.copy_from_slice(&self.policy_b);
        let rows = self.policy_w_scaled.as_chunks::<64>().0;
        for (&a, row) in h.iter().zip(rows) {
            if a == 0 {
                continue;
            }
            let x = a as f32;
            for j in 0..64 {
                logits[j] += x * row[j];
            }
        }
        let mut sum = self.value_b;
        for (&a, &w) in h.iter().zip(&self.value_w_scaled) {
            sum += a as f32 * w;
        }
        sum
    }

    /// Inverse scale used to interpret `i16` accumulator entries as floats
    /// (for diagnostics/benchmarks).
    pub fn acc_scale() -> f32 {
        QA
    }

    pub fn hidden_inv_scale(&self) -> f32 {
        self.hidden_inv_scale
    }
}

#[inline(always)]
fn add_i16(acc: &mut [i16], row: &[i16]) {
    for (a, &r) in acc.iter_mut().zip(row) {
        *a = a.wrapping_add(r);
    }
}
