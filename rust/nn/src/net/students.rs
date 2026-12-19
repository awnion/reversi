//! Inference for the two students from train.duel.
use super::BN_EPS;
use super::Dense;
use super::WeightStore;
use super::relu;
use super::softmax;
use super::tensor;

pub struct NueRev {
    acc: Dense,
    hidden: Dense,
    policy: Dense,
    value: Dense,
}

impl NueRev {
    pub fn load(bytes: &[u8]) -> Result<Self, String> {
        let w = WeightStore::load(bytes)?;
        Ok(Self {
            acc: Dense::load(&w, "acc", 128, 256)?,
            hidden: Dense::load(&w, "hidden.0", 512, 64)?,
            policy: Dense::load(&w, "policy", 64, 64)?,
            value: Dense::load(&w, "value", 64, 1)?,
        })
    }

    pub fn forward(&self, mine: u64, theirs: u64) -> ([f32; 64], f32) {
        let mut features = [0.; 512];
        for (out, pair) in
            features.as_chunks_mut::<256>().0.iter_mut().zip([[mine, theirs], [theirs, mine]])
        {
            out.copy_from_slice(&self.acc.bias);
            for (side, mut bits) in pair.into_iter().enumerate() {
                while bits != 0 {
                    let start = (side * 64 + bits.trailing_zeros() as usize) * 256;
                    for (y, w) in out.iter_mut().zip(&self.acc.weight[start..start + 256]) {
                        *y += w;
                    }
                    bits &= bits - 1;
                }
            }
            for x in out {
                *x = x.clamp(0., 1.).powi(2);
            }
        }
        let mut h = [0.; 64];
        self.hidden.forward(&features, &mut h);
        relu(&mut h);
        let mut p = [0.; 64];
        let mut v = [0.];
        self.policy.forward(&h, &mut p);
        softmax(&mut p);
        self.value.forward(&h, &mut v);
        (p, v[0].tanh())
    }
}

// Recover the per-tensor signed weights before BN folding. The QAT hooks
// quantize layer inputs only; residual additions stay in float.
struct Layer {
    weights: Vec<i8>,
    bias: Vec<f32>,
    scale: Vec<f32>,
    input_scale: f32,
    channels: usize,
    kernel: usize,
}
impl Layer {
    fn load(
        store: &WeightStore,
        name: &str,
        bn: Option<&str>,
        channels: usize,
        outputs: usize,
        k: usize,
    ) -> Result<Self, String> {
        let n = channels * k * k;
        let shape =
            if bn.is_some() { vec![outputs, k, k, channels] } else { vec![outputs, channels] };
        let raw = tensor(store, &format!("{name}.weight"), &shape)?;
        let step = raw.iter().fold(1e-7_f32, |a, x| a.max(x.abs())) / 127.;
        let mut weights = vec![0i8; raw.len()];
        for (o, row) in raw.chunks_exact(n).enumerate() {
            for (i, w) in row.iter().enumerate() {
                weights[i * outputs + o] = (w / step).round_ties_even() as i8;
            }
        }
        let input_scale = if name == "stem.layers.0" { 1. / 255. } else { 8. / 255. };
        let mut bias = tensor(store, &format!("{name}.bias"), &[outputs])?.to_vec();
        let mut scale = vec![step * input_scale; outputs];
        if let Some(bn) = bn {
            let get = |field: &str| tensor(store, &format!("{bn}.{field}"), &[outputs]);
            let (g, b, m, v) =
                (get("weight")?, get("bias")?, get("running_mean")?, get("running_var")?);
            for o in 0..outputs {
                let factor = g[o] / (v[o] + BN_EPS).sqrt();
                bias[o] = (bias[o] - m[o]) * factor + b[o];
                scale[o] *= factor;
            }
        }
        Ok(Self { weights, bias, scale, input_scale, channels, kernel: k })
    }

    fn forward(&self, input: &[f32], output: &mut [f32]) {
        let mut bytes = [0u8; 2048];
        for (q, x) in bytes.iter_mut().zip(input) {
            *q = (x / self.input_scale).round_ties_even() as u8;
        }
        let n = self.bias.len();
        let c = self.channels;
        let k = self.kernel;
        for (sq, out) in output.chunks_exact_mut(n).enumerate() {
            let mut sums = [0i32; 64];
            for tap in 0..k * k {
                let r = (sq / 8 + tap / k).wrapping_sub(k / 2);
                let col = (sq % 8 + tap % k).wrapping_sub(k / 2);
                if r >= 8 || col >= 8 {
                    continue;
                }
                let offset = (r * 8 + col) * c;
                let w = &self.weights[tap * c * n..][..c * n];
                for (&x, row) in bytes[offset..offset + c].iter().zip(w.chunks_exact(n)) {
                    if x == 0 {
                        continue;
                    }
                    for (s, &a) in sums[..n].iter_mut().zip(row) {
                        *s += i32::from(x) * i32::from(a);
                    }
                }
            }
            for i in 0..n {
                out[i] = sums[i] as f32 * self.scale[i] + self.bias[i];
            }
        }
    }
}

pub struct Int8Rev {
    stem: Layer,
    blocks: Vec<(Layer, Layer)>,
    policy_conv: Layer,
    policy: Layer,
    value_conv: Layer,
    hidden: Layer,
    value: Layer,
}
impl Int8Rev {
    pub fn load(bytes: &[u8]) -> Result<Self, String> {
        let w = WeightStore::load(bytes)?;
        let mut blocks = Vec::new();
        for i in 0..4 {
            let conv = |j| {
                Layer::load(
                    &w,
                    &format!("blocks.{i}.conv{j}"),
                    Some(&format!("blocks.{i}.bn{j}")),
                    32,
                    32,
                    3,
                )
            };
            blocks.push((conv(1)?, conv(2)?));
        }
        Ok(Self {
            stem: Layer::load(&w, "stem.layers.0", Some("stem.layers.1"), 4, 32, 3)?,
            blocks,
            policy_conv: Layer::load(&w, "policy_conv", Some("policy_bn"), 32, 2, 1)?,
            policy: Layer::load(&w, "policy_fc", None, 128, 64, 1)?,
            value_conv: Layer::load(&w, "value_conv", Some("value_bn"), 32, 1, 1)?,
            hidden: Layer::load(&w, "value_fc1", None, 64, 64, 1)?,
            value: Layer::load(&w, "value_fc2", None, 64, 1, 1)?,
        })
    }

    pub fn forward(&self, planes: &[f32]) -> ([f32; 64], f32) {
        let mut input = [0.; 256];
        for (i, x) in input.iter_mut().enumerate() {
            *x = planes[i % 4 * 64 + i / 4];
        }
        let mut x = [0.; 2048];
        let mut hidden = [0.; 2048];
        let mut out = [0.; 2048];
        self.stem.forward(&input, &mut x);
        relu(&mut x);
        for (a, b) in &self.blocks {
            a.forward(&x, &mut hidden);
            b.forward(&hidden, &mut out);
            for (v, y) in x.iter_mut().zip(&out) {
                *v = (*v + y).max(0.);
            }
        }
        // Negative values at the input of the next layer saturate to zero
        // in the unsigned conversion, exactly as ReLU followed by quantization.
        let mut p = [0.; 128];
        let mut policy = [0.; 64];
        self.policy_conv.forward(&x, &mut p);
        self.policy.forward(&p, &mut policy);
        softmax(&mut policy);
        let mut v = [0.; 64];
        let mut h = [0.; 64];
        let mut value = [0.];
        self.value_conv.forward(&x, &mut v);
        self.hidden.forward(&v, &mut h);
        self.value.forward(&h, &mut value);
        (policy, value[0].tanh())
    }
}
