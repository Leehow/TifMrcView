//! The membrane network: a residual 3D U-Net with instance norm and deep
//! supervision, the kind of network nnU-Net and MemBrain-seg use, written
//! here from their papers' descriptions.

use burn::module::Module;
use burn::nn::conv::{Conv3d, Conv3dConfig, ConvTranspose3d, ConvTranspose3dConfig};
use burn::nn::{InstanceNorm, InstanceNormConfig, PaddingConfig3d};
use burn::tensor::activation::leaky_relu;
use burn::tensor::{Device, Tensor};
use serde::{Deserialize, Serialize};

const SLOPE: f64 = 0.01;

/// Widths and residual blocks per level, finest first.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct NetConfig {
    pub widths: Vec<usize>,
    pub blocks: Vec<usize>,
    /// Decoder levels (finest first) with an output head; level 0 always.
    pub heads: usize,
}

impl NetConfig {
    /// TmvSeg v2 Compact M-Net (`[16, 32, 64, 128, 192]`, 5 levels, ~4.5M params).
    pub fn compact_m() -> Self {
        NetConfig { widths: vec![16, 32, 64, 128, 192], blocks: vec![1, 2, 2, 2, 2], heads: 3 }
    }

    /// TmvSeg v2 Medium M-Net (`[24, 48, 96, 192, 256]`, 5 levels, bench comparator).
    pub fn medium_m() -> Self {
        NetConfig { widths: vec![24, 48, 96, 192, 256], blocks: vec![1, 2, 2, 2, 2], heads: 3 }
    }

    /// Exact multiply-add FLOPs (`2 * MACs`) of one forward pass for `[1, 1, d, h, w]`.
    pub fn forward_flops(&self, shape: [usize; 3]) -> f64 {
        let mut flops = 0.0f64;
        let conv3 = |ic: usize, oc: usize, k: usize, [d, h, w]: [usize; 3]| -> f64 {
            2.0 * (ic as f64) * (oc as f64) * ((k * k * k) as f64) * (d as f64) * (h as f64) * (w as f64)
        };
        let w = &self.widths;
        // stem
        flops += conv3(1, w[0], 3, shape);
        let mut cur = shape;
        for l in 0..w.len() {
            let ic0 = if l == 0 { w[0] } else { w[l - 1] };
            let oc = w[l];
            let stride = if l == 0 { 1 } else { 2 };
            let n = self.blocks[l].max(1);
            for b in 0..n {
                let ic = if b == 0 { ic0 } else { oc };
                let s = if b == 0 { stride } else { 1 };
                if s == 2 {
                    cur = [cur[0] / 2, cur[1] / 2, cur[2] / 2];
                }
                flops += conv3(ic, oc, 3, cur);
                flops += conv3(oc, oc, 3, cur);
                if ic != oc || s != 1 {
                    flops += conv3(ic, oc, 1, cur);
                }
            }
        }
        // decoder
        for l in (0..w.len() - 1).rev() {
            let out_s = [shape[0] >> l, shape[1] >> l, shape[2] >> l];
            let in_s = [out_s[0] / 2, out_s[1] / 2, out_s[2] / 2];
            // ConvTranspose3d 2x2x2 stride 2: each input voxel scatters 8 outputs
            flops += 2.0 * (w[l + 1] as f64) * (w[l] as f64) * 8.0 * (in_s[0] as f64) * (in_s[1] as f64) * (in_s[2] as f64);
            // 1 Res block: 2*w[l] -> w[l]
            flops += conv3(2 * w[l], w[l], 3, out_s);
            flops += conv3(w[l], w[l], 3, out_s);
            flops += conv3(2 * w[l], w[l], 1, out_s);
        }
        // head 0
        flops += conv3(w[0], 1, 1, shape);
        flops
    }
}

impl Default for NetConfig {
    fn default() -> Self {
        NetConfig { widths: vec![16, 32, 64, 128, 256, 320], blocks: vec![1, 2, 2, 3, 3, 3], heads: 3 }
    }
}

fn conv(i: usize, o: usize, k: usize, stride: usize, dev: &Device) -> Conv3d {
    let p = k / 2;
    Conv3dConfig::new([i, o], [k; 3]).with_stride([stride; 3]).with_padding(PaddingConfig3d::Explicit(p, p, p)).init(dev)
}

fn norm(c: usize, dev: &Device) -> InstanceNorm {
    InstanceNormConfig::new(c).init(dev)
}

/// conv–norm–act–conv–norm plus the input (projected when the shape
/// changes), then act.
#[derive(Module, Debug)]
struct Res {
    c1: Conv3d,
    n1: InstanceNorm,
    c2: Conv3d,
    n2: InstanceNorm,
    skip: Option<Conv3d>,
    skip_n: Option<InstanceNorm>,
}

fn apply_conv(c: &Conv3d, x: Tensor<5>) -> Tensor<5> {
    if crate::conv_grad::stock() {
        return c.forward(x);
    }
    // During inference (non-autodiff) on Metal/wgpu, `dynunet::conv_fast` uses
    // matmul-per-offset + ImplicitGemm (5-15x faster than stock Conv3d on wide channels).
    if !x.device().is_autodiff() {
        let w = c.weight.val();
        let b = c.bias.as_ref().map(|p| p.val());
        return super::dynunet::conv_fast(x, w, b, c.stride[0]);
    }
    crate::conv_grad::conv3d(c, x)
}

fn apply_norm(n: &InstanceNorm, x: Tensor<5>) -> Tensor<5> {
    if crate::conv_grad::stock() {
        n.forward(x)
    } else {
        super::dynunet::fast_inorm(n, x)
    }
}

fn apply_up(u: &ConvTranspose3d, x: Tensor<5>) -> Tensor<5> {
    if crate::conv_grad::stock() || x.device().is_autodiff() {
        u.forward(x)
    } else {
        let w = u.weight.val();
        let b = u.bias.as_ref().map(|p| p.val());
        super::dynunet::fast_up2(x, w, b)
    }
}

impl Res {
    fn new(i: usize, o: usize, stride: usize, dev: &Device) -> Res {
        let project = i != o || stride != 1;
        Res {
            c1: conv(i, o, 3, stride, dev),
            n1: norm(o, dev),
            c2: conv(o, o, 3, 1, dev),
            n2: norm(o, dev),
            skip: project.then(|| conv(i, o, 1, stride, dev)),
            skip_n: project.then(|| norm(o, dev)),
        }
    }

    fn forward(&self, x: Tensor<5>) -> Tensor<5> {
        let h = leaky_relu(apply_norm(&self.n1, apply_conv(&self.c1, x.clone())), SLOPE);
        let h = apply_norm(&self.n2, apply_conv(&self.c2, h));
        let s = match (&self.skip, &self.skip_n) {
            (Some(c), Some(n)) => apply_norm(n, apply_conv(c, x)),
            _ => x,
        };
        leaky_relu(h + s, SLOPE)
    }
}

#[derive(Module, Debug)]
struct Stage {
    blocks: Vec<Res>,
}

impl Stage {
    fn new(i: usize, o: usize, n: usize, stride: usize, dev: &Device) -> Stage {
        Stage { blocks: (0..n.max(1)).map(|k| if k == 0 { Res::new(i, o, stride, dev) } else { Res::new(o, o, 1, dev) }).collect() }
    }

    fn forward(&self, mut x: Tensor<5>) -> Tensor<5> {
        for b in &self.blocks {
            x = b.forward(x);
        }
        x
    }
}

#[derive(Module, Debug)]
pub struct MemNet {
    stem: Conv3d,
    stem_n: InstanceNorm,
    enc: Vec<Stage>,
    up: Vec<ConvTranspose3d>,
    dec: Vec<Stage>,
    heads: Vec<Conv3d>,
}

impl MemNet {
    pub fn new(cfg: &NetConfig, dev: &Device) -> MemNet {
        let w = &cfg.widths;
        let levels = w.len();
        let stem = conv(1, w[0], 3, 1, dev);
        let enc = (0..levels).map(|l| Stage::new(if l == 0 { w[0] } else { w[l - 1] }, w[l], cfg.blocks[l], if l == 0 { 1 } else { 2 }, dev)).collect();
        // Decoder level l (0 = finest) joins the upsampled level l+1 with
        // the encoder's level l.
        let up = (0..levels - 1).map(|l| ConvTranspose3dConfig::new([w[l + 1], w[l]], [2; 3]).with_stride([2; 3]).init(dev)).collect();
        let dec = (0..levels - 1).map(|l| Stage::new(2 * w[l], w[l], 1, 1, dev)).collect();
        let heads = (0..cfg.heads.clamp(1, levels - 1)).map(|l| conv(w[l], 1, 1, 1, dev)).collect();
        MemNet { stem, stem_n: norm(w[0], dev), enc, up, dec, heads }
    }

    /// Input sides must be multiples of this.
    pub fn align(&self) -> usize {
        1 << (self.enc.len() - 1)
    }

    /// Membrane logits for [B, 1, D, H, W]: full resolution first, then
    /// half, quarter… (as many as there are heads).
    pub fn forward_all(&self, x: Tensor<5>) -> Vec<Tensor<5>> {
        let mut x = leaky_relu(apply_norm(&self.stem_n, apply_conv(&self.stem, x)), SLOPE);
        let mut skips = Vec::with_capacity(self.enc.len());
        for s in &self.enc {
            x = s.forward(x);
            skips.push(x.clone());
        }
        let mut x = skips.pop().unwrap();
        let mut outs = vec![];
        for l in (0..self.dec.len()).rev() {
            let up = apply_up(&self.up[l], x);
            x = self.dec[l].forward(Tensor::cat(vec![up, skips.pop().unwrap()], 1));
            if l < self.heads.len() {
                outs.push(apply_conv(&self.heads[l], x.clone()));
            }
        }
        outs.reverse();
        outs
    }

    /// Full-resolution membrane logits only.
    pub fn forward(&self, x: Tensor<5>) -> Tensor<5> {
        let mut x = leaky_relu(apply_norm(&self.stem_n, apply_conv(&self.stem, x)), SLOPE);
        let mut skips = Vec::with_capacity(self.enc.len());
        for s in &self.enc {
            x = s.forward(x);
            skips.push(x.clone());
        }
        let mut x = skips.pop().unwrap();
        for l in (0..self.dec.len()).rev() {
            let up = apply_up(&self.up[l], x);
            x = self.dec[l].forward(Tensor::cat(vec![up, skips.pop().unwrap()], 1));
        }
        apply_conv(&self.heads[0], x)
    }
}

/// Masked Dice + binary cross-entropy of `logits` against `labels`
/// (0 background, 1 membrane, 2 ignore), as one scalar.
pub fn loss(logits: Tensor<5>, labels: Tensor<5>) -> Tensor<1> {
    loss_tversky(logits, labels, 0.5, 0.5)
}

/// Masked recall-controllable Tversky + binary cross-entropy of `logits` against `labels`
/// (0 background, 1 membrane, 2 ignore). With `alpha_fp = 0.5, beta_fn = 0.5` this reduces
/// identically to standard Dice + BCE; `alpha_fp = 0.35, beta_fn = 0.65` gently boosts
/// recall on faint/oblique microvillus walls and low-SNR raw WBP without flooding clefts.
pub fn loss_tversky(logits: Tensor<5>, labels: Tensor<5>, alpha_fp: f32, beta_fn: f32) -> Tensor<1> {
    let keep = labels.clone().lower_elem(1.5).float();
    let t = labels.equal_elem(1.0).float();
    let n = keep.clone().sum().clamp_min(1.0);
    // Stable BCE with logits: max(x,0) − x·t + ln(1 + e^−|x|).
    let bce = logits.clone().clamp_min(0.0) - logits.clone() * t.clone() + (logits.clone().abs().neg().exp() + 1.0).log();
    let bce = (bce * keep.clone()).sum() / n;
    let p = burn::tensor::activation::sigmoid(logits) * keep.clone();
    let tk = t * keep.clone();
    let tp = (p.clone() * tk.clone()).sum();
    let fp = (p.sum() - tp.clone()).clamp_min(0.0);
    let fn_ = (tk.sum() - tp.clone()).clamp_min(0.0);
    // Exact Tversky: (TP + 1) / (TP + alpha_fp * FP + beta_fn * FN + 1)
    let denom = tp.clone() + fp * alpha_fp + fn_ * beta_fn + 1.0;
    let tversky = (tp + 1.0) / denom;
    bce + tversky.neg() + 1.0
}

/// Max over each voxel and its two neighbours along `axis` (edges repeated).
fn shift_max(x: Tensor<5>, axis: usize) -> Tensor<5> {
    let n = x.dims()[axis];
    if n < 2 {
        return x;
    }
    let left = Tensor::cat(vec![x.clone().narrow(axis, 0, 1), x.clone().narrow(axis, 0, n - 1)], axis);
    let right = Tensor::cat(vec![x.clone().narrow(axis, 1, n - 1), x.clone().narrow(axis, n - 1, 1)], axis);
    x.max_pair(left).max_pair(right)
}

/// Soft erosion: the smallest of the three 3-voxel minima along the axes.
fn erode(x: Tensor<5>) -> Tensor<5> {
    let m = |a| shift_max(x.clone().neg(), a).neg();
    m(2).min_pair(m(3)).min_pair(m(4))
}

/// Soft dilation: 3×3×3 maximum.
fn dilate(x: Tensor<5>) -> Tensor<5> {
    shift_max(shift_max(shift_max(x, 2), 3), 4)
}

/// Soft skeleton (Shit et al., clDice, 2021) of probabilities in [0, 1].
fn soft_skel(x: Tensor<5>, iters: usize) -> Tensor<5> {
    let open = |x: Tensor<5>| dilate(erode(x));
    let mut x = x;
    let mut skel = (x.clone() - open(x.clone())).clamp_min(0.0);
    for _ in 0..iters {
        x = erode(x);
        let delta = (x.clone() - open(x.clone())).clamp_min(0.0);
        skel = skel.clone() + (delta.clone() - skel * delta).clamp_min(0.0);
    }
    skel
}

/// Masked skeleton ("surface") Dice loss: how much of each skeleton lies
/// in the other mask; keeps membranes thin and unbroken, as MemBrain-seg's
/// surface-Dice term does. Uses an eroded valid-interior mask so `IGNORE=2`
/// boundaries never fabricate synthetic skeleton edges.
pub fn skeleton_loss(logits: Tensor<5>, labels: Tensor<5>) -> Tensor<1> {
    let keep = labels.clone().lower_elem(1.5).float();
    let keep_inner = erode(erode(keep.clone()));
    let t = labels.equal_elem(1.0).float() * keep.clone();
    let p = burn::tensor::activation::sigmoid(logits) * keep;
    let sp = soft_skel(p.clone(), 5) * keep_inner.clone();
    let st = soft_skel(t.clone(), 5) * keep_inner;
    let prec = ((sp.clone() * t).sum() + 1.0) / (sp.sum() + 1.0);
    let sens = ((st.clone() * p).sum() + 1.0) / (st.sum() + 1.0);
    (prec.clone() * sens.clone() * 2.0 / (prec + sens)).neg() + 1.0
}
