//! `TmvSegNetM`: Native TifMrcView Pro 3D segmentation backbone built directly on
//! our custom fused 3D U-Net operators (`crate::conv_grad`: `conv3d`, `conv3d_act`,
//! `raise3d_act`, `conv3d_cat_act`, `batch_norm3d_act`, `to_amp`/`from_amp`) and
//! two-stage reduced `InstanceNorm` (`crate::membrane::dynunet::fast_inorm`),
//! avoiding Burn's slow stock 3D convolutions, single-pass `InstanceNorm`, and
//! checkerboard-prone `ConvTranspose3d`.
//!
//! Architecture locked by P0 M1 Max Metal + Colab L4 CUDA hardware benchmarks:
//! - Default `Compact`: widths `[16, 32, 64, 128, 192]`, 5 levels, ~6-8M params (~12-16 MB fp16).
//! - Unidirectional `M -> O` contract: `M` consumes single-channel best-available
//!   standardized density `[B, 1, D, H, W]` (zero `O_ctx` feedback loop).

use burn::module::Module;
use burn::nn::conv::{Conv3d, Conv3dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, InstanceNorm, InstanceNormConfig, PaddingConfig3d};
use burn::tensor::activation::leaky_relu;
use burn::tensor::{Device, Tensor};
use serde::{Deserialize, Serialize};

use crate::conv_grad::{batch_norm3d_act, conv3d, conv3d_act, conv3d_cat_act, from_amp, raise3d_act, to_amp};
use crate::membrane::dynunet::{conv_fast, fast_inorm};

const SLOPE: f32 = 0.01;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SegNormKind {
    /// Two-stage reduced InstanceNorm (matches nnU-Net / MemBrain, batch-size independent).
    Instance,
    /// Fused `conv_grad::batch_norm3d_act` (fastest CUDA FP16 Tensor Core kernel).
    Batch,
    /// Normalization-free fused `conv3d_act` (maximum throughput ablation).
    None,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SegNetMConfig {
    pub in_ch: usize,
    pub out_ch: usize,
    pub widths: Vec<usize>,
    pub norm: SegNormKind,
    /// Number of finest decoder levels with supervision heads (1..=widths.len()-1).
    pub heads: usize,
}

impl SegNetMConfig {
    /// Locked P1 Compact M-Net (`[16, 32, 64, 128, 192]`, membrane-first `out_ch = 1`).
    pub fn compact_membrane() -> Self {
        Self {
            in_ch: 1,
            out_ch: 1,
            widths: vec![16, 32, 64, 128, 192],
            norm: SegNormKind::Batch,
            heads: 3,
        }
    }

    pub fn compact_with_norm(norm: SegNormKind, out_ch: usize) -> Self {
        Self {
            in_ch: 1,
            out_ch,
            widths: vec![16, 32, 64, 128, 192],
            norm,
            heads: 3,
        }
    }

    /// Exact multiply-add FLOPs (`2 * MACs`) of one inference pass `[1, in_ch, d, h, w]`.
    pub fn forward_flops(&self, shape: [usize; 3]) -> f64 {
        let mut flops = 0.0f64;
        let c3 = |ic: usize, oc: usize, k: usize, [d, h, w]: [usize; 3]| -> f64 {
            2.0 * (ic as f64) * (oc as f64) * ((k * k * k) as f64) * (d as f64) * (h as f64) * (w as f64)
        };
        let w = &self.widths;
        let levels = w.len() - 1;
        for l in 0..levels {
            let s = [shape[0] >> l, shape[1] >> l, shape[2] >> l];
            let ic = if l == 0 { self.in_ch } else { w[l - 1] };
            flops += c3(ic, w[l], 3, s);
            flops += c3(w[l], w[l], 3, s);
            let half = [s[0] / 2, s[1] / 2, s[2] / 2];
            flops += c3(w[l], w[l], 2, half);
        }
        // Bottleneck
        let bot = [shape[0] >> levels, shape[1] >> levels, shape[2] >> levels];
        flops += c3(w[levels - 1], w[levels], 3, bot);
        flops += c3(w[levels], w[levels], 3, bot);
        // Decoder
        for l in (0..levels).rev() {
            let s = [shape[0] >> l, shape[1] >> l, shape[2] >> l];
            // raise3d_act: 2x nearest + 3x3x3 conv w[l+1] -> w[l]
            flops += c3(w[l + 1], w[l], 3, s);
            // up block: conv3d_cat_act(2*w[l] -> w[l]) + conv3d(w[l] -> w[l])
            flops += c3(2 * w[l], w[l], 3, s);
            flops += c3(w[l], w[l], 3, s);
        }
        // Head 0
        flops += c3(w[0], self.out_ch, 1, shape);
        flops
    }
}

#[derive(Module, Debug)]
struct Norm3d {
    inorm: Option<InstanceNorm>,
    bn: Option<BatchNorm>,
}

impl Norm3d {
    fn new(kind: SegNormKind, c: usize, dev: &Device) -> Option<Self> {
        match kind {
            SegNormKind::None => None,
            SegNormKind::Instance => Some(Self { inorm: Some(InstanceNormConfig::new(c).with_affine(true).init(dev)), bn: None }),
            SegNormKind::Batch => Some(Self { inorm: None, bn: Some(BatchNormConfig::new(c).with_momentum(0.01).init(dev)) }),
        }
    }

    fn forward(&self, x: Tensor<5>) -> Tensor<5> {
        if let Some(bn) = &self.bn {
            return batch_norm3d_act(bn, x, SLOPE);
        }
        if let Some(inorm) = &self.inorm {
            let h = fast_inorm(inorm, from_amp(x));
            return to_amp(leaky_relu(h, SLOPE as f64));
        }
        leaky_relu(x, SLOPE as f64)
    }
}

fn c3_same(i: usize, o: usize, dev: &Device) -> Conv3d {
    Conv3dConfig::new([i, o], [3, 3, 3]).with_padding(PaddingConfig3d::Same).init(dev)
}

fn apply_c3(c: &Conv3d, x: Tensor<5>, slope: f32) -> Tensor<5> {
    if !x.device().is_autodiff() && slope == 1.0 && !crate::conv_grad::amp_active_on(&x.device()) {
        // Non-AMP inference (e.g., Metal fp32): use fast matmul / ImplicitGemm path.
        let w = c.weight.val();
        let b = c.bias.as_ref().map(|p| p.val());
        return conv_fast(x, w, b, c.stride[0]);
    }
    conv3d_act(c, x, slope)
}

#[derive(Module, Debug)]
struct FusedBlock {
    c1: Conv3d,
    c2: Conv3d,
    n1: Option<Norm3d>,
    n2: Option<Norm3d>,
}

impl FusedBlock {
    fn new(i: usize, o: usize, norm: SegNormKind, dev: &Device) -> Self {
        Self {
            c1: c3_same(i, o, dev),
            c2: c3_same(o, o, dev),
            n1: Norm3d::new(norm, o, dev),
            n2: Norm3d::new(norm, o, dev),
        }
    }

    fn forward(&self, x: Tensor<5>) -> Tensor<5> {
        let h1 = match &self.n1 {
            Some(n) => n.forward(apply_c3(&self.c1, x, 1.0)),
            None => conv3d_act(&self.c1, x, SLOPE),
        };
        let h2 = match &self.n2 {
            Some(n) => n.forward(apply_c3(&self.c2, h1.clone(), 1.0)),
            None => conv3d_act(&self.c2, h1.clone(), SLOPE),
        };
        (h2 + h1) * 0.70710677
    }

    fn forward_cat(&self, a: Tensor<5>, b: Tensor<5>) -> Tensor<5> {
        let h1 = match &self.n1 {
            Some(n) => n.forward(conv3d_cat_act(&self.c1, a, b, 1.0)),
            None => conv3d_cat_act(&self.c1, a, b, SLOPE),
        };
        let h2 = match &self.n2 {
            Some(n) => n.forward(apply_c3(&self.c2, h1.clone(), 1.0)),
            None => conv3d_act(&self.c2, h1.clone(), SLOPE),
        };
        (h2 + h1) * 0.70710677
    }
}

/// Custom-operator 3D U-Net for TmvSeg v2 (`M-Net`).
/// Uses fused `conv_grad` kernels (`conv3d_act`, `raise3d_act`, `conv3d_cat_act`,
/// `batch_norm3d_act`, `to_amp`/`from_amp`) end-to-end across CUDA FP16 and Metal.
#[derive(Module, Debug)]
pub struct TmvSegNetM {
    down: Vec<FusedBlock>,
    pool: Vec<Conv3d>,
    pool_n: Vec<Option<Norm3d>>,
    bottom: FusedBlock,
    raise: Vec<Conv3d>,
    up: Vec<FusedBlock>,
    heads: Vec<Conv3d>,
}

impl TmvSegNetM {
    pub fn new(cfg: &SegNetMConfig, dev: &Device) -> Self {
        let w = &cfg.widths;
        let levels = w.len() - 1;
        let down = (0..levels)
            .map(|l| FusedBlock::new(if l == 0 { cfg.in_ch } else { w[l - 1] }, w[l], cfg.norm, dev))
            .collect();
        let pool = (0..levels)
            .map(|l| Conv3dConfig::new([w[l], w[l]], [2, 2, 2]).with_stride([2, 2, 2]).init(dev))
            .collect();
        let pool_n = (0..levels).map(|l| Norm3d::new(cfg.norm, w[l], dev)).collect();
        let bottom = FusedBlock::new(w[levels - 1], w[levels], cfg.norm, dev);
        let raise = (0..levels).rev().map(|l| c3_same(w[l + 1], w[l], dev)).collect();
        let up = (0..levels).rev().map(|l| FusedBlock::new(2 * w[l], w[l], cfg.norm, dev)).collect();
        let n_heads = cfg.heads.clamp(1, levels);
        let heads = (0..n_heads)
            .map(|l| Conv3dConfig::new([w[l], cfg.out_ch], [1, 1, 1]).init(dev))
            .collect();
        Self { down, pool, pool_n, bottom, raise, up, heads }
    }

    pub fn align(&self) -> usize {
        1 << self.down.len()
    }

    /// Runs the full encoder-decoder and returns the finest penultimate feature map
    /// `[B, widths[0], D, H, W]` (reusable for Tier 2 L1 frozen features!).
    pub fn forward_features(&self, x: Tensor<5>) -> Tensor<5> {
        let mut h = to_amp(x);
        let levels = self.down.len();
        let mut skips = Vec::with_capacity(levels);
        for l in 0..levels {
            h = self.down[l].forward(h);
            skips.push(h.clone());
            h = match &self.pool_n[l] {
                Some(n) => n.forward(conv3d(&self.pool[l], h)),
                None => conv3d_act(&self.pool[l], h, SLOPE),
            };
        }
        h = self.bottom.forward(h);
        for i in 0..levels {
            let skip = skips.pop().unwrap();
            let raised = raise3d_act(&self.raise[i], h, SLOPE);
            h = self.up[i].forward_cat(raised, skip);
        }
        h
    }

    /// Full-resolution segmentation logits `[B, out_ch, D, H, W]` in `f32`.
    pub fn forward(&self, x: Tensor<5>) -> Tensor<5> {
        let feat = self.forward_features(x);
        from_amp(conv3d(&self.heads[0], feat))
    }

    /// Multi-scale deep-supervision logits (finest first) in `f32` for training.
    pub fn forward_all(&self, x: Tensor<5>) -> Vec<Tensor<5>> {
        let mut h = to_amp(x);
        let levels = self.down.len();
        let mut skips = Vec::with_capacity(levels);
        for l in 0..levels {
            h = self.down[l].forward(h);
            skips.push(h.clone());
            h = match &self.pool_n[l] {
                Some(n) => n.forward(conv3d(&self.pool[l], h)),
                None => conv3d_act(&self.pool[l], h, SLOPE),
            };
        }
        h = self.bottom.forward(h);
        let mut outs = Vec::with_capacity(self.heads.len());
        for i in 0..levels {
            let l = levels - 1 - i;
            let skip = skips.pop().unwrap();
            let raised = raise3d_act(&self.raise[i], h, SLOPE);
            h = self.up[i].forward_cat(raised, skip);
            if l < self.heads.len() {
                outs.push(from_amp(conv3d(&self.heads[l], h.clone())));
            }
        }
        outs.reverse();
        outs
    }
}
