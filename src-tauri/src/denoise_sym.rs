//! `M_1+` (SymKPN-3D): Multi-Scale 3D Zero-Phase Centrosymmetric Steerable
//! Kernel-Predicting Shrinkage Network for Cryo-ET Denoising.
//!
//! Combines the strict zero-hallucination guarantees of `M_1` with full voxel-wise
//! 3D local directional steering along curved membranes, filaments, and complexes:
//!
//!   M_1+(u)(r) = sum_{s=0}^{3} g_{theta,s}(r) * sum_{m=0}^{22} p_{theta,s,m}(r) * phi_m(u_s)(r)
//!
//! where:
//! - `{u_s}_{s=0}^3` is an exact-reconstruction 4-scale zero-phase radial Meyer pyramid
//!   (`sum_s R_s(|k|) == 1`, only 4 inverse 3D DFTs — 6x faster than 25-band `M_1`!);
//! - `{phi_m}_{m=0}^{22}` are the 23 strictly centrosymmetric antipodal spatial averaging
//!   stencils in `5x5x5` (`1` center + `13` full `3x3x3` ring-1 pairs + `9` ring-2
//!   axis/face-diagonal pairs), computed in ONE fixed non-trainable `conv3d` call!
//!   Every `phi_m` has real Fourier multiplier `cos(2*pi*k.delta_m)` -> **EXACT ZERO PHASE**!
//! - `p_{theta,s,m}(r) = softmax_m(z_{s,m}(r)) >= 0, sum_m p == 1` forms a strictly
//!   contractive convex 3D steering kernel at every voxel and scale;
//! - `g_{theta,s}(r) = sigmoid(a_s(r)) in (0, 1)` is the scale shrinkage gate warm-started
//!   from the 3.5σ-gated radial Wiener baseline `M_0` (`g -> 0` on pure noise!).
//!
//! Also implements **Zero-Bias Cross-Fold Gating** at inference:
//!   x_cross(r) = (1/K) * sum_{k=0}^{K-1} K_theta(u_{-k})[u_k](r),
//! where the spatially-adaptive zero-phase filter is predicted from `(K-1)/K`-dose context
//! `u_{-k}` and applied to the statistically independent fold `u_k` (exact zero noise-gate
//! correlation bias!).

use anyhow::{bail, Result};
use burn::module::{Module, Param};
use burn::nn::conv::{Conv3d, Conv3dConfig};
use burn::nn::{Initializer, PaddingConfig3d};
use burn::optim::GradientsParams;
use burn::tensor::activation::{sigmoid, softmax};
use burn::tensor::module::conv3d as fn_conv3d;
use burn::tensor::ops::ConvOptions;
use burn::tensor::{Device, Tensor, TensorData};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::conv_grad::{adamw, conv3d, conv3d_act, conv3d_cat_act, raise3d_act};
use crate::denoise_m1::{
    build_taper_3d, build_tilt_cone_mask, standardize_folds, LossMode,
};
use crate::wedge::{dft, dft3, idft3_real, spectral_error, Vol};

/// Number of exact-reconstruction radial Meyer scales.
pub const NUM_SCALES: usize = 4;
/// Number of strictly centrosymmetric 3D spatial basis stencils (`1 + 13 + 9 = 23`).
pub const NUM_TAPS: usize = 23;
/// Total head output channels: `4` scale shrinkage gates + `4 * 23` steering kernel logits.
const HEAD_CH: usize = NUM_SCALES + NUM_SCALES * NUM_TAPS;

/// The 23 strictly centrosymmetric offsets `(dz, dy, dx)` in `[-2, 2]^3`.
/// Index `0` is `(0, 0, 0)`; each `m >= 1` represents the antipodal pair `±(dz, dy, dx)`
/// with kernel weight `0.5` at `+delta` and `0.5` at `-delta` (exact real zero-phase!).
pub const SYM_OFFSETS: [[isize; 3]; NUM_TAPS] = [
    [0, 0, 0],
    // Ring 1 (d=1): all 13 antipodal pairs of the full 3x3x3 neighborhood
    [0, 0, 1],
    [0, 1, 0],
    [1, 0, 0],
    [0, 1, 1],
    [0, 1, -1],
    [1, 0, 1],
    [1, 0, -1],
    [1, 1, 0],
    [1, -1, 0],
    [1, 1, 1],
    [1, 1, -1],
    [1, -1, 1],
    [1, -1, -1],
    // Ring 2 (d=2): 3 principal axes + 6 face diagonals in 5x5x5
    [0, 0, 2],
    [0, 2, 0],
    [2, 0, 0],
    [0, 2, 2],
    [0, 2, -2],
    [2, 0, 2],
    [2, 0, -2],
    [2, 2, 0],
    [2, -2, 0],
];

/// Inference mode for `M_1+` (`SymKPN-3D`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymInferMode {
    /// Standard N2N averaging: `(1/K) * sum_k M_1+(u_{-k})`.
    RawFoldAvg,
    /// Zero-bias cross-fold filtering: predicts `(g, p)` from `(K-1)/K`-dose `u_{-k}`
    /// and applies the zero-phase filter to the statistically independent fold `u_k`.
    CrossFold,
    /// Fold-averaged kernel `(g_bar, p_bar)` applied to full-dose `u_full` (no noise-boosting rescaling).
    FoldKernelFull,
    /// Fast 1x single-pass directly on `u_full`.
    SinglePassFull,
}

/// Configuration for `M_1+` (`SymKPN-3D`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SymConfig {
    pub cube: usize,
    pub width: usize,
    pub count: usize,
    pub steps: usize,
    pub batch: usize,
    pub lr: f64,
    pub weight_decay: f32,
    pub loss_mode: LossMode,
    pub wedge_weight: f32,
    pub bg_frac: f32,
    pub val_every: usize,
    pub seed: u64,
    pub tilt_range: [f32; 2],
}

impl Default for SymConfig {
    fn default() -> Self {
        Self {
            cube: 64,
            width: 24,
            count: 96,
            steps: 250,
            batch: 2,
            lr: 2e-3,
            weight_decay: 1e-4,
            loss_mode: LossMode::FisherWhitened,
            wedge_weight: 0.25,
            bg_frac: 0.20,
            val_every: 25,
            seed: 42,
            tilt_range: [-60.0, 60.0],
        }
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SymFitReport {
    pub k_folds: usize,
    pub param_count: usize,
    pub train_cubes: usize,
    pub val_cubes: usize,
    pub zero_signal_detected: bool,
    pub init_val_loss: f32,
    pub best_val_loss: f32,
    pub best_step: usize,
    pub final_train_loss: f32,
    pub scale_g_m0: Vec<f32>,
    pub scale_fsc: Vec<f32>,
    pub scale_rms: Vec<f32>,
    pub elapsed_sec: f64,
}

#[inline]
fn raised_cosine_drop(r: f64, r0: f64, r1: f64) -> f64 {
    if r <= r0 {
        1.0
    } else if r >= r1 {
        0.0
    } else {
        let u = (r - r0) / (r1 - r0);
        (0.5 * std::f64::consts::PI * u).cos().powi(2)
    }
}

#[inline]
fn fft_freq_cyc(i: usize, n: usize) -> f64 {
    let k = if i <= n / 2 { i as f64 } else { i as f64 - n as f64 };
    k / n as f64
}

/// Builds the exact 4-scale isotropic radial zero-phase Fourier masks `[NUM_SCALES][n][n][n]`.
/// Strictly non-negative, Hermitian symmetric (`W_s(k) == W_s(-k)`), and `sum_s W_s(k) == 1.0`.
pub fn build_radial_masks(n: usize) -> Vec<f32> {
    let n3 = n * n * n;
    let mut masks = vec![0.0f32; NUM_SCALES * n3];
    let cuts = [(0.05, 0.11), (0.14, 0.23), (0.27, 0.37)];
    for kz in 0..n {
        let fz = fft_freq_cyc(kz, n);
        for ky in 0..n {
            let fy = fft_freq_cyc(ky, n);
            for kx in 0..n {
                let fx = fft_freq_cyc(kx, n);
                let idx = (kz * n + ky) * n + kx;
                let r = (fx * fx + fy * fy + fz * fz).sqrt();
                let r0 = raised_cosine_drop(r, cuts[0].0, cuts[0].1);
                let rem0 = 1.0 - r0;
                let r1 = rem0 * raised_cosine_drop(r, cuts[1].0, cuts[1].1);
                let rem1 = rem0 - r1;
                let r2 = rem1 * raised_cosine_drop(r, cuts[2].0, cuts[2].1);
                let r3 = (rem1 - r2).max(0.0);
                masks[idx] = r0 as f32;
                masks[n3 + idx] = r1 as f32;
                masks[2 * n3 + idx] = r2 as f32;
                masks[3 * n3 + idx] = r3 as f32;
            }
        }
    }
    masks
}

/// Builds the fixed non-trainable `[NUM_TAPS, 1, 5, 5, 5]` centrosymmetric zero-phase kernel bank.
pub fn build_sym_kernel_bank(dev: &Device) -> Tensor<5> {
    let mut w = vec![0.0f32; NUM_TAPS * 125];
    for (m, &[dz, dy, dx]) in SYM_OFFSETS.iter().enumerate() {
        let base = m * 125;
        if dz == 0 && dy == 0 && dx == 0 {
            w[base + (2 * 5 + 2) * 5 + 2] = 1.0;
        } else {
            let (pz, py, px) = ((2 + dz) as usize, (2 + dy) as usize, (2 + dx) as usize);
            let (nz, ny, nx) = ((2 - dz) as usize, (2 - dy) as usize, (2 - dx) as usize);
            w[base + (pz * 5 + py) * 5 + px] = 0.5;
            w[base + (nz * 5 + ny) * 5 + nx] = 0.5;
        }
    }
    Tensor::<5>::from_data(TensorData::new(w, [NUM_TAPS, 1, 5, 5, 5]), dev)
}

/// Decomposes `u` `[B, n, n, n]` into `4` exact zero-phase radial scales `[B, 4, n, n, n]`
/// (only 4 inverse 3D DFTs — 6× faster than 25-band icosahedral decomposition!).
pub fn decompose_radial(
    u: Tensor<4>,
    masks: &Tensor<5>,
    c: &Tensor<2>,
    s: &Tensor<2>,
    s_neg: &Tensor<2>,
) -> Tensor<5> {
    let [b, n, _, _] = u.dims();
    let inv_n3 = 1.0 / (n * n * n) as f32;
    let (re, im) = dft3(u, None, c, s);
    let re5 = re.reshape([b, 1, n, n, n]) * masks.clone();
    let im5 = im.reshape([b, 1, n, n, n]) * masks.clone();
    let scales = idft3_real(
        re5.reshape([b * NUM_SCALES, n, n, n]),
        im5.reshape([b * NUM_SCALES, n, n, n]),
        c,
        s_neg,
    ) * inv_n3;
    scales.reshape([b, NUM_SCALES, n, n, n])
}

/// Computes all `NUM_TAPS = 23` centrosymmetric zero-phase basis volumes for all `NUM_SCALES = 4`
/// radial scales in ONE fixed `conv3d` call on `dev`:
/// input `[B, 4, n, n, n]` -> output `Vec<Tensor<5>>` of length 4, each `[B, 23, n, n, n]`.
pub fn compute_sym_basis(scales: &Tensor<5>, kbank: &Tensor<5>) -> [Tensor<5>; NUM_SCALES] {
    let [b, _, n, _, _] = scales.dims();
    let flat = scales.clone().reshape([b * NUM_SCALES, 1, n, n, n]);
    let opts = ConvOptions::new([1, 1, 1], [2, 2, 2], [1, 1, 1], 1);
    let all = fn_conv3d(flat, kbank.clone(), None, opts); // [B*4, 23, n, n, n]
    let all = all.reshape([b, NUM_SCALES * NUM_TAPS, n, n, n]);
    std::array::from_fn(|s| all.clone().narrow(1, s * NUM_TAPS, NUM_TAPS))
}

/// Compact multi-scale 3D backbone predicting per-voxel scale shrinkage gates `g_s in (0, 1)`
/// and convex 23-direction zero-phase steering weights `p_{s, m}` (`sum_m p == 1`).
#[derive(Module, Debug)]
pub struct SymNet {
    enc0_a: Conv3d,
    enc0_b: Conv3d,
    down1: Conv3d,
    enc1: Conv3d,
    down2: Conv3d,
    bot: Conv3d,
    raise1: Conv3d,
    dec1: Conv3d,
    raise0: Conv3d,
    dec0: Conv3d,
    head: Conv3d,
}

impl SymNet {
    /// Warm-starts `SymNet` from the 3.5σ-gated radial Wiener baseline `g_m0`:
    /// `head.weight == 0`, gate biases = `logit(g_m0[s])`, kernel center bias = `+3.5`
    /// (mildly centered delta kernel with healthy initial softmax gradients across all 22 directions!).
    pub fn new(width: usize, init_g_m0: &[f32; NUM_SCALES], dev: &Device) -> Self {
        let w = width.max(8);
        let c3 = |ci, co| Conv3dConfig::new([ci, co], [3, 3, 3]).with_padding(PaddingConfig3d::Same).init(dev);
        let d2 = |ci, co| Conv3dConfig::new([ci, co], [2, 2, 2]).with_stride([2, 2, 2]).init(dev);
        let mut head = Conv3dConfig::new([w, HEAD_CH], [1, 1, 1])
            .with_initializer(Initializer::Zeros)
            .init(dev);
        let mut bias = vec![0.0f32; HEAD_CH];
        for s in 0..NUM_SCALES {
            let p = init_g_m0[s].clamp(0.005, 0.995);
            bias[s] = (p / (1.0 - p)).ln();
            bias[NUM_SCALES + s * NUM_TAPS] = 3.5; // center tap m=0
        }
        if let Some(b) = head.bias.as_mut() {
            let t = Tensor::<1>::from_data(TensorData::new(bias, [HEAD_CH]), dev).require_grad();
            *b = Param::initialized(b.id, t);
        }
        Self {
            enc0_a: c3(NUM_SCALES * 2, w),
            enc0_b: c3(w, w),
            down1: d2(w, w),
            enc1: c3(w, w),
            down2: d2(w, w),
            bot: c3(w, w),
            raise1: c3(w, w),
            dec1: c3(w * 2, w),
            raise0: c3(w, w),
            dec0: c3(w * 2, w),
            head,
        }
    }

    pub fn param_count(&self) -> usize {
        let w = self.head.weight.dims()[1];
        let mut total = 0usize;
        total += NUM_SCALES * 2 * w * 27 + w;
        total += 5 * (w * w * 27 + w);
        total += 2 * (w * w * 8 + w);
        total += 2 * (2 * w * w * 27 + w);
        total += w * HEAD_CH + HEAD_CH;
        total
    }

    /// Predicts `(g_scales, p_kernels)`:
    /// - `g_scales`: `[B, 4, n, n, n]` in `(0, 1)`
    /// - `p_kernels`: `[Tensor<5>; 4]`, each `[B, 23, n, n, n]` (`>= 0`, `sum_m == 1`).
    pub fn forward_params(
        &self,
        u_scales: &Tensor<5>,
        inv_scale_rms: &Tensor<5>,
    ) -> (Tensor<5>, [Tensor<5>; NUM_SCALES]) {
        const SLOPE: f32 = 0.1;
        let u_norm = (u_scales.clone() * inv_scale_rms.clone()).clamp(-8.0, 8.0);
        let feat = Tensor::cat(vec![u_norm.clone(), u_norm.abs()], 1);

        let e0a = conv3d_act(&self.enc0_a, feat, SLOPE);
        let e0 = conv3d_act(&self.enc0_b, e0a.clone(), SLOPE) + e0a;

        let d1 = conv3d_act(&self.down1, e0.clone(), SLOPE);
        let e1 = conv3d_act(&self.enc1, d1.clone(), SLOPE) + d1;

        let d2 = conv3d_act(&self.down2, e1.clone(), SLOPE);
        let b = conv3d_act(&self.bot, d2.clone(), SLOPE) + d2;

        let u1 = raise3d_act(&self.raise1, b, SLOPE);
        let h1 = conv3d_cat_act(&self.dec1, u1, e1, SLOPE);

        let u0 = raise3d_act(&self.raise0, h1, SLOPE);
        let h0 = conv3d_cat_act(&self.dec0, u0, e0, SLOPE);

        let logits = conv3d(&self.head, h0); // [B, 96, n, n, n]
        let g_scales = sigmoid(logits.clone().narrow(1, 0, NUM_SCALES));
        let p_kernels = std::array::from_fn(|s| {
            softmax(logits.clone().narrow(1, NUM_SCALES + s * NUM_TAPS, NUM_TAPS), 1)
        });
        (g_scales, p_kernels)
    }

    /// Combines `(g_scales, p_kernels)` with precomputed zero-phase centrosymmetric `basis`
    /// -> `[B, 1, n, n, n]`.
    pub fn apply_params(
        g_scales: &Tensor<5>,
        p_kernels: &[Tensor<5>; NUM_SCALES],
        basis: &[Tensor<5>; NUM_SCALES],
    ) -> Tensor<5> {
        let mut acc = g_scales.clone().narrow(1, 0, 1) * (p_kernels[0].clone() * basis[0].clone()).sum_dim(1);
        for s in 1..NUM_SCALES {
            let term = g_scales.clone().narrow(1, s, 1) * (p_kernels[s].clone() * basis[s].clone()).sum_dim(1);
            acc = acc + term;
        }
        acc
    }

    pub fn forward_from_precomp(
        &self,
        u_scales: &Tensor<5>,
        basis: &[Tensor<5>; NUM_SCALES],
        inv_scale_rms: &Tensor<5>,
    ) -> Tensor<5> {
        let (g, p) = self.forward_params(u_scales, inv_scale_rms);
        Self::apply_params(&g, &p, basis)
    }
}

#[derive(Clone, Debug)]
pub struct TrainedSym {
    pub net: SymNet,
    pub cfg: SymConfig,
    pub k_folds: usize,
    pub mean: f32,
    pub std: f32,
    pub scale_rms: [f32; NUM_SCALES],
    pub scale_g_m0: [f32; NUM_SCALES],
    pub report: SymFitReport,
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        if n <= 1 { 0 } else { (self.next_u64() as usize) % n }
    }
    fn bool(&mut self) -> bool {
        (self.next_u64() & 1) != 0
    }
}

fn flip_cube(v: &[f32], n: usize, flip: [bool; 3]) -> Vec<f32> {
    if !flip[0] && !flip[1] && !flip[2] {
        return v.to_vec();
    }
    let mut out = vec![0.0f32; n * n * n];
    for z in 0..n {
        let sz = if flip[2] { n - 1 - z } else { z };
        for y in 0..n {
            let sy = if flip[1] { n - 1 - y } else { y };
            let src = (sz * n + sy) * n;
            let dst = (z * n + y) * n;
            if flip[0] {
                for x in 0..n {
                    out[dst + x] = v[src + (n - 1 - x)];
                }
            } else {
                out[dst..dst + n].copy_from_slice(&v[src..src + n]);
            }
        }
    }
    out
}

fn extract_fold_pair(folds: &[Vol], o: [isize; 3], n: usize, k_tgt: usize, flip: [bool; 3]) -> (Vec<f32>, Vec<f32>) {
    let k = folds.len();
    let inv_km1 = 1.0 / (k - 1) as f32;
    let n3 = n * n * n;
    let mut inp = vec![0.0f32; n3];
    let mut tgt = vec![0.0f32; n3];
    for (fi, fv) in folds.iter().enumerate() {
        let cube = flip_cube(&fv.cube(o, [n; 3]), n, flip);
        if fi == k_tgt {
            tgt = cube;
        } else {
            for (dst, &v) in inp.iter_mut().zip(&cube) {
                *dst += v * inv_km1;
            }
        }
    }
    (inp, tgt)
}

fn sample_kfold_cubes(folds: &[Vol], side: usize, count: usize, bg_frac: f32, seed: u64) -> (Vec<[isize; 3]>, Vec<[isize; 3]>) {
    let dims = folds[0].n;
    let k = folds.len() as f64;
    let mut rng = Rng(seed | 1);
    let tries = (count * 8).max(256);
    let pick_ax = |rng: &mut Rng, len: usize, ax: usize| -> isize {
        if len <= side {
            return (len as isize - side as isize) / 2;
        }
        let m = if ax < 2 { (len / 16).min((len - side) / 2) } else { 0 };
        (m + rng.below(len - side - 2 * m + 1)) as isize
    };
    let origins: Vec<[isize; 3]> = (0..tries)
        .map(|_| [pick_ax(&mut rng, dims[0], 0), pick_ax(&mut rng, dims[1], 1), pick_ax(&mut rng, dims[2], 2)])
        .collect();

    let reflect = |i: isize, n: usize| -> usize {
        if n <= 1 { return 0; }
        let p = 2 * n as isize - 2;
        let r = i.rem_euclid(p);
        (if r < n as isize { r } else { p - r }) as usize
    };

    let mut cands: Vec<([isize; 3], f32, f32)> = origins
        .par_iter()
        .map(|&o| {
            let (mut n_pts, mut sum_m, mut sum_m2, mut peak) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            let mut sum_k = vec![0.0f64; folds.len()];
            let mut sum_k2 = vec![0.0f64; folds.len()];
            for z in (0..side).step_by(2) {
                let rz = reflect(o[2] + z as isize, dims[2]);
                for y in (0..side).step_by(2) {
                    let ry = reflect(o[1] + y as isize, dims[1]);
                    let base = (rz * dims[1] + ry) * dims[0];
                    for x in (0..side).step_by(2) {
                        let idx = base + reflect(o[0] + x as isize, dims[0]);
                        let mut m_val = 0.0f64;
                        for (fi, fv) in folds.iter().enumerate() {
                            let val = fv.v[idx] as f64;
                            sum_k[fi] += val;
                            sum_k2[fi] += val * val;
                            m_val += val;
                        }
                        m_val /= k;
                        sum_m += m_val;
                        sum_m2 += m_val * m_val;
                        peak = peak.max(m_val.abs() as f32);
                        n_pts += 1.0;
                    }
                }
            }
            let var_m = sum_m2 / n_pts - (sum_m / n_pts).powi(2);
            let mean_var_k: f64 = (0..folds.len()).map(|fi| sum_k2[fi] / n_pts - (sum_k[fi] / n_pts).powi(2)).sum::<f64>() / k;
            let cross_cov = ((k * var_m - mean_var_k) / (k - 1.0)) as f32;
            (o, cross_cov, peak)
        })
        .collect();

    let mut peaks: Vec<f32> = cands.iter().map(|c| c.2).collect();
    peaks.sort_by(f32::total_cmp);
    let med_peak = peaks.get(peaks.len() / 2).copied().unwrap_or(1.0).max(1e-6);
    cands.retain(|c| c.2 <= 4.0 * med_peak);
    if cands.is_empty() {
        return (origins.into_iter().take(count).collect(), vec![]);
    }
    cands.sort_by(|a, b| b.1.total_cmp(&a.1));

    let want_bg = ((count as f32) * bg_frac.clamp(0.0, 0.5)).round() as usize;
    let want_sig = count.saturating_sub(want_bg).max(1);
    let want_val = (count / 6).max(4);
    let overlap = |p: &[isize; 3], q: &[isize; 3]| (0..3).all(|ax| (p[ax] - q[ax]).unsigned_abs() < side);

    let sig_pool: Vec<[isize; 3]> = cands.iter().map(|c| c.0).collect();
    let bg_pool: Vec<[isize; 3]> = cands.iter().rev().map(|c| c.0).collect();
    let mut ordered = Vec::with_capacity(cands.len());
    let (mut si, mut bi) = (0usize, 0usize);
    let bg_step = if want_bg > 0 { (want_sig / want_bg).max(2) } else { usize::MAX };
    while ordered.len() < cands.len() && (si < sig_pool.len() || bi < bg_pool.len()) {
        if ordered.len() % (bg_step + 1) == bg_step && bi < bg_pool.len() {
            ordered.push(bg_pool[bi]);
            bi += 1;
        } else if si < sig_pool.len() {
            ordered.push(sig_pool[si]);
            si += 1;
        } else {
            ordered.push(bg_pool[bi]);
            bi += 1;
        }
    }

    let mut train = Vec::with_capacity(count);
    let mut val = Vec::with_capacity(want_val);
    for (idx, o) in ordered.into_iter().enumerate() {
        if train.len() >= count && val.len() >= want_val {
            break;
        }
        if idx % 6 == 3 && val.len() < want_val && !train.iter().any(|t| overlap(t, &o)) {
            val.push(o);
        } else if train.len() < count && !val.iter().any(|v| overlap(v, &o)) {
            train.push(o);
        }
    }
    if val.is_empty() && cands.len() >= 2 {
        val.push(cands[cands.len() / 2].0);
    }
    if train.is_empty() {
        train.push(cands[0].0);
    }
    (train, val)
}

struct ScaleStats {
    scale_rms: [f32; NUM_SCALES],
    scale_g_m0: [f32; NUM_SCALES],
    scale_fsc: [f32; NUM_SCALES],
    w_loss: Vec<f32>,
    zero_signal_detected: bool,
}

fn measure_scale_stats(
    dev: &Device,
    folds: &[Vol],
    origins: &[[isize; 3]],
    cfg: &SymConfig,
    masks_host: &[f32],
    masks_dev: &Tensor<5>,
    taper_host: &[f32],
    c0: &Tensor<2>,
    s0: &Tensor<2>,
    s0_neg: &Tensor<2>,
) -> ScaleStats {
    let n = cfg.cube;
    let n3 = n * n * n;
    let k = folds.len();
    let sample_n = origins.len().min(24).max(1);
    let step = (origins.len() / sample_n).max(1);
    let picks: Vec<[isize; 3]> = origins.iter().step_by(step).take(sample_n).copied().collect();

    let tap4 = Tensor::<4>::from_data(TensorData::new(taper_host.to_vec(), [1, n, n, n]), dev);
    let tap5 = tap4.clone().reshape([1, 1, n, n, n]);
    let mut sum_cross = [0.0f64; NUM_SCALES];
    let mut sum_pin = [0.0f64; NUM_SCALES];
    let mut sum_ptgt = [0.0f64; NUM_SCALES];
    let mut n_vox = 0.0f64;
    let mut acc_npsd = Tensor::<3>::zeros([n, n, n], dev);
    let inv_k = 1.0 / k as f32;
    let inv_km1 = 1.0 / (k - 1) as f32;

    for &o in &picks {
        let mut flat = Vec::with_capacity(k * n3);
        for fv in folds {
            flat.extend_from_slice(&fv.cube(o, [n; 3]));
        }
        let vf = Tensor::<4>::from_data(TensorData::new(flat, [k, n, n, n]), dev);
        let v_bar = vf.clone().sum_dim(0) * inv_k;
        let diff = (vf.clone() - v_bar.clone()) * tap4.clone();
        let (dr, di) = dft3(diff, None, c0, s0);
        acc_npsd = acc_npsd + (dr.clone() * dr + di.clone() * di).sum_dim(0).reshape([n, n, n]) * inv_km1;

        let v_in = (v_bar * (k as f32) - vf.clone()) * inv_km1;
        let b_in = decompose_radial(v_in, masks_dev, c0, s0, s0_neg) * tap5.clone();
        let b_tgt = decompose_radial(vf, masks_dev, c0, s0, s0_neg) * tap5.clone();

        let pin = (b_in.clone() * b_in.clone()).reshape([k, NUM_SCALES, n3]).sum_dim(2).sum_dim(0).reshape([NUM_SCALES]);
        let ptgt = (b_tgt.clone() * b_tgt.clone()).reshape([k, NUM_SCALES, n3]).sum_dim(2).sum_dim(0).reshape([NUM_SCALES]);
        let cross = (b_in * b_tgt).reshape([k, NUM_SCALES, n3]).sum_dim(2).sum_dim(0).reshape([NUM_SCALES]);
        let v_pin: Vec<f32> = pin.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let v_ptgt: Vec<f32> = ptgt.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let v_cross: Vec<f32> = cross.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        for s in 0..NUM_SCALES {
            sum_pin[s] += v_pin[s] as f64;
            sum_ptgt[s] += v_ptgt[s] as f64;
            sum_cross[s] += v_cross[s] as f64;
        }
        n_vox += (k * n3) as f64;
    }

    let tap2_mean: f64 = taper_host.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / n3 as f64;
    let eff_vox = (n_vox * tap2_mean).max(1.0);
    let mut scale_rms = [1.0f32; NUM_SCALES];
    let mut scale_g_m0 = [0.006f32; NUM_SCALES];
    let mut scale_fsc = [0.0f32; NUM_SCALES];
    let mut any_sig = false;

    for s in 0..NUM_SCALES {
        scale_rms[s] = (sum_pin[s] / eff_vox).sqrt().max(1e-4) as f32;
        let denom = (sum_pin[s] * sum_ptgt[s]).sqrt();
        let fsc = if denom > 1e-20 { sum_cross[s] / denom } else { 0.0 };
        scale_fsc[s] = fsc as f32;
        let s2: f64 = masks_host[s * n3..(s + 1) * n3].iter().map(|&w| (w as f64).powi(2)).sum();
        let dof = (0.5 * s2 * (picks.len() as f64) * ((k - 1) as f64)).max(4.0);
        let thresh = 3.5 * (2.0 / dof).sqrt();
        if fsc > thresh && sum_pin[s] > 1e-20 {
            any_sig = true;
            scale_g_m0[s] = (sum_cross[s] / sum_pin[s]).clamp(0.01, 0.99) as f32;
        } else {
            scale_g_m0[s] = 0.006;
        }
    }

    let npsd_vec: Vec<f32> = (acc_npsd / (picks.len().max(1) as f32))
        .into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .unwrap();
    let obs_mask = build_tilt_cone_mask(n, cfg.tilt_range);

    let w_loss = match cfg.loss_mode {
        LossMode::SpatialL2 => vec![1.0f32; n3],
        LossMode::ConeL2 => {
            let mut w: Vec<f32> = obs_mask.iter().map(|&m| if m > 0.5 { 1.0 } else { cfg.wedge_weight.max(0.0) }).collect();
            let inv = (n3 as f64 / w.iter().map(|&v| v as f64).sum::<f64>().max(1e-12)) as f32;
            for x in &mut w { *x *= inv; }
            w
        }
        LossMode::FisherWhitened | LossMode::TemperedFisher => {
            let mut smooth_n = vec![0.0f32; n3];
            for z in 0..n {
                for y in 0..n {
                    for x in 0..n {
                        let mut acc = 0.0f64;
                        for dz in [n - 1, 0, 1] {
                            let zz = (z + dz) % n;
                            for dy in [n - 1, 0, 1] {
                                let yy = (y + dy) % n;
                                let row = (zz * n + yy) * n;
                                for dx in [n - 1, 0, 1] {
                                    acc += npsd_vec[row + (x + dx) % n] as f64;
                                }
                            }
                        }
                        smooth_n[(z * n + y) * n + x] = (acc / 27.0) as f32;
                    }
                }
            }
            let mut obs_vals: Vec<f32> = smooth_n
                .iter()
                .zip(&obs_mask)
                .filter_map(|(&p, &m)| (m > 0.5 && p > 1e-12).then_some(p))
                .collect();
            obs_vals.sort_by(f32::total_cmp);
            let med_n = obs_vals.get(obs_vals.len() / 2).copied().unwrap_or(1.0).max(1e-12);
            let floor = 0.05 * med_n;
            let tempered = cfg.loss_mode == LossMode::TemperedFisher;
            let mut w = vec![0.0f32; n3];
            for i in 0..n3 {
                w[i] = if obs_mask[i] > 0.5 {
                    let ratio = med_n / (smooth_n[i] + floor);
                    if tempered { ratio.sqrt().clamp(0.25, 4.0) } else { ratio.clamp(0.1, 10.0) }
                } else {
                    cfg.wedge_weight.max(0.0)
                };
            }
            let inv = (n3 as f64 / w.iter().map(|&v| v as f64).sum::<f64>().max(1e-12)) as f32;
            for x in &mut w { *x *= inv; }
            w
        }
    };

    ScaleStats {
        scale_rms,
        scale_g_m0,
        scale_fsc,
        w_loss,
        zero_signal_detected: !any_sig,
    }
}

fn eval_sym_val(
    dev: &Device,
    net: &SymNet,
    folds: &[Vol],
    val_origins: &[[isize; 3]],
    n: usize,
    masks_dev: &Tensor<5>,
    kbank_dev: &Tensor<5>,
    inv_rms_dev: &Tensor<5>,
    taper_dev: &Tensor<5>,
    w_loss_dev: &Tensor<4>,
    c0: &Tensor<2>,
    s0: &Tensor<2>,
    s0_neg: &Tensor<2>,
    loss_mode: LossMode,
) -> f32 {
    if val_origins.is_empty() {
        return 0.0;
    }
    let k = folds.len();
    let n3 = n * n * n;
    let n6 = (n3 as f32) * (n3 as f32);
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    let no_flip = [false, false, false];
    for &o in val_origins {
        let stride_k = if k > 2 && val_origins.len() >= 8 { 2 } else { 1 };
        for k_tgt in (0..k).step_by(stride_k) {
            let (inp, tgt) = extract_fold_pair(folds, o, n, k_tgt, no_flip);
            let t_in = Tensor::<4>::from_data(TensorData::new(inp, [1, n, n, n]), dev);
            let t_tgt = Tensor::<5>::from_data(TensorData::new(tgt, [1, 1, n, n, n]), dev);
            let sc = decompose_radial(t_in, masks_dev, c0, s0, s0_neg);
            let bas = compute_sym_basis(&sc, kbank_dev);
            let pred = net.forward_from_precomp(&sc, &bas, inv_rms_dev);
            let err = (pred - t_tgt) * taper_dev.clone();
            let lt = match loss_mode {
                LossMode::SpatialL2 => err.powf_scalar(2.0).mean(),
                LossMode::ConeL2 | LossMode::FisherWhitened | LossMode::TemperedFisher => spectral_error(err, c0, s0, w_loss_dev.clone()) / n6,
            };
            sum += lt.into_data().convert::<f32>().try_into_vec::<f32>().unwrap()[0] as f64;
            cnt += 1;
        }
    }
    (sum / cnt.max(1) as f64) as f32
}

/// Trains `M_1+` (`SymKPN-3D`) on `K >= 2` independent folds with rotating `(K-1) -> 1`
/// Fisher-whitened risk, exact `M_0` nested warm-start, and non-overlapping spatial early stopping.
pub fn train_sym(dev: &Device, folds_raw: &[&[f32]], dims: [usize; 3], cfg: &SymConfig) -> Result<TrainedSym> {
    let t0 = std::time::Instant::now();
    let n = cfg.cube;
    if n < 16 || n % 4 != 0 {
        bail!("SymKPN cube must be >= 16 and divisible by 4 (got {n})");
    }
    let (folds, mean, std) = standardize_folds(folds_raw, dims)?;
    let k_folds = folds.len();
    let (train_origins, val_origins) = sample_kfold_cubes(&folds, n, cfg.count, cfg.bg_frac, cfg.seed);

    let ad = dev.clone().autodiff();
    let (c0, s0) = dft(n, dev);
    let s0_neg = s0.clone().neg();
    let (c_ad, s_ad) = dft(n, &ad);

    let masks_host = build_radial_masks(n);
    let masks_dev = Tensor::<5>::from_data(TensorData::new(masks_host.clone(), [1, NUM_SCALES, n, n, n]), dev);
    let kbank_dev = build_sym_kernel_bank(dev);
    let taper_host = build_taper_3d(n, (n / 10).clamp(4, 8));
    let taper_dev = Tensor::<5>::from_data(TensorData::new(taper_host.clone(), [1, 1, n, n, n]), dev);
    let taper_ad = Tensor::<5>::from_data(TensorData::new(taper_host.clone(), [1, 1, n, n, n]), &ad);

    let stats = measure_scale_stats(
        dev,
        &folds,
        &train_origins,
        cfg,
        &masks_host,
        &masks_dev,
        &taper_host,
        &c0,
        &s0,
        &s0_neg,
    );

    let inv_rms_vec: Vec<f32> = stats.scale_rms.iter().map(|&r| 1.0 / r.max(1e-4)).collect();
    let inv_rms_dev = Tensor::<5>::from_data(TensorData::new(inv_rms_vec.clone(), [1, NUM_SCALES, 1, 1, 1]), dev);
    let inv_rms_ad = Tensor::<5>::from_data(TensorData::new(inv_rms_vec, [1, NUM_SCALES, 1, 1, 1]), &ad);
    let w_loss_dev = Tensor::<4>::from_data(TensorData::new(stats.w_loss.clone(), [1, n, n, n]), dev);
    let w_loss_ad = Tensor::<4>::from_data(TensorData::new(stats.w_loss.clone(), [1, n, n, n]), &ad);

    ad.seed(cfg.seed);
    let mut net = SymNet::new(cfg.width, &stats.scale_g_m0, &ad);
    let param_count = net.param_count();
    let mut opt = adamw(cfg.weight_decay);

    let init_val = eval_sym_val(
        dev,
        &net.valid(),
        &folds,
        &val_origins,
        n,
        &masks_dev,
        &kbank_dev,
        &inv_rms_dev,
        &taper_dev,
        &w_loss_dev,
        &c0,
        &s0,
        &s0_neg,
        cfg.loss_mode,
    );
    let mut best_net = net.valid();
    let mut best_val = init_val;
    let mut best_step = 0usize;
    let mut last_train_loss = init_val;

    let n3 = n * n * n;
    let n6 = (n3 as f32) * (n3 as f32);
    let bsz = cfg.batch.max(1);
    let mut rng = Rng((cfg.seed ^ 0x5A5A_A5A5_7777_3333) | 1);
    let val_every = cfg.val_every.max(1);

    for step in 1..=cfg.steps {
        let prog = (step - 1) as f64 / cfg.steps.max(1) as f64;
        let lr = cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos()));

        let mut inp_flat = Vec::with_capacity(bsz * n3);
        let mut tgt_flat = Vec::with_capacity(bsz * n3);
        for bi in 0..bsz {
            let o = train_origins[rng.below(train_origins.len())];
            let k_tgt = (step + bi) % k_folds;
            let flip = [rng.bool(), rng.bool(), rng.bool()];
            let (ic, tc) = extract_fold_pair(&folds, o, n, k_tgt, flip);
            inp_flat.extend_from_slice(&ic);
            tgt_flat.extend_from_slice(&tc);
        }
        let t_in = Tensor::<4>::from_data(TensorData::new(inp_flat, [bsz, n, n, n]), dev);
        let t_tgt = Tensor::<5>::from_data(TensorData::new(tgt_flat, [bsz, 1, n, n, n]), dev);

        // Precompute fixed 4-scale radial decomposition + 23-tap centrosymmetric basis on `dev`
        // (ZERO autodiff graph overhead!), then lift onto `ad` without copying.
        let sc = decompose_radial(t_in, &masks_dev, &c0, &s0, &s0_neg);
        let bas_dev = compute_sym_basis(&sc, &kbank_dev);
        let bas_ad: [Tensor<5>; NUM_SCALES] = bas_dev.map(|t| t.autodiff());
        let pred = net.forward_from_precomp(&sc.autodiff(), &bas_ad, &inv_rms_ad);
        let err = (pred - t_tgt.autodiff()) * taper_ad.clone();
        let loss = match cfg.loss_mode {
            LossMode::SpatialL2 => err.powf_scalar(2.0).mean(),
            LossMode::ConeL2 | LossMode::FisherWhitened | LossMode::TemperedFisher => {
                let w_b = w_loss_ad.clone().repeat_dim(0, bsz);
                spectral_error(err, &c_ad, &s_ad, w_b) / (bsz as f32 * n6)
            }
        };

        let lv = loss.clone().into_data().convert::<f32>().try_into_vec::<f32>().unwrap()[0];
        if lv.is_finite() {
            last_train_loss = lv;
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &net);
            net = opt.step(lr, net, grads);
        }

        if step % val_every == 0 || step == cfg.steps {
            let cur_valid = net.valid();
            let vl = eval_sym_val(
                dev,
                &cur_valid,
                &folds,
                &val_origins,
                n,
                &masks_dev,
                &kbank_dev,
                &inv_rms_dev,
                &taper_dev,
                &w_loss_dev,
                &c0,
                &s0,
                &s0_neg,
                cfg.loss_mode,
            );
            if vl.is_finite() && vl < best_val {
                best_val = vl;
                best_step = step;
                best_net = cur_valid;
            }
        }
    }

    let report = SymFitReport {
        k_folds,
        param_count,
        train_cubes: train_origins.len(),
        val_cubes: val_origins.len(),
        zero_signal_detected: stats.zero_signal_detected,
        init_val_loss: init_val,
        best_val_loss: best_val,
        best_step,
        final_train_loss: last_train_loss,
        scale_g_m0: stats.scale_g_m0.to_vec(),
        scale_fsc: stats.scale_fsc.to_vec(),
        scale_rms: stats.scale_rms.to_vec(),
        elapsed_sec: t0.elapsed().as_secs_f64(),
    };

    Ok(TrainedSym {
        net: best_net,
        cfg: cfg.clone(),
        k_folds,
        mean,
        std,
        scale_rms: stats.scale_rms,
        scale_g_m0: stats.scale_g_m0,
        report,
    })
}

fn tile_starts(len: usize, n: usize, stride: usize) -> Vec<isize> {
    if len <= n {
        return vec![(len as isize - n as isize) / 2];
    }
    let mut starts = Vec::new();
    let mut pos = 0usize;
    loop {
        if pos + n >= len {
            starts.push((len - n) as isize);
            break;
        }
        starts.push(pos as isize);
        pos += stride;
    }
    starts
}

fn overlap_weight_3d(n: usize, margin: usize) -> Vec<f32> {
    let m = margin.min(n / 4).max(2);
    let w1d: Vec<f32> = (0..n)
        .map(|i| {
            let d = i.min(n - 1 - i);
            if d >= m {
                1.0
            } else {
                let u = (d as f64 + 0.5) / m as f64;
                (0.5 * (1.0 - (std::f64::consts::PI * u).cos())).max(1e-4) as f32
            }
        })
        .collect();
    let mut out = vec![0.0f32; n * n * n];
    for z in 0..n {
        let wz = w1d[z];
        for y in 0..n {
            let wyz = wz * w1d[y];
            let row = (z * n + y) * n;
            for x in 0..n {
                out[row + x] = wyz * w1d[x];
            }
        }
    }
    out
}

fn scatter_tile(tile: &[f32], o: [isize; 3], n: usize, dims: [usize; 3], w_tile: &[f32], acc: &mut [f64], wsum: &mut [f64]) {
    let [w, h, nz] = dims;
    for tz in 0..n {
        let gz = o[2] + tz as isize;
        if gz < 0 || gz >= nz as isize {
            continue;
        }
        let gz = gz as usize;
        for ty in 0..n {
            let gy = o[1] + ty as isize;
            if gy < 0 || gy >= h as isize {
                continue;
            }
            let gy = gy as usize;
            let dst_row = (gz * h + gy) * w;
            let src_row = (tz * n + ty) * n;
            for tx in 0..n {
                let gx = o[0] + tx as isize;
                if gx < 0 || gx >= w as isize {
                    continue;
                }
                let wt = w_tile[src_row + tx] as f64;
                let di = dst_row + gx as usize;
                acc[di] += tile[src_row + tx] as f64 * wt;
                wsum[di] += wt;
            }
        }
    }
}

/// Applies trained `M_1+` (`SymKPN-3D`) to a single raw volume `[nz][h][w]`.
pub fn apply_sym_single(dev: &Device, model: &TrainedSym, vol_raw: &[f32], dims: [usize; 3]) -> Result<Vec<f32>> {
    let [w, h, nz] = dims;
    let n_vox = w * h * nz;
    if vol_raw.len() != n_vox {
        bail!("volume length {} != expected {n_vox}", vol_raw.len());
    }
    let inv_std = 1.0 / model.std.max(1e-6);
    let norm_v: Vec<f32> = vol_raw.par_iter().map(|&x| (x - model.mean) * inv_std).collect();
    let vol = Vol { n: dims, v: norm_v.into() };

    let n = model.cfg.cube;
    let n3 = n * n * n;
    let overlap = (n / 4).clamp(8, 16);
    let stride = n - overlap;
    let xs = tile_starts(w, n, stride);
    let ys = tile_starts(h, n, stride);
    let zs = tile_starts(nz, n, stride);

    let (c0, s0) = dft(n, dev);
    let s0_neg = s0.clone().neg();
    let masks_dev = Tensor::<5>::from_data(TensorData::new(build_radial_masks(n), [1, NUM_SCALES, n, n, n]), dev);
    let kbank_dev = build_sym_kernel_bank(dev);
    let inv_rms_vec: Vec<f32> = model.scale_rms.iter().map(|&r| 1.0 / r.max(1e-4)).collect();
    let inv_rms_dev = Tensor::<5>::from_data(TensorData::new(inv_rms_vec, [1, NUM_SCALES, 1, 1, 1]), dev);
    let w_tile = overlap_weight_3d(n, overlap / 2 + 2);

    let mut acc = vec![0.0f64; n_vox];
    let mut wsum = vec![0.0f64; n_vox];
    let mut origins = Vec::with_capacity(xs.len() * ys.len() * zs.len());
    for &oz in &zs {
        for &oy in &ys {
            for &ox in &xs {
                origins.push([ox, oy, oz]);
            }
        }
    }

    for chunk in origins.chunks(2) {
        let bs = chunk.len();
        let mut flat = Vec::with_capacity(bs * n3);
        for &o in chunk {
            flat.extend_from_slice(&vol.cube(o, [n; 3]));
        }
        let t_in = Tensor::<4>::from_data(TensorData::new(flat, [bs, n, n, n]), dev);
        let sc = decompose_radial(t_in, &masks_dev, &c0, &s0, &s0_neg);
        let bas = compute_sym_basis(&sc, &kbank_dev);
        let pred = model.net.forward_from_precomp(&sc, &bas, &inv_rms_dev).reshape([bs, n3]);
        let pred_vec: Vec<f32> = pred.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        for (bi, &o) in chunk.iter().enumerate() {
            scatter_tile(&pred_vec[bi * n3..(bi + 1) * n3], o, n, dims, &w_tile, &mut acc, &mut wsum);
        }
    }

    Ok((0..n_vox)
        .into_par_iter()
        .map(|i| {
            let v = if wsum[i] > 1e-12 { acc[i] / wsum[i] } else { 0.0 };
            (v as f32) * model.std + model.mean
        })
        .collect())
}

/// Applies trained `M_1+` (`SymKPN-3D`) to `K >= 2` folds under `SymInferMode`
/// (`RawFoldAvg`, `CrossFold`, `FoldKernelFull`, or `SinglePassFull`).
pub fn apply_sym_full_dose(
    dev: &Device,
    model: &TrainedSym,
    folds_raw: &[&[f32]],
    dims: [usize; 3],
    mode: SymInferMode,
) -> Result<Vec<f32>> {
    let k = folds_raw.len();
    if k < 2 {
        bail!("apply_sym_full_dose requires K >= 2 folds");
    }
    let [w, h, nz] = dims;
    let n_vox = w * h * nz;
    let inv_k = 1.0 / k as f32;
    let full_raw: Vec<f32> = (0..n_vox)
        .into_par_iter()
        .map(|i| folds_raw.iter().map(|f| f[i]).sum::<f32>() * inv_k)
        .collect();

    match mode {
        SymInferMode::SinglePassFull => apply_sym_single(dev, model, &full_raw, dims),
        SymInferMode::RawFoldAvg => {
            let inv_km1 = 1.0 / (k - 1) as f32;
            let mut acc = vec![0.0f64; n_vox];
            for j in 0..k {
                let loo: Vec<f32> = (0..n_vox)
                    .into_par_iter()
                    .map(|i| (full_raw[i] * k as f32 - folds_raw[j][i]) * inv_km1)
                    .collect();
                let den = apply_sym_single(dev, model, &loo, dims)?;
                acc.par_iter_mut().zip(den.par_iter()).for_each(|(a, &d)| *a += d as f64 * inv_k as f64);
            }
            Ok(acc.into_iter().map(|v| v as f32).collect())
        }
        SymInferMode::CrossFold | SymInferMode::FoldKernelFull => {
            let inv_std = 1.0 / model.std.max(1e-6);
            let folds_norm: Vec<Vol> = folds_raw
                .iter()
                .map(|f| {
                    let v: Vec<f32> = f.par_iter().map(|&x| (x - model.mean) * inv_std).collect();
                    Vol { n: dims, v: v.into() }
                })
                .collect();
            let full_norm = Vol {
                n: dims,
                v: full_raw.par_iter().map(|&x| (x - model.mean) * inv_std).collect::<Vec<f32>>().into(),
            };

            let n = model.cfg.cube;
            let n3 = n * n * n;
            let overlap = (n / 4).clamp(8, 16);
            let stride = n - overlap;
            let xs = tile_starts(w, n, stride);
            let ys = tile_starts(h, n, stride);
            let zs = tile_starts(nz, n, stride);

            let (c0, s0) = dft(n, dev);
            let s0_neg = s0.clone().neg();
            let masks_dev = Tensor::<5>::from_data(TensorData::new(build_radial_masks(n), [1, NUM_SCALES, n, n, n]), dev);
            let kbank_dev = build_sym_kernel_bank(dev);
            let inv_rms_vec: Vec<f32> = model.scale_rms.iter().map(|&r| 1.0 / r.max(1e-4)).collect();
            let inv_rms_dev = Tensor::<5>::from_data(TensorData::new(inv_rms_vec, [1, NUM_SCALES, 1, 1, 1]), dev);
            let w_tile = overlap_weight_3d(n, overlap / 2 + 2);

            let mut acc = vec![0.0f64; n_vox];
            let mut wsum = vec![0.0f64; n_vox];
            let inv_km1 = 1.0 / (k - 1) as f32;

            for &oz in &zs {
                for &oy in &ys {
                    for &ox in &xs {
                        let o = [ox, oy, oz];
                        let fcubes: Vec<Vec<f32>> = folds_norm.iter().map(|f| f.cube(o, [n; 3])).collect();
                        let full_cube = full_norm.cube(o, [n; 3]);
                        let mut loo_flat = Vec::with_capacity(k * n3);
                        for j in 0..k {
                            for i in 0..n3 {
                                loo_flat.push((full_cube[i] * k as f32 - fcubes[j][i]) * inv_km1);
                            }
                        }
                        let t_loo = Tensor::<4>::from_data(TensorData::new(loo_flat, [k, n, n, n]), dev);
                        let sc_loo = decompose_radial(t_loo, &masks_dev, &c0, &s0, &s0_neg);
                        let (g_loo, p_loo) = model.net.forward_params(&sc_loo, &inv_rms_dev);

                        let tile: Vec<f32> = if mode == SymInferMode::CrossFold {
                            // Apply K_theta(u_{-j}) to the 100% independent fold u_j, then average across j=0..K!
                            let mut fold_flat = Vec::with_capacity(k * n3);
                            for fc in &fcubes {
                                fold_flat.extend_from_slice(fc);
                            }
                            let t_f = Tensor::<4>::from_data(TensorData::new(fold_flat, [k, n, n, n]), dev);
                            let sc_f = decompose_radial(t_f, &masks_dev, &c0, &s0, &s0_neg);
                            let bas_f = compute_sym_basis(&sc_f, &kbank_dev);
                            let pred_k = SymNet::apply_params(&g_loo, &p_loo, &bas_f); // [K, 1, n, n, n]
                            let pred_avg = pred_k.sum_dim(0).reshape([n3]) * inv_k;
                            pred_avg.into_data().convert::<f32>().try_into_vec::<f32>().unwrap()
                        } else {
                            // FoldKernelFull: average (g_bar, p_bar) across folds, apply to full-dose u_full!
                            let g_bar = g_loo.sum_dim(0) * inv_k;
                            let p_bar: [Tensor<5>; NUM_SCALES] = std::array::from_fn(|s| p_loo[s].clone().sum_dim(0) * inv_k);
                            let t_full = Tensor::<4>::from_data(TensorData::new(full_cube, [1, n, n, n]), dev);
                            let sc_full = decompose_radial(t_full, &masks_dev, &c0, &s0, &s0_neg);
                            let bas_full = compute_sym_basis(&sc_full, &kbank_dev);
                            let pred = SymNet::apply_params(&g_bar, &p_bar, &bas_full).reshape([n3]);
                            pred.into_data().convert::<f32>().try_into_vec::<f32>().unwrap()
                        };
                        scatter_tile(&tile, o, n, dims, &w_tile, &mut acc, &mut wsum);
                    }
                }
            }

            Ok((0..n_vox)
                .into_par_iter()
                .map(|i| {
                    let v = if wsum[i] > 1e-12 { acc[i] / wsum[i] } else { 0.0 };
                    (v as f32) * model.std + model.mean
                })
                .collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gauss(rng: &mut Rng) -> f32 {
        let u1 = (((rng.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64).max(1e-12);
        let u2 = ((rng.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }

    #[test]
    fn sym_kernel_bank_and_radial_pyramid_are_exact_zero_phase() {
        let n = 16;
        let n3 = n * n * n;
        let masks = build_radial_masks(n);
        for i in 0..n3 {
            let s: f32 = (0..NUM_SCALES).map(|b| masks[b * n3 + i]).sum();
            assert!((s - 1.0).abs() < 1e-5, "radial sum {s} != 1");
        }
        let dev = Device::flex();
        let kb = build_sym_kernel_bank(&dev);
        let kv: Vec<f32> = kb.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        for m in 0..NUM_TAPS {
            let sl = &kv[m * 125..(m + 1) * 125];
            let sum: f32 = sl.iter().sum();
            assert!((sum - 1.0).abs() < 1e-6, "tap {m} sum {sum} != 1");
            for z in 0..5 {
                for y in 0..5 {
                    for x in 0..5 {
                        let a = sl[(z * 5 + y) * 5 + x];
                        let b = sl[((4 - z) * 5 + (4 - y)) * 5 + (4 - x)];
                        assert!((a - b).abs() < 1e-6, "tap {m} not centrosymmetric");
                        assert!(a >= 0.0);
                    }
                }
            }
        }
    }

    #[test]
    fn sym_kpn_pure_noise_null_collapses_below_5pct() {
        let dev = Device::flex();
        let dims = [24, 24, 24];
        let n_vox = 24 * 24 * 24;
        let mut rng = Rng(888);
        let folds: Vec<Vec<f32>> = (0..4).map(|_| (0..n_vox).map(|_| gauss(&mut rng)).collect()).collect();
        let refs: Vec<&[f32]> = folds.iter().map(|v| v.as_slice()).collect();
        let cfg = SymConfig {
            cube: 16,
            width: 8,
            count: 8,
            steps: 15,
            batch: 2,
            lr: 2e-3,
            val_every: 5,
            ..Default::default()
        };
        let model = train_sym(&dev, &refs, dims, &cfg).unwrap();
        assert!(model.report.zero_signal_detected);
        let out = apply_sym_full_dose(&dev, &model, &refs, dims, SymInferMode::CrossFold).unwrap();
        let rms = |v: &[f32]| (v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
        let full: Vec<f32> = (0..n_vox).map(|i| 0.25 * (folds[0][i] + folds[1][i] + folds[2][i] + folds[3][i])).collect();
        let ratio = rms(&out) / rms(&full).max(1e-12);
        assert!(ratio < 0.05, "SymKPN pure-noise null ratio {ratio:.4} >= 5%");
    }
}
