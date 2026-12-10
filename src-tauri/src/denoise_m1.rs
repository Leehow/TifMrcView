//! Phase 1 Cryo-ET Denoiser (`M_1`):
//! 3D Icosahedral Multi-Scale Directional Phase-Preserving Shrinkage Network
//! with Rotating `K`-Fold (`(K-1) -> 1`) Training, Empirical `J^{-1}` Fisher-Whitened
//! 3D Spectral Risk, Exact Nested `M_0` Warm-Start, and Closed-Form Full-Dose
//! Wiener Gain Rescaling.
//!
//! Core mathematical properties:
//! 1. **Exact Zero-Phase Partition of Unity (`NUM_BANDS = 25`)**:
//!    `W_0(k) = R_0(|k|)` (isotropic low-pass) and
//!    `W_{1 + (s-1)*6 + j}(k) = R_s(|k|) * (5/6) * (k_hat . d_j)^4` for `s in 1..=4`,
//!    where `{d_j}_{j=0}^5` are the 6 hemispherical icosahedral axes (an exact
//!    spherical 5-design satisfying `sum_{j=0}^5 (k_hat . d_j)^4 == 6/5` identically).
//!    Every `W_b(k) >= 0`, `W_b(-k) = W_b(k)`, and `sum_{b=0}^{24} W_b(k) == 1`,
//!    so `u_b = F^{-1}[W_b F(u)]` is strictly real, zero-phase, and sums identically to `u`.
//! 2. **Non-Negative Spatially-Adaptive Directional Shrinkage**:
//!    `M_1(u)(r) = sum_{b=0}^{24} g_{theta,b}(r) * u_b(r)` with `g_{theta,b}(r) in (0, 1)`.
//!    Initialized with zero head weights and bias `logit(g_{M0,b})`, so step 0 reproduces
//!    the exact 25-band anisotropic directional Wiener baseline `M_0_dir` identically.
//! 3. **Exact Closed-Form Full-Dose Rescaling (`K`-fold -> Full Dose)**:
//!    Trained on `(K-1)/K`-dose input predicting an independent `1/K`-dose fold,
//!    the Bayes-optimal local gate satisfies `g_full = K * g / ((K - 1) + g)`,
//!    preserving `0 -> 0` (pure-noise null) and `1 -> 1` with zero retraining.

use anyhow::{bail, Result};
use burn::module::{Module, Param};
use burn::nn::conv::{Conv3d, Conv3dConfig};
use burn::nn::{Initializer, PaddingConfig3d};
use burn::optim::GradientsParams;
use burn::tensor::activation::sigmoid;
use burn::tensor::{Device, Tensor, TensorData};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::conv_grad::{adamw, conv3d, conv3d_act, conv3d_cat_act, raise3d_act};
use crate::wedge::{dft, dft3, idft3_real, spectral_error, Vol};

/// Number of directional radial shells (`s = 1..=4`).
pub const NUM_RADIAL: usize = 4;
/// Number of icosahedral hemispherical axes (`j = 0..6`).
pub const NUM_DIRS: usize = 6;
/// Total sub-bands: 1 isotropic low-pass + 4 × 6 directional = 25.
pub const NUM_BANDS: usize = 1 + NUM_RADIAL * NUM_DIRS;

/// Spectral loss weighting mode for Phase 1 ablations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LossMode {
    /// Empirical `1 / N_fold(k)` Fisher-whitened loss inside the observed tilt cone,
    /// with a gentle anchor (`wedge_weight`) inside the missing wedge.
    FisherWhitened,
    /// Tempered empirical `1 / sqrt(N_fold(k))` Fisher loss inside the observed tilt cone
    /// (balances global MSE precision weighting with high-frequency gradient strength).
    TemperedFisher,
    /// Uniform `1.0` inside the observed tilt cone, `wedge_weight` inside the missing wedge.
    ConeL2,
    /// Plain tapered spatial MSE (`w(k) == 1` everywhere).
    SpatialL2,
}

/// Full-dose inference mode for verifying the closed-form dose rescaling theorem.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DoseRescaleMode {
    /// No rescaling: averages `M_1(u_{-k})` across folds (standard N2N, biased at `(K-1)/K` dose).
    RawFoldAvg,
    /// Fast single-pass: evaluates `g = g_theta(u_full)`, rescales `g_full = K*g/((K-1)+g)`,
    /// and applies to `u_full` sub-bands.
    SinglePassRescaled,
    /// Distribution-matched fold-averaged gate: computes `g_bar = (1/K) sum_k g_theta(u_{-k})`
    /// (zero input-SNR covariate shift vs training!), rescales `g_full = K*g_bar/((K-1)+g_bar)`,
    /// and applies to full-dose `u_full` sub-bands.
    FoldGateRescaled,
}

/// Configuration for `M_1` training and tiled inference.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct M1Config {
    /// Cube side length (power of 2, e.g. 64, hits native Metal `rfft3` kernels).
    pub cube: usize,
    /// Gate network channel width (`16` -> ~71k params, `24` -> ~144k params).
    pub width: usize,
    /// Number of training cubes sampled from the volume (plus ~15% non-overlapping val cubes).
    pub count: usize,
    /// Optimization steps.
    pub steps: usize,
    /// Mini-batch size per step.
    pub batch: usize,
    /// Peak AdamW learning rate (cosine decayed to `0.1 * lr`).
    pub lr: f64,
    /// Decoupled AdamW weight decay on multi-dimensional conv weights.
    pub weight_decay: f32,
    /// Spectral loss weighting mode.
    pub loss_mode: LossMode,
    /// Loss anchor weight inside the missing wedge (prevents spurious wedge spillover).
    pub wedge_weight: f32,
    /// Fraction of sampled cubes drawn from quiet/empty-ice background (`0.20`).
    pub bg_frac: f32,
    /// Validation check interval in steps (`25`).
    pub val_every: usize,
    /// Random seed for reproducible cube sampling, flips, and weight initialization.
    pub seed: u64,
    /// Optional tilt range `[min_deg, max_deg]` defining the observed Fourier cone.
    pub tilt_range: [f32; 2],
}

impl Default for M1Config {
    fn default() -> Self {
        Self {
            cube: 64,
            width: 16,
            count: 96,
            steps: 300,
            batch: 4,
            lr: 3e-3,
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

/// Summary diagnostics emitted by `train_m1`.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct M1FitReport {
    pub k_folds: usize,
    pub param_count: usize,
    pub train_cubes: usize,
    pub val_cubes: usize,
    pub zero_signal_detected: bool,
    pub init_val_loss: f32,
    pub best_val_loss: f32,
    pub best_step: usize,
    pub final_train_loss: f32,
    pub band_g_m0: Vec<f32>,
    pub band_fsc: Vec<f32>,
    pub band_rms: Vec<f32>,
    pub elapsed_sec: f64,
}

/// Returns the 6 unit hemispherical axes of a regular icosahedron (an exact spherical 5-design).
pub fn icosahedral_axes() -> [[f64; 3]; NUM_DIRS] {
    let phi = 0.5 * (1.0 + 5.0_f64.sqrt());
    let inv = 1.0 / (1.0 + phi * phi).sqrt();
    [
        [0.0, inv, phi * inv],
        [0.0, -inv, phi * inv],
        [inv, phi * inv, 0.0],
        [-inv, phi * inv, 0.0],
        [phi * inv, 0.0, inv],
        [-phi * inv, 0.0, inv],
    ]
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

/// Builds the exact 25-band zero-phase real symmetric 3D Fourier filterbank masks
/// `[NUM_BANDS][n][n][n]` in unshifted FFT order (`z`, `y`, `x`).
///
/// Guarantees:
/// - `W_b(k) >= 0` everywhere
/// - `W_b(-k) == W_b(k)` (exact real zero-phase spatial filters)
/// - `sum_{b=0}^{24} W_b(k) == 1.0` to float32 precision at every frequency `k`.
pub fn build_subband_masks(n: usize) -> Vec<f32> {
    let axes = icosahedral_axes();
    let n3 = n * n * n;
    let mut masks = vec![0.0f32; NUM_BANDS * n3];
    // Smooth Meyer-like radial transition intervals in cycles/voxel.
    // Covers the entire cryo-ET FSC cliff across 4 directional scales + isotropic DC/low-pass.
    let cuts = [(0.03, 0.08), (0.08, 0.16), (0.16, 0.26), (0.26, 0.38)];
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
                let rem2 = rem1 - r2;
                let r3 = rem2 * raised_cosine_drop(r, cuts[3].0, cuts[3].1);
                let r4 = (rem2 - r3).max(0.0);

                masks[idx] = r0 as f32;
                if r > 1e-12 {
                    let (ux, uy, uz) = (fx / r, fy / r, fz / r);
                    let shells = [r1, r2, r3, r4];
                    for j in 0..NUM_DIRS {
                        let d = axes[j];
                        let dot = ux * d[0] + uy * d[1] + uz * d[2];
                        let omega = (5.0 / 6.0) * dot.powi(4);
                        for (s_idx, &rs) in shells.iter().enumerate() {
                            let band = 1 + s_idx * NUM_DIRS + j;
                            masks[band * n3 + idx] = (rs * omega) as f32;
                        }
                    }
                }
            }
        }
    }
    // Enforce exact discrete Hermitian symmetry `W_b(k) == W_b(-k mod n)` on the
    // Nyquist boundary planes (`kx == n/2`, `ky == n/2`, `kz == n/2`), where `+0.5`
    // and `-0.5` alias to the same grid index. Averaging `(idx, nidx)` preserves
    // non-negativity and `sum_b W_b(k) == 1` identically!
    for kz in 0..n {
        let nkz = (n - kz) % n;
        for ky in 0..n {
            let nky = (n - ky) % n;
            for kx in 0..n {
                let nkx = (n - kx) % n;
                let idx = (kz * n + ky) * n + kx;
                let nidx = (nkz * n + nky) * n + nkx;
                if idx < nidx {
                    for b in 0..NUM_BANDS {
                        let base = b * n3;
                        let avg = 0.5 * (masks[base + idx] + masks[base + nidx]);
                        masks[base + idx] = avg;
                        masks[base + nidx] = avg;
                    }
                }
            }
        }
    }
    masks
}

/// Builds the 3D cosine taper `[1, 1, n, n, n]` (0 at borders, 1 inside core)
/// matching `wedge.rs` to eliminate periodic FFT wrap-around edge leakage in the loss.
pub fn build_taper_3d(n: usize, margin: usize) -> Vec<f32> {
    let m = margin.min(n / 4).max(1);
    let w1d: Vec<f32> = (0..n)
        .map(|i| {
            let d = i.min(n - 1 - i);
            if d >= m {
                1.0
            } else {
                let u = (d as f64 + 0.5) / m as f64;
                (0.5 * (1.0 - (std::f64::consts::PI * u).cos())) as f32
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

/// Builds the smooth observed tilt-cone indicator `obs_mask` (`[n][n][n]`, unshifted FFT order)
/// for tilt axis `Y`, beam axis `Z`, detector axis `X`, and tilt range `[min_deg, max_deg]`.
pub fn build_tilt_cone_mask(n: usize, tilt_range: [f32; 2]) -> Vec<f32> {
    let lo = tilt_range[0].min(tilt_range[1]) as f64 - 2.0;
    let hi = tilt_range[0].max(tilt_range[1]) as f64 + 2.0;
    let mut out = vec![0.0f32; n * n * n];
    for kz in 0..n {
        let fz = fft_freq_cyc(kz, n);
        for ky in 0..n {
            for kx in 0..n {
                let fx = fft_freq_cyc(kx, n);
                let idx = (kz * n + ky) * n + kx;
                if fx.abs() < 1e-12 && fz.abs() < 1e-12 {
                    out[idx] = 1.0;
                    continue;
                }
                // Fourier slice at tilt angle θ has (kx, kz) ∝ (cos θ, sin θ), so θ = atan(kz / kx) in [-90°, 90°).
                let mut ang = fz.atan2(fx).to_degrees();
                if ang >= 90.0 {
                    ang -= 180.0;
                } else if ang < -90.0 {
                    ang += 180.0;
                }
                out[idx] = if ang >= lo && ang <= hi { 1.0 } else { 0.0 };
            }
        }
    }
    // Enforce exact discrete Hermitian symmetry on Nyquist boundary planes.
    for kz in 0..n {
        let nkz = (n - kz) % n;
        for ky in 0..n {
            let nky = (n - ky) % n;
            for kx in 0..n {
                let nkx = (n - kx) % n;
                let idx = (kz * n + ky) * n + kx;
                let nidx = (nkz * n + nky) * n + nkx;
                if idx < nidx {
                    let avg = 0.5 * (out[idx] + out[nidx]);
                    out[idx] = avg;
                    out[nidx] = avg;
                }
            }
        }
    }
    out
}

/// Exact closed-form Bayes-optimal full-dose Wiener gain rescaling for `K`-fold (`(K-1) -> 1`) training:
/// `g_full = K * g / ((K - 1) + g)`.
#[inline]
pub fn rescale_gain_scalar(g_train: f32, k_folds: usize) -> f32 {
    let k = k_folds.max(2) as f32;
    let g = g_train.clamp(0.0, 1.0);
    (k * g) / ((k - 1.0) + g).max(1e-12)
}

/// Tensor version of exact closed-form full-dose gain rescaling: `K * g / ((K - 1) + g)`.
pub fn rescale_gain_tensor(g_train: Tensor<5>, k_folds: usize) -> Tensor<5> {
    let k = k_folds.max(2) as f32;
    let denom = (g_train.clone() + (k - 1.0)).clamp_min(1e-6);
    (g_train * k) / denom
}

/// Decomposes a batch of non-autodiff 3D cubes `u` (`[B, n, n, n]` on `dev`) into
/// `NUM_BANDS` exact zero-phase directional sub-bands `[B, NUM_BANDS, n, n, n]`.
/// Uses native `cubek-fft` half-spectrum 3D GPU FFT (`rfft3_cut`) per sample on Cube/Metal/CUDA
/// for power-of-2 cubes (cutting peak FFT VRAM ~4× vs dense batched `idft3_real`), with exact
/// dense `dft3`/`idft3_real` fallback on CPU or non-power-of-2 cubes.
pub fn decompose_subbands(
    u: Tensor<4>,
    masks: &Tensor<5>,
    c: &Tensor<2>,
    s: &Tensor<2>,
    s_neg: &Tensor<2>,
) -> Tensor<5> {
    let [b, n, _, _] = u.dims();
    let use_rfft = std::env::var("TMV_NO_RFFT3_SUBBAND").map(|v| v != "1").unwrap_or(true);
    if use_rfft && crate::conv_grad::can_rfft3_4d(&u) {
        let masks4 = masks.clone().reshape([NUM_BANDS, n, n, n]);
        if b == 1 {
            let u_rep = u.repeat_dim(0, NUM_BANDS);
            return crate::conv_grad::rfft3_cut(u_rep, &masks4).reshape([1, NUM_BANDS, n, n, n]);
        }
        let mut parts = Vec::with_capacity(b);
        for bi in 0..b {
            let u_rep = u.clone().narrow(0, bi, 1).repeat_dim(0, NUM_BANDS);
            parts.push(crate::conv_grad::rfft3_cut(u_rep, &masks4).reshape([1, NUM_BANDS, n, n, n]));
        }
        return Tensor::cat(parts, 0);
    }
    let inv_n3 = 1.0 / (n * n * n) as f32;
    if b <= 2 {
        let (re, im) = dft3(u, None, c, s);
        let re5 = re.reshape([b, 1, n, n, n]) * masks.clone();
        let im5 = im.reshape([b, 1, n, n, n]) * masks.clone();
        let re_flat = re5.reshape([b * NUM_BANDS, n, n, n]);
        let im_flat = im5.reshape([b * NUM_BANDS, n, n, n]);
        let bands = idft3_real(re_flat, im_flat, c, s_neg) * inv_n3;
        return bands.reshape([b, NUM_BANDS, n, n, n]);
    }
    // Chunk larger batches (e.g. K=4 inference) to cap peak dense-DFT VRAM at b <= 2.
    let mut parts = Vec::with_capacity((b + 1) / 2);
    let mut i0 = 0;
    while i0 < b {
        let ck = (b - i0).min(2);
        let uc = u.clone().narrow(0, i0, ck);
        let (re, im) = dft3(uc, None, c, s);
        let re5 = re.reshape([ck, 1, n, n, n]) * masks.clone();
        let im5 = im.reshape([ck, 1, n, n, n]) * masks.clone();
        let bands = idft3_real(
            re5.reshape([ck * NUM_BANDS, n, n, n]),
            im5.reshape([ck * NUM_BANDS, n, n, n]),
            c,
            s_neg,
        ) * inv_n3;
        parts.push(bands.reshape([ck, NUM_BANDS, n, n, n]));
        i0 += ck;
    }
    Tensor::cat(parts, 0)
}

/// Compact multi-scale 3D directional shrinkage gate network `g_theta` (~71k params at `width=16`).
/// Uses 100% `conv_grad` fused Apple Metal / CUDA kernels and zero normalization layers
/// so tiled full-volume inference is strictly shift-invariant with zero cross-fold leakage.
#[derive(Module, Debug)]
pub struct M1Net {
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

impl M1Net {
    /// Constructs `M1Net` with exact nested `M_0` warm-start:
    /// `head.weight == 0` and `head.bias[b] == logit(g_m0[b])`.
    pub fn new(width: usize, init_g_m0: &[f32; NUM_BANDS], dev: &Device) -> Self {
        let w = width.max(8);
        let c3 = |ci, co| Conv3dConfig::new([ci, co], [3, 3, 3]).with_padding(PaddingConfig3d::Same).init(dev);
        let d2 = |ci, co| Conv3dConfig::new([ci, co], [2, 2, 2]).with_stride([2, 2, 2]).init(dev);
        let mut head = Conv3dConfig::new([w, NUM_BANDS], [1, 1, 1])
            .with_initializer(Initializer::Zeros)
            .init(dev);
        let init_logits: Vec<f32> = init_g_m0
            .iter()
            .map(|&g| {
                let p = g.clamp(0.005, 0.995);
                (p / (1.0 - p)).ln()
            })
            .collect();
        if let Some(b) = head.bias.as_mut() {
            let t = Tensor::<1>::from_data(TensorData::new(init_logits, [NUM_BANDS]), dev).require_grad();
            *b = Param::initialized(b.id, t);
        }
        Self {
            enc0_a: c3(NUM_BANDS * 2, w),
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

    /// Approximate trainable scalar parameter count (exact for standard `M1Net`).
    pub fn param_count(&self) -> usize {
        let w = self.head.weight.dims()[1];
        let mut total = 0usize;
        // enc0_a: (50 -> w, 3^3), enc0_b/enc1/bot/raise1/raise0: 5 * (w -> w, 3^3)
        // down1/down2: 2 * (w -> w, 2^3), dec1/dec0: 2 * (2w -> w, 3^3), head: (w -> 25, 1^3)
        total += NUM_BANDS * 2 * w * 27 + w;
        total += 5 * (w * w * 27 + w);
        total += 2 * (w * w * 8 + w);
        total += 2 * (2 * w * w * 27 + w);
        total += w * NUM_BANDS + NUM_BANDS;
        total
    }

    /// Computes non-negative directional shrinkage gates `g in (0, 1)` of shape `[B, 25, n, n, n]`
    /// from precomputed sub-bands `u_bands` (`[B, 25, n, n, n]`) and per-band inverse RMS
    /// `inv_band_rms` (`[1, 25, 1, 1, 1]`).
    pub fn forward_gates(&self, u_bands: &Tensor<5>, inv_band_rms: &Tensor<5>) -> Tensor<5> {
        const SLOPE: f32 = 0.1;
        // Scale-equalized signed + magnitude features, softly clamped at ±8σ so extreme
        // gold-bead spikes cannot saturate gate activations while keeping reconstructed
        // signal unclipped in `sum_b g_b * u_b`.
        let u_norm = (u_bands.clone() * inv_band_rms.clone()).clamp(-8.0, 8.0);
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

        let logits = conv3d(&self.head, h0);
        sigmoid(logits)
    }

    /// Applies `M_1(u) = sum_{b=0}^{24} g_{theta,b}(r) * u_b(r)` -> `[B, 1, n, n, n]`.
    pub fn forward_from_bands(&self, u_bands: Tensor<5>, inv_band_rms: &Tensor<5>) -> Tensor<5> {
        let g = self.forward_gates(&u_bands, inv_band_rms);
        (g * u_bands).sum_dim(1)
    }
}

/// Complete trained `M_1` model with its standardization parameters, band normalizers, and metadata.
#[derive(Clone, Debug)]
pub struct TrainedM1 {
    pub net: M1Net,
    pub cfg: M1Config,
    pub k_folds: usize,
    pub mean: f32,
    pub std: f32,
    pub band_rms: [f32; NUM_BANDS],
    pub band_g_m0: [f32; NUM_BANDS],
    pub report: M1FitReport,
}

/// Simple deterministic xorshift64* PRNG (self-contained, reproducible across platforms).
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

/// Computes shared global `(mean, std)` across `K` fold volumes and returns standardized `Vol`s.
pub fn standardize_folds(folds: &[&[f32]], dims: [usize; 3]) -> Result<(Vec<Vol>, f32, f32)> {
    let n_vox = dims[0] * dims[1] * dims[2];
    if folds.len() < 2 {
        bail!("M_1 requires K >= 2 independent folds");
    }
    for (i, f) in folds.iter().enumerate() {
        if f.len() != n_vox {
            bail!("fold {i} length {} != expected {n_vox}", f.len());
        }
    }
    let k = folds.len() as f64;
    let total = (n_vox as f64) * k;
    let sum: f64 = folds
        .par_iter()
        .map(|f| f.iter().map(|&v| v as f64).sum::<f64>())
        .sum();
    let mean = sum / total;
    let var: f64 = folds
        .par_iter()
        .map(|f| f.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>())
        .sum::<f64>()
        / total;
    let std = var.sqrt().max(1e-6);
    let inv = 1.0 / std;
    let vols: Vec<Vol> = folds
        .iter()
        .map(|f| {
            let v: Vec<f32> = f.par_iter().map(|&x| ((x as f64 - mean) * inv) as f32).collect();
            Vol { n: dims, v: v.into() }
        })
        .collect();
    Ok((vols, mean as f32, std as f32))
}

/// Stratified `K`-fold cube sampler: draws signal-rich cubes (highest unbiased pairwise
/// cross-fold covariance) plus `bg_frac` quiet/empty-ice cubes, holding out non-overlapping
/// spatial validation cubes (`~15%`) for unbiased early stopping and pure-noise safety.
fn sample_kfold_cubes(
    folds: &[Vol],
    side: usize,
    count: usize,
    bg_frac: f32,
    seed: u64,
) -> (Vec<[isize; 3]>, Vec<[isize; 3]>) {
    let dims = folds[0].n;
    let k = folds.len() as f64;
    let mut rng = Rng(seed | 1);
    let tries = (count * 8).max(256);
    let pick_axis = |rng: &mut Rng, n: usize, ax: usize| -> isize {
        if n <= side {
            return (n as isize - side as isize) / 2;
        }
        let m = if ax < 2 { (n / 16).min((n - side) / 2) } else { 0 };
        (m + rng.below(n - side - 2 * m + 1)) as isize
    };
    let origins: Vec<[isize; 3]> = (0..tries)
        .map(|_| [pick_axis(&mut rng, dims[0], 0), pick_axis(&mut rng, dims[1], 1), pick_axis(&mut rng, dims[2], 2)])
        .collect();

    let reflect = |i: isize, n: usize| -> usize {
        if n <= 1 {
            return 0;
        }
        let p = 2 * n as isize - 2;
        let r = i.rem_euclid(p);
        (if r < n as isize { r } else { p - r }) as usize
    };

    // Score each candidate cube by exact O(K) unbiased average pairwise cross-fold covariance:
    //   cov_pair = (K * Var(mean_k V_k) - (1/K) * sum_k Var(V_k)) / (K - 1).
    let mut cands: Vec<([isize; 3], f32, f32)> = origins
        .par_iter()
        .map(|&o| {
            let mut n_pts = 0.0f64;
            let mut sum_m = 0.0f64;
            let mut sum_m2 = 0.0f64;
            let mut sum_k = vec![0.0f64; folds.len()];
            let mut sum_k2 = vec![0.0f64; folds.len()];
            let mut peak = 0.0f32;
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
            let mean_var_k: f64 = (0..folds.len())
                .map(|fi| sum_k2[fi] / n_pts - (sum_k[fi] / n_pts).powi(2))
                .sum::<f64>()
                / k;
            let cross_cov = ((k * var_m - mean_var_k) / (k - 1.0)) as f32;
            (o, cross_cov, peak)
        })
        .collect();

    // Filter extreme gold-fiducial outlier peaks (> 4× median peak) without dropping normal structures.
    let mut peaks: Vec<f32> = cands.iter().map(|c| c.2).collect();
    peaks.sort_by(f32::total_cmp);
    let med_peak = peaks.get(peaks.len() / 2).copied().unwrap_or(1.0).max(1e-6);
    cands.retain(|c| c.2 <= 4.0 * med_peak);
    if cands.is_empty() {
        return (origins.into_iter().take(count).collect(), vec![]);
    }
    // Sort descending by cross-fold signal covariance.
    cands.sort_by(|a, b| b.1.total_cmp(&a.1));

    let want_bg = ((count as f32) * bg_frac.clamp(0.0, 0.5)).round() as usize;
    let want_sig = count.saturating_sub(want_bg).max(1);
    let want_val = (count / 6).max(4);
    let overlap = |p: &[isize; 3], q: &[isize; 3]| (0..3).all(|ax| (p[ax] - q[ax]).unsigned_abs() < side);

    let mut ordered: Vec<[isize; 3]> = Vec::with_capacity(cands.len());
    // Interleave top signal-rich cubes and bottom quiet-ice cubes so both train and val are stratified.
    let sig_pool: Vec<[isize; 3]> = cands.iter().map(|c| c.0).collect();
    let bg_pool: Vec<[isize; 3]> = cands.iter().rev().map(|c| c.0).collect();
    let mut si = 0usize;
    let mut bi = 0usize;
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
    // If volume is very small so strict non-overlap couldn't fill val, allow non-identical origins.
    if val.is_empty() && cands.len() >= 2 {
        val.push(cands[cands.len() / 2].0);
    }
    if train.is_empty() {
        train.push(cands[0].0);
    }
    (train, val)
}

/// Extracts leave-one-out input `u_{-k}` and target `u_k` cubes at origin `o` with optional
/// 3D octant sign-flip `[fx, fy, fz]` (which is an exact symmetry of the icosahedral filterbank
/// and symmetric tilt-cone geometry!).
fn extract_fold_pair(folds: &[Vol], o: [isize; 3], n: usize, k_tgt: usize, flip: [bool; 3]) -> (Vec<f32>, Vec<f32>) {
    let k = folds.len();
    let inv_km1 = 1.0 / (k - 1) as f32;
    let n3 = n * n * n;
    let mut inp = vec![0.0f32; n3];
    let mut tgt = vec![0.0f32; n3];
    for (fi, fv) in folds.iter().enumerate() {
        let mut cube = fv.cube(o, [n; 3]);
        if flip[0] || flip[1] || flip[2] {
            cube = flip_cube(&cube, n, flip);
        }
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

fn flip_cube(v: &[f32], n: usize, flip: [bool; 3]) -> Vec<f32> {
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

/// Measured per-band statistics, nested `M_0` warm-start gains, and 3D `J^{-1}` Fisher weights.
struct FoldStats {
    band_rms: [f32; NUM_BANDS],
    band_g_m0: [f32; NUM_BANDS],
    band_fsc: [f32; NUM_BANDS],
    w_loss: Vec<f32>,
    zero_signal_detected: bool,
}

/// Measures empirical sub-band RMS, 3σ-gated optimal scalar `(K-1) -> 1` Wiener gains `g_m0`,
/// and exact multi-fold 3D empirical noise PSD `N_fold(k)` -> Fisher loss weights `w_loss(k)`.
fn measure_fold_stats(
    dev: &Device,
    folds: &[Vol],
    origins: &[[isize; 3]],
    cfg: &M1Config,
    masks_host: &[f32],
    masks_dev: &Tensor<5>,
    taper_host: &[f32],
    c0: &Tensor<2>,
    s0: &Tensor<2>,
    s0_neg: &Tensor<2>,
) -> FoldStats {
    let n = cfg.cube;
    let n3 = n * n * n;
    let k = folds.len();
    let sample_n = origins.len().min(24).max(1);
    let step = (origins.len() / sample_n).max(1);
    let picks: Vec<[isize; 3]> = origins.iter().step_by(step).take(sample_n).copied().collect();

    let tap4 = Tensor::<4>::from_data(TensorData::new(taper_host.to_vec(), [1, n, n, n]), dev);
    let tap5 = tap4.clone().reshape([1, 1, n, n, n]);

    // 1. Sub-band RMS & exact 3σ-gated `(K-1)->1` Wiener gains across folds.
    let mut sum_cross = [0.0f64; NUM_BANDS];
    let mut sum_pin = [0.0f64; NUM_BANDS];
    let mut sum_ptgt = [0.0f64; NUM_BANDS];
    let mut n_band_vox = 0.0f64;

    // 2. Exact unbiased multi-fold 3D noise PSD:
    //    N_fold(k) = (1 / (K - 1)) * sum_{j=0}^{K-1} |F(taper * (V_j - V_bar))|^2.
    let mut acc_npsd = Tensor::<3>::zeros([n, n, n], dev);
    let mut npsd_cubes = 0usize;

    let inv_k = 1.0 / k as f32;
    let inv_km1 = 1.0 / (k - 1) as f32;

    for &o in &picks {
        // Load all K fold cubes at origin `o` onto device `[K, n, n, n]`.
        let mut flat = Vec::with_capacity(k * n3);
        for fv in folds {
            flat.extend_from_slice(&fv.cube(o, [n; 3]));
        }
        let vf = Tensor::<4>::from_data(TensorData::new(flat, [k, n, n, n]), dev);
        // Mean cube `[1, n, n, n]`
        let v_bar = vf.clone().sum_dim(0) * inv_k;
        // Multi-fold residuals `V_j - V_bar` -> 3D noise PSD
        let diff = (vf.clone() - v_bar.clone()) * tap4.clone();
        let (dr, di) = dft3(diff, None, c0, s0);
        let p2 = (dr.clone() * dr + di.clone() * di).sum_dim(0).reshape([n, n, n]) * inv_km1;
        acc_npsd = acc_npsd + p2;
        npsd_cubes += 1;

        // Leave-one-out inputs `V_{-j} = (K * V_bar - V_j) / (K - 1)` for all j=0..K in one batch!
        let v_in = (v_bar * (k as f32) - vf.clone()) * inv_km1;
        let b_in = decompose_subbands(v_in, masks_dev, c0, s0, s0_neg) * tap5.clone();
        let b_tgt = decompose_subbands(vf, masks_dev, c0, s0, s0_neg) * tap5.clone();

        // Reduce over batch `k` and spatial dims `[n, n, n]` -> `[NUM_BANDS]`.
        let pin = (b_in.clone() * b_in.clone()).reshape([k, NUM_BANDS, n3]).sum_dim(2).sum_dim(0).reshape([NUM_BANDS]);
        let ptgt = (b_tgt.clone() * b_tgt.clone()).reshape([k, NUM_BANDS, n3]).sum_dim(2).sum_dim(0).reshape([NUM_BANDS]);
        let cross = (b_in * b_tgt).reshape([k, NUM_BANDS, n3]).sum_dim(2).sum_dim(0).reshape([NUM_BANDS]);

        let v_pin: Vec<f32> = pin.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let v_ptgt: Vec<f32> = ptgt.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let v_cross: Vec<f32> = cross.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        for b in 0..NUM_BANDS {
            sum_pin[b] += v_pin[b] as f64;
            sum_ptgt[b] += v_ptgt[b] as f64;
            sum_cross[b] += v_cross[b] as f64;
        }
        n_band_vox += (k * n3) as f64;
    }

    // Taper power factor so `band_rms` reflects true untapered sub-band voxel RMS.
    let tap2_mean: f64 = taper_host.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / n3 as f64;
    let eff_vox = (n_band_vox * tap2_mean).max(1.0);

    // Effective independent Fourier degrees of freedom per band for 3σ significance gate.
    let mut band_dof = [0.0f64; NUM_BANDS];
    for b in 0..NUM_BANDS {
        let s2: f64 = masks_host[b * n3..(b + 1) * n3].iter().map(|&w| (w as f64).powi(2)).sum();
        // Divide by 2 for conjugate symmetry, multiply by number of sampled cubes * (K-1) independent pairs.
        band_dof[b] = (0.5 * s2 * (picks.len() as f64) * ((k - 1) as f64)).max(4.0);
    }

    let mut band_rms = [1.0f32; NUM_BANDS];
    let mut band_g_m0 = [0.01f32; NUM_BANDS];
    let mut band_fsc = [0.0f32; NUM_BANDS];
    let mut any_sig = false;

    for b in 0..NUM_BANDS {
        band_rms[b] = (sum_pin[b] / eff_vox).sqrt().max(1e-4) as f32;
        let denom = (sum_pin[b] * sum_ptgt[b]).sqrt();
        let fsc = if denom > 1e-20 { sum_cross[b] / denom } else { 0.0 };
        band_fsc[b] = fsc as f32;
        // 3.5σ significance threshold (accounting for Hann/taper correlation factor ~1.5x).
        let thresh = 3.5 * (2.0 / band_dof[b]).sqrt();
        if fsc > thresh && sum_pin[b] > 1e-20 {
            any_sig = true;
            let g_opt = (sum_cross[b] / sum_pin[b]).clamp(0.01, 0.99);
            band_g_m0[b] = g_opt as f32;
        } else {
            band_g_m0[b] = 0.006; // logit ≈ -5.1 -> near-zero pure-noise safe init!
        }
    }

    // 3. Build 3D spectral loss weight `w_loss(k)` matching `cfg.loss_mode`.
    let npsd_vec: Vec<f32> = (acc_npsd / (npsd_cubes.max(1) as f32))
        .into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .unwrap();
    let obs_mask = build_tilt_cone_mask(n, cfg.tilt_range);

    let w_loss = match cfg.loss_mode {
        LossMode::SpatialL2 => vec![1.0f32; n3],
        LossMode::ConeL2 => {
            let mut w: Vec<f32> = obs_mask
                .iter()
                .map(|&m| if m > 0.5 { 1.0 } else { cfg.wedge_weight.max(0.0) })
                .collect();
            let mean: f64 = w.iter().map(|&v| v as f64).sum::<f64>() / n3 as f64;
            let inv = (1.0 / mean.max(1e-12)) as f32;
            for x in &mut w {
                *x *= inv;
            }
            w
        }
        LossMode::FisherWhitened | LossMode::TemperedFisher => {
            // Smooth empirical 3D noise PSD with a 3x3x3 periodic box kernel (preserves conjugate symmetry).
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
                if obs_mask[i] > 0.5 {
                    let ratio = med_n / (smooth_n[i] + floor);
                    w[i] = if tempered {
                        ratio.sqrt().clamp(0.25, 4.0)
                    } else {
                        ratio.clamp(0.1, 10.0)
                    };
                } else {
                    w[i] = cfg.wedge_weight.max(0.0);
                }
            }
            // Normalize mean weight across all n^3 frequencies to 1.0 (matches SpatialL2 loss scale).
            let mean: f64 = w.iter().map(|&v| v as f64).sum::<f64>() / n3 as f64;
            let inv = (1.0 / mean.max(1e-12)) as f32;
            for x in &mut w {
                *x *= inv;
            }
            w
        }
    };

    FoldStats {
        band_rms,
        band_g_m0,
        band_fsc,
        w_loss,
        zero_signal_detected: !any_sig,
    }
}

/// Evaluates validation loss on non-overlapping held-out spatial cubes across all `K` folds.
fn eval_validation_loss(
    dev: &Device,
    net: &M1Net,
    folds: &[Vol],
    val_origins: &[[isize; 3]],
    n: usize,
    masks_dev: &Tensor<5>,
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
    let mut sum_loss = 0.0f64;
    let mut count = 0usize;
    let no_flip = [false, false, false];
    for &o in val_origins {
        // Rotate over all K folds (or up to 2 folds per cube for speed when K >= 4).
        let stride_k = if k > 2 && val_origins.len() >= 8 { 2 } else { 1 };
        for k_tgt in (0..k).step_by(stride_k) {
            let (inp, tgt) = extract_fold_pair(folds, o, n, k_tgt, no_flip);
            let t_in = Tensor::<4>::from_data(TensorData::new(inp, [1, n, n, n]), dev);
            let t_tgt = Tensor::<5>::from_data(TensorData::new(tgt, [1, 1, n, n, n]), dev);
            let bands = decompose_subbands(t_in, masks_dev, c0, s0, s0_neg);
            let pred = net.forward_from_bands(bands, inv_rms_dev);
            let err = (pred - t_tgt) * taper_dev.clone();
            let loss_t = match loss_mode {
                LossMode::SpatialL2 => err.powf_scalar(2.0).mean(),
                LossMode::ConeL2 | LossMode::FisherWhitened | LossMode::TemperedFisher => {
                    spectral_error(err, c0, s0, w_loss_dev.clone()) / n6
                }
            };
            let lv = loss_t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap()[0];
            sum_loss += lv as f64;
            count += 1;
        }
    }
    (sum_loss / count.max(1) as f64) as f32
}

/// Trains `M_1` on `K >= 2` independent fold volumes `[nz][h][w]` using rotating `(K-1) -> 1`
/// cross-fold Fisher-whitened risk, exact nested `M_0` warm-start, and non-overlapping spatial
/// validation early stopping.
pub fn train_m1(
    dev: &Device,
    folds_raw: &[&[f32]],
    dims: [usize; 3],
    cfg: &M1Config,
) -> Result<TrainedM1> {
    let t0 = std::time::Instant::now();
    let n = cfg.cube;
    if n < 16 || n % 4 != 0 {
        bail!("M_1 cube size must be >= 16 and divisible by 4 (got {n})");
    }
    let (folds, mean, std) = standardize_folds(folds_raw, dims)?;
    let k_folds = folds.len();
    let (train_origins, val_origins) = sample_kfold_cubes(&folds, n, cfg.count, cfg.bg_frac, cfg.seed);

    let ad = dev.clone().autodiff();
    let (c0, s0) = dft(n, dev);
    let s0_neg = s0.clone().neg();
    let (c_ad, s_ad) = dft(n, &ad);

    let masks_host = build_subband_masks(n);
    let masks_dev = Tensor::<5>::from_data(TensorData::new(masks_host.clone(), [1, NUM_BANDS, n, n, n]), dev);
    let taper_margin = (n / 10).clamp(4, 8);
    let taper_host = build_taper_3d(n, taper_margin);
    let taper_dev = Tensor::<5>::from_data(TensorData::new(taper_host.clone(), [1, 1, n, n, n]), dev);
    let taper_ad = Tensor::<5>::from_data(TensorData::new(taper_host.clone(), [1, 1, n, n, n]), &ad);

    let stats = measure_fold_stats(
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

    let inv_rms_vec: Vec<f32> = stats.band_rms.iter().map(|&r| 1.0 / r.max(1e-4)).collect();
    let inv_rms_dev = Tensor::<5>::from_data(TensorData::new(inv_rms_vec.clone(), [1, NUM_BANDS, 1, 1, 1]), dev);
    let inv_rms_ad = Tensor::<5>::from_data(TensorData::new(inv_rms_vec, [1, NUM_BANDS, 1, 1, 1]), &ad);
    let w_loss_dev = Tensor::<4>::from_data(TensorData::new(stats.w_loss.clone(), [1, n, n, n]), dev);
    let w_loss_ad = Tensor::<4>::from_data(TensorData::new(stats.w_loss.clone(), [1, n, n, n]), &ad);

    ad.seed(cfg.seed);
    let mut net = M1Net::new(cfg.width, &stats.band_g_m0, &ad);
    let param_count = net.param_count();
    let mut opt = adamw(cfg.weight_decay);

    // Step 0 validation (exact nested `M_0_dir` warm start!).
    let init_val = eval_validation_loss(
        dev,
        &net.valid(),
        &folds,
        &val_origins,
        n,
        &masks_dev,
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
    let mut rng = Rng((cfg.seed ^ 0xA5A5_5A5A_1234_5678) | 1);
    let val_every = cfg.val_every.max(1);

    for step in 1..=cfg.steps {
        // Cosine LR schedule: lr -> 0.1 * lr.
        let prog = (step - 1) as f64 / cfg.steps.max(1) as f64;
        let lr = cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos()));

        // Sample a mini-batch of `(u_{-k}, u_k)` cubes with random octant sign-flips.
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

        // Compute fixed 25-band zero-phase decomposition on `dev` (ZERO autodiff overhead!),
        // then lift onto `ad` without copying.
        let bands = decompose_subbands(t_in, &masks_dev, &c0, &s0, &s0_neg);
        let pred = net.forward_from_bands(bands.autodiff(), &inv_rms_ad);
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
            let vl = eval_validation_loss(
                dev,
                &cur_valid,
                &folds,
                &val_origins,
                n,
                &masks_dev,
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

    let elapsed_sec = t0.elapsed().as_secs_f64();
    let report = M1FitReport {
        k_folds,
        param_count,
        train_cubes: train_origins.len(),
        val_cubes: val_origins.len(),
        zero_signal_detected: stats.zero_signal_detected,
        init_val_loss: init_val,
        best_val_loss: best_val,
        best_step,
        final_train_loss: last_train_loss,
        band_g_m0: stats.band_g_m0.to_vec(),
        band_fsc: stats.band_fsc.to_vec(),
        band_rms: stats.band_rms.to_vec(),
        elapsed_sec,
    };

    Ok(TrainedM1 {
        net: best_net,
        cfg: cfg.clone(),
        k_folds,
        mean,
        std,
        band_rms: stats.band_rms,
        band_g_m0: stats.band_g_m0,
        report,
    })
}

/// Computes tiling start positions along one axis of length `len` for cube side `n` and stride `stride`.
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

/// Smooth 3D Hann overlap-add tile blending weight `[n][n][n]` (zero on the outer border rim
/// so circular FFT wrap-around is strictly suppressed and interior overlaps sum smoothly).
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

/// Applies trained `M_1` to a single raw volume `[nz][h][w]` (e.g. one half for `crefDenoiser`,
/// or a pure-noise probe volume). If `rescale_k` is `Some(k)`, applies exact full-dose rescaling
/// `g_full = k*g / ((k-1) + g)`; if `None`, applies raw `(K-1)/K`-dose gate `g` directly.
pub fn apply_m1_single(
    dev: &Device,
    model: &TrainedM1,
    vol_raw: &[f32],
    dims: [usize; 3],
    rescale_k: Option<usize>,
) -> Result<Vec<f32>> {
    let [w, h, nz] = dims;
    let n_vox = w * h * nz;
    if vol_raw.len() != n_vox {
        bail!("volume length {} != expected {n_vox}", vol_raw.len());
    }
    let inv_std = 1.0 / model.std.max(1e-6);
    let norm_v: Vec<f32> = vol_raw.par_iter().map(|&x| (x - model.mean) * inv_std).collect();
    let vol = Vol { n: dims, v: norm_v.into() };

    let n = model.cfg.cube;
    let overlap = (n / 4).clamp(8, 16);
    let stride = n - overlap;
    let xs = tile_starts(w, n, stride);
    let ys = tile_starts(h, n, stride);
    let zs = tile_starts(nz, n, stride);

    let (c0, s0) = dft(n, dev);
    let s0_neg = s0.clone().neg();
    let masks_dev = Tensor::<5>::from_data(TensorData::new(build_subband_masks(n), [1, NUM_BANDS, n, n, n]), dev);
    let inv_rms_vec: Vec<f32> = model.band_rms.iter().map(|&r| 1.0 / r.max(1e-4)).collect();
    let inv_rms_dev = Tensor::<5>::from_data(TensorData::new(inv_rms_vec, [1, NUM_BANDS, 1, 1, 1]), dev);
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

    let tile_batch = 2usize;
    let n3 = n * n * n;
    for chunk in origins.chunks(tile_batch) {
        let bs = chunk.len();
        let mut flat = Vec::with_capacity(bs * n3);
        for &o in chunk {
            flat.extend_from_slice(&vol.cube(o, [n; 3]));
        }
        let t_in = Tensor::<4>::from_data(TensorData::new(flat, [bs, n, n, n]), dev);
        let bands = decompose_subbands(t_in, &masks_dev, &c0, &s0, &s0_neg);
        let mut g = model.net.forward_gates(&bands, &inv_rms_dev);
        if let Some(k) = rescale_k {
            g = rescale_gain_tensor(g, k);
        }
        let pred = (g * bands).sum_dim(1).reshape([bs, n, n, n]);
        let pred_vec: Vec<f32> = pred.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        for (bi, &o) in chunk.iter().enumerate() {
            let tile = &pred_vec[bi * n3..(bi + 1) * n3];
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
    }

    let out: Vec<f32> = (0..n_vox)
        .into_par_iter()
        .map(|i| {
            let v = if wsum[i] > 1e-12 { acc[i] / wsum[i] } else { 0.0 };
            (v as f32) * model.std + model.mean
        })
        .collect();
    Ok(out)
}

/// Applies trained `M_1` to the `K` fold volumes `[nz][h][w]` to produce the full-dose denoised
/// tomogram under the selected `DoseRescaleMode`.
pub fn apply_m1_full_dose(
    dev: &Device,
    model: &TrainedM1,
    folds_raw: &[&[f32]],
    dims: [usize; 3],
    mode: DoseRescaleMode,
) -> Result<Vec<f32>> {
    let k = folds_raw.len();
    if k < 2 {
        bail!("apply_m1_full_dose requires K >= 2 folds");
    }
    let [w, h, nz] = dims;
    let n_vox = w * h * nz;
    let inv_k = 1.0 / k as f32;
    let full_raw: Vec<f32> = (0..n_vox)
        .into_par_iter()
        .map(|i| folds_raw.iter().map(|f| f[i]).sum::<f32>() * inv_k)
        .collect();

    match mode {
        DoseRescaleMode::SinglePassRescaled => {
            apply_m1_single(dev, model, &full_raw, dims, Some(k))
        }
        DoseRescaleMode::RawFoldAvg => {
            // Standard N2N inference: average M_1(V_{-j}) across all j=0..K with NO dose rescaling.
            let inv_km1 = 1.0 / (k - 1) as f32;
            let mut acc = vec![0.0f64; n_vox];
            for j in 0..k {
                let loo: Vec<f32> = (0..n_vox)
                    .into_par_iter()
                    .map(|i| (full_raw[i] * k as f32 - folds_raw[j][i]) * inv_km1)
                    .collect();
                let den = apply_m1_single(dev, model, &loo, dims, None)?;
                acc.par_iter_mut().zip(den.par_iter()).for_each(|(a, &d)| *a += d as f64 * inv_k as f64);
            }
            Ok(acc.into_iter().map(|v| v as f32).collect())
        }
        DoseRescaleMode::FoldGateRescaled => {
            // Distribution-matched fold-averaged gate:
            //   g_bar = (1/K) * sum_{j=0}^{K-1} g_theta(V_{-j}),
            //   g_full = K * g_bar / ((K - 1) + g_bar),
            //   x_out = sum_b g_full_b * u_{full, b}.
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
            let masks_dev = Tensor::<5>::from_data(TensorData::new(build_subband_masks(n), [1, NUM_BANDS, n, n, n]), dev);
            let inv_rms_vec: Vec<f32> = model.band_rms.iter().map(|&r| 1.0 / r.max(1e-4)).collect();
            let inv_rms_dev = Tensor::<5>::from_data(TensorData::new(inv_rms_vec, [1, NUM_BANDS, 1, 1, 1]), dev);
            let w_tile = overlap_weight_3d(n, overlap / 2 + 2);

            let mut acc = vec![0.0f64; n_vox];
            let mut wsum = vec![0.0f64; n_vox];
            let inv_km1 = 1.0 / (k - 1) as f32;

            for &oz in &zs {
                for &oy in &ys {
                    for &ox in &xs {
                        let o = [ox, oy, oz];
                        // Load K fold tiles + 1 full tile -> compute K LOO gates in one batched pass.
                        let mut loo_flat = Vec::with_capacity(k * n3);
                        let fcubes: Vec<Vec<f32>> = folds_norm.iter().map(|f| f.cube(o, [n; 3])).collect();
                        let full_cube = full_norm.cube(o, [n; 3]);
                        for j in 0..k {
                            for i in 0..n3 {
                                loo_flat.push((full_cube[i] * k as f32 - fcubes[j][i]) * inv_km1);
                            }
                        }
                        let t_loo = Tensor::<4>::from_data(TensorData::new(loo_flat, [k, n, n, n]), dev);
                        let b_loo = decompose_subbands(t_loo, &masks_dev, &c0, &s0, &s0_neg);
                        let g_loo = model.net.forward_gates(&b_loo, &inv_rms_dev);
                        let g_bar = g_loo.sum_dim(0) * inv_k; // [1, 25, n, n, n]
                        let g_full = rescale_gain_tensor(g_bar, k);

                        let t_full = Tensor::<4>::from_data(TensorData::new(full_cube, [1, n, n, n]), dev);
                        let b_full = decompose_subbands(t_full, &masks_dev, &c0, &s0, &s0_neg);
                        let pred = (g_full * b_full).sum_dim(1).reshape([n3]);
                        let tile: Vec<f32> = pred.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();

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
                }
            }

            let out: Vec<f32> = (0..n_vox)
                .into_par_iter()
                .map(|i| {
                    let v = if wsum[i] > 1e-12 { acc[i] / wsum[i] } else { 0.0 };
                    (v as f32) * model.std + model.mean
                })
                .collect();
            Ok(out)
        }
    }
}

/// Risk-gated nested handoff `x(lambda) = (1 - lambda) * x_m1 + lambda * x_wedge`
/// (`M_1 + lambda * R_phi`). Selects exact closed-form `lambda* in [0, 1]` minimizing
/// unbiased cross-half squared error against an independent target half `y_indep`
/// (guarantees `lambda* == 0` under pure noise or whenever `x_wedge` degrades risk!).
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NestedHandoffReport {
    pub lambda_opt: f64,
    pub risk_m1: f64,
    pub risk_wedge: f64,
    pub risk_nested: f64,
    pub risk_gain_db: f64,
}

pub fn select_nested_lambda(
    x_m1: &[f32],
    x_wedge: &[f32],
    y_indep: &[f32],
) -> Result<(Vec<f32>, NestedHandoffReport)> {
    let n = x_m1.len();
    if x_wedge.len() != n || y_indep.len() != n {
        bail!("nested handoff volume lengths do not match");
    }
    let (mut num, mut den, mut r_m1, mut r_w) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let m = x_m1[i] as f64;
        let w = x_wedge[i] as f64;
        let y = y_indep[i] as f64;
        let d = w - m;
        let e_m = y - m;
        let e_w = y - w;
        num += e_m * d;
        den += d * d;
        r_m1 += e_m * e_m;
        r_w += e_w * e_w;
    }
    let lambda = if den > 1e-20 { (num / den).clamp(0.0, 1.0) } else { 0.0 };
    let mut r_nest = 0.0f64;
    let out: Vec<f32> = (0..n)
        .map(|i| {
            let v = (1.0 - lambda) * x_m1[i] as f64 + lambda * x_wedge[i] as f64;
            let e = y_indep[i] as f64 - v;
            r_nest += e * e;
            v as f32
        })
        .collect();
    let nf = n.max(1) as f64;
    let risk_m1 = r_m1 / nf;
    let risk_wedge = r_w / nf;
    let risk_nested = r_nest / nf;
    let risk_gain_db = 10.0 * (risk_m1 / risk_nested.max(1e-20)).log10();
    Ok((
        out,
        NestedHandoffReport {
            lambda_opt: lambda,
            risk_m1,
            risk_wedge,
            risk_nested,
            risk_gain_db,
        },
    ))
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
    fn icosahedral_filterbank_is_exact_zero_phase_partition_of_unity() {
        let n = 16;
        let n3 = n * n * n;
        let masks = build_subband_masks(n);
        let mut max_sum_err = 0.0f32;
        let mut max_sym_err = 0.0f32;
        for kz in 0..n {
            let nkz = (n - kz) % n;
            for ky in 0..n {
                let nky = (n - ky) % n;
                for kx in 0..n {
                    let nkx = (n - kx) % n;
                    let idx = (kz * n + ky) * n + kx;
                    let nidx = (nkz * n + nky) * n + nkx;
                    let mut sum = 0.0f32;
                    for b in 0..NUM_BANDS {
                        let w = masks[b * n3 + idx];
                        assert!(w >= -1e-7, "negative mask weight {w}");
                        sum += w;
                        let wn = masks[b * n3 + nidx];
                        max_sym_err = max_sym_err.max((w - wn).abs());
                    }
                    max_sum_err = max_sum_err.max((sum - 1.0).abs());
                }
            }
        }
        assert!(max_sum_err < 1e-5, "partition of unity error {max_sum_err}");
        assert!(max_sym_err < 1e-6, "conjugate symmetry error {max_sym_err}");

        // Verify exact spatial reconstruction sum_b u_b == u on CPU Flex backend.
        let dev = Device::flex();
        let (c, s) = dft(n, &dev);
        let s_neg = s.clone().neg();
        let masks_t = Tensor::<5>::from_data(TensorData::new(masks, [1, NUM_BANDS, n, n, n]), &dev);
        let mut rng = Rng(12345);
        let u_vec: Vec<f32> = (0..n3).map(|_| gauss(&mut rng)).collect();
        let u = Tensor::<4>::from_data(TensorData::new(u_vec.clone(), [1, n, n, n]), &dev);
        let bands = decompose_subbands(u, &masks_t, &c, &s, &s_neg);
        let recon: Vec<f32> = bands.sum_dim(1).reshape([n3]).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let max_err = u_vec.iter().zip(&recon).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "zero-phase reconstruction error {max_err}");
    }

    #[test]
    fn closed_form_dose_rescaling_matches_exact_wiener_snr() {
        for &k in &[2usize, 4, 8] {
            assert_eq!(rescale_gain_scalar(0.0, k), 0.0);
            assert!((rescale_gain_scalar(1.0, k) - 1.0).abs() < 1e-6);
            for &snr_full in &[0.05f32, 0.25, 1.0, 4.0, 20.0] {
                let snr_tr = ((k - 1) as f32 / k as f32) * snr_full;
                let g_tr = snr_tr / (1.0 + snr_tr);
                let g_full_exact = snr_full / (1.0 + snr_full);
                let g_full_pred = rescale_gain_scalar(g_tr, k);
                assert!(
                    (g_full_pred - g_full_exact).abs() < 1e-5,
                    "K={k}, snr={snr_full}: pred={g_full_pred} vs exact={g_full_exact}"
                );
            }
        }
    }

    #[test]
    fn m1_nested_warm_start_and_pure_noise_null_on_cpu() {
        let dev = Device::flex();
        let dims = [24, 24, 24];
        let n_vox = 24 * 24 * 24;
        let mut rng = Rng(777);
        // 4 independent pure-noise folds (zero signal).
        let folds: Vec<Vec<f32>> = (0..4)
            .map(|_| (0..n_vox).map(|_| gauss(&mut rng)).collect())
            .collect();
        let refs: Vec<&[f32]> = folds.iter().map(|v| v.as_slice()).collect();
        let cfg = M1Config {
            cube: 16,
            width: 8,
            count: 8,
            steps: 15,
            batch: 2,
            lr: 2e-3,
            val_every: 5,
            loss_mode: LossMode::FisherWhitened,
            ..Default::default()
        };
        let model = train_m1(&dev, &refs, dims, &cfg).unwrap();
        assert!(model.report.zero_signal_detected, "pure noise should trigger zero_signal_detected");
        let out = apply_m1_full_dose(&dev, &model, &refs, dims, DoseRescaleMode::SinglePassRescaled).unwrap();
        let rms = |v: &[f32]| (v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
        let full_avg: Vec<f32> = (0..n_vox).map(|i| 0.25 * (folds[0][i] + folds[1][i] + folds[2][i] + folds[3][i])).collect();
        let ratio = rms(&out) / rms(&full_avg).max(1e-12);
        assert!(ratio < 0.05, "pure-noise null ratio {ratio:.4} exceeded 5%");

        // Nested risk-gated handoff must pick lambda == 0 when wedge hallucinates noise!
        let fake_wedge: Vec<f32> = (0..n_vox).map(|_| gauss(&mut rng)).collect();
        let (_, rep) = select_nested_lambda(&out, &fake_wedge, &folds[0]).unwrap();
        assert!(rep.lambda_opt < 0.05, "expected lambda* ~ 0 on hallucinated wedge, got {:.4}", rep.lambda_opt);
    }
}
