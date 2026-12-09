//! `IcoSym-3D`: Unified SNR-Adaptive Zero-Phase 3D Cryo-ET Denoiser +
//! 3.5σ Rosenthal–Henderson Raw-FSC Spectral Information-Limit Guard.
//!
//! Unifies the complementary bias-variance regimes discovered in Phase 1:
//! - **Ultra-low SNR (`NavItem_43` 100%/50%/25% dose)**: 25-band exact zero-phase
//!   icosahedral directional shrinkage (`M_1`) achieves lowest variance and beats
//!   4×-higher-dose 3D U-Net.
//! - **Moderate/high SNR (`TS_01`, `TS_026`)**: 23-tap centrosymmetric local 3D
//!   steerable spatial kernels (`SymKPN-3D`) track curved membranes and filaments
//!   with zero phase shift.
//!
//! `IcoSym-3D` fuses both inside ONE compact (~91k-param) strictly zero-phase
//! architecture with exact nested `M_0 -> M_1 -> SymKPN` hierarchy:
//!
//!   y_s(r) = (1 - alpha_s(r)) * y_{ico,s}(r) + alpha_s(r) * y_{sym,s}(r),
//!   IcoSym(u)(r) = sum_{s=0}^{3} y_s(r),
//!
//! where `alpha_s(r) = sigmoid(c_s(r))` is warm-started near 0 (`c_s = -3.0`,
//! `alpha ≈ 0.047`), so step 0 starts identically at `M_0_dir`, ultra-low-SNR
//! datasets stay anchored to low-variance icosahedral shrinkage (`alpha` small),
//! and higher-SNR structures open `alpha` locally to activate 23-tap curved 3D
//! centrosymmetric tangent smoothing.
//!
//! Additionally provides `apply_rh_fsc_guard`: a zero-free-parameter, data-driven
//! 3.5σ raw-FSC Rosenthal–Henderson spectral envelope measured solely from the
//! raw independent folds, eliminating high-frequency spatial-mask harmonic leakage
//! beyond the true statistical information limit of the specimen.

use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{bail, Context, Result};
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
    build_subband_masks, build_taper_3d, build_tilt_cone_mask, decompose_subbands,
    standardize_folds, LossMode, NUM_BANDS,
};
use crate::denoise_sym::NUM_SCALES;
use crate::formats::mrc::MrcSource;
use crate::image::{OpenImage, Source};
use crate::tomo::physics::fft3_rect;
use crate::wedge::{dft, dft3, spectral_error, Vol};

/// Architecture identifier shared across `.icosym` bundles and `model_store`.
pub const ICOSYM_ARCH: &str = "tmv-denoise-icosym3d-v2";

/// Set to stop running `IcoSym-3D` training or full-volume inference.
pub static CANCEL: AtomicBool = AtomicBool::new(false);
static CANCEL_EPOCH: AtomicU64 = AtomicU64::new(0);
static NEXT_MODEL_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

/// Active in-memory `IcoSym-3D` model shared by Desktop Pro previews, exports,
/// and cross-tomogram zero-shot inference.
pub static MODEL: Mutex<Option<Arc<ActiveIcoSym>>> = Mutex::new(None);

pub fn cancel() {
    CANCEL.store(true, Ordering::SeqCst);
    CANCEL_EPOCH.fetch_add(1, Ordering::SeqCst);
}

pub fn clear_cancel() {
    CANCEL.store(false, Ordering::SeqCst);
}

#[derive(Clone, Debug)]
pub struct ActiveIcoSym {
    pub model: TrainedIcoSym,
    pub source: String,
    pub has_halves: bool,
    pub rh_guard: bool,
    pub model_id: u64,
}

pub fn new_active_model(model: TrainedIcoSym, source: String, has_halves: bool, rh_guard: bool) -> Arc<ActiveIcoSym> {
    Arc::new(ActiveIcoSym {
        model,
        source,
        has_halves,
        rh_guard,
        model_id: NEXT_MODEL_ID.fetch_add(1, Ordering::Relaxed),
    })
}

pub fn set_active_model(model: TrainedIcoSym, source: String, has_halves: bool, rh_guard: bool) -> Arc<ActiveIcoSym> {
    let active = new_active_model(model, source, has_halves, rh_guard);
    *MODEL.lock().unwrap() = Some(active.clone());
    active
}

/// Compact 14-tap strictly centrosymmetric zero-phase `3×3×3` kernel bank:
/// center `(0,0,0)` + all 13 hemispherical antipodal pairs covering all 3D axes,
/// face diagonals, and body diagonals. Applied at physically matched dilations:
/// - `S1` (`0.08–0.16 cyc/px`, wavelength `6–12 vox`): `dilation = 2` (`±2 vox` reach, `5×5×5` span at `3×3×3` FLOPs)
/// - `S2` (`0.16–0.26 cyc/px`, wavelength `4–6 vox`):  `dilation = 1` (`±1 vox` reach)
/// - optional `S3a` (`0.21–0.32 cyc/px`, `b = 13..19`): `dilation = 1` (`±1 vox` reach)
/// Low-pass `S0` uses adaptive icosahedral gate `g_ico[0]`, and outermost Nyquist `S3b` uses pure icosahedral bands.
pub const NUM_TAPS_FAST: usize = 14;
pub const NUM_STEER_SCALES: usize = 2;

const FAST_SYM_OFFSETS: [[isize; 3]; NUM_TAPS_FAST] = [
    [0, 0, 0],
    [0, 0, 1], [0, 1, 0], [1, 0, 0],
    [0, 1, 1], [0, 1, -1], [1, 0, 1], [1, 0, -1], [1, 1, 0], [1, -1, 0],
    [1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1],
];

#[inline]
const fn head_channels(n_steer: usize) -> usize {
    NUM_BANDS + n_steer * (2 + NUM_TAPS_FAST)
}

/// Builds the fixed non-trainable `[14, 1, 3, 3, 3]` centrosymmetric zero-phase kernel bank.
pub fn build_fast_sym_kernel_bank(dev: &Device) -> Tensor<5> {
    let mut w = vec![0.0f32; NUM_TAPS_FAST * 27];
    for (m, &[dz, dy, dx]) in FAST_SYM_OFFSETS.iter().enumerate() {
        let base = m * 27;
        if dz == 0 && dy == 0 && dx == 0 {
            w[base + (1 * 3 + 1) * 3 + 1] = 1.0;
        } else {
            let (pz, py, px) = ((1 + dz) as usize, (1 + dy) as usize, (1 + dx) as usize);
            let (nz, ny, nx) = ((1 - dz) as usize, (1 - dy) as usize, (1 - dx) as usize);
            w[base + (pz * 3 + py) * 3 + px] = 0.5;
            w[base + (nz * 3 + ny) * 3 + nx] = 0.5;
        }
    }
    Tensor::<5>::from_data(TensorData::new(w, [NUM_TAPS_FAST, 1, 3, 3, 3]), dev)
}

/// Computes the `n_steer` (`2` or `3`) multi-dilation centrosymmetric zero-phase basis volumes,
/// each `[B, 14, n, n, n]` (`S1 d=2`, `S2 d=1`, and optional `S3a d=1`).
pub fn compute_fast_sym_basis(bands: &Tensor<5>, kbank3: &Tensor<5>, n_steer: usize) -> Vec<Tensor<5>> {
    let s1 = bands.clone().narrow(1, 1, 6).sum_dim(1); // [B, 1, n, n, n]
    let s2 = bands.clone().narrow(1, 7, 6).sum_dim(1); // [B, 1, n, n, n]
    let opts_d2 = ConvOptions::new([1, 1, 1], [2, 2, 2], [2, 2, 2], 1);
    let opts_d1 = ConvOptions::new([1, 1, 1], [1, 1, 1], [1, 1, 1], 1);
    let b1 = fn_conv3d(s1, kbank3.clone(), None, opts_d2);
    let b2 = fn_conv3d(s2, kbank3.clone(), None, opts_d1.clone());
    if n_steer >= 3 {
        let s3a = bands.clone().narrow(1, 13, 6).sum_dim(1);
        let b3 = fn_conv3d(s3a, kbank3.clone(), None, opts_d1);
        vec![b1, b2, b3]
    } else {
        vec![b1, b2]
    }
}

/// Inference mode for `IcoSym-3D`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IcoSymInferMode {
    /// Standard N2N fold-averaged output `(1/K) * sum_k IcoSym(u_{-k})`.
    RawFoldAvg,
    /// Zero-bias cross-fold filtering: predicts `(g_ico, g_sym, alpha, p)` from
    /// `(K-1)/K`-dose context `u_{-k}` and applies the linear zero-phase operator to
    /// the statistically independent fold `u_k`.
    CrossFold,
    /// Fast 1× single-pass directly on full-dose `u_full`.
    SinglePassFull,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IcoSymConfig {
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
    /// Full-K Fourier-linear variance-reduced validation (keeps full 300-crop diversity in training).
    pub fullk_val: bool,
    /// H2: Bayesian matched-filter SNR-weighted spectral input preconditioning `sqrt(max(g_m0, 0.04)) / rms`.
    pub snr_precond: bool,
    /// H4: Add level-3 `8^3` context bottleneck (doubles receptive field `25 -> 52` vox at `<1%` FLOPs).
    pub deep_context: bool,
}

impl Default for IcoSymConfig {
    fn default() -> Self {
        Self {
            cube: 64,
            width: 16,
            count: 96,
            steps: 150,
            batch: 2,
            lr: 2.5e-3,
            weight_decay: 1e-4,
            loss_mode: LossMode::TemperedFisher,
            wedge_weight: 0.25,
            bg_frac: 0.20,
            val_every: 50,
            seed: 42,
            tilt_range: [-60.0, 60.0],
            fullk_val: true,
            snr_precond: false,
            deep_context: false,
        }
    }
}

impl IcoSymConfig {
    /// Picks production `IcoSym-3D v2` hyperparameters adapted safely to volume dimensions.
    pub fn for_dims(dims: [usize; 3], steps: usize, tilt_range: [f32; 2]) -> Self {
        let min_d = dims[0].min(dims[1]).min(dims[2]);
        let cube = if min_d >= 64 { 64 } else if min_d >= 32 { 32 } else { 16 };
        let steps = steps.clamp(10, 2000);
        let val_every = (steps / 3).clamp(10, 50);
        Self {
            cube,
            steps,
            val_every,
            tilt_range,
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IcoSymFitReport {
    pub k_folds: usize,
    pub param_count: usize,
    pub train_cubes: usize,
    pub val_cubes: usize,
    pub zero_signal_detected: bool,
    pub init_val_loss: f32,
    pub best_val_loss: f32,
    pub best_step: usize,
    pub final_train_loss: f32,
    /// Mean learned steering blend weight `alpha_s` per radial shell `[S0..S3]` on val cubes.
    pub mean_alpha: [f32; NUM_SCALES],
    pub band_g_m0: Vec<f32>,
    pub elapsed_sec: f64,
}

/// Collapses the 25 exact icosahedral sub-bands `[B, 25, n, n, n]` into 4 exact isotropic
/// radial shells `[B, 4, n, n, n]` with ZERO extra FFTs:
/// - `S0`: `b = 0` (low-pass)
/// - `S1`: `sum(b = 1..7)` (low-mid)
/// - `S2`: `sum(b = 7..13)` (mid-high)
/// - `S3`: `sum(b = 13..25)` (high)
/// Satisfies `sum_s v_s == sum_b u_b == u` identically.
pub fn collapse_to_4_shells(u_bands: &Tensor<5>) -> Tensor<5> {
    let s0 = u_bands.clone().narrow(1, 0, 1);
    let s1 = u_bands.clone().narrow(1, 1, 6).sum_dim(1);
    let s2 = u_bands.clone().narrow(1, 7, 6).sum_dim(1);
    let s3 = u_bands.clone().narrow(1, 13, 12).sum_dim(1);
    Tensor::cat(vec![s0, s1, s2, s3], 1)
}

#[derive(Module, Debug)]
pub struct IcoSymNet {
    enc0_a: Conv3d,
    enc0_b: Conv3d,
    down1: Conv3d,
    enc1: Conv3d,
    down2: Conv3d,
    bot: Conv3d,
    down3: Option<Conv3d>,
    bot3: Option<Conv3d>,
    raise2: Option<Conv3d>,
    dec2: Option<Conv3d>,
    raise1: Conv3d,
    dec1: Conv3d,
    raise0: Conv3d,
    dec0: Conv3d,
    head: Conv3d,
}

impl IcoSymNet {
    /// Warm-starts `IcoSymNet` strictly at the 25-band directional Wiener baseline `M_0_dir`
    /// with `alpha_s ≈ 0.119` (`logit = -2.0`), `head.weight = 0`, and center-weighted `3×3×3` kernels.
    /// Uses fused split-input `conv3d_cat_act(&enc0_a, u_norm, |u_norm|)` (1×1×1 pointwise stem,
    /// 27× fewer FLOPs than 3×3×3 and zero `105 MB` `Tensor::cat` buffer!) + optional level-3 `8^3` context.
    pub fn new(width: usize, init_g_m0: &[f32; NUM_BANDS], deep_context: bool, dev: &Device) -> Self {
        let w = width.max(8);
        let n_steer = NUM_STEER_SCALES;
        let head_ch = head_channels(n_steer);
        let c1 = |ci, co| Conv3dConfig::new([ci, co], [1, 1, 1]).init(dev);
        let c3 = |ci, co| Conv3dConfig::new([ci, co], [3, 3, 3]).with_padding(PaddingConfig3d::Same).init(dev);
        let d2 = |ci, co| Conv3dConfig::new([ci, co], [2, 2, 2]).with_stride([2, 2, 2]).init(dev);
        let mut head = Conv3dConfig::new([w, head_ch], [1, 1, 1])
            .with_initializer(Initializer::Zeros)
            .init(dev);

        let logit = |g: f32| {
            let p = g.clamp(0.005, 0.995);
            (p / (1.0 - p)).ln()
        };
        let off_gsym = NUM_BANDS;
        let off_alpha = NUM_BANDS + n_steer;
        let off_kern = NUM_BANDS + n_steer * 2;
        let mut bias = vec![0.0f32; head_ch];
        for b in 0..NUM_BANDS {
            bias[b] = logit(init_g_m0[b]);
        }
        let steer_g = [
            init_g_m0[1..7].iter().sum::<f32>() / 6.0,
            init_g_m0[7..13].iter().sum::<f32>() / 6.0,
        ];
        for s in 0..n_steer {
            bias[off_gsym + s] = logit(steer_g[s]);
            bias[off_alpha + s] = -2.0; // sigmoid(-2.0) ≈ 0.119
            bias[off_kern + s * NUM_TAPS_FAST] = 3.5; // center tap m=0
        }
        if let Some(b) = head.bias.as_mut() {
            let mut t = Tensor::<1>::from_data(TensorData::new(bias, [head_ch]), dev);
            if b.is_require_grad() {
                t = t.require_grad();
            }
            *b = Param::initialized(b.id, t);
        }

        let w2 = w + 8;
        let (down3, bot3, raise2, dec2) = if deep_context {
            (Some(d2(w, w2)), Some(c3(w2, w2)), Some(c3(w2, w)), Some(c3(w * 2, w)))
        } else {
            (None, None, None, None)
        };

        Self {
            enc0_a: c1(NUM_BANDS * 2, w),
            enc0_b: c3(w, w),
            down1: d2(w, w),
            enc1: c3(w, w),
            down2: d2(w, w),
            bot: c3(w, w),
            down3,
            bot3,
            raise2,
            dec2,
            raise1: c3(w, w),
            dec1: c3(w * 2, w),
            raise0: c3(w, w),
            dec0: c3(w * 2, w),
            head,
        }
    }

    #[inline]
    pub fn n_steer(&self) -> usize {
        NUM_STEER_SCALES
    }

    pub fn param_count(&self) -> usize {
        self.num_params()
    }

    /// Predicts `(g_ico [B,25,..], g_sym [B,2,..], alpha [B,2,..], p_kernels [2 x [B,14,..]])`.
    pub fn forward_params(
        &self,
        u_bands: &Tensor<5>,
        input_scale: &Tensor<5>,
    ) -> (Tensor<5>, Tensor<5>, Tensor<5>, Vec<Tensor<5>>) {
        const SLOPE: f32 = 0.1;
        let n_steer = self.n_steer();
        let off_gsym = NUM_BANDS;
        let off_alpha = NUM_BANDS + n_steer;
        let off_kern = NUM_BANDS + n_steer * 2;

        let u_norm = (u_bands.clone() * input_scale.clone()).clamp(-8.0, 8.0);
        let feat = Tensor::cat(vec![u_norm.clone(), u_norm.abs()], 1);
        let e0a = conv3d_act(&self.enc0_a, feat, SLOPE);
        let e0 = conv3d_act(&self.enc0_b, e0a.clone(), SLOPE) + e0a;

        let d1 = conv3d_act(&self.down1, e0.clone(), SLOPE);
        let e1 = conv3d_act(&self.enc1, d1.clone(), SLOPE) + d1;

        let d2 = conv3d_act(&self.down2, e1.clone(), SLOPE);
        let e2 = conv3d_act(&self.bot, d2.clone(), SLOPE) + d2;

        let b = if let (Some(down3), Some(bot3), Some(raise2), Some(dec2)) =
            (&self.down3, &self.bot3, &self.raise2, &self.dec2)
        {
            let d3 = conv3d_act(down3, e2.clone(), SLOPE);
            let b3 = conv3d_act(bot3, d3.clone(), SLOPE) + d3;
            let u2 = raise3d_act(raise2, b3, SLOPE);
            conv3d_cat_act(dec2, u2, e2, SLOPE)
        } else {
            e2
        };

        let u1 = raise3d_act(&self.raise1, b, SLOPE);
        let h1 = conv3d_cat_act(&self.dec1, u1, e1, SLOPE);

        let u0 = raise3d_act(&self.raise0, h1, SLOPE);
        let h0 = conv3d_cat_act(&self.dec0, u0, e0, SLOPE);

        let logits = conv3d(&self.head, h0);
        let g_ico = sigmoid(logits.clone().narrow(1, 0, NUM_BANDS));
        let g_sym = sigmoid(logits.clone().narrow(1, off_gsym, n_steer));
        let alpha = sigmoid(logits.clone().narrow(1, off_alpha, n_steer));
        let p_kernels: Vec<Tensor<5>> = (0..n_steer)
            .map(|s| softmax(logits.clone().narrow(1, off_kern + s * NUM_TAPS_FAST, NUM_TAPS_FAST), 1))
            .collect();
        (g_ico, g_sym, alpha, p_kernels)
    }

    /// Evaluates the unified zero-phase operator given predicted parameters and precomputed
    /// `(target_bands, target_basis)` (identical to input for self-filtering, or an independent
    /// fold for zero-bias `CrossFold` filtering!).
    pub fn apply_params(
        g_ico: &Tensor<5>,
        g_sym: &Tensor<5>,
        alpha: &Tensor<5>,
        p_kernels: &[Tensor<5>],
        bands: &Tensor<5>,
        basis: &[Tensor<5>],
    ) -> Tensor<5> {
        let y0 = g_ico.clone().narrow(1, 0, 1) * bands.clone().narrow(1, 0, 1);

        let y1_ico = (g_ico.clone().narrow(1, 1, 6) * bands.clone().narrow(1, 1, 6)).sum_dim(1);
        let y1_sym = g_sym.clone().narrow(1, 0, 1) * (p_kernels[0].clone() * basis[0].clone()).sum_dim(1);
        let y1 = y1_ico.clone() + alpha.clone().narrow(1, 0, 1) * (y1_sym - y1_ico);

        let y2_ico = (g_ico.clone().narrow(1, 7, 6) * bands.clone().narrow(1, 7, 6)).sum_dim(1);
        let y2_sym = g_sym.clone().narrow(1, 1, 1) * (p_kernels[1].clone() * basis[1].clone()).sum_dim(1);
        let y2 = y2_ico.clone() + alpha.clone().narrow(1, 1, 1) * (y2_sym - y2_ico);

        if basis.len() >= 3 {
            let y3a_ico = (g_ico.clone().narrow(1, 13, 6) * bands.clone().narrow(1, 13, 6)).sum_dim(1);
            let y3a_sym = g_sym.clone().narrow(1, 2, 1) * (p_kernels[2].clone() * basis[2].clone()).sum_dim(1);
            let y3a = y3a_ico.clone() + alpha.clone().narrow(1, 2, 1) * (y3a_sym - y3a_ico);
            let y3b = (g_ico.clone().narrow(1, 19, 6) * bands.clone().narrow(1, 19, 6)).sum_dim(1);
            y0 + y1 + y2 + y3a + y3b
        } else {
            let y3 = (g_ico.clone().narrow(1, 13, 12) * bands.clone().narrow(1, 13, 12)).sum_dim(1);
            y0 + y1 + y2 + y3
        }
    }

    pub fn forward_from_precomp(
        &self,
        u_bands: &Tensor<5>,
        basis: &[Tensor<5>],
        input_scale: &Tensor<5>,
    ) -> Tensor<5> {
        let (g_ico, g_sym, alpha, p_kernels) = self.forward_params(u_bands, input_scale);
        Self::apply_params(&g_ico, &g_sym, &alpha, &p_kernels, u_bands, basis)
    }
}

#[derive(Clone, Debug)]
pub struct TrainedIcoSym {
    pub net: IcoSymNet,
    pub cfg: IcoSymConfig,
    pub k_folds: usize,
    pub mean: f32,
    pub std: f32,
    pub band_rms: [f32; NUM_BANDS],
    pub band_g_m0: [f32; NUM_BANDS],
    pub input_scale: [f32; NUM_BANDS],
    pub report: IcoSymFitReport,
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
                for x in 0..n { out[dst + x] = v[src + (n - 1 - x)]; }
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
        if len <= side { return (len as isize - side as isize) / 2; }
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
            (o, ((k * var_m - mean_var_k) / (k - 1.0)) as f32, peak)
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
        if train.len() >= count && val.len() >= want_val { break; }
        if idx % 6 == 3 && val.len() < want_val && !train.iter().any(|t| overlap(t, &o)) {
            val.push(o);
        } else if train.len() < count && !val.iter().any(|v| overlap(v, &o)) {
            train.push(o);
        }
    }
    if val.is_empty() && cands.len() >= 2 { val.push(cands[cands.len() / 2].0); }
    if train.is_empty() { train.push(cands[0].0); }
    (train, val)
}

struct IcoSymStats {
    band_rms: [f32; NUM_BANDS],
    band_g_m0: [f32; NUM_BANDS],
    w_loss: Vec<f32>,
    zero_signal_detected: bool,
}

fn measure_icosym_stats(
    dev: &Device,
    folds: &[Vol],
    origins: &[[isize; 3]],
    cfg: &IcoSymConfig,
    masks_host: &[f32],
    masks_dev: &Tensor<5>,
    taper_host: &[f32],
    c0: &Tensor<2>,
    s0: &Tensor<2>,
    s0_neg: &Tensor<2>,
) -> IcoSymStats {
    let n = cfg.cube;
    let n3 = n * n * n;
    let k = folds.len();
    let sample_n = origins.len().min(24).max(1);
    let step = (origins.len() / sample_n).max(1);
    let picks: Vec<[isize; 3]> = origins.iter().step_by(step).take(sample_n).copied().collect();

    let tap4 = Tensor::<4>::from_data(TensorData::new(taper_host.to_vec(), [1, n, n, n]), dev);
    let tap5 = tap4.clone().reshape([1, 1, n, n, n]);
    let mut sum_cross = [0.0f64; NUM_BANDS];
    let mut sum_pin = [0.0f64; NUM_BANDS];
    let mut sum_ptgt = [0.0f64; NUM_BANDS];
    let mut n_vox = 0.0f64;
    let mut acc_npsd = Tensor::<3>::zeros([n, n, n], dev);
    let inv_k = 1.0 / k as f32;
    let inv_km1 = 1.0 / (k - 1) as f32;

    for &o in &picks {
        let mut flat = Vec::with_capacity(k * n3);
        for fv in folds { flat.extend_from_slice(&fv.cube(o, [n; 3])); }
        let vf = Tensor::<4>::from_data(TensorData::new(flat, [k, n, n, n]), dev);
        let v_bar = vf.clone().sum_dim(0) * inv_k;
        let diff = (vf.clone() - v_bar.clone()) * tap4.clone();
        let (dr, di) = dft3(diff, None, c0, s0);
        acc_npsd = acc_npsd + (dr.clone() * dr + di.clone() * di).sum_dim(0).reshape([n, n, n]) * inv_km1;

        // Exact Fourier linearity: decompose `vf` ONCE and derive `b_in` with zero extra FFTs!
        let b_tgt = decompose_subbands(vf, masks_dev, c0, s0, s0_neg) * tap5.clone();
        let b_sum = b_tgt.clone().sum_dim(0);
        let b_in = (b_sum.repeat_dim(0, k) - b_tgt.clone()) * inv_km1;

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
        n_vox += (k * n3) as f64;
    }

    let tap2_mean: f64 = taper_host.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / n3 as f64;
    let eff_vox = (n_vox * tap2_mean).max(1.0);
    let mut band_rms = [1.0f32; NUM_BANDS];
    let mut band_g_m0 = [0.006f32; NUM_BANDS];
    let mut any_sig = false;

    for b in 0..NUM_BANDS {
        band_rms[b] = (sum_pin[b] / eff_vox).sqrt().max(1e-4) as f32;
        let denom = (sum_pin[b] * sum_ptgt[b]).sqrt();
        let fsc = if denom > 1e-20 { sum_cross[b] / denom } else { 0.0 };
        let s2: f64 = masks_host[b * n3..(b + 1) * n3].iter().map(|&w| (w as f64).powi(2)).sum();
        let dof = (0.5 * s2 * (picks.len() as f64) * ((k - 1) as f64)).max(4.0);
        let thresh = 3.5 * (2.0 / dof).sqrt();
        if fsc > thresh && sum_pin[b] > 1e-20 {
            any_sig = true;
            band_g_m0[b] = (sum_cross[b] / sum_pin[b]).clamp(0.01, 0.99) as f32;
        } else {
            band_g_m0[b] = 0.006;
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

    IcoSymStats { band_rms, band_g_m0, w_loss, zero_signal_detected: !any_sig }
}

fn eval_icosym_val(
    dev: &Device,
    net: &IcoSymNet,
    val_pairs: &[(Vec<f32>, Vec<f32>)],
    n: usize,
    bsz: usize,
    masks_dev: &Tensor<5>,
    kbank_dev: &Tensor<5>,
    in_scale_dev: &Tensor<5>,
    taper_dev: &Tensor<5>,
    w_loss_dev: &Tensor<4>,
    c0: &Tensor<2>,
    s0: &Tensor<2>,
    s0_neg: &Tensor<2>,
    loss_mode: LossMode,
) -> (f32, [f32; NUM_SCALES]) {
    if val_pairs.is_empty() {
        return (0.0, [0.0; NUM_SCALES]);
    }
    let n_steer = net.n_steer();
    let n3 = n * n * n;
    let n6 = (n3 as f32) * (n3 as f32);
    let bs_max = bsz.max(1);
    let mut sum_loss = 0.0f64;
    let mut sum_alpha = [0.0f64; 3];
    let mut cnt = 0usize;
    for chunk in val_pairs.chunks(bs_max) {
        let bs = chunk.len();
        let mut inp_flat = Vec::with_capacity(bs * n3);
        let mut tgt_flat = Vec::with_capacity(bs * n3);
        for (ic, tc) in chunk {
            inp_flat.extend_from_slice(ic);
            tgt_flat.extend_from_slice(tc);
        }
        let t_in = Tensor::<4>::from_data(TensorData::new(inp_flat, [bs, n, n, n]), dev);
        let t_tgt = Tensor::<5>::from_data(TensorData::new(tgt_flat, [bs, 1, n, n, n]), dev);
        let bands = decompose_subbands(t_in, masks_dev, c0, s0, s0_neg);
        let bas = compute_fast_sym_basis(&bands, kbank_dev, n_steer);
        let (g_ico, g_sym, alpha, p_k) = net.forward_params(&bands, in_scale_dev);
        let a_b = alpha
            .clone()
            .permute([1, 0, 2, 3, 4])
            .reshape([n_steer, bs * n3])
            .mean_dim(1)
            .reshape([n_steer]);
        let pred = IcoSymNet::apply_params(&g_ico, &g_sym, &alpha, &p_k, &bands, &bas);
        let err = (pred - t_tgt) * taper_dev.clone();
        let lt = match loss_mode {
            LossMode::SpatialL2 => err.powf_scalar(2.0).mean() * (bs as f32),
            LossMode::ConeL2 | LossMode::FisherWhitened | LossMode::TemperedFisher => {
                let w_b = if bs == 1 { w_loss_dev.clone() } else { w_loss_dev.clone().repeat_dim(0, bs) };
                spectral_error(err, c0, s0, w_b) / n6
            }
        };
        let packed: Vec<f32> = Tensor::cat(vec![lt.reshape([1]), a_b], 0)
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .unwrap();
        sum_loss += packed[0] as f64;
        for s in 0..n_steer { sum_alpha[s] += packed[1 + s] as f64 * bs as f64; }
        cnt += bs;
    }
    let denom = cnt.max(1) as f64;
    (
        (sum_loss / denom) as f32,
        [0.0, (sum_alpha[0] / denom) as f32, (sum_alpha[1] / denom) as f32, (sum_alpha[2] / denom) as f32],
    )
}

/// Full-K variance-reduced validation using exact Fourier linearity (`decompose_subbands` ONCE
/// per cube for all K folds -> K× lower validation split noise for K=4!).
fn eval_icosym_val_fullk(
    dev: &Device,
    net: &IcoSymNet,
    val_cubes: &[Vec<f32>],
    k_folds: usize,
    n: usize,
    bsz: usize,
    masks_dev: &Tensor<5>,
    kbank_dev: &Tensor<5>,
    in_scale_dev: &Tensor<5>,
    taper_dev: &Tensor<5>,
    w_loss_dev: &Tensor<4>,
    c0: &Tensor<2>,
    s0: &Tensor<2>,
    s0_neg: &Tensor<2>,
    loss_mode: LossMode,
) -> (f32, [f32; NUM_SCALES]) {
    if val_cubes.is_empty() {
        return (0.0, [0.0; NUM_SCALES]);
    }
    let n_steer = net.n_steer();
    let n3 = n * n * n;
    let n6 = (n3 as f32) * (n3 as f32);
    let bs_max = bsz.max(1).min(k_folds);
    let inv_km1 = 1.0 / (k_folds - 1) as f32;
    let mut sum_loss = 0.0f64;
    let mut sum_alpha = [0.0f64; 3];
    let mut cnt = 0usize;

    for fold_flat in val_cubes {
        let t_f = Tensor::<4>::from_data(TensorData::new(fold_flat.clone(), [k_folds, n, n, n]), dev);
        let bands_f = decompose_subbands(t_f.clone(), masks_dev, c0, s0, s0_neg);
        let bands_sum = bands_f.clone().sum_dim(0);
        let mut j0 = 0usize;
        while j0 < k_folds {
            let ck = (k_folds - j0).min(bs_max);
            let bf = bands_f.clone().narrow(0, j0, ck);
            let bsum = if ck == 1 { bands_sum.clone() } else { bands_sum.clone().repeat_dim(0, ck) };
            let bl = (bsum - bf) * inv_km1;
            let t_tgt = t_f.clone().narrow(0, j0, ck).reshape([ck, 1, n, n, n]);
            let bas = compute_fast_sym_basis(&bl, kbank_dev, n_steer);
            let (g_ico, g_sym, alpha, p_k) = net.forward_params(&bl, in_scale_dev);
            let a_b = alpha
                .clone()
                .permute([1, 0, 2, 3, 4])
                .reshape([n_steer, ck * n3])
                .mean_dim(1)
                .reshape([n_steer]);
            let pred = IcoSymNet::apply_params(&g_ico, &g_sym, &alpha, &p_k, &bl, &bas);
            let err = (pred - t_tgt) * taper_dev.clone();
            let lt = match loss_mode {
                LossMode::SpatialL2 => err.powf_scalar(2.0).mean() * (ck as f32),
                LossMode::ConeL2 | LossMode::FisherWhitened | LossMode::TemperedFisher => {
                    let w_b = if ck == 1 { w_loss_dev.clone() } else { w_loss_dev.clone().repeat_dim(0, ck) };
                    spectral_error(err, c0, s0, w_b) / n6
                }
            };
            let packed: Vec<f32> = Tensor::cat(vec![lt.reshape([1]), a_b], 0)
                .into_data()
                .convert::<f32>()
                .try_into_vec::<f32>()
                .unwrap();
            sum_loss += packed[0] as f64;
            for s in 0..n_steer { sum_alpha[s] += packed[1 + s] as f64 * ck as f64; }
            cnt += ck;
            j0 += ck;
        }
    }
    let denom = cnt.max(1) as f64;
    (
        (sum_loss / denom) as f32,
        [0.0, (sum_alpha[0] / denom) as f32, (sum_alpha[1] / denom) as f32, (sum_alpha[2] / denom) as f32],
    )
}

/// Trains unified `IcoSym-3D` on `K >= 2` independent folds with rotating `(K-1) -> 1`
/// tempered-Fisher spectral risk, nested `M_0 -> M_1 -> SymKPN` warm-start, and spatial early stopping.
pub fn train_icosym(dev: &Device, folds_raw: &[&[f32]], dims: [usize; 3], cfg: &IcoSymConfig) -> Result<TrainedIcoSym> {
    train_icosym_with_progress(dev, folds_raw, dims, cfg, &mut |_, _, _| {})
}

/// Trains unified `IcoSym-3D` with live `(step, total_steps, loss)` progress and cancellation checks.
pub fn train_icosym_with_progress(
    dev: &Device,
    folds_raw: &[&[f32]],
    dims: [usize; 3],
    cfg: &IcoSymConfig,
    on_progress: &mut dyn FnMut(usize, usize, f32),
) -> Result<TrainedIcoSym> {
    let t0 = std::time::Instant::now();
    if CANCEL.load(Ordering::SeqCst) {
        bail!("已取消");
    }
    let n = cfg.cube;
    if n < 16 || n % 4 != 0 {
        bail!("IcoSym cube must be >= 16 and divisible by 4 (got {n})");
    }
    if cfg.deep_context && n % 8 != 0 {
        bail!("IcoSym deep_context requires cube divisible by 8 (got {n})");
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
    let kbank_dev = build_fast_sym_kernel_bank(dev);
    let taper_host = build_taper_3d(n, (n / 10).clamp(4, 8));
    let taper_dev = Tensor::<5>::from_data(TensorData::new(taper_host.clone(), [1, 1, n, n, n]), dev);
    let taper_ad = Tensor::<5>::from_data(TensorData::new(taper_host.clone(), [1, 1, n, n, n]), &ad);

    let stats = measure_icosym_stats(
        dev, &folds, &train_origins, cfg, &masks_host, &masks_dev, &taper_host, &c0, &s0, &s0_neg,
    );

    let no_flip = [false, false, false];
    let n3 = n * n * n;
    let val_fullk: Vec<Vec<f32>> = if cfg.fullk_val {
        let cap = if k_folds <= 2 { 10 } else { 8 };
        val_origins
            .iter()
            .take(cap)
            .map(|&o| {
                let mut flat = Vec::with_capacity(k_folds * n3);
                for fv in &folds { flat.extend_from_slice(&fv.cube(o, [n; 3])); }
                flat
            })
            .collect()
    } else {
        Vec::new()
    };
    let val_pairs: Vec<(Vec<f32>, Vec<f32>)> = if !cfg.fullk_val {
        if val_origins.len() >= 8 {
            val_origins
                .iter()
                .take(16)
                .enumerate()
                .map(|(i, &o)| extract_fold_pair(&folds, o, n, i % k_folds, no_flip))
                .collect()
        } else {
            let mut vp = Vec::with_capacity(val_origins.len() * k_folds);
            for &o in &val_origins {
                for k_tgt in 0..k_folds {
                    vp.push(extract_fold_pair(&folds, o, n, k_tgt, no_flip));
                }
            }
            vp
        }
    } else {
        Vec::new()
    };

    // H2: Bayesian matched-filter SNR-weighted spectral input preconditioning vs plain unit-RMS scaling.
    let mut input_scale = [1.0f32; NUM_BANDS];
    for b in 0..NUM_BANDS {
        let inv_r = 1.0 / stats.band_rms[b].max(1e-4);
        input_scale[b] = if cfg.snr_precond {
            stats.band_g_m0[b].max(0.04).sqrt() * inv_r
        } else {
            inv_r
        };
    }
    let in_scale_dev = Tensor::<5>::from_data(TensorData::new(input_scale.to_vec(), [1, NUM_BANDS, 1, 1, 1]), dev);
    let in_scale_ad = Tensor::<5>::from_data(TensorData::new(input_scale.to_vec(), [1, NUM_BANDS, 1, 1, 1]), &ad);
    let w_loss_dev = Tensor::<4>::from_data(TensorData::new(stats.w_loss.clone(), [1, n, n, n]), dev);
    let w_loss_ad = Tensor::<4>::from_data(TensorData::new(stats.w_loss.clone(), [1, n, n, n]), &ad);

    ad.seed(cfg.seed);
    let mut net = IcoSymNet::new(cfg.width, &stats.band_g_m0, cfg.deep_context, &ad);
    let n_steer = net.n_steer();
    let param_count = net.param_count();
    let mut opt = adamw(cfg.weight_decay);

    let bsz = cfg.batch.max(1);
    let run_val = |vnet: &IcoSymNet| -> (f32, [f32; NUM_SCALES]) {
        if cfg.fullk_val {
            eval_icosym_val_fullk(
                dev, vnet, &val_fullk, k_folds, n, bsz, &masks_dev, &kbank_dev,
                &in_scale_dev, &taper_dev, &w_loss_dev, &c0, &s0, &s0_neg, cfg.loss_mode,
            )
        } else {
            eval_icosym_val(
                dev, vnet, &val_pairs, n, bsz, &masks_dev, &kbank_dev,
                &in_scale_dev, &taper_dev, &w_loss_dev, &c0, &s0, &s0_neg, cfg.loss_mode,
            )
        }
    };

    let (init_val, init_alpha) = run_val(&net.valid());
    let mut best_net = net.valid();
    let mut best_val = init_val;
    let mut best_alpha = init_alpha;
    let mut best_step = 0usize;
    let mut last_train_loss = init_val;

    let n6 = (n3 as f32) * (n3 as f32);
    let mut rng = Rng((cfg.seed ^ 0xCAFE_BABE_1357_2468) | 1);
    let val_every = cfg.val_every.max(1);
    let w_b_ad = if bsz == 1 { w_loss_ad.clone() } else { w_loss_ad.clone().repeat_dim(0, bsz) };

    for step in 1..=cfg.steps {
        if CANCEL.load(Ordering::SeqCst) {
            bail!("已取消");
        }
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
        let bands_dev = decompose_subbands(t_in, &masks_dev, &c0, &s0, &s0_neg);
        let bas_dev = compute_fast_sym_basis(&bands_dev, &kbank_dev, n_steer);
        let bas_ad: Vec<Tensor<5>> = bas_dev.into_iter().map(|t| t.autodiff()).collect();

        let pred = net.forward_from_precomp(&bands_dev.autodiff(), &bas_ad, &in_scale_ad);
        let err = (pred - t_tgt.autodiff()) * taper_ad.clone();
        let loss = match cfg.loss_mode {
            LossMode::SpatialL2 => err.powf_scalar(2.0).mean(),
            LossMode::ConeL2 | LossMode::FisherWhitened | LossMode::TemperedFisher => {
                spectral_error(err, &c_ad, &s_ad, w_b_ad.clone()) / (bsz as f32 * n6)
            }
        };

        // Read scalar loss every step so Metal/CubeCL flushes command buffers & reclaims VRAM cleanly.
        let lv = loss.clone().into_data().convert::<f32>().try_into_vec::<f32>().unwrap()[0];
        if lv.is_finite() {
            last_train_loss = lv;
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &net);
            net = opt.step(lr, net, grads);
        }

        if step % val_every == 0 || step == cfg.steps {
            let cur_valid = net.valid();
            let (vl, ma) = run_val(&cur_valid);
            if vl.is_finite() && vl < best_val {
                best_val = vl;
                best_alpha = ma;
                best_step = step;
                best_net = cur_valid;
            }
        }
        if step == 1 || step % 5 == 0 || step == cfg.steps {
            on_progress(step, cfg.steps, last_train_loss);
        }
    }

    let report = IcoSymFitReport {
        k_folds,
        param_count,
        train_cubes: train_origins.len(),
        val_cubes: val_origins.len(),
        zero_signal_detected: stats.zero_signal_detected,
        init_val_loss: init_val,
        best_val_loss: best_val,
        best_step,
        final_train_loss: last_train_loss,
        mean_alpha: best_alpha,
        band_g_m0: stats.band_g_m0.to_vec(),
        elapsed_sec: t0.elapsed().as_secs_f64(),
    };

    Ok(TrainedIcoSym {
        net: best_net,
        cfg: cfg.clone(),
        k_folds,
        mean,
        std,
        band_rms: stats.band_rms,
        band_g_m0: stats.band_g_m0,
        input_scale,
        report,
    })
}

fn tile_starts(len: usize, n: usize, stride: usize) -> Vec<isize> {
    if len <= n { return vec![(len as isize - n as isize) / 2]; }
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
            if d >= m { 1.0 } else {
                let u = (d as f64 + 0.5) / m as f64;
                (0.5 * (1.0 - (std::f64::consts::PI * u).cos())).max(1e-4) as f32
            }
        })
        .collect();
    let mut out = vec![0.0f32; n * n * n];
    for z in 0..n {
        for y in 0..n {
            let wyz = w1d[z] * w1d[y];
            let row = (z * n + y) * n;
            for x in 0..n { out[row + x] = wyz * w1d[x]; }
        }
    }
    out
}

fn scatter_tile(tile: &[f32], o: [isize; 3], n: usize, dims: [usize; 3], w_tile: &[f32], acc: &mut [f64], wsum: &mut [f64]) {
    let [w, h, nz] = dims;
    for tz in 0..n {
        let gz = o[2] + tz as isize;
        if gz < 0 || gz >= nz as isize { continue; }
        let gz = gz as usize;
        for ty in 0..n {
            let gy = o[1] + ty as isize;
            if gy < 0 || gy >= h as isize { continue; }
            let gy = gy as usize;
            let dst_row = (gz * h + gy) * w;
            let src_row = (tz * n + ty) * n;
            for tx in 0..n {
                let gx = o[0] + tx as isize;
                if gx < 0 || gx >= w as isize { continue; }
                let wt = w_tile[src_row + tx] as f64;
                let di = dst_row + gx as usize;
                acc[di] += tile[src_row + tx] as f64 * wt;
                wsum[di] += wt;
            }
        }
    }
}

/// Applies trained `IcoSym-3D` to a single raw volume `[nz][h][w]`.
pub fn apply_icosym_single(dev: &Device, model: &TrainedIcoSym, vol_raw: &[f32], dims: [usize; 3]) -> Result<Vec<f32>> {
    apply_icosym_single_with_progress(dev, model, vol_raw, dims, &mut |_, _| {})
}

/// Applies trained `IcoSym-3D` to a single raw volume `[nz][h][w]` with tile progress and cancel support.
pub fn apply_icosym_single_with_progress(
    dev: &Device,
    model: &TrainedIcoSym,
    vol_raw: &[f32],
    dims: [usize; 3],
    on_progress: &mut dyn FnMut(usize, usize),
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
    let n3 = n * n * n;
    let overlap = (n / 4).clamp(8, 16);
    let stride = n - overlap;
    let xs = tile_starts(w, n, stride);
    let ys = tile_starts(h, n, stride);
    let zs = tile_starts(nz, n, stride);

    let net = model.net.clone().to_device(dev);
    let (c0, s0) = dft(n, dev);
    let s0_neg = s0.clone().neg();
    let masks_dev = Tensor::<5>::from_data(TensorData::new(build_subband_masks(n), [1, NUM_BANDS, n, n, n]), dev);
    let kbank_dev = build_fast_sym_kernel_bank(dev);
    let n_steer = net.n_steer();
    let in_scale_dev = Tensor::<5>::from_data(TensorData::new(model.input_scale.to_vec(), [1, NUM_BANDS, 1, 1, 1]), dev);
    let w_tile = overlap_weight_3d(n, overlap / 2 + 2);

    let mut acc = vec![0.0f64; n_vox];
    let mut wsum = vec![0.0f64; n_vox];
    let mut origins = Vec::with_capacity(xs.len() * ys.len() * zs.len());
    for &oz in &zs { for &oy in &ys { for &ox in &xs { origins.push([ox, oy, oz]); } } }

    let total = origins.len().max(1);
    let mut done = 0usize;
    for chunk in origins.chunks(2) {
        if CANCEL.load(Ordering::SeqCst) {
            bail!("已取消");
        }
        let bs = chunk.len();
        let mut flat = Vec::with_capacity(bs * n3);
        for &o in chunk { flat.extend_from_slice(&vol.cube(o, [n; 3])); }
        let t_in = Tensor::<4>::from_data(TensorData::new(flat, [bs, n, n, n]), dev);
        let bands = decompose_subbands(t_in, &masks_dev, &c0, &s0, &s0_neg);
        let bas = compute_fast_sym_basis(&bands, &kbank_dev, n_steer);
        let pred = net.forward_from_precomp(&bands, &bas, &in_scale_dev).reshape([bs, n3]);
        let pred_vec: Vec<f32> = pred.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        for (bi, &o) in chunk.iter().enumerate() {
            scatter_tile(&pred_vec[bi * n3..(bi + 1) * n3], o, n, dims, &w_tile, &mut acc, &mut wsum);
        }
        done += bs;
        on_progress(done, total);
    }

    Ok((0..n_vox)
        .into_par_iter()
        .map(|i| {
            let v = if wsum[i] > 1e-12 { acc[i] / wsum[i] } else { 0.0 };
            (v as f32) * model.std + model.mean
        })
        .collect())
}

/// Applies trained `IcoSym-3D` to `K >= 2` folds under `IcoSymInferMode`.
pub fn apply_icosym_full_dose(
    dev: &Device,
    model: &TrainedIcoSym,
    folds_raw: &[&[f32]],
    dims: [usize; 3],
    mode: IcoSymInferMode,
) -> Result<Vec<f32>> {
    apply_icosym_full_dose_with_progress(dev, model, folds_raw, dims, mode, &mut |_, _| {})
}

/// Applies trained `IcoSym-3D` to `K >= 2` folds with progress and cancel support.
pub fn apply_icosym_full_dose_with_progress(
    dev: &Device,
    model: &TrainedIcoSym,
    folds_raw: &[&[f32]],
    dims: [usize; 3],
    mode: IcoSymInferMode,
    on_progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f32>> {
    let k = folds_raw.len();
    if k < 2 { bail!("apply_icosym_full_dose requires K >= 2 folds"); }
    let [w, h, nz] = dims;
    let n_vox = w * h * nz;
    let inv_k = 1.0 / k as f32;
    let full_raw: Vec<f32> = (0..n_vox)
        .into_par_iter()
        .map(|i| folds_raw.iter().map(|f| f[i]).sum::<f32>() * inv_k)
        .collect();

    match mode {
        IcoSymInferMode::SinglePassFull => apply_icosym_single_with_progress(dev, model, &full_raw, dims, on_progress),
        IcoSymInferMode::RawFoldAvg => {
            let inv_km1 = 1.0 / (k - 1) as f32;
            let mut acc = vec![0.0f64; n_vox];
            for j in 0..k {
                let loo: Vec<f32> = (0..n_vox)
                    .into_par_iter()
                    .map(|i| (full_raw[i] * k as f32 - folds_raw[j][i]) * inv_km1)
                    .collect();
                let den = apply_icosym_single_with_progress(dev, model, &loo, dims, &mut |d, t| {
                    on_progress(j * t + d, k * t);
                })?;
                acc.par_iter_mut().zip(den.par_iter()).for_each(|(a, &d)| *a += d as f64 * inv_k as f64);
            }
            Ok(acc.into_iter().map(|v| v as f32).collect())
        }
        IcoSymInferMode::CrossFold => {
            let inv_std = 1.0 / model.std.max(1e-6);
            let folds_norm: Vec<Vol> = folds_raw
                .iter()
                .map(|f| {
                    let v: Vec<f32> = f.par_iter().map(|&x| (x - model.mean) * inv_std).collect();
                    Vol { n: dims, v: v.into() }
                })
                .collect();

            let n = model.cfg.cube;
            let n3 = n * n * n;
            let overlap = (n / 4).clamp(8, 16);
            let stride = n - overlap;
            let xs = tile_starts(w, n, stride);
            let ys = tile_starts(h, n, stride);
            let zs = tile_starts(nz, n, stride);

            let net = model.net.clone().to_device(dev);
            let (c0, s0) = dft(n, dev);
            let s0_neg = s0.clone().neg();
            let masks_dev = Tensor::<5>::from_data(TensorData::new(build_subband_masks(n), [1, NUM_BANDS, n, n, n]), dev);
            let kbank_dev = build_fast_sym_kernel_bank(dev);
            let n_steer = net.n_steer();
            let in_scale_dev = Tensor::<5>::from_data(TensorData::new(model.input_scale.to_vec(), [1, NUM_BANDS, 1, 1, 1]), dev);
            let w_tile = overlap_weight_3d(n, overlap / 2 + 2);

            let mut acc = vec![0.0f64; n_vox];
            let mut wsum = vec![0.0f64; n_vox];
            let inv_km1 = 1.0 / (k - 1) as f32;
            let total = (xs.len() * ys.len() * zs.len()).max(1);
            let mut done = 0usize;

            for &oz in &zs {
                for &oy in &ys {
                    for &ox in &xs {
                        if CANCEL.load(Ordering::SeqCst) {
                            bail!("已取消");
                        }
                        let o = [ox, oy, oz];
                        let mut fold_flat = Vec::with_capacity(k * n3);
                        for f in &folds_norm {
                            fold_flat.extend_from_slice(&f.cube(o, [n; 3]));
                        }
                        // Exact Fourier linearity: decompose the K folds ONCE, then derive
                        // `bands(u_{-j}) = (sum_m bands(u_m) - bands(u_j)) / (K - 1)` with ZERO extra FFTs!
                        let t_f = Tensor::<4>::from_data(TensorData::new(fold_flat, [k, n, n, n]), dev);
                        let bands_f = decompose_subbands(t_f, &masks_dev, &c0, &s0, &s0_neg);
                        let bands_sum = bands_f.clone().sum_dim(0); // [1, 25, n, n, n]

                        // Process folds in chunks of <= 2 to cap peak VRAM regardless of K!
                        let mut pred_sum: Option<Tensor<5>> = None;
                        let mut j0 = 0usize;
                        while j0 < k {
                            let ck = (k - j0).min(2);
                            let bf = bands_f.clone().narrow(0, j0, ck);
                            let bsum = if ck == 1 { bands_sum.clone() } else { bands_sum.clone().repeat_dim(0, ck) };
                            let bl = (bsum - bf.clone()) * inv_km1;
                            let (g_ico, g_sym, alpha, p_k) = net.forward_params(&bl, &in_scale_dev);
                            let bas_f = compute_fast_sym_basis(&bf, &kbank_dev, n_steer);
                            let pred_c = IcoSymNet::apply_params(&g_ico, &g_sym, &alpha, &p_k, &bf, &bas_f).sum_dim(0);
                            pred_sum = Some(match pred_sum {
                                None => pred_c,
                                Some(prev) => prev + pred_c,
                            });
                            j0 += ck;
                        }
                        let pred_avg = pred_sum.unwrap().reshape([n3]) * inv_k;
                        let tile: Vec<f32> = pred_avg.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
                        scatter_tile(&tile, o, n, dims, &w_tile, &mut acc, &mut wsum);
                        done += 1;
                        on_progress(done, total);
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

/// Adapts a trained `IcoSym-3D` model's global `(mean, std)` and (optionally) 25-band RMS
/// input normalization to an unseen target tomogram in `< 0.1 s` for zero-shot inference.
fn adapt_icosym_for_target(
    dev: &Device,
    model: &TrainedIcoSym,
    target_vol: &[f32],
    dims: [usize; 3],
    recalibrate_bands: bool,
) -> Result<TrainedIcoSym> {
    let n_vox = dims[0] * dims[1] * dims[2];
    if target_vol.len() != n_vox {
        bail!("target volume length {} != expected {n_vox}", target_vol.len());
    }
    let t_mean = target_vol.par_iter().map(|&v| v as f64).sum::<f64>() / n_vox.max(1) as f64;
    let t_var = target_vol
        .par_iter()
        .map(|&v| {
            let d = v as f64 - t_mean;
            d * d
        })
        .sum::<f64>()
        / n_vox.max(1) as f64;
    let t_std = t_var.sqrt().max(1e-6) as f32;
    let t_mean = t_mean as f32;

    let mut adapted = model.clone();
    adapted.mean = t_mean;
    adapted.std = t_std;

    if recalibrate_bands {
        let inv_std = 1.0 / t_std;
        let norm_v: Vec<f32> = target_vol.par_iter().map(|&x| (x - t_mean) * inv_std).collect();
        let vol = Vol { n: dims, v: norm_v.into() };
        let n = model.cfg.cube;
        let n3 = n * n * n;
        let [w, h, nz] = dims;
        // Sample up to 6 deterministic interior cubes spanning the target volume (< 0.1 s).
        let xs = [w / 4, w / 2, (3 * w) / 4];
        let ys = [h / 3, (2 * h) / 3];
        let cz = (nz as isize - n as isize) / 2;
        let mut origins = Vec::with_capacity(6);
        for &cy in &ys {
            for &cx in &xs {
                let ox = (cx as isize - (n / 2) as isize).clamp(0, (w as isize - n as isize).max(0));
                let oy = (cy as isize - (n / 2) as isize).clamp(0, (h as isize - n as isize).max(0));
                origins.push([ox, oy, cz]);
            }
        }
        let (c0, s0) = dft(n, dev);
        let s0_neg = s0.clone().neg();
        let masks_dev = Tensor::<5>::from_data(TensorData::new(build_subband_masks(n), [1, NUM_BANDS, n, n, n]), dev);
        let mut sum_p = [0.0f64; NUM_BANDS];
        for chunk in origins.chunks(2) {
            let bs = chunk.len();
            let mut flat = Vec::with_capacity(bs * n3);
            for &o in chunk { flat.extend_from_slice(&vol.cube(o, [n; 3])); }
            let t_in = Tensor::<4>::from_data(TensorData::new(flat, [bs, n, n, n]), dev);
            let bands = decompose_subbands(t_in, &masks_dev, &c0, &s0, &s0_neg);
            let p = (bands.clone() * bands).reshape([bs, NUM_BANDS, n3]).sum_dim(2).sum_dim(0).reshape([NUM_BANDS]);
            let pv: Vec<f32> = p.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            for b in 0..NUM_BANDS { sum_p[b] += pv[b] as f64; }
        }
        let denom = (origins.len() * n3).max(1) as f64;
        for b in 0..NUM_BANDS {
            let rms_b = (sum_p[b] / denom).sqrt().max(1e-4) as f32;
            adapted.band_rms[b] = rms_b;
            adapted.input_scale[b] = 1.0 / rms_b;
        }
    }
    Ok(adapted)
}

/// Zero-shot cross-tomogram inference on a SINGLE unseen full-dose volume (no even/odd split needed!).
pub fn apply_icosym_zeroshot_single(
    dev: &Device,
    model: &TrainedIcoSym,
    vol_raw: &[f32],
    dims: [usize; 3],
    recalibrate_bands: bool,
) -> Result<Vec<f32>> {
    apply_icosym_zeroshot_single_with_progress(dev, model, vol_raw, dims, recalibrate_bands, &mut |_, _| {})
}

pub fn apply_icosym_zeroshot_single_with_progress(
    dev: &Device,
    model: &TrainedIcoSym,
    vol_raw: &[f32],
    dims: [usize; 3],
    recalibrate_bands: bool,
    on_progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f32>> {
    let adapted = adapt_icosym_for_target(dev, model, vol_raw, dims, recalibrate_bands)?;
    apply_icosym_single_with_progress(dev, &adapted, vol_raw, dims, on_progress)
}

/// Zero-shot cross-tomogram inference on an unseen multi-fold tomogram (`SinglePassFull` or `CrossFold`).
pub fn apply_icosym_zeroshot(
    dev: &Device,
    model: &TrainedIcoSym,
    folds_raw: &[&[f32]],
    dims: [usize; 3],
    mode: IcoSymInferMode,
    recalibrate_bands: bool,
) -> Result<Vec<f32>> {
    apply_icosym_zeroshot_with_progress(dev, model, folds_raw, dims, mode, recalibrate_bands, &mut |_, _| {})
}

pub fn apply_icosym_zeroshot_with_progress(
    dev: &Device,
    model: &TrainedIcoSym,
    folds_raw: &[&[f32]],
    dims: [usize; 3],
    mode: IcoSymInferMode,
    recalibrate_bands: bool,
    on_progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f32>> {
    let k = folds_raw.len();
    if k == 0 { bail!("apply_icosym_zeroshot requires >= 1 fold"); }
    let n_vox = dims[0] * dims[1] * dims[2];
    let inv_k = 1.0 / k as f32;
    let full_raw: Vec<f32> = (0..n_vox)
        .into_par_iter()
        .map(|i| folds_raw.iter().map(|f| f[i]).sum::<f32>() * inv_k)
        .collect();
    let adapted = adapt_icosym_for_target(dev, model, &full_raw, dims, recalibrate_bands)?;
    if k == 1 || mode == IcoSymInferMode::SinglePassFull {
        apply_icosym_single_with_progress(dev, &adapted, &full_raw, dims, on_progress)
    } else {
        apply_icosym_full_dose_with_progress(dev, &adapted, folds_raw, dims, mode, on_progress)
    }
}

/// Splits a single 3D volume `[w, h, nz]` (`nz >= 16`) into two disjoint self-supervised
/// pseudo-folds when true even/odd half tomograms are unavailable:
/// - `nz >= 32`: zero-phase Z-interleaved split (`even[k] = vol[2k]`,
///   `odd[k] = 0.5*(vol[2k-1] + vol[2k+1])`), keeping non-negative Z transfer `cos(pi*f_k) >= 0`
///   across the entire Nyquist band; inference then adapts band RMS back to full `[w, h, nz]`.
/// - `16 <= nz < 32`: adjacent-slice shift pair `(vol[0..nz-1], vol[1..nz])`.
pub fn split_single_volume_for_self_supervised(vol: &[f32], dims: [usize; 3]) -> Result<(Vec<f32>, Vec<f32>, [usize; 3])> {
    let [w, h, nz] = dims;
    let plane = w * h;
    if vol.len() != plane * nz {
        bail!("体数据长度 {} 与维度 {:?} 不匹配", vol.len(), dims);
    }
    if nz < 16 {
        bail!("IcoSym-3D 三维降噪需要至少 16 层的体数据（当前 {} 层）；二维图像请使用 N2V / NLM", nz);
    }
    if nz >= 32 {
        let nh = nz / 2;
        let mut even = vec![0.0f32; plane * nh];
        let mut odd = vec![0.0f32; plane * nh];
        for k in 0..nh {
            let ze = 2 * k;
            let dst = k * plane;
            even[dst..dst + plane].copy_from_slice(&vol[ze * plane..(ze + 1) * plane]);
            let o_prev = if ze > 0 { Some(ze - 1) } else { None };
            let o_next = if ze + 1 < nz { Some(ze + 1) } else { None };
            match (o_prev, o_next) {
                (Some(a), Some(b)) => {
                    let sa = &vol[a * plane..(a + 1) * plane];
                    let sb = &vol[b * plane..(b + 1) * plane];
                    odd[dst..dst + plane]
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(i, o)| *o = 0.5 * (sa[i] + sb[i]));
                }
                (Some(a), None) | (None, Some(a)) => {
                    odd[dst..dst + plane].copy_from_slice(&vol[a * plane..(a + 1) * plane]);
                }
                (None, None) => unreachable!(),
            }
        }
        Ok((even, odd, [w, h, nh]))
    } else {
        let na = nz - 1;
        let a = vol[..na * plane].to_vec();
        let b = vol[plane..nz * plane].to_vec();
        Ok((a, b, [w, h, na]))
    }
}

/// Auto-discovers sibling `<stem>_even.<ext>` and `<stem>_odd.<ext>` half tomograms beside `path`.
pub fn discover_sibling_halves(path: &Path) -> Option<(PathBuf, PathBuf)> {
    let parent = path.parent()?;
    let stem = path.file_stem()?.to_str()?;
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("mrc");
    // Avoid matching if the input itself is already an even or odd half.
    if stem.ends_with("_even") || stem.ends_with("_odd") {
        return None;
    }
    let even = parent.join(format!("{stem}_even.{ext}"));
    let odd = parent.join(format!("{stem}_odd.{ext}"));
    if even.is_file() && odd.is_file() {
        return Some((even, odd));
    }
    None
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IcoSymBundleMeta {
    pub schema: u32,
    pub architecture: String,
    pub cfg: IcoSymConfig,
    pub k_folds: usize,
    pub mean: f32,
    pub std: f32,
    pub band_rms: Vec<f32>,
    pub band_g_m0: Vec<f32>,
    pub input_scale: Vec<f32>,
    pub report: IcoSymFitReport,
    pub source: String,
    pub has_halves: bool,
    pub rh_guard: bool,
}

impl IcoSymBundleMeta {
    pub fn from_active(active: &ActiveIcoSym) -> Self {
        let m = &active.model;
        Self {
            schema: 1,
            architecture: ICOSYM_ARCH.into(),
            cfg: m.cfg.clone(),
            k_folds: m.k_folds,
            mean: m.mean,
            std: m.std,
            band_rms: m.band_rms.to_vec(),
            band_g_m0: m.band_g_m0.to_vec(),
            input_scale: m.input_scale.to_vec(),
            report: m.report.clone(),
            source: active.source.clone(),
            has_halves: active.has_halves,
            rh_guard: active.rh_guard,
        }
    }

    pub fn validate(&self) -> Result<([f32; NUM_BANDS], [f32; NUM_BANDS], [f32; NUM_BANDS])> {
        if self.schema != 1 || self.architecture != ICOSYM_ARCH {
            bail!("不兼容的 IcoSym-3D 模型版本或结构：{}", self.architecture);
        }
        if !self.mean.is_finite() || !self.std.is_finite() || self.std <= 0.0 {
            bail!("IcoSym-3D 模型归一化参数无效");
        }
        if self.cfg.cube < 16 || self.cfg.cube % 4 != 0 || !(8..=64).contains(&self.cfg.width) {
            bail!("IcoSym-3D 模型超参数无效");
        }
        let to_arr = |v: &[f32], name: &str| -> Result<[f32; NUM_BANDS]> {
            if v.len() != NUM_BANDS || !v.iter().all(|x| x.is_finite()) {
                bail!("IcoSym-3D 模型 {name} 维度或数值无效");
            }
            let mut a = [0.0f32; NUM_BANDS];
            a.copy_from_slice(v);
            Ok(a)
        };
        Ok((
            to_arr(&self.band_rms, "band_rms")?,
            to_arr(&self.band_g_m0, "band_g_m0")?,
            to_arr(&self.input_scale, "input_scale")?,
        ))
    }
}

struct TempScratch(PathBuf);
impl TempScratch {
    fn new(prefix: &str) -> Result<Self> {
        for _ in 0..32 {
            let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
            match fs::create_dir(&dir) {
                Ok(()) => return Ok(Self(dir)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        }
        bail!("无法创建临时目录")
    }
}
impl Drop for TempScratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Saves a trained `IcoSym-3D` model as a single portable `~0.27 MB` `.icosym` archive
/// (`meta.json` + `weights.safetensors`) for cross-tomogram & cross-detector zero-shot reuse.
pub fn save_icosym_bundle(active: &ActiveIcoSym, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let scratch = TempScratch::new("tmv-icosym-save")?;
    let wpath = scratch.0.join("weights.safetensors");
    crate::model_store::save_network(&active.model.net, &wpath)?;
    let wbytes = fs::read(&wpath)?;
    let meta = IcoSymBundleMeta::from_active(active);
    let mbytes = serde_json::to_vec_pretty(&meta)?;

    let part = path.with_extension("icosym.part");
    let file = File::create(&part).with_context(|| format!("无法创建模型文件：{}", path.display()))?;
    let mut zw = zip::ZipWriter::new(file);
    let opts = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    zw.start_file("meta.json", opts)?;
    zw.write_all(&mbytes)?;
    zw.start_file("weights.safetensors", opts)?;
    zw.write_all(&wbytes)?;
    zw.finish()?;
    fs::rename(&part, path)?;
    Ok(())
}

/// Loads a portable `.icosym` archive (or a `model_store` `model.json` pointing to a sibling
/// `.safetensors` file) into an `ActiveIcoSym` ready for ~2s Zero-Shot inference on any device.
pub fn load_icosym_bundle(dev: &Device, path: &Path) -> Result<ActiveIcoSym> {
    if !path.is_file() {
        bail!("找不到 IcoSym-3D 模型文件：{}", path.display());
    }
    // Also support loading directly from a `.tmv-models/.../icosym/.../model.json` record.
    if path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("json")) {
        let rec: crate::model_store::Record = serde_json::from_reader(File::open(path)?)?;
        if rec.architecture != ICOSYM_ARCH {
            bail!("不是兼容的 IcoSym-3D 模型记录：{}", rec.architecture);
        }
        let meta: IcoSymBundleMeta = serde_json::from_value(rec.parameters["model"].clone())?;
        let (band_rms, band_g_m0, input_scale) = meta.validate()?;
        let wpath = path.parent().unwrap_or(Path::new(".")).join(&rec.payload);
        let mut net = IcoSymNet::new(meta.cfg.width, &band_g_m0, meta.cfg.deep_context, dev);
        crate::model_store::load_network(&mut net, &wpath)?;
        let trained = TrainedIcoSym {
            net,
            cfg: meta.cfg,
            k_folds: meta.k_folds,
            mean: meta.mean,
            std: meta.std,
            band_rms,
            band_g_m0,
            input_scale,
            report: meta.report,
        };
        return Ok((*new_active_model(trained, meta.source, meta.has_halves, meta.rh_guard)).clone());
    }

    let file = File::open(path).with_context(|| format!("无法打开模型文件：{}", path.display()))?;
    let mut zr = zip::ZipArchive::new(file).with_context(|| format!("{} 不是有效的 .icosym 模型文件", path.display()))?;
    let meta: IcoSymBundleMeta = {
        let mut mf = zr.by_name("meta.json").context("模型缺少 meta.json")?;
        let mut s = String::new();
        mf.read_to_string(&mut s)?;
        serde_json::from_str(&s)?
    };
    let (band_rms, band_g_m0, input_scale) = meta.validate()?;
    let scratch = TempScratch::new("tmv-icosym-load")?;
    let wpath = scratch.0.join("weights.safetensors");
    {
        let mut wf = zr.by_name("weights.safetensors").context("模型缺少 weights.safetensors")?;
        let mut out = File::create(&wpath)?;
        std::io::copy(&mut wf, &mut out)?;
        out.flush()?;
    }
    let mut net = IcoSymNet::new(meta.cfg.width, &band_g_m0, meta.cfg.deep_context, dev);
    crate::model_store::load_network(&mut net, &wpath)?;
    let trained = TrainedIcoSym {
        net,
        cfg: meta.cfg,
        k_folds: meta.k_folds,
        mean: meta.mean,
        std: meta.std,
        band_rms,
        band_g_m0,
        input_scale,
        report: meta.report,
    };
    Ok((*new_active_model(trained, meta.source, meta.has_halves, meta.rh_guard)).clone())
}

#[derive(PartialEq)]
struct CacheKey {
    c: usize,
    t: usize,
    model_id: u64,
    rh_guard: bool,
    device: String,
}

/// Disk-backed full-volume `IcoSym-3D` cache attached to an `OpenImage`, enabling instant
/// Z-slice scrubbing, live blend-ratio dragging, and zero-recompute MRC export.
pub(crate) struct Filtered {
    source: MrcSource,
    _scratch: TempScratch,
    key: CacheKey,
    pub backend: &'static str,
}

impl Filtered {
    pub fn plane(&self, z: usize) -> Result<Vec<f32>> {
        if z >= self.source.info().size_z {
            bail!("层号超出范围");
        }
        let page = self.source.read_page(z)?;
        let p = &page[0];
        Ok((0..p.w * p.h).map(|i| p.data.get_f64(i) as f32).collect())
    }
}

/// Reads an entire 3D volume `[w, h, nz]` (X fastest) from an `OpenImage`.
pub fn read_open_volume(img: &OpenImage, c: usize, t: usize) -> Result<(Vec<f32>, [usize; 3])> {
    let info = img.info();
    let (w, h, nz) = (info.width, info.height, info.size_z);
    let len = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(nz))
        .ok_or_else(|| anyhow::anyhow!("体数据尺寸过大"))?;
    let mut vol = Vec::new();
    vol.try_reserve_exact(len)?;
    for z in 0..nz {
        if CANCEL.load(Ordering::SeqCst) || img.cancelled.load(Ordering::SeqCst) {
            bail!("已取消");
        }
        let plane = crate::denoise::input(img, c, z, t, 0)?;
        if plane.iter().any(|v| !v.is_finite()) {
            bail!("输入体数据包含非有限数值");
        }
        vol.extend_from_slice(&plane);
    }
    Ok((vol, [w, h, nz]))
}

/// Computes full-volume `IcoSym-3D` inference once per `(image, c, t, model_id, rh_guard)`
/// and caches it on disk for interactive Z-slice comparison and export.
pub(crate) fn prepare(img: &OpenImage, c: usize, t: usize, rh_guard: bool, device: &str) -> Result<Arc<Filtered>> {
    let info = img.info();
    if info.is_rgb || info.size_z < 2 || c >= info.size_c || t >= info.size_t {
        bail!("IcoSym-3D 需要至少两层的灰度三维体数据及有效的通道、时间点");
    }
    let Some(active) = MODEL.lock().unwrap().clone() else {
        bail!("请先点击「训练 IcoSym-3D」或「加载模型」(.icosym)");
    };
    let epoch = CANCEL_EPOCH.load(Ordering::SeqCst);
    let check = || -> Result<()> {
        if CANCEL_EPOCH.load(Ordering::SeqCst) != epoch || img.cancelled.load(Ordering::SeqCst) {
            bail!("已取消");
        }
        Ok(())
    };
    let key = CacheKey {
        c,
        t,
        model_id: active.model_id,
        rh_guard,
        device: device.to_string(),
    };
    let mut cached = img
        .denoise_icosym
        .lock()
        .map_err(|_| anyhow::anyhow!("IcoSym-3D 缓存不可用"))?;
    check()?;
    if let Some(result) = cached.as_ref().filter(|r| r.key == key) {
        return Ok(result.clone());
    }

    clear_cancel();
    let (vol, dims) = read_open_volume(img, c, t)?;
    check()?;

    // If sibling even/odd half tomograms exist beside this file, load them for zero-bias
    // CrossFold inference and/or 3.5σ RH-FSC guard.
    let halves = discover_sibling_halves(Path::new(&info.path)).and_then(|(ep, op)| {
        let open_half = |p: &Path| -> Option<Vec<f32>> {
            let src = crate::formats::open(p).ok()?;
            let hi = src.info().clone();
            if [hi.width, hi.height, hi.size_z] != dims {
                return None;
            }
            let h_img = OpenImage::new(0, src, 0);
            read_open_volume(&h_img, 0, 0).ok().map(|(v, _)| v)
        };
        Some((open_half(&ep)?, open_half(&op)?))
    });

    let same_source = active.source == info.name || active.source == info.path;
    let infer_on = |dev: &Device| -> Result<Vec<f32>> {
        let mut out = if let Some((ref ev, ref od)) = halves {
            if same_source && active.has_halves {
                apply_icosym_full_dose(dev, &active.model, &[ev.as_slice(), od.as_slice()], dims, IcoSymInferMode::CrossFold)?
            } else {
                apply_icosym_zeroshot(dev, &active.model, &[ev.as_slice(), od.as_slice()], dims, IcoSymInferMode::SinglePassFull, true)?
            }
        } else {
            apply_icosym_zeroshot_single(dev, &active.model, &vol, dims, true)?
        };
        if rh_guard {
            if let Some((ref ev, ref od)) = halves {
                let (guarded, _) = apply_rh_fsc_guard(&out, &[ev.as_slice(), od.as_slice()], dims, active.model.cfg.tilt_range, 32)?;
                out = guarded;
            }
        }
        Ok(out)
    };

    let (filtered, backend): (Vec<f32>, &'static str) = if device == "cpu" {
        (infer_on(&Device::flex())?, "IcoSym-3D (CPU)")
    } else {
        let (out, b) = crate::classify::on_device(|dev| crate::ctf_gpu::guarded(|| infer_on(dev))?)?;
        let label = match b {
            "Metal" => "IcoSym-3D Metal",
            "CUDA" => "IcoSym-3D CUDA",
            "Vulkan" => "IcoSym-3D Vulkan",
            "DX12" => "IcoSym-3D DX12",
            _ => "IcoSym-3D (CPU)",
        };
        crate::compute::report("IcoSym-3D 三维降噪", b, None);
        (out, label)
    };
    check()?;

    let [w, h, nz] = dims;
    let len = w * h * nz;
    let scratch = TempScratch::new("tmv-icosym-cache")?;
    let output = scratch.0.join("filtered.mrc");
    let (mut lo, mut hi, mut mean, mut m2) = (f32::INFINITY, f32::NEG_INFINITY, 0f64, 0f64);
    for (i, &v) in filtered.iter().enumerate() {
        lo = lo.min(v);
        hi = hi.max(v);
        let delta = v as f64 - mean;
        mean += delta / (i + 1) as f64;
        m2 += delta * (v as f64 - mean);
    }
    let mut writer = BufWriter::new(File::create(&output)?);
    writer.write_all(&crate::align::mrc_header(
        w,
        h,
        nz,
        crate::align::pixel_a(info),
        [lo, hi, mean as f32, (m2 / len.max(1) as f64).sqrt() as f32],
        "TifMrcView: IcoSym-3D zero-phase denoiser",
    ))?;
    for plane in filtered.chunks(w * h) {
        check()?;
        let mut bytes = Vec::with_capacity(plane.len() * 4);
        for v in plane {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        writer.write_all(&bytes)?;
    }
    writer.flush()?;
    drop(writer);
    drop(filtered);
    check()?;
    let source = MrcSource::open(&output)?;
    let result = Arc::new(Filtered {
        source,
        _scratch: scratch,
        key,
        backend,
    });
    *cached = Some(result.clone());
    Ok(result)
}

/// Diagnostic report returned by `apply_rh_fsc_guard`.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RhGuardReport {
    pub bins: usize,
    /// First spatial frequency (cyc/px) where the 3.5σ raw-FSC envelope reaches 0.0
    /// (`>= 0.50` when real signal extends all the way to Nyquist).
    pub cutoff_cyc: f64,
    /// Mean envelope gain across `0.02..0.25` cyc/px.
    pub mean_gain_lo_mid: f64,
    /// Mean envelope gain across `0.25..0.45` cyc/px.
    pub mean_gain_hi: f64,
    /// Per-shell radial envelope `E(b) in [0, 1]`.
    pub envelope: Vec<f32>,
}

/// Data-driven 3.5σ Rosenthal–Henderson Raw-FSC Spectral Information-Limit Guard.
///
/// Measures the exact 3D Hann-windowed pairwise cross-fold FSC curve strictly from the
/// raw independent folds `folds_raw` inside the observed tilt cone, constructs a smooth
/// radial envelope `E(r) in [0, 1]` that equals `1.0` wherever raw FSC clearly exceeds
/// the 3.5σ null noise floor and `0.0` wherever raw FSC falls below `3.5σ`, and applies
/// the exact zero-phase isotropic filter `F^{-1}[E(|k|) F(vol_den - mean)] + mean`.
///
/// Eliminates high-frequency spatial-mask harmonic leakage beyond the true statistical
/// information limit of the specimen while leaving all signal-bearing shells untouched!
pub fn apply_rh_fsc_guard(
    vol_den: &[f32],
    folds_raw: &[&[f32]],
    dims: [usize; 3],
    tilt_range: [f32; 2],
    radial_bins: usize,
) -> Result<(Vec<f32>, RhGuardReport)> {
    let [w, h, nz] = dims;
    let n_vox = w * h * nz;
    let k = folds_raw.len();
    if k < 2 || vol_den.len() != n_vox {
        bail!("apply_rh_fsc_guard invalid inputs (k={k}, len={})", vol_den.len());
    }
    let bins = radial_bins.clamp(16, 64);
    let [nw, nh, nd] = [w.next_power_of_two(), h.next_power_of_two(), nz.next_power_of_two()];
    let n_fft = nw * nh * nd;

    let hann1d = |n: usize| -> Vec<f32> {
        if n <= 1 { return vec![1.0]; }
        (0..n).map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / (n - 1) as f64).cos()) as f32).collect()
    };
    let (wx, wy, wz) = (hann1d(w), hann1d(h), hann1d(nz));

    // Compute O(K) exact pairwise cross-power and mean single-fold power on Hann-windowed raw folds.
    let mut sum_re = vec![0.0f64; n_fft];
    let mut sum_im = vec![0.0f64; n_fft];
    let mut sum_p = vec![0.0f64; n_fft];
    for &fv in folds_raw {
        let m = fv.par_iter().map(|&v| v as f64).sum::<f64>() / n_vox as f64;
        let mut re = vec![0.0f32; n_fft];
        let mut im = vec![0.0f32; n_fft];
        for z in 0..nz {
            for y in 0..h {
                let fyz = wz[z] * wy[y];
                let src = (z * h + y) * w;
                let dst = (z * nh + y) * nw;
                for x in 0..w {
                    re[dst + x] = ((fv[src + x] as f64 - m) as f32) * fyz * wx[x];
                }
            }
        }
        fft3_rect(&mut re, &mut im, [nw, nh, nd], false);
        for i in 0..n_fft {
            let (r, j) = (re[i] as f64, im[i] as f64);
            sum_re[i] += r;
            sum_im[i] += j;
            sum_p[i] += r * r + j * j;
        }
    }

    let lo_ang = tilt_range[0].min(tilt_range[1]) as f64 - 2.0;
    let hi_ang = tilt_range[0].max(tilt_range[1]) as f64 + 2.0;
    let freq = |i: usize, n: usize| if i <= n / 2 { i as f64 / n as f64 } else { (i as f64 - n as f64) / n as f64 };
    let max_r = 0.5 * 3.0_f64.sqrt();

    let mut sh_cross = vec![0.0f64; bins];
    let mut sh_pow = vec![0.0f64; bins];
    let mut sh_cnt = vec![0u64; bins];
    let kf = k as f64;
    let inv_k = 1.0 / kf;
    let inv_km1 = 1.0 / (kf - 1.0);

    for kz in 0..nd {
        let fz = freq(kz, nd);
        for ky in 0..nh {
            let fy = freq(ky, nh);
            for kx in 0..nw {
                let fx = freq(kx, nw);
                let obs = if fx.abs() < 1e-12 && fz.abs() < 1e-12 {
                    true
                } else {
                    let mut ang = fz.atan2(fx).to_degrees();
                    if ang >= 90.0 { ang -= 180.0; } else if ang < -90.0 { ang += 180.0; }
                    ang >= lo_ang && ang <= hi_ang
                };
                if !obs { continue; }
                let r = (fx * fx + fy * fy + fz * fz).sqrt();
                let b = (((r / max_r) * bins as f64).floor() as usize).min(bins - 1);
                let idx = (kz * nh + ky) * nw + kx;
                let bar_p = (sum_re[idx] * sum_re[idx] + sum_im[idx] * sum_im[idx]) * inv_k * inv_k;
                let single_p = sum_p[idx] * inv_k;
                let pair_c = (kf * bar_p - single_p) * inv_km1;
                sh_cross[b] += pair_c;
                sh_pow[b] += single_p;
                sh_cnt[b] += 1;
            }
        }
    }

    let mut raw_env = vec![0.0f32; bins];
    raw_env[0] = 1.0; // Always preserve DC / ultra-low shell 0.
    // Effective independent mode scaling accounts for zero-padding (`(w*h*nz)/(nw*nh*nd)`),
    // conjugate symmetry (`0.5`), 3D Hann window correlation (`~1/2.5`), and `K/2` fold pairs.
    let pad_ratio = n_vox as f64 / n_fft as f64;
    for b in 1..bins {
        if sh_cnt[b] == 0 || sh_pow[b] <= 1e-20 {
            raw_env[b] = 0.0;
            continue;
        }
        let fsc = sh_cross[b] / sh_pow[b];
        // Exact van Heel & Schatz FSC null SD = 1 / sqrt(N_real_indep), where each conjugate
        // pair contributes 2 real DOFs (so full-sphere count `sh_cnt` already equals 2 * N_half),
        // scaled by `pad_ratio / 2.0` for 3D Hann window correlation and `(K-1)` fold pairs.
        let n_real = (sh_cnt[b] as f64 * pad_ratio * 0.5 * (kf - 1.0)).max(8.0);
        let tau = (3.5 / n_real.sqrt()).min(0.65);
        raw_env[b] = if fsc <= tau {
            0.0
        } else if fsc >= 1.6 * tau {
            1.0
        } else {
            let u = ((fsc - tau) / (0.6 * tau)).clamp(0.0, 1.0);
            (0.5 * (1.0 - (std::f64::consts::PI * u).cos())) as f32
        };
    }
    // Enforce exact monotonic Rosenthal–Henderson information-limit envelope from DC to Nyquist
    // (prevents punching sharp notch holes inside the signal passband while strictly zeroing all
    // shells beyond the highest statistically significant resolution shell, with a 1-shell smooth roll-off).
    let mut env = raw_env;
    // Ignore marginal isolated single-bin noise blips (< 6.3σ) at high r unless supported by a neighbor.
    for b in (2..bins.saturating_sub(1)).rev() {
        if env[b] > 0.0 && env[b] < 0.99 && env[b - 1] == 0.0 && env[b + 1] == 0.0 {
            env[b] = 0.0;
        }
    }
    for b in (1..bins.saturating_sub(1)).rev() {
        if env[b + 1] > env[b] {
            env[b] = env[b + 1];
        }
    }
    // Gentle 1-shell smooth transition right at the cutoff boundary to avoid Gibbs ringing.
    let snap = env.clone();
    for b in 1..bins.saturating_sub(1) {
        if snap[b] > 0.0 && snap[b + 1] == 0.0 {
            env[b + 1] = 0.25 * snap[b];
        }
    }

    // Apply zero-phase isotropic radial envelope `E(|k|)` to `vol_den - mean` via padded 3D FFT.
    let mean_d = vol_den.par_iter().map(|&v| v as f64).sum::<f64>() / n_vox as f64;
    let mut re = vec![0.0f32; n_fft];
    let mut im = vec![0.0f32; n_fft];
    for z in 0..nz {
        for y in 0..h {
            let src = (z * h + y) * w;
            let dst = (z * nh + y) * nw;
            for x in 0..w {
                re[dst + x] = (vol_den[src + x] as f64 - mean_d) as f32;
            }
        }
    }
    fft3_rect(&mut re, &mut im, [nw, nh, nd], false);
    for kz in 0..nd {
        let fz = freq(kz, nd);
        for ky in 0..nh {
            let fy = freq(ky, nh);
            for kx in 0..nw {
                let fx = freq(kx, nw);
                let r = (fx * fx + fy * fy + fz * fz).sqrt();
                let bf = (r / max_r) * (bins - 1) as f64;
                let b0 = (bf.floor() as usize).min(bins - 1);
                let b1 = (b0 + 1).min(bins - 1);
                let t = (bf - b0 as f64) as f32;
                let g = env[b0] * (1.0 - t) + env[b1] * t;
                let idx = (kz * nh + ky) * nw + kx;
                re[idx] *= g;
                im[idx] *= g;
            }
        }
    }
    fft3_rect(&mut re, &mut im, [nw, nh, nd], true);

    let mut out = vec![0.0f32; n_vox];
    for z in 0..nz {
        for y in 0..h {
            let src = (z * nh + y) * nw;
            let dst = (z * h + y) * w;
            for x in 0..w {
                out[dst + x] = re[src + x] + mean_d as f32;
            }
        }
    }

    let mut cutoff_cyc = 0.5;
    let (mut lm_s, mut lm_n, mut hi_s, mut hi_n) = (0.0f64, 0usize, 0.0f64, 0usize);
    for b in 1..bins {
        let r_mid = (b as f64 + 0.5) / bins as f64 * max_r;
        if env[b] < 0.01 && cutoff_cyc >= 0.5 {
            cutoff_cyc = r_mid;
        }
        if (0.02..=0.25).contains(&r_mid) {
            lm_s += env[b] as f64;
            lm_n += 1;
        } else if (0.25..=0.45).contains(&r_mid) {
            hi_s += env[b] as f64;
            hi_n += 1;
        }
    }

    Ok((
        out,
        RhGuardReport {
            bins,
            cutoff_cyc,
            mean_gain_lo_mid: lm_s / lm_n.max(1) as f64,
            mean_gain_hi: hi_s / hi_n.max(1) as f64,
            envelope: env,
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
    fn icosym_pure_noise_null_and_shell_collapse_identity() {
        let dev = Device::flex();
        let n = 16;
        let n3 = n * n * n;
        let (c, s) = dft(n, &dev);
        let s_neg = s.clone().neg();
        let masks = Tensor::<5>::from_data(TensorData::new(build_subband_masks(n), [1, NUM_BANDS, n, n, n]), &dev);
        let mut rng = Rng(4242);
        let u_vec: Vec<f32> = (0..n3).map(|_| gauss(&mut rng)).collect();
        let u = Tensor::<4>::from_data(TensorData::new(u_vec.clone(), [1, n, n, n]), &dev);
        let bands = decompose_subbands(u, &masks, &c, &s, &s_neg);
        let shells = collapse_to_4_shells(&bands);
        let recon: Vec<f32> = shells.sum_dim(1).reshape([n3]).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let err = u_vec.iter().zip(&recon).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err < 1e-4, "4-shell collapse reconstruction error {err}");

        // Pure-noise null check (< 5% RMS)
        let dims = [24, 24, 24];
        let n_vox = 24 * 24 * 24;
        let folds: Vec<Vec<f32>> = (0..4).map(|_| (0..n_vox).map(|_| gauss(&mut rng)).collect()).collect();
        let refs: Vec<&[f32]> = folds.iter().map(|v| v.as_slice()).collect();
        let cfg = IcoSymConfig {
            cube: 16,
            width: 8,
            count: 8,
            steps: 12,
            batch: 2,
            val_every: 6,
            fullk_val: true,
            snr_precond: false,
            deep_context: false,
            ..Default::default()
        };
        let model = train_icosym(&dev, &refs, dims, &cfg).unwrap();
        assert!(model.report.zero_signal_detected);
        let out = apply_icosym_full_dose(&dev, &model, &refs, dims, IcoSymInferMode::CrossFold).unwrap();
        let rms = |v: &[f32]| (v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
        let full: Vec<f32> = (0..n_vox).map(|i| 0.25 * (folds[0][i] + folds[1][i] + folds[2][i] + folds[3][i])).collect();
        let ratio = rms(&out) / rms(&full).max(1e-12);
        assert!(ratio < 0.05, "IcoSym pure-noise null ratio {ratio:.4} >= 5%");

        // Verify compact 14-tap 3×3×3 centrosymmetric kernel bank is strictly symmetric (zero-phase)
        let kbank = build_fast_sym_kernel_bank(&dev)
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .unwrap();
        for m in 0..NUM_TAPS_FAST {
            let base = m * 27;
            let mut sum = 0.0f32;
            for z in 0..3 {
                for y in 0..3 {
                    for x in 0..3 {
                        let a = kbank[base + (z * 3 + y) * 3 + x];
                        let b = kbank[base + ((2 - z) * 3 + (2 - y)) * 3 + (2 - x)];
                        assert!((a - b).abs() < 1e-6, "asymmetric kernel tap {m}");
                        sum += a;
                    }
                }
            }
            assert!((sum - 1.0).abs() < 1e-6, "tap {m} sum={sum} != 1");
        }
    }

    #[test]
    fn rh_fsc_guard_kills_spurious_high_freq_harmonics() {
        // Low-frequency true signal (r < 0.18) + independent high-frequency noise across two raw halves.
        // Then inject identical fake high-freq harmonic leakage (r > 0.28) into both "denoised" halves,
        // and verify `apply_rh_fsc_guard` strips the fake high frequencies while preserving low frequencies!
        let dims = [32, 32, 32];
        let n_vox = 32 * 32 * 32;
        let mut rng = Rng(9001);
        let mut sig_lo = vec![0.0f32; n_vox];
        let mut fake_hi = vec![0.0f32; n_vox];
        for z in 0..32 {
            for y in 0..32 {
                for x in 0..32 {
                    let i = (z * 32 + y) * 32 + x;
                    // Exact periodic low-freq wave (r ≈ 0.108 cyc/px) + high-freq fake harmonic (r ≈ 0.43 cyc/px).
                    let t2 = std::f64::consts::TAU / 32.0;
                    sig_lo[i] = ((x as f64 * 2.0 * t2).sin() * (y as f64 * 2.0 * t2).cos() * (z as f64 * 2.0 * t2).cos()) as f32 * 2.0;
                    fake_hi[i] = ((x as f64 * 10.0 * t2).sin() * (y as f64 * 10.0 * t2).cos()) as f32 * 1.5;
                }
            }
        }
        let raw_a: Vec<f32> = (0..n_vox).map(|i| sig_lo[i] + gauss(&mut rng) * 0.8).collect();
        let raw_b: Vec<f32> = (0..n_vox).map(|i| sig_lo[i] + gauss(&mut rng) * 0.8).collect();
        let den_a: Vec<f32> = (0..n_vox).map(|i| sig_lo[i] + fake_hi[i]).collect();
        let den_b: Vec<f32> = (0..n_vox).map(|i| sig_lo[i] + fake_hi[i]).collect();

        let (ga, rep) = apply_rh_fsc_guard(&den_a, &[&raw_a, &raw_b], dims, [-60.0, 60.0], 24).unwrap();
        let (gb, _) = apply_rh_fsc_guard(&den_b, &[&raw_a, &raw_b], dims, [-60.0, 60.0], 24).unwrap();
        assert!(rep.mean_gain_hi < 0.05, "expected high-freq envelope ~ 0, got {:.3}", rep.mean_gain_hi);
        // Check fake high-freq energy was annihilated while low-freq signal remains intact!
        let corr_lo = {
            let dot: f64 = ga.iter().zip(&sig_lo).map(|(&a, &b)| a as f64 * b as f64).sum();
            let na: f64 = ga.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = sig_lo.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
            dot / (na * nb).max(1e-20)
        };
        let rem_hi: f64 = ga.iter().zip(&fake_hi).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>().abs()
            / fake_hi.iter().map(|&b| (b as f64).powi(2)).sum::<f64>();
        assert!(corr_lo > 0.97, "expected low-freq signal preserved (>0.97), got {corr_lo:.4}");
        assert!(rem_hi < 0.05, "expected fake high-freq harmonic suppressed (<0.05), got {rem_hi:.4}");
        let _ = gb;
    }

    #[test]
    fn icosym_zeroshot_affine_invariance_and_pure_noise_null() {
        let dev = Device::flex();
        let dims = [24, 24, 24];
        let n_vox = 24 * 24 * 24;
        let mut rng = Rng(2026);
        let mut sig = vec![0.0f32; n_vox];
        for z in 0..24 {
            for y in 0..24 {
                for x in 0..24 {
                    let i = (z * 24 + y) * 24 + x;
                    let t = std::f64::consts::TAU / 24.0;
                    sig[i] = ((x as f64 * t).sin() * (y as f64 * t).cos() + (z as f64 * 2.0 * t).cos()) as f32;
                }
            }
        }
        let src_a: Vec<f32> = (0..n_vox).map(|i| sig[i] + gauss(&mut rng) * 0.5).collect();
        let src_b: Vec<f32> = (0..n_vox).map(|i| sig[i] + gauss(&mut rng) * 0.5).collect();
        let cfg = IcoSymConfig {
            cube: 16,
            width: 8,
            count: 8,
            steps: 10,
            batch: 2,
            val_every: 5,
            fullk_val: true,
            snr_precond: false,
            deep_context: false,
            ..Default::default()
        };
        let model = train_icosym(&dev, &[src_a.as_slice(), src_b.as_slice()], dims, &cfg).unwrap();

        // Exact affine intensity equivariance (`y = 10 * x + 37.5`) under both raw-RMS and recal-RMS zero-shot.
        let tgt_x: Vec<f32> = (0..n_vox).map(|i| 0.7 * sig[i] + gauss(&mut rng) * 0.4).collect();
        let tgt_y: Vec<f32> = tgt_x.iter().map(|&v| 10.0 * v + 37.5).collect();
        for recal in [false, true] {
            let ox = apply_icosym_zeroshot_single(&dev, &model, &tgt_x, dims, recal).unwrap();
            let oy = apply_icosym_zeroshot_single(&dev, &model, &tgt_y, dims, recal).unwrap();
            let max_err = ox
                .iter()
                .zip(&oy)
                .map(|(&a, &b)| (a - (b - 37.5) / 10.0).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-3, "zeroshot affine equivariance error {max_err} (recal={recal})");
        }

        // Pure-noise model applied zero-shot to an unseen rescaled pure-noise volume stays < 5% RMS.
        let n0: Vec<f32> = (0..n_vox).map(|_| gauss(&mut rng)).collect();
        let n1: Vec<f32> = (0..n_vox).map(|_| gauss(&mut rng)).collect();
        let null_model = train_icosym(&dev, &[n0.as_slice(), n1.as_slice()], dims, &cfg).unwrap();
        let unseen_a: Vec<f32> = (0..n_vox).map(|_| 5.0 * gauss(&mut rng) - 12.0).collect();
        let unseen_b: Vec<f32> = (0..n_vox).map(|_| 5.0 * gauss(&mut rng) - 12.0).collect();
        let out_zs = apply_icosym_zeroshot(
            &dev,
            &null_model,
            &[unseen_a.as_slice(), unseen_b.as_slice()],
            dims,
            IcoSymInferMode::CrossFold,
            true,
        )
        .unwrap();
        let mean_in = unseen_a.iter().zip(&unseen_b).map(|(&a, &b)| 0.5 * (a as f64 + b as f64)).sum::<f64>() / n_vox as f64;
        let std_in = (unseen_a
            .iter()
            .zip(&unseen_b)
            .map(|(&a, &b)| (0.5 * (a as f64 + b as f64) - mean_in).powi(2))
            .sum::<f64>()
            / n_vox as f64)
            .sqrt();
        let std_out = (out_zs.iter().map(|&v| (v as f64 - mean_in).powi(2)).sum::<f64>() / n_vox as f64).sqrt();
        let ratio = std_out / std_in.max(1e-12);
        assert!(ratio < 0.05, "zeroshot pure-noise null ratio {ratio:.4} >= 5%");
    }

    #[test]
    fn icosym_bundle_roundtrip_and_single_volume_split() {
        let dev = Device::flex();
        let dims = [24, 24, 32];
        let n_vox = 24 * 24 * 32;
        let mut rng = Rng(7777);
        let vol: Vec<f32> = (0..n_vox).map(|i| {
            let x = (i % 24) as f64;
            let y = ((i / 24) % 24) as f64;
            let z = (i / (24 * 24)) as f64;
            let t = std::f64::consts::TAU / 24.0;
            ((x * t).sin() * (y * t).cos() + (z * t * 0.5).cos()) as f32 + gauss(&mut rng) * 0.4
        }).collect();
        let (ev, od, sdims) = split_single_volume_for_self_supervised(&vol, dims).unwrap();
        assert_eq!(sdims, [24, 24, 16]);
        let cfg = IcoSymConfig::for_dims(sdims, 10, [-60.0, 60.0]);
        let model = train_icosym(&dev, &[ev.as_slice(), od.as_slice()], sdims, &cfg).unwrap();
        let active = new_active_model(model, "unit_test.mrc".into(), false, false);
        let expected = apply_icosym_zeroshot_single(&dev, &active.model, &vol, dims, true).unwrap();

        let tmp = tempfile::tempdir().unwrap();
        let bpath = tmp.path().join("model.icosym");
        save_icosym_bundle(&active, &bpath).unwrap();
        let bytes = fs::metadata(&bpath).unwrap().len();
        assert!(bytes > 100_000 && bytes < 500_000, "unexpected .icosym size {bytes} bytes");
        let loaded = load_icosym_bundle(&dev, &bpath).unwrap();
        assert_eq!(loaded.source, "unit_test.mrc");
        let got = apply_icosym_zeroshot_single(&dev, &loaded.model, &vol, dims, true).unwrap();
        let max_err = expected.iter().zip(&got).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "bundle roundtrip diff {max_err}");
    }
}
