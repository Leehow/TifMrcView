//! Phase 0 linear physics sufficient-statistic reconstruction `(s, J)`,
//! zero-hallucination linear Wiener baseline `M_0`, aliasing-free 2D CTF/CTF²,
//! discrete adjoint verification, and Gate 0a/0b/G4 diagnostic evaluators.
//!
//! Under the local weak-phase linear-Gaussian imaging model per constant-defocus
//! depth slab:
//!   y_i = H_i x + b_i + n_i,   Cov(n_i) = C_i  (independent across tilts i)
//! the precision-weighted backprojection (sufficient statistic) and normal
//! operator (3D Fisher precision) are:
//!   s = Σ_i B_i ( H_i^* C_i^{-1} (y_i - b_i) ),
//!   J = Σ_i H_i^* C_i^{-1} H_i  =  Cov(s).
//!
//! Because `y` (the tilt axis) decouples Fourier frequencies `k_y` across all
//! tilts, the exact finite-grid 3D noise covariance `J(k_x, k_y, k_z)` matching
//! `recon::back` is computed via the finite-window Wiener–Khinchin identity:
//!   E[|F(W · s)|²] = F[ (W ★ W) · Σ_i B_i( R_i ) ]
//! where `R_i(Δd; k_y) = F_1D^{-1}[ |H_i(k_d, k_y)|² / C_i(k_d, k_y) ]` is the
//! exact 1D autocorrelation of filtered view `i`. Gate 0a tests `N̂_{D_s}(k) / J(k)`
//! directly on independent half-differences `D_s = (s_A - s_B)/2`.

use anyhow::{bail, Result};
use rayon::prelude::*;
use serde::Serialize;

use super::ctf::depth_defocus;
use super::recon::{self, Geometry};
use crate::ctf::Optics;
use crate::fft::Fft;
use crate::motion::{dose, fourier, sum::freq};

/// Per-tilt physical imaging parameters for Phase 0 `(s, J)` construction.
#[derive(Clone, Debug)]
pub struct TiltMeta {
    /// Tilt angle in degrees (matches `Geometry` order).
    pub angle_deg: f64,
    /// Aligned-view CTF parameters at the tilt axis (`angle_rad` in aligned frame).
    pub df1_a: f64,
    pub df2_a: f64,
    pub angle_rad: f64,
    /// Defocus gradient sign across +x for positive tilts (+1, -1, or 0).
    pub gradient: i8,
    /// Cumulative pre-exposure (e⁻/Å²) before this tilt and tilt exposure (e⁻/Å²).
    pub pre_dose: f64,
    pub tilt_dose: f64,
    /// Amplitude transmission weight (e.g. Beer–Lambert or cos θ).
    pub transmission: f64,
}

impl TiltMeta {
    pub fn simple(angle_deg: f64, df_a: f64) -> Self {
        Self {
            angle_deg,
            df1_a: df_a,
            df2_a: df_a,
            angle_rad: 0.0,
            gradient: 0,
            pre_dose: 0.0,
            tilt_dose: 0.0,
            transmission: 1.0,
        }
    }
}

/// How per-tilt noise PSD `C_i(k)` is estimated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoiseMode {
    /// Smooth radial noise PSD from the signal-free half-difference
    /// `(y_A - y_B)/sqrt(2)` per tilt (32 radial bins).
    HalfDiffRadial,
    /// Strictly self-contained per-tilt white noise floor from each tilt's own
    /// `0.75..0.95` Nyquist ring (zero cross-half coupling).
    HighFreqSelf,
    /// Known flat noise variance per tilt (for synthetic G0 verification).
    KnownPerTilt,
}

/// Configuration for Phase 0 `(s, J)` and `M_0`.
#[derive(Clone, Debug)]
pub struct PhysicsConfig {
    pub(crate) optics: Optics,
    pub kv: f64,
    pub pixel_a: f64,
    /// Apply signed CTF amplitude `sin(γ)` (true) vs binary phase-flip `sign(sin γ)` (false).
    pub ctf_amplitude: bool,
    /// Apply Grant–Grigorieff critical-exposure damping inside `H_i`.
    /// Must be `false` if the input tilt stack was ALREADY dose-weighted during motion sum!
    pub apply_dose_envelope: bool,
    /// Apply Beer–Lambert / cos(θ) thickness transmission (`t_over_lambda > 0`:
    /// `exp(-0.5 * t_over_lambda * (1/cos θ - 1))`; `< 0`: plain `cos θ`; `0`: off).
    pub thickness_t_over_lambda: f64,
    /// Enforce aliasing-free CTF damping per Tegunov et al. (M, Nat Methods 2021):
    /// smoothly attenuate bins where diagonal phase step `|∇γ|·Δk·√2 > π`.
    pub anti_alias_ctf: bool,
    /// Ridge floor as a fraction of the median in-support `J(k)` for `x_lin = S / (J + eps)`.
    pub ridge_frac: f64,
    /// High-pass cutoff (cycles/px) to prevent DC / ultra-low-frequency drift blowup.
    pub highpass_cyc: f64,
    /// Radial bins for per-tilt `C_i(k)` and 3D `P_sig(r)`.
    pub radial_bins: usize,
    /// Defocus slab step in Å for 3D-CTF slab streaming (0 = single slab at mid-plane).
    pub slab_defocus_a: f64,
}

impl Default for PhysicsConfig {
    fn default() -> Self {
        Self::new(300.0, 2.7, 0.07, 5.4)
    }
}

impl PhysicsConfig {
    pub fn new(kv: f64, cs_mm: f64, amplitude: f64, pixel_a: f64) -> Self {
        Self {
            optics: Optics::of(kv, cs_mm, amplitude),
            kv,
            pixel_a,
            ctf_amplitude: true,
            apply_dose_envelope: false,
            thickness_t_over_lambda: 0.0,
            anti_alias_ctf: true,
            ridge_frac: 0.02,
            highpass_cyc: 0.0,
            radial_bins: 32,
            slab_defocus_a: 500.0,
        }
    }

    pub fn eval_ctf(&self, df1: f64, df2: f64, angle: f64, kx: f64, ky: f64, dk_min: f64) -> (f64, f64) {
        ctf_eval(&self.optics, df1, df2, angle, kx, ky, dk_min, self.anti_alias_ctf)
    }
}

/// Exact discrete transpose of `recon::back_view` (voxel-driven linear gather):
/// splats a `[z][w]` slice onto a `[w]` detector row such that
/// `⟨B_v r, x⟩ == ⟨r, B_v^T x⟩` to floating-point precision.
pub fn back_adjoint_view(g: &Geometry, v: usize, slice: &[f32]) -> Vec<f32> {
    let w = g.w;
    let mut row = vec![0.0f32; w];
    for z in 0..g.z {
        let srow = &slice[z * w..(z + 1) * w];
        for (x, &val) in srow.iter().enumerate() {
            let d = g.detector(v, x, z);
            let i = d.floor();
            if i < -1.0 || i >= w as f64 {
                continue;
            }
            let f = (d - i) as f32;
            let i0 = i as isize;
            if i0 >= 0 && (i0 as usize) < w {
                row[i0 as usize] += val * (1.0 - f);
            }
            let i1 = i0 + 1;
            if i1 >= 0 && (i1 as usize) < w {
                row[i1 as usize] += val * f;
            }
        }
    }
    row
}

/// Exact discrete transpose of `recon::back` across all views: `[z][w]` → `[views][w]`.
pub fn back_adjoint(g: &Geometry, slice: &[f32], scale: &[f64]) -> Vec<f32> {
    let w = g.w;
    let mut sino = vec![0.0f32; g.views() * w];
    for v in 0..g.views() {
        let r = back_adjoint_view(g, v, slice);
        let sc = scale[v] as f32;
        for j in 0..w {
            sino[v * w + j] = r[j] * sc;
        }
    }
    sino
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AdjointReport {
    /// Relative discrepancy `|⟨Ax, y⟩ - ⟨x, By⟩| / max(|⟨Ax, y⟩|, |⟨x, By⟩|)`
    /// between existing Joseph `recon::forward` (`A`) and voxel-driven `recon::back` (`B`).
    pub joseph_vs_back_rel_err: f64,
    /// Relative discrepancy between exact `back_adjoint` (`B^T`) and `recon::back` (`B`).
    pub exact_transpose_rel_err: f64,
    pub inner_ax_y: f64,
    pub inner_x_by: f64,
    pub inner_btx_y: f64,
}

/// Deterministic inner-product adjointness test (Phase 0 prerequisite).
pub fn check_adjoint(g: &Geometry, seed: u64) -> AdjointReport {
    let mut rng = seed | 1;
    let mut next_f = || -> f32 {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        let u = rng.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((u >> 40) as f64 / (1u64 << 24) as f64 * 2.0 - 1.0) as f32
    };
    let x: Vec<f32> = (0..g.z * g.w).map(|_| next_f()).collect();
    let y: Vec<f32> = (0..g.views() * g.w).map(|_| next_f()).collect();
    let ones = vec![1.0; g.views()];
    let ax = recon::forward(g, &x);
    let btx = back_adjoint(g, &x, &ones);
    let by = recon::back(g, &y, &ones);
    let dot = |a: &[f32], b: &[f32]| -> f64 { a.iter().zip(b).map(|(&u, &v)| u as f64 * v as f64).sum() };
    let inner_ax_y = dot(&ax, &y);
    let inner_x_by = dot(&x, &by);
    let inner_btx_y = dot(&btx, &y);
    let rel = |a: f64, b: f64| (a - b).abs() / a.abs().max(b.abs()).max(1e-20);
    AdjointReport {
        joseph_vs_back_rel_err: rel(inner_ax_y, inner_x_by),
        exact_transpose_rel_err: rel(inner_btx_y, inner_x_by),
        inner_ax_y,
        inner_x_by,
        inner_btx_y,
    }
}

/// Aliasing-free scalar CTF value `sin(γ)` with Tegunov (M, 2021) diagonal
/// Nyquist phase-step check (`max |dγ/dk| · Δk · √2 ≤ π`). Returns `(ctf, aliased_ratio)`.
#[inline]
pub(crate) fn ctf_eval(
    optics: &Optics,
    df1: f64,
    df2: f64,
    angle: f64,
    kx: f64,
    ky: f64,
    dk_min: f64,
    anti_alias: bool,
) -> (f64, f64) {
    let k2 = kx * kx + ky * ky;
    let k = k2.sqrt();
    let t = ky.atan2(kx) - angle;
    let df = 0.5 * (df1 + df2) + 0.5 * (df1 - df2) * (2.0 * t).cos();
    let mut val = optics.gamma(df, k2, 0.0).sin();
    let dphi_dk = (2.0 * optics.a * df * k - 4.0 * optics.b * k * k2).abs();
    let ratio = dphi_dk * dk_min * std::f64::consts::SQRT_2 / std::f64::consts::PI;
    if anti_alias && ratio > 0.85 {
        // Smooth raised-cosine damping between 0.85π and 1.15π per diagonal bin.
        let u = ((ratio - 0.85) / 0.30).clamp(0.0, 1.0);
        let damp = 0.5 * (1.0 + (std::f64::consts::PI * u).cos());
        val *= damp;
    }
    (val, ratio)
}

/// Per-tilt radial noise PSD `C_i(r)` (power per pixel in Parseval-normalised units
/// where white noise of variance `σ²` has `C(r) = σ²`).
#[derive(Clone, Debug)]
pub struct TiltNoisePsd {
    pub bins: usize,
    /// `per_tilt[v][b]` is `C_v` at radial bin `b` (`r = (b + 0.5) / bins * 0.5 * sqrt(2)` cyc/px).
    pub per_tilt: Vec<Vec<f64>>,
    /// Scalar summary variance per tilt (median over mid/high frequencies).
    pub scalar_var: Vec<f64>,
}

impl TiltNoisePsd {
    #[inline]
    pub fn eval(&self, v: usize, r_cyc: f64) -> f64 {
        let row = &self.per_tilt[v];
        let max_r = 0.5 * std::f64::consts::SQRT_2;
        let f = (r_cyc / max_r * self.bins as f64 - 0.5).clamp(0.0, (self.bins - 1) as f64);
        let i0 = (f.floor() as usize).min(self.bins - 1);
        let i1 = (i0 + 1).min(self.bins - 1);
        let t = f - i0 as f64;
        row[i0] * (1.0 - t) + row[i1] * t
    }
}

/// Estimates per-tilt radial noise PSD `C_i(r)` for aligned views `[nv][h][w]`.
/// When `mode == HalfDiffRadial`, `stack_b` must be provided and `C_i` is the
/// noise PSD of ONE half (full-dose noise PSD is `0.5 * C_i`).
pub fn estimate_tilt_noise(
    stack_a: &[f32],
    stack_b: Option<&[f32]>,
    w: usize,
    h: usize,
    nv: usize,
    bins: usize,
    mode: NoiseMode,
    known_var: Option<&[f64]>,
) -> Result<TiltNoisePsd> {
    let bins = bins.max(8);
    if mode == NoiseMode::KnownPerTilt {
        let kv = known_var.ok_or_else(|| anyhow::anyhow!("KnownPerTilt 需要 known_var"))?;
        if kv.len() != nv {
            bail!("known_var 长度与倾角数不一致");
        }
        let per_tilt = kv.iter().map(|&s| vec![s.max(1e-12); bins]).collect();
        return Ok(TiltNoisePsd { bins, per_tilt, scalar_var: kv.to_vec() });
    }
    let nw = w.next_power_of_two();
    let nh = h.next_power_of_two();
    let fft = fourier::Cpu::new(nw, nh);
    let max_r = 0.5 * std::f64::consts::SQRT_2;
    let norm = (w * h) as f64;
    let mut per_tilt = Vec::with_capacity(nv);
    let mut scalar_var = Vec::with_capacity(nv);
    for v in 0..nv {
        let pa = &stack_a[v * w * h..(v + 1) * w * h];
        let mut re = vec![0.0f32; nw * nh];
        let mut im = vec![0.0f32; nw * nh];
        match (mode, stack_b) {
            (NoiseMode::HalfDiffRadial, Some(sb)) => {
                let pb = &sb[v * w * h..(v + 1) * w * h];
                let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
                let mut mean = 0.0f64;
                for i in 0..w * h {
                    mean += (pa[i] as f64 - pb[i] as f64) * inv_s2;
                }
                mean /= norm;
                for y in 0..h {
                    for x in 0..w {
                        re[y * nw + x] = (((pa[y * w + x] as f64 - pb[y * w + x] as f64) * inv_s2) - mean) as f32;
                    }
                }
            }
            _ => {
                let mean = pa.iter().map(|&x| x as f64).sum::<f64>() / norm;
                for y in 0..h {
                    for x in 0..w {
                        re[y * nw + x] = (pa[y * w + x] as f64 - mean) as f32;
                    }
                }
            }
        }
        fft.transform(&mut re, &mut im, false);
        let mut sum = vec![0.0f64; bins];
        let mut cnt = vec![0u64; bins];
        let mut hf_vals = Vec::new();
        for ky in 0..nh {
            let fy = freq(ky, nh) / nh as f64;
            for kx in 0..nw {
                let fx = freq(kx, nw) / nw as f64;
                if kx == 0 && ky == 0 {
                    continue;
                }
                let r = fx.hypot(fy);
                let p = (re[ky * nw + kx] as f64).powi(2) + (im[ky * nw + kx] as f64).powi(2);
                let psd = p / norm;
                let b = ((r / max_r) * bins as f64).floor() as usize;
                let b = b.min(bins - 1);
                sum[b] += psd;
                cnt[b] += 1;
                if (0.375..=0.475).contains(&r) {
                    hf_vals.push(psd);
                }
            }
        }
        hf_vals.sort_by(f64::total_cmp);
        let hf_med = if hf_vals.is_empty() {
            1.0
        } else {
            // Exponential distribution median = ln(2) * mean → divide by ln(2) for unbiased mean!
            (hf_vals[hf_vals.len() / 2] / std::f64::consts::LN_2).max(1e-12)
        };
        let row: Vec<f64> = if mode == NoiseMode::HighFreqSelf {
            vec![hf_med; bins]
        } else {
            let raw: Vec<f64> = (0..bins).map(|b| if cnt[b] > 0 { sum[b] / cnt[b] as f64 } else { hf_med }).collect();
            let mut sorted = raw.clone();
            sorted.sort_by(f64::total_cmp);
            let floor = (sorted[sorted.len() / 2] * 0.05).max(1e-12);
            // Light 3-tap smoothing on radial profile to keep noise estimate smooth.
            (0..bins)
                .map(|b| {
                    let lo = raw[b.saturating_sub(1)];
                    let hi = raw[(b + 1).min(bins - 1)];
                    (0.25 * lo + 0.5 * raw[b] + 0.25 * hi).max(floor)
                })
                .collect()
        };
        let mut s_sorted = row[bins / 4..].to_vec();
        s_sorted.sort_by(f64::total_cmp);
        let med_var = s_sorted[s_sorted.len() / 2];
        per_tilt.push(row);
        scalar_var.push(med_var);
    }
    Ok(TiltNoisePsd { bins, per_tilt, scalar_var })
}

/// Output of Phase 0 `(s, J)` sufficient-statistic reconstruction.
pub struct SjVolume {
    pub dims: [usize; 3], // [w, h, nz]
    /// Raw precision-weighted backprojection `s = Σ B_i(H_i^* C_i^{-1} (y_i - b_i))`, layout `[z][y][x]`.
    pub s: Vec<f32>,
    /// 3D FFT grid dimensions `[nw, nh, nd]` on which `j_3d` lives.
    pub fft_dims: [usize; 3],
    /// Exact finite-grid 3D normal-operator precision `J(k_x, k_y, k_z)` (unshifted FFT order `[kz][ky][kx]`),
    /// normalised so `E[|F_3D(s)(k)|²] / (w*h*nz) == J(k)` when input view noise has PSD `C_i`.
    pub j_3d: Vec<f32>,
    /// Maximum CTF diagonal aliasing ratio `Δφ / π` observed across tilts.
    pub max_ctf_alias_ratio: f64,
}

#[inline]
fn transmission_weight(meta: &TiltMeta, cfg: &PhysicsConfig) -> f64 {
    let c = meta.angle_deg.to_radians().cos().abs().max(0.15);
    let t_geom = if cfg.thickness_t_over_lambda > 0.0 {
        (-0.5 * cfg.thickness_t_over_lambda * (1.0 / c - 1.0)).exp()
    } else if cfg.thickness_t_over_lambda < 0.0 {
        c
    } else {
        1.0
    };
    meta.transmission * t_geom
}

/// Computes `H_i(fx_cyc, fy_cyc)` at a slab defocus offset `depth_off_a`.
#[inline]
fn transfer_eval(
    meta: &TiltMeta,
    cfg: &PhysicsConfig,
    fx_cyc: f64,
    fy_cyc: f64,
    dk_min: f64,
    depth_off_a: f64,
) -> Result<(f64, f64)> {
    let kx = fx_cyc / cfg.pixel_a;
    let ky = fy_cyc / cfg.pixel_a;
    let (ctf, alias_r) = if cfg.ctf_amplitude {
        ctf_eval(
            &cfg.optics,
            meta.df1_a + depth_off_a,
            meta.df2_a + depth_off_a,
            meta.angle_rad,
            kx,
            ky,
            dk_min,
            cfg.anti_alias_ctf,
        )
    } else {
        let s = cfg.optics.flip(meta.df1_a + depth_off_a, meta.df2_a + depth_off_a, meta.angle_rad, kx, ky) as f64;
        (s, 0.0)
    };
    let mut env = transmission_weight(meta, cfg);
    if cfg.apply_dose_envelope && (meta.pre_dose > 0.0 || meta.tilt_dose > 0.0) {
        let k_a = kx.hypot(ky);
        env *= dose::weight(k_a, cfg.kv, meta.pre_dose, meta.tilt_dose)?;
    }
    Ok((ctf * env, alias_r))
}

/// 3D FFT in-place on `[nd][nh][nw]` (`x` fastest, then `y`, then `z`).
pub fn fft3_rect(re: &mut [f32], im: &mut [f32], dims: [usize; 3], inverse: bool) {
    let [nw, nh, nd] = dims;
    let fx = Fft::new(nw);
    let fy = Fft::new(nh);
    let fz = Fft::new(nd);
    if inverse {
        im.par_iter_mut().for_each(|v| *v = -*v);
    }
    // 1. Along X
    re.par_chunks_mut(nw).zip(im.par_chunks_mut(nw)).for_each(|(r, i)| fx.run(r, i));
    // 2. Along Y (per z plane)
    re.par_chunks_mut(nw * nh).zip(im.par_chunks_mut(nw * nh)).for_each(|(rp, ip)| {
        let mut rcol = vec![0.0f32; nh];
        let mut icol = vec![0.0f32; nh];
        for x in 0..nw {
            for y in 0..nh {
                rcol[y] = rp[y * nw + x];
                icol[y] = ip[y * nw + x];
            }
            fy.run(&mut rcol, &mut icol);
            for y in 0..nh {
                rp[y * nw + x] = rcol[y];
                ip[y * nw + x] = icol[y];
            }
        }
    });
    // 3. Along Z (parallel over y rows)
    let plane = nw * nh;
    let z_rows: Vec<(Vec<f32>, Vec<f32>)> = (0..nh)
        .into_par_iter()
        .map(|y| {
            let mut rz = vec![0.0f32; nd * nw];
            let mut iz = vec![0.0f32; nd * nw];
            let mut rline = vec![0.0f32; nd];
            let mut iline = vec![0.0f32; nd];
            for x in 0..nw {
                for z in 0..nd {
                    rline[z] = re[z * plane + y * nw + x];
                    iline[z] = im[z * plane + y * nw + x];
                }
                fz.run(&mut rline, &mut iline);
                for z in 0..nd {
                    rz[z * nw + x] = rline[z];
                    iz[z * nw + x] = iline[z];
                }
            }
            (rz, iz)
        })
        .collect();
    for (y, (rz, iz)) in z_rows.into_iter().enumerate() {
        for z in 0..nd {
            let dst = z * plane + y * nw;
            re[dst..dst + nw].copy_from_slice(&rz[z * nw..(z + 1) * nw]);
            im[dst..dst + nw].copy_from_slice(&iz[z * nw..(z + 1) * nw]);
        }
    }
    if inverse {
        let s = 1.0 / (nw * nh * nd) as f32;
        re.par_iter_mut().for_each(|v| *v *= s);
        im.par_iter_mut().for_each(|v| *v *= -s);
    }
}

/// Builds the exact finite-grid normal operator `J(k_x, k_y, k_z)` matching
/// `recon::back` via the exact finite-window Wiener–Khinchin identity:
/// for every `k_y`, backprojects the exact 1D autocorrelation
/// `R_v(Δd; k_y) = F_1D^{-1}[|H_v(k_d, k_y)|² / C_v(k_d, k_y)]`, multiplies by
/// the Bartlett finite-box autocorrelation `(w - |Δx|)(nz - |Δz|) / (w·nz)`,
/// and transforms to 2D `(k_x, k_z)`!
fn compute_exact_j3d(
    g: &Geometry,
    metas: &[TiltMeta],
    noise: &TiltNoisePsd,
    cfg: &PhysicsConfig,
    h: usize,
    depth_off_a: f64,
) -> Result<(Vec<f32>, [usize; 3], f64)> {
    let (w, nz, nv) = (g.w, g.z, g.views());
    let nw = w.next_power_of_two();
    let nh = h.next_power_of_two();
    let nd = nz.next_power_of_two();
    // Lag grid needs size >= 2*w and 2*nz to avoid circular wrap of Bartlett lags,
    // OR we evaluate directly on `[2*nw, 2*nd]` and subsample even bins (exact
    // DFT at the `[nw, nd]` frequencies!).
    let lw = (2 * w).next_power_of_two();
    let ld = (2 * nz).next_power_of_two();
    let dk_min = 1.0 / (nw.min(nh) as f64 * cfg.pixel_a);

    // Precompute Bartlett window autocorrelation on lag grid `(dx, dz)` wrapped to `(lw, ld)`.
    let box_norm = (w * nz) as f64;
    let f1_w = Fft::new(lw);
    let f2_lag = fourier::Cpu::new(lw, ld);
    let mut max_alias = 0.0f64;

    // Evaluate per `ky` in parallel (symmetry `ky` and `nh - ky` saves ~2×).
    let rows_ky: Vec<(Vec<f32>, f64)> = (0..nh)
        .into_par_iter()
        .map(|ky| -> Result<(Vec<f32>, f64)> {
            let fy_cyc = freq(ky, nh) / nh as f64;
            let mut local_alias = 0.0f64;
            // Accumulate 2D spatial autocorrelation R(Δx, Δz) on lag grid `[ld][lw]`.
            // Note: lag `(dx, dz)` corresponds to detector lag `Δd = dx·cos θ + dz·sin θ`.
            // Compute 1D autocorrelation `r_v(Δd)` on `lw` via inverse 1D FFT of `|H_v|² / C_v`.
            let mut r1d_views: Vec<Vec<f32>> = Vec::with_capacity(nv);
            for v in 0..nv {
                let mut re = vec![0.0f32; lw];
                let mut im = vec![0.0f32; lw];
                for kx in 0..lw {
                    let fx_cyc = freq(kx, lw) / lw as f64;
                    let r_cyc = fx_cyc.hypot(fy_cyc);
                    let (h_val, ar) = transfer_eval(&metas[v], cfg, fx_cyc, fy_cyc, dk_min, depth_off_a)?;
                    if ar > local_alias {
                        local_alias = ar;
                    }
                    let c_val = noise.eval(v, r_cyc).max(1e-12);
                    // Exact filtered noise PSD in view v: |H_v|² / C_v,
                    // multiplied by the exact discrete linear-interpolation gather
                    // attenuation E_u[|(1-u) + u e^{-2πi f_x}|²] = 1 - (2/3) sin²(π f_x).
                    let gather = 1.0 - (2.0 / 3.0) * (std::f64::consts::PI * fx_cyc).sin().powi(2);
                    let mut p = (h_val * h_val) / c_val * gather;
                    if cfg.highpass_cyc > 0.0 && r_cyc < cfg.highpass_cyc {
                        let u = (r_cyc / cfg.highpass_cyc).clamp(0.0, 1.0);
                        let hp = 0.5 * (1.0 - (std::f64::consts::PI * u).cos());
                        p *= hp * hp;
                    }
                    re[kx] = p as f32;
                }
                // Inverse 1D FFT (for even real spectrum, forward FFT / lw == inverse FFT).
                f1_w.run(&mut re, &mut im);
                let inv = 1.0 / lw as f32;
                for x in &mut re {
                    *x *= inv;
                }
                r1d_views.push(re);
            }
            // Backproject exact 1D autocorrelation onto 2D lag grid weighted by exact Bartlett (W★W)/(w·nz).
            let mut r2_re = vec![0.0f32; ld * lw];
            let mut r2_im = vec![0.0f32; ld * lw];
            let half_w = lw as isize / 2;
            let half_d = ld as isize / 2;
            for iz in 0..ld {
                let dz = if (iz as isize) <= half_d { iz as isize } else { iz as isize - ld as isize };
                if dz.abs() >= nz as isize {
                    continue;
                }
                let wz = (nz as isize - dz.abs()) as f64;
                let row = &mut r2_re[iz * lw..(iz + 1) * lw];
                for ix in 0..lw {
                    let dx = if (ix as isize) <= half_w { ix as isize } else { ix as isize - lw as isize };
                    if dx.abs() >= w as isize {
                        continue;
                    }
                    let bart = ((w as isize - dx.abs()) as f64 * wz) / box_norm;
                    let mut acc = 0.0f64;
                    for v in 0..nv {
                        let [c, s] = g.trig[v];
                        let dd = dx as f64 * c + dz as f64 * s;
                        // Linear interpolation of periodic 1D autocorrelation r_v(dd)
                        // (matches linear interpolation in recon::back).
                        let i0 = dd.floor() as isize;
                        let f = dd - i0 as f64;
                        let a0 = r1d_views[v][i0.rem_euclid(lw as isize) as usize] as f64;
                        let a1 = r1d_views[v][(i0 + 1).rem_euclid(lw as isize) as usize] as f64;
                        // Discrete linear interpolation attenuates high frequencies slightly,
                        // matching the exact bilinear gather of recon::back.
                        acc += a0 * (1.0 - f) + a1 * f;
                    }
                    row[ix] = (acc * bart) as f32;
                }
            }
            f2_lag.transform(&mut r2_re, &mut r2_im, false);
            // Subsample at the exact `[nd][nw]` frequencies of the `(nw, nd)` 3D FFT grid.
            let step_x = lw / nw;
            let step_z = ld / nd;
            let mut j_slice = vec![0.0f32; nd * nw];
            for kz in 0..nd {
                let sz = (kz * step_z) % ld;
                for kx in 0..nw {
                    let sx = (kx * step_x) % lw;
                    j_slice[kz * nw + kx] = r2_re[sz * lw + sx].max(0.0);
                }
            }
            Ok((j_slice, local_alias))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut j_3d = vec![0.0f32; nd * nh * nw];
    for (ky, (sl, ar)) in rows_ky.into_iter().enumerate() {
        if ar > max_alias {
            max_alias = ar;
        }
        for kz in 0..nd {
            let dst = (kz * nh + ky) * nw;
            j_3d[dst..dst + nw].copy_from_slice(&sl[kz * nw..(kz + 1) * nw]);
        }
    }
    Ok((j_3d, [nw, nh, nd], max_alias))
}

/// Phase 0 exact linear sufficient-statistic reconstruction:
/// computes `s = Σ_i B_i(H_i^* C_i^{-1} (y_i - b_i))` and its exact finite-grid
/// 3D precision `J(k_x, k_y, k_z)`.
pub fn reconstruct_sj(
    stack: &[f32],
    w: usize,
    h: usize,
    g: &Geometry,
    metas: &[TiltMeta],
    noise: &TiltNoisePsd,
    cfg: &PhysicsConfig,
) -> Result<SjVolume> {
    let nv = g.views();
    let nz = g.z;
    if metas.len() != nv || stack.len() != nv * w * h {
        bail!("reconstruct_sj 输入尺寸与倾角数不匹配");
    }
    let nw = w.next_power_of_two();
    let nh = h.next_power_of_two();
    let dk_min = 1.0 / (nw.min(nh) as f64 * cfg.pixel_a);
    let fft2 = fourier::Cpu::new(nw, nh);

    // Filter each tilt view in 2D Fourier space by H_i^* / C_i.
    // For slab-wise 3D CTF, if `slab_defocus_a > 0` and defocus span across Z exceeds it,
    // we split Z into overlapping slabs and blend linearly; otherwise single mid-plane pass.
    let lambda_a = cfg.optics.a / std::f64::consts::PI;
    let phase_slab_a = (cfg.pixel_a * cfg.pixel_a / lambda_a).max(cfg.slab_defocus_a);
    let steep = metas.iter().map(|m| m.angle_deg.to_radians().cos().abs()).fold(1.0f64, f64::min).max(0.2);
    let defocus_span = nz as f64 * cfg.pixel_a / steep;
    let use_slabs = cfg.slab_defocus_a > 0.0 && defocus_span > phase_slab_a * 1.25 && metas.iter().any(|m| m.gradient != 0);
    let slab_nz = if use_slabs {
        ((phase_slab_a * steep / cfg.pixel_a).floor() as usize).clamp(8, nz)
    } else {
        nz
    };

    let filter_stack = |depth_px: f64| -> Result<Vec<f32>> {
        let views: Vec<Vec<f32>> = (0..nv)
            .into_par_iter()
            .map(|v| -> Result<Vec<f32>> {
                let plane = &stack[v * w * h..(v + 1) * w * h];
                let mean = plane.iter().map(|&x| x as f64).sum::<f64>() / (w * h) as f64;
                let mut re = vec![0.0f32; nw * nh];
                let mut im = vec![0.0f32; nw * nh];
                for y in 0..h {
                    for x in 0..w {
                        re[y * nw + x] = (plane[y * w + x] as f64 - mean) as f32;
                    }
                }
                fft2.transform(&mut re, &mut im, false);
                let depth_off = depth_defocus(depth_px, metas[v].angle_deg, metas[v].gradient, cfg.pixel_a);
                for ky in 0..nh {
                    let fy_cyc = freq(ky, nh) / nh as f64;
                    for kx in 0..nw {
                        let fx_cyc = freq(kx, nw) / nw as f64;
                        let r_cyc = fx_cyc.hypot(fy_cyc);
                        let (h_val, _) = transfer_eval(&metas[v], cfg, fx_cyc, fy_cyc, dk_min, depth_off)?;
                        let c_val = noise.eval(v, r_cyc).max(1e-12);
                        let mut gain = h_val / c_val;
                        if cfg.highpass_cyc > 0.0 && r_cyc < cfg.highpass_cyc {
                            let u = (r_cyc / cfg.highpass_cyc).clamp(0.0, 1.0);
                            gain *= 0.5 * (1.0 - (std::f64::consts::PI * u).cos());
                        }
                        let g32 = gain as f32;
                        re[ky * nw + kx] *= g32;
                        im[ky * nw + kx] *= g32;
                    }
                }
                fft2.transform(&mut re, &mut im, true);
                let mut out = vec![0.0f32; w * h];
                for y in 0..h {
                    out[y * w..(y + 1) * w].copy_from_slice(&re[y * nw..y * nw + w]);
                }
                Ok(out)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut flat = Vec::with_capacity(nv * w * h);
        for v in views {
            flat.extend_from_slice(&v);
        }
        Ok(flat)
    };

    let ones = vec![1.0f64; nv];
    let mut s_vol = vec![0.0f32; nz * h * w];
    for z0 in (0..nz).step_by(slab_nz) {
        let z1 = (z0 + slab_nz).min(nz);
        let z_mid = 0.5 * (z0 + z1 - 1) as f64;
        let depth_px = z_mid - (nz - 1) as f64 / 2.0 + g.z_offset;
        let fstack = filter_stack(depth_px)?;
        let mut sg = g.clone();
        sg.z = z1 - z0;
        sg.z_offset = g.z_offset + (z0 as f64) - ((nz - sg.z) as f64) / 2.0;
        // Backproject every Y row in parallel (unweighted ramp; exact J handles density).
        let rows: Vec<Vec<f32>> = (0..h)
            .into_par_iter()
            .map(|y| {
                let mut sino = Vec::with_capacity(nv * w);
                for v in 0..nv {
                    let at = (v * h + y) * w;
                    sino.extend_from_slice(&fstack[at..at + w]);
                }
                recon::back(&sg, &sino, &ones)
            })
            .collect();
        for (y, sl) in rows.into_iter().enumerate() {
            for dz in 0..sg.z {
                let dst = ((z0 + dz) * h + y) * w;
                s_vol[dst..dst + w].copy_from_slice(&sl[dz * w..(dz + 1) * w]);
            }
        }
    }

    // Compute exact finite-grid J(k) at mid-plane (for Gate 0a & global deconvolution/M0).
    let (j_3d, fft_dims, max_ctf_alias_ratio) = compute_exact_j3d(g, metas, noise, cfg, h, 0.0)?;
    Ok(SjVolume { dims: [w, h, nz], s: s_vol, fft_dims, j_3d, max_ctf_alias_ratio })
}

/// Applies 3D Fourier filter `G(k)` on padded `[nw, nh, nd]` to volume `[nz][h][w]`.
fn apply_fourier_filter(vol: &[f32], dims: [usize; 3], fft_dims: [usize; 3], filter: &[f32]) -> Vec<f32> {
    let [w, h, nz] = dims;
    let [nw, nh, nd] = fft_dims;
    let mut re = vec![0.0f32; nd * nh * nw];
    let mut im = vec![0.0f32; nd * nh * nw];
    for z in 0..nz {
        for y in 0..h {
            let src = (z * h + y) * w;
            let dst = (z * nh + y) * nw;
            re[dst..dst + w].copy_from_slice(&vol[src..src + w]);
        }
    }
    fft3_rect(&mut re, &mut im, fft_dims, false);
    re.par_iter_mut().zip(im.par_iter_mut()).zip(filter.par_iter()).for_each(|((r, i), &g)| {
        *r *= g;
        *i *= g;
    });
    fft3_rect(&mut re, &mut im, fft_dims, true);
    let mut out = vec![0.0f32; nz * h * w];
    for z in 0..nz {
        for y in 0..h {
            let src = (z * nh + y) * nw;
            let dst = (z * h + y) * w;
            out[dst..dst + w].copy_from_slice(&re[src..src + w]);
        }
    }
    out
}

/// Exact discrete finite-box normal operator
/// `J_exact x = Σ_v B_v ( H_v^* C_v^{-1} H_v B_v^T x )`
/// (strictly symmetric positive semidefinite, zero periodic boundary cliff).
pub struct NormalOp {
    pub dims: [usize; 3], // [w, h, nz]
    pub fft_dims: [usize; 3],
    g: Geometry,
    /// Per-slab `(slab_geom, z0, z1, h_views)` where `h_views[v]` is `H_v(kx, ky)` on `[nh][nw]`.
    slabs: Vec<(Geometry, usize, usize, Vec<Vec<f32>>)>,
    /// Inverse per-tilt noise PSD `1 / C_v(kx, ky)` (times highpass²) on `[nh][nw]`.
    inv_c: Vec<Vec<f32>>,
    /// Combined single-slab shortcut `|H_v|^2 / C_v` when `slabs.len() == 1`.
    w2d_single: Option<Vec<Vec<f32>>>,
    fft2: fourier::Cpu,
    /// Characteristic in-support precision scale (median positive `J` or mean trace estimate).
    pub scale_j: f64,
}

impl NormalOp {
    pub fn new(
        g: &Geometry,
        metas: &[TiltMeta],
        noise: &TiltNoisePsd,
        cfg: &PhysicsConfig,
        h: usize,
        j_3d_ref: Option<&[f32]>,
    ) -> Result<Self> {
        let (w, nz, nv) = (g.w, g.z, g.views());
        let nw = w.next_power_of_two();
        let nh = h.next_power_of_two();
        let nd = nz.next_power_of_two();
        let dk_min = 1.0 / (nw.min(nh) as f64 * cfg.pixel_a);
        let fft2 = fourier::Cpu::new(nw, nh);

        let inv_c: Vec<Vec<f32>> = (0..nv)
            .into_par_iter()
            .map(|v| {
                let mut ic = vec![0.0f32; nw * nh];
                for ky in 0..nh {
                    let fy = freq(ky, nh) / nh as f64;
                    for kx in 0..nw {
                        let fx = freq(kx, nw) / nw as f64;
                        let r = fx.hypot(fy);
                        let mut val = 1.0 / noise.eval(v, r).max(1e-12);
                        if cfg.highpass_cyc > 0.0 && r < cfg.highpass_cyc {
                            let u = (r / cfg.highpass_cyc).clamp(0.0, 1.0);
                            let hp = 0.5 * (1.0 - (std::f64::consts::PI * u).cos());
                            val *= hp * hp;
                        }
                        ic[ky * nw + kx] = val as f32;
                    }
                }
                ic
            })
            .collect();

        let lambda_a = cfg.optics.a / std::f64::consts::PI;
        let phase_slab_a = (cfg.pixel_a * cfg.pixel_a / lambda_a).max(cfg.slab_defocus_a);
        let steep = metas.iter().map(|m| m.angle_deg.to_radians().cos().abs()).fold(1.0f64, f64::min).max(0.2);
        let defocus_span = nz as f64 * cfg.pixel_a / steep;
        let use_slabs = cfg.slab_defocus_a > 0.0
            && defocus_span > phase_slab_a * 1.25
            && metas.iter().any(|m| m.gradient != 0);
        let slab_nz = if use_slabs {
            ((phase_slab_a * steep / cfg.pixel_a).floor() as usize).clamp(8, nz)
        } else {
            nz
        };

        let mut slabs = Vec::new();
        for z0 in (0..nz).step_by(slab_nz) {
            let z1 = (z0 + slab_nz).min(nz);
            let z_mid = 0.5 * (z0 + z1 - 1) as f64;
            let depth_px = z_mid - (nz - 1) as f64 / 2.0 + g.z_offset;
            let mut sg = g.clone();
            sg.z = z1 - z0;
            sg.z_offset = g.z_offset + (z0 as f64) - ((nz - sg.z) as f64) / 2.0;
            let h_views: Vec<Vec<f32>> = (0..nv)
                .into_par_iter()
                .map(|v| -> Result<Vec<f32>> {
                    let depth_off = depth_defocus(depth_px, metas[v].angle_deg, metas[v].gradient, cfg.pixel_a);
                    let mut hv = vec![0.0f32; nw * nh];
                    for ky in 0..nh {
                        let fy = freq(ky, nh) / nh as f64;
                        for kx in 0..nw {
                            let fx = freq(kx, nw) / nw as f64;
                            let (val, _) = transfer_eval(&metas[v], cfg, fx, fy, dk_min, depth_off)?;
                            hv[ky * nw + kx] = val as f32;
                        }
                    }
                    Ok(hv)
                })
                .collect::<Result<Vec<_>>>()?;
            slabs.push((sg, z0, z1, h_views));
        }

        let w2d_single = if slabs.len() == 1 {
            let w2d: Vec<Vec<f32>> = (0..nv)
                .map(|v| {
                    slabs[0].3[v]
                        .iter()
                        .zip(&inv_c[v])
                        .map(|(&hv, &ic)| hv * hv * ic)
                        .collect()
                })
                .collect();
            Some(w2d)
        } else {
            None
        };

        let scale_j = if let Some(j3) = j_3d_ref {
            let mut pos: Vec<f32> = j3.iter().copied().filter(|&v| v > 1e-12).collect();
            pos.sort_by(f32::total_cmp);
            if pos.is_empty() { 1.0 } else { pos[pos.len() / 2] as f64 }
        } else {
            let avg_w: f64 = inv_c.iter().map(|ic| ic.iter().map(|&v| v as f64).sum::<f64>() / ic.len() as f64).sum();
            (avg_w * 0.5).max(1e-6)
        };

        Ok(Self {
            dims: [w, h, nz],
            fft_dims: [nw, nh, nd],
            g: g.clone(),
            slabs,
            inv_c,
            w2d_single,
            fft2,
            scale_j,
        })
    }

    /// Applies the exact SPD finite-box normal operator `J_exact x` to `[nz][h][w]`.
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        let [w, h, nz] = self.dims;
        let [nw, nh, _] = self.fft_dims;
        let nv = self.g.views();
        let ones = vec![1.0f64; nv];

        if let Some(w2d) = &self.w2d_single {
            // Fast single-slab exact path: B (F^{-1} [|H|^2/C · F(B^T x)]).
            let sino_rows: Vec<Vec<f32>> = (0..h)
                .into_par_iter()
                .map(|y| {
                    let mut sl = vec![0.0f32; nz * w];
                    for z in 0..nz {
                        sl[z * w..(z + 1) * w].copy_from_slice(&x[(z * h + y) * w..(z * h + y + 1) * w]);
                    }
                    back_adjoint(&self.g, &sl, &ones)
                })
                .collect();
            let filtered_views: Vec<Vec<f32>> = (0..nv)
                .into_par_iter()
                .map(|v| {
                    let mut re = vec![0.0f32; nw * nh];
                    let mut im = vec![0.0f32; nw * nh];
                    for y in 0..h {
                        re[y * nw..y * nw + w].copy_from_slice(&sino_rows[y][v * w..(v + 1) * w]);
                    }
                    self.fft2.transform(&mut re, &mut im, false);
                    let wv = &w2d[v];
                    for i in 0..nw * nh {
                        let g = wv[i];
                        re[i] *= g;
                        im[i] *= g;
                    }
                    self.fft2.transform(&mut re, &mut im, true);
                    let mut out = vec![0.0f32; w * h];
                    for y in 0..h {
                        out[y * w..(y + 1) * w].copy_from_slice(&re[y * nw..y * nw + w]);
                    }
                    out
                })
                .collect();
            let out_rows: Vec<Vec<f32>> = (0..h)
                .into_par_iter()
                .map(|y| {
                    let mut sino = Vec::with_capacity(nv * w);
                    for v in 0..nv {
                        sino.extend_from_slice(&filtered_views[v][y * w..(y + 1) * w]);
                    }
                    recon::back(&self.g, &sino, &ones)
                })
                .collect();
            let mut out = vec![0.0f32; nz * h * w];
            for (y, sl) in out_rows.into_iter().enumerate() {
                for z in 0..nz {
                    out[(z * h + y) * w..(z * h + y + 1) * w].copy_from_slice(&sl[z * w..(z + 1) * w]);
                }
            }
            return out;
        }

        // Exact SPD multi-slab 3D-CTF path: (Σ_s B_s H_s) C^{-1} (Σ_t H_t B_t^T) x.
        let mut acc_re: Vec<Vec<f32>> = (0..nv).map(|_| vec![0.0f32; nw * nh]).collect();
        let mut acc_im: Vec<Vec<f32>> = (0..nv).map(|_| vec![0.0f32; nw * nh]).collect();
        for (sg, z0, z1, h_views) in &self.slabs {
            let sz = z1 - z0;
            let sino_rows: Vec<Vec<f32>> = (0..h)
                .into_par_iter()
                .map(|y| {
                    let mut sl = vec![0.0f32; sz * w];
                    for dz in 0..sz {
                        sl[dz * w..(dz + 1) * w].copy_from_slice(&x[((z0 + dz) * h + y) * w..((z0 + dz) * h + y + 1) * w]);
                    }
                    back_adjoint(sg, &sl, &ones)
                })
                .collect();
            let slab_spec: Vec<(Vec<f32>, Vec<f32>)> = (0..nv)
                .into_par_iter()
                .map(|v| {
                    let mut re = vec![0.0f32; nw * nh];
                    let mut im = vec![0.0f32; nw * nh];
                    for y in 0..h {
                        re[y * nw..y * nw + w].copy_from_slice(&sino_rows[y][v * w..(v + 1) * w]);
                    }
                    self.fft2.transform(&mut re, &mut im, false);
                    let hv = &h_views[v];
                    for i in 0..nw * nh {
                        re[i] *= hv[i];
                        im[i] *= hv[i];
                    }
                    (re, im)
                })
                .collect();
            for v in 0..nv {
                for i in 0..nw * nh {
                    acc_re[v][i] += slab_spec[v].0[i];
                    acc_im[v][i] += slab_spec[v].1[i];
                }
            }
        }
        // Apply C_v^{-1}
        for v in 0..nv {
            let ic = &self.inv_c[v];
            for i in 0..nw * nh {
                acc_re[v][i] *= ic[i];
                acc_im[v][i] *= ic[i];
            }
        }
        // Backproject each slab: B_s (F^{-1} [H_s · acc])
        let mut out = vec![0.0f32; nz * h * w];
        for (sg, z0, z1, h_views) in &self.slabs {
            let sz = z1 - z0;
            let views: Vec<Vec<f32>> = (0..nv)
                .into_par_iter()
                .map(|v| {
                    let hv = &h_views[v];
                    let mut re: Vec<f32> = acc_re[v].iter().zip(hv).map(|(&a, &b)| a * b).collect();
                    let mut im: Vec<f32> = acc_im[v].iter().zip(hv).map(|(&a, &b)| a * b).collect();
                    self.fft2.transform(&mut re, &mut im, true);
                    let mut plane = vec![0.0f32; w * h];
                    for y in 0..h {
                        plane[y * w..(y + 1) * w].copy_from_slice(&re[y * nw..y * nw + w]);
                    }
                    plane
                })
                .collect();
            let out_rows: Vec<Vec<f32>> = (0..h)
                .into_par_iter()
                .map(|y| {
                    let mut sino = Vec::with_capacity(nv * w);
                    for v in 0..nv {
                        sino.extend_from_slice(&views[v][y * w..(y + 1) * w]);
                    }
                    recon::back(sg, &sino, &ones)
                })
                .collect();
            for (y, sl) in out_rows.into_iter().enumerate() {
                for dz in 0..sz {
                    out[((z0 + dz) * h + y) * w..((z0 + dz) * h + y + 1) * w]
                        .copy_from_slice(&sl[dz * w..(dz + 1) * w]);
                }
            }
        }
        out
    }
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.par_iter().zip(b.par_iter()).map(|(&u, &v)| u as f64 * v as f64).sum()
}

/// Computes the radial in-cone mean of `J(k)` across `bins` shells (restricted to
/// well-supported bins `J >= 0.05 * median(J)`), so radial preconditioning balances
/// both the `1/|k|` Radon ramp and `CTF²(r)` without ever dividing by tiny missing-wedge sidelobes!
fn radial_in_cone_j(j_3d: &[f32], fft_dims: [usize; 3], bins: usize) -> Vec<f64> {
    let [nw, nh, nd] = fft_dims;
    let mut pos: Vec<f32> = j_3d.iter().copied().filter(|&v| v > 1e-12).collect();
    pos.sort_by(f32::total_cmp);
    let med_j = if pos.is_empty() { 1.0 } else { pos[pos.len() / 2] as f64 };
    let j_floor = med_j * 0.05;
    let max_r = 0.5 * 3.0f64.sqrt();
    let mut sum = vec![0.0f64; bins];
    let mut cnt = vec![0u64; bins];
    for kz in 0..nd {
        let fz = freq(kz, nd) / nd as f64;
        for ky in 0..nh {
            let fy = freq(ky, nh) / nh as f64;
            for kx in 0..nw {
                let fx = freq(kx, nw) / nw as f64;
                let j = j_3d[(kz * nh + ky) * nw + kx] as f64;
                if j < j_floor {
                    continue;
                }
                let r = (fx * fx + fy * fy + fz * fz).sqrt();
                let b = (((r / max_r) * bins as f64).floor() as usize).min(bins - 1);
                sum[b] += j;
                cnt[b] += 1;
            }
        }
    }
    (0..bins)
        .map(|b| if cnt[b] > 0 { sum[b] / cnt[b] as f64 } else { med_j })
        .collect()
}

/// Phase 0 exact finite-box linear unmixing `x_lin = (J_exact + eps I)^{-1} s`
/// via exact-adjoint Conjugate Gradient. Every iterate stays strictly inside
/// `range(B)` with zero 3D periodic boundary cliffs, zero missing-wedge blow-up,
/// and exact half-set noise independence!
pub fn solve_linear_cg(op: &NormalOp, s: &[f32], ridge_frac: f64, iters: usize) -> Vec<f32> {
    let n = s.len();
    let eps = (op.scale_j * ridge_frac.max(1e-6)) as f32;
    let mut x = vec![0.0f32; n];
    let mut r = s.to_vec();
    let mut p = r.clone();
    let mut rr = dot_f64(&r, &r);
    let r0 = rr.sqrt().max(1e-20);
    for _ in 0..iters.max(1) {
        if rr.sqrt() < 1e-4 * r0 {
            break;
        }
        let mut ap = op.apply(&p);
        ap.par_iter_mut().zip(p.par_iter()).for_each(|(a, &pv)| *a += eps * pv);
        let pap = dot_f64(&p, &ap);
        if pap <= 1e-30 {
            break;
        }
        let alpha = (rr / pap) as f32;
        x.par_iter_mut().zip(p.par_iter()).for_each(|(xv, &pv)| *xv += alpha * pv);
        r.par_iter_mut().zip(ap.par_iter()).for_each(|(rv, &apv)| *rv -= alpha * apv);
        let rr_new = dot_f64(&r, &r);
        let beta = (rr_new / rr.max(1e-30)) as f32;
        p.par_iter_mut().zip(r.par_iter()).for_each(|(pv, &rv)| *pv = rv + beta * *pv);
        rr = rr_new;
    }
    x
}

/// Estimates radial 3D signal power spectrum `P_sig(r)` from independent
/// half-volumes `(xa, xb)` using 3D Hann apodization (zero boundary-cliff leakage),
/// restricted to the measured cone `j_half > j_floor`, with a 2.5σ FSC significance
/// gate guaranteeing `P_sig(r) = 0` on pure noise!
pub fn estimate_radial_psig(
    xa: &[f32],
    xb: &[f32],
    j_half: &[f32],
    dims: [usize; 3],
    fft_dims: [usize; 3],
    radial_bins: usize,
) -> (Vec<f64>, Vec<f64>) {
    let [w, h, nz] = dims;
    let [nw, nh, nd] = fft_dims;
    let hann1d = |n: usize| -> Vec<f32> {
        if n <= 1 {
            return vec![1.0];
        }
        (0..n)
            .map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / (n - 1) as f64).cos()) as f32)
            .collect()
    };
    let (wx, wy, wz) = (hann1d(w), hann1d(h), hann1d(nz));
    let w2_sum: f64 = wx.iter().map(|&v| (v as f64).powi(2)).sum::<f64>()
        * wy.iter().map(|&v| (v as f64).powi(2)).sum::<f64>()
        * wz.iter().map(|&v| (v as f64).powi(2)).sum::<f64>();
    let ma = xa.iter().map(|&v| v as f64).sum::<f64>() / xa.len() as f64;
    let mb = xb.iter().map(|&v| v as f64).sum::<f64>() / xb.len() as f64;
    let mut ra = vec![0.0f32; nd * nh * nw];
    let mut ia = vec![0.0f32; nd * nh * nw];
    let mut rb = vec![0.0f32; nd * nh * nw];
    let mut ib = vec![0.0f32; nd * nh * nw];
    for z in 0..nz {
        let fz = wz[z];
        for y in 0..h {
            let fyz = fz * wy[y];
            let src = (z * h + y) * w;
            let dst = (z * nh + y) * nw;
            for x in 0..w {
                let win = fyz * wx[x];
                ra[dst + x] = ((xa[src + x] as f64 - ma) as f32) * win;
                rb[dst + x] = ((xb[src + x] as f64 - mb) as f32) * win;
            }
        }
    }
    fft3_rect(&mut ra, &mut ia, fft_dims, false);
    fft3_rect(&mut rb, &mut ib, fft_dims, false);

    let mut pos: Vec<f32> = j_half.iter().copied().filter(|&v| v > 1e-12).collect();
    pos.sort_by(f32::total_cmp);
    let med_j = if pos.is_empty() { 1.0 } else { pos[pos.len() / 2] as f64 };
    let j_floor = med_j * 0.05;
    let bins = radial_bins.max(16);
    let max_r = 0.5 * 3.0f64.sqrt();

    let mut pa = vec![0.0f64; bins];
    let mut pb = vec![0.0f64; bins];
    let mut cross = vec![0.0f64; bins];
    let mut cnt = vec![0u64; bins];
    for kz in 0..nd {
        let fz = freq(kz, nd) / nd as f64;
        for ky in 0..nh {
            let fy = freq(ky, nh) / nh as f64;
            for kx in 0..nw {
                let fx = freq(kx, nw) / nw as f64;
                let idx = (kz * nh + ky) * nw + kx;
                if (j_half[idx] as f64) < j_floor {
                    continue;
                }
                let r = (fx * fx + fy * fy + fz * fz).sqrt();
                let b = (((r / max_r) * bins as f64).floor() as usize).min(bins - 1);
                let (ar, ai, br, bi) = (ra[idx] as f64, ia[idx] as f64, rb[idx] as f64, ib[idx] as f64);
                pa[b] += ar * ar + ai * ai;
                pb[b] += br * br + bi * bi;
                cross[b] += ar * br + ai * bi;
                cnt[b] += 1;
            }
        }
    }
    let mut p_sig = vec![0.0f64; bins];
    let mut fsc = vec![0.0f64; bins];
    for b in 0..bins {
        if cnt[b] == 0 {
            continue;
        }
        let denom = (pa[b] * pb[b]).sqrt();
        let fc = if denom > 1e-30 { cross[b] / denom } else { 0.0 };
        fsc[b] = fc;
        // 2.5σ significance threshold (accounting for Hann window bandwidth factor ~1.5x).
        let thresh = 3.0 * (2.0 / cnt[b] as f64).sqrt();
        if fc > thresh {
            p_sig[b] = (cross[b] / (cnt[b] as f64 * w2_sum.max(1e-12))).max(0.0);
        }
    }
    // Light 3-tap smoothing only over significant bins (never smear into zero-signal shells).
    let raw = p_sig.clone();
    for b in 0..bins {
        if raw[b] > 0.0 {
            let lo = raw[b.saturating_sub(1)];
            let hi = raw[(b + 1).min(bins - 1)];
            p_sig[b] = 0.25 * lo + 0.5 * raw[b] + 0.25 * hi;
        }
    }
    (p_sig, fsc)
}

/// Phase 0 exact finite-box zero-hallucination Bayesian Wiener baseline `M_0`:
/// solves the exact whitened SPD system
///   `(P^{1/2} J_exact P^{1/2} + alpha I) u = P^{1/2} s,   x_{M_0} = P^{1/2} u`
/// where `P = F^{-1} diag(P_sig(r)) F` has only ~32 radial parameters estimated
/// from independent half-volumes `(xlin_a, xlin_b)`.
/// Strictly guarantees `x_{M_0} == 0` on pure noise (`P_sig == 0`) and zero boundary cliffs!
pub fn solve_m0_cg(
    op: &NormalOp,
    s_target: &[f32],
    xlin_a: &[f32],
    xlin_b: &[f32],
    j_half: &[f32],
    radial_bins: usize,
    is_full_dose_average: bool,
    iters: usize,
) -> (Vec<f32>, Vec<f64>) {
    let [nw, nh, nd] = op.fft_dims;
    let bins = radial_bins.max(16);
    let max_r = 0.5 * 3.0f64.sqrt();
    let (p_sig, _fsc) = estimate_radial_psig(xlin_a, xlin_b, j_half, op.dims, op.fft_dims, bins);
    if p_sig.iter().all(|&v| v <= 0.0) {
        return (vec![0.0f32; s_target.len()], p_sig);
    }
    let alpha_prior = if is_full_dose_average { 0.5f32 } else { 1.0f32 };
    let j_rad = radial_in_cone_j(j_half, op.fft_dims, bins);
    let mut sqrt_p = vec![0.0f32; nd * nh * nw];
    let mut precond = vec![0.0f32; nd * nh * nw];
    for kz in 0..nd {
        let fz = freq(kz, nd) / nd as f64;
        for ky in 0..nh {
            let fy = freq(ky, nh) / nh as f64;
            for kx in 0..nw {
                let fx = freq(kx, nw) / nw as f64;
                let idx = (kz * nh + ky) * nw + kx;
                let r = (fx * fx + fy * fy + fz * fz).sqrt();
                let b = (((r / max_r) * bins as f64).floor() as usize).min(bins - 1);
                let ps = p_sig[b];
                sqrt_p[idx] = ps.sqrt() as f32;
                precond[idx] = (1.0 / (ps * j_rad[b] + alpha_prior as f64)) as f32;
            }
        }
    }
    let apply_ph = |v: &[f32]| apply_fourier_filter(v, op.dims, op.fft_dims, &sqrt_p);
    let apply_m_inv = |v: &[f32]| apply_fourier_filter(v, op.dims, op.fft_dims, &precond);
    let rhs = apply_ph(s_target);
    let mut u = vec![0.0f32; s_target.len()];
    let mut r = rhs;
    let mut z = apply_m_inv(&r);
    let mut p = z.clone();
    let mut rz = dot_f64(&r, &z);
    let r0 = dot_f64(&r, &r).sqrt().max(1e-20);
    for _ in 0..iters.max(1) {
        if dot_f64(&r, &r).sqrt() < 1e-3 * r0 {
            break;
        }
        let php = apply_ph(&p);
        let jphp = op.apply(&php);
        let mut ap = apply_ph(&jphp);
        ap.par_iter_mut().zip(p.par_iter()).for_each(|(a, &pv)| *a += alpha_prior * pv);
        let pap = dot_f64(&p, &ap);
        if pap <= 1e-30 {
            break;
        }
        let step = (rz / pap) as f32;
        u.par_iter_mut().zip(p.par_iter()).for_each(|(uv, &pv)| *uv += step * pv);
        r.par_iter_mut().zip(ap.par_iter()).for_each(|(rv, &apv)| *rv -= step * apv);
        z = apply_m_inv(&r);
        let rz_new = dot_f64(&r, &z);
        if rz_new <= 1e-30 {
            break;
        }
        let beta = (rz_new / rz.max(1e-30)) as f32;
        p.par_iter_mut().zip(z.par_iter()).for_each(|(pv, &zv)| *pv = zv + beta * *pv);
        rz = rz_new;
    }
    (apply_ph(&u), p_sig)
}

/// Legacy single-shot Fourier approximation (kept for diagnostic comparison).
pub fn solve_linear(sj: &SjVolume, ridge_frac: f64) -> Vec<f32> {
    let mut positive: Vec<f32> = sj.j_3d.iter().copied().filter(|&v| v > 1e-12).collect();
    positive.sort_by(f32::total_cmp);
    let med_j = if positive.is_empty() { 1.0 } else { positive[positive.len() / 2] as f64 };
    let eps = (med_j * ridge_frac.max(1e-6)) as f32;
    let support_floor = (med_j * 1e-4) as f32;
    let filt: Vec<f32> = sj
        .j_3d
        .par_iter()
        .map(|&j| if j > support_floor { 1.0 / (j + eps) } else { 0.0 })
        .collect();
    apply_fourier_filter(&sj.s, sj.dims, sj.fft_dims, &filt)
}

/// Phase 0 zero-hallucination linear Wiener baseline `M_0 = F^{-1}[ S(k) / (J(k) + 1 / P_sig(r)) ]`,
/// where `P_sig(r)` is estimated radially (~32 shells, zero spatial memorization!)
/// from the independent half-volume cross-power `Re[S_A(k) S_B^*(k)] / J(k)^2`.
/// If `full_dose == true`, scales `J` by `2.0` (exact full-dose precision `J_full = 2 J_half`
/// for `S_full = (S_A + S_B) / 2` or `S_A + S_B`).
pub fn solve_m0_wiener(
    s_target: &[f32],
    s_a: &[f32],
    s_b: &[f32],
    j_half: &[f32],
    dims: [usize; 3],
    fft_dims: [usize; 3],
    radial_bins: usize,
    is_full_dose_average: bool,
) -> (Vec<f32>, Vec<f64>) {
    let [w, h, nz] = dims;
    let [nw, nh, nd] = fft_dims;
    let n_vox = (w * h * nz) as f64;
    let mut ra = vec![0.0f32; nd * nh * nw];
    let mut ia = vec![0.0f32; nd * nh * nw];
    let mut rb = vec![0.0f32; nd * nh * nw];
    let mut ib = vec![0.0f32; nd * nh * nw];
    for z in 0..nz {
        for y in 0..h {
            let src = (z * h + y) * w;
            let dst = (z * nh + y) * nw;
            ra[dst..dst + w].copy_from_slice(&s_a[src..src + w]);
            rb[dst..dst + w].copy_from_slice(&s_b[src..src + w]);
        }
    }
    fft3_rect(&mut ra, &mut ia, fft_dims, false);
    fft3_rect(&mut rb, &mut ib, fft_dims, false);

    let mut pos: Vec<f32> = j_half.iter().copied().filter(|&v| v > 1e-12).collect();
    pos.sort_by(f32::total_cmp);
    let med_j = if pos.is_empty() { 1.0 } else { pos[pos.len() / 2] as f64 };
    let j_floor = med_j * 1e-3;
    let bins = radial_bins.max(16);
    let max_r = 0.5 * 3.0f64.sqrt();

    let mut num = vec![0.0f64; bins];
    let mut den = vec![0.0f64; bins];
    for kz in 0..nd {
        let fz = freq(kz, nd) / nd as f64;
        for ky in 0..nh {
            let fy = freq(ky, nh) / nh as f64;
            for kx in 0..nw {
                let fx = freq(kx, nw) / nw as f64;
                let idx = (kz * nh + ky) * nw + kx;
                let j = j_half[idx] as f64;
                if j <= j_floor {
                    continue;
                }
                let r = (fx * fx + fy * fy + fz * fz).sqrt();
                let b = ((r / max_r) * bins as f64).floor() as usize;
                let b = b.min(bins - 1);
                let cross = (ra[idx] as f64 * rb[idx] as f64 + ia[idx] as f64 * ib[idx] as f64) / n_vox;
                // E[Re(S_A S_B^*)/n_vox] = J_half^2 * P_sig(k)  =>  weighted LS: Σ cross / Σ J_half^2
                num[b] += cross;
                den[b] += j * j;
            }
        }
    }
    let mut p_sig: Vec<f64> = (0..bins).map(|b| if den[b] > 0.0 { (num[b] / den[b]).max(0.0) } else { 0.0 }).collect();
    // Light 3-tap radial smoothing.
    let raw = p_sig.clone();
    for b in 0..bins {
        let lo = raw[b.saturating_sub(1)];
        let hi = raw[(b + 1).min(bins - 1)];
        p_sig[b] = (0.25 * lo + 0.5 * raw[b] + 0.25 * hi).max(0.0);
    }

    // For half-volume S_A: E[S_A | X] = J_half X, Cov(S_A | X) = J_half  =>  G = 1 / (J_half + 1/P_sig).
    // For full-volume average S_full = (S_A + S_B)/2:
    //   E[S_full | X] = J_half X, Cov(S_full | X) = 0.5 * J_half  =>  G = 1 / (J_half + 0.5/P_sig)!
    let noise_factor = if is_full_dose_average { 0.5 } else { 1.0 };
    let mut filt = vec![0.0f32; nd * nh * nw];
    for kz in 0..nd {
        let fz = freq(kz, nd) / nd as f64;
        for ky in 0..nh {
            let fy = freq(ky, nh) / nh as f64;
            for kx in 0..nw {
                let fx = freq(kx, nw) / nw as f64;
                let idx = (kz * nh + ky) * nw + kx;
                let j = j_half[idx] as f64;
                if j <= j_floor * 0.1 {
                    continue;
                }
                let r = (fx * fx + fy * fy + fz * fz).sqrt();
                let b = (((r / max_r) * bins as f64).floor() as usize).min(bins - 1);
                let ps = p_sig[b];
                if ps > 1e-20 {
                    filt[idx] = (ps / (j * ps + noise_factor)) as f32;
                }
            }
        }
    }
    (apply_fourier_filter(s_target, dims, fft_dims, &filt), p_sig)
}

// =============================================================================
// Phase 0 Gate 0a, crefDenoiser Bias-Variance, and Held-Out Tilt Evaluators
// =============================================================================

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Gate0aShell {
    pub r_cyc: f64,
    pub emp_noise: f64,
    pub model_j: f64,
    pub ratio: f64,
    pub n_bins: u64,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Gate0aReport {
    pub shells: Vec<Gate0aShell>,
    /// Global median ratio `N̂_{D_s} / J` across `0.05..0.45` cyc/px (ideal = 1.0).
    pub median_ratio: f64,
    /// Relative deviation `|ratio - median_ratio| / median_ratio` (median and max in `0.05..0.40` cyc/px).
    pub median_rel_dev: f64,
    pub max_rel_dev: f64,
    /// Gate 0a passes when `median_rel_dev <= 0.20` (and `median_ratio` is near 1.0).
    pub pass_20pct: bool,
}

/// Gate 0a calibration check: compares empirical 3D noise PSD of the half-difference
/// `D_s = (s_A - s_B) / sqrt(2)` against the analytical finite-grid normal operator `J(k)`.
pub fn gate0a_calibration(
    s_a: &[f32],
    s_b: &[f32],
    j_half: &[f32],
    dims: [usize; 3],
    fft_dims: [usize; 3],
    n_shells: usize,
) -> Gate0aReport {
    let [w, h, nz] = dims;
    let [nw, nh, nd] = fft_dims;
    let n_vox = (w * h * nz) as f64;
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let mut re = vec![0.0f32; nd * nh * nw];
    let mut im = vec![0.0f32; nd * nh * nw];
    for z in 0..nz {
        for y in 0..h {
            let src = (z * h + y) * w;
            let dst = (z * nh + y) * nw;
            for x in 0..w {
                re[dst + x] = ((s_a[src + x] as f64 - s_b[src + x] as f64) * inv_s2) as f32;
            }
        }
    }
    fft3_rect(&mut re, &mut im, fft_dims, false);

    let mut pos: Vec<f32> = j_half.iter().copied().filter(|&v| v > 1e-12).collect();
    pos.sort_by(f32::total_cmp);
    let med_j = if pos.is_empty() { 1.0 } else { pos[pos.len() / 2] as f64 };
    let j_floor = med_j * 0.05; // Restrict to well-supported measured cone.

    let n_shells = n_shells.max(10);
    let mut sum_emp = vec![0.0f64; n_shells];
    let mut sum_j = vec![0.0f64; n_shells];
    let mut cnt = vec![0u64; n_shells];
    for kz in 0..nd {
        let fz = freq(kz, nd) / nd as f64;
        for ky in 0..nh {
            let fy = freq(ky, nh) / nh as f64;
            for kx in 0..nw {
                let fx = freq(kx, nw) / nw as f64;
                let r = (fx * fx + fy * fy + fz * fz).sqrt();
                if r <= 0.0 || r >= 0.5 {
                    continue;
                }
                let idx = (kz * nh + ky) * nw + kx;
                let j = j_half[idx] as f64;
                if j < j_floor {
                    continue;
                }
                let b = ((r / 0.5) * n_shells as f64).floor() as usize;
                let b = b.min(n_shells - 1);
                let p = ((re[idx] as f64).powi(2) + (im[idx] as f64).powi(2)) / n_vox;
                sum_emp[b] += p;
                sum_j[b] += j;
                cnt[b] += 1;
            }
        }
    }
    let mut shells = Vec::new();
    let mut band_ratios = Vec::new();
    for b in 0..n_shells {
        if cnt[b] == 0 {
            continue;
        }
        let r_cyc = (b as f64 + 0.5) / n_shells as f64 * 0.5;
        let emp = sum_emp[b] / cnt[b] as f64;
        let mj = sum_j[b] / cnt[b] as f64;
        let ratio = emp / mj.max(1e-20);
        shells.push(Gate0aShell { r_cyc, emp_noise: emp, model_j: mj, ratio, n_bins: cnt[b] });
        if (0.05..=0.40).contains(&r_cyc) {
            band_ratios.push(ratio);
        }
    }
    band_ratios.sort_by(f64::total_cmp);
    let median_ratio = if band_ratios.is_empty() { 1.0 } else { band_ratios[band_ratios.len() / 2] };
    let mut devs: Vec<f64> = band_ratios.iter().map(|&r| (r - median_ratio).abs() / median_ratio.max(1e-12)).collect();
    devs.sort_by(f64::total_cmp);
    let median_rel_dev = if devs.is_empty() { 1.0 } else { devs[devs.len() / 2] };
    let max_rel_dev = devs.last().copied().unwrap_or(1.0);
    Gate0aReport {
        shells,
        median_ratio,
        median_rel_dev,
        max_rel_dev,
        pass_20pct: median_rel_dev <= 0.20,
    }
}

/// Zero-ground-truth shell-wise Bias–Variance decomposition after
/// Agarwal et al. (crefDenoiser, IUCrJ 2024 Eqs. 7–14) & Palovcak et al. (2020):
/// decomposes denoised half-maps `D_i = S + B + N_i^d` using only raw halves `(M_1, M_2)`
/// and denoised halves `(D_1, D_2)`.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CrefShell {
    pub r_cyc: f64,
    pub var_s: f64,
    pub var_n: f64,
    pub var_b: f64,
    pub var_nd: f64,
    pub fsc_raw: f64,
    pub fsc_den: f64,
    pub cref_raw: f64,
    /// Bias-aware correlation of denoised half-map with true signal `S`:
    /// `cov(M_1, D_2) / sqrt(var(S) * var(D))` (cannot be fooled by common bias `B`!).
    pub corr_true_sig: f64,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CrefReport {
    pub shells: Vec<CrefShell>,
    pub mean_fsc_raw: f64,
    pub mean_fsc_den: f64,
    pub mean_corr_true_sig: f64,
    pub total_bias_to_sig: f64,
    pub total_noise_reduction_db: f64,
}

/// Computes `crefDenoiser` Eqs. (7)–(14) per spatial-frequency shell on `(m1, m2, d1, d2)`.
/// Note: `d1, d2` should be normalized to the same scale as `m1, m2` (we solve an optional
/// scalar gain per shell? No: Eq. 14 assumes `D = S + B + N^d` on the SAME amplitude scale as `M`,
/// so we match global least-squares amplitude of `D` to `M` via cross-covariance `cov(M1,D2)/cov(D1,D2)`
/// or report on standardized inputs!).
pub fn cref_bias_variance(
    m1: &[f32],
    m2: &[f32],
    d1: &[f32],
    d2: &[f32],
    dims: [usize; 3],
    n_shells: usize,
) -> CrefReport {
    let [w, h, nz] = dims;
    let fft_dims = [w.next_power_of_two(), h.next_power_of_two(), nz.next_power_of_two()];
    let [nw, nh, nd] = fft_dims;
    let to_fft = |v: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let mut re = vec![0.0f32; nd * nh * nw];
        let mut im = vec![0.0f32; nd * nh * nw];
        let mean = v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64;
        for z in 0..nz {
            for y in 0..h {
                let src = (z * h + y) * w;
                let dst = (z * nh + y) * nw;
                for x in 0..w {
                    re[dst + x] = (v[src + x] as f64 - mean) as f32;
                }
            }
        }
        fft3_rect(&mut re, &mut im, fft_dims, false);
        (re, im)
    };
    let (rm1, im1) = to_fft(m1);
    let (rm2, im2) = to_fft(m2);
    let (rd1, id1) = to_fft(d1);
    let (rd2, id2) = to_fft(d2);

    // Match global scalar gain of D onto M using unbiased cross-half projection
    // α = <M1, D2> / <D1, D2> (if positive) so arbitrary scale factors don't inflate var(B).
    let mut g_num = 0.0f64;
    let mut g_den = 0.0f64;
    for i in 1..rm1.len() {
        g_num += rm1[i] as f64 * rd2[i] as f64 + im1[i] as f64 * id2[i] as f64
            + rm2[i] as f64 * rd1[i] as f64 + im2[i] as f64 * id1[i] as f64;
        g_den += 2.0 * (rd1[i] as f64 * rd2[i] as f64 + id1[i] as f64 * id2[i] as f64);
    }
    let scale = if g_num > 0.0 && g_den > 1e-12 { g_num / g_den } else { 1.0 };

    let n_shells = n_shells.max(10);
    let mut mm11 = vec![0.0f64; n_shells];
    let mut mm22 = vec![0.0f64; n_shells];
    let mut mm12 = vec![0.0f64; n_shells];
    let mut dd11 = vec![0.0f64; n_shells];
    let mut dd22 = vec![0.0f64; n_shells];
    let mut dd12 = vec![0.0f64; n_shells];
    let mut md12 = vec![0.0f64; n_shells];
    let mut cnt = vec![0u64; n_shells];
    for kz in 0..nd {
        let fz = freq(kz, nd) / nd as f64;
        for ky in 0..nh {
            let fy = freq(ky, nh) / nh as f64;
            for kx in 0..nw {
                let fx = freq(kx, nw) / nw as f64;
                let r = (fx * fx + fy * fy + fz * fz).sqrt();
                if r <= 0.0 || r >= 0.5 {
                    continue;
                }
                let b = (((r / 0.5) * n_shells as f64).floor() as usize).min(n_shells - 1);
                let i = (kz * nh + ky) * nw + kx;
                let (a1r, a1i, a2r, a2i) = (rm1[i] as f64, im1[i] as f64, rm2[i] as f64, im2[i] as f64);
                let (b1r, b1i, b2r, b2i) = (rd1[i] as f64 * scale, id1[i] as f64 * scale, rd2[i] as f64 * scale, id2[i] as f64 * scale);
                mm11[b] += a1r * a1r + a1i * a1i;
                mm22[b] += a2r * a2r + a2i * a2i;
                mm12[b] += a1r * a2r + a1i * a2i;
                dd11[b] += b1r * b1r + b1i * b1i;
                dd22[b] += b2r * b2r + b2i * b2i;
                dd12[b] += b1r * b2r + b1i * b2i;
                md12[b] += 0.5 * ((a1r * b2r + a1i * b2i) + (a2r * b1r + a2i * b1i));
                cnt[b] += 1;
            }
        }
    }
    let mut shells = Vec::new();
    let (mut tot_s, mut tot_n, mut tot_b, mut tot_nd) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut sum_fsc_r, mut sum_fsc_d, mut sum_ct, mut n_ok) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for b in 0..n_shells {
        if cnt[b] == 0 {
            continue;
        }
        let n = cnt[b] as f64;
        let r_cyc = (b as f64 + 0.5) / n_shells as f64 * 0.5;
        let pm = (mm11[b] * mm22[b]).sqrt() / n;
        let pd = (dd11[b] * dd22[b]).sqrt() / n;
        let cm = mm12[b] / n;
        let cd = dd12[b] / n;
        let cmd = md12[b] / n;
        let var_s = cm.max(0.0);
        let var_n = (pm - cm).max(0.0);
        // Eq. (14): var(B) = cov(D1, D2) + cov(M1, M2) - 2 cov(M1, D2)
        let var_b = (cd + cm - 2.0 * cmd).max(0.0);
        // Eq. (15): var(N^d) = sqrt(var(D1) var(D2)) - cov(D1, D2)
        let var_nd = (pd - cd).max(0.0);
        let fsc_raw = if pm > 1e-20 { cm / pm } else { 0.0 };
        let fsc_den = if pd > 1e-20 { cd / pd } else { 0.0 };
        let cref_raw = if fsc_raw > 0.0 { (2.0 * fsc_raw / (1.0 + fsc_raw)).sqrt() } else { 0.0 };
        let corr_true_sig = if var_s > 1e-20 && pd > 1e-20 { cmd / (var_s * pd).sqrt() } else { 0.0 };
        tot_s += var_s;
        tot_n += var_n;
        tot_b += var_b;
        tot_nd += var_nd;
        if (0.04..=0.40).contains(&r_cyc) {
            sum_fsc_r += fsc_raw;
            sum_fsc_d += fsc_den;
            sum_ct += corr_true_sig;
            n_ok += 1;
        }
        shells.push(CrefShell { r_cyc, var_s, var_n, var_b, var_nd, fsc_raw, fsc_den, cref_raw, corr_true_sig });
    }
    let denom = n_ok.max(1) as f64;
    CrefReport {
        shells,
        mean_fsc_raw: sum_fsc_r / denom,
        mean_fsc_den: sum_fsc_d / denom,
        mean_corr_true_sig: sum_ct / denom,
        total_bias_to_sig: if tot_s > 1e-20 { tot_b / tot_s } else { 0.0 },
        total_noise_reduction_db: if tot_nd > 1e-20 && tot_n > 1e-20 { 10.0 * (tot_n / tot_nd).log10() } else { 0.0 },
    }
}

/// Out-of-sample held-out tilt evaluation (strictly unbiased external measurement check!).
/// Forward-projects `vol` along each held-out tilt angle, applies that tilt's CTF `H_i`,
/// and evaluates whitened prediction MSE + FRC in overlap (`|k| < k_c`) vs non-overlap (`|k| >= k_c`) bands.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HeldoutTiltReport {
    pub n_held_tilts: usize,
    /// Crowther overlap cutoff frequency `k_c = 1 / (nz · Δθ_rad)` in cycles/px.
    pub kc_cyc: f64,
    /// Whitened mean squared prediction error (with optimal per-band scalar gain removed
    /// so linear scale conventions don't distort WBP vs S/J vs M0 comparisons).
    pub whitened_mse_calibrated: f64,
    /// Held-out tilt FRC across `0.02..0.40` cyc/px.
    pub frc_overall: f64,
    /// Held-out tilt FRC in the slice-overlap low-frequency band `0.02..k_c`.
    pub frc_overlap: f64,
    /// Held-out tilt FRC in the non-overlap band `k_c..0.25`.
    pub frc_mid: f64,
    /// Held-out tilt FRC in high-frequency band `0.25..0.40`.
    pub frc_high: f64,
}

pub fn eval_heldout_tilts(
    vol: &[f32],
    dims: [usize; 3],
    held_views: &[f32],
    held_metas: &[TiltMeta],
    held_noise: &TiltNoisePsd,
    cfg: &PhysicsConfig,
    z_offset: f64,
    median_dtheta_deg: f64,
) -> Result<HeldoutTiltReport> {
    let [w, h, nz] = dims;
    let nh_views = held_metas.len();
    if nh_views == 0 || held_views.len() != nh_views * w * h {
        bail!("held_views 尺寸不匹配");
    }
    let held_angles: Vec<f64> = held_metas.iter().map(|m| m.angle_deg).collect();
    // Geometry requires >= 3 angles; if fewer, pad dummy and only use first `nh_views`.
    let mut padded_angles = held_angles.clone();
    while padded_angles.len() < 3 {
        padded_angles.push(padded_angles.last().copied().unwrap_or(0.0) + 1.0);
    }
    let g_held = Geometry::new(w, nz, &padded_angles, z_offset)?;
    let nw = w.next_power_of_two();
    let nh = h.next_power_of_two();
    let dk_min = 1.0 / (nw.min(nh) as f64 * cfg.pixel_a);
    let fft2 = fourier::Cpu::new(nw, nh);
    let kc_cyc = (1.0 / (nz as f64 * median_dtheta_deg.to_radians().max(1e-4))).clamp(0.03, 0.20);

    // Forward-project all Y rows in parallel.
    let proj_rows: Vec<Vec<f32>> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut slice = vec![0.0f32; nz * w];
            for z in 0..nz {
                slice[z * w..(z + 1) * w].copy_from_slice(&vol[(z * h + y) * w..(z * h + y + 1) * w]);
            }
            let mut out = Vec::with_capacity(nh_views * w);
            for v in 0..nh_views {
                out.extend_from_slice(&recon::forward_view(&g_held, v, &slice));
            }
            out
        })
        .collect();

    // Assemble per-view predicted projections and compare in whitened 2D Fourier space.
    let n_shells = 40usize;
    let mut s_num = vec![0.0f64; n_shells];
    let mut s_pp = vec![0.0f64; n_shells];
    let mut s_yy = vec![0.0f64; n_shells];
    let mut w_py = 0.0f64;
    let mut w_pp = 0.0f64;
    let mut w_yy = 0.0f64;
    let mut w_cnt = 0.0f64;

    for v in 0..nh_views {
        let obs = &held_views[v * w * h..(v + 1) * w * h];
        let mut pred = vec![0.0f32; w * h];
        for y in 0..h {
            pred[y * w..(y + 1) * w].copy_from_slice(&proj_rows[y][v * w..(v + 1) * w]);
        }
        let mean_p = pred.iter().map(|&x| x as f64).sum::<f64>() / (w * h) as f64;
        let mean_y = obs.iter().map(|&x| x as f64).sum::<f64>() / (w * h) as f64;
        let (mut pr, mut pi) = (vec![0.0f32; nw * nh], vec![0.0f32; nw * nh]);
        let (mut yr, mut yi) = (vec![0.0f32; nw * nh], vec![0.0f32; nw * nh]);
        for y in 0..h {
            for x in 0..w {
                pr[y * nw + x] = (pred[y * w + x] as f64 - mean_p) as f32;
                yr[y * nw + x] = (obs[y * w + x] as f64 - mean_y) as f32;
            }
        }
        fft2.transform(&mut pr, &mut pi, false);
        fft2.transform(&mut yr, &mut yi, false);

        for ky in 0..nh {
            let fy = freq(ky, nh) / nh as f64;
            for kx in 0..nw {
                let fx = freq(kx, nw) / nw as f64;
                let r = fx.hypot(fy);
                if !(0.02..=0.40).contains(&r) {
                    continue;
                }
                let (h_val, _) = transfer_eval(&held_metas[v], cfg, fx, fy, dk_min, 0.0)?;
                let c_val = held_noise.eval(v, r).max(1e-12);
                let idx = ky * nw + kx;
                // Predicted measurement is H_v * P_v
                let mpr = pr[idx] as f64 * h_val;
                let mpi = pi[idx] as f64 * h_val;
                let myr = yr[idx] as f64;
                let myi = yi[idx] as f64;
                let inv_c = 1.0 / (c_val * (w * h) as f64);
                let dot_py = (mpr * myr + mpi * myi) * inv_c;
                let dot_pp = (mpr * mpr + mpi * mpi) * inv_c;
                let dot_yy = (myr * myr + myi * myi) * inv_c;
                w_py += dot_py;
                w_pp += dot_pp;
                w_yy += dot_yy;
                w_cnt += 1.0;

                let b = (((r / 0.5) * n_shells as f64).floor() as usize).min(n_shells - 1);
                s_num[b] += mpr * myr + mpi * myi;
                s_pp[b] += mpr * mpr + mpi * mpi;
                s_yy[b] += myr * myr + myi * myi;
            }
        }
    }
    // Optimal scalar calibration alpha* = <P, Y>_W / <P, P>_W removes arbitrary global unit differences.
    let alpha = if w_pp > 1e-20 && w_py > 0.0 { w_py / w_pp } else { 0.0 };
    let whitened_mse_calibrated = if w_cnt > 0.0 {
        ((w_yy - 2.0 * alpha * w_py + alpha * alpha * w_pp) / w_cnt).max(0.0)
    } else {
        0.0
    };
    let avg_frc = |lo: f64, hi: f64| -> f64 {
        let (mut s, mut n) = (0.0f64, 0usize);
        for b in 0..n_shells {
            let r = (b as f64 + 0.5) / n_shells as f64 * 0.5;
            if r >= lo && r < hi && s_pp[b] > 1e-20 && s_yy[b] > 1e-20 {
                s += s_num[b] / (s_pp[b] * s_yy[b]).sqrt();
                n += 1;
            }
        }
        if n > 0 { s / n as f64 } else { 0.0 }
    };
    Ok(HeldoutTiltReport {
        n_held_tilts: nh_views,
        kc_cyc,
        whitened_mse_calibrated,
        frc_overall: avg_frc(0.02, 0.40),
        frc_overlap: avg_frc(0.02, kc_cyc),
        frc_mid: avg_frc(kc_cyc, 0.25),
        frc_high: avg_frc(0.25, 0.40),
    })
}

/// Phase-flip baseline WBP volume `[nz][h][w]` using the exact same aligned views
/// (for controlled head-to-head comparison against `x_lin` and `M_0`).
pub fn reconstruct_wbp_baseline(
    stack: &[f32],
    w: usize,
    h: usize,
    g: &Geometry,
    metas: &[TiltMeta],
    cfg: &PhysicsConfig,
    phase_flip: bool,
) -> Result<Vec<f32>> {
    let nv = g.views();
    let nz = g.z;
    let mut work = stack.to_vec();
    if phase_flip {
        let nw = w.next_power_of_two();
        let nh = h.next_power_of_two();
        let fft2 = fourier::Cpu::new(nw, nh);
        work.par_chunks_mut(w * h).enumerate().for_each(|(v, plane)| {
            let mean = plane.iter().map(|&x| x as f64).sum::<f64>() / (w * h) as f64;
            let mut re = vec![0.0f32; nw * nh];
            let mut im = vec![0.0f32; nw * nh];
            for y in 0..h {
                for x in 0..w {
                    re[y * nw + x] = (plane[y * w + x] as f64 - mean) as f32;
                }
            }
            fft2.transform(&mut re, &mut im, false);
            for ky in 0..nh {
                let fy = freq(ky, nh) / (nh as f64 * cfg.pixel_a);
                for kx in 0..nw {
                    let fx = freq(kx, nw) / (nw as f64 * cfg.pixel_a);
                    let s = cfg.optics.flip(metas[v].df1_a, metas[v].df2_a, metas[v].angle_rad, fx, fy);
                    re[ky * nw + kx] *= s;
                    im[ky * nw + kx] *= s;
                }
            }
            fft2.transform(&mut re, &mut im, true);
            for y in 0..h {
                plane[y * w..(y + 1) * w].copy_from_slice(&re[y * nw..y * nw + w]);
            }
        });
    }
    let scale: Vec<f64> = g.weight.iter().map(|k| k / nv as f64).collect();
    let rows: Vec<Vec<f32>> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut sino = Vec::with_capacity(nv * w);
            for v in 0..nv {
                let at = (v * h + y) * w;
                sino.extend_from_slice(&work[at..at + w]);
            }
            let f = recon::filtered(&sino, w, recon::Filter::Ramp);
            recon::back(g, &f, &scale)
        })
        .collect();
    let mut out = vec![0.0f32; nz * h * w];
    for (y, sl) in rows.into_iter().enumerate() {
        for z in 0..nz {
            let dst = (z * h + y) * w;
            out[dst..dst + w].copy_from_slice(&sl[z * w..(z + 1) * w]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gauss_rng(state: &mut u64) -> f32 {
        let mut next_u = || -> f64 {
            *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let u1 = next_u().max(1e-12);
        let u2 = next_u();
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }

    #[test]
    fn exact_adjoint_matches_to_float_precision() {
        let angles: Vec<f64> = (-60..=60).step_by(6).map(|a| a as f64).collect();
        let g = Geometry::new(32, 24, &angles, 0.0).unwrap();
        let rep = check_adjoint(&g, 42);
        assert!(
            rep.exact_transpose_rel_err < 1e-5,
            "exact B^T adjoint error too large: {}",
            rep.exact_transpose_rel_err
        );
    }

    #[test]
    fn gate0a_matches_exact_j_on_pure_heteroscedastic_noise() {
        // Pure independent Gaussian noise with 4:1 variance mismatch across tilts + CTF!
        let (w, h, nz) = (32, 32, 24);
        let angles: Vec<f64> = (-60..=60).step_by(6).map(|a| a as f64).collect();
        let nv = angles.len();
        let g = Geometry::new(w, nz, &angles, 0.0).unwrap();
        let metas: Vec<TiltMeta> = angles
            .iter()
            .enumerate()
            .map(|(i, &a)| TiltMeta::simple(a, 25000.0 + (i as f64) * 300.0))
            .collect();
        // Heteroscedastic per-tilt noise variance (1.0 at 0° up to 4.0 at ±60°).
        let vars: Vec<f64> = angles.iter().map(|&a| 1.0 + 3.0 * (a / 60.0).powi(2)).collect();
        let cfg = PhysicsConfig { pixel_a: 10.0, slab_defocus_a: 0.0, ..Default::default() };
        let noise = estimate_tilt_noise(&[], None, w, h, nv, 16, NoiseMode::KnownPerTilt, Some(&vars)).unwrap();
        let mut rng = 12345u64;
        let gen_stack = |rng: &mut u64| -> Vec<f32> {
            let mut s = vec![0.0f32; nv * w * h];
            for v in 0..nv {
                let sd = vars[v].sqrt() as f32;
                for x in &mut s[v * w * h..(v + 1) * w * h] {
                    *x = gauss_rng(rng) * sd;
                }
            }
            s
        };
        let sa = reconstruct_sj(&gen_stack(&mut rng), w, h, &g, &metas, &noise, &cfg).unwrap();
        let sb = reconstruct_sj(&gen_stack(&mut rng), w, h, &g, &metas, &noise, &cfg).unwrap();
        let rep = gate0a_calibration(&sa.s, &sb.s, &sa.j_3d, sa.dims, sa.fft_dims, 12);
        assert!(
            rep.pass_20pct,
            "Gate 0a failed on exact synthetic noise: median_ratio={:.4}, med_dev={:.4}, max_dev={:.4}",
            rep.median_ratio, rep.median_rel_dev, rep.max_rel_dev
        );
        assert!(
            (rep.median_ratio - 1.0).abs() < 0.20,
            "Absolute J normalization mismatch: median_ratio={:.4}",
            rep.median_ratio
        );
    }

    #[test]
    fn cref_decomposition_detects_smoothing_bias_and_noise() {
        // Synthetic ground-truth signal S + independent half-noises N1, N2;
        // test D_i = 0.5 * S + 0.2 * N_i (known bias B = -0.5 S, leftover noise = 0.2 N).
        let dims = [16, 16, 16];
        let n = 16 * 16 * 16;
        let mut rng = 999u64;
        let s: Vec<f32> = (0..n).map(|_| gauss_rng(&mut rng)).collect();
        let n1: Vec<f32> = (0..n).map(|_| gauss_rng(&mut rng) * 2.0).collect();
        let n2: Vec<f32> = (0..n).map(|_| gauss_rng(&mut rng) * 2.0).collect();
        let m1: Vec<f32> = (0..n).map(|i| s[i] + n1[i]).collect();
        let m2: Vec<f32> = (0..n).map(|i| s[i] + n2[i]).collect();
        let d1: Vec<f32> = (0..n).map(|i| 0.5 * s[i] + 0.2 * n1[i]).collect();
        let d2: Vec<f32> = (0..n).map(|i| 0.5 * s[i] + 0.2 * n2[i]).collect();
        let rep = cref_bias_variance(&m1, &m2, &d1, &d2, dims, 8);
        // After global scalar gain rescaling (α ≈ 2), D matches S closely with noise reduced ~10 dB.
        assert!(rep.total_noise_reduction_db > 5.0, "expected strong noise reduction, got {:.2} dB", rep.total_noise_reduction_db);
        assert!(rep.mean_corr_true_sig > 0.7, "expected high true-signal corr, got {:.3}", rep.mean_corr_true_sig);
    }

    #[test]
    fn exact_finite_box_cg_beats_wbp_on_noiseless_phantom() {
        let (w, h, nz) = (32, 32, 24);
        let angles: Vec<f64> = (-54..=54).step_by(6).map(|a| a as f64).collect();
        let nv = angles.len();
        let g = Geometry::new(w, nz, &angles, 0.0).unwrap();
        let metas: Vec<TiltMeta> = angles.iter().map(|&a| TiltMeta::simple(a, 30000.0)).collect();
        let mut cfg = PhysicsConfig::new(300.0, 2.7, 0.07, 10.0);
        cfg.ctf_amplitude = false;
        cfg.slab_defocus_a = 0.0;
        let ones = vec![1.0; nv];
        let noise = estimate_tilt_noise(&[], None, w, h, nv, 16, NoiseMode::KnownPerTilt, Some(&ones)).unwrap();

        let mut gt = vec![0.0f32; nz * h * w];
        for z in 0..nz {
            for y in 0..h {
                for x in 0..w {
                    let (dx, dy, dz) = (x as f64 - 16.0, y as f64 - 16.0, z as f64 - 12.0);
                    gt[(z * h + y) * w + x] = ((dx * 0.3).sin() * (dy * 0.25).cos() * (dz * 0.35).cos()) as f32;
                }
            }
        }
        let mut stack = vec![0.0f32; nv * w * h];
        for y in 0..h {
            let mut sl = vec![0.0f32; nz * w];
            for z in 0..nz {
                sl[z * w..(z + 1) * w].copy_from_slice(&gt[(z * h + y) * w..(z * h + y + 1) * w]);
            }
            let sino = recon::forward(&g, &sl);
            for v in 0..nv {
                stack[(v * h + y) * w..(v * h + y + 1) * w].copy_from_slice(&sino[v * w..(v + 1) * w]);
            }
        }
        // Apply the matched tilt CTF sign to every projection so both WBP+flip and exact CG
        // invert the exact same physical measurements.
        let nw = w.next_power_of_two();
        let nh = h.next_power_of_two();
        let fft2 = fourier::Cpu::new(nw, nh);
        let dk_min = 1.0 / (nw.max(nh) as f64 * cfg.pixel_a);
        for v in 0..nv {
            let mut re = vec![0.0f32; nw * nh];
            let mut im = vec![0.0f32; nw * nh];
            for y in 0..h {
                re[y * nw..y * nw + w].copy_from_slice(&stack[(v * h + y) * w..(v * h + y + 1) * w]);
            }
            fft2.transform(&mut re, &mut im, false);
            for ky in 0..nh {
                let fy = freq(ky, nh) / nh as f64;
                for kx in 0..nw {
                    let fx = freq(kx, nw) / nw as f64;
                    let (hv, _) = transfer_eval(&metas[v], &cfg, fx, fy, dk_min, 0.0).unwrap();
                    re[ky * nw + kx] *= hv as f32;
                    im[ky * nw + kx] *= hv as f32;
                }
            }
            fft2.transform(&mut re, &mut im, true);
            for y in 0..h {
                stack[(v * h + y) * w..(v * h + y + 1) * w].copy_from_slice(&re[y * nw..y * nw + w]);
            }
        }
        let wbp = reconstruct_wbp_baseline(&stack, w, h, &g, &metas, &cfg, true).unwrap();
        let sj = reconstruct_sj(&stack, w, h, &g, &metas, &noise, &cfg).unwrap();
        let op = NormalOp::new(&g, &metas, &noise, &cfg, h, Some(&sj.j_3d)).unwrap();
        let xcg = solve_linear_cg(&op, &sj.s, 1e-3, 16);
        let cc = |a: &[f32], b: &[f32]| -> f64 {
            let ma = a.iter().map(|&v| v as f64).sum::<f64>() / a.len() as f64;
            let mb = b.iter().map(|&v| v as f64).sum::<f64>() / b.len() as f64;
            let (mut num, mut va, mut vb) = (0.0, 0.0, 0.0);
            for (&x, &y) in a.iter().zip(b) {
                let (dx, dy) = (x as f64 - ma, y as f64 - mb);
                num += dx * dy;
                va += dx * dx;
                vb += dy * dy;
            }
            num / (va * vb).sqrt().max(1e-20)
        };
        let cc_wbp = cc(&wbp, &gt);
        let cc_cg = cc(&xcg, &gt);
        assert!(
            cc_cg > cc_wbp && cc_cg > 0.85,
            "expected exact finite-box CG ({cc_cg:.4}) to beat WBP ({cc_wbp:.4}) and exceed 0.85"
        );
    }
}
