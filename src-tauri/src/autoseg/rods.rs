//! Automated 3D filamentous structure detectors:
//! 1. Hollow 25 nm Microtubules (`微管`) vs contrast-verified solid thick Tube Bundles (`管状束`)
//!    via `crate::filaments::find_detailed`.
//! 2. Fine-scale thin filaments / actin bundles (`细丝` / `丝束`) — Tri-Party Reconciled v5:
//!    - Shared Continuous 3D Polyline/ID Tracer (`trace_filament_polylines`) with disjoint-block
//!      path verification `J(P)` and orientation-aware crossing support, reusable by BOTH
//!      Phase-1 Classical v5 AND Phase-2 Native Rust/Burn `TmvSegNet-F` (or Hybrid Union).
//!    - Phase-1 Classical v5 Front-End:
//!      (a) Soft gold-fiducial saturation (`4.5 * tanh(v / 4.5)`) before FFT;
//!      (b) 64³ half-overlapping Hann block 20th-percentile 3D directional PSD whitening +
//!          isotropic band-pass DoG (`σ_1 = 2.0 nm, σ_2 = 3.2 nm`, optimal for 7–8 nm filaments
//!          & 10–12 nm packed bundles, zero `gauss(14 nm)` self-suppression, zero WBP streak bias);
//!      (c) Exact analytical per-direction null variance `σ_k` from the whitened background PSD
//!          (bundle-proof — never inflated by dense actin crops!);
//!      (d) Streaming 136-direction 4-disjoint-subsegment linear 1D line integration (`L = 44 nm`)
//!          retaining top-2 angularly separated peaks + 2D linearity tensor (< 0.5 GB scratch RAM);
//!      (e) 3-way explicit nuisance competition (4-subsegment continuity + 2-axis transverse ridge
//!          check + isotropic 20–25 nm ribosome competition + optional capped off-axis CFAR);
//!      (f) Fine-grid transverse ridge sharpening (`~9.5 Å/px` when native `< 11.5 Å/px`) +
//!          shared bidirectional polyline/ID tracer `J(P)` with one-sided endpoint extension.

use std::f32::consts::PI;
use std::sync::Arc;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::fft::Fft;

use super::scale_space::{
    downsample_mask_any, gauss3_aniso, resample_box, robust_median_mad, upsample_mask,
    work_grid_dims,
};

/// Parses a strictly positive finite float from an env override (fixes `Codex m1` NaN gate bypass).
fn parse_positive_finite_env(var: &str) -> Option<f32> {
    let raw = std::env::var(var).ok()?;
    let v = raw.trim().parse::<f32>().ok()?;
    if v.is_finite() && v > 0.0 {
        Some(v)
    } else {
        eprintln!("[autoseg::rods] ignoring invalid non-finite/non-positive {var}={raw:?}");
        None
    }
}

/// Exact `step = 1` Wiener-Khinchin 3D spatial autocovariance `R(dx, dy, dz)` derived from
/// `IFFT3(s_eff_blk)` with non-wrapping half-box support (`|dv| < b/2`, cosine-tapered on
/// `[0.38*b, 0.50*b)`). Eliminates ALL periodic wrap-around aliasing (`C2`) and supports exact
/// correlated multi-block track variance (`C3`) in microseconds!
#[derive(Clone, Debug)]
pub struct AutoCovField {
    pub r: Vec<f32>,
    pub dims: [usize; 3],
    pub apix_nm: [f32; 3],
}

impl AutoCovField {
    pub fn from_psd(s_eff_blk: &[f32], blk_dims: [usize; 3], apix_nm: [f32; 3]) -> Self {
        let [bx, by, bz] = blk_dims;
        let len = bx * by * bz;
        let mut re = s_eff_blk.to_vec();
        let mut im = vec![0.0f32; len];
        fft3_in_place(&mut re, &mut im, blk_dims, true);
        let r0 = re[0];
        if r0.is_finite() && r0 > 1e-12 {
            let inv = 1.0 / r0;
            for v in &mut re {
                *v *= inv;
            }
            re[0] = 1.0;
        } else {
            re.fill(0.0);
            re[0] = 1.0;
        }
        Self {
            r: re,
            dims: blk_dims,
            apix_nm,
        }
    }

    /// Positive-semidefinite Bartlett (triangular) taper `(1 - |v| / (b/2))_+` (`C2`):
    /// By Bochner's theorem, the 3D separable product of 1D Bartlett windows has strictly
    /// non-negative Fourier transform (`sinc² >= 0`), guaranteeing `Var(w^T X) >= 0` for EVERY
    /// PSD and EVERY tap vector (eliminating negative variance from cosine flat-top sidelobes!).
    #[inline]
    fn axis_taper(abs_v: f32, b: usize) -> f32 {
        let half = (b as f32 * 0.5).max(1.0);
        if abs_v >= half {
            0.0
        } else {
            1.0 - abs_v / half
        }
    }

    /// Exact non-wrapping integer-voxel lag lookup `R(dx, dy, dz)`.
    #[inline]
    pub fn at_vox_delta(&self, dx: isize, dy: isize, dz: isize) -> f32 {
        let [bx, by, bz] = self.dims;
        let wx = Self::axis_taper(dx.unsigned_abs() as f32, bx);
        if wx <= 0.0 {
            return 0.0;
        }
        let wy = Self::axis_taper(dy.unsigned_abs() as f32, by);
        if wy <= 0.0 {
            return 0.0;
        }
        let wz = Self::axis_taper(dz.unsigned_abs() as f32, bz);
        if wz <= 0.0 {
            return 0.0;
        }
        let ix = dx.rem_euclid(bx as isize) as usize;
        let iy = dy.rem_euclid(by as isize) as usize;
        let iz = dz.rem_euclid(bz as isize) as usize;
        self.r[(iz * by + iy) * bx + ix] * (wx * wy * wz)
    }

    /// Exact non-wrapping trilinear physical-nm lag lookup `R(dx_nm, dy_nm, dz_nm)`.
    #[inline]
    pub fn at_nm_delta(&self, dx_nm: f32, dy_nm: f32, dz_nm: f32) -> f32 {
        let [bx, by, bz] = self.dims;
        let vx = dx_nm / self.apix_nm[0];
        let vy = dy_nm / self.apix_nm[1];
        let vz = dz_nm / self.apix_nm[2];
        let wx = Self::axis_taper(vx.abs(), bx);
        if wx <= 0.0 {
            return 0.0;
        }
        let wy = Self::axis_taper(vy.abs(), by);
        if wy <= 0.0 {
            return 0.0;
        }
        let wz = Self::axis_taper(vz.abs(), bz);
        if wz <= 0.0 {
            return 0.0;
        }
        let x0f = vx.floor();
        let y0f = vy.floor();
        let z0f = vz.floor();
        let fx = vx - x0f;
        let fy = vy - y0f;
        let fz = vz - z0f;
        let x0 = (x0f as isize).rem_euclid(bx as isize) as usize;
        let y0 = (y0f as isize).rem_euclid(by as isize) as usize;
        let z0 = (z0f as isize).rem_euclid(bz as isize) as usize;
        let x1 = (x0 + 1) % bx;
        let y1 = (y0 + 1) % by;
        let z1 = (z0 + 1) % bz;
        let at = |ix: usize, iy: usize, iz: usize| self.r[(iz * by + iy) * bx + ix];
        let c00 = at(x0, y0, z0) * (1.0 - fx) + at(x1, y0, z0) * fx;
        let c10 = at(x0, y1, z0) * (1.0 - fx) + at(x1, y1, z0) * fx;
        let c01 = at(x0, y0, z1) * (1.0 - fx) + at(x1, y0, z1) * fx;
        let c11 = at(x0, y1, z1) * (1.0 - fx) + at(x1, y1, z1) * fx;
        let c0 = c00 * (1.0 - fy) + c10 * fy;
        let c1 = c01 * (1.0 - fy) + c11 * fy;
        (c0 * (1.0 - fz) + c1 * fz) * (wx * wy * wz)
    }

    /// Exact covariance `Cov(B_0, B_d)` between two contiguous 1D blocks of physical length
    /// `block_len_nm` separated by `shift_nm` along unit direction `u` (6 uniform sub-taps per block).
    pub fn block_cov(&self, u: [f32; 3], block_len_nm: f32, shift_nm: f32) -> f32 {
        const K: usize = 6;
        let dt = block_len_nm / K as f32;
        let mut sum = 0.0f64;
        for a in 0..K {
            let ta = (a as f32 + 0.5) * dt;
            for b in 0..K {
                let tb = shift_nm + (b as f32 + 0.5) * dt;
                let d = tb - ta;
                sum += self.at_nm_delta(d * u[0], d * u[1], d * u[2]) as f64;
            }
        }
        (sum / (K * K) as f64) as f32
    }

    /// Exact single-block SD `sigma_B` and correlated multi-block sum denominator
    /// `sqrt(Var(sum_{b=0}^{n-1} B_b / sigma_B))` for `n_blocks` contiguous blocks of length
    /// `block_len_nm` along unit direction `u` (`C3`: accounts for inter-block streak correlation!).
    pub fn correlated_block_stats(
        &self,
        u: [f32; 3],
        n_blocks: usize,
        block_len_nm: f32,
        fallback_sd: f32,
    ) -> (f32, f32) {
        let base = fallback_sd.max(0.25);
        let var0 = self.block_cov(u, block_len_nm, 0.0);
        let sd_b = if var0.is_finite() && var0 > 0.04 {
            var0.sqrt().max(0.85 * base).max(0.25)
        } else {
            base
        };
        let n = n_blocks.max(1);
        let var0_eff = (sd_b * sd_b).max(1e-6);
        let mut corr_sum = n as f64;
        for d in 1..n {
            let cov_d = self.block_cov(u, block_len_nm, d as f32 * block_len_nm);
            if cov_d > 0.0 {
                let rho = (cov_d / var0_eff).clamp(0.0, 0.95) as f64;
                corr_sum += 2.0 * (n - d) as f64 * rho;
            }
        }
        (sd_b, (corr_sum.max(n as f64)).sqrt() as f32)
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ThinFilamentTrack {
    pub id: u32,
    /// Ordered 3D centerline points in native volume voxel coordinates `(x, y, z)`.
    pub points_vox: Vec<[f32; 3]>,
    pub length_nm: f32,
    pub mean_score: f32,
    /// Disjoint-block whitened physical verification Z-score along the traced polyline.
    pub verified_z: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum BridgeMode {
    Auto,
    Off,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum PyramidMode {
    Auto,
    Off,
}

#[derive(Clone, Debug)]
pub struct ThinFilamentOpts {
    pub pyramid_mode: PyramidMode,
    pub bridge_mode: BridgeMode,
    pub filament_class: super::bridge::FilamentClass,
    pub origin_a: [f32; 3],
    pub source_sha256: Option<String>,
}

impl Default for ThinFilamentOpts {
    fn default() -> Self {
        Self {
            pyramid_mode: PyramidMode::Auto,
            bridge_mode: BridgeMode::Auto,
            filament_class: super::bridge::FilamentClass::Actin,
            origin_a: [0.0, 0.0, 0.0],
            source_sha256: None,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RodResult {
    /// Lumen-verified hollow microtubules (`微管`), native grid.
    pub microtubules_mask: Vec<bool>,
    pub microtubules_count: usize,
    pub microtubules_lengths_nm: Vec<f32>,
    pub lumen_checked: bool,
    /// Contrast-verified solid thick tubular bundles (`管状束`), native grid.
    pub tube_bundles_mask: Vec<bool>,
    pub tube_bundles_count: usize,
    /// Fine-scale thin filament / coherent actin bundle mask (`丝束` / `细丝`), native grid.
    pub thin_filaments_mask: Vec<bool>,
    pub thin_filaments_components: usize,
    /// Persistent-ID 3D centerline polylines in native voxel coordinates.
    pub thin_polylines: Vec<ThinFilamentTrack>,
    /// True when thin filament voxels represent coarse-sampled bundles (>= 11 Å/px).
    pub thin_is_bundle: bool,
    /// Active filament detector provenance tag (`tmvseg-f-hybrid`, `tmvseg-f-neural`, `classical-v5`).
    pub thin_detector: String,
    /// Immutable v2 `FilamentGraph` (Detected tracks + Pillar 0 ledger + Pillar 1 bridges & junctions).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thin_graph: Option<super::bridge::FilamentGraph>,
}

/// Reusable calibrated evidence container consumed by `trace_filament_polylines`.
/// Can be produced by Classical v5, Neural `TmvSegNet-F`, or Hybrid Union.
pub struct FilamentEvidenceField {
    pub dims: [usize; 3],
    pub apix_nm: [f32; 3],
    /// Calibrated seed/continuation evidence score (Z-score or calibrated logit/score).
    pub score: Vec<f32>,
    /// Sharp transverse ridge field for damped sub-voxel recentering (fine DoG or centerline heatmap).
    pub ridge: Vec<f32>,
    /// Primary unit 3D tangent per voxel.
    pub dir1: Vec<[f32; 3]>,
    /// Secondary crossing unit 3D tangent per voxel (`[0.0; 3]` if absent).
    pub dir2: Vec<[f32; 3]>,
    /// 3D block-quantile whitened DoG field on the same grid for physical disjoint-block verification.
    pub verify_filt: Vec<f32>,
    /// Analytical null SD of a 24 nm direction-locked 1D line average on `verify_filt` (median).
    pub verify_block_sd: f32,
    /// Per-direction analytical 24 nm null SDs matching `build_hemisphere_dirs()` (136 entries;
    /// empty falls back to scalar `verify_block_sd`). Eliminates directional tilt-axis / missing-wedge
    /// streak inflation without penalizing non-streak biological orientations.
    pub verify_dir_sds: Vec<f32>,
    /// Exact `step = 1` Wiener-Khinchin 3D spatial autocovariance table of `verify_filt` for
    /// alias-free per-direction & correlated multi-block track verification (`C2` + `C3`).
    pub verify_autocov: Option<Arc<AutoCovField>>,
    /// When true (neural or hybrid mode), continuation uses `score` primarily and `verify_filt` as gate;
    /// when false (classical mode), continuation uses direction-locked `verify_filt` (1-DOF zero-mean null!).
    pub neural_primary: bool,
    /// Tight exclusion mask (membranes / MTs).
    pub excl: Vec<bool>,
}

impl FilamentEvidenceField {
    /// Returns the exact directional 24 nm null SD along unit tangent `u` (taking the max over a
    /// `±20°` cone in the 136-direction hemisphere codebook so off-grid stationary tilt-axis streaks
    /// cannot sneak between codebook angles).
    #[inline]
    pub fn verify_sd_for_dir(&self, u: [f32; 3]) -> f32 {
        let base = self.verify_block_sd.max(0.25);
        if self.verify_dir_sds.len() != 136 {
            return base;
        }
        static DIRS: std::sync::OnceLock<Vec<[f32; 3]>> = std::sync::OnceLock::new();
        let dirs = DIRS.get_or_init(build_hemisphere_dirs);
        let ul = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        if ul < 1e-4 {
            return base;
        }
        let inv_l = 1.0 / ul;
        let ux = u[0] * inv_l;
        let uy = u[1] * inv_l;
        let uz = u[2] * inv_l;
        let mut max_cone = 0.0f32;
        let mut best_dot = -1.0f32;
        let mut nearest = base;
        for (k, &d) in dirs.iter().enumerate() {
            let dp = (ux * d[0] + uy * d[1] + uz * d[2]).abs();
            if dp >= 0.94 {
                max_cone = max_cone.max(self.verify_dir_sds[k]);
            }
            if dp > best_dot {
                best_dot = dp;
                nearest = self.verify_dir_sds[k];
            }
        }
        let sd = if max_cone > 0.0 { max_cone } else { nearest };
        sd.max(0.85 * base).max(0.25)
    }

    /// Returns `(single_block_sd, correlated_sum_denom)` for `n_blocks` contiguous blocks of
    /// actual physical length `block_len_nm` along unit direction `u` (`C3`).
    /// Accounts for inter-block streak correlation via `verify_autocov` when available, falling
    /// back safely to `(verify_sd_for_dir(u), sqrt(n_blocks))`.
    #[inline]
    pub fn correlated_track_block_stats(
        &self,
        u: [f32; 3],
        n_blocks: usize,
        block_len_nm: f32,
    ) -> (f32, f32) {
        let dir_sd = self.verify_sd_for_dir(u);
        let n = n_blocks.max(1);
        if let Some(ref ac) = self.verify_autocov {
            let (sd_b, denom) = ac.correlated_block_stats(u, n, block_len_nm, dir_sd);
            // Keep conservative max against ±20° cone `dir_sd` (scaled cleanly for block length >= 24 nm)
            let len_scale = (24.0 / block_len_nm.max(12.0)).sqrt().clamp(0.72, 1.15);
            let sd_eff = sd_b.max(dir_sd * len_scale);
            (sd_eff, denom.max((n as f32).sqrt()))
        } else {
            (dir_sd, (n as f32).sqrt())
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TraceConfig {
    pub z_seed: f32,
    pub z_cont: f32,
    pub z_ext: f32,
    pub step_nm: f32,
    pub max_gap_nm: f32,
    pub min_arc_nm: f32,
    pub min_verified_z: f32,
    pub paint_r_nm: f32,
    pub claim_r_nm: f32,
}

impl TraceConfig {
    pub fn for_spacing(fine_grid: bool) -> Self {
        if fine_grid {
            Self {
                z_seed: 4.95,
                z_cont: 1.95,
                z_ext: 1.40,
                step_nm: 2.5,
                max_gap_nm: 18.0,
                min_arc_nm: 78.0,
                min_verified_z: 6.40,
                paint_r_nm: 2.0,
                claim_r_nm: 3.8,
            }
        } else {
            Self {
                z_seed: 5.15,
                z_cont: 2.00,
                z_ext: 1.45,
                step_nm: 3.0,
                max_gap_nm: 18.0,
                min_arc_nm: 84.0,
                min_verified_z: 6.60,
                paint_r_nm: 2.5,
                claim_r_nm: 4.4,
            }
        }
    }
}

/// Runs both thick hollow/bundle microtubule detection and fine-scale thin filament / actin-bundle
/// detection (Tri-Party Reconciled v5 + Pillar 0 Pyramid + Pillar 1 Gap Completion).
pub fn detect_rods(
    raw_vol: &[f32],
    pos_std_vol: &[f32],
    n: [usize; 3],
    apix_a: [f32; 3],
    dark_density: bool,
    exclude_mask: &[bool],
    detect_thin: bool,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> RodResult {
    detect_rods_with_opts(
        raw_vol,
        pos_std_vol,
        n,
        apix_a,
        dark_density,
        exclude_mask,
        detect_thin,
        &ThinFilamentOpts::default(),
        progress,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn detect_rods_with_opts(
    raw_vol: &[f32],
    pos_std_vol: &[f32],
    n: [usize; 3],
    apix_a: [f32; 3],
    dark_density: bool,
    exclude_mask: &[bool],
    detect_thin: bool,
    thin_opts: &ThinFilamentOpts,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> RodResult {
    let mean_px = (apix_a[0] + apix_a[1] + apix_a[2]) / 3.0;
    progress("自动分割：微管与管状束检测", 0, 2);

    let mt_res = crate::filaments::find_detailed(raw_vol, n, mean_px, dark_density);
    let mt_mask = if mt_res.filaments.is_empty() {
        vec![false; n[0] * n[1] * n[2]]
    } else {
        crate::filaments::mask(&mt_res.filaments, n, mean_px)
    };
    let bundle_mask = if mt_res.bundles.is_empty() {
        vec![false; n[0] * n[1] * n[2]]
    } else {
        crate::filaments::mask(&mt_res.bundles, n, mean_px)
    };

    if !detect_thin || mean_px > 22.0 {
        return RodResult {
            microtubules_mask: mt_mask,
            microtubules_count: mt_res.filaments.len(),
            microtubules_lengths_nm: mt_res.filaments.iter().map(|f| f.length).collect(),
            lumen_checked: mt_res.lumen_checked,
            tube_bundles_mask: bundle_mask,
            tube_bundles_count: mt_res.bundles.len(),
            thin_filaments_mask: vec![false; n[0] * n[1] * n[2]],
            thin_filaments_components: 0,
            thin_polylines: Vec::new(),
            thin_is_bundle: true,
            thin_detector: "none".into(),
            thin_graph: None,
        };
    }

    progress("自动分割：细丝与肌动蛋白丝束检测", 1, 2);
    let (thin_full, tracks, thin_detector, thin_graph) =
        detect_thin_filaments_with_opts(pos_std_vol, n, apix_a, exclude_mask, &mt_mask, thin_opts);

    if let Ok(dump_path) = std::env::var("TMV_ROD_DUMP_TRACKS") {
        if !dump_path.trim().is_empty() {
            if let Ok(json) = serde_json::to_string_pretty(&tracks) {
                let _ = std::fs::write(&dump_path, json);
            }
        }
    }

    let comps = tracks.len();
    RodResult {
        microtubules_mask: mt_mask,
        microtubules_count: mt_res.filaments.len(),
        microtubules_lengths_nm: mt_res.filaments.iter().map(|f| f.length).collect(),
        lumen_checked: mt_res.lumen_checked,
        tube_bundles_mask: bundle_mask,
        tube_bundles_count: mt_res.bundles.len(),
        thin_filaments_mask: thin_full,
        thin_filaments_components: comps,
        thin_polylines: tracks,
        thin_is_bundle: mean_px >= 11.0,
        thin_detector,
        thin_graph: Some(thin_graph),
    }
}

/// Trilinear interpolation on grid `m`, returning `None` strictly outside `[0, m-1]`.
#[inline]
pub fn sample_trilinear_m(v: &[f32], m: [usize; 3], x: f32, y: f32, z: f32) -> Option<f32> {
    let [mx, my, mz] = m;
    if x < 0.0 || y < 0.0 || z < 0.0 || x > (mx - 1) as f32 || y > (my - 1) as f32 || z > (mz - 1) as f32 {
        return None;
    }
    let x0 = (x.floor() as usize).min(mx - 1);
    let y0 = (y.floor() as usize).min(my - 1);
    let z0 = (z.floor() as usize).min(mz - 1);
    let x1 = (x0 + 1).min(mx - 1);
    let y1 = (y0 + 1).min(my - 1);
    let z1 = (z0 + 1).min(mz - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let fz = z - z0 as f32;
    let at = |ix: usize, iy: usize, iz: usize| v[(iz * my + iy) * mx + ix];
    let c00 = at(x0, y0, z0) * (1.0 - fx) + at(x1, y0, z0) * fx;
    let c10 = at(x0, y1, z0) * (1.0 - fx) + at(x1, y1, z0) * fx;
    let c01 = at(x0, y0, z1) * (1.0 - fx) + at(x1, y0, z1) * fx;
    let c11 = at(x0, y1, z1) * (1.0 - fx) + at(x1, y1, z1) * fx;
    let c0 = c00 * (1.0 - fy) + c10 * fy;
    let c1 = c01 * (1.0 - fy) + c11 * fy;
    Some(c0 * (1.0 - fz) + c1 * fz)
}

/// In-place 3D FFT (`inverse == true` applies conjugate + 1/N scaling) on dimensions `[nx, ny, nz]`
/// where every dimension is a power of two.
fn fft3_in_place(re: &mut [f32], im: &mut [f32], dims: [usize; 3], inverse: bool) {
    let [nx, ny, nz] = dims;
    let plane = nx * ny;
    if inverse {
        im.par_iter_mut().for_each(|v| *v = -*v);
    }

    let fx = Fft::new(nx);
    let fy = Fft::new(ny);
    let fz = Fft::new(nz);

    // 1. X rows (contiguous)
    re.par_chunks_mut(nx)
        .zip(im.par_chunks_mut(nx))
        .for_each(|(rx, ix)| fx.run(rx, ix));

    // 2. Y columns per Z plane
    re.par_chunks_mut(plane)
        .zip(im.par_chunks_mut(plane))
        .for_each(|(rp, ip)| {
            let mut col_r = vec![0f32; ny];
            let mut col_i = vec![0f32; ny];
            for x in 0..nx {
                for y in 0..ny {
                    col_r[y] = rp[y * nx + x];
                    col_i[y] = ip[y * nx + x];
                }
                fy.run(&mut col_r, &mut col_i);
                for y in 0..ny {
                    rp[y * nx + x] = col_r[y];
                    ip[y * nx + x] = col_i[y];
                }
            }
        });

    // 3. Z fibers across XY (tiled in Y rows for parallel cache friendliness)
    let mut zr = vec![0f32; nx * ny * nz];
    let mut zi = vec![0f32; nx * ny * nz];
    // Transpose (z, y, x) -> (y, x, z) so each Z fiber is contiguous
    zr.par_chunks_mut(nx * nz)
        .zip(zi.par_chunks_mut(nx * nz))
        .enumerate()
        .for_each(|(y, (row_r, row_i))| {
            for x in 0..nx {
                let dst = x * nz;
                for z in 0..nz {
                    let src = z * plane + y * nx + x;
                    row_r[dst + z] = re[src];
                    row_i[dst + z] = im[src];
                }
                fz.run(&mut row_r[dst..dst + nz], &mut row_i[dst..dst + nz]);
            }
        });

    // Transpose back (y, x, z) -> (z, y, x)
    let scale = if inverse { 1.0 / (nx * ny * nz) as f32 } else { 1.0 };
    re.par_chunks_mut(plane)
        .zip(im.par_chunks_mut(plane))
        .enumerate()
        .for_each(|(z, (rp, ip))| {
            for y in 0..ny {
                let row_off = y * nx * nz;
                let dst_row = y * nx;
                for x in 0..nx {
                    let s = row_off + x * nz + z;
                    rp[dst_row + x] = zr[s] * scale;
                    ip[dst_row + x] = if inverse { -zi[s] * scale } else { zi[s] };
                }
            }
        });
}

#[inline]
fn fft_freq(i: usize, n: usize, apix_nm: f32) -> f32 {
    let k = if i <= n / 2 { i as f32 } else { (i as isize - n as isize) as f32 };
    k / (n as f32 * apix_nm)
}

#[inline]
fn next_pow2_min(v: usize, min_v: usize) -> usize {
    v.max(min_v).next_power_of_two()
}

pub(crate) fn block_quantile_whitened_dog_3d_pub(
    vol: &[f32],
    dims: [usize; 3],
    apix_nm: [f32; 3],
    sigma1_nm: f32,
    sigma2_nm: f32,
) -> (Vec<f32>, Vec<f32>, [usize; 3]) {
    block_quantile_whitened_dog_3d(vol, dims, apix_nm, sigma1_nm, sigma2_nm, None)
}

/// Computes exact alias-free Wiener-Khinchin per-direction 24 nm null SDs, median block SD,
/// and `AutoCovField` directly from `s_eff_blk` (used by Hybrid `TmvSegNet-F` in `filament_net.rs`).
pub(crate) fn analytical_verify_dir_sds_pub(
    s_eff_blk: &[f32],
    blk_dims: [usize; 3],
    apix_nm: [f32; 3],
) -> (Vec<f32>, f32, Arc<AutoCovField>) {
    let autocov = Arc::new(AutoCovField::from_psd(s_eff_blk, blk_dims, apix_nm));
    let dirs = build_hemisphere_dirs();
    let (sds, med) = analytical_verify_dir_sds(&autocov, &dirs);
    (sds, med, autocov)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProfileMode {
    /// Large XY tiles: use local tile directional PSD (captures cellular `k_y = 0` streaks)
    /// while flooring `med_vol_sd` and `bg_sd` from below with the global interior median
    /// so empty-ice tiles never amplify and dense-cytoplasm tiles never over-amplify!
    FloorOnly,
    /// Tight L2 `bin1` ROIs cropped around a bundle: use full-volume `w_blk` & `s_eff_blk`
    /// (prevents bundle self-contamination) while still preventing cytoplasm over-amplification.
    ReplacePsd,
}

/// Shared global whitening & normalization profile computed ONCE across the full volume
/// so tiled L1 (`FloorOnly`) and tight L2 ROIs (`ReplacePsd`) stay calibrated across
/// ice-rich and cytoplasm-rich regions (`C5`).
struct GlobalWhiteningProfile {
    mode: ProfileMode,
    med_vol_sd: f32,
    blk_dims: [usize; 3],
    med_apix_nm: [f32; 3],
    w_blk: Vec<f32>,
    s_eff_blk: Vec<f32>,
    bg_sd: f32,
}

/// Separable 1-pass gentle `[0.15, 0.70, 0.15]` periodic 3D frequency smoother:
/// keeps the real-space whitening kernel compact while preserving 70% of razor-thin `k_y = 0`
/// tilt-axis streak planes (replacing the old triple `3x3x3` box blur that smeared out 74%!).
fn smooth_psd_gentle_periodic(src: &[f32], dims: [usize; 3]) -> Vec<f32> {
    let [bx, by, bz] = dims;
    let len = bx * by * bz;
    let mut a = vec![0.0f32; len];
    // X pass
    for z in 0..bz {
        let zb = z * by * bx;
        for y in 0..by {
            let row = zb + y * bx;
            for x in 0..bx {
                let xm = (x + bx - 1) % bx;
                let xp = (x + 1) % bx;
                a[row + x] = 0.15 * src[row + xm] + 0.70 * src[row + x] + 0.15 * src[row + xp];
            }
        }
    }
    let mut b = vec![0.0f32; len];
    // Y pass
    for z in 0..bz {
        let zb = z * by * bx;
        for y in 0..by {
            let ym = zb + ((y + by - 1) % by) * bx;
            let yc = zb + y * bx;
            let yp = zb + ((y + 1) % by) * bx;
            for x in 0..bx {
                b[yc + x] = 0.15 * a[ym + x] + 0.70 * a[yc + x] + 0.15 * a[yp + x];
            }
        }
    }
    // Z pass
    let mut out = vec![0.0f32; len];
    let plane = bx * by;
    for z in 0..bz {
        let zm = ((z + bz - 1) % bz) * plane;
        let zc = z * plane;
        let zp = ((z + 1) % bz) * plane;
        for i in 0..plane {
            out[zc + i] = 0.15 * b[zm + i] + 0.70 * b[zc + i] + 0.15 * b[zp + i];
        }
    }
    out
}

/// Computes `(w_blk, s_eff_blk)` from raw 20th-percentile block PSD `p_bg_raw`:
/// uses a gentle 1-pass smoothed `p_bg_sm` for compact real-space whitening gain `w_blk`,
/// and preserves un-smeared `p_bg_raw.max(p_bg_sm)` in `s_eff_blk` so `AutoCovField` captures
/// 100% of razor-thin `k_y = 0` tilt-axis streak variance (`C3` / Party A `BLOCKER-A2`).
fn compute_whitening_gain_and_seff(
    p_bg_raw: &[f32],
    blk_dims: [usize; 3],
    apix_nm: [f32; 3],
    sigma1_nm: f32,
    sigma2_nm: f32,
) -> (Vec<f32>, Vec<f32>) {
    let [bx, by, bz] = blk_dims;
    let b_len = bx * by * bz;
    let p_bg_sm = smooth_psd_gentle_periodic(p_bg_raw, blk_dims);

    let mut k_max = 0.0f32;
    let mut kr_b = vec![0f32; b_len];
    for z in 0..bz {
        let kz = fft_freq(z, bz, apix_nm[2]);
        for y in 0..by {
            let ky = fft_freq(y, by, apix_nm[1]);
            for x in 0..bx {
                let kx = fft_freq(x, bx, apix_nm[0]);
                let kr = (kx * kx + ky * ky + kz * kz).sqrt();
                kr_b[(z * by + y) * bx + x] = kr;
                if kr > k_max {
                    k_max = kr;
                }
            }
        }
    }
    let n_shells = 32usize;
    let mut shells: Vec<Vec<f32>> = vec![Vec::new(); n_shells];
    for i in 0..b_len {
        let b = ((kr_b[i] / (k_max + 1e-6)) * n_shells as f32) as usize;
        shells[b.min(n_shells - 1)].push(p_bg_sm[i]);
    }
    let mut shell_med = vec![1e-6f32; n_shells];
    for (s, v) in shells.iter_mut().enumerate() {
        if !v.is_empty() {
            v.sort_unstable_by(f32::total_cmp);
            shell_med[s] = v[v.len() / 2].max(1e-8);
        }
    }
    let mut sorted_sm = shell_med.clone();
    sorted_sm.sort_unstable_by(f32::total_cmp);
    let rad_floor = sorted_sm[n_shells / 5].max(1e-8);
    let rad_ref = sorted_sm[n_shells / 2].max(1e-8);

    let two_pi2 = 2.0 * PI * PI;
    let mut w_blk = vec![0f32; b_len];
    let mut s_eff_blk = vec![0f32; b_len];
    for i in 0..b_len {
        let kr = kr_b[i];
        let k2 = kr * kr;
        let b = (((kr / (k_max + 1e-6)) * n_shells as f32) as usize).min(n_shells - 1);
        let rmed = shell_med[b];
        let pb_sm = p_bg_sm[i];
        let pb_peak = p_bg_raw[i].max(pb_sm);
        let alive = if pb_peak >= 0.01 * rmed { 1.0f32 } else { 0.0f32 };
        let p_eff_w = 0.85 * pb_sm + 0.15 * rmed;
        let w_rel = (rmed / p_eff_w.max(1e-8)).sqrt().clamp(0.35, 2.0) * alive;
        let w_rad = (rad_ref / rmed.max(rad_floor)).sqrt().clamp(0.5, 2.0);
        let h_dog = (-two_pi2 * sigma1_nm * sigma1_nm * k2).exp()
            - (-two_pi2 * sigma2_nm * sigma2_nm * k2).exp();
        let hw = h_dog * w_rel * w_rad;
        w_blk[i] = w_rel * w_rad;
        s_eff_blk[i] = pb_peak * hw * hw;
    }
    (w_blk, s_eff_blk)
}

/// Computes a Hann-windowed 3D periodogram for a single `[bx, by, bz]` block (no blurring!).
fn block_hann_periodogram(
    block: &[f32],
    blk_dims: [usize; 3],
    win: &[f32],
    inv_win_norm: f32,
    fx_b: &Fft,
    fy_b: &Fft,
    fz_b: &Fft,
) -> Vec<f32> {
    let [bx, by, bz] = blk_dims;
    let b_len = bx * by * bz;
    let mut re = vec![0f32; b_len];
    let mut im = vec![0f32; b_len];
    let mean = block.iter().map(|&v| v as f64).sum::<f64>() / b_len.max(1) as f64;
    let m = mean as f32;
    for i in 0..b_len {
        re[i] = (block[i] - m) * win[i];
    }
    for chunk_idx in 0..(by * bz) {
        let off = chunk_idx * bx;
        fx_b.run(&mut re[off..off + bx], &mut im[off..off + bx]);
    }
    let mut col_r = vec![0f32; by];
    let mut col_i = vec![0f32; by];
    for z in 0..bz {
        let plane_off = z * bx * by;
        for x in 0..bx {
            for y in 0..by {
                col_r[y] = re[plane_off + y * bx + x];
                col_i[y] = im[plane_off + y * bx + x];
            }
            fy_b.run(&mut col_r, &mut col_i);
            for y in 0..by {
                re[plane_off + y * bx + x] = col_r[y];
                im[plane_off + y * bx + x] = col_i[y];
            }
        }
    }
    let mut fib_r = vec![0f32; bz];
    let mut fib_i = vec![0f32; bz];
    for y in 0..by {
        for x in 0..bx {
            for z in 0..bz {
                let idx = (z * by + y) * bx + x;
                fib_r[z] = re[idx];
                fib_i[z] = im[idx];
            }
            fz_b.run(&mut fib_r, &mut fib_i);
            for z in 0..bz {
                let idx = (z * by + y) * bx + x;
                re[idx] = (fib_r[z] * fib_r[z] + fib_i[z] * fib_i[z]) * inv_win_norm;
            }
        }
    }
    re
}

/// 64³ (or 128³ on fine bin1 grids) half-overlapping Hann-windowed 20th-percentile 3D directional
/// PSD whitening + isotropic 3D DoG (`σ_1 = 2.0 nm, σ_2 = 3.2 nm`) in one 3D FFT pair.
/// When `global_profile` is `Some`, applies the shared global `w_blk` and `bg_sd` so tiled runs
/// maintain identical calibration across empty-ice and dense-cytoplasm tiles (`C5`).
fn block_quantile_whitened_dog_3d(
    vol: &[f32],
    dims: [usize; 3],
    apix_nm: [f32; 3],
    sigma1_nm: f32,
    sigma2_nm: f32,
    global_profile: Option<&GlobalWhiteningProfile>,
) -> (Vec<f32>, Vec<f32>, [usize; 3]) {
    let [mx, my, mz] = dims;
    let pick_blk = |dim: usize, apix: f32| -> usize {
        if dim >= 256 && apix < 0.85 {
            128
        } else if dim >= 112 {
            64
        } else if dim >= 48 {
            32
        } else {
            16
        }
    };

    let block_starts = |dim: usize, b: usize| -> Vec<usize> {
        if dim <= b {
            return vec![0];
        }
        let step = (b / 2).max(1);
        let mut s: Vec<usize> = (0..=dim - b).step_by(step).collect();
        if *s.last().unwrap() != dim - b {
            s.push(dim - b);
        }
        // Cap to ~6 starts per axis while ALWAYS preserving the final `dim - b` start (`Claude m3`)
        if s.len() > 6 {
            let stride = (s.len() as f32 / 6.0).ceil() as usize;
            s = s.into_iter().step_by(stride.max(1)).collect();
            if *s.last().unwrap() != dim - b {
                s.push(dim - b);
            }
        }
        s
    };

    let use_preset_psd = global_profile.is_some_and(|gp| gp.mode == ProfileMode::ReplacePsd);
    let (blk_dims, w_blk, s_eff_blk, coords_opt, bg_sd_floor) = if use_preset_psd {
        let gp = global_profile.unwrap();
        let xs = block_starts(mx, gp.blk_dims[0].min(mx));
        let ys = block_starts(my, gp.blk_dims[1].min(my));
        let zs = block_starts(mz, gp.blk_dims[2].min(mz));
        let mut coords = Vec::with_capacity(xs.len() * ys.len() * zs.len());
        for &z0 in &zs {
            for &y0 in &ys {
                for &x0 in &xs {
                    coords.push((x0, y0, z0));
                }
            }
        }
        (
            gp.blk_dims,
            gp.w_blk.clone(),
            gp.s_eff_blk.clone(),
            Some(coords),
            Some(gp.bg_sd),
        )
    } else {
        let bx = pick_blk(mx, apix_nm[0]);
        let by = pick_blk(my, apix_nm[1]);
        let bz = pick_blk(mz, apix_nm[2]);
        let blk_dims = [bx, by, bz];
        let b_len = bx * by * bz;

        let hann1 = |n: usize| -> Vec<f32> {
            (0..n).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / n as f32).cos()).collect()
        };
        let wx = hann1(bx);
        let wy = hann1(by);
        let wz = hann1(bz);
        let mut win = vec![0f32; b_len];
        let mut win_norm = 0.0f64;
        for z in 0..bz {
            for y in 0..by {
                let wzy = wz[z] * wy[y];
                for x in 0..bx {
                    let w = wzy * wx[x];
                    win[(z * by + y) * bx + x] = w;
                    win_norm += (w as f64) * (w as f64);
                }
            }
        }
        let inv_win_norm = (1.0 / win_norm.max(1e-9)) as f32;

        let xs = block_starts(mx, bx);
        let ys = block_starts(my, by);
        let zs = block_starts(mz, bz);
        let mut coords = Vec::with_capacity(xs.len() * ys.len() * zs.len());
        for &z0 in &zs {
            for &y0 in &ys {
                for &x0 in &xs {
                    coords.push((x0, y0, z0));
                }
            }
        }

        let fx_b = Fft::new(bx);
        let fy_b = Fft::new(by);
        let fz_b = Fft::new(bz);

        let psds: Vec<Vec<f32>> = coords
            .par_iter()
            .map(|&(x0, y0, z0)| {
                let mut blk = vec![0f32; b_len];
                for z in 0..bz {
                    let zz = (z0 + z).min(mz - 1);
                    for y in 0..by {
                        let yy = (y0 + y).min(my - 1);
                        let src_row = (zz * my + yy) * mx;
                        let dst_row = (z * by + y) * bx;
                        for x in 0..bx {
                            blk[dst_row + x] = vol[src_row + (x0 + x).min(mx - 1)];
                        }
                    }
                }
                block_hann_periodogram(&blk, blk_dims, &win, inv_win_norm, &fx_b, &fy_b, &fz_b)
            })
            .collect();

        // 20th percentile across blocks -> captures stationary WBP streaks, rejects localized bundles!
        let n_blk = psds.len();
        let q_idx = ((n_blk as f32 - 1.0) * 0.20).round().clamp(0.0, (n_blk - 1) as f32) as usize;
        let p_bg_raw: Vec<f32> = (0..b_len)
            .into_par_iter()
            .map(|i| {
                let mut vals: Vec<f32> = psds.iter().map(|p| p[i]).collect();
                vals.sort_unstable_by(f32::total_cmp);
                vals[q_idx]
            })
            .collect();
        drop(psds);

        let (w_blk, s_eff_blk) =
            compute_whitening_gain_and_seff(&p_bg_raw, blk_dims, apix_nm, sigma1_nm, sigma2_nm);
        (blk_dims, w_blk, s_eff_blk, Some(coords), global_profile.map(|gp| gp.bg_sd))
    };
    let [bx, by, bz] = blk_dims;
    let prof_apix_nm = if use_preset_psd {
        global_profile.unwrap().med_apix_nm
    } else {
        apix_nm
    };
    let two_pi2 = 2.0 * PI * PI;

    // Pad volume to next power-of-2 with smooth mirror-reflection padding (ZERO edge-wrap artifacts!)
    let pad_r = 8usize;
    let px = next_pow2_min(mx + 2 * pad_r, 32);
    let py = next_pow2_min(my + 2 * pad_r, 32);
    let pz = next_pow2_min(mz + 2 * pad_r, 16);
    let p_len = px * py * pz;
    let mut re = vec![0f32; p_len];
    let mut im = vec![0f32; p_len];

    let reflect = |idx: isize, len: usize| -> usize {
        if len <= 1 {
            return 0;
        }
        let mut i = idx;
        while i < 0 || i >= len as isize {
            if i < 0 {
                i = -i;
            }
            if i >= len as isize {
                i = 2 * (len as isize - 1) - i;
            }
        }
        i as usize
    };
    let taper_w = |pos: usize, orig: usize, pad: usize| -> f32 {
        if pos < orig {
            1.0
        } else {
            let d = (pos - orig).min(pad.saturating_sub(pos));
            if d >= pad_r {
                0.0
            } else {
                0.5 * (1.0 + (PI * d as f32 / pad_r as f32).cos())
            }
        }
    };
    let p_plane = px * py;
    re.par_chunks_mut(p_plane).enumerate().for_each(|(z, plane)| {
        let wz_t = taper_w(z, mz, pz);
        if wz_t <= 0.0 {
            return;
        }
        let sz = if z < mz {
            z
        } else if z - mz < pad_r {
            reflect(z as isize, mz)
        } else {
            reflect(z as isize - pz as isize, mz)
        };
        for y in 0..py {
            let wy_t = taper_w(y, my, py) * wz_t;
            if wy_t <= 0.0 {
                continue;
            }
            let sy = if y < my {
                y
            } else if y - my < pad_r {
                reflect(y as isize, my)
            } else {
                reflect(y as isize - py as isize, my)
            };
            let src_row = (sz * my + sy) * mx;
            let dst_row = y * px;
            for x in 0..px {
                let wx_t = taper_w(x, mx, px) * wy_t;
                if wx_t <= 0.0 {
                    continue;
                }
                let sx = if x < mx {
                    x
                } else if x - mx < pad_r {
                    reflect(x as isize, mx)
                } else {
                    reflect(x as isize - px as isize, mx)
                };
                plane[dst_row + x] = vol[src_row + sx] * wx_t;
            }
        }
    });

    fft3_in_place(&mut re, &mut im, [px, py, pz], false);

    // Map full frequency grid to block frequency grid & apply H_dog * W_blk
    let map_freq_idx = |f: f32, b: usize, apix: f32| -> usize {
        let df = 1.0 / (b as f32 * apix);
        let k = (f / df).round() as isize;
        let m = k.rem_euclid(b as isize) as usize;
        m.min(b - 1)
    };
    let ix_map: Vec<usize> = (0..px)
        .map(|x| map_freq_idx(fft_freq(x, px, apix_nm[0]), bx, prof_apix_nm[0]))
        .collect();
    let iy_map: Vec<usize> = (0..py)
        .map(|y| map_freq_idx(fft_freq(y, py, apix_nm[1]), by, prof_apix_nm[1]))
        .collect();
    let iz_map: Vec<usize> = (0..pz)
        .map(|z| map_freq_idx(fft_freq(z, pz, apix_nm[2]), bz, prof_apix_nm[2]))
        .collect();
    let kx_f: Vec<f32> = (0..px).map(|x| fft_freq(x, px, apix_nm[0])).collect();
    let ky_f: Vec<f32> = (0..py).map(|y| fft_freq(y, py, apix_nm[1])).collect();
    let kz_f: Vec<f32> = (0..pz).map(|z| fft_freq(z, pz, apix_nm[2])).collect();

    re.par_chunks_mut(p_plane)
        .zip(im.par_chunks_mut(p_plane))
        .enumerate()
        .for_each(|(z, (rp, ip))| {
            let kz2 = kz_f[z] * kz_f[z];
            let zb = iz_map[z] * bx * by;
            for y in 0..py {
                let kyz2 = kz2 + ky_f[y] * ky_f[y];
                let yb = zb + iy_map[y] * bx;
                let row = y * px;
                for x in 0..px {
                    let k2 = kyz2 + kx_f[x] * kx_f[x];
                    let h_dog = (-two_pi2 * sigma1_nm * sigma1_nm * k2).exp()
                        - (-two_pi2 * sigma2_nm * sigma2_nm * k2).exp();
                    let gain = h_dog * w_blk[yb + ix_map[x]];
                    rp[row + x] *= gain;
                    ip[row + x] *= gain;
                }
            }
        });

    fft3_in_place(&mut re, &mut im, [px, py, pz], true);
    drop(im);

    // Crop back to original dims
    let mut filt = vec![0f32; mx * my * mz];
    filt.par_chunks_mut(mx * my).enumerate().for_each(|(z, dst_p)| {
        let src_p = z * p_plane;
        for y in 0..my {
            dst_p[y * mx..(y + 1) * mx].copy_from_slice(&re[src_p + y * px..src_p + y * px + mx]);
        }
    });
    drop(re);

    // Bundle-proof background scale: 25th percentile of local block MADs, floored by global interior
    // `bg_sd_floor` so empty-ice tiles never amplify while dense cytoplasm stays at exact SD = 1.0!
    let bg_sd = {
        let coords = coords_opt.unwrap_or_default();
        let bx_s = bx.min(mx);
        let by_s = by.min(my);
        let bz_s = bz.min(mz);
        let mut blk_sds: Vec<f32> = coords
            .par_iter()
            .map(|&(x0, y0, z0)| {
                let mut vals = Vec::with_capacity((bx_s * by_s * bz_s) / 4 + 1);
                for z in (0..bz_s).step_by(2) {
                    let zz = (z0 + z).min(mz - 1);
                    for y in (0..by_s).step_by(2) {
                        let yy = (y0 + y).min(my - 1);
                        let row = (zz * my + yy) * mx;
                        for x in (0..bx_s).step_by(2) {
                            vals.push(filt[row + (x0 + x).min(mx - 1)]);
                        }
                    }
                }
                let (_, sd) = robust_median_mad(&vals);
                sd
            })
            .collect();
        blk_sds.sort_unstable_by(f32::total_cmp);
        let local_sd = if blk_sds.is_empty() {
            1.0
        } else {
            blk_sds[(blk_sds.len() / 4).min(blk_sds.len().saturating_sub(1))]
        };
        let floored = match bg_sd_floor {
            Some(g_sd) => local_sd.max(g_sd),
            None => local_sd,
        };
        floored.max(1e-6)
    };
    let inv_bg = 1.0 / bg_sd;
    filt.par_iter_mut().for_each(|v| *v *= inv_bg);

    (filt, s_eff_blk, blk_dims)
}

/// Builds a shared `GlobalWhiteningProfile` from ~36–48 strided `64³` medium-grid blocks sampled
/// evenly across the full volume (using `read_block` callback so BOTH in-memory `&[f32]` AND
/// out-of-core `SlabSource` run in < 100 MB RAM and < 0.3 s without materializing the full volume!).
fn estimate_global_whitening_profile<F>(
    full_dims: [usize; 3],
    full_apix_a: [f32; 3],
    med_sd: (f32, f32),
    bright_density: bool,
    already_pos_std: bool,
    read_block: F,
) -> Option<GlobalWhiteningProfile>
where
    F: Fn([usize; 3], [usize; 3]) -> Option<Vec<f32>> + Sync,
{
    let mean_px = (full_apix_a[0] + full_apix_a[1] + full_apix_a[2]) / 3.0;
    let target_a = if mean_px >= 11.5 { mean_px } else { 11.5 };
    estimate_global_whitening_profile_at(
        full_dims,
        full_apix_a,
        target_a,
        2.0,
        3.2,
        ProfileMode::FloorOnly,
        med_sd,
        bright_density,
        already_pos_std,
        read_block,
    )
}

#[allow(clippy::too_many_arguments)]
fn estimate_global_whitening_profile_at<F>(
    full_dims: [usize; 3],
    full_apix_a: [f32; 3],
    target_a: f32,
    sigma1_nm: f32,
    sigma2_nm: f32,
    mode: ProfileMode,
    med_sd: (f32, f32),
    bright_density: bool,
    already_pos_std: bool,
    read_block: F,
) -> Option<GlobalWhiteningProfile>
where
    F: Fn([usize; 3], [usize; 3]) -> Option<Vec<f32>> + Sync,
{
    let scale = [
        (target_a / full_apix_a[0].max(0.1)).max(1.0),
        (target_a / full_apix_a[1].max(0.1)).max(1.0),
        (target_a / full_apix_a[2].max(0.1)).max(1.0),
    ];
    let med_dims = [
        ((full_dims[0] as f32 / scale[0]).round() as usize).max(16),
        ((full_dims[1] as f32 / scale[1]).round() as usize).max(16),
        ((full_dims[2] as f32 / scale[2]).round() as usize).max(16),
    ];
    let med_apix_nm = [
        (full_apix_a[0] * (full_dims[0] as f32 / med_dims[0] as f32) * 0.1).max(0.05),
        (full_apix_a[1] * (full_dims[1] as f32 / med_dims[1] as f32) * 0.1).max(0.05),
        (full_apix_a[2] * (full_dims[2] as f32 / med_dims[2] as f32) * 0.1).max(0.05),
    ];
    let pick_b = |d: usize, apix: f32| {
        if d >= 256 && apix < 0.85 {
            128
        } else if d >= 112 {
            64
        } else if d >= 48 {
            32
        } else {
            16
        }
    };
    let blk_dims = [
        pick_b(med_dims[0], med_apix_nm[0]),
        pick_b(med_dims[1], med_apix_nm[1]),
        pick_b(med_dims[2], med_apix_nm[2]),
    ];
    let [bx, by, bz] = blk_dims;
    let b_len = bx * by * bz;

    // Sample 4×4×3 = 48 blocks uniformly, keeping Z strictly inside the lamella interior `[12%..88%]`
    // so top/bottom empty-ice vacuum faces don't make up 67% of sampled blocks!
    let sample_starts_range = |lo: usize, hi: usize, k: usize| -> Vec<usize> {
        if hi <= lo || k <= 1 {
            return vec![(lo + hi) / 2];
        }
        let span = hi - lo;
        let mut out = Vec::with_capacity(k);
        for i in 0..k {
            let s = lo + ((i as f64 * span as f64) / (k - 1) as f64).round() as usize;
            if out.last().copied() != Some(s) {
                out.push(s);
            }
        }
        out
    };
    let xs = sample_starts_range(0, med_dims[0].saturating_sub(bx), 4);
    let ys = sample_starts_range(0, med_dims[1].saturating_sub(by), 4);
    let z_max_s = med_dims[2].saturating_sub(bz);
    let z_margin = if z_max_s >= 24 { z_max_s / 5 } else { 0 };
    let zs = sample_starts_range(z_margin, z_max_s.saturating_sub(z_margin).max(z_margin), 3);
    let mut coords = Vec::with_capacity(xs.len() * ys.len() * zs.len());
    for &z0 in &zs {
        for &y0 in &ys {
            for &x0 in &xs {
                coords.push((x0, y0, z0));
            }
        }
    }

    let hann1 = |n: usize| -> Vec<f32> {
        (0..n).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / n as f32).cos()).collect()
    };
    let wx = hann1(bx);
    let wy = hann1(by);
    let wz = hann1(bz);
    let mut win = vec![0f32; b_len];
    let mut win_norm = 0.0f64;
    for z in 0..bz {
        for y in 0..by {
            let wzy = wz[z] * wy[y];
            for x in 0..bx {
                let w = wzy * wx[x];
                win[(z * by + y) * bx + x] = w;
                win_norm += (w as f64) * (w as f64);
            }
        }
    }
    let inv_win_norm = (1.0 / win_norm.max(1e-9)) as f32;
    let fx_b = Fft::new(bx);
    let fy_b = Fft::new(by);
    let fz_b = Fft::new(bz);

    let (g_med, g_sd) = med_sd;
    let sign = if already_pos_std || bright_density { 1.0f32 } else { -1.0f32 };
    let inv_sd = 1.0 / g_sd.max(1e-6);

    // Fetch, standardize, resample to `blk_dims`, record pre-tanh MADs, and compute per-block periodograms
    let raw_blocks: Vec<(Vec<f32>, f32)> = coords
        .par_iter()
        .filter_map(|&(mx0, my0, mz0)| {
            let sx0 = ((mx0 as f64 * full_dims[0] as f64 / med_dims[0] as f64).floor() as usize)
                .min(full_dims[0] - 1);
            let sy0 = ((my0 as f64 * full_dims[1] as f64 / med_dims[1] as f64).floor() as usize)
                .min(full_dims[1] - 1);
            let sz0 = ((mz0 as f64 * full_dims[2] as f64 / med_dims[2] as f64).floor() as usize)
                .min(full_dims[2] - 1);
            let sx1 = (((mx0 + bx) as f64 * full_dims[0] as f64 / med_dims[0] as f64).ceil() as usize)
                .clamp(sx0 + 1, full_dims[0]);
            let sy1 = (((my0 + by) as f64 * full_dims[1] as f64 / med_dims[1] as f64).ceil() as usize)
                .clamp(sy0 + 1, full_dims[1]);
            let sz1 = (((mz0 + bz) as f64 * full_dims[2] as f64 / med_dims[2] as f64).ceil() as usize)
                .clamp(sz0 + 1, full_dims[2]);
            let sdims = [sx1 - sx0, sy1 - sy0, sz1 - sz0];
            let mut raw = read_block([sx0, sy0, sz0], sdims)?;
            for v in &mut raw {
                *v = if v.is_finite() {
                    if already_pos_std {
                        *v
                    } else {
                        sign * (*v - g_med) * inv_sd
                    }
                } else {
                    0.0
                };
            }
            let blk = resample_box(&raw, sdims, blk_dims);
            let (_, b_sd) = robust_median_mad(&blk);
            Some((blk, b_sd))
        })
        .collect();
    if raw_blocks.is_empty() {
        return None;
    }
    let mut pre_sds: Vec<f32> = raw_blocks.iter().map(|(_, s)| *s).collect();
    pre_sds.sort_unstable_by(f32::total_cmp);
    let med_vol_sd = pre_sds[pre_sds.len() / 2].max(1e-6);
    let inv_med_sd = 1.0 / med_vol_sd;
    let blocks: Vec<Vec<f32>> = raw_blocks
        .into_par_iter()
        .map(|(mut blk, _)| {
            // Normalize by global interior median `med_vol_sd` so `4.5 * tanh` operates at true SD ≈ 1.0
            for v in &mut blk {
                let z = *v * inv_med_sd;
                *v = 4.5 * (z / 4.5).tanh();
            }
            blk
        })
        .collect();

    let psds: Vec<Vec<f32>> = blocks
        .par_iter()
        .map(|blk| block_hann_periodogram(blk, blk_dims, &win, inv_win_norm, &fx_b, &fy_b, &fz_b))
        .collect();
    let n_blk = psds.len();
    let q_idx = ((n_blk as f32 - 1.0) * 0.20).round().clamp(0.0, (n_blk - 1) as f32) as usize;
    let p_bg_raw: Vec<f32> = (0..b_len)
        .into_par_iter()
        .map(|i| {
            let mut vals: Vec<f32> = psds.iter().map(|p| p[i]).collect();
            vals.sort_unstable_by(f32::total_cmp);
            vals[q_idx]
        })
        .collect();
    drop(psds);

    let (w_blk, s_eff_blk) =
        compute_whitening_gain_and_seff(&p_bg_raw, blk_dims, med_apix_nm, sigma1_nm, sigma2_nm);

    // Filter each sampled block with `H_dog * w_blk` and measure 25th-percentile interior MAD -> global `bg_sd`!
    let two_pi2 = 2.0 * PI * PI;
    let s1_sq = sigma1_nm * sigma1_nm;
    let s2_sq = sigma2_nm * sigma2_nm;
    let mut hw_blk = vec![0.0f32; b_len];
    for z in 0..bz {
        let kz = fft_freq(z, bz, med_apix_nm[2]);
        for y in 0..by {
            let ky = fft_freq(y, by, med_apix_nm[1]);
            for x in 0..bx {
                let kx = fft_freq(x, bx, med_apix_nm[0]);
                let k2 = kx * kx + ky * ky + kz * kz;
                let h_dog = (-two_pi2 * s1_sq * k2).exp() - (-two_pi2 * s2_sq * k2).exp();
                let idx = (z * by + y) * bx + x;
                hw_blk[idx] = h_dog * w_blk[idx];
            }
        }
    }
    let inv_b = 1.0f32 / b_len as f32;
    let mut blk_sds: Vec<f32> = blocks
        .par_iter()
        .map(|blk| {
            let mut re = blk.clone();
            let mut im = vec![0.0f32; b_len];
            // Forward 3D FFT on this block
            for c in 0..(by * bz) {
                let off = c * bx;
                fx_b.run(&mut re[off..off + bx], &mut im[off..off + bx]);
            }
            let mut cr = vec![0.0f32; by];
            let mut ci = vec![0.0f32; by];
            for z in 0..bz {
                let po = z * bx * by;
                for x in 0..bx {
                    for y in 0..by { cr[y] = re[po + y * bx + x]; ci[y] = im[po + y * bx + x]; }
                    fy_b.run(&mut cr, &mut ci);
                    for y in 0..by { re[po + y * bx + x] = cr[y]; im[po + y * bx + x] = ci[y]; }
                }
            }
            let mut fr = vec![0.0f32; bz];
            let mut fi = vec![0.0f32; bz];
            for y in 0..by {
                for x in 0..bx {
                    for z in 0..bz { let id = (z * by + y) * bx + x; fr[z] = re[id]; fi[z] = im[id]; }
                    fz_b.run(&mut fr, &mut fi);
                    for z in 0..bz {
                        let id = (z * by + y) * bx + x;
                        let g = hw_blk[id];
                        re[id] = fr[z] * g;
                        im[id] = -fi[z] * g; // conjugate for inverse FFT
                    }
                }
            }
            // Inverse 3D FFT
            for c in 0..(by * bz) {
                let off = c * bx;
                fx_b.run(&mut re[off..off + bx], &mut im[off..off + bx]);
            }
            for z in 0..bz {
                let po = z * bx * by;
                for x in 0..bx {
                    for y in 0..by { cr[y] = re[po + y * bx + x]; ci[y] = im[po + y * bx + x]; }
                    fy_b.run(&mut cr, &mut ci);
                    for y in 0..by { re[po + y * bx + x] = cr[y]; im[po + y * bx + x] = ci[y]; }
                }
            }
            for y in 0..by {
                for x in 0..bx {
                    for z in 0..bz { let id = (z * by + y) * bx + x; fr[z] = re[id]; fi[z] = im[id]; }
                    fz_b.run(&mut fr, &mut fi);
                    for z in 0..bz {
                        let id = (z * by + y) * bx + x;
                        re[id] = fr[z] * inv_b;
                    }
                }
            }
            // Measure interior [m..b-m] MAD to exclude circular edge seam
            let mx_m = (bx / 8).min(8);
            let my_m = (by / 8).min(8);
            let mz_m = (bz / 8).min(8);
            let mut vals = Vec::with_capacity(b_len / 8 + 1);
            for z in (mz_m..bz.saturating_sub(mz_m).max(mz_m + 1)).step_by(2) {
                for y in (my_m..by.saturating_sub(my_m).max(my_m + 1)).step_by(2) {
                    let row = (z * by + y) * bx;
                    for x in (mx_m..bx.saturating_sub(mx_m).max(mx_m + 1)).step_by(2) {
                        vals.push(re[row + x]);
                    }
                }
            }
            robust_median_mad(&vals).1
        })
        .collect();
    blk_sds.sort_unstable_by(f32::total_cmp);
    // Use 40th percentile of interior-Z blocks as the global floor (prevents empty-ice pull-down!)
    let q_bg = ((blk_sds.len() as f32 - 1.0) * 0.40).round().clamp(0.0, (blk_sds.len() - 1) as f32) as usize;
    let bg_sd = blk_sds[q_bg].max(1e-6);

    Some(GlobalWhiteningProfile {
        mode,
        med_vol_sd,
        blk_dims,
        med_apix_nm,
        w_blk,
        s_eff_blk,
        bg_sd,
    })
}

/// Generates 136 approximately uniform unoriented 3D hemisphere directions:
/// 24 azimuths × 5 elevations (`-24°, -12°, 0°, +12°, +24°`) + 8 azimuths × 2 steep (`±42°`).
fn build_hemisphere_dirs() -> Vec<[f32; 3]> {
    let mut dirs = Vec::with_capacity(136);
    for &el_deg in &[-24.0f32, -12.0, 0.0, 12.0, 24.0] {
        let er = el_deg.to_radians();
        let (ce, se) = (er.cos(), er.sin());
        for ia in 0..24 {
            let az = ia as f32 * PI / 24.0;
            dirs.push([az.cos() * ce, az.sin() * ce, se]);
        }
    }
    for &el_deg in &[-42.0f32, 42.0] {
        let er = el_deg.to_radians();
        let (ce, se) = (er.cos(), er.sin());
        for ia in 0..8 {
            let az = ia as f32 * PI / 8.0;
            dirs.push([az.cos() * ce, az.sin() * ce, se]);
        }
    }
    dirs
}

/// Computes exact alias-free analytical null SD `σ_k` of the 16-tap discrete line average
/// along each direction `u_k` via `step = 1` Wiener-Khinchin `AutoCovField` (`C2`), always
/// matching physical lag coordinates even when `tap_apix_nm != autocov.apix_nm` (`L2 ReplacePsd`).
fn analytical_dir_sds(
    autocov: &AutoCovField,
    offsets: &[[[isize; 3]; 16]],
    tap_apix_nm: [f32; 3],
) -> Vec<f32> {
    let inv_m2 = 1.0f64 / (16.0 * 16.0);
    let same_grid = (tap_apix_nm[0] - autocov.apix_nm[0]).abs() < 1e-4
        && (tap_apix_nm[1] - autocov.apix_nm[1]).abs() < 1e-4
        && (tap_apix_nm[2] - autocov.apix_nm[2]).abs() < 1e-4;
    let mut sds: Vec<f32> = offsets
        .par_iter()
        .map(|offs| {
            let mut var = 0.0f64;
            if same_grid {
                for i in 0..16 {
                    let oi = offs[i];
                    for j in 0..16 {
                        let oj = offs[j];
                        var += autocov.at_vox_delta(oi[0] - oj[0], oi[1] - oj[1], oi[2] - oj[2]) as f64;
                    }
                }
            } else {
                for i in 0..16 {
                    let oi = offs[i];
                    for j in 0..16 {
                        let oj = offs[j];
                        var += autocov.at_nm_delta(
                            (oi[0] - oj[0]) as f32 * tap_apix_nm[0],
                            (oi[1] - oj[1]) as f32 * tap_apix_nm[1],
                            (oi[2] - oj[2]) as f32 * tap_apix_nm[2],
                        ) as f64;
                    }
                }
            }
            ((var * inv_m2).max(1e-6) as f32).sqrt()
        })
        .collect();
    let mut sorted = sds.clone();
    sorted.sort_unstable_by(f32::total_cmp);
    let floor = (sorted[sorted.len() / 2] * 0.5).max(0.10);
    for v in &mut sds {
        if !v.is_finite() || *v < floor {
            *v = floor;
        }
    }
    sds
}

/// Computes exact alias-free analytical Z-axis (`u = [0, 0, 1]`) null SD for a `tap_s_nm` vertical
/// beam average in physical nm (`C11`: invariant to `tap_apix_nm != autocov.apix_nm`).
fn analytical_z_beam_sd(autocov: &AutoCovField, tap_s_nm: &[f32; 16]) -> f32 {
    let mut var = 0.0f64;
    for i in 0..16 {
        for j in 0..16 {
            var += autocov.at_nm_delta(0.0, 0.0, tap_s_nm[i] - tap_s_nm[j]) as f64;
        }
    }
    ((var / 256.0).max(0.01) as f32).sqrt()
}

/// Computes exact alias-free per-direction analytical null SDs of the 24 nm (7-tap
/// `[-12, -8, -4, 0, 4, 8, 12]` nm) direction-locked verification average across all 136 hemisphere
/// directions via `step = 1` Wiener-Khinchin `AutoCovField` (`C2`).
fn analytical_verify_dir_sds(autocov: &AutoCovField, dirs: &[[f32; 3]]) -> (Vec<f32>, f32) {
    const TAPS_NM: [f32; 7] = [-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0];
    let inv_m2 = 1.0f64 / 49.0;
    let mut sds: Vec<f32> = dirs
        .par_iter()
        .map(|&u| {
            let mut var = 0.0f64;
            for &ti in &TAPS_NM {
                for &tj in &TAPS_NM {
                    let d = ti - tj;
                    var += autocov.at_nm_delta(d * u[0], d * u[1], d * u[2]) as f64;
                }
            }
            ((var * inv_m2).max(0.04) as f32).sqrt().clamp(0.25, 1.35)
        })
        .collect();
    let mut sorted = sds.clone();
    sorted.sort_unstable_by(f32::total_cmp);
    let med = sorted[sorted.len() / 2].clamp(0.32, 1.05);
    let floor = (med * 0.85).max(0.25);
    for v in &mut sds {
        if !v.is_finite() || *v < floor {
            *v = floor;
        }
    }
    (sds, med)
}

/// Builds two orthogonal unit vectors `(w1, w2)` perpendicular to unit tangent `u`,
/// with `w1` lying in the XY plane whenever possible (aligning `w2` with missing-wedge Z).
#[inline]
fn ortho_frame(u: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let xy_l = (u[0] * u[0] + u[1] * u[1]).sqrt();
    let w1 = if xy_l > 1e-4 {
        [-u[1] / xy_l, u[0] / xy_l, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let w2 = [
        u[1] * w1[2] - u[2] * w1[1],
        u[2] * w1[0] - u[0] * w1[2],
        u[0] * w1[1] - u[1] * w1[0],
    ];
    let l2 = (w2[0] * w2[0] + w2[1] * w2[1] + w2[2] * w2[2]).sqrt().max(1e-6);
    (w1, [w2[0] / l2, w2[1] / l2, w2[2] / l2])
}

/// Builds Phase-1 Classical v5 calibrated `FilamentEvidenceField`.
fn build_classical_v5_evidence(
    pos_std_vol: &[f32],
    n: [usize; 3],
    apix_a: [f32; 3],
    exclude_mask: &[bool],
    mt_mask: &[bool],
    use_cfar: bool,
) -> Option<FilamentEvidenceField> {
    build_classical_v5_evidence_with_profile(pos_std_vol, n, apix_a, exclude_mask, mt_mask, use_cfar, None)
}

fn build_classical_v5_evidence_with_profile(
    pos_std_vol: &[f32],
    n: [usize; 3],
    apix_a: [f32; 3],
    exclude_mask: &[bool],
    mt_mask: &[bool],
    use_cfar: bool,
    global_profile: Option<&GlobalWhiteningProfile>,
) -> Option<FilamentEvidenceField> {
    let mean_px = (apix_a[0] + apix_a[1] + apix_a[2]) / 3.0;
    let use_fine_grid = mean_px < 11.5;

    // Medium physical grid (~11.5–15 Å/px): keep Nav42 (7.63 Å/px) at ~11.5 Å/px so 10 nm
    // tightly-packed microvillus bundles stay crisp (~8.7 px pitch, zero bundle smearing!)
    let (m_med, med_apix_a) = if mean_px >= 11.5 {
        work_grid_dims(n, apix_a, mean_px, 56_000_000)
    } else {
        work_grid_dims(n, apix_a, 11.5, 36_000_000)
    };
    let [mx, my, mz] = m_med;
    if mx < 8 || my < 8 || mz < 4 {
        return None;
    }
    let med_len = mx * my * mz;
    let med_apix_nm = [
        (med_apix_a[0] * 0.1).max(0.05),
        (med_apix_a[1] * 0.1).max(0.05),
        (med_apix_a[2] * 0.1).max(0.05),
    ];

    // Resample + standardize (floored by global interior `med_vol_sd` when tiled so empty-ice tiles
    // never amplify while cellular tiles normalize to true SD = 1.0!) + soft gold-bead clamp
    let mut med_vol = resample_box(pos_std_vol, n, m_med);
    let (w_med, w_sd_raw) = robust_median_mad(&med_vol);
    let w_sd = match global_profile {
        Some(gp) => w_sd_raw.max(gp.med_vol_sd),
        None => w_sd_raw,
    };
    if !w_sd.is_finite() || w_sd < 1e-9 {
        return None;
    }
    let inv_wsd = 1.0 / w_sd;
    med_vol.par_iter_mut().for_each(|v| {
        if v.is_finite() {
            let z = (*v - w_med) * inv_wsd;
            *v = 4.5 * (z / 4.5).tanh();
        } else {
            *v = 0.0;
        }
    });

    // Conservative footprint box-OR exclusion mask on medium grid (`C9`: zero Swiss-cheese holes in
    // thin 1-voxel membranes without blunt morphological dilation carving into 85 nm shafts!)
    let excl_union: Vec<bool> = if mt_mask.len() == exclude_mask.len() {
        exclude_mask.par_iter().zip(mt_mask.par_iter()).map(|(&a, &b)| a || b).collect()
    } else {
        exclude_mask.to_vec()
    };
    let excl_med = downsample_mask_any(&excl_union, n, m_med);

    // 1. 64³ Block-Quantile 3D Directional Whitening + Isotropic Band-Pass DoG (2.0 / 3.2 nm)
    let (filt_med_raw, s_eff_blk, blk_dims) =
        block_quantile_whitened_dog_3d(&med_vol, m_med, med_apix_nm, 2.0, 3.2, global_profile);
    // Soft-saturate whitened DoG (`3.5 * tanh(v / 3.5)`) so a single +19σ gold bead, membrane edge,
    // or Z-beam streak cannot hijack a 16-tap line integral or 24 nm block sum, while normal
    // cryo-ET filaments (0.5–2.5σ) remain strictly linear!
    let filt_med: Vec<f32> = filt_med_raw
        .par_iter()
        .map(|&v| 3.5 * (v / 3.5).tanh())
        .collect();
    drop(filt_med_raw);

    // Smooth 6 nm field for true axial-bump sphere competition (Astra R2: l_tube vs l_bead!
    // A 25 nm ribosome peaks at s=0 and drops sharply at ±18 nm along u; a continuous 20-30 nm
    // actin bundle is FLAT along u -> ZERO self-suppression on packed bundles!)
    let inv_ax = 1.0 / med_apix_nm[0];
    let inv_ay = 1.0 / med_apix_nm[1];
    let inv_az = 1.0 / med_apix_nm[2];
    let mut g_sphere = gauss3_aniso(
        &med_vol,
        m_med,
        [(6.0 * inv_ax).max(1.2) as f64, (6.0 * inv_ay).max(1.2) as f64, (6.0 * inv_az).max(1.2) as f64],
    );
    drop(med_vol);
    let (gs_m, gs_s) = robust_median_mad(&g_sphere);
    let inv_gss = 1.0 / gs_s.max(1e-6);
    g_sphere.par_iter_mut().for_each(|v| *v = (*v - gs_m) * inv_gss);

    // 2. Streaming 136-Direction 4-Disjoint-Subsegment Linear Line Scan (L = 64 nm, 16 taps!)
    // Longer 64 nm aperture boosts real long F-actin SNR (+21%) while killing 25 nm cytoplasmic ribosome chains!
    let l_nm = 64.0f32;
    let mut tap_s_nm = [0.0f32; 16];
    let sub_len = l_nm / 4.0;
    let dt = sub_len / 4.0;
    for k in 0..16 {
        tap_s_nm[k] = -0.5 * l_nm + (k as f32 + 0.5) * dt;
    }
    let dirs = build_hemisphere_dirs();

    // Precompute integer voxel offsets `[dx, dy, dz]` for all 136 dirs × 16 taps (blazing fast inner loop!)
    let offsets: Vec<[[isize; 3]; 16]> = dirs
        .iter()
        .map(|u| {
            let mut arr = [[0isize; 3]; 16];
            for k in 0..16 {
                arr[k] = [
                    (tap_s_nm[k] * u[0] * inv_ax).round() as isize,
                    (tap_s_nm[k] * u[1] * inv_ay).round() as isize,
                    (tap_s_nm[k] * u[2] * inv_az).round() as isize,
                ];
            }
            arr
        })
        .collect();
    let autocov_apix = if global_profile.is_some_and(|gp| gp.mode == ProfileMode::ReplacePsd) {
        global_profile.unwrap().med_apix_nm
    } else {
        med_apix_nm
    };
    let autocov = Arc::new(AutoCovField::from_psd(&s_eff_blk, blk_dims, autocov_apix));
    let dir_sds = analytical_dir_sds(&autocov, &offsets, med_apix_nm);
    let z_dir_sd = analytical_z_beam_sd(&autocov, &tap_s_nm);
    let (verify_dir_sds, verify_block_sd) = analytical_verify_dir_sds(&autocov, &dirs);
    // Precompute XY transverse probe offsets `[dx1, dy1, dz1]` (w1 ±4.2 nm, exact 7 nm strand valley!)
    let trans_offsets: Vec<[f32; 3]> = dirs
        .iter()
        .map(|&u| {
            let (w1, _) = ortho_frame(u);
            [4.2 * w1[0] * inv_ax, 4.2 * w1[1] * inv_ay, 4.2 * w1[2] * inv_az]
        })
        .collect();

    let mut score_med = vec![0f32; med_len];
    let mut dir1_med = vec![[0f32; 3]; med_len];
    let mut dir2_med = vec![[0f32; 3]; med_len];
    let mut off_rms_med = vec![1.0f32; med_len];
    let mut q25_raw = if use_cfar { vec![1.0f32; med_len] } else { Vec::new() };

    let plane = mx * my;
    let mxi = mx as isize;
    let myi = my as isize;
    let mzi = mz as isize;
    let k_dirs = dirs.len();

    // Stream Z slices in parallel (< 250 MB total memory!)
    let slice_results: Vec<(Vec<f32>, Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<f32>, Vec<f32>)> = (0..mz)
        .into_par_iter()
        .map(|z| {
            let mut sc_p = vec![0f32; plane];
            let mut d1_p = vec![[0f32; 3]; plane];
            let mut d2_p = vec![[0f32; 3]; plane];
            let mut rms_p = vec![1.0f32; plane];
            let mut cf_p = if use_cfar { vec![1.0f32; plane] } else { Vec::new() };
            if z == 0 || z + 1 >= mz {
                return (sc_p, d1_p, d2_p, rms_p, cf_p);
            }
            let zi = z as isize;
            let mut z_all = vec![0f32; k_dirs];
            let mut z_valid = vec![false; k_dirs];
            let mut z2_buf = if use_cfar { vec![0f32; k_dirs] } else { Vec::new() };

            for y in 1..my - 1 {
                let yi = y as isize;
                let row = y * mx;
                for x in 1..mx - 1 {
                    let i = z * plane + row + x;
                    if excl_med[i] {
                        continue;
                    }
                    // Cheap pre-screen: filament center in whitened DoG must be positive!
                    let c_val = filt_med[i];
                    if c_val <= 0.15 {
                        continue;
                    }
                    let xi = x as isize;
                    let mut best_z = 0.0f32;
                    let mut best_k = 0usize;
                    let mut best_min4 = 0.0f32;
                    let mut sec_z = 0.0f32;
                    let mut sec_k = 0usize;
                    let mut sec_min4 = 0.0f32;
                    let mut mxx = 0.0f32;
                    let mut myy = 0.0f32;
                    let mut mxy = 0.0f32;

                    for k in 0..k_dirs {
                        let offs = &offsets[k];
                        let mut subs = [0.0f32; 4];
                        let mut valid_all = true;
                        let mut pos_taps = 0usize;
                        for s_idx in 0..4 {
                            let mut s_sum = 0.0f32;
                            for t in 0..4 {
                                let o = offs[s_idx * 4 + t];
                                let qx = xi + o[0];
                                let qy = yi + o[1];
                                let qz = zi + o[2];
                                if qx < 0 || qx >= mxi || qy < 0 || qy >= myi || qz < 0 || qz >= mzi {
                                    valid_all = false;
                                    break;
                                }
                                let fv = filt_med[(qz as usize * my + qy as usize) * mx + qx as usize];
                                if fv > 0.08 {
                                    pos_taps += 1;
                                }
                                s_sum += fv;
                            }
                            if !valid_all {
                                break;
                            }
                            subs[s_idx] = s_sum * 0.25;
                        }
                        if !valid_all {
                            z_valid[k] = false;
                            if use_cfar {
                                z2_buf[k] = 0.0;
                            }
                            continue;
                        }
                        let inv_sd = 1.0 / dir_sds[k];
                        let z_k = 0.25 * (subs[0] + subs[1] + subs[2] + subs[3]) * inv_sd;
                        z_all[k] = z_k;
                        z_valid[k] = true;
                        if use_cfar {
                            z2_buf[k] = z_k * z_k;
                        }
                        // Require dense axial continuity (>= 12/16 positive taps along L=64 nm):
                        // kills perpendicular cross-bundle streaks, Z-streaks, and ribosome bead chains!
                        if pos_taps < 12 {
                            continue;
                        }
                        if z_k > 1.5 {
                            let w = (z_k - 1.5) * (z_k - 1.5);
                            let u = dirs[k];
                            mxx += w * u[0] * u[0];
                            myy += w * u[1] * u[1];
                            mxy += w * u[0] * u[1];
                        }
                        if z_k > best_z {
                            // Demote previous best to second if angularly separated (> 32 deg)
                            if best_z > sec_z {
                                let u_new = dirs[k];
                                let u_old = dirs[best_k];
                                let dot = (u_new[0] * u_old[0] + u_new[1] * u_old[1] + u_new[2] * u_old[2]).abs();
                                if dot < 0.85 {
                                    sec_z = best_z;
                                    sec_k = best_k;
                                    sec_min4 = best_min4;
                                }
                            }
                            best_z = z_k;
                            best_k = k;
                            best_min4 = subs[0].min(subs[1]).min(subs[2]).min(subs[3]) * inv_sd;
                        } else if z_k > sec_z {
                            let u_new = dirs[k];
                            let u_best = dirs[best_k];
                            let dot = (u_new[0] * u_best[0] + u_new[1] * u_best[1] + u_new[2] * u_best[2]).abs();
                            if dot < 0.85 {
                                sec_z = z_k;
                                sec_k = k;
                                sec_min4 = subs[0].min(subs[1]).min(subs[2]).min(subs[3]) * inv_sd;
                            }
                        }
                    }

                    // Exact Uncapped Off-Axis Directional RMS (`|u_k · u_best| < 0.76`, strictly >40° off-axis!):
                    // Equalizes local noise amplitude between empty ice (`std=0.75`) and dense ribosome
                    // cytoplasm (`std=1.45` -> 1.93x inflation!) with ZERO self-suppression inside parallel
                    // microvillus actin bundles (where all off-axis lines cross alternating +- valleys)!
                    let u_best = dirs[best_k];
                    let has_sec = sec_z >= 3.5;
                    let u_sec = dirs[sec_k];
                    let mut off_sq = 0.0f32;
                    let mut off_cnt = 0usize;
                    for k in 0..k_dirs {
                        if !z_valid[k] {
                            continue;
                        }
                        let uk = dirs[k];
                        let d1 = (uk[0] * u_best[0] + uk[1] * u_best[1] + uk[2] * u_best[2]).abs();
                        if d1 >= 0.76 {
                            continue;
                        }
                        if has_sec {
                            let d2 = (uk[0] * u_sec[0] + uk[1] * u_sec[1] + uk[2] * u_sec[2]).abs();
                            if d2 >= 0.76 {
                                continue;
                            }
                        }
                        off_sq += z_all[k] * z_all[k];
                        off_cnt += 1;
                    }
                    let off_rms = if off_cnt >= 12 {
                        (off_sq / off_cnt as f32).sqrt().max(1.0)
                    } else {
                        1.0
                    };
                    rms_p[row + x] = off_rms;
                    let best_z_norm = best_z / off_rms;
                    let best_min4_norm = best_min4 / off_rms;

                    if use_cfar {
                        // 25th percentile of z_k^2 / 0.1015 (guaranteed off-axis even at 2-filament crossings!)
                        z2_buf.sort_unstable_by(f32::total_cmp);
                        cf_p[row + x] = (z2_buf[k_dirs / 4] / 0.1015).max(1.0);
                    }

                    // 3-Way Nuisance Competition (v5.2 — off-axis-RMS invariant for long straight F-actin!):
                    // (1) 4-subsegment continuity along 64 nm (rejects 25 nm ribosome chains & gold starbursts!)
                    if best_z_norm < 1.80 || best_min4_norm <= 0.0 || best_min4_norm < 0.28 * best_z_norm {
                        continue;
                    }
                    // (2) 2D XY Linearity tensor (stricter 0.56: kills isotropic cytoplasmic ribosome soup!)
                    let tr = mxx + myy;
                    let df = mxx - myy;
                    let disc = (df * df + 4.0 * mxy * mxy).sqrt();
                    let l1 = 0.5 * (tr + disc);
                    let l2 = (0.5 * (tr - disc)).max(0.0);
                    let lin2d = if l1 > 1e-6 { (l1 - l2) / l1 } else { 0.0 };
                    if lin2d < 0.56 {
                        continue;
                    }
                    // (3) Vertical Z-beam streak competitor + XY transverse valley contrast along the 64 nm line!
                    let mut z_vert_sum = 0.0f32;
                    let mut z_vert_cnt = 0usize;
                    for &d_nm in &tap_s_nm {
                        let qz = zi + (d_nm * inv_az).round() as isize;
                        if qz >= 0 && qz < mzi {
                            z_vert_sum += filt_med[(qz as usize * my + y) * mx + x];
                            z_vert_cnt += 1;
                        }
                    }
                    if z_vert_cnt >= 6 {
                        // Exact Z-axis null SD (`C11`) scaled cleanly if boundary clipped
                        let z_sd_eff = z_dir_sd * (16.0 / z_vert_cnt as f32).sqrt();
                        let z_vert = (z_vert_sum / z_vert_cnt as f32) / z_sd_eff;
                        if z_vert > 0.85 * best_z {
                            continue;
                        }
                    }
                    let t1 = trans_offsets[best_k];
                    let xf = x as f32;
                    let yf = y as f32;
                    let zf = z as f32;
                    let p1p = sample_trilinear_m(&filt_med, m_med, xf + t1[0], yf + t1[1], zf + t1[2]).unwrap_or(c_val);
                    let p1n = sample_trilinear_m(&filt_med, m_med, xf - t1[0], yf - t1[1], zf - t1[2]).unwrap_or(c_val);
                    if c_val <= 0.5 * (p1p + p1n) + 0.14 {
                        continue;
                    }
                    // Check line-integrated XY flanking valleys along ±4.2 nm (4 sample points along u)
                    let mut flank_sum = 0.0f32;
                    let mut line_c_sum = 0.0f32;
                    for &s_nm in &[-20.0f32, -7.0, 7.0, 20.0] {
                        let lx = xf + s_nm * u_best[0] * inv_ax;
                        let ly = yf + s_nm * u_best[1] * inv_ay;
                        let lz = zf + s_nm * u_best[2] * inv_az;
                        line_c_sum += sample_trilinear_m(&filt_med, m_med, lx, ly, lz).unwrap_or(0.0);
                        let fp = sample_trilinear_m(&filt_med, m_med, lx + t1[0], ly + t1[1], lz + t1[2]).unwrap_or(0.0);
                        let fn_ = sample_trilinear_m(&filt_med, m_med, lx - t1[0], ly - t1[1], lz - t1[2]).unwrap_or(0.0);
                        flank_sum += 0.5 * (fp + fn_);
                    }
                    if (line_c_sum - flank_sum) * 0.25 < 0.32 * off_rms {
                        continue;
                    }
                    // (4) Axial-bump ribosome sphere competition
                    let gs0 = g_sphere[i];
                    let gsp = sample_trilinear_m(
                        &g_sphere,
                        m_med,
                        xf + 18.0 * u_best[0] * inv_ax,
                        yf + 18.0 * u_best[1] * inv_ay,
                        zf + 18.0 * u_best[2] * inv_az,
                    )
                    .unwrap_or(gs0);
                    let gsn = sample_trilinear_m(
                        &g_sphere,
                        m_med,
                        xf - 18.0 * u_best[0] * inv_ax,
                        yf - 18.0 * u_best[1] * inv_ay,
                        zf - 18.0 * u_best[2] * inv_az,
                    )
                    .unwrap_or(gs0);
                    let bead_bump = (gs0 - 0.5 * (gsp + gsn)).max(0.0);
                    let score = if bead_bump > 1.8 {
                        (best_z_norm - 0.65 * (bead_bump - 1.8)).max(0.0)
                    } else {
                        best_z_norm
                    };
                    if score > 0.0 {
                        sc_p[row + x] = score;
                        d1_p[row + x] = dirs[best_k];
                        let sec_z_norm = sec_z / off_rms;
                        let sec_min4_norm = sec_min4 / off_rms;
                        if sec_z_norm >= 3.5 && sec_min4_norm > 0.0 && sec_min4_norm >= 0.28 * sec_z_norm {
                            d2_p[row + x] = dirs[sec_k];
                        }
                    }
                }
            }
            (sc_p, d1_p, d2_p, rms_p, cf_p)
        })
        .collect();

    for (z, (sc_p, d1_p, d2_p, rms_p, cf_p)) in slice_results.into_iter().enumerate() {
        let off = z * plane;
        score_med[off..off + plane].copy_from_slice(&sc_p);
        dir1_med[off..off + plane].copy_from_slice(&d1_p);
        dir2_med[off..off + plane].copy_from_slice(&d2_p);
        off_rms_med[off..off + plane].copy_from_slice(&rms_p);
        if use_cfar {
            q25_raw[off..off + plane].copy_from_slice(&cf_p);
        }
    }
    drop(g_sphere);

    // Build locally-equalized physical verification field: divides `filt_med` by smooth local off-axis RMS!
    // Keeps parallel microvillus bundles at 1.0x gain while preventing dense granular cytoplasm (1.9x noise)
    // from inflating disjoint-block `verified_z`!
    let off_rms_sm = gauss3_aniso(
        &off_rms_med,
        m_med,
        [(16.0 * inv_ax).max(1.5) as f64, (16.0 * inv_ay).max(1.5) as f64, (10.0 * inv_az).max(1.2) as f64],
    );
    drop(off_rms_med);
    let verify_med: Vec<f32> = filt_med
        .par_iter()
        .zip(off_rms_sm.par_iter())
        .map(|(&f, &r)| f / r.max(1.0))
        .collect();
    drop(off_rms_sm);

    // Optional Capped Off-Axis CFAR Ablation (`TMV_ROD_CFAR=1`, divisor strictly clipped to [1.0, 1.5]!)
    if use_cfar {
        let s2_sm = gauss3_aniso(
            &q25_raw,
            m_med,
            [(25.0 * inv_ax).max(2.0) as f64, (25.0 * inv_ay).max(2.0) as f64, (15.0 * inv_az).max(1.5) as f64],
        );
        score_med.par_iter_mut().zip(s2_sm.par_iter()).for_each(|(sc, &s2)| {
            let div = s2.max(1.0).sqrt().clamp(1.0, 1.5);
            *sc /= div;
        });
    }
    drop(q25_raw);

    // If native is already coarse (>= 11.5 Å/px), return medium-grid evidence directly!
    if !use_fine_grid {
        return Some(FilamentEvidenceField {
            dims: m_med,
            apix_nm: med_apix_nm,
            score: score_med,
            ridge: verify_med.clone(),
            dir1: dir1_med,
            dir2: dir2_med,
            verify_filt: verify_med,
            verify_block_sd,
            verify_dir_sds,
            verify_autocov: Some(autocov),
            neural_primary: false,
            excl: excl_med,
        });
    }

    // 3. Fine-Grid Transverse Ridge Localization (~9.5 Å/px on Nav42 -> razor-sharp 10 nm strand separation!)
    let (m_fine, fine_apix_a) = work_grid_dims(n, apix_a, mean_px.max(9.5), 56_000_000);
    let [fx, fy, fz] = m_fine;
    let fine_len = fx * fy * fz;
    let fine_apix_nm = [
        (fine_apix_a[0] * 0.1).max(0.05),
        (fine_apix_a[1] * 0.1).max(0.05),
        (fine_apix_a[2] * 0.1).max(0.05),
    ];
    let mut fine_vol = resample_box(pos_std_vol, n, m_fine);
    if global_profile.is_some() {
        fine_vol.par_iter_mut().for_each(|v| {
            *v = if v.is_finite() { 4.5 * (*v / 4.5).tanh() } else { 0.0 };
        });
    } else {
        let (fm, fs) = robust_median_mad(&fine_vol);
        let inv_fs = 1.0 / fs.max(1e-6);
        fine_vol.par_iter_mut().for_each(|v| {
            *v = if v.is_finite() { 4.5 * (((*v - fm) * inv_fs) / 4.5).tanh() } else { 0.0 };
        });
    }

    // Fast separable 3D DoG (1.8 nm, 3.0 nm) on fine grid -> crisp 7 nm strand ridges without brick blur!
    let ifx = 1.0 / fine_apix_nm[0];
    let ify = 1.0 / fine_apix_nm[1];
    let ifz = 1.0 / fine_apix_nm[2];
    let g1 = gauss3_aniso(
        &fine_vol,
        m_fine,
        [(1.8 * ifx).max(0.9) as f64, (1.8 * ify).max(0.9) as f64, (1.8 * ifz).max(0.9) as f64],
    );
    let g2 = gauss3_aniso(
        &fine_vol,
        m_fine,
        [(3.0 * ifx).max(1.5) as f64, (3.0 * ify).max(1.5) as f64, (3.0 * ifz).max(1.5) as f64],
    );
    drop(fine_vol);
    let mut fine_dog: Vec<f32> = g1.par_iter().zip(g2.par_iter()).map(|(&a, &b)| a - b).collect();
    drop(g1);
    drop(g2);
    let (dm, ds) = robust_median_mad(&fine_dog);
    let inv_ds = 1.0 / ds.max(1e-6);
    fine_dog.par_iter_mut().for_each(|v| *v = (*v - dm) * inv_ds);

    // Conservative footprint box-OR exclusion mask on fine grid (`C9`: zero Swiss-cheese holes!)
    let excl_fine = downsample_mask_any(&excl_union, n, m_fine);
    drop(excl_union);

    // Upsample coarse/medium whitened score + orientations & gate strictly by fine transverse ridge crest!
    // (Hao's Multi-Scale Pyramid rule: medium provides denoised high-SNR orientation & score,
    //  fine provides razor-sharp individual 7 nm transverse peaks — NEVER smears into a brick!)
    let mut score_fine = vec![0f32; fine_len];
    let mut dir1_fine = vec![[0f32; 3]; fine_len];
    let mut dir2_fine = vec![[0f32; 3]; fine_len];
    let mut verify_fine = vec![0f32; fine_len];
    let f_plane = fx * fy;

    score_fine
        .par_chunks_mut(f_plane)
        .zip(dir1_fine.par_chunks_mut(f_plane))
        .zip(dir2_fine.par_chunks_mut(f_plane))
        .zip(verify_fine.par_chunks_mut(f_plane))
        .enumerate()
        .for_each(|(z, (((sc_p, d1_p), d2_p), vf_p))| {
            let zm = ((z as f32 + 0.5) * mz as f32 / fz as f32 - 0.5).clamp(0.0, (mz - 1) as f32);
            let zmi = (zm.round() as usize).min(mz - 1);
            for y in 0..fy {
                let ym = ((y as f32 + 0.5) * my as f32 / fy as f32 - 0.5).clamp(0.0, (my - 1) as f32);
                let ymi = (ym.round() as usize).min(my - 1);
                let row = y * fx;
                for x in 0..fx {
                    let xm = ((x as f32 + 0.5) * mx as f32 / fx as f32 - 0.5).clamp(0.0, (mx - 1) as f32);
                    let xmi = (xm.round() as usize).min(mx - 1);
                    let mi = (zmi * my + ymi) * mx + xmi;
                    let fi = z * f_plane + row + x;
                    let vf_here = sample_trilinear_m(&verify_med, m_med, xm, ym, zm).unwrap_or(0.0);
                    vf_p[row + x] = vf_here;
                    if excl_fine[fi] {
                        continue;
                    }
                    let sm = sample_trilinear_m(&score_med, m_med, xm, ym, zm).unwrap_or(0.0);
                    if sm <= 0.5 {
                        continue;
                    }
                    // Gate by fine-scale positive ridge & local fine 28 nm line support along medium tangent!
                    let u = dir1_med[mi];
                    let ul = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
                    if ul < 0.5 {
                        continue;
                    }
                    // Blend whitened verify_med + fine_dog so smooth Wiener tomograms (Nav42) keep full ridge contrast!
                    let rf = 0.55 * fine_dog[fi] + 0.45 * vf_here;
                    if rf <= 0.05 {
                        continue;
                    }
                    // Quick 5-tap fine-grid line check (±12 nm along u) + ±4.5 nm transverse contrast
                    let mut fl_sum = rf;
                    for &d_nm in &[-12.0f32, -6.0, 6.0, 12.0] {
                        fl_sum += sample_trilinear_m(
                            &fine_dog,
                            m_fine,
                            x as f32 + d_nm * u[0] * ifx,
                            y as f32 + d_nm * u[1] * ify,
                            z as f32 + d_nm * u[2] * ifz,
                        )
                        .unwrap_or(0.0);
                    }
                    let fl_mean = fl_sum * 0.2;
                    let (w1, _) = ortho_frame(u);
                    let fp = sample_trilinear_m(
                        &fine_dog,
                        m_fine,
                        x as f32 + 4.5 * w1[0] * ifx,
                        y as f32 + 4.5 * w1[1] * ify,
                        z as f32 + 4.5 * w1[2] * ifz,
                    )
                    .unwrap_or(0.0);
                    let fn_ = sample_trilinear_m(
                        &fine_dog,
                        m_fine,
                        x as f32 - 4.5 * w1[0] * ifx,
                        y as f32 - 4.5 * w1[1] * ify,
                        z as f32 - 4.5 * w1[2] * ifz,
                    )
                    .unwrap_or(0.0);
                    if fl_mean > 0.10 && rf > 0.5 * (fp + fn_) {
                        // Fuse medium high-SNR score with fine transverse peak modulation (bounded!)
                        let fine_boost = (0.25 * fl_mean).clamp(-0.5, 0.8);
                        sc_p[row + x] = (sm + fine_boost).max(0.0);
                        d1_p[row + x] = u;
                        d2_p[row + x] = dir2_med[mi];
                    }
                }
            }
        });

    // Keep `ridge = fine_dog` decoupled from `verify_fine` (`C3` / Claude B1) so transverse
    // recentering NEVER introduces max-selection bias onto the verification field!
    Some(FilamentEvidenceField {
        dims: m_fine,
        apix_nm: fine_apix_nm,
        score: score_fine,
        ridge: fine_dog,
        dir1: dir1_fine,
        dir2: dir2_fine,
        verify_filt: verify_fine,
        verify_block_sd,
        verify_dir_sds,
        verify_autocov: Some(autocov),
        neural_primary: false,
        excl: excl_fine,
    })
}

/// Builds a high-frequency Level-2 (`bin1`, `<= 6.0 Å/px`) ROI `FilamentEvidenceField`
/// strictly around guide tracks (`L0/L1`), working at `~6.0 Å/px` (1.6× sharper than `bin2` while
/// stripping pure high-frequency shot noise above 12 Å Nyquist and eliminating periodic PSD
/// wrap-around aliasing via 128³ `>= 72 nm` blocks), with matched `(1.8 / 3.0 nm)` DoG scales and
/// exact per-direction null variance calibration.
fn build_bin1_fine_evidence_roi(
    roi_vol: &[f32],
    roi_dims: [usize; 3],
    apix_a: [f32; 3],
    roi_excl: &[bool],
    global_profile: Option<&GlobalWhiteningProfile>,
) -> Option<FilamentEvidenceField> {
    let mean_px = (apix_a[0] + apix_a[1] + apix_a[2]) / 3.0;
    let (m_grid, g_apix_a) = work_grid_dims(roi_dims, apix_a, mean_px.max(6.0), 28_000_000);
    let [mx, my, mz] = m_grid;
    if mx < 16 || my < 16 || mz < 8 {
        return None;
    }
    let glen = mx * my * mz;
    let g_apix_nm = [
        (g_apix_a[0] * 0.1).max(0.05),
        (g_apix_a[1] * 0.1).max(0.05),
        (g_apix_a[2] * 0.1).max(0.05),
    ];

    let mut g_vol = if m_grid == roi_dims {
        roi_vol.to_vec()
    } else {
        resample_box(roi_vol, roi_dims, m_grid)
    };
    if let Some(gp) = global_profile {
        let inv_wsd = 1.0 / gp.med_vol_sd.max(1e-6);
        g_vol.par_iter_mut().for_each(|v| {
            *v = if v.is_finite() { 4.5 * ((*v * inv_wsd) / 4.5).tanh() } else { 0.0 };
        });
    } else {
        let (w_med, w_sd) = robust_median_mad(&g_vol);
        if !w_sd.is_finite() || w_sd < 1e-9 {
            return None;
        }
        let inv_wsd = 1.0 / w_sd;
        g_vol.par_iter_mut().for_each(|v| {
            if v.is_finite() {
                let z = (*v - w_med) * inv_wsd;
                *v = 4.5 * (z / 4.5).tanh();
            } else {
                *v = 0.0;
            }
        });
    }

    let excl_g = downsample_mask_any(roi_excl, roi_dims, m_grid);

    // Matched high-frequency bin1 directional whitening + DoG (1.8 nm, 3.0 nm) on ~6 Å/px grid
    let (filt_raw, s_eff_blk, blk_dims) =
        block_quantile_whitened_dog_3d(&g_vol, m_grid, g_apix_nm, 1.8, 3.0, global_profile);
    let filt: Vec<f32> = filt_raw
        .par_iter()
        .map(|&v| 3.5 * (v / 3.5).tanh())
        .collect();
    drop(filt_raw);

    let inv_ax = 1.0 / g_apix_nm[0];
    let inv_ay = 1.0 / g_apix_nm[1];
    let inv_az = 1.0 / g_apix_nm[2];
    let mut g_sphere = gauss3_aniso(
        &g_vol,
        m_grid,
        [(6.0 * inv_ax).max(1.2) as f64, (6.0 * inv_ay).max(1.2) as f64, (6.0 * inv_az).max(1.2) as f64],
    );
    drop(g_vol);
    let (gs_m, gs_s) = robust_median_mad(&g_sphere);
    let inv_gss = 1.0 / gs_s.max(1e-6);
    g_sphere.par_iter_mut().for_each(|v| *v = (*v - gs_m) * inv_gss);

    // 136-direction 16-tap line scan (L = 56 nm, 4 disjoint subsegments)
    let l_nm = 56.0f32;
    let mut tap_s_nm = [0.0f32; 16];
    let dt = l_nm / 16.0;
    for k in 0..16 {
        tap_s_nm[k] = -0.5 * l_nm + (k as f32 + 0.5) * dt;
    }
    let dirs = build_hemisphere_dirs();
    let offsets: Vec<[[isize; 3]; 16]> = dirs
        .iter()
        .map(|u| {
            let mut arr = [[0isize; 3]; 16];
            for k in 0..16 {
                arr[k] = [
                    (tap_s_nm[k] * u[0] * inv_ax).round() as isize,
                    (tap_s_nm[k] * u[1] * inv_ay).round() as isize,
                    (tap_s_nm[k] * u[2] * inv_az).round() as isize,
                ];
            }
            arr
        })
        .collect();
    let autocov_apix = global_profile.map_or(g_apix_nm, |gp| gp.med_apix_nm);
    let autocov = Arc::new(AutoCovField::from_psd(&s_eff_blk, blk_dims, autocov_apix));
    let dir_sds = analytical_dir_sds(&autocov, &offsets, g_apix_nm);
    let z_dir_sd = analytical_z_beam_sd(&autocov, &tap_s_nm);
    let (verify_dir_sds, verify_block_sd) = analytical_verify_dir_sds(&autocov, &dirs);
    let trans_offsets: Vec<[f32; 3]> = dirs
        .iter()
        .map(|&u| {
            let (w1, _) = ortho_frame(u);
            [4.0 * w1[0] * inv_ax, 4.0 * w1[1] * inv_ay, 4.0 * w1[2] * inv_az]
        })
        .collect();

    let mut score = vec![0f32; glen];
    let mut dir1 = vec![[0f32; 3]; glen];
    let mut dir2 = vec![[0f32; 3]; glen];
    let mut off_rms = vec![1.0f32; glen];
    let plane = mx * my;
    let mxi = mx as isize;
    let myi = my as isize;
    let mzi = mz as isize;
    let k_dirs = dirs.len();

    let slice_results: Vec<(Vec<f32>, Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<f32>)> = (0..mz)
        .into_par_iter()
        .map(|z| {
            let mut sc_p = vec![0f32; plane];
            let mut d1_p = vec![[0f32; 3]; plane];
            let mut d2_p = vec![[0f32; 3]; plane];
            let mut rms_p = vec![1.0f32; plane];
            if z == 0 || z + 1 >= mz {
                return (sc_p, d1_p, d2_p, rms_p);
            }
            let zi = z as isize;
            let mut z_all = vec![0f32; k_dirs];
            let mut z_valid = vec![false; k_dirs];
            for y in 1..my - 1 {
                let yi = y as isize;
                let row = y * mx;
                for x in 1..mx - 1 {
                    let i = z * plane + row + x;
                    if excl_g[i] {
                        continue;
                    }
                    let c_val = filt[i];
                    if c_val <= 0.10 {
                        continue;
                    }
                    let xi = x as isize;
                    let mut best_z = 0.0f32;
                    let mut best_k = 0usize;
                    let mut best_min4 = 0.0f32;
                    let mut sec_z = 0.0f32;
                    let mut sec_k = 0usize;
                    let mut sec_min4 = 0.0f32;
                    let mut mxx = 0.0f32;
                    let mut myy = 0.0f32;
                    let mut mxy = 0.0f32;

                    for k in 0..k_dirs {
                        let offs = &offsets[k];
                        let mut subs = [0.0f32; 4];
                        let mut valid_all = true;
                        let mut pos_taps = 0usize;
                        for s_idx in 0..4 {
                            let mut s_sum = 0.0f32;
                            for t in 0..4 {
                                let o = offs[s_idx * 4 + t];
                                let qx = xi + o[0];
                                let qy = yi + o[1];
                                let qz = zi + o[2];
                                if qx < 0 || qx >= mxi || qy < 0 || qy >= myi || qz < 0 || qz >= mzi {
                                    valid_all = false;
                                    break;
                                }
                                let fv = filt[(qz as usize * my + qy as usize) * mx + qx as usize];
                                if fv > 0.08 {
                                    pos_taps += 1;
                                }
                                s_sum += fv;
                            }
                            if !valid_all {
                                break;
                            }
                            subs[s_idx] = s_sum * 0.25;
                        }
                        if !valid_all {
                            z_valid[k] = false;
                            continue;
                        }
                        let inv_sd = 1.0 / dir_sds[k];
                        let z_k = 0.25 * (subs[0] + subs[1] + subs[2] + subs[3]) * inv_sd;
                        z_all[k] = z_k;
                        z_valid[k] = true;
                        if pos_taps < 11 {
                            continue;
                        }
                        if z_k > 1.5 {
                            let w = (z_k - 1.5) * (z_k - 1.5);
                            let u = dirs[k];
                            mxx += w * u[0] * u[0];
                            myy += w * u[1] * u[1];
                            mxy += w * u[0] * u[1];
                        }
                        if z_k > best_z {
                            if best_z > sec_z {
                                let u_new = dirs[k];
                                let u_old = dirs[best_k];
                                let dot = (u_new[0] * u_old[0] + u_new[1] * u_old[1] + u_new[2] * u_old[2]).abs();
                                if dot < 0.85 {
                                    sec_z = best_z;
                                    sec_k = best_k;
                                    sec_min4 = best_min4;
                                }
                            }
                            best_z = z_k;
                            best_k = k;
                            best_min4 = subs[0].min(subs[1]).min(subs[2]).min(subs[3]) * inv_sd;
                        } else if z_k > sec_z {
                            let u_new = dirs[k];
                            let u_best = dirs[best_k];
                            let dot = (u_new[0] * u_best[0] + u_new[1] * u_best[1] + u_new[2] * u_best[2]).abs();
                            if dot < 0.85 {
                                sec_z = z_k;
                                sec_k = k;
                                sec_min4 = subs[0].min(subs[1]).min(subs[2]).min(subs[3]) * inv_sd;
                            }
                        }
                    }

                    let u_best = dirs[best_k];
                    let has_sec = sec_z >= 3.5;
                    let u_sec = dirs[sec_k];
                    let mut off_sq = 0.0f32;
                    let mut off_cnt = 0usize;
                    for k in 0..k_dirs {
                        if !z_valid[k] {
                            continue;
                        }
                        let uk = dirs[k];
                        if (uk[0] * u_best[0] + uk[1] * u_best[1] + uk[2] * u_best[2]).abs() >= 0.76 {
                            continue;
                        }
                        if has_sec && (uk[0] * u_sec[0] + uk[1] * u_sec[1] + uk[2] * u_sec[2]).abs() >= 0.76 {
                            continue;
                        }
                        off_sq += z_all[k] * z_all[k];
                        off_cnt += 1;
                    }
                    let loc_rms = if off_cnt >= 12 {
                        (off_sq / off_cnt as f32).sqrt().max(1.0)
                    } else {
                        1.0
                    };
                    rms_p[row + x] = loc_rms;
                    let best_z_norm = best_z / loc_rms;
                    let best_min4_norm = best_min4 / loc_rms;
                    if best_z_norm < 1.80 || best_min4_norm <= 0.0 || best_min4_norm < 0.28 * best_z_norm {
                        continue;
                    }
                    let tr = mxx + myy;
                    let df = mxx - myy;
                    let disc = (df * df + 4.0 * mxy * mxy).sqrt();
                    let l1 = 0.5 * (tr + disc);
                    let l2 = (0.5 * (tr - disc)).max(0.0);
                    let lin2d = if l1 > 1e-6 { (l1 - l2) / l1 } else { 0.0 };
                    if lin2d < 0.56 {
                        continue;
                    }
                    // Vertical Z-beam streak competitor calibrated by exact `z_dir_sd` (`C11`)
                    let mut z_vert_sum = 0.0f32;
                    let mut z_vert_cnt = 0usize;
                    for &d_nm in &tap_s_nm {
                        let qz = zi + (d_nm * inv_az).round() as isize;
                        if qz >= 0 && qz < mzi {
                            z_vert_sum += filt[(qz as usize * my + y) * mx + x];
                            z_vert_cnt += 1;
                        }
                    }
                    if z_vert_cnt >= 6 {
                        let z_sd_eff = z_dir_sd * (16.0 / z_vert_cnt as f32).sqrt();
                        let z_vert = (z_vert_sum / z_vert_cnt as f32) / z_sd_eff;
                        if z_vert > 0.85 * best_z {
                            continue;
                        }
                    }
                    let t1 = trans_offsets[best_k];
                    let (xf, yf, zf) = (x as f32, y as f32, z as f32);
                    let p1p = sample_trilinear_m(&filt, m_grid, xf + t1[0], yf + t1[1], zf + t1[2]).unwrap_or(c_val);
                    let p1n = sample_trilinear_m(&filt, m_grid, xf - t1[0], yf - t1[1], zf - t1[2]).unwrap_or(c_val);
                    if c_val <= 0.5 * (p1p + p1n) + 0.14 {
                        continue;
                    }
                    let mut flank_sum = 0.0f32;
                    let mut line_c_sum = 0.0f32;
                    for &s_nm in &[-18.0f32, -6.0, 6.0, 18.0] {
                        let lx = xf + s_nm * u_best[0] * inv_ax;
                        let ly = yf + s_nm * u_best[1] * inv_ay;
                        let lz = zf + s_nm * u_best[2] * inv_az;
                        line_c_sum += sample_trilinear_m(&filt, m_grid, lx, ly, lz).unwrap_or(0.0);
                        let fp = sample_trilinear_m(&filt, m_grid, lx + t1[0], ly + t1[1], lz + t1[2]).unwrap_or(0.0);
                        let fn_ = sample_trilinear_m(&filt, m_grid, lx - t1[0], ly - t1[1], lz - t1[2]).unwrap_or(0.0);
                        flank_sum += 0.5 * (fp + fn_);
                    }
                    if (line_c_sum - flank_sum) * 0.25 < 0.30 * loc_rms {
                        continue;
                    }
                    let gs0 = g_sphere[i];
                    let gsp = sample_trilinear_m(
                        &g_sphere,
                        m_grid,
                        xf + 18.0 * u_best[0] * inv_ax,
                        yf + 18.0 * u_best[1] * inv_ay,
                        zf + 18.0 * u_best[2] * inv_az,
                    )
                    .unwrap_or(gs0);
                    let gsn = sample_trilinear_m(
                        &g_sphere,
                        m_grid,
                        xf - 18.0 * u_best[0] * inv_ax,
                        yf - 18.0 * u_best[1] * inv_ay,
                        zf - 18.0 * u_best[2] * inv_az,
                    )
                    .unwrap_or(gs0);
                    let bead_bump = (gs0 - 0.5 * (gsp + gsn)).max(0.0);
                    let sc = if bead_bump > 1.8 {
                        (best_z_norm - 0.65 * (bead_bump - 1.8)).max(0.0)
                    } else {
                        best_z_norm
                    };
                    if sc > 0.0 {
                        sc_p[row + x] = sc;
                        d1_p[row + x] = dirs[best_k];
                        let sec_z_norm = sec_z / loc_rms;
                        let sec_min4_norm = sec_min4 / loc_rms;
                        if sec_z_norm >= 3.5 && sec_min4_norm > 0.0 && sec_min4_norm >= 0.28 * sec_z_norm {
                            d2_p[row + x] = dirs[sec_k];
                        }
                    }
                }
            }
            (sc_p, d1_p, d2_p, rms_p)
        })
        .collect();

    for (z, (sc_p, d1_p, d2_p, rms_p)) in slice_results.into_iter().enumerate() {
        let off = z * plane;
        score[off..off + plane].copy_from_slice(&sc_p);
        dir1[off..off + plane].copy_from_slice(&d1_p);
        dir2[off..off + plane].copy_from_slice(&d2_p);
        off_rms[off..off + plane].copy_from_slice(&rms_p);
    }
    drop(g_sphere);

    let off_rms_sm = gauss3_aniso(
        &off_rms,
        m_grid,
        [(16.0 * inv_ax).max(1.5) as f64, (16.0 * inv_ay).max(1.5) as f64, (10.0 * inv_az).max(1.2) as f64],
    );
    drop(off_rms);
    let verify_filt: Vec<f32> = filt
        .par_iter()
        .zip(off_rms_sm.par_iter())
        .map(|(&f, &r)| f / r.max(1.0))
        .collect();

    Some(FilamentEvidenceField {
        dims: m_grid,
        apix_nm: g_apix_nm,
        score,
        ridge: verify_filt.clone(),
        dir1,
        dir2,
        verify_filt,
        verify_block_sd,
        verify_dir_sds,
        verify_autocov: Some(autocov),
        neural_primary: false,
        excl: excl_g,
    })
}

/// Evaluates a direction-locked 24 nm (7-tap) line Z-score on `verify_filt` strictly along `u`!
/// Skips `ev.excl` membrane taps (`C9`) and requires `cnt >= 6` with exact partial-tap SD scaling
/// (`C3` / Codex B3) so boundaries & membrane edges cannot inflate Z.
#[inline]
fn direction_locked_z(ev: &FilamentEvidenceField, p: [f32; 3], u: [f32; 3]) -> f32 {
    let [mx, my, mz] = ev.dims;
    let inv_ax = 1.0 / ev.apix_nm[0];
    let inv_ay = 1.0 / ev.apix_nm[1];
    let inv_az = 1.0 / ev.apix_nm[2];
    const TAPS: [f32; 7] = [-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0];
    let mut sum = 0.0f32;
    let mut cnt = 0usize;
    for &d in &TAPS {
        let qx = p[0] + d * u[0] * inv_ax;
        let qy = p[1] + d * u[1] * inv_ay;
        let qz = p[2] + d * u[2] * inv_az;
        if let Some(v) = sample_trilinear_m(&ev.verify_filt, ev.dims, qx, qy, qz) {
            let ix = (qx.round() as isize).clamp(0, mx as isize - 1) as usize;
            let iy = (qy.round() as isize).clamp(0, my as isize - 1) as usize;
            let iz = (qz.round() as isize).clamp(0, mz as isize - 1) as usize;
            if ev.excl[(iz * my + iy) * mx + ix] {
                continue;
            }
            sum += v;
            cnt += 1;
        }
    }
    if cnt < 6 {
        return 0.0;
    }
    let sd = ev.verify_sd_for_dir(u) * (7.0 / cnt as f32).sqrt();
    (sum / cnt as f32) / sd
}

/// Shared Continuous 3D Polyline/ID Tracer (`J(P)`):
/// Consumes ANY calibrated `FilamentEvidenceField` (Classical v5, Neural `TmvSegNet-F`, or Hybrid),
/// traces bidirectional interior-seeded polylines with damped sub-voxel transverse recentering and
/// crossing-preserving orientation matching, validates each track with **disjoint 24 nm physical
/// blocks** on `verify_filt`, and paints both persistent-ID polylines and crisp physical masks.
pub fn trace_filament_polylines(
    ev: &FilamentEvidenceField,
    cfg: &TraceConfig,
) -> (Vec<bool>, Vec<ThinFilamentTrack>) {
    let [mx, my, mz] = ev.dims;
    let len = mx * my * mz;
    let inv_ax = 1.0 / ev.apix_nm[0];
    let inv_ay = 1.0 / ev.apix_nm[1];
    let inv_az = 1.0 / ev.apix_nm[2];

    // 1. Collect bilateral-verified transverse ridge NMS interior seeds
    let mut seeds: Vec<(usize, f32)> = (1..mz.saturating_sub(1))
        .into_par_iter()
        .flat_map_iter(|z| {
            let mut local = Vec::new();
            let zf = z as f32;
            for y in 1..my.saturating_sub(1) {
                let yf = y as f32;
                let row = y * mx;
                for x in 1..mx.saturating_sub(1) {
                    let i = z * mx * my + row + x;
                    let zv = ev.score[i];
                    if zv < cfg.z_seed || ev.excl[i] {
                        continue;
                    }
                    let u = ev.dir1[i];
                    if u[0] * u[0] + u[1] * u[1] + u[2] * u[2] < 0.5 {
                        continue;
                    }
                    let (w1, _) = ortho_frame(u);
                    let xf = x as f32;
                    let dx = 1.8 * w1[0] * inv_ax;
                    let dy = 1.8 * w1[1] * inv_ay;
                    let dz = 1.8 * w1[2] * inv_az;
                    let r0 = ev.ridge[i];
                    let rp = sample_trilinear_m(&ev.ridge, ev.dims, xf + dx, yf + dy, zf + dz).unwrap_or(f32::NEG_INFINITY);
                    let rn = sample_trilinear_m(&ev.ridge, ev.dims, xf - dx, yf - dy, zf - dz).unwrap_or(f32::NEG_INFINITY);
                    if r0 + 1e-4 < rp || r0 + 1e-4 < rn {
                        continue;
                    }
                    // Bilateral interior check using 1-DOF direction-locked evidence (or neural score)!
                    let pf = [xf + 16.0 * u[0] * inv_ax, yf + 16.0 * u[1] * inv_ay, zf + 16.0 * u[2] * inv_az];
                    let pb = [xf - 16.0 * u[0] * inv_ax, yf - 16.0 * u[1] * inv_ay, zf - 16.0 * u[2] * inv_az];
                    let (sf, sb) = if ev.neural_primary {
                        (
                            sample_trilinear_m(&ev.score, ev.dims, pf[0], pf[1], pf[2]).unwrap_or(0.0),
                            sample_trilinear_m(&ev.score, ev.dims, pb[0], pb[1], pb[2]).unwrap_or(0.0),
                        )
                    } else {
                        (direction_locked_z(ev, pf, u), direction_locked_z(ev, pb, u))
                    };
                    if sf >= cfg.z_ext && sb >= cfg.z_ext {
                        local.push((i, zv));
                    }
                }
            }
            local
        })
        .collect();
    seeds.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut mask_w = vec![false; len];
    // Orientation-aware claim buffer: stores `(track_id, claimed_tangent)` so crossing tracks (>35°) can pass through!
    let mut claimed_id = vec![0u32; len];
    let mut claimed_dir = vec![[0f32; 3]; len];
    let mut tracks: Vec<ThinFilamentTrack> = Vec::new();
    let mut next_id = 1u32;

    let max_steps_one_way = 220usize;

    let best_local_tan = |px: f32, py: f32, pz: f32, t_ref: [f32; 3]| -> Option<[f32; 3]> {
        let ix = (px.round() as isize).clamp(0, mx as isize - 1) as usize;
        let iy = (py.round() as isize).clamp(0, my as isize - 1) as usize;
        let iz = (pz.round() as isize).clamp(0, mz as isize - 1) as usize;
        let idx = (iz * my + iy) * mx + ix;
        let mut best: Option<([f32; 3], f32)> = None;
        for cand in [ev.dir1[idx], ev.dir2[idx]] {
            let l2 = cand[0] * cand[0] + cand[1] * cand[1] + cand[2] * cand[2];
            if l2 < 0.5 {
                continue;
            }
            let dot = cand[0] * t_ref[0] + cand[1] * t_ref[1] + cand[2] * t_ref[2];
            let oriented = if dot < 0.0 { [-cand[0], -cand[1], -cand[2]] } else { cand };
            let align = dot.abs();
            if best.map_or(true, |(_, a)| align > a) {
                best = Some((oriented, align));
            }
        }
        best.and_then(|(u, a)| if a >= 0.85 { Some(u) } else { None })
    };

    for (seed_idx, _sv) in seeds {
        let sz = seed_idx / (mx * my);
        let rem = seed_idx % (mx * my);
        let sy = rem / mx;
        let sx = rem % mx;
        let t0 = ev.dir1[seed_idx];
        if claimed_id[seed_idx] != 0 {
            let cd = claimed_dir[seed_idx];
            if (cd[0] * t0[0] + cd[1] * t0[1] + cd[2] * t0[2]).abs() > 0.78 {
                continue;
            }
        }

        let trace_dir = |sign: f32| -> Vec<([f32; 3], f32)> {
            let mut pts: Vec<([f32; 3], f32)> = Vec::new();
            let mut cur = [sx as f32, sy as f32, sz as f32];
            let mut t_cur = [t0[0] * sign, t0[1] * sign, t0[2] * sign];
            let mut gap_nm = 0.0f32;
            let mut weak_tail = 0usize;

            for _ in 0..max_steps_one_way {
                let mut pred = [
                    cur[0] + cfg.step_nm * t_cur[0] * inv_ax,
                    cur[1] + cfg.step_nm * t_cur[1] * inv_ay,
                    cur[2] + cfg.step_nm * t_cur[2] * inv_az,
                ];
                if pred[0] < 1.0 || pred[1] < 1.0 || pred[2] < 1.0
                    || pred[0] >= (mx - 1) as f32 || pred[1] >= (my - 1) as f32 || pred[2] >= (mz - 1) as f32
                {
                    break;
                }
                // Damped sub-voxel transverse recenter strictly within <= 1.8 nm (< half of 10 nm pitch!)
                let (w1, w2) = ortho_frame(t_cur);
                let c_r = sample_trilinear_m(&ev.ridge, ev.dims, pred[0], pred[1], pred[2]).unwrap_or(0.0);
                let mut best_r = c_r;
                let mut best_p = pred;
                for &du1 in &[-1.8f32, -0.9, 0.0, 0.9, 1.8] {
                    for &du2 in &[-1.2f32, 0.0, 1.2] {
                        let qx = pred[0] + (du1 * w1[0] + du2 * w2[0]) * inv_ax;
                        let qy = pred[1] + (du1 * w1[1] + du2 * w2[1]) * inv_ay;
                        let qz = pred[2] + (du1 * w1[2] + du2 * w2[2]) * inv_az;
                        if let Some(rv) = sample_trilinear_m(&ev.ridge, ev.dims, qx, qy, qz) {
                            if rv > best_r + 0.12 {
                                best_r = rv;
                                best_p = [qx, qy, qz];
                            }
                        }
                    }
                }
                if best_r > 0.0 && best_r > c_r + 0.12 {
                    pred = [
                        0.5 * pred[0] + 0.5 * best_p[0],
                        0.5 * pred[1] + 0.5 * best_p[1],
                        0.5 * pred[2] + 0.5 * best_p[2],
                    ];
                }

                // Sub-voxel segment crossing barrier against `ev.excl` (`C9`: `<= 0.5 vox` dynamic step
                // so fine 0.6 nm L2 grids can NEVER leap a 1-voxel membrane wall!)
                let seg_vox = ((pred[0] - cur[0]).powi(2)
                    + (pred[1] - cur[1]).powi(2)
                    + (pred[2] - cur[2]).powi(2))
                .sqrt();
                let n_sub = ((seg_vox * 2.0).ceil() as usize).max(4);
                let mut hits_excl = false;
                for sub in 1..=n_sub {
                    let frac = sub as f32 / n_sub as f32;
                    let sx_i = ((cur[0] + frac * (pred[0] - cur[0])).round() as isize)
                        .clamp(0, mx as isize - 1) as usize;
                    let sy_i = ((cur[1] + frac * (pred[1] - cur[1])).round() as isize)
                        .clamp(0, my as isize - 1) as usize;
                    let sz_i = ((cur[2] + frac * (pred[2] - cur[2])).round() as isize)
                        .clamp(0, mz as isize - 1) as usize;
                    if ev.excl[(sz_i * my + sy_i) * mx + sx_i] {
                        hits_excl = true;
                        break;
                    }
                }
                if hits_excl {
                    break;
                }
                let ix = (pred[0].round() as isize).clamp(0, mx as isize - 1) as usize;
                let iy = (pred[1].round() as isize).clamp(0, my as isize - 1) as usize;
                let iz = (pred[2].round() as isize).clamp(0, mz as isize - 1) as usize;
                let pidx = (iz * my + iy) * mx + ix;
                if claimed_id[pidx] != 0 {
                    let cd = claimed_dir[pidx];
                    if (cd[0] * t_cur[0] + cd[1] * t_cur[1] + cd[2] * t_cur[2]).abs() > 0.78 {
                        break;
                    }
                }

                // Smooth tangent update with angular turn penalty (Astra J(P))
                if let Some(tn) = best_local_tan(pred[0], pred[1], pred[2], t_cur) {
                    let align = (tn[0] * t_cur[0] + tn[1] * t_cur[1] + tn[2] * t_cur[2]).clamp(-1.0, 1.0);
                    let w_new = if align >= 0.96 { 0.38 } else { 0.20 };
                    let bx = (1.0 - w_new) * t_cur[0] + w_new * tn[0];
                    let by = (1.0 - w_new) * t_cur[1] + w_new * tn[1];
                    let bz = (1.0 - w_new) * t_cur[2] + w_new * tn[2];
                    let bl = (bx * bx + by * by + bz * bz).sqrt().max(1e-6);
                    t_cur = [bx / bl, by / bl, bz / bl];
                }
                if t_cur[2].abs() > 0.78 {
                    break;
                }

                let z_here = if ev.neural_primary {
                    sample_trilinear_m(&ev.score, ev.dims, pred[0], pred[1], pred[2]).unwrap_or(0.0)
                } else {
                    direction_locked_z(ev, pred, t_cur)
                };
                // Allow one-sided endpoint extension down to z_ext when on positive ridge!
                let r_here = sample_trilinear_m(&ev.ridge, ev.dims, pred[0], pred[1], pred[2]).unwrap_or(0.0);
                if z_here >= cfg.z_cont || (z_here >= cfg.z_ext && r_here > 0.45) {
                    gap_nm = 0.0;
                    weak_tail = 0;
                    pts.push((pred, z_here));
                } else {
                    gap_nm += cfg.step_nm;
                    if gap_nm > cfg.max_gap_nm {
                        break;
                    }
                    weak_tail += 1;
                    pts.push((pred, z_here));
                }
                cur = pred;
            }
            if weak_tail > 0 && weak_tail <= pts.len() {
                pts.truncate(pts.len() - weak_tail);
            }
            pts
        };

        let mut back = trace_dir(-1.0);
        back.reverse();
        let fwd = trace_dir(1.0);
        let mut full: Vec<([f32; 3], f32)> = Vec::with_capacity(back.len() + 1 + fwd.len());
        full.extend(back);
        full.push(([sx as f32, sy as f32, sz as f32], ev.score[seed_idx]));
        full.extend(fwd);

        // Compute physical arc length, straightness/Z-angle, and DISJOINT 24 nm block verification score!
        let mut arc_nm = 0.0f32;
        let mut s_cum = Vec::with_capacity(full.len());
        let mut score_sum = 0.0f32;
        for w in 0..full.len() {
            if w > 0 {
                let d0 = (full[w].0[0] - full[w - 1].0[0]) * ev.apix_nm[0];
                let d1 = (full[w].0[1] - full[w - 1].0[1]) * ev.apix_nm[1];
                let d2 = (full[w].0[2] - full[w - 1].0[2]) * ev.apix_nm[2];
                arc_nm += (d0 * d0 + d1 * d1 + d2 * d2).sqrt();
            }
            s_cum.push(arc_nm);
            score_sum += full[w].1;
        }
        if arc_nm < cfg.min_arc_nm {
            continue;
        }
        let end_d = [
            (full.last().unwrap().0[0] - full[0].0[0]) * ev.apix_nm[0],
            (full.last().unwrap().0[1] - full[0].0[1]) * ev.apix_nm[1],
            (full.last().unwrap().0[2] - full[0].0[2]) * ev.apix_nm[2],
        ];
        let end_l = (end_d[0] * end_d[0] + end_d[1] * end_d[1] + end_d[2] * end_d[2]).sqrt().max(1e-5);
        if (end_d[2].abs() / end_l) > 0.72 {
            continue;
        }
        // Persistence-length straightness gate: F-actin (L_p ~ 10 um) stays straight over 80-300 nm;
        // meandering tracks weaving through random cytoplasmic ribosomes fail straightness!
        if (end_l / arc_nm.max(1e-5)) < 0.88 {
            continue;
        }

        // Disjoint 24 nm block verification along `verify_filt` (prevents 170x overlapping double-counting!)
        // Also require point-wise positive continuity along the polyline (>= 72% of centerline points
        // have verify_filt > 0) and cap per-block Z at 4.8 so a single crossing strand/bead cannot
        // carry empty inter-strand valleys!
        let block_len_nm = 24.0f32;
        let n_blocks = (arc_nm / block_len_nm).floor().max(2.0) as usize;
        let mut block_sum = vec![0.0f32; n_blocks];
        let mut block_cnt = vec![0usize; n_blocks];
        let mut pos_pts = 0usize;
        for (idx, (pt, _)) in full.iter().enumerate() {
            let b = ((s_cum[idx] / arc_nm.max(1e-5)) * n_blocks as f32).floor() as usize;
            let b = b.min(n_blocks - 1);
            let vf = sample_trilinear_m(&ev.verify_filt, ev.dims, pt[0], pt[1], pt[2]).unwrap_or(0.0);
            if vf > 0.0 {
                pos_pts += 1;
            }
            block_sum[b] += vf;
            block_cnt[b] += 1;
        }
        if !ev.neural_primary && pos_pts * 100 < full.len() * 72 {
            continue;
        }
        let tr_u = [end_d[0] / end_l, end_d[1] / end_l, end_d[2] / end_l];
        let actual_block_len_nm = arc_nm / n_blocks.max(1) as f32;
        let (dir_block_sd, corr_denom) =
            ev.correlated_track_block_stats(tr_u, n_blocks, actual_block_len_nm);
        let mut pos_blocks = 0usize;
        let mut z_block_sum = 0.0f32;
        let mut used_blocks = 0usize;
        for b in 0..n_blocks {
            if block_cnt[b] == 0 {
                continue;
            }
            let bm = block_sum[b] / block_cnt[b] as f32;
            let bz = (bm / dir_block_sd).clamp(-4.8, 4.8);
            if bm > 0.08 {
                pos_blocks += 1;
            }
            z_block_sum += bz;
            used_blocks += 1;
        }
        if used_blocks < 2 || pos_blocks * 10 < used_blocks * 8 {
            continue;
        }
        let denom = if used_blocks == n_blocks {
            corr_denom
        } else {
            ev.correlated_track_block_stats(tr_u, used_blocks, actual_block_len_nm).1
        };
        let verified_z = z_block_sum / denom;
        if verified_z < cfg.min_verified_z {
            continue;
        }
        // Require track centerline to sit on a clean positive transverse ridge above ±4.0 nm flanks
        // (exact 7 nm strand valley — prevents neighbor cancellation inside 9-11 nm tight bundles!)
        let (rc_min, ctrst_min, mean_ctrst_min) = if ev.neural_primary {
            (0.18f32, 0.05f32, 0.08f32)
        } else {
            (0.18f32, 0.28f32, 0.38f32)
        };
        let mut ridge_ok = 0usize;
        let mut ridge_tot = 0usize;
        let mut contrast_sum = 0.0f32;
        for w in (0..full.len()).step_by(2) {
            let pt = full[w].0;
            let p_prev = full[w.saturating_sub(1)].0;
            let p_next = full[(w + 1).min(full.len() - 1)].0;
            let td = [
                (p_next[0] - p_prev[0]) * ev.apix_nm[0],
                (p_next[1] - p_prev[1]) * ev.apix_nm[1],
                (p_next[2] - p_prev[2]) * ev.apix_nm[2],
            ];
            let tl = (td[0] * td[0] + td[1] * td[1] + td[2] * td[2]).sqrt().max(1e-5);
            let (w1, _) = ortho_frame([td[0] / tl, td[1] / tl, td[2] / tl]);
            let rc = sample_trilinear_m(&ev.ridge, ev.dims, pt[0], pt[1], pt[2]).unwrap_or(0.0);
            let rp = sample_trilinear_m(
                &ev.ridge,
                ev.dims,
                pt[0] + 4.0 * w1[0] * inv_ax,
                pt[1] + 4.0 * w1[1] * inv_ay,
                pt[2] + 4.0 * w1[2] * inv_az,
            )
            .unwrap_or(0.0);
            let rn = sample_trilinear_m(
                &ev.ridge,
                ev.dims,
                pt[0] - 4.0 * w1[0] * inv_ax,
                pt[1] - 4.0 * w1[1] * inv_ay,
                pt[2] - 4.0 * w1[2] * inv_az,
            )
            .unwrap_or(0.0);
            let ctrst = rc - 0.5 * (rp + rn);
            contrast_sum += ctrst;
            if rc > rc_min && ctrst > ctrst_min {
                ridge_ok += 1;
            }
            ridge_tot += 1;
        }
        if ridge_tot > 0 && (ridge_ok * 100 < ridge_tot * 62 || (contrast_sum / ridge_tot as f32) < mean_ctrst_min) {
            continue;
        }

        let tid = next_id;
        next_id = next_id.saturating_add(1);
        let mean_score = score_sum / full.len().max(1) as f32;

        // Paint mask & orientation-aware claim tube
        let rx = (cfg.claim_r_nm * inv_ax).ceil() as isize;
        let ry = (cfg.claim_r_nm * inv_ay).ceil() as isize;
        let rz = (cfg.claim_r_nm * inv_az).ceil() as isize;
        let paint_r2 = cfg.paint_r_nm * cfg.paint_r_nm;
        let claim_r2 = cfg.claim_r_nm * cfg.claim_r_nm;

        for w in 0..full.len() {
            let pt = full[w].0;
            let p_prev = full[w.saturating_sub(1)].0;
            let p_next = full[(w + 1).min(full.len() - 1)].0;
            let td = [
                (p_next[0] - p_prev[0]) * ev.apix_nm[0],
                (p_next[1] - p_prev[1]) * ev.apix_nm[1],
                (p_next[2] - p_prev[2]) * ev.apix_nm[2],
            ];
            let tl = (td[0] * td[0] + td[1] * td[1] + td[2] * td[2]).sqrt().max(1e-5);
            let t_loc = [td[0] / tl, td[1] / tl, td[2] / tl];

            let cx = pt[0].round() as isize;
            let cy = pt[1].round() as isize;
            let cz = pt[2].round() as isize;
            for dz in -rz..=rz {
                let zz = cz + dz;
                if zz < 0 || zz >= mz as isize { continue; }
                let dz_nm = (zz as f32 - pt[2]) * ev.apix_nm[2];
                for dy in -ry..=ry {
                    let yy = cy + dy;
                    if yy < 0 || yy >= my as isize { continue; }
                    let dy_nm = (yy as f32 - pt[1]) * ev.apix_nm[1];
                    for dx in -rx..=rx {
                        let xx = cx + dx;
                        if xx < 0 || xx >= mx as isize { continue; }
                        let dx_nm = (xx as f32 - pt[0]) * ev.apix_nm[0];
                        let d2 = dx_nm * dx_nm + dy_nm * dy_nm + dz_nm * dz_nm;
                        let j = (zz as usize * my + yy as usize) * mx + xx as usize;
                        if d2 <= claim_r2 && claimed_id[j] == 0 {
                            claimed_id[j] = tid;
                            claimed_dir[j] = t_loc;
                        }
                        if d2 <= paint_r2 && !ev.excl[j] {
                            mask_w[j] = true;
                        }
                    }
                }
            }
        }

        tracks.push(ThinFilamentTrack {
            id: tid,
            points_vox: full.into_iter().map(|(p, _)| p).collect(),
            length_nm: arc_nm,
            mean_score,
            verified_z,
        });
    }

    (mask_w, tracks)
}

/// Quantizes a 3D unit tangent vector field into compact 136-direction codebook indices (`u8`,
/// `255` = zero/absent; 12× smaller than `3×f32` -> 189 MB on 189M voxels!).
pub fn quantize_axis_field_u8(dirs: &[[f32; 3]]) -> Vec<u8> {
    let codebook = build_hemisphere_dirs();
    dirs.par_iter()
        .map(|&d| {
            let l2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if l2 < 0.25 {
                return 255u8;
            }
            let mut best_i = 0u8;
            let mut best_dot = -1.0f32;
            for (ci, &u) in codebook.iter().enumerate() {
                let dp = (d[0] * u[0] + d[1] * u[1] + d[2] * u[2]).abs();
                if dp > best_dot {
                    best_dot = dp;
                    best_i = ci as u8;
                }
            }
            best_i
        })
        .collect()
}

/// Public entry point for L3 MCP `fil.evidence` operator (canonical whitened DoG + off-axis RMS).
pub fn build_classical_evidence_public(
    pos_std_vol: &[f32],
    n: [usize; 3],
    apix_a: [f32; 3],
    exclude_mask: &[bool],
    mt_mask: &[bool],
) -> Option<FilamentEvidenceField> {
    build_classical_v5_evidence(pos_std_vol, n, apix_a, exclude_mask, mt_mask, false)
}

pub fn detect_thin_filaments_with_opts(
    pos_std_vol: &[f32],
    n: [usize; 3],
    apix_a: [f32; 3],
    exclude_mask: &[bool],
    mt_mask: &[bool],
    opts: &ThinFilamentOpts,
) -> (Vec<bool>, Vec<ThinFilamentTrack>, String, super::bridge::FilamentGraph) {
    use super::bridge::{
        link_filament_gaps, nm_to_vox, rasterize_filament_graph, vox_to_nm, BridgeConfig,
        DetectedTrack, EvidenceLineage, FilamentGraph, RasterProv, ScaleOrigin, TrackKind,
    };
    use super::pyramid::{
        box_bin_mask_any, box_bin_volume, build_bundle_continuation_prior,
        build_coarse_prior_field, extract_coarse_prior_splits, extract_fine_residual_splits,
        reconcile_parent_child_coverage, select_scale_route, ScaleRoute,
    };

    let mean_px = (apix_a[0] + apix_a[1] + apix_a[2]) / 3.0;
    let apix_nm = [apix_a[0] * 0.1, apix_a[1] * 0.1, apix_a[2] * 0.1];
    let origin_nm = [
        opts.origin_a[0] * 0.1,
        opts.origin_a[1] * 0.1,
        opts.origin_a[2] * 0.1,
    ];

    let pyramid_mode = match std::env::var("TMV_FILAMENT_PYRAMID").ok().as_deref() {
        Some("off") | Some("0") => PyramidMode::Off,
        Some("auto") | Some("1") => PyramidMode::Auto,
        _ => opts.pyramid_mode,
    };
    let bridge_mode = match std::env::var("TMV_FILAMENT_BRIDGE").ok().as_deref() {
        Some("off") | Some("0") => BridgeMode::Off,
        Some("auto") | Some("1") => BridgeMode::Auto,
        _ => opts.bridge_mode,
    };

    let route = select_scale_route(apix_a);
    let bin1_base_bin = match route {
        ScaleRoute::BinToFineBaseThenCoarsePrior { base_bin }
            if pyramid_mode == PyramidMode::Auto
                && n[0] >= 16 * base_bin
                && n[1] >= 16 * base_bin
                && n[2] >= 12 * base_bin =>
        {
            Some(base_bin)
        }
        _ => None,
    };

    let empty_graph = || FilamentGraph {
        schema_version: 2,
        lineage: EvidenceLineage::Canonical,
        source_sha256: opts.source_sha256.clone(),
        dims: n,
        apix_a,
        origin_a: opts.origin_a,
        tracks: Vec::new(),
        coarse_trunks: Vec::new(),
        parent_coverage: Vec::new(),
        bridges: Vec::new(),
        junctions: Vec::new(),
        merged_chains: Vec::new(),
    };

    // For ultra-fine `bin1` (`<= 6.0 Å/px`) with default PyramidMode::Auto:
    // build exact anti-aliased `base_bin` (L1 `bin2` ~7.6 Å/px) base volume for L1 detection +
    // L0 (`2*base_bin` `bin4` ~15.2 Å/px) coarse prior, then follow with native `bin1` L2 ROI
    // high-frequency residual split (`ScaleOrigin::FineResidual`)!
    let l1_storage: Option<(Vec<f32>, [usize; 3], [f32; 3], Vec<bool>, Vec<bool>)> =
        bin1_base_bin.map(|b| {
            let (b_vol, b_dims, b_apix_a, _) = box_bin_volume(pos_std_vol, n, apix_a, b);
            let (b_excl, _) = box_bin_mask_any(exclude_mask, n, b);
            let (b_mt, _) = box_bin_mask_any(mt_mask, n, b);
            (b_vol, b_dims, b_apix_a, b_excl, b_mt)
        });
    let (base_vol, base_dims, base_apix_a, base_excl, base_mt): (
        &[f32],
        [usize; 3],
        [f32; 3],
        &[bool],
        &[bool],
    ) = match &l1_storage {
        Some((bv, bd, ba, be, bm)) => (bv.as_slice(), *bd, *ba, be.as_slice(), bm.as_slice()),
        None => (pos_std_vol, n, apix_a, exclude_mask, mt_mask),
    };
    let base_mean_px = (base_apix_a[0] + base_apix_a[1] + base_apix_a[2]) / 3.0;

    let resolved = super::filament_net::resolve_filament_models();

    // Try Native Rust/Burn TmvSegNet-F (Neural or Hybrid mode) when weights are configured/installed,
    // with 100% automatic clean fallback to Phase-1 Classical v5!
    let neural_ev = if resolved.mode != super::filament_net::FilamentMode::Classical {
        match super::filament_net::build_neural_or_hybrid_evidence(
            base_vol,
            base_dims,
            base_apix_a,
            base_excl,
            base_mt,
            &resolved,
        ) {
            Ok(pair) => Some(pair),
            Err(e) => {
                eprintln!("[autoseg::rods] TmvSegNet-F fallback to Classical v5: {e:#}");
                None
            }
        }
    } else {
        None
    };

    let use_cfar = std::env::var("TMV_ROD_CFAR").ok().as_deref() == Some("1");
    let need_tiled_l1 = neural_ev.is_none()
        && base_mean_px < 11.5
        && ideal_medium_grid_voxels(base_dims, base_apix_a) > 42_000_000;

    let (ev_opt, mut cfg, det_tag) = if let Some((ev_n, cfg_n)) = neural_ev {
        let tag = match resolved.mode {
            super::filament_net::FilamentMode::Hybrid => "tmvseg-f-hybrid".to_string(),
            super::filament_net::FilamentMode::Neural => "tmvseg-f-neural".to_string(),
            super::filament_net::FilamentMode::Classical => "classical-v5".to_string(),
        };
        (Some(ev_n), cfg_n, tag)
    } else if need_tiled_l1 {
        (None, TraceConfig::for_spacing(true), "classical-v5-tiled".to_string())
    } else {
        let Some(ev_c) = build_classical_v5_evidence(base_vol, base_dims, base_apix_a, base_excl, base_mt, use_cfar) else {
            return (vec![false; n[0] * n[1] * n[2]], Vec::new(), "classical-v5".into(), empty_graph());
        };
        (Some(ev_c), TraceConfig::for_spacing(base_mean_px < 11.5 || mean_px < 11.5), "classical-v5".into())
    };

    if let Some(v) = parse_positive_finite_env("TMV_ROD_Z_SEED") {
        cfg.z_seed = v;
    }
    if let Some(v) = parse_positive_finite_env("TMV_ROD_MIN_VZ") {
        cfg.min_verified_z = v;
    }

    // Helper: maps an evidence-grid track (`ev_apix_nm`, `ev_origin_nm`) cleanly into physical nm
    // and native voxel coordinates (`n`, `apix_nm`, `origin_nm`) with exact half-voxel centering!
    let ev_track_to_detected = |tr: &ThinFilamentTrack,
                                ev_apix_nm: [f32; 3],
                                ev_origin_nm: [f32; 3],
                                kind: TrackKind,
                                origin: ScaleOrigin|
     -> DetectedTrack {
        let pts_nm: Vec<[f32; 3]> = tr
            .points_vox
            .iter()
            .map(|&p| vox_to_nm(p, ev_apix_nm, ev_origin_nm))
            .collect();
        let pts_vox: Vec<[f32; 3]> = pts_nm
            .iter()
            .map(|&p| nm_to_vox(p, apix_nm, origin_nm))
            .collect();
        DetectedTrack {
            id: tr.id,
            kind,
            scale_origin: origin,
            parent_trunk_id: None,
            points_vox: pts_vox,
            points_nm: pts_nm,
            length_nm: tr.length_nm,
            mean_score: tr.mean_score,
            verified_z: tr.verified_z,
            verified_on_bin: None,
            level_source: None,
            discovery: None,
            target_verified_z: None,
            trunk_replication_z: None,
        }
    };

    // 1. L0 Coarse Prior (`bin4`) + L1 Native & Guided Splits (unified for single-tile & tiled paths `C6`!)
    let mut coarse_trunks: Vec<DetectedTrack> = Vec::new();
    let mut parent_coverage = Vec::new();
    let mut coarse_apix_mean_nm = 1.525f32;
    let mut bridge_verify_fallback: Option<(Vec<f32>, Vec<bool>, [usize; 3], [f32; 3])> = None;

    let run_coarse_prior = pyramid_mode == PyramidMode::Auto
        && (matches!(route, ScaleRoute::CoarsePriorAndNativeSplit) || bin1_base_bin.is_some())
        && base_dims[0] >= 32
        && base_dims[1] >= 32
        && base_dims[2] >= 16;

    if run_coarse_prior {
        let (c_vol, c_dims, c_apix_a, _crop_end) = box_bin_volume(base_vol, base_dims, base_apix_a, 2);
        let base_excl_union: Vec<bool> = base_excl
            .iter()
            .zip(base_mt.iter())
            .map(|(&a, &b)| a || b)
            .collect();
        let (c_excl, _) = box_bin_mask_any(&base_excl_union, base_dims, 2);
        let c_empty_mt = vec![false; c_excl.len()];
        if let Some(c_ev) = build_classical_v5_evidence(&c_vol, c_dims, c_apix_a, &c_excl, &c_empty_mt, false) {
            let c_cfg = TraceConfig::for_spacing(false);
            let (_c_mask, c_tracks_ev) = trace_filament_polylines(&c_ev, &c_cfg);
            for (k, ctr) in c_tracks_ev.iter().enumerate() {
                let mut dt = ev_track_to_detected(
                    ctr,
                    c_ev.apix_nm,
                    origin_nm,
                    TrackKind::UnresolvedBundle,
                    ScaleOrigin::CoarseInherited,
                );
                dt.id = 100_000 + k as u32;
                coarse_trunks.push(dt);
            }
            coarse_apix_mean_nm = (c_apix_a[0] + c_apix_a[1] + c_apix_a[2]) / 30.0;
            if ev_opt.is_none() && bridge_mode == BridgeMode::Auto {
                bridge_verify_fallback = Some((c_ev.verify_filt, c_ev.excl, c_ev.dims, c_ev.apix_nm));
            }
        }
    }

    let (mask_w_opt, mut detected_tracks): (Option<Vec<bool>>, Vec<DetectedTrack>) =
        if let Some(ref ev) = ev_opt {
            let (mask_w, native_ev_tracks) = trace_filament_polylines(ev, &cfg);
            let mut tracks: Vec<DetectedTrack> = native_ev_tracks
                .iter()
                .map(|tr| {
                    ev_track_to_detected(
                        tr,
                        ev.apix_nm,
                        origin_nm,
                        TrackKind::SingleFilament,
                        ScaleOrigin::Native,
                    )
                })
                .collect();
            if run_coarse_prior && (!coarse_trunks.is_empty() || !tracks.is_empty()) {
                let prior = build_bundle_continuation_prior(
                    &coarse_trunks,
                    &tracks,
                    ev.dims,
                    ev.apix_nm,
                    origin_nm,
                    &ev.excl,
                    14.0,
                    45.0,
                );
                let next_id = tracks.iter().map(|t| t.id).max().unwrap_or(0) + 1;
                let split_ev_tracks =
                    extract_coarse_prior_splits(ev, &native_ev_tracks, &prior, &cfg, next_id);
                for strk in split_ev_tracks {
                    tracks.push(ev_track_to_detected(
                        &strk,
                        ev.apix_nm,
                        origin_nm,
                        TrackKind::SingleFilament,
                        ScaleOrigin::CoarsePriorSplit,
                    ));
                }
            }
            (Some(mask_w), tracks)
        } else {
            let noop_prog = |_: &str, _: usize, _: usize| {};
            let l1_src_tag = if bin1_base_bin.is_some() { "synth" } else { "target" };
            let tracks = run_tiled_classical_l1_in_memory(
                base_vol,
                base_dims,
                base_apix_a,
                origin_nm,
                base_excl,
                base_mt,
                &coarse_trunks,
                pyramid_mode == PyramidMode::Auto,
                &cfg,
                use_cfar,
                apix_nm,
                origin_nm,
                l1_src_tag,
                &noop_prog,
            );
            (None, tracks)
        };

    // 2. L1 -> L2 Native `bin1` High-Frequency Residual Pass (`ScaleOrigin::FineResidual`)!
    // Uses `cluster_guide_rois_nm` (bounded <= 64M/box, ZERO global-bbox OOM; fixes `C6` / Party A B-A5!)
    if run_coarse_prior && bin1_base_bin.is_some() {
        use super::pyramid::{
            audit_and_refine_l1_track_on_l2, cluster_guide_rois_nm, dedup_fine_tracks_world_nm,
        };
        let mut guide_tracks: Vec<DetectedTrack> =
            Vec::with_capacity(coarse_trunks.len() + detected_tracks.len());
        guide_tracks.extend(coarse_trunks.iter().cloned());
        guide_tracks.extend(
            detected_tracks
                .iter()
                .filter(|t| t.kind == TrackKind::SingleFilament)
                .cloned(),
        );
        if !guide_tracks.is_empty() {
            let guide_boxes = cluster_guide_rois_nm(&guide_tracks, n, apix_nm, origin_nm, 20.0, 64_000_000);
            // Shared full-volume bin1 background PSD profile so tight bundle ROIs NEVER self-contaminate!
            let bin1_profile = estimate_global_whitening_profile_at(
                n,
                apix_a,
                ((apix_a[0] + apix_a[1] + apix_a[2]) / 3.0).max(6.0),
                1.8,
                3.0,
                ProfileMode::ReplacePsd,
                (0.0, 1.0),
                true,
                true,
                |orig, bdims| {
                    let [bx0, by0, bz0] = orig;
                    let [brx, bry, brz] = bdims;
                    let mut out = vec![0.0f32; brx * bry * brz];
                    for dz in 0..brz {
                        let sz = (bz0 + dz) * n[1];
                        for dy in 0..bry {
                            let s_off = (sz + by0 + dy) * n[0] + bx0;
                            let d_off = (dz * bry + dy) * brx;
                            out[d_off..d_off + brx].copy_from_slice(&pos_std_vol[s_off..s_off + brx]);
                        }
                    }
                    Some(out)
                },
            );
            let mut l2_new: Vec<DetectedTrack> = Vec::new();
            let mut next_l2_id = detected_tracks.iter().map(|t| t.id).max().unwrap_or(0) + 1;
            let mut refined_ids = std::collections::HashSet::<u32>::new();
            for ([x0, y0, z0], roi_dims) in guide_boxes {
                let [rx, ry, rz] = roi_dims;
                let mut roi_vol = vec![0.0f32; rx * ry * rz];
                let mut roi_excl = vec![false; rx * ry * rz];
                roi_vol
                    .par_chunks_mut(rx * ry)
                    .zip(roi_excl.par_chunks_mut(rx * ry))
                    .enumerate()
                    .for_each(|(dz, (vp, ep))| {
                        let sz = (z0 + dz) * n[1];
                        for dy in 0..ry {
                            let src_off = (sz + y0 + dy) * n[0] + x0;
                            let dst_off = dy * rx;
                            vp[dst_off..dst_off + rx].copy_from_slice(&pos_std_vol[src_off..src_off + rx]);
                            for dx in 0..rx {
                                ep[dst_off + dx] = exclude_mask[src_off + dx] || mt_mask[src_off + dx];
                            }
                        }
                    });
                let roi_origin_nm = [
                    origin_nm[0] + x0 as f32 * apix_nm[0],
                    origin_nm[1] + y0 as f32 * apix_nm[1],
                    origin_nm[2] + z0 as f32 * apix_nm[2],
                ];
                if let Some(ev_l2) = build_bin1_fine_evidence_roi(
                    &roi_vol,
                    roi_dims,
                    apix_a,
                    &roi_excl,
                    bin1_profile.as_ref(),
                ) {
                    drop(roi_vol);
                    drop(roi_excl);
                    let prior_l1 = build_coarse_prior_field(
                        &guide_tracks,
                        ev_l2.dims,
                        ev_l2.apix_nm,
                        roi_origin_nm,
                        10.0,
                    );
                    let existing_l1_on_l2: Vec<ThinFilamentTrack> = detected_tracks
                        .iter()
                        .filter(|t| t.kind == TrackKind::SingleFilament)
                        .map(|t| ThinFilamentTrack {
                            id: t.id,
                            points_vox: t
                                .points_nm
                                .iter()
                                .map(|&p| nm_to_vox(p, ev_l2.apix_nm, roi_origin_nm))
                                .collect(),
                            length_nm: t.length_nm,
                            mean_score: t.mean_score,
                            verified_z: t.verified_z,
                        })
                        .collect();
                    let l2_tracks = extract_fine_residual_splits(
                        &ev_l2,
                        &existing_l1_on_l2,
                        &prior_l1,
                        &cfg,
                        next_l2_id,
                    );
                    next_l2_id += l2_tracks.len() as u32 + 1;
                    for l2t in l2_tracks {
                        l2_new.push(ev_track_to_detected(
                            &l2t,
                            ev_l2.apix_nm,
                            roi_origin_nm,
                            TrackKind::SingleFilament,
                            ScaleOrigin::FineResidual,
                        ));
                    }
                    for tr in &mut detected_tracks {
                        if tr.kind == TrackKind::SingleFilament {
                            let allow_snap = !refined_ids.contains(&tr.id);
                            if audit_and_refine_l1_track_on_l2(
                                tr,
                                &ev_l2,
                                roi_origin_nm,
                                apix_nm,
                                origin_nm,
                                allow_snap,
                            ) {
                                refined_ids.insert(tr.id);
                            }
                        }
                    }
                }
            }
            let mut deduped = dedup_fine_tracks_world_nm(l2_new, 5.0);
            let mut next_clean = detected_tracks.iter().map(|t| t.id).max().unwrap_or(0) + 1;
            for tr in &mut deduped {
                tr.id = next_clean;
                next_clean += 1;
            }
            detected_tracks.extend(deduped);
        }
    }

    if run_coarse_prior && !coarse_trunks.is_empty() {
        let next_ub_id = detected_tracks.iter().map(|t| t.id).max().unwrap_or(0) + 1;
        let (intervals, child_map, unresolved) = reconcile_parent_child_coverage(
            &coarse_trunks,
            &detected_tracks,
            coarse_apix_mean_nm,
            apix_nm,
            origin_nm,
            next_ub_id,
        );
        for dt in &mut detected_tracks {
            if let Some(&pid) = child_map.get(&dt.id) {
                dt.parent_trunk_id = Some(pid);
            }
        }
        parent_coverage = intervals;
        detected_tracks.extend(unresolved);
    }

    // 3. Pillar 1: Scientifically honest 1-DOF gap completion on canonical `verify_filt`!
    let mut graph = if bridge_mode == BridgeMode::Auto {
        let bcfg = BridgeConfig::for_class(opts.filament_class);
        if let Some(ref ev) = ev_opt {
            let ev_apix_a = [ev.apix_nm[0] * 10.0, ev.apix_nm[1] * 10.0, ev.apix_nm[2] * 10.0];
            let mut g = link_filament_gaps(
                detected_tracks,
                coarse_trunks,
                parent_coverage,
                &ev.verify_filt,
                &ev.excl,
                ev.dims,
                ev_apix_a,
                opts.origin_a,
                EvidenceLineage::Canonical,
                opts.source_sha256.clone(),
                &bcfg,
            );
            g.dims = n;
            g.apix_a = apix_a;
            g
        } else if let Some((ref vf, ref ex, vdims, vapix_nm)) = bridge_verify_fallback {
            let v_apix_a = [vapix_nm[0] * 10.0, vapix_nm[1] * 10.0, vapix_nm[2] * 10.0];
            let mut g = link_filament_gaps(
                detected_tracks,
                coarse_trunks,
                parent_coverage,
                vf,
                ex,
                vdims,
                v_apix_a,
                opts.origin_a,
                EvidenceLineage::Canonical,
                opts.source_sha256.clone(),
                &bcfg,
            );
            g.dims = n;
            g.apix_a = apix_a;
            g
        } else {
            FilamentGraph {
                schema_version: 2,
                lineage: EvidenceLineage::Canonical,
                source_sha256: opts.source_sha256.clone(),
                dims: n,
                apix_a,
                origin_a: opts.origin_a,
                tracks: detected_tracks,
                coarse_trunks,
                parent_coverage,
                bridges: Vec::new(),
                junctions: Vec::new(),
                merged_chains: Vec::new(),
            }
        }
    } else {
        FilamentGraph {
            schema_version: 2,
            lineage: EvidenceLineage::Canonical,
            source_sha256: opts.source_sha256.clone(),
            dims: n,
            apix_a,
            origin_a: opts.origin_a,
            tracks: detected_tracks,
            coarse_trunks,
            parent_coverage,
            bridges: Vec::new(),
            junctions: Vec::new(),
            merged_chains: Vec::new(),
        }
    };

    // Rasterize `SingleFilament` tracks + `VerifiedGap` bridges onto native mask (never double-counting UnresolvedBundle)
    let has_new_geom = ev_opt.is_none()
        || bin1_base_bin.is_some()
        || graph.verified_bridges().next().is_some()
        || graph.tracks.iter().any(|t| {
            matches!(
                t.scale_origin,
                ScaleOrigin::CoarsePriorSplit | ScaleOrigin::FineResidual
            )
        });
    let mask_full = if has_new_geom {
        let mut m = rasterize_filament_graph(&graph, None, cfg.paint_r_nm, RasterProv::AllVerified);
        // Ensure zero exclusion overlap
        for i in 0..m.len() {
            if exclude_mask[i] || mt_mask[i] {
                m[i] = false;
            }
        }
        m
    } else if let (Some(ref ev), Some(mask_w)) = (&ev_opt, mask_w_opt) {
        if ev.dims == n {
            mask_w
        } else {
            upsample_mask(&mask_w, ev.dims, n)
        }
    } else {
        vec![false; n[0] * n[1] * n[2]]
    };

    // Keep legacy `thin_polylines` synced with all `SingleFilament` tracks
    let legacy_tracks: Vec<ThinFilamentTrack> = graph
        .tracks
        .iter()
        .filter(|t| t.kind == TrackKind::SingleFilament)
        .map(|t| ThinFilamentTrack {
            id: t.id,
            points_vox: t.points_vox.clone(),
            length_nm: t.length_nm,
            mean_score: t.mean_score,
            verified_z: t.verified_z,
        })
        .collect();
    // Ensure graph.dims & apix_a match native frame
    graph.dims = n;
    graph.apix_a = apix_a;

    (mask_full, legacy_tracks, det_tag, graph)
}

/// Projects a boolean exclusion mask from `src_affine` onto `dst_affine` by exact physical
/// nearest-voxel lookup (no extra coarse dilation that would swallow adjacent F-actin!).
/// Conservative footprint box-OR world projection (`C9`): every destination voxel `[i, i+1)`
/// checks ALL source voxels intersecting its physical extent so thin 1-voxel membrane walls
/// NEVER vanish under 2× downsampling!
fn project_excl_mask_world(
    src_mask: &[bool],
    src_affine: &super::grid::VolumeAffine,
    dst_affine: &super::grid::VolumeAffine,
) -> Vec<bool> {
    let [dx, dy, dz] = dst_affine.dims;
    let [sx, sy, sz] = src_affine.dims;
    let map_spans = |dn: usize, d_orig: f32, d_sp: f32, s_orig: f32, s_sp: f32, sn: usize| -> Vec<Option<(usize, usize)>> {
        (0..dn)
            .map(|i| {
                let w0 = d_orig as f64 + i as f64 * d_sp as f64;
                let w1 = d_orig as f64 + (i + 1) as f64 * d_sp as f64;
                let s0f = (w0 - s_orig as f64) / s_sp as f64;
                let s1f = (w1 - s_orig as f64) / s_sp as f64;
                let lo = s0f.floor() as isize;
                let hi = (s1f.ceil() as isize).max(lo + 1);
                if hi <= 0 || lo >= sn as isize {
                    return None;
                }
                let lo_c = lo.clamp(0, sn as isize - 1) as usize;
                let hi_c = hi.clamp(lo_c as isize + 1, sn as isize) as usize;
                Some((lo_c, hi_c))
            })
            .collect()
    };
    let mx = map_spans(dx, dst_affine.origin_a[0], dst_affine.spacing_a[0], src_affine.origin_a[0], src_affine.spacing_a[0], sx);
    let my = map_spans(dy, dst_affine.origin_a[1], dst_affine.spacing_a[1], src_affine.origin_a[1], src_affine.spacing_a[1], sy);
    let mz = map_spans(dz, dst_affine.origin_a[2], dst_affine.spacing_a[2], src_affine.origin_a[2], src_affine.spacing_a[2], sz);
    let mut out = vec![false; dx * dy * dz];
    out.par_chunks_mut(dx * dy).enumerate().for_each(|(z, plane)| {
        let Some((sz0, sz1)) = mz[z] else { return };
        for y in 0..dy {
            let Some((sy0, sy1)) = my[y] else { continue };
            let row_d = y * dx;
            for x in 0..dx {
                let Some((sx0, sx1)) = mx[x] else { continue };
                'scan: for zz in sz0..sz1 {
                    let z_off = zz * sy;
                    for yy in sy0..sy1 {
                        let row_s = (z_off + yy) * sx;
                        for xx in sx0..sx1 {
                            if src_mask[row_s + xx] {
                                plane[row_d + x] = true;
                                break 'scan;
                            }
                        }
                    }
                }
            }
        }
    });
    out
}

fn standardize_pos_std_scale(raw: &[f32], bright_density: bool) -> Vec<f32> {
    let (med, sd) = robust_median_mad(raw);
    let sign = if bright_density { 1.0f32 } else { -1.0f32 };
    let inv = 1.0 / sd.max(1e-6);
    raw.par_iter()
        .map(|&v| if v.is_finite() { sign * (v - med) * inv } else { 0.0 })
        .collect()
}

/// Estimates ideal voxel count at `11.5 Å/px` medium grid to decide whether XY tiling is needed
/// so full-frame `1536×1536×320` bin2 tomograms NEVER silently degrade to `21 Å/px`.
fn ideal_medium_grid_voxels(dims: [usize; 3], apix_a: [f32; 3]) -> usize {
    let mean_px = (apix_a[0] + apix_a[1] + apix_a[2]) / 3.0;
    if mean_px >= 11.5 {
        return dims[0] * dims[1] * dims[2];
    }
    let s = (11.5 / mean_px).max(1.0) as f64;
    let mx = ((dims[0] as f64 / s).round() as usize).max(1);
    let my = ((dims[1] as f64 / s).round() as usize).max(1);
    let mz = ((dims[2] as f64 / s).round() as usize).max(1);
    mx.saturating_mul(my).saturating_mul(mz)
}

/// Chooses independent `(ntx, nty)` XY tile counts so EVERY tile — including interior tiles with
/// full overlap `[ov_x, ov_y]` — stays strictly within BOTH the `36M` medium (`11.5 Å/px`) AND
/// `56M` fine (`9.5 Å/px`) caps (ZERO silent tile coarsening; `C5` / Claude B4 + Codex M1!).
fn choose_xy_tile_grid(dims: [usize; 3], apix_a: [f32; 3], ov_x: usize, ov_y: usize) -> (usize, usize) {
    let [lx, ly, lz] = dims;
    let mean_px = (apix_a[0] + apix_a[1] + apix_a[2]) / 3.0;
    let fine_a = mean_px.max(9.5);
    let med_a = mean_px.max(11.5);
    let tile_vox = |nx: usize, ny: usize, target_a: f32| -> usize {
        let tx = ((nx as f64) * apix_a[0] as f64 / target_a as f64).round().max(4.0) as usize;
        let ty = ((ny as f64) * apix_a[1] as f64 / target_a as f64).round().max(4.0) as usize;
        let tz = ((lz as f64) * apix_a[2] as f64 / target_a as f64).round().max(4.0) as usize;
        tx.saturating_mul(ty).saturating_mul(tz)
    };
    let mut ntx = 1usize;
    let mut nty = 1usize;
    while ntx < 12 && nty < 12 {
        let worst_x = (lx + ntx - 1) / ntx + if ntx > 1 { ov_x } else { 0 };
        let worst_y = (ly + nty - 1) / nty + if nty > 1 { ov_y } else { 0 };
        let mv = tile_vox(worst_x.min(lx), worst_y.min(ly), med_a);
        let fv = tile_vox(worst_x.min(lx), worst_y.min(ly), fine_a);
        if mv <= 34_000_000 && fv <= 54_000_000 {
            break;
        }
        // Split whichever axis has larger worst-case physical extent
        if worst_x as f32 * apix_a[0] >= worst_y as f32 * apix_a[1] {
            ntx += 1;
        } else {
            nty += 1;
        }
    }
    (ntx, nty)
}

/// Runs full-resolution (`11.5 Å/px` medium + `9.5 Å/px` fine) L1 Native + Guided Bundle Split
/// across overlapping XY tiles (80 nm overlap) using ONE shared `GlobalWhiteningProfile` (`C5`)
/// and streamed per-tile reads (`read_tile` -> zero 5.6 GiB full-volume copy!).
#[allow(clippy::too_many_arguments)]
fn run_tiled_classical_l1_streamed<F>(
    l1_dims: [usize; 3],
    l1_apix_a: [f32; 3],
    l1_origin_nm: [f32; 3],
    l1_excl: &[bool],
    l1_mt: &[bool],
    coarse_trunks: &[super::bridge::DetectedTrack],
    run_guided_splits: bool,
    cfg: &TraceConfig,
    use_cfar: bool,
    target_apix_nm: [f32; 3],
    target_origin_nm: [f32; 3],
    l1_source_tag: &str,
    global_profile: Option<&GlobalWhiteningProfile>,
    read_tile_pos_std: F,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> anyhow::Result<Vec<super::bridge::DetectedTrack>>
where
    F: Fn([usize; 3], [usize; 3]) -> anyhow::Result<Vec<f32>>,
{
    use super::bridge::{nm_to_vox, vox_to_nm, DetectedTrack, ScaleOrigin, TrackKind};
    use super::pyramid::{
        build_bundle_continuation_prior, extract_coarse_prior_splits,
        stitch_and_dedup_tiled_tracks_with_tiles,
    };

    let [lx, ly, lz] = l1_dims;
    let l1_apix_nm = [l1_apix_a[0] * 0.1, l1_apix_a[1] * 0.1, l1_apix_a[2] * 0.1];
    let l1_mean_px = (l1_apix_a[0] + l1_apix_a[1] + l1_apix_a[2]) / 3.0;
    let verified_bin: u8 = if l1_mean_px <= 11.5 { 2 } else { 4 };
    let ov_x = ((80.0 / l1_apix_nm[0]).ceil() as usize).min(lx / 4);
    let ov_y = ((80.0 / l1_apix_nm[1]).ceil() as usize).min(ly / 4);
    let (ntx, nty) = choose_xy_tile_grid(l1_dims, l1_apix_a, ov_x, ov_y);

    let tile_spans = |len: usize, nt: usize, ov: usize| -> Vec<(usize, usize)> {
        let mut spans = Vec::with_capacity(nt);
        for i in 0..nt {
            let core0 = i * len / nt;
            let core1 = (i + 1) * len / nt;
            let t0 = core0.saturating_sub(if i > 0 { ov / 2 } else { 0 });
            let t1 = (core1 + if i + 1 < nt { ov / 2 } else { 0 }).min(len);
            spans.push((t0, t1));
        }
        spans
    };
    let x_spans = tile_spans(lx, ntx, ov_x);
    let y_spans = tile_spans(ly, nty, ov_y);
    let total_tiles = x_spans.len() * y_spans.len();
    let has_mt = l1_mt.len() == l1_excl.len();

    let mut tagged_tracks: Vec<(usize, DetectedTrack)> = Vec::new();
    let mut tile_idx = 0usize;

    for &(y0, y1) in &y_spans {
        let ty = y1 - y0;
        for &(x0, x1) in &x_spans {
            tile_idx += 1;
            let tx = x1 - x0;
            progress("多尺度细丝检测：L1 (bin2) 高分辨分块追踪", tile_idx, total_tiles);

            let t_vol = read_tile_pos_std([x0, y0, 0], [tx, ty, lz])?;
            let tlen = tx * ty * lz;
            let mut t_excl = vec![false; tlen];
            let t_mt_empty: Vec<bool> = Vec::new();
            t_excl
                .par_chunks_mut(tx * ty)
                .enumerate()
                .for_each(|(z, ep)| {
                    let s_plane = z * ly;
                    for dy in 0..ty {
                        let s_row = (s_plane + y0 + dy) * lx + x0;
                        let d_row = dy * tx;
                        if has_mt {
                            for dx in 0..tx {
                                ep[d_row + dx] = l1_excl[s_row + dx] || l1_mt[s_row + dx];
                            }
                        } else {
                            ep[d_row..d_row + tx].copy_from_slice(&l1_excl[s_row..s_row + tx]);
                        }
                    }
                });

            let t_origin_nm = [
                l1_origin_nm[0] + x0 as f32 * l1_apix_nm[0],
                l1_origin_nm[1] + y0 as f32 * l1_apix_nm[1],
                l1_origin_nm[2],
            ];
            let Some(ev_t) = build_classical_v5_evidence_with_profile(
                &t_vol,
                [tx, ty, lz],
                l1_apix_a,
                &t_excl,
                &t_mt_empty,
                use_cfar,
                global_profile,
            ) else {
                eprintln!(
                    "[autoseg::rods] tiled L1 tile {tile_idx}/{total_tiles} (x={x0}..{x1}, y={y0}..{y1}) skipped (flat/empty)"
                );
                continue;
            };
            drop(t_vol);
            drop(t_excl);

            let (_m_t, native_t) = trace_filament_polylines(&ev_t, cfg);
            let to_det = |tr: &ThinFilamentTrack, origin: ScaleOrigin, disc: &str| -> DetectedTrack {
                let pts_nm: Vec<[f32; 3]> = tr
                    .points_vox
                    .iter()
                    .map(|&p| vox_to_nm(p, ev_t.apix_nm, t_origin_nm))
                    .collect();
                let pts_vox: Vec<[f32; 3]> = pts_nm
                    .iter()
                    .map(|&p| nm_to_vox(p, target_apix_nm, target_origin_nm))
                    .collect();
                DetectedTrack {
                    id: tr.id,
                    kind: TrackKind::SingleFilament,
                    scale_origin: origin,
                    parent_trunk_id: None,
                    points_vox: pts_vox,
                    points_nm: pts_nm,
                    length_nm: tr.length_nm,
                    mean_score: tr.mean_score,
                    verified_z: tr.verified_z,
                    verified_on_bin: Some(verified_bin),
                    level_source: Some(l1_source_tag.to_string()),
                    discovery: Some(disc.to_string()),
                    target_verified_z: None,
                    trunk_replication_z: None,
                }
            };

            let tile_native_det: Vec<DetectedTrack> = native_t
                .iter()
                .map(|tr| to_det(tr, ScaleOrigin::Native, "native"))
                .collect();

            if run_guided_splits && (!coarse_trunks.is_empty() || !tile_native_det.is_empty()) {
                let prior = build_bundle_continuation_prior(
                    coarse_trunks,
                    &tile_native_det,
                    ev_t.dims,
                    ev_t.apix_nm,
                    t_origin_nm,
                    &ev_t.excl,
                    14.0,
                    45.0,
                );
                let next_id = native_t.iter().map(|t| t.id).max().unwrap_or(0) + 1;
                let split_t = extract_coarse_prior_splits(&ev_t, &native_t, &prior, cfg, next_id);
                for tr in tile_native_det {
                    tagged_tracks.push((tile_idx, tr));
                }
                for st in &split_t {
                    tagged_tracks.push((tile_idx, to_det(st, ScaleOrigin::CoarsePriorSplit, "guidedSplit")));
                }
            } else {
                for tr in tile_native_det {
                    tagged_tracks.push((tile_idx, tr));
                }
            }
        }
    }

    Ok(stitch_and_dedup_tiled_tracks_with_tiles(
        tagged_tracks,
        target_apix_nm,
        target_origin_nm,
        4.5,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_tiled_classical_l1_in_memory(
    l1_pos_std: &[f32],
    l1_dims: [usize; 3],
    l1_apix_a: [f32; 3],
    l1_origin_nm: [f32; 3],
    l1_excl: &[bool],
    l1_mt: &[bool],
    coarse_trunks: &[super::bridge::DetectedTrack],
    run_guided_splits: bool,
    cfg: &TraceConfig,
    use_cfar: bool,
    target_apix_nm: [f32; 3],
    target_origin_nm: [f32; 3],
    l1_source_tag: &str,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Vec<super::bridge::DetectedTrack> {
    let [lx, ly, _lz] = l1_dims;
    let slice_box = |orig: [usize; 3], bdims: [usize; 3]| -> Vec<f32> {
        let [x0, y0, z0] = orig;
        let [tx, ty, tz] = bdims;
        let mut out = vec![0.0f32; tx * ty * tz];
        out.par_chunks_mut(tx * ty).enumerate().for_each(|(dz, vp)| {
            let s_plane = (z0 + dz) * ly;
            for dy in 0..ty {
                let s_row = (s_plane + y0 + dy) * lx + x0;
                let d_row = dy * tx;
                vp[d_row..d_row + tx].copy_from_slice(&l1_pos_std[s_row..s_row + tx]);
            }
        });
        out
    };
    let g_prof = estimate_global_whitening_profile(
        l1_dims,
        l1_apix_a,
        (0.0, 1.0),
        true,
        true,
        |o, d| Some(slice_box(o, d)),
    );
    run_tiled_classical_l1_streamed(
        l1_dims,
        l1_apix_a,
        l1_origin_nm,
        l1_excl,
        l1_mt,
        coarse_trunks,
        run_guided_splits,
        cfg,
        use_cfar,
        target_apix_nm,
        target_origin_nm,
        l1_source_tag,
        g_prof.as_ref(),
        |o, d| Ok(slice_box(o, d)),
        progress,
    )
    .unwrap_or_default()
}

/// True Multi-Volume (`bin4 + bin2 + bin1`) cascading rod & thin-filament detector (`04_final_design.md §3.4`).
/// Returns `(RodResult, dropped_trunks, coarse_level_demoted)`.
#[allow(clippy::too_many_arguments)]
pub fn detect_rods_multiscale(
    stack: &super::scale_stack::ScaleStack,
    target_med_sd: (f32, f32),
    bright_density: bool,
    verified_exclude_mask: &[bool],
    want_mt: bool,
    want_thin: bool,
    opts: &ThinFilamentOpts,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> anyhow::Result<(RodResult, usize, bool)> {
    use super::bridge::{
        link_filament_gaps, nm_to_vox, rasterize_filament_graph, vox_to_nm, BridgeConfig,
        DetectedTrack, EvidenceLineage, FilamentGraph, RasterProv, ScaleOrigin, TrackKind,
    };
    use super::pyramid::{
        audit_and_refine_l1_track_on_l2, box_bin_mask_any, box_bin_volume,
        build_bundle_continuation_prior, build_coarse_prior_field, clip_tracks_to_target_fov,
        cluster_guide_rois_nm, dedup_fine_tracks_world_nm, extract_coarse_prior_splits,
        extract_fine_residual_splits, filter_tracks_against_existing_world_nm,
        find_l1_subthreshold_candidate_boxes, reconcile_parent_child_coverage,
        verify_level_replication,
    };
    use super::scale_stack::PhysicalSlot;

    let n = stack.target_affine.dims;
    let total = n[0] * n[1] * n[2];
    let apix_a = stack.target_affine.spacing_a;
    let apix_nm = [apix_a[0] * 0.1, apix_a[1] * 0.1, apix_a[2] * 0.1];
    let origin_nm = [
        stack.target_affine.origin_a[0] * 0.1,
        stack.target_affine.origin_a[1] * 0.1,
        stack.target_affine.origin_a[2] * 0.1,
    ];
    let target_is_bin1 = stack.target_slot == Some(PhysicalSlot::Fine);

    // Stream-directly check (`C5` / Codex B5 + Claude B4): when target is a large full-frame bin2
    // tomogram (`1536×1536×320`) and MT detection is disabled, NEVER materialize a 2.81 GiB `raw_t`
    // + 2.81 GiB `l1_pos_std` copy in RAM! Stream tiles directly from `stack.target_source`!
    let stream_target_tiled_l1 = !target_is_bin1
        && !want_mt
        && stack.target_affine.mean_spacing_a() < 11.5
        && ideal_medium_grid_voxels(n, apix_a) > 42_000_000;

    // 1. Acquire L1 (`Mid`, ~7.6 Å) volume (or streamed handle) & affine
    progress("多尺度细丝检测：加载中尺度 (bin2) 基础体", 0, 4);
    let (l1_pos_std_opt, l1_affine, l1_source_tag): (
        Option<Vec<f32>>,
        super::grid::VolumeAffine,
        &'static str,
    ) = if target_is_bin1 {
        if let Some(mid_reg) = stack.mid.external() {
            let (mut raw_m, aff_m) = mid_reg.read_target_overlap_box(&stack.target_affine, 20.0)?;
            let (med, sd) = robust_median_mad(&raw_m);
            let sign = if bright_density { 1.0f32 } else { -1.0f32 };
            let inv = 1.0 / sd.max(1e-6);
            raw_m.par_iter_mut().for_each(|v| {
                *v = if v.is_finite() { sign * (*v - med) * inv } else { 0.0 };
            });
            (Some(raw_m), aff_m, "external")
        } else {
            let b = if stack.target_affine.mean_spacing_a() * 2.0 >= 6.5 { 2 } else { 4 };
            let (mut raw_b, bdims) = stack.target_source.box_bin_streamed(b)?;
            let (med, sd) = robust_median_mad(&raw_b);
            let sign = if bright_density { 1.0f32 } else { -1.0f32 };
            let inv = 1.0 / sd.max(1e-6);
            raw_b.par_iter_mut().for_each(|v| {
                *v = if v.is_finite() { sign * (*v - med) * inv } else { 0.0 };
            });
            let b_sp = [apix_a[0] * b as f32, apix_a[1] * b as f32, apix_a[2] * b as f32];
            let b_aff = super::grid::VolumeAffine::new(bdims, b_sp, stack.target_affine.origin_a, true)?;
            (Some(raw_b), b_aff, "synth")
        }
    } else if stream_target_tiled_l1 {
        (None, stack.target_affine, "target")
    } else {
        let mut raw_t = stack.target_source.read_box_xyz([0, 0, 0], n)?;
        let (t_med, t_sd) = target_med_sd;
        let sign = if bright_density { 1.0f32 } else { -1.0f32 };
        let inv = 1.0 / t_sd.max(1e-6);
        raw_t.par_iter_mut().for_each(|v| {
            *v = if v.is_finite() { sign * (*v - t_med) * inv } else { 0.0 };
        });
        (Some(raw_t), stack.target_affine, "target")
    };

    // Exact affine match check (`C12` / Codex M4: must also verify `spacing_a`!)
    let l1_excl_owned: Option<Vec<bool>> = if l1_affine.dims == n
        && l1_affine.origin_a == stack.target_affine.origin_a
        && l1_affine.spacing_a == stack.target_affine.spacing_a
    {
        None
    } else {
        Some(project_excl_mask_world(verified_exclude_mask, &stack.target_affine, &l1_affine))
    };
    let l1_excl: &[bool] = l1_excl_owned.as_deref().unwrap_or(verified_exclude_mask);

    // Lazy MT/TB masks (`C5`: avoid sitting on 1.5 GiB of empty `Vec<bool>` when `!want_mt`!)
    let mut mt_mask_opt: Option<Vec<bool>> = None;
    let mut mt_count = 0usize;
    let mut mt_lengths = Vec::new();
    let mut lumen_checked = false;
    let mut tb_mask_opt: Option<Vec<bool>> = None;
    let mut tb_count = 0usize;
    let mut l1_mt: Vec<bool> = Vec::new();

    if want_mt {
        if let Some(ref l1_pos_std) = l1_pos_std_opt {
            progress("多尺度细丝检测：微管/管状束检测", 1, 4);
            let l1_raw_dark: Vec<f32> = l1_pos_std.par_iter().map(|&v| -v).collect();
            let mt_sub = detect_rods(
                &l1_raw_dark,
                l1_pos_std,
                l1_affine.dims,
                l1_affine.spacing_a,
                true,
                l1_excl,
                false,
                progress,
            );
            l1_mt = mt_sub.microtubules_mask.clone();
            mt_count = mt_sub.microtubules_count;
            mt_lengths = mt_sub.microtubules_lengths_nm;
            lumen_checked = mt_sub.lumen_checked;
            tb_count = mt_sub.tube_bundles_count;
            mt_mask_opt = Some(project_excl_mask_world(&mt_sub.microtubules_mask, &l1_affine, &stack.target_affine));
            tb_mask_opt = Some(project_excl_mask_world(&mt_sub.tube_bundles_mask, &l1_affine, &stack.target_affine));
        }
    }

    if !want_thin {
        return Ok((
            RodResult {
                microtubules_mask: mt_mask_opt.unwrap_or_else(|| vec![false; total]),
                microtubules_count: mt_count,
                microtubules_lengths_nm: mt_lengths,
                lumen_checked,
                tube_bundles_mask: tb_mask_opt.unwrap_or_else(|| vec![false; total]),
                tube_bundles_count: tb_count,
                thin_filaments_mask: vec![false; total],
                thin_filaments_components: 0,
                thin_polylines: Vec::new(),
                thin_is_bundle: false,
                thin_detector: "none".into(),
                thin_graph: None,
            },
            0,
            false,
        ));
    }

    let use_cfar = std::env::var("TMV_ROD_CFAR").ok().as_deref() == Some("1");
    let mut cfg = TraceConfig::for_spacing(l1_affine.mean_spacing_a() < 11.5);
    if let Some(v) = parse_positive_finite_env("TMV_ROD_Z_SEED") {
        cfg.z_seed = v;
    }
    if let Some(v) = parse_positive_finite_env("TMV_ROD_MIN_VZ") {
        cfg.min_verified_z = v;
    }

    let l1_origin_nm = [
        l1_affine.origin_a[0] * 0.1,
        l1_affine.origin_a[1] * 0.1,
        l1_affine.origin_a[2] * 0.1,
    ];
    let to_detected = |tr: &ThinFilamentTrack,
                       ev_apix_nm: [f32; 3],
                       ev_origin_nm: [f32; 3],
                       kind: TrackKind,
                       origin: ScaleOrigin,
                       vbin: u8,
                       lsrc: &str,
                       disc: &str|
     -> DetectedTrack {
        let pts_nm: Vec<[f32; 3]> = tr
            .points_vox
            .iter()
            .map(|&p| vox_to_nm(p, ev_apix_nm, ev_origin_nm))
            .collect();
        let pts_vox: Vec<[f32; 3]> = pts_nm
            .iter()
            .map(|&p| nm_to_vox(p, apix_nm, origin_nm))
            .collect();
        DetectedTrack {
            id: tr.id,
            kind,
            scale_origin: origin,
            parent_trunk_id: None,
            points_vox: pts_vox,
            points_nm: pts_nm,
            length_nm: tr.length_nm,
            mean_score: tr.mean_score,
            verified_z: tr.verified_z,
            verified_on_bin: Some(vbin),
            level_source: Some(lsrc.to_string()),
            discovery: Some(disc.to_string()),
            target_verified_z: None,
            trunk_replication_z: None,
        }
    };

    // 2. L0 (`Coarse`, ~15.25 Å): External bin4 OctaWedge + 16-decoy level replication check (fallback Synth!)
    //    When streaming a large target bin2 volume (`stream_target_tiled_l1`), builds the 2x proxy directly
    //    via `box_bin_streamed(2)` (~377 MB instead of 5.6 GiB!) and keeps `c_ev` for Pillar 1 gap bridging (`C6`)!
    let mut coarse_trunks: Vec<DetectedTrack> = Vec::new();
    let mut parent_coverage = Vec::new();
    let mut dropped_trunks = 0usize;
    let mut coarse_demoted = false;
    let mut coarse_apix_mean_nm = 1.525f32;
    let need_tiled_l1 = l1_affine.mean_spacing_a() < 11.5
        && ideal_medium_grid_voxels(l1_affine.dims, l1_affine.spacing_a) > 42_000_000;
    let mut bridge_verify_fallback: Option<(Vec<f32>, Vec<bool>, [usize; 3], [f32; 3], [f32; 3])> = None;

    let build_l0_proxy_2x = || -> anyhow::Result<(Vec<f32>, [usize; 3], [f32; 3])> {
        if let Some(ref l1_pos) = l1_pos_std_opt {
            let (bp, bd, bs, _) = box_bin_volume(l1_pos, l1_affine.dims, l1_affine.spacing_a, 2);
            Ok((bp, bd, bs))
        } else {
            let (mut raw_b, bdims) = stack.target_source.box_bin_streamed(2)?;
            let (t_med, t_sd) = target_med_sd;
            let sign = if bright_density { 1.0f32 } else { -1.0f32 };
            let inv = 1.0 / t_sd.max(1e-6);
            raw_b.par_iter_mut().for_each(|v| {
                *v = if v.is_finite() { sign * (*v - t_med) * inv } else { 0.0 };
            });
            let b_sp = [
                l1_affine.spacing_a[0] * 2.0,
                l1_affine.spacing_a[1] * 2.0,
                l1_affine.spacing_a[2] * 2.0,
            ];
            Ok((raw_b, bdims, b_sp))
        }
    };

    if opts.pyramid_mode == PyramidMode::Auto {
        progress("多尺度细丝检测：L0 (bin4) 宏观主干提取", 1, 4);
        let mut got_external_l0 = false;
        if let Some(c_reg) = stack.coarse.external() {
            let (raw_c, aff_c) = c_reg.read_target_overlap_box(&stack.target_affine, 24.0)?;
            let c_pos = standardize_pos_std_scale(&raw_c, bright_density);
            drop(raw_c);
            let c_excl = project_excl_mask_world(verified_exclude_mask, &stack.target_affine, &aff_c);
            let c_empty_mt = vec![false; c_excl.len()];
            let c_orig_nm = [aff_c.origin_a[0] * 0.1, aff_c.origin_a[1] * 0.1, aff_c.origin_a[2] * 0.1];
            if let Some(c_ev) = build_classical_v5_evidence(&c_pos, aff_c.dims, aff_c.spacing_a, &c_excl, &c_empty_mt, false) {
                let c_cfg = TraceConfig::for_spacing(false);
                let (_cm, c_tracks_ev) = trace_filament_polylines(&c_ev, &c_cfg);
                let mut raw_trunks = Vec::with_capacity(c_tracks_ev.len());
                for (k, ctr) in c_tracks_ev.iter().enumerate() {
                    let mut dt = to_detected(
                        ctr,
                        c_ev.apix_nm,
                        c_orig_nm,
                        TrackKind::UnresolvedBundle,
                        ScaleOrigin::CoarseInherited,
                        4,
                        "external",
                        "coarseInherited",
                    );
                    dt.id = 100_000 + k as u32;
                    raw_trunks.push(dt);
                }
                let (b_proxy, bp_dims, bp_sp) = build_l0_proxy_2x()?;
                let bp_aff = super::grid::VolumeAffine::new(bp_dims, bp_sp, l1_affine.origin_a, true)?;
                let (kept_trunks, n_drop, level_ok) =
                    verify_level_replication(raw_trunks, &b_proxy, &bp_aff);
                dropped_trunks = n_drop;
                if level_ok {
                    coarse_trunks = kept_trunks;
                    coarse_apix_mean_nm = aff_c.mean_spacing_a() * 0.1;
                    got_external_l0 = true;
                    if need_tiled_l1 && opts.bridge_mode == BridgeMode::Auto {
                        bridge_verify_fallback = Some((
                            c_ev.verify_filt,
                            c_ev.excl,
                            c_ev.dims,
                            c_ev.apix_nm,
                            aff_c.origin_a,
                        ));
                    }
                } else {
                    coarse_demoted = true;
                }
            }
        }

        if !got_external_l0 && l1_affine.dims[0] >= 32 && l1_affine.dims[1] >= 32 && l1_affine.dims[2] >= 16 {
            let (c_vol, c_dims, c_apix_a) = build_l0_proxy_2x()?;
            let l1_excl_union: Vec<bool> = if l1_mt.len() == l1_excl.len() {
                l1_excl.par_iter().zip(l1_mt.par_iter()).map(|(&a, &b)| a || b).collect()
            } else {
                l1_excl.to_vec()
            };
            let (c_excl, _) = box_bin_mask_any(&l1_excl_union, l1_affine.dims, 2);
            drop(l1_excl_union);
            let c_empty_mt = vec![false; c_excl.len()];
            if let Some(c_ev) = build_classical_v5_evidence(&c_vol, c_dims, c_apix_a, &c_excl, &c_empty_mt, false) {
                let c_cfg = TraceConfig::for_spacing(false);
                let (_cm, c_tracks_ev) = trace_filament_polylines(&c_ev, &c_cfg);
                for (k, ctr) in c_tracks_ev.iter().enumerate() {
                    let mut dt = to_detected(
                        ctr,
                        c_ev.apix_nm,
                        l1_origin_nm,
                        TrackKind::UnresolvedBundle,
                        ScaleOrigin::CoarseInherited,
                        4,
                        "synth",
                        "coarseInherited",
                    );
                    dt.id = 100_000 + k as u32;
                    coarse_trunks.push(dt);
                }
                coarse_apix_mean_nm = (c_apix_a[0] + c_apix_a[1] + c_apix_a[2]) / 30.0;
                if need_tiled_l1 && opts.bridge_mode == BridgeMode::Auto {
                    bridge_verify_fallback = Some((
                        c_ev.verify_filt,
                        c_ev.excl,
                        c_ev.dims,
                        c_ev.apix_nm,
                        l1_affine.origin_a,
                    ));
                }
            }
        }
    }

    // 3. L1 (`bin2`) Native 136° Tracking + Unified Guided Bundle Split & Shaft Continuation:
    //    Automatically tiles XY at exact `11.5 Å/px + 9.5 Å/px` with shared `GlobalWhiteningProfile`!
    let mut ev_l1_opt: Option<FilamentEvidenceField> = None;
    let mut detected_tracks: Vec<DetectedTrack> = if need_tiled_l1 {
        if let Some(ref l1_pos_std) = l1_pos_std_opt {
            run_tiled_classical_l1_in_memory(
                l1_pos_std,
                l1_affine.dims,
                l1_affine.spacing_a,
                l1_origin_nm,
                l1_excl,
                &l1_mt,
                &coarse_trunks,
                opts.pyramid_mode == PyramidMode::Auto,
                &cfg,
                use_cfar,
                apix_nm,
                origin_nm,
                l1_source_tag,
                progress,
            )
        } else {
            // Stream directly from `stack.target_source` (< 4 GB peak RSS on 1536×1536×320!)
            let (t_med, t_sd) = target_med_sd;
            let sign = if bright_density { 1.0f32 } else { -1.0f32 };
            let inv_sd = 1.0 / t_sd.max(1e-6);
            let g_prof = estimate_global_whitening_profile(
                l1_affine.dims,
                l1_affine.spacing_a,
                target_med_sd,
                bright_density,
                false,
                |o, d| stack.target_source.read_box_xyz(o, d).ok(),
            );
            run_tiled_classical_l1_streamed(
                l1_affine.dims,
                l1_affine.spacing_a,
                l1_origin_nm,
                l1_excl,
                &l1_mt,
                &coarse_trunks,
                opts.pyramid_mode == PyramidMode::Auto,
                &cfg,
                use_cfar,
                apix_nm,
                origin_nm,
                l1_source_tag,
                g_prof.as_ref(),
                |o, d| {
                    let mut v = stack.target_source.read_box_xyz(o, d)?;
                    v.par_iter_mut().for_each(|x| {
                        *x = if x.is_finite() { sign * (*x - t_med) * inv_sd } else { 0.0 };
                    });
                    Ok(v)
                },
                progress,
            )?
        }
    } else {
        let l1_pos_std = l1_pos_std_opt.as_ref().expect("non-tiled path always materializes L1");
        progress("多尺度细丝检测：L1 (bin2) 136向全域追踪与束内劈分", 2, 4);
        let Some(ev_l1) = build_classical_v5_evidence(l1_pos_std, l1_affine.dims, l1_affine.spacing_a, l1_excl, &l1_mt, use_cfar) else {
            return Ok((
                RodResult {
                    microtubules_mask: mt_mask_opt.unwrap_or_else(|| vec![false; total]),
                    microtubules_count: mt_count,
                    microtubules_lengths_nm: mt_lengths,
                    lumen_checked,
                    tube_bundles_mask: tb_mask_opt.unwrap_or_else(|| vec![false; total]),
                    tube_bundles_count: tb_count,
                    thin_filaments_mask: vec![false; total],
                    thin_filaments_components: 0,
                    thin_polylines: Vec::new(),
                    thin_is_bundle: false,
                    thin_detector: "classical-v5-multiscale".into(),
                    thin_graph: None,
                },
                0,
                false,
            ));
        };
        let l1_vbin: u8 = if l1_affine.mean_spacing_a() <= 11.5 { 2 } else { 4 };
        let (_mask_l1, native_l1_tracks) = trace_filament_polylines(&ev_l1, &cfg);
        let mut tracks: Vec<DetectedTrack> = native_l1_tracks
            .iter()
            .map(|tr| {
                to_detected(
                    tr,
                    ev_l1.apix_nm,
                    l1_origin_nm,
                    TrackKind::SingleFilament,
                    ScaleOrigin::Native,
                    l1_vbin,
                    l1_source_tag,
                    "native",
                )
            })
            .collect();
        if opts.pyramid_mode == PyramidMode::Auto && (!coarse_trunks.is_empty() || !tracks.is_empty()) {
            let prior = build_bundle_continuation_prior(
                &coarse_trunks,
                &tracks,
                ev_l1.dims,
                ev_l1.apix_nm,
                l1_origin_nm,
                &ev_l1.excl,
                14.0,
                45.0,
            );
            let next_id = tracks.iter().map(|t| t.id).max().unwrap_or(0) + 1;
            let split_tracks = extract_coarse_prior_splits(&ev_l1, &native_l1_tracks, &prior, &cfg, next_id);
            for strk in split_tracks {
                tracks.push(to_detected(
                    &strk,
                    ev_l1.apix_nm,
                    l1_origin_nm,
                    TrackKind::SingleFilament,
                    ScaleOrigin::CoarsePriorSplit,
                    l1_vbin,
                    l1_source_tag,
                    "guidedSplit",
                ));
            }
        }
        ev_l1_opt = Some(ev_l1);
        tracks
    };
    drop(l1_pos_std_opt);
    drop(l1_excl_owned);
    drop(l1_mt);

    if opts.pyramid_mode == PyramidMode::Auto {
        // Clip halo-padded L1/L0 tracks strictly to target volume FOV `[0, n - 1]`
        // BEFORE building L2 guide boxes, ParentCoverageLedger, or gap bridges.
        detected_tracks = clip_tracks_to_target_fov(detected_tracks, n, apix_nm, origin_nm, 28.0);
        coarse_trunks = clip_tracks_to_target_fov(coarse_trunks, n, apix_nm, origin_nm, 35.0);

        // 4. L2 (`Fine`, `bin1`): Multi-cluster bounded sub-ROIs (<= 64M/box) + L1 sub-threshold sparse candidates!
        if target_is_bin1 {
            progress("多尺度细丝检测：L2 (bin1) 分块高频劈分与居中校准", 3, 4);
            let mut guide_tracks: Vec<DetectedTrack> =
                Vec::with_capacity(coarse_trunks.len() + detected_tracks.len());
            guide_tracks.extend(coarse_trunks.iter().cloned());
            guide_tracks.extend(
                detected_tracks
                    .iter()
                    .filter(|t| t.kind == TrackKind::SingleFilament)
                    .cloned(),
            );
            let guide_boxes = cluster_guide_rois_nm(
                &guide_tracks,
                n,
                apix_nm,
                origin_nm,
                20.0,
                64_000_000,
            );

            let (t_med, t_sd) = target_med_sd;
            let sign = if bright_density { 1.0f32 } else { -1.0f32 };
            let inv_sd = 1.0 / t_sd.max(1e-6);

            // Shared full-volume bin1 background PSD profile via out-of-core SlabSource so tight
            // bundle ROIs NEVER self-contaminate their own noise PSD or directional null SDs!
            let bin1_profile = estimate_global_whitening_profile_at(
                n,
                apix_a,
                ((apix_a[0] + apix_a[1] + apix_a[2]) / 3.0).max(6.0),
                1.8,
                3.0,
                ProfileMode::ReplacePsd,
                target_med_sd,
                bright_density,
                false,
                |orig, bdims| stack.target_source.read_box_xyz(orig, bdims).ok(),
            );

            let mut l2_new_tracks: Vec<DetectedTrack> = Vec::new();
            let mut next_l2_id = detected_tracks.iter().map(|t| t.id).max().unwrap_or(0) + 1;

            let slice_excl_box = |orig: [usize; 3], bdims: [usize; 3]| -> Vec<bool> {
                let [x0, y0, z0] = orig;
                let [rx, ry, rz] = bdims;
                let mut ex = vec![false; rx * ry * rz];
                let mt_ref = mt_mask_opt.as_deref();
                ex.par_chunks_mut(rx * ry).enumerate().for_each(|(dz, ep)| {
                    let sz = (z0 + dz) * n[1];
                    for dy in 0..ry {
                        let s_off = (sz + y0 + dy) * n[0] + x0;
                        let d_off = dy * rx;
                        for dx in 0..rx {
                            ep[d_off + dx] = verified_exclude_mask[s_off + dx]
                                || mt_ref.is_some_and(|m| m[s_off + dx]);
                        }
                    }
                });
                ex
            };

            // 4a. Guided sub-ROI boxes: FineResidual split + smooth L1 audit/snap (max 1 snap/track `C10`)
            let mut refined_l1_ids = std::collections::HashSet::<u32>::new();
            let n_guide = guide_boxes.len();
            for (bi, (roi_orig, roi_dims)) in guide_boxes.into_iter().enumerate() {
                progress("多尺度细丝检测：L2 (bin1) 引导块精修", bi + 1, n_guide.max(1));
                let mut roi_vol = stack.target_source.read_box_xyz(roi_orig, roi_dims)?;
                roi_vol.par_iter_mut().for_each(|v| {
                    *v = if v.is_finite() { sign * (*v - t_med) * inv_sd } else { 0.0 };
                });
                let roi_excl = slice_excl_box(roi_orig, roi_dims);
                let roi_origin_nm = [
                    origin_nm[0] + roi_orig[0] as f32 * apix_nm[0],
                    origin_nm[1] + roi_orig[1] as f32 * apix_nm[1],
                    origin_nm[2] + roi_orig[2] as f32 * apix_nm[2],
                ];
                if let Some(ev_l2) = build_bin1_fine_evidence_roi(
                    &roi_vol,
                    roi_dims,
                    apix_a,
                    &roi_excl,
                    bin1_profile.as_ref(),
                ) {
                    drop(roi_vol);
                    drop(roi_excl);
                    let prior_l1 = build_coarse_prior_field(
                        &guide_tracks,
                        ev_l2.dims,
                        ev_l2.apix_nm,
                        roi_origin_nm,
                        10.0,
                    );
                    let existing_on_l2: Vec<ThinFilamentTrack> = detected_tracks
                        .iter()
                        .filter(|t| t.kind == TrackKind::SingleFilament)
                        .map(|t| ThinFilamentTrack {
                            id: t.id,
                            points_vox: t
                                .points_nm
                                .iter()
                                .map(|&p| nm_to_vox(p, ev_l2.apix_nm, roi_origin_nm))
                                .collect(),
                            length_nm: t.length_nm,
                            mean_score: t.mean_score,
                            verified_z: t.verified_z,
                        })
                        .collect();
                    let splits = extract_fine_residual_splits(
                        &ev_l2,
                        &existing_on_l2,
                        &prior_l1,
                        &cfg,
                        next_l2_id,
                    );
                    next_l2_id += splits.len() as u32 + 1;
                    for s in splits {
                        l2_new_tracks.push(to_detected(
                            &s,
                            ev_l2.apix_nm,
                            roi_origin_nm,
                            TrackKind::SingleFilament,
                            ScaleOrigin::FineResidual,
                            1,
                            "target",
                            "guidedSplit",
                        ));
                    }
                    // Audit & smooth-refine L1 tracks overlapping this bin1 ROI (`CR-14` + `C10`)
                    for tr in &mut detected_tracks {
                        if tr.kind == TrackKind::SingleFilament {
                            let allow_snap = !refined_l1_ids.contains(&tr.id);
                            if audit_and_refine_l1_track_on_l2(
                                tr,
                                &ev_l2,
                                roi_origin_nm,
                                apix_nm,
                                origin_nm,
                                allow_snap,
                            ) {
                                refined_l1_ids.insert(tr.id);
                            }
                        }
                    }
                }
            }

            // 4b. Sparse unclaimed L1 sub-threshold candidate boxes (`CR-12`, capped <= 12 boxes / 64M vox)
            let cand_boxes = if let Some(ref ev_l1) = ev_l1_opt {
                find_l1_subthreshold_candidate_boxes(
                    ev_l1,
                    &detected_tracks,
                    l1_origin_nm,
                    n,
                    apix_nm,
                    origin_nm,
                    cfg.z_seed,
                    12,
                    64_000_000,
                )
            } else {
                Vec::new()
            };
            if !cand_boxes.is_empty() {
                let mut strict_l2_cfg = cfg;
                strict_l2_cfg.z_seed = cfg.z_seed + 0.35;
                strict_l2_cfg.min_verified_z = cfg.min_verified_z + 0.45;
                strict_l2_cfg.claim_r_nm = 5.4;
                let n_cand = cand_boxes.len();
                for (ci, (roi_orig, roi_dims)) in cand_boxes.into_iter().enumerate() {
                    progress("多尺度细丝检测：L2 (bin1) 稀疏候选块", ci + 1, n_cand.max(1));
                    let mut roi_vol = stack.target_source.read_box_xyz(roi_orig, roi_dims)?;
                    roi_vol.par_iter_mut().for_each(|v| {
                        *v = if v.is_finite() { sign * (*v - t_med) * inv_sd } else { 0.0 };
                    });
                    let roi_excl = slice_excl_box(roi_orig, roi_dims);
                    let roi_origin_nm = [
                        origin_nm[0] + roi_orig[0] as f32 * apix_nm[0],
                        origin_nm[1] + roi_orig[1] as f32 * apix_nm[1],
                        origin_nm[2] + roi_orig[2] as f32 * apix_nm[2],
                    ];
                    if let Some(mut ev_c) = build_bin1_fine_evidence_roi(
                        &roi_vol,
                        roi_dims,
                        apix_a,
                        &roi_excl,
                        bin1_profile.as_ref(),
                    ) {
                        drop(roi_vol);
                        drop(roi_excl);
                        // Mask existing L1 tracks (4.5 nm tube) out of `ev_c.excl` (`C8`: never re-trace L1 tracks!)
                        let [ex, ey, ez] = ev_c.dims;
                        let sep_r = 4.5f32;
                        let sep_r2 = sep_r * sep_r;
                        let rx = (sep_r / ev_c.apix_nm[0]).ceil() as isize;
                        let ry = (sep_r / ev_c.apix_nm[1]).ceil() as isize;
                        let rz = (sep_r / ev_c.apix_nm[2]).ceil() as isize;
                        for tr in &detected_tracks {
                            if tr.kind != TrackKind::SingleFilament { continue; }
                            for &p_nm in &tr.points_nm {
                                let v = nm_to_vox(p_nm, ev_c.apix_nm, roi_origin_nm);
                                let (cx, cy, cz) = (v[0].round() as isize, v[1].round() as isize, v[2].round() as isize);
                                if cx + rx < 0 || cx - rx >= ex as isize || cy + ry < 0 || cy - ry >= ey as isize || cz + rz < 0 || cz - rz >= ez as isize {
                                    continue;
                                }
                                for dz in -rz..=rz {
                                    let zz = cz + dz;
                                    if zz < 0 || zz >= ez as isize { continue; }
                                    let dz_nm = (zz as f32 - v[2]) * ev_c.apix_nm[2];
                                    for dy in -ry..=ry {
                                        let yy = cy + dy;
                                        if yy < 0 || yy >= ey as isize { continue; }
                                        let dy_nm = (yy as f32 - v[1]) * ev_c.apix_nm[1];
                                        for dx in -rx..=rx {
                                            let xx = cx + dx;
                                            if xx < 0 || xx >= ex as isize { continue; }
                                            let dx_nm = (xx as f32 - v[0]) * ev_c.apix_nm[0];
                                            if dx_nm * dx_nm + dy_nm * dy_nm + dz_nm * dz_nm <= sep_r2 {
                                                ev_c.excl[(zz as usize * ey + yy as usize) * ex + xx as usize] = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        let (_mc, unguided) = trace_filament_polylines(&ev_c, &strict_l2_cfg);
                        for mut u in unguided {
                            u.id = next_l2_id;
                            next_l2_id += 1;
                            l2_new_tracks.push(to_detected(
                                &u,
                                ev_c.apix_nm,
                                roi_origin_nm,
                                TrackKind::SingleFilament,
                                ScaleOrigin::FineResidual,
                                1,
                                "target",
                                "unguided",
                            ));
                        }
                    }
                }
            }

            // World-coordinate 5 nm dedup across overlapping L2 sub-boxes (`A-Day1 #3`)
            // AND strict dedup against existing (possibly refined) L1 tracks (`C8` / Party A M-A6 + Codex M5)!
            let deduped_l2 = dedup_fine_tracks_world_nm(l2_new_tracks, 5.0);
            let mut deduped = filter_tracks_against_existing_world_nm(deduped_l2, &detected_tracks, 4.5);
            let mut next_clean_id = detected_tracks.iter().map(|t| t.id).max().unwrap_or(0) + 1;
            for tr in &mut deduped {
                tr.id = next_clean_id;
                next_clean_id += 1;
            }
            detected_tracks.extend(deduped);
        }

        // 5. Exact 4 nm arc-length `ParentCoverageLedger`
        if !coarse_trunks.is_empty() {
            let next_ub_id = detected_tracks.iter().map(|t| t.id).max().unwrap_or(0) + 1;
            let (intervals, child_map, unresolved) = reconcile_parent_child_coverage(
                &coarse_trunks,
                &detected_tracks,
                coarse_apix_mean_nm,
                apix_nm,
                origin_nm,
                next_ub_id,
            );
            for dt in &mut detected_tracks {
                if let Some(&pid) = child_map.get(&dt.id) {
                    dt.parent_trunk_id = Some(pid);
                }
            }
            parent_coverage = intervals;
            detected_tracks.extend(unresolved);
        }
    } else {
        detected_tracks = clip_tracks_to_target_fov(detected_tracks, n, apix_nm, origin_nm, 28.0);
    }

    // 6. Pillar 1 gap bridging on `ev_l1.verify_filt` (or `bridge_verify_fallback` when tiled `C6`)
    //    + unified rasterization on target grid `n`
    let mut graph = if opts.bridge_mode == BridgeMode::Auto {
        let bcfg = BridgeConfig::for_class(opts.filament_class);
        if let Some(ref ev_l1) = ev_l1_opt {
            let ev_apix_a = [
                ev_l1.apix_nm[0] * 10.0,
                ev_l1.apix_nm[1] * 10.0,
                ev_l1.apix_nm[2] * 10.0,
            ];
            let mut g = link_filament_gaps(
                detected_tracks,
                coarse_trunks,
                parent_coverage,
                &ev_l1.verify_filt,
                &ev_l1.excl,
                ev_l1.dims,
                ev_apix_a,
                l1_affine.origin_a,
                EvidenceLineage::Canonical,
                opts.source_sha256.clone(),
                &bcfg,
            );
            g.dims = n;
            g.apix_a = apix_a;
            g.origin_a = stack.target_affine.origin_a;
            g
        } else if let Some((ref vf, ref ex, vdims, vapix_nm, vorig_a)) = bridge_verify_fallback {
            let v_apix_a = [vapix_nm[0] * 10.0, vapix_nm[1] * 10.0, vapix_nm[2] * 10.0];
            let mut g = link_filament_gaps(
                detected_tracks,
                coarse_trunks,
                parent_coverage,
                vf,
                ex,
                vdims,
                v_apix_a,
                vorig_a,
                EvidenceLineage::Canonical,
                opts.source_sha256.clone(),
                &bcfg,
            );
            g.dims = n;
            g.apix_a = apix_a;
            g.origin_a = stack.target_affine.origin_a;
            g
        } else {
            FilamentGraph {
                schema_version: 2,
                lineage: EvidenceLineage::Canonical,
                source_sha256: opts.source_sha256.clone(),
                dims: n,
                apix_a,
                origin_a: stack.target_affine.origin_a,
                tracks: detected_tracks,
                coarse_trunks,
                parent_coverage,
                bridges: Vec::new(),
                junctions: Vec::new(),
                merged_chains: Vec::new(),
            }
        }
    } else {
        FilamentGraph {
            schema_version: 2,
            lineage: EvidenceLineage::Canonical,
            source_sha256: opts.source_sha256.clone(),
            dims: n,
            apix_a,
            origin_a: stack.target_affine.origin_a,
            tracks: detected_tracks,
            coarse_trunks,
            parent_coverage,
            bridges: Vec::new(),
            junctions: Vec::new(),
            merged_chains: Vec::new(),
        }
    };
    drop(ev_l1_opt);
    drop(bridge_verify_fallback);
    graph.dims = n;
    graph.apix_a = apix_a;
    graph.origin_a = stack.target_affine.origin_a;
    graph.tracks = clip_tracks_to_target_fov(graph.tracks, n, apix_nm, origin_nm, 28.0);
    graph.coarse_trunks = clip_tracks_to_target_fov(graph.coarse_trunks, n, apix_nm, origin_nm, 35.0);

    let mut mask_full = rasterize_filament_graph(&graph, None, cfg.paint_r_nm, RasterProv::AllVerified);
    let mt_ref = mt_mask_opt.as_deref();
    for i in 0..mask_full.len() {
        if verified_exclude_mask[i] || mt_ref.is_some_and(|m| m[i]) {
            mask_full[i] = false;
        }
    }
    let legacy_tracks: Vec<ThinFilamentTrack> = graph
        .tracks
        .iter()
        .filter(|t| t.kind == TrackKind::SingleFilament)
        .map(|t| ThinFilamentTrack {
            id: t.id,
            points_vox: t.points_vox.clone(),
            length_nm: t.length_nm,
            mean_score: t.mean_score,
            verified_z: t.verified_z,
        })
        .collect();
    let thin_comps = legacy_tracks.len();
    Ok((
        RodResult {
            microtubules_mask: mt_mask_opt.unwrap_or_else(|| vec![false; total]),
            microtubules_count: mt_count,
            microtubules_lengths_nm: mt_lengths,
            lumen_checked,
            tube_bundles_mask: tb_mask_opt.unwrap_or_else(|| vec![false; total]),
            tube_bundles_count: tb_count,
            thin_filaments_mask: mask_full,
            thin_filaments_components: thin_comps,
            thin_polylines: legacy_tracks,
            thin_is_bundle: false,
            thin_detector: "classical-v5-multiscale".into(),
            thin_graph: Some(graph),
        },
        dropped_trunks,
        coarse_demoted,
    ))
}

#[cfg(test)]
fn detect_thin_filaments_classical_for_test(
    pos_std_vol: &[f32],
    n: [usize; 3],
    apix_a: [f32; 3],
    exclude_mask: &[bool],
    mt_mask: &[bool],
) -> (Vec<bool>, Vec<ThinFilamentTrack>) {
    let mean_px = (apix_a[0] + apix_a[1] + apix_a[2]) / 3.0;
    let Some(ev) = build_classical_v5_evidence(pos_std_vol, n, apix_a, exclude_mask, mt_mask, false) else {
        return (vec![false; n[0] * n[1] * n[2]], Vec::new());
    };
    let (mask_w, tracks) = trace_filament_polylines(&ev, &TraceConfig::for_spacing(mean_px < 11.5));
    let mask_full = if ev.dims == n { mask_w } else { upsample_mask(&mask_w, ev.dims, n) };
    (mask_full, tracks)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 33) as f32) / (u32::MAX as f32) - 0.5
    }

    #[test]
    fn detects_actin_filament_and_rejects_noise_and_z_streak() {
        let n = [96, 96, 48];
        let apix = [14.0, 14.0, 14.0]; // 1.4 nm/px -> 134 nm FOV
        let len = n[0] * n[1] * n[2];
        let excl = vec![false; len];
        let mt = vec![false; len];

        // 1. Pure noise -> 0 false positives
        let mut st = 42u64;
        let mut noise = vec![0f32; len];
        for v in &mut noise {
            *v = (lcg(&mut st) + lcg(&mut st) + lcg(&mut st)) * 1.4;
        }
        let (mask_n, tracks_n) = detect_thin_filaments_classical_for_test(&noise, n, apix, &excl, &mt);
        assert_eq!(tracks_n.len(), 0, "pure noise should yield 0 actin tracks");
        assert!(!mask_n.iter().any(|&b| b));

        // 2. Vertical Z-aligned missing-wedge streak -> 0 false positives
        let mut z_vol = noise.clone();
        for z in 4..44 {
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let y = (48 + dy) as usize;
                    let x = (48 + dx) as usize;
                    z_vol[(z * n[1] + y) * n[0] + x] += 3.0;
                }
            }
        }
        let (_mask_z, tracks_z) = detect_thin_filaments_classical_for_test(&z_vol, n, apix, &excl, &mt);
        assert_eq!(tracks_z.len(), 0, "Z-beam streak should be rejected");

        // 3. 25 nm ribosome bead chain (spacing 26 nm along X) -> 0 false positives!
        let mut beads = noise.clone();
        for &bx in &[18.0f32, 36.5, 55.0, 73.5] {
            for z in 18..30 {
                for y in 42..54 {
                    for x in 0..n[0] {
                        let dx = (x as f32 - bx) * 1.4;
                        let dy = (y as f32 - 48.0) * 1.4;
                        let dz = (z as f32 - 24.0) * 1.4;
                        let r2 = dx * dx + dy * dy + dz * dz;
                        if r2 <= 100.0 {
                            beads[(z * n[1] + y) * n[0] + x] += 3.2 * (-r2 / (2.0 * 4.0 * 4.0)).exp();
                        }
                    }
                }
            }
        }
        let (_mask_b, tracks_b) = detect_thin_filaments_classical_for_test(&beads, n, apix, &excl, &mt);
        assert_eq!(tracks_b.len(), 0, "25 nm ribosome bead chain should be rejected");

        // 4. Synthetic tilted 7 nm actin filament (105 nm long, 15° in XY, 10° in Z) -> detected!
        let mut act = noise;
        for t_step in -38..=38 {
            let t = t_step as f32;
            let cx = 48.0 + t * 0.94;
            let cy = 48.0 + t * 0.28;
            let cz = 24.0 + t * 0.16;
            for dz in -2isize..=2 {
                for dy in -2isize..=2 {
                    for dx in -2isize..=2 {
                        let x = (cx.round() as isize + dx).clamp(0, n[0] as isize - 1) as usize;
                        let y = (cy.round() as isize + dy).clamp(0, n[1] as isize - 1) as usize;
                        let z = (cz.round() as isize + dz).clamp(0, n[2] as isize - 1) as usize;
                        let r2 = (x as f32 - cx).powi(2)
                            + (y as f32 - cy).powi(2)
                            + (z as f32 - cz).powi(2);
                        let g = (-r2 / (2.0 * 1.8 * 1.8)).exp();
                        act[(z * n[1] + y) * n[0] + x] += 2.8 * g;
                    }
                }
            }
        }
        let (mask_a, tracks_a) = detect_thin_filaments_classical_for_test(&act, n, apix, &excl, &mt);
        assert!(!tracks_a.is_empty(), "expected synthetic 7 nm actin filament to be detected");
        assert!(mask_a[(24 * n[1] + 48) * n[0] + 48], "filament center should be segmented");
    }

    #[test]
    fn resolves_tightly_packed_10nm_parallel_actin_bundle_without_merging() {
        // Fine 9.5 Å/px volume containing THREE parallel 7 nm actin strands spaced 10.5 nm apart!
        let n = [128, 96, 40];
        let apix = [9.5, 9.5, 9.5]; // 0.95 nm/px
        let len = n[0] * n[1] * n[2];
        let excl = vec![false; len];
        let mt = vec![false; len];
        let mut st = 1337u64;
        let mut vol = vec![0f32; len];
        for v in &mut vol {
            *v = (lcg(&mut st) + lcg(&mut st) + lcg(&mut st)) * 0.8;
        }
        // Three parallel horizontal strands at y = 37, 48, 59 (11 px * 0.95 nm = 10.45 nm pitch!)
        for &cy in &[37.0f32, 48.0, 59.0] {
            for x in 14..114 {
                for dz in -3isize..=3 {
                    for dy in -3isize..=3 {
                        let y = (cy.round() as isize + dy).clamp(0, n[1] as isize - 1) as usize;
                        let z = (20 + dz).clamp(0, n[2] as isize - 1) as usize;
                        let r2_nm = ((y as f32 - cy) * 0.95).powi(2) + ((z as f32 - 20.0) * 0.95).powi(2);
                        vol[(z * n[1] + y) * n[0] + x] += 3.0 * (-r2_nm / (2.0 * 2.2 * 2.2)).exp();
                    }
                }
            }
        }
        let (mask, tracks) = detect_thin_filaments_classical_for_test(&vol, n, apix, &excl, &mt);
        assert!(tracks.len() >= 3, "expected all 3 parallel 10.5 nm F-actin strands traced distinctly, got {}", tracks.len());
        for &y in &[37usize, 48, 59] {
            assert!(mask[(20 * n[1] + y) * n[0] + 64], "strand center y={y} must be detected!");
        }
        // Midpoints between strands (y=42, y=53) must stay SEPARATED (zero bundle slab merging!)
        assert!(!mask[(20 * n[1] + 42) * n[0] + 64], "gap y=42 between parallel strands must stay open!");
        assert!(!mask[(20 * n[1] + 53) * n[0] + 64], "gap y=53 between parallel strands must stay open!");
    }

    #[test]
    fn autocov_bartlett_taper_is_psd_and_matches_physical_lag() {
        // Reproduces gpt-6.3-astra C2 counterexample: 64^3 PSD supported solely at ±(2, 0, 0).
        // Cosine flat-top taper yielded negative variance (-0.05379); Bartlett taper guarantees Var >= 0!
        let blk_dims = [64usize, 64, 64];
        let mut psd = vec![0.0f32; 64 * 64 * 64];
        psd[2] = 1.0;
        psd[62] = 1.0;
        let apix_nm = [1.15f32; 3];
        let ac = AutoCovField::from_psd(&psd, blk_dims, apix_nm);
        let l_nm = 64.0f32;
        let dt = l_nm / 16.0;
        let tap_s_nm: [f32; 16] = std::array::from_fn(|k| -0.5 * l_nm + (k as f32 + 0.5) * dt);
        let x_offs: [[isize; 3]; 16] =
            std::array::from_fn(|k| [(tap_s_nm[k] / apix_nm[0]).round() as isize, 0, 0]);
        let mut var = 0.0f64;
        for i in 0..16 {
            for j in 0..16 {
                var += ac.at_vox_delta(x_offs[i][0] - x_offs[j][0], 0, 0) as f64;
            }
        }
        let var_mean = var / 256.0;
        assert!(
            var_mean > 0.01 && var_mean.is_finite(),
            "Bartlett-tapered autocovariance MUST be positive semidefinite on ±(2,0,0) PSD, got {var_mean}"
        );
        // Verify physical-lag invariance when tap grid spacing differs from autocov grid spacing (`C2/C11`)
        let fine_apix = [0.726f32; 3];
        let x_offs_fine: [[isize; 3]; 16] =
            std::array::from_fn(|k| [(tap_s_nm[k] / fine_apix[0]).round() as isize, 0, 0]);
        let sd_same = analytical_dir_sds(&ac, &[x_offs], apix_nm)[0];
        let sd_diff = analytical_dir_sds(&ac, &[x_offs_fine], fine_apix)[0];
        assert!(
            (sd_same - sd_diff).abs() < 0.05,
            "Physical lag SD must agree across grid spacings: same={sd_same:.4} vs diff={sd_diff:.4}"
        );
    }
}
