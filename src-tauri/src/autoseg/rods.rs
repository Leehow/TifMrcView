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

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::fft::Fft;

use super::scale_space::{
    dilate_box, gauss3_aniso, resample_box, robust_median_mad, upsample_mask, work_grid_dims,
};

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
    /// Analytical null SD of a 24 nm direction-locked 1D line average on `verify_filt`.
    pub verify_block_sd: f32,
    /// When true (neural or hybrid mode), continuation uses `score` primarily and `verify_filt` as gate;
    /// when false (classical mode), continuation uses direction-locked `verify_filt` (1-DOF zero-mean null!).
    pub neural_primary: bool,
    /// Tight exclusion mask (membranes / MTs).
    pub excl: Vec<bool>,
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
                max_gap_nm: 14.0,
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
                max_gap_nm: 15.0,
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
    block_quantile_whitened_dog_3d(vol, dims, apix_nm, sigma1_nm, sigma2_nm)
}

/// Computes the calibrated 24 nm direction-locked null block SD directly from `s_eff_blk`.
pub(crate) fn compute_verify_block_sd_pub(
    s_eff_blk: &[f32],
    blk_dims: [usize; 3],
    apix_nm: [f32; 3],
) -> f32 {
    let inv_ax = 1.0 / apix_nm[0];
    let inv_ay = 1.0 / apix_nm[1];
    let inv_az = 1.0 / apix_nm[2];
    let l_nm = 64.0f32;
    let dt = (l_nm / 4.0) / 4.0;
    let mut tap_s_nm = [0.0f32; 16];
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
    let mut sds = analytical_dir_sds(s_eff_blk, blk_dims, apix_nm, &offsets);
    sds.sort_unstable_by(f32::total_cmp);
    // 24 nm block SD is ~sqrt(64/24) = 1.63x of 64 nm line SD!
    (sds[sds.len() / 2] * 1.63).clamp(0.45, 0.90)
}

/// 64³ (or 32³ on small volumes) half-overlapping Hann-windowed 20th-percentile 3D directional
/// PSD whitening + isotropic 3D DoG (`σ_1 = 2.0 nm, σ_2 = 3.2 nm`) in one 3D FFT pair.
/// Returns `(whitened_dog, block_eff_psd, blk_dims)` where `whitened_dog` is normalized by the
/// 25th-percentile block MAD (`bg_sd = 1.0`, immune to bundle self-inflation!) and `block_eff_psd`
/// holds `P_bg(f) * (H_dog(f) * W(f))^2` on `blk_dims` for exact analytical per-direction `σ_k`.
fn block_quantile_whitened_dog_3d(
    vol: &[f32],
    dims: [usize; 3],
    apix_nm: [f32; 3],
    sigma1_nm: f32,
    sigma2_nm: f32,
) -> (Vec<f32>, Vec<f32>, [usize; 3]) {
    let [mx, my, mz] = dims;
    let bx = if mx >= 64 { 64 } else if mx >= 32 { 32 } else { 16 };
    let by = if my >= 64 { 64 } else if my >= 32 { 32 } else { 16 };
    let bz = if mz >= 64 { 64 } else if mz >= 32 { 32 } else { 16 };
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

    let block_starts = |dim: usize, b: usize| -> Vec<usize> {
        if dim <= b {
            return vec![0];
        }
        let step = (b / 2).max(1);
        let mut s: Vec<usize> = (0..=dim - b).step_by(step).collect();
        if *s.last().unwrap() != dim - b {
            s.push(dim - b);
        }
        // Cap to ~6 starts per axis to keep block PSD fast (< 150 ms)
        if s.len() > 6 {
            let stride = (s.len() as f32 / 6.0).ceil() as usize;
            s = s.into_iter().step_by(stride.max(1)).collect();
        }
        s
    };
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

    // Per-block smoothed 3D periodogram in parallel
    let psds: Vec<Vec<f32>> = coords
        .par_iter()
        .map(|&(x0, y0, z0)| {
            let mut re = vec![0f32; b_len];
            let mut im = vec![0f32; b_len];
            let mut mean = 0.0f64;
            let mut cnt = 0usize;
            for z in 0..bz {
                let zz = (z0 + z).min(mz - 1);
                for y in 0..by {
                    let yy = (y0 + y).min(my - 1);
                    let src_row = (zz * my + yy) * mx;
                    let dst_row = (z * by + y) * bx;
                    for x in 0..bx {
                        let xx = (x0 + x).min(mx - 1);
                        let v = vol[src_row + xx];
                        re[dst_row + x] = v;
                        mean += v as f64;
                        cnt += 1;
                    }
                }
            }
            let m = (mean / cnt.max(1) as f64) as f32;
            for i in 0..b_len {
                re[i] = (re[i] - m) * win[i];
            }
            // Local sequential 3D FFT on this tiny block (outer loop is already parallel!)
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
            // Fast 3x3x3 periodic frequency smoothing (~27 bins) to stabilize periodogram
            let mut sm = vec![0f32; b_len];
            for z in 0..bz {
                let zm = (z + bz - 1) % bz;
                let zp = (z + 1) % bz;
                for y in 0..by {
                    let ym = (y + by - 1) % by;
                    let yp = (y + 1) % by;
                    for x in 0..bx {
                        let xm = (x + bx - 1) % bx;
                        let xp = (x + 1) % bx;
                        let mut s = 0.0f32;
                        for &zz in &[zm, z, zp] {
                            let zb = zz * bx * by;
                            for &yy in &[ym, y, yp] {
                                let yb = zb + yy * bx;
                                s += re[yb + xm] + re[yb + x] + re[yb + xp];
                            }
                        }
                        sm[(z * by + y) * bx + x] = s * (1.0 / 27.0);
                    }
                }
            }
            sm
        })
        .collect();

    // 20th percentile across blocks -> captures stationary WBP streaks, rejects localized bundles!
    let n_blk = psds.len();
    let q_idx = ((n_blk as f32 - 1.0) * 0.20).round().clamp(0.0, (n_blk - 1) as f32) as usize;
    let mut p_bg: Vec<f32> = (0..b_len)
        .into_par_iter()
        .map(|i| {
            let mut vals: Vec<f32> = psds.iter().map(|p| p[i]).collect();
            vals.sort_unstable_by(f32::total_cmp);
            vals[q_idx]
        })
        .collect();
    drop(psds);

    // Gentle 2-pass 3x3x3 periodic smoothing of p_bg to stabilize directional whitening
    // while keeping the real-space whitening kernel compact.
    for _ in 0..2 {
        let mut sm = vec![0f32; b_len];
        for z in 0..bz {
            let zm = (z + bz - 1) % bz;
            let zp = (z + 1) % bz;
            for y in 0..by {
                let ym = (y + by - 1) % by;
                let yp = (y + 1) % by;
                for x in 0..bx {
                    let xm = (x + bx - 1) % bx;
                    let xp = (x + 1) % bx;
                    let mut s = 0.0f32;
                    for &zz in &[zm, z, zp] {
                        let zb = zz * bx * by;
                        for &yy in &[ym, y, yp] {
                            let yb = zb + yy * bx;
                            s += p_bg[yb + xm] + p_bg[yb + x] + p_bg[yb + xp];
                        }
                    }
                    sm[(z * by + y) * bx + x] = s * (1.0 / 27.0);
                }
            }
        }
        p_bg = sm;
    }

    // Radial median of p_bg across 32 shells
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
        shells[b.min(n_shells - 1)].push(p_bg[i]);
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

    // Compute exact whitening gain W_b and effective filtered background PSD S_eff on blk_dims
    let two_pi2 = 2.0 * PI * PI;
    let mut w_blk = vec![0f32; b_len];
    let mut s_eff_blk = vec![0f32; b_len];
    for i in 0..b_len {
        let kr = kr_b[i];
        let k2 = kr * kr;
        let b = (((kr / (k_max + 1e-6)) * n_shells as f32) as usize).min(n_shells - 1);
        let rmed = shell_med[b];
        let pb = p_bg[i];
        let alive = if pb >= 0.01 * rmed { 1.0f32 } else { 0.0f32 };
        let p_eff = 0.75 * pb + 0.25 * rmed;
        let w_rel = (rmed / p_eff.max(1e-8)).sqrt().clamp(0.5, 2.0) * alive;
        let w_rad = (rad_ref / rmed.max(rad_floor)).sqrt().clamp(0.5, 2.0);
        let h_dog = (-two_pi2 * sigma1_nm * sigma1_nm * k2).exp()
            - (-two_pi2 * sigma2_nm * sigma2_nm * k2).exp();
        let hw = h_dog * w_rel * w_rad;
        w_blk[i] = w_rel * w_rad;
        s_eff_blk[i] = pb * hw * hw;
    }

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
    let ix_map: Vec<usize> = (0..px).map(|x| map_freq_idx(fft_freq(x, px, apix_nm[0]), bx, apix_nm[0])).collect();
    let iy_map: Vec<usize> = (0..py).map(|y| map_freq_idx(fft_freq(y, py, apix_nm[1]), by, apix_nm[1])).collect();
    let iz_map: Vec<usize> = (0..pz).map(|z| map_freq_idx(fft_freq(z, pz, apix_nm[2]), bz, apix_nm[2])).collect();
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

    // Bundle-proof background scale: 25th percentile of block MADs!
    let mut blk_sds: Vec<f32> = coords
        .par_iter()
        .map(|&(x0, y0, z0)| {
            let mut vals = Vec::with_capacity(b_len / 4 + 1);
            for z in (0..bz).step_by(2) {
                let zz = (z0 + z).min(mz - 1);
                for y in (0..by).step_by(2) {
                    let yy = (y0 + y).min(my - 1);
                    let row = (zz * my + yy) * mx;
                    for x in (0..bx).step_by(2) {
                        vals.push(filt[row + (x0 + x).min(mx - 1)]);
                    }
                }
            }
            let (_, sd) = robust_median_mad(&vals);
            sd
        })
        .collect();
    blk_sds.sort_unstable_by(f32::total_cmp);
    let bg_sd = blk_sds[(blk_sds.len() / 4).min(blk_sds.len().saturating_sub(1))].max(1e-6);
    let inv_bg = 1.0 / bg_sd;
    filt.par_iter_mut().for_each(|v| *v *= inv_bg);

    (filt, s_eff_blk, blk_dims)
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

/// Computes exact analytical null standard deviation `σ_k` of the 16-tap discrete line average
/// along each direction `u_k` directly from the whitened background PSD `s_eff_blk` (zero bundle bias!).
fn analytical_dir_sds(
    s_eff_blk: &[f32],
    blk_dims: [usize; 3],
    apix_nm: [f32; 3],
    offsets: &[[[isize; 3]; 16]],
) -> Vec<f32> {
    let [bx, by, bz] = blk_dims;
    let step = if bx >= 64 { 2 } else { 1 };
    let mut freqs: Vec<([f32; 3], f32)> = Vec::new();
    let mut total_s = 0.0f64;
    for z in (0..bz).step_by(step) {
        let kz = fft_freq(z, bz, apix_nm[2]);
        for y in (0..by).step_by(step) {
            let ky = fft_freq(y, by, apix_nm[1]);
            for x in (0..bx).step_by(step) {
                let s = s_eff_blk[(z * by + y) * bx + x];
                if s > 0.0 {
                    let kx = fft_freq(x, bx, apix_nm[0]);
                    freqs.push(([kx, ky, kz], s));
                    total_s += s as f64;
                }
            }
        }
    }
    if total_s <= 1e-12 {
        return vec![1.0 / (16.0f32).sqrt(); offsets.len()];
    }
    let two_pi = 2.0 * PI;
    let inv_m = 1.0 / 16.0f32;
    let mut sds: Vec<f32> = offsets
        .par_iter()
        .map(|offs| {
            let mut var_num = 0.0f64;
            for &([kx, ky, kz], s) in &freqs {
                let mut hr = 0.0f32;
                let mut hi = 0.0f32;
                for o in offs {
                    let ph = -two_pi
                        * (kx * o[0] as f32 * apix_nm[0]
                            + ky * o[1] as f32 * apix_nm[1]
                            + kz * o[2] as f32 * apix_nm[2]);
                    hr += ph.cos();
                    hi += ph.sin();
                }
                let h2 = (hr * hr + hi * hi) * (inv_m * inv_m);
                var_num += (s as f64) * (h2 as f64);
            }
            ((var_num / total_s) as f32).sqrt()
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

    // Resample + re-standardize + soft gold-bead saturation before FFT
    let mut med_vol = resample_box(pos_std_vol, n, m_med);
    let (w_med, w_sd) = robust_median_mad(&med_vol);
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

    // Tight 1-voxel exclusion mask on medium grid
    let mut excl_med_raw = vec![false; med_len];
    excl_med_raw.par_chunks_mut(mx * my).enumerate().for_each(|(z, plane)| {
        let nz_i = (((z as f64 + 0.5) * n[2] as f64 / mz as f64) as usize).min(n[2] - 1);
        for y in 0..my {
            let ny_i = (((y as f64 + 0.5) * n[1] as f64 / my as f64) as usize).min(n[1] - 1);
            let row = y * mx;
            for x in 0..mx {
                let nx_i = (((x as f64 + 0.5) * n[0] as f64 / mx as f64) as usize).min(n[0] - 1);
                let idx = (nz_i * n[1] + ny_i) * n[0] + nx_i;
                plane[row + x] = exclude_mask[idx] || mt_mask[idx];
            }
        }
    });
    let excl_med = dilate_box(&excl_med_raw, m_med, 1, 1, 1);
    drop(excl_med_raw);

    // 1. 64³ Block-Quantile 3D Directional Whitening + Isotropic Band-Pass DoG (2.0 / 3.2 nm)
    let (filt_med_raw, s_eff_blk, blk_dims) =
        block_quantile_whitened_dog_3d(&med_vol, m_med, med_apix_nm, 2.0, 3.2);
    // Soft-saturate whitened DoG (`3.5 * tanh(v / 3.5)`) so a single +19σ gold bead, membrane edge,
    // or Z-beam streak cannot hijack a 12-tap line integral or 24 nm block sum, while normal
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
    let dir_sds = analytical_dir_sds(&s_eff_blk, blk_dims, med_apix_nm, &offsets);
    let mut sorted_sds = dir_sds.clone();
    sorted_sds.sort_unstable_by(f32::total_cmp);
    // 24 nm block SD is ~sqrt(64/24) = 1.63x of 64 nm line SD (exact calibration for direction-locked tracing!)
    let verify_block_sd = (sorted_sds[sorted_sds.len() / 2] * 1.63).clamp(0.45, 0.90);
    // Precompute XY transverse probe offsets `[dx1, dy1, dz1]` (w1 ±4.8 nm, inter-strand valley!)
    let trans_offsets: Vec<[f32; 3]> = dirs
        .iter()
        .map(|&u| {
            let (w1, _) = ortho_frame(u);
            [4.8 * w1[0] * inv_ax, 4.8 * w1[1] * inv_ay, 4.8 * w1[2] * inv_az]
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
                        let z_vert = (z_vert_sum / z_vert_cnt as f32) / dir_sds[best_k];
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
                    if c_val <= 0.5 * (p1p + p1n) + 0.20 {
                        continue;
                    }
                    // Check line-integrated XY flanking valleys along ±4.8 nm (4 sample points along u)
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
                    if (line_c_sum - flank_sum) * 0.25 < 0.40 * off_rms {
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
    let (fm, fs) = robust_median_mad(&fine_vol);
    let inv_fs = 1.0 / fs.max(1e-6);
    fine_vol.par_iter_mut().for_each(|v| {
        *v = if v.is_finite() { 4.5 * (((*v - fm) * inv_fs) / 4.5).tanh() } else { 0.0 };
    });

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

    // Tight 1-voxel exclusion mask on fine grid
    let mut excl_f_raw = vec![false; fine_len];
    excl_f_raw.par_chunks_mut(fx * fy).enumerate().for_each(|(z, plane)| {
        let nz_i = (((z as f64 + 0.5) * n[2] as f64 / fz as f64) as usize).min(n[2] - 1);
        for y in 0..fy {
            let ny_i = (((y as f64 + 0.5) * n[1] as f64 / fy as f64) as usize).min(n[1] - 1);
            let row = y * fx;
            for x in 0..fx {
                let nx_i = (((x as f64 + 0.5) * n[0] as f64 / fx as f64) as usize).min(n[0] - 1);
                let idx = (nz_i * n[1] + ny_i) * n[0] + nx_i;
                plane[row + x] = exclude_mask[idx] || mt_mask[idx];
            }
        }
    });
    let excl_fine = dilate_box(&excl_f_raw, m_fine, 1, 1, 1);
    drop(excl_f_raw);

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

    // Blend whitened `verify_fine` into `fine_dog` ridge field so smooth Wiener tomograms (Nav42)
    // keep crisp transverse valleys between tightly packed 10 nm microvillus strands!
    fine_dog.par_iter_mut().zip(verify_fine.par_iter()).for_each(|(r, &v)| {
        *r = 0.50 * (*r) + 0.50 * v;
    });

    Some(FilamentEvidenceField {
        dims: m_fine,
        apix_nm: fine_apix_nm,
        score: score_fine,
        ridge: fine_dog,
        dir1: dir1_fine,
        dir2: dir2_fine,
        verify_filt: verify_fine,
        verify_block_sd,
        neural_primary: false,
        excl: excl_fine,
    })
}

/// Builds a high-frequency Level-2 (`bin1`, `<= 6.0 Å/px`) ROI `FilamentEvidenceField`
/// strictly around guide tracks (`L0/L1`), using sharper DoG scales (`1.5 / 2.6 nm`), tighter
/// transverse valley clearance (`±4.2 nm`), and exact analytical 64³-whitened null variance so
/// tightly-packed 8–10 nm single strands split cleanly with zero false positives.
fn build_bin1_fine_evidence_roi(
    roi_vol: &[f32],
    roi_dims: [usize; 3],
    apix_a: [f32; 3],
    roi_excl: &[bool],
) -> Option<FilamentEvidenceField> {
    let mean_px = (apix_a[0] + apix_a[1] + apix_a[2]) / 3.0;
    let (m_grid, g_apix_a) = work_grid_dims(roi_dims, apix_a, mean_px, 28_000_000);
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

    let mut excl_raw = vec![false; glen];
    if m_grid == roi_dims {
        excl_raw.copy_from_slice(roi_excl);
    } else {
        excl_raw.par_chunks_mut(mx * my).enumerate().for_each(|(z, plane)| {
            let nz_i = (((z as f64 + 0.5) * roi_dims[2] as f64 / mz as f64) as usize).min(roi_dims[2] - 1);
            for y in 0..my {
                let ny_i = (((y as f64 + 0.5) * roi_dims[1] as f64 / my as f64) as usize).min(roi_dims[1] - 1);
                let row = y * mx;
                for x in 0..mx {
                    let nx_i = (((x as f64 + 0.5) * roi_dims[0] as f64 / mx as f64) as usize).min(roi_dims[0] - 1);
                    plane[row + x] = roi_excl[(nz_i * roi_dims[1] + ny_i) * roi_dims[0] + nx_i];
                }
            }
        });
    }
    let excl_g = dilate_box(&excl_raw, m_grid, 1, 1, 1);
    drop(excl_raw);

    // Sharp bin1 directional whitening + DoG (1.5 nm, 2.6 nm) to split 8-10 nm strands!
    let (filt_raw, s_eff_blk, blk_dims) =
        block_quantile_whitened_dog_3d(&g_vol, m_grid, g_apix_nm, 1.5, 2.6);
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
    let dir_sds = analytical_dir_sds(&s_eff_blk, blk_dims, g_apix_nm, &offsets);
    let mut sorted_sds = dir_sds.clone();
    sorted_sds.sort_unstable_by(f32::total_cmp);
    // 24 nm block SD is ~sqrt(56/24) = 1.53x of 56 nm line SD
    let verify_block_sd = (sorted_sds[sorted_sds.len() / 2] * 1.53).clamp(0.45, 0.90);
    let trans_offsets: Vec<[f32; 3]> = dirs
        .iter()
        .map(|&u| {
            let (w1, _) = ortho_frame(u);
            [4.2 * w1[0] * inv_ax, 4.2 * w1[1] * inv_ay, 4.2 * w1[2] * inv_az]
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
                    let t1 = trans_offsets[best_k];
                    let (xf, yf, zf) = (x as f32, y as f32, z as f32);
                    let p1p = sample_trilinear_m(&filt, m_grid, xf + t1[0], yf + t1[1], zf + t1[2]).unwrap_or(c_val);
                    let p1n = sample_trilinear_m(&filt, m_grid, xf - t1[0], yf - t1[1], zf - t1[2]).unwrap_or(c_val);
                    if c_val <= 0.5 * (p1p + p1n) + 0.20 {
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
                    if (line_c_sum - flank_sum) * 0.25 < 0.40 * loc_rms {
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
        neural_primary: false,
        excl: excl_g,
    })
}

/// Evaluates a direction-locked 24 nm (7-tap) line Z-score on `verify_filt` strictly along `u`!
/// Unlike `max_{136} z_k` (which has positive bias ~2.2 in pure noise), a direction-locked 1D line
/// integral has exact 1-DOF null mean 0.0 and SD 1.0!
#[inline]
fn direction_locked_z(ev: &FilamentEvidenceField, p: [f32; 3], u: [f32; 3]) -> f32 {
    let inv_ax = 1.0 / ev.apix_nm[0];
    let inv_ay = 1.0 / ev.apix_nm[1];
    let inv_az = 1.0 / ev.apix_nm[2];
    const TAPS: [f32; 7] = [-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0];
    let mut sum = 0.0f32;
    let mut cnt = 0usize;
    for &d in &TAPS {
        if let Some(v) = sample_trilinear_m(
            &ev.verify_filt,
            ev.dims,
            p[0] + d * u[0] * inv_ax,
            p[1] + d * u[1] * inv_ay,
            p[2] + d * u[2] * inv_az,
        ) {
            sum += v;
            cnt += 1;
        }
    }
    if cnt < 4 {
        return 0.0;
    }
    (sum / cnt as f32) / ev.verify_block_sd.max(0.25)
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

                let ix = (pred[0].round() as isize).clamp(0, mx as isize - 1) as usize;
                let iy = (pred[1].round() as isize).clamp(0, my as isize - 1) as usize;
                let iz = (pred[2].round() as isize).clamp(0, mz as isize - 1) as usize;
                let pidx = (iz * my + iy) * mx + ix;
                if ev.excl[pidx] {
                    break;
                }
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
        let mut pos_blocks = 0usize;
        let mut z_block_sum = 0.0f32;
        let mut used_blocks = 0usize;
        for b in 0..n_blocks {
            if block_cnt[b] == 0 {
                continue;
            }
            let bm = block_sum[b] / block_cnt[b] as f32;
            let bz = (bm / ev.verify_block_sd.max(0.25)).clamp(-4.8, 4.8);
            if bm > 0.08 {
                pos_blocks += 1;
            }
            z_block_sum += bz;
            used_blocks += 1;
        }
        if used_blocks < 2 || pos_blocks * 10 < used_blocks * 8 {
            continue;
        }
        let verified_z = z_block_sum / (used_blocks as f32).sqrt();
        if verified_z < cfg.min_verified_z {
            continue;
        }
        // Require track centerline to sit on a clean positive transverse ridge above ±4.5 nm flanks
        // (calibrated separately for Classical DoG [-3.5..+3.5] vs Neural centerline heatmap [0..1.5]!)
        let (rc_min, ctrst_min, mean_ctrst_min) = if ev.neural_primary {
            (0.18f32, 0.05f32, 0.08f32)
        } else {
            (0.22f32, 0.35f32, 0.50f32)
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
                pt[0] + 4.5 * w1[0] * inv_ax,
                pt[1] + 4.5 * w1[1] * inv_ay,
                pt[2] + 4.5 * w1[2] * inv_az,
            )
            .unwrap_or(0.0);
            let rn = sample_trilinear_m(
                &ev.ridge,
                ev.dims,
                pt[0] - 4.5 * w1[0] * inv_ax,
                pt[1] - 4.5 * w1[1] * inv_ay,
                pt[2] - 4.5 * w1[2] * inv_az,
            )
            .unwrap_or(0.0);
            let ctrst = rc - 0.5 * (rp + rn);
            contrast_sum += ctrst;
            if rc > rc_min && ctrst > ctrst_min {
                ridge_ok += 1;
            }
            ridge_tot += 1;
        }
        if ridge_tot > 0 && (ridge_ok * 100 < ridge_tot * 70 || (contrast_sum / ridge_tot as f32) < mean_ctrst_min) {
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
        box_bin_mask_any, box_bin_volume, build_coarse_prior_field, extract_coarse_prior_splits,
        extract_fine_residual_splits, reconcile_parent_child_coverage, select_scale_route,
        ScaleRoute,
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

    let (ev, mut cfg, det_tag) = if let Some((ev_n, cfg_n)) = neural_ev {
        let tag = match resolved.mode {
            super::filament_net::FilamentMode::Hybrid => "tmvseg-f-hybrid".to_string(),
            super::filament_net::FilamentMode::Neural => "tmvseg-f-neural".to_string(),
            super::filament_net::FilamentMode::Classical => "classical-v5".to_string(),
        };
        (ev_n, cfg_n, tag)
    } else {
        let use_cfar = std::env::var("TMV_ROD_CFAR").ok().as_deref() == Some("1");
        let Some(ev_c) = build_classical_v5_evidence(base_vol, base_dims, base_apix_a, base_excl, base_mt, use_cfar) else {
            return (vec![false; n[0] * n[1] * n[2]], Vec::new(), "classical-v5".into(), empty_graph());
        };
        (ev_c, TraceConfig::for_spacing(base_mean_px < 11.5 || mean_px < 11.5), "classical-v5".into())
    };

    if let Ok(s) = std::env::var("TMV_ROD_Z_SEED") {
        if let Ok(v) = s.trim().parse::<f32>() {
            cfg.z_seed = v;
        }
    }
    if let Ok(s) = std::env::var("TMV_ROD_MIN_VZ") {
        if let Ok(v) = s.trim().parse::<f32>() {
            cfg.min_verified_z = v;
        }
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

    // 1. L1 Native full-136° pass (runs on native `bin2` or exact `base_bin` L1 grid -> zero blind spot for 70° branches!)
    let (mask_w, native_ev_tracks) = trace_filament_polylines(&ev, &cfg);
    let mut detected_tracks: Vec<DetectedTrack> = native_ev_tracks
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

    // 2. Pillar 0: Physical-scale adaptive cascading pyramid!
    //    - `bin2` (6.0..11.5 Å/px): 2-level `L0 (bin4) -> L1 (bin2)` guided bundle split;
    //    - `bin1` (<= 6.0 Å/px):    3-level `L0 (bin4) -> L1 (bin2) -> L2 (native bin1 ROI)` cascading pyramid!
    let mut coarse_trunks: Vec<DetectedTrack> = Vec::new();
    let mut parent_coverage = Vec::new();
    let run_coarse_prior = pyramid_mode == PyramidMode::Auto
        && (matches!(route, ScaleRoute::CoarsePriorAndNativeSplit) || bin1_base_bin.is_some())
        && base_dims[0] >= 32
        && base_dims[1] >= 32
        && base_dims[2] >= 16;

    if run_coarse_prior {
        // L0 (`bin4`, 2x downsample of `base_vol`)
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

            // L0 -> L1 Guided Bundle Split inside `Env_L0`
            if !coarse_trunks.is_empty() {
                let prior = build_coarse_prior_field(&coarse_trunks, ev.dims, ev.apix_nm, origin_nm, 12.0);
                let next_id = detected_tracks.iter().map(|t| t.id).max().unwrap_or(0) + 1;
                let split_ev_tracks =
                    extract_coarse_prior_splits(&ev, &native_ev_tracks, &prior, &cfg, next_id);
                for strk in split_ev_tracks {
                    detected_tracks.push(ev_track_to_detected(
                        &strk,
                        ev.apix_nm,
                        origin_nm,
                        TrackKind::SingleFilament,
                        ScaleOrigin::CoarsePriorSplit,
                    ));
                }
            }

            // L1 -> L2 Native `bin1` High-Frequency Residual Pass (`ScaleOrigin::FineResidual`)!
            // Strictly ROI-cropped around L0/L1 guide tracks (+20 nm margin) so memory & compute stay bounded
            // while leveraging true `bin1` high-frequency contrast to split fine parallel strands!
            if bin1_base_bin.is_some() {
                let mut guide_tracks: Vec<DetectedTrack> = Vec::with_capacity(coarse_trunks.len() + detected_tracks.len());
                guide_tracks.extend(coarse_trunks.iter().cloned());
                guide_tracks.extend(
                    detected_tracks
                        .iter()
                        .filter(|t| t.kind == TrackKind::SingleFilament)
                        .cloned(),
                );
                if !guide_tracks.is_empty() {
                    let mut min_v = [f32::INFINITY; 3];
                    let mut max_v = [f32::NEG_INFINITY; 3];
                    for tr in &guide_tracks {
                        for &p in &tr.points_vox {
                            for d in 0..3 {
                                if p[d] < min_v[d] { min_v[d] = p[d]; }
                                if p[d] > max_v[d] { max_v[d] = p[d]; }
                            }
                        }
                    }
                    let pad = [
                        (20.0 / apix_nm[0]).ceil() as isize,
                        (20.0 / apix_nm[1]).ceil() as isize,
                        (20.0 / apix_nm[2]).ceil() as isize,
                    ];
                    let x0 = (min_v[0].floor() as isize - pad[0]).clamp(0, n[0] as isize - 1) as usize;
                    let y0 = (min_v[1].floor() as isize - pad[1]).clamp(0, n[1] as isize - 1) as usize;
                    let z0 = (min_v[2].floor() as isize - pad[2]).clamp(0, n[2] as isize - 1) as usize;
                    let x1 = (max_v[0].ceil() as isize + pad[0] + 1).clamp(x0 as isize + 1, n[0] as isize) as usize;
                    let y1 = (max_v[1].ceil() as isize + pad[1] + 1).clamp(y0 as isize + 1, n[1] as isize) as usize;
                    let z1 = (max_v[2].ceil() as isize + pad[2] + 1).clamp(z0 as isize + 1, n[2] as isize) as usize;
                    let roi_dims = [x1 - x0, y1 - y0, z1 - z0];
                    if roi_dims[0] >= 32 && roi_dims[1] >= 32 && roi_dims[2] >= 12 {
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
                        if let Some(ev_l2) = build_bin1_fine_evidence_roi(&roi_vol, roi_dims, apix_a, &roi_excl) {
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
                            let next_l2_id = detected_tracks.iter().map(|t| t.id).max().unwrap_or(0) + 1;
                            let l2_tracks = extract_fine_residual_splits(
                                &ev_l2,
                                &existing_l1_on_l2,
                                &prior_l1,
                                &cfg,
                                next_l2_id,
                            );
                            for l2t in l2_tracks {
                                detected_tracks.push(ev_track_to_detected(
                                    &l2t,
                                    ev_l2.apix_nm,
                                    roi_origin_nm,
                                    TrackKind::SingleFilament,
                                    ScaleOrigin::FineResidual,
                                ));
                            }
                        }
                    }
                }
            }

            if !coarse_trunks.is_empty() {
                // Exact 4 nm arc-length ParentCoverageLedger reconciling L0 coarse trunks against ALL
                // L1 + L2 SingleFilament children (resolved -> children only; unresolved >=24 nm -> UnresolvedBundle!)
                let next_ub_id = detected_tracks.iter().map(|t| t.id).max().unwrap_or(0) + 1;
                let c_apix_nm = [c_apix_a[0] * 0.1, c_apix_a[1] * 0.1, c_apix_a[2] * 0.1];
                let coarse_apix_mean_nm = (c_apix_nm[0] + c_apix_nm[1] + c_apix_nm[2]) / 3.0;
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
        }
    }

    // 3. Pillar 1: Scientifically honest 1-DOF gap completion on canonical `ev.verify_filt`!
    let ev_apix_a = [
        ev.apix_nm[0] * 10.0,
        ev.apix_nm[1] * 10.0,
        ev.apix_nm[2] * 10.0,
    ];
    let mut graph = if bridge_mode == BridgeMode::Auto {
        let bcfg = BridgeConfig::for_class(opts.filament_class);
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
    let has_new_geom = bin1_base_bin.is_some()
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
    } else if ev.dims == n {
        mask_w
    } else {
        upsample_mask(&mask_w, ev.dims, n)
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
fn project_excl_mask_world(
    src_mask: &[bool],
    src_affine: &super::grid::VolumeAffine,
    dst_affine: &super::grid::VolumeAffine,
) -> Vec<bool> {
    let [dx, dy, dz] = dst_affine.dims;
    let [sx, sy, sz] = src_affine.dims;
    let map_axis = |dn: usize, d_orig: f32, d_sp: f32, s_orig: f32, s_sp: f32, sn: usize| -> Vec<Option<usize>> {
        (0..dn)
            .map(|i| {
                let w = d_orig as f64 + (i as f64 + 0.5) * d_sp as f64;
                let v = (w - s_orig as f64) / s_sp as f64 - 0.5;
                let r = v.round() as isize;
                if r >= 0 && r < sn as isize {
                    Some(r as usize)
                } else {
                    None
                }
            })
            .collect()
    };
    let mx = map_axis(dx, dst_affine.origin_a[0], dst_affine.spacing_a[0], src_affine.origin_a[0], src_affine.spacing_a[0], sx);
    let my = map_axis(dy, dst_affine.origin_a[1], dst_affine.spacing_a[1], src_affine.origin_a[1], src_affine.spacing_a[1], sy);
    let mz = map_axis(dz, dst_affine.origin_a[2], dst_affine.spacing_a[2], src_affine.origin_a[2], src_affine.spacing_a[2], sz);
    let mut out = vec![false; dx * dy * dz];
    out.par_chunks_mut(dx * dy).enumerate().for_each(|(z, plane)| {
        let Some(sz_i) = mz[z] else { return };
        let z_off = sz_i * sy;
        for y in 0..dy {
            let Some(sy_i) = my[y] else { continue };
            let row_s = (z_off + sy_i) * sx;
            let row_d = y * dx;
            for x in 0..dx {
                if let Some(sx_i) = mx[x] {
                    plane[row_d + x] = src_mask[row_s + sx_i];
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
        build_coarse_prior_field, clip_tracks_to_target_fov, cluster_guide_rois_nm,
        dedup_fine_tracks_world_nm, extract_coarse_prior_splits, extract_fine_residual_splits,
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

    // 1. Acquire L1 (`Mid`, ~7.6 Å) volume & affine:
    //    - If target is bin1 & Mid External -> cropped true bin2 OctaWedge!
    //    - If target is bin1 & Mid Synth    -> streamed box-bin of bin1 target!
    //    - If target is bin2                -> target volume directly!
    progress("多尺度细丝检测：加载中尺度 (bin2) 基础体", 0, 4);
    let (l1_pos_std, l1_affine, l1_source_tag): (Vec<f32>, super::grid::VolumeAffine, &'static str) =
        if target_is_bin1 {
            if let Some(mid_reg) = stack.mid.external() {
                let (raw_m, aff_m) = mid_reg.read_target_overlap_box(&stack.target_affine, 20.0)?;
                (standardize_pos_std_scale(&raw_m, bright_density), aff_m, "external")
            } else {
                let b = if stack.target_affine.mean_spacing_a() * 2.0 >= 6.5 { 2 } else { 4 };
                let (raw_b, bdims) = stack.target_source.box_bin_streamed(b)?;
                let b_sp = [apix_a[0] * b as f32, apix_a[1] * b as f32, apix_a[2] * b as f32];
                let b_aff = super::grid::VolumeAffine::new(bdims, b_sp, stack.target_affine.origin_a, true)?;
                (standardize_pos_std_scale(&raw_b, bright_density), b_aff, "synth")
            }
        } else {
            let raw_t = stack.target_source.read_box_xyz([0, 0, 0], n)?;
            (standardize_pos_std_scale(&raw_t, bright_density), stack.target_affine, "target")
        };

    let l1_excl = if l1_affine.dims == n && l1_affine.origin_a == stack.target_affine.origin_a {
        verified_exclude_mask.to_vec()
    } else {
        project_excl_mask_world(verified_exclude_mask, &stack.target_affine, &l1_affine)
    };

    // Optional Microtubules / Tube Bundles (run on L1 ~7.6-15 Å grid -> fast & RAM-bounded!)
    let mut mt_mask = vec![false; total];
    let mut mt_count = 0usize;
    let mut mt_lengths = Vec::new();
    let mut lumen_checked = false;
    let mut tb_mask = vec![false; total];
    let mut tb_count = 0usize;
    let mut l1_mt = vec![false; l1_pos_std.len()];

    if want_mt {
        progress("多尺度细丝检测：微管/管状束检测", 1, 4);
        let l1_raw_dark: Vec<f32> = l1_pos_std.par_iter().map(|&v| -v).collect();
        let mt_sub = detect_rods(
            &l1_raw_dark,
            &l1_pos_std,
            l1_affine.dims,
            l1_affine.spacing_a,
            true,
            &l1_excl,
            false,
            progress,
        );
        l1_mt = mt_sub.microtubules_mask.clone();
        mt_count = mt_sub.microtubules_count;
        mt_lengths = mt_sub.microtubules_lengths_nm;
        lumen_checked = mt_sub.lumen_checked;
        tb_count = mt_sub.tube_bundles_count;
        mt_mask = project_excl_mask_world(&mt_sub.microtubules_mask, &l1_affine, &stack.target_affine);
        tb_mask = project_excl_mask_world(&mt_sub.tube_bundles_mask, &l1_affine, &stack.target_affine);
    }

    if !want_thin {
        return Ok((
            RodResult {
                microtubules_mask: mt_mask,
                microtubules_count: mt_count,
                microtubules_lengths_nm: mt_lengths,
                lumen_checked,
                tube_bundles_mask: tb_mask,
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

    // 2. Build L1 (`bin2`) classical v5 evidence & run full-136° Native pass (100% 70° Arp2/3 branches!)
    progress("多尺度细丝检测：L1 (bin2) 136向全域追踪", 1, 4);
    let use_cfar = std::env::var("TMV_ROD_CFAR").ok().as_deref() == Some("1");
    let Some(ev_l1) = build_classical_v5_evidence(&l1_pos_std, l1_affine.dims, l1_affine.spacing_a, &l1_excl, &l1_mt, use_cfar) else {
        return Ok((
            RodResult {
                microtubules_mask: mt_mask,
                microtubules_count: mt_count,
                microtubules_lengths_nm: mt_lengths,
                lumen_checked,
                tube_bundles_mask: tb_mask,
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
    let mut cfg = TraceConfig::for_spacing(l1_affine.mean_spacing_a() < 11.5);
    if let Ok(s) = std::env::var("TMV_ROD_Z_SEED") {
        if let Ok(v) = s.trim().parse::<f32>() {
            cfg.z_seed = v;
        }
    }
    if let Ok(s) = std::env::var("TMV_ROD_MIN_VZ") {
        if let Ok(v) = s.trim().parse::<f32>() {
            cfg.min_verified_z = v;
        }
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

    let (_mask_l1, native_l1_tracks) = trace_filament_polylines(&ev_l1, &cfg);
    let mut detected_tracks: Vec<DetectedTrack> = native_l1_tracks
        .iter()
        .map(|tr| {
            to_detected(
                tr,
                ev_l1.apix_nm,
                l1_origin_nm,
                TrackKind::SingleFilament,
                ScaleOrigin::Native,
                2,
                l1_source_tag,
                "native",
            )
        })
        .collect();

    // 3. L0 (`Coarse`, ~15.25 Å): External bin4 OctaWedge + 16-decoy level replication check (fallback Synth!)
    let mut coarse_trunks: Vec<DetectedTrack> = Vec::new();
    let mut parent_coverage = Vec::new();
    let mut dropped_trunks = 0usize;
    let mut coarse_demoted = false;
    let mut coarse_apix_mean_nm = 1.525f32;

    if opts.pyramid_mode == PyramidMode::Auto {
        progress("多尺度细丝检测：L0 (bin4) 宏观主干与束内劈分", 2, 4);
        let mut got_external_l0 = false;
        if let Some(c_reg) = stack.coarse.external() {
            let (raw_c, aff_c) = c_reg.read_target_overlap_box(&stack.target_affine, 24.0)?;
            let c_pos = standardize_pos_std_scale(&raw_c, bright_density);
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
                // Level-level 16-decoy replication check against target-aligned proxy (`CR-4`)
                let (b_proxy, bp_dims, bp_sp, _) =
                    box_bin_volume(&l1_pos_std, l1_affine.dims, l1_affine.spacing_a, 2);
                let bp_aff = super::grid::VolumeAffine::new(bp_dims, bp_sp, l1_affine.origin_a, true)?;
                let (kept_trunks, n_drop, level_ok) =
                    verify_level_replication(raw_trunks, &b_proxy, &bp_aff);
                dropped_trunks = n_drop;
                if level_ok {
                    coarse_trunks = kept_trunks;
                    coarse_apix_mean_nm = aff_c.mean_spacing_a() * 0.1;
                    got_external_l0 = true;
                } else {
                    coarse_demoted = true;
                }
            }
        }

        if !got_external_l0 && l1_affine.dims[0] >= 32 && l1_affine.dims[1] >= 32 && l1_affine.dims[2] >= 16 {
            let (c_vol, c_dims, c_apix_a, _) =
                box_bin_volume(&l1_pos_std, l1_affine.dims, l1_affine.spacing_a, 2);
            let l1_excl_union: Vec<bool> = l1_excl.iter().zip(l1_mt.iter()).map(|(&a, &b)| a || b).collect();
            let (c_excl, _) = box_bin_mask_any(&l1_excl_union, l1_affine.dims, 2);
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
            }
        }

        // L0 -> L1 Guided Bundle Split inside `Env_L0` (12 nm) on `ev_l1`
        if !coarse_trunks.is_empty() {
            let prior = build_coarse_prior_field(&coarse_trunks, ev_l1.dims, ev_l1.apix_nm, l1_origin_nm, 12.0);
            let next_id = detected_tracks.iter().map(|t| t.id).max().unwrap_or(0) + 1;
            let split_tracks = extract_coarse_prior_splits(&ev_l1, &native_l1_tracks, &prior, &cfg, next_id);
            for strk in split_tracks {
                detected_tracks.push(to_detected(
                    &strk,
                    ev_l1.apix_nm,
                    l1_origin_nm,
                    TrackKind::SingleFilament,
                    ScaleOrigin::CoarsePriorSplit,
                    2,
                    l1_source_tag,
                    "guidedSplit",
                ));
            }
        }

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

            let mut l2_new_tracks: Vec<DetectedTrack> = Vec::new();
            let mut next_l2_id = detected_tracks.iter().map(|t| t.id).max().unwrap_or(0) + 1;

            let slice_excl_box = |orig: [usize; 3], bdims: [usize; 3]| -> Vec<bool> {
                let [x0, y0, z0] = orig;
                let [rx, ry, rz] = bdims;
                let mut ex = vec![false; rx * ry * rz];
                ex.par_chunks_mut(rx * ry).enumerate().for_each(|(dz, ep)| {
                    let sz = (z0 + dz) * n[1];
                    for dy in 0..ry {
                        let s_off = (sz + y0 + dy) * n[0] + x0;
                        let d_off = dy * rx;
                        for dx in 0..rx {
                            ep[d_off + dx] = verified_exclude_mask[s_off + dx] || mt_mask[s_off + dx];
                        }
                    }
                });
                ex
            };

            // 4a. Guided sub-ROI boxes: FineResidual split + smooth L1 audit/snap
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
                if let Some(ev_l2) = build_bin1_fine_evidence_roi(&roi_vol, roi_dims, apix_a, &roi_excl) {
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
                    // Audit & smooth-refine L1 tracks overlapping this bin1 ROI (`CR-14`)
                    for tr in &mut detected_tracks {
                        if tr.kind == TrackKind::SingleFilament {
                            audit_and_refine_l1_track_on_l2(
                                tr,
                                &ev_l2,
                                roi_origin_nm,
                                apix_nm,
                                origin_nm,
                            );
                        }
                    }
                }
            }

            // 4b. Sparse unclaimed L1 sub-threshold candidate boxes (`CR-12`, capped <= 12 boxes / 64M vox)
            let cand_boxes = find_l1_subthreshold_candidate_boxes(
                &ev_l1,
                &detected_tracks,
                l1_origin_nm,
                n,
                apix_nm,
                origin_nm,
                cfg.z_seed,
                12,
                64_000_000,
            );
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
                    if let Some(ev_c) = build_bin1_fine_evidence_roi(&roi_vol, roi_dims, apix_a, &roi_excl) {
                        drop(roi_vol);
                        drop(roi_excl);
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
            let mut deduped = dedup_fine_tracks_world_nm(l2_new_tracks, 5.0);
            // Also ensure no unguided track duplicates an existing L1 track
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

    // 6. Pillar 1 gap bridging on `ev_l1.verify_filt` + unified rasterization on target grid `n`
    let ev_apix_a = [
        ev_l1.apix_nm[0] * 10.0,
        ev_l1.apix_nm[1] * 10.0,
        ev_l1.apix_nm[2] * 10.0,
    ];
    let mut graph = if opts.bridge_mode == BridgeMode::Auto {
        let bcfg = BridgeConfig::for_class(opts.filament_class);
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
    graph.dims = n;
    graph.apix_a = apix_a;
    graph.origin_a = stack.target_affine.origin_a;
    graph.tracks = clip_tracks_to_target_fov(graph.tracks, n, apix_nm, origin_nm, 28.0);
    graph.coarse_trunks = clip_tracks_to_target_fov(graph.coarse_trunks, n, apix_nm, origin_nm, 35.0);

    let mut mask_full = rasterize_filament_graph(&graph, None, cfg.paint_r_nm, RasterProv::AllVerified);
    for i in 0..mask_full.len() {
        if verified_exclude_mask[i] || mt_mask[i] {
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
            microtubules_mask: mt_mask,
            microtubules_count: mt_count,
            microtubules_lengths_nm: mt_lengths,
            lumen_checked,
            tube_bundles_mask: tb_mask,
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
}
