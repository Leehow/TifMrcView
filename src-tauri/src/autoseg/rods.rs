//! Automated 3D filamentous structure detectors:
//! 1. Hollow 25 nm Microtubules (`微管`) vs unverified/solid thick Tube Bundles (`管状束`)
//!    via `crate::filaments::find_detailed`.
//! 2. Fine-scale thin filaments / coherent filament bundles (`细丝` / `丝束`, e.g., 6–12 nm
//!    cytoskeletal / microvillus core bundles) via physical-scale 3D Hessian rodness +
//!    local orientation coherence outside membrane exclusion zones.

use rayon::prelude::*;
use serde::Serialize;

use super::scale_space::{
    clean_components_26, dilate_box, eigen3_sorted, gauss3_aniso, hessian_at, resample_box,
    robust_pos, upsample_mask, work_grid_dims,
};

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RodResult {
    /// Lumen-verified hollow microtubules (`微管`), native grid.
    pub microtubules_mask: Vec<bool>,
    pub microtubules_count: usize,
    pub microtubules_lengths_nm: Vec<f32>,
    pub lumen_checked: bool,
    /// Unverified or solid thick tubular bundles (`管状束`), native grid.
    pub tube_bundles_mask: Vec<bool>,
    pub tube_bundles_count: usize,
    /// Fine-scale thin filament / coherent filament bundle mask (`丝束` / `细丝`), native grid.
    pub thin_filaments_mask: Vec<bool>,
    pub thin_filaments_components: usize,
    /// True when thin filament voxels were grouped as coherent bundles (e.g., at bin2 spacing).
    pub thin_is_bundle: bool,
}

/// Runs both thick hollow/bundle microtubule detection and fine-scale thin filament/bundle detection.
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
    let mean_px = (apix_a[0] + apix_a[1] + apix_a[2]) / 3.0;
    progress("自动分割：微管与管状束检测", 0, 2);

    // 1. Thick hollow microtubules + solid/coarse tube bundles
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

    if !detect_thin || mean_px > 20.0 {
        return RodResult {
            microtubules_mask: mt_mask,
            microtubules_count: mt_res.filaments.len(),
            microtubules_lengths_nm: mt_res.filaments.iter().map(|f| f.length).collect(),
            lumen_checked: mt_res.lumen_checked,
            tube_bundles_mask: bundle_mask,
            tube_bundles_count: mt_res.bundles.len(),
            thin_filaments_mask: vec![false; n[0] * n[1] * n[2]],
            thin_filaments_components: 0,
            thin_is_bundle: true,
        };
    }

    progress("自动分割：细丝与丝束检测", 1, 2);
    // 2. Fine-scale 3D Hessian rodness for thin filaments / bundles (σ = 3.2..4.8 nm)
    let (m, work_apix) = work_grid_dims(n, apix_a, 12.0, 14_000_000);
    let [mx, my, mz] = m;
    let work = resample_box(pos_std_vol, n, m);

    // Downsample exclusion mask (membranes + microtubules + bundles) onto working grid + 3 nm guard
    let mut excl_w = vec![false; mx * my * mz];
    for z in 0..mz {
        let nz_i = (((z as f64 + 0.5) * n[2] as f64 / mz as f64) as usize).min(n[2] - 1);
        for y in 0..my {
            let ny_i = (((y as f64 + 0.5) * n[1] as f64 / my as f64) as usize).min(n[1] - 1);
            for x in 0..mx {
                let nx_i = (((x as f64 + 0.5) * n[0] as f64 / mx as f64) as usize).min(n[0] - 1);
                let idx = (nz_i * n[1] + ny_i) * n[0] + nx_i;
                excl_w[(z * my + y) * mx + x] = exclude_mask[idx] || mt_mask[idx] || bundle_mask[idx];
            }
        }
    }
    let gx = ((30.0 / work_apix[0]).round() as usize).clamp(1, 3);
    let gy = ((30.0 / work_apix[1]).round() as usize).clamp(1, 3);
    let gz = ((30.0 / work_apix[2]).round() as usize).clamp(1, 3);
    let excl_dil = dilate_box(&excl_w, m, gx, gy, gz);

    let apix_nm = [work_apix[0] * 0.1, work_apix[1] * 0.1, work_apix[2] * 0.1];
    let scales_nm = [3.2f32, 4.6f32];
    let mut rod_score = vec![0f32; mx * my * mz];
    let mut rod_dir = vec![[0f32; 3]; mx * my * mz];
    let beta2 = 2.0 * 0.45f32 * 0.45f32;
    let gamma2 = 2.0 * 0.65f32 * 0.65f32;

    for &s_nm in &scales_nm {
        let sx = (s_nm / apix_nm[0].max(0.05)) as f64;
        let sy = (s_nm / apix_nm[1].max(0.05)) as f64;
        let sz = (s_nm / apix_nm[2].max(0.05)) as f64;
        if sx < 0.8 || sy < 0.8 {
            continue;
        }
        let g = gauss3_aniso(&work, m, [sx, sy, sz]);
        let mut sc = vec![0f32; mx * my * mz];
        let mut dv = vec![[0f32; 3]; mx * my * mz];
        sc.par_chunks_mut(mx * my)
            .zip(dv.par_chunks_mut(mx * my))
            .enumerate()
            .for_each(|(z, (sp, dp))| {
                if z == 0 || z + 1 >= mz {
                    return;
                }
                for y in 1..my.saturating_sub(1) {
                    for x in 1..mx.saturating_sub(1) {
                        let idx = (z * my + y) * mx + x;
                        if excl_dil[idx] {
                            continue;
                        }
                        let h = hessian_at(&g, m, apix_nm, s_nm, x, y, z);
                        let (l, v0, _v2) = eigen3_sorted(h);
                        // Bright rod: λ₂, λ₃ < 0, |λ₁| << |λ₂| ≈ |λ₃|
                        if l[1] < 0.0 && l[2] < 0.0 {
                            let a1 = l[0].abs();
                            let a2 = -l[1];
                            let a3 = -l[2];
                            let ra = a1 / (a2 + 1e-6);
                            let ratio_log = ((a3 + 1e-6) / (a2 + 1e-6)).ln();
                            // Reject pure Z-aligned missing-wedge streaks (|v0.z| > 0.90)
                            if v0[2].abs() > 0.90 {
                                continue;
                            }
                            let score = (a2 * a3).sqrt()
                                * (-ra * ra / beta2).exp()
                                * (-ratio_log * ratio_log / gamma2).exp();
                            let j = y * mx + x;
                            sp[j] = score;
                            dp[j] = v0;
                        }
                    }
                }
            });
        for i in 0..rod_score.len() {
            if sc[i] > rod_score[i] {
                rod_score[i] = sc[i];
                rod_dir[i] = dv[i];
            }
        }
    }

    let (med, sd) = robust_pos(&rod_score);
    let mut thin_mask_w = vec![false; mx * my * mz];
    if sd > 1e-9 {
        let thr = med + 5.2 * sd;
        // Require local directional coherence with at least 2 neighboring high-rod voxels
        // (separates real filaments/bundles from isolated noisy specks)
        let cand: Vec<bool> = rod_score.par_iter().map(|&s| s >= thr).collect();
        thin_mask_w.par_chunks_mut(mx * my).enumerate().for_each(|(z, plane)| {
            if z == 0 || z + 1 >= mz {
                return;
            }
            for y in 1..my - 1 {
                for x in 1..mx - 1 {
                    let i = (z * my + y) * mx + x;
                    if !cand[i] {
                        continue;
                    }
                    let d0 = rod_dir[i];
                    let mut aligned = 0usize;
                    for dz in -1isize..=1 {
                        for dy in -1isize..=1 {
                            for dx in -1isize..=1 {
                                if dx == 0 && dy == 0 && dz == 0 {
                                    continue;
                                }
                                let j = ((z as isize + dz) as usize * my + (y as isize + dy) as usize) * mx
                                    + (x as isize + dx) as usize;
                                if cand[j] {
                                    let d1 = rod_dir[j];
                                    let c = (d0[0] * d1[0] + d0[1] * d1[1] + d0[2] * d1[2]).abs();
                                    if c >= 0.78 {
                                        aligned += 1;
                                    }
                                }
                            }
                        }
                    }
                    if aligned >= 2 {
                        plane[y * mx + x] = true;
                    }
                }
            }
        });
    }

    // Physical minimum volume (at least a ~35 nm long × 7 nm rod = ~1350 nm³)
    let vox_nm3 = apix_nm[0] * apix_nm[1] * apix_nm[2];
    let min_vox = ((1200.0 / vox_nm3.max(1e-4)).round() as usize).max(10);
    let (cleaned, comps) = clean_components_26(&thin_mask_w, m, min_vox);
    let thin_full = upsample_mask(&cleaned, m, n);

    RodResult {
        microtubules_mask: mt_mask,
        microtubules_count: mt_res.filaments.len(),
        microtubules_lengths_nm: mt_res.filaments.iter().map(|f| f.length).collect(),
        lumen_checked: mt_res.lumen_checked,
        tube_bundles_mask: bundle_mask,
        tube_bundles_count: mt_res.bundles.len(),
        thin_filaments_mask: thin_full,
        thin_filaments_components: comps,
        thin_is_bundle: mean_px >= 6.0,
    }
}
