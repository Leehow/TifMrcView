//! Automated 3D filamentous structure detectors:
//! 1. Hollow 25 nm Microtubules (`微管`) vs contrast-verified solid thick Tube Bundles (`管状束`)
//!    via `crate::filaments::find_detailed`.
//! 2. Fine-scale thin filaments / coherent actin core bundles (`细丝` / `丝束`, e.g., 7 nm
//!    cytoskeletal & small-intestine microvillus actin bundles) via multi-scale physical 3D
//!    Hessian rodness (with sheet suppression + Z-wedge streak rejection) + seeded directional
//!    hysteresis growth + PCA physical-length/elongation filtering (instead of raw volume).

use rayon::prelude::*;
use serde::Serialize;

use super::scale_space::{
    dilate_box, eigen3_sorted, gauss3_aniso, hessian_at, resample_box, robust_pos, upsample_mask,
    work_grid_dims,
};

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
    /// True when thin filament voxels represent coherent bundles (coarse spacing >= 11 Å/px).
    pub thin_is_bundle: bool,
}

/// Runs both thick hollow/bundle microtubule detection and fine-scale thin filament / actin-bundle
/// detection (specifically calibrated for 7 nm actin filaments and microvillus core bundles).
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

    // 1. Thick hollow microtubules + contrast-verified solid tube bundles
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

    progress("自动分割：细丝与肌动蛋白丝束检测", 1, 2);
    // 2. Fine-scale 3D Hessian rodness tuned for 7 nm actin filaments (optimal σ ≈ R/√2 ≈ 2.47 nm)
    //    and microvillus actin core bundles. Keep working spacing near ~9.5 Å/px when resolved!
    let target_a = if mean_px < 11.0 { 9.5 } else { mean_px };
    let (m, work_apix) = work_grid_dims(n, apix_a, target_a, 24_000_000);
    let [mx, my, mz] = m;
    let work = resample_box(pos_std_vol, n, m);

    // Exclude ONLY confirmed membranes and lumen-verified hollow microtubules (NEVER unverified
    // solid bundles, which previously masked out microvillus actin cores!). Use a tight 2.2 nm
    // physical guard so actin bundles inside 80–120 nm microvilli are preserved cleanly.
    let mut excl_w = vec![false; mx * my * mz];
    for z in 0..mz {
        let nz_i = (((z as f64 + 0.5) * n[2] as f64 / mz as f64) as usize).min(n[2] - 1);
        for y in 0..my {
            let ny_i = (((y as f64 + 0.5) * n[1] as f64 / my as f64) as usize).min(n[1] - 1);
            for x in 0..mx {
                let nx_i = (((x as f64 + 0.5) * n[0] as f64 / mx as f64) as usize).min(n[0] - 1);
                let idx = (nz_i * n[1] + ny_i) * n[0] + nx_i;
                excl_w[(z * my + y) * mx + x] = exclude_mask[idx] || mt_mask[idx];
            }
        }
    }
    let gx = ((22.0 / work_apix[0]).round() as usize).clamp(1, 3);
    let gy = ((22.0 / work_apix[1]).round() as usize).clamp(1, 3);
    let gz = ((22.0 / work_apix[2]).round() as usize).clamp(1, 3);
    let excl_dil = dilate_box(&excl_w, m, gx, gy, gz);

    let apix_nm = [work_apix[0] * 0.1, work_apix[1] * 0.1, work_apix[2] * 0.1];
    let scales_nm: &[f32] = if mean_px < 12.0 {
        &[2.2, 3.0, 4.0]
    } else {
        &[3.2, 4.5, 5.8]
    };
    let mut rod_score = vec![0f32; mx * my * mz];
    let mut rod_dir = vec![[0f32; 3]; mx * my * mz];
    let beta2 = 2.0 * 0.45f32 * 0.45f32;
    let gamma2 = 2.0 * 0.60f32 * 0.60f32;

    for &s_nm in scales_nm {
        let sx = (s_nm / apix_nm[0].max(0.05)) as f64;
        let sy = (s_nm / apix_nm[1].max(0.05)) as f64;
        let sz = (s_nm / apix_nm[2].max(0.05)) as f64;
        if sx < 0.85 || sy < 0.85 || sz < 0.85 {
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
                            // Reject flat membrane-like sheets (|λ₂| << |λ₃|)
                            if a2 / (a3 + 1e-6) < 0.35 {
                                continue;
                            }
                            // Reject beam-aligned missing-wedge noise streaks (|v0.z| > 0.85)
                            if v0[2].abs() > 0.85 {
                                continue;
                            }
                            let ra = a1 / (a2 + 1e-6);
                            let ratio_log = ((a3 + 1e-6) / (a2 + 1e-6)).ln();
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
    let mut comps = 0usize;
    if sd > 1e-9 {
        let thr_hi = med + 4.2 * sd;
        let thr_lo = med + 3.0 * sd;
        let cand_hi: Vec<bool> = rod_score.par_iter().map(|&s| s >= thr_hi).collect();
        let cand_lo: Vec<bool> = rod_score.par_iter().map(|&s| s >= thr_lo).collect();

        // Keep directionally coherent high seeds (>=2 aligned neighbors in low mask)
        let mut seed = vec![false; mx * my * mz];
        seed.par_chunks_mut(mx * my).enumerate().for_each(|(z, plane)| {
            if z == 0 || z + 1 >= mz {
                return;
            }
            for y in 1..my - 1 {
                for x in 1..mx - 1 {
                    let i = (z * my + y) * mx + x;
                    if !cand_hi[i] {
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
                                if cand_lo[j] {
                                    let d1 = rod_dir[j];
                                    let c = (d0[0] * d1[0] + d0[1] * d1[1] + d0[2] * d1[2]).abs();
                                    if c >= 0.80 {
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

        // Directional hysteresis growth from coherent seeds through `cand_lo` (requiring |cos| >= 0.80)
        let mut grown = seed.clone();
        let mut queue: Vec<usize> = seed
            .iter()
            .enumerate()
            .filter_map(|(i, &b)| if b { Some(i) } else { None })
            .collect();
        while let Some(i) = queue.pop() {
            let z = i / (mx * my);
            let rem = i % (mx * my);
            let y = rem / mx;
            let x = rem % mx;
            let d0 = rod_dir[i];
            for dz in -1isize..=1 {
                let nz_i = z as isize + dz;
                if nz_i <= 0 || nz_i + 1 >= mz as isize {
                    continue;
                }
                for dy in -1isize..=1 {
                    let ny_i = y as isize + dy;
                    if ny_i <= 0 || ny_i + 1 >= my as isize {
                        continue;
                    }
                    for dx in -1isize..=1 {
                        let nx_i = x as isize + dx;
                        if nx_i <= 0 || nx_i + 1 >= mx as isize {
                            continue;
                        }
                        let j = (nz_i as usize * my + ny_i as usize) * mx + nx_i as usize;
                        if !grown[j] && cand_lo[j] {
                            let d1 = rod_dir[j];
                            let c = (d0[0] * d1[0] + d0[1] * d1[1] + d0[2] * d1[2]).abs();
                            if c >= 0.80 {
                                grown[j] = true;
                                queue.push(j);
                            }
                        }
                    }
                }
            }
        }

        // Physical geometry filter (PCA span length >= 32 nm & elongation >= 2.6) rather than
        // raw voxel volume, so thin 1-2 voxel wide actin ridges are never deleted!
        let mut visited = vec![false; mx * my * mz];
        let mut stack = Vec::new();
        let min_len_nm = 32.0f32;
        let min_elong = 2.6f32;
        for start in 0..grown.len() {
            if !grown[start] || visited[start] {
                continue;
            }
            visited[start] = true;
            stack.clear();
            stack.push(start);
            let mut pts = Vec::new();
            while let Some(i) = stack.pop() {
                pts.push(i);
                let z = i / (mx * my);
                let rem = i % (mx * my);
                let y = rem / mx;
                let x = rem % mx;
                for dz in -1isize..=1 {
                    let nz_i = z as isize + dz;
                    if nz_i < 0 || nz_i >= mz as isize {
                        continue;
                    }
                    for dy in -1isize..=1 {
                        let ny_i = y as isize + dy;
                        if ny_i < 0 || ny_i >= my as isize {
                            continue;
                        }
                        for dx in -1isize..=1 {
                            let nx_i = x as isize + dx;
                            if nx_i < 0 || nx_i >= mx as isize {
                                continue;
                            }
                            let j = (nz_i as usize * my + ny_i as usize) * mx + nx_i as usize;
                            if grown[j] && !visited[j] {
                                visited[j] = true;
                                stack.push(j);
                            }
                        }
                    }
                }
            }
            if pts.len() < 8 {
                continue;
            }
            // Compute physical 3D covariance in nm
            let mut mean = [0.0f64; 3];
            for &i in &pts {
                let z = (i / (mx * my)) as f64 * apix_nm[2] as f64;
                let rem = i % (mx * my);
                let y = (rem / mx) as f64 * apix_nm[1] as f64;
                let x = (rem % mx) as f64 * apix_nm[0] as f64;
                mean[0] += x;
                mean[1] += y;
                mean[2] += z;
            }
            let inv_n = 1.0 / pts.len() as f64;
            mean[0] *= inv_n;
            mean[1] *= inv_n;
            mean[2] *= inv_n;
            let mut cov = [[0.0f64; 3]; 3];
            for &i in &pts {
                let z = (i / (mx * my)) as f64 * apix_nm[2] as f64 - mean[2];
                let rem = i % (mx * my);
                let y = (rem / mx) as f64 * apix_nm[1] as f64 - mean[1];
                let x = (rem % mx) as f64 * apix_nm[0] as f64 - mean[0];
                let p = [x, y, z];
                for r in 0..3 {
                    for c in 0..3 {
                        cov[r][c] += p[r] * p[c];
                    }
                }
            }
            let h = [
                (cov[0][0] * inv_n) as f32,
                (cov[0][1] * inv_n) as f32,
                (cov[0][2] * inv_n) as f32,
                (cov[1][1] * inv_n) as f32,
                (cov[1][2] * inv_n) as f32,
                (cov[2][2] * inv_n) as f32,
            ];
            // eigen3_sorted sorts eigenvalues by |λ| ascending -> l[2] is largest variance!
            let (evals, _v_small, v_major) = eigen3_sorted(h);
            // Reject components whose major PCA axis is vertical along the missing-wedge Z beam
            if v_major[2].abs() > 0.85 {
                continue;
            }
            let mut t_min = f32::INFINITY;
            let mut t_max = f32::NEG_INFINITY;
            for &i in &pts {
                let z = (i / (mx * my)) as f32 * apix_nm[2] - mean[2] as f32;
                let rem = i % (mx * my);
                let y = (rem / mx) as f32 * apix_nm[1] - mean[1] as f32;
                let x = (rem % mx) as f32 * apix_nm[0] - mean[0] as f32;
                let proj = x * v_major[0] + y * v_major[1] + z * v_major[2];
                t_min = t_min.min(proj);
                t_max = t_max.max(proj);
            }
            let span_nm = t_max - t_min;
            let s_major = evals[2].max(0.0).sqrt();
            let s_mid = evals[1].max(0.0).sqrt().max(apix_nm[0] * 0.5);
            let elong = s_major / s_mid;
            if span_nm >= min_len_nm && elong >= min_elong {
                comps += 1;
                for &i in &pts {
                    thin_mask_w[i] = true;
                }
            }
        }
    }

    let thin_full = upsample_mask(&thin_mask_w, m, n);

    RodResult {
        microtubules_mask: mt_mask,
        microtubules_count: mt_res.filaments.len(),
        microtubules_lengths_nm: mt_res.filaments.iter().map(|f| f.length).collect(),
        lumen_checked: mt_res.lumen_checked,
        tube_bundles_mask: bundle_mask,
        tube_bundles_count: mt_res.bundles.len(),
        thin_filaments_mask: thin_full,
        thin_filaments_components: comps,
        thin_is_bundle: mean_px >= 11.0,
    }
}
