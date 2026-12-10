//! Automated 3D filamentous structure detectors:
//! 1. Hollow 25 nm Microtubules (`微管`) vs contrast-verified solid thick Tube Bundles (`管状束`)
//!    via `crate::filaments::find_detailed`.
//! 2. Fine-scale thin filaments / coherent actin core bundles (`细丝` / `丝束`, e.g., 7 nm
//!    cytoskeletal & small-intestine microvillus actin bundles) via:
//!    - Band-pass 3D DoG (`σ_lo = 1.8 nm`, `σ_hi = 5.0 nm`) matched to ~7 nm actin ridges;
//!    - WBP-whitened, missing-wedge-immune 2D XY Structure Tensor (`gx/rms_x`, `gy/rms_y`,
//!      smoothed in 3D with `σ_xy = 10 nm, σ_z = 3.5 nm`) so neither missing-wedge Z-blur
//!      nor WBP |k_x| ramp-filter anisotropy hijacks the filament tangent;
//!    - 3D-tilted 44 nm oriented line-verified ridge response (evaluating Q25 longitudinal
//!      continuity + in-plane transverse ridge contrast across elevations `±24°`, eliminating
//!      isotropic ribosomes and noise);
//!    - Seeded hysteresis + PCA physical geometry filter (`span >= 52 nm`, `elong >= 3.6`,
//!      `|v_major.z| <= 0.75`).

use rayon::prelude::*;
use serde::Serialize;

use super::scale_space::{
    dilate_box, eigen3_sorted, gauss3_aniso, resample_box, robust_pos, upsample_mask,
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
/// detection (calibrated for 7 nm actin filaments and small-intestine microvillus core bundles).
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
    let (thin_full, comps) = detect_thin_filaments(pos_std_vol, n, apix_a, exclude_mask, &mt_mask);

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

/// Missing-wedge-immune, WBP-whitened thin filament / actin-bundle detector.
fn detect_thin_filaments(
    pos_std_vol: &[f32],
    n: [usize; 3],
    apix_a: [f32; 3],
    exclude_mask: &[bool],
    mt_mask: &[bool],
) -> (Vec<bool>, usize) {
    let mean_px = (apix_a[0] + apix_a[1] + apix_a[2]) / 3.0;
    // Target ~14 Å/px (resolves 7 nm actin cleanly at 5 px width while keeping runtime < 2.5 s)
    let target_a = mean_px.max(14.0);
    let (m, work_apix) = work_grid_dims(n, apix_a, target_a, 20_000_000);
    let [mx, my, mz] = m;
    if mx < 8 || my < 8 || mz < 4 {
        return (vec![false; n[0] * n[1] * n[2]], 0);
    }
    let len = mx * my * mz;
    let mut work = resample_box(pos_std_vol, n, m);
    // Clamp extreme outliers (e.g. 10 nm colloidal gold fiducials at +15σ) so DoG halos never fire
    work.par_iter_mut().for_each(|v| *v = v.clamp(-5.0, 5.0));
    let apix_nm = [
        (work_apix[0] * 0.1).max(0.05),
        (work_apix[1] * 0.1).max(0.05),
        (work_apix[2] * 0.1).max(0.05),
    ];

    // Exclude ONLY confirmed membranes/vesicles and lumen-verified hollow microtubules
    // with a tight ~1.8 nm physical guard so actin cores inside 80-120 nm microvilli survive intact.
    let mut excl_w = vec![false; len];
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
    let gx_rad = ((18.0 / work_apix[0]).round() as usize).clamp(1, 2);
    let gy_rad = ((18.0 / work_apix[1]).round() as usize).clamp(1, 2);
    let gz_rad = ((18.0 / work_apix[2]).round() as usize).clamp(1, 2);
    let excl_dil = dilate_box(&excl_w, m, gx_rad, gy_rad, gz_rad);

    // 1. Band-pass 3D DoG matched to ~7 nm actin ridges (sigma_lo = 1.8 nm, sigma_hi = 5.0 nm)
    let sig_lo = [
        (1.8 / apix_nm[0]).max(0.75) as f64,
        (1.8 / apix_nm[1]).max(0.75) as f64,
        (1.8 / apix_nm[2]).max(0.75) as f64,
    ];
    let sig_hi = [
        (5.0 / apix_nm[0]).max(1.8) as f64,
        (5.0 / apix_nm[1]).max(1.8) as f64,
        (5.0 / apix_nm[2]).max(1.8) as f64,
    ];
    let g_lo = gauss3_aniso(&work, m, sig_lo);
    let g_hi = gauss3_aniso(&work, m, sig_hi);
    let dog: Vec<f32> = g_lo
        .par_iter()
        .zip(g_hi.par_iter())
        .map(|(&a, &b)| a - b)
        .collect();
    drop(g_hi);

    // 2. WBP-whitened 2D XY in-plane gradients (eliminates WBP |k_x| ramp directional bias
    //    AND prevents missing-wedge Z-blur from hijacking the minimal eigenvector!)
    let mut gx = vec![0f32; len];
    let mut gy = vec![0f32; len];
    gx.par_chunks_mut(mx * my)
        .zip(gy.par_chunks_mut(mx * my))
        .enumerate()
        .for_each(|(z, (px, py))| {
            let base = z * mx * my;
            for y in 0..my {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(my - 1);
                for x in 0..mx {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(mx - 1);
                    let j = y * mx + x;
                    px[j] = 0.5 * (g_lo[base + y * mx + xp] - g_lo[base + y * mx + xm]);
                    py[j] = 0.5 * (g_lo[base + yp * mx + x] - g_lo[base + ym * mx + x]);
                }
            }
        });
    drop(g_lo);

    // Use MAD-based robust scale (not L2 RMS) so bright filaments/membranes never skew
    // the background WBP X-vs-Y gradient whitening factor!
    let (_, sig_gx) = super::scale_space::robust_median_mad(&gx);
    let (_, sig_gy) = super::scale_space::robust_median_mad(&gy);
    let inv_rx = 1.0 / sig_gx.max(1e-6);
    let inv_ry = 1.0 / sig_gy.max(1e-6);

    let mut jxx_raw = vec![0f32; len];
    let mut jyy_raw = vec![0f32; len];
    let mut jxy_raw = vec![0f32; len];
    jxx_raw
        .par_iter_mut()
        .zip(jyy_raw.par_iter_mut())
        .zip(jxy_raw.par_iter_mut())
        .enumerate()
        .for_each(|(i, ((xx, yy), xy))| {
            let wx = gx[i] * inv_rx;
            let wy = gy[i] * inv_ry;
            *xx = wx * wx;
            *yy = wy * wy;
            *xy = wx * wy;
        });
    drop(gx);
    drop(gy);

    let sig_t = [
        (10.0 / apix_nm[0]).max(2.0) as f64,
        (10.0 / apix_nm[1]).max(2.0) as f64,
        (3.5 / apix_nm[2]).max(1.0) as f64,
    ];
    let jxx = gauss3_aniso(&jxx_raw, m, sig_t);
    let jyy = gauss3_aniso(&jyy_raw, m, sig_t);
    let jxy = gauss3_aniso(&jxy_raw, m, sig_t);
    drop(jxx_raw);
    drop(jyy_raw);
    drop(jxy_raw);

    // Closed-form 2x2 structure-tensor coherence & XY tangent orientation
    let mut mu_max_v = vec![0f32; len];
    let mut mu_min_v = vec![0f32; len];
    let mut tx_v = vec![0f32; len];
    let mut ty_v = vec![0f32; len];
    mu_max_v
        .par_iter_mut()
        .zip(mu_min_v.par_iter_mut())
        .zip(tx_v.par_iter_mut())
        .zip(ty_v.par_iter_mut())
        .enumerate()
        .for_each(|(i, (((mmax, mmin), tx), ty))| {
            let a = jxx[i];
            let b = jyy[i];
            let c = jxy[i];
            let tr = a + b;
            let diff = a - b;
            let disc = (diff * diff + 4.0 * c * c).sqrt();
            *mmax = 0.5 * (tr + disc);
            *mmin = (0.5 * (tr - disc)).max(0.0);
            let theta_g = 0.5 * (2.0 * c).atan2(diff);
            *tx = -theta_g.sin();
            *ty = theta_g.cos();
        });
    drop(jxx);
    drop(jyy);
    drop(jxy);

    let (med_mu, _) = robust_pos(&mu_max_v);
    let eps = med_mu * 0.15 + 1e-6;
    let c_xy: Vec<f32> = mu_max_v
        .par_iter()
        .zip(mu_min_v.par_iter())
        .map(|(&hi, &lo)| (hi - lo) / (hi + lo + eps))
        .collect();
    drop(mu_max_v);
    drop(mu_min_v);

    // 3. 3D-tilted 44 nm oriented line-verified DoG ridge score across 5 elevations (-24°..+24°)
    const DISTS_NM: [f32; 11] = [
        -22.0, -17.6, -13.2, -8.8, -4.4, 0.0, 4.4, 8.8, 13.2, 17.6, 22.0,
    ];
    const PHIS_DEG: [f32; 5] = [-24.0, -12.0, 0.0, 12.0, 24.0];
    let phis_cs: [(f32, f32); 5] = PHIS_DEG.map(|d| {
        let r = d.to_radians();
        (r.cos(), r.sin())
    });
    let inv_ax = 1.0 / apix_nm[0];
    let inv_ay = 1.0 / apix_nm[1];
    let inv_az = 1.0 / apix_nm[2];
    let d_perp_x = 4.5 * inv_ax;
    let d_perp_y = 4.5 * inv_ay;

    let mut score = vec![0f32; len];
    score.par_chunks_mut(mx * my).enumerate().for_each(|(z, plane)| {
        if z == 0 || z + 1 >= mz {
            return;
        }
        let mx_i = (mx - 1) as isize;
        let my_i = (my - 1) as isize;
        let mz_i = (mz - 1) as isize;
        for y in 1..my - 1 {
            for x in 1..mx - 1 {
                let idx = (z * my + y) * mx + x;
                if excl_dil[idx] {
                    continue;
                }
                let coh = c_xy[idx];
                if coh < 0.05 {
                    continue;
                }
                let tx = tx_v[idx];
                let ty = ty_v[idx];
                // In-plane perpendicular unit vector w = (ty, -tx)
                let wx = ty;
                let wy = -tx;
                let mut best_mean = f32::NEG_INFINITY;
                let mut best_q25 = f32::NEG_INFINITY;
                let mut best_perp = 0.0f32;
                let mut vals = [0f32; 11];

                for &(cp, sp) in &phis_cs {
                    let dx_u = tx * cp * inv_ax;
                    let dy_u = ty * cp * inv_ay;
                    let dz_u = sp * inv_az;
                    let mut sum = 0.0f32;
                    let mut perp_sum = 0.0f32;
                    for (k, &d_nm) in DISTS_NM.iter().enumerate() {
                        let sx = ((x as f32 + d_nm * dx_u).round() as isize).clamp(0, mx_i) as usize;
                        let sy = ((y as f32 + d_nm * dy_u).round() as isize).clamp(0, my_i) as usize;
                        let sz = ((z as f32 + d_nm * dz_u).round() as isize).clamp(0, mz_i) as usize;
                        let v_c = dog[(sz * my + sy) * mx + sx];
                        vals[k] = v_c;
                        sum += v_c;
                        // Transverse ridge contrast at -13.2, 0, +13.2 nm (indices 2, 5, 8)
                        if k == 2 || k == 5 || k == 8 {
                            let px1 = ((sx as f32 + d_perp_x * wx).round() as isize).clamp(0, mx_i) as usize;
                            let py1 = ((sy as f32 + d_perp_y * wy).round() as isize).clamp(0, my_i) as usize;
                            let px2 = ((sx as f32 - d_perp_x * wx).round() as isize).clamp(0, mx_i) as usize;
                            let py2 = ((sy as f32 - d_perp_y * wy).round() as isize).clamp(0, my_i) as usize;
                            let v_side = 0.5
                                * (dog[(sz * my + py1) * mx + px1] + dog[(sz * my + py2) * mx + px2]);
                            perp_sum += v_c - v_side;
                        }
                    }
                    let l_mean = sum / 11.0;
                    if l_mean > best_mean {
                        vals.sort_unstable_by(|a, b| a.total_cmp(b));
                        // 25th percentile of 11 samples = average of index 2 & 3 (requires >= 8/11 positive)
                        best_mean = l_mean;
                        best_q25 = 0.5 * (vals[2] + vals[3]);
                        best_perp = perp_sum / 3.0;
                    }
                }
                if best_q25 > 0.0 && best_mean > 0.0 && best_perp > 0.0 {
                    plane[y * mx + x] = best_mean * coh.powf(1.5) * best_perp.sqrt();
                }
            }
        }
    });

    // 4. Seeded hysteresis + PCA physical geometry filter
    let (med_s, sd_s) = robust_pos(&score);
    let mut thin_mask_w = vec![false; len];
    let mut comps = 0usize;
    if sd_s > 1e-9 {
        // Universal physical contrast floor ensures zero false positives on pure-noise tomograms
        let thr_hi = (med_s + 5.6 * sd_s).max(0.068);
        let thr_lo = (med_s + 3.2 * sd_s).max(0.042);
        let cand_lo: Vec<bool> = score.par_iter().map(|&s| s >= thr_lo).collect();
        let cand_hi: Vec<bool> = score.par_iter().map(|&s| s >= thr_hi).collect();

        let mut visited = vec![false; len];
        let mut stack = Vec::new();
        let min_len_nm = 52.0f32;
        let min_elong = 3.6f32;

        for start in 0..len {
            if !cand_lo[start] || visited[start] {
                continue;
            }
            visited[start] = true;
            stack.clear();
            stack.push(start);
            let mut pts = Vec::new();
            let mut n_seeds = 0usize;
            while let Some(i) = stack.pop() {
                pts.push(i);
                if cand_hi[i] {
                    n_seeds += 1;
                }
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
                            if cand_lo[j] && !visited[j] {
                                visited[j] = true;
                                stack.push(j);
                            }
                        }
                    }
                }
            }
            if n_seeds < 4 || pts.len() < 14 {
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
            // eigen3_sorted expects [hxx, hyy, hzz, hxy, hxz, hyz] and sorts by |λ| ascending
            let h = [
                (cov[0][0] * inv_n) as f32,
                (cov[1][1] * inv_n) as f32,
                (cov[2][2] * inv_n) as f32,
                (cov[0][1] * inv_n) as f32,
                (cov[0][2] * inv_n) as f32,
                (cov[1][2] * inv_n) as f32,
            ];
            let (evals, _v_small, v_major) = eigen3_sorted(h);
            // Reject Z-beam aligned missing-wedge artifacts
            if v_major[2].abs() > 0.75 {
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

    (upsample_mask(&thin_mask_w, m, n), comps)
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

        // 1. Pure noise (even with WBP X-anisotropy) -> 0 false positives
        let mut st = 42u64;
        let mut noise = vec![0f32; len];
        for v in &mut noise {
            *v = (lcg(&mut st) + lcg(&mut st) + lcg(&mut st)) * 1.4;
        }
        let (mask_n, comps_n) = detect_thin_filaments(&noise, n, apix, &excl, &mt);
        assert_eq!(comps_n, 0, "pure noise should yield 0 actin components");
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
        let (_mask_z, comps_z) = detect_thin_filaments(&z_vol, n, apix, &excl, &mt);
        assert_eq!(comps_z, 0, "Z-beam streak should be rejected");

        // 3. Synthetic tilted 7 nm actin filament (105 nm long, 15° in XY, 10° in Z) -> detected!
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
        let (mask_a, comps_a) = detect_thin_filaments(&act, n, apix, &excl, &mt);
        assert!(comps_a >= 1, "expected synthetic 7 nm actin filament to be detected");
        assert!(mask_a[(24 * n[1] + 48) * n[0] + 48], "filament center should be segmented");
    }
}
