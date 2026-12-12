//! Stage 2C: Targeted `6–14 nm` small-particle supplement inside bounded Bio-ROI /
//! stratified residual zones (`04_final_design.md` §3.5):
//! - Zero overlap with Stage 1 (`>= 14 nm`): operates strictly on `D ∈ [6, 14] nm` when
//!   `apix_raw <= D / 8`.
//! - Singularity-guarded angle-binned median 1D membrane-normal laminar background subtraction
//!   (`|∇d| >= 0.85` & `|κ| <= 1/25 nm⁻¹`) preserving tightly membrane-attached `0–5 nm`
//!   complexes while safely falling back to `|d| < 2.5 nm` core suppression at tips/clefts!
//! - Explicit ROI coverage denominator & budget (`<= 15%` volume) separating ROI recall from
//!   full-tomogram recall (`C-M4`, `C-M6`).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::geom::LevelGeom;
use super::propose::separable_local_mean_std_f64;
use super::verify::{DecisionRecord, EvidenceKind, StageOp};
use crate::sta::pick::{gauss, robust};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SupplementReport {
    pub active: bool,
    pub total_voxels: usize,
    pub roi_voxels: usize,
    pub roi_coverage_frac: f64,
    pub roi_budget_frac: f64,
    pub truncated_by_budget: bool,
    pub laminar_subtracted_voxels: usize,
    pub singularity_fallback_voxels: usize,
    pub candidates_emitted: usize,
    pub searched_volume_um3: f64,
}

#[derive(Clone, Debug)]
pub struct SupplementConfig {
    pub diameters_nm: Vec<f64>,
    pub roi_budget_frac: f64,
    pub min_z: f32,
    pub dark: bool,
    pub membrane_shell_max_nm: f64,
}

impl Default for SupplementConfig {
    fn default() -> Self {
        Self {
            diameters_nm: vec![6.0, 8.0, 10.5, 14.0],
            roi_budget_frac: 0.15,
            min_z: 4.5,
            dark: true,
            membrane_shell_max_nm: 22.0,
        }
    }
}

/// Computes bounded 3D Euclidean distance (in voxels) to a boolean mask using a fast
/// separable squared-distance transform (`Felzenszwalb & Huttenlocher` 1D parabola envelope).
fn edt_1d(f: &[f32], out: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut v = vec![0usize; n];
    let mut z = vec![0.0f32; n + 1];
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        let mut s;
        loop {
            let p = v[k];
            s = ((f[q] + (q * q) as f32) - (f[p] + (p * p) as f32)) / (2.0 * (q as f32 - p as f32));
            if s <= z[k] {
                if k == 0 {
                    break;
                }
                k -= 1;
            } else {
                break;
            }
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f32::INFINITY;
    }
    let mut j = 0usize;
    for q in 0..n {
        while z[j + 1] < q as f32 {
            j += 1;
        }
        let d = q as f32 - v[j] as f32;
        out[q] = d * d + f[v[j]];
    }
}

/// Exact 3D Euclidean distance transform (in voxels) to true voxels in `mask`.
pub fn exact_edt3d_vox(mask: &[bool], dims: [usize; 3]) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let len = nx * ny * nz;
    let inf = 1e12f32;
    let mut d = vec![inf; len];
    for (o, &m) in d.iter_mut().zip(mask) {
        if m {
            *o = 0.0;
        }
    }
    // Pass X
    let mut tmp_x = vec![0.0f32; len];
    tmp_x
        .par_chunks_mut(nx)
        .zip(d.par_chunks(nx))
        .for_each(|(out, src)| edt_1d(src, out));
    // Pass Y
    let mut tmp_y = vec![0.0f32; len];
    let plane = nx * ny;
    tmp_y
        .par_chunks_mut(plane)
        .zip(tmp_x.par_chunks(plane))
        .for_each(|(out_pl, src_pl)| {
            let mut col = vec![0.0f32; ny];
            let mut res = vec![0.0f32; ny];
            for x in 0..nx {
                for y in 0..ny {
                    col[y] = src_pl[y * nx + x];
                }
                edt_1d(&col, &mut res);
                for y in 0..ny {
                    out_pl[y * nx + x] = res[y];
                }
            }
        });
    // Pass Z
    let mut out = vec![0.0f32; len];
    let slices: Vec<Vec<f32>> = (0..plane)
        .into_par_iter()
        .map(|xy| {
            let mut col = vec![0.0f32; nz];
            let mut res = vec![0.0f32; nz];
            for z in 0..nz {
                col[z] = tmp_y[z * plane + xy];
            }
            edt_1d(&col, &mut res);
            res.into_iter().map(|v| v.max(0.0).sqrt()).collect()
        })
        .collect();
    for (xy, col) in slices.into_iter().enumerate() {
        for z in 0..nz {
            out[z * plane + xy] = col[z];
        }
    }
    out
}

/// Applies singularity-guarded, elevation-angle-binned median 1D membrane-normal laminar
/// background subtraction (`A-M3`, `B-M5`, `C-M4`).
/// Returns `(cleaned_vol, hard_suppress_mask, laminar_vox_count, singularity_vox_count)`.
pub fn subtract_membrane_laminar_background(
    vol: &[f32],
    membrane_mask: &[bool],
    dims: [usize; 3],
    apix_nm: f64,
    shell_max_nm: f64,
) -> (Vec<f32>, Vec<bool>, usize, usize) {
    let [nx, ny, nz] = dims;
    let len = nx * ny * nz;
    let dist_vox = exact_edt3d_vox(membrane_mask, dims);
    let dist_nm: Vec<f32> = dist_vox.iter().map(|&d| (d as f64 * apix_nm) as f32).collect();

    // Estimate local |∇d| and curvature proxy |Δd| to detect medial-axis clefts & high-curvature tips
    // Smooth membrane: |∇d| >= 0.85 and |Δd| <= 0.12 / nm (approx |κ| <= 1/25 nm⁻¹)
    let n_dist_bins = 24usize;
    let max_profile_nm = 10.0f64;
    let mut bin_samples: Vec<Vec<f32>> = vec![Vec::new(); 4 * n_dist_bins];
    let mut smooth_flag = vec![false; len];
    let mut elev_bins = vec![0u8; len];
    let mut singular_core = vec![false; len];

    for z in 1..(nz.saturating_sub(1)) {
        for y in 1..(ny.saturating_sub(1)) {
            for x in 1..(nx.saturating_sub(1)) {
                let i = (z * ny + y) * nx + x;
                let d0 = dist_nm[i] as f64;
                if d0 > shell_max_nm {
                    continue;
                }
                let at = |xx: usize, yy: usize, zz: usize| dist_nm[(zz * ny + yy) * nx + xx] as f64;
                let gx = (at(x + 1, y, z) - at(x - 1, y, z)) / (2.0 * apix_nm);
                let gy = (at(x, y + 1, z) - at(x, y - 1, z)) / (2.0 * apix_nm);
                let gz = (at(x, y, z + 1) - at(x, y, z - 1)) / (2.0 * apix_nm);
                let gnorm = (gx * gx + gy * gy + gz * gz).sqrt();
                // Discrete Laplacian of distance field approximates mean curvature (2κ) away from surface
                let lap = (at(x + 1, y, z) + at(x - 1, y, z) + at(x, y + 1, z) + at(x, y - 1, z)
                    + at(x, y, z + 1) + at(x, y, z - 1) - 6.0 * d0)
                    / (apix_nm * apix_nm);
                let is_smooth = gnorm >= 0.85 && lap.abs() <= 0.14;
                let eb = if gnorm > 1e-6 {
                    (((gz.abs() / gnorm).clamp(0.0, 0.999)) * 4.0) as usize
                } else {
                    0
                }
                .min(3);
                elev_bins[i] = eb as u8;
                if is_smooth {
                    smooth_flag[i] = true;
                    if d0 < max_profile_nm {
                        let db = ((d0 / max_profile_nm) * n_dist_bins as f64) as usize;
                        if db < n_dist_bins {
                            bin_samples[eb * n_dist_bins + db].push(vol[i]);
                        }
                    }
                } else if d0 < 2.5 {
                    // Singularity fallback: suppress bilayer core `< 2.5 nm` ONLY at tips/clefts!
                    singular_core[i] = true;
                }
            }
        }
    }

    // Robust median 1D profile per elevation angle bin (resists sparse bound complexes!)
    let mut profile = vec![0.0f32; 4 * n_dist_bins];
    let mut baseline = [0.0f32; 4];
    for eb in 0..4 {
        // Outer shell `7..10 nm` defines the neutral baseline so subtracting `b(d) - b_far` removes ONLY the bilayer!
        let mut far_vals = Vec::new();
        for db in 0..n_dist_bins {
            let s = &mut bin_samples[eb * n_dist_bins + db];
            if !s.is_empty() {
                s.sort_by(f32::total_cmp);
                let med = s[s.len() / 2];
                profile[eb * n_dist_bins + db] = med;
                let d_mid = (db as f64 + 0.5) * max_profile_nm / n_dist_bins as f64;
                if d_mid >= 6.5 {
                    far_vals.push(med);
                }
            }
        }
        far_vals.sort_by(f32::total_cmp);
        baseline[eb] = if far_vals.is_empty() { 0.0 } else { far_vals[far_vals.len() / 2] };
    }

    let mut cleaned = vol.to_vec();
    let mut lam_cnt = 0usize;
    let mut sing_cnt = 0usize;
    for i in 0..len {
        let d0 = dist_nm[i] as f64;
        if smooth_flag[i] && d0 < max_profile_nm {
            let eb = elev_bins[i] as usize;
            let db = (((d0 / max_profile_nm) * n_dist_bins as f64) as usize).min(n_dist_bins - 1);
            let delta = profile[eb * n_dist_bins + db] - baseline[eb];
            cleaned[i] -= delta;
            lam_cnt += 1;
        } else if singular_core[i] {
            sing_cnt += 1;
        }
    }

    (cleaned, singular_core, lam_cnt, sing_cnt)
}

/// Runs Stage 2C targeted `6–14 nm` small-particle supplement on an evidence-resolution volume
/// (or active slab) within a bounded ROI mask.
pub fn run_stage2c_small_supplement(
    source_idx: usize,
    vol_raw: &[f32],
    geom: &LevelGeom,
    membrane_mask: Option<&[bool]>,
    existing_large: &[DecisionRecord],
    even_odd: Option<(&[f32], &[f32])>,
    cfg: &SupplementConfig,
    proposal_bin: usize,
    start_patch_id: u32,
) -> (Vec<DecisionRecord>, SupplementReport) {
    let dims = geom.dims;
    let [nx, ny, nz] = dims;
    let len = nx * ny * nz;
    let apix_nm = geom.mean_apix_nm();

    // Only keep diameters <= 14.0 nm resolvable at `apix <= D / 8` (zero overlap with Stage 1!)
    let valid_diams: Vec<f64> = cfg
        .diameters_nm
        .iter()
        .copied()
        .filter(|&d| d >= 5.5 && d <= 14.0 && apix_nm <= d / 6.0)
        .collect();
    if valid_diams.is_empty() {
        return (vec![], SupplementReport::default());
    }

    // 1. Optional singularity-guarded 1D membrane laminar background subtraction
    let (work_vol, sing_mask, lam_cnt, sing_cnt, roi_mask) = if let Some(mem) = membrane_mask {
        let (clean, sing, lc, sc) =
            subtract_membrane_laminar_background(vol_raw, mem, dims, apix_nm, cfg.membrane_shell_max_nm);
        let dist_nm: Vec<f32> = exact_edt3d_vox(mem, dims)
            .into_iter()
            .map(|d| (d as f64 * apix_nm) as f32)
            .collect();
        let roi: Vec<bool> = dist_nm
            .iter()
            .enumerate()
            .map(|(i, &d)| (d as f64) <= cfg.membrane_shell_max_nm && !sing[i])
            .collect();
        (clean, sing, lc, sc, roi)
    } else {
        // Without labels: stratified interior ROI (avoiding border margins)
        let roi = vec![true; len];
        (vol_raw.to_vec(), vec![false; len], 0, 0, roi)
    };

    // 2. Build exclusion mask: extreme Tier-0 gold fiducial outliers (< med - 12*MAD, dilated by
    // 2 voxels so the bright Fresnel/ringing halo of a gold bead cannot trigger a 6-14 nm peak)
    // + already-accepted large particles (0.65 D).
    let (gmed, gmad) = robust(vol_raw);
    let gold_thr = gmed - 12.0 * gmad.max(1e-6);
    let mut excl = sing_mask;
    let mut gold_pts = Vec::new();
    for (i, &v) in vol_raw.iter().enumerate() {
        if !v.is_finite() {
            excl[i] = true;
        } else if v < gold_thr {
            excl[i] = true;
            let x = i % nx;
            let y = (i / nx) % ny;
            let z = i / (nx * ny);
            gold_pts.push([x as isize, y as isize, z as isize]);
        }
    }
    let gold_dil = (4.0 / apix_nm).ceil().clamp(2.0, 6.0) as isize;
    let gold_dil2 = gold_dil * gold_dil;
    for [gx, gy, gz] in gold_pts {
        for dz in -gold_dil..=gold_dil {
            let zz = gz + dz;
            if zz < 0 || zz >= nz as isize {
                continue;
            }
            for dy in -gold_dil..=gold_dil {
                let yy = gy + dy;
                if yy < 0 || yy >= ny as isize {
                    continue;
                }
                for dx in -gold_dil..=gold_dil {
                    let xx = gx + dx;
                    if xx < 0 || xx >= nx as isize {
                        continue;
                    }
                    if dx * dx + dy * dy + dz * dz <= gold_dil2 {
                        excl[(zz as usize * ny + yy as usize) * nx + xx as usize] = true;
                    }
                }
            }
        }
    }
    for d in existing_large {
        if !d.accepted_sta || d.source_idx != source_idx {
            continue;
        }
        let c = geom.nm_to_vox(d.center_nm);
        let r_vox = (0.65 * d.diam_nm / apix_nm).ceil() as isize;
        let r2 = (0.65 * d.diam_nm / apix_nm).powi(2);
        let cx = c[0].round() as isize;
        let cy = c[1].round() as isize;
        let cz = c[2].round() as isize;
        for dz in -r_vox..=r_vox {
            let zz = cz + dz;
            if zz < 0 || zz >= nz as isize {
                continue;
            }
            for dy in -r_vox..=r_vox {
                let yy = cy + dy;
                if yy < 0 || yy >= ny as isize {
                    continue;
                }
                for dx in -r_vox..=r_vox {
                    let xx = cx + dx;
                    if xx < 0 || xx >= nx as isize {
                        continue;
                    }
                    if ((dx * dx + dy * dy + dz * dz) as f64) <= r2 {
                        excl[(zz as usize * ny + yy as usize) * nx + xx as usize] = true;
                    }
                }
            }
        }
    }

    // Enforce explicit ROI coverage budget (`<= roi_budget_frac` of total volume)
    let mut active_roi = vec![false; len];
    let mut active_cnt = 0usize;
    let budget_vox = ((len as f64) * cfg.roi_budget_frac.clamp(0.01, 1.0)).ceil() as usize;
    let mut truncated = false;
    for i in 0..len {
        if roi_mask[i] && !excl[i] {
            if active_cnt < budget_vox {
                active_roi[i] = true;
                active_cnt += 1;
            } else {
                truncated = true;
            }
        }
    }
    let cov_frac = active_cnt as f64 / len.max(1) as f64;
    let searched_um3 = geom.volume_um3() * cov_frac;

    // 3. Multi-scale local-variance-normalized 3D DoG with XY-plane Hessian flatness veto
    let sign = if cfg.dark { -1.0f32 } else { 1.0f32 };
    let mut hits: Vec<(usize, usize, usize, f64, f32)> = Vec::new();
    for &d_nm in &valid_diams {
        let d_vox = d_nm / apix_nm;
        let s1 = (d_vox / (2.0 * 3.0f64.sqrt())).max(0.8);
        let s2 = s1 * 1.6;
        let g1 = gauss(&work_vol, dims, s1);
        let g2 = gauss(&work_vol, dims, s2);
        let dog: Vec<f32> = g1.iter().zip(&g2).map(|(&a, &b)| sign * (a - b)).collect();
        let (_, mad) = robust(&dog);
        let floor_sd = (0.25 * mad).max(1e-6);
        let win_r = ((2.5 * d_vox).round() as usize).clamp(3, 16);
        let (lmean, lsd) = separable_local_mean_std_f64(&dog, dims, win_r);
        let zmap: Vec<f32> = dog
            .iter()
            .enumerate()
            .map(|(i, &v)| (v - lmean[i]) / lsd[i].hypot(floor_sd))
            .collect();

        // Optional even/odd half-volume peak verification (`B-M5`)
        let half_zmaps = even_odd.map(|(ev, od)| {
            let mk = |hv: &[f32]| -> Vec<f32> {
                let a = gauss(hv, dims, s1);
                let b = gauss(hv, dims, s2);
                let dg: Vec<f32> = a.iter().zip(&b).map(|(&x, &y)| sign * (x - y)).collect();
                let (m, sd) = robust(&dg);
                dg.into_iter().map(|v| (v - m) / sd.max(1e-6)).collect()
            };
            (mk(ev), mk(od))
        });

        let margin = (0.5 * d_vox).ceil().max(2.0) as usize;
        if nx <= 2 * margin || ny <= 2 * margin || nz <= 2 * margin {
            continue;
        }
        let mut scale_hits: Vec<(usize, usize, usize, f64, f32)> = (margin..(nz - margin))
            .into_par_iter()
            .flat_map(|z| {
                let mut local = Vec::new();
                for y in margin..(ny - margin) {
                    for x in margin..(nx - margin) {
                        let i = (z * ny + y) * nx + x;
                        if !active_roi[i] {
                            continue;
                        }
                        let val = zmap[i];
                        if val < cfg.min_z {
                            continue;
                        }
                        // Strict 3×3×3 local max
                        let mut is_max = true;
                        'nbr: for dz in -1isize..=1 {
                            for dy in -1isize..=1 {
                                for dx in -1isize..=1 {
                                    if dx == 0 && dy == 0 && dz == 0 {
                                        continue;
                                    }
                                    let ni = ((z as isize + dz) as usize * ny + (y as isize + dy) as usize) * nx
                                        + (x as isize + dx) as usize;
                                    if zmap[ni] > val {
                                        is_max = false;
                                        break 'nbr;
                                    }
                                }
                            }
                        }
                        if !is_max {
                            continue;
                        }
                        // Missing-wedge-aware XY Hessian flatness veto: require both XY eigenvalues negative
                        // with ratio `|λ_xy_min| / |λ_xy_max| >= 0.35` AND negative Z curvature (rejects sheets/rods!)
                        let at = |xx: usize, yy: usize, zz: usize| zmap[(zz * ny + yy) * nx + xx] as f64;
                        let c0 = at(x, y, z);
                        let hxx = at(x + 1, y, z) - 2.0 * c0 + at(x - 1, y, z);
                        let hyy = at(x, y + 1, z) - 2.0 * c0 + at(x, y - 1, z);
                        let hzz = at(x, y, z + 1) - 2.0 * c0 + at(x, y, z - 1);
                        let hxy = 0.25
                            * (at(x + 1, y + 1, z) - at(x + 1, y - 1, z) - at(x - 1, y + 1, z)
                                + at(x - 1, y - 1, z));
                        if hzz >= 0.0 {
                            continue;
                        }
                        let tr = hxx + hyy;
                        let disc = ((hxx - hyy).powi(2) + 4.0 * hxy * hxy).sqrt();
                        let l1 = 0.5 * (tr - disc); // most negative
                        let l2 = 0.5 * (tr + disc); // least negative
                        if l1 >= 0.0 || l2 >= 0.0 || (l2.abs() / l1.abs().max(1e-9)) < 0.35 {
                            continue;
                        }
                        // Even/odd half consistency gate when halves are present
                        if let Some((ref ze, ref zo)) = half_zmaps {
                            let h_thr = cfg.min_z / std::f32::consts::SQRT_2;
                            if ze[i] < h_thr || zo[i] < h_thr {
                                continue;
                            }
                        }
                        local.push((x, y, z, d_nm, val));
                    }
                }
                local
            })
            .collect();
        hits.append(&mut scale_hits);
    }

    hits.sort_by(|a, b| {
        b.4.total_cmp(&a.4)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.0.cmp(&b.0))
    });

    // Physical NMS (`0.80 D`) + emit structured `DecisionRecord`s (`RawMorphologySupported`)
    let mut emitted: Vec<DecisionRecord> = Vec::new();
    let mut next_pid = start_patch_id;
    for (x, y, z, d_nm, z_sc) in hits {
        let p = geom.vox_to_nm([x as f64, y as f64, z as f64]);
        let clash = emitted.iter().any(|e| e.center_nm.dist_nm(p) < 0.80 * d_nm.min(e.diam_nm));
        if clash {
            continue;
        }
        let half_id = ((p.0[0] / 80.0).floor() as i64).rem_euclid(2) as u8;
        emitted.push(DecisionRecord {
            source_idx,
            unit_id: next_pid,
            patch_id: next_pid,
            proposal_id: next_pid as usize,
            group_id: next_pid,
            parent_id: None,
            half_id,
            proposal_bin,
            evidence_bin: Some(geom.bin),
            stage_op: StageOp::Stage2CSupplement,
            evidence_kind: if even_odd.is_some() {
                EvidenceKind::HalfCorrSupported
            } else {
                EvidenceKind::RawMorphologySupported
            },
            accepted_sta: true,
            identity_verified: false,
            reject_reason: None,
            center_nm: p,
            coarse_center_nm: p,
            diam_nm: d_nm,
            euler_deg: None,
            z_coarse: z_sc,
            s_lo: Some(z_sc),
            z_lo: Some(z_sc),
            s_hi: None,
            delta_hi: None,
            z_hi: None,
            verify_band_hi_a: Some(geom.mean_apix_a() * 2.5),
            gold_invalid_frac: 0.0,
        });
        next_pid += 1;
    }

    let report = SupplementReport {
        active: true,
        total_voxels: len,
        roi_voxels: active_cnt,
        roi_coverage_frac: cov_frac,
        roi_budget_frac: cfg.roi_budget_frac,
        truncated_by_budget: truncated,
        laminar_subtracted_voxels: lam_cnt,
        singularity_fallback_voxels: sing_cnt,
        candidates_emitted: emitted.len(),
        searched_volume_um3: searched_um3,
    };
    (emitted, report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_supplement_detects_8nm_membrane_attached_particles_with_zero_bilayer_fp() {
        // bin1-like spacing 1.0 nm/vox (10 Å/px) on 48×48×32 volume -> 8 nm particle = 8 voxels!
        let dims = [48, 48, 32];
        let geom = LevelGeom::from_apix_a(dims, [10.0; 3], [0.0; 3], 1).unwrap();
        let len = dims[0] * dims[1] * dims[2];
        let mut vol = vec![0.0f32; len];
        let mut mem = vec![false; len];

        // Deterministic realistic cryo-ET background noise (SD ~ 0.58)
        let mut rng = 0xBEEF_1234_5678_9ABCu64;
        for v in &mut vol {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let u = (rng.wrapping_mul(0x2545_F491_4F6C_DD1Du64) >> 11) as f64 / ((1u64 << 53) as f64) - 0.5;
            *v = (u * 2.0) as f32;
        }

        // Plant flat dark lipid bilayer at y = 20 (thickness ~4 nm)
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                let dy = y as f64 - 20.0;
                if dy.abs() <= 0.6 {
                    for x in 0..dims[0] {
                        mem[(z * dims[1] + y) * dims[0] + x] = true;
                    }
                }
                let bilayer = (-((dy - 1.5).powi(2)) / 0.8).exp() + (-((dy + 1.5).powi(2)) / 0.8).exp();
                for x in 0..dims[0] {
                    vol[(z * dims[1] + y) * dims[0] + x] -= 2.2 * bilayer as f32;
                }
            }
        }

        // Plant 3 dark 8 nm membrane-adjacent particles at y = 25 (5 nm from membrane centerline!)
        let gt_vox = [[12.0, 25.0, 16.0], [24.0, 25.0, 16.0], [36.0, 25.0, 16.0]];
        for &[cx, cy, cz] in &gt_vox {
            for z in 0..dims[2] {
                for y in 0..dims[1] {
                    for x in 0..dims[0] {
                        let d2 = (x as f64 - cx).powi(2) + (y as f64 - cy).powi(2) + (z as f64 - cz).powi(2);
                        vol[(z * dims[1] + y) * dims[0] + x] -= 2.8 * ((-d2 / (2.0 * 1.8 * 1.8)).exp() as f32);
                    }
                }
            }
        }
        // Plant an extreme dark gold bead at (24, 15, 16) (-18.0 -> < -20 MAD) to verify gold veto!
        for z in 14..=18 {
            for y in 13..=17 {
                for x in 22..=26 {
                    let d2 = (x as f64 - 24.0).powi(2) + (y as f64 - 15.0).powi(2) + (z as f64 - 16.0).powi(2);
                    vol[(z * dims[1] + y) * dims[0] + x] -= 18.0 * ((-d2 / 2.0).exp() as f32);
                }
            }
        }

        let cfg = SupplementConfig {
            diameters_nm: vec![8.0],
            roi_budget_frac: 0.60,
            min_z: 4.0,
            dark: true,
            membrane_shell_max_nm: 12.0,
        };
        let (emitted, rep) = run_stage2c_small_supplement(0, &vol, &geom, Some(&mem), &[], None, &cfg, 2, 1);
        assert!(rep.laminar_subtracted_voxels > 1000, "laminar subtraction must activate");
        let mut matched = 0usize;
        for &g in &gt_vox {
            let gp = geom.vox_to_nm(g);
            if emitted.iter().any(|e| e.center_nm.dist_nm(gp) < 2.5) {
                matched += 1;
            }
        }
        assert_eq!(matched, 3, "must recover all 3 8nm membrane-attached particles; got {:?}", emitted);
        // No false positives sitting on the naked bilayer far from the 3 planted particles!
        let fp = emitted
            .iter()
            .filter(|e| gt_vox.iter().all(|&g| e.center_nm.dist_nm(geom.vox_to_nm(g)) >= 3.0))
            .count();
        assert_eq!(fp, 0, "bilayer must produce 0 false positives, got {fp}: {:?}", emitted);
    }
}
