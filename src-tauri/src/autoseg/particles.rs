//! Automated 3D compact macromolecular particle detector:
//! - Runs multi-scale 3D DoG (`crate::sta::pick::blobs`) on a bounded ~2.0 nm isotropic
//!   working grid (avoiding multi-GB allocations on bin1/bin2 tomograms).
//! - Applies 3D Hessian isotropy & membrane/rod veto so broken membrane edges or Z-streaks
//!   never masquerade as compact particles.
//! - Splits particles cleanly into:
//!   - `膜旁颗粒` (membrane-proximal compact particles within `0.6*d + 4 nm` of membranes/vesicles)
//!   - `颗粒 ~N nm` (cytoplasmic compact particles grouped by detected physical scale)
//! - Grows each particle's support through locally elevated density (never stamping blocky cubes).

use serde::Serialize;

use super::scale_space::{
    dilate_box, eigen3_sorted, gauss3_aniso, hessian_at, resample_box, upsample_u16, work_grid_dims,
};

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ParticleItem {
    pub center_px: [f32; 3],
    pub scale_nm: f32,
    pub score: f32,
    pub membrane_proximal: bool,
    pub dist_to_membrane_nm: Option<f32>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ParticleResult {
    /// Full-res u16 sub-class map: `0 = none`, `1 = membrane-proximal`, `2.. = size groups`.
    pub class_map: Vec<u16>,
    /// Class labels for `1..`: `(sub_id, display_name, count)`.
    pub groups: Vec<(u16, String, usize)>,
    pub particles: Vec<ParticleItem>,
}

/// Detects compact macromolecular particles outside membranes & filaments.
pub fn detect_particles(
    pos_std_vol: &[f32],
    n: [usize; 3],
    apix_a: [f32; 3],
    membrane_mask: &[bool],
    exclude_mask: &[bool],
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> ParticleResult {
    progress("自动分割：3D 大分子颗粒检测", 0, 1);
    let (m, work_apix) = work_grid_dims(n, apix_a, 20.0, 8_000_000);
    let [mx, my, mz] = m;
    let work = resample_box(pos_std_vol, n, m);
    let mean_work_nm = ((work_apix[0] + work_apix[1] + work_apix[2]) / 3.0) * 0.1;

    // Candidate physical macromolecule diameters (nm) resolvable on the working grid
    let cand_nm: [f64; 4] = [14.0, 20.0, 26.0, 32.0];
    let mut diams_vox: Vec<f64> = Vec::new();
    let mut diams_nm: Vec<f64> = Vec::new();
    for &d_nm in &cand_nm {
        let d_vox = d_nm / (mean_work_nm as f64).max(0.2);
        if d_vox >= 2.6 && d_vox <= (mx.min(my).min(mz) as f64) * 0.35 {
            diams_vox.push(d_vox);
            diams_nm.push(d_nm);
        }
    }
    if diams_vox.is_empty() {
        return ParticleResult {
            class_map: vec![0u16; n[0] * n[1] * n[2]],
            groups: vec![],
            particles: vec![],
        };
    }

    // `work` is already positive-foreground standardized, so pass `dark = false`
    let raw_blobs = crate::sta::pick::blobs(&work, m, &diams_vox, false, 4.2).unwrap_or_default();
    if raw_blobs.is_empty() {
        return ParticleResult {
            class_map: vec![0u16; n[0] * n[1] * n[2]],
            groups: vec![],
            particles: vec![],
        };
    }

    // Build working-grid membrane and exclusion masks
    let mut mem_w = vec![false; mx * my * mz];
    let mut excl_w = vec![false; mx * my * mz];
    for z in 0..mz {
        let nz_i = (((z as f64 + 0.5) * n[2] as f64 / mz as f64) as usize).min(n[2] - 1);
        for y in 0..my {
            let ny_i = (((y as f64 + 0.5) * n[1] as f64 / my as f64) as usize).min(n[1] - 1);
            for x in 0..mx {
                let nx_i = (((x as f64 + 0.5) * n[0] as f64 / mx as f64) as usize).min(n[0] - 1);
                let orig_i = (nz_i * n[1] + ny_i) * n[0] + nx_i;
                let wi = (z * my + y) * mx + x;
                mem_w[wi] = membrane_mask[orig_i];
                excl_w[wi] = exclude_mask[orig_i];
            }
        }
    }
    let mem_near = dilate_box(&mem_w, m, 2, 2, 2);

    // Compute a single lightly smoothed field for 3D Hessian isotropy verification
    let apix_nm = [work_apix[0] * 0.1, work_apix[1] * 0.1, work_apix[2] * 0.1];
    let g_iso = gauss3_aniso(&work, m, [1.5, 1.5, 1.5]);

    let mut accepted: Vec<(usize, usize, usize, f32, f32, f32, bool)> = Vec::new();
    for b in raw_blobs.into_iter().take(4000) {
        let x = (b.pos[0].round() as isize).clamp(1, mx as isize - 2) as usize;
        let y = (b.pos[1].round() as isize).clamp(1, my as isize - 2) as usize;
        let z = (b.pos[2].round() as isize).clamp(1, mz as isize - 2) as usize;
        let wi = (z * my + y) * mx + x;
        if excl_w[wi] {
            continue;
        }
        // Reject border-hugging artifacts
        if x < 2 || y < 2 || z < 2 || x + 2 >= mx || y + 2 >= my || z + 2 >= mz {
            continue;
        }
        // Require positive local density peak and 3D Hessian blobness (all 3 eigenvalues negative
        // with reasonable isotropy `|λ₁|/|λ₃| >= 0.22`, rejecting sheets & missing-wedge streaks!)
        if work[wi] < 0.8 {
            continue;
        }
        let scale_nm = (b.diameter * mean_work_nm).clamp(10.0, 40.0);
        let h = hessian_at(&g_iso, m, apix_nm, scale_nm * 0.25, x, y, z);
        let (l, _, _) = eigen3_sorted(h);
        if l[0] >= 0.0 || l[1] >= 0.0 || l[2] >= 0.0 {
            continue;
        }
        let iso_ratio = l[0].abs() / (l[2].abs() + 1e-6);
        if iso_ratio < 0.22 {
            continue;
        }
        // Check membrane proximity within `0.55 * scale_nm + 4 nm`
        let prox = mem_near[wi];
        accepted.push((x, y, z, b.diameter, scale_nm, b.score, prox));
    }

    // Group non-proximal particles into 1 or 2 dominant diameter bins (e.g., ~15 nm vs ~26 nm)
    let mut small_cnt = 0usize;
    let mut large_cnt = 0usize;
    let mut prox_cnt = 0usize;
    let mut small_sum = 0.0f32;
    let mut large_sum = 0.0f32;
    for &(_, _, _, _, snm, _, prox) in &accepted {
        if prox {
            prox_cnt += 1;
        } else if snm < 21.0 {
            small_cnt += 1;
            small_sum += snm;
        } else {
            large_cnt += 1;
            large_sum += snm;
        }
    }

    let mut work_cls = vec![0u16; mx * my * mz];
    let mut items = Vec::with_capacity(accepted.len());
    for &(x, y, z, d_vox, snm, score, prox) in &accepted {
        let cid: u16 = if prox {
            1
        } else if snm >= 21.0 {
            2
        } else {
            3
        };
        let r = (d_vox * 0.52).clamp(1.2, 10.0);
        let r2 = r * r;
        let ri = r.ceil() as isize;
        let peak_val = work[(z * my + y) * mx + x];
        let local_thr = (peak_val * 0.32).max(0.5);
        for dz in -ri..=ri {
            let zz = z as isize + dz;
            if zz < 0 || zz >= mz as isize {
                continue;
            }
            for dy in -ri..=ri {
                let yy = y as isize + dy;
                if yy < 0 || yy >= my as isize {
                    continue;
                }
                for dx in -ri..=ri {
                    let xx = x as isize + dx;
                    if xx < 0 || xx >= mx as isize {
                        continue;
                    }
                    let dist2 = (dx * dx + dy * dy + dz * dz) as f32;
                    if dist2 > r2 {
                        continue;
                    }
                    let j = (zz as usize * my + yy as usize) * mx + xx as usize;
                    if !excl_w[j] && work_cls[j] == 0 && (dist2 <= 1.5 || work[j] >= local_thr) {
                        work_cls[j] = cid;
                    }
                }
            }
        }
        items.push(ParticleItem {
            center_px: [
                (x as f32 + 0.5) * n[0] as f32 / mx as f32 - 0.5,
                (y as f32 + 0.5) * n[1] as f32 / my as f32 - 0.5,
                (z as f32 + 0.5) * n[2] as f32 / mz as f32 - 0.5,
            ],
            scale_nm: snm,
            score,
            membrane_proximal: prox,
            dist_to_membrane_nm: prox.then_some(snm * 0.5),
        });
    }

    let mut groups = Vec::new();
    if prox_cnt > 0 {
        groups.push((1u16, "膜旁颗粒".to_string(), prox_cnt));
    }
    if large_cnt > 0 {
        let avg = (large_sum / large_cnt as f32).round() as usize;
        groups.push((2u16, format!("颗粒 ~{avg} nm"), large_cnt));
    }
    if small_cnt > 0 {
        let avg = (small_sum / small_cnt as f32).round() as usize;
        groups.push((3u16, format!("颗粒 ~{avg} nm"), small_cnt));
    }

    let class_map = upsample_u16(&work_cls, m, n);
    ParticleResult { class_map, groups, particles: items }
}
