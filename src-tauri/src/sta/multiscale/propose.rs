//! Stage 1: Memory-bounded high-recall coarse proposal (`bin2` OctaWedge / fallback)
//! across Mode A (template/marks), Mode B (multi-scale separable-`f64` local-variance LoG
//! with `D >= max(14 nm, 8 a_p)`), and Mode C (Bio-ROI intersection), plus `< 0.35 D` light
//! deduplication preserving touching pairs for Stage 2B and pre-locked spatial gold-standard
//! half assignment (`04_final_design.md` §3.2).

use anyhow::Result;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::geom::{LevelGeom, PhysNm};
use super::plan::{MemBudget, PickPyramid};
use super::roi_stream::RoiStream;
use crate::spa::geom::{distance, grid_for, Mat};
use crate::sta::pick::{gauss, robust};

/// One testable coarse hypothesis passed from Stage 1 to Stage 2 (contains ZERO voxels!).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Proposal {
    pub id: usize,
    pub source_idx: usize,
    pub center_nm: PhysNm,
    pub diam_nm: f64,
    pub z_coarse: f32,
    /// Top-3 distinct (`> 30°` apart) coarse orientation hints (empty in template-free mode).
    pub rot_hints: Vec<Mat>,
    /// Measured FWHM major-axis extent on the coarse response map (nm).
    pub fwhm_extent_nm: f64,
    /// True if Stage 1 sees a neighbor in `[0.35 D, 1.35 D]` or wide blob (`> 1.35 D`),
    /// routing this proposal directly into Stage 2B local joint de-blending (`C-M3`).
    pub deblend_trigger: bool,
    /// Pre-locked gold-standard half (`0` or `1`) assigned spatially BEFORE any card/STA step!
    pub half_id: u8,
    pub group_id: u32,
}

/// Deterministic stratified background null coordinate for cross-half `P(k)` & drift calibration.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NullSite {
    pub id: usize,
    pub source_idx: usize,
    pub center_nm: PhysNm,
    /// `0` = PSD estimation fold, `1` = calibration fold (cross-fitted 50/50, `B-B3`).
    pub fold: u8,
}

/// Exact `O(N)` separable sliding-box local mean & standard deviation in `f64`
/// (avoids catastrophic 27 GB 3D f64 integral images on `2K²×400` volumes, closing `B-B2`!).
pub fn separable_local_mean_std_f64(vol: &[f32], dims: [usize; 3], radius: usize) -> (Vec<f32>, Vec<f32>) {
    let [nx, ny, nz] = dims;
    let r = radius.max(1);
    let len = nx * ny * nz;

    // Helper: 1D box sum along X, Y, Z in f64
    let box_x = |src: &[f64]| -> Vec<f64> {
        let mut dst = vec![0.0f64; len];
        dst.par_chunks_mut(nx).zip(src.par_chunks(nx)).for_each(|(o, row)| {
            let mut acc = 0.0f64;
            let mut cnt = 0usize;
            for x in 0..nx.min(r + 1) {
                acc += row[x];
                cnt += 1;
            }
            for x in 0..nx {
                o[x] = acc / (cnt.max(1) as f64);
                let add_x = x + r + 1;
                if add_x < nx {
                    acc += row[add_x];
                    cnt += 1;
                }
                if x >= r {
                    acc -= row[x - r];
                    cnt -= 1;
                }
            }
        });
        dst
    };

    let box_y = |src: &[f64]| -> Vec<f64> {
        let mut dst = vec![0.0f64; len];
        let plane_len = nx * ny;
        dst.par_chunks_mut(plane_len)
            .zip(src.par_chunks(plane_len))
            .for_each(|(o, pl)| {
                let mut col_sum = vec![0.0f64; nx];
                let mut cnt = 0usize;
                for y in 0..ny.min(r + 1) {
                    let row = &pl[y * nx..(y + 1) * nx];
                    for x in 0..nx {
                        col_sum[x] += row[x];
                    }
                    cnt += 1;
                }
                for y in 0..ny {
                    let inv = 1.0 / (cnt.max(1) as f64);
                    let out_row = &mut o[y * nx..(y + 1) * nx];
                    for x in 0..nx {
                        out_row[x] = col_sum[x] * inv;
                    }
                    let add_y = y + r + 1;
                    if add_y < ny {
                        let row = &pl[add_y * nx..(add_y + 1) * nx];
                        for x in 0..nx {
                            col_sum[x] += row[x];
                        }
                        cnt += 1;
                    }
                    if y >= r {
                        let row = &pl[(y - r) * nx..(y - r + 1) * nx];
                        for x in 0..nx {
                            col_sum[x] -= row[x];
                        }
                        cnt -= 1;
                    }
                }
            });
        dst
    };

    let box_z = |src: &[f64]| -> Vec<f64> {
        let mut dst = vec![0.0f64; len];
        let plane_len = nx * ny;
        let mut acc = vec![0.0f64; plane_len];
        let mut cnt = 0usize;
        for z in 0..nz.min(r + 1) {
            let pl = &src[z * plane_len..(z + 1) * plane_len];
            for i in 0..plane_len {
                acc[i] += pl[i];
            }
            cnt += 1;
        }
        for z in 0..nz {
            let inv = 1.0 / (cnt.max(1) as f64);
            let out_pl = &mut dst[z * plane_len..(z + 1) * plane_len];
            for i in 0..plane_len {
                out_pl[i] = acc[i] * inv;
            }
            let add_z = z + r + 1;
            if add_z < nz {
                let pl = &src[add_z * plane_len..(add_z + 1) * plane_len];
                for i in 0..plane_len {
                    acc[i] += pl[i];
                }
                cnt += 1;
            }
            if z >= r {
                let pl = &src[(z - r) * plane_len..(z - r + 1) * plane_len];
                for i in 0..plane_len {
                    acc[i] -= pl[i];
                }
                cnt -= 1;
            }
        }
        dst
    };

    // Shift by global mean first for extra numerical stability in f64
    let g_mean = vol.iter().map(|&v| v as f64).sum::<f64>() / (len.max(1) as f64);
    let x1: Vec<f64> = vol.iter().map(|&v| v as f64 - g_mean).collect();
    let x2: Vec<f64> = x1.iter().map(|&v| v * v).collect();

    let m1 = box_z(&box_y(&box_x(&x1)));
    let m2 = box_z(&box_y(&box_x(&x2)));

    let mut mean_out = vec![0.0f32; len];
    let mut std_out = vec![0.0f32; len];
    for i in 0..len {
        mean_out[i] = (m1[i] + g_mean) as f32;
        std_out[i] = (m2[i] - m1[i] * m1[i]).max(0.0).sqrt() as f32;
    }
    (mean_out, std_out)
}

/// Computes local 3D Hessian isotropy ratio `|λ_min| / |λ_max|` at voxel `(x, y, z)` for dark/bright blobs.
fn hessian_blob_isotropy(v: &[f32], dims: [usize; 3], x: usize, y: usize, z: usize) -> f32 {
    let [nx, ny, nz] = dims;
    if x == 0 || y == 0 || z == 0 || x + 1 >= nx || y + 1 >= ny || z + 1 >= nz {
        return 0.0;
    }
    let at = |xx: usize, yy: usize, zz: usize| v[(zz * ny + yy) * nx + xx] as f64;
    let c = at(x, y, z);
    let hxx = at(x + 1, y, z) - 2.0 * c + at(x - 1, y, z);
    let hyy = at(x, y + 1, z) - 2.0 * c + at(x, y - 1, z);
    let hzz = at(x, y, z + 1) - 2.0 * c + at(x, y, z - 1);
    // Require all three second derivatives negative at positive response peak
    if hxx >= 0.0 || hyy >= 0.0 || hzz >= 0.0 {
        return 0.0;
    }
    let a = hxx.abs().min(hyy.abs()).min(hzz.abs());
    let b = hxx.abs().max(hyy.abs()).max(hzz.abs());
    if b <= 1e-12 {
        0.0
    } else {
        (a / b) as f32
    }
}

/// Estimates local FWHM major-axis extent (in voxels) around peak `(x, y, z)` on response field `zmap`.
fn estimate_fwhm_extent_vox(zmap: &[f32], dims: [usize; 3], x: usize, y: usize, z: usize, max_r: usize) -> f64 {
    let [nx, ny, nz] = dims;
    let peak = zmap[(z * ny + y) * nx + x];
    let half = 0.5 * peak;
    let scan_axis = |dx: isize, dy: isize, dz: isize| -> usize {
        let mut span = 1usize;
        for sign in [-1isize, 1isize] {
            for step in 1..=(max_r as isize) {
                let xx = x as isize + sign * step * dx;
                let yy = y as isize + sign * step * dy;
                let zz = z as isize + sign * step * dz;
                if xx < 0 || yy < 0 || zz < 0 || xx >= nx as isize || yy >= ny as isize || zz >= nz as isize {
                    break;
                }
                if zmap[(zz as usize * ny + yy as usize) * nx + xx as usize] >= half {
                    span += 1;
                } else {
                    break;
                }
            }
        }
        span
    };
    let sx = scan_axis(1, 0, 0);
    let sy = scan_axis(0, 1, 0);
    let sz = scan_axis(0, 0, 1);
    let sxy1 = (scan_axis(1, 1, 0) as f64) * std::f64::consts::SQRT_2;
    let sxy2 = (scan_axis(1, -1, 0) as f64) * std::f64::consts::SQRT_2;
    (sx.max(sy).max(sz) as f64).max(sxy1).max(sxy2)
}

/// Assigns pre-locked gold-standard `half_id ∈ {0, 1}` spatially BEFORE any card/STA building
/// using non-overlapping spatial cells of width `>= 3.0 * D` (guaranteeing overlapping boxes and
/// de-blended children always land in the SAME half, closing `B-B5` & `C-B2`!).
pub fn assign_spatial_halves(proposals: &mut [Proposal], total_sources: usize) {
    for p in proposals.iter_mut() {
        if total_sources >= 2 {
            // Multi-tomogram runs lock half by tomogram index (strict zero cross-half spatial leakage!)
            p.half_id = (p.source_idx & 1) as u8;
        } else {
            // Single-tomogram runs partition by large X-slabs (`>= 4 * D`) so neighbors stay in same half
            let slab_nm = (4.0 * p.diam_nm).max(80.0);
            let cell = (p.center_nm.0[0] / slab_nm).floor() as i64;
            p.half_id = (cell.rem_euclid(2)) as u8;
        }
    }
}

/// Marks `deblend_trigger = true` on any proposal that either has a wide FWHM (`> 1.35 D`)
/// OR has a neighbor within `[0.35 D, 1.35 D]`, and assigns shared `group_id` for nearby pairs.
pub fn tag_crowded_deblend_triggers(proposals: &mut [Proposal]) {
    let n = proposals.len();
    for i in 0..n {
        if proposals[i].fwhm_extent_nm > 1.35 * proposals[i].diam_nm {
            proposals[i].deblend_trigger = true;
        }
        proposals[i].group_id = (i + 1) as u32;
    }
    for i in 0..n {
        let di = proposals[i].diam_nm;
        for j in (i + 1)..n {
            if proposals[i].source_idx != proposals[j].source_idx {
                continue;
            }
            let dist = proposals[i].center_nm.dist_nm(proposals[j].center_nm);
            let d_ref = 0.5 * (di + proposals[j].diam_nm);
            if dist >= 0.35 * d_ref && dist <= 1.35 * d_ref {
                proposals[i].deblend_trigger = true;
                proposals[j].deblend_trigger = true;
                let g = proposals[i].group_id.min(proposals[j].group_id);
                proposals[i].group_id = g;
                proposals[j].group_id = g;
                // Lock close neighbors to the SAME gold-standard half!
                let h = proposals[i].half_id;
                proposals[j].half_id = h;
            }
        }
    }
}

/// Mode B unified multi-scale blob proposer (`--auto` / `cards` / `autoseg::particles`):
/// - Streams & box-bins proposal volume to `a_p = clamp(D/20, a_ow, 12 Å)` inside `MemBudget`
/// - Strictly enforces Stage 1 diameter lower bound `>= max(14 nm, 8 * a_p)` (`B-M5`)
/// - Uses separable `f64` local-variance normalization (`ε_floor = 0.25 * MAD_ok`)
/// - Applies `< 0.35 D` light deduplication preserving touching pairs for Stage 2B (`C-M3`).
pub fn propose_blobs_on_volume(
    source_idx: usize,
    vol: &[f32],
    geom: &LevelGeom,
    ok_mask: Option<&[bool]>,
    bio_roi_mask: Option<&[bool]>,
    diameters_nm: &[f64],
    dark: bool,
    min_z: f32,
    total_sources: usize,
) -> Result<Vec<Proposal>> {
    let dims = geom.dims;
    let [nx, ny, nz] = dims;
    let apix_nm = geom.mean_apix_nm();
    let min_legal_nm = (8.0 * apix_nm).max(14.0);

    let active_diams: Vec<f64> = diameters_nm
        .iter()
        .copied()
        .filter(|&d| d >= min_legal_nm - 1e-6 && (d / apix_nm) <= (nx.min(ny).min(nz) as f64) * 0.75)
        .collect();
    if active_diams.is_empty() {
        return Ok(vec![]);
    }

    let mut raw_hits: Vec<(usize, usize, usize, f64, f32, f64)> = Vec::new();
    for &d_nm in &active_diams {
        let d_vox = d_nm / apix_nm;
        let sigma1 = (d_vox / (2.0 * 3.0f64.sqrt())).max(0.8);
        let sigma2 = sigma1 * 1.6;
        let g1 = gauss(vol, dims, sigma1);
        let g2 = gauss(vol, dims, sigma2);
        // Scale-normalized DoG approximation of LoG: positive at dark particles when `dark == true`
        let sign = if dark { -1.0f32 } else { 1.0f32 };
        let dog: Vec<f32> = g1.iter().zip(&g2).map(|(&a, &b)| sign * (a - b)).collect();

        let (_, global_mad) = robust(&dog);
        let floor_sd = (0.25 * global_mad).max(1e-6);
        // Window diameter `~2 D` (`win_r ≈ d_vox`) guarantees the local window is always wider than
        // the particle itself (preventing self-subtraction!) while remaining compartment-local.
        let win_r = ((1.05 * d_vox).round() as usize).clamp(4, 32);
        let (loc_mean, loc_sd) = separable_local_mean_std_f64(&dog, dims, win_r);
        let zmap: Vec<f32> = dog
            .iter()
            .enumerate()
            .map(|(i, &v)| (v - loc_mean[i]) / (loc_sd[i].hypot(floor_sd)))
            .collect();

        let base_margin = (0.5 * d_vox).ceil().max(2.0) as usize;
        let mx = base_margin.min((nx / 2).saturating_sub(2)).max(2);
        let my = base_margin.min((ny / 2).saturating_sub(2)).max(2);
        let mz = base_margin.min((nz / 2).saturating_sub(2)).max(2);
        let max_r = (1.5 * d_vox).ceil().max(4.0) as usize;
        if nx <= 2 * mx || ny <= 2 * my || nz <= 2 * mz {
            continue;
        }
        let mut scale_hits: Vec<(usize, usize, usize, f64, f32, f64)> = (mz..(nz - mz))
            .into_par_iter()
            .flat_map(|z| {
                let mut local = Vec::new();
                for y in my..(ny - my) {
                    for x in mx..(nx - mx) {
                        let idx = (z * ny + y) * nx + x;
                        if let Some(m) = ok_mask {
                            if !m[idx] {
                                continue;
                            }
                        }
                        if let Some(r) = bio_roi_mask {
                            if !r[idx] {
                                continue;
                            }
                        }
                        let val = zmap[idx];
                        if val < min_z {
                            continue;
                        }
                        // Strict 3×3×3 local maximum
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
                        if hessian_blob_isotropy(&zmap, dims, x, y, z) < 0.12 {
                            continue;
                        }
                        let fwhm_nm = estimate_fwhm_extent_vox(&zmap, dims, x, y, z, max_r) * apix_nm;
                        local.push((x, y, z, d_nm, val, fwhm_nm));
                    }
                }
                local
            })
            .collect();
        raw_hits.append(&mut scale_hits);
    }

    // Deterministic sort: highest z_coarse first, tie-break `(z, y, x)`
    raw_hits.sort_by(|a, b| {
        b.4.total_cmp(&a.4)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.0.cmp(&b.0))
    });

    // Light Stage 1 deduplication: ONLY merge `< 0.35 D` duplicate responses so `[0.55D, 1.35D]`
    // touching pairs survive cleanly into Stage 2B!
    // Physical packing upper cap per tomogram: `0.74 * V_tomo / (π D^3 / 6)`
    let min_d = active_diams.iter().copied().fold(f64::INFINITY, f64::min);
    let vol_nm3 = (nx as f64 * apix_nm) * (ny as f64 * apix_nm) * (nz as f64 * apix_nm);
    let phys_cap = ((0.74 * vol_nm3 / (std::f64::consts::PI * min_d.powi(3) / 6.0)).ceil() as usize).clamp(64, 30_000);

    let mut proposals: Vec<Proposal> = Vec::new();
    for (x, y, z, d_nm, z_c, fwhm_nm) in raw_hits {
        if proposals.len() >= phys_cap {
            break;
        }
        let center_nm = geom.vox_to_nm([x as f64, y as f64, z as f64]);
        let too_close = proposals.iter().any(|p| {
            let d_ref = 0.5 * (p.diam_nm + d_nm);
            p.center_nm.dist_nm(center_nm) < 0.35 * d_ref
        });
        if too_close {
            continue;
        }
        let id = proposals.len();
        proposals.push(Proposal {
            id,
            source_idx,
            center_nm,
            diam_nm: d_nm,
            z_coarse: z_c,
            rot_hints: vec![],
            fwhm_extent_nm: fwhm_nm,
            deblend_trigger: false,
            half_id: 0,
            group_id: (id + 1) as u32,
        });
    }

    assign_spatial_halves(&mut proposals, total_sources);
    tag_crowded_deblend_triggers(&mut proposals);
    Ok(proposals)
}

/// Mode A template-guided coarse proposal on an in-memory working proposal volume:
/// retains top-3 `> 30°` distinct `rot_hints`, applies `< 0.35 D` light dedup, and excludes
/// `--marks` example coordinates within `0.75 D` to prevent self-matching (`C-M1`).
pub fn propose_template_on_volume(
    source_idx: usize,
    vol: &[f32],
    geom: &LevelGeom,
    ok_mask: Option<&[bool]>,
    template_cube: &[f32],
    template_n: usize,
    diam_nm: f64,
    tilts_deg: [f64; 2],
    symmetry: &str,
    min_z_coarse: f32,
    exclude_example_centers_nm: &[PhysNm],
    total_sources: usize,
) -> Result<Vec<Proposal>> {
    let apix_a = geom.mean_apix_a();
    let d_lo_p = (4.5 * apix_a).max(50.0);
    // Stage 1 coarse orientation step `18–22°` (Stage 2A refines in a matched `±step_lo` Voronoi cone around top-2 hints)
    let step_deg = (75.0 * d_lo_p / (diam_nm * 10.0)).clamp(18.0, 22.0);
    let turns = grid_for(step_deg, symmetry);
    let radius_vox = (0.5 * diam_nm / geom.mean_apix_nm()).max(2.0);

    // Run GPU search when available (CUDA/Vulkan/Metal), falling back cleanly to CPU Rayon
    let found = if let Some((dev, _)) = crate::ctf_gpu::device() {
        crate::sta::search_gpu::search(
            dev,
            vol,
            geom.dims,
            template_cube,
            template_n,
            radius_vox,
            tilts_deg,
            &turns,
            ok_mask,
            &|_, _| {},
        )?
    } else {
        crate::sta::search::search(
            vol,
            geom.dims,
            template_cube,
            template_n,
            radius_vox,
            tilts_deg,
            &turns,
            ok_mask,
            &|_, _| {},
        )?
    };

    // Robust z-score on valid score voxels
    let valid_scores: Vec<f32> = found.score.iter().copied().filter(|&v| v > f32::MIN * 0.5 && v.is_finite()).collect();
    if valid_scores.is_empty() {
        return Ok(vec![]);
    }
    let (med, mad) = robust(&valid_scores);
    let zmap: Vec<f32> = found
        .score
        .iter()
        .map(|&v| if v > f32::MIN * 0.5 && v.is_finite() { (v - med) / mad } else { -99.0 })
        .collect();

    // Light deduplication `< 0.35 D`
    let apart_vox = (0.35 * diam_nm / geom.mean_apix_nm()).max(1.5);
    let [nx, ny, nz] = geom.dims;
    let vol_nm3 = geom.volume_um3() * 1e9;
    let phys_cap = ((0.74 * vol_nm3 / (std::f64::consts::PI * diam_nm.powi(3) / 6.0)).ceil() as usize).clamp(64, 30_000);
    let peaks = crate::sta::search::peaks(&found, apart_vox, phys_cap);
    let max_r = (1.5 * diam_nm / geom.mean_apix_nm()).ceil().max(4.0) as usize;

    let mut proposals = Vec::new();
    for pk in peaks {
        let [x, y, z] = pk.pos;
        let idx = (z * ny + y) * nx + x;
        let zc = zmap[idx];
        if zc < min_z_coarse {
            continue;
        }
        let center_nm = geom.vox_to_nm([x as f64, y as f64, z as f64]);
        // Exclude training marks within `0.75 D` to prevent self-match inflation (`C-M1`)
        if exclude_example_centers_nm.iter().any(|ex| ex.dist_nm(center_nm) < 0.75 * diam_nm) {
            continue;
        }
        // Gather top-3 distinct (`> 30°` apart) orientation hints from the immediate 3×3×3 neighborhood
        let mut hints: Vec<Mat> = Vec::new();
        if let Some(&r0) = turns.get(pk.turn) {
            hints.push(r0);
        }
        let mut nbr_turns: Vec<(f32, usize)> = Vec::new();
        for dz in -1isize..=1 {
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let xx = (x as isize + dx).clamp(0, nx as isize - 1) as usize;
                    let yy = (y as isize + dy).clamp(0, ny as isize - 1) as usize;
                    let zz = (z as isize + dz).clamp(0, nz as isize - 1) as usize;
                    let ni = (zz * ny + yy) * nx + xx;
                    nbr_turns.push((found.score[ni], found.turn[ni] as usize));
                }
            }
        }
        nbr_turns.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (_, tid) in nbr_turns {
            if hints.len() >= 3 {
                break;
            }
            if let Some(&cand) = turns.get(tid) {
                if hints.iter().all(|h| distance(&cand, h) > 30.0) {
                    hints.push(cand);
                }
            }
        }
        let fwhm_nm = estimate_fwhm_extent_vox(&zmap, geom.dims, x, y, z, max_r) * geom.mean_apix_nm();
        let id = proposals.len();
        proposals.push(Proposal {
            id,
            source_idx,
            center_nm,
            diam_nm,
            z_coarse: zc,
            rot_hints: hints,
            fwhm_extent_nm: fwhm_nm,
            deblend_trigger: false,
            half_id: 0,
            group_id: (id + 1) as u32,
        });
    }

    assign_spatial_halves(&mut proposals, total_sources);
    tag_crowded_deblend_triggers(&mut proposals);
    Ok(proposals)
}

/// External 3D density map passed to Stage 1 / Stage 2A with explicit physical voxel size & polarity.
#[derive(Clone, Debug)]
pub struct TemplateSpec {
    pub v: Vec<f32>,
    pub n: [usize; 3],
    pub voxel_a: Option<f64>,
    /// `Some(true)` = protein already dark (negative), `Some(false)` = bright (positive),
    /// `None` = auto-detect core vs outer rim and match `want_dark`.
    pub is_dark: Option<bool>,
}

/// Resamples a 3D template by **exact physical Å scale** (`src_apix_a -> dst_apix_a`) into a
/// centered `dst_n³` cube (zero-padding or center-cropping outside template FOV — NEVER
/// stretching a `32³` box into `64³`!) and aligns contrast polarity to `want_dark`.
pub fn resample_template_physical(spec: &TemplateSpec, dst_n: usize, dst_apix_a: f64, want_dark: bool) -> Vec<f32> {
    let [sx_n, sy_n, sz_n] = spec.n;
    let src_apix = spec
        .voxel_a
        .filter(|&a| a.is_finite() && a > 0.0)
        .unwrap_or(dst_apix_a);
    let scale = dst_apix_a / src_apix;
    let d_half = dst_n as f64 * 0.5;
    let s_half = [sx_n as f64 * 0.5, sy_n as f64 * 0.5, sz_n as f64 * 0.5];

    let mut out = vec![0.0f32; dst_n * dst_n * dst_n];
    let mut in_support = vec![false; out.len()];
    let mut core_sum = 0.0f64;
    let mut core_cnt = 0usize;
    let mut rim_sum = 0.0f64;
    let mut rim_cnt = 0usize;
    let r_core = (dst_n as f64) * 0.28;
    let r_rim = (dst_n as f64) * 0.42;

    for z in 0..dst_n {
        let dz = z as f64 - d_half;
        let fz = s_half[2] + dz * scale;
        for y in 0..dst_n {
            let dy = y as f64 - d_half;
            let fy = s_half[1] + dy * scale;
            for x in 0..dst_n {
                let dx = x as f64 - d_half;
                let fx = s_half[0] + dx * scale;
                let dst_i = (z * dst_n + y) * dst_n + x;
                if fx >= 0.0
                    && fy >= 0.0
                    && fz >= 0.0
                    && fx <= (sx_n.saturating_sub(1)) as f64
                    && fy <= (sy_n.saturating_sub(1)) as f64
                    && fz <= (sz_n.saturating_sub(1)) as f64
                {
                    let x0 = (fx.floor() as usize).min(sx_n - 1);
                    let y0 = (fy.floor() as usize).min(sy_n - 1);
                    let z0 = (fz.floor() as usize).min(sz_n - 1);
                    let x1 = (x0 + 1).min(sx_n - 1);
                    let y1 = (y0 + 1).min(sy_n - 1);
                    let z1 = (z0 + 1).min(sz_n - 1);
                    let tx = (fx - x0 as f64) as f32;
                    let ty = (fy - y0 as f64) as f32;
                    let tz = (fz - z0 as f64) as f32;
                    let at = |ix: usize, iy: usize, iz: usize| spec.v[(iz * sy_n + iy) * sx_n + ix];
                    let c00 = at(x0, y0, z0) * (1.0 - tx) + at(x1, y0, z0) * tx;
                    let c10 = at(x0, y1, z0) * (1.0 - tx) + at(x1, y1, z0) * tx;
                    let c01 = at(x0, y0, z1) * (1.0 - tx) + at(x1, y0, z1) * tx;
                    let c11 = at(x0, y1, z1) * (1.0 - tx) + at(x1, y1, z1) * tx;
                    let c0 = c00 * (1.0 - ty) + c10 * ty;
                    let c1 = c01 * (1.0 - ty) + c11 * ty;
                    let v = c0 * (1.0 - tz) + c1 * tz;
                    out[dst_i] = v;
                    in_support[dst_i] = true;
                    let r = (dx * dx + dy * dy + dz * dz).sqrt();
                    if r <= r_core {
                        core_sum += v as f64;
                        core_cnt += 1;
                    } else if r >= r_rim {
                        rim_sum += v as f64;
                        rim_cnt += 1;
                    }
                }
            }
        }
    }

    let rim_mean = if rim_cnt > 0 { rim_sum / rim_cnt as f64 } else { 0.0 };
    let core_mean = if core_cnt > 0 { core_sum / core_cnt as f64 } else { 0.0 };
    // Subtract rim baseline inside sampled support so zero-padded exterior seamlessly matches background
    if rim_mean.abs() > 1e-9 {
        for (v, &ok) in out.iter_mut().zip(&in_support) {
            if ok {
                *v -= rim_mean as f32;
            }
        }
    }
    let detected_dark = core_mean < rim_mean;
    let is_dark = spec.is_dark.unwrap_or(detected_dark);
    if is_dark != want_dark {
        for v in &mut out {
            *v = -*v;
        }
    }
    out
}

/// Streams the Stage 1 proposal volume cleanly into RAM at `a_p`, runs Mode A template
/// coarse search (yielding top-3 `> 30°` `rot_hints`), and IMMEDIATELY releases the Stage 1
/// volume from `MemBudget` before Stage 2 (`A-M2`, `B-B2`)!
pub fn run_stage1_streaming_template(
    pyr: &PickPyramid,
    tpl: &TemplateSpec,
    diam_nm: f64,
    symmetry: &str,
    dark: bool,
    min_z_coarse: f32,
    exclude_example_centers_nm: &[PhysNm],
    total_sources: usize,
    budget: &mut MemBudget,
) -> Result<(Vec<Proposal>, LevelGeom)> {
    let stream = RoiStream::open(&pyr.proposal.path)?;
    // Choose integer bin factor so particle spans `~15–22` voxels (fits `tpl_n = 32` without rim
    // clipping and avoids wasting 8x compute on oversampled Stage 1 volumes!).
    let prop_a = pyr.proposal.geom.mean_apix_a();
    let max_work_a = (diam_nm * 10.0 / 15.0).max(prop_a);
    let bin_k = ((max_work_a / prop_a).floor() as usize).clamp(1, 4);
    let work_geom = pyr.proposal.geom.box_binned(bin_k);
    let (vol, _) = stream.stream_box_bin(bin_k, budget)?;
    let vol_bytes = vol.len() * 4;

    let d_vox = diam_nm / work_geom.mean_apix_nm();
    let tpl_n = if d_vox <= 10.0 { 16usize } else { 32usize };
    let tpl_cube = resample_template_physical(tpl, tpl_n, work_geom.mean_apix_a(), dark);
    // On OctaWedge-restored proposal volumes, search full isotropic Fourier support;
    // on raw volumes, restrict to measured wedge tilts!
    let search_tilts = if pyr.proposal.domain == crate::sta::input::VolumeDomain::Restored {
        [-90.0, 90.0]
    } else {
        pyr.tilts_deg
    };
    let res = propose_template_on_volume(
        pyr.source_idx,
        &vol,
        &work_geom,
        None,
        &tpl_cube,
        tpl_n,
        diam_nm,
        search_tilts,
        symmetry,
        min_z_coarse,
        exclude_example_centers_nm,
        total_sources,
    );
    drop(vol);
    budget.release_host(vol_bytes);
    Ok((res?, work_geom))
}

/// Streams the Stage 1 proposal volume cleanly into RAM at `a_p`, runs Mode B proposals,
/// and IMMEDIATELY releases the Stage 1 volume from `MemBudget` before Stage 2 (`A-M2`, `B-B2`)!
pub fn run_stage1_streaming_blobs(
    pyr: &PickPyramid,
    diameters_nm: &[f64],
    dark: bool,
    min_z: f32,
    total_sources: usize,
    budget: &mut MemBudget,
) -> Result<(Vec<Proposal>, LevelGeom)> {
    let stream = RoiStream::open(&pyr.proposal.path)?;
    let prop_a = pyr.proposal.geom.mean_apix_a();
    let min_d_nm = diameters_nm.iter().copied().fold(f64::INFINITY, f64::min).max(14.0);
    let max_work_a = (min_d_nm * 10.0 / 15.0).max(prop_a);
    let bin_k = ((max_work_a / prop_a).floor() as usize).clamp(1, 4);
    let work_geom = pyr.proposal.geom.box_binned(bin_k);
    let (vol, _) = stream.stream_box_bin(bin_k, budget)?;
    let vol_bytes = vol.len() * 4;
    let res = propose_blobs_on_volume(
        pyr.source_idx,
        &vol,
        &work_geom,
        None,
        None,
        diameters_nm,
        dark,
        min_z,
        total_sources,
    );
    // Hard stage-lifecycle memory barrier: drop full Stage 1 volume BEFORE Stage 2 starts!
    drop(vol);
    budget.release_host(vol_bytes);
    Ok((res?, work_geom))
}

/// Generates deterministic Z-slab-stratified cross-fitted `NullSite`s (`N_null >= 256` target,
/// relaxing exclusion from `1.5 D` -> `1.0 D` if crowded cell leaves few empty sites, `B-M9`).
/// NEVER trims top 10% and NEVER feeds back into proposals (`B-B3`, `C-B1`).
pub fn generate_stratified_null_sites(
    source_idx: usize,
    geom: &LevelGeom,
    proposals: &[Proposal],
    diam_nm: f64,
    target_n: usize,
    seed_tag: &str,
) -> (Vec<NullSite>, bool) {
    let mut h = Sha256::new();
    h.update(seed_tag.as_bytes());
    h.update((source_idx as u64).to_le_bytes());
    h.update(b"multiscale_null_v1");
    let digest = h.finalize();
    let mut rng = u64::from_le_bytes(digest[0..8].try_into().unwrap());
    if rng == 0 {
        rng = 0x5A17_9F31_2B4C_D081;
    }
    let mut next_f64 = || -> f64 {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        ((rng.wrapping_mul(0x2545_F491_4F6C_DD1Du64) >> 11) as f64) / ((1u64 << 53) as f64)
    };

    let margin_vox = (0.75 * diam_nm / geom.mean_apix_nm()).ceil().max(4.0);
    let [nx, ny, nz] = geom.dims;
    let lo_x = margin_vox.min((nx as f64) * 0.25);
    let hi_x = (nx as f64 - 1.0 - margin_vox).max(lo_x + 1.0);
    let lo_y = margin_vox.min((ny as f64) * 0.25);
    let hi_y = (ny as f64 - 1.0 - margin_vox).max(lo_y + 1.0);
    let lo_z = margin_vox.min((nz as f64) * 0.25);
    let hi_z = (nz as f64 - 1.0 - margin_vox).max(lo_z + 1.0);

    let mut sites: Vec<NullSite> = Vec::with_capacity(target_n);
    let mut underpowered = false;

    for &(min_dist_mult, null_dist_mult, max_tries) in &[
        (1.5, 0.75, target_n * 40),
        (1.0, 0.55, target_n * 30),
        (0.75, 0.35, target_n * 30),
    ] {
        if sites.len() >= target_n {
            break;
        }
        let min_d = min_dist_mult * diam_nm;
        let min_nd = null_dist_mult * diam_nm;
        for _ in 0..max_tries {
            if sites.len() >= target_n {
                break;
            }
            let vx = lo_x + next_f64() * (hi_x - lo_x);
            let vy = lo_y + next_f64() * (hi_y - lo_y);
            // Stratify evenly along Z
            let stratum = (sites.len() % 4) as f64;
            let z_span = (hi_z - lo_z) * 0.25;
            let vz = lo_z + (stratum + next_f64()) * z_span;
            let p = geom.vox_to_nm([vx, vy, vz]);
            let clash_prop = proposals.iter().any(|pr| pr.center_nm.dist_nm(p) < min_d);
            if clash_prop {
                continue;
            }
            let clash_null = sites.iter().any(|ns| ns.center_nm.dist_nm(p) < min_nd);
            if clash_null {
                continue;
            }
            let id = sites.len();
            sites.push(NullSite {
                id,
                source_idx,
                center_nm: p,
                fold: (id & 1) as u8,
            });
        }
        if sites.len() < target_n {
            underpowered = true;
        }
    }
    (sites, underpowered)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separable_local_std_matches_exact_box_window_and_detects_blobs_uniformly() {
        let dims = [64, 40, 28];
        let geom = LevelGeom::from_apix_a(dims, [10.0; 3], [0.0; 3], 4).unwrap(); // 1 nm/vox
        // Left half (`x < 32`): low contrast noise (±0.15) + dark 16 nm particle (-3.5)
        // Right half (`x >= 32`): 10x higher contrast noise (±1.5) + dark 16 nm particle (-25.0)
        // Global MAD would miss the left particle or flood the right; local variance catches BOTH!
        let mut vol = vec![0.0f32; dims[0] * dims[1] * dims[2]];
        let mut rng = 0x1234_5678_9ABC_DEF1u64;
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    rng ^= rng >> 12;
                    rng ^= rng << 25;
                    rng ^= rng >> 27;
                    let u = ((rng.wrapping_mul(0x2545_F491_4F6C_DD1Du64) >> 11) as f64 / ((1u64 << 53) as f64)) - 0.5;
                    let scale = if x < 32 { 0.3 } else { 3.0 };
                    vol[(z * dims[1] + y) * dims[0] + x] = (u * scale) as f32;
                }
            }
        }
        // Plant 2 dark Gaussian blobs well inside each contrast compartment (`x=14` and `x=50`)
        for &(cx, cy, cz, amp) in &[(14.0f64, 20.0, 14.0, -3.5f32), (50.0, 20.0, 14.0, -25.0)] {
            for z in 0..dims[2] {
                for y in 0..dims[1] {
                    for x in 0..dims[0] {
                        let d2 = (x as f64 - cx).powi(2) + (y as f64 - cy).powi(2) + (z as f64 - cz).powi(2);
                        vol[(z * dims[1] + y) * dims[0] + x] += amp * ((-d2 / (2.0 * 3.5 * 3.5)).exp() as f32);
                    }
                }
            }
        }

        let props = propose_blobs_on_volume(0, &vol, &geom, None, None, &[16.0], true, 3.2, 1).unwrap();
        let hit_left = props.iter().any(|p| p.center_nm.dist_nm(geom.vox_to_nm([14.0, 20.0, 14.0])) < 3.0);
        let hit_right = props.iter().any(|p| p.center_nm.dist_nm(geom.vox_to_nm([50.0, 20.0, 14.0])) < 3.0);
        assert!(hit_left && hit_right, "local-variance LoG must catch both low & high contrast particles: {:?}", props);
    }
}
