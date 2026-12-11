//! Physical-scale adaptive `bin4 -> bin2` cascading inheritance pyramid,
//! guided bundle splitting inside `Env_L0`, and exact arc-length `ParentCoverageLedger` (`Pillar 0`).
//!
//! Hardened per Tri-Party Stage 4 Final Specification (`04_final_design.md` §3):
//! - Unified half-voxel physical coordinate contract: `p_nm = origin_nm + (vox + 0.5) * apix_nm`.
//! - Zero activation dead zones: Native pass (`ScaleOrigin::Native`, full 136 directions) ALWAYS runs
//!   on `[6.0, 22.0] Å/px`, preserving 100% of `70°` Arp2/3 branches & crossing filaments.
//! - When `6.0 < a_0 <= 11.5 Å/px` (e.g. `Nav42` at `7.63 Å/px`), runs `2×` coarse prior (`~15 Å/px`)
//!   to extract `CoarseTrunks`, `Env_L0` (`<= 12 nm`), and `Dir_L0`, then unions a Bonferroni-calibrated
//!   guided bundle-split pass (`ScaleOrigin::CoarsePriorSplit`, `>= 6.5 nm` transverse separation)
//!   strictly verified on the native-resolution high-pass `VerifyField`.
//! - Exact 4 nm arc-length `ParentCoverageLedger`: resolved intervals count ONLY child `SingleFilament`
//!   tracks (zero double-counting); contiguous unresolved intervals `>= 24 nm` are recorded explicitly as
//!   `TrackKind::UnresolvedBundle` (`ScaleOrigin::CoarseInherited`) and strictly excluded from single-
//!   filament counts, bridge endpoints, and `tmv dock` / `tmv sta`.

use std::collections::HashMap;

use rayon::prelude::*;

use super::bridge::{
    nm_to_vox, DetectedTrack, ParentCoverageInterval, ScaleOrigin, TrackKind,
};
use super::rods::{trace_filament_polylines, FilamentEvidenceField, ThinFilamentTrack, TraceConfig};

/// Physical-scale pyramid execution route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleRoute {
    /// Native spacing `11.5 < a_0 <= 22.0 Å/px` (e.g. `DS-10002`, `Nav34`): Native full-136° only.
    NativeOnly,
    /// Fine spacing `6.0 < a_0 <= 11.5 Å/px` (e.g. `Nav42` at `7.63 Å/px`): `2×` coarse prior + native split union.
    CoarsePriorAndNativeSplit,
    /// Ultra-fine `bin1` spacing `a_0 <= 6.0 Å/px`: bin to `bin2` detection base (`7.5–11.5 Å/px`) + coarse prior.
    BinToFineBaseThenCoarsePrior { base_bin: usize },
}

/// Selects the legal, dead-zone-free physical scale route from native voxel spacing `apix_a`.
pub fn select_scale_route(apix_a: [f32; 3]) -> ScaleRoute {
    let mean_a = (apix_a[0] + apix_a[1] + apix_a[2]) / 3.0;
    if mean_a > 11.5 {
        ScaleRoute::NativeOnly
    } else if mean_a > 6.0 {
        ScaleRoute::CoarsePriorAndNativeSplit
    } else {
        // Choose integer bin (2 or 4) landing in [7.0, 12.0] Å/px
        let b = if mean_a * 2.0 >= 6.5 { 2 } else { 4 };
        ScaleRoute::BinToFineBaseThenCoarsePrior { base_bin: b }
    }
}

/// Exact `k×k×k` box-average downsample preserving half-voxel physical origin (`origin_a` unchanged,
/// `apix_a` multiplied by `k`, odd trailing border truncated cleanly and returned in `crop_end_vox`).
pub fn box_bin_volume(
    vol: &[f32],
    dims: [usize; 3],
    apix_a: [f32; 3],
    k: usize,
) -> (Vec<f32>, [usize; 3], [f32; 3], [usize; 3]) {
    let k = k.max(1);
    if k == 1 {
        return (vol.to_vec(), dims, apix_a, [0, 0, 0]);
    }
    let [nx, ny, nz] = dims;
    let bx = (nx / k).max(1);
    let by = (ny / k).max(1);
    let bz = (nz / k).max(1);
    let crop_end = [nx - bx * k, ny - by * k, nz - bz * k];
    let inv = 1.0f32 / (k * k * k) as f32;
    let mut out = vec![0.0f32; bx * by * bz];
    out.par_chunks_mut(bx * by).enumerate().for_each(|(z, plane)| {
        let z0 = z * k;
        for y in 0..by {
            let y0 = y * k;
            let dst_row = y * bx;
            for x in 0..bx {
                let x0 = x * k;
                let mut s = 0.0f32;
                for dz in 0..k {
                    let src_z = (z0 + dz) * ny;
                    for dy in 0..k {
                        let src_row = (src_z + y0 + dy) * nx + x0;
                        for dx in 0..k {
                            s += vol[src_row + dx];
                        }
                    }
                }
                plane[dst_row + x] = s * inv;
            }
        }
    });
    let binned_apix = [
        apix_a[0] * k as f32,
        apix_a[1] * k as f32,
        apix_a[2] * k as f32,
    ];
    (out, [bx, by, bz], binned_apix, crop_end)
}

/// Exact `k×k×k` boolean mask OR-downsample matching `box_bin_volume` geometry.
pub fn box_bin_mask_any(mask: &[bool], dims: [usize; 3], k: usize) -> (Vec<bool>, [usize; 3]) {
    let k = k.max(1);
    if k == 1 {
        return (mask.to_vec(), dims);
    }
    let [nx, ny, nz] = dims;
    let bx = (nx / k).max(1);
    let by = (ny / k).max(1);
    let bz = (nz / k).max(1);
    let mut out = vec![false; bx * by * bz];
    out.par_chunks_mut(bx * by).enumerate().for_each(|(z, plane)| {
        let z0 = z * k;
        for y in 0..by {
            let y0 = y * k;
            let dst_row = y * bx;
            for x in 0..bx {
                let x0 = x * k;
                let mut any = false;
                'outer: for dz in 0..k {
                    let src_z = (z0 + dz) * ny;
                    for dy in 0..k {
                        let src_row = (src_z + y0 + dy) * nx + x0;
                        for dx in 0..k {
                            if mask[src_row + dx] {
                                any = true;
                                break 'outer;
                            }
                        }
                    }
                }
                plane[dst_row + x] = any;
            }
        }
    });
    (out, [bx, by, bz])
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

#[inline]
fn normalize3(a: [f32; 3]) -> [f32; 3] {
    let l = norm3(a);
    if l > 1e-6 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [1.0, 0.0, 0.0]
    }
}

/// Resamples a physical nm polyline uniformly at `step_nm`, returning `(pts_nm, tangents, s_vals_nm)`.
fn resample_polyline_nm(pts_nm: &[[f32; 3]], step_nm: f32) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<f32>) {
    if pts_nm.len() < 2 {
        return (pts_nm.to_vec(), vec![[1.0, 0.0, 0.0]; pts_nm.len()], vec![0.0; pts_nm.len()]);
    }
    let mut cum = vec![0.0f32; pts_nm.len()];
    for i in 1..pts_nm.len() {
        cum[i] = cum[i - 1] + norm3(sub3(pts_nm[i], pts_nm[i - 1]));
    }
    let total = *cum.last().unwrap();
    if total < 1e-4 {
        return (vec![pts_nm[0]], vec![[1.0, 0.0, 0.0]], vec![0.0]);
    }
    let n_samp = ((total / step_nm.max(0.5)).ceil() as usize).max(1) + 1;
    let mut out_p = Vec::with_capacity(n_samp);
    let mut out_s = Vec::with_capacity(n_samp);
    let mut seg = 0usize;
    for k in 0..n_samp {
        let s = (k as f32 * step_nm).min(total);
        while seg + 1 < cum.len() - 1 && cum[seg + 1] < s {
            seg += 1;
        }
        let s0 = cum[seg];
        let s1 = cum[seg + 1];
        let t = if (s1 - s0) > 1e-6 {
            ((s - s0) / (s1 - s0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let p0 = pts_nm[seg];
        let p1 = pts_nm[seg + 1];
        out_p.push([
            p0[0] + (p1[0] - p0[0]) * t,
            p0[1] + (p1[1] - p0[1]) * t,
            p0[2] + (p1[2] - p0[2]) * t,
        ]);
        out_s.push(s);
    }
    let mut out_t = Vec::with_capacity(out_p.len());
    for i in 0..out_p.len() {
        let prev = out_p[i.saturating_sub(1)];
        let next = out_p[(i + 1).min(out_p.len() - 1)];
        out_t.push(normalize3(sub3(next, prev)));
    }
    (out_p, out_t, out_s)
}

/// Rasterizes `CoarseTrunks` onto the fine evidence grid to construct:
/// - `env_mask`: true within `env_radius_nm` (default `12.0 nm`) of any coarse trunk;
/// - `dir_field`: nearest coarse trunk tangent `[f32; 3]` inside `env_mask`;
/// - `curved_mask`: true where coarse trunk curvature satisfies `|κ| * 18 nm > 0.3` (widens cone to `±35°`).
pub struct CoarsePriorField {
    pub env_mask: Vec<bool>,
    pub dir_field: Vec<[f32; 3]>,
    pub curved_mask: Vec<bool>,
}

pub fn build_coarse_prior_field(
    coarse_trunks: &[DetectedTrack],
    fine_dims: [usize; 3],
    fine_apix_nm: [f32; 3],
    origin_nm: [f32; 3],
    env_radius_nm: f32,
) -> CoarsePriorField {
    let [nx, ny, nz] = fine_dims;
    let total = nx * ny * nz;
    let mut env_mask = vec![false; total];
    let mut dir_field = vec![[0.0f32; 3]; total];
    let mut curved_mask = vec![false; total];
    let mut best_d2 = vec![f32::INFINITY; total];

    let rx = (env_radius_nm / fine_apix_nm[0]).ceil() as isize;
    let ry = (env_radius_nm / fine_apix_nm[1]).ceil() as isize;
    let rz = (env_radius_nm / fine_apix_nm[2]).ceil() as isize;
    let r2_max = env_radius_nm * env_radius_nm;

    for tr in coarse_trunks {
        let (pts, tans, _s) = resample_polyline_nm(&tr.points_nm, 3.0);
        if pts.len() < 2 {
            continue;
        }
        for i in 0..pts.len() {
            let p_nm = pts[i];
            let t = tans[i];
            // Local curvature estimate from ±12 nm neighbors (step = 3 nm -> ±4 indices)
            let t_prev = tans[i.saturating_sub(4)];
            let t_next = tans[(i + 4).min(tans.len() - 1)];
            let d_ang = dot3(t_prev, t_next).abs().clamp(0.0, 1.0).acos();
            let span_nm = ((i + 4).min(tans.len() - 1) - i.saturating_sub(4)) as f32 * 3.0;
            let kappa = if span_nm > 1.0 { d_ang / span_nm } else { 0.0 };
            let is_curved = kappa * 18.0 > 0.30;

            let vox = nm_to_vox(p_nm, fine_apix_nm, origin_nm);
            let cx = vox[0].round() as isize;
            let cy = vox[1].round() as isize;
            let cz = vox[2].round() as isize;
            for dz in -rz..=rz {
                let zz = cz + dz;
                if zz < 0 || zz >= nz as isize {
                    continue;
                }
                let dz_nm = (zz as f32 - vox[2]) * fine_apix_nm[2];
                for dy in -ry..=ry {
                    let yy = cy + dy;
                    if yy < 0 || yy >= ny as isize {
                        continue;
                    }
                    let dy_nm = (yy as f32 - vox[1]) * fine_apix_nm[1];
                    for dx in -rx..=rx {
                        let xx = cx + dx;
                        if xx < 0 || xx >= nx as isize {
                            continue;
                        }
                        let dx_nm = (xx as f32 - vox[0]) * fine_apix_nm[0];
                        let d2 = dx_nm * dx_nm + dy_nm * dy_nm + dz_nm * dz_nm;
                        if d2 <= r2_max {
                            let idx = (zz as usize * ny + yy as usize) * nx + xx as usize;
                            if d2 < best_d2[idx] {
                                best_d2[idx] = d2;
                                env_mask[idx] = true;
                                dir_field[idx] = t;
                                curved_mask[idx] = is_curved;
                            }
                        }
                    }
                }
            }
        }
    }

    CoarsePriorField {
        env_mask,
        dir_field,
        curved_mask,
    }
}

/// Runs the Bonferroni-calibrated guided bundle-split pass inside `Env_L0` along `Dir_L0`,
/// returning ONLY genuinely new split strands (`ScaleOrigin::CoarsePriorSplit`) separated from
/// existing `Native` strands by `>= 6.5 nm` transverse clearance and independently verified on the
/// fine-resolution `verify_filt`!
///
/// Crucially:
/// - Does NOT suppress or alter the full-136° `Native` pass (so 70° Arp2/3 branches & crossers survive 100%).
/// - Can be directly tested with a Transplanted-`Env_L0` Null (real `CoarsePriorField` overlaid on `null42`)
///   to prove 0 phantom split tracks!
pub fn extract_coarse_prior_splits(
    fine_ev: &FilamentEvidenceField,
    native_tracks_ev_grid: &[ThinFilamentTrack],
    prior: &CoarsePriorField,
    base_cfg: &TraceConfig,
    next_track_id: u32,
) -> Vec<ThinFilamentTrack> {
    extract_guided_splits_with_params(
        fine_ev,
        native_tracks_ev_grid,
        prior,
        base_cfg,
        next_track_id,
        5.2,
        0.60,
        4.25,
        0.65,
        5.65,
    )
}

/// Level-2 (`bin2 -> bin1`) high-frequency residual split pass inside `Env_L1` along `Dir_L1`:
/// masks out already-detected L1 tracks with a tight `4.4 nm` exclusion tube and accepts ONLY
/// genuinely new high-frequency strands (`ScaleOrigin::FineResidual`) independently verified on
/// the native `bin1` disjoint-block `verify_filt` with conservative Bonferroni floors (`z_seed >= 4.40`,
/// `min_verified_z >= 5.80`).
pub fn extract_fine_residual_splits(
    bin1_ev: &FilamentEvidenceField,
    l1_tracks_ev_grid: &[ThinFilamentTrack],
    prior_l1: &CoarsePriorField,
    base_cfg: &TraceConfig,
    next_track_id: u32,
) -> Vec<ThinFilamentTrack> {
    extract_guided_splits_with_params(
        bin1_ev,
        l1_tracks_ev_grid,
        prior_l1,
        base_cfg,
        next_track_id,
        5.0,
        0.50,
        4.40,
        0.55,
        5.80,
    )
}

#[allow(clippy::too_many_arguments)]
fn extract_guided_splits_with_params(
    fine_ev: &FilamentEvidenceField,
    existing_tracks_ev_grid: &[ThinFilamentTrack],
    prior: &CoarsePriorField,
    base_cfg: &TraceConfig,
    next_track_id: u32,
    sep_r_nm: f32,
    dz_seed: f32,
    min_z_seed: f32,
    dz_ver: f32,
    min_ver_z: f32,
) -> Vec<ThinFilamentTrack> {
    let total = fine_ev.dims[0] * fine_ev.dims[1] * fine_ev.dims[2];
    if !prior.env_mask.iter().any(|&b| b) {
        return Vec::new();
    }

    // Build exclusion mask masking out existing tracks to enforce clean transverse separation
    let mut split_excl = fine_ev.excl.clone();
    let [nx, ny, nz] = fine_ev.dims;
    let inv_ax = 1.0 / fine_ev.apix_nm[0];
    let inv_ay = 1.0 / fine_ev.apix_nm[1];
    let inv_az = 1.0 / fine_ev.apix_nm[2];
    let sep_r = sep_r_nm;
    let sep_r2 = sep_r * sep_r;
    let rx = (sep_r * inv_ax).ceil() as isize;
    let ry = (sep_r * inv_ay).ceil() as isize;
    let rz = (sep_r * inv_az).ceil() as isize;

    for tr in existing_tracks_ev_grid {
        for &pt in &tr.points_vox {
            let cx = pt[0].round() as isize;
            let cy = pt[1].round() as isize;
            let cz = pt[2].round() as isize;
            for dz in -rz..=rz {
                let zz = cz + dz;
                if zz < 0 || zz >= nz as isize { continue; }
                let dz_nm = (zz as f32 - pt[2]) * fine_ev.apix_nm[2];
                for dy in -ry..=ry {
                    let yy = cy + dy;
                    if yy < 0 || yy >= ny as isize { continue; }
                    let dy_nm = (yy as f32 - pt[1]) * fine_ev.apix_nm[1];
                    for dx in -rx..=rx {
                        let xx = cx + dx;
                        if xx < 0 || xx >= nx as isize { continue; }
                        let dx_nm = (xx as f32 - pt[0]) * fine_ev.apix_nm[0];
                        if dx_nm * dx_nm + dy_nm * dy_nm + dz_nm * dz_nm <= sep_r2 {
                            split_excl[(zz as usize * ny + yy as usize) * nx + xx as usize] = true;
                        }
                    }
                }
            }
        }
    }

    // Build cone-gated evidence field inside `Env`:
    // Only voxels inside `env_mask` whose fine orientation aligns with `Dir` within ±18°
    // (or ±35° where curved) retain score; outside `env_mask` score = 0 so tracing stays inside bundle!
    let cos18 = 18.0f32.to_radians().cos();
    let cos35 = 35.0f32.to_radians().cos();
    let mut split_score = vec![0.0f32; total];
    let mut split_dir1 = vec![[0.0f32; 3]; total];
    split_score
        .par_iter_mut()
        .zip(split_dir1.par_iter_mut())
        .enumerate()
        .for_each(|(i, (sc_out, d_out))| {
            if !prior.env_mask[i] || split_excl[i] {
                return;
            }
            let p_dir = prior.dir_field[i];
            let min_cos = if prior.curved_mask[i] { cos35 } else { cos18 };
            let d1 = fine_ev.dir1[i];
            let d2 = fine_ev.dir2[i];
            if dot3(d1, p_dir).abs() >= min_cos {
                *sc_out = fine_ev.score[i];
                *d_out = d1;
            } else if norm3(d2) > 0.5 && dot3(d2, p_dir).abs() >= min_cos {
                *sc_out = fine_ev.score[i] * 0.92;
                *d_out = d2;
            }
        });

    let split_ev = FilamentEvidenceField {
        dims: fine_ev.dims,
        apix_nm: fine_ev.apix_nm,
        score: split_score,
        ridge: fine_ev.ridge.clone(),
        dir1: split_dir1,
        dir2: vec![[0.0; 3]; total],
        verify_filt: fine_ev.verify_filt.clone(),
        verify_block_sd: fine_ev.verify_block_sd,
        neural_primary: fine_ev.neural_primary,
        excl: split_excl,
    };

    // Conservative Bonferroni-calibrated reduction (136 -> ~7 dirs inside ~5% Env):
    // strictly validated on Transplanted-Env Null = 0!
    // Keep claim_r_nm >= 5.4 nm on bin1 so a single 7 nm F-actin strand cannot spawn Z-flank twins!
    let mut split_cfg = *base_cfg;
    split_cfg.z_seed = (base_cfg.z_seed - dz_seed).max(min_z_seed);
    split_cfg.min_verified_z = (base_cfg.min_verified_z - dz_ver).max(min_ver_z);
    split_cfg.claim_r_nm = base_cfg.claim_r_nm.max(if sep_r_nm <= 5.0 { 5.4 } else { 4.5 });

    let (_mask, mut split_tracks) = trace_filament_polylines(&split_ev, &split_cfg);
    for (k, tr) in split_tracks.iter_mut().enumerate() {
        tr.id = next_track_id + k as u32;
    }
    split_tracks
}

/// Computes the exact 4 nm arc-length `ParentCoverageLedger` reconciling coarse parent trunks
/// against resolved fine child tracks (`Native` + `CoarsePriorSplit`).
///
/// Returns:
/// - `intervals`: exact partition of every parent trunk into resolved (`child_track_ids` non-empty)
///   and unresolved intervals;
/// - `child_parent_map`: `child_track_id -> parent_trunk_id` for tagging child provenance;
/// - `unresolved_bundles`: contiguous uncovered parent segments `>= 24 nm` explicitly typed as
///   `TrackKind::UnresolvedBundle` + `ScaleOrigin::CoarseInherited` (never double-counted, never
///   mixed into single-filament counts, bridges, or STA/docking!).
pub fn reconcile_parent_child_coverage(
    coarse_trunks: &[DetectedTrack],
    child_tracks: &[DetectedTrack],
    coarse_apix_nm: f32,
    fine_apix_nm: [f32; 3],
    origin_nm: [f32; 3],
    next_id_start: u32,
) -> (
    Vec<ParentCoverageInterval>,
    HashMap<u32, u32>,
    Vec<DetectedTrack>,
) {
    let lat_tol_nm = 8.0f32.max(1.5 * coarse_apix_nm);
    let step_nm = 4.0f32;
    let min_child_overlap_pts = 4usize; // 4 * 4 nm = 16 nm contiguous overlap
    let min_unresolved_nm = 24.0f32;

    // Pre-resample child tracks at 4 nm with tangents
    let mut child_pts: Vec<(u32, Vec<[f32; 3]>, Vec<[f32; 3]>)> = Vec::with_capacity(child_tracks.len());
    for ch in child_tracks {
        if ch.kind != TrackKind::SingleFilament || ch.points_nm.len() < 2 {
            continue;
        }
        let (p, t, _) = resample_polyline_nm(&ch.points_nm, step_nm);
        child_pts.push((ch.id, p, t));
    }

    let mut intervals: Vec<ParentCoverageInterval> = Vec::new();
    let mut child_parent_votes: HashMap<u32, HashMap<u32, usize>> = HashMap::new();
    let mut unresolved_bundles: Vec<DetectedTrack> = Vec::new();
    let mut next_id = next_id_start;

    for parent in coarse_trunks {
        let (p_pts, p_tans, p_s) = resample_polyline_nm(&parent.points_nm, step_nm);
        let m = p_pts.len();
        if m < 2 {
            continue;
        }

        // For each child track, find which sample indices along `parent` it matches
        let mut point_children: Vec<Vec<u32>> = vec![Vec::new(); m];
        for (cid, c_pts, c_tans) in &child_pts {
            let mut matched = vec![false; m];
            for i in 0..m {
                let pp = p_pts[i];
                let pt = p_tans[i];
                for j in 0..c_pts.len() {
                    if dot3(pt, c_tans[j]).abs() < 0.85 {
                        continue;
                    }
                    let d = sub3(c_pts[j], pp);
                    let along = dot3(d, pt);
                    if along.abs() > step_nm * 1.5 {
                        continue;
                    }
                    let lat = norm3(sub3(d, [pt[0] * along, pt[1] * along, pt[2] * along]));
                    if lat <= lat_tol_nm {
                        matched[i] = true;
                        break;
                    }
                }
            }
            // Enforce contiguous overlap >= 16 nm (4 samples) so transient crossings don't falsely claim coverage
            let mut i = 0usize;
            while i < m {
                if !matched[i] {
                    i += 1;
                    continue;
                }
                let start = i;
                while i < m && matched[i] {
                    i += 1;
                }
                if i - start >= min_child_overlap_pts {
                    for k in start..i {
                        point_children[k].push(*cid);
                    }
                    *child_parent_votes
                        .entry(*cid)
                        .or_default()
                        .entry(parent.id)
                        .or_insert(0) += i - start;
                }
            }
        }

        for list in &mut point_children {
            list.sort_unstable();
            list.dedup();
        }

        // Group adjacent points with identical child sets into clean arc-length intervals
        let mut i = 0usize;
        while i < m {
            let start = i;
            let key = point_children[start].clone();
            while i < m && point_children[i] == key {
                i += 1;
            }
            let s0 = p_s[start];
            let s1 = p_s[(i - 1).min(m - 1)];
            if s1 > s0 {
                intervals.push(ParentCoverageInterval {
                    parent_trunk_id: parent.id,
                    s0_nm: s0,
                    s1_nm: s1,
                    child_track_ids: key.clone(),
                });
            }
            // Contiguous unresolved interval >= 24 nm -> explicit `TrackKind::UnresolvedBundle`!
            if key.is_empty() && (s1 - s0) >= min_unresolved_nm {
                let seg_nm: Vec<[f32; 3]> = p_pts[start..i].to_vec();
                let seg_vox: Vec<[f32; 3]> = seg_nm
                    .iter()
                    .map(|&p| nm_to_vox(p, fine_apix_nm, origin_nm))
                    .collect();
                unresolved_bundles.push(DetectedTrack {
                    id: next_id,
                    kind: TrackKind::UnresolvedBundle,
                    scale_origin: ScaleOrigin::CoarseInherited,
                    parent_trunk_id: Some(parent.id),
                    points_vox: seg_vox,
                    points_nm: seg_nm,
                    length_nm: s1 - s0,
                    mean_score: parent.mean_score,
                    verified_z: parent.verified_z,
                });
                next_id += 1;
            }
        }
    }

    let mut child_parent_map: HashMap<u32, u32> = HashMap::new();
    for (cid, votes) in child_parent_votes {
        if let Some((&best_pid, _)) = votes
            .iter()
            .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)))
        {
            child_parent_map.insert(cid, best_pid);
        }
    }

    (intervals, child_parent_map, unresolved_bundles)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::bridge::vox_to_nm;

    #[test]
    fn half_voxel_coordinate_round_trip_on_odd_dims_and_off_origin() {
        let fine_apix_a = [7.626f32, 7.626, 7.626];
        let origin_nm = [123.45f32, -67.89, 12.34];
        let fine_apix_nm = [fine_apix_a[0] * 0.1; 3];

        // Odd dims 65 x 67 x 33 -> exact 2x box-bin gives 32 x 33 x 16, crop_end = [1, 1, 1]
        let fine_dims = [65, 67, 33];
        let vol = vec![1.0f32; fine_dims[0] * fine_dims[1] * fine_dims[2]];
        let (_bvol, bdims, bapix_a, crop) = box_bin_volume(&vol, fine_dims, fine_apix_a, 2);
        assert_eq!(bdims, [32, 33, 16]);
        assert_eq!(crop, [1, 1, 1]);
        let coarse_apix_nm = [bapix_a[0] * 0.1; 3];

        // A coarse voxel center (10, 12, 5) MUST map to exact fine voxel center (20.5, 24.5, 10.5)
        // and round-trip back to (10.0, 12.0, 5.0) with < 1e-4 nm error!
        let p_nm = vox_to_nm([10.0, 12.0, 5.0], coarse_apix_nm, origin_nm);
        let fine_vox = nm_to_vox(p_nm, fine_apix_nm, origin_nm);
        assert!((fine_vox[0] - 20.5).abs() < 1e-4);
        assert!((fine_vox[1] - 24.5).abs() < 1e-4);
        assert!((fine_vox[2] - 10.5).abs() < 1e-4);

        let p_nm_back = vox_to_nm(fine_vox, fine_apix_nm, origin_nm);
        let coarse_vox_back = nm_to_vox(p_nm_back, coarse_apix_nm, origin_nm);
        for d in 0..3 {
            assert!((p_nm_back[d] - p_nm[d]).abs() < 1e-4);
            assert!((coarse_vox_back[d] - [10.0, 12.0, 5.0][d]).abs() < 1e-4);
        }
    }

    #[test]
    fn parent_coverage_ledger_splits_middle_1_to_2_and_isolates_unresolved_ends() {
        // Codex B1 exact fixture:
        // One 200 nm coarse trunk (x = 0..200 nm, y = 50 nm, z = 20 nm).
        // Middle 100 nm (x = 50..150 nm) splits into TWO child single filaments (y = 45 nm & y = 55 nm).
        // Both ends (0..50 nm and 150..200 nm) remain unresolved!
        let apix_nm = [1.0f32; 3];
        let origin_nm = [0.0f32; 3];
        let make_line = |id, x0: usize, x1: usize, y: f32, kind, orig| {
            let pts_nm: Vec<[f32; 3]> = (x0..=x1).step_by(4).map(|x| [x as f32, y, 20.0]).collect();
            let pts_vox: Vec<[f32; 3]> = pts_nm.iter().map(|&p| nm_to_vox(p, apix_nm, origin_nm)).collect();
            DetectedTrack {
                id,
                kind,
                scale_origin: orig,
                parent_trunk_id: None,
                points_vox: pts_vox,
                points_nm: pts_nm,
                length_nm: (x1 - x0) as f32,
                mean_score: 6.0,
                verified_z: 7.0,
            }
        };
        let parent = make_line(100, 0, 200, 50.0, TrackKind::UnresolvedBundle, ScaleOrigin::CoarseInherited);
        let child1 = make_line(1, 50, 150, 45.0, TrackKind::SingleFilament, ScaleOrigin::Native);
        let child2 = make_line(2, 50, 150, 55.0, TrackKind::SingleFilament, ScaleOrigin::CoarsePriorSplit);

        let (intervals, map, unresolved) = reconcile_parent_child_coverage(
            &[parent],
            &[child1, child2],
            1.5,
            apix_nm,
            origin_nm,
            200,
        );

        assert_eq!(map.get(&1), Some(&100));
        assert_eq!(map.get(&2), Some(&100));
        // Middle resolved interval must record BOTH children (1-to-many)!
        assert!(
            intervals.iter().any(|iv| iv.child_track_ids == vec![1, 2] && (iv.s1_nm - iv.s0_nm) >= 90.0),
            "expected resolved middle interval covering both children, got {intervals:?}"
        );
        // Both ~48 nm ends must be preserved explicitly as `UnresolvedBundle`, zero middle overlap!
        assert_eq!(unresolved.len(), 2, "expected 2 unresolved end segments, got {unresolved:?}");
        for ub in &unresolved {
            assert_eq!(ub.kind, TrackKind::UnresolvedBundle);
            assert_eq!(ub.scale_origin, ScaleOrigin::CoarseInherited);
            assert_eq!(ub.parent_trunk_id, Some(100));
            assert!(ub.length_nm >= 40.0 && ub.length_nm <= 56.0);
        }
    }

    #[test]
    fn scale_routing_has_zero_dead_zone_across_all_cryo_et_spacings() {
        assert_eq!(select_scale_route([13.48; 3]), ScaleRoute::NativeOnly); // DS-10002
        assert_eq!(select_scale_route([15.25; 3]), ScaleRoute::NativeOnly); // Nav34
        assert_eq!(select_scale_route([7.626; 3]), ScaleRoute::CoarsePriorAndNativeSplit); // Nav42
        assert_eq!(
            select_scale_route([3.813; 3]),
            ScaleRoute::BinToFineBaseThenCoarsePrior { base_bin: 2 } // Nav42 bin1
        );
    }

    #[test]
    fn phase0_transplanted_env_l0_prior_onto_pure_noise_produces_zero_phantom_splits() {
        // Fixture C (Claude B4 / Codex M1): Transplant a real straight `CoarsePriorField` (`Env_L0`/`Dir_L0`)
        // onto pure zero-mean noise -> guided bundle-split pass MUST yield ZERO phantom tracks!
        let dims = [96, 96, 36];
        let apix_a = [9.5f32; 3];
        let apix_nm = [0.95f32; 3];
        let total = dims[0] * dims[1] * dims[2];
        let mut st = 0x1234_5678u64;
        let mut lcg = || -> f32 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32) / (u32::MAX as f32) - 0.5
        };
        let mut noise = vec![0.0f32; total];
        for v in &mut noise {
            *v = (lcg() + lcg() + lcg() + lcg()) * 1.3;
        }
        let excl = vec![false; total];
        let empty_mt = vec![false; total];
        let ev = super::super::rods::build_classical_evidence_public(&noise, dims, apix_a, &excl, &empty_mt)
            .expect("classical evidence on noise");

        // Transplant 3 synthetic coarse trunks spanning the noise volume
        let mut trunks = Vec::new();
        for (ti, &y_nm) in [24.0f32, 46.0, 68.0].iter().enumerate() {
            let pts_nm: Vec<[f32; 3]> = (8..=80).step_by(4).map(|x| [x as f32, y_nm, 17.0]).collect();
            let pts_vox: Vec<[f32; 3]> = pts_nm.iter().map(|&p| nm_to_vox(p, apix_nm, [0.0; 3])).collect();
            trunks.push(DetectedTrack {
                id: 100 + ti as u32,
                kind: TrackKind::UnresolvedBundle,
                scale_origin: ScaleOrigin::CoarseInherited,
                parent_trunk_id: None,
                points_vox: pts_vox,
                points_nm: pts_nm,
                length_nm: 72.0,
                mean_score: 6.0,
                verified_z: 7.0,
            });
        }
        let prior = build_coarse_prior_field(&trunks, ev.dims, ev.apix_nm, [0.0; 3], 12.0);
        let splits = extract_coarse_prior_splits(&ev, &[], &prior, &TraceConfig::for_spacing(true), 1);
        assert_eq!(
            splits.len(),
            0,
            "Transplanted Env_L0/Dir_L0 onto pure noise MUST produce 0 phantom split tracks, got {}",
            splits.len()
        );
    }

    #[test]
    fn bin1_three_level_pyramid_zero_fp_on_pure_noise_and_runs_all_levels() {
        // Pure bin1 (3.813 Å/px) Gaussian noise volume (128x128x48 = 48.8x48.8x18.3 nm):
        // default PyramidMode::Auto routes through ScaleRoute::BinToFineBaseThenCoarsePrior { base_bin: 2 }
        // (L0 bin4 -> L1 bin2 -> L2 bin1) and MUST produce 0 false positives!
        let dims = [128, 128, 48];
        let apix_a = [3.813f32; 3];
        let total = dims[0] * dims[1] * dims[2];
        let mut st = 0x9E37_79B9_7F4A_7C15u64;
        let mut lcg = || -> f32 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32) / (u32::MAX as f32) - 0.5
        };
        let mut noise = vec![0.0f32; total];
        for v in &mut noise {
            *v = (lcg() + lcg() + lcg() + lcg()) * 1.3;
        }
        let excl = vec![false; total];
        let mt = vec![false; total];
        let opts = super::super::rods::ThinFilamentOpts::default();
        let (mask, tracks, _tag, graph) =
            super::super::rods::detect_thin_filaments_with_opts(&noise, dims, apix_a, &excl, &mt, &opts);
        assert_eq!(tracks.len(), 0, "bin1 3-level pyramid on pure noise must yield 0 tracks, got {}", tracks.len());
        assert_eq!(graph.tracks.len(), 0);
        assert!(!mask.iter().any(|&b| b));
    }

    #[test]
    fn bin1_three_level_pyramid_recovers_parallel_bundle_with_coarse_trunks() {
        // Synthetic bin1 (4.0 Å/px) volume (288x192x80 = 115.2x76.8x32.0 nm) with realistic cryo-ET
        // bin1 SNR (bin1 voxel SNR ~1.2 -> bin2 ~3.0 -> bin4 ~6.5) and 3 parallel 7 nm F-actin rods
        // spaced 10.5 nm apart in Y (y = 28.0, 38.5, 49.0 nm), z = 16.0 nm, x = 8..108 nm.
        // Verifies the default bin1 3-level pyramid (L0 bin4 -> L1 bin2 -> L2 bin1) activates
        // CoarseTrunks AND recovers physical single filaments in native bin1 coordinates!
        let dims = [288, 192, 80];
        let apix_a = [4.0f32; 3];
        let apix_nm = [0.4f32; 3];
        let [nx, ny, nz] = dims;
        let total = nx * ny * nz;
        let mut st = 0x517C_C1B7_2722_0A95u64;
        let mut lcg = || -> f32 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32) / (u32::MAX as f32) - 0.5
        };
        let mut vol = vec![0.0f32; total];
        for z in 0..nz {
            let z_nm = (z as f32 + 0.5) * apix_nm[2];
            for y in 0..ny {
                let y_nm = (y as f32 + 0.5) * apix_nm[1];
                for x in 0..nx {
                    let x_nm = (x as f32 + 0.5) * apix_nm[0];
                    // Realistic bin1 Gaussian noise (SD ~ 1.45 -> bin4 SD ~ 0.18, never saturating tanh(4.5)!)
                    let mut sig = (lcg() + lcg() + lcg() + lcg()) * 2.5;
                    if (8.0..=108.0).contains(&x_nm) {
                        for &yc in &[28.0f32, 38.5, 49.0] {
                            let dy = y_nm - yc;
                            let dz = z_nm - 16.0;
                            let r2 = dy * dy + dz * dz;
                            sig += 2.2 * (-r2 / (2.0 * 2.1 * 2.1)).exp();
                        }
                    }
                    vol[(z * ny + y) * nx + x] = sig;
                }
            }
        }
        let excl = vec![false; total];
        let mt = vec![false; total];
        let opts = super::super::rods::ThinFilamentOpts::default();
        let (_mask, tracks, _tag, graph) =
            super::super::rods::detect_thin_filaments_with_opts(&vol, dims, apix_a, &excl, &mt, &opts);
        let details: Vec<_> = graph.tracks.iter().map(|t| {
            let my: f32 = t.points_nm.iter().map(|p| p[1]).sum::<f32>() / t.points_nm.len().max(1) as f32;
            let mz: f32 = t.points_nm.iter().map(|p| p[2]).sum::<f32>() / t.points_nm.len().max(1) as f32;
            (t.id, t.kind, t.scale_origin, t.length_nm as i32, (my * 10.0).round() / 10.0, (mz * 10.0).round() / 10.0)
        }).collect();
        eprintln!(
            "[bin1_pyramid_test] coarse_trunks={} single_tracks={} details={:?}",
            graph.coarse_trunks.len(),
            tracks.len(),
            details
        );
        // Native bin2 recovers the 2 outer strands (y=28.0, 49.0 nm) and bin1 L2 FineResidual
        // MUST split the tightly-packed middle strand (y=38.5 nm) without spawning Z-flank twins!
        assert_eq!(
            tracks.len(),
            3,
            "bin1 3-level pyramid MUST recover all 3 parallel 10.5 nm strands without Z-flank duplicates, got {:?}",
            details
        );
        assert!(
            graph.tracks.iter().any(|t| t.scale_origin == ScaleOrigin::FineResidual),
            "bin1 3-level pyramid MUST produce L2 FineResidual track splitting the middle strand, got {:?}",
            details
        );
        for &target_y in &[28.0f32, 38.5, 49.0] {
            assert!(
                graph.tracks.iter().any(|t| {
                    let my: f32 = t.points_nm.iter().map(|p| p[1]).sum::<f32>() / t.points_nm.len().max(1) as f32;
                    (my - target_y).abs() < 2.0
                }),
                "missing strand near y={target_y} nm in {:?}",
                details
            );
        }
        // Verify tracks are mapped back into native bin1 voxel coordinates (span > 180 px in X)
        let max_x_span = tracks
            .iter()
            .map(|t| {
                let lo = t.points_vox.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
                let hi = t.points_vox.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
                hi - lo
            })
            .fold(0.0f32, f32::max);
        assert!(
            max_x_span > 180.0,
            "bin1 tracks must be in native bin1 voxel coordinates (expected > 180 px, got {max_x_span:.1})"
        );
    }
}
