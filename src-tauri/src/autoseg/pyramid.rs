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

/// Builds a unified coherent-bundle prior field combining:
/// 1. Verified `coarse_trunks` (`bin4` bundle trunks, radial envelope `env_radius_nm`), AND
/// 2. Strong verified `native_tracks` (`verified_z >= 7.0`, `length_nm >= 85 nm`), including a
///    membrane-bounded axial continuation cone (`+axial_ext_nm` past both endpoints along tangent `u`,
///    halting immediately upon touching `excl` so bundles NEVER cross membranes into empty ice!).
///
/// Works uniformly on ANY tightly-packed cryo-ET filament bundle (microvilli, filopodia, stress fibers,
/// axonemes) and stays strictly empty on pure noise (`0` native tracks, `0` coarse trunks -> 0 FP).
#[allow(clippy::too_many_arguments)]
pub fn build_bundle_continuation_prior(
    coarse_trunks: &[DetectedTrack],
    strong_native_tracks: &[DetectedTrack],
    fine_dims: [usize; 3],
    fine_apix_nm: [f32; 3],
    origin_nm: [f32; 3],
    excl_mask: &[bool],
    env_radius_nm: f32,
    axial_ext_nm: f32,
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

    let min_apix_nm = fine_apix_nm[0].min(fine_apix_nm[1]).min(fine_apix_nm[2]).max(0.2);

    // Line-of-sight occlusion barrier (`C4`: prevents spherical prior stamps from punching across
    // a 1-voxel membrane wall into empty extracellular ice!)
    let mut stamp_point = |p_nm: [f32; 3], t: [f32; 3], is_curved: bool, r_lim2: f32| {
        let vox = nm_to_vox(p_nm, fine_apix_nm, origin_nm);
        let cx = vox[0].round() as isize;
        let cy = vox[1].round() as isize;
        let cz = vox[2].round() as isize;
        if cx < 0 || cx >= nx as isize || cy < 0 || cy >= ny as isize || cz < 0 || cz >= nz as isize {
            return;
        }
        if excl_mask.get((cz as usize * ny + cy as usize) * nx + cx as usize).copied().unwrap_or(false) {
            return;
        }
        for dz in -rz..=rz {
            let zz = cz + dz;
            if zz < 0 || zz >= nz as isize { continue; }
            let dz_nm = (zz as f32 - vox[2]) * fine_apix_nm[2];
            for dy in -ry..=ry {
                let yy = cy + dy;
                if yy < 0 || yy >= ny as isize { continue; }
                let dy_nm = (yy as f32 - vox[1]) * fine_apix_nm[1];
                for dx in -rx..=rx {
                    let xx = cx + dx;
                    if xx < 0 || xx >= nx as isize { continue; }
                    let dx_nm = (xx as f32 - vox[0]) * fine_apix_nm[0];
                    let d2 = dx_nm * dx_nm + dy_nm * dy_nm + dz_nm * dz_nm;
                    if d2 <= r_lim2 {
                        let idx = (zz as usize * ny + yy as usize) * nx + xx as usize;
                        if d2 >= best_d2[idx] || excl_mask.get(idx).copied().unwrap_or(false) {
                            continue;
                        }
                        // March sub-voxel steps from `vox` to `(xx, yy, zz)` to forbid crossing membrane walls
                        let v_dist = ((xx as f32 - vox[0]).powi(2)
                            + (yy as f32 - vox[1]).powi(2)
                            + (zz as f32 - vox[2]).powi(2))
                            .sqrt();
                        let n_los = (v_dist * 1.5).ceil().clamp(2.0, 24.0) as usize;
                        let mut blocked = false;
                        for k in 1..=n_los {
                            let f = k as f32 / n_los as f32;
                            let lx = ((vox[0] + f * (xx as f32 - vox[0])).round() as isize)
                                .clamp(0, nx as isize - 1) as usize;
                            let ly = ((vox[1] + f * (yy as f32 - vox[1])).round() as isize)
                                .clamp(0, ny as isize - 1) as usize;
                            let lz = ((vox[2] + f * (zz as f32 - vox[2])).round() as isize)
                                .clamp(0, nz as isize - 1) as usize;
                            if excl_mask.get((lz * ny + ly) * nx + lx).copied().unwrap_or(false) {
                                blocked = true;
                                break;
                            }
                        }
                        if blocked {
                            continue;
                        }
                        best_d2[idx] = d2;
                        env_mask[idx] = true;
                        dir_field[idx] = t;
                        curved_mask[idx] = is_curved;
                    }
                }
            }
        }
    };

    let stamp_track_body = |tr: &DetectedTrack, stamp: &mut dyn FnMut([f32; 3], [f32; 3], bool, f32)| {
        let (pts, tans, _s) = resample_polyline_nm(&tr.points_nm, 3.0);
        if pts.len() < 2 {
            return;
        }
        for i in 0..pts.len() {
            let t_prev = tans[i.saturating_sub(4)];
            let t_next = tans[(i + 4).min(tans.len() - 1)];
            let d_ang = dot3(t_prev, t_next).abs().clamp(0.0, 1.0).acos();
            let span_nm = ((i + 4).min(tans.len() - 1) - i.saturating_sub(4)) as f32 * 3.0;
            let kappa = if span_nm > 1.0 { d_ang / span_nm } else { 0.0 };
            let is_curved = kappa * 18.0 > 0.30;
            stamp(pts[i], tans[i], is_curved, r2_max);
        }
    };

    for tr in coarse_trunks {
        stamp_track_body(tr, &mut stamp_point);
    }

    let ext_r_nm = (env_radius_nm * 0.85).min(12.0);
    let ext_r2 = ext_r_nm * ext_r_nm;
    for tr in strong_native_tracks {
        if tr.kind != TrackKind::SingleFilament || tr.verified_z < 7.0 || tr.length_nm < 85.0 {
            continue;
        }
        stamp_track_body(tr, &mut stamp_point);

        // Membrane-bounded axial continuation cone past both endpoints along local tangent!
        if axial_ext_nm > 3.0 {
            let (pts, _tans, _) = resample_polyline_nm(&tr.points_nm, 3.0);
            if pts.len() >= 4 {
                // Outward tangents averaged over last ~15 nm for stability
                let k_avg = 5.min(pts.len() - 1);
                let d_start = sub3(pts[0], pts[k_avg]);
                let d_end = sub3(pts[pts.len() - 1], pts[pts.len() - 1 - k_avg]);
                for (p0, dir_raw) in [(pts[0], d_start), (pts[pts.len() - 1], d_end)] {
                    let dl = norm3(dir_raw);
                    if dl < 1e-4 { continue; }
                    let u = [dir_raw[0] / dl, dir_raw[1] / dl, dir_raw[2] / dl];
                    // Sub-voxel axial ray marching (`<= 0.5 vox` step) checking 3x3x3 membrane wall (`C4`):
                    // can NEVER leap across a 1-voxel membrane sheet, and stamps every ~2.5 nm!
                    let ray_step_nm = (0.5 * min_apix_nm).clamp(0.25, 0.75);
                    let n_steps = (axial_ext_nm / ray_step_nm).floor() as usize;
                    let mut last_stamp_nm = 0.0f32;
                    for s in 1..=n_steps {
                        let dist = s as f32 * ray_step_nm;
                        let q_nm = [p0[0] + dist * u[0], p0[1] + dist * u[1], p0[2] + dist * u[2]];
                        let qv = nm_to_vox(q_nm, fine_apix_nm, origin_nm);
                        let qx = qv[0].round() as isize;
                        let qy = qv[1].round() as isize;
                        let qz = qv[2].round() as isize;
                        if qx < 0 || qx >= nx as isize || qy < 0 || qy >= ny as isize || qz < 0 || qz >= nz as isize {
                            break;
                        }
                        // Hard stop upon touching any membrane/MT voxel in immediate 3x3x3 neighborhood!
                        let mut hit_wall = false;
                        'wall: for dz in -1isize..=1 {
                            let zz = qz + dz;
                            if zz < 0 || zz >= nz as isize { continue; }
                            for dy in -1isize..=1 {
                                let yy = qy + dy;
                                if yy < 0 || yy >= ny as isize { continue; }
                                for dx in -1isize..=1 {
                                    let xx = qx + dx;
                                    if xx < 0 || xx >= nx as isize { continue; }
                                    let qidx = (zz as usize * ny + yy as usize) * nx + xx as usize;
                                    if excl_mask.get(qidx).copied().unwrap_or(false) {
                                        hit_wall = true;
                                        break 'wall;
                                    }
                                }
                            }
                        }
                        if hit_wall {
                            break;
                        }
                        if dist - last_stamp_nm >= 2.5 || s == n_steps {
                            stamp_point(q_nm, u, false, ext_r2);
                            last_stamp_nm = dist;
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
/// existing `Native` strands by `>= 4.6 nm` transverse clearance and independently verified on the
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
        4.6,
        0.85,
        4.10,
        0.85,
        5.55,
    )
}

/// Level-2 (`bin2 -> bin1`) high-frequency residual split pass inside `Env_L1` along `Dir_L1`:
/// masks out already-detected L1 tracks with a tight `4.5 nm` exclusion tube and accepts ONLY
/// genuinely new high-frequency strands (`ScaleOrigin::FineResidual`) independently verified on
/// the native `bin1` disjoint-block `verify_filt` with conservative Bonferroni floors (`z_seed >= 4.10`,
/// `min_verified_z >= 5.50`).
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
        4.5,
        0.80,
        4.10,
        0.85,
        5.50,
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

    // Hard-confine guided splits strictly inside `prior.env_mask` (`C4` / Codex B4):
    // prevents a track seeded inside `Env` from continuing along `verify_filt` outside `Env`!
    split_excl
        .par_iter_mut()
        .zip(prior.env_mask.par_iter())
        .for_each(|(ex, &in_env)| {
            if !in_env {
                *ex = true;
            }
        });

    // Build cone-gated evidence field inside `Env`:
    // Only voxels inside `env_mask` whose fine orientation aligns with `Dir` within ±18°
    // (or ±35° where curved) retain score; outside `env_mask` split_excl = true!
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
        verify_dir_sds: fine_ev.verify_dir_sds.clone(),
        verify_autocov: fine_ev.verify_autocov.clone(),
        neural_primary: fine_ev.neural_primary,
        excl: split_excl,
    };

    // Conservative Bonferroni-calibrated reduction (136 -> ~7 dirs inside ~5% Env):
    // strictly validated on Transplanted-Env Null = 0!
    // Keep claim_r_nm >= 5.0 nm on bin1 so a single 7 nm F-actin strand cannot spawn Z-flank twins!
    let mut split_cfg = *base_cfg;
    split_cfg.z_seed = (base_cfg.z_seed - dz_seed).max(min_z_seed);
    split_cfg.min_verified_z = (base_cfg.min_verified_z - dz_ver).max(min_ver_z);
    split_cfg.min_arc_nm = (base_cfg.min_arc_nm - 10.0).max(66.0);
    split_cfg.claim_r_nm = base_cfg.claim_r_nm.max(if sep_r_nm <= 4.55 { 5.0 } else { 4.2 });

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
                    verified_on_bin: parent.verified_on_bin,
                    level_source: parent.level_source.clone(),
                    discovery: Some("coarseInherited".into()),
                    target_verified_z: parent.target_verified_z,
                    trunk_replication_z: parent.trunk_replication_z,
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

// ── Multi-Volume Hardened Filament Helpers (`04_final_design.md §3.4`) ───────────────────────

#[inline]
fn sample_trilinear_f32(v: &[f32], dims: [usize; 3], x: f32, y: f32, z: f32) -> Option<f32> {
    let [nx, ny, nz] = dims;
    if x < 0.0 || y < 0.0 || z < 0.0 || x > (nx - 1) as f32 || y > (ny - 1) as f32 || z > (nz - 1) as f32 {
        return None;
    }
    let x0 = (x.floor() as usize).min(nx - 1);
    let y0 = (y.floor() as usize).min(ny - 1);
    let z0 = (z.floor() as usize).min(nz - 1);
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let fz = z - z0 as f32;
    let at = |ix: usize, iy: usize, iz: usize| v[(iz * ny + iy) * nx + ix];
    let c00 = at(x0, y0, z0) * (1.0 - fx) + at(x1, y0, z0) * fx;
    let c10 = at(x0, y1, z0) * (1.0 - fx) + at(x1, y1, z0) * fx;
    let c01 = at(x0, y0, z1) * (1.0 - fx) + at(x1, y0, z1) * fx;
    let c11 = at(x0, y1, z1) * (1.0 - fx) + at(x1, y1, z1) * fx;
    let c0 = c00 * (1.0 - fy) + c10 * fy;
    let c1 = c01 * (1.0 - fy) + c11 * fy;
    Some(c0 * (1.0 - fz) + c1 * fz)
}

#[inline]
fn ortho_basis(t: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let ref_v = if t[2].abs() < 0.8 { [0.0f32, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let u0 = [
        ref_v[1] * t[2] - ref_v[2] * t[1],
        ref_v[2] * t[0] - ref_v[0] * t[2],
        ref_v[0] * t[1] - ref_v[1] * t[0],
    ];
    let ul = norm3(u0).max(1e-6);
    let u = [u0[0] / ul, u0[1] / ul, u0[2] / ul];
    let v = [
        t[1] * u[2] - t[2] * u[1],
        t[2] * u[0] - t[0] * u[2],
        t[0] * u[1] - t[1] * u[0],
    ];
    (u, v)
}

/// Level-level coarse trunk replication defense against 16 lateral decoys on target proxy (`CR-4`).
/// Evaluates each trunk's 6 nm tubular integral on `target_proxy_pos` (foreground-positive,
/// low-passed to `bin4` bandwidth) vs 16 laterally shifted decoys (`±15, ±25, ±35, ±45 nm`
/// across two orthogonal axes). Drops individual non-replicating trunks (`dropped_trunks`),
/// and returns `level_ok = false` if overall replication collapses across the slot.
pub fn verify_level_replication(
    trunks: Vec<DetectedTrack>,
    target_proxy_pos: &[f32],
    proxy_affine: &super::grid::VolumeAffine,
) -> (Vec<DetectedTrack>, usize, bool) {
    if trunks.is_empty() {
        return (trunks, 0, true);
    }
    let dims = proxy_affine.dims;
    let apix_nm = [
        proxy_affine.spacing_a[0] * 0.1,
        proxy_affine.spacing_a[1] * 0.1,
        proxy_affine.spacing_a[2] * 0.1,
    ];
    let origin_nm = [
        proxy_affine.origin_a[0] * 0.1,
        proxy_affine.origin_a[1] * 0.1,
        proxy_affine.origin_a[2] * 0.1,
    ];
    // Lightly smooth target proxy to ~2.5 nm to match bin4 tubular support
    let sig = [
        (2.5 / apix_nm[0].max(0.1)).clamp(0.7, 2.5) as f64,
        (2.5 / apix_nm[1].max(0.1)).clamp(0.7, 2.5) as f64,
        (2.5 / apix_nm[2].max(0.1)).clamp(0.7, 2.5) as f64,
    ];
    let sm = super::scale_space::gauss3_aniso(target_proxy_pos, dims, sig);

    let decoy_dists = [-45.0f32, -35.0, -25.0, -15.0, 15.0, 25.0, 35.0, 45.0];
    let mut kept = Vec::new();
    let mut dropped = 0usize;
    let total_in = trunks.len();

    for mut tr in trunks {
        let (pts, tans, _) = resample_polyline_nm(&tr.points_nm, 5.0);
        if pts.len() < 4 {
            dropped += 1;
            continue;
        }
        // Compute mean tangent for coherent lateral shift frame
        let mut tsum = [0.0f32; 3];
        for &t in &tans {
            tsum[0] += t[0];
            tsum[1] += t[1];
            tsum[2] += t[2];
        }
        let tl = norm3(tsum).max(1e-6);
        let t_mean = [tsum[0] / tl, tsum[1] / tl, tsum[2] / tl];
        let (u, v) = ortho_basis(t_mean);

        let eval_shifted = |shift_nm: [f32; 3]| -> Option<f32> {
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            for &p in &pts {
                let q_nm = [p[0] + shift_nm[0], p[1] + shift_nm[1], p[2] + shift_nm[2]];
                let q_vox = nm_to_vox(q_nm, apix_nm, origin_nm);
                if let Some(val) = sample_trilinear_f32(&sm, dims, q_vox[0], q_vox[1], q_vox[2]) {
                    sum += val as f64;
                    cnt += 1;
                }
            }
            if cnt * 2 >= pts.len() {
                Some((sum / cnt as f64) as f32)
            } else {
                None
            }
        };

        let Some(obs) = eval_shifted([0.0, 0.0, 0.0]) else {
            dropped += 1;
            continue;
        };
        let mut decoys = Vec::with_capacity(16);
        for &d in &decoy_dists {
            if let Some(s) = eval_shifted([u[0] * d, u[1] * d, u[2] * d]) {
                decoys.push(s);
            }
            if let Some(s) = eval_shifted([v[0] * d, v[1] * d, v[2] * d]) {
                decoys.push(s);
            }
        }
        if decoys.len() < 6 {
            // Near boundary without enough lateral decoys -> keep conservatively with None z
            kept.push(tr);
            continue;
        }
        decoys.sort_by(f32::total_cmp);
        let med = decoys[decoys.len() / 2];
        let mut devs: Vec<f32> = decoys.iter().map(|&x| (x - med).abs()).collect();
        devs.sort_by(f32::total_cmp);
        let sd = (1.4826 * devs[devs.len() / 2]).max(0.08);
        let z = (obs - med) / sd;
        let beaten = decoys.iter().filter(|&&x| obs > x).count();
        let rank = beaten as f32 / decoys.len() as f32;
        tr.trunk_replication_z = Some(z);
        if rank >= 0.75 && z >= 1.6 {
            kept.push(tr);
        } else {
            dropped += 1;
        }
    }

    let level_ok = if total_in >= 3 {
        (kept.len() as f32 / total_in as f32) >= 0.35
    } else {
        !kept.is_empty()
    };
    (kept, dropped, level_ok)
}

/// Clusters guide tracks into independent bounded sub-ROI boxes (`<= max_box_vox` voxels each)
/// on the `bin1` target grid, eliminating single-global-bbox RAM blowups (`A-T4`, `04_final_design.md §3.4`).
pub fn cluster_guide_rois_nm(
    tracks: &[DetectedTrack],
    target_dims: [usize; 3],
    target_apix_nm: [f32; 3],
    target_origin_nm: [f32; 3],
    pad_nm: f32,
    max_box_vox: usize,
) -> Vec<([usize; 3], [usize; 3])> {
    if tracks.is_empty() {
        return Vec::new();
    }
    // Build per-track padded voxel bbox `[lo, hi)`
    let pad = [
        (pad_nm / target_apix_nm[0]).ceil() as isize,
        (pad_nm / target_apix_nm[1]).ceil() as isize,
        (pad_nm / target_apix_nm[2]).ceil() as isize,
    ];
    let mut boxes: Vec<([usize; 3], [usize; 3])> = Vec::new();
    for tr in tracks {
        if tr.points_nm.is_empty() {
            continue;
        }
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for &p in &tr.points_nm {
            let v = nm_to_vox(p, target_apix_nm, target_origin_nm);
            for a in 0..3 {
                lo[a] = lo[a].min(v[a]);
                hi[a] = hi[a].max(v[a]);
            }
        }
        let b_lo = [
            (lo[0].floor() as isize - pad[0]).clamp(0, target_dims[0] as isize - 1) as usize,
            (lo[1].floor() as isize - pad[1]).clamp(0, target_dims[1] as isize - 1) as usize,
            (lo[2].floor() as isize - pad[2]).clamp(0, target_dims[2] as isize - 1) as usize,
        ];
        let b_hi = [
            (hi[0].ceil() as isize + pad[0] + 1).clamp(b_lo[0] as isize + 1, target_dims[0] as isize) as usize,
            (hi[1].ceil() as isize + pad[1] + 1).clamp(b_lo[1] as isize + 1, target_dims[1] as isize) as usize,
            (hi[2].ceil() as isize + pad[2] + 1).clamp(b_lo[2] as isize + 1, target_dims[2] as isize) as usize,
        ];
        boxes.push((b_lo, b_hi));
    }

    // Fixed-point connected-component union of overlapping padded boxes (zero redundant duplicate tiles!).
    // Each resulting disjoint cluster is then cleanly partitioned below into non-redundant `<= max_box_vox` tiles.
    let mut merged: Vec<([usize; 3], [usize; 3])> = boxes;
    loop {
        let mut changed = false;
        let mut next: Vec<([usize; 3], [usize; 3])> = Vec::with_capacity(merged.len());
        for (lo, hi) in merged {
            let mut did_merge = false;
            for (mlo, mhi) in &mut next {
                let overlaps = (0..3).all(|a| lo[a] <= mhi[a] && hi[a] >= mlo[a]);
                if overlaps {
                    mlo[0] = mlo[0].min(lo[0]);
                    mlo[1] = mlo[1].min(lo[1]);
                    mlo[2] = mlo[2].min(lo[2]);
                    mhi[0] = mhi[0].max(hi[0]);
                    mhi[1] = mhi[1].max(hi[1]);
                    mhi[2] = mhi[2].max(hi[2]);
                    did_merge = true;
                    changed = true;
                    break;
                }
            }
            if !did_merge {
                next.push((lo, hi));
            }
        }
        merged = next;
        if !changed {
            break;
        }
    }

    // Split any individual box exceeding `max_box_vox` along its longest axis with 24 nm overlap
    let overlap_vox = [
        (24.0 / target_apix_nm[0]).ceil() as usize,
        (24.0 / target_apix_nm[1]).ceil() as usize,
        (24.0 / target_apix_nm[2]).ceil() as usize,
    ];
    let mut out = Vec::new();
    let mut queue = merged;
    while let Some((lo, hi)) = queue.pop() {
        let dims = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        if dims[0] < 32 || dims[1] < 32 || dims[2] < 12 {
            continue;
        }
        let vox = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]);
        if vox <= max_box_vox {
            out.push((lo, dims));
            continue;
        }
        let axis = if dims[0] >= dims[1] && dims[0] >= dims[2] {
            0
        } else if dims[1] >= dims[2] {
            1
        } else {
            2
        };
        let mid = lo[axis] + dims[axis] / 2;
        let ov = (overlap_vox[axis] / 2).min(dims[axis] / 4).max(4);
        let mut hi_a = hi;
        hi_a[axis] = (mid + ov).min(hi[axis]);
        let mut lo_b = lo;
        lo_b[axis] = mid.saturating_sub(ov).max(lo[axis]);
        if hi_a[axis] - lo[axis] < dims[axis] && hi[axis] - lo_b[axis] < dims[axis] {
            queue.push((lo, hi_a));
            queue.push((lo_b, hi));
        } else {
            out.push((lo, dims));
        }
    }
    out
}

/// Deduplicates tracks in world nm coordinates (`sep_r_nm`, preferring longer tracks first
/// and checking symmetric shorter-track coverage `hit * 2 >= min(len_a, len_b)` so a short
/// high-Z fragment can NEVER survive alongside a longer overlapping twin; `C7` / Party A M-A8).
pub fn dedup_fine_tracks_world_nm(mut tracks: Vec<DetectedTrack>, sep_r_nm: f32) -> Vec<DetectedTrack> {
    if tracks.len() <= 1 {
        return tracks;
    }
    tracks.sort_by(|a, b| {
        b.length_nm
            .total_cmp(&a.length_nm)
            .then_with(|| b.verified_z.total_cmp(&a.verified_z))
    });
    let mut kept: Vec<(DetectedTrack, Vec<[f32; 3]>, Vec<[f32; 3]>)> = Vec::new();
    for tr in tracks {
        let (pts, tans, _) = resample_polyline_nm(&tr.points_nm, 4.0);
        if pts.len() < 2 {
            continue;
        }
        let mut dup = false;
        for (_, k_pts, k_tans) in &kept {
            let mut hit = 0usize;
            for i in 0..pts.len() {
                let p = pts[i];
                let t = tans[i];
                for j in 0..k_pts.len() {
                    if dot3(t, k_tans[j]).abs() < 0.85 {
                        continue;
                    }
                    let d = norm3(sub3(p, k_pts[j]));
                    if d <= sep_r_nm {
                        hit += 1;
                        break;
                    }
                }
            }
            if hit * 2 >= pts.len().min(k_pts.len()) {
                dup = true;
                break;
            }
        }
        if !dup {
            kept.push((tr, pts, tans));
        }
    }
    kept.into_iter().map(|(t, _, _)| t).collect()
}

/// Drops any candidate track that substantially overlaps (`>= 40%` of candidate points within
/// `sep_r_nm` and tangent alignment `>= 0.85`) an already-accepted existing `SingleFilament` track
/// (`C8`: prevents Stage 4b unguided L2 boxes from duplicating nearby L1 tracks!).
pub fn filter_tracks_against_existing_world_nm(
    candidates: Vec<DetectedTrack>,
    existing: &[DetectedTrack],
    sep_r_nm: f32,
) -> Vec<DetectedTrack> {
    if candidates.is_empty() || existing.is_empty() {
        return candidates;
    }
    let existing_resamp: Vec<(Vec<[f32; 3]>, Vec<[f32; 3]>)> = existing
        .iter()
        .filter(|t| t.kind == TrackKind::SingleFilament && t.points_nm.len() >= 2)
        .map(|t| {
            let (p, tan, _) = resample_polyline_nm(&t.points_nm, 4.0);
            (p, tan)
        })
        .filter(|(p, _)| p.len() >= 2)
        .collect();
    if existing_resamp.is_empty() {
        return candidates;
    }

    let mut out = Vec::with_capacity(candidates.len());
    for tr in candidates {
        let (pts, tans, _) = resample_polyline_nm(&tr.points_nm, 4.0);
        if pts.len() < 2 {
            continue;
        }
        let mut dup = false;
        for (e_pts, e_tans) in &existing_resamp {
            let mut hit = 0usize;
            for i in 0..pts.len() {
                let p = pts[i];
                let t = tans[i];
                for j in 0..e_pts.len() {
                    if dot3(t, e_tans[j]).abs() < 0.85 {
                        continue;
                    }
                    if norm3(sub3(p, e_pts[j])) <= sep_r_nm {
                        hit += 1;
                        break;
                    }
                }
            }
            if hit * 5 >= pts.len() * 2 {
                dup = true;
                break;
            }
        }
        if !dup {
            out.push(tr);
        }
    }
    out
}

/// Stitches collinear seam-crossing `SingleFilament` tracks produced across **distinct** overlapping
/// XY tiles (never stitching two tracks from the same tile, never swallowing shallow-angle crossing
/// strands; `C7` / Claude M1 + Codex M2 + Party A M-A8) and deduplicates overlap duplicates at
/// `sep_r_nm` transverse clearance in world nm coordinates.
pub fn stitch_and_dedup_tiled_tracks_with_tiles(
    mut tagged: Vec<(usize, DetectedTrack)>,
    target_apix_nm: [f32; 3],
    target_origin_nm: [f32; 3],
    sep_r_nm: f32,
) -> Vec<DetectedTrack> {
    if tagged.len() <= 1 {
        return tagged.into_iter().map(|(_, t)| t).collect();
    }
    tagged.sort_by(|a, b| {
        b.1.length_nm
            .total_cmp(&a.1.length_nm)
            .then_with(|| b.1.verified_z.total_cmp(&a.1.verified_z))
    });

    let chord_dir = |pts: &[[f32; 3]]| -> Option<[f32; 3]> {
        if pts.len() < 2 {
            return None;
        }
        let d = sub3(*pts.last().unwrap(), pts[0]);
        let l = norm3(d);
        if l < 1e-4 { None } else { Some([d[0] / l, d[1] / l, d[2] / l]) }
    };
    let end_tan = |pts: &[[f32; 3]], at_start: bool| -> [f32; 3] {
        let k = 4.min(pts.len() - 1);
        if at_start {
            normalize3(sub3(pts[k], pts[0]))
        } else {
            normalize3(sub3(pts[pts.len() - 1], pts[pts.len() - 1 - k]))
        }
    };
    let aabb_of = |pts: &[[f32; 3]]| -> ([f32; 3], [f32; 3]) {
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        for &p in pts {
            for k in 0..3 {
                mn[k] = mn[k].min(p[k]);
                mx[k] = mx[k].max(p[k]);
            }
        }
        (mn, mx)
    };

    // Track set of tile IDs already merged into each active polyline so same-tile strands NEVER merge!
    let mut active: Vec<(Vec<usize>, DetectedTrack)> = tagged
        .into_iter()
        .map(|(tid, tr)| (vec![tid], tr))
        .collect();

    for _pass in 0..3 {
        let mut merged_any = false;
        let mut used = vec![false; active.len()];
        let mut next: Vec<(Vec<usize>, DetectedTrack)> = Vec::with_capacity(active.len());

        for i in 0..active.len() {
            if used[i] {
                continue;
            }
            used[i] = true;
            let (mut base_tiles, mut base) = active[i].clone();
            if base.kind != TrackKind::SingleFilament || base.points_nm.len() < 2 {
                next.push((base_tiles, base));
                continue;
            }
            let Some(mut u_a) = chord_dir(&base.points_nm) else {
                next.push((base_tiles, base));
                continue;
            };
            let (mut a_min, mut a_max) = aabb_of(&base.points_nm);

            for j in (i + 1)..active.len() {
                if used[j] || active[j].1.kind != TrackKind::SingleFilament {
                    continue;
                }
                // Never stitch two tracks that share a tile ID (parallel/crossing strands within 1 tile!)
                if active[j].0.iter().any(|t| base_tiles.contains(t)) {
                    continue;
                }
                let cand = &active[j].1;
                let Some(u_b) = chord_dir(&cand.points_nm) else {
                    continue;
                };
                let align = dot3(u_a, u_b);
                if align.abs() < 0.94 {
                    continue;
                }
                let b_pts: Vec<[f32; 3]> = if align >= 0.0 {
                    cand.points_nm.clone()
                } else {
                    cand.points_nm.iter().rev().copied().collect()
                };
                let (b_min, b_max) = aabb_of(&b_pts);
                if (0..3).any(|k| b_max[k] + sep_r_nm < a_min[k] || b_min[k] - sep_r_nm > a_max[k]) {
                    continue;
                }

                // Resample both at 4 nm for exact local overlap & seam-tangent verification
                let (a_res, a_tans, a_s) = resample_polyline_nm(&base.points_nm, 4.0);
                let (b_res, b_tans, _) = resample_polyline_nm(&b_pts, 4.0);
                if a_res.len() < 3 || b_res.len() < 3 {
                    continue;
                }
                let mut b_hit = vec![false; b_res.len()];
                for bi in 0..b_res.len() {
                    let bp = b_res[bi];
                    let bt = b_tans[bi];
                    for ai in 0..a_res.len() {
                        if dot3(bt, a_tans[ai]).abs() >= 0.94 && norm3(sub3(bp, a_res[ai])) <= sep_r_nm {
                            b_hit[bi] = true;
                            break;
                        }
                    }
                }
                let hit_cnt = b_hit.iter().filter(|&&h| h).count();
                // Longest contiguous overlap run along B (in 4 nm steps)
                let mut max_run = 0usize;
                let mut cur_run = 0usize;
                for &h in &b_hit {
                    if h {
                        cur_run += 1;
                        max_run = max_run.max(cur_run);
                    } else {
                        cur_run = 0;
                    }
                }
                let contig_ov_nm = max_run.saturating_sub(1) as f32 * 4.0;
                if contig_ov_nm < 16.0 {
                    continue;
                }

                // Case 1: Check true end-to-end tile-seam extension FIRST (`C7` / gpt-6.3-astra):
                // Collinear distinct-tile tracks (e.g. [0..160] + [80..200], 67% of B overlapping A)
                // MUST stitch to [0..200] instead of being discarded as pure duplicates!
                let a_first = *a_res.first().unwrap();
                let a_last = *a_res.last().unwrap();
                let start_match = b_res
                    .iter()
                    .enumerate()
                    .min_by(|(_, p), (_, q)| norm3(sub3(**p, a_first)).total_cmp(&norm3(sub3(**q, a_first))))
                    .map(|(bi, &p)| (bi, norm3(sub3(p, a_first)), dot3(end_tan(&a_res, true), b_tans[bi]).abs()));
                let end_match = b_res
                    .iter()
                    .enumerate()
                    .min_by(|(_, p), (_, q)| norm3(sub3(**p, a_last)).total_cmp(&norm3(sub3(**q, a_last))))
                    .map(|(bi, &p)| (bi, norm3(sub3(p, a_last)), dot3(end_tan(&a_res, false), b_tans[bi]).abs()));

                let mut combined: Option<Vec<[f32; 3]>> = None;
                // Check prefix extension before A.start
                if let Some((bi, dist, tan_dot)) = start_match {
                    if dist <= sep_r_nm && tan_dot >= 0.95 && bi >= 3 {
                        // Ensure prefix points actually move outward along -u_a and have no jump!
                        let ext_nm = (0..bi).map(|k| norm3(sub3(b_res[k + 1], b_res[k]))).sum::<f32>();
                        if ext_nm >= 10.0 {
                            let mut pts_new: Vec<[f32; 3]> = b_res[..bi].to_vec();
                            // Smooth 12 nm linear blend across the first 3 points of A into A's centerline
                            let blend_n = 3.min(a_res.len()).min(b_res.len() - bi);
                            for k in 0..blend_n {
                                let w = (k + 1) as f32 / (blend_n + 1) as f32;
                                let pa = a_res[k];
                                let pb = b_res[bi + k];
                                pts_new.push([
                                    (1.0 - w) * pb[0] + w * pa[0],
                                    (1.0 - w) * pb[1] + w * pa[1],
                                    (1.0 - w) * pb[2] + w * pa[2],
                                ]);
                            }
                            pts_new.extend_from_slice(&a_res[blend_n..]);
                            combined = Some(pts_new);
                        }
                    }
                }
                // Check suffix extension past A.end
                if combined.is_none() {
                    if let Some((bi, dist, tan_dot)) = end_match {
                        let rem = b_res.len().saturating_sub(bi + 1);
                        if dist <= sep_r_nm && tan_dot >= 0.95 && rem >= 3 {
                            let ext_nm = (bi..b_res.len() - 1).map(|k| norm3(sub3(b_res[k + 1], b_res[k]))).sum::<f32>();
                            if ext_nm >= 10.0 {
                                let blend_n = 3.min(a_res.len()).min(bi + 1);
                                let a_keep = a_res.len() - blend_n;
                                let mut pts_new: Vec<[f32; 3]> = a_res[..a_keep].to_vec();
                                for k in 0..blend_n {
                                    let w = (k + 1) as f32 / (blend_n + 1) as f32;
                                    let pa = a_res[a_keep + k];
                                    let pb = b_res[bi + 1 - blend_n + k];
                                    pts_new.push([
                                        (1.0 - w) * pa[0] + w * pb[0],
                                        (1.0 - w) * pa[1] + w * pb[1],
                                        (1.0 - w) * pa[2] + w * pb[2],
                                    ]);
                                }
                                pts_new.extend_from_slice(&b_res[bi + 1..]);
                                combined = Some(pts_new);
                            }
                        }
                    }
                }

                if let Some(new_pts) = combined {
                    let _ = a_s;
                    used[j] = true;
                    for &t in &active[j].0 {
                        if !base_tiles.contains(&t) {
                            base_tiles.push(t);
                        }
                    }
                    let len_nm: f32 = new_pts.windows(2).map(|w| norm3(sub3(w[1], w[0]))).sum();
                    base.points_vox = new_pts
                        .iter()
                        .map(|&p| nm_to_vox(p, target_apix_nm, target_origin_nm))
                        .collect();
                    base.points_nm = new_pts;
                    base.length_nm = len_nm;
                    if cand.scale_origin == ScaleOrigin::Native {
                        base.scale_origin = ScaleOrigin::Native;
                    }
                    // Length-weighted conservative Z blend rather than optimistic max
                    base.verified_z = base.verified_z.min(cand.verified_z) * 0.25
                        + base.verified_z.max(cand.verified_z) * 0.75;
                    base.mean_score = 0.5 * (base.mean_score + cand.mean_score);
                    if let Some(un) = chord_dir(&base.points_nm) {
                        u_a = un;
                    }
                    (a_min, a_max) = aabb_of(&base.points_nm);
                    merged_any = true;
                } else if hit_cnt * 100 >= b_res.len() * 55 {
                    // Case 2: Pure overlap duplicate (>= 55% of B lies on A without extending A) -> absorb!
                    used[j] = true;
                    if cand.scale_origin == ScaleOrigin::Native {
                        base.scale_origin = ScaleOrigin::Native;
                    }
                    base.verified_z = base.verified_z.max(cand.verified_z);
                    base.mean_score = base.mean_score.max(cand.mean_score);
                }
            }
            next.push((base_tiles, base));
        }
        active = next;
        if !merged_any {
            break;
        }
    }

    let raw_out: Vec<DetectedTrack> = active.into_iter().map(|(_, t)| t).collect();
    let mut clean = dedup_fine_tracks_world_nm(raw_out, sep_r_nm);
    clean.sort_by(|a, b| {
        b.length_nm
            .total_cmp(&a.length_nm)
            .then_with(|| b.verified_z.total_cmp(&a.verified_z))
    });
    for (idx, tr) in clean.iter_mut().enumerate() {
        tr.id = (idx + 1) as u32;
    }
    clean
}

/// Convenience wrapper assigning distinct tile IDs to each track (for untagged tests/callers).
pub fn stitch_and_dedup_tiled_tracks_world_nm(
    tracks: Vec<DetectedTrack>,
    target_apix_nm: [f32; 3],
    target_origin_nm: [f32; 3],
    sep_r_nm: f32,
) -> Vec<DetectedTrack> {
    let tagged: Vec<(usize, DetectedTrack)> = tracks.into_iter().enumerate().collect();
    stitch_and_dedup_tiled_tracks_with_tiles(tagged, target_apix_nm, target_origin_nm, sep_r_nm)
}

/// Audits an `L1 (bin2)` `SingleFilament` directly on an overlapping `L2 (bin1)` evidence ROI
/// (`target_verified_z` via correlated disjoint 24 nm blocks matching `trace_filament_polylines`)
/// and optionally applies a smooth 20 nm-windowed transverse ridge snap (`<= 1.5 nm` max shift,
/// gated strictly on THIS ROI's `tvz >= 3.0`, forbidding shifts into `ev_l2.excl`, updating
/// `length_nm`, and returning `true` when coordinates were refined; `C10`).
pub fn audit_and_refine_l1_track_on_l2(
    track: &mut DetectedTrack,
    ev_l2: &FilamentEvidenceField,
    roi_origin_nm: [f32; 3],
    target_apix_nm: [f32; 3],
    target_origin_nm: [f32; 3],
    allow_snap: bool,
) -> bool {
    let n_pts = track.points_nm.len();
    if n_pts < 4 {
        return false;
    }
    let [mx, my, mz] = ev_l2.dims;
    let in_bounds = |p_nm: [f32; 3]| -> Option<[f32; 3]> {
        let v = nm_to_vox(p_nm, ev_l2.apix_nm, roi_origin_nm);
        if v[0] >= 1.0 && v[0] <= (mx - 2) as f32 && v[1] >= 1.0 && v[1] <= (my - 2) as f32 && v[2] >= 1.0 && v[2] <= (mz - 2) as f32 {
            Some(v)
        } else {
            None
        }
    };
    let hits_excl = |v: [f32; 3]| -> bool {
        let ix = (v[0].round() as isize).clamp(0, mx as isize - 1) as usize;
        let iy = (v[1].round() as isize).clamp(0, my as isize - 1) as usize;
        let iz = (v[2].round() as isize).clamp(0, mz as isize - 1) as usize;
        ev_l2.excl[(iz * my + iy) * mx + ix]
    };

    let mut s_cum = Vec::with_capacity(n_pts);
    let mut arc = 0.0f32;
    let mut inside_cnt = 0usize;
    for i in 0..n_pts {
        if i > 0 {
            arc += norm3(sub3(track.points_nm[i], track.points_nm[i - 1]));
        }
        s_cum.push(arc);
        if in_bounds(track.points_nm[i]).is_some() {
            inside_cnt += 1;
        }
    }
    if inside_cnt * 2 < n_pts || arc < 24.0 {
        return false;
    }

    // Correlated disjoint 24 nm block verification on `ev_l2.verify_filt` (unified with tracer `C3`!)
    let n_blocks = (arc / 24.0).floor().max(2.0) as usize;
    let mut b_sum = vec![0.0f32; n_blocks];
    let mut b_cnt = vec![0usize; n_blocks];
    for i in 0..n_pts {
        if let Some(v) = in_bounds(track.points_nm[i]) {
            if hits_excl(v) {
                continue;
            }
            let b = (((s_cum[i] / arc.max(1e-5)) * n_blocks as f32).floor() as usize).min(n_blocks - 1);
            if let Some(vf) = sample_trilinear_f32(&ev_l2.verify_filt, ev_l2.dims, v[0], v[1], v[2]) {
                b_sum[b] += vf;
                b_cnt[b] += 1;
            }
        }
    }
    let mut z_sum = 0.0f32;
    let mut used = 0usize;
    let end_v = sub3(track.points_nm[n_pts - 1], track.points_nm[0]);
    let end_l = norm3(end_v).max(1e-5);
    let tr_u = [end_v[0] / end_l, end_v[1] / end_l, end_v[2] / end_l];
    let actual_block_len_nm = arc / n_blocks.max(1) as f32;
    let (dir_sd, _) = ev_l2.correlated_track_block_stats(tr_u, n_blocks, actual_block_len_nm);
    for b in 0..n_blocks {
        if b_cnt[b] > 0 {
            let bm = b_sum[b] / b_cnt[b] as f32;
            z_sum += (bm / dir_sd).clamp(-4.8, 4.8);
            used += 1;
        }
    }
    let roi_tvz = if used >= 2 {
        let (_, denom) = ev_l2.correlated_track_block_stats(tr_u, used, actual_block_len_nm);
        let tvz = z_sum / denom;
        track.target_verified_z = Some(track.target_verified_z.map_or(tvz, |prev| prev.max(tvz)));
        tvz
    } else {
        return false;
    };

    // Gate snap strictly on THIS ROI's `roi_tvz >= 3.0` & `allow_snap` (`C10` / Codex M5)!
    if !allow_snap || roi_tvz < 3.0 {
        return false;
    }
    let mut raw_shifts = vec![[0.0f32; 3]; n_pts];
    let mut orig_ridge_sum = 0.0f32;
    for i in 0..n_pts {
        let Some(v) = in_bounds(track.points_nm[i]) else { continue };
        let r0 = sample_trilinear_f32(&ev_l2.ridge, ev_l2.dims, v[0], v[1], v[2]).unwrap_or(0.0);
        orig_ridge_sum += r0;
        let p_prev = track.points_nm[i.saturating_sub(1)];
        let p_next = track.points_nm[(i + 1).min(n_pts - 1)];
        let td = sub3(p_next, p_prev);
        let tl = norm3(td).max(1e-5);
        let (w1, w2) = ortho_basis([td[0] / tl, td[1] / tl, td[2] / tl]);
        let mut best_r = r0;
        let mut best_sh = [0.0f32; 3];
        for &d1 in &[-1.4f32, -0.7, 0.0, 0.7, 1.4] {
            for &d2 in &[-1.4f32, -0.7, 0.0, 0.7, 1.4] {
                if d1 * d1 + d2 * d2 > 1.5 * 1.5 {
                    continue;
                }
                let sh = [
                    d1 * w1[0] + d2 * w2[0],
                    d1 * w1[1] + d2 * w2[1],
                    d1 * w1[2] + d2 * w2[2],
                ];
                let q_nm = [
                    track.points_nm[i][0] + sh[0],
                    track.points_nm[i][1] + sh[1],
                    track.points_nm[i][2] + sh[2],
                ];
                if let Some(qv) = in_bounds(q_nm) {
                    // Never snap a filament onto an excluded membrane/MT voxel (`C10`)!
                    if hits_excl(qv) {
                        continue;
                    }
                    if let Some(rv) = sample_trilinear_f32(&ev_l2.ridge, ev_l2.dims, qv[0], qv[1], qv[2]) {
                        if rv > best_r + 0.15 {
                            best_r = rv;
                            best_sh = sh;
                        }
                    }
                }
            }
        }
        raw_shifts[i] = best_sh;
    }

    // Smooth shift curve along arc length (±10 nm Gaussian window -> zero jagged noise chasing!)
    let mut new_nm = Vec::with_capacity(n_pts);
    let mut new_ridge_sum = 0.0f32;
    for i in 0..n_pts {
        let mut acc = [0.0f32; 3];
        let mut wsum = 0.0f32;
        for j in 0..n_pts {
            let ds = (s_cum[j] - s_cum[i]).abs();
            if ds > 16.0 {
                continue;
            }
            let w = (-0.5 * (ds / 8.0) * (ds / 8.0)).exp();
            acc[0] += w * raw_shifts[j][0];
            acc[1] += w * raw_shifts[j][1];
            acc[2] += w * raw_shifts[j][2];
            wsum += w;
        }
        let mut sh = if wsum > 1e-6 {
            [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum]
        } else {
            [0.0; 3]
        };
        let sl = norm3(sh);
        if sl > 1.5 {
            let s = 1.5 / sl;
            sh = [sh[0] * s, sh[1] * s, sh[2] * s];
        }
        // Never shift points outside this ROI's inspected bounds (`C10` / gpt-6.3-astra)!
        if in_bounds(track.points_nm[i]).is_none() {
            new_nm.push(track.points_nm[i]);
            continue;
        }
        let mut q_nm = [
            track.points_nm[i][0] + sh[0],
            track.points_nm[i][1] + sh[1],
            track.points_nm[i][2] + sh[2],
        ];
        if let Some(qv) = in_bounds(q_nm) {
            if hits_excl(qv) {
                // Keep original coordinate if smoothed shift touches membrane wall
                q_nm = track.points_nm[i];
                if let Some(ov) = in_bounds(q_nm) {
                    new_ridge_sum += sample_trilinear_f32(&ev_l2.ridge, ev_l2.dims, ov[0], ov[1], ov[2]).unwrap_or(0.0);
                }
            } else {
                new_ridge_sum += sample_trilinear_f32(&ev_l2.ridge, ev_l2.dims, qv[0], qv[1], qv[2]).unwrap_or(0.0);
            }
        } else {
            // Keep original coordinate if smoothed shift stepped outside inspected ROI bounds
            q_nm = track.points_nm[i];
            if let Some(ov) = in_bounds(q_nm) {
                new_ridge_sum += sample_trilinear_f32(&ev_l2.ridge, ev_l2.dims, ov[0], ov[1], ov[2]).unwrap_or(0.0);
            }
        }
        new_nm.push(q_nm);
    }

    // Accept smooth shift ONLY if net bin1 ridge support strictly improves!
    if new_ridge_sum > orig_ridge_sum + 0.05 * inside_cnt as f32 {
        let new_len: f32 = new_nm.windows(2).map(|w| norm3(sub3(w[1], w[0]))).sum();
        track.points_vox = new_nm
            .iter()
            .map(|&p| nm_to_vox(p, target_apix_nm, target_origin_nm))
            .collect();
        track.points_nm = new_nm;
        track.length_nm = new_len;
        true
    } else {
        false
    }
}

/// Identifies up to `max_boxes` sparse unclaimed `L1 (bin2)` sub-threshold ridge candidate sub-ROIs
/// (`score in [0.70*z_seed, z_seed)`) for bounded `bin1` unguided fine filament recovery (`CR-12`).
pub fn find_l1_subthreshold_candidate_boxes(
    ev_l1: &FilamentEvidenceField,
    existing_l1_tracks: &[DetectedTrack],
    l1_origin_nm: [f32; 3],
    target_dims: [usize; 3],
    target_apix_nm: [f32; 3],
    target_origin_nm: [f32; 3],
    z_seed: f32,
    max_boxes: usize,
    max_total_vox: usize,
) -> Vec<([usize; 3], [usize; 3])> {
    let [mx, my, mz] = ev_l1.dims;
    let lo_z = 0.70 * z_seed;
    let mut claimed = vec![false; mx * my * mz];
    let r_nm = 10.0f32;
    let rx = (r_nm / ev_l1.apix_nm[0]).ceil() as isize;
    let ry = (r_nm / ev_l1.apix_nm[1]).ceil() as isize;
    let rz = (r_nm / ev_l1.apix_nm[2]).ceil() as isize;
    for tr in existing_l1_tracks {
        for &p_nm in &tr.points_nm {
            let v = nm_to_vox(p_nm, ev_l1.apix_nm, l1_origin_nm);
            let (cx, cy, cz) = (v[0].round() as isize, v[1].round() as isize, v[2].round() as isize);
            for dz in -rz..=rz {
                let zz = cz + dz;
                if zz < 0 || zz >= mz as isize { continue; }
                for dy in -ry..=ry {
                    let yy = cy + dy;
                    if yy < 0 || yy >= my as isize { continue; }
                    for dx in -rx..=rx {
                        let xx = cx + dx;
                        if xx < 0 || xx >= mx as isize { continue; }
                        claimed[(zz as usize * my + yy as usize) * mx + xx as usize] = true;
                    }
                }
            }
        }
    }

    // Collect unclaimed strong sub-threshold peaks (strided by 4 vox for speed)
    let mut peaks: Vec<(f32, [f32; 3])> = Vec::new();
    for z in (2..mz.saturating_sub(2)).step_by(3) {
        for y in (2..my.saturating_sub(2)).step_by(3) {
            for x in (2..mx.saturating_sub(2)).step_by(3) {
                let i = (z * my + y) * mx + x;
                if claimed[i] || ev_l1.excl[i] {
                    continue;
                }
                let s = ev_l1.score[i];
                if s >= lo_z && s < z_seed {
                    let p_nm = super::bridge::vox_to_nm([x as f32, y as f32, z as f32], ev_l1.apix_nm, l1_origin_nm);
                    peaks.push((s, p_nm));
                }
            }
        }
    }
    if peaks.is_empty() {
        return Vec::new();
    }
    peaks.sort_by(|a, b| b.0.total_cmp(&a.0));

    // Size candidate boxes large enough to fit >= 78 nm horizontal filaments AND bz=128 at 6 Å/px (`C8`),
    // auto-scaling down smoothly at ultra-fine <= 2.5 Å/px spacings so single boxes stay within `max_total_vox`!
    let mut half_xy_nm = 52.0f32;
    let mut half_z_nm = 36.0f32;
    let est_vox = (2.0 * half_xy_nm / target_apix_nm[0])
        * (2.0 * half_xy_nm / target_apix_nm[1])
        * (2.0 * half_z_nm / target_apix_nm[2]);
    let single_cap = (max_total_vox as f32 * 0.90).max(1.0);
    if est_vox > single_cap {
        let s = (single_cap / est_vox).cbrt();
        half_xy_nm = (half_xy_nm * s).max(24.0);
        half_z_nm = (half_z_nm * s).max(16.0);
    }
    let mut chosen_centers: Vec<[f32; 3]> = Vec::new();
    let mut out = Vec::new();
    let mut used_vox = 0usize;

    for (_s, c_nm) in peaks {
        if out.len() >= max_boxes || used_vox >= max_total_vox {
            break;
        }
        if chosen_centers.iter().any(|&q| norm3(sub3(c_nm, q)) < 55.0) {
            continue;
        }
        let cv = nm_to_vox(c_nm, target_apix_nm, target_origin_nm);
        if cv[0] < 0.0
            || cv[1] < 0.0
            || cv[2] < 0.0
            || cv[0] >= target_dims[0] as f32
            || cv[1] >= target_dims[1] as f32
            || cv[2] >= target_dims[2] as f32
        {
            continue;
        }
        let hx = (half_xy_nm / target_apix_nm[0]).ceil() as isize;
        let hy = (half_xy_nm / target_apix_nm[1]).ceil() as isize;
        let hz = (half_z_nm / target_apix_nm[2]).ceil() as isize;
        let x0 = (cv[0].round() as isize - hx).clamp(0, target_dims[0] as isize - 1) as usize;
        let y0 = (cv[1].round() as isize - hy).clamp(0, target_dims[1] as isize - 1) as usize;
        let z0 = (cv[2].round() as isize - hz).clamp(0, target_dims[2] as isize - 1) as usize;
        let x1 = (cv[0].round() as isize + hx + 1).clamp(x0 as isize + 1, target_dims[0] as isize) as usize;
        let y1 = (cv[1].round() as isize + hy + 1).clamp(y0 as isize + 1, target_dims[1] as isize) as usize;
        let z1 = (cv[2].round() as isize + hz + 1).clamp(z0 as isize + 1, target_dims[2] as isize) as usize;
        let dims = [x1 - x0, y1 - y0, z1 - z0];
        let vox = dims[0] * dims[1] * dims[2];
        if dims[0] < 32 || dims[1] < 32 || dims[2] < 12 || used_vox + vox > max_total_vox {
            continue;
        }
        chosen_centers.push(c_nm);
        out.push(([x0, y0, z0], dims));
        used_vox += vox;
    }
    out
}

/// 3D Liang-Barsky segment-AABB clip against `[lo, hi]`, returning `Some((q0, q1))` when intersecting.
fn clip_segment_aabb(
    p0: [f32; 3],
    p1: [f32; 3],
    lo: [f32; 3],
    hi: [f32; 3],
) -> Option<([f32; 3], [f32; 3])> {
    let mut t0 = 0.0f32;
    let mut t1 = 1.0f32;
    for k in 0..3 {
        let d = p1[k] - p0[k];
        if d.abs() < 1e-8 {
            if p0[k] < lo[k] || p0[k] > hi[k] {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut a = (lo[k] - p0[k]) * inv;
            let mut b = (hi[k] - p0[k]) * inv;
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            t0 = t0.max(a);
            t1 = t1.min(b);
            if t0 > t1 {
                return None;
            }
        }
    }
    let q0 = [
        (p0[0] + t0 * (p1[0] - p0[0])).clamp(lo[0], hi[0]),
        (p0[1] + t0 * (p1[1] - p0[1])).clamp(lo[1], hi[1]),
        (p0[2] + t0 * (p1[2] - p0[2])).clamp(lo[2], hi[2]),
    ];
    let q1 = [
        (p0[0] + t1 * (p1[0] - p0[0])).clamp(lo[0], hi[0]),
        (p0[1] + t1 * (p1[1] - p0[1])).clamp(lo[1], hi[1]),
        (p0[2] + t1 * (p1[2] - p0[2])).clamp(lo[2], hi[2]),
    ];
    Some((q0, q1))
}

/// Clips polylines traced on halo-padded external coarse/mid volumes strictly to the target volume
/// FOV `[0, target_dims - 1]`. Tracks already completely in-bounds are returned bit-for-bit unchanged;
/// boundary-crossing tracks are geometrically clipped at the exact box faces and retained when their
/// in-FOV arc length is `>= min_len_nm`, while halo-only tracks outside the target ROI are discarded.
pub fn clip_tracks_to_target_fov(
    tracks: Vec<DetectedTrack>,
    target_dims: [usize; 3],
    target_apix_nm: [f32; 3],
    target_origin_nm: [f32; 3],
    min_len_nm: f32,
) -> Vec<DetectedTrack> {
    if target_dims[0] < 2 || target_dims[1] < 2 || target_dims[2] < 2 {
        return Vec::new();
    }
    let lo = [0.0f32; 3];
    let hi = [
        (target_dims[0] - 1) as f32,
        (target_dims[1] - 1) as f32,
        (target_dims[2] - 1) as f32,
    ];
    let in_box = |p: [f32; 3]| {
        p[0] >= lo[0]
            && p[1] >= lo[1]
            && p[2] >= lo[2]
            && p[0] <= hi[0]
            && p[1] <= hi[1]
            && p[2] <= hi[2]
    };

    let mut next_id = tracks.iter().map(|t| t.id).max().unwrap_or(0) + 1;
    let mut out = Vec::with_capacity(tracks.len());

    for tr in tracks {
        if tr.points_vox.len() < 2 {
            continue;
        }
        if tr.points_vox.iter().all(|&p| in_box(p)) {
            out.push(tr);
            continue;
        }

        let mut chains: Vec<Vec<[f32; 3]>> = Vec::new();
        let mut cur: Vec<[f32; 3]> = Vec::new();
        for w in tr.points_vox.windows(2) {
            if let Some((q0, q1)) = clip_segment_aabb(w[0], w[1], lo, hi) {
                if let Some(&last) = cur.last() {
                    if norm3(sub3(last, q0)) > 1e-2 {
                        if cur.len() >= 2 {
                            chains.push(std::mem::take(&mut cur));
                        } else {
                            cur.clear();
                        }
                        cur.push(q0);
                    }
                } else {
                    cur.push(q0);
                }
                if cur.last().map_or(true, |&last| norm3(sub3(last, q1)) > 1e-3) {
                    cur.push(q1);
                }
            } else if cur.len() >= 2 {
                chains.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
        if cur.len() >= 2 {
            chains.push(cur);
        }

        let mut emitted = 0usize;
        for ch_vox in chains {
            let ch_nm: Vec<[f32; 3]> = ch_vox
                .iter()
                .map(|&p| super::bridge::vox_to_nm(p, target_apix_nm, target_origin_nm))
                .collect();
            let len_nm: f32 = ch_nm.windows(2).map(|w| norm3(sub3(w[1], w[0]))).sum();
            if len_nm < min_len_nm {
                continue;
            }
            let mut piece = tr.clone();
            if emitted > 0 {
                piece.id = next_id;
                next_id += 1;
            }
            emitted += 1;
            piece.points_vox = ch_vox;
            piece.points_nm = ch_nm;
            piece.length_nm = len_nm;
            out.push(piece);
        }
    }
    out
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
                verified_on_bin: None,
                level_source: None,
                discovery: None,
                target_verified_z: None,
                trunk_replication_z: None,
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
                verified_on_bin: None,
                level_source: None,
                discovery: None,
                target_verified_z: None,
                trunk_replication_z: None,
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
        // Pure bin1 (3.813 Å/px) Gaussian noise volume (224x224x96 = 85.4x85.4x36.6 nm, diagonal 126 nm > 78 nm!
        // Sized per Codex Day-1 audit so 78 nm tracks COULD physically fit if FPs existed):
        // default PyramidMode::Auto routes through ScaleRoute::BinToFineBaseThenCoarsePrior { base_bin: 2 }
        // (L0 bin4 -> L1 bin2 -> L2 bin1) and MUST produce 0 false positives!
        let dims = [224, 224, 96];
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
        // MUST split the tightly-packed MIDDLE strand (y=38.5 nm) without spawning Z-flank twins!
        assert_eq!(
            tracks.len(),
            3,
            "bin1 3-level pyramid MUST recover all 3 parallel 10.5 nm strands without Z-flank duplicates, got {:?}",
            details
        );
        // Strict per-strand 3D identity assertion (Codex Day-1 audit):
        // Specifically verify the MIDDLE strand (y ≈ 38.5 nm) is recovered (FineResidual or CoarsePriorSplit)
        // and all 3 strands are uniquely matched to their ground-truth (y, z=16.0 nm) coordinates!
        for &target_y in &[28.0f32, 38.5, 49.0] {
            let matches: Vec<_> = graph
                .tracks
                .iter()
                .filter(|t| {
                    let my: f32 = t.points_nm.iter().map(|p| p[1]).sum::<f32>() / t.points_nm.len().max(1) as f32;
                    let mz: f32 = t.points_nm.iter().map(|p| p[2]).sum::<f32>() / t.points_nm.len().max(1) as f32;
                    (my - target_y).abs() < 2.0 && (mz - 16.0).abs() < 2.5
                })
                .collect();
            assert_eq!(
                matches.len(),
                1,
                "expected exactly 1 unique strand near (y={target_y}, z=16.0) nm, got {:?} in {:?}",
                matches.len(),
                details
            );
            if (target_y - 38.5).abs() < 0.1 {
                assert!(
                    matches!(
                        matches[0].scale_origin,
                        ScaleOrigin::FineResidual | ScaleOrigin::CoarsePriorSplit | ScaleOrigin::Native
                    ),
                    "middle strand must be a verified SingleFilament, got {:?}",
                    details
                );
            }
        }
        assert!(
            graph.tracks.iter().any(|t| {
                let my: f32 = t.points_nm.iter().map(|p| p[1]).sum::<f32>() / t.points_nm.len().max(1) as f32;
                (my - 38.5).abs() < 2.0 && matches!(t.scale_origin, ScaleOrigin::FineResidual | ScaleOrigin::CoarsePriorSplit | ScaleOrigin::Native)
            }),
            "middle strand must be cleanly resolved in {:?}",
            details
        );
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

    #[test]
    fn level_replication_rejects_transplanted_trunks_on_pure_noise() {
        let dims = [64, 64, 32];
        let aff = super::super::grid::VolumeAffine::new(dims, [15.25; 3], [0.0; 3], true).unwrap();
        let apix_nm = [1.525f32; 3];
        let mut st = 0xCAFE_BABEu64;
        let mut lcg = || -> f32 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32) / (u32::MAX as f32) - 0.5
        };
        let noise: Vec<f32> = (0..dims[0] * dims[1] * dims[2])
            .map(|_| (lcg() + lcg() + lcg() + lcg()) * 1.4)
            .collect();
        let mut trunks = Vec::new();
        for (ti, &y_nm) in [20.0f32, 40.0, 60.0, 75.0].iter().enumerate() {
            let pts_nm: Vec<[f32; 3]> = (10..=80).step_by(4).map(|x| [x as f32, y_nm, 24.0]).collect();
            let pts_vox: Vec<[f32; 3]> = pts_nm.iter().map(|&p| nm_to_vox(p, apix_nm, [0.0; 3])).collect();
            trunks.push(DetectedTrack {
                id: 100_000 + ti as u32,
                kind: TrackKind::UnresolvedBundle,
                scale_origin: ScaleOrigin::CoarseInherited,
                parent_trunk_id: None,
                points_vox: pts_vox,
                points_nm: pts_nm,
                length_nm: 70.0,
                mean_score: 6.5,
                verified_z: 7.5,
                verified_on_bin: Some(4),
                level_source: Some("external".into()),
                discovery: Some("coarseInherited".into()),
                target_verified_z: None,
                trunk_replication_z: None,
            });
        }
        let (kept, dropped, level_ok) = verify_level_replication(trunks, &noise, &aff);
        assert!(!level_ok || kept.is_empty(), "transplanted trunks on pure noise must fail level replication: kept={} dropped={dropped}", kept.len());
        assert!(dropped >= 3, "expected >= 3 dropped trunks on pure noise, got {dropped}");
    }

    #[test]
    fn cluster_guide_rois_separates_distant_bundles_and_bounds_voxel_budget() {
        let apix_nm = [0.3813f32; 3];
        let mk = |id, x0: f32, y0: f32| {
            let pts_nm: Vec<[f32; 3]> = (0..10).map(|k| [x0 + k as f32 * 5.0, y0, 80.0]).collect();
            let pts_vox: Vec<[f32; 3]> = pts_nm.iter().map(|&p| nm_to_vox(p, apix_nm, [0.0; 3])).collect();
            DetectedTrack {
                id,
                kind: TrackKind::SingleFilament,
                scale_origin: ScaleOrigin::Native,
                parent_trunk_id: None,
                points_vox: pts_vox,
                points_nm: pts_nm,
                length_nm: 45.0,
                mean_score: 6.0,
                verified_z: 7.0,
                verified_on_bin: Some(2),
                level_source: Some("external".into()),
                discovery: Some("native".into()),
                target_verified_z: None,
                trunk_replication_z: None,
            }
        };
        let t1 = mk(1, 30.0, 30.0);
        let t2 = mk(2, 310.0, 310.0);
        let boxes = cluster_guide_rois_nm(&[t1, t2], [1024, 1024, 512], apix_nm, [0.0; 3], 20.0, 32_000_000);
        assert_eq!(boxes.len(), 2, "two distant corner tracks MUST yield 2 separate compact sub-ROIs, got {boxes:?}");
        for (_, d) in &boxes {
            assert!(d[0] * d[1] * d[2] <= 32_000_000);
        }
    }

    #[test]
    fn clip_tracks_to_target_fov_clips_boundary_and_drops_halo_tracks() {
        let dims = [100, 100, 50];
        let apix_nm = [0.5f32; 3]; // 50 x 50 x 25 nm FOV
        let origin_nm = [0.0f32; 3];
        let mk = |id, pts_vox: Vec<[f32; 3]>| {
            let pts_nm: Vec<[f32; 3]> = pts_vox
                .iter()
                .map(|&p| vox_to_nm(p, apix_nm, origin_nm))
                .collect();
            let len_nm: f32 = pts_nm.windows(2).map(|w| norm3(sub3(w[1], w[0]))).sum();
            DetectedTrack {
                id,
                kind: TrackKind::SingleFilament,
                scale_origin: ScaleOrigin::Native,
                parent_trunk_id: None,
                points_vox: pts_vox,
                points_nm: pts_nm,
                length_nm: len_nm,
                mean_score: 6.0,
                verified_z: 7.0,
                verified_on_bin: Some(2),
                level_source: Some("external".into()),
                discovery: Some("native".into()),
                target_verified_z: None,
                trunk_replication_z: None,
            }
        };
        // 1. Completely inside (len = 35 nm) -> unchanged
        let inside = mk(1, vec![[10.0, 50.0, 25.0], [80.0, 50.0, 25.0]]);
        // 2. Purely in outer halo (x = -30..-10) -> dropped
        let halo_only = mk(2, vec![[-30.0, 50.0, 25.0], [-10.0, 50.0, 25.0]]);
        // 3. Crosses X=0 boundary (x = -40..80 -> clipped to 0..80, len = 40 nm) -> kept & clipped
        let cross = mk(3, vec![[-40.0, 30.0, 25.0], [80.0, 30.0, 25.0]]);
        // 4. Short corner graze (x = -40..10 -> clipped 0..10 = 5 nm < 28 nm) -> dropped
        let graze = mk(4, vec![[-40.0, 70.0, 25.0], [10.0, 70.0, 25.0]]);

        let out = clip_tracks_to_target_fov(vec![inside, halo_only, cross, graze], dims, apix_nm, origin_nm, 28.0);
        assert_eq!(out.len(), 2, "expected inside + clipped crossing track only, got {out:?}");
        assert_eq!(out[0].id, 1);
        assert!((out[0].length_nm - 35.0).abs() < 1e-3);
        assert_eq!(out[1].id, 3);
        assert!((out[1].points_vox[0][0] - 0.0).abs() < 1e-4);
        assert!((out[1].points_vox[1][0] - 80.0).abs() < 1e-4);
        assert!((out[1].length_nm - 40.0).abs() < 1e-3);
        for tr in &out {
            for &p in &tr.points_vox {
                assert!(p[0] >= 0.0 && p[0] <= 99.0 && p[1] >= 0.0 && p[1] <= 99.0 && p[2] >= 0.0 && p[2] <= 49.0);
            }
        }
    }

    #[test]
    fn stitch_and_dedup_tiled_tracks_merges_seam_and_preserves_parallel_strands() {
        let apix_nm = [0.7626f32; 3];
        let origin_nm = [0.0f32; 3];
        let mk = |id, xs: &[f32], y_nm: f32| {
            let pts_nm: Vec<[f32; 3]> = xs.iter().map(|&x| [x, y_nm, 50.0]).collect();
            let pts_vox: Vec<[f32; 3]> = pts_nm.iter().map(|&p| nm_to_vox(p, apix_nm, origin_nm)).collect();
            let len_nm: f32 = pts_nm.windows(2).map(|w| norm3(sub3(w[1], w[0]))).sum();
            DetectedTrack {
                id,
                kind: TrackKind::SingleFilament,
                scale_origin: ScaleOrigin::Native,
                parent_trunk_id: None,
                points_vox: pts_vox,
                points_nm: pts_nm,
                length_nm: len_nm,
                mean_score: 6.5,
                verified_z: 8.0,
                verified_on_bin: Some(2),
                level_source: Some("target".into()),
                discovery: Some("native".into()),
                target_verified_z: None,
                trunk_replication_z: None,
            }
        };
        let xs_a: Vec<f32> = (0..=30).map(|i| i as f32 * 5.0).collect(); // 0..150 nm
        let xs_b: Vec<f32> = (22..=48).map(|i| i as f32 * 5.0).collect(); // 110..240 nm (40 nm overlap!)
        let xs_c: Vec<f32> = (4..=40).map(|i| i as f32 * 5.0).collect(); // 20..200 nm at y=60 nm (10 nm parallel neighbor!)
        let out = stitch_and_dedup_tiled_tracks_world_nm(
            vec![mk(1, &xs_a, 50.0), mk(2, &xs_b, 50.0), mk(3, &xs_c, 60.0)],
            apix_nm,
            origin_nm,
            4.5,
        );
        assert_eq!(out.len(), 2, "seam-overlapping tracks must stitch into 1 while keeping 10 nm neighbor separate, got {out:?}");
        assert!(out[0].length_nm > 235.0, "stitched track should span ~240 nm, got {}", out[0].length_nm);
        assert!((out[1].length_nm - 180.0).abs() < 2.0, "parallel neighbor must remain intact, got {}", out[1].length_nm);

        // Verify gpt-6.3-astra C7 counterexample: [0..160] + [80..200] (67% of B overlaps A!)
        // MUST stitch to ~200 nm rather than discarding the 40 nm extension as a duplicate!
        let xs_l: Vec<f32> = (0..=32).map(|i| i as f32 * 5.0).collect(); // 0..160 nm
        let xs_r: Vec<f32> = (16..=40).map(|i| i as f32 * 5.0).collect(); // 80..200 nm
        let ext = stitch_and_dedup_tiled_tracks_with_tiles(
            vec![(1, mk(10, &xs_l, 50.0)), (2, mk(11, &xs_r, 50.0))],
            apix_nm,
            origin_nm,
            4.5,
        );
        assert_eq!(ext.len(), 1);
        assert!(
            ext[0].length_nm > 195.0,
            "67%-overlapping distinct-tile extension [0..160]+[80..200] MUST stitch to ~200 nm, got {}",
            ext[0].length_nm
        );
    }

    #[test]
    fn bundle_continuation_prior_extends_axially_and_stops_at_membrane_wall() {
        let dims = [120, 40, 20];
        let apix_nm = [1.0f32; 3];
        let origin_nm = [0.0f32; 3];
        let pts_nm: Vec<[f32; 3]> = (10..=50).step_by(4).map(|x| [x as f32, 20.0, 10.0]).collect();
        let pts_vox = pts_nm.clone();
        let tr = DetectedTrack {
            id: 1,
            kind: TrackKind::SingleFilament,
            scale_origin: ScaleOrigin::Native,
            parent_trunk_id: None,
            points_vox: pts_vox,
            points_nm: pts_nm,
            length_nm: 90.0,
            mean_score: 7.0,
            verified_z: 8.5,
            verified_on_bin: Some(2),
            level_source: Some("target".into()),
            discovery: Some("native".into()),
            target_verified_z: None,
            trunk_replication_z: None,
        };
        // Place 1-voxel membrane wall at x = 68 nm AND side wall at y = 26 nm (6 nm from strand!)
        let mut excl = vec![false; dims[0] * dims[1] * dims[2]];
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                excl[(z * dims[1] + y) * dims[0] + 68] = true;
            }
            for x in 0..dims[0] {
                excl[(z * dims[1] + 26) * dims[0] + x] = true;
            }
        }
        let prior = build_bundle_continuation_prior(&[], &[tr], dims, apix_nm, origin_nm, &excl, 14.0, 45.0);
        // Inside lumen before wall (x=62, y=20, z=10) -> MUST be covered by axial continuation!
        assert!(prior.env_mask[(10 * dims[1] + 20) * dims[0] + 62], "axial continuation should cover lumen before membrane");
        // Immediately BEYOND membrane wall (x=69, 70, 88) -> MUST NOT punch through 1-voxel membrane wall (`C4`)!
        for x_out in [69usize, 70, 72, 88] {
            assert!(
                !prior.env_mask[(10 * dims[1] + 20) * dims[0] + x_out],
                "prior MUST NOT punch through axial membrane wall at x={x_out}!"
            );
        }
        // Immediately BEYOND side membrane wall (y=27, 28, 30) despite 14 nm stamp radius -> MUST NOT punch through (`C4`)!
        for y_out in [27usize, 28, 30] {
            assert!(
                !prior.env_mask[(10 * dims[1] + y_out) * dims[0] + 30],
                "spherical body stamp MUST NOT punch across side membrane wall at y={y_out}!"
            );
        }
    }

    #[test]
    fn stitch_never_swallows_shallow_crossing_strands_and_dedup_drops_short_high_z_twin() {
        let apix_nm = [1.0f32; 3];
        let origin_nm = [0.0f32; 3];
        let mk = |id, pts_nm: Vec<[f32; 3]>, vz: f32| {
            let pts_vox: Vec<[f32; 3]> = pts_nm.iter().map(|&p| nm_to_vox(p, apix_nm, origin_nm)).collect();
            let len_nm: f32 = pts_nm.windows(2).map(|w| norm3(sub3(w[1], w[0]))).sum();
            DetectedTrack {
                id,
                kind: TrackKind::SingleFilament,
                scale_origin: ScaleOrigin::Native,
                parent_trunk_id: None,
                points_vox: pts_vox,
                points_nm: pts_nm,
                length_nm: len_nm,
                mean_score: 6.5,
                verified_z: vz,
                verified_on_bin: Some(2),
                level_source: Some("target".into()),
                discovery: Some("native".into()),
                target_verified_z: None,
                trunk_replication_z: None,
            }
        };
        // Claude M1 counterexample: 21.8° crossing strands (cos = 0.928) MUST remain 2 separate tracks!
        let a = mk(1, (0..=50).map(|i| [i as f32 * 4.0, 100.0, 20.0]).collect(), 8.0);
        let b = mk(2, (0..=60).map(|i| {
            let x = -20.0 + i as f32 * 4.0;
            [x, 100.0 + 0.4 * (x - 100.0), 20.0]
        }).collect(), 8.0);
        let out_cross = stitch_and_dedup_tiled_tracks_world_nm(vec![a, b], apix_nm, origin_nm, 4.5);
        assert_eq!(out_cross.len(), 2, "21.8° crossing strands MUST NOT be merged or deleted, got {out_cross:?}");

        // Party A M-A8 counterexample: short high-Z duplicate (90 nm, vz=9.2) vs long track (200 nm, vz=8.1)
        // MUST keep only the 200 nm full track (zero overlapping twin)!
        let long_tr = mk(10, (0..=50).map(|i| [i as f32 * 4.0, 50.0, 20.0]).collect(), 8.1);
        let short_dup = mk(11, (10..=32).map(|i| [i as f32 * 4.0, 50.5, 20.0]).collect(), 9.2);
        let dedup = dedup_fine_tracks_world_nm(vec![short_dup, long_tr], 4.5);
        assert_eq!(dedup.len(), 1, "short high-Z duplicate must be dropped in favor of full track, got {dedup:?}");
        assert!(dedup[0].length_nm > 195.0, "surviving track must be the 200 nm track, got {}", dedup[0].length_nm);
    }
}
