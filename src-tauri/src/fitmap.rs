//! Bounded local rigid-body correlation fitting (`fitmap`) of an atomic model
//! into a cryo-ET / cryo-EM `DensityGrid`.
//!
//! Uses alternating translation and rotation steepest ascent with adaptive
//! step-size control (`0.5 -> 0.01` grid samples) on exact analytic trilinear
//! gradients of either a simulated Gaussian map (`SimMap`, default) or direct
//! atom density (`Atoms`), enforcing polarity (`sign`), `C_after > 0`, hard
//! shift/angle bounds, and out-of-bounds guards so noisy tomograms never drift.

use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::density_grid::DensityGrid;
use crate::geom3::{
    mat4_mul, mat4_reorthonormalize, mat4_rigid_inverse, mat4_rotation_about,
    mat4_rotation_angle_axis, mat4_transform_point, mat4_translation, Mat4d, MAT4_IDENTITY,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum FitMode {
    SimMap {
        resolution_a: f64,
        #[serde(default = "default_mask_frac")]
        mask_frac: f64,
        #[serde(default = "default_true")]
        about_mean: bool,
    },
    Atoms,
}

fn default_mask_frac() -> f64 { 0.2 }
fn default_true() -> bool { true }

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FitOpts {
    pub mode: FitMode,
    /// `+1.0` for bright density, `-1.0` for dark cryo-ET density.
    pub sign: f32,
    #[serde(default = "default_true")]
    pub translate: bool,
    #[serde(default = "default_true")]
    pub rotate: bool,
    #[serde(default = "default_max_steps")]
    pub max_steps: u32,
    #[serde(default = "default_step_max")]
    pub step_max: f64,
    #[serde(default = "default_step_min")]
    pub step_min: f64,
    pub max_shift_a: f64,
    pub max_angle_deg: f64,
    pub start: Mat4d,
}

fn default_max_steps() -> u32 { 2000 }
fn default_step_max() -> f64 { 0.5 }
fn default_step_min() -> f64 { 0.01 }

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FitResult {
    pub transform: Mat4d,
    pub delta: Mat4d,
    pub shift_a: f64,
    pub angle_deg: f64,
    pub axis: [f64; 3],
    pub steps: u32,
    pub converged: bool,
    pub hit_bound: bool,
    pub improved: bool,
    pub rejected_reason: Option<String>,
    pub cc_before: f64,
    pub cc_after: f64,
    pub points: u32,
    pub inside_before: u32,
    pub inside_after: u32,
    pub resolution_a: f64,
    pub provenance_note: String,
}

pub struct FitPoints {
    /// Sample points in model file coordinates (Å).
    pub xyz: Vec<[f64; 3]>,
    /// Positive weights (simulated map intensity or 1.0 for atoms).
    pub weights: Vec<f64>,
    /// Centroid of `xyz` in model file coordinates (Å).
    pub centroid: [f64; 3],
    pub resolution_a: f64,
}

/// Builds a simulated Gaussian electron-density point cloud (`SimMap`) from heavy atoms
/// with `sigma = resolution / (pi * sqrt(2))` and grid spacing `resolution / 3`.
pub fn build_sim_map_points(
    atom_xyz_a: &[[f32; 3]],
    atom_z: &[u8],
    resolution_a: f64,
    mask_frac: f64,
) -> FitPoints {
    let res = resolution_a.max(3.0);
    let sigma = res / (std::f64::consts::PI * std::f64::consts::SQRT_2);
    let h = (res / 3.0).max(1.0);
    let cut = (4.0 * sigma).min(24.0);
    if atom_xyz_a.is_empty() {
        return FitPoints { xyz: vec![], weights: vec![], centroid: [0.0; 3], resolution_a: res };
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &p in atom_xyz_a {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k] as f64 - cut);
            hi[k] = hi[k].max(p[k] as f64 + cut);
        }
    }
    let mut n = [
        (((hi[0] - lo[0]) / h).ceil() as usize + 1).max(2),
        (((hi[1] - lo[1]) / h).ceil() as usize + 1).max(2),
        (((hi[2] - lo[2]) / h).ceil() as usize + 1).max(2),
    ];
    // Cap simulated grid at 128^3 so huge complexes stay snappy
    let max_side = 128usize;
    let scale = (n[0].max(n[1]).max(n[2]) as f64 / max_side as f64).max(1.0);
    let h = h * scale;
    for k in 0..3 {
        n[k] = (((hi[k] - lo[k]) / h).ceil() as usize + 1).clamp(2, max_side + 1);
    }
    let mut sim = vec![0.0f32; n[0] * n[1] * n[2]];
    let r_vox = (cut / h).ceil() as isize;
    let inv2s2 = -0.5 / (sigma * sigma);

    for (idx, &p) in atom_xyz_a.iter().enumerate() {
        let amp = atom_z.get(idx).copied().unwrap_or(6).max(1) as f64;
        let gx = (p[0] as f64 - lo[0]) / h;
        let gy = (p[1] as f64 - lo[1]) / h;
        let gz = (p[2] as f64 - lo[2]) / h;
        let ix0 = (gx.floor() as isize - r_vox).max(0) as usize;
        let ix1 = (gx.ceil() as isize + r_vox).min(n[0] as isize - 1) as usize;
        let iy0 = (gy.floor() as isize - r_vox).max(0) as usize;
        let iy1 = (gy.ceil() as isize + r_vox).min(n[1] as isize - 1) as usize;
        let iz0 = (gz.floor() as isize - r_vox).max(0) as usize;
        let iz1 = (gz.ceil() as isize + r_vox).min(n[2] as isize - 1) as usize;
        for z in iz0..=iz1 {
            let dz = (lo[2] + z as f64 * h) - p[2] as f64;
            let dz2 = dz * dz;
            for y in iy0..=iy1 {
                let dy = (lo[1] + y as f64 * h) - p[1] as f64;
                let dy2 = dy * dy + dz2;
                let row = (z * n[1] + y) * n[0];
                for x in ix0..=ix1 {
                    let dx = (lo[0] + x as f64 * h) - p[0] as f64;
                    let d2 = dx * dx + dy2;
                    if d2 <= cut * cut {
                        sim[row + x] += (amp * (d2 * inv2s2).exp()) as f32;
                    }
                }
            }
        }
    }

    let smax = sim.iter().copied().fold(0.0f32, f32::max) as f64;
    let thresh = (smax * mask_frac.clamp(0.01, 0.9)) as f32;
    let mut xyz = Vec::new();
    let mut weights = Vec::new();
    let mut cent = [0.0f64; 3];
    let mut wsum = 0.0f64;
    for z in 0..n[2] {
        for y in 0..n[1] {
            let row = (z * n[1] + y) * n[0];
            for x in 0..n[0] {
                let s = sim[row + x];
                if s >= thresh {
                    let p = [lo[0] + x as f64 * h, lo[1] + y as f64 * h, lo[2] + z as f64 * h];
                    let w = s as f64;
                    xyz.push(p);
                    weights.push(w);
                    for k in 0..3 {
                        cent[k] += w * p[k];
                    }
                    wsum += w;
                }
            }
        }
    }
    if wsum > 0.0 {
        for c in &mut cent {
            *c /= wsum;
        }
    }
    FitPoints { xyz, weights, centroid: cent, resolution_a: res }
}

pub fn build_atom_points(atom_xyz_a: &[[f32; 3]], resolution_a: f64) -> FitPoints {
    let n = atom_xyz_a.len();
    let mut cent = [0.0f64; 3];
    let xyz: Vec<[f64; 3]> = atom_xyz_a
        .iter()
        .map(|&p| {
            let q = [p[0] as f64, p[1] as f64, p[2] as f64];
            for k in 0..3 { cent[k] += q[k]; }
            q
        })
        .collect();
    if n > 0 {
        for c in &mut cent { *c /= n as f64; }
    }
    FitPoints { xyz, weights: vec![1.0; n], centroid: cent, resolution_a }
}

/// Evaluates objective value, correlation-about-mean, gradient (Å⁻¹), torque, and in-bounds count.
fn eval_objective(
    pts: &FitPoints,
    grid: &DensityGrid,
    t: &Mat4d,
    sign: f64,
    about_mean: bool,
    atoms_only: bool,
) -> (f64, [f64; 3], [f64; 3], u32) {
    let n = pts.xyz.len();
    if n < 4 {
        return (0.0, [0.0; 3], [0.0; 3], 0);
    }
    let cent_cur = mat4_transform_point(t, pts.centroid);
    let inv_sp = [
        1.0 / grid.spacing_a[0].max(1e-6) as f64,
        1.0 / grid.spacing_a[1].max(1e-6) as f64,
        1.0 / grid.spacing_a[2].max(1e-6) as f64,
    ];
    let mean_g = grid.mean as f64;
    let std_g = (grid.std as f64).max(1e-6);

    // Sample all transformed points in parallel (out-of-bounds points get grid mean -> v'=0, g=0 so N stays fixed!)
    let sampled: Vec<(f64, [f64; 3], [f64; 3], bool)> = pts
        .xyz
        .par_iter()
        .map(|&p0| {
            let x = mat4_transform_point(t, p0);
            let gcoord = grid.angstrom_to_grid(x);
            if let Some((v_raw, gr_grid)) = grid.sample_grad(gcoord) {
                let v = sign * (v_raw - mean_g) / std_g;
                let g_a = [
                    sign * gr_grid[0] * inv_sp[0] / std_g,
                    sign * gr_grid[1] * inv_sp[1] / std_g,
                    sign * gr_grid[2] * inv_sp[2] / std_g,
                ];
                let r = [x[0] - cent_cur[0], x[1] - cent_cur[1], x[2] - cent_cur[2]];
                (v, g_a, r, true)
            } else {
                (0.0, [0.0; 3], [0.0; 3], false)
            }
        })
        .collect();

    let inside = sampled.iter().filter(|s| s.3).count() as u32;
    if inside < 4 {
        return (0.0, [0.0; 3], [0.0; 3], inside);
    }

    if atoms_only {
        let mut sum_v = 0.0f64;
        let mut grad = [0.0f64; 3];
        let mut torq = [0.0f64; 3];
        for (i, &(v, g, r, _)) in sampled.iter().enumerate() {
            let w = pts.weights[i];
            sum_v += w * v;
            for k in 0..3 { grad[k] += w * g[k]; }
            torq[0] += w * (r[1] * g[2] - r[2] * g[1]);
            torq[1] += w * (r[2] * g[0] - r[0] * g[2]);
            torq[2] += w * (r[0] * g[1] - r[1] * g[0]);
        }
        return (sum_v / n as f64, grad, torq, inside);
    }

    let wm = if about_mean {
        pts.weights.iter().sum::<f64>() / n as f64
    } else {
        0.0
    };
    let vm = if about_mean {
        sampled.iter().map(|s| s.0).sum::<f64>() / n as f64
    } else {
        0.0
    };

    let mut sw2 = 0.0f64;
    let mut su2 = 0.0f64;
    let mut swu = 0.0f64;
    let mut swg = [0.0f64; 3];
    let mut sug = [0.0f64; 3];
    let mut swrg = [0.0f64; 3];
    let mut surg = [0.0f64; 3];

    for (i, &(v, g, r, _)) in sampled.iter().enumerate() {
        let w = pts.weights[i] - wm;
        let u = v - vm;
        sw2 += w * w;
        su2 += u * u;
        swu += w * u;
        let rg = [r[1] * g[2] - r[2] * g[1], r[2] * g[0] - r[0] * g[2], r[0] * g[1] - r[1] * g[0]];
        for k in 0..3 {
            swg[k] += w * g[k];
            sug[k] += u * g[k];
            swrg[k] += w * rg[k];
            surg[k] += u * rg[k];
        }
    }
    let nw = sw2.sqrt();
    let nu = su2.sqrt();
    if nw < 1e-12 || nu < 1e-12 {
        return (0.0, [0.0; 3], [0.0; 3], inside);
    }
    let cc = swu / (nw * nu);
    let denom = nw * nu * nu * nu;
    let grad = [
        (su2 * swg[0] - swu * sug[0]) / denom,
        (su2 * swg[1] - swu * sug[1]) / denom,
        (su2 * swg[2] - swu * sug[2]) / denom,
    ];
    let torq = [
        (su2 * swrg[0] - swu * surg[0]) / denom,
        (su2 * swrg[1] - swu * surg[1]) / denom,
        (su2 * swrg[2] - swu * surg[2]) / denom,
    ];
    (cc, grad, torq, inside)
}

/// Runs bounded local rigid-body steepest-ascent refinement in `grid`.
pub fn fit_rigid(pts: &FitPoints, grid: &DensityGrid, opts: &FitOpts, cancel: &AtomicBool) -> FitResult {
    let sign = if opts.sign >= 0.0 { 1.0f64 } else { -1.0f64 };
    let (about_mean, atoms_only) = match opts.mode {
        FitMode::SimMap { about_mean, .. } => (about_mean, false),
        FitMode::Atoms => (false, true),
    };
    let n = pts.xyz.len();
    let base_res = |reason: Option<String>, cc0: f64, in0: u32| FitResult {
        transform: opts.start,
        delta: MAT4_IDENTITY,
        shift_a: 0.0,
        angle_deg: 0.0,
        axis: [0.0, 0.0, 1.0],
        steps: 0,
        converged: false,
        hit_bound: false,
        improved: false,
        rejected_reason: reason,
        cc_before: cc0,
        cc_after: cc0,
        points: n as u32,
        inside_before: in0,
        inside_after: in0,
        resolution_a: pts.resolution_a,
        provenance_note: "Local rigid-body refinement (unvalidated; verify absolute handedness)".to_string(),
    };

    if n < 8 || grid.std < 1e-8 {
        return base_res(Some("点集太少或密度方差接近零，无法拟合".to_string()), 0.0, 0);
    }

    let (cc_before, _, _, inside_before) = eval_objective(pts, grid, &opts.start, sign, about_mean, atoms_only);
    if (inside_before as f64) < (n as f64) * 0.5 {
        return base_res(Some("超过 50% 的分子采样点在当前密度范围之外".to_string()), cc_before, inside_before);
    }

    let inv_sp = [
        1.0 / grid.spacing_a[0].max(1e-6) as f64,
        1.0 / grid.spacing_a[1].max(1e-6) as f64,
        1.0 / grid.spacing_a[2].max(1e-6) as f64,
    ];
    let start_inv = mat4_rigid_inverse(&opts.start);
    let mut t = opts.start;
    let mut step = opts.step_max.max(opts.step_min);
    let mut steps = 0u32;
    let mut hit_bound = false;

    while steps < opts.max_steps && step > opts.step_min {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let t0 = t;
        let mut moved_substeps = 0u32;

        for sub in 0..4 {
            let do_trans = opts.translate && (!opts.rotate || sub % 2 == 0);
            let do_rot = opts.rotate && (!opts.translate || sub % 2 == 1);
            let (_, grad, torq, _) = eval_objective(pts, grid, &t, sign, about_mean, atoms_only);

            if do_trans {
                let gd = [grad[0] * inv_sp[0], grad[1] * inv_sp[1], grad[2] * inv_sp[2]];
                let gl = (gd[0] * gd[0] + gd[1] * gd[1] + gd[2] * gd[2]).sqrt();
                if gl > 1e-12 {
                    let s = step / gl;
                    t = mat4_mul(&mat4_translation([grad[0] * s, grad[1] * s, grad[2] * s]), &t);
                    moved_substeps += 1;
                }
            } else if do_rot {
                let tl = (torq[0] * torq[0] + torq[1] * torq[1] + torq[2] * torq[2]).sqrt();
                if tl > 1e-12 {
                    let axis = [torq[0] / tl, torq[1] / tl, torq[2] / tl];
                    let cent_cur = mat4_transform_point(&t, pts.centroid);
                    // Scale rotation angle so the fastest point moves by `step` grid samples
                    let mut max_speed = 0.0f64;
                    for &p0 in &pts.xyz {
                        let x = mat4_transform_point(&t, p0);
                        let r = [x[0] - cent_cur[0], x[1] - cent_cur[1], x[2] - cent_cur[2]];
                        let v = [
                            axis[1] * r[2] - axis[2] * r[1],
                            axis[2] * r[0] - axis[0] * r[2],
                            axis[0] * r[1] - axis[1] * r[0],
                        ];
                        let vg = (v[0] * inv_sp[0]).powi(2) + (v[1] * inv_sp[1]).powi(2) + (v[2] * inv_sp[2]).powi(2);
                        if vg > max_speed {
                            max_speed = vg;
                        }
                    }
                    let max_speed = max_speed.sqrt();
                    if max_speed > 1e-9 {
                        let angle = (step / max_speed).min(0.25);
                        t = mat4_mul(&mat4_rotation_about(axis, angle, cent_cur), &t);
                        moved_substeps += 1;
                    }
                }
            }
            steps += 1;
        }
        mat4_reorthonormalize(&mut t);

        // Measure net displacement across the 4-step segment in grid samples
        let mut net_motion = 0.0f64;
        for &p0 in &pts.xyz {
            let x0 = mat4_transform_point(&t0, p0);
            let x1 = mat4_transform_point(&t, p0);
            let d2 = ((x1[0] - x0[0]) * inv_sp[0]).powi(2)
                + ((x1[1] - x0[1]) * inv_sp[1]).powi(2)
                + ((x1[2] - x0[2]) * inv_sp[2]).powi(2);
            if d2 > net_motion {
                net_motion = d2;
            }
        }
        net_motion = net_motion.sqrt();

        // Check hard bounds from starting pose
        let delta = mat4_mul(&t, &start_inv);
        let c0 = mat4_transform_point(&opts.start, pts.centroid);
        let c1 = mat4_transform_point(&t, pts.centroid);
        let shift_a = ((c1[0] - c0[0]).powi(2) + (c1[1] - c0[1]).powi(2) + (c1[2] - c0[2]).powi(2)).sqrt();
        let (ang_rad, _) = mat4_rotation_angle_axis(&delta);
        if shift_a > opts.max_shift_a || ang_rad.to_degrees() > opts.max_angle_deg {
            t = t0;
            hit_bound = true;
            break;
        }

        let path_len = (moved_substeps.max(1) as f64) * step;
        if net_motion < 0.25 * path_len {
            step *= 0.5;
        } else {
            step = (step * 1.2).min(opts.step_max);
        }
    }

    let (cc_after, _, _, inside_after) = eval_objective(pts, grid, &t, sign, about_mean, atoms_only);
    let oob_frac = 1.0 - (inside_after as f64 / n as f64);
    let mut rejected = None;
    let improved = if oob_frac > 0.15 {
        rejected = Some(format!("拟合后越界点比例过高 ({:.1}%)", oob_frac * 100.0));
        false
    } else if !atoms_only && cc_after <= 0.0 {
        rejected = Some(format!("拟合相关系数非正 (CC = {cc_after:.3})，请检查密度正负极性或初始位置"));
        false
    } else if cc_after <= cc_before + 1e-6 {
        rejected = Some("相关系数未提升，保持原始位姿".to_string());
        false
    } else {
        true
    };

    let final_t = if improved { t } else { opts.start };
    let delta = mat4_mul(&final_t, &start_inv);
    let c0 = mat4_transform_point(&opts.start, pts.centroid);
    let c1 = mat4_transform_point(&final_t, pts.centroid);
    let shift_a = ((c1[0] - c0[0]).powi(2) + (c1[1] - c0[1]).powi(2) + (c1[2] - c0[2]).powi(2)).sqrt();
    let (ang_rad, axis) = mat4_rotation_angle_axis(&delta);

    FitResult {
        transform: final_t,
        delta,
        shift_a,
        angle_deg: ang_rad.to_degrees(),
        axis,
        steps,
        converged: step <= opts.step_min,
        hit_bound,
        improved,
        rejected_reason: rejected,
        cc_before,
        cc_after: if improved { cc_after } else { cc_before },
        points: n as u32,
        inside_before,
        inside_after: if improved { inside_after } else { inside_before },
        resolution_a: pts.resolution_a,
        provenance_note: "Local rigid-body refinement (unvalidated; verify absolute handedness)".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitmap_recovers_displaced_and_rotated_synthetic_complex() {
        // Build asymmetric 12-atom cluster around (40, 40, 40) Å
        let atoms: Vec<[f32; 3]> = vec![
            [34.0, 38.0, 40.0], [37.0, 39.0, 41.0], [40.0, 37.0, 39.0], [43.0, 40.0, 40.0],
            [46.0, 42.0, 42.0], [42.0, 44.0, 38.0], [38.0, 45.0, 41.0], [35.0, 42.0, 43.0],
            [40.0, 40.0, 45.0], [41.0, 36.0, 36.0], [44.0, 38.0, 44.0], [36.0, 44.0, 37.0],
        ];
        let zs = vec![7u8; atoms.len()];

        // Generate synthetic cryo-ET dark density map (spacing 2 Å, 40³ grid) from TRUE atoms
        let n = [40, 40, 40];
        let apix = 2.0f32;
        let sigma = 3.2f32;
        let mut data = vec![0.0f32; 40 * 40 * 40];
        for z in 0..40 {
            for y in 0..40 {
                for x in 0..40 {
                    let px = x as f32 * apix;
                    let py = y as f32 * apix;
                    let pz = z as f32 * apix;
                    let mut acc = 0.0f32;
                    for &a in &atoms {
                        let d2 = (px - a[0]).powi(2) + (py - a[1]).powi(2) + (pz - a[2]).powi(2);
                        acc += (-d2 / (2.0 * sigma * sigma)).exp();
                    }
                    // Dark cryo-ET polarity (protein = negative density!)
                    data[(z * 40 + y) * 40 + x] = -acc;
                }
            }
        }
        let grid = DensityGrid::from_raw_f32(n, [apix; 3], [0.0; 3], data, 0.0).unwrap();

        // Displace atoms by +3.0 Å and rotate by 6° around (0, 0, 1)
        let perturb = mat4_mul(
            &mat4_translation([3.0, -2.0, 1.5]),
            &mat4_rotation_about([0.0, 0.0, 1.0], 6.0f64.to_radians(), [40.0, 40.0, 40.0]),
        );
        let moved: Vec<[f32; 3]> = atoms
            .iter()
            .map(|&p| {
                let q = mat4_transform_point(&perturb, [p[0] as f64, p[1] as f64, p[2] as f64]);
                [q[0] as f32, q[1] as f32, q[2] as f32]
            })
            .collect();

        // Map generated with sigma = 3.2 Å corresponds to resolution = sigma * pi * sqrt(2) = 14.22 Å
        let res_a = (sigma as f64) * std::f64::consts::PI * std::f64::consts::SQRT_2;
        let pts = build_sim_map_points(&moved, &zs, res_a, 0.2);
        let opts = FitOpts {
            mode: FitMode::SimMap { resolution_a: res_a, mask_frac: 0.2, about_mean: true },
            sign: -1.0,
            translate: true,
            rotate: true,
            max_steps: 2000,
            step_max: 0.5,
            step_min: 0.01,
            max_shift_a: 15.0,
            max_angle_deg: 25.0,
            start: MAT4_IDENTITY,
        };
        let res = fit_rigid(&pts, &grid, &opts, &AtomicBool::new(false));
        eprintln!(
            "fitmap debug: cc {:.4} -> {:.4}, steps={}, conv={}, hit_bound={}, shift={:.3}A, ang={:.2}deg",
            res.cc_before, res.cc_after, res.steps, res.converged, res.hit_bound, res.shift_a, res.angle_deg
        );
        assert!(res.improved, "fit did not improve: {:?}", res.rejected_reason);
        assert!(res.cc_after > 0.99, "expected CC > 0.99, got {}", res.cc_after);
        assert!(res.cc_after > res.cc_before + 0.15);

        // Verify fitted atoms landed back within < 0.2 Å of truth!
        let mut max_err = 0.0f64;
        for (p_moved, p_true) in moved.iter().zip(&atoms) {
            let q = mat4_transform_point(&res.transform, [p_moved[0] as f64, p_moved[1] as f64, p_moved[2] as f64]);
            let e = ((q[0] - p_true[0] as f64).powi(2) + (q[1] - p_true[1] as f64).powi(2) + (q[2] - p_true[2] as f64).powi(2)).sqrt();
            max_err = max_err.max(e);
        }
        assert!(max_err < 0.25, "max atom error after fit = {max_err:.3} A");
    }
}
