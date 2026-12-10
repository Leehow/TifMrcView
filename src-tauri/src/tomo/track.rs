//! Native patch tracking with tilted-plane affine warping, anisotropic
//! thick-slab correlation, excluded-view skipping, temporary coasting,
//! skip-2 cycle-closure edges, and model-predicted re-tracking.
//!
//! Reference patch warping accounts for both specimen pretilt across the tilt
//! axis (p = tan α₀) and depth slope along the axis (q = y_slope):
//!   A_i = cos θ_i + p sin θ_i,
//!   L_{b←a} = [[A_b / A_a, sin(θ_b − θ_a) · q / A_a], [0, 1]]
//! in aligned coordinates (u perpendicular to tilt axis, v along it).
//! Pairwise relative edges `EdgeObs` are preserved directly so bundle
//! adjustment optimizes relative displacements instead of Brownian-drift
//! chained endpoints.

use super::{check_cancel, geometry, median, Stack};
use anyhow::{bail, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct PatchConfig {
    pub nx: usize,
    pub ny: usize,
    pub size: usize,
}

impl PatchConfig {
    pub fn validate(self, w: usize, h: usize) -> Result<Self> {
        if self.nx == 0
            || self.ny == 0
            || self.nx * self.ny < 4
            || self.nx > 128
            || self.ny > 128
            || self.size < 16
            || self.size > w / self.nx
            || self.size > h / self.ny
        {
            bail!("patch 大小必须 ≤ X/Y 网格间距，至少四个 patch");
        }
        Ok(self)
    }
    pub fn default_for(w: usize, h: usize) -> Self {
        // Scale patch physical footprint with image resolution so bin=1/bin=2 (2K–4K)
        // stays at ~8–12 high-SNR patches across the FOV instead of 1,600 tiny noisy 80-px tiles.
        // At 1024×1024 this stays exact (10×10 / 80 px).
        let scale = (w.min(h) as f64 / 1024.0).max(1.0);
        let size = ((80.0 * scale).round() as usize)
            .clamp(16, 320)
            .min(w.min(h) / 2)
            .max(16);
        let spacing = (100.0 * scale).max(size as f64);
        Self {
            nx: ((w as f64 / spacing).round() as usize).max(2).min((w / size).min(24)),
            ny: ((h as f64 / spacing).round() as usize).max(2).min((h / size).min(24)),
            size,
        }
    }
    pub fn candidates(w: usize, h: usize) -> Vec<Self> {
        let mut out = vec![Self::default_for(w, h)];
        let scale = (w.min(h) as f64 / 1024.0).max(1.0);
        for (spacing, size) in [(170, 150), (128, 100), (128, 128), (100, 80), (85, 60)] {
            let sp = (spacing as f64 * scale).round() as usize;
            let sz = ((size as f64 * scale).round() as usize).clamp(16, 384);
            let p = Self {
                nx: (w / sp.max(1)).clamp(1, 24),
                ny: (h / sp.max(1)).clamp(1, 24),
                size: sz,
            };
            if p.validate(w, h).is_ok() && !out.contains(&p) {
                out.push(p);
            }
        }
        out
    }
}

/// Specimen mid-plane geometry used for tilted-plane affine patch warping
/// and thick-slab anisotropic correlation weighting.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Plane {
    /// Specimen pretilt across the tilt axis (°), p = tan(tilt_x_deg).
    pub tilt_x_deg: f64,
    /// Specimen depth slope along the tilt axis (sections/px along Y), q.
    pub y_slope: f64,
    /// Estimated specimen slab thickness in working pixels (0 = thin / unknown).
    pub thickness_px: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct TrackOpts<'a> {
    pub backend: &'a str,
    /// Stack `file_index` values to skip during tracking.
    pub excluded: &'a [usize],
    pub plane: Plane,
    /// Use anisotropic Knapp–Carter thick-slab correlation on CPU.
    pub aniso: bool,
    /// Emit skip-2 cycle-closure edges for `|Δθ| ≤ 8.5°`.
    pub skip2: bool,
}

impl Default for TrackOpts<'_> {
    fn default() -> Self {
        Self {
            backend: "auto",
            excluded: &[],
            plane: Plane::default(),
            aniso: true,
            skip2: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Observation {
    pub view: usize,
    pub point: usize,
    pub xy: [f64; 2],
    pub cc: f64,
}

/// Direct pairwise measurement between views `a` and `b` for contour `point`:
/// `pb - pa` is the measured patch displacement (centered working pixels)
/// together with its 2×2 normalized correlation peak curvature.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EdgeObs {
    pub a: usize,
    pub b: usize,
    pub point: usize,
    pub pa: [f64; 2],
    pub pb: [f64; 2],
    pub cc: f64,
    /// Symmetric positive-semidefinite peak curvature `[k_xx, k_xy, k_yy]` in working-px⁻².
    #[serde(default)]
    pub curv: [f64; 3],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Tracks {
    pub observations: Vec<Observation>,
    /// Pairwise relative-displacement edges (adjacent + skip-2 cycle-closure).
    #[serde(default)]
    pub edges: Vec<EdgeObs>,
    pub points: usize,
    pub cc: Vec<f64>,
    pub counts: Vec<usize>,
    #[serde(default)]
    pub ms: f64,
    #[serde(default)]
    pub cpu_pair_ms: f64,
    #[serde(default)]
    pub gpu_pair_ms: Option<f64>,
    #[serde(default)]
    pub backend: String,
}

pub fn sample(v: &[f32], w: usize, h: usize, x: f64, y: f64) -> f32 {
    if x < 0.0 || y < 0.0 || x > (w - 1) as f64 || y > (h - 1) as f64 {
        return 0.0;
    }
    let (ix, iy) = (x.floor() as usize, y.floor() as usize);
    let (fx, fy) = ((x - ix as f64) as f32, (y - iy as f64) as f32);
    let (jx, jy) = ((ix + 1).min(w - 1), (iy + 1).min(h - 1));
    (1.0 - fy) * ((1.0 - fx) * v[iy * w + ix] + fx * v[iy * w + jx])
        + fy * ((1.0 - fx) * v[jy * w + ix] + fx * v[jy * w + jx])
}

/// Exact tilted-plane aligned-frame affine map `L_{b←a} = [[r_p, s_uv], [0, 1]]`
/// for specimen plane `z = h + p·x + q·y` between tilts `theta_a` and `theta_b` (°).
pub fn plane_affine(theta_a: f64, theta_b: f64, plane: Plane) -> (f64, f64) {
    let p = plane.tilt_x_deg.clamp(-25.0, 25.0).to_radians().tan();
    let q = plane.y_slope.clamp(-0.5, 0.5);
    let (sa, ca) = theta_a.to_radians().sin_cos();
    let (sb, cb) = theta_b.to_radians().sin_cos();
    let aa = (ca + p * sa).max(0.15);
    let ab = (cb + p * sb).max(0.15);
    let r_p = (ab / aa).clamp(0.25, 4.0);
    let s_uv = ((theta_b - theta_a).to_radians().sin() / aa * q).clamp(-0.6, 0.6);
    (r_p, s_uv)
}

/// Applies `R(axis) · [[r_p, s_uv], [0, 1]] · R(axis)ᵀ · d` in image coordinates.
pub fn warp_aligned(d: [f64; 2], r_p: f64, s_uv: f64, axis: f64) -> [f64; 2] {
    let r = geometry::rotation(axis);
    let u0 = r[0][0] * d[0] + r[1][0] * d[1];
    let u1 = r[0][1] * d[0] + r[1][1] * d[1];
    let v0 = r_p * u0 + s_uv * u1;
    let v1 = u1;
    [
        r[0][0] * v0 + r[0][1] * v1,
        r[1][0] * v0 + r[1][1] * v1,
    ]
}

// Mean-fill clipped patches before tapering; black edges bias the peak.
fn patch_sample(v: &[f32], w: usize, h: usize, x: f64, y: f64) -> f32 {
    if x < 0.0 || y < 0.0 || x > (w - 1) as f64 || y > (h - 1) as f64 {
        f32::NAN
    } else {
        sample(v, w, h, x, y)
    }
}

/// Anti-aliased sample when `step > 1.25` (prevents ~10× aliasing noise during
/// wide-FOV coarse shift estimation); single bilinear sample at fine spacing.
fn patch_sample_aa(
    v: &[f32],
    w: usize,
    h: usize,
    x: f64,
    y: f64,
    step: f64,
    k: usize,
    da_x: [f64; 2],
    da_y: [f64; 2],
) -> f32 {
    if k <= 1 {
        return patch_sample(v, w, h, x, y);
    }
    let kf = k as f64;
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for sy in 0..k {
        let oy = ((sy as f64 + 0.5) / kf - 0.5) * step;
        for sx in 0..k {
            let ox = ((sx as f64 + 0.5) / kf - 0.5) * step;
            let px = x + da_x[0] * ox + da_y[0] * oy;
            let py = y + da_x[1] * ox + da_y[1] * oy;
            let val = patch_sample(v, w, h, px, py);
            if val.is_finite() {
                sum += val as f64;
                cnt += 1;
            }
        }
    }
    if cnt == 0 {
        f32::NAN
    } else {
        (sum / cnt as f64) as f32
    }
}

/// Extracts view `a` warped by `L_{a←b}` (inverse of `L_{b←a}`) onto view `b`'s grid.
/// `j_ab` is the 2×2 matrix mapping an image offset `d_b` in view `b` to `d_a` in view `a`.
#[allow(clippy::too_many_arguments)]
fn extract_pair_jacobian(
    st: &Stack,
    a: usize,
    b: usize,
    p: [f64; 2],
    q: [f64; 2],
    side: f64,
    n: usize,
    j_ab: [[f64; 2]; 2],
) -> (Vec<f32>, Vec<f32>, f64) {
    let step = side / n as f64;
    let aa_k = if step > 1.25 { (step.ceil() as usize).clamp(2, 5) } else { 1 };
    let mut va = vec![0.0; n * n];
    let mut vb = vec![0.0; n * n];
    let col_ax = [j_ab[0][0], j_ab[1][0]];
    let col_ay = [j_ab[0][1], j_ab[1][1]];
    let half = (n - 1) as f64 / 2.0;
    for i in 0..n * n {
        let d = [((i % n) as f64 - half) * step, ((i / n) as f64 - half) * step];
        let da = [
            j_ab[0][0] * d[0] + j_ab[0][1] * d[1],
            j_ab[1][0] * d[0] + j_ab[1][1] * d[1],
        ];
        va[i] = patch_sample_aa(&st.views[a], st.w, st.h, p[0] + da[0], p[1] + da[1], step, aa_k, col_ax, col_ay);
        vb[i] = patch_sample_aa(&st.views[b], st.w, st.h, q[0] + d[0], q[1] + d[1], step, aa_k, [1.0, 0.0], [0.0, 1.0]);
    }
    for v in [&mut va, &mut vb] {
        let count = v.iter().filter(|v| v.is_finite()).count();
        let mean = v
            .iter()
            .filter(|v| v.is_finite())
            .map(|&v| v as f64)
            .sum::<f64>()
            / count.max(1) as f64;
        for x in v {
            if !x.is_finite() {
                *x = mean as f32;
            }
        }
    }
    (va, vb, step)
}

/// 2×2 Jacobian `J_{a←b}` mapping a small offset in view `b` to view `a`
/// under tilted-plane affine warp `(r_p, s_uv)` and optional per-view `(rot, mag)`.
fn pair_jacobian_a_from_b(
    axis_a: f64,
    axis_b: f64,
    mag_a: f64,
    mag_b: f64,
    r_p: f64,
    s_uv: f64,
) -> [[f64; 2]; 2] {
    let ra = geometry::rotation(axis_a);
    let rb = geometry::rotation(axis_b);
    let inv_r = 1.0 / r_p;
    let inv_s = -s_uv / r_p;
    let scale = mag_a / mag_b.max(1e-6);
    // J = (m_a / m_b) · R_a · L_{a←b} · R_bᵀ
    // First compute M = L_{a←b} · R_bᵀ.
    let m = [
        [inv_r * rb[0][0] + inv_s * rb[0][1], inv_r * rb[1][0] + inv_s * rb[1][1]],
        [rb[0][1], rb[1][1]],
    ];
    [
        [
            scale * (ra[0][0] * m[0][0] + ra[0][1] * m[1][0]),
            scale * (ra[0][0] * m[0][1] + ra[0][1] * m[1][1]),
        ],
        [
            scale * (ra[1][0] * m[0][0] + ra[1][1] * m[1][0]),
            scale * (ra[1][0] * m[0][1] + ra[1][1] * m[1][1]),
        ],
    ]
}

fn parallax_patch_px(theta_a: f64, theta_b: f64, thickness_px: f64, step: f64) -> f64 {
    if thickness_px <= 0.0 {
        return 0.0;
    }
    let dt = (theta_b - theta_a).to_radians().sin().abs();
    let cb = theta_b.to_radians().cos().abs().max(0.2);
    (thickness_px * dt / cb) / step.max(1e-6)
}

#[allow(clippy::too_many_arguments)]
fn extract_pair(
    st: &Stack,
    a: usize,
    b: usize,
    p: [f64; 2],
    q: [f64; 2],
    side: f64,
    n: usize,
    axis: f64,
    plane: Plane,
) -> (Vec<f32>, Vec<f32>, f64) {
    let (r_p, s_uv) = plane_affine(st.angles[a], st.angles[b], plane);
    let j = pair_jacobian_a_from_b(axis, axis, 1.0, 1.0, r_p, s_uv);
    extract_pair_jacobian(st, a, b, p, q, side, n, j)
}

#[allow(clippy::too_many_arguments)]
fn correlate_coarse(
    st: &Stack,
    a: usize,
    b: usize,
    p: [f64; 2],
    q: [f64; 2],
    side: f64,
    n: usize,
    axis: f64,
    plane: Plane,
    max: f64,
) -> ([f64; 2], f64) {
    let (va, vb, step) = extract_pair(st, a, b, p, q, side, n, axis, plane);
    let par = parallax_patch_px(st.angles[a], st.angles[b], plane.thickness_px, step);
    let pk = crate::align::patch_shift_aniso(&va, &vb, n, max / step, axis, par);
    ([pk.shift[0] * step, pk.shift[1] * step], pk.cc)
}

pub fn track(
    st: &Stack,
    axis: f64,
    config: PatchConfig,
    progress: &(dyn Fn(usize, usize) + Sync),
) -> Result<Tracks> {
    track_with(st, axis, config, &TrackOpts::default(), progress)
}

pub fn track_backend(
    st: &Stack,
    axis: f64,
    config: PatchConfig,
    backend: &str,
    progress: &(dyn Fn(usize, usize) + Sync),
) -> Result<Tracks> {
    let opts = TrackOpts {
        backend,
        aniso: backend == "auto",
        ..Default::default()
    };
    track_with(st, axis, config, &opts, progress)
}

pub fn track_with(
    st: &Stack,
    axis: f64,
    config: PatchConfig,
    opts: &TrackOpts,
    progress: &(dyn Fn(usize, usize) + Sync),
) -> Result<Tracks> {
    config.validate(st.w, st.h)?;
    let now = std::time::Instant::now();
    let n_patch = config.size.next_power_of_two().clamp(32, 128);
    let mut gpu = None;
    let mut chosen_gpu = false;
    let mut calibrated = false;
    let mut cpu_pair_ms = 0.0;
    let mut gpu_pair_ms = None;
    let count = st.views.len();
    let active_views: Vec<usize> = (0..count)
        .filter(|&i| !opts.excluded.contains(&st.file_order[i]))
        .collect();
    if active_views.len() < 3 {
        bail!("至少保留三个倾角");
    }
    let zero_pos = (0..active_views.len())
        .min_by(|&a, &b| {
            st.angles[active_views[a]]
                .abs()
                .total_cmp(&st.angles[active_views[b]].abs())
        })
        .unwrap();
    let zero = active_views[zero_pos];
    let centre = [(st.w - 1) as f64 / 2.0, (st.h - 1) as f64 / 2.0];
    let points = config.nx * config.ny;
    let seeds: Vec<[f64; 2]> = (0..points)
        .map(|i| {
            [
                ((i % config.nx) as f64 + 0.5) * st.w as f64 / config.nx as f64,
                ((i / config.nx) as f64 + 0.5) * st.h as f64 / config.ny as f64,
            ]
        })
        .collect();
    let mut obs: Vec<Observation> = seeds
        .iter()
        .enumerate()
        .map(|(j, p)| Observation {
            view: zero,
            point: j,
            xy: [p[0] - centre[0], p[1] - centre[1]],
            cc: 1.0,
        })
        .collect();
    let mut edges: Vec<EdgeObs> = Vec::new();
    let mut ccs = vec![0.0; count];
    ccs[zero] = 1.0;
    let mut counts = vec![0; count];
    counts[zero] = points;
    let mut done = 1;
    let use_aniso = opts.aniso && opts.backend != "gpu";
    let step_patch = config.size as f64 / n_patch as f64;
    let max_patch = config.size as f64 * 0.22 / step_patch;

    for direction in [-1isize, 1] {
        // Per-point tracking state along this branch from zero tilt.
        let mut pred_pos: Vec<Option<[f64; 2]>> = seeds.iter().copied().map(Some).collect();
        let mut last_good: Vec<Option<(usize, [f64; 2])>> =
            seeds.iter().copied().map(|p| Some((zero, p))).collect();
        let mut prev_good: Vec<Option<(usize, [f64; 2])>> = vec![None; points];
        let mut missed = vec![0usize; points];

        let mut pos_idx = zero_pos;
        let mut last_good_view = zero;
        let mut last_good_coarse = [0.0f64; 2];
        let mut ref_cc = 0.0f64;
        let mut ref_angle = st.angles[zero];

        loop {
            let next_pos = pos_idx as isize + direction;
            if next_pos < 0 || next_pos >= active_views.len() as isize {
                break;
            }
            check_cancel()?;
            let a = active_views[pos_idx];
            let b = active_views[next_pos as usize];
            // Always correlate coarse shift from the last CLEAN view (not a bad/corrupted
            // intermediate view), so coasting contours bridge straight across damaged tilts.
            let anchor_v = if (st.angles[b] - st.angles[last_good_view]).abs() <= 12.0 {
                last_good_view
            } else {
                a
            };

            // Anti-aliased wide-FOV coarse shift with CC check & fallback.
            let side = st.w.min(st.h) as f64 * 0.8;
            let n_coarse = (side as usize).next_power_of_two().clamp(32, 256);
            let (mut coarse, coarse_cc) =
                correlate_coarse(st, anchor_v, b, centre, centre, side, n_coarse, axis, opts.plane, side * 0.2);
            if coarse_cc < 0.05 {
                coarse = last_good_coarse;
            }

            // Predict every live or coasting contour directly from its `last_good` view
            // (usually `anchor_v`), avoiding accumulation of bogus shifts from bad views.
            let active: Vec<_> = (0..points)
                .into_par_iter()
                .filter_map(|j| {
                    let (src_v, src_p) = last_good[j]?;
                    let cur_p = if src_v == anchor_v { src_p } else { pred_pos[j]? };
                    if missed[j] > 2 || (st.angles[b] - st.angles[src_v]).abs() > 10.5 {
                        return None;
                    }
                    let (r_s, s_s) = if src_v == anchor_v {
                        plane_affine(st.angles[src_v], st.angles[b], opts.plane)
                    } else {
                        plane_affine(st.angles[a], st.angles[b], opts.plane)
                    };
                    let d = warp_aligned([cur_p[0] - centre[0], cur_p[1] - centre[1]], r_s, s_s, axis);
                    let q = [centre[0] + d[0] + coarse[0], centre[1] + d[1] + coarse[1]];
                    let (va, vb, step) =
                        extract_pair(st, src_v, b, src_p, q, config.size as f64, n_patch, axis, opts.plane);
                    Some((j, src_v, src_p, q, (va, vb), step))
                })
                .collect();

            let peaks: Vec<crate::align::Peak2D> = if use_aniso {
                let t = std::time::Instant::now();
                let res: Vec<_> = active
                    .par_iter()
                    .map(|&(_, src_v, _, _, ref pair, step)| {
                        let par = parallax_patch_px(
                            st.angles[src_v],
                            st.angles[b],
                            opts.plane.thickness_px,
                            step,
                        );
                        crate::align::patch_shift_aniso(&pair.0, &pair.1, n_patch, max_patch, axis, par)
                    })
                    .collect();
                if !calibrated && !active.is_empty() {
                    cpu_pair_ms = t.elapsed().as_secs_f64() * 1000.0;
                    calibrated = true;
                }
                res
            } else {
                let pairs: Vec<_> = active.iter().map(|v| v.4.clone()).collect();
                let cpu = || {
                    pairs
                        .par_iter()
                        .map(|(va, vb)| crate::align::patch_shift_2d(va, vb, n_patch, max_patch))
                        .collect::<Vec<_>>()
                };
                if !calibrated && pairs.len() >= 4 {
                    let _ = cpu();
                    let t = std::time::Instant::now();
                    let reference = cpu();
                    cpu_pair_ms = t.elapsed().as_secs_f64() * 1000.0;
                    if let Some((dev, _)) = crate::ctf_gpu::device().filter(|_| opts.backend != "cpu") {
                        let result = crate::ctf_gpu::guarded(|| {
                            let batch = super::correlation_gpu::Batch::new(dev, n_patch);
                            let _ = batch.correlate(&pairs, max_patch)?;
                            let t = std::time::Instant::now();
                            let peaks = batch.correlate(&pairs, max_patch)?;
                            Ok::<_, anyhow::Error>((batch, peaks, t.elapsed().as_secs_f64() * 1000.0))
                        });
                        if let Ok(Ok((batch, peaks, ms))) = result {
                            gpu_pair_ms = Some(ms);
                            let agree = peaks.iter().zip(&reference).all(|(gp, cp)| {
                                (gp.0[0] - cp.shift[0]).hypot(gp.0[1] - cp.shift[1]) < 0.05
                                    && (gp.1 - cp.cc).abs() < 0.01
                            });
                            chosen_gpu = agree && (opts.backend == "gpu" || ms < cpu_pair_ms);
                            gpu = Some(batch);
                        }
                    }
                    calibrated = true;
                    if chosen_gpu {
                        gpu.as_ref()
                            .unwrap()
                            .correlate(&pairs, max_patch)?
                            .into_iter()
                            .map(|(shift, cc)| crate::align::Peak2D { shift, cc, curv: [0.0; 3] })
                            .collect()
                    } else {
                        reference
                    }
                } else if chosen_gpu {
                    match crate::ctf_gpu::guarded(|| gpu.as_ref().unwrap().correlate(&pairs, max_patch)) {
                        Ok(Ok(p)) => p
                            .into_iter()
                            .map(|(shift, cc)| crate::align::Peak2D { shift, cc, curv: [0.0; 3] })
                            .collect(),
                        _ => {
                            chosen_gpu = false;
                            cpu()
                        }
                    }
                } else {
                    cpu()
                }
            };

            let mut result: Vec<Option<(usize, [f64; 2], [f64; 2], f64, [f64; 3], [f64; 2])>> =
                vec![None; points];
            for ((j, src_v, src_p, q_pred, _, step), pk) in active.into_iter().zip(peaks) {
                let q = [q_pred[0] + pk.shift[0] * step, q_pred[1] + pk.shift[1] * step];
                let inv_s2 = 1.0 / (step * step);
                let curv = [pk.curv[0] * inv_s2, pk.curv[1] * inv_s2, pk.curv[2] * inv_s2];
                if q[0] >= 0.0 && q[1] >= 0.0 && q[0] < st.w as f64 && q[1] < st.h as f64 {
                    result[j] = Some((src_v, src_p, q, pk.cc, curv, q_pred));
                }
            }
            let med = median(&result.iter().flatten().map(|v| v.3).collect::<Vec<_>>());
            ccs[b] = med;
            // Detect sudden global CC collapse (dark, blank, or corrupted view):
            // do NOT overwrite `last_good` with random noise peaks; instead coast
            // all contours cleanly across the bad view to the next clean tilt.
            let cos_ratio = (st.angles[b].to_radians().cos().abs()
                / ref_angle.to_radians().cos().abs().max(0.2))
                .clamp(0.45, 1.0);
            let view_bad = ref_cc > 0.15 && med < 0.42 * ref_cc * cos_ratio;
            if !view_bad && med > 0.08 {
                ref_cc = if ref_cc == 0.0 { med } else { 0.7 * ref_cc + 0.3 * med };
                ref_angle = st.angles[b];
                last_good_view = b;
                if coarse_cc >= 0.05 {
                    last_good_coarse = coarse;
                }
            }
            let thresh = (med * 0.5).max(0.08);

            // Collect skip-2 cycle-closure jobs for points that matched cleanly at `b`.
            let mut skip2_jobs: Vec<(usize, usize, [f64; 2], [f64; 2])> = Vec::new();
            for (j, item) in result.into_iter().enumerate() {
                match item {
                    Some((src_v, src_p, q, cc, curv, _)) if !view_bad && cc > thresh => {
                        obs.push(Observation {
                            view: b,
                            point: j,
                            xy: [q[0] - centre[0], q[1] - centre[1]],
                            cc,
                        });
                        edges.push(EdgeObs {
                            a: src_v,
                            b,
                            point: j,
                            pa: [src_p[0] - centre[0], src_p[1] - centre[1]],
                            pb: [q[0] - centre[0], q[1] - centre[1]],
                            cc,
                            curv,
                        });
                        counts[b] += 1;
                        if opts.skip2 {
                            if let Some((vp, pp)) = prev_good[j] {
                                if vp != src_v && (st.angles[b] - st.angles[vp]).abs() <= 8.5 {
                                    skip2_jobs.push((j, vp, pp, q));
                                }
                            }
                        }
                        prev_good[j] = last_good[j];
                        last_good[j] = Some((b, q));
                        pred_pos[j] = Some(q);
                        missed[j] = 0;
                    }
                    Some((_, _, _, _, _, q_pred)) => {
                        // Coast up to 2 views before terminating the contour.
                        missed[j] += 1;
                        if missed[j] <= 2
                            && q_pred[0] >= 0.0
                            && q_pred[1] >= 0.0
                            && q_pred[0] < st.w as f64
                            && q_pred[1] < st.h as f64
                        {
                            pred_pos[j] = Some(q_pred);
                        } else {
                            pred_pos[j] = None;
                        }
                    }
                    None => {
                        pred_pos[j] = None;
                    }
                }
            }

            if opts.skip2 && !skip2_jobs.is_empty() {
                let max2 = config.size as f64 * 0.16 / step_patch;
                let max2_work = config.size as f64 * 0.15;
                let s2_edges: Vec<EdgeObs> = skip2_jobs
                    .par_iter()
                    .filter_map(|&(j, vp, pp, qb)| {
                        let (va, vb, step) =
                            extract_pair(st, vp, b, pp, qb, config.size as f64, n_patch, axis, opts.plane);
                        let par = parallax_patch_px(
                            st.angles[vp],
                            st.angles[b],
                            opts.plane.thickness_px,
                            step,
                        );
                        let pk = crate::align::patch_shift_aniso(&va, &vb, n_patch, max2, axis, par);
                        let off = [pk.shift[0] * step, pk.shift[1] * step];
                        if pk.cc <= (med * 0.45).max(0.08) || off[0].hypot(off[1]) > max2_work {
                            return None;
                        }
                        let pb2 = [qb[0] + off[0], qb[1] + off[1]];
                        let inv_s2 = 1.0 / (step * step);
                        Some(EdgeObs {
                            a: vp,
                            b,
                            point: j,
                            pa: [pp[0] - centre[0], pp[1] - centre[1]],
                            pb: [pb2[0] - centre[0], pb2[1] - centre[1]],
                            cc: pk.cc,
                            curv: [pk.curv[0] * inv_s2, pk.curv[1] * inv_s2, pk.curv[2] * inv_s2],
                        })
                    })
                    .collect();
                edges.extend(s2_edges);
            }

            done += 1;
            progress(done, active_views.len());
            pos_idx = next_pos as usize;
        }
    }

    if counts.iter().filter(|&&n| n >= 4).count() < 3 {
        bail!("有效 patch 轮廓不足，请调整倾转轴角或计算 binning");
    }
    Ok(Tracks {
        observations: obs,
        edges,
        points,
        cc: ccs,
        counts,
        ms: now.elapsed().as_secs_f64() * 1000.0,
        cpu_pair_ms,
        gpu_pair_ms,
        backend: if chosen_gpu { "GPU" } else { "CPU" }.into(),
    })
}

/// Model-predicted re-tracking: re-extracts patches directly at the 3D projections
/// of `sol` (incorporating refined axis, shifts, per-view rotation/tilt/mag, and
/// specimen plane), eliminating chaining drift and initial-axis compression bias.
pub fn retrack_from_solution(
    st: &Stack,
    sol: &super::model::Solution,
    config: PatchConfig,
    opts: &TrackOpts,
    progress: &(dyn Fn(usize, usize) + Sync),
) -> Result<Tracks> {
    config.validate(st.w, st.h)?;
    let now = std::time::Instant::now();
    let count = st.views.len();
    let active_views: Vec<usize> = (0..count)
        .filter(|&i| !opts.excluded.contains(&st.file_order[i]))
        .collect();
    if active_views.len() < 3 {
        bail!("至少保留三个倾角");
    }
    let zero = *active_views
        .iter()
        .min_by(|&&a, &&b| st.angles[a].abs().total_cmp(&st.angles[b].abs()))
        .unwrap();
    let centre = [(st.w - 1) as f64 / 2.0, (st.h - 1) as f64 / 2.0];
    let n_patch = config.size.next_power_of_two().clamp(32, 128);
    let step_patch = config.size as f64 / n_patch as f64;
    let max_patch = (config.size as f64 * 0.15 / step_patch).max(4.0);
    let max_work = (config.size as f64 * 0.14).max(3.0);

    // Build 3D anchors: use solved 3D points where populated, else seed grid on the tilted plane.
    let points = config.nx * config.ny;
    let p_slope = opts.plane.tilt_x_deg.clamp(-25.0, 25.0).to_radians().tan();
    let q_slope = opts.plane.y_slope.clamp(-0.5, 0.5);
    let anchors: Vec<[f64; 3]> = (0..points)
        .map(|j| {
            if let Some(&pt) = sol.points.get(j) {
                if pt[0].hypot(pt[1]) > 1e-6 || pt[2].abs() > 1e-6 {
                    return pt;
                }
            }
            let sx = ((j % config.nx) as f64 + 0.5) * st.w as f64 / config.nx as f64 - centre[0];
            let sy = ((j / config.nx) as f64 + 0.5) * st.h as f64 / config.ny as f64 - centre[1];
            let r0 = geometry::rotation(sol.axis + sol.rotations[zero]);
            let ux = (r0[0][0] * sx + r0[1][0] * sy) / sol.magnifications[zero].max(0.5);
            let uy = (r0[0][1] * sx + r0[1][1] * sy) / sol.magnifications[zero].max(0.5);
            let (s0, c0) = (st.angles[zero] + sol.tilts[zero]).to_radians().sin_cos();
            let x = (ux - q_slope * s0 * uy) / (c0 + p_slope * s0).max(0.15);
            [x, uy, p_slope * x + q_slope * uy]
        })
        .collect();

    let project = |v: usize, x: [f64; 3]| -> [f64; 2] {
        let (s, c) = (st.angles[v] + sol.tilts[v]).to_radians().sin_cos();
        let r = geometry::rotation(sol.axis + sol.rotations[v]);
        let q = [c * x[0] + s * x[2], x[1]];
        let m = sol.magnifications[v];
        [
            m * (r[0][0] * q[0] + r[0][1] * q[1]) + sol.shifts[v][0] + centre[0],
            m * (r[1][0] * q[0] + r[1][1] * q[1]) + sol.shifts[v][1] + centre[1],
        ]
    };

    let margin = (config.size as f64 * 0.25).min(st.w.min(st.h) as f64 * 0.15);
    let inside = |p: [f64; 2]| {
        p[0] >= margin && p[1] >= margin && p[0] <= st.w as f64 - 1.0 - margin && p[1] <= st.h as f64 - 1.0 - margin
    };

    let zero_pos = active_views.iter().position(|&v| v == zero).unwrap();
    let mut obs: Vec<Observation> = Vec::new();
    let mut edges: Vec<EdgeObs> = Vec::new();
    let mut view_ccs: Vec<Vec<f64>> = vec![vec![]; count];
    let mut seed_pos: Vec<Option<[f64; 2]>> = vec![None; points];
    for j in 0..points {
        let p0 = project(zero, anchors[j]);
        if inside(p0) {
            seed_pos[j] = Some(p0);
            obs.push(Observation {
                view: zero,
                point: j,
                xy: [p0[0] - centre[0], p0[1] - centre[1]],
                cc: 1.0,
            });
        }
    }

    // Track outward from `zero` in both angular directions using `sol` ONLY to predict
    // the exact inter-view step Δp = project(b) − project(a) (never snapping back to
    // old `sol` absolute coordinates!), so every recorded `Observation` is 100% genuine
    // image-measured tracking.
    let branches: [Vec<usize>; 2] = [
        active_views[zero_pos..].to_vec(),
        active_views[..=zero_pos].iter().rev().copied().collect(),
    ];
    let total_steps = branches.iter().map(|b| b.len().saturating_sub(1)).sum::<usize>().max(1);
    let mut done_steps = 0usize;

    for branch in &branches {
        let mut cur_pos: Vec<Option<(usize, [f64; 2])>> =
            seed_pos.iter().map(|p| p.map(|xy| (zero, xy))).collect();
        let mut prev_pos: Vec<Option<(usize, [f64; 2])>> = vec![None; points];
        let mut ref_cc = 0.0f64;
        let mut ref_angle = st.angles[zero];

        for &b in branch.iter().skip(1) {
            check_cancel()?;
            done_steps += 1;
            progress(done_steps, total_steps);
            let tb = st.angles[b] + sol.tilts[b];

            // Measure each active contour from its true last-measured position `pa` at view `a`.
            let measured: Vec<_> = (0..points)
                .into_par_iter()
                .filter_map(|j| {
                    let (a, pa) = cur_pos[j]?;
                    if (st.angles[b] - st.angles[a]).abs() > 10.5 {
                        return None;
                    }
                    let ta = st.angles[a] + sol.tilts[a];
                    let pred_a = project(a, anchors[j]);
                    let pred_b = project(b, anchors[j]);
                    let pb_pred = [pa[0] + (pred_b[0] - pred_a[0]), pa[1] + (pred_b[1] - pred_a[1])];
                    if !inside(pa) || !inside(pb_pred) {
                        return None;
                    }
                    let (r_p, s_uv) = plane_affine(ta, tb, opts.plane);
                    let j_ab = pair_jacobian_a_from_b(
                        sol.axis + sol.rotations[a],
                        sol.axis + sol.rotations[b],
                        sol.magnifications[a],
                        sol.magnifications[b],
                        r_p,
                        s_uv,
                    );
                    let (va, vb, step) =
                        extract_pair_jacobian(st, a, b, pa, pb_pred, config.size as f64, n_patch, j_ab);
                    let par = parallax_patch_px(ta, tb, opts.plane.thickness_px, step);
                    let pk = crate::align::patch_shift_aniso(
                        &va,
                        &vb,
                        n_patch,
                        max_patch,
                        sol.axis + sol.rotations[b],
                        par,
                    );
                    let off = [pk.shift[0] * step, pk.shift[1] * step];
                    if off[0].hypot(off[1]) > max_work {
                        return None;
                    }
                    let pb_meas = [pb_pred[0] + off[0], pb_pred[1] + off[1]];
                    let inv_s2 = 1.0 / (step * step);
                    Some((
                        j,
                        a,
                        pa,
                        pb_meas,
                        pk.cc,
                        [pk.curv[0] * inv_s2, pk.curv[1] * inv_s2, pk.curv[2] * inv_s2],
                    ))
                })
                .collect();

            let med = median(&measured.iter().map(|m| m.4).collect::<Vec<_>>());
            let cos_ratio = (st.angles[b].to_radians().cos().abs()
                / ref_angle.to_radians().cos().abs().max(0.2))
                .clamp(0.45, 1.0);
            let view_bad = ref_cc > 0.15 && med < 0.42 * ref_cc * cos_ratio;
            if !view_bad && med > 0.08 {
                ref_cc = if ref_cc == 0.0 { med } else { 0.7 * ref_cc + 0.3 * med };
                ref_angle = st.angles[b];
            }
            if view_bad {
                // Coast cleanly across corrupted/blank views without overwriting `cur_pos`.
                continue;
            }
            let thresh = (med * 0.5).max(0.08);
            let mut next_cur = cur_pos.clone();
            let mut next_prev = prev_pos.clone();
            let mut skip2_jobs: Vec<(usize, usize, [f64; 2], [f64; 2])> = Vec::new();

            for (j, a, pa, pb, cc, curv) in measured {
                if cc <= thresh {
                    continue;
                }
                view_ccs[b].push(cc);
                obs.push(Observation {
                    view: b,
                    point: j,
                    xy: [pb[0] - centre[0], pb[1] - centre[1]],
                    cc,
                });
                edges.push(EdgeObs {
                    a,
                    b,
                    point: j,
                    pa: [pa[0] - centre[0], pa[1] - centre[1]],
                    pb: [pb[0] - centre[0], pb[1] - centre[1]],
                    cc,
                    curv,
                });
                if opts.skip2 {
                    if let Some((a2, pa2)) = prev_pos[j] {
                        if (st.angles[b] - st.angles[a2]).abs() <= 8.5 {
                            skip2_jobs.push((j, a2, pa2, pb));
                        }
                    }
                }
                next_prev[j] = Some((a, pa));
                next_cur[j] = Some((b, pb));
            }
            cur_pos = next_cur;
            prev_pos = next_prev;

            // Optional skip-2 cycle-closure edges anchored on real measured positions.
            if !skip2_jobs.is_empty() {
                let s2_res: Vec<_> = skip2_jobs
                    .par_iter()
                    .filter_map(|&(j, a2, pa2, pb)| {
                        let ta2 = st.angles[a2] + sol.tilts[a2];
                        let (r_p, s_uv) = plane_affine(ta2, tb, opts.plane);
                        let j_ab = pair_jacobian_a_from_b(
                            sol.axis + sol.rotations[a2],
                            sol.axis + sol.rotations[b],
                            sol.magnifications[a2],
                            sol.magnifications[b],
                            r_p,
                            s_uv,
                        );
                        let (va, vb, step) =
                            extract_pair_jacobian(st, a2, b, pa2, pb, config.size as f64, n_patch, j_ab);
                        let par = parallax_patch_px(ta2, tb, opts.plane.thickness_px, step);
                        let pk = crate::align::patch_shift_aniso(
                            &va,
                            &vb,
                            n_patch,
                            max_patch,
                            sol.axis + sol.rotations[b],
                            par,
                        );
                        let off = [pk.shift[0] * step, pk.shift[1] * step];
                        if pk.cc <= (med * 0.45).max(0.08) || off[0].hypot(off[1]) > max_work {
                            return None;
                        }
                        let inv_s2 = 1.0 / (step * step);
                        Some(EdgeObs {
                            a: a2,
                            b,
                            point: j,
                            pa: [pa2[0] - centre[0], pa2[1] - centre[1]],
                            pb: [pb[0] + off[0] - centre[0], pb[1] + off[1] - centre[1]],
                            cc: pk.cc,
                            curv: [pk.curv[0] * inv_s2, pk.curv[1] * inv_s2, pk.curv[2] * inv_s2],
                        })
                    })
                    .collect();
                edges.extend(s2_res);
            }
        }
    }

    let mut counts = vec![0usize; count];
    for o in &obs {
        counts[o.view] += 1;
    }
    let mut ccs = vec![0.0; count];
    for i in 0..count {
        ccs[i] = if i == zero {
            1.0
        } else if !view_ccs[i].is_empty() {
            median(&view_ccs[i])
        } else {
            0.0
        };
    }
    if counts.iter().filter(|&&n| n >= 4).count() < 3 || edges.len() < 12 {
        bail!("模型预测重跟踪有效边不足");
    }
    Ok(Tracks {
        observations: obs,
        edges,
        points,
        cc: ccs,
        counts,
        ms: now.elapsed().as_secs_f64() * 1000.0,
        cpu_pair_ms: 0.0,
        gpu_pair_ms: None,
        backend: "CPU".into(),
    })
}
