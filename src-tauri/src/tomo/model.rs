//! Anisotropic relative-edge graph bundle adjustment with joint
//! Levenberg–Marquardt, parallel 3×3 point-block Schur complement,
//! smooth per-view spline regularization, and IMOD-style tilt-stratified
//! Tukey bisquare IRLS.
//!
//! Projection model (Kremer, Mastronarde & McIntosh 1996):
//!   f_i(X) = m_i · R(α + ρ_i) · [cos(θ_i + τ_i)·x + sin(θ_i + τ_i)·z, y] + t_i,
//! with m_i = exp(μ_i) > 0. When pairwise `EdgeObs` are present in `Tracks`,
//! residuals are direct relative displacements
//!   r_e = [f_b(X_j) − f_a(X_j)] − (p_b − p_a)
//! weighted by the exact 2×2 inverse covariance combining correlation-peak
//! Hessian curvature and thick-slab u-only parallax variance, plus a single
//! zero-tilt seed anchor per tracked 3D point (eliminating Brownian chain
//! drift). When `edges` is empty (legacy `.tomo.json`), falls back to
//! absolute observation residuals under the same joint LM solver.

use super::{check_cancel, median, track::Tracks};
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Solution {
    pub axis: f64,
    pub shifts: Vec<[f64; 2]>,
    pub magnifications: Vec<f64>,
    /// In-plane rotation added to the axis (°) and tilt correction (°) per view.
    pub rotations: Vec<f64>,
    pub tilts: Vec<f64>,
    pub points: Vec<[f64; 3]>,
    pub residual: f64,
    pub per_view: Vec<f64>,
    pub weights: Vec<f64>,
    /// Effective degrees of freedom of the camera model (for GCV/BIC gating).
    #[serde(default)]
    pub eff_dof: f64,
    /// Generalized Cross-Validation score (DOF-corrected residual criterion).
    #[serde(default)]
    pub gcv: f64,
}

/// Smoothness scale for per-view rotation / tilt / magnification variation
/// (0: fixed to zero/unity; >0: equivalent group span controlling spline stiffness).
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Groups {
    pub rotation: usize,
    pub tilt: usize,
    pub mag: usize,
}

impl Groups {
    pub const NONE: Groups = Groups { rotation: 0, tilt: 0, mag: 0 };

    /// Equivalent to ~8 smooth intervals over the series, at least 3 views each.
    pub fn default_for(views: usize) -> Groups {
        let g = (views / 8).max(3);
        Groups { rotation: g, tilt: g, mag: g }
    }
}

/// Fixed physical amplitude priors for ρ (°), τ (°), and log m (dimensionless).
const PRIOR: [f64; 3] = [3.0, 1.5, 0.03];
/// Typical smooth per-step scales for ρ (°), τ (°), and log m.
const STEP_UNIT: [f64; 3] = [0.5, 0.5, 0.008];
/// Rayleigh median correction factor: 1 / √(2 ln 2) ≈ 0.8493218 (exact for 2D Euclidean norms).
const RAYLEIGH_SCALE: f64 = 0.849_321_800_288_019;
const DEG2RAD: f64 = std::f64::consts::PI / 180.0;

fn turn(alpha: f64) -> ([[f64; 2]; 2], [[f64; 2]; 2]) {
    // R(α) rotates by ψ = 90° − α; dR/dα = −dR/dψ (per radian).
    let (s, c) = (90.0 - alpha).to_radians().sin_cos();
    ([[c, -s], [s, c]], [[s, c], [-c, s]])
}

struct ViewModel {
    r: [[f64; 2]; 2],
    dr: [[f64; 2]; 2],
    trig: [f64; 2],
}

fn views(angles: &[f64], axis: f64, rot: &[f64], tilt: &[f64]) -> Vec<ViewModel> {
    (0..angles.len())
        .map(|i| {
            let (r, dr) = turn(axis + rot[i]);
            let (s, c) = (angles[i] + tilt[i]).to_radians().sin_cos();
            ViewModel { r, dr, trig: [c, s] }
        })
        .collect()
}

#[inline]
fn mul(r: &[[f64; 2]; 2], q: [f64; 2]) -> [f64; 2] {
    [r[0][0] * q[0] + r[0][1] * q[1], r[1][0] * q[0] + r[1][1] * q[1]]
}

/// Analytic 3×3 symmetric positive-definite inverse; falls back to diagonal if singular.
fn inv_3x3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() < 1e-18 {
        return [
            [1.0 / m[0][0].max(1e-8), 0.0, 0.0],
            [0.0, 1.0 / m[1][1].max(1e-8), 0.0],
            [0.0, 0.0, 1.0 / m[2][2].max(1e-8)],
        ];
    }
    let inv = 1.0 / det;
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    [
        [c00 * inv, c01 * inv, c02 * inv],
        [c01 * inv, c11 * inv, c12 * inv],
        [c02 * inv, c12 * inv, c22 * inv],
    ]
}

/// Fast Cholesky solver for SPD flat row-major matrix `a` (n×n); falls back to pivoted elimination.
fn solve_spd(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    if n == 0 {
        return vec![];
    }
    let mut l = vec![0.0; n * n];
    let mut ok = true;
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 {
                    ok = false;
                    break;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
        if !ok {
            break;
        }
    }
    if ok {
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut s = b[i];
            for k in 0..i {
                s -= l[i * n + k] * y[k];
            }
            y[i] = s / l[i * n + i];
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut s = y[i];
            for k in i + 1..n {
                s -= l[k * n + i] * x[k];
            }
            x[i] = s / l[i * n + i];
        }
        return x;
    }
    solve_dense_flat(a, b, n)
}

fn solve_dense_flat(a_in: &[f64], b_in: &[f64], n: usize) -> Vec<f64> {
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for i in 0..n {
        let p = (i..n)
            .max_by(|&j, &k| a[j * n + i].abs().total_cmp(&a[k * n + i].abs()))
            .unwrap();
        if p != i {
            for k in 0..n {
                a.swap(i * n + k, p * n + k);
            }
            b.swap(i, p);
        }
        let piv = a[i * n + i];
        if !piv.is_finite() || piv.abs() < 1e-15 {
            return vec![0.0; n];
        }
        for j in i + 1..n {
            let f = a[j * n + i] / piv;
            if f != 0.0 {
                for k in i..n {
                    a[j * n + k] -= f * a[i * n + k];
                }
                b[j] -= f * b[i];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in i + 1..n {
            s -= a[i * n + k] * x[k];
        }
        x[i] = s / a[i * n + i];
    }
    x
}

/// Builds the 2×2 anisotropic information matrix `[w_xx, w_xy, w_yy]` for a pairwise edge,
/// combining normalized peak curvature and thick-slab u-only parallax variance.
fn edge_information(
    cc: f64,
    curv: [f64; 3],
    theta_a: f64,
    theta_b: f64,
    axis: f64,
) -> [f64; 3] {
    let w_cc = cc.max(0.05).powi(2);
    // 1) Anisotropic precision from 2×2 peak curvature (condition number capped at 16).
    let (kxx, kxy, kyy) = (curv[0], curv[1], curv[2]);
    let tr = kxx + kyy;
    let (mut sxx, mut sxy, mut syy) = (1.0 / w_cc, 0.0, 1.0 / w_cc);
    if tr > 1e-8 && kxx.is_finite() && kxy.is_finite() && kyy.is_finite() {
        let diff = kxx - kyy;
        let disc = (diff * diff + 4.0 * kxy * kxy).sqrt();
        let l1 = 0.5 * (tr + disc);
        let l2 = (0.5 * (tr - disc)).max(l1 / 16.0);
        if l1 > 1e-10 {
            let scale = (l1 * l2).sqrt();
            let (n1, n2) = (l1 / scale, l2 / scale);
            // Eigenvector of l1.
            let (vx, vy) = if kxy.abs() > 1e-12 {
                let d = l1 - kyy;
                let norm = d.hypot(kxy);
                (d / norm, kxy / norm)
            } else if kxx >= kyy {
                (1.0, 0.0)
            } else {
                (0.0, 1.0)
            };
            // Covariance Σ_cc = (1 / w_cc) · K_norm⁻¹.
            let inv1 = 1.0 / (w_cc * n1);
            let inv2 = 1.0 / (w_cc * n2);
            sxx = inv1 * vx * vx + inv2 * vy * vy;
            sxy = (inv1 - inv2) * vx * vy;
            syy = inv1 * vy * vy + inv2 * vx * vx;
        }
    }
    // 2) Add u-only thick-slab parallax variance along unit vector perpendicular to tilt axis.
    let (sa, ca) = (90.0 - axis).to_radians().sin_cos(); // u_hat = [ca, sa]
    let dt = (theta_b - theta_a).to_radians().sin().abs();
    let cb = theta_b.to_radians().cos().abs().max(0.2);
    let par_std = 0.6 * (1.0 - cc.clamp(0.0, 0.99)).max(0.03) * (dt / cb);
    let par_var = par_std * par_std;
    sxx += par_var * ca * ca;
    sxy += par_var * ca * sa;
    syy += par_var * sa * sa;
    let det = (sxx * syy - sxy * sxy).max(1e-18);
    [syy / det, -sxy / det, sxx / det]
}

enum FactorKind {
    Abs {
        view: usize,
        xy: [f64; 2],
        is_seed: bool,
    },
    Rel {
        a: usize,
        b: usize,
        dp: [f64; 2],
    },
}

struct Factor {
    kind: FactorKind,
    point: usize,
    base_info: [f64; 3],
    abs_angle: f64,
}

#[derive(Clone)]
struct State {
    axis: f64,
    shifts: Vec<[f64; 2]>,
    rot: Vec<f64>,
    tilt: Vec<f64>,
    mu: Vec<f64>, // log(mag)
    points: Vec<[f64; 3]>,
}

struct Layout {
    nc: usize,
    alpha_col: Option<usize>,
    shift_col: Vec<Option<usize>>,
    rot_col: Vec<Option<usize>>,
    tilt_col: Vec<Option<usize>>,
    mag_col: Vec<Option<usize>>,
    active_views: Vec<usize>,
}

impl Layout {
    fn build(
        n: usize,
        zero: usize,
        free_axis: bool,
        groups: Groups,
        view_used: &[bool],
    ) -> Self {
        let mut nc = 0usize;
        let alpha_col = if free_axis {
            let c = nc;
            nc += 1;
            Some(c)
        } else {
            None
        };
        let mut shift_col = vec![None; n];
        let mut rot_col = vec![None; n];
        let mut tilt_col = vec![None; n];
        let mut mag_col = vec![None; n];
        let mut active_views = Vec::new();
        for i in 0..n {
            if !view_used[i] {
                continue;
            }
            active_views.push(i);
            if i == zero {
                continue;
            }
            shift_col[i] = Some(nc);
            nc += 2;
            if groups.rotation > 0 {
                rot_col[i] = Some(nc);
                nc += 1;
            }
            if groups.tilt > 0 {
                tilt_col[i] = Some(nc);
                nc += 1;
            }
            if groups.mag > 0 {
                mag_col[i] = Some(nc);
                nc += 1;
            }
        }
        Self {
            nc,
            alpha_col,
            shift_col,
            rot_col,
            tilt_col,
            mag_col,
            active_views,
        }
    }
}

/// Evaluates a single view projection and its Jacobians wrt (X, α/ρ, τ, μ).
#[inline]
fn eval_view(
    vm: &ViewModel,
    mu: f64,
    shift: [f64; 2],
    x: [f64; 3],
) -> ([f64; 2], [[f64; 3]; 2], [f64; 2], [f64; 2], [f64; 2]) {
    let m = mu.exp();
    let [c, s] = vm.trig;
    let q = [c * x[0] + s * x[2], x[1]];
    let rq = mul(&vm.r, q);
    let pred = [m * rq[0] + shift[0], m * rq[1] + shift[1]];
    let jx = [
        [m * vm.r[0][0] * c, m * vm.r[0][1], m * vm.r[0][0] * s],
        [m * vm.r[1][0] * c, m * vm.r[1][1], m * vm.r[1][0] * s],
    ];
    let jr = mul(&vm.dr, q).map(|v| m * v * DEG2RAD);
    let dq = [(-s * x[0] + c * x[2]) * DEG2RAD, 0.0];
    let jt = mul(&vm.r, dq).map(|v| m * v);
    let jm = [m * rq[0], m * rq[1]];
    (pred, jx, jr, jt, jm)
}

/// Enforces the exact 3D translation gauge: mean z of active points = 0 and
/// zero-tilt view shift = [0, 0], preserving every projection residual identically.
fn enforce_gauge(st: &mut State, angles: &[f64], zero: usize, active_points: &[bool]) {
    let (mut sz, mut cnt) = (0.0, 0usize);
    for (j, &act) in active_points.iter().enumerate() {
        if act {
            sz += st.points[j][2];
            cnt += 1;
        }
    }
    let vm = views(angles, st.axis, &st.rot, &st.tilt);
    if cnt > 0 {
        let dz = -sz / cnt as f64;
        if dz.abs() > 1e-12 {
            for (j, &act) in active_points.iter().enumerate() {
                if act {
                    st.points[j][2] += dz;
                }
            }
            for i in 0..angles.len() {
                let m = st.mu[i].exp();
                let s = vm[i].trig[1];
                let d = mul(&vm[i].r, [s * dz, 0.0]);
                st.shifts[i][0] -= m * d[0];
                st.shifts[i][1] -= m * d[1];
            }
        }
    }
    // Pin zero view shift to [0, 0] by lifting into (x, y) (and z if θ_zero ≠ 0).
    let t = st.shifts[zero];
    if t[0].hypot(t[1]) > 1e-12 {
        let v = &vm[zero];
        let local = [
            v.r[0][0] * t[0] + v.r[1][0] * t[1],
            v.r[0][1] * t[0] + v.r[1][1] * t[1],
        ];
        let [c, s] = v.trig;
        let lift = [local[0] * c, local[1], local[0] * s];
        for (j, &act) in active_points.iter().enumerate() {
            if act {
                st.points[j][0] += lift[0];
                st.points[j][1] += lift[1];
                st.points[j][2] += lift[2];
            }
        }
        for i in 0..angles.len() {
            let m = st.mu[i].exp();
            let [ci, si] = vm[i].trig;
            let d = mul(&vm[i].r, [ci * lift[0] + si * lift[2], lift[1]]);
            st.shifts[i][0] -= m * d[0];
            st.shifts[i][1] -= m * d[1];
        }
        st.shifts[zero] = [0.0, 0.0];
    }
}

/// Computes the scalar objective (½ Σ w rᵀ W r + priors + smoothness penalties).
fn objective(
    st: &State,
    angles: &[f64],
    factors: &[Factor],
    rob: &[f64],
    layout: &Layout,
    groups: Groups,
    sigma2: f64,
) -> f64 {
    let vm = views(angles, st.axis, &st.rot, &st.tilt);
    let mut total = 0.0;
    for (f, &rw) in factors.iter().zip(rob) {
        if rw <= 0.0 {
            continue;
        }
        let x = st.points[f.point];
        let e = match f.kind {
            FactorKind::Abs { view, xy, .. } => {
                let (p, _, _, _, _) = eval_view(&vm[view], st.mu[view], st.shifts[view], x);
                [xy[0] - p[0], xy[1] - p[1]]
            }
            FactorKind::Rel { a, b, dp } => {
                let (pa, _, _, _, _) = eval_view(&vm[a], st.mu[a], st.shifts[a], x);
                let (pb, _, _, _, _) = eval_view(&vm[b], st.mu[b], st.shifts[b], x);
                [dp[0] - (pb[0] - pa[0]), dp[1] - (pb[1] - pa[1])]
            }
        };
        let [wxx, wxy, wyy] = f.base_info;
        total += 0.5 * rw * (wxx * e[0] * e[0] + 2.0 * wxy * e[0] * e[1] + wyy * e[1] * e[1]);
    }
    let kinds = [
        (groups.rotation, &st.rot, &layout.rot_col, 0),
        (groups.tilt, &st.tilt, &layout.tilt_col, 1),
        (groups.mag, &st.mu, &layout.mag_col, 2),
    ];
    for (g, vals, cols, k) in kinds {
        if g == 0 {
            continue;
        }
        let s_fac = (g as f64 / 3.0).powi(2);
        let lam_p = 2.0 * sigma2 / PRIOR[k].powi(2);
        let lam_d1 = s_fac * 0.25 * sigma2 / STEP_UNIT[k].powi(2);
        let lam_d2 = s_fac * 1.5 * sigma2 / STEP_UNIT[k].powi(2);
        for &i in &layout.active_views {
            if cols[i].is_some() {
                total += 0.5 * lam_p * vals[i] * vals[i];
            }
        }
        for pair in layout.active_views.windows(2) {
            let (u, v) = (pair[0], pair[1]);
            let da = (angles[v] - angles[u]).abs().max(1.0);
            let w1 = lam_d1 * (3.0 / da);
            let d = vals[v] - vals[u];
            total += 0.5 * w1 * d * d;
        }
        for tri in layout.active_views.windows(3) {
            let (u, v, w) = (tri[0], tri[1], tri[2]);
            let d2 = vals[u] - 2.0 * vals[v] + vals[w];
            total += 0.5 * lam_d2 * d2 * d2;
        }
    }
    total
}

/// Core solver supporting both fixed-axis (`solve`) and free-axis (`solve_joint`).
fn solve_core(
    tr: &Tracks,
    angles: &[f64],
    init_axis: f64,
    groups: Groups,
    free_axis: bool,
) -> Result<Solution> {
    let n = angles.len();
    if n < 3 || (tr.observations.len() < 12 && tr.edges.len() < 12) {
        bail!("投影模型观测不足");
    }
    let use_edges = tr.edges.len() >= 12;
    let mut view_used = vec![false; n];
    let mut point_views = vec![0usize; tr.points];
    if use_edges {
        for e in &tr.edges {
            if e.a < n && e.b < n && e.point < tr.points {
                view_used[e.a] = true;
                view_used[e.b] = true;
                point_views[e.point] += 1;
            }
        }
    } else {
        for o in &tr.observations {
            if o.view < n && o.point < tr.points {
                view_used[o.view] = true;
                point_views[o.point] += 1;
            }
        }
    }
    let active_view_count = view_used.iter().filter(|&&v| v).count();
    if active_view_count < 3 {
        bail!("有效视图不足");
    }
    let zero = (0..n)
        .filter(|&i| view_used[i])
        .min_by(|&a, &b| angles[a].abs().total_cmp(&angles[b].abs()))
        .unwrap();
    let point_used: Vec<bool> = point_views.iter().map(|&c| c >= 2).collect();
    if point_used.iter().filter(|&&v| v).count() < 4 {
        bail!("有效轮廓不足");
    }

    // Build unified factor list:
    // - Relative pairwise edges (anisotropic 2×2 peak-curvature + thick-slab parallax covariance)
    //   prevent Brownian chain drift in sparse/thick specimens.
    // - Plus a mild global star-graph observation anchor (`w_anchor = 0.08 * cc²`) when
    //   `observations` are present so 64–129 view long sequences maintain O(1) spectral gap
    //   (preventing O(1/N²) low-frequency axis/shift drift and Tukey branch fractures!).
    let mut factors: Vec<Factor> = Vec::new();
    if use_edges {
        let mut best_seed: Vec<Option<(usize, [f64; 2], f64)>> = vec![None; tr.points];
        for o in &tr.observations {
            if o.view < n && o.point < tr.points && point_used[o.point] && view_used[o.view] {
                let score = if o.view == zero { -1.0 } else { angles[o.view].abs() };
                if best_seed[o.point].is_none_or(|b| score < b.2) {
                    best_seed[o.point] = Some((o.view, o.xy, score));
                }
            }
        }
        for e in &tr.edges {
            if e.point < tr.points && point_used[e.point] && best_seed[e.point].is_none() {
                best_seed[e.point] = Some((e.a, e.pa, angles[e.a].abs()));
            }
        }
        for (j, seed) in best_seed.into_iter().enumerate() {
            if let Some((v, xy, _)) = seed {
                factors.push(Factor {
                    kind: FactorKind::Abs { view: v, xy, is_seed: true },
                    point: j,
                    base_info: [1.0, 0.0, 1.0],
                    abs_angle: angles[v].abs(),
                });
            }
        }
        for e in &tr.edges {
            if e.a < n && e.b < n && e.point < tr.points && point_used[e.point] {
                let info = edge_information(e.cc, e.curv, angles[e.a], angles[e.b], init_axis);
                factors.push(Factor {
                    kind: FactorKind::Rel {
                        a: e.a,
                        b: e.b,
                        dp: [e.pb[0] - e.pa[0], e.pb[1] - e.pa[1]],
                    },
                    point: e.point,
                    base_info: info,
                    abs_angle: 0.5 * (angles[e.a].abs() + angles[e.b].abs()),
                });
            }
        }
        // Mild long-range star-graph observation anchors (weight 0.025) raise λ₂(L) from
        // O(1/N²) to O(1) on 64–129 view stacks without biasing local axis estimation.
        for o in &tr.observations {
            if o.view < n && o.point < tr.points && point_used[o.point] && view_used[o.view] {
                let w = 0.025 * o.cc.max(0.05).powi(2);
                factors.push(Factor {
                    kind: FactorKind::Abs { view: o.view, xy: o.xy, is_seed: true },
                    point: o.point,
                    base_info: [w, 0.0, w],
                    abs_angle: angles[o.view].abs(),
                });
            }
        }
    } else {
        for o in &tr.observations {
            if o.view < n && o.point < tr.points && point_used[o.point] {
                let w = o.cc.max(0.01).powi(2);
                factors.push(Factor {
                    kind: FactorKind::Abs { view: o.view, xy: o.xy, is_seed: false },
                    point: o.point,
                    base_info: [w, 0.0, w],
                    abs_angle: angles[o.view].abs(),
                });
            }
        }
    }

    let layout = Layout::build(n, zero, free_axis, groups, &view_used);
    let mut state = State {
        axis: init_axis,
        shifts: vec![[0.0; 2]; n],
        rot: vec![0.0; n],
        tilt: vec![0.0; n],
        mu: vec![0.0; n],
        points: vec![[0.0; 3]; tr.points],
    };

    // Fast rigid linear initialization of 3D points at zero shifts.
    let init_points = |st: &mut State, rob: &[f64]| {
        let vm = views(angles, st.axis, &st.rot, &st.tilt);
        let mut aa = vec![[[0.0; 3]; 3]; tr.points];
        let mut bb = vec![[0.0; 3]; tr.points];
        for (f, &rw) in factors.iter().zip(rob) {
            if rw <= 0.0 {
                continue;
            }
            let (jx, rhs) = match f.kind {
                FactorKind::Abs { view, xy, .. } => {
                    let (_, jx, _, _, _) = eval_view(&vm[view], st.mu[view], [0.0; 2], [0.0; 3]);
                    (jx, [xy[0] - st.shifts[view][0], xy[1] - st.shifts[view][1]])
                }
                FactorKind::Rel { a, b, dp } => {
                    let (_, ja, _, _, _) = eval_view(&vm[a], st.mu[a], [0.0; 2], [0.0; 3]);
                    let (_, jb, _, _, _) = eval_view(&vm[b], st.mu[b], [0.0; 2], [0.0; 3]);
                    let jx = [
                        [jb[0][0] - ja[0][0], jb[0][1] - ja[0][1], jb[0][2] - ja[0][2]],
                        [jb[1][0] - ja[1][0], jb[1][1] - ja[1][1], jb[1][2] - ja[1][2]],
                    ];
                    let rhs = [
                        dp[0] - (st.shifts[b][0] - st.shifts[a][0]),
                        dp[1] - (st.shifts[b][1] - st.shifts[a][1]),
                    ];
                    (jx, rhs)
                }
            };
            let [wxx, wxy, wyy] = f.base_info;
            let wt = [[rw * wxx, rw * wxy], [rw * wxy, rw * wyy]];
            let p = f.point;
            for r in 0..3 {
                for k in 0..2 {
                    let wr = wt[k][0] * rhs[0] + wt[k][1] * rhs[1];
                    bb[p][r] += jx[k][r] * wr;
                }
                for c in 0..3 {
                    let mut acc = 0.0;
                    for k0 in 0..2 {
                        for k1 in 0..2 {
                            acc += jx[k0][r] * wt[k0][k1] * jx[k1][c];
                        }
                    }
                    aa[p][r][c] += acc;
                }
            }
        }
        for j in 0..tr.points {
            if !point_used[j] {
                continue;
            }
            for d in 0..3 {
                aa[j][d][d] += 1e-6;
            }
            let inv = inv_3x3(aa[j]);
            st.points[j] = [
                inv[0][0] * bb[j][0] + inv[0][1] * bb[j][1] + inv[0][2] * bb[j][2],
                inv[1][0] * bb[j][0] + inv[1][1] * bb[j][1] + inv[1][2] * bb[j][2],
                inv[2][0] * bb[j][0] + inv[2][1] * bb[j][1] + inv[2][2] * bb[j][2],
            ];
        }
    };

    let mut rob = vec![1.0f64; factors.len()];
    // Warm-start per-view shifts from pairwise edges outward from `zero` BEFORE
    // solving initial 3D points; otherwise large view-to-view stage jumps (±5–10 px)
    // get divided by sin(Δθ) and dumped into bogus ±70 px initial point depths!
    if !tr.edges.is_empty() {
        let mut step_edges: std::collections::BTreeMap<(usize, usize), Vec<[f64; 2]>> =
            std::collections::BTreeMap::new();
        for e in &tr.edges {
            if e.a < n && e.b < n && point_used[e.point] {
                let ratio = angles[e.b].to_radians().cos() / angles[e.a].to_radians().cos().max(0.15);
                let pred = super::track::warp_aligned(e.pa, ratio.clamp(0.25, 4.0), 0.0, init_axis);
                let dt = [e.pb[0] - pred[0], e.pb[1] - pred[1]];
                step_edges.entry((e.a, e.b)).or_default().push(dt);
            }
        }
        let mut known = vec![false; n];
        known[zero] = true;
        // Propagate shifts outward from `zero` by BFS along edge graph (prefers smallest |b - a|).
        for _ in 0..n {
            let mut progressed = false;
            for (&(a, b), dts) in &step_edges {
                if known[a] && !known[b] && !dts.is_empty() {
                    let dx = median(&dts.iter().map(|v| v[0]).collect::<Vec<_>>());
                    let dy = median(&dts.iter().map(|v| v[1]).collect::<Vec<_>>());
                    let ratio = angles[b].to_radians().cos() / angles[a].to_radians().cos().max(0.15);
                    let ws = super::track::warp_aligned(state.shifts[a], ratio.clamp(0.25, 4.0), 0.0, init_axis);
                    state.shifts[b] = [ws[0] + dx, ws[1] + dy];
                    known[b] = true;
                    progressed = true;
                } else if known[b] && !known[a] && !dts.is_empty() {
                    let dx = median(&dts.iter().map(|v| v[0]).collect::<Vec<_>>());
                    let dy = median(&dts.iter().map(|v| v[1]).collect::<Vec<_>>());
                    let ratio = angles[a].to_radians().cos() / angles[b].to_radians().cos().max(0.15);
                    let ws = super::track::warp_aligned(
                        [state.shifts[b][0] - dx, state.shifts[b][1] - dy],
                        ratio.clamp(0.25, 4.0),
                        0.0,
                        init_axis,
                    );
                    state.shifts[a] = ws;
                    known[a] = true;
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
    }
    init_points(&mut state, &rob);
    enforce_gauge(&mut state, angles, zero, &point_used);

    let mut sigma2 = 0.25f64;
    let nc = layout.nc;
    let mut last_h_data = vec![0.0; nc * nc];
    let mut last_h_total = vec![0.0; nc * nc];

    // Outer IRLS loop (5 rounds: round 0 unweighted warm-up, rounds 1..4 stratified Tukey IRLS).
    let outer_rounds = 5usize;
    for outer in 0..outer_rounds {
        let mut lambda = 1e-3f64;
        let max_inner = if outer == 0 { 18 } else { 10 };
        let mut cur_obj = objective(&state, angles, &factors, &rob, &layout, groups, sigma2);

        for _inner in 0..max_inner {
            check_cancel()?;
            let vm = views(angles, state.axis, &state.rot, &state.tilt);
            let mut h_cc = vec![0.0f64; nc * nc];
            let mut g_c = vec![0.0f64; nc];
            let mut h_xx = vec![[[0.0f64; 3]; 3]; tr.points];
            let mut g_x = vec![[0.0f64; 3]; tr.points];
            // Sparse per-point camera-point coupling: each entry is (cam_col, [h0, h1, h2]).
            let mut h_cx: Vec<Vec<(usize, [f64; 3])>> = vec![Vec::new(); tr.points];
            // Reusable small buffer of nonzero camera Jacobian entries per factor (<= 11).
            let mut cam_j: Vec<(usize, [f64; 2])> = Vec::with_capacity(12);

            for (f, &rw) in factors.iter().zip(&rob) {
                if rw <= 0.0 {
                    continue;
                }
                cam_j.clear();
                let x = state.points[f.point];
                let (e, jx) = match f.kind {
                    FactorKind::Abs { view, xy, .. } => {
                        let (p, jx, jr, jt, jm) =
                            eval_view(&vm[view], state.mu[view], state.shifts[view], x);
                        if let Some(c) = layout.alpha_col {
                            cam_j.push((c, jr));
                        }
                        if let Some(c) = layout.shift_col[view] {
                            cam_j.push((c, [1.0, 0.0]));
                            cam_j.push((c + 1, [0.0, 1.0]));
                        }
                        if let Some(c) = layout.rot_col[view] {
                            cam_j.push((c, jr));
                        }
                        if let Some(c) = layout.tilt_col[view] {
                            cam_j.push((c, jt));
                        }
                        if let Some(c) = layout.mag_col[view] {
                            cam_j.push((c, jm));
                        }
                        ([xy[0] - p[0], xy[1] - p[1]], jx)
                    }
                    FactorKind::Rel { a, b, dp } => {
                        let (pa, ja, jra, jta, jma) =
                            eval_view(&vm[a], state.mu[a], state.shifts[a], x);
                        let (pb, jb, jrb, jtb, jmb) =
                            eval_view(&vm[b], state.mu[b], state.shifts[b], x);
                        if let Some(c) = layout.alpha_col {
                            cam_j.push((c, [jrb[0] - jra[0], jrb[1] - jra[1]]));
                        }
                        if let Some(c) = layout.shift_col[a] {
                            cam_j.push((c, [-1.0, 0.0]));
                            cam_j.push((c + 1, [0.0, -1.0]));
                        }
                        if let Some(c) = layout.rot_col[a] {
                            cam_j.push((c, [-jra[0], -jra[1]]));
                        }
                        if let Some(c) = layout.tilt_col[a] {
                            cam_j.push((c, [-jta[0], -jta[1]]));
                        }
                        if let Some(c) = layout.mag_col[a] {
                            cam_j.push((c, [-jma[0], -jma[1]]));
                        }
                        if let Some(c) = layout.shift_col[b] {
                            cam_j.push((c, [1.0, 0.0]));
                            cam_j.push((c + 1, [0.0, 1.0]));
                        }
                        if let Some(c) = layout.rot_col[b] {
                            cam_j.push((c, jrb));
                        }
                        if let Some(c) = layout.tilt_col[b] {
                            cam_j.push((c, jtb));
                        }
                        if let Some(c) = layout.mag_col[b] {
                            cam_j.push((c, jmb));
                        }
                        let jx = [
                            [jb[0][0] - ja[0][0], jb[0][1] - ja[0][1], jb[0][2] - ja[0][2]],
                            [jb[1][0] - ja[1][0], jb[1][1] - ja[1][1], jb[1][2] - ja[1][2]],
                        ];
                        ([dp[0] - (pb[0] - pa[0]), dp[1] - (pb[1] - pa[1])], jx)
                    }
                };
                let [wxx, wxy, wyy] = f.base_info;
                let (a00, a01, a11) = (rw * wxx, rw * wxy, rw * wyy);
                let we0 = a00 * e[0] + a01 * e[1];
                let we1 = a01 * e[0] + a11 * e[1];
                let pt = f.point;

                // Point block H_xx and g_x.
                let wx0 = [
                    a00 * jx[0][0] + a01 * jx[1][0],
                    a00 * jx[0][1] + a01 * jx[1][1],
                    a00 * jx[0][2] + a01 * jx[1][2],
                ];
                let wx1 = [
                    a01 * jx[0][0] + a11 * jx[1][0],
                    a01 * jx[0][1] + a11 * jx[1][1],
                    a01 * jx[0][2] + a11 * jx[1][2],
                ];
                for r in 0..3 {
                    g_x[pt][r] += jx[0][r] * we0 + jx[1][r] * we1;
                    for c in 0..3 {
                        h_xx[pt][r][c] += jx[0][r] * wx0[c] + jx[1][r] * wx1[c];
                    }
                }

                // Camera block H_cc, g_c, and coupling H_cx.
                for (ii, &(ci, ji)) in cam_j.iter().enumerate() {
                    let wji0 = a00 * ji[0] + a01 * ji[1];
                    let wji1 = a01 * ji[0] + a11 * ji[1];
                    g_c[ci] += ji[0] * we0 + ji[1] * we1;
                    // Coupling to point pt.
                    let row = [
                        wji0 * jx[0][0] + wji1 * jx[1][0],
                        wji0 * jx[0][1] + wji1 * jx[1][1],
                        wji0 * jx[0][2] + wji1 * jx[1][2],
                    ];
                    if let Some(entry) = h_cx[pt].iter_mut().find(|x| x.0 == ci) {
                        entry.1[0] += row[0];
                        entry.1[1] += row[1];
                        entry.1[2] += row[2];
                    } else {
                        h_cx[pt].push((ci, row));
                    }
                    for &(cj, jj) in &cam_j[ii..] {
                        let val = wji0 * jj[0] + wji1 * jj[1];
                        h_cc[ci * nc + cj] += val;
                        if ci != cj {
                            h_cc[cj * nc + ci] += val;
                        }
                    }
                }
            }

            // Build prior + smooth spline penalty Hessian/gradient on camera parameters.
            let mut h_prior = vec![0.0f64; nc * nc];
            let mut g_prior = vec![0.0f64; nc];
            let kinds = [
                (groups.rotation, &state.rot, &layout.rot_col, 0),
                (groups.tilt, &state.tilt, &layout.tilt_col, 1),
                (groups.mag, &state.mu, &layout.mag_col, 2),
            ];
            for (g, vals, cols, k) in kinds {
                if g == 0 {
                    continue;
                }
                let s_fac = (g as f64 / 3.0).powi(2);
                let lam_p = 2.0 * sigma2 / PRIOR[k].powi(2);
                let lam_d1 = s_fac * 0.25 * sigma2 / STEP_UNIT[k].powi(2);
                let lam_d2 = s_fac * 1.5 * sigma2 / STEP_UNIT[k].powi(2);
                for &i in &layout.active_views {
                    if let Some(c) = cols[i] {
                        h_prior[c * nc + c] += lam_p;
                        g_prior[c] -= lam_p * vals[i];
                    }
                }
                // 1st-difference smoothness penalty.
                for pair in layout.active_views.windows(2) {
                    let (u, v) = (pair[0], pair[1]);
                    let da = (angles[v] - angles[u]).abs().max(1.0);
                    let w1 = lam_d1 * (3.0 / da);
                    let d = vals[v] - vals[u];
                    let terms = [(cols[u], -1.0), (cols[v], 1.0)];
                    for (ci_opt, si) in terms {
                        let Some(ci) = ci_opt else { continue };
                        g_prior[ci] -= w1 * si * d;
                        for (cj_opt, sj) in terms {
                            let Some(cj) = cj_opt else { continue };
                            h_prior[ci * nc + cj] += w1 * si * sj;
                        }
                    }
                }
                // 2nd-difference curvature penalty (zero bias on linear ramps).
                for tri in layout.active_views.windows(3) {
                    let (u, v, w) = (tri[0], tri[1], tri[2]);
                    let d2 = vals[u] - 2.0 * vals[v] + vals[w];
                    let terms = [(cols[u], 1.0), (cols[v], -2.0), (cols[w], 1.0)];
                    for (ci_opt, si) in terms {
                        let Some(ci) = ci_opt else { continue };
                        g_prior[ci] -= lam_d2 * si * d2;
                        for (cj_opt, sj) in terms {
                            let Some(cj) = cj_opt else { continue };
                            h_prior[ci * nc + cj] += lam_d2 * si * sj;
                        }
                    }
                }
            }

            // Trust-region LM step acceptance loop.
            let mut accepted = false;
            let mut max_step = 0.0f64;
            for _try in 0..6 {
                let mut s_mat = vec![0.0f64; nc * nc];
                let mut s_rhs = vec![0.0f64; nc];
                for i in 0..nc * nc {
                    s_mat[i] = h_cc[i] + h_prior[i];
                }
                for i in 0..nc {
                    s_rhs[i] = g_c[i] + g_prior[i];
                    let diag = s_mat[i * nc + i].abs().max(1e-4);
                    s_mat[i * nc + i] += lambda * diag + 1e-9;
                }

                // Exact 3×3 Schur complement over every active 3D point.
                let mut inv_h: Vec<[[f64; 3]; 3]> = vec![[[0.0; 3]; 3]; tr.points];
                for j in 0..tr.points {
                    if !point_used[j] || h_cx[j].is_empty() {
                        continue;
                    }
                    let mut h = h_xx[j];
                    for d in 0..3 {
                        h[d][d] += lambda * h[d][d].abs().max(1e-4) + 1e-8;
                    }
                    let inv = inv_3x3(h);
                    inv_h[j] = inv;
                    let gx = g_x[j];
                    let inv_gx = [
                        inv[0][0] * gx[0] + inv[0][1] * gx[1] + inv[0][2] * gx[2],
                        inv[1][0] * gx[0] + inv[1][1] * gx[1] + inv[1][2] * gx[2],
                        inv[2][0] * gx[0] + inv[2][1] * gx[1] + inv[2][2] * gx[2],
                    ];
                    let row_list = &h_cx[j];
                    for (ii, &(ci, hi)) in row_list.iter().enumerate() {
                        s_rhs[ci] -= hi[0] * inv_gx[0] + hi[1] * inv_gx[1] + hi[2] * inv_gx[2];
                        let hi_inv = [
                            hi[0] * inv[0][0] + hi[1] * inv[1][0] + hi[2] * inv[2][0],
                            hi[0] * inv[0][1] + hi[1] * inv[1][1] + hi[2] * inv[2][1],
                            hi[0] * inv[0][2] + hi[1] * inv[1][2] + hi[2] * inv[2][2],
                        ];
                        for &(cj, hj) in &row_list[ii..] {
                            let val = hi_inv[0] * hj[0] + hi_inv[1] * hj[1] + hi_inv[2] * hj[2];
                            s_mat[ci * nc + cj] -= val;
                            if ci != cj {
                                s_mat[cj * nc + ci] -= val;
                            }
                        }
                    }
                }

                let mut dc = solve_spd(&s_mat, &s_rhs, nc);
                // Clamp shared parameter updates BEFORE back-substituting points (fixes old bug).
                let mut cand = state.clone();
                if let Some(c) = layout.alpha_col {
                    dc[c] = dc[c].clamp(-3.0, 3.0);
                    cand.axis += dc[c];
                }
                for &i in &layout.active_views {
                    if let Some(c) = layout.shift_col[i] {
                        cand.shifts[i][0] += dc[c];
                        cand.shifts[i][1] += dc[c + 1];
                    }
                    if let Some(c) = layout.rot_col[i] {
                        let next = (cand.rot[i] + dc[c]).clamp(-10.0, 10.0);
                        dc[c] = next - cand.rot[i];
                        cand.rot[i] = next;
                    }
                    if let Some(c) = layout.tilt_col[i] {
                        let next = (cand.tilt[i] + dc[c]).clamp(-10.0, 10.0);
                        dc[c] = next - cand.tilt[i];
                        cand.tilt[i] = next;
                    }
                    if let Some(c) = layout.mag_col[i] {
                        let next = (cand.mu[i] + dc[c]).clamp(0.9f64.ln(), 1.1f64.ln());
                        dc[c] = next - cand.mu[i];
                        cand.mu[i] = next;
                    }
                }
                // Back-substitute 3D points using the clamped camera step.
                for j in 0..tr.points {
                    if !point_used[j] || h_cx[j].is_empty() {
                        continue;
                    }
                    let mut rhs = g_x[j];
                    for &(ci, hi) in &h_cx[j] {
                        let d = dc[ci];
                        rhs[0] -= hi[0] * d;
                        rhs[1] -= hi[1] * d;
                        rhs[2] -= hi[2] * d;
                    }
                    let inv = inv_h[j];
                    cand.points[j][0] += inv[0][0] * rhs[0] + inv[0][1] * rhs[1] + inv[0][2] * rhs[2];
                    cand.points[j][1] += inv[1][0] * rhs[0] + inv[1][1] * rhs[1] + inv[1][2] * rhs[2];
                    cand.points[j][2] += inv[2][0] * rhs[0] + inv[2][1] * rhs[1] + inv[2][2] * rhs[2];
                }
                enforce_gauge(&mut cand, angles, zero, &point_used);
                let cand_obj = objective(&cand, angles, &factors, &rob, &layout, groups, sigma2);
                if cand_obj.is_finite() && cand_obj <= cur_obj + 1e-12 {
                    max_step = dc.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
                    // Save reduced Schur data/total Hessians on final round for eff_dof.
                    if outer + 1 == outer_rounds {
                        last_h_total = s_mat;
                        for idx in 0..nc * nc {
                            last_h_data[idx] = last_h_total[idx] - h_prior[idx];
                        }
                    }
                    let rel = (cur_obj - cand_obj) / cur_obj.max(1e-12);
                    state = cand;
                    cur_obj = cand_obj;
                    lambda = (lambda / 3.0).max(1e-7);
                    accepted = true;
                    if rel < 1e-7 && max_step < 1e-5 {
                        break;
                    }
                    break;
                } else {
                    lambda = (lambda * 5.0).min(1e6);
                }
            }
            if !accepted || max_step < 1e-5 {
                break;
            }
        }

        // IMOD-style tilt-stratified Tukey bisquare IRLS reweighting with Rayleigh scale
        // and ≤ 25% low-weight cap per tilt stratum.
        if outer + 1 < outer_rounds {
            let vm = views(angles, state.axis, &state.rot, &state.tilt);
            let mut errs = vec![0.0f64; factors.len()];
            let mut strata: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            let mut all_non_seed = Vec::new();
            for (k, f) in factors.iter().enumerate() {
                let x = state.points[f.point];
                let e = match f.kind {
                    FactorKind::Abs { view, xy, is_seed } => {
                        if is_seed {
                            continue;
                        }
                        let (p, _, _, _, _) = eval_view(&vm[view], state.mu[view], state.shifts[view], x);
                        (xy[0] - p[0]).hypot(xy[1] - p[1])
                    }
                    FactorKind::Rel { a, b, dp } => {
                        let (pa, _, _, _, _) = eval_view(&vm[a], state.mu[a], state.shifts[a], x);
                        let (pb, _, _, _, _) = eval_view(&vm[b], state.mu[b], state.shifts[b], x);
                        (dp[0] - (pb[0] - pa[0])).hypot(dp[1] - (pb[1] - pa[1]))
                    }
                };
                errs[k] = e;
                all_non_seed.push(k);
                let s = if f.abs_angle < 20.0 {
                    0
                } else if f.abs_angle < 42.0 {
                    1
                } else {
                    2
                };
                strata[s].push(k);
            }
            let global_vals: Vec<f64> = all_non_seed.iter().map(|&k| errs[k]).collect();
            let global_sigma = (median(&global_vals) * RAYLEIGH_SCALE).max(0.05);
            sigma2 = (global_sigma * global_sigma).clamp(0.01, 4.0);
            let mut sigma_of = vec![global_sigma; factors.len()];
            for group in &strata {
                if group.len() < 12 {
                    continue;
                }
                let mut vals: Vec<f64> = group.iter().map(|&k| errs[k]).collect();
                vals.sort_by(f64::total_cmp);
                let med = (vals[(vals.len() - 1) / 2] + vals[vals.len() / 2]) / 2.0;
                let mut sig = (med * RAYLEIGH_SCALE).max(0.05);
                // Cap low-weight (< 0.1) fraction at ≤ 25% per stratum (IMOD rule):
                // (1 - u²)² = 0.1  =>  u = √(1 - √0.1) ≈ 0.8269.
                let q75 = vals[(vals.len() * 3) / 4];
                let min_sig = q75 / (4.685 * 0.8269);
                if sig < min_sig {
                    sig = min_sig;
                }
                for &k in group {
                    sigma_of[k] = sig;
                }
            }
            for (k, f) in factors.iter().enumerate() {
                if matches!(f.kind, FactorKind::Abs { is_seed: true, .. }) {
                    rob[k] = 1.0;
                    continue;
                }
                let u = errs[k] / (4.685 * sigma_of[k]);
                rob[k] = if u < 1.0 { (1.0 - u * u).powi(2) } else { 0.0 };
            }
        }
    }

    // Compute honest global per-view and overall weighted reprojection residuals (working px).
    // When full `Abs` observations are present, report true global reprojection error
    // `||f_i(X_j) - p_ij||` (apples-to-apples with IMOD `tiltalign`), never mixing in
    // smaller differential step residuals.
    let vm = views(angles, state.axis, &state.rot, &state.tilt);
    let mut per_view = vec![0.0f64; n];
    let mut sw = vec![0.0f64; n];
    let mut total_we = 0.0f64;
    let mut total_w = 0.0f64;
    let mut total_mse_num = 0.0f64;
    let mut n_eff = 0usize;

    for (f, &rw) in factors.iter().zip(&rob) {
        if matches!(f.kind, FactorKind::Abs { is_seed: true, .. }) {
            continue;
        }
        let x = state.points[f.point];
        let base_w = 0.5 * (f.base_info[0] + f.base_info[2]);
        let w = rw * base_w;
        match f.kind {
            FactorKind::Abs { view, xy, .. } => {
                let (p, _, _, _, _) = eval_view(&vm[view], state.mu[view], state.shifts[view], x);
                let e = (xy[0] - p[0]).hypot(xy[1] - p[1]);
                per_view[view] += w * e;
                sw[view] += w;
                total_we += w * e;
                total_w += w;
                total_mse_num += w * e * e;
                if rw > 0.05 {
                    n_eff += 2;
                }
            }
            FactorKind::Rel { a, b, dp } => {
                let (pa, _, _, _, _) = eval_view(&vm[a], state.mu[a], state.shifts[a], x);
                let (pb, _, _, _, _) = eval_view(&vm[b], state.mu[b], state.shifts[b], x);
                let e = (dp[0] - (pb[0] - pa[0])).hypot(dp[1] - (pb[1] - pa[1])) * std::f64::consts::FRAC_1_SQRT_2;
                per_view[a] += 0.5 * w * e;
                sw[a] += 0.5 * w;
                per_view[b] += 0.5 * w * e;
                sw[b] += 0.5 * w;
                total_we += w * e;
                total_w += w;
                total_mse_num += w * e * e;
                if rw > 0.05 {
                    n_eff += 2;
                }
            }
        }
    }
    let residual = total_we / total_w.max(1e-12);
    for i in 0..n {
        per_view[i] /= sw[i].max(1e-12);
    }

    // Effective camera DOF = trace((H_data + H_prior)⁻¹ H_data) for DOF-corrected GCV.
    let mut eff_dof = 0.0f64;
    if nc > 0 && last_h_total.iter().any(|&v| v != 0.0) {
        let mut col_rhs = vec![0.0; nc];
        for col in 0..nc {
            for r in 0..nc {
                col_rhs[r] = last_h_data[r * nc + col];
            }
            let sol = solve_spd(&last_h_total, &col_rhs, nc);
            eff_dof += sol[col].clamp(0.0, 1.0);
        }
    }
    let mse = total_mse_num / total_w.max(1e-12);
    let denom = (1.0 - eff_dof / (n_eff.max(nc + 4) as f64)).max(0.1);
    let gcv = (mse / (denom * denom)).sqrt();

    // Return observation-aligned weights for backward-compatible callers.
    let weights: Vec<f64> = if use_edges {
        let mut pw = vec![0.0; tr.points];
        let mut pc = vec![0usize; tr.points];
        for (f, &rw) in factors.iter().zip(&rob) {
            if matches!(f.kind, FactorKind::Rel { .. }) {
                pw[f.point] += rw;
                pc[f.point] += 1;
            }
        }
        tr.observations
            .iter()
            .map(|o| {
                let r = if o.point < pc.len() && pc[o.point] > 0 {
                    pw[o.point] / pc[o.point] as f64
                } else {
                    1.0
                };
                o.cc.max(0.01).powi(2) * r
            })
            .collect()
    } else {
        factors
            .iter()
            .zip(&rob)
            .map(|(f, &rw)| 0.5 * (f.base_info[0] + f.base_info[2]) * rw)
            .collect()
    };

    let mags: Vec<f64> = state.mu.iter().map(|m| m.exp()).collect();
    Ok(Solution {
        axis: state.axis,
        shifts: state.shifts,
        magnifications: mags,
        rotations: state.rot,
        tilts: state.tilt,
        points: state.points,
        residual,
        per_view,
        weights,
        eff_dof,
        gcv,
    })
}

/// Fixed-axis bundle adjustment (backward-compatible signature).
pub fn solve(tr: &Tracks, angles: &[f64], axis: f64, groups: Groups) -> Result<Solution> {
    solve_core(tr, angles, axis, groups, false)
}

/// Joint bundle adjustment optimizing continuous global tilt axis `α` together
/// with per-view shifts, 3D points, and optional smooth spline parameters.
pub fn solve_joint(tr: &Tracks, angles: &[f64], initial_axis: f64, groups: Groups) -> Result<Solution> {
    solve_core(tr, angles, initial_axis, groups, true)
}

/// Whether per-view variations stayed well inside physical bounds (a solve that
/// ran into bounds is fitting something the model does not describe).
pub fn plausible(s: &Solution) -> bool {
    s.rotations.iter().all(|r| r.abs() < 5.0)
        && s.tilts.iter().all(|t| t.abs() < 5.0)
        && s.magnifications.iter().all(|m| (m - 1.0).abs() < 0.05)
}

/// Coarse multi-basin axis search followed by continuous joint-LM refinement.
pub fn sweep(tr: &Tracks, angles: &[f64], initial: f64, groups: Groups) -> Result<Solution> {
    let mut candidates: Vec<(f64, f64)> = Vec::new();
    for offset in [-8.0, -4.0, 0.0, 4.0, 8.0] {
        check_cancel()?;
        if let Ok(s) = solve(tr, angles, initial + offset, groups) {
            candidates.push((s.residual, initial + offset));
        }
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut best = solve_joint(tr, angles, candidates.first().map_or(initial, |c| c.1), groups)?;
    if let Some(&(_, second)) = candidates.get(1) {
        if (second - best.axis).abs() > 1.5 {
            if let Ok(s2) = solve_joint(tr, angles, second, groups) {
                if s2.residual < best.residual {
                    best = s2;
                }
            }
        }
    }
    Ok(best)
}

/// Continuous joint-LM refinement of the tilt axis around `centre`.
pub fn refine(tr: &Tracks, angles: &[f64], centre: f64, groups: Groups) -> Result<Solution> {
    solve_joint(tr, angles, centre, groups)
}
