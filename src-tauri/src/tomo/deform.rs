//! Dose-ordered 3D B-spline specimen deformation model (Tier 2).
//!
//! Represents slow, beam-induced 3D specimen doming and lateral warping as
//!   d(x, y, s) = Σ_{a,b,l} B_a(ξ) B_b(η) T_l(s) c_{a,b,l} ∈ ℝ³
//! in raw-pixel units, where (ξ, η) ∈ [-1, 1]² are normalized specimen
//! coordinates across and along the tilt axis, and s ∈ [0, 1] is the
//! normalized square-root cumulative electron dose (initial-dose gauge
//! T_l(0) = 0).
//!
//! Fitted from local projection-matching patch residuals via anisotropic
//! Tukey-IRLS ridge regression with spatial/temporal smoothness penalties,
//! soft suppression of global affine modes, and an exact analytical
//! Sherman–Morrison–Woodbury leave-one-out cross-validation (LOO-CV) gate
//! that selects optimal regularization and rejects noise on rigid specimens.

use super::median;
use serde::{Deserialize, Serialize};

/// Smooth 3D spatio-temporal deformation field stored on `Alignment`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Field {
    /// Spatial control grid across X (perpendicular to tilt axis) and Y (along axis).
    pub nx: usize,
    pub ny: usize,
    /// Number of temporal dose basis functions (1..=3), all vanishing at s = 0.
    pub kt: usize,
    /// Control-point 3D displacements `[dx, dy, dz]` in raw pixels, indexed as
    /// `((iy * nx + ix) * kt + l)`.
    pub coeff: Vec<[f64; 3]>,
    /// Per-file-index normalized dose coordinate `s ∈ [0, 1]` (typically `√(D / D_max)`).
    pub dose_norm: Vec<f64>,
    /// Exact hat-matrix LOO RMSE reduction ratio `(rmse_zero - rmse_loo) / rmse_zero`.
    #[serde(default)]
    pub loo_gain: f64,
    /// Effective degrees of freedom of the regularized fit.
    #[serde(default)]
    pub eff_dof: f64,
}

/// One local patch displacement observation in aligned coordinates, produced by
/// `refine::measure_local_patches`.
#[derive(Clone, Copy, Debug)]
pub struct LocalObs {
    pub view: usize,
    pub file_index: usize,
    /// Patch center `(u, v)` in centered raw-scale aligned pixels.
    pub uv: [f64; 2],
    /// Refined tilt angle of this view (°).
    pub theta: f64,
    /// Measured residual shift `[du, dv]` (raw aligned pixels): `view(u) ≈ proj(u − du)`.
    pub shift: [f64; 2],
    /// Normalized correlation of the patch match.
    pub cc: f64,
    /// 2×2 normalized peak curvature `[k_xx, k_xy, k_yy]` in raw-pixel⁻².
    pub curv: [f64; 3],
}

impl Field {
    /// Clamped uniform B-spline basis (degree `min(n - 1, 2)`) evaluated at `u ∈ [0, 1]`.
    pub fn bspline_1d(n: usize, u: f64) -> Vec<f64> {
        if n <= 1 {
            return vec![1.0; n];
        }
        let u = u.clamp(0.0, 1.0);
        let p = (n - 1).min(2);
        let m = n + p + 1;
        let inner = n - p;
        let mut t = vec![0.0; m];
        for i in 0..=p {
            t[i] = 0.0;
            t[m - 1 - i] = 1.0;
        }
        for j in 1..inner {
            t[p + j] = j as f64 / inner as f64;
        }
        let mut b = vec![0.0; n + p];
        if u >= 1.0 {
            b[n - 1] = 1.0;
        } else {
            for i in 0..n + p - 1 {
                if u >= t[i] && u < t[i + 1] {
                    b[i] = 1.0;
                    break;
                }
            }
        }
        for d in 1..=p {
            let mut next = vec![0.0; n + p - d];
            for i in 0..next.len() {
                let d1 = t[i + d] - t[i];
                let d2 = t[i + d + 1] - t[i + 1];
                let a = if d1 > 0.0 { (u - t[i]) / d1 * b[i] } else { 0.0 };
                let c = if d2 > 0.0 { (t[i + d + 1] - u) / d2 * b[i + 1] } else { 0.0 };
                next[i] = a + c;
            }
            b = next;
        }
        b.truncate(n);
        b
    }

    /// Well-conditioned unit-amplitude temporal basis vanishing at `s = 0` (initial-dose gauge).
    pub fn time_basis(kt: usize, s: f64) -> Vec<f64> {
        let s = s.clamp(0.0, 1.0);
        let all = [
            s,
            4.0 * s * (1.0 - s),
            20.784_609_69 * s * (s - 0.5) * (s - 1.0),
        ];
        all[..kt.min(3)].to_vec()
    }

    /// Normalized dose coordinate for stack section `file_index`.
    pub fn dose_of(&self, file_index: usize) -> f64 {
        self.dose_norm.get(file_index).copied().unwrap_or(0.0)
    }

    /// 3D displacement `[dx, dy, dz]` (raw pixels) at normalized specimen
    /// coordinates `(xi, eta) ∈ [-1, 1]²` and normalized dose `s ∈ [0, 1]`.
    pub fn displacement(&self, xi: f64, eta: f64, s: f64) -> [f64; 3] {
        if self.nx == 0 || self.ny == 0 || self.kt == 0 || self.coeff.len() != self.nx * self.ny * self.kt {
            return [0.0; 3];
        }
        let bx = Self::bspline_1d(self.nx, 0.5 * (xi.clamp(-1.0, 1.0) + 1.0));
        let by = Self::bspline_1d(self.ny, 0.5 * (eta.clamp(-1.0, 1.0) + 1.0));
        let bt = Self::time_basis(self.kt, s);
        let mut out = [0.0; 3];
        for (iy, &wy) in by.iter().enumerate() {
            if wy == 0.0 {
                continue;
            }
            for (ix, &wx) in bx.iter().enumerate() {
                let wxy = wx * wy;
                if wxy == 0.0 {
                    continue;
                }
                let base = (iy * self.nx + ix) * self.kt;
                for (l, &wt) in bt.iter().enumerate() {
                    let w = wxy * wt;
                    let c = self.coeff[base + l];
                    out[0] += w * c[0];
                    out[1] += w * c[1];
                    out[2] += w * c[2];
                }
            }
        }
        out
    }

    /// Projected 2D shift `[du, dv]` (raw pixels in aligned frame) at mid-plane
    /// aligned coordinate `(u, v)` (raw centered pixels), tilt `theta_deg`,
    /// image size `(width, height)`, and `file_index`.
    pub fn projected_shift(
        &self,
        u: f64,
        v: f64,
        theta_deg: f64,
        width: usize,
        height: usize,
        file_index: usize,
    ) -> [f64; 2] {
        let (st, ct) = theta_deg.to_radians().sin_cos();
        let hw = (width as f64 * 0.5).max(1.0);
        let hh = (height as f64 * 0.5).max(1.0);
        let x = u / ct.abs().max(0.2);
        let xi = (x / hw).clamp(-1.0, 1.0);
        let eta = (v / hh).clamp(-1.0, 1.0);
        let d = self.displacement(xi, eta, self.dose_of(file_index));
        [ct * d[0] + st * d[2], d[1]]
    }
}

/// Computes normalized square-root dose coordinates `s ∈ [0, 1]` indexed by `file_index`.
/// Uses `pre_exposure` when present; otherwise falls back to `|angle|` ordering
/// (dose-symmetric approximation) or section order.
pub fn dose_coords(angles: &[f64], pre_exposure: &[f64]) -> Vec<f64> {
    let n = angles.len();
    if n == 0 {
        return vec![];
    }
    if pre_exposure.len() == n && pre_exposure.iter().all(|v| v.is_finite() && *v >= 0.0) {
        let lo = pre_exposure.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = pre_exposure.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if hi > lo + 1e-9 {
            return pre_exposure
                .iter()
                .map(|&d| ((d - lo) / (hi - lo)).clamp(0.0, 1.0).sqrt())
                .collect();
        }
    }
    let max_a = angles.iter().map(|a| a.abs()).fold(0.0f64, f64::max);
    if max_a > 1e-6 {
        angles.iter().map(|a| (a.abs() / max_a).clamp(0.0, 1.0).sqrt()).collect()
    } else {
        (0..n)
            .map(|i| (i as f64 / (n - 1).max(1) as f64).sqrt())
            .collect()
    }
}

/// Inverts an `n × n` SPD matrix via Cholesky decomposition; returns `None` if singular.
fn invert_spd(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !s.is_finite() || s <= 1e-16 {
                    return None;
                }
                l[i * n + j] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    let mut inv = vec![0.0; n * n];
    let mut y = vec![0.0; n];
    for col in 0..n {
        for i in 0..n {
            let mut s = if i == col { 1.0 } else { 0.0 };
            for k in 0..i {
                s -= l[i * n + k] * y[k];
            }
            y[i] = s / l[i * n + i];
        }
        for i in (0..n).rev() {
            let mut s = y[i];
            for k in i + 1..n {
                s -= l[k * n + i] * inv[k * n + col];
            }
            inv[i * n + col] = s / l[i * n + i];
        }
    }
    Some(inv)
}

/// Builds the spatial + temporal roughness + global-mean-suppression regularization matrix
/// of size `3M × 3M` (with variable layout `c[comp * M + m]`, `comp ∈ {0:x, 1:y, 2:z}`).
pub(crate) fn reg_matrix(nx: usize, ny: usize, kt: usize) -> Vec<f64> {
    let m = nx * ny * kt;
    let dim = 3 * m;
    let mut r = vec![0.0f64; dim * dim];
    let add_pair = |r: &mut [f64], i: usize, j: usize, w: f64| {
        r[i * dim + i] += w;
        r[j * dim + j] += w;
        r[i * dim + j] -= w;
        r[j * dim + i] -= w;
    };
    let add_triple = |r: &mut [f64], a: usize, b: usize, c: usize, w: f64| {
        let idx = [a, b, c];
        let sgn = [1.0, -2.0, 1.0];
        for p in 0..3 {
            for q in 0..3 {
                r[idx[p] * dim + idx[q]] += w * sgn[p] * sgn[q];
            }
        }
    };
    let idx = |comp: usize, ix: usize, iy: usize, l: usize| comp * m + (iy * nx + ix) * kt + l;

    for comp in 0..3 {
        for l in 0..kt {
            // Higher-order temporal modes are regularized slightly more strongly.
            let tw = match l {
                0 => 1.0,
                1 => 2.5,
                _ => 6.0,
            };
            // Mild amplitude ridge keeps unobserved corners bounded.
            for iy in 0..ny {
                for ix in 0..nx {
                    let k = idx(comp, ix, iy, l);
                    r[k * dim + k] += 0.15 * tw;
                }
            }
            // Spatial 1st-difference smoothness.
            for iy in 0..ny {
                for ix in 0..nx.saturating_sub(1) {
                    add_pair(&mut r, idx(comp, ix, iy, l), idx(comp, ix + 1, iy, l), 0.6 * tw);
                }
            }
            for iy in 0..ny.saturating_sub(1) {
                for ix in 0..nx {
                    add_pair(&mut r, idx(comp, ix, iy, l), idx(comp, ix, iy + 1, l), 0.6 * tw);
                }
            }
            // Spatial 2nd-difference curvature smoothness (low penalty on smooth quadratic doming).
            for iy in 0..ny {
                for ix in 0..nx.saturating_sub(2) {
                    add_triple(
                        &mut r,
                        idx(comp, ix, iy, l),
                        idx(comp, ix + 1, iy, l),
                        idx(comp, ix + 2, iy, l),
                        1.5 * tw,
                    );
                }
            }
            for iy in 0..ny.saturating_sub(2) {
                for ix in 0..nx {
                    add_triple(
                        &mut r,
                        idx(comp, ix, iy, l),
                        idx(comp, ix, iy + 1, l),
                        idx(comp, ix, iy + 2, l),
                        1.5 * tw,
                    );
                }
            }
            // Gentle nullspace damper on spatially-constant mean (avoids degeneracy
            // with global view shifts without distorting smooth doming fields).
            let np = (nx * ny) as f64;
            let mean_w = 0.5 / (np * np);
            for iy1 in 0..ny {
                for ix1 in 0..nx {
                    let k1 = idx(comp, ix1, iy1, l);
                    for iy2 in 0..ny {
                        for ix2 in 0..nx {
                            let k2 = idx(comp, ix2, iy2, l);
                            r[k1 * dim + k2] += mean_w;
                        }
                    }
                }
            }
        }
    }
    r
}

/// Computes the 2×2 anisotropic observation weight matrix `[w_xx, w_xy, w_yy]` from `LocalObs`.
fn obs_weight(o: &LocalObs) -> [f64; 3] {
    let w_cc = o.cc.max(0.05).powi(2);
    let [kxx, kxy, kyy] = o.curv;
    let tr = kxx + kyy;
    if tr > 1e-8 && kxx.is_finite() && kxy.is_finite() && kyy.is_finite() {
        let diff = kxx - kyy;
        let disc = (diff * diff + 4.0 * kxy * kxy).sqrt();
        let l1 = 0.5 * (tr + disc);
        let l2 = (0.5 * (tr - disc)).max(l1 / 9.0);
        if l1 > 1e-10 {
            let scale = (l1 * l2).sqrt();
            let (n1, n2) = (w_cc * l1 / scale, w_cc * l2 / scale);
            let (vx, vy) = if kxy.abs() > 1e-12 {
                let d = l1 - kyy;
                let norm = d.hypot(kxy);
                (d / norm, kxy / norm)
            } else if kxx >= kyy {
                (1.0, 0.0)
            } else {
                (0.0, 1.0)
            };
            return [
                n1 * vx * vx + n2 * vy * vy,
                (n1 - n2) * vx * vy,
                n1 * vy * vy + n2 * vx * vx,
            ];
        }
    }
    [w_cc, 0.0, w_cc]
}

/// Fits a dose-ordered 3D B-spline deformation field from local patch observations
/// measured relative to an undeformed (`s = 0`) reference frame.
///
/// Selects the regularization scale automatically over a logarithmic grid using
/// exact Sherman–Morrison–Woodbury leave-one-patch-out cross-validation (`LOO-CV`),
/// and returns `None` unless the deformation demonstrably improves LOO residuals
/// over zero deformation (`rmse_loo < 0.96 * rmse_zero`, paired LOO gain > 2 SE,
/// and physical peak displacement < 30 raw pixels).
pub fn fit(
    obs: &[LocalObs],
    width: usize,
    height: usize,
    dose_norm: &[f64],
) -> Option<Field> {
    if obs.len() < 40 || width == 0 || height == 0 {
        return None;
    }
    let mut view_fi: std::collections::BTreeMap<usize, usize> = std::collections::BTreeMap::new();
    for o in obs {
        view_fi.entry(o.view).or_insert(o.file_index);
    }
    if view_fi.len() < 6 {
        return None;
    }
    let (nx, ny) = (3usize, 3usize);
    let kt = if view_fi.len() >= 10 { 2 } else { 1 };
    let m = nx * ny * kt;
    let dim = 3 * m;

    let hw = (width as f64 * 0.5).max(1.0);
    let hh = (height as f64 * 0.5).max(1.0);

    // Precompute basis vectors φ_i, trig (cos θ_i, sin θ_i), and anisotropic base weights.
    struct Row {
        phi: Vec<f64>,
        ct: f64,
        st: f64,
        y: [f64; 2],
        w: [f64; 3],
        view: usize,
    }
    let rows: Vec<Row> = obs
        .iter()
        .filter(|o| o.shift[0].is_finite() && o.shift[1].is_finite() && o.cc > 0.02)
        .map(|o| {
            let (st, ct) = o.theta.to_radians().sin_cos();
            let x = o.uv[0] / ct.abs().max(0.2);
            let xi = (x / hw).clamp(-1.0, 1.0);
            let eta = (o.uv[1] / hh).clamp(-1.0, 1.0);
            let s = dose_norm.get(o.file_index).copied().unwrap_or(0.0);
            let bx = Field::bspline_1d(nx, 0.5 * (xi + 1.0));
            let by = Field::bspline_1d(ny, 0.5 * (eta + 1.0));
            let bt = Field::time_basis(kt, s);
            let mut phi = vec![0.0; m];
            for (iy, &wy) in by.iter().enumerate() {
                for (ix, &wx) in bx.iter().enumerate() {
                    let wxy = wx * wy;
                    let base = (iy * nx + ix) * kt;
                    for (l, &wt) in bt.iter().enumerate() {
                        phi[base + l] = wxy * wt;
                    }
                }
            }
            Row { phi, ct, st, y: o.shift, w: obs_weight(o), view: o.view }
        })
        .collect();
    if rows.len() < 40 {
        return None;
    }

    let r_base = reg_matrix(nx, ny, kt);
    let mut best: Option<(f64, f64, f64, Vec<f64>)> = None; // (loo_mse, zero_mse, eff_dof, coeff)

    // Evaluate regularization strengths via exact analytical hat-matrix LOO-CV.
    let avg_w = rows.iter().map(|r| 0.5 * (r.w[0] + r.w[2])).sum::<f64>() / rows.len() as f64;
    let reg_scale_unit = avg_w.max(1e-4) * (rows.len() as f64 / m as f64).max(1.0);

    for &alpha in &[1e-3, 1e-2, 0.05, 0.25, 1.0, 4.0] {
        let lam = alpha * reg_scale_unit;
        let mut rob = vec![1.0f64; rows.len()];
        let mut c = vec![0.0f64; dim];
        let mut h_data = vec![0.0f64; dim * dim];
        let mut a_inv: Option<Vec<f64>> = None;

        // 4 rounds of Tukey bisquare IRLS.
        for it in 0..4 {
            h_data.fill(0.0);
            let mut rhs = vec![0.0f64; dim];
            for (row, &rw) in rows.iter().zip(&rob) {
                if rw <= 0.0 {
                    continue;
                }
                let [w00, w01, w11] = [rw * row.w[0], rw * row.w[1], rw * row.w[2]];
                let (ct, st) = (row.ct, row.st);
                let wy0 = w00 * row.y[0] + w01 * row.y[1];
                let wy1 = w01 * row.y[0] + w11 * row.y[1];
                for i in 0..m {
                    let pi = row.phi[i];
                    if pi == 0.0 {
                        continue;
                    }
                    let ix = i;
                    let iy = m + i;
                    let iz = 2 * m + i;
                    rhs[ix] += ct * pi * wy0;
                    rhs[iy] += pi * wy1;
                    rhs[iz] += st * pi * wy0;
                    for j in 0..m {
                        let pj = row.phi[j];
                        if pj == 0.0 {
                            continue;
                        }
                        let pp = pi * pj;
                        let (jx, jy, jz) = (j, m + j, 2 * m + j);
                        let xx = w00 * ct * ct * pp;
                        let xz = w00 * ct * st * pp;
                        let zz = w00 * st * st * pp;
                        let xy = w01 * ct * pp;
                        let zy = w01 * st * pp;
                        let yy = w11 * pp;
                        h_data[ix * dim + jx] += xx;
                        h_data[ix * dim + jy] += xy;
                        h_data[ix * dim + jz] += xz;
                        h_data[iy * dim + jx] += xy;
                        h_data[iy * dim + jy] += yy;
                        h_data[iy * dim + jz] += zy;
                        h_data[iz * dim + jx] += xz;
                        h_data[iz * dim + jy] += zy;
                        h_data[iz * dim + jz] += zz;
                    }
                }
            }
            let mut a_tot = vec![0.0f64; dim * dim];
            for k in 0..dim * dim {
                a_tot[k] = h_data[k] + lam * r_base[k];
            }
            for i in 0..dim {
                a_tot[i * dim + i] += 1e-8;
            }
            let Some(inv) = invert_spd(&a_tot, dim) else {
                a_inv = None;
                break;
            };
            for i in 0..dim {
                let mut s = 0.0;
                for j in 0..dim {
                    s += inv[i * dim + j] * rhs[j];
                }
                c[i] = s;
            }
            a_inv = Some(inv);
            if it == 3 {
                break;
            }
            let errs: Vec<f64> = rows
                .iter()
                .map(|row| {
                    let (mut dx, mut dy, mut dz) = (0.0, 0.0, 0.0);
                    for i in 0..m {
                        let p = row.phi[i];
                        dx += p * c[i];
                        dy += p * c[m + i];
                        dz += p * c[2 * m + i];
                    }
                    let pu = row.ct * dx + row.st * dz;
                    (row.y[0] - pu).hypot(row.y[1] - dy)
                })
                .collect();
            let scale = (median(&errs) * 0.849_321_8).max(0.05);
            for (k, &e) in errs.iter().enumerate() {
                let u = e / (4.685 * scale);
                rob[k] = if u < 1.0 { (1.0 - u * u).powi(2) } else { 0.0 };
            }
        }

        let Some(inv) = a_inv else { continue };
        // Effective DOF = trace(A⁻¹ H_data).
        let mut eff_dof = 0.0;
        for i in 0..dim {
            let mut s = 0.0;
            for j in 0..dim {
                s += inv[i * dim + j] * h_data[j * dim + i];
            }
            eff_dof += s;
        }
        // Exact analytical 2×2 hat-matrix LOO residual per observation:
        // r_loo = (I₂ − J_i A⁻¹ J_iᵀ W_i)⁻¹ r_i.
        let mut loo_num = 0.0;
        let mut zero_num = 0.0;
        let mut w_sum = 0.0;
        let mut view_gain: std::collections::BTreeMap<usize, (f64, f64)> = std::collections::BTreeMap::new();
        let mut tmp0 = vec![0.0f64; dim];
        let mut tmp1 = vec![0.0f64; dim];

        for (row, &rw) in rows.iter().zip(&rob) {
            if rw < 0.1 {
                continue;
            }
            let (mut dx, mut dy, mut dz) = (0.0, 0.0, 0.0);
            for i in 0..m {
                let p = row.phi[i];
                dx += p * c[i];
                dy += p * c[m + i];
                dz += p * c[2 * m + i];
            }
            let r0 = row.y[0] - (row.ct * dx + row.st * dz);
            let r1 = row.y[1] - dy;
            // Compute v0 = A⁻¹ J_0ᵀ and v1 = A⁻¹ J_1ᵀ.
            for k in 0..dim {
                let (mut s0, mut s1) = (0.0, 0.0);
                for i in 0..m {
                    let p = row.phi[i];
                    if p == 0.0 {
                        continue;
                    }
                    s0 += (inv[k * dim + i] * row.ct + inv[k * dim + 2 * m + i] * row.st) * p;
                    s1 += inv[k * dim + m + i] * p;
                }
                tmp0[k] = s0;
                tmp1[k] = s1;
            }
            // G = J_i A⁻¹ J_iᵀ (2×2 symmetric).
            let (mut g00, mut g01, mut g11) = (0.0, 0.0, 0.0);
            for i in 0..m {
                let p = row.phi[i];
                if p == 0.0 {
                    continue;
                }
                let j0x = row.ct * p;
                let j0z = row.st * p;
                g00 += j0x * tmp0[i] + j0z * tmp0[2 * m + i];
                g01 += j0x * tmp1[i] + j0z * tmp1[2 * m + i];
                g11 += p * tmp1[m + i];
            }
            let [w00, w01, w11] = [rw * row.w[0], rw * row.w[1], rw * row.w[2]];
            // L = G · W (2×2).
            let l00 = g00 * w00 + g01 * w01;
            let l01 = g00 * w01 + g01 * w11;
            let l10 = g01 * w00 + g11 * w01;
            let l11 = g01 * w01 + g11 * w11;
            // M = I - L.
            let m00 = (1.0 - l00).max(0.15);
            let m01 = -l01;
            let m10 = -l10;
            let m11 = (1.0 - l11).max(0.15);
            let det = (m00 * m11 - m01 * m10).max(0.05);
            let e_loo0 = (m11 * r0 - m01 * r1) / det;
            let e_loo1 = (-m10 * r0 + m00 * r1) / det;

            let w_scalar = 0.5 * (w00 + w11);
            let q_loo = w_scalar * (e_loo0 * e_loo0 + e_loo1 * e_loo1);
            let q_zero = w_scalar * (row.y[0] * row.y[0] + row.y[1] * row.y[1]);
            loo_num += q_loo;
            zero_num += q_zero;
            w_sum += w_scalar;
            let entry = view_gain.entry(row.view).or_insert((0.0, 0.0));
            entry.0 += q_zero - q_loo;
            entry.1 += w_scalar;
        }
        if w_sum <= 1e-12 || view_gain.len() < 4 {
            continue;
        }
        let loo_mse = loo_num / w_sum;
        let zero_mse = zero_num / w_sum;

        // Paired per-view LOO improvement check (must beat 0 by > 2 SE across views).
        let gains: Vec<f64> = view_gain
            .values()
            .filter(|v| v.1 > 1e-12)
            .map(|v| v.0 / v.1)
            .collect();
        let nv = gains.len() as f64;
        let mean_g = gains.iter().sum::<f64>() / nv;
        let var_g = gains.iter().map(|x| (x - mean_g).powi(2)).sum::<f64>() / (nv - 1.0).max(1.0);
        let se_g = (var_g / nv).sqrt();
        if mean_g <= 2.0 * se_g {
            continue;
        }
        if best.as_ref().is_none_or(|b| loo_mse < b.0) {
            best = Some((loo_mse, zero_mse, eff_dof, c));
        }
    }

    let (loo_mse, zero_mse, eff_dof, c) = best?;
    let rmse_loo = loo_mse.sqrt();
    let rmse_zero = zero_mse.sqrt();
    if rmse_zero <= 1e-6 || rmse_loo >= 0.95 * rmse_zero {
        return None;
    }
    let coeff: Vec<[f64; 3]> = (0..m).map(|i| [c[i], c[m + i], c[2 * m + i]]).collect();
    // Physical sanity bound: reject runaway coefficients (> 30 raw pixels).
    let max_disp = coeff
        .iter()
        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
        .fold(0.0f64, f64::max);
    if !max_disp.is_finite() || max_disp > 30.0 {
        return None;
    }
    Some(Field {
        nx,
        ny,
        kt,
        coeff,
        dose_norm: dose_norm.to_vec(),
        loo_gain: (rmse_zero - rmse_loo) / rmse_zero,
        eff_dof,
    })
}

/// Analytic 3×3 SPD inverse for per-point Schur complement.
fn inv_3x3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() < 1e-14 {
        return None;
    }
    let inv = 1.0 / det;
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    Some([
        [c00 * inv, c01 * inv, c02 * inv],
        [c01 * inv, c11 * inv, c12 * inv],
        [c02 * inv, c12 * inv, c22 * inv],
    ])
}

/// Evaluates the peak 3D physical displacement magnitude (raw pixels) of a `Field`
/// across `(xi, eta) ∈ [-1, 1]²` and `s ∈ [0, 1]`.
pub fn peak_displacement(f: &Field) -> f64 {
    let mut best = 0.0f64;
    for &s in &[0.25, 0.5, 0.75, 1.0] {
        for iy in 0..5 {
            let eta = -1.0 + 0.5 * iy as f64;
            for ix in 0..5 {
                let xi = -1.0 + 0.5 * ix as f64;
                let d = f.displacement(xi, eta, s);
                best = best.max((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
            }
        }
    }
    best
}

/// Computes the weighted 2D track reprojection residual (raw pixels, overall and per-view)
/// of `a.tracks.observations` under `a`'s full projection model — including `a.deform`
/// when present — by triangulating each tracked 3D point via robust Tukey-IRLS.
pub fn track_reprojection_residual(a: &super::Alignment) -> Option<(f64, Vec<f64>)> {
    let nv = a.views.len();
    if nv < 3 || a.tracks.observations.is_empty() || a.tracks.points == 0 {
        return None;
    }
    let bin_f = a.bin.max(1) as f64;
    let hw = (a.width as f64 * 0.5).max(1.0);
    let hh = (a.height as f64 * 0.5).max(1.0);
    let mut by_pt: Vec<Vec<(usize, f64, f64, [f64; 2], f64)>> = vec![Vec::new(); a.tracks.points];
    for o in &a.tracks.observations {
        if o.view >= nv || o.point >= a.tracks.points || a.views[o.view].excluded || o.cc <= 0.02 {
            continue;
        }
        let v = &a.views[o.view];
        let r = super::geometry::rotation(a.axis + v.rotation);
        let dx = o.xy[0] * bin_f - v.shift[0];
        let dy = o.xy[1] * bin_f - v.shift[1];
        let inv_m = 1.0 / v.mag.max(0.5);
        let q = [
            inv_m * (r[0][0] * dx + r[1][0] * dy),
            inv_m * (r[0][1] * dx + r[1][1] * dy),
        ];
        let (st, ct) = v.refined().to_radians().sin_cos();
        by_pt[o.point].push((o.view, ct, st, q, o.cc.max(0.05).powi(2)));
    }
    let mut sum_all = 0.0;
    let mut w_all = 0.0;
    let mut sum_v = vec![0.0; nv];
    let mut w_v = vec![0.0; nv];
    for obs in &by_pt {
        if obs.len() < 3 {
            continue;
        }
        // Initial rigid triangulation to get (xi, eta) for evaluating optional `a.deform`.
        let mut h = [[0.0; 3]; 3];
        let mut g = [0.0; 3];
        for &(_, ct, st, q, w) in obs {
            h[0][0] += w * ct * ct;
            h[0][2] += w * ct * st;
            h[2][0] += w * ct * st;
            h[2][2] += w * st * st;
            h[1][1] += w;
            g[0] += w * ct * q[0];
            g[1] += w * q[1];
            g[2] += w * st * q[0];
        }
        for d in 0..3 {
            h[d][d] += 1e-6;
        }
        let Some(inv0) = inv_3x3(h) else { continue };
        let mut x3 = [
            inv0[0][0] * g[0] + inv0[0][1] * g[1] + inv0[0][2] * g[2],
            inv0[1][0] * g[0] + inv0[1][1] * g[1] + inv0[1][2] * g[2],
            inv0[2][0] * g[0] + inv0[2][1] * g[1] + inv0[2][2] * g[2],
        ];
        // Subtract optional 3D deformation at (xi, eta, s_v) and re-triangulate X_j^(0).
        if let Some(df) = &a.deform {
            let xi = (x3[0] / hw).clamp(-1.0, 1.0);
            let eta = (x3[1] / hh).clamp(-1.0, 1.0);
            let mut g2 = [0.0; 3];
            for &(v, ct, st, q, w) in obs {
                let d = df.displacement(xi, eta, df.dose_of(a.views[v].file_index));
                let qu = q[0] - (ct * d[0] + st * d[2]);
                let qv = q[1] - d[1];
                g2[0] += w * ct * qu;
                g2[1] += w * qv;
                g2[2] += w * st * qu;
            }
            x3 = [
                inv0[0][0] * g2[0] + inv0[0][1] * g2[1] + inv0[0][2] * g2[2],
                inv0[1][0] * g2[0] + inv0[1][1] * g2[1] + inv0[1][2] * g2[2],
                inv0[2][0] * g2[0] + inv0[2][1] * g2[1] + inv0[2][2] * g2[2],
            ];
        }
        let xi = (x3[0] / hw).clamp(-1.0, 1.0);
        let eta = (x3[1] / hh).clamp(-1.0, 1.0);
        for &(v, ct, st, q, w) in obs {
            let d = a.deform.as_ref().map_or([0.0; 3], |df| {
                df.displacement(xi, eta, df.dose_of(a.views[v].file_index))
            });
            let pu = ct * (x3[0] + d[0]) + st * (x3[2] + d[2]);
            let pv = x3[1] + d[1];
            let err = (q[0] - pu).hypot(q[1] - pv);
            sum_all += w * err;
            w_all += w;
            sum_v[v] += w * err;
            w_v[v] += w;
        }
    }
    if w_all <= 1e-12 {
        return None;
    }
    let per_view = (0..nv)
        .map(|v| if w_v[v] > 1e-12 { sum_v[v] / w_v[v] } else { 0.0 })
        .collect();
    Some((sum_all / w_all, per_view))
}

/// TomoAlign-style full-tilt-range BA residual 3D B-spline solver (Tier 2).
///
/// Jointly solves for every tracked 3D point's undeformed (`s = 0`) position `X_j^(0)`
/// and the shared dose-ordered 3D B-spline coefficients `c ∈ ℝ^{3M}` via exact 3×3
/// Schur complement + Tukey-IRLS. Unlike single-view LOO reprojection (which suffers
/// from Central-Slice adjacent-dose cancellation on dose-symmetric tilt series),
/// multi-view tracks connect `0°` directly to `±60°` and observe the full 3D dome.
///
/// Regularization strength and acceptance are selected strictly by 5-fold
/// view-stratified cross-validation (holding out entire tilt views from both
/// triangulation and spline fitting): requires paired per-view CV improvement
/// `> 2 SE` and `rmse_cv < 0.94 * rmse_zero`.
pub fn fit_from_tracks(a: &super::Alignment, dose_norm: &[f64]) -> Option<Field> {
    let nv = a.views.len();
    if nv < 8 || a.tracks.observations.is_empty() || a.tracks.points == 0 || a.width == 0 || a.height == 0 {
        return None;
    }
    let bin_f = a.bin.max(1) as f64;
    let hw = (a.width as f64 * 0.5).max(1.0);
    let hh = (a.height as f64 * 0.5).max(1.0);

    // Group active observations in aligned raw-pixel coordinates by 3D point.
    struct RawObs {
        view: usize,
        file_index: usize,
        theta: f64,
        ct: f64,
        st: f64,
        q: [f64; 2],
        w: f64,
    }
    let mut raw_by_pt: Vec<Vec<RawObs>> = (0..a.tracks.points).map(|_| Vec::new()).collect();
    for o in &a.tracks.observations {
        if o.view >= nv || o.point >= a.tracks.points || a.views[o.view].excluded || o.cc <= 0.04 {
            continue;
        }
        let v = &a.views[o.view];
        let r = super::geometry::rotation(a.axis + v.rotation);
        let dx = o.xy[0] * bin_f - v.shift[0];
        let dy = o.xy[1] * bin_f - v.shift[1];
        let inv_m = 1.0 / v.mag.max(0.5);
        let q = [
            inv_m * (r[0][0] * dx + r[1][0] * dy),
            inv_m * (r[0][1] * dx + r[1][1] * dy),
        ];
        if !q[0].is_finite() || !q[1].is_finite() {
            continue;
        }
        let theta = v.refined();
        let (st, ct) = theta.to_radians().sin_cos();
        raw_by_pt[o.point].push(RawObs {
            view: o.view,
            file_index: v.file_index,
            theta,
            ct,
            st,
            q,
            w: o.cc.max(0.05).powi(2),
        });
    }

    // Keep well-conditioned 3D tracks spanning ≥ 5 views and ≥ 25° tilt range.
    struct TrackObs {
        pt: usize,
        view: usize,
        ct: f64,
        st: f64,
        q: [f64; 2],
        w: f64,
        phi: Vec<f64>,
    }
    let mut active_views_set = std::collections::BTreeSet::new();
    let mut kept_raw: Vec<Vec<RawObs>> = Vec::new();
    for obs in raw_by_pt {
        if obs.len() < 5 {
            continue;
        }
        let lo = obs.iter().map(|o| o.theta).fold(f64::INFINITY, f64::min);
        let hi = obs.iter().map(|o| o.theta).fold(f64::NEG_INFINITY, f64::max);
        if hi - lo < 25.0 {
            continue;
        }
        for o in &obs {
            active_views_set.insert(o.view);
        }
        kept_raw.push(obs);
    }
    let n_pts = kept_raw.len();
    if n_pts < 12 || active_views_set.len() < 8 {
        return None;
    }

    let (nx, ny) = (3usize, 3usize);
    let kt = if active_views_set.len() >= 10 { 2 } else { 1 };
    let m = nx * ny * kt;
    let dim = 3 * m;

    // Triangulate initial (x_j, y_j) per track and precompute spatial×temporal B-spline basis.
    let mut obs_all: Vec<TrackObs> = Vec::new();
    let mut pt_ranges: Vec<(usize, usize)> = Vec::with_capacity(n_pts);
    for (pt_idx, list) in kept_raw.iter().enumerate() {
        let mut h = [[0.0; 3]; 3];
        let mut g = [0.0; 3];
        for o in list {
            h[0][0] += o.w * o.ct * o.ct;
            h[0][2] += o.w * o.ct * o.st;
            h[2][0] += o.w * o.ct * o.st;
            h[2][2] += o.w * o.st * o.st;
            h[1][1] += o.w;
            g[0] += o.w * o.ct * o.q[0];
            g[1] += o.w * o.q[1];
            g[2] += o.w * o.st * o.q[0];
        }
        for d in 0..3 {
            h[d][d] += 1e-6;
        }
        let Some(inv) = inv_3x3(h) else {
            pt_ranges.push((obs_all.len(), obs_all.len()));
            continue;
        };
        let x0 = inv[0][0] * g[0] + inv[0][1] * g[1] + inv[0][2] * g[2];
        let y0 = inv[1][0] * g[0] + inv[1][1] * g[1] + inv[1][2] * g[2];
        let xi = (x0 / hw).clamp(-1.0, 1.0);
        let eta = (y0 / hh).clamp(-1.0, 1.0);
        let bx = Field::bspline_1d(nx, 0.5 * (xi + 1.0));
        let by = Field::bspline_1d(ny, 0.5 * (eta + 1.0));
        let start = obs_all.len();
        for o in list {
            let s = dose_norm.get(o.file_index).copied().unwrap_or(0.0);
            let bt = Field::time_basis(kt, s);
            let mut phi = vec![0.0; m];
            for (iy, &wy) in by.iter().enumerate() {
                for (ix, &wx) in bx.iter().enumerate() {
                    let wxy = wx * wy;
                    let base = (iy * nx + ix) * kt;
                    for (l, &wt) in bt.iter().enumerate() {
                        phi[base + l] = wxy * wt;
                    }
                }
            }
            obs_all.push(TrackObs {
                pt: pt_idx,
                view: o.view,
                ct: o.ct,
                st: o.st,
                q: o.q,
                w: o.w,
                phi,
            });
        }
        pt_ranges.push((start, obs_all.len()));
    }
    if obs_all.len() < 60 {
        return None;
    }

    let r_base = reg_matrix(nx, ny, kt);
    let avg_w = obs_all.iter().map(|o| o.w).sum::<f64>() / obs_all.len() as f64;
    let reg_unit = avg_w.max(1e-4) * (obs_all.len() as f64 / m as f64).max(1.0);

    // 5-fold interleaved view partition sorted by tilt angle.
    let mut sorted_views: Vec<usize> = active_views_set.into_iter().collect();
    sorted_views.sort_by(|&i, &j| a.views[i].refined().total_cmp(&a.views[j].refined()));
    let n_folds = 5usize.min(sorted_views.len() / 2).max(2);
    let mut view_fold = vec![usize::MAX; nv];
    for (pos, &v) in sorted_views.iter().enumerate() {
        view_fold[v] = pos % n_folds;
    }

    // Helper: triangulate null (c = 0) 3D points with 3-round Tukey IRLS on views where `use_view[v]`.
    let solve_null = |use_view: &[bool]| -> Vec<Option<[f64; 3]>> {
        let mut pts = vec![None; n_pts];
        let mut rob = vec![1.0f64; obs_all.len()];
        for it in 0..3 {
            let mut errs = Vec::new();
            for (j, &(st, en)) in pt_ranges.iter().enumerate() {
                let mut h = [[0.0; 3]; 3];
                let mut g = [0.0; 3];
                let mut cnt = 0usize;
                for idx in st..en {
                    let o = &obs_all[idx];
                    if !use_view[o.view] || rob[idx] <= 0.0 {
                        continue;
                    }
                    let w = o.w * rob[idx];
                    h[0][0] += w * o.ct * o.ct;
                    h[0][2] += w * o.ct * o.st;
                    h[2][0] += w * o.ct * o.st;
                    h[2][2] += w * o.st * o.st;
                    h[1][1] += w;
                    g[0] += w * o.ct * o.q[0];
                    g[1] += w * o.q[1];
                    g[2] += w * o.st * o.q[0];
                    cnt += 1;
                }
                if cnt < 3 {
                    pts[j] = None;
                    continue;
                }
                for d in 0..3 {
                    h[d][d] += 1e-6;
                }
                pts[j] = inv_3x3(h).map(|inv| {
                    [
                        inv[0][0] * g[0] + inv[0][1] * g[1] + inv[0][2] * g[2],
                        inv[1][0] * g[0] + inv[1][1] * g[1] + inv[1][2] * g[2],
                        inv[2][0] * g[0] + inv[2][1] * g[1] + inv[2][2] * g[2],
                    ]
                });
            }
            if it == 2 {
                break;
            }
            for o in &obs_all {
                if use_view[o.view] {
                    if let Some(x) = pts[o.pt] {
                        let e = (o.q[0] - (o.ct * x[0] + o.st * x[2])).hypot(o.q[1] - x[1]);
                        errs.push(e);
                    }
                }
            }
            let scale = (median(&errs) * 0.849_321_8).max(0.05);
            for (idx, o) in obs_all.iter().enumerate() {
                if use_view[o.view] {
                    if let Some(x) = pts[o.pt] {
                        let u = (o.q[0] - (o.ct * x[0] + o.st * x[2])).hypot(o.q[1] - x[1]) / (4.685 * scale);
                        rob[idx] = if u < 1.0 { (1.0 - u * u).powi(2) } else { 0.0 };
                    }
                }
            }
        }
        pts
    };

    // Helper: joint 3×3 Schur-complement solve for `(c, X_j^(0))` on views where `use_view[v]`.
    let solve_schur = |use_view: &[bool], lam: f64| -> Option<(Vec<f64>, Vec<Option<[f64; 3]>>, f64)> {
        let mut rob = vec![1.0f64; obs_all.len()];
        let mut c = vec![0.0f64; dim];
        let mut pts = vec![None; n_pts];
        let mut last_eff_dof = 0.0;

        for it in 0..4 {
            let mut h_cc = vec![0.0f64; dim * dim];
            let mut g_c = vec![0.0f64; dim];
            let mut h_xx = vec![[[0.0f64; 3]; 3]; n_pts];
            let mut g_x = vec![[0.0f64; 3]; n_pts];
            let mut h_cx = vec![vec![[0.0f64; 3]; dim]; n_pts];
            let mut pt_cnt = vec![0usize; n_pts];

            for (idx, o) in obs_all.iter().enumerate() {
                if !use_view[o.view] || rob[idx] <= 0.0 {
                    continue;
                }
                let w = o.w * rob[idx];
                let (ct, st) = (o.ct, o.st);
                let (c2, cs, s2) = (w * ct * ct, w * ct * st, w * st * st);
                let j = o.pt;
                pt_cnt[j] += 1;
                h_xx[j][0][0] += c2;
                h_xx[j][0][2] += cs;
                h_xx[j][2][0] += cs;
                h_xx[j][2][2] += s2;
                h_xx[j][1][1] += w;
                g_x[j][0] += w * ct * o.q[0];
                g_x[j][1] += w * o.q[1];
                g_x[j][2] += w * st * o.q[0];

                let hcx = &mut h_cx[j];
                for i in 0..m {
                    let pi = o.phi[i];
                    if pi == 0.0 {
                        continue;
                    }
                    let (ix, iy, iz) = (i, m + i, 2 * m + i);
                    g_c[ix] += w * ct * pi * o.q[0];
                    g_c[iy] += w * pi * o.q[1];
                    g_c[iz] += w * st * pi * o.q[0];
                    hcx[ix][0] += c2 * pi;
                    hcx[ix][2] += cs * pi;
                    hcx[iy][1] += w * pi;
                    hcx[iz][0] += cs * pi;
                    hcx[iz][2] += s2 * pi;
                    for k in 0..m {
                        let pk = o.phi[k];
                        if pk == 0.0 {
                            continue;
                        }
                        let pp = pi * pk;
                        let (kx, ky, kz) = (k, m + k, 2 * m + k);
                        h_cc[ix * dim + kx] += c2 * pp;
                        h_cc[ix * dim + kz] += cs * pp;
                        h_cc[iz * dim + kx] += cs * pp;
                        h_cc[iz * dim + kz] += s2 * pp;
                        h_cc[iy * dim + ky] += w * pp;
                    }
                }
            }

            // Schur complement eliminating all 3D points X_j^(0).
            let mut s_data = h_cc;
            let mut s_rhs = g_c;
            let mut inv_h: Vec<Option<[[f64; 3]; 3]>> = vec![None; n_pts];
            for j in 0..n_pts {
                if pt_cnt[j] < 3 {
                    continue;
                }
                let mut h = h_xx[j];
                for d in 0..3 {
                    h[d][d] += 1e-6;
                }
                let Some(inv) = inv_3x3(h) else { continue };
                inv_h[j] = Some(inv);
                let gx = g_x[j];
                let inv_gx = [
                    inv[0][0] * gx[0] + inv[0][1] * gx[1] + inv[0][2] * gx[2],
                    inv[1][0] * gx[0] + inv[1][1] * gx[1] + inv[1][2] * gx[2],
                    inv[2][0] * gx[0] + inv[2][1] * gx[1] + inv[2][2] * gx[2],
                ];
                let hcx = &h_cx[j];
                for row in 0..dim {
                    let hr = hcx[row];
                    if hr[0] == 0.0 && hr[1] == 0.0 && hr[2] == 0.0 {
                        continue;
                    }
                    s_rhs[row] -= hr[0] * inv_gx[0] + hr[1] * inv_gx[1] + hr[2] * inv_gx[2];
                    let hr_inv = [
                        hr[0] * inv[0][0] + hr[1] * inv[1][0] + hr[2] * inv[2][0],
                        hr[0] * inv[0][1] + hr[1] * inv[1][1] + hr[2] * inv[2][1],
                        hr[0] * inv[0][2] + hr[1] * inv[1][2] + hr[2] * inv[2][2],
                    ];
                    for col in row..dim {
                        let hc = hcx[col];
                        if hc[0] == 0.0 && hc[1] == 0.0 && hc[2] == 0.0 {
                            continue;
                        }
                        let val = hr_inv[0] * hc[0] + hr_inv[1] * hc[1] + hr_inv[2] * hc[2];
                        s_data[row * dim + col] -= val;
                        if row != col {
                            s_data[col * dim + row] -= val;
                        }
                    }
                }
            }

            let mut s_tot = vec![0.0f64; dim * dim];
            for k in 0..dim * dim {
                s_tot[k] = s_data[k] + lam * r_base[k];
            }
            for i in 0..dim {
                s_tot[i * dim + i] += 1e-7;
            }
            let inv_s = invert_spd(&s_tot, dim)?;
            for i in 0..dim {
                let mut sum = 0.0;
                for j in 0..dim {
                    sum += inv_s[i * dim + j] * s_rhs[j];
                }
                c[i] = sum;
            }
            // Back-substitute every point's exact s = 0 position X_j^(0).
            for j in 0..n_pts {
                let Some(inv) = inv_h[j] else {
                    pts[j] = None;
                    continue;
                };
                let mut rhs = g_x[j];
                let hcx = &h_cx[j];
                for row in 0..dim {
                    let cr = c[row];
                    if cr != 0.0 {
                        rhs[0] -= hcx[row][0] * cr;
                        rhs[1] -= hcx[row][1] * cr;
                        rhs[2] -= hcx[row][2] * cr;
                    }
                }
                pts[j] = Some([
                    inv[0][0] * rhs[0] + inv[0][1] * rhs[1] + inv[0][2] * rhs[2],
                    inv[1][0] * rhs[0] + inv[1][1] * rhs[1] + inv[1][2] * rhs[2],
                    inv[2][0] * rhs[0] + inv[2][1] * rhs[1] + inv[2][2] * rhs[2],
                ]);
            }
            if it == 3 {
                last_eff_dof = (0..dim)
                    .map(|i| (0..dim).map(|j| inv_s[i * dim + j] * s_data[j * dim + i]).sum::<f64>())
                    .sum::<f64>();
                break;
            }
            let mut errs = Vec::new();
            for o in &obs_all {
                if use_view[o.view] {
                    if let Some(x) = pts[o.pt] {
                        let (mut dx, mut dy, mut dz) = (0.0, 0.0, 0.0);
                        for i in 0..m {
                            let p = o.phi[i];
                            dx += p * c[i];
                            dy += p * c[m + i];
                            dz += p * c[2 * m + i];
                        }
                        let e = (o.q[0] - (o.ct * (x[0] + dx) + o.st * (x[2] + dz)))
                            .hypot(o.q[1] - (x[1] + dy));
                        errs.push(e);
                    }
                }
            }
            let scale = (median(&errs) * 0.849_321_8).max(0.05);
            for (idx, o) in obs_all.iter().enumerate() {
                if use_view[o.view] {
                    if let Some(x) = pts[o.pt] {
                        let (mut dx, mut dy, mut dz) = (0.0, 0.0, 0.0);
                        for i in 0..m {
                            let p = o.phi[i];
                            dx += p * c[i];
                            dy += p * c[m + i];
                            dz += p * c[2 * m + i];
                        }
                        let u = (o.q[0] - (o.ct * (x[0] + dx) + o.st * (x[2] + dz)))
                            .hypot(o.q[1] - (x[1] + dy))
                            / (4.685 * scale);
                        rob[idx] = if u < 1.0 { (1.0 - u * u).powi(2) } else { 0.0 };
                    }
                }
            }
        }
        Some((c, pts, last_eff_dof))
    };

    // Precompute fold null models once.
    let mut null_folds = Vec::with_capacity(n_folds);
    let mut null_errs_all = Vec::new();
    for f in 0..n_folds {
        let use_v: Vec<bool> = (0..nv).map(|v| view_fold[v] != usize::MAX && view_fold[v] != f).collect();
        let pts_n = solve_null(&use_v);
        for o in &obs_all {
            if view_fold[o.view] == f {
                if let Some(x) = pts_n[o.pt] {
                    null_errs_all.push((o.q[0] - (o.ct * x[0] + o.st * x[2])).hypot(o.q[1] - x[1]));
                }
            }
        }
        null_folds.push(pts_n);
    }
    if null_errs_all.len() < 30 {
        return None;
    }
    // Robust Huber threshold (3 × null scale) prevents single gross outlier contours from dominating CV.
    let huber_delta = (median(&null_errs_all) * 0.849_321_8 * 3.5).max(0.5);
    let huber_sq = |e: f64| -> f64 {
        if e <= huber_delta {
            e * e
        } else {
            huber_delta * (2.0 * e - huber_delta)
        }
    };

    // 5-fold view-stratified CV over logarithmic regularization grid.
    let mut best: Option<(f64, f64, f64)> = None; // (cv_mse, null_mse, alpha)
    for &alpha in &[1e-3, 1e-2, 0.05, 0.25, 1.0, 4.0] {
        let lam = alpha * reg_unit;
        let mut cv_num = 0.0;
        let mut null_num = 0.0;
        let mut w_sum = 0.0;
        let mut view_gain: std::collections::BTreeMap<usize, (f64, f64)> = std::collections::BTreeMap::new();
        let mut ok_folds = 0usize;

        for f in 0..n_folds {
            let use_v: Vec<bool> = (0..nv).map(|v| view_fold[v] != usize::MAX && view_fold[v] != f).collect();
            let Some((c_f, pts_f, _)) = solve_schur(&use_v, lam) else {
                continue;
            };
            ok_folds += 1;
            let pts_n = &null_folds[f];
            for o in &obs_all {
                if view_fold[o.view] != f {
                    continue;
                }
                let (Some(xf), Some(xn)) = (pts_f[o.pt], pts_n[o.pt]) else {
                    continue;
                };
                let (mut dx, mut dy, mut dz) = (0.0, 0.0, 0.0);
                for i in 0..m {
                    let p = o.phi[i];
                    dx += p * c_f[i];
                    dy += p * c_f[m + i];
                    dz += p * c_f[2 * m + i];
                }
                let ef = (o.q[0] - (o.ct * (xf[0] + dx) + o.st * (xf[2] + dz)))
                    .hypot(o.q[1] - (xf[1] + dy));
                let en = (o.q[0] - (o.ct * xn[0] + o.st * xn[2])).hypot(o.q[1] - xn[1]);
                let qf = o.w * huber_sq(ef);
                let qn = o.w * huber_sq(en);
                cv_num += qf;
                null_num += qn;
                w_sum += o.w;
                let entry = view_gain.entry(o.view).or_insert((0.0, 0.0));
                entry.0 += qn - qf;
                entry.1 += o.w;
            }
        }
        if ok_folds < n_folds || w_sum <= 1e-12 || view_gain.len() < 6 {
            continue;
        }
        let cv_mse = cv_num / w_sum;
        let null_mse = null_num / w_sum;
        let gains: Vec<f64> = view_gain
            .values()
            .filter(|v| v.1 > 1e-12)
            .map(|v| v.0 / v.1)
            .collect();
        let nvg = gains.len() as f64;
        let mean_g = gains.iter().sum::<f64>() / nvg;
        let var_g = gains.iter().map(|x| (x - mean_g).powi(2)).sum::<f64>() / (nvg - 1.0).max(1.0);
        let se_g = (var_g / nvg).sqrt();
        if mean_g <= 2.0 * se_g {
            continue;
        }
        if best.as_ref().is_none_or(|b| cv_mse < b.0) {
            best = Some((cv_mse, null_mse, alpha));
        }
    }

    let (cv_mse, null_mse, best_alpha) = best?;
    let rmse_cv = cv_mse.sqrt();
    let rmse_null = null_mse.sqrt();
    if rmse_null <= 1e-6 || rmse_cv >= 0.94 * rmse_null {
        return None;
    }

    // Refit on ALL active views at the CV-selected regularization strength.
    let all_v: Vec<bool> = (0..nv).map(|v| view_fold[v] != usize::MAX).collect();
    let (c_final, _, eff_dof) = solve_schur(&all_v, best_alpha * reg_unit)?;
    let coeff: Vec<[f64; 3]> = (0..m).map(|i| [c_final[i], c_final[m + i], c_final[2 * m + i]]).collect();
    let field = Field {
        nx,
        ny,
        kt,
        coeff,
        dose_norm: dose_norm.to_vec(),
        loo_gain: (rmse_null - rmse_cv) / rmse_null,
        eff_dof,
    };
    let peak = peak_displacement(&field);
    if !peak.is_finite() || peak < 0.15 || peak > 30.0 {
        return None;
    }
    Some(field)
}
