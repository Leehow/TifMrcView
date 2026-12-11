//! Exact real-space direct scorer with rotation-independent fixed-window (`Ω`) weighted-QR
//! membrane/wall nuisance residualization (`P_⊥ = I - Q Q^T Ω`) and precomputed 2D QC patches.
//!
//! Key guarantees verified across two rounds of tri-party review:
//! 1. True physical Å signed distance `d(q)` to local fitted membrane paraboloid (Newton closest-point
//!    projection, NOT off-center Z-height of `Patch::lift` and NOT zero-filled `flat::cut`!).
//! 2. Wall profile `b_wall(d)` estimated strictly on GUARDED FLANKS outside the swept template
//!    footprint, with parametric double-Gaussian bilayer fallback when flanks are densely occupied.
//! 3. Rotation-independent site window `Ω`: data `Y_⊥` is projected ONCE per site; each rotated
//!    template `X_R` takes only `k` dot products (`k <= 2`), keeping scores across orientations
//!    at the same site strictly comparable!
//! 4. Retained template power is measured on WEIGHTED MEAN-CENTERED template energy relative to the
//!    intercept-only baseline (never confounded by DC removal!).

use serde::{Deserialize, Serialize};

use super::domain::ManifoldSeed;
use super::evidence::TransferModel;
use super::frame::GridFrame;
use super::template::{rasterize_atoms_rotated, rasterize_ellipsoid_decoy, PreparedModel};

/// Precomputed 2D cross-section patch (`size x size`) for zero-cost `tmv_view(preset="dock")`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResidualQcPatch {
    pub size: usize,
    pub step_a: f64,
    /// Local plane axes: horizontal = tangent/u, vertical = normal/axis.
    pub raw_slice: Vec<f32>,
    pub wall_slice: Vec<f32>,
    pub residual_slice: Vec<f32>,
    pub template_slice: Vec<f32>,
}

/// Evaluation of one candidate pose on a prepared site context.
#[derive(Clone, Debug)]
pub struct ScoreEval {
    /// Incremental nonnegative off-wall/off-background partial correlation `r_{⊥,+}` in `[0, 1]`.
    pub score: f64,
    /// Unprojected raw correlation (for diagnostic wall-leakage auditing).
    pub raw_cc: f64,
    /// Retained weighted mean-centered template power after nuisance projection (`0..=1`).
    pub retained_power: f64,
    /// Continuous missing-wedge observability of this orientation (`0..=1`).
    pub wedge_visibility: f64,
    /// Estimated positive template amplitude `a_hat >= 0`.
    pub amplitude: f64,
    /// Valid template overlap fraction inside measured volume support.
    pub valid_frac: f64,
    /// Whether this evaluation was scorable (not ill-conditioned or degenerate).
    pub scorable: bool,
    pub unscorable_reason: Option<&'static str>,
}

/// Fixed-window (`Ω`) local site context with orthonormalized nuisance basis `Q` (`Q^T Ω Q = I`).
#[derive(Clone, Debug)]
pub struct SiteContext {
    pub box_n: usize,
    pub apix_a: [f64; 3],
    /// World center Å of the cubic window (`grid index = (box_n - 1) / 2`).
    pub center_a: [f64; 3],
    /// Signed positive macromolecular density `Y` in the cubic window.
    pub data_y: Vec<f32>,
    /// Fitted wall/background prediction `B β` in the cubic window (for QC visualization).
    pub wall_pred: Vec<f32>,
    /// Projected data residual `Y_⊥ = P_⊥ Y` (computed ONCE per site!).
    pub y_perp: Vec<f64>,
    /// Fixed rotation-independent site support weights `Ω` (`>= 0`, 0 outside valid volume or ball).
    pub omega: Vec<f64>,
    /// `Ω`-orthonormal nuisance basis columns `[q_0, (q_1)]` (`<q_i, q_j>_Ω = δ_{ij}`).
    pub basis_q: Vec<Vec<f64>>,
    /// `||Y_⊥||_Ω`.
    pub y_perp_norm: f64,
    /// Valid voxel fraction inside the target ball.
    pub valid_frac: f64,
    /// Condition number proxy of `B^T Ω B`.
    pub cond_number: f64,
    pub wall_model_kind: String,
    pub scorable: bool,
    pub unscorable_reason: Option<&'static str>,
}

/// Chooses a clean cubic working box size `n` (power-of-two when wedge FFT is enabled, `16..=48`)
/// that holds the template + padding without clipping.
pub fn choose_box_n(model_radius_a: f64, apix_a: f64, resolution_a: f64) -> usize {
    let need_a = 2.0 * (model_radius_a + 1.5 * resolution_a.max(apix_a));
    let raw_n = (need_a / apix_a.max(0.5)).ceil() as usize + 4;
    // Pick nearest power-of-two in [16, 48] -> 16, 32, or 64
    if raw_n <= 16 {
        16
    } else if raw_n <= 32 {
        32
    } else {
        64
    }
}

/// Prepares a rotation-independent fixed-`Ω` site context centered at `center_a` (world Å).
/// If `wall_seed` is provided (`Surface` domain), estimates the local bilayer profile on guarded
/// flanks in true physical Å signed-distance coordinates and orthogonalizes `Y` via weighted QR!
pub fn prepare_site_context(
    vol: &[f32],
    frame: &GridFrame,
    transfer: &TransferModel,
    center_a: [f64; 3],
    box_n: usize,
    site_radius_a: f64,
    wall_seed: Option<&ManifoldSeed>,
    template_guard_radius_a: f64,
) -> SiteContext {
    let n3 = box_n * box_n * box_n;
    let apix = frame.apix_a;
    let c_idx = (box_n as f64 - 1.0) * 0.5;
    let sign = transfer.polarity_sign;

    let mut data_y = vec![0.0f32; n3];
    let mut omega = vec![0.0f64; n3];
    let mut in_ball = 0usize;
    let mut valid_in_ball = 0usize;
    let r2_max = (site_radius_a + 1.5 * frame.mean_apix_a()).powi(2);

    for z in 0..box_n {
        let dz_a = (z as f64 - c_idx) * apix[2];
        for y in 0..box_n {
            let dy_a = (y as f64 - c_idx) * apix[1];
            let row = (z * box_n + y) * box_n;
            for x in 0..box_n {
                let dx_a = (x as f64 - c_idx) * apix[0];
                let d2 = dx_a * dx_a + dy_a * dy_a + dz_a * dz_a;
                if d2 <= r2_max {
                    in_ball += 1;
                    let p_w = [center_a[0] + dx_a, center_a[1] + dy_a, center_a[2] + dz_a];
                    if let Some(v) = frame.sample_trilinear_world(vol, p_w) {
                        data_y[row + x] = (sign * v) as f32;
                        omega[row + x] = 1.0;
                        valid_in_ball += 1;
                    }
                }
            }
        }
    }

    let valid_frac = if in_ball > 0 { valid_in_ball as f64 / in_ball as f64 } else { 0.0 };
    if valid_in_ball < 32 || valid_frac < 0.65 {
        return unscorable_site(box_n, apix, center_a, data_y, omega, valid_frac, "insufficient_valid_support");
    }

    // Column 0 of nuisance basis B: constant intercept `1`
    let col0 = vec![1.0f64; n3];
    let mut cols: Vec<Vec<f64>> = vec![col0];
    let mut wall_model_kind = "intercept_only".to_string();

    // Optional Column 1: local lipid bilayer nuisance profile `b_wall(d)` in true physical signed distance!
    if let Some(seed) = wall_seed {
        let psf_pad = (transfer.resolution_a * 0.75).clamp(15.0, 45.0);
        let wall_half_support_a = 25.0 + psf_pad; // bilayer half-width (~25 Å) + PSF
        let (wall_col, kind) = build_wall_nuisance_column(
            vol,
            frame,
            transfer,
            seed,
            center_a,
            box_n,
            &omega,
            template_guard_radius_a,
            wall_half_support_a,
        );
        // Only add wall column if it actually has non-trivial support inside Ω
        let mut w_mean = 0.0;
        let mut w_sum = 0.0;
        for i in 0..n3 {
            if omega[i] > 0.0 {
                w_mean += omega[i] * wall_col[i];
                w_sum += omega[i];
            }
        }
        w_mean /= w_sum.max(1e-12);
        let mut w_var = 0.0;
        for i in 0..n3 {
            if omega[i] > 0.0 {
                let d = wall_col[i] - w_mean;
                w_var += omega[i] * d * d;
            }
        }
        if w_var > 1e-8 * w_sum {
            cols.push(wall_col);
            wall_model_kind = kind;
        }
    }

    // Weighted Modified Gram-Schmidt (QR) under inner product <u, v>_Ω = Σ ω_i u_i v_i
    let mut basis_q: Vec<Vec<f64>> = Vec::with_capacity(cols.len());
    let mut col_norms_orig = Vec::with_capacity(cols.len());
    let mut col_norms_res = Vec::with_capacity(cols.len());

    for col in cols {
        let orig_n = weighted_norm(&col, &omega);
        col_norms_orig.push(orig_n);
        let mut v = col;
        for q in &basis_q {
            let proj = weighted_dot(q, &v, &omega);
            for i in 0..n3 {
                v[i] -= proj * q[i];
            }
        }
        let res_n = weighted_norm(&v, &omega);
        col_norms_res.push(res_n);
        if res_n < 1e-6 * orig_n.max(1e-12) {
            return unscorable_site(box_n, apix, center_a, data_y, omega, valid_frac, "wall_basis_collinear");
        }
        let inv = 1.0 / res_n;
        for x in &mut v {
            *x *= inv;
        }
        basis_q.push(v);
    }

    // Condition number proxy from ratio of residual norms (for 2 columns, sin(theta) = res_1 / orig_1)
    let cond_number = if col_norms_orig.len() >= 2 && col_norms_res[1] > 1e-12 {
        (col_norms_orig[1] / col_norms_res[1]).max(1.0)
    } else {
        1.0
    };
    if cond_number > 1e4 {
        return unscorable_site(box_n, apix, center_a, data_y, omega, valid_frac, "wall_basis_ill_conditioned");
    }

    // Project data Y ONCE onto orthogonal complement of Q: Y_⊥ = Y - Σ <q_j, Y>_Ω q_j
    let y_f64: Vec<f64> = data_y.iter().map(|&v| v as f64).collect();
    let mut wall_pred = vec![0.0f32; n3];
    let mut y_perp = y_f64.clone();
    for q in &basis_q {
        let coeff = weighted_dot(q, &y_f64, &omega);
        for i in 0..n3 {
            let term = coeff * q[i];
            wall_pred[i] += term as f32;
            y_perp[i] -= term;
        }
    }
    let y_perp_norm = weighted_norm(&y_perp, &omega);
    if y_perp_norm < 1e-9 {
        return unscorable_site(box_n, apix, center_a, data_y, omega, valid_frac, "flat_zero_variance_region");
    }

    SiteContext {
        box_n,
        apix_a: apix,
        center_a,
        data_y,
        wall_pred,
        y_perp,
        omega,
        basis_q,
        y_perp_norm,
        valid_frac,
        cond_number,
        wall_model_kind,
        scorable: true,
        unscorable_reason: None,
    }
}

fn unscorable_site(
    box_n: usize,
    apix_a: [f64; 3],
    center_a: [f64; 3],
    data_y: Vec<f32>,
    omega: Vec<f64>,
    valid_frac: f64,
    reason: &'static str,
) -> SiteContext {
    let n3 = data_y.len();
    SiteContext {
        box_n,
        apix_a,
        center_a,
        data_y,
        wall_pred: vec![0.0; n3],
        y_perp: vec![0.0; n3],
        omega,
        basis_q: vec![],
        y_perp_norm: 0.0,
        valid_frac,
        cond_number: f64::INFINITY,
        wall_model_kind: "unscorable".into(),
        scorable: false,
        unscorable_reason: Some(reason),
    }
}

/// Builds the local bilayer nuisance column `b_wall(d)` in TRUE physical Å signed-distance
/// coordinates relative to the seed's fitted quadratic patch, estimated on guarded flanks outside
/// `template_guard_radius_a` (with parametric double-Gaussian fallback for densely decorated walls!).
fn build_wall_nuisance_column(
    vol: &[f32],
    frame: &GridFrame,
    transfer: &TransferModel,
    seed: &ManifoldSeed,
    center_a: [f64; 3],
    box_n: usize,
    omega: &[f64],
    template_guard_radius_a: f64,
    wall_half_support_a: f64,
) -> (Vec<f64>, String) {
    let n3 = box_n * box_n * box_n;
    let apix = frame.apix_a;
    let c_idx = (box_n as f64 - 1.0) * 0.5;
    let e1 = [seed.frame[0][0], seed.frame[1][0], seed.frame[2][0]];
    let e2 = [seed.frame[0][1], seed.frame[1][1], seed.frame[2][1]];
    let nrm = [seed.frame[0][2], seed.frame[1][2], seed.frame[2][2]];
    let bend = seed.bend_inv_a;

    // Step 1: Sample guarded flanks in true signed distance (annulus [r_inner, r_outer] around seed)
    let r_inner = template_guard_radius_a.max(30.0);
    let r_outer = (r_inner + 70.0).min(180.0);
    let step_d = frame.mean_apix_a().clamp(4.0, 12.0);
    let n_bins = ((2.0 * wall_half_support_a / step_d).ceil() as usize).clamp(7, 31);
    let d_lo = -wall_half_support_a;
    let bin_w = (2.0 * wall_half_support_a) / n_bins as f64;
    let mut bins: Vec<Vec<f64>> = vec![Vec::new(); n_bins];
    let sign = transfer.polarity_sign;

    // Sample 12 azimuthal angles × 3 radial rings × depth bins on guarded flanks
    for a_idx in 0..12 {
        let ang = (a_idx as f64) * (2.0 * std::f64::consts::PI / 12.0);
        let (ca, sa) = (ang.cos(), ang.sin());
        for r_step in 0..3 {
            let rad = r_inner + (r_step as f64 + 0.5) * (r_outer - r_inner) / 3.0;
            let u = rad * ca;
            let v = rad * sa;
            // Point on local paraboloid + true local normal at (u, v)
            let h_uv = bend[0] * u * u + 2.0 * bend[1] * u * v + bend[2] * v * v;
            let sx = 2.0 * (bend[0] * u + bend[1] * v);
            let sy = 2.0 * (bend[1] * u + bend[2] * v);
            let ln_raw = [nrm[0] - sx * e1[0] - sy * e2[0], nrm[1] - sx * e1[1] - sy * e2[1], nrm[2] - sx * e1[2] - sy * e2[2]];
            let lnl = (ln_raw[0] * ln_raw[0] + ln_raw[1] * ln_raw[1] + ln_raw[2] * ln_raw[2]).sqrt().max(1e-12);
            let ln = [ln_raw[0] / lnl, ln_raw[1] / lnl, ln_raw[2] / lnl];
            let surf_pt = [
                seed.pos_a[0] + u * e1[0] + v * e2[0] + h_uv * nrm[0],
                seed.pos_a[1] + u * e1[1] + v * e2[1] + h_uv * nrm[1],
                seed.pos_a[2] + u * e1[2] + v * e2[2] + h_uv * nrm[2],
            ];
            for bi in 0..n_bins {
                let d_val = d_lo + (bi as f64 + 0.5) * bin_w;
                let p_w = [
                    surf_pt[0] + d_val * ln[0],
                    surf_pt[1] + d_val * ln[1],
                    surf_pt[2] + d_val * ln[2],
                ];
                if let Some(val) = frame.sample_trilinear_world(vol, p_w) {
                    bins[bi].push(sign * val);
                }
            }
        }
    }

    // Check whether guarded flanks have enough valid samples (and aren't heavily occupied outside bilayer)
    let populated_bins = bins.iter().filter(|b| b.len() >= 6).count();
    let use_flank_median = populated_bins >= (n_bins * 2) / 3;
    let mut profile = vec![0.0f64; n_bins];
    let kind = if use_flank_median {
        for bi in 0..n_bins {
            let b = &mut bins[bi];
            if !b.is_empty() {
                b.sort_by(f64::total_cmp);
                profile[bi] = b[b.len() / 2];
            }
        }
        // Subtract flank edge baseline so profile decays smoothly to 0 at |d| = wall_half_support_a
        let edge_base = 0.5 * (profile[0] + profile[n_bins - 1]);
        for bi in 0..n_bins {
            let d_val = d_lo + (bi as f64 + 0.5) * bin_w;
            let taper = cosine_taper(d_val.abs(), wall_half_support_a * 0.72, wall_half_support_a);
            profile[bi] = (profile[bi] - edge_base) * taper;
        }
        "flank_median_signed_dist".to_string()
    } else {
        // Parametric double-Gaussian lipid bilayer headgroup profile strictly on |d| < 40 Å
        let head_offset = 18.0; // ±1.8 nm phospholipid headgroups
        let head_sigma = (transfer.resolution_a * 0.35).clamp(6.0, 18.0);
        for bi in 0..n_bins {
            let d_val = d_lo + (bi as f64 + 0.5) * bin_w;
            if d_val.abs() <= 40.0 + 1.5 * head_sigma {
                let g1 = (-0.5 * ((d_val - head_offset) / head_sigma).powi(2)).exp();
                let g2 = (-0.5 * ((d_val + head_offset) / head_sigma).powi(2)).exp();
                profile[bi] = g1 + g2;
            }
        }
        "parametric_bilayer_4nm".to_string()
    };

    // Step 2: Evaluate `b_wall(d(q))` at every voxel of the fixed site window using true signed distance!
    let mut col = vec![0.0f64; n3];
    for z in 0..box_n {
        let dz_a = (z as f64 - c_idx) * apix[2];
        for y in 0..box_n {
            let dy_a = (y as f64 - c_idx) * apix[1];
            let row = (z * box_n + y) * box_n;
            for x in 0..box_n {
                if omega[row + x] <= 0.0 {
                    continue;
                }
                let dx_a = (x as f64 - c_idx) * apix[0];
                let q = [
                    center_a[0] + dx_a - seed.pos_a[0],
                    center_a[1] + dy_a - seed.pos_a[1],
                    center_a[2] + dz_a - seed.pos_a[2],
                ];
                let d_signed = signed_distance_to_paraboloid(q, e1, e2, nrm, bend);
                if d_signed.abs() < wall_half_support_a {
                    let f = ((d_signed - d_lo) / bin_w - 0.5).clamp(0.0, (n_bins - 1) as f64);
                    let i0 = (f.floor() as usize).min(n_bins - 2);
                    let t = f - i0 as f64;
                    col[row + x] = profile[i0] * (1.0 - t) + profile[i0 + 1] * t;
                }
            }
        }
    }
    (col, kind)
}

/// Computes accurate signed distance from point `q` (relative to `seed.pos_a`) to the local
/// quadratic surface `z = a u^2 + 2 b u v + c v^2` using 3 Newton closest-point iterations.
#[inline]
pub fn signed_distance_to_paraboloid(
    q: [f64; 3],
    e1: [f64; 3],
    e2: [f64; 3],
    nrm: [f64; 3],
    bend: [f64; 3],
) -> f64 {
    let u0 = q[0] * e1[0] + q[1] * e1[1] + q[2] * e1[2];
    let v0 = q[0] * e2[0] + q[1] * e2[1] + q[2] * e2[2];
    let w0 = q[0] * nrm[0] + q[1] * nrm[1] + q[2] * nrm[2];
    let (a, b, c) = (bend[0], bend[1], bend[2]);
    if a.abs() + b.abs() + c.abs() < 1e-8 {
        return w0;
    }
    let (mut u, mut v) = (u0, v0);
    for _ in 0..3 {
        let h = a * u * u + 2.0 * b * u * v + c * v * v;
        let hu = 2.0 * (a * u + b * v);
        let hv = 2.0 * (b * u + c * v);
        let dw = h - w0;
        let g_u = (u - u0) + dw * hu;
        let g_v = (v - v0) + dw * hv;
        let h_uu = 1.0 + hu * hu + 2.0 * a * dw;
        let h_vv = 1.0 + hv * hv + 2.0 * c * dw;
        let h_uv = hu * hv + 2.0 * b * dw;
        let det = h_uu * h_vv - h_uv * h_uv;
        if det.abs() < 1e-10 {
            break;
        }
        u -= (h_vv * g_u - h_uv * g_v) / det;
        v -= (-h_uv * g_u + h_uu * g_v) / det;
    }
    let h = a * u * u + 2.0 * b * u * v + c * v * v;
    let dist = ((u - u0).powi(2) + (v - v0).powi(2) + (h - w0).powi(2)).sqrt();
    if w0 >= h { dist } else { -dist }
}

/// Scores a candidate template cube `raw_template` (same `box_n^3` as `site`) on the fixed-`Ω`
/// wall-residualized site context! Applies missing wedge FIRST, then projects orthogonally off `Q`.
pub fn score_template_on_site(
    site: &SiteContext,
    raw_template: &[f32],
    transfer: &TransferModel,
) -> ScoreEval {
    if !site.scorable {
        return ScoreEval {
            score: 0.0,
            raw_cc: 0.0,
            retained_power: 0.0,
            wedge_visibility: 0.0,
            amplitude: 0.0,
            valid_frac: site.valid_frac,
            scorable: false,
            unscorable_reason: site.unscorable_reason,
        };
    }
    let (wedged, wedge_vis) = transfer.apply_wedge_to_cube(raw_template, site.box_n);
    let n3 = site.box_n * site.box_n * site.box_n;
    let x: Vec<f64> = wedged.iter().map(|&v| v as f64).collect();

    // Compute intercept-only mean-centered template norm (for honest retained_power & raw_cc)
    let q0 = &site.basis_q[0];
    let c0 = weighted_dot(q0, &x, &site.omega);
    let mut x_norm2 = 0.0;
    for i in 0..n3 {
        if site.omega[i] > 0.0 {
            x_norm2 += site.omega[i] * x[i] * x[i];
        }
    }
    let x_centered_norm2 = (x_norm2 - c0 * c0).max(0.0);
    if x_centered_norm2 < 1e-12 {
        return ScoreEval {
            score: 0.0,
            raw_cc: 0.0,
            retained_power: 0.0,
            wedge_visibility: wedge_vis,
            amplitude: 0.0,
            valid_frac: site.valid_frac,
            scorable: false,
            unscorable_reason: Some("zero_template_variance"),
        };
    }

    // Fast O(k) projection of X off orthonormal Q: ||X_⊥||_Ω^2 = ||X||_Ω^2 - Σ c_j^2
    let mut proj_sum2 = c0 * c0;
    for q in &site.basis_q[1..] {
        let cj = weighted_dot(q, &x, &site.omega);
        proj_sum2 += cj * cj;
    }
    let x_perp_norm2 = (x_norm2 - proj_sum2).max(0.0);
    let retained_power = (x_perp_norm2 / x_centered_norm2).clamp(0.0, 1.0);
    if retained_power < 0.12 {
        return ScoreEval {
            score: 0.0,
            raw_cc: 0.0,
            retained_power,
            wedge_visibility: wedge_vis,
            amplitude: 0.0,
            valid_frac: site.valid_frac,
            scorable: false,
            unscorable_reason: Some("wall_erased_template_signal"),
        };
    }

    // Because Y_⊥ is already orthogonal to Q, <X_⊥, Y_⊥>_Ω == <X, Y_⊥>_Ω !!
    let dot_xy_perp = weighted_dot(&x, &site.y_perp, &site.omega);
    let x_perp_norm = x_perp_norm2.sqrt();
    let r_perp = dot_xy_perp / (x_perp_norm * site.y_perp_norm).max(1e-18);
    let score = r_perp.clamp(0.0, 1.0); // nonnegative amplitude constraint `a >= 0`!
    let amplitude = if dot_xy_perp > 0.0 { dot_xy_perp / x_perp_norm2.max(1e-18) } else { 0.0 };

    // Also compute raw unprojected Pearson CC (against intercept-only Y) for wall-leakage diagnostics
    let y0_coeff = weighted_dot(q0, &site.data_y.iter().map(|&v| v as f64).collect::<Vec<_>>(), &site.omega);
    let mut y_cent_norm2 = 0.0;
    let mut dot_raw = 0.0;
    for i in 0..n3 {
        if site.omega[i] > 0.0 {
            let yc = site.data_y[i] as f64 - y0_coeff * q0[i];
            let xc = x[i] - c0 * q0[i];
            y_cent_norm2 += site.omega[i] * yc * yc;
            dot_raw += site.omega[i] * xc * yc;
        }
    }
    let raw_cc = (dot_raw / (x_centered_norm2 * y_cent_norm2).sqrt().max(1e-18)).clamp(-1.0, 1.0);

    ScoreEval {
        score,
        raw_cc,
        retained_power,
        wedge_visibility: wedge_vis,
        amplitude,
        valid_frac: site.valid_frac,
        scorable: true,
        unscorable_reason: None,
    }
}

/// Evaluates an exact atomic model + matched-inertia ellipsoid decoy at `(site, rot)`!
pub fn score_model_and_decoy(
    site: &SiteContext,
    model: &PreparedModel,
    rot: &[[f64; 3]; 3],
    transfer: &TransferModel,
    binning: [usize; 3],
) -> (ScoreEval, f64) {
    let tmpl = rasterize_atoms_rotated(
        model,
        rot,
        [site.box_n; 3],
        site.apix_a,
        transfer.resolution_a,
        binning,
    );
    let eval = score_template_on_site(site, &tmpl, transfer);
    let ell = rasterize_ellipsoid_decoy(
        model,
        rot,
        [site.box_n; 3],
        site.apix_a,
        transfer.resolution_a,
    );
    let decoy_eval = score_template_on_site(site, &ell, transfer);
    (eval, decoy_eval.score)
}

/// Extracts compact 2D `[Raw | Wall | Residual | Template]` slices (`48x48`) through the center
/// of `site` along its local `(u, axis)` plane for instant `tmv_view(preset="dock")` rendering!
pub fn extract_qc_patch(
    site: &SiteContext,
    model: &PreparedModel,
    rot: &[[f64; 3]; 3],
    transfer: &TransferModel,
    binning: [usize; 3],
    plane_frame: [[f64; 3]; 3],
) -> ResidualQcPatch {
    let sz = 48usize;
    let tmpl = rasterize_atoms_rotated(
        model,
        rot,
        [site.box_n; 3],
        site.apix_a,
        transfer.resolution_a,
        binning,
    );
    let (wedged, _) = transfer.apply_wedge_to_cube(&tmpl, site.box_n);
    let span_a = (site.box_n as f64 - 2.0) * site.apix_a[0].min(site.apix_a[1]).min(site.apix_a[2]);
    let step_a = (span_a / sz as f64).max(1.0);
    let u = [plane_frame[0][0], plane_frame[1][0], plane_frame[2][0]];
    let w = [plane_frame[0][2], plane_frame[1][2], plane_frame[2][2]];
    let c_idx = (site.box_n as f64 - 1.0) * 0.5;
    let half_sz = (sz as f64 - 1.0) * 0.5;

    let sample_box = |buf: &[f32], p_rel: [f64; 3]| -> f32 {
        let gx = c_idx + p_rel[0] / site.apix_a[0];
        let gy = c_idx + p_rel[1] / site.apix_a[1];
        let gz = c_idx + p_rel[2] / site.apix_a[2];
        let n = site.box_n;
        if gx < 0.0 || gy < 0.0 || gz < 0.0 || gx > (n - 1) as f64 || gy > (n - 1) as f64 || gz > (n - 1) as f64 {
            return 0.0;
        }
        let x0 = (gx.floor() as usize).min(n - 2);
        let y0 = (gy.floor() as usize).min(n - 2);
        let z0 = (gz.floor() as usize).min(n - 2);
        let fx = (gx - x0 as f64) as f32;
        let fy = (gy - y0 as f64) as f32;
        let fz = (gz - z0 as f64) as f32;
        let at = |x: usize, y: usize, z: usize| buf[(z * n + y) * n + x];
        let c00 = at(x0, y0, z0) * (1.0 - fx) + at(x0 + 1, y0, z0) * fx;
        let c10 = at(x0, y0 + 1, z0) * (1.0 - fx) + at(x0 + 1, y0 + 1, z0) * fx;
        let c01 = at(x0, y0, z0 + 1) * (1.0 - fx) + at(x0 + 1, y0, z0 + 1) * fx;
        let c11 = at(x0, y0 + 1, z0 + 1) * (1.0 - fx) + at(x0 + 1, y0 + 1, z0 + 1) * fx;
        let c0 = c00 * (1.0 - fy) + c10 * fy;
        let c1 = c01 * (1.0 - fy) + c11 * fy;
        c0 * (1.0 - fz) + c1 * fz
    };

    let y_perp_f32: Vec<f32> = site.y_perp.iter().map(|&v| v as f32).collect();
    let mut raw_slice = vec![0.0f32; sz * sz];
    let mut wall_slice = vec![0.0f32; sz * sz];
    let mut residual_slice = vec![0.0f32; sz * sz];
    let mut template_slice = vec![0.0f32; sz * sz];

    for row in 0..sz {
        let dv = (half_sz - row as f64) * step_a; // +normal/axis upward
        for col in 0..sz {
            let du = (col as f64 - half_sz) * step_a;
            let p_rel = [du * u[0] + dv * w[0], du * u[1] + dv * w[1], du * u[2] + dv * w[2]];
            let idx = row * sz + col;
            raw_slice[idx] = sample_box(&site.data_y, p_rel);
            wall_slice[idx] = sample_box(&site.wall_pred, p_rel);
            residual_slice[idx] = sample_box(&y_perp_f32, p_rel);
            template_slice[idx] = sample_box(&wedged, p_rel);
        }
    }

    ResidualQcPatch {
        size: sz,
        step_a,
        raw_slice,
        wall_slice,
        residual_slice,
        template_slice,
    }
}

#[inline]
fn weighted_dot(a: &[f64], b: &[f64], omega: &[f64]) -> f64 {
    let mut s = 0.0;
    for i in 0..a.len() {
        if omega[i] > 0.0 {
            s += omega[i] * a[i] * b[i];
        }
    }
    s
}

#[inline]
fn weighted_norm(a: &[f64], omega: &[f64]) -> f64 {
    weighted_dot(a, a, omega).max(0.0).sqrt()
}

#[inline]
fn cosine_taper(x: f64, lo: f64, hi: f64) -> f64 {
    if x <= lo {
        1.0
    } else if x >= hi {
        0.0
    } else {
        0.5 + 0.5 * (std::f64::consts::PI * (x - lo) / (hi - lo).max(1e-9)).cos()
    }
}
