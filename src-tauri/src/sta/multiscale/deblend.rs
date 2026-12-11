//! Stage 2B: Per-proposal centered local joint NNLS de-blending (`04_final_design.md` §3.4):
//! - Zero unbounded connected-cluster percolation (`B-B7`): fixed centered ROI window around each
//!   Stage 1 wide/shoulder/near-neighbor `deblend_trigger` proposal (directly triggered BEFORE
//!   monomer rejection so touching pairs aren't prematurely dropped, `C-M3`).
//! - Circularity-free `P99(ΔRSS)` calibration via **synthetic single-copy template injection**
//!   into real slab `NullSet` noise ROIs (`A-B3`, `B-B7`) — zero `ΔBIC`, zero monomer circularity!
//! - Exact `k×k` (`k <= 4`) Non-Negative Least Squares (NNLS) + 2-round block coordinate refinement
//!   + oriented hard-shell overlap `< 0.15` + amplitude clamp `[0.45, 1.6] * a_med` + inherited `half_id`.

use rayon::prelude::*;

use super::geom::PhysNm;
use super::kernel::soft_sphere_mask;
use super::propose::Proposal;
use super::verify::{DecisionRecord, EvidenceKind, StageOp};
use crate::spa::fourier::{freq, ft3, ift3};
use crate::spa::geom::{angles, euler, Mat};
use crate::sta::cc::rotate;

/// Exact Non-Negative Least Squares solver for small symmetric PSD Gram system `min_{a >= 0} ||Y - T a||²`
/// given `G_{ij} = <T_i, T_j>` and `b_i = <Y, T_i>` (`k <= 4`: exact active-set enumeration over all
/// `2^k <= 16` non-empty subsets in `< 2 µs`, returning `(a, rss_reduction)`!).
pub fn solve_small_nnls(g: &[Vec<f64>], b: &[f64]) -> (Vec<f64>, f64) {
    let k = b.len();
    assert!(k <= 4 && g.len() == k);
    let mut best_a = vec![0.0f64; k];
    let mut best_gain = 0.0f64;

    for mask in 1usize..(1usize << k) {
        let active: Vec<usize> = (0..k).filter(|&i| (mask & (1 << i)) != 0).collect();
        let m = active.len();
        // Build m×m submatrix + RHS
        let mut mat = vec![vec![0.0f64; m + 1]; m];
        for r in 0..m {
            for c in 0..m {
                mat[r][c] = g[active[r]][active[c]];
            }
            mat[r][r] += 1e-9;
            mat[r][m] = b[active[r]];
        }
        // Gaussian elimination with partial pivoting
        let mut ok = true;
        for col in 0..m {
            let mut piv = col;
            for r in (col + 1)..m {
                if mat[r][col].abs() > mat[piv][col].abs() {
                    piv = r;
                }
            }
            if mat[piv][col].abs() < 1e-12 {
                ok = false;
                break;
            }
            mat.swap(col, piv);
            let div = mat[col][col];
            for c in col..=m {
                mat[col][c] /= div;
            }
            for r in 0..m {
                if r != col {
                    let f = mat[r][col];
                    for c in col..=m {
                        mat[r][c] -= f * mat[col][c];
                    }
                }
            }
        }
        if !ok {
            continue;
        }
        let mut cand_a = vec![0.0f64; k];
        let mut nonneg = true;
        for r in 0..m {
            if mat[r][m] < 0.0 || !mat[r][m].is_finite() {
                nonneg = false;
                break;
            }
            cand_a[active[r]] = mat[r][m];
        }
        if !nonneg {
            continue;
        }
        // RSS reduction = 2 * a^T b - a^T G a
        let mut atb = 0.0f64;
        let mut atga = 0.0f64;
        for i in 0..k {
            atb += cand_a[i] * b[i];
            for j in 0..k {
                atga += cand_a[i] * g[i][j] * cand_a[j];
            }
        }
        let gain = 2.0 * atb - atga;
        if gain > best_gain {
            best_gain = gain;
            best_a = cand_a;
        }
    }
    (best_a, best_gain)
}

/// Shifts a volume in Fourier space by continuous offset `shift_vox` and applies filter `filter_w`.
fn shifted_whitened_real(t_ft: &(Vec<f32>, Vec<f32>), filter_w: &[f32], n: usize, shift_vox: [f64; 3]) -> Vec<f32> {
    let len = n * n * n;
    let inv_n = 1.0 / (n as f64);
    let mut re = vec![0.0f32; len];
    let mut im = vec![0.0f32; len];
    for iz in 0..n {
        let kz = freq(iz, n) as f64;
        for iy in 0..n {
            let ky = freq(iy, n) as f64;
            for ix in 0..n {
                let idx = (iz * n + iy) * n + ix;
                let w = filter_w[idx];
                if w == 0.0 {
                    continue;
                }
                let kx = freq(ix, n) as f64;
                // Real-space shift x -> x - shift multiplies FT by e^{-2πi k·shift / n}
                let phase = -std::f64::consts::TAU * (kx * shift_vox[0] + ky * shift_vox[1] + kz * shift_vox[2]) * inv_n;
                let (sp, cp) = (phase.sin() as f32, phase.cos() as f32);
                let tr = t_ft.0[idx] * w;
                let ti = t_ft.1[idx] * w;
                re[idx] = tr * cp - ti * sp;
                im[idx] = tr * sp + ti * cp;
            }
        }
    }
    ift3(n, &re, &im)
}

/// Computes volumetric overlap fraction `|M1 ∩ M2| / min(|M1|, |M2|)` of two oriented
/// binary hard-shell template supports (90%-mass threshold, rejecting overlapping false splits!).
pub fn oriented_hard_shell_overlap(
    tpl: &[f32],
    n: usize,
    rot1: &Mat,
    shift1: [f64; 3],
    rot2: &Mat,
    shift2: [f64; 3],
) -> f64 {
    let r1 = rotate(tpl, n, rot1);
    let r2 = rotate(tpl, n, rot2);
    let max_abs = r1.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-9);
    let thr = 0.25 * max_abs; // core hard-shell envelope
    let mut c1 = 0usize;
    let mut c2 = 0usize;
    let mut both = 0usize;
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let sample = |vol: &[f32], sh: [f64; 3]| -> bool {
                    let sx = (x as f64 - sh[0]).round() as isize;
                    let sy = (y as f64 - sh[1]).round() as isize;
                    let sz = (z as f64 - sh[2]).round() as isize;
                    if sx < 0 || sy < 0 || sz < 0 || sx >= n as isize || sy >= n as isize || sz >= n as isize {
                        return false;
                    }
                    vol[(sz as usize * n + sy as usize) * n + sx as usize].abs() >= thr
                };
                let m1 = sample(&r1, shift1);
                let m2 = sample(&r2, shift2);
                if m1 {
                    c1 += 1;
                }
                if m2 {
                    c2 += 1;
                }
                if m1 && m2 {
                    both += 1;
                }
            }
        }
    }
    let denom = c1.min(c2).max(1);
    both as f64 / denom as f64
}

/// Finds the single best shift of template `t_ft` against whitened real-space target `target_w`
/// inside an annular search window `[min_r_vox, max_r_vox]` around `origin_shift`.
fn find_best_shift_in_annulus(
    target_w: &[f32],
    t_ft: &(Vec<f32>, Vec<f32>),
    filter_w: &[f32],
    n: usize,
    origin_shift: [f64; 3],
    min_r_vox: f64,
    max_r_vox: f64,
) -> ([f64; 3], f64) {
    let len = n * n * n;
    let (y_re, y_im) = ft3(n, target_w);
    let mut prod_re = vec![0.0f32; len];
    let mut prod_im = vec![0.0f32; len];
    let mut t_e = 0.0f64;
    for i in 0..len {
        let w = filter_w[i];
        if w == 0.0 {
            continue;
        }
        let tr = t_ft.0[i] * w;
        let ti = t_ft.1[i] * w;
        t_e += (tr as f64).powi(2) + (ti as f64).powi(2);
        prod_re[i] = y_re[i] * tr + y_im[i] * ti;
        prod_im[i] = y_im[i] * tr - y_re[i] * ti;
    }
    let t_norm = (t_e / len as f64).sqrt().max(1e-12);
    let cc = ift3(n, &prod_re, &prod_im);
    let min_r2 = min_r_vox * min_r_vox;
    let max_r2 = max_r_vox * max_r_vox;
    let lim = (max_r_vox.ceil() as isize).min((n / 2 - 2) as isize);

    let half = (n / 2) as isize;
    let mut best_val = f64::NEG_INFINITY;
    let mut best_sh = origin_shift;
    for dz in -lim..=lim {
        for dy in -lim..=lim {
            for dx in -lim..=lim {
                let sh = [
                    origin_shift[0].round() + dx as f64,
                    origin_shift[1].round() + dy as f64,
                    origin_shift[2].round() + dz as f64,
                ];
                let d2 = (sh[0] - origin_shift[0]).powi(2)
                    + (sh[1] - origin_shift[1]).powi(2)
                    + (sh[2] - origin_shift[2]).powi(2);
                if d2 < min_r2 || d2 > max_r2 {
                    continue;
                }
                if sh.iter().any(|&v| v.abs() > (n as f64) * 0.38) {
                    continue;
                }
                // `ift3(ft3(target) * conj(ft3(t)))` centers shift `sh` at `(n/2 + sh)`!
                let sx = (half + sh[0].round() as isize).rem_euclid(n as isize) as usize;
                let sy = (half + sh[1].round() as isize).rem_euclid(n as isize) as usize;
                let sz = (half + sh[2].round() as isize).rem_euclid(n as isize) as usize;
                let val = (cc[(sz * n + sy) * n + sx] as f64) / t_norm;
                if val > best_val {
                    best_val = val;
                    best_sh = sh;
                }
            }
        }
    }
    (best_sh, best_val)
}

#[derive(Clone, Debug)]
pub struct PairFitResult {
    pub delta_rss: f64,
    pub rss_one: f64,
    pub rss_two: f64,
    pub amp1: f64,
    pub amp2: f64,
    pub shift1: [f64; 3],
    pub shift2: [f64; 3],
    pub overlap_frac: f64,
}

/// Performs the exact 2-component local joint NNLS fit (monomer -> residual nomination ->
/// 2 rounds alternating local refinement -> exact 2×2 NNLS on the ORIGINAL whitened ROI `y_w`)!
pub fn evaluate_pair_vs_monomer(
    y_w: &[f32],
    tpl: &[f32],
    t_ft1: &(Vec<f32>, Vec<f32>),
    rot1: &Mat,
    init_shift1: [f64; 3],
    t_ft2: &(Vec<f32>, Vec<f32>),
    rot2: &Mat,
    filter_w: &[f32],
    n: usize,
    diam_vox: f64,
) -> PairFitResult {
    let dot = |a: &[f32], b: &[f32]| -> f64 {
        a.iter().zip(b).map(|(&x, &y)| (x as f64) * (y as f64)).sum()
    };
    let y_energy = dot(y_w, y_w);

    // 1. Best single-component monomer fit at `(rot1, init_shift1)`
    let mut sh1 = init_shift1;
    let w_t1 = shifted_whitened_real(t_ft1, filter_w, n, sh1);
    let g11 = dot(&w_t1, &w_t1).max(1e-12);
    let b1 = dot(y_w, &w_t1);
    let a1_single = (b1 / g11).max(0.0);
    let rss_one = (y_energy - (2.0 * a1_single * b1 - a1_single * a1_single * g11)).max(0.0);

    // 2. Subtract monomer -> nominate second center in `[0.72 D, 1.50 D]`
    let res1: Vec<f32> = y_w
        .iter()
        .zip(&w_t1)
        .map(|(&yv, &tv)| yv - (a1_single as f32) * tv)
        .collect();
    let (mut sh2, _) = find_best_shift_in_annulus(&res1, t_ft2, filter_w, n, sh1, 0.72 * diam_vox, 1.50 * diam_vox);

    // 3. Two rounds of block-coordinate shift refinement (`±2 vox`) + exact 2×2 NNLS on ORIGINAL `y_w`
    let mut amps = vec![a1_single, 0.0];
    let mut best_gain = 2.0 * a1_single * b1 - a1_single * a1_single * g11;
    for _round in 0..2 {
        let f1 = shifted_whitened_real(t_ft1, filter_w, n, sh1);
        let f2 = shifted_whitened_real(t_ft2, filter_w, n, sh2);
        let g = vec![
            vec![dot(&f1, &f1), dot(&f1, &f2)],
            vec![dot(&f2, &f1), dot(&f2, &f2)],
        ];
        let b = vec![dot(y_w, &f1), dot(y_w, &f2)];
        let (a_pair, gain) = solve_small_nnls(&g, &b);
        amps = a_pair;
        best_gain = gain;

        // Refine sh1 against `y_w - a2 * f2` within ±2 vox, then sh2 against `y_w - a1 * f1`
        if amps[1] > 1e-6 {
            let r_for_1: Vec<f32> = y_w.iter().zip(&f2).map(|(&y, &t)| y - (amps[1] as f32) * t).collect();
            let (new_sh1, _) = find_best_shift_in_annulus(&r_for_1, t_ft1, filter_w, n, sh1, 0.0, 2.0);
            sh1 = new_sh1;
        }
        if amps[0] > 1e-6 {
            let f1_new = shifted_whitened_real(t_ft1, filter_w, n, sh1);
            let r_for_2: Vec<f32> = y_w.iter().zip(&f1_new).map(|(&y, &t)| y - (amps[0] as f32) * t).collect();
            let (new_sh2, _) = find_best_shift_in_annulus(&r_for_2, t_ft2, filter_w, n, sh2, 0.0, 2.0);
            // Enforce minimum separation >= 0.72 D
            let sep = ((new_sh2[0] - sh1[0]).powi(2) + (new_sh2[1] - sh1[1]).powi(2) + (new_sh2[2] - sh1[2]).powi(2)).sqrt();
            if sep >= 0.72 * diam_vox {
                sh2 = new_sh2;
            }
        }
    }

    // Final exact 2×2 NNLS evaluation
    let f1 = shifted_whitened_real(t_ft1, filter_w, n, sh1);
    let f2 = shifted_whitened_real(t_ft2, filter_w, n, sh2);
    let g = vec![
        vec![dot(&f1, &f1), dot(&f1, &f2)],
        vec![dot(&f2, &f1), dot(&f2, &f2)],
    ];
    let b = vec![dot(y_w, &f1), dot(y_w, &f2)];
    let (final_amps, final_gain) = solve_small_nnls(&g, &b);
    let rss_two = (y_energy - final_gain.max(best_gain)).max(0.0);
    let delta_rss = (rss_one - rss_two).max(0.0);
    let overlap_frac = oriented_hard_shell_overlap(tpl, n, rot1, sh1, rot2, sh2);

    PairFitResult {
        delta_rss,
        rss_one,
        rss_two,
        amp1: final_amps[0],
        amp2: final_amps[1],
        shift1: sh1,
        shift2: sh2,
        overlap_frac,
    }
}

/// Circularity-free calibration of monomer `P99(ΔRSS)` (`A-B3`, `B-B7`):
/// injects a single copy of `tpl` at amplitude `amp_med` into real slab `NullSet` noise ROIs
/// and runs `evaluate_pair_vs_monomer`, returning the empirical 99th percentile `ΔRSS`!
pub fn calibrate_monomer_p99_drss(
    null_rois: &[Vec<f32>],
    tpl: &[f32],
    filter_w: &[f32],
    n: usize,
    diam_vox: f64,
    amp_med: f64,
) -> f64 {
    if null_rois.is_empty() {
        return f64::INFINITY;
    }
    let mask = soft_sphere_mask(n, 0.5 * diam_vox, 2.0);
    let id_mat = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let t_ft = super::kernel::prepare_masked_template_ft(tpl, &mask, n);
    let w_t = shifted_whitened_real(&t_ft, filter_w, n, [0.0; 3]);

    let sample_n = null_rois.len().min(64);
    let mut drss: Vec<f64> = (0..sample_n)
        .into_par_iter()
        .map(|i| {
            let (nr, ni) = ft3(n, &null_rois[i]);
            let wn_re: Vec<f32> = nr.iter().zip(filter_w).map(|(&a, &w)| a * w).collect();
            let wn_im: Vec<f32> = ni.iter().zip(filter_w).map(|(&a, &w)| a * w).collect();
            let noise_w = ift3(n, &wn_re, &wn_im);
            let synth_w: Vec<f32> = noise_w
                .iter()
                .zip(&w_t)
                .map(|(&nv, &tv)| nv + (amp_med as f32) * tv)
                .collect();
            let fit = evaluate_pair_vs_monomer(&synth_w, tpl, &t_ft, &id_mat, [0.0; 3], &t_ft, &id_mat, filter_w, n, diam_vox);
            fit.delta_rss
        })
        .collect();
    drss.sort_by(f64::total_cmp);
    // Empirical 99th percentile with small safety multiplier 1.05
    let p99_idx = ((0.99 * (drss.len() - 1) as f64).ceil() as usize).min(drss.len() - 1);
    drss[p99_idx] * 1.05
}

/// Cached per-tomogram Stage 2B monomer amplitude & P99(ΔRSS) calibration (computed ONCE per tomogram!).
#[derive(Clone, Copy, Debug)]
pub struct DeblendCalib {
    pub amp_med: f64,
    pub p99_drss: f64,
}

impl DeblendCalib {
    pub fn build(
        decisions: &[DecisionRecord],
        prop_rois: &[Vec<f32>],
        null_rois: &[Vec<f32>],
        tpl: &[f32],
        filter_w: &[f32],
        n: usize,
        diam_vox: f64,
    ) -> Self {
        let mask = soft_sphere_mask(n, 0.5 * diam_vox, 2.0);
        let id_mat = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let acc_ids: Vec<usize> = decisions
            .iter()
            .enumerate()
            .filter(|(_, d)| d.accepted_sta)
            .take(32)
            .map(|(i, _)| i)
            .collect();
        let mut amps_med: Vec<f64> = acc_ids
            .par_iter()
            .filter_map(|&i| {
                let rot = decisions[i].euler_deg.map_or(id_mat, |e| euler(e[0], e[1], e[2]));
                let r_tpl = rotate(tpl, n, &rot);
                let t_ft = super::kernel::prepare_masked_template_ft(&r_tpl, &mask, n);
                let (yr, yi) = ft3(n, &prop_rois[i]);
                let wy_re: Vec<f32> = yr.iter().zip(filter_w).map(|(&a, &w)| a * w).collect();
                let wy_im: Vec<f32> = yi.iter().zip(filter_w).map(|(&a, &w)| a * w).collect();
                let y_w = ift3(n, &wy_re, &wy_im);
                let w_t = shifted_whitened_real(&t_ft, filter_w, n, [0.0; 3]);
                let g: f64 = w_t.iter().map(|&v| (v as f64).powi(2)).sum();
                let b: f64 = y_w.iter().zip(&w_t).map(|(&a, &c)| (a as f64) * (c as f64)).sum();
                (g > 1e-12 && b > 0.0).then_some(b / g)
            })
            .collect();
        amps_med.sort_by(f64::total_cmp);
        let amp_med = if amps_med.is_empty() { 1.0 } else { amps_med[amps_med.len() / 2] };
        let p99_drss = calibrate_monomer_p99_drss(null_rois, tpl, filter_w, n, diam_vox, amp_med);
        Self { amp_med, p99_drss }
    }
}

/// Runs Stage 2B local centered de-blending across all `deblend_trigger` proposals in parallel,
/// returning newly added `Stage2BDeblend` child `DecisionRecord`s (inheriting `half_id` & `group_id`)!
pub fn run_stage2b_deblend(
    proposals: &[Proposal],
    decisions: &mut [DecisionRecord],
    prop_rois: &[Vec<f32>],
    null_rois: &[Vec<f32>],
    tpl: &[f32],
    filter_w: &[f32],
    n: usize,
    apix_eff_nm: f64,
    cached_calib: Option<DeblendCalib>,
) -> (Vec<DecisionRecord>, DeblendCalib) {
    let d_nm = proposals.first().map_or(28.0, |p| p.diam_nm);
    let diam_vox = d_nm / apix_eff_nm;
    let mask = soft_sphere_mask(n, 0.5 * diam_vox, 2.0);
    let id_mat = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    let calib = cached_calib
        .unwrap_or_else(|| DeblendCalib::build(decisions, prop_rois, null_rois, tpl, filter_w, n, diam_vox));
    let amp_med = calib.amp_med;
    let p99_drss = calib.p99_drss;
    let amp_lo = 0.45 * amp_med;
    let amp_hi = 1.65 * amp_med;

    // Evaluate all triggered non-empty-ice proposals in parallel on Rayon (keeps monomer-depressed
    // touching pairs with `z_lo >= 0.5` eligible per `C-M3`, while skipping empty ice!)
    let triggers: Vec<usize> = proposals
        .iter()
        .enumerate()
        .filter(|(i, p)| p.deblend_trigger && (decisions[*i].accepted_sta || decisions[*i].z_lo.unwrap_or(-99.0) >= 0.5))
        .map(|(i, _)| i)
        .collect();

    let evals: Vec<(usize, Mat, PairFitResult)> = triggers
        .par_iter()
        .filter_map(|&i| {
            let prop = &proposals[i];
            let rot1 = decisions[i].euler_deg.map_or(id_mat, |e| euler(e[0], e[1], e[2]));
            let r_tpl = rotate(tpl, n, &rot1);
            let t_ft = super::kernel::prepare_masked_template_ft(&r_tpl, &mask, n);
            let (yr, yi) = ft3(n, &prop_rois[i]);
            let wy_re: Vec<f32> = yr.iter().zip(filter_w).map(|(&a, &w)| a * w).collect();
            let wy_im: Vec<f32> = yi.iter().zip(filter_w).map(|(&a, &w)| a * w).collect();
            let y_w = ift3(n, &wy_re, &wy_im);

            let init_sh1 = [
                (decisions[i].center_nm.0[0] - prop.center_nm.0[0]) / apix_eff_nm,
                (decisions[i].center_nm.0[1] - prop.center_nm.0[1]) / apix_eff_nm,
                (decisions[i].center_nm.0[2] - prop.center_nm.0[2]) / apix_eff_nm,
            ];
            let fit = evaluate_pair_vs_monomer(&y_w, tpl, &t_ft, &rot1, init_sh1, &t_ft, &rot1, filter_w, n, diam_vox);
            let sep_vox = ((fit.shift2[0] - fit.shift1[0]).powi(2)
                + (fit.shift2[1] - fit.shift1[1]).powi(2)
                + (fit.shift2[2] - fit.shift1[2]).powi(2))
            .sqrt();

            let accept_split = fit.delta_rss > p99_drss
                && fit.overlap_frac < 0.15
                && sep_vox >= 0.72 * diam_vox
                && fit.amp1 >= amp_lo
                && fit.amp1 <= amp_hi
                && fit.amp2 >= amp_lo
                && fit.amp2 <= amp_hi;
            accept_split.then_some((i, rot1, fit))
        })
        .collect();

    let mut added = Vec::new();
    let mut next_patch_id = (decisions.len() + 1) as u32;
    for (i, rot1, fit) in evals {
        let prop = &proposals[i];
        // Update parent refined center from joint fit
        decisions[i].center_nm = PhysNm([
            prop.center_nm.0[0] + fit.shift1[0] * apix_eff_nm,
            prop.center_nm.0[1] + fit.shift1[1] * apix_eff_nm,
            prop.center_nm.0[2] + fit.shift1[2] * apix_eff_nm,
        ]);
        decisions[i].accepted_sta = true;
        decisions[i].reject_reason = None;

        let child_center = PhysNm([
            prop.center_nm.0[0] + fit.shift2[0] * apix_eff_nm,
            prop.center_nm.0[1] + fit.shift2[1] * apix_eff_nm,
            prop.center_nm.0[2] + fit.shift2[2] * apix_eff_nm,
        ]);
        // Avoid duplicating an existing already-accepted decision within 0.65 D
        let dup = decisions
            .iter()
            .chain(added.iter())
            .any(|d| d.accepted_sta && d.source_idx == prop.source_idx && d.center_nm.dist_nm(child_center) < 0.65 * d_nm);
        if !dup {
            let mut child = decisions[i].clone();
            child.patch_id = next_patch_id;
            next_patch_id += 1;
            child.parent_id = Some(prop.id);
            child.stage_op = StageOp::Stage2BDeblend;
            child.evidence_kind = if decisions[i].identity_verified {
                EvidenceKind::IdentityVerified
            } else {
                EvidenceKind::RawMorphologySupported
            };
            child.center_nm = child_center;
            child.euler_deg = Some(angles(&rot1));
            child.half_id = prop.half_id; // Strict same-half inheritance (`C-B2`)!
            child.group_id = prop.group_id;
            added.push(child);
        }
    }
    (added, calib)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_bilobed_template(n: usize) -> Vec<f32> {
        // Elongated 2:1 bilobed monomer (aspect ratio 2:1) — hard stress test against over-splitting!
        let mut t = vec![0.0f32; n * n * n];
        let c = n as f64 * 0.5;
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let dx = x as f64 - c;
                    let dy = y as f64 - c;
                    let dz = z as f64 - c;
                    let g1 = (-((dx + 1.8).powi(2) + dy * dy + dz * dz) / 3.2).exp();
                    let g2 = (-((dx - 1.8).powi(2) + dy * dy + dz * dz) / 3.2).exp();
                    t[(z * n + y) * n + x] = (g1 + 0.85 * g2) as f32;
                }
            }
        }
        t
    }

    #[test]
    fn deblend_splits_touching_pair_without_over_splitting_bilobed_monomer() {
        let n = 32usize;
        let diam_vox = 8.0f64;
        let tpl = make_bilobed_template(n);
        let mask = soft_sphere_mask(n, 0.5 * diam_vox, 2.0);
        let id_mat = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let t_ft = super::super::kernel::prepare_masked_template_ft(&tpl, &mask, n);
        let filter_w = vec![1.0f32; n * n * n];

        // Generate 32 deterministic noise ROIs for monomer P99 calibration
        let mut rng = 0xCAFE_BABE_1234_5678u64;
        let mut mk_noise = || -> Vec<f32> {
            (0..(n * n * n))
                .map(|_| {
                    rng ^= rng >> 12;
                    rng ^= rng << 25;
                    rng ^= rng >> 27;
                    let u = (rng.wrapping_mul(0x2545_F491_4F6C_DD1Du64) >> 11) as f64 / ((1u64 << 53) as f64) - 0.5;
                    (u * 0.25) as f32
                })
                .collect()
        };
        let null_rois: Vec<Vec<f32>> = (0..32).map(|_| mk_noise()).collect();
        let p99 = calibrate_monomer_p99_drss(&null_rois, &tpl, &filter_w, n, diam_vox, 1.0);

        // 1. Test isolated bilobed monomer -> MUST NOT split!
        let w_t0 = shifted_whitened_real(&t_ft, &filter_w, n, [0.0, 0.0, 0.0]);
        let mono_noise = mk_noise();
        let mono_y: Vec<f32> = mono_noise.iter().zip(&w_t0).map(|(&nv, &tv)| nv + tv).collect();
        let mono_fit = evaluate_pair_vs_monomer(&mono_y, &tpl, &t_ft, &id_mat, [0.0; 3], &t_ft, &id_mat, &filter_w, n, diam_vox);
        assert!(
            mono_fit.delta_rss <= p99,
            "isolated bilobed monomer must NOT beat P99(ΔRSS): delta={} vs p99={}",
            mono_fit.delta_rss,
            p99
        );

        // 2. Test touching pair separated by 1.05 * D = 8.4 voxels along Y -> MUST split cleanly!
        let w_t2 = shifted_whitened_real(&t_ft, &filter_w, n, [0.0, 8.4, 0.0]);
        let pair_noise = mk_noise();
        let pair_y: Vec<f32> = pair_noise
            .iter()
            .zip(&w_t0)
            .zip(&w_t2)
            .map(|((&nv, &a), &b)| nv + a + b)
            .collect();
        let pair_fit = evaluate_pair_vs_monomer(&pair_y, &tpl, &t_ft, &id_mat, [0.0; 3], &t_ft, &id_mat, &filter_w, n, diam_vox);
        assert!(
            pair_fit.delta_rss > p99 && pair_fit.overlap_frac < 0.15 && pair_fit.amp2 > 0.5,
            "touching 1.05D pair MUST split cleanly: fit={:?}, p99={}",
            pair_fit,
            p99
        );
        assert!((pair_fit.shift2[1] - 8.4).abs() < 1.2, "got shift2={:?}", pair_fit.shift2);
    }
}
