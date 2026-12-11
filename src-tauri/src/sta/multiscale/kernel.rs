//! Unified CPU Rayon golden-reference `RoiKernel` built on radix-2 `spa::fourier::{ft3, ift3}`:
//! - Rotation-invariant raised-cosine soft spherical mask
//! - Exact Roseman local standard deviation in whitened bandpass space with **one-sided clutter
//!   penalty** `max(1.0, σ_mask(y_w) / σ_slab)` (`A-B1`: never amplifies empty-ice pockets!)
//! - Frozen deterministic local SO(3) cone rotation table (`C-M2`)
//! - Interior negative-definite 3×3×3 quadratic sub-voxel peak fit (`C-B3`)
//! - Fast `O(N)` Fourier phase-ramp single-pose evaluation for `BandHi` & `K=8` high-res decoys.

use rayon::prelude::*;

use crate::spa::fourier::{freq, ft3, ift3};
use crate::spa::geom::{distance, local, mul, Mat};
use crate::sta::cc::rotate;

/// Raised-cosine soft spherical mask centered at `(n/2, n/2, n/2)` in an `n³` box.
pub fn soft_sphere_mask(n: usize, radius_vox: f64, edge_vox: f64) -> Vec<f32> {
    let c = (n as f64) * 0.5;
    let r_in = (radius_vox - 0.5 * edge_vox).max(1.0);
    let r_out = (radius_vox + 0.5 * edge_vox).max(r_in + 0.5);
    let mut m = vec![0.0f32; n * n * n];
    for z in 0..n {
        let dz = z as f64 - c;
        for y in 0..n {
            let dy = y as f64 - c;
            for x in 0..n {
                let dx = x as f64 - c;
                let r = (dx * dx + dy * dy + dz * dz).sqrt();
                let w = if r <= r_in {
                    1.0
                } else if r >= r_out {
                    0.0
                } else {
                    let t = (r - r_in) / (r_out - r_in);
                    0.5 + 0.5 * (std::f64::consts::PI * t).cos()
                };
                m[(z * n + y) * n + x] = w as f32;
            }
        }
    }
    m
}

/// Applies real-space soft mask, zero-means inside mask, and returns `(ft_re, ft_im)`.
pub fn prepare_masked_template_ft(template: &[f32], mask: &[f32], n: usize) -> (Vec<f32>, Vec<f32>) {
    let mut wsum = 0.0f64;
    let mut msum = 0.0f64;
    for (&v, &w) in template.iter().zip(mask) {
        wsum += w as f64;
        msum += (v as f64) * (w as f64);
    }
    let mean = if wsum > 1e-9 { msum / wsum } else { 0.0 };
    let masked: Vec<f32> = template
        .iter()
        .zip(mask)
        .map(|(&v, &w)| ((v as f64 - mean) * w as f64) as f32)
        .collect();
    ft3(n, &masked)
}

/// Precomputed rotated templates (masked in real space BEFORE FFT) for a frozen SO(3) table.
#[derive(Clone)]
pub struct PrecomputedTemplates {
    pub n: usize,
    pub mask_sum: f64,
    pub rotations: Vec<Mat>,
    /// Unfiltered Fourier transforms of masked rotated templates.
    pub fts: Vec<(Vec<f32>, Vec<f32>)>,
}

impl PrecomputedTemplates {
    pub fn build(base_template: &[f32], mask: &[f32], n: usize, rotations: Vec<Mat>) -> Self {
        let mask_sum = mask.iter().map(|&v| v as f64).sum::<f64>().max(1.0);
        let fts: Vec<(Vec<f32>, Vec<f32>)> = rotations
            .par_iter()
            .map(|rot| {
                let rot_t = rotate(base_template, n, rot);
                prepare_masked_template_ft(&rot_t, mask, n)
            })
            .collect();
        Self { n, mask_sum, rotations, fts }
    }
}

/// Builds a single frozen, deterministic local SO(3) search table around `rot_hints`
/// (deduplicated within `0.45 * step_deg` and symmetry-reduced via `sym_ops`, closing `C-M2`).
pub fn frozen_local_so3_cone(
    rot_hints: &[Mat],
    half_angle_deg: f64,
    step_deg: f64,
    sym_ops: &[Mat],
) -> Vec<Mat> {
    let step = step_deg.clamp(2.5, 15.0);
    let steps = ((half_angle_deg / step).round().max(1.0)) as usize;
    let deltas = local(half_angle_deg, steps);
    let hints: Vec<Mat> = if rot_hints.is_empty() {
        vec![[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]]
    } else {
        rot_hints.to_vec()
    };
    let min_sep = 0.45 * step;
    let mut kept: Vec<Mat> = Vec::new();
    for h in &hints {
        for d in &deltas {
            let cand = mul(d, h);
            let dup = kept.iter().any(|prev| {
                if sym_ops.is_empty() {
                    distance(&cand, prev) < min_sep
                } else {
                    sym_ops.iter().any(|s| distance(&mul(&cand, s), prev) < min_sep)
                }
            });
            if !dup {
                kept.push(cand);
            }
        }
    }
    kept
}

/// Computes `y_w = IFFT(W * Y_ft)` and its **one-sided clutter-penalizing** Roseman local
/// denominator `max(1.0, σ_mask(y_w; t) / σ_slab)` at every shift `t` (`A-B1`).
pub fn whitened_field_and_clutter_denom(
    y_ft: &(Vec<f32>, Vec<f32>),
    filter_w: &[f32],
    mask: &[f32],
    n: usize,
    slab_null_sigma: f64,
) -> (Vec<f32>, Vec<f32>, f64) {
    let len = n * n * n;
    let mut wy_re = vec![0.0f32; len];
    let mut wy_im = vec![0.0f32; len];
    for i in 0..len {
        let w = filter_w[i];
        wy_re[i] = y_ft.0[i] * w;
        wy_im[i] = y_ft.1[i] * w;
    }
    let y_w = ift3(n, &wy_re, &wy_im);

    // Mask weight normalization & FFT for local mean and local variance via 2 FFTs.
    // Note: `spa::fourier::{ft3, ift3}` uses box center `(n/2, n/2, n/2)` as phase origin,
    // so keeping `mask` centered at `(n/2, n/2, n/2)` gives exact zero-lag local averages!
    let mask_sum: f64 = mask.iter().map(|&v| v as f64).sum::<f64>().max(1e-9);
    let mask_norm: Vec<f32> = mask.iter().map(|&v| (v as f64 / mask_sum) as f32).collect();
    let (m_re, m_im) = ft3(n, &mask_norm);
    let y_w_sq: Vec<f32> = y_w.iter().map(|&v| v * v).collect();
    let (y1_re, y1_im) = ft3(n, &y_w);
    let (y2_re, y2_im) = ft3(n, &y_w_sq);

    let mut c1_re = vec![0.0f32; len];
    let mut c1_im = vec![0.0f32; len];
    let mut c2_re = vec![0.0f32; len];
    let mut c2_im = vec![0.0f32; len];
    for i in 0..len {
        // Real correlation with symmetric centered mask: multiply directly
        c1_re[i] = y1_re[i] * m_re[i] + y1_im[i] * m_im[i];
        c1_im[i] = y1_im[i] * m_re[i] - y1_re[i] * m_im[i];
        c2_re[i] = y2_re[i] * m_re[i] + y2_im[i] * m_im[i];
        c2_im[i] = y2_im[i] * m_re[i] - y2_re[i] * m_im[i];
    }
    let loc_mean = ift3(n, &c1_re, &c1_im);
    let loc_sq = ift3(n, &c2_re, &c2_im);

    let mut roi_var_sum = 0.0f64;
    let sigma_ref = slab_null_sigma.max(1e-9);
    let mut denom = vec![1.0f32; len];
    for i in 0..len {
        let var = (loc_sq[i] as f64 - (loc_mean[i] as f64).powi(2)).max(0.0);
        roi_var_sum += var;
        let sd = var.sqrt();
        // One-sided clutter penalty: dense clutter (> sigma_ref) penalizes score;
        // quiet empty-ice pockets (< sigma_ref) NEVER divide by < 1.0!
        denom[i] = (sd / sigma_ref).max(1.0) as f32;
    }
    let roi_mean_sigma = (roi_var_sum / len as f64).sqrt();
    (y_w, denom, roi_mean_sigma)
}

#[derive(Clone, Debug)]
pub struct LocalMatch {
    pub score: f32,
    pub rot_idx: usize,
    /// Shift from ROI center in evidence voxels (with sub-voxel quadratic refinement if interior & neg-def).
    pub shift_vox: [f64; 3],
    pub subvoxel_accepted: bool,
    pub clutter_at_peak: f32,
}

/// Checks 3×3×3 interior discrete Hessian negative-definiteness on a centered `3×3×3` patch
/// (`patch[(dz+1)*9 + (dy+1)*3 + (dx+1)]`) and computes sub-voxel offset `∈ [-0.5, 0.5]³`.
fn subvoxel_quadratic_peak_patch(patch: &[f32; 27]) -> ([f64; 3], bool) {
    let at = |dx: isize, dy: isize, dz: isize| {
        patch[((dz + 1) as usize * 3 + (dy + 1) as usize) * 3 + (dx + 1) as usize] as f64
    };
    let c = at(0, 0, 0);
    let gx = 0.5 * (at(1, 0, 0) - at(-1, 0, 0));
    let gy = 0.5 * (at(0, 1, 0) - at(0, -1, 0));
    let gz = 0.5 * (at(0, 0, 1) - at(0, 0, -1));
    let hxx = at(1, 0, 0) - 2.0 * c + at(-1, 0, 0);
    let hyy = at(0, 1, 0) - 2.0 * c + at(0, -1, 0);
    let hzz = at(0, 0, 1) - 2.0 * c + at(0, 0, -1);
    let hxy = 0.25 * (at(1, 1, 0) - at(1, -1, 0) - at(-1, 1, 0) + at(-1, -1, 0));
    let hxz = 0.25 * (at(1, 0, 1) - at(1, 0, -1) - at(-1, 0, 1) + at(-1, 0, -1));
    let hyz = 0.25 * (at(0, 1, 1) - at(0, 1, -1) - at(0, -1, 1) + at(0, -1, -1));

    // Sylvester's criterion for negative-definite 3×3 Hessian: hxx < 0, det2 > 0, det3 < 0
    let det2 = hxx * hyy - hxy * hxy;
    let det3 = hxx * (hyy * hzz - hyz * hyz) - hxy * (hxy * hzz - hyz * hxz) + hxz * (hxy * hyz - hyy * hxz);
    if hxx >= -1e-9 || det2 <= 1e-12 || det3 >= -1e-12 {
        return ([0.0; 3], false);
    }
    // Solve H * delta = -g via Cramer's rule
    let inv = -1.0 / det3;
    let c00 = hyy * hzz - hyz * hyz;
    let c01 = -(hxy * hzz - hyz * hxz);
    let c02 = hxy * hyz - hyy * hxz;
    let c11 = hxx * hzz - hxz * hxz;
    let c12 = -(hxx * hyz - hxy * hxz);
    let c22 = hxx * hyy - hxy * hxy;
    let dx = (c00 * gx + c01 * gy + c02 * gz) * inv;
    let dy = (c01 * gx + c11 * gy + c12 * gz) * inv;
    let dz = (c02 * gx + c12 * gy + c22 * gz) * inv;
    if dx.is_finite() && dy.is_finite() && dz.is_finite() && dx.abs() <= 0.65 && dy.abs() <= 0.65 && dz.abs() <= 0.65 {
        ([dx.clamp(-0.5, 0.5), dy.clamp(-0.5, 0.5), dz.clamp(-0.5, 0.5)], true)
    } else {
        ([0.0; 3], false)
    }
}

/// Evaluates all rotated templates against a single ROI Fourier transform `y_ft` under filter
/// `filter_w` and clutter denominator `clutter_denom`, searching shifts `|t| <= search_r_vox`.
/// Deterministic tie-break: smallest `(rot_idx, flat_idx)`.
pub fn match_roi_over_rotations(
    y_ft: &(Vec<f32>, Vec<f32>),
    filter_w: &[f32],
    clutter_denom: &[f32],
    templates: &PrecomputedTemplates,
    search_r_vox: f64,
    slab_null_sigma: f64,
) -> LocalMatch {
    let n = templates.n;
    let len = n * n * n;
    let half = n / 2;
    let r_lim = search_r_vox.min((n as f64) * 0.35).max(1.0);
    let r_int = r_lim.ceil() as isize;
    let r2_lim = r_lim * r_lim;
    let inv_norm_scale = (len as f64) * slab_null_sigma.max(1e-9);

    // Pre-multiply Y_ft by W^2 once: <W Y, W T> = Re sum (W^2 Y) * conj(T)
    let mut w2y_re = vec![0.0f32; len];
    let mut w2y_im = vec![0.0f32; len];
    for i in 0..len {
        let w2 = filter_w[i] * filter_w[i];
        w2y_re[i] = y_ft.0[i] * w2;
        w2y_im[i] = y_ft.1[i] * w2;
    }

    let per_rot: Vec<LocalMatch> = templates
        .fts
        .par_iter()
        .enumerate()
        .map(|(rot_idx, (t_re, t_im))| {
            let mut t_norm_sq = 0.0f64;
            let mut prod_re = vec![0.0f32; len];
            let mut prod_im = vec![0.0f32; len];
            for i in 0..len {
                let w = filter_w[i] as f64;
                if w == 0.0 {
                    continue;
                }
                let tr = t_re[i] as f64;
                let ti = t_im[i] as f64;
                t_norm_sq += (w * w) * (tr * tr + ti * ti);
                // (W^2 Y) * conj(T)
                prod_re[i] = w2y_re[i] * t_re[i] + w2y_im[i] * t_im[i];
                prod_im[i] = w2y_im[i] * t_re[i] - w2y_re[i] * t_im[i];
            }
            let t_norm = (t_norm_sq / (len as f64)).sqrt();
            if t_norm <= 1e-12 {
                return LocalMatch {
                    score: f32::NEG_INFINITY,
                    rot_idx,
                    shift_vox: [0.0; 3],
                    subvoxel_accepted: false,
                    clutter_at_peak: 1.0,
                };
            }
            // Note: `ift3` divides by `len`, so raw Parseval inner product in real space equals `ift3[shift]`
            // and dividing by `t_norm * slab_null_sigma * clutter_denom[shift]` yields dimensionless matched-filter SNR!
            let cc_raw = ift3(n, &prod_re, &prod_im);
            let scale = 1.0 / (t_norm * (inv_norm_scale / (len as f64)));

            let eval_glrt = |c_idx: usize| -> (f32, f32) {
                // Exact residual-clutter GLRT denominator: subtract variance explained by the
                // matched template itself so strong true particles NEVER self-penalize, while
                // orthogonal clutter (membranes, gold, carbon) keeps its full penalty!
                let snr_raw = (cc_raw[c_idx] as f64) * scale;
                let tot_ratio_sq = (clutter_denom[c_idx].max(1.0) as f64).powi(2);
                let sig_ratio_sq = (snr_raw.max(0.0).powi(2)) / templates.mask_sum;
                let clut = (tot_ratio_sq - sig_ratio_sq).max(1.0).sqrt() as f32;
                ((snr_raw / (clut as f64)) as f32, clut)
            };

            let mut best_score = f32::NEG_INFINITY;
            let mut best_shift = [0isize; 3];
            let mut best_flat = usize::MAX;
            let mut best_clutter = 1.0f32;

            for dz in -r_int..=r_int {
                for dy in -r_int..=r_int {
                    for dx in -r_int..=r_int {
                        let d2 = (dx * dx + dy * dy + dz * dz) as f64;
                        if d2 > r2_lim {
                            continue;
                        }
                        // Because `ft3` and `ift3` both apply `centre3` (`(-1)^(kx+ky+kz)`), the
                        // product `Y_ft * conj(T_ft)` cancels `centre3`, and `ift3` then centers
                        // shift `(dx, dy, dz)` directly at `(half + dx, half + dy, half + dz)` = `c_idx`!
                        let cx = ((half as isize + dx).clamp(0, n as isize - 1)) as usize;
                        let cy = ((half as isize + dy).clamp(0, n as isize - 1)) as usize;
                        let cz = ((half as isize + dz).clamp(0, n as isize - 1)) as usize;
                        let c_idx = (cz * n + cy) * n + cx;
                        let (sc, clut) = eval_glrt(c_idx);
                        if sc > best_score || (sc == best_score && c_idx < best_flat) {
                            best_score = sc;
                            best_shift = [dx, dy, dz];
                            best_flat = c_idx;
                            best_clutter = clut;
                        }
                    }
                }
            }

            let bx = (half as isize + best_shift[0]).clamp(0, n as isize - 1) as usize;
            let by = (half as isize + best_shift[1]).clamp(0, n as isize - 1) as usize;
            let bz = (half as isize + best_shift[2]).clamp(0, n as isize - 1) as usize;
            // Only accept sub-voxel fit when strictly away from search boundary (`C-B3`)
            let interior_search = ((best_shift[0].pow(2) + best_shift[1].pow(2) + best_shift[2].pow(2)) as f64).sqrt()
                <= (r_lim - 1.0).max(0.0);
            let (sub, ok_sub) = if interior_search && bx > 0 && by > 0 && bz > 0 && bx + 1 < n && by + 1 < n && bz + 1 < n {
                let mut patch = [0.0f32; 27];
                for pz in -1isize..=1 {
                    for py in -1isize..=1 {
                        for px in -1isize..=1 {
                            let idx = (((bz as isize + pz) as usize) * n + ((by as isize + py) as usize)) * n
                                + ((bx as isize + px) as usize);
                            patch[((pz + 1) as usize * 3 + (py + 1) as usize) * 3 + (px + 1) as usize] = eval_glrt(idx).0;
                        }
                    }
                }
                subvoxel_quadratic_peak_patch(&patch)
            } else {
                ([0.0; 3], false)
            };

            LocalMatch {
                score: best_score,
                rot_idx,
                shift_vox: [
                    best_shift[0] as f64 + sub[0],
                    best_shift[1] as f64 + sub[1],
                    best_shift[2] as f64 + sub[2],
                ],
                subvoxel_accepted: ok_sub,
                clutter_at_peak: best_clutter,
            }
        })
        .collect();

    // Deterministic reduction: max score, tie-break lowest rot_idx
    let mut best = LocalMatch {
        score: f32::NEG_INFINITY,
        rot_idx: 0,
        shift_vox: [0.0; 3],
        subvoxel_accepted: false,
        clutter_at_peak: 1.0,
    };
    for m in per_rot {
        if m.score > best.score || (m.score == best.score && m.rot_idx < best.rot_idx) {
            best = m;
        }
    }
    best
}

/// Exact `O(N)` Fourier phase-ramp evaluation of matched-filter SNR at a fixed sub-voxel
/// shift `shift_vox` without requiring an IFFT (used for `BandHi` & `K=8` high-res decoys!).
pub fn eval_band_score_at_shift(
    y_ft: &(Vec<f32>, Vec<f32>),
    t_ft: &(Vec<f32>, Vec<f32>),
    filter_w: &[f32],
    n: usize,
    shift_vox: [f64; 3],
    clutter_at_peak: f32,
    slab_null_sigma: f64,
) -> f32 {
    let len = n * n * n;
    let inv_n = 1.0 / (n as f64);
    let mut dot = 0.0f64;
    let mut t_norm_sq = 0.0f64;
    for iz in 0..n {
        let kz = freq(iz, n) as f64;
        for iy in 0..n {
            let ky = freq(iy, n) as f64;
            for ix in 0..n {
                let idx = (iz * n + iy) * n + ix;
                let w = filter_w[idx] as f64;
                if w == 0.0 {
                    continue;
                }
                let w2 = w * w;
                let tr = t_ft.0[idx] as f64;
                let ti = t_ft.1[idx] as f64;
                t_norm_sq += w2 * (tr * tr + ti * ti);

                // Phase ramp e^{+2πi (k·t)/n} multiplying (Y * conj(T)) gives exact real-space
                // cross-correlation evaluated at continuous shift `t`!
                let kx = freq(ix, n) as f64;
                let phase = std::f64::consts::TAU * (kx * shift_vox[0] + ky * shift_vox[1] + kz * shift_vox[2]) * inv_n;
                let (sp, cp) = phase.sin_cos();
                let yr = y_ft.0[idx] as f64;
                let yi = y_ft.1[idx] as f64;
                let pr = yr * tr + yi * ti;
                let pi = yi * tr - yr * ti;
                dot += w2 * (pr * cp - pi * sp);
            }
        }
    }
    let t_norm = (t_norm_sq / (len as f64)).sqrt();
    if t_norm <= 1e-12 {
        return 0.0;
    }
    let inner = dot / (len as f64);
    (inner / (t_norm * slab_null_sigma.max(1e-9) * (clutter_at_peak.max(1.0) as f64))) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sta::multiscale::weights::analytic_wedge_mask;

    #[test]
    fn phase_ramp_matches_fft_cross_correlation_within_1e4() {
        let n = 16usize;
        let mut t = vec![0.0f32; n * n * n];
        let mut y = vec![0.0f32; n * n * n];
        // Plant structured asymmetric object at center in `t` and shifted by (+2, -1, +1) in `y`
        for z in 5..11 {
            for y0 in 5..11 {
                for x in 5..11 {
                    let dx = x as f32 - 8.0;
                    let dy = y0 as f32 - 8.0;
                    let dz = z as f32 - 8.0;
                    let val = (-(dx * dx + dy * dy + dz * dz) / 4.0).exp() * (1.0 + 0.5 * (dx * 0.8).sin());
                    t[(z * n + y0) * n + x] = val;
                    let sx = (x as isize + 2) as usize;
                    let sy = (y0 as isize - 1) as usize;
                    let sz = (z as isize + 1) as usize;
                    y[(sz * n + sy) * n + sx] = val;
                }
            }
        }
        let mask = soft_sphere_mask(n, 4.5, 1.5);
        let y_ft = ft3(n, &y);
        let t_ft = prepare_masked_template_ft(&t, &mask, n);
        let w = analytic_wedge_mask(n, [-60.0, 60.0], 0.0);
        let (_, denom, _) = whitened_field_and_clutter_denom(&y_ft, &w, &mask, n, 1.0);
        let pre = PrecomputedTemplates {
            n,
            mask_sum: mask.iter().map(|&v| v as f64).sum::<f64>().max(1.0),
            rotations: vec![[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
            fts: vec![t_ft.clone()],
        };
        let m = match_roi_over_rotations(&y_ft, &w, &denom, &pre, 4.0, 1.0);
        assert!((m.shift_vox[0] - 2.0).abs() < 0.2, "got {:?}", m.shift_vox);
        assert!((m.shift_vox[1] + 1.0).abs() < 0.2, "got {:?}", m.shift_vox);
        assert!((m.shift_vox[2] - 1.0).abs() < 0.2, "got {:?}", m.shift_vox);

        let direct = eval_band_score_at_shift(&y_ft, &t_ft, &w, n, [2.0, -1.0, 1.0], m.clutter_at_peak, 1.0);
        assert!(
            (direct - m.score).abs() < 1e-3,
            "direct phase ramp {direct} vs FFT match {}",
            m.score
        );
    }

    #[test]
    fn wedge_injected_signal_cannot_increase_raw_score() {
        let n = 16usize;
        let mask = soft_sphere_mask(n, 4.5, 1.5);
        let w = analytic_wedge_mask(n, [-60.0, 60.0], 0.0);
        let mut t = vec![0.0f32; n * n * n];
        for z in 5..11 {
            for y in 5..11 {
                for x in 5..11 {
                    let dx = x as f32 - 8.0;
                    let dy = y as f32 - 8.0;
                    let dz = z as f32 - 8.0;
                    t[(z * n + y) * n + x] = (-(dx * dx + dy * dy + dz * dz) / 4.0).exp();
                }
            }
        }
        let t_ft = prepare_masked_template_ft(&t, &mask, n);
        // Create pure missing-wedge hallucination: non-zero ONLY where M(k) == 0!
        let mut hall_re = vec![0.0f32; n * n * n];
        let mut hall_im = vec![0.0f32; n * n * n];
        for i in 0..(n * n * n) {
            if w[i] == 0.0 {
                hall_re[i] = t_ft.0[i] * 50.0;
                hall_im[i] = t_ft.1[i] * 50.0;
            }
        }
        let sc = eval_band_score_at_shift(&(hall_re, hall_im), &t_ft, &w, n, [0.0; 3], 1.0, 1.0);
        assert!(sc.abs() < 1e-6, "missing-wedge hallucination must score 0.0, got {sc}");
    }
}
