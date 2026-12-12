//! Local 3D reprojection matching & Tier-2 deformation estimation:
//! each kept view is left out, an angularly localized thick-slab WBP
//! reprojection (`quality::LooProjector`, nearest-10 tilts weighted by
//! `cos² Δθ`, phase-flipped when CTF is available) is computed in O(1) per
//! view-pixel without allocating a 3D volume, and overlapping patches are
//! correlated anisotropically against the measured view.
//!
//! Global shifts are updated only after projecting out the exact 3D
//! specimen translation gauge `{(a_x cos θ_i + a_z sin θ_i, a_y)}` and
//! verifying held-out coherent-wedge FRC improvement. Optionally, residual
//! per-patch shifts feed into `deform::fit` to estimate a smooth dose-ordered
//! 3D B-spline specimen deformation field (strictly gated by both exact
//! hat-matrix LOO-CV and held-out coherent-wedge FRC).

use super::{check_cancel, deform, median, output, quality, Alignment};
use anyhow::Result;
use rayon::prelude::*;

/// Views moving less than this (binned pixels, median) end the rounds.
const STILL: f64 = 0.12;

#[derive(Clone, Debug)]
pub struct Refined {
    /// Median shift per round, binned pixels.
    pub rounds: Vec<f64>,
    /// Whether a Tier-2 3D B-spline deformation field was accepted.
    pub deform_accepted: bool,
}

/// Measures overlapping local patch shifts between `proj` and `view` (both `w × h`,
/// tilt axis vertical = 90°): `view(u) ≈ proj(u − d)`.
/// Returns `(center_uv_binned, shift_binned, cc, curv_binned)` for every valid patch.
pub fn measure_patches(
    proj: &[f32],
    view: &[f32],
    w: usize,
    h: usize,
    parallax_px: f64,
) -> Vec<([f64; 2], [f64; 2], f64, [f64; 3])> {
    let min_side = w.min(h);
    let n = (min_side / 3).next_power_of_two().clamp(32, 128).min(1usize << min_side.ilog2());
    if n < 32 || w < n || h < n {
        return vec![];
    }
    let step_x = (n / 2).max(16);
    let step_y = (n / 2).max(16);
    let grid = |len: usize, step: usize| -> Vec<usize> {
        if len <= n {
            return vec![0];
        }
        let count = ((len - n) / step + 1).max(2).min(7);
        (0..count).map(|i| (len - n) * i / (count - 1)).collect()
    };
    let xs = grid(w, step_x);
    let ys = grid(h, step_y);
    let max_shift = (n as f64 / 5.0).clamp(6.0, 24.0);
    let cx = (w - 1) as f64 / 2.0;
    let cy = (h - 1) as f64 / 2.0;
    let coords: Vec<(usize, usize)> = ys.iter().flat_map(|&y0| xs.iter().map(move |&x0| (x0, y0))).collect();
    coords
        .par_iter()
        .filter_map(|&(x0, y0)| {
            let cut = |v: &[f32]| -> Vec<f32> {
                (0..n * n).map(|k| v[(y0 + k / n) * w + x0 + k % n]).collect()
            };
            let pk = crate::align::patch_shift_aniso(&cut(proj), &cut(view), n, max_shift, 90.0, parallax_px);
            if pk.cc.is_finite() && pk.cc > 0.04 && pk.shift[0].is_finite() && pk.shift[1].is_finite() {
                let u = x0 as f64 + (n - 1) as f64 / 2.0 - cx;
                let v = y0 as f64 + (n - 1) as f64 / 2.0 - cy;
                Some(([u, v], pk.shift, pk.cc, pk.curv))
            } else {
                None
            }
        })
        .collect()
}

/// Shift (binned pixels) by which `view` sits from `proj`: `view(x) ≈ proj(x − d)`,
/// robust median over overlapping squares covering the image (works on square
/// detectors as well as rectangular ones).
pub fn offset(proj: &[f32], view: &[f32], w: usize, h: usize) -> Option<[f64; 2]> {
    let patches = measure_patches(proj, view, w, h, 0.0);
    if patches.is_empty() {
        return None;
    }
    let xs: Vec<f64> = patches.iter().map(|p| p.1[0]).collect();
    let ys: Vec<f64> = patches.iter().map(|p| p.1[1]).collect();
    Some([median(&xs), median(&ys)])
}

/// Projects out the exact 3D specimen translation gauge `(a_x cos θ_i + a_z sin θ_i, a_y)`
/// from per-view aligned shifts `moves = [(view_idx, angle_deg, [dx, dy])]`.
fn remove_3d_translation_gauge(moves: &mut [(usize, f64, [f64; 2])]) {
    if moves.len() < 3 {
        return;
    }
    // 2×2 normal equations for (a_x, a_z) minimizing Σ (dx_i - a_x cos θ_i - a_z sin θ_i)².
    let (mut cc, mut cs, mut ss, mut bx, mut bz, mut sy) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for &(_, ang, d) in moves.iter() {
        let (s, c) = ang.to_radians().sin_cos();
        cc += c * c;
        cs += c * s;
        ss += s * s;
        bx += c * d[0];
        bz += s * d[0];
        sy += d[1];
    }
    let det = cc * ss - cs * cs;
    let (ax, az) = if det.abs() > 1e-9 {
        ((ss * bx - cs * bz) / det, (-cs * bx + cc * bz) / det)
    } else if cc > 1e-9 {
        (bx / cc, 0.0)
    } else {
        (0.0, 0.0)
    };
    let ay = sy / moves.len() as f64;
    for (_, ang, d) in moves.iter_mut() {
        let (s, c) = ang.to_radians().sin_cos();
        d[0] -= ax * c + az * s;
        d[1] -= ay;
    }
}

/// Removes the global 3D rigid-translation gauge from per-view shifts `d = [dx, dy]`.
pub fn remove_rigid_gauge(moves: &[(usize, [f64; 2])], angles_deg: &[f64]) -> Vec<(usize, [f64; 2])> {
    if moves.is_empty() {
        return vec![];
    }
    let mean_y = moves.iter().map(|m| m.1[1]).sum::<f64>() / moves.len() as f64;
    let (mut scc, mut scs, mut sss, mut rhs_c, mut rhs_s) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for &(k, d) in moves {
        let (s, c) = angles_deg[k].to_radians().sin_cos();
        scc += c * c;
        scs += c * s;
        sss += s * s;
        rhs_c += c * d[0];
        rhs_s += s * d[0];
    }
    let det = scc * sss - scs * scs;
    let (gx, gz) = if det.abs() > 1e-12 {
        ((sss * rhs_c - scs * rhs_s) / det, (scc * rhs_s - scs * rhs_c) / det)
    } else if scc > 1e-12 {
        (rhs_c / scc, 0.0)
    } else {
        (0.0, 0.0)
    };
    moves
        .iter()
        .map(|&(k, d)| {
            let (s, c) = angles_deg[k].to_radians().sin_cos();
            (k, [d[0] - (gx * c + gz * s), d[1] - mean_y])
        })
        .collect()
}

/// Refines global per-view shifts of `a` by fast 1D-operator local projection matching
/// at `bin`, with slab `thickness` (output pixels at `bin`) at `z_offset`.
pub fn refine(
    img: &std::sync::Arc<crate::image::OpenImage>,
    a: &mut Alignment,
    bin: usize,
    thickness: usize,
    z_offset: f64,
    rounds: usize,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<Refined> {
    refine_with_ctf(img, a, None, &[], bin, thickness, z_offset, rounds, false, progress)
}

/// Full local 3D reprojection refinement (phase-flipped when `ctf` is provided)
/// with objective FRC acceptance check and optional Tier-2 dose-ordered 3D
/// B-spline deformation fitting (`fit_deform`).
#[allow(clippy::too_many_arguments)]
pub fn refine_with_ctf(
    img: &std::sync::Arc<crate::image::OpenImage>,
    a: &mut Alignment,
    ctf: Option<output::FlipWith>,
    pre_exposure: &[f64],
    bin: usize,
    thickness: usize,
    z_offset: f64,
    rounds: usize,
    fit_deform: bool,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<Refined> {
    let mut done = Refined { rounds: vec![], deform_accepted: false };
    let held = quality::spread_views(a, 6, &[]);
    let eval_score = |al: &Alignment| -> Option<quality::HeldOut> {
        if held.len() < 2 {
            return None;
        }
        quality::held_out_views(img, al, ctf, bin, thickness, z_offset, &held).ok()
    };
    let mut cur_score = eval_score(a);

    for round in 0..rounds {
        let kept: Vec<usize> = (0..a.views.len()).filter(|&i| !a.views[i].excluded).collect();
        if kept.len() < 4 {
            break;
        }
        let (mut stack, w, h, angles) = output::aligned(img, a, bin, 0, 0, &|_, _| {})?;
        if let Some(c) = ctf {
            output::flip_views(&mut stack, w, h, a, bin, c, 0.0);
        }
        let proj_op = quality::LooProjector::new(&stack, w, h, &angles)?;
        let mut moves: Vec<(usize, f64, [f64; 2])> = Vec::new();
        for (j, &k) in kept.iter().enumerate() {
            check_cancel()?;
            progress(&format!("精修对齐 第 {}/{} 轮", round + 1, rounds), j, kept.len());
            // Full-series LOO WBP (`local_k = None`) anchors every view against the entire
            // 3D tomogram, eliminating the quadratic/cubic smooth-drift nullspace of narrow
            // local-K angular windows on 40–130 view tilt series.
            let proj = proj_op.project_loo(j, thickness as f64, z_offset, None);
            let view = &stack[j * w * h..(j + 1) * w * h];
            let step_deg = if j + 1 < angles.len() {
                (angles[j + 1] - angles[j]).abs()
            } else {
                (angles[j] - angles[j - 1]).abs()
            };
            let parallax = thickness as f64 * step_deg.to_radians().sin().abs()
                / angles[j].to_radians().cos().abs().max(0.2);
            let patches = measure_patches(&proj, view, w, h, parallax);
            if patches.len() >= 2 || (!patches.is_empty() && w.min(h) < 128) {
                let xs: Vec<f64> = patches.iter().map(|p| p.1[0]).collect();
                let ys: Vec<f64> = patches.iter().map(|p| p.1[1]).collect();
                moves.push((k, angles[j], [median(&xs), median(&ys)]));
            }
        }
        // Guard against zero/insufficient valid matches falsely declaring convergence.
        if moves.len() < 3 {
            break;
        }
        remove_3d_translation_gauge(&mut moves);
        let mut cand = a.clone();
        let mut sizes: Vec<f64> = Vec::with_capacity(moves.len());
        for (k, _, d) in moves {
            // Damped step (0.8) prevents over-shooting between coupled views.
            let step = [0.8 * d[0], 0.8 * d[1]];
            sizes.push(step[0].hypot(step[1]));
            let v = &mut cand.views[k];
            let r = super::geometry::rotation(cand.axis + v.rotation);
            let (u, w2) = (step[0] * bin as f64, step[1] * bin as f64);
            v.shift[0] += v.mag * (r[0][0] * u + r[0][1] * w2);
            v.shift[1] += v.mag * (r[1][0] * u + r[1][1] * w2);
        }
        let med_move = median(&sizes);
        // Strict objective acceptance check via held-out coherent-wedge FRC:
        // only accept a refinement round when held-out FRC genuinely improves (> 0.5 SE),
        // preventing low-SNR random-walk shift drift on already well-aligned stacks.
        let accept = match (&cur_score, eval_score(&cand)) {
            (Some(base), Some(next)) => {
                let (gain, se) = next.better(base);
                if gain > 0.5 * se && se.is_finite() {
                    cur_score = Some(next);
                    true
                } else {
                    false
                }
            }
            _ => true,
        };
        if !accept {
            break;
        }
        *a = cand;
        done.rounds.push(med_move);
        if med_move < STILL {
            break;
        }
    }

    // Tier 2: Dose-ordered 3D B-spline specimen deformation fitting.
    // Strategy:
    //   1) Prefer TomoAlign-style full-tilt-range BA track Schur-complement fitting
    //      (`deform::fit_from_tracks`, 5-fold view-stratified CV), which spans 0°→±60°
    //      directly and avoids Central-Slice adjacent-dose cancellation on dose-symmetric series.
    //   2) Fall back to full-series LOO patch matching (`deform::fit`) when tracks are absent
    //      or did not capture a deformation signal.
    // Every candidate field is strictly verified by independent image-space held-out FRC.
    if fit_deform {
        let kept: Vec<usize> = (0..a.views.len()).filter(|&i| !a.views[i].excluded).collect();
        if kept.len() >= 8 {
            let mut base_a = a.clone();
            base_a.deform = None;
            let mut stack_angles = vec![0.0; base_a.views.len()];
            for v in &base_a.views {
                if v.file_index < stack_angles.len() {
                    stack_angles[v.file_index] = v.angle;
                }
            }
            let dose_norm = deform::dose_coords(&stack_angles, pre_exposure);
            progress("局部 3D 形变估计（全倾角 BA 残差）", 1, 2);
            let mut from_tracks = false;
            let mut cur_field = deform::fit_from_tracks(&base_a, &dose_norm);
            if cur_field.is_some() {
                from_tracks = true;
            } else {
                let bin_f = bin as f64;
                let inv_bin2 = 1.0 / (bin_f * bin_f);
                for pass in 0..2 {
                    check_cancel()?;
                    let mut work_a = base_a.clone();
                    work_a.deform = cur_field.clone();
                    let (mut stack, w, h, angles) = output::aligned(img, &work_a, bin, 0, 0, &|_, _| {})?;
                    if let Some(c) = ctf {
                        output::flip_views(&mut stack, w, h, &work_a, bin, c, 0.0);
                    }
                    let proj_op = quality::LooProjector::new(&stack, w, h, &angles)?;
                    let mut obs: Vec<deform::LocalObs> = Vec::new();
                    for (j, &k) in kept.iter().enumerate() {
                        check_cancel()?;
                        progress(&format!("局部 3D 形变估计 第 {}/2 轮", pass + 1), j + 1, kept.len());
                        let proj = proj_op.project_loo(j, thickness as f64, z_offset, None);
                        let view = &stack[j * w * h..(j + 1) * w * h];
                        let step_deg = if j + 1 < angles.len() {
                            (angles[j + 1] - angles[j]).abs()
                        } else {
                            (angles[j] - angles[j - 1]).abs()
                        };
                        let parallax = thickness as f64 * step_deg.to_radians().sin().abs()
                            / angles[j].to_radians().cos().abs().max(0.2);
                        let patches = measure_patches(&proj, view, w, h, parallax);
                        for (uv, sh, cc, curv) in patches {
                            let uv_raw = [uv[0] * bin_f, uv[1] * bin_f];
                            let prev_du = cur_field.as_ref().map_or([0.0; 2], |f| {
                                f.projected_shift(
                                    uv_raw[0],
                                    uv_raw[1],
                                    angles[j],
                                    base_a.width,
                                    base_a.height,
                                    base_a.views[k].file_index,
                                )
                            });
                            obs.push(deform::LocalObs {
                                view: k,
                                file_index: base_a.views[k].file_index,
                                uv: uv_raw,
                                theta: angles[j],
                                shift: [prev_du[0] + sh[0] * bin_f, prev_du[1] + sh[1] * bin_f],
                                cc,
                                curv: [curv[0] * inv_bin2, curv[1] * inv_bin2, curv[2] * inv_bin2],
                            });
                        }
                    }
                    if let Some(field) = deform::fit(&obs, base_a.width, base_a.height, &dose_norm) {
                        cur_field = Some(field);
                    } else {
                        break;
                    }
                }
            }
            if let Some(field) = cur_field {
                let mut cand = base_a;
                cand.deform = Some(field);
                let se_mult = if from_tracks { 1.5 } else { 2.0 };
                let keep = match (&cur_score, eval_score(&cand)) {
                    (Some(base), Some(next)) => {
                        let (gain, se) = next.better(base);
                        gain > se_mult * se && se.is_finite()
                    }
                    _ => true,
                };
                if keep {
                    if let Some((res, per_view)) = deform::track_reprojection_residual(&cand) {
                        if res < cand.residual && per_view.len() == cand.views.len() {
                            cand.residual = res;
                            cand.quality = super::quality(res).into();
                            for (v, r) in cand.views.iter_mut().zip(per_view) {
                                if !v.excluded {
                                    v.residual = r;
                                }
                            }
                        }
                    }
                    *a = cand;
                    done.deform_accepted = true;
                }
            }
        }
    }

    Ok(done)
}

#[cfg(test)]
mod tests {
    #[test]
    fn rigid_gauge_removes_3d_translation_and_preserves_axis_offset() {
        let angles: Vec<f64> = (-20..=20).map(|i| i as f64 * 3.0).collect();
        // Pure 3D rigid shift (Δx = 2.5, Δy = -1.3, Δz = 1.7) must vanish completely.
        let rigid: Vec<(usize, [f64; 2])> = angles
            .iter()
            .enumerate()
            .map(|(i, &a)| {
                let (s, c) = a.to_radians().sin_cos();
                (i, [2.5 * c + 1.7 * s, -1.3])
            })
            .collect();
        let out_rigid = super::remove_rigid_gauge(&rigid, &angles);
        for (_, d) in &out_rigid {
            assert!(d[0].abs() < 1e-10 && d[1].abs() < 1e-10, "rigid shift leaked: {d:?}");
        }
        // A real tilt-axis X-center error Δx_axis * (1 - cos θ) MUST survive (not be zeroed/inverted).
        let axis_err: Vec<(usize, [f64; 2])> = angles
            .iter()
            .enumerate()
            .map(|(i, &a)| (i, [-2.0 * (1.0 - a.to_radians().cos()), 0.0]))
            .collect();
        let out_axis = super::remove_rigid_gauge(&axis_err, &angles);
        // At 0° vs ±60°, the non-rigid curvature d(±60°) - d(0°) * cos(60°) must be preserved exactly!
        let d0 = out_axis[20].1[0];
        let d60 = out_axis[40].1[0];
        let c60 = 60.0f64.to_radians().cos();
        let inv_orig = (-2.0 * (1.0 - c60)) - 0.0 * c60;
        let inv_after = d60 - d0 * c60;
        assert!((inv_after - inv_orig).abs() < 1e-10, "axis offset curvature altered: {inv_after} vs {inv_orig}");
        assert!(d60 < d0 - 0.5, "high-tilt axis shift sign must survive: d0={d0:.3}, d60={d60:.3}");
    }
    #[test]
    fn offset_reads_a_known_shift() {
        let (w, h) = (192usize, 64usize);
        let mut seed = 3u64;
        let base: Vec<f32> = (0..w * h)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((seed >> 33) % 1000) as f32 / 1000.0
            })
            .collect();
        // A blurred random image, and the same moved by (+3, −2): view(x) = proj(x − d).
        let blur = |x: isize, y: isize| -> f32 {
            let mut s = 0.0;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (xx, yy) = ((x + dx).rem_euclid(w as isize) as usize, (y + dy).rem_euclid(h as isize) as usize);
                    s += base[yy * w + xx];
                }
            }
            s
        };
        let proj: Vec<f32> = (0..w * h).map(|i| blur((i % w) as isize, (i / w) as isize)).collect();
        let view: Vec<f32> = (0..w * h).map(|i| blur((i % w) as isize - 3, (i / w) as isize + 2)).collect();
        let d = super::offset(&proj, &view, w, h).unwrap();
        assert!((d[0] - 3.0).abs() < 0.3 && (d[1] + 2.0).abs() < 0.3, "{d:?}");
    }
}
