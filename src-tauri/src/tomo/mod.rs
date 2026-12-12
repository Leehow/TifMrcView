//! Cryo-ET single-axis alignment and reconstruction (Pro). Published
//! methods: patch tracking / bundle adjustment (Kremer, Mastronarde &
//! McIntosh, J Struct Biol 116, 1996; Mastronarde & Held, 2017), Fourier
//! ramp WBP and simultaneous iterative reconstruction (Gilbert, 1972).
//! This is an independent Rust implementation, not translated software.
//! See geometry for axis conventions, model for gauges, recon for A/Aᵀ.

pub mod auto;
pub mod correlation_gpu;
pub mod ctf;
pub mod dataset;
pub mod deconv;
pub mod deform;
pub mod dual;
pub mod export;
pub mod geometry;
pub mod model;
pub mod neural;
pub mod output;
pub mod physics;
pub mod pipeline;
pub mod quality;
pub mod recon;
pub mod recon_gpu;
pub mod refine;
pub mod select;
pub mod session;
#[cfg(test)]
mod tests;
pub mod track;
pub mod triage;

use crate::image::OpenImage;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use track::{PatchConfig, Tracks};

pub static CANCEL: AtomicBool = AtomicBool::new(false);
pub fn check_cancel() -> Result<()> {
    if CANCEL.load(Ordering::Relaxed) {
        bail!("已取消");
    }
    Ok(())
}
pub fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0
}

pub struct Stack {
    pub w: usize,
    pub h: usize,
    pub views: Vec<Vec<f32>>,
    pub angles: Vec<f64>,
    pub file_order: Vec<usize>,
}

fn default_align_high_precision() -> bool {
    true
}

#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AlignReq {
    pub token: u64,
    #[serde(default)]
    pub c: usize,
    #[serde(default)]
    pub t: usize,
    #[serde(default)]
    pub angles: Vec<f64>,
    pub start: Option<f64>,
    pub step: Option<f64>,
    pub axis: Option<f64>,
    pub bin: usize,
    pub sweep: bool,
    pub patch: Option<PatchConfig>,
    #[serde(default)]
    pub excluded: Vec<usize>,
    /// Shared rotation / tilt / magnification groups; None picks them from the series length.
    #[serde(default)]
    pub groups: Option<model::Groups>,
    /// Reuse measured contours when only exclusions change.
    pub previous: Option<Alignment>,
    /// High-precision 3D refinement (1D-LOO + BA 3D B-spline + holdout-gated Tier 3A; default: true).
    #[serde(default = "default_align_high_precision")]
    pub high_precision: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct View {
    pub file_index: usize,
    pub angle: f64,
    pub residual: f64,
    pub shift: [f64; 2],
    pub mag: f64,
    /// In-plane rotation added to the axis (°).
    #[serde(default)]
    pub rotation: f64,
    /// Refined tilt angle (°), used for reconstruction.
    #[serde(default)]
    pub tilt: f64,
    /// Explicitly distinguishes a refined tilt of 0.0° from legacy unset tilt.
    #[serde(default)]
    pub tilt_set: bool,
    pub cc: f64,
    pub contours: usize,
    pub flagged: bool,
    pub excluded: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Alignment {
    pub width: usize,
    pub height: usize,
    pub bin: usize,
    pub axis: f64,
    pub patch: PatchConfig,
    pub residual: f64,
    pub quality: String,
    pub views: Vec<View>,
    pub tracks: Tracks,
    pub ms: f64,
    /// Added to every view's tilt to level the specimen (°), IMOD's OFFSET:
    /// a lamella milled at an angle lies flat in the tomogram.
    #[serde(default)]
    pub tilt_offset: f64,
    /// Optional dose-ordered 3D B-spline specimen deformation field (Tier 2).
    #[serde(default)]
    pub deform: Option<deform::Field>,
}

impl View {
    /// The refined tilt angle (alignments saved before refinement have none).
    pub fn refined(&self) -> f64 {
        if self.tilt_set || self.tilt != 0.0 { self.tilt } else { self.angle }
    }
}

impl Alignment {
    /// Projects a 3D specimen point `[x, y, z]` (centered raw pixels) into
    /// centered raw image coordinates of view `view_idx` (index into `self.views`),
    /// applying rigid pose, per-view rotation/tilt/mag, and optional 3D deformation.
    pub fn project_raw(&self, view_idx: usize, xyz: [f64; 3]) -> [f64; 2] {
        let v = &self.views[view_idx];
        let mut p3 = xyz;
        if let Some(df) = &self.deform {
            let xi = (xyz[0] / (self.width as f64 * 0.5).max(1.0)).clamp(-1.0, 1.0);
            let eta = (xyz[1] / (self.height as f64 * 0.5).max(1.0)).clamp(-1.0, 1.0);
            let d = df.displacement(xi, eta, df.dose_of(v.file_index));
            p3[0] += d[0];
            p3[1] += d[1];
            p3[2] += d[2];
        }
        let (st, ct) = v.refined().to_radians().sin_cos();
        let u = [ct * p3[0] + st * p3[2], p3[1]];
        let r = geometry::rotation(self.axis + v.rotation);
        [
            v.mag * (r[0][0] * u[0] + r[0][1] * u[1]) + v.shift[0],
            v.mag * (r[1][0] * u[0] + r[1][1] * u[1]) + v.shift[1],
        ]
    }
}

pub fn quality(r: f64) -> &'static str {
    if r < 3.0 {
        "<3 px"
    } else if r < 4.0 {
        "3–4 px"
    } else if r < 7.0 {
        "4–7 px"
    } else if r < 10.0 {
        "7–10 px"
    } else if r < 15.0 {
        "10–15 px"
    } else {
        ">15 px"
    }
}
pub fn validate_bin(bin: usize) -> Result<()> {
    if ![1, 2, 4, 8, 16].contains(&bin) {
        bail!("binning 必须为 1/2/4/8/16");
    }
    Ok(())
}

pub fn read_stack(
    img: &Arc<OpenImage>,
    c: usize,
    t: usize,
    bin: usize,
    angles: &[f64],
) -> Result<Stack> {
    validate_bin(bin)?;
    let info = img.info();
    if c >= info.size_c
        || t >= info.size_t
        || angles.len() != info.size_z
        || angles.len() < 3
        || angles.iter().any(|a| !a.is_finite() || a.abs() >= 89.5)
    {
        bail!("层数、通道或倾转角无效（倾角需在 ±89.5° 内）");
    }
    let (w, h) = (info.width / bin, info.height / bin);
    if w.min(h) < 16 || w.saturating_mul(h).saturating_mul(angles.len()) > 1 << 29 {
        bail!("计算叠层过大或过小，请调整 binning");
    }
    let mut order: Vec<usize> = (0..angles.len()).collect();
    order.sort_by(|&a, &b| angles[a].total_cmp(&angles[b]));
    let mut views = Vec::with_capacity(order.len());
    for &z in &order {
        check_cancel()?;
        let (page, sample) = info.locate(c, z, t);
        let p = img.page(page)?;
        let p = &p[sample.min(p.len() - 1)];
        let mut v = vec![0.0; w * h];
        let rem_x = info.width - w * bin;
        let rem_y = info.height - h * bin;
        let ox = rem_x / 2;
        let oy = rem_y / 2;
        let half_x = rem_x % 2 == 1;
        let half_y = rem_y % 2 == 1;
        use rayon::prelude::*;
        v.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            let y0 = oy + y * bin;
            for (x, o) in row.iter_mut().enumerate() {
                let x0 = ox + x * bin;
                let mut sum = 0.0;
                if !half_x && !half_y {
                    for dy in 0..bin {
                        let base = (y0 + dy) * p.w + x0;
                        for dx in 0..bin {
                            sum += p.data.get_f64(base + dx);
                        }
                    }
                } else {
                    // Exact centered box integration when width - w*bin or height - h*bin
                    // is odd, matching `output::aligned_flipped` to 0.0 px.
                    let x_end = if half_x { bin + 1 } else { bin };
                    let y_end = if half_y { bin + 1 } else { bin };
                    for dy in 0..y_end {
                        let wy = if !half_y {
                            1.0
                        } else if dy == 0 || dy == bin {
                            0.5
                        } else {
                            1.0
                        };
                        let yy = (y0 + dy).min(p.h - 1);
                        let base = yy * p.w;
                        for dx in 0..x_end {
                            let wx = if !half_x {
                                1.0
                            } else if dx == 0 || dx == bin {
                                0.5
                            } else {
                                1.0
                            };
                            let xx = (x0 + dx).min(p.w - 1);
                            sum += (wx * wy) * p.data.get_f64(base + xx);
                        }
                    }
                }
                *o = (sum / (bin * bin) as f64) as f32;
            }
        });
        if v.iter().any(|v| !v.is_finite()) {
            bail!("输入含 NaN/Inf，无法对齐");
        }
        views.push(v);
    }
    Ok(Stack {
        w,
        h,
        views,
        angles: order.iter().map(|&i| angles[i]).collect(),
        file_order: order,
    })
}

fn filtered_tracks(tr: &Tracks, order: &[usize], excluded: &[usize]) -> Result<Tracks> {
    if tr.points > 4096
        || tr.cc.len() != order.len()
        || tr.counts.len() != order.len()
        || tr.observations.iter().any(|o| {
            o.point >= tr.points
                || o.view >= order.len()
                || !o.cc.is_finite()
                || !(0.0..=1.0).contains(&o.cc)
                || o.xy.iter().any(|v| !v.is_finite())
        })
    {
        bail!("轮廓数据无效");
    }
    let mut tr = tr.clone();
    tr.observations
        .retain(|o| !excluded.contains(&order[o.view]));
    let mut lengths = vec![0usize; tr.points];
    for o in &tr.observations {
        lengths[o.point] += 1;
    }
    let minimum = (order.len() / 4).max(3);
    tr.observations.retain(|o| lengths[o.point] >= minimum);
    let mut per_view = vec![0usize; order.len()];
    let mut active = vec![false; tr.points];
    for o in &tr.observations {
        per_view[o.view] += 1;
        active[o.point] = true;
    }
    tr.edges.retain(|e| {
        e.point < tr.points
            && active[e.point]
            && e.a < order.len()
            && e.b < order.len()
            && !excluded.contains(&order[e.a])
            && !excluded.contains(&order[e.b])
            && e.cc.is_finite()
            && (0.0..=1.0).contains(&e.cc)
            && e.pa.iter().all(|v| v.is_finite())
            && e.pb.iter().all(|v| v.is_finite())
    });
    let included = order.iter().filter(|i| !excluded.contains(i)).count();
    let covered = per_view
        .iter()
        .enumerate()
        .filter(|(i, n)| !excluded.contains(&order[*i]) && **n >= 4)
        .count();
    if active.iter().filter(|&&v| v).count() < 4 || 4 * covered < 3 * included {
        bail!("长轮廓或视图覆盖不足，无法比较该 patch 配置");
    }
    Ok(tr)
}

pub fn align(
    img: &Arc<OpenImage>,
    req: &AlignReq,
    progress: &(dyn Fn(usize, usize) + Sync),
) -> Result<Alignment> {
    let now = std::time::Instant::now();
    let manual = !req.angles.is_empty() || (req.start.is_some() && req.step.is_some());
    let meta = match geometry::metadata(&img.info().path, img.info().size_z) {
        Ok(meta) => meta,
        Err(_) if manual => geometry::Metadata::default(),
        Err(e) => return Err(e),
    };
    let angles = if !req.angles.is_empty() {
        req.angles.clone()
    } else if let (Some(start), Some(step)) = (req.start, req.step) {
        (0..img.info().size_z)
            .map(|i| start + step * i as f64)
            .collect()
    } else {
        meta.angles
    };
    let axis = req.axis.or(meta.axis).unwrap_or(90.0);
    if !axis.is_finite() {
        bail!("倾转轴角无效");
    }
    let bin = if req.bin == 0 {
        auto_bin(img.info().width, img.info().height)
    } else {
        req.bin
    };
    validate_bin(bin)?;
    let info = img.info();
    if req.c >= info.size_c
        || req.t >= info.size_t
        || angles.len() != info.size_z
        || angles.len() < 3
        || angles.iter().any(|a| !a.is_finite() || a.abs() >= 89.5)
    {
        bail!("层数、通道或倾转角无效（倾角需在 ±89.5° 内）");
    }
    let mut file_order: Vec<usize> = (0..angles.len()).collect();
    file_order.sort_by(|&a, &b| angles[a].total_cmp(&angles[b]));
    let sorted_angles: Vec<f64> = file_order.iter().map(|&i| angles[i]).collect();
    let groups = req.groups.unwrap_or_else(|| model::Groups::default_for(sorted_angles.len()));
    if file_order
        .iter()
        .filter(|i| !req.excluded.contains(i))
        .count()
        < 3
    {
        bail!("至少保留三个倾角");
    }
    let (mut chosen, mut tracks, mut solution);
    if let Some(prev) = &req.previous {
        if prev.bin != bin
            || prev.width != info.width
            || prev.height != info.height
            || prev.views.len() != sorted_angles.len()
            || prev
                .views
                .iter()
                .zip(&file_order)
                .any(|(v, &i)| v.file_index != i || (v.angle - angles[i]).abs() > 1e-8)
        {
            bail!("原对齐与输入几何不一致，请重新对齐");
        }
        chosen = prev.patch;
        tracks = prev.tracks.clone();
        let fit = filtered_tracks(&tracks, &file_order, &req.excluded)?;
        // Always start from rigid solve so the grouped plausibility gate below
        // is enforced consistently on re-solves as well as fresh alignments.
        solution = model::solve(&fit, &sorted_angles, prev.axis, model::Groups::NONE)?;
    } else {
        let st = read_stack(img, req.c, req.t, bin, &angles)?;
        chosen = req
            .patch
            .unwrap_or_else(|| PatchConfig::default_for(st.w, st.h));
        // Starting axes: the one asked for, or the mdoc's, under every
        // convention met in practice (a mirror, see geometry; and mdocs
        // rewritten by the CryoET Data Portal give IMOD's angle, 90° on:
        // EMPIAR-10164 aligns at its own, 10000/TS_026 only at 90° on);
        // else a coarse turn through 180°. The lowest residual wins.
        let variants = |a: f64| -> Vec<f64> {
            let wrap = |v: f64| (v + 180.0).rem_euclid(360.0) - 180.0;
            vec![a, wrap(a + 90.0), -a, wrap(-(a + 90.0))]
        };
        let starts: Vec<f64> = match (req.axis, meta.axis) {
            (Some(a), _) if req.sweep => variants(a),
            (Some(a), _) => vec![a],
            (None, Some(a)) if req.sweep => variants(a),
            (None, Some(a)) => vec![a],
            (None, None) if req.sweep => (0..12).map(|i| i as f64 * 15.0).collect(),
            (None, None) => vec![axis],
        };
        // The search compares rigid fits (axis and shifts only): with the
        // shared groups free, a wrong axis can be partly absorbed by
        // rotations and magnifications and look better than it is. A mirror
        // fits as well as the true axis (the residual cannot tell a
        // tomogram's hand), so a later start must fit clearly better to win:
        // the earlier, unmirrored readings keep the hand.
        let mut best: Option<(Tracks, model::Solution)> = None;
        for result in axis_trials(&st, &starts, chosen, &req.excluded, req.sweep, progress) {
            check_cancel()?;
            match result {
                Ok(r) if best.as_ref().is_none_or(|b| r.1.residual < 0.9 * b.1.residual) => best = Some(r),
                Ok(_) => {}
                Err(e) if CANCEL.load(Ordering::Relaxed) => return Err(e),
                Err(_) => {}
            }
        }
        (tracks, solution) = best.ok_or_else(|| anyhow::anyhow!("各起始轴角都无法对齐，请检查倾转角或手动给出轴角"))?;
        if req.sweep {
            let fixed_axis = solution.axis;
            let opts = track::TrackOpts { excluded: &req.excluded, ..Default::default() };
            for patch in PatchConfig::candidates(st.w, st.h) {
                check_cancel()?;
                let tr = match track::track_with(&st, fixed_axis, patch, &opts, progress) {
                    Ok(tr) => tr,
                    Err(_) if !CANCEL.load(Ordering::Relaxed) => continue,
                    Err(e) => return Err(e),
                };
                let Ok(fit) = filtered_tracks(&tr, &st.file_order, &req.excluded) else {
                    continue;
                };
                if fit.observations.len() < 12 || contours(&fit) < 12 {
                    continue;
                }
                let s = model::solve_joint(&fit, &st.angles, fixed_axis, model::Groups::NONE)?;
                if s.residual < solution.residual {
                    solution = s;
                    chosen = patch;
                    tracks = tr;
                }
            }
        }
        // One pass of model-predicted re-tracking around the rigid solution eliminates
        // chaining drift and initial-axis compression bias.
        if let Ok(re_tr) = track::retrack_from_solution(
            &st,
            &solution,
            chosen,
            &track::TrackOpts { excluded: &req.excluded, ..Default::default() },
            progress,
        ) {
            if let Ok(re_fit) = filtered_tracks(&re_tr, &st.file_order, &req.excluded) {
                if let Ok(re_sol) = model::solve_joint(&re_fit, &st.angles, solution.axis, model::Groups::NONE) {
                    if re_sol.residual <= solution.residual * 1.05 {
                        tracks = re_tr;
                        solution = re_sol;
                    }
                }
            }
        }
    }
    if groups != model::Groups::NONE {
        // Smooth spline refinement of the rigid fit; kept only when it lowers
        // both residual and DOF-corrected GCV while staying inside physical bounds.
        let fit = filtered_tracks(&tracks, &file_order, &req.excluded)?;
        let refined = model::solve(&fit, &sorted_angles, solution.axis, groups)?;
        if refined.residual < solution.residual
            && (refined.gcv <= solution.gcv * 1.02 || refined.residual < 0.92 * solution.residual)
            && model::plausible(&refined)
        {
            solution = refined;
        } else {
            eprintln!(
                "tomo: spline refinement not used (res {:.3} vs rigid {:.3}, gcv {:.3} vs {:.3})",
                refined.residual, solution.residual, refined.gcv, solution.gcv
            );
        }
    }
    let med = median(
        &solution
            .per_view
            .iter()
            .enumerate()
            .filter(|(i, _)| !req.excluded.contains(&file_order[*i]))
            .map(|(_, v)| *v)
            .collect::<Vec<_>>(),
    );
    let med_count = median(&tracks.counts.iter().map(|&n| n as f64).collect::<Vec<_>>());
    let med_cc = median(&tracks.cc);
    let views = (0..sorted_angles.len())
        .map(|i| View {
            file_index: file_order[i],
            angle: sorted_angles[i],
            residual: solution.per_view[i] * bin as f64,
            shift: solution.shifts[i].map(|v| v * bin as f64),
            mag: solution.magnifications[i],
            rotation: solution.rotations[i],
            tilt: sorted_angles[i] + solution.tilts[i],
            tilt_set: true,
            cc: tracks.cc[i],
            contours: tracks.counts[i],
            flagged: solution.per_view[i] > (3.0 * med).max(0.5)
                || (tracks.counts[i] as f64) < (med_count * 0.25).max(4.0)
                || tracks.cc[i] < med_cc * 0.4,
            excluded: req.excluded.contains(&file_order[i]),
        })
        .collect();
    let residual = solution.residual * bin as f64;
    Ok(Alignment {
        width: info.width,
        height: info.height,
        bin,
        axis: solution.axis,
        patch: chosen,
        residual,
        quality: quality(residual).into(),
        views,
        tracks,
        ms: now.elapsed().as_secs_f64() * 1e3,
        tilt_offset: 0.0,
        deform: None,
    })
}

/// Independent axis hypotheses share the existing bounded Rayon pool.
/// Indexed collection preserves start order: handedness/tie decisions below
/// must not depend on which hypothesis finishes first. At most four live
/// tracks bound patch tensors/scratch; the image stack is borrowed once.
fn axis_trials(
    st: &Stack, starts: &[f64], patch: PatchConfig, excluded: &[usize],
    automatic: bool, progress: &(dyn Fn(usize,usize)+Sync),
) -> Vec<Result<(Tracks,model::Solution)>> {
    if starts.len() <= 1 {
        return starts.iter().map(|&axis|track_and_solve(st,axis,patch,excluded,automatic,progress)).collect();
    }
    use rayon::prelude::*;
    let completed=std::sync::Mutex::new(0usize);
    progress(0,starts.len());
    let width=rayon::current_num_threads().clamp(1,4);
    crate::compute::cpu_stage("倾转轴角搜索与几何拟合", &format!("{} 个独立候选，共享线程池并行度 {}；patch 相关单独记录 CPU/GPU", starts.len(), width));
    let mut results=Vec::with_capacity(starts.len());
    let compute_context = crate::compute::context();
    for batch in starts.chunks(width) {
        let batch:Vec<_>=batch.par_iter().map(|&axis| crate::compute::with_context(compute_context.clone(), || {
            let result=check_cancel().and_then(|_|track_and_solve(st,axis,patch,excluded,automatic,&|_,_|{}));
            let mut done=completed.lock().unwrap();
            *done+=1;
            progress(*done,starts.len());
            result
        })).collect();
        results.extend(batch);
        if CANCEL.load(Ordering::Relaxed) {break;}
    }
    results
}

/// Re-measure at the updated axis: compression depends on that axis, so
/// profiling one frozen contour set alone can preserve initial-angle bias.
pub fn track_and_solve(
    st: &Stack,
    axis: f64,
    patch: PatchConfig,
    excluded: &[usize],
    automatic: bool,
    progress: &(dyn Fn(usize, usize) + Sync),
) -> Result<(Tracks, model::Solution)> {
    track_and_solve_plane(st, axis, patch, excluded, track::Plane::default(), automatic, progress)
}

/// Plane-aware tracking + joint-LM solve (used when early specimen levelling
/// provides pretilt / y-slope / thickness before final tracking).
pub fn track_and_solve_plane(
    st: &Stack,
    axis: f64,
    patch: PatchConfig,
    excluded: &[usize],
    plane: track::Plane,
    automatic: bool,
    progress: &(dyn Fn(usize, usize) + Sync),
) -> Result<(Tracks, model::Solution)> {
    let opts = track::TrackOpts { excluded, plane, ..Default::default() };
    let mut tr = track::track_with(st, axis, patch, &opts, progress)?;
    let fit = filtered_tracks(&tr, &st.file_order, excluded)?;
    let groups = model::Groups::NONE;
    let mut s = if automatic {
        model::sweep(&fit, &st.angles, axis, groups)?
    } else {
        model::solve(&fit, &st.angles, axis, groups)?
    };
    if automatic && (s.axis - axis).abs() > 0.2 {
        let current = s.axis;
        tr = track::retrack_from_solution(st, &s, patch, &opts, progress)
            .or_else(|_| track::track_with(st, current, patch, &opts, progress))?;
        let fit = filtered_tracks(&tr, &st.file_order, excluded)?;
        s = model::refine(&fit, &st.angles, current, groups)?;
    }
    Ok((tr, s))
}

/// Contours that take part in a fit.
fn contours(tr: &Tracks) -> usize {
    let mut seen = vec![false; tr.points];
    for o in &tr.observations {
        seen[o.point] = true;
    }
    seen.iter().filter(|&&v| v).count()
}

/// Closest supported bin to a 1024-pixel geometric-mean working side; zero is UI auto.
pub fn auto_bin(w: usize, h: usize) -> usize {
    let side = (w as f64 * h as f64).sqrt();
    [1usize, 2, 4, 8]
        .into_iter()
        .min_by(|&a, &b| {
            ((side / a as f64 / 1075.0).ln().abs())
                .total_cmp(&((side / b as f64 / 1075.0).ln().abs()))
        })
        .unwrap()
}
