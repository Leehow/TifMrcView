//! Choices judged by the tomogram they give (`quality::held_out_views`),
//! in batches: every candidate move of a batch is scored against the same
//! held-out views via exact 1D-operator LOO reprojection and coherent-wedge
//! FRC, the best is kept only when it beats the current choice by more than
//! twice the standard error of the paired difference, and confirmed on a
//! disjoint set of held-out views.
//!
//! For view exclusion, candidate bad views are surfaced by BOTH high bundle
//! adjustment residual AND low per-view self-LOO coherent-wedge FRC (detrended
//! against cos θ so steep tilts are not falsely flagged), giving N× higher SNR
//! for spotting damaged/dark/contaminated views.

use super::{dataset::Dataset, median, quality, Alignment};
use anyhow::Result;
use serde::Serialize;

/// One batch: each candidate's gain over the current choice and its error.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Batch {
    pub base: f64,
    pub moves: Vec<(String, f64, f64)>,
    pub kept: Option<String>,
}

/// Whether `cand` beats `base` on held-out views other than `used` too.
fn confirmed(
    img: &std::sync::Arc<crate::image::OpenImage>,
    d: &Dataset,
    base: &Alignment,
    cand: &Alignment,
    used: &[usize],
    depth: usize,
    z_offset: f64,
) -> Result<bool> {
    let ctf = d.ctf.as_ref().map(|c| (c, &d.optics, d.optics.pixel_a.unwrap_or(1.0)));
    let mut avoid = used.to_vec();
    avoid.extend(cand.views.iter().filter(|v| v.excluded).map(|v| v.file_index));
    let other = quality::spread_views(base, 6, &avoid);
    if other.len() < 2 {
        return Ok(false);
    }
    let b = quality::held_out_views(img, base, ctf, BIN, depth, z_offset, &other)?;
    let (gain, se) = quality::held_out_views(img, cand, ctf, BIN, depth, z_offset, &other)?.better(&b);
    Ok(gain > se && se.is_finite())
}

/// Most views tried for leaving out.
const CANDIDATES: usize = 8;
/// Bin of the quick projections the score is taken on.
const BIN: usize = 8;

/// Default slab depth (binned pixels at `BIN`) when early specimen thickness is not yet known:
/// 300 nm (typical lamella / thin cell edge) instead of unlevelled 600 nm, avoiding excessive
/// k_u coherence attenuation.
fn default_depth(px: f64) -> usize {
    ((3000.0 / (px * BIN as f64)).ceil() as usize).clamp(16, 256)
}

/// The patch layout for tracking, judged by held-out coherent-wedge FRC rather
/// than by tracking residual alone.
pub fn choose_patches(
    img: &std::sync::Arc<crate::image::OpenImage>,
    d: &Dataset,
    a: &Alignment,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<(Alignment, Vec<Batch>)> {
    let px = d.optics.pixel_a.unwrap_or(1.0);
    choose_patches_slab(img, d, a, default_depth(px), 0.0, progress)
}

pub fn choose_patches_slab(
    img: &std::sync::Arc<crate::image::OpenImage>,
    d: &Dataset,
    a: &Alignment,
    depth: usize,
    z_offset: f64,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<(Alignment, Vec<Batch>)> {
    let ctf = d.ctf.as_ref().map(|c| (c, &d.optics, d.optics.pixel_a.unwrap_or(1.0)));
    let held = quality::spread_views(a, 6, &[]);
    if held.len() < 2 {
        return Ok((a.clone(), vec![]));
    }
    let score = |al: &Alignment| quality::held_out_views(img, al, ctf, BIN, depth, z_offset, &held);
    let base = score(a)?;
    let excluded: Vec<usize> = a.views.iter().filter(|v| v.excluded).map(|v| v.file_index).collect();
    let layouts: Vec<super::track::PatchConfig> = super::track::PatchConfig::candidates(a.width / a.bin, a.height / a.bin)
        .into_iter()
        .filter(|p| *p != a.patch)
        .collect();
    let mut moves = vec![];
    let mut best: Option<(Alignment, f64)> = None;
    for (i, &p) in layouts.iter().enumerate() {
        super::check_cancel()?;
        progress("挑选图块", i, layouts.len());
        let req = super::AlignReq {
            token: 0,
            c: 0,
            t: 0,
            angles: d.angles.clone(),
            start: None,
            step: None,
            axis: Some(a.axis),
            bin: a.bin,
            sweep: false,
            patch: Some(p),
            excluded: excluded.clone(),
            groups: None,
            previous: None,
            high_precision: false,
        };
        let Ok(al) = super::align(img, &req, &|_, _| {}) else { continue };
        let (gain, se) = score(&al)?.better(&base);
        moves.push((format!("{}x{}/{}", p.nx, p.ny, p.size), gain, se));
        if gain > 2.0 * se && se.is_finite() && best.as_ref().is_none_or(|b| gain > b.1) {
            best = Some((al, gain));
        }
    }
    if let Some(b) = &best {
        if !confirmed(img, d, a, &b.0, &held, depth, z_offset)? {
            best = None;
        }
    }
    let kept = best
        .as_ref()
        .and_then(|b| moves.iter().find(|m| (m.1 - b.1).abs() < 1e-12).map(|m| m.0.clone()));
    let batch = Batch { base: base.frc, moves, kept };
    Ok((best.map_or_else(|| a.clone(), |b| b.0), vec![batch]))
}

/// Leaves out views that make the tomogram worse: candidates come from BOTH
/// high bundle-adjustment residuals and low self-LOO coherent-wedge FRC
/// (detrended against cos θ), each confirmed by paired held-out CV.
pub fn exclude_views(
    img: &std::sync::Arc<crate::image::OpenImage>,
    d: &Dataset,
    a: &Alignment,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<(Alignment, Vec<Batch>)> {
    let px = d.optics.pixel_a.unwrap_or(1.0);
    exclude_views_slab(img, d, a, default_depth(px), 0.0, progress)
}

pub fn exclude_views_slab(
    img: &std::sync::Arc<crate::image::OpenImage>,
    d: &Dataset,
    a: &Alignment,
    depth: usize,
    z_offset: f64,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<(Alignment, Vec<Batch>)> {
    let ctf = d.ctf.as_ref().map(|c| (c, &d.optics, d.optics.pixel_a.unwrap_or(1.0)));
    let kept_views: Vec<&super::View> = a.views.iter().filter(|v| !v.excluded).collect();
    if kept_views.len() < 6 {
        return Ok((a.clone(), vec![]));
    }

    // 1) Residual-based candidates (> 1.5 × median), skipping user-pinned views.
    let residuals: Vec<f64> = kept_views.iter().map(|v| v.residual).collect();
    let med_res = median(&residuals);
    let mut ranked: Vec<(usize, f64)> = kept_views
        .iter()
        .filter(|v| med_res > 0.0 && v.residual > 1.5 * med_res && d.picks.get(&v.file_index) != Some(&true))
        .map(|v| (v.file_index, v.residual / med_res.max(1e-9)))
        .collect();

    // 2) Self-LOO coherent-wedge FRC candidates (detrended by cos θ so steep views are judged fairly).
    if let Ok(loo) = quality::per_view_loo_scores(img, a, ctf, BIN, depth, z_offset) {
        if loo.len() >= 6 {
            let norm: Vec<(usize, f64)> = loo
                .iter()
                .map(|&(fi, ang, f)| (fi, f / ang.to_radians().cos().abs().max(0.35)))
                .collect();
            let vals: Vec<f64> = norm.iter().map(|v| v.1).collect();
            let med = median(&vals);
            let devs: Vec<f64> = vals.iter().map(|v| (v - med).abs()).collect();
            let mad = (median(&devs) * 1.4826).max(0.01);
            for (fi, nv) in norm {
                if d.picks.get(&fi) == Some(&true) {
                    continue;
                }
                let z = (med - nv) / mad;
                if z > 2.2 {
                    if let Some(entry) = ranked.iter_mut().find(|e| e.0 == fi) {
                        entry.1 = entry.1.max(z);
                    } else {
                        ranked.push((fi, z));
                    }
                }
            }
        }
    }

    ranked.sort_by(|x, y| y.1.total_cmp(&x.1));
    let mut candidates: Vec<usize> = ranked.into_iter().take(CANDIDATES).map(|e| e.0).collect();
    let mut current = a.clone();
    let mut batches = vec![];
    if candidates.is_empty() {
        return Ok((current, batches));
    }
    let held = quality::spread_views(a, 6, &candidates);
    if held.len() < 2 {
        return Ok((current, batches));
    }
    let score = |al: &Alignment| quality::held_out_views(img, al, ctf, BIN, depth, z_offset, &held);
    let mut base = score(&current)?;
    let mut done = 0;
    while !candidates.is_empty() {
        let mut moves = vec![];
        let mut best: Option<(usize, Alignment, quality::HeldOut, f64)> = None;
        for (i, &c) in candidates.iter().enumerate() {
            super::check_cancel()?;
            progress("挑选倾角", done, done + candidates.len() - i);
            done += 1;
            let mut excluded: Vec<usize> = current.views.iter().filter(|v| v.excluded).map(|v| v.file_index).collect();
            excluded.push(c);
            let req = super::AlignReq {
                token: 0,
                c: 0,
                t: 0,
                angles: d.angles.clone(),
                start: None,
                step: None,
                axis: Some(current.axis),
                bin: current.bin,
                sweep: false,
                patch: Some(current.patch),
                excluded,
                groups: None,
                previous: Some(current.clone()),
                high_precision: false,
            };
            let Ok(al) = super::align(img, &req, &|_, _| {}) else { continue };
            let s = score(&al)?;
            let (gain, se) = s.better(&base);
            let angle = a.views.iter().find(|v| v.file_index == c).map_or(0.0, |v| v.angle);
            moves.push((format!("去掉 {angle:+.0}°"), gain, se));
            if gain > 2.0 * se && se.is_finite() && best.as_ref().is_none_or(|b| gain > b.3) {
                best = Some((c, al, s, gain));
            }
        }
        if let Some(b) = &best {
            if !confirmed(img, d, &current, &b.1, &held, depth, z_offset)? {
                best = None;
            }
        }
        let kept = best
            .as_ref()
            .and_then(|b| moves.iter().find(|m| (m.1 - b.3).abs() < 1e-12).map(|m| m.0.clone()));
        batches.push(Batch { base: base.frc, moves, kept });
        let Some((c, al, s, _)) = best else { break };
        candidates.retain(|&x| x != c);
        current = al;
        base = s;
    }
    Ok((current, batches))
}
