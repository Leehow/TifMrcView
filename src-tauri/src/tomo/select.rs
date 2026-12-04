//! Choices judged by the tomogram they give (`quality::held_out_views`),
//! in batches: every candidate move of a batch is scored against the same
//! held-out views, the best is kept only when it beats the current choice
//! by more than `Cfg::sigma` (2) standard errors of the paired difference, and the
//! next batch starts from it; a batch with no such move ends the search.
//! A batch tries several moves, so one may clear that bar by chance: the
//! winner is scored again on other held-out views and kept only if it still
//! wins there (`confirmed`).
//! Residuals alone mislead: on EMPIAR-10988 TS_026 the alignment with the
//! lowest residual (1.14 px) gave the worst tomogram.

use super::{dataset::Dataset, quality, Alignment};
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
fn confirmed(img: &std::sync::Arc<crate::image::OpenImage>, d: &Dataset, base: &Alignment, cand: &Alignment, used: &[usize], depth: usize, cfg: &Cfg) -> Result<bool> {
    let ctf = d.ctf.as_ref().map(|c| (c, &d.optics, d.optics.pixel_a.unwrap_or(1.0)));
    let mut avoid = used.to_vec();
    avoid.extend(cand.views.iter().filter(|v| v.excluded).map(|v| v.file_index));
    let other = quality::spread_views(base, cfg.held, &avoid);
    let b = quality::held_out_views(img, base, ctf, cfg.bin, depth, 0.0, &other)?;
    let (gain, se) = quality::held_out_views(img, cand, ctf, cfg.bin, depth, 0.0, &other)?.better(&b);
    Ok(gain > se)
}

/// The numbers of the search (`tmv tomo --select-…`; the program's own
/// are `Cfg::default()`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cfg {
    /// Most views tried for leaving out.
    pub candidates: usize,
    /// Bin of the quick tomograms the score is taken on.
    pub bin: usize,
    /// A candidate must beat the current choice by this many standard errors.
    pub sigma: f64,
    /// Views held out of the reconstruction and used to score it.
    pub held: usize,
}

impl Default for Cfg {
    fn default() -> Self {
        Cfg { candidates: 6, bin: 8, sigma: 2.0, held: 6 }
    }
}

/// The patch layout for tracking, judged by the tomogram rather than by
/// the residual: the alignment's own and the other standard layouts
/// (`PatchConfig::candidates`), tracked at the alignment's axis and scored
/// as one batch; another layout replaces the current one only when it is
/// clearly better.
pub fn choose_patches(img: &std::sync::Arc<crate::image::OpenImage>, d: &Dataset, a: &Alignment, progress: &(dyn Fn(&str, usize, usize) + Sync), cfg: &Cfg) -> Result<(Alignment, Vec<Batch>)> {
    let ctf = d.ctf.as_ref().map(|c| (c, &d.optics, d.optics.pixel_a.unwrap_or(1.0)));
    let px = d.optics.pixel_a.unwrap_or(1.0);
    let depth = ((6000.0 / (px * cfg.bin as f64)).ceil() as usize).clamp(16, 512);
    let held = quality::spread_views(a, cfg.held, &[]);
    let score = |al: &Alignment| quality::held_out_views(img, al, ctf, cfg.bin, depth, 0.0, &held);
    let base = score(a)?;
    let excluded: Vec<usize> = a.views.iter().filter(|v| v.excluded).map(|v| v.file_index).collect();
    let layouts: Vec<super::track::PatchConfig> = super::track::PatchConfig::candidates(a.width / a.bin, a.height / a.bin).into_iter().filter(|p| *p != a.patch).collect();
    let mut moves = vec![];
    let mut best: Option<(Alignment, f64)> = None;
    for (i, &p) in layouts.iter().enumerate() {
        super::check_cancel()?;
        progress(super::steps::TILES, i, layouts.len());
        let req = super::AlignReq { token: 0, c: 0, t: 0, angles: d.angles.clone(), start: None, step: None, axis: Some(a.axis), bin: a.bin, sweep: false, patch: Some(p), excluded: excluded.clone(), groups: None, previous: None };
        let Ok(al) = super::align(img, &req, &|_, _| {}) else { continue };
        let (gain, se) = score(&al)?.better(&base);
        moves.push((format!("{}x{}/{}", p.nx, p.ny, p.size), gain, se));
        if gain > cfg.sigma * se && best.as_ref().is_none_or(|b| gain > b.1) {
            best = Some((al, gain));
        }
    }
    if let Some(b) = &best {
        if !confirmed(img, d, a, &b.0, &held, depth, cfg)? {
            best = None;
        }
    }
    let kept = best.as_ref().map(|b| moves.iter().find(|m| m.1 == b.1).unwrap().0.clone());
    let batch = Batch { base: base.frc, moves, kept };
    Ok((best.map_or_else(|| a.clone(), |b| b.0), vec![batch]))
}

/// Leaves out views that make the tomogram worse: the views fitting the
/// alignment worst (residual above 1.5 × the median, at most `Cfg::candidates`),
/// each tried alone per batch on the alignment's own tracks.
pub fn exclude_views(img: &std::sync::Arc<crate::image::OpenImage>, d: &Dataset, a: &Alignment, progress: &(dyn Fn(&str, usize, usize) + Sync), cfg: &Cfg) -> Result<(Alignment, Vec<Batch>)> {
    let ctf = d.ctf.as_ref().map(|c| (c, &d.optics, d.optics.pixel_a.unwrap_or(1.0)));
    let px = d.optics.pixel_a.unwrap_or(1.0);
    let depth = ((6000.0 / (px * cfg.bin as f64)).ceil() as usize).clamp(16, 512);
    let mut residuals: Vec<f64> = a.views.iter().filter(|v| !v.excluded).map(|v| v.residual).collect();
    residuals.sort_by(f64::total_cmp);
    let median = residuals[residuals.len() / 2];
    // Not the views the user asked to keep.
    let mut worst: Vec<&super::View> = a.views.iter().filter(|v| !v.excluded && v.residual > 1.5 * median && d.picks.get(&v.file_index) != Some(&true)).collect();
    worst.sort_by(|x, y| y.residual.total_cmp(&x.residual));
    let mut candidates: Vec<usize> = worst.iter().take(cfg.candidates).map(|v| v.file_index).collect();
    let mut current = a.clone();
    let mut batches = vec![];
    if candidates.is_empty() {
        return Ok((current, batches));
    }
    let held = quality::spread_views(a, cfg.held, &candidates);
    let score = |al: &Alignment| quality::held_out_views(img, al, ctf, cfg.bin, depth, 0.0, &held);
    let mut base = score(&current)?;
    let mut done = 0;
    while !candidates.is_empty() {
        let mut moves = vec![];
        let mut best: Option<(usize, Alignment, quality::HeldOut, f64)> = None;
        for (i, &c) in candidates.iter().enumerate() {
            super::check_cancel()?;
            progress(super::steps::VIEWS, done, done + candidates.len() - i);
            done += 1;
            let mut excluded: Vec<usize> = current.views.iter().filter(|v| v.excluded).map(|v| v.file_index).collect();
            excluded.push(c);
            let req = super::AlignReq { token: 0, c: 0, t: 0, angles: d.angles.clone(), start: None, step: None, axis: Some(current.axis), bin: current.bin, sweep: false, patch: Some(current.patch), excluded, groups: None, previous: Some(current.clone()) };
            let Ok(al) = super::align(img, &req, &|_, _| {}) else { continue };
            let s = score(&al)?;
            let (gain, se) = s.better(&base);
            let angle = a.views.iter().find(|v| v.file_index == c).map_or(0.0, |v| v.angle);
            moves.push((format!("{} {angle:+.0}°", super::notes::LEAVE_OUT), gain, se));
            if gain > cfg.sigma * se && best.as_ref().is_none_or(|b| gain > b.3) {
                best = Some((c, al, s, gain));
            }
        }
        if let Some(b) = &best {
            if !confirmed(img, d, &current, &b.1, &held, depth, cfg)? {
                best = None;
            }
        }
        let kept = best.as_ref().map(|b| moves.iter().find(|m| m.1 == b.3).unwrap().0.clone());
        batches.push(Batch { base: base.frc, moves, kept });
        let Some((c, al, s, _)) = best else { break };
        candidates.retain(|&x| x != c);
        current = al;
        base = s;
    }
    Ok((current, batches))
}
