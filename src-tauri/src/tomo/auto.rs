//! One-button reconstruction: everything the steps do, with the choices
//! made for the user. What it picks was measured on real data with held-out
//! projections (`quality`, examples/cryoet_quality.rs): views left out of
//! the reconstruction, projected back and compared with the measured view.
//!
//! - Alignment and CTF run when the dataset has none yet.
//! - What it makes depends on what the tomogram is for (`Purpose`):
//!   - survey: a quick look at the 3D shape, about 18 Å per voxel, SART
//!     with phase flipping and the deconvolution; no learned steps.
//!   - display (default): as clear as possible, about 9 Å per voxel,
//!     Noise2Noise, the deconvolution and missing-wedge correction, which
//!     always runs to the end however long it takes on this computer's GPU
//!     (about 45 min on a 16 GB desktop card; an M1 Max takes hours) and
//!     however little memory it has (`bigbuf`): the user would rather wait
//!     than have it skipped. Without a GPU it does not run, and says so.
//!   - STA: the high resolution kept for subtomogram averaging, about
//!     4.5 Å per voxel, linear steps only (nothing learned or filtered that
//!     would change the high frequencies), and a RELION 5 folder beside
//!     the stack to go on with. Beside it a second, clear tomogram (twice
//!     the voxel size, denoised and deconvolved) to look at and find
//!     particles on, with the exact map between the two (`Look`).
//! - Levelling and thickness (`level`): a quick bin-8 reconstruction twice
//!   as thick as likely shows where the specimen is (detail varies there,
//!   empty ice and vacuum do not); a lamella milled at an angle is laid
//!   flat at the reconstruction stage (tilt offset, depth slope along Y),
//!   and the tomogram covers the specimen with a margin, centred on it.
//! - Reconstruction: SART, 3 rounds, with phase flipping. On EMPIAR-10045
//!   it reached 36 Å by held-out FRC against 45 Å for plain WBP and 38 Å
//!   for phase-flipped WBP at bin 4 (the same order at bin 2), at a third
//!   of SIRT's time. 3D CTF made no measurable difference at these
//!   samplings, so it is left out.
//! - Display tomograms end with membrane segmentation (`crate::membrane`)
//!   into the tomogram's label map, when the user has picked the model.
//! - Noise2Noise on the even/odd half tomograms when motion correction made
//!   them (else on neighbouring sections), then the Wiener-like
//!   deconvolution of Warp and IsoNet (`deconv`), which restores the low
//!   resolution contrast. This is also the display fallback when the wedge
//!   step cannot run (no GPU: it says so). With halves, wedge training
//!   uses the original independent reconstructions; its result is kept as
//!   the network gave it, without the deconvolution, and comes with a check
//!   on tilt views kept back (`dataset::WedgeTrust`).

use super::{check_cancel, dataset::Dataset, output, pipeline, recon};
pub use super::dataset::Look;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

/// The parts of the one pipeline the user ticked in 「三维重构」. What each
/// does, in which order and with which settings stays the program's choice;
/// none ticked is the fast tomogram.
/// - `fine_align`: the held-out choice of patch layout and the views left
///   out because they make the tomogram worse (`select`).
/// - `denoise`: Noise2Noise on the even/odd halves (else neighbouring sections).
/// - `wedge`: missing-wedge correction, run to the end however slow. With
///   halves it trains on them and denoises as it goes, so Noise2Noise is not
///   run as well.
/// - `flatten`: a lamella milled at an angle is laid flat; without it the
///   thickness and depth of the specimen are still found, nothing is turned.
/// Fixed: the deconvolution always runs (cheap, restores the low-resolution
/// contrast); about 9 Å voxels when any of the first three is ticked, else
/// about 18 Å; halves are reconstructed when denoise or wedge needs them.
/// Denoising algorithm used by `Steps.denoise`.
#[derive(Clone, Copy, Deserialize, Serialize, Default, PartialEq, Eq, Debug)]
#[serde(rename_all = "lowercase")]
pub enum DenoiseMethod {
    /// Unified zero-phase 3D self-supervised / zero-shot cryo-ET denoiser (68k params).
    #[default]
    IcoSym,
    /// Legacy slice-wise 2D Noise2Noise U-Net.
    N2n,
}

#[derive(Clone, Copy, Deserialize, Serialize, Default, PartialEq, Eq, Debug)]
#[serde(rename_all = "camelCase", default)]
pub struct Steps {
    pub fine_align: bool,
    pub denoise: bool,
    pub wedge: bool,
    pub flatten: bool,
    /// The binning the user chose (1, 2, 4, 8 or 16 stack pixels per voxel);
    /// None: the program's (about 9 Å with the clearing steps, else 18 Å).
    pub bin: Option<usize>,
    /// Which denoiser to run when `denoise` is enabled (`icosym` default, or `n2n`).
    pub denoise_method: DenoiseMethod,
}

impl Steps {
    pub const ALL: Steps = Steps { fine_align: true, denoise: true, wedge: true, flatten: true, bin: None, denoise_method: DenoiseMethod::IcoSym };
    /// Steps worth the finer voxels.
    fn clear(self) -> bool {
        self.fine_align || self.denoise || self.wedge
    }
    /// From `align,icosym,n2n,wedge,flat` (the CLI's `--steps`; empty: none).
    pub fn parse(list: &str) -> Result<Steps> {
        let mut s = Steps::default();
        for w in list.split([',', ' ']).map(str::trim).filter(|w| !w.is_empty()) {
            match w {
                "align" | "fine-align" => s.fine_align = true,
                "icosym" | "icosym3d" | "denoise" => {
                    s.denoise = true;
                    s.denoise_method = DenoiseMethod::IcoSym;
                }
                "n2n" => {
                    s.denoise = true;
                    s.denoise_method = DenoiseMethod::N2n;
                }
                "wedge" => s.wedge = true,
                w if w.starts_with("bin") => {
                    let b: usize = w.trim_start_matches("bin").trim_start_matches(['=', ':']).parse().map_err(|_| anyhow::anyhow!("--steps {w}: bin1, bin2, bin4, bin8 or bin16"))?;
                    super::validate_bin(b)?;
                    s.bin = Some(b);
                }
                "flat" | "flatten" => s.flatten = true,
                "none" | "fast" => {}
                _ => bail!("--steps {w}: use align, icosym, n2n, wedge, flat (comma separated) or none"),
            }
        }
        Ok(s)
    }
}

/// What the tomogram is for.
#[derive(Clone, Copy, Deserialize, Default, PartialEq, Debug)]
#[serde(rename_all = "camelCase")]
pub enum Purpose {
    /// The quick tomogram of the first pass: no steps but flattening.
    Survey,
    /// As clear as possible: every step.
    #[default]
    Display,
    Sta,
    /// The steps the user ticked (`{"custom": {...}}`); saved as "display".
    Custom(Steps),
}

impl Purpose {
    pub fn name(self) -> &'static str {
        match self {
            Purpose::Survey => "survey",
            Purpose::Display | Purpose::Custom(_) => "display",
            Purpose::Sta => "sta",
        }
    }
    /// The steps this purpose runs (STA's own course is decided in `run`).
    pub fn steps(self) -> Steps {
        match self {
            Purpose::Survey => Steps { flatten: true, ..Steps::default() },
            Purpose::Display => Steps::ALL,
            Purpose::Sta => Steps { fine_align: true, flatten: true, ..Steps::default() },
            Purpose::Custom(s) => s,
        }
    }
    /// Output voxel size aimed at, Å.
    pub(crate) fn voxel(self) -> f64 {
        match self {
            Purpose::Sta => 4.5,
            p if p.steps().clear() => 9.0,
            _ => 18.0,
        }
    }
}

fn default_high_precision() -> bool {
    true
}

#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct AutoReq {
    /// Pixel size of the stack, Å, when neither the file nor the mdoc has it.
    pub pixel_a: Option<f64>,
    pub purpose: Purpose,
    /// Start over even when the dataset has an alignment and CTF.
    pub fresh: bool,
    /// End a display tomogram with membrane segmentation (when the user has
    /// picked the model). Not by default: it takes several times as long as
    /// everything before it, and has its own button.
    pub membranes: bool,
    /// Optional `.icosym` model path for ~2s Zero-Shot denoising in the pipeline.
    pub denoise_model: Option<String>,
    /// Enable holdout-gated Tier-3A differentiable 3D half-set alignment refinement (default: true).
    #[serde(default = "default_high_precision")]
    pub high_precision: bool,
}

impl Default for AutoReq {
    fn default() -> Self {
        Self {
            pixel_a: None,
            purpose: Purpose::default(),
            fresh: false,
            membranes: false,
            denoise_model: None,
            high_precision: true,
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AutoResult {
    /// The tomogram to look at.
    pub path: String,
    pub raw: String,
    /// STA: the clear companion of `raw` to look at and pick on (`path` is
    /// then the raw tomogram too), and how its voxels map onto `raw`'s.
    pub look: Option<Look>,
    /// The RELION 5 folder (for STA).
    pub relion: Option<String>,
    /// The label map with the membranes (material "膜"), beside `path`.
    pub labels: Option<String>,
    /// Something the user should know about the result.
    pub note: Option<String>,
    /// What was done after the reconstruction, in words ("精对齐", "N2N 降噪", …).
    pub done: Vec<String>,
    /// Seconds each step took, in order.
    pub timings: Vec<(String, f64)>,
    /// The batches that chose which views to leave out.
    pub selection: Vec<super::select::Batch>,
    /// How far the specimen was turned to lie flat (°): about Y (the
    /// alignment's whole tilt offset, also when an earlier run did the
    /// turning) and about X (the depth slope along Y, found afresh each run).
    pub levelled: [f64; 2],
    pub bin: usize,
    pub thickness: usize,
    pub residual: f64,
    pub defocus_um: f64,
    pub ms: f64,
}

/// Processed display volumes are not independent halves. Use the original
/// reconstruction's observations when available, without relabelling them
/// as halves of the processed image.
pub(super) fn display_wedge_source<'a>(d: &Dataset, raw: &'a str, display: &'a str) -> (&'a str, bool) {
    let paired = d.tomograms.iter().find(|t| t.path == raw).and_then(|t| t.halves.as_ref())
        .is_some_and(|p| p.iter().all(|p| std::path::Path::new(p).exists()));
    (if paired { raw } else { display }, paired)
}
/// Most pixels a binned view may have.
const MAX_PIXELS: f64 = 4.2e6;

/// The binning (1 to 16; 16 for super-resolution frames) closest to `voxel` Å, within `MAX_PIXELS`.
pub fn output_bin(w: usize, h: usize, pixel_a: f64, voxel: f64) -> usize {
    [1usize, 2, 4, 8, 16]
        .into_iter()
        .filter(|&b| (w * h) as f64 / (b * b) as f64 <= MAX_PIXELS || b == 16)
        .min_by(|&a, &b| ((pixel_a * a as f64) / voxel).ln().abs().total_cmp(&((pixel_a * b as f64) / voxel).ln().abs()))
        .unwrap()
}

pub fn run(dev: &burn::tensor::Device, d: &mut Dataset, req: &AutoReq, progress: pipeline::Progress) -> Result<AutoResult> {
    let now = std::time::Instant::now();
    let img = pipeline::open(&d.stack)?;
    let (w, h) = (img.info().width, img.info().height);
    if let Some(px) = req.pixel_a.filter(|p| *p > 0.0) {
        d.optics.pixel_a = Some(px);
    }
    let px = match d.optics.pixel_a.or_else(|| img.info().pixel_size.is_some().then(|| crate::align::pixel_a(img.info()))) {
        Some(p) => p,
        None => bail!("不知道像素大小：请填写像素大小（Å）"),
    };
    d.optics.pixel_a = Some(px);
    if d.angles.len() != img.info().size_z || d.angles.len() < 3 {
        bail!("没有找到倾转角（.mdoc / .tlt / .rawtlt），请在高级设置里给出起始角和步长");
    }
    // Membranes are segmented at the end of a display tomogram when the
    // user has picked the MemBrain-seg model (the app asks beforehand).
    let sta = req.purpose == Purpose::Sta;
    let st = req.purpose.steps();
    let membranes = req.membranes && !sta && st.clear() && crate::membrane::model_path().is_some();
    let bin = match st.bin.filter(|b| super::validate_bin(*b).is_ok()) {
        Some(b) if req.purpose != Purpose::Survey && req.purpose != Purpose::Sta => b,
        _ => output_bin(w, h, px, req.purpose.voxel()),
    };
    let halves = (sta || st.denoise || st.wedge) && d.even.is_some() && d.odd.is_some();
    // With halves the wedge step trains on them and denoises as it goes.
    let wedge_denoises = st.wedge && halves;
    let n2n = !sta && st.denoise && !wedge_denoises;
    // Each step's own counter restarts; the label says which step of all.
    let total = match req.purpose {
        Purpose::Sta if 2 * bin <= 16 => 8,
        Purpose::Sta => 5,
        _ => 5 + n2n as usize + st.wedge as usize + membranes as usize,
    };
    // When each step was first and last heard from, for `timings` (steps
    // can overlap).
    let heard = std::sync::Mutex::new(Vec::<(usize, String, std::time::Instant, std::time::Instant)>::new());
    let stage = |k: usize| {
        let heard = &heard;
        move |label: &str, i: usize, n: usize| {
            let now = std::time::Instant::now();
            let mut h = heard.lock().unwrap();
            match h.iter_mut().find(|e| e.0 == k) {
                Some(e) => e.3 = now,
                None => h.push((k, label.split(['：', ' ']).next().unwrap_or(label).to_string(), now, now)),
            }
            drop(h);
            progress(&format!("第 {k}/{total} 步 · {label}"), i, n)
        }
    };
    if req.fresh {
        d.alignment = None;
        d.ctf = None;
    }
    let params = crate::ctf::Params {
        voltage_kv: d.optics.kv,
        cs_mm: d.optics.cs_mm,
        amp_contrast: d.optics.amplitude,
        pixel_a: px,
        res_low_a: 30.0,
        res_high_a: (2.5 * px).max(5.0),
        df_min_a: 5000.0,
        df_max_a: 80000.0,
        max_astig_a: 2000.0,
        phase: false,
        backend: None,
    };
    // What each view shows on its own (`triage`): a stack that did not come
    // from this program's motion correction is looked at here.
    if d.checks.len() != d.angles.len() {
        super::triage::survey(&img, d)?;
        d.save()?;
    }
    // The views left out before anything is measured on them: the ones
    // that show nothing usable, and the user's own choice.
    let out = super::triage::excluded(d);
    if d.angles.len() - out.len() < 3 {
        bail!("能用的图不到三张，无法重构");
    }
    // Whether the views' geometry changes in this run: older tomograms then
    // no longer sit on the alignment (`stale`).
    let mut moved = false;
    // An alignment made with other views than these: fewer views now go
    // on from its tracks, a view taken back in is tracked again.
    if let Some(a) = d.alignment.clone() {
        let mut have: Vec<usize> = a.views.iter().filter(|v| v.excluded).map(|v| v.file_index).collect();
        have.sort_unstable();
        if have != out {
            let grown = have.iter().all(|z| out.contains(z));
            let again = super::AlignReq { token: 0, c: 0, t: 0, angles: d.angles.clone(), start: None, step: None, axis: Some(a.axis), bin: a.bin, sweep: false, patch: Some(a.patch), excluded: out.clone(), groups: None, previous: grown.then_some(a), high_precision: false };
            d.alignment = Some(super::align(&img, &again, &|i, n| stage(1)("倾转对齐", i, n))?);
            d.aligned = None;
            moved = true;
            d.fine_aligned = None;
            d.save()?;
        }
    }
    let fresh_alignment = d.alignment.is_none();
    moved |= fresh_alignment;
    if fresh_alignment {
        d.fine_aligned = None;
    }
    let align_req = super::AlignReq { token: 0, c: 0, t: 0, angles: d.angles.clone(), start: None, step: None, axis: d.axis_hint, bin: 0, sweep: true, patch: None, excluded: out, groups: None, previous: None, high_precision: false };
    match (d.alignment.is_none(), d.ctf.is_none()) {
        // With the acquisition's axis known, the CTF does not wait for the
        // alignment: both run at once (the CTF on a copy of the dataset).
        (true, true) if d.axis_hint.is_some() => {
            let hint = d.axis_hint.unwrap();
            let mut copy = d.clone();
            let (a, c) = std::thread::scope(|s| {
                let c = s.spawn(|| pipeline::ctf(&mut copy, &params, 512, &stage(2)));
                let a = super::align(&img, &align_req, &|i, n| stage(1)("倾转对齐", i, n));
                (a, c.join().unwrap_or_else(|_| Err(anyhow::anyhow!("CTF 拟合线程崩溃"))))
            });
            let aligned = a?;
            let fitted_ctf = c?;
            d.alignment = Some(aligned);
            // Reconcile concurrent CTF if alignment flipped the axis convention (e.g. 90°).
            let axis_diff = {
                let diff = (d.alignment.as_ref().unwrap().axis - hint).rem_euclid(180.0);
                diff.min(180.0 - diff)
            };
            if axis_diff > 3.0 {
                eprintln!(
                    "tomo: aligned axis {:.2}° differs from hint {:.2}° by {:.2}°; refitting CTF",
                    d.alignment.as_ref().unwrap().axis,
                    hint,
                    axis_diff
                );
                pipeline::ctf(d, &params, 512, &stage(2))?;
            } else {
                d.ctf = Some(fitted_ctf);
                d.save()?;
            }
        }
        (need_align, need_ctf) => {
            if need_align {
                d.alignment = Some(super::align(&img, &align_req, &|i, n| stage(1)("倾转对齐", i, n))?);
                d.save()?;
            }
            check_cancel()?;
            if need_ctf {
                pipeline::ctf(d, &params, 512, &stage(2))?;
            }
        }
    }
    check_cancel()?;
    // Early rough specimen slab probe + tilted-plane re-tracking + CV patch/view selection +
    // Tier-2 LOO-gated 3D deformation + optional Tier-3A differentiable 3D half-set NCC (`精对齐`).
    let mut selection = vec![];
    let mut done = vec![];
    let out_now = |d: &Dataset| -> Vec<usize> { d.alignment.as_ref().map(|a| a.views.iter().filter(|v| v.excluded).map(|v| v.file_index).collect()).unwrap_or_default() };
    if st.fine_align && d.fine_aligned.as_ref() == Some(&out_now(d)) {
        done.push("精对齐".to_string());
    } else if st.fine_align {
        done.push("精对齐".to_string());
        let probe_bin = 8usize;
        let rough = probe_slab(&img, d.alignment.as_ref().unwrap(), px, probe_bin, &stage(3)).ok();
        if let Some(rp) = rough {
            let tilt_x_deg = -rp.sx.atan().to_degrees();
            if tilt_x_deg.abs() > 3.0 || rp.sy.abs() > 0.04 {
                let base_a = d.alignment.as_ref().unwrap().clone();
                let plane = super::track::Plane {
                    tilt_x_deg,
                    y_slope: rp.sy,
                    thickness_px: rp.thickness as f64 * (probe_bin as f64 / base_a.bin as f64),
                };
                if let Ok(st_tr) = super::read_stack(&img, 0, 0, base_a.bin, &d.angles) {
                    let excluded: Vec<usize> = base_a.views.iter().filter(|v| v.excluded).map(|v| v.file_index).collect();
                    if let Ok((tr, sol)) = super::track_and_solve_plane(
                        &st_tr,
                        base_a.axis,
                        base_a.patch,
                        &excluded,
                        plane,
                        true,
                        &|_, _| {},
                    ) {
                        let groups = super::model::Groups::default_for(st_tr.angles.len());
                        let mut cand_sol = sol;
                        if let Ok(ref_s) = super::model::solve(&tr, &st_tr.angles, cand_sol.axis, groups) {
                            if ref_s.residual < cand_sol.residual
                                && ref_s.gcv <= cand_sol.gcv * 1.02
                                && super::model::plausible(&ref_s)
                            {
                                cand_sol = ref_s;
                            }
                        }
                        let mut cand = base_a.clone();
                        cand.axis = cand_sol.axis;
                        cand.residual = cand_sol.residual * base_a.bin as f64;
                        cand.quality = super::quality(cand.residual).into();
                        cand.tracks = tr;
                        for (i, v) in cand.views.iter_mut().enumerate() {
                            v.residual = cand_sol.per_view[i] * base_a.bin as f64;
                            v.shift = cand_sol.shifts[i].map(|x| x * base_a.bin as f64);
                            v.mag = cand_sol.magnifications[i];
                            v.rotation = cand_sol.rotations[i];
                            v.tilt = st_tr.angles[i] + cand_sol.tilts[i];
                            v.tilt_set = true;
                        }
                        let ctf_ref = d.ctf.as_ref().map(|c| (c, &d.optics, px));
                        let held = super::quality::spread_views(&base_a, 6, &[]);
                        if held.len() >= 2 {
                            if let (Ok(sb), Ok(sc)) = (
                                super::quality::held_out_views(&img, &base_a, ctf_ref, probe_bin, rp.thickness, rp.z_offset, &held),
                                super::quality::held_out_views(&img, &cand, ctf_ref, probe_bin, rp.thickness, rp.z_offset, &held),
                            ) {
                                let (gain, se) = sc.better(&sb);
                                if gain > se && se.is_finite() {
                                    d.alignment = Some(cand);
                                    moved = true;
                                    d.save()?;
                                }
                            }
                        }
                    }
                }
            }
        }
        let (cv_depth, cv_zoff) = rough.map_or(
            (((3000.0 / (px * 8.0)).ceil() as usize).clamp(16, 256), 0.0),
            |rp| (rp.thickness, rp.z_offset),
        );
        let (chosen, batches) =
            super::select::choose_patches_slab(&img, d, d.alignment.as_ref().unwrap(), cv_depth, cv_zoff, &stage(3))?;
        if batches.iter().any(|b| b.kept.is_some()) {
            d.alignment = Some(chosen);
            moved = true;
            d.save()?;
        }
        selection.extend(batches);
        let (picked, batches) =
            super::select::exclude_views_slab(&img, d, d.alignment.as_ref().unwrap(), cv_depth, cv_zoff, &stage(3))?;
        if batches.iter().any(|b| b.kept.is_some()) {
            d.alignment = Some(picked);
            moved = true;
            d.save()?;
        }
        selection.extend(batches);
        // Views this left out are the program's choice like the others:
        // shown to the user, who may take them back.
        let mut noted = false;
        for v in d.alignment.as_ref().unwrap().views.iter().filter(|v| v.excluded) {
            if let Some(c) = d.checks.iter_mut().find(|c| c.z == v.file_index).filter(|c| c.bad.is_none()) {
                if !d.picks.contains_key(&v.file_index) {
                    c.bad = Some("和其他图对不齐，去掉后断层图更清楚".into());
                    noted = true;
                }
            }
        }
        if noted {
            let dropped: Vec<usize> = d.picks.iter().filter(|(_, keep)| !**keep).map(|(z, _)| *z).collect();
            d.verdict = Some(super::triage::verdict(&d.checks, &dropped));
            d.aligned = None;
            d.save()?;
        }

        // Local 1D-operator reprojection matching + LOO-gated Tier-2 3D deformation.
        let ref_bin = output_bin(w, h, px, req.purpose.voxel()).max(4);
        let ref_scale = 8.0 / ref_bin as f64;
        let ref_depth = ((cv_depth as f64 * ref_scale).round() as usize).clamp(16, 512);
        let ref_zoff = cv_zoff * ref_scale;
        let ctf_ref = d.ctf.as_ref().map(|c| (c, &d.optics, px));
        let mut refined_al = d.alignment.clone().unwrap();
        if let Ok(r) = super::refine::refine_with_ctf(
            &img,
            &mut refined_al,
            ctf_ref,
            &d.pre_exposure,
            ref_bin,
            ref_depth,
            ref_zoff,
            2,
            true,
            &stage(3),
        ) {
            if !r.rounds.is_empty() || r.deform_accepted {
                d.alignment = Some(refined_al);
                moved = true;
                d.save()?;
            }
        }
        // Optional High-Precision Mode: holdout-gated Tier-3A differentiable 3D half-set NCC.
        if req.high_precision {
            let mut neural_al = d.alignment.clone().unwrap();
            let ncfg = super::neural::Config {
                mode: super::neural::Mode::DiffHalfNcc,
                bin: ref_bin,
                thickness: ref_depth,
                z_offset: ref_zoff,
                cube: 32,
                patches: 16,
                lbfgs_iters: 20,
                fit_deform: true,
                iterative_anchoring: false,
                deform_reg: 0.002,
                require_holdout_gate: true,
                ..Default::default()
            };
            if let Ok(nr) = super::neural::align_neural(
                dev,
                &img,
                &mut neural_al,
                ctf_ref,
                &d.pre_exposure,
                &ncfg,
                &stage(3),
            ) {
                if nr.accepted {
                    if let Some((res, per_view)) = super::deform::track_reprojection_residual(&neural_al) {
                        if res < neural_al.residual && per_view.len() == neural_al.views.len() {
                            neural_al.residual = res;
                            neural_al.quality = super::quality(res).into();
                            for (v, r) in neural_al.views.iter_mut().zip(per_view) {
                                if !v.excluded {
                                    v.residual = r;
                                }
                            }
                        }
                    }
                    d.alignment = Some(neural_al);
                    moved = true;
                    d.save()?;
                }
            }
        }
        d.fine_aligned = Some(out_now(d));
        d.save()?;
    }
    check_cancel()?;
    // The aligned views at a small size, for the user to see how well the
    // series aligned (played as a film, the specimen turns about a still axis).
    if fresh_alignment || d.aligned.as_ref().is_none_or(|p| !std::path::Path::new(p).exists()) {
        let small = [4usize, 8, 16].into_iter().find(|b| w.max(h) / b <= 1024).unwrap_or(16);
        let (views, sw, sh, _) = output::aligned(&img, d.alignment.as_ref().unwrap(), small, 0, 0, &|i, n| stage(3)("对齐预览", i, n))?;
        let name = format!("{}_aligned.mrc", std::path::Path::new(&d.stack).file_stem().and_then(|s| s.to_str()).unwrap_or("stack"));
        let file = crate::project_dirs::output_file(&d.stack, crate::project_dirs::TOMOGRAMS, &name).to_string_lossy().into_owned();
        output::write_mrc(&file, &views, [sw, sh, views.len() / (sw * sh)], px * small as f64, false)?;
        d.aligned = Some(file);
        d.save()?;
    }
    check_cancel()?;
    // Not flattened: a turn an earlier flattened run saved is taken back.
    if !st.flatten {
        if let Some(a) = d.alignment.as_mut().filter(|a| a.tilt_offset != 0.0) {
            let t = a.tilt_offset;
            for v in &mut a.views {
                v.tilt = v.refined() - t;
            }
            a.tilt_offset = 0.0;
            moved = true;
            d.save()?;
        }
    }
    let a = d.alignment.clone().unwrap();
    let ctf = d.ctf.clone().unwrap();
    let mut leveled = a.clone();
    let how = if !st.flatten { Flatten::No } else if sta { Flatten::TiltOnly } else { Flatten::Both };
    let place = level_as(&img, &mut leveled, px, bin, how, &stage(3))?;
    if st.flatten && !sta {
        done.push("自动展平".to_string());
    }
    // The alignment's own offset, so a rerun on an alignment levelled before
    // still reports how far the specimen was turned (this run adds none).
    let tilt_offset = leveled.tilt_offset;
    if place.tilt_offset != 0.0 {
        d.alignment = Some(leveled);
        moved = true;
        if let Some(c) = d.ctf.as_mut() {
            c.pretilt_x = place.tilt_offset;
        }
        d.save()?;
    }
    let thickness = place.thickness;
    let out_px_a = px * bin as f64;
    let has_fitted_ctf = d.ctf.as_ref().is_some_and(|c| c.tilts.iter().any(|t| !t.estimated && t.score > 0.05));
    // Default to 3D-CTF phase-flipped WBP at bin2/bin1 (<= 10.0 Å/px) or STA so high-frequency
    // phase contrast & linear transfer are preserved without SART stripe/over-damping bias; keep
    // fast 3-iteration SART only for coarse > 10 Å/px survey/display previews.
    let use_wbp_3d = out_px_a <= 10.0 || req.purpose == Purpose::Sta;
    let params = if use_wbp_3d {
        recon::Params { thickness, method: recon::Method::Wbp, iterations: 1, lambda: 1.0, z_offset: place.z_offset, y_slope: place.y_slope, ..Default::default() }
    } else {
        recon::Params { thickness, method: recon::Method::Sart, iterations: 3, lambda: 0.5, z_offset: place.z_offset, y_slope: place.y_slope, ..Default::default() }
    };
    let step = pipeline::ReconStep { bin, params, halves, phase_flip: true, ctf_3d: use_wbp_3d && has_fitted_ctf, label: None };
    let made = pipeline::reconstruct(d, &step, &stage(4))?;
    let raw = made.paths[0].clone();
    if moved {
        stale(d, &made.paths)?;
    }
    let mut look = None;
    if req.purpose == Purpose::Sta {
        check_cancel()?;
        let (s5, s6, s7) = (stage(5), stage(6), stage(7));
        look = clear_companion(dev, d, &step, &raw, [&s5, &s6, &s7])?;
    }
    let mut path = raw.clone();
    let mut relion = None;
    let mut note = None;
    if !sta {
        // Noise2Noise, the deconvolution, then the missing wedge.
        let mut k = 4;
        let denoise_step = |src: String| -> pipeline::DenoiseStep {
            match st.denoise_method {
                DenoiseMethod::IcoSym => pipeline::DenoiseStep {
                    source: Some(src),
                    steps: 150,
                    method: Some("icosym".into()),
                    model: req.denoise_model.clone(),
                    save_model: None,
                    rh_guard: false,
                },
                DenoiseMethod::N2n => pipeline::DenoiseStep {
                    source: Some(src),
                    steps: 1000,
                    method: Some("n2n".into()),
                    ..Default::default()
                },
            }
        };
        let denoise_label = match st.denoise_method {
            DenoiseMethod::IcoSym => if req.denoise_model.is_some() { "IcoSym-3D 零样本降噪" } else { "IcoSym-3D 降噪" },
            DenoiseMethod::N2n => "N2N 降噪",
        };
        if n2n {
            check_cancel()?;
            k += 1;
            path = pipeline::denoise(dev, d, &denoise_step(path), &stage(k))?.paths.remove(0);
            done.push(denoise_label.to_string());
        }
        check_cancel()?;
        k += 1;
        path = pipeline::deconvolve(d, Some(&path), &stage(k))?.paths.remove(0);
        if st.wedge {
            check_cancel()?;
            k += 1;
            let (source, paired) = display_wedge_source(d, &raw, &path);
            let hybrid_icosym = paired && st.denoise && st.denoise_method == DenoiseMethod::IcoSym;
            let step = pipeline::WedgeStep {
                source: Some(source.to_owned()),
                cfg: None,
                single: false,
                budget_s: None,
                self_wiener: hybrid_icosym,
                hybrid_icosym,
                denoise_model: req.denoise_model.clone(),
            };
            match pipeline::wedge(dev, d, &step, &stage(k)) {
                Ok(mut m) => {
                    // The network's result as it is: no deconvolution
                    // after it (the filter boosts low frequencies the
                    // network has already set, and changes what the check
                    // on the views kept back measured).
                    path = m.paths.remove(0);
                    done.push(if paired && st.denoise { "去缺失楔（同时降噪）" } else { "去缺失楔" }.to_string());
                    // The check's line: 留出倾转验证 FRC ….
                    done.extend(m.note.take().map(|n| n.trim_start_matches("缺失楔补偿：").to_string()));
                }
                Err(e) => match (e.downcast_ref::<pipeline::TooSlow>().map(|slow| format!("这台电脑的 GPU 补缺失楔约需 {:.1} 小时，已跳过（可在高级设置⑤里单独运行）", slow.projected_s / 3600.0)), e.downcast_ref::<pipeline::NoGpu>().map(|_| "这台电脑没有可用的 GPU，缺失楔补偿没有运行（可在有 GPU 的电脑上处理，或通过 SSH 在服务器上运行）".to_string())) {
                    (Some(why), _) | (_, Some(why)) => {
                        note = Some(why);
                        // Denoising was left to the wedge step: done now instead.
                        if st.denoise && wedge_denoises {
                            check_cancel()?;
                            path = pipeline::denoise(dev, d, &denoise_step(raw.clone()), &stage(k))?.paths.remove(0);
                            path = pipeline::deconvolve(d, Some(&path), &stage(k))?.paths.remove(0);
                            done.push(denoise_label.to_string());
                        }
                    }
                    _ => return Err(e),
                },
            }
        }
    }
    let mut labels = None;
    if membranes {
        check_cancel()?;
        // Two of the eight mirrored copies: a quarter of the time (the whole
        // pass took 36 min for a 930 × 960 × 240 tomogram on an M1 Max, of
        // 41 in all), the membranes of a tomogram to show are found as well;
        // the membrane tool itself goes over it with all eight.
        labels = Some(pipeline::membranes_pass(dev, d, Some(&path), crate::membrane::Pass::Copies(2), &stage(total))?.paths.remove(0));
    }
    if req.purpose == Purpose::Sta {
        check_cancel()?;
        // The export makes `<name>_relion5` inside the folder it is given:
        // `4_sta` of the project (beside the stack for an old flat project).
        let stack = std::path::Path::new(&d.stack);
        let parent = &crate::project_dirs::dir_for(&d.stack, crate::project_dirs::STA);
        std::fs::create_dir_all(parent)?;
        let name = stack.file_stem().and_then(|s| s.to_str()).unwrap_or("stack");
        let k = if look.is_some() { 8 } else { 5 };
        super::export::run(d, "relion5", &parent.to_string_lossy(), 1, &|i, n| stage(k)("导出 RELION 5", i, n))?;
        relion = Some(parent.join(format!("{name}_relion5")).to_string_lossy().into_owned());
    }
    let shown = look.as_ref().map_or(path.clone(), |l: &Look| l.path.clone());
    d.made.insert(req.purpose.name().into(), shown);
    if sta {
        d.made_steps.remove(req.purpose.name());
    } else {
        d.made_steps.insert(req.purpose.name().into(), done.clone());
    }
    d.save()?;
    let dfs: Vec<f64> = ctf.tilts.iter().map(|t| 0.5 * (t.df1 + t.df2)).collect();
    let mut sorted = dfs.clone();
    sorted.sort_by(f64::total_cmp);
    let mut heard = heard.into_inner().unwrap();
    heard.sort_by_key(|e| e.0);
    let timings = heard.iter().map(|e| (e.1.clone(), e.3.duration_since(e.2).as_secs_f64())).collect();
    Ok(AutoResult { path, raw, look, relion, labels, note, done, timings, selection, levelled: [tilt_offset, place.y_slope.atan().to_degrees()], bin, thickness, residual: a.residual, defocus_um: sorted[sorted.len() / 2] / 1e4, ms: now.elapsed().as_secs_f64() * 1e3 })
}

/// The tag in the file names of the look tomogram and what is made from it
/// (`<stem>_sart3_b4_flip_look_n2n_deconv.mrc`): the display tomogram at that
/// binning has the same name without it.
pub const LOOK_LABEL: &str = "look";

/// One reconstruction grid along each axis, for `look_map`: voxels of `bin`
/// pixels, `n` of them, and (along Z) the depth offset of the placement.
#[derive(Clone, Copy, Debug)]
pub struct Grid {
    pub bin: usize,
    pub n: [usize; 3],
    pub z_offset: f64,
}

impl Grid {
    /// The grid `reconstruct` makes of a stack `w`×`h` pixels at `bin`.
    pub fn of(w: usize, h: usize, bin: usize, thickness: usize, z_offset: f64) -> Grid {
        Grid { bin, n: [w / bin, h / bin, thickness], z_offset }
    }
}

/// Where the voxels of `look` lie on the grid of `raw`: raw index = scale ×
/// look index + offset, per axis. Derived from the code, not assumed:
/// - `output::aligned` bins by box-averaging `bin`×`bin` stack pixels and
///   crops the odd remainder equally on both sides, so output pixel x of `w`
///   lies at `bin·(x − (w−1)/2)` stack pixels from the image centre; the
///   same along Y.
/// - `recon` sets the volume's X centre `(w−1)/2` and Y row centre on the
///   view's centre, and a section z at depth `z − (Z−1)/2 + z_offset` output
///   pixels, i.e. `bin·(z − (Z−1)/2 + z_offset)` stack pixels.
/// Putting the same physical point on both grids, with k = look.bin/raw.bin:
/// `i_raw = k·(i_look − (n_look−1)/2 + s_look) + (n_raw−1)/2 − s_raw`, where
/// s is `z_offset` along Z and 0 along X and Y. (With the look grid exactly
/// half as large, `n_raw = 2·n_look` and `z_offset` half the raw one, the
/// offset is 0.5 on every axis: look voxel i spans raw voxels 2i and 2i+1.)
pub fn look_map(raw: Grid, look: Grid) -> (f64, [f64; 3]) {
    let k = look.bin as f64 / raw.bin as f64;
    let offset = std::array::from_fn(|a| {
        let (s_raw, s_look) = if a == 2 { (raw.z_offset, look.z_offset) } else { (0.0, 0.0) };
        -k * ((look.n[a] as f64 - 1.0) / 2.0 - s_look) + (raw.n[a] as f64 - 1.0) / 2.0 - s_raw
    });
    (k, offset)
}

/// STA: the clear tomogram to look at and find particles on. The same
/// levelled alignment and placement as the raw one `raw_step` made, at twice
/// the binning (half the thickness and depth offset; `y_slope` unchanged),
/// then Noise2Noise and the deconvolution as the display tomogram gets them;
/// no missing-wedge step, no membranes. `progress` reports the three steps.
/// None when there is no coarser binning (above 16) or the placement
/// has a depth slope (whole-section shifts differ between binnings, so the
/// map would not be exact). The `Look` is saved with the raw tomogram.
fn clear_companion(
    dev: &burn::tensor::Device,
    d: &mut Dataset,
    raw_step: &pipeline::ReconStep,
    raw: &str,
    progress: [pipeline::Progress; 3],
) -> Result<Option<Look>> {
    let Some((made, mut look)) = reconstruct_look(d, raw_step, progress[0])? else { return Ok(None) };
    check_cancel()?;
    let path = pipeline::denoise(dev, d, &pipeline::DenoiseStep { source: Some(made), steps: 150, method: Some("icosym".into()), ..Default::default() }, progress[1])?.paths.remove(0);
    check_cancel()?;
    look.path = pipeline::deconvolve(d, Some(&path), progress[2])?.paths.remove(0);
    attach_look(d, raw, &look)?;
    Ok(Some(look))
}

/// Saves `look` with the raw tomogram's entry in the dataset.
pub fn attach_look(d: &mut Dataset, raw: &str, look: &Look) -> Result<()> {
    if let Some(t) = d.tomograms.iter_mut().find(|t| t.path == raw) {
        t.look = Some(look.clone());
    }
    d.save()
}

/// The reconstruction half of `clear_companion`: the tomogram at twice
/// `raw_step`'s binning with the placement scaled to it, and the `Look`
/// (whose path is that unprocessed tomogram) mapping it onto the raw one.
pub fn reconstruct_look(d: &mut Dataset, raw_step: &pipeline::ReconStep, progress: pipeline::Progress) -> Result<Option<(String, Look)>> {
    let p = &raw_step.params;
    let bin = 2 * raw_step.bin;
    if bin > 16 || p.y_slope != 0.0 {
        return Ok(None);
    }
    let (w, h) = {
        let img = pipeline::open(&d.stack)?;
        (img.info().width, img.info().height)
    };
    let params = recon::Params { thickness: p.thickness.div_ceil(2), z_offset: p.z_offset / 2.0, ..p.clone() };
    let (raw_grid, look_grid) = (Grid::of(w, h, raw_step.bin, p.thickness, p.z_offset), Grid::of(w, h, bin, params.thickness, params.z_offset));
    let step = pipeline::ReconStep { bin, params, halves: raw_step.halves, phase_flip: raw_step.phase_flip, ctf_3d: false, label: Some(LOOK_LABEL.into()) };
    let made = pipeline::reconstruct(d, &step, progress)?;
    let (scale, offset) = look_map(raw_grid, look_grid);
    let path = made.paths[0].clone();
    Ok(Some((path.clone(), Look { path, scale, offset })))
}

/// How the tomogram is placed: thickness and depth offset (output pixels
/// at `bin`), the slope along Y (see `recon::Params::y_slope`) and the tilt
/// offset added to the alignment (°).
#[derive(Clone, Copy, Debug, Default)]
pub struct Placement {
    pub thickness: usize,
    pub z_offset: f64,
    pub y_slope: f64,
    pub tilt_offset: f64,
}

/// Slopes below this (about half a degree) are left alone.
const LEVEL: f64 = 0.009;

/// Levels the specimen and finds its extent, the way the tomoflatten
/// method does it at the reconstruction stage (not by warping a finished
/// tomogram): a quick bin-8 WBP twice as thick as a thick lamella shows
/// where the specimen's band of detail runs; a plane fitted to its centre
/// gives the slope across the tilt axis, removed by adding a tilt offset
/// to the alignment (IMOD's OFFSET), and the slope along it, removed by
/// taking each row deeper or shallower (`y_slope`; not with `level_y`
/// false, for STA, whose RELION export cannot carry it). Checked and
/// repeated on a new probe until both are level; then the tomogram covers
/// the band with a margin, centred on it.
/// How `level_as` may turn the specimen.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Flatten {
    /// Not at all: only its thickness and depth are found.
    No,
    /// About Y (the tilt offset) only, no depth slope (STA's grids).
    TiltOnly,
    Both,
}

/// Older tomograms of `d` (not `made` now) no longer sit on its alignment:
/// their placement is forgotten, so subtomogram averaging asks for a new
/// reconstruction instead of using the wrong geometry.
fn stale(d: &mut Dataset, made: &[String]) -> Result<()> {
    let mut any = false;
    for t in d.tomograms.iter_mut().filter(|t| !made.contains(&t.path) && t.z_offset.is_some()) {
        t.z_offset = None;
        any = true;
    }
    if any {
        d.save()?;
    }
    Ok(())
}

pub fn level(
    img: &std::sync::Arc<crate::image::OpenImage>,
    a: &mut super::Alignment,
    px: f64,
    bin: usize,
    level_y: bool,
    progress: pipeline::Progress,
) -> Result<Placement> {
    level_as(img, a, px, bin, if level_y { Flatten::Both } else { Flatten::TiltOnly }, progress)
}

/// Most the views are turned in all to lay the specimen flat (degrees).
const MOST_TURN: f64 = 20.0;

/// Computes the `[u_lo, u_hi]` non-constant horizontal support of each view in an aligned stack
/// (excluding alignment-shift/rotation constant-filled borders) and returns a `depth × w` boolean
/// mask marking every `(z, x)` voxel whose projection stays strictly inside every view's valid
/// interior by at least `margin` pixels. This eliminates diagonal WBP/SART view-dropout diamond
/// edges from Z-extent and plane estimation on thick/offset lamellae.
fn valid_fov_mask(stack: &[f32], w: usize, h: usize, angles: &[f64], depth: usize, z_offset: f64) -> Option<Vec<bool>> {
    let nv = angles.len();
    if nv == 0 || w < 32 || h < 8 || stack.len() < nv * w * h {
        return None;
    }
    let g = recon::Geometry::new(w, depth, angles, z_offset).ok()?;
    let y0 = h / 4;
    let y1 = (3 * h / 4).max(y0 + 1).min(h);
    let mut bounds: Vec<(f64, f64)> = Vec::with_capacity(nv);
    for v in 0..nv {
        let base = v * w * h;
        // Scan central Y rows to find the strict intersection `[lo, hi]` where EVERY row has
        // non-flat real data (rotated/shifted tilt edges are trapezoidal, so intersection prevents
        // any rotated border edge from leaking into the valid diamond).
        let mut lo = 0usize;
        let mut hi = w - 1;
        let mut seen = false;
        let step_y = ((y1 - y0) / 12).max(1);
        for y in (y0..y1).step_by(step_y) {
            let row = &stack[base + y * w..base + (y + 1) * w];
            let mut l = 0usize;
            while l + 1 < w && (row[l + 1] - row[l]).abs() <= 1e-4 {
                l += 1;
            }
            let mut r = w - 1;
            while r > l && (row[r] - row[r - 1]).abs() <= 1e-4 {
                r -= 1;
            }
            if r > l + 16 {
                lo = lo.max(l);
                hi = hi.min(r);
                seen = true;
            }
        }
        if !seen || lo + 16 >= hi {
            bounds.push((0.0, (w - 1) as f64));
        } else {
            bounds.push((lo as f64, hi as f64));
        }
    }
    // Margin > 4 * sigma(4) so the band_pass kernel never touches a view-dropout step edge.
    let margin = (18.0f64).min(w as f64 * 0.14);
    let mut mask = vec![false; depth * w];
    let mut any_valid = false;
    for k in 0..depth {
        for x in 0..w {
            let mut ok = true;
            for (v, &(ulo, uhi)) in bounds.iter().enumerate() {
                let u = g.detector(v, x, k);
                if u < ulo + margin || u > uhi - margin {
                    ok = false;
                    break;
                }
            }
            mask[k * w + x] = ok;
            any_valid |= ok;
        }
    }
    any_valid.then_some(mask)
}

pub fn level_as(
    img: &std::sync::Arc<crate::image::OpenImage>,
    a: &mut super::Alignment,
    px: f64,
    bin: usize,
    mode: Flatten,
    progress: pipeline::Progress,
) -> Result<Placement> {
    let level_y = mode == Flatten::Both;
    let probe = 8usize.max(bin);
    // 1400 nm (±700 nm) covers thick cellular lamellae even with large eucentric Z offsets
    // and pre-tilt, while `valid_fov_mask` strictly excludes diagonal view-dropout diamond edges.
    let depth = ((14000.0 / (px * probe as f64)).ceil() as usize).clamp(32, 512);
    let mut y_slope = 0.0;
    let mut offset = 0.0;
    let mut z_offset_probe = 0.0;
    let mut round = 0;
    let (vol, w, h, mask) = loop {
        check_cancel()?;
        let (stack, w, h, angles) = output::aligned(img, a, probe, 0, 0, &|i, n| progress("估计厚度和倾斜", i, n))?;
        let mask = valid_fov_mask(&stack, w, h, &angles, depth, z_offset_probe);
        let params = recon::Params { thickness: depth, y_slope, z_offset: z_offset_probe, ..Default::default() };
        let how = pipeline::Build { alignment: a, bin: probe, params: &params, ctf: None, ctf_3d: false };
        let vol = pipeline::volume(&how, stack, w, h, &angles)?;
        round += 1;
        if mode == Flatten::No {
            let (lo, hi) = specimen_extent_masked(&vol, w, h, depth, mask.as_deref());
            let dz = (lo + hi) as f64 / 2.0 - (depth as f64 - 1.0) / 2.0;
            if round == 1 && dz.abs() > 4.0 {
                z_offset_probe += dz;
                continue;
            }
            break (vol, w, h, mask);
        }
        let Some([sx, sy, c]) = plane_masked(&vol, w, h, depth, mask.as_deref()) else { break (vol, w, h, mask) };
        let sy = if level_y { sy } else { 0.0 };
        let dz = c - (depth as f64 - 1.0) / 2.0;
        if (sx.abs() < LEVEL && sy.abs() < LEVEL && dz.abs() < 4.0) || round == 4 {
            break (vol, w, h, mask);
        }
        // The band rises by sx sections per column: turning every view by
        // −atan(sx) lays it flat.
        let turn = -sx.atan().to_degrees();
        // A band fitted on a badly aligned series can slope as steeply as it
        // likes; a specimen is not tilted by more than MOST_TURN, and no view
        // may be turned past the reconstruction's ±89.5°: such a slope is not
        // believed, the views are left as they are.
        let steepest = a.views.iter().map(|v| (v.refined() + turn).abs()).fold(0.0, f64::max);
        if (offset + turn).abs() > MOST_TURN || steepest >= 85.0 {
            if dz.abs() > 4.0 && round == 1 {
                z_offset_probe += dz;
                continue;
            }
            break (vol, w, h, mask);
        }
        for v in &mut a.views {
            v.tilt = v.refined() + turn;
            v.tilt_set = true;
        }
        a.tilt_offset += turn;
        offset += turn;
        y_slope += sy;
        z_offset_probe += dz;
    };
    let (lo, hi) = specimen_extent_masked(&vol, w, h, depth, mask.as_deref());
    let scale = probe as f64 / bin as f64;
    // A margin of a quarter of the extent (at least 20 nm) on each side.
    let margin = ((hi - lo) as f64 / 4.0).max(200.0 / (px * probe as f64));
    let extent = ((hi - lo) as f64 + 2.0 * margin) * scale;
    let thickness = (extent.round() as usize).clamp(32, 2048);
    let centre = (z_offset_probe + ((lo + hi) as f64 / 2.0 - (depth as f64 - 1.0) / 2.0)) * scale;
    Ok(Placement { thickness: thickness.div_ceil(8) * 8, z_offset: centre, y_slope, tilt_offset: offset })
}

/// Rough single-pass specimen slab estimate (`sx`, `sy`, thickness & z_offset at `probe_bin`).
#[derive(Clone, Copy, Debug)]
struct RoughSlab {
    sx: f64,
    sy: f64,
    thickness: usize,
    z_offset: f64,
}

fn probe_slab(
    img: &std::sync::Arc<crate::image::OpenImage>,
    a: &super::Alignment,
    px: f64,
    probe: usize,
    progress: pipeline::Progress,
) -> Result<RoughSlab> {
    let depth = ((6000.0 / (px * probe as f64)).ceil() as usize).clamp(16, 512);
    let (stack, w, h, angles) = output::aligned(img, a, probe, 0, 0, &|i, n| progress("预估样品平面", i, n))?;
    let params = recon::Params { thickness: depth, ..Default::default() };
    let how = pipeline::Build { alignment: a, bin: probe, params: &params, ctf: None, ctf_3d: false };
    let vol = pipeline::volume(&how, stack, w, h, &angles)?;
    let [sx, sy, _] = plane(&vol, w, h, depth).unwrap_or([0.0; 3]);
    let (lo, hi) = specimen_extent(&vol, w, h, depth);
    let margin = ((hi - lo) as f64 / 4.0).max(200.0 / (px * probe as f64));
    let thickness = (((hi - lo) as f64 + 2.0 * margin).round() as usize).clamp(16, depth);
    let z_offset = (lo + hi) as f64 / 2.0 - (depth as f64 - 1.0) / 2.0;
    Ok(RoughSlab { sx, sy, thickness, z_offset })
}

/// Computes the specimen's robust intensity scale across the whole volume (90th
/// percentile of per-section MADNs) so outlier clipping never clips normal tilted
/// specimen structure on mostly-empty upper/lower slices.
fn volume_scale(vol: &[f32], w: usize, h: usize, z: usize) -> f64 {
    let plane = w * h;
    if plane < 16 || z == 0 {
        return f64::INFINITY;
    }
    let step = (plane / 1024).max(1);
    let mut madns: Vec<f64> = (0..z)
        .map(|k| {
            let s = &vol[k * plane..(k + 1) * plane];
            let mut samp: Vec<f64> = s.iter().step_by(step).map(|&v| v as f64).collect();
            samp.sort_by(f64::total_cmp);
            let med = samp[samp.len() / 2];
            let mut devs: Vec<f64> = samp.iter().map(|v| (v - med).abs()).collect();
            devs.sort_by(f64::total_cmp);
            devs[devs.len() / 2] * 1.4826
        })
        .collect();
    madns.sort_by(f64::total_cmp);
    let p90 = madns[(madns.len() * 9) / 10];
    p90.max(1e-6)
}

/// Clips extreme high-density outliers (> 8 specimen MADN from section median, e.g.
/// surface crystalline ice or gold beads) before band-passing.
fn clip_outliers(s: &[f32], specimen_madn: f64) -> Vec<f32> {
    if s.len() < 16 || !specimen_madn.is_finite() {
        return s.to_vec();
    }
    let step = (s.len() / 1024).max(1);
    let mut samp: Vec<f64> = s.iter().step_by(step).map(|&v| v as f64).collect();
    samp.sort_by(f64::total_cmp);
    let med = samp[samp.len() / 2];
    let lo = (med - 8.0 * specimen_madn) as f32;
    let hi = (med + 8.0 * specimen_madn) as f32;
    s.iter().map(|&v| v.clamp(lo, hi)).collect()
}

/// Band-pass of one section (Gaussian σ 1 minus σ 4 pixels): particle-sized
/// detail, neither pixel noise nor slow shading.
fn band_pass(s: &[f32], w: usize, h: usize, specimen_madn: f64) -> Vec<f32> {
    let s = clip_outliers(s, specimen_madn);
    let blur = |s: &[f32], sigma: f32| -> Vec<f32> {
        let r = (3.0 * sigma).ceil() as isize;
        let k: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).collect();
        let sum: f32 = k.iter().sum();
        let pass = |src: &[f32], dx: isize, dy: isize| -> Vec<f32> {
            (0..w * h)
                .map(|p| {
                    let (x, y) = ((p % w) as isize, (p / w) as isize);
                    k.iter().enumerate().map(|(j, kk)| {
                        let o = j as isize - r;
                        let (xx, yy) = ((x + o * dx).clamp(0, w as isize - 1), (y + o * dy).clamp(0, h as isize - 1));
                        kk * src[yy as usize * w + xx as usize]
                    }).sum::<f32>() / sum
                })
                .collect()
        };
        pass(&pass(s, 1, 0), 0, 1)
    };
    let (a, b) = (blur(&s, 1.0), blur(&s, 4.0));
    a.iter().zip(&b).map(|(a, b)| a - b).collect()
}

/// The plane z = sx·x + sy·y + c (sections, x and y in pixels from the
/// centre) through the middle of the specimen's band of detail: per block
/// of the view, the depth profile of band-passed power, its band taken
/// where it stands clearly above the quiet sections and its centre
/// weighted by the excess; blocks without a clear band are left out, and
/// the fit drops blocks far off it (local structure) twice.
pub fn plane(vol: &[f32], w: usize, h: usize, z: usize) -> Option<[f64; 3]> {
    plane_masked(vol, w, h, z, None)
}

fn plane_masked(vol: &[f32], w: usize, h: usize, z: usize, valid_xz: Option<&[bool]>) -> Option<[f64; 3]> {
    use rayon::prelude::*;
    let plane = w * h;
    let scale = volume_scale(vol, w, h, z);
    let power: Vec<Vec<f32>> = (0..z)
        .into_par_iter()
        .map(|k| band_pass(&vol[k * plane..(k + 1) * plane], w, h, scale).into_iter().map(|v| v * v).collect())
        .collect();
    // About 12 blocks along the longer side, at least 16 pixels each.
    let side = (w.max(h) / 12).max(16);
    let (nx, ny) = ((w / side).max(1), (h / side).max(1));
    let mut points = Vec::new();
    let bx_range = if nx >= 5 { 1..(nx - 1) } else { 0..nx };
    for by in 0..ny {
        for bx in bx_range.clone() {
            let (x0, x1, y0, y1) = (bx * w / nx, (bx + 1) * w / nx, by * h / ny, (by + 1) * h / ny);
            // Collect only depths where the entire block stays inside the all-views valid FOV.
            let valid_ks: Vec<usize> = match valid_xz {
                Some(mask) => (0..z)
                    .filter(|&k| (x0..x1).all(|x| mask[k * w + x]))
                    .collect(),
                None => (0..z).collect(),
            };
            let nz_v = valid_ks.len();
            if nz_v < 12 {
                continue;
            }
            let raw: Vec<f64> = valid_ks
                .iter()
                .map(|&k| {
                    let p = &power[k];
                    (y0..y1).map(|y| p[y * w + x0..y * w + x1].iter().map(|&v| v as f64).sum::<f64>()).sum::<f64>()
                })
                .collect();
            let prof: Vec<f64> = (0..nz_v).map(|i| {
                let r = &raw[i.saturating_sub(2)..(i + 3).min(nz_v)];
                r.iter().sum::<f64>() / r.len() as f64
            }).collect();
            let mut sorted = prof.clone();
            sorted.sort_by(f64::total_cmp);
            // Quiet baseline from the lower 30% tail so thick cellular lamellae filling >50% of Z
            // never pull the baseline inside the specimen.
            let qn = ((nz_v * 3) / 10).max(4).min(nz_v);
            let quiet = sorted[qn / 2];
            let mut dev: Vec<f64> = sorted[..qn].iter().map(|p| (p - quiet).abs()).collect();
            dev.sort_by(f64::total_cmp);
            let spread = (dev[qn / 2] * 1.4826).max((sorted[qn - 1] - sorted[0]) * 0.25).max(1e-12);
            let top = (0..nz_v).max_by(|&a, &b| prof[a].total_cmp(&prof[b])).unwrap();
            if prof[top] < (quiet + 6.0 * spread).max(quiet * 1.20) {
                continue;
            }
            // The band: the run around the peak clearly above the quiet
            // level. Not just the peak's half height: one bright surface
            // (contamination on a lamella) would then stand for the band in
            // some blocks and not in others, and tilt the fit
            // (EMPIAR-10988 TS_026: 3.6° found, 2.2° true).
            let cut = (quiet + 3.0 * spread).max(quiet * 1.15);
            let (mut lo, mut hi) = (top, top);
            while lo > 0 && prof[lo - 1] >= cut {
                lo -= 1;
            }
            while hi + 1 < nz_v && prof[hi + 1] >= cut {
                hi += 1;
            }
            let (mut sum, mut at) = (0.0, 0.0);
            for i in lo..=hi {
                let ex = (prof[i] - quiet).max(0.0);
                sum += ex;
                at += ex * valid_ks[i] as f64;
            }
            if sum <= 1e-12 {
                continue;
            }
            let cx = (x0 + x1) as f64 / 2.0 - w as f64 / 2.0;
            let cy = (y0 + y1) as f64 / 2.0 - h as f64 / 2.0;
            points.push((cx, cy, at / sum, ((prof[top] - quiet) / spread).sqrt()));
        }
    }
    let mut keep = vec![true; points.len()];
    let mut fit = None;
    for _ in 0..3 {
        let used: Vec<&(f64, f64, f64, f64)> = points.iter().zip(&keep).filter(|(_, k)| **k).map(|(p, _)| p).collect();
        if used.len() < 6 {
            return None;
        }
        let f = least_squares(&used)?;
        let res: Vec<f64> = points.iter().map(|p| (p.2 - (f[0] * p.0 + f[1] * p.1 + f[2])).abs()).collect();
        let mut r: Vec<f64> = res.iter().zip(&keep).filter(|(_, k)| **k).map(|(r, _)| *r).collect();
        r.sort_by(f64::total_cmp);
        let limit = (3.0 * 1.4826 * r[r.len() / 2]).max(1.0);
        keep = res.iter().map(|r| *r <= limit).collect();
        fit = Some(f);
    }
    // Columns must spread along both axes for both slopes to mean anything.
    let xs: Vec<f64> = points.iter().zip(&keep).filter(|(_, k)| **k).map(|(p, _)| p.0).collect();
    let ys: Vec<f64> = points.iter().zip(&keep).filter(|(_, k)| **k).map(|(p, _)| p.1).collect();
    let spread = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max) - v.iter().copied().fold(f64::INFINITY, f64::min);
    let mut f = fit?;
    if spread(&xs) < w as f64 / 3.0 {
        f[0] = 0.0;
    }
    if spread(&ys) < h as f64 / 3.0 {
        f[1] = 0.0;
    }
    Some(f)
}

/// Weighted least squares of z = a·x + b·y + c over (x, y, z, weight).
fn least_squares(p: &[&(f64, f64, f64, f64)]) -> Option<[f64; 3]> {
    let mut m = [[0f64; 4]; 3];
    for &&(x, y, z, wt) in p {
        let r = [x, y, 1.0];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += wt * r[i] * r[j];
            }
            m[i][3] += wt * r[i] * z;
        }
    }
    // Gauss–Jordan with partial pivoting.
    for c in 0..3 {
        let p = (c..3).max_by(|&a, &b| m[a][c].abs().total_cmp(&m[b][c].abs()))?;
        if m[p][c].abs() < 1e-12 {
            return None;
        }
        m.swap(c, p);
        for r in 0..3 {
            if r != c {
                let f = m[r][c] / m[c][c];
                for k in c..4 {
                    m[r][k] -= f * m[c][k];
                }
            }
        }
    }
    Some([m[0][3] / m[0][0], m[1][3] / m[1][1], m[2][3] / m[2][2]])
}

/// The range of sections with structure: per section, the variance of a
/// band-passed copy (`band_pass`), smoothed along the depth; the specimen
/// reaches from the first to the last run of sections that stay clearly
/// above the quiet sections' level (median + 3 × their spread). All the
/// runs, not the one with the most detail only: hollow things (virus-like
/// particles, vesicles) show detail at their surfaces and little inside,
/// and a layer of gold beside them shows more than they do.
pub fn specimen_extent(vol: &[f32], w: usize, h: usize, z: usize) -> (usize, usize) {
    specimen_extent_masked(vol, w, h, z, None)
}

fn specimen_extent_masked(vol: &[f32], w: usize, h: usize, z: usize, valid_xz: Option<&[bool]>) -> (usize, usize) {
    use rayon::prelude::*;
    let plane = w * h;
    // Exclude outer 15% X/Y border when unmasked so WBP side-edge backprojection fan rays
    // never inflate empty Z-slice variance, and clamp gold beads via `volume_scale`.
    let scale = volume_scale(vol, w, h, z);
    let (mx, my) = if w >= 48 && h >= 48 { (w * 15 / 100, h * 15 / 100) } else { (0, 0) };
    let (x0, x1, y0, y1) = (mx, w - mx, my, h - my);
    let min_cols = (w / 2).max(16).min(w);
    let raw_opt: Vec<Option<f64>> = (0..z)
        .into_par_iter()
        .map(|k| {
            let d = band_pass(&vol[k * plane..(k + 1) * plane], w, h, scale);
            let (mut sum, mut sum2, mut cnt) = (0.0f64, 0.0f64, 0usize);
            match valid_xz {
                Some(mask) => {
                    let row_mask = &mask[k * w..(k + 1) * w];
                    let valid_cols = row_mask.iter().filter(|&&ok| ok).count();
                    if valid_cols < min_cols {
                        return None;
                    }
                    for y in y0..y1 {
                        let row = y * w;
                        for x in 0..w {
                            if row_mask[x] {
                                let v = d[row + x] as f64;
                                sum += v;
                                sum2 += v * v;
                                cnt += 1;
                            }
                        }
                    }
                }
                None => {
                    for y in y0..y1 {
                        let row = y * w;
                        for x in x0..x1 {
                            let v = d[row + x] as f64;
                            sum += v;
                            sum2 += v * v;
                            cnt += 1;
                        }
                    }
                }
            }
            if cnt == 0 {
                return None;
            }
            let n = cnt as f64;
            let m = sum / n;
            Some((sum2 / n - m * m).max(0.0))
        })
        .collect();
    let valid_ks: Vec<usize> = (0..z).filter(|&k| raw_opt[k].is_some()).collect();
    let nz_v = valid_ks.len();
    if nz_v < 8 {
        return (z / 4, 3 * z / 4);
    }
    let raw: Vec<f64> = valid_ks.iter().map(|&k| raw_opt[k].unwrap()).collect();
    let detail: Vec<f64> = (0..nz_v).map(|i| {
        let r = &raw[i.saturating_sub(2)..(i + 3).min(nz_v)];
        r.iter().sum::<f64>() / r.len() as f64
    }).collect();
    let mut sorted = detail.clone();
    sorted.sort_by(f64::total_cmp);
    // Quiet baseline from the lower 30% tail (immune even when a thick cellular lamella spans
    // 50-65% of the probe depth, where the global median would land inside the specimen).
    let qn = ((nz_v * 3) / 10).max(4).min(nz_v);
    let quiet = sorted[qn / 2];
    let mut dev: Vec<f64> = sorted[..qn].iter().map(|d| (d - quiet).abs()).collect();
    dev.sort_by(f64::total_cmp);
    let spread = (dev[qn / 2] * 1.4826).max((sorted[qn - 1] - sorted[0]) * 0.25).max(1e-12);
    let peak = sorted[nz_v - 1];
    if peak < (quiet + 4.0 * spread).max(quiet * 1.35) {
        return (z / 4, 3 * z / 4);
    }
    // Require runs to rise above both the quiet noise floor AND 4% of peak excess variance
    // (20% of peak amplitude), so high-contrast stained sections / gold fiducials cannot let
    // distant ±65° backprojection fan rays inflate a thin slab to the full probe depth, while
    // multi-layer hollow specimens (e.g. vesicles at 25% of gold peak variance) stay intact.
    let cut = (quiet + 3.5 * spread)
        .max(quiet * 1.30)
        .max(quiet + 0.04 * (peak - quiet));
    // Runs above the cut, as (first, one past the last); one or two
    // sections alone are not a structure (the level is smoothed over five).
    let mut runs: Vec<(usize, usize)> = vec![];
    let mut i = 0;
    while i < nz_v {
        if detail[i] >= cut {
            let first = i;
            while i < nz_v && detail[i] >= cut {
                i += 1;
            }
            if i - first >= 3 {
                runs.push((valid_ks[first], valid_ks[i - 1] + 1));
            }
        } else {
            i += 1;
        }
    }
    match (runs.first(), runs.last()) {
        (Some(a), Some(b)) => (a.0, b.1),
        _ => {
            // Only the peak itself stands out: out from it to the quiet level.
            let top = (0..nz_v).max_by(|&a, &b| detail[a].total_cmp(&detail[b])).unwrap();
            let mut lo = top;
            while lo > 0 && detail[lo - 1] >= cut {
                lo -= 1;
            }
            let mut hi = top;
            while hi + 1 < nz_v && detail[hi + 1] >= cut {
                hi += 1;
            }
            (valid_ks[lo], valid_ks[hi] + 1)
        }
    }
}

#[cfg(test)]
mod tests {
    /// Hollow particles over a layer of gold: the gold has the most detail,
    /// the particles' two surfaces less and their inside next to none. The
    /// specimen is all of it.
    #[test]
    fn the_specimen_reaches_over_all_its_layers_of_detail() {
        let (w, h, z) = (64usize, 64usize, 96usize);
        let mut seed = 11u64;
        let mut noise = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 1000) as f32 / 1000.0 - 0.5
        };
        let mut vol = vec![0f32; w * h * z];
        for k in 0..z {
            let amount = match k {
                30..=37 => 0.5,
                38..=52 => 0.06,
                53..=60 => 0.5,
                64..=69 => 1.0,
                _ => 0.05,
            };
            for i in 0..w * h {
                vol[k * w * h + i] = noise() * amount;
            }
        }
        let (lo, hi) = super::specimen_extent(&vol, w, h, z);
        assert!((27..=31).contains(&lo), "lo {lo}");
        assert!((69..=73).contains(&hi), "hi {hi}");
    }

    #[test]
    fn plane_follows_a_tilted_band() {
        let (w, h, z) = (96usize, 64usize, 48usize);
        let mut seed = 7u64;
        let mut noise = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 1000) as f32 / 1000.0 - 0.5
        };
        let mut vol = vec![0f32; w * h * z];
        for k in 0..z {
            for y in 0..h {
                for x in 0..w {
                    // The band's centre rises 0.1 per column and falls 0.05 per row.
                    let c = 24.0 + 0.1 * (x as f64 - 48.0) - 0.05 * (y as f64 - 32.0);
                    let inside = (k as f64 - c).abs() < 3.0;
                    vol[(k * h + y) * w + x] = noise() * if inside { 1.0 } else { 0.05 };
                }
            }
        }
        let [sx, sy, c] = super::plane(&vol, w, h, z).unwrap();
        assert!((sx - 0.1).abs() < 0.02, "sx {sx}");
        assert!((sy + 0.05).abs() < 0.02, "sy {sy}");
        assert!((c - 24.0).abs() < 1.5, "c {c}");
    }

    #[test]
    fn specimen_extent_finds_thick_offset_lamella_with_edge_streaks() {
        // Thick cellular lamella occupying 58% of Z (sections 36..92 of 96), shifted to the top,
        // with strong WBP side-edge backprojection fan rays along the outer left/right 10% columns
        // across ALL Z (including empty bottom sections 0..36). Previously the p50 median landed
        // inside the lamella and edge streaks polluted empty sections, triggering (z/4, 3z/4).
        let (w, h, z) = (96usize, 64usize, 96usize);
        let mut seed = 99u64;
        let mut noise = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 1000) as f32 / 1000.0 - 0.5
        };
        let mut vol = vec![0f32; w * h * z];
        for k in 0..z {
            let in_lamella = (36..92).contains(&k);
            for y in 0..h {
                for x in 0..w {
                    let edge_streak = x < 9 || x >= w - 9;
                    let amp = if edge_streak {
                        2.5
                    } else if in_lamella {
                        0.6
                    } else {
                        0.08
                    };
                    vol[(k * h + y) * w + x] = noise() * amp;
                }
            }
        }
        let (lo, hi) = super::specimen_extent(&vol, w, h, z);
        assert!((33..=39).contains(&lo), "expected lo near 36, got {lo}");
        assert!((89..=96).contains(&hi), "expected hi near 92, got {hi}");
    }

    #[test]
    fn specimen_extent_rejects_distant_backprojection_rays_on_high_contrast_thin_slab() {
        // High-contrast 150 nm stained plastic section centered at z=46..54 (amp 1.0) with deep
        // valleys (amp 0.06) and distant backprojection fan-out artifacts (amp 0.14, ~2% variance
        // of peak) at z=0..22 and z=78..96. Must isolate the thin slab instead of spanning 0..96.
        let (w, h, z) = (64usize, 64usize, 96usize);
        let mut seed = 134u64;
        let mut noise = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 1000) as f32 / 1000.0 - 0.5
        };
        let mut vol = vec![0f32; w * h * z];
        for k in 0..z {
            let amp = if (46..=54).contains(&k) {
                1.0
            } else if k < 22 || k >= 78 {
                0.14
            } else {
                0.06
            };
            for i in 0..w * h {
                vol[k * w * h + i] = noise() * amp;
            }
        }
        let (lo, hi) = super::specimen_extent(&vol, w, h, z);
        assert!((43..=48).contains(&lo), "expected lo near 46, got {lo}");
        assert!((53..=58).contains(&hi), "expected hi near 54, got {hi}");
    }

    /// Real-dataset Z-range & leveling check (read-only on input dataset).
    /// Run with:
    ///   TMV_LEVEL_TOMO_JSON=/path/to/foo.tomo.json TMV_LEVEL_OUT_DIR=/tmp/out \
    ///   cargo test --release --features pro --lib level_as_real_dataset_smoke -- --ignored --nocapture
    #[test]
    #[ignore]
    fn level_as_real_dataset_smoke() {
        let json_path = std::env::var("TMV_LEVEL_TOMO_JSON").expect("set TMV_LEVEL_TOMO_JSON");
        let out_dir = std::env::var("TMV_LEVEL_OUT_DIR").expect("set TMV_LEVEL_OUT_DIR");
        std::fs::create_dir_all(&out_dir).unwrap();
        let d: super::super::dataset::Dataset =
            serde_json::from_slice(&std::fs::read(&json_path).unwrap()).unwrap();
        let px = d.optics.pixel_a.expect("pixel_a");
        let a0 = d.alignment.clone().expect("alignment");
        let img = std::sync::Arc::new(
            crate::image::OpenImage::new(
                1,
                crate::formats::open(std::path::Path::new(&d.stack)).unwrap(),
                256 << 20,
            ),
        );
        // Bin=4 reconstruction preview (e.g. 512x512 on 2048x2048 stack -> fast & crisp)
        let eval_bin = 4usize;
        let save_xz_slab = |name: &str, vol: &[f32], w: usize, h: usize, depth: usize| {
            // Average central 16 Y rows around h/2 for clean XZ visualization
            let y0 = h / 2 - 8;
            let y1 = (h / 2 + 8).min(h);
            let mut xz = vec![0f32; depth * w];
            for k in 0..depth {
                for y in y0..y1 {
                    let row = (k * h + y) * w;
                    for x in 0..w {
                        xz[k * w + x] += vol[row + x];
                    }
                }
                let inv = 1.0 / (y1 - y0) as f32;
                for x in 0..w {
                    xz[k * w + x] *= inv;
                }
            }
            let bytes: Vec<u8> = xz.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(format!("{out_dir}/{name}_{depth}x{w}.f32"), bytes).unwrap();
        };

        // 1. OLD baseline: thickness=600 at bin=1 -> 150 at bin=4, z_offset=0, y_slope=0, unlevelled
        let (stack0, w, h, angles0) =
            super::output::aligned(&img, &a0, eval_bin, 0, 0, &|_, _| {}).unwrap();
        let p_old = super::recon::Params {
            thickness: 150,
            method: super::recon::Method::Sart,
            iterations: 3,
            lambda: 0.5,
            z_offset: 0.0,
            y_slope: 0.0,
            ..Default::default()
        };
        let v_old = super::pipeline::volume(
            &super::pipeline::Build { alignment: &a0, bin: eval_bin, params: &p_old, ctf: None, ctf_3d: false },
            stack0.clone(),
            w,
            h,
            &angles0,
        )
        .unwrap();
        save_xz_slab("before_old_z0_t150", &v_old, w, h, 150);

        // Also dump wide unlevelled probe (1400 nm) to see FULL true specimen depth
        let wide_d = ((14000.0 / (px * eval_bin as f64)).ceil() as usize).clamp(64, 512);
        let p_wide = super::recon::Params {
            thickness: wide_d,
            method: super::recon::Method::Sart,
            iterations: 3,
            lambda: 0.5,
            z_offset: 0.0,
            y_slope: 0.0,
            ..Default::default()
        };
        let v_wide = super::pipeline::volume(
            &super::pipeline::Build { alignment: &a0, bin: eval_bin, params: &p_wide, ctf: None, ctf_3d: false },
            stack0,
            w,
            h,
            &angles0,
        )
        .unwrap();
        save_xz_slab("wide_unlevelled", &v_wide, w, h, wide_d);

        // 2. NEW level_as(Flatten::No)
        let mut a_no = a0.clone();
        let pl_no = super::level_as(&img, &mut a_no, px, 1, super::Flatten::No, &|_, _, _| {}).unwrap();
        eprintln!("NEW Flatten::No  (bin=1): {:?}", pl_no);
        let t_no = pl_no.thickness.div_ceil(eval_bin);
        let z_no = pl_no.z_offset / eval_bin as f64;
        let (st_no, w, h, ang_no) =
            super::output::aligned(&img, &a_no, eval_bin, 0, 0, &|_, _| {}).unwrap();
        let v_no = super::pipeline::volume(
            &super::pipeline::Build {
                alignment: &a_no,
                bin: eval_bin,
                params: &super::recon::Params {
                    thickness: t_no,
                    method: super::recon::Method::Sart,
                    iterations: 3,
                    lambda: 0.5,
                    z_offset: z_no,
                    y_slope: pl_no.y_slope,
                    ..Default::default()
                },
                ctf: None,
                ctf_3d: false,
            },
            st_no,
            w,
            h,
            &ang_no,
        )
        .unwrap();
        save_xz_slab("after_flatten_no", &v_no, w, h, t_no);

        // 3. NEW level_as(Flatten::Both)
        let mut a_both = a0.clone();
        let pl_both = super::level_as(&img, &mut a_both, px, 1, super::Flatten::Both, &|_, _, _| {}).unwrap();
        eprintln!("NEW Flatten::Both (bin=1): {:?}", pl_both);
        let t_both = pl_both.thickness.div_ceil(eval_bin);
        let z_both = pl_both.z_offset / eval_bin as f64;
        let (st_both, w, h, ang_both) =
            super::output::aligned(&img, &a_both, eval_bin, 0, 0, &|_, _| {}).unwrap();
        let v_both = super::pipeline::volume(
            &super::pipeline::Build {
                alignment: &a_both,
                bin: eval_bin,
                params: &super::recon::Params {
                    thickness: t_both,
                    method: super::recon::Method::Sart,
                    iterations: 3,
                    lambda: 0.5,
                    z_offset: z_both,
                    y_slope: pl_both.y_slope,
                    ..Default::default()
                },
                ctf: None,
                ctf_3d: false,
            },
            st_both,
            w,
            h,
            &ang_both,
        )
        .unwrap();
        save_xz_slab("after_flatten_both", &v_both, w, h, t_both);

        let meta = serde_json::json!({
            "px_bin1_A": px,
            "eval_bin": eval_bin,
            "w": w, "h": h, "wide_d": wide_d,
            "old": {"thickness_b1": 600, "z_offset_b1": 0.0, "eval_d": 150},
            "flatten_no": {"thickness_b1": pl_no.thickness, "z_offset_b1": pl_no.z_offset, "tilt_offset_deg": pl_no.tilt_offset, "y_slope": pl_no.y_slope, "eval_d": t_no},
            "flatten_both": {"thickness_b1": pl_both.thickness, "z_offset_b1": pl_both.z_offset, "tilt_offset_deg": pl_both.tilt_offset, "y_slope": pl_both.y_slope, "eval_d": t_both},
        });
        std::fs::write(format!("{out_dir}/meta.json"), serde_json::to_string_pretty(&meta).unwrap()).unwrap();
    }

    #[test]
    fn valid_fov_mask_excludes_rotated_shifted_diamond_edges() {
        // Synthetic 60-view aligned stack (w=128, h=64) where high-tilt views have a 16-px
        // constant-filled alignment border on the right and angles span -56..+64 deg.
        let (w, h, depth) = (128usize, 64usize, 112usize);
        let angles: Vec<f64> = (0..60).map(|i| -56.0 + i as f64 * (120.0 / 59.0)).collect();
        let mut stack = vec![0f32; angles.len() * w * h];
        for (v, &ang) in angles.iter().enumerate() {
            let border = if ang.abs() > 45.0 { 16usize } else { 2usize };
            for y in 0..h {
                for x in 0..w {
                    let idx = (v * h + y) * w + x;
                    // Real varying image interior vs constant-filled shifted border
                    stack[idx] = if x + border < w { ((x * 7 + y * 13 + v) % 97) as f32 } else { 42.0 };
                }
            }
        }
        let mask = super::valid_fov_mask(&stack, w, h, &angles, depth, 0.0).expect("valid mask");
        // Centre of the diamond (mid-Z, mid-X) must be valid
        assert!(mask[(depth / 2) * w + (w / 2)], "diamond centre should be valid");
        // Corners outside the high-tilt FOV diamond (top-left, bottom-right, extreme Z) must be excluded
        assert!(!mask[0 * w + 10], "top-left outside diamond should be masked");
        assert!(!mask[(depth - 1) * w + (w - 10)], "bottom-right outside diamond should be masked");
        assert!(!mask[(depth / 2) * w + (w - 5)], "constant-filled right border should be masked");
    }
}
