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
}

impl Steps {
    pub const ALL: Steps = Steps { fine_align: true, denoise: true, wedge: true, flatten: true, bin: None };
    /// Steps worth the finer voxels.
    fn clear(self) -> bool {
        self.fine_align || self.denoise || self.wedge
    }
    /// From `align,n2n,wedge,flat` (the CLI's `--steps`; empty: none).
    pub fn parse(list: &str) -> Result<Steps> {
        let mut s = Steps::default();
        for w in list.split([',', ' ']).map(str::trim).filter(|w| !w.is_empty()) {
            match w {
                "align" | "fine-align" => s.fine_align = true,
                "n2n" | "denoise" => s.denoise = true,
                "wedge" => s.wedge = true,
                w if w.starts_with("bin") => {
                    let b: usize = w.trim_start_matches("bin").trim_start_matches(['=', ':']).parse().map_err(|_| anyhow::anyhow!("--steps {w}: bin1, bin2, bin4, bin8 or bin16"))?;
                    super::validate_bin(b)?;
                    s.bin = Some(b);
                }
                "flat" | "flatten" => s.flatten = true,
                "none" | "fast" => {}
                _ => bail!("--steps {w}: use align, n2n, wedge, flat (comma separated) or none"),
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
    fn voxel(self) -> f64 {
        match self {
            Purpose::Sta => 4.5,
            p if p.steps().clear() => 9.0,
            _ => 18.0,
        }
    }
}

#[derive(Clone, Deserialize, Default)]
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
    /// Settings given instead of the ones the program would choose: for an
    /// agent tuning the run (command line and MCP only; the window has no
    /// such knobs). Anything left out is chosen as usual.
    pub tune: Tune,
}

/// Settings of a run that the program otherwise chooses itself. Each one
/// given replaces that choice; the result's `settings` reports every value
/// the run used, given or chosen, so the next try can change one of them.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct Tune {
    /// Patch tracking layout: the cross-validated choice of layout
    /// (精对齐) is then skipped.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub patch: Option<super::track::PatchConfig>,
    /// Starting tilt-axis angle (°) for the alignment search.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub axis: Option<f64>,
    /// The views (section numbers from 0) left out, all of them: the
    /// program's own choice (unusable views, 精对齐's exclusions) is then
    /// not made. Empty: every view is used.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exclude: Option<Vec<usize>>,
    /// CTF fit: lowest and highest resolution (Å) and defocus range (Å).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ctf_res: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub defocus: Option<[f64; 2]>,
    /// Output binning (any purpose).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bin: Option<usize>,
    /// Tomogram thickness (output voxels) and depth offset of its centre.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thickness: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub z_offset: Option<f64>,
    /// Reconstruction method, iterations and relaxation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub method: Option<recon::Method>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub iterations: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lambda: Option<f32>,
    /// Noise2Noise training steps (display tomograms; STA's look tomogram).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n2n_steps: Option<usize>,
    /// Largest astigmatism the CTF fit allows (Å), and the tile size (px)
    /// its power spectrum is averaged from.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_astig: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ctf_tile: Option<usize>,
    /// Phase flipping of the views before reconstruction.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub phase_flip: Option<bool>,
    /// The held-out search of 精对齐 (`select::Cfg`): the bar in standard
    /// errors, the most views tried for leaving out, the binning of the quick
    /// tomograms and the number of views held out.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub select_sigma: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub select_candidates: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub select_bin: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub select_held: Option<usize>,
}

impl Tune {
    pub fn is_empty(&self) -> bool {
        *self == Tune::default()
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
    /// One sentence per step for a person (also printed as each step ends).
    pub summaries: Vec<super::notes::Note>,
    /// The numbers of each step for an agent, keyed by step (`params::METRICS`).
    pub step_metrics: serde_json::Value,
    /// Every setting the run used, given (`tune`) or chosen: patch layout,
    /// starting axis, views left out, CTF ranges, binning, thickness, depth
    /// offset, reconstruction method, iterations, relaxation, N2N steps.
    pub settings: Tune,
    /// The settings that were given instead of chosen (empty: none).
    #[serde(skip_serializing_if = "Tune::is_empty")]
    pub tuned: Tune,
    pub ms: f64,
}

/// What a tilt series' processing found, in two forms: `summary`, a few
/// lines for a person, and `views`, every number per section for an agent
/// (angle, refined tilt, alignment residual, shift, rotation,
/// magnification, correlation, whether and why it was left out, defocus,
/// astigmatism, CTF fit resolution and score, dose, drift, dark fraction),
/// plus `series` (axis, patch layout, mean residual, CTF gradient, counts).
pub fn report(d: &Dataset) -> serde_json::Value {
    use serde_json::json;
    let n = d.angles.len();
    let a = d.alignment.as_ref();
    let check = |z: usize| d.checks.iter().find(|c| c.z == z);
    let ctf = |z: usize| d.ctf.as_ref().and_then(|c| c.tilts.iter().find(|t| t.z == z));
    let mut views = Vec::with_capacity(n);
    let mut left = vec![];
    for z in 0..n {
        let v = a.and_then(|a| a.views.iter().find(|v| v.file_index == z));
        let c = check(z);
        let t = ctf(z);
        let excluded = v.map_or_else(|| c.is_some_and(|c| c.bad.is_some()), |v| v.excluded);
        let why = match d.picks.get(&z) {
            Some(false) => Some("left out by the user".to_string()),
            _ => c.and_then(|c| c.bad.clone()),
        };
        if excluded {
            left.push(format!("{:+.0}°{}", d.angles[z], why.as_ref().map_or(String::new(), |w| format!(" ({w})"))));
        }
        views.push(json!({
            "z": z,
            "angle": d.angles[z],
            "tilt": v.map(|v| v.refined()),
            "residual": v.map(|v| v.residual),
            "shift": v.map(|v| v.shift),
            "rotation": v.map(|v| v.rotation),
            "mag": v.map(|v| v.mag),
            "cc": v.map(|v| v.cc),
            "contours": v.map(|v| v.contours),
            "flagged": v.map(|v| v.flagged),
            "excluded": excluded,
            "why": why,
            "userPick": d.picks.get(&z),
            "defocusUm": t.map(|t| 0.5 * (t.df1 + t.df2) / 1e4),
            "astigmatismUm": t.map(|t| (t.df1 - t.df2).abs() / 1e4),
            "astigmatismAngle": t.map(|t| t.angle),
            "ctfFitA": t.map(|t| t.fit_res),
            "ctfScore": t.map(|t| t.score),
            "ctfEstimated": t.map(|t| t.estimated),
            "dose": c.and_then(|c| c.dose).or_else(|| d.doses.get(z).copied().flatten()),
            "driftA": c.and_then(|c| c.drift_a),
            "dark": c.map(|c| c.dark),
        }));
    }
    let median = |mut x: Vec<f64>| -> Option<f64> {
        x.retain(|v| v.is_finite());
        x.sort_by(f64::total_cmp);
        (!x.is_empty()).then(|| x[x.len() / 2])
    };
    let used: Vec<usize> = (0..n).filter(|z| !views[*z]["excluded"].as_bool().unwrap_or(false)).collect();
    let df = median(d.ctf.as_ref().map_or(vec![], |c| c.tilts.iter().filter(|t| used.contains(&t.z)).map(|t| 0.5 * (t.df1 + t.df2) / 1e4).collect()));
    let fit = median(d.ctf.as_ref().map_or(vec![], |c| c.tilts.iter().filter(|t| used.contains(&t.z) && !t.estimated).map(|t| t.fit_res).collect()));
    let mut summary = vec![];
    if let Some(a) = a {
        summary.push(format!("Alignment: mean residual {:.2} px ({}), tilt axis {:.1}°, tracked in {}x{} patches of {} px", a.residual, a.quality, a.axis, a.patch.nx, a.patch.ny, a.patch.size));
    } else {
        summary.push("Not aligned yet".to_string());
    }
    summary.push(if left.is_empty() { format!("All {n} views used") } else { format!("{} of {n} views used; left out: {}", used.len(), left.join(", ")) });
    match (df, fit) {
        (Some(df), Some(fit)) => summary.push(format!("Median defocus {df:.2} µm, CTF fit reaches about {fit:.1} Å")),
        (Some(df), None) => summary.push(format!("Median defocus {df:.2} µm")),
        _ => summary.push("CTF not measured yet".to_string()),
    }
    if let Some(v) = &d.verdict {
        let what = if !v.usable { "not usable" } else if v.attention { "usable, but take a look" } else { "usable" };
        summary.push(format!("Overall: {what}{}", v.reason.as_ref().map_or(String::new(), |r| format!(" ({r})"))));
    }
    json!({
        "summary": summary,
        "series": {
            "sections": n,
            "used": used.len(),
            "axis": a.map(|a| a.axis),
            "patch": a.map(|a| a.patch),
            "residual": a.map(|a| a.residual),
            "alignBin": a.map(|a| a.bin),
            "tiltOffset": a.map(|a| a.tilt_offset),
            "ctfGradient": d.ctf.as_ref().map(|c| c.gradient),
            "defocusUm": df,
            "ctfFitA": fit,
            "pixelA": d.optics.pixel_a,
            "fineAligned": d.fine_aligned,
            "take": d.take,
            "verdict": d.verdict,
        },
        "views": views,
    })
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
        None => bail!("pixel size unknown: give the pixel size (Å) with --pixel"),
    };
    d.optics.pixel_a = Some(px);
    if d.angles.len() != img.info().size_z || d.angles.len() < 3 {
        bail!("no tilt angles found (.mdoc / .tlt / .rawtlt): give the start angle and step in the advanced settings");
    }
    // Membranes are segmented at the end of a display tomogram when the
    // user has picked the MemBrain-seg model (the app asks beforehand).
    let sta = req.purpose == Purpose::Sta;
    let st = req.purpose.steps();
    let membranes = req.membranes && !sta && st.clear() && crate::membrane::model_path().is_some();
    let tune = &req.tune;
    if let Some(b) = tune.bin {
        super::validate_bin(b)?;
    }
    if let Some(p) = tune.patch {
        p.validate(w, h)?;
    }
    if let Some(z) = tune.exclude.as_ref().and_then(|e| e.iter().find(|z| **z >= img.info().size_z)) {
        bail!("exclude: there is no view {z} (sections 0…{})", img.info().size_z - 1);
    }
    let bin = match tune.bin.or(st.bin).filter(|b| super::validate_bin(*b).is_ok()) {
        Some(b) if tune.bin.is_some() || (req.purpose != Purpose::Survey && req.purpose != Purpose::Sta) => b,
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
                None => h.push((k, super::steps::id_of(label).map_or_else(|| label.split([':', ' ']).next().unwrap_or(label).to_string(), str::to_string), now, now)),
            }
            drop(h);
            progress(&format!("Step {k}/{total} · {label}"), i, n)
        }
    };
    if req.fresh {
        d.alignment = None;
        d.ctf = None;
    }
    // A given CTF range or patch layout: the saved fit or tracks were made
    // with other ones (or the program's), so they are made again.
    if tune.ctf_res.is_some() || tune.defocus.is_some() {
        d.ctf = None;
    }
    if tune.patch.is_some_and(|p| d.alignment.as_ref().is_none_or(|a| a.patch != p)) || tune.axis.is_some() {
        d.alignment = None;
    }
    let notes = super::notes::Notes::default();
    let say = |k: usize, id: &str, n: (String, serde_json::Value)| notes.emit(k, id, n);
    let sel = {
        let d = super::select::Cfg::default();
        super::select::Cfg { candidates: tune.select_candidates.unwrap_or(d.candidates), bin: tune.select_bin.unwrap_or(d.bin), sigma: tune.select_sigma.unwrap_or(d.sigma), held: tune.select_held.unwrap_or(d.held) }
    };
    if !(sel.sigma > 0.0 && sel.sigma <= 10.0 && sel.candidates <= 20 && (2..=20).contains(&sel.held) && [4, 8, 16].contains(&sel.bin)) {
        bail!("select-sigma must be in (0, 10], select-candidates at most 20, select-held 2…20 and select-bin 4, 8 or 16");
    }
    let max_astig_a = tune.max_astig.unwrap_or(2000.0);
    let ctf_tile = tune.ctf_tile.unwrap_or(512);
    if !(0.0..=20000.0).contains(&max_astig_a) || !(128..=2048).contains(&ctf_tile) {
        bail!("max-astig must be 0…20000 Å and ctf-tile 128…2048 px");
    }
    let phase_flip = tune.phase_flip.unwrap_or(true);
    let [res_low_a, res_high_a] = tune.ctf_res.unwrap_or([30.0, (2.5 * px).max(5.0)]);
    let [df_min_a, df_max_a] = tune.defocus.unwrap_or([5000.0, 80000.0]);
    if !(res_low_a > res_high_a && res_high_a > 0.0 && df_max_a > df_min_a && df_min_a >= 0.0) {
        bail!("ctf-res must be low > high > 0 Å and defocus min < max (Å)");
    }
    let params = crate::ctf::Params {
        voltage_kv: d.optics.kv,
        cs_mm: d.optics.cs_mm,
        amp_contrast: d.optics.amplitude,
        pixel_a: px,
        res_low_a,
        res_high_a,
        df_min_a,
        df_max_a,
        max_astig_a,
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
    let out = match &tune.exclude {
        Some(e) => {
            let mut e = e.clone();
            e.sort_unstable();
            e.dedup();
            e
        }
        None => super::triage::excluded(d),
    };
    if d.angles.len() - out.len() < 3 {
        bail!("fewer than three usable views: cannot reconstruct");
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
            let again = super::AlignReq { token: 0, c: 0, t: 0, angles: d.angles.clone(), start: None, step: None, axis: Some(a.axis), bin: a.bin, sweep: false, patch: Some(a.patch), excluded: out.clone(), groups: None, previous: grown.then_some(a) };
            d.alignment = Some(super::align(&img, &again, &|i, n| stage(1)(super::steps::ALIGN, i, n))?);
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
    let align_req = super::AlignReq { token: 0, c: 0, t: 0, angles: d.angles.clone(), start: None, step: None, axis: tune.axis.or(d.axis_hint), bin: 0, sweep: true, patch: tune.patch, excluded: out, groups: None, previous: None };
    match (d.alignment.is_none(), d.ctf.is_none()) {
        // With the acquisition's axis known, the CTF does not wait for the
        // alignment: both run at once (the CTF on a copy of the dataset).
        (true, true) if d.axis_hint.is_some() || tune.axis.is_some() => {
            let mut copy = d.clone();
            let (a, c) = std::thread::scope(|s| {
                let c = s.spawn(|| pipeline::ctf(&mut copy, &params, ctf_tile, &stage(2)));
                let a = super::align(&img, &align_req, &|i, n| stage(1)(super::steps::ALIGN, i, n));
                (a, c.join().unwrap_or_else(|_| Err(anyhow::anyhow!("the CTF fit thread crashed"))))
            });
            d.alignment = Some(a?);
            d.ctf = Some(c?);
            d.save()?;
        }
        (need_align, need_ctf) => {
            if need_align {
                d.alignment = Some(super::align(&img, &align_req, &|i, n| stage(1)(super::steps::ALIGN, i, n))?);
                d.save()?;
            }
            check_cancel()?;
            if need_ctf {
                pipeline::ctf(d, &params, ctf_tile, &stage(2))?;
            }
        }
    }
    check_cancel()?;
    {
        let r = report(d);
        say(1, "align", super::notes::align(&r));
        say(2, "ctf", super::notes::ctf(&r));
    }
    // Views that make the tomogram worse are left out, judged by quick
    // tomograms in batches (`select`): 精对齐. Not again for an alignment
    // it already went over with these views.
    let mut selection = vec![];
    let mut done = vec![];
    let out_now = |d: &Dataset| -> Vec<usize> { d.alignment.as_ref().map(|a| a.views.iter().filter(|v| v.excluded).map(|v| v.file_index).collect()).unwrap_or_default() };
    if st.fine_align && d.fine_aligned.as_ref() == Some(&out_now(d)) {
        done.push("fine_align".to_string());
    } else if st.fine_align {
        done.push("fine_align".to_string());
        // A layout or set of views given by the caller is not chosen again.
        if tune.patch.is_none() {
            let (chosen, batches) = super::select::choose_patches(&img, d, d.alignment.as_ref().unwrap(), &stage(3), &sel)?;
            if batches.iter().any(|b| b.kept.is_some()) {
                d.alignment = Some(chosen);
                moved = true;
                d.save()?;
            }
            selection.extend(batches);
        }
        if tune.exclude.is_none() {
            let (picked, batches) = super::select::exclude_views(&img, d, d.alignment.as_ref().unwrap(), &stage(3), &sel)?;
            if batches.iter().any(|b| b.kept.is_some()) {
                d.alignment = Some(picked);
                moved = true;
                d.save()?;
            }
            selection.extend(batches);
        }
        // Views this left out are the program's choice like the others:
        // shown to the user, who may take them back.
        let mut noted = false;
        for v in d.alignment.as_ref().unwrap().views.iter().filter(|v| v.excluded) {
            if let Some(c) = d.checks.iter_mut().find(|c| c.z == v.file_index).filter(|c| c.bad.is_none()) {
                if !d.picks.contains_key(&v.file_index) {
                    c.bad = Some("does not line up with the other views; the tomogram is clearer without it".into());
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
        d.fine_aligned = Some(out_now(d));
        d.save()?;
        let p = d.alignment.as_ref().map(|a| [a.patch.nx, a.patch.ny, a.patch.size]);
        say(3, "select", super::notes::select(&selection, sel.sigma, p, &out_now(d)));
    }
    check_cancel()?;
    // The aligned views at a small size, for the user to see how well the
    // series aligned (played as a film, the specimen turns about a still axis).
    if fresh_alignment || d.aligned.as_ref().is_none_or(|p| !std::path::Path::new(p).exists()) {
        let small = [4usize, 8, 16].into_iter().find(|b| w.max(h) / b <= 1024).unwrap_or(16);
        let (views, sw, sh, _) = output::aligned(&img, d.alignment.as_ref().unwrap(), small, 0, 0, &|i, n| stage(3)(super::steps::PREVIEW, i, n))?;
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
        done.push("flatten".to_string());
    }
    // The alignment's own offset, so a rerun on an alignment levelled before
    // still reports how far the specimen was turned (this run adds none).
    let tilt_offset = leveled.tilt_offset;
    if place.tilt_offset != 0.0 {
        d.alignment = Some(leveled);
        moved = true;
        d.save()?;
    }
    say(3, "level", super::notes::level(place.thickness, place.z_offset, tilt_offset, place.y_slope.atan().to_degrees()));
    let thickness = tune.thickness.unwrap_or(place.thickness);
    if !(8..=4096).contains(&thickness) {
        bail!("thickness {thickness}: use 8…4096 output voxels");
    }
    let z_offset = tune.z_offset.unwrap_or(place.z_offset);
    let (method, iterations, lambda) = (tune.method.unwrap_or(recon::Method::Sart), tune.iterations.unwrap_or(3).clamp(1, 200), tune.lambda.unwrap_or(0.5));
    if !(lambda > 0.0 && lambda <= 2.0) {
        bail!("lambda {lambda}: use a value in (0, 2]");
    }
    let n2n_steps = tune.n2n_steps.unwrap_or(1000).clamp(10, 100_000);
    let params = recon::Params { thickness, method, iterations, lambda, z_offset, y_slope: place.y_slope, ..Default::default() };
    let step = pipeline::ReconStep { bin, params, halves, phase_flip, ctf_3d: false, label: None };
    let made = pipeline::reconstruct(d, &step, &stage(4))?;
    say(4, "reconstruct", super::notes::reconstruct(&super::notes::Recon { method: method_name(method), iterations, lambda, bin, voxel_a: px * bin as f64, size: [w / bin, h / bin, thickness], views_used: d.angles.len() - out_now(d).len(), phase_flip }));
    let raw = made.paths[0].clone();
    if moved {
        stale(d, &made.paths)?;
    }
    let mut look = None;
    if req.purpose == Purpose::Sta {
        check_cancel()?;
        let (s5, s6, s7) = (stage(5), stage(6), stage(7));
        look = clear_companion(dev, d, &step, &raw, n2n_steps, [&s5, &s6, &s7])?;
    }
    let mut path = raw.clone();
    let mut relion = None;
    let mut note = None;
    if !sta {
        // Noise2Noise, the deconvolution, then the missing wedge.
        let mut k = 4;
        if n2n {
            check_cancel()?;
            k += 1;
            path = pipeline::denoise(dev, d, &pipeline::DenoiseStep { source: Some(path), steps: n2n_steps }, &stage(k))?.paths.remove(0);
            done.push("n2n".to_string());
            say(k, "n2n", super::notes::n2n(n2n_steps, None));
        }
        check_cancel()?;
        k += 1;
        path = pipeline::deconvolve(d, Some(&path), &stage(k))?.paths.remove(0);
        if st.wedge {
            check_cancel()?;
            k += 1;
            let (source, paired) = display_wedge_source(d, &raw, &path);
            let step = pipeline::WedgeStep { source: Some(source.to_owned()), cfg: None, single: false, budget_s: None };
            match pipeline::wedge(dev, d, &step, &stage(k)) {
                Ok(mut m) => {
                    // The network's result as it is: no deconvolution
                    // after it (the filter boosts low frequencies the
                    // network has already set, and changes what the check
                    // on the views kept back measured).
                    path = m.paths.remove(0);
                    done.push(if paired && st.denoise { "wedge_n2n" } else { "wedge" }.to_string());
                    // The check on views kept back (held-out tilt FRC …).
                    let (mut text, mut metrics) = super::notes::wedge(true, paired && st.denoise, None);
                    if let Some(check) = m.note.take() {
                        text = format!("{text}; {}", check.trim_start_matches("Missing wedge: "));
                        metrics["check"] = serde_json::json!(check);
                    }
                    say(k, "wedge", (text, metrics));
                }
                Err(e) => {
                    let why = if let Some(slow) = e.downcast_ref::<pipeline::TooSlow>() {
                        let hours = slow.projected_s / 3600.0;
                        Some((format!("this computer's GPU needs about {hours:.1} hours for the missing-wedge step, so it was skipped (it can be run on its own in the advanced settings, step 5)"), Some(hours)))
                    } else if e.downcast_ref::<pipeline::NoGpu>().is_some() {
                        Some(("missing-wedge filling was not run: this computer has no usable GPU (process it on a computer with one, or over SSH on a server)".to_string(), None))
                    } else {
                        None
                    };
                    match why {
                    Some((why, hours)) => {
                        note = Some(why);
                        notes.emit(k, "wedge", super::notes::wedge(false, false, hours));
                        // Denoising was left to the wedge step: done now instead.
                        if st.denoise && wedge_denoises {
                            check_cancel()?;
                            path = pipeline::denoise(dev, d, &pipeline::DenoiseStep { source: Some(raw.clone()), steps: n2n_steps }, &stage(k))?.paths.remove(0);
                            path = pipeline::deconvolve(d, Some(&path), &stage(k))?.paths.remove(0);
                            done.push("n2n".to_string());
                        }
                    }
                    None => return Err(e),
                    }
                }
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
        super::export::run(d, "relion5", &parent.to_string_lossy(), 1, &|i, n| stage(k)(super::steps::EXPORT, i, n))?;
        relion = Some(parent.join(format!("{name}_relion5")).to_string_lossy().into_owned());
        say(k, "export", super::notes::export("relion5", d.angles.len() - out_now(d).len(), relion.as_deref().unwrap_or("")));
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
    let used = d.alignment.as_ref().unwrap_or(&a);
    let settings = Tune {
        patch: Some(used.patch),
        axis: Some(used.axis),
        exclude: Some(out_now(d)),
        ctf_res: Some([res_low_a, res_high_a]),
        defocus: Some([df_min_a, df_max_a]),
        bin: Some(bin),
        thickness: Some(thickness),
        z_offset: Some(z_offset),
        method: Some(method),
        iterations: Some(iterations),
        lambda: Some(lambda),
        n2n_steps: Some(n2n_steps),
        max_astig: Some(max_astig_a),
        ctf_tile: Some(ctf_tile),
        phase_flip: Some(phase_flip),
        select_sigma: Some(sel.sigma),
        select_candidates: Some(sel.candidates),
        select_bin: Some(sel.bin),
        select_held: Some(sel.held),
    };
    let (summaries, step_metrics) = notes.finish();
    Ok(AutoResult { path, raw, look, relion, labels, note, done, timings, selection, levelled: [tilt_offset, place.y_slope.atan().to_degrees()], bin, thickness, residual: a.residual, defocus_um: sorted[sorted.len() / 2] / 1e4, summaries, step_metrics, settings, tuned: tune.clone(), ms: now.elapsed().as_secs_f64() * 1e3 })
}

fn method_name(m: recon::Method) -> &'static str {
    match m {
        recon::Method::Wbp => "wbp",
        recon::Method::Sirt => "sirt",
        recon::Method::Sart => "sart",
    }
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
    n2n_steps: usize,
    progress: [pipeline::Progress; 3],
) -> Result<Option<Look>> {
    let Some((made, mut look)) = reconstruct_look(d, raw_step, progress[0])? else { return Ok(None) };
    check_cancel()?;
    let path = pipeline::denoise(dev, d, &pipeline::DenoiseStep { source: Some(made), steps: n2n_steps }, progress[1])?.paths.remove(0);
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
    // 600 nm of depth is more than a lamella or a thin cell edge has.
    let depth = ((6000.0 / (px * probe as f64)).ceil() as usize).clamp(16, 512);
    let mut y_slope = 0.0;
    let mut offset = 0.0;
    let mut round = 0;
    let (vol, w, h) = loop {
        check_cancel()?;
        let (stack, w, h, angles) = output::aligned(img, a, probe, 0, 0, &|i, n| progress(super::steps::LEVEL, i, n))?;
        let params = recon::Params { thickness: depth, y_slope, ..Default::default() };
        let how = pipeline::Build { alignment: a, bin: probe, params: &params, ctf: None, ctf_3d: false };
        let vol = pipeline::volume(&how, stack, w, h, &angles)?;
        round += 1;
        if mode == Flatten::No {
            break (vol, w, h);
        }
        let Some([sx, sy, _]) = plane(&vol, w, h, depth) else { break (vol, w, h) };
        let sy = if level_y { sy } else { 0.0 };
        if (sx.abs() < LEVEL && sy.abs() < LEVEL) || round == 4 {
            break (vol, w, h);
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
            break (vol, w, h);
        }
        for v in &mut a.views {
            v.tilt = v.refined() + turn;
        }
        a.tilt_offset += turn;
        offset += turn;
        y_slope += sy;
    };
    let (lo, hi) = specimen_extent(&vol, w, h, depth);
    let scale = probe as f64 / bin as f64;
    // A margin of a quarter of the extent (at least 20 nm) on each side.
    let margin = ((hi - lo) as f64 / 4.0).max(200.0 / (px * probe as f64));
    let extent = ((hi - lo) as f64 + 2.0 * margin) * scale;
    let thickness = (extent.round() as usize).clamp(32, 2048);
    let centre = ((lo + hi) as f64 / 2.0 - (depth as f64 - 1.0) / 2.0) * scale;
    Ok(Placement { thickness: thickness.div_ceil(8) * 8, z_offset: centre, y_slope, tilt_offset: offset })
}

/// Band-pass of one section (Gaussian σ 1 minus σ 4 pixels): particle-sized
/// detail, neither pixel noise nor slow shading.
fn band_pass(s: &[f32], w: usize, h: usize) -> Vec<f32> {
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
    let (a, b) = (blur(s, 1.0), blur(s, 4.0));
    a.iter().zip(&b).map(|(a, b)| a - b).collect()
}

/// The plane z = sx·x + sy·y + c (sections, x and y in pixels from the
/// centre) through the middle of the specimen's band of detail: per block
/// of the view, the depth profile of band-passed power, its band taken
/// where it stands clearly above the quiet sections and its centre
/// weighted by the excess; blocks without a clear band are left out, and
/// the fit drops blocks far off it (local structure) twice.
pub fn plane(vol: &[f32], w: usize, h: usize, z: usize) -> Option<[f64; 3]> {
    use rayon::prelude::*;
    let plane = w * h;
    let power: Vec<Vec<f32>> = (0..z)
        .into_par_iter()
        .map(|k| band_pass(&vol[k * plane..(k + 1) * plane], w, h).into_iter().map(|v| v * v).collect())
        .collect();
    // About 12 blocks along the longer side, at least 16 pixels each.
    let side = (w.max(h) / 12).max(16);
    let (nx, ny) = ((w / side).max(1), (h / side).max(1));
    let mut points = Vec::new();
    for by in 0..ny {
        for bx in 0..nx {
            let (x0, x1, y0, y1) = (bx * w / nx, (bx + 1) * w / nx, by * h / ny, (by + 1) * h / ny);
            let raw: Vec<f64> = power
                .iter()
                .map(|p| (y0..y1).map(|y| p[y * w + x0..y * w + x1].iter().map(|&v| v as f64).sum::<f64>()).sum::<f64>())
                .collect();
            let prof: Vec<f64> = (0..z).map(|k| {
                let r = &raw[k.saturating_sub(2)..(k + 3).min(z)];
                r.iter().sum::<f64>() / r.len() as f64
            }).collect();
            let mut sorted = prof.clone();
            sorted.sort_by(f64::total_cmp);
            let median = sorted[z / 2];
            let mut dev: Vec<f64> = prof.iter().map(|p| (p - median).abs()).collect();
            dev.sort_by(f64::total_cmp);
            let spread = (dev[z / 2] * 1.4826).max(1e-12);
            let top = (0..z).max_by(|&a, &b| prof[a].total_cmp(&prof[b])).unwrap();
            if prof[top] < median + 6.0 * spread {
                continue;
            }
            // The band: the run around the peak clearly above the quiet
            // level. Not just the peak's half height: one bright surface
            // (contamination on a lamella) would then stand for the band in
            // some blocks and not in others, and tilt the fit
            // (EMPIAR-10988 TS_026: 3.6° found, 2.2° true).
            let cut = median + 3.0 * spread;
            let (mut lo, mut hi) = (top, top);
            while lo > 0 && prof[lo - 1] >= cut {
                lo -= 1;
            }
            while hi + 1 < z && prof[hi + 1] >= cut {
                hi += 1;
            }
            let (mut sum, mut at) = (0.0, 0.0);
            for k in lo..=hi {
                sum += prof[k] - median;
                at += (prof[k] - median) * k as f64;
            }
            let cx = (x0 + x1) as f64 / 2.0 - w as f64 / 2.0;
            let cy = (y0 + y1) as f64 / 2.0 - h as f64 / 2.0;
            points.push((cx, cy, at / sum, ((prof[top] - median) / spread).sqrt()));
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
    use rayon::prelude::*;
    let plane = w * h;
    let raw: Vec<f64> = (0..z)
        .into_par_iter()
        .map(|k| {
            let d = band_pass(&vol[k * plane..(k + 1) * plane], w, h);
            let m = d.iter().map(|&v| v as f64).sum::<f64>() / d.len() as f64;
            d.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / d.len() as f64
        })
        .collect();
    let detail: Vec<f64> = (0..z).map(|k| {
        let r: Vec<f64> = (k.saturating_sub(2)..(k + 3).min(z)).map(|j| raw[j]).collect();
        r.iter().sum::<f64>() / r.len() as f64
    }).collect();
    let mut sorted = detail.clone();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[z / 2];
    let mut dev: Vec<f64> = detail.iter().map(|d| (d - median).abs()).collect();
    dev.sort_by(f64::total_cmp);
    let spread = dev[z / 2] * 1.4826;
    let peak = sorted[z - 1];
    if peak < median + 4.0 * spread {
        return (z / 4, 3 * z / 4);
    }
    let cut = median + 3.0 * spread;
    // Runs above the cut, as (first, one past the last); one or two
    // sections alone are not a structure (the level is smoothed over five).
    let mut runs: Vec<(usize, usize)> = vec![];
    let mut k = 0;
    while k < z {
        if detail[k] >= cut {
            let first = k;
            while k < z && detail[k] >= cut {
                k += 1;
            }
            if k - first >= 3 {
                runs.push((first, k));
            }
        } else {
            k += 1;
        }
    }
    match (runs.first(), runs.last()) {
        (Some(a), Some(b)) => (a.0, b.1),
        _ => {
            // Only the peak itself stands out: out from it to the quiet level.
            let top = (0..z).max_by(|&a, &b| detail[a].total_cmp(&detail[b])).unwrap();
            let mut lo = top;
            while lo > 0 && detail[lo - 1] >= cut {
                lo -= 1;
            }
            let mut hi = top;
            while hi + 1 < z && detail[hi + 1] >= cut {
                hi += 1;
            }
            (lo, hi + 1)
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
}
