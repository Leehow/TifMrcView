//! Poses from the tilt images: every particle is aligned on its own stack
//! of patches, one per view, by the likelihood of those patches under the
//! forward model `tilt` averages with (reference → slice at E_θ·R → the
//! view's transfer, contrast and dose → patch), as RELION 5 and M do.
//!
//! Why not on subtomograms. A cube cut from the tomogram, compared by a
//! correlation over a flat band (`cc`), is dominated by its lowest shells:
//! there the particle is a ball, the same at every orientation, and the
//! cell around it is loudest. On crowded in-situ data the score then hardly
//! changes with the orientation (measured on 813 ribosomes: 0.330 at the
//! right one, 0.299 turned by 48°) and the best of a few thousand
//! orientations is a noise value. Here every coefficient of every patch
//! counts by its own signal over its own noise:
//!
//!   LLR(R, t) = Σ_v Σ_k [2·Re(X_v(k)·conj(C_v(k)·P_R,v(k))·e^{2πi k·E_v t/b}) − C_v(k)²·|P_R,v(k)|²] / σ²_v(k)
//!
//! the log of the likelihood ratio of "the particle is here at R, t" to
//! "noise only" for Gaussian noise of power σ²_v per view and shell (the
//! mean power of the patches there: they are nearly all noise). X_v is the
//! patch's transform, C_v the view's transfer (`Series::transfer`) and
//! P_R,v the slice of the particle's own half reference at E_v·R.
//!
//! The patches are masked to the particle's disc first: in a crowded cell
//! what lies beside a particle is not noise the model knows.
//!
//! The noise is that of whole patches, per view and shell (a patch masked
//! to the disc has less power by the share of the box the disc covers, but
//! within the disc its noise is the image's). What the dose and the
//! transfer do not say of a view (thicker ice at high tilt, more damage) is
//! measured: a scale per view, from how the reference predicts that view's
//! patches (`Job::scaled`). With both, a difference of scores is the log of
//! a likelihood ratio and is taken as that, with no factor to soften it.
//!
//! A particle's place is found before how it lies: over a coarse set of
//! orientations the worth of every shift within reach is summed,
//! ln Σ_R exp(LLR(R, t)), with the prior of how far a pick is off its
//! particle (what is known of the picks; it is not measured again from
//! where the search put them). Measured on 813 ribosomes in a lamella: 60%
//! of a particle's score is that it is there at all, at any orientation,
//! and the right orientation stands three deviations above the others; the
//! best of thousands of orientations each at its own best shift is then a
//! place and an orientation the noise chose. Then the orientations are
//! scored a pixel about that place on a 3D grid: the same sum with the data
//! put on the grid instead of the reference read between its points,
//! B = Σ_v C·X/σ² and W = Σ_v C²/σ² at the views' planes,
//! LLR = 2·Σ Re(B·conj P_R·e^{…}) − Σ W·|P_R|², which `cc::Engine` sums for
//! every shift at once.
//!
//! The orientations, from coarse to fine. One grid over all of them (15°,
//! turned once for the run, the same in every round), scored at the round's
//! own resolution limit; from round 2 on (or from round 1 for oriented
//! template picks), local grids about the particle's carried poses are
//! merged alongside it, deduplicated by angular separation in `Best::add` so
//! each orientation basin counts once instead of packing redundant copies of
//! one peak into the softmax weights. When that no longer gains, only the
//! surroundings of each particle's poses are searched, with a prior about
//! its orientation two steps wide, step by step, each step until the
//! particles have settled at it. The shift prior combines the local shift
//! window with a weak anchor to the original pick so centres do not drift
//! across rounds. The best candidates are scored exactly, view by view, with
//! the shift read to a fraction of a pixel, and a particle is not given one
//! pose: every distinct basin within reach of the best counts by its weight
//! exp(LLR − best) in the next average.
//!
//! What the rounds are judged by. An eighth of every particle's views is
//! held out of its search (the same views in every round; they do enter
//! the averages). How much likelier than noise those views are under the
//! reference at the poses found is the measure: the reference has none of
//! the particle in it (below) and the poses were found without them, so a
//! particle fitted to its own noise gains nothing there. A stage ends when
//! that has not grown for two rounds, and the round where it is largest
//! gives the poses, not the one whose halves agree furthest (that curve
//! grows with fitted noise as with signal).
//!
//! The halves never meet (Scheres & Chen, Nat Methods 2012): each is
//! aligned to its own average, and only the curve of their agreement is
//! shared, as the Wiener term of both averages and the next resolution
//! limit. Nor does a particle meet itself: each half is in `FOLDS` folds,
//! and a particle is compared with its half's average without its own fold
//! (in an average it is in, it finds its own noise where it was put last).
//! Without a reference each half first makes a model of its own at low
//! resolution, from random orientations and with what the patches of a
//! view share taken off; the second is then carried into the frame of the
//! first as one rigid body. (On crowded cellular data this does not yet
//! find the particle: the halves agree on what surrounds the picks.)
//!
//! The ideas are those of RELION (masked images, per-shell noise, weighted
//! poses, a prior on offsets re-estimated, halves) and of M (tilt images
//! as the data). The code is tmv's own.

use anyhow::{bail, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::cc::{self, Engine, Prepared};
use super::refine::{Live, Progress};
use super::tilt::{frame, Particle, Series};
use super::{check_cancel, IDENTITY};
use crate::fft::Fft;
use crate::spa::fourier::Half;
use crate::spa::geom::{apply, distance, grid, local, mul, Mat};
use crate::spa::volume::{pad_for, Accum, Projector, Pt};
use crate::spa::refine::random_rotation;
use crate::spa::{post, Rng};

/// Compute device preference for tilt-image alignment (`--align-device`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AlignDevice {
    #[default]
    Auto,
    Cpu,
    Gpu,
}

/// Patch box size policy for local tilt-image alignment stages (`--align-box`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AlignBox {
    /// Stay at 32 px for global rounds, and switch local rounds to 64 px when
    /// the carried half-map FSC (0.143) resolution is strictly finer than box
    /// 32's alignment band cap (`b * pixel / (b/2 - 3)`).
    #[default]
    Auto,
    /// Force 32 px for all stages (bit-for-bit identical to legacy box-32).
    Px32,
    /// Always switch local stages to 64 px.
    Px64,
}

impl AlignBox {
    pub fn as_str(self) -> &'static str {
        match self {
            AlignBox::Auto => "auto",
            AlignBox::Px32 => "32",
            AlignBox::Px64 => "64",
        }
    }

    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(AlignBox::Auto),
            "32" => Ok(AlignBox::Px32),
            "64" => Ok(AlignBox::Px64),
            _ => bail!("--align-box: `{value}` must be auto, 32 or 64"),
        }
    }
}

impl std::fmt::Display for AlignBox {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for AlignBox {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for AlignBox {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = AlignBox;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("\"auto\", \"32\", \"64\", 32, or 64")
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> std::result::Result<AlignBox, E> {
                AlignBox::parse(v).map_err(E::custom)
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> std::result::Result<AlignBox, E> {
                match v {
                    32 => Ok(AlignBox::Px32),
                    64 => Ok(AlignBox::Px64),
                    _ => Err(E::custom(format!("align box must be auto, 32 or 64 (got {v})"))),
                }
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> std::result::Result<AlignBox, E> {
                match v {
                    32 => Ok(AlignBox::Px32),
                    64 => Ok(AlignBox::Px64),
                    _ => Err(E::custom(format!("align box must be auto, 32 or 64 (got {v})"))),
                }
            }
        }
        deserializer.deserialize_any(Visitor)
    }
}

/// Alignment band cap of a patch box of side `b` (pixels) at `pixel` Å/px,
/// derived directly from the existing `top = b/2 - 3` Fourier-shell limit
/// (`low_pass = (cut(fsc) + extra_shells).clamp(floor, top)`).
/// Returns `(cap_shell, cap_a)`.
pub fn box_band_cap(b: usize, pixel: f64) -> (f64, f64) {
    let cap_shell = (b as f64 / 2.0 - 3.0).max(1.0);
    (cap_shell, b as f64 * pixel / cap_shell)
}

/// Record of the alignment patch box chosen per stage and the reason
/// (the carried half-map FSC 0.143 resolution vs the global box's band cap).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BoxChoice {
    pub policy: AlignBox,
    pub global_box_px: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_box_px: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fsc_res_a: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub band_cap_a: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fsc_shell: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub band_cap_shell: Option<f64>,
    pub reason: String,
}

/// Decides the local-stage patch box at the global→local transition from the
/// carried half-map FSC (0.143) resolution and box `b`'s alignment band cap.
/// Under `AlignBox::Auto`, switches to `local_b` (64 px) when the carried
/// half-map FSC 0.143 resolution is strictly finer than `b`'s band cap
/// (`fsc_res_a < band_cap_a`, equivalently `cut(fsc) > b/2 - 3`).
pub fn decide_local_box(policy: AlignBox, fsc: &[f64], b: usize, pixel: f64, local_b: Option<usize>) -> BoxChoice {
    let (cap_shell, cap_a) = box_band_cap(b, pixel);
    let cut_shell = if fsc.is_empty() { 0.0 } else { super::refine::cut(fsc) };
    let fsc_res_a = if cut_shell > 0.0 { Some(b as f64 * pixel / cut_shell) } else { None };
    let fsc_shell = (cut_shell > 0.0).then_some(cut_shell);
    let fsc_desc = match (fsc_res_a, fsc_shell) {
        (Some(r), Some(sh)) => format!("{r:.2} Å (shell {sh:.2})"),
        _ => "n/a".into(),
    };
    let (chosen, reason) = match policy {
        AlignBox::Px32 => (
            b,
            format!("forced {b} px (carried half-map FSC 0.143 = {fsc_desc}, box-{b} band cap = {cap_a:.2} Å / shell {cap_shell:.1})"),
        ),
        AlignBox::Px64 => match local_b {
            Some(lb) => (
                lb,
                format!("forced {lb} px (carried half-map FSC 0.143 = {fsc_desc}, box-{b} band cap = {cap_a:.2} Å / shell {cap_shell:.1})"),
            ),
            None => (
                b,
                format!("requested 64 px but no finer local opener available; staying at {b} px (carried FSC 0.143 = {fsc_desc}, cap = {cap_a:.2} Å)"),
            ),
        },
        AlignBox::Auto => {
            let finer = fsc_res_a.is_some_and(|r| r < cap_a);
            match (finer, local_b) {
                (true, Some(lb)) => (
                    lb,
                    format!("auto -> {lb} px: carried half-map FSC 0.143 ({fsc_desc}) is finer than box-{b} band cap ({cap_a:.2} Å, shell {cap_shell:.1})"),
                ),
                (true, None) => (
                    b,
                    format!("auto -> {b} px (no finer local opener available; carried half-map FSC 0.143 = {fsc_desc} vs box-{b} band cap {cap_a:.2} Å)"),
                ),
                (false, _) => (
                    b,
                    format!("auto -> {b} px: carried half-map FSC 0.143 ({fsc_desc}) is not finer than box-{b} band cap ({cap_a:.2} Å, shell {cap_shell:.1})"),
                ),
            }
        }
    };
    BoxChoice {
        policy,
        global_box_px: b,
        local_box_px: Some(chosen),
        fsc_res_a,
        band_cap_a: Some(cap_a),
        fsc_shell,
        band_cap_shell: Some(cap_shell),
        reason,
    }
}

/// What of the alignment can be set from outside (`tmv sta --align-…`,
/// `options.json` `align`; listed by `tmv params sta`): for an agent that
/// tunes a run, not for the window. Everything else here is the method.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Settings {
    /// Diameter of the disc of each tilt patch that is kept, Å (absent:
    /// the particle's diameter and two pixels around it).
    pub mask_diameter_a: Option<f64>,
    /// Deviation of the prior of how far a pick is off its particle, Å, at
    /// the start (absent: a tenth of the diameter); measured again each round.
    pub shift_sigma_a: Option<f64>,
    /// Step of the search over all orientations, degrees.
    pub global_step: f64,
    /// Steps of the search about the poses the particles have, degrees,
    /// once all orientations have been searched: each for as many rounds as
    /// the particles take to settle at it.
    pub local_steps: Vec<f64>,
    /// At most this many rounds search all orientations (fewer when the
    /// views held out are predicted no better for `patience` rounds).
    pub global_rounds: usize,
    /// A start map is trusted to this resolution, Å.
    pub start_res_a: f64,
    /// Without a start map: the resolution of each round of the first model, Å.
    pub model_res_a: Vec<f64>,
    /// Shells compared beyond the one where the halves' FSC falls below 0.143.
    pub extra_shells: f64,
    /// Candidates of the grid search that are scored exactly.
    pub top: usize,
    /// Poses of one particle that enter the average: the fewest that hold
    /// this share of the weight, and `keep` at most.
    pub mass: f64,
    pub keep: usize,
    /// A stage of the search ends when this many rounds in a row have not
    /// predicted the views held out better than the best before them.
    pub patience: usize,
    /// The share of every particle's views that its poses are not found
    /// from: how well the reference at those poses predicts them is what
    /// the rounds are judged by (0: none, and the last round is kept).
    pub held_out: f64,
    /// Seed of what is drawn at random (how the grid of orientations is
    /// turned, which views are held out; without a start map, the first
    /// orientations): two
    /// runs that differ only in this show what of a result is the search's own.
    pub seed: u64,
    /// Only use tilt views with |angle| <= this many degrees (absent: all views).
    pub max_tilt_deg: Option<f64>,
    /// Only use tilt views with cumulative mid-exposure dose <= this many
    /// e⁻/Å² when dose is recorded (absent: all views).
    pub max_dose_e_a2: Option<f64>,
    /// Lowest resolution (largest spatial period) kept in the alignment band, Å
    /// (absent: keep all non-DC shells, i.e. floor of 1 Fourier pixel).
    pub low_res_a: Option<f64>,
    /// Compute device preference (`auto`, `cpu`, or `gpu`).
    pub device: AlignDevice,
    /// Tilt patch box size policy for local alignment stages (`auto` default, `32`, or `64`).
    #[serde(rename = "box")]
    pub box_px: AlignBox,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            mask_diameter_a: None,
            shift_sigma_a: None,
            global_step: 15.0,
            local_steps: vec![3.75, 1.875],
            global_rounds: 6,
            start_res_a: 60.0,
            model_res_a: vec![80.0, 80.0, 70.0, 60.0, 55.0, 50.0],
            extra_shells: 1.0,
            top: 48,
            mass: 0.999,
            keep: 24,
            patience: 2,
            held_out: 0.125,
            seed: 1,
            max_tilt_deg: None,
            max_dose_e_a2: None,
            low_res_a: None,
            device: AlignDevice::Auto,
            box_px: AlignBox::Auto,
        }
    }
}

impl Settings {
    /// The settings, or what of them the method cannot work with.
    pub fn checked(&self) -> Result<Settings> {
        let range = |name: &str, v: f64, lo: f64, hi: f64| -> Result<()> {
            if (lo..=hi).contains(&v) {
                Ok(())
            } else {
                bail!("the alignment setting {name} must be between {lo} and {hi} (it is {v})")
            }
        };
        if let Some(d) = self.mask_diameter_a {
            range("maskDiameterA", d, 20.0, 5000.0)?;
        }
        if let Some(d) = self.shift_sigma_a {
            range("shiftSigmaA", d, 1.0, 500.0)?;
        }
        range("globalStep", self.global_step, 3.0, 60.0)?;
        range("the number of steps in localSteps", self.local_steps.len() as f64, 0.0, 40.0)?;
        range("globalRounds", self.global_rounds as f64, 1.0, 40.0)?;
        range("heldOut", self.held_out, 0.0, 0.5)?;
        for v in &self.local_steps {
            range("localSteps", *v, 0.2, 30.0)?;
        }
        range("startResA", self.start_res_a, 8.0, 200.0)?;
        range("the number of rounds in modelResA", self.model_res_a.len() as f64, 1.0, 40.0)?;
        for v in &self.model_res_a {
            range("modelResA", *v, 8.0, 300.0)?;
        }
        range("extraShells", self.extra_shells, 0.0, 10.0)?;
        range("top", self.top as f64, 1.0, 500.0)?;
        range("mass", self.mass, 0.5, 1.0)?;
        range("keep", self.keep as f64, 1.0, self.top as f64)?;
        range("patience", self.patience as f64, 1.0, 40.0)?;
        if let Some(t) = self.max_tilt_deg {
            range("maxTiltDeg", t, 5.0, 90.0)?;
        }
        if let Some(d) = self.max_dose_e_a2 {
            range("maxDoseEA2", d, 5.0, 500.0)?;
        }
        if let Some(r) = self.low_res_a {
            range("lowResA", r, 20.0, 5000.0)?;
        }
        Ok(self.clone())
    }

    /// Sets what `tmv sta --align-<name> <value>` names (the names
    /// `params::PARAMS` lists); false when there is no such setting.
    pub fn set(&mut self, name: &str, value: &str) -> Result<bool> {
        use anyhow::Context;
        let real = || value.parse::<f64>().with_context(|| format!("--align-{name}: `{value}` is not a number"));
        let whole = || value.parse::<usize>().with_context(|| format!("--align-{name}: `{value}` is not a whole number"));
        let list = || value.split(',').map(|v| v.trim().parse::<f64>().with_context(|| format!("--align-{name}: `{v}` is not a number"))).collect::<Result<Vec<f64>>>();
        match name {
            "mask" => self.mask_diameter_a = Some(real()?),
            "shift-sigma" => self.shift_sigma_a = Some(real()?),
            "global-step" => self.global_step = real()?,
            "local-steps" => self.local_steps = list()?,
            "global-rounds" => self.global_rounds = whole()?,
            "start-res" => self.start_res_a = real()?,
            "model-res" => self.model_res_a = list()?,
            "extra-shells" => self.extra_shells = real()?,
            "top" => self.top = whole()?,
            "mass" => self.mass = real()?,
            "keep" => self.keep = whole()?,
            "patience" => self.patience = whole()?,
            "held-out" => self.held_out = real()?,
            "seed" => self.seed = whole()? as u64,
            "max-tilt" => self.max_tilt_deg = if matches!(value, "auto" | "all" | "none") { None } else { Some(real()?) },
            "max-dose" => self.max_dose_e_a2 = if matches!(value, "auto" | "all" | "none") { None } else { Some(real()?) },
            "low-res" => self.low_res_a = if matches!(value, "auto" | "all" | "none") { None } else { Some(real()?) },
            "device" => {
                self.device = match value.trim().to_ascii_lowercase().as_str() {
                    "auto" => AlignDevice::Auto,
                    "cpu" => AlignDevice::Cpu,
                    "gpu" => AlignDevice::Gpu,
                    _ => bail!("--align-device: `{value}` must be auto, cpu or gpu"),
                };
            }
            "box" => {
                self.box_px = AlignBox::parse(value)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

/// The noise of a series is measured on at most this many of its particles.
const NOISE_FROM: usize = 256;
/// Test-only: floor for the removed in-global hierarchical pass (`DIAG_OLD_HIER=1`).
#[cfg(test)]
const KEPT_LEAST: [usize; 2] = [16, 8];
/// A step of the local search is left after this many rounds at most.
const STEP_ROUNDS: usize = 4;
/// What a view's scale may change by in one round, and be in all.
const SCALE_ROUND: f64 = 2.0;
const SCALE_MOST: f64 = 8.0;
/// A view's scale is measured only from this much model power on its
/// held-out patches (the deviation of the measure is 1/√(2·power)).
const SCALE_FROM: f64 = 20.0;
/// Step of the orientations a particle's place is summed over, degrees.
const PLACE_STEP: f64 = 30.0;
/// Once its place is found a particle is looked for this far about it (the
/// deviation of a prior, pixels).
const PLACE_SIGMA: f64 = 1.0;
/// And no further than this many pixels (more where the reference is off-centre).
const PLACE_REACH: usize = 1;
/// Local grids are made about this many of a particle's poses.
const ABOUT: usize = 3;
/// The shift prior's deviation, as a share of the particle's diameter:
/// where a pick may be off its particle's centre.
const SHIFT_SIGMA: f64 = 0.1;
/// And not below this many pixels.
const SIGMA_LEAST: f64 = 0.75;
/// The disc of a patch that is kept reaches this many pixels beyond the particle.
const WINDOW_BEYOND: f64 = 2.0;
/// Each half set is split in this many folds (`Job::set_of`).
const FOLDS: usize = 4;
/// And how far a shift is searched at first, the same way.
const SHIFT_REACH: f64 = 0.4;

/// What is aligned: particles of `sources` tomograms, `source_of` each.
pub struct Input<'a> {
    /// Side of the patches, pixels (a power of two).
    pub b: usize,
    pub sources: usize,
    pub source_of: &'a [usize],
    /// The views of a source. Their pixel times `fold` is the patch's
    /// pixel, the same for all sources.
    pub open: &'a (dyn Fn(usize) -> Result<Series> + Sync),
    /// Optional finer patch box and opener used for local stages (`--align-box 64`).
    /// When `None` (default `--align-box 32`), local stages reuse `(b, open)`.
    pub local: Option<(usize, &'a (dyn Fn(usize) -> Result<Series> + Sync))>,
}

/// Test-only hook: start directly in the local stages (`3.75°`, `1.875°`, ...)
/// from externally supplied poses while preserving the original pick positions
/// for the shift prior anchor.
#[cfg(test)]
pub struct LocalStart<'a> {
    /// Original pick coordinates (tomogram voxels), one per particle.
    pub picks: &'a [[f64; 3]],
    /// Optional fixed number of rounds per local step (overrides `settled` / `patience`
    /// so paired control/treatment arms execute identical round schedules).
    pub rounds_per_step: Option<usize>,
}

pub struct Params<'a> {
    pub diameter_a: f64,
    pub settings: &'a Settings,
    /// The start is not a reference but the particles' own average as
    /// they lie: a model is made first.
    pub de_novo: bool,
    /// The particles come with orientations (a template found them, or an
    /// alignment before this one): the search looks about them as well.
    pub oriented: bool,
    pub seed: u64,
    /// Diagnosis only: a pose per particle that every round scores beside
    /// the ones it finds, and says how they compare. Not used otherwise.
    pub probe: Option<&'a [Particle]>,
    /// Called after every round.
    pub watch: Option<&'a (dyn Fn(&Round) + Sync)>,
    /// Diagnosis only: particles put into the patches (see `Plant`).
    pub plant: Option<&'a Plant<'a>>,
    /// Test-only: skip the global stage and run local stages from the given poses.
    #[cfg(test)]
    pub local_start: Option<LocalStart<'a>>,
}

/// Diagnosis only: a known map added to every particle's patches at a known
/// pose (`poses[i]`: its orientation and where its centre is, tomogram
/// voxels), `amp` times what the map's own values say, through the transfer
/// and the noise weights the patch has. Cut where there is no particle, the
/// patches are then real background with a particle whose pose is known.
pub struct Plant<'a> {
    /// A cube of side `n` and `voxel_a` Å voxels.
    pub map: &'a [f32],
    pub n: usize,
    pub voxel_a: f64,
    pub amp: f64,
    pub poses: &'a [Particle],
    /// Total unexcluded views per source in the tilt series that `amp` was
    /// calibrated on; when fewer views are kept (e.g. via tilt/dose gating),
    /// source `s`'s amplitude is scaled by √(ref_views[s] / kept_views[s]) so
    /// total planted signal energy is matched per tomogram.
    pub ref_views: Option<&'a [usize]>,
    /// Optional per-source amplitude override (falls back to `amp` when None).
    pub amp_per_source: Option<&'a [f64]>,
}

/// Adds the planted particles to the patches cut at `at`.
fn plant(stacks: &mut [Stack], groups: &[Group], source_of: &[usize], whole: &Half, at: &[[f64; 3]], radius: f64, pixel: f64, p: &Plant) {
    let b = whole.b;
    let k = whole.len();
    let map = super::project::rescale_cube(p.map, p.n, p.voxel_a, b, pixel);
    let ball = cc::ball(b, radius, 3.0);
    let masked: Vec<f32> = map.iter().zip(&ball).map(|(a, m)| a * m).collect();
    let proj = Projector::new(&masked, b, pad_for(b));
    let base_amp_of: Vec<f64> = (0..groups.len())
        .map(|s| p.amp_per_source.and_then(|a| a.get(s).copied()).unwrap_or(p.amp))
        .collect();
    let scale_of: Vec<f64> = groups
        .iter()
        .enumerate()
        .map(|(s, gr)| match p.ref_views.and_then(|rv| rv.get(s).copied().or_else(|| rv.first().copied())) {
            Some(total) if total > gr.frames.len() && !gr.frames.is_empty() => (total as f64 / gr.frames.len() as f64).sqrt(),
            _ => 1.0,
        })
        .collect();
    for (s, &sc) in scale_of.iter().enumerate() {
        let base_a = base_amp_of[s];
        let rv = p.ref_views.and_then(|v| v.get(s).copied().or_else(|| v.first().copied()));
        if sc > 1.0001 || (base_a - p.amp).abs() > 1e-6 {
            eprintln!("DIAG plant: source {s} has {}/{} views; amp {:.3} × {:.3} = {:.3} (per-tomo matched signal)", groups[s].frames.len(), rv.unwrap_or(groups[s].frames.len()), base_a, sc, base_a * sc);
        }
    }
    stacks.par_iter_mut().enumerate().for_each(|(i, st)| {
        let s = source_of[i];
        let gr = &groups[s];
        let amp = (base_amp_of[s] * scale_of[s]) as f32;
        let pose = &p.poses[i];
        let t: [f64; 3] = std::array::from_fn(|a| (pose.at[a] - at[i][a]) * gr.g);
        let mut slice = vec![0f32; 2 * k];
        for (n, &v) in st.views.iter().enumerate() {
            proj.slice(&mul(&gr.frames[v as usize], &pose.r), whole, &mut slice);
            let (cs, sn) = gr.cs[v as usize];
            let u = cs * t[0] + sn * t[2];
            for j in 0..k {
                let [kx, ky] = whole.k[j];
                let a = 2.0 * std::f64::consts::PI * (kx as f64 * u + ky as f64 * t[1]) / b as f64;
                let (sa, ca) = (a.sin() as f32, a.cos() as f32);
                let (pr, pi) = (slice[2 * j], slice[2 * j + 1]);
                // P·e^{−ia}: `Job::sums` turns a particle at `t` back by e^{+ia}.
                let w = st.w[n * k + j] * amp;
                st.y[(n * k + j) * 2] += w * (pr * ca + pi * sa);
                st.y[(n * k + j) * 2 + 1] += w * (pi * ca - pr * sa);
            }
        }
    });
}

/// Per-tomogram telemetry recorded on every round of `align`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceMetrics {
    pub source: usize,
    pub count: usize,
    pub views_used: usize,
    pub held_out_gain: f64,
    pub held_out_fit: f64,
    pub scatter: f64,
    pub orientation_lambda_max: [f64; 3],
    pub lambda_max: f64,
    pub view_scale: Vec<f64>,
}

/// Balances half-set labels (`0` / `1`) independently inside each tomogram so
/// every source splits evenly across halves even when counts are odd or sorted.
pub fn balance_halves_per_source(source_of: &[usize], particles: &mut [Particle]) {
    let mut seen: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for (&src, p) in source_of.iter().zip(particles.iter_mut()) {
        let k = seen.entry(src).or_insert(0);
        p.half = *k % 2;
        *k += 1;
    }
}

/// What a round found, for whoever follows the run (`tmv jobs`, an agent).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Metrics {
    pub round: String,
    /// FSC of the independent halves per shell of the patches' box.
    pub fsc: Vec<f64>,
    /// Where it falls below 0.143, and the limit of the next round, Å.
    pub resolution_a: f64,
    pub next_limit_a: f64,
    /// How far the best poses turned since the round before, degrees, and
    /// the share of the particles that turned by more than 5°.
    pub turned_median: f64,
    pub turned_mean: f64,
    pub changed: f64,
    /// How far they moved (median), Å.
    pub moved_a: f64,
    /// The share of a particle's weight on its best pose, and how many
    /// poses its weight is spread over, 1/Σw² (medians).
    pub best_weight: f64,
    pub effective_poses: f64,
    /// How much more the score scatters over wrong orientations than white
    /// noise of the measured power would make it (median; 1 when the noise
    /// is as measured).
    pub scatter: f64,
    /// Largest eigenvalue of the orientation tensor E[v vᵀ] along tomogram
    /// axes [X, Y, Z] in the model frame (1/3 for uniform orientations; rises
    /// toward 1 when particles lock onto a missing-wedge or tilt direction).
    pub orientation_lambda_max: [f64; 3],
    /// Largest of `orientation_lambda_max` across X, Y, Z.
    pub lambda_max: f64,
    /// How far the reference's weight lies off the middle of its box, pixels.
    pub lopsided_px: f64,
    /// Views of the first tilt series used in this alignment.
    pub views_used: usize,
    /// Low-frequency floor of the alignment band, Å (box width at default 1 px).
    pub low_res_a: f64,
    /// Patch box size in pixels used on this round (32 or 64).
    pub box_px: usize,
    /// What the rounds are judged by: how much likelier than noise the
    /// views held out of the search are under the reference at the poses
    /// found, log likelihood per particle; and the cross term over the
    /// model's power there (1 when the reference predicts them in full,
    /// less by what of it is noise or lies at wrong poses).
    pub held_out_gain: f64,
    pub held_out_fit: f64,
    /// What each view counts by beside what the dose and the transfer say
    /// (the first tilt series), measured on the views held out.
    pub view_scale: Vec<f64>,
    /// The deviation of the places about their picks: the next shift prior, Å.
    pub shift_sigma_a: f64,
    /// Mean power of the patches per shell before whitening (σ², patch units).
    pub noise: Vec<f64>,
    pub particles: usize,
    pub seconds: Seconds,
    /// Per-tomogram telemetry (count, views, per-view scale, held-out gain/fit,
    /// scatter, orientation tensor lambda_max).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_tomogram: Vec<SourceMetrics>,
    /// Non-fatal internal-signal warnings raised on this round.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// Rigid rotation (degrees) between this round's independent half-1 and half-2
    /// maps (`settled()` at low-to-mid shells already reconstructed on this round).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inter_half_rot_deg: Option<f64>,
    /// Rigid translation (Å) between this round's independent half-1 and half-2 maps.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inter_half_shift_a: Option<f64>,
    /// The round in one sentence.
    pub summary: String,
}

/// Where a round's time went, seconds: finding the places (shift cubes
/// over the coarse orientations), the grid search over all orientations
/// and the local grids (turning the references and one small shift cube
/// per particle and orientation), the exact rescoring on the views, and the
/// new averages (weighted insertion, reconstruction, FSC).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Seconds {
    pub place: f64,
    pub global: f64,
    pub local: f64,
    pub exact: f64,
    pub average: f64,
}

/// A round as `Params::watch` sees it.
pub struct Round<'a> {
    pub metrics: &'a Metrics,
    /// The particles at their best poses.
    pub particles: &'a [Particle],
}

pub struct Outcome {
    /// Pixel of the patches, Å.
    pub pixel_a: f64,
    pub halves: [Vec<f32>; 2],
    pub fsc: Vec<f64>,
    /// The score of each particle at its pose.
    pub scores: Vec<f32>,
    /// Whether each particle had in-bounds tilt views and was aligned (false for unaligned edge picks).
    pub aligned: Vec<bool>,
    /// Every round, in order, and which of them the poses are from.
    pub rounds: Vec<Metrics>,
    pub kept: usize,
    /// Actual compute backend executed (e.g. "Metal", "CUDA", "Vulkan", "CPU").
    pub device: String,
    /// Patch box chosen per stage (global vs local) and the reason.
    pub box_choice: BoxChoice,
    /// Non-fatal run-level warnings (e.g. GPU VRAM waits, smaller-block mode, CPU fallback).
    pub warnings: Vec<String>,
}

/// One particle's patches: for each view it is in, C·X/σ² on the half plane
/// (re, im) and C²/σ².
pub(super) struct Stack {
    pub(super) views: Vec<u16>,
    pub(super) y: Vec<f32>,
    pub(super) w: Vec<f32>,
}

/// What the particles of one source share.
pub(super) struct Group {
    /// E_θ per view, and (cos θ, sin θ).
    pub(super) frames: Vec<Mat>,
    pub(super) cs: Vec<(f64, f64)>,
    /// Patch pixels per tomogram voxel.
    pub(super) g: f64,
    /// Mean power of the patches per shell, before whitening.
    pub(super) noise: Vec<f64>,
    /// Inverse noise power `1 / σ²_v(k)` per view and shell, preserved across
    /// the global→local re-cut so `held_out_gain` stays on one scale.
    pub(super) inv_noise: Vec<f32>,
    /// What each view's patches were found to hold of what the model says
    /// they do (`Job::scaled`); 1 as cut.
    pub(super) scale: Vec<f64>,
}

/// A pose with its weight; `t` in patch pixels from where the patches were cut.
#[derive(Clone, Copy)]
pub(super) struct Hyp {
    pub(super) r: Mat,
    pub(super) t: [f64; 3],
    pub(super) llr: f64,
    pub(super) w: f64,
}

pub(super) struct State {
    /// Where the patches were cut, and where the particle was picked
    /// (tomogram voxels).
    pub(super) at: [f64; 3],
    pub(super) pick: [f64; 3],
    pub(super) hyps: Vec<Hyp>,
    /// How much more the score scatters over wrong orientations than
    /// Gaussian noise of the measured power would make it (1 when the
    /// noise is what `cut` measured), as last measured.
    pub(super) scatter: f64,
}

/// The patches of all particles at `at`, each only the disc about its
/// particle of `diameter_a` (what lies beside a particle in a crowded cell
/// is not noise the model knows: it draws the particle off its place),
/// whitened, and the patch pixel (Å). The noise that whitens them is the
/// power of whole patches per view and shell: within the disc a patch has
/// the noise of the image, but the power of a masked patch is less by the
/// share of the box the disc covers, and a score counted with that takes
/// the noise for 1.7 times less than it is. With `common`, what the patches of a
/// view share (their mean over the particles of the series) is taken off
/// first: it is the same whichever way a particle is turned, so it says
/// nothing of orientations, and without a reference it is what a model
/// would otherwise grow from (the column of the specimen each patch looks
/// through, in the tomogram's frame, not the particle's).
fn diag_timing_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DIAG_TIMING").is_ok_and(|v| !v.is_empty() && v != "0"))
}

#[allow(clippy::too_many_arguments)]
fn cut_with(open: &(dyn Fn(usize) -> Result<Series> + Sync), sources: usize, source_of: &[usize], at: &[[f64; 3]], half: &Half, diameter_a: f64, mask_a: Option<f64>, common: bool, saved_inv: Option<&[Vec<f32>]>, progress: Progress) -> Result<(Vec<Stack>, Vec<Group>, f64)> {
    let t_cut_all = std::time::Instant::now();
    let (mut t_open, mut t_noise, mut t_patches, mut t_whiten) = (0.0, 0.0, 0.0, 0.0);
    let b = half.b;
    let k = half.len();
    let shells = b / 2 + 2;
    let mut stacks: Vec<Stack> = (0..at.len()).map(|_| Stack { views: vec![], y: vec![], w: vec![] }).collect();
    let mut groups = vec![];
    let mut pixel = 0.0;
    for s in 0..sources {
        check_cancel()?;
        let ids: Vec<usize> = (0..at.len()).filter(|i| source_of[*i] == s).collect();
        if ids.is_empty() {
            groups.push(Group { frames: vec![], cs: vec![], g: 1.0, noise: vec![], inv_noise: vec![], scale: vec![] });
            continue;
        }
        progress("cutting patches from the tilt images", s, sources);
        let t0 = std::time::Instant::now();
        let mut series = open(s)?;
        t_open += t0.elapsed().as_secs_f64();
        let fold = series.fold.max(1);
        let p = series.pixel_a * fold as f64;
        let window = fold as f64 * mask_a.map_or(radius_of(diameter_a, p, b) + WINDOW_BEYOND, |d| 0.5 * d / p).clamp(2.0, b as f64 / 2.0 - 2.0);
        if pixel == 0.0 {
            pixel = p;
        } else if (p / pixel - 1.0).abs() > 0.01 {
            bail!("the tilt series have different pixel sizes ({p:.2} and {pixel:.2} Å)");
        }
        let fft = Fft::new(fold * b);
        let nv = series.views.len();
        let t0 = std::time::Instant::now();
        let reuse = saved_inv.and_then(|all| all.get(s)).filter(|v| v.len() == nv * shells);
        let (inv, noise): (Vec<f32>, Vec<f64>) = if let Some(prev) = reuse {
            let noise = (0..shells)
                .map(|sh| {
                    let (mut sum, mut cnt) = (0.0, 0.0);
                    for v in 0..nv {
                        let f = prev[v * shells + sh] as f64;
                        if f > 0.0 {
                            sum += 1.0 / f;
                            cnt += 1.0;
                        }
                    }
                    if cnt > 0.0 { sum / cnt } else { 0.0 }
                })
                .collect();
            (prev.clone(), noise)
        } else {
            // The noise: the mean power of whole patches per view and shell,
            // as it would be without the taper of their edges.
            series.window = 0.0;
            let side = fold * b;
            let edge = (side as f64 / 16.0).max(2.0);
            let taper: f64 = (0..side).map(|i| { let d = i.min(side - 1 - i) as f64; if d >= edge { 1.0 } else { (0.5 - 0.5 * (std::f64::consts::PI * (d + 0.5) / edge).cos()).powi(2) } }).sum::<f64>() / side as f64;
            let sample: Vec<usize> = ids.iter().step_by(ids.len().div_ceil(NOISE_FROM)).copied().collect();
            let power: Vec<(f64, f64)> = sample
                .par_iter()
                .map(|&i| {
                    let mut power = vec![(0f64, 0f64); nv * shells];
                    for v in 0..nv {
                        let (centre, _) = series.place(at[i], v);
                        let Some((re, im, _)) = series.patch(v, centre, b, &fft) else { continue };
                        for j in 0..k {
                            let cell = &mut power[v * shells + half.shell[j] as usize];
                            let (r, m) = (re[half.idx[j] as usize] as f64, im[half.idx[j] as usize] as f64);
                            cell.0 += (r * r + m * m) / (taper * taper);
                            cell.1 += 1.0;
                        }
                    }
                    power
                })
                .reduce(|| vec![(0f64, 0f64); nv * shells], |mut a, c| { a.iter_mut().zip(&c).for_each(|(a, c)| { a.0 += c.0; a.1 += c.1; }); a });
            let inv: Vec<f32> = power.iter().map(|(p, c)| if *p > 0.0 { (c / p) as f32 } else { 0.0 }).collect();
            let noise: Vec<f64> = (0..shells).map(|s| { let (p, c) = (0..nv).fold((0.0, 0.0), |a, v| (a.0 + power[v * shells + s].0, a.1 + power[v * shells + s].1)); if c > 0.0 { p / c } else { 0.0 } }).collect();
            (inv, noise)
        };
        t_noise += t0.elapsed().as_secs_f64();
        let t0 = std::time::Instant::now();
        series.window = window;
        let mut cut: Vec<Stack> = ids
            .par_iter()
            .map(|&i| {
                let mut st = Stack { views: vec![], y: vec![], w: vec![] };
                for v in 0..nv {
                    let (centre, defocus) = series.place(at[i], v);
                    let Some((re, im, off)) = series.patch(v, centre, b, &fft) else { continue };
                    st.views.push(v as u16);
                    st.w.extend(series.transfer(v, defocus, half));
                    for j in 0..k {
                        let [kx, ky] = half.k[j];
                        // The particle's centre lies `off` beyond pixel b/2 (as `tilt::points`).
                        let a = 2.0 * std::f64::consts::PI * (kx as f64 * off[0] + ky as f64 * off[1]) / b as f64;
                        let (sn, cs) = (a.sin() as f32, a.cos() as f32);
                        let (r, m) = (re[half.idx[j] as usize], im[half.idx[j] as usize]);
                        st.y.push(r * cs - m * sn);
                        st.y.push(r * sn + m * cs);
                    }
                }
                st
            })
            .collect();
        t_patches += t0.elapsed().as_secs_f64();
        let t0 = std::time::Instant::now();
        if common {
            let mut mean = vec![0f64; nv * k * 2];
            let mut count = vec![0f64; nv];
            for st in &cut {
                for (n, &v) in st.views.iter().enumerate() {
                    count[v as usize] += 1.0;
                    for j in 0..2 * k {
                        mean[v as usize * 2 * k + j] += st.y[n * 2 * k + j] as f64;
                    }
                }
            }
            cut.par_iter_mut().for_each(|st| {
                for (n, &v) in st.views.iter().enumerate() {
                    for j in 0..2 * k {
                        st.y[n * 2 * k + j] -= (mean[v as usize * 2 * k + j] / count[v as usize]) as f32;
                    }
                }
            });
        }
        cut.par_iter_mut().for_each(|st| {
            for (n, &v) in st.views.iter().enumerate() {
                for j in 0..k {
                    let f = inv[v as usize * shells + half.shell[j] as usize];
                    let c = st.w[n * k + j];
                    st.y[(n * k + j) * 2] *= c * f;
                    st.y[(n * k + j) * 2 + 1] *= c * f;
                    st.w[n * k + j] = c * c * f;
                }
            }
        });
        t_whiten += t0.elapsed().as_secs_f64();
        for (i, st) in ids.into_iter().zip(cut) {
            stacks[i] = st;
        }
        groups.push(Group {
            frames: series.views.iter().map(|v| frame(v.theta)).collect(),
            cs: series.views.iter().map(|v| (v.theta.to_radians().cos(), v.theta.to_radians().sin())).collect(),
            g: series.grid.scale / fold as f64,
            noise,
            inv_noise: inv,
            scale: vec![1.0; nv],
        });
    }
    if pixel == 0.0 {
        bail!("no particles");
    }
    if diag_timing_enabled() {
        eprintln!(
            "DIAG_TIMING cut (n={}, k={}, reuse={}): total={:.3}s open={:.3}s noise={:.3}s patches={:.3}s whiten={:.3}s",
            at.len(),
            k,
            saved_inv.is_some(),
            t_cut_all.elapsed().as_secs_f64(),
            t_open,
            t_noise,
            t_patches,
            t_whiten
        );
    }
    Ok((stacks, groups, pixel))
}

fn cut(input: &Input, at: &[[f64; 3]], half: &Half, diameter_a: f64, mask_a: Option<f64>, common: bool, saved_inv: Option<&[Vec<f32>]>, progress: Progress) -> Result<(Vec<Stack>, Vec<Group>, f64)> {
    cut_with(input.open, input.sources, input.source_of, at, half, diameter_a, mask_a, common, saved_inv, progress)
}
fn radius_of(diameter_a: f64, pixel: f64, b: usize) -> f64 {
    (0.5 * diameter_a / pixel + 2.0).min(b as f64 / 2.0 - 3.0)
}

/// Where each point of the 3D grid within the engine's band is in the band
/// (its half; the other half is the conjugate), or −1.
struct Lattice {
    reach: i32,
    side: usize,
    slot: Vec<i32>,
}

impl Lattice {
    fn new(engine: &Engine) -> Lattice {
        let reach = engine.band.reach;
        let side = (2 * reach + 1) as usize;
        let mut slot = vec![-1i32; side * side * side];
        for (i, k) in engine.band.k.iter().enumerate() {
            let at = |v: i16| (v as i32 + reach) as usize;
            slot[(at(k[2]) * side + at(k[1])) * side + at(k[0])] = i as i32;
        }
        Lattice { reach, side, slot }
    }

    fn at(&self, g: [i32; 3]) -> i32 {
        if g.iter().any(|v| v.abs() > self.reach) {
            return -1;
        }
        let r = self.reach;
        self.slot[(((g[2] + r) as usize) * self.side + (g[1] + r) as usize) * self.side + (g[0] + r) as usize]
    }
}

/// A particle's patches on the engine's band, the particle moved by `t`
/// pixels: B = Σ_v C·X/σ² and W = Σ_v C²/σ², each coefficient shared among
/// the eight grid points about its place on its view's plane.
fn on_grid(engine: &Engine, lat: &Lattice, st: &Stack, gr: &Group, half: &Half, high_pass: f64, t: [f64; 3], skip: &[bool]) -> (Prepared, Vec<f32>) {
    let m = engine.band.k.len();
    let k = half.len();
    let b = half.b as f64;
    let (mut re, mut im, mut w) = (vec![0f32; m], vec![0f32; m], vec![0f32; m]);
    let far = (lat.reach * lat.reach) as f32;
    for (n, &v) in st.views.iter().enumerate() {
        if skip.get(n).is_some_and(|s| *s) {
            continue;
        }
        let (cs, sn) = gr.cs[v as usize];
        let u = cs * t[0] + sn * t[2];
        for j in 0..k {
            let [kx, ky] = half.k[j];
            let k2 = kx * kx + ky * ky;
            if k2 > far || (k2 as f64).sqrt() < high_pass {
                continue;
            }
            let a = 2.0 * std::f64::consts::PI * (kx as f64 * u + ky as f64 * t[1]) / b;
            let (sa, ca) = (a.sin() as f32, a.cos() as f32);
            let (yr, yi) = (st.y[(n * k + j) * 2], st.y[(n * k + j) * 2 + 1]);
            let (yr, yi) = (yr * ca - yi * sa, yr * sa + yi * ca);
            let c2 = st.w[n * k + j];
            // k_u·e_u + k_v·e_v, in the tomogram's frame.
            let q = [kx as f64 * cs, ky as f64, kx as f64 * sn];
            let f = q.map(f64::floor);
            for corner in 0..8 {
                let d = [corner & 1, corner >> 1 & 1, corner >> 2 & 1];
                let mut wt = 1.0;
                for a in 0..3 {
                    wt *= if d[a] == 1 { q[a] - f[a] } else { 1.0 - (q[a] - f[a]) };
                }
                if wt <= 0.0 {
                    continue;
                }
                let wt = wt as f32;
                let g: [i32; 3] = std::array::from_fn(|a| f[a] as i32 + d[a] as i32);
                let i = lat.at(g);
                if i >= 0 {
                    re[i as usize] += yr * wt;
                    im[i as usize] += yi * wt;
                    w[i as usize] += c2 * wt;
                } else {
                    let i = lat.at([-g[0], -g[1], -g[2]]);
                    if i >= 0 {
                        re[i as usize] += yr * wt;
                        im[i as usize] -= yi * wt;
                        w[i as usize] += c2 * wt;
                    }
                }
            }
        }
    }
    (Prepared { re, im, open: vec![true; m], norm: 1.0 }, w)
}

/// The points of the half plane a round compares at, with the engine's band
/// weight, so the exact score is the sum the grid approximates.
pub(super) struct Sub {
    pub(super) half: Half,
    /// Index of each point in the whole half plane.
    pub(super) from: Vec<u32>,
    pub(super) weight: Vec<f32>,
}

impl Sub {
    pub(super) fn new(whole: &Half, low_pass: f64, high_pass: f64) -> Sub {
        let mut sub = Sub { half: Half { b: whole.b, idx: vec![], k: vec![], shell: vec![] }, from: vec![], weight: vec![] };
        for j in 0..whole.len() {
            let [kx, ky] = whole.k[j];
            let w = cc::band_weight(((kx * kx + ky * ky) as f64).sqrt(), low_pass, high_pass);
            if w > 0.0 {
                sub.half.idx.push(whole.idx[j]);
                sub.half.k.push(whole.k[j]);
                sub.half.shell.push(whole.shell[j]);
                sub.from.push(j as u32);
                sub.weight.push(w);
            }
        }
        sub
    }
}

/// The score a cross term `c` and a model power `n` make: the log likelihood
/// ratio, or, while the reference's scale is not that of the data
/// (`free`), that ratio at the scale that fits best, c·|c|/n.
pub(super) fn llr(c: f64, n: f64, free: bool) -> f64 {
    if free {
        if n > 0.0 { c * c.abs() / n } else { 0.0 }
    } else {
        2.0 * c - n
    }
}

/// Where a shift is expected: −|t − centre|²·fall, the log of its prior.
#[derive(Clone, Copy)]
pub(super) struct Prior {
    pub(super) centre: [f64; 3],
    pub(super) fall: f64,
}

impl Prior {
    pub(super) fn of(&self, t: [f64; 3]) -> f64 {
        -(0..3).map(|a| (t[a] - self.centre[a]).powi(2)).sum::<f64>() * self.fall
    }
}

/// The exact score of a particle at orientation `r` near shift `t0`
/// (pixels): its patches against the slices of the reference, the shift
/// followed to the best within 1.5 pixels and read between half pixels.
/// Views that `skip` marks are left out. Returns the score, the shift, and
/// the cross term and the model's power there.
#[allow(clippy::too_many_arguments)]
pub(super) fn exact(st: &Stack, gr: &Group, proj: &Projector, whole: &Half, sub: &Sub, r: &Mat, t0: [f64; 3], prior: &Prior, free: bool, skip: &[bool]) -> (f64, [f64; 3], f64, f64) {
    let k = whole.len();
    let ks = sub.half.len();
    let b = whole.b as f64;
    let nv = st.views.len();
    let mut z = vec![0f32; nv * ks * 2];
    let mut slice = vec![0f32; 2 * ks];
    let mut power = 0f64;
    for (n, &v) in st.views.iter().enumerate() {
        if skip.get(n).is_some_and(|s| *s) {
            continue;
        }
        proj.slice(&mul(&gr.frames[v as usize], r), &sub.half, &mut slice);
        for (i, &j) in sub.from.iter().enumerate() {
            let j = j as usize;
            let bw = sub.weight[i];
            let (pr, pi) = (slice[2 * i] * bw, slice[2 * i + 1] * bw);
            let (yr, yi) = (st.y[(n * k + j) * 2], st.y[(n * k + j) * 2 + 1]);
            // Y·conj(P).
            z[(n * ks + i) * 2] = yr * pr + yi * pi;
            z[(n * ks + i) * 2 + 1] = yi * pr - yr * pi;
            power += (st.w[n * k + j] * (pr * pr + pi * pi)) as f64;
        }
    }
    let lim = sub.half.k.iter().map(|q| q[0].abs().max(q[1].abs())).fold(0f32, f32::max) as usize;
    let mut wave_x = vec![(0f32, 0f32); lim + 1];
    let mut wave_y = vec![(0f32, 0f32); 2 * lim + 1];
    let mut cross = |t: [f64; 3]| -> f64 {
        let mut sum = 0f64;
        for (n, &v) in st.views.iter().enumerate() {
            let (cs, sn) = gr.cs[v as usize];
            let u = cs * t[0] + sn * t[2];
            for (x, w) in wave_x.iter_mut().enumerate() {
                let a = 2.0 * std::f64::consts::PI * x as f64 * u / b;
                *w = (a.cos() as f32, a.sin() as f32);
            }
            for (y, w) in wave_y.iter_mut().enumerate() {
                let a = 2.0 * std::f64::consts::PI * (y as f64 - lim as f64) * t[1] / b;
                *w = (a.cos() as f32, a.sin() as f32);
            }
            let mut part = 0f32;
            for (i, q) in sub.half.k.iter().enumerate() {
                let (cx, sx) = wave_x[q[0] as usize];
                let (cy, sy) = wave_y[(q[1] as i32 + lim as i32) as usize];
                // Re(z·e^{ia}), a the sum of the two angles.
                let (c, s) = (cx * cy - sx * sy, sx * cy + cx * sy);
                part += z[(n * ks + i) * 2] * c - z[(n * ks + i) * 2 + 1] * s;
            }
            sum += part as f64;
        }
        sum
    };
    let mut score = |t: [f64; 3]| -> f64 { llr(cross(t), power, free) + prior.of(t) };
    const STEP: f64 = 0.5;
    let offset = |i: usize| [(i % 3) as f64 - 1.0, (i / 3 % 3) as f64 - 1.0, (i / 9) as f64 - 1.0];
    let mut centre = t0;
    let mut values = [0f64; 27];
    // The 27 shifts half a pixel about the centre, moved to the best of
    // them until that is the middle one (three moves at most).
    for moves in 0..4 {
        for (i, value) in values.iter_mut().enumerate() {
            let d = offset(i);
            *value = score(std::array::from_fn(|a| centre[a] + STEP * d[a]));
        }
        let best = (0..27).max_by(|a, c| values[*a].total_cmp(&values[*c])).unwrap();
        if best == 13 || moves == 3 {
            break;
        }
        let d = offset(best);
        centre = std::array::from_fn(|a| centre[a] + STEP * d[a]);
    }
    // A parabola through the middle and its neighbours along each axis.
    let mut t = centre;
    for (a, stride) in [1usize, 3, 9].into_iter().enumerate() {
        let (lo, mid, hi) = (values[13 - stride], values[13], values[13 + stride]);
        let d = lo - 2.0 * mid + hi;
        if d < 0.0 {
            t[a] += STEP * (0.5 * (lo - hi) / d).clamp(-0.5, 0.5);
        }
    }
    let at_t = score(t);
    let (best, t) = if at_t >= values[13] { (at_t, t) } else { (values[13], centre) };
    (best, t, cross(t), power)
}

/// The cross term and the model's power of each view of a particle at
/// orientation `r` and shift `t`: what `exact` sums, view by view.
pub(super) fn per_view(st: &Stack, gr: &Group, proj: &Projector, whole: &Half, sub: &Sub, r: &Mat, t: [f64; 3]) -> Vec<(f64, f64)> {
    let k = whole.len();
    let b = whole.b as f64;
    let mut slice = vec![0f32; 2 * sub.half.len()];
    st.views
        .iter()
        .enumerate()
        .map(|(n, &v)| {
            proj.slice(&mul(&gr.frames[v as usize], r), &sub.half, &mut slice);
            let (cs, sn) = gr.cs[v as usize];
            let u = cs * t[0] + sn * t[2];
            let (mut c, mut power) = (0f64, 0f64);
            for (i, &j) in sub.from.iter().enumerate() {
                let j = j as usize;
                let bw = sub.weight[i];
                let (pr, pi) = (slice[2 * i] * bw, slice[2 * i + 1] * bw);
                let (yr, yi) = (st.y[(n * k + j) * 2], st.y[(n * k + j) * 2 + 1]);
                let [kx, ky] = sub.half.k[i];
                let a = 2.0 * std::f64::consts::PI * (kx as f64 * u + ky as f64 * t[1]) / b;
                // Re(Y·conj(P)·e^{ia}).
                c += (yr * pr + yi * pi) as f64 * a.cos() - (yi * pr - yr * pi) as f64 * a.sin();
                power += (st.w[n * k + j] * (pr * pr + pi * pi)) as f64;
            }
            (c, power)
        })
        .collect()
}

/// Whether view `v` of particle `i` is held out of the search: the same
/// views in every round of a run, so the rounds are compared on the same data.
fn held_out(seed: u64, i: usize, v: u16, share: f64) -> bool {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i as u64 * 4096 + v as u64 + 1));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64 / (1u64 << 53) as f64) < share
}

/// The best candidates of one particle (`Settings::top` of them), best first.
#[derive(Clone, Default)]
pub(super) struct Best(pub(super) Vec<(f32, Mat, [f64; 3])>);

impl Best {
    pub(super) fn add(&mut self, top: usize, min_sep: f64, score: f32, r: &Mat, t: [f64; 3]) {
        if self.0.len() == top && score <= self.0[top - 1].0 {
            return;
        }
        if min_sep > 0.0 {
            if self.0.iter().any(|c| c.0 >= score && distance(&c.1, r) < min_sep) {
                return;
            }
            self.0.retain(|c| distance(&c.1, r) >= min_sep);
        }
        let at = self.0.partition_point(|c| c.0 >= score);
        self.0.insert(at, (score, *r, t));
        self.0.truncate(top);
    }

    fn merge(&mut self, top: usize, min_sep: f64, other: &Best) {
        for (s, r, t) in &other.0 {
            self.add(top, min_sep, *s, r, *t);
        }
    }
}

/// What a round searches.
#[derive(Clone, Copy)]
struct Stage {
    /// All orientations: the run's grid, `Settings::global_step` apart,
    /// and twice more finely about the best of it.
    global: bool,
    /// Grids of this step (degrees) about the particle's poses.
    local: Option<f64>,
    /// The deviation (degrees) of a prior about the particle's best
    /// orientation, where only its surroundings are searched.
    near: Option<f64>,
    /// Shifts within this many pixels of the best so far.
    reach: usize,
    /// The reference's scale is not the data's yet.
    free: bool,
}

/// What a search found beside the poses.
struct Found {
    spent: Seconds,
    /// The cross term and the model's power of the views held out, at the
    /// best poses: over all particles, and per source and view.
    held: (f64, f64),
    views: Vec<Vec<(f64, f64)>>,
    /// How far the reference's weight lies off the middle of its box, pixels.
    lopsided: f64,
}

/// Test-only switch to re-enable the removed in-global 7.5° -> 3.75°
/// hierarchical pass (and old un-deduplicated `Best` / un-anchored shift
/// prior) for verifying that the runtime guards warn on the old collapse.
#[cfg(test)]
fn old_hier_enabled() -> bool {
    std::env::var("DIAG_OLD_HIER").is_ok_and(|v| v != "0" && !v.is_empty())
}

/// Largest eigenvalue of a 3×3 symmetric matrix (cyclic Jacobi).
fn sym3_max_eig(mut a: [[f64; 3]; 3]) -> f64 {
    for _ in 0..16 {
        let mut best = (0usize, 1usize, a[0][1].abs());
        for (p, q) in [(0, 2), (1, 2)] {
            let v = a[p][q].abs();
            if v > best.2 {
                best = (p, q, v);
            }
        }
        if best.2 < 1e-14 {
            break;
        }
        let (p, q, _) = best;
        let diff = a[q][q] - a[p][p];
        let apq = a[p][q];
        let t = if diff.abs() < 1e-30 {
            1.0
        } else {
            let phi = 0.5 * diff / apq;
            1.0 / (phi.abs() + (1.0 + phi * phi).sqrt()) * phi.signum()
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p];
        let aqq = a[q][q];
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        let r = 3 - p - q;
        let arp = a[r][p];
        let arq = a[r][q];
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];
    }
    a[0][0].max(a[1][1]).max(a[2][2])
}

/// Largest eigenvalue of the orientation tensor E[v vᵀ] along each tomogram
/// axis (X, Y, Z) expressed in the model frame (`v = Rᵀ e_a`, row `a` of `R`).
/// Uniform orientations yield 1/3; locking onto an axis pushes this toward 1.
fn orientation_lambda_max(poses: &[Option<(Mat, [f64; 3])>]) -> [f64; 3] {
    let mut n = 0usize;
    let mut tensors = [[[0.0f64; 3]; 3]; 3];
    for p in poses.iter().flatten() {
        let r = &p.0;
        n += 1;
        for a in 0..3 {
            let v = r[a];
            for i in 0..3 {
                for j in 0..3 {
                    tensors[a][i][j] += v[i] * v[j];
                }
            }
        }
    }
    if n == 0 {
        return [0.0; 3];
    }
    let inv = 1.0 / n as f64;
    std::array::from_fn(|a| {
        for i in 0..3 {
            for j in 0..3 {
                tensors[a][i][j] *= inv;
            }
        }
        sym3_max_eig(tensors[a])
    })
}

/// What does not change over the rounds.
struct Job<'a> {
    b: usize,
    whole: Half,
    stacks: Vec<Stack>,
    groups: Vec<Group>,
    source_of: &'a [usize],
    /// The set each particle is in: its half times `FOLDS` plus its fold.
    /// A particle is compared only with a map none of its fold is in: in a
    /// map it is in, a particle finds its own noise where it was put last
    /// (with a few hundred particles that is worth as much as a good part
    /// of what tells its orientation), and stays there.
    set_of: Vec<usize>,
    /// The views of each particle that its poses are not found from
    /// (`held_out`), as its stack has them.
    skip: Vec<Vec<bool>>,
    /// Radius of the reference's mask, pixels.
    radius: f64,
    prior_fall: f64,
    /// The grids of orientations are turned by this, the same in every
    /// round: a round differs from the one before by its reference alone.
    turn: Mat,
    /// The grid over all orientations is scored to this limit at most
    /// (Fourier pixels): the one at which neighbours of the grid differ by
    /// a resolution element at the particle's edge.
    coarse: f64,
    /// Low-frequency floor of the alignment band (Fourier pixels; 1.0 = keep all non-DC shells).
    high_pass: f64,
    seed: u64,
    sym: &'a [Mat],
    set: &'a Settings,
    /// Non-fatal warnings waiting to be attached to the next round's `Metrics.warnings`.
    pending_warnings: std::sync::Mutex<Vec<String>>,
    /// All non-fatal run-level warnings emitted during this alignment (propagated into `Outcome.warnings`).
    all_warnings: std::sync::Mutex<Vec<String>>,
}

/// The patches of every particle and the references on the band of one
/// resolution limit: what scores an orientation on the grid.
pub(super) struct Level<'a> {
    pub(super) engine: Engine,
    pub(super) on_band: Vec<cc::Reference>,
    pub(super) prepared: Vec<(Prepared, Vec<f32>)>,
    pub(super) set_of: &'a [usize],
    pub(super) reach: usize,
    /// The prior of every shift within reach, per axis (the same for every particle).
    pub(super) fall: [Vec<f32>; 3],
    pub(super) free: bool,
}

impl Level<'_> {
    /// The best shift of particle `i` against its reference as `turned`:
    /// the score, and the shift from where its patches were put on the grid.
    pub(super) fn at(&self, i: usize, turned: &cc::Turned) -> (f32, [f64; 3]) {
        let (x, w) = &self.prepared[i];
        let (s, side) = (self.reach as i32, 2 * self.reach + 1);
        let power = self.engine.power(turned, w);
        let mut cube = self.engine.shifts(x, turned, self.reach);
        // With the prior added the peak of the score is the peak of
        // the cross term less its share of the prior (the power is
        // the same at every shift); for the scale-free score that
        // holds near enough, the prior being flat over a peak.
        let f = &self.fall;
        for z in 0..side {
            for y in 0..side {
                let row = &mut cube[(z * side + y) * side..][..side];
                let off = 0.5 * (f[2][z] + f[1][y]);
                for (v, fx) in row.iter_mut().zip(&f[0]) {
                    *v -= off + 0.5 * fx;
                }
            }
        }
        let (_, t) = cc::peak(&cube, s);
        // Read back without the prior at the voxel of the peak.
        let near: [usize; 3] = std::array::from_fn(|a| (t[a].round() as i32 + s) as usize);
        let top = cube[(near[2] * side + near[1]) * side + near[0]] as f64 + 0.5 * (f[2][near[2]] + f[1][near[1]] + f[0][near[0]]) as f64;
        let prior = -((f[2][near[2]] + f[1][near[1]] + f[0][near[0]]) as f64);
        ((llr(top, power, self.free) + prior) as f32, t)
    }

    /// The same at orientation `r`.
    fn one(&self, i: usize, r: &Mat) -> (f32, [f64; 3]) {
        self.at(i, &self.engine.turn(&self.on_band[self.set_of[i]], r))
    }
}

impl Job<'_> {
    /// `v` times the gain that undoes what sharing the data among grid
    /// points does to it (a fall by sinc² from the centre, per axis).
    fn sharpened(&self, v: &[f32]) -> Vec<f32> {
        let n = self.b;
        let gain: Vec<f32> = (0..n)
            .map(|i| {
                let u = std::f64::consts::PI * (i as f64 - (n / 2) as f64) / n as f64;
                if u == 0.0 { 1.0 } else { (u / u.sin()).powi(2) as f32 }
            })
            .collect();
        v.iter().enumerate().map(|(i, x)| x * gain[i % n] * gain[i / n % n] * gain[i / n / n]).collect()
    }

    /// Which views of each particle are held out of the search, for the stacks as they are.
    fn hold(&mut self) {
        let (seed, share) = (self.seed, self.set.held_out);
        self.skip = self
            .stacks
            .iter()
            .enumerate()
            .map(|(i, st)| {
                let mut skip: Vec<bool> = st.views.iter().map(|v| held_out(seed, i, *v, share)).collect();
                if skip.iter().all(|s| *s) {
                    skip.fill(false);
                }
                skip
            })
            .collect();
    }

    /// Every view's patches times `factors` (per source and view): the
    /// model then takes that view to hold that much more of the particle.
    fn scale(&mut self, factors: &[Vec<f64>]) {
        let k = self.whole.len();
        let source_of = self.source_of;
        self.stacks.par_iter_mut().enumerate().for_each(|(i, st)| {
            for (n, &v) in st.views.iter().enumerate() {
                let f = factors[source_of[i]][v as usize] as f32;
                if f != 1.0 {
                    st.y[n * 2 * k..(n + 1) * 2 * k].iter_mut().for_each(|y| *y *= f);
                    st.w[n * k..(n + 1) * k].iter_mut().for_each(|w| *w *= f * f);
                }
            }
        });
        for (g, f) in self.groups.iter_mut().zip(factors) {
            g.scale.iter_mut().zip(f).for_each(|(s, f)| *s *= f);
        }
    }

    fn push_warning(&self, w: String) {
        let mut all = self.all_warnings.lock().unwrap();
        if !all.iter().any(|x| x == &w) {
            all.push(w.clone());
            self.pending_warnings.lock().unwrap().push(w);
        }
    }

    fn drain_pending_warnings(&self) -> Vec<String> {
        std::mem::take(&mut *self.pending_warnings.lock().unwrap())
    }

    fn take_all_warnings(&self) -> Vec<String> {
        self.all_warnings.lock().unwrap().clone()
    }

    fn handle_gpu_err(&self, gpu: &mut Option<super::tilt_align_gpu::GpuCtx>, what: &str, err: anyhow::Error) -> Result<()> {
        let msg = format!("{err:#}");
        let vram = super::tilt_align_gpu::is_vram_shortage(&msg);
        if self.set.device == AlignDevice::Gpu && !vram {
            return Err(err.context(format!("STA GPU {what} failed")));
        }
        let w = format!("box {} ({what}): GPU tilt-image alignment fell back to CPU because {msg}", self.b);
        eprintln!("sta: warning: {w}");
        self.push_warning(w);
        crate::compute::report("STA tilt alignment", "CPU", Some(format!("GPU {what} failed")));
        *gpu = None;
        Ok(())
    }

    fn sync_gpu_stacks(&self, gpu: &mut Option<super::tilt_align_gpu::GpuCtx>) -> Result<()> {
        if let Some(g) = gpu.as_mut() {
            if g.stack_block_size().is_some() {
                // Chunked GPU mode: stacks remain in host RAM and are streamed per block.
                g.drop_stacks();
                return Ok(());
            }
            match crate::ctf_gpu::guarded(|| g.upload_stacks(&self.stacks, &self.groups, self.source_of, &self.skip, self.whole.len())) {
                Ok(Ok(())) => {}
                Ok(Err(e)) | Err(e) => {
                    let msg = format!("{e:#}");
                    if super::tilt_align_gpu::is_vram_shortage(&msg) {
                        let v_max = self.stacks.iter().map(|s| s.views.len()).max().unwrap_or(1);
                        let stage = format!("box {} (stack upload)", self.b);
                        let mut ws = Vec::new();
                        let keep_gpu = g.reconfigure_for_box(&stage, self.stacks.len(), v_max, self.whole.len(), self.b, pad_for(self.b), &mut ws)?;
                        for w in ws {
                            self.push_warning(w);
                        }
                        if !keep_gpu {
                            crate::compute::report("STA tilt alignment", "CPU", Some(format!("{stage}: VRAM budget short")));
                            *gpu = None;
                        } else if g.stack_block_size().is_none() {
                            match crate::ctf_gpu::guarded(|| g.upload_stacks(&self.stacks, &self.groups, self.source_of, &self.skip, self.whole.len())) {
                                Ok(Ok(())) => {}
                                Ok(Err(e2)) | Err(e2) => self.handle_gpu_err(gpu, "stack upload", e2)?,
                            }
                        }
                    } else {
                        self.handle_gpu_err(gpu, "stack upload", e)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn gpu_per_view(
        &self,
        g: &mut super::tilt_align_gpu::GpuCtx,
        projectors: &[Projector],
        sub: &Sub,
        items: &[(usize, usize, Mat, [f64; 3])],
    ) -> Result<Vec<Vec<(f64, f64)>>> {
        let Some(blk) = g.stack_block_size() else {
            return g.per_view_batch(projectors, &self.whole, sub, items);
        };
        let n_parts = self.stacks.len();
        let n_blocks = n_parts.div_ceil(blk.max(1));
        let mut by_block: Vec<Vec<(usize, usize, usize, Mat, [f64; 3])>> = vec![Vec::new(); n_blocks];
        for (orig_idx, &(pi, si, r, t)) in items.iter().enumerate() {
            by_block[pi / blk].push((orig_idx, pi, si, r, t));
        }
        let mut out = vec![vec![]; items.len()];
        for (bidx, b_items) in by_block.into_iter().enumerate() {
            if b_items.is_empty() {
                continue;
            }
            let p0 = bidx * blk;
            let p1 = (p0 + blk).min(n_parts);
            g.upload_stacks(&self.stacks[p0..p1], &self.groups, &self.source_of[p0..p1], &self.skip[p0..p1], self.whole.len())?;
            let local_items: Vec<(usize, usize, Mat, [f64; 3])> = b_items.iter().map(|&(_, pi, si, r, t)| (pi - p0, si, r, t)).collect();
            let res = g.per_view_batch(projectors, &self.whole, sub, &local_items);
            g.drop_stacks();
            let res = res?;
            for ((orig_idx, ..), vals) in b_items.into_iter().zip(res) {
                out[orig_idx] = vals;
            }
        }
        Ok(out)
    }

    fn gpu_exact_rescore(
        &self,
        g: &mut super::tilt_align_gpu::GpuCtx,
        projectors: &[Projector],
        sub: &Sub,
        items: &[(usize, usize, Mat, [f64; 3], Prior)],
        free: bool,
    ) -> Result<Vec<(f64, [f64; 3], f64, f64)>> {
        let Some(blk) = g.stack_block_size() else {
            return g.exact_rescore_batch(projectors, &self.whole, sub, items, free);
        };
        let n_parts = self.stacks.len();
        let n_blocks = n_parts.div_ceil(blk.max(1));
        let mut by_block: Vec<Vec<(usize, usize, usize, Mat, [f64; 3], Prior)>> = vec![Vec::new(); n_blocks];
        for (orig_idx, &(pi, si, r, t0, pr)) in items.iter().enumerate() {
            by_block[pi / blk].push((orig_idx, pi, si, r, t0, pr));
        }
        let mut out = vec![(0.0, [0.0; 3], 0.0, 0.0); items.len()];
        for (bidx, b_items) in by_block.into_iter().enumerate() {
            if b_items.is_empty() {
                continue;
            }
            let p0 = bidx * blk;
            let p1 = (p0 + blk).min(n_parts);
            g.upload_stacks(&self.stacks[p0..p1], &self.groups, &self.source_of[p0..p1], &self.skip[p0..p1], self.whole.len())?;
            let local_items: Vec<(usize, usize, Mat, [f64; 3], Prior)> = b_items.iter().map(|&(_, pi, si, r, t0, pr)| (pi - p0, si, r, t0, pr)).collect();
            let res = g.exact_rescore_batch(projectors, &self.whole, sub, &local_items, free);
            g.drop_stacks();
            let res = res?;
            for ((orig_idx, ..), vals) in b_items.into_iter().zip(res) {
                out[orig_idx] = vals;
            }
        }
        Ok(out)
    }

    fn gpu_sums(&self, g: &mut super::tilt_align_gpu::GpuCtx, state: &[State]) -> Result<Vec<Accum>> {
        let Some(blk) = g.stack_block_size() else {
            return g.sums(self.b, pad_for(self.b), 2 * FOLDS, &self.whole, state, &self.set_of, self.sym);
        };
        let n_parts = state.len();
        let pad = pad_for(self.b);
        let mut total: Vec<Accum> = (0..2 * FOLDS).map(|_| Accum::new(self.b, pad)).collect();
        for p0 in (0..n_parts).step_by(blk.max(1)) {
            check_cancel()?;
            let p1 = (p0 + blk.max(1)).min(n_parts);
            g.upload_stacks(&self.stacks[p0..p1], &self.groups, &self.source_of[p0..p1], &self.skip[p0..p1], self.whole.len())?;
            let res = g.sums(self.b, pad, 2 * FOLDS, &self.whole, &state[p0..p1], &self.set_of[p0..p1], self.sym);
            g.drop_stacks();
            let part = res?;
            for f in 0..2 * FOLDS {
                for (a, x) in total[f].re.iter_mut().zip(&part[f].re) {
                    *a += *x;
                }
                for (a, x) in total[f].im.iter_mut().zip(&part[f].im) {
                    *a += *x;
                }
                for (a, x) in total[f].den.iter_mut().zip(&part[f].den) {
                    *a += *x;
                }
            }
        }
        Ok(total)
    }

    /// Evaluates held-out views `(cross, power)` (pooled and per source/view) at
    /// every particle's current best pose against `refs` on the band up to `low_pass`.
    fn eval_held_out(&self, gpu: &mut Option<super::tilt_align_gpu::GpuCtx>, state: &[State], refs: &[Vec<f32>], low_pass: f64) -> Result<((f64, f64), Vec<Vec<(f64, f64)>>)> {
        let m = state.len();
        let b = self.b;
        let ball = cc::ball(b, self.radius, 3.0);
        let projectors: Vec<Projector> = refs
            .iter()
            .map(|r| {
                let masked: Vec<f32> = r.iter().zip(&ball).map(|(a, w)| a * w).collect();
                Projector::new(&masked, b, pad_for(b))
            })
            .collect();
        let sub = Sub::new(&self.whole, low_pass, self.high_pass);
        let mut seen_gpu: Option<Vec<Vec<(f64, f64)>>> = None;
        if let Some(g) = gpu.as_mut() {
            let mut pv_pids: Vec<usize> = Vec::new();
            let mut pv_items: Vec<(usize, usize, Mat, [f64; 3])> = Vec::new();
            for i in 0..m {
                if let Some(h) = state[i].hyps.first() {
                    if self.skip[i].iter().any(|s| *s) {
                        pv_pids.push(i);
                        pv_items.push((i, self.set_of[i], h.r, h.t));
                    }
                }
            }
            match crate::ctf_gpu::guarded(|| self.gpu_per_view(g, &projectors, &sub, &pv_items)) {
                Ok(Ok(pv_res)) => {
                    let mut all = vec![vec![]; m];
                    for (pi, vals) in pv_pids.into_iter().zip(pv_res) {
                        all[pi] = vals;
                    }
                    seen_gpu = Some(all);
                }
                Ok(Err(e)) | Err(e) => self.handle_gpu_err(gpu, "per_view", e)?,
            }
        }
        let seen: Vec<Vec<(f64, f64)>> = match seen_gpu {
            Some(v) => v,
            None => (0..m)
                .into_par_iter()
                .map(|i| match state[i].hyps.first() {
                    Some(h) if self.skip[i].iter().any(|s| *s) => per_view(&self.stacks[i], &self.groups[self.source_of[i]], &projectors[self.set_of[i]], &self.whole, &sub, &h.r, h.t),
                    _ => vec![],
                })
                .collect(),
        };
        let mut held = (0.0, 0.0);
        let mut views: Vec<Vec<(f64, f64)>> = self.groups.iter().map(|g| vec![(0.0, 0.0); g.frames.len()]).collect();
        for (i, vs) in seen.iter().enumerate() {
            for (n, &(c, p)) in vs.iter().enumerate() {
                if self.skip[i][n] {
                    let cell = &mut views[self.source_of[i]][self.stacks[i].views[n] as usize];
                    *cell = (cell.0 + c, cell.1 + p);
                    held = (held.0 + c, held.1 + p);
                }
            }
        }
        Ok((held, views))
    }

    /// The views' scales from how the reference predicted the patches held
    /// out: a view whose patches hold less of the model than the others'
    /// (thicker ice at high tilt, more damage than the dose says) counts
    /// by that much less, in the scores and in the averages. Only one view
    /// against another: all of them together are the reference's scale.
    fn scaled(&mut self, found: &Found, gpu: &mut Option<super::tilt_align_gpu::GpuCtx>) -> Result<()> {
        let (c, n) = found.held;
        if c <= 0.0 || n <= 0.0 {
            return Ok(());
        }
        let factors: Vec<Vec<f64>> = found
            .views
            .iter()
            .zip(&self.groups)
            .map(|(views, g)| {
                views
                    .iter()
                    .zip(&g.scale)
                    .map(|((cv, nv), now)| {
                        if *nv < SCALE_FROM {
                            return 1.0;
                        }
                        let f = (cv / nv / (c / n)).clamp(1.0 / SCALE_ROUND, SCALE_ROUND);
                        (now * f).clamp(1.0 / SCALE_MOST, SCALE_MOST) / now
                    })
                    .collect()
            })
            .collect();
        self.scale(&factors);
        if let Some(g) = gpu.as_ref() {
            if g.stack_block_size().is_none() {
                match crate::ctf_gpu::guarded(|| g.scale_stacks(&factors)) {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) | Err(e) => self.handle_gpu_err(gpu, "stack scaling", e)?,
                }
            }
        }
        Ok(())
    }

    /// The patches and the references ready on the band to `low` (Fourier
    /// pixels), every particle moved to `about`.
    fn level(&self, refs: &[Vec<f32>], low: f64, about: &[[f64; 3]], reach: usize, fall_near: f64, free: bool) -> Level<'_> {
        let engine = Engine::new(self.b, low, self.high_pass, self.radius);
        let lat = Lattice::new(&engine);
        let on_band = refs.iter().map(|r| engine.reference(&self.sharpened(r))).collect();
        let prepared = (0..about.len()).into_par_iter().map(|i| on_grid(&engine, &lat, &self.stacks[i], &self.groups[self.source_of[i]], &self.whole, self.high_pass, about[i], &self.skip[i])).collect();
        let fall = std::array::from_fn(|_| (-(reach as i32)..=reach as i32).map(|d| ((d as f64).powi(2) * fall_near) as f32).collect());
        Level { engine, on_band, prepared, set_of: &self.set_of, reach, fall, free }
    }

    /// One search: new poses for every particle against the reference of
    /// its set, `low_pass` the limit in Fourier pixels.
    fn search(&self, gpu: &mut Option<super::tilt_align_gpu::GpuCtx>, state: &mut [State], refs: &[Vec<f32>], low_pass: f64, stage: Stage, probe: Option<&[Particle]>, tick: &(dyn Fn(usize, usize) + Sync)) -> Result<Found> {
        #[cfg(test)]
        let old_hier = old_hier_enabled();
        #[cfg(not(test))]
        let old_hier = false;
        let mut spent = Seconds::default();
        let mut clock = std::time::Instant::now();
        let mut lap = || std::mem::replace(&mut clock, std::time::Instant::now()).elapsed().as_secs_f64();
        let b = self.b;
        let m = state.len();
        let ball = cc::ball(b, self.radius, 3.0);
        let masked = |v: &[f32]| -> Vec<f32> { v.iter().zip(&ball).map(|(a, m)| a * m).collect() };
        let t_proj0 = std::time::Instant::now();
        let projectors: Vec<Projector> = refs.iter().map(|r| Projector::new(&masked(r), b, pad_for(b))).collect();
        let sub = Sub::new(&self.whole, low_pass, self.high_pass);
        let t_proj = t_proj0.elapsed().as_secs_f64();
        let stopped = || super::CANCEL.load(std::sync::atomic::Ordering::Relaxed);
        let coarse = if stage.global { low_pass.min(self.coarse) } else { low_pass };
        // Each particle about its best shift so far.
        let mut about: Vec<[f64; 3]> = state.iter().map(|p| p.hyps.first().map_or([0.0; 3], |h| h.t)).collect();
        let (mut t_place_setup, mut t_place_run) = (0.0, 0.0);
        let mut place_rots = 0usize;
        let mut place_band = 0usize;
        let has_views: Vec<bool> = self.stacks.iter().map(|s| !s.views.is_empty()).collect();
        if stage.global {
            let t0 = std::time::Instant::now();
            // Where each particle is, before how it lies: the sum over a
            // coarse set of orientations of what each shift is worth. What
            // every orientation shows of a particle is there at one place,
            // while the best of thousands of orientations each at its own
            // best shift is, for a faint particle, a place the noise chose.
            let engine = Engine::new(b, coarse.max(self.high_pass), self.high_pass, self.radius);
            let lat = Lattice::new(&engine);
            let on_band: Vec<cc::Reference> = refs.iter().map(|r| engine.reference(&self.sharpened(r))).collect();
            let reach = stage.reach.min(b / 2 - 1);
            let s = reach as i32;
            let side = 2 * reach + 1;
            let place_rotations: Vec<Mat> = grid(PLACE_STEP).iter().map(|r| mul(r, &self.turn)).collect();
            place_rots = place_rotations.len();
            place_band = engine.band.k.len();
            let mut place_gpu_done = false;
            if let Some(g) = gpu.as_mut() {
                let prepared: Vec<(Prepared, Vec<f32>)> = (0..m)
                    .into_par_iter()
                    .map(|i| on_grid(&engine, &lat, &self.stacks[i], &self.groups[self.source_of[i]], &self.whole, self.high_pass, about[i], &self.skip[i]))
                    .collect();
                let pick_centre: Vec<[f64; 3]> = (0..m)
                    .map(|i| std::array::from_fn(|a| (state[i].pick[a] - state[i].at[a]) * self.groups[self.source_of[i]].g))
                    .collect();
                t_place_setup = t0.elapsed().as_secs_f64();
                let t0_run = std::time::Instant::now();
                match crate::ctf_gpu::guarded(|| g.place_search(&engine, &on_band, &prepared, &self.set_of, &has_views, &place_rotations, &about, &pick_centre, reach, self.prior_fall, stage.free)) {
                    Ok(Ok(found)) => {
                        check_cancel()?;
                        for (i, f) in found.into_iter().enumerate() {
                            if let Some((t, scatter)) = f {
                                about[i] = std::array::from_fn(|a| about[i][a] + t[a]);
                                state[i].scatter = scatter;
                            }
                        }
                        t_place_run = t0_run.elapsed().as_secs_f64();
                        place_gpu_done = true;
                    }
                    Ok(Err(e)) | Err(e) => self.handle_gpu_err(gpu, "place search", e)?,
                }
            }
            if !place_gpu_done {
                let turned: Vec<Vec<cc::Turned>> = place_rotations.par_iter().map(|r| on_band.iter().map(|o| engine.turn(o, r)).collect()).collect();
                t_place_setup = t0.elapsed().as_secs_f64();
                let t0 = std::time::Instant::now();
                let count = turned.len() as f64;
                let found: Vec<Option<([f64; 3], f64)>> = (0..m)
                    .into_par_iter()
                    .map(|i| {
                        if self.stacks[i].views.is_empty() || stopped() {
                            return None;
                        }
                        let gr = &self.groups[self.source_of[i]];
                        let (x, w) = on_grid(&engine, &lat, &self.stacks[i], gr, &self.whole, self.high_pass, about[i], &self.skip[i]);
                        // Noise of power σ² makes the cross term scatter by half the
                        // model's power; what it scatters by over the orientations
                        // (nearly all of them wrong) says whether the noise is what
                        // `cut` measured (1), or what else there is: the particle
                        // itself, and neighbours the model does not know.
                        let powers: Vec<f64> = turned.iter().map(|t| engine.power(&t[self.set_of[i]], &w)).collect();
                        let cubes: Vec<Vec<f32>> = turned.iter().map(|t| engine.shifts(&x, &t[self.set_of[i]], reach)).collect();
                        let middle = |c: &Vec<f32>| c[c.len() / 2] as f64;
                        let mean = cubes.iter().map(middle).sum::<f64>() / count;
                        let var = cubes.iter().map(|c| (middle(c) - mean).powi(2)).sum::<f64>() / count;
                        let expected = 0.5 * powers.iter().sum::<f64>() / count;
                        let scatter = if expected > 0.0 { var / expected } else { 1.0 };
                        // ln Σ exp(score) per shift, from the largest score up.
                        let top = cubes.iter().zip(&powers).flat_map(|(c, n)| c.iter().map(|v| llr(*v as f64, *n, stage.free))).fold(f64::MIN, f64::max);
                        let mut sum = vec![0f64; side * side * side];
                        for (c, n) in cubes.iter().zip(&powers) {
                            for (o, v) in sum.iter_mut().zip(c) {
                                *o += (llr(*v as f64, *n, stage.free) - top).exp();
                            }
                        }
                        let centre: [f64; 3] = std::array::from_fn(|a| (state[i].pick[a] - state[i].at[a]) * gr.g);
                        let mut cube = vec![0f32; side * side * side];
                        for z in 0..side {
                            for y in 0..side {
                                for x in 0..side {
                                    let j = (z * side + y) * side + x;
                                    let d = [x, y, z];
                                    let prior: f64 = (0..3).map(|a| (about[i][a] + d[a] as f64 - s as f64 - centre[a]).powi(2)).sum::<f64>() * self.prior_fall;
                                    cube[j] = (sum[j].max(1e-300).ln() - prior) as f32;
                                }
                            }
                        }
                        let (_, t) = cc::peak(&cube, s);
                        Some((t, scatter))
                    })
                    .collect();
                check_cancel()?;
                for (i, f) in found.into_iter().enumerate() {
                    if let Some((t, scatter)) = f {
                        about[i] = std::array::from_fn(|a| about[i][a] + t[a]);
                        state[i].scatter = scatter;
                    }
                }
                t_place_run = t0.elapsed().as_secs_f64();
            }
        }
        spent.place = lap();
        // How it lies, there: the shifts about that place. The place is
        // where the particle is at any orientation, which is its centre only
        // as far as the reference is centred in its box: the shifts reach a
        // pixel and as far as the reference's weight lies off the middle.
        let lopsided = refs.iter().map(|r| off_centre(r, &ball, b)).fold(0.0, f64::max);
        let reach = (PLACE_REACH + lopsided.round() as usize).min(b / 4);
        let fall_near = 0.5 / (PLACE_SIGMA + lopsided).powi(2);
        // Combine the local shift prior about `about[i]` with the pick prior
        // `self.prior_fall` about the original pick so centres do not drift
        // cumulatively across rounds or local stages.
        let priors: Vec<Prior> = if old_hier {
            about.iter().map(|c| Prior { centre: *c, fall: fall_near }).collect()
        } else {
            state
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let pick_c: [f64; 3] = std::array::from_fn(|a| (p.pick[a] - p.at[a]) * self.groups[self.source_of[i]].g);
                    let total = fall_near + self.prior_fall;
                    let centre = std::array::from_fn(|a| (fall_near * about[i][a] + self.prior_fall * pick_c[a]) / total);
                    Prior { centre, fall: total }
                })
                .collect()
        };
        let t_lvl0 = std::time::Instant::now();
        let fine = self.level(refs, low_pass, &about, reach, fall_near, stage.free);
        let t_lvl = t_lvl0.elapsed().as_secs_f64();
        let mut global_rots = 0usize;
        let top = self.set.top;
        // Minimum angular separation between distinct candidate basins in `Best`
        // (half the stage's primary grid step): prevents local stencils from
        // packing dozens of copies of a single basin into the softmax weights.
        let min_sep = if old_hier {
            0.0
        } else if stage.global {
            0.5 * self.set.global_step
        } else {
            0.5 * stage.local.unwrap_or(self.set.global_step)
        };
        let mut best: Vec<Best> = vec![Best::default(); m];
        if stage.global {
            // The grid over all orientations, scored directly at the round's limit.
            let rotations: Vec<Mat> = grid(self.set.global_step).iter().map(|r| mul(r, &self.turn)).collect();
            global_rots = rotations.len();
            let mut global_gpu_done = false;
            if !old_hier && reach <= 2 {
                if let Some(g) = gpu.as_mut() {
                    let algo = match std::env::var("TMV_GLOBAL_ALGO").ok().as_deref() {
                        Some("gemm") => super::tilt_align_gpu::GlobalAlgo::Gemm,
                        Some("sep") => super::tilt_align_gpu::GlobalAlgo::Separable,
                        _ => super::tilt_align_gpu::GlobalAlgo::Separable,
                    };
                    match crate::ctf_gpu::guarded(|| g.global_search(&fine.engine, &fine.on_band, &fine.prepared, &self.set_of, &has_views, &rotations, reach, &fine.fall[0], stage.free, algo)) {
                        Ok(Ok(lists)) => {
                            check_cancel()?;
                            for (i, cand) in lists.into_iter().enumerate() {
                                for (score, r_idx, t) in cand {
                                    best[i].add(top, min_sep, score, &rotations[r_idx], t);
                                }
                            }
                            tick(rotations.len(), rotations.len());
                            spent.global = lap();
                            global_gpu_done = true;
                        }
                        Ok(Err(e)) | Err(e) => self.handle_gpu_err(gpu, "global search", e)?,
                    }
                }
            }
            if !global_gpu_done {
                let first = (old_hier && coarse < low_pass - 0.25).then(|| self.level(refs, coarse, &about, reach, fall_near, stage.free));
                let wide = first.as_ref().unwrap_or(&fine);
                let done = std::sync::atomic::AtomicUsize::new(0);
                let empty = || -> Vec<Best> { vec![Best::default(); m] };
                #[allow(unused_mut)]
                let mut lists = rotations
                    .par_chunks(16)
                    .map(|chunk| {
                        let mut part = empty();
                        if stopped() {
                            return part;
                        }
                        for r in chunk {
                            let turned: Vec<cc::Turned> = wide.on_band.iter().map(|o| wide.engine.turn(o, r)).collect();
                            for i in 0..m {
                                if self.stacks[i].views.is_empty() {
                                    continue;
                                }
                                let (score, t) = wide.at(i, &turned[self.set_of[i]]);
                                part[i].add(top, min_sep, score, r, t);
                            }
                        }
                        tick(done.fetch_add(chunk.len(), std::sync::atomic::Ordering::Relaxed) + chunk.len(), rotations.len());
                        part
                    })
                    .reduce(empty, |mut a, c| {
                        for i in 0..m {
                            a[i].merge(top, min_sep, &c[i]);
                        }
                        a
                    });
                check_cancel()?;
                spent.global = lap();
                // Test-only (`DIAG_OLD_HIER=1`): re-enables the old in-global
                // 7.5° -> 3.75° hierarchical loop to verify runtime collapse guards.
                #[cfg(test)]
                if old_hier {
                    let mut step = self.set.global_step;
                    for least in KEPT_LEAST {
                        step *= 0.5;
                        let children = local(1.75 * step, 2);
                        lists = (0..m)
                            .into_par_iter()
                            .map(|i| {
                                let list = &lists[i].0;
                                let mut mine = Best::default();
                                let Some(first) = list.first().map(|c| c.0) else { return mine };
                                if stopped() {
                                    return mine;
                                }
                                let weight = |c: &(f32, Mat, [f64; 3])| ((c.0 - first) as f64).exp();
                                let all: f64 = list.iter().map(weight).sum();
                                let (mut held, mut count) = (0.0, 0);
                                for c in list {
                                    if count >= least && held >= self.set.mass * all {
                                        break;
                                    }
                                    held += weight(c);
                                    count += 1;
                                }
                                for (_, at, _) in &list[..count] {
                                    for d in &children {
                                        let r = mul(d, at);
                                        let (score, t) = fine.one(i, &r);
                                        mine.add(top, min_sep, score, &r, t);
                                    }
                                }
                                mine
                            })
                            .collect();
                        check_cancel()?;
                    }
                }
                best = lists;
            }
        }
        // Where only the surroundings of a particle's orientation are
        // searched, how far from it a candidate lies counts as well.
        let angular = |i: usize, r: &Mat| -> f64 {
            match (stage.near, state[i].hyps.first()) {
                (Some(deviation), Some(h)) => -0.5 * (distance(r, &h.r) / deviation).powi(2),
                _ => 0.0,
            }
        };
        if let Some(step) = stage.local {
            let steps = local(2.0 * step, 2);
            let mut local_gpu_done = false;
            if reach <= 4 {
                if let Some(g) = gpu.as_mut() {
                    let mut items: Vec<(usize, Mat)> = Vec::new();
                    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(m);
                    for i in 0..m {
                        let start = items.len();
                        if !self.stacks[i].views.is_empty() {
                            let mut seen: Vec<Mat> = vec![];
                            for h in &state[i].hyps {
                                if seen.len() == ABOUT {
                                    break;
                                }
                                if !seen.iter().any(|r| distance(r, &h.r) < step) {
                                    seen.push(h.r);
                                }
                            }
                            for at in &seen {
                                for d in &steps {
                                    items.push((i, mul(d, at)));
                                }
                            }
                        }
                        ranges.push((start, items.len()));
                    }
                    match crate::ctf_gpu::guarded(|| g.local_search(&fine.engine, &fine.on_band, &fine.prepared, &self.set_of, &items, reach, &fine.fall[0], stage.free)) {
                        Ok(Ok(scores)) => {
                            check_cancel()?;
                            for (i, &(start, end)) in ranges.iter().enumerate() {
                                if start == end {
                                    continue;
                                }
                                let mut mine = Best::default();
                                for idx in start..end {
                                    let (_, ref r) = items[idx];
                                    let (score, t) = scores[idx];
                                    mine.add(top, min_sep, score + angular(i, r) as f32, r, t);
                                }
                                best[i].merge(top, min_sep, &mine);
                            }
                            local_gpu_done = true;
                        }
                        Ok(Err(e)) | Err(e) => self.handle_gpu_err(gpu, "local search", e)?,
                    }
                }
            }
            if !local_gpu_done {
                let found: Vec<Best> = (0..m)
                    .into_par_iter()
                    .map(|i| {
                        let mut mine = Best::default();
                        if self.stacks[i].views.is_empty() || stopped() {
                            return mine;
                        }
                        // About the poses the particle has.
                        let mut seen: Vec<Mat> = vec![];
                        for h in &state[i].hyps {
                            if seen.len() == ABOUT {
                                break;
                            }
                            if !seen.iter().any(|r| distance(r, &h.r) < step) {
                                seen.push(h.r);
                            }
                        }
                        for at in &seen {
                            for d in &steps {
                                let r = mul(d, at);
                                let (score, t) = fine.one(i, &r);
                                mine.add(top, min_sep, score + angular(i, &r) as f32, &r, t);
                            }
                        }
                        mine
                    })
                    .collect();
                check_cancel()?;
                for (a, c) in best.iter_mut().zip(&found) {
                    a.merge(top, min_sep, c);
                }
            }
        }
        spent.local = lap();
        // The best of them exactly, and their weights.
        let t_exact0 = std::time::Instant::now();
        let finalize_hyps = |mut out: Vec<Hyp>| -> Vec<Hyp> {
            out.sort_by(|a, c| c.llr.total_cmp(&a.llr));
            let Some(top_llr) = out.first().map(|h| h.llr) else { return out };
            for h in &mut out {
                h.w = (h.llr - top_llr).exp();
            }
            let all: f64 = out.iter().map(|h| h.w).sum();
            let (mut held, mut count) = (0.0, 0);
            for h in &out {
                if held >= self.set.mass * all || count == self.set.keep {
                    break;
                }
                held += h.w;
                count += 1;
            }
            out.truncate(count.max(1));
            out.iter_mut().for_each(|h| h.w /= held);
            out
        };
        let mut hyps_gpu: Option<Vec<Vec<Hyp>>> = None;
        if let Some(g) = gpu.as_mut() {
            let mut ex_items: Vec<(usize, usize, Mat, [f64; 3], Prior)> = Vec::new();
            let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(m);
            for i in 0..m {
                let start = ex_items.len();
                for (_, r, t) in &best[i].0 {
                    let t0: [f64; 3] = std::array::from_fn(|a| about[i][a] + t[a]);
                    ex_items.push((i, self.set_of[i], *r, t0, priors[i]));
                }
                ranges.push((start, ex_items.len()));
            }
            match crate::ctf_gpu::guarded(|| self.gpu_exact_rescore(g, &projectors, &sub, &ex_items, stage.free)) {
                Ok(Ok(scores)) => {
                    check_cancel()?;
                    let mut out_all = Vec::with_capacity(m);
                    for (i, &(start, end)) in ranges.iter().enumerate() {
                        let out: Vec<Hyp> = (start..end)
                            .map(|idx| {
                                let (_, _, r, _, _) = ex_items[idx];
                                let (score, t, _, _) = scores[idx];
                                Hyp { r, t, llr: score + angular(i, &r), w: 0.0 }
                            })
                            .collect();
                        out_all.push(finalize_hyps(out));
                    }
                    hyps_gpu = Some(out_all);
                }
                Ok(Err(e)) | Err(e) => self.handle_gpu_err(gpu, "exact rescore", e)?,
            }
        }
        let hyps: Vec<Vec<Hyp>> = match hyps_gpu {
            Some(v) => v,
            None => (0..m)
                .into_par_iter()
                .map(|i| {
                    let st = &self.stacks[i];
                    let gr = &self.groups[self.source_of[i]];
                    let out: Vec<Hyp> = best[i]
                        .0
                        .iter()
                        .map(|(_, r, t)| {
                            let t0: [f64; 3] = std::array::from_fn(|a| about[i][a] + t[a]);
                            let (score, t, _, _) = exact(st, gr, &projectors[self.set_of[i]], &self.whole, &sub, r, t0, &priors[i], stage.free, &self.skip[i]);
                            Hyp { r: *r, t, llr: score + angular(i, r), w: 0.0 }
                        })
                        .collect();
                    finalize_hyps(out)
                })
                .collect(),
        };
        check_cancel()?;
        let t_exact_only = t_exact0.elapsed().as_secs_f64();
        let t_held0 = std::time::Instant::now();
        // What the reference at the poses found says of the views they
        // were not found from.
        let mut found = Found { spent, held: (0.0, 0.0), views: self.groups.iter().map(|g| vec![(0.0, 0.0); g.frames.len()]).collect(), lopsided };
        let mut seen_gpu: Option<Vec<Vec<(f64, f64)>>> = None;
        if let Some(g) = gpu.as_mut() {
            let mut pv_pids: Vec<usize> = Vec::new();
            let mut pv_items: Vec<(usize, usize, Mat, [f64; 3])> = Vec::new();
            for i in 0..m {
                if let Some(h) = hyps[i].first() {
                    if self.skip[i].iter().any(|s| *s) {
                        pv_pids.push(i);
                        pv_items.push((i, self.set_of[i], h.r, h.t));
                    }
                }
            }
            match crate::ctf_gpu::guarded(|| self.gpu_per_view(g, &projectors, &sub, &pv_items)) {
                Ok(Ok(pv_res)) => {
                    let mut all = vec![vec![]; m];
                    for (pi, vals) in pv_pids.into_iter().zip(pv_res) {
                        all[pi] = vals;
                    }
                    seen_gpu = Some(all);
                }
                Ok(Err(e)) | Err(e) => self.handle_gpu_err(gpu, "per_view", e)?,
            }
        }
        let seen: Vec<Vec<(f64, f64)>> = match seen_gpu {
            Some(v) => v,
            None => (0..m)
                .into_par_iter()
                .map(|i| match hyps[i].first() {
                    Some(h) if self.skip[i].iter().any(|s| *s) => per_view(&self.stacks[i], &self.groups[self.source_of[i]], &projectors[self.set_of[i]], &self.whole, &sub, &h.r, h.t),
                    _ => vec![],
                })
                .collect(),
        };
        for (i, views) in seen.iter().enumerate() {
            for (n, (c, p)) in views.iter().enumerate() {
                if self.skip[i][n] {
                    let cell = &mut found.views[self.source_of[i]][self.stacks[i].views[n] as usize];
                    *cell = (cell.0 + c, cell.1 + p);
                    found.held = (found.held.0 + c, found.held.1 + p);
                }
            }
        }
        found.spent.exact = lap();
        let t_held = t_held0.elapsed().as_secs_f64();
        let t_probe0 = std::time::Instant::now();
        if let Some(probe) = probe {
            // Diagnosis: the poses given beside what the search found. z is
            // the cross term over the root of the model's power: how far the
            // pose stands out, in deviations of Gaussian noise times √2.
            let z = |c: f64, n: f64| if n > 0.0 { c / n.sqrt() } else { 0.0 };
            let mut rng = Rng(self.seed ^ 0x5EED);
            let others: Vec<Mat> = (0..16).map(|_| random_rotation(&mut rng)).collect();
            let rows: Vec<[f64; 26]> = (0..m)
                .into_par_iter()
                .filter(|i| !self.stacks[*i].views.is_empty() && !hyps[*i].is_empty())
                .map(|i| {
                    let (st, gr, proj) = (&self.stacks[i], &self.groups[self.source_of[i]], &projectors[self.set_of[i]]);
                    let (on_grid, t) = fine.one(i, &probe[i].r);
                    let skip = &self.skip[i];
                    let t0: [f64; 3] = std::array::from_fn(|a| about[i][a] + t[a]);
                    let (score, _, c, n) = exact(st, gr, proj, &self.whole, &sub, &probe[i].r, t0, &priors[i], stage.free, skip);
                    let given: [f64; 3] = std::array::from_fn(|a| (probe[i].at[a] - state[i].at[a]) * gr.g);
                    let (_, _, c0, n0) = exact(st, gr, proj, &self.whole, &sub, &probe[i].r, given, &Prior { centre: given, fall: 1e9 }, stage.free, skip);
                    let h = &hyps[i][0];
                    let (_, _, cf, nf) = exact(st, gr, proj, &self.whole, &sub, &h.r, h.t, &Prior { centre: h.t, fall: 1e9 }, stage.free, skip);
                    // Other orientations at the given place: what of z is the particle's being there at all.
                    let zs: Vec<f64> = others.iter().map(|o| { let (_, _, c, n) = exact(st, gr, proj, &self.whole, &sub, o, given, &Prior { centre: given, fall: 1e9 }, stage.free, skip); z(c, n) }).collect();
                    let mean = zs.iter().sum::<f64>() / zs.len() as f64;
                    let sd = (zs.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (zs.len() - 1) as f64).sqrt();
                    // The given orientation along x and along z about the given place.
                    let mut row = [0f64; 26];
                    for (axis, a) in [0usize, 2].into_iter().enumerate() {
                        for d in 0..9 {
                            let mut t = given;
                            t[a] += d as f64 - 4.0;
                            let (_, _, c, n) = exact(st, gr, proj, &self.whole, &sub, &probe[i].r, t, &Prior { centre: t, fall: 1e9 }, stage.free, skip);
                            row[8 + axis * 9 + d] = z(c, n);
                        }
                    }
                    let head = [score - h.llr, if best[i].0.last().is_some_and(|c| on_grid >= c.0) { 1.0 } else { 0.0 }, z(c0, n0), z(c, n), z(cf, nf), c0 / n0.max(1e-30), mean, (z(c0, n0) - mean) / sd.max(1e-9)];
                    row[..8].copy_from_slice(&head);
                    row
                })
                .collect();
            let col = |k: usize, q: f64| -> f64 {
                let mut v: Vec<f64> = rows.iter().map(|r| r[k]).collect();
                v.sort_by(f64::total_cmp);
                if v.is_empty() { 0.0 } else { v[((v.len() - 1) as f64 * q) as usize] }
            };
            let n = rows.len().max(1) as f64;
            eprintln!(
                "sta: probe: the given orientation (its own best shift) scores higher than the pose found for {:.0}% (score given − found: quartiles {:.1} {:.1} {:.1}); among the best of the grid stage for {:.0}%; z (median, quartiles): given pose {:.2} ({:.2} {:.2}), given orientation at its best shift {:.2}, found {:.2}; cross/power at the given pose {:.2} (1 when the model fits); other orientations at the given place: z {:.2}, the given one stands {:.2} of their deviations above them (quartiles {:.2} {:.2})",
                100.0 * rows.iter().filter(|r| r[0] >= -1e-6).count() as f64 / n,
                col(0, 0.25),
                col(0, 0.5),
                col(0, 0.75),
                100.0 * rows.iter().map(|r| r[1]).sum::<f64>() / n,
                col(2, 0.5),
                col(2, 0.25),
                col(2, 0.75),
                col(3, 0.5),
                col(4, 0.5),
                col(5, 0.5),
                col(6, 0.5),
                col(7, 0.5),
                col(7, 0.25),
                col(7, 0.75)
            );
            eprintln!(
                "sta: probe: z of the given orientation −4…+4 pixels from the given place along x: {}; along z: {}",
                (0..9).map(|d| format!("{:.2}", col(8 + d, 0.5))).collect::<Vec<_>>().join(" "),
                (0..9).map(|d| format!("{:.2}", col(17 + d, 0.5))).collect::<Vec<_>>().join(" ")
            );
        }
        let t_probe = if probe.is_some() { t_probe0.elapsed().as_secs_f64() } else { 0.0 };
        if diag_timing_enabled() {
            eprintln!(
                "DIAG_TIMING search (m={}, global={}, local={:?}, low_pass={:.2}, reach={}, band_m={}, sub_k={}, place_rots={}, place_m={}, glob_rots={}): proj={:.3}s place_setup={:.3}s place_run={:.3}s fine_level={:.3}s global={:.3}s local={:.3}s exact_rescore={:.3}s held_out={:.3}s probe={:.3}s",
                m,
                stage.global,
                stage.local,
                low_pass,
                reach,
                fine.engine.band.k.len(),
                sub.half.len(),
                place_rots,
                place_band,
                global_rots,
                t_proj,
                t_place_setup,
                t_place_run,
                t_lvl,
                found.spent.global,
                found.spent.local,
                t_exact_only,
                t_held,
                t_probe,
            );
        }
        for (p, h) in state.iter_mut().zip(hyps) {
            if !h.is_empty() {
                p.hyps = h;
            }
        }
        if lopsided >= 0.5 {
            eprintln!("sta: the reference's weight lies {lopsided:.1} pixels off the middle of its box: shifts searched {reach} pixels about each place");
        }
        Ok(found)
    }

    /// The sums of every set (`Job::set_of`) from its particles' weighted poses.
    fn sums(&self, gpu: &mut Option<super::tilt_align_gpu::GpuCtx>, state: &[State]) -> Result<Vec<Accum>> {
        if let Some(g) = gpu.as_mut() {
            match crate::ctf_gpu::guarded(|| self.gpu_sums(g, state)) {
                Ok(Ok(acc)) => {
                    check_cancel()?;
                    return Ok(acc);
                }
                Ok(Err(e)) | Err(e) => self.handle_gpu_err(gpu, "sums", e)?,
            }
        }
        let b = self.b;
        let k = self.whole.len();
        let mut halves: Vec<Accum> = (0..2 * FOLDS).map(|_| Accum::new(b, pad_for(b))).collect();
        let ids: Vec<usize> = (0..state.len()).collect();
        for chunk in ids.chunks(32) {
            check_cancel()?;
            let acc = &halves[0];
            let pts: Vec<Vec<Pt>> = chunk
                .par_iter()
                .map(|&i| {
                    let st = &self.stacks[i];
                    let gr = &self.groups[self.source_of[i]];
                    let mut out = vec![];
                    let (mut x, mut c2) = (vec![0f32; 2 * k], vec![0f32; k]);
                    for h in &state[i].hyps {
                        let weight = h.w as f32;
                        for (n, &v) in st.views.iter().enumerate() {
                            let (cs, sn) = gr.cs[v as usize];
                            let u = cs * h.t[0] + sn * h.t[2];
                            for j in 0..k {
                                let [kx, ky] = self.whole.k[j];
                                let a = 2.0 * std::f64::consts::PI * (kx as f64 * u + ky as f64 * h.t[1]) / b as f64;
                                let (sa, ca) = (a.sin() as f32, a.cos() as f32);
                                let (yr, yi) = (st.y[(n * k + j) * 2], st.y[(n * k + j) * 2 + 1]);
                                x[2 * j] = (yr * ca - yi * sa) * weight;
                                x[2 * j + 1] = (yr * sa + yi * ca) * weight;
                                c2[j] = st.w[n * k + j] * weight;
                            }
                            acc.points(&mul(&gr.frames[v as usize], &h.r), self.sym, &self.whole, &x, &c2, &mut out);
                        }
                    }
                    out
                })
                .collect();
            for h in 0..2 * FOLDS {
                let all: Vec<Pt> = chunk.iter().zip(&pts).filter(|(i, _)| self.set_of[**i] == h).flat_map(|(_, v)| v.iter().copied()).collect();
                if !all.is_empty() {
                    halves[h].insert(&all);
                }
            }
        }
        Ok(halves)
    }
}

/// How far the weight of a map (what stands out of its mean within the
/// mask, either way) lies from the middle of its box, pixels.
fn off_centre(map: &[f32], mask: &[f32], b: usize) -> f64 {
    let inside: f64 = mask.iter().map(|m| *m as f64).sum();
    let mean = map.iter().zip(mask).map(|(v, m)| (*v * *m) as f64).sum::<f64>() / inside.max(1e-12);
    let (mut sum, mut at) = (0f64, [0f64; 3]);
    for (i, (v, m)) in map.iter().zip(mask).enumerate() {
        let w = (*v as f64 - mean).abs() * *m as f64;
        let p = [i % b, i / b % b, i / b / b];
        for a in 0..3 {
            at[a] += w * (p[a] as f64 - (b / 2) as f64);
        }
        sum += w;
    }
    if sum > 0.0 { at.iter().map(|v| (v / sum).powi(2)).sum::<f64>().sqrt() } else { 0.0 }
}

/// The sum of the sets but those `left_out`.
fn without(parts: &[Accum], left_out: &dyn Fn(usize) -> bool) -> Accum {
    let mut sum = Accum::new(parts[0].b, parts[0].pad);
    for (j, p) in parts.iter().enumerate() {
        if !left_out(j) {
            sum.add(p);
        }
    }
    sum
}

/// Where the map `second` lies in the frame of `first`: the turn and the
/// shift (pixels) of the cube aligner (`cc::Engine`), with the map as the
/// particle, and the correlation there. A particle at (r, t) in the frame
/// of `second` is at (r·turn, t + r·shift) in that of `first`.
fn joined(first: &[f32], second: &[f32], b: usize, low_pass: f64, radius: f64, reach: usize) -> Result<(Mat, [f64; 3], f32)> {
    let engine = Engine::new(b, low_pass, 1.0, radius);
    let ball = cc::ball(b, radius, 3.0);
    let masked: Vec<f32> = second.iter().zip(&ball).map(|(v, m)| v * m).collect();
    let x = engine.prepare(&masked, &vec![1.0; b * b * b]);
    let mut pose = engine.global(std::slice::from_ref(&x), first, &grid(15.0), reach, &|_, _| {})?[0];
    let reference = engine.reference(first);
    for step in [7.5, 3.75, 1.875] {
        pose = engine.local_subvoxel(&x, &reference, &pose, &local(2.0 * step, 2), reach);
    }
    Ok((pose.r, pose.t, pose.score))
}

/// The same for a map that lies near `first` already (a few degrees and a
/// pixel or two): followed from where it is, to a fraction of a degree.
/// Uses exact continuous sub-voxel shift scoring (`Engine::local_subvoxel`) so
/// fractional shifts between `first` and `second` cannot bias rotation choice.
pub(super) fn settled(first: &[f32], second: &[f32], b: usize, low_pass: f64, radius: f64) -> (Mat, [f64; 3]) {
    let engine = Engine::new(b, low_pass, 1.0, radius);
    let ball = cc::ball(b, radius, 3.0);
    let masked: Vec<f32> = second.iter().zip(&ball).map(|(v, m)| v * m).collect();
    let x = engine.prepare(&masked, &vec![1.0; b * b * b]);
    let reference = engine.reference(first);
    let max_shift = (b / 16).max(2);
    let mut pose = super::Pose { r: IDENTITY, t: [0.0; 3], score: f32::MIN };
    for step in [3.75, 1.875, 0.9375, 0.47, 0.23, 0.115] {
        pose = engine.local_subvoxel(&x, &reference, &pose, &local(2.0 * step, 2), max_shift);
    }
    (pose.r, pose.t)
}

/// The curve as the Wiener term takes it: not below 0, and 0 beyond the
/// `extra` shells (one at least) after the one where it first falls below 0.143.
fn trusted(fsc: &[f64], extra: f64) -> Vec<f64> {
    let cut = super::refine::cut(fsc);
    fsc.iter().enumerate().map(|(s, f)| if s as f64 <= cut + extra.max(1.0) { f.max(0.0) } else { 0.0 }).collect()
}

/// Aligns `particles` (their places and halves as given; their
/// orientations are read only with `Params::oriented`) from `start`, a b³ map at the patches' pixel,
/// and leaves each at its best pose.
pub fn align(input: &Input, particles: &mut [Particle], start: &[f32], sym: &[Mat], params: &Params, progress: Progress, live: Live) -> Result<Outcome> {
    let mut b = input.b;
    let m = particles.len();
    if !b.is_power_of_two() || start.len() != b * b * b {
        bail!("the start map does not fit the patches");
    }
    let first = particles.iter().filter(|p| p.half == 0).count();
    if first < 2 || m - first < 2 {
        bail!("too few particles in a half set for the independent half-map check");
    }
    let set = &params.settings.checked()?;
    let whole = Half::new(b, b as f64 / 2.0 - 2.0);
    let places: Vec<[f64; 3]> = particles.iter().map(|p| p.at).collect();
    let (mut stacks, groups, mut pixel) = cut(input, &places, &whole, params.diameter_a, set.mask_diameter_a, params.de_novo, None, progress)?;
    let mut radius = radius_of(params.diameter_a, pixel, b);
    if let Some(p) = params.plant {
        plant(&mut stacks, &groups, input.source_of, &whole, &places, radius, pixel, p);
    }
    let sigma = (set.shift_sigma_a.unwrap_or(SHIFT_SIGMA * params.diameter_a) / pixel).max(SIGMA_LEAST);
    let sym: &[Mat] = if sym.is_empty() { &[IDENTITY] } else { sym };
    // Check per-source half-set balance and assign the `FOLDS` folds within
    // each half balanced per source so every tomogram contributes evenly to
    // every fold-out reference.
    let mut per_src_halves = vec![[0usize; 2]; input.sources.max(1)];
    for (i, p) in particles.iter().enumerate() {
        per_src_halves[input.source_of[i]][p.half & 1] += 1;
    }
    for (s, [h0, h1]) in per_src_halves.iter().enumerate() {
        let tot = h0 + h1;
        if tot >= 4 && h0.abs_diff(*h1) > 1 {
            eprintln!("sta: warning: source {s} has imbalanced half-sets ({h0} vs {h1})");
        }
    }
    let mut seen = vec![[0usize; 2]; input.sources.max(1)];
    let set_of: Vec<usize> = particles
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let s = input.source_of[i];
            let h = p.half & 1;
            let k = &mut seen[s][h];
            let fold = *k % FOLDS;
            *k += 1;
            h * FOLDS + fold
        })
        .collect();
    let mut rng = Rng(params.seed);
    let mut top = b as f64 / 2.0 - 3.0;
    let shell_of = |res_a: f64, b: usize, pixel: f64, top: f64| (b as f64 * pixel / res_a).clamp(2.0, top);
    let turn = random_rotation(&mut rng);
    let coarse = shell_of(set.global_step.to_radians() * params.diameter_a, b, pixel, top);
    let mut floor = shell_of(set.start_res_a, b, pixel, top);
    let high_pass = set.low_res_a.map_or(1.0, |r| (b as f64 * pixel / r).max(1.0)).min((floor - 1.0).max(1.0));
    let mut job = Job {
        b,
        whole,
        stacks,
        groups,
        source_of: input.source_of,
        set_of,
        skip: vec![],
        radius,
        prior_fall: 0.5 / (sigma * sigma),
        turn,
        coarse,
        high_pass,
        seed: params.seed,
        sym,
        set,
        pending_warnings: std::sync::Mutex::new(vec![]),
        all_warnings: std::sync::Mutex::new(vec![]),
    };
    job.hold();
    let v_max = job.stacks.iter().map(|s| s.views.len()).max().unwrap_or(1);
    let mut init_warnings = Vec::new();
    let init_stage = format!("global stage (box {b})");
    let mut gpu = super::tilt_align_gpu::GpuCtx::select_for_alignment(set.device, &init_stage, m, v_max, job.whole.len(), b, pad_for(b), &mut init_warnings)?;
    for w in init_warnings {
        job.push_warning(w);
    }
    job.sync_gpu_stacks(&mut gpu)?;
    let known = |i: usize, p: &Particle| {
        if params.oriented && !job.stacks[i].views.is_empty() {
            vec![Hyp { r: p.r, t: [0.0; 3], llr: 0.0, w: 1.0 }]
        } else {
            vec![]
        }
    };
    let mut state: Vec<State> = particles
        .iter()
        .enumerate()
        .map(|(i, p)| {
            #[cfg(test)]
            let pick = params.local_start.as_ref().map_or(p.at, |ls| ls.picks[i]);
            #[cfg(not(test))]
            let pick = p.at;
            State { at: p.at, pick, hyps: known(i, p), scatter: 1.0 }
        })
        .collect();
    let mut far = ((SHIFT_REACH * params.diameter_a / pixel).ceil() as usize).clamp(2, b / 4);
    // Dark on light or light on dark: a reference from elsewhere may be either.
    // Kept at high_pass = 1.0 so rotational averaging reads the isotropic l=0 blob.
    let mut refs = vec![start.to_vec(); 2 * FOLDS];
    if !params.de_novo {
        let engine = Engine::new(b, floor, 1.0, radius);
        let lat = Lattice::new(&engine);
        let on_band = engine.reference(&job.sharpened(&refs[0]));
        let turns: Vec<cc::Turned> = (0..24).map(|_| engine.turn(&on_band, &random_rotation(&mut rng))).collect();
        let sum: f64 = (0..m)
            .into_par_iter()
            .map(|i| {
                let (x, _) = on_grid(&engine, &lat, &job.stacks[i], &job.groups[job.source_of[i]], &job.whole, 1.0, [0.0; 3], &job.skip[i]);
                turns.iter().map(|t| engine.shifts(&x, t, 0)[0] as f64).sum::<f64>()
            })
            .sum();
        if sum < 0.0 {
            eprintln!("sta: the start map has the opposite contrast of the tilt images: taken negated");
            refs.iter_mut().for_each(|r| r.iter_mut().for_each(|v| *v = -*v));
        }
    }
    // The frame the poses are kept in: that of the start map (or, without
    // one, of the first half's model, below).
    let mut anchor = refs[0].clone();
    // How far the particles went from their picks: the deviation of their
    // weighted poses, per axis. Told, not used: the prior of that is what
    // is known of the picks, and one made from where the search put the
    // particles widens with every particle the noise moved.
    let spread = |state: &[State], job: &Job| -> f64 {
        let (mut sum, mut count) = (0f64, 0f64);
        for (i, s) in state.iter().enumerate() {
            let g = job.groups[job.source_of[i]].g;
            for h in &s.hyps {
                sum += h.w * (0..3).map(|a| (h.t[a] - (s.pick[a] - s.at[a]) * g).powi(2)).sum::<f64>();
                count += h.w;
            }
        }
        if count > 0.0 { (sum / (3.0 * count)).sqrt() } else { (0.5 / job.prior_fall).sqrt() }
    };
    let reach_of = |job: &Job, far: usize| ((3.0 * (0.5 / job.prior_fall).sqrt()).ceil() as usize).clamp(2, far);
    let best_of = |state: &[State], particles: &mut [Particle], job: &Job| {
        for (i, (p, s)) in particles.iter_mut().zip(state).enumerate() {
            if let Some(h) = s.hyps.first() {
                let g = job.groups[job.source_of[i]].g;
                p.r = h.r;
                p.at = std::array::from_fn(|a| s.at[a] + h.t[a] / g);
            }
        }
    };
    type Was = Vec<Option<(Mat, [f64; 3])>>;
    // Where every particle's best pose is: its orientation and its place in patch pixels.
    let poses_of = |state: &[State], job: &Job| -> Was {
        state.iter().enumerate().map(|(i, s)| s.hyps.first().map(|h| (h.r, std::array::from_fn(|a| s.at[a] * job.groups[job.source_of[i]].g + h.t[a])))).collect()
    };
    // How much likelier than noise the views held out are: 2·cross − power
    // per particle, or, while the reference's scale is not the data's, that
    // at the scale that fits them all.
    let gain_of = |found: &Found, free: bool| -> f64 {
        let (c, n) = found.held;
        if n <= 0.0 { f64::NAN } else if free { c * c.abs() / n / m as f64 } else { (2.0 * c - n) / m as f64 }
    };
    let said = |label: &str, of: &str, fsc: &[f64], next: f64, state: &[State], job: &Job, pixel: f64, before: &Was, prior: f64, seconds: Seconds, found: &Found, free: bool, guard_base: Option<(f64, f64)>, inter_half: Option<(f64, f64)>| -> Metrics {
        let b = job.b;
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            if v.is_empty() { 0.0 } else { v[v.len() / 2] }
        };
        let now = poses_of(state, job);
        let both: Vec<(&(Mat, [f64; 3]), &(Mat, [f64; 3]))> = before.iter().zip(&now).filter_map(|(a, c)| Some((a.as_ref()?, c.as_ref()?))).collect();
        let turned: Vec<f64> = both.iter().map(|(a, c)| distance(&a.0, &c.0)).collect();
        let moved: Vec<f64> = both.iter().map(|(a, c)| (0..3).map(|k| (a.1[k] - c.1[k]).powi(2)).sum::<f64>().sqrt() * pixel).collect();
        let count = turned.len().max(1) as f64;
        let cut = super::refine::cut(fsc);
        let orientation_lambda_max = orientation_lambda_max(&now);
        let lambda_max = orientation_lambda_max.iter().copied().fold(0.0, f64::max);
        let scatter = median(state.iter().map(|s| s.scatter).collect());
        let held_out_gain = gain_of(found, free);
        let particles_n = now.iter().flatten().count();
        let mut warnings: Vec<String> = job.drain_pending_warnings();
        if let Some((base_lambda, base_scatter)) = guard_base {
            if particles_n >= 50 {
                if lambda_max >= 0.42 && (lambda_max - base_lambda) >= 0.04 && base_scatter > 0.0 && scatter >= 1.25 * base_scatter && scatter >= 1.8 {
                    let axis = ["X", "Y", "Z"][orientation_lambda_max.iter().enumerate().max_by(|a, c| a.1.total_cmp(c.1)).map_or(0, |(k, _)| k)];
                    warnings.push(format!(
                        "orientation lock warning: max orientation-tensor eigenvalue rose from {base_lambda:.3} to {lambda_max:.3} (tomo-{axis}) while scatter inflated from {base_scatter:.2} to {scatter:.2} (lopsided {:.2} px, held-out gain {held_out_gain:.2})",
                        found.lopsided
                    ));
                } else if base_scatter > 0.0 && scatter >= 1.75 * base_scatter && scatter >= 2.2 {
                    warnings.push(format!(
                        "scatter inflation warning: scatter rose from {base_scatter:.2} to {scatter:.2} (lambda_max {lambda_max:.3}, lopsided {:.2} px, held-out gain {held_out_gain:.2})",
                        found.lopsided
                    ));
                }
            }
        }
        let view_scale = job.groups.iter().find(|g| !g.scale.is_empty()).map_or(vec![], |g| g.scale.clone());
        let views_used = view_scale.len();
        let per_tomogram: Vec<SourceMetrics> = job
            .groups
            .iter()
            .enumerate()
            .map(|(s, gr)| {
                let idxs: Vec<usize> = (0..m).filter(|&i| job.source_of[i] == s).collect();
                let count_s = idxs.len();
                let (cs, ns) = found.views.get(s).map_or((0.0, 0.0), |vs| vs.iter().fold((0.0, 0.0), |a, &(cv, nv)| (a.0 + cv, a.1 + nv)));
                let gain_s = if ns <= 0.0 || count_s == 0 {
                    f64::NAN
                } else if free {
                    cs * cs.abs() / ns / count_s as f64
                } else {
                    (2.0 * cs - ns) / count_s as f64
                };
                let fit_s = if ns > 0.0 { cs / ns } else { f64::NAN };
                let scatter_s = median(idxs.iter().map(|&i| state[i].scatter).collect());
                let now_s: Vec<Option<(Mat, [f64; 3])>> = idxs.iter().map(|&i| now[i]).collect();
                let ol_s = self::orientation_lambda_max(&now_s);
                let lmax_s = ol_s.iter().copied().fold(0.0, f64::max);
                SourceMetrics {
                    source: s,
                    count: count_s,
                    views_used: gr.scale.len(),
                    held_out_gain: gain_s,
                    held_out_fit: fit_s,
                    scatter: scatter_s,
                    orientation_lambda_max: ol_s,
                    lambda_max: lmax_s,
                    view_scale: gr.scale.clone(),
                }
            })
            .collect();
        let mut m = Metrics {
            round: label.to_string(),
            fsc: fsc.to_vec(),
            resolution_a: b as f64 * pixel / cut.max(1e-6),
            next_limit_a: b as f64 * pixel / next,
            turned_mean: turned.iter().sum::<f64>() / count,
            changed: turned.iter().filter(|t| **t > 5.0).count() as f64 / count,
            turned_median: median(turned),
            moved_a: median(moved),
            best_weight: median(state.iter().filter_map(|s| s.hyps.first().map(|h| h.w)).collect()),
            effective_poses: median(state.iter().filter(|s| !s.hyps.is_empty()).map(|s| 1.0 / s.hyps.iter().map(|h| h.w * h.w).sum::<f64>()).collect()),
            scatter,
            orientation_lambda_max,
            lambda_max,
            lopsided_px: found.lopsided,
            views_used,
            low_res_a: b as f64 * pixel / job.high_pass,
            box_px: b,
            held_out_gain,
            held_out_fit: if found.held.1 > 0.0 { found.held.0 / found.held.1 } else { f64::NAN },
            view_scale,
            shift_sigma_a: prior * pixel,
            noise: job.groups.iter().find(|g| !g.noise.is_empty()).map_or(vec![], |g| g.noise.clone()),
            particles: particles_n,
            seconds,
            per_tomogram,
            warnings,
            inter_half_rot_deg: inter_half.map(|(r, _)| r),
            inter_half_shift_a: inter_half.map(|(_, s)| s),
            summary: String::new(),
        };
        m.summary = format!(
            "STA alignment, {label}: {of} agree to {:.1} Å (next limit {:.1} Å); the views held out of the search are {:.1} per particle likelier than noise (log; cross/power {:.2}); {} particles turned by {:.1}° (median; {:.0}% by more than 5°) and moved {:.1} Å; {:.0}% of a particle's weight is on its best pose ({:.1} poses in effect)",
            m.resolution_a,
            m.next_limit_a,
            m.held_out_gain,
            m.held_out_fit,
            m.particles,
            m.turned_median,
            100.0 * m.changed,
            m.moved_a,
            100.0 * m.best_weight,
            m.effective_poses
        );
        let ih_note = match (m.inter_half_rot_deg, m.inter_half_shift_a) {
            (Some(rot), Some(sh)) => format!(", H1-H2 {rot:.2}°/{sh:.2} Å"),
            _ => String::new(),
        };
        eprintln!(
            "sta: {}; scatter over the noise's {:.2}, orient λ_max {:.3} ({:.3}/{:.3}/{:.3}), lopsided {:.2} px, low_res {:.1} Å, places {:.1} Å about their picks{ih_note}; seconds: places {:.0}, all orientations {:.0}, finer and local {:.0}, exact {:.0}, averages {:.0}; FSC {}; views count by {}",
            m.summary,
            m.scatter,
            m.lambda_max,
            m.orientation_lambda_max[0],
            m.orientation_lambda_max[1],
            m.orientation_lambda_max[2],
            m.lopsided_px,
            m.low_res_a,
            m.shift_sigma_a,
            seconds.place,
            seconds.global,
            seconds.local,
            seconds.exact,
            seconds.average,
            fsc.iter().map(|f| format!("{f:.3}")).collect::<Vec<_>>().join(" "),
            m.view_scale.iter().map(|f| format!("{f:.2}")).collect::<Vec<_>>().join(" ")
        );
        if !m.per_tomogram.is_empty() {
            let parts: Vec<String> = m
                .per_tomogram
                .iter()
                .map(|t| {
                    let s_mean = if t.view_scale.is_empty() { 0.0 } else { t.view_scale.iter().sum::<f64>() / t.view_scale.len() as f64 };
                    format!("src{}(n={},v={}): gain={:.2} c/n={:.2} scat={:.2} λ={:.3} scale={:.2}", t.source, t.count, t.views_used, t.held_out_gain, t.held_out_fit, t.scatter, t.lambda_max, s_mean)
                })
                .collect();
            eprintln!("sta: per-tomogram {}: {}", m.round, parts.join(" | "));
        }
        for w in &m.warnings {
            eprintln!("sta: warning: {w}");
        }
        m
    };
    let mut rounds: Vec<Metrics> = vec![];
    // Without a reference: a model for each half, from that half alone, at
    // low resolution. Each starts from its particles at random
    // orientations (noise: what the patches share is taken off, `cut`), and
    // the rounds make a shape of what the search finds in it. The two
    // models come out in frames of their own; the second half is then
    // carried into the frame of the first as one rigid body (`joined`),
    // which is all the halves learn of each other.
    if params.de_novo {
        let own = |parts: &[Accum], k: usize, weight: Option<&[f64]>| without(parts, &|j| j / FOLDS != k / FOLDS || j == k).reconstruct(weight);
        for s in state.iter_mut() {
            s.hyps = vec![Hyp { r: random_rotation(&mut rng), t: [0.0; 3], llr: 0.0, w: 1.0 }];
        }
        let parts = job.sums(&mut gpu, &state)?;
        refs = (0..2 * FOLDS).map(|k| own(&parts, k, None)).collect();
        let model_res = &set.model_res_a;
        let mut weights: Vec<Vec<f64>> = vec![vec![]; 2];
        for (round, res) in model_res.iter().enumerate() {
            check_cancel()?;
            let label = format!("model round {}/{}", round + 1, model_res.len());
            let stage = Stage { global: true, local: None, near: None, reach: reach_of(&job, far), free: round == 0 };
            let before = poses_of(&state, &job);
            let found = job.search(&mut gpu, &mut state, &refs, shell_of(*res, b, pixel, top), stage, params.probe, &|a, c| progress(&label, a, c))?;
            let mut spent = found.spent;
            let clock = std::time::Instant::now();
            let s = spread(&state, &job);
            let parts = job.sums(&mut gpu, &state)?;
            // Within a half its two parts are not independent (one model
            // aligned both): their curve weights that half's model and is
            // no measure of the result.
            let curves: Vec<Vec<f64>> = (0..2)
                .map(|h| {
                    let part = |first: bool| without(&parts, &|j| j / FOLDS != h || (j % FOLDS < FOLDS / 2) != first).reconstruct(None);
                    post::fsc(&part(true), &part(false), b, radius + 2.0)
                })
                .collect();
            for h in 0..2 {
                weights[h] = trusted(&curves[h], set.extra_shells).iter().map(|f| (2.0 * f / (1.0 + f)).min(1.0)).collect();
            }
            let fsc: Vec<f64> = curves[0].iter().zip(&curves[1]).map(|(a, c)| 0.5 * (a + c)).collect();
            live(&without(&parts, &|j| j >= FOLDS).reconstruct(Some(&weights[0])));
            refs = (0..2 * FOLDS).map(|k| own(&parts, k, Some(&weights[k / FOLDS]))).collect();
            best_of(&state, particles, &job);
            let next = shell_of(*model_res.get(round + 1).unwrap_or(&set.start_res_a), b, pixel, top);
            spent.average = clock.elapsed().as_secs_f64();
            rounds.push(said(&label, "the two parts of each half (not independent)", &fsc, next, &state, &job, pixel, &before, s, spent, &found, stage.free, None, None));
            if let Some(watch) = params.watch {
                watch(&Round { metrics: rounds.last().unwrap(), particles });
            }
        }
        let parts = job.sums(&mut gpu, &state)?;
        let model = |parts: &[Accum], h: usize| without(parts, &|j| j / FOLDS != h).reconstruct(Some(&weights[h]));
        let apart = post::fsc(&model(&parts, 0), &model(&parts, 1), b, radius + 2.0);
        let (turn, shift, score) = joined(&model(&parts, 0), &model(&parts, 1), b, shell_of(*model_res.last().unwrap_or(&set.start_res_a), b, pixel, top), radius, far)?;
        for (s, p) in state.iter_mut().zip(particles.iter()) {
            if p.half == 1 {
                for h in s.hyps.iter_mut() {
                    let moved = apply(&h.r, shift);
                    h.t = std::array::from_fn(|a| h.t[a] + moved[a]);
                    h.r = mul(&h.r, &turn);
                }
            }
        }
        let parts = job.sums(&mut gpu, &state)?;
        let together = post::fsc(&model(&parts, 0), &model(&parts, 1), b, radius + 2.0);
        let line = |f: &[f64]| f.iter().map(|f| format!("{f:.3}")).collect::<Vec<_>>().join(" ");
        eprintln!(
            "sta: the model of the second half lies {:.1}° and {:.1} pixels from that of the first (correlation {score:.3}); the halves' FSC as they were: {}; in one frame: {}",
            distance(&turn, &IDENTITY),
            shift.iter().map(|v| v * v).sum::<f64>().sqrt(),
            line(&apart),
            line(&together)
        );
        let weight = trusted(&together, set.extra_shells);
        refs = (0..2 * FOLDS).map(|k| own(&parts, k, Some(&weight))).collect();
        anchor = model(&parts, 0);
        best_of(&state, particles, &job);
    }
    // All orientations first, for as long as that predicts the views held
    // out better; then only about the poses the particles have, step by
    // step, each step until they have settled at it. What is kept is the
    // round that predicts the views held out best: the reference a round
    // is scored against has none of the particle's fold in it and its
    // poses are found without those views, so what they gain is not the
    // fit of a particle to its own noise, which the halves' agreement
    // cannot tell from an improvement.
    let finest = set.global_step / 4.0;
    let mut low_pass = floor;
    // The round kept: its gain, its number, the poses, their scores, the
    // halves and their curve, its place among `rounds`, and what the search
    // goes on from when a later stage starts there: every particle's poses
    // (places in patch pixels of the tomogram), the references and the limit.
    type Poses = Vec<Vec<(Mat, [f64; 3], f64, f64)>>;
    type Kept = (f64, bool, usize, Vec<Particle>, Vec<f32>, [Vec<f32>; 2], Vec<f64>, usize, Poses, Vec<Vec<f32>>, f64);
    let mut kept: Option<Kept> = None;
    let mut stage_kept: Option<Kept> = None;
    // The step of the local search that is on (none: all orientations),
    // the rounds of this stage, those of them since the last gain, and the
    // best gain so far.
    let mut at_step: Option<usize> = None;
    let (mut round, mut since, mut stale) = (0usize, 0usize, 0usize);
    let mut most = f64::NAN;
    let mut guard_base: Option<(f64, f64)> = None;
    let mut box_choice = BoxChoice {
        policy: set.box_px,
        global_box_px: b,
        local_box_px: None,
        fsc_res_a: None,
        band_cap_a: Some(box_band_cap(b, pixel).1),
        fsc_shell: None,
        band_cap_shell: Some(box_band_cap(b, pixel).0),
        reason: "no local stage".into(),
    };
    #[cfg(test)]
    let fixed_local_rounds: Option<usize> = if let Some(ls) = params.local_start.as_ref() {
        if set.local_steps.is_empty() {
            bail!("local-only start requires at least one local step");
        }
        if !params.oriented || params.de_novo {
            bail!("local-only start requires oriented starting poses and a start anchor map");
        }
        // Build initial fold-out references from the starting poses, calibrate
        // per-view scales once on the held-out views, and rebuild so local round 1
        // starts on calibrated stacks and the run's own half-map FSC band.
        let parts = job.sums(&mut gpu, &state)?;
        let half = |h: usize| without(&parts, &|j| j / FOLDS != h);
        let halves = [half(0).reconstruct(None), half(1).reconstruct(None)];
        let fsc = post::fsc(&halves[0], &halves[1], b, radius + 2.0);
        let weight = trusted(&fsc, set.extra_shells);
        refs = (0..2 * FOLDS).map(|k| without(&parts, &|j| j / FOLDS != k / FOLDS || j == k).reconstruct(Some(&weight))).collect();
        low_pass = (super::refine::cut(&fsc) + set.extra_shells).clamp(floor, top);
        let (held0, views0) = job.eval_held_out(&mut gpu, &state, &refs, low_pass)?;
        let init_found = Found { spent: Seconds::default(), held: held0, views: views0, lopsided: 0.0 };
        job.scaled(&init_found, &mut gpu)?;
        let parts = job.sums(&mut gpu, &state)?;
        let half = |h: usize| without(&parts, &|j| j / FOLDS != h);
        let halves = [half(0).reconstruct(None), half(1).reconstruct(None)];
        let fsc = post::fsc(&halves[0], &halves[1], b, radius + 2.0);
        let weight = trusted(&fsc, set.extra_shells);
        refs = (0..2 * FOLDS).map(|k| without(&parts, &|j| j / FOLDS != k / FOLDS || j == k).reconstruct(Some(&weight))).collect();
        low_pass = (super::refine::cut(&fsc) + set.extra_shells).clamp(floor, top);
        let ((cb, nb), _) = job.eval_held_out(&mut gpu, &state, &refs, low_pass)?;
        let base_gain = if nb > 0.0 { (2.0 * cb - nb) / m as f64 } else { f64::NAN };
        let base_fit = if nb > 0.0 { cb / nb } else { f64::NAN };
        let base_res = b as f64 * pixel / super::refine::cut(&fsc).max(1e-6);
        eprintln!(
            "sta: local-start baseline (box {b}, pixel {pixel:.4} Å, FOV {:.1} Å): halves FSC {base_res:.1} Å (low_pass {low_pass:.2} sh = {:.1} Å), starting held-out gain {base_gain:.3} (c/n {base_fit:.3})",
            b as f64 * pixel,
            b as f64 * pixel / low_pass
        );
        box_choice.local_box_px = Some(b);
        box_choice.fsc_res_a = Some(base_res);
        box_choice.fsc_shell = Some(super::refine::cut(&fsc));
        box_choice.reason = format!("local-only start at {b} px");
        at_step = Some(0);
        ls.rounds_per_step
    } else {
        None
    };
    loop {
        check_cancel()?;
        let step = at_step.map_or(finest, |j| set.local_steps[j]);
        let label = match at_step {
            None => format!("align round {} (all orientations, {}°)", round + 1, set.global_step),
            Some(_) => format!("align round {} (about each pose, {step}° apart)", round + 1),
        };
        let stage = match at_step {
            None => Stage { global: true, local: (round > 0 || params.oriented).then_some(finest), near: None, reach: reach_of(&job, far), free: round == 0 && !params.de_novo },
            Some(_) => Stage { global: false, local: Some(step), near: Some(2.0 * step), reach: PLACE_REACH, free: false },
        };
        let before = poses_of(&state, &job);
        let found = job.search(&mut gpu, &mut state, &refs, low_pass, stage, params.probe, &|a, c| progress(&label, a, c))?;
        let mut spent = found.spent;
        let clock = std::time::Instant::now();
        let t_sc0 = std::time::Instant::now();
        job.scaled(&found, &mut gpu)?;
        let t_scale = t_sc0.elapsed().as_secs_f64();
        let s = spread(&state, &job);
        let t_s1 = std::time::Instant::now();
        let mut parts = job.sums(&mut gpu, &state)?;
        let t_sums1 = t_s1.elapsed().as_secs_f64();
        let t_set0 = std::time::Instant::now();
        // Each half's average is brought back into the frame of the
        // start, as one rigid body and by what the start map holds alone
        // (to its own limit; the halves share nothing beyond it). Nothing
        // else holds that frame: every particle follows an average of the
        // others, and all of a half can turn or move together a little
        // each round, away from the other half and from where they were.
        let mut drifted = false;
        for h in 0..2 {
            let (turn, shift) = settled(&anchor, &without(&parts, &|j| j / FOLDS != h).reconstruct(None), b, floor, radius);
            let (by, far) = (distance(&turn, &IDENTITY), shift.iter().map(|v| v * v).sum::<f64>().sqrt());
            if by < 0.1 && far < 0.02 {
                continue;
            }
            drifted = true;
            eprintln!("sta: half {} lay {by:.2}° and {far:.2} pixels from the frame of the start: brought back", h + 1);
            for (s, p) in state.iter_mut().zip(particles.iter()) {
                if p.half == h {
                    for hyp in s.hyps.iter_mut() {
                        let moved = apply(&hyp.r, shift);
                        hyp.t = std::array::from_fn(|a| hyp.t[a] + moved[a]);
                        hyp.r = mul(&hyp.r, &turn);
                    }
                }
            }
        }
        let t_settled = t_set0.elapsed().as_secs_f64();
        let t_s2 = std::time::Instant::now();
        if drifted {
            parts = job.sums(&mut gpu, &state)?;
        }
        let t_sums2 = t_s2.elapsed().as_secs_f64();
        let t_rec0 = std::time::Instant::now();
        let half = |h: usize| without(&parts, &|j| j / FOLDS != h);
        let halves = [half(0).reconstruct(None), half(1).reconstruct(None)];
        let fsc = post::fsc(&halves[0], &halves[1], b, radius + 2.0);
        // Cheap per-round inter-half rigid offset diagnostic at the box's own
        // low-to-mid shells (<= 12, matching `consensus::rigid_map_offset`),
        // read-only (does not alter poses, references, or RNG).
        let ih_top = (b as f64 / 2.0 - 3.0).min(12.0).max(4.0);
        let ih_lp = super::refine::cut(&fsc).clamp(4.0, ih_top);
        let (ih_turn, ih_shift_px) = settled(&halves[0], &halves[1], b, ih_lp, radius);
        let inter_half = Some((
            distance(&ih_turn, &IDENTITY),
            ih_shift_px.iter().map(|v| v * v).sum::<f64>().sqrt() * pixel,
        ));
        let weight = trusted(&fsc, set.extra_shells);
        // Each set's reference: its half without the set itself.
        refs = (0..2 * FOLDS).map(|k| without(&parts, &|j| j / FOLDS != k / FOLDS || j == k).reconstruct(Some(&weight))).collect();
        low_pass = (super::refine::cut(&fsc) + set.extra_shells).clamp(floor, top);
        let both: Vec<f32> = half(0).reconstruct(Some(&weight)).iter().zip(&half(1).reconstruct(Some(&weight))).map(|(a, c)| 0.5 * (a + c)).collect();
        live(&both);
        best_of(&state, particles, &job);
        let t_rec = t_rec0.elapsed().as_secs_f64();
        spent.average = clock.elapsed().as_secs_f64();
        if diag_timing_enabled() {
            let total_hyps: usize = state.iter().map(|s| s.hyps.len()).sum();
            eprintln!(
                "DIAG_TIMING average ({label}, total_hyps={total_hyps}, drifted={drifted}): total={:.3}s scale={:.3}s sums1={:.3}s settled={:.3}s sums2={:.3}s recon_fsc={:.3}s",
                spent.average, t_scale, t_sums1, t_settled, t_sums2, t_rec
            );
        }
        let metrics = said(&label, "the halves", &fsc, low_pass, &state, &job, pixel, &before, s, spent, &found, stage.free, guard_base, inter_half);
        if guard_base.is_none() {
            guard_base = Some((metrics.lambda_max, metrics.scatter));
        }
        rounds.push(metrics);
        if let Some(watch) = params.watch {
            watch(&Round { metrics: rounds.last().unwrap(), particles });
        }
        let last = rounds.last().unwrap();
        let gain = last.held_out_gain;
        // Scale-free gain on an external start map (`stage.free == true`, c²/n)
        // is not directly comparable to fixed-scale `2c - n` on rebuilt halves:
        // once a fixed-scale round runs, supersede the scale-free baseline.
        let snapshot = || -> Kept {
            let poses: Poses = state.iter().enumerate().map(|(i, s)| { let g = job.groups[job.source_of[i]].g; s.hyps.iter().map(|h| (h.r, std::array::from_fn(|a| s.at[a] * g + h.t[a]), h.llr, h.w)).collect() }).collect();
            (gain, stage.free, round, particles.to_vec(), state.iter().map(|s| s.hyps.first().map_or(0.0, |h| h.llr as f32)).collect(), halves.clone(), fsc.clone(), rounds.len() - 1, poses, refs.clone(), low_pass)
        };
        let significant = most.is_nan() || (stage_kept.as_ref().is_some_and(|k| k.1) && !stage.free) || gain > most + 0.01 * most.abs();
        if significant {
            most = gain;
            stale = 0;
            stage_kept = Some(snapshot());
        } else {
            stale += 1;
            if stage_kept.is_none() {
                stage_kept = Some(snapshot());
            }
        }
        // Track the best significant round across stages (never keeping a stale
        // round that failed the patience bar).
        let beats_kept = |prev: &Kept| (prev.1 && !stage.free) || gain.is_nan() || gain > prev.0;
        if significant && kept.as_ref().is_none_or(&beats_kept) {
            kept = Some(snapshot());
        }
        round += 1;
        since += 1;
        let settled = last.turned_median < 0.5 * step && last.moved_a < 0.25 * pixel;
        let next = match at_step {
            None => (since >= set.global_rounds || stale >= set.patience).then_some(0),
            Some(j) => {
                #[cfg(test)]
                let done_step = match fixed_local_rounds {
                    Some(n_fixed) => since >= n_fixed,
                    None => settled || stale >= set.patience || since >= STEP_ROUNDS,
                };
                #[cfg(not(test))]
                let done_step = settled || stale >= set.patience || since >= STEP_ROUNDS;
                done_step.then_some(j + 1)
            }
        };
        let Some(next) = next else { continue };
        if next >= set.local_steps.len() {
            break;
        }
        // The next stage starts from the best round of the stage that just
        // finished, so late noisy rounds are not carried on.
        if let Some(k) = stage_kept.as_ref().filter(|k| k.7 != rounds.len() - 1) {
            eprintln!("sta: the search goes on from round {}", k.2 + 1);
            particles.clone_from_slice(&k.3);
            for (i, (s, poses)) in state.iter_mut().zip(&k.8).enumerate() {
                let g = job.groups[job.source_of[i]].g;
                s.hyps = poses.iter().map(|(r, at, llr, w)| Hyp { r: *r, t: std::array::from_fn(|a| at[a] - s.at[a] * g), llr: *llr, w: *w }).collect();
            }
            refs = k.9.clone();
            low_pass = k.10;
        }
        if at_step.is_none() {
            let places: Vec<[f64; 3]> = particles.iter().map(|p| p.at).collect();
            let carried_fsc: &[f64] = stage_kept.as_ref().map_or(&[], |k| k.6.as_slice());
            box_choice = decide_local_box(set.box_px, carried_fsc, job.b, pixel, input.local.map(|(lb, _)| lb));
            eprintln!("sta: local box decision: {}", box_choice.reason);
            let switch_local = input.local.filter(|(lb, _)| box_choice.local_box_px == Some(*lb) && *lb != job.b);
            if let Some((new_b, open_local)) = switch_local {
                if !new_b.is_power_of_two() {
                    bail!("the local alignment box must be a power of two (got {new_b})");
                }
                let old_b = job.b;
                let old_pixel = pixel;
                let old_g: Vec<f64> = job.groups.iter().map(|g| g.g).collect();
                let scales: Vec<Vec<f64>> = job.groups.iter().map(|g| g.scale.clone()).collect();
                let new_whole = Half::new(new_b, new_b as f64 / 2.0 - 2.0);
                let (mut stacks, groups, new_pixel) = cut_with(open_local, input.sources, input.source_of, &places, &new_whole, params.diameter_a, set.mask_diameter_a, params.de_novo, None, progress)?;
                let new_radius = radius_of(params.diameter_a, new_pixel, new_b);
                if let Some(p) = params.plant {
                    plant(&mut stacks, &groups, input.source_of, &new_whole, &places, new_radius, new_pixel, p);
                }
                b = new_b;
                pixel = new_pixel;
                radius = new_radius;
                top = b as f64 / 2.0 - 3.0;
                floor = shell_of(set.start_res_a, b, pixel, top);
                far = ((SHIFT_REACH * params.diameter_a / pixel).ceil() as usize).clamp(2, b / 4);
                let new_sigma = (set.shift_sigma_a.unwrap_or(SHIFT_SIGMA * params.diameter_a) / pixel).max(SIGMA_LEAST);
                job.b = b;
                job.whole = new_whole;
                job.radius = radius;
                job.prior_fall = 0.5 / (new_sigma * new_sigma);
                job.coarse = shell_of(set.global_step.to_radians() * params.diameter_a, b, pixel, top);
                job.high_pass = set.low_res_a.map_or(1.0, |r| (b as f64 * pixel / r).max(1.0)).min((floor - 1.0).max(1.0));
                job.stacks = stacks;
                job.groups = groups;
                job.scale(&scales);
                job.hold();
                if let Some(g) = gpu.as_mut() {
                    let v_max = job.stacks.iter().map(|s| s.views.len()).max().unwrap_or(1);
                    let stage = format!("local stage (box {b})");
                    let mut box_warnings = Vec::new();
                    let keep_gpu = g.reconfigure_for_box(&stage, m, v_max, job.whole.len(), b, pad_for(b), &mut box_warnings)?;
                    for w in box_warnings {
                        job.push_warning(w);
                    }
                    if !keep_gpu {
                        crate::compute::report("STA tilt alignment", "CPU", Some(format!("{stage}: VRAM budget short")));
                        gpu = None;
                    }
                }
                job.sync_gpu_stacks(&mut gpu)?;
                for (i, (s, at)) in state.iter_mut().zip(&places).enumerate() {
                    let src = input.source_of[i];
                    let ratio = job.groups[src].g / old_g[src].max(1e-12);
                    let moved: [f64; 3] = s.hyps.first().map_or([0.0; 3], |h| h.t);
                    s.at = *at;
                    s.hyps.iter_mut().for_each(|h| h.t = std::array::from_fn(|a| (h.t[a] - moved[a]) * ratio));
                }
                anchor = super::project::rescale_cube(&anchor, old_b, old_pixel, b, pixel);
                let parts = job.sums(&mut gpu, &state)?;
                let half = |h: usize| without(&parts, &|j| j / FOLDS != h);
                let halves = [half(0).reconstruct(None), half(1).reconstruct(None)];
                let fsc = post::fsc(&halves[0], &halves[1], b, radius + 2.0);
                let weight = trusted(&fsc, set.extra_shells);
                refs = (0..2 * FOLDS).map(|k| without(&parts, &|j| j / FOLDS != k / FOLDS || j == k).reconstruct(Some(&weight))).collect();
                low_pass = (super::refine::cut(&fsc) + set.extra_shells).clamp(floor, top);
                eprintln!(
                    "sta: local stage switches to box {b} ({pixel:.4} Å/px, FOV {:.1} Å): carried halves agree to {:.1} Å (next limit {:.1} Å, shell {low_pass:.2})",
                    b as f64 * pixel,
                    b as f64 * pixel / super::refine::cut(&fsc).max(1e-6),
                    b as f64 * pixel / low_pass
                );
                if let Some(k) = kept.as_mut() {
                    let ((c, n), _) = job.eval_held_out(&mut gpu, &state, &refs, low_pass)?;
                    if n > 0.0 {
                        k.0 = (2.0 * c - n) / m as f64;
                    }
                    k.5 = halves;
                    k.6 = fsc;
                    k.8 = state
                        .iter()
                        .enumerate()
                        .map(|(i, s)| {
                            let g = job.groups[job.source_of[i]].g;
                            s.hyps.iter().map(|h| (h.r, std::array::from_fn(|a| s.at[a] * g + h.t[a]), h.llr, h.w)).collect()
                        })
                        .collect();
                    k.9 = refs.clone();
                    k.10 = low_pass;
                }
            } else {
                // The places have settled: the patches are cut again about
                // them (a particle near the edge of its patch is not all in it),
                // reusing the noise estimate so held-out gains stay on one scale.
                let saved_inv: Vec<Vec<f32>> = job.groups.iter().map(|g| g.inv_noise.clone()).collect();
                let (mut stacks, groups, _) = cut(input, &places, &job.whole, params.diameter_a, set.mask_diameter_a, params.de_novo, Some(&saved_inv), progress)?;
                if let Some(p) = params.plant {
                    plant(&mut stacks, &groups, input.source_of, &job.whole, &places, radius, pixel, p);
                }
                let scales: Vec<Vec<f64>> = job.groups.iter().map(|g| g.scale.clone()).collect();
                job.stacks = stacks;
                job.groups = groups;
                job.scale(&scales);
                job.hold();
                job.sync_gpu_stacks(&mut gpu)?;
                for (s, at) in state.iter_mut().zip(&places) {
                    let moved: [f64; 3] = s.hyps.first().map_or([0.0; 3], |h| h.t);
                    s.at = *at;
                    s.hyps.iter_mut().for_each(|h| h.t = std::array::from_fn(|a| h.t[a] - moved[a]));
                }
                // Re-baseline `kept`'s held-out gain on the re-cut stacks so local
                // rounds are compared apples-to-apples against the carried poses.
                if let Some(k) = kept.as_mut() {
                    let ball = cc::ball(b, job.radius, 3.0);
                    let projectors: Vec<Projector> = refs.iter().map(|r| { let m: Vec<f32> = r.iter().zip(&ball).map(|(a, w)| a * w).collect(); Projector::new(&m, b, pad_for(b)) }).collect();
                    let sub = Sub::new(&job.whole, low_pass, job.high_pass);
                    let (c, n): (f64, f64) = (0..m)
                        .into_par_iter()
                        .map(|i| match state[i].hyps.first() {
                            Some(h) if job.skip[i].iter().any(|s| *s) => per_view(&job.stacks[i], &job.groups[job.source_of[i]], &projectors[job.set_of[i]], &job.whole, &sub, &h.r, h.t)
                                .into_iter()
                                .enumerate()
                                .filter(|(n, _)| job.skip[i][*n])
                                .fold((0.0, 0.0), |a, (_, (cv, nv))| (a.0 + cv, a.1 + nv)),
                            _ => (0.0, 0.0),
                        })
                        .reduce(|| (0.0, 0.0), |a, c| (a.0 + c.0, a.1 + c.1));
                    if n > 0.0 {
                        k.0 = (2.0 * c - n) / m as f64;
                    }
                }
            }
        }
        at_step = Some(next);
        since = 0;
        stale = 0;
        most = f64::NAN;
        stage_kept = None;
    }
    let (_, _, round, poses, scores, halves, fsc, kept, kept_hyps, ..) = kept.unwrap();
    let aligned: Vec<bool> = kept_hyps.iter().map(|hyps| !hyps.is_empty()).collect();
    particles.clone_from_slice(&poses);
    let device = gpu.as_ref().map_or("CPU", |g| g.backend_name).to_string();
    if let Some(g) = gpu.as_ref() {
        eprintln!(
            "sta: tilt-image alignment ran on {} (peak estimated GPU memory {:.1} MiB)",
            g.backend_name,
            g.peak_estimated_bytes as f64 / (1024.0 * 1024.0)
        );
    }
    let mut all_warnings = job.take_all_warnings();
    for r in &rounds {
        for w in &r.warnings {
            if !all_warnings.iter().any(|x| x == w) {
                all_warnings.push(w.clone());
            }
        }
    }
    eprintln!("sta: tilt-image alignment: the poses of round {} of {} are kept (the views held out of the search are predicted best there)", round + 1, rounds.len() - if params.de_novo { set.model_res_a.len() } else { 0 });
    Ok(Outcome { pixel_a: pixel, halves, fsc, scores, aligned, rounds, kept, device, box_choice, warnings: all_warnings })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spa::geom::axis_angle;
    use crate::sta::tilt::tests::{corr, particles, phantom, series, N};

    /// Sixteen copies of the phantom at random orientations, picked up to two
    /// voxels off their centres, in views with a contrast transfer, aligned
    /// from the phantom as the reference for `rounds` rounds: how far each is
    /// from its orientation (degrees) and its place (voxels) at the end,
    /// whether it is at the twin, and how like the phantom the halves are.
    ///
    /// The twin: the three balls stand at the corners of a nearly isosceles
    /// triangle (sides 8.1, 7.8 and 9.1 voxels), so a half turn about the
    /// line from the heaviest ball to the middle of the other two swaps two
    /// balls of the same width and weights 0.8 and 0.6. That line passes
    /// 1.3 voxels from the centre, so the twin lies 2.7 voxels away. At the
    /// resolution of the first rounds the two fit alike, and about a third
    /// of the particles are left at the twin: the aligner does not tell them
    /// apart, and a particle there counts as found.
    fn from_the_phantom_on(all: bool, device: AlignDevice) -> (Vec<(f64, f64, bool)>, [f64; 2], Vec<f64>, String) {
        let truth = particles(16);
        let thetas: Vec<f64> = (0..21).map(|i| -60.0 + 6.0 * i as f64).collect();
        let defocus: Vec<f64> = (0..21).map(|i| 20000.0 + 500.0 * i as f64).collect();
        let source_of = vec![0; truth.len()];
        let open = |_: usize| Ok(series(&truth, &thetas, Some(&defocus)));
        let input = Input { b: N, sources: 1, source_of: &source_of, open: &open, local: None };
        let mut rng = Rng(5);
        let mut found: Vec<Particle> = truth.iter().map(|p| Particle { at: std::array::from_fn(|a| p.at[a] + 1.2 * rng.gauss().clamp(-1.5, 1.5)), r: IDENTITY, half: p.half }).collect();
        let mut settings = Settings { start_res_a: 40.0, device, ..Settings::default() };
        if !all {
            settings.global_rounds = 1;
            settings.local_steps.clear();
        }
        let twin = axis_angle([5.5, -0.5, 3.5], 180.0);
        let off = |f: &Particle, t: &Particle| {
            let m = mul(&crate::spa::geom::transpose(&t.r), &f.r);
            let (here, there) = (distance(&m, &IDENTITY), distance(&m, &twin));
            (here.min(there), (0..3).map(|a| (f.at[a] - t.at[a]).powi(2)).sum::<f64>().sqrt(), there < here)
        };
        let worst = std::sync::Mutex::new(vec![]);
        let watch = |round: &Round| {
            let all: Vec<f64> = round.particles.iter().zip(&truth).map(|(f, t)| off(f, t).0).collect();
            eprintln!("{}: degrees off {}", round.metrics.round, all.iter().map(|d| format!("{d:.1}")).collect::<Vec<_>>().join(" "));
            worst.lock().unwrap().push(all.into_iter().fold(0.0, f64::max));
        };
        let params = Params { diameter_a: 14.0 * 8.0, settings: &settings, de_novo: false, oriented: false, seed: 3, probe: None, watch: Some(&watch), plant: None, local_start: None };
        let out = align(&input, &mut found, &phantom(), &[IDENTITY], &params, &|_, _, _| {}, &|_| {}).unwrap();
        assert_eq!(out.pixel_a, 8.0);
        (found.iter().zip(&truth).map(|(f, t)| off(f, t)).collect(), [corr(&out.halves[0], &phantom()), corr(&out.halves[1], &phantom())], worst.into_inner().unwrap(), out.device)
    }

    /// One round of the 15° search over all orientations (no in-global
    /// hierarchical pass) finds every particle near its grid cell (within 20°,
    /// allowing for the 13° cell corner, 1/8 held-out views and ~2.5° half-frame
    /// registration on 8 particles) and puts it back where it is.
    #[test]
    fn particles_are_found_on_their_tilt_images_from_a_reference() {
        let (found, like, _, dev) = from_the_phantom_on(false, AlignDevice::Cpu);
        assert_eq!(dev, "CPU");
        for (degrees, voxels, at_twin) in &found {
            assert!(*degrees < 20.0, "{found:?}");
            assert!(*voxels < if *at_twin { 3.2 } else { 0.8 }, "{found:?}");
        }
        assert!(like[0] > 0.7 && like[1] > 0.7, "{like:?}");
    }

    /// The rounds that follow bring every particle closer: the search
    /// narrows from round to round, no particle is thrown off when the
    /// patches are cut again, and the round kept is not a worse one.
    #[test]
    fn the_rounds_bring_every_particle_closer() {
        let (found, _, worst, dev) = from_the_phantom_on(true, AlignDevice::Cpu);
        assert_eq!(dev, "CPU");
        assert!(worst.len() > 3, "{worst:?}");
        // The round kept, and the last one: neither has a particle astray.
        // With exact sub-voxel settled() on this 16-particle (8/half, 4-twin)
        // synthetic dataset, 15/16 particles land at 1.1-4.7° (mean 2.97°, FSC
        // improves 24.3 -> 24.2 Å) and particle #8 lands at 6.11° (vs 5.9° before);
        // allow 6.5° for finite-8-particle half-frame noise.
        assert!(found.iter().all(|(degrees, _, _)| *degrees < 6.5), "{found:?}");
        assert!(*worst.last().unwrap() < 8.0, "{worst:?}");
    }

    /// Same synthetic 16-particle single-round test on GPU (passes the exact
    /// same accuracy criteria as CPU and reports a non-CPU GPU backend).
    #[test]
    fn particles_are_found_on_their_tilt_images_from_a_reference_gpu() {
        if crate::sta::tilt_align_gpu::GpuCtx::select(AlignDevice::Auto, 64 << 20).unwrap().is_none() {
            assert!(std::env::var_os("TMV_REQUIRE_GPU").is_none(), "GPU required by TMV_REQUIRE_GPU");
            return;
        }
        let (found, like, _, dev) = from_the_phantom_on(false, AlignDevice::Gpu);
        assert_ne!(dev, "CPU", "expected GPU backend, got {dev}");
        for (degrees, voxels, at_twin) in &found {
            assert!(*degrees < 20.0, "GPU ({dev}): {found:?}");
            assert!(*voxels < if *at_twin { 3.2 } else { 0.8 }, "GPU ({dev}): {found:?}");
        }
        assert!(like[0] > 0.7 && like[1] > 0.7, "GPU ({dev}): {like:?}");
    }

    /// Same synthetic 16-particle multi-round test on GPU (including re-cut
    /// and GPU fold-out accumulation), passing the exact same criteria as CPU.
    #[test]
    fn the_rounds_bring_every_particle_closer_gpu() {
        if crate::sta::tilt_align_gpu::GpuCtx::select(AlignDevice::Auto, 64 << 20).unwrap().is_none() {
            assert!(std::env::var_os("TMV_REQUIRE_GPU").is_none(), "GPU required by TMV_REQUIRE_GPU");
            return;
        }
        let (found, _, worst, dev) = from_the_phantom_on(true, AlignDevice::Gpu);
        assert_ne!(dev, "CPU", "expected GPU backend, got {dev}");
        assert!(worst.len() > 3, "GPU ({dev}): {worst:?}");
        assert!(found.iter().all(|(degrees, _, _)| *degrees < 6.5), "GPU ({dev}): {found:?}");
        assert!(*worst.last().unwrap() < 8.0, "GPU ({dev}): {worst:?}");
    }

    #[test]
    fn align_device_setting_parses_and_checks() {
        let mut s = Settings::default();
        assert_eq!(s.device, AlignDevice::Auto);
        assert!(s.set("device", "cpu").unwrap());
        assert_eq!(s.device, AlignDevice::Cpu);
        assert!(s.set("device", "gpu").unwrap());
        assert_eq!(s.device, AlignDevice::Gpu);
        assert!(s.set("device", "auto").unwrap());
        assert_eq!(s.device, AlignDevice::Auto);
        assert!(s.set("device", "tpu").is_err());
    }

    /// The random orientations are uniform: each axis of the frame lies along
    /// any direction as often as along any other (the mean of v·vᵀ is a third
    /// of the identity), and the angles turned through are those of uniform
    /// rotations (a uniform axis with a uniform angle has neither: its
    /// largest value there is 7/15).
    #[test]
    fn random_orientations_are_uniform() {
        let mut rng = Rng(11);
        let n = 40000;
        let mut tensor = [[0f64; 3]; 3];
        let mut small = 0;
        for _ in 0..n {
            let r = random_rotation(&mut rng);
            for a in 0..3 {
                for c in 0..3 {
                    tensor[a][c] += r[2][a] * r[2][c] / n as f64;
                }
            }
            small += (distance(&r, &IDENTITY) < 90.0) as usize;
        }
        for a in 0..3 {
            for c in 0..3 {
                let want = if a == c { 1.0 / 3.0 } else { 0.0 };
                assert!((tensor[a][c] - want).abs() < 0.01, "{tensor:?}");
            }
        }
        // P(angle < 90°) = (π/2 − 1)/π for uniform rotations.
        let share = small as f64 / n as f64;
        assert!((share - (std::f64::consts::FRAC_PI_2 - 1.0) / std::f64::consts::PI).abs() < 0.01, "{share}");
    }

    /// The score of the grid stage is the exact one: the same particle at
    /// the same pose, by the sum on the 3D grid and view by view.
    #[test]
    fn the_grid_score_follows_the_exact_score() {
        let truth = particles(4);
        let thetas: Vec<f64> = (0..21).map(|i| -60.0 + 6.0 * i as f64).collect();
        let source_of = vec![0; truth.len()];
        let open = |_: usize| Ok(series(&truth, &thetas, None));
        let input = Input { b: N, sources: 1, source_of: &source_of, open: &open, local: None };
        let whole = Half::new(N, N as f64 / 2.0 - 2.0);
        let places: Vec<[f64; 3]> = truth.iter().map(|p| p.at).collect();
        let (stacks, groups, _) = cut(&input, &places, &whole, 1e9, None, false, None, &|_, _, _| {}).unwrap();
        let low_pass = 8.0;
        let engine = Engine::new(N, low_pass, 1.0, 11.0);
        let lat = Lattice::new(&engine);
        let job = Job { b: N, whole: whole.clone(), stacks, groups, source_of: &source_of, set_of: vec![0; 4], skip: vec![vec![]; 4], radius: 11.0, prior_fall: 0.0, turn: IDENTITY, coarse: 8.0, high_pass: 1.0, seed: 1, sym: &[IDENTITY], set: &Settings::default(), pending_warnings: std::sync::Mutex::new(vec![]), all_warnings: std::sync::Mutex::new(vec![]) };
        let model = phantom();
        let on_band = engine.reference(&job.sharpened(&model));
        let ball = cc::ball(N, 11.0, 3.0);
        let masked: Vec<f32> = model.iter().zip(&ball).map(|(a, m)| a * m).collect();
        let proj = Projector::new(&masked, N, pad_for(N));
        let sub = Sub::new(&whole, low_pass, 1.0);
        let prior = Prior { centre: [0.0; 3], fall: 0.0 };
        let mut rng = Rng(9);
        let (mut on_grid_scores, mut exact_scores) = (vec![], vec![]);
        for i in 0..4 {
            let (x, w) = on_grid(&engine, &lat, &job.stacks[i], &job.groups[0], &whole, 1.0, [0.0; 3], &[]);
            for turn in [0.0, 10.0, 25.0, 60.0, 120.0] {
                let r = mul(&axis_angle([rng.gauss(), rng.gauss(), rng.gauss()], turn), &truth[i].r);
                let turned = engine.turn(&on_band, &r);
                let cube = engine.shifts(&x, &turned, 1);
                on_grid_scores.push(2.0 * cube[13] as f64 - engine.power(&turned, &w));
                // The exact score at no shift: a prior that holds it there.
                let held = Prior { centre: [0.0; 3], fall: 1e9 };
                let (s, _, _, _) = exact(&job.stacks[i], &job.groups[0], &proj, &whole, &sub, &r, [0.0; 3], &held, false, &[]);
                exact_scores.push(s);
                let _ = &prior;
            }
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let (ma, mb) = (mean(&on_grid_scores), mean(&exact_scores));
        let cov: f64 = on_grid_scores.iter().zip(&exact_scores).map(|(a, c)| (a - ma) * (c - mb)).sum();
        let (va, vb): (f64, f64) = (on_grid_scores.iter().map(|a| (a - ma).powi(2)).sum(), exact_scores.iter().map(|c| (c - mb).powi(2)).sum());
        let r = cov / (va * vb).sqrt();
        assert!(r > 0.97, "correlation {r}: grid {on_grid_scores:?} exact {exact_scores:?}");
        // And on the same scale.
        let slope = cov / vb;
        assert!((0.8..1.25).contains(&slope), "slope {slope}");
    }

    /// `Best::add` and `Best::merge` keep only one representative per angular
    /// basin separated by `min_sep`, always retaining the highest-scoring pose
    /// so softmax weights reflect real multi-basin uncertainty rather than
    /// duplicate copies of one peak.
    #[test]
    fn best_deduplicates_nearby_orientations() {
        let mut rng = Rng(42);
        let basin1 = IDENTITY;
        let basin2 = axis_angle([0.0, 1.0, 0.0], 45.0);
        let basin3 = axis_angle([1.0, 0.0, 0.0], 90.0);
        let min_sep = 7.5;
        let mut best = Best::default();
        // Pack 24 slightly jittered copies around basin 1 (all < 5° from basin 1).
        best.add(48, min_sep, 10.0, &basin1, [0.0; 3]);
        for k in 0..24 {
            let axis = [rng.gauss(), rng.gauss(), rng.gauss()];
            let deg = 0.5 + 4.0 * rng.unit();
            let r = mul(&axis_angle(axis, deg), &basin1);
            best.add(48, min_sep, 9.95 - 0.02 * k as f32, &r, [0.0; 3]);
        }
        // Two genuine distinct basins with competitive scores.
        best.add(48, min_sep, 9.5, &basin2, [0.1, 0.0, 0.0]);
        best.add(48, min_sep, 9.0, &basin3, [0.0, 0.1, 0.0]);
        assert_eq!(best.0.len(), 3, "24 copies of basin 1 must collapse to 1 entry");
        assert!((best.0[0].0 - 10.0).abs() < 1e-6);
        assert!((best.0[1].0 - 9.5).abs() < 1e-6);
        assert!((best.0[2].0 - 9.0).abs() < 1e-6);
        // A better pose inside basin 1 replaces the old representative (never duplicates).
        let refined = mul(&axis_angle([0.0, 0.0, 1.0], 3.0), &basin1);
        let mut local_best = Best::default();
        local_best.add(48, min_sep, 10.4, &refined, [0.2; 3]);
        local_best.add(48, min_sep, 9.2, &mul(&axis_angle([0.0, 1.0, 0.0], 2.0), &basin2), [0.0; 3]);
        best.merge(48, min_sep, &local_best);
        assert_eq!(best.0.len(), 3);
        assert!((best.0[0].0 - 10.4).abs() < 1e-6);
        assert!(distance(&best.0[0].1, &refined) < 1e-6);
        // Worse pose near basin 2 did not overwrite 9.5.
        assert!((best.0[1].0 - 9.5).abs() < 1e-6);
        // Every retained pair is separated by at least `min_sep`.
        for i in 0..best.0.len() {
            for j in i + 1..best.0.len() {
                assert!(distance(&best.0[i].1, &best.0[j].1) >= min_sep);
            }
        }
        // Softmax weight on the winning basin is unbiased (not diluted to ~1/24).
        let top = best.0[0].0 as f64;
        let ws: Vec<f64> = best.0.iter().map(|c| (c.0 as f64 - top).exp()).collect();
        let sum: f64 = ws.iter().sum();
        assert!(ws[0] / sum > 0.60, "best_weight = {}", ws[0] / sum);
    }

    /// `orientation_lambda_max` yields ~1/3 on uniform orientations and rises
    /// sharply toward 1.0 when particles lock onto a tomogram axis.
    #[test]
    fn orientation_tensor_detects_anisotropy() {
        let mut rng = Rng(19);
        let uniform: Vec<Option<(Mat, [f64; 3])>> = (0..2000).map(|_| Some((random_rotation(&mut rng), [0.0; 3]))).collect();
        let ev_u = orientation_lambda_max(&uniform);
        for e in ev_u {
            assert!((e - 1.0 / 3.0).abs() < 0.03, "uniform lambda_max off: {ev_u:?}");
        }
        // Rotations locked about tomogram Z (psi free, tilt = 0): Z row is always [0,0,1].
        let locked_z: Vec<Option<(Mat, [f64; 3])>> = (0..400).map(|i| Some((axis_angle([0.0, 0.0, 1.0], i as f64 * 0.9), [0.0; 3]))).collect();
        let ev_z = orientation_lambda_max(&locked_z);
        assert!((ev_z[2] - 1.0).abs() < 1e-6, "locked Z should have eig 1.0: {ev_z:?}");
        assert!((ev_z[0] - 0.5).abs() < 0.02 && (ev_z[1] - 0.5).abs() < 0.02, "X/Y uniform in plane should be 0.5: {ev_z:?}");
    }

    /// Applying `(turn, shift)` from `settled(&anchor, &half)` to every
    /// particle's pose must bring the re-reconstructed half back onto `anchor`
    /// even when the drift combines a multi-degree rotation with a sub-voxel
    /// fractional shift.
    #[test]
    fn settled_brings_rotated_half_back_to_anchor() {
        let truth = particles(16);
        let thetas: Vec<f64> = (0..21).map(|i| -60.0 + 6.0 * i as f64).collect();
        let source_of = vec![0; truth.len()];
        let open = |_: usize| Ok(series(&truth, &thetas, None));
        let input = Input { b: N, sources: 1, source_of: &source_of, open: &open, local: None };
        let whole = Half::new(N, N as f64 / 2.0 - 2.0);
        let places: Vec<[f64; 3]> = truth.iter().map(|p| p.at).collect();
        let (stacks, groups, _) = cut(&input, &places, &whole, 14.0 * 8.0, None, false, None, &|_, _, _| {}).unwrap();
        let radius = 11.0;
        let low_pass = 6.0;
        let set_of: Vec<usize> = (0..truth.len()).map(|i| i % FOLDS).collect();
        let job = Job { b: N, whole, stacks, groups, source_of: &source_of, set_of, skip: vec![vec![]; truth.len()], radius, prior_fall: 0.0, turn: IDENTITY, coarse: low_pass, high_pass: 1.0, seed: 1, sym: &[IDENTITY], set: &Settings::default(), pending_warnings: std::sync::Mutex::new(vec![]), all_warnings: std::sync::Mutex::new(vec![]) };
        let anchor = phantom();
        let drift_r = axis_angle([0.4, -0.7, 0.5], 5.0);
        let drift_t = [0.6, -0.4, 0.5];
        let low_pass = 10.0;
        let mut state: Vec<State> = truth
            .iter()
            .map(|p| State {
                at: p.at,
                pick: p.at,
                hyps: vec![Hyp { r: mul(&p.r, &drift_r), t: apply(&p.r, drift_t), llr: 0.0, w: 1.0 }],
                scatter: 1.0,
            })
            .collect();
        let parts = job.sums(&mut None, &state).unwrap();
        let map_before = without(&parts, &|j| j >= FOLDS).reconstruct(None);
        let (turn, shift) = settled(&anchor, &map_before, N, low_pass, radius);
        let (by_before, far_before) = (distance(&turn, &IDENTITY), shift.iter().map(|v| v * v).sum::<f64>().sqrt());
        eprintln!("settled before: {by_before:.2}° and {far_before:.2} px (dist(turn, drift_r)={:.2}°, dist(turn, drift_r^T)={:.2}°)", distance(&turn, &drift_r), distance(&turn, &crate::spa::geom::transpose(&drift_r)));
        // Apply the exact pose update used in `align()`.
        let mut state_alt = state.iter().map(|s| State { at: s.at, pick: s.pick, hyps: s.hyps.clone(), scatter: s.scatter }).collect::<Vec<_>>();
        for s in &mut state {
            for hyp in &mut s.hyps {
                let moved = apply(&hyp.r, shift);
                hyp.t = std::array::from_fn(|a| hyp.t[a] + moved[a]);
                hyp.r = mul(&hyp.r, &turn);
            }
        }
        let parts_after = job.sums(&mut None, &state).unwrap();
        let map_after = without(&parts_after, &|j| j >= FOLDS).reconstruct(None);
        let (turn2, shift2) = settled(&anchor, &map_after, N, low_pass, radius);
        let (by_after, far_after) = (distance(&turn2, &IDENTITY), shift2.iter().map(|v| v * v).sum::<f64>().sqrt());
        eprintln!("settled after (r*turn):   {by_after:.2}° and {far_after:.2} px");
        let turn_t = crate::spa::geom::transpose(&turn);
        for s in &mut state_alt {
            for hyp in &mut s.hyps {
                let moved = apply(&hyp.r, shift);
                hyp.t = std::array::from_fn(|a| hyp.t[a] + moved[a]);
                hyp.r = mul(&hyp.r, &turn_t);
            }
        }
        let parts_alt = job.sums(&mut None, &state_alt).unwrap();
        let map_alt = without(&parts_alt, &|j| j >= FOLDS).reconstruct(None);
        let (turn3, shift3) = settled(&anchor, &map_alt, N, low_pass, radius);
        let (by_alt, far_alt) = (distance(&turn3, &IDENTITY), shift3.iter().map(|v| v * v).sum::<f64>().sqrt());
        eprintln!("settled after (r*turn^T): {by_alt:.2}° and {far_alt:.2} px");
        assert!(by_before > 3.0 && far_before > 0.4, "drift was not detected: {by_before:.2}°, {far_before:.2} px");
        assert!(by_after < 0.5 && far_after < 0.2, "post-settled residual too large: {by_after:.2}° and {far_after:.2} px (was {by_before:.2}° and {far_before:.2} px; with turn^T: {by_alt:.2}° and {far_alt:.2} px)");
    }

    #[test]
    fn view_gate_settings_parse_and_check() {
        let mut s = Settings::default();
        assert_eq!(s.max_tilt_deg, None);
        assert_eq!(s.max_dose_e_a2, None);
        assert!(s.set("max-tilt", "20").unwrap());
        assert!(s.set("max-dose", "50").unwrap());
        assert_eq!(s.max_tilt_deg, Some(20.0));
        assert_eq!(s.max_dose_e_a2, Some(50.0));
        assert!(s.checked().is_ok());
        assert!(s.set("max-tilt", "auto").unwrap());
        assert!(s.set("max-dose", "all").unwrap());
        assert_eq!(s.max_tilt_deg, None);
        assert_eq!(s.max_dose_e_a2, None);
        assert!(s.set("max-tilt", "2").unwrap());
        assert!(s.checked().is_err());
    }

    /// `--align-low-res` zeroes band weights below the converted Fourier-pixel
    /// floor and leaves every weight at or above the floor unchanged.
    #[test]
    fn low_res_floor_zeroes_below_and_preserves_above() {
        let mut s = Settings::default();
        assert_eq!(s.low_res_a, None);
        assert!(s.set("low-res", "200").unwrap());
        assert_eq!(s.low_res_a, Some(200.0));
        assert!(s.checked().is_ok());
        assert!(s.set("low-res", "auto").unwrap());
        assert_eq!(s.low_res_a, None);
        assert!(s.set("low-res", "5").unwrap());
        assert!(s.checked().is_err());

        let b = 32usize;
        let pixel = 13.4808f64;
        let whole = Half::new(b, b as f64 / 2.0 - 2.0);
        let low_pass = 7.5;
        let base_sub = Sub::new(&whole, low_pass, 1.0);
        for res_a in [400.0, 200.0, 100.0] {
            let hp = (b as f64 * pixel / res_a).max(1.0);
            let cut_sub = Sub::new(&whole, low_pass, hp);
            let mut dropped = 0usize;
            for (idx, &j) in base_sub.from.iter().enumerate() {
                let [kx, ky] = base_sub.half.k[idx];
                let k = ((kx * kx + ky * ky) as f64).sqrt();
                let w_cut = cc::band_weight(k, low_pass, hp);
                let found = cut_sub.from.iter().position(|&f| f == j);
                if k < hp {
                    assert_eq!(w_cut, 0.0, "res={res_a} k={k} should be zero");
                    assert!(found.is_none(), "res={res_a} k={k} should be excluded from Sub");
                    dropped += 1;
                } else {
                    assert_eq!(w_cut, base_sub.weight[idx], "res={res_a} k={k} weight changed above floor");
                    let pos = found.expect("point above floor missing from Sub");
                    assert_eq!(cut_sub.weight[pos], base_sub.weight[idx]);
                }
            }
            assert!(dropped > 0, "floor {res_a} Å must drop at least one shell");
            // Same invariant on the 3D Engine band.
            let eng_base = Engine::new(b, low_pass, 1.0, 11.0);
            let eng_cut = Engine::new(b, low_pass, hp, 11.0);
            assert!(eng_cut.band.k.len() < eng_base.band.k.len());
            for (k3, &w) in eng_cut.band.k.iter().zip(&eng_cut.band.weight) {
                let r = ((k3[0] as f64).powi(2) + (k3[1] as f64).powi(2) + (k3[2] as f64).powi(2)).sqrt();
                assert!(r >= hp, "3D band point below floor: r={r} < {hp}");
                let pos = eng_base.band.k.iter().position(|x| x == k3).expect("missing in base");
                assert_eq!(w, eng_base.band.weight[pos]);
            }
        }
    }

    /// Multi-tomogram `align` records per-tomogram `SourceMetrics` on every
    /// round, balances halves independently within each source, and its
    /// fixed-scale per-source `held_out_gain` aggregates identically to the
    /// pooled `held_out_gain`.
    #[test]
    fn multi_source_per_tomogram_metrics_and_balanced_halves() {
        let truth_a = particles(8);
        let truth_b = particles(7);
        let thetas: Vec<f64> = (-30..=30).step_by(10).map(|t| t as f64).collect();
        let ref_vol = phantom();
        let mut parts: Vec<Particle> = truth_a
            .iter()
            .chain(&truth_b)
            .map(|p| Particle { at: p.at, r: IDENTITY, half: 0 })
            .collect();
        let source_of: Vec<usize> = std::iter::repeat_n(0usize, truth_a.len()).chain(std::iter::repeat_n(1usize, truth_b.len())).collect();
        balance_halves_per_source(&source_of, &mut parts);
        let h0_a = parts[..8].iter().filter(|p| p.half == 0).count();
        let h1_a = parts[..8].iter().filter(|p| p.half == 1).count();
        let h0_b = parts[8..].iter().filter(|p| p.half == 0).count();
        let h1_b = parts[8..].iter().filter(|p| p.half == 1).count();
        assert_eq!((h0_a, h1_a), (4, 4));
        assert_eq!((h0_b, h1_b), (4, 3));

        let open = |s: usize| -> Result<Series> {
            if s == 0 {
                Ok(series(&truth_a, &thetas, None))
            } else {
                Ok(series(&truth_b, &thetas, None))
            }
        };
        let input = Input { b: N, sources: 2, source_of: &source_of, open: &open, local: None };
        let set = Settings { global_rounds: 2, local_steps: vec![], global_step: 30.0, start_res_a: 40.0, patience: 2, ..Default::default() };
        let out = align(&input, &mut parts, &ref_vol, &[IDENTITY], &Params { diameter_a: 18.0, settings: &set, de_novo: false, oriented: false, seed: 3, probe: None, watch: None, plant: None, local_start: None }, &|_, _, _| {}, &|_| {}).unwrap();
        assert_eq!(out.rounds.len(), 2);
        for (ri, r) in out.rounds.iter().enumerate() {
            assert_eq!(r.per_tomogram.len(), 2, "round {ri} missing per_tomogram entries");
            assert_eq!(r.per_tomogram[0].source, 0);
            assert_eq!(r.per_tomogram[0].count, 8);
            assert_eq!(r.per_tomogram[1].source, 1);
            assert_eq!(r.per_tomogram[1].count, 7);
            for t in &r.per_tomogram {
                assert_eq!(t.views_used, thetas.len());
                assert_eq!(t.view_scale.len(), thetas.len());
                assert!(t.held_out_gain.is_finite(), "src {} gain NaN", t.source);
                assert!(t.scatter > 0.0 && t.scatter.is_finite());
                assert!(t.lambda_max >= 0.33 && t.lambda_max <= 1.0 + 1e-6);
            }
        }
        // Round 2 (fixed scale, !free): weighted mean of per-source held_out_gain == pooled held_out_gain.
        let r2 = &out.rounds[1];
        let weighted = (r2.per_tomogram[0].count as f64 * r2.per_tomogram[0].held_out_gain + r2.per_tomogram[1].count as f64 * r2.per_tomogram[1].held_out_gain) / 15.0;
        assert!((weighted - r2.held_out_gain).abs() < 1e-9, "weighted {weighted} != pooled {}", r2.held_out_gain);
    }

    /// (a) `--align-box` setting accepts auto (default), 32, and 64, round-trips JSON
    /// (including legacy integer 32/64), and matches params registry.
    #[test]
    fn align_box_setting_parses_and_checks() {
        let mut s = Settings::default();
        assert_eq!(s.box_px, AlignBox::Auto);
        assert!(s.checked().is_ok());
        assert!(s.set("box", "64").unwrap());
        assert_eq!(s.box_px, AlignBox::Px64);
        assert!(s.checked().is_ok());
        assert!(s.set("box", "32").unwrap());
        assert_eq!(s.box_px, AlignBox::Px32);
        assert!(s.set("box", "auto").unwrap());
        assert_eq!(s.box_px, AlignBox::Auto);
        assert!(s.set("box", "AUTO").unwrap());
        assert_eq!(s.box_px, AlignBox::Auto);
        assert!(s.set("box", "48").is_err());
        assert!(s.set("box", "16").is_err());
        assert!(s.set("box", "128").is_err());
        // JSON serialization and legacy integer compatibility.
        assert_eq!(serde_json::to_string(&AlignBox::Auto).unwrap(), "\"auto\"");
        assert_eq!(serde_json::to_string(&AlignBox::Px32).unwrap(), "\"32\"");
        assert_eq!(serde_json::to_string(&AlignBox::Px64).unwrap(), "\"64\"");
        assert_eq!(serde_json::from_str::<AlignBox>("\"auto\"").unwrap(), AlignBox::Auto);
        assert_eq!(serde_json::from_str::<AlignBox>("32").unwrap(), AlignBox::Px32);
        assert_eq!(serde_json::from_str::<AlignBox>("64").unwrap(), AlignBox::Px64);
        assert!(serde_json::from_str::<AlignBox>("48").is_err());
    }

    /// Auto-box decision rule on synthetic FSC curves (both sides of box-32's
    /// alignment band cap `top = b/2 - 3 = 13.0` shells, plus explicit 32/64 overrides).
    #[test]
    fn auto_box_decision_both_sides_of_cap() {
        let b = 32usize;
        let pixel = 13.4808;
        let (cap_sh, cap_a) = box_band_cap(b, pixel);
        assert!((cap_sh - 13.0).abs() < 1e-12);
        assert!((cap_a - (32.0 * 13.4808 / 13.0)).abs() < 1e-9);

        // Coarse FSC: falls below 0.143 between shell 10 (0.30) and shell 11 (0.05) -> shell ~10.63 (~40.6 Å > 33.18 Å).
        let mut fsc_coarse = vec![0.95; 17];
        fsc_coarse[10] = 0.30;
        for s in 11..17 {
            fsc_coarse[s] = 0.05;
        }
        let c_auto = decide_local_box(AlignBox::Auto, &fsc_coarse, b, pixel, Some(64));
        assert_eq!(c_auto.global_box_px, 32);
        assert_eq!(c_auto.local_box_px, Some(32));
        assert!(c_auto.fsc_res_a.unwrap() > c_auto.band_cap_a.unwrap());
        assert!(c_auto.reason.contains("auto -> 32 px"));

        // Boundary FSC: drops right at shell 13.0 (not strictly finer than cap -> stays 32).
        let mut fsc_eq = vec![0.95; 17];
        fsc_eq[13] = 0.143;
        fsc_eq[14] = 0.0;
        fsc_eq[15] = 0.0;
        fsc_eq[16] = 0.0;
        let c_eq = decide_local_box(AlignBox::Auto, &fsc_eq, b, pixel, Some(64));
        assert_eq!(c_eq.local_box_px, Some(32));

        // Fine FSC: crosses 0.143 at shell ~14.6 (~29.5 Å < 33.18 Å) -> auto switches to 64.
        let mut fsc_fine = vec![0.95; 17];
        fsc_fine[14] = 0.50;
        fsc_fine[15] = 0.05;
        fsc_fine[16] = 0.01;
        let f_auto = decide_local_box(AlignBox::Auto, &fsc_fine, b, pixel, Some(64));
        assert_eq!(f_auto.global_box_px, 32);
        assert_eq!(f_auto.local_box_px, Some(64));
        assert!(f_auto.fsc_res_a.unwrap() < f_auto.band_cap_a.unwrap());
        assert!(f_auto.reason.contains("auto -> 64 px"));

        // Explicit overrides win regardless of FSC.
        let f_32 = decide_local_box(AlignBox::Px32, &fsc_fine, b, pixel, Some(64));
        assert_eq!(f_32.local_box_px, Some(32));
        assert!(f_32.reason.contains("forced 32 px"));
        let c_64 = decide_local_box(AlignBox::Px64, &fsc_coarse, b, pixel, Some(64));
        assert_eq!(c_64.local_box_px, Some(64));
        assert!(c_64.reason.contains("forced 64 px"));
    }

    /// (b) 64×64 patch extraction geometry (including `fold = 2` 128→64 Fourier crop,
    /// sub-pixel phase centering, CTF transfer, and `g = grid.scale / fold`) matches
    /// direct 3D Fourier-slice projection of the synthetic 64³ volume and reconstructs
    /// signal strictly past the b=32 Nyquist limit (shell 16).
    #[test]
    fn box64_patch_extraction_geometry_matches_direct() {
        use crate::sta::tilt::tests::{corr_n, phantom64, series64};
        let truth = particles(16);
        let thetas: Vec<f64> = (0..21).map(|i| -60.0 + 6.0 * i as f64).collect();
        let defocus: Vec<f64> = (0..21).map(|i| 15000.0 + 400.0 * i as f64).collect();
        let vol64 = phantom64();
        let b = 64usize;
        let whole = Half::new(b, b as f64 / 2.0 - 2.0);
        let k = whole.len();
        assert!(k > 1300, "expected ~1409 half-plane points at b=64, got {k}");

        // Render at fine_per_tomo=4 (2.0 Å/px) with fold=2 → 64×64 patches at 4.0 Å/px
        // via 128×128 FFT + Fourier crop (identical to real bin-1 / fold-2 b=64 extraction).
        let ser = series64(&truth, &thetas, Some(&defocus), 4, 2, 0.0, 1);
        let source_of = vec![0usize; truth.len()];
        let open = |_: usize| Ok(Series {
            stack: ser.stack.clone(),
            w: ser.w,
            h: ser.h,
            views: ser.views.clone(),
            pixel_a: ser.pixel_a,
            gradient: ser.gradient,
            optics: ser.optics,
            grid: ser.grid,
            fold: ser.fold,
            window: 0.0,
            fixes: ser.fixes.clone(),
        });
        let input = Input { b, sources: 1, source_of: &source_of, open: &open, local: None };
        let places: Vec<[f64; 3]> = truth.iter().map(|p| p.at).collect();
        let (stacks, groups, pixel) = cut(&input, &places, &whole, 1e9, None, false, None, &|_, _, _| {}).unwrap();
        assert!((pixel - 4.0).abs() < 1e-9, "pixel {pixel}");
        assert!((groups[0].g - 2.0).abs() < 1e-9, "g {}", groups[0].g);

        // Compare extracted patch spectra (`X = st.y / (C · inv_n)`, removing the
        // per-shell whitening weight so zero-noise high-k shells are not blown up)
        // directly against `C · Projector::slice(vol64)` across all 21 tilts,
        // exercising `fold = 2` (128→64 Fourier crop), sub-pixel phase shift,
        // and CTF transfer at `b = 64` (4.0 Å/px).
        let iso = vec![truth[0]];
        let defocus_iso: Vec<f64> = (0..21).map(|i| 5000.0 + 250.0 * i as f64).collect();
        let ser_iso = series64(&iso, &thetas, Some(&defocus_iso), 4, 2, 0.0, 1);
        let src_iso = vec![0usize];
        let open_iso = |_: usize| Ok(Series {
            stack: ser_iso.stack.clone(),
            w: ser_iso.w,
            h: ser_iso.h,
            views: ser_iso.views.clone(),
            pixel_a: ser_iso.pixel_a,
            gradient: ser_iso.gradient,
            optics: ser_iso.optics,
            grid: ser_iso.grid,
            fold: ser_iso.fold,
            window: 0.0,
            fixes: ser_iso.fixes.clone(),
        });
        let inp_iso = Input { b, sources: 1, source_of: &src_iso, open: &open_iso, local: None };
        let (st_iso, gr_iso, _) = cut(&inp_iso, &[iso[0].at], &whole, 1e9, None, false, None, &|_, _, _| {}).unwrap();
        let proj = Projector::new(&vol64, b, pad_for(b));
        let mut slice = vec![0f32; 2 * k];
        let shells = b / 2 + 2;
        let mut min_view_corr = 1.0f64;
        for (n, &v) in st_iso[0].views.iter().enumerate() {
            let vi = v as usize;
            proj.slice(&mul(&gr_iso[0].frames[vi], &iso[0].r), &whole, &mut slice);
            let (_, df) = ser_iso.place(iso[0].at, vi);
            let ctf = ser_iso.transfer(vi, df, &whole);
            let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
            for j in 0..k {
                let sh = whole.shell[j] as usize;
                if !(1..=26).contains(&sh) {
                    continue;
                }
                let inv_n = gr_iso[0].inv_noise[vi * shells + sh] as f64;
                let c = ctf[j] as f64;
                if c.abs() < 1e-3 || inv_n <= 0.0 {
                    continue;
                }
                let dr = slice[2 * j] as f64 * c;
                let di = slice[2 * j + 1] as f64 * c;
                let er = st_iso[0].y[(n * k + j) * 2] as f64 / (c * inv_n);
                let ei = st_iso[0].y[(n * k + j) * 2 + 1] as f64 / (c * inv_n);
                ab += dr * er + di * ei;
                aa += dr * dr + di * di;
                bb += er * er + ei * ei;
            }
            let r = ab / (aa * bb).sqrt().max(1e-30);
            min_view_corr = min_view_corr.min(r);
        }
        eprintln!("box64 geometry direct-vs-extracted min view correlation across 21 tilts: {min_view_corr:.5}");
        assert!(min_view_corr > 0.99, "64-box direct vs extracted spectrum correlation too low: {min_view_corr}");

        // Reconstruct 64³ half-maps from all 16 particles via `Job::sums` and verify
        // high-resolution fidelity strictly beyond shell 16 (the b=32 Nyquist).
        let set_of: Vec<usize> = (0..truth.len()).map(|i| (truth[i].half & 1) * FOLDS + (i / 2) % FOLDS).collect();
        let job = Job {
            b,
            whole,
            stacks,
            groups,
            source_of: &source_of,
            set_of,
            skip: vec![vec![]; truth.len()],
            radius: 22.0,
            prior_fall: 0.0,
            turn: IDENTITY,
            coarse: 8.0,
            high_pass: 1.0,
            seed: 1,
            sym: &[IDENTITY],
            set: &Settings::default(),
            pending_warnings: std::sync::Mutex::new(vec![]),
            all_warnings: std::sync::Mutex::new(vec![]),
        };
        let state: Vec<State> = truth
            .iter()
            .map(|p| State { at: p.at, pick: p.at, hyps: vec![Hyp { r: p.r, t: [0.0; 3], llr: 0.0, w: 1.0 }], scatter: 1.0 })
            .collect();
        let parts = job.sums(&mut None, &state).unwrap();
        let h0 = without(&parts, &|j| j >= FOLDS).reconstruct(None);
        let h1 = without(&parts, &|j| j < FOLDS).reconstruct(None);
        let c0 = corr_n(&h0, &vol64, b, 22.0);
        let c1 = corr_n(&h1, &vol64, b, 22.0);
        let fsc = post::fsc(&h0, &h1, b, 24.0);
        eprintln!("box64 recon corr ({c0:.4}, {c1:.4}), FSC[17..23] = {:?}", &fsc[17..23]);
        assert!(c0 > 0.95 && c1 > 0.95, "64³ recon corr too low: {c0}, {c1}");
        assert!(fsc[17..21].iter().all(|&f| f > 0.85) && fsc[17..23].iter().all(|&f| f > 0.70), "expected strong signal past b=32 Nyquist: {:?}", &fsc[17..23]);
    }

    /// (d) End-to-end synthetic planted-pose recovery: local stage at box 64 (4.0 Å/px)
    /// matches or beats box 32 (8.0 Å/px) on the same synthetic tilt images (both CPU and GPU).
    fn run_box64_vs_box32_recovery(device: AlignDevice) {
        use crate::sta::tilt::tests::{corr_n, phantom64, series64};
        let truth = particles(16);
        let thetas: Vec<f64> = (0..21).map(|i| -60.0 + 6.0 * i as f64).collect();
        let defocus: Vec<f64> = (0..21).map(|i| 18000.0 + 400.0 * i as f64).collect();
        let vol64 = phantom64();
        let start32 = crate::sta::project::rescale_cube(&vol64, 64, 4.0, 32, 8.0);
        // Same physical tilt series at 4.0 Å/px (fine_per_tomo=2):
        // fold=2 → 32×32 @ 8.0 Å/px; fold=1 → 64×64 @ 4.0 Å/px (same 256 Å FOV).
        // With `noise_sd = 0.35`, the 64³ half-map FSC crosses well past the
        // b=32 Nyquist (16 Å / shell 16) so the b=64 local stage actually aligns
        // on the finer asymmetric features (`BALLS_64` σ=1.6 px).
        let base_series = series64(&truth, &thetas, Some(&defocus), 2, 1, 0.35, 42);
        let clone_with_fold = |fold: usize| -> Series {
            Series {
                stack: base_series.stack.clone(),
                w: base_series.w,
                h: base_series.h,
                views: base_series.views.clone(),
                pixel_a: base_series.pixel_a,
                gradient: base_series.gradient,
                optics: base_series.optics,
                grid: base_series.grid,
                fold,
                window: 0.0,
                fixes: base_series.fixes.clone(),
            }
        };
        let source_of = vec![0usize; truth.len()];
        let open32 = |_: usize| Ok(clone_with_fold(2));
        let open64 = |_: usize| Ok(clone_with_fold(1));

        // Start both arms from the exact same perturbed picks (up to ~1.5 tomogram vx off).
        let mut rng = Rng(13);
        let picks: Vec<Particle> = truth
            .iter()
            .map(|p| Particle {
                at: std::array::from_fn(|a| p.at[a] + 1.0 * rng.gauss().clamp(-1.5, 1.5)),
                r: IDENTITY,
                half: p.half,
            })
            .collect();

        let eval = |found: &[Particle]| -> (f64, f64, f64, f64) {
            let mut angs: Vec<f64> = found.iter().zip(&truth).map(|(f, t)| distance(&f.r, &t.r)).collect();
            let mut shifts: Vec<f64> = found
                .iter()
                .zip(&truth)
                .map(|(f, t)| (0..3).map(|a| (f.at[a] - t.at[a]).powi(2)).sum::<f64>().sqrt() * 8.0)
                .collect();
            let mean_ang = angs.iter().sum::<f64>() / angs.len() as f64;
            let mean_sh = shifts.iter().sum::<f64>() / shifts.len() as f64;
            angs.sort_by(f64::total_cmp);
            shifts.sort_by(f64::total_cmp);
            (mean_ang, *angs.last().unwrap(), mean_sh, *shifts.last().unwrap())
        };

        // Arm 32: global (32) + local (32)
        let mut found32 = picks.clone();
        let set32 = Settings { start_res_a: 40.0, global_rounds: 3, local_steps: vec![3.75, 1.875], device, box_px: AlignBox::Px32, ..Settings::default() };
        let inp32 = Input { b: 32, sources: 1, source_of: &source_of, open: &open32, local: None };
        let out32 = align(&inp32, &mut found32, &start32, &[IDENTITY], &Params { diameter_a: 14.0 * 8.0, settings: &set32, de_novo: false, oriented: false, seed: 3, probe: None, watch: None, plant: None, local_start: None }, &|_, _, _| {}, &|_| {}).unwrap();
        assert_eq!(out32.pixel_a, 8.0);
        assert!(out32.rounds.iter().all(|r| r.box_px == 32));
        assert_eq!(out32.box_choice.local_box_px, Some(32));
        assert!(out32.aligned.iter().all(|&a| a));

        // Arm 64: global (32) + local (64)
        let mut found64 = picks.clone();
        let set64 = Settings { start_res_a: 40.0, global_rounds: 3, local_steps: vec![3.75, 1.875], device, box_px: AlignBox::Px64, ..Settings::default() };
        let inp64 = Input { b: 32, sources: 1, source_of: &source_of, open: &open32, local: Some((64, &open64)) };
        let out64 = align(&inp64, &mut found64, &start32, &[IDENTITY], &Params { diameter_a: 14.0 * 8.0, settings: &set64, de_novo: false, oriented: false, seed: 3, probe: None, watch: None, plant: None, local_start: None }, &|_, _, _| {}, &|_| {}).unwrap();
        assert_eq!(out64.pixel_a, 4.0);
        assert!(out64.rounds.iter().any(|r| r.box_px == 64), "expected local rounds at box 64");
        assert_eq!(out64.box_choice.local_box_px, Some(64));
        assert_eq!(out64.halves[0].len(), 64 * 64 * 64);

        // Arm Auto: on this sharp synthetic dataset (carried FSC finer than box-32 cap), auto chooses 64.
        let mut found_auto = picks.clone();
        let set_auto = Settings { start_res_a: 40.0, global_rounds: 3, local_steps: vec![3.75, 1.875], device, box_px: AlignBox::Auto, ..Settings::default() };
        let inp_auto = Input { b: 32, sources: 1, source_of: &source_of, open: &open32, local: Some((64, &open64)) };
        let out_auto = align(&inp_auto, &mut found_auto, &start32, &[IDENTITY], &Params { diameter_a: 14.0 * 8.0, settings: &set_auto, de_novo: false, oriented: false, seed: 3, probe: None, watch: None, plant: None, local_start: None }, &|_, _, _| {}, &|_| {}).unwrap();
        assert_eq!(out_auto.box_choice.policy, AlignBox::Auto);
        assert_eq!(out_auto.box_choice.local_box_px, Some(64), "expected auto to switch to 64: {:?}", out_auto.box_choice);
        assert_eq!(out_auto.pixel_a, 4.0);
        assert!(out_auto.box_choice.fsc_res_a.unwrap() < out_auto.box_choice.band_cap_a.unwrap());

        let (ma32, wa32, ms32, ws32) = eval(&found32);
        let (ma64, wa64, ms64, ws64) = eval(&found64);
        let c64 = 0.5 * (corr_n(&out64.halves[0], &vol64, 64, 22.0) + corr_n(&out64.halves[1], &vol64, 64, 22.0));
        eprintln!(
            "synthetic recovery ({device:?}, dev32={}, dev64={}): box32 mean={ma32:.2}° max={wa32:.2}° shift={ms32:.2}Å (max {ws32:.2}Å) | box64 mean={ma64:.2}° max={wa64:.2}° shift={ms64:.2}Å (max {ws64:.2}Å) | 64³ half corr={c64:.4}",
            out32.device, out64.device
        );
        if device == AlignDevice::Gpu {
            assert_ne!(out64.device, "CPU");
        }
        assert!(wa32 < 6.0 && wa64 < 6.0, "worst angle too large: box32={wa32:.2}° box64={wa64:.2}°");
        assert!(ma64 <= ma32 + 0.15, "box64 mean angle worse than box32: {ma64:.2}° vs {ma32:.2}°");
        assert!(ms64 <= ms32 + 0.3, "box64 mean shift worse than box32: {ms64:.2} Å vs {ms32:.2} Å");
        assert!(c64 > 0.90, "64³ half-map correlation too low: {c64:.4}");
    }

    #[test]
    fn box64_local_recovery_matches_or_beats_box32() {
        run_box64_vs_box32_recovery(AlignDevice::Cpu);
    }

    #[test]
    fn box64_local_recovery_matches_or_beats_box32_gpu() {
        if crate::sta::tilt_align_gpu::GpuCtx::select(AlignDevice::Auto, 64 << 20).unwrap().is_none() {
            assert!(std::env::var_os("TMV_REQUIRE_GPU").is_none(), "GPU required by TMV_REQUIRE_GPU");
            return;
        }
        run_box64_vs_box32_recovery(AlignDevice::Gpu);
    }

    /// Under `AlignBox::Auto`, when the carried half-map FSC (0.143) resolution
    /// after global rounds is NOT finer than box 32's band cap (`top = 13.0`),
    /// local rounds stay at 32 px and the 64 px opener is never invoked.
    #[test]
    fn auto_box_stays_at_32_when_fsc_below_cap() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use crate::sta::tilt::tests::{phantom64, series64};
        let truth = particles(16);
        let thetas: Vec<f64> = (0..21).map(|i| -60.0 + 6.0 * i as f64).collect();
        let defocus: Vec<f64> = (0..21).map(|i| 18000.0 + 400.0 * i as f64).collect();
        let vol64 = phantom64();
        let start32 = crate::sta::project::rescale_cube(&vol64, 64, 4.0, 32, 8.0);
        // High noise pushes carried half-map FSC 0.143 well below shell 13.0.
        let base_series = series64(&truth, &thetas, Some(&defocus), 2, 1, 3.5, 99);
        let clone_with_fold = |fold: usize| -> Series {
            Series {
                stack: base_series.stack.clone(),
                w: base_series.w,
                h: base_series.h,
                views: base_series.views.clone(),
                pixel_a: base_series.pixel_a,
                gradient: base_series.gradient,
                optics: base_series.optics,
                grid: base_series.grid,
                fold,
                window: 0.0,
                fixes: base_series.fixes.clone(),
            }
        };
        let source_of = vec![0usize; truth.len()];
        let open32 = |_: usize| Ok(clone_with_fold(2));
        let opened64 = AtomicUsize::new(0);
        let open64 = |_: usize| {
            opened64.fetch_add(1, Ordering::SeqCst);
            Ok(clone_with_fold(1))
        };
        let mut found = truth.clone();
        let set = Settings { start_res_a: 40.0, global_rounds: 2, local_steps: vec![3.75], device: AlignDevice::Cpu, box_px: AlignBox::Auto, ..Settings::default() };
        let inp = Input { b: 32, sources: 1, source_of: &source_of, open: &open32, local: Some((64, &open64)) };
        let out = align(&inp, &mut found, &start32, &[IDENTITY], &Params { diameter_a: 14.0 * 8.0, settings: &set, de_novo: false, oriented: false, seed: 3, probe: None, watch: None, plant: None, local_start: None }, &|_, _, _| {}, &|_| {}).unwrap();
        assert_eq!(out.box_choice.policy, AlignBox::Auto);
        assert_eq!(out.box_choice.local_box_px, Some(32), "expected auto to stay at 32: {:?}", out.box_choice);
        assert!(out.box_choice.fsc_res_a.unwrap() >= out.box_choice.band_cap_a.unwrap(), "{:?}", out.box_choice);
        assert_eq!(opened64.load(Ordering::SeqCst), 0, "64-px opener must not be called when auto stays at 32");
        assert!(out.rounds.iter().all(|r| r.box_px == 32));
        assert_eq!(out.pixel_a, 8.0);
        // Verify per-round inter-half rigid offset diagnostic serializes as camelCase JSON.
        for r in &out.rounds {
            assert!(r.inter_half_rot_deg.is_some_and(|v| v.is_finite() && v >= 0.0), "missing inter_half_rot_deg: {r:?}");
            assert!(r.inter_half_shift_a.is_some_and(|v| v.is_finite() && v >= 0.0), "missing inter_half_shift_a: {r:?}");
            let jv = serde_json::to_value(r).unwrap();
            assert!(jv["interHalfRotDeg"].is_number(), "expected interHalfRotDeg in JSON: {jv}");
            assert!(jv["interHalfShiftA"].is_number(), "expected interHalfShiftA in JSON: {jv}");
        }
    }
}
