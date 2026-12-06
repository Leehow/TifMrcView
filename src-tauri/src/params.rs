//! The one table of what `tmv` lets a person or an agent turn, and of the
//! numbers each step reports back (`tmv params`, MCP `tmv_params`).
//!
//! - `PARAMS`: every option of every command: name (the flag without `--`),
//!   the step of the pipeline it affects, type, unit, default (or "auto" with
//!   how the program chooses), allowed range or choices, its effect in one
//!   sentence and who it is for (`Everyone`: shown in `tmv --help`;
//!   `Agent`: only listed by `tmv params`). `tmv --help` is generated from it
//!   for `tmv tomo`; `tmv tomo --step help` lists the rows of each step;
//!   a test checks that every option the parser reads has a row.
//! - `METRICS`: the numbers each step puts in the job record
//!   (`steps[i].metrics`) and the result (`stepMetrics`), with units.
//!
//! A value given is reported back in the result's `settings` (every value
//! used) and `tuned` (the ones given) and is in the job record's `args`.

use anyhow::{bail, Result};
use serde_json::{json, Value};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Audience {
    Everyone,
    Agent,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Int,
    Real,
    /// Two numbers, `a,b`.
    Pair,
    /// `NXxNY:SIZE`.
    Patch,
    /// Whole numbers, comma separated, or `none`.
    List,
    Choice,
    /// `on` / `off`.
    OnOff,
    /// Present or not, no value.
    Flag,
    Path,
    Text,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Int => "int",
            Kind::Real => "real",
            Kind::Pair => "pair",
            Kind::Patch => "patch",
            Kind::List => "list",
            Kind::Choice => "choice",
            Kind::OnOff => "on|off",
            Kind::Flag => "flag",
            Kind::Path => "path",
            Kind::Text => "text",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Param {
    pub command: &'static str,
    pub name: &'static str,
    /// The step of the pipeline it affects: motion, align, ctf, select,
    /// level, reconstruct, n2n, wedge, export, sta, spa, look, jobs, run.
    pub step: &'static str,
    pub kind: Kind,
    /// Example of the value as written on the command line.
    pub value: &'static str,
    pub unit: &'static str,
    /// The value used when none is given; "auto" when the program chooses.
    pub default: &'static str,
    /// How the program chooses when it is "auto" (or what the default means).
    pub auto: &'static str,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub choices: &'static [&'static str],
    pub effect: &'static str,
    pub audience: Audience,
    /// Reported in the result's `settings` (every value used).
    pub settings: bool,
    /// For `tmv tomo --step S --req`: the step and the JSON path of the same setting.
    pub req: Option<(&'static str, &'static str)>,
}

const BASE: Param = Param {
    command: "tomo",
    name: "",
    step: "run",
    kind: Kind::Text,
    value: "",
    unit: "",
    default: "auto",
    auto: "",
    min: None,
    max: None,
    choices: &[],
    effect: "",
    audience: Audience::Agent,
    settings: false,
    req: None,
};

use Audience::{Agent, Everyone};

/// Every option of every command.
pub static PARAMS: &[Param] = &[
    // ---- tmv tomo: for everyone ----
    Param { name: "for", step: "run", kind: Kind::Choice, value: "display|sta|survey", default: "display", choices: &["display", "sta", "survey"], audience: Everyone,
        effect: "What the tomogram is for: display = clearest picture (denoised, missing wedge filled), sta = full detail plus a RELION 5 folder, survey = quick look.", ..BASE },
    Param { name: "steps", step: "run", kind: Kind::List, value: "align,n2n,wedge,flat,binN", default: "all of them", auto: "all steps of the purpose", audience: Everyone,
        effect: "Run only these steps of the window's 3D reconstruction tool: align (fine alignment), n2n (Noise2Noise), wedge (missing wedge), flat (lay the specimen flat), none = fast, bin1..bin16 = the binning.", ..BASE },
    Param { name: "pixel", step: "align", kind: Kind::Real, value: "Å", unit: "Å", min: Some(0.01), max: Some(1000.0), audience: Everyone, settings: false,
        auto: "the pixel size in the file or its .mdoc", effect: "Pixel size of the raw data; needed only when the file does not say it.", ..BASE },
    Param { name: "fresh", step: "align", kind: Kind::Flag, value: "", default: "off", audience: Everyone,
        effect: "Start over: ignore the alignment and CTF fit saved for this series.", ..BASE },
    Param { name: "membranes", step: "run", kind: Kind::Flag, value: "", default: "off", audience: Everyone,
        effect: "End a display tomogram with membrane segmentation (needs the MemBrain-seg model; several times slower than everything else).", ..BASE },
    Param { name: "bin", step: "reconstruct", kind: Kind::Int, value: "N", unit: "stack pixels per voxel", choices: &["1", "2", "4", "8", "16"], audience: Everyone, settings: true,
        auto: "the binning that gives about 9 Å voxels (display), 4.5 Å (sta), 18 Å (survey), within 4.2 million pixels per view",
        effect: "Binning of the tomogram: larger is faster and smoother, smaller keeps detail.", req: Some(("reconstruct", "bin")), ..BASE },
    Param { name: "thickness", step: "reconstruct", kind: Kind::Int, value: "N", unit: "output voxels", min: Some(8.0), max: Some(4096.0), audience: Everyone, settings: true,
        auto: "the specimen's extent found on a quick bin-8 tomogram, plus a margin", effect: "Depth of the tomogram; too thin cuts the specimen, too thick wastes time and memory.", req: Some(("reconstruct", "params.thickness")), ..BASE },
    // ---- tmv tomo: for agents (tuning) ----
    Param { name: "patch", step: "align", kind: Kind::Patch, value: "5x5:400", unit: "columns x rows : px", audience: Agent, settings: true,
        auto: "the layout whose tomogram scores best on held-out views (fine alignment), else the alignment's own", effect: "Patch-tracking layout of the alignment; a given layout is not chosen again by the held-out search.", req: Some(("align", "patch")), ..BASE },
    Param { name: "axis", step: "align", kind: Kind::Real, value: "°", unit: "°", min: Some(-180.0), max: Some(180.0), audience: Agent, settings: true,
        auto: "the acquisition's axis (mdoc) or a sweep of angles", effect: "Starting tilt-axis angle of the alignment search.", req: Some(("align", "axis")), ..BASE },
    Param { name: "exclude", step: "align", kind: Kind::List, value: "0,1,40|none", unit: "sections from 0", audience: Agent, settings: true,
        auto: "views that show nothing usable plus those whose removal improves held-out views", effect: "ALL views left out of alignment and reconstruction; a given list is not chosen again.", req: Some(("align", "excluded")), ..BASE },
    Param { name: "ctf-res", step: "ctf", kind: Kind::Pair, value: "30,5", unit: "Å (low,high)", audience: Agent, settings: true,
        auto: "30 Å and max(2.5 × pixel, 5 Å)", effect: "Resolution range the CTF fit looks at: lowest and highest.", req: Some(("ctf", "params.res_low_a / res_high_a")), ..BASE },
    Param { name: "defocus", step: "ctf", kind: Kind::Pair, value: "5000,80000", unit: "Å (min,max)", default: "5000,80000", audience: Agent, settings: true,
        effect: "Defocus range the CTF fit searches.", req: Some(("ctf", "params.df_min_a / df_max_a")), ..BASE },
    Param { name: "max-astig", step: "ctf", kind: Kind::Real, value: "Å", unit: "Å", default: "2000", min: Some(0.0), max: Some(20000.0), audience: Agent, settings: true,
        effect: "Largest astigmatism (difference of the two defocus values) the CTF fit allows.", req: Some(("ctf", "params.max_astig_a")), ..BASE },
    Param { name: "ctf-tile", step: "ctf", kind: Kind::Int, value: "N", unit: "px", default: "512", min: Some(128.0), max: Some(2048.0), audience: Agent, settings: true,
        effect: "Size of the tiles the power spectrum is averaged from: larger is less noisy, smaller resolves the defocus gradient better.", req: Some(("ctf", "n")), ..BASE },
    Param { name: "phase-flip", step: "reconstruct", kind: Kind::OnOff, value: "on|off", default: "on", choices: &["on", "off"], audience: Agent, settings: true,
        effect: "Flip the phases of the views by their CTF before reconstruction.", req: Some(("reconstruct", "phaseFlip")), ..BASE },
    Param { name: "select-sigma", step: "select", kind: Kind::Real, value: "x", unit: "standard errors", default: "2", min: Some(0.5), max: Some(10.0), audience: Agent, settings: true,
        effect: "How many standard errors a candidate must beat the current choice by on held-out views to be kept (higher: fewer changes).", ..BASE },
    Param { name: "select-candidates", step: "select", kind: Kind::Int, value: "N", unit: "views", default: "6", min: Some(0.0), max: Some(20.0), audience: Agent, settings: true,
        effect: "Most views (worst residual first) tried for leaving out.", ..BASE },
    Param { name: "select-bin", step: "select", kind: Kind::Int, value: "N", unit: "stack pixels per voxel", default: "8", choices: &["4", "8", "16"], audience: Agent, settings: true,
        effect: "Binning of the quick tomograms the held-out score is taken on (smaller: slower, finer).", ..BASE },
    Param { name: "select-held", step: "select", kind: Kind::Int, value: "N", unit: "views", default: "6", min: Some(2.0), max: Some(20.0), audience: Agent, settings: true,
        effect: "Number of views held out of the reconstruction and used to score it.", ..BASE },
    Param { name: "z-offset", step: "level", kind: Kind::Real, value: "N", unit: "output voxels", audience: Agent, settings: true,
        auto: "centres the specimen found on the quick tomogram", effect: "Depth offset of the tomogram's centre.", req: Some(("reconstruct", "params.zOffset")), ..BASE },
    Param { name: "method", step: "reconstruct", kind: Kind::Choice, value: "sart|sirt|wbp", default: "sart", choices: &["sart", "sirt", "wbp"], audience: Agent, settings: true,
        effect: "Reconstruction method: sart and sirt are iterative (smoother), wbp is one filtered back projection.", req: Some(("reconstruct", "params.method")), ..BASE },
    Param { name: "iterations", step: "reconstruct", kind: Kind::Int, value: "N", unit: "rounds", default: "3", min: Some(1.0), max: Some(200.0), audience: Agent, settings: true,
        effect: "Rounds of sart or sirt (ignored by wbp).", req: Some(("reconstruct", "params.iterations")), ..BASE },
    Param { name: "lambda", step: "reconstruct", kind: Kind::Real, value: "x", unit: "relaxation", default: "0.5", min: Some(0.0001), max: Some(2.0), audience: Agent, settings: true,
        effect: "Step size of sart and sirt: larger converges faster but amplifies noise.", req: Some(("reconstruct", "params.lambda")), ..BASE },
    Param { name: "n2n-steps", step: "n2n", kind: Kind::Int, value: "N", unit: "training steps", default: "1000", min: Some(10.0), max: Some(100000.0), audience: Agent, settings: true,
        effect: "Training steps of Noise2Noise: more removes more noise, until it starts to smooth detail.", req: Some(("denoise", "steps")), ..BASE },
    Param { name: "step", step: "run", kind: Kind::Choice, value: "NAME", default: "none", choices: &["help", "report", "align", "ctf", "reconstruct", "denoise", "wedge", "export", "pick", "take"], audience: Agent,
        effect: "Run just one step as the window's advanced step tools do (one stack); report runs nothing; help lists every step's settings.", ..BASE },
    Param { name: "req", step: "run", kind: Kind::Text, value: "JSON", default: "none", audience: Agent, effect: "Settings of --step, merged onto its starting values (see tmv tomo STACK --step help).", ..BASE },
    Param { name: "req-file", step: "run", kind: Kind::Path, value: "file.json", default: "none", audience: Agent, effect: "Like --req, read from a file.", ..BASE },
    // ---- settings that only the step tools take (--req) ----
    Param { name: "align.sweep", step: "align", kind: Kind::OnOff, default: "on", audience: Agent, effect: "Search the tilt-axis angle around the start value.", req: Some(("align", "sweep")), ..BASE },
    Param { name: "align.bin", step: "align", kind: Kind::Int, unit: "stack pixels per voxel", default: "0", auto: "0 = chosen from the view size", audience: Agent, effect: "Binning of the views the tracking is done on.", req: Some(("align", "bin")), ..BASE },
    Param { name: "align.groups", step: "align", kind: Kind::Text, default: "none", audience: Agent, effect: "Groups of views solved with their own parameters.", req: Some(("align", "groups")), ..BASE },
    Param { name: "reconstruct.halves", step: "reconstruct", kind: Kind::OnOff, default: "on when motion correction made even/odd halves", audience: Agent, effect: "Also reconstruct the even and odd halves (for Noise2Noise and the wedge step).", req: Some(("reconstruct", "halves")), ..BASE },
    Param { name: "reconstruct.ctf3d", step: "reconstruct", kind: Kind::OnOff, default: "off", audience: Agent, effect: "3D CTF correction (wbp only): slabs along depth with the phases flipped for that depth.", req: Some(("reconstruct", "ctf3d")), ..BASE },
    Param { name: "reconstruct.filter", step: "reconstruct", kind: Kind::Choice, default: "ramp", choices: &["ramp", "cosine", "hamming"], audience: Agent, effect: "Roll-off of the ramp filter (wbp).", req: Some(("reconstruct", "params.filter")), ..BASE },
    Param { name: "reconstruct.nonNegative", step: "reconstruct", kind: Kind::OnOff, default: "off", audience: Agent, effect: "Clip negative densities in the iterative methods.", req: Some(("reconstruct", "params.nonNegative")), ..BASE },
    Param { name: "wedge.cfg", step: "wedge", kind: Kind::Text, default: "the settings that did best in the held-out-tilt tests", audience: Agent, effect: "Training settings of the missing-wedge step (see _cfgExample in --step help).", req: Some(("wedge", "cfg")), ..BASE },
    Param { name: "wedge.single", step: "wedge", kind: Kind::OnOff, default: "off", audience: Agent, effect: "Train on the tomogram alone even when it has even/odd halves.", req: Some(("wedge", "single")), ..BASE },
    Param { name: "wedge.budgetS", step: "wedge", kind: Kind::Real, unit: "s", default: "none", audience: Agent, effect: "Give up (the step is skipped) when training looks set to take longer than this.", req: Some(("wedge", "budgetS")), ..BASE },
    Param { name: "export.format", step: "export", kind: Kind::Choice, default: "relion5", choices: &["relion5"], audience: Agent, effect: "Format of the export for subtomogram averaging.", req: Some(("export", "format")), ..BASE },
    Param { name: "export.bin", step: "export", kind: Kind::Int, unit: "stack pixels per voxel", default: "1", audience: Agent, effect: "Binning of the exported tilt series.", req: Some(("export", "bin")), ..BASE },
    // ---- other commands (all for everyone) ----
    Param { command: "sta", name: "pick", step: "sta", kind: Kind::Int, value: "N", audience: Everyone, effect: "Average the card N the user chose.", ..BASE },
    Param { command: "sta", name: "points", step: "sta", kind: Kind::Path, value: "marks.json", audience: Everyone, effect: "Average what the user marked (point marks of the workspace's marks file).", ..BASE },
    Param { command: "sta", name: "marks", step: "sta", kind: Kind::Path, value: "marks.json", audience: Everyone, effect: "Average every kind of mark: points, lines, surfaces, spheres, painted membranes, circled examples.", ..BASE },
    Param { command: "sta", name: "size", step: "sta", kind: Kind::Choice, value: "small|medium|large", choices: &["small", "medium", "large"], audience: Everyone, effect: "Particle size of lines, surfaces and membranes.", ..BASE },
    Param { command: "sta", name: "template", step: "sta", kind: Kind::Path, value: "map.mrc", audience: Everyone, effect: "A density map the user has is the template: everything like it is found and averaged.", ..BASE },
    Param { command: "sta", name: "auto", step: "sta", kind: Kind::Flag, default: "off", audience: Everyone, effect: "Unattended batch: try every card as a template and keep the best.", ..BASE },
    Param { command: "sta", name: "kinds", step: "sta", kind: Kind::Flag, default: "off", audience: Everyone, effect: "Sort the particles of a finished average into kinds.", ..BASE },
    Param { command: "sta", name: "keep", step: "sta", kind: Kind::List, value: "1,3", audience: Everyone, effect: "With --kinds: average only these kinds.", ..BASE },
    Param { command: "sta", name: "only", step: "sta", kind: Kind::Flag, default: "off", audience: Everyone, effect: "With circled examples: average just what was circled, searching for nothing.", ..BASE },
    Param { command: "sta", name: "out", step: "sta", kind: Kind::Path, value: "DIR", audience: Everyone, auto: "4_sta/ of the first input's project", effect: "Where the cards and averages go.", ..BASE },
    Param { command: "sta", name: "pixel", step: "sta", kind: Kind::Real, value: "Å", unit: "Å", audience: Everyone, effect: "Pixel size when a file does not say it.", ..BASE },
    Param { command: "sta", name: "start-map", step: "sta", kind: Kind::Path, value: "map.mrc", unit: "", default: "", audience: Everyone, effect: "A map the alignment of given or found places starts from (low-passed to --align-start-res) instead of their own average.", ..BASE },
    Param { command: "sta", name: "align-mask", step: "sta", kind: Kind::Real, value: "Å", unit: "Å", default: "auto", min: Some(20.0), max: Some(5000.0), audience: Agent, settings: true, effect: "Diameter of the disc of each tilt patch that is scored (auto: the particle and two pixels around it). Smaller keeps neighbours out; too small cuts the particle.", ..BASE },
    Param { command: "sta", name: "align-shift-sigma", step: "sta", kind: Kind::Real, value: "Å", unit: "Å", default: "auto", min: Some(1.0), max: Some(500.0), audience: Agent, settings: true, effect: "Deviation of the prior of how far a pick is off its particle at the start (auto: a tenth of the diameter); measured again every round.", ..BASE },
    Param { command: "sta", name: "align-global-step", step: "sta", kind: Kind::Real, value: "°", unit: "°", default: "15", min: Some(3.0), max: Some(60.0), audience: Agent, settings: true, effect: "Step of the search over all orientations. Finer costs time as its cube.", ..BASE },
    Param { command: "sta", name: "align-local-steps", step: "sta", kind: Kind::Text, value: "3.75,1.875", unit: "°", default: "3.75,1.875", audience: Agent, settings: true, effect: "Steps of the search about the poses the particles have, once all orientations have been searched: each for as many rounds as the particles take to settle at it (4 at most). Empty: only the rounds over all orientations.", ..BASE },
    Param { command: "sta", name: "align-global-rounds", step: "sta", kind: Kind::Int, value: "N", unit: "rounds", default: "6", min: Some(1.0), max: Some(40.0), audience: Agent, settings: true, effect: "At most N rounds search all orientations (the grid of --align-global-step, merged with local grids about carried poses from round 2); fewer when the views held out are predicted no better for --align-patience rounds.", ..BASE },
    Param { command: "sta", name: "align-start-res", step: "sta", kind: Kind::Real, value: "Å", unit: "Å", default: "60", min: Some(8.0), max: Some(200.0), audience: Agent, settings: true, effect: "A start map is trusted (low-passed) to this resolution.", ..BASE },
    Param { command: "sta", name: "align-model-res", step: "sta", kind: Kind::Text, value: "80,70,60", unit: "Å", default: "80,80,70,60,55,50", audience: Agent, settings: true, effect: "Without a start map: the resolution of each round of the first model.", ..BASE },
    Param { command: "sta", name: "align-extra-shells", step: "sta", kind: Kind::Real, value: "N", unit: "shells", default: "1", min: Some(0.0), max: Some(10.0), audience: Agent, settings: true, effect: "Shells compared beyond the one where the halves fall below FSC 0.143.", ..BASE },
    Param { command: "sta", name: "align-top", step: "sta", kind: Kind::Int, value: "N", unit: "poses", default: "48", min: Some(1.0), max: Some(500.0), audience: Agent, settings: true, effect: "Candidates of the grid search that are scored exactly on the tilt images.", ..BASE },
    Param { command: "sta", name: "align-mass", step: "sta", kind: Kind::Real, value: "0.999", unit: "", default: "0.999", min: Some(0.5), max: Some(1.0), audience: Agent, settings: true, effect: "Share of the weight of a particle that its kept poses must hold (the fewest that do enter the average).", ..BASE },
    Param { command: "sta", name: "align-keep", step: "sta", kind: Kind::Int, value: "N", unit: "poses", default: "24", min: Some(1.0), max: Some(500.0), audience: Agent, settings: true, effect: "Poses of one particle that enter the average at most.", ..BASE },
    Param { command: "sta", name: "align-patience", step: "sta", kind: Kind::Int, value: "N", unit: "rounds", default: "2", min: Some(1.0), max: Some(40.0), audience: Agent, settings: true, effect: "A stage of the search (all orientations, or one local step) ends when this many rounds in a row have not predicted the views held out better than the best before them.", ..BASE },
    Param { command: "sta", name: "align-held-out", step: "sta", kind: Kind::Real, value: "0.125", unit: "", default: "0.125", min: Some(0.0), max: Some(0.5), audience: Agent, settings: true, effect: "Share of every particle's tilt views that its poses are not found from. How well the reference at the poses found predicts them is what the rounds are judged by and which round is kept (they still enter the averages). 0: none held out, the last round is kept.", ..BASE },
    Param { command: "sta", name: "align-seed", step: "sta", kind: Kind::Int, value: "N", unit: "", default: "1", min: Some(0.0), max: Some(1e9), audience: Agent, settings: true, effect: "Seed of what the alignment draws at random (how the grid of orientations is turned, which views are held out; without a start map, the first orientations). Two runs that differ only in this show what of a result is the search's own.", ..BASE },
    Param { command: "sta", name: "align-max-tilt", step: "sta", kind: Kind::Real, value: "°", unit: "°", default: "auto", auto: "all unexcluded views of the tilt series", min: Some(5.0), max: Some(90.0), audience: Agent, settings: true, effect: "Use only tilt views with |tilt| at most this many degrees for tilt-image alignment and averaging.", ..BASE },
    Param { command: "sta", name: "align-max-dose", step: "sta", kind: Kind::Real, value: "e/Å²", unit: "e/Å²", default: "auto", auto: "all unexcluded views of the tilt series", min: Some(5.0), max: Some(500.0), audience: Agent, settings: true, effect: "Use only tilt views with cumulative mid-exposure dose at most this many e/Å² (when dose is recorded) for tilt-image alignment and averaging.", ..BASE },
    Param { command: "sta", name: "align-low-res", step: "sta", kind: Kind::Real, value: "Å", unit: "Å", default: "auto", auto: "full box (1 Fourier pixel, all non-DC shells)", min: Some(20.0), max: Some(5000.0), audience: Agent, settings: true, effect: "Lowest resolution (largest spatial period) kept in the tilt-image alignment band; coarser shells below this floor are excluded from scoring.", ..BASE },
    Param { command: "sta", name: "align-device", step: "sta", kind: Kind::Choice, value: "auto|cpu|gpu", default: "auto", auto: "use the GPU when available and within the memory budget, else fall back to CPU", choices: &["auto", "cpu", "gpu"], audience: Agent, settings: true, effect: "Compute device for tilt-image alignment: auto uses the GPU when available, cpu forces the CPU reference, gpu requires a GPU.", ..BASE },
    Param { command: "sta", name: "align-box", step: "sta", kind: Kind::Choice, value: "auto|32|64", unit: "px", default: "auto", auto: "32 px for global rounds; switches local rounds to 64 px when the carried half-map FSC 0.143 resolution is finer than box 32's alignment band cap (b·pixel/(b/2−3))", choices: &["auto", "32", "64"], audience: Agent, settings: true, effect: "Tilt patch box size policy for local alignment stages (auto switches to 64 when half-map FSC resolution exceeds box 32's band cap, or force 32 or 64).", ..BASE },
    Param { command: "sta", name: "seeds", step: "sta", kind: Kind::Int, value: "N", unit: "seeds", default: "4", min: Some(1.0), max: Some(32.0), audience: Agent, settings: true, effect: "Number of independent tilt-image alignment seeds combined by <20° clique pose consensus (default 4; 1 runs a single seed identically to single-seed mode).", ..BASE },
    Param { command: "sta", name: "resume", step: "sta", kind: Kind::Flag, default: "off", audience: Agent, settings: true, effect: "Reuse already-saved per-seed checkpoints in the output folder when running multi-seed tilt-image alignment (--seeds N), skipping completed seeds.", ..BASE },
    Param { command: "sta", name: "max-particles", step: "sta", kind: Kind::Int, value: "N", unit: "particles", default: "3000", min: Some(20.0), max: Some(50000.0), audience: Agent, settings: true, effect: "Maximum number of particles kept for alignment and averaging (default 3000; any truncation emits a warning and is recorded in the result).", ..BASE },
    Param { command: "spa", name: "kind", step: "spa", kind: Kind::Int, value: "N[,M]", audience: Everyone, effect: "The particle kind the user chose.", ..BASE },
    Param { command: "spa", name: "symmetry", step: "spa", kind: Kind::Text, value: "C1|D7|…", default: "C1", audience: Everyone, effect: "Point-group symmetry imposed on the reconstruction.", ..BASE },
    Param { command: "spa", name: "pixel", step: "spa", kind: Kind::Real, value: "Å", unit: "Å", audience: Everyone, effect: "Pixel size of the raw data.", ..BASE },
    Param { command: "spa", name: "kv", step: "spa", kind: Kind::Real, value: "kV", unit: "kV", audience: Everyone, effect: "Acceleration voltage.", ..BASE },
    Param { command: "spa", name: "dose", step: "spa", kind: Kind::Real, value: "e/Å²", unit: "e/Å²", audience: Everyone, effect: "Total dose of the movies.", ..BASE },
    Param { command: "spa", name: "gain", step: "spa", kind: Kind::Path, value: "file", audience: Everyone, effect: "Gain reference of the movies.", ..BASE },
    Param { command: "spa", name: "fresh", step: "spa", kind: Kind::Flag, default: "off", audience: Everyone, effect: "Start over.", ..BASE },
    Param { command: "ctf", name: "pixel", step: "ctf", kind: Kind::Real, value: "Å", unit: "Å", audience: Everyone, effect: "Pixel size of the raw data.", ..BASE },
    Param { command: "ctf", name: "kv", step: "ctf", kind: Kind::Real, value: "kV", unit: "kV", audience: Everyone, effect: "Acceleration voltage.", ..BASE },
    Param { command: "ctf", name: "dose", step: "ctf", kind: Kind::Real, value: "e/Å²", unit: "e/Å²", audience: Everyone, effect: "Total dose of the movies.", ..BASE },
    Param { command: "ctf", name: "gain", step: "ctf", kind: Kind::Path, value: "file", audience: Everyone, effect: "Gain reference of the movies.", ..BASE },
    Param { command: "ctf", name: "fresh", step: "ctf", kind: Kind::Flag, default: "off", audience: Everyone, effect: "Start over.", ..BASE },
    Param { command: "membranes", name: "model", step: "run", kind: Kind::Path, value: "membrain.ckpt", audience: Everyone, effect: "MemBrain-seg checkpoint to use (else the one set with tmv setup).", ..BASE },
    Param { command: "look", name: "z", step: "look", kind: Kind::Int, value: "N", unit: "section from 0", auto: "the middle section", audience: Everyone, effect: "The slice to draw.", ..BASE },
    Param { command: "look", name: "region", step: "look", kind: Kind::Text, value: "x,y,w,h", unit: "image px", auto: "the whole slice", audience: Everyone, effect: "Draw just this rectangle, enlarged.", ..BASE },
    Param { command: "look", name: "axis", step: "look", kind: Kind::Choice, value: "xy|xz|yz", default: "xy", choices: &["xy", "xz", "yz"], audience: Everyone, effect: "Which plane: xy = a section (the default), xz or yz = a side view along the depth of a tomogram.", ..BASE },
    Param { command: "look", name: "at", step: "look", kind: Kind::Int, value: "N", unit: "voxel along the fixed axis", auto: "the middle", audience: Everyone, effect: "With --axis xz or yz: which row y or column x to cut (for xy use --z).", ..BASE },
    Param { command: "look", name: "montage", step: "look", kind: Kind::Text, value: "N|10,40,70", audience: Everyone, effect: "Several planes in one picture: N planes spread evenly, or the listed ones; each tile says how to read its coordinates.", ..BASE },
    Param { command: "look", name: "out", step: "look", kind: Kind::Path, value: "file.png", audience: Everyone, auto: "a temporary folder", effect: "Where to write the picture.", ..BASE },
    Param { command: "look", name: "size", step: "look", kind: Kind::Int, value: "px", unit: "px", audience: Everyone, effect: "Size of the picture.", ..BASE },
    Param { command: "labels", name: "marks", step: "labels", kind: Kind::Path, value: "marks.json", audience: Everyone, effect: "The marks to turn into label layers.", ..BASE },
    Param { command: "jobs", name: "all", step: "jobs", kind: Kind::Flag, default: "off", audience: Everyone, effect: "List the jobs of the last 30 days, not the last day.", ..BASE },
    Param { command: "jobs", name: "id", step: "jobs", kind: Kind::Text, value: "ID", audience: Everyone, effect: "Show one job with its steps, summaries, metrics and result.", ..BASE },
    Param { command: "jobs", name: "wait", step: "jobs", kind: Kind::Real, value: "S", unit: "s", audience: Everyone, effect: "With --id: wait up to this long for the job to end.", ..BASE },
    Param { command: "jobs", name: "cancel", step: "jobs", kind: Kind::Flag, default: "off", audience: Everyone, effect: "With --id: stop the job.", ..BASE },
    Param { command: "setup", name: "membrane", step: "setup", kind: Kind::Path, value: "membrain.ckpt", audience: Everyone, effect: "Remember the MemBrain-seg model.", ..BASE },
    Param { command: "setup", name: "sam", step: "setup", kind: Kind::Flag, default: "off", audience: Everyone, effect: "Download SAM 2.1.", ..BASE },
    Param { command: "params", name: "command", step: "params", kind: Kind::Text, value: "tomo|sta|…", default: "all", audience: Everyone, effect: "Whose options to list (given as the word after tmv params).", ..BASE },
    Param { command: "params", name: "json", step: "params", kind: Kind::Flag, default: "off", audience: Everyone, effect: "Print the table as JSON (the default when not on a terminal).", ..BASE },
    Param { command: "params", name: "metrics", step: "params", kind: Kind::Flag, default: "off", audience: Everyone, effect: "List the metrics each step reports, instead of the options.", ..BASE },
];

/// One number a step reports (`steps[i].metrics`, result `stepMetrics`).
#[derive(Clone, Copy, Debug)]
pub struct Metric {
    pub command: &'static str,
    /// The note id: align, ctf, select, level, reconstruct, n2n, wedge, export.
    pub step: &'static str,
    pub name: &'static str,
    pub unit: &'static str,
    pub meaning: &'static str,
}

const fn m(step: &'static str, name: &'static str, unit: &'static str, meaning: &'static str) -> Metric {
    Metric { command: "tomo", step, name, unit, meaning }
}

pub static METRICS: &[Metric] = &[
    m("align", "axis", "°", "tilt-axis angle of the alignment"),
    m("align", "patch", "columns x rows : px", "patch layout used (nx, ny, size)"),
    m("align", "residualMean", "px", "mean alignment residual of the views used"),
    m("align", "residualRms", "px", "root mean square of the views' residuals"),
    m("align", "residualMax", "px", "largest residual among the views used"),
    m("align", "views", "count", "views used / in the series"),
    m("align", "perView", "{z, angle °, residual px}", "residual of every view"),
    m("align", "excluded", "{z, angle °, why}", "views left out and the reason"),
    m("align", "tiltOffset", "°", "turn of the specimen found by levelling"),
    m("ctf", "defocusUm", "µm", "median defocus of the views used"),
    m("ctf", "fitA", "Å", "median resolution the CTF fit reaches"),
    m("ctf", "gradient", "", "defocus gradient across the field as the fit found it"),
    m("ctf", "perView", "{z, angle °, defocusUm, astigmatismUm, astigmatismAngle °, fitA Å, score}", "CTF fit of every view"),
    m("select", "baseFrc", "", "held-out score of the alignment before the search"),
    m("select", "candidates", "{batch, move, gain, se, kept}", "every candidate tried (patch layout or view left out) with its held-out gain over the current choice and the standard error of that gain"),
    m("select", "kept", "text", "the candidates kept"),
    m("select", "sigma", "standard errors", "the bar a candidate had to clear"),
    m("level", "thickness", "output voxels", "thickness estimated from the quick tomogram"),
    m("level", "zOffset", "output voxels", "depth offset estimated"),
    m("level", "tiltOffset", "°", "turn applied to lay the specimen flat"),
    m("level", "ySlopeDeg", "°", "depth slope along Y that was levelled"),
    m("reconstruct", "method", "", "sart, sirt or wbp"),
    m("reconstruct", "iterations", "rounds", "rounds used (sart, sirt)"),
    m("reconstruct", "lambda", "", "relaxation used"),
    m("reconstruct", "bin", "stack pixels per voxel", "binning"),
    m("reconstruct", "voxelA", "Å", "voxel size of the tomogram"),
    m("reconstruct", "size", "voxels [x,y,z]", "size of the tomogram"),
    m("reconstruct", "thickness", "output voxels", "depth used"),
    m("reconstruct", "viewsUsed", "count", "views in the reconstruction"),
    m("reconstruct", "phaseFlip", "bool", "whether the views were phase flipped"),
    m("n2n", "steps", "training steps", "Noise2Noise steps trained"),
    m("n2n", "lossFinal", "", "training loss at the end (when the network reports it)"),
    m("wedge", "done", "bool", "false when the step was skipped as too slow"),
    m("wedge", "projectedHours", "h", "projected time when it was skipped"),
    m("wedge", "denoisedToo", "bool", "whether the step also denoised (paired halves)"),
    m("export", "format", "", "export format"),
    m("export", "views", "count", "views exported"),
    m("export", "folder", "path", "where the export is"),
    Metric { command: "sta", step: "sta", name: "heldOutGain", unit: "log-likelihood", meaning: "mean per-particle log-likelihood ratio on views held out of the alignment search" },
    Metric { command: "sta", step: "sta", name: "scatter", unit: "ratio", meaning: "variance of wrong-orientation cross-terms relative to white noise of measured power" },
    Metric { command: "sta", step: "sta", name: "lambdaMax", unit: "", meaning: "largest eigenvalue across tomogram X, Y, Z orientation tensors (1/3 uniform; rises toward 1 under orientation lock)" },
    Metric { command: "sta", step: "sta", name: "orientationLambdaMax", unit: "[X,Y,Z]", meaning: "largest orientation-tensor eigenvalue per tomogram axis in the model frame" },
    Metric { command: "sta", step: "sta", name: "lopsidedPx", unit: "px", meaning: "distance of the reference weight from the centre of its box" },
    Metric { command: "sta", step: "sta", name: "viewsUsed", unit: "count", meaning: "tilt views used in alignment for the first tilt series" },
    Metric { command: "sta", step: "sta", name: "lowResA", unit: "Å", meaning: "low-frequency floor of the alignment band (box width at the default 1 Fourier pixel floor)" },
    Metric { command: "sta", step: "sta", name: "perTomogram", unit: "{source,count,viewsUsed,heldOutGain,heldOutFit,scatter,lambdaMax,viewScale}", meaning: "per-tomogram alignment telemetry recorded on every round and for the kept round" },
    Metric { command: "sta", step: "sta", name: "truncations", unit: "{before,after,where}", meaning: "particle cap truncations applied during candidate search, review, or alignment" },
    Metric { command: "sta", step: "sta", name: "boxChoice", unit: "{policy,globalBoxPx,localBoxPx,fscResA,bandCapA,reason}", meaning: "alignment patch box size chosen per stage and the FSC-vs-cap reason" },
    Metric { command: "sta", step: "sta", name: "consensus", unit: "{nSeeds,minCliqueSize,subsetParticles,per_seed,seedScreening,subsetMap,fullMap}", meaning: "multi-seed pose-consistency consensus summary, per-seed table, report-only screening, and subset vs full-set 64^3 half-map FSC" },
    Metric { command: "sta", step: "sta", name: "warnings", unit: "list", meaning: "non-fatal internal-signal warnings raised on the round" },
];

fn row_json(p: &Param) -> Value {
    json!({
        "command": p.command, "name": p.name, "flag": (!p.name.contains('.')).then(|| format!("--{}", p.name)),
        "step": p.step, "type": p.kind.name(), "value": p.value, "unit": p.unit,
        "default": p.default, "auto": p.auto, "min": p.min, "max": p.max, "choices": p.choices,
        "effect": p.effect, "audience": if p.audience == Everyone { "everyone" } else { "agent" },
        "inSettings": p.settings, "req": p.req.map(|(s, path)| json!({"step": s, "path": path})),
    })
}

/// The registry for `command` (all when None) as JSON; `metrics`: the metric
/// table instead of the options.
pub fn json_for(command: Option<&str>, metrics: bool) -> Value {
    let all = command.is_none_or(|c| c.is_empty() || c == "all");
    if metrics {
        let rows: Vec<Value> = METRICS
            .iter()
            .filter(|x| all || command == Some(x.command))
            .map(|x| json!({"command": x.command, "step": x.step, "name": x.name, "unit": x.unit, "meaning": x.meaning}))
            .collect();
        return json!({"metrics": rows, "where": "job record steps[i].metrics and result.stepMetrics (keyed by step); per-view numbers of the series are in result.report.views"});
    }
    let rows: Vec<Value> = PARAMS.iter().filter(|p| all || command == Some(p.command)).map(row_json).collect();
    json!({"params": rows, "steps": crate::tomo::steps::STEPS.iter().map(|(id, label)| json!({"id": id, "label": label})).collect::<Vec<_>>(), "how": "tmv <command> --name value; in MCP tmv_run options {name: value}; every value used comes back in result.settings and the given ones in result.tuned"})
}

pub fn command_known(c: &str) -> bool {
    PARAMS.iter().any(|p| p.command == c)
}

/// The text of `tmv params` for people.
pub fn text_for(command: Option<&str>, metrics: bool) -> String {
    let all = command.is_none_or(|c| c.is_empty() || c == "all");
    let mut s = String::new();
    if metrics {
        for x in METRICS.iter().filter(|x| all || command == Some(x.command)) {
            s += &format!("{} {:<12} {:<18} {:<14} {}\n", x.command, x.step, x.name, x.unit, x.meaning);
        }
        return s;
    }
    for p in PARAMS.iter().filter(|p| all || command == Some(p.command)) {
        let range = match (p.min, p.max) {
            (Some(a), Some(b)) => format!(" [{a}..{b}]"),
            _ if !p.choices.is_empty() => format!(" [{}]", p.choices.join("|")),
            _ => String::new(),
        };
        s += &format!(
            "{} {}{}  step {}, {}{}{}, default {}{}  ({})\n    {}\n",
            p.command,
            if p.name.contains('.') { "--req " } else { "--" },
            p.name,
            p.step,
            p.kind.name(),
            if p.unit.is_empty() { String::new() } else { format!(" in {}", p.unit) },
            range,
            p.default,
            if p.auto.is_empty() { String::new() } else { format!(": {}", p.auto) },
            if p.audience == Everyone { "everyone" } else { "agent" },
            p.effect,
        );
    }
    s
}

/// The option lines of `tmv tomo` for `tmv --help`: the rows for everyone, in plain words.
pub fn tomo_help() -> String {
    let mut s = String::new();
    for p in PARAMS.iter().filter(|p| p.command == "tomo" && p.audience == Everyone) {
        let head = if p.value.is_empty() { format!("--{}", p.name) } else { format!("--{} {}", p.name, p.value) };
        s += &format!("        [{head}]\n                                 {}{}\n", p.effect, if p.auto.is_empty() { String::new() } else { format!(" Chosen by the program: {}.", p.auto) });
    }
    s += "        More settings to try instead of the program's choice (one series): tmv params tomo\n        (patch layout, axis, views left out, CTF ranges, reconstruction method, …); the\n        result's \"settings\" lists every value used and \"stepMetrics\" the numbers of each step.\n";
    s
}

/// Checks a numeric value given for `name` of `command` against its range.
pub fn check(command: &str, name: &str, v: f64) -> Result<()> {
    let Some(p) = PARAMS.iter().find(|p| p.command == command && p.name == name) else { return Ok(()) };
    if !v.is_finite() {
        bail!("--{name}: `{v}` is not a number");
    }
    if p.min.is_some_and(|m| v < m) || p.max.is_some_and(|m| v > m) {
        bail!("--{name} {v}: use {} to {} {}", p.min.map_or("-".into(), |x| x.to_string()), p.max.map_or("-".into(), |x| x.to_string()), p.unit);
    }
    if !p.choices.is_empty() && p.kind == Kind::Int && !p.choices.contains(&format!("{}", v as i64).as_str()) {
        bail!("--{name} {v}: use one of {}", p.choices.join(", "));
    }
    Ok(())
}

/// The rows of one `--step` of `tmv tomo` (for `--step help`).
pub fn step_rows(step: &str) -> Vec<Value> {
    PARAMS.iter().filter(|p| p.req.is_some_and(|(s, _)| s == step)).map(row_json).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_unique_and_consistent() {
        let mut seen = std::collections::HashSet::new();
        for p in PARAMS {
            assert!(seen.insert((p.command, p.name)), "{} {} twice", p.command, p.name);
            assert!(!p.effect.is_empty() && !p.name.is_empty(), "{}", p.name);
            assert!(p.effect.ends_with('.'), "{}: one sentence ending in a full stop", p.name);
            if let (Some(a), Some(b)) = (p.min, p.max) {
                assert!(a < b, "{}", p.name);
            }
            if p.kind == Kind::Choice {
                assert!(!p.choices.is_empty(), "{}", p.name);
            }
            // A numeric default lies inside its range and among its choices.
            if let Ok(d) = p.default.parse::<f64>() {
                assert!(p.min.is_none_or(|m| d >= m) && p.max.is_none_or(|m| d <= m), "{} default {d} outside its range", p.name);
                if !p.choices.is_empty() {
                    assert!(p.choices.contains(&p.default), "{} default not in choices", p.name);
                }
            }
            if p.kind == Kind::Choice && !["step", "export.format"].contains(&p.name) && p.default != "auto" && p.default != "none" {
                assert!(p.choices.contains(&p.default), "{} default {} not in choices", p.name, p.default);
            }
        }
        for x in METRICS {
            assert!(!x.meaning.is_empty() && !x.name.is_empty());
        }
    }

    /// Every option the command-line parser reads has a row, and every row
    /// of a flag is read somewhere in cli.rs.
    #[test]
    fn registry_and_parser_agree() {
        let src = include_str!("cli.rs");
        let mut read = std::collections::BTreeSet::new();
        let mut i = 0;
        let b = src.as_bytes();
        // `.get("x")`, `.flag("x")`, `.number("x")`, and tune_opts' helpers `real("x")`, `whole("x")`, `pair(o, "x")`.
        while i < b.len() {
            if b[i] == b'"' && i > 4 {
                let before = &b[i.saturating_sub(10)..i];
                let ok = [".get(", ".flag(", ".number(", "real(", "whole(o, ", "pair(o, "].iter().any(|p| before.ends_with(p.as_bytes()));
                if ok {
                    if let Some(end) = b[i + 1..].iter().position(|c| *c == b'"') {
                        let name = std::str::from_utf8(&b[i + 1..i + 1 + end]).unwrap_or("");
                        if !name.is_empty() && name.len() < 20 && name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-') {
                            read.insert(name.to_string());
                        }
                    }
                }
            }
            i += 1;
        }
        assert!(read.len() > 25, "scanned only {read:?}");
        for name in &read {
            assert!(PARAMS.iter().any(|p| p.name == name.as_str()), "cli.rs reads --{name} but params.rs has no row for it");
        }
        for p in PARAMS.iter().filter(|p| !p.name.contains('.')) {
            assert!(src.contains(&format!("\"{}\"", p.name)), "params.rs lists --{} but cli.rs never reads it", p.name);
        }
    }

    /// Every `--align-…` of the table is a setting the aligner takes, at its default.
    #[test]
    fn the_alignment_settings_listed_are_the_ones_taken() {
        let mut set = crate::sta::tilt_align::Settings::default();
        let listed: Vec<&Param> = PARAMS.iter().filter(|p| p.command == "sta" && p.name.starts_with("align-")).collect();
        assert_eq!(listed.len(), 19);
        for p in listed {
            assert!(p.audience == Agent, "{}", p.name);
            if p.default != "auto" {
                assert!(set.set(p.name.strip_prefix("align-").unwrap(), p.default).unwrap(), "{}", p.name);
            }
        }
        assert_eq!(set, crate::sta::tilt_align::Settings::default());
        assert!(!set.set("nothing", "1").unwrap());
    }

    #[test]
    fn help_shows_everyone_and_params_lists_all() {
        let help = crate::cli::help();
        for p in PARAMS.iter().filter(|p| p.audience == Everyone && !p.name.contains('.')) {
            if p.command == "params" {
                continue;
            }
            assert!(help.contains(&format!("--{}", p.name)), "tmv --help does not mention --{} ({} {})", p.name, p.command, p.effect);
        }
        let all = json_for(None, false);
        assert_eq!(all["params"].as_array().unwrap().len(), PARAMS.len());
        let tomo = json_for(Some("tomo"), false);
        assert!(tomo["params"].as_array().unwrap().iter().any(|p| p["name"] == "select-sigma" && p["audience"] == "agent"));
        // Agent-only knobs are for `tmv params`, not the plain help.
        assert!(!help.contains("--select-sigma"));
        assert!(text_for(Some("tomo"), true).contains("residualMean"));
    }

    #[test]
    fn ranges_are_checked() {
        assert!(check("tomo", "thickness", 300.0).is_ok());
        assert!(check("tomo", "thickness", 2.0).is_err());
        assert!(check("tomo", "bin", 3.0).is_err());
        assert!(check("tomo", "bin", 4.0).is_ok());
        assert!(check("tomo", "lambda", 2.5).is_err());
        assert!(check("tomo", "no-such", 1.0).is_ok());
    }

    #[test]
    fn settings_rows_match_the_settings_the_result_reports() {
        use crate::tomo::auto::Tune;
        let full: Tune = serde_json::from_value(json!({
            "patch": {"nx": 5, "ny": 5, "size": 400}, "axis": 1.0, "exclude": [], "ctfRes": [30.0, 5.0], "defocus": [1.0, 2.0],
            "bin": 4, "thickness": 100, "zOffset": 0.0, "method": "sart", "iterations": 3, "lambda": 0.5, "n2nSteps": 10,
            "maxAstig": 2000.0, "ctfTile": 512, "phaseFlip": true, "selectSigma": 2.0, "selectCandidates": 6, "selectBin": 8, "selectHeld": 6
        })).unwrap();
        let keys: std::collections::BTreeSet<String> = serde_json::to_value(&full).unwrap().as_object().unwrap().keys().cloned().collect();
        let camel = |s: &str| {
            let mut o = String::new();
            let mut up = false;
            for c in s.chars() {
                if c == '-' { up = true } else if up { o.extend(c.to_uppercase()); up = false } else { o.push(c) }
            }
            o
        };
        let rows: std::collections::BTreeSet<String> = PARAMS.iter().filter(|p| p.command == "tomo" && p.settings).map(|p| camel(p.name)).collect();
        // `exclude` is serialized as "exclude" (the flag's name).
        assert_eq!(keys, rows);
    }
}
