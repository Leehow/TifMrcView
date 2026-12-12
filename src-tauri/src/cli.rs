//! `tmv`: TifMrcView Pro's processing without a window, for Linux servers
//! that have a GPU but no display. Coding agents (Claude Code, Codex) copy
//! data there over SSH, run one command per purpose, and copy the results
//! back to open them in the app.
//!
//! The commands are the app's one-click flows with the same code and the
//! same automatic choices: no method switches or tuning knobs. Results are
//! written in the input's project folder (as the app writes them: step
//! folders 1_motion … 4_sta, flat beside the input for an old project), so copying the folder
//! back is enough. Progress goes to stderr; the result is one JSON object
//! on stdout and is also saved as `<input>.tmv.json`.

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

use crate::sta::auto::{self as auto_sta, card_json, trial_json};
use crate::{formats, image::OpenImage};

/// The release version (CI sets TMV_VERSION), else the crate's.
pub const VERSION: &str = match option_env!("TMV_VERSION") {
    Some(v) => v,
    None => env!("CARGO_PKG_VERSION"),
};

const HELP: &str = r#"tmv — TifMrcView Pro command line (no window needed)

USAGE
  tmv run <path>                 Detect what <path> is and run the right command
  tmv tomo <tilt-series|.mdoc>   One-click cryo-ET reconstruction
        [--for display|sta|survey | --steps align,icosym,n2n,wedge,flat,binN]
        [--denoise icosym|n2n] [--denoise-model model.icosym] [--pixel Å]
                                 (--pixel is needed when the file does not say its pixel size)
  tmv sta <tilt-series|tomogram> [MORE …]
                                 Subtomogram averaging: makes the cards, then STOPS
        [--pick N | --points marks.json | --marks marks.json [--size small|medium|large]
         | --template map.mrc | --auto] [--out DIR] [--pixel Å]
  tmv sta <tomogram> [MORE …] --kinds [--keep 1,3] [--out DIR]
                                 Sort the particles of a finished average into kinds
  tmv membranes <tomogram.mrc>   Membranes, vesicles and microtubules → label map
        [--model membrain.ckpt]
  tmv spa <folder>               One-click single-particle analysis
        [--kind N[,M]] [--symmetry C1|D7|…] [--pixel Å] [--kv kV]
        [--dose e/Å²] [--gain file] [--fresh]
  tmv ctf <folder>               CTF of every micrograph (movies are motion corrected)
        [--pixel Å] [--kv kV] [--dose e/Å²] [--gain file] [--fresh]
  tmv denoise <image|stack|tomogram> [MORE …]
                                 3D zero-phase IcoSym-3D (default for 3D) or 2D N2V/NLM/NAD3D
        [--method auto|icosym|n2v|nad3d|nlm|diffusion|gaussian|median]
        [--even file --odd file] [--model model.icosym] [--save-model out.icosym]
        [--steps N] [--rh-guard] [--infer cross|full|avg] [--no-recal] [--no-halves]
        [--strength F] [--iterations N] [--out file.mrc]
  tmv inspect <image|stack>      Print dimensions, pixel size, noise stats & half-map hints
  tmv autoseg <vol.mrc>          Zero-click 3D Cryo-ET & resin morphological segmentation → .labels.tif
        --out <labels.tif> [--profile auto|cell|complex|resin] [--quality fast|standard|full]
        [--classes membrane,vesicle,microtubule,bundle,filament,particle]
        [--filament-bridge auto|off] [--filament-pyramid auto|off]
        [--filament-anchor none|lumen|shell:0..40nm|mask:<path>]
        [--membrane-model tmv-seg-m.safetensors|ckpt | --no-membrain] [--require list] [--rename "old=new,..."]
        [--pixel Å] [--bright] [--budget-s N] [--merge-into-labels]
  tmv seg learn <vol.mrc>        Train pure-CPU 37-channel physical-scale 3D Forest from sparse scribbles
        --scribbles <labels.tif> --out <model.tmvseg.json> [--pixel Å] [--trees 32]
  tmv seg apply <vol.mrc>        Tiled streaming 3D Forest prediction → .labels.tif
        --model <model.tmvseg.json> --out <pred.labels.tif> [--pixel Å] [--min-conf 0.5] [--tile-xy 256] [--tile-z 64]
  tmv seg eval <pred.tif>        Quantitative 3D SurfaceDice@2nm, clDice, PQ@0.5, VI & ARAND evaluation
        --gt <gt.labels.tif> [--pixel Å] [--json <metrics.json>]
  tmv ncc <even.mrc> <odd.mrc>   Streaming 3D Gaussian-weighted local half-map NCC → float MRC
        --out <ncc.mrc> [--window-a FWHM] [--pixel Å]
  tmv iso <vol.mrc>              Extract raw-density Flying-Edges isosurface (TMVM / GLB / OBJ)
        [--sigma S | --level L | --volume-frac F] [--bright] [--smooth S] [--stride N] [--cap]
        [--roi x0,y0,z0,x1,y1,z1] [--bin N] [--pixel Å] [--dust-size Å]
        [--labels seg.tif | --pdb model.pdb [--transform fit.json | --fitmap]
         | --scalar height|radial | --scalar-volume map.mrc] [--zone-radius Å]
        [--colormap viridis|magma|turbo|bwr|locres] [--range lo,hi] [--from ref.figure.json]
        [--out mesh.tmvm] [--glb out.glb] [--obj out.obj]
  tmv mol <model.pdb|cif>        Mesh atomic model (Cartoon / Surface / Tube / Goodsell Spheres → TMVM)
        [--ref vol.mrc] [--repr cartoon|surface|tube|spheres|goodsell] [--res Å]
        [--color chain|ss|bfactor|goodsell|element] [--transform fit.json]
        [--scale F] [--radius Å] [--pixel Å] [--out mol.tmvm]
  tmv fitmap <vol.mrc> <model.pdb|cif>
                                 Bounded local rigid-body correlation fit into density map
        [--start transform.json] [--res Å] [--smooth S] [--bright] [--atoms]
        [--max-shift Å] [--max-angle DEG] [--pixel Å] [--out fit.json] [--out-pdb fitted.pdb]
  tmv dock <vol.mrc> <model.pdb|cif>
                                 Automated geometry-constrained Cryo-EM/ET docking & back-mapping
        [--target auto|free|anchor|here|surface|track] [--labels seg.tif] [--layer NAME]
        [--side inside|outside|toward_layer|away_from_layer|both] [--at-a x,y,z] [--anchors-file FILE]
        [--k1-min V] [--k1-max V] [--height-a lo,hi] [--distance-a lo,hi] [--roi x0,y0,z0,x1,y1,z1]
        [--multiplicity single|many] [--symmetry C1|C2|...] [--res Å] [--tilts lo,hi] [--tilt-axis DEG]
        [--polarity auto|dark|bright] [--min-plddt N] [--top K] [--pixel Å] [--dry-run]
        [--out fit.dock.json] [--out-cif fitted.cif] [--out-sta particles.csv]
  tmv figure [vol.mrc]           End-to-end publication 3D figure PNG / 3-panel panorama renderer
        --out <fig.png> [--from ref.figure.json [--threshold sigma|volume|level] [--force-level]]
        [--autoseg [--profile auto|cell|complex|resin] [--sam auto|2.1|3.1|hybrid|off]]
        [--labels seg.tif | --scalar height|radial | --scalar-volume map.mrc [--scalar-label TEXT]]
        [--dock fit.dock.json] [--pdb model.pdb [--fitmap | --transform fit.json] [--repr cartoon|surface|tube|spheres] [--mol-color ...]]
        [--preset soft|goodsell|studio|glass|classic] [--view front|oblique|side|panorama] [--panorama]
        [--yaw R --pitch R] [--sigma S | --level L | --volume-frac F] [--smooth S] [--cap]
        [--dust-size Å] [--glass A] [--slice Z] [--colormap NAME] [--range lo,hi] [--roi ...]
        [--pixel Å] [--size PX] [--no-legend] [--no-bar] [--transparent]
        [--bundle DIR | --render-bundle DIR] [--dry-run] [--glb out.glb]
  tmv view <vol.mrc>             Pure-Rust visual QC sheet (XY/XZ/YZ + 5-decade log10 XZ FFT)
        [--preset audit|slices|fft|overlay|compare|ctf|dock] [--labels seg.tif] [--compare other.mrc] [--dock fit.dock.json]
        [--slab-nm N] [--pixel Å] [--size PX] [--inline] [--out audit.png]
  tmv wedge <vol.mrc>            Production missing-wedge compensation (never wedge_d1)
        [--even e.mrc --odd o.mrc | --single] [--self-wiener] [--bfactor Å²] [--pixel Å]
        [--tilt-min -60] [--tilt-max 60] [--iterations N] [--steps N] [--out out.mrc]
  tmv motion <mdoc|folder>       Movie frame motion correction & dose weighting
        [--pixel Å] [--kv kV] [--dose e/Å²] [--gain file] [--fresh] [--out out.mrc]
  tmv info [--capabilities] [--no-gpu-init]
                                 Version, GPU, models & headless WebGL2 renderer capabilities
  tmv setup [--membrane tmv-seg-m.safetensors|membrain.ckpt]
                                 Remember the native TmvSegNet-M or optional MemBrain-seg model
  tmv mcp [--profile standard|l1|l2|legacy|l3-native] [--root DIR]... [--workspace DIR]
        [--default-wait-s 20] [--max-wait-s 45]
                                 Run 3-tier Agent-First MCP JSON-RPC 2.0 stdio server
  tmv docs-mcp [--out docs/mcp.md]
                                 Emit single-source Markdown reference from `contract/`

  Every choice is made automatically, as in the app. --for picks what the
  tomogram is for: display (default: clearest picture, denoised, missing
  wedge filled; --membranes also segments membranes), sta (subtomogram averaging:
  full detail + RELION 5 folder), survey (quick look). --steps instead
  runs only the ticked steps of the app's 「三维重构」 (any of align =
  fine alignment, icosym = IcoSym-3D 68k zero-phase 3D denoiser, n2n = legacy
  2D Noise2Noise, wedge = missing wedge, flat = lay the
  specimen flat; none = fast; bin1..bin16 = the binning instead of
  the program's choice).

  tmv sta takes tilt series (made into tomograms first, as tmv tomo --for sta
  does) or tomograms that tmv tomo --for sta wrote. What to average is the
  user's choice, never the program's, so without --pick, --points or --auto it
  only makes the class-average "cards" of the blobs found (<out>/cards/card_N.mrc,
  32³; --out defaults to 4_sta/ in the project folder of the first input,
  or <first input>_sta beside it for a tomogram outside a project) and stops with exit status
  2: {"needsChoice": true, "cards": […], "next": …}, one line per card on stderr.
  Show the cards (and the clear "look" tomogram) to the user, let them choose,
  then rerun with --pick N (average the card they chose) or --points marks.json
  (average what they marked: the point marks of the workspace's marks file), or
  --marks marks.json (every kind of mark: points, lines, surfaces, spheres given
  as centre + a point on the surface, painted membranes; shapes are averaged on
  seeds along them with their directions, into <out>/drawn/; --size small|medium|
  large is the particle size of lines, surfaces and membranes; a sphere takes it
  from its radius; circles around two or three examples of whatever is to be
  found, kind "example" given as centre + a point on the circle, are taken as
  they look: everything like them in all the inputs is found, at each of the
  sizes circled, and what stands out is averaged into <out>/circled/; with
  --only nothing is searched for and just what was circled, four or more, is
  averaged), or --template map.mrc|.em (a density map the user already
  has is the template: everything like it is found and averaged without
  stopping, into <out>/own/). --kinds (on a folder that already holds an
  average; give the same tomograms and --out) sorts its particles into kinds
  (<out>/…/kinds/kind_N.mrc, kinds.json; JSON "kinds": [{id, count, share, map}],
  empty when the particles are all of one kind) and prints them; --kinds --keep 1,3
  then averages only those kinds at their poses into …/kinds/kept/ and prints the usual summary. Everything after
  the choice is automatic. The hints per card (likely a particle, line/layer-like)
  are only hints. --auto is the unattended batch mode, only for when the user
  asked for it: every card (at most 12) is tried as the template of a coarse run
  (<out>/trials/card_N/, kept in cards/trials.json) and judged by what it gives
  (a card that is a layer, a line or a small blob finds no group of particles
  that stands out, a particle gives an average whose two halves agree far out:
  the "agreement", the area under their FSC, 1/Å); when the cards within 0.75
  of the best agreement show one kind of particle it takes the best of them,
  naming the others. The average of everything that looks like card N goes to
  <out>/ (average.mrc: weighted by the half agreement, sharpened and cut at the
  resolution; average_raw.mrc: as averaged; half1.mrc, half2.mrc, particles.csv,
  sta.json). With --auto, when no card gave an average it also stops with exit
  status 2 and the trials in the JSON: look at the cards, then rerun with --pick N.
  Progress counts the steps of the whole run ("第 k/N 步"). The JSON has
  trials (per card: ok, reason, particles, agreement, fsc), resolutionA, particles, fsc, diameterA (1.33 × the card's size, as
  diameterFrom "card" says), searched ("look" or "raw": the tomogram the template
  was searched on) with searchVoxelA, ctfLimited (true when the FSC has a dip
  that rises again, a local minimum below 0.5 followed by a value 0.15 higher:
  a zero of the contrast transfer; resolutionA is then the dip and signalA
  is where the halves last agree, finer), sharpenB (the B factor in Å², negative,
  applied to average.mrc; left out when no fit was possible) and seconds (the whole run).

OUTPUT
  Files are written in the input's folder, each step in a subfolder of its own
  (1_motion, 2_tomograms, 3_clean, 4_sta; an older project stays flat beside the
  input); copy the folder back and open them in
  TifMrcView Pro (label maps open with their tomogram). Progress goes to
  stderr. The result is one JSON object on stdout ({"ok":true,…}), also
  saved as <input>.tmv.json (tmv tomo --for sta|survey: <input>.sta.tmv.json,
  <input>.survey.tmv.json; tmv sta: <out>/sta.tmv.json). Exit status 0 on success, 1 on error
  ({"ok":false,"error":…}), 2 when a choice is needed (spa: pick a kind;
  sta: pick a card).

  The GPU is found automatically (CUDA with an NVIDIA driver, else Vulkan,
  else CPU). On a shared server pick the card with CUDA_VISIBLE_DEVICES=N;
  TMV_GPU=cuda|vulkan|cpu forces a backend. A job that needs the GPU waits for
  another tmv job using it to finish (TMV_GPU_SHARE=1: run alongside it). Long runs:
  nohup tmv … > run.log 2>&1 &
"#;

/// Exit status when the user must choose before the command can go on.
const NEEDS_CHOICE: i32 = 2;

/// Initializes thread pools and bundled CUDA libraries once per process.
pub(crate) fn init_runtime() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        crate::resources::configure_threads();
        use_bundled_cuda();
        // Whoever picks a card with CUDA_VISIBLE_DEVICES (the usual way on shared
        // servers) gets that card: only CUDA honours it, Vulkan would not.
        // CUDA also comes first wherever the NVIDIA driver is loaded: on an
        // RTX 3090 server it segmented membranes 1.7x faster than Vulkan
        // (3.3 vs 5.5 s per window). The CPU stays the fallback.
        let nvidia = Path::new("/dev/nvidiactl").exists() || Path::new("/dev/dxg").exists();
        // CUDA numbers the cards as nvidia-smi does (`multi_gpu` matches them
        // to its free memory and locks by number).
        if std::env::var_os("CUDA_DEVICE_ORDER").is_none() {
            std::env::set_var("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
        }
        if (nvidia || std::env::var_os("CUDA_VISIBLE_DEVICES").is_some()) && std::env::var_os("TMV_GPU").is_none() {
            std::env::set_var("TMV_GPU", "cuda");
        }
    });
}

/// Runs the tool with `args` (without the program name); returns the exit status.
pub fn main(args: Vec<String>) -> i32 {
    init_runtime();
    let Some(cmd) = args.first().map(String::as_str) else {
        print!("{HELP}");
        return 0;
    };
    if matches!(cmd, "-h" | "--help" | "help") {
        print!("{HELP}");
        return 0;
    }
    if matches!(cmd, "-V" | "--version" | "version") {
        println!("tmv {VERSION}");
        return 0;
    }
    if cmd == "mcp" {
        let opts = match crate::mcp::McpOptions::parse_cli_args(&args[1..]) {
            Ok(o) => o,
            Err(e) => {
                eprintln!("tmv mcp: {e:#}");
                return 2;
            }
        };
        return crate::mcp::serve_stdio_with(opts);
    }
    if cmd == "job-worker" {
        let Some(dir) = args.get(1) else {
            eprintln!("tmv job-worker: missing job directory");
            return 2;
        };
        return crate::jobs::run_job_worker(Path::new(dir));
    }
    if cmd == "docs-mcp" {
        let md = crate::contract::render_mcp_markdown();
        if let Some(pos) = args.iter().position(|a| a == "--out") {
            if let Some(p) = args.get(pos + 1) {
                if let Err(e) = crate::artifacts::atomic_write_bytes(Path::new(p), md.as_bytes()) {
                    eprintln!("tmv docs-mcp: {e:#}");
                    return 1;
                }
                return 0;
            }
        }
        print!("{md}");
        return 0;
    }
    if args[1..].iter().any(|a| matches!(a.as_str(), "-h" | "--help")) {
        print!("{HELP}");
        return 0;
    }
    let (cmd, rest_args): (String, &[String]) = if cmd == "seg" {
        let Some(sub) = args.get(1).map(String::as_str) else {
            return fail("seg", &anyhow!("tmv seg requires a subcommand: learn | apply | eval"), None);
        };
        (format!("seg-{sub}"), &args[2..])
    } else if cmd == "pick" {
        let Some(sub) = args.get(1).map(String::as_str) else {
            return fail("pick", &anyhow!("tmv pick requires a subcommand: plan | run"), None);
        };
        (format!("pick-{sub}"), &args[2..])
    } else {
        (cmd.to_string(), &args[1..])
    };
    let cmd = cmd.as_str();
    let opts = match Opts::parse_for(cmd, rest_args) {
        Ok(o) => o,
        Err(e) => return fail(cmd, &e, None),
    };
    if !matches!(cmd, "sta" | "denoise" | "fitmap" | "ncc" | "dock" | "seeds" | "pyramid-check" | "pick-plan" | "pick-run") {
        if let Some(extra) = opts.more.first() {
            return fail(cmd, &anyhow!("unexpected argument `{extra}` (one input at a time)"), result_file(cmd, &opts));
        }
    }
    let started = Instant::now();
    // Held until this job ends (note: `figure` acquires GPU lock internally only during `--autoseg`, never while waiting on Chrome).
    let _turn = if needs_gpu(cmd) {
        match acquire_gpu_turn_checked(cmd, true) {
            Ok(t) => t,
            Err(e) => return fail(cmd, &e, result_file(cmd, &opts)),
        }
    } else {
        None
    };
    let result = dispatch(cmd, &opts);
    match result {
        Ok(mut v) => {
            let status = if v.get("needsChoice").and_then(Value::as_bool) == Some(true) {
                NEEDS_CHOICE
            } else if v.get("code").and_then(Value::as_str) == Some("RENDERER_UNAVAILABLE") {
                3
            } else {
                0
            };
            if let Value::Object(o) = &mut v {
                let mut head = serde_json::Map::new();
                head.insert("ok".into(), json!(status == 0));
                head.insert("command".into(), json!(o.remove("command").unwrap_or_else(|| json!(cmd))));
                head.insert("version".into(), json!(VERSION));
                head.insert("seconds".into(), json!((started.elapsed().as_secs_f64() * 10.0).round() / 10.0));
                head.extend(std::mem::take(o));
                v = Value::Object(head);
            }
            emit(&v, result_file(cmd, &opts));
            status
        }
        Err(e) => fail(cmd, &e, result_file(cmd, &opts)),
    }
}

fn needs_gpu(cmd: &str) -> bool {
    matches!(cmd, "run" | "tomo" | "recon" | "wedge" | "motion" | "sta" | "membranes" | "membrane" | "spa" | "ctf" | "denoise" | "autoseg")
}

fn dispatch(cmd: &str, opts: &Opts) -> Result<Value> {
    match cmd {
        "run" => run(opts),
        "tomo" => tomo(opts),
        "recon" => recon_cmd(opts),
        "wedge" => wedge_cmd(opts),
        "motion" => motion_cmd(opts),
        "view" => view_cmd(opts),
        "sta" => sta(opts),
        "pick-plan" => pick_plan_cmd(opts),
        "pick-run" => pick_run_cmd(opts),
        "seeds" => seeds_cmd(opts),
        "membranes" | "membrane" => membranes(opts),
        "autoseg" => autoseg_cmd(opts),
        "pyramid-check" => pyramid_check_cmd(opts),
        "seg-learn" => seg_learn_cmd(opts),
        "seg-apply" => seg_apply_cmd(opts),
        "seg-eval" => seg_eval_cmd(opts),
        "ncc" => ncc_cmd(opts),
        "spa" => spa(opts),
        "ctf" => ctf(opts),
        "denoise" => denoise(opts),
        "iso" => iso_cmd(opts),
        "mol" => mol_cmd(opts),
        "fitmap" => fitmap_cmd(opts),
        "dock" => dock_cmd(opts),
        "figure" => figure_cmd(opts),
        "inspect" => inspect(opts),
        "info" => info(opts),
        "setup" => setup(opts),
        other => Err(anyhow!("unknown command `{other}` (see tmv --help)")),
    }
}

/// Runs a `tmv` command in-process for `tmv mcp` / `job-worker` without writing anything to stdout.
pub(crate) fn exec_for_mcp(cmd: &str, args: &[String]) -> Result<Value> {
    init_runtime();
    let opts = Opts::parse_for(cmd, args)?;
    if !matches!(cmd, "sta" | "denoise" | "fitmap" | "ncc" | "dock" | "seeds" | "pyramid-check") {
        if let Some(extra) = opts.more.first() {
            bail!("unexpected argument `{extra}` (one input at a time)");
        }
    }
    let started = Instant::now();
    let _turn = if needs_gpu(cmd) {
        acquire_gpu_turn_checked(cmd, true)?
    } else {
        None
    };
    let mut v = dispatch(cmd, &opts)?;
    let status_ok = v.get("needsChoice").and_then(Value::as_bool) != Some(true)
        && v.get("code").and_then(Value::as_str) != Some("RENDERER_UNAVAILABLE");
    if let Value::Object(o) = &mut v {
        let mut head = serde_json::Map::new();
        head.insert("ok".into(), json!(status_ok));
        head.insert("command".into(), json!(o.remove("command").unwrap_or_else(|| json!(cmd))));
        head.insert("version".into(), json!(VERSION));
        head.insert("seconds".into(), json!((started.elapsed().as_secs_f64() * 10.0).round() / 10.0));
        head.extend(std::mem::take(o));
        v = Value::Object(head);
    }
    Ok(v)
}

fn fail(cmd: &str, e: &anyhow::Error, file: Option<PathBuf>) -> i32 {
    let msg = format!("{e:#}");
    eprintln!("tmv {cmd}: {msg}");
    let mut v = json!({ "ok": false, "command": cmd, "version": VERSION, "error": msg });
    if let Some(h) = hint(&msg) {
        v["hint"] = json!(h);
    }
    emit(&v, file);
    1
}

/// What to do about the common errors, for whoever reads the JSON.
fn hint(msg: &str) -> Option<&'static str> {
    if msg.contains("像素大小和电压") {
        Some("pass the pixel size of the raw data and the acceleration voltage: --pixel <Å> --kv <kV>")
    } else if msg.contains("像素大小") || msg.contains("pixel size") {
        Some("pass the pixel size of the raw data with --pixel <Å>")
    } else if msg.contains("电压") {
        Some("pass the acceleration voltage with --kv <kV>")
    } else if msg.contains("MemBrain") || msg.contains("membrane model") {
        Some("download a MemBrain-seg checkpoint (.ckpt) from https://github.com/teamtomo/membrain-seg, then: tmv setup --membrane <file.ckpt>")
    } else if msg.contains("倾转角") {
        Some("put the .mdoc (or IMOD .tlt/.rawtlt) with the same name beside the tilt series")
    } else {
        None
    }
}

/// Where the result of `cmd` is saved: beside the input (`INPUT.tmv.json`,
/// `tmv.json` in a folder), but `tmv sta` saves `<out>/sta.tmv.json`, as its
/// input may be a tilt series whose `.tmv.json` `tmv tomo` wrote. `tmv tomo`
/// with a purpose other than display adds it (`INPUT.sta.tmv.json`,
/// `INPUT.survey.tmv.json`), so the results for one stack do not overwrite
/// each other.
fn result_file(cmd: &str, o: &Opts) -> Option<PathBuf> {
    if matches!(cmd, "iso" | "mol" | "fitmap" | "dock" | "autoseg" | "seg-learn" | "seg-apply" | "seg-eval" | "ncc" | "figure" | "info" | "inspect" | "setup" | "view" | "wedge" | "motion" | "recon") {
        return None;
    }
    let input = o.input.as_deref()?;
    if cmd == "sta" {
        if let Ok(out) = sta_out(o, input) {
            return Some(out.join("sta.tmv.json"));
        }
    }
    let p = Path::new(input);
    let purpose = match (cmd, o.get("for")) {
        ("tomo", Some("sta" | "averaging")) => ".sta",
        ("tomo", Some("survey" | "quick")) => ".survey",
        _ => "",
    };
    Some(if p.is_dir() { p.join("tmv.json") } else { PathBuf::from(format!("{input}{purpose}.tmv.json")) })
}

/// Prints the result and saves it to `file`.
fn emit(v: &Value, file: Option<PathBuf>) {
    let text = serde_json::to_string_pretty(v).unwrap_or_default();
    println!("{text}");
    let _ = std::io::stdout().flush();
    if let Some(file) = file {
        if let Some(dir) = file.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let _ = std::fs::write(file, text + "\n");
    }
}

/// Command-line options: one input path and `--key value` pairs.
#[derive(Default)]
struct Opts {
    input: Option<String>,
    /// Further inputs (only `tmv sta` takes them).
    more: Vec<String>,
    named: Vec<(String, Option<String>)>,
}

impl Opts {
    fn is_bool_flag(cmd: &str, flag: &str) -> bool {
        if flag == "--sam" {
            return cmd == "setup";
        }
        matches!(
            flag,
            "--fresh"
                | "--auto"
                | "--kinds"
                | "--membranes"
                | "--only"
                | "--rh-guard"
                | "--no-recal"
                | "--no-halves"
                | "--bright"
                | "--cap"
                | "--atoms"
                | "--autoseg"
                | "--fitmap"
                | "--panorama"
                | "--legend"
                | "--no-legend"
                | "--no-bar"
                | "--transparent"
                | "--force-level"
                | "--dry-run"
                | "--no-membrain"
                | "--merge-into-labels"
                | "--capabilities"
                | "--strict"
                | "--single"
                | "--self-wiener"
                | "--halves"
                | "--no-gpu-init"
                | "--inline"
                | "--high-precision"
                | "--no-high-precision"
                | "--no-auto-pyramid-volumes"
                | "--require-pyramid-volumes"
                | "--pick-only"
                | "--phase-flip"
                | "--no-phase-flip"
                | "--ctf3d"
                | "--non-negative"
        )
    }

    #[cfg(test)]
    fn parse(args: &[String]) -> Result<Opts> {
        Self::parse_for("", args)
    }

    fn parse_for(cmd: &str, args: &[String]) -> Result<Opts> {
        let mut o = Opts::default();
        let mut it = args.iter().peekable();
        while let Some(a) = it.next() {
            if let Some(k) = a.strip_prefix("--") {
                let (k, v) = match k.split_once('=') {
                    Some((k, v)) => (k.to_string(), Some(v.to_string())),
                    None if Self::is_bool_flag(cmd, a.as_str()) => (k.to_string(), None),
                    None => (k.to_string(), Some(it.next().cloned().with_context(|| format!("{a} needs a value"))?)),
                };
                o.named.push((k, v));
            } else {
                let p = Path::new(a);
                // Absolute, so the paths saved in project files stay valid.
                let abs = std::fs::canonicalize(p).with_context(|| format!("{a}: no such file or folder"))?.to_string_lossy().into_owned();
                if o.input.is_none() {
                    o.input = Some(abs);
                } else {
                    o.more.push(abs);
                }
            }
        }
        Ok(o)
    }

    fn signed_f32(&self, key: &str) -> Result<Option<f32>> {
        self.get(key)
            .map(|s| s.parse::<f32>().ok().filter(|v| v.is_finite()).with_context(|| format!("--{key}: `{s}` is not a finite number")))
            .transpose()
    }

    fn input(&self) -> Result<&str> {
        self.input.as_deref().context("give the input file or folder")
    }

    fn get(&self, key: &str) -> Option<&str> {
        self.named.iter().rev().find(|(k, _)| k == key).and_then(|(_, v)| v.as_deref())
    }

    fn get_all(&self, key: &str) -> Vec<&str> {
        self.named
            .iter()
            .filter(|(k, _)| k == key)
            .filter_map(|(_, v)| v.as_deref())
            .collect()
    }

    fn flag(&self, key: &str) -> bool {
        self.named.iter().any(|(k, _)| k == key)
    }

    fn number(&self, key: &str) -> Result<Option<f64>> {
        self.get(key)
            .map(|s| s.parse::<f64>().ok().filter(|v| *v > 0.0).with_context(|| format!("--{key}: `{s}` is not a positive number")))
            .transpose()
    }
}

/// Whether a progress report is printed, given the last one printed
/// (`(stage, tenth of the stage done)`, `since` ago). On a terminal: every
/// 200 ms and when the stage changes. In a log: when the step changes ("第 2/8
/// 步 · …" up to the dot), at the end of a stage, when a stage's text changes
/// (the next round) or another tenth of it is done, at most every 3 s, and at
/// least every 20 s. (Counting only 20 s apart showed a round's first tick over
/// and over when the work before it took longer than the rest of the round.)
fn due(tty: bool, last: (&str, usize), since: Duration, stage: &str, done: usize, total: usize) -> bool {
    if tty {
        return since > Duration::from_millis(200) || last.0 != stage;
    }
    let tenth = if total > 0 { done * 10 / total } else { 0 };
    let step = stage.split(" · ").next().unwrap_or(stage);
    let last_step = last.0.split(" · ").next().unwrap_or(last.0);
    last_step != step
        || (done == total && total > 1 && last.1 != 10)
        || (since >= Duration::from_secs(3) && (last.0 != stage || tenth != last.1))
        || since > Duration::from_secs(20)
}

/// Progress on stderr: on a terminal one updating line, otherwise (logs)
/// lines as `due` says.
struct Progress {
    start: Instant,
    tty: bool,
    last: Mutex<(String, usize, Instant)>,
}

impl Progress {
    fn new() -> Progress {
        Progress { start: Instant::now(), tty: std::io::stderr().is_terminal(), last: Mutex::new((String::new(), usize::MAX, Instant::now())) }
    }

    fn report(&self, stage: &str, done: usize, total: usize) {
        let tenth = if total > 0 { done * 10 / total } else { 0 };
        let mut last = self.last.lock().unwrap();
        let line = if total > 1 { format!("{stage} {done}/{total}") } else { stage.to_string() };
        let t = self.start.elapsed().as_secs_f64();
        if !due(self.tty, (&last.0, last.1), last.2.elapsed(), stage, done, total) {
            return;
        }
        if self.tty {
            eprint!("\r\x1b[2K[{t:7.1} s] {line}");
        } else {
            eprintln!("[{t:7.1} s] {line}");
        }
        *last = (stage.to_string(), tenth, Instant::now());
    }

    fn done(&self) {
        if self.tty {
            eprintln!();
        }
    }
}

/// Points CUDA at the libdevice.10.bc shipped beside the binary (the
/// tarball's `cuda/`), unless CUDA_PATH is set.
pub(crate) fn use_bundled_cuda() {
    if std::env::var_os("CUDA_PATH").is_some() {
        return;
    }
    let Some(dir) = std::env::current_exe().ok().and_then(|e| std::fs::canonicalize(e).ok()).and_then(|e| e.parent().map(Path::to_path_buf)) else { return };
    for d in [dir.join("cuda"), dir.join("../lib/tmv/cuda"), dir.join("../cuda")] {
        if d.join("nvvm/libdevice/libdevice.10.bc").is_file() {
            std::env::set_var("CUDA_PATH", d);
            return;
        }
    }
}

/// Runs `f` without the panic messages of backends that fail to start
/// (probing CUDA without a driver panics inside its library).
fn quiet<T>(f: impl FnOnce() -> T) -> T {
    if std::env::var_os("TMV_DEBUG").is_some() {
        return f();
    }
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let r = f();
    std::panic::set_hook(hook);
    r
}

/// The GPU found (Vulkan, CUDA, … see `tmv_sam::backends`), or None.
fn gpu() -> Option<&'static (burn::tensor::Device, &'static str)> {
    quiet(crate::ctf_gpu::device)
}

/// This job's turn on the GPU: two jobs at once on one GPU run it out of
/// memory. Acquires cross-process physical-card flock BEFORE initializing Burn/GPU
/// (preventing VRAM/context leaks while waiting), writes holder metadata for
/// diagnostics, and fails CLOSED on lock errors (`E_GPU_LOCK_ERROR`).
pub(crate) struct GpuTurn {
    _files: Vec<std::fs::File>,
    holder_paths: Vec<PathBuf>,
    card: Option<String>,
}
impl Drop for GpuTurn {
    fn drop(&mut self) {
        for hp in &self.holder_paths {
            let _ = std::fs::remove_file(hp);
        }
        if let Some(c) = &self.card {
            let mut held = crate::resources::HELD_HERE.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(i) = held.iter().position(|h| h == c) {
                held.remove(i);
            }
        }
    }
}

/// Checks whether this host has a GPU configured WITHOUT initializing a Burn GPU context.
fn gpu_likely_present_without_init() -> bool {
    if std::env::var("TMV_GPU")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("cpu"))
    {
        return false;
    }
    if cfg!(target_os = "macos") {
        return true;
    }
    !crate::resources::discover().is_empty()
        || Path::new("/dev/nvidiactl").exists()
        || Path::new("/dev/dxg").exists()
}

pub(crate) fn gpu_turn() -> Option<GpuTurn> {
    acquire_gpu_turn_checked("cli", true).ok().flatten()
}

#[allow(dead_code)]
pub(crate) fn try_acquire_gpu_turn_nonblocking(label: &str) -> Result<Option<GpuTurn>> {
    acquire_gpu_turn_checked(label, false)
}

pub(crate) fn acquire_gpu_turn_checked(label: &str, blocking: bool) -> Result<Option<GpuTurn>> {
    if !gpu_likely_present_without_init() {
        return Ok(None);
    }
    if std::env::var_os("TMV_GPU_SHARE").is_some() {
        return Ok(None);
    }
    let mask = std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default();
    let first = mask.split(',').next().unwrap_or("");
    let devices = crate::resources::discover();
    let selected = devices
        .iter()
        .find(|g| first == g.uuid || first == g.index.to_string())
        .or_else(|| devices.first());
    let mut names = vec![];
    if let Some(g) = selected {
        names.push(format!(
            "tifmrcview-gpu-{}.lock",
            g.uuid.chars().filter(char::is_ascii_alphanumeric).collect::<String>()
        ));
        names.push(format!("tifmrcview-gpu-{}.lock", g.index));
        if g.index == 0 {
            names.push("tifmrcview-gpu.lock".into());
        }
    } else {
        let which: String = mask.chars().filter(char::is_ascii_alphanumeric).collect();
        names.push(if which.is_empty() {
            "tifmrcview-gpu.lock".into()
        } else {
            format!("tifmrcview-gpu-{which}.lock")
        });
    }
    names.sort();
    names.dedup();

    let mut files = vec![];
    let mut holder_paths = vec![];
    for name in &names {
        let lock_path = std::env::temp_dir().join(name);
        let holder_path = std::env::temp_dir().join(format!("{name}.holder.json"));
        let f = take_turn_checked(&lock_path, &holder_path, blocking, &|| {
            eprintln!("等待该 GPU 的已有任务释放资源");
        })?;
        let holder = json!({
            "pid": std::process::id(),
            "label": label,
            "jobId": std::env::var("TMV_JOB_ID").ok(),
            "acquiredUtcS": std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        });
        let _ = crate::artifacts::atomic_write_json(&holder_path, &holder, false);
        files.push(f);
        holder_paths.push(holder_path);
    }
    let card = selected.map(|g| g.uuid.clone());
    if let Some(c) = &card {
        crate::resources::HELD_HERE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(c.clone());
    }
    Ok(Some(GpuTurn {
        _files: files,
        holder_paths,
        card,
    }))
}

fn take_turn_checked(
    path: &Path,
    holder_path: &Path,
    blocking: bool,
    waiting: &dyn Fn(),
) -> Result<std::fs::File> {
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)
        .or_else(|_| std::fs::File::open(path))
        .map_err(|e| anyhow!("E_GPU_LOCK_ERROR: cannot open GPU lock `{}`: {e}", path.display()))?;
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(std::fs::TryLockError::WouldBlock) => {
            if !blocking {
                let who = std::fs::read_to_string(holder_path).unwrap_or_else(|_| "unknown holder".into());
                bail!("E_GPU_BUSY: GPU lock `{}` is held by {}", path.display(), who.trim());
            }
            waiting();
            if let Some(cancel) = std::env::var_os("TMV_CANCEL_FILE") {
                loop {
                    if Path::new(&cancel).exists() || crate::jobs::CLI_CANCEL.load(std::sync::atomic::Ordering::SeqCst) {
                        bail!("E_CANCELLED: cancelled while waiting for GPU lock");
                    }
                    if file.try_lock().is_ok() {
                        return Ok(file);
                    }
                    std::thread::sleep(Duration::from_millis(200));
                }
            } else {
                file.lock()
                    .map_err(|e| anyhow!("E_GPU_LOCK_ERROR: failed to acquire GPU lock `{}`: {e}", path.display()))?;
                Ok(file)
            }
        }
        Err(e) => bail!("E_GPU_LOCK_ERROR: failed to lock `{}`: {e}", path.display()),
    }
}

/// The GPU (CPU with a warning when there is none).
fn device() -> (&'static burn::tensor::Device, &'static str) {
    static CPU: std::sync::OnceLock<burn::tensor::Device> = std::sync::OnceLock::new();
    match gpu() {
        Some((dev, name)) => {
            eprintln!("GPU: {name}");
            (dev, name)
        }
        None => {
            eprintln!("warning: no GPU found (driver missing?), computing on the CPU — this can take many hours");
            (CPU.get_or_init(|| crate::classify::device().0), "CPU")
        }
    }
}

fn open_image(path: &str) -> Result<std::sync::Arc<OpenImage>> {
    Ok(OpenImage::new(1, formats::open(Path::new(path)).with_context(|| format!("cannot open {path}"))?, 256 << 20))
}

fn ext(path: &str) -> String {
    Path::new(path).extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default()
}

/// The options of this run that the same run with another choice needs
/// again: where the results go and the pixel size the files do not say.
fn again(o: &Opts, out: &Path) -> String {
    let mut s = String::new();
    if o.get("out").is_some() {
        s += &format!(" --out {}", out.display());
    }
    if let Some(p) = o.get("pixel") {
        s += &format!(" --pixel {p}");
    }
    s
}

/// Makes sure the pixel size of the tomogram or tilt series `path` is known
/// for `cmd`: the file's own (header or mdoc) always wins; for a file that
/// does not say it, `--pixel` is remembered for it (`tomo::output::set_pixel`),
/// and without `--pixel` this is an error. Returns the pixel size in Å.
fn require_pixel(cmd: &str, path: &str, img: &std::sync::Arc<OpenImage>, pixel: Option<f64>) -> Result<f64> {
    use crate::tomo::output::{pixel_known, set_pixel};
    match (pixel_known(img), pixel) {
        (Some(known), given) => {
            if let Some(g) = given.filter(|g| (g - known).abs() > 0.01 * known) {
                eprintln!("tmv {cmd}: {path} says its pixel size is {known:.4} Å, not the {g} Å of --pixel: the file's value is used");
            }
            Ok(known)
        }
        (None, Some(g)) => {
            set_pixel(path, Some(g));
            Ok(g)
        }
        (None, None) => bail!("{path} does not say its pixel size (the header has 0 or 1): pass it with --pixel <Å>"),
    }
}

/// The tilt angles found beside a stack (mdoc, .tlt, .rawtlt) when there
/// is one per section.
fn has_tilts(path: &str, nz: usize) -> bool {
    nz >= 3 && crate::tomo::geometry::metadata(path, nz).map(|m| m.angles.len() == nz).unwrap_or(false)
}

/// `tmv run`: picks the command for what the input is.
fn run(o: &Opts) -> Result<Value> {
    let input = o.input()?;
    let (cmd, why) = if Path::new(input).is_dir() && crate::tomo::session::scan(input).is_ok_and(|s| !s.series.is_empty()) {
        ("tomo", "a folder of tilt series")
    } else if Path::new(input).is_dir() {
        ("spa", "a folder of micrographs or movies")
    } else if ext(input) == "mdoc" {
        ("tomo", "a SerialEM .mdoc of a tilt series")
    } else {
        let img = open_image(input)?;
        let nz = img.info().size_z;
        if has_tilts(input, nz) {
            ("tomo", "a tilt series (tilt angles found beside it)")
        } else {
            // Non-destructive default: never silently overwrite manual `.labels.tif` via `membranes`.
            ("denoise", if nz >= 16 { "a 3D tomogram (routed to non-destructive IcoSym-3D denoising)" } else { "an image or stack" })
        }
    };
    eprintln!("tmv run: {why} → tmv {cmd}");
    let mut v = match cmd {
        "spa" => spa(o)?,
        "tomo" => tomo(o)?,
        "membranes" => membranes(o)?,
        _ => denoise(o)?,
    };
    v["command"] = json!(cmd);
    v["detected"] = json!(why);
    Ok(v)
}

/// `tmv tomo`: motion correction (from an mdoc), then the one-click
/// reconstruction of `tomo::auto` for the chosen purpose.
fn tomo(o: &Opts) -> Result<Value> {
    use crate::tomo::{auto, dataset::Dataset};
    let input = o.input()?;
    let purpose = match o.get("for").unwrap_or("display") {
        "display" | "show" | "presentation" => auto::Purpose::Display,
        "sta" | "averaging" => auto::Purpose::Sta,
        "survey" | "quick" => auto::Purpose::Survey,
        p => bail!("--for {p}: use display, sta or survey"),
    };
    // --steps align,icosym,n2n,wedge,flat (or none): the steps of 「三维重构」 instead.
    let mut purpose = match o.get("steps") {
        Some(list) => auto::Purpose::Custom(auto::Steps::parse(list)?),
        None => purpose,
    };
    if let Some(dm) = o.get("denoise") {
        let method = match dm {
            "icosym" | "icosym3d" | "icosym-3d" => auto::DenoiseMethod::IcoSym,
            "n2n" | "noise2noise" => auto::DenoiseMethod::N2n,
            other => bail!("--denoise {other}: use icosym or n2n"),
        };
        let mut st = purpose.steps();
        st.denoise = true;
        st.denoise_method = method;
        purpose = auto::Purpose::Custom(st);
    }
    let denoise_model = o
        .get("denoise-model")
        .map(|p| std::fs::canonicalize(p).with_context(|| format!("--denoise-model {p}: not found")).map(|p| p.to_string_lossy().into_owned()))
        .transpose()?;
    let pixel = o.number("pixel")?;
    let progress = Progress::new();
    let report = |s: &str, i: usize, n: usize| progress.report(s, i, n);
    // A folder: every tilt series in it, first the quick pass (movies,
    // a look at the views, alignment, a quick tomogram), then the
    // tomograms asked for of the series worth it.
    if Path::new(input).is_dir() {
        use crate::tomo::session;
        let (dev, backend) = device();
        let mut s = session::prepare(dev, input, &[], &report, &|| {})?;
        progress.done();
        if purpose != auto::Purpose::Survey {
            s = session::finish(dev, input, purpose, &[], &report, &|| {})?;
            progress.done();
        }
        let mut v = serde_json::to_value(&s)?;
        v["backend"] = json!(backend);
        return Ok(v);
    }
    let mut motion = Value::Null;
    let stack = if ext(input) == "mdoc" {
        let stem = input.strip_suffix(".mdoc").unwrap_or(input);
        let stem = stem.strip_suffix(".mrc").unwrap_or(stem);
        let output = format!("{stem}.mrc");
        crate::motion::begin();
        let req = crate::motion::series::SeriesReq { mdoc: input.into(), folder: None, output, params: Default::default(), drop_tilts: true, fresh: false, preview: purpose != auto::Purpose::Sta };
        let r = crate::motion::series::run(&req, &report)?;
        progress.done();
        let Some(path) = r.path.clone() else { bail!("no movies found beside the mdoc") };
        if r.angles.len() < 3 {
            bail!("fewer than 3 tilts found: cannot reconstruct");
        }
        motion = json!({ "stack": path, "even": r.even, "odd": r.odd, "tilts": r.angles.len(), "warnings": r.warnings });
        path
    } else {
        input.to_string()
    };
    let img = crate::tomo::pipeline::open(&stack)?;
    let info = img.info();
    let px = require_pixel("tomo", &stack, &img, pixel)?;
    let mut d = Dataset::open(&info.path, info.size_z, Some(px))?;
    drop(img);
    // Membranes only when asked for (--membranes): they take longer than everything else together.
    if o.flag("membranes") && crate::membrane::model_path().is_none() {
        eprintln!("note: no MemBrain-seg model set, membranes are skipped (tmv setup --membrane <file.ckpt>)");
    }
    let (dev, backend) = device();
    let req = auto::AutoReq { pixel_a: pixel, purpose, fresh: o.flag("fresh"), membranes: o.flag("membranes"), denoise_model, high_precision: !o.flag("no-high-precision") };
    if let Some(pair) = crate::tomo::dual::detect_pair(Path::new(&d.stack)) {
        let a_str = pair.axis_a.to_string_lossy().into_owned();
        let b_str = pair.axis_b.to_string_lossy().into_owned();
        let img_a = crate::tomo::pipeline::open(&a_str)?;
        let px_a = require_pixel("tomo", &a_str, &img_a, pixel)?;
        let mut da = Dataset::open(&img_a.info().path, img_a.info().size_z, Some(px_a))?;
        drop(img_a);
        let img_b = crate::tomo::pipeline::open(&b_str)?;
        let px_b = require_pixel("tomo", &b_str, &img_b, pixel)?;
        let mut db = Dataset::open(&img_b.info().path, img_b.info().size_z, Some(px_b))?;
        drop(img_b);
        let r = crate::ctf_gpu::guarded(|| crate::tomo::dual::run_dual_auto(dev, &mut da, &mut db, &req, &report))??;
        progress.done();
        let mut v = serde_json::to_value(&r)?;
        if let Value::Object(o) = &mut v {
            o.remove("ms");
        }
        v["backend"] = json!(backend);
        v["dualAxis"] = json!(true);
        v["dataset"] = json!(crate::tomo::dataset::path_for(&da.stack));
        return Ok(v);
    }
    let r = crate::ctf_gpu::guarded(|| auto::run(dev, &mut d, &req, &report))??;
    progress.done();
    let mut v = serde_json::to_value(&r)?;
    if let Value::Object(o) = &mut v {
        o.remove("ms");
    }
    // The app's note points at its own advanced settings; say it for here.
    if let Some(note) = &r.note {
        if note.contains("没有可用的 GPU") {
            v["note"] = json!("missing-wedge filling was not run: it needs a GPU (run tmv on a computer with one, or over SSH on a server)");
        } else if note.contains("缺失楔") {
            let hours = note.split("约需").nth(1).and_then(|t| t.trim().split(' ').next()).unwrap_or("?");
            v["note"] = json!(format!("missing-wedge filling skipped: this GPU would need about {hours} h for it (a faster GPU does it automatically)"));
        }
    }
    v["backend"] = json!(backend);
    v["dataset"] = json!(crate::tomo::dataset::path_for(&d.stack));
    if !motion.is_null() {
        v["motion"] = motion;
    }
    if let Some(labels) = &r.labels {
        let summary = format!("{}.membranes.json", labels.strip_suffix(".labels.tif").unwrap_or(labels));
        if let Ok(s) = std::fs::read(&summary).map_err(anyhow::Error::from).and_then(|b| Ok(serde_json::from_slice::<Value>(&b)?)) {
            v["membranes"] = json!({
                "summary": summary,
                "vesiclesCsv": s["vesiclesCsv"],
                "vesicles": s["vesicles"].as_array().map_or(0, Vec::len),
                "microtubules": s["microtubules"].as_array().map_or(0, Vec::len),
            });
        }
    }
    v["open"] = json!(r.path);
    Ok(v)
}

/// `tmv recon <stack> --out <out.mrc>`: reconstruct a single tomogram from an
/// already-aligned dataset without modifying the source dataset on disk.
fn recon_cmd(o: &Opts) -> Result<Value> {
    use crate::tomo::{dataset::Dataset, output, pipeline, recon};
    let input = o.input()?;
    let out_path = o.get("out").context("recon requires --out <path.mrc>")?;
    let bin = o.get("bin").map(|s| s.parse::<usize>().context("--bin")).transpose()?.unwrap_or(2);
    crate::tomo::validate_bin(bin)?;
    let method = match o.get("method").unwrap_or("wbp").to_ascii_lowercase().as_str() {
        "wbp" => recon::Method::Wbp,
        "sart" => recon::Method::Sart,
        "sirt" => recon::Method::Sirt,
        m => bail!("--method {m}: use wbp, sart or sirt"),
    };
    let filter = match o.get("filter").unwrap_or("ramp").to_ascii_lowercase().as_str() {
        "ramp" | "ramlak" => recon::Filter::Ramp,
        "cosine" => recon::Filter::Cosine,
        "hamming" => recon::Filter::Hamming,
        f => bail!("--filter {f}: use ramp, cosine or hamming"),
    };
    let iterations = o.get("iterations").map(|s| s.parse::<usize>().context("--iterations")).transpose()?.unwrap_or(match method {
        recon::Method::Wbp => 1,
        recon::Method::Sart => 3,
        recon::Method::Sirt => 15,
    });
    let lambda = o.get("lambda").map(|s| s.parse::<f32>().context("--lambda")).transpose()?.unwrap_or(match method {
        recon::Method::Sart => 0.5,
        _ => 1.0,
    });
    let z_offset = o.get("z-offset").map(|s| s.parse::<f64>().context("--z-offset")).transpose()?.unwrap_or(0.0);
    let y_slope = o.get("y-slope").map(|s| s.parse::<f64>().context("--y-slope")).transpose()?.unwrap_or(0.0);
    let backend_req = o.get("backend").unwrap_or("auto").to_string();
    let ctf_3d = o.flag("ctf3d");
    let non_negative = o.flag("non-negative");
    let pixel = o.number("pixel")?;

    let img = pipeline::open(input)?;
    let info = img.info();
    let px = require_pixel("recon", input, &img, pixel)?;
    let d = Dataset::open(&info.path, info.size_z, Some(px))?;
    let Some(a) = d.alignment.clone() else { bail!("dataset has no tilt alignment yet") };
    let thickness = o.get("thickness").map(|s| s.parse::<usize>().context("--thickness")).transpose()?.unwrap_or_else(|| {
        d.tomograms.first().map(|t| ((t.thickness as f64) * (t.bin as f64) / (bin as f64)).round() as usize).unwrap_or(256)
    });
    let phase_flip = if o.flag("no-phase-flip") {
        false
    } else if o.flag("phase-flip") || ctf_3d {
        true
    } else {
        d.ctf.is_some()
    };
    let flip = if phase_flip {
        Some(d.ctf.as_ref().context("CTF not fitted (pass --no-phase-flip to skip)")?.clone())
    } else {
        None
    };
    if ctf_3d && method != recon::Method::Wbp {
        bail!("--ctf3d is only supported with --method wbp");
    }
    let params = recon::Params {
        thickness,
        method,
        iterations,
        lambda,
        non_negative,
        z_offset,
        y_slope,
        filter,
        backend: backend_req,
    };
    output::validate(&img, &a, bin)?;
    if let Some(parent) = Path::new(out_path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let progress = Progress::new();
    let report = |s: &str, i: usize, n: usize| progress.report(s, i, n);
    let now = Instant::now();
    let (stack, w, h, angles) = output::aligned(&img, &a, bin, 0, 0, &|i, n| report("对齐叠层", i, n))?;
    let mut out = output::VolumeFile::create(out_path, [w, h, thickness], px * bin as f64)?;
    let how = pipeline::Build {
        alignment: &a,
        bin,
        params: &params,
        ctf: flip.as_ref().map(|c| (c, &d.optics, px)),
        ctf_3d,
    };
    let backend = pipeline::build(
        &how,
        stack,
        w,
        h,
        &angles,
        &mut |y0, n, z0, nz, block| out.write_block(y0, n, z0, nz, block),
        &|label, i, n| report(&format!("重构{label}"), i, n),
    )?;
    out.finish()?;
    progress.done();
    Ok(json!({
        "path": out_path,
        "backend": backend,
        "dims": [w, h, thickness],
        "pixelA": px * bin as f64,
        "bin": bin,
        "method": format!("{:?}", method).to_lowercase(),
        "phaseFlip": phase_flip,
        "ctf3d": ctf_3d,
        "ms": now.elapsed().as_secs_f64() * 1e3,
    }))
}

/// `--out`, else the project's `4_sta/` for a tomogram of a new project (or
/// a raw tilt series of one: `tmv sta` first makes its tomogram there), else
/// `<stem>_sta` beside the first input (old flat project, or a tomogram from elsewhere).
fn sta_out(o: &Opts, first: &str) -> Result<PathBuf> {
    if let Some(d) = o.get("out") {
        return std::path::absolute(d).with_context(|| format!("--out {d}"));
    }
    // A tilt series not yet processed (no dataset beside it, none of an old
    // flat project) belongs to a new project: its tomogram goes to `2_tomograms/`.
    let series = if ext(first) == "mdoc" {
        Some(format!("{}.mrc", first.strip_suffix(".mdoc").map(|s| s.strip_suffix(".mrc").unwrap_or(s)).unwrap_or(first)))
    } else if auto_sta::dataset_of(first).is_none() && Path::new(first).is_file() && open_image(first).is_ok_and(|img| has_tilts(first, img.info().size_z)) {
        Some(first.to_string())
    } else {
        None
    };
    if let Some(stack) = series.filter(|s| !crate::project_dirs::is_legacy(s)) {
        return Ok(crate::project_dirs::root_of(Path::new(&stack)).join(crate::project_dirs::STA));
    }
    Ok(auto_sta::default_out(first))
}

/// The closing line of `tmv sta` on stderr.
fn sta_summary(r: &crate::sta::project::Report) -> String {
    let map = r.map.as_deref().unwrap_or("average.mrc");
    match (r.resolution_a, r.signal_a) {
        (Some(a), Some(signal)) if r.ctf_limited => format!(
            "tmv sta: done: {a:.1} Å resolution (limited at a zero of the contrast transfer; the two halves agree again behind it, out to about {signal:.0} Å) from {} particles; the average is {map}",
            r.particles
        ),
        (Some(a), _) => format!("tmv sta: done: {a:.1} Å resolution (FSC 0.143 between the two halves) from {} particles; the average is {map}", r.particles),
        (None, _) => format!("tmv sta: done: {} particles averaged, the halves did not agree well enough to give a resolution; the average is {map}", r.particles),
    }
}

/// The stderr line saying a repeating pattern was found in the layers of a drawn surface and used to align, when so.
fn pattern_line(rows_a: f64, inside_a: f64, fold: u64, symmetric: bool) -> String {
    let side = if inside_a < 0.0 { "outside" } else { "inside" };
    let axes = match (fold > 1, symmetric) {
        (true, true) => format!("; it repeats itself {fold} times round: the particles are centred on those axes and the average is made with those turns (C{fold})"),
        (true, false) => format!("; it repeats itself {fold} times round, and the particles are centred on those axes"),
        _ => String::new(),
    };
    format!("tmv sta: found a repeating pattern {:.0} Å {side} the surface (rows {:.0} Å apart) and aligned by it{axes}", inside_a.abs(), rows_a)
}

/// "0 and 1", "0, 1 and 3".
fn id_list(ids: &[usize]) -> String {
    match ids {
        [] => String::new(),
        [one] => one.to_string(),
        [rest @ .., last] => format!("{} and {last}", rest.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", ")),
    }
}

/// The stderr line of one trial.
fn trial_line(t: &crate::sta::project::Trial) -> String {
    if t.ok {
        let runs = if t.runs_on() { "; it runs on beyond the box (a line, a layer or an edge)" } else { "" };
        let long = t.elongation.map_or(String::new(), |e| format!(", elongation {e:.2}"));
        format!("tmv sta: card {} as a template: {} particles, agreement {:.4}{long}{runs}", t.card, t.particles, t.strength)
    } else if t.reason.as_deref().is_some_and(|r| r.contains("分不出两群")) {
        format!("tmv sta: card {} as a template: no group of particles stands out", t.card)
    } else {
        format!("tmv sta: card {} as a template: failed ({})", t.card, t.reason.as_deref().unwrap_or("unknown"))
    }
}

/// The English line of a note of `sta::auto`, printed on stderr.
fn sta_note(n: &auto_sta::Note, progress: &Progress) {
    use auto_sta::Note;
    match n {
        Note::NoDataset { tomogram } => eprintln!("warning: no tilt series dataset (*.tomo.json) found for {tomogram}: assuming tilts -60…60"),
        Note::LookMissing { look, tomogram } => eprintln!("tmv sta: the look tomogram {look} of {tomogram} is missing: using the tomogram alone"),
        Note::OlderVersion { tomogram } => eprintln!("tmv sta: {tomogram} was made by an older version: the average will come from the tomogram only (run tmv tomo --for sta again to use the tilt images)"),
        Note::ForLooking { tomogram } => eprintln!("tmv sta: {tomogram} was reconstructed to be looked at: the average will come from the tomogram only (run tmv tomo --for sta to use the tilt images)"),
        Note::CardsStale { why } => eprintln!("tmv sta: making the cards again: {why}"),
        Note::CardsReused { dir } => eprintln!("tmv sta: reusing the cards in {dir} (delete that folder to make them again)"),
        Note::CardsMade { .. } => progress.done(),
        Note::TrialsReused { dir } => eprintln!("tmv sta: reusing the trials in {dir} (delete trials.json to try the cards again)"),
        Note::Trial { trial, reused } => {
            if !reused {
                progress.done();
            }
            eprintln!("{}", trial_line(trial));
        }
        Note::TrialsMade => progress.done(),
        Note::CompareFailed { error } => eprintln!("tmv sta: could not compare the cards ({error}): each is taken for a kind of its own"),
        Note::Marked { clicked, members, size_a } => eprintln!("tmv sta: you marked {clicked} particles; the template is the average of {members} like them (about {size_a:.0} Å across)"),
        Note::Using { card, same, other, dir } => {
            let why = if same.len() > 1 { format!("cards {} show the same particle", id_list(same)) } else { "the card that gives the best average".to_string() };
            eprintln!(
                "tmv sta: using card {} (about {} Å across, {} members; {why}); the other cards are in {dir}/, choose another with --pick N",
                card.id, card.diameter_a, card.members
            );
            if !other.is_empty() {
                eprintln!("tmv sta: something else averages well too (card {}): choose it with --pick N", other.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", "));
            }
        }
    }
}

/// What `tmv sta` does after the cards: nothing (the user chooses), the card
/// the user named, the marks the user made, or (`--auto`, unattended batch
/// runs only) whatever the program picks.
#[derive(Debug, PartialEq)]
enum StaMode {
    Find,
    Pick(usize),
    Points(String),
    /// Every kind of mark (points, lines, surfaces, spheres, painted membranes), as the workspace runs them.
    Marks(String),
    /// Direct verified binary seed handoff (`TMVSEED1`: `tmv sta --seeds seeds.tmvseed`).
    Seeds(String),
    /// A density map (MRC or EM) the user brings as the template.
    Template(String),
    /// The kinds among the particles of a finished average, and (`--keep`) the average of some of them.
    Kinds(Option<Vec<usize>>),
    Auto,
}

fn sta_mode(o: &Opts) -> Result<StaMode> {
    let pick = o.get("pick").map(|s| s.parse::<usize>().with_context(|| format!("--pick: `{s}` is not a card number (0, 1, 2, …)"))).transpose()?;
    let points = o.get("points");
    let marks = o.get("marks");
    let seeds = o.get("seeds");
    let template = o.get("template");
    let auto = o.flag("auto");
    let kinds = o.flag("kinds");
    if o.get("keep").is_some() && !kinds {
        bail!("--keep goes with --kinds (tmv sta --kinds --keep 1,3 …)");
    }
    if [pick.is_some(), points.is_some(), marks.is_some(), seeds.is_some(), template.is_some(), auto, kinds].iter().filter(|b| **b).count() > 1 {
        bail!("--pick, --points, --marks, --seeds, --template, --kinds and --auto exclude each other");
    }
    if kinds {
        return Ok(StaMode::Kinds(o.get("keep").map(crate::sta::placed::parse_keep).transpose()?));
    }
    Ok(match (pick, points) {
        (Some(n), _) => StaMode::Pick(n),
        (_, Some(f)) => StaMode::Points(f.to_string()),
        _ if marks.is_some() => StaMode::Marks(marks.unwrap().to_string()),
        _ if seeds.is_some() => StaMode::Seeds(seeds.unwrap().to_string()),
        _ if template.is_some() => StaMode::Template(template.unwrap().to_string()),
        _ if auto => StaMode::Auto,
        _ => StaMode::Find,
    })
}

/// `tmv sta --marks marks.json`: what the user marked (points, lines,
/// surfaces, spheres, painted membranes), averaged as the workspace's
/// "average what I marked" does (`sta::marks::run_marks`): points make a
/// template, shapes give seeds with their directions. The marks name the
/// tomogram (or its look file) they were made on, which must be among the
/// inputs. `--size small|medium|large` (or the `size` saved with the marks)
/// is the particle size for lines, surfaces and membranes.
fn sta_marks(o: &Opts, file: &str, found: &[auto_sta::Resolved], out: &Path, progress: &Progress, tomograms: Vec<Value>) -> Result<Value> {
    use crate::sta::marks::{run_marks, Mark, Saved};
    let bytes = std::fs::read(file).with_context(|| format!("--marks {file}: cannot read"))?;
    let (marks, saved_size): (Vec<Mark>, Option<String>) = serde_json::from_slice::<Saved>(&bytes)
        .map(|s| (s.marks, s.size))
        .or_else(|_| serde_json::from_slice::<Vec<Mark>>(&bytes).map(|m| (m, None)))
        .with_context(|| format!("--marks {file}: not a marks.json"))?;
    if marks.is_empty() {
        bail!("--marks {file}: no marks in it");
    }
    let size = o.get("size").map(str::to_string).or(saved_size);
    let inputs: Vec<String> = found.iter().map(|f| f.tomogram.clone()).collect();
    let emit = |name: &str, v: Value| match name {
        "sta-progress" => progress.report(v["label"].as_str().unwrap_or(""), v["done"].as_u64().unwrap_or(0) as usize, v["total"].as_u64().unwrap_or(0) as usize),
        "sta-note" => eprintln!("tmv sta: {v}"),
        _ => {}
    };
    let dev = || Ok(device());
    let labels_override = o.get("labels");
    let mut v = crate::sta::paint::with_label_override(labels_override, || {
        run_marks(&inputs, &marks, size.as_deref(), o.flag("only"), Some(&out.to_string_lossy()), &dev, &emit, &|_| String::new())
    })?;
    progress.done();
    if v["pickOnly"] == true {
        eprintln!(
            "tmv sta: pick-only done: {} kept / {} total candidates (report: {})",
            v["found"]["kept"],
            v["found"]["total"],
            v["reportPath"].as_str().unwrap_or("")
        );
        v["marks"] = json!(marks.len());
        v["tomograms"] = json!(tomograms);
        return Ok(v);
    }
    let r = &v["report"];
    let map = r["map"].as_str().unwrap_or("average.mrc");
    match r["resolutionA"].as_f64() {
        Some(a) => eprintln!("tmv sta: done: {a:.1} Å resolution from {} particles; the average is {map}", r["particles"]),
        None => eprintln!("tmv sta: done: {} particles averaged, no resolution from the halves; the average is {map}", r["particles"]),
    }
    if let (Some(rows), Some(inside)) = (r["pattern"]["rowsA"].as_f64(), r["pattern"]["insideA"].as_f64()) {
        eprintln!("{}", pattern_line(rows, inside, r["pattern"]["fold"].as_u64().unwrap_or(1), r["pattern"]["symmetric"].as_bool().unwrap_or(false)));
    }
    if let Value::Object(m) = &mut v {
        m.remove("result");
        m.remove("cards");
        m.remove("trials");
        m.remove("chosen");
    }
    v["marks"] = json!(marks.len());
    v["tomograms"] = json!(tomograms);
    v["open"] = v["report"]["map"].clone();
    Ok(v)
}

/// `tmv sta --seeds <path>.tmvseed`: direct verified seed injection (`TMVSEED1`) with
/// polar search cone enforcement (`<= 60°` default) and post-alignment `flip_audit`.
fn sta_seeds(o: &Opts, seed_file: &str, found: &[auto_sta::Resolved], out: &Path, progress: &Progress, tomograms: Vec<Value>) -> Result<Value> {
    let inputs: Vec<String> = found.iter().map(|f| f.tomogram.clone()).collect();
    let emit = |name: &str, v: Value| match name {
        "sta-progress" => progress.report(
            v["label"].as_str().unwrap_or(""),
            v["done"].as_u64().unwrap_or(0) as usize,
            v["total"].as_u64().unwrap_or(0) as usize,
        ),
        "sta-note" => eprintln!("tmv sta: {v}"),
        _ => {}
    };
    let polar_cone = o.number("polar-cone")?;
    let max_particles = o.get("max-particles").map(|s| s.parse::<usize>().context("--max-particles")).transpose()?;
    let mut v = crate::sta::seeds::run_seeds(
        &inputs,
        Path::new(seed_file),
        o.get("size"),
        polar_cone,
        max_particles,
        Some(&out.to_string_lossy()),
        &emit,
        &|_| String::new(),
    )?;
    progress.done();
    let r = &v["report"];
    let map = r["map"].as_str().unwrap_or("average.mrc");
    match r["resolutionA"].as_f64() {
        Some(a) => eprintln!("tmv sta: done: {a:.1} Å resolution from {} particles (inputSeeds={}, usedSeeds={}); average: {map}", r["particles"], v["inputSeeds"], v["usedSeeds"]),
        None => eprintln!("tmv sta: done: {} particles averaged (inputSeeds={}, usedSeeds={}); average: {map}", r["particles"], v["inputSeeds"], v["usedSeeds"]),
    }
    if let Some(w) = v["flipAudit"]["warning"].as_str() {
        eprintln!("tmv sta: WARNING: {w}");
    }
    if let Value::Object(m) = &mut v {
        m.remove("result");
    }
    v["tomograms"] = json!(tomograms);
    v["open"] = v["report"]["map"].clone();
    Ok(v)
}

/// `tmv seeds dump <path.tmvseed> [--limit N]`: inspect a canonical `TMVSEED1` binary seed file.
fn parse_multiscale_cfg(o: &Opts) -> Result<crate::sta::multiscale::RunConfig> {
    use crate::sta::multiscale::plan::{CtfFlippedMode, MultiscaleMode, SupplementMode};
    let mut cfg = crate::sta::multiscale::RunConfig::default();
    if let Some(m) = o.get("multiscale") {
        cfg.plan.mode = MultiscaleMode::parse(m)?;
    }
    if let Some(d) = o.get("diam") {
        let s = d.trim();
        let low = s.to_ascii_lowercase();
        let v: f64 = if let Some(num) = low.strip_suffix("nm") {
            num.trim().parse().with_context(|| format!("--diam `{d}` (nm)"))?
        } else if let Some(num) = low.strip_suffix('a').or_else(|| s.strip_suffix('Å')) {
            num.trim().parse::<f64>().with_context(|| format!("--diam `{d}` (Å)"))? * 0.1
        } else {
            s.parse().with_context(|| format!("--diam `{d}` (nm)"))?
        };
        if !v.is_finite() || v < 5.0 || v > 120.0 {
            bail!("--diam `{d}` out of range [5, 120] nm");
        }
        cfg.plan.target_diam_nm = v;
    }
    if let Some(vb) = o.get("verify-band") {
        let parts: Vec<&str> = vb.split(':').collect();
        match parts.as_slice() {
            [lo, hi] => {
                cfg.plan.band_lo_a = lo.parse()?;
                cfg.plan.band_hi_a = hi.parse()?;
            }
            [lo, sel, hi] => {
                cfg.plan.band_lo_a = lo.parse()?;
                cfg.plan.band_sel_a = sel.parse()?;
                cfg.plan.band_hi_a = hi.parse()?;
            }
            _ => bail!("--verify-band `{vb}`: expected lo:hi or lo:sel:hi in Å (e.g. 60:30:14)"),
        }
    }
    if let Some(cf) = o.get("ctf-flipped") {
        cfg.plan.ctf_flipped = CtfFlippedMode::parse(cf)?;
    }
    if let Some(p) = o.get("proposal-look") {
        cfg.plan.proposal_override = Some(std::fs::canonicalize(p)?.to_string_lossy().into_owned());
    }
    if let Some(f) = o.get("fine-raw") {
        cfg.plan.fine_raw_override = Some(std::fs::canonicalize(f)?.to_string_lossy().into_owned());
    }
    if let Some(r) = o.get("bio-roi") {
        cfg.plan.bio_roi_path = Some(std::fs::canonicalize(r)?.to_string_lossy().into_owned());
    }
    if let Some(db) = o.get("deblend") {
        cfg.plan.deblend = !matches!(db.trim().to_ascii_lowercase().as_str(), "off" | "false" | "0");
    }
    if let Some(sp) = o.get("supplement") {
        cfg.plan.supplement = SupplementMode::parse(sp)?;
    }
    if let Some(ram) = o.get("ms-ram-gb") {
        cfg.plan.host_ram_gb = ram.parse()?;
    }
    if let Some(vram) = o.get("ms-vram-gb") {
        cfg.plan.vram_gb = vram.parse()?;
    }
    if let Some(sym) = o.get("symmetry") {
        cfg.symmetry = sym.to_string();
    }
    if let Some(zc) = o.get("min-z-coarse") {
        cfg.min_z_coarse = zc.parse()?;
    }
    if let Some(zl) = o.get("z-lo") {
        cfg.z_lo_threshold = zl.parse()?;
    }
    if let Some(zh) = o.get("z-hi") {
        cfg.z_hi_threshold = zh.parse()?;
    }
    if o.flag("bright") {
        cfg.dark = false;
    }
    if o.flag("force-blob") {
        cfg.force_blob_stage1 = true;
    }
    Ok(cfg)
}

fn resolve_pick_sources(o: &Opts) -> Result<(Vec<String>, Vec<crate::sta::project::Source>, Vec<Option<crate::tomo::dataset::Dataset>>)> {
    let first = o.input.as_deref().ok_or_else(|| anyhow!("usage: tmv pick plan|run <tomogram.mrc>..."))?;
    let mut inputs = vec![first.to_string()];
    inputs.extend(o.more.iter().cloned());
    let mut sources = Vec::with_capacity(inputs.len());
    let mut datasets = Vec::with_capacity(inputs.len());
    let noop = |_: auto_sta::Note| {};
    for inp in &inputs {
        let ds = auto_sta::dataset_of(inp);
        let res = auto_sta::resolve_tomogram(inp, &noop);
        sources.push(res.source());
        datasets.push(ds);
    }
    Ok((inputs, sources, datasets))
}

fn pick_plan_cmd(o: &Opts) -> Result<Value> {
    let cfg = parse_multiscale_cfg(o)?;
    let (_, sources, datasets) = resolve_pick_sources(o)?;
    let plans = crate::sta::multiscale::build_plans(&sources, &datasets, &cfg.plan)?;
    Ok(json!({
        "ok": true,
        "schema": "tmv-multiscale-plan-v1",
        "sources": plans,
    }))
}

fn pick_run_cmd(o: &Opts) -> Result<Value> {
    let cfg = parse_multiscale_cfg(o)?;
    let (inputs, sources, datasets) = resolve_pick_sources(o)?;
    let out_dir = match o.get("out") {
        Some(p) => PathBuf::from(p),
        None => auto_sta::default_out(&inputs[0]).join("multiscale_pick"),
    };
    let tpl_opt = if let Some(tp) = o.get("template") {
        let abs = std::fs::canonicalize(tp).with_context(|| format!("--template {tp}"))?;
        let map = crate::sta::own_map::read(&abs.to_string_lossy())?;
        Some(crate::sta::multiscale::propose::TemplateSpec {
            v: map.v,
            n: map.n,
            voxel_a: map.voxel_a,
            is_dark: None,
        })
    } else {
        None
    };
    let art = crate::sta::multiscale::run_multiscale_picking(&sources, &datasets, tpl_opt.as_ref(), &out_dir, &cfg)?;
    Ok(json!({
        "ok": true,
        "out": out_dir,
        "seedsPath": art.seeds_path,
        "decisionsPath": art.decisions_path,
        "particlesCsvPath": art.particles_csv_path,
        "reportPath": art.report_path,
        "report": art.report,
    }))
}

fn seeds_cmd(o: &Opts) -> Result<Value> {
    let sub = o.input.as_deref().unwrap_or("");
    let (action, path) = if sub == "dump" {
        let p = o.more.first().map(String::as_str).ok_or_else(|| anyhow!("usage: tmv seeds dump <file.tmvseed> [--limit N]"))?;
        ("dump", p)
    } else if !sub.is_empty() {
        ("dump", sub)
    } else {
        bail!("usage: tmv seeds dump <file.tmvseed> [--limit N]");
    };
    let limit = o.get("limit").and_then(|s| s.parse::<usize>().ok()).unwrap_or(20);
    match action {
        "dump" => {
            let sf = crate::sta::seeds::SeedFile::read(Path::new(path))?;
            Ok(sf.dump_summary(limit))
        }
        other => bail!("unknown seeds subcommand `{other}` (use `tmv seeds dump <file.tmvseed>`)"),
    }
}

/// `tmv sta --template map.mrc|.em`: the map the user already has is the
/// template (`sta::review::own_map`), everything like it is found in the
/// inputs (`find_own`) and all that is found is averaged (`average_found`),
/// without stopping, into `<out>/own/`; prints the report as the other routes do.
fn sta_template(map: &str, found: &[auto_sta::Resolved], out: &Path, progress: &Progress, tomograms: Vec<Value>) -> Result<Value> {
    use crate::sta::review;
    let map = std::fs::canonicalize(map).with_context(|| format!("--template {map}: no such file"))?.to_string_lossy().into_owned();
    let inputs: Vec<String> = found.iter().map(|f| f.tomogram.clone()).collect();
    let out_s = out.to_string_lossy().into_owned();
    let emit = |name: &str, v: Value| match name {
        "sta-progress" => progress.report(v["label"].as_str().unwrap_or(""), v["done"].as_u64().unwrap_or(0) as usize, v["total"].as_u64().unwrap_or(0) as usize),
        "sta-note" => eprintln!("tmv sta: {v}"),
        _ => {}
    };
    let dev = || Ok(device());
    let b64 = |_: &[u8]| String::new();
    let own = review::own_map(&inputs, &map, &out_s, &b64).with_context(|| format!("--template {map}"))?;
    if own["assumed"] == true {
        eprintln!("tmv sta: the map does not say its voxel size; the tomogram's is taken");
    }
    review::find_own(&inputs, &out_s, &dev, &emit, &b64)?;
    let dir = review::own_dir(out);
    let mut v = review::average_found(&dir, &dev, &emit, &b64)?;
    progress.done();
    let r = v["report"].clone();
    let shown = r["map"].as_str().unwrap_or("average.mrc");
    match r["resolutionA"].as_f64() {
        Some(a) => eprintln!("tmv sta: done: {a:.1} Å resolution (FSC 0.143 between the two halves) from {} particles; the average is {shown}", r["particles"]),
        None => eprintln!("tmv sta: done: {} particles averaged, the halves did not agree well enough to give a resolution; the average is {shown}", r["particles"]),
    }
    if let (Some(rows), Some(inside)) = (r["pattern"]["rowsA"].as_f64(), r["pattern"]["insideA"].as_f64()) {
        eprintln!("{}", pattern_line(rows, inside, r["pattern"]["fold"].as_u64().unwrap_or(1), r["pattern"]["symmetric"].as_bool().unwrap_or(false)));
    }
    if let Value::Object(m) = &mut v {
        m.remove("result");
        m.remove("cards");
        m.remove("trials");
        m.remove("chosen");
    }
    v["template"] = json!(map);
    v["tomograms"] = json!(tomograms);
    v["open"] = r["map"].clone();
    Ok(v)
}

/// `tmv sta --kinds [--keep 1,3]`: the particles of the finished average in
/// `out` are sorted into kinds (`sta::placed::run_kinds`; kept in
/// `kinds/kinds.json`), listed, and with `--keep` only those kinds are
/// averaged (`run_keep`; the kinds already saved for this average are used).
fn sta_kinds(keep: Option<&[usize]>, found: &[auto_sta::Resolved], out: &Path, progress: &Progress, tomograms: Vec<Value>) -> Result<Value> {
    use crate::sta::placed;
    let inputs: Vec<String> = found.iter().map(|f| f.tomogram.clone()).collect();
    let out_s = out.to_string_lossy().into_owned();
    let emit = |name: &str, v: Value| match name {
        "sta-progress" => progress.report(v["label"].as_str().unwrap_or(""), v["done"].as_u64().unwrap_or(0) as usize, v["total"].as_u64().unwrap_or(0) as usize),
        "sta-note" => eprintln!("tmv sta: {v}"),
        _ => {}
    };
    let b64 = |_: &[u8]| String::new();
    let saved = if keep.is_some() { placed::kinds_saved(&out_s, None, &b64).ok().flatten() } else { None };
    let mut v = match saved {
        Some(v) => v,
        None => {
            let v = placed::run_kinds(&inputs, &out_s, None, &emit, &b64)?;
            progress.done();
            v
        }
    };
    let list = v["kinds"].as_array().cloned().unwrap_or_default();
    if list.is_empty() {
        eprintln!("tmv sta: the particles are all of one kind as far as can be told (no clearly different kinds found)");
    } else {
        eprintln!("tmv sta: {} kinds among {} particles:", list.len(), v["particles"]);
        for k in &list {
            eprintln!("  kind {}: {} particles ({:.0} %), average {}", k["id"], k["count"], 100.0 * k["share"].as_f64().unwrap_or(0.0), k["map"].as_str().unwrap_or(""));
        }
    }
    for k in v["kinds"].as_array_mut().into_iter().flatten() {
        if let Value::Object(m) = k {
            m.remove("png");
        }
    }
    v["tomograms"] = json!(tomograms);
    if let Some(keep) = keep {
        let have: Vec<usize> = list.iter().filter_map(|k| k["id"].as_u64().map(|i| i as usize)).collect();
        if have.is_empty() {
            bail!("--keep: there is only one kind, nothing to choose from");
        }
        if let Some(bad) = keep.iter().find(|k| !have.contains(k)) {
            bail!("--keep: there is no kind {bad} (the kinds are {})", have.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", "));
        }
        let mut kept = placed::run_keep(&inputs, &out_s, None, keep, &emit, &b64)?;
        progress.done();
        let r = kept["report"].clone();
        let shown = r["map"].as_str().unwrap_or("average.mrc");
        match r["resolutionA"].as_f64() {
            Some(a) => eprintln!("tmv sta: done: {a:.1} Å resolution (FSC 0.143 between the two halves) from {} particles of kinds {}; the average is {shown}", r["particles"], keep.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", ")),
            None => eprintln!("tmv sta: done: {} particles averaged, the halves did not agree well enough to give a resolution; the average is {shown}", r["particles"]),
        }
        if kept["fromTiltImages"] == true {
            eprintln!("tmv sta: the first average came from the tilt images and may be sharper; this one is from the tomograms at the same sampling");
        }
        if let Value::Object(m) = &mut kept {
            m.remove("result");
        }
        v["open"] = r["map"].clone();
        v["resolutionA"] = r["resolutionA"].clone();
        v["particles"] = r["particles"].clone();
        v["map"] = r["map"].clone();
        v["kept"] = kept;
    }
    Ok(v)
}

/// The hints shown with a card on stderr; only hints, they never choose.
fn card_hints(c: &crate::sta::project::Card) -> Vec<&'static str> {
    let mut h = vec![];
    if c.likely {
        h.push("likely a particle");
    }
    if c.elongation >= crate::sta::project::ELONGATION {
        h.push("line-like or layer-like");
    }
    h
}

fn card_line(c: &crate::sta::project::Card) -> String {
    let hints = card_hints(c);
    format!("  card {}: about {:.0} Å, {} members{}", c.id, c.diameter_a, c.members, if hints.is_empty() { String::new() } else { format!(" ({})", hints.join(", ")) })
}

/// `tmv sta`: the tomogram of each input (made as `tmv tomo --for sta` does),
/// class-average cards of the blobs in them, then (when the user has chosen:
/// `--pick`, `--points`; or `--auto`) the average of everything that looks
/// like the chosen card (`sta::auto::auto`). Without a choice it stops at the cards.
fn sta(o: &Opts) -> Result<Value> {
    use crate::sta::project as sp;
    let mode = sta_mode(o)?;
    let mut inputs: Vec<String> = o.input.iter().chain(&o.more).cloned().collect();
    if inputs.is_empty() {
        if let StaMode::Seeds(ref seed_file) = mode {
            let sf = crate::sta::seeds::SeedFile::read(Path::new(seed_file))?;
            inputs = sf.sources.into_iter().map(|s| s.path).collect();
        }
    }
    if inputs.is_empty() {
        bail!("give at least one tilt series or tomogram: tmv sta [--pick N | --points marks.json | --marks marks.json | --seeds file.tmvseed | --template map.mrc | --auto] [--out DIR] [--pixel Å] INPUT [MORE …]");
    }
    let out = sta_out(o, &inputs[0])?;
    // Per-invocation picking provenance, exclusion, whitening, and reporting flags.
    {
        use crate::sta::options::{GoldMode, PickOn, PickingOptions, WedgeMode, WhitenMode};
        let mut picking = PickingOptions::default();
        if let Some(po) = o.get("pick-on") {
            match po.trim().to_ascii_lowercase().as_str() {
                "auto" => picking.pick_on = PickOn::Auto,
                "raw" => picking.pick_on = PickOn::Raw,
                "look" => picking.pick_on = PickOn::Look,
                _ => {
                    if inputs.len() > 1 {
                        bail!("E_PICK_SINGLE_ONLY: --pick-on <path> can only be used with a single tomogram; use --pick-on look or pass picking volumes with --raw-dir");
                    }
                    let abs = std::fs::canonicalize(po).with_context(|| format!("--pick-on {po}: no such file"))?;
                    picking.pick_path = Some(abs.to_string_lossy().into_owned());
                }
            }
        }
        if let Some(raw_f) = o.get("raw") {
            if inputs.len() > 1 {
                bail!("E_RAW_SINGLE_ONLY: --raw <file> can only be used with a single tomogram; use --raw-dir <dir> for multi-tomogram runs");
            }
            let abs = std::fs::canonicalize(raw_f).with_context(|| format!("--raw {raw_f}: no such file"))?;
            picking.raw_path = Some(abs.to_string_lossy().into_owned());
        }
        if let Some(raw_d) = o.get("raw-dir") {
            let abs = std::fs::canonicalize(raw_d).with_context(|| format!("--raw-dir {raw_d}: no such directory"))?;
            if !abs.is_dir() {
                bail!("--raw-dir {raw_d}: not a directory");
            }
            picking.raw_dir = Some(abs.to_string_lossy().into_owned());
        }
        if let Some(g) = o.get("gold") {
            picking.gold = GoldMode::parse(g)?;
        }
        if let Some(w) = o.get("wedge") {
            picking.wedge = WedgeMode::parse(w)?;
        }
        if let Some(wh) = o.get("whiten") {
            picking.whiten = WhitenMode::parse(wh)?;
        }
        picking.pick_only = o.flag("pick-only");
        if let Some(rp) = o.get("report") {
            let abs = std::path::absolute(rp).with_context(|| format!("--report {rp}"))?;
            picking.report_path = Some(abs.to_string_lossy().into_owned());
        }
        let mut opts = crate::sta::options::load(&out);
        if opts.picking != picking {
            opts.picking = picking;
            crate::sta::options::save(&out, &opts)?;
        }
    }
    let progress = Progress::new();
    let note = |n: auto_sta::Note| sta_note(&n, &progress);

    // Step 0: a tomogram and its tilt range for each input.
    let mut found: Vec<auto_sta::Resolved> = vec![];
    for input in &inputs {
        let (tomogram, dataset) = if auto_sta::dataset_of(input).is_none() && (ext(input) == "mdoc" || has_tilts(input, open_image(input)?.info().size_z)) {
            eprintln!("tmv sta: {input} is a tilt series → tmv tomo --for sta");
            let mut named = vec![("for".to_string(), Some("sta".to_string()))];
            if let Some(px) = o.get("pixel") {
                named.push(("pixel".into(), Some(px.into())));
            }
            let v = tomo(&Opts { input: Some(input.clone()), more: vec![], named })?;
            let path = v["open"].as_str().context("tmv tomo made no tomogram")?.to_string();
            let d = v["dataset"].as_str().and_then(|f| std::fs::read(f).ok()).and_then(|b| serde_json::from_slice(&b).ok()).or_else(|| auto_sta::dataset_of(&path));
            (path, d)
        } else {
            // A clear companion stands for the tomogram it was made from: averages never come from it.
            let tomogram = auto_sta::raw_of_look(input)?.unwrap_or_else(|| input.clone());
            let dataset = auto_sta::dataset_of(&tomogram);
            if dataset.is_none() {
                require_pixel("sta", input, &open_image(input)?, o.number("pixel")?)?;
            }
            (tomogram, dataset)
        };
        found.push(auto_sta::resolve(input, tomogram, dataset, &note));
    }
    let sources: Vec<sp::Source> = found.iter().map(auto_sta::Resolved::source).collect();
    let tomograms: Vec<Value> = found
        .iter()
        .map(|f| json!({ "input": f.input, "tomogram": f.tomogram, "look": f.look.as_ref().map(|l| &l.path), "tiltsDeg": f.tilts, "tiltsFrom": f.tilts_from }))
        .collect();

    if let StaMode::Find = mode {
        let cards = auto_sta::find(&sources, &out, &|| Ok(device()), &|s, i, n| progress.report(s, i, n), &|_| {}, &note)?;
        progress.done();
        let cards_dir = out.join("cards");
        let tomos: Vec<&str> = found.iter().map(|f| f.tomogram.as_str()).collect();
        let next = format!("tmv sta --pick N{} {}", again(o, &out), tomos.join(" "));
        eprintln!("tmv sta: {} cards made in {}:", cards.len(), cards_dir.display());
        for c in &cards {
            eprintln!("{}", card_line(c));
        }
        eprintln!(
            "tmv sta: nothing is averaged until the user chooses. Look at {}/card_N.mrc (32³ class averages; open in TifMrcView Pro, best on the clear look tomogram), show them to the user and ask which one; then rerun with --pick N ({next}), or --points marks.json for what the user marked. (--auto lets the program choose, for unattended batch runs only.)",
            cards_dir.display()
        );
        return Ok(json!({
            "needsChoice": true,
            "cardsDir": cards_dir,
            "cards": cards.iter().map(card_json).collect::<Vec<_>>(),
            "tomograms": tomograms,
            "next": next,
        }));
    }
    if let StaMode::Kinds(keep) = &mode {
        return sta_kinds(keep.as_deref(), &found, &out, &progress, tomograms);
    }
    if let StaMode::Marks(file) = &mode {
        return sta_marks(o, file, &found, &out, &progress, tomograms);
    }
    if let StaMode::Seeds(file) = &mode {
        return sta_seeds(o, file, &found, &out, &progress, tomograms);
    }
    if let StaMode::Template(map) = &mode {
        return sta_template(map, &found, &out, &progress, tomograms);
    }
    if let StaMode::Points(file) = &mode {
        // The marks the workspace keeps (`marks.json`): its point marks make one template, then the usual template run.
        use crate::sta::marks::{points_of, Mark, Saved};
        let bytes = std::fs::read(file).with_context(|| format!("--points {file}: cannot read"))?;
        let marks: Vec<Mark> = serde_json::from_slice::<Saved>(&bytes).map(|s| s.marks).or_else(|_| serde_json::from_slice::<Vec<Mark>>(&bytes)).with_context(|| format!("--points {file}: not a marks.json"))?;
        let points = points_of(&marks, &inputs, &sources)?;
        let dir = out.join(auto_sta::MARKED);
        let outcome = auto_sta::auto_points(&sources, &points, &out, &|| Ok(device()), &|s, i, n| progress.report(s, i, n), &|_| {}, &note)?;
        progress.done();
        let auto_sta::Outcome::Done(d) = outcome else { bail!("no average") };
        eprintln!("{}", sta_summary(&d.report));
        if let Some(p) = &d.report.pattern {
            eprintln!("{}", pattern_line(p.rows_a, p.inside_a, p.fold as u64, p.symmetric));
        }
        let mut v = serde_json::to_value(&d.report)?;
        v["card"] = card_json(&d.card);
        v["points"] = json!(points.len());
        v["out"] = json!(dir);
        v["tomograms"] = json!(tomograms);
        v["backend"] = json!(d.backend);
        v["open"] = json!(d.report.map);
        return Ok(v);
    }
    let outcome = auto_sta::auto(&sources, if let StaMode::Pick(n) = mode { Some(n) } else { None }, &out, &|| Ok(device()), &|s, i, n| progress.report(s, i, n), &|_| {}, &note)?;
    let cards_dir = out.join("cards");
    let d = match outcome {
        auto_sta::Outcome::Done(d) => d,
        auto_sta::Outcome::NeedsChoice { cards, trials, good, cards_dir } => {
            let tomos: Vec<&str> = found.iter().map(|f| f.tomogram.as_str()).collect();
            let rerun = format!("tmv sta --pick N{} {}", again(o, &out), tomos.join(" "));
            if good.is_empty() {
                eprintln!("tmv sta: no card gave an average as a template: look at {}/card_N.mrc (32³ class averages; open in TifMrcView Pro), then rerun with --pick N: {rerun}", cards_dir.display());
            } else {
                let list: Vec<String> = trials.iter().filter(|t| good.contains(&t.card)).map(|t| format!("card {} (agreement {:.4})", t.card, t.strength)).collect();
                eprintln!(
                    "tmv sta: several kinds of particle give a good average: {}; look at {}/card_N.mrc (32³ class averages; open in TifMrcView Pro), then rerun with --pick N: {rerun}",
                    list.join(", "),
                    cards_dir.display()
                );
            }
            return Ok(json!({
                "needsChoice": true,
                "cardsDir": cards_dir,
                "cards": cards.iter().map(card_json).collect::<Vec<_>>(),
                "trials": trials.iter().map(trial_json).collect::<Vec<_>>(),
                "tomograms": tomograms,
                "next": rerun,
            }));
        }
    };
    progress.done();
    let r = d.report;
    eprintln!("{}", sta_summary(&r));
    if let Some(p) = &r.pattern {
        eprintln!("{}", pattern_line(p.rows_a, p.inside_a, p.fold as u64, p.symmetric));
    }
    let mut v = serde_json::to_value(&r)?;
    if let Value::Object(m) = &mut v {
        // `seconds` (the whole run) says it; `ms` covered only the average.
        m.remove("ms");
    }
    v["diameterFrom"] = json!("card");
    v["card"] = card_json(&d.card);
    v["out"] = json!(out);
    v["cardsDir"] = json!(cards_dir);
    v["trials"] = json!(d.trials.iter().map(trial_json).collect::<Vec<_>>());
    v["tomograms"] = json!(tomograms);
    v["backend"] = json!(d.backend);
    v["open"] = json!(r.map);
    Ok(v)
}

/// The MemBrain-seg model: `--model`, else the one set up.
fn membrane_model(o: &Opts) -> Result<PathBuf> {
    if let Some(m) = o.get("model") {
        let p = std::fs::canonicalize(m).with_context(|| format!("--model {m}: not found"))?;
        std::env::set_var("TMV_MEMBRANE_MODEL", &p);
        return Ok(p);
    }
    crate::membrane::model_path().ok_or_else(|| anyhow!("no MemBrain-seg membrane model set up"))
}

/// `tmv membranes`: membranes, vesicles and microtubules of a tomogram.
fn membranes(o: &Opts) -> Result<Value> {
    let input = o.input()?;
    let model = membrane_model(o)?;
    let out_labels = o.get("out").map(Path::new);
    let allow_merge = o.flag("merge-into-labels");
    let progress = Progress::new();
    let (dev, backend) = device();
    let r = crate::ctf_gpu::guarded(|| {
        crate::membrane::segment_file_to(
            dev,
            &model,
            input,
            out_labels,
            crate::membrane::Pass::Official,
            allow_merge,
            &|s, i, n| progress.report(s, i, n),
        )
    })??;
    progress.done();
    if let Some(note) = &r.note {
        eprintln!("tmv membranes: {note}");
    }
    let diam: Vec<f32> = r.vesicles.iter().map(|v| v.diameter).collect();
    let mut v = json!({
        "image": r.image,
        "labels": r.labels,
        "summary": r.summary,
        "vesiclesCsv": r.vesicles_csv,
        "pixelA": r.pixel_a,
        "shape": r.shape,
        "membraneVoxels": r.voxels,
        "membranePieces": r.components,
        "vesicles": r.vesicles.len(),
        "microtubules": r.microtubules.len(),
        "microtubuleLengthNm": r.microtubules,
        "backend": backend,
        "copies": r.copies,
        "note": r.note,
        "open": r.image,
    });
    if !diam.is_empty() {
        let mut s = diam.clone();
        s.sort_by(f32::total_cmp);
        v["vesicleDiameterNm"] = json!({ "median": s[s.len() / 2], "min": s[0], "max": s[s.len() - 1] });
    }
    Ok(v)
}

/// The SPA project of `input`, with the optics the user gave.
fn spa_project(o: &Opts) -> Result<crate::spa::project::Project> {
    let input = o.input()?;
    if o.flag("fresh") {
        // Start over: motion sums, CTF and particles made before go (strictly guarded).
        let old = std::path::Path::new(input).join(crate::spa::project::DIR);
        if old.join("spa.json").is_file() {
            let safe_dir = crate::artifacts::guard_delete(None, &old, Some("spa.json"))?;
            std::fs::remove_dir_all(&safe_dir).with_context(|| format!("cannot remove {}", safe_dir.display()))?;
        }
    }
    let mut p = crate::spa::project::Project::open(input)?;
    let mut changed = false;
    if let Some(dose) = o.number("dose")? {
        p.dose_total = Some(dose);
        changed = true;
    }
    if let Some(gain) = o.get("gain") {
        let g = std::fs::canonicalize(gain).with_context(|| format!("--gain: no file {gain}"))?;
        p.gain = Some(g.to_string_lossy().into_owned());
        changed = true;
    }
    if let Some(px) = o.number("pixel")? {
        p.optics.pixel_a = px;
        p.optics_found.pixel = true;
        changed = true;
    }
    if let Some(kv) = o.number("kv")? {
        p.optics.kv = kv;
        p.optics_found.kv = true;
        changed = true;
    }
    let no_pixel = !p.optics_found.pixel || p.optics.pixel_a <= 0.0;
    match (no_pixel, !p.optics_found.kv) {
        (true, true) => bail!("不知道像素大小和电压（文件和配置文件里都没有）"),
        (true, false) => bail!("不知道像素大小（文件和配置文件里都没有）"),
        (false, true) => bail!("不知道电压（文件和配置文件里都没有）"),
        _ => {}
    }
    if changed {
        p.save()?;
    }
    Ok(p)
}

/// Motion correction (for movies) and CTF, as the one-click mode does them.
fn spa_prepare(p: &mut crate::spa::project::Project, report: crate::spa::Progress) -> Result<()> {
    use crate::spa::project as sp;
    if p.movies && p.mics.iter().any(|m| m.movie.as_deref() == Some(m.path.as_str())) {
        crate::motion::begin();
        sp::motion(p, &Default::default(), report)?;
    }
    if p.mics.iter().any(|m| m.ctf.is_none() && !m.excluded) {
        let px = p.optics.pixel_a;
        let params = crate::ctf::Params {
            voltage_kv: p.optics.kv,
            cs_mm: p.optics.cs_mm,
            amp_contrast: p.optics.amplitude,
            pixel_a: px,
            res_low_a: 30.0,
            res_high_a: (px * 2.5).max(4.0),
            df_min_a: 3000.0,
            df_max_a: 50000.0,
            max_astig_a: 2000.0,
            phase: false,
            backend: None,
        };
        crate::ctf::CANCEL.store(false, Ordering::SeqCst);
        sp::ctf(p, &params, 512, report)?;
    }
    Ok(())
}

/// How the movies were summed, with what to pass when something was missing.
fn movies_info(p: &crate::spa::project::Project) -> Value {
    if !p.movies {
        return Value::Null;
    }
    let mut warnings = vec![];
    if p.gain.is_none() {
        warnings.push("no gain reference found beside the movies; if they are not gain-corrected already, rerun with --gain <file> --fresh");
    }
    if p.dose_total.is_none() {
        warnings.push("dose unknown, so the sums are not dose-weighted; rerun with --dose <e/Å² per movie> --fresh for better high resolution");
    }
    json!({ "gain": p.gain, "doseTotal": p.dose_total, "pixelA": p.optics.pixel_a, "warnings": warnings })
}

/// Writes `ctf.tsv` in the project folder; returns its path and the defocus range (µm).
fn ctf_table(p: &crate::spa::project::Project) -> Result<(String, Value)> {
    let mut t = String::from("micrograph\tdefocus1_A\tdefocus2_A\tastig_angle_deg\tfit_resolution_A\tscore\n");
    let mut dfs = vec![];
    let mut res = vec![];
    for m in &p.mics {
        if let Some(c) = &m.ctf {
            t += &format!("{}\t{:.0}\t{:.0}\t{:.1}\t{:.2}\t{:.3}\n", m.path, c.df1, c.df2, c.angle, c.fit_res, c.score);
            dfs.push(0.5 * (c.df1 + c.df2) / 1e4);
            res.push(c.fit_res);
        }
    }
    let path = p.path("ctf.tsv");
    std::fs::write(&path, t)?;
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied()
    };
    let stats = json!({
        "micrographs": dfs.len(),
        "defocusUm": { "min": dfs.iter().copied().reduce(f64::min), "median": median(&mut dfs.clone()), "max": dfs.iter().copied().reduce(f64::max) },
        "fitResolutionA": { "median": median(&mut res) },
    });
    Ok((path, stats))
}

/// `tmv ctf`: CTF of every micrograph of a folder.
fn ctf(o: &Opts) -> Result<Value> {
    let mut p = spa_project(o)?;
    let progress = Progress::new();
    spa_prepare(&mut p, &|s, i, n| progress.report(s, i, n))?;
    progress.done();
    let (table, stats) = ctf_table(&p)?;
    Ok(json!({ "project": p.dir, "table": table, "ctf": stats, "pixelA": p.optics.pixel_a, "kv": p.optics.kv, "movies": movies_info(&p) }))
}

/// SAM 2.1, when its model has been downloaded (`tmv setup --sam`).
fn sam() -> Option<crate::sam::Sam> {
    let path = crate::sam::model_path().filter(|p| p.is_file())?;
    match quiet(|| tmv_sam::load_best(&path, &tmv_sam::Sam2Config::tiny(), Duration::from_secs(90))) {
        Ok((pr, name)) => {
            eprintln!("SAM 2.1 on {name}");
            Some(crate::sam::Sam::with_predictor(pr))
        }
        Err(e) => {
            eprintln!("SAM 2.1 not used: {e:#}");
            None
        }
    }
}

/// `tmv spa`: the one-click single-particle mode. Without `--kind` it stops
/// after finding the kinds of particle when there is more than one, so the
/// user (or the agent, looking at the PNG strips) can pick theirs.
fn spa(o: &Opts) -> Result<Value> {
    use crate::spa::project as sp;
    let mut p = spa_project(o)?;
    let progress = Progress::new();
    let report = |s: &str, i: usize, n: usize| progress.report(s, i, n);
    spa_prepare(&mut p, &report)?;
    let sam = sam();
    let outline = |img: &[f32], w: usize, h: usize, pts: &[[f32; 2]]| sam.as_ref().unwrap().outline(img, w, h, pts);
    let outliner: Option<crate::spa::discover::Outliner> = sam.is_some().then_some(&outline);
    let kinds_arg: Option<Vec<usize>> = o
        .get("kind")
        .map(|s| s.split(',').map(|k| k.trim().parse::<usize>().ok().filter(|k| *k >= 1).map(|k| k - 1).with_context(|| format!("--kind {s}: use 1, 2, … (several: 1,3)"))).collect())
        .transpose()?;
    if p.discovery.is_none() || o.flag("fresh") {
        sp::discover(&mut p, outliner, &report)?;
    }
    let d = p.discovery.clone().context("no particles found")?;
    let kinds: Vec<Value> = d
        .kinds
        .iter()
        .enumerate()
        .map(|(i, k)| json!({ "kind": i + 1, "diameterA": k.diameter_a.round(), "share": (k.share * 100.0).round() / 100.0, "count": k.count, "elongation": (k.elongation * 100.0).round() / 100.0, "png": k.png }))
        .collect();
    let chosen = match kinds_arg {
        Some(k) => k,
        None if d.kinds.len() == 1 => vec![0],
        None => {
            progress.done();
            let (table, ctf) = ctf_table(&p)?;
            return Ok(json!({
                "needsChoice": true,
                "project": p.dir,
                "kinds": kinds,
                "ctf": ctf,
                "ctfTable": table,
                "movies": movies_info(&p),
                "next": format!("look at the png strips, then: tmv spa {} --kind N (several views of the same particle: --kind 1,3; never ice, carbon edges or clumps)", o.input()?),
            }));
        }
    };
    if chosen.iter().any(|&k| k >= d.kinds.len()) {
        bail!("--kind: only {} kinds were found", d.kinds.len());
    }
    let diameter = sp::choose(&mut p, chosen.clone())?;
    let symmetry = o.get("symmetry").unwrap_or("").trim().to_uppercase();
    let r = sp::auto(&mut p, &sp::AutoParams { symmetry, picked: false }, outliner, &report)?;
    progress.done();
    let guessed = p.symmetry.as_ref().map(|s| serde_json::to_value(s).unwrap_or(Value::Null));
    Ok(json!({
        "project": p.dir,
        "kinds": kinds,
        "chosen": chosen.iter().map(|k| k + 1).collect::<Vec<_>>(),
        "diameterA": diameter.round(),
        "resolutionA": (r.res * 100.0).round() / 100.0,
        "resolutionMaskedA": (r.res_masked * 100.0).round() / 100.0,
        "bfactor": r.bfactor.round(),
        "symmetry": r.params.symmetry,
        "symmetryGuess": guessed,
        "particles": r.particles,
        "map": r.sharpened,
        "backend": r.backend,
        "samUsed": sam.is_some(),
        "movies": movies_info(&p),
        "open": r.sharpened,
    }))
}

/// `tmv inspect`: fast metadata, pixel size, noise σ, correlation, and half-map check.
fn inspect(o: &Opts) -> Result<Value> {
    let input = o.input()?;
    let img = open_image(input)?;
    let info = img.info().clone();
    let (w, h, nz) = (info.width, info.height, info.size_z);
    let mid = crate::denoise::input(&img, 0, nz / 2, 0, 0)?;
    let sigma = crate::denoise::noise_sigma(&mid, w, h);
    let corr = crate::denoise::noise_correlation(&mid, w, h);
    let px = crate::tomo::output::pixel_a(&img);
    let halves = crate::denoise_icosym::discover_sibling_halves(Path::new(input))
        .map(|(e, o)| json!([e.to_string_lossy(), o.to_string_lossy()]));
    let is_tilt_series = has_tilts(input, nz);
    let recommended = if is_tilt_series {
        "tomo"
    } else if nz >= 16 {
        "icosym"
    } else {
        "n2v"
    };
    Ok(json!({
        "path": input,
        "dims": [w, h, nz],
        "channels": info.size_c,
        "timepoints": info.size_t,
        "pixelA": if px > 0.0 && (px - 1.0).abs() > 1e-6 { json!(px) } else { Value::Null },
        "isRgb": info.is_rgb,
        "noiseSigma": sigma,
        "noiseCorrelation": corr,
        "hasTilts": is_tilt_series,
        "siblingHalves": halves,
        "recommended": recommended,
    }))
}

fn default_denoise_out(input: &str, suffix: &str) -> String {
    let p = Path::new(input);
    let stem = p.file_stem().unwrap_or_default().to_string_lossy();
    let stem = stem.strip_suffix(".ome").unwrap_or(&stem);
    p.with_file_name(format!("{stem}_{suffix}.mrc")).to_string_lossy().into_owned()
}

fn resolve_abs_out(path: &str) -> Result<String> {
    let p = Path::new(path);
    let abs = if p.is_absolute() { p.to_path_buf() } else { std::env::current_dir()?.join(p) };
    Ok(abs.to_string_lossy().into_owned())
}

fn parse_usize_opt(o: &Opts, key: &str) -> Result<Option<usize>> {
    o.get(key)
        .map(|s| s.parse::<usize>().ok().filter(|&v| v > 0).with_context(|| format!("--{key}: `{s}` is not a positive integer")))
        .transpose()
}

/// `tmv denoise`: unified 3D zero-phase `IcoSym-3D` (self-supervised or ~2s zero-shot,
/// single or batch), 2D `N2V`, or classical filters (`nad3d`, `nlm`, `diffusion`, `gaussian`, `median`).
fn denoise(o: &Opts) -> Result<Value> {
    let input = o.input()?;
    let mut all_inputs = vec![input.to_string()];
    all_inputs.extend(o.more.iter().cloned());

    let first_img = open_image(&all_inputs[0])?;
    let info0 = first_img.info().clone();
    let nz0 = info0.size_z;
    let has_ico_flags = o.get("model").is_some() || o.get("save-model").is_some() || o.get("even").is_some() || o.get("odd").is_some() || o.flag("rh-guard");
    let raw_method = o.get("method").unwrap_or("auto").to_ascii_lowercase();
    let method = match raw_method.as_str() {
        "auto" => if has_ico_flags || nz0 >= 16 { "icosym" } else { "n2v" },
        "icosym" | "icosym3d" | "icosym-3d" => "icosym",
        "n2v" | "learned" => "n2v",
        "nad3d" | "nlm" | "diffusion" | "gaussian" | "median" => raw_method.as_str(),
        other => bail!("--method {other}: use auto, icosym, n2v, nad3d, nlm, diffusion, gaussian, or median"),
    };

    if method == "icosym" {
        return denoise_icosym_cli(o, &all_inputs);
    }
    if all_inputs.len() > 1 {
        bail!("batch multiple inputs are supported for --method icosym (got --method {method})");
    }

    if method == "n2v" {
        use crate::denoise_learn::{self as dl, Learned, Mode, MODEL};
        let (w, h, nz) = (info0.width, info0.height, info0.size_z);
        let progress = Progress::new();
        let most = (64_000_000 / (w * h).max(1)).clamp(1, 16);
        let k = nz.min(most);
        let pairs: Vec<(Vec<f32>, Option<Vec<f32>>)> = (0..k).map(|i| Ok((crate::denoise::input(&first_img, 0, i * nz / k, 0, 0)?, None))).collect::<Result<_>>()?;
        let corr = crate::denoise::noise_correlation(&pairs[0].0, w, h);
        let mut cfg = dl::TrainConfig::default();
        if let Some(steps) = parse_usize_opt(o, "steps")? {
            cfg.steps = steps.clamp(20, 20000);
        }
        let ((net, mean, std, loss), backend) = crate::classify::on_device(|dev| {
            crate::ctf_gpu::guarded(|| dl::train(dev, &pairs, w, h, Mode::N2v, &cfg, |s, n, _| progress.report("训练降噪网络", s, n)))?
        })?;
        *MODEL.lock().unwrap() = Some(std::sync::Arc::new(Learned { net, mode: Mode::N2v, mean, std, loss, source: info0.name.clone(), bin: 1 }));
        let out = match o.get("out") {
            Some(p) => resolve_abs_out(p)?,
            None => default_denoise_out(input, "denoised"),
        };
        let strength = o.number("strength")?.unwrap_or(1.0).clamp(0.0, 1.0) as f32;
        let params: crate::denoise::Params = serde_json::from_value(json!({ "method": "learned", "strength": strength }))?;
        let req = crate::denoise::SaveReq { token: 1, zs: vec![], c: 0, t: 0, path: out.clone(), params };
        crate::denoise::save(&first_img, &req, &|i, n| progress.report("降噪", i, n))?;
        progress.done();
        let mut v = json!({ "method": "n2v", "output": out, "dims": [w, h, nz], "slices": nz, "trainedOn": k, "loss": loss, "backend": backend, "open": out });
        if corr.abs() > 0.15 {
            v["warning"] = json!(format!("noise is correlated between neighbouring pixels ({corr:+.2}): the data was probably filtered or interpolated, so self-supervised denoising helps less"));
        }
        return Ok(v);
    }

    // Classical filters: nad3d, nlm, diffusion, gaussian, median
    let progress = Progress::new();
    let default_strength = match method {
        "nad3d" => 0.1,
        "nlm" => 0.8,
        "diffusion" => 2.0,
        _ => 1.0,
    };
    let strength = o.number("strength")?.unwrap_or(default_strength) as f32;
    let iterations = parse_usize_opt(o, "iterations")?.unwrap_or(10);
    let patch = parse_usize_opt(o, "patch")?.unwrap_or(1);
    let search = parse_usize_opt(o, "search")?.unwrap_or(7);
    let slab = o.get("slab").map(|s| s.parse::<usize>().context("--slab must be an integer")).transpose()?.unwrap_or(0);
    let out = match o.get("out") {
        Some(p) => resolve_abs_out(p)?,
        None => default_denoise_out(input, &format!("denoised_{method}")),
    };
    let params: crate::denoise::Params = serde_json::from_value(json!({
        "method": method,
        "strength": strength,
        "iterations": iterations,
        "patch": patch,
        "search": search,
        "slab": slab,
        "device": "auto",
    }))?;
    let req = crate::denoise::SaveReq { token: 1, zs: vec![], c: 0, t: 0, path: out.clone(), params };
    let backend = crate::denoise::save(&first_img, &req, &|i, n| progress.report("降噪", i, n))?;
    progress.done();
    Ok(json!({
        "method": method,
        "output": out,
        "dims": [info0.width, info0.height, info0.size_z],
        "strength": strength,
        "backend": backend,
        "open": out,
    }))
}

fn denoise_icosym_cli(o: &Opts, inputs: &[String]) -> Result<Value> {
    use crate::denoise_icosym as ico;
    ico::clear_cancel();
    let progress = Progress::new();
    let (dev, backend) = device();
    let steps = parse_usize_opt(o, "steps")?.unwrap_or(150);
    let rh_guard = o.flag("rh-guard");
    let recal = !o.flag("no-recal");
    let no_halves = o.flag("no-halves");
    let strength = o.number("strength")?.unwrap_or(1.0).clamp(0.0, 1.0) as f32;
    let infer_mode = match o.get("infer").unwrap_or("cross") {
        "cross" | "cross_fold" => ico::IcoSymInferMode::CrossFold,
        "full" | "single" | "1x" => ico::IcoSymInferMode::SinglePassFull,
        "avg" | "raw" => ico::IcoSymInferMode::RawFoldAvg,
        m => bail!("--infer {m}: use cross, full, or avg"),
    };
    if inputs.len() > 1 && o.get("out").is_some() {
        bail!("--out cannot be combined with multiple input files");
    }
    if (o.get("even").is_some()) != (o.get("odd").is_some()) {
        bail!("pass both --even and --odd together");
    }
    if inputs.len() > 1 && o.get("even").is_some() {
        bail!("--even/--odd only applies to a single input; for batches place <stem>_even/_odd beside each file or use --model");
    }

    let mut active: Option<ico::ActiveIcoSym> = match o.get("model") {
        Some(mp) => {
            let abs = std::fs::canonicalize(mp).with_context(|| format!("--model {mp}: not found"))?;
            Some(ico::load_icosym_bundle(dev, &abs)?)
        }
        None => None,
    };
    let model_used_path = o.get("model").map(|p| std::fs::canonicalize(p).map(|x| x.to_string_lossy().into_owned()).unwrap_or_else(|_| p.to_string()));
    let mut model_saved_path: Option<String> = None;
    let mut results: Vec<Value> = Vec::with_capacity(inputs.len());

    for (idx, path) in inputs.iter().enumerate() {
        let img = open_image(path)?;
        let info = img.info().clone();
        let dims = [info.width, info.height, info.size_z];
        let px = crate::tomo::output::pixel_a(&img);
        if dims[2] < 16 {
            bail!("{path}: IcoSym-3D requires a 3D volume with >= 16 Z slices (got {})", dims[2]);
        }
        let (vol, _) = ico::read_open_volume(&img, 0, 0)?;

        let halves_paths = if no_halves {
            None
        } else if idx == 0 && o.get("even").is_some() {
            Some((
                std::fs::canonicalize(o.get("even").unwrap()).context("--even file not found")?,
                std::fs::canonicalize(o.get("odd").unwrap()).context("--odd file not found")?,
            ))
        } else {
            ico::discover_sibling_halves(Path::new(path))
        };
        let halves_vols: Option<(Vec<f32>, Vec<f32>)> = if let Some((ref ep, ref op)) = halves_paths {
            let load_h = |p: &Path| -> Result<Vec<f32>> {
                let hi = open_image(&p.to_string_lossy())?;
                let d = [hi.info().width, hi.info().height, hi.info().size_z];
                if d != dims {
                    bail!("half volume {} dims {:?} != main dims {:?}", p.display(), d, dims);
                }
                Ok(ico::read_open_volume(&hi, 0, 0)?.0)
            };
            Some((load_h(ep)?, load_h(op)?))
        } else {
            None
        };

        let mode_label;
        let mut train_sec = 0.0f64;
        let mut loss = None;
        let trained_here = active.is_none();
        if active.is_none() {
            let t0 = Instant::now();
            let (ev, od, tdims, has_halves) = if let Some((ref ev, ref od)) = halves_vols {
                (ev.clone(), od.clone(), dims, true)
            } else {
                let (a, b, sd) = ico::split_single_volume_for_self_supervised(&vol, dims)?;
                (a, b, sd, false)
            };
            let cfg = ico::IcoSymConfig::for_dims(tdims, steps, [-60.0, 60.0]);
            let model = crate::ctf_gpu::guarded(|| {
                ico::train_icosym_with_progress(dev, &[ev.as_slice(), od.as_slice()], tdims, &cfg, &mut |s, n, _| {
                    progress.report("IcoSym-3D 训练", s, n);
                })
            })??;
            train_sec = t0.elapsed().as_secs_f64();
            loss = Some(model.report.best_val_loss);
            let act = (*ico::new_active_model(model, info.name.clone(), has_halves, rh_guard)).clone();
            if let Some(sp) = o.get("save-model") {
                let abs_sp = resolve_abs_out(sp)?;
                ico::save_icosym_bundle(&act, Path::new(&abs_sp))?;
                model_saved_path = Some(abs_sp);
            }
            active = Some(act);
        }
        let act = active.as_ref().unwrap();
        let t_inf = Instant::now();
        let mut denoised = if !trained_here {
            mode_label = if recal { "zeroshot-recal" } else { "zeroshot-raw" };
            crate::ctf_gpu::guarded(|| {
                if let Some((ref ev, ref od)) = halves_vols {
                    let m = if o.get("infer").is_some() { infer_mode } else { ico::IcoSymInferMode::SinglePassFull };
                    ico::apply_icosym_zeroshot_with_progress(dev, &act.model, &[ev.as_slice(), od.as_slice()], dims, m, recal, &mut |d, t| {
                        progress.report("IcoSym-3D 零样本推理", d, t);
                    })
                } else {
                    ico::apply_icosym_zeroshot_single_with_progress(dev, &act.model, &vol, dims, recal, &mut |d, t| {
                        progress.report("IcoSym-3D 零样本推理", d, t);
                    })
                }
            })??
        } else if let Some((ref ev, ref od)) = halves_vols {
            mode_label = "self-supervised-halves";
            crate::ctf_gpu::guarded(|| {
                ico::apply_icosym_full_dose_with_progress(dev, &act.model, &[ev.as_slice(), od.as_slice()], dims, infer_mode, &mut |d, t| {
                    progress.report("IcoSym-3D 推理", d, t);
                })
            })??
        } else {
            mode_label = "self-supervised-single-zsplit";
            crate::ctf_gpu::guarded(|| {
                ico::apply_icosym_zeroshot_single_with_progress(dev, &act.model, &vol, dims, true, &mut |d, t| {
                    progress.report("IcoSym-3D 推理", d, t);
                })
            })??
        };
        let infer_sec = t_inf.elapsed().as_secs_f64();

        let mut rh_json = Value::Null;
        if rh_guard {
            if let Some((ref ev, ref od)) = halves_vols {
                let (g, rep) = ico::apply_rh_fsc_guard(&denoised, &[ev.as_slice(), od.as_slice()], dims, act.model.cfg.tilt_range, 32)?;
                denoised = g;
                rh_json = json!({
                    "cutoffCyc": (rep.cutoff_cyc * 1000.0).round() / 1000.0,
                    "meanGainLoMid": (rep.mean_gain_lo_mid * 1000.0).round() / 1000.0,
                    "meanGainHi": (rep.mean_gain_hi * 1000.0).round() / 1000.0,
                });
            }
        }
        if strength < 1.0 {
            use rayon::prelude::*;
            denoised.par_iter_mut().zip(&vol).for_each(|(o, &x)| *o = strength * *o + (1.0 - strength) * x);
        }

        let out = match o.get("out") {
            Some(p) => resolve_abs_out(p)?,
            None => default_denoise_out(path, "icosym"),
        };
        crate::tomo::output::write_mrc(&out, &denoised, dims, px, false)?;
        let mut item = json!({
            "input": path,
            "output": out,
            "open": out,
            "dims": dims,
            "mode": mode_label,
            "params": act.model.report.param_count,
            "trainSeconds": (train_sec * 10.0).round() / 10.0,
            "inferSeconds": (infer_sec * 10.0).round() / 10.0,
            "hasHalves": halves_vols.is_some(),
        });
        if let Some(l) = loss {
            item["loss"] = json!(l);
        }
        if !rh_json.is_null() {
            item["rhGuard"] = rh_json;
        }
        results.push(item);
    }
    progress.done();

    if results.len() == 1 {
        let mut v = results.remove(0);
        if let Value::Object(m) = &mut v {
            m.insert("method".into(), json!("icosym"));
            m.insert("backend".into(), json!(backend));
            if let Some(ref p) = model_used_path { m.insert("modelUsed".into(), json!(p)); }
            if let Some(ref p) = model_saved_path { m.insert("modelSaved".into(), json!(p)); }
        }
        Ok(v)
    } else {
        Ok(json!({
            "method": "icosym",
            "backend": backend,
            "count": results.len(),
            "modelUsed": model_used_path,
            "modelSaved": model_saved_path,
            "results": results,
            "open": results[0]["output"],
        }))
    }
}

/// `tmv info`: what this server offers.
fn info(o: &Opts) -> Result<Value> {
    let no_gpu_init = o.flag("no-gpu-init") || std::env::var_os("TMV_NO_GPU_INIT").is_some();
    let (gpu, card) = if no_gpu_init {
        let devs = crate::resources::discover();
        let name = if cfg!(target_os = "macos") {
            "Metal (deferred)"
        } else if !devs.is_empty() {
            "CUDA/GPU (deferred)"
        } else {
            "CPU"
        };
        (name, devs.first().map(|g| g.name.clone()))
    } else {
        match gpu() {
            Some((dev, name)) => (*name, crate::ctf_gpu::guarded(|| dev.identity().map(|i| i.name)).ok().flatten()),
            None => ("CPU", None),
        }
    };
    let renderer = if o.flag("capabilities") {
        serde_json::to_value(crate::figure_render::probe_renderer())?
    } else {
        let ch = crate::figure_render::find_chromium();
        json!({
            "available": ch.is_some(),
            "runner": ch.as_ref().map(|_| "chrome"),
            "path": ch.map(|p| p.to_string_lossy().into_owned()),
            "hint": "pass --capabilities to run a live WebGL2 context probe"
        })
    };
    Ok(json!({
        "gpu": gpu,
        "card": card,
        "cudaPath": std::env::var("CUDA_PATH").ok(),
        "denoiseMethods": ["icosym", "n2v", "nad3d", "nlm", "diffusion", "gaussian", "median"],
        "mcp": true,
        "membraneModel": crate::membrane::model_path(),
        "samModel": crate::sam::sam21_path(),
        "sam31Model": crate::sam::sam31_path(),
        "figureRenderer": renderer,
        "threads": rayon::current_num_threads(),
        "hint": if gpu == "CPU" { Some("no GPU: install the NVIDIA driver (CUDA) or a Vulkan driver; the CPU works but is very slow") } else { None },
    }))
}

/// `tmv setup`: remembers the membrane model, downloads SAM 2.1.
fn setup(o: &Opts) -> Result<Value> {
    let mut v = json!({});
    if let Some(m) = o.get("membrane").or(o.input.as_deref()) {
        let path = std::fs::canonicalize(m).with_context(|| format!("{m}: not found"))?;
        let (dev, _) = device();
        crate::ctf_gpu::guarded(|| crate::membrane::choose(&path, dev))??;
        v["membraneModel"] = json!(path);
    }
    if o.flag("sam") {
        v["samModel"] = json!(download_sam()?);
    }
    if v.as_object().is_some_and(|o| o.is_empty()) {
        bail!("nothing to set up: tmv setup --membrane <MemBrain-seg .ckpt> and/or --sam");
    }
    Ok(v)
}

/// Downloads SAM 2.1 tiny (156 MB) with curl or wget, checking its SHA-256.
fn download_sam() -> Result<PathBuf> {
    use sha2::{Digest, Sha256};
    let path = crate::sam::model_path().context("no data folder")?;
    let check = |p: &Path| -> Result<bool> {
        let mut f = std::fs::File::open(p)?;
        let mut h = Sha256::new();
        std::io::copy(&mut f, &mut h)?;
        Ok(format!("{:x}", h.finalize()) == crate::sam::MODEL_SHA256)
    };
    if path.is_file() && check(&path)? {
        return Ok(path);
    }
    std::fs::create_dir_all(path.parent().unwrap())?;
    let part = path.with_extension("pt.part");
    for url in crate::sam::MODEL_URLS {
        eprintln!("downloading {url}");
        let ok = std::process::Command::new("curl").args(["-fL", "--retry", "3", "-o"]).arg(&part).arg(url).status().map(|s| s.success()).unwrap_or(false)
            || std::process::Command::new("wget").args(["-q", "-O"]).arg(&part).arg(url).status().map(|s| s.success()).unwrap_or(false);
        if ok && check(&part).unwrap_or(false) {
            std::fs::rename(&part, &path)?;
            return Ok(path);
        }
    }
    let _ = std::fs::remove_file(&part);
    bail!("could not download SAM 2.1 (needs curl or wget and access to huggingface.co or hf-mirror.com); without it the SPA steps still run")
}

fn parse_roi_arg(s: &str) -> Result<[usize; 6]> {
    let nums: Vec<usize> = s
        .split(',')
        .map(|p| p.trim().parse::<usize>().with_context(|| format!("--roi: invalid integer `{p}`")))
        .collect::<Result<_>>()?;
    if nums.len() != 6 {
        bail!("--roi expects 6 comma-separated integers: x0,y0,z0,x1,y1,z1");
    }
    Ok([nums[0], nums[1], nums[2], nums[3], nums[4], nums[5]])
}

fn parse_range_arg(s: &str) -> Result<[f32; 2]> {
    let nums: Vec<f32> = s
        .split(',')
        .map(|p| {
            p.trim()
                .parse::<f32>()
                .ok()
                .filter(|v| v.is_finite())
                .with_context(|| format!("--range: invalid number `{p}`"))
        })
        .collect::<Result<_>>()?;
    if nums.len() != 2 || !(nums[1] > nums[0]) {
        bail!("--range expects two finite numbers `lo,hi` with hi > lo");
    }
    Ok([nums[0], nums[1]])
}

fn parse_colormap_arg(s: &str) -> crate::color_zone::Colormap {
    match s.to_ascii_lowercase().as_str() {
        "magma" => crate::color_zone::Colormap::Magma,
        "turbo" => crate::color_zone::Colormap::Turbo,
        "bwr" => crate::color_zone::Colormap::Bwr,
        "locres" => crate::color_zone::Colormap::LocRes,
        _ => crate::color_zone::Colormap::Viridis,
    }
}

fn parse_transform_file(path: &str) -> Result<crate::geom3::Mat4d> {
    let text = std::fs::read_to_string(path).with_context(|| format!("failed to read transform `{path}`"))?;
    let val: Value = serde_json::from_str(&text).with_context(|| format!("invalid JSON in `{path}`"))?;
    let mat_val = val
        .get("fit")
        .and_then(|f| f.get("transform"))
        .or_else(|| val.get("transform"))
        .or_else(|| val.get("transformA"))
        .or_else(|| val.get("molecule").and_then(|m| m.get("transformA")))
        .unwrap_or(&val);
    let m: crate::geom3::Mat4d =
        serde_json::from_value(mat_val.clone()).with_context(|| format!("no valid 4x4 transform matrix found in `{path}`"))?;
    Ok(m)
}

fn parse_autoseg_opts(o: &Opts) -> Result<crate::autoseg::AutoSegOpts> {
    use crate::autoseg::{sam_auto::SamPolicy, AutoSegOpts, AutoSegProfile, AutoSegQuality};
    let mut opts = AutoSegOpts::default();
    if let Some(p) = o.get("profile") {
        opts.profile = match p.to_ascii_lowercase().as_str() {
            "auto" => AutoSegProfile::Auto,
            "cell" | "lamella" => AutoSegProfile::Cell,
            "complex" | "particle" => AutoSegProfile::Complex,
            "resin" | "plastic" | "section" => AutoSegProfile::Resin,
            other => bail!("--profile: unknown `{other}` (use auto|cell|complex|resin)"),
        };
    }
    if let Some(q) = o.get("quality") {
        opts.quality = match q.to_ascii_lowercase().as_str() {
            "fast" => AutoSegQuality::Fast,
            "standard" => AutoSegQuality::Standard,
            "full" => AutoSegQuality::Full,
            other => bail!("--quality: unknown `{other}` (use fast|standard|full)"),
        };
    }
    if let Some(s) = o.get("sam") {
        opts.sam = match s.to_ascii_lowercase().as_str() {
            "auto" => SamPolicy::Auto,
            "2.1" | "sam21" | "sam2.1" => SamPolicy::Sam21,
            "3.1" | "sam31" | "sam3.1" => SamPolicy::Sam31,
            "hybrid" => SamPolicy::Hybrid,
            "off" | "none" | "false" => SamPolicy::Off,
            other => bail!("--sam: unknown `{other}` (use auto|2.1|3.1|hybrid|off)"),
        };
    }
    if let Some(c) = o.get("classes") {
        let list: Vec<String> = c
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if !list.is_empty() {
            opts.classes = Some(list);
        }
    }
    if let Some(m) = o.get("membrane-model") {
        opts.membrane_model = Some(PathBuf::from(m));
    }
    opts.disable_membrain = o.flag("no-membrain");
    opts.pixel_a_override = o.number("pixel")?.map(|v| v as f32);
    opts.bright_density = o.flag("bright");
    if let Some(b) = o.number("budget-s")? {
        opts.budget_s = b;
    }
    if let Some(req) = o.get("require") {
        opts.require = req
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
    }
    if let Some(ren) = o.get("rename") {
        for pair in ren.split(',') {
            if let Some((k, v)) = pair.split_once('=') {
                let (k, v) = (k.trim(), v.trim());
                if !k.is_empty() && !v.is_empty() {
                    opts.rename.insert(k.to_string(), v.to_string());
                }
            }
        }
    }
    if let Some(fb) = o.get("filament-bridge") {
        opts.filament_bridge = match fb.to_ascii_lowercase().as_str() {
            "auto" | "on" | "true" => crate::autoseg::rods::BridgeMode::Auto,
            "off" | "none" | "false" => crate::autoseg::rods::BridgeMode::Off,
            other => bail!("--filament-bridge: unknown `{other}` (use auto|off)"),
        };
    }
    if let Some(fp) = o.get("filament-pyramid") {
        opts.filament_pyramid = match fp.to_ascii_lowercase().as_str() {
            "auto" | "on" | "true" => crate::autoseg::rods::PyramidMode::Auto,
            "off" | "none" | "false" => crate::autoseg::rods::PyramidMode::Off,
            other => bail!("--filament-pyramid: unknown `{other}` (use auto|off)"),
        };
    }
    if let Some(fa) = o.get("filament-anchor") {
        opts.filament_anchor = crate::autoseg::FilamentAnchorOpt::parse_spec(fa)?;
    }
    if o.flag("no-auto-pyramid-volumes") {
        opts.pyramid_volumes.auto_discover = false;
    }
    if o.flag("require-pyramid-volumes") {
        opts.pyramid_volumes.require_external = true;
    }
    for raw in o.get_all("pyramid-volumes") {
        // Split only on `;` or commas NOT part of `@x,y,z` by scanning top-level comma tokens or `;`
        // (supports repeated `--pyramid-volumes a.mrc --pyramid-volumes b.mrc` cleanly, plus `a.mrc;b.mrc`
        // and plain comma lists without `@x,y,z`!)
        let parts: Vec<&str> = if raw.contains(';') {
            raw.split(';').collect()
        } else if !raw.contains('@') && raw.contains(',') {
            raw.split(',').collect()
        } else {
            vec![raw]
        };
        for p in parts {
            let t = p.trim();
            if !t.is_empty() {
                opts.pyramid_volumes
                    .explicit
                    .push(crate::autoseg::scale_stack::CompanionSpec::parse_spec(t)?);
            }
        }
    }
    Ok(opts)
}

fn pyramid_check_cmd(o: &Opts) -> Result<Value> {
    let input = o.input()?;
    let pixel_ov = o.number("pixel")?.map(|v| v as f32);
    let mut pv = crate::autoseg::scale_stack::PyramidVolumeOpts::default();
    if o.flag("no-auto-pyramid-volumes") {
        pv.auto_discover = false;
    }
    if o.flag("require-pyramid-volumes") {
        pv.require_external = true;
    }
    for extra in &o.more {
        pv.explicit
            .push(crate::autoseg::scale_stack::CompanionSpec::parse_spec(extra)?);
    }
    for raw in o.get_all("pyramid-volumes") {
        let parts: Vec<&str> = if raw.contains(';') {
            raw.split(';').collect()
        } else if !raw.contains('@') && raw.contains(',') {
            raw.split(',').collect()
        } else {
            vec![raw]
        };
        for p in parts {
            let t = p.trim();
            if !t.is_empty() {
                pv.explicit
                    .push(crate::autoseg::scale_stack::CompanionSpec::parse_spec(t)?);
            }
        }
    }
    let rep = crate::autoseg::register::check_pyramid_cli(Path::new(input), pixel_ov, &pv)?;
    Ok(serde_json::to_value(rep)?)
}

fn autoseg_cmd(o: &Opts) -> Result<Value> {
    let input = o.input()?;
    let merge = o.flag("merge-into-labels");
    let out_path = match o.get("out") {
        Some(p) => PathBuf::from(p),
        None if merge => PathBuf::from(crate::labels::labels_path(input, 0)),
        None => bail!("tmv autoseg requires --out <labels.tif> (or pass --merge-into-labels to overwrite beside input)"),
    };
    let opts = parse_autoseg_opts(o)?;
    let prog = Progress::new();
    let rep = crate::autoseg::segment_file(input, &out_path, &opts, merge, &crate::jobs::CLI_CANCEL, &|stage, done, total| {
        prog.report(stage, done, total);
    })?;
    prog.done();
    Ok(serde_json::to_value(rep)?)
}

/// `tmv seg learn <vol.mrc> --scribbles <scribbles.labels.tif> --out <model.tmvseg.json> [--pixel <A>] [--trees N]`
fn seg_learn_cmd(o: &Opts) -> Result<Value> {
    let input = o.input()?;
    let scrib_path = o.get("scribbles").or_else(|| o.get("labels")).context("tmv seg learn requires --scribbles <labels.tif>")?;
    let out_path = o.get("out").context("tmv seg learn requires --out <model.tmvseg.json>")?;
    let pixel_ov = o.number("pixel")?.map(|v| v as f32);
    let trees = o.number("trees")?.map(|v| (v.round() as usize).clamp(8, 256)).unwrap_or(32);

    let t0 = Instant::now();
    let img = crate::tomo::pipeline::open(input)?;
    let affine = crate::autoseg::grid::VolumeAffine::from_image(&img, pixel_ov)?;
    if !affine.spacing_calibrated {
        bail!("体数据缺少物理像素尺寸 (Å/px)，请通过 --pixel <Å> 指定");
    }
    let (raw, dims, _) = crate::tomo::pipeline::load(input)?;
    let (scrib_vol, s_dims) = crate::autoseg::eval::load_labels_u16(Path::new(scrib_path))?;
    if s_dims != dims {
        bail!("scribbles dims {:?} != volume dims {:?}", s_dims, dims);
    }
    let plane = dims[0] * dims[1];
    let mut slices: Vec<(usize, &[u16])> = Vec::new();
    for z in 0..dims[2] {
        let sl = &scrib_vol[z * plane..(z + 1) * plane];
        if sl.iter().any(|&v| v != 0) {
            slices.push((z, sl));
        }
    }
    let mut cfg = crate::classify::Classifier3d::default_config();
    cfg.trees = trees;
    let c3 = crate::classify::Classifier3d::train_from_volume(&raw, dims, affine.spacing_a, &slices, &cfg)?;
    c3.validate_checkpoint()?;
    if let Some(parent) = Path::new(out_path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(out_path, serde_json::to_vec(&c3)?)?;
    Ok(json!({
        "command": "seg-learn",
        "schema": c3.schema,
        "input": input,
        "scribbles": scrib_path,
        "model": out_path,
        "dims": dims,
        "apixA": affine.spacing_a,
        "labels": c3.labels,
        "samples": c3.samples,
        "scribbledSlices": slices.len(),
        "trees": c3.num_trees(),
        "oobAccuracy": c3.forest.oob_accuracy,
        "peakRssMib": crate::autoseg::grid::peak_rss_mib(),
        "seconds": t0.elapsed().as_secs_f64(),
    }))
}

/// `tmv seg apply <vol.mrc> --model <model.tmvseg.json> --out <pred.labels.tif> [--pixel <A>] [--min-conf 0.5] [--tile-xy 256] [--tile-z 64]`
fn seg_apply_cmd(o: &Opts) -> Result<Value> {
    let input = o.input()?;
    let model_path = o.get("model").context("tmv seg apply requires --model <model.tmvseg.json>")?;
    let out_path = o.get("out").context("tmv seg apply requires --out <pred.labels.tif>")?;
    let pixel_ov = o.number("pixel")?.map(|v| v as f32);
    let min_conf = o.signed_f32("min-conf")?.unwrap_or(0.0).clamp(0.0, 1.0);
    let tile_xy = o.number("tile-xy")?.map(|v| v.round() as usize).unwrap_or(256);
    let tile_z = o.number("tile-z")?.map(|v| v.round() as usize).unwrap_or(64);

    let t0 = Instant::now();
    let bytes = std::fs::read(model_path).with_context(|| format!("failed to read `{model_path}`"))?;
    let c3: crate::classify::Classifier3d = serde_json::from_slice(&bytes)?;
    c3.validate_checkpoint()?;

    let img = crate::tomo::pipeline::open(input)?;
    let affine = crate::autoseg::grid::VolumeAffine::from_image(&img, pixel_ov)?;
    if !affine.spacing_calibrated {
        bail!("体数据缺少物理像素尺寸 (Å/px)，请通过 --pixel <Å> 指定");
    }
    let (raw, dims, _) = crate::tomo::pipeline::load(input)?;
    let prog = Progress::new();
    let mut labels = c3.predict_volume_tiled(&raw, dims, affine.spacing_a, tile_xy, tile_z, min_conf, &crate::jobs::CLI_CANCEL, &|done, total| {
        prog.report("3D 物理森林分块预测", done, total);
    })?;
    prog.done();
    if let Some(parent) = Path::new(out_path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    labels.write_stack(Path::new(out_path))?;
    Ok(json!({
        "command": "seg-apply",
        "schema": c3.schema,
        "input": input,
        "model": model_path,
        "labelsOut": out_path,
        "dims": dims,
        "apixA": affine.spacing_a,
        "classes": c3.labels,
        "tileXy": tile_xy,
        "tileZ": tile_z,
        "peakRssMib": crate::autoseg::grid::peak_rss_mib(),
        "seconds": t0.elapsed().as_secs_f64(),
    }))
}

/// `tmv seg eval <pred.labels.tif> --gt <gt.labels.tif> --pixel <A> [--json <metrics.json>]`
fn seg_eval_cmd(o: &Opts) -> Result<Value> {
    let pred_path = o.input()?;
    let gt_path = o.get("gt").context("tmv seg eval requires --gt <gt.labels.tif>")?;
    let pixel_given = o.number("pixel")?.map(|v| v as f32);
    let spacing_calibrated = pixel_given.is_some_and(|v| v.is_finite() && v > 0.0);
    let px = pixel_given.filter(|v| v.is_finite() && *v > 0.0).unwrap_or(10.0);
    let (pred, p_dims) = crate::autoseg::eval::load_labels_u16(Path::new(pred_path))?;
    let (gt, g_dims) = crate::autoseg::eval::load_labels_u16(Path::new(gt_path))?;
    if p_dims != g_dims {
        bail!("E_FRAME_MISMATCH: pred dims {:?} != gt dims {:?}", p_dims, g_dims);
    }
    let report = crate::autoseg::eval::evaluate_volumes(&pred, &gt, p_dims, [px, px, px], pred_path, gt_path)?;
    if let Some(jp) = o.get("json").or_else(|| o.get("out")) {
        let guarded = crate::artifacts::guard_output(None, Path::new(jp), Some(Path::new(pred_path)), false)?;
        crate::artifacts::atomic_write_json(&guarded, &report, true)?;
    }
    let mut val = serde_json::to_value(report)?;
    if let Some(obj) = val.as_object_mut() {
        obj.insert("spacingCalibrated".into(), json!(spacing_calibrated));
        if !spacing_calibrated {
            obj.insert("warning".into(), json!("F_NO_PIXEL_SIZE: `--pixel` was omitted; physical 2nm tolerance defaulted to 10.0 Å/px — pass calibrated `--pixel <Å>` for publication metrics."));
        }
    }
    Ok(val)
}

fn ncc_cmd(o: &Opts) -> Result<Value> {
    let even = o.input()?;
    let odd = o
        .more
        .first()
        .map(String::as_str)
        .or_else(|| o.get("odd"))
        .ok_or_else(|| anyhow!("tmv ncc requires <even.mrc> <odd.mrc> --out <ncc.mrc>"))?;
    let out = o
        .get("out")
        .ok_or_else(|| anyhow!("tmv ncc requires --out <ncc.mrc>"))?;
    let window_a = o.number("window-a")?.map(|v| v as f32);
    let pixel = o.number("pixel")?.map(|v| v as f32);
    let rep = crate::autoseg::ncc::run_ncc_files(even, odd, out, window_a, pixel)?;
    Ok(serde_json::to_value(rep)?)
}

fn run_fit_rigid_helper(
    grid: &crate::density_grid::DensityGrid,
    st: &crate::pdb_mesh::Structure,
    o: &Opts,
    start: crate::geom3::Mat4d,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<crate::fitmap::FitResult> {
    let atom_xyz: Vec<[f32; 3]> = st.atoms.iter().map(|a| a.xyz).collect();
    let atom_z: Vec<u8> = st.atoms.iter().map(|a| a.atomic_num).collect();
    let res_a = o.number("res")?.unwrap_or(10.0);
    let (mode, pts) = if o.flag("atoms") {
        (crate::fitmap::FitMode::Atoms, crate::fitmap::build_atom_points(&atom_xyz, res_a))
    } else {
        (
            crate::fitmap::FitMode::SimMap { resolution_a: res_a, mask_frac: 0.2, about_mean: true },
            crate::fitmap::build_sim_map_points(&atom_xyz, &atom_z, res_a, 0.2),
        )
    };
    let opts = crate::fitmap::FitOpts {
        mode,
        sign: if o.flag("bright") { 1.0 } else { -1.0 },
        translate: true,
        rotate: true,
        max_steps: 2000,
        step_max: 0.5,
        step_min: 0.01,
        max_shift_a: o.number("max-shift")?.unwrap_or(20.0),
        max_angle_deg: o.number("max-angle")?.unwrap_or(30.0),
        start,
    };
    Ok(crate::fitmap::fit_rigid(&pts, grid, &opts, cancel))
}

fn extract_xy_slice_u8(img: &std::sync::Arc<OpenImage>, z_frac: f32) -> Result<crate::figure_render::SlicePayload> {
    use crate::image::Px;
    let info = img.info();
    let z = ((z_frac.clamp(0.0, 1.0) * (info.size_z.saturating_sub(1)) as f32).round() as usize)
        .min(info.size_z.saturating_sub(1));
    let (page, sample) = info.locate(0, z, 0);
    let planes = img.page(page)?;
    let plane = &planes[sample.min(planes.len() - 1)];
    let step = (plane.w.max(plane.h) / 1024).max(1);
    let ow = plane.w.div_ceil(step);
    let oh = plane.h.div_ceil(step);
    let mut vals = Vec::with_capacity(ow * oh);
    crate::with_plane!(&plane.data, v => {
        for oy in 0..oh {
            let sy = (oy * step).min(plane.h - 1);
            let row = &v[sy * plane.w..(sy + 1) * plane.w];
            for ox in 0..ow {
                let sx = (ox * step).min(plane.w - 1);
                vals.push(row[sx].to_f32());
            }
        }
    });
    let mut finite: Vec<f32> = vals.iter().copied().filter(|x| x.is_finite()).collect();
    if finite.is_empty() {
        return Ok(crate::figure_render::SlicePayload { w: ow as u32, h: oh as u32, u8_bytes: vec![128u8; ow * oh] });
    }
    finite.sort_by(f32::total_cmp);
    let lo = finite[((finite.len() - 1) as f64 * 0.01).round() as usize];
    let hi = finite[((finite.len() - 1) as f64 * 0.99).round() as usize];
    let inv = 1.0 / (hi - lo).max(1e-6);
    let u8_bytes: Vec<u8> = vals
        .into_iter()
        .map(|x| if x.is_finite() { (((x - lo) * inv).clamp(0.0, 1.0) * 255.0).round() as u8 } else { 128 })
        .collect();
    Ok(crate::figure_render::SlicePayload { w: ow as u32, h: oh as u32, u8_bytes })
}

fn iso_cmd(o: &Opts) -> Result<Value> {
    use std::sync::Arc;
    let from_spec = match o.get("from") {
        Some(p) => Some(crate::figure_spec::load_figure_spec(Path::new(p))?.0),
        None => None,
    };
    let input = o.input()?;
    let img = open_image(input)?;
    let roi = match o.get("roi") {
        Some(s) => Some(parse_roi_arg(s)?),
        None => from_spec.as_ref().and_then(|s| s.surface.roi),
    };
    let bin_override = match o.get("bin") {
        Some(s) => {
            let b = s.parse::<usize>().with_context(|| format!("--bin: `{s}`"))?.max(1);
            Some([b, b])
        }
        None => from_spec.as_ref().and_then(|s| s.surface.bin).map(|b| [b.max(1), b.max(1)]),
    };
    let apix_override = o.number("pixel")?.map(|p| [p as f32; 3]);
    let smooth_sigma = match o.signed_f32("smooth")? {
        Some(s) => s.max(0.0),
        None => from_spec.as_ref().map(|s| s.surface.smooth_sigma).unwrap_or(0.0),
    };
    let stride = o
        .get("stride")
        .map(|s| s.parse::<usize>().with_context(|| format!("--stride: `{s}`")))
        .transpose()?
        .unwrap_or_else(|| from_spec.as_ref().map(|s| s.surface.stride).unwrap_or(1));
    let mut level = o.signed_f32("level")?;
    let mut sigma = o.signed_f32("sigma")?;
    let mut volume_frac = o.number("volume-frac")?.map(|v| v as f32);
    if level.is_none() && sigma.is_none() && volume_frac.is_none() {
        if let Some(ref fs) = from_spec {
            match fs.surface.threshold.mode.as_str() {
                "volume" => volume_frac = fs.surface.threshold.volume_frac,
                "level" => level = fs.surface.threshold.level,
                _ => sigma = fs.surface.threshold.sigma,
            }
        }
    }
    let invert = if o.flag("bright") {
        false
    } else {
        from_spec.as_ref().map(|s| s.surface.threshold.invert).unwrap_or(true)
    };
    let cap = o.flag("cap") || from_spec.as_ref().is_some_and(|s| s.surface.cap);

    let grid = Arc::new(crate::density_grid::DensityGrid::load(
        &img, 1, 0, 0, roi, bin_override, smooth_sigma, apix_override, &crate::jobs::CLI_CANCEL,
    )?);

    let zone_radius = o
        .number("zone-radius")?
        .map(|v| v as f32)
        .unwrap_or_else(|| from_spec.as_ref().map(|s| s.color.zone_radius_a).unwrap_or(18.0));
    let labels_path = o.get("labels").map(str::to_string).or_else(|| {
        from_spec
            .as_ref()
            .filter(|s| s.color.mode == "labels")
            .and_then(|s| s.color.labels_path.clone())
    });
    let labels_opt = if let Some(ref lpath) = labels_path {
        let info = img.info();
        Some(crate::labels::Labels::load(Path::new(lpath), info.width, info.height, info.size_z)?)
    } else {
        None
    };
    let pdb_opt = if let Some(ppath) = o.get("pdb") {
        Some(crate::pdb_mesh::parse_structure(Path::new(ppath))?)
    } else {
        None
    };
    let mut pdb_transform = match o.get("transform") {
        Some(tp) => Some(parse_transform_file(tp)?),
        None => None,
    };
    if o.flag("fitmap") {
        if let Some(ref st) = pdb_opt {
            let start = pdb_transform.unwrap_or(crate::geom3::MAT4_IDENTITY);
            let fit = run_fit_rigid_helper(&grid, st, o, start, &crate::jobs::CLI_CANCEL)?;
            pdb_transform = Some(fit.transform);
        }
    }
    let scalar_vol_path = o.get("scalar-volume").map(str::to_string);
    let scalar_grid_opt = if let Some(ref spath) = scalar_vol_path {
        let simg = open_image(spath)?;
        Some(Arc::new(crate::density_grid::DensityGrid::load(
            &simg, 2, 0, 0, None, None, 0.0, apix_override, &crate::jobs::CLI_CANCEL,
        )?))
    } else {
        None
    };
    let scalar_range = o.get("range").map(parse_range_arg).transpose()?;
    let cmap = o
        .get("colormap")
        .map(parse_colormap_arg)
        .unwrap_or_else(|| {
            from_spec
                .as_ref()
                .map(|s| parse_colormap_arg(&s.color.colormap))
                .unwrap_or(crate::color_zone::Colormap::Viridis)
        });

    let color = if labels_opt.is_some() {
        Some(crate::iso_pipeline::IsoColorSpec::Labels {
            radius_a: zone_radius,
            other_rgb: [214, 210, 202],
        })
    } else if let Some(ref spath) = scalar_vol_path {
        Some(crate::iso_pipeline::IsoColorSpec::Volume {
            path: spath.clone(),
            colormap: cmap,
            range: scalar_range,
            other_rgb: [214, 210, 202],
        })
    } else if let Some(ppath) = o.get("pdb") {
        Some(crate::iso_pipeline::IsoColorSpec::Pdb {
            path: ppath.to_string(),
            radius_a: zone_radius,
            other_rgb: [214, 210, 202],
            transform: pdb_transform,
        })
    } else if let Some(sc) = o.get("scalar") {
        let field = match sc.to_ascii_lowercase().as_str() {
            "radial" => {
                let info = img.info();
                crate::color_zone::ScalarField::Radial {
                    center_px: [info.width as f32 * 0.5, info.height as f32 * 0.5, info.size_z as f32 * 0.5],
                }
            }
            _ => crate::color_zone::ScalarField::Axis { dir: [0.0, 0.0, 1.0] },
        };
        Some(crate::iso_pipeline::IsoColorSpec::Scalar {
            field,
            colormap: cmap,
            range: scalar_range,
            other_rgb: [214, 210, 202],
        })
    } else {
        None
    };

    let req = crate::iso_pipeline::DensityIsoReq {
        token: 1,
        c: 0,
        t: 0,
        level,
        sigma,
        volume_frac,
        invert,
        smooth_sigma,
        stride,
        cap,
        roi,
        bin_override,
        max_tris: None,
        apix_override,
        color,
    };
    let (cached, tmvm_bytes) = crate::iso_pipeline::build_density_iso(
        grid.clone(),
        1,
        &req,
        labels_opt.as_ref(),
        pdb_opt.as_ref(),
        scalar_grid_opt.as_deref(),
        &crate::jobs::CLI_CANCEL,
    )?;

    let out_tmvm = o.get("out").map(PathBuf::from);
    if let Some(ref p) = out_tmvm {
        if let Some(dir) = p.parent() {
            if !dir.as_os_str().is_empty() {
                std::fs::create_dir_all(dir)?;
            }
        }
        std::fs::write(p, &tmvm_bytes)?;
    }

    let dust_size = o.signed_f32("dust-size")?.unwrap_or(0.0).max(0.0);
    let filter = crate::mesh_components::DustFilter {
        metric: crate::mesh_components::DustMetric::Size,
        limit: dust_size,
        hidden: vec![],
    };
    let base_apix = [
        grid.spacing_a[0] / grid.step[0].max(1e-6),
        grid.spacing_a[1] / grid.step[1].max(1e-6),
        grid.spacing_a[2] / grid.step[2].max(1e-6),
    ];
    let mut exported_glb = None;
    if let Some(gpath) = o.get("glb") {
        let stats = cached.export_mesh_file(Path::new(gpath), &filter, base_apix, "Å")?;
        exported_glb = Some(json!({ "path": gpath, "stats": stats }));
    }
    let mut exported_obj = None;
    if let Some(opath) = o.get("obj") {
        let stats = cached.export_mesh_file(Path::new(opath), &filter, base_apix, "Å")?;
        exported_obj = Some(json!({ "path": opath, "stats": stats }));
    }

    Ok(json!({
        "command": "iso",
        "input": input,
        "meta": cached.meta(),
        "tmvmPath": out_tmvm.map(|p| p.to_string_lossy().into_owned()),
        "tmvmBytes": tmvm_bytes.len(),
        "glb": exported_glb,
        "obj": exported_obj,
    }))
}

fn mol_cmd(o: &Opts) -> Result<Value> {
    let input = o.input()?;
    let st = crate::pdb_mesh::parse_structure(Path::new(input))?;
    let transform = match o.get("transform") {
        Some(tp) => parse_transform_file(tp)?,
        None => crate::geom3::MAT4_IDENTITY,
    };
    let (dims, apix_a, origin_a) = if let Some(rpath) = o.get("ref") {
        let img = open_image(rpath)?;
        let info = img.info();
        let apix_ov = o.number("pixel")?.map(|p| [p as f32; 3]);
        let (a, org) = crate::iso_pipeline::image_physical_frame(&img, apix_ov);
        ([info.width as u32, info.height as u32, info.size_z as u32], a, org)
    } else {
        let p = o.number("pixel")?.unwrap_or(1.0) as f32;
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for a in &st.atoms {
            let pt = crate::geom3::mat4_transform_point(&transform, [a.xyz[0] as f64, a.xyz[1] as f64, a.xyz[2] as f64]);
            for k in 0..3 {
                lo[k] = lo[k].min(pt[k] as f32);
                hi[k] = hi[k].max(pt[k] as f32);
            }
        }
        if lo[0].is_finite() {
            let pad = 12.0f32;
            let org = [lo[0] - pad, lo[1] - pad, lo[2] - pad];
            let dims = [
                (((hi[0] - lo[0] + 2.0 * pad) / p).ceil() as u32).max(16),
                (((hi[1] - lo[1] + 2.0 * pad) / p).ceil() as u32).max(16),
                (((hi[2] - lo[2] + 2.0 * pad) / p).ceil() as u32).max(16),
            ];
            (dims, [p, p, p], org)
        } else {
            ([256, 256, 256], [p, p, p], [0.0, 0.0, 0.0])
        }
    };
    let repr = match o.get("repr").unwrap_or("cartoon").to_ascii_lowercase().as_str() {
        "tube" => crate::pdb_mesh::MolRepresentation::Tube {
            radius_a: o.get("radius").map(|s| s.parse::<f32>()).transpose()?.unwrap_or(1.8),
        },
        "spheres" | "goodsell" => crate::pdb_mesh::MolRepresentation::Spheres {
            goodsell_radii: o.get("repr").unwrap_or("spheres").eq_ignore_ascii_case("goodsell"),
            residue_lod: false,
        },
        "surface" | "molmap" => crate::pdb_mesh::MolRepresentation::Surface {
            resolution_a: o.get("res").map(|s| s.parse::<f32>()).transpose()?.unwrap_or(6.0),
        },
        _ => crate::pdb_mesh::MolRepresentation::Cartoon {
            scale: o.get("scale").map(|s| s.parse::<f32>()).transpose()?.unwrap_or(1.0),
            nucleic_rungs: true,
        },
    };
    let color_mode = match o.get("color").unwrap_or("chain").to_ascii_lowercase().as_str() {
        "ss" | "secondary" => crate::pdb_mesh::MolColorMode::SecondaryStructure,
        "bfactor" | "plddt" => crate::pdb_mesh::MolColorMode::BFactor,
        "goodsell" => crate::pdb_mesh::MolColorMode::Goodsell,
        "element" => crate::pdb_mesh::MolColorMode::Element,
        _ => crate::pdb_mesh::MolColorMode::Chain,
    };
    let bytes = crate::pdb_mesh::encode_structure_tmvm_in_frame(
        &st,
        dims,
        apix_a,
        origin_a,
        &transform,
        2,
        &repr,
        color_mode,
    )?;
    let out_tmvm = o.get("out").map(PathBuf::from);
    if let Some(ref p) = out_tmvm {
        if let Some(dir) = p.parent() {
            if !dir.as_os_str().is_empty() {
                std::fs::create_dir_all(dir)?;
            }
        }
        std::fs::write(p, &bytes)?;
    }
    Ok(json!({
        "command": "mol",
        "input": input,
        "atoms": st.atoms.len(),
        "residues": st.residues.len(),
        "chains": st.chains.len(),
        "ssSource": st.ss_source,
        "tmvmPath": out_tmvm.map(|p| p.to_string_lossy().into_owned()),
        "tmvmBytes": bytes.len(),
    }))
}

fn fitmap_cmd(o: &Opts) -> Result<Value> {
    let vol_path = o.input()?;
    let pdb_path = o
        .more
        .first()
        .map(String::as_str)
        .or_else(|| o.get("pdb"))
        .ok_or_else(|| anyhow!("tmv fitmap requires <vol.mrc> <model.pdb|cif>"))?;
    let img = open_image(vol_path)?;
    let apix_override = o.number("pixel")?.map(|p| [p as f32; 3]);
    let smooth_sigma = o.signed_f32("smooth")?.unwrap_or(0.0).max(0.0);
    let start = match o.get("start") {
        Some(sp) => parse_transform_file(sp)?,
        None => crate::geom3::MAT4_IDENTITY,
    };
    let grid = crate::density_grid::DensityGrid::load(
        &img, 1, 0, 0, None, None, smooth_sigma, apix_override, &crate::jobs::CLI_CANCEL,
    )?;
    let st = crate::pdb_mesh::parse_structure(Path::new(pdb_path))?;
    let fit = run_fit_rigid_helper(&grid, &st, o, start, &crate::jobs::CLI_CANCEL)?;
    let (apix_a, origin_a) = crate::iso_pipeline::image_physical_frame(&img, apix_override);
    let mol_to_pixel = crate::iso_pipeline::mol_to_pixel_mat4(apix_a, origin_a, &fit.transform);
    let mol_normal_mat = crate::iso_pipeline::mol_normal_mat3(apix_a, &fit.transform);

    let out_pdb_sha = if let Some(out_pdb) = o.get("out-pdb") {
        let note = format!("VOLUME={} CORR={:.4} SHIFT={:.2}A ROT={:.2}DEG", vol_path, fit.cc_after, fit.shift_a, fit.angle_deg);
        Some(crate::pdb_mesh::write_transformed_pdb(Path::new(pdb_path), Path::new(out_pdb), &fit.transform, Some(&note))?)
    } else {
        None
    };

    let res = json!({
        "command": "fitmap",
        "volume": vol_path,
        "model": pdb_path,
        "fit": fit,
        "molToPixel": mol_to_pixel,
        "molNormalMat": mol_normal_mat,
        "outPdb": o.get("out-pdb"),
        "outPdbSha256": out_pdb_sha,
    });
    if let Some(out_json) = o.get("out") {
        let p = Path::new(out_json);
        if let Some(dir) = p.parent() {
            if !dir.as_os_str().is_empty() {
                std::fs::create_dir_all(dir)?;
            }
        }
        std::fs::write(p, serde_json::to_vec_pretty(&res)?)?;
    }
    Ok(res)
}

fn parse_csv_f64(s: &str, expect: usize, name: &str) -> Result<Vec<f64>> {
    let vals: Vec<f64> = s
        .split(',')
        .map(|p| p.trim().parse::<f64>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .with_context(|| format!("invalid numeric list for --{name}: `{s}`"))?;
    if vals.len() != expect {
        bail!("E_INVALID_ARGS: --{name} expects {expect} comma-separated numbers, got {}", vals.len());
    }
    Ok(vals)
}

fn dock_cmd(o: &Opts) -> Result<Value> {
    let vol_path = o.input()?;
    let model_path = o
        .more
        .first()
        .map(String::as_str)
        .or_else(|| o.get("model"))
        .or_else(|| o.get("pdb"))
        .ok_or_else(|| anyhow!("tmv dock requires <vol.mrc> <model.pdb|cif>"))?;

    let mut req = crate::dock::DockRequest::default();
    req.input = vol_path.to_string();
    req.model = model_path.to_string();
    req.labels = o.get("labels").map(str::to_string);
    req.proposal_map = o.get("proposal-map").map(str::to_string);
    if let Some(p) = o.get("preset") {
        req.preset = p.to_string();
    }
    if let Some(t) = o.get("target") {
        req.domain.kind = t.to_string();
    }
    req.domain.layer = o.get("layer").map(str::to_string);
    req.domain.reference_layer = o.get("reference-layer").map(str::to_string);
    if let Some(s) = o.get("side") {
        req.domain.side = match s.trim().to_ascii_lowercase().as_str() {
            "inside" => crate::dock::domain::SurfaceSide::Inside,
            "outside" => crate::dock::domain::SurfaceSide::Outside,
            "toward_layer" | "toward-layer" => crate::dock::domain::SurfaceSide::TowardLayer,
            "away_from_layer" | "away-from-layer" => crate::dock::domain::SurfaceSide::AwayFromLayer,
            "both" => crate::dock::domain::SurfaceSide::Both,
            other => bail!("E_INVALID_ARGS: unknown --side `{other}` (use inside|outside|toward_layer|away_from_layer|both)"),
        };
    }
    if let Some(s) = o.get("at-a") {
        let v = parse_csv_f64(s, 3, "at-a")?;
        req.domain.at_a = Some([v[0], v[1], v[2]]);
    }
    req.domain.radius_a = o.number("radius-a")?;
    req.domain.anchors_file = o.get("anchors-file").map(str::to_string);
    if let Some(s) = o.get("roi") {
        let v = parse_csv_f64(s, 6, "roi")?;
        req.domain.roi_vox = Some([v[0] as usize, v[1] as usize, v[2] as usize, v[3] as usize, v[4] as usize, v[5] as usize]);
    }
    if let Some(s) = o.get("height-a") {
        let v = parse_csv_f64(s, 2, "height-a")?;
        req.domain.height_a = Some([v[0], v[1]]);
    }
    if let Some(s) = o.get("distance-a") {
        let v = parse_csv_f64(s, 2, "distance-a")?;
        req.domain.distance_range_a = Some([v[0], v[1]]);
    }
    req.domain.k1_min_inv_nm = o.signed_f32("k1-min")?.map(|v| v as f64);
    req.domain.k1_max_inv_nm = o.signed_f32("k1-max")?.map(|v| v as f64);
    req.domain.k2_min_inv_nm = o.signed_f32("k2-min")?.map(|v| v as f64);
    req.domain.k2_max_inv_nm = o.signed_f32("k2-max")?.map(|v| v as f64);
    req.domain.tilt_max_deg = o.number("tilt-max")?;
    req.domain.spin_step_deg = o.number("spin-step")?;
    if let Some(m) = o.get("multiplicity") {
        req.multiplicity = m.to_string();
    }
    if let Some(sym) = o.get("symmetry") {
        req.symmetry = sym.to_string();
    }
    if let Some(k) = o.number("top")? {
        req.top_k = (k.round() as usize).clamp(1, 256);
    }
    req.pixel_override = o.number("pixel")?;
    req.resolution_a = o.number("res")?;
    if let Some(s) = o.get("tilts") {
        let v = parse_csv_f64(s, 2, "tilts")?;
        req.tilts_deg = Some([v[0], v[1]]);
    }
    if let Some(a) = o.signed_f32("tilt-axis")? {
        req.tilt_axis_deg = a as f64;
    }
    if let Some(pol) = o.get("polarity") {
        req.polarity = match pol.trim().to_ascii_lowercase().as_str() {
            "dark" => crate::dock::evidence::Polarity::Dark,
            "bright" => crate::dock::evidence::Polarity::Bright,
            "auto" => crate::dock::evidence::Polarity::Auto,
            other => bail!("E_INVALID_ARGS: unknown --polarity `{other}` (use auto|dark|bright)"),
        };
    } else if o.flag("bright") {
        req.polarity = crate::dock::evidence::Polarity::Bright;
    }
    if let Some(pl) = o.number("min-plddt")? {
        req.prep.min_plddt = pl;
    }
    req.out_json = o.get("out").map(str::to_string);
    req.out_cif = o.get("out-cif").map(str::to_string);
    req.out_sta_csv = o.get("out-sta").map(str::to_string);

    if o.flag("dry-run") {
        let p = crate::dock::plan(&req)?;
        return Ok(json!({ "command": "dock", "dryRun": true, "plan": p }));
    }

    let manifest = crate::dock::run(&req, None)?;
    // Strip heavy qcPatch float arrays from stdout summary while keeping them intact in `.dock.json`!
    let mut val = serde_json::to_value(&manifest)?;
    if let Some(insts) = val.get_mut("instances").and_then(Value::as_array_mut) {
        for inst in insts {
            if let Some(obj) = inst.as_object_mut() {
                obj.remove("qcPatch");
            }
        }
    }
    if let Some(obj) = val.as_object_mut() {
        obj.insert("command".into(), json!("dock"));
        obj.insert("outJson".into(), json!(req.out_json));
        obj.insert("outCif".into(), json!(req.out_cif));
        obj.insert("outStaCsv".into(), json!(req.out_sta_csv));
    }
    Ok(val)
}

fn figure_cmd(o: &Opts) -> Result<Value> {
    use sha2::{Digest, Sha256};
    use std::sync::Arc;
    use crate::figure_render::{load_bundle, render_headless, write_bundle, RenderAssets};
    use crate::figure_spec::{fast_file_fingerprint, load_figure_spec, semantic_scene_hash, FigureSpecV2, MoleculeSpec};

    // Fast path: render an existing portable bundle exported on a headless compute node
    if let Some(bdir) = o.get("render-bundle") {
        let assets = load_bundle(Path::new(bdir))?;
        // CRITICAL: check `--dry-run` BEFORE launching Chromium or writing any files!
        if o.flag("dry-run") {
            return Ok(json!({
                "command": "figure",
                "dryRun": true,
                "fromBundle": bdir,
                "out": o.get("out"),
                "spec": assets.spec,
                "sceneHash": semantic_scene_hash(&assets.spec),
                "sideEffects": "none",
            }));
        }
        let mut assets = assets;
        let out_png = o.get("out").ok_or_else(|| anyhow!("--render-bundle requires --out <fig.png>"))?;
        let outcome = match render_headless(&assets, Duration::from_secs(120)) {
            Ok(r) => r,
            Err(e) if e.to_string().contains("RENDERER_UNAVAILABLE") => {
                return Ok(json!({
                    "command": "figure",
                    "code": "RENDERER_UNAVAILABLE",
                    "error": format!("{e:#}"),
                    "hint": "Install Chrome/Chromium or set TMV_CHROME to render this bundle"
                }));
            }
            Err(e) => return Err(e),
        };
        let out_p = Path::new(out_png);
        if let Some(dir) = out_p.parent() {
            if !dir.as_os_str().is_empty() {
                std::fs::create_dir_all(dir)?;
            }
        }
        std::fs::write(out_p, &outcome.png_bytes)?;
        let png_sha = format!("{:x}", Sha256::digest(&outcome.png_bytes));
        assets.spec.provenance["pngSha256"] = json!(png_sha);
        assets.spec.provenance["glRenderer"] = json!(outcome.gl_renderer);
        assets.spec.provenance["actualSS"] = json!(outcome.actual_ss);
        let sidecar = format!("{out_png}.figure.json");
        std::fs::write(&sidecar, serde_json::to_vec_pretty(&assets.spec)?)?;
        return Ok(json!({
            "command": "figure",
            "fromBundle": bdir,
            "png": out_png,
            "figureJson": sidecar,
            "pngSha256": png_sha,
            "widthPx": outcome.width_px,
            "heightPx": outcome.height_px,
            "actualSS": outcome.actual_ss,
            "glRenderer": outcome.gl_renderer,
            "legendSpec": outcome.legend_spec,
            "scaleBar": outcome.scale_bar,
        }));
    }

    let mut warnings: Vec<String> = Vec::new();
    let (mut spec, from_loaded) = match o.get("from") {
        Some(fp) => {
            let (s, w) = load_figure_spec(Path::new(fp))?;
            warnings.extend(w);
            (s, true)
        }
        None => (FigureSpecV2::default(), false),
    };

    let vol_path: Option<String> = o
        .input
        .clone()
        .or_else(|| (!spec.source.path.is_empty()).then(|| spec.source.path.clone()));
    let mut pdb_path: Option<String> = o
        .get("pdb")
        .map(str::to_string)
        .or_else(|| spec.molecule.as_ref().map(|m| m.path.clone()).filter(|p| !p.is_empty()));

    if vol_path.is_none() && pdb_path.is_none() {
        bail!("tmv figure requires an input <vol.mrc>, --from <ref.figure.json>, or --pdb <model.pdb>");
    }

    let out_png = o.get("out").map(str::to_string);
    let bundle_dir = o.get("bundle").map(str::to_string);
    let dry_run = o.flag("dry-run");
    if !dry_run && out_png.is_none() && bundle_dir.is_none() {
        bail!("tmv figure requires --out <fig.png>, --bundle <DIR>, or --dry-run");
    }

    // Apply style, view, layout & annotation overrides onto canonical FigureSpecV2
    if let Some(p) = o.get("preset") {
        spec.style.preset = p.to_ascii_lowercase();
    }
    if let Some(g) = o.signed_f32("glass")? {
        let mut fig_obj = spec.style.fig.as_object().cloned().unwrap_or_default();
        fig_obj.insert("glassOpacity".into(), json!(g.clamp(0.0, 0.95)));
        spec.style.fig = Value::Object(fig_obj);
    }
    if o.flag("panorama") || o.get("view").is_some_and(|v| v.eq_ignore_ascii_case("panorama")) {
        spec.output.kind = "panorama".into();
        spec.output.crop = false;
    } else if let Some(v) = o.get("view") {
        spec.output.kind = "single".into();
        spec.camera.right = None;
        spec.camera.up = None;
        spec.camera.back = None;
        match v.to_ascii_lowercase().as_str() {
            "front" | "xy" => { spec.camera.yaw = 0.0; spec.camera.pitch = 0.0; }
            "side" | "xz" => { spec.camera.yaw = 0.0; spec.camera.pitch = std::f64::consts::FRAC_PI_2; }
            "yz" => { spec.camera.yaw = std::f64::consts::FRAC_PI_2; spec.camera.pitch = 0.0; }
            "oblique" | "iso" => { spec.camera.yaw = 0.55; spec.camera.pitch = 0.42; }
            other => bail!("--view: unknown `{other}` (use front|oblique|side|yz|panorama)"),
        }
    }
    if let Some(y) = o.signed_f32("yaw")? {
        spec.camera.yaw = y as f64;
        spec.camera.right = None;
        spec.camera.up = None;
        spec.camera.back = None;
    }
    if let Some(p) = o.signed_f32("pitch")? {
        spec.camera.pitch = p as f64;
        spec.camera.right = None;
        spec.camera.up = None;
        spec.camera.back = None;
    }
    if let Some(sz) = o.get("size") {
        spec.output.long_side_px = sz.parse::<u32>().with_context(|| format!("--size: `{sz}`"))?.clamp(256, 8192);
    }
    if o.flag("no-legend") {
        spec.annotations.legend = false;
    } else if o.flag("legend") {
        spec.annotations.legend = true;
    }
    if o.flag("no-bar") {
        spec.annotations.scale_bar = false;
    }
    if o.flag("transparent") {
        spec.annotations.transparent_bg = true;
    }
    if let Some(s) = o.signed_f32("smooth")? {
        spec.surface.smooth_sigma = s.max(0.0);
    }
    if let Some(st) = o.get("stride") {
        spec.surface.stride = st.parse::<usize>().with_context(|| format!("--stride: `{st}`"))?.max(1);
    }
    if o.flag("cap") {
        spec.surface.cap = true;
    }
    if o.flag("bright") {
        spec.surface.threshold.invert = false;
    }
    if let Some(roi_s) = o.get("roi") {
        spec.surface.roi = Some(parse_roi_arg(roi_s)?);
    }
    if let Some(b_s) = o.get("bin") {
        spec.surface.bin = Some(b_s.parse::<usize>().with_context(|| format!("--bin: `{b_s}`"))?.max(1));
    }
    if let Some(ds) = o.signed_f32("dust-size")? {
        spec.surface.dust = json!({ "metric": "size", "limit": ds.max(0.0), "hidden": [] });
    }
    if let Some(sl) = o.signed_f32("slice")? {
        spec.slice.enabled = true;
        spec.slice.position = sl.clamp(0.0, 1.0);
    }
    if let Some(zr) = o.number("zone-radius")? {
        spec.color.zone_radius_a = zr as f32;
    }
    if let Some(cm) = o.get("colormap") {
        spec.color.colormap = cm.to_ascii_lowercase();
    }
    if let Some(r_s) = o.get("range") {
        spec.color.scalar_range = Some(parse_range_arg(r_s)?);
    }
    if let Some(sl) = o.get("scalar-label") {
        spec.color.scalar_label = Some(sl.to_string());
    }
    if let Some(su) = o.get("scalar-unit") {
        spec.color.scalar_unit = Some(su.to_string());
    }

    // Threshold policy resolution (handles `--from` cross-volume safety cleanly)
    let cross_vol = from_loaded && o.input.is_some() && o.input.as_deref() != Some(spec.source.path.as_str());
    if let Some(lvl) = o.signed_f32("level")? {
        spec.surface.threshold.mode = "level".into();
        spec.surface.threshold.level = Some(lvl);
        spec.surface.threshold.sigma = None;
        spec.surface.threshold.volume_frac = None;
    } else if let Some(vf) = o.number("volume-frac")? {
        spec.surface.threshold.mode = "volume".into();
        spec.surface.threshold.volume_frac = Some(vf as f32);
        spec.surface.threshold.level = None;
        spec.surface.threshold.sigma = None;
    } else if let Some(sig) = o.signed_f32("sigma")? {
        spec.surface.threshold.mode = "sigma".into();
        spec.surface.threshold.sigma = Some(sig);
        spec.surface.threshold.level = None;
        spec.surface.threshold.volume_frac = None;
    } else if let Some(tmode) = o.get("threshold") {
        let m = tmode.to_ascii_lowercase();
        if m == "level" && cross_vol && !o.flag("force-level") {
            bail!("--threshold level across different volumes requires --force-level (scales may differ); prefer --threshold sigma or --threshold volume");
        }
        spec.surface.threshold.mode = m;
    } else if cross_vol && spec.surface.threshold.mode == "level" && !o.flag("force-level") {
        warnings.push("rebound --from onto a different volume: switched threshold mode from `level` to `sigma` (pass --threshold level --force-level to keep raw level)".into());
        spec.surface.threshold.mode = "sigma".into();
    }

    // Resolve color mode overrides
    if let Some(lpath) = o.get("labels") {
        spec.color.mode = "labels".into();
        spec.color.labels_path = Some(lpath.to_string());
    } else if let Some(sv) = o.get("scalar-volume") {
        spec.color.mode = "volume".into();
        spec.color.scalar_volume_path = Some(sv.to_string());
    } else if let Some(sc) = o.get("scalar") {
        spec.color.mode = "scalar".into();
        spec.color.scalar_kind = Some(sc.to_ascii_lowercase());
    }

    if dry_run {
        if let Some(ref vp) = vol_path {
            spec.source.path = vp.clone();
        }
        return Ok(json!({
            "command": "figure",
            "dryRun": true,
            "spec": spec,
            "sceneHash": semantic_scene_hash(&spec),
            "warnings": warnings,
        }));
    }

    let cancel = &crate::jobs::CLI_CANCEL;
    let apix_override = o.number("pixel")?.map(|p| [p as f32; 3]);
    let mut autoseg_report: Option<Value> = None;
    let mut fit_report: Option<Value> = None;
    let mut iso_tmvm: Option<Vec<u8>> = None;
    let mut iso_meta_val: Value = Value::Null;
    let mut mol_tmvm: Option<Vec<u8>> = None;
    let mut slice_payload: Option<crate::figure_render::SlicePayload> = None;
    let mut exported_glb = None;
    let mut exported_obj = None;

    // Step 1: Optional zero-click `--autoseg` (acquires GPU lock strictly for autoseg and drops BEFORE Chrome!)
    if o.flag("autoseg") && o.get("labels").is_none() {
        let vp = vol_path
            .as_deref()
            .ok_or_else(|| anyhow!("--autoseg requires an input volume"))?;
        let auto_labels_path = if let Some(ref png) = out_png {
            PathBuf::from(format!("{png}.autoseg.labels.tif"))
        } else if let Some(ref bd) = bundle_dir {
            Path::new(bd).join("autoseg.labels.tif")
        } else {
            bail!("no output destination for --autoseg labels");
        };
        let aopts = parse_autoseg_opts(o)?;
        let prog = Progress::new();
        let rep = {
            let _turn = gpu_turn();
            crate::autoseg::segment_file(vp, &auto_labels_path, &aopts, false, &cancel, &|st, d, t| {
                prog.report(st, d, t);
            })?
        };
        prog.done();
        spec.color.mode = "labels".into();
        spec.color.labels_path = Some(rep.labels.clone());
        autoseg_report = Some(serde_json::to_value(&rep)?);
    }

    // Step 2: Load density volume (if present), optionally fit PDB or load multi-instance `--dock` manifest
    let mut vol_dims: Option<[u32; 3]> = None;
    let mut vol_apix: Option<[f32; 3]> = None;
    let mut vol_origin: Option<[f32; 3]> = None;
    let dock_manifest = match o.get("dock") {
        Some(dp) => Some((dp.to_string(), crate::dock::io::read_dock_json(Path::new(dp))?)),
        None => None,
    };
    if pdb_path.is_none() {
        if let Some((_, ref dm)) = dock_manifest {
            pdb_path = Some(dm.model_path.clone());
        }
    }
    let mut pdb_struct = match pdb_path {
        Some(ref pp) => Some(crate::pdb_mesh::parse_structure(Path::new(pp))?),
        None => None,
    };
    let mut pdb_transform = match o.get("transform") {
        Some(tp) => Some(parse_transform_file(tp)?),
        None => spec.molecule.as_ref().and_then(|m| m.transform_a),
    };

    if let Some(ref vp) = vol_path {
        let img = open_image(vp)?;
        let info = img.info();
        let (apix_a, origin_a) = crate::iso_pipeline::image_physical_frame(&img, apix_override);
        vol_dims = Some([info.width as u32, info.height as u32, info.size_z as u32]);
        vol_apix = Some(apix_a);
        vol_origin = Some(origin_a);

        spec.source.path = vp.clone();
        spec.source.dims = [info.width as u32, info.height as u32, info.size_z as u32];
        spec.source.apix_a = apix_a;
        spec.source.origin_a = origin_a;
        spec.source.fingerprint = fast_file_fingerprint(Path::new(vp));

        let grid = Arc::new(crate::density_grid::DensityGrid::load(
            &img,
            1,
            0,
            0,
            spec.surface.roi,
            spec.surface.bin.map(|b| [b.max(1), b.max(1)]),
            spec.surface.smooth_sigma,
            apix_override,
            &cancel,
        )?);
        spec.source.stats = json!({
            "rawMean": grid.raw_mean,
            "rawStd": grid.raw_std,
            "mean": grid.mean,
            "std": grid.std,
        });

        if o.flag("fitmap") {
            if let Some(ref st) = pdb_struct {
                let start = pdb_transform.unwrap_or(crate::geom3::MAT4_IDENTITY);
                let fit = run_fit_rigid_helper(&grid, st, o, start, &crate::jobs::CLI_CANCEL)?;
                pdb_transform = Some(fit.transform);
                fit_report = Some(serde_json::to_value(&fit)?);
            }
        }

        if spec.surface.enabled {
            let labels_opt = if spec.color.mode == "labels" {
                if let Some(ref lp) = spec.color.labels_path {
                    Some(crate::labels::Labels::load(Path::new(lp), info.width, info.height, info.size_z)?)
                } else {
                    None
                }
            } else {
                None
            };
            let scalar_grid_opt = if spec.color.mode == "volume" {
                if let Some(ref sp) = spec.color.scalar_volume_path {
                    let simg = open_image(sp)?;
                    Some(Arc::new(crate::density_grid::DensityGrid::load(
                        &simg, 2, 0, 0, None, None, 0.0, apix_override, &crate::jobs::CLI_CANCEL,
                    )?))
                } else {
                    None
                }
            } else {
                None
            };
            let cmap = parse_colormap_arg(&spec.color.colormap);
            let color_spec = match spec.color.mode.as_str() {
                "labels" if labels_opt.is_some() => Some(crate::iso_pipeline::IsoColorSpec::Labels {
                    radius_a: spec.color.zone_radius_a,
                    other_rgb: spec.color.other_rgb,
                }),
                "volume" if scalar_grid_opt.is_some() => Some(crate::iso_pipeline::IsoColorSpec::Volume {
                    path: spec.color.scalar_volume_path.clone().unwrap_or_default(),
                    colormap: cmap,
                    range: spec.color.scalar_range,
                    other_rgb: spec.color.other_rgb,
                }),
                "pdb" if pdb_struct.is_some() => Some(crate::iso_pipeline::IsoColorSpec::Pdb {
                    path: pdb_path.clone().unwrap_or_default(),
                    radius_a: spec.color.zone_radius_a,
                    other_rgb: spec.color.other_rgb,
                    transform: pdb_transform,
                }),
                "scalar" => {
                    let field = match spec.color.scalar_kind.as_deref().unwrap_or("height") {
                        "radial" => crate::color_zone::ScalarField::Radial {
                            center_px: [info.width as f32 * 0.5, info.height as f32 * 0.5, info.size_z as f32 * 0.5],
                        },
                        _ => crate::color_zone::ScalarField::Axis { dir: [0.0, 0.0, 1.0] },
                    };
                    Some(crate::iso_pipeline::IsoColorSpec::Scalar {
                        field,
                        colormap: cmap,
                        range: spec.color.scalar_range,
                        other_rgb: spec.color.other_rgb,
                    })
                }
                _ => None,
            };

            let (req_level, req_sigma, req_vf) = match spec.surface.threshold.mode.as_str() {
                "level" => (spec.surface.threshold.level, None, None),
                "volume" => (None, None, spec.surface.threshold.volume_frac),
                _ => (None, spec.surface.threshold.sigma.or(Some(1.5)), None),
            };
            let req = crate::iso_pipeline::DensityIsoReq {
                token: 1,
                c: 0,
                t: 0,
                level: req_level,
                sigma: req_sigma,
                volume_frac: req_vf,
                invert: spec.surface.threshold.invert,
                smooth_sigma: spec.surface.smooth_sigma,
                stride: spec.surface.stride,
                cap: spec.surface.cap,
                roi: spec.surface.roi,
                bin_override: spec.surface.bin.map(|b| [b.max(1), b.max(1)]),
                max_tris: None,
                apix_override,
                color: color_spec,
            };
            let (cached, tmvm_bytes) = crate::iso_pipeline::build_density_iso(
                grid.clone(),
                1,
                &req,
                labels_opt.as_ref(),
                pdb_struct.as_ref(),
                scalar_grid_opt.as_deref(),
                &cancel,
            )?;
            let meta = cached.meta();
            spec.surface.threshold.level = Some(meta.level);
            spec.surface.threshold.requested_level = Some(meta.requested_level);
            spec.surface.threshold.sigma = Some(meta.sigma);
            spec.surface.threshold.volume_frac = Some(meta.volume_frac);
            spec.color.scalar_range = meta.scalar_range;
            spec.color.zones = serde_json::to_value(&meta.zones)?;

            let dust_lim = spec.surface.dust.get("limit").and_then(Value::as_f64).unwrap_or(0.0) as f32;
            let filter = crate::mesh_components::DustFilter {
                metric: crate::mesh_components::DustMetric::Size,
                limit: dust_lim,
                hidden: vec![],
            };
            let base_apix = [
                grid.spacing_a[0] / grid.step[0].max(1e-6),
                grid.spacing_a[1] / grid.step[1].max(1e-6),
                grid.spacing_a[2] / grid.step[2].max(1e-6),
            ];
            if let Some(gpath) = o.get("glb") {
                let stats = cached.export_mesh_file(Path::new(gpath), &filter, base_apix, "Å")?;
                exported_glb = Some(json!({ "path": gpath, "stats": stats }));
            }
            if let Some(opath) = o.get("obj") {
                let stats = cached.export_mesh_file(Path::new(opath), &filter, base_apix, "Å")?;
                exported_obj = Some(json!({ "path": opath, "stats": stats }));
            }
            iso_meta_val = serde_json::to_value(&meta)?;
            iso_tmvm = Some(tmvm_bytes);
        }

        if spec.slice.enabled && spec.output.kind != "panorama" {
            slice_payload = Some(extract_xy_slice_u8(&img, spec.slice.position)?);
        }
    }

    // Step 3: Optional atomic molecule overlay (with volume's exact physical frame, or standalone bounds)
    if let Some(st) = pdb_struct.take() {
        let pp = pdb_path.clone().unwrap_or_default();
        let tf = if dock_manifest.is_some() {
            crate::geom3::MAT4_IDENTITY
        } else {
            pdb_transform.unwrap_or(crate::geom3::MAT4_IDENTITY)
        };
        let (dims, apix_a, origin_a) = if let (Some(d), Some(a), Some(org)) = (vol_dims, vol_apix, vol_origin) {
            (d, a, org)
        } else {
            let p = o.number("pixel")?.unwrap_or(1.0) as f32;
            let mut lo = [f32::INFINITY; 3];
            let mut hi = [f32::NEG_INFINITY; 3];
            for a in &st.atoms {
                let pt = crate::geom3::mat4_transform_point(&tf, [a.xyz[0] as f64, a.xyz[1] as f64, a.xyz[2] as f64]);
                for k in 0..3 {
                    lo[k] = lo[k].min(pt[k] as f32);
                    hi[k] = hi[k].max(pt[k] as f32);
                }
            }
            let pad = 10.0f32;
            let org = [lo[0] - pad, lo[1] - pad, lo[2] - pad];
            let d = [
                (((hi[0] - lo[0] + 2.0 * pad) / p).ceil() as u32).max(16),
                (((hi[1] - lo[1] + 2.0 * pad) / p).ceil() as u32).max(16),
                (((hi[2] - lo[2] + 2.0 * pad) / p).ceil() as u32).max(16),
            ];
            spec.source.dims = d;
            spec.source.apix_a = [p, p, p];
            spec.source.origin_a = org;
            (d, [p, p, p], org)
        };
        let repr_str = o
            .get("repr")
            .map(|s| s.to_ascii_lowercase())
            .or_else(|| spec.molecule.as_ref().map(|m| m.repr.clone()))
            .unwrap_or_else(|| "cartoon".into());
        let res_a = o
            .number("res")?
            .map(|v| v as f32)
            .or_else(|| spec.molecule.as_ref().map(|m| m.surface_res_a))
            .unwrap_or(6.0);
        let mol_color_str = o
            .get("mol-color")
            .map(|s| s.to_ascii_lowercase())
            .or_else(|| spec.molecule.as_ref().map(|m| m.color_mode.clone()))
            .unwrap_or_else(|| "chain".into());
        let repr = match repr_str.as_str() {
            "tube" => crate::pdb_mesh::MolRepresentation::Tube { radius_a: 1.8 },
            "spheres" | "goodsell" => crate::pdb_mesh::MolRepresentation::Spheres {
                goodsell_radii: repr_str == "goodsell",
                residue_lod: false,
            },
            "surface" | "molmap" => crate::pdb_mesh::MolRepresentation::Surface { resolution_a: res_a },
            _ => crate::pdb_mesh::MolRepresentation::Cartoon { scale: 1.0, nucleic_rungs: true },
        };
        let cm = match mol_color_str.as_str() {
            "ss" | "secondary" => crate::pdb_mesh::MolColorMode::SecondaryStructure,
            "bfactor" | "plddt" => crate::pdb_mesh::MolColorMode::BFactor,
            "goodsell" => crate::pdb_mesh::MolColorMode::Goodsell,
            "element" => crate::pdb_mesh::MolColorMode::Element,
            _ => crate::pdb_mesh::MolColorMode::Chain,
        };
        let bytes = crate::pdb_mesh::encode_structure_tmvm_in_frame(&st, dims, apix_a, origin_a, &tf, 2, &repr, cm)?;
        mol_tmvm = Some(bytes);
        if let Some((ref dpath, ref dm)) = dock_manifest {
            let show_n = if dm.multiplicity.eq_ignore_ascii_case("single") { 1 } else { dm.instances.len() };
            let inst_specs: Vec<crate::figure_spec::DockInstanceSpec> = dm
                .instances
                .iter()
                .take(show_n)
                .enumerate()
                .map(|(i, inst)| {
                    let m4 = inst.pose.to_mat4();
                    crate::figure_spec::DockInstanceSpec {
                        id: inst.id,
                        mol_to_pixel: crate::iso_pipeline::mol_to_pixel_mat4(apix_a, origin_a, &m4),
                        mol_normal_mat: crate::iso_pipeline::mol_normal_mat3(apix_a, &m4),
                        score: inst.score,
                        status: inst.status.clone(),
                        pick_id: (i as u32) + 1,
                    }
                })
                .collect();
            spec.dock = Some(crate::figure_spec::DockSceneSpec {
                manifest_path: dpath.clone(),
                model_name: dm.model_name.clone(),
                outcome: dm.outcome.clone(),
                certification_locked_p0: dm.certification_locked_p0,
                instances: inst_specs,
            });
        }
        spec.molecule = Some(MoleculeSpec {
            path: pp,
            repr: repr_str,
            surface_res_a: res_a,
            color_mode: mol_color_str,
            radius_a: 1.8,
            transform_a: pdb_transform,
            fit: fit_report.clone().unwrap_or(Value::Null),
        });
    }

    let scene_hash = semantic_scene_hash(&spec);
    spec.provenance = json!({
        "tmvVersion": VERSION,
        "sceneHash": scene_hash,
        "autoseg": autoseg_report,
        "warnings": warnings,
    });

    let assets = RenderAssets {
        spec,
        iso_tmvm,
        mol_tmvm,
        slice: slice_payload,
    };

    if let Some(ref bdir) = bundle_dir {
        let manifest = write_bundle(Path::new(bdir), &assets)?;
        if out_png.is_none() {
            return Ok(json!({
                "command": "figure",
                "bundleDir": bdir,
                "bundle": manifest,
                "sceneHash": scene_hash,
                "meta": iso_meta_val,
                "autoseg": autoseg_report,
                "fit": fit_report,
                "glb": exported_glb,
                "obj": exported_obj,
                "warnings": warnings,
            }));
        }
    }

    let outcome = match render_headless(&assets, Duration::from_secs(120)) {
        Ok(r) => r,
        Err(e) if e.to_string().contains("RENDERER_UNAVAILABLE") => {
            return Ok(json!({
                "command": "figure",
                "code": "RENDERER_UNAVAILABLE",
                "error": format!("{e:#}"),
                "bundleDir": bundle_dir,
                "hint": "Install Chrome/Chromium, set TMV_CHROME, or pass --bundle <DIR> to export a portable render bundle"
            }));
        }
        Err(e) => return Err(e),
    };

    let out_png = out_png.unwrap();
    let out_p = Path::new(&out_png);
    if let Some(dir) = out_p.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir)?;
        }
    }
    std::fs::write(out_p, &outcome.png_bytes)?;
    let png_sha = format!("{:x}", Sha256::digest(&outcome.png_bytes));
    let mut final_spec = assets.spec;
    final_spec.provenance["pngSha256"] = json!(png_sha);
    final_spec.provenance["glRenderer"] = json!(outcome.gl_renderer);
    final_spec.provenance["glVendor"] = json!(outcome.gl_vendor);
    final_spec.provenance["actualSS"] = json!(outcome.actual_ss);
    final_spec.provenance["widthPx"] = json!(outcome.width_px);
    final_spec.provenance["heightPx"] = json!(outcome.height_px);
    let sidecar = format!("{out_png}.figure.json");
    std::fs::write(&sidecar, serde_json::to_vec_pretty(&final_spec)?)?;

    Ok(json!({
        "command": "figure",
        "png": out_png,
        "figureJson": sidecar,
        "pngSha256": png_sha,
        "sceneHash": scene_hash,
        "widthPx": outcome.width_px,
        "heightPx": outcome.height_px,
        "actualSS": outcome.actual_ss,
        "glRenderer": outcome.gl_renderer,
        "legendSpec": outcome.legend_spec,
        "scaleBar": outcome.scale_bar,
        "meta": iso_meta_val,
        "autoseg": autoseg_report,
        "fit": fit_report,
        "glb": exported_glb,
        "obj": exported_obj,
        "warnings": warnings,
    }))
}

/// `tmv view <vol.mrc> [--preset audit|slices|fft|overlay|compare|ctf] [--labels <tif>] [--compare <mrc>] [--out <png>]`
fn view_cmd(o: &Opts) -> Result<Value> {
    let input = o.input()?;
    let preset = crate::qc::ViewPreset::parse(o.get("preset").unwrap_or("audit"))?;
    let vr = crate::qc::render_view_sheet(
        &crate::qc::ViewRequest {
            input: input.to_string(),
            preset,
            at: None,
            slab_nm: o.number("slab-nm")?,
            roi: None,
            labels: o.get("labels").map(str::to_string),
            compare: o.get("compare").map(str::to_string),
            dock: o.get("dock").map(str::to_string),
            pixel_override: o.number("pixel")?,
            max_size: o.number("size")?.map(|v| v.round() as u32).unwrap_or(768),
            inline: o.flag("inline"),
            save: o.get("out").map(str::to_string),
        },
        None,
    )?;
    Ok(serde_json::to_value(vr)?)
}

/// `tmv wedge <vol.mrc> [--even <e.mrc> --odd <o.mrc>] [--out <out.mrc>] [--single] [--self-wiener] [--bfactor N]`
/// Routes strictly through production missing-wedge routines (never `wedge_d1`) and tags `NON_DEFAULT_CONFIG`
/// whenever non-default hyperparameters are supplied.
fn wedge_cmd(o: &Opts) -> Result<Value> {
    let input = o.input()?;
    let single = o.flag("single");
    let even_p = o.get("even");
    let odd_p = o.get("odd");
    let out_p = o
        .get("out")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(format!("{input}.wedge.mrc")));
    let guarded = crate::artifacts::guard_output(None, &out_p, Some(Path::new(input)), false)?;

    let mut cfg = crate::wedge::TrainConfig::default();
    let mut non_default = false;
    if let Some(it) = o.number("iterations")? {
        cfg.iterations = (it.round() as usize).clamp(1, 20);
        non_default = true;
    }
    if let Some(st) = o.number("steps")? {
        cfg.steps = (st.round() as usize).clamp(50, 20000);
        non_default = true;
    }
    if o.flag("self-wiener") {
        cfg.self_wiener = true;
        non_default = true;
    }
    if let Some(bf) = o.number("bfactor")? {
        cfg.display_bfactor = bf as f32;
        non_default = true;
    }
    if let Some(ep) = o.get("emit-pyramid") {
        cfg.emit_pyramid = crate::wedge_pyramid::EmitPyramid::parse(ep)?;
    }
    let tmin = o.signed_f32("tilt-min")?.unwrap_or(-60.0);
    let tmax = o.signed_f32("tilt-max")?.unwrap_or(60.0);
    let (dev, backend) = device();
    let progress = Progress::new();

    if !single && even_p.is_some() && odd_p.is_some() {
        let (a, shape, px_file) = crate::tomo::pipeline::load(even_p.unwrap())?;
        let (b, b_shape, _) = crate::tomo::pipeline::load(odd_p.unwrap())?;
        if shape != b_shape {
            bail!("E_FRAME_MISMATCH: even {:?} != odd {:?}", shape, b_shape);
        }
        let px = o.number("pixel")?.unwrap_or(px_file);
        if cfg.display_bfactor > 0.0 && px.is_finite() && px > 0.0 {
            cfg.ctf_pixel_a = px as f32;
        }
        let tilts: Vec<f32> = (0..=40)
            .map(|i| tmin + (tmax - tmin) * (i as f32 / 40.0))
            .collect();
        let dual = crate::ctf_gpu::guarded(|| {
            crate::wedge::train_halves_and_apply_dual(
                dev,
                false,
                &a,
                &b,
                shape,
                &tilts,
                &cfg,
                None,
                cfg.self_wiener,
                |p| progress.report("缺失楔补偿", p.step, p.steps),
            )
        })??;
        progress.done();
        let vol_out: &[f32] = dual.wiener.as_deref().unwrap_or(&dual.raw);
        let tmp = crate::artifacts::pid_temp_path(&guarded);
        crate::tomo::output::write_mrc(tmp.to_str().unwrap(), vol_out, shape, px.max(1.0), false)?;
        std::fs::rename(&tmp, &guarded)?;
        let pyr_manifest = crate::wedge_pyramid::commit_pyramid_outputs(
            &guarded,
            None,
            shape,
            px.max(1.0),
            false,
            &dual.pyramid_levels,
        )?;
        Ok(json!({
            "command": "wedge",
            "mode": "halves",
            "output": guarded.to_string_lossy(),
            "pyramidManifest": pyr_manifest.map(|p| p.to_string_lossy().into_owned()),
            "dims": shape,
            "pixelA": px,
            "backend": backend,
            "nonDefaultConfig": non_default,
            "halfOrigin": "manual_half_files",
        }))
    } else {
        let (vol, shape, px_file) = crate::tomo::pipeline::load(input)?;
        let px = o.number("pixel")?.unwrap_or(px_file);
        let restored = crate::ctf_gpu::guarded(|| {
            crate::wedge::train_and_apply(dev, &vol, shape, [tmin, tmax], &cfg, |p| {
                progress.report("缺失楔补偿（单体积）", p.step, p.steps);
            })
        })??;
        progress.done();
        let tmp = crate::artifacts::pid_temp_path(&guarded);
        crate::tomo::output::write_mrc(tmp.to_str().unwrap(), &restored, shape, px.max(1.0), false)?;
        std::fs::rename(&tmp, &guarded)?;
        Ok(json!({
            "command": "wedge",
            "mode": "single",
            "output": guarded.to_string_lossy(),
            "dims": shape,
            "pixelA": px,
            "backend": backend,
            "nonDefaultConfig": non_default,
            "halfOrigin": "unavailable",
        }))
    }
}

/// `tmv motion <mdoc|folder> [--pixel <A>] [--kv <kV>] [--dose <e/A2>] [--gain <path>] [--fresh]`
fn motion_cmd(o: &Opts) -> Result<Value> {
    let input = o.input()?;
    let p = Path::new(input);
    if p.is_dir() {
        let mut proj = spa_project(o)?;
        let progress = Progress::new();
        crate::motion::begin();
        crate::spa::project::motion(&mut proj, &Default::default(), &|s, i, n| progress.report(s, i, n))?;
        progress.done();
        return Ok(json!({
            "command": "motion",
            "input": input,
            "micrographs": proj.mics.len(),
            "pixelA": proj.optics.pixel_a,
        }));
    }
    if ext(input) == "mdoc" {
        let stem = input.strip_suffix(".mdoc").unwrap_or(input);
        let stem = stem.strip_suffix(".mrc").unwrap_or(stem);
        let output = o
            .get("out")
            .map(str::to_string)
            .unwrap_or_else(|| format!("{stem}.mrc"));
        let guarded = crate::artifacts::guard_output(None, Path::new(&output), Some(Path::new(input)), false)?;
        let mut params = crate::motion::Params::default();
        if let Some(d) = o.number("dose")? {
            params.total_dose = Some(d);
        }
        if let Some(kv) = o.number("kv")? {
            params.voltage_kv = kv;
        }
        if let Some(px) = o.number("pixel")? {
            params.pixel_a = Some(px);
        }
        if let Some(g) = o.get("gain") {
            params.gain_path = Some(g.to_string());
        }
        let req = crate::motion::series::SeriesReq {
            mdoc: input.into(),
            folder: None,
            output: guarded.to_string_lossy().into_owned(),
            params,
            drop_tilts: true,
            fresh: o.flag("fresh"),
            preview: false,
        };
        let progress = Progress::new();
        crate::motion::begin();
        let out = crate::motion::series::run(&req, &|s, i, n| progress.report(s, i, n))?;
        progress.done();
        return Ok(json!({
            "command": "motion",
            "input": input,
            "stack": out.path,
            "even": out.even,
            "odd": out.odd,
            "tilts": out.angles.len(),
            "warnings": out.warnings,
        }));
    }
    bail!("tmv motion requires an `.mdoc` tilt-series file or a folder of movies")
}

#[cfg(test)]
fn take_turn(path: &Path, waiting: &dyn Fn()) -> Option<std::fs::File> {
    let holder = path.with_extension("lock.holder.json");
    take_turn_checked(path, &holder, true, waiting).ok()
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    /// The lines a log gets from ticks `(second, stage, done, total)`.
    fn logged(ticks: &[(f64, &str, usize, usize)]) -> Vec<String> {
        let (mut last, mut at, mut out) = ((String::new(), usize::MAX), 0.0, vec![]);
        for &(t, stage, done, total) in ticks {
            if super::due(false, (&last.0, last.1), Duration::from_secs_f64(t - at), stage, done, total) {
                out.push(format!("{stage} {done}/{total}"));
                last = (stage.to_string(), if total > 0 { done * 10 / total } else { 0 });
                at = t;
            }
        }
        out
    }

    #[test]
    fn a_log_shows_the_counter_move_and_every_round() {
        // The real shape: 10 rounds, each a quiet 25 s of preparation, then
        // 1656 ticks in 10 s. Printing every 20 s alone caught the first
        // tick of each round (1/1656) again and again.
        let mut ticks = vec![];
        for round in 1..=10 {
            let stage = format!("第 2/5 步 · 分类 第 {round}/10 轮 210 Å");
            let start = 25.0 + 35.0 * (round - 1) as f64;
            for d in 1..=1656 {
                ticks.push((start + 10.0 * d as f64 / 1656.0, stage.clone(), d, 1656));
            }
        }
        let ticks: Vec<_> = ticks.iter().map(|(t, s, d, n)| (*t, s.as_str(), *d, *n)).collect();
        let lines = logged(&ticks);
        for round in 1..=10 {
            let mine: Vec<&String> = lines.iter().filter(|l| l.contains(&format!("第 {round}/10 轮"))).collect();
            assert!(mine.len() >= 3 && mine.iter().any(|l| l.ends_with("1656/1656")), "round {round}: {mine:?}");
            let dones: std::collections::BTreeSet<&str> = mine.iter().map(|l| l.rsplit(' ').next().unwrap()).collect();
            assert!(dones.len() >= 3, "{mine:?}");
        }
        assert!(lines.len() < 100, "{}", lines.len());
    }

    /// A second job waits for the first one's turn on the GPU to end.
    #[test]
    fn a_job_waits_for_the_turn_of_the_one_before() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("gpu.lock");
        let first = super::take_turn(&path, &|| panic!("nobody to wait for")).expect("the lock");
        let waited = std::sync::Arc::new(AtomicBool::new(false));
        let done = std::sync::Arc::new(AtomicBool::new(false));
        let (w, d, p) = (waited.clone(), done.clone(), path.clone());
        let second = std::thread::spawn(move || {
            let turn = super::take_turn(&p, &|| w.store(true, Ordering::SeqCst));
            d.store(true, Ordering::SeqCst);
            turn.is_some()
        });
        while !waited.load(Ordering::SeqCst) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(!done.load(Ordering::SeqCst), "the second job ran while the first held the GPU");
        drop(first);
        assert!(second.join().unwrap());
    }

    #[test]
    fn the_closing_line_of_sta_says_what_the_dip_means() {
        let mut r = crate::sta::project::Report {
            kinds: vec![],
            diameter_a: None,
            particles: 533,
            candidates: 600,
            distinct: None,
            voxel_a: 13.0,
            searched: Some("look".into()),
            search_voxel_a: Some(34.7),
            resolution_a: Some(27.84),
            signal_a: None,
            sharpen_b: None,
            ctf_limited: false,
            fsc: vec![],
            averaged_from: None,
            fsc_other: None,
            views_refined: None,
            pattern: None,
            map: Some("o/average.mrc".into()),
            halves: None,
            table: None,
            ms: 0,
        };
        assert_eq!(super::sta_summary(&r), "tmv sta: done: 27.8 Å resolution (FSC 0.143 between the two halves) from 533 particles; the average is o/average.mrc");
        (r.signal_a, r.ctf_limited) = (Some(19.8), true);
        assert_eq!(
            super::sta_summary(&r),
            "tmv sta: done: 27.8 Å resolution (limited at a zero of the contrast transfer; the two halves agree again behind it, out to about 20 Å) from 533 particles; the average is o/average.mrc"
        );
        let json = serde_json::to_value(&r).unwrap();
        assert_eq!((json["ctfLimited"].as_bool(), json["signalA"].as_f64(), json["resolutionA"].as_f64()), (Some(true), Some(19.8), Some(27.84)));
    }

    #[test]
    fn sta_steps_are_counted_over_the_whole_run() {
        let plan = |cards, trials| Plan { cards, trials, average: true };
        // With cards and trials: find, cut and classify (both under step 2), the trials, search, coarse and fine alignment.
        let labels = ["找颗粒", "裁出颗粒 210 Å", "分类 第 3/10 轮 210 Å", "试跑卡片 2/9", "搜索 1/2", "粗对齐 第 1/3 轮", "裁出更细的颗粒", "精细对齐 第 2/3 轮"];
        let all: Vec<String> = labels.iter().map(|l| sta_label(l, plan(true, true))).collect();
        assert_eq!(
            all,
            [
                "第 1/6 步 · 找颗粒",
                "第 2/6 步 · 裁出颗粒 210 Å",
                "第 2/6 步 · 分类 第 3/10 轮 210 Å",
                "第 3/6 步 · 试跑卡片 2/9",
                "第 4/6 步 · 搜索 1/2",
                "第 5/6 步 · 粗对齐 第 1/3 轮",
                "第 6/6 步 · 裁出更细的颗粒",
                "第 6/6 步 · 精细对齐 第 2/3 轮"
            ]
        );
        // Cards made, one picked: no trials step.
        assert_eq!(sta_label("搜索 1/2", plan(true, false)), "第 3/5 步 · 搜索 1/2");
        // Cards reused, trials run.
        assert_eq!(sta_label("试跑卡片 1/9", plan(false, true)), "第 1/4 步 · 试跑卡片 1/9");
        assert_eq!(sta_label("搜索 1/2", plan(false, true)), "第 2/4 步 · 搜索 1/2");
        // Everything reused: only the last three.
        assert_eq!(sta_label("搜索 1/1", plan(false, false)), "第 1/3 步 · 搜索 1/1");
        assert_eq!(sta_label("粗对齐 第 3/3 轮", plan(false, false)), "第 2/3 步 · 粗对齐 第 3/3 轮");
        assert_eq!(sta_label("精细对齐 第 1/3 轮", plan(false, false)), "第 3/3 步 · 精细对齐 第 1/3 轮");
        // Not a step of this command: unchanged.
        assert_eq!(sta_label("起始模型 第 1/6 轮", plan(true, true)), "起始模型 第 1/6 轮");
    }

    use super::*;
    use crate::sta::auto::{auto_pick, input_stamps, range_of, sta_label, stale, InputStamp, Plan};

    #[test]
    fn options_parse() {
        let dir = std::env::temp_dir();
        let o = Opts::parse(&[dir.to_string_lossy().into(), "--for".into(), "sta".into(), "--pixel=1.5".into(), "--fresh".into()]).unwrap();
        assert_eq!(o.get("for"), Some("sta"));
        assert_eq!(o.number("pixel").unwrap(), Some(1.5));
        assert!(o.flag("fresh"));
        assert!(Path::new(o.input().unwrap()).is_absolute());
        assert!(Opts::parse(&["--kind".into()]).is_err());
        assert!(Opts::parse(&["--pixel".into(), "x".into()]).unwrap().number("pixel").is_err());
    }

    #[test]
    fn sta_takes_several_inputs_and_only_sta() {
        let dir = std::env::temp_dir().to_string_lossy().into_owned();
        let o = Opts::parse(&[dir.clone(), dir.clone(), "--pick".into(), "2".into()]).unwrap();
        assert_eq!(o.more.len(), 1);
        assert_eq!(o.get("pick"), Some("2"));
        assert_eq!(main(vec!["tomo".into(), dir.clone(), dir]), 1);
        assert_eq!(main(vec!["sta".into()]), 1);
    }

    #[test]
    fn sta_stops_at_the_cards_unless_told() {
        let dir = std::env::temp_dir().to_string_lossy().into_owned();
        let mode = |extra: &[&str]| sta_mode(&Opts::parse(&[vec![dir.clone()], extra.iter().map(|s| s.to_string()).collect()].concat()).unwrap());
        // No choice: the cards only.
        assert_eq!(mode(&[]).unwrap(), StaMode::Find);
        assert_eq!(mode(&["--out", "x"]).unwrap(), StaMode::Find);
        assert_eq!(mode(&["--pick", "2"]).unwrap(), StaMode::Pick(2));
        assert_eq!(mode(&["--pick=0"]).unwrap(), StaMode::Pick(0));
        assert_eq!(mode(&["--points", "m.json"]).unwrap(), StaMode::Points("m.json".into()));
        assert_eq!(mode(&["--marks", "m.json"]).unwrap(), StaMode::Marks("m.json".into()));
        assert!(mode(&["--marks", "m.json", "--points", "m.json"]).is_err());
        assert_eq!(mode(&["--template", "map.mrc"]).unwrap(), StaMode::Template("map.mrc".into()));
        assert_eq!(mode(&["--template=map.em"]).unwrap(), StaMode::Template("map.em".into()));
        assert!(mode(&["--template", "map.mrc", "--auto"]).is_err());
        assert!(mode(&["--template", "map.mrc", "--pick", "1"]).is_err());
        // --kinds is a flag; --keep goes with it only.
        assert_eq!(mode(&["--kinds"]).unwrap(), StaMode::Kinds(None));
        assert_eq!(mode(&["--kinds", "--keep", "1,3"]).unwrap(), StaMode::Kinds(Some(vec![1, 3])));
        assert_eq!(mode(&["--keep=2", "--kinds"]).unwrap(), StaMode::Kinds(Some(vec![2])));
        assert!(mode(&["--keep", "1"]).is_err());
        assert!(mode(&["--kinds", "--keep", "0"]).is_err());
        assert!(mode(&["--kinds", "--pick", "1"]).is_err());
        assert!(mode(&["--kinds", "--auto"]).is_err());
        // --auto is a flag without a value and goes before or after the input.
        assert_eq!(mode(&["--auto"]).unwrap(), StaMode::Auto);
        let o = Opts::parse(&["--auto".into(), dir.clone()]).unwrap();
        assert_eq!((sta_mode(&o).unwrap(), o.input.is_some()), (StaMode::Auto, true));
        // One way to choose at a time; a card number is a number.
        assert!(mode(&["--auto", "--pick", "1"]).is_err());
        assert!(mode(&["--auto", "--points", "m.json"]).is_err());
        assert!(mode(&["--pick", "1", "--points", "m.json"]).is_err());
        assert!(mode(&["--pick", "x"]).is_err());
    }

    #[test]
    fn cards_are_listed_with_hints_only() {
        let mut c = card(3);
        assert_eq!(card_line(&c), "  card 3: about 210 Å, 50 members");
        c.likely = true;
        assert_eq!(card_line(&c), "  card 3: about 210 Å, 50 members (likely a particle)");
        c.likely = false;
        c.elongation = 2.4;
        assert_eq!(card_line(&c), "  card 3: about 210 Å, 50 members (line-like or layer-like)");
    }

    fn card(id: usize) -> crate::sta::project::Card {
        crate::sta::project::Card { id, diameter_a: 210.0, measured_a: 200.0, voxel_a: 16.0, members: 50, elongation: 1.1, blobs: 1, offset: 0.0, share: 0.3, path: String::new(), compact: 12.0, likely: false }
    }

    fn trial(card: usize, strength: Option<f64>) -> crate::sta::project::Trial {
        crate::sta::project::Trial {
            card,
            ok: strength.is_some(),
            reason: strength.is_none().then(|| "没有找到明显像模板的颗粒（40 个候选的分数分不出两群）".to_string()),
            particles: 100,
            candidates: 200,
            fsc: vec![],
            voxel_a: 13.0,
            strength: strength.unwrap_or(0.0),
            seconds: 1.0,
            elongation: None,
        }
    }

    #[test]
    fn the_card_is_picked_only_when_clear() {
        let id = |c: Option<crate::sta::project::Chosen>| c.map(|c| c.id);
        let cards = [card(0), card(1), card(2)];
        // One card works: it is taken, however the others look.
        assert_eq!(id(auto_pick(&cards, &[trial(0, None), trial(1, Some(0.0274)), trial(2, None)], None, &|_| {})), Some(1));
        // One works well, the other is too weak to count (0.018 / 0.0274 < 0.75).
        assert_eq!(id(auto_pick(&cards, &[trial(0, Some(0.018)), trial(1, Some(0.0274)), trial(2, None)], None, &|_| {})), Some(1));
        // Two close ones are compared from their files: unreadable here, so the stronger is taken.
        assert_eq!(id(auto_pick(&cards, &[trial(0, Some(0.0211)), trial(1, Some(0.0274)), trial(2, None)], None, &|_| {})), Some(1));
        // None works; nothing tried.
        assert_eq!(auto_pick(&cards, &[trial(0, None), trial(1, None)], None, &|_| {}), None);
        assert_eq!(auto_pick(&cards, &[], None, &|_| {}), None);
        assert_eq!(auto_pick(&[], &[], None, &|_| {}), None);
    }

    #[test]
    fn trials_are_told_in_a_line() {
        assert_eq!(trial_line(&trial(3, Some(0.02736))), "tmv sta: card 3 as a template: 100 particles, agreement 0.0274");
        assert_eq!(trial_line(&trial(2, None)), "tmv sta: card 2 as a template: no group of particles stands out");
        let mut other = trial(2, None);
        other.reason = Some("只找到 3 个颗粒，太少了".into());
        assert_eq!(trial_line(&other), "tmv sta: card 2 as a template: failed (只找到 3 个颗粒，太少了)");
    }

    #[test]
    fn card_numbers_are_listed() {
        assert_eq!(id_list(&[0]), "0");
        assert_eq!(id_list(&[0, 1]), "0 and 1");
        assert_eq!(id_list(&[0, 2, 3]), "0, 2 and 3");
    }

    #[test]
    fn stale_cards_are_found() {
        let stamp = |p: &str, size, m| InputStamp { path: p.into(), size, modified_ns: m };
        let now = vec![stamp("/a.mrc", 10, 5), stamp("/b.mrc", 20, 6)];
        assert_eq!(stale(Some(&now), &now), None);
        assert!(stale(None, &now).is_some());
        assert!(stale(Some(&now[..1]), &now).is_some());
        assert!(stale(Some(&[stamp("/c.mrc", 10, 5), now[1].clone()]), &now).is_some());
        assert!(stale(Some(&[stamp("/a.mrc", 11, 5), now[1].clone()]), &now).unwrap().contains("/a.mrc"));
        assert!(stale(Some(&[now[0].clone(), stamp("/b.mrc", 20, 7)]), &now).unwrap().contains("/b.mrc"));
        let swapped = vec![now[1].clone(), now[0].clone()];
        assert!(stale(Some(&swapped), &now).is_some());
    }

    #[test]
    fn pixel_is_required_only_for_files_that_do_not_say_it() {
        let dir = std::env::temp_dir().join(format!("tmv_reqpix_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mk = |name: &str, px: f64| {
            let f = dir.join(name).to_string_lossy().into_owned();
            crate::tomo::output::write_mrc(&f, &vec![0.5; 4 * 4 * 2], [4, 4, 2], px, false).unwrap();
            f
        };
        let (unset, set) = (mk("unset.mrc", 0.0), mk("set.mrc", 2.7));
        let o = Opts::parse(&[unset.clone(), "--pixel".into(), "3.5".into()]).unwrap();
        assert_eq!(o.number("pixel").unwrap(), Some(3.5));
        let err = require_pixel("sta", &unset, &open_image(&unset).unwrap(), None).unwrap_err().to_string();
        assert!(err.contains("does not say its pixel size") && err.contains("--pixel <Å>"), "{err}");
        assert_eq!(require_pixel("sta", &unset, &open_image(&unset).unwrap(), Some(3.5)).unwrap(), 3.5);
        assert_eq!(crate::tomo::output::pixel_a(&open_image(&unset).unwrap()), 3.5);
        // A file that states its pixel size keeps it, whatever --pixel says.
        let got = require_pixel("sta", &set, &open_image(&set).unwrap(), Some(9.0)).unwrap();
        assert!((got - 2.7).abs() < 1e-4);
        assert!((crate::tomo::output::pixel_a(&open_image(&set).unwrap()) - 2.7).abs() < 1e-4);
        crate::tomo::output::set_pixel(&unset, None);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn input_stamps_follow_the_file() {
        let dir = std::env::temp_dir().join(format!("tmv_stamp_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("t.mrc");
        std::fs::write(&f, b"abc").unwrap();
        let p = f.to_string_lossy().into_owned();
        let a = input_stamps([p.as_str()].into_iter());
        assert_eq!((a[0].size, a[0].path.as_str()), (3, p.as_str()));
        assert_eq!(stale(Some(&a), &input_stamps([p.as_str()].into_iter())), None);
        std::fs::write(&f, b"abcd").unwrap();
        assert!(stale(Some(&a), &input_stamps([p.as_str()].into_iter())).is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sta_saves_its_result_in_the_out_folder() {
        let o = Opts { input: Some("/data/t.mrc".into()), named: vec![("out".into(), Some("/tmp/x".into()))], ..Default::default() };
        assert_eq!(result_file("sta", &o), Some(PathBuf::from("/tmp/x/sta.tmv.json")));
        assert_eq!(result_file("tomo", &o), Some(PathBuf::from("/data/t.mrc.tmv.json")));
        let o = Opts { input: Some("/data/t.mrc".into()), ..Default::default() };
        assert_eq!(result_file("sta", &o), Some(PathBuf::from("/data/t_sta/sta.tmv.json")));
        assert_eq!(result_file("sta", &Opts::default()), None);
        let named = |v: &str| Opts { input: Some("/data/t.mrc".into()), named: vec![("for".into(), Some(v.into()))], ..Default::default() };
        assert_eq!(result_file("tomo", &named("sta")), Some(PathBuf::from("/data/t.mrc.sta.tmv.json")));
        assert_eq!(result_file("tomo", &named("survey")), Some(PathBuf::from("/data/t.mrc.survey.tmv.json")));
        assert_eq!(result_file("tomo", &named("display")), Some(PathBuf::from("/data/t.mrc.tmv.json")));
        assert_eq!(result_file("tomo", &o), Some(PathBuf::from("/data/t.mrc.tmv.json")));
    }

    #[test]
    fn tilt_range_and_default_folder() {
        assert_eq!(range_of(&[-3.0, 57.0, 0.0, -57.0, 3.0]), Some([-57.0, 57.0]));
        assert_eq!(range_of(&[10.0]), None);
        assert_eq!(range_of(&[]), None);
        assert_eq!(range_of(&[f64::NAN, -40.0, 60.0]), Some([-40.0, 60.0]));
        let o = Opts::default();
        assert_eq!(sta_out(&o, "/data/a/X_sart3_b2_flip.mrc").unwrap(), Path::new("/data/a/X_sart3_b2_flip_sta"));
        let o = Opts { named: vec![("out".into(), Some("/tmp/x".into()))], ..Default::default() };
        assert_eq!(sta_out(&o, "/data/a/t.mrc").unwrap(), Path::new("/tmp/x"));
    }

    #[test]
    fn sta_works_in_the_project_folder_of_a_new_project_and_beside_an_old_one() {
        let o = Opts::default();
        // A tomogram (or its look file) of a new project: the project's own folder.
        assert_eq!(sta_out(&o, "/data/p/2_tomograms/X_sart3.mrc").unwrap(), Path::new("/data/p/4_sta"));
        assert_eq!(sta_out(&o, "/data/p/3_clean/X_look.mrc").unwrap(), Path::new("/data/p/4_sta"));
        // A tilt series not yet processed, given as its mdoc: the folder of the frames.
        assert_eq!(sta_out(&o, "/data/p/ts_01.mrc.mdoc").unwrap(), Path::new("/data/p/4_sta"));
        // The same series of an old flat project (its dataset beside the stack) stays flat.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("ts_01.tomo.json"), b"{}").unwrap();
        let mdoc = dir.path().join("ts_01.mrc.mdoc").to_string_lossy().into_owned();
        assert_eq!(sta_out(&o, &mdoc).unwrap(), dir.path().join("ts_01.mrc_sta"));
        let tomogram = dir.path().join("ts_01_sart3.mrc").to_string_lossy().into_owned();
        assert_eq!(sta_out(&o, &tomogram).unwrap(), dir.path().join("ts_01_sart3_sta"));
    }

    #[test]
    fn errors_come_as_json_with_hints() {
        assert!(hint("不知道像素大小").is_some());
        assert!(hint("no MemBrain-seg membrane model set up").is_some());
        assert_eq!(main(vec!["nonsense".into()]), 1);
        assert_eq!(main(vec!["--version".into()]), 0);
    }

    #[test]
    fn autoseg_and_figure_cli_flags_parse_without_sam_collision() {
        let dir = std::env::temp_dir().to_string_lossy().into_owned();
        // `setup --sam` is a boolean flag without value
        let o_setup = Opts::parse_for("setup", &["--sam".into()]).unwrap();
        assert!(o_setup.flag("sam"));
        assert_eq!(o_setup.get("sam"), None);
        // `autoseg --sam hybrid` takes a value!
        let o_auto = Opts::parse_for(
            "autoseg",
            &[dir.clone(), "--sam".into(), "hybrid".into(), "--no-membrain".into(), "--out".into(), "out.labels.tif".into()],
        )
        .unwrap();
        assert_eq!(o_auto.get("sam"), Some("hybrid"));
        assert!(o_auto.flag("no-membrain"));
        assert_eq!(o_auto.get("out"), Some("out.labels.tif"));
        // Signed negative/zero level parses cleanly
        let o_iso = Opts::parse_for("iso", &[dir.clone(), "--level=-0.25".into(), "--range".into(), "0,0.85".into()]).unwrap();
        assert_eq!(o_iso.signed_f32("level").unwrap(), Some(-0.25));
        assert_eq!(parse_range_arg(o_iso.get("range").unwrap()).unwrap(), [0.0, 0.85]);
        // `ncc` takes two positional inputs
        let o_ncc = Opts::parse_for("ncc", &[dir.clone(), dir, "--out".into(), "ncc.mrc".into()]).unwrap();
        assert!(o_ncc.input.is_some());
        assert_eq!(o_ncc.more.len(), 1);
    }
}
