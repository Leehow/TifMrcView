#![recursion_limit = "256"]
//! D1 bench: which target should a wedge-filling network be trained
//! against? Runs `wedge_d1` in each mode and seed on the same data and
//! scores every result alike (see `src/wedge_d1.rs` for the losses).
//!
//! cargo run --release --no-default-features --features pro --example wedge_d1
//!
//! Everything is set by environment variables:
//!   TMV_D1_DATA      phantom (default) | phantom_shapes | stacks | tomograms
//!   TMV_D1_MODE      modes to run, comma separated: a (tomogram target),
//!                    b (projection target), bf (b in Fourier space); default a,b
//!   TMV_D1_SEEDS     comma separated, default 1,2,3
//!   TMV_D1_STEPS 3000  TMV_D1_CUBE 48  TMV_D1_BASE 16  TMV_D1_LEVELS 3
//!   TMV_D1_BATCH 4  TMV_D1_COUNT 120  TMV_D1_LR 4e-4
//!   TMV_D1_OMEGA 2   wedge weight of mode a
//!   TMV_D1_REFILL 1  fill the inputs' wedge with the network's guess (0: off)
//!   TMV_D1_SIGNAL 1  cubes where the halves agree (0: highest spread)
//!   TMV_D1_RAMP 1    modes b and bf: weigh each view's residual by the ramp
//!                    (0: plain squared projections, nearly all low frequencies)
//!   TMV_D1_FULL 0    mode a: plain squared error over the whole cube, as
//!                    IsoNet2 trains (0: Fourier weights on what the target
//!                    half measured, the wedge × OMEGA)
//!   TMV_D1_FREE 0    mode a: share of the cubes turned by any angle
//!                    (IsoNet2 uses 0.2) instead of a right-angle turn
//!   TMV_D1_PRECUT 0  cut the half tomograms' wedge out before training and
//!                    applying, so the network sees at work what it trained on
//!   TMV_D1_MASK tilts tilts | envelope | sphere (IsoNet2 spherical mw3D)
//!   TMV_D1_TAPER 1   spatial Hann taper in loss (0: off, plain whole-cube MSE)
//!   TMV_D1_STD_MATCH 0 pre-cut inputs + rescale rotated/cut student input to
//!                    pre-cut per-cube mean/std (IsoNet2 train.py:234-272)
//!   TMV_D1_APPLY_MASK 0 apply Fourier mask per cubic tile at inference
//!                    (IsoNet2 apply_mw_x1=True)
//!   TMV_D1_FRESH_NOISE 0 draw fresh Gaussian noise per step instead of NoiseBank
//!   TMV_D1_NORM none none | gn | bn (AMP-safe GroupNorm or BatchNorm3d)
//!   TMV_D1_CONVS 2   3x3x3 convolutions per U-Net block (2 or 3)
//!   TMV_D1_SLOPE 0.1 LeakyReLU negative slope (IsoNet2 uses 0.01)
//!   TMV_D1_WD 0.0    decoupled AdamW weight decay (IsoNet2 uses 0.01)
//!   TMV_D1_LR_MIN_RATIO 0.1 cosine LR floor / lr (1.0 = constant LR)
//!   TMV_D1_SPECIMEN_MASK 0 0/off | 1/cov (~bin8 cross-half cov) | 2/dewedge (~bin8 coarse dewedge)
//!   TMV_D1_FREQ_WEIGHT 0.0 self-supervised radial SNR/FSC-gated spectral whitening exponent (e.g. 0.35)
//!   TMV_D1_COLOR_NOISE 0  1 = match refill noise radial spectrum N(r) from even - odd
//!   TMV_D1_CONT_CROP 0    1 = continuous whole-volume random cropping instead of frozen Bank
//!   TMV_D1_EMA 0.0        EMA teacher decay for refill & inference + BN recalibration (e.g. 0.995)
//!   TMV_D1_CUT_REFILL 0   1 = apply spectral_cut to refill teacher input when std_match=0
//!   TMV_D1_OCT 0          1 = all 40/44 zero-interpolation octahedral symmetries O_h (ICECREAM)
//!   TMV_D1_TTA 1          exact wedge-preserving inference TTA folds (1 = off, 4 = universal, 8 = sym)
//!   TMV_D1_RESBLOCK 0     1 = variance-preserving intra-block residual skip (h_last + h1) / sqrt(2)
//!   TMV_D1_SKIP 1         1/on = input + head(x); 0/off = head(x); 2/auto = FSC gate; 3/wiener = frozen 7³ Wiener FIR skip
//!   TMV_D1_SPEC_L1 0.0    complex Fourier Charbonnier blend (0.0 = L2, 0.5 = hybrid, 1.0 = Charbonnier)
//!   TMV_D1_MAX_CH 0       optional U-Net channel cap (0 = uncapped base<<l; e.g. 128 for deeper levels)
//!   TMV_D1_UNROLL 1       end-to-end physics data-consistency unrolling steps (1 = off, 2 = 2-step DC)
//!   TMV_D1_DC_LAMBDA 0.7  Fourier data-consistency anchor strength lambda in [0, 1] (× keep × FSC(r))
//!   TMV_D1_REFILL_SCALE 0 1 = rescale refill noise by 1/sqrt(f_keep) to match measured-region noise density
//!   TMV_D1_ANG_WEIGHT 0   1 = angle-resolved 3D cross-half reliability W_3D(r, theta) instead of radial W(r)
//!   TMV_D1_SSDU_P 0.0     probability of native-orientation tilt-holdout step (float e.g. 0.05/0.25, or "auto" via FSC(0.20))
//!   TMV_D1_DROP_ZKEPT 1   beam-preserving symmetry filter (0 = all 40/44, 1 = drop Z-kept -> 32 [default], 2 = 24, 3 = drop XY-swaps only -> 36 asym/32 sym, 4 = 32 + 2 beam-flip mirrors -> 34 asym, 5 = 32 + 8 XY-swaps -> 40 neg-ctrl)
//!   TMV_D1_ALLOW_GOLD_CONT 1  1 = allow high-contrast fiducials (>12σ gold beads) inside continuous ContCropper crops [default]
//!   TMV_D1_SAVE_HALVES 0  1 = also write `{data}_{mode}_s{seed}_{even,odd}.mrc` for 3DFSC / 6D eval
//!   TMV_D1_SAVE_WIENER 1  1 = when TMV_D1_OUT is set and self_wiener=0, also save `{data}_{mode}_s{seed}_wiener.mrc` display companion from the same halves
//!   TMV_D1_PYRAMID 0 above 0: two scales (`wedge_d1::run_pyramid`): the
//!                    halves binned by 2 first (cube TMV_D1_COARSE_CUBE 48),
//!                    that result fills the wedge below this many cycles per
//!                    voxel (e.g. 0.2), then this scale; also scores the
//!                    coarse scale alone (mode "coarse")
//!   TMV_D1_PROBE 100 every so many steps, the share of the loss's gradient
//!                    that lies in the wedge of the network's input (0: off)
//!   TMV_D1_OUT       directory for volumes, XZ sections and d1.jsonl
//!   TMV_D1_SCORE     "EVEN.mrc,ODD.mrc": also score another program's
//!                    results for the two halves (e.g. IsoNet2 run on the
//!                    <data>_even/_odd.mrc this bench writes to TMV_D1_OUT),
//!                    recorded as mode TMV_D1_SCORE_NAME (default external);
//!                    TMV_D1_MODE=none skips the training
//!   TMV_D1_MAP 0     side of the boxes of the check by place (rounded down
//!                    to a power of two)
//!                    (`wedge::trust_map`; 0: off): map_median, and per class
//!                    of phantom_shapes <class>_map
//!   TMV_D1_HOLD      "LO,HI": tilts in that range (degrees) are left out of
//!                    the tomograms and scored against (phantom default 42,60)
//! phantom:   TMV_D1_PHANTOM_N 64 (a power of two), TMV_D1_NOISE 1.0 (× the
//!            views' spread, per half), TMV_D1_PHANTOM_SEED 21
//! phantom_shapes: the same variables; round objects beside sheets, rods
//!            and blobs that must not be made round, each class scored on
//!            its own (<class>_missing_corr, _unrelated_power, _roundness,
//!            _fidelity)
//! stacks:    TMV_D1_EVEN_STACK, TMV_D1_ODD_STACK (aligned views of the even
//!            and odd frames, as `wedge_prepare` writes them), TMV_D1_TLT,
//!            TMV_D1_THICKNESS 128; the halves are WBPs of the kept tilts
//! tomograms: TMV_D1_EVEN, TMV_D1_ODD (half tomograms), TMV_D1_TLT (the
//!            tilts they were made from); nothing is left out, so no
//!            held-out score
use anyhow::{bail, Context, Result};
use burn::module::Module;
use std::{path::Path, str::FromStr, time::Instant};
use tifmrcview_lib::{
    formats,
    image::OpenImage,
    tomo::{output, pipeline, quality},
    wedge,
    wedge_d1::{self, Config, Mode},
};

fn env<T: FromStr>(key: &str, default: T) -> T {
    std::env::var(key).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn list<T: FromStr>(key: &str, default: &str) -> Vec<T> {
    std::env::var(key).unwrap_or_else(|_| default.into()).split(',').filter_map(|v| v.trim().parse().ok()).collect()
}

/// Views left out of the tomograms: their tilts and, per half, the views.
struct Held {
    angles: Vec<f64>,
    views: [Vec<f32>; 2],
}

struct Data {
    name: String,
    /// Width, height, thickness.
    dims: [usize; 3],
    halves: [Vec<f32>; 2],
    /// Tilts the halves were made from.
    tilts: Vec<f32>,
    pixel_a: f64,
    z_offset: f64,
    y_slope: f64,
    held: Option<Held>,
    /// Some of the views the halves were made from (at most nine, spread
    /// over the tilts): what a result kept of the measured signal.
    used: Option<Held>,
    truth: Option<Vec<f32>>,
    /// The classes of the truth's objects (phantom_shapes).
    classes: Vec<wedge_d1::Class>,
}

/// A stack's sections [view][y][x], its width, height, sections and pixel (Å).
fn read_stack(path: &str) -> Result<(Vec<f32>, usize, usize, usize, f64)> {
    let img = OpenImage::new(1, formats::open(Path::new(path))?, 1 << 30);
    let info = img.info();
    let (w, h, n) = (info.width, info.height, info.size_z);
    let mut views = Vec::with_capacity(n * w * h);
    for v in 0..n {
        let (page, s) = info.locate(0, v, 0);
        let p = img.page(page)?;
        let p = &p[s.min(p.len() - 1)];
        views.extend((0..w * h).map(|i| p.data.get_f64(i) as f32));
    }
    Ok((views, w, h, n, output::pixel_a(&img)))
}

fn read_tilts(path: &str) -> Result<Vec<f64>> {
    Ok(std::fs::read_to_string(path).with_context(|| format!("tilt file {path}"))?.split_whitespace().filter_map(|s| s.parse().ok()).collect())
}

/// Splits the views of a series into those kept and those left out, makes
/// the half tomograms of the kept ones (honoring `z_offset` and `y_slope`).
fn from_views(
    name: &str,
    views: [&[f32]; 2],
    w: usize,
    h: usize,
    z: usize,
    angles: &[f64],
    hold: Option<(f64, f64)>,
    pixel_a: f64,
    z_offset: f64,
    y_slope: f64,
    truth: Option<Vec<f32>>,
) -> Result<Data> {
    let out = |v: usize| hold.is_some_and(|(lo, hi)| (lo..=hi).contains(&angles[v]));
    let held: Vec<usize> = (0..angles.len()).filter(|&v| out(v)).collect();
    let mut kept: Vec<usize> = (0..angles.len()).filter(|&v| !out(v)).collect();
    kept.sort_by(|&a, &b| angles[a].total_cmp(&angles[b]));
    if kept.len() < 6 {
        bail!("only {} views kept", kept.len());
    }
    let t0 = Instant::now();
    let halves = [
        wedge_d1::wbp_placed(views[0], w, h, angles, &kept, z, z_offset, y_slope)?,
        wedge_d1::wbp_placed(views[1], w, h, angles, &kept, z, z_offset, y_slope)?,
    ];
    println!(
        "{name}: {w}×{h}×{z} (z_offset={z_offset:+.1}, y_slope={y_slope:+.4}), {} views kept, {} left out; two WBPs in {:.1} s",
        kept.len(),
        held.len(),
        t0.elapsed().as_secs_f64()
    );
    let pick = |set: &[usize], src: &[f32]| -> Vec<f32> { set.iter().flat_map(|&v| src[v * w * h..(v + 1) * w * h].iter().copied()).collect() };
    let some = |set: &[usize]| (set.len() >= 2).then(|| Held { angles: set.iter().map(|&v| angles[v]).collect(), views: [pick(set, views[0]), pick(set, views[1])] });
    let spread: Vec<usize> = (0..9).map(|i| kept[i * (kept.len() - 1) / 8]).collect();
    Ok(Data { name: name.into(), dims: [w, h, z], halves, tilts: kept.iter().map(|&v| angles[v] as f32).collect(), pixel_a, z_offset, y_slope, held: some(&held), used: some(&spread), truth, classes: vec![] })
}

fn load() -> Result<Data> {
    let hold = |default: Option<(f64, f64)>| -> Option<(f64, f64)> {
        match std::env::var("TMV_D1_HOLD") {
            Ok(v) if v.trim().is_empty() || v.trim() == "none" => None,
            Ok(_) => {
                let r: Vec<f64> = list("TMV_D1_HOLD", "");
                (r.len() == 2).then(|| (r[0].min(r[1]), r[0].max(r[1])))
            }
            Err(_) => default,
        }
    };
    match std::env::var("TMV_D1_DATA").unwrap_or_else(|_| "phantom".into()).as_str() {
        name @ ("phantom" | "phantom_shapes") => {
            let n: usize = env("TMV_D1_PHANTOM_N", 64);
            if !n.is_power_of_two() {
                bail!("TMV_D1_PHANTOM_N must be a power of two");
            }
            let (seed, noise, sheet_deg) = (env("TMV_D1_PHANTOM_SEED", 21), env("TMV_D1_NOISE", 1.0), env("TMV_D1_SHEET_ANGLE", 0.0f32));
            let ph = if name == "phantom" {
                wedge_d1::phantom(n, seed, noise)?
            } else {
                wedge_d1::phantom_shapes_with_angle(n, seed, noise, sheet_deg)?
            };
            let mut d = from_views(name, [&ph.views[0], &ph.views[1]], n, n, n, &ph.angles, hold(Some((42.0, 60.0))), 1.0, 0.0, 0.0, Some(ph.truth))?;
            d.classes = ph.classes;
            Ok(d)
        }
        "stacks" => {
            let (even, w, h, n, px) = read_stack(&std::env::var("TMV_D1_EVEN_STACK").context("TMV_D1_EVEN_STACK")?)?;
            let (odd, w2, h2, n2, _) = read_stack(&std::env::var("TMV_D1_ODD_STACK").context("TMV_D1_ODD_STACK")?)?;
            let tilt_offset: f64 = env("TMV_D1_TILT_OFFSET", 0.0f64);
            let angles: Vec<f64> = read_tilts(&std::env::var("TMV_D1_TLT").context("TMV_D1_TLT")?)?
                .into_iter()
                .map(|t| t + tilt_offset)
                .collect();
            if (w, h, n) != (w2, h2, n2) || angles.len() != n {
                bail!("even {w}×{h}×{n}, odd {w2}×{h2}×{n2}, {} tilts", angles.len());
            }
            let z_offset: f64 = env("TMV_D1_Z_OFFSET", 0.0f64);
            let y_slope: f64 = env("TMV_D1_Y_SLOPE", 0.0f64);
            from_views("stacks", [&even, &odd], w, h, env("TMV_D1_THICKNESS", 128), &angles, hold(None), px, z_offset, y_slope, None)
        }
        "tomograms" => {
            let (even, dims, px) = pipeline::load(&std::env::var("TMV_D1_EVEN").context("TMV_D1_EVEN")?)?;
            let (odd, dims2, _) = pipeline::load(&std::env::var("TMV_D1_ODD").context("TMV_D1_ODD")?)?;
            let tilts: Vec<f32> = read_tilts(&std::env::var("TMV_D1_TLT").context("TMV_D1_TLT")?)?.iter().map(|&t| t as f32).collect();
            if dims != dims2 || tilts.len() < 3 {
                bail!("halves {dims:?} and {dims2:?}, {} tilts", tilts.len());
            }
            println!("tomograms: {dims:?}, {:.2} Å/voxel, {} tilts {:.1}°..{:.1}°", px, tilts.len(), tilts.iter().cloned().fold(f32::MAX, f32::min), tilts.iter().cloned().fold(f32::MIN, f32::max));
            Ok(Data { name: "tomograms".into(), dims, halves: [even, odd], tilts, pixel_a: px, z_offset: 0.0, y_slope: 0.0, held: None, used: None, truth: None, classes: vec![] })
        }
        other => bail!("TMV_D1_DATA: phantom, phantom_shapes, stacks or tomograms, not {other:?}"),
    }
}

/// Every measure of one result (the network's result for each half).
fn measures(d: &Data, halves: [&[f32]; 2], input: Option<&quality::TiltScore>) -> Result<(Vec<(String, f64)>, Option<quality::TiltScore>)> {
    let mean: Vec<f32> = halves[0].iter().zip(halves[1]).map(|(a, b)| 0.5 * (a + b)).collect();
    let (lo, hi) = d.tilts.iter().fold((f32::MAX, f32::MIN), |(l, h), &t| (l.min(t), h.max(t)));
    let g = wedge::Geometry { beam: 2, tilt: 1, max_tilt: hi, min_tilt: Some(lo) };
    let mut out: Vec<(String, f64)> = vec![];
    for (b, p) in wedge_d1::wedge_power(&mean, d.dims, &g).into_iter().enumerate() {
        out.push((format!("wedge_power_{}-{}", wedge_d1::POWER_BANDS[b].0, wedge_d1::POWER_BANDS[b].1), p));
    }
    if let Some(truth) = &d.truth {
        let t = wedge_d1::against_truth(&mean, truth, d.dims[0], &g);
        out.extend([("overall_corr".into(), t.overall_corr), ("missing_corr".into(), t.missing_corr), ("missing_power".into(), t.missing_power), ("unrelated_power".into(), t.unrelated_power)]);
        // Class by class: is anything made rounder than it is?
        for c in wedge_d1::against_classes(&mean, truth, d.dims[0], &g, &d.classes) {
            out.extend([(format!("{}_missing_corr", c.name), c.missing_corr), (format!("{}_unrelated_power", c.name), c.unrelated_power)]);
            if c.roundness.is_finite() {
                out.extend([(format!("{}_roundness", c.name), c.roundness), (format!("{}_fidelity", c.name), c.fidelity)]);
            }
        }
    }
    // Each half's result against the other half's views: those left out
    // (what the result says about the wedge) and some of those used (what
    // it kept of the measured signal).
    let cross = |h: &Held| -> Result<quality::TiltScore> {
        let views = |k: usize| quality::HeldViews { views: &h.views[k], w: d.dims[0], h: d.dims[1], angles: &h.angles, z_offset: d.z_offset, y_slope: d.y_slope };
        quality::score_halves(halves, d.dims, [&views(0), &views(1)])
    };
    let mut score = None;
    if let Some(h) = &d.held {
        let s = cross(h)?;
        let (mean, se) = s.wide_mean();
        out.extend([("held_frc".to_string(), mean), ("held_frc_se".to_string(), se)]);
        if let Some(base) = input {
            let (gain, se) = s.wide_better(base);
            out.extend([("held_gain".to_string(), gain), ("held_gain_se".to_string(), se)]);
        }
        for (b, f) in s.frc().into_iter().enumerate() {
            out.push((format!("held_frc_{}-{}", quality::HELD_BANDS[b].0, quality::HELD_BANDS[b].1), f));
        }
        score = Some(s);
    }
    if let Some(u) = &d.used {
        let (mean, se) = cross(u)?.wide_mean();
        out.extend([("used_frc".to_string(), mean), ("used_frc_se".to_string(), se)]);
    }
    Ok((out, score))
}

/// Each left-out view's tilt and FRC over the wide band.
fn per_view(s: &Option<quality::TiltScore>) -> Vec<(f64, f64)> {
    s.as_ref().map(|s| s.angles.iter().copied().zip(s.wide_per_view()).collect()).unwrap_or_default()
}

/// Each left-out view's tilt and FRC across all 4 `HELD_BANDS`.
fn per_view_bands(s: &Option<quality::TiltScore>) -> Vec<serde_json::Value> {
    let Some(s) = s.as_ref() else { return vec![] };
    let b: Vec<Vec<f64>> = (0..quality::HELD_BANDS.len()).map(|i| s.per_view(i)).collect();
    let w = s.wide_per_view();
    s.angles
        .iter()
        .enumerate()
        .map(|(k, &ang)| {
            serde_json::json!({
                "tilt_deg": ang,
                "frc_005_025": w[k],
                "frc_002_005": b[0][k],
                "frc_005_010": b[1][k],
                "frc_010_020": b[2][k],
                "frc_020_035": b[3][k],
            })
        })
        .collect()
}

fn show(m: &[(String, f64)]) -> String {
    m.iter().map(|(k, v)| format!("{k} {v:.4}")).collect::<Vec<_>>().join("  ")
}

/// The XZ section through the middle of Y, 1st to 99th percentile.
fn save_xz(path: &str, vol: &[f32], [w, h, z]: [usize; 3]) -> Result<()> {
    let xz: Vec<f32> = (0..z).flat_map(|k| vol[(k * h + h / 2) * w..(k * h + h / 2 + 1) * w].iter().copied()).collect();
    let mut sorted = xz.clone();
    sorted.sort_by(f32::total_cmp);
    let (lo, hi) = (sorted[sorted.len() / 100], sorted[sorted.len() * 99 / 100]);
    let pixels = xz.iter().map(|&v| ((v - lo) / (hi - lo).max(1e-20) * 255.0).clamp(0.0, 255.0) as u8).collect();
    image::GrayImage::from_raw(w as u32, z as u32, pixels).context("PNG shape")?.save(path)?;
    Ok(())
}

/// The YZ section through the middle of X, fixed `[0, 1]` range (for masks).
fn save_yz_01(path: &str, vol: &[f32], [w, h, z]: [usize; 3]) -> Result<()> {
    let pixels: Vec<u8> = (0..z)
        .flat_map(|k| (0..h).map(move |y| (vol[(k * h + y) * w + w / 2].clamp(0.0, 1.0) * 255.0) as u8))
        .collect();
    image::GrayImage::from_raw(h as u32, z as u32, pixels).context("PNG shape")?.save(path)?;
    Ok(())
}

/// The XZ section through the middle of Y, fixed `[0, 1]` range (for masks).
fn save_xz_01(path: &str, vol: &[f32], [w, h, z]: [usize; 3]) -> Result<()> {
    let pixels: Vec<u8> = (0..z)
        .flat_map(|k| (0..w).map(move |x| (vol[(k * h + h / 2) * w + x].clamp(0.0, 1.0) * 255.0) as u8))
        .collect();
    image::GrayImage::from_raw(w as u32, z as u32, pixels).context("PNG shape")?.save(path)?;
    Ok(())
}

fn main() -> Result<()> {
    let d = load()?;
    let mode_tokens: Vec<String> = std::env::var("TMV_D1_MODE")
        .unwrap_or_else(|_| "a,b".into())
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|m| !m.is_empty() && m != "none")
        .collect();
    let run_prod = mode_tokens.iter().any(|m| m == "prod");
    let modes: Vec<Mode> = mode_tokens
        .iter()
        .filter(|m| m.as_str() != "prod")
        .map(|m| Mode::parse(m))
        .collect::<Result<_>>()?;
    let seeds: Vec<u64> = list("TMV_D1_SEEDS", "1,2,3");
    let mask = wedge_d1::MaskKind::parse(&std::env::var("TMV_D1_MASK").unwrap_or_else(|_| "tilts".into()))?;
    let norm = wedge::NormKind::parse(&std::env::var("TMV_D1_NORM").unwrap_or_else(|_| "none".into()))?;
    let specimen_mask = wedge_d1::SpecimenMaskMode::parse(&std::env::var("TMV_D1_SPECIMEN_MASK").unwrap_or_else(|_| "0".into()))?;
    let skip = wedge::SkipKind::parse(&std::env::var("TMV_D1_SKIP").unwrap_or_else(|_| "1".into()))?;
    let (ssdu_p, ssdu_auto): (f32, bool) = match std::env::var("TMV_D1_SSDU_P") {
        Ok(raw) if raw.trim().eq_ignore_ascii_case("auto") => (wedge::SSDU_P_LOW_SNR, true),
        Ok(raw) => (
            raw.trim().parse().with_context(|| format!("TMV_D1_SSDU_P={raw:?}"))?,
            env("TMV_D1_SSDU_AUTO", 0u8) != 0,
        ),
        Err(_) => (0.0, false),
    };
    let base = Config {
        steps: env("TMV_D1_STEPS", 3000),
        cube: env("TMV_D1_CUBE", 48),
        base: env("TMV_D1_BASE", 16),
        levels: env("TMV_D1_LEVELS", 3),
        batch: env("TMV_D1_BATCH", 4),
        count: env("TMV_D1_COUNT", 120),
        lr: env("TMV_D1_LR", 4e-4),
        omega: env("TMV_D1_OMEGA", 2.0),
        refill: env("TMV_D1_REFILL", 1) != 0,
        signal: env("TMV_D1_SIGNAL", 1) != 0,
        ramp: env("TMV_D1_RAMP", 1) != 0,
        probe: env("TMV_D1_PROBE", 100),
        full: env("TMV_D1_FULL", 0) != 0,
        free: env("TMV_D1_FREE", 0.0),
        precut: env("TMV_D1_PRECUT", 0) != 0,
        mask,
        taper: env("TMV_D1_TAPER", 1) != 0,
        std_match: env("TMV_D1_STD_MATCH", 0) != 0,
        apply_mask: env("TMV_D1_APPLY_MASK", 0) != 0,
        fresh_noise: env("TMV_D1_FRESH_NOISE", 0) != 0,
        norm,
        n_conv: env("TMV_D1_CONVS", 2),
        slope: env("TMV_D1_SLOPE", 0.1),
        weight_decay: env("TMV_D1_WD", 0.0),
        lr_min_ratio: env("TMV_D1_LR_MIN_RATIO", 0.1),
        specimen_mask,
        freq_weight: env("TMV_D1_FREQ_WEIGHT", 0.0),
        color_noise: env("TMV_D1_COLOR_NOISE", 0) != 0,
        cont_crop: env("TMV_D1_CONT_CROP", 0) != 0,
        ema: env("TMV_D1_EMA", 0.0),
        cut_refill: env("TMV_D1_CUT_REFILL", 0) != 0,
        oct: env("TMV_D1_OCT", 0) != 0,
        tta: env("TMV_D1_TTA", 1),
        resblock: env("TMV_D1_RESBLOCK", 0) != 0,
        skip,
        spec_l1: env("TMV_D1_SPEC_L1", 0.0),
        max_ch: env("TMV_D1_MAX_CH", 0),
        unroll: env("TMV_D1_UNROLL", 1),
        dc_lambda: env("TMV_D1_DC_LAMBDA", 0.7),
        refill_scale: env("TMV_D1_REFILL_SCALE", 0) != 0,
        ang_weight: env("TMV_D1_ANG_WEIGHT", 0) != 0,
        ssdu_p,
        ssdu_auto,
        drop_zkept: env("TMV_D1_DROP_ZKEPT", 1u8),
        allow_gold_cont: env("TMV_D1_ALLOW_GOLD_CONT", 1u8) != 0,
        stratified: env("TMV_D1_STRATIFIED", 0) != 0,
        ssdu_v2: env("TMV_D1_SSDU_V2", 0) != 0,
        ssdu_ctx: env("TMV_D1_SSDU_CTX", 0) != 0,
        pyramid_v2: env("TMV_D1_PYRAMID_V2", 0) != 0,
        self_wiener: env("TMV_D1_SELF_WIENER", 0) != 0,
        multi_y_stride: env("TMV_D1_MULTI_Y_STRIDE", 0),
        project_target: env("TMV_D1_PROJECT_TARGET", 0) != 0,
        refill_projected: env("TMV_D1_REFILL_PROJECTED", 0) != 0,
        split_half_bn: env("TMV_D1_SPLIT_HALF_BN", 0) != 0,
        no_recal: env("TMV_D1_NO_RECAL", 0) != 0,
        recal_pair: env("TMV_D1_RECAL_PAIR", 0) != 0,
        ..Default::default()
    };
    let save_halves = env("TMV_D1_SAVE_HALVES", 0) != 0;
    let save_wiener = env("TMV_D1_SAVE_WIENER", 1) != 0;
    let infer_target: Option<([Vec<f32>; 2], [usize; 3], f64)> = match (std::env::var("TMV_D1_INFER_EVEN").ok(), std::env::var("TMV_D1_INFER_ODD").ok()) {
        (Some(pe), Some(po)) if !pe.trim().is_empty() && !po.trim().is_empty() => {
            let (ie, id1, ipx) = pipeline::load(pe.trim())?;
            let (io, id2, _) = pipeline::load(po.trim())?;
            if id1 != id2 {
                bail!("infer target halves dims mismatch: {id1:?} vs {id2:?}");
            }
            println!("infer target: {id1:?}, {:.2} Å/voxel (separate from train volume {:?})", ipx, d.dims);
            Some(([ie, io], id1, ipx))
        }
        _ => None,
    };
    if d.dims.iter().any(|&k| k < base.cube) {
        bail!("cube {} does not fit the volume {:?}", base.cube, d.dims);
    }
    let out_dir = std::env::var("TMV_D1_OUT").ok();
    if let Some(dir) = &out_dir {
        std::fs::create_dir_all(dir)?;
    }
    let mut log = match &out_dir {
        Some(dir) => Some(std::fs::OpenOptions::new().create(true).append(true).open(format!("{dir}/d1.jsonl"))?),
        None => None,
    };
    let mut record = |row: serde_json::Value| -> Result<()> {
        use std::io::Write;
        if let Some(f) = log.as_mut() {
            writeln!(f, "{row}")?;
        }
        Ok(())
    };
    let out_dims = infer_target.as_ref().map_or(d.dims, |t| t.1);
    let out_px = infer_target.as_ref().map_or(d.pixel_a, |t| t.2);
    let save = |tag: &str, vol: &[f32]| -> Result<()> {
        if let Some(dir) = &out_dir {
            output::write_mrc(&format!("{dir}/{}_{tag}.mrc", d.name), vol, out_dims, out_px, false)?;
            save_xz(&format!("{dir}/{}_{tag}.xz.png", d.name), vol, out_dims)?;
        }
        Ok(())
    };
    let (dev, backend) = tifmrcview_lib::classify::device();
    println!("device {backend}; {base:?}");

    // The halves as they are: what every result is compared with.
    let fsc_curve = wedge::measure_cross_half_fsc(&d.halves[0], &d.halves[1], d.dims);
    let fsc_sample = |f: f32| -> Option<f32> {
        if fsc_curve.is_empty() {
            return None;
        }
        let idx = ((f / 0.52) * fsc_curve.len() as f32).floor() as usize;
        fsc_curve.get(idx.min(fsc_curve.len() - 1)).copied()
    };
    let (in_fsc05, in_fsc20, in_fsc35) = (fsc_sample(0.05), fsc_sample(0.20), fsc_sample(0.35));
    let (input, input_score) = if infer_target.is_none() {
        let (inp, sc) = measures(&d, [&d.halves[0], &d.halves[1]], None)?;
        println!("input (mean of the halves): {}", show(&inp));
        println!("  input FSC: f(0.05)={in_fsc05:?} f(0.20)={in_fsc20:?} f(0.35)={in_fsc35:?}");
        println!("  left-out views (tilt, FRC {:?}): {:.3?}", quality::HELD_WIDE, per_view(&sc));
        record(serde_json::json!({
            "data": d.name, "mode": "input",
            "inputFsc05": in_fsc05, "inputFsc20": in_fsc20, "inputFsc35": in_fsc35,
            "measures": inp.iter().cloned().collect::<std::collections::BTreeMap<_, _>>(),
            "heldPerView": per_view(&sc), "heldPerViewBands": per_view_bands(&sc),
        }))?;
        let mean: Vec<f32> = d.halves[0].iter().zip(&d.halves[1]).map(|(a, b)| 0.5 * (a + b)).collect();
        save("input", &mean)?;
        if let Some(truth) = &d.truth {
            save("truth", truth)?;
        }
        // The halves themselves, for another program to run on.
        save("even", &d.halves[0])?;
        save("odd", &d.halves[1])?;
        (inp, sc)
    } else {
        (vec![], None)
    };
    if let Ok(paths) = std::env::var("TMV_D1_SCORE") {
        let name = std::env::var("TMV_D1_SCORE_NAME").unwrap_or_else(|_| "external".into());
        let vols: Vec<Vec<f32>> = paths.split(',').map(|p| -> Result<Vec<f32>> {
            let (v, dims, _) = pipeline::load(p.trim())?;
            if dims != d.dims {
                bail!("{p}: {dims:?}, the data {:?}", d.dims);
            }
            Ok(v)
        }).collect::<Result<_>>()?;
        let (even, odd) = match &vols[..] { [one] => (one, one), [a, b] => (a, b), _ => bail!("TMV_D1_SCORE: one or two paths") };
        let (m, score) = measures(&d, [even, odd], input_score.as_ref())?;
        println!("{name}: {}", show(&m));
        if score.is_some() {
            println!("  left-out views (tilt, FRC): {:.3?}", per_view(&score));
        }
        record(serde_json::json!({"data": d.name, "mode": name, "measures": m.iter().cloned().collect::<std::collections::BTreeMap<_, _>>(), "heldPerView": per_view(&score), "heldPerViewBands": per_view_bands(&score)}))?;
    }

    if run_prod {
        // Direct production execution path: invokes the exact shipped `wedge::train_halves_and_apply_full`
        // + `pipeline::halves_config` that end users run in TifMrcView Pro. Optional env vars override
        // individual fields ONLY when explicitly specified for controlled diagnostic A/B checks.
        let mut prod_base = pipeline::halves_config(Some(80_000));
        if let Ok(v) = std::env::var("TMV_D1_CUBE") {
            if let Ok(c) = v.trim().parse::<usize>() {
                prod_base.cube = c;
            }
        }
        if let Ok(v) = std::env::var("TMV_D1_STEPS") {
            if let Ok(s) = v.trim().parse::<usize>() {
                prod_base.iterations = 3;
                prod_base.steps = s.div_ceil(3).max(1);
            }
        }
        if let Ok(v) = std::env::var("TMV_D1_LR") {
            if let Ok(lr) = v.trim().parse::<f64>() {
                prod_base.lr = lr;
            }
        }
        if let Ok(v) = std::env::var("TMV_D1_LR_MIN_RATIO") {
            if let Ok(r) = v.trim().parse::<f64>() {
                prod_base.lr_min_ratio = r;
            }
        }
        if let Ok(v) = std::env::var("TMV_D1_MASK") {
            prod_base.mask = wedge::MaskKind::parse(&v)?;
        }
        if let Ok(v) = std::env::var("TMV_D1_SKIP") {
            prod_base.skip = wedge::SkipKind::parse(&v)?;
        }
        if let Ok(v) = std::env::var("TMV_D1_SPECIMEN_MASK") {
            prod_base.specimen_mask = v.trim() != "0" && !v.trim().eq_ignore_ascii_case("off") && !v.trim().eq_ignore_ascii_case("false");
        }
        if let Ok(v) = std::env::var("TMV_D1_PYRAMID") {
            if let Ok(p) = v.trim().parse::<f32>() {
                prod_base.pyramid = p > 0.0;
            }
        }
        if let Ok(v) = std::env::var("TMV_D1_PYRAMID_DEPTH") {
            if let Ok(depth) = v.trim().parse::<usize>() {
                prod_base.pyramid_max_depth = depth;
                if depth <= 1 {
                    prod_base.pyramid = false;
                }
            }
        }
        if let Ok(v) = std::env::var("TMV_D1_DEEP_CONE") {
            if let Ok(dc) = v.trim().parse::<f32>() {
                prod_base.deep_cone = dc;
            }
        }
        if let Ok(v) = std::env::var("TMV_D1_REFILL_PROJECTED") {
            prod_base.refill_projected = v.trim() != "0" && !v.trim().eq_ignore_ascii_case("false");
        }
        if let Ok(v) = std::env::var("TMV_D1_SSDU_CTX") {
            prod_base.ssdu_ctx = v.trim() != "0" && !v.trim().eq_ignore_ascii_case("false");
        }
        if let Ok(v) = std::env::var("TMV_D1_SSDU_P") {
            if v.trim().eq_ignore_ascii_case("auto") {
                prod_base.ssdu_p = wedge::SSDU_P_LOW_SNR;
                prod_base.ssdu_auto = true;
            } else if let Ok(p) = v.trim().parse::<f32>() {
                prod_base.ssdu_p = p;
                prod_base.ssdu_auto = env("TMV_D1_SSDU_AUTO", 0u8) != 0;
            }
        }
        if let Ok(v) = std::env::var("TMV_D1_OMEGA") {
            if let Ok(o) = v.trim().parse::<f32>() {
                prod_base.omega = o;
            }
        }
        if let Ok(v) = std::env::var("TMV_D1_BASE") {
            if let Ok(b) = v.trim().parse::<usize>() {
                prod_base.base = b;
            }
        }
        if let Ok(v) = std::env::var("TMV_D1_LEVELS") {
            if let Ok(l) = v.trim().parse::<usize>() {
                prod_base.levels = l;
            }
        }
        if let Ok(v) = std::env::var("TMV_D1_CONVS") {
            if let Ok(c) = v.trim().parse::<usize>() {
                prod_base.n_conv = c;
            }
        }
        if let Ok(v) = std::env::var("TMV_D1_BATCH") {
            if let Ok(b) = v.trim().parse::<usize>() {
                prod_base.batch = b;
            }
        }
        if let Ok(v) = std::env::var("TMV_D1_DROP_ZKEPT") {
            if let Ok(dz) = v.trim().parse::<u8>() {
                prod_base.drop_zkept = dz;
            }
        }
        if let Ok(v) = std::env::var("TMV_D1_NORM") {
            prod_base.norm = wedge::NormKind::parse(&v)?;
        }
        if let Ok(v) = std::env::var("TMV_D1_CTF_DEFOCUS_UM") {
            if let Ok(df) = v.trim().parse::<f32>() {
                prod_base.ctf_defocus_um = df;
                if df > 0.0 && prod_base.ctf_pixel_a <= 0.0 {
                    prod_base.ctf_pixel_a = d.pixel_a as f32;
                }
            }
        }
        if let Ok(v) = std::env::var("TMV_D1_CTF_PIXEL_A") {
            if let Ok(px) = v.trim().parse::<f32>() {
                prod_base.ctf_pixel_a = px;
            }
        }
        if let Ok(v) = std::env::var("TMV_D1_CTF_KV") {
            if let Ok(kv) = v.trim().parse::<f32>() {
                prod_base.ctf_kv = kv;
            }
        }
        if let Ok(v) = std::env::var("TMV_D1_CTF_CS_MM") {
            if let Ok(cs) = v.trim().parse::<f32>() {
                prod_base.ctf_cs_mm = cs;
            }
        }
        if let Ok(v) = std::env::var("TMV_D1_CTF_AMP") {
            if let Ok(ac) = v.trim().parse::<f32>() {
                prod_base.ctf_amp_contrast = ac;
            }
        }
        if let Ok(v) = std::env::var("TMV_D1_CTF_REG") {
            if let Ok(reg) = v.trim().parse::<f32>() {
                prod_base.ctf_reg = reg;
            }
        }
        if let Ok(v) = std::env::var("TMV_D1_DISPLAY_BFACTOR") {
            if let Ok(bf) = v.trim().parse::<f32>() {
                prod_base.display_bfactor = bf;
                if bf > 0.0 && prod_base.ctf_pixel_a <= 0.0 {
                    prod_base.ctf_pixel_a = d.pixel_a as f32;
                }
            }
        }
        if let Ok(v) = std::env::var("TMV_D1_ADAPTIVE_STOP") {
            prod_base.adaptive_stop = v.trim() != "0" && !v.trim().eq_ignore_ascii_case("false");
        }
        if let Ok(v) = std::env::var("TMV_D1_DUAL_AXIS") {
            let parts: Vec<f32> = v.split(',').filter_map(|s| s.trim().parse::<f32>().ok()).collect();
            if parts.len() == 3 {
                prod_base.dual_axis = Some(wedge::SecondAxis {
                    min_tilt: parts[0],
                    max_tilt: parts[1],
                    azimuth_deg: parts[2],
                });
            }
        }
        for &seed in &seeds {
            let mut pcfg = prod_base.clone();
            pcfg.seed = seed;
            println!("PROD MODE (wedge::train_halves_and_apply_full) seed={seed}: {pcfg:?}");
            let t0 = Instant::now();
            let mut last_logged = 0usize;
            let mut prod_history: Vec<(usize, f32)> = vec![];
            let mut last_hist = 0usize;
            let dual = wedge::train_halves_and_apply_full(&dev, false, &d.halves[0], &d.halves[1], d.dims, &d.tilts, &pcfg, None, save_wiener, true, |p| {
                if p.iteration <= p.iterations {
                    let cur = (p.iteration.saturating_sub(1)) * p.steps + p.step;
                    if cur >= last_hist + 50 || (p.iteration == p.iterations && p.step == p.steps) {
                        last_hist = cur;
                        prod_history.push((cur, p.loss));
                    }
                    if cur == 1 || cur >= last_logged + 500 || (p.iteration == p.iterations && p.step == p.steps) {
                        last_logged = cur;
                        println!("  prod seed {seed}: it {}/{} step {}/{} loss {:.5} at {:.0} s", p.iteration, p.iterations, p.step, p.steps, p.loss, t0.elapsed().as_secs_f64());
                    }
                }
            })?;
            let wall_s = t0.elapsed().as_secs_f64();
            let num_params = dual.fit.net.num_params();
            let halves = dual.halves.as_ref().expect("return_halves=true");
            let (mut m, score) = measures(&d, [&halves[0][..], &halves[1][..]], input_score.as_ref())?;
            m.extend([("wall_s".to_string(), wall_s), ("loss".to_string(), dual.fit.loss as f64), ("num_params".to_string(), num_params as f64)]);
            if !dual.fit.pyramid_stages.is_empty() {
                let total_tr: f64 = dual.fit.pyramid_stages.iter().map(|s| s.train_s).sum();
                m.push(("pyramid_train_s".to_string(), total_tr));
            }
            println!("prod seed {seed} (params={num_params}): {}", show(&m));
            if score.is_some() {
                println!("  left-out views (tilt, FRC): {:.3?}", per_view(&score));
            }
            let stages_json: Vec<serde_json::Value> = dual
                .fit
                .pyramid_stages
                .iter()
                .map(|s| {
                    serde_json::json!({
                        "depth": s.depth, "dims": s.dims, "cube": s.cube, "steps": s.steps,
                        "train_s": s.train_s, "step_s": s.step_s, "f_cut_in": s.f_cut_in,
                        "f_cut_out": s.f_cut_out, "resolved_skip": format!("{:?}", s.resolved_skip),
                    })
                })
                .collect();
            record(serde_json::json!({
                "data": d.name, "mode": "prod", "seed": seed, "backend": backend, "numParams": num_params,
                "config": pcfg,
                "resolvedSkip": format!("{:?}", dual.fit.resolved_skip),
                "resolvedSsduP": dual.fit.resolved_ssdu_p,
                "pyramidStages": stages_json,
                "measures": m.iter().cloned().collect::<std::collections::BTreeMap<_, _>>(),
                "history": prod_history,
                "heldPerView": per_view(&score),
                "heldPerViewBands": per_view_bands(&score),
            }))?;
            save(&format!("prod_s{seed}"), &dual.raw)?;
            if let Some(wiener) = &dual.wiener {
                save(&format!("prod_s{seed}_wiener"), wiener)?;
            }
            if let Some(dir) = &out_dir {
                if !dual.pyramid_levels.is_empty() {
                    let raw_p = std::path::PathBuf::from(format!("{dir}/{}_prod_s{seed}.mrc", d.name));
                    let w_p = dual
                        .wiener
                        .as_ref()
                        .map(|_| std::path::PathBuf::from(format!("{dir}/{}_prod_s{seed}_wiener.mrc", d.name)));
                    if let Some(mp) = tifmrcview_lib::wedge_pyramid::commit_pyramid_outputs(
                        &raw_p,
                        w_p.as_deref(),
                        out_dims,
                        out_px,
                        false,
                        &dual.pyramid_levels,
                    )? {
                        println!("  pyramid manifest committed: {}", mp.display());
                    }
                }
            }
            if save_halves {
                if let Some(dir) = &out_dir {
                    output::write_mrc(&format!("{dir}/{}_prod_s{seed}_even.mrc", d.name), &halves[0], out_dims, out_px, false)?;
                    output::write_mrc(&format!("{dir}/{}_prod_s{seed}_odd.mrc", d.name), &halves[1], out_dims, out_px, false)?;
                }
            }
        }
    }

    let mut rows: Vec<(Mode, u64, Vec<(String, f64)>)> = vec![];
    for &seed in &seeds {
        for &mode in &modes {
            let cfg = Config { mode, seed, ..base.clone() };
            let t0 = Instant::now();
            let report = |step: usize, steps: usize, loss: f32| {
                if step % 500 == 0 || step == steps {
                    println!("  {} seed {seed}: step {step}/{steps} loss {loss:.5} at {:.0} s", mode.name(), t0.elapsed().as_secs_f64());
                }
            };
            let pyramid: f32 = env("TMV_D1_PYRAMID", 0.0);
            let pyramid_depth: usize = env("TMV_D1_PYRAMID_DEPTH", 2);
            let coarse_steps: usize = env("TMV_D1_COARSE_STEPS", cfg.steps);
            let t_run = Instant::now();
            let r = if let Some(([ie, io], idims, _)) = &infer_target {
                wedge_d1::run_with_target(&dev, &d.halves[0], &d.halves[1], d.dims, ie, io, *idims, &d.tilts, &cfg, report)?
            } else if pyramid > 0.0 {
                let mut rep = report;
                let (coarse, fine) = wedge_d1::run_pyramid_levels(&dev, &d.halves[0], &d.halves[1], d.dims, &d.tilts, &cfg, env("TMV_D1_COARSE_CUBE", 48), pyramid, pyramid_depth, coarse_steps, &mut rep)?;
                // The coarse scale alone, brought back, as a reference.
                let (mc, sc) = measures(&d, [&coarse[0], &coarse[1]], input_score.as_ref())?;
                println!("  coarse scale alone: {}", show(&mc));
                record(serde_json::json!({
                    "data": d.name, "mode": "coarse", "seed": seed, "backend": backend,
                    "measures": mc.iter().cloned().collect::<std::collections::BTreeMap<_, _>>(),
                    "heldPerView": per_view(&sc), "heldPerViewBands": per_view_bands(&sc),
                }))?;
                if save_halves {
                    if let Some(dir) = &out_dir {
                        output::write_mrc(&format!("{dir}/{}_coarse_s{seed}_even.mrc", d.name), &coarse[0], out_dims, out_px, false)?;
                        output::write_mrc(&format!("{dir}/{}_coarse_s{seed}_odd.mrc", d.name), &coarse[1], out_dims, out_px, false)?;
                    }
                }
                fine
            } else {
                wedge_d1::run(&dev, &d.halves[0], &d.halves[1], d.dims, &d.tilts, &cfg, report)?
            };
            let run_wall_s = t_run.elapsed().as_secs_f64();
            let (mut m, score) = if infer_target.is_none() {
                measures(&d, [&r.halves[0], &r.halves[1]], input_score.as_ref())?
            } else {
                (vec![], None)
            };
            m.extend([("train_s".to_string(), r.fit.seconds), ("step_s".to_string(), r.fit.step_s), ("wall_s".to_string(), run_wall_s), ("loss".to_string(), r.fit.loss as f64)]);
            if !r.pyramid_stages.is_empty() {
                let total_tr: f64 = r.pyramid_stages.iter().map(|s| s.train_s).sum();
                m.push(("pyramid_train_s".to_string(), total_tr));
            }
            if !r.fit.wedge_share.is_empty() {
                m.push(("wedge_share".to_string(), r.fit.wedge_share.iter().map(|s| s.1 as f64).sum::<f64>() / r.fit.wedge_share.len() as f64));
            }
            let map_side: usize = env("TMV_D1_MAP", 0);
            if map_side > 0 {
                let t1 = Instant::now();
                if let Some((map, per)) = wedge_d1::map_by_class(&dev, &r.fit.net, &d.halves[0], &d.halves[1], d.dims, &d.tilts, map_side, &d.classes)? {
                    let mut v: Vec<f32> = map.corr.iter().copied().filter(|c| c.is_finite()).collect();
                    v.sort_by(f32::total_cmp);
                    m.push(("map_median".to_string(), v.get(v.len() / 2).map_or(f64::NAN, |&c| c as f64)));
                    m.extend(per.into_iter().map(|(name, c)| (format!("{name}_map"), c)));
                    m.push(("map_s".to_string(), t1.elapsed().as_secs_f64()));
                }
            }
            println!("{} seed {seed}: {}", mode.name(), show(&m));
            if score.is_some() {
                println!("  left-out views (tilt, FRC): {:.3?}", per_view(&score));
            }
            let stages_json: Vec<serde_json::Value> = r
                .pyramid_stages
                .iter()
                .map(|s| {
                    serde_json::json!({
                        "depth": s.depth, "dims": s.dims, "cube": s.cube, "steps": s.steps,
                        "train_s": s.train_s, "step_s": s.step_s, "f_cut_in": s.f_cut_in,
                        "f_cut_out": s.f_cut_out, "resolved_skip": format!("{:?}", s.resolved_skip),
                    })
                })
                .collect();
            record(serde_json::json!({
                "data": d.name, "mode": mode.name(), "seed": seed, "backend": backend, "numParams": r.fit.num_params, "refill": cfg.refill, "steps": cfg.steps, "cube": cfg.cube,
                "base": cfg.base, "levels": cfg.levels, "batch": cfg.batch, "count": cfg.count, "lr": cfg.lr, "omega": cfg.omega, "signal": cfg.signal, "ramp": cfg.ramp, "full": cfg.full, "free": cfg.free, "precut": cfg.precut,
                "mask": cfg.mask.name(), "taper": cfg.taper, "stdMatch": cfg.std_match, "applyMask": cfg.apply_mask, "freshNoise": cfg.fresh_noise,
                "norm": cfg.norm.name(), "nConv": cfg.n_conv, "slope": cfg.slope, "weightDecay": cfg.weight_decay, "lrMinRatio": cfg.lr_min_ratio, "specimenMask": cfg.specimen_mask.name(),
                "maxCh": cfg.max_ch, "unroll": cfg.unroll, "dcLambda": cfg.dc_lambda, "refillScale": cfg.refill_scale, "angWeight": cfg.ang_weight,
                "ssduP": cfg.ssdu_p, "ssduAuto": cfg.ssdu_auto, "resolvedSsduP": r.fit.resolved_ssdu_p, "dropZKept": cfg.drop_zkept, "allowGoldCont": cfg.allow_gold_cont,
                "noRecal": cfg.no_recal, "recalPair": cfg.recal_pair,
                "wedgeShare": r.fit.wedge_share,
                "resolvedSkip": format!("{:?}", r.fit.resolved_skip), "pyramidDepth": pyramid_depth, "pyramidStages": stages_json,
                "measures": m.iter().cloned().collect::<std::collections::BTreeMap<_, _>>(), "history": r.fit.history, "viewWeights": r.fit.view_weights, "heldPerView": per_view(&score), "heldPerViewBands": per_view_bands(&score),
            }))?;
            if let Some([ref pre_e, ref pre_o]) = r.pre_recal_halves {
                if infer_target.is_none() {
                    let (mp, sp) = measures(&d, [pre_e, pre_o], input_score.as_ref())?;
                    println!("{}_norecal seed {seed}: {}", mode.name(), show(&mp));
                    record(serde_json::json!({
                        "data": d.name, "mode": format!("{}_norecal", mode.name()), "seed": seed, "backend": backend, "numParams": r.fit.num_params,
                        "noRecal": true, "recalPair": true,
                        "measures": mp.iter().cloned().collect::<std::collections::BTreeMap<_, _>>(),
                        "heldPerView": per_view(&sp),
                        "heldPerViewBands": per_view_bands(&sp),
                    }))?;
                }
                if save_halves {
                    if let Some(dir) = &out_dir {
                        output::write_mrc(&format!("{dir}/{}_{}_norecal_s{seed}_even.mrc", d.name, mode.name()), pre_e, out_dims, out_px, false)?;
                        output::write_mrc(&format!("{dir}/{}_{}_norecal_s{seed}_odd.mrc", d.name, mode.name()), pre_o, out_dims, out_px, false)?;
                    }
                }
            }
            if let (Some(dir), Some(sm)) = (&out_dir, &r.fit.specimen_mask) {
                save_xz_01(&format!("{dir}/{}_{}_s{seed}_mask.xz.png", d.name, mode.name()), sm, d.dims)?;
                save_yz_01(&format!("{dir}/{}_{}_s{seed}_mask.yz.png", d.name, mode.name()), sm, d.dims)?;
            }
            save(&format!("{}_s{seed}", mode.name()), &r.mean)?;
            if save_wiener && !cfg.self_wiener && out_dir.is_some() {
                let fsc = wedge::measure_cross_half_fsc(&r.halves[0], &r.halves[1], out_dims);
                if !fsc.is_empty() {
                    let sw = wedge::apply_self_wiener_vec(&r.mean, out_dims, &fsc);
                    save(&format!("{}_s{seed}_wiener", mode.name()), &sw)?;
                }
            }
            if save_halves {
                if let Some(dir) = &out_dir {
                    output::write_mrc(&format!("{dir}/{}_{}_s{seed}_even.mrc", d.name, mode.name()), &r.halves[0], out_dims, out_px, false)?;
                    output::write_mrc(&format!("{dir}/{}_{}_s{seed}_odd.mrc", d.name, mode.name()), &r.halves[1], out_dims, out_px, false)?;
                }
            }
            rows.push((mode, seed, m));
        }
    }

    // Per mode: mean over the seeds and the standard error of that mean.
    let stat = |v: &[f64]| -> (f64, f64) {
        let n = v.len().max(1) as f64;
        let mean = v.iter().sum::<f64>() / n;
        (mean, (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0) / n).sqrt())
    };
    let of = |mode: Mode, key: &str| -> Vec<f64> { seeds.iter().filter_map(|s| rows.iter().find(|r| r.0 == mode && r.1 == *s)).filter_map(|r| r.2.iter().find(|m| m.0 == key).map(|m| m.1)).collect() };
    let keys: Vec<String> = rows.first().map(|r| r.2.iter().map(|m| m.0.clone()).collect()).unwrap_or_default();
    println!("\nover {} seeds (mean ± standard error):", seeds.len());
    for &mode in &modes {
        println!("  {}: {}", mode.name(), keys.iter().map(|k| { let (m, se) = stat(&of(mode, k)); format!("{k} {m:.4}±{se:.4}") }).collect::<Vec<_>>().join("  "));
    }
    // Any two modes, seed by seed: the later one less the earlier one.
    for (i, &p) in modes.iter().enumerate() {
        for &q in &modes[i + 1..] {
            println!("  {} − {} (paired by seed; * = beyond two standard errors):", q.name(), p.name());
            for k in &keys {
                let (x, y) = (of(p, k), of(q, k));
                if x.len() != y.len() || x.len() < 2 {
                    continue;
                }
                let (mean, se) = stat(&y.iter().zip(&x).map(|(b, a)| b - a).collect::<Vec<_>>());
                println!("    {k:<28} {mean:+.4} ± {se:.4}{}", if mean.abs() > 2.0 * se { " *" } else { "" });
            }
        }
    }
    // The classes of phantom_shapes: the input beside every mode. A class
    // whose roundness or unrelated power rose above the input's while its
    // missing_corr did not is being made up.
    if !d.classes.is_empty() {
        println!("\nper class (input, then each mode's mean ± standard error over the seeds):");
        for c in &d.classes {
            for what in ["missing_corr", "unrelated_power", "roundness", "fidelity"] {
                let key = format!("{}_{what}", c.name);
                let Some(base) = input.iter().find(|m| m.0 == key).map(|m| m.1) else { continue };
                let cells: Vec<String> = modes.iter().map(|&mode| { let (m, se) = stat(&of(mode, &key)); format!("{} {m:.4}±{se:.4}{}", mode.name(), if (what == "unrelated_power" || what == "roundness") && m - base > 2.0 * se.max(1e-4) { " (above input)" } else { "" }) }).collect();
                println!("  {key:<24} input {base:.4}  {}", cells.join("  "));
            }
        }
    }
    Ok(())
}
