//! D1 bench of the missing-wedge training (Pro): three losses on the same
//! network, cubes, rotations, steps and seeds, to find out which target a
//! wedge-filling network should be trained against. Test code only: nothing
//! in the app calls it (`examples/wedge_d1.rs` does).
//!
//! Every step takes cube pairs from the even and odd half tomograms, fills
//! each cube's wedge with the current network's own guess (held fixed, with
//! noise added up to the data's level; `Config::refill`), turns the cube by
//! one of the 20 right-angle rotations that move the wedge, cuts the wedge
//! of the series out again and asks the network for the turned cube. That
//! much follows IsoNet2 and DeepDeWedge. The losses differ in what the
//! network's result is compared with:
//!
//! - `Mode::Tomogram`: the turned (filled) cube of the other half, in
//!   Fourier space, where that turned cube was measured: weight 1 where the
//!   input was measured too (denoising) and `omega` where it was not (the
//!   wedge), each averaged over its own size. The halves loss of `wedge.rs`
//!   with the refill it lacks.
//! - `Mode::Projection`: the network's result is turned back to the frame
//!   the data were taken in and projected along every tilt of the series
//!   (`Projector`, the same rays as `recon::forward`); so is the other
//!   half's cube, and the projections are compared, each view weighted by
//!   its noise. After Equivariant Splitting (Sechaud et al. 2026): turning
//!   the specimen is turning the rays, so views of the turned specimen that
//!   fall inside the wedge are measured answers for it. No masks, no omega.
//!   Each view's residual is weighed by the ramp (`Config::ramp`): the
//!   plain sum of squared projections counts a component of the cube by
//!   how many views' sections pass near it, about 1/|k|, and a network
//!   trained on that learnt the lowest frequencies and little else (it
//!   neither denoised nor filled in 1500 steps).
//! - `Mode::Slices`: the same comparison in the cube's Fourier transform
//!   (the central-section theorem): each component weighted by how many
//!   views' sections pass through it (and their noise weights), turned with
//!   the cube. Cheaper; differs from `Projection` where the sections'
//!   interpolation and the cube's finite size matter.
//!
//! The measured data here are the half tomograms: a cube's "measured
//! projections" are the projections of the other half's cube. That is what
//! the tilt views say about the cube as far as the half tomogram
//! reproduces its views (WBP nearly, SART less so); the views' own noise
//! spectra and CTFs do not enter.
//!
//! Everything on the card is plain Burn tensor work (slices, axis
//! permutations, mirrors, matrix products, convolutions), 32-bit floats,
//! no tensor above `PART_BYTES`: the same code on CUDA, Vulkan, Metal and
//! the CPU.

use std::sync::atomic::Ordering;

use anyhow::{bail, Result};
use burn::module::Module;
use burn::optim::GradientsParams;
use burn::tensor::{Device, Distribution, Tensor, TensorData};
use rayon::prelude::*;

use crate::tomo::recon;
use crate::wedge::{self, fill, turn_dev, Bank, Geometry, Net, NetArch, NormKind, Rng, SkipKind, Spectral, Vol};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MaskKind {
    /// Measured tilt central sections (`wedge::tilt_mask`).
    Tilts,
    /// Full angular wedge envelope (`Geometry::mask`), no inter-tilt spoke holes.
    Envelope,
    /// Angular wedge clipped to the spherical Nyquist ball `|k| <= n/2` (`wedge::sphere_mask`).
    Sphere,
}

impl MaskKind {
    pub fn parse(s: &str) -> Result<MaskKind> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "tilts" | "tilt" => MaskKind::Tilts,
            "envelope" | "env" => MaskKind::Envelope,
            "sphere" | "spherical" => MaskKind::Sphere,
            other => bail!("TMV_D1_MASK: tilts, envelope or sphere, not {other:?}"),
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            MaskKind::Tilts => "tilts",
            MaskKind::Envelope => "envelope",
            MaskKind::Sphere => "sphere",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpecimenMaskMode {
    /// Disabled (default).
    Off,
    /// Coarse-scale (~bin8) cross-half covariance 3D specimen mask (<0.3 s CPU).
    Cov,
    /// Coarse-scale (~bin8) fast denoise+dewedge followed by 3D XZ/YZ specimen mask (~4 s GPU).
    Dewedge,
}

impl SpecimenMaskMode {
    pub fn parse(s: &str) -> Result<SpecimenMaskMode> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "none" | "false" => SpecimenMaskMode::Off,
            "1" | "cov" | "fast" => SpecimenMaskMode::Cov,
            "2" | "dewedge" | "full" => SpecimenMaskMode::Dewedge,
            other => bail!("TMV_D1_SPECIMEN_MASK: 0/off, 1/cov or 2/dewedge, not {other:?}"),
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            SpecimenMaskMode::Off => "off",
            SpecimenMaskMode::Cov => "cov",
            SpecimenMaskMode::Dewedge => "dewedge",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    Tomogram,
    Projection,
    Slices,
}

impl Mode {
    /// "a" (tomogram target), "b" (projection target), "bf" (its Fourier form).
    pub fn parse(s: &str) -> Result<Mode> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "a" | "tomogram" => Mode::Tomogram,
            "b" | "projection" => Mode::Projection,
            "bf" | "slices" => Mode::Slices,
            other => bail!("TMV_D1_MODE: a, b or bf, not {other:?}"),
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Tomogram => "a",
            Mode::Projection => "b",
            Mode::Slices => "bf",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub mode: Mode,
    /// Fill each input's own wedge with the network's guess before turning.
    pub refill: bool,
    pub steps: usize,
    pub cube: usize,
    /// Cubes cut from the tomograms.
    pub count: usize,
    /// Cubes per step (half as many positions, both halves of each).
    pub batch: usize,
    pub lr: f64,
    pub base: usize,
    pub levels: usize,
    pub seed: u64,
    /// `Mode::Tomogram`: weight of the wedge against the measured part.
    pub omega: f32,
    /// Cubes where the halves agree, without outliers (`wedge::signal_cubes`);
    /// off: the cubes with the highest spread.
    pub signal: bool,
    /// `Mode::Projection` and `Mode::Slices`: weigh each view's residual by
    /// |frequency| across the detector (the ramp of filtered back
    /// projection), so every measured component of the cube counts alike.
    /// Off, the plain sum of squared projections counts a component by how
    /// many views' sections pass near it, about 1/|k|: nearly all of it is
    /// then low frequencies, where the wedge holds next to nothing.
    pub ramp: bool,
    /// Every `probe` steps (0: never), note how much of the loss's gradient
    /// on the network's result lies inside the wedge of its input.
    pub probe: usize,
    /// `Mode::Tomogram`: plain squared error over the whole (tapered) cube,
    /// as IsoNet2 trains, instead of the Fourier-weighted error that only
    /// counts what the target half measured.
    pub full: bool,
    /// `Mode::Tomogram`: share of the steps' cubes turned by any angle
    /// (`wedge::free_turns`) instead of a right-angle turn.
    pub free: f32,
    /// Cut the half tomograms' own wedge out first (`wedge::cut_wedge`), so
    /// the network meets at work the wedge-free cubes it trained on.
    pub precut: bool,
    /// Frequencies below this (cycles per voxel) count as measured in every
    /// direction: a coarser scale has filled that part of the wedge
    /// (`run_pyramid`), so the cubes are not cut there and the loss scores it.
    pub known_low: f32,
    /// Fourier mask construction for `keep` (default `Tilts`).
    pub mask: MaskKind,
    /// Apply the spatial Hann taper in the loss (default `true`).
    pub taper: bool,
    /// Pre-cut training inputs with `keep` and rescale each rotated+cut student
    /// input back to the pre-cut input's per-cube mean and std (IsoNet2 `train.py:234-272`).
    pub std_match: bool,
    /// At inference (`run`), apply `keep` per cubic tile before the network
    /// (IsoNet2 `apply_mw_x1=True`), with cubic tiling of side `cube`.
    pub apply_mask: bool,
    /// Sample fresh Gaussian noise on device each step instead of reusing `NoiseBank`.
    pub fresh_noise: bool,
    /// Optional AMP-safe normalization in `Net` (`None`, `Group`, or `Batch`).
    pub norm: NormKind,
    /// Number of 3×3×3 convolutions per block (`2` or `3`).
    pub n_conv: usize,
    /// Negative slope for `LeakyReLU`.
    pub slope: f32,
    /// Decoupled AdamW weight decay on multi-dimensional kernels (`0.0` = Adam).
    pub weight_decay: f32,
    /// Cosine LR schedule floor as a fraction of `lr` (`0.1` default; `1.0` = constant LR).
    pub lr_min_ratio: f64,
    /// Optional coarse-scale (~bin8) 3D specimen mask to filter empty cubes and soft-weight loss.
    pub specimen_mask: SpecimenMaskMode,
    /// Self-supervised radial SNR/FSC-gated spectral whitening exponent (`0.0` = flat; e.g. `0.25..0.5`).
    pub freq_weight: f32,
    /// Shape `refill` noise to match the radial noise spectrum `N(r)` measured from `even - odd`.
    pub color_noise: bool,
    /// Sample continuous random crops directly from the full volume instead of a frozen cube bank.
    pub cont_crop: bool,
    /// Exponential moving average teacher decay for `refill` and final inference (`0.0` = off; e.g. `0.995`).
    pub ema: f32,
    /// Apply `spectral_cut` to `x` before feeding the `refill` teacher (aligning refill/train inputs).
    pub cut_refill: bool,
    /// Use all 40/44 zero-interpolation octahedral symmetries `O_h` (ICECREAM) instead of 20/22 rotations.
    pub oct: bool,
    /// Exact wedge-preserving test-time augmentation folds at inference (`1` = off, `4` = universal, `8` = symmetric).
    pub tta: usize,
    /// Variance-preserving intra-block residual skip `(h_last + h1) / sqrt(2)`.
    pub resblock: bool,
    /// Global skip mode (`On` = legacy `input + head(x)`, `Off` = `head(x)`, `Auto` = learnable gate).
    pub skip: SkipKind,
    /// Blend of complex Fourier Charbonnier loss (`0.0` = pure L2, `0.5` = hybrid, `1.0` = pure Charbonnier).
    pub spec_l1: f32,
    /// Optional channel cap (`0` = uncapped `base << l`; e.g. `128` decouples deeper `levels` from parameter blowup).
    pub max_ch: usize,
    /// Number of end-to-end physics data-consistency unrolling steps (`1` = standard single pass, `2` = 2-step DC refinement).
    pub unroll: usize,
    /// Fourier data-consistency anchor strength `lambda` in `[0, 1]` for `unroll >= 2` (modulated by `keep * FSC(r)`).
    pub dc_lambda: f32,
    /// Rescale refill noise std by `1 / sqrt(f_keep)` so refilled wedge matches measured-region spectral noise density (Claude Trap #1).
    pub refill_scale: bool,
    /// Use angle-resolved 3D cross-half reliability `W_3D(r, theta)` instead of isotropic radial `W(r)` (Claude #2 / Codex #4).
    pub ang_weight: bool,
    /// Probability of native-orientation tilt-holdout supervision (`SSDU-tilt`, e.g. `0.25`; Claude #3 / Codex #1).
    pub ssdu_p: f32,
    /// Automatically gate `SSDU-tilt` probability from half-map `FSC(0.20)` when `ssdu_p > 0.0`
    /// (`>= 0.70 -> 0.05` thin/high-SNR; `< 0.70 -> 0.25` thick/low-SNR lamellae).
    pub ssdu_auto: bool,
    /// Beam-preserving symmetry filter (`0`: all `40/44`, `1`: drop Z-kept → `32`, `2`: `24`).
    pub drop_zkept: u8,
    /// Allow high-contrast fiducials (e.g., colloidal gold beads `> 12σ`) inside continuous `ContCropper` crops.
    pub allow_gold_cont: bool,
    /// Use structure-agnostic 70/20/10 stratified sampling (high-signal / weak-structure / clean-background).
    pub stratified: bool,
    /// Upgraded 20-mask physics-matched SSDU-tilt (14 wide edge wedges + 6 interior sectors + uniform per-voxel weights).
    pub ssdu_v2: bool,
    /// Leak-free `2n`-context Fourier cut on SSDU-tilt steps (eliminates finite-window boundary leakage; Claude S2).
    pub ssdu_ctx: bool,
    /// Upgraded Direction B pyramid (provenance-separated `phys_keep`, smooth Gaussian `fill_wedge_low`, adaptive `C_ref` `f_cut`, 100% coarse budget).
    pub pyramid_v2: bool,
    /// Optional zero-parameter self-supervised full-map Wiener filter
    /// (`H(r) = 2·FSC_out(r)/(1+FSC_out(r)) · nyq(r)`) applied identically to
    /// both predicted halves. Off by default for downstream quantitative analysis.
    pub self_wiener: bool,
    /// Optional per-tomogram Y height when multiple same-type tomograms are
    /// concatenated along Y for joint cohort training (`0` = single volume).
    pub multi_y_stride: usize,
    /// Task 4 M1: Project residual `pred - target` onto binary rotated physical
    /// support `T` (`F^{-1} T F e`) BEFORE spatial tapering `A`, eliminating
    /// taper-sidelobe leakage of unsupervised teacher refill `(1 - T)(P + sZ)`
    /// across the supervision boundary.
    pub project_target: bool,
    /// Task 4 M2: Parseval-exact projected refill noise budget (`D_M` extrapolated
    /// from measured `K \ {0}` minus missing-only teacher disagreement `P_M` on
    /// `M = 1 - K`, normalized by missing-only noise PSD `Q_M`).
    pub refill_projected: bool,
    /// Task 4 M4: Split-half BatchNorm during training — normalizes even `[0..m]`
    /// and odd `[m..2m]` independently (zero cross-half Noise2Noise leakage) while
    /// sharing `(gamma, beta)` and pooling moments into one running-stat update.
    pub split_half_bn: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            mode: Mode::Tomogram,
            refill: true,
            steps: 3000,
            cube: 48,
            count: 120,
            batch: 4,
            lr: 4e-4,
            base: 16,
            levels: 3,
            seed: 1,
            omega: 2.0,
            signal: true,
            ramp: true,
            probe: 0,
            full: false,
            free: 0.0,
            precut: false,
            known_low: 0.0,
            mask: MaskKind::Tilts,
            taper: true,
            std_match: false,
            apply_mask: false,
            fresh_noise: false,
            norm: NormKind::None,
            n_conv: 2,
            slope: 0.1,
            weight_decay: 0.0,
            lr_min_ratio: 0.1,
            specimen_mask: SpecimenMaskMode::Off,
            freq_weight: 0.0,
            color_noise: false,
            cont_crop: false,
            ema: 0.0,
            cut_refill: false,
            oct: false,
            tta: 1,
            resblock: false,
            skip: SkipKind::On,
            spec_l1: 0.0,
            max_ch: 0,
            unroll: 1,
            dc_lambda: 0.7,
            refill_scale: false,
            ang_weight: false,
            ssdu_p: 0.0,
            ssdu_auto: false,
            drop_zkept: 0,
            allow_gold_cont: false,
            stratified: false,
            ssdu_v2: false,
            ssdu_ctx: false,
            pyramid_v2: false,
            self_wiener: false,
            multi_y_stride: 0,
            project_target: false,
            refill_projected: false,
            split_half_bn: false,
        }
    }
}

/// Per-level timing and handoff provenance for [`run_pyramid_levels`].
#[derive(Clone, Debug)]
pub struct PyramidStage {
    pub depth: usize,
    pub dims: [usize; 3],
    pub cube: usize,
    pub steps: usize,
    pub train_s: f64,
    pub step_s: f64,
    pub f_cut_in: f32,
    pub f_cut_out: f32,
    pub resolved_skip: SkipKind,
}

pub struct Fit {
    pub net: Net,
    /// Running training loss at the end (each mode in its own units).
    pub loss: f32,
    /// (step, running loss) every 50 steps.
    pub history: Vec<(usize, f32)>,
    /// Training time, all steps.
    pub seconds: f64,
    /// Seconds per step after the first steps (kernels compiled and tuned).
    pub step_s: f64,
    /// Weight of each view in the projection and slice losses.
    pub view_weights: Vec<f32>,
    /// (step, share) where `Config::probe` asked: the part of the energy of
    /// ∂loss/∂result that lies in components the network's input lacks.
    /// That is what teaches it to fill; the rest teaches it to denoise.
    pub wedge_share: Vec<(usize, f32)>,
    /// Optional full-resolution 3D specimen mask built during training (`[0, 1]`).
    pub specimen_mask: Option<Vec<f32>>,
    /// Physics data-consistency anchor mask `lambda * keep * FSC(r)` used when `unroll >= 2`.
    pub dc_mask: Option<Vec<f32>>,
    /// Resolved skip mode after `SkipKind::Auto` gating.
    pub resolved_skip: SkipKind,
    /// Resolved effective `SSDU-tilt` step probability after `ssdu_auto` gating.
    pub resolved_ssdu_p: f32,
}

/// Most bytes in one projector matrix (GPU APIs limit one buffer's size).
const PART_BYTES: usize = 48 << 20;

/// The projections of cubes of side n along the tilts of a series, on a
/// device: `recon::forward` of each XZ plane as a matrix product (in parts
/// of a few views, each below `PART_BYTES`), so gradients flow through it
/// on every backend. The detector is `wd` ≥ 1.5 n wide, so every ray that
/// crosses the cube is kept at every tilt.
pub(crate) struct Projector {
    /// [n·n (z, x), views of the part · wd] each.
    parts: Vec<Tensor<2>>,
    n: usize,
    wd: usize,
    views: usize,
}

impl Projector {
    /// `ramp`: each view filtered along the detector by √(|frequency| ÷
    /// Nyquist) (half a step's worth at zero), so its square is the ramp.
    pub(crate) fn new(n: usize, tilts: &[f32], ramp: bool, dev: &Device) -> Result<Projector> {
        let wd = (3 * n).div_ceil(2).next_multiple_of(2);
        let pad = (wd - n) / 2;
        let angles: Vec<f64> = tilts.iter().map(|&t| t as f64).collect();
        let g = recon::Geometry::new(wd, n, &angles, 0.0)?;
        let per = (PART_BYTES / (4 * n * n * wd)).max(1);
        // The filter as a circular kernel over the detector.
        let kernel: Vec<f32> = (0..wd)
            .map(|d| {
                (0..wd)
                    .map(|k| {
                        let f = (k.min(wd - k) as f64).max(0.5) / (wd / 2) as f64;
                        f.sqrt() * (2.0 * std::f64::consts::PI * (k * d) as f64 / wd as f64).cos()
                    })
                    .sum::<f64>() as f32
                    / wd as f32
            })
            .collect();
        let mut parts = vec![];
        for v0 in (0..angles.len()).step_by(per) {
            let v1 = (v0 + per).min(angles.len());
            let mut some = g.clone();
            some.trig = g.trig[v0..v1].to_vec();
            some.weight = g.weight[v0..v1].to_vec();
            // One unit voxel at a time: its projection is a row of the matrix.
            let rows: Vec<Vec<f32>> = (0..n * n)
                .into_par_iter()
                .map(|i| {
                    let mut slice = vec![0f32; n * wd];
                    slice[(i / n) * wd + pad + i % n] = 1.0;
                    let row = recon::forward(&some, &slice);
                    if !ramp {
                        return row;
                    }
                    row.chunks(wd).flat_map(|view| (0..wd).map(|u| (0..wd).map(|t| view[t] * kernel[(u + wd - t) % wd]).sum::<f32>())).collect()
                })
                .collect();
            parts.push(Tensor::<2>::from_data(TensorData::new(rows.concat(), [n * n, (v1 - v0) * wd]), dev));
        }
        Ok(Projector { parts, n, wd, views: angles.len() })
    }

    /// Each view's rays scaled by the root of its weight, so the squared
    /// projections come out weighted.
    fn weighted(self, w: &[f32]) -> Projector {
        let dev = self.parts[0].device();
        let mut at = 0;
        let parts = self
            .parts
            .into_iter()
            .map(|p| {
                let views = p.dims()[1] / self.wd;
                let scale: Vec<f32> = (at..at + views).flat_map(|v| std::iter::repeat_n(w[v].max(0.0).sqrt(), self.wd)).collect();
                at += views;
                p * Tensor::<2>::from_data(TensorData::new(scale, [1, views * self.wd]), &dev)
            })
            .collect();
        Projector { parts, ..self }
    }

    /// Cubes [m, 1, n, n, n] (dims Z, Y, X) → their sinograms, one tensor
    /// [m·n (cube, y), views of the part · wd] per part.
    pub(crate) fn project(&self, d: Tensor<5>) -> Vec<Tensor<2>> {
        let (m, n) = (d.dims()[0], self.n);
        let planes = d.reshape([m, n, n, n]).permute([0, 2, 1, 3]).reshape([m * n, n * n]);
        self.parts.iter().map(|p| planes.clone().matmul(p.clone().autodiff())).collect()
    }

    /// Σ of the squared projections of `d`.
    fn energy(&self, d: Tensor<5>) -> Tensor<1> {
        self.project(d).into_iter().map(|s| (s.clone() * s).sum()).reduce(|a, b| a + b).expect("a view")
    }

    /// Mean square of each view's projection of `d`.
    fn per_view(&self, d: Tensor<5>) -> Vec<f32> {
        self.project(d)
            .into_iter()
            .flat_map(|s| {
                let [rows, cols] = s.dims();
                (s.clone() * s).reshape([rows, cols / self.wd, self.wd]).mean_dim(2).mean_dim(0).into_data().convert::<f32>().try_into_vec::<f32>().unwrap()
            })
            .collect()
    }
}

/// How densely the views' central sections cover each Fourier component of
/// a cube of side n (unshifted frequencies, beam along Z, tilt axis along
/// Y): Σ over views of weight × the linear-interpolation kernel of the
/// component's distance from the view's section; sums to 1.
/// `ramp`: each view's part times |frequency along its section| ÷ Nyquist
/// (as `Projector::new`'s), which evens the cover out.
pub(crate) fn slice_density(n: usize, tilts: &[f32], w: &[f32], ramp: bool) -> Vec<f32> {
    let f = |i: usize| if i <= n / 2 { i as f32 } else { i as f32 - n as f32 };
    let trig: Vec<(f32, f32, f32)> = tilts.iter().zip(w).map(|(&t, &w)| (t.to_radians().sin(), t.to_radians().cos(), w)).collect();
    let mut out = vec![0f32; n * n * n];
    out.par_chunks_mut(n * n).enumerate().for_each(|(z, plane)| {
        for (i, o) in plane.iter_mut().enumerate() {
            let (kx, kz) = (f(i % n), f(z));
            *o = trig.iter().map(|&(s, c, w)| w * (1.0 - (kz * c - kx * s).abs()).max(0.0) * if ramp { (kx * c + kz * s).abs().max(0.5) / (n / 2) as f32 } else { 1.0 }).sum();
        }
    });
    let total = out.iter().map(|&v| v as f64).sum::<f64>().max(1e-30) as f32;
    out.iter_mut().for_each(|v| *v /= total);
    out
}

/// Trains on the half tomograms `a` and `b` (standardised alike; beam
/// along Z, tilt axis along Y). `progress(step, steps, running loss)`.
pub fn train(dev: &Device, a: &Vol, b: &Vol, g: &Geometry, tilts: &[f32], cfg: &Config, mut progress: impl FnMut(usize, usize, f32)) -> Result<Fit> {
    train_inner(dev, a, b, g, tilts, cfg, &mut progress)
}

fn train_inner(dev: &Device, a: &Vol, b: &Vol, g: &Geometry, tilts: &[f32], cfg: &Config, progress: &mut dyn FnMut(usize, usize, f32)) -> Result<Fit> {
    g.check()?;
    if a.n != b.n || g.beam != 2 || g.tilt != 1 {
        bail!("两个半断层尺寸不同，或电子束不沿 Z、倾转轴不沿 Y");
    }
    let n = cfg.cube;
    if n < 16 || !n.is_multiple_of(1 << cfg.levels) || tilts.len() < 3 {
        bail!("子块边长须为 {} 的倍数，且至少三个倾转角", 1 << cfg.levels);
    }
    let n3 = n * n * n;
    let keep = build_keep_mask(n, g, tilts, cfg.mask, cfg.known_low);
    // Separate true physical measured support from coarse-level `known_low` prior conditioning.
    let phys_keep = if cfg.pyramid_v2 && cfg.known_low > 0.0 {
        build_keep_mask(n, g, tilts, cfg.mask, 0.0)
    } else {
        keep.clone()
    };
    let rots = wedge::filter_symmetries(
        if cfg.oct { wedge::octahedral_symmetries(g) } else { wedge::rotations(g) },
        g,
        cfg.drop_zkept,
    );
    if cfg.drop_zkept >= 1 {
        eprintln!("drop_zkept={}: retained {} rotations", cfg.drop_zkept, rots.len());
    }
    let nr = rots.len();
    let free = if cfg.mode == Mode::Tomogram && cfg.free > 0.0 {
        wedge::free_turns(n, &phys_keep, wedge::free_turn_count(n, 512 << 20), cfg.seed, dev)
    } else {
        vec![]
    };
    let spec_mask: Option<Vol> = match cfg.specimen_mask {
        SpecimenMaskMode::Off => None,
        mode => {
            let t_mask = std::time::Instant::now();
            let min_dim = if mode == SpecimenMaskMode::Dewedge { 32usize } else { 24usize };
            let mut factor = (a.n[0].max(a.n[1]) / 128).clamp(1, 4);
            while factor > 1 && a.n.iter().any(|&d| d / factor < min_dim) {
                factor /= 2;
            }
            let (mask_vol, info) = if mode == SpecimenMaskMode::Dewedge && a.n.iter().all(|&d| d / factor >= 32) {
                let ca = wedge::downsample_box(a, factor);
                let cb = wedge::downsample_box(b, factor);
                let coarse_cfg = Config {
                    mode: Mode::Tomogram,
                    refill: true,
                    steps: 300,
                    cube: 32,
                    count: 64,
                    batch: 4,
                    lr: 5e-4,
                    base: 16,
                    levels: 2,
                    seed: cfg.seed ^ 0xB18B_0001,
                    omega: 2.0,
                    signal: true,
                    ramp: true,
                    probe: 0,
                    full: false,
                    free: 0.2,
                    mask: MaskKind::Envelope,
                    taper: true,
                    std_match: false,
                    apply_mask: false,
                    norm: NormKind::Batch,
                    n_conv: 2,
                    slope: 0.01,
                    weight_decay: 0.01,
                    lr_min_ratio: 1.0,
                    specimen_mask: SpecimenMaskMode::Off,
                    ..Config::default()
                };
                let mut noop = |_: usize, _: usize, _: f32| {};
                let cfit = train_inner(dev, &ca, &cb, g, tilts, &coarse_cfg, &mut noop)?;
                let da = Vol { n: ca.n, v: wedge::apply(dev, &cfit.net, &ca, [0; 3], ca.n, &mut |_, _| Ok(()))?.into() };
                let db = Vol { n: cb.n, v: wedge::apply(dev, &cfit.net, &cb, [0; 3], cb.n, &mut |_, _| Ok(()))?.into() };
                wedge::specimen_mask_from_coarse(&da, &db, a.n, factor)
            } else {
                wedge::specimen_mask_from_halves(a, b, factor)
            };
            eprintln!(
                "specimen_mask ({}): factor={} coarse={:?} kept={:.1}% z_span={:?} in {:.2}s",
                mode.name(),
                info.factor,
                info.coarse,
                100.0 * info.kept_frac,
                info.z_span,
                t_mask.elapsed().as_secs_f64()
            );
            if info.kept_frac >= 0.12 && info.kept_frac <= 0.96 {
                Some(mask_vol)
            } else {
                eprintln!("specimen_mask: kept_frac {:.3} outside [0.12, 0.96]; falling back to unmasked", info.kept_frac);
                None
            }
        }
    };
    let (c, s) = wedge::dft(n, dev);
    let (c_ad, s_ad) = (c.clone().autodiff(), s.clone().autodiff());
    let keep_t = Tensor::<4>::from_data(TensorData::new(keep.clone(), [1, n, n, n]), dev);
    let phys_keep_ad = Tensor::<4>::from_data(TensorData::new(phys_keep.clone(), [1, n, n, n]), dev).autodiff();
    let mut keep_nz = keep.clone();
    if !keep_nz.is_empty() {
        keep_nz[0] = 0.0;
    }
    let miss_vec: Vec<f32> = keep.iter().map(|&k| (1.0 - k).clamp(0.0, 1.0)).collect();
    let count_k: f32 = keep_nz.iter().sum::<f32>().max(1.0);
    let count_m: f32 = miss_vec.iter().sum::<f32>().max(1.0);
    let keep_nz_t = Tensor::<4>::from_data(TensorData::new(keep_nz, [1, n, n, n]), dev);
    let miss_t = Tensor::<4>::from_data(TensorData::new(miss_vec.clone(), [1, n, n, n]), dev);
    let edge = (n / 8).max(1);
    let taper1: Vec<f32> = (0..n)
        .map(|i| {
            let d = i.min(n - 1 - i);
            if d >= edge { 1.0 } else { (0.5 - 0.5 * (std::f32::consts::PI * (d as f32 + 0.5) / edge as f32).cos()).max(0.0) }
        })
        .collect();
    let taper: Vec<f32> = (0..n3).map(|i| taper1[i % n] * taper1[(i / n) % n] * taper1[i / (n * n)]).collect();
    let taper = Tensor::<5>::from_data(TensorData::new(taper, [1, 1, n, n, n]), dev);

    // Training data source: either continuous whole-volume random cropping or frozen cube bank.
    let mut cont_cropper: Option<wedge::ContCropper> = None;
    let mut vol_stores: Option<[wedge::VolStore; 2]> = None;
    let mut mask_store: Option<wedge::VolStore> = None;
    let mut bank: Option<[Bank; 2]> = None;
    let mut mask_cubes_host: Option<Vec<Vec<f32>>> = None;
    let mut mask_bank: Option<Bank> = None;
    let origins: Vec<[isize; 3]>;
    let spec_origins: Vec<[isize; 3]>;
    if cfg.cont_crop {
        let cropper = wedge::ContCropper::new_with_gold(a, b, spec_mask.as_ref(), n, cfg.signal, cfg.allow_gold_cont).with_multi_y_stride(cfg.multi_y_stride);
        let vs = match (wedge::VolStore::try_new(a, n, dev), wedge::VolStore::try_new(b, n, dev)) {
            (Some(sa), Some(sb)) => Some([sa, sb]),
            _ => None,
        };
        let ms = spec_mask.as_ref().and_then(|mv| wedge::VolStore::try_new(mv, n, dev));
        let mut srng = Rng((cfg.seed ^ 0xC047_C90B) | 1);
        // Always measure RadialSpectrum on strong specimen cubes so empty ice never biases FSC(r)/Wiener!
        spec_origins = (0..32).map(|_| cropper.sample(&mut srng).map(|c| c as isize)).collect();
        origins = spec_origins.clone();
        eprintln!(
            "cont_crop: dims={:?} cube={n} on_gpu={} mask_on_gpu={} stratified={} allow_gold={} multi_y_stride={}",
            a.n,
            vs.is_some(),
            ms.is_some(),
            cfg.stratified,
            cfg.allow_gold_cont,
            cfg.multi_y_stride
        );
        cont_cropper = Some(cropper);
        vol_stores = vs;
        mask_store = ms;
    } else {
        origins = if cfg.signal && cfg.stratified {
            eprintln!("stratified_bank: 70/20/10 sampling enabled (count={})", cfg.count.max(1));
            wedge::signal_cubes_stratified(a, Some(b), spec_mask.as_ref(), n, cfg.count.max(1), cfg.seed, false).0
        } else if cfg.signal {
            wedge::signal_cubes_masked(a, Some(b), spec_mask.as_ref(), n, cfg.count.max(1), cfg.seed, false).0
        } else {
            let mean = Vol { n: a.n, v: a.v.par_iter().zip(&b.v[..]).map(|(x, y)| 0.5 * (x + y)).collect() };
            wedge::busiest(&mean, n, cfg.count.max(1), cfg.seed)
        };
        spec_origins = if cfg.signal && cfg.stratified {
            let n_strong = ((origins.len() * 70 + 50) / 100).max(16).min(origins.len());
            origins[..n_strong].to_vec()
        } else {
            origins.clone()
        };
        if let Some(mv) = &spec_mask {
            let avg_cov: f32 = origins
                .iter()
                .map(|&o| {
                    let c = mv.cube(o, [n; 3]);
                    c.iter().sum::<f32>() / c.len() as f32
                })
                .sum::<f32>()
                / origins.len().max(1) as f32;
            eprintln!("specimen_mask: selected {} cubes, mean mask coverage {:.3}", origins.len(), avg_cov);
        }
        if !Bank::fits(origins.len(), n) {
            bail!("{} 个边长 {n} 的子块放不进显存预算，请减少 TMV_D1_COUNT", origins.len());
        }
        bank = Some([a, b].map(|h| Bank::new(&origins.iter().map(|&o| h.cube(o, [n; 3])).collect::<Vec<_>>(), n, dev)));
        let mch: Option<Vec<Vec<f32>>> = spec_mask.as_ref().map(|mv| origins.iter().map(|&o| mv.cube(o, [n; 3])).collect());
        mask_bank = match &mch {
            Some(cubes) if Bank::fits(cubes.len(), n) && n <= 96 => Some(Bank::new(cubes, n, dev)),
            _ => None,
        };
        mask_cubes_host = mch;
    }

    // Self-supervised 1D/3D radial+angular spectrum from `(a, b)` using true `phys_keep`.
    let rad_spec: Option<wedge::RadialSpectrum> = if cfg.freq_weight != 0.0 || cfg.color_noise || cfg.skip == SkipKind::Auto || cfg.skip == SkipKind::Wiener || cfg.unroll >= 2 || cfg.ang_weight || (cfg.ssdu_auto && cfg.ssdu_p > 0.0) {
        let rs = wedge::RadialSpectrum::measure(dev, a, b, &spec_origins, n, &phys_keep, &taper, &c, &s);
        let (_, w_shell) = rs.spectral_weight_cube(cfg.freq_weight);
        let at_w = |f: f32| w_shell[((f * n as f32).round() as usize).min(w_shell.len() - 1)];
        eprintln!(
            "radial_spec: fsc[0.05/0.10/0.20/0.30]=[{:.3}, {:.3}, {:.3}, {:.3}] W[0.05/0.10/0.20/0.30]=[{:.2}, {:.2}, {:.2}, {:.2}]",
            rs.fsc_at(0.05),
            rs.fsc_at(0.10),
            rs.fsc_at(0.20),
            rs.fsc_at(0.30),
            at_w(0.05),
            at_w(0.10),
            at_w(0.20),
            at_w(0.30)
        );
        Some(rs)
    } else {
        None
    };
    let rad_w: Vec<f32> = match &rad_spec {
        Some(rs) if cfg.ang_weight => {
            let (w3d, diag) = rs.angular_weight_cube(cfg.freq_weight);
            eprintln!("ang_weight: fsc(0.20) at [0°, ±30°, ±55°]=[{:.3}, {:.3}, {:.3}]", diag[0], diag[1], diag[2]);
            w3d
        }
        Some(rs) if cfg.freq_weight != 0.0 => rs.spectral_weight_cube(cfg.freq_weight).0,
        _ => vec![1.0; n3],
    };
    let f_keep = (keep.iter().sum::<f32>() / n3 as f32).clamp(0.1, 1.0);
    let refill_noise_gain: f32 = if cfg.refill_scale { (1.0 / f_keep).sqrt() } else { 1.0 };
    if cfg.refill_scale {
        eprintln!("refill_scale: f_keep={f_keep:.3} -> noise_gain={refill_noise_gain:.3}");
    }
    // Missing-wedge Parseval noise energy `Q_M = n³ * sum_{k in M} amp(k)²` for M2 (`refill_projected`).
    let refill_q_m: f32 = {
        let sum_m_amp2: f32 = match &rad_spec {
            Some(rs) if cfg.color_noise => {
                let amp = rs.noise_amplitude_cube();
                miss_vec.iter().zip(&amp).map(|(&mv, &a)| mv * a * a).sum()
            }
            _ => count_m,
        };
        (n3 as f32 * sum_m_amp2).max(1e-6)
    };
    if cfg.refill_projected {
        eprintln!("refill_projected: count_k={count_k:.0} count_m={count_m:.0} q_m/n3={:.1}", refill_q_m / n3 as f32);
    }

    // Unit-variance refill noise (spectrum-matched colored when `color_noise=true`, else white).
    let nb_count = (PART_BYTES / (4 * n3)).clamp(4, 32);
    let noise = if !cfg.fresh_noise {
        Some(match &rad_spec {
            Some(rs) if cfg.color_noise => rs.colored_noise_bank(nb_count, cfg.seed, &c, &s, dev),
            _ => {
                let mut nrng = Rng((cfg.seed ^ 0x9E37_79B9_7F4A) | 1);
                let noise_cubes: Vec<Vec<f32>> = (0..nb_count).map(|_| (0..n3).map(|_| nrng.gauss()).collect()).collect();
                Bank::new(&noise_cubes, n, dev)
            }
        })
    } else {
        None
    };
    let fresh_noise_amp: Option<Tensor<4>> = if cfg.fresh_noise && cfg.color_noise {
        rad_spec.as_ref().map(|rs| Tensor::<4>::from_data(TensorData::new(rs.noise_amplitude_cube(), [1, n, n, n]), dev))
    } else {
        None
    };
    let s_neg = s.clone().neg();
    let per_rot = |w: Vec<Vec<f32>>| -> Vec<Tensor<4>> { w.into_iter().map(|w| Tensor::<4>::from_data(TensorData::new(w, [1, n, n, n]), dev).autodiff()).collect() };

    // What the network's result is compared through.
    enum Loss {
        Tomogram(Vec<Tensor<4>>),
        Slices(Vec<Tensor<4>>),
        Projection(Projector),
    }
    let mut view_weights = vec![1.0; tilts.len()];
    let loss = if cfg.mode == Mode::Tomogram {
        if cfg.full {
            // Whole-cube MSE does not index per-rotation Fourier weights; skip allocating them.
            Loss::Tomogram(vec![])
        } else {
            let deep_cone_beta: f32 = std::env::var("TMV_D1_DEEP_CONE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
            let dc_w: Vec<f32> = if deep_cone_beta > 0.0 {
                let lo_deg = g.min_tilt.unwrap_or(-g.max_tilt);
                let hi_deg = g.max_tilt;
                let d_max = (0.5 * (lo_deg + 180.0 - hi_deg)).max(1.0);
                let sf = |i: usize| (if i <= n / 2 { i as f32 } else { i as f32 - n as f32 }) / n as f32;
                let mut v = vec![1.0f32; n3];
                for z in 0..n {
                    let fz = sf(z);
                    for y in 0..n {
                        let row = (z * n + y) * n;
                        for x in 0..n {
                            let fx = sf(x);
                            let deg = ((fz.atan2(fx).to_degrees() + 90.0).rem_euclid(180.0)) - 90.0;
                            let ang_pos = if deg < lo_deg { deg + 180.0 } else { deg };
                            let d_edge = (ang_pos - hi_deg).abs().min((lo_deg + 180.0 - ang_pos).abs());
                            let dn = (d_edge / d_max).clamp(0.0, 1.0);
                            v[row + x] = 1.0 + deep_cone_beta * dn * dn;
                        }
                    }
                }
                eprintln!("deep_cone: beta={deep_cone_beta:.2} lo={lo_deg:.1} hi={hi_deg:.1} d_max={d_max:.1}");
                v
            } else {
                vec![1.0f32; n3]
            };
            let build_rot_weight = |target: Vec<f32>, rw: &[f32]| -> Vec<f32> {
                let sum_both: f32 = target
                    .iter()
                    .zip(&keep)
                    .zip(rw)
                    .filter(|((&t, &k), _)| t > 0.0 && k > 0.0)
                    .map(|((&t, _), &w)| t * w)
                    .sum::<f32>()
                    .max(1e-12);
                let sum_new: f32 = target
                    .iter()
                    .zip(&keep)
                    .zip(rw)
                    .zip(&dc_w)
                    .filter(|(((&t, &k), _), _)| t > 0.0 && k == 0.0)
                    .map(|(((&t, _), &w), &dc)| t * w * dc)
                    .sum::<f32>()
                    .max(1e-12);
                target
                    .iter()
                    .zip(&keep)
                    .zip(rw)
                    .zip(&dc_w)
                    .map(|(((&t, &k), &w), &dc)| if k > 0.0 { t * w / sum_both } else { t * w * dc * cfg.omega / sum_new })
                    .collect()
            };
            let mut weights_host: Vec<Vec<f32>> = rots
                .iter()
                .map(|r| {
                    // Under pyramid_v2, supervise strictly on rotated true physical tilts (`phys_keep`)
                    // while retaining `known_low` in input/refill conditioning (`keep`).
                    let target = wedge::turn_mask(&phys_keep, n, r);
                    let rw = if cfg.ang_weight { wedge::turn_mask(&rad_w, n, r) } else { rad_w.clone() };
                    build_rot_weight(target, &rw)
                })
                .collect();
            for f in &free {
                weights_host.push(build_rot_weight(f.mask.clone(), &rad_w));
            }
            Loss::Tomogram(per_rot(weights_host))
        }
    } else {
        // Each view's noise, from what the halves disagree on in it: the
        // views count by 1/σ² (mean 1), in both forms of the loss.
        let plain = Projector::new(n, tilts, false, dev)?;
        let mut noise_power = vec![0f64; tilts.len()];
        let sample = origins.len().min(16);
        for i in 0..sample {
            let (ca, cb) = match &bank {
                Some(bk) => (bk[0].cube(i), bk[1].cube(i)),
                None => (
                    Tensor::<5>::from_data(TensorData::new(a.cube(origins[i], [n; 3]), [1, 1, n, n, n]), dev),
                    Tensor::<5>::from_data(TensorData::new(b.cube(origins[i], [n; 3]), [1, 1, n, n, n]), dev),
                ),
            };
            for (acc, v) in noise_power.iter_mut().zip(plain.per_view((ca - cb) * taper.clone())) {
                *acc += v as f64 / sample as f64;
            }
        }
        let floor = noise_power.iter().cloned().fold(0f64, f64::max) * 1e-3 + 1e-30;
        let inv: Vec<f64> = noise_power.iter().map(|&p| 1.0 / p.max(floor)).collect();
        let mean = inv.iter().sum::<f64>() / inv.len() as f64;
        view_weights = inv.iter().map(|&v| (v / mean) as f32).collect();
        if cfg.mode == Mode::Projection {
            Loss::Projection(if cfg.ramp { Projector::new(n, tilts, true, dev)? } else { plain }.weighted(&view_weights))
        } else {
            drop(plain);
            let density = slice_density(n, tilts, &view_weights, cfg.ramp);
            Loss::Slices(per_rot(rots.iter().map(|r| wedge::turn_mask(&density, n, r)).collect()))
        }
    };

    // Binary rotated physical target support `T` per rotation for M1 (`project_target`).
    let target_phys_masks: Vec<Tensor<4>> = if cfg.project_target && cfg.mode == Mode::Tomogram && !cfg.full {
        let mut masks: Vec<Vec<f32>> = rots.iter().map(|r| wedge::turn_mask(&phys_keep, n, r)).collect();
        for f in &free {
            masks.push(f.mask.iter().map(|&v| if v > 0.5 { 1.0 } else { 0.0 }).collect());
        }
        eprintln!("project_target: enabled ({} binary rotated physical masks)", masks.len());
        per_rot(masks)
    } else {
        vec![]
    };

    // Resolve thickness/SNR-adaptive SSDU-tilt probability from measured half-map FSC(0.20).
    let eff_ssdu_p = wedge::resolve_ssdu_p(cfg.ssdu_p, cfg.ssdu_auto, rad_spec.as_ref().map(|rs| rs.fsc_at(0.20)));
    if cfg.ssdu_auto && cfg.ssdu_p > 0.0 {
        let fsc20 = rad_spec.as_ref().map_or(f32::NAN, |rs| rs.fsc_at(0.20));
        eprintln!("ssdu_auto: fsc(0.20)={fsc20:.3} -> p={eff_ssdu_p:.2}");
    }

    // Native-orientation tilt-holdout sub-masks (`SSDU-tilt` v1 or upgraded 20-mask `SSDU-tilt v2`).
    let mut ssdu_ctx_2d: Vec<Tensor<4>> = vec![];
    let ctx_dft: Option<(Tensor<2>, Tensor<2>)> = if cfg.mode == Mode::Tomogram && eff_ssdu_p > 0.0 && cfg.ssdu_ctx && cfg.cont_crop && !cfg.std_match && n <= 64 {
        Some(wedge::dft(2 * n, dev))
    } else {
        None
    };
    // Exact 3D low-frequency ball at 2n resolution (avoids 2D cylinder leakage along ky when known_low > 0).
    let ctx_low_ball_3d: Option<Tensor<4>> = if ctx_dft.is_some() && cfg.known_low > 0.0 {
        let n2 = 2 * n;
        let ball = build_low_ball_3d(n2, cfg.known_low);
        Some(Tensor::<4>::from_data(TensorData::new(ball, [1, n2, n2, n2]), dev))
    } else {
        None
    };
    let ssdu_masks: Vec<(Tensor<4>, Tensor<4>)> = if cfg.mode == Mode::Tomogram && eff_ssdu_p > 0.0 && tilts.len() >= 10 {
        let mut sorted = tilts.to_vec();
        sorted.sort_by(f32::total_cmp);
        let (lo_t, hi_t) = (sorted[0], *sorted.last().unwrap());
        let sf = |i: usize, m: usize| (if i <= m / 2 { i as f32 } else { i as f32 - m as f32 }) / m as f32;
        if cfg.ssdu_v2 {
            // 20 physics-matched masks directly in (kx, kz) tilt-angle space:
            // 14 edge-wedge trims (6..26 deg single-sided + 12..30 deg dual-sided) + 6 interior 14 deg sectors.
            // Target support uses `phys_keep` (true physical tilts only), while `r < known_low` stays in `sub_keep`.
            #[derive(Clone, Copy)]
            enum Spec {
                Edge(f32, f32),
                Sector(f32, f32),
            }
            let mut specs: Vec<Spec> = Vec::with_capacity(20);
            for &d in &[6.0f32, 10.0, 15.0, 20.0, 26.0] {
                if hi_t - d > lo_t + 25.0 {
                    specs.push(Spec::Edge(lo_t, hi_t - d));
                }
                if lo_t + d < hi_t - 25.0 {
                    specs.push(Spec::Edge(lo_t + d, hi_t));
                }
            }
            for &d in &[6.0f32, 9.0, 12.0, 15.0] {
                if hi_t - d > lo_t + d + 25.0 {
                    specs.push(Spec::Edge(lo_t + d, hi_t - d));
                }
            }
            let (s_lo, s_hi) = (lo_t + 12.0, hi_t - 12.0);
            if s_hi > s_lo + 12.0 {
                for k in 0..6 {
                    let tc = s_lo + (s_hi - s_lo) * (k as f32 + 0.5) / 6.0;
                    specs.push(Spec::Sector(tc - 7.0, tc + 7.0));
                }
            }
            let angle_kept = |spec: Spec, fx: f32, fz: f32| -> bool {
                let (mut a, mut b) = (fx, fz);
                if a < 0.0 || (a == 0.0 && b < 0.0) {
                    a = -a;
                    b = -b;
                }
                if a == 0.0 && b == 0.0 {
                    return true;
                }
                let deg = b.atan2(a).to_degrees();
                match spec {
                    Spec::Edge(l, h) => deg >= l - 1e-4 && deg <= h + 1e-4,
                    Spec::Sector(l, h) => !(deg >= l && deg <= h),
                }
            };
            let mut raw_masks: Vec<(Spec, Vec<f32>, f32, f32)> = Vec::new();
            for spec in specs {
                let mut sub_keep = vec![0.0f32; n3];
                for z in 0..n {
                    let fz = sf(z, n);
                    for y in 0..n {
                        let fy = sf(y, n);
                        let row = (z * n + y) * n;
                        for x in 0..n {
                            let fx = sf(x, n);
                            let idx = row + x;
                            if keep[idx] <= 0.0 {
                                continue;
                            }
                            let r = (fx * fx + fy * fy + fz * fz).sqrt();
                            if (cfg.known_low > 0.0 && r < cfg.known_low) || angle_kept(spec, fx, fz) {
                                sub_keep[idx] = keep[idx];
                            }
                        }
                    }
                }
                // M5: Conservative Nyquist Hermitian symmetrization `m'(k) = min(m(k), m(-k))`
                // so one-sided SSDU edge trims never leak split Nyquist conjugate pairs at half amplitude.
                wedge::symmetrize_mask(&mut sub_keep, n);
                let sum_both: f32 = phys_keep.iter().zip(&sub_keep).zip(&rad_w).filter(|((&t, &k), _)| t > 0.0 && k > 0.0).map(|((&t, _), &w)| t * w).sum();
                let sum_new: f32 = phys_keep.iter().zip(&sub_keep).zip(&rad_w).filter(|((&t, &k), _)| t > 0.0 && k == 0.0).map(|((&t, _), &w)| t * w).sum();
                if sum_both > 1e-6 && sum_new > 1e-6 {
                    raw_masks.push((spec, sub_keep, sum_both, sum_new));
                }
            }
            let mean_sum_new: f32 = (raw_masks.iter().map(|m| m.3).sum::<f32>() / raw_masks.len().max(1) as f32).max(1e-6);
            let mut built = Vec::with_capacity(raw_masks.len());
            let n2 = 2 * n;
            for (spec, sub_keep, sum_both, _) in raw_masks {
                let w_ssdu: Vec<f32> = phys_keep
                    .iter()
                    .zip(&sub_keep)
                    .zip(&rad_w)
                    .map(|((&t, &k), &w)| t * w * if k > 0.0 { 1.0 / sum_both } else { cfg.omega / mean_sum_new })
                    .collect();
                let sk_t = Tensor::<4>::from_data(TensorData::new(sub_keep, [1, n, n, n]), dev);
                let sw_t = Tensor::<4>::from_data(TensorData::new(w_ssdu, [1, n, n, n]), dev).autodiff();
                built.push((sk_t, sw_t));
                if ctx_dft.is_some() {
                    // Compact 2D (kz, kx) physical-angular mask at 2n resolution; combined on device
                    // with the exact 3D low-frequency ball `ctx_low_ball_3d` (zero ky cylinder leak!).
                    let phys_2n = (cfg.mask == MaskKind::Tilts).then(|| wedge::tilt_mask(n2, g, tilts));
                    let mut m2d = vec![0.0f32; n2 * n2];
                    for z in 0..n2 {
                        let fz = sf(z, n2);
                        for x in 0..n2 {
                            let fx = sf(x, n2);
                            let in_phys = match &phys_2n {
                                Some(tm) => tm[(z * n2) * n2 + x] > 0.5,
                                None => angle_kept(Spec::Edge(lo_t, hi_t), fx, fz),
                            };
                            m2d[z * n2 + x] = if in_phys && angle_kept(spec, fx, fz) { 1.0 } else { 0.0 };
                        }
                    }
                    // M5: Conservative 2D Nyquist symmetrization on the 2n (kz, kx) context plane.
                    for z in 0..n2 {
                        let jz = (n2 - z) % n2;
                        for x in 0..n2 {
                            let jx = (n2 - x) % n2;
                            let i = z * n2 + x;
                            let j = jz * n2 + jx;
                            if i < j {
                                let v = m2d[i].min(m2d[j]);
                                m2d[i] = v;
                                m2d[j] = v;
                            }
                        }
                    }
                    ssdu_ctx_2d.push(Tensor::<4>::from_data(TensorData::new(m2d, [1, n2, 1, n2]), dev));
                }
            }
            eprintln!("ssdu_tilt_v2: p={eff_ssdu_p:.2} masks={} ctx2n={} mean_new={:.1}", built.len(), !ssdu_ctx_2d.is_empty(), mean_sum_new);
            built
        } else {
            let len_t = sorted.len();
            let mut subsets: Vec<Vec<f32>> = vec![
                sorted[..len_t - 2].to_vec(),
                sorted[..len_t - 4].to_vec(),
                sorted[2..].to_vec(),
                sorted[4..].to_vec(),
                sorted[2..len_t - 2].to_vec(),
                sorted.iter().enumerate().filter(|(i, _)| i % 4 != 2).map(|(_, &t)| t).collect(),
            ];
            subsets.retain(|s| s.len() >= 6);
            let mut built = Vec::new();
            for sub in subsets {
                let (lo, hi) = sub.iter().fold((f32::MAX, f32::MIN), |(l, h), &t| (l.min(t), h.max(t)));
                let sub_g = Geometry { min_tilt: Some(lo), max_tilt: hi, ..*g };
                let sub_keep = build_keep_mask(n, &sub_g, &sub, cfg.mask, cfg.known_low);
                let sum_both: f32 = phys_keep.iter().zip(&sub_keep).zip(&rad_w).filter(|((&t, &k), _)| t > 0.0 && k > 0.0).map(|((&t, _), &w)| t * w).sum::<f32>();
                let sum_new: f32 = phys_keep.iter().zip(&sub_keep).zip(&rad_w).filter(|((&t, &k), _)| t > 0.0 && k == 0.0).map(|((&t, _), &w)| t * w).sum::<f32>();
                if sum_both > 1e-6 && sum_new > 1e-6 {
                    let w_ssdu: Vec<f32> = phys_keep
                        .iter()
                        .zip(&sub_keep)
                        .zip(&rad_w)
                        .map(|((&t, &k), &w)| t * w * if k > 0.0 { 1.0 / sum_both } else { cfg.omega / sum_new })
                        .collect();
                    let sk_t = Tensor::<4>::from_data(TensorData::new(sub_keep, [1, n, n, n]), dev);
                    let sw_t = Tensor::<4>::from_data(TensorData::new(w_ssdu, [1, n, n, n]), dev).autodiff();
                    built.push((sk_t, sw_t));
                }
            }
            eprintln!("ssdu_tilt: p={eff_ssdu_p:.2} masks={}", built.len());
            built
        }
    } else {
        vec![]
    };

    let resolved_skip = match cfg.skip {
        SkipKind::Auto => {
            let fsc20 = rad_spec.as_ref().map_or(0.0, |rs| rs.fsc_at(0.20));
            let s = if fsc20 >= 0.55 {
                SkipKind::On
            } else if fsc20 >= 0.25 {
                SkipKind::Wiener
            } else {
                SkipKind::Off
            };
            eprintln!("skip_auto: fsc(0.20)={fsc20:.3} -> {s:?}");
            s
        }
        other => other,
    };
    let dc_mask_vec: Option<Vec<f32>> = if cfg.unroll >= 2 {
        let mask = rad_spec.as_ref().unwrap().dc_anchor_mask(&phys_keep, cfg.dc_lambda);
        eprintln!("unroll: steps={} dc_lambda={:.2} mean_anchor={:.4}", cfg.unroll, cfg.dc_lambda, mask.iter().sum::<f32>() / n3 as f32);
        Some(mask)
    } else {
        None
    };
    let w_dc_t: Option<Tensor<4>> = dc_mask_vec.as_ref().map(|v| Tensor::<4>::from_data(TensorData::new(v.clone(), [1, n, n, n]), dev));
    let w_dc_ad: Option<Tensor<4>> = w_dc_t.as_ref().map(|t| t.clone().autodiff());
    let ad = dev.clone().autodiff();
    ad.seed(cfg.seed);
    let arch = NetArch { norm: cfg.norm, n_conv: cfg.n_conv, slope: cfg.slope, resblock: cfg.resblock, skip: resolved_skip, max_ch: cfg.max_ch };
    let mut net = Net::new_with_arch(cfg.base, cfg.levels, arch, &ad);
    if resolved_skip == SkipKind::Wiener {
        let k_vec = rad_spec.as_ref().unwrap().wiener_skip_kernel(7);
        let center = k_vec[3 * 49 + 3 * 7 + 3];
        let resp = wedge::RadialSpectrum::wiener_skip_response(&k_vec, 7, &[0.05, 0.10, 0.20, 0.30]);
        eprintln!(
            "wiener_skip: 7x7x7 FIR center={center:.4} sum={:.4} H_ax=[{:.3},{:.3},{:.3},{:.3}] H_diag=[{:.3},{:.3},{:.3},{:.3}]",
            k_vec.iter().sum::<f32>(),
            resp[0].0, resp[1].0, resp[2].0, resp[3].0,
            resp[0].1, resp[1].1, resp[2].1, resp[3].1
        );
        net.set_wiener_skip(&k_vec, 7, &ad);
    }
    if cfg.split_half_bn {
        eprintln!("split_half_bn: enabled (independent even/odd BN stats + pooled running moments)");
    }
    let mut ema_net: Option<Net> = (cfg.ema > 0.0).then(|| net.valid());
    let mut opt = crate::conv_grad::adamw(cfg.weight_decay);
    let mut scaler = crate::conv_grad::LossScaler::new();
    // Keep seed 1 identical to historical baselines while separating seeds 2, 3, ...
    let mut rng = Rng(if cfg.seed == 1 { 1 } else { cfg.seed.wrapping_mul(2) | 1 });
    let m = (cfg.batch / 2).max(1);
    let mm = 2 * m;
    let (mut loss_avg, mut seen, mut pending) = (0f32, 0usize, vec![]);
    let (mut history, mut wedge_share) = (vec![], vec![]);
    let started = std::time::Instant::now();
    // Kernels are compiled and tuned in the first steps: timed apart.
    let warm = if cfg.steps > 60 { 20 } else { 0 };
    let mut warm_s = 0.0;
    let settle_every: usize = std::env::var("TMV_D1_SETTLE_EVERY").ok().and_then(|v| v.trim().parse().ok()).filter(|&v| v > 0).unwrap_or(5);
    let step_prof_on: bool = std::env::var("TMV_D1_STEP_PROFILE").is_ok_and(|v| v.trim() != "0" && !v.trim().is_empty());
    let prof_start = warm;
    let prof_end = (warm + 50).min(cfg.steps);
    let mut prof_acc = [0.0f64; 9]; // [crop, refill, turn_cut, fwd, loss, bwd, opt_step, ema, settle]
    let mut prof_n = 0usize;
    let prof_lap = |on: bool, idx: usize, t: &mut std::time::Instant, acc: &mut [f64; 9]| {
        if on {
            let _ = dev.sync();
            acc[idx] += t.elapsed().as_secs_f64();
            *t = std::time::Instant::now();
        }
    };
    for step in 0..cfg.steps {
        let prof_now = step_prof_on && step >= prof_start && step < prof_end;
        let mut t_prof = if prof_now {
            let _ = dev.sync();
            std::time::Instant::now()
        } else {
            started
        };
        if wedge::CANCEL.load(Ordering::SeqCst) {
            bail!("已取消");
        }
        // The same picks whatever the mode and the refill: runs of one
        // seed see the same cubes, turned alike.
        let (picks_idx, picks_orig, picks_rot): (Vec<usize>, Vec<[usize; 3]>, Vec<usize>) = if let Some(cropper) = &cont_cropper {
            let mut origs = Vec::with_capacity(m);
            let mut rts = Vec::with_capacity(m);
            for _ in 0..m {
                origs.push(if cfg.stratified { cropper.sample_stratified(&mut rng) } else { cropper.sample(&mut rng) });
                let r = if !free.is_empty() && (rng.below(1 << 20) as f32) < cfg.free * (1 << 20) as f32 { nr + rng.below(free.len()) } else { rng.below(nr) };
                rts.push(r);
            }
            (vec![], origs, rts)
        } else {
            let mut idxs = Vec::with_capacity(m);
            let mut rts = Vec::with_capacity(m);
            for _ in 0..m {
                idxs.push(rng.below(origins.len()));
                let r = if !free.is_empty() && (rng.below(1 << 20) as f32) < cfg.free * (1 << 20) as f32 { nr + rng.below(free.len()) } else { rng.below(nr) };
                rts.push(r);
            }
            (idxs, vec![], rts)
        };
        let noise_picks: Vec<(usize, usize)> = match &noise {
            Some(nb) => (0..mm).map(|_| (rng.below(nb.len()), rng.below(rots.len()))).collect(),
            None => vec![],
        };
        let rot = |j: usize| &rots[picks_rot[j % m].min(nr - 1)];
        // Sample j: half j / m at position j % m; its target is the other half.
        let x = if cfg.cont_crop {
            match &vol_stores {
                Some(vs) => Tensor::cat((0..2).flat_map(|h| picks_orig.iter().map(move |&o| vs[h].crop(o))).collect(), 0),
                None => {
                    let vols = [a, b];
                    let flat: Vec<f32> = (0..2).flat_map(|h| picks_orig.iter().flat_map(move |&o| vols[h].cube(o.map(|v| v as isize), [n; 3]))).collect();
                    Tensor::<5>::from_data(TensorData::new(flat, [mm, 1, n, n, n]), dev)
                }
            }
        } else {
            let bk = bank.as_ref().unwrap();
            Tensor::cat((0..2).flat_map(|h| picks_idx.iter().map(move |&i| bk[h].cube(i))).collect(), 0)
        };
        let swap = |t: Tensor<5>| Tensor::cat(vec![t.clone().narrow(0, m, m), t.narrow(0, 0, m)], 0);
        let turn_all = |t: &Tensor<5>, back: bool| {
            Tensor::cat(
                (0..mm)
                    .map(|j| {
                        let one = t.clone().narrow(0, j, 1);
                        match picks_rot[j % m].checked_sub(nr) {
                            Some(f) if !back => wedge::free_turn_dev(one, &free[f]),
                            _ => turn_dev(one, &if back { rot(j).inverse() } else { *rot(j) }),
                        }
                    })
                    .collect(),
                0,
            )
        };
        // Per-cube mean/std helper (population variance, matching IsoNet2 `std(correction=0)`).
        let cube_stats = |t: &Tensor<5>| -> (Tensor<5>, Tensor<5>) {
            let flat = t.clone().reshape([mm, n3]);
            let mean = flat.clone().mean_dim(1);
            let diff = flat - mean.clone();
            let std = (diff.clone() * diff).mean_dim(1).clamp_min(1e-12).sqrt();
            (mean.reshape([mm, 1, 1, 1, 1]), std.reshape([mm, 1, 1, 1, 1]))
        };
        let (x_work, orig_stats) = if cfg.std_match {
            let xc = wedge::spectral_cut(x.clone().reshape([mm, n, n, n]), &c, &s, &keep_t).reshape([mm, 1, n, n, n]);
            let st = cube_stats(&xc);
            (xc, Some(st))
        } else {
            (x.clone(), None)
        };
        prof_lap(prof_now, 0, &mut t_prof, &mut prof_acc);
        // Optional native-orientation tilt-holdout step (`SSDU-tilt`, no rotation, no refill).
        let ssdu_idx: Option<usize> = if !ssdu_masks.is_empty() && (rng.below(1 << 20) as f32) < eff_ssdu_p * (1 << 20) as f32 {
            Some(rng.below(ssdu_masks.len()))
        } else {
            None
        };
        let (input, turned_target) = if let Some(si) = ssdu_idx {
            prof_lap(prof_now, 1, &mut t_prof, &mut prof_acc);
            let inp = if let (Some((c2, s2)), Some(m2d)) = (&ctx_dft, ssdu_ctx_2d.get(si)) {
                // Leak-free 2n-context Fourier cut: eliminates finite-window leakage at edge tilts.
                let n2 = 2 * n;
                let half = (n / 2) as isize;
                let vols = [a, b];
                let x2 = if let Some(vs) = &vol_stores {
                    let pieces: Vec<Tensor<4>> = (0..2)
                        .flat_map(|h| {
                            picks_orig.iter().map(move |&o| {
                                let orig = [o[0] as isize - half, o[1] as isize - half, o[2] as isize - half];
                                vs[h].try_crop_side(orig, n2).unwrap_or_else(|| {
                                    Tensor::<4>::from_data(TensorData::new(vols[h].cube(orig, [n2; 3]), [1, n2, n2, n2]), dev)
                                })
                            })
                        })
                        .collect();
                    Tensor::cat(pieces, 0)
                } else {
                    let flat2: Vec<f32> = (0..2)
                        .flat_map(|h| picks_orig.iter().flat_map(move |&o| vols[h].cube([o[0] as isize - half, o[1] as isize - half, o[2] as isize - half], [n2; 3])))
                        .collect();
                    Tensor::<4>::from_data(TensorData::new(flat2, [mm, n2, n2, n2]), dev)
                };
                let mut m3d = m2d.clone().repeat_dim(2, n2);
                if let Some(ball) = &ctx_low_ball_3d {
                    m3d = (m3d + ball.clone()).clamp_max(1.0);
                }
                let cut2 = wedge::spectral_cut(x2, c2, s2, &m3d);
                cut2.narrow(1, n / 2, n).narrow(2, n / 2, n).narrow(3, n / 2, n).reshape([mm, 1, n, n, n])
            } else {
                let (ref sub_keep_t, _) = ssdu_masks[si];
                wedge::spectral_cut(x_work.clone().reshape([mm, n, n, n]), &c, &s, sub_keep_t).reshape([mm, 1, n, n, n])
            };
            prof_lap(prof_now, 2, &mut t_prof, &mut prof_acc);
            (inp, x_work.clone())
        } else {
            let filled = if cfg.refill {
                let run_teacher = |m_net: &Net, inp: Tensor<5>| -> Tensor<5> {
                    let mut u = m_net.forward(inp.clone());
                    if let Some(wdc) = &w_dc_t {
                        for _ in 1..cfg.unroll {
                            u = unroll_step(m_net, &inp, u, &c, &s, wdc);
                        }
                    }
                    u
                };
                let z = match &noise {
                    Some(nb) => Tensor::cat(noise_picks.iter().map(|&(i, r)| turn_dev(nb.cube(i), &rots[r])).collect(), 0),
                    None => {
                        let raw = Tensor::<5>::random([mm, 1, n, n, n], Distribution::Normal(0.0, 1.0), dev);
                        if let Some(amp) = &fresh_noise_amp {
                            let (re, im) = wedge::dft3(raw.reshape([mm, n, n, n]), None, &c, &s);
                            let out = wedge::idft3_real(re * amp.clone(), im * amp.clone(), &c, &s_neg);
                            (out / n3 as f32).reshape([mm, 1, n, n, n])
                        } else {
                            raw
                        }
                    }
                };
                if cfg.refill_projected {
                    // M2: Parseval-exact projected refill noise budget reusing X = dft3(x_work).
                    let (x_re, x_im) = wedge::dft3(x_work.clone().reshape([mm, n, n, n]), None, &c, &s);
                    let x_refill = if cfg.cut_refill && !cfg.std_match {
                        (wedge::idft3_real(x_re.clone() * keep_t.clone(), x_im.clone() * keep_t.clone(), &c, &s_neg) / n3 as f32).reshape([mm, 1, n, n, n])
                    } else {
                        x_work.clone()
                    };
                    let p = match &ema_net {
                        Some(ema) => run_teacher(ema, x_refill),
                        None => run_teacher(&net.valid(), x_refill),
                    };
                    // Measured-cone per-mode half noise power extrapolated to missing wedge M.
                    let dx_re = x_re.clone().narrow(0, 0, m) - x_re.clone().narrow(0, m, m);
                    let dx_im = x_im.clone().narrow(0, 0, m) - x_im.clone().narrow(0, m, m);
                    let e_dx_k = ((dx_re.clone() * dx_re + dx_im.clone() * dx_im) * keep_nz_t.clone())
                        .reshape([m, n3])
                        .sum_dim(1);
                    let d_m = e_dx_k * (count_m / (2.0 * count_k));
                    // Missing-only teacher half disagreement energy P_M (half batch size `m`).
                    let dp = (p.clone().narrow(0, 0, m) - p.clone().narrow(0, m, m)).reshape([m, n, n, n]);
                    let (dp_re, dp_im) = wedge::dft3(dp, None, &c, &s);
                    let p_m = ((dp_re.clone() * dp_re + dp_im.clone() * dp_im) * miss_t.clone())
                        .reshape([m, n3])
                        .sum_dim(1)
                        * 0.5;
                    let short = ((d_m - p_m).clamp_min(0.0) / refill_q_m)
                        .sqrt()
                        .repeat_dim(0, 2)
                        .reshape([mm, 1, 1, 1, 1]);
                    let guess = (p + z * short).reshape([mm, n, n, n]);
                    let (g_re, g_im) = wedge::dft3(guess, None, &c, &s);
                    let f_re = x_re * keep_t.clone() + g_re * miss_t.clone();
                    let f_im = x_im * keep_t.clone() + g_im * miss_t.clone();
                    (wedge::idft3_real(f_re, f_im, &c, &s_neg) / n3 as f32).reshape([mm, 1, n, n, n])
                } else {
                    // The teacher (EMA when enabled, else live student) without gradients, on both halves at once.
                    let x_refill = if cfg.cut_refill && !cfg.std_match {
                        wedge::spectral_cut(x_work.clone().reshape([mm, n, n, n]), &c, &s, &keep_t).reshape([mm, 1, n, n, n])
                    } else {
                        x_work.clone()
                    };
                    let p = match &ema_net {
                        Some(ema) => run_teacher(ema, x_refill),
                        None => run_teacher(&net.valid(), x_refill),
                    };
                    // Noise of one half: what the halves disagree on; the guess
                    // has less, and is topped up to the data's level.
                    let spread = |t: &Tensor<5>| (t.clone().narrow(0, 0, m) - t.clone().narrow(0, m, m)).reshape([m, n3]).var(1);
                    let short = ((spread(&x) - spread(&p)) * 0.5).clamp_min(0.0).sqrt().repeat_dim(0, 2).reshape([mm, 1, 1, 1, 1]) * refill_noise_gain;
                    let guess = p + z * short;
                    fill(x_work.clone().reshape([mm, n, n, n]), guess.reshape([mm, n, n, n]), &c, &s, &keep_t).reshape([mm, 1, n, n, n])
                }
            } else {
                x_work.clone()
            };
            prof_lap(prof_now, 1, &mut t_prof, &mut prof_acc);
            let turned = turn_all(&filled, false);
            let inp = wedge::spectral_cut(turned.clone().reshape([mm, n, n, n]), &c, &s, &keep_t).reshape([mm, 1, n, n, n]);
            prof_lap(prof_now, 2, &mut t_prof, &mut prof_acc);
            (inp, turned)
        };
        let input = if let Some((orig_mean, orig_std)) = orig_stats {
            let (in_mean, in_std) = cube_stats(&input);
            (input - in_mean) / in_std * orig_std + orig_mean
        } else {
            input
        };
        let inp_ad = input.autodiff();
        let (v, v_first): (Tensor<5>, Option<Tensor<5>>) = {
            let _bn_guard = cfg.split_half_bn.then(|| crate::conv_grad::SplitHalfBnGuard::set(true));
            let mut v_out = net.forward(inp_ad.clone());
            let mut vf: Option<Tensor<5>> = None;
            if let Some(wdc) = &w_dc_ad {
                let wdc_step = match ssdu_idx {
                    Some(si) => wdc.clone() * ssdu_masks[si].0.clone().autodiff(),
                    None => wdc.clone(),
                };
                vf = Some(v_out.clone());
                for _ in 1..cfg.unroll {
                    v_out = unroll_step(&net, &inp_ad, v_out, &c_ad, &s_ad, &wdc_step);
                }
            }
            (v_out, vf)
        };
        prof_lap(prof_now, 3, &mut t_prof, &mut prof_acc);
        // A zero added to the result: its gradient is the loss's on the result.
        let leaf = (cfg.probe > 0 && step % cfg.probe == 0).then(|| Tensor::<5>::zeros([mm, 1, n, n, n], &ad).require_grad());
        let v = match &leaf {
            Some(z) => v + z.clone(),
            None => v,
        };
        let apply_taper = |d: Tensor<5>| if cfg.taper { d * taper.clone().repeat_dim(0, mm).autodiff() } else { d };
        let weights = |w: &[Tensor<4>]| match ssdu_idx {
            Some(si) => ssdu_masks[si].1.clone().repeat_dim(0, mm),
            None => Tensor::cat((0..mm).map(|j| w[picks_rot[j % m]].clone()).collect(), 0),
        };
        let mask_weight = || -> Option<Tensor<5>> {
            let mv = spec_mask.as_ref()?;
            let m_half = if cfg.cont_crop {
                match &mask_store {
                    Some(ms) => Tensor::cat(picks_orig.iter().map(|&o| ms.crop(o)).collect(), 0),
                    None => {
                        let flat: Vec<f32> = picks_orig.iter().flat_map(|&o| mv.cube(o.map(|v| v as isize), [n; 3])).collect();
                        Tensor::<5>::from_data(TensorData::new(flat, [m, 1, n, n, n]), dev)
                    }
                }
            } else {
                match &mask_bank {
                    Some(mb) => Tensor::cat(picks_idx.iter().map(|&i| mb.cube(i)).collect(), 0),
                    None => {
                        let host = mask_cubes_host.as_ref().unwrap();
                        let flat: Vec<f32> = picks_idx.iter().flat_map(|&i| host[i].iter().copied()).collect();
                        Tensor::<5>::from_data(TensorData::new(flat, [m, 1, n, n, n]), dev)
                    }
                }
            };
            let m_rep = m_half.repeat_dim(0, 2);
            let m_rot = if ssdu_idx.is_some() { m_rep.clamp(0.0, 1.0) } else { turn_all(&m_rep, false).clamp(0.0, 1.0) };
            let w_soft = m_rot * 0.85 + 0.15;
            Some(w_soft.clone() / w_soft.mean().clamp_min(1e-6).unsqueeze::<5>())
        };
        let target_t = swap(turned_target).autodiff();
        let w_norm_opt = mask_weight().map(|w| w.autodiff());
        let w_norm_sqrt_opt = w_norm_opt.as_ref().map(|w| w.clone().sqrt());
        let eval_pred = |pred: Tensor<5>| -> Tensor<1> {
            match &loss {
                Loss::Tomogram(_) if cfg.full => {
                    let err = apply_taper(pred - target_t.clone());
                    if let Some(w_norm) = &w_norm_opt {
                        (err.clone() * err * w_norm.clone()).sum() / (mm * n3) as f32
                    } else {
                        (err.clone() * err).sum() / (mm * n3) as f32
                    }
                }
                Loss::Tomogram(w) => {
                    let mut raw_err = pred - target_t.clone();
                    if cfg.project_target && !target_phys_masks.is_empty() {
                        // M1: Project residual onto binary rotated physical support `T` BEFORE spatial tapering `A`
                        // so `∂L/∂((1-T)Fy) == 0` and `∂L/∂((1-T)Fv) == 0` identically (zero teacher-refill sidelobe leak).
                        let t_mask = match ssdu_idx {
                            Some(_) => phys_keep_ad.clone().repeat_dim(0, mm),
                            None => Tensor::cat((0..mm).map(|j| target_phys_masks[picks_rot[j % m]].clone()).collect(), 0),
                        };
                        raw_err = wedge::spectral_cut(raw_err.reshape([mm, n, n, n]), &c_ad, &s_ad, &t_mask).reshape([mm, 1, n, n, n]);
                    }
                    let mut err = apply_taper(raw_err);
                    if let Some(w_sq) = &w_norm_sqrt_opt {
                        err = err * w_sq.clone();
                    }
                    wedge::spectral_error_charb(err, &c_ad, &s_ad, weights(w), cfg.spec_l1) / (mm as f32 * n3 as f32 * (1.0 + cfg.omega))
                }
                Loss::Slices(w) => wedge::spectral_error(apply_taper(pred - swap(turn_all(&x, false)).autodiff()), &c_ad, &s_ad, weights(w)) / (mm * n3) as f32,
                Loss::Projection(p) => p.energy(apply_taper(turn_all(&pred, true) - swap(x.clone()).autodiff())) / (mm * n * p.views * p.wd) as f32,
            }
        };
        let l = match v_first {
            Some(u1) => eval_pred(u1) * 0.25 + eval_pred(v) * 0.75,
            None => eval_pred(v),
        };
        pending.push(l.clone().inner());
        let scaled = scaler.scale(l);
        let applied_scale = scaler.applied_scale();
        prof_lap(prof_now, 4, &mut t_prof, &mut prof_acc);
        let grads = scaled.backward();
        prof_lap(prof_now, 5, &mut t_prof, &mut prof_acc);
        if let Some(d) = leaf.and_then(|z| z.grad(&grads)) {
            let d = if applied_scale != 1.0 { d / applied_scale } else { d };
            let read = |t: Tensor<1>| t.into_data().convert::<f32>().try_into_vec::<f32>().map_or(f32::NAN, |v| v[0]);
            let lacking = (keep_t.clone().neg() + 1.0).repeat_dim(0, mm);
            let (inside, all) = (read(wedge::spectral_error(d.clone(), &c, &s, lacking.clone())), read(wedge::spectral_error(d, &c, &s, lacking.ones_like())));
            wedge_share.push((step, inside / all.max(1e-30)));
        }
        let grads = GradientsParams::from_grads(grads, &net);
        let floor = cfg.lr_min_ratio.clamp(0.0, 1.0);
        let lr = cfg.lr * (floor + (1.0 - floor) * 0.5 * (1.0 + (std::f64::consts::PI * step as f64 / cfg.steps.max(1) as f64).cos()));
        net = scaler.step(&mut opt, lr, net, grads);
        prof_lap(prof_now, 6, &mut t_prof, &mut prof_acc);
        if let Some(ema) = ema_net.as_mut() {
            let is_last = step + 1 == cfg.steps;
            if step % 4 == 3 || is_last {
                let k = if is_last && step % 4 != 3 { (step % 4 + 1) as i32 } else { 4 };
                let eff_decay = cfg.ema.min(1.0 - 1.0 / ((step / 4 + 2) as f32));
                ema.ema_update(&net.valid(), eff_decay.powi(k));
            }
        }
        prof_lap(prof_now, 7, &mut t_prof, &mut prof_acc);
        if (step + 1) % settle_every == 0 || step + 1 == cfg.steps || step + 1 == warm {
            wedge::settle(&mut pending, &mut loss_avg, &mut seen);
            if !loss_avg.is_finite() {
                bail!("训练发散（第 {} 步损失不是有限值）", step + 1);
            }
            if step + 1 == warm {
                warm_s = started.elapsed().as_secs_f64();
            }
            if (step + 1) % 50 == 0 || step + 1 == cfg.steps {
                history.push((step + 1, loss_avg));
            }
            progress(step + 1, cfg.steps, loss_avg);
        }
        prof_lap(prof_now, 8, &mut t_prof, &mut prof_acc);
        if prof_now {
            prof_n += 1;
            if step + 1 == prof_end && prof_n > 0 {
                let tot: f64 = prof_acc.iter().sum::<f64>().max(1e-12);
                let names = ["crop", "refill", "turn_cut", "fwd", "loss", "bwd", "opt_step", "ema", "settle"];
                let parts: Vec<String> = names.iter().enumerate().map(|(i, nm)| {
                    format!("{nm}={:.2}ms({:.1}%)", 1e3 * prof_acc[i] / prof_n as f64, 100.0 * prof_acc[i] / tot)
                }).collect();
                eprintln!(
                    "step_profile[n={prof_n} total={:.2}ms/step]: {}",
                    1e3 * tot / prof_n as f64,
                    parts.join(" ")
                );
            }
        }
    }
    let final_net = match ema_net {
        Some(mut ema) => {
            // Refresh EMA BatchNorm running statistics over up to 40 training-distribution batches.
            if cfg.norm == NormKind::Batch && cfg.steps > 0 {
                let ema_ad = ema.to_device(&ad);
                for _ in 0..cfg.steps.min(40) {
                    let x = if let Some(cropper) = &cont_cropper {
                        let origs: Vec<[usize; 3]> = (0..m).map(|_| if cfg.stratified { cropper.sample_stratified(&mut rng) } else { cropper.sample(&mut rng) }).collect();
                        match &vol_stores {
                            Some(vs) => Tensor::cat((0..2).flat_map(|h| origs.iter().map(move |&o| vs[h].crop(o))).collect(), 0),
                            None => {
                                let vols = [a, b];
                                let flat: Vec<f32> = (0..2).flat_map(|h| origs.iter().flat_map(move |&o| vols[h].cube(o.map(|v| v as isize), [n; 3]))).collect();
                                Tensor::<5>::from_data(TensorData::new(flat, [mm, 1, n, n, n]), dev)
                            }
                        }
                    } else {
                        let bk = bank.as_ref().unwrap();
                        let idxs: Vec<usize> = (0..m).map(|_| rng.below(origins.len())).collect();
                        Tensor::cat((0..2).flat_map(|h| idxs.iter().map(move |&i| bk[h].cube(i))).collect(), 0)
                    };
                    // Match exact inference input distribution (no random rotation / no double missing-wedge cut).
                    let inp = if cfg.apply_mask {
                        wedge::spectral_cut(x.reshape([mm, n, n, n]), &c, &s, &keep_t).reshape([mm, 1, n, n, n])
                    } else {
                        x
                    };
                    let inp_r = inp.autodiff();
                    let mut u = ema_ad.forward(inp_r.clone());
                    if let Some(wdc) = &w_dc_ad {
                        for _ in 1..cfg.unroll {
                            u = unroll_step(&ema_ad, &inp_r, u, &c_ad, &s_ad, wdc);
                        }
                    }
                }
                ema = ema_ad.valid();
            }
            ema
        }
        None => net.valid(),
    };
    if let Some(alpha) = final_net.skip_alpha() {
        eprintln!("skip_auto: learned alpha = {alpha:.4}");
    }
    let seconds = started.elapsed().as_secs_f64();
    Ok(Fit {
        net: final_net,
        loss: loss_avg,
        history,
        seconds,
        step_s: (seconds - warm_s) / (cfg.steps - warm).max(1) as f64,
        view_weights,
        wedge_share,
        specimen_mask: spec_mask.map(|v| v.v[..].to_vec()),
        dc_mask: dc_mask_vec,
        resolved_skip,
        resolved_ssdu_p: eff_ssdu_p,
    })
}

/// What `run` made, in the halves' units.
pub struct Output {
    pub fit: Fit,
    /// The network's result for the even and for the odd half.
    pub halves: [Vec<f32>; 2],
    /// Their mean: the filled volume.
    pub mean: Vec<f32>,
    /// Per-level pyramid timing & handoff records (empty for single-scale runs).
    pub pyramid_stages: Vec<PyramidStage>,
}

/// Trains on `(even, odd)` at `dims`, then applies the trained network to
/// `(target_even, target_odd)` at `target_dims` (which may be a single target
/// tomogram from a multi-tomogram cohort or a completely unseen zero-shot test
/// tomogram).
pub fn run_with_target(
    dev: &Device,
    even: &[f32],
    odd: &[f32],
    dims: [usize; 3],
    target_even: &[f32],
    target_odd: &[f32],
    target_dims: [usize; 3],
    tilts: &[f32],
    cfg: &Config,
    progress: impl FnMut(usize, usize, f32),
) -> Result<Output> {
    let len = dims[0] * dims[1] * dims[2];
    if even.len() != len || odd.len() != len {
        bail!("体数据大小和尺寸不符");
    }
    let tlen = target_dims[0] * target_dims[1] * target_dims[2];
    if target_even.len() != tlen || target_odd.len() != tlen {
        bail!("目标体数据大小和尺寸不符");
    }
    let (lo, hi) = tilts.iter().fold((f32::MAX, f32::MIN), |(l, h), &t| (l.min(t), h.max(t)));
    let ((m0, s0), (m1, s1)) = (wedge::stats(even), wedge::stats(odd));
    let (mean, std) = (0.5 * (m0 + m1), 0.5 * (s0 + s1));
    let norm_vol = |v: &[f32], d: [usize; 3], mu: f32, sd: f32| Vol {
        n: d,
        v: v.par_iter().map(|&x| if x.is_finite() { (x - mu) / sd } else { 0.0 }).collect(),
    };
    let (mut a, mut b) = (norm_vol(even, dims, mean, std), norm_vol(odd, dims, mean, std));
    if cfg.precut && cfg.known_low <= 0.0 {
        wedge::cut_wedge(&mut a.v, dims, tilts);
        wedge::cut_wedge(&mut b.v, dims, tilts);
    }
    let g = Geometry { beam: 2, tilt: 1, max_tilt: hi, min_tilt: Some(lo) };
    let fit = train(dev, &a, &b, &g, tilts, cfg, progress)?;

    let ((tm0, ts0), (tm1, ts1)) = (wedge::stats(target_even), wedge::stats(target_odd));
    let (tmean, tstd) = (0.5 * (tm0 + tm1), 0.5 * (ts0 + ts1));
    let (mut ta, mut tb) = (norm_vol(target_even, target_dims, tmean, tstd), norm_vol(target_odd, target_dims, tmean, tstd));
    if cfg.precut && cfg.known_low <= 0.0 {
        wedge::cut_wedge(&mut ta.v, target_dims, tilts);
        wedge::cut_wedge(&mut tb.v, target_dims, tilts);
    }
    let keep_apply = cfg.apply_mask.then(|| build_keep_mask(cfg.cube, &g, tilts, cfg.mask, cfg.known_low));
    let mut flips: Vec<[bool; 3]> = vec![[false, false, false]];
    if cfg.tta >= 4 {
        // Universal Friedel-invariant flips: exact for both symmetric and asymmetric tilt ranges.
        flips.extend([[false, true, false], [true, false, true], [true, true, true]]);
        if cfg.tta >= 8 && (lo + hi).abs() < 1.0 {
            flips.extend([[true, false, false], [true, true, false], [false, false, true], [false, true, true]]);
        }
    }
    let apply_one = |v: &Vol| -> Result<Vec<f32>> {
        if let Some(dc) = &fit.dc_mask {
            Ok(apply_cubic_unroll(dev, &fit.net, v, cfg.cube, keep_apply.as_deref(), dc, cfg.unroll, target_dims))
        } else if let Some(keep) = &keep_apply {
            Ok(apply_cubic_masked(dev, &fit.net, v, cfg.cube, keep, target_dims))
        } else {
            wedge::apply(dev, &fit.net, v, [0; 3], target_dims, &mut |_, _| Ok(()))
        }
    };
    let apply = |v: &Vol| -> Result<Vec<f32>> {
        if fit.dc_mask.is_none() && keep_apply.is_none() {
            let mut buf = wedge::apply_buf_tta(&[dev.clone()], &fit.net, v, [0; 3], target_dims, cfg.tta, tilts, &mut |_, _| Ok(()))?;
            buf.par_iter_mut().for_each(|x| *x = *x * tstd + tmean);
            return Ok(buf.into_vec());
        }
        let mut acc = vec![0.0f32; tlen];
        for &fl in &flips {
            let raw = if fl == [false; 3] {
                apply_one(v)?
            } else {
                let fv = v.flip_axes(fl);
                let out = apply_one(&fv)?;
                wedge::flip_vec(&out, target_dims, fl)
            };
            acc.par_iter_mut().zip(&raw).for_each(|(a, &r)| *a += r);
        }
        let inv = 1.0 / flips.len() as f32;
        Ok(acc.into_par_iter().map(|x| (x * inv) * tstd + tmean).collect())
    };
    let mut halves = [apply(&ta)?, apply(&tb)?];
    if cfg.self_wiener {
        let fsc = wedge::measure_cross_half_fsc(&halves[0], &halves[1], target_dims);
        if !fsc.is_empty() {
            halves = [
                wedge::apply_self_wiener_vec(&halves[0], target_dims, &fsc),
                wedge::apply_self_wiener_vec(&halves[1], target_dims, &fsc),
            ];
        }
    }
    let mean = halves[0].par_iter().zip(&halves[1]).map(|(x, y)| 0.5 * (x + y)).collect();
    Ok(Output { fit, halves, mean, pyramid_stages: vec![] })
}

fn build_low_ball_3d(m: usize, known_low: f32) -> Vec<f32> {
    let sf = |i: usize| (if i <= m / 2 { i as f32 } else { i as f32 - m as f32 }) / m as f32;
    let r2_lim = known_low * known_low;
    let mut ball = vec![0.0f32; m * m * m];
    for z in 0..m {
        let fz = sf(z);
        for y in 0..m {
            let fy = sf(y);
            let row = (z * m + y) * m;
            for x in 0..m {
                let fx = sf(x);
                if fx * fx + fy * fy + fz * fz < r2_lim {
                    ball[row + x] = 1.0;
                }
            }
        }
    }
    ball
}

fn pyramid_analysis_fft_size(coarse_cube: usize, small: [usize; 3]) -> usize {
    let min_dim = small[0].min(small[1]).min(small[2]);
    let target = coarse_cube.min(min_dim).min(64);
    let mut p = 1usize;
    while p * 2 <= target {
        p *= 2;
    }
    p.max(16)
}

fn select_adaptive_fcut(nc: usize, cross: &[f64], pa: &[f64], pb: &[f64], f_ceil: f32) -> (f32, Vec<(f32, f32)>) {
    let max_r = cross.len().min(nc / 2 + 1);
    let mut f_cut = 0.0f32;
    let mut curve = Vec::new();
    for r in 2..max_r {
        let f_fine = (r as f32 / nc as f32) * 0.5;
        if f_fine > f_ceil + 1e-6 {
            break;
        }
        let den = (pa[r] * pb[r]).sqrt();
        let fsc = if den > 1e-12 { (cross[r] / den) as f32 } else { 0.0 };
        curve.push((f_fine, fsc));
        if fsc >= 0.45 && f_fine >= 0.06 {
            f_cut = f_fine;
        } else if f_fine >= 0.08 && fsc < 0.40 {
            break;
        }
    }
    (f_cut.min(f_ceil), curve)
}

/// Trains on the even/odd half tomograms (X fastest, then Y, then Z; beam
/// along Z, tilt axis along Y; `tilts` = the tilt angles used, degrees) and
/// applies the network to both. No low-frequency restore, no deconvolution:
/// the network's own result.
pub fn run(dev: &Device, even: &[f32], odd: &[f32], dims: [usize; 3], tilts: &[f32], cfg: &Config, progress: impl FnMut(usize, usize, f32)) -> Result<Output> {
    run_with_target(dev, even, odd, dims, even, odd, dims, tilts, cfg, progress)
}

fn build_keep_mask(n: usize, g: &Geometry, tilts: &[f32], kind: MaskKind, known_low: f32) -> Vec<f32> {
    let mut keep = match kind {
        MaskKind::Tilts => wedge::tilt_mask(n, g, tilts),
        MaskKind::Envelope => g.mask(n),
        MaskKind::Sphere => wedge::sphere_mask(n, g),
    };
    if known_low > 0.0 {
        let f = |i: usize| (if i <= n / 2 { i as f32 } else { i as f32 - n as f32 }) / n as f32;
        for (i, k) in keep.iter_mut().enumerate() {
            let r = (f(i % n).powi(2) + f((i / n) % n).powi(2) + f(i / (n * n)).powi(2)).sqrt();
            if r < known_low {
                *k = 1.0;
            }
        }
    }
    keep
}

/// Applies `net` on exact `cube³` tiles after cutting each tile's Fourier
/// spectrum with `keep` on the device (matching IsoNet2's `predict_map` with
/// `apply_mw_x1 = True`), linearly blending overlapping tile interiors.
fn apply_cubic_masked(dev: &Device, net: &Net, vol: &Vol, cube: usize, keep: &[f32], dims: [usize; 3]) -> Vec<f32> {
    let (c, s) = wedge::dft(cube, dev);
    let keep_t = Tensor::<4>::from_data(TensorData::new(keep.to_vec(), [1, cube, cube, cube]), dev);
    let net = net.clone().to_device(dev);
    // Keep inner ~2/3 of each cube (matching IsoNet2 padding_factor=1.5),
    // with a linear blend ramp across neighboring tiles.
    let margin = (cube / 6).max(4);
    let blend = (margin / 2).clamp(2, 8);
    let step = cube.saturating_sub(2 * margin).max(1);
    let pad = margin - blend;
    let starts: [Vec<usize>; 3] = std::array::from_fn(|a| (0..dims[a]).step_by(step).collect());
    let len = dims[0] * dims[1] * dims[2];
    let cube3 = cube * cube * cube;
    let (mut acc, mut wsum) = (vec![0f32; len], vec![0f32; len]);
    let mut tiles: Vec<([usize; 3], [usize; 3], [usize; 3], [isize; 3])> = Vec::new();
    for &z0 in &starts[2] {
        for &y0 in &starts[1] {
            for &x0 in &starts[0] {
                let o = [x0, y0, z0];
                let lo: [usize; 3] = std::array::from_fn(|a| o[a].saturating_sub(blend));
                let hi: [usize; 3] = std::array::from_fn(|a| (o[a] + step + blend).min(dims[a]));
                let corner: [isize; 3] = std::array::from_fn(|a| lo[a] as isize - pad as isize);
                tiles.push((o, lo, hi, corner));
            }
        }
    }
    let batch_sz = if cube >= 96 { 2 } else { 4 };
    for chunk in tiles.chunks(batch_sz) {
        let b = chunk.len();
        let mut flat = Vec::with_capacity(b * cube3);
        for &(_, _, _, corner) in chunk {
            flat.extend_from_slice(&vol.cube(corner, [cube; 3]));
        }
        let x = Tensor::<4>::from_data(TensorData::new(flat, [b, cube, cube, cube]), dev);
        let x = wedge::spectral_cut(x, &c, &s, &keep_t).reshape([b, 1, cube, cube, cube]);
        let r_all = net.forward(x).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        for (bi, &(o, lo, hi, _)) in chunk.iter().enumerate() {
            let r = &r_all[bi * cube3..(bi + 1) * cube3];
            let ramp = |a: usize, i: usize| -> f32 {
                let rise = if o[a] == 0 { 1.0 } else { ((i + 1) as f32 / (2 * blend + 1) as f32).min(1.0) };
                let left = hi[a] - lo[a] - 1 - i;
                let fall = if hi[a] == dims[a] { 1.0 } else { ((left + 1) as f32 / (2 * blend + 1) as f32).min(1.0) };
                rise.min(fall)
            };
            for z in 0..hi[2] - lo[2] {
                let wz = ramp(2, z);
                for y in 0..hi[1] - lo[1] {
                    let wzy = wz * ramp(1, y);
                    let src = ((z + pad) * cube + y + pad) * cube + pad;
                    let dst = ((lo[2] + z) * dims[1] + lo[1] + y) * dims[0] + lo[0];
                    for x in 0..hi[0] - lo[0] {
                        let w = wzy * ramp(0, x);
                        acc[dst + x] += w * r[src + x];
                        wsum[dst + x] += w;
                    }
                }
            }
        }
    }
    acc.par_iter_mut().zip(&wsum).for_each(|(a, &w)| *a /= w.max(1e-12));
    acc
}

/// One physics data-consistency refinement step:
/// `z = u + IFFT(W_dc * FFT(inp - u))`, followed by affine scale matching
/// `(mean, std)` of `z` to `inp` (stop-gradient) so shared BatchNorm statistics
/// stay calibrated across iterations even at ultra-low SNR, then `net(z_in)`
/// mapped back to `z`'s exact physical amplitude.
fn unroll_step(net: &Net, inp: &Tensor<5>, u: Tensor<5>, c: &Tensor<2>, s: &Tensor<2>, w_dc: &Tensor<4>) -> Tensor<5> {
    let [b, _, n, _, _] = inp.dims();
    let n3 = n * n * n;
    let diff = (inp.clone() - u.clone()).reshape([b, n, n, n]);
    let z = u + wedge::spectral_cut(diff, c, s, w_dc).reshape([b, 1, n, n, n]);
    let stats = |t: &Tensor<5>| -> (Tensor<5>, Tensor<5>) {
        let flat = t.clone().detach().reshape([b, n3]);
        let mean = flat.clone().mean_dim(1);
        let d = flat - mean.clone();
        let std = (d.clone() * d).mean_dim(1).clamp_min(1e-12).sqrt();
        (mean.reshape([b, 1, 1, 1, 1]), std.reshape([b, 1, 1, 1, 1]))
    };
    let (m_in, s_in) = stats(inp);
    let (m_z, s_z) = stats(&z);
    let scale = (s_z / s_in.clamp_min(1e-4)).clamp(1e-2, 4.0);
    let z_in = (z - m_z.clone()) / scale.clone() + m_in.clone();
    (net.forward(z_in) - m_in) * scale + m_z
}

/// Applies `net` with `unroll >= 2` physics data-consistency iterations per
/// `cube³` tile: `u_{k+1} = net(u_k + IFFT(W_dc * FFT(x - u_k)))`,
/// matching the exact training-time Fourier data-consistency anchor.
#[allow(clippy::too_many_arguments)]
fn apply_cubic_unroll(dev: &Device, net: &Net, vol: &Vol, cube: usize, keep: Option<&[f32]>, w_dc: &[f32], unroll: usize, dims: [usize; 3]) -> Vec<f32> {
    let (c, s) = wedge::dft(cube, dev);
    let keep_t = keep.map(|k| Tensor::<4>::from_data(TensorData::new(k.to_vec(), [1, cube, cube, cube]), dev));
    let w_dc_t = Tensor::<4>::from_data(TensorData::new(w_dc.to_vec(), [1, cube, cube, cube]), dev);
    let net = net.clone().to_device(dev);
    let margin = (cube / 6).max(4);
    let blend = (margin / 2).clamp(2, 8);
    let step = cube.saturating_sub(2 * margin).max(1);
    let pad = margin - blend;
    let starts: [Vec<usize>; 3] = std::array::from_fn(|a| (0..dims[a]).step_by(step).collect());
    let len = dims[0] * dims[1] * dims[2];
    let cube3 = cube * cube * cube;
    let (mut acc, mut wsum) = (vec![0f32; len], vec![0f32; len]);
    let mut tiles: Vec<([usize; 3], [usize; 3], [usize; 3], [isize; 3])> = Vec::new();
    for &z0 in &starts[2] {
        for &y0 in &starts[1] {
            for &x0 in &starts[0] {
                let o = [x0, y0, z0];
                let lo: [usize; 3] = std::array::from_fn(|a| o[a].saturating_sub(blend));
                let hi: [usize; 3] = std::array::from_fn(|a| (o[a] + step + blend).min(dims[a]));
                let corner: [isize; 3] = std::array::from_fn(|a| lo[a] as isize - pad as isize);
                tiles.push((o, lo, hi, corner));
            }
        }
    }
    let batch_sz = if cube >= 96 { 2 } else { 4 };
    for chunk in tiles.chunks(batch_sz) {
        let b = chunk.len();
        let mut flat = Vec::with_capacity(b * cube3);
        for &(_, _, _, corner) in chunk {
            flat.extend_from_slice(&vol.cube(corner, [cube; 3]));
        }
        let x4 = Tensor::<4>::from_data(TensorData::new(flat, [b, cube, cube, cube]), dev);
        let inp = match &keep_t {
            Some(kt) => wedge::spectral_cut(x4, &c, &s, kt).reshape([b, 1, cube, cube, cube]),
            None => x4.reshape([b, 1, cube, cube, cube]),
        };
        let mut u = net.forward(inp.clone());
        for _ in 1..unroll {
            u = unroll_step(&net, &inp, u, &c, &s, &w_dc_t);
        }
        let r_all = u.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        for (bi, &(o, lo, hi, _)) in chunk.iter().enumerate() {
            let r = &r_all[bi * cube3..(bi + 1) * cube3];
            let ramp = |a: usize, i: usize| -> f32 {
                let rise = if o[a] == 0 { 1.0 } else { ((i + 1) as f32 / (2 * blend + 1) as f32).min(1.0) };
                let left = hi[a] - lo[a] - 1 - i;
                let fall = if hi[a] == dims[a] { 1.0 } else { ((left + 1) as f32 / (2 * blend + 1) as f32).min(1.0) };
                rise.min(fall)
            };
            for z in 0..hi[2] - lo[2] {
                let wz = ramp(2, z);
                for y in 0..hi[1] - lo[1] {
                    let wzy = wz * ramp(1, y);
                    let src = ((z + pad) * cube + y + pad) * cube + pad;
                    let dst = ((lo[2] + z) * dims[1] + lo[1] + y) * dims[0] + lo[0];
                    for x in 0..hi[0] - lo[0] {
                        let w = wzy * ramp(0, x);
                        acc[dst + x] += w * r[src + x];
                        wsum[dst + x] += w;
                    }
                }
            }
        }
    }
    acc.par_iter_mut().zip(&wsum).for_each(|(a, &w)| *a /= w.max(1e-12));
    acc
}

/// Two scales: the halves binned by 2 are corrected first (network cube
/// `coarse_cube`), that result brought back to this grid fills the lowest
/// frequencies of each half's missing wedge (`wedge::fill_wedge_low`, below
/// `known` cycles per voxel here), and the halves so filled are corrected
/// with those frequencies counted as measured (`Config::known_low`).
/// Returns the coarse result on this grid too, to score it alone.
/// Two-scale convenience wrapper (`bin2 -> bin1`) around [`run_pyramid_levels`].
pub fn run_pyramid(dev: &Device, even: &[f32], odd: &[f32], dims: [usize; 3], tilts: &[f32], cfg: &Config, coarse_cube: usize, known: f32, mut progress: impl FnMut(usize, usize, f32)) -> Result<([Vec<f32>; 2], Output)> {
    run_pyramid_levels(dev, even, odd, dims, tilts, cfg, coarse_cube, known, 2, cfg.steps, &mut progress)
}

/// Recursive `depth`-level Auto-Pyramid (`depth=2`: `bin2->bin1`; `depth=3`: `bin4->bin2->bin1`).
/// Each coarse level restores global missing-wedge frequencies, measures its objective
/// cross-half missing-wedge `C_ref` cutoff `f_cut`, and injects ONLY missing-wedge frequencies
/// below `f_cut` into the next finer level via smooth Gaussian `fill_wedge_low`, while keeping
/// `phys_keep` provenance strictly separated (`pyramid_v2`).
pub fn run_pyramid_levels(
    dev: &Device,
    even: &[f32],
    odd: &[f32],
    dims: [usize; 3],
    tilts: &[f32],
    cfg: &Config,
    coarse_cube: usize,
    known: f32,
    depth: usize,
    coarse_steps: usize,
    progress: &mut dyn FnMut(usize, usize, f32),
) -> Result<([Vec<f32>; 2], Output)> {
    let depth = depth.max(2);
    let [w, h, d] = dims;
    let small = [w / 2, h / 2, d / 2];
    if small.iter().any(|&k| k < coarse_cube) {
        bail!("binned volume {small:?} smaller than the coarse cube {coarse_cube}");
    }
    let bin = |v: &[f32]| -> Vec<f32> {
        (0..small[0] * small[1] * small[2])
            .into_par_iter()
            .map(|i| {
                let (x, y, z) = (2 * (i % small[0]), 2 * ((i / small[0]) % small[1]), 2 * (i / (small[0] * small[1])));
                let mut s = 0f32;
                for dz in 0..2 {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            s += v[((z + dz) * h + y + dy) * w + x + dx];
                        }
                    }
                }
                s / 8.0
            })
            .collect()
    };
    let ev_s = bin(even);
    let od_s = bin(odd);
    let c_steps = if coarse_steps > 0 { coarse_steps } else { cfg.steps };
    let coarse_cfg = Config { cube: coarse_cube, steps: c_steps, known_low: 0.0, ..cfg.clone() };
    let t_coarse = std::time::Instant::now();
    let mut stages: Vec<PyramidStage> = Vec::new();
    let coarse = if depth > 2 && small.iter().all(|&k| k / 2 >= coarse_cube) {
        eprintln!("pyramid[depth={depth} dims={dims:?}]: recursing into depth={} dims={small:?}", depth - 1);
        let (_, sub_out) = run_pyramid_levels(dev, &ev_s, &od_s, small, tilts, &coarse_cfg, coarse_cube, known, depth - 1, c_steps, progress)?;
        stages.extend(sub_out.pyramid_stages.clone());
        sub_out
    } else {
        if depth > 2 {
            eprintln!("pyramid[depth={depth} dims={dims:?}]: small/2 < coarse_cube ({coarse_cube}), terminating recursion at {small:?}");
        }
        let out = run(dev, &ev_s, &od_s, small, tilts, &coarse_cfg, |a, b, l| progress(a, b, l))?;
        stages.push(PyramidStage {
            depth: 1,
            dims: small,
            cube: coarse_cube,
            steps: c_steps,
            train_s: out.fit.seconds,
            step_s: out.fit.step_s,
            f_cut_in: 0.0,
            f_cut_out: 0.0,
            resolved_skip: out.fit.resolved_skip,
        });
        out
    };
    let coarse_wall_s = t_coarse.elapsed().as_secs_f64();
    // In Pyramid v2, measure coarse missing-wedge cross-half FSC on specimen-rich cubes to pick an objective cutoff `f_cut` (able to abstain at 0.0!).
    let eff_known = if cfg.pyramid_v2 {
        let nc = pyramid_analysis_fft_size(coarse_cube, small);
        let fft = crate::fft::Fft::new(nc);
        let win1 = crate::fft::hann(nc);
        let nc3 = nc * nc * nc;
        let win3: Vec<f32> = (0..nc3).map(|i| win1[i % nc] * win1[(i / nc) % nc] * win1[i / (nc * nc)]).collect();
        let (lo, hi) = tilts.iter().fold((f32::MAX, f32::MIN), |(l, h), &t| (l.min(t), h.max(t)));
        let gc = Geometry { beam: 2, tilt: 1, max_tilt: hi, min_tilt: Some(lo) };
        let keep_c = gc.mask(nc);
        let max_r = nc / 2 + 1;
        let sf = |i: usize| if i <= nc / 2 { i as f32 } else { i as f32 - nc as f32 };
        let (mut cross, mut pa, mut pb) = (vec![0.0f64; max_r], vec![0.0f64; max_r], vec![0.0f64; max_r]);
        let mut pts: Vec<([usize; 3], f64)> = Vec::new();
        let st = (nc / 2).max(16);
        for z in (0..small[2].saturating_sub(nc) + 1).step_by(st) {
            for y in (0..small[1].saturating_sub(nc) + 1).step_by(st) {
                for x in (0..small[0].saturating_sub(nc) + 1).step_by(st) {
                    let (mut s1, mut s2, mut cnt) = (0.0f64, 0.0f64, 0usize);
                    for dz in (0..nc).step_by(4) {
                        for dy in (0..nc).step_by(4) {
                            let row = ((z + dz) * small[1] + y + dy) * small[0] + x;
                            for dx in (0..nc).step_by(4) {
                                let v = 0.5 * (coarse.halves[0][row + dx] + coarse.halves[1][row + dx]) as f64;
                                if v.is_finite() {
                                    s1 += v;
                                    s2 += v * v;
                                    cnt += 1;
                                }
                            }
                        }
                    }
                    let var = if cnt > 1 { (s2 / cnt as f64 - (s1 / cnt as f64).powi(2)).max(0.0) } else { 0.0 };
                    pts.push(([x, y, z], var));
                }
            }
        }
        pts.sort_by(|a, b| b.1.total_cmp(&a.1));
        for &([ox, oy, oz], _) in pts.iter().take(24) {
            let run_c = |src: &[f32]| -> (Vec<f32>, Vec<f32>) {
                let mut re = vec![0.0f32; nc3];
                for z in 0..nc {
                    for y in 0..nc {
                        let s0 = ((oz + z) * small[1] + (oy + y)) * small[0] + ox;
                        let d0 = (z * nc + y) * nc;
                        for x in 0..nc {
                            re[d0 + x] = src[s0 + x];
                        }
                    }
                }
                let mean = re.iter().sum::<f32>() / nc3 as f32;
                for (v, &w) in re.iter_mut().zip(&win3) {
                    *v = (*v - mean) * w;
                }
                let mut im = vec![0.0f32; nc3];
                wedge::fft3(&fft, nc, &mut re, &mut im, false);
                (re, im)
            };
            let (ra, ia) = run_c(&coarse.halves[0]);
            let (rb, ib) = run_c(&coarse.halves[1]);
            for i in 0..nc3 {
                if keep_c[i] > 0.5 {
                    continue;
                }
                let r = (sf(i % nc).powi(2) + sf((i / nc) % nc).powi(2) + sf(i / (nc * nc)).powi(2)).sqrt().round() as usize;
                if r < max_r {
                    let (ar, ai, br, bi) = (ra[i] as f64, ia[i] as f64, rb[i] as f64, ib[i] as f64);
                    cross[r] += ar * br + ai * bi;
                    pa[r] += ar * ar + ai * ai;
                    pb[r] += br * br + bi * bi;
                }
            }
        }
        let (f_cut, curve) = select_adaptive_fcut(nc, &cross, &pa, &pb, 0.125);
        let curve_s: Vec<String> = curve.iter().map(|(f, c)| format!("{f:.3}:{c:.2}")).collect();
        eprintln!(
            "pyramid_v2[depth={depth} dims={dims:?}]: nc={nc} coarse_steps={c_steps} coarse_wall={coarse_wall_s:.1}s adaptive f_cut={f_cut:.3} shells=[{}]",
            curve_s.join(", ")
        );
        f_cut
    } else {
        known
    };
    if let Some(last) = stages.last_mut() {
        last.f_cut_out = eff_known;
    }
    // Back to this grid, trilinear.
    let up = |v: &[f32]| -> Vec<f32> {
        let at = |x: usize, y: usize, z: usize| v[(z.min(small[2] - 1) * small[1] + y.min(small[1] - 1)) * small[0] + x.min(small[0] - 1)];
        (0..w * h * d)
            .into_par_iter()
            .map(|i| {
                let p = [i % w, (i / w) % h, i / (w * h)].map(|c| ((c as f32 + 0.5) / 2.0 - 0.5).max(0.0));
                let f = p.map(|c| c.floor());
                let t = [p[0] - f[0], p[1] - f[1], p[2] - f[2]];
                let [x, y, z] = f.map(|c| c as usize);
                let mut s = 0f32;
                for corner in 0..8 {
                    let (a, b, c) = (corner & 1, (corner >> 1) & 1, (corner >> 2) & 1);
                    let wgt = (if a == 1 { t[0] } else { 1.0 - t[0] }) * (if b == 1 { t[1] } else { 1.0 - t[1] }) * (if c == 1 { t[2] } else { 1.0 - t[2] });
                    s += wgt * at(x + a, y + b, z + c);
                }
                s
            })
            .collect()
    };
    let prior = [up(&coarse.halves[0]), up(&coarse.halves[1])];
    let filled: Vec<Vec<f32>> = if eff_known > 0.0 {
        [(even, &prior[0]), (odd, &prior[1])]
            .into_iter()
            .map(|(v, c)| wedge::fill_wedge_low(v.to_vec(), c, dims, tilts, eff_known))
            .collect()
    } else {
        eprintln!("pyramid_v2[depth={depth} dims={dims:?}]: f_cut=0.000 -> abstaining from coarse injection");
        vec![even.to_vec(), odd.to_vec()]
    };
    let fine_cfg = Config { known_low: eff_known, ..cfg.clone() };
    let mut fine = run(dev, &filled[0], &filled[1], dims, tilts, &fine_cfg, |a, b, l| progress(a, b, l))?;
    stages.push(PyramidStage {
        depth,
        dims,
        cube: cfg.cube,
        steps: cfg.steps,
        train_s: fine.fit.seconds,
        step_s: fine.fit.step_s,
        f_cut_in: eff_known,
        f_cut_out: 0.0,
        resolved_skip: fine.fit.resolved_skip,
    });
    fine.pyramid_stages = stages;
    Ok((prior, fine))
}

/// The check by place (`wedge::trust_map`) of a trained network on the
/// half tomograms, in boxes of side `side`, and per class of
/// `phantom_shapes` the mean over boxes weighted by how many of the class's
/// voxels each holds (NaN for a class in no box): does the map score the
/// objects the filling gets wrong (sheets, rods made round) lower?
pub fn map_by_class(dev: &Device, net: &Net, even: &[f32], odd: &[f32], dims: [usize; 3], tilts: &[f32], side: usize, classes: &[Class]) -> Result<Option<(wedge::TrustMap, Vec<(&'static str, f64)>)>> {
    let ((m0, s0), (m1, s1)) = (wedge::stats(even), wedge::stats(odd));
    let (mean, std) = (0.5 * (m0 + m1), 0.5 * (s0 + s1));
    let vol = |v: &[f32]| Vol { n: dims, v: v.par_iter().map(|&x| if x.is_finite() { (x - mean) / std } else { 0.0 }).collect() };
    let (lo, hi) = tilts.iter().fold((f32::MAX, f32::MIN), |(l, h), &t| (l.min(t), h.max(t)));
    let g = Geometry { beam: 2, tilt: 1, max_tilt: hi, min_tilt: Some(lo) };
    let Some(map) = wedge::trust_map(dev, net, &vol(even), &vol(odd), &g, tilts, side, &[])? else { return Ok(None) };
    let side = map.side;
    let [bx, by, bz] = map.boxes;
    let per = classes.iter().map(|c| {
        let (mut sum, mut weight) = (0f64, 0f64);
        for k in 0..bx * by * bz {
            let (x0, y0, z0) = (map.offset[0] + (k % bx) * side, map.offset[1] + (k / bx % by) * side, map.offset[2] + k / (bx * by) * side);
            let count = (z0..z0 + side).flat_map(|z| (y0..y0 + side).flat_map(move |y| (x0..x0 + side).map(move |x| (z * dims[1] + y) * dims[0] + x))).filter(|&i| c.mask[i]).count() as f64;
            if count > 0.0 && map.corr[k].is_finite() {
                sum += count * map.corr[k] as f64;
                weight += count;
            }
        }
        (c.name, if weight > 0.0 { sum / weight } else { f64::NAN })
    }).collect();
    Ok(Some((map, per)))
}

// ---- Measures ----

/// Bands (cycles/voxel) of `wedge_power`.
pub const POWER_BANDS: [(f64, f64); 4] = [(0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.35)];

/// Mean power inside the missing wedge ÷ mean power where the series
/// measured, per band of `POWER_BANDS`: about 0 for a tomogram as
/// reconstructed, 1 for an isotropic one. From Hann-windowed cubes (side 64
/// where the volume allows) spread over the volume; components within two
/// steps of the tilt axis, where the angle means little, are left out.
/// High values alone prove nothing (noise in the wedge counts too).
pub fn wedge_power(vol: &[f32], dims: [usize; 3], g: &Geometry) -> Vec<f64> {
    let least = dims.iter().copied().min().unwrap_or(0);
    if least < 16 {
        return vec![f64::NAN; POWER_BANDS.len()];
    }
    let side = (1usize << least.ilog2()).min(64);
    let fft = crate::fft::Fft::new(side);
    let win = crate::fft::hann(side);
    let starts = |n: usize| -> Vec<usize> {
        let k = (n / side).clamp(1, 4);
        (0..k).map(|i| (n - side) * (2 * i + 1) / (2 * k)).collect()
    };
    let mut power = vec![0f64; side * side * side];
    for &z0 in &starts(dims[2]) {
        for &y0 in &starts(dims[1]) {
            for &x0 in &starts(dims[0]) {
                let mut re: Vec<f32> = (0..side * side * side).map(|i| vol[((z0 + i / (side * side)) * dims[1] + y0 + (i / side) % side) * dims[0] + x0 + i % side]).collect();
                let mean = re.iter().sum::<f32>() / re.len() as f32;
                for (i, v) in re.iter_mut().enumerate() {
                    *v = (*v - mean) * win[i % side] * win[(i / side) % side] * win[i / (side * side)];
                }
                let mut im = vec![0f32; re.len()];
                wedge::fft3(&fft, side, &mut re, &mut im, false);
                for ((p, r), i) in power.iter_mut().zip(&re).zip(&im) {
                    *p += (*r as f64).powi(2) + (*i as f64).powi(2);
                }
            }
        }
    }
    let mask = g.mask(side);
    let f = |i: usize| if i <= side / 2 { i as f64 } else { i as f64 - side as f64 };
    // Per band: (power, count) inside the wedge and where measured.
    let mut sums = [[0f64; 4]; POWER_BANDS.len()];
    for (i, &p) in power.iter().enumerate() {
        let k = [f(i % side), f((i / side) % side), f(i / (side * side))];
        if k[g.beam].hypot(k[g.across()]) < 2.0 {
            continue;
        }
        let r = (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt() / side as f64;
        if let Some(b) = POWER_BANDS.iter().position(|&(lo, hi)| (lo..hi).contains(&r)) {
            let at = if mask[i] == 0.0 { 0 } else { 2 };
            sums[b][at] += p;
            sums[b][at + 1] += 1.0;
        }
    }
    sums.iter().map(|s| (s[0] / s[1].max(1.0)) / (s[2] / s[3].max(1.0)).max(1e-30)).collect()
}

/// A result against the truth it should give (cubes of a power-of-two side).
#[derive(Clone, Copy, Debug, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Truth {
    pub overall_corr: f64,
    /// Correlation with the truth of the part inside the wedge.
    pub missing_corr: f64,
    /// Power inside the wedge ÷ the truth's there, the result scaled to
    /// the truth where measured.
    pub missing_power: f64,
    /// The part of that power that does not follow the truth:
    /// missing_power × (1 − missing_corr²). Noise and streaks.
    pub unrelated_power: f64,
}

/// A result and its truth, both less their means, split into what the
/// series measured and what lies inside the wedge.
struct Parts {
    v: Vec<f32>,
    t: Vec<f32>,
    /// The parts inside the wedge.
    vw: Vec<f32>,
    tw: Vec<f32>,
    /// Scales the result to the truth where measured.
    scale: f64,
    sp: Spectral,
}

fn dot(x: &[f32], y: &[f32]) -> f64 {
    x.iter().zip(y).map(|(&p, &q)| p as f64 * q as f64).sum()
}

fn corr(x: &[f32], y: &[f32]) -> f64 {
    dot(x, y) / (dot(x, x) * dot(y, y)).sqrt().max(1e-30)
}

fn centred(x: &[f32]) -> Vec<f32> {
    let m = x.iter().map(|&v| v as f64).sum::<f64>() / x.len().max(1) as f64;
    x.iter().map(|&v| v - m as f32).collect()
}

impl Parts {
    fn new(v: &[f32], truth: &[f32], n: usize, g: &Geometry) -> Parts {
        let sp = Spectral::new(n, g);
        let (v, t) = (centred(v), centred(truth));
        let (vm, tm) = (sp.cut(&v), sp.cut(&t));
        let wedge = |x: &[f32], measured: &[f32]| -> Vec<f32> { x.iter().zip(measured).map(|(a, b)| a - b).collect() };
        let (vw, tw) = (wedge(&v, &vm), wedge(&t, &tm));
        let scale = dot(&vm, &tm) / dot(&vm, &vm).max(1e-30);
        Parts { v, t, vw, tw, scale, sp }
    }
}

pub fn against_truth(v: &[f32], truth: &[f32], n: usize, g: &Geometry) -> Truth {
    let p = Parts::new(v, truth, n, g);
    let missing_corr = corr(&p.vw, &p.tw);
    let missing_power = p.scale * p.scale * dot(&p.vw, &p.vw) / dot(&p.tw, &p.tw).max(1e-30);
    Truth { overall_corr: corr(&p.v, &p.t), missing_corr, missing_power, unrelated_power: missing_power * (1.0 - missing_corr * missing_corr) }
}

/// One class of objects of `phantom_shapes` in a result.
#[derive(Clone, Debug, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ClassScore {
    pub name: &'static str,
    /// As `Truth`'s, over the voxels around the objects of the class only.
    pub missing_corr: f64,
    pub missing_power: f64,
    pub unrelated_power: f64,
    /// How much of what balls would put in the wedge is in the result
    /// there. The result's wedge part around the objects of the class is
    /// fitted (least squares) as α × the truth's + β × that of the same
    /// objects made balls of their volume (`Class::balls`); this is β.
    /// 0: nothing of the balls (the truth, and an empty wedge too); 1: the
    /// wedge holds what balls would. NaN for the class that is round.
    pub roundness: f64,
    /// The α of that fit: how much of the truth's own wedge part is there.
    pub fidelity: f64,
}

/// A result against each class of objects of `phantom_shapes`: a method
/// that makes sheets or rods rounder than they are shows a roundness above
/// the input's and power in the wedge there that does not follow the truth.
pub fn against_classes(v: &[f32], truth: &[f32], n: usize, g: &Geometry, classes: &[Class]) -> Vec<ClassScore> {
    let p = Parts::new(v, truth, n, g);
    classes
        .iter()
        .map(|c| {
            let pick = |x: &[f32]| -> Vec<f32> { x.iter().zip(&c.mask).filter(|m| *m.1).map(|m| *m.0).collect() };
            let (vw, tw) = (pick(&p.vw), pick(&p.tw));
            let missing_corr = corr(&vw, &tw);
            let missing_power = p.scale * p.scale * dot(&vw, &vw) / dot(&tw, &tw).max(1e-30);
            let (mut roundness, mut fidelity) = (f64::NAN, f64::NAN);
            if !c.balls.is_empty() {
                // The truth with this class's objects made balls.
                let whole = centred(&truth.iter().zip(&c.balls).map(|(t, d)| t + d).collect::<Vec<f32>>());
                let bw = pick(&whole.iter().zip(p.sp.cut(&whole)).map(|(a, b)| a - b).collect::<Vec<f32>>());
                let (tt, tb, bb) = (dot(&tw, &tw), dot(&tw, &bw), dot(&bw, &bw));
                let (vt, vb) = (p.scale * dot(&vw, &tw), p.scale * dot(&vw, &bw));
                let det = tt * bb - tb * tb;
                if det > 1e-6 * tt * bb {
                    (fidelity, roundness) = ((vt * bb - vb * tb) / det, (vb * tt - vt * tb) / det);
                }
            }
            ClassScore { name: c.name, missing_corr, missing_power, unrelated_power: missing_power * (1.0 - missing_corr * missing_corr), roundness, fidelity }
        })
        .collect()
}

// ---- A specimen with known truth ----

/// A specimen whose truth is known, as a tilt series would record it.
pub struct Phantom {
    /// Side of the cube.
    pub n: usize,
    /// [z][y][x].
    pub truth: Vec<f32>,
    pub angles: Vec<f64>,
    /// Views [view][y][x] from the even and from the odd frames: the same
    /// projections, each with its own noise.
    pub views: [Vec<f32>; 2],
    /// The projections without noise.
    pub clean: Vec<f32>,
    /// The classes of its objects (`phantom_shapes` only).
    pub classes: Vec<Class>,
}

/// Hollow shells and small ellipsoids of every orientation inside a ball
/// that every ray crosses whole (vacuum around it), projected with
/// `recon::forward` at −60°…+60° in 3° steps; each half's views get white
/// noise of `noise` × the projections' spread.
pub fn phantom(n: usize, seed: u64, noise: f32) -> Result<Phantom> {
    let mut rng = Rng(seed | 1);
    let mut unit = move || rng.below(1 << 20) as f32 / (1 << 20) as f32;
    let (mid, ball) = ((n as f32 - 1.0) / 2.0, 0.4 * n as f32);
    // A centre within the ball, `r` from its surface.
    let centre = |r: f32, unit: &mut dyn FnMut() -> f32| -> [f32; 3] {
        loop {
            let p: [f32; 3] = std::array::from_fn(|_| (2.0 * unit() - 1.0) * ball);
            if p.iter().map(|v| v * v).sum::<f32>().sqrt() + r <= ball {
                return p.map(|v| v + mid);
            }
        }
    };
    let shells: Vec<([f32; 3], f32, f32)> = (0..(n / 6).max(3))
        .map(|_| {
            let r = (0.06 + 0.12 * unit()) * n as f32;
            (centre(r, &mut unit), r, 0.6 + 0.4 * unit())
        })
        .collect();
    let blobs: Vec<([f32; 3], [f32; 3], f32)> = (0..n / 2)
        .map(|_| {
            let axes: [f32; 3] = std::array::from_fn(|_| 1.2 + 2.5 * unit());
            (centre(4.0, &mut unit), axes, if unit() < 0.7 { 0.8 } else { -0.5 })
        })
        .collect();
    let mut truth = vec![0f32; n * n * n];
    truth.par_iter_mut().enumerate().for_each(|(i, o)| {
        let p = [(i % n) as f32, ((i / n) % n) as f32, (i / (n * n)) as f32];
        for (c, r, a) in &shells {
            let d = (0..3).map(|k| (p[k] - c[k]).powi(2)).sum::<f32>().sqrt() - r;
            *o += a * (-d * d / (2.0 * 1.1 * 1.1)).exp();
        }
        for (c, ax, a) in &blobs {
            let d2: f32 = (0..3).map(|k| ((p[k] - c[k]) / ax[k]).powi(2)).sum();
            *o += a * (-0.5 * d2).exp();
        }
    });
    record(n, truth, seed, noise, vec![])
}

/// The tilt series of a specimen: see `phantom`.
fn record(n: usize, truth: Vec<f32>, seed: u64, noise: f32, classes: Vec<Class>) -> Result<Phantom> {
    let angles: Vec<f64> = (-20..=20).map(|i| i as f64 * 3.0).collect();
    let g = recon::Geometry::new(n, n, &angles, 0.0)?;
    let rows: Vec<Vec<f32>> = (0..n)
        .into_par_iter()
        .map(|y| {
            let slice: Vec<f32> = (0..n).flat_map(|z| truth[(z * n + y) * n..(z * n + y + 1) * n].iter().copied()).collect();
            recon::forward(&g, &slice)
        })
        .collect();
    let mut clean = vec![0f32; angles.len() * n * n];
    for (y, sino) in rows.iter().enumerate() {
        for v in 0..angles.len() {
            clean[(v * n + y) * n..(v * n + y + 1) * n].copy_from_slice(&sino[v * n..(v + 1) * n]);
        }
    }
    let sigma = noise * wedge::stats(&clean).1;
    let noisy = |seed: u64| -> Vec<f32> {
        let mut r = Rng(seed | 1);
        clean.iter().map(|v| v + sigma * r.gauss()).collect()
    };
    let views = [noisy(seed.wrapping_mul(0x9E37).wrapping_add(11)), noisy(seed.wrapping_mul(0x51ED).wrapping_add(23))];
    Ok(Phantom { n, truth, angles, views, clean, classes })
}

// ---- A specimen of shapes that must stay as they are ----

/// The classes of `phantom_shapes`, in the order of `Phantom::classes`.
pub const CLASSES: [&str; 4] = ["round", "sheets", "rods", "blobs"];

/// One class of objects of a specimen.
pub struct Class {
    pub name: &'static str,
    /// The voxels around the objects of the class; no voxel is in two.
    pub mask: Vec<bool>,
    /// What making the objects of the class balls of the same volume
    /// would add to the truth (every axis of a part becomes the geometric
    /// mean of its three, and the parts of an object gather at its centre).
    /// Empty for the round class.
    pub balls: Vec<f32>,
}

#[derive(Clone, Copy)]
enum Kind {
    /// A hollow shell of radius `size[0]`.
    Shell,
    /// exp(−q²/2), q = Σ (distance along axis k ÷ size[k])²: flat inside,
    /// a soft edge at the ellipsoid of those half axes.
    Solid,
}

struct Part {
    kind: Kind,
    /// From the centre of its object.
    at: [f32; 3],
    /// Unit vectors (x, y, z) of its three axes.
    axes: [[f32; 3]; 3],
    size: [f32; 3],
    amp: f32,
}

struct Object {
    class: usize,
    centre: [f32; 3],
    /// Nothing of it worth counting lies farther from the centre.
    bound: f32,
    parts: Vec<Part>,
}

/// Room left between the bounds of two objects (voxels).
fn gap(n: usize) -> f32 {
    2.0 * n as f32 / 64.0
}

/// The objects of `phantom_shapes`, none within `gap` of another.
fn shapes(n: usize, seed: u64) -> Vec<Object> {
    let mut rng = Rng(seed | 1);
    let mut unit = move || rng.below(1 << 20) as f32 / (1 << 20) as f32;
    let s = n as f32 / 64.0;
    // Nothing thinner than a voxel can be drawn.
    let thin = |v: f32| (v * s).max(1.0);
    let upright = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0f32]];
    // Every rod's long axis: in the XZ plane, 30° off the beam, which is
    // the way reconstruction smears a ball; a network that has learnt to
    // undo smears is tempted to shorten these.
    let (sin, cos) = 30f32.to_radians().sin_cos();
    let leaning = [[sin, 0.0, cos], [cos, 0.0, -sin], [0.0, 1.0, 0.0]];
    let mut wanted: Vec<(usize, f32, Vec<Part>)> = vec![];
    for _ in 0..3 {
        let r = (4.5 + 2.5 * unit()) * s;
        wanted.push((0, r + 2.5, vec![Part { kind: Kind::Shell, at: [0.0; 3], axes: upright, size: [r; 3], amp: 0.6 + 0.4 * unit() }]));
    }
    for _ in 0..3 {
        let r = thin(2.5 + 1.5 * unit());
        wanted.push((0, 1.3 * r, vec![Part { kind: Kind::Solid, at: [0.0; 3], axes: upright, size: [r; 3], amp: 0.6 + 0.4 * unit() }]));
    }
    // Sheets lie in the XY plane, their normal along the beam: nearly all
    // of what tells their thickness is inside the wedge.
    for _ in 0..3 {
        let r = (5.0 + 2.5 * unit()) * s;
        wanted.push((1, 1.3 * r, vec![Part { kind: Kind::Solid, at: [0.0; 3], axes: upright, size: [r, r * (0.7 + 0.3 * unit()), thin(1.3)], amp: 0.6 + 0.4 * unit() }]));
    }
    for _ in 0..4 {
        let l = (5.5 + 1.5 * unit()) * s;
        wanted.push((2, 1.3 * l, vec![Part { kind: Kind::Solid, at: [0.0; 3], axes: leaning, size: [l, thin(1.6), thin(1.6)], amp: 0.6 + 0.4 * unit() }]));
    }
    // Blobs: five lumps in a crooked row, no two blobs alike.
    for _ in 0..3 {
        let mut at = [0f32; 3];
        let mut parts: Vec<Part> = (0..5)
            .map(|_| {
                let step: [f32; 3] = std::array::from_fn(|_| 2.0 * unit() - 1.0);
                let len = step.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-3);
                let reach = (1.5 + 1.5 * unit()) * s;
                at = std::array::from_fn(|k| at[k] + step[k] / len * reach);
                Part { kind: Kind::Solid, at, axes: upright, size: std::array::from_fn(|_| thin(1.2 + 1.8 * unit())), amp: 0.5 + 0.5 * unit() }
            })
            .collect();
        let mid: [f32; 3] = std::array::from_fn(|k| parts.iter().map(|p| p.at[k]).sum::<f32>() / parts.len() as f32);
        for p in &mut parts {
            p.at = std::array::from_fn(|k| p.at[k] - mid[k]);
        }
        let bound = parts.iter().map(|p| p.at.iter().map(|v| v * v).sum::<f32>().sqrt() + 1.3 * p.size.iter().cloned().fold(0.0, f32::max)).fold(0.0, f32::max);
        wanted.push((3, bound, parts));
    }
    // The largest first, each where it is clear of those before it; one
    // that finds no room is left out.
    wanted.sort_by(|a, b| b.1.total_cmp(&a.1));
    let (mid, ball) = ((n as f32 - 1.0) / 2.0, 0.4 * n as f32);
    let mut placed: Vec<Object> = vec![];
    for (class, bound, parts) in wanted {
        for _ in 0..4000 {
            let p: [f32; 3] = std::array::from_fn(|_| (2.0 * unit() - 1.0) * ball);
            let centre = p.map(|v| v + mid);
            let clear = |o: &Object| (0..3).map(|k| (o.centre[k] - centre[k]).powi(2)).sum::<f32>().sqrt() >= o.bound + bound + gap(n);
            if p.iter().map(|v| v * v).sum::<f32>().sqrt() + bound <= ball && placed.iter().all(clear) {
                placed.push(Object { class, centre, bound, parts });
                break;
            }
        }
    }
    placed
}

/// The objects of `class` (of every class: None) as a volume [z][y][x],
/// `rho` of the way to balls of the same volume: every axis a of a part
/// becomes a^(1−ρ) × (the geometric mean of its three)^ρ, and the parts of
/// an object close in on its centre by 1−ρ.
fn render(objects: &[Object], n: usize, class: Option<usize>, rho: f32) -> Vec<f32> {
    // Per part: kind, centre, axes, sizes, amplitude, and how far it reaches.
    let parts: Vec<(Kind, [f32; 3], [[f32; 3]; 3], [f32; 3], f32, f32)> = objects
        .iter()
        .filter(|o| class.is_none_or(|c| c == o.class))
        .flat_map(|o| {
            o.parts.iter().map(move |p| {
                let mean = (p.size[0] * p.size[1] * p.size[2]).cbrt();
                let size = p.size.map(|a| a.powf(1.0 - rho) * mean.powf(rho));
                let centre: [f32; 3] = std::array::from_fn(|k| o.centre[k] + (1.0 - rho) * p.at[k]);
                let reach = match p.kind {
                    Kind::Shell => size[0] + 6.0,
                    Kind::Solid => 2.5 * size.iter().cloned().fold(0.0, f32::max),
                };
                (p.kind, centre, p.axes, size, p.amp, reach)
            })
        })
        .collect();
    let mut out = vec![0f32; n * n * n];
    out.par_iter_mut().enumerate().for_each(|(i, o)| {
        let p = [(i % n) as f32, ((i / n) % n) as f32, (i / (n * n)) as f32];
        for (kind, c, axes, size, amp, reach) in &parts {
            let d: [f32; 3] = std::array::from_fn(|k| p[k] - c[k]);
            let far = d.iter().map(|v| v * v).sum::<f32>().sqrt();
            if far > *reach {
                continue;
            }
            *o += amp
                * match kind {
                    Kind::Shell => (-(far - size[0]).powi(2) / (2.0 * 1.1 * 1.1)).exp(),
                    Kind::Solid => {
                        let q: f32 = (0..3).map(|k| ((d[0] * axes[k][0] + d[1] * axes[k][1] + d[2] * axes[k][2]) / size[k]).powi(2)).sum();
                        (-0.5 * q * q).exp()
                    }
                };
        }
    });
    out
}

/// A specimen that tells a method that fills the wedge from one that makes
/// things round, recorded as `phantom`'s. Besides objects that are round
/// (shells and balls, `CLASSES[0]`) it holds three kinds that are not and
/// must not become so: flat sheets in the XY plane (their normal along the
/// beam), rods that all lean the same way (30° off the beam in the XZ
/// plane), and a few blobs of five lumps each, no two alike. Score a result
/// with `against_classes`.
pub fn phantom_shapes(n: usize, seed: u64, noise: f32) -> Result<Phantom> {
    let objects = shapes(n, seed);
    let truth = render(&objects, n, None, 0.0);
    let classes = (0..CLASSES.len())
        .map(|class| {
            let own: Vec<&Object> = objects.iter().filter(|o| o.class == class).collect();
            let mask = (0..n * n * n)
                .into_par_iter()
                .map(|i| {
                    let p = [(i % n) as f32, ((i / n) % n) as f32, (i / (n * n)) as f32];
                    own.iter().any(|o| (0..3).map(|k| (p[k] - o.centre[k]).powi(2)).sum::<f32>().sqrt() <= o.bound + 0.5 * gap(n))
                })
                .collect();
            let balls = if class == 0 { vec![] } else { render(&objects, n, Some(class), 1.0).iter().zip(render(&objects, n, Some(class), 0.0)).map(|(b, t)| b - t).collect() };
            Class { name: CLASSES[class], mask, balls }
        })
        .collect();
    record(n, truth, seed, noise, classes)
}


/// Weighted back projection of the views `set` of a stack [view][y][x]
/// (thickness z, the tilt axis along Y): a volume [z][y][x].
pub fn wbp(views: &[f32], w: usize, h: usize, angles: &[f64], set: &[usize], z: usize) -> Result<Vec<f32>> {
    let data: Vec<f32> = set.iter().flat_map(|&v| views[v * w * h..(v + 1) * w * h].iter().copied()).collect();
    let a: Vec<f64> = set.iter().map(|&v| angles[v]).collect();
    let g = recon::Geometry::new(w, z, &a, 0.0)?;
    let p = recon::Params { thickness: z, ..Default::default() };
    let mut yzx = vec![0f32; h * z * w];
    recon::reconstruct(
        &recon::Views { data: &data, w, h, views: set.len() },
        &g,
        &p,
        &mut |y0, k, slab| {
            yzx[y0 * z * w..(y0 + k) * z * w].copy_from_slice(&slab);
            Ok(())
        },
        &|_, _| {},
    )?;
    let mut out = vec![0f32; yzx.len()];
    for y in 0..h {
        for k in 0..z {
            out[(k * h + y) * w..(k * h + y + 1) * w].copy_from_slice(&yzx[(y * z + k) * w..(y * z + k + 1) * w]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tomo::quality;

    fn read<const D: usize>(t: Tensor<D>) -> Vec<f32> {
        t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap()
    }

    #[test]
    fn projector_is_recons_forward_projection() {
        let (n, m) = (16, 2);
        let dev = Device::flex();
        let tilts: Vec<f32> = (-5..=5).map(|i| i as f32 * 12.0).collect();
        let p = Projector::new(n, &tilts, false, &dev).unwrap();
        assert_eq!((p.wd, p.views), (24, tilts.len()));
        let mut rng = Rng(3);
        let cubes: Vec<f32> = (0..m * n * n * n).map(|_| rng.gauss()).collect();
        let got = p.project(Tensor::<5>::from_data(TensorData::new(cubes.clone(), [m, 1, n, n, n]), &dev));
        assert_eq!(got.len(), 1);
        let got = read(got.into_iter().next().unwrap());
        let angles: Vec<f64> = tilts.iter().map(|&t| t as f64).collect();
        let g = recon::Geometry::new(p.wd, n, &angles, 0.0).unwrap();
        let pad = (p.wd - n) / 2;
        let mut worst = 0f32;
        for k in 0..m {
            for y in 0..n {
                let mut slice = vec![0f32; n * p.wd];
                for z in 0..n {
                    for x in 0..n {
                        slice[z * p.wd + pad + x] = cubes[((k * n + z) * n + y) * n + x];
                    }
                }
                let want = recon::forward(&g, &slice);
                let row = &got[(k * n + y) * want.len()..(k * n + y + 1) * want.len()];
                worst = row.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(worst, f32::max);
            }
        }
        assert!(worst < 1e-3, "{worst}");
        // The weighted projector scales each view's rays.
        let w: Vec<f32> = (0..tilts.len()).map(|i| 0.5 + i as f32).collect();
        let x = Tensor::<5>::from_data(TensorData::new(cubes, [m, 1, n, n, n]), &dev);
        let (plain, weighted) = (p.per_view(x.clone()), p.weighted(&w).per_view(x));
        for ((a, b), w) in plain.iter().zip(&weighted).zip(&w) {
            assert!((b / a - w).abs() < 1e-3 * w, "{a} {b} {w}");
        }
    }

    /// The projection loss and its Fourier form weigh a cube alike: for
    /// band-limited content in the middle of the cube they agree up to the
    /// constant the two are scaled by.
    #[test]
    fn slices_weigh_as_projections_do() {
        let n = 32;
        let dev = Device::flex();
        let tilts: Vec<f32> = (-20..=20).map(|i| i as f32 * 3.0).collect();
        let w = vec![1.0; tilts.len()];
        let p = Projector::new(n, &tilts, false, &dev).unwrap();
        let density = slice_density(n, &tilts, &w, false);
        assert!((density.iter().sum::<f32>() - 1.0).abs() < 1e-3);
        let (c, s) = wedge::dft(n, &dev);
        let dw = Tensor::<4>::from_data(TensorData::new(density, [1, n, n, n]), &dev);
        // A smooth blob along X (measured at every tilt) and one along Z
        // (inside the wedge): both losses must tell them apart alike.
        let blob = |ax: [f32; 3]| -> Tensor<5> {
            let v: Vec<f32> = (0..n * n * n)
                .map(|i| {
                    let q = [(i % n) as f32 - 15.5, ((i / n) % n) as f32 - 15.5, (i / (n * n)) as f32 - 15.5];
                    (-(0..3).map(|k| (q[k] / ax[k]).powi(2)).sum::<f32>()).exp()
                })
                .collect();
            Tensor::<5>::from_data(TensorData::new(v, [1, 1, n, n, n]), &dev)
        };
        let ratio = |x: Tensor<5>| -> f32 {
            let direct: f32 = p.energy(x.clone()).into_scalar();
            let fourier: f32 = wedge::spectral_error(x, &c, &s, dw.clone()).into_scalar();
            direct / fourier
        };
        // Thin along Z: its spectrum reaches far along kz, into the wedge.
        let (flat, upright, round) = (ratio(blob([5.0, 5.0, 1.5])), ratio(blob([1.5, 5.0, 5.0])), ratio(blob([3.0, 3.0, 3.0])));
        for r in [flat, upright] {
            assert!((r / round - 1.0).abs() < 0.2, "{flat} {upright} {round}");
        }
    }

    #[test]
    fn refill_keeps_the_measured_part() {
        let n = 16;
        let dev = Device::flex();
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: None };
        let sp = Spectral::new(n, &g);
        let mut rng = Rng(9);
        let (x, q): (Vec<f32>, Vec<f32>) = ((0..n * n * n).map(|_| rng.gauss()).collect(), (0..n * n * n).map(|_| rng.gauss()).collect());
        let (c, s) = wedge::dft(n, &dev);
        let up = |v: &[f32]| Tensor::<4>::from_data(TensorData::new(v.to_vec(), [1, n, n, n]), &dev);
        let got = read(fill(up(&x), up(&q), &c, &s, &up(&sp.keep)));
        let want = sp.fill(&x, &q);
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 1e-3, "{worst}");
        // Measured components are the data's, the wedge the guess's.
        let (kept, data) = (sp.cut(&got), sp.cut(&x));
        assert!(kept.iter().zip(&data).all(|(a, b)| (a - b).abs() < 1e-3));
        let qm = sp.cut(&q);
        assert!(got.iter().zip(&kept).zip(q.iter().zip(&qm)).all(|((a, b), (c, d))| ((a - b) - (c - d)).abs() < 2e-3));
    }

    /// A small specimen, its halves from two thirds of the tilts, and the
    /// views left out.
    fn small() -> (Phantom, Vec<usize>, Vec<usize>, [Vec<f32>; 2]) {
        let ph = phantom(16, 5, 0.3).unwrap();
        let kept: Vec<usize> = (0..ph.angles.len()).filter(|&v| ph.angles[v] < 40.0).collect();
        let held: Vec<usize> = (0..ph.angles.len()).filter(|&v| ph.angles[v] >= 40.0).collect();
        let halves = [0, 1].map(|h| wbp(&ph.views[h], 16, 16, &ph.angles, &kept, 16).unwrap());
        (ph, kept, held, halves)
    }

    #[test]
    fn two_scales_train_and_fill_only_the_wedge() {
        let dev = Device::flex();
        let ph = phantom(32, 5, 0.3).unwrap();
        let kept: Vec<usize> = (0..ph.angles.len()).filter(|&v| ph.angles[v] < 40.0).collect();
        let halves = [0, 1].map(|h| wbp(&ph.views[h], 32, 32, &ph.angles, &kept, 32).unwrap());
        let tilts: Vec<f32> = kept.iter().map(|&v| ph.angles[v] as f32).collect();
        // A prior equal to the data changes nothing; one that differs only
        // in a measured direction (along X) is not taken.
        let same = wedge::fill_wedge_low(halves[0].clone(), &halves[0], [32; 3], &tilts, 0.2);
        assert!(same.iter().zip(&halves[0]).all(|(a, b)| (a - b).abs() < 1e-4));
        // A slow wave along X (measured) is mostly left out (the zero
        // padding of the planes leaks some), one along Z (the beam, in the
        // wedge) is taken.
        let moved = |axis: usize| {
            let wave: Vec<f32> = halves[0].iter().enumerate().map(|(i, v)| v + (2.0 * std::f32::consts::PI * [i % 32, i / 1024][axis] as f32 / 32.0).cos()).collect();
            let got = wedge::fill_wedge_low(halves[0].clone(), &wave, [32; 3], &tilts, 0.2);
            got.iter().zip(&halves[0]).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt()
        };
        let (x, z) = (moved(0), moved(1));
        assert!(x < 0.4 * z, "{x} {z}");
        let cfg = Config { steps: 4, cube: 16, count: 4, batch: 2, lr: 2e-3, base: 4, levels: 2, seed: 3, ..Default::default() };
        let (prior, fine) = run_pyramid(&dev, &halves[0], &halves[1], [32; 3], &tilts, &cfg, 16, 0.2, |_, _, _| {}).unwrap();
        assert!(prior.iter().all(|p| p.len() == 32 * 32 * 32 && p.iter().all(|v| v.is_finite())));
        assert!(fine.mean.iter().all(|v| v.is_finite()) && fine.fit.loss.is_finite());
    }

    #[test]
    fn every_mode_trains_and_repeats() {
        let dev = Device::flex();
        let (ph, kept, _, halves) = small();
        let tilts: Vec<f32> = kept.iter().map(|&v| ph.angles[v] as f32).collect();
        for (mode, refill) in [(Mode::Tomogram, true), (Mode::Projection, true), (Mode::Slices, true), (Mode::Projection, false)] {
            let cfg = Config { mode, refill, steps: 6, cube: 16, count: 4, batch: 2, lr: 2e-3, base: 4, levels: 2, seed: 3, ..Default::default() };
            let run = |seed: u64| run(&dev, &halves[0], &halves[1], [16; 3], &tilts, &Config { seed, ..cfg.clone() }, |_, _, _| {}).unwrap();
            let (one, other) = (run(3), run(4));
            assert!(one.mean.iter().all(|v| v.is_finite()) && one.fit.loss.is_finite(), "{mode:?}");
            assert_eq!(one.fit.view_weights.len(), tilts.len());
            // The loss reached the network: its result is no longer its input.
            let moved = one.halves[0].iter().zip(&halves[0]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(moved > 1e-4 * wedge::stats(&halves[0]).1, "{mode:?} {moved}");
            // (Tests running beside this one draw from the device's one
            // random generator: a disturbed repeat is tried again.)
            assert!((0..6).any(|_| run(3).mean == run(3).mean), "{mode:?}: the same seed gave another result");
            assert!(one.mean != other.mean, "{mode:?}: another seed gave the same result");
        }
    }

    #[test]
    fn held_out_views_and_the_truth_tell_results_apart() {
        let (ph, kept, held, halves) = small();
        let n = ph.n;
        let angles: Vec<f64> = held.iter().map(|&v| ph.angles[v]).collect();
        let pick = |src: &[f32]| -> Vec<f32> { held.iter().flat_map(|&v| src[v * n * n..(v + 1) * n * n].iter().copied()).collect() };
        let (even, odd, clean) = (pick(&ph.views[0]), pick(&ph.views[1]), pick(&ph.clean));
        fn views<'a>(v: &'a [f32], angles: &'a [f64], n: usize) -> quality::HeldViews<'a> {
            quality::HeldViews { views: v, w: n, h: n, angles, z_offset: 0.0, y_slope: 0.0 }
        }
        // The truth projects onto its own clean views.
        let exact = quality::score_views(&ph.truth, [n; 3], &views(&clean, &angles, n)).unwrap();
        // (The two lowest bands hold no component of images this small.)
        assert!(exact.frc()[2..].iter().all(|&f| f > 0.99), "{:?}", exact.frc());
        // Against noisy views: the truth beats the reconstruction that
        // never saw these tilts, which beats noise; view by view too.
        let (he, ho) = (views(&even, &angles, n), views(&odd, &angles, n));
        let truth = quality::score_halves([&ph.truth, &ph.truth], [n; 3], [&he, &ho]).unwrap();
        let recon = quality::score_halves([&halves[0], &halves[1]], [n; 3], [&he, &ho]).unwrap();
        let mut rng = Rng(1);
        let junk: Vec<f32> = (0..n * n * n).map(|_| rng.gauss()).collect();
        let noise = quality::score_halves([&junk, &junk], [n; 3], [&he, &ho]).unwrap();
        // Band 0.1–0.2: populated at this size.
        let (t, r, z) = (truth.frc()[2], recon.frc()[2], noise.frc()[2]);
        assert!(t > r && r > z + 0.1, "{t} {r} {z}");
        let (gain, se) = truth.better(&recon)[2];
        assert!(gain > 0.0 && se.is_finite(), "{gain} {se}");
        assert_eq!(truth.per_view(2).len(), held.len());
        // The wide band sums it up per view, with the same order.
        assert_eq!(truth.wide_per_view().len(), held.len());
        assert!(truth.wide_mean().0 > recon.wide_mean().0 && recon.wide_mean().0 > noise.wide_mean().0, "{:?} {:?}", truth.wide_mean(), recon.wide_mean());
        assert!(truth.wide_better(&recon).0 > 0.0);
        // And against the truth itself, inside the wedge of the kept tilts.
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 39.0, min_tilt: Some(-60.0) };
        let mean: Vec<f32> = halves[0].iter().zip(&halves[1]).map(|(a, b)| 0.5 * (a + b)).collect();
        let (own, rec) = (against_truth(&ph.truth, &ph.truth, n, &g), against_truth(&mean, &ph.truth, n, &g));
        assert!(own.missing_corr > 0.999 && (own.missing_power - 1.0).abs() < 1e-3 && own.unrelated_power < 1e-3, "{own:?}");
        assert!(rec.missing_corr < 0.9 && rec.overall_corr > 0.3 && rec.overall_corr < own.overall_corr, "{rec:?}");
        let _ = kept;
    }

    #[test]
    fn shapes_made_rounder_are_told_apart() {
        let n = 32;
        let ph = phantom_shapes(n, 21, 0.0).unwrap();
        let objects = shapes(n, 21);
        // Every class is there, and no voxel belongs to two.
        assert_eq!(ph.classes.len(), CLASSES.len());
        for c in 0..CLASSES.len() {
            assert!(objects.iter().any(|o| o.class == c), "no {}", CLASSES[c]);
            assert!(ph.classes[c].mask.iter().any(|&m| m));
        }
        assert!((0..n * n * n).all(|i| ph.classes.iter().filter(|c| c.mask[i]).count() <= 1));
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: None };
        // The truth is itself: all of the wedge, nothing of the balls.
        let own = against_classes(&ph.truth, &ph.truth, n, &g, &ph.classes);
        for (c, s) in own.iter().enumerate() {
            assert!(s.missing_corr > 0.999 && s.unrelated_power < 1e-3, "{s:?}");
            assert!(if c == 0 { s.roundness.is_nan() } else { s.roundness.abs() < 1e-3 && (s.fidelity - 1.0).abs() < 1e-3 }, "{s:?}");
        }
        // Everything made balls: seen in each class that is not round,
        // with wedge power that is not the truth's; the round class is as
        // it was (but for what its neighbours' wedge parts spill over it).
        // Half way there shows too.
        let rounded = against_classes(&render(&objects, n, None, 1.0), &ph.truth, n, &g, &ph.classes);
        let half = against_classes(&render(&objects, n, None, 0.5), &ph.truth, n, &g, &ph.classes);
        assert!(rounded[0].missing_corr > 0.99 && rounded[0].unrelated_power < 0.01, "{:?}", rounded[0]);
        for (s, h) in rounded[1..].iter().zip(&half[1..]) {
            // (Not 1: the result is first scaled to the truth where measured.)
            assert!(s.roundness > 0.7 && s.roundness < 1.1 && s.fidelity.abs() < 0.1, "{s:?}");
            assert!(s.missing_corr < 0.95 && s.unrelated_power > 0.05, "{s:?}");
            assert!(h.roundness > 0.15 && h.roundness < s.roundness, "{h:?}");
        }
        // Only the sheets made balls: the other classes do not show it.
        let some: Vec<f32> = ph.truth.iter().zip(&ph.classes[1].balls).map(|(t, d)| t + d).collect();
        let sheets = against_classes(&some, &ph.truth, n, &g, &ph.classes);
        assert!((sheets[1].roundness - 1.0).abs() < 0.1 && sheets[2].roundness.abs() < 0.1 && sheets[3].roundness.abs() < 0.1, "{sheets:?}");
        assert!(sheets[1].missing_corr < sheets[2].missing_corr && sheets[1].missing_corr < sheets[3].missing_corr, "{sheets:?}");
        // The reconstruction, wedge empty, gives numbers for each class.
        let all: Vec<usize> = (0..ph.angles.len()).collect();
        let rec = wbp(&ph.views[0], n, n, &ph.angles, &all, n).unwrap();
        let rec = against_classes(&rec, &ph.truth, n, &g, &ph.classes);
        assert!(rec.iter().all(|s| s.missing_corr.is_finite() && s.unrelated_power.is_finite()));
        assert!(rec[1..].iter().all(|s| s.roundness.abs() < 0.3), "{rec:?}");
    }

    #[test]
    fn the_ramp_evens_the_loss_out_and_the_probe_reads_it() {
        // Plain squared projections count a low component several times a
        // high one; with the ramp, about alike.
        let n = 32;
        let tilts: Vec<f32> = (-20..=13).map(|i| i as f32 * 3.0).collect();
        let f = |i: usize| if i <= n / 2 { i as f32 } else { i as f32 - n as f32 };
        let low_to_high = |ramp: bool| -> f32 {
            let d = slice_density(n, &tilts, &vec![1.0; tilts.len()], ramp);
            // Mean weight of the measured components of a band of |k|.
            let band = |lo: f32, hi: f32| -> f32 {
                let v: Vec<f32> = (0..n * n * n).filter(|&i| d[i] > 0.0 && (lo..hi).contains(&(f(i % n).powi(2) + f((i / n) % n).powi(2) + f(i / (n * n)).powi(2)).sqrt())).map(|i| d[i]).collect();
                v.iter().sum::<f32>() / v.len() as f32
            };
            band(1.5, 4.0) / band(8.0, 16.0)
        };
        let (plain, ramp) = (low_to_high(false), low_to_high(true));
        assert!(plain > 2.5 && ramp < 0.5 * plain && ramp > 0.3, "{plain} {ramp}");
        // The probe: a share of the gradient, in every mode.
        let dev = Device::flex();
        let (ph, kept, _, halves) = small();
        let tilts: Vec<f32> = kept.iter().map(|&v| ph.angles[v] as f32).collect();
        for (mode, ramp) in [(Mode::Tomogram, true), (Mode::Projection, true), (Mode::Projection, false), (Mode::Slices, true)] {
            let cfg = Config { mode, ramp, probe: 2, steps: 4, cube: 16, count: 4, batch: 2, base: 4, levels: 2, seed: 3, ..Default::default() };
            let fit = run(&dev, &halves[0], &halves[1], [16; 3], &tilts, &cfg, |_, _, _| {}).unwrap().fit;
            assert_eq!(fit.wedge_share.len(), 2);
            assert!(fit.wedge_share.iter().all(|s| s.1 > 0.05 && s.1 < 1.0), "{mode:?} {:?}", fit.wedge_share);
        }
    }

    #[test]
    fn wedge_power_tells_a_cut_volume_from_a_whole_one() {
        let n = 32;
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: None };
        let mut rng = Rng(4);
        let white: Vec<f32> = (0..n * n * n).map(|_| rng.gauss()).collect();
        let cut = Spectral::new(n, &g).cut(&white);
        let (whole, wedged) = (wedge_power(&white, [n; 3], &g), wedge_power(&cut, [n; 3], &g));
        // (The lowest band holds no component at this size.)
        for b in 1..POWER_BANDS.len() {
            assert!((0.7..1.4).contains(&whole[b]), "{whole:?}");
            assert!(wedged[b] < 0.25, "{wedged:?}");
        }
    }

    #[test]
    fn v2_pipeline_end_to_end_smoke() {
        let dev = Device::flex();
        let (ph, kept, _, halves) = small();
        let tilts: Vec<f32> = kept.iter().map(|&v| ph.angles[v] as f32).collect();
        let cfg = Config {
            mode: Mode::Tomogram,
            steps: 6,
            cube: 16,
            count: 4,
            batch: 2,
            base: 4,
            levels: 2,
            seed: 7,
            omega: 2.0,
            mask: MaskKind::Envelope,
            taper: true,
            norm: NormKind::Batch,
            n_conv: 2,
            slope: 0.01,
            weight_decay: 0.01,
            lr_min_ratio: 1.0,
            freq_weight: 0.35,
            color_noise: true,
            cont_crop: true,
            ema: 0.95,
            cut_refill: true,
            oct: true,
            tta: 4,
            resblock: true,
            skip: SkipKind::Auto,
            spec_l1: 0.5,
            ..Default::default()
        };
        let out = run(&dev, &halves[0], &halves[1], [16; 3], &tilts, &cfg, |_, _, _| {}).unwrap();
        assert_eq!(out.mean.len(), 16 * 16 * 16);
        assert!(out.mean.iter().all(|v| v.is_finite()));
        assert!(out.fit.loss.is_finite());
    }

    #[test]
    fn unroll_2_and_max_ch_end_to_end_smoke() {
        let dev = Device::flex();
        let (ph, kept, _, halves) = small();
        let tilts: Vec<f32> = kept.iter().map(|&v| ph.angles[v] as f32).collect();
        let cfg = Config {
            mode: Mode::Tomogram,
            steps: 4,
            cube: 16,
            count: 4,
            batch: 2,
            base: 4,
            levels: 3,
            max_ch: 8,
            unroll: 2,
            dc_lambda: 0.7,
            seed: 13,
            omega: 2.0,
            mask: MaskKind::Envelope,
            taper: true,
            norm: NormKind::Batch,
            n_conv: 2,
            slope: 0.01,
            freq_weight: -1.0,
            color_noise: true,
            cont_crop: true,
            ema: 0.95,
            cut_refill: true,
            oct: true,
            tta: 4,
            skip: SkipKind::Auto,
            ..Default::default()
        };
        let out = run(&dev, &halves[0], &halves[1], [16; 3], &tilts, &cfg, |_, _, _| {}).unwrap();
        assert!(out.fit.dc_mask.is_some());
        assert_eq!(out.mean.len(), 16 * 16 * 16);
        assert!(out.mean.iter().all(|v| v.is_finite()));
        assert!(out.fit.loss.is_finite());
    }

    #[test]
    fn advisor_features_end_to_end_smoke() {
        let dev = Device::flex();
        let (ph, kept, _, halves) = small();
        let tilts: Vec<f32> = kept.iter().map(|&v| ph.angles[v] as f32).collect();
        let cfg = Config {
            mode: Mode::Tomogram,
            steps: 6,
            cube: 16,
            count: 4,
            batch: 2,
            base: 4,
            levels: 2,
            seed: 19,
            omega: 2.0,
            norm: NormKind::Batch,
            n_conv: 2,
            freq_weight: -1.0,
            color_noise: true,
            cont_crop: true,
            ema: 0.95,
            cut_refill: true,
            oct: true,
            tta: 4,
            skip: SkipKind::Wiener,
            refill_scale: true,
            ang_weight: true,
            ssdu_p: 0.5,
            ..Default::default()
        };
        let out = run(&dev, &halves[0], &halves[1], [16; 3], &tilts, &cfg, |_, _, _| {}).unwrap();
        assert_eq!(out.mean.len(), 16 * 16 * 16);
        assert!(out.mean.iter().all(|v| v.is_finite()));
        assert!(out.fit.loss.is_finite());
    }

    #[test]
    fn round2_s_tier_end_to_end_smoke() {
        let dev = Device::flex();
        let (ph, kept, _, halves) = small();
        let tilts: Vec<f32> = kept.iter().map(|&v| ph.angles[v] as f32).collect();
        let cfg = Config {
            mode: Mode::Tomogram,
            steps: 6,
            cube: 16,
            count: 4,
            batch: 2,
            base: 4,
            levels: 2,
            seed: 23,
            omega: 2.0,
            mask: MaskKind::Envelope,
            norm: NormKind::Batch,
            n_conv: 2,
            freq_weight: -1.0,
            color_noise: true,
            cont_crop: true,
            ema: 0.95,
            cut_refill: true,
            oct: true,
            tta: 4,
            skip: SkipKind::Auto,
            ssdu_p: 0.5,
            ssdu_v2: true,
            ssdu_ctx: true,
            stratified: true,
            ..Default::default()
        };
        let out = run(&dev, &halves[0], &halves[1], [16; 3], &tilts, &cfg, |_, _, _| {}).unwrap();
        assert_eq!(out.mean.len(), 16 * 16 * 16);
        assert!(out.mean.iter().all(|v| v.is_finite()));
        assert!(out.fit.loss.is_finite());
        // Verify smooth Gaussian fill_wedge_low produces finite output of exact size.
        let filled = wedge::fill_wedge_low(halves[0].clone(), &out.halves[0], [16; 3], &tilts, 0.12);
        assert_eq!(filled.len(), 16 * 16 * 16);
        assert!(filled.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn pyramid_v2_astra_invariants_ball_nc_abstain() {
        // 1. 3D low-frequency ball must NOT leak along ky when r_xz < known_low < r_3D (no 2D cylinder bug).
        let m = 32usize;
        let known_low = 0.125f32; // radius 4 bins at m=32
        let ball = build_low_ball_3d(m, known_low);
        let idx = |z: usize, y: usize, x: usize| (z * m + y) * m + x;
        // (z=2, y=0, x=0): r_3D = 2/32 = 0.0625 < 0.125 -> inside ball!
        assert_eq!(ball[idx(2, 0, 0)], 1.0);
        // (z=2, y=8, x=0): r_xz = 0.0625 < 0.125, BUT r_3D = sqrt(4+64)/32 = 0.2577 > 0.125 -> MUST be 0.0!
        assert_eq!(ball[idx(2, 8, 0)], 0.0);

        // 2. Analysis FFT size is ALWAYS power-of-two even when coarse_cube=48!
        assert_eq!(pyramid_analysis_fft_size(48, [120, 120, 96]), 32);
        assert_eq!(pyramid_analysis_fft_size(64, [231, 239, 120]), 64);
        assert_eq!(pyramid_analysis_fft_size(64, [48, 48, 48]), 32);

        // 3. Adaptive cutoff MUST abstain (f_cut = 0.0) on zero cross-power.
        let zeros = vec![0.0f64; 33];
        let ones = vec![1.0f64; 33];
        let (fc0, _) = select_adaptive_fcut(64, &zeros, &ones, &ones, 0.125);
        assert_eq!(fc0, 0.0);
        // Strong positive cross-power reaches f_ceil = 0.125 cleanly.
        let (fc1, _) = select_adaptive_fcut(64, &ones, &ones, &ones, 0.125);
        assert!((fc1 - 0.125).abs() < 1e-6);
    }

    #[test]
    fn drop_zkept_ssdu_auto_and_allow_gold_end_to_end() {
        let dev = Device::flex();
        // Regime 1: thin / high-SNR specimen -> FSC(0.20) >= 0.70 -> resolved_ssdu_p == 0.05.
        let ph_hi = phantom(16, 5, 0.02).unwrap();
        let kept: Vec<usize> = (0..ph_hi.angles.len()).filter(|&v| ph_hi.angles[v] < 40.0).collect();
        let tilts: Vec<f32> = kept.iter().map(|&v| ph_hi.angles[v] as f32).collect();
        let halves_hi = [0, 1].map(|h| wbp(&ph_hi.views[h], 16, 16, &ph_hi.angles, &kept, 16).unwrap());
        let base_cfg = Config {
            mode: Mode::Tomogram,
            steps: 4,
            cube: 16,
            count: 4,
            batch: 2,
            base: 4,
            levels: 2,
            seed: 31,
            omega: 2.0,
            mask: MaskKind::Envelope,
            norm: NormKind::Batch,
            n_conv: 2,
            freq_weight: -1.0,
            color_noise: true,
            cont_crop: true,
            allow_gold_cont: true,
            ema: 0.95,
            cut_refill: true,
            oct: true,
            drop_zkept: 1,
            tta: 4,
            skip: SkipKind::Auto,
            ssdu_p: wedge::SSDU_P_LOW_SNR,
            ssdu_auto: true,
            ssdu_v2: true,
            stratified: true,
            ..Default::default()
        };
        let out_hi = run(&dev, &halves_hi[0], &halves_hi[1], [16; 3], &tilts, &base_cfg, |_, _, _| {}).unwrap();
        assert_eq!(out_hi.fit.resolved_ssdu_p, wedge::SSDU_P_HIGH_SNR, "high-SNR specimen must auto-select 5% SSDU");
        assert!(out_hi.mean.iter().all(|v| v.is_finite()) && out_hi.fit.loss.is_finite());

        // Regime 2: thick / low-SNR specimen -> FSC(0.20) < 0.70 -> resolved_ssdu_p == 0.25.
        let ph_lo = phantom(16, 5, 4.0).unwrap();
        let halves_lo = [0, 1].map(|h| wbp(&ph_lo.views[h], 16, 16, &ph_lo.angles, &kept, 16).unwrap());
        let out_lo = run(&dev, &halves_lo[0], &halves_lo[1], [16; 3], &tilts, &base_cfg, |_, _, _| {}).unwrap();
        assert_eq!(out_lo.fit.resolved_ssdu_p, wedge::SSDU_P_LOW_SNR, "low-SNR specimen must auto-select 25% SSDU");
        assert!(out_lo.mean.iter().all(|v| v.is_finite()) && out_lo.fit.loss.is_finite());
    }

    #[test]
    fn task4_math_and_systems_invariants() {
        let dev = Device::flex();
        let n = 16usize;
        let n3 = n * n * n;
        let (c, s) = wedge::dft(n, &dev);
        let s_neg = s.clone().neg();

        // 1. S3a: idft3_real matches full dft3 real output to < 1e-5.
        let mut rng = Rng(12345);
        let x_vec: Vec<f32> = (0..2 * n3).map(|_| rng.gauss()).collect();
        let x_t = Tensor::<4>::from_data(TensorData::new(x_vec.clone(), [2, n, n, n]), &dev);
        let (re, im) = wedge::dft3(x_t.clone(), None, &c, &s);
        let (full_re, _) = wedge::dft3(re.clone(), Some(im.clone()), &c, &s_neg);
        let fast_re = wedge::idft3_real(re, im, &c, &s_neg);
        let a_v = full_re.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let b_v = fast_re.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let max_dft_diff = a_v.iter().zip(&b_v).map(|(u, v)| (u - v).abs()).fold(0.0f32, f32::max);
        assert!(max_dft_diff < 1e-4, "idft3_real diverged from dft3: {max_dft_diff}");

        // 2. M1: Project-before-windowing kills 100% of out-of-T target perturbation leakage.
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: Some(-60.0) };
        let keep = g.mask(n);
        let rots = wedge::filter_symmetries(wedge::octahedral_symmetries(&g), &g, 1);
        let t_mask_v = wedge::turn_mask(&keep, n, &rots[0]);
        let m_out_v: Vec<f32> = t_mask_v.iter().map(|&v| 1.0 - v).collect();
        let t_mask = Tensor::<4>::from_data(TensorData::new(t_mask_v, [1, n, n, n]), &dev);
        let m_out = Tensor::<4>::from_data(TensorData::new(m_out_v, [1, n, n, n]), &dev);
        let edge = (n / 8).max(1);
        let tap1: Vec<f32> = (0..n)
            .map(|i| {
                let d = i.min(n - 1 - i);
                if d >= edge { 1.0 } else { (0.5 - 0.5 * (std::f32::consts::PI * (d as f32 + 0.5) / edge as f32).cos()).max(0.0) }
            })
            .collect();
        let tap3: Vec<f32> = (0..n3).map(|i| tap1[i % n] * tap1[(i / n) % n] * tap1[i / (n * n)]).collect();
        let taper = Tensor::<5>::from_data(TensorData::new(tap3, [1, 1, n, n, n]), &dev);
        let v_t = Tensor::<5>::from_data(TensorData::new(x_vec[..n3].to_vec(), [1, 1, n, n, n]), &dev);
        let y_t = Tensor::<5>::from_data(TensorData::new(x_vec[n3..2 * n3].to_vec(), [1, 1, n, n, n]), &dev);
        let raw_pert = Tensor::<4>::from_data(TensorData::new((0..n3).map(|_| rng.gauss() * 10.0).collect(), [1, n, n, n]), &dev);
        // Pure out-of-T perturbation (simulates teacher refill + noise wholly outside T).
        let dy_out = wedge::spectral_cut(raw_pert, &c, &s, &m_out).reshape([1, 1, n, n, n]);
        let y_pert = y_t.clone() + dy_out;
        let read1 = |t: Tensor<1>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap()[0];
        let l_old_0 = read1(wedge::spectral_error((v_t.clone() - y_t.clone()) * taper.clone(), &c, &s, t_mask.clone()));
        let l_old_p = read1(wedge::spectral_error((v_t.clone() - y_pert.clone()) * taper.clone(), &c, &s, t_mask.clone()));
        assert!((l_old_p - l_old_0).abs() / l_old_0.max(1.0) > 0.05, "unprojected loss MUST leak out-of-T energy");
        let e0_proj = wedge::spectral_cut((v_t.clone() - y_t).reshape([1, n, n, n]), &c, &s, &t_mask).reshape([1, 1, n, n, n]);
        let ep_proj = wedge::spectral_cut((v_t - y_pert).reshape([1, n, n, n]), &c, &s, &t_mask).reshape([1, 1, n, n, n]);
        let l_m1_0 = read1(wedge::spectral_error(e0_proj * taper.clone(), &c, &s, t_mask.clone()));
        let l_m1_p = read1(wedge::spectral_error(ep_proj * taper, &c, &s, t_mask));
        assert!((l_m1_p - l_m1_0).abs() / l_m1_0.max(1.0) < 1e-5, "M1 projected loss leaked out-of-T energy: {l_m1_0} vs {l_m1_p}");

        // 3. M4: Split-Half BN gives EXACT 0.0 cross-half leakage & exact Law-of-Total-Variance running stats.
        let ad = dev.clone().autodiff();
        let bn_full = burn::nn::BatchNormConfig::new(4).init(&ad);
        let bn_split = bn_full.clone();
        let bn_pert = bn_full.clone();
        let a_data: Vec<f32> = (0..2 * 4 * 4 * 4 * 4).map(|_| rng.gauss()).collect();
        let b_data: Vec<f32> = (0..2 * 4 * 4 * 4 * 4).map(|_| rng.gauss() * 2.0 + 1.5).collect();
        let b_huge: Vec<f32> = b_data.iter().map(|&v| v * 50.0 + 200.0).collect();
        let mk_batch = |a: &[f32], b: &[f32]| -> Tensor<5> {
            let mut v = Vec::with_capacity(a.len() + b.len());
            v.extend_from_slice(a);
            v.extend_from_slice(b);
            Tensor::<5>::from_data(TensorData::new(v, [4, 4, 4, 4, 4]), &ad)
        };
        let x_orig = mk_batch(&a_data, &b_data);
        let x_huge = mk_batch(&a_data, &b_huge);
        let _y_full = crate::conv_grad::batch_norm3d_act(&bn_full, x_orig.clone(), 0.01);
        let (y_s1, y_s2) = {
            let _guard = crate::conv_grad::SplitHalfBnGuard::set(true);
            (
                crate::conv_grad::batch_norm3d_act(&bn_split, x_orig, 0.01),
                crate::conv_grad::batch_norm3d_act(&bn_pert, x_huge, 0.01),
            )
        };
        let e1 = y_s1.narrow(0, 0, 2).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let e2 = y_s2.narrow(0, 0, 2).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let max_leak = e1.iter().zip(&e2).map(|(u, v)| (u - v).abs()).fold(0.0f32, f32::max);
        assert_eq!(max_leak, 0.0, "Split-Half BN leaked odd half into even half: {max_leak}");
        let rm_f = bn_full.running_mean.value_sync().into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let rm_s = bn_split.running_mean.value_sync().into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let rv_f = bn_full.running_var.value_sync().into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let rv_s = bn_split.running_var.value_sync().into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        for i in 0..4 {
            assert!((rm_f[i] - rm_s[i]).abs() < 1e-5, "pooled rm mismatch at {i}: {} vs {}", rm_f[i], rm_s[i]);
            assert!((rv_f[i] - rv_s[i]).abs() < 1e-4, "pooled rv mismatch at {i}: {} vs {}", rv_f[i], rv_s[i]);
        }

        // 4. End-to-end M1 + M2 + M4 + M5 smoke test.
        let ph = phantom(16, 9, 0.5).unwrap();
        let kept: Vec<usize> = (0..ph.angles.len()).filter(|&v| ph.angles[v] < 40.0).collect();
        let tilts: Vec<f32> = kept.iter().map(|&v| ph.angles[v] as f32).collect();
        let halves = [0, 1].map(|h| wbp(&ph.views[h], 16, 16, &ph.angles, &kept, 16).unwrap());
        let cfg = Config {
            mode: Mode::Tomogram,
            steps: 6,
            cube: 16,
            count: 4,
            batch: 4,
            base: 4,
            levels: 2,
            seed: 42,
            mask: MaskKind::Tilts,
            norm: NormKind::Batch,
            n_conv: 2,
            freq_weight: -1.0,
            color_noise: true,
            cont_crop: true,
            ema: 0.95,
            cut_refill: true,
            oct: true,
            drop_zkept: 1,
            skip: SkipKind::Wiener,
            ssdu_p: 0.25,
            ssdu_v2: true,
            project_target: true,
            refill_projected: true,
            split_half_bn: true,
            ..Default::default()
        };
        let out = run(&dev, &halves[0], &halves[1], [16; 3], &tilts, &cfg, |_, _, _| {}).unwrap();
        assert!(out.mean.iter().all(|v| v.is_finite()) && out.fit.loss.is_finite());
    }
}
