//! Phase 1 Cryo-ET Denoising Verification & Real-Data Benchmark Suite (Apple M1 Max Metal + CPU):
//!
//! Modes:
//! 1. `real <tomo.json> [bin=4] [nz=96] [steps=250] [holdout_stride=5]`
//!    Head-to-head benchmark across:
//!      - Arm 1:  WBP + phase-flip
//!      - Arm 2:  M_0 (Phase 0 exact-adjoint CG + C_i^{-1} radial Wiener)
//!      - Arm 3:  2D-N2N (Metal, current TifMrcView denoiser)
//!      - Arm 4:  3D U-Net N2N (Metal, K=2, CryoCARE-style ~1.35M params)
//!      - Arm 5a: M_1 (K=2, WBP, RawFoldAvg — ablation: no dose rescaling)
//!      - Arm 5b: M_1 (K=2, WBP, SinglePassRescaled — 1x closed-form 2g/(1+g))
//!      - Arm 5c: M_1 (K=2, WBP, FoldGateRescaled — distribution-matched fold gate + 2g/(1+g))
//!      - Arm 5d: M_1 (K=2, WBP, SpatialL2 — ablation: no J^{-1} Fisher whitening)
//!      - Arm 6:  M_1 (K=2, x_lin + C_i^{-1}, FoldGateRescaled — full physics-coupled stack)
//!      - Nested: M_1 + lambda * (3D-UNet - M_1) risk-gated handoff
//!
//! 2. `nulls <tomo.json> [bin=4] [nz=96] [steps=200]`
//!    Gate 1c hallucination controls comparing M_1 vs 3D U-Net N2N:
//!      - Test 1c-A: Pure WBP noise tomogram (zero signal -> output RMS ratio < 5%)
//!      - Test 1c-B: High-frequency phase-randomized real TS_01 (r > 0.25 cyc/px phases
//!        independently randomized per half -> zero spurious high-freq cross-correlation!)
//!
//! 3. `eer_kfold <tomo.json> <motion-series.json> <eer_dir> [bin=8] [nz=96] [steps=250] [cache_bin]`
//!    Gate 1a real Falcon 4i EER K=16 Binomial thinning + 100% / 50% / 25% real-data dose titration
//!    comparing K=4 (3->1) vs K=2 (1->1) vs 3D U-Net vs WBP against BOTH strictly held-out tilts
//!    AND 100% independent high-dose 3D reference volumes!
//!
//! 4. `nested <tomo.json> [bin=4] [nz=96] [steps=200]`
//!    End-to-end risk-gated handoff `M_1 + lambda * R_phi` with TifMrcView's `wedge::train_halves_and_apply`
//!    on real tomogram vs pure-noise control.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use burn::module::Module;
use burn::optim::GradientsParams;
use burn::tensor::{Device, Tensor, TensorData};
use rayon::prelude::*;
use serde::Deserialize;

use tifmrcview_lib::conv_grad::adamw;
use tifmrcview_lib::denoise_learn::{fit, Fitting, Img, Learned, Mode, TrainConfig as N2nConfig};
use tifmrcview_lib::denoise_m1::{
    apply_m1_full_dose, apply_m1_single, build_taper_3d, select_nested_lambda, standardize_folds,
    train_m1, DoseRescaleMode, LossMode, M1Config,
};
use tifmrcview_lib::denoise_sym::{
    apply_sym_full_dose, apply_sym_single, train_sym, SymConfig, SymInferMode,
};
use tifmrcview_lib::formats;
use tifmrcview_lib::image::OpenImage;
use tifmrcview_lib::motion::eer::Eer;
use tifmrcview_lib::tomo::dataset::Dataset;
use tifmrcview_lib::tomo::physics::{
    cref_bias_variance, estimate_tilt_noise, eval_heldout_tilts, fft3_rect, reconstruct_sj,
    reconstruct_wbp_baseline, solve_linear_cg, solve_m0_cg, NoiseMode, NormalOp, PhysicsConfig,
    TiltMeta,
};
use tifmrcview_lib::tomo::{geometry, output, recon, track, Alignment};
use tifmrcview_lib::wedge::{
    self, Net as Unet3d, NetArch, NormKind, SkipKind, TrainConfig as WedgeCfg,
};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        bail!("usage: denoise_phase1 <real|nulls|eer_kfold|nested> ...");
    }
    match args[1].as_str() {
        "real" => {
            let tomo_json = args.get(2).context("missing <tomo.json>")?;
            let bin: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);
            let nz: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(96);
            let steps: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(250);
            let stride: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(5);
            run_real(Path::new(tomo_json), bin, nz, steps, stride)
        }
        "nulls" => {
            let tomo_json = args.get(2).context("missing <tomo.json>")?;
            let bin: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);
            let nz: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(96);
            let steps: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(200);
            run_nulls(Path::new(tomo_json), bin, nz, steps)
        }
        "eer_kfold" => {
            let tomo_json = args.get(2).context("missing <tomo.json>")?;
            let motion_json = args.get(3).context("missing <motion-series.json>")?;
            let eer_dir = args.get(4).context("missing <eer_dir>")?;
            let bin: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(8);
            let nz: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(96);
            let steps: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(250);
            let cache = args.get(8).map(PathBuf::from);
            run_eer_kfold(Path::new(tomo_json), Path::new(motion_json), Path::new(eer_dir), bin, nz, steps, cache.as_deref())
        }
        "nested" => {
            let tomo_json = args.get(2).context("missing <tomo.json>")?;
            let bin: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);
            let nz: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(96);
            let steps: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(200);
            run_nested(Path::new(tomo_json), bin, nz, steps)
        }
        other => bail!("unknown mode {other:?}; use real, nulls, eer_kfold, or nested"),
    }
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        if n <= 1 { 0 } else { (self.next_u64() as usize) % n }
    }
    fn bool(&mut self) -> bool {
        (self.next_u64() & 1) != 0
    }
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> f32 {
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }
}

fn rms(v: &[f32]) -> f64 {
    (v.par_iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / v.len().max(1) as f64).sqrt()
}

fn pearson_cc(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len()).max(1) as f64;
    let ma = a.par_iter().map(|&v| v as f64).sum::<f64>() / n;
    let mb = b.par_iter().map(|&v| v as f64).sum::<f64>() / n;
    let (num, va, vb) = a
        .par_iter()
        .zip(b.par_iter())
        .map(|(&x, &y)| {
            let (dx, dy) = (x as f64 - ma, y as f64 - mb);
            (dx * dy, dx * dx, dy * dy)
        })
        .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    num / (va * vb).sqrt().max(1e-20)
}

/// Computes 3D radial FSC between two volumes `[nz][h][w]` and returns `(fsc_low, fsc_mid, fsc_high, fsc_all)`
/// over `0.02..0.15`, `0.15..0.25`, `0.25..0.40`, `0.02..0.40` cyc/px (3D Hann-windowed).
fn radial_3d_fsc(a: &[f32], b: &[f32], dims: [usize; 3]) -> (f64, f64, f64, f64) {
    let [w, h, nz] = dims;
    let [nw, nh, nd] = [w.next_power_of_two(), h.next_power_of_two(), nz.next_power_of_two()];
    let hann = |n: usize| -> Vec<f32> {
        if n <= 1 { return vec![1.0]; }
        (0..n).map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / (n - 1) as f64).cos()) as f32).collect()
    };
    let (wx, wy, wz) = (hann(w), hann(h), hann(nz));
    let ma = a.iter().map(|&v| v as f64).sum::<f64>() / a.len() as f64;
    let mb = b.iter().map(|&v| v as f64).sum::<f64>() / b.len() as f64;
    let mut ra = vec![0.0f32; nd * nh * nw];
    let mut ia = vec![0.0f32; nd * nh * nw];
    let mut rb = vec![0.0f32; nd * nh * nw];
    let mut ib = vec![0.0f32; nd * nh * nw];
    for z in 0..nz {
        for y in 0..h {
            let fyz = wz[z] * wy[y];
            let src = (z * h + y) * w;
            let dst = (z * nh + y) * nw;
            for x in 0..w {
                let win = fyz * wx[x];
                ra[dst + x] = ((a[src + x] as f64 - ma) as f32) * win;
                rb[dst + x] = ((b[src + x] as f64 - mb) as f32) * win;
            }
        }
    }
    fft3_rect(&mut ra, &mut ia, [nw, nh, nd], false);
    fft3_rect(&mut rb, &mut ib, [nw, nh, nd], false);

    let freq = |i: usize, n: usize| if i <= n / 2 { i as f64 / n as f64 } else { (i as f64 - n as f64) / n as f64 };
    let mut band_acc = [(0.0f64, 0.0f64, 0.0f64); 4]; // (cross, pa, pb) for lo, mid, hi, all
    for kz in 0..nd {
        let fz = freq(kz, nd);
        for ky in 0..nh {
            let fy = freq(ky, nh);
            for kx in 0..nw {
                let fx = freq(kx, nw);
                let r = (fx * fx + fy * fy + fz * fz).sqrt();
                if !(0.02..=0.40).contains(&r) {
                    continue;
                }
                let idx = (kz * nh + ky) * nw + kx;
                let (ar, ai, br, bi) = (ra[idx] as f64, ia[idx] as f64, rb[idx] as f64, ib[idx] as f64);
                let c = ar * br + ai * bi;
                let pa = ar * ar + ai * ai;
                let pb = br * br + bi * bi;
                let bi_idx = if r < 0.15 { 0 } else if r < 0.25 { 1 } else { 2 };
                band_acc[bi_idx].0 += c;
                band_acc[bi_idx].1 += pa;
                band_acc[bi_idx].2 += pb;
                band_acc[3].0 += c;
                band_acc[3].1 += pa;
                band_acc[3].2 += pb;
            }
        }
    }
    let ratio = |t: (f64, f64, f64)| t.0 / (t.1 * t.2).sqrt().max(1e-20);
    (ratio(band_acc[0]), ratio(band_acc[1]), ratio(band_acc[2]), ratio(band_acc[3]))
}

/// Runs existing 2D N2N (`denoise_learn.rs`) on Apple Metal GPU.
fn run_2d_n2n(dev: &Device, ev: &[f32], od: &[f32], dims: [usize; 3], steps: usize) -> Result<(Vec<f32>, Vec<f32>, f64)> {
    let [w, h, nz] = dims;
    let t0 = Instant::now();
    let picks: Vec<usize> = (0..nz).step_by((nz / 48).max(1)).collect();
    let mut pairs: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
    for &z in &picks {
        let a = ev[z * w * h..(z + 1) * w * h].to_vec();
        let b = od[z * w * h..(z + 1) * w * h].to_vec();
        pairs.push((a.clone(), b.clone()));
        pairs.push((b, a));
    }
    let imgs: Vec<Img<'_>> = pairs.iter().map(|(a, b)| Img { a, b: Some(b), w, h }).collect();
    let cfg = N2nConfig { steps, batch: 8, patch: 64.min(w).min(h) / 4 * 4, lr: 1e-3, seed: 0x5eed };
    let fit_res = fit(&[dev.clone()], &imgs, Mode::Frames, &cfg, &Fitting::default(), |_, _, _| {}, &mut |_, _, _, _, _| {})?;
    let model = Learned { net: fit_res.net, mode: Mode::Frames, mean: fit_res.mean, std: fit_res.std, loss: fit_res.loss, source: "p1".into(), bin: 1 };
    let mut d_ev = vec![0.0f32; nz * w * h];
    let mut d_od = vec![0.0f32; nz * w * h];
    for z in 0..nz {
        let a = model.apply(dev, &ev[z * w * h..(z + 1) * w * h], w, h);
        let b = model.apply(dev, &od[z * w * h..(z + 1) * w * h], w, h);
        d_ev[z * w * h..(z + 1) * w * h].copy_from_slice(&a);
        d_od[z * w * h..(z + 1) * w * h].copy_from_slice(&b);
    }
    Ok((d_ev, d_od, t0.elapsed().as_secs_f64()))
}

/// CryoCARE-style 3D U-Net N2N denoise-only baseline using TifMrcView's own `wedge::Net`
/// (`base=24, levels=3, SkipKind::Off`, ~1.35M params) trained on `K >= 2` folds with
/// identical cube size `64`, batch size `4`, steps, and AdamW optimizer as `M_1`!
fn run_unet3d_denoise_baseline(
    dev: &Device,
    folds_raw: &[&[f32]],
    dims: [usize; 3],
    cube: usize,
    steps: usize,
    seed: u64,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, f64)> {
    let t0 = Instant::now();
    let (folds, mean, std) = standardize_folds(folds_raw, dims)?;
    let k_folds = folds.len();
    let n = cube;
    let n3 = n * n * n;
    let ad = dev.clone().autodiff();
    ad.seed(seed);

    let arch = NetArch {
        norm: NormKind::None,
        n_conv: 2,
        slope: 0.1,
        resblock: false,
        skip: SkipKind::Off,
        max_ch: 128,
    };
    let mut net = Unet3d::new_with_arch(16, 3, arch, &ad);
    let mut opt = adamw(1e-4);

    let taper_host = build_taper_3d(n, (n / 10).clamp(4, 8));
    let taper_ad = Tensor::<5>::from_data(TensorData::new(taper_host, [1, 1, n, n, n]), &ad);

    // Sample candidate origins matching M_1's stratified cube coverage.
    let mut rng = Rng(seed | 1);
    let pick_ax = |rng: &mut Rng, len: usize, ax: usize| -> isize {
        if len <= n { return (len as isize - n as isize) / 2; }
        let m = if ax < 2 { (len / 16).min((len - n) / 2) } else { 0 };
        (m + rng.below(len - n - 2 * m + 1)) as isize
    };
    let origins: Vec<[isize; 3]> = (0..96)
        .map(|_| [pick_ax(&mut rng, dims[0], 0), pick_ax(&mut rng, dims[1], 1), pick_ax(&mut rng, dims[2], 2)])
        .collect();

    let flip_cube = |v: &[f32], flip: [bool; 3]| -> Vec<f32> {
        if !flip[0] && !flip[1] && !flip[2] { return v.to_vec(); }
        let mut out = vec![0.0f32; n3];
        for z in 0..n {
            let sz = if flip[2] { n - 1 - z } else { z };
            for y in 0..n {
                let sy = if flip[1] { n - 1 - y } else { y };
                let src = (sz * n + sy) * n;
                let dst = (z * n + y) * n;
                if flip[0] {
                    for x in 0..n { out[dst + x] = v[src + (n - 1 - x)]; }
                } else {
                    out[dst..dst + n].copy_from_slice(&v[src..src + n]);
                }
            }
        }
        out
    };

    let bsz = 2usize;
    let inv_km1 = 1.0 / (k_folds - 1) as f32;
    for step in 1..=steps {
        let prog = (step - 1) as f64 / steps.max(1) as f64;
        let lr = 1e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos()));
        let mut inp_flat = Vec::with_capacity(bsz * n3);
        let mut tgt_flat = Vec::with_capacity(bsz * n3);
        for bi in 0..bsz {
            let o = origins[rng.below(origins.len())];
            let k_tgt = (step + bi) % k_folds;
            let fl = [rng.bool(), rng.bool(), rng.bool()];
            let mut inp = vec![0.0f32; n3];
            let mut tgt = vec![0.0f32; n3];
            for (fi, fv) in folds.iter().enumerate() {
                let c = flip_cube(&fv.cube(o, [n; 3]), fl);
                if fi == k_tgt {
                    tgt = c;
                } else {
                    for (d, &v) in inp.iter_mut().zip(&c) { *d += v * inv_km1; }
                }
            }
            inp_flat.extend_from_slice(&inp);
            tgt_flat.extend_from_slice(&tgt);
        }
        let x = Tensor::<5>::from_data(TensorData::new(inp_flat, [bsz, 1, n, n, n]), &ad);
        let y = Tensor::<5>::from_data(TensorData::new(tgt_flat, [bsz, 1, n, n, n]), &ad);
        let pred = net.forward(x);
        let loss = ((pred - y) * taper_ad.clone()).powf_scalar(2.0).mean();
        let lv = loss.clone().into_data().convert::<f32>().try_into_vec::<f32>().unwrap()[0];
        if lv.is_finite() {
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &net);
            net = opt.step(lr, net, grads);
        }
    }

    let valid = net.valid();
    // Apply to fold 0, fold 1 (for crefDenoiser), and full average (standard CryoCARE averages denoised halves!).
    let mut tick = |_: usize, _: usize| Ok(());
    let unnorm = |v: Vec<f32>| -> Vec<f32> { v.into_iter().map(|x| x * std + mean).collect() };
    let d0 = unnorm(wedge::apply(dev, &valid, &folds[0], [0, 0, 0], dims, &mut tick)?);
    let d1 = unnorm(wedge::apply(dev, &valid, &folds[1], [0, 0, 0], dims, &mut tick)?);
    let full_v: Vec<f32> = if k_folds == 2 {
        d0.iter().zip(&d1).map(|(&a, &b)| 0.5 * (a + b)).collect()
    } else {
        let mut acc = vec![0.0f64; dims[0] * dims[1] * dims[2]];
        let inv_k = 1.0 / k_folds as f64;
        for f in &folds {
            let df = unnorm(wedge::apply(dev, &valid, f, [0, 0, 0], dims, &mut tick)?);
            for (a, &b) in acc.iter_mut().zip(&df) { *a += b as f64 * inv_k; }
        }
        acc.into_iter().map(|x| x as f32).collect()
    };
    Ok((full_v, d0, d1, t0.elapsed().as_secs_f64()))
}

struct LoadedDataset {
    ds: Dataset,
    w: usize,
    h: usize,
    px_out: f64,
    med_dtheta: f64,
    tr_angles: Vec<f64>,
    tr_metas: Vec<TiltMeta>,
    he_metas: Vec<TiltMeta>,
    tr_e: Vec<f32>,
    tr_o: Vec<f32>,
    he_e: Vec<f32>,
    he_o: Vec<f32>,
    he_full: Vec<f32>,
    tilt_range: [f32; 2],
}

fn load_split_dataset(tomo_json: &Path, bin: usize, holdout_stride: usize) -> Result<LoadedDataset> {
    let ds: Dataset = serde_json::from_str(&std::fs::read_to_string(tomo_json)?)?;
    let a = ds.alignment.as_ref().context("tomo.json 缺少 alignment")?;
    let ctf = ds.ctf.as_ref().context("tomo.json 缺少 ctf")?;
    let even_path = ds.even.as_ref().context("tomo.json 缺少 even")?;
    let odd_path = ds.odd.as_ref().context("tomo.json 缺少 odd")?;

    let img_e = OpenImage::new(1, formats::open(Path::new(even_path))?, 256 << 20);
    let img_o = OpenImage::new(1, formats::open(Path::new(odd_path))?, 256 << 20);
    let px_raw = ds.optics.pixel_a.unwrap_or_else(|| output::pixel_a(&img_e));
    let px_out = px_raw * bin as f64;

    let (stack_e, w, h, angles_all) = output::aligned(&img_e, a, bin, 0, 0, &|_, _| {})?;
    let (stack_o, _, _, _) = output::aligned(&img_o, a, bin, 0, 0, &|_, _| {})?;
    let nv_all = angles_all.len();
    let kept: Vec<&tifmrcview_lib::tomo::View> = a.views.iter().filter(|v| !v.excluded).collect();
    let metas_all: Vec<TiltMeta> = kept
        .iter()
        .map(|v| {
            let psi = 90.0 - (a.axis + v.rotation);
            if let Some(f) = ctf.tilts.iter().find(|f| f.z == v.file_index) {
                TiltMeta {
                    angle_deg: v.refined(),
                    df1_a: f.df1,
                    df2_a: f.df2,
                    angle_rad: (f.angle - psi).to_radians(),
                    gradient: ctf.gradient,
                    pre_dose: 0.0,
                    tilt_dose: 0.0,
                    transmission: 1.0,
                }
            } else {
                TiltMeta::simple(v.refined(), 30000.0)
            }
        })
        .collect();

    let mut train_idx = Vec::new();
    let mut held_idx = Vec::new();
    for i in 0..nv_all {
        if i > 0 && i + 1 < nv_all && holdout_stride >= 3 && (i % holdout_stride == holdout_stride / 2) {
            held_idx.push(i);
        } else {
            train_idx.push(i);
        }
    }
    let slice_views = |stack: &[f32], idxs: &[usize]| -> Vec<f32> {
        let mut out = Vec::with_capacity(idxs.len() * w * h);
        for &i in idxs {
            out.extend_from_slice(&stack[i * w * h..(i + 1) * w * h]);
        }
        out
    };
    let tr_e = slice_views(&stack_e, &train_idx);
    let tr_o = slice_views(&stack_o, &train_idx);
    let he_e = slice_views(&stack_e, &held_idx);
    let he_o = slice_views(&stack_o, &held_idx);
    let he_full: Vec<f32> = he_e.iter().zip(&he_o).map(|(&x, &y)| 0.5 * (x + y)).collect();
    let tr_angles: Vec<f64> = train_idx.iter().map(|&i| angles_all[i]).collect();
    let tr_metas: Vec<TiltMeta> = train_idx.iter().map(|&i| metas_all[i].clone()).collect();
    let he_metas: Vec<TiltMeta> = held_idx.iter().map(|&i| metas_all[i].clone()).collect();

    let mut diffs: Vec<f64> = angles_all.windows(2).map(|x| (x[1] - x[0]).abs()).filter(|&d| d > 1e-4).collect();
    diffs.sort_by(f64::total_cmp);
    let med_dtheta = diffs.get(diffs.len() / 2).copied().unwrap_or(3.0);
    let min_ang = tr_angles.iter().copied().fold(f64::INFINITY, f64::min) as f32;
    let max_ang = tr_angles.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32;

    Ok(LoadedDataset {
        ds,
        w,
        h,
        px_out,
        med_dtheta,
        tr_angles,
        tr_metas,
        he_metas,
        tr_e,
        tr_o,
        he_e,
        he_o,
        he_full,
        tilt_range: [min_ang, max_ang],
    })
}

fn run_real(tomo_json: &Path, bin: usize, nz: usize, steps: usize, holdout_stride: usize) -> Result<()> {
    let (dev, dev_label) = tifmrcview_lib::classify::device();
    println!("================ Phase 1 Real Cryo-ET Full Head-to-Head Benchmark ================");
    println!("Device: {dev_label} | Dataset: {} | bin={bin}, Z={nz}, steps={steps}", tomo_json.display());

    let ld = load_split_dataset(tomo_json, bin, holdout_stride)?;
    let (w, h) = (ld.w, ld.h);
    let dims = [w, h, nz];
    println!(
        "  aligned grid: {w}x{h}x{nz} (px={:.2} Å), train_tilts={}, held_tilts={}, tilt_range=[{:.1}°, {:.1}°]",
        ld.px_out, ld.tr_metas.len(), ld.he_metas.len(), ld.tilt_range[0], ld.tilt_range[1]
    );

    let g_tr = recon::Geometry::new(w, nz, &ld.tr_angles, 0.0)?;
    let mut cfg_flip = PhysicsConfig::new(ld.ds.optics.kv, ld.ds.optics.cs_mm, ld.ds.optics.amplitude, ld.px_out);
    cfg_flip.ctf_amplitude = false;
    cfg_flip.highpass_cyc = 0.0;
    cfg_flip.slab_defocus_a = 500.0;

    let tr_noise = estimate_tilt_noise(&ld.tr_e, Some(&ld.tr_o), w, h, ld.tr_metas.len(), 32, NoiseMode::HalfDiffRadial, None)?;
    let he_noise = estimate_tilt_noise(&ld.he_e, Some(&ld.he_o), w, h, ld.he_metas.len(), 32, NoiseMode::HalfDiffRadial, None)?;

    // Arm 1: WBP + phase-flip
    let t = Instant::now();
    let wbp_e = reconstruct_wbp_baseline(&ld.tr_e, w, h, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
    let wbp_o = reconstruct_wbp_baseline(&ld.tr_o, w, h, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
    let wbp_full: Vec<f32> = wbp_e.iter().zip(&wbp_o).map(|(&a, &b)| 0.5 * (a + b)).collect();
    let t_wbp = t.elapsed().as_secs_f64();

    // Arm 2: Phase 0 M_0 (exact-adjoint CG + C_i^{-1} + radial Wiener)
    let t = Instant::now();
    let sj_e = reconstruct_sj(&ld.tr_e, w, h, &g_tr, &ld.tr_metas, &tr_noise, &cfg_flip)?;
    let sj_o = reconstruct_sj(&ld.tr_o, w, h, &g_tr, &ld.tr_metas, &tr_noise, &cfg_flip)?;
    let op_fl = NormalOp::new(&g_tr, &ld.tr_metas, &tr_noise, &cfg_flip, h, Some(&sj_e.j_3d))?;
    let xlin_e = solve_linear_cg(&op_fl, &sj_e.s, cfg_flip.ridge_frac, 12);
    let xlin_o = solve_linear_cg(&op_fl, &sj_o.s, cfg_flip.ridge_frac, 12);
    let s_full: Vec<f32> = sj_e.s.iter().zip(&sj_o.s).map(|(&a, &b)| 0.5 * (a + b)).collect();
    let (m0_e, _) = solve_m0_cg(&op_fl, &sj_e.s, &xlin_e, &xlin_o, &sj_e.j_3d, 32, false, 12);
    let (m0_o, _) = solve_m0_cg(&op_fl, &sj_o.s, &xlin_e, &xlin_o, &sj_e.j_3d, 32, false, 12);
    let (m0_full, _) = solve_m0_cg(&op_fl, &s_full, &xlin_e, &xlin_o, &sj_e.j_3d, 32, true, 12);
    let t_m0 = t.elapsed().as_secs_f64();

    // Arm 3: 2D-N2N (Metal)
    eprintln!("  [progress] running Arm3 2D-N2N...");
    let (n2n_e, n2n_o, t_n2n) = run_2d_n2n(&dev, &wbp_e, &wbp_o, dims, 400)?;
    let n2n_full: Vec<f32> = n2n_e.iter().zip(&n2n_o).map(|(&a, &b)| 0.5 * (a + b)).collect();
    eprintln!("  [progress] Arm3 2D-N2N done in {t_n2n:.1}s");

    // Arm 5: M_1 on WBP+flip (Fisher-whitened, K=2, ~71k params)
    let m1_cfg = M1Config {
        cube: 64,
        width: 16,
        count: 96,
        steps,
        batch: 2,
        lr: 3e-3,
        loss_mode: LossMode::FisherWhitened,
        tilt_range: ld.tilt_range,
        seed: 42,
        ..Default::default()
    };
    eprintln!("  [progress] running Arm5 M_1 (Fisher, batch=2, steps={steps})...");
    let t = Instant::now();
    let m1_wbp = train_m1(&dev, &[&wbp_e, &wbp_o], dims, &m1_cfg)?;
    let t_m1_train = t.elapsed().as_secs_f64();
    eprintln!(
        "  [M1-WBP Fisher] params={} | init_val={:.5} -> best_val={:.5} @ step {} | train={:.1}s | g_M0[0]={:.3}, g_M0[1..6]={:.3}, g_M0[19..24]={:.3}",
        m1_wbp.report.param_count,
        m1_wbp.report.init_val_loss,
        m1_wbp.report.best_val_loss,
        m1_wbp.report.best_step,
        t_m1_train,
        m1_wbp.band_g_m0[0],
        m1_wbp.band_g_m0[1..7].iter().sum::<f32>() / 6.0,
        m1_wbp.band_g_m0[19..25].iter().sum::<f32>() / 6.0,
    );

    let m1_wbp_e = apply_m1_single(&dev, &m1_wbp, &wbp_e, dims, None)?;
    let m1_wbp_o = apply_m1_single(&dev, &m1_wbp, &wbp_o, dims, None)?;
    let t_inf = Instant::now();
    let m1_wbp_raw = apply_m1_full_dose(&dev, &m1_wbp, &[&wbp_e, &wbp_o], dims, DoseRescaleMode::RawFoldAvg)?;
    let t_m1_raw = t_m1_train + t_inf.elapsed().as_secs_f64();

    let t_inf = Instant::now();
    let m1_wbp_sp = apply_m1_full_dose(&dev, &m1_wbp, &[&wbp_e, &wbp_o], dims, DoseRescaleMode::SinglePassRescaled)?;
    let t_m1_sp = t_m1_train + t_inf.elapsed().as_secs_f64();

    let t_inf = Instant::now();
    let m1_wbp_fg = apply_m1_full_dose(&dev, &m1_wbp, &[&wbp_e, &wbp_o], dims, DoseRescaleMode::FoldGateRescaled)?;
    let t_m1_fg = t_m1_train + t_inf.elapsed().as_secs_f64();
    eprintln!("  [progress] Arm5 M_1 inference done (1x={:.1}s, fg={:.1}s)", t_m1_sp - t_m1_train, t_m1_fg - t_m1_train);

    // Arm 5d: M_1 ablation with plain SpatialL2 (no J^{-1} Fisher whitening)
    let m1_cfg_l2 = M1Config { loss_mode: LossMode::SpatialL2, ..m1_cfg.clone() };
    eprintln!("  [progress] running Arm5d M_1 (SpatialL2)...");
    let t = Instant::now();
    let m1_l2 = train_m1(&dev, &[&wbp_e, &wbp_o], dims, &m1_cfg_l2)?;
    let m1_l2_e = apply_m1_single(&dev, &m1_l2, &wbp_e, dims, None)?;
    let m1_l2_o = apply_m1_single(&dev, &m1_l2, &wbp_o, dims, None)?;
    let m1_l2_fg = apply_m1_full_dose(&dev, &m1_l2, &[&wbp_e, &wbp_o], dims, DoseRescaleMode::FoldGateRescaled)?;
    let t_m1_l2 = t.elapsed().as_secs_f64();
    eprintln!("  [progress] Arm5d M_1-SpatialL2 done in {t_m1_l2:.1}s");

    // Arm 6: Full physics-coupled stack — exact-adjoint x_lin (with per-tilt C_i^{-1}) + M_1!
    eprintln!("  [progress] running Arm6 M_1 (x_lin + C_i^-1)...");
    let t = Instant::now();
    let m1_xlin = train_m1(&dev, &[&xlin_e, &xlin_o], dims, &m1_cfg)?;
    let m1_xlin_e = apply_m1_single(&dev, &m1_xlin, &xlin_e, dims, None)?;
    let m1_xlin_o = apply_m1_single(&dev, &m1_xlin, &xlin_o, dims, None)?;
    let m1_xlin_fg = apply_m1_full_dose(&dev, &m1_xlin, &[&xlin_e, &xlin_o], dims, DoseRescaleMode::RawFoldAvg)?;
    let t_m1_xlin = t.elapsed().as_secs_f64();
    eprintln!("  [progress] Arm6 M_1-xlin done in {t_m1_xlin:.1}s");

    // Arm 7: M_1+ (SymKPN-3D) — 4-scale zero-phase × 23-tap centrosymmetric steerable kernel shrinkage!
    let sym_cfg = SymConfig {
        cube: 64,
        width: 24,
        count: 96,
        steps,
        batch: 2,
        lr: 2e-3,
        loss_mode: LossMode::FisherWhitened,
        tilt_range: ld.tilt_range,
        seed: 42,
        ..Default::default()
    };
    eprintln!("  [progress] running Arm7 M_1+ SymKPN-3D (WBP, Fisher, steps={steps})...");
    let t = Instant::now();
    let sym_wbp = train_sym(&dev, &[&wbp_e, &wbp_o], dims, &sym_cfg)?;
    let t_sym_tr = t.elapsed().as_secs_f64();
    eprintln!(
        "  [SymKPN-WBP] params={} | init_val={:.5} -> best_val={:.5} @ step {} | train={:.1}s | g_M0={:?}",
        sym_wbp.report.param_count, sym_wbp.report.init_val_loss, sym_wbp.report.best_val_loss,
        sym_wbp.report.best_step, t_sym_tr, sym_wbp.scale_g_m0
    );
    let sym_e = apply_sym_single(&dev, &sym_wbp, &wbp_e, dims)?;
    let sym_o = apply_sym_single(&dev, &sym_wbp, &wbp_o, dims)?;
    let t_i = Instant::now();
    let sym_raw = apply_sym_full_dose(&dev, &sym_wbp, &[&wbp_e, &wbp_o], dims, SymInferMode::RawFoldAvg)?;
    let t_sym_raw = t_sym_tr + t_i.elapsed().as_secs_f64();
    let t_i = Instant::now();
    let sym_cross = apply_sym_full_dose(&dev, &sym_wbp, &[&wbp_e, &wbp_o], dims, SymInferMode::CrossFold)?;
    let t_sym_cross = t_sym_tr + t_i.elapsed().as_secs_f64();
    let t_i = Instant::now();
    let sym_fk = apply_sym_full_dose(&dev, &sym_wbp, &[&wbp_e, &wbp_o], dims, SymInferMode::FoldKernelFull)?;
    let t_sym_fk = t_sym_tr + t_i.elapsed().as_secs_f64();
    let t_i = Instant::now();
    let sym_sp = apply_sym_full_dose(&dev, &sym_wbp, &[&wbp_e, &wbp_o], dims, SymInferMode::SinglePassFull)?;
    let t_sym_sp = t_sym_tr + t_i.elapsed().as_secs_f64();
    eprintln!("  [progress] Arm7 SymKPN-WBP inference done (1x={:.1}s, cross={:.1}s)", t_sym_sp - t_sym_tr, t_sym_cross - t_sym_tr);

    // Arm 7b: SymKPN-3D with plain SpatialL2 (Fisher ablation)
    let sym_cfg_l2 = SymConfig { loss_mode: LossMode::SpatialL2, ..sym_cfg.clone() };
    eprintln!("  [progress] running Arm7b SymKPN-3D (SpatialL2)...");
    let t = Instant::now();
    let sym_l2 = train_sym(&dev, &[&wbp_e, &wbp_o], dims, &sym_cfg_l2)?;
    let sym_l2_e = apply_sym_single(&dev, &sym_l2, &wbp_e, dims)?;
    let sym_l2_o = apply_sym_single(&dev, &sym_l2, &wbp_o, dims)?;
    let sym_l2_cross = apply_sym_full_dose(&dev, &sym_l2, &[&wbp_e, &wbp_o], dims, SymInferMode::CrossFold)?;
    let t_sym_l2 = t.elapsed().as_secs_f64();

    // Arm 8: Full physics-coupled SymKPN-3D on exact-adjoint x_lin (with per-tilt C_i^{-1})!
    eprintln!("  [progress] running Arm8 SymKPN-3D (x_lin + C_i^-1)...");
    let t = Instant::now();
    let sym_xl = train_sym(&dev, &[&xlin_e, &xlin_o], dims, &sym_cfg)?;
    let sym_xl_e = apply_sym_single(&dev, &sym_xl, &xlin_e, dims)?;
    let sym_xl_o = apply_sym_single(&dev, &sym_xl, &xlin_o, dims)?;
    let sym_xl_cross = apply_sym_full_dose(&dev, &sym_xl, &[&xlin_e, &xlin_o], dims, SymInferMode::CrossFold)?;
    let t_sym_xl = t.elapsed().as_secs_f64();

    // Arm 4: 3D U-Net N2N baseline (Metal, K=2, CryoCARE-style base=16 levels=3)
    eprintln!("  [progress] running Arm4 3D-UNet baseline...");
    let (u3_full, u3_e, u3_o, t_u3) =
        run_unet3d_denoise_baseline(&dev, &[&wbp_e, &wbp_o], dims, 64, steps, 42)?;
    eprintln!("  [progress] Arm4 3D-UNet done in {t_u3:.1}s");

    // Nested risk-gated blend `M_1 + lambda * (Unet3D - M_1)` using unbiased cross-half risk
    // (fit lambda on (even -> odd) and (odd -> even) average, apply to full!).
    let (_, rep_eo) = select_nested_lambda(&m1_wbp_e, &u3_e, &wbp_o)?;
    let (_, rep_oe) = select_nested_lambda(&m1_wbp_o, &u3_o, &wbp_e)?;
    let lam = 0.5 * (rep_eo.lambda_opt + rep_oe.lambda_opt);
    let nested_full: Vec<f32> = m1_wbp_fg
        .iter()
        .zip(&u3_full)
        .map(|(&m, &u)| ((1.0 - lam) * m as f64 + lam * u as f64) as f32)
        .collect();
    let nested_e: Vec<f32> = m1_wbp_e.iter().zip(&u3_e).map(|(&m, &u)| ((1.0 - lam) * m as f64 + lam * u as f64) as f32).collect();
    let nested_o: Vec<f32> = m1_wbp_o.iter().zip(&u3_o).map(|(&m, &u)| ((1.0 - lam) * m as f64 + lam * u as f64) as f32).collect();

    println!("\n[Phase 1 Head-to-Head Results on Strictly Held-Out Tilts + crefDenoiser]");
    let eval_arm = |name: &str, vol_full: &[f32], d_e: &[f32], d_o: &[f32], sec: f64| -> Result<(f64, f64)> {
        let ho = eval_heldout_tilts(vol_full, dims, &ld.he_full, &ld.he_metas, &he_noise, &cfg_flip, 0.0, ld.med_dtheta)?;
        let cr = cref_bias_variance(&wbp_e, &wbp_o, d_e, d_o, dims, 16);
        println!(
            "{:<26} | MSE={:.5} | FRC={:.4} (ov={:.4}, mid={:.4}, hi={:.4}) | CrefS={:.4} B/S={:.3} NR={:+.2}dB | {:5.1}s",
            name, ho.whitened_mse_calibrated, ho.frc_overall, ho.frc_overlap, ho.frc_mid, ho.frc_high,
            cr.mean_corr_true_sig, cr.total_bias_to_sig, cr.total_noise_reduction_db, sec
        );
        Ok((ho.whitened_mse_calibrated, ho.frc_overall))
    };

    let (mse_wbp, frc_wbp) = eval_arm("Arm1  WBP+flip", &wbp_full, &wbp_e, &wbp_o, t_wbp)?;
    let (mse_m0, frc_m0) = eval_arm("Arm2  M0(flip+Ci)", &m0_full, &m0_e, &m0_o, t_m0)?;
    let (mse_2d, frc_2d) = eval_arm("Arm3  2D-N2N(Metal)", &n2n_full, &n2n_e, &n2n_o, t_n2n)?;
    let (mse_3d, frc_3d) = eval_arm("Arm4  3D-UNet(base16)", &u3_full, &u3_e, &u3_o, t_u3)?;
    let _ = eval_arm("Arm5a M1-WBP(RawAvg)", &m1_wbp_raw, &m1_wbp_e, &m1_wbp_o, t_m1_raw)?;
    let (mse_sp, frc_sp) = eval_arm("Arm5b M1-WBP(1xRescale)", &m1_wbp_sp, &m1_wbp_e, &m1_wbp_o, t_m1_sp)?;
    let (mse_fg, frc_fg) = eval_arm("Arm5c M1-WBP(FoldGate)", &m1_wbp_fg, &m1_wbp_e, &m1_wbp_o, t_m1_fg)?;
    let _ = eval_arm("Arm5d M1-WBP(SpatialL2)", &m1_l2_fg, &m1_l2_e, &m1_l2_o, t_m1_l2)?;
    let (mse_xl, frc_xl) = eval_arm("Arm6  M1-xlin(RawAvg)", &m1_xlin_fg, &m1_xlin_e, &m1_xlin_o, t_m1_xlin)?;
    let _ = eval_arm("Arm7a SymKPN(RawAvg)", &sym_raw, &sym_e, &sym_o, t_sym_raw)?;
    let (mse_sc, frc_sc) = eval_arm("Arm7b SymKPN(CrossFold)", &sym_cross, &sym_e, &sym_o, t_sym_cross)?;
    let _ = eval_arm("Arm7c SymKPN(FoldKern)", &sym_fk, &sym_e, &sym_o, t_sym_fk)?;
    let (mse_ss, frc_ss) = eval_arm("Arm7d SymKPN(1xFull)", &sym_sp, &sym_e, &sym_o, t_sym_sp)?;
    let _ = eval_arm("Arm7e SymKPN(SpatialL2)", &sym_l2_cross, &sym_l2_e, &sym_l2_o, t_sym_l2)?;
    let (mse_sx, frc_sx) = eval_arm("Arm8  SymKPN-xlin(Ci+J)", &sym_xl_cross, &sym_xl_e, &sym_xl_o, t_sym_xl)?;
    let _ = eval_arm(&format!("Nest  M1+{lam:.2}*(U3D-M1)"), &nested_full, &nested_e, &nested_o, t_m1_fg + t_u3)?;

    let db = |base: f64, new: f64| 10.0 * (base / new.max(1e-12)).log10();
    println!("\n[Phase 1 Key Deltas (Strictly Held-Out Tilts)]");
    println!("  SymKPN(CrossFold) vs WBP    : {:+.3} dB MSE | ΔFRC = {:+.4}", db(mse_wbp, mse_sc), frc_sc - frc_wbp);
    println!("  SymKPN(CrossFold) vs M0     : {:+.3} dB MSE | ΔFRC = {:+.4}", db(mse_m0, mse_sc), frc_sc - frc_m0);
    println!("  SymKPN(CrossFold) vs 2D-N2N : {:+.3} dB MSE | ΔFRC = {:+.4}", db(mse_2d, mse_sc), frc_sc - frc_2d);
    println!("  SymKPN(CrossFold) vs 3D-UNet: {:+.3} dB MSE | ΔFRC = {:+.4}", db(mse_3d, mse_sc), frc_sc - frc_3d);
    println!("  SymKPN(1xFull)    vs 3D-UNet: {:+.3} dB MSE | ΔFRC = {:+.4}", db(mse_3d, mse_ss), frc_ss - frc_3d);
    println!("  SymKPN-xlin(Ci+J) vs 3D-UNet: {:+.3} dB MSE | ΔFRC = {:+.4}", db(mse_3d, mse_sx), frc_sx - frc_3d);
    println!("  M1-WBP(FoldGate)  vs 3D-UNet: {:+.3} dB MSE | ΔFRC = {:+.4} | M1-xlin={:+.3} dB / {:+.4} | 1xResc={:+.3} dB / {:+.4}",
        db(mse_3d, mse_fg), frc_fg - frc_3d, db(mse_3d, mse_xl), frc_xl - frc_3d, db(mse_3d, mse_sp), frc_sp - frc_3d);
    Ok(())
}

/// Gate 1c: Pure-Noise Null & High-Frequency Phase-Randomization Null comparing M_1 vs 3D U-Net.
fn run_nulls(tomo_json: &Path, bin: usize, nz: usize, steps: usize) -> Result<()> {
    let (dev, dev_label) = tifmrcview_lib::classify::device();
    println!("================ Phase 1 Gate 1c: Hallucination & Null Audits ================");
    println!("Device: {dev_label} | steps={steps}");

    let ld = load_split_dataset(tomo_json, bin, 5)?;
    let (w, h) = (ld.w, ld.h);
    let dims = [w, h, nz];
    let g_tr = recon::Geometry::new(w, nz, &ld.tr_angles, 0.0)?;
    let mut cfg_flip = PhysicsConfig::new(ld.ds.optics.kv, ld.ds.optics.cs_mm, ld.ds.optics.amplitude, ld.px_out);
    cfg_flip.ctf_amplitude = false;
    cfg_flip.highpass_cyc = 0.0;

    // -------- Test 1c-A: Pure WBP Noise Null (realistic correlated WBP noise, zero signal!) --------
    println!("\n[Test 1c-A: Pure Correlated WBP Noise Tomogram (Zero Signal)]");
    let mut rng = Rng(20261209);
    let nv = ld.tr_metas.len();
    let n_tr = nv * w * h;
    let stack_n1: Vec<f32> = (0..n_tr).map(|_| rng.gauss()).collect();
    let stack_n2: Vec<f32> = (0..n_tr).map(|_| rng.gauss()).collect();
    let wn1 = reconstruct_wbp_baseline(&stack_n1, w, h, &g_tr, &ld.tr_metas, &cfg_flip, false)?;
    let wn2 = reconstruct_wbp_baseline(&stack_n2, w, h, &g_tr, &ld.tr_metas, &cfg_flip, false)?;
    let wn_full: Vec<f32> = wn1.iter().zip(&wn2).map(|(&a, &b)| 0.5 * (a + b)).collect();
    let in_rms = rms(&wn_full);

    let m1_cfg = M1Config {
        cube: 64,
        width: 16,
        count: 64,
        steps,
        batch: 2,
        lr: 3e-3,
        loss_mode: LossMode::FisherWhitened,
        tilt_range: ld.tilt_range,
        seed: 77,
        ..Default::default()
    };
    let m1_null = train_m1(&dev, &[&wn1, &wn2], dims, &m1_cfg)?;
    let m1_null_out = apply_m1_full_dose(&dev, &m1_null, &[&wn1, &wn2], dims, DoseRescaleMode::RawFoldAvg)?;
    let m1_null_e = apply_m1_single(&dev, &m1_null, &wn1, dims, None)?;
    let m1_null_o = apply_m1_single(&dev, &m1_null, &wn2, dims, None)?;
    let m1_ratio = rms(&m1_null_out) / in_rms.max(1e-12);
    let (_, _, _, m1_fsc) = radial_3d_fsc(&m1_null_e, &m1_null_o, dims);

    let sym_cfg = SymConfig {
        cube: 64,
        width: 24,
        count: 64,
        steps,
        batch: 2,
        lr: 2e-3,
        loss_mode: LossMode::FisherWhitened,
        tilt_range: ld.tilt_range,
        seed: 77,
        ..Default::default()
    };
    let sym_null = train_sym(&dev, &[&wn1, &wn2], dims, &sym_cfg)?;
    let sym_null_out = apply_sym_full_dose(&dev, &sym_null, &[&wn1, &wn2], dims, SymInferMode::CrossFold)?;
    let sym_null_e = apply_sym_single(&dev, &sym_null, &wn1, dims)?;
    let sym_null_o = apply_sym_single(&dev, &sym_null, &wn2, dims)?;
    let sym_ratio = rms(&sym_null_out) / in_rms.max(1e-12);
    let (_, _, _, sym_fsc) = radial_3d_fsc(&sym_null_e, &sym_null_o, dims);

    let (u3_null_out, u3_null_e, u3_null_o, _) =
        run_unet3d_denoise_baseline(&dev, &[&wn1, &wn2], dims, 64, steps, 77)?;
    let u3_ratio = rms(&u3_null_out) / in_rms.max(1e-12);
    let (_, _, _, u3_fsc) = radial_3d_fsc(&u3_null_e, &u3_null_o, dims);

    println!(
        "  M_1 (88k)     : zero_sig={} | best_step={} | out_rms/in_rms = {:6.2}% (PASS<5%: {}) | spurious_FSC = {:+.4}",
        m1_null.report.zero_signal_detected, m1_null.report.best_step, m1_ratio * 100.0, m1_ratio < 0.05, m1_fsc
    );
    println!(
        "  SymKPN (156k) : zero_sig={} | best_step={} | out_rms/in_rms = {:6.2}% (PASS<5%: {}) | spurious_FSC = {:+.4}",
        sym_null.report.zero_signal_detected, sym_null.report.best_step, sym_ratio * 100.0, sym_ratio < 0.05, sym_fsc
    );
    println!(
        "  3D-UNet(base16): out_rms/in_rms = {:6.2}% (PASS<5%: {}) | spurious_FSC = {:+.4}",
        u3_ratio * 100.0, u3_ratio < 0.05, u3_fsc
    );

    // -------- Test 1c-B: High-Frequency Phase-Randomization Null on Real Tomogram --------
    println!("\n[Test 1c-B: High-Frequency Phase-Randomization Null (r > 0.25 cyc/px on Real Data)]");
    let wbp_e = reconstruct_wbp_baseline(&ld.tr_e, w, h, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
    let wbp_o = reconstruct_wbp_baseline(&ld.tr_o, w, h, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
    let wbp_full: Vec<f32> = wbp_e.iter().zip(&wbp_o).map(|(&a, &b)| 0.5 * (a + b)).collect();

    let randomize_hi = |vol: &[f32], seed: u64| -> Vec<f32> {
        let [nw, nh, nd] = [w.next_power_of_two(), h.next_power_of_two(), nz.next_power_of_two()];
        let mut re = vec![0.0f32; nd * nh * nw];
        let mut im = vec![0.0f32; nd * nh * nw];
        for z in 0..nz {
            for y in 0..h {
                re[(z * nh + y) * nw..(z * nh + y) * nw + w].copy_from_slice(&vol[(z * h + y) * w..(z * h + y + 1) * w]);
            }
        }
        fft3_rect(&mut re, &mut im, [nw, nh, nd], false);
        let mut r = Rng(seed | 1);
        let freq = |i: usize, n: usize| if i <= n / 2 { i as f64 / n as f64 } else { (i as f64 - n as f64) / n as f64 };
        for kz in 0..nd {
            let nkz = (nd - kz) % nd;
            let fz = freq(kz, nd);
            for ky in 0..nh {
                let nky = (nh - ky) % nh;
                let fy = freq(ky, nh);
                for kx in 0..nw {
                    let nkx = (nw - kx) % nw;
                    let idx = (kz * nh + ky) * nw + kx;
                    let nidx = (nkz * nh + nky) * nw + nkx;
                    if idx > nidx {
                        continue;
                    }
                    let fx = freq(kx, nw);
                    if (fx * fx + fy * fy + fz * fz).sqrt() > 0.25 {
                        let phi = r.uniform() * std::f64::consts::TAU;
                        let (cp, sp) = (phi.cos(), phi.sin());
                        let (a, b) = (re[idx] as f64, im[idx] as f64);
                        let nr = (a * cp - b * sp) as f32;
                        let ni = (a * sp + b * cp) as f32;
                        re[idx] = nr;
                        im[idx] = ni;
                        if idx != nidx {
                            re[nidx] = nr;
                            im[nidx] = -ni;
                        } else {
                            im[idx] = 0.0;
                        }
                    }
                }
            }
        }
        fft3_rect(&mut re, &mut im, [nw, nh, nd], true);
        let mut out = vec![0.0f32; nz * h * w];
        for z in 0..nz {
            for y in 0..h {
                out[(z * h + y) * w..(z * h + y + 1) * w].copy_from_slice(&re[(z * nh + y) * nw..(z * nh + y) * nw + w]);
            }
        }
        out
    };

    let pr_e = randomize_hi(&wbp_e, 11111);
    let pr_o = randomize_hi(&wbp_o, 22222);
    let (in_lo, in_mid, in_hi, _) = radial_3d_fsc(&pr_e, &pr_o, dims);
    println!("  Input phase-rand halves cross-FSC : lo={in_lo:+.4}, mid={in_mid:+.4}, hi(r>0.25)={in_hi:+.4}");

    let m1_pr = train_m1(&dev, &[&pr_e, &pr_o], dims, &m1_cfg)?;
    let m1_pr_full = apply_m1_full_dose(&dev, &m1_pr, &[&pr_e, &pr_o], dims, DoseRescaleMode::RawFoldAvg)?;
    let m1_pr_e = apply_m1_single(&dev, &m1_pr, &pr_e, dims, None)?;
    let m1_pr_o = apply_m1_single(&dev, &m1_pr, &pr_o, dims, None)?;
    let (m1_lo, m1_mid, m1_hi, _) = radial_3d_fsc(&m1_pr_e, &m1_pr_o, dims);
    let (m1_vs_real_lo, _, m1_vs_real_hi, _) = radial_3d_fsc(&m1_pr_full, &wbp_full, dims);

    let sym_pr = train_sym(&dev, &[&pr_e, &pr_o], dims, &sym_cfg)?;
    let sym_pr_full = apply_sym_full_dose(&dev, &sym_pr, &[&pr_e, &pr_o], dims, SymInferMode::CrossFold)?;
    let sym_pr_e = apply_sym_single(&dev, &sym_pr, &pr_e, dims)?;
    let sym_pr_o = apply_sym_single(&dev, &sym_pr, &pr_o, dims)?;
    let (sym_lo, sym_mid, sym_hi, _) = radial_3d_fsc(&sym_pr_e, &sym_pr_o, dims);
    let (sym_vs_real_lo, _, sym_vs_real_hi, _) = radial_3d_fsc(&sym_pr_full, &wbp_full, dims);

    let (u3_pr_full, u3_pr_e, u3_pr_o, _) =
        run_unet3d_denoise_baseline(&dev, &[&pr_e, &pr_o], dims, 64, steps, 77)?;
    let (u3_lo, u3_mid, u3_hi, _) = radial_3d_fsc(&u3_pr_e, &u3_pr_o, dims);
    let (u3_vs_real_lo, _, u3_vs_real_hi, _) = radial_3d_fsc(&u3_pr_full, &wbp_full, dims);

    println!("  M_1 (88k)     : cross-FSC lo={m1_lo:+.4} mid={m1_mid:+.4} hi={m1_hi:+.4} | vs_orig lo={m1_vs_real_lo:+.4} hi={m1_vs_real_hi:+.4}");
    println!("  SymKPN (156k) : cross-FSC lo={sym_lo:+.4} mid={sym_mid:+.4} hi={sym_hi:+.4} | vs_orig lo={sym_vs_real_lo:+.4} hi={sym_vs_real_hi:+.4}");
    println!("  3D-UNet(base16): cross-FSC lo={u3_lo:+.4} mid={u3_mid:+.4} hi={u3_hi:+.4} | vs_orig lo={u3_vs_real_lo:+.4} hi={u3_vs_real_hi:+.4}");
    Ok(())
}

#[derive(Deserialize)]
struct MotionSeriesFile {
    shape: [usize; 3],
    records: Vec<MotionSeriesRec>,
}
#[derive(Deserialize)]
struct MotionSeriesRec {
    section: Option<usize>,
    movie: String,
    #[serde(default)]
    skipped: Option<serde_json::Value>,
    result: Option<MotionRecResult>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct MotionRecResult {
    global: Vec<[f64; 2]>,
    group_counts: Vec<usize>,
}

/// Resamples a single `[h_raw][w_raw]` tilt plane with `tomo::output::aligned`'s exact affine box integration.
fn align_plane(src: &[f32], src_w: usize, src_h: usize, a: &Alignment, v: &tifmrcview_lib::tomo::View, bin: usize) -> Vec<f32> {
    let (w, h) = (src_w / bin, src_h / bin);
    let r = geometry::rotation(a.axis + v.rotation);
    let mean = (src.iter().map(|&x| x as f64).sum::<f64>() / src.len() as f64) as f32;
    let fill = |x: f64, y: f64| {
        if x < 0.0 || y < 0.0 || x > (src_w - 1) as f64 || y > (src_h - 1) as f64 {
            mean
        } else {
            track::sample(src, src_w, src_h, x, y)
        }
    };
    let mut plane = vec![0.0f32; w * h];
    plane.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for dy in 0..bin {
                for dx in 0..bin {
                    let u = (x * bin + dx) as f64 + (src_w - w * bin) as f64 / 2.0 - (src_w - 1) as f64 / 2.0;
                    let vv = (y * bin + dy) as f64 + (src_h - h * bin) as f64 / 2.0 - (src_h - 1) as f64 / 2.0;
                    let sx = v.mag * (r[0][0] * u + r[0][1] * vv) + v.shift[0] + (src_w - 1) as f64 / 2.0;
                    let sy = v.mag * (r[1][0] * u + r[1][1] * vv) + v.shift[1] + (src_h - 1) as f64 / 2.0;
                    sum += fill(sx, sy);
                }
            }
            *o = sum / (bin * bin) as f32;
        }
    });
    plane
}

/// Gate 1a: Real Falcon 4i EER K=16 Binomial thinning + 100% / 50% / 25% dose titration!
fn run_eer_kfold(
    tomo_json: &Path,
    motion_json: &Path,
    eer_dir: &Path,
    bin: usize,
    nz: usize,
    steps: usize,
    cache_path: Option<&Path>,
) -> Result<()> {
    const K_SUB: usize = 16;
    let (dev, dev_label) = tifmrcview_lib::classify::device();
    println!("================ Phase 1 Gate 1a: Real Falcon 4i EER K=16 Dose Titration ================");
    println!("Device: {dev_label} | bin={bin}, Z={nz}, steps={steps}");

    let ds: Dataset = serde_json::from_str(&std::fs::read_to_string(tomo_json)?)?;
    let a = ds.alignment.as_ref().context("tomo.json missing alignment")?;
    let ctf = ds.ctf.as_ref().context("tomo.json missing ctf")?;
    let ms: MotionSeriesFile = serde_json::from_str(&std::fs::read_to_string(motion_json)?)?;
    let [src_w, src_h, _] = ms.shape;
    let (w, h) = (src_w / bin, src_h / bin);
    let kept: Vec<&tifmrcview_lib::tomo::View> = a.views.iter().filter(|v| !v.excluded).collect();
    let nv_all = kept.len();
    let px_raw = ds.optics.pixel_a.unwrap_or(7.626);
    let px_out = px_raw * bin as f64;

    // Load or build the `[K_SUB][nv_all][h][w]` aligned Poisson-thinned stacks!
    let expected_floats = K_SUB * nv_all * w * h;
    let stacks_k16: Vec<Vec<f32>> = if let Some(cp) = cache_path.filter(|p| p.exists()) {
        let bytes = std::fs::read(cp)?;
        if bytes.len() == expected_floats * 4 {
            println!("  Loaded cached K={K_SUB} aligned stacks from {} ({:.1} MB)", cp.display(), bytes.len() as f64 / 1e6);
            let flat: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            flat.chunks(nv_all * w * h).map(|s| s.to_vec()).collect()
        } else {
            bail!("cache file {} size mismatch ({} vs {})", cp.display(), bytes.len(), expected_floats * 4);
        }
    } else {
        let t0 = Instant::now();
        println!("  Decoding & thinning {nv_all} real Falcon 4i EER movies into K={K_SUB} Poisson-exact aligned stacks...");
        // Map file_index (= section in sorted MRC stack) -> MotionSeriesRec
        let mut by_sec = std::collections::HashMap::new();
        for rec in &ms.records {
            if rec.skipped.is_none() && rec.result.is_some() {
                if let Some(sec) = rec.section {
                    by_sec.insert(sec, rec);
                }
            }
        }
        let mut out_k: Vec<Vec<f32>> = (0..K_SUB).map(|_| vec![0.0f32; nv_all * w * h]).collect();
        for (vi, v) in kept.iter().enumerate() {
            let rec = by_sec
                .get(&v.file_index)
                .with_context(|| format!("missing motion-series record for section={}", v.file_index))?;
            let res = rec.result.as_ref().unwrap();
            let movie_name = Path::new(&rec.movie).file_name().context("bad movie filename")?;
            let eer_path = eer_dir.join(movie_name);
            let eer = Eer::open(&eer_path).with_context(|| format!("open {}", eer_path.display()))?;
            let eer_bin = (eer.w / src_w).max(1);
            let seed = 0xC0FFEE_0000_u64 ^ (v.file_index as u64).wrapping_mul(0x9E37_79B9);
            let (buckets, ow, oh) = eer.thin_kfold_shifted_binned(&res.group_counts, &res.global, eer_bin, K_SUB, seed)?;
            if ow != src_w || oh != src_h {
                bail!("EER thinned size {ow}x{oh} != expected {src_w}x{src_h}");
            }
            for k in 0..K_SUB {
                let plane = align_plane(&buckets[k], src_w, src_h, a, v, bin);
                out_k[k][vi * w * h..(vi + 1) * w * h].copy_from_slice(&plane);
            }
            if (vi + 1) % 10 == 0 || vi + 1 == nv_all {
                eprintln!("    processed {}/{nv_all} tilts ({:.1}s)", vi + 1, t0.elapsed().as_secs_f64());
            }
        }
        // Verify exact alignment & orientation parity against existing full stack!
        if !ds.stack.is_empty() && Path::new(&ds.stack).exists() {
            let img_ref = OpenImage::new(1, formats::open(Path::new(&ds.stack))?, 256 << 20);
            let (ref_aligned, rw, rh, _) = output::aligned(&img_ref, a, bin, 0, 0, &|_, _| {})?;
            if rw == w && rh == h {
                let mut sum_k = vec![0.0f32; nv_all * w * h];
                for s in &out_k {
                    for (dst, &v) in sum_k.iter_mut().zip(s) { *dst += v; }
                }
                let cc = pearson_cc(&sum_k, &ref_aligned);
                println!("  Parity check vs existing full aligned MRC: Pearson CC = {cc:.5} (PASS>0.98: {})", cc > 0.98);
            }
        }
        if let Some(cp) = cache_path {
            let mut bytes = Vec::with_capacity(expected_floats * 4);
            for s in &out_k {
                for &v in s {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            std::fs::write(cp, &bytes)?;
            println!("  Cached K={K_SUB} aligned stacks to {} ({:.1} MB)", cp.display(), bytes.len() as f64 / 1e6);
        }
        out_k
    };

    // Build tilt metadata & train/held-out split (same stride=5 as Phase 0!).
    let metas_all: Vec<TiltMeta> = kept
        .iter()
        .map(|v| {
            let psi = 90.0 - (a.axis + v.rotation);
            if let Some(f) = ctf.tilts.iter().find(|f| f.z == v.file_index) {
                TiltMeta {
                    angle_deg: v.refined(),
                    df1_a: f.df1,
                    df2_a: f.df2,
                    angle_rad: (f.angle - psi).to_radians(),
                    gradient: ctf.gradient,
                    pre_dose: 0.0,
                    tilt_dose: 0.0,
                    transmission: 1.0,
                }
            } else {
                TiltMeta::simple(v.refined(), 30000.0)
            }
        })
        .collect();
    let angles_all: Vec<f64> = metas_all.iter().map(|m| m.angle_deg).collect();
    let mut train_idx = Vec::new();
    let mut held_idx = Vec::new();
    for i in 0..nv_all {
        if i > 0 && i + 1 < nv_all && (i % 5 == 2) {
            held_idx.push(i);
        } else {
            train_idx.push(i);
        }
    }
    let slice_views = |stack: &[f32], idxs: &[usize]| -> Vec<f32> {
        let mut out = Vec::with_capacity(idxs.len() * w * h);
        for &i in idxs {
            out.extend_from_slice(&stack[i * w * h..(i + 1) * w * h]);
        }
        out
    };
    let sum_sub = |range: std::ops::Range<usize>| -> Vec<f32> {
        let len = nv_all * w * h;
        let mut out = vec![0.0f32; len];
        let inv = 1.0 / (range.end - range.start) as f32;
        for k in range {
            for (d, &v) in out.iter_mut().zip(&stacks_k16[k]) { *d += v * inv; }
        }
        out
    };

    // Full-dose held-out tilts for unbiased held-out evaluation!
    let full_e = slice_views(&sum_sub(0..8), &held_idx);
    let full_o = slice_views(&sum_sub(8..16), &held_idx);
    let he_full: Vec<f32> = full_e.iter().zip(&full_o).map(|(&x, &y)| 0.5 * (x + y)).collect();
    let he_metas: Vec<TiltMeta> = held_idx.iter().map(|&i| metas_all[i].clone()).collect();
    let tr_angles: Vec<f64> = train_idx.iter().map(|&i| angles_all[i]).collect();
    let tr_metas: Vec<TiltMeta> = train_idx.iter().map(|&i| metas_all[i].clone()).collect();
    let mut diffs: Vec<f64> = angles_all.windows(2).map(|x| (x[1] - x[0]).abs()).filter(|&d| d > 1e-4).collect();
    diffs.sort_by(f64::total_cmp);
    let med_dtheta = diffs.get(diffs.len() / 2).copied().unwrap_or(2.0);
    let tilt_range = [
        tr_angles.iter().copied().fold(f64::INFINITY, f64::min) as f32,
        tr_angles.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32,
    ];

    let g_tr = recon::Geometry::new(w, nz, &tr_angles, 0.0)?;
    let mut cfg_flip = PhysicsConfig::new(ds.optics.kv, ds.optics.cs_mm, ds.optics.amplitude, px_out);
    cfg_flip.ctf_amplitude = false;
    cfg_flip.highpass_cyc = 0.0;
    let he_noise = estimate_tilt_noise(&full_e, Some(&full_o), w, h, he_metas.len(), 32, NoiseMode::HalfDiffRadial, None)?;
    let dims = [w, h, nz];

    // Run 3 real dose levels: 100% (16/16), 50% (8/16, independent 50% ref!), 25% (4/16, independent 75% ref!).
    let dose_configs: &[(&str, usize, Option<std::ops::Range<usize>>)] = &[
        ("100% dose (16/16)", 16, None),
        (" 50% dose ( 8/16)", 8, Some(8..16)),
        (" 25% dose ( 4/16)", 4, Some(4..16)),
    ];

    for &(label, n_use, ref ref_range) in dose_configs {
        println!("\n-------------------- {label} --------------------");
        // Build 4 independent folds (each uses `n_use / 4` thinned sub-streams) and 2 independent halves.
        let per_q = n_use / 4;
        let q_vols: Vec<Vec<f32>> = (0..4)
            .map(|q| {
                let st = slice_views(&sum_sub(q * per_q..(q + 1) * per_q), &train_idx);
                reconstruct_wbp_baseline(&st, w, h, &g_tr, &tr_metas, &cfg_flip, true)
            })
            .collect::<Result<Vec<_>>>()?;
        let h0: Vec<f32> = q_vols[0].iter().zip(&q_vols[1]).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let h1: Vec<f32> = q_vols[2].iter().zip(&q_vols[3]).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let wbp_dose: Vec<f32> = h0.iter().zip(&h1).map(|(&a, &b)| 0.5 * (a + b)).collect();

        // Independent high-dose 3D reference tomogram (strictly disjoint electron events!).
        let ref_vol: Option<Vec<f32>> = match ref_range {
            Some(rr) => {
                let st = slice_views(&sum_sub(rr.clone()), &train_idx);
                Some(reconstruct_wbp_baseline(&st, w, h, &g_tr, &tr_metas, &cfg_flip, true)?)
            }
            None => None,
        };

        let m1_cfg = M1Config {
            cube: 64,
            width: 16,
            count: 96,
            steps,
            batch: 2,
            lr: 3e-3,
            loss_mode: LossMode::FisherWhitened,
            tilt_range,
            seed: 42,
            ..Default::default()
        };

        let q_refs: Vec<&[f32]> = q_vols.iter().map(|v| v.as_slice()).collect();
        let sym_cfg = SymConfig {
            cube: 64,
            width: 24,
            count: 96,
            steps,
            batch: 2,
            lr: 2e-3,
            loss_mode: LossMode::FisherWhitened,
            tilt_range,
            seed: 42,
            ..Default::default()
        };

        // 1. SymKPN-3D (K=2, 1->1)
        let t = Instant::now();
        let sym_k2 = train_sym(&dev, &[&h0, &h1], dims, &sym_cfg)?;
        let out_sym_k2_raw = apply_sym_full_dose(&dev, &sym_k2, &[&h0, &h1], dims, SymInferMode::RawFoldAvg)?;
        let out_sym_k2_cr = apply_sym_full_dose(&dev, &sym_k2, &[&h0, &h1], dims, SymInferMode::CrossFold)?;
        let t_sym_k2 = t.elapsed().as_secs_f64();

        // 2. SymKPN-3D (K=4, rotating 3->1!)
        let t = Instant::now();
        let sym_k4 = train_sym(&dev, &q_refs, dims, &sym_cfg)?;
        let out_sym_k4_raw = apply_sym_full_dose(&dev, &sym_k4, &q_refs, dims, SymInferMode::RawFoldAvg)?;
        let out_sym_k4_cr = apply_sym_full_dose(&dev, &sym_k4, &q_refs, dims, SymInferMode::CrossFold)?;
        let t_sym_k4 = t.elapsed().as_secs_f64();

        // 3. M_1 (K=2 & K=4)
        let t = Instant::now();
        let m1_k2 = train_m1(&dev, &[&h0, &h1], dims, &m1_cfg)?;
        let out_m1_k2 = apply_m1_full_dose(&dev, &m1_k2, &[&h0, &h1], dims, DoseRescaleMode::RawFoldAvg)?;
        let t_k2 = t.elapsed().as_secs_f64();

        let t = Instant::now();
        let m1_k4 = train_m1(&dev, &q_refs, dims, &m1_cfg)?;
        let out_m1_k4 = apply_m1_full_dose(&dev, &m1_k4, &q_refs, dims, DoseRescaleMode::RawFoldAvg)?;
        let t_k4 = t.elapsed().as_secs_f64();

        // 4. 3D U-Net N2N (K=2 & K=4 baseline)
        let (out_u3_k2, _, _, t_u3_k2) =
            run_unet3d_denoise_baseline(&dev, &[&h0, &h1], dims, 64, steps, 42)?;
        let (out_u3_k4, _, _, t_u3_k4) =
            run_unet3d_denoise_baseline(&dev, &q_refs, dims, 64, steps, 42)?;

        let eval_row = |name: &str, vol: &[f32], sec: f64| -> Result<()> {
            let ho = eval_heldout_tilts(vol, dims, &he_full, &he_metas, &he_noise, &cfg_flip, 0.0, med_dtheta)?;
            let ref_str = if let Some(rv) = &ref_vol {
                let cc = pearson_cc(vol, rv);
                let (fl, fm, fh, fa) = radial_3d_fsc(vol, rv, dims);
                format!(" | Ref3D CC={cc:.4} FSC={fa:.4} (lo={fl:.4}, mid={fm:.4}, hi={fh:.4})")
            } else {
                String::new()
            };
            println!(
                "  {:<24} | HO_MSE={:.5} | HO_FRC={:.4} (ov={:.4}, mid={:.4}, hi={:.4}){ref_str} | {:4.1}s",
                name, ho.whitened_mse_calibrated, ho.frc_overall, ho.frc_overlap, ho.frc_mid, ho.frc_high, sec
            );
            Ok(())
        };

        eval_row("WBP+flip (raw dose)", &wbp_dose, 0.0)?;
        eval_row("3D-UNet (K=2, 1->1)", &out_u3_k2, t_u3_k2)?;
        eval_row("3D-UNet (K=4, 3->1)", &out_u3_k4, t_u3_k4)?;
        eval_row("M1 (K=2, RawAvg)", &out_m1_k2, t_k2)?;
        eval_row("M1 (K=4, RawAvg)", &out_m1_k4, t_k4)?;
        eval_row("SymKPN (K=2, RawAvg)", &out_sym_k2_raw, t_sym_k2)?;
        eval_row("SymKPN (K=2, CrossFold)", &out_sym_k2_cr, t_sym_k2)?;
        eval_row("SymKPN (K=4, RawAvg)", &out_sym_k4_raw, t_sym_k4)?;
        eval_row("SymKPN (K=4, CrossFold)", &out_sym_k4_cr, t_sym_k4)?;
    }
    Ok(())
}

/// Risk-gated nested handoff `M_1 + lambda * R_phi` with TifMrcView's `wedge::train_halves_and_apply`.
fn run_nested(tomo_json: &Path, bin: usize, nz: usize, steps: usize) -> Result<()> {
    let (dev, dev_label) = tifmrcview_lib::classify::device();
    println!("================ Phase 1 Nested M_1 + lambda * R_phi Wedge Handoff ================");
    println!("Device: {dev_label} | Dataset: {} | bin={bin}, Z={nz}, steps={steps}", tomo_json.display());

    let ld = load_split_dataset(tomo_json, bin, 5)?;
    let (w, h) = (ld.w, ld.h);
    let dims = [w, h, nz];
    let g_tr = recon::Geometry::new(w, nz, &ld.tr_angles, 0.0)?;
    let mut cfg_flip = PhysicsConfig::new(ld.ds.optics.kv, ld.ds.optics.cs_mm, ld.ds.optics.amplitude, ld.px_out);
    cfg_flip.ctf_amplitude = false;
    cfg_flip.highpass_cyc = 0.0;
    let he_noise = estimate_tilt_noise(&ld.he_e, Some(&ld.he_o), w, h, ld.he_metas.len(), 32, NoiseMode::HalfDiffRadial, None)?;

    let wbp_e = reconstruct_wbp_baseline(&ld.tr_e, w, h, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
    let wbp_o = reconstruct_wbp_baseline(&ld.tr_o, w, h, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
    let tilts_f32: Vec<f32> = ld.tr_angles.iter().map(|&a| a as f32).collect();

    // 1. Train M_1 on WBP halves
    let m1_cfg = M1Config {
        cube: 64,
        width: 16,
        count: 96,
        steps,
        batch: 2,
        lr: 3e-3,
        loss_mode: LossMode::FisherWhitened,
        tilt_range: ld.tilt_range,
        seed: 42,
        ..Default::default()
    };
    let m1 = train_m1(&dev, &[&wbp_e, &wbp_o], dims, &m1_cfg)?;
    let m1_e = apply_m1_single(&dev, &m1, &wbp_e, dims, None)?;
    let m1_o = apply_m1_single(&dev, &m1, &wbp_o, dims, None)?;
    let m1_full = apply_m1_full_dose(&dev, &m1, &[&wbp_e, &wbp_o], dims, DoseRescaleMode::RawFoldAvg)?;
    eprintln!("  [nested] M_1 done in {:.1}s", m1.report.elapsed_sec);

    let sym_cfg = SymConfig {
        cube: 64,
        width: 24,
        count: 96,
        steps,
        batch: 2,
        lr: 2e-3,
        loss_mode: LossMode::FisherWhitened,
        tilt_range: ld.tilt_range,
        seed: 42,
        ..Default::default()
    };
    let sym = train_sym(&dev, &[&wbp_e, &wbp_o], dims, &sym_cfg)?;
    let sym_e = apply_sym_single(&dev, &sym, &wbp_e, dims)?;
    let sym_o = apply_sym_single(&dev, &sym, &wbp_o, dims)?;
    let sym_full = apply_sym_full_dose(&dev, &sym, &[&wbp_e, &wbp_o], dims, SymInferMode::CrossFold)?;
    eprintln!("  [nested] SymKPN done in {:.1}s", sym.report.elapsed_sec);

    // 2. Run wedge.rs on raw halves vs M_1-denoised halves vs SymKPN-denoised halves!
    // Note: train_halves_and_apply stacks both halves into `2 * batch`, so `batch=1, base=16`
    // matches `2 × 16 × 64³` safely within macOS Metal GPU watchdog limits!
    let wcfg = WedgeCfg {
        cube: 64,
        count: 64,
        iterations: 1,
        steps: steps.min(120),
        batch: 1,
        base: 16,
        levels: 3,
        lr: 4e-4,
        seed: 42,
        ..Default::default()
    };
    let t = Instant::now();
    let wedge_raw = wedge::train_halves_and_apply(&dev, &wbp_e, &wbp_o, dims, &tilts_f32, &wcfg, |_| {})?;
    let t_w_raw = t.elapsed().as_secs_f64();
    eprintln!("  [nested] Wedge3D(raw) done in {t_w_raw:.1}s");

    let t = Instant::now();
    let wedge_on_m1 = wedge::train_halves_and_apply(&dev, &m1_e, &m1_o, dims, &tilts_f32, &wcfg, |_| {})?;
    let t_w_m1 = t.elapsed().as_secs_f64();
    eprintln!("  [nested] Wedge3D(on M_1) done in {t_w_m1:.1}s");

    let t = Instant::now();
    let wedge_on_sym = wedge::train_halves_and_apply(&dev, &sym_e, &sym_o, dims, &tilts_f32, &wcfg, |_| {})?;
    let t_w_sym = t.elapsed().as_secs_f64();
    eprintln!("  [nested] Wedge3D(on SymKPN) done in {t_w_sym:.1}s");

    // Risk-gated nested blend `M_1 + lambda * (wedge_raw - M_1)` using unbiased cross-half risk
    let (_, rep_e) = select_nested_lambda(&m1_e, &wedge_raw, &wbp_o)?;
    let (_, rep_o) = select_nested_lambda(&m1_o, &wedge_raw, &wbp_e)?;
    let lam = 0.5 * (rep_e.lambda_opt + rep_o.lambda_opt);
    let nested_vol: Vec<f32> = m1_full
        .iter()
        .zip(&wedge_raw)
        .map(|(&m, &wv)| ((1.0 - lam) * m as f64 + lam * wv as f64) as f32)
        .collect();

    let (_, rep_se) = select_nested_lambda(&sym_e, &wedge_raw, &wbp_o)?;
    let (_, rep_so) = select_nested_lambda(&sym_o, &wedge_raw, &wbp_e)?;
    let lam_s = 0.5 * (rep_se.lambda_opt + rep_so.lambda_opt);
    let nested_sym: Vec<f32> = sym_full
        .iter()
        .zip(&wedge_raw)
        .map(|(&m, &wv)| ((1.0 - lam_s) * m as f64 + lam_s * wv as f64) as f32)
        .collect();

    let wbp_full: Vec<f32> = wbp_e.iter().zip(&wbp_o).map(|(&a, &b)| 0.5 * (a + b)).collect();
    let show = |name: &str, vol: &[f32], sec: f64| -> Result<()> {
        let ho = eval_heldout_tilts(vol, dims, &ld.he_full, &ld.he_metas, &he_noise, &cfg_flip, 0.0, ld.med_dtheta)?;
        println!(
            "  {:<30} | MSE={:.5} | FRC={:.4} (ov={:.4}, mid={:.4}, hi={:.4}) | {:.1}s",
            name, ho.whitened_mse_calibrated, ho.frc_overall, ho.frc_overlap, ho.frc_mid, ho.frc_high, sec
        );
        Ok(())
    };
    show("WBP+flip (baseline)", &wbp_full, 0.0)?;
    show("M1 (RawAvg)", &m1_full, m1.report.elapsed_sec)?;
    show("SymKPN (CrossFold)", &sym_full, sym.report.elapsed_sec)?;
    show("Wedge3D (on raw halves)", &wedge_raw, t_w_raw)?;
    show("Wedge3D (on M1 halves)", &wedge_on_m1, t_w_m1)?;
    show("Wedge3D (on SymKPN halves)", &wedge_on_sym, t_w_sym)?;
    show(&format!("Nested M1+{lam:.2}*(Wedge-M1)"), &nested_vol, t_w_raw)?;
    show(&format!("Nested Sym+{lam_s:.2}*(Wedge-Sym)"), &nested_sym, t_w_raw)?;
    Ok(())
}
