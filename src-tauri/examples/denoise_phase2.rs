//! Phase 2 Cryo-ET Denoising Unified Architecture, Physical Validation & Visual Export Suite:
//!
//! 1. `icosym_bench <tomo.json> [bin=4] [nz=96] [steps=200]`
//!    Benchmarks unified `IcoSym-3D` (~68k params, TemperedFisher + CrossFold + RH-Guard)
//!    on WBP and physics-coupled `x_lin (C_i^{-1} + J_exact)` + logs learned SNR-adaptive `alpha`.
//!
//! 2. `rh_null <tomo.json> [bin=4] [nz=96] [steps=150]`
//!    Verifies `IcoSym-3D` on Pure WBP Noise (Test 1c-A) AND High-Frequency Phase-Randomization
//!    Null (`r > 0.25 cyc/px`, Test 1c-B) BEFORE vs AFTER the 3.5σ Rosenthal–Henderson Raw-FSC
//!    Spectral Guard (`apply_rh_fsc_guard`).
//!
//! 3. `eer_icosym <tomo.json> <nav43_k16_cache.bin> [bin=8] [nz=96] [steps=150]`
//!    Evaluates unified `IcoSym-3D` (`K=2` & `K=4, 3->1`) across `100% / 50% / 25%` real Falcon 4i
//!    electron dose from the cached `K=16` Poisson-thinned aligned stacks, logging learned `alpha`.
//!
//! 4. `ts01_kfold <tomo.json> <motion-series.json> <raw_dir> [bin=4] [nz=96] [steps=150] [cache_bin]`
//!    Decodes 41 real 8-frame K2 movies of `EMPIAR-10164 TS_01`, applies exact motion-series shifts,
//!    verifies `Pearson CC > 0.98` vs `TS_01.mrc`, and benchmarks `K=4` serpentine vs `K=2` at
//!    `100%` and `50%` dose (with 100% independent 50%-dose 3D reference + held-out tilts).
//!
//! 5. `fine_ctf <tomo.json> [bin=2] [nz=96] [crop=256] [steps=150]`
//!    Fine-sampling `TS_01` (`bin=2 -> 10.80 Å/px`, real Thon-ring zeros INSIDE Nyquist!):
//!    tests Gate 0a across Thon oscillations and compares `WBP+flip`, `M_0(flip+Ci)`,
//!    `M_0(amp+3D-CTF+Ci)`, `3D-UNet`, `IcoSym-3D(WBP)` and `IcoSym-3D(x_lin+3D-CTF)`.
//!
//! 6. `nested_fixed <tomo.json> [bin=4] [nz=96] [steps=150]`
//!    Strictly unbiased single-half `select_nested_lambda` (`apply(wedge_net, wbp_e)` vs `icosym_e`
//!    evaluated against independent `wbp_o`) on real tomograms AND a pure-noise control (`lambda* == 0`).
//!
//! 7. `export_slices <out_dir> <ts01.tomo.json> <nav43.tomo.json> <nav43_k16_cache.bin> [steps=150]`
//!    Exports raw float32 central XY (`z=nz/2`) & XZ (`y=h/2`) slices + JSON metadata for
//!    publication-grade visual comparison panels and residual maps.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use burn::module::Module;
use burn::optim::GradientsParams;
use burn::tensor::{Device, Tensor, TensorData};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use tifmrcview_lib::conv_grad::adamw;
use tifmrcview_lib::denoise_icosym::{
    apply_icosym_full_dose, apply_icosym_single, apply_icosym_zeroshot,
    apply_icosym_zeroshot_single, apply_rh_fsc_guard, train_icosym, IcoSymConfig, IcoSymInferMode,
};
use tifmrcview_lib::denoise_learn::{fit, Fitting, Img, Learned, Mode, TrainConfig as N2nConfig};
use tifmrcview_lib::denoise_m1::{
    apply_m1_full_dose, apply_m1_single, build_taper_3d, select_nested_lambda, standardize_folds,
    train_m1, DoseRescaleMode, LossMode, M1Config,
};
use tifmrcview_lib::denoise_sym::{apply_sym_full_dose, train_sym, SymConfig, SymInferMode};
use tifmrcview_lib::formats;
use tifmrcview_lib::image::OpenImage;
use tifmrcview_lib::tomo::dataset::Dataset;
use tifmrcview_lib::tomo::physics::{
    cref_bias_variance, estimate_tilt_noise, eval_heldout_tilts, fft3_rect, gate0a_calibration,
    reconstruct_sj, reconstruct_wbp_baseline, solve_linear_cg, solve_m0_cg, NoiseMode, NormalOp,
    PhysicsConfig, TiltMeta,
};
use tifmrcview_lib::tomo::{geometry, output, recon, track, Alignment};
use tifmrcview_lib::wedge::{
    self, Geometry as WedgeGeom, Net as Unet3d, NetArch, NormKind, SkipKind,
    TrainConfig as WedgeCfg,
};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        bail!("usage: denoise_phase2 <icosym_bench|rh_null|eer_icosym|ts01_kfold|fine_ctf|nested_fixed|export_slices> ...");
    }
    match args[1].as_str() {
        "icosym_bench" => {
            let tomo = args.get(2).context("missing <tomo.json>")?;
            let bin = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);
            let nz = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(96);
            let steps = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(200);
            run_icosym_bench(Path::new(tomo), bin, nz, steps)
        }
        "rh_null" => {
            let tomo = args.get(2).context("missing <tomo.json>")?;
            let bin = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);
            let nz = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(96);
            let steps = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(150);
            run_rh_null(Path::new(tomo), bin, nz, steps)
        }
        "eer_icosym" => {
            let tomo = args.get(2).context("missing <tomo.json>")?;
            let cache = args.get(3).context("missing <nav43_k16_cache.bin>")?;
            let bin = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(8);
            let nz = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(96);
            let steps = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(150);
            run_eer_icosym(Path::new(tomo), Path::new(cache), bin, nz, steps)
        }
        "ts01_kfold" => {
            let tomo = args.get(2).context("missing <tomo.json>")?;
            let mjson = args.get(3).context("missing <motion-series.json>")?;
            let raw_dir = args.get(4).context("missing <raw_dir>")?;
            let bin = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(4);
            let nz = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(96);
            let steps = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(150);
            let cache = args.get(8).map(PathBuf::from);
            run_ts01_kfold(Path::new(tomo), Path::new(mjson), Path::new(raw_dir), bin, nz, steps, cache.as_deref())
        }
        "fine_ctf" => {
            let tomo = args.get(2).context("missing <tomo.json>")?;
            let bin = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2);
            let nz = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(96);
            let crop = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(256);
            let steps = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(150);
            run_fine_ctf(Path::new(tomo), bin, nz, crop, steps)
        }
        "nested_fixed" => {
            let tomo = args.get(2).context("missing <tomo.json>")?;
            let bin = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);
            let nz = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(96);
            let steps = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(150);
            run_nested_fixed(Path::new(tomo), bin, nz, steps)
        }
        "export_slices" => {
            let out_dir = args.get(2).context("missing <out_dir>")?;
            let ts01 = args.get(3).context("missing <ts01.tomo.json>")?;
            let nav43 = args.get(4).context("missing <nav43.tomo.json>")?;
            let cache = args.get(5).context("missing <nav43_k16_cache.bin>")?;
            let steps = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(150);
            run_export_slices(Path::new(out_dir), Path::new(ts01), Path::new(nav43), Path::new(cache), steps)
        }
        "profile_one" => {
            let method = args.get(2).context("missing <method: 2dn2n|unet3d|m1|symkpn|icosym|wedge_raw|wedge_icosym>")?;
            let tomo = args.get(3).context("missing <tomo.json>")?;
            let bin = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(4);
            let nz = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(96);
            let steps = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(150);
            run_profile_one(method, Path::new(tomo), bin, nz, steps)
        }
        "ablate_v3" => {
            let ts01 = args.get(2).context("missing <ts01.tomo.json>")?;
            let nav43 = args.get(3).context("missing <nav43.tomo.json>")?;
            let cache = args.get(4).context("missing <nav43_k16_cache.bin>")?;
            let steps = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(150);
            run_ablate_v3(Path::new(ts01), Path::new(nav43), Path::new(cache), steps)
        }
        "multi_bench" => {
            let tomo = args.get(2).context("missing <tomo.json>")?;
            let bin = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
            let nz = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(96);
            let steps = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(150);
            run_multi_bench(Path::new(tomo), bin, nz, steps)
        }
        "zeroshot_bench" => {
            let nav_dir = args.get(2).context("missing <nav_2_tomograms_dir>")?;
            let ts01 = args.get(3).context("missing <ts01.tomo.json>")?;
            let steps = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(150);
            run_zeroshot_bench(Path::new(nav_dir), Path::new(ts01), steps)
        }
        "export_fine_slices" => {
            let out_dir = args.get(2).context("missing <out_dir>")?;
            let ts01 = args.get(3).context("missing <ts01.tomo.json>")?;
            let nav40 = args.get(4).context("missing <nav40.tomo.json>")?;
            let nav42 = args.get(5).context("missing <nav42.tomo.json>")?;
            let steps = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(150);
            run_export_fine_slices(Path::new(out_dir), Path::new(ts01), Path::new(nav40), Path::new(nav42), steps)
        }
        other => bail!("unknown mode {other:?}"),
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
    fn uniform(&mut self) -> f64 { ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64 }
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
    let mut acc = [(0.0f64, 0.0f64, 0.0f64); 4];
    for kz in 0..nd {
        let fz = freq(kz, nd);
        for ky in 0..nh {
            let fy = freq(ky, nh);
            for kx in 0..nw {
                let fx = freq(kx, nw);
                let r = (fx * fx + fy * fy + fz * fz).sqrt();
                if !(0.02..=0.40).contains(&r) { continue; }
                let idx = (kz * nh + ky) * nw + kx;
                let (ar, ai, br, bi) = (ra[idx] as f64, ia[idx] as f64, rb[idx] as f64, ib[idx] as f64);
                let (c, pa, pb) = (ar * br + ai * bi, ar * ar + ai * ai, br * br + bi * bi);
                let bi_idx = if r < 0.15 { 0 } else if r < 0.25 { 1 } else { 2 };
                acc[bi_idx].0 += c; acc[bi_idx].1 += pa; acc[bi_idx].2 += pb;
                acc[3].0 += c; acc[3].1 += pa; acc[3].2 += pb;
            }
        }
    }
    let ratio = |t: (f64, f64, f64)| t.0 / (t.1 * t.2).sqrt().max(1e-20);
    (ratio(acc[0]), ratio(acc[1]), ratio(acc[2]), ratio(acc[3]))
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
    let a = ds.alignment.as_ref().context("tomo.json missing alignment")?;
    let ctf = ds.ctf.as_ref().context("tomo.json missing ctf")?;
    let img_e = OpenImage::new(1, formats::open(Path::new(ds.even.as_ref().context("missing even")?))?, 256 << 20);
    let img_o = OpenImage::new(1, formats::open(Path::new(ds.odd.as_ref().context("missing odd")?))?, 256 << 20);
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
        for &i in idxs { out.extend_from_slice(&stack[i * w * h..(i + 1) * w * h]); }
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
        ds, w, h, px_out, med_dtheta, tr_angles, tr_metas, he_metas, tr_e, tr_o, he_e, he_o, he_full,
        tilt_range: [min_ang, max_ang],
    })
}

fn run_2d_n2n(dev: &Device, ev: &[f32], od: &[f32], dims: [usize; 3], steps: usize) -> Result<(Vec<f32>, Vec<f32>, f64)> {
    let [w, h, nz] = dims;
    let t0 = Instant::now();
    let picks: Vec<usize> = (0..nz).step_by((nz / 48).max(1)).collect();
    let mut pairs = Vec::new();
    for &z in &picks {
        let a = ev[z * w * h..(z + 1) * w * h].to_vec();
        let b = od[z * w * h..(z + 1) * w * h].to_vec();
        pairs.push((a.clone(), b.clone()));
        pairs.push((b, a));
    }
    let imgs: Vec<Img<'_>> = pairs.iter().map(|(a, b)| Img { a, b: Some(b), w, h }).collect();
    let cfg = N2nConfig { steps, batch: 8, patch: 64.min(w).min(h) / 4 * 4, lr: 1e-3, seed: 0x5eed };
    let fit_res = fit(&[dev.clone()], &imgs, Mode::Frames, &cfg, &Fitting::default(), |_, _, _| {}, &mut |_, _, _, _, _| {})?;
    let model = Learned { net: fit_res.net, mode: Mode::Frames, mean: fit_res.mean, std: fit_res.std, loss: fit_res.loss, source: "p2".into(), bin: 1 };
    let mut d_ev = vec![0.0f32; nz * w * h];
    let mut d_od = vec![0.0f32; nz * w * h];
    for z in 0..nz {
        d_ev[z * w * h..(z + 1) * w * h].copy_from_slice(&model.apply(dev, &ev[z * w * h..(z + 1) * w * h], w, h));
        d_od[z * w * h..(z + 1) * w * h].copy_from_slice(&model.apply(dev, &od[z * w * h..(z + 1) * w * h], w, h));
    }
    Ok((d_ev, d_od, t0.elapsed().as_secs_f64()))
}

fn run_unet3d_baseline(dev: &Device, folds_raw: &[&[f32]], dims: [usize; 3], steps: usize, seed: u64) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, f64)> {
    let t0 = Instant::now();
    let (folds, mean, std) = standardize_folds(folds_raw, dims)?;
    let k_folds = folds.len();
    let n = 64usize;
    let n3 = n * n * n;
    let ad = dev.clone().autodiff();
    ad.seed(seed);
    let arch = NetArch { norm: NormKind::None, n_conv: 2, slope: 0.1, resblock: false, skip: SkipKind::Off, max_ch: 128 };
    let mut net = Unet3d::new_with_arch(16, 3, arch, &ad);
    let mut opt = adamw(1e-4);
    let taper_ad = Tensor::<5>::from_data(TensorData::new(build_taper_3d(n, 6), [1, 1, n, n, n]), &ad);
    let mut rng = Rng(seed | 1);
    let pick_ax = |rng: &mut Rng, len: usize, ax: usize| -> isize {
        if len <= n { return (len as isize - n as isize) / 2; }
        let m = if ax < 2 { (len / 16).min((len - n) / 2) } else { 0 };
        (m + rng.below(len - n - 2 * m + 1)) as isize
    };
    let origins: Vec<[isize; 3]> = (0..96).map(|_| [pick_ax(&mut rng, dims[0], 0), pick_ax(&mut rng, dims[1], 1), pick_ax(&mut rng, dims[2], 2)]).collect();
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
            let mut inp = vec![0.0f32; n3];
            let mut tgt = vec![0.0f32; n3];
            for (fi, fv) in folds.iter().enumerate() {
                let c = fv.cube(o, [n; 3]);
                if fi == k_tgt { tgt = c; } else {
                    for (d, &v) in inp.iter_mut().zip(&c) { *d += v * inv_km1; }
                }
            }
            inp_flat.extend_from_slice(&inp);
            tgt_flat.extend_from_slice(&tgt);
        }
        let x = Tensor::<5>::from_data(TensorData::new(inp_flat, [bsz, 1, n, n, n]), &ad);
        let y = Tensor::<5>::from_data(TensorData::new(tgt_flat, [bsz, 1, n, n, n]), &ad);
        let loss = ((net.forward(x) - y) * taper_ad.clone()).powf_scalar(2.0).mean();
        let lv = loss.clone().into_data().convert::<f32>().try_into_vec::<f32>().unwrap()[0];
        if lv.is_finite() {
            let grads = GradientsParams::from_grads(loss.backward(), &net);
            net = opt.step(lr, net, grads);
        }
    }
    let valid = net.valid();
    let mut tick = |_: usize, _: usize| Ok(());
    let unnorm = |v: Vec<f32>| -> Vec<f32> { v.into_iter().map(|x| x * std + mean).collect() };
    let d0 = unnorm(wedge::apply(dev, &valid, &folds[0], [0, 0, 0], dims, &mut tick)?);
    let d1 = unnorm(wedge::apply(dev, &valid, &folds[1], [0, 0, 0], dims, &mut tick)?);
    let full = if k_folds == 2 {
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
    Ok((full, d0, d1, t0.elapsed().as_secs_f64()))
}

/// 1. Unified `IcoSym-3D` benchmark across WBP, x_lin, and RH-Guard.
fn run_icosym_bench(tomo_json: &Path, bin: usize, nz: usize, steps: usize) -> Result<()> {
    let (dev, label) = tifmrcview_lib::classify::device();
    println!("================ Phase 2: Unified IcoSym-3D Benchmark ================");
    println!("Device: {label} | Dataset: {} | bin={bin}, Z={nz}, steps={steps}", tomo_json.display());
    let ld = load_split_dataset(tomo_json, bin, 5)?;
    let (w, h) = (ld.w, ld.h);
    let dims = [w, h, nz];
    let g_tr = recon::Geometry::new(w, nz, &ld.tr_angles, 0.0)?;
    let mut cfg_flip = PhysicsConfig::new(ld.ds.optics.kv, ld.ds.optics.cs_mm, ld.ds.optics.amplitude, ld.px_out);
    cfg_flip.ctf_amplitude = false;
    cfg_flip.highpass_cyc = 0.0;
    let tr_noise = estimate_tilt_noise(&ld.tr_e, Some(&ld.tr_o), w, h, ld.tr_metas.len(), 32, NoiseMode::HalfDiffRadial, None)?;
    let he_noise = estimate_tilt_noise(&ld.he_e, Some(&ld.he_o), w, h, ld.he_metas.len(), 32, NoiseMode::HalfDiffRadial, None)?;

    let wbp_e = reconstruct_wbp_baseline(&ld.tr_e, w, h, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
    let wbp_o = reconstruct_wbp_baseline(&ld.tr_o, w, h, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
    let wbp_full: Vec<f32> = wbp_e.iter().zip(&wbp_o).map(|(&a, &b)| 0.5 * (a + b)).collect();

    let sj_e = reconstruct_sj(&ld.tr_e, w, h, &g_tr, &ld.tr_metas, &tr_noise, &cfg_flip)?;
    let sj_o = reconstruct_sj(&ld.tr_o, w, h, &g_tr, &ld.tr_metas, &tr_noise, &cfg_flip)?;
    let op_fl = NormalOp::new(&g_tr, &ld.tr_metas, &tr_noise, &cfg_flip, h, Some(&sj_e.j_3d))?;
    let xlin_e = solve_linear_cg(&op_fl, &sj_e.s, cfg_flip.ridge_frac, 12);
    let xlin_o = solve_linear_cg(&op_fl, &sj_o.s, cfg_flip.ridge_frac, 12);

    let cfg_tf = IcoSymConfig {
        cube: 64, width: 16, count: 96, steps, batch: 2, lr: 2.5e-3,
        loss_mode: LossMode::TemperedFisher, tilt_range: ld.tilt_range, seed: 42, ..Default::default()
    };
    let t = Instant::now();
    let ico = train_icosym(&dev, &[&wbp_e, &wbp_o], dims, &cfg_tf)?;
    let t_tr = t.elapsed().as_secs_f64();
    println!(
        "  [IcoSym-3D TemperedFisher] params={} | val {:.5}->{:.5} @ step {} | mean_alpha=[{:.3}, {:.3}, {:.3}, {:.3}] | train={:.1}s",
        ico.report.param_count, ico.report.init_val_loss, ico.report.best_val_loss, ico.report.best_step,
        ico.report.mean_alpha[0], ico.report.mean_alpha[1], ico.report.mean_alpha[2], ico.report.mean_alpha[3], t_tr
    );
    let ico_e = apply_icosym_single(&dev, &ico, &wbp_e, dims)?;
    let ico_o = apply_icosym_single(&dev, &ico, &wbp_o, dims)?;
    let ico_raw = apply_icosym_full_dose(&dev, &ico, &[&wbp_e, &wbp_o], dims, IcoSymInferMode::RawFoldAvg)?;
    let ico_cr = apply_icosym_full_dose(&dev, &ico, &[&wbp_e, &wbp_o], dims, IcoSymInferMode::CrossFold)?;
    let ico_sp = apply_icosym_full_dose(&dev, &ico, &[&wbp_e, &wbp_o], dims, IcoSymInferMode::SinglePassFull)?;
    let (ico_rh, rh_rep) = apply_rh_fsc_guard(&ico_cr, &[&wbp_e, &wbp_o], dims, ld.tilt_range, 32)?;
    println!(
        "  [RH-Guard 3.5σ] cutoff={:.3} cyc/px | mean_gain_lo_mid={:.3} | mean_gain_hi={:.3}",
        rh_rep.cutoff_cyc, rh_rep.mean_gain_lo_mid, rh_rep.mean_gain_hi
    );

    let cfg_xl = IcoSymConfig { ..cfg_tf.clone() };
    let ico_xl = train_icosym(&dev, &[&xlin_e, &xlin_o], dims, &cfg_xl)?;
    let ico_xl_e = apply_icosym_single(&dev, &ico_xl, &xlin_e, dims)?;
    let ico_xl_o = apply_icosym_single(&dev, &ico_xl, &xlin_o, dims)?;
    let ico_xl_cr = apply_icosym_full_dose(&dev, &ico_xl, &[&xlin_e, &xlin_o], dims, IcoSymInferMode::CrossFold)?;

    let eval_arm = |name: &str, vol: &[f32], de: &[f32], do_: &[f32], sec: f64| -> Result<()> {
        let ho = eval_heldout_tilts(vol, dims, &ld.he_full, &ld.he_metas, &he_noise, &cfg_flip, 0.0, ld.med_dtheta)?;
        let cr = cref_bias_variance(&wbp_e, &wbp_o, de, do_, dims, 16);
        println!(
            "  {:<28} | MSE={:.5} | FRC={:.4} (ov={:.4}, mid={:.4}, hi={:.4}) | CrefS={:.4} B/S={:.3} NR={:+.2}dB | {:5.1}s",
            name, ho.whitened_mse_calibrated, ho.frc_overall, ho.frc_overlap, ho.frc_mid, ho.frc_high,
            cr.mean_corr_true_sig, cr.total_bias_to_sig, cr.total_noise_reduction_db, sec
        );
        Ok(())
    };
    eval_arm("WBP+flip", &wbp_full, &wbp_e, &wbp_o, 0.0)?;
    eval_arm("IcoSym-3D (RawAvg)", &ico_raw, &ico_e, &ico_o, t_tr)?;
    eval_arm("IcoSym-3D (CrossFold)", &ico_cr, &ico_e, &ico_o, t_tr)?;
    eval_arm("IcoSym-3D (1xFull)", &ico_sp, &ico_e, &ico_o, t_tr)?;
    eval_arm("IcoSym-3D (Cross+RHGuard)", &ico_rh, &ico_e, &ico_o, t_tr)?;
    eval_arm("IcoSym-3D (x_lin+Ci+J)", &ico_xl_cr, &ico_xl_e, &ico_xl_o, ico_xl.report.elapsed_sec)?;
    Ok(())
}

/// 2. Gate 1c + 3.5σ Rosenthal-Henderson Guard verification on Pure Noise & Phase-Randomization Null.
fn run_rh_null(tomo_json: &Path, bin: usize, nz: usize, steps: usize) -> Result<()> {
    let (dev, label) = tifmrcview_lib::classify::device();
    println!("================ Phase 2: IcoSym-3D & 3.5σ RH-Guard Null Audit ================");
    println!("Device: {label} | steps={steps}");
    let ld = load_split_dataset(tomo_json, bin, 5)?;
    let (w, h) = (ld.w, ld.h);
    let dims = [w, h, nz];
    let g_tr = recon::Geometry::new(w, nz, &ld.tr_angles, 0.0)?;
    let mut cfg_flip = PhysicsConfig::new(ld.ds.optics.kv, ld.ds.optics.cs_mm, ld.ds.optics.amplitude, ld.px_out);
    cfg_flip.ctf_amplitude = false;
    cfg_flip.highpass_cyc = 0.0;

    // 1c-A: Pure WBP Noise
    let mut rng = Rng(20261209);
    let n_tr = ld.tr_metas.len() * w * h;
    let s1: Vec<f32> = (0..n_tr).map(|_| rng.gauss()).collect();
    let s2: Vec<f32> = (0..n_tr).map(|_| rng.gauss()).collect();
    let wn1 = reconstruct_wbp_baseline(&s1, w, h, &g_tr, &ld.tr_metas, &cfg_flip, false)?;
    let wn2 = reconstruct_wbp_baseline(&s2, w, h, &g_tr, &ld.tr_metas, &cfg_flip, false)?;
    let wn_full: Vec<f32> = wn1.iter().zip(&wn2).map(|(&a, &b)| 0.5 * (a + b)).collect();
    let in_rms = rms(&wn_full);
    let cfg = IcoSymConfig {
        cube: 64, width: 16, count: 64, steps, batch: 2, lr: 2.5e-3,
        loss_mode: LossMode::TemperedFisher, tilt_range: ld.tilt_range, seed: 77, ..Default::default()
    };
    let m_null = train_icosym(&dev, &[&wn1, &wn2], dims, &cfg)?;
    let out_null = apply_icosym_full_dose(&dev, &m_null, &[&wn1, &wn2], dims, IcoSymInferMode::CrossFold)?;
    let (out_null_rh, rep_null) = apply_rh_fsc_guard(&out_null, &[&wn1, &wn2], dims, ld.tilt_range, 32)?;
    let n_e = apply_icosym_single(&dev, &m_null, &wn1, dims)?;
    let n_o = apply_icosym_single(&dev, &m_null, &wn2, dims)?;
    let (_, _, _, fsc_null) = radial_3d_fsc(&n_e, &n_o, dims);
    println!(
        "[Test 1c-A Pure WBP Noise] IcoSym-3D ({}): zero_sig={} | best_step={} | out_rms/in_rms={:.2}% (RH-guard: {:.2}%) | spurious_FSC={:+.4} | RH_cutoff={:.3}",
        m_null.report.param_count, m_null.report.zero_signal_detected, m_null.report.best_step,
        rms(&out_null) / in_rms * 100.0, rms(&out_null_rh) / in_rms * 100.0, fsc_null, rep_null.cutoff_cyc
    );

    // 1c-B: Phase-randomization null (r > 0.25 cyc/px) on real TS_01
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
                    if idx > nidx { continue; }
                    let fx = freq(kx, nw);
                    if (fx * fx + fy * fy + fz * fz).sqrt() > 0.25 {
                        let phi = r.uniform() * std::f64::consts::TAU;
                        let (cp, sp) = (phi.cos(), phi.sin());
                        let (a, b) = (re[idx] as f64, im[idx] as f64);
                        let (nr, ni) = ((a * cp - b * sp) as f32, (a * sp + b * cp) as f32);
                        re[idx] = nr; im[idx] = ni;
                        if idx != nidx { re[nidx] = nr; im[nidx] = -ni; } else { im[idx] = 0.0; }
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
    let m_pr = train_icosym(&dev, &[&pr_e, &pr_o], dims, &cfg)?;
    let pr_de = apply_icosym_single(&dev, &m_pr, &pr_e, dims)?;
    let pr_do = apply_icosym_single(&dev, &m_pr, &pr_o, dims)?;
    let pr_full = apply_icosym_full_dose(&dev, &m_pr, &[&pr_e, &pr_o], dims, IcoSymInferMode::CrossFold)?;

    let (pr_de_rh, rep_pr) = apply_rh_fsc_guard(&pr_de, &[&pr_e, &pr_o], dims, ld.tilt_range, 32)?;
    let (pr_do_rh, _) = apply_rh_fsc_guard(&pr_do, &[&pr_e, &pr_o], dims, ld.tilt_range, 32)?;
    let (pr_full_rh, _) = apply_rh_fsc_guard(&pr_full, &[&pr_e, &pr_o], dims, ld.tilt_range, 32)?;

    let (i_lo, i_mid, i_hi, _) = radial_3d_fsc(&pr_e, &pr_o, dims);
    let (b_lo, b_mid, b_hi, _) = radial_3d_fsc(&pr_de, &pr_do, dims);
    let (a_lo, a_mid, a_hi, _) = radial_3d_fsc(&pr_de_rh, &pr_do_rh, dims);
    let (vb_lo, vb_mid, vb_hi, _) = radial_3d_fsc(&pr_full, &wbp_full, dims);
    let (va_lo, va_mid, va_hi, _) = radial_3d_fsc(&pr_full_rh, &wbp_full, dims);

    println!("\n[Test 1c-B High-Freq Phase-Randomization Null (r > 0.25 cyc/px)]");
    println!("  Raw input halves    : cross-FSC lo={i_lo:+.4} mid={i_mid:+.4} hi={i_hi:+.4}");
    println!("  IcoSym (un-guarded) : cross-FSC lo={b_lo:+.4} mid={b_mid:+.4} hi={b_hi:+.4} | vs_orig lo={vb_lo:+.4} mid={vb_mid:+.4} hi={vb_hi:+.4}");
    println!(
        "  IcoSym (+RH-Guard)  : cross-FSC lo={a_lo:+.4} mid={a_mid:+.4} hi={a_hi:+.4} | vs_orig lo={va_lo:+.4} mid={va_mid:+.4} hi={va_hi:+.4} | cutoff={:.3} (gain_hi={:.4})",
        rep_pr.cutoff_cyc, rep_pr.mean_gain_hi
    );
    Ok(())
}

/// 3. Evaluate unified `IcoSym-3D` on cached real Falcon 4i EER K=16 stacks (100% / 50% / 25% dose).
fn run_eer_icosym(tomo_json: &Path, cache_path: &Path, bin: usize, nz: usize, steps: usize) -> Result<()> {
    const K_SUB: usize = 16;
    let (dev, label) = tifmrcview_lib::classify::device();
    println!("================ Phase 2: IcoSym-3D on Real Falcon 4i EER Dose Titration ================");
    println!("Device: {label} | cache={} | steps={steps}", cache_path.display());

    let ds: Dataset = serde_json::from_str(&std::fs::read_to_string(tomo_json)?)?;
    let a = ds.alignment.as_ref().context("missing alignment")?;
    let ctf = ds.ctf.as_ref().context("missing ctf")?;
    let kept: Vec<&tifmrcview_lib::tomo::View> = a.views.iter().filter(|v| !v.excluded).collect();
    let nv_all = kept.len();
    let (w, h) = (a.width / bin, a.height / bin);
    let px_out = ds.optics.pixel_a.unwrap_or(7.626) * bin as f64;
    let bytes = std::fs::read(cache_path)?;
    let expected = K_SUB * nv_all * w * h * 4;
    if bytes.len() != expected { bail!("cache size {} != expected {expected}", bytes.len()); }
    let flat: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let stacks_k16: Vec<Vec<f32>> = flat.chunks(nv_all * w * h).map(|s| s.to_vec()).collect();

    let metas_all: Vec<TiltMeta> = kept
        .iter()
        .map(|v| {
            let psi = 90.0 - (a.axis + v.rotation);
            if let Some(f) = ctf.tilts.iter().find(|f| f.z == v.file_index) {
                TiltMeta { angle_deg: v.refined(), df1_a: f.df1, df2_a: f.df2, angle_rad: (f.angle - psi).to_radians(), gradient: ctf.gradient, pre_dose: 0.0, tilt_dose: 0.0, transmission: 1.0 }
            } else { TiltMeta::simple(v.refined(), 30000.0) }
        })
        .collect();
    let angles_all: Vec<f64> = metas_all.iter().map(|m| m.angle_deg).collect();
    let (mut train_idx, mut held_idx) = (Vec::new(), Vec::new());
    for i in 0..nv_all { if i > 0 && i + 1 < nv_all && i % 5 == 2 { held_idx.push(i); } else { train_idx.push(i); } }
    let slice_views = |stack: &[f32], idxs: &[usize]| -> Vec<f32> {
        let mut out = Vec::with_capacity(idxs.len() * w * h);
        for &i in idxs { out.extend_from_slice(&stack[i * w * h..(i + 1) * w * h]); }
        out
    };
    let sum_sub = |range: std::ops::Range<usize>| -> Vec<f32> {
        let mut out = vec![0.0f32; nv_all * w * h];
        let inv = 1.0 / (range.end - range.start) as f32;
        for k in range { for (d, &v) in out.iter_mut().zip(&stacks_k16[k]) { *d += v * inv; } }
        out
    };

    let full_e = slice_views(&sum_sub(0..8), &held_idx);
    let full_o = slice_views(&sum_sub(8..16), &held_idx);
    let he_full: Vec<f32> = full_e.iter().zip(&full_o).map(|(&x, &y)| 0.5 * (x + y)).collect();
    let he_metas: Vec<TiltMeta> = held_idx.iter().map(|&i| metas_all[i].clone()).collect();
    let tr_angles: Vec<f64> = train_idx.iter().map(|&i| angles_all[i]).collect();
    let tr_metas: Vec<TiltMeta> = train_idx.iter().map(|&i| metas_all[i].clone()).collect();
    let mut diffs: Vec<f64> = angles_all.windows(2).map(|x| (x[1] - x[0]).abs()).filter(|&d| d > 1e-4).collect();
    diffs.sort_by(f64::total_cmp);
    let med_dtheta = diffs.get(diffs.len() / 2).copied().unwrap_or(2.0);
    let tilt_range = [tr_angles.iter().copied().fold(f64::INFINITY, f64::min) as f32, tr_angles.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32];
    let g_tr = recon::Geometry::new(w, nz, &tr_angles, 0.0)?;
    let mut cfg_flip = PhysicsConfig::new(ds.optics.kv, ds.optics.cs_mm, ds.optics.amplitude, px_out);
    cfg_flip.ctf_amplitude = false;
    cfg_flip.highpass_cyc = 0.0;
    let he_noise = estimate_tilt_noise(&full_e, Some(&full_o), w, h, he_metas.len(), 32, NoiseMode::HalfDiffRadial, None)?;
    let dims = [w, h, nz];

    for &(label_d, n_use, ref ref_range) in &[("100% dose", 16usize, None), (" 50% dose", 8, Some(8..16)), (" 25% dose", 4, Some(4..16))] {
        let per_q = n_use / 4;
        let q_vols: Vec<Vec<f32>> = (0..4)
            .map(|q| reconstruct_wbp_baseline(&slice_views(&sum_sub(q * per_q..(q + 1) * per_q), &train_idx), w, h, &g_tr, &tr_metas, &cfg_flip, true))
            .collect::<Result<Vec<_>>>()?;
        let h0: Vec<f32> = q_vols[0].iter().zip(&q_vols[1]).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let h1: Vec<f32> = q_vols[2].iter().zip(&q_vols[3]).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let q_refs: Vec<&[f32]> = q_vols.iter().map(|v| v.as_slice()).collect();
        let ref_vol = match ref_range {
            Some(rr) => Some(reconstruct_wbp_baseline(&slice_views(&sum_sub(rr.clone()), &train_idx), w, h, &g_tr, &tr_metas, &cfg_flip, true)?),
            None => None,
        };
        let cfg = IcoSymConfig { cube: 64, width: 16, count: 96, steps, batch: 2, lr: 2.5e-3, loss_mode: LossMode::TemperedFisher, tilt_range, seed: 42, ..Default::default() };
        let m_k2 = train_icosym(&dev, &[&h0, &h1], dims, &cfg)?;
        let out_k2_raw = apply_icosym_full_dose(&dev, &m_k2, &[&h0, &h1], dims, IcoSymInferMode::RawFoldAvg)?;
        let out_k2_cr = apply_icosym_full_dose(&dev, &m_k2, &[&h0, &h1], dims, IcoSymInferMode::CrossFold)?;

        let m_k4 = train_icosym(&dev, &q_refs, dims, &cfg)?;
        let out_k4_raw = apply_icosym_full_dose(&dev, &m_k4, &q_refs, dims, IcoSymInferMode::RawFoldAvg)?;
        let out_k4_cr = apply_icosym_full_dose(&dev, &m_k4, &q_refs, dims, IcoSymInferMode::CrossFold)?;

        println!("\n--- {label_d} | K2 alpha={:?} | K4 alpha={:?} ---", m_k2.report.mean_alpha, m_k4.report.mean_alpha);
        for (nm, vol, sec) in [
            ("IcoSym (K=2, RawAvg)", &out_k2_raw, m_k2.report.elapsed_sec),
            ("IcoSym (K=2, Cross)", &out_k2_cr, m_k2.report.elapsed_sec),
            ("IcoSym (K=4, RawAvg)", &out_k4_raw, m_k4.report.elapsed_sec),
            ("IcoSym (K=4, Cross)", &out_k4_cr, m_k4.report.elapsed_sec),
        ] {
            let ho = eval_heldout_tilts(vol, dims, &he_full, &he_metas, &he_noise, &cfg_flip, 0.0, med_dtheta)?;
            let rs = if let Some(rv) = &ref_vol {
                let cc = pearson_cc(vol, rv);
                let (fl, fm, fh, fa) = radial_3d_fsc(vol, rv, dims);
                format!(" | Ref3D CC={cc:.4} FSC={fa:.4} (lo={fl:.4}, mid={fm:.4}, hi={fh:.4})")
            } else { String::new() };
            println!("  {:<22} | HO_MSE={:.5} | HO_FRC={:.4} (ov={:.4}, mid={:.4}, hi={:.4}){rs} | {:4.1}s",
                nm, ho.whitened_mse_calibrated, ho.frc_overall, ho.frc_overlap, ho.frc_mid, ho.frc_high, sec);
        }
    }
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
}

fn align_plane(src: &[f32], src_w: usize, src_h: usize, a: &Alignment, v: &tifmrcview_lib::tomo::View, bin: usize) -> Vec<f32> {
    let (w, h) = (src_w / bin, src_h / bin);
    let r = geometry::rotation(a.axis + v.rotation);
    let mean = (src.iter().map(|&x| x as f64).sum::<f64>() / src.len() as f64) as f32;
    let fill = |x: f64, y: f64| {
        if x < 0.0 || y < 0.0 || x > (src_w - 1) as f64 || y > (src_h - 1) as f64 { mean } else { track::sample(src, src_w, src_h, x, y) }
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

/// 4. Real 8-frame K2 `TS_01` movie split (`K=4` serpentine vs `K=2`) at `100%` and `50%` dose!
fn run_ts01_kfold(
    tomo_json: &Path,
    motion_json: &Path,
    raw_dir: &Path,
    bin: usize,
    nz: usize,
    steps: usize,
    cache_path: Option<&Path>,
) -> Result<()> {
    const N_FRAMES: usize = 8;
    let (dev, label) = tifmrcview_lib::classify::device();
    println!("================ Phase 2: Real 8-Frame K2 TS_01 K=4 Serpentine Dose Titration ================");
    println!("Device: {label} | bin={bin}, Z={nz}, steps={steps}");

    let ds: Dataset = serde_json::from_str(&std::fs::read_to_string(tomo_json)?)?;
    let a = ds.alignment.as_ref().context("missing alignment")?;
    let ctf = ds.ctf.as_ref().context("missing ctf")?;
    let ms: MotionSeriesFile = serde_json::from_str(&std::fs::read_to_string(motion_json)?)?;
    let [src_w, src_h, _] = ms.shape;
    let (w, h) = (src_w / bin, src_h / bin);
    let kept: Vec<&tifmrcview_lib::tomo::View> = a.views.iter().filter(|v| !v.excluded).collect();
    let nv_all = kept.len();
    let px_out = ds.optics.pixel_a.unwrap_or(5.4) * bin as f64;
    let expected_floats = N_FRAMES * nv_all * w * h;

    let frames_k8: Vec<Vec<f32>> = if let Some(cp) = cache_path.filter(|p| p.exists()) {
        let bytes = std::fs::read(cp)?;
        if bytes.len() != expected_floats * 4 { bail!("cache size mismatch"); }
        println!("  Loaded cached 8-frame aligned stacks from {} ({:.1} MB)", cp.display(), bytes.len() as f64 / 1e6);
        let flat: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        flat.chunks(nv_all * w * h).map(|s| s.to_vec()).collect()
    } else {
        let t0 = Instant::now();
        println!("  Decoding & aligning {nv_all} real 8-frame K2 movies ({}x{})...", 7420, 7676);
        let mut by_sec = std::collections::HashMap::new();
        for rec in &ms.records {
            if rec.skipped.is_none() && rec.result.is_some() {
                if let Some(sec) = rec.section { by_sec.insert(sec, rec); }
            }
        }
        let mut out_f: Vec<Vec<f32>> = (0..N_FRAMES).map(|_| vec![0.0f32; nv_all * w * h]).collect();
        for (vi, v) in kept.iter().enumerate() {
            let rec = by_sec.get(&v.file_index).with_context(|| format!("missing section {}", v.file_index))?;
            let res = rec.result.as_ref().unwrap();
            let base_name = rec.movie.rsplit(['/', '\\']).next().context("bad movie name")?;
            let movie_path = raw_dir.join(base_name);
            let img = OpenImage::new(1, formats::open(&movie_path)?, 512 << 20);
            let info = img.info();
            let raw_bin = (info.width / src_w).max(1);
            let inv_b2 = 1.0 / (raw_bin * raw_bin) as f32;
            for f in 0..N_FRAMES.min(info.size_z) {
                let (page, s) = info.locate(0, f, 0);
                let pp = img.page(page)?;
                let pp = &pp[s.min(pp.len() - 1)];
                let rw = pp.w;
                // Box-bin raw 7420x7676 frame -> 927x959
                let mut binned = vec![0.0f32; src_w * src_h];
                binned.par_chunks_mut(src_w).enumerate().for_each(|(y, row)| {
                    for (x, o) in row.iter_mut().enumerate() {
                        let mut acc = 0.0f32;
                        for dy in 0..raw_bin {
                            let sy = (y * raw_bin + dy) * rw + x * raw_bin;
                            for dx in 0..raw_bin {
                                acc += pp.data.get_f64(sy + dx) as f32;
                            }
                        }
                        *o = acc * inv_b2;
                    }
                });
                // Apply exact frame motion shift from motion-series.json
                let sh = res.global.get(f).copied().unwrap_or([0.0, 0.0]);
                let shifted = if sh[0].abs() > 1e-4 || sh[1].abs() > 1e-4 {
                    let mut sh_img = vec![0.0f32; src_w * src_h];
                    sh_img.par_chunks_mut(src_w).enumerate().for_each(|(y, row)| {
                        for (x, o) in row.iter_mut().enumerate() {
                            let sx = x as f64 + sh[0];
                            let sy = y as f64 + sh[1];
                            *o = if sx >= 0.0 && sy >= 0.0 && sx <= (src_w - 1) as f64 && sy <= (src_h - 1) as f64 {
                                track::sample(&binned, src_w, src_h, sx, sy)
                            } else { 0.0 };
                        }
                    });
                    sh_img
                } else { binned };
                let plane = align_plane(&shifted, src_w, src_h, a, v, bin);
                out_f[f][vi * w * h..(vi + 1) * w * h].copy_from_slice(&plane);
            }
            if (vi + 1) % 10 == 0 || vi + 1 == nv_all {
                eprintln!("    decoded {}/{nv_all} K2 movies ({:.1}s)", vi + 1, t0.elapsed().as_secs_f64());
            }
        }
        if !ds.stack.is_empty() && Path::new(&ds.stack).exists() {
            let img_ref = OpenImage::new(1, formats::open(Path::new(&ds.stack))?, 256 << 20);
            let (ref_al, rw, rh, _) = output::aligned(&img_ref, a, bin, 0, 0, &|_, _| {})?;
            if rw == w && rh == h {
                let mut sum_f = vec![0.0f32; nv_all * w * h];
                for s in &out_f { for (d, &v) in sum_f.iter_mut().zip(s) { *d += v; } }
                let cc = pearson_cc(&sum_f, &ref_al);
                println!("  Parity check vs existing full aligned TS_01 MRC: Pearson CC = {cc:.5} (PASS>0.98: {})", cc > 0.98);
            }
        }
        if let Some(cp) = cache_path {
            let mut bytes = Vec::with_capacity(expected_floats * 4);
            for s in &out_f { for &v in s { bytes.extend_from_slice(&v.to_le_bytes()); } }
            std::fs::write(cp, &bytes)?;
            println!("  Cached 8-frame aligned TS_01 stacks to {} ({:.1} MB)", cp.display(), bytes.len() as f64 / 1e6);
        }
        out_f
    };

    let metas_all: Vec<TiltMeta> = kept
        .iter()
        .map(|v| {
            let psi = 90.0 - (a.axis + v.rotation);
            if let Some(f) = ctf.tilts.iter().find(|f| f.z == v.file_index) {
                TiltMeta { angle_deg: v.refined(), df1_a: f.df1, df2_a: f.df2, angle_rad: (f.angle - psi).to_radians(), gradient: ctf.gradient, pre_dose: 0.0, tilt_dose: 0.0, transmission: 1.0 }
            } else { TiltMeta::simple(v.refined(), 30000.0) }
        })
        .collect();
    let angles_all: Vec<f64> = metas_all.iter().map(|m| m.angle_deg).collect();
    let (mut train_idx, mut held_idx) = (Vec::new(), Vec::new());
    for i in 0..nv_all { if i > 0 && i + 1 < nv_all && i % 5 == 2 { held_idx.push(i); } else { train_idx.push(i); } }
    let slice_views = |stack: &[f32], idxs: &[usize]| -> Vec<f32> {
        let mut out = Vec::with_capacity(idxs.len() * w * h);
        for &i in idxs { out.extend_from_slice(&stack[i * w * h..(i + 1) * w * h]); }
        out
    };
    let avg_frames = |idxs: &[usize]| -> Vec<f32> {
        let mut out = vec![0.0f32; nv_all * w * h];
        let inv = 1.0 / idxs.len() as f32;
        for &f in idxs { for (d, &v) in out.iter_mut().zip(&frames_k8[f]) { *d += v * inv; } }
        out
    };

    let full_e = slice_views(&avg_frames(&[0, 2, 4, 6]), &held_idx);
    let full_o = slice_views(&avg_frames(&[1, 3, 5, 7]), &held_idx);
    let he_full: Vec<f32> = full_e.iter().zip(&full_o).map(|(&x, &y)| 0.5 * (x + y)).collect();
    let he_metas: Vec<TiltMeta> = held_idx.iter().map(|&i| metas_all[i].clone()).collect();
    let tr_angles: Vec<f64> = train_idx.iter().map(|&i| angles_all[i]).collect();
    let tr_metas: Vec<TiltMeta> = train_idx.iter().map(|&i| metas_all[i].clone()).collect();
    let mut diffs: Vec<f64> = angles_all.windows(2).map(|x| (x[1] - x[0]).abs()).filter(|&d| d > 1e-4).collect();
    diffs.sort_by(f64::total_cmp);
    let med_dtheta = diffs.get(diffs.len() / 2).copied().unwrap_or(3.0);
    let tilt_range = [tr_angles.iter().copied().fold(f64::INFINITY, f64::min) as f32, tr_angles.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32];
    let g_tr = recon::Geometry::new(w, nz, &tr_angles, 0.0)?;
    let mut cfg_flip = PhysicsConfig::new(ds.optics.kv, ds.optics.cs_mm, ds.optics.amplitude, px_out);
    cfg_flip.ctf_amplitude = false;
    cfg_flip.highpass_cyc = 0.0;
    let he_noise = estimate_tilt_noise(&full_e, Some(&full_o), w, h, he_metas.len(), 32, NoiseMode::HalfDiffRadial, None)?;
    let dims = [w, h, nz];

    // Two real dose regimes: 100% (all 8 frames, serpentine K=4 [0,7],[1,6],[2,5],[3,4])
    // and 50% (frames {0,2,4,6} as K=4 vs K=2, with independent 50%-dose 3D reference {1,3,5,7}!).
    let regimes: Vec<(&str, Vec<Vec<usize>>, Option<Vec<usize>>)> = vec![
        ("100% dose (8/8 frames, serpentine K=4)", vec![vec![0, 7], vec![1, 6], vec![2, 5], vec![3, 4]], None),
        (" 50% dose (4/8 frames {0,2,4,6}, indep ref {1,3,5,7})", vec![vec![0], vec![2], vec![4], vec![6]], Some(vec![1, 3, 5, 7])),
    ];
    for (rlabel, q_groups, ref_frames) in &regimes {
        println!("\n-------------------- {rlabel} --------------------");
        let q_vols: Vec<Vec<f32>> = q_groups
            .iter()
            .map(|fg| reconstruct_wbp_baseline(&slice_views(&avg_frames(fg), &train_idx), w, h, &g_tr, &tr_metas, &cfg_flip, true))
            .collect::<Result<Vec<_>>>()?;
        let h0: Vec<f32> = q_vols[0].iter().zip(&q_vols[2]).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let h1: Vec<f32> = q_vols[1].iter().zip(&q_vols[3]).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let wbp_d: Vec<f32> = h0.iter().zip(&h1).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let q_refs: Vec<&[f32]> = q_vols.iter().map(|v| v.as_slice()).collect();
        let ref_vol = match ref_frames {
            Some(rf) => Some(reconstruct_wbp_baseline(&slice_views(&avg_frames(rf), &train_idx), w, h, &g_tr, &tr_metas, &cfg_flip, true)?),
            None => None,
        };

        let (u3_k2, _, _, t_u2) = run_unet3d_baseline(&dev, &[&h0, &h1], dims, steps, 42)?;
        let (u3_k4, _, _, t_u4) = run_unet3d_baseline(&dev, &q_refs, dims, steps, 42)?;
        let ico_cfg = IcoSymConfig { cube: 64, width: 16, count: 96, steps, batch: 2, lr: 2.5e-3, loss_mode: LossMode::TemperedFisher, tilt_range, seed: 42, ..Default::default() };
        let ico_k2 = train_icosym(&dev, &[&h0, &h1], dims, &ico_cfg)?;
        let out_ico_k2 = apply_icosym_full_dose(&dev, &ico_k2, &[&h0, &h1], dims, IcoSymInferMode::CrossFold)?;
        let ico_k4 = train_icosym(&dev, &q_refs, dims, &ico_cfg)?;
        let out_ico_k4 = apply_icosym_full_dose(&dev, &ico_k4, &q_refs, dims, IcoSymInferMode::CrossFold)?;

        println!("  [learned alpha] K=2: {:?} | K=4: {:?}", ico_k2.report.mean_alpha, ico_k4.report.mean_alpha);
        for (nm, vol, sec) in [
            ("WBP+flip", &wbp_d, 0.0),
            ("3D-UNet (K=2, 1->1)", &u3_k2, t_u2),
            ("3D-UNet (K=4, 3->1)", &u3_k4, t_u4),
            ("IcoSym-3D (K=2, Cross)", &out_ico_k2, ico_k2.report.elapsed_sec),
            ("IcoSym-3D (K=4, Cross)", &out_ico_k4, ico_k4.report.elapsed_sec),
        ] {
            let ho = eval_heldout_tilts(vol, dims, &he_full, &he_metas, &he_noise, &cfg_flip, 0.0, med_dtheta)?;
            let rs = if let Some(rv) = &ref_vol {
                let cc = pearson_cc(vol, rv);
                let (fl, fm, fh, fa) = radial_3d_fsc(vol, rv, dims);
                format!(" | Ref3D CC={cc:.4} FSC={fa:.4} (lo={fl:.4}, mid={fm:.4}, hi={fh:.4})")
            } else { String::new() };
            println!("  {:<24} | HO_MSE={:.5} | HO_FRC={:.4} (ov={:.4}, mid={:.4}, hi={:.4}){rs} | {:4.1}s",
                nm, ho.whitened_mse_calibrated, ho.frc_overall, ho.frc_overlap, ho.frc_mid, ho.frc_high, sec);
        }
    }
    Ok(())
}

/// 5. Fine-sampling `TS_01 bin=2 (10.80 Å/px)` real Thon-ring & 3D-CTF slab test!
fn run_fine_ctf(tomo_json: &Path, bin: usize, nz: usize, crop: usize, steps: usize) -> Result<()> {
    let (dev, label) = tifmrcview_lib::classify::device();
    println!("================ Phase 2: Fine-Sampling bin={bin} Real Thon-Ring & 3D-CTF Benchmark ================");
    let ld = load_split_dataset(tomo_json, bin, 5)?;
    let (w_full, h_full) = (ld.w, ld.h);
    let cw = crop.min(w_full);
    let ch = crop.min(h_full);
    let x0 = (w_full - cw) / 2;
    let y0 = (h_full - ch) / 2;
    let crop_stack = |stack: &[f32], nv: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; nv * cw * ch];
        for v in 0..nv {
            for y in 0..ch {
                let src = (v * h_full + (y0 + y)) * w_full + x0;
                let dst = (v * ch + y) * cw;
                out[dst..dst + cw].copy_from_slice(&stack[src..src + cw]);
            }
        }
        out
    };
    let nv_tr = ld.tr_metas.len();
    let nv_he = ld.he_metas.len();
    let tr_e = crop_stack(&ld.tr_e, nv_tr);
    let tr_o = crop_stack(&ld.tr_o, nv_tr);
    let he_e = crop_stack(&ld.he_e, nv_he);
    let he_o = crop_stack(&ld.he_o, nv_he);
    let he_full: Vec<f32> = he_e.iter().zip(&he_o).map(|(&a, &b)| 0.5 * (a + b)).collect();
    let dims = [cw, ch, nz];
    println!(
        "Device: {label} | fine grid: {cw}x{ch}x{nz} (cropped from {w_full}x{h_full}) | px={:.2} Å/px (Nyquist={:.1} Å) | train={}, held={}",
        ld.px_out, 2.0 * ld.px_out, nv_tr, nv_he
    );

    let g_tr = recon::Geometry::new(cw, nz, &ld.tr_angles, 0.0)?;
    let tr_noise = estimate_tilt_noise(&tr_e, Some(&tr_o), cw, ch, nv_tr, 32, NoiseMode::HalfDiffRadial, None)?;
    let he_noise = estimate_tilt_noise(&he_e, Some(&he_o), cw, ch, nv_he, 32, NoiseMode::HalfDiffRadial, None)?;

    let mut cfg_flip = PhysicsConfig::new(ld.ds.optics.kv, ld.ds.optics.cs_mm, ld.ds.optics.amplitude, ld.px_out);
    cfg_flip.ctf_amplitude = false;
    cfg_flip.highpass_cyc = 0.0;
    cfg_flip.slab_defocus_a = 500.0;

    let mut cfg_amp = cfg_flip.clone();
    cfg_amp.ctf_amplitude = true;
    cfg_amp.slab_defocus_a = 500.0;

    let wbp_e = reconstruct_wbp_baseline(&tr_e, cw, ch, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
    let wbp_o = reconstruct_wbp_baseline(&tr_o, cw, ch, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
    let wbp_full: Vec<f32> = wbp_e.iter().zip(&wbp_o).map(|(&a, &b)| 0.5 * (a + b)).collect();

    // Exact-adjoint flip + C_i^{-1}
    let sj_fl_e = reconstruct_sj(&tr_e, cw, ch, &g_tr, &ld.tr_metas, &tr_noise, &cfg_flip)?;
    let sj_fl_o = reconstruct_sj(&tr_o, cw, ch, &g_tr, &ld.tr_metas, &tr_noise, &cfg_flip)?;
    let op_fl = NormalOp::new(&g_tr, &ld.tr_metas, &tr_noise, &cfg_flip, ch, Some(&sj_fl_e.j_3d))?;
    let xlin_fl_e = solve_linear_cg(&op_fl, &sj_fl_e.s, cfg_flip.ridge_frac, 12);
    let xlin_fl_o = solve_linear_cg(&op_fl, &sj_fl_o.s, cfg_flip.ridge_frac, 12);
    let s_fl_full: Vec<f32> = sj_fl_e.s.iter().zip(&sj_fl_o.s).map(|(&a, &b)| 0.5 * (a + b)).collect();
    let (m0_fl_full, _) = solve_m0_cg(&op_fl, &s_fl_full, &xlin_fl_e, &xlin_fl_o, &sj_fl_e.j_3d, 32, true, 12);

    // Exact-adjoint full 3D-CTF amplitude + C_i^{-1}
    let sj_am_e = reconstruct_sj(&tr_e, cw, ch, &g_tr, &ld.tr_metas, &tr_noise, &cfg_amp)?;
    let sj_am_o = reconstruct_sj(&tr_o, cw, ch, &g_tr, &ld.tr_metas, &tr_noise, &cfg_amp)?;
    let g0a_am = gate0a_calibration(&sj_am_e.s, &sj_am_o.s, &sj_am_e.j_3d, sj_am_e.dims, sj_am_e.fft_dims, 16);
    println!(
        "  [Gate 0a @ bin={bin} 3D-CTF] max_alias={:.3} | median(N_Ds/J)={:.4} | med_dev={:.2}% | PASS={}",
        sj_am_e.max_ctf_alias_ratio, g0a_am.median_ratio, g0a_am.median_rel_dev * 100.0, g0a_am.pass_20pct
    );
    let op_am = NormalOp::new(&g_tr, &ld.tr_metas, &tr_noise, &cfg_amp, ch, Some(&sj_am_e.j_3d))?;
    let xlin_am_e = solve_linear_cg(&op_am, &sj_am_e.s, cfg_amp.ridge_frac, 12);
    let xlin_am_o = solve_linear_cg(&op_am, &sj_am_o.s, cfg_amp.ridge_frac, 12);
    let s_am_full: Vec<f32> = sj_am_e.s.iter().zip(&sj_am_o.s).map(|(&a, &b)| 0.5 * (a + b)).collect();
    let (m0_am_full, _) = solve_m0_cg(&op_am, &s_am_full, &xlin_am_e, &xlin_am_o, &sj_am_e.j_3d, 32, true, 12);

    let (u3_full, _, _, t_u3) = run_unet3d_baseline(&dev, &[&wbp_e, &wbp_o], dims, steps, 42)?;
    let ico_cfg = IcoSymConfig { cube: 64, width: 16, count: 96, steps, batch: 2, lr: 2.5e-3, loss_mode: LossMode::TemperedFisher, tilt_range: ld.tilt_range, seed: 42, ..Default::default() };
    let ico_wbp = train_icosym(&dev, &[&wbp_e, &wbp_o], dims, &ico_cfg)?;
    let out_ico_wbp = apply_icosym_full_dose(&dev, &ico_wbp, &[&wbp_e, &wbp_o], dims, IcoSymInferMode::CrossFold)?;

    let ico_fl = train_icosym(&dev, &[&xlin_fl_e, &xlin_fl_o], dims, &ico_cfg)?;
    let out_ico_fl = apply_icosym_full_dose(&dev, &ico_fl, &[&xlin_fl_e, &xlin_fl_o], dims, IcoSymInferMode::CrossFold)?;

    let ico_am = train_icosym(&dev, &[&xlin_am_e, &xlin_am_o], dims, &ico_cfg)?;
    let out_ico_am = apply_icosym_full_dose(&dev, &ico_am, &[&xlin_am_e, &xlin_am_o], dims, IcoSymInferMode::CrossFold)?;

    let eval_row = |name: &str, vol: &[f32], eval_cfg: &PhysicsConfig, sec: f64| -> Result<()> {
        let ho = eval_heldout_tilts(vol, dims, &he_full, &ld.he_metas, &he_noise, eval_cfg, 0.0, ld.med_dtheta)?;
        println!(
            "  {:<28} | MSE={:.5} | FRC={:.4} (ov={:.4}, mid={:.4}, hi={:.4}) | {:4.1}s",
            name, ho.whitened_mse_calibrated, ho.frc_overall, ho.frc_overlap, ho.frc_mid, ho.frc_high, sec
        );
        Ok(())
    };
    println!("\n[Fine-Sampling bin={bin} ({:.2} Å/px) Held-Out Tilt Results]", ld.px_out);
    eval_row("WBP+flip", &wbp_full, &cfg_flip, 0.0)?;
    eval_row("M0 (flip+Ci)", &m0_fl_full, &cfg_flip, 0.0)?;
    eval_row("M0 (3D-CTF amp+Ci)", &m0_am_full, &cfg_amp, 0.0)?;
    eval_row("3D-UNet (WBP, base16)", &u3_full, &cfg_flip, t_u3)?;
    eval_row("IcoSym-3D (WBP, Cross)", &out_ico_wbp, &cfg_flip, ico_wbp.report.elapsed_sec)?;
    eval_row("IcoSym-3D (xlin flip+Ci)", &out_ico_fl, &cfg_flip, ico_fl.report.elapsed_sec)?;
    eval_row("IcoSym-3D (xlin 3D-CTF+Ci)", &out_ico_am, &cfg_amp, ico_am.report.elapsed_sec)?;
    Ok(())
}

/// 6. Strictly unbiased single-half `select_nested_lambda` for `IcoSym-3D + lambda * (Wedge - IcoSym)`.
fn run_nested_fixed(tomo_json: &Path, bin: usize, nz: usize, steps: usize) -> Result<()> {
    let (dev, label) = tifmrcview_lib::classify::device();
    println!("================ Phase 2: Strictly Unbiased Single-Half Nested Wedge Handoff ================");
    println!("Device: {label} | Dataset: {} | bin={bin}, Z={nz}, steps={steps}", tomo_json.display());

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

    let run_pair = |tag: &str, vol_e: &[f32], vol_o: &[f32], eval_ho: bool| -> Result<()> {
        println!("\n--- [{tag}] ---");
        let ico_cfg = IcoSymConfig { cube: 64, width: 16, count: 96, steps, batch: 2, lr: 2.5e-3, loss_mode: LossMode::TemperedFisher, tilt_range: ld.tilt_range, seed: 42, ..Default::default() };
        let ico = train_icosym(&dev, &[vol_e, vol_o], dims, &ico_cfg)?;
        let ico_e = apply_icosym_single(&dev, &ico, vol_e, dims)?;
        let ico_o = apply_icosym_single(&dev, &ico, vol_o, dims)?;
        let ico_full = apply_icosym_full_dose(&dev, &ico, &[vol_e, vol_o], dims, IcoSymInferMode::CrossFold)?;

        // Train wedge::Net via train_halves_on, then apply SEPARATELY to single halves `vol_e` and `vol_o`!
        let (std_vols, mean, std) = standardize_folds(&[vol_e, vol_o], dims)?;
        let wg = WedgeGeom { beam: 2, tilt: 1, max_tilt: ld.tilt_range[1].abs().max(ld.tilt_range[0].abs()).clamp(15.0, 85.0), min_tilt: Some(ld.tilt_range[0].clamp(-85.0, -15.0)) };
        let wcfg = WedgeCfg { cube: 64, count: 64, iterations: 1, steps: steps.min(120), batch: 1, base: 16, levels: 3, lr: 4e-4, seed: 42, ..Default::default() };
        let fit = wedge::train_halves_on(&[dev.clone()], &std_vols[0], &std_vols[1], &wg, &tilts_f32, &wcfg, |_| {})?;
        let mut tick = |_: usize, _: usize| Ok(());
        let unnorm = |v: Vec<f32>| -> Vec<f32> { v.into_iter().map(|x| x * std + mean).collect() };
        let wedge_e = unnorm(wedge::apply(&dev, &fit.net, &std_vols[0], [0, 0, 0], dims, &mut tick)?);
        let wedge_o = unnorm(wedge::apply(&dev, &fit.net, &std_vols[1], [0, 0, 0], dims, &mut tick)?);
        let wedge_full: Vec<f32> = wedge_e.iter().zip(&wedge_o).map(|(&a, &b)| 0.5 * (a + b)).collect();

        // Strictly unbiased single-half cross-risk lambda selection:
        // Compare (ico_e vs wedge_e) on independent vol_o, and (ico_o vs wedge_o) on independent vol_e!
        let (_, rep_eo) = select_nested_lambda(&ico_e, &wedge_e, vol_o)?;
        let (_, rep_oe) = select_nested_lambda(&ico_o, &wedge_o, vol_e)?;
        let lam = 0.5 * (rep_eo.lambda_opt + rep_oe.lambda_opt);
        let nested_full: Vec<f32> = ico_full.iter().zip(&wedge_full).map(|(&m, &wv)| ((1.0 - lam) * m as f64 + lam * wv as f64) as f32).collect();

        println!(
            "  Single-half unbiased lambda*: e->o={:.3}, o->e={:.3}, mean={:.3} | risk_ico={:.4}, risk_wedge={:.4}, risk_nested={:.4}",
            rep_eo.lambda_opt, rep_oe.lambda_opt, lam, rep_eo.risk_m1, rep_eo.risk_wedge, rep_eo.risk_nested
        );
        if eval_ho {
            let wedge_on_ico = wedge::train_halves_and_apply(&dev, &ico_e, &ico_o, dims, &tilts_f32, &wcfg, |_| {})?;
            for (nm, vol) in [
                ("IcoSym-3D (CrossFold)", &ico_full),
                ("Wedge3D (single-half avg)", &wedge_full),
                (&format!("Nested IcoSym+{lam:.2}*(Wedge-Ico)"), &nested_full),
                ("Wedge3D (on IcoSym halves)", &wedge_on_ico),
            ] {
                let ho = eval_heldout_tilts(vol, dims, &ld.he_full, &ld.he_metas, &he_noise, &cfg_flip, 0.0, ld.med_dtheta)?;
                println!("  {:<34} | MSE={:.5} | FRC={:.4} (ov={:.4}, mid={:.4}, hi={:.4})",
                    nm, ho.whitened_mse_calibrated, ho.frc_overall, ho.frc_overlap, ho.frc_mid, ho.frc_high);
            }
        } else {
            let in_r = rms(&vol_e.iter().zip(vol_o).map(|(&a, &b)| 0.5 * (a + b)).collect::<Vec<_>>());
            println!(
                "  Pure-Noise RMS ratios: IcoSym={:.2}%, Wedge3D={:.2}%, Nested(lam={lam:.2})={:.2}%",
                rms(&ico_full) / in_r * 100.0, rms(&wedge_full) / in_r * 100.0, rms(&nested_full) / in_r * 100.0
            );
        }
        Ok(())
    };

    run_pair("Real Dataset", &wbp_e, &wbp_o, true)?;
    let mut rng = Rng(123456);
    let n_tr = ld.tr_metas.len() * w * h;
    let sn1: Vec<f32> = (0..n_tr).map(|_| rng.gauss()).collect();
    let sn2: Vec<f32> = (0..n_tr).map(|_| rng.gauss()).collect();
    let wn1 = reconstruct_wbp_baseline(&sn1, w, h, &g_tr, &ld.tr_metas, &cfg_flip, false)?;
    let wn2 = reconstruct_wbp_baseline(&sn2, w, h, &g_tr, &ld.tr_metas, &cfg_flip, false)?;
    run_pair("Pure WBP Noise Null Control", &wn1, &wn2, false)?;
    Ok(())
}

#[derive(Serialize)]
struct SliceEntry {
    name: String,
    xy_file: String,
    xz_file: String,
    w: usize,
    h: usize,
    nz: usize,
    pixel_a: f64,
    ho_mse: f64,
    ho_frc: f64,
    ref_cc: Option<f64>,
    ref_fsc: Option<f64>,
}

fn save_slices(out_dir: &Path, prefix: &str, vol: &[f32], dims: [usize; 3]) -> Result<(String, String)> {
    let [w, h, nz] = dims;
    let zc = nz / 2;
    let yc = h / 2;
    let xy_name = format!("{prefix}_xy.f32");
    let xz_name = format!("{prefix}_xz.f32");
    let mut xy_bytes = Vec::with_capacity(w * h * 4);
    for &v in &vol[zc * h * w..(zc + 1) * h * w] {
        xy_bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(out_dir.join(&xy_name), xy_bytes)?;

    let mut xz_bytes = Vec::with_capacity(w * nz * 4);
    for z in 0..nz {
        for x in 0..w {
            xz_bytes.extend_from_slice(&vol[(z * h + yc) * w + x].to_le_bytes());
        }
    }
    std::fs::write(out_dir.join(&xz_name), xz_bytes)?;
    Ok((xy_name, xz_name))
}

/// 7. Export real XY + XZ slices for visual QA & publication comparison panels (`TS_01` + `NavItem_43 25%` dose).
fn run_export_slices(out_dir: &Path, ts01_json: &Path, nav43_json: &Path, nav43_cache: &Path, steps: usize) -> Result<()> {
    let (dev, label) = tifmrcview_lib::classify::device();
    std::fs::create_dir_all(out_dir)?;
    println!("================ Phase 2: Visual Slice Export ({label}) ================");
    let mut manifest: Vec<SliceEntry> = Vec::new();

    // -------- Panel A: TS_01 (bin=4, HIV-1 VLPs) --------
    {
        let ld = load_split_dataset(ts01_json, 4, 5)?;
        let (w, h, nz) = (ld.w, ld.h, 96usize);
        let dims = [w, h, nz];
        let g_tr = recon::Geometry::new(w, nz, &ld.tr_angles, 0.0)?;
        let mut cfg_flip = PhysicsConfig::new(ld.ds.optics.kv, ld.ds.optics.cs_mm, ld.ds.optics.amplitude, ld.px_out);
        cfg_flip.ctf_amplitude = false; cfg_flip.highpass_cyc = 0.0;
        let he_noise = estimate_tilt_noise(&ld.he_e, Some(&ld.he_o), w, h, ld.he_metas.len(), 32, NoiseMode::HalfDiffRadial, None)?;
        let wbp_e = reconstruct_wbp_baseline(&ld.tr_e, w, h, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
        let wbp_o = reconstruct_wbp_baseline(&ld.tr_o, w, h, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
        let wbp_full: Vec<f32> = wbp_e.iter().zip(&wbp_o).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let tilts_f32: Vec<f32> = ld.tr_angles.iter().map(|&a| a as f32).collect();

        let (n2n_e, n2n_o, _) = run_2d_n2n(&dev, &wbp_e, &wbp_o, dims, 400)?;
        let n2n_full: Vec<f32> = n2n_e.iter().zip(&n2n_o).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let (u3_full, _, _, _) = run_unet3d_baseline(&dev, &[&wbp_e, &wbp_o], dims, steps, 42)?;
        let ico_cfg = IcoSymConfig { cube: 64, width: 16, count: 96, steps, batch: 2, lr: 2.5e-3, loss_mode: LossMode::TemperedFisher, tilt_range: ld.tilt_range, seed: 42, ..Default::default() };
        let ico = train_icosym(&dev, &[&wbp_e, &wbp_o], dims, &ico_cfg)?;
        let ico_e = apply_icosym_single(&dev, &ico, &wbp_e, dims)?;
        let ico_o = apply_icosym_single(&dev, &ico, &wbp_o, dims)?;
        let ico_full = apply_icosym_full_dose(&dev, &ico, &[&wbp_e, &wbp_o], dims, IcoSymInferMode::CrossFold)?;
        let wcfg = WedgeCfg { cube: 64, count: 64, iterations: 1, steps: 120, batch: 1, base: 16, levels: 3, lr: 4e-4, seed: 42, ..Default::default() };
        let wedge_raw = wedge::train_halves_and_apply(&dev, &wbp_e, &wbp_o, dims, &tilts_f32, &wcfg, |_| {})?;
        let wedge_ico = wedge::train_halves_and_apply(&dev, &ico_e, &ico_o, dims, &tilts_f32, &wcfg, |_| {})?;

        for (tag, vol) in [
            ("ts01_wbp", &wbp_full),
            ("ts01_2dn2n", &n2n_full),
            ("ts01_unet3d", &u3_full),
            ("ts01_icosym", &ico_full),
            ("ts01_wedge_raw", &wedge_raw),
            ("ts01_wedge_icosym", &wedge_ico),
        ] {
            let ho = eval_heldout_tilts(vol, dims, &ld.he_full, &ld.he_metas, &he_noise, &cfg_flip, 0.0, ld.med_dtheta)?;
            let (xy, xz) = save_slices(out_dir, tag, vol, dims)?;
            manifest.push(SliceEntry {
                name: tag.to_string(), xy_file: xy, xz_file: xz, w, h, nz, pixel_a: ld.px_out,
                ho_mse: ho.whitened_mse_calibrated, ho_frc: ho.frc_overall, ref_cc: None, ref_fsc: None,
            });
        }
        eprintln!("  exported TS_01 slices ({w}x{h}x{nz})");
    }

    // -------- Panel B: NavItem_43 at 25% real Falcon 4i EER dose vs 75% independent ref --------
    {
        let ds: Dataset = serde_json::from_str(&std::fs::read_to_string(nav43_json)?)?;
        let a = ds.alignment.as_ref().context("missing alignment")?;
        let ctf = ds.ctf.as_ref().context("missing ctf")?;
        let kept: Vec<&tifmrcview_lib::tomo::View> = a.views.iter().filter(|v| !v.excluded).collect();
        let nv_all = kept.len();
        let bin = 8usize;
        let (w, h, nz) = (a.width / bin, a.height / bin, 96usize);
        let dims = [w, h, nz];
        let px_out = ds.optics.pixel_a.unwrap_or(7.626) * bin as f64;
        let bytes = std::fs::read(nav43_cache)?;
        let flat: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let stacks_k16: Vec<Vec<f32>> = flat.chunks(nv_all * w * h).map(|s| s.to_vec()).collect();
        let metas_all: Vec<TiltMeta> = kept
            .iter()
            .map(|v| {
                let psi = 90.0 - (a.axis + v.rotation);
                if let Some(f) = ctf.tilts.iter().find(|f| f.z == v.file_index) {
                    TiltMeta { angle_deg: v.refined(), df1_a: f.df1, df2_a: f.df2, angle_rad: (f.angle - psi).to_radians(), gradient: ctf.gradient, pre_dose: 0.0, tilt_dose: 0.0, transmission: 1.0 }
                } else { TiltMeta::simple(v.refined(), 30000.0) }
            })
            .collect();
        let angles_all: Vec<f64> = metas_all.iter().map(|m| m.angle_deg).collect();
        let (mut train_idx, mut held_idx) = (Vec::new(), Vec::new());
        for i in 0..nv_all { if i > 0 && i + 1 < nv_all && i % 5 == 2 { held_idx.push(i); } else { train_idx.push(i); } }
        let slice_views = |stack: &[f32], idxs: &[usize]| -> Vec<f32> {
            let mut out = Vec::with_capacity(idxs.len() * w * h);
            for &i in idxs { out.extend_from_slice(&stack[i * w * h..(i + 1) * w * h]); }
            out
        };
        let sum_sub = |range: std::ops::Range<usize>| -> Vec<f32> {
            let mut out = vec![0.0f32; nv_all * w * h];
            let inv = 1.0 / (range.end - range.start) as f32;
            for k in range { for (d, &v) in out.iter_mut().zip(&stacks_k16[k]) { *d += v * inv; } }
            out
        };
        let full_e = slice_views(&sum_sub(0..8), &held_idx);
        let full_o = slice_views(&sum_sub(8..16), &held_idx);
        let he_full: Vec<f32> = full_e.iter().zip(&full_o).map(|(&x, &y)| 0.5 * (x + y)).collect();
        let he_metas: Vec<TiltMeta> = held_idx.iter().map(|&i| metas_all[i].clone()).collect();
        let tr_angles: Vec<f64> = train_idx.iter().map(|&i| angles_all[i]).collect();
        let tr_metas: Vec<TiltMeta> = train_idx.iter().map(|&i| metas_all[i].clone()).collect();
        let mut diffs: Vec<f64> = angles_all.windows(2).map(|x| (x[1] - x[0]).abs()).filter(|&d| d > 1e-4).collect();
        diffs.sort_by(f64::total_cmp);
        let med_dtheta = diffs.get(diffs.len() / 2).copied().unwrap_or(2.0);
        let tilt_range = [tr_angles.iter().copied().fold(f64::INFINITY, f64::min) as f32, tr_angles.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32];
        let g_tr = recon::Geometry::new(w, nz, &tr_angles, 0.0)?;
        let mut cfg_flip = PhysicsConfig::new(ds.optics.kv, ds.optics.cs_mm, ds.optics.amplitude, px_out);
        cfg_flip.ctf_amplitude = false; cfg_flip.highpass_cyc = 0.0;
        let he_noise = estimate_tilt_noise(&full_e, Some(&full_o), w, h, he_metas.len(), 32, NoiseMode::HalfDiffRadial, None)?;
        let tilts_f32: Vec<f32> = tr_angles.iter().map(|&a| a as f32).collect();

        // 25% dose = folds 0..4; 75% independent ref = folds 4..16!
        let q_vols: Vec<Vec<f32>> = (0..4)
            .map(|q| reconstruct_wbp_baseline(&slice_views(&stacks_k16[q], &train_idx), w, h, &g_tr, &tr_metas, &cfg_flip, true))
            .collect::<Result<Vec<_>>>()?;
        let h0: Vec<f32> = q_vols[0].iter().zip(&q_vols[1]).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let h1: Vec<f32> = q_vols[2].iter().zip(&q_vols[3]).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let wbp_25: Vec<f32> = h0.iter().zip(&h1).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let ref_75 = reconstruct_wbp_baseline(&slice_views(&sum_sub(4..16), &train_idx), w, h, &g_tr, &tr_metas, &cfg_flip, true)?;
        let q_refs: Vec<&[f32]> = q_vols.iter().map(|v| v.as_slice()).collect();

        let (u3_25, _, _, _) = run_unet3d_baseline(&dev, &[&h0, &h1], dims, steps, 42)?;
        let m1_cfg = M1Config { cube: 64, width: 16, count: 96, steps, batch: 2, lr: 3e-3, loss_mode: LossMode::FisherWhitened, tilt_range, seed: 42, ..Default::default() };
        let m1_k4 = train_m1(&dev, &q_refs, dims, &m1_cfg)?;
        let out_m1_k4 = apply_m1_full_dose(&dev, &m1_k4, &q_refs, dims, DoseRescaleMode::RawFoldAvg)?;
        let ico_cfg = IcoSymConfig { cube: 64, width: 16, count: 96, steps, batch: 2, lr: 2.5e-3, loss_mode: LossMode::TemperedFisher, tilt_range, seed: 42, ..Default::default() };
        let ico_k4 = train_icosym(&dev, &q_refs, dims, &ico_cfg)?;
        let out_ico_k4 = apply_icosym_full_dose(&dev, &ico_k4, &q_refs, dims, IcoSymInferMode::CrossFold)?;
        let ico_h0 = apply_icosym_single(&dev, &ico_k4, &h0, dims)?;
        let ico_h1 = apply_icosym_single(&dev, &ico_k4, &h1, dims)?;
        let wcfg = WedgeCfg { cube: 64, count: 64, iterations: 1, steps: 120, batch: 1, base: 16, levels: 3, lr: 4e-4, seed: 42, ..Default::default() };
        let wedge_raw_25 = wedge::train_halves_and_apply(&dev, &h0, &h1, dims, &tilts_f32, &wcfg, |_| {})?;
        let wedge_ico_25 = wedge::train_halves_and_apply(&dev, &ico_h0, &ico_h1, dims, &tilts_f32, &wcfg, |_| {})?;

        for (tag, vol) in [
            ("nav43_25_wbp", &wbp_25),
            ("nav43_25_unet3d_k2", &u3_25),
            ("nav43_25_m1_k4", &out_m1_k4),
            ("nav43_25_icosym_k4", &out_ico_k4),
            ("nav43_25_wedge_raw", &wedge_raw_25),
            ("nav43_25_wedge_icosym", &wedge_ico_25),
            ("nav43_75_indep_ref", &ref_75),
        ] {
            let ho = eval_heldout_tilts(vol, dims, &he_full, &he_metas, &he_noise, &cfg_flip, 0.0, med_dtheta)?;
            let cc = pearson_cc(vol, &ref_75);
            let (_, _, _, fa) = radial_3d_fsc(vol, &ref_75, dims);
            let (xy, xz) = save_slices(out_dir, tag, vol, dims)?;
            manifest.push(SliceEntry {
                name: tag.to_string(), xy_file: xy, xz_file: xz, w, h, nz, pixel_a: px_out,
                ho_mse: ho.whitened_mse_calibrated, ho_frc: ho.frc_overall, ref_cc: Some(cc), ref_fsc: Some(fa),
            });
        }
        eprintln!("  exported NavItem_43 25% dose slices ({w}x{h}x{nz})");
    }

    std::fs::write(out_dir.join("manifest.json"), serde_json::to_string_pretty(&manifest)?)?;
    println!("Wrote {} entries to {}/manifest.json", manifest.len(), out_dir.display());
    Ok(())
}

/// 8. Isolated single-method profiling target (wrap with `/usr/bin/time -l` for exact
///    Peak RSS & Peak Memory Footprint per method on matched hardware & tomogram).
fn run_profile_one(method: &str, tomo_json: &Path, bin: usize, nz: usize, steps: usize) -> Result<()> {
    let (dev, label) = tifmrcview_lib::classify::device();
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
    let wbp_full: Vec<f32> = wbp_e.iter().zip(&wbp_o).map(|(&a, &b)| 0.5 * (a + b)).collect();
    let tilts_f32: Vec<f32> = ld.tr_angles.iter().map(|&a| a as f32).collect();

    let (params, train_s, infer_1x_s, infer_full_s, out_vol): (usize, f64, f64, f64, Vec<f32>) = match method {
        "wbp" => (0, 0.0, 0.0, 0.0, wbp_full),
        "2dn2n" => {
            let t0 = Instant::now();
            let picks: Vec<usize> = (0..nz).step_by((nz / 48).max(1)).collect();
            let mut pairs = Vec::new();
            for &z in &picks {
                let a = wbp_e[z * w * h..(z + 1) * w * h].to_vec();
                let b = wbp_o[z * w * h..(z + 1) * w * h].to_vec();
                pairs.push((a.clone(), b.clone()));
                pairs.push((b, a));
            }
            let imgs: Vec<Img<'_>> = pairs.iter().map(|(a, b)| Img { a, b: Some(b), w, h }).collect();
            let cfg = N2nConfig { steps: 400, batch: 8, patch: 64.min(w).min(h) / 4 * 4, lr: 1e-3, seed: 0x5eed };
            let fit_res = fit(&[dev.clone()], &imgs, Mode::Frames, &cfg, &Fitting::default(), |_, _, _| {}, &mut |_, _, _, _, _| {})?;
            let tr_s = t0.elapsed().as_secs_f64();
            let model = Learned { net: fit_res.net, mode: Mode::Frames, mean: fit_res.mean, std: fit_res.std, loss: fit_res.loss, source: "p2".into(), bin: 1 };
            let t1 = Instant::now();
            let mut d_ev = vec![0.0f32; nz * w * h];
            for z in 0..nz {
                d_ev[z * w * h..(z + 1) * w * h].copy_from_slice(&model.apply(&dev, &wbp_e[z * w * h..(z + 1) * w * h], w, h));
            }
            let i1_s = t1.elapsed().as_secs_f64();
            let mut d_od = vec![0.0f32; nz * w * h];
            for z in 0..nz {
                d_od[z * w * h..(z + 1) * w * h].copy_from_slice(&model.apply(&dev, &wbp_o[z * w * h..(z + 1) * w * h], w, h));
            }
            let if_s = t1.elapsed().as_secs_f64();
            let full: Vec<f32> = d_ev.iter().zip(&d_od).map(|(&a, &b)| 0.5 * (a + b)).collect();
            (model.net.num_params(), tr_s, i1_s, if_s, full)
        }
        "unet3d" => {
            let t0 = Instant::now();
            let (folds, mean, std) = standardize_folds(&[&wbp_e, &wbp_o], dims)?;
            let n = 64usize;
            let n3 = n * n * n;
            let ad = dev.clone().autodiff();
            ad.seed(42);
            let arch = NetArch { norm: NormKind::None, n_conv: 2, slope: 0.1, resblock: false, skip: SkipKind::Off, max_ch: 128 };
            let mut net = Unet3d::new_with_arch(16, 3, arch, &ad);
            let mut opt = adamw(1e-4);
            let taper_ad = Tensor::<5>::from_data(TensorData::new(build_taper_3d(n, 6), [1, 1, n, n, n]), &ad);
            let mut rng = Rng(43);
            let pick_ax = |rng: &mut Rng, len: usize, ax: usize| -> isize {
                if len <= n { return (len as isize - n as isize) / 2; }
                let m = if ax < 2 { (len / 16).min((len - n) / 2) } else { 0 };
                (m + rng.below(len - n - 2 * m + 1)) as isize
            };
            let origins: Vec<[isize; 3]> = (0..96).map(|_| [pick_ax(&mut rng, w, 0), pick_ax(&mut rng, h, 1), pick_ax(&mut rng, nz, 2)]).collect();
            for step in 1..=steps {
                let prog = (step - 1) as f64 / steps.max(1) as f64;
                let lr = 1e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos()));
                let mut inp_flat = Vec::with_capacity(2 * n3);
                let mut tgt_flat = Vec::with_capacity(2 * n3);
                for bi in 0..2 {
                    let o = origins[rng.below(origins.len())];
                    let k_tgt = (step + bi) % 2;
                    inp_flat.extend_from_slice(&folds[1 - k_tgt].cube(o, [n; 3]));
                    tgt_flat.extend_from_slice(&folds[k_tgt].cube(o, [n; 3]));
                }
                let x = Tensor::<5>::from_data(TensorData::new(inp_flat, [2, 1, n, n, n]), &ad);
                let y = Tensor::<5>::from_data(TensorData::new(tgt_flat, [2, 1, n, n, n]), &ad);
                let loss = ((net.forward(x) - y) * taper_ad.clone()).powf_scalar(2.0).mean();
                let lv = loss.clone().into_data().convert::<f32>().try_into_vec::<f32>().unwrap()[0];
                if lv.is_finite() {
                    let grads = GradientsParams::from_grads(loss.backward(), &net);
                    net = opt.step(lr, net, grads);
                }
            }
            let valid = net.valid();
            let tr_s = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let mut tick = |_: usize, _: usize| Ok(());
            let d0: Vec<f32> = wedge::apply(&dev, &valid, &folds[0], [0, 0, 0], dims, &mut tick)?.into_iter().map(|x| x * std + mean).collect();
            let i1_s = t1.elapsed().as_secs_f64();
            let d1: Vec<f32> = wedge::apply(&dev, &valid, &folds[1], [0, 0, 0], dims, &mut tick)?.into_iter().map(|x| x * std + mean).collect();
            let if_s = t1.elapsed().as_secs_f64();
            let full: Vec<f32> = d0.iter().zip(&d1).map(|(&a, &b)| 0.5 * (a + b)).collect();
            (valid.num_params(), tr_s, i1_s, if_s, full)
        }
        "m1" => {
            let cfg = M1Config { cube: 64, width: 16, count: 96, steps, batch: 2, lr: 3e-3, loss_mode: LossMode::FisherWhitened, tilt_range: ld.tilt_range, seed: 42, ..Default::default() };
            let t0 = Instant::now();
            let m1 = train_m1(&dev, &[&wbp_e, &wbp_o], dims, &cfg)?;
            let tr_s = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let _ = apply_m1_single(&dev, &m1, &wbp_full, dims, None)?;
            let i1_s = t1.elapsed().as_secs_f64();
            let t2 = Instant::now();
            let out = apply_m1_full_dose(&dev, &m1, &[&wbp_e, &wbp_o], dims, DoseRescaleMode::RawFoldAvg)?;
            let if_s = t2.elapsed().as_secs_f64();
            (m1.report.param_count, tr_s, i1_s, if_s, out)
        }
        "symkpn" => {
            let cfg = SymConfig { cube: 64, width: 24, count: 96, steps, batch: 2, lr: 2e-3, loss_mode: LossMode::FisherWhitened, tilt_range: ld.tilt_range, seed: 42, ..Default::default() };
            let t0 = Instant::now();
            let sym = train_sym(&dev, &[&wbp_e, &wbp_o], dims, &cfg)?;
            let tr_s = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let _ = apply_sym_full_dose(&dev, &sym, &[&wbp_e, &wbp_o], dims, SymInferMode::SinglePassFull)?;
            let i1_s = t1.elapsed().as_secs_f64();
            let t2 = Instant::now();
            let out = apply_sym_full_dose(&dev, &sym, &[&wbp_e, &wbp_o], dims, SymInferMode::CrossFold)?;
            let if_s = t2.elapsed().as_secs_f64();
            (sym.report.param_count, tr_s, i1_s, if_s, out)
        }
        "icosym" => {
            let cfg = IcoSymConfig { cube: 64, width: 16, count: 96, steps, batch: 2, lr: 2.5e-3, loss_mode: LossMode::TemperedFisher, tilt_range: ld.tilt_range, seed: 42, ..Default::default() };
            let t0 = Instant::now();
            let ico = train_icosym(&dev, &[&wbp_e, &wbp_o], dims, &cfg)?;
            let tr_s = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let _ = apply_icosym_single(&dev, &ico, &wbp_full, dims)?;
            let i1_s = t1.elapsed().as_secs_f64();
            let t2 = Instant::now();
            let out = apply_icosym_full_dose(&dev, &ico, &[&wbp_e, &wbp_o], dims, IcoSymInferMode::CrossFold)?;
            let if_s = t2.elapsed().as_secs_f64();
            (ico.report.param_count, tr_s, i1_s, if_s, out)
        }
        "wedge_raw" => {
            let wcfg = WedgeCfg { cube: 64, count: 64, iterations: 1, steps: 120, batch: 1, base: 16, levels: 3, lr: 4e-4, seed: 42, ..Default::default() };
            let t0 = Instant::now();
            let out = wedge::train_halves_and_apply(&dev, &wbp_e, &wbp_o, dims, &tilts_f32, &wcfg, |_| {})?;
            let tot = t0.elapsed().as_secs_f64();
            (600_000, tot, 0.0, 0.0, out)
        }
        "wedge_icosym" => {
            let cfg = IcoSymConfig { cube: 64, width: 16, count: 96, steps, batch: 2, lr: 2.5e-3, loss_mode: LossMode::TemperedFisher, tilt_range: ld.tilt_range, seed: 42, ..Default::default() };
            let t0 = Instant::now();
            let ico = train_icosym(&dev, &[&wbp_e, &wbp_o], dims, &cfg)?;
            let ie = apply_icosym_single(&dev, &ico, &wbp_e, dims)?;
            let io = apply_icosym_single(&dev, &ico, &wbp_o, dims)?;
            let den_s = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let wcfg = WedgeCfg { cube: 64, count: 64, iterations: 1, steps: 120, batch: 1, base: 16, levels: 3, lr: 4e-4, seed: 42, ..Default::default() };
            let out = wedge::train_halves_and_apply(&dev, &ie, &io, dims, &tilts_f32, &wcfg, |_| {})?;
            let wedge_s = t1.elapsed().as_secs_f64();
            (ico.report.param_count, den_s, wedge_s, den_s + wedge_s, out)
        }
        other => bail!("unknown profile method {other:?}"),
    };

    let ho = eval_heldout_tilts(&out_vol, dims, &ld.he_full, &ld.he_metas, &he_noise, &cfg_flip, 0.0, ld.med_dtheta)?;
    println!(
        "PROFILE | dev={label} | method={method:<12} | grid={w}x{h}x{nz} | params={params:>7} | train={train_s:5.1}s | inf1x={infer_1x_s:4.1}s | infFull={infer_full_s:4.1}s | total={:5.1}s | MSE={:.5} | FRC={:.4}",
        train_s + infer_full_s, ho.whitened_mse_calibrated, ho.frc_overall
    );
    Ok(())
}

/// 9. Controlled H1–H4 ablation suite for `IcoSym-3D v3` across three orthogonal regimes:
///    (A) TS_01 bin=4 (21.6 Å/px high-SNR), (B) TS_01 bin=2 (10.8 Å/px real Thon rings),
///    and (C) NavItem_43 real Falcon 4i EER at 50% & 25% dose (K=4 vs 50%/75% disjoint 3D ref).
fn run_ablate_v3(ts01_json: &Path, nav43_json: &Path, nav43_cache: &Path, steps: usize) -> Result<()> {
    let (dev, label) = tifmrcview_lib::classify::device();
    println!("================ IcoSym-3D v3 Controlled Ablation ({label}, steps={steps}) ================");

    let arms: Vec<(&str, bool, bool, bool)> = vec![
        // (name, fullk_val, snr_precond, deep_context)
        ("v2_exact (fused cat stem)",     false, false, false),
        ("+fullK_val",                    true,  false, false),
        ("+fullK_val +H2 (SNR precond)",  true,  true,  false),
        ("+fullK_val +H4 (level-3 8^3)",  true,  false, true),
        ("+fullK_val +H2 +H4 (v3 cand)",  true,  true,  true),
    ];

    // --- Regime A: TS_01 bin=4 (21.6 Å/px) ---
    {
        println!("\n--- [Regime A: TS_01 bin=4 (21.60 Å/px, K=2)] ---");
        let ld = load_split_dataset(ts01_json, 4, 5)?;
        let (w, h, nz) = (ld.w, ld.h, 96usize);
        let dims = [w, h, nz];
        let g_tr = recon::Geometry::new(w, nz, &ld.tr_angles, 0.0)?;
        let mut cfg_flip = PhysicsConfig::new(ld.ds.optics.kv, ld.ds.optics.cs_mm, ld.ds.optics.amplitude, ld.px_out);
        cfg_flip.ctf_amplitude = false; cfg_flip.highpass_cyc = 0.0;
        let he_noise = estimate_tilt_noise(&ld.he_e, Some(&ld.he_o), w, h, ld.he_metas.len(), 32, NoiseMode::HalfDiffRadial, None)?;
        let wbp_e = reconstruct_wbp_baseline(&ld.tr_e, w, h, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
        let wbp_o = reconstruct_wbp_baseline(&ld.tr_o, w, h, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
        for &(name, fv, h2, h4) in &arms {
            let cfg = IcoSymConfig {
                cube: 64, width: 16, count: 96, steps, batch: 2, lr: 2.5e-3,
                loss_mode: LossMode::TemperedFisher, tilt_range: ld.tilt_range, seed: 42,
                fullk_val: fv, snr_precond: h2, deep_context: h4, ..Default::default()
            };
            let m = train_icosym(&dev, &[&wbp_e, &wbp_o], dims, &cfg)?;
            let out = apply_icosym_full_dose(&dev, &m, &[&wbp_e, &wbp_o], dims, IcoSymInferMode::CrossFold)?;
            let ho = eval_heldout_tilts(&out, dims, &ld.he_full, &ld.he_metas, &he_noise, &cfg_flip, 0.0, ld.med_dtheta)?;
            println!(
                "  {:<30} | p={:>6} | best={:>3} | MSE={:.5} | FRC={:.4} (ov={:.4}, mid={:.4}, hi={:.4}) | {:4.1}s",
                name, m.report.param_count, m.report.best_step, ho.whitened_mse_calibrated,
                ho.frc_overall, ho.frc_overlap, ho.frc_mid, ho.frc_high, m.report.elapsed_sec
            );
        }
    }

    // --- Regime B: TS_01 bin=2 (10.80 Å/px, real Thon rings, 256x256x96) ---
    {
        println!("\n--- [Regime B: TS_01 bin=2 (10.80 Å/px, Real Thon Rings, K=2)] ---");
        let ld = load_split_dataset(ts01_json, 2, 5)?;
        let (w_full, h_full) = (ld.w, ld.h);
        let (cw, ch, nz) = (256usize.min(w_full), 256usize.min(h_full), 96usize);
        let (x0, y0) = ((w_full - cw) / 2, (h_full - ch) / 2);
        let crop_s = |stack: &[f32], nv: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; nv * cw * ch];
            for v in 0..nv {
                for y in 0..ch {
                    out[(v * ch + y) * cw..(v * ch + y + 1) * cw]
                        .copy_from_slice(&stack[(v * h_full + y0 + y) * w_full + x0..(v * h_full + y0 + y) * w_full + x0 + cw]);
                }
            }
            out
        };
        let (nv_tr, nv_he) = (ld.tr_metas.len(), ld.he_metas.len());
        let (tr_e, tr_o) = (crop_s(&ld.tr_e, nv_tr), crop_s(&ld.tr_o, nv_tr));
        let (he_e, he_o) = (crop_s(&ld.he_e, nv_he), crop_s(&ld.he_o, nv_he));
        let he_full: Vec<f32> = he_e.iter().zip(&he_o).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let dims = [cw, ch, nz];
        let g_tr = recon::Geometry::new(cw, nz, &ld.tr_angles, 0.0)?;
        let mut cfg_flip = PhysicsConfig::new(ld.ds.optics.kv, ld.ds.optics.cs_mm, ld.ds.optics.amplitude, ld.px_out);
        cfg_flip.ctf_amplitude = false; cfg_flip.highpass_cyc = 0.0; cfg_flip.slab_defocus_a = 500.0;
        let he_noise = estimate_tilt_noise(&he_e, Some(&he_o), cw, ch, nv_he, 32, NoiseMode::HalfDiffRadial, None)?;
        let wbp_e = reconstruct_wbp_baseline(&tr_e, cw, ch, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
        let wbp_o = reconstruct_wbp_baseline(&tr_o, cw, ch, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
        for &(name, fv, h2, h4) in &arms {
            let cfg = IcoSymConfig {
                cube: 64, width: 16, count: 96, steps, batch: 2, lr: 2.5e-3,
                loss_mode: LossMode::TemperedFisher, tilt_range: ld.tilt_range, seed: 42,
                fullk_val: fv, snr_precond: h2, deep_context: h4, ..Default::default()
            };
            let m = train_icosym(&dev, &[&wbp_e, &wbp_o], dims, &cfg)?;
            let out = apply_icosym_full_dose(&dev, &m, &[&wbp_e, &wbp_o], dims, IcoSymInferMode::CrossFold)?;
            let ho = eval_heldout_tilts(&out, dims, &he_full, &ld.he_metas, &he_noise, &cfg_flip, 0.0, ld.med_dtheta)?;
            println!(
                "  {:<30} | p={:>6} | best={:>3} | MSE={:.5} | FRC={:.4} (ov={:.4}, mid={:.4}, hi={:.4}) | {:4.1}s",
                name, m.report.param_count, m.report.best_step, ho.whitened_mse_calibrated,
                ho.frc_overall, ho.frc_overlap, ho.frc_mid, ho.frc_high, m.report.elapsed_sec
            );
        }
    }

    // --- Regime C: NavItem_43 Real EER 50% & 25% Dose (K=4) ---
    {
        let ds: Dataset = serde_json::from_str(&std::fs::read_to_string(nav43_json)?)?;
        let a = ds.alignment.as_ref().context("missing alignment")?;
        let ctf = ds.ctf.as_ref().context("missing ctf")?;
        let kept: Vec<&tifmrcview_lib::tomo::View> = a.views.iter().filter(|v| !v.excluded).collect();
        let nv_all = kept.len();
        let bin = 8usize;
        let (w, h, nz) = (a.width / bin, a.height / bin, 96usize);
        let dims = [w, h, nz];
        let px_out = ds.optics.pixel_a.unwrap_or(7.626) * bin as f64;
        let bytes = std::fs::read(nav43_cache)?;
        let flat: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let stacks_k16: Vec<Vec<f32>> = flat.chunks(nv_all * w * h).map(|s| s.to_vec()).collect();
        let metas_all: Vec<TiltMeta> = kept.iter().map(|v| {
            let psi = 90.0 - (a.axis + v.rotation);
            if let Some(f) = ctf.tilts.iter().find(|f| f.z == v.file_index) {
                TiltMeta { angle_deg: v.refined(), df1_a: f.df1, df2_a: f.df2, angle_rad: (f.angle - psi).to_radians(), gradient: ctf.gradient, pre_dose: 0.0, tilt_dose: 0.0, transmission: 1.0 }
            } else { TiltMeta::simple(v.refined(), 30000.0) }
        }).collect();
        let angles_all: Vec<f64> = metas_all.iter().map(|m| m.angle_deg).collect();
        let (mut train_idx, mut held_idx) = (Vec::new(), Vec::new());
        for i in 0..nv_all { if i > 0 && i + 1 < nv_all && i % 5 == 2 { held_idx.push(i); } else { train_idx.push(i); } }
        let slice_views = |stack: &[f32], idxs: &[usize]| -> Vec<f32> {
            let mut out = Vec::with_capacity(idxs.len() * w * h);
            for &i in idxs { out.extend_from_slice(&stack[i * w * h..(i + 1) * w * h]); }
            out
        };
        let sum_sub = |range: std::ops::Range<usize>| -> Vec<f32> {
            let mut out = vec![0.0f32; nv_all * w * h];
            let inv = 1.0 / (range.end - range.start) as f32;
            for k in range { for (d, &v) in out.iter_mut().zip(&stacks_k16[k]) { *d += v * inv; } }
            out
        };
        let full_e = slice_views(&sum_sub(0..8), &held_idx);
        let full_o = slice_views(&sum_sub(8..16), &held_idx);
        let he_full: Vec<f32> = full_e.iter().zip(&full_o).map(|(&x, &y)| 0.5 * (x + y)).collect();
        let he_metas: Vec<TiltMeta> = held_idx.iter().map(|&i| metas_all[i].clone()).collect();
        let tr_angles: Vec<f64> = train_idx.iter().map(|&i| angles_all[i]).collect();
        let tr_metas: Vec<TiltMeta> = train_idx.iter().map(|&i| metas_all[i].clone()).collect();
        let mut diffs: Vec<f64> = angles_all.windows(2).map(|x| (x[1] - x[0]).abs()).filter(|&d| d > 1e-4).collect();
        diffs.sort_by(f64::total_cmp);
        let med_dtheta = diffs.get(diffs.len() / 2).copied().unwrap_or(2.0);
        let tilt_range = [tr_angles.iter().copied().fold(f64::INFINITY, f64::min) as f32, tr_angles.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32];
        let g_tr = recon::Geometry::new(w, nz, &tr_angles, 0.0)?;
        let mut cfg_flip = PhysicsConfig::new(ds.optics.kv, ds.optics.cs_mm, ds.optics.amplitude, px_out);
        cfg_flip.ctf_amplitude = false; cfg_flip.highpass_cyc = 0.0;
        let he_noise = estimate_tilt_noise(&full_e, Some(&full_o), w, h, he_metas.len(), 32, NoiseMode::HalfDiffRadial, None)?;

        for &(d_lbl, n_sub) in &[("50% dose (8/16, K=4)", 8usize), ("25% dose (4/16, K=4)", 4usize)] {
            println!("\n--- [Regime C: NavItem_43 {d_lbl}] ---");
            let qsz = n_sub / 4;
            let q_vols: Vec<Vec<f32>> = (0..4)
                .map(|q| reconstruct_wbp_baseline(&slice_views(&sum_sub(q * qsz..(q + 1) * qsz), &train_idx), w, h, &g_tr, &tr_metas, &cfg_flip, true))
                .collect::<Result<Vec<_>>>()?;
            let q_refs: Vec<&[f32]> = q_vols.iter().map(|v| v.as_slice()).collect();
            let ref_vol = reconstruct_wbp_baseline(&slice_views(&sum_sub(n_sub..16), &train_idx), w, h, &g_tr, &tr_metas, &cfg_flip, true)?;
            for &(name, fv, h2, h4) in &arms {
                let cfg = IcoSymConfig {
                    cube: 64, width: 16, count: 96, steps, batch: 2, lr: 2.5e-3,
                    loss_mode: LossMode::TemperedFisher, tilt_range, seed: 42,
                    fullk_val: fv, snr_precond: h2, deep_context: h4, ..Default::default()
                };
                let m = train_icosym(&dev, &q_refs, dims, &cfg)?;
                let out = apply_icosym_full_dose(&dev, &m, &q_refs, dims, IcoSymInferMode::CrossFold)?;
                let ho = eval_heldout_tilts(&out, dims, &he_full, &he_metas, &he_noise, &cfg_flip, 0.0, med_dtheta)?;
                let cc = pearson_cc(&out, &ref_vol);
                let (_, _, fhi, fa) = radial_3d_fsc(&out, &ref_vol, dims);
                println!(
                    "  {:<30} | best={:>3} | HO_MSE={:.5} | HO_FRC={:.4} (hi={:.4}) | Ref3D CC={:.4} FSC={:.4} (hi={:.4}) | {:4.1}s",
                    name, m.report.best_step, ho.whitened_mse_calibrated, ho.frc_overall, ho.frc_high,
                    cc, fa, fhi, m.report.elapsed_sec
                );
            }
        }
    }
    Ok(())
}

/// 10. Clean multi-dataset head-to-head benchmark (`WBP`, `2D-N2N`, `3D-UNet`, `M_1`, `IcoSym-3D`,
///     `Wedge3D Raw`, `Wedge3D on IcoSym`) on any `.tomo.json` dataset.
fn run_multi_bench(tomo_json: &Path, bin: usize, nz: usize, steps: usize) -> Result<()> {
    let (dev, label) = tifmrcview_lib::classify::device();
    let ld = load_split_dataset(tomo_json, bin, 5)?;
    let (w, h) = (ld.w, ld.h);
    let dims = [w, h, nz];
    println!("================ Multi-Dataset Head-to-Head ({label}) ================");
    println!(
        "Dataset: {} | grid={w}x{h}x{nz} | px={:.2} Å/px | train={}, held={} | tilt=[{:.1}°, {:.1}°]",
        tomo_json.display(), ld.px_out, ld.tr_metas.len(), ld.he_metas.len(), ld.tilt_range[0], ld.tilt_range[1]
    );
    let g_tr = recon::Geometry::new(w, nz, &ld.tr_angles, 0.0)?;
    let mut cfg_flip = PhysicsConfig::new(ld.ds.optics.kv, ld.ds.optics.cs_mm, ld.ds.optics.amplitude, ld.px_out);
    cfg_flip.ctf_amplitude = false; cfg_flip.highpass_cyc = 0.0;
    let he_noise = estimate_tilt_noise(&ld.he_e, Some(&ld.he_o), w, h, ld.he_metas.len(), 32, NoiseMode::HalfDiffRadial, None)?;
    let wbp_e = reconstruct_wbp_baseline(&ld.tr_e, w, h, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
    let wbp_o = reconstruct_wbp_baseline(&ld.tr_o, w, h, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
    let wbp_full: Vec<f32> = wbp_e.iter().zip(&wbp_o).map(|(&a, &b)| 0.5 * (a + b)).collect();
    let tilts_f32: Vec<f32> = ld.tr_angles.iter().map(|&a| a as f32).collect();

    let (n2n_e, n2n_o, t_n2n) = run_2d_n2n(&dev, &wbp_e, &wbp_o, dims, 400)?;
    let n2n_full: Vec<f32> = n2n_e.iter().zip(&n2n_o).map(|(&a, &b)| 0.5 * (a + b)).collect();
    let (u3_full, u3_e, u3_o, t_u3) = run_unet3d_baseline(&dev, &[&wbp_e, &wbp_o], dims, steps, 42)?;
    let m1_cfg = M1Config { cube: 64, width: 16, count: 96, steps, batch: 2, lr: 3e-3, loss_mode: LossMode::FisherWhitened, tilt_range: ld.tilt_range, seed: 42, ..Default::default() };
    let m1 = train_m1(&dev, &[&wbp_e, &wbp_o], dims, &m1_cfg)?;
    let m1_e = apply_m1_single(&dev, &m1, &wbp_e, dims, None)?;
    let m1_o = apply_m1_single(&dev, &m1, &wbp_o, dims, None)?;
    let m1_full = apply_m1_full_dose(&dev, &m1, &[&wbp_e, &wbp_o], dims, DoseRescaleMode::RawFoldAvg)?;
    let ico_cfg = IcoSymConfig { cube: 64, width: 16, count: 96, steps, batch: 2, lr: 2.5e-3, loss_mode: LossMode::TemperedFisher, tilt_range: ld.tilt_range, seed: 42, ..Default::default() };
    let ico = train_icosym(&dev, &[&wbp_e, &wbp_o], dims, &ico_cfg)?;
    let ico_e = apply_icosym_single(&dev, &ico, &wbp_e, dims)?;
    let ico_o = apply_icosym_single(&dev, &ico, &wbp_o, dims)?;
    let ico_cr = apply_icosym_full_dose(&dev, &ico, &[&wbp_e, &wbp_o], dims, IcoSymInferMode::CrossFold)?;
    let ico_1x = apply_icosym_full_dose(&dev, &ico, &[&wbp_e, &wbp_o], dims, IcoSymInferMode::SinglePassFull)?;
    let wcfg = WedgeCfg { cube: 64, count: 64, iterations: 1, steps: 120, batch: 1, base: 16, levels: 3, lr: 4e-4, seed: 42, ..Default::default() };
    let t_wr = Instant::now();
    let wedge_raw = wedge::train_halves_and_apply(&dev, &wbp_e, &wbp_o, dims, &tilts_f32, &wcfg, |_| {})?;
    let twr_s = t_wr.elapsed().as_secs_f64();
    let t_wi = Instant::now();
    let wedge_ico = wedge::train_halves_and_apply(&dev, &ico_e, &ico_o, dims, &tilts_f32, &wcfg, |_| {})?;
    let twi_s = t_wi.elapsed().as_secs_f64();

    let eval_row = |name: &str, vol: &[f32], de: Option<&[f32]>, do_: Option<&[f32]>, sec: f64| -> Result<()> {
        let ho = eval_heldout_tilts(vol, dims, &ld.he_full, &ld.he_metas, &he_noise, &cfg_flip, 0.0, ld.med_dtheta)?;
        if let (Some(e), Some(o)) = (de, do_) {
            let cr = cref_bias_variance(&wbp_e, &wbp_o, e, o, dims, 16);
            println!(
                "  {:<24} | MSE={:.5} | FRC={:.4} (ov={:.4}, mid={:.4}, hi={:.4}) | CrefS={:.4} B/S={:.3} NR={:+.2}dB | {:4.1}s",
                name, ho.whitened_mse_calibrated, ho.frc_overall, ho.frc_overlap, ho.frc_mid, ho.frc_high,
                cr.mean_corr_true_sig, cr.total_bias_to_sig, cr.total_noise_reduction_db, sec
            );
        } else {
            println!(
                "  {:<24} | MSE={:.5} | FRC={:.4} (ov={:.4}, mid={:.4}, hi={:.4}) | {:4.1}s",
                name, ho.whitened_mse_calibrated, ho.frc_overall, ho.frc_overlap, ho.frc_mid, ho.frc_high, sec
            );
        }
        Ok(())
    };
    eval_row("WBP+flip (Raw)", &wbp_full, Some(&wbp_e), Some(&wbp_o), 0.0)?;
    eval_row("2D-N2N (Metal)", &n2n_full, Some(&n2n_e), Some(&n2n_o), t_n2n)?;
    eval_row("3D-UNet (base16)", &u3_full, Some(&u3_e), Some(&u3_o), t_u3)?;
    eval_row("M1 Ico (88k)", &m1_full, Some(&m1_e), Some(&m1_o), m1.report.elapsed_sec)?;
    eval_row("IcoSym-3D (Cross)", &ico_cr, Some(&ico_e), Some(&ico_o), ico.report.elapsed_sec)?;
    eval_row("IcoSym-3D (1xFull)", &ico_1x, Some(&ico_e), Some(&ico_o), ico.report.elapsed_sec)?;
    eval_row("Wedge3D on Raw", &wedge_raw, None, None, twr_s)?;
    eval_row("Wedge3D on IcoSym", &wedge_ico, None, None, twi_s)?;
    Ok(())
}

/// Trains a standard `3D-UNet` (`base=16, levels=3`) and returns the trained `Net` so it can be
/// applied fairly in zero-shot cross-tomogram tests alongside `IcoSym-3D`.
fn train_unet3d_model(dev: &Device, folds_raw: &[&[f32]], dims: [usize; 3], steps: usize, seed: u64) -> Result<(Unet3d, f64)> {
    let t0 = Instant::now();
    let (folds, _, _) = standardize_folds(folds_raw, dims)?;
    let k_folds = folds.len();
    let n = 64usize;
    let n3 = n * n * n;
    let ad = dev.clone().autodiff();
    ad.seed(seed);
    let arch = NetArch { norm: NormKind::None, n_conv: 2, slope: 0.1, resblock: false, skip: SkipKind::Off, max_ch: 128 };
    let mut net = Unet3d::new_with_arch(16, 3, arch, &ad);
    let mut opt = adamw(1e-4);
    let taper_ad = Tensor::<5>::from_data(TensorData::new(build_taper_3d(n, 6), [1, 1, n, n, n]), &ad);
    let mut rng = Rng(seed | 1);
    let pick_ax = |rng: &mut Rng, len: usize, ax: usize| -> isize {
        if len <= n { return (len as isize - n as isize) / 2; }
        let m = if ax < 2 { (len / 16).min((len - n) / 2) } else { 0 };
        (m + rng.below(len - n - 2 * m + 1)) as isize
    };
    let origins: Vec<[isize; 3]> = (0..96).map(|_| [pick_ax(&mut rng, dims[0], 0), pick_ax(&mut rng, dims[1], 1), pick_ax(&mut rng, dims[2], 2)]).collect();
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
            let mut inp = vec![0.0f32; n3];
            let mut tgt = vec![0.0f32; n3];
            for (fi, fv) in folds.iter().enumerate() {
                let c = fv.cube(o, [n; 3]);
                if fi == k_tgt { tgt = c; } else {
                    for (d, &v) in inp.iter_mut().zip(&c) { *d += v * inv_km1; }
                }
            }
            inp_flat.extend_from_slice(&inp);
            tgt_flat.extend_from_slice(&tgt);
        }
        let x = Tensor::<5>::from_data(TensorData::new(inp_flat, [bsz, 1, n, n, n]), &ad);
        let y = Tensor::<5>::from_data(TensorData::new(tgt_flat, [bsz, 1, n, n, n]), &ad);
        let loss = ((net.forward(x) - y) * taper_ad.clone()).powf_scalar(2.0).mean();
        let lv = loss.clone().into_data().convert::<f32>().try_into_vec::<f32>().unwrap()[0];
        if lv.is_finite() {
            let grads = GradientsParams::from_grads(loss.backward(), &net);
            net = opt.step(lr, net, grads);
        }
    }
    Ok((net.valid(), t0.elapsed().as_secs_f64()))
}

fn apply_unet3d_zeroshot(dev: &Device, net: &Unet3d, ev: &[f32], od: &[f32], dims: [usize; 3]) -> Result<(Vec<f32>, f64)> {
    let t0 = Instant::now();
    let (folds, mean, std) = standardize_folds(&[ev, od], dims)?;
    let mut tick = |_: usize, _: usize| Ok(());
    let d0: Vec<f32> = wedge::apply(dev, net, &folds[0], [0, 0, 0], dims, &mut tick)?.into_iter().map(|x| x * std + mean).collect();
    let d1: Vec<f32> = wedge::apply(dev, net, &folds[1], [0, 0, 0], dims, &mut tick)?.into_iter().map(|x| x * std + mean).collect();
    let full: Vec<f32> = d0.iter().zip(&d1).map(|(&a, &b)| 0.5 * (a + b)).collect();
    Ok((full, t0.elapsed().as_secs_f64()))
}

/// 11. Cross-Tomogram & Cross-Specimen Zero-Shot Generalization Benchmark:
///     Trains `IcoSym-3D` (68k, 0.27 MB) and `3D-UNet` (1.65M, 6.59 MB) ONCE on `NavItem_40`
///     (and once on `TS_01`), then evaluates zero-shot (~2 s) on unseen cellular lamellae
///     (`Nav42`, `Nav43`, `Nav34`) AND extreme cross-domain (`Nav40 -> TS_01` & `TS_01 -> Nav43`).
fn run_zeroshot_bench(nav_dir: &Path, ts01_json: &Path, steps: usize) -> Result<()> {
    let (dev, label) = tifmrcview_lib::classify::device();
    println!("================ Cross-Tomogram & Cross-Specimen Zero-Shot Benchmark ({label}) ================");

    struct PrepTomo {
        name: String,
        ld: LoadedDataset,
        dims: [usize; 3],
        cfg_flip: PhysicsConfig,
        he_noise: tifmrcview_lib::tomo::physics::TiltNoisePsd,
        wbp_e: Vec<f32>,
        wbp_o: Vec<f32>,
        wbp_full: Vec<f32>,
    }
    let prep = |name: &str, path: &Path, bin: usize| -> Result<PrepTomo> {
        let ld = load_split_dataset(path, bin, 5)?;
        let dims = [ld.w, ld.h, 96];
        let g_tr = recon::Geometry::new(ld.w, 96, &ld.tr_angles, 0.0)?;
        let mut cfg_flip = PhysicsConfig::new(ld.ds.optics.kv, ld.ds.optics.cs_mm, ld.ds.optics.amplitude, ld.px_out);
        cfg_flip.ctf_amplitude = false; cfg_flip.highpass_cyc = 0.0;
        let he_noise = estimate_tilt_noise(&ld.he_e, Some(&ld.he_o), ld.w, ld.h, ld.he_metas.len(), 32, NoiseMode::HalfDiffRadial, None)?;
        let wbp_e = reconstruct_wbp_baseline(&ld.tr_e, ld.w, ld.h, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
        let wbp_o = reconstruct_wbp_baseline(&ld.tr_o, ld.w, ld.h, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
        let wbp_full: Vec<f32> = wbp_e.iter().zip(&wbp_o).map(|(&a, &b)| 0.5 * (a + b)).collect();
        Ok(PrepTomo { name: name.to_string(), ld, dims, cfg_flip, he_noise, wbp_e, wbp_o, wbp_full })
    };

    let nav40 = prep("Nav40 (61Å)", &nav_dir.join("tomo_NavItem_40_000.tomo.json"), 8)?;
    let nav42 = prep("Nav42 (61Å)", &nav_dir.join("tomo_NavItem_42_000.tomo.json"), 8)?;
    let nav43 = prep("Nav43 (61Å)", &nav_dir.join("tomo_NavItem_43_000.tomo.json"), 8)?;
    let nav34 = prep("Nav34 (61Å)", &nav_dir.join("tomo_NavItem_34_000.tomo.json"), 8)?;
    let ts01  = prep("TS_01 (22Å)", ts01_json, 4)?;

    // Train source models ONCE on Nav40 (cellular lamella) and ONCE on TS_01 (purified HIV-1 VLP)
    let ico_cfg_40 = IcoSymConfig { cube: 64, width: 16, count: 96, steps, batch: 2, lr: 2.5e-3, loss_mode: LossMode::TemperedFisher, tilt_range: nav40.ld.tilt_range, seed: 42, ..Default::default() };
    let ico_40 = train_icosym(&dev, &[&nav40.wbp_e, &nav40.wbp_o], nav40.dims, &ico_cfg_40)?;
    let (u3_40, t_u3_40) = train_unet3d_model(&dev, &[&nav40.wbp_e, &nav40.wbp_o], nav40.dims, steps, 42)?;
    println!("Trained source [Nav40]: IcoSym-3D={:.1}s (68k) | 3D-UNet={:.1}s (1.65M)", ico_40.report.elapsed_sec, t_u3_40);

    let ico_cfg_ts = IcoSymConfig { cube: 64, width: 16, count: 96, steps, batch: 2, lr: 2.5e-3, loss_mode: LossMode::TemperedFisher, tilt_range: ts01.ld.tilt_range, seed: 42, ..Default::default() };
    let ico_ts = train_icosym(&dev, &[&ts01.wbp_e, &ts01.wbp_o], ts01.dims, &ico_cfg_ts)?;
    let (u3_ts, t_u3_ts) = train_unet3d_model(&dev, &[&ts01.wbp_e, &ts01.wbp_o], ts01.dims, steps, 42)?;
    println!("Trained source [TS_01]: IcoSym-3D={:.1}s (68k) | 3D-UNet={:.1}s (1.65M)\n", ico_ts.report.elapsed_sec, t_u3_ts);

    let eval_zs = |src_lbl: &str, ico_m: &tifmrcview_lib::denoise_icosym::TrainedIcoSym, u3_m: &Unet3d, tgt: &PrepTomo| -> Result<()> {
        println!("--- Transfer: [{src_lbl}] -> [{}] (Zero-Shot, 0 train steps) ---", tgt.name);
        let ho_raw = eval_heldout_tilts(&tgt.wbp_full, tgt.dims, &tgt.ld.he_full, &tgt.ld.he_metas, &tgt.he_noise, &tgt.cfg_flip, 0.0, tgt.ld.med_dtheta)?;
        println!("  {:<32} | MSE={:.5} | FRC={:.4} (ov={:.4}, mid={:.4}, hi={:.4}) |  0.0s", "WBP+flip (Raw)", ho_raw.whitened_mse_calibrated, ho_raw.frc_overall, ho_raw.frc_overlap, ho_raw.frc_mid, ho_raw.frc_high);

        let (u3_out, t_u3) = apply_unet3d_zeroshot(&dev, u3_m, &tgt.wbp_e, &tgt.wbp_o, tgt.dims)?;
        let ho_u3 = eval_heldout_tilts(&u3_out, tgt.dims, &tgt.ld.he_full, &tgt.ld.he_metas, &tgt.he_noise, &tgt.cfg_flip, 0.0, tgt.ld.med_dtheta)?;
        println!("  {:<32} | MSE={:.5} | FRC={:.4} (ov={:.4}, mid={:.4}, hi={:.4}) | {:4.1}s", "3D-UNet Zero-Shot (1.65M)", ho_u3.whitened_mse_calibrated, ho_u3.frc_overall, ho_u3.frc_overlap, ho_u3.frc_mid, ho_u3.frc_high, t_u3);

        for &(lbl, mode, recal) in &[
            ("IcoSym ZS 1xFull (raw-RMS)",    IcoSymInferMode::SinglePassFull, false),
            ("IcoSym ZS 1xFull (recal-RMS)",  IcoSymInferMode::SinglePassFull, true),
            ("IcoSym ZS Cross  (recal-RMS)",  IcoSymInferMode::CrossFold,      true),
        ] {
            let t0 = Instant::now();
            let out = if mode == IcoSymInferMode::SinglePassFull {
                apply_icosym_zeroshot_single(&dev, ico_m, &tgt.wbp_full, tgt.dims, recal)?
            } else {
                apply_icosym_zeroshot(&dev, ico_m, &[&tgt.wbp_e, &tgt.wbp_o], tgt.dims, mode, recal)?
            };
            let dt = t0.elapsed().as_secs_f64();
            let ho = eval_heldout_tilts(&out, tgt.dims, &tgt.ld.he_full, &tgt.ld.he_metas, &tgt.he_noise, &tgt.cfg_flip, 0.0, tgt.ld.med_dtheta)?;
            println!("  {:<32} | MSE={:.5} | FRC={:.4} (ov={:.4}, mid={:.4}, hi={:.4}) | {:4.1}s", lbl, ho.whitened_mse_calibrated, ho.frc_overall, ho.frc_overlap, ho.frc_mid, ho.frc_high, dt);
        }
        Ok(())
    };

    // 1. Same-session cellular lamella generalization (Nav40 -> Nav42, Nav43, Nav34)
    eval_zs("Nav40", &ico_40, &u3_40, &nav42)?;
    eval_zs("Nav40", &ico_40, &u3_40, &nav43)?;
    eval_zs("Nav40", &ico_40, &u3_40, &nav34)?;
    // 2. Extreme cross-specimen / cross-detector / cross-pixel-size transfer!
    eval_zs("Nav40 (Cell 61Å)", &ico_40, &u3_40, &ts01)?;
    eval_zs("TS_01 (HIV  22Å)", &ico_ts, &u3_ts, &nav43)?;
    Ok(())
}

/// 12. Fine-Resolution Visual Slice Export:
///     - Panel A: TS_01 bin=2 (10.80 Å/px, real Thon rings, 256×256×96): WBP, 3D-UNet, IcoSym, Wedge3D Raw/IcoSym
///     - Panel B: NavItem_40 bin=4 (30.50 Å/px cellular membranes, 256×256×96 crop): WBP, 3D-UNet,
///       IcoSym Per-Tomo, IcoSym Zero-Shot (from Nav42 bin=4 @ ~2s!), Wedge3D Raw/IcoSym
fn run_export_fine_slices(out_dir: &Path, ts01_json: &Path, nav40_json: &Path, nav42_json: &Path, steps: usize) -> Result<()> {
    let (dev, label) = tifmrcview_lib::classify::device();
    std::fs::create_dir_all(out_dir)?;
    println!("================ Fine-Resolution Visual Slice Export ({label}) ================");
    let mut manifest: Vec<SliceEntry> = Vec::new();

    let load_cropped = |path: &Path, bin: usize, crop: usize| -> Result<(LoadedDataset, [usize; 3], Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, tifmrcview_lib::tomo::physics::TiltNoisePsd, PhysicsConfig)> {
        let ld = load_split_dataset(path, bin, 5)?;
        let (wf, hf) = (ld.w, ld.h);
        let (cw, ch, nz) = (crop.min(wf), crop.min(hf), 96usize);
        let (x0, y0) = ((wf - cw) / 2, (hf - ch) / 2);
        let crop_s = |stack: &[f32], nv: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; nv * cw * ch];
            for v in 0..nv {
                for y in 0..ch {
                    out[(v * ch + y) * cw..(v * ch + y + 1) * cw]
                        .copy_from_slice(&stack[(v * hf + y0 + y) * wf + x0..(v * hf + y0 + y) * wf + x0 + cw]);
                }
            }
            out
        };
        let (nv_tr, nv_he) = (ld.tr_metas.len(), ld.he_metas.len());
        let (tr_e, tr_o) = (crop_s(&ld.tr_e, nv_tr), crop_s(&ld.tr_o, nv_tr));
        let (he_e, he_o) = (crop_s(&ld.he_e, nv_he), crop_s(&ld.he_o, nv_he));
        let he_full: Vec<f32> = he_e.iter().zip(&he_o).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let dims = [cw, ch, nz];
        let g_tr = recon::Geometry::new(cw, nz, &ld.tr_angles, 0.0)?;
        let mut cfg_flip = PhysicsConfig::new(ld.ds.optics.kv, ld.ds.optics.cs_mm, ld.ds.optics.amplitude, ld.px_out);
        cfg_flip.ctf_amplitude = false; cfg_flip.highpass_cyc = 0.0; cfg_flip.slab_defocus_a = 500.0;
        let he_noise = estimate_tilt_noise(&he_e, Some(&he_o), cw, ch, nv_he, 32, NoiseMode::HalfDiffRadial, None)?;
        let wbp_e = reconstruct_wbp_baseline(&tr_e, cw, ch, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
        let wbp_o = reconstruct_wbp_baseline(&tr_o, cw, ch, &g_tr, &ld.tr_metas, &cfg_flip, true)?;
        let wbp_full: Vec<f32> = wbp_e.iter().zip(&wbp_o).map(|(&a, &b)| 0.5 * (a + b)).collect();
        Ok((ld, dims, wbp_e, wbp_o, wbp_full, he_full, he_e, he_noise, cfg_flip))
    };

    // --- Panel A: TS_01 bin=2 (10.80 Å/px, real Thon rings, 256×256×96) ---
    {
        let (ld, dims, wbp_e, wbp_o, wbp_full, he_full, _, he_noise, cfg_flip) = load_cropped(ts01_json, 2, 256)?;
        let [w, h, nz] = dims;
        let tilts_f32: Vec<f32> = ld.tr_angles.iter().map(|&a| a as f32).collect();
        let (u3_full, _, _, _) = run_unet3d_baseline(&dev, &[&wbp_e, &wbp_o], dims, steps, 42)?;
        let ico_cfg = IcoSymConfig { cube: 64, width: 16, count: 96, steps, batch: 2, lr: 2.5e-3, loss_mode: LossMode::TemperedFisher, tilt_range: ld.tilt_range, seed: 42, ..Default::default() };
        let ico = train_icosym(&dev, &[&wbp_e, &wbp_o], dims, &ico_cfg)?;
        let ico_e = apply_icosym_single(&dev, &ico, &wbp_e, dims)?;
        let ico_o = apply_icosym_single(&dev, &ico, &wbp_o, dims)?;
        let ico_cr = apply_icosym_full_dose(&dev, &ico, &[&wbp_e, &wbp_o], dims, IcoSymInferMode::CrossFold)?;
        let wcfg = WedgeCfg { cube: 64, count: 64, iterations: 1, steps: 120, batch: 1, base: 16, levels: 3, lr: 4e-4, seed: 42, ..Default::default() };
        let wedge_raw = wedge::train_halves_and_apply(&dev, &wbp_e, &wbp_o, dims, &tilts_f32, &wcfg, |_| {})?;
        let wedge_ico = wedge::train_halves_and_apply(&dev, &ico_e, &ico_o, dims, &tilts_f32, &wcfg, |_| {})?;

        for (tag, vol) in [
            ("ts01_b2_wbp", &wbp_full),
            ("ts01_b2_unet3d", &u3_full),
            ("ts01_b2_icosym", &ico_cr),
            ("ts01_b2_wedge_raw", &wedge_raw),
            ("ts01_b2_wedge_icosym", &wedge_ico),
        ] {
            let ho = eval_heldout_tilts(vol, dims, &he_full, &ld.he_metas, &he_noise, &cfg_flip, 0.0, ld.med_dtheta)?;
            let (xy, xz) = save_slices(out_dir, tag, vol, dims)?;
            manifest.push(SliceEntry {
                name: tag.to_string(), xy_file: xy, xz_file: xz, w, h, nz, pixel_a: ld.px_out,
                ho_mse: ho.whitened_mse_calibrated, ho_frc: ho.frc_overall, ref_cc: None, ref_fsc: None,
            });
            println!("  {tag:<24} | MSE={:.5} | FRC={:.4} (mid={:.4}, hi={:.4})", ho.whitened_mse_calibrated, ho.frc_overall, ho.frc_mid, ho.frc_high);
        }
    }

    // --- Panel B: NavItem_40 bin=4 (30.50 Å/px cellular membranes, 256×256×96) + Zero-Shot from Nav42! ---
    {
        let (ld42, dims42, w42_e, w42_o, _, _, _, _, _) = load_cropped(nav42_json, 4, 256)?;
        let ico_cfg42 = IcoSymConfig { cube: 64, width: 16, count: 96, steps, batch: 2, lr: 2.5e-3, loss_mode: LossMode::TemperedFisher, tilt_range: ld42.tilt_range, seed: 42, ..Default::default() };
        let ico_from_42 = train_icosym(&dev, &[&w42_e, &w42_o], dims42, &ico_cfg42)?;

        let (ld, dims, wbp_e, wbp_o, wbp_full, he_full, _, he_noise, cfg_flip) = load_cropped(nav40_json, 4, 256)?;
        let [w, h, nz] = dims;
        let tilts_f32: Vec<f32> = ld.tr_angles.iter().map(|&a| a as f32).collect();
        let (u3_full, _, _, _) = run_unet3d_baseline(&dev, &[&wbp_e, &wbp_o], dims, steps, 42)?;
        let ico_cfg = IcoSymConfig { cube: 64, width: 16, count: 96, steps, batch: 2, lr: 2.5e-3, loss_mode: LossMode::TemperedFisher, tilt_range: ld.tilt_range, seed: 42, ..Default::default() };
        let ico = train_icosym(&dev, &[&wbp_e, &wbp_o], dims, &ico_cfg)?;
        let ico_e = apply_icosym_single(&dev, &ico, &wbp_e, dims)?;
        let ico_o = apply_icosym_single(&dev, &ico, &wbp_o, dims)?;
        let ico_cr = apply_icosym_full_dose(&dev, &ico, &[&wbp_e, &wbp_o], dims, IcoSymInferMode::CrossFold)?;
        let t_zs = Instant::now();
        let ico_zs = apply_icosym_zeroshot_single(&dev, &ico_from_42, &wbp_full, dims, true)?;
        let dt_zs = t_zs.elapsed().as_secs_f64();
        println!("  [Nav42 -> Nav40 bin=4 Zero-Shot 1xFull inferred in {:.2}s]", dt_zs);
        let wcfg = WedgeCfg { cube: 64, count: 64, iterations: 1, steps: 120, batch: 1, base: 16, levels: 3, lr: 4e-4, seed: 42, ..Default::default() };
        let wedge_raw = wedge::train_halves_and_apply(&dev, &wbp_e, &wbp_o, dims, &tilts_f32, &wcfg, |_| {})?;
        let wedge_ico = wedge::train_halves_and_apply(&dev, &ico_e, &ico_o, dims, &tilts_f32, &wcfg, |_| {})?;

        for (tag, vol) in [
            ("nav40_b4_wbp", &wbp_full),
            ("nav40_b4_unet3d", &u3_full),
            ("nav40_b4_icosym", &ico_cr),
            ("nav40_b4_icosym_zs", &ico_zs),
            ("nav40_b4_wedge_raw", &wedge_raw),
            ("nav40_b4_wedge_icosym", &wedge_ico),
        ] {
            let ho = eval_heldout_tilts(vol, dims, &he_full, &ld.he_metas, &he_noise, &cfg_flip, 0.0, ld.med_dtheta)?;
            let (xy, xz) = save_slices(out_dir, tag, vol, dims)?;
            manifest.push(SliceEntry {
                name: tag.to_string(), xy_file: xy, xz_file: xz, w, h, nz, pixel_a: ld.px_out,
                ho_mse: ho.whitened_mse_calibrated, ho_frc: ho.frc_overall, ref_cc: None, ref_fsc: None,
            });
            println!("  {tag:<24} | MSE={:.5} | FRC={:.4} (mid={:.4}, hi={:.4})", ho.whitened_mse_calibrated, ho.frc_overall, ho.frc_mid, ho.frc_high);
        }
    }

    std::fs::write(out_dir.join("manifest_fine.json"), serde_json::to_string_pretty(&manifest)?)?;
    println!("Wrote {} entries to {}/manifest_fine.json", manifest.len(), out_dir.display());
    Ok(())
}
