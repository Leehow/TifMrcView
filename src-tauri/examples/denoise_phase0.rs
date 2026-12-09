//! Phase 0 Denoising Audit & Gate 0a/0b Benchmark Runner (CPU + Apple Metal GPU).
//!
//! Modes:
//!   denoise_phase0 g0
//!       Synthetic algebraic, discrete adjoint, heteroscedastic phantom (-10/-14/-18 dB),
//!       Gate 0a calibration, crefDenoiser bias-variance, and pure-noise null test.
//!
//!   denoise_phase0 eer <EER_FILE_OR_DIR> [GAIN_FILE] [MAX_FILES=5]
//!       Real Falcon 4i EER shot-noise Fano factor, lag-1 correlation, and K=4 Binomial thinning audit.
//!
//!   denoise_phase0 real <TOMO.JSON> [BIN=4] [THICKNESS=96] [HOLDOUT_STRIDE=5] [N2N_STEPS=400]
//!       Real cryo-ET 4-arm Gate 0a/0b benchmark on identical held-out tilts:
//!         Arm 1: WBP + phase-flip
//!         Arm 2: Current 2D N2N (denoise_learn.rs on GPU/Metal)
//!         Arm 3a: Phase 0 linear sufficient-statistic unmixing x_lin = S / (J + eps)
//!         Arm 3b: Phase 0 linear Wiener baseline M_0 = S / (J + 1/P_sig)

use anyhow::{bail, Context, Result};
use std::path::Path;
use std::time::Instant;

use tifmrcview_lib::denoise_learn::{fit, Fitting, Img, Learned, Mode, TrainConfig};
use tifmrcview_lib::formats;
use tifmrcview_lib::image::OpenImage;
use tifmrcview_lib::motion::eer::Eer;
use tifmrcview_lib::tomo::dataset::Dataset;
use tifmrcview_lib::tomo::physics::{
    check_adjoint, cref_bias_variance, eval_heldout_tilts, estimate_tilt_noise, gate0a_calibration,
    reconstruct_sj, reconstruct_wbp_baseline, solve_linear_cg, solve_m0_cg, NoiseMode, NormalOp,
    PhysicsConfig, TiltMeta,
};
use tifmrcview_lib::tomo::{output, recon};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("g0");
    match mode {
        "g0" => run_g0(),
        "eer" => {
            let path = args.get(2).context("usage: denoise_phase0 eer <EER_PATH> [GAIN] [MAX_FILES]")?;
            let gain = args.get(3).filter(|s| !s.is_empty() && *s != "-").map(String::as_str);
            let max_files: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(5);
            run_eer(Path::new(path), gain.map(Path::new), max_files)
        }
        "real" => {
            let path = args.get(2).context("usage: denoise_phase0 real <TOMO.JSON> [BIN=4] [Z=96] [STRIDE=5] [N2N_STEPS=400]")?;
            let bin: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);
            let nz: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(96);
            let stride: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(5);
            let n2n_steps: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(400);
            run_real(Path::new(path), bin, nz, stride, n2n_steps)
        }
        "diag" => {
            let path = args.get(2).context("usage: denoise_phase0 diag <TOMO.JSON> [BIN=4] [Z=96] [STRIDE=5]")?;
            let bin: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);
            let nz: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(96);
            let stride: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(5);
            run_diag(Path::new(path), bin, nz, stride)
        }
        other => bail!("unknown mode {other:?}; use g0, eer, real, or diag"),
    }
}

fn gauss(state: &mut u64) -> f32 {
    let mut u = || -> f64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let u1 = u().max(1e-12);
    let u2 = u();
    ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
}

/// Builds a synthetic 3D cryo-ET phantom (vesicle membranes + thin filaments + dense complexes).
fn make_phantom(w: usize, h: usize, nz: usize) -> Vec<f32> {
    let mut vol = vec![0.0f32; nz * h * w];
    let (cx, cy, cz) = (w as f64 / 2.0, h as f64 / 2.0, nz as f64 / 2.0);
    for z in 0..nz {
        for y in 0..h {
            for x in 0..w {
                let (dx, dy, dz) = (x as f64 - cx, y as f64 - cy, z as f64 - cz);
                let mut val = 0.0f64;
                // Weak spherical bilayer membrane (radius ~18 px)
                let r1 = (dx * dx + dy * dy + dz * dz).sqrt();
                val += 0.9 * (-(r1 - 16.0).powi(2) / 1.8).exp();
                val += 0.5 * (-(r1 - 19.0).powi(2) / 1.8).exp();
                // Off-center smaller vesicle
                let r2 = ((dx - 14.0).powi(2) + (dy + 11.0).powi(2) + (dz - 3.0).powi(2)).sqrt();
                val += 0.75 * (-(r2 - 8.5).powi(2) / 1.5).exp();
                // Thin filament running diagonally across XY
                let d_fil = ((dy - 0.5 * dx + 6.0).powi(2) + (dz + 5.0).powi(2)).sqrt();
                val += 0.65 * (-d_fil * d_fil / 1.4).exp();
                // Small macromolecular complexes (radius ~2.5 px)
                for &(px, py, pz) in &[(-11.0, -10.0, 2.0), (9.0, 13.0, -4.0), (-5.0, 14.0, 6.0), (15.0, -12.0, 5.0)] {
                    let dp = ((dx - px).powi(2) + (dy - py).powi(2) + (dz - pz).powi(2)).sqrt();
                    val += 1.2 * (-dp * dp / 3.5).exp();
                }
                vol[(z * h + y) * w + x] = val as f32;
            }
        }
    }
    vol
}

/// Forward-projects a 3D volume `[nz][h][w]` and applies exact per-tilt CTF + transmission.
fn simulate_clean_views(
    vol: &[f32],
    w: usize,
    h: usize,
    g: &recon::Geometry,
    metas: &[TiltMeta],
    cfg: &PhysicsConfig,
) -> Result<Vec<f32>> {
    use rayon::prelude::*;
    let nv = g.views();
    let nz = g.z;
    let nw = w.next_power_of_two();
    let nh = h.next_power_of_two();
    let fft2 = tifmrcview_lib::motion::fourier::Cpu::new(nw, nh);
    let dk_min = 1.0 / (nw.min(nh) as f64 * cfg.pixel_a);
    let rows: Vec<Vec<f32>> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut slice = vec![0.0f32; nz * w];
            for z in 0..nz {
                slice[z * w..(z + 1) * w].copy_from_slice(&vol[(z * h + y) * w..(z * h + y + 1) * w]);
            }
            recon::forward(g, &slice)
        })
        .collect();
    let mut stack = vec![0.0f32; nv * w * h];
    for v in 0..nv {
        let mut re = vec![0.0f32; nw * nh];
        let mut im = vec![0.0f32; nw * nh];
        for y in 0..h {
            re[y * nw..y * nw + w].copy_from_slice(&rows[y][v * w..(v + 1) * w]);
        }
        fft2.transform(&mut re, &mut im, false);
        for ky in 0..nh {
            let fy = tifmrcview_lib::motion::sum::freq(ky, nh) / (nh as f64 * cfg.pixel_a);
            for kx in 0..nw {
                let fx = tifmrcview_lib::motion::sum::freq(kx, nw) / (nw as f64 * cfg.pixel_a);
                let (c, _) = cfg.eval_ctf(
                    metas[v].df1_a,
                    metas[v].df2_a,
                    metas[v].angle_rad,
                    fx,
                    fy,
                    dk_min,
                );
                let tr = metas[v].transmission * if cfg.thickness_t_over_lambda > 0.0 {
                    (-0.5 * cfg.thickness_t_over_lambda * (1.0 / metas[v].angle_deg.to_radians().cos().abs().max(0.15) - 1.0)).exp()
                } else {
                    1.0
                };
                let hval = (c * tr) as f32;
                re[ky * nw + kx] *= hval;
                im[ky * nw + kx] *= hval;
            }
        }
        fft2.transform(&mut re, &mut im, true);
        for y in 0..h {
            stack[(v * h + y) * w..(v * h + y + 1) * w].copy_from_slice(&re[y * nw..y * nw + w]);
        }
    }
    Ok(stack)
}

fn corr_and_nmse(est: &[f32], gt: &[f32]) -> (f64, f64) {
    let n = est.len() as f64;
    let me = est.iter().map(|&x| x as f64).sum::<f64>() / n;
    let mg = gt.iter().map(|&x| x as f64).sum::<f64>() / n;
    let (mut num, mut ve, mut vg) = (0.0f64, 0.0f64, 0.0f64);
    for (&e, &g) in est.iter().zip(gt) {
        let de = e as f64 - me;
        let dg = g as f64 - mg;
        num += de * dg;
        ve += de * de;
        vg += dg * dg;
    }
    let cc = if ve > 1e-20 && vg > 1e-20 { num / (ve * vg).sqrt() } else { 0.0 };
    // Scale-calibrated NMSE = 1 - cc^2 (for optimal affine match).
    let nmse = (1.0 - cc * cc).max(0.0);
    (cc, nmse)
}

fn run_g0() -> Result<()> {
    println!("================ Phase 0 G0: Adjoint, Calibration, Phantom & Null Test ================");
    let (w, h, nz) = (64, 64, 48);
    let angles: Vec<f64> = (-60..=60).step_by(3).map(|a| a as f64).collect();
    let nv = angles.len();
    let g = recon::Geometry::new(w, nz, &angles, 0.0)?;

    // 1. Discrete Adjoint Check
    let adj = check_adjoint(&g, 2026);
    println!(
        "[G0.1 Adjoint] Joseph A vs B rel_err = {:.5} (inner_Ax_y={:.3}, inner_x_By={:.3}) | Exact B^T vs B rel_err = {:.2e}",
        adj.joseph_vs_back_rel_err, adj.inner_ax_y, adj.inner_x_by, adj.exact_transpose_rel_err
    );

    // 2. Realistic CTF + heteroscedastic tilt noise (1:4 variance ratio from 0° to ±60° + Beer-Lambert thickness)
    let metas: Vec<TiltMeta> = angles
        .iter()
        .enumerate()
        .map(|(i, &a)| TiltMeta {
            angle_deg: a,
            df1_a: 25000.0 + ((i % 7) as f64 - 3.0) * 1800.0,
            df2_a: 24200.0 + ((i % 7) as f64 - 3.0) * 1800.0,
            angle_rad: 0.4,
            gradient: 0,
            pre_dose: 0.0,
            tilt_dose: 0.0,
            transmission: 1.0,
        })
        .collect();
    let mut cfg = PhysicsConfig::new(300.0, 2.7, 0.07, 8.0);
    cfg.thickness_t_over_lambda = 0.65; // ~200nm / 300nm inelastic MFP
    cfg.radial_bins = 24;
    cfg.slab_defocus_a = 0.0;

    // 3. Pure-Noise Null Test + Gate 0a Calibration
    let rel_vars: Vec<f64> = angles.iter().map(|&a| 1.0 + 3.0 * (a / 60.0).powi(2)).collect();
    let noise_known = estimate_tilt_noise(&[], None, w, h, nv, 24, NoiseMode::KnownPerTilt, Some(&rel_vars))?;
    let mut rng = 777u64;
    let gen_noise = |rng: &mut u64, scale: f64| -> Vec<f32> {
        let mut s = vec![0.0f32; nv * w * h];
        for v in 0..nv {
            let sd = (rel_vars[v] * scale).sqrt() as f32;
            for x in &mut s[v * w * h..(v + 1) * w * h] {
                *x = gauss(rng) * sd;
            }
        }
        s
    };
    let na = gen_noise(&mut rng, 1.0);
    let nb = gen_noise(&mut rng, 1.0);
    let s_na = reconstruct_sj(&na, w, h, &g, &metas, &noise_known, &cfg)?;
    let s_nb = reconstruct_sj(&nb, w, h, &g, &metas, &noise_known, &cfg)?;
    let op_null = NormalOp::new(&g, &metas, &noise_known, &cfg, h, Some(&s_na.j_3d))?;
    let xlin_na = solve_linear_cg(&op_null, &s_na.s, cfg.ridge_frac, 15);
    let xlin_nb = solve_linear_cg(&op_null, &s_nb.s, cfg.ridge_frac, 15);
    let g0a_null = gate0a_calibration(&s_na.s, &s_nb.s, &s_na.j_3d, s_na.dims, s_na.fft_dims, 16);
    let (m0_na, _) = solve_m0_cg(&op_null, &s_na.s, &xlin_na, &xlin_nb, &s_na.j_3d, 24, false, 15);
    let (m0_nb, _) = solve_m0_cg(&op_null, &s_nb.s, &xlin_na, &xlin_nb, &s_na.j_3d, 24, false, 15);
    let rms = |v: &[f32]| (v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
    let wbp_na = reconstruct_wbp_baseline(&na, w, h, &g, &metas, &cfg, true)?;
    let wbp_nb = reconstruct_wbp_baseline(&nb, w, h, &g, &metas, &cfg, true)?;
    let null_cref = cref_bias_variance(&wbp_na, &wbp_nb, &m0_na, &m0_nb, [w, h, nz], 12);
    let null_rms_ratio = rms(&m0_na) / rms(&xlin_na).max(1e-12);
    println!(
        "[G0.2 Gate 0a (Pure Noise)] median(N_Ds/J) = {:.4}, med_rel_dev = {:.2}%, max_rel_dev = {:.2}%, PASS={}",
        g0a_null.median_ratio,
        g0a_null.median_rel_dev * 100.0,
        g0a_null.max_rel_dev * 100.0,
        g0a_null.pass_20pct
    );
    println!(
        "[G0.3 Pure-Noise Null M0] output_rms/lin_rms = {:.3}%, mean_FSC_raw = {:.4}, mean_FSC_M0 = {:.4}",
        null_rms_ratio * 100.0,
        null_cref.mean_fsc_raw,
        null_cref.mean_fsc_den
    );

    // 4. Synthetic Phantom across -10 dB, -14 dB, -18 dB (projection SNR per half)
    let gt = make_phantom(w, h, nz);
    let clean_views = simulate_clean_views(&gt, w, h, &g, &metas, &cfg)?;
    let sig_pow = clean_views.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / clean_views.len() as f64;
    let mean_rel_var = rel_vars.iter().sum::<f64>() / nv as f64;

    println!("\n[G0.4 Synthetic Heteroscedastic CTF Phantom (full-dose SNR = -10, -14, -18 dB)]");
    println!("{:<8} | {:<18} | {:<18} | {:<18} | {:<12} | {:<10}", "SNR(dB)", "WBP+flip CC/NMSE", "x_lin(S/J) CC/NMSE", "M0 Wiener CC/NMSE", "M0 vs WBP dB", "Gate0a dev");
    for &snr_db in &[-10.0f64, -14.0, -18.0] {
        // Full-dose noise variance = sig_pow * 10^(-snr_db/10); each half has 2× variance.
        let full_noise_var = sig_pow * 10.0f64.powf(-snr_db / 10.0);
        let half_scale = (2.0 * full_noise_var) / mean_rel_var;
        let na = gen_noise(&mut rng, half_scale);
        let nb = gen_noise(&mut rng, half_scale);
        let ya: Vec<f32> = clean_views.iter().zip(&na).map(|(&s, &n)| s + n).collect();
        let yb: Vec<f32> = clean_views.iter().zip(&nb).map(|(&s, &n)| s + n).collect();
        let yfull: Vec<f32> = ya.iter().zip(&yb).map(|(&a, &b)| 0.5 * (a + b)).collect();

        // Estimate noise strictly from data (HalfDiffRadial, realistic!)
        let noise_est = estimate_tilt_noise(&ya, Some(&yb), w, h, nv, 24, NoiseMode::HalfDiffRadial, None)?;
        let sj_a = reconstruct_sj(&ya, w, h, &g, &metas, &noise_est, &cfg)?;
        let sj_b = reconstruct_sj(&yb, w, h, &g, &metas, &noise_est, &cfg)?;
        let s_full: Vec<f32> = sj_a.s.iter().zip(&sj_b.s).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let g0a = gate0a_calibration(&sj_a.s, &sj_b.s, &sj_a.j_3d, sj_a.dims, sj_a.fft_dims, 14);

        let wbp_full = reconstruct_wbp_baseline(&yfull, w, h, &g, &metas, &cfg, true)?;
        let op = NormalOp::new(&g, &metas, &noise_est, &cfg, h, Some(&sj_a.j_3d))?;
        let x_lin_a = solve_linear_cg(&op, &sj_a.s, cfg.ridge_frac, 15);
        let x_lin_b = solve_linear_cg(&op, &sj_b.s, cfg.ridge_frac, 15);
        let x_lin_full: Vec<f32> = x_lin_a.iter().zip(&x_lin_b).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let (m0_full, _) = solve_m0_cg(&op, &s_full, &x_lin_a, &x_lin_b, &sj_a.j_3d, 24, true, 15);

        let (cc_w, nm_w) = corr_and_nmse(&wbp_full, &gt);
        let (cc_l, nm_l) = corr_and_nmse(&x_lin_full, &gt);
        let (cc_m, nm_m) = corr_and_nmse(&m0_full, &gt);
        let gain_db = 10.0 * (nm_w / nm_m.max(1e-12)).log10();
        println!(
            "{:<8.1} | {:.4} / {:.4}    | {:.4} / {:.4}    | {:.4} / {:.4}    | {:+8.2} dB  | {:6.2}% ({})",
            snr_db, cc_w, nm_w, cc_l, nm_l, cc_m, nm_m, gain_db, g0a.median_rel_dev * 100.0, if g0a.pass_20pct { "PASS" } else { "FAIL" }
        );
    }
    Ok(())
}

fn run_eer(path: &Path, gain_path: Option<&Path>, max_files: usize) -> Result<()> {
    println!("================ Phase 0 EER Poisson Fano & K=4 Thinning Audit ================");
    let mut files = Vec::new();
    if path.is_dir() {
        for e in std::fs::read_dir(path)? {
            let p = e?.path();
            if p.extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("eer")).unwrap_or(false) {
                files.push(p);
            }
        }
        files.sort();
        files.truncate(max_files);
    } else {
        files.push(path.to_path_buf());
    }
    if files.is_empty() {
        bail!("未找到 EER 文件: {}", path.display());
    }
    let gain_vec: Option<Vec<f32>> = if let Some(gp) = gain_path {
        let img = OpenImage::new(1, formats::open(gp)?, 64 << 20);
        let page = img.page(0)?;
        let p = &page[0];
        let v: Vec<f32> = (0..p.w * p.h).map(|i| p.data.get_f64(i) as f32).collect();
        println!("Loaded gain reference: {}x{} from {}", p.w, p.h, gp.display());
        Some(v)
    } else {
        None
    };

    for f in &files {
        let t0 = Instant::now();
        let eer = Eer::open(f)?;
        let n_frac = eer.len();
        // Audit up to 120 fractions (or all if smaller) at native up=1.
        let use_frac = n_frac.min(120);
        let audit = eer.poisson_audit(0, use_frac, gain_vec.as_deref(), 1, 0x2026_1209)?;
        // Also verify exact mass conservation of K=4 thinning on first 20 fractions.
        let check_n = n_frac.min(20);
        let full = eer.group(0, check_n, 1)?;
        let k4 = eer.thin_kfold(0, check_n, 1, 4, 0x2026_1209)?;
        let mut max_err = 0.0f32;
        let mut bucket_sums = [0.0f64; 4];
        for i in 0..full.len() {
            let s = k4[0][i] + k4[1][i] + k4[2][i] + k4[3][i];
            max_err = max_err.max((s - full[i]).abs());
            for b in 0..4 {
                bucket_sums[b] += k4[b][i] as f64;
            }
        }
        let tot: f64 = bucket_sums.iter().sum();
        let fracs: Vec<f64> = bucket_sums.iter().map(|&s| s / tot.max(1.0) * 100.0).collect();
        println!(
            "EER {:<22} ({}x{}, {}/{} fracs, {:.2}s):\n  events={:.2e} mean={:.4} e-/px | Fano_raw={:.4} Fano_gain={:?} | lag1=(dx={:+.4}, dy={:+.4})\n  K=4 cross_corr(Q0-Q1,Q2-Q3)={:+.5} | local_pair_corr(Q0,Q1)={:+.5} | mass_err={:.1e} | split=[{:.2}%, {:.2}%, {:.2}%, {:.2}%]",
            f.file_name().unwrap().to_string_lossy(),
            audit.width,
            audit.height,
            audit.fractions_used,
            n_frac,
            t0.elapsed().as_secs_f64(),
            audit.total_events,
            audit.mean_per_px,
            audit.fano_raw,
            audit.fano_gained.map(|v| format!("{v:.4}")),
            audit.rho_dx1_raw,
            audit.rho_dy1_raw,
            audit.k4_cross_corr,
            audit.k4_local_pair_corr,
            max_err,
            fracs[0], fracs[1], fracs[2], fracs[3]
        );
    }
    Ok(())
}

/// Trains current 2D N2N (`denoise_learn.rs`, Mode::Frames) on half-tomograms `(ev, od)`
/// using Apple Metal GPU / CPU and returns denoised halves `(d_ev, d_od)`.
fn run_current_2d_n2n(ev: &[f32], od: &[f32], dims: [usize; 3], steps: usize) -> Result<(Vec<f32>, Vec<f32>, f64)> {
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
    let (dev, label) = tifmrcview_lib::classify::device();
    eprintln!("  [Arm 2: 2D N2N] device={label}, steps={steps}, slices={}", picks.len());
    let cfg = TrainConfig { steps, batch: 8, patch: 64.min(w).min(h) / 4 * 4, lr: 1e-3, seed: 0x5eed };
    let fit_res = fit(&[dev.clone()], &imgs, Mode::Frames, &cfg, &Fitting::default(), |_, _, _| {}, &mut |_, _, _, _, _| {})?;
    let model = Learned { net: fit_res.net, mode: Mode::Frames, mean: fit_res.mean, std: fit_res.std, loss: fit_res.loss, source: "phase0".into(), bin: 1 };
    let mut d_ev = vec![0.0f32; nz * w * h];
    let mut d_od = vec![0.0f32; nz * w * h];
    for z in 0..nz {
        let a = model.apply(&dev, &ev[z * w * h..(z + 1) * w * h], w, h);
        let b = model.apply(&dev, &od[z * w * h..(z + 1) * w * h], w, h);
        d_ev[z * w * h..(z + 1) * w * h].copy_from_slice(&a);
        d_od[z * w * h..(z + 1) * w * h].copy_from_slice(&b);
    }
    Ok((d_ev, d_od, t0.elapsed().as_secs_f64()))
}

fn run_real(tomo_json: &Path, bin: usize, nz: usize, holdout_stride: usize, n2n_steps: usize) -> Result<()> {
    println!("================ Phase 0 Real Cryo-ET Gate 0a/0b 4-Arm Benchmark ================");
    let ds: Dataset = serde_json::from_str(&std::fs::read_to_string(tomo_json)?)?;
    let a = ds.alignment.as_ref().context("tomo.json 缺少 alignment")?;
    let ctf = ds.ctf.as_ref().context("tomo.json 缺少 ctf")?;
    let even_path = ds.even.as_ref().context("tomo.json 缺少 even 半叠层")?;
    let odd_path = ds.odd.as_ref().context("tomo.json 缺少 odd 半叠层")?;

    let img_e = OpenImage::new(1, formats::open(Path::new(even_path))?, 256 << 20);
    let img_o = OpenImage::new(1, formats::open(Path::new(odd_path))?, 256 << 20);
    let px_raw = ds.optics.pixel_a.unwrap_or_else(|| output::pixel_a(&img_e));
    let px_out = px_raw * bin as f64;
    println!(
        "Dataset: {}\n  raw={}x{}x{} px_raw={:.3} Å | bin={bin} -> px_out={:.3} Å, Z={nz}, ctf_grad={}",
        tomo_json.display(),
        img_e.info().width, img_e.info().height, img_e.info().size_z, px_raw, px_out, ctf.gradient
    );

    let t0 = Instant::now();
    let (stack_e, w, h, angles_all) = output::aligned(&img_e, a, bin, 0, 0, &|_, _| {})?;
    let (stack_o, _, _, _) = output::aligned(&img_o, a, bin, 0, 0, &|_, _| {})?;
    let nv_all = angles_all.len();
    println!("  aligned even & odd stacks: {w}x{h}x{nv_all} in {:.2}s", t0.elapsed().as_secs_f64());

    // Build TiltMeta for every kept view matching `output::aligned` order.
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

    // STRICT ZERO-LEAKAGE HOLDOUT SPLIT BEFORE ANY RECONSTRUCTION OR NOISE ESTIMATION!
    // Hold out interior tilts at `i % holdout_stride == 2` (avoiding extreme endpoints so tilt range stays identical).
    let mut train_idx = Vec::new();
    let mut held_idx = Vec::new();
    for i in 0..nv_all {
        if i >= 2 && i + 2 < nv_all && i % holdout_stride.max(3) == 2 {
            held_idx.push(i);
        } else {
            train_idx.push(i);
        }
    }
    let slice_views = |src: &[f32], idxs: &[usize]| -> Vec<f32> {
        let mut out = Vec::with_capacity(idxs.len() * w * h);
        for &i in idxs {
            out.extend_from_slice(&src[i * w * h..(i + 1) * w * h]);
        }
        out
    };
    let tr_e = slice_views(&stack_e, &train_idx);
    let tr_o = slice_views(&stack_o, &train_idx);
    let tr_angles: Vec<f64> = train_idx.iter().map(|&i| angles_all[i]).collect();
    let tr_metas: Vec<TiltMeta> = train_idx.iter().map(|&i| metas_all[i].clone()).collect();

    let he_e = slice_views(&stack_e, &held_idx);
    let he_o = slice_views(&stack_o, &held_idx);
    let he_full: Vec<f32> = he_e.iter().zip(&he_o).map(|(&a, &b)| 0.5 * (a + b)).collect();
    let he_metas: Vec<TiltMeta> = held_idx.iter().map(|&i| metas_all[i].clone()).collect();
    let mut diffs: Vec<f64> = angles_all.windows(2).map(|x| (x[1] - x[0]).abs()).filter(|&d| d > 1e-4).collect();
    diffs.sort_by(f64::total_cmp);
    let med_dtheta = diffs.get(diffs.len() / 2).copied().unwrap_or(3.0);
    println!("  train tilts = {}, held-out tilts = {} (median Δθ = {:.2}°)", train_idx.len(), held_idx.len(), med_dtheta);

    let g_tr = recon::Geometry::new(w, nz, &tr_angles, 0.0)?;
    let mut cfg_base = PhysicsConfig::new(ds.optics.kv, ds.optics.cs_mm, ds.optics.amplitude, px_out);
    cfg_base.highpass_cyc = 0.0;
    cfg_base.slab_defocus_a = 500.0;

    // Estimate noise PSD on training tilts (HalfDiffRadial) and held-out tilts.
    let tr_noise_hd = estimate_tilt_noise(&tr_e, Some(&tr_o), w, h, train_idx.len(), 32, NoiseMode::HalfDiffRadial, None)?;
    let he_noise = estimate_tilt_noise(&he_e, Some(&he_o), w, h, held_idx.len(), 32, NoiseMode::HalfDiffRadial, None)?;
    let v_min = tr_noise_hd.scalar_var.iter().copied().fold(f64::INFINITY, f64::min);
    let v_max = tr_noise_hd.scalar_var.iter().copied().fold(0.0f64, f64::max);
    println!("  per-tilt noise variance spread (HalfDiffRadial): min={v_min:.4}, max={v_max:.4}, ratio={:.2}x", v_max / v_min.max(1e-12));

    // -------- Arm 1: Current WBP + phase-flip --------
    let t = Instant::now();
    let wbp_e = reconstruct_wbp_baseline(&tr_e, w, h, &g_tr, &tr_metas, &cfg_base, true)?;
    let wbp_o = reconstruct_wbp_baseline(&tr_o, w, h, &g_tr, &tr_metas, &cfg_base, true)?;
    let wbp_full: Vec<f32> = wbp_e.iter().zip(&wbp_o).map(|(&a, &b)| 0.5 * (a + b)).collect();
    let t_wbp = t.elapsed().as_secs_f64();

    // -------- Arm 2: Current 2D N2N (denoise_learn.rs on Apple Metal GPU) --------
    let (n2n_e, n2n_o, t_n2n) = run_current_2d_n2n(&wbp_e, &wbp_o, [w, h, nz], n2n_steps)?;
    let n2n_full: Vec<f32> = n2n_e.iter().zip(&n2n_o).map(|(&a, &b)| 0.5 * (a + b)).collect();

    // -------- Arm 3 & 4 (HalfDiffRadial C_i + exact-adjoint CG x_lin & M0) --------
    let t = Instant::now();
    let sj_e = reconstruct_sj(&tr_e, w, h, &g_tr, &tr_metas, &tr_noise_hd, &cfg_base)?;
    let sj_o = reconstruct_sj(&tr_o, w, h, &g_tr, &tr_metas, &tr_noise_hd, &cfg_base)?;
    let g0a = gate0a_calibration(&sj_e.s, &sj_o.s, &sj_e.j_3d, sj_e.dims, sj_e.fft_dims, 16);
    println!(
        "\n[GATE 0a Calibration (HalfDiffRadial C_i)] max_CTF_alias_ratio={:.3} | median(N_Ds/J)={:.4} | med_rel_dev={:.2}% | max_rel_dev={:.2}% | PASS={}",
        sj_e.max_ctf_alias_ratio, g0a.median_ratio, g0a.median_rel_dev * 100.0, g0a.max_rel_dev * 100.0, g0a.pass_20pct
    );
    for sh in &g0a.shells {
        if sh.r_cyc >= 0.04 && sh.r_cyc <= 0.44 {
            println!("  r={:.3} cyc/px ({:5.1} Å): emp={:.3e}  J={:.3e}  ratio={:.3}  (n={})",
                sh.r_cyc, px_out / sh.r_cyc, sh.emp_noise, sh.model_j, sh.ratio, sh.n_bins);
        }
    }

    let op_hd = NormalOp::new(&g_tr, &tr_metas, &tr_noise_hd, &cfg_base, h, Some(&sj_e.j_3d))?;
    let xlin_e = solve_linear_cg(&op_hd, &sj_e.s, cfg_base.ridge_frac, 12);
    let xlin_o = solve_linear_cg(&op_hd, &sj_o.s, cfg_base.ridge_frac, 12);
    let xlin_full: Vec<f32> = xlin_e.iter().zip(&xlin_o).map(|(&a, &b)| 0.5 * (a + b)).collect();
    let t_xlin = t.elapsed().as_secs_f64();

    let t_m0_start = Instant::now();
    let s_full: Vec<f32> = sj_e.s.iter().zip(&sj_o.s).map(|(&a, &b)| 0.5 * (a + b)).collect();
    let (m0_e, _) = solve_m0_cg(&op_hd, &sj_e.s, &xlin_e, &xlin_o, &sj_e.j_3d, 32, false, 12);
    let (m0_o, _) = solve_m0_cg(&op_hd, &sj_o.s, &xlin_e, &xlin_o, &sj_e.j_3d, 32, false, 12);
    let (m0_full, _) = solve_m0_cg(&op_hd, &s_full, &xlin_e, &xlin_o, &sj_e.j_3d, 32, true, 12);
    let t_m0 = t_xlin + t_m0_start.elapsed().as_secs_f64();

    // Also test phase-flip + per-tilt C_i^{-1} (apples-to-apples CTF convention with WBP+flip,
    // without low-frequency 1/sin(gamma) inversion amplification!) + optional Beer-Lambert thickness.
    let t_fl = Instant::now();
    let mut cfg_flip = cfg_base.clone();
    cfg_flip.ctf_amplitude = false;
    let sj_fl_e = reconstruct_sj(&tr_e, w, h, &g_tr, &tr_metas, &tr_noise_hd, &cfg_flip)?;
    let sj_fl_o = reconstruct_sj(&tr_o, w, h, &g_tr, &tr_metas, &tr_noise_hd, &cfg_flip)?;
    let op_fl = NormalOp::new(&g_tr, &tr_metas, &tr_noise_hd, &cfg_flip, h, Some(&sj_fl_e.j_3d))?;
    let xlin_fl_e = solve_linear_cg(&op_fl, &sj_fl_e.s, cfg_flip.ridge_frac, 12);
    let xlin_fl_o = solve_linear_cg(&op_fl, &sj_fl_o.s, cfg_flip.ridge_frac, 12);
    let xlin_fl_full: Vec<f32> = xlin_fl_e.iter().zip(&xlin_fl_o).map(|(&a, &b)| 0.5 * (a + b)).collect();
    let s_fl_full: Vec<f32> = sj_fl_e.s.iter().zip(&sj_fl_o.s).map(|(&a, &b)| 0.5 * (a + b)).collect();
    let (m0_fl_e, _) = solve_m0_cg(&op_fl, &sj_fl_e.s, &xlin_fl_e, &xlin_fl_o, &sj_fl_e.j_3d, 32, false, 12);
    let (m0_fl_o, _) = solve_m0_cg(&op_fl, &sj_fl_o.s, &xlin_fl_e, &xlin_fl_o, &sj_fl_e.j_3d, 32, false, 12);
    let (m0_fl_full, _) = solve_m0_cg(&op_fl, &s_fl_full, &xlin_fl_e, &xlin_fl_o, &sj_fl_e.j_3d, 32, true, 12);
    let t_fl_sec = t_fl.elapsed().as_secs_f64();

    // -------- Evaluate ALL arms on strictly held-out tilts + crefDenoiser Bias-Variance --------
    // Each arm is evaluated with its exact consistent forward model:
    //   phase-flipped volumes -> H_flip; CTF-deconvolved volumes -> H_amp.
    let dims = [w, h, nz];
    let eval_arm = |name: &str, vol_full: &[f32], d_e: &[f32], d_o: &[f32], eval_cfg: &PhysicsConfig, sec: f64| -> Result<(f64, f64)> {
        let ho = eval_heldout_tilts(vol_full, dims, &he_full, &he_metas, &he_noise, eval_cfg, 0.0, med_dtheta)?;
        let cr = cref_bias_variance(&wbp_e, &wbp_o, d_e, d_o, dims, 16);
        println!(
            "{:<22} | MSE={:.5} | FRC_all={:.4} (ovlp<{:.2}={:.4}, mid={:.4}, hi={:.4}) | Cref_S={:.4} B/S={:.3} NR={:+.2}dB | {:.1}s",
            name, ho.whitened_mse_calibrated, ho.frc_overall, ho.kc_cyc, ho.frc_overlap, ho.frc_mid, ho.frc_high,
            cr.mean_corr_true_sig, cr.total_bias_to_sig, cr.total_noise_reduction_db, sec
        );
        Ok((ho.whitened_mse_calibrated, ho.frc_overall))
    };

    println!("\n[GATE 0b 4-Arm Held-Out Tilt & crefDenoiser Bias-Variance Comparison]");
    let (mse_wbp, frc_wbp) = eval_arm("Arm1 WBP+flip", &wbp_full, &wbp_e, &wbp_o, &cfg_flip, t_wbp)?;
    let (mse_n2n, frc_n2n) = eval_arm("Arm2 2D-N2N(Metal)", &n2n_full, &n2n_e, &n2n_o, &cfg_flip, t_n2n)?;
    let (mse_fl_lin, frc_fl_lin) = eval_arm("Arm3a x_lin(flip+Ci)", &xlin_fl_full, &xlin_fl_e, &xlin_fl_o, &cfg_flip, t_fl_sec)?;
    let (mse_fl_m0, frc_fl_m0) = eval_arm("Arm3b M0(flip+Ci)", &m0_fl_full, &m0_fl_e, &m0_fl_o, &cfg_flip, t_fl_sec)?;
    let (mse_lin, frc_lin) = eval_arm("Arm4a x_lin(amp+Ci)", &xlin_full, &xlin_e, &xlin_o, &cfg_base, t_xlin)?;
    let (mse_m0, frc_m0) = eval_arm("Arm4b M0(amp+Ci)", &m0_full, &m0_e, &m0_o, &cfg_base, t_m0)?;

    let db = |base: f64, new: f64| 10.0 * (base / new.max(1e-12)).log10();
    println!("\n[Summary Gains on Independent Held-Out Tilts (Consistent Forward Model)]");
    println!("  x_lin(flip) vs WBP     : {:+.3} dB MSE  | ΔFRC = {:+.4}", db(mse_wbp, mse_fl_lin), frc_fl_lin - frc_wbp);
    println!("  M0(flip)    vs WBP     : {:+.3} dB MSE  | ΔFRC = {:+.4}", db(mse_wbp, mse_fl_m0), frc_fl_m0 - frc_wbp);
    println!("  x_lin(amp)  vs WBP     : {:+.3} dB MSE  | ΔFRC = {:+.4}", db(mse_wbp, mse_lin), frc_lin - frc_wbp);
    println!("  M0(amp)     vs WBP     : {:+.3} dB MSE  | ΔFRC = {:+.4}", db(mse_wbp, mse_m0), frc_m0 - frc_wbp);
    println!("  2D-N2N      vs M0(flip): {:+.3} dB MSE  | ΔFRC = {:+.4}  (Gate 0b headroom!)", db(mse_fl_m0, mse_n2n), frc_n2n - frc_fl_m0);
    Ok(())
}

fn run_diag(tomo_json: &Path, bin: usize, nz: usize, holdout_stride: usize) -> Result<()> {
    println!("================ Phase 0 Ablation & Root-Cause Diagnostic ================");
    let ds: Dataset = serde_json::from_str(&std::fs::read_to_string(tomo_json)?)?;
    let a = ds.alignment.as_ref().context("missing alignment")?;
    let ctf = ds.ctf.as_ref().context("missing ctf")?;
    let img_e = OpenImage::new(1, formats::open(Path::new(ds.even.as_ref().unwrap()))?, 256 << 20);
    let img_o = OpenImage::new(1, formats::open(Path::new(ds.odd.as_ref().unwrap()))?, 256 << 20);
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
    let (mut train_idx, mut held_idx) = (Vec::new(), Vec::new());
    for i in 0..nv_all {
        if i >= 2 && i + 2 < nv_all && i % holdout_stride.max(3) == 2 {
            held_idx.push(i);
        } else {
            train_idx.push(i);
        }
    }
    let slice_views = |src: &[f32], idxs: &[usize]| -> Vec<f32> {
        let mut out = Vec::with_capacity(idxs.len() * w * h);
        for &i in idxs {
            out.extend_from_slice(&src[i * w * h..(i + 1) * w * h]);
        }
        out
    };
    let tr_e = slice_views(&stack_e, &train_idx);
    let tr_o = slice_views(&stack_o, &train_idx);
    let tr_angles: Vec<f64> = train_idx.iter().map(|&i| angles_all[i]).collect();
    let tr_metas: Vec<TiltMeta> = train_idx.iter().map(|&i| metas_all[i].clone()).collect();
    let he_e = slice_views(&stack_e, &held_idx);
    let he_o = slice_views(&stack_o, &held_idx);
    let he_full: Vec<f32> = he_e.iter().zip(&he_o).map(|(&a, &b)| 0.5 * (a + b)).collect();
    let he_metas: Vec<TiltMeta> = held_idx.iter().map(|&i| metas_all[i].clone()).collect();
    let med_dtheta = 3.0;
    let g_tr = recon::Geometry::new(w, nz, &tr_angles, 0.0)?;
    let dims = [w, h, nz];

    let tr_noise_hd = estimate_tilt_noise(&tr_e, Some(&tr_o), w, h, train_idx.len(), 32, NoiseMode::HalfDiffRadial, None)?;
    let ones_var = vec![1.0; train_idx.len()];
    let tr_noise_flat = estimate_tilt_noise(&[], None, w, h, train_idx.len(), 32, NoiseMode::KnownPerTilt, Some(&ones_var))?;
    let he_noise = estimate_tilt_noise(&he_e, Some(&he_o), w, h, held_idx.len(), 32, NoiseMode::HalfDiffRadial, None)?;

    let mut cfg_eval_amp = PhysicsConfig::new(ds.optics.kv, ds.optics.cs_mm, ds.optics.amplitude, px_out);
    cfg_eval_amp.ctf_amplitude = true;
    let mut cfg_eval_flip = cfg_eval_amp.clone();
    cfg_eval_flip.ctf_amplitude = false;

    let wbp_e = reconstruct_wbp_baseline(&tr_e, w, h, &g_tr, &tr_metas, &cfg_eval_amp, true)?;
    let wbp_o = reconstruct_wbp_baseline(&tr_o, w, h, &g_tr, &tr_metas, &cfg_eval_amp, true)?;
    let wbp_full: Vec<f32> = wbp_e.iter().zip(&wbp_o).map(|(&a, &b)| 0.5 * (a + b)).collect();
    let wbp_noflip_e = reconstruct_wbp_baseline(&tr_e, w, h, &g_tr, &tr_metas, &cfg_eval_amp, false)?;
    let wbp_noflip_o = reconstruct_wbp_baseline(&tr_o, w, h, &g_tr, &tr_metas, &cfg_eval_amp, false)?;
    let wbp_noflip_full: Vec<f32> = wbp_noflip_e.iter().zip(&wbp_noflip_o).map(|(&a, &b)| 0.5 * (a + b)).collect();

    let eval = |label: &str, vf: &[f32], ve: &[f32], vo: &[f32]| -> Result<()> {
        let ha = eval_heldout_tilts(vf, dims, &he_full, &he_metas, &he_noise, &cfg_eval_amp, 0.0, med_dtheta)?;
        let hf = eval_heldout_tilts(vf, dims, &he_full, &he_metas, &he_noise, &cfg_eval_flip, 0.0, med_dtheta)?;
        let cr = cref_bias_variance(&wbp_e, &wbp_o, ve, vo, dims, 16);
        let (cc_w, _) = corr_and_nmse(vf, &wbp_full);
        println!(
            "{:<26} | H_amp: MSE={:.4} FRC={:.4} (ov={:.4} m={:.4} h={:.4}) | H_flip: MSE={:.4} FRC={:.4} | CC_wbp={:+.4} | CrefS={:.4} B/S={:.3} NR={:+.2}dB",
            label, ha.whitened_mse_calibrated, ha.frc_overall, ha.frc_overlap, ha.frc_mid, ha.frc_high,
            hf.whitened_mse_calibrated, hf.frc_overall, cc_w, cr.mean_corr_true_sig, cr.total_bias_to_sig, cr.total_noise_reduction_db
        );
        Ok(())
    };

    eval("0. WBP (no flip)", &wbp_noflip_full, &wbp_noflip_e, &wbp_noflip_o)?;
    eval("1. WBP + flip", &wbp_full, &wbp_e, &wbp_o)?;

    let cases: Vec<(&str, bool, bool, f64, f64)> = vec![
        ("2. flip+flatC", false, false, 0.0, 0.02),
        ("3. flip+HD_C", false, true, 0.0, 0.02),
        ("4. amp+flatC", true, false, 0.0, 0.02),
        ("5. amp+HD_C", true, true, 0.0, 0.02),
    ];
    for (name, ctf_amp, use_hd, slab, ridge) in cases {
        let mut cfg = PhysicsConfig::new(ds.optics.kv, ds.optics.cs_mm, ds.optics.amplitude, px_out);
        cfg.ctf_amplitude = ctf_amp;
        cfg.slab_defocus_a = slab;
        cfg.ridge_frac = ridge;
        cfg.highpass_cyc = 0.0;
        let noise = if use_hd { &tr_noise_hd } else { &tr_noise_flat };
        let sje = reconstruct_sj(&tr_e, w, h, &g_tr, &tr_metas, noise, &cfg)?;
        let sjo = reconstruct_sj(&tr_o, w, h, &g_tr, &tr_metas, noise, &cfg)?;
        let op = NormalOp::new(&g_tr, &tr_metas, noise, &cfg, h, Some(&sje.j_3d))?;
        let xe = solve_linear_cg(&op, &sje.s, ridge, 10);
        let xo = solve_linear_cg(&op, &sjo.s, ridge, 10);
        let xf: Vec<f32> = xe.iter().zip(&xo).map(|(&a, &b)| 0.5 * (a + b)).collect();
        eval(name, &xf, &xe, &xo)?;
        let sf: Vec<f32> = sje.s.iter().zip(&sjo.s).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let (m0e, _) = solve_m0_cg(&op, &sje.s, &xe, &xo, &sje.j_3d, 32, false, 10);
        let (m0o, _) = solve_m0_cg(&op, &sjo.s, &xe, &xo, &sje.j_3d, 32, false, 10);
        let (m0f, _) = solve_m0_cg(&op, &sf, &xe, &xo, &sje.j_3d, 32, true, 10);
        eval(&format!("{name} [M0]"), &m0f, &m0e, &m0o)?;
    }
    Ok(())
}
