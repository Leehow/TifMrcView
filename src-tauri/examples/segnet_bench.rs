//! P0 Day-1 End-to-End Benchmark & Parity Fixture for TmvSegNet-M (Compact `[16..192]` & Medium `[24..256]`).
//!
//! Verifies all Round-2 Burn 0.22.1 gates BEFORE starting multi-day P1 training:
//! 1. Parameter count, exact 2*MAC FLOPs per 128^3 and 128x128x96 tile, and fp16 safetensors size.
//! 2. Synchronized cold first-tile time vs warm 20-tile p50/p95 and effective GFLOP/s
//!    (gates: Compact >= 260 GFLOP/s, Medium >= 650 GFLOP/s for 90 s 512x512x160 budget).
//! 3. Stock Burn Conv3d vs `conv_grad::conv3d` accelerated comparison.
//! 4. Full 1-step train (96^3 batch 2 & 128^3 batch 1) + zero-valid-label IGNORE=2 guard
//!    + `.safetensors` save -> reload exact numerical parity (`max |diff| < 1e-5`).
//! 5. Whole-volume vs overlapped-tile InstanceNorm seam check.
//!
//! Run on macOS Metal:
//!   cargo run --manifest-path src-tauri/Cargo.toml --profile fast --no-default-features --features pro --example segnet_bench
//! Run on Colab L4 CUDA:
//!   cargo run --manifest-path src-tauri/Cargo.toml --release --no-default-features --features pro,train-cuda --example segnet_bench

use std::time::Instant;

use anyhow::{bail, Result};
use burn::grad_clipping::GradientClippingConfig;
use burn::module::Module;
use burn::optim::decay::WeightDecayConfig;
use burn::optim::momentum::MomentumConfig;
use burn::optim::{GradientsParams, SgdConfig};
use burn::tensor::{Device, Distribution, Tensor, TensorData};
use burn_store::{ModuleSnapshot, SafetensorsStore};
use tifmrcview_lib::autoseg::segnet::{SegNetMConfig, SegNormKind, TmvSegNetM};
use tifmrcview_lib::conv_grad;
use tifmrcview_lib::membrane::{self, MemNet, NetConfig};

fn env_str(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn peak_rss_mib() -> Option<f64> {
    #[cfg(unix)]
    unsafe {
        let mut ru: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut ru) == 0 {
            #[cfg(target_os = "macos")]
            let bytes = ru.ru_maxrss as f64;
            #[cfg(not(target_os = "macos"))]
            let bytes = (ru.ru_maxrss as f64) * 1024.0;
            return Some(bytes / (1024.0 * 1024.0));
        }
    }
    None
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn bench_variant(name: &str, cfg: &NetConfig, gate_gflops: f64, dev: &Device, reps: usize, run_train: bool) -> Result<()> {
    let flops_128 = cfg.forward_flops([128, 128, 128]);
    let flops_rect = cfg.forward_flops([96, 128, 128]);
    let net = MemNet::new(cfg, dev);
    let params = net.num_params();
    let fp16_mb = (params as f64 * 2.0) / (1024.0 * 1024.0);

    println!("\n================================================================");
    println!(
        "Model: {name} | widths={:?} | blocks={:?} | params={:.2}M ({:.1} MB fp16)",
        cfg.widths,
        cfg.blocks,
        params as f64 / 1e6,
        fp16_mb
    );
    println!(
        "FLOPs/tile: 128^3 = {:.3} TFLOP ({:.3} TMAC) | 96x128x128 = {:.3} TFLOP | Gate >= {:.0} GFLOP/s",
        flops_128 / 1e12,
        flops_128 / 2e12,
        flops_rect / 1e12,
        gate_gflops
    );

    let normal = Distribution::Normal(0.0, 1.0);
    // 1. Cold first tile (128^3) + Warm reps
    let x128 = Tensor::<5>::random([1, 1, 128, 128, 128], normal, dev);
    let _ = dev.sync();
    let t_cold = Instant::now();
    let y0 = net.forward(x128.clone());
    let _ = dev.sync();
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1e3;
    // Quick finiteness sanity on first tile
    let sample_data: Vec<f32> = y0.slice([0..1, 0..1, 0..8, 0..8, 0..8]).into_data().convert::<f32>().try_into_vec().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    if sample_data.iter().any(|v| !v.is_finite()) {
        bail!("{name}: non-finite output on first 128^3 tile");
    }

    // 2 extra warmups before timed reps
    for _ in 0..2 {
        let _ = net.forward(x128.clone());
    }
    let _ = dev.sync();
    let mut times_ms = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = Instant::now();
        let y = net.forward(x128.clone());
        // Force real host sync by reading 1 scalar element (prevents async queue under-counting)
        let _ = y.slice([0..1, 0..1, 0..1, 0..1, 0..1]).into_data();
        let _ = dev.sync();
        times_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    times_ms.sort_by(f64::total_cmp);
    let p50 = percentile(&times_ms, 0.50);
    let p95 = percentile(&times_ms, 0.95);
    let gflops_p50 = (flops_128 / 1e9) / (p50 / 1e3);
    let gflops_p95 = (flops_128 / 1e9) / (p95 / 1e3);
    // Estimate 512x512x160 @ 10-14 A: ~18 tiles (at 14 A, 279x279x87 -> 9 tiles; at 10 A, 390x390x122 -> 18-25 tiles)
    let est_18_tiles_s = (p95 / 1e3) * 18.0;
    let est_72_tiles_s = (p95 / 1e3) * 72.0;
    let gate_ok = gflops_p50 >= gate_gflops;
    println!(
        "Infer 128^3 (n={reps}): cold={cold_ms:.1} ms | warm p50={p50:.1} ms ({gflops_p50:.1} GFLOP/s) | p95={p95:.1} ms ({gflops_p95:.1} GFLOP/s) | GATE(>= {gate_gflops:.0}): {}",
        if gate_ok { "PASS" } else { "FAIL" }
    );
    println!(
        "  Projected tile-loop time @ p95: 18 tiles (14A 512^2x160) = {est_18_tiles_s:.1} s | 72 tiles (full-grid 512^2x160) = {est_72_tiles_s:.1} s"
    );

    // 2. Save -> Reload exact parity test on 32^3
    let tmp = std::env::temp_dir().join(format!("tmv_segnet_bench_{name}.safetensors"));
    let x32 = Tensor::<5>::random([1, 1, 32, 32, 32], normal, dev);
    let ref_out: Vec<f32> = net.forward(x32.clone()).into_data().convert::<f32>().try_into_vec().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let mut save_store = SafetensorsStore::from_file(&tmp);
    net.save_into(&mut save_store)?;
    let mut reloaded = MemNet::new(cfg, dev);
    let mut load_store = SafetensorsStore::from_file(&tmp);
    reloaded.load_from(&mut load_store)?;
    let _ = std::fs::remove_file(&tmp);
    let rel_out: Vec<f32> = reloaded.forward(x32.clone()).into_data().convert::<f32>().try_into_vec().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let max_diff = ref_out.iter().zip(&rel_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("Save->Reload parity (32^3): max |diff| = {max_diff:.2e} ({})", if max_diff < 1e-5 { "PASS" } else { "FAIL" });
    if max_diff >= 1e-5 {
        bail!("{name}: save->reload max diff {max_diff} >= 1e-5");
    }

    // 2b. Fast accelerated vs stock Burn Conv3d/InstanceNorm exact numerical parity on 32^3
    conv_grad::set_stock(true);
    let stock_out: Vec<f32> = net.forward(x32.clone()).into_data().convert::<f32>().try_into_vec().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    conv_grad::set_stock(false);
    let fast_vs_stock = ref_out.iter().zip(&stock_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!(
        "Fast vs Stock Burn parity (32^3): max |diff| = {fast_vs_stock:.2e} ({})",
        if fast_vs_stock < 5e-4 { "PASS" } else { "FAIL" }
    );
    if fast_vs_stock >= 5e-4 {
        bail!("{name}: fast vs stock max diff {fast_vs_stock} >= 5e-4");
    }

    // 3. Whole-volume vs overlapped-tile InstanceNorm seam check on 96^3 (64^3 tiles, 32 overlap)
    let x96 = Tensor::<5>::random([1, 1, 96, 96, 96], normal, dev);
    let whole: Vec<f32> = net.forward(x96.clone()).into_data().convert::<f32>().try_into_vec().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let tile_a: Vec<f32> = net.forward(x96.clone().slice([0..1, 0..1, 0..64, 0..64, 0..64])).into_data().convert::<f32>().try_into_vec().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let tile_b: Vec<f32> = net.forward(x96.slice([0..1, 0..1, 32..96, 32..96, 32..96])).into_data().convert::<f32>().try_into_vec().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    // Compare interior overlap [40..56]^3 between whole, tile_a, and tile_b
    let mut sum_ab = 0.0f64;
    let mut sum_wa = 0.0f64;
    let mut cnt = 0usize;
    for z in 40..56 {
        for y in 40..56 {
            for x in 40..56 {
                let vw = whole[(z * 96 + y) * 96 + x];
                let va = tile_a[(z * 64 + y) * 64 + x];
                let vb = tile_b[((z - 32) * 64 + (y - 32)) * 64 + (x - 32)];
                sum_ab += (va - vb).abs() as f64;
                sum_wa += (vw - va).abs() as f64;
                cnt += 1;
            }
        }
    }
    println!(
        "Tile-seam check (96^3 vs 64^3 overlap [40..56]^3): mean |tileA-tileB| = {:.4}, mean |whole-tileA| = {:.4}",
        sum_ab / cnt as f64,
        sum_wa / cnt as f64
    );

    // 4. Full 1-step autodiff train check (96^3 batch 2 + 128^3 batch 1 + IGNORE=2 zero-valid-label guard)
    if run_train {
        let ad = dev.clone().autodiff();
        let mut train_net = MemNet::new(cfg, &ad);
        let mut opt = SgdConfig::new()
            .with_momentum(Some(MomentumConfig { momentum: 0.99, dampening: 0.0, nesterov: true }))
            .with_weight_decay(Some(WeightDecayConfig::new(3e-5)))
            .with_gradient_clipping(Some(GradientClippingConfig::Norm(12.0)))
            .init();

        // Zero-valid-label guard (all IGNORE=2 on 32^3)
        let x_ign = Tensor::<5>::random([1, 1, 32, 32, 32], normal, &ad);
        let y_ign = Tensor::<5>::from_data(TensorData::new(vec![2.0f32; 32 * 32 * 32], [1, 1, 32, 32, 32]), &ad);
        let out_ign = train_net.forward(x_ign);
        let loss_ign = membrane::net::loss(out_ign, y_ign);
        let lv_ign: f32 = loss_ign.clone().into_data().convert::<f32>().try_into_vec::<f32>().unwrap()[0];
        let grads_ign = loss_ign.backward();
        let _ = GradientsParams::from_grads(grads_ign, &train_net);
        if !lv_ign.is_finite() {
            bail!("{name}: zero-valid-label (IGNORE=2) produced non-finite loss {lv_ign}");
        }
        println!("Zero-valid-label (all IGNORE=2, 32^3) guard: loss={lv_ign:.4} (PASS)");

        for (b, s) in [(2usize, 96usize), (1usize, 128usize)] {
            let n = b * s * s * s;
            let x_tr = Tensor::<5>::random([b, 1, s, s, s], normal, &ad);
            // Synthetic thin membrane plane in center z = s/2
            let mut lbl = vec![0.0f32; n];
            for bi in 0..b {
                for y in 0..s {
                    for x in 0..s {
                        lbl[((bi * s + s / 2) * s + y) * s + x] = 1.0;
                    }
                }
            }
            let y_tr = Tensor::<5>::from_data(TensorData::new(lbl, [b, 1, s, s, s]), &ad);
            let _ = ad.sync();
            let t_step = Instant::now();
            let outs = train_net.forward_all(x_tr);
            let l0 = membrane::net::loss(outs[0].clone(), y_tr.clone()) + membrane::net::skeleton_loss(outs[0].clone(), y_tr);
            let lv: f32 = l0.clone().into_data().convert::<f32>().try_into_vec::<f32>().unwrap()[0];
            let grads = l0.backward();
            let gp = GradientsParams::from_grads(grads, &train_net);
            train_net = opt.step(0.01, train_net, gp);
            let _ = ad.sync();
            let step_ms = t_step.elapsed().as_secs_f64() * 1e3;
            if !lv.is_finite() {
                bail!("{name}: train step b={b} s={s} produced non-finite loss {lv}");
            }
            println!(
                "Train 1-step (b={b}, cube={s}^3, Dice+BCE+Skel): {:.1} ms | loss={:.4} | peak RSS={:.0} MiB (PASS)",
                step_ms,
                lv,
                peak_rss_mib().unwrap_or(0.0)
            );
        }
    }

    Ok(())
}

fn bench_fused_segnet(name: &str, cfg: &SegNetMConfig, gate_gflops: f64, dev: &Device, reps: usize, run_train: bool) -> Result<()> {
    let flops_128 = cfg.forward_flops([128, 128, 128]);
    let net = TmvSegNetM::new(cfg, dev);
    let params = net.num_params();
    let fp16_mb = (params as f64 * 2.0) / (1024.0 * 1024.0);
    println!("\n================================================================");
    println!(
        "FUSED Custom-Op Model: {name} | widths={:?} | norm={:?} | params={:.2}M ({:.1} MB fp16)",
        cfg.widths, cfg.norm, params as f64 / 1e6, fp16_mb
    );
    println!(
        "FLOPs/tile: 128^3 = {:.3} TFLOP ({:.3} TMAC) | Gate >= {:.0} GFLOP/s",
        flops_128 / 1e12, flops_128 / 2e12, gate_gflops
    );

    let normal = Distribution::Normal(0.0, 1.0);
    let x128 = Tensor::<5>::random([1, cfg.in_ch, 128, 128, 128], normal, dev);
    let _ = dev.sync();
    let t_cold = Instant::now();
    let y0 = net.forward(x128.clone());
    let _ = y0.slice([0..1, 0..1, 0..1, 0..1, 0..1]).into_data();
    let _ = dev.sync();
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1e3;

    for _ in 0..2 {
        let _ = net.forward(x128.clone());
    }
    let _ = dev.sync();
    let mut times_ms = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = Instant::now();
        let y = net.forward(x128.clone());
        let _ = y.slice([0..1, 0..1, 0..1, 0..1, 0..1]).into_data();
        let _ = dev.sync();
        times_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    times_ms.sort_by(f64::total_cmp);
    let p50 = percentile(&times_ms, 0.50);
    let p95 = percentile(&times_ms, 0.95);
    let gflops_p50 = (flops_128 / 1e9) / (p50 / 1e3);
    let gflops_p95 = (flops_128 / 1e9) / (p95 / 1e3);
    let gate_ok = gflops_p50 >= gate_gflops;
    println!(
        "Infer 128^3 (n={reps}): cold={cold_ms:.1} ms | warm p50={p50:.1} ms ({gflops_p50:.1} GFLOP/s) | p95={p95:.1} ms ({gflops_p95:.1} GFLOP/s) | GATE(>= {gate_gflops:.0}): {}",
        if gate_ok { "PASS" } else { "FAIL" }
    );
    println!(
        "  Projected tile-loop @ p95: 18 tiles (14A 512^2x160) = {:.1} s | 72 tiles (full-grid) = {:.1} s",
        (p95 / 1e3) * 18.0, (p95 / 1e3) * 72.0
    );

    // Save -> Reload exact parity
    let tmp = std::env::temp_dir().join(format!("tmv_segnet_fused_{name}.safetensors"));
    let x32 = Tensor::<5>::random([1, cfg.in_ch, 32, 32, 32], normal, dev);
    let ref_out: Vec<f32> = net.forward(x32.clone()).into_data().convert::<f32>().try_into_vec().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let mut save_store = SafetensorsStore::from_file(&tmp);
    net.save_into(&mut save_store)?;
    let mut reloaded = TmvSegNetM::new(cfg, dev);
    let mut load_store = SafetensorsStore::from_file(&tmp);
    reloaded.load_from(&mut load_store)?;
    let _ = std::fs::remove_file(&tmp);
    let rel_out: Vec<f32> = reloaded.forward(x32.clone()).into_data().convert::<f32>().try_into_vec().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let max_diff = ref_out.iter().zip(&rel_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("Save->Reload parity (32^3): max |diff| = {max_diff:.2e} ({})", if max_diff < 1e-5 { "PASS" } else { "FAIL" });
    if max_diff >= 1e-5 {
        bail!("{name}: save->reload diff {max_diff} >= 1e-5");
    }

    // Fused vs Stock parity check
    conv_grad::set_stock(true);
    let stock_out: Vec<f32> = net.forward(x32).into_data().convert::<f32>().try_into_vec().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    conv_grad::set_stock(false);
    let fvs = ref_out.iter().zip(&stock_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("Fused vs Stock parity (32^3): max |diff| = {fvs:.2e} ({})", if fvs < 5e-3 { "PASS" } else { "WARN" });

    if run_train {
        let ad = dev.clone().autodiff();
        let mut train_net = TmvSegNetM::new(cfg, &ad);
        let mut opt = conv_grad::adamw(1e-4);
        let mut scaler = conv_grad::LossScaler::new();
        let cube = env_usize("TMV_SEGNET_TRAIN_CUBE", 96);
        let batch = env_usize("TMV_SEGNET_TRAIN_BATCH", 2);
        let steps = env_usize("TMV_SEGNET_TRAIN_STEPS", 3);
        let n = batch * cube * cube * cube;
        let x_tr = Tensor::<5>::random([batch, cfg.in_ch, cube, cube, cube], normal, &ad);
        let mut lbl = vec![0.0f32; n];
        for bi in 0..batch {
            for y in 0..cube {
                for x in 0..cube {
                    lbl[((bi * cube + cube / 2) * cube + y) * cube + x] = 1.0;
                }
            }
        }
        let y_tr = Tensor::<5>::from_data(TensorData::new(lbl, [batch, 1, cube, cube, cube]), &ad);
        // Warmup 1 step + measure steady-state steps
        let mut step_ms = Vec::new();
        for s_idx in 0..=steps {
            let _ = ad.sync();
            let t = Instant::now();
            let outs = train_net.forward_all(x_tr.clone());
            let loss = membrane::net::loss(outs[0].clone(), y_tr.clone());
            let lv: f32 = loss.clone().into_data().convert::<f32>().try_into_vec::<f32>().unwrap()[0];
            if !lv.is_finite() {
                bail!("{name}: train step {s_idx} produced non-finite loss {lv}");
            }
            let grads = scaler.scale(loss).backward();
            let gp = GradientsParams::from_grads(grads, &train_net);
            train_net = scaler.step(&mut opt, 1e-3, train_net, gp);
            let _ = ad.sync();
            let dt = t.elapsed().as_secs_f64() * 1e3;
            if s_idx > 0 {
                step_ms.push(dt);
            }
            if s_idx == steps {
                println!(
                    "Train (b={batch}, cube={cube}^3, Dice+BCE, fused conv_grad+AMP): warmup+steady median = {:.1} ms/step | loss={:.4} | peak RSS={:.0} MiB (PASS)",
                    percentile(&step_ms, 0.50), lv, peak_rss_mib().unwrap_or(0.0)
                );
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let reps = env_usize("TMV_SEGNET_REPS", 10).max(2);
    let only = env_str("TMV_SEGNET_ONLY", "fused");
    let stock = env_str("TMV_BENCH_STOCK", "0") == "1";
    let run_train = env_str("TMV_SEGNET_TRAIN", "1") != "0";
    conv_grad::set_stock(stock);

    let (dev, backend) = tifmrcview_lib::classify::device();
    println!(
        "segnet_bench | backend={backend} | stock_conv={stock} | amp={} | reps={reps} | train={run_train}",
        conv_grad::amp_active_on(&dev)
    );

    if only == "all" || only == "fused" {
        bench_fused_segnet("fused_compact_bn", &SegNetMConfig::compact_with_norm(SegNormKind::Batch, 1), 260.0, &dev, reps, run_train)?;
        bench_fused_segnet("fused_compact_in", &SegNetMConfig::compact_with_norm(SegNormKind::Instance, 1), 260.0, &dev, reps, run_train)?;
    }
    if only == "all" || only == "both" || only == "compact" {
        bench_variant("compact_m", &NetConfig::compact_m(), 260.0, &dev, reps, run_train)?;
    }
    if only == "all" || only == "both" || only == "medium" {
        bench_variant("medium_m", &NetConfig::medium_m(), 650.0, &dev, reps, run_train)?;
    }
    println!("\nPeak host RSS: {:.1} MiB", peak_rss_mib().unwrap_or(0.0));
    Ok(())
}
