//! Where the time of a training step of the missing-wedge network goes:
//! single 3×3×3 convolutions and the whole network, with every form
//! `conv_grad` has for the forward pass and the two gradients, Burn's own
//! backward pass, and what `conv_grad` picks by itself. Made-up data.
//!
//! cargo run --release --no-default-features --features pro --example conv_bench
//!
//! The backend is the app's choice; TMV_GPU=cuda|vulkan|metal|cpu forces one.
//! `scripts/conv_bench_torch.py` prints PyTorch's times for the same layers.
//!
//! TMV_BENCH_CUBE 48, TMV_BENCH_BASE 16, TMV_BENCH_LEVELS 3, TMV_BENCH_BATCH 4,
//! TMV_BENCH_REPS 10, TMV_BENCH_ONLY layers|net, TMV_CONV_TILE_MB 256.
//!
//! Per layer, milliseconds per call ("-": the device does not have the form):
//!   fwd    direct, gemm
//!   xgrad  burn, flip, flip-gemm, gemm   (input gradient)
//!   wgrad  burn, grouped, tiles, gemm    (weight and bias gradient)
//!   auto   forward + both gradients as `conv_grad` runs them, the forms it
//!          picked and the memory its weight gradient takes beside its inputs
//! Gradients are differences of timed backward passes, so small ones are
//! noisy. With `--features train-autotune` "burn" is Burn's autotuned choice.
use anyhow::Result;
use burn::nn::conv::Conv3dConfig;
use burn::nn::PaddingConfig3d;
use burn::optim::GradientsParams;
use burn::tensor::{Device, Distribution, Tensor};
use std::time::Instant;
use tifmrcview_lib::conv_grad::{self, Op};
use tifmrcview_lib::wedge;

fn env<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// Milliseconds per call of `f`, after two calls that are not counted; the
/// device has finished its work when the clock stops.
fn time(dev: &Device, reps: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..2 {
        f();
    }
    let _ = dev.sync();
    let t = Instant::now();
    for _ in 0..reps {
        f();
    }
    let _ = dev.sync();
    t.elapsed().as_secs_f64() * 1e3 / reps as f64
}

fn main() -> Result<()> {
    let (cube, base, levels, batch): (usize, usize, usize, usize) = (env("TMV_BENCH_CUBE", 48), env("TMV_BENCH_BASE", 16), env("TMV_BENCH_LEVELS", 3), env("TMV_BENCH_BATCH", 4));
    let reps: usize = env::<usize>("TMV_BENCH_REPS", 10).max(1);
    let only = std::env::var("TMV_BENCH_ONLY").unwrap_or_default();
    let (dev, backend) = tifmrcview_lib::classify::device();
    let ad = dev.clone().autodiff();
    let slow = std::env::var("TMV_BENCH_BURN").map_or(true, |v| v != "0");
    println!(
        "device {backend}: cube {cube}, base {base}, levels {levels}, batch {batch}, {reps} calls each{}{}",
        if cfg!(feature = "train-autotune") { ", autotune on" } else { "" },
        if conv_grad::amp_active_on(&dev) { ", amp" } else { "" }
    );
    let normal = Distribution::Normal(0.0, 1.0);

    let cell = |v: Option<f64>| v.map_or(format!("{:>7}", "-"), |v| format!("{v:>7.2}"));
    let unforce = || {
        for op in [Op::Forward, Op::XGrad, Op::WeightGrad] {
            conv_grad::force(op, None);
        }
    };
    let picked = || -> String {
        conv_grad::choices().iter().map(|(key, c)| format!("    {key}: {} ({}){}", c.name, c.ms.iter().map(|(n, ms)| format!("{n} {ms:.2}")).collect::<Vec<_>>().join(", "), if c.bytes > 0 { format!(", {} MB", c.bytes >> 20) } else { String::new() })).collect::<Vec<_>>().join("\n")
    };

    if only.is_empty() || only == "layers" {
        println!("\n{:>18} | {:>7} {:>7} | {:>7} {:>7} {:>7} {:>7} | {:>7} {:>7} {:>7} {:>7} {:>7} | {:>7}  picked (fwd / xgrad / wgrad, memory)", "layer (3x3x3)", "fwd", "", "xgrad", "", "", "", "wgrad", "", "", "", "", "auto");
        println!("{:>18} | {:>7} {:>7} | {:>7} {:>7} {:>7} {:>7} | {:>7} {:>7} {:>7} {:>7} {:>7} | {:>7}", "", "direct", "gemm", "burn", "flip", "flip-g", "gemm", "burn", "grouped", "tiles", "gemm", "kernel", "all");
        // The network's own shapes: its first layer, then per level the
        // same-width layer and the two that change the width.
        let mut layers = vec![(1, base, cube)];
        for l in 0..levels {
            let (c, side) = (base << l, cube >> l);
            layers.extend([(c, c, side), (2 * c, c, side), (c, 2 * c, side / 2)]);
        }
        for (i, o, side) in layers {
            if side < 2 {
                continue;
            }
            let conv = Conv3dConfig::new([i, o], [3, 3, 3]).with_padding(PaddingConfig3d::Same).init(&ad);
            let x_f32 = Tensor::<5>::random([batch, i, side, side, side], normal, &dev);
            let x = conv_grad::to_amp(x_f32.clone());
            let fwd = |name: &str| {
                conv_grad::force(Op::Forward, Some(name));
                let ms = time(&dev, reps, || {
                    let _ = conv_grad::conv3d(&conv, x.clone().autodiff());
                });
                (conv_grad::last(Op::Forward) == name).then_some(ms)
            };
            // Forward and backward; with the input's gradient when `wanted`.
            let back = |wanted: bool, inp: &Tensor<5>| {
                let x = inp.clone().autodiff();
                let x = if wanted { x.require_grad() } else { x };
                time(&dev, reps, || {
                    let _ = conv_grad::from_amp(conv_grad::conv3d(&conv, x.clone())).sum().backward();
                })
            };
            conv_grad::set_stock(false);
            let (direct, gemm) = (fwd("direct").unwrap_or(0.0), fwd("gemm"));
            conv_grad::force(Op::Forward, Some("direct"));
            // Burn's own gradients take minutes on the largest layers:
            // TMV_BENCH_BURN=0 leaves them out.
            let burn = slow.then(|| {
                conv_grad::set_stock(true);
                let burn_w = back(false, &x_f32);
                let burn = (burn_w - direct, back(true, &x_f32) - burn_w);
                conv_grad::set_stock(false);
                burn
            });
            let mut tiles = 0.0;
            let wgrad = ["grouped", "tiles", "gemm", "kernel"].map(|name| {
                conv_grad::force(Op::WeightGrad, Some(name));
                let ms = back(false, &x);
                if name == "tiles" {
                    tiles = ms;
                }
                (conv_grad::last(Op::WeightGrad) == name).then_some(ms - direct)
            });
            conv_grad::force(Op::WeightGrad, Some("tiles"));
            let xgrad = ["flip", "flip-gemm", "gemm"].map(|name| {
                conv_grad::force(Op::XGrad, Some(name));
                let ms = back(true, &x);
                (conv_grad::last(Op::XGrad) == name).then_some(ms - tiles)
            });
            unforce();
            conv_grad::forget();
            let auto = back(true, &x);
            let chosen = conv_grad::choices();
            let name = |op: &str| chosen.iter().find(|(k, _)| k.starts_with(op)).map_or("first", |(_, c)| c.name);
            let mb = chosen.iter().map(|(_, c)| c.bytes).max().unwrap_or(0) >> 20;
            println!(
                "{:>18} | {} {} | {} {} {} {} | {} {} {} {} {} | {:>7.2}  {} / {} / {}, {mb} MB",
                format!("{i}>{o} @{side} b{batch}"),
                cell(Some(direct)),
                cell(gemm),
                cell(burn.map(|b| b.1)),
                cell(xgrad[0]),
                cell(xgrad[1]),
                cell(xgrad[2]),
                cell(burn.map(|b| b.0)),
                cell(wgrad[0]),
                cell(wgrad[1]),
                cell(wgrad[2]),
                cell(wgrad[3]),
                auto,
                name("fwd"),
                name("xgrad"),
                name("wgrad")
            );
        }
    }

    if only.is_empty() || only == "net" {
        println!("\n{:>20} {:>10} {:>10} {:>10}   (ms)", "network", "forward", "fwd+back", "step");
        let x = Tensor::<5>::random([batch, 1, cube, cube, cube], normal, &dev);
        let t = Tensor::<5>::random([batch, 1, cube, cube, cube], normal, &dev);
        let (xa, ta) = (x.clone().autodiff(), t.autodiff());
        conv_grad::forget();
        // "auto, plain" is round 2: the picked forms, with the bias, the
        // activation and the doubling as separate tensor operations.
        for row in ["burn gradients", "direct/flip/grouped", "auto, plain", "auto"] {
            if row == "burn gradients" && !slow {
                continue;
            }
            unforce();
            if row == "auto" {
                conv_grad::forget();
            }
            conv_grad::set_stock(row == "burn gradients");
            conv_grad::set_fused(row == "auto");
            if row == "direct/flip/grouped" {
                conv_grad::force(Op::Forward, Some("direct"));
                conv_grad::force(Op::XGrad, Some("flip"));
                conv_grad::force(Op::WeightGrad, Some("grouped"));
            }
            let mut net = Some(wedge::Net::new(base, levels, &ad));
            // The head starts at zero: a few steps so that every layer has
            // a gradient (and, for "auto", every shape its form).
            let mut opt = conv_grad::adam();
            let mut scaler = conv_grad::LossScaler::new();
            let mut step = |net: wedge::Net| {
                let d = net.forward(xa.clone()) - ta.clone();
                let l = scaler.scale((d.clone() * d).mean());
                let grads = GradientsParams::from_grads(l.backward(), &net);
                scaler.step(&mut opt, 4e-4, net, grads)
            };
            for _ in 0..3 {
                net = Some(step(net.take().unwrap()));
            }
            let full = time(&dev, reps, || net = Some(step(net.take().unwrap())));
            let net = net.unwrap();
            let back = time(&dev, reps, || {
                let d = net.forward(xa.clone()) - ta.clone();
                let _ = (d.clone() * d).mean().backward();
            });
            // The forward pass of a training step (with its graph), which
            // is where the forms apply; `valid()` keeps Burn's kernel.
            let fwd = time(&dev, reps, || {
                let _ = net.forward(xa.clone());
            });
            println!("{:>20} {:>10.1} {:>10.1} {:>10.1}", row, fwd, back, full);
        }
        unforce();
        conv_grad::set_stock(false);
        conv_grad::set_fused(true);
        println!("\nforms picked for the network (ms of each form when it was timed):\n{}", picked());
    }
    Ok(())
}
