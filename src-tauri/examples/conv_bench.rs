//! Where the time of a training step of the missing-wedge network goes:
//! single 3×3×3 convolutions (forward, weight gradient, input gradient) and
//! the whole network (forward, forward + backward, a full Adam step), with
//! Burn's own gradients and with those of `conv_grad`. Made-up data.
//!
//! cargo run --release --no-default-features --features pro --example conv_bench
//!
//! The backend is the app's choice; TMV_GPU=cuda|vulkan|metal|cpu forces one.
//! `scripts/conv_bench_torch.py` prints the same table for PyTorch.
//!
//! TMV_BENCH_CUBE 48, TMV_BENCH_BASE 16, TMV_BENCH_LEVELS 3, TMV_BENCH_BATCH 4,
//! TMV_BENCH_REPS 10, TMV_BENCH_ONLY layers|net.
//!
//! Columns of the layer table, milliseconds per call:
//!   fwd          the convolution alone
//!   wgrad, xgrad the weight (and bias) gradient and the input gradient, as
//!                differences of timed backward passes; "burn" is Burn's
//!                backward pass, "ours" is `conv_grad`'s
//!   gemm f/w/x   Burn's implicit-GEMM kernels for the same three, where the
//!                device has matrix instructions for f32 ("-" where not)
//! With `--features train-autotune` "burn" is Burn's autotuned choice, with
//! `--features train-fusion` the whole run goes through kernel fusion (and
//! `conv_grad` is off: both rows then show Burn's gradients).
use anyhow::Result;
use burn::module::Module;
use burn::nn::conv::{Conv3d, Conv3dConfig};
use burn::nn::PaddingConfig3d;
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::{Device, Distribution, Tensor};
use std::time::Instant;
use tifmrcview_lib::{conv_grad, wedge};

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

/// Burn's implicit-GEMM forward, weight gradient and input gradient.
#[cfg(not(feature = "train-fusion"))]
fn gemm(dev: &Device, reps: usize, x: &Tensor<5>, conv: &Conv3d) -> [Option<f64>; 3] {
    use burn::tensor::ops::ConvOptions;
    use burn_cubecl::kernel::conv::{conv_data_backward, conv_forward, conv_weight_backward, ConvStrategy};
    use burn_cubecl::CubeBackend;
    let (Ok(x), Ok(w)) = (x.clone().try_into_primitive::<CubeBackend>(), conv.weight.val().try_into_primitive::<CubeBackend>()) else {
        return [None; 3];
    };
    let options = || ConvOptions::new([1; 3], [1; 3], [1; 3], 1);
    let gemm = || ConvStrategy::ImplicitGemm;
    // A device without the instructions answers with an error, or its
    // compiler does when the kernel is built.
    let quiet = |f: &mut dyn FnMut() -> bool| std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(false);
    let run = |f: &mut dyn FnMut() -> bool| -> Option<f64> {
        if !quiet(f) {
            return None;
        }
        Some(time(dev, reps, || {
            f();
        }))
    };
    let Ok(y) = conv_forward::<3>(x.clone(), w.clone(), None, options(), ConvStrategy::Direct) else {
        return [None; 3];
    };
    use burn::backend::TensorMetadata;
    [
        run(&mut || conv_forward::<3>(x.clone(), w.clone(), None, options(), gemm()).is_ok()),
        run(&mut || conv_weight_backward::<3>(x.clone(), y.clone(), w.shape(), options(), gemm()).is_ok()),
        run(&mut || conv_data_backward::<3>(y.clone(), w.clone(), x.shape(), options(), gemm()).is_ok()),
    ]
}

#[cfg(feature = "train-fusion")]
fn gemm(_: &Device, _: usize, _: &Tensor<5>, _: &Conv3d) -> [Option<f64>; 3] {
    [None; 3]
}

fn main() -> Result<()> {
    let (cube, base, levels, batch): (usize, usize, usize, usize) = (env("TMV_BENCH_CUBE", 48), env("TMV_BENCH_BASE", 16), env("TMV_BENCH_LEVELS", 3), env("TMV_BENCH_BATCH", 4));
    let reps: usize = env::<usize>("TMV_BENCH_REPS", 10).max(1);
    let only = std::env::var("TMV_BENCH_ONLY").unwrap_or_default();
    let (dev, backend) = tifmrcview_lib::classify::device();
    let ad = dev.clone().autodiff();
    println!(
        "device {backend}: cube {cube}, base {base}, levels {levels}, batch {batch}, {reps} calls each{}{}",
        if cfg!(feature = "train-autotune") { ", autotune on" } else { "" },
        if cfg!(feature = "train-fusion") { ", fusion on" } else { "" }
    );
    let normal = Distribution::Normal(0.0, 1.0);

    if only.is_empty() || only == "layers" {
        println!("\n{:>18} {:>8} | {:>9} {:>9} | {:>9} {:>9} | {:>8} {:>8} {:>8}", "layer (3x3x3)", "fwd", "wgrad", "xgrad", "wgrad", "xgrad", "gemm f", "gemm w", "gemm x");
        println!("{:>18} {:>8} | {:>9} {:>9} | {:>9} {:>9} |", "", "", "burn", "burn", "ours", "ours");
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
            let plain = conv.clone().valid();
            let x = Tensor::<5>::random([batch, i, side, side, side], normal, &dev);
            let fwd = time(&dev, reps, || {
                let _ = conv_grad::conv3d(&plain, x.clone());
            });
            let mut cells = vec![];
            for stock in [true, false] {
                conv_grad::set_stock(stock);
                let back = |wanted: bool| {
                    let x = x.clone().autodiff();
                    let x = if wanted { x.require_grad() } else { x };
                    time(&dev, reps, || {
                        let _ = conv_grad::conv3d(&conv, x.clone()).sum().backward();
                    })
                };
                let (w, all) = (back(false), back(true));
                cells.push(format!("{:>9.2} {:>9.2}", w - fwd, all - w));
            }
            conv_grad::set_stock(false);
            let g = gemm(&dev, reps, &x, &plain).map(|v| v.map_or(format!("{:>8}", "-"), |v| format!("{v:>8.2}")));
            println!("{:>18} {:>8.2} | {} | {} | {}", format!("{i}>{o} @{side} b{batch}"), fwd, cells[0], cells[1], g.join(" "));
        }
    }

    if only.is_empty() || only == "net" {
        println!("\n{:>18} {:>10} {:>10} {:>10}   (ms)", "network", "forward", "fwd+back", "step");
        let x = Tensor::<5>::random([batch, 1, cube, cube, cube], normal, &dev);
        let t = Tensor::<5>::random([batch, 1, cube, cube, cube], normal, &dev);
        let (xa, ta) = (x.clone().autodiff(), t.autodiff());
        for stock in [true, false] {
            conv_grad::set_stock(stock);
            let mut net = Some(wedge::Net::new(base, levels, &ad));
            // The head starts at zero: a few steps so that every layer has a gradient.
            let mut opt = AdamConfig::new().init();
            let mut step = |net: wedge::Net| {
                let d = net.forward(xa.clone()) - ta.clone();
                let grads = GradientsParams::from_grads((d.clone() * d).mean().backward(), &net);
                opt.step(4e-4, net, grads)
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
            let plain = net.valid();
            let fwd = time(&dev, reps, || {
                let _ = plain.forward(x.clone());
            });
            println!("{:>18} {:>10.1} {:>10.1} {:>10.1}", if stock { "burn gradients" } else { "our gradients" }, fwd, back, full);
        }
        conv_grad::set_stock(false);
    }
    Ok(())
}
