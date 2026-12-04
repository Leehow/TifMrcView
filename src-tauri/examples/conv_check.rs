//! Does every form `conv_grad` has give Burn's answer on this device? For
//! each layer of the missing-wedge network (and the network as a whole),
//! the output and the input, weight and bias gradients of a weighted sum
//! of the output, with each form forced in turn, against Burn's own
//! convolution and backward pass. The unit tests check the same on the CPU;
//! this is for the GPU forms (implicit GEMM, the CubeCL kernels), which only
//! run there.
//!
//! cargo run --profile fast --no-default-features --features pro --example conv_check
//!
//! TMV_CHECK_CUBE 48, TMV_CHECK_BASE 16, TMV_CHECK_LEVELS 3, TMV_CHECK_BATCH 8,
//! TMV_CHECK_SCALE 1 (spread of the inputs; large values show precision
//! loss sooner). Prints one line per layer and form: the largest error of
//! each result relative to the largest value of Burn's, "BAD" above 1e-3
//! (below slope 1, the output only: see `check`).
//! A forced form runs unchecked; "auto" and the network show what training
//! gets, where forms that disagree with the first of their list are left
//! out (`conv_grad::TOLERANCE`) and so are element-wise kernels that
//! disagree with the tensor operations.
use anyhow::Result;
use burn::nn::conv::{Conv3d, Conv3dConfig};
use burn::nn::PaddingConfig3d;
use burn::tensor::{Device, Distribution, Tensor};
use tifmrcview_lib::conv_grad::{self, Op};
use tifmrcview_lib::wedge::Net;

fn env<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn read(t: Tensor<5>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap()
}

fn read1(t: Tensor<1>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap()
}

/// Largest |a − b| over the largest |a|; infinite where b is not finite.
fn rel(a: &[f32], b: &[f32]) -> f64 {
    if b.iter().any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-12) as f64;
    a.iter().zip(b).fold(0f64, |m, (p, q)| m.max((p - q).abs() as f64)) / scale
}

const FORMS: [(Op, &str, &[&str]); 3] = [
    (Op::Forward, "fwd", &["direct", "gemm"]),
    (Op::XGrad, "xgrad", &["flip", "flip-gemm", "gemm"]),
    (Op::WeightGrad, "wgrad", &["grouped", "tiles", "gemm", "kernel"]),
];

fn main() -> Result<()> {
    let (dev, backend) = tifmrcview_lib::classify::device();
    let ad: Device = dev.clone().autodiff();
    let (cube, base, levels, batch): (usize, usize, usize, usize) = (env("TMV_CHECK_CUBE", 48), env("TMV_CHECK_BASE", 16), env("TMV_CHECK_LEVELS", 3), env("TMV_CHECK_BATCH", 8));
    let scale: f64 = env("TMV_CHECK_SCALE", 1.0);
    println!("device {backend}; cube {cube}, base {base}, levels {levels}, batch {batch}, input spread {scale}");
    let normal = Distribution::Normal(0.0, scale);
    let w = |l: usize| base << l;
    // (what, channels, kernel, stride, side) as the network has them.
    let mut layers: Vec<(String, [usize; 2], usize, usize, usize)> = vec![];
    for l in 0..levels {
        let side = cube >> l;
        layers.push((format!("down{l}.c1"), [if l == 0 { 1 } else { w(l - 1) }, w(l)], 3, 1, side));
        layers.push((format!("down{l}.c2"), [w(l), w(l)], 3, 1, side));
        layers.push((format!("pool{l}"), [w(l), w(l)], 2, 2, side));
    }
    layers.push(("bottom.c1".into(), [w(levels - 1), w(levels)], 3, 1, cube >> levels));
    layers.push(("bottom.c2".into(), [w(levels), w(levels)], 3, 1, cube >> levels));
    for l in (0..levels).rev() {
        layers.push((format!("raise{l}"), [w(l + 1), w(l)], 3, 1, cube >> l));
        layers.push((format!("up{l}.c1"), [2 * w(l), w(l)], 3, 1, cube >> l));
    }
    layers.push(("head".into(), [base, 1], 1, 1, cube));
    let mut bad = 0;
    for (what, ch, k, stride, side) in &layers {
        let mut config = Conv3dConfig::new(*ch, [*k; 3]).with_stride([*stride; 3]);
        if *stride == 1 {
            config = config.with_padding(PaddingConfig3d::Same);
        }
        let conv: Conv3d = config.init(&ad);
        let x = Tensor::<5>::random([batch, ch[0], *side, *side, *side], normal, &dev);
        let out = side / stride;
        let r = Tensor::<5>::random([batch, ch[1], out, out, out], Distribution::Normal(0.0, 1.0), &dev);
        for slope in [1.0f32, 0.1] {
            let run = || {
                let x = x.clone().autodiff().require_grad();
                let y = conv_grad::conv3d_act(&conv, x.clone(), slope);
                let grads = (y.clone() * r.clone().autodiff()).sum().backward();
                let bias = read1(conv.bias.as_ref().unwrap().val().grad(&grads).unwrap());
                (read(y.inner()), read(x.grad(&grads).unwrap()), read(conv.weight.val().grad(&grads).unwrap()), bias)
            };
            conv_grad::set_stock(true);
            let want = run();
            conv_grad::set_stock(false);
            let mut check = |label: String| {
                let got = run();
                let errs = [rel(&want.0, &got.0), rel(&want.1, &got.1), rel(&want.2, &got.2), rel(&want.3, &got.3)];
                // Below slope 1 the gradients follow the sign of each output:
                // where a form's output differs from Burn's by rounding (1e-4
                // for matrix units) near zero, the slope there flips between
                // 1 and `slope`, so only the output is held to the bound.
                let worst = if slope == 1.0 { errs.iter().cloned().fold(0f64, f64::max) } else { errs[0] };
                let ran = [Op::Forward, Op::XGrad, Op::WeightGrad].map(conv_grad::last).join("/");
                if worst > 1e-3 {
                    bad += 1;
                }
                let note = if worst > 1e-3 { "  BAD" } else if slope != 1.0 && errs.iter().any(|e| *e > 1e-3) { "  (signs)" } else { "" };
                println!("{what:<10} slope {slope:<3} {label:<16} ran {ran:<24} out {:.1e} xgrad {:.1e} wgrad {:.1e} bgrad {:.1e}{note}", errs[0], errs[1], errs[2], errs[3]);
            };
            // As the training runs it: each layer's fastest forms.
            conv_grad::forget();
            check("auto".into());
            for (op, name, forms) in FORMS {
                for form in forms {
                    conv_grad::force(op, Some(form));
                    check(format!("{name}={form}"));
                    conv_grad::force(op, None);
                }
            }
        }
    }
    // The whole network, as the training calls it, against Burn's.
    let net = Net::new(base, levels, &ad);
    let x = Tensor::<5>::random([batch, 1, cube, cube, cube], normal, &dev);
    let r = Tensor::<5>::random([batch, 1, cube, cube, cube], Distribution::Normal(0.0, 1.0), &dev);
    let run = || {
        let x = x.clone().autodiff().require_grad();
        let y = net.forward(x.clone());
        let grads = (y.clone() * r.clone().autodiff()).sum().backward();
        (read(y.inner()), read(x.grad(&grads).unwrap()))
    };
    conv_grad::set_stock(true);
    let want = run();
    conv_grad::set_stock(false);
    conv_grad::forget();
    for round in 0..3 {
        let got = run();
        let (e0, e1) = (rel(&want.0, &got.0), rel(&want.1, &got.1));
        if e0.max(e1) > 1e-3 {
            bad += 1;
        }
        println!("network round {round}: out {e0:.1e} xgrad {e1:.1e}{}", if e0.max(e1) > 1e-3 { "  BAD" } else { "" });
    }
    for (key, c) in conv_grad::choices() {
        let off: Vec<String> = c.off.iter().map(|(n, d)| format!("{n} {d:.1e}")).collect();
        println!("  picked {:<10} for {key}{}", c.name, if off.is_empty() { String::new() } else { format!("  (left out: {})", off.join(", ")) });
    }
    println!("{bad} results off by more than 1e-3");
    Ok(())
}
