//! Does every form `conv_grad` has give Burn's answer on this device? For
//! each custom kernel on awkward shapes (non-multiples of 256, pitched CUDA
//! row widths, `ci = 1`, NCHW and NDHWC), each layer of the missing-wedge
//! network, and the network as a whole (including step 0 → step 1 from a
//! zero-initialised head), compares outputs and gradients against Burn's own
//! operations.
//!
//! cargo run --profile fast --no-default-features --features pro --example conv_check
//!
//! TMV_CHECK_CUBE 48, TMV_CHECK_BASE 16, TMV_CHECK_LEVELS 3, TMV_CHECK_BATCH 8,
//! TMV_CHECK_SCALE 1 (spread of the inputs; large values show precision
//! loss sooner). Prints one line per check: the largest error of each result
//! relative to the largest value of Burn's, "BAD" above 1e-3 (below slope 1,
//! the output only: see `check`).
use anyhow::Result;
use burn::nn::conv::{Conv3d, Conv3dConfig};
use burn::nn::{BatchNormConfig, PaddingConfig3d};
use burn::optim::GradientsParams;
use burn::tensor::{DType, Device, Distribution, Tensor};
use tifmrcview_lib::conv_grad::{self, Op};
use burn::module::Module;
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
    let (cube, base, levels, batch): (usize, usize, usize, usize) = (
        env("TMV_CHECK_CUBE", 48),
        env("TMV_CHECK_BASE", 16),
        env("TMV_CHECK_LEVELS", 3),
        env("TMV_CHECK_BATCH", 8),
    );
    let scale: f64 = env("TMV_CHECK_SCALE", 1.0);
    println!("device {backend}; cube {cube}, base {base}, levels {levels}, batch {batch}, input spread {scale}");
    let normal = Distribution::Normal(0.0, scale);
    let mut bad = 0;
    conv_grad::set_amp(false);

    // 1. Direct GPU checks for each custom kernel (`double`/`halve`, `leaky`/`leaky_grad`,
    //    `wgrad=kernel`, `wgrad=tiles`) on non-256 element counts, CUDA-pitched widths
    //    (6, 12, 24, 48), ci=1, and non-multiples of 4, in both NCHW and NDHWC order.
    for dims in [
        [3, 1, 5, 7, 9],
        [2, 4, 5, 7, 9],
        [2, 3, 6, 12, 24],
        [2, 16, 6, 6, 6],
        [2, 16, 12, 12, 12],
        [1, 16, 24, 24, 24],
    ] {
        let x = Tensor::<5>::random(dims, normal, &dev);
        let [b, c, d, h, w] = dims;
        let r = Tensor::<5>::random([b, c, 2 * d, 2 * h, 2 * w], Distribution::Normal(0.0, 1.0), &dev);
        // NCHW double + halve
        let run_double = |stock: bool| {
            conv_grad::set_stock(stock);
            let xa = x.clone().autodiff().require_grad();
            let y = conv_grad::double(xa.clone());
            let grads = (y.clone() * r.clone().autodiff()).sum().backward();
            (read(y.inner()), read(xa.grad(&grads).unwrap()))
        };
        let want = run_double(true);
        let got = run_double(false);
        let (e0, e1) = (rel(&want.0, &got.0), rel(&want.1, &got.1));
        if e0.max(e1) > 1e-3 {
            bad += 1;
        }
        println!(
            "double/halve nchw {dims:?}: out {e0:.1e} xgrad {e1:.1e}{}",
            if e0.max(e1) > 1e-3 { "  BAD" } else { "" }
        );

        // Conv + leaky + double + halve (NDHWC flow) on non-power-of-two / ci=1 shapes
        let cout = if c == 1 { 16 } else if c == 3 { 5 } else { c };
        let conv: Conv3d = Conv3dConfig::new([c, cout], [3, 3, 3]).with_padding(PaddingConfig3d::Same).init(&ad);
        let r2 = Tensor::<5>::random([b, 2 * cout, 2 * d, 2 * h, 2 * w], Distribution::Normal(0.0, 1.0), &dev);
        for wform in ["kernel", "tiles"] {
            let run_chain = |stock: bool| {
                conv_grad::set_stock(stock);
                conv_grad::force(Op::Forward, Some("direct"));
                conv_grad::force(Op::XGrad, Some("flip"));
                conv_grad::force(Op::WeightGrad, Some(wform));
                let xa = x.clone().autodiff().require_grad();
                let h = conv_grad::conv3d_act(&conv, xa.clone(), 0.1);
                let y = conv_grad::cat_channels(conv_grad::double(h.clone()), conv_grad::double(h));
                let grads = (y.clone() * r2.clone().autodiff()).sum().backward();
                let bgrad = read1(conv.bias.as_ref().unwrap().val().grad(&grads).unwrap());
                conv_grad::force(Op::Forward, None);
                conv_grad::force(Op::XGrad, None);
                conv_grad::force(Op::WeightGrad, None);
                (
                    read(y.inner()),
                    read(xa.grad(&grads).unwrap()),
                    read(conv.weight.val().grad(&grads).unwrap()),
                    bgrad,
                )
            };
            let want = run_chain(true);
            let got = run_chain(false);
            let errs = [
                rel(&want.0, &got.0),
                rel(&want.1, &got.1),
                rel(&want.2, &got.2),
                rel(&want.3, &got.3),
            ];
            // Direct conv is forced on both sides, so even with slope 0.1 the signs agree and all four must match.
            let worst = errs.iter().cloned().fold(0f64, f64::max);
            if worst > 1e-3 {
                bad += 1;
            }
            println!(
                "kernel-chain {wform:<6} {dims:?}->{cout}: out {:.1e} xgrad {:.1e} wgrad {:.1e} bgrad {:.1e}{}",
                errs[0],
                errs[1],
                errs[2],
                errs[3],
                if worst > 1e-3 { "  BAD" } else { "" }
            );
        }

        // Polyphase `raise3d_act` and split-input `conv3d_cat_act` on awkward GPU shapes.
        let r_raise = Tensor::<5>::random([b, cout, 2 * d, 2 * h, 2 * w], Distribution::Normal(0.0, 1.0), &dev);
        let c_cat: Conv3d = Conv3dConfig::new([c + cout, cout], [3, 3, 3]).with_padding(PaddingConfig3d::Same).init(&ad);
        let b_other = Tensor::<5>::random([b, cout, d, h, w], normal, &dev);
        let r_cat = Tensor::<5>::random([b, cout, d, h, w], Distribution::Normal(0.0, 1.0), &dev);
        for slope in [1.0f32, 0.1] {
            let run_raise = |stock: bool| {
                conv_grad::set_stock(stock);
                conv_grad::set_fused(!stock);
                conv_grad::set_polyphase(!stock);
                conv_grad::force(Op::Forward, Some("direct"));
                conv_grad::force(Op::XGrad, Some("flip"));
                let xa = x.clone().autodiff().require_grad();
                let y = if stock {
                    conv_grad::conv3d_act(&conv, conv_grad::double(xa.clone()), slope)
                } else {
                    conv_grad::raise3d_act(&conv, xa.clone(), slope)
                };
                let grads = (y.clone() * r_raise.clone().autodiff()).sum().backward();
                let bgrad = read1(conv.bias.as_ref().unwrap().val().grad(&grads).unwrap());
                conv_grad::force(Op::Forward, None);
                conv_grad::force(Op::XGrad, None);
                (
                    read(y.inner()),
                    read(xa.grad(&grads).unwrap()),
                    read(conv.weight.val().grad(&grads).unwrap()),
                    bgrad,
                )
            };
            let (want_r, got_r) = (run_raise(true), run_raise(false));
            let errs_r = [
                rel(&want_r.0, &got_r.0),
                rel(&want_r.1, &got_r.1),
                rel(&want_r.2, &got_r.2),
                rel(&want_r.3, &got_r.3),
            ];
            let worst_r = if slope == 1.0 { errs_r.iter().cloned().fold(0f64, f64::max) } else { errs_r[0] };
            if worst_r > 1e-3 {
                bad += 1;
            }
            let note_r = if worst_r > 1e-3 {
                "  BAD"
            } else if slope != 1.0 && errs_r.iter().any(|e| *e > 1e-3) {
                "  (signs)"
            } else {
                ""
            };
            println!(
                "poly-raise  slope {slope:<3} {dims:?}->{cout}: out {:.1e} xgrad {:.1e} wgrad {:.1e} bgrad {:.1e}{note_r}",
                errs_r[0], errs_r[1], errs_r[2], errs_r[3]
            );

            let run_cat = |stock: bool| {
                conv_grad::set_stock(stock);
                conv_grad::set_fused(!stock);
                conv_grad::set_skip_split(!stock);
                conv_grad::force(Op::Forward, Some("direct"));
                conv_grad::force(Op::XGrad, Some("flip"));
                let aa = x.clone().autodiff().require_grad();
                let ba = b_other.clone().autodiff().require_grad();
                let y = if stock {
                    conv_grad::conv3d_act(&c_cat, conv_grad::cat_channels(aa.clone(), ba.clone()), slope)
                } else {
                    conv_grad::conv3d_cat_act(&c_cat, aa.clone(), ba.clone(), slope)
                };
                let grads = (y.clone() * r_cat.clone().autodiff()).sum().backward();
                let bgrad = read1(c_cat.bias.as_ref().unwrap().val().grad(&grads).unwrap());
                conv_grad::force(Op::Forward, None);
                conv_grad::force(Op::XGrad, None);
                (
                    read(y.inner()),
                    read(aa.grad(&grads).unwrap()),
                    read(ba.grad(&grads).unwrap()),
                    read(c_cat.weight.val().grad(&grads).unwrap()),
                    bgrad,
                )
            };
            let (want_c, got_c) = (run_cat(true), run_cat(false));
            let errs_c = [
                rel(&want_c.0, &got_c.0),
                rel(&want_c.1, &got_c.1).max(rel(&want_c.2, &got_c.2)),
                rel(&want_c.3, &got_c.3),
                rel(&want_c.4, &got_c.4),
            ];
            let worst_c = if slope == 1.0 { errs_c.iter().cloned().fold(0f64, f64::max) } else { errs_c[0] };
            if worst_c > 1e-3 {
                bad += 1;
            }
            let note_c = if worst_c > 1e-3 {
                "  BAD"
            } else if slope != 1.0 && errs_c.iter().any(|e| *e > 1e-3) {
                "  (signs)"
            } else {
                ""
            };
            println!(
                "skip-split  slope {slope:<3} {dims:?}+{cout}->{cout}: out {:.1e} xgrad {:.1e} wgrad {:.1e} bgrad {:.1e}{note_c}",
                errs_c[0], errs_c[1], errs_c[2], errs_c[3]
            );
            conv_grad::set_skip_split(false);
        }

        // Fused BatchNorm3d + LeakyReLU (f32, train + eval + running stats) on awkward shapes.
        let bn_ref = BatchNormConfig::new(c).init(&ad);
        let bn_fused = BatchNormConfig::new(c).init(&ad);
        let r_bn = Tensor::<5>::random(dims, Distribution::Normal(0.0, 1.0), &dev);
        for slope in [1.0f32, 0.01] {
            conv_grad::set_stock(true);
            let xr = x.clone().autodiff().require_grad();
            let yr = conv_grad::batch_norm3d_act(&bn_ref, xr.clone(), slope);
            let gr = (yr.clone() * r_bn.clone().autodiff()).sum().backward();

            conv_grad::set_stock(false);
            let xf = x.clone().autodiff().require_grad();
            let yf = conv_grad::batch_norm3d_act(&bn_fused, xf.clone(), slope);
            let gf = (yf.clone() * r_bn.clone().autodiff()).sum().backward();

            let (yr_v, yf_v) = (read(yr.inner()), read(yf.inner()));
            let errs_bn = [
                rel(&yr_v, &yf_v),
                rel(&read(xr.grad(&gr).unwrap()), &read(xf.grad(&gf).unwrap())),
                rel(&read1(bn_ref.gamma.val().grad(&gr).unwrap()), &read1(bn_fused.gamma.val().grad(&gf).unwrap())),
                rel(&read1(bn_ref.beta.val().grad(&gr).unwrap()), &read1(bn_fused.beta.val().grad(&gf).unwrap())),
                rel(&read1(bn_ref.running_mean.value_sync()), &read1(bn_fused.running_mean.value_sync())),
                rel(&read1(bn_ref.running_var.value_sync()), &read1(bn_fused.running_var.value_sync())),
            ];
            let worst_bn = if slope == 1.0 {
                errs_bn.iter().cloned().fold(0f64, f64::max)
            } else {
                errs_bn[0].max(errs_bn[4]).max(errs_bn[5])
            };
            if worst_bn > 1e-3 {
                bad += 1;
            }
            let note_bn = if worst_bn > 1e-3 {
                "  BAD"
            } else if slope != 1.0 && errs_bn.iter().any(|e| *e > 1e-3) {
                "  (signs)"
            } else {
                ""
            };
            println!(
                "bn3d-act    slope {slope:<4} {dims:?}: out {:.1e} xgrad {:.1e} ggrad {:.1e} bgrad {:.1e} rm {:.1e} rv {:.1e}{note_bn}",
                errs_bn[0], errs_bn[1], errs_bn[2], errs_bn[3], errs_bn[4], errs_bn[5]
            );
        }
        conv_grad::set_stock(true);
        let er = read(conv_grad::batch_norm3d_act(&bn_ref.valid(), x.clone(), 0.01));
        conv_grad::set_stock(false);
        let ef = read(conv_grad::batch_norm3d_act(&bn_fused.valid(), x.clone(), 0.01));
        let e_eval = rel(&er, &ef);
        if e_eval > 1e-3 {
            bad += 1;
        }
        println!("bn3d-eval   {dims:?}: out {e_eval:.1e}{}", if e_eval > 1e-3 { "  BAD" } else { "" });
    }

    // 2. Every layer of the missing-wedge network.
    let w = |l: usize| base << l;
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
                let worst = if slope == 1.0 { errs.iter().cloned().fold(0f64, f64::max) } else { errs[0] };
                let ran = [Op::Forward, Op::XGrad, Op::WeightGrad].map(conv_grad::last).join("/");
                if worst > 1e-3 {
                    bad += 1;
                }
                let note = if worst > 1e-3 {
                    "  BAD"
                } else if slope != 1.0 && errs.iter().any(|e| *e > 1e-3) {
                    "  (signs)"
                } else {
                    ""
                };
                println!(
                    "{what:<10} slope {slope:<3} {label:<16} ran {ran:<24} out {:.1e} xgrad {:.1e} wgrad {:.1e} bgrad {:.1e}{note}",
                    errs[0], errs[1], errs[2], errs[3]
                );
            };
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

    // 3. The whole network: step 0 starts with `head = 0` (testing probe tuning under
    //    zero body gradients), takes one Adam step so `head` is non-zero, and then
    //    compares subsequent rounds against Burn's own operations on the same weights.
    let net0 = Net::new(base, levels, &ad);
    let x = Tensor::<5>::random([batch, 1, cube, cube, cube], normal, &dev);
    let r = Tensor::<5>::random([batch, 1, cube, cube, cube], Distribution::Normal(0.0, 1.0), &dev);

    // Step 0 + Adam step under our auto path (from fresh `forget()`), so step 0 tuning runs with `head = 0`.
    conv_grad::set_stock(false);
    conv_grad::forget();
    let mut opt = conv_grad::adam();
    let loss0 = ((net0.forward(x.clone().autodiff()) - r.clone().autodiff()).powf_scalar(2.0)).mean();
    let grads0 = GradientsParams::from_grads(loss0.backward(), &net0);
    let stepped: Net = opt.step(1e-3, net0, grads0);

    // Ensure `head` is non-trivial when evaluating the full network.
    let run = |net: &Net| {
        let x = x.clone().autodiff().require_grad();
        let y = net.forward(x.clone());
        let grads = (y.clone() * r.clone().autodiff()).sum().backward();
        (read(y.inner()), read(x.grad(&grads).unwrap()))
    };
    conv_grad::set_stock(true);
    let want = run(&stepped);
    conv_grad::set_stock(false);
    for round in 0..3 {
        let got = run(&stepped);
        let (e0, e1) = (rel(&want.0, &got.0), rel(&want.1, &got.1));
        // The network uses slope 0.1 at every internal layer; output must match within 1e-3.
        if e0 > 1e-3 {
            bad += 1;
        }
        let note = if e0 > 1e-3 {
            "  BAD"
        } else if e1 > 1e-3 {
            "  (signs)"
        } else {
            ""
        };
        println!("network round {round}: out {e0:.1e} xgrad {e1:.1e}{note}");
    }
    // Without gradients (the refill's guess, applying, the check by place):
    // the network on the plain backend.
    let valid = stepped.valid();
    for round in 0..2 {
        let e = rel(&want.0, &read(valid.forward(x.clone())));
        if e > 1e-3 {
            bad += 1;
        }
        println!("network, no gradients, round {round}: out {e:.1e}{}", if e > 1e-3 { "  BAD" } else { "" });
    }
    for (key, c) in conv_grad::choices() {
        let off: Vec<String> = c.off.iter().map(|(n, d)| format!("{n} {d:.1e}")).collect();
        println!(
            "  picked {:<10} for {key}{}",
            c.name,
            if off.is_empty() { String::new() } else { format!("  (left out: {})", off.join(", ")) }
        );
    }

    // 4. Dedicated AMP check (BF16 on bf16-MMA GPUs, else F16 on f16-MMA GPUs):
    //    verifies AMP forward + backward + LossScaler + FusedAdam within AMP tolerance.
    if conv_grad::has_f16_mma(&dev) || conv_grad::has_bf16_mma(&dev) {
        let mut amp_bad = 0;
        conv_grad::set_amp(true);
        let amp_dt = conv_grad::amp_dtype_on(&dev);
        let amp_tol: f64 = if amp_dt == Some(burn::tensor::DType::BF16) { 2.5e-2 } else { 1.5e-2 };
        #[allow(non_snake_case)]
        let AMP_TOL = amp_tol;
        conv_grad::set_stock(false);
        conv_grad::forget();
        println!("\n--- {:?} AMP verification (tol {AMP_TOL:.1e}) ---", amp_dt);

        let dims = [2, 16, 12, 12, 12];
        let x_c = Tensor::<5>::random(dims, normal, &dev);
        let conv_c: Conv3d = Conv3dConfig::new([16, 16], [3, 3, 3]).with_padding(PaddingConfig3d::Same).init(&ad);
        let r_c = Tensor::<5>::random([2, 32, 24, 24, 24], Distribution::Normal(0.0, 1.0), &dev);
        for slope in [1.0f32, 0.1] {
            conv_grad::set_stock(true);
            let want_c = {
                let xa = x_c.clone().autodiff().require_grad();
                let h = conv_grad::conv3d_act(&conv_c, xa.clone(), slope);
                let y = conv_grad::cat_channels(conv_grad::double(h.clone()), conv_grad::double(h));
                let grads = (y.clone() * r_c.clone().autodiff()).sum().backward();
                let bgrad = read1(conv_c.bias.as_ref().unwrap().val().grad(&grads).unwrap());
                (read(y.inner()), read(xa.grad(&grads).unwrap()), read(conv_c.weight.val().grad(&grads).unwrap()), bgrad)
            };
            conv_grad::set_stock(false);
            conv_grad::forget();
            for wform in ["kernel", "tiles"] {
                conv_grad::force(Op::WeightGrad, Some(wform));
                let xa = x_c.clone().autodiff().require_grad();
                let h = conv_grad::conv3d_act(&conv_c, conv_grad::to_amp(xa.clone()), slope);
                let y = conv_grad::from_amp(conv_grad::cat_channels(conv_grad::double(h.clone()), conv_grad::double(h)));
                let grads = (y.clone() * r_c.clone().autodiff()).sum().backward();
                let bgrad = read1(conv_c.bias.as_ref().unwrap().val().grad(&grads).unwrap());
                conv_grad::force(Op::WeightGrad, None);
                let got_c = (read(y.inner()), read(xa.grad(&grads).unwrap()), read(conv_c.weight.val().grad(&grads).unwrap()), bgrad);
                let errs = [rel(&want_c.0, &got_c.0), rel(&want_c.1, &got_c.1), rel(&want_c.2, &got_c.2), rel(&want_c.3, &got_c.3)];
                let worst = if slope == 1.0 { errs.iter().cloned().fold(0f64, f64::max) } else { errs[0] };
                let grads_ok = got_c.1.iter().chain(&got_c.2).chain(&got_c.3).all(|v| v.is_finite());
                if worst > AMP_TOL || !grads_ok {
                    amp_bad += 1;
                }
                let note = if worst > AMP_TOL || !grads_ok {
                    "  BAD"
                } else if slope != 1.0 && errs.iter().any(|e| *e > AMP_TOL) {
                    "  (signs)"
                } else {
                    ""
                };
                println!(
                    "amp-chain slope {slope:<3} {wform:<6} {dims:?}->16: out {:.1e} xgrad {:.1e} wgrad {:.1e} bgrad {:.1e}{note}",
                    errs[0], errs[1], errs[2], errs[3]
                );
            }
        }

        // Fused BatchNorm3d + LeakyReLU in f16 AMP (train + eval + running stats).
        for dims in [[2, 16, 12, 12, 12], [2, 3, 6, 12, 24], [3, 1, 5, 7, 9]] {
            let c = dims[1];
            let bn_ref = BatchNormConfig::new(c).init(&ad);
            let bn_fused = BatchNormConfig::new(c).init(&ad);
            let x16 = Tensor::<5>::random(dims, normal, &dev).cast(DType::F16);
            let r_bn = Tensor::<5>::random(dims, Distribution::Normal(0.0, 1.0), &dev);
            for slope in [1.0f32, 0.01] {
                conv_grad::set_stock(true);
                let xr = x16.clone().autodiff().require_grad();
                let yr = conv_grad::batch_norm3d_act(&bn_ref, xr.clone(), slope);
                let gr = (conv_grad::from_amp(yr.clone()) * r_bn.clone().autodiff()).sum().backward();

                conv_grad::set_stock(false);
                let xf = x16.clone().autodiff().require_grad();
                let yf = conv_grad::batch_norm3d_act(&bn_fused, xf.clone(), slope);
                let gf = (conv_grad::from_amp(yf.clone()) * r_bn.clone().autodiff()).sum().backward();

                let (yr_v, yf_v) = (read(yr.inner()), read(yf.inner()));
                let errs_bn = [
                    rel(&yr_v, &yf_v),
                    rel(&read(xr.grad(&gr).unwrap()), &read(xf.grad(&gf).unwrap())),
                    rel(&read1(bn_ref.gamma.val().grad(&gr).unwrap()), &read1(bn_fused.gamma.val().grad(&gf).unwrap())),
                    rel(&read1(bn_ref.beta.val().grad(&gr).unwrap()), &read1(bn_fused.beta.val().grad(&gf).unwrap())),
                    rel(&read1(bn_ref.running_mean.value_sync()), &read1(bn_fused.running_mean.value_sync())),
                    rel(&read1(bn_ref.running_var.value_sync()), &read1(bn_fused.running_var.value_sync())),
                ];
                let worst_bn = if slope == 1.0 {
                    errs_bn.iter().cloned().fold(0f64, f64::max)
                } else {
                    errs_bn[0].max(errs_bn[4]).max(errs_bn[5])
                };
                if worst_bn > AMP_TOL {
                    amp_bad += 1;
                }
                let note_bn = if worst_bn > AMP_TOL {
                    "  BAD"
                } else if slope != 1.0 && errs_bn.iter().any(|e| *e > AMP_TOL) {
                    "  (signs)"
                } else {
                    ""
                };
                println!(
                    "amp-bn3d    slope {slope:<4} {dims:?}: out {:.1e} xgrad {:.1e} ggrad {:.1e} bgrad {:.1e} rm {:.1e} rv {:.1e}{note_bn}",
                    errs_bn[0], errs_bn[1], errs_bn[2], errs_bn[3], errs_bn[4], errs_bn[5]
                );
            }
            conv_grad::set_stock(true);
            let er = read(conv_grad::batch_norm3d_act(&bn_ref.valid(), x16.clone(), 0.01));
            conv_grad::set_stock(false);
            let ef = read(conv_grad::batch_norm3d_act(&bn_fused.valid(), x16, 0.01));
            let e_eval = rel(&er, &ef);
            if e_eval > AMP_TOL {
                amp_bad += 1;
            }
            println!("amp-bn3d-eval {dims:?}: out {e_eval:.1e}{}", if e_eval > AMP_TOL { "  BAD" } else { "" });
        }

        // Full U-Net AMP forward + backward + no-gradients against Burn's f32 reference `want`
        // (checking both full `y = x + head(body(x))` and the pure 18-layer f16 residual `y - x`).
        let x_vec = read(x.clone());
        let want_res: Vec<f32> = want.0.iter().zip(&x_vec).map(|(y, xi)| y - xi).collect();
        conv_grad::forget();
        for round in 0..2 {
            let got = run(&stepped);
            let got_res: Vec<f32> = got.0.iter().zip(&x_vec).map(|(y, xi)| y - xi).collect();
            let (e0, eres, e1) = (rel(&want.0, &got.0), rel(&want_res, &got_res), rel(&want.1, &got.1));
            let xgrad_ok = got.1.iter().all(|v| v.is_finite());
            if e0 > AMP_TOL || eres > AMP_TOL || !xgrad_ok {
                amp_bad += 1;
            }
            let note = if e0 > AMP_TOL || eres > AMP_TOL || !xgrad_ok {
                "  BAD"
            } else if e1 > AMP_TOL {
                "  (signs)"
            } else {
                ""
            };
            println!("amp network round {round}: out {e0:.1e} residual {eres:.1e} xgrad {e1:.1e}{note}");
        }
        let valid_amp = stepped.valid();
        let valid_out = read(valid_amp.forward(x.clone()));
        let valid_res: Vec<f32> = valid_out.iter().zip(&x_vec).map(|(y, xi)| y - xi).collect();
        let (e_valid, e_valid_res) = (rel(&want.0, &valid_out), rel(&want_res, &valid_res));
        if e_valid > AMP_TOL || e_valid_res > AMP_TOL {
            amp_bad += 1;
        }
        println!(
            "amp network, no gradients: out {e_valid:.1e} residual {e_valid_res:.1e}{}",
            if e_valid > AMP_TOL || e_valid_res > AMP_TOL { "  BAD" } else { "" }
        );

        // LossScaler + FusedAdam training steps vs f32 reference + Inf skip check.
        let mut net_ref = stepped.clone();
        let mut net_amp = stepped.clone();
        let mut opt_ref = conv_grad::adam();
        let mut opt_amp = conv_grad::adam();
        let mut scaler = conv_grad::LossScaler::new();
        for _ in 0..2 {
            conv_grad::set_stock(true);
            let l_ref = ((net_ref.forward(x.clone().autodiff()) - r.clone().autodiff()).powf_scalar(2.0)).mean();
            let g_ref = GradientsParams::from_grads(l_ref.backward(), &net_ref);
            net_ref = opt_ref.step(1e-3, net_ref, g_ref);

            conv_grad::set_stock(false);
            let l_amp = ((net_amp.forward(x.clone().autodiff()) - r.clone().autodiff()).powf_scalar(2.0)).mean();
            let g_amp = GradientsParams::from_grads(scaler.scale(l_amp).backward(), &net_amp);
            net_amp = scaler.step(&mut opt_amp, 1e-3, net_amp, g_amp);
        }
        conv_grad::set_stock(true);
        let ref_out = read(net_ref.valid().forward(x.clone()));
        conv_grad::set_stock(false);
        let amp_out = read(net_amp.valid().forward(x.clone()));
        let e_step = rel(&ref_out, &amp_out);
        if e_step > AMP_TOL || scaler.skipped_steps() != 0 {
            amp_bad += 1;
        }
        println!(
            "amp scaler+adam 2 steps: out {e_step:.1e}, scale {}, skipped {}{}",
            scaler.current_scale(),
            scaler.skipped_steps(),
            if e_step > AMP_TOL || scaler.skipped_steps() != 0 { "  BAD" } else { "" }
        );

        let inf_loss = (net_amp.forward(x.clone().autodiff()) * f32::INFINITY).sum();
        let g_inf = GradientsParams::from_grads(scaler.scale(inf_loss).backward(), &net_amp);
        net_amp = scaler.step(&mut opt_amp, 1e-1, net_amp, g_inf);
        let after_skip = read(net_amp.valid().forward(x.clone()));
        let skip_ok = after_skip == amp_out && scaler.skipped_steps() == 1 && scaler.current_scale() == 2048.0;
        if !skip_ok {
            amp_bad += 1;
        }
        println!(
            "amp scaler inf-skip: unchanged {}, scale {}, skipped {}{}",
            after_skip == amp_out,
            scaler.current_scale(),
            scaler.skipped_steps(),
            if skip_ok { "" } else { "  BAD" }
        );

        for (key, c) in conv_grad::choices() {
            let off: Vec<String> = c.off.iter().map(|(n, d)| format!("{n} {d:.1e}")).collect();
            println!(
                "  picked {:<10} for {key}{}",
                c.name,
                if off.is_empty() { String::new() } else { format!("  (left out: {})", off.join(", ")) }
            );
        }
        println!("amp: {amp_bad} results off by more than {AMP_TOL:.1e}");
        bad += amp_bad;
        conv_grad::set_amp(false);
    }

    println!("{bad} results off by more than 1e-3");
    Ok(())
}
