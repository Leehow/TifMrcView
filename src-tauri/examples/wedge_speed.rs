//! Seconds per step of the halves training of the missing-wedge network,
//! on made-up data (nothing to download):
//!
//! cargo run --release --no-default-features --features pro --example wedge_speed
//!
//! Three runs with the same network, cubes and batch:
//!   host steps  the step as it was: cubes turned on the host, uploaded at
//!               every step, read back once on the way to the network, the
//!               loss read at every step (`TrainConfig::legacy_step`)
//!   card steps  the step as it is: everything on the card
//!   network     the network's forward and backward pass and the optimiser
//!               alone, on fixed cubes: what no data path can go below
//! The first steps of each run (kernels compiled and tuned) are not counted.
//!
//! TMV_SPEED_CUBE 48, TMV_SPEED_BASE 16, TMV_SPEED_LEVELS 3, TMV_SPEED_BATCH 4,
//! TMV_SPEED_STEPS 100, TMV_SPEED_COUNT 120, TMV_SPEED_EQUI 0 (2: the
//! ICECREAM-style steps instead), TMV_SPEED_ONLY host|card|network,
//! TMV_SPEED_REFILL 0 (1: the pipeline's refill steps, `TrainConfig::refill`,
//! on pairs of cubes: batch 4 is 2 pairs, 4 cubes through the network).
//! With TMV_WEDGE_PROFILE=1 the training prints where a step's time goes.
use anyhow::Result;
use burn::optim::GradientsParams;
use burn::tensor::{Tensor, TensorData};
use std::time::Instant;
use tifmrcview_lib::{conv_grad, wedge};

fn env<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// Steps before the clock starts.
const WARM: usize = 20;

fn main() -> Result<()> {
    let (cube, base, levels, batch): (usize, usize, usize, usize) = (env("TMV_SPEED_CUBE", 48), env("TMV_SPEED_BASE", 16), env("TMV_SPEED_LEVELS", 3), env("TMV_SPEED_BATCH", 4));
    let steps: usize = env::<usize>("TMV_SPEED_STEPS", 100).max(WARM + 10);
    let only = std::env::var("TMV_SPEED_ONLY").unwrap_or_default();
    let (dev, backend) = tifmrcview_lib::classify::device();
    println!(
        "device {backend}: cube {cube}, base {base}, levels {levels}, batch {batch}, {steps} steps ({WARM} not counted){}",
        if conv_grad::amp_active_on(&dev) { ", amp" } else { "" }
    );

    // Two halves: waves plus each half's own noise.
    let side = (2 * cube).max(96);
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut noise = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let wave = |i: usize| ((i % side) as f32 * 0.31).sin() + (((i / side) % side) as f32 * 0.17 + (i / (side * side)) as f32 * 0.23).cos();
    let mut half = || wedge::Vol { n: [side; 3], v: (0..side * side * side).map(|i| wave(i) + 2.0 * noise()).collect() };
    let (a, b) = (half(), half());
    let tilts: Vec<f32> = (-20..=20).map(|i| i as f32 * 3.0).collect();
    let g = wedge::Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: Some(-60.0) };
    let equi: f32 = env("TMV_SPEED_EQUI", 0.0);
    let refill = env("TMV_SPEED_REFILL", 0) == 1;
    let cfg = wedge::TrainConfig { cube, base, levels, batch, count: env("TMV_SPEED_COUNT", 120), iterations: 1, steps, equivariant: equi, refill, ..Default::default() };

    let halves = |legacy_step: bool| -> Result<f64> {
        let t0 = Instant::now();
        let mut warm = None;
        wedge::train_halves_on(&[dev.clone()], &a, &b, &g, &tilts, &wedge::TrainConfig { legacy_step, ..cfg.clone() }, |p| {
            if p.step >= WARM && warm.is_none() {
                warm = Some((p.step, t0.elapsed().as_secs_f64()));
            }
        })?;
        let (at, s) = warm.unwrap_or((0, 0.0));
        Ok((t0.elapsed().as_secs_f64() - s) / (steps - at).max(1) as f64)
    };
    let mut host = None;
    if only.is_empty() || only == "host" {
        let s = halves(true)?;
        println!("host steps: {:.4} s/step", s);
        host = Some(s);
    }
    if only.is_empty() || only == "card" {
        let s = halves(false)?;
        println!("card steps: {:.4} s/step{}", s, host.map_or(String::new(), |h| format!("  ({:.2}× the host steps' speed)", h / s)));
    }
    if only.is_empty() || only == "network" {
        let ad = dev.clone().autodiff();
        let mut net = wedge::Net::new(base, levels, &ad);
        let mut opt = conv_grad::adam();
        let mut scaler = conv_grad::LossScaler::new();
        let n3 = cube * cube * cube;
        let mut cubes = |k: f32| Tensor::<5>::from_data(TensorData::new((0..batch * n3).map(|i| wave(i) * k + noise()).collect::<Vec<f32>>(), [batch, 1, cube, cube, cube]), &ad);
        let (x, t) = (cubes(1.0), cubes(0.9));
        let t0 = Instant::now();
        let mut warm = 0.0;
        for step in 0..steps {
            let d = net.forward(x.clone()) - t.clone();
            let l = (d.clone() * d).mean();
            let read = (step % 5 == 4).then(|| l.clone().inner());
            let grads = GradientsParams::from_grads(scaler.scale(l).backward(), &net);
            net = scaler.step(&mut opt, 4e-4, net, grads);
            // As the training does: wait for the card every fifth step.
            if let Some(l) = read {
                let _: f32 = l.into_scalar();
                if step + 1 == WARM {
                    warm = t0.elapsed().as_secs_f64();
                }
            }
        }
        println!("network alone: {:.4} s/step", (t0.elapsed().as_secs_f64() - warm) / (steps - WARM) as f64);
    }
    Ok(())
}
