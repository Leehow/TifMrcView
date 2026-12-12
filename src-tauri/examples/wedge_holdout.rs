//! Held-out-tilt validation of missing-wedge correction:
//! wedge_holdout STACK TLT LO HI [THICKNESS=128] [STEPS=2000] [CUBE=48] [OUT_DIR]
//!
//! STACK holds aligned views (one per section, in TLT order). The views
//! with tilts in [LO, HI] are left out of everything: the tomograms are
//! reconstructed (WBP) from the rest, every method is trained on those, and
//! each result is projected back to the left-out tilts and compared with
//! the measured views there (Fourier ring correlation in frequency bands,
//! middle half of the width, where rays stay inside the slab). Without
//! movie frames the halves are the kept views alternately.
//! Methods: WBP, WBP + Gaussian σ1, IsoNet on the one tomogram, halves,
//! halves then ICECREAM-style equivariance for the last third
//! (HOLDOUT_EQUI_FROM, default 0.67), full ICECREAM with HOLDOUT_FULL_ICECREAM=1.
//! HOLDOUT_PRODUCT=1: instead of those, the training the pipeline runs
//! (`pipeline::halves_config`: refill, sized by this card; STEPS and CUBE
//! are not used), with the data's lowest frequencies or without as
//! TMV_WEDGE_RESTORE_LOW says (1 or unset: with; 0: without);
//! HOLDOUT_ODD=PATH: use STACK as the even-frame stack and PATH as the
//! odd-frame stack (matching the movie-frame pipeline) instead of splitting
//! kept views alternately;
//! HOLDOUT_FULL=1 / HOLDOUT_FREE=0.2 override `full_loss` / `free_turns`.
use anyhow::{bail, Context, Result};
use std::{path::Path, time::Instant};
use tifmrcview_lib::{formats, image::OpenImage, tomo::{quality, recon}, wedge};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: wedge_holdout STACK TLT LO HI [THICKNESS=128] [STEPS=2000] [CUBE=48] [OUT_DIR]";
    let (stack, tlt) = (args.get(1).context(usage)?, args.get(2).context(usage)?);
    let lo: f64 = args.get(3).context(usage)?.parse()?;
    let hi: f64 = args.get(4).context(usage)?.parse()?;
    let z: usize = args.get(5).map(|s| s.parse()).transpose()?.unwrap_or(128);
    let steps: usize = args.get(6).map(|s| s.parse()).transpose()?.unwrap_or(2000);
    let cube: usize = args.get(7).map(|s| s.parse()).transpose()?.unwrap_or(48);
    let out = args.get(8);

    let img = OpenImage::new(1, formats::open(Path::new(stack))?, 1 << 30);
    let info = img.info();
    let (w, h, n) = (info.width, info.height, info.size_z);
    let angles: Vec<f64> = std::fs::read_to_string(tlt)?.split_whitespace().filter_map(|s| s.parse().ok()).collect();
    if angles.len() != n {
        bail!("{n} views but {} tilts", angles.len());
    }
    let read_stack = |path: &str| -> Result<Vec<f32>> {
        let im = OpenImage::new(1, formats::open(Path::new(path))?, 1 << 30);
        let inf = im.info();
        if (inf.width, inf.height, inf.size_z) != (w, h, n) {
            bail!("{path} shape {}×{}×{} != {w}×{h}×{n}", inf.width, inf.height, inf.size_z);
        }
        let mut buf = Vec::with_capacity(n * w * h);
        for v in 0..n {
            let (page, s) = inf.locate(0, v, 0);
            let p = im.page(page)?;
            let p = &p[s.min(p.len() - 1)];
            buf.extend((0..w * h).map(|i| p.data.get_f64(i) as f32));
        }
        Ok(buf)
    };
    let even_views = read_stack(stack)?;
    let odd_views = match std::env::var("HOLDOUT_ODD") {
        Ok(path) if !path.trim().is_empty() => Some(read_stack(&path)?),
        _ => None,
    };
    let views: Vec<f32> = match &odd_views {
        Some(ov) => even_views.iter().zip(ov).map(|(e, o)| 0.5 * (e + o)).collect(),
        None => even_views.clone(),
    };
    let held: Vec<usize> = (0..n).filter(|&v| (lo..=hi).contains(&angles[v])).collect();
    let mut kept: Vec<usize> = (0..n).filter(|v| !held.contains(v)).collect();
    kept.sort_by(|&a, &b| angles[a].total_cmp(&angles[b]));
    if held.len() < 3 || kept.len() < 6 {
        bail!("need at least 3 left-out and 6 kept views ({} / {})", held.len(), kept.len());
    }
    println!("{w}×{h}, {n} views; leaving out {} ({lo}°..{hi}°), keeping {}, thickness {z}", held.len(), kept.len());

    // WBP of a set of views → volume X fastest, then Y, then Z (beam).
    let wbp_from = |src: &[f32], set: &[usize]| -> Result<Vec<f32>> {
        let data: Vec<f32> = set.iter().flat_map(|&v| src[v * w * h..(v + 1) * w * h].iter().copied()).collect();
        let a: Vec<f64> = set.iter().map(|&v| angles[v]).collect();
        let g = recon::Geometry::new(w, z, &a, 0.0)?;
        let p = recon::Params { thickness: z, ..Default::default() };
        let mut yzx = vec![0f32; h * z * w];
        recon::reconstruct(&recon::Views { data: &data, w, h, views: set.len() }, &g, &p, &mut |y0, k, slab| {
            yzx[y0 * z * w..(y0 + k) * z * w].copy_from_slice(&slab);
            Ok(())
        }, &|_, _| {})?;
        Ok(to_zyx(&yzx, w, h, z))
    };
    let t0 = Instant::now();
    let (a, b, full) = match &odd_views {
        Some(ov) => {
            let a = wbp_from(&even_views, &kept)?;
            let b = wbp_from(ov, &kept)?;
            let full: Vec<f32> = a.iter().zip(&b).map(|(x, y)| 0.5 * (x + y)).collect();
            (a, b, full)
        }
        None => {
            let full = wbp_from(&views, &kept)?;
            let even: Vec<usize> = kept.iter().copied().step_by(2).collect();
            let odd: Vec<usize> = kept.iter().copied().skip(1).step_by(2).collect();
            (wbp_from(&views, &even)?, wbp_from(&views, &odd)?, full)
        }
    };
    println!("WBP in {:.1} s", t0.elapsed().as_secs_f64());

    let dims = [w, h, z];
    let kept_tilts: Vec<f32> = kept.iter().map(|&v| angles[v] as f32).collect();
    let range = [kept_tilts.iter().cloned().fold(f32::MAX, f32::min), kept_tilts.iter().cloned().fold(f32::MIN, f32::max)];
    let (dev, backend) = tifmrcview_lib::classify::device();
    println!("training on {backend}");
    let mut methods: Vec<(&str, Vec<f32>)> = vec![("WBP", full.clone())];
    let gauss = wedge::smooth(&wedge::Vol { n: dims, v: full.clone().into() }, 1.0).v.into_vec();
    methods.push(("WBP + Gauss σ1", gauss));
    // HOLDOUT_ONLY_WARM: skip IsoNet and plain halves (for seed or weight
    // sweeps of the warm start); HOLDOUT_SEED, HOLDOUT_EQUI_W override those.
    let only_warm = std::env::var("HOLDOUT_ONLY_WARM").is_ok();
    let seed: Option<u64> = std::env::var("HOLDOUT_SEED").ok().and_then(|v| v.parse().ok());
    let equi_w: f32 = std::env::var("HOLDOUT_EQUI_W").ok().and_then(|v| v.parse().ok()).unwrap_or(2.0);
    let mut halves_cfg = wedge::TrainConfig { cube, iterations: 3, steps: steps / 3, ..Default::default() };
    if let Some(seed) = seed {
        halves_cfg.seed = seed;
    }
    let product = std::env::var("HOLDOUT_PRODUCT").is_ok();
    if product {
        let t = Instant::now();
        let mut cfg = tifmrcview_lib::tomo::pipeline::halves_config(tifmrcview_lib::tomo::pipeline::card_mb());
        if let Some(seed) = seed {
            cfg.seed = seed;
        }
        if let Some(v) = std::env::var("HOLDOUT_FULL").ok().and_then(|v| v.parse::<u8>().ok()) {
            cfg.full_loss = v != 0;
        }
        if let Some(v) = std::env::var("HOLDOUT_FREE").ok().and_then(|v| v.parse::<f32>().ok()) {
            cfg.free_turns = v;
        }
        let total = cfg.iterations * cfg.steps;
        println!("product: cube {}, {total} steps, batch {}, {} cubes, full_loss {}, free_turns {}, restore_low {}", cfg.cube, cfg.batch, cfg.count, cfg.full_loss, cfg.free_turns, std::env::var("TMV_WEDGE_RESTORE_LOW").unwrap_or_else(|_| "1 (default without a check)".into()));
        methods.push(("product (refill)", wedge::train_halves_and_apply(&dev, &a, &b, dims, &kept_tilts, &cfg, |p| {
            if p.iteration <= p.iterations && (p.step % 100 == 0 || p.step == p.steps) {
                let done = (p.iteration - 1) * p.steps + p.step;
                println!("  step {done}/{total} loss {:.6} at {:.1} s ({:.3} s/step)", p.loss, t.elapsed().as_secs_f64(), t.elapsed().as_secs_f64() / done as f64);
            }
        })?));
        println!("product (refill) in {:.0} s", t.elapsed().as_secs_f64());
    }
    if !only_warm && !product {
    let t1 = Instant::now();
    let single_cfg = wedge::TrainConfig { cube: 32, iterations: 3, steps: steps / 3, smooth: 1.0, ..Default::default() };
    methods.push(("IsoNet (one tomogram)", wedge::train_and_apply(&dev, &full, dims, range, &single_cfg, |_| {})?));
    println!("IsoNet in {:.0} s", t1.elapsed().as_secs_f64());
    let t2 = Instant::now();
    methods.push(("halves", wedge::train_halves_and_apply(&dev, &a, &b, dims, &kept_tilts, &halves_cfg, |_| {})?));
    println!("halves in {:.0} s", t2.elapsed().as_secs_f64());
    }
    // Halves first, equivariance for the last third (half the pairs per step).
    let from: f32 = std::env::var("HOLDOUT_EQUI_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0.67);
    if !product {
    let t3 = Instant::now();
    let warm = wedge::TrainConfig { equivariant: equi_w, equi_from: from, ..halves_cfg.clone() };
    methods.push(("halves → equivariant", wedge::train_halves_and_apply(&dev, &a, &b, dims, &kept_tilts, &warm, |p| {
        if p.step % 100 == 0 || p.step == p.steps {
            println!("  round {} step {} loss {:.6} at {:.1} s", p.iteration, p.step, p.loss, t3.elapsed().as_secs_f64());
        }
    })?));
    println!("halves → equivariant (from {from}, weight {equi_w}, seed {}) in {:.0} s", warm.seed, t3.elapsed().as_secs_f64());
    }
    if !product && std::env::var("HOLDOUT_FULL_ICECREAM").is_ok() {
        let t4 = Instant::now();
        let cfg = wedge::TrainConfig { equivariant: 2.0, ..halves_cfg };
        methods.push(("ICECREAM", wedge::train_halves_and_apply(&dev, &a, &b, dims, &kept_tilts, &cfg, |_| {})?));
        println!("ICECREAM in {:.0} s", t4.elapsed().as_secs_f64());
    }

    // Project each result to the left-out tilts and compare
    // (`quality::score_views`, shared with the pipeline and the D1 bench).
    let held_angles: Vec<f64> = held.iter().map(|&v| angles[v]).collect();
    let held_views: Vec<f32> = held.iter().flat_map(|&v| views[v * w * h..(v + 1) * w * h].iter().copied()).collect();
    let measured = quality::HeldViews { views: &held_views, w, h, angles: &held_angles, z_offset: 0.0, y_slope: 0.0 };
    println!("\nFRC with the measured left-out views (cycles/px bands {:?}); after ±: gain over WBP per view and its standard error:", quality::HELD_BANDS);
    let mut base: Option<quality::TiltScore> = None;
    for (name, vol) in &methods {
        let score = quality::score_views(vol, dims, &measured)?;
        let gain = base.as_ref().map(|b| score.better(b));
        let cols: Vec<String> = score.frc().iter().enumerate().map(|(b, f)| match &gain {
            Some(g) => format!("{f:.3} ({:+.3}±{:.3})", g[b].0, g[b].1),
            None => format!("{f:.3}"),
        }).collect();
        let (mean, se) = score.wide_mean();
        println!("  {name:<24} {}   {:?}: {mean:.3}±{se:.3} per view {:.3?}", cols.join("  "), quality::HELD_WIDE, score.wide_per_view());
        if base.is_none() {
            base = Some(score);
        }
        if let Some(dir) = out {
            let file = format!("{dir}/{}.xz.png", name.to_lowercase().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect::<String>());
            let xz: Vec<f32> = (0..z).flat_map(|zz| vol[(zz * h + h / 2) * w..(zz * h + h / 2 + 1) * w].iter().copied()).collect();
            save_png(&file, &xz, w, z)?;
            let mrc = file.trim_end_matches(".xz.png").to_owned() + ".mrc";
            tifmrcview_lib::tomo::output::write_mrc(&mrc, vol, dims, tifmrcview_lib::tomo::output::pixel_a(&img), false)?;
        }
    }
    Ok(())
}

/// [y][z][x] → [z][y][x].
fn to_zyx(v: &[f32], w: usize, h: usize, z: usize) -> Vec<f32> {
    let mut out = vec![0f32; v.len()];
    for y in 0..h {
        for zz in 0..z {
            out[(zz * h + y) * w..(zz * h + y + 1) * w].copy_from_slice(&v[(y * z + zz) * w..(y * z + zz + 1) * w]);
        }
    }
    out
}

fn save_png(path: &str, v: &[f32], w: usize, h: usize) -> Result<()> {
    let mut sorted = v.to_vec();
    sorted.sort_by(f32::total_cmp);
    let (lo, hi) = (sorted[sorted.len() / 100], sorted[sorted.len() * 99 / 100]);
    let pixels = v.iter().map(|&v| ((v - lo) / (hi - lo).max(1e-20) * 255.0).clamp(0.0, 255.0) as u8).collect();
    image::GrayImage::from_raw(w as u32, h as u32, pixels).context("PNG shape")?.save(path)?;
    Ok(())
}
