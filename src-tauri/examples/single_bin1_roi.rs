//! Native-resolution (`bin1` / `bin2`) single-axis Cryo-ET ROI workflow driver:
//!   --mode motion : Full-resolution (`preview=false`, `even_odd=true`, `local=true`) EER/MRC
//!                   movie motion correction via TifMrcView's Metal/CPU engine.
//!   --mode recon  : Streaming 3D-CTF phase-flipped ROI WBP (`Filter::Ramp`, exact `z_offset` +
//!                   `y_slope` flattening) on independent `(full, even, odd)` movie-frame stacks,
//!                   with optional native-resolution `ctf::fit_series` refit.
use anyhow::{bail, Context, Result};
use std::path::Path;
use std::time::Instant;
use tifmrcview_lib::{
    motion::{self, series::SeriesReq},
    tomo::{
        ctf,
        dataset::{Ctf, Dataset},
        dual::{wbp_roi_streaming_single_ctf3d, RoiBox},
        output, pipeline, recon, Alignment,
    },
};

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn parse_roi(s: &str) -> Result<RoiBox> {
    let p: Vec<usize> = s.split(',').map(|x| x.trim().parse()).collect::<std::result::Result<_, _>>()?;
    if p.len() != 5 {
        bail!("--roi expects x0,y0,nx,ny,nz");
    }
    Ok(RoiBox { x0: p[0], y0: p[1], nx: p[2], ny: p[3], nz: p[4] })
}

fn scale_alignment(a: &Alignment, scale: f64, target_w: usize, target_h: usize) -> Alignment {
    let mut out = a.clone();
    out.width = target_w;
    out.height = target_h;
    for v in &mut out.views {
        v.shift[0] *= scale;
        v.shift[1] *= scale;
    }
    out
}

fn run_motion(args: &[String]) -> Result<()> {
    let t0 = Instant::now();
    let mdoc = arg_val(args, "--mdoc").context("--mdoc required")?;
    let output = arg_val(args, "--output").context("--output required")?;
    let folder = arg_val(args, "--folder");
    let gain = arg_val(args, "--gain");
    let patches: usize = arg_val(args, "--patches").and_then(|s| s.parse().ok()).unwrap_or(5);
    let local = !has_flag(args, "--global-only");
    let working: usize = arg_val(args, "--working").and_then(|s| s.parse().ok()).unwrap_or(1024);

    if let Some(parent) = Path::new(&output).parent() {
        std::fs::create_dir_all(parent)?;
    }
    motion::begin();
    let mut p = motion::Params::default();
    p.preview = false;
    p.even_odd = true;
    p.local = local;
    p.patches = patches;
    p.working_size = working;
    p.gain_path = gain;
    p.backend = "auto".into();

    eprintln!(
        "[single_bin1_roi/motion] mdoc={} -> out={} (local={}, patches={}, working={}, even_odd=true, preview=false)",
        mdoc, output, local, patches, working
    );
    let res = motion::series::run(
        &SeriesReq {
            mdoc,
            folder,
            output: output.clone(),
            params: p,
            drop_tilts: false,
            fresh: has_flag(args, "--fresh"),
            preview: false,
        },
        &|stage, done, total| {
            if done == 1 || done == total || done % 5 == 0 {
                eprintln!("[motion] {stage}: {done}/{total} ({:.1}s)", t0.elapsed().as_secs_f64());
            }
        },
    )?;
    eprintln!(
        "[single_bin1_roi/motion] DONE shape={:?} pixelA={:?} complete={} warnings={:?} in {:.1}s",
        res.shape,
        res.pixel_a,
        res.complete,
        res.warnings,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn run_recon(args: &[String]) -> Result<()> {
    let t0 = Instant::now();
    let tomo_json = arg_val(args, "--tomo-json").context("--tomo-json required")?;
    let full_stack = arg_val(args, "--stack").context("--stack required")?;
    let even_stack = arg_val(args, "--even");
    let odd_stack = arg_val(args, "--odd");
    let roi = parse_roi(&arg_val(args, "--roi").context("--roi x0,y0,nx,ny,nz required")?)?;
    let out_dir = arg_val(args, "--out-dir").context("--out-dir required")?;
    let bin: usize = arg_val(args, "--bin").and_then(|s| s.parse().ok()).unwrap_or(1);
    let slab_defocus: f64 = arg_val(args, "--slab-defocus").and_then(|s| s.parse().ok()).unwrap_or(150.0);
    let ctf_3d = !has_flag(args, "--no-ctf3d");
    let refit_ctf = has_flag(args, "--refit-ctf");
    let z_off_override: Option<f64> = arg_val(args, "--z-offset").and_then(|s| s.parse().ok());
    let y_slope_override: Option<f64> = arg_val(args, "--y-slope").and_then(|s| s.parse().ok());
    let pixel_override: Option<f64> = arg_val(args, "--pixel-a").and_then(|s| s.parse().ok());

    std::fs::create_dir_all(&out_dir)?;
    let mut ds: Dataset = serde_json::from_str(&std::fs::read_to_string(&tomo_json)?)?;
    let al_orig = ds.alignment.clone().context("tomo.json missing alignment")?;
    let img_full = pipeline::open(&full_stack)?;
    let info = img_full.info();
    let scale = info.width as f64 / al_orig.width as f64;
    if (scale - (info.height as f64 / al_orig.height as f64)).abs() > 1e-4 {
        bail!("non-isotropic stack scale vs alignment");
    }
    let al = if (scale - 1.0).abs() > 1e-6 {
        eprintln!(
            "[recon] Scaling alignment {:.2}x: {}x{} -> {}x{}",
            scale, al_orig.width, al_orig.height, info.width, info.height
        );
        scale_alignment(&al_orig, scale, info.width, info.height)
    } else {
        al_orig
    };

    let stack_pixel_a = pixel_override.unwrap_or_else(|| {
        let base_px = ds.optics.pixel_a.unwrap_or_else(|| output::pixel_a(&img_full));
        base_px / scale
    });
    let out_pixel_a = stack_pixel_a * bin as f64;

    // Extract z_offset & y_slope from latest tomogram in tomo.json if not overridden (and rescale cleanly!).
    let (z_offset, y_slope) = match (z_off_override, y_slope_override) {
        (Some(z), Some(y)) => (z, y),
        _ => {
            let last = ds.tomograms.first().context("no tomograms in tomo.json and no --z-offset/--y-slope")?;
            let (z_src, y_src) = if let Some([zo, ys]) = last.sloped {
                (zo, ys)
            } else {
                (last.z_offset.unwrap_or(0.0), 0.0)
            };
            // last was reconstructed at `last.bin` of `al_orig`; our output is at `bin` of `info` (= scale * al_orig)
            let z_scale = scale * (last.bin as f64) / (bin as f64);
            (z_off_override.unwrap_or(z_src * z_scale), y_slope_override.unwrap_or(y_src))
        }
    };

    // Optional native-resolution CTF refit on the full stack!
    let ctf_fits: Option<Ctf> = if refit_ctf {
        eprintln!("[recon] Refitting per-tilt CTF on {} ({}x{}, {:.4} A/px)...", full_stack, info.width, info.height, stack_pixel_a);
        ds.stack = full_stack.clone();
        ds.alignment = Some(al.clone());
        ds.optics.pixel_a = Some(stack_pixel_a);
        let ctf_params = tifmrcview_lib::ctf::Params {
            voltage_kv: ds.optics.kv,
            cs_mm: ds.optics.cs_mm,
            amp_contrast: ds.optics.amplitude,
            pixel_a: stack_pixel_a,
            res_low_a: 35.0,
            res_high_a: (2.0 * stack_pixel_a).max(5.0),
            df_min_a: 5000.0,
            df_max_a: 70000.0,
            max_astig_a: 2500.0,
            phase: false,
            backend: None,
        };
        let fits = ctf::fit_series(&img_full, &ds, &ctf_params, 512, &|i, n| {
            if i == 1 || i == n || i % 20 == 0 {
                eprintln!("[ctf] {i}/{n} ({:.1}s)", t0.elapsed().as_secs_f64());
            }
        })?;
        let mut dfs: Vec<f64> = fits.tilts.iter().map(|t| 0.5 * (t.df1 + t.df2) / 1e4).collect();
        dfs.sort_by(f64::total_cmp);
        let mut fres: Vec<f64> = fits.tilts.iter().map(|t| t.fit_res).collect();
        fres.sort_by(f64::total_cmp);
        eprintln!(
            "[ctf] Refitted {}: gradient={}, med_df={:.3} um, best_fitRes={:.2} A, med_fitRes={:.2} A",
            fits.tilts.len(),
            fits.gradient,
            dfs[dfs.len() / 2],
            fres[0],
            fres[fres.len() / 2]
        );
        std::fs::write(format!("{out_dir}/ctf_refit.json"), serde_json::to_string_pretty(&fits)?)?;
        Some(fits)
    } else {
        ds.ctf.clone()
    };

    let ctf_flip = ctf_fits.as_ref().map(|f| (f, &ds.optics, stack_pixel_a));
    eprintln!(
        "[recon] ROI={}x{}x{} at ({},{}) | out_apix={:.4} A/px | z_off={:.3} y_slope={:.6} | ctf_3d={} slab={:.0}A",
        roi.nx, roi.ny, roi.nz, roi.x0, roi.y0, out_pixel_a, z_offset, y_slope, ctf_3d, slab_defocus
    );

    // Save exact kept tilt angles (.tlt) matching reconstructed volume!
    let kept_angles: Vec<f64> = al.views.iter().filter(|v| !v.excluded).map(|v| v.refined()).collect();
    let tlt_txt = kept_angles.iter().map(|a| format!("{a:.4}")).collect::<Vec<_>>().join("\n") + "\n";
    std::fs::write(format!("{out_dir}/tilts.tlt"), &tlt_txt)?;

    // Reconstruct full (unless --skip-full), even, and odd stacks sequentially (peak RAM ~1 ROI volume!).
    let mut jobs: Vec<(&str, String)> = Vec::new();
    if !has_flag(args, "--skip-full") {
        jobs.push(("full", full_stack.clone()));
    }
    if let Some(ev) = even_stack {
        jobs.push(("even", ev));
    }
    if let Some(od) = odd_stack {
        jobs.push(("odd", od));
    }

    for (tag, stack_path) in &jobs {
        let ts = Instant::now();
        eprintln!("[recon/{tag}] Streaming 3D-CTF WBP from {stack_path}...");
        let img = if stack_path == &full_stack {
            img_full.clone()
        } else {
            pipeline::open(stack_path)?
        };
        let vol = wbp_roi_streaming_single_ctf3d(
            &img,
            &al,
            bin,
            ctf_flip,
            ctf_3d,
            slab_defocus,
            roi,
            z_offset,
            y_slope,
            recon::Filter::Ramp,
            &|done, total| {
                if done == 1 || done == total || done % 15 == 0 {
                    eprintln!("[recon/{tag}] views {done}/{total} ({:.1}s)", ts.elapsed().as_secs_f64());
                }
            },
        )?;
        let out_mrc = format!("{out_dir}/roi_{tag}.mrc");
        output::write_mrc(&out_mrc, &vol, [roi.nx, roi.ny, roi.nz], out_pixel_a, false)?;
        eprintln!(
            "[recon/{tag}] Wrote {out_mrc} ({}x{}x{}, {:.4} A/px) in {:.1}s",
            roi.nx,
            roi.ny,
            roi.nz,
            out_pixel_a,
            ts.elapsed().as_secs_f64()
        );
    }

    let meta = serde_json::json!({
        "stack": full_stack,
        "shape_xyz": [roi.nx, roi.ny, roi.nz],
        "roi_xy0": [roi.x0, roi.y0],
        "stack_pixel_a": stack_pixel_a,
        "out_pixel_a": out_pixel_a,
        "z_offset": z_offset,
        "y_slope": y_slope,
        "ctf_3d": ctf_3d,
        "slab_defocus_a": slab_defocus,
        "refit_ctf": refit_ctf,
        "n_views": kept_angles.len(),
        "tilt_min": kept_angles.iter().copied().fold(f64::INFINITY, f64::min),
        "tilt_max": kept_angles.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        "wall_s": t0.elapsed().as_secs_f64(),
    });
    std::fs::write(format!("{out_dir}/meta.json"), serde_json::to_string_pretty(&meta)?)?;
    eprintln!("[single_bin1_roi/recon] ALL DONE in {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match arg_val(&args, "--mode").as_deref() {
        Some("motion") => run_motion(&args),
        Some("recon") => run_recon(&args),
        _ => bail!("Usage: single_bin1_roi --mode <motion|recon> ..."),
    }
}
