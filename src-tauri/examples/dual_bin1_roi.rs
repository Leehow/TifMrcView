//! Streaming native-bin1 ROI dual-axis WBP reconstruction, fine bin1 3D TPS registration,
//! and frozen linear v4.1 3D Fourier fusion driver.
//!
//! Usage:
//!   cargo run --profile fast --no-default-features --features cli --example dual_bin1_roi -- \
//!     --json-a <3a.tomo.json> --json-b <3b.tomo.json> \
//!     --roi 1024,1280,2048,1024,256 --out-dir <out_dir> [--pad-b 96]

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use tifmrcview_lib::tomo::{
    dataset::Dataset,
    dual::{
        apply_mean_offset, overlap_mean_offset, refine_registration_from_init, warp_b_to_a_geom,
        wbp_roi_streaming, DualMergePlan, RoiBox,
    },
    output, pipeline, recon, Alignment,
};

fn parse_roi(s: &str) -> Result<RoiBox> {
    let v: Vec<usize> = s.split(',').map(|x| x.trim().parse()).collect::<std::result::Result<_, _>>()?;
    if v.len() != 5 {
        bail!("--roi expects x0,y0,nx,ny,nz, got {s}");
    }
    Ok(RoiBox { x0: v[0], y0: v[1], nx: v[2], ny: v[3], nz: v[4] })
}

fn range_and_step(a: &Alignment) -> ([f32; 2], f64) {
    let mut used: Vec<f64> = a.views.iter().filter(|v| !v.excluded).map(|v| v.refined()).collect();
    used.sort_by(f64::total_cmp);
    let lo = used.first().copied().unwrap_or(-60.0) as f32;
    let hi = used.last().copied().unwrap_or(60.0) as f32;
    let mut steps: Vec<f64> = used.windows(2).map(|w| (w[1] - w[0]).abs()).filter(|&d| d > 1e-4).collect();
    steps.sort_by(f64::total_cmp);
    let med_dt = steps.get(steps.len() / 2).copied().unwrap_or(1.0);
    ([lo, hi], med_dt)
}

fn write_tlt(path: &std::path::Path, a: &Alignment) -> Result<()> {
    let mut used: Vec<f64> = a.views.iter().filter(|v| !v.excluded).map(|v| v.refined()).collect();
    used.sort_by(f64::total_cmp);
    let text: String = used.iter().map(|t| format!("{t:.4}\n")).collect();
    std::fs::write(path, text)?;
    Ok(())
}

fn main() -> Result<()> {
    let t0 = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };
    let json_a = PathBuf::from(get("--json-a").context("missing --json-a")?);
    let json_b = PathBuf::from(get("--json-b").context("missing --json-b")?);
    let roi_a = parse_roi(&get("--roi").context("missing --roi x0,y0,nx,ny,nz")?)?;
    let out_dir = PathBuf::from(get("--out-dir").context("missing --out-dir")?);
    let pad_b: usize = get("--pad-b").and_then(|s| s.parse().ok()).unwrap_or(96);
    let bin: usize = get("--bin").and_then(|s| s.parse().ok()).unwrap_or(1);
    std::fs::create_dir_all(&out_dir)?;

    let ds_a: Dataset = serde_json::from_str(&std::fs::read_to_string(&json_a)?)?;
    let ds_b: Dataset = serde_json::from_str(&std::fs::read_to_string(&json_b)?)?;
    let align_a = ds_a.alignment.as_ref().context("ds_a missing alignment")?;
    let align_b = ds_b.alignment.as_ref().context("ds_b missing alignment")?;
    let reg_coarse = ds_a.dual_registration.as_ref().context("ds_a missing bin4 dualRegistration")?;

    let img_a = pipeline::open(&ds_a.stack)?;
    let img_b = pipeline::open(&ds_b.stack)?;
    let info_a = img_a.info();
    let info_b = img_b.info();
    let px_raw = ds_a.optics.pixel_a.unwrap_or_else(|| output::pixel_a(&img_a));
    let px_out = px_raw * bin as f64;
    let (wa_full, ha_full) = (info_a.width / bin, info_a.height / bin);
    let (wb_full, hb_full) = (info_b.width / bin, info_b.height / bin);

    // Recover exact flattened z_offset and y_slope from the latest bin4 full tomograms,
    // scaling z_offset cleanly to `bin` while preserving dimensionless y_slope.
    let tomo_a = ds_a.tomograms.iter().rev().find(|t| t.kind == "full").context("ds_a missing tomogram")?;
    let tomo_b = ds_b.tomograms.iter().rev().find(|t| t.kind == "full").context("ds_b missing tomogram")?;
    let scale_a = tomo_a.bin as f64 / bin as f64;
    let scale_b = tomo_b.bin as f64 / bin as f64;
    let (z_off_a, y_slope_a) = tomo_a
        .sloped
        .map(|s| (s[0] * scale_a, s[1]))
        .unwrap_or((tomo_a.z_offset.unwrap_or(0.0) * scale_a, 0.0));
    let (z_off_b, y_slope_b) = tomo_b
        .sloped
        .map(|s| (s[0] * scale_b, s[1]))
        .unwrap_or((tomo_b.z_offset.unwrap_or(0.0) * scale_b, 0.0));

    // Map Axis A ROI corners through scaled coarse registration to determine the exact padded Axis B ROI box.
    let m4 = reg_coarse.affine_a_to_b;
    let (cxa_full, cya_full) = ((wa_full - 1) as f64 / 2.0, (ha_full - 1) as f64 / 2.0);
    let (cxb_full, cyb_full) = ((wb_full - 1) as f64 / 2.0, (hb_full - 1) as f64 / 2.0);
    let cza_roi = (roi_a.nz - 1) as f64 / 2.0;
    let mut bx_lo = f64::INFINITY;
    let mut bx_hi = f64::NEG_INFINITY;
    let mut by_lo = f64::INFINITY;
    let mut by_hi = f64::NEG_INFINITY;
    let mut bz_lo = f64::INFINITY;
    let mut bz_hi = f64::NEG_INFINITY;
    for &xa_f in &[roi_a.x0 as f64, (roi_a.x0 + roi_a.nx - 1) as f64] {
        for &ya_f in &[roi_a.y0 as f64, (roi_a.y0 + roi_a.ny - 1) as f64] {
            for &za in &[-cza_roi, cza_roi] {
                let xa = xa_f - cxa_full;
                let ya = ya_f - cya_full;
                let xb = m4[0][0] * xa + m4[0][1] * ya + m4[0][2] * za + scale_a * m4[0][3] + cxb_full;
                let yb = m4[1][0] * xa + m4[1][1] * ya + m4[1][2] * za + scale_a * m4[1][3] + cyb_full;
                let zb = m4[2][0] * xa + m4[2][1] * ya + m4[2][2] * za + scale_a * m4[2][3];
                bx_lo = bx_lo.min(xb);
                bx_hi = bx_hi.max(xb);
                by_lo = by_lo.min(yb);
                by_hi = by_hi.max(yb);
                bz_lo = bz_lo.min(zb);
                bz_hi = bz_hi.max(zb);
            }
        }
    }
    let x0_b = ((bx_lo.floor() as isize - pad_b as isize).max(0) as usize) & !15usize;
    let x1_b = ((bx_hi.ceil() as usize + pad_b + 15) & !15usize).min(wb_full);
    let y0_b = ((by_lo.floor() as isize - pad_b as isize).max(0) as usize) & !15usize;
    let y1_b = ((by_hi.ceil() as usize + pad_b + 15) & !15usize).min(hb_full);
    let nz_b_need = ((2.0 * bz_lo.abs().max(bz_hi.abs())).ceil() as usize + 32).max(roi_a.nz + 32);
    let nz_b = (nz_b_need + 15) & !15usize;
    let roi_b = RoiBox { x0: x0_b, y0: y0_b, nx: x1_b - x0_b, ny: y1_b - y0_b, nz: nz_b };

    // Exact ROI-centered initial 3x4 affine: p_b_roi = M4 * p_a_roi + (M4 * o_a + scale*t4 - o_b).
    let oa = [
        roi_a.x0 as f64 + (roi_a.nx - 1) as f64 / 2.0 - cxa_full,
        roi_a.y0 as f64 + (roi_a.ny - 1) as f64 / 2.0 - cya_full,
        0.0,
    ];
    let ob = [
        roi_b.x0 as f64 + (roi_b.nx - 1) as f64 / 2.0 - cxb_full,
        roi_b.y0 as f64 + (roi_b.ny - 1) as f64 / 2.0 - cyb_full,
        0.0,
    ];
    let init_m_roi = [
        [m4[0][0], m4[0][1], m4[0][2], m4[0][0] * oa[0] + m4[0][1] * oa[1] + scale_a * m4[0][3] - ob[0]],
        [m4[1][0], m4[1][1], m4[1][2], m4[1][0] * oa[0] + m4[1][1] * oa[1] + scale_a * m4[1][3] - ob[1]],
        [m4[2][0], m4[2][1], m4[2][2], m4[2][0] * oa[0] + m4[2][1] * oa[1] + scale_a * m4[2][3] - ob[2]],
    ];

    eprintln!(
        "=== dual_bin1_roi (bin={bin}, apix={px_out:.4} A/px) ===\n  ROI A: {:?} (z_off={z_off_a:+.3}, y_slope={y_slope_a:+.6})\n  ROI B: {:?} (z_off={z_off_b:+.3}, y_slope={y_slope_b:+.6})\n  init_m_roi shift=({:+.2}, {:+.2}, {:+.2})",
        roi_a, roi_b, init_m_roi[0][3], init_m_roi[1][3], init_m_roi[2][3]
    );

    write_tlt(&out_dir.join("tilts_a.tlt"), align_a)?;
    write_tlt(&out_dir.join("tilts_b.tlt"), align_b)?;

    let ctf_a = ds_a.ctf.as_ref().map(|c| (c, &ds_a.optics, px_raw));
    let ctf_b = ds_b.ctf.as_ref().map(|c| (c, &ds_b.optics, px_raw));

    // Step 1: Streaming ROI WBP for Axis A
    let ta = Instant::now();
    eprintln!("[1/5] Streaming WBP Axis A ROI {}x{}x{} ...", roi_a.nx, roi_a.ny, roi_a.nz);
    let (a_full, a_ev, a_od) = wbp_roi_streaming(
        &img_a,
        align_a,
        bin,
        ctf_a,
        roi_a,
        z_off_a,
        y_slope_a,
        recon::Filter::Ramp,
        &|i, n| {
            if i % 25 == 0 || i == n {
                eprintln!("  Axis A view {i}/{n} ({:.1}s)", ta.elapsed().as_secs_f64());
            }
        },
    )?;
    drop(img_a);
    let dims_a = [roi_a.nx, roi_a.ny, roi_a.nz];
    output::write_mrc(out_dir.join("a_full.mrc").to_str().unwrap(), &a_full, dims_a, px_out, false)?;
    output::write_mrc(out_dir.join("a_even.mrc").to_str().unwrap(), &a_ev, dims_a, px_out, false)?;
    output::write_mrc(out_dir.join("a_odd.mrc").to_str().unwrap(), &a_od, dims_a, px_out, false)?;
    eprintln!("  Saved Axis A ROI triplet in {:.1}s", ta.elapsed().as_secs_f64());
    // Free Axis A halves temporarily while reconstructing Axis B (reloaded right before merge plan).
    drop(a_ev);
    drop(a_od);

    // Step 2: Streaming ROI WBP for Axis B
    let tb = Instant::now();
    eprintln!("[2/5] Streaming WBP Axis B ROI {}x{}x{} ...", roi_b.nx, roi_b.ny, roi_b.nz);
    let (b_full, b_ev, b_od) = wbp_roi_streaming(
        &img_b,
        align_b,
        bin,
        ctf_b,
        roi_b,
        z_off_b,
        y_slope_b,
        recon::Filter::Ramp,
        &|i, n| {
            if i % 25 == 0 || i == n {
                eprintln!("  Axis B view {i}/{n} ({:.1}s)", tb.elapsed().as_secs_f64());
            }
        },
    )?;
    drop(img_b);
    let dims_b = [roi_b.nx, roi_b.ny, roi_b.nz];
    eprintln!("  Finished Axis B ROI triplet in {:.1}s", tb.elapsed().as_secs_f64());

    // Step 3: Native bin1 2-pass 3D patch registration + LocalWarpTps refinement
    let tr = Instant::now();
    eprintln!("[3/5] Refining native bin{bin} 3D affine + LocalWarpTps registration ...");
    let patch_xy = if bin == 1 { 128 } else { 64 };
    let patch_z = 64;
    let reg = refine_registration_from_init(&a_full, dims_a, &b_full, dims_b, init_m_roi, patch_xy, patch_z, 20, 14, 8.0)?;
    std::fs::write(out_dir.join("dual_bin1_registration.json"), serde_json::to_string_pretty(&reg)?)?;
    eprintln!(
        "  Refined registration in {:.1}s: rms={:.3}px ({:.2} A), ncc={:.3}, inliers={}, tps={}",
        tr.elapsed().as_secs_f64(),
        reg.rms_voxels,
        reg.rms_voxels * px_out,
        reg.ncc,
        reg.inliers,
        reg.local_warp.is_some()
    );

    // Step 4: Pure geometric cubic B-spline warp of B (full, even, odd) + ONE shared DC offset
    let tw = Instant::now();
    eprintln!("[4/5] Warping Axis B triplet onto Axis A bin{bin} ROI grid ...");
    let (mut vb_reg, mask_b) = warp_b_to_a_geom(dims_a, &b_full, dims_b, &reg);
    drop(b_full);
    let dc_offset = overlap_mean_offset(&a_full, &vb_reg, &mask_b, dims_a);
    apply_mean_offset(&mut vb_reg, &mask_b, dc_offset);
    let (mut vb_ev_reg, _) = warp_b_to_a_geom(dims_a, &b_ev, dims_b, &reg);
    drop(b_ev);
    apply_mean_offset(&mut vb_ev_reg, &mask_b, dc_offset);
    let (mut vb_od_reg, _) = warp_b_to_a_geom(dims_a, &b_od, dims_b, &reg);
    drop(b_od);
    apply_mean_offset(&mut vb_od_reg, &mask_b, dc_offset);
    eprintln!("  Warped Axis B triplet in {:.1}s (dc_offset={dc_offset:+.5})", tw.elapsed().as_secs_f64());

    // Reload Axis A halves from disk for frozen linear DualMergePlan v4.1 calibration
    let load_f32 = |p: &std::path::Path| -> Result<Vec<f32>> {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(p)?;
        let mut hdr = [0u8; 1024];
        f.read_exact(&mut hdr)?;
        let nx = i32::from_le_bytes(hdr[0..4].try_into()?) as usize;
        let ny = i32::from_le_bytes(hdr[4..8].try_into()?) as usize;
        let nz = i32::from_le_bytes(hdr[8..12].try_into()?) as usize;
        let nsymbt = i32::from_le_bytes(hdr[92..96].try_into()?) as u64;
        f.seek(SeekFrom::Start(1024 + nsymbt))?;
        let n = nx * ny * nz;
        let mut bytes = vec![0u8; n * 4];
        f.read_exact(&mut bytes)?;
        let out: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok(out)
    };
    let a_ev = load_f32(&out_dir.join("a_even.mrc"))?;
    let a_od = load_f32(&out_dir.join("a_odd.mrc"))?;

    // Step 5: Frozen linear DualMergePlan v4.1 calibration + exact linear fusion of (full, even, odd)
    let tm = Instant::now();
    eprintln!("[5/5] Building & applying DualMergePlan v4.1 at bin{bin} ...");
    let (range_a, dt_a) = range_and_step(align_a);
    let (range_b, dt_b) = range_and_step(align_b);
    let plan = DualMergePlan::build(
        &a_full,
        &vb_reg,
        &mask_b,
        dims_a,
        range_a,
        range_b,
        reg.affine_a_to_b,
        reg.azimuth_deg,
        dt_a,
        dt_b,
        Some((&a_ev, &a_od, &vb_ev_reg, &vb_od_reg)),
    );
    let dual_full = plan.apply(&a_full, &vb_reg, &mask_b, dims_a);
    drop(a_full);
    drop(vb_reg);
    let dual_ev = plan.apply(&a_ev, &vb_ev_reg, &mask_b, dims_a);
    drop(a_ev);
    drop(vb_ev_reg);
    let dual_od = plan.apply(&a_od, &vb_od_reg, &mask_b, dims_a);
    drop(a_od);
    drop(vb_od_reg);
    drop(mask_b);

    // Check T4 linearity
    let mut diff_sq = 0.0f64;
    let mut full_sq = 0.0f64;
    for i in (0..dual_full.len()).step_by(4) {
        let f = dual_full[i] as f64;
        let m = 0.5 * (dual_ev[i] as f64 + dual_od[i] as f64);
        diff_sq += (f - m) * (f - m);
        full_sq += f * f;
    }
    let t4_rel = (diff_sq / full_sq.max(1e-12)).sqrt();
    eprintln!(
        "  DualMergePlan v4.1 finished in {:.1}s: nu_eff_B/A={:.3}, T4_rel_err={t4_rel:.4}",
        tm.elapsed().as_secs_f64(),
        plan.noise_var_ratio_b_over_a
    );

    output::write_mrc(out_dir.join("dual_full.mrc").to_str().unwrap(), &dual_full, dims_a, px_out, false)?;
    output::write_mrc(out_dir.join("dual_even.mrc").to_str().unwrap(), &dual_ev, dims_a, px_out, false)?;
    output::write_mrc(out_dir.join("dual_odd.mrc").to_str().unwrap(), &dual_od, dims_a, px_out, false)?;

    let summary = serde_json::json!({
        "bin": bin,
        "pixel_a": px_out,
        "roi_a": roi_a,
        "roi_b": roi_b,
        "range_a": range_a,
        "range_b": range_b,
        "azimuth_deg": reg.azimuth_deg,
        "rms_voxels": reg.rms_voxels,
        "rms_angstrom": reg.rms_voxels * px_out,
        "ncc": reg.ncc,
        "inliers": reg.inliers,
        "tps": reg.local_warp.is_some(),
        "nu_eff_b_over_a": plan.noise_var_ratio_b_over_a,
        "scale_b_radial": plan.scale_b_radial,
        "coh_ov_radial": plan.coh_ov_radial,
        "t4_rel_err": t4_rel,
        "total_s": t0.elapsed().as_secs_f64(),
    });
    std::fs::write(out_dir.join("dual_bin1_summary.json"), serde_json::to_string_pretty(&summary)?)?;
    eprintln!("DONE in {:.1}s -> {}", t0.elapsed().as_secs_f64(), out_dir.display());
    Ok(())
}
