//! Streaming Z-slab double-precision 3D Gaussian-weighted local half-map normalized
//! cross-correlation (`tmv ncc`).
//!
//! Computes at each valid voxel:
//!   r = (<E·O> - <E><O>) / sqrt((<E²> - <E>²)(<O²> - <O>²))
//! where `<X> = G_σ*(M·X) / (G_σ*M)` over the common finite-pair mask `M` with per-axis
//! physical Gaussian widths `σ_i = FWHM / (2 * sqrt(2 ln 2)) / apix_i`.
//!
//! Invalid / near-zero-variance regions are explicitly written as `f32::NAN` so the 3D
//! renderer maps them to `otherRgb` (no-data) instead of misrepresenting them as zero correlation.

use std::path::Path;

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde::Serialize;

use super::scale_space::gauss_kernel;

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NccReport {
    pub command: String,
    pub even: String,
    pub odd: String,
    pub out: String,
    pub dims: [usize; 3],
    pub apix_a: [f32; 3],
    pub window_fwhm_a: f32,
    pub sigma_vox: [f32; 3],
    pub valid_voxels: usize,
    pub total_voxels: usize,
    pub valid_fraction: f32,
    pub mean_ncc: f32,
    pub median_ncc: f32,
    pub p90_ncc: f32,
    pub p99_ncc: f32,
    pub seconds: f64,
    pub note: String,
}

/// 2D separable Gaussian filter on a single XY slice (`nx * ny`, f64 precision).
fn blur_xy_f64(src: &[f64], nx: usize, ny: usize, kx: &[f64], ky: &[f64]) -> Vec<f64> {
    let rx = (kx.len() / 2) as isize;
    let ry = (ky.len() / 2) as isize;
    let clamp = |i: isize, n: usize| i.clamp(0, n as isize - 1) as usize;
    let mut tmp = vec![0.0f64; nx * ny];
    if kx.len() == 1 {
        tmp.copy_from_slice(src);
    } else {
        for y in 0..ny {
            let row = &src[y * nx..(y + 1) * nx];
            let out = &mut tmp[y * nx..(y + 1) * nx];
            for x in 0..nx {
                let mut s = 0.0f64;
                for (j, &w) in kx.iter().enumerate() {
                    s += w * row[clamp(x as isize + j as isize - rx, nx)];
                }
                out[x] = s;
            }
        }
    }
    if ky.len() == 1 {
        return tmp;
    }
    let mut out = vec![0.0f64; nx * ny];
    for y in 0..ny {
        let dst = &mut out[y * nx..(y + 1) * nx];
        for (j, &w) in ky.iter().enumerate() {
            let sy = clamp(y as isize + j as isize - ry, ny);
            let srow = &tmp[sy * nx..(sy + 1) * nx];
            for x in 0..nx {
                dst[x] += w * srow[x];
            }
        }
    }
    out
}

/// Computes streaming Z-slab local half-map NCC on co-registered volumes `even` & `odd`.
/// Peak working memory is bounded to `O(nx * ny * (slab_z + 2 * halo_z))` rather than 6 full volumes!
pub fn compute_local_ncc(
    even: &[f32],
    odd: &[f32],
    dims: [usize; 3],
    apix_a: [f32; 3],
    window_fwhm_a: f32,
) -> Result<(Vec<f32>, [f32; 3])> {
    let [nx, ny, nz] = dims;
    let total = nx * ny * nz;
    if even.len() != total || odd.len() != total {
        bail!("NCC input volume length mismatch: expected {total}");
    }
    let sigma_a = (window_fwhm_a.max(1.0) as f64) / (2.0 * (2.0f64 * std::f64::consts::LN_2).sqrt());
    let sx = (sigma_a / apix_a[0].max(0.1) as f64).max(0.5);
    let sy = (sigma_a / apix_a[1].max(0.1) as f64).max(0.5);
    let sz = (sigma_a / apix_a[2].max(0.1) as f64).max(0.5);

    let kx: Vec<f64> = gauss_kernel(sx).into_iter().map(|x| x as f64).collect();
    let ky: Vec<f64> = gauss_kernel(sy).into_iter().map(|x| x as f64).collect();
    let kz: Vec<f64> = gauss_kernel(sz).into_iter().map(|x| x as f64).collect();
    let rz = (kz.len() / 2) as isize;

    let plane = nx * ny;
    let slab_z = (32_000_000 / (plane * 6 * 8).max(1)).clamp(4, 32);
    let mut out = vec![f32::NAN; total];
    let clamp_z = |z: isize| z.clamp(0, nz as isize - 1) as usize;

    let mut z_start = 0usize;
    while z_start < nz {
        let z_end = (z_start + slab_z).min(nz);
        let h0 = z_start.saturating_sub(rz as usize);
        let h1 = (z_end + rz as usize).min(nz);
        let hn = h1 - h0;

        // Compute XY-blurred moments for each slice in [h0..h1) in parallel (6 f64 slices per Z)
        let xy_slices: Vec<[Vec<f64>; 6]> = (h0..h1)
            .into_par_iter()
            .map(|z| {
                let off = z * plane;
                let mut m = vec![0.0f64; plane];
                let mut e1 = vec![0.0f64; plane];
                let mut o1 = vec![0.0f64; plane];
                let mut e2 = vec![0.0f64; plane];
                let mut o2 = vec![0.0f64; plane];
                let mut eo = vec![0.0f64; plane];
                for i in 0..plane {
                    let ev = even[off + i];
                    let ov = odd[off + i];
                    if ev.is_finite() && ov.is_finite() {
                        let ed = ev as f64;
                        let od = ov as f64;
                        m[i] = 1.0;
                        e1[i] = ed;
                        o1[i] = od;
                        e2[i] = ed * ed;
                        o2[i] = od * od;
                        eo[i] = ed * od;
                    }
                }
                [
                    blur_xy_f64(&m, nx, ny, &kx, &ky),
                    blur_xy_f64(&e1, nx, ny, &kx, &ky),
                    blur_xy_f64(&o1, nx, ny, &kx, &ky),
                    blur_xy_f64(&e2, nx, ny, &kx, &ky),
                    blur_xy_f64(&o2, nx, ny, &kx, &ky),
                    blur_xy_f64(&eo, nx, ny, &kx, &ky),
                ]
            })
            .collect();

        // Convolve along Z for slices [z_start..z_end) and compute NCC
        let slab_out: Vec<Vec<f32>> = (z_start..z_end)
            .into_par_iter()
            .map(|z| {
                let mut row_out = vec![f32::NAN; plane];
                for i in 0..plane {
                    let (mut wm, mut we, mut wo, mut we2, mut wo2, mut weo) =
                        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
                    for (j, &w) in kz.iter().enumerate() {
                        let zz = clamp_z(z as isize + j as isize - rz);
                        let sl = &xy_slices[(zz - h0).min(hn - 1)];
                        wm += w * sl[0][i];
                        we += w * sl[1][i];
                        wo += w * sl[2][i];
                        we2 += w * sl[3][i];
                        wo2 += w * sl[4][i];
                        weo += w * sl[5][i];
                    }
                    if wm < 0.5 {
                        continue;
                    }
                    let inv = 1.0 / wm;
                    let me = we * inv;
                    let mo = wo * inv;
                    let ve = (we2 * inv - me * me).max(0.0);
                    let vo = (wo2 * inv - mo * mo).max(0.0);
                    let denom = (ve * vo).sqrt();
                    if denom < 1e-10 {
                        continue;
                    }
                    let r = ((weo * inv - me * mo) / denom).clamp(-1.0, 1.0);
                    row_out[i] = r as f32;
                }
                row_out
            })
            .collect();

        for (k, slice_res) in slab_out.into_iter().enumerate() {
            let off = (z_start + k) * plane;
            out[off..off + plane].copy_from_slice(&slice_res);
        }
        z_start = z_end;
    }

    Ok((out, [sx as f32, sy as f32, sz as f32]))
}

/// File-to-file `tmv ncc <even.mrc> <odd.mrc>` implementation with grid registration checks.
pub fn run_ncc_files(
    even_path: &str,
    odd_path: &str,
    out_path: &str,
    window_fwhm_a: Option<f32>,
    apix_override: Option<f32>,
) -> Result<NccReport> {
    let t0 = std::time::Instant::now();
    let (ev, dims_e, px_e) = crate::tomo::pipeline::load(even_path)
        .with_context(|| format!("failed to load even half `{even_path}`"))?;
    let (od, dims_o, px_o) = crate::tomo::pipeline::load(odd_path)
        .with_context(|| format!("failed to load odd half `{odd_path}`"))?;
    if dims_e != dims_o {
        bail!("even/odd dimensions mismatch: {dims_e:?} vs {dims_o:?}");
    }
    let px = apix_override.map(|p| p as f64).unwrap_or(px_e);
    if apix_override.is_none() && (px_e - px_o).abs() > 0.05 * px_e.max(1.0) {
        bail!("even/odd pixel sizes disagree: {px_e:.4} Å vs {px_o:.4} Å");
    }
    let org_e = crate::formats::mrc::read_mrc_origin(Path::new(even_path));
    let org_o = crate::formats::mrc::read_mrc_origin(Path::new(odd_path));
    if (0..3).any(|k| (org_e[k] - org_o[k]).abs() > 0.5 * px as f32) {
        bail!("even/odd MRC origins disagree: {org_e:?} Å vs {org_o:?} Å");
    }

    let apix_a = [px as f32; 3];
    let fwhm = window_fwhm_a.unwrap_or_else(|| (px as f32 * 16.0).clamp(40.0, 180.0));
    let (ncc, sigma_vox) = compute_local_ncc(&ev, &od, dims_e, apix_a, fwhm)?;

    if let Some(parent) = Path::new(out_path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    crate::tomo::output::write_mrc(out_path, &ncc, dims_e, px, false)?;

    // Compute valid statistics
    let mut vals: Vec<f32> = ncc.iter().copied().filter(|x| x.is_finite()).collect();
    let valid_voxels = vals.len();
    let total_voxels = ncc.len();
    let (mean_ncc, median_ncc, p90_ncc, p99_ncc) = if vals.is_empty() {
        (0.0, 0.0, 0.0, 0.0)
    } else {
        let mean = vals.iter().map(|&x| x as f64).sum::<f64>() / vals.len() as f64;
        vals.sort_by(f32::total_cmp);
        let q = |f: f64| vals[((vals.len() - 1) as f64 * f).round() as usize];
        (mean as f32, q(0.5), q(0.90), q(0.99))
    };

    let rep = NccReport {
        command: "ncc".into(),
        even: even_path.into(),
        odd: odd_path.into(),
        out: out_path.into(),
        dims: dims_e,
        apix_a,
        window_fwhm_a: fwhm,
        sigma_vox,
        valid_voxels,
        total_voxels,
        valid_fraction: valid_voxels as f32 / total_voxels.max(1) as f32,
        mean_ncc,
        median_ncc,
        p90_ncc,
        p99_ncc,
        seconds: t0.elapsed().as_secs_f64(),
        note: "Local half-map NCC measures spatial consistency between the two supplied halves at the declared Gaussian FWHM; it is NOT local resolution.".into(),
    };
    let json_path = format!("{out_path}.ncc.json");
    let _ = std::fs::write(&json_path, serde_json::to_vec_pretty(&rep)?);
    Ok(rep)
}
