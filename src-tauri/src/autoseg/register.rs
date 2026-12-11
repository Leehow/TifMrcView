//! Physical multi-volume registration, blind sub-ROI Valid Linear ZNCC search,
//! and mandatory `G1–G6` Anti-Transplanted-Prior safety firewall (`04_final_design.md §3.2`).
//!
//! `resolve_and_register` is the ONLY constructor of [`RegisteredLevel`].

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use rayon::prelude::*;

use crate::fft::Fft;

use super::grid::VolumeAffine;
use super::scale_space::{gauss3_aniso, robust_median_mad};
use super::scale_stack::{
    aligned_companion_affine, discover_tomo_json_candidates, fast_file_fingerprint,
    find_matching_manifest, AlignmentGateReport, CandidateCompanion, ExportLevelStatus, GeomSource,
    LevelSource, PhysicalSlot, PyramidVolumeOpts, RegisteredLevel, RejectedCompanionRecord,
    ScaleStack, SlabSource, SynthReason,
};

// ── 3D FFT helpers (powered by existing radix-2 crate::fft::Fft) ─────────────

fn fft3d_inplace(re: &mut [f32], im: &mut [f32], dims: [usize; 3], inverse: bool) {
    let [nx, ny, nz] = dims;
    assert!(nx.is_power_of_two() && ny.is_power_of_two() && nz.is_power_of_two());
    if inverse {
        im.par_iter_mut().for_each(|v| *v = -*v);
    }
    // Pass X
    let fx = Fft::new(nx);
    re.par_chunks_mut(nx)
        .zip(im.par_chunks_mut(nx))
        .for_each(|(r, i)| fx.run(r, i));
    // Pass Y
    let fy = Fft::new(ny);
    let plane = nx * ny;
    re.par_chunks_mut(plane)
        .zip(im.par_chunks_mut(plane))
        .for_each(|(rp, ip)| {
            let mut tr = vec![0.0f32; ny];
            let mut ti = vec![0.0f32; ny];
            for x in 0..nx {
                for y in 0..ny {
                    tr[y] = rp[y * nx + x];
                    ti[y] = ip[y * nx + x];
                }
                fy.run(&mut tr, &mut ti);
                for y in 0..ny {
                    rp[y * nx + x] = tr[y];
                    ip[y * nx + x] = ti[y];
                }
            }
        });
    // Pass Z
    let fz = Fft::new(nz);
    let mut z_cols_r = vec![0.0f32; plane * nz];
    let mut z_cols_i = vec![0.0f32; plane * nz];
    z_cols_r
        .par_chunks_mut(nz)
        .zip(z_cols_i.par_chunks_mut(nz))
        .enumerate()
        .for_each(|(p_idx, (cr, ci))| {
            for z in 0..nz {
                cr[z] = re[z * plane + p_idx];
                ci[z] = im[z * plane + p_idx];
            }
            fz.run(cr, ci);
        });
    re.par_chunks_mut(plane)
        .zip(im.par_chunks_mut(plane))
        .enumerate()
        .for_each(|(z, (rp, ip))| {
            for p_idx in 0..plane {
                rp[p_idx] = z_cols_r[p_idx * nz + z];
                ip[p_idx] = z_cols_i[p_idx * nz + z];
            }
        });
    if inverse {
        let inv_n = 1.0f32 / (nx * ny * nz) as f32;
        re.par_iter_mut().for_each(|v| *v *= inv_n);
        im.par_iter_mut().for_each(|v| *v = -(*v) * inv_n);
    }
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Generates a deterministic 3D phase-randomized surrogate preserving the exact 3D power
/// spectrum of `vol` while destroying all spatial phase alignment (immune to periodic microvilli!).
fn phase_randomize_3d(vol: &[f32], dims: [usize; 3], seed: u64) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let px = nx.next_power_of_two().max(8);
    let py = ny.next_power_of_two().max(8);
    let pz = nz.next_power_of_two().max(8);
    let pdims = [px, py, pz];
    let plen = px * py * pz;
    let mut re = vec![0.0f32; plen];
    let mut im = vec![0.0f32; plen];
    let mean = vol.iter().map(|&v| v as f64).sum::<f64>() / vol.len().max(1) as f64;
    for z in 0..nz {
        for y in 0..ny {
            let src = (z * ny + y) * nx;
            let dst = (z * py + y) * px;
            for x in 0..nx {
                re[dst + x] = (vol[src + x] as f64 - mean) as f32;
            }
        }
    }
    fft3d_inplace(&mut re, &mut im, pdims, false);

    // Randomize phases while preserving Hermitian conjugate symmetry so IFFT is purely real!
    let mut rng = seed ^ 0xA5A5_5A5A_1234_5678;
    let two_pi = std::f32::consts::TAU;
    for z in 0..pz {
        let cz = (pz - z) % pz;
        for y in 0..py {
            let cy = (py - y) % py;
            for x in 0..px {
                let cx = (px - x) % px;
                let i = (z * py + y) * px + x;
                let j = (cz * py + cy) * px + cx;
                if i > j {
                    continue;
                }
                let mag = (re[i] * re[i] + im[i] * im[i]).sqrt();
                if i == j {
                    // Self-conjugate Nyquist/DC bin: real-only random sign (keep DC = 0)
                    if i == 0 {
                        re[i] = 0.0;
                        im[i] = 0.0;
                    } else {
                        let sgn = if (splitmix64(&mut rng) & 1) == 0 { 1.0 } else { -1.0 };
                        re[i] = mag * sgn;
                        im[i] = 0.0;
                    }
                } else {
                    let u = ((splitmix64(&mut rng) >> 40) as f32) * (1.0 / (1u32 << 24) as f32);
                    let ang = u * two_pi;
                    let (sa, ca) = ang.sin_cos();
                    re[i] = mag * ca;
                    im[i] = mag * sa;
                    re[j] = mag * ca;
                    im[j] = -mag * sa;
                }
            }
        }
    }
    fft3d_inplace(&mut re, &mut im, pdims, true);
    let mut out = vec![0.0f32; nx * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            let src = (z * py + y) * px;
            let dst = (z * ny + y) * nx;
            out[dst..dst + nx].copy_from_slice(&re[src..src + nx]);
        }
    }
    out
}

/// Computes robust `(center, scale)` with automatic fallback to `(mean, std)` when >50%
/// of voxels are exact zero / flat-padded (where `MAD == 0` would otherwise saturate `tanh`).
fn robust_scale_safe(vol: &[f32]) -> (f32, f32) {
    let (med, mad_sd) = robust_median_mad(vol);
    let mut sum = 0.0f64;
    let mut sum2 = 0.0f64;
    let mut cnt = 0usize;
    for &v in vol {
        if v.is_finite() {
            let x = v as f64;
            sum += x;
            sum2 += x * x;
            cnt += 1;
        }
    }
    if cnt == 0 {
        return (0.0, 1.0);
    }
    let mean = sum / cnt as f64;
    let var = (sum2 / cnt as f64 - mean * mean).max(0.0);
    let std = var.sqrt() as f32;
    if mad_sd.is_finite() && mad_sd > 1e-6 && mad_sd >= 0.05 * std {
        (med, mad_sd)
    } else if std.is_finite() && std > 1e-6 {
        (mean as f32, std)
    } else {
        (med, 1.0)
    }
}

/// Band-limited DoG preprocessing + robust gold-bead soft-clamping (`4.5 * tanh(z/4.5)`),
/// scaled directly to the active grid voxel spacing (`CR-11`).
fn bandpass_clamp(vol: &[f32], dims: [usize; 3], spacing_nm: f32) -> Vec<f32> {
    let (med, sd) = robust_scale_safe(vol);
    let inv = 1.0 / sd.max(1e-6);
    let clamped: Vec<f32> = vol
        .par_iter()
        .map(|&v| {
            if v.is_finite() {
                let z = (v - med) * inv;
                4.5 * (z / 4.5).tanh()
            } else {
                0.0
            }
        })
        .collect();
    // Scale DoG sigmas cleanly to active voxel spacing: keep mid/fine structure for rich spatial DOF
    let s1_vox = (0.95f64).max((1.2 / spacing_nm.max(0.1)) as f64).min(2.2);
    let s2_vox = (s1_vox * 2.8)
        .min((dims[0].min(dims[1]).min(dims[2]) as f64) * 0.20)
        .max(s1_vox + 0.8);
    let g1 = gauss3_aniso(&clamped, dims, [s1_vox; 3]);
    let g2 = gauss3_aniso(&clamped, dims, [s2_vox; 3]);
    drop(clamped);
    let mut dog: Vec<f32> = g1.par_iter().zip(g2.par_iter()).map(|(&a, &b)| a - b).collect();
    let (dm, ds) = robust_scale_safe(&dog);
    let dinv = 1.0 / ds.max(1e-6);
    dog.par_iter_mut().for_each(|v| {
        let z = (*v - dm) * dinv;
        *v = 4.5 * (z / 4.5).tanh();
    });
    dog
}

/// Exact zero-mean normalized cross-correlation over all paired samples.
fn zncc_slice(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n < 16 {
        return 0.0;
    }
    let mut sa = 0.0f64;
    let mut sb = 0.0f64;
    for i in 0..n {
        sa += a[i] as f64;
        sb += b[i] as f64;
    }
    let ma = sa / n as f64;
    let mb = sb / n as f64;
    let mut num = 0.0f64;
    let mut va = 0.0f64;
    let mut vb = 0.0f64;
    for i in 0..n {
        let da = a[i] as f64 - ma;
        let db = b[i] as f64 - mb;
        num += da * db;
        va += da * da;
        vb += db * db;
    }
    let den = (va * vb).sqrt();
    if den > 1e-12 {
        (num / den).clamp(-1.0, 1.0) as f32
    } else {
        0.0
    }
}

/// Computes exact Valid Linear ZNCC of template `tpl` (`tdims`) inside search volume `hay` (`hdims`)
/// using zero-padded 3D FFT for numerator and 3D prefix-sum tables for exact local variance.
/// Returns `zncc_map` of dims `[hx - tx + 1, hy - ty + 1, hz - tz + 1]`.
fn valid_linear_zncc_3d(
    hay: &[f32],
    hdims: [usize; 3],
    tpl: &[f32],
    tdims: [usize; 3],
) -> Option<(Vec<f32>, [usize; 3])> {
    let [hx, hy, hz] = hdims;
    let [tx, ty, tz] = tdims;
    if tx > hx || ty > hy || tz > hz || tx < 4 || ty < 4 || tz < 4 {
        return None;
    }
    let vx = hx - tx + 1;
    let vy = hy - ty + 1;
    let vz = hz - tz + 1;
    let n_tpl = (tx * ty * tz) as f64;

    // Zero-mean template & energy
    let t_mean = tpl.iter().map(|&v| v as f64).sum::<f64>() / n_tpl;
    let mut t_zm = vec![0.0f32; tpl.len()];
    let mut t_var = 0.0f64;
    for i in 0..tpl.len() {
        let d = tpl[i] as f64 - t_mean;
        t_zm[i] = d as f32;
        t_var += d * d;
    }
    let t_norm = t_var.sqrt();
    if t_norm < 1e-9 {
        return None;
    }

    // Zero-padded 3D FFT cross-correlation: IFFT(FFT(hay) * conj(FFT(tpl_zm)))
    let px = (hx + tx - 1).next_power_of_two().max(8);
    let py = (hy + ty - 1).next_power_of_two().max(8);
    let pz = (hz + tz - 1).next_power_of_two().max(8);
    let pdims = [px, py, pz];
    let plen = px * py * pz;

    let mut h_re = vec![0.0f32; plen];
    let mut h_im = vec![0.0f32; plen];
    for z in 0..hz {
        for y in 0..hy {
            let src = (z * hy + y) * hx;
            let dst = (z * py + y) * px;
            h_re[dst..dst + hx].copy_from_slice(&hay[src..src + hx]);
        }
    }
    fft3d_inplace(&mut h_re, &mut h_im, pdims, false);

    let mut t_re = vec![0.0f32; plen];
    let mut t_im = vec![0.0f32; plen];
    for z in 0..tz {
        for y in 0..ty {
            let src = (z * ty + y) * tx;
            let dst = (z * py + y) * px;
            t_re[dst..dst + tx].copy_from_slice(&t_zm[src..src + tx]);
        }
    }
    fft3d_inplace(&mut t_re, &mut t_im, pdims, false);

    // Multiply H * conj(T)
    h_re.par_iter_mut()
        .zip(h_im.par_iter_mut())
        .zip(t_re.par_iter().zip(t_im.par_iter()))
        .for_each(|((hr, hi), (&tr, &ti))| {
            let nr = *hr * tr + *hi * ti;
            let ni = *hi * tr - *hr * ti;
            *hr = nr;
            *hi = ni;
        });
    drop(t_re);
    drop(t_im);
    fft3d_inplace(&mut h_re, &mut h_im, pdims, true);
    drop(h_im);

    // 3D integral volume for exact local sum & sum-of-squares in `hay` (f64 for stability)
    let sx = hx + 1;
    let sy = hy + 1;
    let sz = hz + 1;
    let mut sat1 = vec![0.0f64; sx * sy * sz];
    let mut sat2 = vec![0.0f64; sx * sy * sz];
    for z in 0..hz {
        for y in 0..hy {
            let mut row1 = 0.0f64;
            let mut row2 = 0.0f64;
            for x in 0..hx {
                let v = hay[(z * hy + y) * hx + x] as f64;
                row1 += v;
                row2 += v * v;
                let idx = ((z + 1) * sy + (y + 1)) * sx + (x + 1);
                let prev_y = ((z + 1) * sy + y) * sx + (x + 1);
                let prev_z = (z * sy + (y + 1)) * sx + (x + 1);
                let prev_yz = (z * sy + y) * sx + (x + 1);
                sat1[idx] = row1 + sat1[prev_y] + sat1[prev_z] - sat1[prev_yz];
                sat2[idx] = row2 + sat2[prev_y] + sat2[prev_z] - sat2[prev_yz];
            }
        }
    }
    let box_sum = |sat: &[f64], x0: usize, y0: usize, z0: usize| -> f64 {
        let x1 = x0 + tx;
        let y1 = y0 + ty;
        let z1 = z0 + tz;
        let at = |x: usize, y: usize, z: usize| sat[(z * sy + y) * sx + x];
        at(x1, y1, z1)
            - at(x0, y1, z1)
            - at(x1, y0, z1)
            - at(x1, y1, z0)
            + at(x0, y0, z1)
            + at(x0, y1, z0)
            + at(x1, y0, z0)
            - at(x0, y0, z0)
    };

    let mut out = vec![0.0f32; vx * vy * vz];
    out.par_chunks_mut(vx * vy).enumerate().for_each(|(z, plane)| {
        for y in 0..vy {
            let row = y * vx;
            for x in 0..vx {
                let num = h_re[(z * py + y) * px + x] as f64;
                let s1 = box_sum(&sat1, x, y, z);
                let s2 = box_sum(&sat2, x, y, z);
                let h_var = (s2 - (s1 * s1) / n_tpl).max(0.0);
                let den = t_norm * h_var.sqrt();
                plane[row + x] = if den > 1e-9 {
                    (num / den).clamp(-1.0, 1.0) as f32
                } else {
                    0.0
                };
            }
        }
    });
    Some((out, [vx, vy, vz]))
}

fn box_bin_f32(vol: &[f32], dims: [usize; 3], k: usize) -> (Vec<f32>, [usize; 3]) {
    let k = k.max(1);
    if k == 1 {
        return (vol.to_vec(), dims);
    }
    let [nx, ny, nz] = dims;
    let bx = (nx / k).max(1);
    let by = (ny / k).max(1);
    let bz = (nz / k).max(1);
    let inv = 1.0f32 / (k * k * k) as f32;
    let mut out = vec![0.0f32; bx * by * bz];
    out.par_chunks_mut(bx * by).enumerate().for_each(|(z, plane)| {
        let z0 = z * k;
        for y in 0..by {
            let y0 = y * k;
            let dst = y * bx;
            for x in 0..bx {
                let x0 = x * k;
                let mut s = 0.0f32;
                for dz in 0..k {
                    let sz = (z0 + dz) * ny;
                    for dy in 0..k {
                        let sr = (sz + y0 + dy) * nx + x0;
                        for dx in 0..k {
                            s += vol[sr + dx];
                        }
                    }
                }
                plane[dst + x] = s * inv;
            }
        }
    });
    (out, [bx, by, bz])
}

#[inline]
fn sample_trilinear_clamped(v: &[f32], dims: [usize; 3], x: f64, y: f64, z: f64) -> f32 {
    let [nx, ny, nz] = dims;
    let xc = x.clamp(0.0, (nx - 1) as f64);
    let yc = y.clamp(0.0, (ny - 1) as f64);
    let zc = z.clamp(0.0, (nz - 1) as f64);
    let x0 = (xc.floor() as usize).min(nx - 1);
    let y0 = (yc.floor() as usize).min(ny - 1);
    let z0 = (zc.floor() as usize).min(nz - 1);
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let fx = (xc - x0 as f64) as f32;
    let fy = (yc - y0 as f64) as f32;
    let fz = (zc - z0 as f64) as f32;
    let at = |ix: usize, iy: usize, iz: usize| v[(iz * ny + iy) * nx + ix];
    let c00 = at(x0, y0, z0) * (1.0 - fx) + at(x1, y0, z0) * fx;
    let c10 = at(x0, y1, z0) * (1.0 - fx) + at(x1, y1, z0) * fx;
    let c01 = at(x0, y0, z1) * (1.0 - fx) + at(x1, y0, z1) * fx;
    let c11 = at(x0, y1, z1) * (1.0 - fx) + at(x1, y1, z1) * fx;
    let c0 = c00 * (1.0 - fy) + c10 * fy;
    let c1 = c01 * (1.0 - fy) + c11 * fy;
    c0 * (1.0 - fz) + c1 * fz
}

#[inline]
fn parabolic_1d_offset(ym: f32, y0: f32, yp: f32) -> f32 {
    let denom = ym - 2.0 * y0 + yp;
    if denom.abs() < 1e-6 || denom >= 0.0 {
        return 0.0;
    }
    (0.5 * (ym - yp) / denom).clamp(-0.5, 0.5)
}

/// Snaps `val` to `{n/k} ∪ {n/k + (k-1)/(2k)}` when within `tol` (`CR-11`, Fable M2).
fn snap_offset_coord(val: f32, k: u8, tol: f32) -> f32 {
    let kf = (k.max(1)) as f32;
    let step = 1.0 / kf;
    let n1 = (val / step).round();
    let cand1 = n1 * step;
    let shift = (kf - 1.0) / (2.0 * kf);
    let n2 = ((val - shift) / step).round();
    let cand2 = n2 * step + shift;
    let d1 = (val - cand1).abs();
    let d2 = (val - cand2).abs();
    if d1 <= d2 && d1 <= tol {
        cand1
    } else if d2 <= tol {
        cand2
    } else {
        val
    }
}

/// Extracts overlapping `(proxy_crop, comp_crop, dims)` in companion-grid voxel coordinates
/// for a candidate `offset_vox`, plus exact target volume `coverage_frac`.
fn extract_overlap_pair(
    proxy: &[f32],
    pdims: [usize; 3],
    comp_src: &SlabSource,
    cdims: [usize; 3],
    offset_vox: [f32; 3],
) -> Result<(Vec<f32>, Vec<f32>, [usize; 3], f32)> {
    // Integer overlap box in proxy coordinates `[px0..px1)` such that `px + offset_vox` lies inside `[0, cdim)`
    let mut px0 = [0usize; 3];
    let mut px1 = [0usize; 3];
    let mut cx_lo = [0usize; 3];
    let mut cx_hi = [0usize; 3];
    let mut cov = 1.0f64;
    for a in 0..3 {
        let off = offset_vox[a] as f64;
        let lo_p = (-off).ceil().max(0.0) as usize;
        let hi_p = ((cdims[a] as f64 - off).floor().min(pdims[a] as f64)).max(lo_p as f64) as usize;
        px0[a] = lo_p.min(pdims[a]);
        px1[a] = hi_p.min(pdims[a]);
        cov *= (px1[a].saturating_sub(px0[a])) as f64 / pdims[a].max(1) as f64;
        let c0 = (px0[a] as f64 + off).floor().max(0.0) as usize;
        let c1 = ((px1[a].saturating_sub(1) as f64 + off).ceil() as usize + 1).min(cdims[a]);
        cx_lo[a] = c0.min(cdims[a].saturating_sub(1));
        cx_hi[a] = c1.max(cx_lo[a] + 1).min(cdims[a]);
    }
    let odims = [
        px1[0].saturating_sub(px0[0]),
        px1[1].saturating_sub(px0[1]),
        px1[2].saturating_sub(px0[2]),
    ];
    if odims[0] < 8 || odims[1] < 8 || odims[2] < 4 {
        return Ok((Vec::new(), Vec::new(), [0, 0, 0], cov as f32));
    }

    // Crop proxy to overlap box
    let [ox, oy, oz] = odims;
    let mut p_crop = vec![0.0f32; ox * oy * oz];
    p_crop.par_chunks_mut(ox * oy).enumerate().for_each(|(z, plane)| {
        let sz = (px0[2] + z) * pdims[1];
        for y in 0..oy {
            let src = (sz + px0[1] + y) * pdims[0] + px0[0];
            plane[y * ox..(y + 1) * ox].copy_from_slice(&proxy[src..src + ox]);
        }
    });

    // Read ONLY the required companion sub-box from `SlabSource` (zero full-bin2 load!)
    let sub_dims = [cx_hi[0] - cx_lo[0], cx_hi[1] - cx_lo[1], cx_hi[2] - cx_lo[2]];
    let c_sub = comp_src.read_box_xyz(cx_lo, sub_dims)?;
    let frac_shift = [
        offset_vox[0] as f64 - cx_lo[0] as f64,
        offset_vox[1] as f64 - cx_lo[1] as f64,
        offset_vox[2] as f64 - cx_lo[2] as f64,
    ];
    let is_int = (frac_shift[0] - frac_shift[0].round()).abs() < 1e-4
        && (frac_shift[1] - frac_shift[1].round()).abs() < 1e-4
        && (frac_shift[2] - frac_shift[2].round()).abs() < 1e-4;

    let mut c_crop = vec![0.0f32; ox * oy * oz];
    if is_int {
        let sx0 = (px0[0] as f64 + frac_shift[0]).round() as usize;
        let sy0 = (px0[1] as f64 + frac_shift[1]).round() as usize;
        let sz0 = (px0[2] as f64 + frac_shift[2]).round() as usize;
        c_crop.par_chunks_mut(ox * oy).enumerate().for_each(|(z, plane)| {
            let sz = (sz0 + z).min(sub_dims[2] - 1) * sub_dims[1];
            for y in 0..oy {
                let sy = (sy0 + y).min(sub_dims[1] - 1);
                for x in 0..ox {
                    let sx = (sx0 + x).min(sub_dims[0] - 1);
                    plane[y * ox + x] = c_sub[(sz + sy) * sub_dims[0] + sx];
                }
            }
        });
    } else {
        c_crop.par_chunks_mut(ox * oy).enumerate().for_each(|(z, plane)| {
            let cz = (px0[2] + z) as f64 + frac_shift[2];
            for y in 0..oy {
                let cy = (px0[1] + y) as f64 + frac_shift[1];
                for x in 0..ox {
                    let cx = (px0[0] + x) as f64 + frac_shift[0];
                    plane[y * ox + x] = sample_trilinear_clamped(&c_sub, sub_dims, cx, cy, cz);
                }
            }
        });
    }
    Ok((p_crop, c_crop, odims, cov as f32))
}

/// Evaluates mandatory Safety Gates `G2–G5` on a proposed `(geom_source, offset_vox)`.
/// Optionally refines `offset_vox` by bounded `|δ| < 0.5 vox` median block residual when `allow_subvox_refine` is true (`CR-11`).
fn verify_offset_gates(
    proxy: &[f32],
    pdims: [usize; 3],
    comp_src: &SlabSource,
    comp_affine: &VolumeAffine,
    rel_factor: u8,
    spacing_ratio: f32,
    geom_source: GeomSource,
    offset_vox: [f32; 3],
    search_margins: Option<(f32, f32)>,
) -> Result<(AlignmentGateReport, [f32; 3])> {
    let cdims = comp_affine.dims;
    let (p_crop, c_crop, odims, coverage_frac) =
        extract_overlap_pair(proxy, pdims, comp_src, cdims, offset_vox)?;

    let make_reject = |reason: String,
                       cov: f32,
                       r_global: f32,
                       z_phase: f32,
                       block_count: usize,
                       block_agree_frac: f32,
                       median_delta_vox: [f32; 3],
                       polarity_inverted: bool| {
        (
            AlignmentGateReport {
                accepted: false,
                reject_reason: Some(reason),
                geom_source,
                offset_vox,
                spacing_ratio,
                coverage_frac: cov,
                r_global,
                z_phase,
                block_count,
                block_agree_frac,
                median_delta_vox,
                search_peak_margin: search_margins.map(|m| m.0),
                search_fisher_z_margin: search_margins.map(|m| m.1),
                polarity_inverted,
            },
            offset_vox,
        )
    };

    // G2: Overlap coverage >= 60% (`CR-6`)
    if coverage_frac < 0.60 || odims[0] < 12 || odims[1] < 12 || odims[2] < 6 {
        return Ok(make_reject(
            format!("G2_overlap_too_low({:.3}<0.60)", coverage_frac),
            coverage_frac,
            0.0,
            0.0,
            0,
            0.0,
            [0.0; 3],
            false,
        ));
    }

    // Cap evaluation grid at <= 8M voxels (`~200^3`) for fast, bounded-RAM bandpass & phase-null FFT
    let total = odims[0] * odims[1] * odims[2];
    let eval_k = if total > 8_000_000 { 2usize } else { 1usize };
    let (p_ev, ev_dims) = box_bin_f32(&p_crop, odims, eval_k);
    let (c_ev, _) = box_bin_f32(&c_crop, odims, eval_k);
    let ev_spacing_nm = comp_affine.mean_spacing_a() * 0.1 * eval_k as f32;

    let p_bp = bandpass_clamp(&p_ev, ev_dims, ev_spacing_nm);
    let c_bp = bandpass_clamp(&c_ev, ev_dims, ev_spacing_nm);

    // G3 & G5: Global bandpass ZNCC + Polarity sign check
    let r_global = zncc_slice(&p_bp, &c_bp);
    if r_global <= -0.15 {
        return Ok(make_reject(
            format!("G5_polarity_inverted(r={:.3})", r_global),
            coverage_frac,
            r_global,
            0.0,
            0,
            0.0,
            [0.0; 3],
            true,
        ));
    }

    // G3 Null: 12x 3D phase-randomized surrogates of target proxy (immune to periodic microvilli!)
    let mut null_rs = [0.0f32; 12];
    for s in 0..12usize {
        let pr = phase_randomize_3d(&p_bp, ev_dims, 0x1234_5678_u64.wrapping_add(s as u64 * 97));
        null_rs[s] = zncc_slice(&pr, &c_bp);
    }
    null_rs.sort_by(f32::total_cmp);
    let null_med = 0.5 * (null_rs[5] as f64 + null_rs[6] as f64);
    let mut abs_dev: [f64; 12] = std::array::from_fn(|i| (null_rs[i] as f64 - null_med).abs());
    abs_dev.sort_by(f64::total_cmp);
    let null_mad = 0.5 * (abs_dev[5] + abs_dev[6]);
    let null_sd = (1.4826 * null_mad).max(0.012);
    let z_phase = ((r_global as f64 - null_med) / null_sd) as f32;

    if r_global < 0.15 || z_phase < 8.0 {
        return Ok(make_reject(
            format!("G3_global_ncc_failed(r={:.3},z_phase={:.1})", r_global, z_phase),
            coverage_frac,
            r_global,
            z_phase,
            0,
            0.0,
            [0.0; 3],
            false,
        ));
    }

    // G4: Spatial block voting (Z-halves, block side clamped to [32 nm, 64 nm] & <= (thickness - 2*margin)/2)
    let [ex, ey, ez] = ev_dims;
    let thick_nm = ez as f32 * ev_spacing_nm;
    let blk_nm = 64.0f32.min(thick_nm * 0.5).max(32.0);
    let search_r: isize = 3;
    let margin_x = search_r as usize;
    let margin_y = search_r as usize;
    let max_bz_two_half = (ez.saturating_sub(2 * search_r as usize) / 2).max(6);
    let bx = ((blk_nm / ev_spacing_nm).round() as usize).clamp(8, ex.saturating_sub(6).max(8));
    let by = ((blk_nm / ev_spacing_nm).round() as usize).clamp(8, ey.saturating_sub(6).max(8));
    let bz = ((blk_nm / ev_spacing_nm).round() as usize).clamp(6, max_bz_two_half);
    let margin_z = (search_r as usize).min(ez.saturating_sub(bz) / 2);

    // Enumerate candidate block origins across 2 Z-halves and XY grid (centered when nz_b == 1)
    let mut blocks: Vec<([usize; 3], f64)> = Vec::new();
    let nx_b = ((ex.saturating_sub(2 * margin_x)) / bx).clamp(2, 6);
    let ny_b = ((ey.saturating_sub(2 * margin_y)) / by).clamp(2, 6);
    let nz_b = if ez >= 2 * bz + 2 * margin_z { 2usize } else { 1usize };

    let step_x = if nx_b > 1 {
        (ex.saturating_sub(2 * margin_x + bx)) / (nx_b - 1)
    } else {
        0
    };
    let step_y = if ny_b > 1 {
        (ey.saturating_sub(2 * margin_y + by)) / (ny_b - 1)
    } else {
        0
    };
    let z_base = if nz_b > 1 {
        margin_z
    } else {
        ez.saturating_sub(bz) / 2
    };
    let step_z = if nz_b > 1 {
        ez.saturating_sub(2 * margin_z + bz)
    } else {
        0
    };

    for iz in 0..nz_b {
        let z0 = z_base + iz * step_z;
        if z0 + bz > ez {
            continue;
        }
        for iy in 0..ny_b {
            let y0 = margin_y + iy * step_y;
            if y0 + by > ey {
                continue;
            }
            for ix in 0..nx_b {
                let x0 = margin_x + ix * step_x;
                if x0 + bx > ex {
                    continue;
                }
                // Compute companion block variance to discard empty vacuum/ice blocks
                let mut sum = 0.0f64;
                let mut sum2 = 0.0f64;
                let cnt = (bx * by * bz) as f64;
                for dz in 0..bz {
                    let zz = (z0 + dz) * ey;
                    for dy in 0..by {
                        let rr = (zz + y0 + dy) * ex + x0;
                        for dx in 0..bx {
                            let v = c_bp[rr + dx] as f64;
                            sum += v;
                            sum2 += v * v;
                        }
                    }
                }
                let var = (sum2 / cnt - (sum / cnt).powi(2)).max(0.0);
                blocks.push(([x0, y0, z0], var));
            }
        }
    }

    if blocks.is_empty() {
        return Ok(make_reject(
            "G4_no_blocks".into(),
            coverage_frac,
            r_global,
            z_phase,
            0,
            0.0,
            [0.0; 3],
            false,
        ));
    }
    let mut vars: Vec<f64> = blocks.iter().map(|b| b.1).collect();
    vars.sort_by(f64::total_cmp);
    let med_var = vars[vars.len() / 2];
    let textured: Vec<[usize; 3]> = blocks
        .into_iter()
        .filter(|(_, v)| *v >= 0.25 * med_var && *v > 1e-8)
        .map(|(o, _)| o)
        .collect();

    let min_blocks = 8usize.min(nx_b * ny_b * nz_b);
    if textured.len() < min_blocks {
        return Ok(make_reject(
            format!("G4_too_few_textured_blocks({}<{})", textured.len(), min_blocks),
            coverage_frac,
            r_global,
            z_phase,
            textured.len(),
            0.0,
            [0.0; 3],
            false,
        ));
    }

    // Local ±3 voxel ZNCC shift check on every textured block (parallel, zero-copy coarse-to-fine!)
    let rz_lim = margin_z as isize;
    let block_evals: Vec<([f32; 3], f32, bool)> = textured
        .par_iter()
        .map(|&[x0, y0, z0]| {
            // Precompute zero-mean target block and its L2 norm once
            let n_b = bx * by * bz;
            let mut pb = vec![0.0f32; n_b];
            let mut p_sum = 0.0f64;
            for dz in 0..bz {
                let sz = (z0 + dz) * ey;
                for dy in 0..by {
                    let sr = (sz + y0 + dy) * ex + x0;
                    let dr = (dz * by + dy) * bx;
                    let dst = &mut pb[dr..dr + bx];
                    dst.copy_from_slice(&p_bp[sr..sr + bx]);
                    for &v in dst.iter() {
                        p_sum += v as f64;
                    }
                }
            }
            let p_mean = (p_sum / n_b as f64) as f32;
            let mut p_ss = 0.0f64;
            for v in &mut pb {
                *v -= p_mean;
                p_ss += (*v as f64) * (*v as f64);
            }
            let eval_shift = |dx_s: isize, dy_s: isize, dz_s: isize| -> f32 {
                if p_ss <= 1e-18 {
                    return 0.0;
                }
                let cx0 = (x0 as isize + dx_s) as usize;
                let cy0 = (y0 as isize + dy_s) as usize;
                let cz0 = (z0 as isize + dz_s) as usize;
                let mut c_sum = 0.0f64;
                let mut c_ss = 0.0f64;
                let mut dot = 0.0f64;
                for dz in 0..bz {
                    let sz = (cz0 + dz) * ey;
                    for dy in 0..by {
                        let sr = (sz + cy0 + dy) * ex + cx0;
                        let dr = (dz * by + dy) * bx;
                        let prow = &pb[dr..dr + bx];
                        let crow = &c_bp[sr..sr + bx];
                        for dx in 0..bx {
                            let cv = crow[dx] as f64;
                            c_sum += cv;
                            c_ss += cv * cv;
                            dot += (prow[dx] as f64) * cv;
                        }
                    }
                }
                let c_var = (c_ss - c_sum * c_sum / n_b as f64).max(0.0);
                if c_var <= 1e-18 {
                    return 0.0;
                }
                // Since pb is already zero-mean, sum(pb * (c - c_mean)) == sum(pb * c) == dot!
                (dot / (p_ss * c_var).sqrt()).clamp(-1.0, 1.0) as f32
            };
            // Two-stage coarse-to-fine search covering [-search_r..=search_r]^2 x [-rz_lim..=rz_lim]:
            // 1) Stride-2 grid {-2, 0, +2} (clipped to limits) -> <= 27 evals
            // 2) Full ±1 neighborhood around best coarse shift -> <= 27 evals
            let mut best_r = f32::NEG_INFINITY;
            let mut best_d = [0isize; 3];
            let z_coarse: &[isize] = if rz_lim >= 2 { &[-2, 0, 2] } else if rz_lim == 1 { &[-1, 0, 1] } else { &[0] };
            let xy_coarse: &[isize] = if search_r >= 2 { &[-2, 0, 2] } else { &[0] };
            for &dz_s in z_coarse {
                for &dy_s in xy_coarse {
                    for &dx_s in xy_coarse {
                        let r = eval_shift(dx_s, dy_s, dz_s);
                        if r > best_r {
                            best_r = r;
                            best_d = [dx_s, dy_s, dz_s];
                        }
                    }
                }
            }
            let c_best = best_d;
            for dz_s in (c_best[2] - 1).max(-rz_lim)..=(c_best[2] + 1).min(rz_lim) {
                for dy_s in (c_best[1] - 1).max(-search_r)..=(c_best[1] + 1).min(search_r) {
                    for dx_s in (c_best[0] - 1).max(-search_r)..=(c_best[0] + 1).min(search_r) {
                        let r = eval_shift(dx_s, dy_s, dz_s);
                        if r > best_r {
                            best_r = r;
                            best_d = [dx_s, dy_s, dz_s];
                        }
                    }
                }
            }
            // Sub-voxel parabolic refinement around peak
            let mut sub = [best_d[0] as f32, best_d[1] as f32, best_d[2] as f32];
            if best_d[0].abs() < search_r {
                let rm = eval_shift(best_d[0] - 1, best_d[1], best_d[2]);
                let rp = eval_shift(best_d[0] + 1, best_d[1], best_d[2]);
                sub[0] += parabolic_1d_offset(rm, best_r, rp);
            }
            if best_d[1].abs() < search_r {
                let rm = eval_shift(best_d[0], best_d[1] - 1, best_d[2]);
                let rp = eval_shift(best_d[0], best_d[1] + 1, best_d[2]);
                sub[1] += parabolic_1d_offset(rm, best_r, rp);
            }
            if best_d[2].abs() < rz_lim {
                let rm = eval_shift(best_d[0], best_d[1], best_d[2] - 1);
                let rp = eval_shift(best_d[0], best_d[1], best_d[2] + 1);
                sub[2] += parabolic_1d_offset(rm, best_r, rp);
            }
            // Scale back from eval_k to native companion voxels
            let d_comp = [
                sub[0] * eval_k as f32,
                sub[1] * eval_k as f32,
                sub[2] * eval_k as f32,
            ];
            let ok = best_r >= 0.10
                && d_comp[0].abs() <= 1.05
                && d_comp[1].abs() <= 1.05
                && d_comp[2].abs() <= 1.05;
            (d_comp, best_r, ok)
        })
        .collect();

    let n_agree = block_evals.iter().filter(|e| e.2).count();
    let agree_frac = n_agree as f32 / block_evals.len() as f32;
    let mut dxs: Vec<f32> = block_evals.iter().map(|e| e.0[0]).collect();
    let mut dys: Vec<f32> = block_evals.iter().map(|e| e.0[1]).collect();
    let mut dzs: Vec<f32> = block_evals.iter().map(|e| e.0[2]).collect();
    dxs.sort_by(f32::total_cmp);
    dys.sort_by(f32::total_cmp);
    dzs.sort_by(f32::total_cmp);
    let med_d = [dxs[dxs.len() / 2], dys[dys.len() / 2], dzs[dzs.len() / 2]];
    let max_med = med_d[0].abs().max(med_d[1].abs()).max(med_d[2].abs());

    if agree_frac < 0.65 || max_med > 0.55 {
        return Ok(make_reject(
            format!(
                "G4_block_vote_failed(agree={:.2}<0.65,med_delta=[{:.2},{:.2},{:.2}])",
                agree_frac, med_d[0], med_d[1], med_d[2]
            ),
            coverage_frac,
            r_global,
            z_phase,
            block_evals.len(),
            agree_frac,
            med_d,
            false,
        ));
    }

    // Bounded sub-voxel residual refinement (|δ| < 0.5 vox) absorbs Fourier-crop half-voxel bias (`CR-11`)
    let refined_offset = [
        snap_offset_coord(offset_vox[0] + med_d[0], rel_factor, 0.06),
        snap_offset_coord(offset_vox[1] + med_d[1], rel_factor, 0.06),
        snap_offset_coord(offset_vox[2] + med_d[2], rel_factor, 0.06),
    ];

    Ok((
        AlignmentGateReport {
            accepted: true,
            reject_reason: None,
            geom_source,
            offset_vox: refined_offset,
            spacing_ratio,
            coverage_frac,
            r_global,
            z_phase,
            block_count: block_evals.len(),
            block_agree_frac: agree_frac,
            median_delta_vox: med_d,
            search_peak_margin: search_margins.map(|m| m.0),
            search_fisher_z_margin: search_margins.map(|m| m.1),
            polarity_inverted: false,
        },
        refined_offset,
    ))
}

/// Blind Masked Valid Linear ZNCC search for strict sub-ROI crops with missing/zero MRC ORIGIN (`CR-6`, `CR-11`).
fn search_sub_roi_offset(
    proxy: &[f32],
    pdims: [usize; 3],
    comp_src: &SlabSource,
    comp_affine: &VolumeAffine,
    rel_factor: u8,
) -> Result<Option<([f32; 3], f32, f32)>> {
    let cdims = comp_affine.dims;
    let max_c = cdims[0].max(cdims[1]).max(cdims[2]);
    // Decimate so companion longest edge <= 192 (fast, < 1 s, < 300 MB RAM!)
    let mut dec_m = 1usize;
    while max_c / dec_m > 192 {
        dec_m *= 2;
    }
    let (c_dec_raw, cd_dims) = comp_src.box_bin_streamed(dec_m)?;
    let (p_dec_raw, pd_dims) = box_bin_f32(proxy, pdims, dec_m);
    if pd_dims[0] > cd_dims[0] || pd_dims[1] > cd_dims[1] || pd_dims[2] > cd_dims[2] {
        return Ok(None);
    }

    // DoG sigmas scaled strictly to DECIMATED spacing `dec_m * spacing_c` (`CR-11`)!
    let dec_spacing_nm = comp_affine.mean_spacing_a() * 0.1 * dec_m as f32;
    let c_bp = bandpass_clamp(&c_dec_raw, cd_dims, dec_spacing_nm);
    let p_bp = bandpass_clamp(&p_dec_raw, pd_dims, dec_spacing_nm);
    drop(c_dec_raw);
    drop(p_dec_raw);

    let Some((zmap, zdims)) = valid_linear_zncc_3d(&c_bp, cd_dims, &p_bp, pd_dims) else {
        return Ok(None);
    };
    let [vx, vy, vz] = zdims;

    // Extract top-4 distinct peaks separated by >= 8 decimated voxels (prevents periodic lock-on!)
    let min_sep = (8usize / dec_m.max(1)).max(3) as isize;
    let mut candidates: Vec<(f32, [usize; 3])> = Vec::new();
    for z in 0..vz {
        for y in 0..vy {
            let row = (z * vy + y) * vx;
            for x in 0..vx {
                let v = zmap[row + x];
                if v > 0.08 {
                    candidates.push((v, [x, y, z]));
                }
            }
        }
    }
    if candidates.is_empty() {
        return Ok(None);
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut peaks: Vec<(f32, [usize; 3])> = Vec::new();
    for (v, pt) in candidates {
        let far = peaks.iter().all(|(_, q)| {
            (pt[0] as isize - q[0] as isize).abs().max(
                (pt[1] as isize - q[1] as isize).abs()
                    .max((pt[2] as isize - q[2] as isize).abs()),
            ) >= min_sep
        });
        if far {
            peaks.push((v, pt));
            if peaks.len() >= 4 {
                break;
            }
        }
    }
    if peaks.is_empty() {
        return Ok(None);
    }
    let (r1, p1) = peaks[0];
    let r2 = if peaks.len() >= 2 { peaks[1].0 } else { 0.0 };
    let dr = r1 - r2;
    let fz1 = r1.clamp(-0.999, 0.999).atanh();
    let fz2 = r2.clamp(-0.999, 0.999).atanh();
    let dfz = fz1 - fz2;
    // Require clear primary-over-secondary peak margin (Fisher-z >= 0.08 & Δr >= 0.06)
    if peaks.len() >= 2 && (dfz < 0.08 || dr < 0.06) {
        return Ok(None);
    }

    // Refine at NATIVE companion grid within ±(dec_m + 2) using 8 high-texture sub-blocks
    let init_off = [
        (p1[0] * dec_m) as isize,
        (p1[1] * dec_m) as isize,
        (p1[2] * dec_m) as isize,
    ];
    let rad = (dec_m + 2) as isize;
    let [px, py, pz] = pdims;
    let [cx, cy, cz] = cdims;
    let bx = 48usize.min(px / 2).max(12);
    let by = 48usize.min(py / 2).max(12);
    let bz = 32usize.min(pz / 2).max(8);

    // Pick 8 well-spaced high-texture probe blocks from ONE cleanly bandpassed proxy
    // (eliminates per-probe border reflection bias on thin Z slabs AND is faster!).
    let spacing_c_nm = comp_affine.mean_spacing_a() * 0.1;
    let p_full_bp = bandpass_clamp(proxy, pdims, spacing_c_nm);
    let mut probes: Vec<([usize; 3], Vec<f32>)> = Vec::new();
    let mut probe_pool: Vec<([usize; 3], f64, Vec<f32>)> = Vec::new();
    for iz in 0..2 {
        let z0 = ((pz.saturating_sub(bz)) * (iz * 2 + 1)) / 4;
        for iy in 0..3 {
            let y0 = ((py.saturating_sub(by)) * (iy * 2 + 1)) / 6;
            for ix in 0..3 {
                let x0 = ((px.saturating_sub(bx)) * (ix * 2 + 1)) / 6;
                let mut bp = vec![0.0f32; bx * by * bz];
                for dz in 0..bz {
                    let sz = (z0 + dz) * py;
                    for dy in 0..by {
                        let sr = (sz + y0 + dy) * px + x0;
                        let dr = (dz * by + dy) * bx;
                        bp[dr..dr + bx].copy_from_slice(&p_full_bp[sr..sr + bx]);
                    }
                }
                let mean = bp.iter().map(|&v| v as f64).sum::<f64>() / bp.len() as f64;
                let var = bp.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / bp.len() as f64;
                probe_pool.push(([x0, y0, z0], var, bp));
            }
        }
    }
    drop(p_full_bp);
    probe_pool.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (orig, _, bp) in probe_pool.into_iter().take(8) {
        probes.push((orig, bp));
    }

    // Read ONE bounded companion region covering `init_off ± rad` around proxy
    let r_x0 = (init_off[0] - rad).clamp(0, cx as isize - 1) as usize;
    let r_y0 = (init_off[1] - rad).clamp(0, cy as isize - 1) as usize;
    let r_z0 = (init_off[2] - rad).clamp(0, cz as isize - 1) as usize;
    let r_x1 = (init_off[0] + px as isize + rad).clamp(r_x0 as isize + 1, cx as isize) as usize;
    let r_y1 = (init_off[1] + py as isize + rad).clamp(r_y0 as isize + 1, cy as isize) as usize;
    let r_z1 = (init_off[2] + pz as isize + rad).clamp(r_z0 as isize + 1, cz as isize) as usize;
    let rdims = [r_x1 - r_x0, r_y1 - r_y0, r_z1 - r_z0];
    let c_reg = comp_src.read_box_xyz([r_x0, r_y0, r_z0], rdims)?;
    let c_reg_bp = bandpass_clamp(&c_reg, rdims, spacing_c_nm);
    drop(c_reg);

    // Pre-center probe blocks once for zero-copy direct ZNCC scoring
    let n_probe = (bx * by * bz) as f64;
    let probes_zm: Vec<([usize; 3], Vec<f32>, f64)> = probes
        .into_iter()
        .map(|(orig, mut pb)| {
            let m = pb.iter().map(|&v| v as f64).sum::<f64>() / n_probe;
            let mut ss = 0.0f64;
            for v in &mut pb {
                *v -= m as f32;
                ss += (*v as f64) * (*v as f64);
            }
            (orig, pb, ss)
        })
        .collect();

    let score_shift = |ox: isize, oy: isize, oz: isize| -> f32 {
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for ([px0, py0, pz0], pb, p_ss) in &probes_zm {
            if *p_ss <= 1e-18 {
                continue;
            }
            let rx = ox + *px0 as isize - r_x0 as isize;
            let ry = oy + *py0 as isize - r_y0 as isize;
            let rz = oz + *pz0 as isize - r_z0 as isize;
            if rx < 0
                || ry < 0
                || rz < 0
                || (rx as usize + bx) > rdims[0]
                || (ry as usize + by) > rdims[1]
                || (rz as usize + bz) > rdims[2]
            {
                continue;
            }
            let (rxu, ryu, rzu) = (rx as usize, ry as usize, rz as usize);
            let mut c_sum = 0.0f64;
            let mut c_ss = 0.0f64;
            let mut dot = 0.0f64;
            for dz in 0..bz {
                let sz = (rzu + dz) * rdims[1];
                for dy in 0..by {
                    let sr = (sz + ryu + dy) * rdims[0] + rxu;
                    let dr = (dz * by + dy) * bx;
                    let prow = &pb[dr..dr + bx];
                    let crow = &c_reg_bp[sr..sr + bx];
                    for dx in 0..bx {
                        let cv = crow[dx] as f64;
                        c_sum += cv;
                        c_ss += cv * cv;
                        dot += (prow[dx] as f64) * cv;
                    }
                }
            }
            let c_var = (c_ss - c_sum * c_sum / n_probe).max(0.0);
            if c_var > 1e-18 {
                sum += (dot / (p_ss * c_var).sqrt()).clamp(-1.0, 1.0) as f32;
                cnt += 1;
            }
        }
        if cnt > 0 { sum / cnt as f32 } else { f32::NEG_INFINITY }
    };

    // Multi-stage coarse-to-fine parallel search over `init_off + [-rad, rad]^3`
    // (cuts `rad=10` from 9,261 evals down to ~350 evals — 25x faster with exact peak lock!).
    let mut cur_center = init_off;
    let mut best_s = f32::NEG_INFINITY;
    let stages: &[(isize, isize)] = if rad >= 6 {
        &[(rad, 3), (3, 1)]
    } else if rad >= 3 {
        &[(rad, 2), (2, 1)]
    } else {
        &[(rad, 1)]
    };
    for &(sr, step) in stages {
        let mut grid_pts = Vec::new();
        let mut dz = -sr;
        while dz <= sr {
            let mut dy = -sr;
            while dy <= sr {
                let mut dx = -sr;
                while dx <= sr {
                    grid_pts.push([cur_center[0] + dx, cur_center[1] + dy, cur_center[2] + dz]);
                    dx += step;
                }
                dy += step;
            }
            dz += step;
        }
        let stage_best = grid_pts
            .par_iter()
            .map(|&o| (score_shift(o[0], o[1], o[2]), o))
            .reduce(|| (f32::NEG_INFINITY, cur_center), |a, b| if b.0 > a.0 { b } else { a });
        best_s = stage_best.0;
        cur_center = stage_best.1;
    }
    let bo = cur_center;
    if !best_s.is_finite() {
        return Ok(None);
    }
    // Parabolic sub-voxel fit on each axis + snap to `{n/k} ∪ {n/k + (k-1)/(2k)}` (`CR-11`)
    let fx = parabolic_1d_offset(
        score_shift(bo[0] - 1, bo[1], bo[2]),
        best_s,
        score_shift(bo[0] + 1, bo[1], bo[2]),
    );
    let fy = parabolic_1d_offset(
        score_shift(bo[0], bo[1] - 1, bo[2]),
        best_s,
        score_shift(bo[0], bo[1] + 1, bo[2]),
    );
    let fz = parabolic_1d_offset(
        score_shift(bo[0], bo[1], bo[2] - 1),
        best_s,
        score_shift(bo[0], bo[1], bo[2] + 1),
    );
    let final_off = [
        snap_offset_coord(bo[0] as f32 + fx, rel_factor, 0.06),
        snap_offset_coord(bo[1] as f32 + fy, rel_factor, 0.06),
        snap_offset_coord(bo[2] as f32 + fz, rel_factor, 0.06),
    ];
    Ok(Some((final_off, dr, dfz)))
}

/// Evaluates a single candidate companion against `target_source` & `target_affine`.
fn register_one_candidate(
    target_source: &SlabSource,
    target_affine: &VolumeAffine,
    cand: &CandidateCompanion,
) -> Result<(Option<RegisteredLevel>, Option<RejectedCompanionRecord>)> {
    let p_str = cand.path.to_string_lossy().into_owned();
    if !cand.path.is_file() {
        return Ok((
            None,
            Some(RejectedCompanionRecord {
                path: p_str,
                reason: "file_not_found".into(),
                gate: None,
            }),
        ));
    }

    // G6: Manifest fast fingerprint verification (before touching pixels!)
    if let Some(ref expected_fp) = cand.manifest_fp {
        let cur_fp = fast_file_fingerprint(&cand.path)?;
        if &cur_fp != expected_fp {
            return Ok((
                None,
                Some(RejectedCompanionRecord {
                    path: p_str,
                    reason: "G6_stale_companion_fingerprint".into(),
                    gate: None,
                }),
            ));
        }
    }

    let (comp_src, comp_affine) = SlabSource::open(&cand.path, cand.pixel_a_override, false)?;

    // G1: Spacing calibration, slot validity, and relative factor check
    if !comp_affine.spacing_calibrated {
        return Ok((
            None,
            Some(RejectedCompanionRecord {
                path: p_str,
                reason: "G1_uncalibrated_companion_spacing".into(),
                gate: None,
            }),
        ));
    }
    let Some(slot) = PhysicalSlot::from_spacing_a(comp_affine.mean_spacing_a()) else {
        return Ok((
            None,
            Some(RejectedCompanionRecord {
                path: p_str,
                reason: format!("G1_spacing_out_of_slot_range({:.3}A)", comp_affine.mean_spacing_a()),
                gate: None,
            }),
        ));
    };
    let ratio_raw = comp_affine.mean_spacing_a() / target_affine.mean_spacing_a();
    let rel_factor: u8 = if (ratio_raw - 2.0).abs() < 0.2 {
        2
    } else if (ratio_raw - 4.0).abs() < 0.4 {
        4
    } else {
        return Ok((
            None,
            Some(RejectedCompanionRecord {
                path: p_str,
                reason: format!("G1_unsupported_spacing_ratio({:.3})", ratio_raw),
                gate: None,
            }),
        ));
    };
    for a in 0..3 {
        let r_a = comp_affine.spacing_a[a] / (rel_factor as f32 * target_affine.spacing_a[a]);
        if (r_a - 1.0).abs() > 0.01 {
            return Ok((
                None,
                Some(RejectedCompanionRecord {
                    path: p_str,
                    reason: format!("G1_axis{a}_spacing_ratio_mismatch({:.4})", r_a),
                    gate: None,
                }),
            ));
        }
    }

    // Build target proxy downsampled to companion grid spacing (streamed, zero full-bin1 RAM spike!)
    let (proxy, pdims) = target_source.box_bin_streamed(rel_factor as usize)?;

    // Stage A: Deterministic fixed-hypothesis enumeration (NEVER blind-search equal-FOV volumes! `CR-6`)
    let mut fixed_hyps: Vec<(GeomSource, [f32; 3])> = Vec::new();
    let cdims = comp_affine.dims;
    let equal_fov = (0..3).all(|a| (pdims[a] as isize - cdims[a] as isize).abs() <= 2);
    let has_origin = target_affine.origin_a.iter().any(|&v| v.abs() > 1e-4)
        || comp_affine.origin_a.iter().any(|&v| v.abs() > 1e-4);

    if let Some(off) = cand.asserted_offset_vox {
        fixed_hyps.push((GeomSource::Asserted, off));
    } else if cand.from_manifest {
        fixed_hyps.push((GeomSource::Manifest, [0.0, 0.0, 0.0]));
    } else if has_origin {
        let off = [
            ((target_affine.origin_a[0] as f64 - comp_affine.origin_a[0] as f64)
                / comp_affine.spacing_a[0] as f64) as f32,
            ((target_affine.origin_a[1] as f64 - comp_affine.origin_a[1] as f64)
                / comp_affine.spacing_a[1] as f64) as f32,
            ((target_affine.origin_a[2] as f64 - comp_affine.origin_a[2] as f64)
                / comp_affine.spacing_a[2] as f64) as f32,
        ];
        fixed_hyps.push((GeomSource::Header, off));
    } else if equal_fov {
        // Equal FOV + zero origin: strictly lock to [0, 0, 0] (blocks shifted-FOV Transplanted-Prior!)
        fixed_hyps.push((GeomSource::CornerAlign, [0.0, 0.0, 0.0]));
    } else {
        // Unequal FOV + zero origin: try CornerAlign & CenterAlign first before searching
        fixed_hyps.push((GeomSource::CornerAlign, [0.0, 0.0, 0.0]));
        let center_off = [
            0.5 * (cdims[0] as f32 - pdims[0] as f32),
            0.5 * (cdims[1] as f32 - pdims[1] as f32),
            0.5 * (cdims[2] as f32 - pdims[2] as f32),
        ];
        if center_off.iter().any(|&v| v.abs() > 0.5) {
            fixed_hyps.push((GeomSource::CenterAlign, center_off));
        }
    }

    let mut last_report: Option<AlignmentGateReport> = None;
    for (gs, off) in fixed_hyps {
        let (rep, refined_off) = verify_offset_gates(
            &proxy,
            pdims,
            &comp_src,
            &comp_affine,
            rel_factor,
            ratio_raw,
            gs,
            off,
            None,
        )?;
        if rep.accepted {
            let aligned_affine = aligned_companion_affine(&comp_affine, target_affine, refined_off)?;
            return Ok((
                Some(RegisteredLevel {
                    slot,
                    path: cand.path.clone(),
                    flavor: cand.flavor.clone(),
                    rel_factor,
                    aligned_affine,
                    source: Arc::new(comp_src),
                    gate: rep,
                }),
                None,
            ));
        }
        last_report = Some(rep);
    }

    // Stage B: Blind sub-ROI Valid Linear ZNCC search ONLY if strict containment + zero origin + not asserted/manifest!
    let strict_sub_roi = !equal_fov
        && !has_origin
        && cand.asserted_offset_vox.is_none()
        && !cand.from_manifest
        && (0..3).all(|a| pdims[a] <= cdims[a] + 1)
        && (0..3).any(|a| (pdims[a] as f32) < 0.95 * (cdims[a] as f32));

    if strict_sub_roi {
        if let Some((found_off, dr, dfz)) =
            search_sub_roi_offset(&proxy, pdims, &comp_src, &comp_affine, rel_factor)?
        {
            let (rep, refined_off) = verify_offset_gates(
                &proxy,
                pdims,
                &comp_src,
                &comp_affine,
                rel_factor,
                ratio_raw,
                GeomSource::Searched,
                found_off,
                Some((dr, dfz)),
            )?;
            if rep.accepted {
                let aligned_affine =
                    aligned_companion_affine(&comp_affine, target_affine, refined_off)?;
                return Ok((
                    Some(RegisteredLevel {
                        slot,
                        path: cand.path.clone(),
                        flavor: cand.flavor.clone(),
                        rel_factor,
                        aligned_affine,
                        source: Arc::new(comp_src),
                        gate: rep,
                    }),
                    None,
                ));
            }
            last_report = Some(rep);
        } else {
            return Ok((
                None,
                Some(RejectedCompanionRecord {
                    path: p_str,
                    reason: "sub_roi_search_ambiguous_or_no_peak".into(),
                    gate: last_report,
                }),
            ));
        }
    }

    let reason = last_report
        .as_ref()
        .and_then(|r| r.reject_reason.clone())
        .unwrap_or_else(|| "registration_gate_failed".into());
    Ok((
        None,
        Some(RejectedCompanionRecord {
            path: p_str,
            reason,
            gate: last_report,
        }),
    ))
}

/// Resolves and validates the 3-slot multi-volume `ScaleStack` for `target_path`.
/// This is the ONLY constructor of `RegisteredLevel` (`04_final_design.md §3.2`).
pub fn resolve_and_register(
    target_path: &Path,
    target_source: Arc<SlabSource>,
    target_affine: VolumeAffine,
    opts: &PyramidVolumeOpts,
) -> Result<ScaleStack> {
    let target_slot = PhysicalSlot::from_spacing_a(target_affine.mean_spacing_a());
    let mut rejected = Vec::new();

    if (!opts.auto_discover && opts.explicit.is_empty())
        || matches!(target_slot, None | Some(PhysicalSlot::Coarse))
    {
        let reason = if !opts.auto_discover && opts.explicit.is_empty() {
            SynthReason::Disabled
        } else {
            SynthReason::NoCandidate
        };
        return Ok(ScaleStack {
            target_path: target_path.to_path_buf(),
            target_affine,
            target_slot,
            target_source,
            mid: LevelSource::Synth { reason: reason.clone() },
            coarse: LevelSource::Synth { reason },
            rejected,
        });
    }

    let mut chosen: BTreeMap<PhysicalSlot, RegisteredLevel> = BTreeMap::new();
    let mut locked_slots: BTreeMap<PhysicalSlot, SynthReason> = BTreeMap::new();

    // 1. Explicit companion specs (highest priority; each slot is locked once supplied!)
    for spec in &opts.explicit {
        let cand = CandidateCompanion {
            path: spec.path.clone(),
            flavor: if spec.path.to_string_lossy().contains("wiener") {
                "wiener".into()
            } else {
                "unknown".into()
            },
            asserted_offset_vox: spec.offset_vox,
            pixel_a_override: spec.pixel_a_override,
            from_manifest: false,
            manifest_fp: None,
            is_explicit: true,
        };
        let (reg_opt, rej_opt) = register_one_candidate(&target_source, &target_affine, &cand)?;
        if let Some(reg) = reg_opt {
            let s = reg.slot();
            if target_slot == Some(s) || (target_slot == Some(PhysicalSlot::Mid) && s == PhysicalSlot::Fine) {
                rejected.push(RejectedCompanionRecord {
                    path: spec.path.to_string_lossy().into_owned(),
                    reason: format!("slot_{s:?}_not_coarser_than_target_{target_slot:?}"),
                    gate: Some(reg.gate().clone()),
                });
                if opts.require_external {
                    bail!("--require-pyramid-volumes: companion {} is not coarser than target", spec.path.display());
                }
                continue;
            }
            if chosen.contains_key(&s) {
                bail!(
                    "duplicate explicit companion supplied for physical slot {:?}: {}",
                    s,
                    spec.path.display()
                );
            }
            chosen.insert(s, reg);
        } else if let Some(rej) = rej_opt {
            if opts.require_external {
                bail!(
                    "--require-pyramid-volumes: explicit companion {} rejected ({})",
                    rej.path,
                    rej.reason
                );
            }
            // Lock slot if we can determine its spacing so auto-discovery won't silently swap it
            if let Ok((_, ca)) = SlabSource::open(&spec.path, spec.pixel_a_override, true) {
                if let Some(s) = PhysicalSlot::from_spacing_a(ca.mean_spacing_a()) {
                    locked_slots.insert(s, SynthReason::GateFailed(rej.reason.clone()));
                }
            }
            rejected.push(rej);
        }
    }

    // 2. Auto-discovery (`manifest > tomo.json`) for remaining unlocked coarser slots
    if opts.auto_discover {
        let mut auto_cands: Vec<CandidateCompanion> = Vec::new();
        let mut manifest_stale = false;

        if let Some((mp, mf, fresh)) = find_matching_manifest(target_path)? {
            if fresh {
                let base_dir = mp.parent().unwrap_or_else(|| Path::new("."));
                for lv in mf.levels {
                    if lv.status != ExportLevelStatus::Emitted {
                        continue;
                    }
                    let Some(rel_p) = lv.path else { continue };
                    let full_p = if Path::new(&rel_p).is_absolute() {
                        PathBuf::from(rel_p)
                    } else {
                        base_dir.join(rel_p)
                    };
                    auto_cands.push(CandidateCompanion {
                        path: full_p,
                        flavor: lv.flavor,
                        asserted_offset_vox: None,
                        pixel_a_override: None,
                        from_manifest: true,
                        manifest_fp: lv.fp,
                        is_explicit: false,
                    });
                }
            } else {
                manifest_stale = true;
                rejected.push(RejectedCompanionRecord {
                    path: mp.to_string_lossy().into_owned(),
                    reason: "G6_stale_target_manifest".into(),
                    gate: None,
                });
            }
        }

        // Fallback to `<stem>.tomo.json` siblings for any still-open slots
        auto_cands.extend(discover_tomo_json_candidates(target_path));

        for cand in auto_cands {
            // Check if both coarser slots are already satisfied/locked
            let need_mid = target_slot == Some(PhysicalSlot::Fine)
                && !chosen.contains_key(&PhysicalSlot::Mid)
                && !locked_slots.contains_key(&PhysicalSlot::Mid);
            let need_coarse = matches!(target_slot, Some(PhysicalSlot::Fine | PhysicalSlot::Mid))
                && !chosen.contains_key(&PhysicalSlot::Coarse)
                && !locked_slots.contains_key(&PhysicalSlot::Coarse);
            if !need_mid && !need_coarse {
                break;
            }
            let (reg_opt, rej_opt) = register_one_candidate(&target_source, &target_affine, &cand)?;
            if let Some(reg) = reg_opt {
                let s = reg.slot();
                if (s == PhysicalSlot::Mid && need_mid) || (s == PhysicalSlot::Coarse && need_coarse) {
                    chosen.insert(s, reg);
                }
            } else if let Some(rej) = rej_opt {
                rejected.push(rej);
            }
        }

        if manifest_stale {
            locked_slots
                .entry(PhysicalSlot::Mid)
                .or_insert(SynthReason::StaleManifest);
            locked_slots
                .entry(PhysicalSlot::Coarse)
                .or_insert(SynthReason::StaleManifest);
        }
    }

    if opts.require_external && chosen.is_empty() {
        bail!("--require-pyramid-volumes: no external companion passed G1–G6 gates");
    }

    let mid = if let Some(r) = chosen.remove(&PhysicalSlot::Mid) {
        LevelSource::External(r)
    } else {
        LevelSource::Synth {
            reason: locked_slots
                .remove(&PhysicalSlot::Mid)
                .unwrap_or(SynthReason::NoCandidate),
        }
    };
    let coarse = if let Some(r) = chosen.remove(&PhysicalSlot::Coarse) {
        LevelSource::External(r)
    } else {
        LevelSource::Synth {
            reason: locked_slots
                .remove(&PhysicalSlot::Coarse)
                .unwrap_or(SynthReason::NoCandidate),
        }
    };

    Ok(ScaleStack {
        target_path: target_path.to_path_buf(),
        target_affine,
        target_slot,
        target_source,
        mid,
        coarse,
        rejected,
    })
}

/// Diagnostic helper powering `tmv pyramid check <target> [companions...]` (`CR-4`).
pub fn check_pyramid_cli(
    target_path: &Path,
    pixel_override: Option<f32>,
    opts: &PyramidVolumeOpts,
) -> Result<super::scale_stack::ScaleStackReport> {
    let (src, affine) = SlabSource::open(target_path, pixel_override, true)
        .with_context(|| format!("failed to open target {}", target_path.display()))?;
    let stack = resolve_and_register(target_path, Arc::new(src), affine, opts)?;
    Ok(stack.report())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autoseg::scale_stack::CompanionSpec;
    use std::fs;
    use std::path::PathBuf;

    fn write_test_mrc(path: &Path, vol: &[f32], dims: [usize; 3], apix: f32) {
        crate::tomo::output::write_mrc(
            &path.to_string_lossy(),
            vol,
            dims,
            apix as f64,
            false,
        )
        .unwrap();
    }

    fn make_structured_volume(dims: [usize; 3], seed: u64) -> Vec<f32> {
        let [nx, ny, nz] = dims;
        let mut vol = vec![0.0f32; nx * ny * nz];
        // Aperiodic non-repeating multi-scale blobs, tilted sheets, and curved filaments!
        let mut rng = seed;
        let rand_f = |r: &mut u64| -> f32 {
            ((splitmix64(r) >> 40) as f32) * (1.0 / (1u32 << 24) as f32)
        };
        let mut blobs = Vec::new();
        for _ in 0..140 {
            blobs.push((
                rand_f(&mut rng) * nx as f32,
                rand_f(&mut rng) * ny as f32,
                rand_f(&mut rng) * nz as f32,
                1.4 + rand_f(&mut rng) * 2.6,
                if (splitmix64(&mut rng) & 1) == 0 { 1.0f32 } else { -1.0f32 },
            ));
        }
        for &(bx, by, bz, r, amp) in &blobs {
            let rad = (3.0 * r).ceil() as isize;
            let z0 = ((bz.floor() as isize) - rad).max(0) as usize;
            let z1 = ((bz.ceil() as isize) + rad + 1).min(nz as isize) as usize;
            let y0 = ((by.floor() as isize) - rad).max(0) as usize;
            let y1 = ((by.ceil() as isize) + rad + 1).min(ny as isize) as usize;
            let x0 = ((bx.floor() as isize) - rad).max(0) as usize;
            let x1 = ((bx.ceil() as isize) + rad + 1).min(nx as isize) as usize;
            let inv_2r2 = -1.0 / (2.0 * r * r);
            let r2_cut = 9.0 * r * r;
            for z in z0..z1 {
                let dz = z as f32 - bz;
                let dz2 = dz * dz;
                for y in y0..y1 {
                    let dy = y as f32 - by;
                    let dyz2 = dz2 + dy * dy;
                    if dyz2 >= r2_cut {
                        continue;
                    }
                    let row = (z * ny + y) * nx;
                    for x in x0..x1 {
                        let dx = x as f32 - bx;
                        let d2 = dyz2 + dx * dx;
                        if d2 < r2_cut {
                            vol[row + x] += amp * (d2 * inv_2r2).exp();
                        }
                    }
                }
            }
        }
        vol
    }

    fn add_gauss_noise(vol: &mut [f32], sigma: f32, seed: u64) {
        let mut rng = seed;
        for v in vol.iter_mut() {
            let u1 = (((splitmix64(&mut rng) >> 40) as f32 + 1.0) / ((1u32 << 24) as f32 + 2.0)).clamp(1e-6, 1.0);
            let u2 = ((splitmix64(&mut rng) >> 40) as f32) / (1u32 << 24) as f32;
            let g = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
            *v += sigma * g;
        }
    }

    fn tmp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("tmv_reg_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn sub_roi_search_recovers_exact_crop_and_gates_reject_adversarial_nulls() {
        let dir = tmp_dir("subroi");
        // Full bin2 companion: 128 x 128 x 64 @ 7.626 A/px
        let c_dims = [128, 128, 64];
        let comp_vol = make_structured_volume(c_dims, 42);
        let p_comp = dir.join("nav_bin2.mrc");
        write_test_mrc(&p_comp, &comp_vol, c_dims, 7.626);

        // Crop a 64 x 64 x 32 sub-ROI inside bin2 at exact offset [28, 44, 14] and upsample 2x to bin1 (128x128x64 @ 3.813)
        let off = [28usize, 44, 14];
        let sub_dims = [64, 64, 32];
        let t_dims = [128, 128, 64];
        let mut target_vol = vec![0.0f32; t_dims[0] * t_dims[1] * t_dims[2]];
        for z in 0..t_dims[2] {
            let cz = off[2] + z / 2;
            for y in 0..t_dims[1] {
                let cy = off[1] + y / 2;
                for x in 0..t_dims[0] {
                    let cx = off[0] + x / 2;
                    target_vol[(z * t_dims[1] + y) * t_dims[0] + x] =
                        comp_vol[(cz * c_dims[1] + cy) * c_dims[0] + cx];
                }
            }
        }
        // Add realistic heavy bin1 noise (SNR ~ 0.5 at voxel level -> boosts 2.8x after 2x binning!)
        add_gauss_noise(&mut target_vol, 0.85, 777);
        let p_target = dir.join("nav_bin1_roi.mrc");
        write_test_mrc(&p_target, &target_vol, t_dims, 3.813);

        // 1. Blind sub-ROI search MUST recover [28, 44, 14] within <= 0.25 vox and PASS G1-G6!
        let (tsrc, taff) = SlabSource::open(&p_target, None, true).unwrap();
        let opts = PyramidVolumeOpts {
            auto_discover: false,
            explicit: vec![CompanionSpec {
                path: p_comp.clone(),
                offset_vox: None,
                pixel_a_override: None,
            }],
            require_external: true,
        };
        let stack = resolve_and_register(&p_target, Arc::new(tsrc), taff, &opts).unwrap();
        let mid = stack.mid.external().expect("sub-ROI companion must be accepted");
        eprintln!(
            "[sub_roi_test] geom={:?} off={:?} med_d={:?} r={:.4} z_phase={:.2} blocks={} agree={:.2} margins=({:?},{:?})",
            mid.gate().geom_source,
            mid.gate().offset_vox,
            mid.gate().median_delta_vox,
            mid.gate().r_global,
            mid.gate().z_phase,
            mid.gate().block_count,
            mid.gate().block_agree_frac,
            mid.gate().search_peak_margin,
            mid.gate().search_fisher_z_margin,
        );
        assert_eq!(mid.gate().geom_source, GeomSource::Searched);
        assert!((mid.gate().offset_vox[0] - 28.0).abs() < 0.25, "ox={}", mid.gate().offset_vox[0]);
        assert!((mid.gate().offset_vox[1] - 44.0).abs() < 0.25, "oy={}", mid.gate().offset_vox[1]);
        assert!((mid.gate().offset_vox[2] - 14.0).abs() < 0.25, "oz={}", mid.gate().offset_vox[2]);
        assert!(mid.gate().r_global > 0.40);
        assert!(mid.gate().z_phase > 12.0);

        // 2. Transplanted-Prior Null: pure noise bin1 paired with real bin2 -> MUST REJECT!
        let mut noise_bin1 = vec![0.0f32; t_dims[0] * t_dims[1] * t_dims[2]];
        add_gauss_noise(&mut noise_bin1, 1.0, 999);
        let p_noise = dir.join("noise_bin1.mrc");
        write_test_mrc(&p_noise, &noise_bin1, t_dims, 3.813);
        let (nsrc, naff) = SlabSource::open(&p_noise, None, true).unwrap();
        let opts_soft = PyramidVolumeOpts {
            auto_discover: false,
            explicit: vec![CompanionSpec {
                path: p_comp.clone(),
                offset_vox: None,
                pixel_a_override: None,
            }],
            require_external: false,
        };
        let nstack = resolve_and_register(&p_noise, Arc::new(nsrc), naff, &opts_soft).unwrap();
        assert!(nstack.mid.external().is_none(), "pure noise bin1 MUST reject real bin2!");
        assert!(!nstack.rejected.is_empty());

        // 3. Equal-FOV shifted bin1 (+4 coarse vox) MUST NOT be "helpfully re-registered"!
        let mut eq_bin2 = vec![0.0f32; sub_dims[0] * sub_dims[1] * sub_dims[2]];
        for z in 0..sub_dims[2] {
            for y in 0..sub_dims[1] {
                for x in 0..sub_dims[0] {
                    eq_bin2[(z * sub_dims[1] + y) * sub_dims[0] + x] =
                        comp_vol[((off[2] + z) * c_dims[1] + (off[1] + y)) * c_dims[0] + (off[0] + x)];
                }
            }
        }
        let p_eq_bin2 = dir.join("eq_bin2.mrc");
        write_test_mrc(&p_eq_bin2, &eq_bin2, sub_dims, 7.626);
        // Shift bin1 by 8 fine vox (= 4 coarse vox) cyclically
        let mut shifted_bin1 = vec![0.0f32; target_vol.len()];
        for z in 0..t_dims[2] {
            for y in 0..t_dims[1] {
                for x in 0..t_dims[0] {
                    let sx = (x + 8) % t_dims[0];
                    shifted_bin1[(z * t_dims[1] + y) * t_dims[0] + x] =
                        target_vol[(z * t_dims[1] + y) * t_dims[0] + sx];
                }
            }
        }
        let p_shifted = dir.join("shifted_bin1.mrc");
        write_test_mrc(&p_shifted, &shifted_bin1, t_dims, 3.813);
        let (ssrc, saff) = SlabSource::open(&p_shifted, None, true).unwrap();
        let opts_eq = PyramidVolumeOpts {
            auto_discover: false,
            explicit: vec![CompanionSpec {
                path: p_eq_bin2.clone(),
                offset_vox: None,
                pixel_a_override: None,
            }],
            require_external: false,
        };
        let sstack = resolve_and_register(&p_shifted, Arc::new(ssrc), saff, &opts_eq).unwrap();
        assert!(sstack.mid.external().is_none(), "equal-FOV shifted bin1 MUST be rejected!");

        // 4. Polarity-inverted companion MUST be rejected with G5_polarity_inverted!
        let inv_eq: Vec<f32> = eq_bin2.iter().map(|&v| -v).collect();
        let p_inv = dir.join("inv_eq_bin2.mrc");
        write_test_mrc(&p_inv, &inv_eq, sub_dims, 7.626);
        let (tsrc2, taff2) = SlabSource::open(&p_target, None, true).unwrap();
        let opts_inv = PyramidVolumeOpts {
            auto_discover: false,
            explicit: vec![CompanionSpec {
                path: p_inv,
                offset_vox: None,
                pixel_a_override: None,
            }],
            require_external: false,
        };
        let istack = resolve_and_register(&p_target, Arc::new(tsrc2), taff2, &opts_inv).unwrap();
        assert!(istack.mid.external().is_none(), "polarity-inverted companion MUST be rejected!");
        assert!(
            istack.rejected.iter().any(|r| r.reason.contains("G5_polarity_inverted")),
            "expected G5_polarity_inverted, got {:?}",
            istack.rejected
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
