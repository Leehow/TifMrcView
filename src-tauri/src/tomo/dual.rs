//! Dual-axis electron tomography support: automatic `a`/`b` stack pairing,
//! 3D affine registration (`Vol_B → Vol_A`, handling ~90° specimen rotation,
//! stage shift, and resin/beam shrinkage), tiled 3D Fourier-space combination
//! on the measured union `M_A ∪ M_B`, and seamless handoff to `wedge.rs` for
//! 3D missing-cone filling and Self-Wiener denoising.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::bigbuf::Buf;
use crate::fft::Fft;
use crate::wedge::SecondAxis;

use super::dataset::Dataset;

/// A verified pair of orthogonal/dual-axis tilt series (`*a.st` + `*b.st`, etc.).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DualPair {
    /// Common series base name with the trailing `a`/`b` axis suffix stripped.
    pub base_name: String,
    pub axis_a: PathBuf,
    pub axis_b: PathBuf,
}

/// Fitted 3D affine registration mapping Axis A centered coordinates into Axis B
/// centered coordinates: `p_b - c_b = M * [p_a - c_a, 1]`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DualRegistration {
    /// 3×4 affine matrix mapping centered Axis A voxel coordinates → centered Axis B voxel coordinates.
    pub affine_a_to_b: [[f64; 4]; 3],
    /// Measured in-plane rotation of Axis B relative to Axis A (degrees, typically ~±90°).
    pub azimuth_deg: f64,
    /// Center translation `(dx, dy, dz)` in Axis A voxels.
    pub shift_xyz: [f64; 3],
    /// Mean in-plane scale factor (`~1.0`, captures magnification/shrinkage drift).
    pub scale_xy: f64,
    /// Mean normalized cross-correlation across inlier 3D patches (or coarse 2D projection fallback).
    pub ncc: f64,
    /// Number of inlier 3D patches used in the affine fit (0 if coarse rigid fallback).
    pub inliers: usize,
    /// RMS 3D patch residual in voxels after fitting `affine_a_to_b`.
    pub rms_voxels: f64,
}

/// Splits a tilt-series stem into `(base_name, 'a' | 'b')` for standard IMOD /
/// SerialEM dual-axis naming conventions (`foo3a`, `foo_a`, `foo-a`, case-insensitive).
pub fn split_axis_suffix(stem: &str) -> Option<(String, char)> {
    let bytes = stem.as_bytes();
    if bytes.len() < 2 {
        return None;
    }
    let last = (*bytes.last()? as char).to_ascii_lowercase();
    if last != 'a' && last != 'b' {
        return None;
    }
    let prefix = &stem[..stem.len() - 1];
    if let Some(base) = prefix.strip_suffix(['_', '-']) {
        if !base.is_empty() {
            return Some((base.to_string(), last));
        }
        return None;
    }
    // Classic IMOD naming such as `B134-12L-BX034-F2-150nm-15kx-3a` (digit before `a`/`b`).
    let prev = prefix.chars().last()?;
    if prev.is_ascii_digit() {
        return Some((prefix.to_string(), last));
    }
    None
}

/// Quick check whether a candidate stack file has tilt angles (external `.rawtlt`/`.tlt`/`.mdoc`
/// or embedded SerialEM extended header) and returns `(width, height, n_tilts, pixel_a)`.
fn probe_tilt_stack(path: &Path) -> Option<(usize, usize, usize, Option<f64>)> {
    if !path.is_file() || crate::project_dirs::is_helper(path) {
        return None;
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if !matches!(ext.as_str(), "st" | "mrc" | "mrcs") {
        return None;
    }
    // Fast path: embedded SerialEM header (reads only header + ext header, < 0.2 ms).
    if let Some(h) = crate::formats::mrc::read_tilt_header(path) {
        if h.angles.len() == h.sections && h.angles.len() >= 10 {
            return Some((h.width, h.height, h.sections, h.pixel_a));
        }
    }
    // Fallback: external `.rawtlt` / `.tlt` / `.mdoc` beside the stack.
    let has_ext_angles = ["rawtlt", "tlt", "mdoc"].iter().any(|e| path.with_extension(e).exists())
        || Path::new(&format!("{}.mdoc", path.display())).exists();
    if !has_ext_angles {
        return None;
    }
    let img = super::pipeline::open(path.to_str()?).ok()?;
    let info = img.info();
    if info.size_z < 10 {
        return None;
    }
    let meta = super::geometry::metadata(path.to_str()?, info.size_z).ok()?;
    if meta.angles.len() != info.size_z {
        return None;
    }
    let px = info.pixel_size.map(|_| crate::align::pixel_a(info)).or(meta.pixel_a);
    Some((info.width, info.height, info.size_z, px))
}

/// Checks whether `path` belongs to a valid dual-axis pair in its directory,
/// returning canonical `(axis_a, axis_b)` regardless of whether `path` is Axis A or Axis B.
pub fn detect_pair(path: &Path) -> Option<DualPair> {
    let dir = path.parent()?;
    let ext = path.extension()?.to_str()?;
    let stem = path.file_stem()?.to_str()?;
    let (base, which) = split_axis_suffix(stem)?;
    let other_char = if which == 'a' { 'b' } else { 'a' };
    let sep = if stem[..stem.len() - 1].ends_with('_') {
        "_"
    } else if stem[..stem.len() - 1].ends_with('-') {
        "-"
    } else {
        ""
    };
    let partner_stem_lower = format!("{base}{sep}{other_char}");
    let partner_stem_upper = format!("{base}{sep}{}", other_char.to_ascii_uppercase());
    let mut partner = None;
    for cand_stem in [partner_stem_lower, partner_stem_upper] {
        let p = dir.join(format!("{cand_stem}.{ext}"));
        if p.is_file() {
            partner = Some(p);
            break;
        }
    }
    let partner = partner?;
    let (a_path, b_path) = if which == 'a' {
        (path.to_path_buf(), partner)
    } else {
        (partner, path.to_path_buf())
    };
    let (wa, ha, _na, pxa) = probe_tilt_stack(&a_path)?;
    let (wb, hb, _nb, pxb) = probe_tilt_stack(&b_path)?;
    if wa != wb || ha != hb {
        return None;
    }
    if let (Some(pa), Some(pb)) = (pxa, pxb) {
        if pa > 0.0 && pb > 0.0 && (pa - pb).abs() > 0.05 * pa.max(pb) {
            return None;
        }
    }
    Some(DualPair { base_name: base, axis_a: a_path, axis_b: b_path })
}

// ---- Low-level 2D/3D FFT & resampling helpers ----

fn fft2_inplace(fx: &Fft, fy: &Fft, w: usize, h: usize, re: &mut [f32], im: &mut [f32], inverse: bool) {
    if inverse {
        im.iter_mut().for_each(|v| *v = -*v);
    }
    for y in 0..h {
        let r0 = y * w;
        fx.run(&mut re[r0..r0 + w], &mut im[r0..r0 + w]);
    }
    let (mut cr, mut ci) = (vec![0f32; h], vec![0f32; h]);
    for x in 0..w {
        for y in 0..h {
            cr[y] = re[y * w + x];
            ci[y] = im[y * w + x];
        }
        fy.run(&mut cr, &mut ci);
        for y in 0..h {
            re[y * w + x] = cr[y];
            im[y * w + x] = ci[y];
        }
    }
    if inverse {
        let s = 1.0 / (w * h) as f32;
        for (r, i) in re.iter_mut().zip(im.iter_mut()) {
            *r *= s;
            *i = -*i * s;
        }
    }
}

fn fft3_rect(fx: &Fft, fy: &Fft, fz: &Fft, w: usize, h: usize, d: usize, re: &mut [f32], im: &mut [f32], inverse: bool) {
    if inverse {
        im.par_iter_mut().for_each(|v| *v = -*v);
    }
    let plane = w * h;
    re.par_chunks_mut(plane).zip(im.par_chunks_mut(plane)).for_each(|(rp, ip)| {
        for y in 0..h {
            let r0 = y * w;
            fx.run(&mut rp[r0..r0 + w], &mut ip[r0..r0 + w]);
        }
        let (mut cr, mut ci) = (vec![0f32; h], vec![0f32; h]);
        for x in 0..w {
            for y in 0..h {
                cr[y] = rp[y * w + x];
                ci[y] = ip[y * w + x];
            }
            fy.run(&mut cr, &mut ci);
            for y in 0..h {
                rp[y * w + x] = cr[y];
                ip[y * w + x] = ci[y];
            }
        }
    });
    let cols: Vec<(Vec<f32>, Vec<f32>)> = (0..plane)
        .into_par_iter()
        .map(|c| {
            let mut cr: Vec<f32> = (0..d).map(|z| re[z * plane + c]).collect();
            let mut ci: Vec<f32> = (0..d).map(|z| im[z * plane + c]).collect();
            fz.run(&mut cr, &mut ci);
            (cr, ci)
        })
        .collect();
    re.par_chunks_mut(plane).zip(im.par_chunks_mut(plane)).enumerate().for_each(|(z, (rp, ip))| {
        for c in 0..plane {
            rp[c] = cols[c].0[z];
            ip[c] = cols[c].1[z];
        }
    });
    if inverse {
        let s = 1.0 / (w * h * d) as f32;
        re.par_iter_mut().zip(im.par_iter_mut()).for_each(|(r, i)| {
            *r *= s;
            *i = -*i * s;
        });
    }
}

#[inline]
fn sample_trilinear(vol: &[f32], dims: [usize; 3], x: f64, y: f64, z: f64) -> Option<f32> {
    let [w, h, d] = dims;
    if x < 0.0 || y < 0.0 || z < 0.0 || x > (w - 1) as f64 || y > (h - 1) as f64 || z > (d - 1) as f64 {
        return None;
    }
    let x0 = (x.floor() as usize).min(w - 1);
    let y0 = (y.floor() as usize).min(h - 1);
    let z0 = (z.floor() as usize).min(d - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let z1 = (z0 + 1).min(d - 1);
    let fx = (x - x0 as f64) as f32;
    let fy = (y - y0 as f64) as f32;
    let fz = (z - z0 as f64) as f32;
    let at = |ix: usize, iy: usize, iz: usize| vol[(iz * h + iy) * w + ix];
    let c00 = at(x0, y0, z0) * (1.0 - fx) + at(x1, y0, z0) * fx;
    let c10 = at(x0, y1, z0) * (1.0 - fx) + at(x1, y1, z0) * fx;
    let c01 = at(x0, y0, z1) * (1.0 - fx) + at(x1, y0, z1) * fx;
    let c11 = at(x0, y1, z1) * (1.0 - fx) + at(x1, y1, z1) * fx;
    let c0 = c00 * (1.0 - fy) + c10 * fy;
    let c1 = c01 * (1.0 - fy) + c11 * fy;
    Some(c0 * (1.0 - fz) + c1 * fz)
}

#[inline]
fn sample_bilinear_2d(img: &[f32], w: usize, h: usize, x: f64, y: f64) -> f32 {
    if x < 0.0 || y < 0.0 || x > (w - 1) as f64 || y > (h - 1) as f64 {
        return 0.0;
    }
    let x0 = (x.floor() as usize).min(w - 1);
    let y0 = (y.floor() as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = (x - x0 as f64) as f32;
    let fy = (y - y0 as f64) as f32;
    let c0 = img[y0 * w + x0] * (1.0 - fx) + img[y0 * w + x1] * fx;
    let c1 = img[y1 * w + x0] * (1.0 - fx) + img[y1 * w + x1] * fx;
    c0 * (1.0 - fy) + c1 * fy
}

/// Central Z-slab projection downsampled into an `s × s` square, zero-mean unit-std, Hann-windowed.
fn coarse_z_proj(vol: &[f32], dims: [usize; 3], s: usize) -> Vec<f32> {
    let [w, h, d] = dims;
    let z0 = d / 5;
    let z1 = (d - z0).max(z0 + 1);
    let mut raw = vec![0.0f64; w * h];
    for z in z0..z1 {
        let sl = &vol[z * w * h..(z + 1) * w * h];
        for i in 0..w * h {
            let v = sl[i];
            if v.is_finite() {
                raw[i] += v as f64;
            }
        }
    }
    let inv_z = 1.0 / (z1 - z0) as f64;
    let mut out = vec![0.0f32; s * s];
    let sx = w as f64 / s as f64;
    let sy = h as f64 / s as f64;
    for y in 0..s {
        let y0 = ((y as f64) * sy).floor() as usize;
        let y1 = (((y + 1) as f64) * sy).ceil().min(h as f64) as usize;
        for x in 0..s {
            let x0 = ((x as f64) * sx).floor() as usize;
            let x1 = (((x + 1) as f64) * sx).ceil().min(w as f64) as usize;
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            for yy in y0..y1.max(y0 + 1) {
                for xx in x0..x1.max(x0 + 1) {
                    sum += raw[yy * w + xx];
                    cnt += 1;
                }
            }
            out[y * s + x] = (sum * inv_z / cnt.max(1) as f64) as f32;
        }
    }
    // Bandpass + normalize
    let fft = Fft::new(s);
    let mean = out.iter().map(|&v| v as f64).sum::<f64>() / (s * s) as f64;
    let mut re: Vec<f32> = out.iter().map(|&v| (v as f64 - mean) as f32).collect();
    let mut im = vec![0.0f32; s * s];
    fft2_inplace(&fft, &fft, s, s, &mut re, &mut im, false);
    let f_of = |i: usize| (if i <= s / 2 { i as f32 } else { i as f32 - s as f32 }) / s as f32;
    for y in 0..s {
        let fy = f_of(y);
        for x in 0..s {
            let fx = f_of(x);
            let r = fx.hypot(fy);
            // Smooth bandpass [0.025, 0.35] so macro shading and high-freq noise don't bias registration.
            let hp = 1.0 - (-(r / 0.025).powi(4)).exp();
            let lp = (-(r / 0.35).powi(4)).exp();
            let wgt = if r == 0.0 { 0.0 } else { hp * lp };
            re[y * s + x] *= wgt;
            im[y * s + x] *= wgt;
        }
    }
    fft2_inplace(&fft, &fft, s, s, &mut re, &mut im, true);
    let win = crate::fft::hann(s);
    for y in 0..s {
        for x in 0..s {
            re[y * s + x] *= win[x] * win[y];
        }
    }
    let m2 = re.iter().map(|&v| v as f64).sum::<f64>() / (s * s) as f64;
    let var = (re.iter().map(|&v| (v as f64 - m2).powi(2)).sum::<f64>() / (s * s) as f64).max(1e-12);
    let inv_std = 1.0 / var.sqrt();
    for v in &mut re {
        *v = ((*v as f64 - m2) * inv_std) as f32;
    }
    re
}

/// Parabolic 1D peak refinement given values at `(p-1, p, p+1)`.
#[inline]
fn parabolic_offset(vm: f64, v0: f64, vp: f64) -> f64 {
    let denom = vm - 2.0 * v0 + vp;
    if denom.abs() < 1e-12 {
        0.0
    } else {
        (0.5 * (vm - vp) / denom).clamp(-0.5, 0.5)
    }
}

/// Solves a 4×4 symmetric linear system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_4x4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for col in 0..4 {
        let mut piv = col;
        for r in col + 1..4 {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        let d = a[col][col];
        for r in col + 1..4 {
            let f = a[r][col] / d;
            for c in col..4 {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0f64; 4];
    for r in (0..4).rev() {
        let mut s = b[r];
        for c in r + 1..4 {
            s -= a[r][c] * x[c];
        }
        x[r] = s / a[r][r];
    }
    Some(x)
}

/// Automatically registers `vol_b` onto `vol_a` across full 360° in-plane rotation,
/// stage shift, Z offset, and 3D affine deformation (magnification/shear/shrinkage).
pub fn register_b_to_a(
    vol_a: &[f32],
    dims_a: [usize; 3],
    vol_b: &[f32],
    dims_b: [usize; 3],
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<DualRegistration> {
    let [wa, ha, da] = dims_a;
    let [wb, hb, db] = dims_b;
    if vol_a.len() != wa * ha * da || vol_b.len() != wb * hb * db {
        bail!("双轴配准体数据尺寸不符");
    }
    progress("双轴配准：粗搜旋转与平移", 0, 3);
    let s = 128usize;
    let pa = coarse_z_proj(vol_a, dims_a, s);
    let pb = coarse_z_proj(vol_b, dims_b, s);
    let fft = Fft::new(s);
    let mut fa_re = pa.clone();
    let mut fa_im = vec![0.0f32; s * s];
    fft2_inplace(&fft, &fft, s, s, &mut fa_re, &mut fa_im, false);

    // Search candidate rotations `phi_deg`: `pb_rot(x_a, y_a) = pb(cos*x_a + sin*y_a, -sin*x_a + cos*y_a)`.
    let eval_angles = |angles_deg: &[f64]| -> (f64, f64, f64, f64) {
        let max_shift = (s / 3) as isize;
        let c = (s as f64 - 1.0) / 2.0;
        angles_deg
            .par_iter()
            .map(|&phi_deg| {
                let (sn, cs) = phi_deg.to_radians().sin_cos();
                let mut rot = vec![0.0f32; s * s];
                for y in 0..s {
                    let ya = y as f64 - c;
                    for x in 0..s {
                        let xa = x as f64 - c;
                        let xb = cs * xa + sn * ya + c;
                        let yb = -sn * xa + cs * ya + c;
                        rot[y * s + x] = sample_bilinear_2d(&pb, s, s, xb, yb);
                    }
                }
                let mean = rot.iter().map(|&v| v as f64).sum::<f64>() / (s * s) as f64;
                let std = (rot.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / (s * s) as f64).sqrt().max(1e-6);
                let mut re: Vec<f32> = rot.iter().map(|&v| ((v as f64 - mean) / std) as f32).collect();
                let mut im = vec![0.0f32; s * s];
                let fft_loc = Fft::new(s);
                fft2_inplace(&fft_loc, &fft_loc, s, s, &mut re, &mut im, false);
                // Cross-correlation: IFFT(conj(F_a) * F_b_rot) -> peak at shift (dx, dy) where b_rot(x + dx, y + dy) ≈ a(x, y)
                let mut cr = vec![0.0f32; s * s];
                let mut ci = vec![0.0f32; s * s];
                for i in 0..s * s {
                    cr[i] = fa_re[i] * re[i] + fa_im[i] * im[i];
                    ci[i] = fa_re[i] * im[i] - fa_im[i] * re[i];
                }
                fft2_inplace(&fft_loc, &fft_loc, s, s, &mut cr, &mut ci, true);
                let inv_n = 1.0 / (s * s) as f64;
                let (mut best_v, mut best_dx, mut best_dy) = (f64::NEG_INFINITY, 0isize, 0isize);
                for dy in -max_shift..=max_shift {
                    let iy = dy.rem_euclid(s as isize) as usize;
                    for dx in -max_shift..=max_shift {
                        let ix = dx.rem_euclid(s as isize) as usize;
                        let v = cr[iy * s + ix] as f64 * inv_n;
                        if v > best_v {
                            best_v = v;
                            best_dx = dx;
                            best_dy = dy;
                        }
                    }
                }
                // Sub-pixel refinement
                let at = |dx: isize, dy: isize| cr[dy.rem_euclid(s as isize) as usize * s + dx.rem_euclid(s as isize) as usize] as f64 * inv_n;
                let sub_x = parabolic_offset(at(best_dx - 1, best_dy), best_v, at(best_dx + 1, best_dy));
                let sub_y = parabolic_offset(at(best_dx, best_dy - 1), best_v, at(best_dx, best_dy + 1));
                (best_v, phi_deg, best_dx as f64 + sub_x, best_dy as f64 + sub_y)
            })
            .reduce(|| (f64::NEG_INFINITY, 90.0, 0.0, 0.0), |a, b| if b.0 > a.0 { b } else { a })
    };

    let coarse_angles: Vec<f64> = (0..120).map(|i| i as f64 * 3.0).collect();
    let (_, phi0, _, _) = eval_angles(&coarse_angles);
    let fine_angles: Vec<f64> = (-12..=12).map(|k| phi0 + k as f64 * 0.25).collect();
    let (cc_2d, mut phi_deg, dx_s, dy_s) = eval_angles(&fine_angles);
    // Normalize phi_deg into (-180, 180]
    phi_deg = ((phi_deg + 180.0).rem_euclid(360.0)) - 180.0;
    // Convert shift from `s × s` coarse projection pixels to Axis A voxels:
    // b_rot(x_s + dx_s, y_s + dy_s) ≈ a(x_s, y_s) => b(R*(x_a + dx_a, y_a + dy_a)) ≈ a(x_a, y_a).
    let sx = wa as f64 / s as f64;
    let sy = ha as f64 / s as f64;
    let (dx_a, dy_a) = (dx_s * sx, dy_s * sy);
    let (sn0, cs0) = phi_deg.to_radians().sin_cos();
    let tx_b0 = cs0 * dx_a + sn0 * dy_a;
    let ty_b0 = -sn0 * dx_a + cs0 * dy_a;

    // Stage 2: Coarse Z-shift `dz` by correlating central subsampled 3D slabs
    progress("双轴配准：粗搜 Z 轴偏移", 1, 3);
    let (cxa, cya, cza) = ((wa - 1) as f64 / 2.0, (ha - 1) as f64 / 2.0, (da - 1) as f64 / 2.0);
    let (cxb, cyb, czb) = ((wb - 1) as f64 / 2.0, (hb - 1) as f64 / 2.0, (db - 1) as f64 / 2.0);
    let max_dz = (da.min(db) as isize / 3).clamp(4, 48);
    let step_xy = (wa.min(ha) / 48).max(1);
    let x_lo = wa / 4;
    let x_hi = wa - x_lo;
    let y_lo = ha / 4;
    let y_hi = ha - y_lo;
    let (best_dz, _dz_cc) = (-max_dz..=max_dz)
        .into_par_iter()
        .map(|dz| {
            let (mut sa, mut sb, mut sa2, mut sb2, mut sab) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let mut cnt = 0usize;
            for z in (da / 6..da - da / 6).step_by((da / 32).max(1)) {
                let zb = z as f64 - cza + dz as f64 + czb;
                if zb < 0.0 || zb > (db - 1) as f64 {
                    continue;
                }
                for y in (y_lo..y_hi).step_by(step_xy) {
                    let ya = y as f64 - cya;
                    for x in (x_lo..x_hi).step_by(step_xy) {
                        let xa = x as f64 - cxa;
                        let xb = cs0 * xa + sn0 * ya + tx_b0 + cxb;
                        let yb = -sn0 * xa + cs0 * ya + ty_b0 + cyb;
                        if let Some(vb) = sample_trilinear(vol_b, dims_b, xb, yb, zb) {
                            let va = vol_a[(z * ha + y) * wa + x];
                            if va.is_finite() && vb.is_finite() {
                                let (fa, fb) = (va as f64, vb as f64);
                                sa += fa; sb += fb; sa2 += fa * fa; sb2 += fb * fb; sab += fa * fb;
                                cnt += 1;
                            }
                        }
                    }
                }
            }
            if cnt < 64 {
                return (dz, f64::NEG_INFINITY);
            }
            let n = cnt as f64;
            let num = sab - sa * sb / n;
            let den = ((sa2 - sa * sa / n).max(1e-12) * (sb2 - sb * sb / n).max(1e-12)).sqrt();
            (dz, num / den)
        })
        .reduce(|| (0isize, f64::NEG_INFINITY), |a, b| if b.1 > a.1 { b } else { a });
    let tz_b0 = best_dz as f64;

    // Initial 3×4 affine matrix (centered Axis A → centered Axis B)
    let init_m = [
        [cs0, sn0, 0.0, tx_b0],
        [-sn0, cs0, 0.0, ty_b0],
        [0.0, 0.0, 1.0, tz_b0],
    ];

    // Stage 3: 3D subvolume patch correlation + IRLS Huber 3D affine refinement (IMOD matchvol/solvematch style)
    progress("双轴配准：三维图块精配准", 2, 3);
    let pw = if wa.min(ha) >= 128 { 64usize } else { 32usize };
    let pz = if da >= 64 { 64usize } else if da >= 32 { 32usize } else { 16usize };
    let mut centers = Vec::new();
    let margin_x = pw / 2 + 8;
    let margin_y = pw / 2 + 8;
    let margin_z = (pz / 2 + 2).min(da / 2);
    if wa > 2 * margin_x && ha > 2 * margin_y && da >= pz {
        // Locate the actual specimen Z-slab by central XY slice variance so thin sections
        // (e.g. 150 nm plastic sections) place all 3D patches squarely on real signal instead
        // of empty resin/ice above and below.
        let (x0_s, x1_s) = (wa / 5, wa - wa / 5);
        let (y0_s, y1_s) = (ha / 5, ha - ha / 5);
        let stride_xy = ((wa.max(ha)) / 128).max(1);
        let z_vars: Vec<f64> = (0..da)
            .into_par_iter()
            .map(|z| {
                let mut sum = 0.0f64;
                let mut sum2 = 0.0f64;
                let mut cnt = 0usize;
                let mut y = y0_s;
                while y < y1_s {
                    let row = (z * ha + y) * wa;
                    let mut x = x0_s;
                    while x < x1_s {
                        let v = vol_a[row + x] as f64;
                        sum += v;
                        sum2 += v * v;
                        cnt += 1;
                        x += stride_xy;
                    }
                    y += stride_xy;
                }
                if cnt == 0 {
                    0.0
                } else {
                    let m = sum / cnt as f64;
                    (sum2 / cnt as f64 - m * m).max(0.0)
                }
            })
            .collect();
        let (z_peak, v_peak) = z_vars
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, &v)| (i, v))
            .unwrap_or((da / 2, 0.0));
        let z_min_valid = margin_z.min(da.saturating_sub(1));
        let z_max_valid = da.saturating_sub(margin_z + 1).max(z_min_valid);
        let thresh = 0.25 * v_peak;
        let z_lo = z_vars.iter().position(|&v| v >= thresh).unwrap_or(z_peak).clamp(z_min_valid, z_max_valid);
        let z_hi = z_vars.iter().rposition(|&v| v >= thresh).unwrap_or(z_peak).clamp(z_lo, z_max_valid);
        let (z_positions, grid_xy): (Vec<usize>, usize) = if z_hi >= z_lo + pz / 2 {
            (vec![z_lo + (z_hi - z_lo) / 4, z_hi - (z_hi - z_lo) / 4], 4usize)
        } else {
            (vec![z_peak.clamp(z_min_valid, z_max_valid)], 5usize)
        };
        for &cz in &z_positions {
            for gy in 0..grid_xy {
                let cy = margin_y + ((ha - 2 * margin_y) * (2 * gy + 1)) / (2 * grid_xy);
                for gx in 0..grid_xy {
                    let cx = margin_x + ((wa - 2 * margin_x) * (2 * gx + 1)) / (2 * grid_xy);
                    centers.push([cx, cy, cz]);
                }
            }
        }
    }

    let win_xy = crate::fft::hann(pw);
    let win_z = crate::fft::hann(pz);
    let max_dxy = (pw / 3).min(20) as isize;
    let max_dpz = (pz / 4).min(10) as isize;
    let patch_obs: Vec<([f64; 3], [f64; 3], f64)> = centers
        .par_iter()
        .filter_map(|&[cx, cy, cz]| {
            let x0 = cx.saturating_sub(pw / 2).min(wa - pw);
            let y0 = cy.saturating_sub(pw / 2).min(ha - pw);
            let z0 = cz.saturating_sub(pz / 2).min(da - pz);
            let n3 = pw * pw * pz;
            let mut a_buf = vec![0.0f32; n3];
            let mut b_buf = vec![0.0f32; n3];
            let mut valid = 0usize;
            for kz in 0..pz {
                let za = (z0 + kz) as f64 - cza;
                for ky in 0..pw {
                    let ya = (y0 + ky) as f64 - cya;
                    for kx in 0..pw {
                        let xa = (x0 + kx) as f64 - cxa;
                        let idx = (kz * pw + ky) * pw + kx;
                        a_buf[idx] = vol_a[((z0 + kz) * ha + (y0 + ky)) * wa + (x0 + kx)];
                        let xb = init_m[0][0] * xa + init_m[0][1] * ya + init_m[0][2] * za + init_m[0][3] + cxb;
                        let yb = init_m[1][0] * xa + init_m[1][1] * ya + init_m[1][2] * za + init_m[1][3] + cyb;
                        let zb = init_m[2][0] * xa + init_m[2][1] * ya + init_m[2][2] * za + init_m[2][3] + czb;
                        if let Some(vb) = sample_trilinear(vol_b, dims_b, xb, yb, zb) {
                            b_buf[idx] = vb;
                            valid += 1;
                        }
                    }
                }
            }
            if valid < (n3 * 7) / 10 {
                return None;
            }
            let norm_win = |buf: &mut [f32]| -> bool {
                let m = buf.iter().map(|&v| v as f64).sum::<f64>() / n3 as f64;
                let v = buf.iter().map(|&x| (x as f64 - m).powi(2)).sum::<f64>() / n3 as f64;
                if v < 1e-10 {
                    return false;
                }
                let inv = 1.0 / v.sqrt();
                for kz in 0..pz {
                    let wz = win_z[kz];
                    for ky in 0..pw {
                        let wy = win_xy[ky] * wz;
                        for kx in 0..pw {
                            let idx = (kz * pw + ky) * pw + kx;
                            buf[idx] = ((buf[idx] as f64 - m) * inv) as f32 * (wy * win_xy[kx]);
                        }
                    }
                }
                true
            };
            if !norm_win(&mut a_buf) || !norm_win(&mut b_buf) {
                return None;
            }
            let (fx, fy, fz) = (Fft::new(pw), Fft::new(pw), Fft::new(pz));
            let mut ai = vec![0.0f32; n3];
            let mut bi = vec![0.0f32; n3];
            fft3_rect(&fx, &fy, &fz, pw, pw, pz, &mut a_buf, &mut ai, false);
            fft3_rect(&fx, &fy, &fz, pw, pw, pz, &mut b_buf, &mut bi, false);
            let mut cr = vec![0.0f32; n3];
            let mut ci = vec![0.0f32; n3];
            for i in 0..n3 {
                cr[i] = a_buf[i] * b_buf[i] + ai[i] * bi[i];
                ci[i] = a_buf[i] * bi[i] - ai[i] * b_buf[i];
            }
            fft3_rect(&fx, &fy, &fz, pw, pw, pz, &mut cr, &mut ci, true);
            // Energy normalization of windowed patches
            let ea: f64 = a_buf.iter().zip(&ai).map(|(&r, &i)| (r as f64).powi(2) + (i as f64).powi(2)).sum::<f64>() / n3 as f64;
            let eb: f64 = b_buf.iter().zip(&bi).map(|(&r, &i)| (r as f64).powi(2) + (i as f64).powi(2)).sum::<f64>() / n3 as f64;
            let norm = (ea * eb).sqrt().max(1e-12);
            let at = |dx: isize, dy: isize, dz: isize| {
                let ix = dx.rem_euclid(pw as isize) as usize;
                let iy = dy.rem_euclid(pw as isize) as usize;
                let iz = dz.rem_euclid(pz as isize) as usize;
                cr[(iz * pw + iy) * pw + ix] as f64 / norm
            };
            let (mut bv, mut bdx, mut bdy, mut bdz) = (f64::NEG_INFINITY, 0isize, 0isize, 0isize);
            for dz in -max_dpz..=max_dpz {
                for dy in -max_dxy..=max_dxy {
                    for dx in -max_dxy..=max_dxy {
                        let v = at(dx, dy, dz);
                        if v > bv {
                            bv = v;
                            bdx = dx; bdy = dy; bdz = dz;
                        }
                    }
                }
            }
            if bv < 0.12 {
                return None;
            }
            let ddx = bdx as f64 + parabolic_offset(at(bdx - 1, bdy, bdz), bv, at(bdx + 1, bdy, bdz));
            let ddy = bdy as f64 + parabolic_offset(at(bdx, bdy - 1, bdz), bv, at(bdx, bdy + 1, bdz));
            let ddz = bdz as f64 + parabolic_offset(at(bdx, bdy, bdz - 1), bv, at(bdx, bdy, bdz + 1));
            // `b_warped(p + dp) ≈ a(p)` ⇒ true Axis B coordinate for patch center `pa` is `init_m * (pa + dp)`.
            let pa = [
                x0 as f64 + (pw as f64 - 1.0) / 2.0 - cxa,
                y0 as f64 + (pw as f64 - 1.0) / 2.0 - cya,
                z0 as f64 + (pz as f64 - 1.0) / 2.0 - cza,
            ];
            let ps = [pa[0] + ddx, pa[1] + ddy, pa[2] + ddz];
            let pb_true = [
                init_m[0][0] * ps[0] + init_m[0][1] * ps[1] + init_m[0][2] * ps[2] + init_m[0][3],
                init_m[1][0] * ps[0] + init_m[1][1] * ps[1] + init_m[1][2] * ps[2] + init_m[1][3],
                init_m[2][0] * ps[0] + init_m[2][1] * ps[1] + init_m[2][2] * ps[2] + init_m[2][3],
            ];
            Some((pa, pb_true, bv))
        })
        .collect();

    // Fit 3×4 affine with IRLS Huber weights if >= 6 valid 3D patches exist
    let mut final_m = init_m;
    let mut inliers = 0usize;
    let mut rms = 0.0f64;
    let mut mean_ncc = cc_2d;
    if patch_obs.len() >= 6 {
        let mut weights: Vec<f64> = patch_obs.iter().map(|o| o.2.max(0.05)).collect();
        let mut cand_m = init_m;
        let mut ok = true;
        for _iter in 0..4 {
            let mut ata = [[0.0f64; 4]; 4];
            let mut atb = [[0.0f64; 4]; 3];
            for (k, (pa, pb_t, _)) in patch_obs.iter().enumerate() {
                let w = weights[k];
                let x = [pa[0], pa[1], pa[2], 1.0];
                for r in 0..4 {
                    for c in 0..4 {
                        ata[r][c] += w * x[r] * x[c];
                    }
                    for axis in 0..3 {
                        atb[axis][r] += w * x[r] * pb_t[axis];
                    }
                }
            }
            // Tiny ridge stabilization toward `init_m` in case Z span is single-layer (grid_z == 1)
            let ridge = 1e-4;
            for r in 0..4 {
                ata[r][r] += ridge;
                for axis in 0..3 {
                    atb[axis][r] += ridge * init_m[axis][r];
                }
            }
            ok = true;
            for axis in 0..3 {
                if let Some(sol) = solve_4x4(ata, atb[axis]) {
                    cand_m[axis] = sol;
                } else {
                    ok = false;
                }
            }
            if !ok {
                break;
            }
            // Compute residuals & Huber reweighting
            let mut res: Vec<f64> = patch_obs
                .iter()
                .map(|(pa, pb_t, _)| {
                    let pred = [
                        cand_m[0][0] * pa[0] + cand_m[0][1] * pa[1] + cand_m[0][2] * pa[2] + cand_m[0][3],
                        cand_m[1][0] * pa[0] + cand_m[1][1] * pa[1] + cand_m[1][2] * pa[2] + cand_m[1][3],
                        cand_m[2][0] * pa[0] + cand_m[2][1] * pa[1] + cand_m[2][2] * pa[2] + cand_m[2][3],
                    ];
                    ((pred[0] - pb_t[0]).powi(2) + (pred[1] - pb_t[1]).powi(2) + (pred[2] - pb_t[2]).powi(2)).sqrt()
                })
                .collect();
            let mut sorted = res.clone();
            sorted.sort_by(f64::total_cmp);
            let med = sorted[sorted.len() / 2].max(0.5);
            let cut = 2.0 * med;
            for (k, &r) in res.iter().enumerate() {
                let base_w = patch_obs[k].2.max(0.05);
                weights[k] = if r <= cut { base_w } else { base_w * (cut / r) };
            }
            let _ = &mut res;
        }
        // Sanity check: determinant of 3×3 linear part must stay near 1.0 (0.75..1.35)
        if ok {
            let det = cand_m[0][0] * (cand_m[1][1] * cand_m[2][2] - cand_m[1][2] * cand_m[2][1])
                - cand_m[0][1] * (cand_m[1][0] * cand_m[2][2] - cand_m[1][2] * cand_m[2][0])
                + cand_m[0][2] * (cand_m[1][0] * cand_m[2][1] - cand_m[1][1] * cand_m[2][0]);
            if (0.75..=1.35).contains(&det) {
                final_m = cand_m;
                let mut sq_sum = 0.0;
                let mut ncc_sum = 0.0;
                for (pa, pb_t, cc) in &patch_obs {
                    let pred = [
                        final_m[0][0] * pa[0] + final_m[0][1] * pa[1] + final_m[0][2] * pa[2] + final_m[0][3],
                        final_m[1][0] * pa[0] + final_m[1][1] * pa[1] + final_m[1][2] * pa[2] + final_m[1][3],
                        final_m[2][0] * pa[0] + final_m[2][1] * pa[1] + final_m[2][2] * pa[2] + final_m[2][3],
                    ];
                    let r2 = (pred[0] - pb_t[0]).powi(2) + (pred[1] - pb_t[1]).powi(2) + (pred[2] - pb_t[2]).powi(2);
                    if r2.sqrt() <= 4.0 {
                        sq_sum += r2;
                        ncc_sum += *cc;
                        inliers += 1;
                    }
                }
                if inliers > 0 {
                    rms = (sq_sum / inliers as f64).sqrt();
                    mean_ncc = ncc_sum / inliers as f64;
                }
            }
        }
    }

    let azimuth_deg = final_m[0][1].atan2(final_m[0][0]).to_degrees();
    let scale_xy = 0.5 * (final_m[0][0].hypot(final_m[0][1]) + final_m[1][0].hypot(final_m[1][1]));
    progress("双轴配准：完成", 3, 3);
    eprintln!(
        "dual_axis register: azimuth={azimuth_deg:+.2}° shift=({:+.1},{:+.1},{:+.1}) scale_xy={scale_xy:.4} inliers={inliers}/{} rms={rms:.2}px ncc={mean_ncc:.3} (coarse_2d={cc_2d:.3})",
        final_m[0][3], final_m[1][3], final_m[2][3], patch_obs.len()
    );
    Ok(DualRegistration {
        affine_a_to_b: final_m,
        azimuth_deg,
        shift_xyz: [final_m[0][3], final_m[1][3], final_m[2][3]],
        scale_xy,
        ncc: mean_ncc,
        inliers,
        rms_voxels: rms,
    })
}

/// Warps `vol_b` onto Axis A's exact voxel grid using `reg`, matching mean & standard deviation
/// inside the valid overlap interior, and returns `(warped_b, valid_mask_0_1)`.
pub fn warp_b_to_a(vol_a: &[f32], dims_a: [usize; 3], vol_b: &[f32], dims_b: [usize; 3], reg: &DualRegistration) -> (Buf, Buf) {
    let [wa, ha, da] = dims_a;
    let [wb, hb, db] = dims_b;
    let (cxa, cya, cza) = ((wa - 1) as f64 / 2.0, (ha - 1) as f64 / 2.0, (da - 1) as f64 / 2.0);
    let (cxb, cyb, czb) = ((wb - 1) as f64 / 2.0, (hb - 1) as f64 / 2.0, (db - 1) as f64 / 2.0);
    let m = reg.affine_a_to_b;
    let len = wa * ha * da;
    let mut warped = Buf::zeros(len);
    let mut mask = Buf::zeros(len);
    let border = 8.0f64;
    warped.par_chunks_mut(wa * ha).zip(mask.par_chunks_mut(wa * ha)).enumerate().for_each(|(z, (w_sl, m_sl))| {
        let za = z as f64 - cza;
        for y in 0..ha {
            let ya = y as f64 - cya;
            let row = y * wa;
            for x in 0..wa {
                let xa = x as f64 - cxa;
                let xb = m[0][0] * xa + m[0][1] * ya + m[0][2] * za + m[0][3] + cxb;
                let yb = m[1][0] * xa + m[1][1] * ya + m[1][2] * za + m[1][3] + cyb;
                let zb = m[2][0] * xa + m[2][1] * ya + m[2][2] * za + m[2][3] + czb;
                if let Some(v) = sample_trilinear(vol_b, dims_b, xb, yb, zb) {
                    let dx = xb.min((wb - 1) as f64 - xb);
                    let dy = yb.min((hb - 1) as f64 - yb);
                    let dz = zb.min((db - 1) as f64 - zb);
                    let edge = dx.min(dy).min(dz * 2.0);
                    let wgt = (edge / border).clamp(0.0, 1.0) as f32;
                    w_sl[row + x] = v;
                    m_sl[row + x] = wgt;
                }
            }
        }
    });
    // Match mean and standard deviation of warped Axis B to Axis A inside the valid overlap (`mask > 0.5`).
    let (sa, sb, sa2, sb2, cnt) = (0..da)
        .into_par_iter()
        .map(|z| {
            let (mut la, mut lb, mut la2, mut lb2, mut lc) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
            let off = z * wa * ha;
            for i in (0..wa * ha).step_by(2) {
                if mask[off + i] > 0.5 {
                    let va = vol_a[off + i];
                    let vb = warped[off + i];
                    if va.is_finite() && vb.is_finite() {
                        let (fa, fb) = (va as f64, vb as f64);
                        la += fa; lb += fb; la2 += fa * fa; lb2 += fb * fb; lc += 1;
                    }
                }
            }
            (la, lb, la2, lb2, lc)
        })
        .reduce(|| (0.0, 0.0, 0.0, 0.0, 0), |u, v| (u.0 + v.0, u.1 + v.1, u.2 + v.2, u.3 + v.3, u.4 + v.4));
    if cnt > 64 {
        let n = cnt as f64;
        let (ma, mb) = (sa / n, sb / n);
        let std_a = (sa2 / n - ma * ma).max(1e-12).sqrt();
        let std_b = (sb2 / n - mb * mb).max(1e-12).sqrt();
        let scale = (std_a / std_b) as f32;
        let (ma32, mb32) = (ma as f32, mb as f32);
        warped.par_iter_mut().zip(&mask[..]).for_each(|(v, &w)| {
            if w > 0.0 {
                *v = (*v - mb32) * scale + ma32;
            }
        });
    }
    warped.trim();
    mask.trim();
    (warped, mask)
}

/// Smooth C1 cosine-tapered wedge weight `[0, 1]` over `[lo, hi]` with `margin_deg` transition.
#[inline]
fn smooth_wedge_w(angle_deg: f64, lo: f64, hi: f64, margin_deg: f64) -> f64 {
    let m = margin_deg.max(1e-3);
    if angle_deg >= lo + m && angle_deg <= hi - m {
        1.0
    } else if angle_deg <= lo - m || angle_deg >= hi + m {
        0.0
    } else if angle_deg < lo + m {
        let t = ((angle_deg - (lo - m)) / (2.0 * m)).clamp(0.0, 1.0);
        0.5 - 0.5 * (std::f64::consts::PI * t).cos()
    } else {
        let t = (((hi + m) - angle_deg) / (2.0 * m)).clamp(0.0, 1.0);
        0.5 - 0.5 * (std::f64::consts::PI * t).cos()
    }
}

/// Combines aligned Axis A and registered Axis B tomograms in 3D Fourier space on
/// their union support `M_A ∪ M_B` using overlapping 3D tiles (`256×256×pz_pad`, ~128 MB peak RAM),
/// radial spectrum matching in `M_A ∩ M_B`, and smooth fallback to Axis A outside Axis B's FOV.
pub fn combine_fourier_3d(
    vol_a: &[f32],
    vol_b_reg: &[f32],
    mask_b: &[f32],
    dims: [usize; 3],
    range_a: [f32; 2],
    range_b: [f32; 2],
    azimuth_deg: f64,
) -> Buf {
    let [w, h, d] = dims;
    let len = w * h * d;
    let tile_xy = if w.max(h) <= 128 { w.max(h).next_power_of_two().max(32) } else { 256usize };
    let ov = (tile_xy / 8).clamp(8, 32);
    let step = tile_xy - 2 * ov;
    let pz = d.next_power_of_two().max(16);
    let (lo_a, hi_a) = (range_a[0] as f64, range_a[1] as f64);
    let (lo_b, hi_b) = (range_b[0] as f64, range_b[1] as f64);
    let (sa, ca) = azimuth_deg.to_radians().sin_cos();

    // Precompute 3D Fourier weights `(w_a, w_b)` for a tile of shape `(tile_xy, tile_xy, pz)`.
    let t3 = tile_xy * tile_xy * pz;
    let f_of = |i: usize, n: usize| (if i <= n / 2 { i as f64 } else { i as f64 - n as f64 }) / n as f64;
    let mut wa_tab = vec![0.0f32; t3];
    let mut wb_tab = vec![0.0f32; t3];
    let mut rbin_tab = vec![0u8; t3];
    const NBINS: usize = 32;
    wa_tab
        .par_chunks_mut(tile_xy * tile_xy)
        .zip(wb_tab.par_chunks_mut(tile_xy * tile_xy))
        .zip(rbin_tab.par_chunks_mut(tile_xy * tile_xy))
        .enumerate()
        .for_each(|(z, ((wa_p, wb_p), rb_p))| {
            let kz = f_of(z, pz);
            for y in 0..tile_xy {
                let ky = f_of(y, tile_xy);
                let row = y * tile_xy;
                for x in 0..tile_xy {
                    let kx = f_of(x, tile_xy);
                    let r = (kx * kx + ky * ky + kz * kz).sqrt();
                    rb_p[row + x] = ((r / 0.55) * NBINS as f64).floor().clamp(0.0, (NBINS - 1) as f64) as u8;
                    if r == 0.0 {
                        wa_p[row + x] = 1.0;
                        wb_p[row + x] = 1.0;
                        continue;
                    }
                    let (mut a1, mut b1) = (kx, kz);
                    if a1 < 0.0 || (a1 == 0.0 && b1 < 0.0) { (a1, b1) = (-a1, -b1); }
                    let wa = if a1 == 0.0 && b1 == 0.0 { 0.0 } else { smooth_wedge_w(b1.atan2(a1).to_degrees(), lo_a, hi_a, 3.0) };
                    let (mut a2, mut b2) = (kx * ca + ky * sa, kz);
                    if a2 < 0.0 || (a2 == 0.0 && b2 < 0.0) { (a2, b2) = (-a2, -b2); }
                    let wb = if a2 == 0.0 && b2 == 0.0 { 0.0 } else { smooth_wedge_w(b2.atan2(a2).to_degrees(), lo_b, hi_b, 3.0) };
                    wa_p[row + x] = wa as f32;
                    wb_p[row + x] = wb as f32;
                }
            }
        });

    let mut acc = Buf::zeros(len);
    let mut wsum = Buf::zeros(len);
    let (fx, fy, fz) = (Fft::new(tile_xy), Fft::new(tile_xy), Fft::new(pz));
    let mut starts_x: Vec<usize> = (0..w).step_by(step).collect();
    let mut starts_y: Vec<usize> = (0..h).step_by(step).collect();
    if starts_x.is_empty() { starts_x.push(0); }
    if starts_y.is_empty() { starts_y.push(0); }

    let blend1d = |i: usize, lo: usize, hi: usize, dim: usize| -> f32 {
        let dl = if lo == 0 { ov as f32 } else { (i as f32 + 0.5).min(ov as f32) };
        let dr = if hi == dim { ov as f32 } else { ((hi - lo) as f32 - 0.5 - i as f32).min(ov as f32) };
        let d_min = dl.min(dr).clamp(0.0, ov as f32);
        if d_min >= ov as f32 {
            1.0
        } else {
            0.5 - 0.5 * (std::f32::consts::PI * d_min / ov as f32).cos()
        }
    };

    for &y0 in &starts_y {
        let y_lo = y0.saturating_sub(ov);
        let y_hi = (y_lo + tile_xy).min(h);
        let y_lo = y_hi.saturating_sub(tile_xy);
        let th = y_hi - y_lo;
        for &x0 in &starts_x {
            let x_lo = x0.saturating_sub(ov);
            let x_hi = (x_lo + tile_xy).min(w);
            let x_lo = x_hi.saturating_sub(tile_xy);
            let tw = x_hi - x_lo;

            let mut a_re = vec![0.0f32; t3];
            let mut a_im = vec![0.0f32; t3];
            let mut b_re = vec![0.0f32; t3];
            let mut b_im = vec![0.0f32; t3];
            // Fill tile (pad with local mean on edges if volume < tile_xy or d < pz)
            let mut mean_a = 0.0f64;
            let mut cnt = 0usize;
            for z in 0..d {
                for y in 0..th {
                    let s0 = (z * h + (y_lo + y)) * w + x_lo;
                    for x in 0..tw {
                        let v = vol_a[s0 + x];
                        if v.is_finite() {
                            mean_a += v as f64;
                            cnt += 1;
                        }
                    }
                }
            }
            let ma = (mean_a / cnt.max(1) as f64) as f32;
            for z in 0..d {
                for y in 0..th {
                    let s0 = (z * h + (y_lo + y)) * w + x_lo;
                    let d0 = (z * tile_xy + y) * tile_xy;
                    for x in 0..tw {
                        let va = vol_a[s0 + x] - ma;
                        let m = mask_b[s0 + x];
                        let vb = if m > 0.0 { m * (vol_b_reg[s0 + x] - ma) + (1.0 - m) * va } else { va };
                        a_re[d0 + x] = if va.is_finite() { va } else { 0.0 };
                        b_re[d0 + x] = if vb.is_finite() { vb } else { 0.0 };
                    }
                }
            }

            fft3_rect(&fx, &fy, &fz, tile_xy, tile_xy, pz, &mut a_re, &mut a_im, false);
            fft3_rect(&fx, &fy, &fz, tile_xy, tile_xy, pz, &mut b_re, &mut b_im, false);

            // Match Axis B radial amplitude to Axis A inside the shared overlap region `wa > 0.5 && wb > 0.5`
            let mut pa_bin = [0.0f64; NBINS];
            let mut pb_bin = [0.0f64; NBINS];
            for i in 0..t3 {
                if wa_tab[i] > 0.5 && wb_tab[i] > 0.5 {
                    let bi = rbin_tab[i] as usize;
                    pa_bin[bi] += (a_re[i] as f64).powi(2) + (a_im[i] as f64).powi(2);
                    pb_bin[bi] += (b_re[i] as f64).powi(2) + (b_im[i] as f64).powi(2);
                }
            }
            let mut scale_bin = [1.0f32; NBINS];
            for bi in 0..NBINS {
                if pa_bin[bi] > 1e-12 && pb_bin[bi] > 1e-12 {
                    scale_bin[bi] = (pa_bin[bi] / pb_bin[bi]).sqrt().clamp(0.5, 2.0) as f32;
                }
            }

            a_re.par_iter_mut()
                .zip(a_im.par_iter_mut())
                .enumerate()
                .for_each(|(i, (ar, ai))| {
                    let wa = wa_tab[i];
                    let wb = wb_tab[i];
                    let sb = scale_bin[rbin_tab[i] as usize];
                    let (br, bi) = (b_re[i] * sb, b_im[i] * sb);
                    let denom = wa + wb;
                    if denom > 1e-4 {
                        *ar = (wa * *ar + wb * br) / denom;
                        *ai = (wa * *ai + wb * bi) / denom;
                    } else {
                        // Missing cone: cleanly zero out residual aliasing energy so neural missing-cone
                        // filler starts from an uncontaminated missing cone.
                        *ar = 0.0;
                        *ai = 0.0;
                    }
                });

            fft3_rect(&fx, &fy, &fz, tile_xy, tile_xy, pz, &mut a_re, &mut a_im, true);

            for z in 0..d {
                for y in 0..th {
                    let wy = blend1d(y, y_lo, y_hi, h);
                    let d0 = (z * h + (y_lo + y)) * w + x_lo;
                    let s0 = (z * tile_xy + y) * tile_xy;
                    for x in 0..tw {
                        let wgt = wy * blend1d(x, x_lo, x_hi, w);
                        acc[d0 + x] += wgt * (a_re[s0 + x] + ma);
                        wsum[d0 + x] += wgt;
                    }
                }
            }
        }
    }

    let out = Buf::from_fn(len, |i| {
        let ws = wsum[i];
        if ws > 1e-6 { acc[i] / ws } else { vol_a[i] }
    });
    out.trim();
    out
}

/// Summary returned by [`run_dual_auto`] for CLI / desktop UI integration.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DualAutoResult {
    pub path: String,
    pub raw: String,
    pub axis_a: String,
    pub axis_b: String,
    pub bin: usize,
    pub thickness: usize,
    pub registration: DualRegistration,
    pub second_axis: SecondAxis,
    pub done: Vec<String>,
    pub note: Option<String>,
    pub ms: f64,
}

/// Runs full automatic dual-axis reconstruction, registration, Fourier combination,
/// and optional 3D missing-cone filling / Self-Wiener denoising on `(ds_a, ds_b)`.
pub fn run_dual_auto(
    dev: &burn::tensor::Device,
    ds_a: &mut Dataset,
    ds_b: &mut Dataset,
    req: &super::auto::AutoReq,
    progress: super::pipeline::Progress,
) -> Result<DualAutoResult> {
    let now = std::time::Instant::now();
    let steps = req.purpose.steps();
    let img_a = super::pipeline::open(&ds_a.stack)?;
    let img_b = super::pipeline::open(&ds_b.stack)?;
    let px = req
        .pixel_a
        .or(ds_a.optics.pixel_a)
        .or_else(|| img_a.info().pixel_size.map(|_| crate::align::pixel_a(img_a.info())))
        .unwrap_or(10.0);
    let bin = match steps.bin.filter(|b| super::validate_bin(*b).is_ok()) {
        Some(b) => b,
        None => super::auto::output_bin(img_a.info().width, img_a.info().height, px, req.purpose.voxel()),
    };
    drop(img_a);
    drop(img_b);

    // Step 1: Align, estimate CTF (optional), and reconstruct each axis with independent halves
    // (movie halves if present, else alternating even/odd tilt-split halves!).
    let base_steps = super::auto::Steps {
        fine_align: steps.fine_align,
        denoise: false,
        wedge: false,
        flatten: steps.flatten,
        bin: Some(bin),
    };
    let sub_req = super::auto::AutoReq {
        pixel_a: req.pixel_a,
        purpose: super::auto::Purpose::Custom(base_steps),
        fresh: req.fresh,
        membranes: false,
    };
    progress("双轴 · 第 1/4 步：对齐并重构 A 轴", 0, 2);
    let _ra = super::auto::run(dev, ds_a, &sub_req, &|s, i, n| progress(&format!("A 轴 · {s}"), i, n))?;
    progress("双轴 · 第 1/4 步：对齐并重构 B 轴", 1, 2);
    let _rb = super::auto::run(dev, ds_b, &sub_req, &|s, i, n| progress(&format!("B 轴 · {s}"), i, n))?;

    // Reconstruct matched-thickness WBP full + even/odd halves for both Axis A and Axis B
    // so dual-axis Fourier combination has linear WBP transfer and independent noise halves.
    let a_align = ds_a.alignment.clone().context("A 轴未完成对齐")?;
    let b_align = ds_b.alignment.clone().context("B 轴未完成对齐")?;
    let a_tomo = ds_a.tomograms.iter().rev().find(|t| t.kind == "full" && t.bin == bin).cloned().context("A 轴未生成断层图")?;
    let b_tomo = ds_b.tomograms.iter().rev().find(|t| t.kind == "full" && t.bin == bin).cloned().context("B 轴未生成断层图")?;
    let thickness = a_tomo.thickness.max(b_tomo.thickness);
    let (z_off_a, y_slope_a) = a_tomo.sloped.map(|s| (s[0], s[1])).unwrap_or((a_tomo.z_offset.unwrap_or(0.0), 0.0));
    let (z_off_b, y_slope_b) = b_tomo.sloped.map(|s| (s[0], s[1])).unwrap_or((b_tomo.z_offset.unwrap_or(0.0), 0.0));

    let build_wbp_halves = |d: &mut Dataset, z_off: f64, y_slope: f64, tag_label: &str, prefix: &str| -> Result<(String, [String; 2])> {
        let phase_flip = d.ctf.as_ref().is_some_and(|c| c.tilts.iter().any(|t| !t.estimated && t.score > 0.05));
        let recon_req = super::pipeline::ReconStep {
            bin,
            params: super::recon::Params {
                method: super::recon::Method::Wbp,
                thickness,
                iterations: 1,
                lambda: 0.5,
                non_negative: false,
                filter: super::recon::Filter::Hamming,
                z_offset: z_off,
                y_slope,
                backend: "auto".into(),
            },
            halves: true,
            phase_flip,
            ctf_3d: false,
            label: Some(tag_label.to_string()),
        };
        let made = super::pipeline::reconstruct(d, &recon_req, &|s, i, n| progress(&format!("{prefix} · {s}"), i, n))?;
        if made.paths.len() < 3 {
            bail!("{prefix} 无法生成奇偶半体积");
        }
        Ok((made.paths[0].clone(), [made.paths[1].clone(), made.paths[2].clone()]))
    };

    let (a_full_p, [a_ev_p, a_od_p]) = build_wbp_halves(ds_a, z_off_a, y_slope_a, "dual_a", "A 轴")?;
    let (b_full_p, [b_ev_p, b_od_p]) = build_wbp_halves(ds_b, z_off_b, y_slope_b, "dual_b", "B 轴")?;

    // Step 2: 3D Affine Registration (B → A)
    progress("双轴 · 第 2/4 步：三维配准 B 轴到 A 轴", 0, 1);
    let (va, dims_a, px_out) = load_mrc_vol(&a_full_p)?;
    let (vb, dims_b, _) = load_mrc_vol(&b_full_p)?;
    let reg = register_b_to_a(&va, dims_a, &vb, dims_b, progress)?;

    let range_of = |a: &super::Alignment| -> [f32; 2] {
        let used: Vec<f32> = a.views.iter().filter(|v| !v.excluded).map(|v| v.refined() as f32).collect();
        [
            used.iter().copied().fold(f32::INFINITY, f32::min),
            used.iter().copied().fold(f32::NEG_INFINITY, f32::max),
        ]
    };
    let range_a = range_of(&a_align);
    let range_b = range_of(&b_align);
    let second_axis = SecondAxis {
        min_tilt: range_b[0],
        max_tilt: range_b[1],
        azimuth_deg: reg.azimuth_deg as f32,
    };

    // Step 3: Warp Axis B (full, even, odd) & Combine in 3D Fourier space on M_A ∪ M_B
    progress("双轴 · 第 3/4 步：傅立叶空间双轴合并", 0, 3);
    let (vb_reg, mask_b) = warp_b_to_a(&va, dims_a, &vb, dims_b, &reg);
    let dual_full = combine_fourier_3d(&va, &vb_reg, &mask_b, dims_a, range_a, range_b, reg.azimuth_deg);
    drop(va); drop(vb); drop(vb_reg);

    progress("双轴 · 第 3/4 步：合并双半体积 (1/2)", 1, 3);
    let (va_ev, _, _) = load_mrc_vol(&a_ev_p)?;
    let (vb_ev, _, _) = load_mrc_vol(&b_ev_p)?;
    let (vb_ev_reg, _) = warp_b_to_a(&va_ev, dims_a, &vb_ev, dims_b, &reg);
    let dual_ev = combine_fourier_3d(&va_ev, &vb_ev_reg, &mask_b, dims_a, range_a, range_b, reg.azimuth_deg);
    drop(va_ev); drop(vb_ev); drop(vb_ev_reg);

    progress("双轴 · 第 3/4 步：合并双半体积 (2/2)", 2, 3);
    let (va_od, _, _) = load_mrc_vol(&a_od_p)?;
    let (vb_od, _, _) = load_mrc_vol(&b_od_p)?;
    let (vb_od_reg, _) = warp_b_to_a(&va_od, dims_a, &vb_od, dims_b, &reg);
    let dual_od = combine_fourier_3d(&va_od, &vb_od_reg, &mask_b, dims_a, range_a, range_b, reg.azimuth_deg);
    drop(va_od); drop(vb_od); drop(vb_od_reg); drop(mask_b);

    let base_stem = detect_pair(Path::new(&ds_a.stack))
        .map(|p| p.base_name)
        .unwrap_or_else(|| {
            Path::new(&ds_a.stack)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("dual")
                .to_string()
        });
    let root = crate::project_dirs::root_of(Path::new(&ds_a.stack));
    let tomo_dir = root.join(crate::project_dirs::TOMOGRAMS);
    let clean_dir = root.join(crate::project_dirs::CLEAN);
    std::fs::create_dir_all(&tomo_dir)?;
    std::fs::create_dir_all(&clean_dir)?;
    let raw_path = tomo_dir.join(format!("{base_stem}_dual_b{bin}.mrc")).to_string_lossy().into_owned();
    let ev_path = tomo_dir.join(format!("{base_stem}_dual_b{bin}_even.mrc")).to_string_lossy().into_owned();
    let od_path = tomo_dir.join(format!("{base_stem}_dual_b{bin}_odd.mrc")).to_string_lossy().into_owned();
    super::output::write_mrc(&raw_path, &dual_full, dims_a, px_out, false)?;
    super::output::write_mrc(&ev_path, &dual_ev, dims_a, px_out, false)?;
    super::output::write_mrc(&od_path, &dual_od, dims_a, px_out, false)?;
    drop(dual_full);

    let mut done = vec!["双轴合并".to_string()];
    if steps.fine_align { done.insert(0, "精对齐".to_string()); }
    if steps.flatten { done.push("自动展平".to_string()); }
    let mut final_path = raw_path.clone();
    let mut note: Option<String> = None;

    // Step 4: Dual-Axis Missing-Cone Filling + Self-Wiener Denoising via `wedge.rs`
    if steps.wedge {
        if *dev == burn::tensor::Device::flex() && !cfg!(test) && std::env::var_os("TMV_WEDGE_ALLOW_CPU").is_none() {
            note = Some("没有可用 GPU，已跳过双轴去缺失锥（双轴合并断层图已生成）".into());
        } else {
            progress("双轴 · 第 4/4 步：去缺失锥与降噪", 0, 1);
            let tilts_a: Vec<f32> = a_align.views.iter().filter(|v| !v.excluded).map(|v| v.refined() as f32).collect();
            let mut cfg = super::pipeline::halves_config(None);
            cfg.dual_axis = Some(second_axis);
            cfg.self_wiener = true;
            // Respect 3-layer CTF guard automatically via pixel size / defocus
            if px_out.is_finite() && px_out > 0.0 {
                cfg.ctf_pixel_a = px_out as f32;
            }
            let tick = |p: crate::wedge::Progress| {
                if p.iteration > p.iterations {
                    progress("双轴去缺失锥：应用", p.step, p.steps);
                } else {
                    progress(
                        &format!("双轴去缺失锥：第 {}/{} 轮", p.iteration, p.iterations),
                        (p.iteration.max(1) - 1) * p.steps + p.step,
                        p.iterations * p.steps,
                    );
                }
            };
            let res = crate::wedge::train_halves_and_apply_dual(dev, true, &dual_ev, &dual_od, dims_a, &tilts_a, &cfg, None, true, tick)?;
            let cone_path = clean_dir.join(format!("{base_stem}_dual_b{bin}_cone.mrc")).to_string_lossy().into_owned();
            super::output::write_mrc(&cone_path, &res.raw, dims_a, px_out, false)?;
            final_path = cone_path.clone();
            if let Some(wiener) = &res.wiener {
                let sw_path = clean_dir.join(format!("{base_stem}_dual_b{bin}_cone_wiener.mrc")).to_string_lossy().into_owned();
                super::output::write_mrc(&sw_path, wiener, dims_a, px_out, false)?;
                final_path = sw_path;
                done.push("Self-Wiener 降噪".into());
            }
            done.push("去缺失锥".into());
        }
    } else if steps.denoise {
        // Fast Self-Wiener / Wiener denoising directly from the independent dual-axis halves
        let deconv_path = clean_dir.join(format!("{base_stem}_dual_b{bin}_deconv.mrc")).to_string_lossy().into_owned();
        let avg = Buf::from_fn(dims_a[0] * dims_a[1] * dims_a[2], |i| 0.5 * (dual_ev[i] + dual_od[i]));
        let fsc = crate::wedge::measure_cross_half_fsc(&dual_ev, &dual_od, dims_a);
        let cleaned = if !fsc.is_empty() {
            crate::wedge::apply_self_wiener_bfactor_buf(&avg, dims_a, &fsc, 0.0, px_out as f32)
        } else {
            avg
        };
        super::output::write_mrc(&deconv_path, &cleaned, dims_a, px_out, false)?;
        final_path = deconv_path;
        done.push("双半降噪".into());
    }

    ds_a.dual_partner = Some(ds_b.stack.clone());
    ds_a.dual_registration = Some(reg.clone());
    ds_a.add_tomogram(super::dataset::Tomogram {
        path: raw_path.clone(),
        kind: "dual".into(),
        bin,
        thickness,
        method: "dual-wbp".into(),
        phase_flipped: false,
        halves: Some([ev_path, od_path]),
        look: None,
        z_offset: Some(z_off_a),
        sloped: (y_slope_a != 0.0).then_some([z_off_a, y_slope_a]),
        trust: None,
    });
    let key = match req.purpose {
        super::auto::Purpose::Survey => "survey",
        super::auto::Purpose::Sta => "sta",
        _ => "display",
    };
    ds_a.made.insert(key.into(), final_path.clone());
    ds_a.made_steps.insert(key.into(), done.clone());
    ds_a.save()?;

    Ok(DualAutoResult {
        path: final_path,
        raw: raw_path,
        axis_a: ds_a.stack.clone(),
        axis_b: ds_b.stack.clone(),
        bin,
        thickness,
        registration: reg,
        second_axis,
        done,
        note,
        ms: now.elapsed().as_secs_f64() * 1e3,
    })
}

fn load_mrc_vol(path: &str) -> Result<(Buf, [usize; 3], f64)> {
    let (v, dims, px) = super::pipeline::load(path)?;
    let out: Buf = v.into();
    out.trim();
    Ok((out, dims, px))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_axis_suffix_recognizes_standard_dual_axis_names() {
        assert_eq!(split_axis_suffix("B134-12L-BX034-F2-150nm-15kx-3a"), Some(("B134-12L-BX034-F2-150nm-15kx-3".into(), 'a')));
        assert_eq!(split_axis_suffix("B134-12L-BX034-F2-150nm-15kx-3b"), Some(("B134-12L-BX034-F2-150nm-15kx-3".into(), 'b')));
        assert_eq!(split_axis_suffix("tomo_01_a"), Some(("tomo_01".into(), 'a')));
        assert_eq!(split_axis_suffix("tomo_01-B"), Some(("tomo_01".into(), 'b')));
        // Must NOT split ordinary English words ending in a/b
        assert_eq!(split_axis_suffix("lamella"), None);
        assert_eq!(split_axis_suffix("slab"), None);
    }

    #[test]
    fn register_and_combine_recover_orthogonal_rotation_shift_and_missing_wedge() {
        let dims = [64usize, 64, 32];
        let [w, h, d] = dims;
        let len = w * h * d;
        // Build an asymmetric 3D phantom with distinct blobs/filaments in X, Y, and Z
        let eval_gt = |x: f64, y: f64, z: f64| -> f32 {
            let mut v = 0.0f64;
            // Membrane sheet along Y (sharp in X-Z) + orthogonal rib along X (sharp in Y-Z)
            let blobs: [(f64, f64, f64, f64, f64, f64, f64); 5] = [
                (0.0, 4.0, 0.0, 14.0, 2.2, 2.2, 1.0),
                (-10.0, -8.0, 3.0, 2.5, 11.0, 2.5, 0.9),
                (11.0, -6.0, -4.0, 3.0, 3.0, 3.0, 1.2),
                (-6.0, 12.0, 2.0, 4.0, 3.0, 2.5, 0.8),
                (8.0, 9.0, -2.0, 2.5, 5.0, 3.0, -0.9),
            ];
            for (bx, by, bz, sx, sy, sz, amp) in blobs {
                let r2 = ((x - bx) / sx).powi(2) + ((y - by) / sy).powi(2) + ((z - bz) / sz).powi(2);
                v += amp * (-0.5 * r2).exp();
            }
            v as f32
        };
        let (cx, cy, cz) = ((w - 1) as f64 / 2.0, (h - 1) as f64 / 2.0, (d - 1) as f64 / 2.0);
        let mut gt = vec![0.0f32; len];
        let mut vol_b = vec![0.0f32; len];
        // True transform from A to B: rotate +92.0° + shift (+3.2, -2.1, +1.5)
        let phi = 92.0f64.to_radians();
        let (sn, cs) = phi.sin_cos();
        let (tx, ty, tz) = (3.2, -2.1, 1.5);
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let (xa, ya, za) = (x as f64 - cx, y as f64 - cy, z as f64 - cz);
                    gt[(z * h + y) * w + x] = eval_gt(xa, ya, za);
                    // Inverse map: given B coords (xb, yb, zb), find corresponding A coords
                    let dx = xa - tx;
                    let dy = ya - ty;
                    let dz = za - tz;
                    let ax = cs * dx - sn * dy;
                    let ay = sn * dx + cs * dy;
                    vol_b[(z * h + y) * w + x] = eval_gt(ax, ay, dz);
                }
            }
        }
        // Apply single-axis ±60° wedge to gt (Axis A) and to vol_b (Axis B in its own frame)
        let cut_single = |src: &[f32]| -> Vec<f32> {
            let mut re = src.to_vec();
            let mut im = vec![0.0f32; len];
            let (fx, fy, fz) = (Fft::new(w), Fft::new(h), Fft::new(d));
            fft3_rect(&fx, &fy, &fz, w, h, d, &mut re, &mut im, false);
            let f_of = |i: usize, n: usize| (if i <= n / 2 { i as f64 } else { i as f64 - n as f64 }) / n as f64;
            for z in 0..d {
                let kz = f_of(z, d);
                for y in 0..h {
                    for x in 0..w {
                        let kx = f_of(x, w);
                        let (mut a, mut b) = (kx, kz);
                        if a < 0.0 || (a == 0.0 && b < 0.0) { (a, b) = (-a, -b); }
                        let ang = if a == 0.0 && b == 0.0 { 0.0 } else { b.atan2(a).to_degrees() };
                        if ang.abs() > 60.0 {
                            let idx = (z * h + y) * w + x;
                            re[idx] = 0.0;
                            im[idx] = 0.0;
                        }
                    }
                }
            }
            fft3_rect(&fx, &fy, &fz, w, h, d, &mut re, &mut im, true);
            re
        };
        let vol_a = cut_single(&gt);
        let vol_b_w = cut_single(&vol_b);

        let reg = register_b_to_a(&vol_a, dims, &vol_b_w, dims, &|_, _, _| {}).unwrap();
        assert!((reg.azimuth_deg - 92.0).abs() < 1.5, "azimuth expected ~92°, got {}", reg.azimuth_deg);
        assert!((reg.shift_xyz[0] - tx).abs() < 1.0, "tx expected {tx}, got {}", reg.shift_xyz[0]);
        assert!((reg.shift_xyz[1] - ty).abs() < 1.0, "ty expected {ty}, got {}", reg.shift_xyz[1]);
        assert!((reg.shift_xyz[2] - tz).abs() < 1.0, "tz expected {tz}, got {}", reg.shift_xyz[2]);

        let (vb_reg, mask_b) = warp_b_to_a(&vol_a, dims, &vol_b_w, dims, &reg);
        let combined = combine_fourier_3d(&vol_a, &vb_reg, &mask_b, dims, [-60.0, 60.0], [-60.0, 60.0], reg.azimuth_deg);
        let corr = |u: &[f32], v: &[f32]| -> f64 {
            let (mut su, mut sv, mut su2, mut sv2, mut suv) = (0.0, 0.0, 0.0, 0.0, 0.0);
            let mut cnt = 0usize;
            for z in 4..d - 4 {
                for y in 8..h - 8 {
                    for x in 8..w - 8 {
                        let i = (z * h + y) * w + x;
                        let (a, b) = (u[i] as f64, v[i] as f64);
                        su += a; sv += b; su2 += a * a; sv2 += b * b; suv += a * b; cnt += 1;
                    }
                }
            }
            let n = cnt as f64;
            (suv - su * sv / n) / ((su2 - su * su / n) * (sv2 - sv * sv / n)).sqrt()
        };
        let c_single = corr(&vol_a, &gt);
        let c_dual = corr(&combined, &gt);
        assert!(c_dual > c_single + 0.03, "dual-axis merge must improve correlation over single-axis: dual={c_dual:.4} vs single={c_single:.4}");
    }
}
