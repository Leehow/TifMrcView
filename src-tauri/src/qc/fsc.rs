//! Independent 3D Radial FSC and Directional Conical Z-FSC with strict
//! observation-split (`HalfOrigin`) enforcement, explicit crop reporting, and
//! honest `no_crossing` handling.

use anyhow::{bail, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::artifacts::{HalfOrigin, VolumeFrame};
use crate::tomo::quality::crossing_opt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FscKind {
    Radial,
    ConicalZ,
    EquatorialXy,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FscReport {
    pub kind: FscKind,
    pub half_origin: HalfOrigin,
    pub input_dims: [usize; 3],
    pub crop_box: [usize; 3],
    pub crop_fraction: [f64; 3],
    pub pixel_a: f64,
    pub nyquist_a: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cone_half_angle_deg: Option<f64>,
    pub resolution_0143_a: Option<f64>,
    pub resolution_05_a: Option<f64>,
    pub no_crossing_0143: bool,
    pub no_crossing_05: bool,
    pub mean_fsc_score_band: f64,
    pub mean_fsc_all: f64,
    pub curve: Vec<[f64; 2]>,
}

/// Computes 3D radial, conical-Z, or equatorial-XY FSC on two co-registered half volumes.
/// Enforces:
/// 1. `half_origin.allows_resolution_fsc()` (rejects `z_interleaved` & `adjacent_shift` pseudo-halves!).
/// 2. `frame_a.check_compatible_with(frame_b)` (rejects shifted/uncalibrated volumes).
/// 3. Calibrated physical pixel size > 0 Å/px.
pub fn compute_fsc_3d(
    a: &[f32],
    b: &[f32],
    frame_a: &VolumeFrame,
    frame_b: &VolumeFrame,
    kind: FscKind,
    cone_half_angle_deg: f64,
) -> Result<FscReport> {
    if !frame_a.half_origin.allows_resolution_fsc() {
        bail!(
            "E_PSEUDO_HALVES: refusing to compute FSC resolution on `{}` split; true independent tilt/frame/manual halves are required",
            frame_a.half_origin.as_str()
        );
    }
    if !frame_b.half_origin.allows_resolution_fsc() {
        bail!(
            "E_PSEUDO_HALVES: refusing to compute FSC resolution on `{}` split; true independent tilt/frame/manual halves are required",
            frame_b.half_origin.as_str()
        );
    }
    frame_a.check_compatible_with(frame_b, "fsc_3d")?;
    if !frame_a.spacing_calibrated || frame_a.voxel_size_a[0] <= 0.0 {
        bail!("E_PIXEL_UNCALIBRATED: calibrated voxel size (Å/px) is required for FSC resolution");
    }
    let shape = frame_a.dims;
    let [w, h, z] = shape;
    if w < 8 || h < 8 || z < 8 {
        bail!("E_INVALID_ARGS: volume dims {:?} too small for 3D FSC (need >= 8 per axis)", shape);
    }
    let expected = w * h * z;
    if a.len() != expected || b.len() != expected {
        bail!("E_FRAME_MISMATCH: buffer length mismatch for dims {:?}", shape);
    }

    let pixel_a = frame_a.voxel_size_a[0];
    let pow = |n: usize| 1usize << n.ilog2();
    let (nx, ny, nz) = (pow(w), pow(h), pow(z));
    let crop = |v: &[f32]| -> Vec<f32> {
        let (x0, y0, z0) = ((w - nx) / 2, (h - ny) / 2, (z - nz) / 2);
        let mut out = Vec::with_capacity(nx * ny * nz);
        for k in 0..nz {
            for y in 0..ny {
                let at = ((z0 + k) * h + y0 + y) * w + x0;
                out.extend_from_slice(&v[at..at + nx]);
            }
        }
        let mean = out.iter().map(|&x| x as f64).sum::<f64>() / out.len().max(1) as f64;
        // Apply gentle 3D raised-cosine edge taper (10% margin) to suppress box-edge Gibbs leakage.
        let wx = taper_1d(nx);
        let wy = taper_1d(ny);
        let wz = taper_1d(nz);
        for k in 0..nz {
            let zk = wz[k];
            for y in 0..ny {
                let zyk = zk * wy[y];
                let row = (k * ny + y) * nx;
                for x in 0..nx {
                    out[row + x] = ((out[row + x] as f64 - mean) * (zyk * wx[x])) as f32;
                }
            }
        }
        out
    };

    let (fa, fb) = (fft3_local(&crop(a), [nx, ny, nz]), fft3_local(&crop(b), [nx, ny, nz]));
    let shells = nx.min(ny).min(nz) / 2;
    let mut num = vec![0f64; shells + 1];
    let mut da = vec![0f64; shells + 1];
    let mut db = vec![0f64; shells + 1];

    let cone_deg = cone_half_angle_deg.clamp(5.0, 85.0);
    let cos_cone = cone_deg.to_radians().cos();
    let sin_eq = cone_deg.to_radians().sin();
    let freq = |i: usize, n: usize| {
        let k = if i <= n / 2 { i as f64 } else { i as f64 - n as f64 };
        k / n as f64
    };

    for k in 0..nz {
        let fz = freq(k, nz);
        for y in 0..ny {
            let fy = freq(y, ny);
            for x in 0..nx {
                let fx = freq(x, nx);
                let r = (fx * fx + fy * fy + fz * fz).sqrt();
                if r <= 0.0 {
                    continue;
                }
                let pass_angle = match kind {
                    FscKind::Radial => true,
                    FscKind::ConicalZ => (fz.abs() / r) >= cos_cone,
                    FscKind::EquatorialXy => (fz.abs() / r) <= sin_eq,
                };
                if !pass_angle {
                    continue;
                }
                let s = (r * 2.0 * shells as f64).round() as usize;
                if s == 0 || s > shells {
                    continue;
                }
                let i = (k * ny + y) * nx + x;
                let (p, q) = (fa[i], fb[i]);
                num[s] += p.0 * q.0 + p.1 * q.1;
                da[s] += p.0 * p.0 + p.1 * p.1;
                db[s] += q.0 * q.0 + q.1 * q.1;
            }
        }
    }

    let curve_pairs: Vec<(f64, f64)> = (1..=shells)
        .filter_map(|s| {
            let denom = (da[s] * db[s]).sqrt();
            if denom <= 1e-30 {
                None
            } else {
                let f_inv_a = s as f64 / (2.0 * shells as f64) / pixel_a;
                Some((f_inv_a, (num[s] / denom).clamp(-1.0, 1.0)))
            }
        })
        .collect();

    let c0143 = crossing_opt(&curve_pairs, 0.143);
    let c05 = crossing_opt(&curve_pairs, 0.5);
    let (lo, hi) = crate::tomo::quality::score_band(pixel_a);
    let mean_score = crate::tomo::quality::mean_between(&curve_pairs, lo, hi);
    let mean_all = if curve_pairs.is_empty() {
        0.0
    } else {
        curve_pairs.iter().map(|c| c.1).sum::<f64>() / curve_pairs.len() as f64
    };

    Ok(FscReport {
        kind,
        half_origin: frame_a.half_origin.clone(),
        input_dims: shape,
        crop_box: [nx, ny, nz],
        crop_fraction: [
            (nx as f64 / w as f64 * 1000.0).round() / 1000.0,
            (ny as f64 / h as f64 * 1000.0).round() / 1000.0,
            (nz as f64 / z as f64 * 1000.0).round() / 1000.0,
        ],
        pixel_a,
        nyquist_a: 2.0 * pixel_a,
        cone_half_angle_deg: match kind {
            FscKind::Radial => None,
            FscKind::ConicalZ | FscKind::EquatorialXy => Some(cone_deg),
        },
        resolution_0143_a: c0143.filter(|&f| f > 1e-9).map(|f| (1.0 / f * 100.0).round() / 100.0),
        resolution_05_a: c05.filter(|&f| f > 1e-9).map(|f| (1.0 / f * 100.0).round() / 100.0),
        no_crossing_0143: c0143.is_none(),
        no_crossing_05: c05.is_none(),
        mean_fsc_score_band: (mean_score * 10000.0).round() / 10000.0,
        mean_fsc_all: (mean_all * 10000.0).round() / 10000.0,
        curve: curve_pairs
            .into_iter()
            .map(|(f, v)| [(f * 1e5).round() / 1e5, (v * 1e4).round() / 1e4])
            .collect(),
    })
}

fn taper_1d(n: usize) -> Vec<f64> {
    let margin = (n / 10).max(1);
    (0..n)
        .map(|i| {
            let d = i.min(n - 1 - i);
            if d >= margin {
                1.0
            } else {
                0.5 * (1.0 - (std::f64::consts::PI * d as f64 / margin as f64).cos())
            }
        })
        .collect()
}

fn fft3_local(v: &[f32], [nx, ny, nz]: [usize; 3]) -> Vec<(f64, f64)> {
    let mut re = v.to_vec();
    let mut im = vec![0f32; v.len()];
    let fx = crate::fft::Fft::new(nx);
    re.par_chunks_mut(nx)
        .zip(im.par_chunks_mut(nx))
        .for_each(|(r, i)| fx.run(r, i));
    let along = |re: &mut Vec<f32>,
                 im: &mut Vec<f32>,
                 n: usize,
                 stride: usize,
                 count: usize,
                 base: &(dyn Fn(usize) -> usize + Sync)| {
        let f = crate::fft::Fft::new(n);
        let lines: Vec<(Vec<f32>, Vec<f32>)> = (0..count)
            .into_par_iter()
            .map(|l| {
                let b = base(l);
                let mut r: Vec<f32> = (0..n).map(|k| re[b + k * stride]).collect();
                let mut i: Vec<f32> = (0..n).map(|k| im[b + k * stride]).collect();
                f.run(&mut r, &mut i);
                (r, i)
            })
            .collect();
        for (l, (r, i)) in lines.into_iter().enumerate() {
            let b = base(l);
            for k in 0..n {
                re[b + k * stride] = r[k];
                im[b + k * stride] = i[k];
            }
        }
    };
    along(&mut re, &mut im, ny, nx, nx * nz, &|l| (l / nx) * nx * ny + l % nx);
    if nz > 1 {
        along(&mut re, &mut im, nz, nx * ny, nx * ny, &|l| l);
    }
    re.into_iter().zip(im).map(|(r, i)| (r as f64, i as f64)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_half(dims: [usize; 3], seed: u64, noise_xy: f32, z_signal_scale: f32) -> Vec<f32> {
        let [w, h, d] = dims;
        let mut s = seed | 1;
        let mut out = vec![0.0f32; w * h * d];
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    let u = ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
                    let sig_xy = (x as f32 * 0.45).sin() * (y as f32 * 0.45).cos();
                    let sig_z = z_signal_scale * (z as f32 * 0.6).cos();
                    out[(z * h + y) * w + x] = sig_xy + sig_z + noise_xy * u;
                }
            }
        }
        out
    }

    #[test]
    fn conical_z_fsc_detects_missing_wedge_anisotropy_and_rejects_pseudo_halves() {
        let dims = [32, 32, 32];
        let mut fa = VolumeFrame::isotropic(dims, 10.0, true);
        fa.half_origin = HalfOrigin::TrueTiltSplit;
        let fb = fa.clone();

        // 1. Identical signal -> no_crossing must be true (never misreport Nyquist as crossing!).
        let sig = synthetic_half(dims, 7, 0.0, 1.0);
        let identical = compute_fsc_3d(&sig, &sig, &fa, &fb, FscKind::Radial, 20.0).unwrap();
        assert!(identical.no_crossing_0143);
        assert!(identical.resolution_0143_a.is_none());

        // 2. Anisotropic phantom: strong XY signal, zero Z signal + independent noise -> Z-cone << XY-band!
        let ha = synthetic_half(dims, 11, 2.0, 0.0);
        let hb = synthetic_half(dims, 99, 2.0, 0.0);
        let fsc_xy = compute_fsc_3d(&ha, &hb, &fa, &fb, FscKind::EquatorialXy, 20.0).unwrap();
        let fsc_z = compute_fsc_3d(&ha, &hb, &fa, &fb, FscKind::ConicalZ, 20.0).unwrap();
        assert!(
            fsc_xy.mean_fsc_all > fsc_z.mean_fsc_all + 0.05,
            "expected XY ({:.3}) > ConicalZ ({:.3})",
            fsc_xy.mean_fsc_all,
            fsc_z.mean_fsc_all
        );

        // 3. Pseudo-halves MUST be rejected!
        let mut pseudo = fa.clone();
        pseudo.half_origin = HalfOrigin::ZInterleaved;
        let err = compute_fsc_3d(&ha, &hb, &pseudo, &pseudo, FscKind::Radial, 20.0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("E_PSEUDO_HALVES"), "got: {err}");

        let mut shift = fa.clone();
        shift.half_origin = HalfOrigin::AdjacentSliceShift;
        assert!(compute_fsc_3d(&ha, &hb, &shift, &shift, FscKind::Radial, 20.0).is_err());
    }
}
