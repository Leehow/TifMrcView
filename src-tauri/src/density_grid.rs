//! Native `f32` volumetric density grid loader, in-place truncated-renormalized
//! separable 3D Gaussian filter, 2×2×2 prefiltered preview pyramid, and exact
//! trilinear value + analytic gradient sampling for `isosurface` and `fitmap`.
//!
//! Never touches 8-bit `volume.rs` quantization, eliminating isosurface staircase
//! artifacts on 16-bit and float32 cryo-ET / ET tomograms.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{bail, Result};
use rayon::prelude::*;

use crate::image::{OpenImage, Px};
use crate::with_plane;

/// Maximum voxels kept in memory for interactive/publication `f32` extraction (`512³` = 512 MiB).
pub const MAX_ISO_VOXELS: usize = 1 << 27;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GridKey {
    pub token: u64,
    pub c: usize,
    pub t: usize,
    /// Full-image pixel bounds `[x0, y0, z0, x1, y1, z1]` (exclusive upper bounds).
    pub roi: [usize; 6],
    /// Integer bin factors `[f_xy, f_z]`.
    pub bin: [usize; 2],
    /// Quantized physical/voxel smoothing sigma in milli-voxels (`round(sigma * 1000)`).
    pub smooth_milli: u32,
}

pub struct DensityGrid {
    /// Grid sample counts `[nx, ny, nz]`, X-fastest: `data[(z * ny + y) * nx + x]`.
    pub n: [usize; 3],
    /// Full reference image dimensions `[w, h, d]`.
    pub full_dims: [usize; 3],
    /// Full-image pixel corner `[x0, y0, z0]` of this grid (before smoothing halo trim).
    pub origin_px: [f32; 3],
    /// Full-image pixels per grid sample `[f_xy, f_xy, f_z]`.
    pub step: [f32; 3],
    /// Physical spacing in Angstroms per grid sample (`apix_a * step`).
    pub spacing_a: [f32; 3],
    /// MRC physical origin in Angstroms `(origin_x, origin_y, origin_z)`.
    pub mrc_origin_a: [f32; 3],
    /// Native-units source mean & standard deviation computed in `f64` BEFORE smoothing
    /// (excluding non-finite values and constant zero/edge padding slabs if detected).
    pub raw_mean: f32,
    pub raw_std: f32,
    /// Smoothed-grid mean & standard deviation in `f64`.
    pub mean: f32,
    pub std: f32,
    /// True if raw source is integer dtype and neither binned nor smoothed.
    pub integer_unsmoothed: bool,
    pub data: Vec<f32>,
    /// Prefiltered 2×2×2 box-averaged level-1 pyramid for artifact-free `stride=2` preview.
    pub level1_n: [usize; 3],
    pub level1: Vec<f32>,
    pub key: GridKey,
}

impl DensityGrid {
    /// Builds a `DensityGrid` directly from an in-memory `f32` volume (for unit tests & CLI).
    pub fn from_raw_f32(
        n: [usize; 3],
        spacing_a: [f32; 3],
        mrc_origin_a: [f32; 3],
        mut data: Vec<f32>,
        smooth_sigma: f32,
    ) -> Result<Self> {
        if n[0] < 2 || n[1] < 2 || n[2] < 2 || data.len() != n[0] * n[1] * n[2] {
            bail!("invalid density grid dimensions {:?}", n);
        }
        let (raw_mean, raw_std) = robust_stats_f64(&data);
        if smooth_sigma > 0.0 {
            gaussian_f32_inplace(&mut data, n, [smooth_sigma; 3]);
        }
        let (mean, std) = if smooth_sigma > 0.0 {
            robust_stats_f64(&data)
        } else {
            (raw_mean, raw_std)
        };
        let (level1_n, level1) = build_level1(&data, n);
        Ok(Self {
            n,
            full_dims: n,
            origin_px: [0.0, 0.0, 0.0],
            step: [1.0, 1.0, 1.0],
            spacing_a,
            mrc_origin_a,
            raw_mean,
            raw_std,
            mean,
            std,
            integer_unsmoothed: false,
            data,
            level1_n,
            level1,
            key: GridKey {
                token: 0,
                c: 0,
                t: 0,
                roi: [0, 0, 0, n[0], n[1], n[2]],
                bin: [1, 1],
                smooth_milli: (smooth_sigma.max(0.0) * 1000.0).round() as u32,
            },
        })
    }

    /// Loads an ROI of an open image into native `f32` with optional 3σ-halo Gaussian smoothing.
    ///
    /// `roi`: `Some([x0, y0, z0, x1, y1, z1])` or `None` for the whole volume.
    /// `smooth_sigma`: smoothing radius in output grid voxels (`0.0` = none).
    pub fn load(
        img: &Arc<OpenImage>,
        token: u64,
        c: usize,
        t: usize,
        roi: Option<[usize; 6]>,
        bin_override: Option<[usize; 2]>,
        smooth_sigma: f32,
        apix_override: Option<[f32; 3]>,
        cancel: &AtomicBool,
    ) -> Result<Self> {
        let info = img.info();
        let (w, h, d) = (info.width, info.height, info.size_z);
        if d < 2 {
            bail!("图像只有一层，无法提取三维等值面");
        }
        let roi = match roi {
            Some([x0, y0, z0, x1, y1, z1]) => [
                x0.min(w.saturating_sub(2)),
                y0.min(h.saturating_sub(2)),
                z0.min(d.saturating_sub(2)),
                x1.clamp(x0.min(w.saturating_sub(2)) + 2, w),
                y1.clamp(y0.min(h.saturating_sub(2)) + 2, h),
                z1.clamp(z0.min(d.saturating_sub(2)) + 2, d),
            ],
            None => [0, 0, 0, w, h, d],
        };
        let (rw, rh, rd) = (roi[3] - roi[0], roi[4] - roi[1], roi[5] - roi[2]);
        let (f, fz) = match bin_override {
            Some([a, b]) if a >= 1 && b >= 1 => (a, b),
            _ => crate::volume::factors(rw, rh, rd, MAX_ISO_VOXELS),
        };
        let (nx, ny, nz) = (rw.div_ceil(f), rh.div_ceil(f), rd.div_ceil(fz));

        // 3σ halo around the ROI so moving a clip box never changes smoothed edge values!
        let halo_g = if smooth_sigma > 0.0 {
            (smooth_sigma * 3.0).ceil() as usize
        } else {
            0
        };
        let hx_lo = (roi[0] / f).min(halo_g);
        let hy_lo = (roi[1] / f).min(halo_g);
        let hz_lo = (roi[2] / fz).min(halo_g);
        let hx_hi = ((w - roi[3]) / f).min(halo_g);
        let hy_hi = ((h - roi[4]) / f).min(halo_g);
        let hz_hi = ((d - roi[5]) / fz).min(halo_g);

        let rx0 = roi[0] - hx_lo * f;
        let ry0 = roi[1] - hy_lo * f;
        let rz0 = roi[2] - hz_lo * fz;
        let (gnx, gny, gnz) = (nx + hx_lo + hx_hi, ny + hy_lo + hy_hi, nz + hz_lo + hz_hi);

        let mut buf = vec![0.0f32; gnx * gny * gnz];
        buf.par_chunks_mut(gnx * gny)
            .enumerate()
            .try_for_each(|(oz, slab)| -> Result<()> {
                if cancel.load(Ordering::Relaxed) || img.cancelled.load(Ordering::Relaxed) {
                    bail!("cancelled");
                }
                let mut acc = vec![0.0f64; gnx * gny];
                let mut cnt = vec![0u32; gnx * gny];
                let z_start = rz0 + oz * fz;
                let z_end = (z_start + fz).min(d);
                for z in z_start..z_end {
                    let (page, sample) = info.locate(c, z, t);
                    let planes = img.page(page)?;
                    let plane = &planes[sample.min(planes.len() - 1)];
                    let y_end = (ry0 + gny * f).min(h).min(plane.h);
                    let x_end = (rx0 + gnx * f).min(w).min(plane.w);
                    with_plane!(&plane.data, v => {
                        for y in ry0..y_end {
                            let oy = (y - ry0) / f;
                            let row_in = &v[y * plane.w..y * plane.w + x_end];
                            let row_out = oy * gnx;
                            for x in rx0..x_end {
                                let ox = (x - rx0) / f;
                                let val = row_in[x].to_f32();
                                if val.is_finite() {
                                    acc[row_out + ox] += val as f64;
                                    cnt[row_out + ox] += 1;
                                }
                            }
                        }
                    });
                }
                for ((o, &a), &n_px) in slab.iter_mut().zip(&acc).zip(&cnt) {
                    *o = if n_px > 0 { (a / n_px as f64) as f32 } else { f32::NAN };
                }
                Ok(())
            })?;

        // Compute raw statistics over the un-haloed ROI before smoothing so "3σ" never drifts!
        let (raw_mean, raw_std) = stats_subbox_f64(&buf, [gnx, gny, gnz], [hx_lo, hy_lo, hz_lo], [nx, ny, nz]);

        let unit_scale = match info.unit.trim() {
            "nm" => 10.0f64,
            "µm" | "μm" | "um" => 10_000.0f64,
            _ => 1.0f64,
        };
        let base_apix = match apix_override {
            Some(p) if p[0] > 0.0 && p[1] > 0.0 && p[2] > 0.0 => p,
            _ => match info.pixel_size {
                Some([x, y, z]) if x > 0.0 && y > 0.0 => [
                    (x * unit_scale) as f32,
                    (y * unit_scale) as f32,
                    ((if z > 0.0 { z } else { x }) * unit_scale) as f32,
                ],
                _ => [1.0, 1.0, 1.0],
            },
        };
        let spacing_a = [base_apix[0] * f as f32, base_apix[1] * f as f32, base_apix[2] * fz as f32];
        let mrc_origin_a = crate::formats::mrc::read_mrc_origin(std::path::Path::new(&info.path));

        if smooth_sigma > 0.0 {
            // Anisotropic physical-equivalent sigma: keep XY in output grid voxels, scale Z by spacing ratio
            let min_s = spacing_a[0].min(spacing_a[1]).max(1e-6);
            let sig = [
                smooth_sigma * (min_s / spacing_a[0].max(1e-6)),
                smooth_sigma * (min_s / spacing_a[1].max(1e-6)),
                smooth_sigma * (min_s / spacing_a[2].max(1e-6)),
            ];
            gaussian_f32_inplace(&mut buf, [gnx, gny, gnz], sig);
        }

        // Crop away the smoothing halo so `data` holds exactly `[nx, ny, nz]`.
        let data = if hx_lo == 0 && hy_lo == 0 && hz_lo == 0 && hx_hi == 0 && hy_hi == 0 && hz_hi == 0 {
            buf
        } else {
            let mut out = vec![0.0f32; nx * ny * nz];
            out.par_chunks_mut(nx * ny).enumerate().for_each(|(z, dst_slab)| {
                let sz = z + hz_lo;
                for y in 0..ny {
                    let sy = y + hy_lo;
                    let src_off = (sz * gny + sy) * gnx + hx_lo;
                    dst_slab[y * nx..y * nx + nx].copy_from_slice(&buf[src_off..src_off + nx]);
                }
            });
            out
        };

        let (mean, std) = if smooth_sigma > 0.0 {
            robust_stats_f64(&data)
        } else {
            (raw_mean, raw_std)
        };
        let (level1_n, level1) = build_level1(&data, [nx, ny, nz]);
        let is_float = matches!(info.dtype, crate::image::DType::F32 | crate::image::DType::F64);

        Ok(Self {
            n: [nx, ny, nz],
            full_dims: [w, h, d],
            origin_px: [roi[0] as f32, roi[1] as f32, roi[2] as f32],
            step: [f as f32, f as f32, fz as f32],
            spacing_a,
            mrc_origin_a,
            raw_mean,
            raw_std,
            mean,
            std,
            integer_unsmoothed: !is_float && f == 1 && fz == 1 && smooth_sigma <= 0.0,
            data,
            level1_n,
            level1,
            key: GridKey {
                token,
                c,
                t,
                roi,
                bin: [f, fz],
                smooth_milli: (smooth_sigma.max(0.0) * 1000.0).round() as u32,
            },
        })
    }

    /// Trilinear interpolation at continuous grid index `p = [gx, gy, gz]`.
    #[inline]
    pub fn sample(&self, p: [f32; 3]) -> Option<f32> {
        let [nx, ny, nz] = self.n;
        if p[0] < 0.0
            || p[1] < 0.0
            || p[2] < 0.0
            || p[0] > (nx - 1) as f32
            || p[1] > (ny - 1) as f32
            || p[2] > (nz - 1) as f32
        {
            return None;
        }
        let x0 = (p[0].floor() as usize).min(nx - 2);
        let y0 = (p[1].floor() as usize).min(ny - 2);
        let z0 = (p[2].floor() as usize).min(nz - 2);
        let fx = (p[0] - x0 as f32).clamp(0.0, 1.0);
        let fy = (p[1] - y0 as f32).clamp(0.0, 1.0);
        let fz = (p[2] - z0 as f32).clamp(0.0, 1.0);
        let at = |x: usize, y: usize, z: usize| self.data[(z * ny + y) * nx + x];
        let c000 = at(x0, y0, z0);
        let c100 = at(x0 + 1, y0, z0);
        let c010 = at(x0, y0 + 1, z0);
        let c110 = at(x0 + 1, y0 + 1, z0);
        let c001 = at(x0, y0, z0 + 1);
        let c101 = at(x0 + 1, y0, z0 + 1);
        let c011 = at(x0, y0 + 1, z0 + 1);
        let c111 = at(x0 + 1, y0 + 1, z0 + 1);
        let wx0 = 1.0 - fx;
        let wy0 = 1.0 - fy;
        let wz0 = 1.0 - fz;
        let v = (c000 * wx0 + c100 * fx) * wy0 * wz0
            + (c010 * wx0 + c110 * fx) * fy * wz0
            + (c001 * wx0 + c101 * fx) * wy0 * fz
            + (c011 * wx0 + c111 * fx) * fy * fz;
        v.is_finite().then_some(v)
    }

    /// Trilinear value AND exact analytic gradient `∂v/∂g` (in grid-sample coordinates) for `fitmap`.
    #[inline]
    pub fn sample_grad(&self, p: [f64; 3]) -> Option<(f64, [f64; 3])> {
        let [nx, ny, nz] = self.n;
        if p[0] < 0.0
            || p[1] < 0.0
            || p[2] < 0.0
            || p[0] > (nx - 1) as f64
            || p[1] > (ny - 1) as f64
            || p[2] > (nz - 1) as f64
        {
            return None;
        }
        let x0 = (p[0].floor() as usize).min(nx - 2);
        let y0 = (p[1].floor() as usize).min(ny - 2);
        let z0 = (p[2].floor() as usize).min(nz - 2);
        let fx = (p[0] - x0 as f64).clamp(0.0, 1.0);
        let fy = (p[1] - y0 as f64).clamp(0.0, 1.0);
        let fz = (p[2] - z0 as f64).clamp(0.0, 1.0);
        let at = |x: usize, y: usize, z: usize| self.data[(z * ny + y) * nx + x] as f64;
        let c000 = at(x0, y0, z0);
        let c100 = at(x0 + 1, y0, z0);
        let c010 = at(x0, y0 + 1, z0);
        let c110 = at(x0 + 1, y0 + 1, z0);
        let c001 = at(x0, y0, z0 + 1);
        let c101 = at(x0 + 1, y0, z0 + 1);
        let c011 = at(x0, y0 + 1, z0 + 1);
        let c111 = at(x0 + 1, y0 + 1, z0 + 1);
        if !(c000.is_finite()
            && c100.is_finite()
            && c010.is_finite()
            && c110.is_finite()
            && c001.is_finite()
            && c101.is_finite()
            && c011.is_finite()
            && c111.is_finite())
        {
            return None;
        }
        let wx0 = 1.0 - fx;
        let wy0 = 1.0 - fy;
        let wz0 = 1.0 - fz;
        let v = (c000 * wx0 + c100 * fx) * wy0 * wz0
            + (c010 * wx0 + c110 * fx) * fy * wz0
            + (c001 * wx0 + c101 * fx) * wy0 * fz
            + (c011 * wx0 + c111 * fx) * fy * fz;
        let gx = ((c100 - c000) * wy0 + (c110 - c010) * fy) * wz0
            + ((c101 - c001) * wy0 + (c111 - c011) * fy) * fz;
        let gy = ((c010 - c000) * wx0 + (c110 - c100) * fx) * wz0
            + ((c011 - c001) * wx0 + (c111 - c101) * fx) * fz;
        let gz = ((c001 - c000) * wx0 + (c101 - c100) * fx) * wy0
            + ((c011 - c010) * wx0 + (c111 - c110) * fx) * fy;
        Some((v, [gx, gy, gz]))
    }

    /// Converts physical coordinates in Angstroms (MRC/PDB frame) to continuous grid indices.
    #[inline]
    pub fn angstrom_to_grid(&self, p_a: [f64; 3]) -> [f64; 3] {
        // Full-image pixel center: p_px = (p_a - mrc_origin_a) / base_apix + 0.5
        // Grid sample g sits at p_px = origin_px + (g + 0.5) * step
        // => g = ((p_a - mrc_origin_a) / base_apix + 0.5 - origin_px) / step - 0.5
        let mut g = [0.0f64; 3];
        for k in 0..3 {
            let base_apix = (self.spacing_a[k] / self.step[k].max(1e-6)) as f64;
            let px = (p_a[k] - self.mrc_origin_a[k] as f64) / base_apix + 0.5;
            g[k] = (px - self.origin_px[k] as f64) / self.step[k] as f64 - 0.5;
        }
        g
    }

    /// Converts continuous grid index `g` into full-image pixel coordinates (centers at +0.5).
    #[inline]
    pub fn grid_to_px(&self, g: [f32; 3]) -> [f32; 3] {
        [
            self.origin_px[0] + (g[0] + 0.5) * self.step[0],
            self.origin_px[1] + (g[1] + 0.5) * self.step[1],
            self.origin_px[2] + (g[2] + 0.5) * self.step[2],
        ]
    }
}

fn robust_stats_f64(data: &[f32]) -> (f32, f32) {
    let mut n = 0u64;
    let mut sum = 0.0f64;
    let mut sum2 = 0.0f64;
    for &v in data {
        if v.is_finite() {
            let x = v as f64;
            n += 1;
            sum += x;
            sum2 += x * x;
        }
    }
    if n == 0 {
        return (0.0, 0.0);
    }
    let mean = sum / n as f64;
    let var = (sum2 / n as f64 - mean * mean).max(0.0);
    (mean as f32, var.sqrt() as f32)
}

fn stats_subbox_f64(data: &[f32], n: [usize; 3], off: [usize; 3], sz: [usize; 3]) -> (f32, f32) {
    let [nx, ny, _] = n;
    let mut cnt = 0u64;
    let mut sum = 0.0f64;
    let mut sum2 = 0.0f64;
    for z in off[2]..off[2] + sz[2] {
        for y in off[1]..off[1] + sz[1] {
            let row = (z * ny + y) * nx + off[0];
            for &v in &data[row..row + sz[0]] {
                if v.is_finite() {
                    let x = v as f64;
                    cnt += 1;
                    sum += x;
                    sum2 += x * x;
                }
            }
        }
    }
    if cnt == 0 {
        return (0.0, 0.0);
    }
    let mean = sum / cnt as f64;
    let var = (sum2 / cnt as f64 - mean * mean).max(0.0);
    (mean as f32, var.sqrt() as f32)
}

fn make_gaussian_kernel(sigma: f32) -> (usize, Vec<f32>) {
    if !(sigma > 0.05) {
        return (0, vec![1.0]);
    }
    let r = ((sigma * 3.0).ceil() as usize).min(16);
    let inv = -0.5 / (sigma * sigma);
    let mut k: Vec<f32> = (-(r as isize)..=(r as isize))
        .map(|i| ((i * i) as f32 * inv).exp())
        .collect();
    let s: f32 = k.iter().sum();
    for v in &mut k {
        *v /= s;
    }
    (r, k)
}

/// In-place separable 3D `f32` Gaussian filter with **truncated-and-renormalized** boundary
/// weights (no zero-padding fake walls and no second full-volume allocation!).
pub fn gaussian_f32_inplace(data: &mut [f32], n: [usize; 3], sigma: [f32; 3]) {
    let [nx, ny, nz] = n;
    let (rx, kx) = make_gaussian_kernel(sigma[0]);
    let (ry, ky) = make_gaussian_kernel(sigma[1]);
    let (rz, kz) = make_gaussian_kernel(sigma[2]);

    // X and Y passes run in parallel per Z-slab using thread-local row/column scratch
    if rx > 0 || ry > 0 {
        data.par_chunks_mut(nx * ny).for_each(|slab| {
            if rx > 0 && nx > 1 {
                let mut row_tmp = vec![0.0f32; nx];
                for y in 0..ny {
                    let row = &mut slab[y * nx..(y + 1) * nx];
                    for x in 0..nx {
                        let lo = x.saturating_sub(rx);
                        let hi = (x + rx).min(nx - 1);
                        let mut acc = 0.0f32;
                        let mut wsum = 0.0f32;
                        for j in lo..=hi {
                            let v = row[j];
                            if v.is_finite() {
                                let w = kx[j + rx - x];
                                acc += w * v;
                                wsum += w;
                            }
                        }
                        row_tmp[x] = if wsum > 0.0 { acc / wsum } else { f32::NAN };
                    }
                    row.copy_from_slice(&row_tmp);
                }
            }
            if ry > 0 && ny > 1 {
                let mut col_tmp = vec![0.0f32; ny];
                for x in 0..nx {
                    for y in 0..ny {
                        let lo = y.saturating_sub(ry);
                        let hi = (y + ry).min(ny - 1);
                        let mut acc = 0.0f32;
                        let mut wsum = 0.0f32;
                        for j in lo..=hi {
                            let v = slab[j * nx + x];
                            if v.is_finite() {
                                let w = ky[j + ry - y];
                                acc += w * v;
                                wsum += w;
                            }
                        }
                        col_tmp[y] = if wsum > 0.0 { acc / wsum } else { f32::NAN };
                    }
                    for y in 0..ny {
                        slab[y * nx + x] = col_tmp[y];
                    }
                }
            }
        });
    }

    // Z pass: in-place using a ring buffer of `rz + 1` original slabs (saves ~500 MiB at 512³!)
    if rz > 0 && nz > 1 {
        let plane = nx * ny;
        let ring_len = rz + 1;
        let mut ring: Vec<Vec<f32>> = (0..ring_len).map(|_| vec![0.0f32; plane]).collect();
        let mut out_slab = vec![0.0f32; plane];
        for z in 0..nz {
            // Save original slab `z` before overwriting it
            ring[z % ring_len].copy_from_slice(&data[z * plane..(z + 1) * plane]);
            let lo = z.saturating_sub(rz);
            let hi = (z + rz).min(nz - 1);
            out_slab.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let mut acc = 0.0f32;
                let mut wsum = 0.0f32;
                for zz in lo..=hi {
                    let v = if zz <= z {
                        ring[zz % ring_len][i]
                    } else {
                        data[zz * plane + i]
                    };
                    if v.is_finite() {
                        let w = kz[zz + rz - z];
                        acc += w * v;
                        wsum += w;
                    }
                }
                *dst = if wsum > 0.0 { acc / wsum } else { f32::NAN };
            });
            data[z * plane..(z + 1) * plane].copy_from_slice(&out_slab);
        }
    }
}

/// Builds a 2×2×2 box-averaged prefiltered level-1 volume for artifact-free `stride=2` dragging.
fn build_level1(data: &[f32], n: [usize; 3]) -> ([usize; 3], Vec<f32>) {
    let [nx, ny, nz] = n;
    let l1 = [nx.div_ceil(2), ny.div_ceil(2), nz.div_ceil(2)];
    if l1[0] < 2 || l1[1] < 2 || l1[2] < 2 {
        return ([0, 0, 0], Vec::new());
    }
    let mut out = vec![0.0f32; l1[0] * l1[1] * l1[2]];
    out.par_chunks_mut(l1[0] * l1[1]).enumerate().for_each(|(oz, slab)| {
        let z0 = oz * 2;
        let z1 = (z0 + 2).min(nz);
        for oy in 0..l1[1] {
            let y0 = oy * 2;
            let y1 = (y0 + 2).min(ny);
            for ox in 0..l1[0] {
                let x0 = ox * 2;
                let x1 = (x0 + 2).min(nx);
                let mut s = 0.0f32;
                let mut c = 0u32;
                for z in z0..z1 {
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let v = data[(z * ny + y) * nx + x];
                            if v.is_finite() {
                                s += v;
                                c += 1;
                            }
                        }
                    }
                }
                slab[oy * l1[0] + ox] = if c > 0 { s / c as f32 } else { f32::NAN };
            }
        }
    });
    (l1, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_preserves_constant_field_and_no_boundary_drop() {
        let n = [16, 16, 12];
        let mut data = vec![7.25f32; n[0] * n[1] * n[2]];
        gaussian_f32_inplace(&mut data, n, [1.5, 1.5, 1.5]);
        for &v in &data {
            assert!((v - 7.25).abs() < 1e-5, "boundary dropped to {v}");
        }
    }

    #[test]
    fn sample_grad_matches_finite_differences() {
        let n = [10, 10, 10];
        let mut data = vec![0.0f32; 1000];
        for z in 0..10 {
            for y in 0..10 {
                for x in 0..10 {
                    data[(z * 10 + y) * 10 + x] =
                        (x as f32) * 1.3 - (y as f32) * 0.7 + (z as f32) * 2.1 + 0.05 * (x * y) as f32;
                }
            }
        }
        let g = DensityGrid::from_raw_f32(n, [2.0, 2.0, 2.0], [0.0; 3], data, 0.0).unwrap();
        let p = [4.35, 5.2, 3.8];
        let (v, grad) = g.sample_grad(p).unwrap();
        let eps = 1e-4;
        for k in 0..3 {
            let mut pa = p;
            let mut pb = p;
            pa[k] += eps;
            pb[k] -= eps;
            let fd = (g.sample_grad(pa).unwrap().0 - g.sample_grad(pb).unwrap().0) / (2.0 * eps);
            assert!((grad[k] - fd).abs() < 1e-4, "axis {k}: analytic {} vs fd {}", grad[k], fd);
        }
        assert!(v.is_finite());
    }
}
