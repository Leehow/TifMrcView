//! Zero-`mmap` memory-bounded MRC ROI streaming engine (`FileExt::read_exact_at` on Unix,
//! `seek_read` on Windows), supporting modes 0/1/2/6/12, endianness, `NSYMBT`,
//! `MAPC/MAPR/MAPS` axis permutation, `> 4 GiB` `u64` byte offsets, Z-slab + XY Morton
//! batching, and on-the-fly integer box-bin / Fourier-crop to radix-2 `n_eff³`
//! (`04_final_design.md` §4.1).

use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use rayon::prelude::*;

use super::plan::MemBudget;
use crate::spa::fourier::resample3;

/// Parsed MRC-2014 header metadata for direct positional streaming without `mmap`.
#[derive(Clone, Debug)]
pub struct MrcStreamHeader {
    pub path: PathBuf,
    /// Canonical `[nx, ny, nz]` dimensions in `(X, Y, Z)` order after axis mapping.
    pub dims: [usize; 3],
    /// Raw file storage dimensions `[nc, nr, ns]` (columns, rows, sections).
    pub raw_dims: [usize; 3],
    /// Maps canonical axis `0..3` (X, Y, Z) -> file axis `0..3` (col, row, sec).
    pub axis_to_file: [usize; 3],
    pub mode: i32,
    pub bytes_per_vox: usize,
    pub little_endian: bool,
    pub data_offset: u64,
    pub file_len: u64,
    pub apix_a: [f64; 3],
    pub origin_a: [f64; 3],
}

fn read_exact_at_file(file: &File, mut buf: &mut [u8], mut offset: u64) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        while !buf.is_empty() {
            let n = file
                .read_at(buf, offset)
                .with_context(|| format!("pread failed at offset {offset}"))?;
            if n == 0 {
                bail!("E_MRC_EOF: unexpected EOF reading at offset {offset}");
            }
            buf = &mut buf[n..];
            offset = offset.checked_add(n as u64).context("u64 offset overflow")?;
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            let n = file
                .seek_read(buf, offset)
                .with_context(|| format!("seek_read failed at offset {offset}"))?;
            if n == 0 {
                bail!("E_MRC_EOF: unexpected EOF reading at offset {offset}");
            }
            buf = &mut buf[n..];
            offset = offset.checked_add(n as u64).context("u64 offset overflow")?;
        }
        Ok(())
    }
}

/// Decodes IEEE-754 half-precision (`mode = 12`) to `f32`.
#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let mut f = frac;
            let mut e = 127 - 14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03ff;
            f32::from_bits(sign | (e << 23) | (f << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xff << 23) | (frac << 13))
    } else {
        f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (frac << 13))
    }
}

#[inline]
fn decode_scalar(bytes: &[u8], mode: i32, le: bool) -> f32 {
    match mode {
        0 => bytes[0] as i8 as f32,
        1 => {
            let b = [bytes[0], bytes[1]];
            (if le { i16::from_le_bytes(b) } else { i16::from_be_bytes(b) }) as f32
        }
        2 => {
            let b = [bytes[0], bytes[1], bytes[2], bytes[3]];
            if le { f32::from_le_bytes(b) } else { f32::from_be_bytes(b) }
        }
        6 => {
            let b = [bytes[0], bytes[1]];
            (if le { u16::from_le_bytes(b) } else { u16::from_be_bytes(b) }) as f32
        }
        12 => {
            let b = [bytes[0], bytes[1]];
            f16_to_f32(if le { u16::from_le_bytes(b) } else { u16::from_be_bytes(b) })
        }
        _ => 0.0,
    }
}

impl MrcStreamHeader {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let file = File::open(p).with_context(|| format!("cannot open MRC `{}`", p.display()))?;
        let file_len = file.metadata()?.len();
        if file_len < 1024 {
            bail!("E_MRC_HDR: `{}` is smaller than 1024 bytes", p.display());
        }
        let mut hdr = [0u8; 1024];
        read_exact_at_file(&file, &mut hdr, 0)?;

        // Detect endianness via MACHST (offset 212) with mode fallback
        let mut le = !(hdr[212] == 0x11 && hdr[213] == 0x11);
        let rd_i32 = |off: usize, little: bool| -> i32 {
            let b: [u8; 4] = hdr[off..off + 4].try_into().unwrap();
            if little { i32::from_le_bytes(b) } else { i32::from_be_bytes(b) }
        };
        let rd_f32 = |off: usize, little: bool| -> f32 {
            let b: [u8; 4] = hdr[off..off + 4].try_into().unwrap();
            if little { f32::from_le_bytes(b) } else { f32::from_be_bytes(b) }
        };
        let valid_mode = |m: i32| matches!(m, 0 | 1 | 2 | 6 | 12);
        if !valid_mode(rd_i32(12, le)) && valid_mode(rd_i32(12, !le)) {
            le = !le;
        }
        let mode = rd_i32(12, le);
        let bytes_per_vox = match mode {
            0 => 1usize,
            1 | 6 | 12 => 2usize,
            2 => 4usize,
            other => bail!("E_MRC_MODE: unsupported streaming MRC mode `{other}` in `{}`", p.display()),
        };

        let nc = rd_i32(0, le);
        let nr = rd_i32(4, le);
        let ns = rd_i32(8, le);
        if nc <= 0 || nr <= 0 || ns <= 0 {
            bail!("E_MRC_DIMS: invalid dims ({nc}, {nr}, {ns}) in `{}`", p.display());
        }
        let raw_dims = [nc as usize, nr as usize, ns as usize];

        let nsymbt = rd_i32(92, le).max(0) as u64;
        let data_offset = 1024u64.checked_add(nsymbt).context("MRC header offset overflow")?;
        let data_bytes = (raw_dims[0] as u64)
            .checked_mul(raw_dims[1] as u64)
            .and_then(|v| v.checked_mul(raw_dims[2] as u64))
            .and_then(|v| v.checked_mul(bytes_per_vox as u64))
            .context("MRC volume byte size overflow")?;
        let needed_len = data_offset.checked_add(data_bytes).context("MRC end offset overflow")?;
        if file_len < needed_len {
            bail!(
                "E_MRC_TRUNCATED: `{}` len={} < expected {}",
                p.display(),
                file_len,
                needed_len
            );
        }

        // MAPC/MAPR/MAPS at offsets 64, 68, 72 (1=X, 2=Y, 3=Z)
        let mut map = [rd_i32(64, le), rd_i32(68, le), rd_i32(72, le)];
        let valid_perm = (1..=3).all(|k| map.contains(&k));
        if !valid_perm {
            map = [1, 2, 3];
        }
        let mut axis_to_file = [0usize; 3];
        for (file_ax, &canon_1based) in map.iter().enumerate() {
            axis_to_file[(canon_1based - 1) as usize] = file_ax;
        }
        let dims = [
            raw_dims[axis_to_file[0]],
            raw_dims[axis_to_file[1]],
            raw_dims[axis_to_file[2]],
        ];

        // Pixel spacing from cella / mx (fallback 0 if unset)
        let mx = rd_i32(28, le).max(1) as f64;
        let my = rd_i32(32, le).max(1) as f64;
        let mz = rd_i32(36, le).max(1) as f64;
        let cella = [rd_f32(40, le) as f64, rd_f32(44, le) as f64, rd_f32(48, le) as f64];
        let apix_a = [
            if cella[0] > 0.0 { cella[0] / mx } else { 0.0 },
            if cella[1] > 0.0 { cella[1] / my } else { 0.0 },
            if cella[2] > 0.0 { cella[2] / mz } else { 0.0 },
        ];
        let origin_a = [rd_f32(196, le) as f64, rd_f32(200, le) as f64, rd_f32(204, le) as f64];

        Ok(Self {
            path: p.to_path_buf(),
            dims,
            raw_dims,
            axis_to_file,
            mode,
            bytes_per_vox,
            little_endian: le,
            data_offset,
            file_len,
            apix_a,
            origin_a,
        })
    }

    #[inline]
    pub fn is_canonical_xyz(&self) -> bool {
        self.axis_to_file == [0, 1, 2]
    }
}

/// Positional MRC ROI reader — NEVER uses `mmap`, keeping page cache & RSS strictly bounded.
pub struct RoiStream {
    pub hdr: MrcStreamHeader,
    file: File,
}

#[derive(Clone, Debug)]
pub struct ExtractedRoi {
    pub id: usize,
    pub box_n: usize,
    pub data: Vec<f32>,
    /// Fraction of voxels lying inside physical volume bounds `[0, 1]`.
    pub in_bounds_frac: f32,
}

#[inline]
fn morton2d(x: u32, y: u32) -> u64 {
    let mut ans = 0u64;
    for i in 0..20 {
        ans |= (((x as u64 >> i) & 1) << (2 * i)) | (((y as u64 >> i) & 1) << (2 * i + 1));
    }
    ans
}

impl RoiStream {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let hdr = MrcStreamHeader::open(&path)?;
        let file = File::open(&path)?;
        Ok(Self { hdr, file })
    }

    /// Reads a single `[x0..x0+wx, y0..y0+wy, z0..z0+wz]` sub-volume in canonical `(X, Y, Z)` order
    /// directly via positional `read_exact_at`, returning `(data, in_bounds_frac)`.
    /// Out-of-bounds voxels are filled with the in-bounds mean (zero if fully outside).
    pub fn read_roi_cube(&self, center_vox: [isize; 3], box_n: usize) -> Result<(Vec<f32>, f32)> {
        let half = (box_n / 2) as isize;
        let x0 = center_vox[0] - half;
        let y0 = center_vox[1] - half;
        let z0 = center_vox[2] - half;
        let [nx, ny, nz] = self.hdr.dims;
        let total = box_n * box_n * box_n;
        let mut out = vec![0.0f32; total];
        let mut in_mask = vec![false; total];
        let mut in_count = 0usize;
        let mut sum = 0.0f64;

        if self.hdr.is_canonical_xyz() {
            let bpv = self.hdr.bytes_per_vox;
            let gx_lo = x0.max(0) as usize;
            let gx_hi = (x0 + box_n as isize).min(nx as isize).max(0) as usize;
            let gy_lo = y0.max(0) as usize;
            let gy_hi = (y0 + box_n as isize).min(ny as isize).max(0) as usize;
            let gz_lo = z0.max(0) as usize;
            let gz_hi = (z0 + box_n as isize).min(nz as isize).max(0) as usize;

            if gx_lo < gx_hi && gy_lo < gy_hi && gz_lo < gz_hi {
                let row_vox = gx_hi - gx_lo;
                let mut row_buf = vec![0u8; row_vox * bpv];
                let stride_y = nx as u64;
                let stride_z = (nx as u64) * (ny as u64);
                for gz in gz_lo..gz_hi {
                    let lz = (gz as isize - z0) as usize;
                    for gy in gy_lo..gy_hi {
                        let ly = (gy as isize - y0) as usize;
                        let vox_idx = (gz as u64) * stride_z + (gy as u64) * stride_y + (gx_lo as u64);
                        let byte_off = self.hdr.data_offset + vox_idx * (bpv as u64);
                        read_exact_at_file(&self.file, &mut row_buf, byte_off)?;
                        let dst_base = (lz * box_n + ly) * box_n + (gx_lo as isize - x0) as usize;
                        for dx in 0..row_vox {
                            let val = decode_scalar(&row_buf[dx * bpv..(dx + 1) * bpv], self.hdr.mode, self.hdr.little_endian);
                            out[dst_base + dx] = val;
                            in_mask[dst_base + dx] = true;
                            sum += val as f64;
                            in_count += 1;
                        }
                    }
                }
            }
        } else {
            // General MAPC/MAPR/MAPS permutation path: read slab-by-section along file axis 2
            let [nc, nr, ns] = self.hdr.raw_dims;
            let bpv = self.hdr.bytes_per_vox;
            let ax = self.hdr.axis_to_file;
            // Compute file coordinate bounds needed by this ROI
            let canon_lo = [x0.max(0) as usize, y0.max(0) as usize, z0.max(0) as usize];
            let canon_hi = [
                (x0 + box_n as isize).min(nx as isize).max(0) as usize,
                (y0 + box_n as isize).min(ny as isize).max(0) as usize,
                (z0 + box_n as isize).min(nz as isize).max(0) as usize,
            ];
            if canon_lo[0] < canon_hi[0] && canon_lo[1] < canon_hi[1] && canon_lo[2] < canon_hi[2] {
                let mut f_lo = [0usize; 3];
                let mut f_hi = [0usize; 3];
                for c in 0..3 {
                    f_lo[ax[c]] = canon_lo[c];
                    f_hi[ax[c]] = canon_hi[c];
                }
                let col_len = f_hi[0] - f_lo[0];
                let mut row_buf = vec![0u8; col_len * bpv];
                let mut f_coord = [0usize; 3];
                for fs in f_lo[2]..f_hi[2].min(ns) {
                    f_coord[2] = fs;
                    for fr in f_lo[1]..f_hi[1].min(nr) {
                        f_coord[1] = fr;
                        let vox_idx = (fs as u64) * (nr as u64 * nc as u64)
                            + (fr as u64) * (nc as u64)
                            + (f_lo[0] as u64);
                        let byte_off = self.hdr.data_offset + vox_idx * (bpv as u64);
                        read_exact_at_file(&self.file, &mut row_buf, byte_off)?;
                        for dc in 0..col_len {
                            f_coord[0] = f_lo[0] + dc;
                            let gx = f_coord[ax[0]];
                            let gy = f_coord[ax[1]];
                            let gz = f_coord[ax[2]];
                            let lx = (gx as isize - x0) as usize;
                            let ly = (gy as isize - y0) as usize;
                            let lz = (gz as isize - z0) as usize;
                            let dst = (lz * box_n + ly) * box_n + lx;
                            let val = decode_scalar(&row_buf[dc * bpv..(dc + 1) * bpv], self.hdr.mode, self.hdr.little_endian);
                            out[dst] = val;
                            in_mask[dst] = true;
                            sum += val as f64;
                            in_count += 1;
                        }
                    }
                }
            }
        }

        let fill = if in_count > 0 { (sum / in_count as f64) as f32 } else { 0.0 };
        if in_count < total {
            for (v, &ok) in out.iter_mut().zip(&in_mask) {
                if !ok {
                    *v = fill;
                }
            }
        }
        Ok((out, in_count as f32 / total as f32))
    }

    /// Reads a batch of ROIs sorted in Z-slab + XY Morton order and resamples each ROI
    /// on the fly to radix-2 `target_n_eff³` (using exact Fourier/trilinear resampling when
    /// `raw_box_n != target_n_eff`), keeping peak host RAM strictly within `budget`.
    pub fn read_rois_resampled(
        &self,
        centers_vox: &[(usize, [isize; 3])],
        raw_box_n: usize,
        target_n_eff: usize,
        budget: &mut MemBudget,
    ) -> Result<Vec<ExtractedRoi>> {
        let out_bytes = centers_vox
            .len()
            .saturating_mul(target_n_eff * target_n_eff * target_n_eff)
            .saturating_mul(4);
        budget.try_reserve_host(out_bytes, "roi_batch_output")?;

        let slab_h = raw_box_n.max(16) as isize;
        let mut order: Vec<(usize, [isize; 3])> = centers_vox.to_vec();
        order.sort_by_key(|&(_, c)| {
            let z_bucket = c[2].div_euclid(slab_h);
            let m = morton2d(c[0].max(0) as u32, c[1].max(0) as u32);
            (z_bucket, m, c[2])
        });

        let mut results = Vec::with_capacity(order.len());
        let scratch_bytes = raw_box_n * raw_box_n * raw_box_n * 4;
        budget.try_reserve_host(scratch_bytes, "roi_single_scratch")?;
        for (id, c) in order {
            let (raw, frac) = self.read_roi_cube(c, raw_box_n)?;
            let data = if raw_box_n == target_n_eff {
                raw
            } else if raw_box_n.is_power_of_two() && target_n_eff.is_power_of_two() {
                resample3(&raw, raw_box_n, target_n_eff)
            } else {
                trilinear_resize_cube(&raw, raw_box_n, target_n_eff)
            };
            results.push(ExtractedRoi {
                id,
                box_n: target_n_eff,
                data,
                in_bounds_frac: frac,
            });
        }
        budget.release_host(scratch_bytes);
        // Restore caller order by id
        results.sort_by_key(|r| r.id);
        Ok(results)
    }

    /// Streams an entire MRC volume from disk directly into an integer `k×k×k` box-binned
    /// `Vec<f32>` without ever holding the full unbinned volume in RAM (`B-B2`).
    pub fn stream_box_bin(&self, k: usize, budget: &mut MemBudget) -> Result<(Vec<f32>, [usize; 3])> {
        let k = k.max(1);
        let [nx, ny, nz] = self.hdr.dims;
        let bx = (nx / k).max(1);
        let by = (ny / k).max(1);
        let bz = (nz / k).max(1);
        let out_bytes = bx * by * bz * 4;
        budget.try_reserve_host(out_bytes, "stage1_binned_volume")?;

        let mut out = vec![0.0f32; bx * by * bz];
        let plane_f32_bytes = nx * ny * 4;
        let raw_plane_bytes = nx * ny * self.hdr.bytes_per_vox;
        budget.try_reserve_host(plane_f32_bytes + raw_plane_bytes, "stage1_stream_plane")?;

        let scale = 1.0f32 / (k * k * k) as f32;
        let mut raw_plane = vec![0u8; raw_plane_bytes];
        let mut f32_plane = vec![0.0f32; nx * ny];
        let bpv = self.hdr.bytes_per_vox;

        if self.hdr.is_canonical_xyz() {
            for z_out in 0..bz {
                let dst_plane = &mut out[z_out * bx * by..(z_out + 1) * bx * by];
                for dz in 0..k {
                    let gz = z_out * k + dz;
                    let off = self.hdr.data_offset + (gz as u64) * (raw_plane_bytes as u64);
                    read_exact_at_file(&self.file, &mut raw_plane, off)?;
                    f32_plane.par_iter_mut().enumerate().for_each(|(i, slot)| {
                        *slot = decode_scalar(&raw_plane[i * bpv..(i + 1) * bpv], self.hdr.mode, self.hdr.little_endian);
                    });
                    dst_plane.par_chunks_mut(bx).enumerate().for_each(|(y_out, row)| {
                        for dy in 0..k {
                            let src_row = (y_out * k + dy) * nx;
                            for (x_out, acc) in row.iter_mut().enumerate() {
                                let mut s = 0.0f32;
                                for dx in 0..k {
                                    s += f32_plane[src_row + x_out * k + dx];
                                }
                                *acc += s * scale;
                            }
                        }
                    });
                }
            }
        } else {
            // General permuted volume fallback via cube reads in Z-slabs
            for z_out in 0..bz {
                for y_out in 0..by {
                    for x_out in 0..bx {
                        let c = [
                            (x_out * k + k / 2) as isize,
                            (y_out * k + k / 2) as isize,
                            (z_out * k + k / 2) as isize,
                        ];
                        let (sub, _) = self.read_roi_cube(c, k)?;
                        let mean = sub.iter().copied().sum::<f32>() / (sub.len() as f32);
                        out[(z_out * by + y_out) * bx + x_out] = mean;
                    }
                }
            }
        }

        budget.release_host(plane_f32_bytes + raw_plane_bytes);
        Ok((out, [bx, by, bz]))
    }
}

/// Exact half-voxel center-preserving trilinear resize between arbitrary cubic box sizes `n_in -> n_out`.
pub fn trilinear_resize_cube(src: &[f32], n_in: usize, n_out: usize) -> Vec<f32> {
    if n_in == n_out {
        return src.to_vec();
    }
    let mut dst = vec![0.0f32; n_out * n_out * n_out];
    let ratio = n_in as f64 / n_out as f64;
    let max_i = (n_in - 1) as f64;
    dst.par_chunks_mut(n_out * n_out).enumerate().for_each(|(zo, plane)| {
        let zi = ((zo as f64 + 0.5) * ratio - 0.5).clamp(0.0, max_i);
        let z0 = zi.floor() as usize;
        let z1 = (z0 + 1).min(n_in - 1);
        let wz = (zi - z0 as f64) as f32;
        for yo in 0..n_out {
            let yi = ((yo as f64 + 0.5) * ratio - 0.5).clamp(0.0, max_i);
            let y0 = yi.floor() as usize;
            let y1 = (y0 + 1).min(n_in - 1);
            let wy = (yi - y0 as f64) as f32;
            for xo in 0..n_out {
                let xi = ((xo as f64 + 0.5) * ratio - 0.5).clamp(0.0, max_i);
                let x0 = xi.floor() as usize;
                let x1 = (x0 + 1).min(n_in - 1);
                let wx = (xi - x0 as f64) as f32;
                let at = |x, y, z| src[(z * n_in + y) * n_in + x];
                let c00 = at(x0, y0, z0) * (1.0 - wx) + at(x1, y0, z0) * wx;
                let c10 = at(x0, y1, z0) * (1.0 - wx) + at(x1, y1, z0) * wx;
                let c01 = at(x0, y0, z1) * (1.0 - wx) + at(x1, y0, z1) * wx;
                let c11 = at(x0, y1, z1) * (1.0 - wx) + at(x1, y1, z1) * wx;
                let c0 = c00 * (1.0 - wy) + c10 * wy;
                let c1 = c01 * (1.0 - wy) + c11 * wy;
                plane[yo * n_out + xo] = c0 * (1.0 - wz) + c1 * wz;
            }
        }
    });
    dst
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tomo::output::write_mrc;

    #[test]
    fn roi_stream_reads_non_cubic_and_permuted_mrc_and_box_bins_exact() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("noncubic.mrc");
        let dims = [37, 29, 23]; // odd, non-cubic!
        let mut vol = vec![0.0f32; dims[0] * dims[1] * dims[2]];
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    vol[(z * dims[1] + y) * dims[0] + x] = (x * 1000 + y * 30 + z) as f32;
                }
            }
        }
        write_mrc(&path.to_string_lossy(), &vol, dims, 3.81, false).unwrap();

        let stream = RoiStream::open(&path).unwrap();
        assert_eq!(stream.hdr.dims, dims);
        let (cube, frac) = stream.read_roi_cube([18, 14, 11], 8).unwrap();
        assert!((frac - 1.0).abs() < 1e-6);
        // Verify center voxel of 8³ cube (`idx 4,4,4`) matches exact original voxel `(18, 14, 11)`
        assert_eq!(cube[(4 * 8 + 4) * 8 + 4], (18 * 1000 + 14 * 30 + 11) as f32);

        // Verify streaming 2× box-bin preserves odd truncation & exact 2×2×2 mean
        let mut budget = MemBudget::new(1.0, 2.0);
        let (b2, b2_dims) = stream.stream_box_bin(2, &mut budget).unwrap();
        assert_eq!(b2_dims, [18, 14, 11]);
        let mut expected = 0.0f32;
        for dz in 0..2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    expected += vol[(dz * dims[1] + dy) * dims[0] + dx] / 8.0;
                }
            }
        }
        assert!((b2[0] - expected).abs() < 1e-3);
        budget.release_host(b2.len() * 4);
        assert_eq!(budget.reserved_host_bytes, 0);
    }

    #[test]
    fn roi_stream_handles_permuted_axes_mapc_mapr_maps_and_i16_mode() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("perm_i16.mrc");
        // Write file with raw dims (nc=12, nr=10, ns=8) and MAPC=2(Y), MAPR=3(Z), MAPS=1(X)
        // => canonical dims: X=8, Y=12, Z=10!
        let mut bytes = vec![0u8; 1024 + 64 + 12 * 10 * 8 * 2]; // includes NSYMBT=64!
        let put_i32 = |b: &mut [u8], off: usize, v: i32| b[off..off + 4].copy_from_slice(&v.to_le_bytes());
        let put_f32 = |b: &mut [u8], off: usize, v: f32| b[off..off + 4].copy_from_slice(&v.to_le_bytes());
        put_i32(&mut bytes, 0, 12);
        put_i32(&mut bytes, 4, 10);
        put_i32(&mut bytes, 8, 8);
        put_i32(&mut bytes, 12, 1); // mode 1 = i16
        put_i32(&mut bytes, 28, 8);
        put_i32(&mut bytes, 32, 12);
        put_i32(&mut bytes, 36, 10);
        put_f32(&mut bytes, 40, 32.0);
        put_f32(&mut bytes, 44, 48.0);
        put_f32(&mut bytes, 48, 40.0);
        put_i32(&mut bytes, 64, 2); // MAPC = Y
        put_i32(&mut bytes, 68, 3); // MAPR = Z
        put_i32(&mut bytes, 72, 1); // MAPS = X
        put_i32(&mut bytes, 92, 64); // NSYMBT = 64
        bytes[212] = 0x44;
        bytes[213] = 0x41;
        for fs in 0..8usize {
            for fr in 0..10usize {
                for fc in 0..12usize {
                    // Canonical (x=fs, y=fc, z=fr)
                    let val = (fs * 100 + fc * 10 + fr) as i16;
                    let off = 1024 + 64 + ((fs * 10 + fr) * 12 + fc) * 2;
                    bytes[off..off + 2].copy_from_slice(&val.to_le_bytes());
                }
            }
        }
        std::fs::write(&path, &bytes).unwrap();
        let stream = RoiStream::open(&path).unwrap();
        assert_eq!(stream.hdr.dims, [8, 12, 10]);
        let (cube, frac) = stream.read_roi_cube([4, 6, 5], 4).unwrap();
        assert!((frac - 1.0).abs() < 1e-6);
        // Center of 4³ cube (`idx 2,2,2`) = canonical `(4, 6, 5)` -> val = 4*100 + 6*10 + 5 = 465!
        assert_eq!(cube[(2 * 4 + 2) * 4 + 2], 465.0);
    }
}
