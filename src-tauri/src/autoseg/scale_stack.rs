//! Unified multi-volume physical-scale pyramid contract (`ScaleStack`),
//! safe `pread`-backed `SlabSource` for large `bin1` MRC volumes, atomic
//! OctaWedge pyramid manifests (`tmv.pyramid/1`), fast 4 MiB strided SHA-256
//! stale-target fingerprints, and exact face-coordinate mapping (`CR-3`).

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::image::OpenImage;

use super::grid::VolumeAffine;

/// Physical scale slot aligned with `ScaleRoute` (`04_final_design.md §2.1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum PhysicalSlot {
    /// Coarse scale: `(11.5, 18.0] Å/px` (e.g. `bin4 ≈ 15.25 Å/px`).
    Coarse,
    /// Mid scale: `(6.0, 11.5] Å/px` (e.g. `bin2 ≈ 7.63 Å/px`).
    Mid,
    /// Fine scale: `<= 6.0 Å/px` (e.g. `bin1 ≈ 3.81 Å/px`).
    Fine,
}

impl PhysicalSlot {
    /// Classifies a physical voxel spacing (Å/px) into a legal segmentation slot.
    /// Returns `None` for out-of-range spacings (e.g. `bin8 = 30.5 Å/px > 18.0 Å/px`).
    pub fn from_spacing_a(mean_a: f32) -> Option<Self> {
        if !mean_a.is_finite() || mean_a < 1.5 || mean_a > 18.0 {
            return None;
        }
        if mean_a <= 6.0 {
            Some(Self::Fine)
        } else if mean_a <= 11.5 {
            Some(Self::Mid)
        } else {
            Some(Self::Coarse)
        }
    }

    pub fn nominal_bin_tag(self) -> u8 {
        match self {
            Self::Fine => 1,
            Self::Mid => 2,
            Self::Coarse => 4,
        }
    }
}

/// Explicit user-supplied companion specification: `<path>[@x,y,z][:pixelA]`.
#[derive(Clone, Debug, PartialEq)]
pub struct CompanionSpec {
    pub path: PathBuf,
    pub offset_vox: Option<[f32; 3]>,
    pub pixel_a_override: Option<f32>,
}

impl CompanionSpec {
    /// Parses `<path>[@ox,oy,oz][:pixelA]` cleanly (also handling Windows drive letters).
    pub fn parse_spec(raw: &str) -> Result<Self> {
        let mut s = raw.trim();
        if s.is_empty() {
            bail!("empty companion volume specification");
        }
        // Optional trailing `:pixelA` (only split if suffix parses as positive finite f32
        // and is not a Windows drive colon at index 1).
        let mut pixel_a_override = None;
        if let Some(colon) = s.rfind(':') {
            if colon > 1 {
                let tail = &s[colon + 1..];
                if let Ok(px) = tail.parse::<f32>() {
                    if px.is_finite() && px > 0.0 {
                        pixel_a_override = Some(px);
                        s = &s[..colon];
                    }
                }
            }
        }
        // Optional `@ox,oy,oz` offset in companion voxels.
        let mut offset_vox = None;
        if let Some(at) = s.rfind('@') {
            let tail = &s[at + 1..];
            let parts: Vec<&str> = tail.split(',').collect();
            if parts.len() == 3 {
                let ox: f32 = parts[0].trim().parse().context("invalid @offset x")?;
                let oy: f32 = parts[1].trim().parse().context("invalid @offset y")?;
                let oz: f32 = parts[2].trim().parse().context("invalid @offset z")?;
                if !ox.is_finite() || !oy.is_finite() || !oz.is_finite() {
                    bail!("non-finite companion offset in `{raw}`");
                }
                offset_vox = Some([ox, oy, oz]);
                s = &s[..at];
            }
        }
        let path = PathBuf::from(s.trim());
        if path.as_os_str().is_empty() {
            bail!("missing path in companion spec `{raw}`");
        }
        Ok(Self { path, offset_vox, pixel_a_override })
    }
}

/// Multi-volume pyramid configuration passed inside `AutoSegOpts`.
#[derive(Clone, Debug)]
pub struct PyramidVolumeOpts {
    /// Automatically discover companion OctaWedge scales via `.pyramid.json` / `.tomo.json` (default: true).
    pub auto_discover: bool,
    /// Explicit companion volumes (auto-slotted by physical spacing; locked per slot).
    pub explicit: Vec<CompanionSpec>,
    /// Abort with error if any explicitly supplied companion fails registration gates (default: false).
    pub require_external: bool,
}

impl Default for PyramidVolumeOpts {
    fn default() -> Self {
        Self {
            auto_discover: true,
            explicit: Vec::new(),
            require_external: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum GeomSource {
    Manifest,
    Asserted,
    Header,
    CornerAlign,
    CenterAlign,
    Searched,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SynthReason {
    Disabled,
    NoCandidate,
    StaleManifest,
    GateFailed(String),
    OutOfRangeSpacing,
    LevelReplicationFailed,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AlignmentGateReport {
    pub accepted: bool,
    pub reject_reason: Option<String>,
    pub geom_source: GeomSource,
    pub offset_vox: [f32; 3],
    pub spacing_ratio: f32,
    pub coverage_frac: f32,
    pub r_global: f32,
    pub z_phase: f32,
    pub block_count: usize,
    pub block_agree_frac: f32,
    pub median_delta_vox: [f32; 3],
    pub search_peak_margin: Option<f32>,
    pub search_fisher_z_margin: Option<f32>,
    pub polarity_inverted: bool,
}

/// Safe slab/box reader avoiding `memmap2` SIGBUS on FUSE/SMB and avoiding loading
/// full multi-GiB `bin1` volumes into RAM simultaneously (`CR-7`).
pub enum SlabSource {
    /// Standard little-endian XYZ MRC mode-2 (`f32`) read safely via `seek+read` / `pread`.
    PreadMrcF32 {
        path: PathBuf,
        file: Mutex<File>,
        dims: [usize; 3],
        data_offset: u64,
    },
    /// In-memory `f32` volume (for small volumes `<= 128M` vox, TIFF, or non-XYZ MRC).
    InMemory {
        path: PathBuf,
        dims: [usize; 3],
        data: Arc<Vec<f32>>,
    },
}

impl SlabSource {
    /// Opens a volume using the fast `PreadMrcF32` path when it is a standard little-endian
    /// XYZ mode-2 MRC with more than `mmap_threshold_vox` voxels (or always when `force_pread` is set),
    /// otherwise loading via existing `crate::formats::open`.
    pub fn open(path: &Path, pixel_override: Option<f32>, force_pread: bool) -> Result<(Self, VolumeAffine)> {
        if let Some((pread_src, affine)) = try_open_pread_mrc_f32(path, pixel_override, force_pread)? {
            return Ok((pread_src, affine));
        }
        let src = crate::formats::open(path)
            .with_context(|| format!("failed to open volume {}", path.display()))?;
        let img = Arc::new(OpenImage::new(0, src, 4 << 20));
        let affine = VolumeAffine::from_image(&img, pixel_override)?;
        let (vol, dims, _) = crate::tomo::pipeline::load(&path.to_string_lossy())?;
        if dims != affine.dims {
            bail!("loaded dims {:?} != affine dims {:?} for {}", dims, affine.dims, path.display());
        }
        Ok((
            Self::InMemory {
                path: path.to_path_buf(),
                dims,
                data: Arc::new(vol),
            },
            affine,
        ))
    }

    pub fn from_in_memory(path: PathBuf, dims: [usize; 3], data: Arc<Vec<f32>>) -> Self {
        Self::InMemory { path, dims, data }
    }

    pub fn dims(&self) -> [usize; 3] {
        match self {
            Self::PreadMrcF32 { dims, .. } | Self::InMemory { dims, .. } => *dims,
        }
    }

    pub fn path(&self) -> &Path {
        match self {
            Self::PreadMrcF32 { path, .. } | Self::InMemory { path, .. } => path,
        }
    }

    /// Reads an axis-aligned 3D sub-box `[x0..x0+bx, y0..y0+by, z0..z0+bz]` into an X-fastest `Vec<f32>`.
    pub fn read_box_xyz(&self, origin: [usize; 3], box_dims: [usize; 3]) -> Result<Vec<f32>> {
        let [nx, ny, nz] = self.dims();
        let [x0, y0, z0] = origin;
        let [bx, by, bz] = box_dims;
        if x0 + bx > nx || y0 + by > ny || z0 + bz > nz {
            bail!(
                "read_box_xyz out of bounds: origin={origin:?} box={box_dims:?} dims={:?}",
                self.dims()
            );
        }
        let mut out = vec![0.0f32; bx * by * bz];
        match self {
            Self::InMemory { data, .. } => {
                out.par_chunks_mut(bx * by).enumerate().for_each(|(dz, plane)| {
                    let sz = (z0 + dz) * ny;
                    for dy in 0..by {
                        let src_off = (sz + y0 + dy) * nx + x0;
                        let dst_off = dy * bx;
                        plane[dst_off..dst_off + bx].copy_from_slice(&data[src_off..src_off + bx]);
                    }
                });
            }
            Self::PreadMrcF32 { file, data_offset, .. } => {
                let mut f = file.lock().unwrap();
                let full_row = x0 == 0 && bx == nx;
                if full_row && y0 == 0 && by == ny {
                    // Contiguous full-plane read: single syscall per Z slice!
                    let mut plane_bytes = vec![0u8; nx * ny * 4];
                    for dz in 0..bz {
                        let off = *data_offset + ((z0 + dz) * ny * nx * 4) as u64;
                        f.seek(SeekFrom::Start(off))?;
                        f.read_exact(&mut plane_bytes)?;
                        let dst = &mut out[dz * bx * by..(dz + 1) * bx * by];
                        for (o, ch) in dst.iter_mut().zip(plane_bytes.chunks_exact(4)) {
                            *o = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                        }
                    }
                } else {
                    // Coalesced per-Z-slice read over `[y0..y0+by)` (1 syscall per Z slice instead of `by * bz`!)
                    let span_bytes = by * nx * 4;
                    let mut slice_bytes = vec![0u8; span_bytes];
                    let x0_b = x0 * 4;
                    let bx_b = bx * 4;
                    let row_stride_b = nx * 4;
                    for dz in 0..bz {
                        let off = *data_offset + (((z0 + dz) * ny + y0) * nx * 4) as u64;
                        f.seek(SeekFrom::Start(off))?;
                        f.read_exact(&mut slice_bytes)?;
                        let dst_z = dz * by;
                        for dy in 0..by {
                            let src_row = &slice_bytes[dy * row_stride_b + x0_b..dy * row_stride_b + x0_b + bx_b];
                            let dst = &mut out[(dst_z + dy) * bx..(dst_z + dy + 1) * bx];
                            for (o, ch) in dst.iter_mut().zip(src_row.chunks_exact(4)) {
                                *o = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Streams Z-slabs to compute an exact `k×k×k` box-averaged downsampled volume without
    /// loading the entire source volume into RAM (`CR-7`).
    pub fn box_bin_streamed(&self, k: usize) -> Result<(Vec<f32>, [usize; 3])> {
        let k = k.max(1);
        let [nx, ny, nz] = self.dims();
        if k == 1 {
            return Ok((self.read_box_xyz([0, 0, 0], [nx, ny, nz])?, [nx, ny, nz]));
        }
        let bx = (nx / k).max(1);
        let by = (ny / k).max(1);
        let bz = (nz / k).max(1);
        let inv = 1.0f32 / (k * k * k) as f32;
        let mut out = vec![0.0f32; bx * by * bz];
        // Read `slab_z` output Z planes at a time (each output Z needs `k` input slices)
        let slab_out_z = (16usize / k).max(1).min(bz);
        let mut oz = 0usize;
        while oz < bz {
            let cur_oz = slab_out_z.min(bz - oz);
            let slab = self.read_box_xyz([0, 0, oz * k], [nx, ny, cur_oz * k])?;
            out[oz * bx * by..(oz + cur_oz) * bx * by]
                .par_chunks_mut(bx * by)
                .enumerate()
                .for_each(|(lz, plane)| {
                    let z0 = lz * k;
                    for y in 0..by {
                        let y0 = y * k;
                        let dst_row = y * bx;
                        for x in 0..bx {
                            let x0 = x * k;
                            let mut s = 0.0f32;
                            for dz in 0..k {
                                let src_z = (z0 + dz) * ny;
                                for dy in 0..k {
                                    let src_row = (src_z + y0 + dy) * nx + x0;
                                    for dx in 0..k {
                                        let v = slab[src_row + dx];
                                        if v.is_finite() {
                                            s += v;
                                        }
                                    }
                                }
                            }
                            plane[dst_row + x] = s * inv;
                        }
                    }
                });
            oz += cur_oz;
        }
        Ok((out, [bx, by, bz]))
    }

    /// Streams Z-slabs to anti-alias box-resample the entire volume onto `out_dims`
    /// without materializing the full source volume in RAM (`CR-7`).
    pub fn resample_box_streamed(&self, out_dims: [usize; 3]) -> Result<Vec<f32>> {
        let [nx, ny, nz] = self.dims();
        let [mx, my, mz] = out_dims;
        if [nx, ny, nz] == out_dims {
            return self.read_box_xyz([0, 0, 0], [nx, ny, nz]);
        }
        if let Self::InMemory { data, .. } = self {
            return Ok(super::scale_space::resample_box(data, [nx, ny, nz], out_dims));
        }
        // Exact 1D intersection-length fractional overlap weights (`C12`: matches in-memory `resample_box`!)
        let axis_spans = |in_n: usize, out_m: usize| -> Vec<Vec<(usize, f64)>> {
            let s = in_n as f64 / out_m as f64;
            (0..out_m)
                .map(|i| {
                    let a = i as f64 * s;
                    let b = (i + 1) as f64 * s;
                    let lo = (a.floor() as usize).min(in_n.saturating_sub(1));
                    let hi = (b.ceil() as usize).clamp(lo + 1, in_n);
                    let mut w = Vec::with_capacity(hi - lo);
                    for k in lo..hi {
                        let ov = (b.min((k + 1) as f64) - a.max(k as f64)).max(0.0);
                        if ov > 1e-12 {
                            w.push((k, ov));
                        }
                    }
                    if w.is_empty() {
                        w.push((lo, 1.0));
                    }
                    w
                })
                .collect()
        };
        let wx = axis_spans(nx, mx);
        let wy = axis_spans(ny, my);
        let wz = axis_spans(nz, mz);

        let mut out = vec![0.0f32; mx * my * mz];
        let slab_mz = 16usize.min(mz).max(1);
        let mut oz = 0usize;
        while oz < mz {
            let cur_mz = slab_mz.min(mz - oz);
            let sz0 = wz[oz].first().map_or(0, |&(k, _)| k);
            let sz1 = wz[oz + cur_mz - 1]
                .last()
                .map_or(sz0 + 1, |&(k, _)| (k + 1).min(nz));
            let slab = self.read_box_xyz([0, 0, sz0], [nx, ny, sz1 - sz0])?;
            out[oz * mx * my..(oz + cur_mz) * mx * my]
                .par_chunks_mut(mx * my)
                .enumerate()
                .for_each(|(lz, plane)| {
                    let z = oz + lz;
                    let sz_w = &wz[z];
                    for y in 0..my {
                        let sy_w = &wy[y];
                        let dst_row = y * mx;
                        for x in 0..mx {
                            let sx_w = &wx[x];
                            let mut sum = 0.0f64;
                            let mut wsum = 0.0f64;
                            for &(zz, fz) in sz_w {
                                let z_off = (zz - sz0) * ny;
                                for &(yy, fy) in sy_w {
                                    let row_off = (z_off + yy) * nx;
                                    let fzy = fz * fy;
                                    for &(xx, fx) in sx_w {
                                        let v = slab[row_off + xx];
                                        if v.is_finite() {
                                            let w = fzy * fx;
                                            sum += v as f64 * w;
                                            wsum += w;
                                        }
                                    }
                                }
                            }
                            plane[dst_row + x] = if wsum > 1e-12 { (sum / wsum) as f32 } else { 0.0 };
                        }
                    }
                });
            oz += cur_mz;
        }
        Ok(out)
    }

    /// Deterministic strided (~4M samples) robust `(median, 1.4826 * MAD)` without loading full `bin1`.
    pub fn robust_median_mad_sampled(&self) -> Result<(f32, f32)> {
        match self {
            Self::InMemory { data, .. } => Ok(super::scale_space::robust_median_mad(data)),
            Self::PreadMrcF32 { dims, .. } => {
                let [nx, ny, nz] = *dims;
                let n_z_samples = nz.min(32).max(1);
                let mut samples = Vec::with_capacity(2_000_000);
                let step_xy = ((nx * ny * n_z_samples) / 2_000_000).max(1);
                for k in 0..n_z_samples {
                    let z = if n_z_samples == 1 {
                        nz / 2
                    } else {
                        (k * (nz - 1)) / (n_z_samples - 1)
                    };
                    let slice = self.read_box_xyz([0, 0, z], [nx, ny, 1])?;
                    for v in slice.iter().step_by(step_xy) {
                        if v.is_finite() {
                            samples.push(*v);
                        }
                    }
                }
                if samples.is_empty() {
                    return Ok((0.0, 1.0));
                }
                samples.sort_unstable_by(f32::total_cmp);
                let med = samples[samples.len() / 2];
                for v in &mut samples {
                    *v = (*v - med).abs();
                }
                samples.sort_unstable_by(f32::total_cmp);
                let mad = samples[samples.len() / 2];
                let sd = (1.4826 * mad).max(1e-6);
                Ok((med, sd))
            }
        }
    }
}

/// Threshold above which standard LE XYZ mode-2 MRC defaults to `SlabSource::PreadMrcF32` (128M vox = 512 MiB).
const PREAD_THRESHOLD_VOX: usize = 128_000_000;

fn try_open_pread_mrc_f32(
    path: &Path,
    pixel_override: Option<f32>,
    force_pread: bool,
) -> Result<Option<(SlabSource, VolumeAffine)>> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if !matches!(ext.as_str(), "mrc" | "rec" | "st" | "ali" | "map") {
        return Ok(None);
    }
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let file_len = file.metadata()?.len();
    if file_len < 1024 {
        return Ok(None);
    }
    let mut hdr = [0u8; 1024];
    file.read_exact(&mut hdr)?;
    // Verify little-endian machine stamp (`0x44` or empty with plausible mode 2)
    let little = hdr[212] != 0x11;
    if !little {
        return Ok(None);
    }
    let rd = |off: usize| i32::from_le_bytes(hdr[off..off + 4].try_into().unwrap());
    let rf = |off: usize| f32::from_le_bytes(hdr[off..off + 4].try_into().unwrap());
    let (nx, ny, nz, mode) = (rd(0), rd(4), rd(8), rd(12));
    if mode != 2 || nx <= 0 || ny <= 0 || nz <= 0 {
        return Ok(None);
    }
    // Enforce canonical XYZ axis order (`MAPC=1, MAPR=2, MAPS=3` or all 0 legacy).
    let (mapc, mapr, maps) = (rd(64), rd(68), rd(72));
    let xyz_order = (mapc == 1 && mapr == 2 && maps == 3) || (mapc == 0 && mapr == 0 && maps == 0);
    if !xyz_order {
        return Ok(None);
    }
    let nsymbt = rd(92).max(0) as u64;
    let data_offset = 1024u64 + nsymbt;
    let dims = [nx as usize, ny as usize, nz as usize];
    let total = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]);
    let expected_bytes = data_offset.saturating_add((total as u64).saturating_mul(4));
    if file_len < expected_bytes {
        return Ok(None);
    }
    if !force_pread && total <= PREAD_THRESHOLD_VOX {
        return Ok(None);
    }
    let (mx, my, mz) = (rd(28), rd(32), rd(36));
    let (cx, cy, cz) = (rf(40), rf(44), rf(48));
    let origin_a = [rf(196), rf(200), rf(204)];
    let origin_clean = [
        if origin_a[0].is_finite() { origin_a[0] } else { 0.0 },
        if origin_a[1].is_finite() { origin_a[1] } else { 0.0 },
        if origin_a[2].is_finite() { origin_a[2] } else { 0.0 },
    ];
    let affine = if let Some(ov) = pixel_override {
        VolumeAffine::new(dims, [ov, ov, ov], origin_clean, true)?
    } else {
        let px = |c: f32, m: i32| if m > 0 && c > 0.0 { c / m as f32 } else { 0.0 };
        let ax = px(cx, mx);
        let ay = px(cy, my);
        let az = {
            let z = px(cz, mz);
            if z > 0.0 { z } else { ax }
        };
        let calibrated = ax.is_finite()
            && ay.is_finite()
            && az.is_finite()
            && ax > 0.0
            && ay > 0.0
            && az > 0.0
            && !((ax - 1.0).abs() < 1e-6 && (ay - 1.0).abs() < 1e-6 && (az - 1.0).abs() < 1e-6);
        if calibrated {
            VolumeAffine::new(dims, [ax, ay, az], origin_clean, true)?
        } else {
            VolumeAffine::new(dims, [1.0, 1.0, 1.0], origin_clean, false)?
        }
    };
    Ok(Some((
        SlabSource::PreadMrcF32 {
            path: path.to_path_buf(),
            file: Mutex::new(file),
            dims,
            data_offset,
        },
        affine,
    )))
}

/// Exact continuous coarse voxel coordinate for fine voxel index `i` (half-voxel center convention, `CR-3`).
/// Valid domain is face-coordinate `0.0 <= q < n_coarse as f64` (i.e. `u in [-0.5, n_coarse - 0.5)`).
/// Inside the valid domain, trilinear sampling clamps `u` to `[0.0, (n_coarse - 1) as f64]`;
/// outside the valid domain (e.g. odd-dimension truncated tail voxel), returns `None`.
#[inline]
pub fn fine_to_coarse_coord(
    i: f64,
    origin_f: f64,
    spacing_f: f64,
    origin_c_aligned: f64,
    spacing_c: f64,
    n_coarse: usize,
) -> Option<f64> {
    if n_coarse == 0 || spacing_c <= 0.0 {
        return None;
    }
    let world = origin_f + (i + 0.5) * spacing_f;
    let q = (world - origin_c_aligned) / spacing_c;
    if q < 0.0 || q >= n_coarse as f64 {
        return None;
    }
    Some((q - 0.5).clamp(0.0, (n_coarse - 1) as f64))
}

/// Rewrites companion `origin_a` into target's world frame given `offset_vox`
/// (position of target's low corner face in companion voxel coordinates):
/// `origin_c_aligned = origin_t - offset_vox * spacing_c`.
#[inline]
pub fn aligned_companion_affine(
    companion_raw: &VolumeAffine,
    target: &VolumeAffine,
    offset_vox: [f32; 3],
) -> Result<VolumeAffine> {
    let origin_a = [
        (target.origin_a[0] as f64 - offset_vox[0] as f64 * companion_raw.spacing_a[0] as f64) as f32,
        (target.origin_a[1] as f64 - offset_vox[1] as f64 * companion_raw.spacing_a[1] as f64) as f32,
        (target.origin_a[2] as f64 - offset_vox[2] as f64 * companion_raw.spacing_a[2] as f64) as f32,
    ];
    VolumeAffine::new(
        companion_raw.dims,
        companion_raw.spacing_a,
        origin_a,
        companion_raw.spacing_calibrated,
    )
}

/// Fast 4 MiB strided SHA-256 fingerprint (`file_len_le64 || 1024B header || 64 × 64 KiB strided blocks`, `CR-13`).
/// Bounded to <= 4 MiB I/O regardless of whether the MRC is 30 MB or 22 GiB (< 5 ms on SSD).
pub fn fast_file_fingerprint(path: &Path) -> Result<String> {
    let mut f = File::open(path).with_context(|| format!("fingerprint open {}", path.display()))?;
    let len = f.metadata()?.len();
    let mut hasher = Sha256::new();
    hasher.update(len.to_le_bytes());

    let hdr_n = (len as usize).min(1024);
    let mut hdr = vec![0u8; hdr_n];
    f.read_exact(&mut hdr)?;
    hasher.update(&hdr);

    if len > 1024 {
        const BLOCK_BYTES: usize = 64 * 1024;
        const N_BLOCKS: u64 = 64;
        let payload = len - 1024;
        let mut buf = vec![0u8; BLOCK_BYTES];
        if payload <= N_BLOCKS * BLOCK_BYTES as u64 {
            // Small file (<= 4 MiB): hash entire remainder
            let mut rem = payload as usize;
            while rem > 0 {
                let take = rem.min(BLOCK_BYTES);
                f.read_exact(&mut buf[..take])?;
                hasher.update(&buf[..take]);
                rem -= take;
            }
        } else {
            let max_off = payload - BLOCK_BYTES as u64;
            for k in 0..N_BLOCKS {
                let off = 1024 + (k * max_off) / (N_BLOCKS - 1);
                f.seek(SeekFrom::Start(off))?;
                f.read_exact(&mut buf)?;
                hasher.update(&buf);
            }
        }
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64 + 9);
    hex.push_str("sha256s4:");
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

/// Schema version for OctaWedge pyramid companion manifests (`04_final_design.md §3.1`).
pub const PYRAMID_MANIFEST_SCHEMA: &str = "tmv.pyramid/1";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ManifestTarget {
    pub path: String,
    pub flavor: String,
    pub dims: [usize; 3],
    pub spacing_a: [f32; 3],
    pub origin_a: [f32; 3],
    pub fp: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ExportLevelStatus {
    Emitted,
    Abstained,
    NotReplayedAncestorAbstained,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ManifestLevel {
    pub rel_factor: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    pub flavor: String,
    pub dims: [usize; 3],
    pub spacing_a: [f32; 3],
    pub origin_a: [f32; 3],
    pub f_cut_train: f32,
    pub status: ExportLevelStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fp: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PyramidManifest {
    pub schema: String,
    pub run_id: String,
    pub targets: Vec<ManifestTarget>,
    pub check_active: bool,
    pub exported_from: String,
    pub levels: Vec<ManifestLevel>,
}

/// Canonical manifest path for an OctaWedge target file:
/// `foo_wedge_wiener.mrc` and `foo_wedge.mrc` BOTH share `foo_wedge.pyramid.json` (`CR-15`).
pub fn manifest_path_for_target(target_path: &Path) -> PathBuf {
    let dir = target_path.parent().unwrap_or_else(|| Path::new("."));
    let fname = target_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("wedge");
    let stem = fname
        .strip_suffix(".mrc")
        .or_else(|| fname.strip_suffix(".MRC"))
        .unwrap_or(fname);
    let base = stem.strip_suffix("_wiener").unwrap_or(stem);
    dir.join(format!("{base}.pyramid.json"))
}

/// Writes `manifest` atomically via `.tmp` + `sync_all` + `rename`, then GCs any stale
/// `<run_id>` sibling directories inside `<base>.pyramid/` (`CR-13`).
pub fn write_manifest_atomic_and_gc(
    manifest_path: &Path,
    pyramid_root_dir: &Path,
    manifest: &PyramidManifest,
) -> Result<()> {
    let tmp = manifest_path.with_extension(format!("json.tmp.{}", std::process::id()));
    let bytes = serde_json::to_vec_pretty(manifest)?;
    {
        let mut f = File::create(&tmp)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, manifest_path)?;

    // Sweep stale run directories & orphaned `.tmp_*` staging dirs under `pyramid_root_dir`.
    if let Ok(entries) = fs::read_dir(pyramid_root_dir) {
        for ent in entries.flatten() {
            let p = ent.path();
            let name = ent.file_name();
            let ns = name.to_string_lossy();
            if p.is_dir() && ns != manifest.run_id {
                let _ = fs::remove_dir_all(&p);
            }
        }
    }
    Ok(())
}

/// Attempts to locate and validate a `PyramidManifest` matching `target_path` by fast fingerprint (`G6`).
pub fn find_matching_manifest(target_path: &Path) -> Result<Option<(PathBuf, PyramidManifest, bool)>> {
    let mut candidates = vec![manifest_path_for_target(target_path)];
    let exact = PathBuf::from(format!("{}.pyramid.json", target_path.display()));
    if exact != candidates[0] {
        candidates.push(exact);
    }
    for mp in candidates {
        if !mp.is_file() {
            continue;
        }
        let Ok(txt) = fs::read_to_string(&mp) else { continue };
        let Ok(mf) = serde_json::from_str::<PyramidManifest>(&txt) else { continue };
        if mf.schema != PYRAMID_MANIFEST_SCHEMA {
            continue;
        }
        let target_name = target_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        let matching_target = mf.targets.iter().find(|t| {
            Path::new(&t.path)
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n == target_name)
        });
        let Some(mt) = matching_target else { continue };
        let cur_fp = fast_file_fingerprint(target_path)?;
        let fresh = cur_fp == mt.fp;
        return Ok(Some((mp, mf, fresh)));
    }
    Ok(None)
}

/// Candidate companion discovered before registration & safety gating.
#[derive(Clone, Debug)]
pub struct CandidateCompanion {
    pub path: PathBuf,
    pub flavor: String,
    pub asserted_offset_vox: Option<[f32; 3]>,
    pub pixel_a_override: Option<f32>,
    pub from_manifest: bool,
    pub manifest_fp: Option<String>,
    pub is_explicit: bool,
}

/// Verified, world-frame-aligned companion scale.
/// Can ONLY be constructed inside `autoseg::register` after passing `G1–G6`!
pub struct RegisteredLevel {
    pub(crate) slot: PhysicalSlot,
    pub(crate) path: PathBuf,
    pub(crate) flavor: String,
    pub(crate) rel_factor: u8,
    pub(crate) aligned_affine: VolumeAffine,
    pub(crate) source: Arc<SlabSource>,
    pub(crate) gate: AlignmentGateReport,
}

impl RegisteredLevel {
    pub fn slot(&self) -> PhysicalSlot {
        self.slot
    }
    pub fn path(&self) -> &Path {
        &self.path
    }
    pub fn flavor(&self) -> &str {
        &self.flavor
    }
    pub fn rel_factor(&self) -> u8 {
        self.rel_factor
    }
    pub fn aligned_affine(&self) -> VolumeAffine {
        self.aligned_affine
    }
    pub fn source(&self) -> &SlabSource {
        &self.source
    }
    pub fn gate(&self) -> &AlignmentGateReport {
        &self.gate
    }

    /// Reads the companion sub-box covering `target_affine` padded by `pad_nm` on all sides,
    /// returning `(sub_vol, sub_affine)` with exact world coordinates preserved (`CR-3`, `m6`).
    pub fn read_target_overlap_box(
        &self,
        target_affine: &VolumeAffine,
        pad_nm: f32,
    ) -> Result<(Vec<f32>, VolumeAffine)> {
        let pad_a = pad_nm as f64 * 10.0;
        let c = self.aligned_affine;
        let mut lo = [0usize; 3];
        let mut hi = [0usize; 3];
        for a in 0..3 {
            let t_min_w = target_affine.origin_a[a] as f64 - pad_a;
            let t_max_w = target_affine.origin_a[a] as f64
                + target_affine.dims[a] as f64 * target_affine.spacing_a[a] as f64
                + pad_a;
            let q0 = ((t_min_w - c.origin_a[a] as f64) / c.spacing_a[a] as f64).floor() as isize;
            let q1 = ((t_max_w - c.origin_a[a] as f64) / c.spacing_a[a] as f64).ceil() as isize;
            lo[a] = q0.clamp(0, c.dims[a].saturating_sub(1) as isize) as usize;
            hi[a] = q1.clamp((lo[a] + 1) as isize, c.dims[a] as isize) as usize;
        }
        let sub_dims = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        let data = self.source.read_box_xyz(lo, sub_dims)?;
        let sub_affine = c.sub_roi(lo, sub_dims)?;
        Ok((data, sub_affine))
    }
}

pub enum LevelSource {
    External(RegisteredLevel),
    Synth { reason: SynthReason },
}

impl LevelSource {
    pub fn external(&self) -> Option<&RegisteredLevel> {
        match self {
            Self::External(r) => Some(r),
            Self::Synth { .. } => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RejectedCompanionRecord {
    pub path: String,
    pub reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gate: Option<AlignmentGateReport>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LevelReportEntry {
    pub slot: PhysicalSlot,
    pub source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flavor: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<SynthReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gate: Option<AlignmentGateReport>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScaleStackReport {
    pub mode: String,
    pub target_slot: Option<PhysicalSlot>,
    pub any_external: bool,
    pub levels: Vec<LevelReportEntry>,
    pub rejected: Vec<RejectedCompanionRecord>,
}

/// Resolved 3-slot physical scale pyramid for `tmv autoseg`.
pub struct ScaleStack {
    pub target_path: PathBuf,
    pub target_affine: VolumeAffine,
    pub target_slot: Option<PhysicalSlot>,
    pub target_source: Arc<SlabSource>,
    pub mid: LevelSource,
    pub coarse: LevelSource,
    pub rejected: Vec<RejectedCompanionRecord>,
}

impl ScaleStack {
    /// True iff at least one coarser companion passed `G1–G6` as an external OctaWedge volume.
    pub fn has_any_external(&self) -> bool {
        self.mid.external().is_some() || self.coarse.external().is_some()
    }

    pub fn report(&self) -> ScaleStackReport {
        let mut levels = Vec::new();
        if let Some(ts) = self.target_slot {
            levels.push(LevelReportEntry {
                slot: ts,
                source: "target".into(),
                path: Some(self.target_path.to_string_lossy().into_owned()),
                flavor: None,
                reason: None,
                gate: None,
            });
        }
        for (slot, src) in [(PhysicalSlot::Mid, &self.mid), (PhysicalSlot::Coarse, &self.coarse)] {
            if self.target_slot == Some(slot) {
                continue;
            }
            // Only emit coarser slots relative to target
            if matches!(self.target_slot, Some(PhysicalSlot::Coarse)) {
                continue;
            }
            if matches!(self.target_slot, Some(PhysicalSlot::Mid)) && slot == PhysicalSlot::Mid {
                continue;
            }
            match src {
                LevelSource::External(r) => levels.push(LevelReportEntry {
                    slot,
                    source: "external".into(),
                    path: Some(r.path.to_string_lossy().into_owned()),
                    flavor: Some(r.flavor.clone()),
                    reason: None,
                    gate: Some(r.gate.clone()),
                }),
                LevelSource::Synth { reason } => levels.push(LevelReportEntry {
                    slot,
                    source: "synth".into(),
                    path: None,
                    flavor: None,
                    reason: Some(reason.clone()),
                    gate: None,
                }),
            }
        }
        let n_ext = [self.mid.external().is_some(), self.coarse.external().is_some()]
            .into_iter()
            .filter(|&b| b)
            .count();
        let mode = if n_ext == 0 {
            "single_file_fallback".to_string()
        } else if self.target_slot == Some(PhysicalSlot::Fine) && n_ext == 2 {
            "multi_volume_3scale".to_string()
        } else if self.target_slot == Some(PhysicalSlot::Mid) && n_ext == 1 {
            "multi_volume_2scale".to_string()
        } else {
            "multi_volume_hybrid".to_string()
        };
        ScaleStackReport {
            mode,
            target_slot: self.target_slot,
            any_external: n_ext > 0,
            levels,
            rejected: self.rejected.clone(),
        }
    }
}

/// Discovers sibling OctaWedge volumes in `<stem>.tomo.json` (project `2_tomograms/` or same dir).
pub fn discover_tomo_json_candidates(target_path: &Path) -> Vec<CandidateCompanion> {
    let mut out = Vec::new();
    let target_canon = fs::canonicalize(target_path).unwrap_or_else(|_| target_path.to_path_buf());
    let target_is_wiener = target_path
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.contains("_wiener"));

    let mut search_dirs = Vec::new();
    if let Some(p1) = target_path.parent() {
        search_dirs.push(p1.to_path_buf());
        if let Some(p2) = p1.parent() {
            search_dirs.push(p2.join(crate::project_dirs::TOMOGRAMS));
            search_dirs.push(p2.to_path_buf());
        }
    }
    for dir in search_dirs {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for ent in rd.flatten() {
            let p = ent.path();
            if !p.to_string_lossy().ends_with(".tomo.json") {
                continue;
            }
            let Ok(txt) = fs::read_to_string(&p) else { continue };
            let Ok(ds) = serde_json::from_str::<crate::tomo::dataset::Dataset>(&txt) else { continue };
            let Some(me) = ds.tomograms.iter().find(|t| {
                let tp = Path::new(&t.path);
                fs::canonicalize(tp).unwrap_or_else(|_| tp.to_path_buf()) == target_canon
            }) else {
                continue;
            };
            // Collect other `kind == "wedge"` entries from the same tilt-series Dataset
            // matching `phase_flipped`, sorted so matching wiener/raw flavor comes first.
            let mut wedges: Vec<&crate::tomo::dataset::Tomogram> = ds
                .tomograms
                .iter()
                .filter(|t| {
                    t.kind == "wedge"
                        && t.phase_flipped == me.phase_flipped
                        && t.bin > me.bin
                        && Path::new(&t.path).is_file()
                })
                .collect();
            wedges.sort_by_key(|t| {
                let is_w = t.method.contains("wiener") || t.path.contains("_wiener");
                let flavor_rank = if is_w == target_is_wiener { 0 } else { 1 };
                (flavor_rank, t.bin)
            });
            for w in wedges {
                let flavor = if w.method.contains("wiener") || w.path.contains("_wiener") {
                    "wiener".to_string()
                } else {
                    "rawHF".to_string()
                };
                out.push(CandidateCompanion {
                    path: PathBuf::from(&w.path),
                    flavor,
                    asserted_offset_vox: None,
                    pixel_a_override: None,
                    from_manifest: false,
                    manifest_fp: None,
                    is_explicit: false,
                });
            }
            return out;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn face_coordinate_domain_preserves_border_and_drops_odd_tail() {
        // Fine length 5, coarse length 2, k=2, equal origin -> voxels 0..3 valid, voxel 4 None!
        for i in 0..4 {
            let u = fine_to_coarse_coord(i as f64, 0.0, 3.813, 0.0, 7.626, 2);
            assert!(u.is_some(), "fine voxel {i} must be inside valid coarse face domain");
        }
        // i=0 maps to q=0.25 -> u=-0.25 clamped to 0.0
        assert_eq!(fine_to_coarse_coord(0.0, 0.0, 3.813, 0.0, 7.626, 2), Some(0.0));
        // i=1 maps to q=0.75 -> u=0.25
        assert!((fine_to_coarse_coord(1.0, 0.0, 3.813, 0.0, 7.626, 2).unwrap() - 0.25).abs() < 1e-6);
        // i=3 maps to q=1.75 -> u=1.25 clamped to 1.0
        assert_eq!(fine_to_coarse_coord(3.0, 0.0, 3.813, 0.0, 7.626, 2), Some(1.0));
        // i=4 is odd truncated tail: q=2.25 >= 2.0 -> None!
        assert_eq!(fine_to_coarse_coord(4.0, 0.0, 3.813, 0.0, 7.626, 2), None);

        // Nav42 sub-ROI check: bin1 voxel 0 at bin2 offset 256 -> face q=256.25 -> center u=255.75!
        let target = VolumeAffine::new([1024, 1024, 512], [3.813; 3], [0.0; 3], true).unwrap();
        let comp_raw = VolumeAffine::new([1536, 1536, 320], [7.626; 3], [0.0; 3], true).unwrap();
        let aligned = aligned_companion_affine(&comp_raw, &target, [256.0, 768.0, 32.0]).unwrap();
        let ux = fine_to_coarse_coord(0.0, 0.0, 3.813, aligned.origin_a[0] as f64, 7.626, 1536).unwrap();
        let uy = fine_to_coarse_coord(0.0, 0.0, 3.813, aligned.origin_a[1] as f64, 7.626, 1536).unwrap();
        let uz = fine_to_coarse_coord(0.0, 0.0, 3.813, aligned.origin_a[2] as f64, 7.626, 320).unwrap();
        assert!((ux - 255.75).abs() < 1e-4, "ux={ux}");
        assert!((uy - 767.75).abs() < 1e-4, "uy={uy}");
        assert!((uz - 31.75).abs() < 1e-4, "uz={uz}");
    }

    #[test]
    fn companion_spec_parses_offset_and_pixel_override() {
        let sp = CompanionSpec::parse_spec("/tmp/nav42_bin2.mrc@256,768,32:7.626").unwrap();
        assert_eq!(sp.path, PathBuf::from("/tmp/nav42_bin2.mrc"));
        assert_eq!(sp.offset_vox, Some([256.0, 768.0, 32.0]));
        assert!((sp.pixel_a_override.unwrap() - 7.626).abs() < 1e-5);

        let sp2 = CompanionSpec::parse_spec("/tmp/plain.mrc").unwrap();
        assert_eq!(sp2.offset_vox, None);
        assert_eq!(sp2.pixel_a_override, None);
    }

    #[test]
    fn fast_fingerprint_changes_on_byte_mutation_and_stays_bounded() {
        let dir = std::env::temp_dir().join(format!("tmv_fp_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let p = dir.join("test.mrc");
        let mut bytes = vec![0u8; 4096];
        bytes[100] = 7;
        fs::write(&p, &bytes).unwrap();
        let fp1 = fast_file_fingerprint(&p).unwrap();
        bytes[2048] = 99;
        fs::write(&p, &bytes).unwrap();
        let fp2 = fast_file_fingerprint(&p).unwrap();
        assert_ne!(fp1, fp2);
        let _ = fs::remove_dir_all(&dir);
    }
}
