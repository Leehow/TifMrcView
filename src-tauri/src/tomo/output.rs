//! Bilinear affine resampling into a vertical-axis stack; float32 MRC and
//! IMOD affine sidecars. .xf/.tlt rows follow included, sorted tilt order;
//! .views records the corresponding zero-based source sections explicitly.

use super::{check_cancel, geometry, track::sample, validate_bin, Alignment};
use crate::image::OpenImage;
use anyhow::{bail, Result};
use serde::Deserialize;
use std::{
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SaveReq {
    pub token: u64,
    pub c: usize,
    pub t: usize,
    pub alignment: Alignment,
    pub bin: usize,
    pub path: String,
    #[serde(default)]
    pub transforms_only: bool,
}
pub fn validate(img: &Arc<OpenImage>, a: &Alignment, bin: usize) -> Result<()> {
    validate_bin(bin)?;
    let info = img.info();
    if a.width != info.width
        || a.height != info.height
        || a.views.len() != info.size_z
        || !a.axis.is_finite()
    {
        bail!("对齐几何与叠层尺寸不匹配");
    }
    let mut seen = vec![false; info.size_z];
    for v in &a.views {
        if v.file_index >= seen.len()
            || seen[v.file_index]
            || !v.angle.is_finite()
            || v.angle.abs() >= 89.5
            || !v.mag.is_finite()
            || !(0.5..=2.0).contains(&v.mag)
            || v.shift.iter().any(|v| !v.is_finite())
        {
            bail!("对齐变换无效");
        }
        seen[v.file_index] = true;
    }
    if a.views.iter().filter(|v| !v.excluded).count() < 3 {
        bail!("至少保留三个倾角");
    }
    Ok(())
}

pub fn aligned(
    img: &Arc<OpenImage>,
    a: &Alignment,
    bin: usize,
    c: usize,
    t: usize,
    progress: &(dyn Fn(usize, usize) + Sync),
) -> Result<(Vec<f32>, usize, usize, Vec<f64>)> {
    aligned_flipped(img, a, bin, c, t, None, progress)
}

/// CTF to phase flip with: the fits, the optics, the stack's pixel size (Å).
pub type FlipWith<'a> = (&'a super::dataset::Ctf, &'a super::dataset::Optics, f64);

/// Defocus parameters of aligned view `v` after affine pullback `x_raw = m·R·u + t`:
/// magnification scales fitted defocus by 1/m² (raw pixel spacing was p_0/m), and
/// translating the aligned origin to raw position `t` shifts the centre defocus along
/// the tilt gradient by `gradient · (p_0/m) · tan θ · (across · t)`.
pub(crate) fn aligned_defocus(
    a: &Alignment,
    v: &super::View,
    f: &super::dataset::TiltCtf,
    gradient: i8,
    pixel_a: f64,
) -> (f64, f64, f64) {
    let m2 = v.mag * v.mag;
    let r = geometry::rotation(a.axis + v.rotation);
    let across_dot_t = r[0][0] * v.shift[0] + r[1][0] * v.shift[1];
    let shift_df = gradient as f64
        * (pixel_a / v.mag)
        * v.refined().to_radians().tan()
        * across_dot_t;
    (f.df1 / m2 + shift_df, f.df2 / m2 + shift_df, shift_df)
}

/// Phase flips aligned views (as `aligned` returns them, excluded views
/// left out) for a slab at `depth` output pixels from the mid-plane.
pub fn flip_views(stack: &mut [f32], w: usize, h: usize, a: &Alignment, bin: usize, ctf: FlipWith, depth: f64) {
    let (fits, optics, pixel_a) = ctf;
    use rayon::prelude::*;
    let kept: Vec<&super::View> = a.views.iter().filter(|v| !v.excluded).collect();
    stack.par_chunks_mut(w * h).zip(kept).for_each(|(plane, v)| {
        if let Some(f) = fits.tilts.iter().find(|f| f.z == v.file_index) {
            let psi = 90.0 - (a.axis + v.rotation);
            let px = pixel_a * bin as f64;
            let (df1, df2, _) = aligned_defocus(a, v, f, fits.gradient, pixel_a);
            super::ctf::flip(plane, w, h, &super::ctf::Flip {
                optics: crate::ctf::Optics::of(optics.kv, optics.cs_mm, optics.amplitude),
                df1,
                df2,
                angle: (f.angle - psi).to_radians(),
                theta: v.refined(),
                gradient: fits.gradient,
                pixel_a: px,
                offset: super::ctf::depth_defocus(depth, v.refined(), fits.gradient, px),
            });
        }
    });
}

/// Memory budget for the in-RAM aligned float32 tilt stack before reconstruction.
/// Defaults to `clamp(available_ram / 3, 2 GiB, 16 GiB)` so low-RAM laptops still
/// guard against OOM while 32 GiB+ workstations and servers can reconstruct `bin=1`
/// K2/K3 tilt series (typically 2.2–4.0 GiB). Override with `TMV_MAX_STACK_GIB`.
pub(crate) fn max_aligned_stack_bytes() -> u64 {
    const MIN_BYTES: u64 = 2 << 30;
    const MAX_BYTES: u64 = 16 << 30;
    if let Ok(raw) = std::env::var("TMV_MAX_STACK_GIB") {
        if let Ok(gib) = raw.trim().parse::<f64>() {
            if gib.is_finite() && gib >= 0.5 && gib <= 128.0 {
                return (gib * (1u64 << 30) as f64) as u64;
            }
        }
    }
    let avail = crate::resources::memory_available_bytes();
    (avail / 3).clamp(MIN_BYTES, MAX_BYTES)
}

/// Aligned views, phase flipped when `ctf` is given.
pub fn aligned_flipped(
    img: &Arc<OpenImage>,
    a: &Alignment,
    bin: usize,
    c: usize,
    t: usize,
    ctf: Option<FlipWith>,
    progress: &(dyn Fn(usize, usize) + Sync),
) -> Result<(Vec<f32>, usize, usize, Vec<f64>)> {
    validate(img, a, bin)?;
    let info = img.info();
    if c >= info.size_c || t >= info.size_t {
        bail!("通道或时间点无效");
    }
    let (w, h) = (info.width / bin, info.height / bin);
    let kept_views = a.views.iter().filter(|v| !v.excluded).count();
    let need_bytes = (w as u64)
        .saturating_mul(h as u64)
        .saturating_mul(kept_views as u64)
        .saturating_mul(4);
    let budget_bytes = max_aligned_stack_bytes();
    if need_bytes > budget_bytes {
        bail!(
            "对齐叠层需要 {:.2} GiB，超过当前内存预算 {:.2} GiB（可提高 binning 或设置 TMV_MAX_STACK_GIB）",
            need_bytes as f64 / (1u64 << 30) as f64,
            budget_bytes as f64 / (1u64 << 30) as f64
        );
    }
    let mut stack = Vec::new();
    let mut angles = Vec::new();
    for (i, v) in a.views.iter().filter(|v| !v.excluded).enumerate() {
        check_cancel()?;
        let r = geometry::rotation(a.axis + v.rotation);
        let (page, s) = info.locate(c, v.file_index, t);
        let pp = img.page(page)?;
        let pp = &pp[s.min(pp.len() - 1)];
        let src: Vec<f32> = (0..pp.w * pp.h)
            .map(|i| pp.data.get_f64(i) as f32)
            .collect();
        // Outside the recorded image: the view's mean, so moved image edges
        // do not become steps that back-project into streaks along Y.
        let mean = (src.iter().map(|&v| v as f64).sum::<f64>() / src.len() as f64) as f32;
        let fill = |x: f64, y: f64| {
            if x < 0.0 || y < 0.0 || x > (pp.w - 1) as f64 || y > (pp.h - 1) as f64 {
                mean
            } else {
                sample(&src, pp.w, pp.h, x, y)
            }
        };
        let mut plane = vec![0.0; w * h];
        let theta_ref = v.refined();
        let deform = a.deform.as_ref();
        use rayon::prelude::*;
        plane.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, o) in row.iter_mut().enumerate() {
                let mut sum = 0.0;
                // Box integration in output coordinates prevents binning aliasing.
                // When a Tier-2 3D B-spline deformation field is present, fold it
                // into the single-pass pullback without double resampling.
                let u_mid = (x * bin) as f64 + (bin as f64 - 1.0) / 2.0
                    + (info.width - w * bin) as f64 / 2.0
                    - (info.width - 1) as f64 / 2.0;
                let v_mid = (y * bin) as f64 + (bin as f64 - 1.0) / 2.0
                    + (info.height - h * bin) as f64 / 2.0
                    - (info.height - 1) as f64 / 2.0;
                let du = deform.map_or([0.0; 2], |df| {
                    df.projected_shift(u_mid, v_mid, theta_ref, info.width, info.height, v.file_index)
                });
                for dy in 0..bin {
                    for dx in 0..bin {
                        let u = (x * bin + dx) as f64 + (info.width - w * bin) as f64 / 2.0
                            - (info.width - 1) as f64 / 2.0
                            + du[0];
                        let vv = (y * bin + dy) as f64 + (info.height - h * bin) as f64 / 2.0
                            - (info.height - 1) as f64 / 2.0
                            + du[1];
                        let sx = v.mag * (r[0][0] * u + r[0][1] * vv)
                            + v.shift[0]
                            + (info.width - 1) as f64 / 2.0;
                        let sy = v.mag * (r[1][0] * u + r[1][1] * vv)
                            + v.shift[1]
                            + (info.height - 1) as f64 / 2.0;
                        sum += fill(sx, sy);
                    }
                }
                *o = sum / (bin * bin) as f32;
            }
        });
        if let Some((fits, optics, pixel_a)) = ctf {
            if let Some(f) = fits.tilts.iter().find(|f| f.z == v.file_index) {
                // The aligned view shows the stack turned by ψ = 90° − axis.
                let psi = 90.0 - (a.axis + v.rotation);
                let (df1, df2, _) = aligned_defocus(a, v, f, fits.gradient, pixel_a);
                super::ctf::flip(&mut plane, w, h, &super::ctf::Flip {
                    optics: crate::ctf::Optics::of(optics.kv, optics.cs_mm, optics.amplitude),
                    df1,
                    df2,
                    angle: (f.angle - psi).to_radians(),
                    theta: v.refined(),
                    gradient: fits.gradient,
                    pixel_a: pixel_a * bin as f64,
                    offset: 0.0,
                });
            }
        }
        stack.extend(plane);
        angles.push(v.refined());
        progress(i + 1, info.size_z);
    }
    Ok((stack, w, h, angles))
}

/// Remove incomplete files on errors/cancellation. Never truncate the source.
struct TempFile(PathBuf);
impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
fn atomic_write(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<crate::bigbuf::Patient<std::fs::File>>) -> Result<()>,
) -> Result<()> {
    let part = path.with_extension(format!(
        "{}.tomo-part",
        path.extension().and_then(|s| s.to_str()).unwrap_or("out")
    ));
    let mut f = BufWriter::new(crate::bigbuf::Patient(
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&part)?,
    ));
    let guard = TempFile(part.clone());
    write(&mut f)?;
    check_cancel()?;
    f.flush()?;
    f.get_ref().0.sync_all()?;
    drop(f);
    std::fs::rename(&part, path)?;
    drop(guard);
    Ok(())
}

pub fn write_mrc(
    path: &str,
    data: &[f32],
    shape: [usize; 3],
    pixel_a: f64,
    yzx: bool,
) -> Result<()> {
    let [w, h, z] = shape;
    if data.len() != w * h * z || { use rayon::prelude::*; data.par_iter().any(|v| !v.is_finite()) } {
        bail!("输出体积无效");
    }
    use rayon::prelude::*;
    let count = data.len() as f64;
    let mean = data.par_iter().map(|&v| v as f64).sum::<f64>() / count;
    let rms = (data.par_iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / count).sqrt();
    let (lo, hi) = data
        .par_iter()
        .fold(|| (f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)))
        .reduce(|| (f32::INFINITY, f32::NEG_INFINITY), |(a, b), (c, d)| (a.min(c), b.max(d)));
    atomic_write(Path::new(path), |f| {
        f.write_all(&crate::align::mrc_header(
            w,
            h,
            z,
            pixel_a,
            [lo, hi, mean as f32, rms as f32],
            "TifMrcView Pro: single-axis tomography",
        ))?;
        // One section at a time, converted to little-endian bytes in parallel.
        let mut bytes = vec![0u8; w * h * 4];
        for k in 0..z {
            check_cancel()?;
            bytes.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
                let s = if yzx { (y * z + k) * w } else { (k * h + y) * w };
                for (d, v) in row.chunks_exact_mut(4).zip(&data[s..s + w]) {
                    d.copy_from_slice(&v.to_le_bytes());
                }
            });
            f.write_all(&bytes)?;
        }
        Ok(())
    })
}

pub fn export(a: &Alignment, path: &str) -> Result<()> {
    let mut xf = String::new();
    let mut tlt = String::new();
    let mut map = String::new();
    for v in a.views.iter().filter(|v| !v.excluded) {
        let x = super::export::xf_row(a, v);
        xf.push_str(&format!("{:.9} {:.9} {:.9} {:.9} {:.6} {:.6}\n", x[0], x[1], x[2], x[3], x[4], x[5]));
        tlt.push_str(&format!("{:.6}\n", v.refined()));
        map.push_str(&format!("{}\n", v.file_index));
    }
    for (ext, txt) in [("xf", xf), ("tlt", tlt), ("views", map)] {
        atomic_write(&Path::new(path).with_extension(ext), |f| {
            f.write_all(txt.as_bytes())?;
            Ok(())
        })?;
    }
    Ok(())
}

/// The pixel size (Å) the file itself tells: the calibrated image header,
/// else the mdoc calibration. A header value of 0 or of exactly 1.0 counts as
/// not told (1.0 is what writers leave when they never set it).
pub fn pixel_known(img: &Arc<OpenImage>) -> Option<f64> {
    if img.info().pixel_size.is_some() {
        let p = crate::align::pixel_a(img.info());
        if p.is_finite() && p > 0.0 && p != 1.0 {
            return Some(p);
        }
    }
    geometry::metadata(&img.info().path, img.info().size_z).ok().and_then(|m| m.pixel_a).filter(|p| p.is_finite() && *p > 0.0)
}

fn overrides() -> &'static std::sync::Mutex<std::collections::HashMap<PathBuf, f64>> {
    static MAP: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<PathBuf, f64>>> = std::sync::OnceLock::new();
    MAP.get_or_init(Default::default)
}

fn override_key(path: &str) -> PathBuf {
    Path::new(path).canonicalize().unwrap_or_else(|_| PathBuf::from(path))
}

/// Sets (or, with `None` or a value that is not positive, clears) the pixel
/// size the user gave for the file at `path`. `pixel_a` uses it before anything else.
pub fn set_pixel(path: &str, pixel_a: Option<f64>) {
    let mut map = overrides().lock().unwrap_or_else(|e| e.into_inner());
    match pixel_a.filter(|p| p.is_finite() && *p > 0.0) {
        Some(p) => map.insert(override_key(path), p),
        None => map.remove(&override_key(path)),
    };
}

/// The pixel size the user gave for the file at `path` with `set_pixel`.
pub fn pixel_override(path: &str) -> Option<f64> {
    overrides().lock().unwrap_or_else(|e| e.into_inner()).get(&override_key(path)).copied()
}

/// The pixel size (Å) to use: what the user gave for the file, else what the
/// file tells, else 1.
pub fn pixel_a(img: &Arc<OpenImage>) -> f64 {
    pixel_override(&img.info().path).or_else(|| pixel_known(img)).unwrap_or(1.0)
}

fn protect_source(img: &Arc<OpenImage>, path: &str) -> Result<()> {
    let source = Path::new(&img.info().path).canonicalize()?;
    if Path::new(path).canonicalize().is_ok_and(|p| p == source) {
        bail!("不能覆盖输入叠层");
    }
    let dest = Path::new(path);
    let source_parent = source.parent().unwrap().canonicalize()?;
    let dest_parent = dest.parent().unwrap_or(Path::new(".")).canonicalize()?;
    if source_parent == dest_parent && source.file_stem() == dest.file_stem() {
        bail!("输出必须使用不同文件名，避免覆盖输入倾转角文件");
    }
    Ok(())
}
pub fn save(
    img: &Arc<OpenImage>,
    req: &SaveReq,
    progress: &(dyn Fn(usize, usize) + Sync),
) -> Result<()> {
    validate(img, &req.alignment, req.bin)?;
    protect_source(img, &req.path)?;
    if !req.transforms_only {
        let (data, w, h, angles) = aligned(img, &req.alignment, req.bin, req.c, req.t, progress)?;
        write_mrc(
            &req.path,
            &data,
            [w, h, angles.len()],
            pixel_a(img) * req.bin as f64,
            false,
        )?;
    }
    export(&req.alignment, &req.path)
}

/// A float32 MRC volume written slab by slab: XY sections along Z, filled
/// one band of Y rows at a time. Statistics go into the header at the end.
pub struct VolumeFile {
    file: std::fs::File,
    part: PathBuf,
    path: PathBuf,
    shape: [usize; 3],
    pixel_a: f64,
    stats: [f64; 4],
    count: usize,
    done: bool,
}

const HEADER: u64 = 1024;

impl VolumeFile {
    pub fn create(path: &str, shape: [usize; 3], pixel_a: f64) -> Result<VolumeFile> {
        let path = PathBuf::from(path);
        let part = path.with_extension(format!("{}.tomo-part", path.extension().and_then(|s| s.to_str()).unwrap_or("out")));
        let file = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&part)?;
        let [w, h, z] = shape;
        file.set_len(HEADER + (w * h * z * 4) as u64)?;
        Ok(VolumeFile { file, part, path, shape, pixel_a, stats: [f64::INFINITY, f64::NEG_INFINITY, 0.0, 0.0], count: 0, done: false })
    }

    /// Rows y0..y0+n of every section, given as [n][z][w].
    pub fn write_rows(&mut self, y0: usize, n: usize, slab: &[f32]) -> Result<()> {
        self.write_block(y0, n, 0, self.shape[2], slab)
    }

    /// Rows y0..y0+n of sections z0..z0+nz, given as [n][nz][w].
    pub fn write_block(&mut self, y0: usize, n: usize, z0: usize, nz: usize, slab: &[f32]) -> Result<()> {
        let [w, h, z] = self.shape;
        if slab.len() != n * nz * w || y0 + n > h || z0 + nz > z {
            bail!("重构分块尺寸不一致");
        }
        let mut band = vec![0u8; n * w * 4];
        for k in z0..z0 + nz {
            for y in 0..n {
                for x in 0..w {
                    let v = slab[(y * nz + (k - z0)) * w + x];
                    if !v.is_finite() {
                        bail!("重构结果含 NaN/Inf");
                    }
                    let d = v as f64;
                    self.stats[0] = self.stats[0].min(d);
                    self.stats[1] = self.stats[1].max(d);
                    self.stats[2] += d;
                    self.stats[3] += d * d;
                    band[(y * w + x) * 4..(y * w + x + 1) * 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            crate::bigbuf::write_at(&self.file, &band, HEADER + ((k * h + y0) * w * 4) as u64)?;
        }
        self.count += n * nz * w;
        Ok(())
    }

    pub fn finish(mut self) -> Result<String> {
        use std::io::{Seek, SeekFrom};
        let [w, h, z] = self.shape;
        if self.count != w * h * z {
            bail!("重构未写完");
        }
        let n = self.count as f64;
        let mean = self.stats[2] / n;
        let rms = (self.stats[3] / n - mean * mean).max(0.0).sqrt();
        let header = crate::align::mrc_header(w, h, z, self.pixel_a, [self.stats[0] as f32, self.stats[1] as f32, mean as f32, rms as f32], "TifMrcView Pro: single-axis tomography");
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&header)?;
        self.file.sync_all()?;
        std::fs::rename(&self.part, &self.path)?;
        self.done = true;
        Ok(self.path.to_string_lossy().into_owned())
    }
}

impl Drop for VolumeFile {
    fn drop(&mut self) {
        if !self.done {
            let _ = std::fs::remove_file(&self.part);
        }
    }
}

#[cfg(test)]
mod pixel_tests {
    use super::*;

    fn written(name: &str, pixel: f64) -> String {
        let path = std::env::temp_dir().join(format!("tmv_pixel_{}_{name}.mrc", std::process::id()));
        let path = path.to_string_lossy().into_owned();
        let data: Vec<f32> = (0..4 * 4 * 2).map(|i| i as f32).collect();
        write_mrc(&path, &data, [4, 4, 2], pixel, false).unwrap();
        path
    }

    fn open(path: &str) -> Arc<OpenImage> {
        OpenImage::new(1, crate::formats::open(Path::new(path)).unwrap(), 1 << 20)
    }

    #[test]
    fn header_zero_and_one_are_not_known() {
        for (name, px) in [("zero", 0.0), ("one", 1.0)] {
            let path = written(name, px);
            let img = open(&path);
            assert_eq!(pixel_known(&img), None, "{name}");
            assert_eq!(pixel_a(&img), 1.0);
            std::fs::remove_file(&path).ok();
        }
    }

    #[test]
    fn header_value_is_known_and_override_wins() {
        let known = written("known", 2.7);
        let img = open(&known);
        assert!((pixel_known(&img).unwrap() - 2.7).abs() < 1e-4);
        assert!((pixel_a(&img) - 2.7).abs() < 1e-4);
        std::fs::remove_file(&known).ok();

        let path = written("override", 0.0);
        let img = open(&path);
        set_pixel(&path, Some(3.4));
        assert_eq!(pixel_a(&img), 3.4);
        assert_eq!(pixel_known(&img), None);
        set_pixel(&path, None);
        assert_eq!(pixel_a(&img), 1.0);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn aligned_stack_budget_stays_within_bounds() {
        let b = max_aligned_stack_bytes();
        assert!(b >= (2u64 << 30) && b <= (16u64 << 30), "unexpected budget {b}");
    }
}
