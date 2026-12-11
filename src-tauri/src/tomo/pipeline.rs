//! The Cryo-ET steps after alignment, driven by the dataset: they read what
//! earlier steps left in it and record what they make. Outputs are written
//! beside the stack, named after it; a file the dataset already lists is
//! replaced, any other existing file is left alone (a number is added).
//!
//! - reconstruct: the full stack and, when motion correction left them, the
//!   even and odd half stacks, with the same alignment (and phase flipping).
//! - denoise: Noise2Noise between the even and odd half tomograms (the
//!   network maps one half's section to the other's; both halves are
//!   denoised and averaged), or between neighbouring sections when there
//!   are no halves.
//! - wedge: missing-wedge correction (`crate::wedge`) with the tilts
//!   actually used. With even/odd halves: one network trained across them,
//!   each input's wedge refilled with the network's guess as IsoNet2 and
//!   DeepDeWedge do, and a check on tilt views kept back, recorded with
//!   the tomogram (`WedgeTrust`). Needs a GPU.
//! - membranes: membrane segmentation (`crate::membrane`) of the latest
//!   tomogram, written into its label map (material "膜").

use super::{check_cancel, dataset::{Dataset, Tomogram}, output, recon, CANCEL};
use crate::image::OpenImage;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::{atomic::Ordering, Arc};

/// Progress with the name of the stage.
pub type Progress<'a> = &'a (dyn Fn(&str, usize, usize) + Sync);

pub fn open(path: &str) -> Result<Arc<OpenImage>> {
    Ok(OpenImage::new(0, crate::formats::open(Path::new(path))?, 256 << 20))
}

/// `<stem>_<suffix>.mrc` in the step folder `step` of the project
/// (`project_dirs`: `2_tomograms` for what is reconstructed, `3_clean` for
/// what is made from a tomogram to look at); beside the stack for an old flat
/// project. An unlisted existing file is kept: the name gets `_2`, `_3`, ….
fn output_path(d: &Dataset, step: &str, suffix: &str) -> String {
    let p = Path::new(&d.stack);
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("stack");
    for k in 1.. {
        let name = if k == 1 { format!("{stem}_{suffix}.mrc") } else { format!("{stem}_{suffix}_{k}.mrc") };
        let f = crate::project_dirs::output_file(&d.stack, step, &name).to_string_lossy().into_owned();
        if !Path::new(&f).exists() || d.tomograms.iter().any(|t| t.path == f) {
            return f;
        }
    }
    unreachable!()
}

fn pixel_a(d: &Dataset, img: &Arc<OpenImage>) -> f64 {
    d.optics.pixel_a.unwrap_or_else(|| output::pixel_a(img))
}

#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReconStep {
    pub bin: usize,
    pub params: recon::Params,
    /// Also reconstruct the even and odd halves (for Noise2Noise).
    pub halves: bool,
    pub phase_flip: bool,
    /// 3D CTF correction (WBP only): the volume is built in slabs along the
    /// depth, each from views phase flipped for that depth.
    #[serde(default)]
    pub ctf_3d: bool,
    /// Added to the file names (`…_flip_look`), so that a tomogram built for
    /// another purpose at the same binning (the look companion of
    /// `auto::reconstruct_look`) does not take the plain name of one the user
    /// has. Everything made from it (`_n2n`, `_deconv`) keeps the tag.
    #[serde(default)]
    pub label: Option<String>,
}

/// Largest defocus change across one 3D-CTF slab, Å.
const SLAB_DEFOCUS: f64 = 150.0;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Made {
    pub paths: Vec<String>,
    pub backend: String,
    pub ms: f64,
    /// Something to tell the user about what was made (the wedge step's
    /// check on views kept back).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

pub fn reconstruct(d: &mut Dataset, req: &ReconStep, progress: Progress) -> Result<Made> {
    let now = std::time::Instant::now();
    let Some(a) = d.alignment.clone() else { bail!("先完成倾转对齐") };
    let flip = if req.phase_flip {
        let Some(ctf) = d.ctf.as_ref() else { bail!("先完成 CTF 估计，或关闭相位翻转") };
        Some(ctf.clone())
    } else {
        None
    };
    let mut sources: Vec<(&str, String, super::Alignment)> = vec![("full", d.stack.clone(), a.clone())];
    if req.halves {
        match (&d.even, &d.odd) {
            (Some(e), Some(o)) => sources.extend([("even", e.clone(), a.clone()), ("odd", o.clone(), a.clone())]),
            _ => {
                // Non-movie tilt series (e.g. CCD/dual-axis `.st`): split alternating sorted tilts
                // into independent even/odd half stacks so N2N, Self-Wiener, and missing-cone
                // filling have genuinely noise-independent half tomograms.
                let mut usable: Vec<usize> = a.views.iter().enumerate().filter(|(_, v)| !v.excluded).map(|(i, _)| i).collect();
                if usable.len() < 16 {
                    bail!("没有奇偶帧半叠层（运动校正时生成），且可用倾角不足 16 个，无法重构两半");
                }
                usable.sort_by(|&i, &j| a.views[i].refined().total_cmp(&a.views[j].refined()));
                let (mut a_even, mut a_odd) = (a.clone(), a.clone());
                for (rank, &idx) in usable.iter().enumerate() {
                    if rank % 2 == 1 {
                        a_even.views[idx].excluded = true;
                    } else {
                        a_odd.views[idx].excluded = true;
                    }
                }
                sources.extend([("even", d.stack.clone(), a_even), ("odd", d.stack.clone(), a_odd)]);
            }
        }
    }
    // The method is in the name, so WBP and SIRT of the same data both stay.
    let method = match req.params.method {
        recon::Method::Wbp => "wbp".to_string(),
        recon::Method::Sirt => format!("sirt{}", req.params.iterations),
        recon::Method::Sart => format!("sart{}", req.params.iterations),
    };
    let three_d = req.ctf_3d && flip.is_some();
    if req.ctf_3d && req.params.method != recon::Method::Wbp {
        bail!("3D CTF 校正只用于 WBP（SIRT 的正投影要整块体积）");
    }
    if req.ctf_3d && flip.is_none() {
        bail!("3D CTF 校正需要先完成 CTF 估计并勾选相位翻转");
    }
    let tag = format!("{method}_b{}{}{}", req.bin, if three_d { "_ctf3d" } else if flip.is_some() { "_flip" } else { "" }, req.label.as_ref().map_or(String::new(), |l| format!("_{l}")));
    let mut made: Vec<Tomogram> = Vec::new();
    let mut backend = String::new();
    for (kind, src, align_use) in sources {
        check_cancel()?;
        let img = open(&src)?;
        let px = pixel_a(d, &img);
        output::validate(&img, &align_use, req.bin)?;
        let stage = format!("重构 {}", match kind { "even" => "偶数半", "odd" => "奇数半", _ => "全部" });
        // The look companion (and its halves) is made to look at: `3_clean`.
        let step = if req.label.as_deref() == Some(super::auto::LOOK_LABEL) { crate::project_dirs::CLEAN } else { crate::project_dirs::TOMOGRAMS };
        let path = output_path(d, step, &if kind == "full" { tag.clone() } else { format!("{tag}_{kind}") });
        let (stack, w, h, angles) = output::aligned(&img, &align_use, req.bin, 0, 0, &|i, n| progress(&format!("{stage}：对齐叠层"), i, n))?;
        let mut out = output::VolumeFile::create(&path, [w, h, req.params.thickness], px * req.bin as f64)?;
        let how = Build { alignment: &align_use, bin: req.bin, params: &req.params, ctf: flip.as_ref().map(|c| (c, &d.optics, px)), ctf_3d: three_d };
        // The middle section shows in the workspace as its rows are made.
        let mid = req.params.thickness / 2;
        crate::live::begin(&format!("{stage}：中间层"), w, h);
        backend = build(&how, stack, w, h, &angles, &mut |y0, n, z0, nz, block| {
            if (z0..z0 + nz).contains(&mid) {
                let rows: Vec<f32> = (0..n).flat_map(|r| block[(r * nz + mid - z0) * w..][..w].iter().copied()).collect();
                crate::live::rows(y0, &rows);
            }
            out.write_block(y0, n, z0, nz, block)
        }, &|label, i, n| progress(&format!("{stage}{label}"), i, n))?;
        out.finish()?;
        made.push(Tomogram {
            path,
            kind: kind.into(),
            bin: req.bin,
            thickness: req.params.thickness,
            method: format!("{:?}{}", req.params.method, if three_d { "+ctf3d" } else { "" }).to_lowercase(),
            phase_flipped: flip.is_some(),
            halves: None,
            look: None,
            z_offset: (req.params.y_slope == 0.0).then_some(req.params.z_offset),
            sloped: (req.params.y_slope != 0.0).then_some([req.params.z_offset, req.params.y_slope]),
            trust: None,
            pyramid_manifest: None,
            raw: None,
        });
    }
    if made.len() == 3 {
        made[0].halves = Some([made[1].path.clone(), made[2].path.clone()]);
    }
    let paths = made.iter().map(|t| t.path.clone()).collect();
    for t in made {
        d.add_tomogram(t);
    }
    d.save()?;
    Ok(Made { paths, backend, ms: now.elapsed().as_secs_f64() * 1e3, note: None })
}

/// Per-tilt CTF of the stack, kept in the dataset.
pub fn ctf(d: &mut Dataset, params: &crate::ctf::Params, n: usize, progress: Progress) -> Result<super::dataset::Ctf> {
    let img = open(&d.stack)?;
    let mut params = params.clone();
    // The pixel size given with the request wins (and is kept); else the dataset's or the header's.
    if params.pixel_a > 0.0 {
        d.optics.pixel_a = Some(params.pixel_a);
    } else {
        params.pixel_a = pixel_a(d, &img);
    }
    d.optics.kv = params.voltage_kv;
    d.optics.cs_mm = params.cs_mm;
    d.optics.amplitude = params.amp_contrast;
    let fits = super::ctf::fit_series(&img, d, &params, n, &|i, n| progress("CTF 拟合", i, n))?;
    d.ctf = Some(fits.clone());
    d.save()?;
    Ok(fits)
}

/// How a tomogram is built from aligned views.
pub struct Build<'a> {
    pub alignment: &'a super::Alignment,
    pub bin: usize,
    pub params: &'a recon::Params,
    /// Phase flip with this CTF (2D, or 3D with `ctf_3d`).
    pub ctf: Option<output::FlipWith<'a>>,
    pub ctf_3d: bool,
}

/// Reconstructs aligned, unflipped views (`output::aligned`); blocks of
/// [n rows][nz sections][w] go to `sink(y0, n, z0, nz, block)`.
pub fn build(
    how: &Build,
    mut stack: Vec<f32>,
    w: usize,
    h: usize,
    angles: &[f64],
    sink: &mut dyn FnMut(usize, usize, usize, usize, &[f32]) -> Result<()>,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<String> {
    let p = how.params;
    if p.y_slope != 0.0 {
        return sheared(how, stack, w, h, angles, sink, progress);
    }
    let thickness = p.thickness;
    match how.ctf {
        Some(ctf) if how.ctf_3d => {
            let px_out = ctf.2 * how.bin as f64;
            // Slabs thin enough that the defocus changes by at most SLAB_DEFOCUS
            // across one, even at the steepest tilt kept.
            let steep = angles.iter().map(|t| t.to_radians().cos()).fold(1.0, f64::min);
            let slab = ((SLAB_DEFOCUS * steep / px_out).floor() as usize).clamp(1, thickness);
            let slabs: Vec<usize> = (0..thickness).step_by(slab).collect();
            let mut backend = String::new();
            for (k, &z0) in slabs.iter().enumerate() {
                check_cancel()?;
                let nz = slab.min(thickness - z0);
                // Depth of this slab's centre: its offset in the slab's own geometry.
                let centre = z0 as f64 + (nz as f64 - 1.0) / 2.0 - (thickness as f64 - 1.0) / 2.0 + p.z_offset;
                let mut flipped = stack.clone();
                output::flip_views(&mut flipped, w, h, how.alignment, how.bin, ctf, centre);
                let g = recon::Geometry::new(w, nz, angles, centre)?;
                let views = recon::Views { data: &flipped, w, h, views: angles.len() };
                let label = format!("：3D CTF 第 {}/{} 层", k + 1, slabs.len());
                backend = recon::reconstruct(&views, &g, p, &mut |y0, n, block| sink(y0, n, z0, nz, &block), &|i, n| progress(&label, i, n))?;
            }
            Ok(backend)
        }
        ctf => {
            if let Some(ctf) = ctf {
                output::flip_views(&mut stack, w, h, how.alignment, how.bin, ctf, 0.0);
            }
            let g = recon::Geometry::new(w, thickness, angles, p.z_offset)?;
            let views = recon::Views { data: &stack, w, h, views: angles.len() };
            recon::reconstruct(&views, &g, p, &mut |y0, n, block| sink(y0, n, 0, thickness, &block), &|i, n| progress("", i, n))
        }
    }
}

/// `build` with `y_slope`: a tomogram thicker by the depth the slope spans,
/// of which each row keeps the window shifted by its whole-section offset.
fn sheared(
    how: &Build,
    stack: Vec<f32>,
    w: usize,
    h: usize,
    angles: &[f64],
    sink: &mut dyn FnMut(usize, usize, usize, usize, &[f32]) -> Result<()>,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<String> {
    let p = how.params;
    let (half, starts) = super::quality::slope_rows(h, p.y_slope);
    let params = recon::Params { thickness: p.thickness + 2 * half, y_slope: 0.0, ..p.clone() };
    let inner = Build { alignment: how.alignment, bin: how.bin, params: &params, ctf: how.ctf, ctf_3d: how.ctf_3d };
    let start = |y: usize| starts[y];
    let t = p.thickness as isize;
    build(&inner, stack, w, h, angles, &mut |y0, n, z0, nz, block| {
        for r in 0..n {
            let s = start(y0 + r);
            let (lo, hi) = ((z0 as isize - s).max(0), (z0 as isize + nz as isize - s).min(t));
            if lo >= hi {
                continue;
            }
            let k0 = (lo + s) as usize - z0;
            let rows: Vec<f32> = (0..(hi - lo) as usize).flat_map(|k| block[(r * nz + k0 + k) * w..(r * nz + k0 + k + 1) * w].iter().copied()).collect();
            sink(y0 + r, 1, lo as usize, (hi - lo) as usize, &rows)?;
        }
        Ok(())
    }, progress)
}

/// A tomogram in memory as [z][y][x] (sections along Z), for comparisons.
pub fn volume(how: &Build, stack: Vec<f32>, w: usize, h: usize, angles: &[f64]) -> Result<Vec<f32>> {
    let z = how.params.thickness;
    let mut v = vec![0f32; w * h * z];
    build(how, stack, w, h, angles, &mut |y0, n, z0, nz, block| {
        for y in 0..n {
            for k in 0..nz {
                let dst = ((z0 + k) * h + y0 + y) * w;
                v[dst..dst + w].copy_from_slice(&block[(y * nz + k) * w..(y * nz + k + 1) * w]);
            }
        }
        Ok(())
    }, &|_, _, _| {})?;
    Ok(v)
}

/// Wiener-like deconvolution (`deconv`) of a phase-flipped tomogram at the
/// series' median defocus; written as `<name>_deconv.mrc`.
pub fn deconvolve(d: &mut Dataset, source: Option<&str>, progress: Progress) -> Result<Made> {
    let now = std::time::Instant::now();
    let src = self::source(d, source)?.clone();
    let Some(ctf) = d.ctf.as_ref() else { bail!("先完成 CTF 估计") };
    let mut df: Vec<f64> = ctf.tilts.iter().map(|t| 0.5 * (t.df1 + t.df2)).collect();
    df.sort_by(f64::total_cmp);
    progress("反卷积", 0, 1);
    // The tomogram in a buffer that goes to a scratch file when memory is
    // short (`bigbuf`), read a section at a time: a 10 GB volume read whole
    // failed on a 32 GB server shared with other jobs.
    let img = open(&src.path)?;
    let shape = dims(&img);
    let px = output::pixel_a(&img);
    let plane = shape[0] * shape[1];
    let mut v = crate::bigbuf::Buf::zeros(plane * shape[2]);
    for z in 0..shape[2] {
        check_cancel()?;
        v[z * plane..(z + 1) * plane].copy_from_slice(&section(&img, z)?);
    }
    drop(img);
    let optics = crate::ctf::Optics::of(d.optics.kv, d.optics.cs_mm, d.optics.amplitude);
    let scratch = std::path::Path::new(&src.path).parent().unwrap_or(std::path::Path::new("."));
    super::deconv::deconvolve(&mut v, shape, px, df[df.len() / 2], &optics, scratch)?;
    crate::live::show_section("反卷积：中间层", &v, shape, shape[2] / 2, &[]);
    let path = output_path(d, crate::project_dirs::CLEAN, &format!("{}_deconv", stem_suffix(&src.path, &d.stack)));
    output::write_mrc(&path, &v, shape, px, false)?;
    progress("反卷积", 1, 1);
    let raw = if src.kind == "full" { Some(src.path.clone()) } else { src.raw.clone() };
    d.add_tomogram(Tomogram { path: path.clone(), kind: "deconvolved".into(), method: "wiener".into(), halves: None, look: None, raw, ..src });
    d.save()?;
    Ok(Made { paths: vec![path], backend: "CPU".into(), ms: now.elapsed().as_secs_f64() * 1e3, note: None })
}

/// A volume's values, either read into memory or mapped from a float32 MRC file.
pub enum Values {
    Read(Vec<f32>),
    Mapped(memmap2::Mmap, usize, usize),
}

impl std::ops::Deref for Values {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        match self {
            Values::Read(v) => v,
            // The map starts on a page and `at` is a multiple of 4, so the floats are aligned;
            // the length was checked against the file when it was mapped.
            Values::Mapped(m, at, n) => unsafe { std::slice::from_raw_parts(m.as_ptr().add(*at) as *const f32, *n) },
        }
    }
}

/// Like `load`, but a little-endian float32 MRC (what this program writes) is mapped
/// instead of read, so a big tomogram does not have to fit in memory.
pub fn load_mapped(path: &str) -> Result<(Values, [usize; 3], f64)> {
    let mapped = (|| -> Option<(memmap2::Mmap, usize, [usize; 3])> {
        if !cfg!(target_endian = "little") {
            return None;
        }
        let f = std::fs::File::open(path).ok()?;
        let m = unsafe { memmap2::Mmap::map(&f) }.ok()?;
        let word = |i: usize| -> Option<i32> { Some(i32::from_le_bytes(m.get(i * 4..i * 4 + 4)?.try_into().ok()?)) };
        let (nx, ny, nz, mode, ext) = (word(0)?, word(1)?, word(2)?, word(3)?, word(23)?);
        if mode != 2 || nx <= 0 || ny <= 0 || nz <= 0 || ext < 0 || m.get(212)? & 0xf0 != 0x40 {
            return None;
        }
        let (shape, at) = ([nx as usize, ny as usize, nz as usize], 1024 + ext as usize);
        let n = shape[0] * shape[1] * shape[2];
        (at % 4 == 0 && m.len() == at + n * 4).then_some((m, at, shape))
    })();
    match mapped {
        Some((m, at, shape)) => {
            let px = output::pixel_a(&open(path)?);
            let n = shape[0] * shape[1] * shape[2];
            Ok((Values::Mapped(m, at, n), shape, px))
        }
        None => {
            let (v, shape, px) = load(path)?;
            Ok((Values::Read(v), shape, px))
        }
    }
}

/// All sections of a volume, [z][y][x], with its shape and pixel size.
/// A tomogram as values (X fastest), its size and pixel size (Å).
pub fn load(path: &str) -> Result<(Vec<f32>, [usize; 3], f64)> {
    let img = open(path)?;
    let info = img.info();
    let (w, h, nz) = (info.width, info.height, info.size_z);
    let mut v = Vec::with_capacity(w * h * nz);
    for z in 0..nz {
        check_cancel()?;
        let (page, s) = info.locate(0, z, 0);
        let p = img.page(page)?;
        let p = &p[s.min(p.len() - 1)];
        let start = v.len();
        v.resize(start + w * h, 0.0);
        {
            use crate::image::Px;
            use rayon::prelude::*;
            crate::with_plane!(&p.data, src => v[start..]
                .par_iter_mut()
                .zip(&src[..w * h])
                .for_each(|(d, &s)| *d = s.to_f32() as f64 as f32));
        }
    }
    Ok((v, [w, h, nz], output::pixel_a(&img)))
}

/// The tomogram a later step works on: the one given, else the latest full one.
fn source<'a>(d: &'a Dataset, path: Option<&str>) -> Result<&'a Tomogram> {
    match path {
        Some(p) => d.tomograms.iter().find(|t| t.path == p),
        None => d.tomograms.iter().rev().find(|t| t.kind == "full"),
    }
    .ok_or_else(|| anyhow::anyhow!("先完成重构"))
}

fn default_denoise_steps() -> usize {
    150
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DenoiseStep {
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default = "default_denoise_steps")]
    pub steps: usize,
    /// `"icosym"` (default when omitted on 3D volumes) or `"n2n"` (legacy 2D Noise2Noise).
    #[serde(default)]
    pub method: Option<String>,
    /// Optional `.icosym` model path for ~2s Zero-Shot inference (0 training steps).
    #[serde(default)]
    pub model: Option<String>,
    /// Optional output path to save the trained `0.27 MB` `.icosym` checkpoint.
    #[serde(default)]
    pub save_model: Option<String>,
    /// Apply 3.5σ Rosenthal–Henderson raw-FSC spectral guard when even/odd halves exist.
    #[serde(default)]
    pub rh_guard: bool,
}

fn dataset_tilt_range(d: &Dataset) -> [f32; 2] {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &a in &d.angles {
        if a.is_finite() {
            lo = lo.min(a);
            hi = hi.max(a);
        }
    }
    if lo.is_finite() && hi.is_finite() && hi > lo + 5.0 {
        [lo as f32, hi as f32]
    } else {
        [-60.0, 60.0]
    }
}

fn read_volume_all(img: &OpenImage) -> Result<Vec<f32>> {
    let [w, h, nz] = dims(img);
    let mut out = Vec::with_capacity(w * h * nz);
    for z in 0..nz {
        check_cancel()?;
        out.extend_from_slice(&section(img, z)?);
    }
    Ok(out)
}

fn denoise_icosym(dev: &burn::tensor::Device, d: &mut Dataset, full: Tomogram, present: Option<[String; 2]>, req: &DenoiseStep, progress: Progress) -> Result<Made> {
    use crate::denoise_icosym::{self as ico, IcoSymConfig, IcoSymInferMode};
    let now = std::time::Instant::now();
    ico::clear_cancel();
    let tilt_range = dataset_tilt_range(d);
    let full_img = open(&full.path)?;
    let shape = dims(&full_img);
    let px = output::pixel_a(&full_img);
    let [w, h, nz] = shape;

    let halves_vols: Option<(Vec<f32>, Vec<f32>)> = if let Some([ref e, ref o]) = present {
        let ie = open(e)?;
        let io = open(o)?;
        if dims(&ie) != shape || dims(&io) != shape {
            bail!("奇偶半断层尺寸不一致");
        }
        Some((read_volume_all(&ie)?, read_volume_all(&io)?))
    } else {
        None
    };

    let (denoised, method_tag, note) = if let Some(model_path) = req.model.as_deref().filter(|s| !s.trim().is_empty()) {
        progress("IcoSym-3D 加载零样本模型", 0, 1);
        let active = ico::load_icosym_bundle(dev, Path::new(model_path))?;
        let mut out = if let Some((ref ev, ref od)) = halves_vols {
            ico::apply_icosym_zeroshot_with_progress(
                dev,
                &active.model,
                &[ev.as_slice(), od.as_slice()],
                shape,
                IcoSymInferMode::SinglePassFull,
                true,
                &mut |done, tot| progress("IcoSym-3D 零样本推理", done, tot),
            )?
        } else {
            let vol = read_volume_all(&full_img)?;
            ico::apply_icosym_zeroshot_single_with_progress(dev, &active.model, &vol, shape, true, &mut |done, tot| {
                progress("IcoSym-3D 零样本推理", done, tot);
            })?
        };
        let mut note = Some(format!("IcoSym-3D 零样本推理（模型来源：{}）", active.source));
        if req.rh_guard {
            if let Some((ref ev, ref od)) = halves_vols {
                let (g, rep) = ico::apply_rh_fsc_guard(&out, &[ev.as_slice(), od.as_slice()], shape, tilt_range, 32)?;
                out = g;
                note = Some(format!("IcoSym-3D 零样本 + 3.5σ RH-FSC 护栏（截止 {:.3} cyc/px）", rep.cutoff_cyc));
            }
        }
        ico::set_active_model(active.model, active.source, active.has_halves, req.rh_guard);
        (out, "icosym-zeroshot", note)
    } else if let Some((ref ev, ref od)) = halves_vols {
        let cfg = IcoSymConfig::for_dims(shape, if req.steps == 0 { 150 } else { req.steps }, tilt_range);
        let trained = ico::train_icosym_with_progress(dev, &[ev.as_slice(), od.as_slice()], shape, &cfg, &mut |s, n, _| {
            progress("IcoSym-3D 训练", s, n);
        })?;
        let mut out = ico::apply_icosym_full_dose_with_progress(
            dev,
            &trained,
            &[ev.as_slice(), od.as_slice()],
            shape,
            IcoSymInferMode::CrossFold,
            &mut |done, tot| progress("IcoSym-3D 推理", done, tot),
        )?;
        let mut note = Some(format!("IcoSym-3D（{} 参数，奇偶两半 CrossFold）", trained.report.param_count));
        if req.rh_guard {
            let (g, rep) = ico::apply_rh_fsc_guard(&out, &[ev.as_slice(), od.as_slice()], shape, tilt_range, 32)?;
            out = g;
            note = Some(format!("IcoSym-3D（{} 参数 + 3.5σ RH-FSC 护栏，截止 {:.3} cyc/px）", trained.report.param_count, rep.cutoff_cyc));
        }
        let active = ico::set_active_model(trained, full.path.clone(), true, req.rh_guard);
        if let Some(save_to) = req.save_model.as_deref().filter(|s| !s.trim().is_empty()) {
            ico::save_icosym_bundle(&active, Path::new(save_to))?;
        }
        (out, "icosym-halves", note)
    } else {
        let vol = read_volume_all(&full_img)?;
        let (ev, od, sdims) = ico::split_single_volume_for_self_supervised(&vol, shape)?;
        let cfg = IcoSymConfig::for_dims(sdims, if req.steps == 0 { 150 } else { req.steps }, tilt_range);
        let trained = ico::train_icosym_with_progress(dev, &[ev.as_slice(), od.as_slice()], sdims, &cfg, &mut |s, n, _| {
            progress("IcoSym-3D 训练（单断层 Z-交错）", s, n);
        })?;
        let out = ico::apply_icosym_zeroshot_single_with_progress(dev, &trained, &vol, shape, true, &mut |done, tot| {
            progress("IcoSym-3D 推理", done, tot);
        })?;
        let note = Some(format!("IcoSym-3D（{} 参数，单断层 Z-交错自监督）", trained.report.param_count));
        let active = ico::set_active_model(trained, full.path.clone(), false, false);
        if let Some(save_to) = req.save_model.as_deref().filter(|s| !s.trim().is_empty()) {
            ico::save_icosym_bundle(&active, Path::new(save_to))?;
        }
        (out, "icosym-single", note)
    };

    let mid = nz / 2;
    crate::live::show("IcoSym-3D 去噪：中间层", w, h, &denoised[mid * w * h..(mid + 1) * w * h], &[]);
    let path = output_path(d, crate::project_dirs::CLEAN, &format!("{}_icosym", stem_suffix(&full.path, &d.stack)));
    output::write_mrc(&path, &denoised, shape, px, false)?;
    d.add_tomogram(Tomogram { path: path.clone(), kind: "denoised".into(), method: method_tag.into(), halves: None, ..full });
    d.save()?;
    crate::compute::executed("IcoSym-3D 三维去噪", dev);
    Ok(Made { paths: vec![path], backend: "GPU".into(), ms: now.elapsed().as_secs_f64() * 1e3, note })
}

pub fn denoise(dev: &burn::tensor::Device, d: &mut Dataset, req: &DenoiseStep, progress: Progress) -> Result<Made> {
    use crate::denoise_learn::{Learned, Mode, TrainConfig};
    let now = std::time::Instant::now();
    let full = source(d, req.source.as_deref())?.clone();
    let present = full.halves.clone().filter(|[e, o]| Path::new(e).exists() && Path::new(o).exists());
    let method = req.method.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let explicit_icosym = matches!(method, Some("icosym" | "icosym3d" | "icosym-3d")) || req.model.is_some();
    let explicit_n2n = matches!(method, Some("n2n" | "noise2noise"));
    if !explicit_n2n {
        let probe = open(&full.path)?;
        let [w, h, nz] = dims(&probe);
        let n_vox = w.saturating_mul(h).saturating_mul(nz);
        const MAX_3D_VOXELS: usize = 256_000_000;
        if nz >= 16 && n_vox <= MAX_3D_VOXELS {
            drop(probe);
            return denoise_icosym(dev, d, full, present, req, progress);
        } else if explicit_icosym {
            if nz < 16 {
                bail!("IcoSym-3D 需要至少 16 层的三维断层（当前 {nz} 层）");
            }
            bail!("断层体素数 {w}×{h}×{nz} 超过 3D 内存安全上限，请先分箱（如 bin4/bin8）或改用逐层 N2N");
        }
    }
    // Section by section: a 2048×2048×600 tomogram is 10 GB as floats, and holding both
    // halves and the result at once (30 GB) was more than a 32 GB server could give.
    // Only the sampled training sections and a few working sections are ever in memory.
    let inputs: Vec<Arc<OpenImage>> = match &present {
        Some([e, o]) => vec![open(e)?, open(o)?],
        None => vec![open(&full.path)?],
    };
    let shape = dims(&inputs[0]);
    if inputs.iter().any(|i| dims(i) != shape) {
        bail!("奇偶半断层尺寸不一致");
    }
    let px = output::pixel_a(&inputs[0]);
    let [w, h, nz] = shape;
    let mode = if inputs.len() == 2 { Mode::Frames } else { Mode::Neighbours };
    // Training pairs: at most 64 sections spread over the depth.
    let picks: Vec<usize> = (0..nz).step_by((nz / 64).max(1)).collect();
    let mut pairs: Vec<(Vec<f32>, Option<Vec<f32>>)> = Vec::new();
    for &z in &picks {
        check_cancel()?;
        if mode == Mode::Frames {
            let (a, b) = (section(&inputs[0], z)?, section(&inputs[1], z)?);
            pairs.push((a.clone(), Some(b.clone())));
            pairs.push((b, Some(a)));
        } else if z + 1 < nz {
            pairs.push((section(&inputs[0], z)?, Some(section(&inputs[0], z + 1)?)));
        }
    }
    crate::denoise_learn::CANCEL.store(false, Ordering::SeqCst);
    let cfg = TrainConfig { steps: req.steps.clamp(20, 20000), ..Default::default() };
    // Every free card applies the network (sections handed out as cards
    // come free). Training stays on one: its steps are small (8 patches of
    // 64²), and split over two RTX 3090s they took as long as on one
    // (amax, 1000 steps, 72 s vs 71 s; both cards at 30–45 %).
    // TMV_SPLIT_TRAINING=1 splits the batch anyway.
    // The further cards are taken only when needed, so a long training
    // does not keep them from other jobs.
    let split = std::env::var_os("TMV_SPLIT_TRAINING").is_some();
    let mut gpus = if split { crate::multi_gpu::gpus(dev) } else { crate::multi_gpu::Gpus::one(dev) };
    let images: Vec<crate::denoise_learn::Img> = pairs.iter().map(|(a, b)| crate::denoise_learn::Img { a, b: b.as_deref(), w, h }).collect();
    let fit = crate::denoise_learn::fit(&gpus.devs, &images, mode, &cfg, &crate::denoise_learn::Fitting::default(), |s, n, _| progress("Noise2Noise 训练", s, n), &mut |_, _, _, _, _| {})?;
    if !split {
        gpus = crate::multi_gpu::gpus(dev);
    }
    drop(images);
    drop(pairs);
    let model = Learned { net: fit.net, mode, mean: fit.mean, std: fit.std, loss: fit.loss, source: full.path.clone(), bin: 1 };
    let path = output_path(d, crate::project_dirs::CLEAN, &format!("{}_n2n", stem_suffix(&full.path, &d.stack)));
    let mut file = output::VolumeFile::create(&path, shape, px)?;
    let mut done = 0;
    let model = &model;
    // Each section (of both halves) is read, denoised and written on its own.
    crate::multi_gpu::spread(gpus.len(), (0..nz).collect(), &|c, z: usize| {
        check_cancel()?;
        let mut out = vec![0.0f32; w * h];
        for input in &inputs {
            let r = model.apply(&gpus.devs[c], &section(input, z)?, w, h);
            for (o, x) in out.iter_mut().zip(r) {
                *o += x / inputs.len() as f32;
            }
        }
        Ok((z, out))
    }, &mut |(z, out): (usize, Vec<f32>)| {
        if z == nz / 2 {
            crate::live::show("去噪：中间层", w, h, &out, &[]);
        }
        file.write_block(0, h, z, 1, &out)?;
        done += 1;
        progress("去噪", done, nz);
        Ok(())
    })?;
    let path = file.finish()?;
    let raw = if full.kind == "full" { Some(full.path.clone()) } else { full.raw.clone() };
    d.add_tomogram(Tomogram { path: path.clone(), kind: "denoised".into(), method: if mode == Mode::Frames { "n2n-halves" } else { "n2n-neighbours" }.into(), halves: None, look: None, raw, ..full });
    d.save()?;
    crate::compute::executed("自监督去噪", dev);
    Ok(Made { paths: vec![path], backend: "GPU".into(), ms: now.elapsed().as_secs_f64() * 1e3, note: None })
}

fn dims(img: &OpenImage) -> [usize; 3] {
    let i = img.info();
    [i.width, i.height, i.size_z]
}

/// Section `z` of a volume as values (X fastest).
fn section(img: &OpenImage, z: usize) -> Result<Vec<f32>> {
    let info = img.info();
    let (w, h) = (info.width, info.height);
    let (page, s) = info.locate(0, z, 0);
    let p = img.page(page)?;
    let p = &p[s.min(p.len() - 1)];
    let mut v = vec![0.0f32; w * h];
    use crate::image::Px;
    use rayon::prelude::*;
    crate::with_plane!(&p.data, src => v
        .par_iter_mut()
        .zip(&src[..w * h])
        .for_each(|(d, &s)| *d = s.to_f32() as f64 as f32));
    Ok(v)
}

/// The part of a tomogram's name after the stack's stem (`rec_b4_flip`).
fn stem_suffix(path: &str, stack: &str) -> String {
    let stem = Path::new(stack).file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let name = Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or("");
    name.strip_prefix(stem).map(|s| s.trim_start_matches('_').to_string()).unwrap_or_else(|| name.to_string())
}

#[derive(Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WedgeStep {
    #[serde(default)]
    pub source: Option<String>,
    /// Training settings; None = chosen here (the UI sends none: one
    /// button, the settings that did best in the held-out-tilt tests).
    #[serde(default)]
    pub cfg: Option<crate::wedge::TrainConfig>,
    /// Train on the tomogram alone even when it has even/odd halves.
    #[serde(default)]
    pub single: bool,
    /// Give up when training looks set to take longer than this, seconds
    /// (judged after the first half minute); the error is `TooSlow`.
    #[serde(default)]
    pub budget_s: Option<f64>,
    /// When true, return and open the zero-retrain Self-Wiener (`2F/(1+F)`)
    /// display companion (`_wedge_wiener.mrc`) first; in halves mode, BOTH the
    /// full-bandwidth high-frequency volume (`_wedge.mrc`, for STA/quantitative
    /// analysis) and the Self-Wiener display companion (`_wedge_wiener.mrc`) are
    /// always written from the same single training pass.
    #[serde(default)]
    pub self_wiener: bool,
    /// Tri-Party Option 3 Hybrid Display: when true in halves mode (on GPU with `nz >= 16`),
    /// runs `IcoSym-3D` strictly on the SAME raw uncoupled halves (zero leakage into `Wedge3D`),
    /// fuses `IcoSym-3D` inside the measured support `M(k)` with `Wedge3D` inside `1 - M(k)`,
    /// and applies truth-anchored CTF-LF + RH-Guard + linear gold-bead split to `_wedge_wiener.mrc`
    /// while leaving full-bandwidth quantitative `_wedge.mrc` untouched.
    #[serde(default)]
    pub hybrid_icosym: bool,
    /// Optional `.icosym` model bundle for zero-shot Option 3 Hybrid display.
    #[serde(default)]
    pub denoise_model: Option<String>,
}

/// `wedge` stopped because its training would overrun `budget_s`.
#[derive(Debug)]
pub struct TooSlow {
    /// The projected training time, seconds.
    pub projected_s: f64,
}

impl std::fmt::Display for TooSlow {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "缺失楔补偿预计要 {:.0} 分钟，超出时限", self.projected_s / 60.0)
    }
}

impl std::error::Error for TooSlow {}

/// `wedge` cannot run: no GPU. Training on a CPU would take days, so the
/// step says so instead (process on a computer with a GPU, or over SSH).
#[derive(Debug)]
pub struct NoGpu;

impl std::fmt::Display for NoGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "缺失楔补偿需要 GPU：这台电脑没有可用的 GPU，请在有 GPU 的电脑上处理，或通过 SSH 在服务器上运行")
    }
}

impl std::error::Error for NoGpu {}

/// Even/odd halves: trained across the halves with each input's wedge
/// refilled (`TrainConfig::refill`), using our proven multi-dataset Grand-Slam
/// v2 configuration: fused NDHWC `BatchNorm` + AdamW (`wd=0.01`), 3-conv U-Net
/// (`base=16, levels=3`, 2.4M params), 32 Z-rotating zero-interpolation octahedral
/// symmetries `O_h` (`drop_zkept=3`: 32 Z-rotating deep-cone symmetries plus 4 asymmetric-wedge
/// mirrors when the tilt range is asymmetric, identical 32 on symmetric series; `free_turns=0.0`),
/// EMA teacher (`0.995`) with inference-
/// distribution BN recalibration, empirical colored refill noise from `even - odd`,
/// `cut_refill`, pure Wiener half-map `FSC(r)` corner-noise damping
/// (`freq_weight=-1.0`), three-regime physics `SkipKind::Auto`
/// (`FSC(0.35) >= 0.65 && FSC(0.20) >= 0.75 → On` for noiseless data, `FSC(0.05) >= 0.10 → 7³ Wiener FIR`
/// for all real cryo-ET data to block raw WBP high-freq aliasing spokes, `< 0.10 → Off`),
/// deep-cone polar wedge boost (`omega=2.0, deep_cone=0.5`), cosine LR annealing (`4e-4 → 4e-5`,
/// `lr_min_ratio=0.1`), Parseval-exact projected refill noise
/// (`refill_projected=true`), thickness/SNR-adaptive native-orientation `SSDU-tilt v2` with M5 Nyquist
/// symmetrization and leak-free `2n`-context cutting (`ssdu_auto=true`, `ssdu_ctx=true`),
/// `±4σ`-robust cross-half covariance sampling + N2N-unbiased per-cube RMS loss balancing,
/// automatic recursive smooth-Gaussian Auto-Pyramid up to 3 levels (`bin4 → bin2 → bin1` on full-res
/// volumes, `bin4 → bin2` on `10 Å/px` volumes; `max_xy >= 6 * cube`, `voxels >= 24M`, `dims/2 >= cube`),
/// and exact 4-fold Friedel-invariant TTA.
pub fn halves_config(card_mb: Option<u64>) -> crate::wedge::TrainConfig {
    let base = crate::wedge::TrainConfig {
        refill: true,
        refill_projected: true,
        signal: true,
        iterations: 3,
        batch: 4,
        lr: 4e-4,
        lr_min_ratio: 0.1,
        omega: 2.0,
        deep_cone: 0.5,
        free_turns: 0.0,
        norm: crate::wedge::NormKind::Batch,
        n_conv: 3,
        slope: 0.01,
        weight_decay: 0.01,
        oct: true,
        drop_zkept: 3,
        tta: 4,
        ema: 0.995,
        color_noise: true,
        cut_refill: true,
        freq_weight: -1.0,
        skip: crate::wedge::SkipKind::Auto,
        specimen_mask: true,
        auto_cont_crop: true,
        allow_gold_cont: true,
        ssdu_p: crate::wedge::SSDU_P_LOW_SNR,
        ssdu_auto: true,
        ssdu_ctx: true,
        stratified: true,
        pyramid: true,
        pyramid_max_depth: 3,
        self_wiener: false,
        adaptive_stop: true,
        ..Default::default()
    };
    match card_mb {
        _ if cfg!(target_os = "macos") => crate::wedge::TrainConfig { cube: 48, steps: 1400, count: 240, ..base },
        Some(mb) if mb >= 8_000 => crate::wedge::TrainConfig { cube: 64, steps: 2000, count: 240, ..base },
        _ => crate::wedge::TrainConfig { cube: 48, steps: 2000, count: 240, ..base },
    }
}

/// Populates network-embedded Forward `|CTF(s)|` amplitude loss parameters from dataset
/// optics/CTF when the source tomogram was reconstructed with phase flipping (`src.phase_flipped`)
/// and the caller did not provide an explicit `ctf_defocus_um` override. Automatically skips when:
/// 1. The first CTF zero does not sit strictly inside Nyquist (`pixel_a / d_zero1 > 0.42`, so no
///    2nd CTF lobe exists inside Nyquist to restore), OR
/// 2. Measured Thon-ring `fit_res` fails to reach the first CTF zero (`median_fit_res > 1.15 * d_zero1`).
pub(crate) fn apply_dataset_ctf(cfg: &mut crate::wedge::TrainConfig, d: &Dataset, src: &Tomogram, px: f64) {
    if cfg.display_bfactor > 0.0 && cfg.ctf_pixel_a <= 0.0 && px.is_finite() && px > 0.0 {
        cfg.ctf_pixel_a = px as f32;
    }
    if !src.phase_flipped || cfg.ctf_defocus_um > 0.0 || !px.is_finite() || px <= 0.0 {
        return;
    }
    let Some(ctf) = d.ctf.as_ref() else { return };
    let mut dfs: Vec<f64> = ctf
        .tilts
        .iter()
        .map(|t| 0.5 * (t.df1 + t.df2) * 1e-4)
        .filter(|v| v.is_finite() && *v > 0.05 && *v < 30.0)
        .collect();
    if dfs.is_empty() {
        return;
    }
    dfs.sort_by(f64::total_cmp);
    let df_um = dfs[dfs.len() / 2] as f32;
    let kv = if d.optics.kv.is_finite() && d.optics.kv > 0.0 { d.optics.kv as f32 } else { cfg.ctf_kv };
    let cs_mm = if d.optics.cs_mm.is_finite() && d.optics.cs_mm >= 0.0 { d.optics.cs_mm as f32 } else { cfg.ctf_cs_mm };
    let amp = if d.optics.amplitude.is_finite() && (0.0..1.0).contains(&d.optics.amplitude) {
        d.optics.amplitude as f32
    } else {
        cfg.ctf_amp_contrast
    };
    let d_z1 = crate::wedge::ctf_first_zero_a(df_um, kv, cs_mm, amp);
    if !d_z1.is_finite() || (px as f32) / d_z1 > crate::wedge::CTF_AMP_MAX_R_Z1 {
        return;
    }
    let mut fits: Vec<f64> = ctf
        .tilts
        .iter()
        .filter(|t| !t.estimated && t.fit_res.is_finite() && t.fit_res > 0.0 && t.fit_res < 500.0)
        .map(|t| t.fit_res)
        .collect();
    if !fits.is_empty() {
        fits.sort_by(f64::total_cmp);
        let med_fit_res = fits[fits.len() / 2] as f32;
        if med_fit_res > 1.15 * d_z1 {
            return;
        }
    }
    cfg.ctf_defocus_um = df_um;
    cfg.ctf_pixel_a = px as f32;
    cfg.ctf_kv = kv;
    cfg.ctf_cs_mm = cs_mm;
    cfg.ctf_amp_contrast = amp;
}

/// Memory of the card the training runs on, MB.
pub fn card_mb() -> Option<u64> {
    let cards = crate::resources::discover();
    let mask = std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default();
    let first = mask.split(',').next().unwrap_or("").trim().to_string();
    cards.iter().find(|g| !first.is_empty() && (g.uuid == first || g.index.to_string() == first)).or(cards.first()).map(|g| g.total_mb)
}

/// Views kept back from the half tomograms to check the wedge filling on.
struct KeptBack {
    angles: Vec<f64>,
    /// [view][y][x] from the even and from the odd frames.
    views: [Vec<f32>; 2],
}

/// What the check of the wedge filling needs (`wedge::Check`).
struct CheckData {
    /// Even and odd half tomograms made without the views kept back.
    halves: [Vec<f32>; 2],
    /// The tilts they were made from.
    tilts: Vec<f32>,
    held: KeptBack,
    /// Some of the views that were used.
    used: KeptBack,
    w: usize,
    h: usize,
    z_offset: f64,
    y_slope: f64,
    /// What the halves were reconstructed with.
    base: String,
}

/// Reconstructs the half tomograms of `src` again without the highest
/// tilts at both ends (two a side from 30 views on, else one), as `src`
/// was made as far as its record says (binning, thickness, depth, phase
/// flipping; SART as the one-click pipeline runs it, else WBP). Err: why
/// the check cannot be made for this tomogram.
fn check_data(d: &Dataset, src: &Tomogram, shape: [usize; 3], progress: Progress) -> Result<std::result::Result<CheckData, String>> {
    let (Some(even), Some(odd)) = (&d.even, &d.odd) else { return Ok(Err("没有奇偶帧半叠层".into())) };
    let (z_offset, y_slope) = match (src.z_offset, src.sloped) {
        (Some(z), _) => (z, 0.0),
        (None, Some([z, slope])) => (z, slope),
        _ => return Ok(Err("断层的深度位置没有记下，不能投影回倾转图像".into())),
    };
    let Some(a) = d.alignment.as_ref() else { return Ok(Err("没有对齐".into())) };
    // Positions among the views used, by tilt.
    let kept: Vec<usize> = (0..a.views.len()).filter(|&i| !a.views[i].excluded).collect();
    if kept.len() < 15 {
        return Ok(Err(format!("只有 {} 张倾转图像", kept.len())));
    }
    let mut by_tilt: Vec<usize> = (0..kept.len()).collect();
    by_tilt.sort_by(|&x, &y| a.views[kept[x]].refined().total_cmp(&a.views[kept[y]].refined()));
    let ends = if kept.len() >= 30 { 2 } else { 1 };
    let mut held: Vec<usize> = by_tilt[..ends].iter().chain(&by_tilt[by_tilt.len() - ends..]).copied().collect();
    held.sort_unstable();
    let rest: Vec<usize> = (0..kept.len()).filter(|j| !held.contains(j)).collect();
    let inner = &by_tilt[ends..by_tilt.len() - ends];
    let mut used: Vec<usize> = (0..9).map(|i| inner[i * (inner.len() - 1) / 8]).collect();
    used.dedup();
    let mut without = a.clone();
    for &j in &held {
        without.views[kept[j]].excluded = true;
    }
    let angle = |j: usize| a.views[kept[j]].refined();
    let sart = src.method.starts_with("sart");
    let params = recon::Params { thickness: src.thickness, z_offset, y_slope, ..if sart { recon::Params { method: recon::Method::Sart, iterations: 3, lambda: 0.5, ..Default::default() } } else { Default::default() } };
    let (mut halves, mut held_views, mut used_views, mut size) = (vec![], vec![], vec![], (0, 0));
    for (k, path) in [even, odd].into_iter().enumerate() {
        check_cancel()?;
        let img = open(path)?;
        output::validate(&img, a, src.bin)?;
        let stage = format!("缺失楔补偿：验证用的{}半", if k == 0 { "偶数帧" } else { "奇数帧" });
        let (mut all, w, h, _) = output::aligned(&img, a, src.bin, 0, 0, &|i, n| progress(&format!("{stage}：对齐叠层"), i, n))?;
        if [w, h, src.thickness] != shape {
            return Ok(Err("半叠层与断层的尺寸不一致".into()));
        }
        if src.phase_flipped {
            let Some(ctf) = d.ctf.as_ref() else { return Ok(Err("断层做过相位翻转，但数据集里没有 CTF".into())) };
            output::flip_views(&mut all, w, h, a, src.bin, (ctf, &d.optics, pixel_a(d, &img)), 0.0);
        }
        let pick = |set: &[usize]| -> Vec<f32> { set.iter().flat_map(|&j| all[j * w * h..(j + 1) * w * h].iter().copied()).collect() };
        held_views.push(pick(&held));
        used_views.push(pick(&used));
        let others = pick(&rest);
        drop(all);
        let angles: Vec<f64> = rest.iter().map(|&j| angle(j)).collect();
        progress(&stage, k, 2);
        // Already flipped: the build does not flip again.
        halves.push(volume(&Build { alignment: &without, bin: src.bin, params: &params, ctf: None, ctf_3d: false }, others, w, h, &angles)?);
        size = (w, h);
    }
    let pair = |mut v: Vec<Vec<f32>>| -> [Vec<f32>; 2] { let b = v.pop().unwrap(); [v.pop().unwrap(), b] };
    Ok(Ok(CheckData {
        halves: pair(halves),
        tilts: rest.iter().map(|&j| angle(j) as f32).collect(),
        held: KeptBack { angles: held.iter().map(|&j| angle(j)).collect(), views: pair(held_views) },
        used: KeptBack { angles: used.iter().map(|&j| angle(j)).collect(), views: pair(used_views) },
        w: size.0,
        h: size.1,
        z_offset,
        y_slope,
        base: if sart { "SART" } else { "WBP" }.into(),
    }))
}

/// Scores the network's results `out` for the check's half tomograms on
/// the views kept back (and some that were used), beside the half
/// tomograms themselves.
fn trust_of(c: &CheckData, out: [&[f32]; 2], shape: [usize; 3], steps: [usize; 2]) -> Result<super::dataset::WedgeTrust> {
    use super::quality::{score_halves, HeldViews};
    fn views<'a>(c: &CheckData, b: &'a KeptBack, k: usize) -> HeldViews<'a> {
        HeldViews { views: &b.views[k], w: c.w, h: c.h, angles: &b.angles, z_offset: c.z_offset, y_slope: c.y_slope }
    }
    let cross = |vols: [&[f32]; 2], b: &KeptBack| score_halves(vols, shape, [&views(c, b, 0), &views(c, b, 1)]);
    let base = [&c.halves[0][..], &c.halves[1][..]];
    let (filled, plain) = (cross(out, &c.held)?, cross(base, &c.held)?);
    // The lowest frequencies from the data: each half's own, so the other
    // half's views stay independent of it.
    let restored: Vec<Vec<f32>> = (0..2).map(|k| crate::wedge::restore_low(out[k].to_vec(), &c.halves[k], &c.halves[k], shape, &c.tilts, crate::wedge::LOW_HALF)).collect();
    let with_low = cross([&restored[0], &restored[1]], &c.held)?;
    let ((frc, frc_se), (base_frc, base_frc_se), (gain, gain_se)) = (filled.wide_mean(), plain.wide_mean(), filled.wide_better(&plain));
    let (low_frc, low_frc_restored) = (filled.frc()[0], with_low.frc()[0]);
    // The data's lowest frequencies stay unless they score worse on the
    // views kept back, in their own band or over the wide one.
    let restored_low = low_frc_restored >= low_frc && with_low.wide_mean().0 >= frc - frc_se;
    let passed = gain > 2.0 * gain_se;
    let line = format!("缺失楔补偿：留出倾转验证 FRC {frc:.2}（{} {base_frc:.2}）{}", c.base, if passed { "" } else { "，未通过验证：与不补偿相比没有显著提高" });
    Ok(super::dataset::WedgeTrust {
        checked: true,
        reason: None,
        passed,
        held_tilts: c.held.angles.clone(),
        frc,
        frc_se,
        base_frc,
        base_frc_se,
        base: c.base.clone(),
        gain,
        gain_se,
        per_view: filled.wide_per_view().into_iter().zip(plain.wide_per_view()).map(|(x, y)| [x, y]).collect(),
        used_frc: cross(out, &c.used)?.wide_mean().0,
        used_base_frc: cross(base, &c.used)?.wide_mean().0,
        low_frc,
        low_frc_restored,
        restored_low,
        steps,
        line,
        ..Default::default()
    })
}

/// Puts the check by place into `t` and its one number into the line.
fn record_map(t: &mut super::dataset::WedgeTrust, m: &crate::wedge::TrustMap, path: String) {
    let (free, seen) = (m.median(false), m.median(true));
    t.confidence_map = Some(path);
    t.map_side = m.side;
    t.map_offset = m.offset;
    t.map_corr = free.map(|(c, _)| c as f64);
    t.map_corr_seen = seen.map(|(c, _)| c as f64);
    if let Some((c, k)) = free.or(seen) {
        t.line.push_str(&format!("；楔内自检 {c:.2}（{k} 块{}）", if free.is_some() { "未参加训练" } else { "，都参加过训练" }));
    }
}

/// One tomogram: the IsoNet method with a σ1 pre-smooth (noise is not
/// filled into the wedge).
fn single_config() -> crate::wedge::TrainConfig {
    crate::wedge::TrainConfig { smooth: 1.0, ..Default::default() }
}

pub fn wedge(dev: &burn::tensor::Device, d: &mut Dataset, req: &WedgeStep, progress: Progress) -> Result<Made> {
    let now = std::time::Instant::now();
    let Some(a) = d.alignment.as_ref() else { bail!("先完成倾转对齐") };
    let used: Vec<_> = a.views.iter().filter(|v| !v.excluded).map(|v| v.refined()).collect();
    let range = [used.iter().copied().fold(f64::INFINITY, f64::min) as f32, used.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32];
    let src = source(d, req.source.as_deref())?.clone();
    // No training on a CPU (days): the unit tests do, and
    // TMV_WEDGE_ALLOW_CPU=1 for a trial run without a card.
    if *dev == burn::tensor::Device::flex() && !cfg!(test) && std::env::var_os("TMV_WEDGE_ALLOW_CPU").is_none() {
        return Err(NoGpu.into());
    }
    crate::wedge::CANCEL.store(false, Ordering::SeqCst);
    let started = std::time::Instant::now();
    let projected = std::sync::Mutex::new(None::<f64>);
    let tick = |p: crate::wedge::Progress| {
        if let (Some(budget), true) = (req.budget_s, p.iteration <= p.iterations) {
            let done = ((p.iteration.max(1) - 1) * p.steps + p.step) as f64 / (p.iterations * p.steps).max(1) as f64;
            let t = started.elapsed().as_secs_f64();
            if t > 30.0 && done > 0.0 && t / done > budget {
                *projected.lock().unwrap() = Some(t / done);
                crate::wedge::CANCEL.store(true, Ordering::SeqCst);
            }
        }
        if p.iteration > p.iterations {
            progress("缺失楔补偿：应用", p.step, p.steps)
        } else {
            // Counted over all rounds, so the time left covers the whole training.
            progress(&format!("缺失楔补偿：第 {}/{} 轮", p.iteration, p.iterations), (p.iteration.max(1) - 1) * p.steps + p.step, p.iterations * p.steps)
        }
    };
    let mut trust: Option<super::dataset::WedgeTrust> = None;
    let mut map: Option<crate::wedge::TrustMap> = None;
    // With even/odd halves one network denoises and fills the wedge
    // (Noise2Noise across the halves); else the IsoNet method on the one.
    let trained = (|| -> Result<_> { Ok(match (&src.halves, req.single) {
        (Some([even, odd]), false) => {
            // Mapped, not copied: the halves' pages are the files' own, so the
            // system can drop them again when memory is short (see `bigbuf`).
            let (a, shape, px) = load_mapped(even)?;
            let (b, odd_shape, odd_px) = load_mapped(odd)?;
            let raw = open(&src.path)?;
            let info = raw.info();
            let same_pixel = |p: f64| p.is_finite() && px.is_finite() && p > 0.0 && px > 0.0
                && (p - px).abs() <= 1e-5 * p.max(px).max(1.0);
            if shape != odd_shape || shape != [info.width, info.height, info.size_z]
                || !same_pixel(odd_px) || !same_pixel(output::pixel_a(&raw)) {
                bail!("两半体积与原始重构的尺寸或像素标定不一致，不能训练缺失楔补偿");
            }
            let tilts: Vec<f32> = used.iter().map(|&t| t as f32).collect();
            // Always resolve production defaults + dataset CTF first, so an L2 override
            // never silently drops CTF calibration unless the caller explicitly sets CTF params.
            let cfg = match &req.cfg {
                Some(custom) => {
                    let mut base = custom.clone();
                    if base.ctf_defocus_um <= 0.0 && base.ctf_pixel_a <= 0.0 {
                        apply_dataset_ctf(&mut base, d, &src, px);
                    } else if base.display_bfactor > 0.0 && base.ctf_pixel_a <= 0.0 && px.is_finite() && px > 0.0 {
                        base.ctf_pixel_a = px as f32;
                    }
                    base
                }
                None => {
                    let mut base = halves_config(card_mb());
                    apply_dataset_ctf(&mut base, d, &src, px);
                    base
                }
            };
            let prefer_wiener = req.self_wiener || cfg.self_wiener;
            let method = if cfg.refill { "halves-refill" } else if cfg.equivariant > 0.0 { "icecream" } else { "halves" };
            // The check on views kept back: part of the step, however long
            // the two extra reconstructions take on this computer.
            let total = cfg.iterations * cfg.steps;
            let dual = match check_data(d, &src, shape, progress)? {
                Ok(c) => {
                    let mut score = |r: [&[f32]; 2], at: usize| -> Result<bool> {
                        progress("缺失楔补偿：留出倾转验证", 0, 1);
                        let t = trust_of(&c, r, shape, [at, total])?;
                        let restore = t.restored_low;
                        trust = Some(t);
                        Ok(restore)
                    };
                    let check = crate::wedge::Check { even: &c.halves[0], odd: &c.halves[1], tilts: &c.tilts, score: &mut score };
                    let dual = crate::wedge::train_halves_and_apply_dual(dev, true, &a, &b, shape, &tilts, &cfg, Some(check), true, tick)?;
                    map = dual.fit.map.clone();
                    dual
                }
                Err(reason) => {
                    trust = Some(super::dataset::WedgeTrust { line: format!("缺失楔补偿：未做留出倾转验证（{reason}）"), reason: Some(reason), restored_low: true, ..Default::default() });
                    let dual = crate::wedge::train_halves_and_apply_dual(dev, true, &a, &b, shape, &tilts, &cfg, None, true, tick)?;
                    map = dual.fit.map.clone();
                    dual
                }
            };
            let mut wiener_disp = dual.wiener;
            if req.hybrid_icosym && shape[2] >= 16 && *dev != burn::tensor::Device::flex() {
                use crate::denoise_icosym::{self as ico, IcoSymConfig, IcoSymInferMode};
                ico::clear_cancel();
                let folds: [&[f32]; 2] = [&a[..], &b[..]];
                let tilt_range = range;
                let ico_res = if let Some(mp) = req.denoise_model.as_deref().filter(|s| !s.trim().is_empty()) {
                    progress("混合展示：IcoSym-3D 加载零样本模型", 0, 1);
                    ico::load_icosym_bundle(dev, Path::new(mp)).and_then(|active| {
                        ico::apply_icosym_zeroshot_with_progress(
                            dev,
                            &active.model,
                            &folds,
                            shape,
                            IcoSymInferMode::SinglePassFull,
                            true,
                            &mut |done, tot| progress("混合展示：IcoSym-3D 零样本推理", done, tot),
                        )
                    })
                } else {
                    let ico_cfg = IcoSymConfig::for_dims(shape, 150, tilt_range);
                    ico::train_icosym_with_progress(dev, &folds, shape, &ico_cfg, &mut |s, n, _| {
                        progress("混合展示：IcoSym-3D 训练", s, n);
                    })
                    .and_then(|trained| {
                        ico::apply_icosym_full_dose_with_progress(
                            dev,
                            &trained,
                            &folds,
                            shape,
                            IcoSymInferMode::CrossFold,
                            &mut |done, tot| progress("混合展示：IcoSym-3D 推理", done, tot),
                        )
                    })
                };
                if let Ok(ico_vol) = ico_res {
                    progress("混合展示：融合实测锥与缺失楔", 0, 1);
                    wiener_disp = Some(crate::wedge::fuse_measured_and_missing_display_buf(
                        &ico_vol,
                        &dual.raw,
                        &a,
                        &b,
                        shape,
                        &tilts,
                        &cfg,
                    ));
                }
            }
            let check_active = trust.as_ref().is_some_and(|t| t.checked);
            (dual.raw, wiener_disp, dual.pyramid_levels, check_active, shape, px, method, prefer_wiener)
        }
        _ => {
            let (v, shape, px) = load(&src.path)?;
            let cfg = req.cfg.clone().unwrap_or_else(single_config);
            (crate::wedge::train_and_apply(dev, &v, shape, range, &cfg, tick)?.into(), None, Vec::new(), false, shape, px, "isonet", false)
        }
    }) })();
    if let Some(projected_s) = *projected.lock().unwrap() {
        crate::wedge::CANCEL.store(false, Ordering::SeqCst);
        return Err(TooSlow { projected_s }.into());
    }
    let (raw_out, wiener_opt, pyramid_levels, check_active, shape, px, method, prefer_wiener) = trained?;
    if CANCEL.load(Ordering::SeqCst) {
        bail!("已取消");
    }
    let suffix = stem_suffix(&src.path, &d.stack);
    let raw_path = output_path(d, crate::project_dirs::CLEAN, &format!("{suffix}_wedge"));
    output::write_mrc(&raw_path, &raw_out, shape, px, false)?;
    let mut wiener_path: Option<String> = None;
    if let Some(wiener_out) = &wiener_opt {
        let wp = output_path(d, crate::project_dirs::CLEAN, &format!("{suffix}_wedge_wiener"));
        output::write_mrc(&wp, wiener_out, shape, px, false)?;
        wiener_path = Some(wp);
    }
    let pyramid_manifest = crate::wedge_pyramid::commit_pyramid_outputs(
        Path::new(&raw_path),
        wiener_path.as_deref().map(Path::new),
        shape,
        px,
        check_active,
        &pyramid_levels,
    )?
    .map(|p| p.to_string_lossy().into_owned());
    if prefer_wiener {
        if let Some(wiener_out) = &wiener_opt {
            crate::live::show_section("缺失楔补偿：Self-Wiener 展示版（中间层）", wiener_out, shape, shape[2] / 2, &[]);
        } else {
            crate::live::show_section("缺失楔补偿：中间层", &raw_out, shape, shape[2] / 2, &[]);
        }
    } else {
        crate::live::show_section("缺失楔补偿：中间层", &raw_out, shape, shape[2] / 2, &[]);
    }
    if let (Some(m), Some(t)) = (map, trust.as_mut()) {
        let map_path = output_path(d, crate::project_dirs::CLEAN, &format!("{suffix}_wedge_trust"));
        // Boxes with nothing to compare hold 0: no evidence either way.
        let values: Vec<f32> = m.corr.iter().map(|c| if c.is_finite() { *c } else { 0.0 }).collect();
        output::write_mrc(&map_path, &values, m.boxes, px * m.side as f64, false)?;
        record_map(t, &m, map_path);
    }
    let note = trust.as_ref().map(|t| t.line.clone());
    let parent_raw = if src.kind == "full" { Some(src.path.clone()) } else { src.raw.clone() };
    // Register the Self-Wiener display companion first, then the primary full-bandwidth
    // high-frequency volume so both appear in the dataset while `tomograms.last()` stays
    // the full-bandwidth quantitative output.
    if let Some(wp) = &wiener_path {
        d.add_tomogram(Tomogram {
            path: wp.clone(),
            kind: "wedge".into(),
            method: format!("{method}-wiener"),
            halves: None,
            look: None,
            trust: trust.clone(),
            pyramid_manifest: pyramid_manifest.clone(),
            raw: parent_raw.clone(),
            ..src.clone()
        });
    }
    d.add_tomogram(Tomogram {
        path: raw_path.clone(),
        kind: "wedge".into(),
        method: method.into(),
        halves: None,
        look: None,
        trust,
        pyramid_manifest,
        raw: parent_raw,
        ..src
    });
    d.save()?;
    crate::compute::executed("缺失楔学习与补全", dev);
    let paths = match wiener_path {
        Some(wp) if prefer_wiener => vec![wp, raw_path],
        Some(wp) => vec![raw_path, wp],
        None => vec![raw_path],
    };
    Ok(Made { paths, backend: "GPU".into(), ms: now.elapsed().as_secs_f64() * 1e3, note })
}

/// Segments the membranes of `source` (else the latest tomogram that is not
/// a half) into its label map. The user must have picked the model.
pub fn membranes(dev: &burn::tensor::Device, d: &mut Dataset, source: Option<&str>, progress: Progress) -> Result<Made> {
    membranes_pass(dev, d, source, crate::membrane::Pass::Official, progress)
}

/// `membranes` going over the tomogram as `pass` says.
pub fn membranes_pass(dev: &burn::tensor::Device, d: &mut Dataset, source: Option<&str>, pass: crate::membrane::Pass, progress: Progress) -> Result<Made> {
    let now = std::time::Instant::now();
    let src = match source {
        Some(p) => d.tomograms.iter().find(|t| t.path == p),
        None => d.tomograms.iter().rev().find(|t| t.kind != "even" && t.kind != "odd"),
    };
    let Some(src) = src.cloned() else { bail!("先完成重构") };
    let model = crate::membrane::model_path().ok_or_else(|| anyhow::anyhow!("先选择 MemBrain-seg 模型文件"))?;
    let r = crate::membrane::segment_file_pass(dev, &model, &src.path, pass, progress)?;
    Ok(Made { paths: vec![r.labels], backend: "GPU".into(), ms: now.elapsed().as_secs_f64() * 1e3, note: None })
}

#[cfg(test)]
mod layout {
    use super::*;
    use crate::project_dirs::{CLEAN, TOMOGRAMS};

    fn dataset(stack: &std::path::Path) -> Dataset {
        serde_json::from_value(serde_json::json!({ "version": 1, "stack": stack, "angles": [-30.0, 0.0, 30.0] })).unwrap()
    }

    #[test]
    fn outputs_go_to_the_step_folders_of_a_new_project() {
        let dir = tempfile::tempdir().unwrap();
        let mut d = dataset(&dir.path().join("ts.mrc"));
        let full = output_path(&d, TOMOGRAMS, "wbp_b4");
        let clean = output_path(&d, CLEAN, "wbp_b4_look_n2n");
        assert_eq!(full, dir.path().join("2_tomograms/ts_wbp_b4.mrc").to_string_lossy());
        assert_eq!(clean, dir.path().join("3_clean/ts_wbp_b4_look_n2n.mrc").to_string_lossy());
        assert!(dir.path().join("2_tomograms").is_dir() && dir.path().join("3_clean").is_dir());
        assert!(!dir.path().join("1_motion").exists() && !dir.path().join("4_sta").exists());
        // An unlisted existing file is kept: the next gets _2; a listed one is replaced.
        std::fs::write(&full, b"x").unwrap();
        assert_eq!(output_path(&d, TOMOGRAMS, "wbp_b4"), dir.path().join("2_tomograms/ts_wbp_b4_2.mrc").to_string_lossy());
        d.tomograms.push(Tomogram { path: full.clone(), kind: "full".into(), bin: 4, thickness: 1, method: "wbp".into(), phase_flipped: false, halves: None, look: None, z_offset: None, sloped: None, trust: None, pyramid_manifest: None, raw: None });
        assert_eq!(output_path(&d, TOMOGRAMS, "wbp_b4"), full);
    }

    #[test]
    fn a_stack_in_the_motion_folder_puts_them_beside_it_not_inside_it() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("1_motion")).unwrap();
        let d = dataset(&dir.path().join("1_motion/ts.mrc"));
        assert_eq!(output_path(&d, TOMOGRAMS, "wbp_b4"), dir.path().join("2_tomograms/ts_wbp_b4.mrc").to_string_lossy());
    }

    #[test]
    fn an_old_flat_project_gets_its_outputs_beside_the_stack_as_before() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("ts.tomo.json"), b"{}").unwrap();
        let d = dataset(&dir.path().join("ts.mrc"));
        assert_eq!(output_path(&d, TOMOGRAMS, "wbp_b4"), dir.path().join("ts_wbp_b4.mrc").to_string_lossy());
        assert_eq!(output_path(&d, CLEAN, "wbp_b4_n2n"), dir.path().join("ts_wbp_b4_n2n.mrc").to_string_lossy());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}

#[cfg(test)]
mod wedge_acceptance {
    use super::*;

    fn fixture(dir: &std::path::Path, halves: bool) -> Dataset {
        let path = |s: &str| dir.join(s).to_string_lossy().into_owned();
        let angles = [-60.0, -30.0, 0.0, 30.0, 60.0];
        let values: Vec<f32> = (0..16usize.pow(3)).map(|i| 5.0 + ((i % 16) as f32 * 0.4).sin() + ((i / 256) as f32 * 0.3).cos()).collect();
        for name in ["source.mrc", "even.mrc", "odd.mrc"] {
            output::write_mrc(&path(name), &values, [16; 3], 11.0, false).unwrap();
        }
        let views: Vec<serde_json::Value> = angles.iter().enumerate().map(|(i, a)| serde_json::json!({
            "fileIndex":i,"angle":a,"residual":0.0,"shift":[0.0,0.0],"mag":1.0,"rotation":0.0,"tilt":a,"cc":1.0,"contours":0,"flagged":false,"excluded":false
        })).collect();
        serde_json::from_value(serde_json::json!({
            "version":1,"stack":path("stack.mrc"),"angles":angles,
            "optics":{"kv":300.0,"csMm":2.7,"amplitude":0.07,"pixelA":2.75},
            "alignment":{"width":64,"height":64,"bin":1,"axis":90.0,"patch":{"nx":2,"ny":2,"size":16},"residual":0.0,"quality":"test","views":views,"tracks":{"observations":[],"points":0,"cc":[],"counts":[]},"ms":0.0},
            "tomograms":[{"path":path("source.mrc"),"kind":"full","bin":4,"thickness":16,"method":"wbp","halves":if halves {Some([path("even.mrc"),path("odd.mrc")])}else{None}}]
        })).unwrap()
    }

    fn settings() -> crate::wedge::TrainConfig {
        crate::wedge::TrainConfig { cube:16, count:2, iterations:1, steps:2, batch:2, base:2, levels:2, seed:7, equivariant:2.0, equi_from:0.5, ..Default::default() }
    }

    #[test]
    fn wedge_stage_preserves_source_grid_and_records_the_selected_method() {
        let dev = burn::tensor::Device::flex();
        for (halves, single, method) in [(false,false,"isonet"),(true,true,"isonet"),(true,false,"icecream"),(true,false,"halves-refill")] {
            let dir = tempfile::tempdir().unwrap();
            let mut d = fixture(dir.path(), halves);
            let original = std::fs::read(&d.tomograms[0].path).unwrap();
            let cfg = if method == "halves-refill" { crate::wedge::TrainConfig { refill:true, equivariant:0.0, ..settings() } } else { settings() };
            let req = WedgeStep { source:None, cfg:Some(cfg), single, budget_s:None, self_wiener:false, ..Default::default() };
            let made = wedge(&dev, &mut d, &req, &|_,_,_| {}).unwrap();
            let (values, shape, px) = load(&made.paths[0]).unwrap();
            assert_eq!(shape, [16;3]);
            assert!((px - 11.0).abs() < 1e-5);
            assert!(values.iter().all(|v| v.is_finite()));
            assert_eq!(std::fs::read(&d.tomograms[0].path).unwrap(), original);
            let saved = d.tomograms.last().unwrap();
            assert_eq!((saved.kind.as_str(), saved.method.as_str(), saved.bin), ("wedge", method, 4));
            assert!(saved.halves.is_none());
            let restored = Dataset::open(&d.stack, 5, None).unwrap();
            assert_eq!(restored.tomograms.last().unwrap().path, made.paths[0]);
        }
    }

    /// A tomogram made with a slope along Y, put back level, is the level
    /// reconstruction it was cut from: what the check of the wedge filling
    /// projects to compare with the views kept back.
    #[test]
    fn a_sloped_tomogram_puts_back_into_its_level_volume() {
        use super::super::quality::{slope_rows, unslope};
        let (n, z) = (24usize, 8usize);
        let angles: Vec<f64> = (-6..=6).map(|i| i as f64 * 10.0).collect();
        let mut seed = 3u64;
        let stack: Vec<f32> = (0..n * n * angles.len()).map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5 }).collect();
        let views: Vec<serde_json::Value> = angles.iter().enumerate().map(|(i, a)| serde_json::json!({
            "fileIndex":i,"angle":a,"residual":0.0,"shift":[0.0,0.0],"mag":1.0,"rotation":0.0,"tilt":a,"cc":1.0,"contours":0,"flagged":false,"excluded":false
        })).collect();
        let a: super::super::Alignment = serde_json::from_value(serde_json::json!({
            "width":n,"height":n,"bin":1,"axis":0.0,"patch":{"nx":2,"ny":2,"size":16},"residual":0.0,"quality":"test","views":views,"tracks":{"observations":[],"points":0,"cc":[],"counts":[]},"ms":0.0
        })).unwrap();
        let slope = 0.15;
        let (half, starts) = slope_rows(n, slope);
        assert!(half > 0 && starts.iter().all(|&s| (0..=2 * half as isize).contains(&s)));
        let make = |thickness: usize, y_slope: f64| {
            let params = recon::Params { thickness, y_slope, z_offset: 1.5, ..Default::default() };
            volume(&Build { alignment: &a, bin: 1, params: &params, ctf: None, ctf_3d: false }, stack.clone(), n, n, &angles).unwrap()
        };
        let (sloped, level) = (make(z, slope), make(z + 2 * half, 0.0));
        let (back, deep) = unslope(&sloped, n, n, z, slope);
        assert_eq!(deep, z + 2 * half);
        let scale = level.iter().fold(0f32, |m, v| m.max(v.abs()));
        for y in 0..n {
            for k in 0..deep {
                let inside = (starts[y]..starts[y] + z as isize).contains(&(k as isize));
                for x in 0..n {
                    let (got, want) = (back[(k * n + y) * n + x], if inside { level[(k * n + y) * n + x] } else { 0.0 });
                    assert!((got - want).abs() <= 1e-4 * scale, "y {y} section {k} x {x}: {got} vs {want}");
                }
            }
        }
    }

    /// With half stacks and a level tomogram the step keeps the highest
    /// tilts back, scores the filling on them and records it.
    #[test]
    fn wedge_stage_checks_itself_on_views_kept_back() {
        let dev = burn::tensor::Device::flex();
        let dir = tempfile::tempdir().unwrap();
        let path = |s: &str| dir.path().join(s).to_string_lossy().into_owned();
        let (n, z) = (32usize, 16usize);
        let angles: Vec<f64> = (-10..=10).map(|i| i as f64 * 6.0).collect();
        // A specimen of a few blobs, projected, with noise of its own per half.
        let truth: Vec<f32> = (0..n * n * z).map(|i| {
            let p = [(i % n) as f32, ((i / n) % n) as f32, (i / (n * n)) as f32];
            [([10.0, 12.0, 6.0], 2.5), ([21.0, 18.0, 9.0], 3.0), ([15.0, 24.0, 8.0], 2.0)].iter().map(|(c, r): &([f32; 3], f32)| (-(0..3).map(|k| (p[k] - c[k]).powi(2)).sum::<f32>() / (2.0 * r * r)).exp()).sum()
        }).collect();
        let clean: Vec<f32> = angles.iter().flat_map(|&t| super::super::quality::project(&truth, n, n, z, t, 0.0).unwrap()).collect();
        let mut seed = 9u64;
        let mut noisy = || -> Vec<f32> { clean.iter().map(|v| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); v + 0.3 * ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) }).collect() };
        let (even, odd) = (noisy(), noisy());
        output::write_mrc(&path("stack.mrc"), &clean, [n, n, angles.len()], 11.0, false).unwrap();
        output::write_mrc(&path("even_stack.mrc"), &even, [n, n, angles.len()], 11.0, false).unwrap();
        output::write_mrc(&path("odd_stack.mrc"), &odd, [n, n, angles.len()], 11.0, false).unwrap();
        for (name, v) in [("source.mrc", &clean), ("even.mrc", &even), ("odd.mrc", &odd)] {
            let all: Vec<usize> = (0..angles.len()).collect();
            let vol = crate::wedge_d1::wbp(v, n, n, &angles, &all, z).unwrap();
            output::write_mrc(&path(name), &vol, [n, n, z], 11.0, false).unwrap();
        }
        let views: Vec<serde_json::Value> = angles.iter().enumerate().map(|(i, a)| serde_json::json!({
            "fileIndex":i,"angle":a,"residual":0.0,"shift":[0.0,0.0],"mag":1.0,"rotation":0.0,"tilt":a,"cc":1.0,"contours":0,"flagged":false,"excluded":false
        })).collect();
        let mut d: Dataset = serde_json::from_value(serde_json::json!({
            "version":1,"stack":path("stack.mrc"),"even":path("even_stack.mrc"),"odd":path("odd_stack.mrc"),"angles":angles,
            "optics":{"kv":300.0,"csMm":2.7,"amplitude":0.07,"pixelA":11.0},
            "alignment":{"width":n,"height":n,"bin":1,"axis":0.0,"patch":{"nx":2,"ny":2,"size":16},"residual":0.0,"quality":"test","views":views,"tracks":{"observations":[],"points":0,"cc":[],"counts":[]},"ms":0.0},
            "tomograms":[{"path":path("source.mrc"),"kind":"full","bin":1,"thickness":z,"method":"wbp","zOffset":0.0,"halves":[path("even.mrc"),path("odd.mrc")]}]
        })).unwrap();
        let cfg = crate::wedge::TrainConfig { cube:16, count:4, iterations:1, steps:10, batch:2, base:4, levels:2, seed:7, refill:true, lr:1e-3, ..Default::default() };
        let made = wedge(&dev, &mut d, &WedgeStep { source:None, cfg:Some(cfg), single:false, budget_s:None, self_wiener:false, ..Default::default() }, &|_,_,_| {}).unwrap();
        let saved = d.tomograms.last().unwrap();
        assert_eq!((saved.kind.as_str(), saved.method.as_str()), ("wedge", "halves-refill"));
        let t = saved.trust.as_ref().expect("a trust record");
        assert!(t.checked && t.reason.is_none(), "{t:?}");
        assert_eq!(t.held_tilts, vec![-60.0, 60.0]);
        assert_eq!((t.per_view.len(), t.steps, t.base.as_str()), (2, [3, 10], "WBP"));
        for v in [t.frc, t.frc_se, t.base_frc, t.gain, t.gain_se, t.used_frc, t.used_base_frc, t.low_frc, t.low_frc_restored] {
            assert!(v.is_finite(), "{t:?}");
        }
        // The half tomograms without the two views still say something
        // about them; views that were used agree better than views kept back.
        assert!(t.base_frc > 0.2 && t.used_base_frc > t.base_frc, "{t:?}");
        assert!(t.line.starts_with("缺失楔补偿：留出倾转验证 FRC ") && t.line.contains("（WBP "), "{}", t.line);
        assert_eq!(made.note.as_deref(), Some(t.line.as_str()));
        // The check by place: one value per 16³ box, in an MRC beside the result.
        let map = t.confidence_map.as_ref().expect("a map of the check by place");
        let (values, dims, _) = load(map).unwrap();
        assert_eq!((dims, t.map_side, t.map_offset), ([2, 2, 1], 16, [0, 0, 0]));
        assert!(values.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)), "{values:?}");
        assert!(t.map_corr.or(t.map_corr_seen).is_some() && t.line.contains("楔内自检"), "{t:?}");
        // Kept with the dataset.
        let again = Dataset::open(&d.stack, angles.len(), None).unwrap();
        assert_eq!(again.tomograms.last().unwrap().trust.as_ref().unwrap().line, t.line);
        // Without half stacks the step still runs, and says why it made no check.
        d.even = None;
        let cfg = crate::wedge::TrainConfig { cube:16, count:2, iterations:1, steps:2, batch:2, base:2, levels:2, seed:7, refill:true, ..Default::default() };
        wedge(&dev, &mut d, &WedgeStep { source:None, cfg:Some(cfg), single:false, budget_s:None, self_wiener:false, ..Default::default() }, &|_,_,_| {}).unwrap();
        let t = d.tomograms.last().unwrap().trust.clone().unwrap();
        assert!(!t.checked && t.reason.is_some() && t.line.contains("未做留出倾转验证"), "{t:?}");
    }

    #[test]
    fn display_processing_still_uses_the_original_independent_halves() {
        use super::super::dataset::{Ctf, TiltCtf};
        let dev = burn::tensor::Device::flex();
        let dir = tempfile::tempdir().unwrap();
        let mut d = fixture(dir.path(), true);
        let raw = d.tomograms[0].path.clone();
        d.ctf = Some(Ctf { gradient: 0, gradient_confidence: 0.0, pretilt_x: 0.0, tilts: vec![TiltCtf { z: 0, df1: 20000.0, df2: 20000.0, angle: 0.0, fit_res: 30.0, score: 1.0, estimated: false }] });
        let denoised = denoise(&dev, &mut d, &DenoiseStep { source: Some(raw.clone()), steps: 10, method: Some("icosym".into()), ..Default::default() }, &|_, _, _| {}).unwrap().paths.remove(0);
        let display = deconvolve(&mut d, Some(&denoised), &|_,_,_| {}).unwrap().paths.remove(0);
        assert!(d.tomograms.last().unwrap().halves.is_none());
        let (selected, paired) = super::super::auto::display_wedge_source(&d, &raw, &display);
        assert!(paired);
        let req = WedgeStep { source:Some(selected.to_owned()),cfg:Some(crate::wedge::TrainConfig { refill:true, equivariant:0.0, ..settings() }),single:false,budget_s:None,self_wiener:false, ..Default::default() };
        // The step's result is the display tomogram: nothing deconvolved after it.
        let final_path = wedge(&dev, &mut d, &req, &|_,_,_| {}).unwrap().paths.remove(0);
        assert_eq!(d.tomograms.last().unwrap().method, "halves-refill");
        let (values, shape, px) = load(&final_path).unwrap();
        assert_eq!(shape, [16;3]);
        assert!((px-11.0).abs()<1e-5 && values.iter().all(|x|x.is_finite()));
        std::fs::remove_file(dir.path().join("odd.mrc")).unwrap();
        assert_eq!(super::super::auto::display_wedge_source(&d, &raw, &display), (display.as_str(), false));
    }

    #[test]
    fn mismatched_half_grids_fail_before_training_or_saving() {
        for (name, shape, px) in [("odd.mrc",[32,16,8],11.0),("odd.mrc",[16;3],22.0),
            ("source.mrc",[32,16,8],11.0),("source.mrc",[16;3],22.0)] {
            let dir = tempfile::tempdir().unwrap();
            let mut d = fixture(dir.path(),true);
            let bad = dir.path().join(name);
            output::write_mrc(bad.to_str().unwrap(), &vec![1.0;4096],shape,px,false).unwrap();
            d.save().unwrap();
            let metadata = super::super::dataset::path_for(&d.stack);
            let before = std::fs::read(&metadata).unwrap();
            let req = WedgeStep { source:None,cfg:Some(settings()),single:false,budget_s:None,self_wiener:false, ..Default::default() };
            let err = wedge(&burn::tensor::Device::flex(), &mut d, &req, &|_,_,_| {}).err().expect("incompatible half grid must fail");
            assert!(err.to_string().contains("尺寸或像素标定不一致"),"{err:#}");
            assert_eq!(d.tomograms.len(),1);
            assert_eq!(std::fs::read(metadata).unwrap(),before);
            assert!(!std::fs::read_dir(dir.path()).unwrap().any(|p|p.unwrap().file_name().to_string_lossy().contains("_wedge")));
        }
    }

    /// Real 30-second estimator / cancellation path, kept out of routine CI.
    #[test]
    #[ignore]
    fn wedge_budget_skip_leaves_no_output_and_allows_the_next_run() {
        let dir = tempfile::tempdir().unwrap();
        let mut d = fixture(dir.path(), true);
        d.save().unwrap();
        let before = std::fs::read(super::super::dataset::path_for(&d.stack)).unwrap();
        let mut cfg = settings();
        cfg.steps = 1_000_000;
        let req = WedgeStep { source:None, cfg:Some(cfg), single:false, budget_s:Some(0.001), self_wiener:false, ..Default::default() };
        let err = wedge(&burn::tensor::Device::flex(), &mut d, &req, &|_,_,_| {}).err().expect("budget should stop training");
        assert!(err.downcast_ref::<TooSlow>().is_some(), "{err:#}");
        assert_eq!(d.tomograms.len(), 1);
        assert_eq!(std::fs::read(super::super::dataset::path_for(&d.stack)).unwrap(), before);
        assert!(!std::fs::read_dir(dir.path()).unwrap().any(|p| p.unwrap().file_name().to_string_lossy().contains("wedge")));
        assert!(!crate::wedge::CANCEL.load(Ordering::SeqCst));
        let req = WedgeStep { source:None, cfg:Some(settings()), single:false, budget_s:None, self_wiener:false, ..Default::default() };
        assert!(wedge(&burn::tensor::Device::flex(), &mut d, &req, &|_,_,_| {}).is_ok());
    }

    #[test]
    fn halves_config_enables_drop_zkept_ssdu_auto_and_gold_cont_crop() {
        for card in [None, Some(6_000), Some(24_000)] {
            let cfg = halves_config(card);
            assert!(cfg.oct);
            assert_eq!(cfg.drop_zkept, 3);
            assert!(cfg.ssdu_auto);
            assert!(cfg.ssdu_ctx);
            assert!(cfg.refill_projected);
            assert_eq!(cfg.ssdu_p, crate::wedge::SSDU_P_LOW_SNR);
            assert!(cfg.auto_cont_crop);
            assert!(cfg.allow_gold_cont);
            assert!(cfg.stratified);
            assert!(cfg.pyramid);
            assert_eq!(cfg.pyramid_max_depth, 3);
            assert_eq!(cfg.omega, 2.0);
            assert_eq!(cfg.deep_cone, 0.5);
            assert_eq!(cfg.lr_min_ratio, 0.1);
            assert_eq!(cfg.skip, crate::wedge::SkipKind::Auto);
        }
    }

    #[test]
    fn wedge_halves_writes_both_highfreq_and_self_wiener_display() {
        let dev = burn::tensor::Device::flex();
        for prefer_wiener in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let mut d = fixture(dir.path(), true);
            let cfg = crate::wedge::TrainConfig { refill: true, equivariant: 0.0, ..settings() };
            let req = WedgeStep { source: None, cfg: Some(cfg), single: false, budget_s: None, self_wiener: prefer_wiener, ..Default::default() };
            let made = wedge(&dev, &mut d, &req, &|_, _, _| {}).unwrap();
            assert_eq!(made.paths.len(), 2, "halves mode must produce both high-freq and Self-Wiener display files");
            assert!(made.paths.iter().all(|p| std::path::Path::new(p).exists()));
            if prefer_wiener {
                assert!(made.paths[0].ends_with("_wedge_wiener.mrc"), "got {}", made.paths[0]);
                assert!(made.paths[1].ends_with("_wedge.mrc"), "got {}", made.paths[1]);
            } else {
                assert!(made.paths[0].ends_with("_wedge.mrc"), "got {}", made.paths[0]);
                assert!(made.paths[1].ends_with("_wedge_wiener.mrc"), "got {}", made.paths[1]);
            }
            assert!(d.tomograms.iter().any(|t| t.method == "halves-refill"));
            assert!(d.tomograms.iter().any(|t| t.method == "halves-refill-wiener"));
            assert_eq!(d.tomograms.last().unwrap().method, "halves-refill");
        }
    }

    #[test]
    fn apply_dataset_ctf_populates_only_for_phase_flipped_tomograms() {
        let dir = tempfile::tempdir().unwrap();
        let mut d = Dataset::open(&dir.path().join("s.mrc").to_string_lossy(), 3, Some(5.4)).unwrap();
        d.optics = super::super::dataset::Optics { kv: 300.0, cs_mm: 2.7, amplitude: 0.07, pixel_a: Some(5.4) };
        d.ctf = Some(super::super::dataset::Ctf {
            gradient: 1,
            gradient_confidence: 0.0,
            pretilt_x: 0.0,
            tilts: vec![
                super::super::dataset::TiltCtf { z: 0, df1: 38_000.0, df2: 38_400.0, angle: 0.0, fit_res: 10.0, score: 0.5, estimated: false },
                super::super::dataset::TiltCtf { z: 1, df1: 39_500.0, df2: 39_700.0, angle: 0.0, fit_res: 10.0, score: 0.5, estimated: false },
                super::super::dataset::TiltCtf { z: 2, df1: 41_000.0, df2: 41_200.0, angle: 0.0, fit_res: 10.0, score: 0.5, estimated: false },
            ],
        });
        let mut src = Tomogram {
            path: "t.mrc".into(), kind: "full".into(), bin: 1, thickness: 480, method: "wbp+ctf3d".into(),
            phase_flipped: false, halves: None, look: None, z_offset: None, sloped: None, trust: None,
            pyramid_manifest: None, raw: None,
        };
        let mut cfg = halves_config(Some(24_000));
        apply_dataset_ctf(&mut cfg, &d, &src, 5.4);
        assert_eq!(cfg.ctf_defocus_um, 0.0, "non-phase-flipped tomogram must not enable forward |CTF| loss");

        src.phase_flipped = true;
        apply_dataset_ctf(&mut cfg, &d, &src, 5.4);
        assert!((cfg.ctf_defocus_um - 3.96).abs() < 1e-3, "got {}", cfg.ctf_defocus_um);
        assert!((cfg.ctf_pixel_a - 5.4).abs() < 1e-4);
        assert!((cfg.ctf_kv - 300.0).abs() < 1e-3);
        assert!((cfg.ctf_cs_mm - 2.7).abs() < 1e-3);
        assert!((cfg.ctf_amp_contrast - 0.07).abs() < 1e-4);
        assert!((cfg.ctf_reg - 0.04).abs() < 1e-4);

        // Binned lamella (13.48 A/px at 3.96 um -> r_z1 = 0.477 > 0.42) must auto-skip CTF loss
        // while still propagating pixel_a if display_bfactor is enabled.
        let mut cfg_coarse = halves_config(Some(24_000));
        cfg_coarse.display_bfactor = 150.0;
        apply_dataset_ctf(&mut cfg_coarse, &d, &src, 13.48);
        assert_eq!(cfg_coarse.ctf_defocus_um, 0.0, "r_z1 > 0.42 must skip forward |CTF| loss");
        assert!((cfg_coarse.ctf_pixel_a - 13.48).abs() < 1e-3, "display_bfactor still needs pixel_a");

        // Thick low-SNR lamella whose Thon-ring fit died before Zero #1 (fit_res = 42 A > 1.15 * 28.2 A)
        // must auto-skip forward |CTF| loss even at fine bin1 sampling (5.4 A/px)!
        d.ctf.as_mut().unwrap().tilts.iter_mut().for_each(|t| t.fit_res = 42.0);
        let mut cfg_poor_fit = halves_config(Some(24_000));
        apply_dataset_ctf(&mut cfg_poor_fit, &d, &src, 5.4);
        assert_eq!(cfg_poor_fit.ctf_defocus_um, 0.0, "poor Thon-ring fit_res must skip forward |CTF| loss");
    }
}
