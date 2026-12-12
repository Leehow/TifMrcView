//! MRC / MRC2014 reader (cryo-EM maps, tomograms and particle stacks).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Mutex;

use anyhow::{bail, Context, Result};
use memmap2::Mmap;

use super::raw_to_plane;
use crate::image::{DType, DimOrder, ImageInfo, Plane, PlaneData, Source};

pub struct MrcSource {
    mmap: Mmap,
    movie_file: Mutex<File>,
    info: ImageInfo,
    data_offset: usize,
    little: bool,
    mode: i32,
    /// Extended header (bytes 1024 .. 1024 + NSYMBT).
    ext: std::ops::Range<usize>,
    /// SerialEM extended header: bytes per section and field flags.
    serial_em: Option<(usize, i32)>,
    /// DMEAN from the header.
    mean: f32,
}

impl MrcSource {
    pub fn open(path: &Path) -> Result<MrcSource> {
        let file = File::open(path).with_context(|| format!("无法打开 {}", path.display()))?;
        // SAFETY: read-only mapping; see TiffSource::open.
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 1024 {
            bail!("MRC 文件头不完整");
        }
        // Machine stamp at byte 212: 0x44 0x41/0x44 = little, 0x11 0x11 = big.
        let mut little = mmap[212] != 0x11;
        let rd = |off: usize, le: bool| {
            let b: [u8; 4] = mmap[off..off + 4].try_into().unwrap();
            if le { i32::from_le_bytes(b) } else { i32::from_be_bytes(b) }
        };
        // Some writers leave the stamp empty; sanity-check the mode instead.
        let plausible = |m: i32| matches!(m, 0 | 1 | 2 | 3 | 4 | 6 | 12 | 101);
        if !plausible(rd(12, little)) && plausible(rd(12, !little)) {
            little = !little;
        }
        let rf = |off: usize| {
            let b: [u8; 4] = mmap[off..off + 4].try_into().unwrap();
            if little { f32::from_le_bytes(b) } else { f32::from_be_bytes(b) }
        };
        let (nx, ny, nz, mode) = (rd(0, little), rd(4, little), rd(8, little), rd(12, little));
        let (mx, my, mz) = (rd(28, little), rd(32, little), rd(36, little));
        let (cx, cy, cz) = (rf(40), rf(44), rf(48));
        let nsymbt = rd(92, little).max(0) as usize;
        if nx <= 0 || ny <= 0 || nz <= 0 {
            bail!("MRC 尺寸无效: {nx}x{ny}x{nz}");
        }
        // IMOD flags: bit 0 set means mode-0 bytes are signed.
        let imod = rd(152, little) == 1146047817;
        let signed_bytes = mode0_signed(imod, rd(156, little), rf(76), rf(80));
        let dtype = match mode {
            0 if signed_bytes => DType::I8,
            0 => DType::U8,
            1 => DType::I16,
            2 | 12 => DType::F32,
            6 => DType::U16,
            101 => DType::U8,
            3 | 4 => DType::F32,
            _ => bail!("不支持的 MRC mode {mode}"),
        };
        let (w, h, d) = (nx as usize, ny as usize, nz as usize);
        let data_offset = 1024 + nsymbt;
        let plane_bytes = mrc_plane_bytes(mode, w, h);
        let available = mmap.len().saturating_sub(data_offset) / plane_bytes.max(1);
        if available == 0 {
            bail!("MRC 数据被截断");
        }
        let depth = d.min(available);
        let px = |c: f32, m: i32| if m > 0 && c > 0.0 { c as f64 / m as f64 } else { 0.0 };
        let pixel_size = (cx > 0.0).then(|| [px(cx, mx), px(cy, my), px(cz, mz)]);
        let mut info = ImageInfo {
            path: path.to_string_lossy().into_owned(),
            name: path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
            format: format!("MRC (mode {mode})"),
            width: w,
            height: h,
            size_c: 1,
            size_z: depth,
            size_t: 1,
            dtype,
            is_rgb: false,
            channels: vec![],
            pixel_size,
            unit: "Å".into(),
            metadata: vec![],
            samples_per_page: 1,
            order: DimOrder::CZT,
            page_count: depth,
            series: vec![],
            series_index: 0,
            folder: None,
            spectrum: None,
        };
        info.fill_default_channels();
        let rs = |off: usize| {
            let b = [mmap[off], mmap[off + 1]];
            if little { i16::from_le_bytes(b) } else { i16::from_be_bytes(b) }
        };
        let nlabl = (rd(220, little).max(0) as usize).min(10);
        let has_seri_label = (0..nlabl).any(|i| {
            let s = String::from_utf8_lossy(&mmap[224 + i * 80..224 + (i + 1) * 80]);
            s.contains("SerialEM") || s.contains("Tilt axis angle")
        });
        let (nint, nreal) = (rs(128).max(0) as usize, rs(130) as i32);
        let serial_em = (&mmap[104..108] == b"SERI" || (has_seri_label && nint > 0 && nreal > 0))
            .then_some((nint, nreal));
        let ext = 1024..data_offset.min(mmap.len());
        let mean = rf(84);
        Ok(MrcSource { mmap, movie_file: Mutex::new(file), info, data_offset, little, mode, ext, serial_em, mean })
    }

    /// Sections in the file.
    pub fn stack_depth(&self) -> usize {
        self.info.size_z
    }

    pub fn extended_header(&self) -> &[u8] {
        &self.mmap[self.ext.clone()]
    }

    /// (bytes per section, flags) of a SerialEM extended header.
    pub fn serial_em_fields(&self) -> Option<(usize, i32)> {
        self.serial_em
    }

    pub fn little(&self) -> bool {
        self.little
    }

    pub fn header_mean(&self) -> f64 {
        self.mean as f64
    }

    pub fn info_mut(&mut self) -> &mut ImageInfo {
        &mut self.info
    }
}

/// Tilt-series metadata read quickly from an MRC / SerialEM `.st` header and
/// extended header without mapping the full pixel data.
#[derive(Clone, Debug, PartialEq)]
pub struct MrcTiltHeader {
    pub width: usize,
    pub height: usize,
    pub sections: usize,
    pub pixel_a: Option<f64>,
    pub angles: Vec<f64>,
    /// SerialEM tilt-axis angle converted to `tomo::geometry` convention (`a - 90.0`).
    pub axis: Option<f64>,
    /// Accelerating voltage parsed from MRC header labels (e.g. `"120kV"` → `120.0`).
    pub kv: Option<f64>,
}

/// Parses `"Tilt axis angle = <deg>"` from MRC header labels into `tomo::geometry`
/// convention (`a - 90.0`, matching `parse_mdoc`).
fn parse_label_axis(labels: &[String]) -> Option<f64> {
    for line in labels {
        // Older SerialEM / IMOD headers store IMOD RotationAngle directly as
        // "Tilt axis rotation angle = R" (CCW from +Y), which converts to
        // TifMrcView's alpha = 90 - R (verified on BBa.st R=-12.5 -> alpha=102.5).
        if let Some((_, tail)) = line.split_once("Tilt axis rotation angle") {
            if let Some((_, v)) = tail.split_once('=') {
                if let Some(r) = v
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.trim_end_matches([',', ']', ';']).parse::<f64>().ok())
                    .filter(|v| v.is_finite())
                {
                    return Some(90.0 - r);
                }
            }
        }
        if let Some((_, tail)) = line.split_once("Tilt axis angle") {
            if let Some((_, v)) = tail.split_once('=') {
                if let Some(a) = v
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.trim_end_matches([',', ']', ';']).parse::<f64>().ok())
                    .filter(|v| v.is_finite())
                {
                    return Some(a - 90.0);
                }
            }
        }
    }
    None
}

/// Parses an accelerating voltage token such as `"120kV"` or `"300 kV"` from MRC labels.
fn parse_label_kv(labels: &[String]) -> Option<f64> {
    for line in labels {
        let lower = line.to_ascii_lowercase();
        let bytes = lower.as_bytes();
        let mut i = 0;
        while i + 2 <= bytes.len() {
            if &bytes[i..i + 2] == b"kv" && (i + 2 == bytes.len() || !bytes[i + 2].is_ascii_alphabetic()) {
                let mut end = i;
                while end > 0 && bytes[end - 1].is_ascii_whitespace() {
                    end -= 1;
                }
                let mut start = end;
                while start > 0 && (bytes[start - 1].is_ascii_digit() || bytes[start - 1] == b'.') {
                    start -= 1;
                }
                if start < end {
                    if let Ok(v) = lower[start..end].parse::<f64>() {
                        if (50.0..=500.0).contains(&v) {
                            return Some(v);
                        }
                    }
                }
            }
            i += 1;
        }
    }
    None
}

/// Reads only the 1024-byte MRC header and extended header (`<= 4 MiB`) to
/// extract SerialEM embedded tilt angles, tilt axis angle, pixel size, and kV.
/// Returns `None` if the file is not a valid MRC stack or has no valid embedded
/// tilt-angle table (e.g. a plain tomogram or micrograph).
pub fn read_tilt_header(path: &Path) -> Option<MrcTiltHeader> {
    let mut file = File::open(path).ok()?;
    let mut hdr = [0u8; 1024];
    file.read_exact(&mut hdr).ok()?;
    let mut little = hdr[212] != 0x11;
    let rd = |off: usize, le: bool| {
        let b: [u8; 4] = hdr[off..off + 4].try_into().unwrap();
        if le { i32::from_le_bytes(b) } else { i32::from_be_bytes(b) }
    };
    let plausible = |m: i32| matches!(m, 0 | 1 | 2 | 3 | 4 | 6 | 12 | 101);
    if !plausible(rd(12, little)) && plausible(rd(12, !little)) {
        little = !little;
    }
    let rf = |off: usize| {
        let b: [u8; 4] = hdr[off..off + 4].try_into().unwrap();
        if little { f32::from_le_bytes(b) } else { f32::from_be_bytes(b) }
    };
    let rs = |off: usize| {
        let b = [hdr[off], hdr[off + 1]];
        if little { i16::from_le_bytes(b) } else { i16::from_be_bytes(b) }
    };
    let (nx, ny, nz, mode) = (rd(0, little), rd(4, little), rd(8, little), rd(12, little));
    if nx <= 0 || ny <= 0 || nz < 3 || !plausible(mode) {
        return None;
    }
    let (mx, cx) = (rd(28, little), rf(40));
    let pixel_a = (mx > 0 && cx > 0.0 && cx.is_finite()).then(|| cx as f64 / mx as f64);
    let nsymbt = rd(92, little).max(0) as usize;
    let nlabl = (rd(220, little).max(0) as usize).min(10);
    let labels: Vec<String> = (0..nlabl)
        .map(|i| String::from_utf8_lossy(&hdr[224 + i * 80..224 + (i + 1) * 80]).trim_matches(['\0', ' ']).to_string())
        .collect();
    let axis = parse_label_axis(&labels);
    let kv = parse_label_kv(&labels);
    let is_seri = &hdr[104..108] == b"SERI"
        || labels.iter().any(|l| {
            l.contains("SerialEM")
                || l.contains("Tilt axis angle")
                || l.contains("Tilt axis rotation angle")
        });
    let nint = rs(128).max(0) as usize;
    let nreal = rs(130) as i32;
    let sections = nz as usize;
    let mut angles = Vec::new();
    // SerialEM/IMOD short-integer extended header: bit 0 of nreal = tilt angle * 100 (i16).
    if nint >= 2 && (nreal & 1) != 0 && nsymbt >= sections * nint && nsymbt <= 4 * 1024 * 1024 {
        let mut ext = vec![0u8; sections * nint];
        if file.read_exact(&mut ext).is_ok() {
            let mut decoded = Vec::with_capacity(sections);
            let mut valid = true;
            for z in 0..sections {
                let off = z * nint;
                let raw = if little {
                    i16::from_le_bytes([ext[off], ext[off + 1]])
                } else {
                    i16::from_be_bytes([ext[off], ext[off + 1]])
                };
                let deg = raw as f64 / 100.0;
                if !(-89.5..=89.5).contains(&deg) {
                    valid = false;
                    break;
                }
                decoded.push(deg);
            }
            if valid {
                let lo = decoded.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = decoded.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                // Require genuine angular tilt span so non-tilt montages/stacks never false-trigger.
                if (hi - lo) >= 10.0 && (is_seri || (hi - lo) >= 30.0) {
                    angles = decoded;
                }
            }
        }
    }
    if angles.is_empty() && axis.is_none() && kv.is_none() {
        return None;
    }
    Some(MrcTiltHeader { width: nx as usize, height: ny as usize, sections, pixel_a, angles, axis, kv })
}

/// Fast check for whether an MRC / `.st` file carries a valid embedded tilt-angle table.
pub fn has_embedded_tilts(path: &Path) -> bool {
    read_tilt_header(path).is_some_and(|h| h.angles.len() == h.sections && h.angles.len() >= 3)
}

/// Whether mode-0 bytes are signed. The spec says signed, but IMOD marks it
/// with a flag, and older files without the stamp are often unsigned: for
/// those, header DMIN/DMAX above the int8 range prove the data is unsigned.
fn mode0_signed(imod: bool, flags: i32, dmin: f32, dmax: f32) -> bool {
    if imod {
        return flags & 1 == 1;
    }
    let usable = dmin.is_finite() && dmax.is_finite() && dmax >= dmin;
    !(usable && dmin >= 0.0 && dmax > 127.0 && dmax <= 255.0)
}

fn mrc_plane_bytes(mode: i32, w: usize, h: usize) -> usize {
    match mode {
        0 => w * h,
        1 | 6 | 12 => w * h * 2,
        2 => w * h * 4,
        3 => w * h * 4,
        4 => w * h * 8,
        101 => w.div_ceil(2) * h,
        _ => 0,
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = match exp {
        0 if frac == 0 => sign,
        0 => {
            // Subnormal: renormalise.
            let mut e = 127 - 15 + 1;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((f & 0x3ff) << 13)
        }
        0x1f => sign | 0x7f80_0000 | (frac << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (frac << 13),
    };
    f32::from_bits(bits)
}

impl Source for MrcSource {
    fn info(&self) -> &ImageInfo {
        &self.info
    }

    fn read_page(&self, page: usize) -> Result<Vec<Plane>> {
        let (w, h) = (self.info.width, self.info.height);
        let n = mrc_plane_bytes(self.mode, w, h);
        let start = self.data_offset + page.min(self.info.page_count - 1) * n;
        let bytes = &self.mmap[start..start + n];
        self.decode_page(bytes)
    }

    fn read_movie_page(&self, page: usize) -> Option<Result<Vec<Plane>>> {
        Some((|| {
            let n = mrc_plane_bytes(self.mode, self.info.width, self.info.height);
            let start = self.data_offset + page.min(self.info.page_count - 1) * n;
            let mut bytes = vec![0u8; n];
            {
                // One lock per file, never shared between movie readers. Keep
                // the original file descriptor (no reopen/path replacement race).
                let mut file = self.movie_file.lock().map_err(|_| anyhow::anyhow!("MRC 读取锁失效"))?;
                file.seek(SeekFrom::Start(start as u64))?;
                for block in bytes.chunks_mut(8 << 20) {
                    file.read_exact(block).context("MRC 电影数据读取失败或被截断")?;
                }
            }
            self.decode_page(&bytes)
        })())
    }

    fn raw_page(&self, page: usize) -> Option<(&[u8], bool)> {
        if !matches!(self.mode, 0 | 1 | 2 | 6) {
            return None;
        }
        let n = mrc_plane_bytes(self.mode, self.info.width, self.info.height);
        let start = self.data_offset + page.min(self.info.page_count - 1) * n;
        Some((&self.mmap[start..start + n], self.little))
    }
}

impl MrcSource {
    /// Both access paths use the same signedness, endian and special-mode rules.
    fn decode_page(&self, bytes: &[u8]) -> Result<Vec<Plane>> {
        use rayon::prelude::*;
        let (w, h) = (self.info.width, self.info.height);
        let little = self.little;
        let data = match self.mode {
            12 => PlaneData::F32(
                bytes
                    .par_chunks_exact(2)
                    .map(|b| {
                        let a = [b[0], b[1]];
                        f16_to_f32(if little { u16::from_le_bytes(a) } else { u16::from_be_bytes(a) })
                    })
                    .collect(),
            ),
            3 | 4 => {
                // Complex data: show the amplitude.
                let (sz, half) = if self.mode == 3 { (4, 2) } else { (8, 4) };
                PlaneData::F32(
                    bytes
                        .par_chunks_exact(sz)
                        .map(|b| {
                            let (re, im) = if half == 2 {
                                let f = |s: &[u8]| {
                                    let a = [s[0], s[1]];
                                    (if little { i16::from_le_bytes(a) } else { i16::from_be_bytes(a) }) as f32
                                };
                                (f(&b[..2]), f(&b[2..]))
                            } else {
                                let f = |s: &[u8]| {
                                    let a: [u8; 4] = s.try_into().unwrap();
                                    if little { f32::from_le_bytes(a) } else { f32::from_be_bytes(a) }
                                };
                                (f(&b[..4]), f(&b[4..]))
                            };
                            (re * re + im * im).sqrt()
                        })
                        .collect(),
                )
            }
            101 => {
                let row = w.div_ceil(2);
                let mut v = vec![0u8; w * h];
                v.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
                    let src = &bytes[y * row..(y + 1) * row];
                    for (x, o) in out.iter_mut().enumerate() {
                        let b = src[x / 2];
                        *o = if x % 2 == 0 { b & 0x0f } else { b >> 4 };
                    }
                });
                PlaneData::U8(v)
            }
            _ => raw_to_plane(bytes, self.info.dtype, little),
        };
        Ok(vec![Plane { w, h, data }])
    }

}

/// Reads the MRC2014 physical origin in Angstroms (`origin` header bytes 196..208;
/// if all zero, falls back to `nxstart/nystart/nzstart * apix`, matching ChimeraX).
/// Returns `[0.0; 3]` for non-MRC files or headers with zero origin.
pub fn read_mrc_origin(path: &Path) -> [f32; 3] {
    use std::io::Read;
    let Ok(mut f) = File::open(path) else { return [0.0; 3] };
    let mut h = [0u8; 256];
    if f.read_exact(&mut h).is_err() {
        return [0.0; 3];
    }
    if &h[208..212] != b"MAP " {
        // Accept legacy MRC files without MAP stamp if extension looks like MRC
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if !matches!(ext.as_str(), "mrc" | "map" | "rec" | "st" | "ali" | "mrcs") {
            return [0.0; 3];
        }
    }
    let little = h[212] != 0x11;
    let rd = |off: usize| -> i32 {
        let b = [h[off], h[off + 1], h[off + 2], h[off + 3]];
        if little { i32::from_le_bytes(b) } else { i32::from_be_bytes(b) }
    };
    let rf = |off: usize| -> f32 {
        let b = [h[off], h[off + 1], h[off + 2], h[off + 3]];
        if little { f32::from_le_bytes(b) } else { f32::from_be_bytes(b) }
    };
    let ox = rf(196);
    let oy = rf(200);
    let oz = rf(204);
    if ox.is_finite() && oy.is_finite() && oz.is_finite() && (ox != 0.0 || oy != 0.0 || oz != 0.0) {
        return [ox, oy, oz];
    }
    let (nxs, nys, nzs) = (rd(16), rd(20), rd(24));
    if nxs == 0 && nys == 0 && nzs == 0 {
        return [0.0; 3];
    }
    let (mx, my, mz) = (rd(28), rd(32), rd(36));
    let (cx, cy, cz) = (rf(40), rf(44), rf(48));
    let apix = |c: f32, m: i32| if m > 0 && c > 0.0 { c / m as f32 } else { 1.0 };
    [nxs as f32 * apix(cx, mx), nys as f32 * apix(cy, my), nzs as f32 * apix(cz, mz)]
}

#[cfg(test)]
mod format_fix_tests {
    use super::*;

    #[test]
    fn mode0_signedness() {
        // IMOD stamp: flag decides, stats ignored.
        assert!(mode0_signed(true, 1, 0.0, 200.0));
        assert!(!mode0_signed(true, 0, -5.0, 100.0));
        // No stamp: unsigned only when stats prove it.
        assert!(!mode0_signed(false, 0, 0.0, 200.0));
        assert!(!mode0_signed(false, 0, 3.0, 255.0));
        assert!(mode0_signed(false, 0, -100.0, 100.0));
        assert!(mode0_signed(false, 0, 0.0, 100.0));
        assert!(mode0_signed(false, 0, 0.0, 300.0));
        // Unusable stats keep the spec default.
        assert!(mode0_signed(false, 0, 0.0, 0.0));
        assert!(mode0_signed(false, 0, 200.0, 10.0));
        assert!(mode0_signed(false, 0, f32::NAN, 200.0));
        assert!(mode0_signed(false, 0, 0.0, f32::INFINITY));
    }

    fn header(dmin: f32, dmax: f32, imod: bool) -> Vec<u8> {
        let mut h = vec![0u8; 1024 + 4];
        h[0..4].copy_from_slice(&2i32.to_le_bytes());
        h[4..8].copy_from_slice(&1i32.to_le_bytes());
        h[8..12].copy_from_slice(&1i32.to_le_bytes());
        h[76..80].copy_from_slice(&dmin.to_le_bytes());
        h[80..84].copy_from_slice(&dmax.to_le_bytes());
        h[212] = 0x44;
        if imod {
            h[152..156].copy_from_slice(&1146047817i32.to_le_bytes());
        }
        h[1024..].copy_from_slice(&[200, 10, 0, 0]);
        h
    }

    fn open_dtype(name: &str, bytes: &[u8]) -> (DType, PlaneData) {
        let dir = std::env::temp_dir().join(format!("tmv_mrcfix_{}_{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.mrc");
        std::fs::write(&p, bytes).unwrap();
        let s = MrcSource::open(&p).unwrap();
        let d = s.read_page(0).unwrap().remove(0).data;
        let t = s.info().dtype;
        let _ = std::fs::remove_dir_all(&dir);
        (t, d)
    }

    #[test]
    fn open_uses_header_stats() {
        let (t, d) = open_dtype("u", &header(0.0, 200.0, false));
        assert_eq!(t, DType::U8);
        assert!(matches!(d, PlaneData::U8(ref v) if v[0] == 200));
        let (t, _) = open_dtype("s", &header(0.0, 0.0, false));
        assert_eq!(t, DType::I8);
        // IMOD stamp without the flag: unsigned, as before.
        let (t, _) = open_dtype("i", &header(-5.0, 100.0, true));
        assert_eq!(t, DType::U8);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats;

    #[test]
    fn f16_special_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(f16_to_f32(0x0000).is_sign_positive());
        assert_eq!(f16_to_f32(0x8000), 0.0);
        assert!(f16_to_f32(0x8000).is_sign_negative());
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert!((f16_to_f32(0x3555) - 1.0 / 3.0).abs() < 1e-3);
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
        assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7E00).is_nan());
        assert!(f16_to_f32(0xFFFF).is_nan());
    }

    #[test]
    fn f16_subnormals() {
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x0200), 2f32.powi(-15));
        assert_eq!(f16_to_f32(0x03FF), 1023.0 * 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x8001), -(2f32.powi(-24)));
        // Smallest normal.
        assert_eq!(f16_to_f32(0x0400), 2f32.powi(-14));
    }

    #[test]
    fn plane_bytes_per_mode() {
        assert_eq!(mrc_plane_bytes(0, 5, 3), 15);
        assert_eq!(mrc_plane_bytes(1, 5, 3), 30);
        assert_eq!(mrc_plane_bytes(6, 5, 3), 30);
        assert_eq!(mrc_plane_bytes(12, 5, 3), 30);
        assert_eq!(mrc_plane_bytes(2, 5, 3), 60);
        assert_eq!(mrc_plane_bytes(3, 5, 3), 60);
        assert_eq!(mrc_plane_bytes(4, 5, 3), 120);
        // 4-bit packed: two pixels per byte, rows padded to whole bytes.
        assert_eq!(mrc_plane_bytes(101, 5, 3), 9);
        assert_eq!(mrc_plane_bytes(101, 4, 3), 6);
        assert_eq!(mrc_plane_bytes(5, 5, 3), 0);
    }

    // ---- end-to-end -------------------------------------------------------

    fn put_i32(h: &mut [u8], off: usize, v: i32, le: bool) {
        let b = if le { v.to_le_bytes() } else { v.to_be_bytes() };
        h[off..off + 4].copy_from_slice(&b);
    }

    fn put_f32(h: &mut [u8], off: usize, v: f32, le: bool) {
        let b = if le { v.to_le_bytes() } else { v.to_be_bytes() };
        h[off..off + 4].copy_from_slice(&b);
    }

    /// A 1024-byte header with sampling mx,my,mz = nx,ny,nz and the given cell.
    fn header(dims: [i32; 3], mode: i32, le: bool, cell: [f32; 3]) -> Vec<u8> {
        let mut h = vec![0u8; 1024];
        for (i, d) in dims.iter().enumerate() {
            put_i32(&mut h, 4 * i, *d, le);
            put_i32(&mut h, 28 + 4 * i, *d, le);
            put_f32(&mut h, 40 + 4 * i, cell[i], le);
        }
        put_i32(&mut h, 12, mode, le);
        h[212] = if le { 0x44 } else { 0x11 };
        h[213] = if le { 0x44 } else { 0x11 };
        h
    }

    fn f32_bytes(v: &[f32], le: bool) -> Vec<u8> {
        v.iter().flat_map(|x| if le { x.to_le_bytes() } else { x.to_be_bytes() }).collect()
    }

    fn i16_bytes(v: &[i16], le: bool) -> Vec<u8> {
        v.iter().flat_map(|x| if le { x.to_le_bytes() } else { x.to_be_bytes() }).collect()
    }

    fn u16_bytes(v: &[u16], le: bool) -> Vec<u8> {
        v.iter().flat_map(|x| if le { x.to_le_bytes() } else { x.to_be_bytes() }).collect()
    }

    fn write(dir: &tempfile::TempDir, name: &str, header: Vec<u8>, data: &[u8]) -> std::path::PathBuf {
        let path = dir.path().join(name);
        let mut bytes = header;
        bytes.extend_from_slice(data);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn values(src: &dyn Source, page: usize) -> Vec<f64> {
        let planes = src.read_page(page).unwrap();
        assert_eq!(planes.len(), 1);
        let p = &planes[0].data;
        (0..p.len()).map(|i| p.get_f64(i)).collect()
    }

    fn open(path: &Path) -> Box<dyn Source> {
        formats::open(path).unwrap()
    }

    #[test]
    fn movie_reads_match_mmap_modes_endians_headers_and_page_order() {
        for mode in [0, 1, 2, 3, 4, 6, 12, 101] {
            for le in [false, true] {
                let dir = tempfile::tempdir().unwrap();
                let mut h = header([5, 3, 3], mode, le, [5.0, 3.0, 3.0]);
                put_i32(&mut h, 92, 128, le);
                h.extend([71u8; 128]);
                let n = mrc_plane_bytes(mode, 5, 3);
                let bytes: Vec<_> = (0..3*n).map(|i| (i % 251) as u8).collect();
                let path = write(&dir, "movie.mrc", h, &bytes);
                let source = MrcSource::open(&path).unwrap();
                // Float modes deliberately include unusual bit patterns; compare
                // bitwise, including NaNs, rather than relaxing the decoder.
                for page in [2, 0, 1, 0, 99] {
                    let old = source.read_page(page).unwrap();
                    let new = source.read_movie_page(page).unwrap().unwrap();
                    assert_eq!((old[0].w, old[0].h), (new[0].w, new[0].h));
                    for i in 0..old[0].data.len() {
                        assert_eq!(old[0].data.get_f64(i).to_bits(), new[0].data.get_f64(i).to_bits(), "mode {mode} endian {le} page {page} pixel {i}");
                    }
                }
            }
        }
    }

    #[test]
    fn movie_reads_cross_block_boundary_and_are_thread_safe() {
        let dir = tempfile::tempdir().unwrap();
        let w = (8 << 20) + 17;
        let bytes: Vec<_> = (0..2*w).map(|i| (i % 251) as u8).collect();
        let path = write(&dir, "blocks.mrc", header([w as i32, 1, 2], 0, true, [1.0; 3]), &bytes);
        let source = MrcSource::open(&path).unwrap();
        std::thread::scope(|s| {
            for page in [1, 0, 1, 0] {
                let source = &source;
                let bytes = &bytes;
                s.spawn(move || {
                    let planes = source.read_movie_page(page).unwrap().unwrap();
                    let PlaneData::I8(v) = &planes[0].data else { panic!("signed mode 0"); };
                    assert!(v.iter().zip(&bytes[page*w..(page+1)*w]).all(|(&a,&b)| a == b as i8));
                });
            }
        });
    }

    // Windows refuses to shorten a file that is mapped ("user-mapped section
    // open"), so the truncation this guards against cannot happen there.
    #[cfg(unix)]
    #[test]
    fn movie_read_reports_truncation_instead_of_returning_partial_pixels() {
        let dir = tempfile::tempdir().unwrap();
        let path = write(&dir, "truncate.mrc", header([5, 3, 2], 0, true, [1.0; 3]), &[1; 30]);
        let source = MrcSource::open(&path).unwrap();
        // Do not access the existing mapping after truncation.
        std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(1024+16).unwrap();
        assert!(source.read_movie_page(1).unwrap().is_err());
    }

    #[test]
    fn mode2_float_both_endians() {
        let vals: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 1.0).collect();
        for le in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let h = header([3, 2, 2], 2, le, [6.0, 5.0, 8.0]);
            let path = write(&dir, "a.mrc", h, &f32_bytes(&vals, le));
            let src = open(&path);
            let info = src.info();
            assert_eq!((info.width, info.height, info.size_z, info.page_count), (3, 2, 2, 2));
            assert_eq!((info.size_c, info.size_t), (1, 1));
            assert_eq!(info.dtype, DType::F32);
            assert_eq!(info.format, "MRC (mode 2)");
            assert_eq!(info.unit, "Å");
            assert_eq!(info.pixel_size, Some([2.0, 2.5, 4.0]));
            assert_eq!(values(&*src, 0), vals[..6].iter().map(|&v| v as f64).collect::<Vec<_>>());
            assert_eq!(values(&*src, 1), vals[6..].iter().map(|&v| v as f64).collect::<Vec<_>>());
        }
    }

    #[test]
    fn mode1_signed_16_bit() {
        for le in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let path = write(&dir, "a.mrc", header([2, 2, 1], 1, le, [0.0; 3]), &i16_bytes(&[-32768, -1, 0, 32767], le));
            let src = open(&path);
            assert_eq!(src.info().dtype, DType::I16);
            assert_eq!(src.info().pixel_size, None);
            assert_eq!(values(&*src, 0), [-32768.0, -1.0, 0.0, 32767.0]);
        }
    }

    #[test]
    fn mode6_unsigned_16_bit() {
        for le in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let path = write(&dir, "a.mrc", header([2, 1, 1], 6, le, [0.0; 3]), &u16_bytes(&[0, 65535], le));
            let src = open(&path);
            assert_eq!(src.info().dtype, DType::U16);
            assert_eq!(values(&*src, 0), [0.0, 65535.0]);
        }
    }

    #[test]
    fn mode0_is_signed_without_imod_stamp() {
        let dir = tempfile::tempdir().unwrap();
        let path = write(&dir, "a.mrc", header([4, 1, 1], 0, true, [0.0; 3]), &[0, 127, 128, 255]);
        let src = open(&path);
        assert_eq!(src.info().dtype, DType::I8);
        assert_eq!(values(&*src, 0), [0.0, 127.0, -128.0, -1.0]);
    }

    #[test]
    fn mode0_imod_flag_selects_unsigned() {
        let dir = tempfile::tempdir().unwrap();
        let mut h = header([2, 1, 1], 0, true, [0.0; 3]);
        put_i32(&mut h, 152, 1146047817, true); // "IMOD"
        put_i32(&mut h, 156, 0, true); // flags: bit 0 clear -> unsigned
        let path = write(&dir, "u.mrc", h, &[200, 10]);
        let src = open(&path);
        assert_eq!(src.info().dtype, DType::U8);
        assert_eq!(values(&*src, 0), [200.0, 10.0]);

        let mut h = header([2, 1, 1], 0, true, [0.0; 3]);
        put_i32(&mut h, 152, 1146047817, true);
        put_i32(&mut h, 156, 1, true); // bit 0 set -> signed
        let path = write(&dir, "s.mrc", h, &[200, 10]);
        let src = open(&path);
        assert_eq!(src.info().dtype, DType::I8);
        assert_eq!(values(&*src, 0), [-56.0, 10.0]);
    }

    #[test]
    fn mode12_half_float() {
        for le in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            // 1.0, -2.0, 0.0, 65504
            let path = write(&dir, "a.mrc", header([2, 2, 1], 12, le, [0.0; 3]), &u16_bytes(&[0x3C00, 0xC000, 0, 0x7BFF], le));
            let src = open(&path);
            assert_eq!(src.info().dtype, DType::F32);
            assert_eq!(values(&*src, 0), [1.0, -2.0, 0.0, 65504.0]);
        }
    }

    #[test]
    fn mode101_four_bit_packed() {
        let dir = tempfile::tempdir().unwrap();
        // 3x2 pixels, rows padded to 2 bytes; low nibble is the even pixel.
        let path = write(&dir, "a.mrc", header([3, 2, 1], 101, true, [0.0; 3]), &[0x21, 0x03, 0x54, 0x06]);
        let src = open(&path);
        assert_eq!(src.info().dtype, DType::U8);
        assert_eq!(values(&*src, 0), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn complex_modes_show_amplitude() {
        let dir = tempfile::tempdir().unwrap();
        let path = write(&dir, "c3.mrc", header([2, 1, 1], 3, true, [0.0; 3]), &i16_bytes(&[3, 4, -6, 8], true));
        assert_eq!(values(&*open(&path), 0), [5.0, 10.0]);
        let path = write(&dir, "c4.mrc", header([1, 1, 1], 4, false, [0.0; 3]), &f32_bytes(&[5.0, 12.0], false));
        assert_eq!(values(&*open(&path), 0), [13.0]);
    }

    #[test]
    fn extended_header_is_skipped() {
        let dir = tempfile::tempdir().unwrap();
        let mut h = header([2, 1, 1], 2, true, [0.0; 3]);
        put_i32(&mut h, 92, 8, true);
        let mut data = vec![0xAA; 8];
        data.extend(f32_bytes(&[1.5, 2.5], true));
        let src = open(&write(&dir, "a.mrc", h, &data));
        assert_eq!(values(&*src, 0), [1.5, 2.5]);
    }

    #[test]
    fn missing_machine_stamp_is_detected_from_mode() {
        // Big-endian data with an empty stamp: little-endian reading gives an invalid mode.
        let dir = tempfile::tempdir().unwrap();
        let mut h = header([2, 1, 1], 2, false, [0.0; 3]);
        h[212] = 0;
        h[213] = 0;
        let src = open(&write(&dir, "a.mrc", h, &f32_bytes(&[1.0, -3.0], false)));
        assert_eq!((src.info().width, src.info().size_z), (2, 1));
        assert_eq!(values(&*src, 0), [1.0, -3.0]);
    }

    #[test]
    fn truncated_data_keeps_complete_planes() {
        let dir = tempfile::tempdir().unwrap();
        // Header promises 5 planes of 2 floats, file holds 2 and a half.
        let mut data = f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0], true);
        data.truncate(20);
        let src = open(&write(&dir, "a.mrc", header([2, 1, 5], 2, true, [0.0; 3]), &data));
        assert_eq!(src.info().size_z, 2);
        assert_eq!(src.info().page_count, 2);
        assert_eq!(values(&*src, 1), [3.0, 4.0]);
        // Out-of-range pages clamp to the last one.
        assert_eq!(values(&*src, 9), [3.0, 4.0]);
    }

    #[test]
    fn invalid_files_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let short = dir.path().join("short.mrc");
        std::fs::write(&short, vec![0u8; 100]).unwrap();
        assert!(formats::open(&short).is_err());

        // No data at all.
        let p = write(&dir, "nodata.mrc", header([2, 2, 1], 2, true, [0.0; 3]), &[]);
        assert!(formats::open(&p).is_err());
        // Less than one plane.
        let p = write(&dir, "partial.mrc", header([2, 2, 1], 2, true, [0.0; 3]), &[0; 15]);
        assert!(formats::open(&p).is_err());
        // Zero and negative dimensions.
        let p = write(&dir, "zero.mrc", header([0, 2, 1], 2, true, [0.0; 3]), &[0; 64]);
        assert!(formats::open(&p).is_err());
        let p = write(&dir, "neg.mrc", header([2, -2, 1], 2, true, [0.0; 3]), &[0; 64]);
        assert!(formats::open(&p).is_err());
        // Unsupported mode.
        let p = write(&dir, "mode5.mrc", header([2, 2, 1], 5, true, [0.0; 3]), &[0; 64]);
        assert!(formats::open(&p).is_err());
    }

    #[test]
    fn pixel_size_uses_cell_over_sampling() {
        let dir = tempfile::tempdir().unwrap();
        let mut h = header([4, 4, 2], 2, true, [10.0, 20.0, 3.0]);
        put_i32(&mut h, 28, 2, true); // mx = 2
        put_i32(&mut h, 32, 0, true); // my = 0 -> unknown
        let src = open(&write(&dir, "a.mrc", h, &[0; 4 * 4 * 2 * 4]));
        assert_eq!(src.info().pixel_size, Some([5.0, 0.0, 1.5]));
    }

    #[test]
    fn legacy_serialem_st_embedded_tilt_header_is_parsed() {
        let dir = tempfile::tempdir().unwrap();
        let nz = 5usize;
        let mut h = header([4, 4, nz as i32], 1, true, [28.856, 28.856, 36.07]);
        // Legacy pre-2016 exttyp (not "SERI"), nint=14 bytes/section, nreal=61 (bit 0 = tilts)
        let nint = 14usize;
        put_i32(&mut h, 92, (nz * nint) as i32, true);
        h[104..108].copy_from_slice(&[0x50, 0x07, 0x00, 0x00]);
        h[128..130].copy_from_slice(&(nint as i16).to_le_bytes());
        h[130..132].copy_from_slice(&(61i16).to_le_bytes());
        put_i32(&mut h, 220, 2, true);
        let l0 = b"SerialEM: By Gatan 895 Camera on NIBS 120kV Spirit TWIN";
        let l1 = b"Tilt axis angle = 2.6, binning = 1";
        h[224..224 + l0.len()].copy_from_slice(l0);
        h[304..304 + l1.len()].copy_from_slice(l1);
        let mut payload = Vec::new();
        for deg in [60.0f64, 30.0, 0.0, -30.0, -60.0] {
            let mut rec = [0u8; 14];
            rec[0..2].copy_from_slice(&((deg * 100.0).round() as i16).to_le_bytes());
            payload.extend_from_slice(&rec);
        }
        payload.extend(vec![0u8; 4 * 4 * nz * 2]);
        let p = write(&dir, "dual_a.st", h, &payload);
        assert!(has_embedded_tilts(&p));
        let meta = read_tilt_header(&p).unwrap();
        assert_eq!(meta.angles, vec![60.0, 30.0, 0.0, -30.0, -60.0]);
        assert!((meta.axis.unwrap() - (-87.4)).abs() < 1e-9);
        assert!((meta.kv.unwrap() - 120.0).abs() < 1e-9);
        assert!((meta.pixel_a.unwrap() - 7.214).abs() < 1e-3);
    }
}
