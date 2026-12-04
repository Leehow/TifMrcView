//! Float32 MRC products. Create-new staging protects existing temporary
//! files; owned staging is removed on cancellation/errors before rename.
use super::check_cancel;
use anyhow::{bail, Context, Result};
use std::{
    fs::{self, OpenOptions},
    io::{BufWriter, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};
struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
pub fn sibling(path: &str, suffix: &str) -> String {
    let p = Path::new(path);
    p.with_file_name(format!(
        "{}_{suffix}.mrc",
        p.file_stem().unwrap_or_default().to_string_lossy()
    ))
    .to_string_lossy()
    .into()
}
pub fn write(
    path: &str,
    w: usize,
    h: usize,
    n: usize,
    px: f64,
    mut plane: impl FnMut(usize) -> Result<Vec<f32>>,
) -> Result<()> {
    if w == 0 || h == 0 || n == 0 {
        bail!("Empty movie output");
    }
    let part = PathBuf::from(format!("{path}.motion-part"));
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&part)?;
    let temp = Temp(part.clone());
    let mut f = BufWriter::new(crate::bigbuf::Patient(file));
    f.write_all(&[0u8; 1024])?;
    let (mut lo, mut hi, mut sum, mut sum2) = (f64::INFINITY, f64::NEG_INFINITY, 0.0, 0.0);
    for i in 0..n {
        check_cancel()?;
        let v = plane(i)?;
        if v.len() != w * h || v.iter().any(|x| !x.is_finite()) {
            bail!("Invalid movie output size or values");
        }
        for x in &v {
            let x = *x as f64;
            lo = lo.min(x);
            hi = hi.max(x);
            sum += x;
            sum2 += x * x;
        }
        let bytes: Vec<u8> = v.iter().flat_map(|v| v.to_le_bytes()).collect();
        f.write_all(&bytes)?;
    }
    let count = (w * h * n) as f64;
    let mean = sum / count;
    let sd = (sum2 / count - mean * mean).max(0.0).sqrt();
    f.seek(SeekFrom::Start(0))?;
    f.write_all(&crate::align::mrc_header(
        w,
        h,
        n,
        px,
        [lo as f32, hi as f32, mean as f32, sd as f32],
        "TifMrcView Pro: native motion correction",
    ))?;
    f.flush()?;
    f.get_ref().0.sync_all()?;
    drop(f);
    check_cancel()?;
    fs::rename(&part, path)?;
    drop(temp);
    Ok(())
}
/// A float32 MRC stack written a section at a time, in any order: a tilt
/// series fills in as its movies are corrected (in the order they were
/// recorded, not of the tilt), and a run that was stopped goes on where it
/// was. Sections not yet written read as zeros.
pub struct Sections {
    file: fs::File,
    pub w: usize,
    pub h: usize,
    pub n: usize,
    px: f64,
    /// Sections on their way to disk: written by a thread of their own, so
    /// a slow disk does not hold up the next movie (a series writes three
    /// 4 GB stacks; on a SATA SSD that was 3.9 s a movie of waiting).
    behind: Option<Behind>,
}
struct Behind {
    send: std::sync::mpsc::SyncSender<(u64, Vec<u8>)>,
    done: std::thread::JoinHandle<Result<()>>,
}
impl Drop for Sections {
    fn drop(&mut self) {
        let _ = self.drain();
    }
}

impl Sections {
    fn bytes(w: usize, h: usize, n: usize) -> u64 {
        1024 + (w * h * n) as u64 * 4
    }

    /// Whether `path` is such a stack of exactly this size (to go on with).
    pub fn fits(path: &str, w: usize, h: usize, n: usize) -> bool {
        fs::metadata(path).is_ok_and(|m| m.len() == Self::bytes(w, h, n))
    }

    /// Opens the stack to go on with (`keep`, when it `fits`), else starts it.
    pub fn open(path: &str, w: usize, h: usize, n: usize, px: f64, keep: bool) -> Result<Self> {
        if w == 0 || h == 0 || n == 0 {
            bail!("Empty movie output");
        }
        let keep = keep && Self::fits(path, w, h, n);
        let mut file = OpenOptions::new().read(true).write(true).create(true).truncate(!keep).open(path)?;
        if !keep {
            file.write_all(&crate::align::mrc_header(w, h, n, px, [0.0; 4], "TifMrcView Pro: native motion correction"))?;
            file.set_len(Self::bytes(w, h, n))?;
        }
        Ok(Sections { file, w, h, n, px, behind: None })
    }

    /// Writes section `i`; returns its least, greatest, sum and sum of squares.
    pub fn write(&mut self, i: usize, v: &[f32]) -> Result<[f64; 4]> {
        use rayon::prelude::*;
        if i >= self.n || v.len() != self.w * self.h || v.par_iter().any(|x| !x.is_finite()) {
            bail!("Invalid movie output size or values");
        }
        let (lo, hi, sum, sum2) = v
            .par_chunks(1 << 16)
            .map(|c| c.iter().fold((f64::INFINITY, f64::NEG_INFINITY, 0.0, 0.0), |(lo, hi, s, s2), &x| {
                let x = x as f64;
                (lo.min(x), hi.max(x), s + x, s2 + x * x)
            }))
            .reduce(|| (f64::INFINITY, f64::NEG_INFINITY, 0.0, 0.0), |a, b| (a.0.min(b.0), a.1.max(b.1), a.2 + b.2, a.3 + b.3));
        let mut bytes = vec![0u8; v.len() * 4];
        bytes.par_chunks_mut(1 << 18).zip(v.par_chunks(1 << 16)).for_each(|(d, s)| {
            for (d, s) in d.chunks_exact_mut(4).zip(s) {
                d.copy_from_slice(&s.to_le_bytes());
            }
        });
        let at = 1024 + (i * self.w * self.h) as u64 * 4;
        if self.behind.is_none() {
            let file = self.file.try_clone()?;
            // Two sections in flight at most: memory stays bounded when the
            // disk is slower than the movies.
            let (send, read) = std::sync::mpsc::sync_channel::<(u64, Vec<u8>)>(2);
            let done = std::thread::spawn(move || -> Result<()> {
                for (at, bytes) in read {
                    // In pieces, retried when the system is short of memory.
                    crate::bigbuf::write_at(&file, &bytes, at).context("Cannot write the motion-corrected tilt series")?;
                    // Start writing to disk now, not when `finish` syncs a
                    // whole series out of the page cache.
                    #[cfg(target_os = "linux")]
                    unsafe {
                        use std::os::fd::AsRawFd;
                        libc::sync_file_range(file.as_raw_fd(), at as i64, bytes.len() as i64, libc::SYNC_FILE_RANGE_WRITE);
                    }
                }
                Ok(())
            });
            self.behind = Some(Behind { send, done });
        }
        if self.behind.as_ref().unwrap().send.send((at, bytes)).is_err() {
            // The writer stopped: its error says why.
            self.drain()?;
            bail!("Movie output writer thread has stopped");
        }
        Ok([lo, hi, sum, sum2])
    }

    /// Waits for the sections on their way to disk.
    pub fn drain(&mut self) -> Result<()> {
        let Some(Behind { send, done }) = self.behind.take() else { return Ok(()) };
        drop(send);
        done.join().map_err(|_| anyhow::anyhow!("Movie output writer thread crashed"))?
    }

    pub fn read(&mut self, i: usize) -> Result<Vec<f32>> {
        self.drain()?;
        if i >= self.n {
            bail!("Invalid movie output layer index");
        }
        let mut bytes = vec![0u8; self.w * self.h * 4];
        crate::bigbuf::read_at(&self.file, &mut bytes, 1024 + (i * self.w * self.h) as u64 * 4)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }

    /// Keeps only the sections `keep` (rising), moved up into their places.
    pub fn compact(&mut self, keep: &[usize]) -> Result<()> {
        self.drain()?;
        for (to, &from) in keep.iter().enumerate() {
            if from != to {
                let v = self.read(from)?;
                self.write(to, &v)?;
            }
        }
        self.drain()?;
        self.n = keep.len();
        self.file.set_len(Self::bytes(self.w, self.h, self.n))?;
        Ok(())
    }

    /// Writes the header for what the sections hold (`stats` as `write`
    /// returned them, one per section) and flushes the file.
    pub fn finish(&mut self, stats: &[[f64; 4]]) -> Result<()> {
        self.drain()?;
        let count = (self.w * self.h * stats.len().max(1)) as f64;
        let lo = stats.iter().map(|s| s[0]).fold(f64::INFINITY, f64::min);
        let hi = stats.iter().map(|s| s[1]).fold(f64::NEG_INFINITY, f64::max);
        let mean = stats.iter().map(|s| s[2]).sum::<f64>() / count;
        let sd = (stats.iter().map(|s| s[3]).sum::<f64>() / count - mean * mean).max(0.0).sqrt();
        let stats = if stats.is_empty() { [0.0; 4] } else { [lo as f32, hi as f32, mean as f32, sd as f32] };
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&crate::align::mrc_header(self.w, self.h, self.n, self.px, stats, "TifMrcView Pro: native motion correction"))?;
        self.file.sync_all()?;
        Ok(())
    }
}

pub fn single(path: &str, v: &[f32], w: usize, h: usize, px: f64) -> Result<()> {
    write(path, w, h, 1, px, |_| Ok(v.to_vec()))
}
pub fn protect(input: &str, output: &str) -> Result<()> {
    if Path::new(input)
        .canonicalize()
        .ok()
        .zip(Path::new(output).canonicalize().ok())
        .is_some_and(|(a, b)| a == b)
    {
        bail!("Cannot overwrite the input movie");
    }
    Ok(())
}
pub fn read_plane(path: &str) -> Result<Vec<f32>> {
    let img = crate::image::OpenImage::new(0, crate::formats::open(Path::new(path))?, 64 << 20);
    let p = img.page(0)?;
    Ok((0..p[0].w * p[0].h)
        .map(|i| p[0].data.get_f64(i) as f32)
        .collect())
}
pub fn text(path: &Path, text: &str) -> Result<()> {
    let part = path.with_extension("motion-text-part");
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&part)?;
    let temp = Temp(part.clone());
    f.write_all(text.as_bytes())?;
    f.sync_all()?;
    drop(f);
    check_cancel()?;
    fs::rename(&part, path)?;
    drop(temp);
    Ok(())
}

/// Diagnostic pairs share their intensity/log-power scales. PNGs never
/// substitute for an alignment or a scientific-resolution acceptance gate.
pub fn diagnostics(target: &str, before: &[f32], after: &[f32], w: usize, h: usize) -> Result<()> {
    let n = w.min(h).min(1024);
    let (x0, y0) = ((w - n) / 2, (h - n) / 2);
    let crop = |v: &[f32]| {
        (y0..y0 + n)
            .flat_map(|y| v[y * w + x0..y * w + x0 + n].iter().copied())
            .collect::<Vec<_>>()
    };
    let a = crop(before);
    let b = crop(after);
    png_pair(target, "before", "after", &a, &b, n, n)?;
    let side = (1usize << n.ilog2()).min(512);
    let ps = |v: &[f32]| crate::fft::spectrum(|x, y| v[y * n + x], [0, 0, n, n], side);
    let pa = ps(&a)?;
    let pb = ps(&b)?;
    png_pair(
        target,
        "before-ps",
        "after-ps",
        &pa.log,
        &pb.log,
        pa.n,
        pa.n,
    )?;
    let table = pa
        .radial
        .iter()
        .zip(pb.radial)
        .enumerate()
        .map(|(i, (a, b))| format!("{i}\t{a}\t{b}\n"))
        .collect::<String>();
    text(
        Path::new(&format!("{target}.radial.tsv")),
        &format!("frequency_bin\tuncorrected_log10_power\tcorrected_log10_power\n{table}"),
    )
}
fn png_pair(
    target: &str,
    an: &str,
    bn: &str,
    a: &[f32],
    b: &[f32],
    w: usize,
    h: usize,
) -> Result<()> {
    let mut values: Vec<f32> = a.iter().chain(b).copied().collect();
    values.sort_by(f32::total_cmp);
    let lo = values[values.len() / 100];
    let hi = values[values.len() * 99 / 100];
    for (name, v) in [(an, a), (bn, b)] {
        let bytes = v
            .iter()
            .map(|v| ((v - lo) / (hi - lo).max(1e-20) * 255.0).clamp(0.0, 255.0) as u8)
            .collect();
        image::GrayImage::from_raw(w as u32, h as u32, bytes)
            .ok_or_else(|| anyhow::anyhow!("Invalid PNG size"))?
            .save(format!("{target}.{name}.png"))?;
    }
    Ok(())
}
