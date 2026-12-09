//! Native EER grouping. TIFF parses directories only; shared event decoding
//! counts mapped fractions in parallel, each worker into its own frame. Raw
//! fractions are never materialised as full-resolution images.
use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use rayon::prelude::*;
use std::{fs::File, io::Cursor, path::Path};
use tiff::{decoder::Decoder, tags::Tag};
#[path = "../../../plugins/thermo/src/eer_decode.rs"]
pub mod events;
struct Fraction {
    strips: Vec<(usize, usize)>,
    rows: usize,
    compression: u32,
    bits: (u32, u32, u32),
}
pub struct Eer {
    map: Mmap,
    pub w: usize,
    pub h: usize,
    frames: Vec<Fraction>,
}
impl Eer {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: the input is read-only and must not be truncated while open.
        let map = unsafe { Mmap::map(&file)? };
        let mut d = Decoder::new(Cursor::new(&map[..]))?;
        let (w, h) = d.dimensions()?;
        let (w, h) = (w as usize, h as usize);
        let mut frames = vec![];
        if w == 0 || h == 0 || w.saturating_mul(h) > 1 << 28 {
            bail!("EER 尺寸无效");
        }
        loop {
            if d.dimensions()? != (w as u32, h as u32) {
                bail!("EER 分帧尺寸不一致");
            }
            let c = d.get_tag_u32(Tag::Compression)?;
            let tag = |d: &mut Decoder<Cursor<&[u8]>>, n| d.get_tag_u32(Tag::Unknown(n));
            let bits = match c {
                65000 => (8, 2, 2),
                65001 => (7, 2, 2),
                65002 => (
                    tag(&mut d, 65007).unwrap_or(7),
                    tag(&mut d, 65008).unwrap_or(2),
                    tag(&mut d, 65009).unwrap_or(2),
                ),
                1 => (0, 0, 0),
                _ => bail!("不支持 EER 压缩 {c}"),
            };
            let offsets = d.get_tag_u64_vec(Tag::StripOffsets)?;
            let lengths = d.get_tag_u64_vec(Tag::StripByteCounts)?;
            if offsets.is_empty() || offsets.len() != lengths.len() {
                bail!("EER strips 无效");
            }
            let mut strips = vec![];
            for (o, n) in offsets.into_iter().zip(lengths) {
                let end = o.checked_add(n).context("EER strip 溢出")?;
                if end > map.len() as u64 {
                    bail!("EER strip 截断");
                }
                strips.push((o as usize, n as usize));
            }
            let rows = d.get_tag_u32(Tag::RowsPerStrip).unwrap_or(h as u32) as usize;
            if rows == 0 {
                bail!("EER RowsPerStrip 为 0");
            }
            frames.push(Fraction {
                strips,
                rows,
                compression: c,
                bits,
            });
            if !d.more_images() {
                break;
            }
            d.next_image()?;
        }
        Ok(Self { map, w, h, frames })
    }
    pub fn len(&self) -> usize {
        self.frames.len()
    }
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }
    /// Adds the events of one fraction to `acc` (the rendered frame, `up`
    /// times the detector's size).
    fn count(&self, f: &Fraction, up: usize, acc: &mut [u16]) -> Result<()> {
        let rw = self.w * up;
        for (j, &(off, len)) in f.strips.iter().enumerate() {
            let y0 = j * f.rows;
            if y0 >= self.h {
                bail!("EER strip 行数超限");
            }
            let rows = f.rows.min(self.h - y0);
            let src = &self.map[off..off + len];
            if f.compression == 1 {
                if src.len() < rows * self.w {
                    bail!("EER 原始 strip 截断");
                }
                for (i, &n) in src[..rows * self.w].iter().enumerate() {
                    let at = ((y0 + i / self.w) * up) * rw + (i % self.w) * up;
                    acc[at] = acc[at].saturating_add(n as u16);
                }
            } else {
                events::events(src, rows * self.w, f.bits, |p, sx, sy| {
                    let (dx, dy) = if up == 2 {
                        (events::subpixel_2x(sx, f.bits.1), events::subpixel_2x(sy, f.bits.2))
                    } else {
                        (0, 0)
                    };
                    let at = ((y0 + p / self.w) * up + dy) * rw + (p % self.w) * up + dx;
                    acc[at] = acc[at].saturating_add(1);
                })
                .map_err(anyhow::Error::msg)?;
            }
        }
        Ok(())
    }
    /// The events of one compressed fraction, in detector order: the
    /// detector pixel shifted left by two, the 2× subpixel (dy, dx) below.
    fn events(&self, f: &Fraction, up: usize, out: &mut Vec<u32>) -> Result<()> {
        out.clear();
        for (j, &(off, len)) in f.strips.iter().enumerate() {
            let y0 = j * f.rows;
            if y0 >= self.h {
                bail!("EER strip 行数超限");
            }
            let rows = f.rows.min(self.h - y0);
            let base = y0 * self.w;
            events::events(&self.map[off..off + len], rows * self.w, f.bits, |p, sx, sy| {
                let (dx, dy) = if up == 2 {
                    (events::subpixel_2x(sx, f.bits.1), events::subpixel_2x(sy, f.bits.2))
                } else {
                    (0, 0)
                };
                out.push((((base + p) as u32) << 2) | (dy << 1 | dx) as u32);
            })
            .map_err(anyhow::Error::msg)?;
        }
        Ok(())
    }
    pub fn group(&self, start: usize, count: usize, up: usize) -> Result<Vec<f32>> {
        Ok(self.group_max(start, count, up)?.0)
    }
    /// `group`, with the frame's largest count: taken from each band of rows
    /// while it is still in cache, so a reader needs no pass of its own over
    /// the frame (an EER frame holds whole, non-negative counts by
    /// construction).
    pub fn group_max(&self, start: usize, count: usize, up: usize) -> Result<(Vec<f32>, f32)> {
        self.group_max_into(start, count, up, Vec::new())
    }
    /// `group_max` into `buf`, a frame from an earlier group: cleared, not
    /// allocated again (fresh pages for 64 MB every group cost page faults).
    pub fn group_max_into(&self, start: usize, count: usize, up: usize, mut buf: Vec<f32>) -> Result<(Vec<f32>, f32)> {
        if ![1, 2].contains(&up) || start >= self.len() || count == 0 {
            bail!("EER 分组或超分辨率参数无效");
        }
        let end = (start + count).min(self.len());
        let rw = self.w * up;
        let len = rw * self.h * up;
        let fractions = &self.frames[start..end];
        if self.w * self.h <= 1 << 30 && fractions.iter().all(|f| f.compression != 1) {
            // Each fraction is decoded on its own (its bit stream is
            // sequential) into a list of events in detector order; then
            // bands of rows of the frame are filled in parallel, each from
            // its slice of every list. No worker allocates a frame of its
            // own: a frame per worker per group (32 MB at 4096², fresh pages
            // every time) used to spend half the time in the kernel.
            let lists: Vec<Vec<u32>> = fractions
                .par_iter()
                .map(|f| -> Result<Vec<u32>> {
                    super::check_cancel()?;
                    // About eleven bits an event in the 7-bit codes.
                    let mut v = Vec::with_capacity(f.strips.iter().map(|s| s.1).sum::<usize>() * 8 / 10);
                    self.events(f, up, &mut v)?;
                    Ok(v)
                })
                .collect::<Result<_>>()?;
            buf.clear();
            buf.resize(len, 0.0);
            let mut out = buf;
            let band = 64usize.min(self.h);
            let max = out.par_chunks_mut(band * up * rw).enumerate().map(|(b, rows)| {
                let (lo, hi) = (((b * band * self.w) as u32) << 2, ((((b + 1) * band).min(self.h) * self.w) as u32) << 2);
                let first = b * band;
                for list in &lists {
                    let a = list.partition_point(|&e| e < lo);
                    let z = list.partition_point(|&e| e < hi);
                    for &e in &list[a..z] {
                        let p = (e >> 2) as usize;
                        let (dy, dx) = ((e >> 1 & 1) as usize, (e & 1) as usize);
                        let at = ((p / self.w - first) * up + dy) * rw + (p % self.w) * up + dx;
                        rows[at] += 1.0;
                    }
                }
                rows.iter().fold(0.0f32, |m, &v| m.max(v))
            }).reduce(|| 0.0, f32::max);
            return Ok((out, max));
        }
        let out = self.group_per_worker(start, count, up)?;
        let max = out.par_iter().copied().reduce(|| 0.0, f32::max);
        Ok((out, max))
    }
    /// The earlier way, kept for uncompressed fractions (and to compare
    /// with): every worker counts its share into a frame of its own (two
    /// bytes a pixel), and the frames are added up. At most about 1 GB of
    /// such frames at once.
    pub fn group_per_worker(&self, start: usize, count: usize, up: usize) -> Result<Vec<f32>> {
        if ![1, 2].contains(&up) || start >= self.len() || count == 0 {
            bail!("EER 分组或超分辨率参数无效");
        }
        let fractions = &self.frames[start..(start + count).min(self.len())];
        let len = self.w * up * self.h * up;
        let mut out = vec![0.0f32; len];
        let workers = rayon::current_num_threads().clamp(1, ((1usize << 30) / (2 * len)).max(1));
        let share = fractions.len().div_ceil(workers).max(1);
        let parts: Vec<Vec<u16>> = fractions
            .par_chunks(share)
            .map(|chunk| -> Result<Vec<u16>> {
                let mut acc = vec![0u16; len];
                for f in chunk {
                    super::check_cancel()?;
                    self.count(f, up, &mut acc)?;
                }
                Ok(acc)
            })
            .collect::<Result<_>>()?;
        out.par_iter_mut().enumerate().for_each(|(i, o)| *o = parts.iter().map(|p| p[i] as u32).sum::<u32>() as f32);
        Ok(out)
    }

    /// Deterministic K-way Binomial thinning of raw EER electron events over
    /// fractions `[start .. start + count)`. Every decoded electron event is
    /// independently and uniformly routed into one of `k` buckets via a
    /// SplitMix64 hash of `(seed, fraction_index, event_ordinal)`, preserving
    /// exact mass conservation (`sum_b bucket[b] == group`) and identical
    /// cumulative dose/motion histories across all `k` sub-streams.
    pub fn thin_kfold(&self, start: usize, count: usize, up: usize, k: usize, seed: u64) -> Result<Vec<Vec<f32>>> {
        if ![1, 2].contains(&up) || start >= self.len() || count == 0 || !(2..=16).contains(&k) {
            bail!("EER K 路 thinning 参数无效 (up={up}, k={k}, start={start}, count={count})");
        }
        let end = (start + count).min(self.len());
        let rw = self.w * up;
        let len = rw * self.h * up;
        let fractions = &self.frames[start..end];
        let mut buckets: Vec<Vec<f32>> = (0..k).map(|_| vec![0.0f32; len]).collect();
        if self.w * self.h <= 1 << 30 && fractions.iter().all(|f| f.compression != 1) {
            let lists: Vec<(usize, Vec<u32>)> = fractions
                .par_iter()
                .enumerate()
                .map(|(fi, f)| -> Result<(usize, Vec<u32>)> {
                    super::check_cancel()?;
                    let mut v = Vec::with_capacity(f.strips.iter().map(|s| s.1).sum::<usize>() * 8 / 10);
                    self.events(f, up, &mut v)?;
                    Ok((start + fi, v))
                })
                .collect::<Result<_>>()?;
            let band = 64usize.min(self.h);
            let n_bands = self.h.div_ceil(band);
            let k_u64 = k as u64;
            // Compute per-band contributions in parallel across bands to keep
            // memory bounded without duplicating full frames per thread.
            let band_results: Vec<(usize, usize, Vec<Vec<f32>>)> = (0..n_bands)
                .into_par_iter()
                .map(|b| {
                    let first = b * band;
                    let last = ((b + 1) * band).min(self.h);
                    let bh = (last - first) * up;
                    let blen = bh * rw;
                    let lo = ((first * self.w) as u32) << 2;
                    let hi = ((last * self.w) as u32) << 2;
                    let mut local: Vec<Vec<f32>> = (0..k).map(|_| vec![0.0f32; blen]).collect();
                    for (fi, list) in &lists {
                        let a = list.partition_point(|&e| e < lo);
                        let z = list.partition_point(|&e| e < hi);
                        let fmix = splitmix64(seed ^ ((*fi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
                        for (ord, &e) in list[a..z].iter().enumerate() {
                            let h = splitmix64(fmix ^ ((a + ord) as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (e as u64));
                            let bkt = (h % k_u64) as usize;
                            let p = (e >> 2) as usize;
                            let (dy, dx) = ((e >> 1 & 1) as usize, (e & 1) as usize);
                            let at = ((p / self.w - first) * up + dy) * rw + (p % self.w) * up + dx;
                            local[bkt][at] += 1.0;
                        }
                    }
                    (first * up * rw, blen, local)
                })
                .collect();
            for (off, blen, local) in band_results {
                for bkt in 0..k {
                    buckets[bkt][off..off + blen].copy_from_slice(&local[bkt]);
                }
            }
            return Ok(buckets);
        }
        // Fallback for uncompressed fractions: split each integer pixel count
        // independently into `0..k` (exact multinomial(n; 1/k,...,1/k)).
        let k_u64 = k as u64;
        for (fi, f) in fractions.iter().enumerate() {
            super::check_cancel()?;
            let mut acc = vec![0u16; len];
            self.count(f, up, &mut acc)?;
            let fmix = splitmix64(seed ^ ((start + fi) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            for (i, &cnt) in acc.iter().enumerate() {
                for c in 0..cnt {
                    let h = splitmix64(fmix ^ ((i as u64) << 16 | c as u64));
                    buckets[(h % k_u64) as usize][i] += 1.0;
                }
            }
        }
        Ok(buckets)
    }

    /// Single-pass exact `K`-way Binomial thinning of all raw EER fractions with
    /// per-group global motion shifts (`shifts[g]` in binned output pixels) and
    /// integer detector binning (`bin >= 1`, e.g. `bin = 2` maps `4096 -> 2048`).
    /// Preserves exact shot-noise independence across all `K` output planes and
    /// matches `motion::series` shift/scale conventions without materializing
    /// uncompressed 4K frame stacks.
    pub fn thin_kfold_shifted_binned(
        &self,
        group_counts: &[usize],
        shifts: &[[f64; 2]],
        bin: usize,
        k: usize,
        seed: u64,
    ) -> Result<(Vec<Vec<f32>>, usize, usize)> {
        if bin == 0 || !(2..=16).contains(&k) {
            bail!("thin_kfold_shifted_binned 参数无效 (bin={bin}, k={k})");
        }
        let ow = self.w / bin;
        let oh = self.h / bin;
        if ow == 0 || oh == 0 {
            bail!("bin={bin} 超过 EER 尺寸 ({}x{})", self.w, self.h);
        }
        // Build fraction -> shift lookup table from `group_counts` & `shifts`.
        let mut frac_shift = Vec::with_capacity(self.len());
        for (gi, &cnt) in group_counts.iter().enumerate() {
            let sh = shifts.get(gi).copied().unwrap_or([0.0, 0.0]);
            for _ in 0..cnt {
                if frac_shift.len() < self.len() {
                    frac_shift.push(sh);
                }
            }
        }
        let last_sh = shifts.last().copied().unwrap_or([0.0, 0.0]);
        while frac_shift.len() < self.len() {
            frac_shift.push(last_sh);
        }

        let lists: Vec<(usize, Vec<u32>)> = self
            .frames
            .par_iter()
            .enumerate()
            .map(|(fi, f)| -> Result<(usize, Vec<u32>)> {
                super::check_cancel()?;
                let mut v = Vec::with_capacity(f.strips.iter().map(|s| s.1).sum::<usize>() * 8 / 10);
                self.events(f, 1, &mut v)?;
                Ok((fi, v))
            })
            .collect::<Result<_>>()?;

        let len = ow * oh;
        let mut buckets: Vec<Vec<f32>> = (0..k).map(|_| vec![0.0f32; len]).collect();
        let inv_bin = 1.0 / bin as f64;
        let scale = 1.0 / (bin * bin) as f32;
        let k_u64 = k as u64;
        let w_raw = self.w;

        // Partition fractions into chunks processed in parallel (capped at 4 to keep peak RAM
        // bounded even for k=16), then reduce into `buckets`.
        let n_chunks = rayon::current_num_threads().clamp(1, 4).min(lists.len().max(1));
        let chunk_sz = lists.len().div_ceil(n_chunks);
        let partials: Vec<Vec<Vec<f32>>> = lists
            .par_chunks(chunk_sz)
            .map(|chunk| {
                let mut local: Vec<Vec<f32>> = (0..k).map(|_| vec![0.0f32; len]).collect();
                for (fi, list) in chunk {
                    let [dx, dy] = frac_shift[*fi];
                    let fmix = splitmix64(seed ^ ((*fi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
                    for (ord, &e) in list.iter().enumerate() {
                        let h = splitmix64(fmix ^ ((ord as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)) ^ (e as u64));
                        let bkt = (h % k_u64) as usize;
                        let p = (e >> 2) as usize;
                        let ex = (p % w_raw) as f64;
                        let ey = (p / w_raw) as f64;
                        let ox = ((ex + 0.5) * inv_bin - dx).floor() as isize;
                        let oy = ((ey + 0.5) * inv_bin - dy).floor() as isize;
                        if ox >= 0 && ox < ow as isize && oy >= 0 && oy < oh as isize {
                            local[bkt][oy as usize * ow + ox as usize] += scale;
                        }
                    }
                }
                local
            })
            .collect();

        for part in partials {
            for bkt in 0..k {
                buckets[bkt].par_iter_mut().zip(&part[bkt]).for_each(|(a, &b)| *a += b);
            }
        }
        Ok((buckets, ow, oh))
    }

    /// Physical shot-noise & detector-correlation audit for Phase 0 Gate 0.
    /// Splits fractions into even/odd temporal halves `(T_even, T_odd)` to
    /// cancel static specimen signal and illumination gradients, then measures:
    /// - `fano_time = Var(T_even - T_odd) / Mean(T_even + T_odd)` (ideal Poisson = 1.0;
    ///   coincidence loss gives < 1.0; clustering/super-Poisson gives > 1.0);
    /// - lag-1 spatial autocorrelations `(rho_dx1, rho_dy1)` of `T_even - T_odd`
    ///   (detector PSF / centroiding correlation);
    /// - cross-contrast correlation of K=4 thinned buckets `(Q0-Q1)` vs `(Q2-Q3)`
    ///   (must lie within ±3/sqrt(N) for orthogonal sub-streams).
    pub fn poisson_audit(&self, start: usize, count: usize, gain: Option<&[f32]>, up: usize, seed: u64) -> Result<PoissonAudit> {
        if ![1, 2].contains(&up) || start >= self.len() || count < 2 {
            bail!("EER Poisson 审计参数无效");
        }
        let end = (start + count).min(self.len());
        let actual = end - start;
        let rw = self.w * up;
        let rh = self.h * up;
        let len = rw * rh;
        let mut t_even = vec![0.0f32; len];
        let mut t_odd = vec![0.0f32; len];
        let pairs = actual / 2;
        if pairs == 0 {
            bail!("EER 分帧数不足 2，无法做偶奇时间半差 Fano 体检");
        }
        // Accumulate even and odd temporal fractions independently.
        let mut buf = Vec::new();
        for i in 0..2 * pairs {
            let (f, _) = self.group_max_into(start + i, 1, up, buf)?;
            let dst = if i % 2 == 0 { &mut t_even } else { &mut t_odd };
            dst.par_iter_mut().zip(&f).for_each(|(a, &b)| *a += b);
            buf = f;
        }
        let apply_gain = |v: &mut [f32]| {
            if let Some(g) = gain {
                if g.len() == v.len() {
                    v.par_iter_mut().zip(g).for_each(|(a, &b)| *a *= b);
                }
            }
        };
        let stats_pair = |a: &[f32], b: &[f32]| -> (f64, f64, f64, f64, f64) {
            let n = a.len() as f64;
            let (mut sum_tot, mut sum_d, mut sum_d2) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b) {
                let s = (x + y) as f64;
                let d = (x - y) as f64;
                sum_tot += s;
                sum_d += d;
                sum_d2 += d * d;
            }
            let mean_tot = sum_tot / n;
            let mean_d = sum_d / n;
            let var_d = (sum_d2 / n - mean_d * mean_d).max(0.0);
            let fano = if mean_tot > 1e-12 { var_d / mean_tot } else { f64::NAN };
            // Nearest-neighbor spatial correlation of difference image d = a - b.
            let (mut c_x, mut c_y, mut nx, mut ny) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for y in 0..rh {
                let row = y * rw;
                for x in 0..rw {
                    let d0 = (a[row + x] - b[row + x]) as f64 - mean_d;
                    if x + 1 < rw {
                        let d1 = (a[row + x + 1] - b[row + x + 1]) as f64 - mean_d;
                        c_x += d0 * d1;
                        nx += 1.0;
                    }
                    if y + 1 < rh {
                        let d2 = (a[row + rw + x] - b[row + rw + x]) as f64 - mean_d;
                        c_y += d0 * d2;
                        ny += 1.0;
                    }
                }
            }
            let rho_x = if var_d > 1e-12 && nx > 0.0 { (c_x / nx) / var_d } else { 0.0 };
            let rho_y = if var_d > 1e-12 && ny > 0.0 { (c_y / ny) / var_d } else { 0.0 };
            (sum_tot, mean_tot, fano, rho_x, rho_y)
        };
        let (total_events, mean_per_px, fano_raw, rho_dx1_raw, rho_dy1_raw) = stats_pair(&t_even, &t_odd);
        let fano_gained = if gain.is_some() {
            apply_gain(&mut t_even);
            apply_gain(&mut t_odd);
            Some(stats_pair(&t_even, &t_odd).2)
        } else {
            None
        };
        // Check 4-way thinning orthogonality: Corr(Q0 - Q1, Q2 - Q3).
        let q = self.thin_kfold(start, 2 * pairs, up, 4, seed)?;
        let (mut s12, mut s11, mut s22, mut m1, mut m2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..len {
            let d1 = (q[0][i] - q[1][i]) as f64;
            let d2 = (q[2][i] - q[3][i]) as f64;
            m1 += d1;
            m2 += d2;
        }
        m1 /= len as f64;
        m2 /= len as f64;
        for i in 0..len {
            let d1 = (q[0][i] - q[1][i]) as f64 - m1;
            let d2 = (q[2][i] - q[3][i]) as f64 - m2;
            s12 += d1 * d2;
            s11 += d1 * d1;
            s22 += d2 * d2;
        }
        let k4_cross_corr = if s11 > 0.0 && s22 > 0.0 { s12 / (s11 * s22).sqrt() } else { 0.0 };
        // Also check direct pair correlation Corr(Q0, Q1) after removing local 16x16 block mean
        // (detects negative coincidence covariance Cov(Q0, Q1) = p(1-p)(Var - Mean)).
        let (mut c01, mut v0, mut v1) = (0.0f64, 0.0f64, 0.0f64);
        let blk = 16usize;
        for by in (0..rh).step_by(blk) {
            let y1 = (by + blk).min(rh);
            for bx in (0..rw).step_by(blk) {
                let x1 = (bx + blk).min(rw);
                let cnt = ((y1 - by) * (x1 - bx)) as f64;
                if cnt < 4.0 {
                    continue;
                }
                let (mut a0, mut a1) = (0.0f64, 0.0f64);
                for y in by..y1 {
                    for x in bx..x1 {
                        a0 += q[0][y * rw + x] as f64;
                        a1 += q[1][y * rw + x] as f64;
                    }
                }
                a0 /= cnt;
                a1 /= cnt;
                for y in by..y1 {
                    for x in bx..x1 {
                        let d0 = q[0][y * rw + x] as f64 - a0;
                        let d1 = q[1][y * rw + x] as f64 - a1;
                        c01 += d0 * d1;
                        v0 += d0 * d0;
                        v1 += d1 * d1;
                    }
                }
            }
        }
        let k4_local_pair_corr = if v0 > 0.0 && v1 > 0.0 { c01 / (v0 * v1).sqrt() } else { 0.0 };
        Ok(PoissonAudit {
            width: rw,
            height: rh,
            fractions_used: 2 * pairs,
            total_events,
            mean_per_px,
            fano_raw,
            fano_gained,
            rho_dx1_raw,
            rho_dy1_raw,
            k4_cross_corr,
            k4_local_pair_corr,
        })
    }
}

#[derive(Clone, Debug, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PoissonAudit {
    pub width: usize,
    pub height: usize,
    pub fractions_used: usize,
    pub total_events: f64,
    pub mean_per_px: f64,
    pub fano_raw: f64,
    pub fano_gained: Option<f64>,
    pub rho_dx1_raw: f64,
    pub rho_dy1_raw: f64,
    pub k4_cross_corr: f64,
    pub k4_local_pair_corr: f64,
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}
