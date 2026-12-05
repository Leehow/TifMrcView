//! An objective measure of a tomogram's quality for choosing how the
//! pipeline reconstructs: the Fourier shell correlation (FSC) of two
//! independent halves — tomograms from the even and the odd frames of each
//! movie, or, without them, from alternate tilts. Where both halves agree,
//! there is signal; the frequency where the FSC falls below 0.143 is the
//! usual resolution estimate. Linear filters change both halves alike, so
//! the FSC judges the reconstruction and CTF correction, not display filters.

/// FSC of two volumes [z][y][x] of the same shape, on the central box with
/// power-of-two sides. Returns (spatial frequency in 1/Å, FSC) per shell;
/// shells are one step of the shortest side wide.
pub fn fsc(a: &[f32], b: &[f32], shape: [usize; 3], pixel_a: f64) -> Vec<(f64, f64)> {
    let [w, h, z] = shape;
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
        let mean = out.iter().map(|&x| x as f64).sum::<f64>() / out.len() as f64;
        out.iter().map(|&x| x - mean as f32).collect()
    };
    let (fa, fb) = (fft3(&crop(a), [nx, ny, nz]), fft3(&crop(b), [nx, ny, nz]));
    let shells = nx.min(ny).min(nz) / 2;
    let mut num = vec![0f64; shells + 1];
    let mut da = vec![0f64; shells + 1];
    let mut db = vec![0f64; shells + 1];
    let f = |i: usize, n: usize| crate::motion::sum::freq(i, n) / n as f64;
    for k in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let r = (f(x, nx).powi(2) + f(y, ny).powi(2) + f(k, nz).powi(2)).sqrt();
                let s = (r * 2.0 * shells as f64).round() as usize;
                if s > shells {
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
    (1..=shells).map(|s| (s as f64 / (2.0 * shells as f64) / pixel_a, num[s] / (da[s] * db[s]).sqrt().max(1e-30))).collect()
}

/// The frequency (1/Å) where the curve first drops below `threshold`.
pub fn crossing(curve: &[(f64, f64)], threshold: f64) -> f64 {
    for w in curve.windows(2) {
        if w[1].1 < threshold {
            let t = (w[0].1 - threshold) / (w[0].1 - w[1].1).max(1e-12);
            return w[0].0 + t * (w[1].0 - w[0].0);
        }
    }
    curve.last().map_or(0.0, |c| c.0)
}

/// Mean FSC between two frequencies (1/Å): a steadier single number than a crossing.
pub fn mean_between(curve: &[(f64, f64)], lo: f64, hi: f64) -> f64 {
    let v: Vec<f64> = curve.iter().filter(|c| c.0 >= lo && c.0 <= hi).map(|c| c.1).collect();
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// Complex 3D FFT of a real volume [z][y][x] (power-of-two sides).
fn fft3(v: &[f32], [nx, ny, nz]: [usize; 3]) -> Vec<(f64, f64)> {
    use rayon::prelude::*;
    let mut re = v.to_vec();
    let mut im = vec![0f32; v.len()];
    let fx = crate::fft::Fft::new(nx);
    re.par_chunks_mut(nx).zip(im.par_chunks_mut(nx)).for_each(|(r, i)| fx.run(r, i));
    let along = |re: &mut Vec<f32>, im: &mut Vec<f32>, n: usize, stride: usize, count: usize, base: &(dyn Fn(usize) -> usize + Sync)| {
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

/// FRC of two images [y][x] of the same shape, central power-of-two box.
pub fn frc(a: &[f32], b: &[f32], w: usize, h: usize, pixel_a: f64) -> Vec<(f64, f64)> {
    // A one-section volume: the 3D transform with z = 1 is the 2D one.
    fsc_shells(a, b, [w, h, 1], pixel_a)
}

/// `fsc` without the cubic shell limit of the shortest side (for z = 1).
fn fsc_shells(a: &[f32], b: &[f32], shape: [usize; 3], pixel_a: f64) -> Vec<(f64, f64)> {
    let [w, h, z] = shape;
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
        let mean = out.iter().map(|&x| x as f64).sum::<f64>() / out.len() as f64;
        out.iter().map(|&x| x - mean as f32).collect()
    };
    let (fa, fb) = (fft3(&crop(a), [nx, ny, nz]), fft3(&crop(b), [nx, ny, nz]));
    let shells = nx.min(ny) / 2;
    let (mut num, mut da, mut db) = (vec![0f64; shells + 1], vec![0f64; shells + 1], vec![0f64; shells + 1]);
    let f = |i: usize, n: usize| crate::motion::sum::freq(i, n) / n as f64;
    for k in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let r = (f(x, nx).powi(2) + f(y, ny).powi(2) + if nz > 1 { f(k, nz).powi(2) } else { 0.0 }).sqrt();
                let s = (r * 2.0 * shells as f64).round() as usize;
                if s > shells {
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
    (1..=shells).map(|s| (s as f64 / (2.0 * shells as f64) / pixel_a, num[s] / (da[s] * db[s]).sqrt().max(1e-30))).collect()
}

/// Projects a volume [z][y][x] (thickness z, width w, height h) along a
/// view tilted by θ: one image [y][x], with `recon`'s forward projector.
pub fn project(vol: &[f32], w: usize, h: usize, z: usize, theta: f64, z_offset: f64) -> anyhow::Result<Vec<f32>> {
    use rayon::prelude::*;
    let g = super::recon::Geometry::new(w, z, &[theta, theta + 1e-3, theta + 2e-3], z_offset)?;
    let mut one = g.clone();
    one.trig.truncate(1);
    one.weight.truncate(1);
    let rows: Vec<Vec<f32>> = (0..h)
        .into_par_iter()
        .map(|y| {
            let slice: Vec<f32> = (0..z).flat_map(|k| vol[(k * h + y) * w..(k * h + y + 1) * w].iter().copied()).collect();
            super::recon::forward(&one, &slice)
        })
        .collect();
    Ok(rows.concat())
}

/// Frequency bands (cycles/pixel) in which held-out views are compared.
pub const HELD_BANDS: [(f64, f64); 4] = [(0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.35)];

/// The one wide band (cycles/pixel) a view's agreement is summed up in: from
/// where the specimen's shape shows to where little but noise is left.
pub const HELD_WIDE: (f64, f64) = (0.05, 0.25);

/// Measured views to score a volume against: aligned as the volume's
/// reconstruction took its views (tilt axis along Y), [view][y][x].
#[derive(Clone, Copy)]
pub struct HeldViews<'a> {
    pub views: &'a [f32],
    pub w: usize,
    pub h: usize,
    /// Tilt of each view, degrees.
    pub angles: &'a [f64],
    /// Where the volume's middle section lies from the tilt axis, sections.
    pub z_offset: f64,
    /// The volume's slope along Y (`recon::Params::y_slope`), 0 for none.
    pub y_slope: f64,
}

/// Rows of a tomogram made with a slope along Y (`recon::Params::y_slope`):
/// the margin at each side of the level volume, thicker by both, that its
/// rows were cut from, and each row's first section in that volume.
pub fn slope_rows(h: usize, y_slope: f64) -> (usize, Vec<isize>) {
    let half = (y_slope.abs() * h.saturating_sub(1) as f64 / 2.0).ceil() as usize;
    let centre = (h as f64 - 1.0) / 2.0;
    (half, (0..h).map(|y| half as isize + (y_slope * (y as f64 - centre)).round() as isize).collect())
}

/// A tomogram [z][y][x] made with `y_slope` put back into the level volume
/// its rows were cut from (zero where no row reaches), and that volume's
/// thickness: what projects like the measured views.
pub fn unslope(vol: &[f32], w: usize, h: usize, z: usize, y_slope: f64) -> (Vec<f32>, usize) {
    let (half, start) = slope_rows(h, y_slope);
    let deep = z + 2 * half;
    let mut out = vec![0f32; w * h * deep];
    for (y, &s) in start.iter().enumerate() {
        for k in 0..z {
            let d = k as isize + s;
            if (0..deep as isize).contains(&d) {
                let dst = (d as usize * h + y) * w;
                out[dst..dst + w].copy_from_slice(&vol[(k * h + y) * w..(k * h + y + 1) * w]);
            }
        }
    }
    (out, deep)
}

/// How a volume's projections agree with measured views: per view and band
/// of `HELD_BANDS` the sums Σ Re(P·Q*), Σ|P|², Σ|Q|² over the band's ring.
#[derive(Clone, Debug, Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TiltScore {
    pub angles: Vec<f64>,
    pub sums: Vec<[[f64; 3]; HELD_BANDS.len()]>,
    /// The same sums per view over `HELD_WIDE`.
    pub wide: Vec<[f64; 3]>,
}

impl TiltScore {
    fn of(s: &[f64; 3]) -> f64 {
        s[0] / (s[1] * s[2]).sqrt().max(1e-30)
    }

    /// FRC of each view in band `b`.
    pub fn per_view(&self, b: usize) -> Vec<f64> {
        self.sums.iter().map(|s| Self::of(&s[b])).collect()
    }

    /// FRC of each view over `HELD_WIDE`.
    pub fn wide_per_view(&self) -> Vec<f64> {
        self.wide.iter().map(Self::of).collect()
    }

    /// Mean over the views of their FRC over `HELD_WIDE`, and its standard error.
    pub fn wide_mean(&self) -> (f64, f64) {
        mean_se(&self.wide_per_view())
    }

    /// How much `self` beats `base` over `HELD_WIDE`: mean paired
    /// difference of the views' FRC and its standard error (the same views).
    pub fn wide_better(&self, base: &TiltScore) -> (f64, f64) {
        mean_se(&self.wide_per_view().iter().zip(base.wide_per_view()).map(|(x, y)| x - y).collect::<Vec<_>>())
    }

    /// FRC of all views together, per band.
    pub fn frc(&self) -> Vec<f64> {
        (0..HELD_BANDS.len())
            .map(|b| {
                let mut t = [0f64; 3];
                for s in &self.sums {
                    for k in 0..3 {
                        t[k] += s[b][k];
                    }
                }
                Self::of(&t)
            })
            .collect()
    }

    /// Per band: how much `self` beats `base` (mean paired difference of
    /// the views' FRC) and the standard error of that. The views must be
    /// the same ones in the same order.
    pub fn better(&self, base: &TiltScore) -> Vec<(f64, f64)> {
        (0..HELD_BANDS.len())
            .map(|b| {
                mean_se(&self.per_view(b).iter().zip(base.per_view(b)).map(|(x, y)| x - y).collect::<Vec<_>>())
            })
            .collect()
    }

    /// Both scores' sums added, view by view (the same views).
    fn add(mut self, other: &TiltScore) -> TiltScore {
        for (s, o) in self.sums.iter_mut().zip(&other.sums) {
            for b in 0..HELD_BANDS.len() {
                for k in 0..3 {
                    s[b][k] += o[b][k];
                }
            }
        }
        for (s, o) in self.wide.iter_mut().zip(&other.wide) {
            for k in 0..3 {
                s[k] += o[k];
            }
        }
        self
    }
}

/// Mean and the standard error of the mean.
fn mean_se(d: &[f64]) -> (f64, f64) {
    let n = d.len().max(1) as f64;
    let mean = d.iter().sum::<f64>() / n;
    let var = d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    (mean, (var / n).sqrt())
}

/// Scores any volume [z][y][x] (`dims` = width, height, thickness) against
/// measured views: it is projected along each view's tilt (`project`) and
/// compared with the view by Fourier ring correlation, on the middle
/// square of at most half the width, where the rays stay inside the slab.
/// For views that were left out of everything the volume was made from,
/// this measures what the volume says about directions it never saw (the
/// missing wedge, when the views lie beyond the tilt range used).
pub fn score_views(vol: &[f32], dims: [usize; 3], held: &HeldViews) -> anyhow::Result<TiltScore> {
    let [w, h, z] = dims;
    if held.w != w || held.h != h || held.views.len() != held.angles.len() * w * h || vol.len() != w * h * z {
        anyhow::bail!("the views kept back differ in size from the volume");
    }
    let side = 1usize << (w / 2).min(h).max(2).ilog2();
    let (x0, y0) = ((w - side) / 2, (h - side) / 2);
    let crop = |src: &[f32]| -> Vec<f32> {
        let v: Vec<f32> = (0..side * side).map(|i| src[(y0 + i / side) * w + x0 + i % side]).collect();
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        v.iter().map(|x| x - mean).collect()
    };
    let f = |i: usize| crate::motion::sum::freq(i, side) / side as f64;
    let level = (held.y_slope != 0.0).then(|| unslope(vol, w, h, z, held.y_slope));
    let (vol, z) = level.as_ref().map_or((vol, z), |(v, d)| (&v[..], *d));
    let mut out = TiltScore { angles: held.angles.to_vec(), sums: vec![], wide: vec![] };
    for (k, &theta) in held.angles.iter().enumerate() {
        let proj = project(vol, w, h, z, theta, held.z_offset)?;
        let (p, q) = (fft3(&crop(&proj), [side, side, 1]), fft3(&crop(&held.views[k * w * h..(k + 1) * w * h]), [side, side, 1]));
        let (mut sums, mut wide) = ([[0f64; 3]; HELD_BANDS.len()], [0f64; 3]);
        for i in 0..side * side {
            let r = f(i % side).hypot(f(i / side));
            let terms = [p[i].0 * q[i].0 + p[i].1 * q[i].1, p[i].0 * p[i].0 + p[i].1 * p[i].1, q[i].0 * q[i].0 + q[i].1 * q[i].1];
            if let Some(b) = HELD_BANDS.iter().position(|&(lo, hi)| (lo..hi).contains(&r)) {
                (0..3).for_each(|k| sums[b][k] += terms[k]);
            }
            if (HELD_WIDE.0..HELD_WIDE.1).contains(&r) {
                (0..3).for_each(|k| wide[k] += terms[k]);
            }
        }
        out.sums.push(sums);
        out.wide.push(wide);
    }
    Ok(out)
}

/// Even/odd cross comparison: the result made from each half of the frames
/// is scored against the same views of the *other* half, whose noise it
/// never saw, and the two scores are pooled. With views left out of both
/// results this is the held-out-tilt score free of any shared noise; with
/// views that were used (measured views) it says how much of the measured
/// signal a result kept: networks lose some (0.85 against 0.95 for plain
/// WBP on EMPIAR-10164), and a trust report should show both numbers.
pub fn score_halves(vols: [&[f32]; 2], dims: [usize; 3], held: [&HeldViews; 2]) -> anyhow::Result<TiltScore> {
    Ok(score_views(vols[0], dims, held[1])?.add(&score_views(vols[1], dims, held[0])?))
}

/// Held-out projection score of an alignment (and CTF): views spread over
/// the series are each left out, the rest reconstructed (phase-flipped WBP,
/// quick) and projected along it, and the projection compared with the
/// measured view by FRC. Comparable between alignments of the same series;
/// with the same views held out (`HeldOut::views`), pairwise (`better`).
#[derive(Clone, Debug)]
pub struct HeldOut {
    /// Mean resolution where the FRC falls below 0.143, Å.
    pub resolution_a: f64,
    /// Mean FRC between 100 and 20 Å: the steadier number to rank by.
    pub frc: f64,
    /// The views held out (file indices) and each one's FRC 100–20 Å.
    pub views: Vec<usize>,
    pub per_view: Vec<f64>,
}

impl HeldOut {
    /// How much `self` beats `base` (mean paired FRC difference) and the
    /// standard error of that, over the views both held out.
    pub fn better(&self, base: &HeldOut) -> (f64, f64) {
        let d: Vec<f64> = self.views.iter().zip(&self.per_view).filter_map(|(v, f)| base.views.iter().position(|b| b == v).map(|j| f - base.per_view[j])).collect();
        let n = d.len().max(1) as f64;
        let mean = d.iter().sum::<f64>() / n;
        let var = d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
        (mean, (var / n).sqrt())
    }
}

/// Views (file indices) to hold out: `count` spread over the tilt range of
/// the views kept, leaving out `avoid`.
pub fn spread_views(a: &super::Alignment, count: usize, avoid: &[usize]) -> Vec<usize> {
    let mut order: Vec<&super::View> = a.views.iter().filter(|v| !v.excluded && !avoid.contains(&v.file_index)).collect();
    order.sort_by(|x, y| x.refined().total_cmp(&y.refined()));
    let mut picks: Vec<usize> = (0..count).map(|i| order[((order.len() - 1) as f64 * (0.1 + 0.8 * i as f64 / (count - 1).max(1) as f64)).round() as usize].file_index).collect();
    picks.dedup();
    picks
}

pub fn held_out(
    img: &std::sync::Arc<crate::image::OpenImage>,
    a: &super::Alignment,
    ctf: Option<super::output::FlipWith>,
    bin: usize,
    thickness: usize,
    z_offset: f64,
) -> anyhow::Result<HeldOut> {
    held_out_views(img, a, ctf, bin, thickness, z_offset, &spread_views(a, 6, &[]))
}

pub fn held_out_views(
    img: &std::sync::Arc<crate::image::OpenImage>,
    a: &super::Alignment,
    ctf: Option<super::output::FlipWith>,
    bin: usize,
    thickness: usize,
    z_offset: f64,
    views: &[usize],
) -> anyhow::Result<HeldOut> {
    use super::{output, pipeline, recon};
    let pixel = ctf.map(|c| c.2).unwrap_or_else(|| crate::align::pixel_a(img.info()));
    let (mut all, w, h, _) = output::aligned(img, a, bin, 0, 0, &|_, _| {})?;
    if let Some(c) = ctf {
        output::flip_views(&mut all, w, h, a, bin, c, 0.0);
    }
    let kept: Vec<usize> = (0..a.views.len()).filter(|&i| !a.views[i].excluded).collect();
    let params = recon::Params { thickness, z_offset, ..Default::default() };
    let (mut res, mut per_view, mut used) = (0.0, vec![], vec![]);
    for &file in views {
        super::check_cancel()?;
        let Some(k) = a.views.iter().position(|v| v.file_index == file && !v.excluded) else { continue };
        let j = kept.iter().position(|&i| i == k).unwrap();
        let mut rest = a.clone();
        rest.views[k].excluded = true;
        let others: Vec<f32> = (0..kept.len()).filter(|&i| i != j).flat_map(|i| all[i * w * h..(i + 1) * w * h].iter().copied()).collect();
        let angles: Vec<f64> = rest.views.iter().filter(|v| !v.excluded).map(|v| v.refined()).collect();
        // Already flipped: the build itself does not flip again.
        let how = pipeline::Build { alignment: &rest, bin, params: &params, ctf: None, ctf_3d: false };
        let vol = pipeline::volume(&how, others, w, h, &angles)?;
        let proj = project(&vol, w, h, thickness, a.views[k].refined(), z_offset)?;
        let curve = frc(&proj, &all[j * w * h..(j + 1) * w * h], w, h, pixel * bin as f64);
        res += 1.0 / crossing(&curve, 0.143).max(curve[0].0);
        per_view.push(mean_between(&curve, 1.0 / 100.0, 1.0 / 20.0));
        used.push(file);
    }
    let n = used.len().max(1) as f64;
    Ok(HeldOut { resolution_a: res / n, frc: per_view.iter().sum::<f64>() / n, views: used, per_view })
}
