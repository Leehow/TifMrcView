//! Objective quality measures for cryo-ET alignment and reconstruction:
//! - 3D Fourier shell correlation (FSC) of independent half tomograms.
//! - 2D Fourier ring correlation (FRC) and thick-slab coherent-wedge FRC
//!   (`coherent_frc`) for held-out tilt projections.
//! - Zero-volume exact 1D-operator leave-one-out WBP reprojection
//!   (`LooProjector`), using the exact integral identity
//!     (P_k B_i g_i)(u) = (1/|cos θ_k|) ∫ g_i(u cos θ_i/cos θ_k + ζ sin(θ_i−θ_k)/cos θ_k) dζ
//!   evaluated in O(1) per view-pixel via 1D prefix sums (independent of slab thickness).

use anyhow::{bail, Result};
use rayon::prelude::*;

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
    (1..=shells)
        .map(|s| (s as f64 / (2.0 * shells as f64) / pixel_a, num[s] / (da[s] * db[s]).sqrt().max(1e-30)))
        .collect()
}

/// The frequency (1/Å) where the curve first drops below `threshold`, or `None` if
/// the curve never crosses `threshold` (avoiding misreporting Nyquist as a valid crossing).
pub fn crossing_opt(curve: &[(f64, f64)], threshold: f64) -> Option<f64> {
    if curve.is_empty() {
        return None;
    }
    if curve[0].1 < threshold {
        return Some(curve[0].0);
    }
    for w in curve.windows(2) {
        if w[1].1 < threshold {
            let t = (w[0].1 - threshold) / (w[0].1 - w[1].1).max(1e-12);
            return Some(w[0].0 + t * (w[1].0 - w[0].0));
        }
    }
    None
}

/// The frequency (1/Å) where the curve first drops below `threshold`.
pub fn crossing(curve: &[(f64, f64)], threshold: f64) -> f64 {
    crossing_opt(curve, threshold).unwrap_or_else(|| curve.last().map_or(0.0, |c| c.0))
}

/// Mean FSC/FRC between two frequencies (1/Å): a steadier single number than a crossing.
pub fn mean_between(curve: &[(f64, f64)], lo: f64, hi: f64) -> f64 {
    let v: Vec<f64> = curve.iter().filter(|c| c.0 >= lo && c.0 <= hi).map(|c| c.1).collect();
    if v.is_empty() {
        return 0.0;
    }
    v.iter().sum::<f64>() / v.len() as f64
}

/// Nyquist-clamped scoring frequency band (1/Å) for a given binned pixel size.
pub fn score_band(pixel_a: f64) -> (f64, f64) {
    let nyq = 0.5 / pixel_a.max(1e-6);
    let hi = (1.0f64 / 20.0).min(0.85 * nyq);
    let lo = (1.0f64 / 100.0).min(0.25 * hi);
    (lo, hi.max(lo * 1.25))
}

/// Complex 3D FFT of a real volume [z][y][x] (power-of-two sides).
fn fft3(v: &[f32], [nx, ny, nz]: [usize; 3]) -> Vec<(f64, f64)> {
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
    coherent_frc(a, b, w, h, pixel_a, 0.0, 0.0, 0.0)
}

/// Coherent-wedge 2D FRC of two aligned views (tilt axis vertical = Y).
///
/// Weights each 2D frequency bin `(k_u, k_v)` by `max(sinc(π k_u T sin Δθ / cos θ), 0)²`
/// so thick-slab parallax decoherence along `k_u` does not dilute coherent alignment
/// signal along `k_v` and inside the Crowther wedge. Reduces identically to standard
/// isotropic FRC when `thickness_px == 0` or `step_deg == 0`.
pub fn coherent_frc(
    a: &[f32],
    b: &[f32],
    w: usize,
    h: usize,
    pixel_a: f64,
    theta_deg: f64,
    step_deg: f64,
    thickness_px: f64,
) -> Vec<(f64, f64)> {
    let pow = |n: usize| 1usize << n.ilog2();
    let (nx, ny) = (pow(w), pow(h));
    let crop = |v: &[f32]| -> Vec<f32> {
        let (x0, y0) = ((w - nx) / 2, (h - ny) / 2);
        let mut out = Vec::with_capacity(nx * ny);
        for y in 0..ny {
            let at = (y0 + y) * w + x0;
            out.extend_from_slice(&v[at..at + nx]);
        }
        let mean = out.iter().map(|&x| x as f64).sum::<f64>() / out.len() as f64;
        // Soft edge cosine taper (outer 1/16) suppresses wrap-around boundary streaks.
        let edge_x = (nx / 16).max(2);
        let edge_y = (ny / 16).max(2);
        let tx: Vec<f32> = (0..nx)
            .map(|i| {
                let d = i.min(nx - 1 - i);
                if d >= edge_x {
                    1.0
                } else {
                    (0.5 - 0.5 * (std::f64::consts::PI * (d as f64 + 0.5) / edge_x as f64).cos()) as f32
                }
            })
            .collect();
        let ty: Vec<f32> = (0..ny)
            .map(|i| {
                let d = i.min(ny - 1 - i);
                if d >= edge_y {
                    1.0
                } else {
                    (0.5 - 0.5 * (std::f64::consts::PI * (d as f64 + 0.5) / edge_y as f64).cos()) as f32
                }
            })
            .collect();
        for y in 0..ny {
            let wy = ty[y];
            let row = &mut out[y * nx..(y + 1) * nx];
            for x in 0..nx {
                row[x] = (row[x] - mean as f32) * tx[x] * wy;
            }
        }
        out
    };
    let (fa, fb) = (fft3(&crop(a), [nx, ny, 1]), fft3(&crop(b), [nx, ny, 1]));
    let shells = nx.min(ny) / 2;
    let (mut num, mut da, mut db) = (vec![0f64; shells + 1], vec![0f64; shells + 1], vec![0f64; shells + 1]);
    let f = |i: usize, n: usize| crate::motion::sum::freq(i, n) / n as f64;
    let parallax = if thickness_px > 0.0 && step_deg.abs() > 1e-6 {
        thickness_px * step_deg.to_radians().sin().abs() / theta_deg.to_radians().cos().abs().max(0.2)
    } else {
        0.0
    };
    for y in 0..ny {
        let fy = f(y, ny);
        for x in 0..nx {
            let fx = f(x, nx);
            let r = fx.hypot(fy);
            let s = (r * 2.0 * shells as f64).round() as usize;
            if s == 0 || s > shells {
                continue;
            }
            let wt = if parallax > 1e-6 {
                let arg = std::f64::consts::PI * fx * parallax;
                let c = if arg.abs() < 1e-6 { 1.0 } else { (arg.sin() / arg).max(0.0) };
                if c < 0.2 {
                    continue;
                }
                c * c
            } else {
                1.0
            };
            let i = y * nx + x;
            let (p, q) = (fa[i], fb[i]);
            num[s] += wt * (p.0 * q.0 + p.1 * q.1);
            da[s] += wt * (p.0 * p.0 + p.1 * p.1);
            db[s] += wt * (q.0 * q.0 + q.1 * q.1);
        }
    }
    (1..=shells)
        .map(|s| (s as f64 / (2.0 * shells as f64) / pixel_a, num[s] / (da[s] * db[s]).sqrt().max(1e-30)))
        .collect()
}

/// Projects a volume [z][y][x] (thickness z, width w, height h) along a
/// view tilted by θ: one image [y][x], with `recon`'s forward projector.
pub fn project(vol: &[f32], w: usize, h: usize, z: usize, theta: f64, z_offset: f64) -> Result<Vec<f32>> {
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
        anyhow::bail!("留出的视图与体积尺寸不一致");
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

/// Zero-volume exact 1D-operator leave-one-out WBP reprojector.
///
/// Precomputes ramp-filtered rows and their 1D cumulative prefix sums once across
/// the aligned stack (`O(N h w log w)`), then evaluates `(P_k B_{-k} g_{-k})` for
/// any target view `k` in `O(N_src w h)` (strictly independent of slab thickness).
pub struct LooProjector {
    pub w: usize,
    pub h: usize,
    pub angles: Vec<f64>,
    filtered: Vec<f32>,
    prefix: Vec<f64>,
}

#[inline]
fn prefix_eval(pref: &[f64], row: &[f32], w: usize, t: f64) -> f64 {
    let u = t + 0.5;
    if u <= 0.0 {
        return 0.0;
    }
    if u >= w as f64 {
        return pref[w];
    }
    let idx = u.floor() as usize;
    let frac = u - idx as f64;
    pref[idx] + frac * row[idx] as f64
}

#[inline]
fn lerp_1d(row: &[f32], x: f64) -> f64 {
    let i = x.floor();
    if i < -1.0 || i >= row.len() as f64 {
        return 0.0;
    }
    let f = x - i;
    let at = |k: f64| if k >= 0.0 && k < row.len() as f64 { row[k as usize] as f64 } else { 0.0 };
    at(i) * (1.0 - f) + at(i + 1.0) * f
}

/// Angular interval weights matching `recon::Geometry::new` over a subset of angles.
fn angular_weights(angles: &[f64], indices: &[usize]) -> Vec<f64> {
    let m = indices.len();
    if m == 0 {
        return vec![];
    }
    if m == 1 {
        return vec![1.0];
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| angles[indices[a]].total_cmp(&angles[indices[b]]));
    let mut w = vec![0.0; m];
    for (k, &pos) in order.iter().enumerate() {
        let ai = angles[indices[pos]];
        let lo = if k > 0 { angles[indices[order[k - 1]]] } else { 2.0 * ai - angles[indices[order[k + 1]]] };
        let hi = if k + 1 < m { angles[indices[order[k + 1]]] } else { 2.0 * ai - angles[indices[order[k - 1]]] };
        w[pos] = (hi - lo) / 2.0;
    }
    let mean = w.iter().sum::<f64>() / m as f64;
    if mean > 1e-12 {
        for v in &mut w {
            *v = (*v / mean).clamp(0.25, 4.0);
        }
    } else {
        w.fill(1.0);
    }
    w
}

impl LooProjector {
    /// Prepares ramp-filtered rows and 1D prefix sums from an aligned stack `[view][y][x]`.
    pub fn new(stack: &[f32], w: usize, h: usize, angles: &[f64]) -> Result<Self> {
        let nv = angles.len();
        if nv < 3 || stack.len() != nv * w * h {
            bail!("LOO 投影输入叠层尺寸或倾角数无效");
        }
        let plane = w * h;
        let mut centered = stack.to_vec();
        centered.par_chunks_mut(plane).for_each(|p| {
            let mean = (p.iter().map(|&v| v as f64).sum::<f64>() / plane as f64) as f32;
            for v in p {
                *v -= mean;
            }
        });
        let filtered = super::recon::filtered(&centered, w, super::recon::Filter::Ramp);
        let p_stride = w + 1;
        let mut prefix = vec![0.0f64; nv * h * p_stride];
        prefix
            .par_chunks_mut(p_stride)
            .zip(filtered.par_chunks(w))
            .for_each(|(pref, row)| {
                let mut acc = 0.0f64;
                pref[0] = 0.0;
                for x in 0..w {
                    acc += row[x] as f64;
                    pref[x + 1] = acc;
                }
            });
        Ok(Self { w, h, angles: angles.to_vec(), filtered, prefix })
    }

    /// Evaluates the exact 1D-operator LOO WBP projection along `angles[target_idx]`
    /// leaving out `target_idx`.
    /// - `thickness`: slab thickness in output pixels.
    /// - `z_offset`: slab centre offset in output pixels.
    /// - `local_k`: if `Some(k)`, uses the `k` nearest views in angle weighted by `cos²(Δθ)`
    ///   (suppresses distant missing-wedge contamination for local projection matching);
    ///   if `None`, uses all other views matching full 3D WBP.
    pub fn project_loo(
        &self,
        target_idx: usize,
        thickness: f64,
        z_offset: f64,
        local_k: Option<usize>,
    ) -> Vec<f32> {
        let (w, h) = (self.w, self.h);
        let nv = self.angles.len();
        let tk = self.angles[target_idx];
        let (sk, ck) = tk.to_radians().sin_cos();
        let inv_ck = 1.0 / ck.abs().max(1e-6);

        let mut sources: Vec<usize> = (0..nv).filter(|&i| i != target_idx).collect();
        if let Some(k) = local_k {
            sources.sort_by(|&a, &b| {
                (self.angles[a] - tk)
                    .abs()
                    .total_cmp(&(self.angles[b] - tk).abs())
            });
            sources.truncate(k.max(2).min(sources.len()));
        }
        let mut weights = angular_weights(&self.angles, &sources);
        if local_k.is_some() {
            for (wt, &i) in weights.iter_mut().zip(&sources) {
                let c = (self.angles[i] - tk).to_radians().cos();
                *wt *= c * c;
            }
        }
        let w_sum = weights.iter().sum::<f64>().max(1e-12);
        let src_info: Vec<(usize, f64, f64, f64)> = sources
            .iter()
            .zip(&weights)
            .map(|(&i, &wt)| {
                let ti = self.angles[i];
                let r_ki = ti.to_radians().cos() / ck;
                let delta_ki = (ti - tk).to_radians().sin() / ck;
                let scale = (wt / w_sum) * inv_ck;
                (i, r_ki, delta_ki, scale)
            })
            .collect();

        let half = (w - 1) as f64 / 2.0;
        let half_box = w as f64 * 0.5;
        let z_min = -0.5 * thickness + z_offset;
        let z_max = 0.5 * thickness + z_offset;
        // Precompute ray depth bounds [z0, z1] inside the reconstructed slab box per column u.
        let ray_bounds: Vec<(f64, f64)> = (0..w)
            .map(|j| {
                let u = j as f64 - half;
                if sk.abs() > 1e-9 {
                    let a = (u - half_box * ck) / sk;
                    let b = (u + half_box * ck) / sk;
                    let lo = a.min(b).max(z_min);
                    let hi = a.max(b).min(z_max);
                    (lo, hi)
                } else if u.abs() <= half_box {
                    (z_min, z_max)
                } else {
                    (0.0, 0.0)
                }
            })
            .collect();

        let p_stride = w + 1;
        let mut out = vec![0.0f32; w * h];
        out.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
            for j in 0..w {
                let (z0, z1) = ray_bounds[j];
                if z1 <= z0 {
                    continue;
                }
                let u = j as f64 - half;
                let mut acc = 0.0f64;
                for &(i, r_ki, delta_ki, scale) in &src_info {
                    let f_off = (i * h + y) * w;
                    let p_off = (i * h + y) * p_stride;
                    let row_f = &self.filtered[f_off..f_off + w];
                    let row_p = &self.prefix[p_off..p_off + p_stride];
                    let d0 = half + r_ki * u + delta_ki * z0;
                    let d1 = half + r_ki * u + delta_ki * z1;
                    let integral = if (d1 - d0).abs() > 1e-4 {
                        (prefix_eval(row_p, row_f, w, d1) - prefix_eval(row_p, row_f, w, d0)) / delta_ki
                    } else {
                        (z1 - z0) * lerp_1d(row_f, 0.5 * (d0 + d1))
                    };
                    acc += scale * integral;
                }
                row_out[j] = acc as f32;
            }
        });
        out
    }
}

/// Held-out projection score of an alignment (and CTF): views spread over
/// the series are each left out, the rest reprojected via the exact 1D-operator
/// LOO WBP (`LooProjector`), and compared with the measured view by coherent-wedge
/// FRC over the Nyquist-clamped scoring band.
#[derive(Clone, Debug)]
pub struct HeldOut {
    /// Mean resolution where the FRC falls below 0.143, Å.
    pub resolution_a: f64,
    /// Mean coherent-wedge FRC across the scoring band (100–20 Å, Nyquist-clamped).
    pub frc: f64,
    /// The views held out (file indices) and each one's mean band FRC.
    pub views: Vec<usize>,
    pub per_view: Vec<f64>,
}

impl HeldOut {
    /// How much `self` beats `base` (mean paired FRC difference) and the
    /// standard error of that, over the views both held out.
    /// Returns `f64::INFINITY` standard error when fewer than 2 common views exist.
    pub fn better(&self, base: &HeldOut) -> (f64, f64) {
        let d: Vec<f64> = self
            .views
            .iter()
            .zip(&self.per_view)
            .filter_map(|(v, f)| base.views.iter().position(|b| b == v).map(|j| f - base.per_view[j]))
            .collect();
        if d.is_empty() {
            return (0.0, f64::INFINITY);
        }
        let n = d.len() as f64;
        let mean = d.iter().sum::<f64>() / n;
        if d.len() < 2 {
            return (mean, f64::INFINITY);
        }
        let var = d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
        (mean, (var / n).sqrt())
    }
}

/// Views (file indices) to hold out: `count` spread over the tilt range of
/// the views kept, leaving out `avoid`. Safe when no eligible views remain.
pub fn spread_views(a: &super::Alignment, count: usize, avoid: &[usize]) -> Vec<usize> {
    let mut order: Vec<&super::View> = a
        .views
        .iter()
        .filter(|v| !v.excluded && !avoid.contains(&v.file_index))
        .collect();
    if order.is_empty() || count == 0 {
        return Vec::new();
    }
    order.sort_by(|x, y| x.refined().total_cmp(&y.refined()));
    let n = order.len();
    let k = count.min(n);
    let mut picks: Vec<usize> = (0..k)
        .map(|i| {
            let f = if k == 1 { 0.5 } else { 0.1 + 0.8 * i as f64 / (k - 1) as f64 };
            order[((n - 1) as f64 * f).round() as usize].file_index
        })
        .collect();
    picks.dedup();
    picks
}

/// Typical angular spacing (°) around view `j` in sorted tilt order.
fn local_step_deg(angles: &[f64], j: usize) -> f64 {
    let mut diffs: Vec<f64> = angles
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != j)
        .map(|(_, &a)| (a - angles[j]).abs())
        .collect();
    diffs.sort_by(f64::total_cmp);
    match (diffs.first(), diffs.get(1)) {
        (Some(&a), Some(&b)) => 0.5 * (a + b),
        (Some(&a), None) => a,
        _ => 3.0,
    }
}

pub fn held_out(
    img: &std::sync::Arc<crate::image::OpenImage>,
    a: &super::Alignment,
    ctf: Option<super::output::FlipWith>,
    bin: usize,
    thickness: usize,
    z_offset: f64,
) -> Result<HeldOut> {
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
) -> Result<HeldOut> {
    use super::output;
    if views.is_empty() {
        return Ok(HeldOut { resolution_a: 0.0, frc: 0.0, views: vec![], per_view: vec![] });
    }
    let pixel = ctf.map(|c| c.2).unwrap_or_else(|| crate::align::pixel_a(img.info()));
    let pxb = pixel * bin as f64;
    let (mut all, w, h, angles) = output::aligned(img, a, bin, 0, 0, &|_, _| {})?;
    if let Some(c) = ctf {
        output::flip_views(&mut all, w, h, a, bin, c, 0.0);
    }
    let kept: Vec<usize> = (0..a.views.len()).filter(|&i| !a.views[i].excluded).collect();
    let proj_op = LooProjector::new(&all, w, h, &angles)?;
    let (lo, hi) = score_band(pxb);
    let (mut res, mut per_view, mut used) = (0.0, vec![], vec![]);
    for &file in views {
        super::check_cancel()?;
        let Some(k) = a.views.iter().position(|v| v.file_index == file && !v.excluded) else {
            continue;
        };
        let j = kept.iter().position(|&i| i == k).unwrap();
        let proj = proj_op.project_loo(j, thickness as f64, z_offset, None);
        let step = local_step_deg(&angles, j);
        let curve = coherent_frc(
            &proj,
            &all[j * w * h..(j + 1) * w * h],
            w,
            h,
            pxb,
            angles[j],
            step,
            thickness as f64,
        );
        let f0 = curve.first().map_or(1e-6, |c| c.0);
        res += 1.0 / crossing(&curve, 0.143).max(f0);
        per_view.push(mean_between(&curve, lo, hi));
        used.push(file);
    }
    let n = used.len().max(1) as f64;
    Ok(HeldOut { resolution_a: res / n, frc: per_view.iter().sum::<f64>() / n, views: used, per_view })
}

/// Evaluates every included view's own self-LOO coherent-wedge FRC in a single
/// fast 1D-operator pass. Returns `(file_index, refined_angle, loo_frc)` for
/// every kept view — N× higher SNR for catching dark/damaged/misaligned views
/// than measuring their O(1/N) perturbation on other views.
pub fn per_view_loo_scores(
    img: &std::sync::Arc<crate::image::OpenImage>,
    a: &super::Alignment,
    ctf: Option<super::output::FlipWith>,
    bin: usize,
    thickness: usize,
    z_offset: f64,
) -> Result<Vec<(usize, f64, f64)>> {
    use super::output;
    let pixel = ctf.map(|c| c.2).unwrap_or_else(|| crate::align::pixel_a(img.info()));
    let pxb = pixel * bin as f64;
    let (mut all, w, h, angles) = output::aligned(img, a, bin, 0, 0, &|_, _| {})?;
    if let Some(c) = ctf {
        output::flip_views(&mut all, w, h, a, bin, c, 0.0);
    }
    let kept: Vec<usize> = (0..a.views.len()).filter(|&i| !a.views[i].excluded).collect();
    if kept.len() < 4 {
        return Ok(vec![]);
    }
    let proj_op = LooProjector::new(&all, w, h, &angles)?;
    let (lo, hi) = score_band(pxb);
    let mut scores = Vec::with_capacity(kept.len());
    for (j, &k) in kept.iter().enumerate() {
        super::check_cancel()?;
        let proj = proj_op.project_loo(j, thickness as f64, z_offset, None);
        let step = local_step_deg(&angles, j);
        let curve = coherent_frc(
            &proj,
            &all[j * w * h..(j + 1) * w * h],
            w,
            h,
            pxb,
            angles[j],
            step,
            thickness as f64,
        );
        scores.push((a.views[k].file_index, angles[j], mean_between(&curve, lo, hi)));
    }
    Ok(scores)
}
