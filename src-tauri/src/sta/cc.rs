//! Constrained cross-correlation of subtomograms (Förster et al., PNAS
//! 102, 2005; the scoring Dynamo, PEET and PyTom also use).
//!
//! A subtomogram holds only the Fourier components its tilt series
//! measured (mask W, `wedge`). To compare it with a reference turned by R,
//! the reference is given the same gap, and both are limited to a band B
//! of frequencies (below the current resolution limit, above the slow
//! gradients of ice thickness):
//!
//!   CC(R, t) = Σ_x x(u + t)·p_R(u) / (‖x‖·‖p_R‖),
//!   X = B·W·FT(particle), P_R = B·W·FT(mask · rotate(reference, R)),
//!
//! computed on the band's frequencies only (`Engine`): the turned
//! reference is read from the reference's transform, and the correlation
//! is summed directly for the few shifts wanted. The best (R, t) is the
//! pose; the peak is refined to a fraction of a voxel with a parabola
//! through its neighbours.

use rayon::prelude::*;

use super::{check_cancel, Pose};
use crate::spa::fourier::{freq, ft3, index};
use crate::spa::geom::{mul, transpose, Mat};
use anyhow::Result;

/// 1 where a tilt series from `lo` to `hi` degrees measured the Fourier
/// component, 0 in the missing wedge (cube of side n, unshifted indices).
/// A view at tilt θ measures the plane through the tilt axis (Y) that
/// contains the direction (cos θ, 0, sin θ); views between the first and
/// the last tilt are close enough together to count as a filled range.
pub fn wedge(n: usize, lo: f64, hi: f64) -> Vec<f32> {
    let (lo, hi) = (lo.min(hi) - 1e-6, lo.max(hi) + 1e-6);
    let mut out = vec![0f32; n * n * n];
    out.par_chunks_mut(n * n).enumerate().for_each(|(z, plane)| {
        let kz = freq(z, n) as f64;
        for (i, m) in plane.iter_mut().enumerate() {
            let kx = freq(i % n, n) as f64;
            let (mut a, mut b) = (kx, kz);
            if a < 0.0 || (a == 0.0 && b < 0.0) {
                (a, b) = (-a, -b);
            }
            let angle = if a == 0.0 && b == 0.0 { 0.0 } else { b.atan2(a).to_degrees() };
            *m = if (lo..=hi).contains(&angle) { 1.0 } else { 0.0 };
        }
    });
    out
}

/// out(p) = vol(M·(p − c) + c + t), trilinear, zero outside the cube.
pub fn transform(vol: &[f32], n: usize, m: &Mat, t: [f64; 3]) -> Vec<f32> {
    let c = (n / 2) as f64;
    let mut out = vec![0f32; n * n * n];
    let at = |x: isize, y: isize, z: isize| -> f32 {
        let n = n as isize;
        if x < 0 || y < 0 || z < 0 || x >= n || y >= n || z >= n {
            0.0
        } else {
            vol[((z * n + y) * n + x) as usize]
        }
    };
    out.par_chunks_mut(n * n).enumerate().for_each(|(z, plane)| {
        let pz = z as f64 - c;
        for y in 0..n {
            let py = y as f64 - c;
            for x in 0..n {
                let px = x as f64 - c;
                let q = [
                    m[0][0] * px + m[0][1] * py + m[0][2] * pz + c + t[0],
                    m[1][0] * px + m[1][1] * py + m[1][2] * pz + c + t[1],
                    m[2][0] * px + m[2][1] * py + m[2][2] * pz + c + t[2],
                ];
                let f = [q[0].floor(), q[1].floor(), q[2].floor()];
                let (x0, y0, z0) = (f[0] as isize, f[1] as isize, f[2] as isize);
                let (dx, dy, dz) = ((q[0] - f[0]) as f32, (q[1] - f[1]) as f32, (q[2] - f[2]) as f32);
                let mut v = 0.0;
                for (k, wz) in [(0, 1.0 - dz), (1, dz)] {
                    for (j, wy) in [(0, 1.0 - dy), (1, dy)] {
                        for (i, wx) in [(0, 1.0 - dx), (1, dx)] {
                            let w = wx * wy * wz;
                            if w != 0.0 {
                                v += w * at(x0 + i, y0 + j, z0 + k);
                            }
                        }
                    }
                }
                plane[y * n + x] = v;
            }
        }
    });
    out
}

/// The volume turned by R about its centre: a point q of it moves to R·q.
pub fn rotate(vol: &[f32], n: usize, r: &Mat) -> Vec<f32> {
    transform(vol, n, &transpose(r), [0.0; 3])
}

/// A ball of the given radius (voxels) with a raised-cosine edge.
pub fn ball(n: usize, radius: f64, edge: f64) -> Vec<f32> {
    let c = (n / 2) as f64;
    let mut out = vec![0f32; n * n * n];
    out.par_chunks_mut(n * n).enumerate().for_each(|(z, plane)| {
        for (i, m) in plane.iter_mut().enumerate() {
            let (x, y) = ((i % n) as f64 - c, (i / n) as f64 - c);
            let d = (x * x + y * y + (z as f64 - c).powi(2)).sqrt();
            *m = if d <= radius {
                1.0
            } else if d >= radius + edge {
                0.0
            } else {
                (0.5 + 0.5 * (std::f64::consts::PI * (d - radius) / edge).cos()) as f32
            };
        }
    });
    out
}

/// The frequencies of the band, half of them: a real volume's transform
/// at −k is the conjugate of that at k, so every sum over the band is
/// twice the real part of the sum over a half (the origin counts half).
/// Points are in rows along kx.
pub(super) struct Band {
    /// (kx, ky, kz).
    pub(super) k: Vec<[i16; 3]>,
    /// Index in an n³ transform.
    at: Vec<u32>,
    /// Band weight, halved at the origin.
    pub(super) weight: Vec<f32>,
    /// (ky, kz, first point, one past the last).
    pub(super) rows: Vec<(i16, i16, u32, u32)>,
    /// Largest |k| per axis.
    pub(super) reach: i32,
}

/// A particle ready for scoring: B·W·FT(particle) on the band, which
/// frequencies its wedge measured, and Σ|·|².
pub struct Prepared {
    pub(super) re: Vec<f32>,
    pub(super) im: Vec<f32>,
    pub(super) open: Vec<bool>,
    pub(super) norm: f64,
}

/// A reference ready to be turned: the transform of the masked reference
/// in a box twice the size, so it is sampled at half steps of frequency.
pub struct Reference {
    pub(super) re: Vec<f32>,
    pub(super) im: Vec<f32>,
}

/// A turned reference ready for scoring: B·FT(rotate(mask · reference, R))
/// on the band.
pub struct Turned {
    re: Vec<f32>,
    im: Vec<f32>,
}

/// Scoring works on the band alone. A rotation of the reference is a
/// rotation of its transform, so a turned reference is read from the
/// reference's (finely sampled) transform at the turned band points,
/// without a transform per orientation; the shifts wanted are few, so the
/// correlation is summed for them directly, axis by axis, instead of with
/// an inverse transform of the whole cube.
pub struct Engine {
    pub n: usize,
    pub(super) band: Band,
    mask: Vec<f32>,
    /// Precomputed e^{2πi·k·t/n} for k in −reach..=reach and t in −max_s..=max_s,
    /// avoiding repeated per-call allocations and trig calls inside `score`.
    wave: Vec<(f32, f32)>,
    wave_max_s: i32,
}

/// The largest value of a cube of shifts (side 2·s + 1, shift 0 at the middle,
/// as `Engine::shifts` makes it) and where it is, (x, y, z), read between the
/// voxels with a parabola through the peak and its two neighbours along each axis.
pub(super) fn peak(cube: &[f32], s: i32) -> (f32, [f64; 3]) {
    let side = (2 * s + 1) as usize;
    let at = |x: i32, y: i32, z: i32| cube[(((z + s) as usize * side) + (y + s) as usize) * side + (x + s) as usize];
    let mut best = (f32::MIN, [0i32; 3]);
    for z in -s..=s {
        for y in -s..=s {
            for x in -s..=s {
                let v = at(x, y, z);
                if v > best.0 {
                    best = (v, [x, y, z]);
                }
            }
        }
    }
    let [x, y, z] = best.1;
    let sub = |lo: f32, hi: f32| -> f64 {
        let d = lo - 2.0 * best.0 + hi;
        if d < 0.0 { (0.5 * (lo - hi) / d).clamp(-0.5, 0.5) as f64 } else { 0.0 }
    };
    let inside = |v: i32| v > -s && v < s;
    let mut t = [x as f64, y as f64, z as f64];
    if inside(x) {
        t[0] += sub(at(x - 1, y, z), at(x + 1, y, z));
    }
    if inside(y) {
        t[1] += sub(at(x, y - 1, z), at(x, y + 1, z));
    }
    if inside(z) {
        t[2] += sub(at(x, y, z - 1), at(x, y, z + 1));
    }
    (best.0, t)
}

pub(super) fn band_weight(k: f64, low_pass: f64, high_pass: f64) -> f32 {
    if k < high_pass || k >= low_pass + 2.0 {
        0.0
    } else if k <= low_pass {
        1.0
    } else {
        (0.5 + 0.5 * (std::f64::consts::PI * (k - low_pass) / 2.0).cos()) as f32
    }
}

impl Engine {
    /// `low_pass` and `high_pass` are radii in Fourier voxels (the band
    /// kept lies between them; the low-pass edge rolls off over two
    /// voxels); `radius` is that of the ball the reference is masked with.
    pub fn new(n: usize, low_pass: f64, high_pass: f64, radius: f64) -> Engine {
        assert!(n.is_power_of_two() && n >= 8);
        let reach = ((low_pass + 2.0).ceil() as i32).min(n as i32 / 2 - 1);
        let mut band = Band { k: vec![], at: vec![], weight: vec![], rows: vec![], reach };
        for kz in 0..=reach {
            for ky in -reach..=reach {
                if kz == 0 && ky < 0 {
                    continue;
                }
                let first = band.k.len() as u32;
                for kx in -reach..=reach {
                    if kz == 0 && ky == 0 && kx < 0 {
                        continue;
                    }
                    let w = band_weight(((kx * kx + ky * ky + kz * kz) as f64).sqrt(), low_pass, high_pass);
                    if w == 0.0 {
                        continue;
                    }
                    band.k.push([kx as i16, ky as i16, kz as i16]);
                    band.at.push(((index(kz, n) * n + index(ky, n)) * n + index(kx, n)) as u32);
                    band.weight.push(if (kx, ky, kz) == (0, 0, 0) { 0.5 * w } else { w });
                }
                if band.k.len() as u32 > first {
                    band.rows.push((ky as i16, kz as i16, first, band.k.len() as u32));
                }
            }
        }
        let max_s = (n / 2 - 1) as i32;
        let full_side = (2 * max_s + 1) as usize;
        let wide = (2 * reach + 1) as usize;
        let mut wave = vec![(0f32, 0f32); wide * full_side];
        for k in -reach..=reach {
            for t in -max_s..=max_s {
                let a = 2.0 * std::f64::consts::PI * (k * t).rem_euclid(n as i32) as f64 / n as f64;
                wave[(k + reach) as usize * full_side + (t + max_s) as usize] = (a.cos() as f32, a.sin() as f32);
            }
        }
        Engine { n, band, mask: ball(n, radius, 3.0), wave, wave_max_s: max_s }
    }

    pub fn prepare(&self, particle: &[f32], wedge: &[f32]) -> Prepared {
        let (fr, fi) = ft3(self.n, particle);
        let m = self.band.k.len();
        let (mut re, mut im, mut open) = (Vec::with_capacity(m), Vec::with_capacity(m), Vec::with_capacity(m));
        let mut norm = 0f64;
        for (at, b) in self.band.at.iter().zip(&self.band.weight) {
            let i = *at as usize;
            let w = b * wedge[i];
            let (r, j) = (fr[i] * w, fi[i] * w);
            norm += (r * r + j * j) as f64;
            re.push(r);
            im.push(j);
            open.push(wedge[i] != 0.0);
        }
        Prepared { re, im, open, norm }
    }

    /// The reference masked and transformed once, for any number of turns.
    pub fn reference(&self, reference: &[f32]) -> Reference {
        let n = self.n;
        let (big, c) = (2 * n, (n / 2) as f64);
        // Reading between the samples of the transform (trilinear) dims
        // the volume by sinc² of the distance from the centre along each
        // axis; divided out here.
        let gain: Vec<f32> = (0..n)
            .map(|i| {
                let u = std::f64::consts::PI * (i as f64 - c) / big as f64;
                if u == 0.0 { 1.0 } else { (u / u.sin()).powi(2) as f32 }
            })
            .collect();
        let mut padded = vec![0f32; big * big * big];
        // The cube's centre n/2 goes to the big cube's centre n.
        let o = n - n / 2;
        padded.par_chunks_mut(big * big).enumerate().for_each(|(z, plane)| {
            if z < o || z >= o + n {
                return;
            }
            let z = z - o;
            for y in 0..n {
                let row = (z * n + y) * n;
                for x in 0..n {
                    plane[(y + o) * big + x + o] = reference[row + x] * self.mask[row + x] * gain[x] * gain[y] * gain[z];
                }
            }
        });
        let (re, im) = ft3(big, &padded);
        Reference { re, im }
    }

    /// FT(rotate(v, R))(k) = FT(v)(Rᵀk).
    pub fn turn(&self, reference: &Reference, r: &Mat) -> Turned {
        let big = 2 * self.n as i32;
        let m = self.band.k.len();
        let (mut re, mut im) = (Vec::with_capacity(m), Vec::with_capacity(m));
        // Rᵀk in half steps of frequency.
        let t: [[f32; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| 2.0 * r[j][i] as f32));
        let wrap = |v: i32| v.rem_euclid(big) as usize;
        let side = big as usize;
        for (k, b) in self.band.k.iter().zip(&self.band.weight) {
            let (kx, ky, kz) = (k[0] as f32, k[1] as f32, k[2] as f32);
            let q = [t[0][0] * kx + t[0][1] * ky + t[0][2] * kz, t[1][0] * kx + t[1][1] * ky + t[1][2] * kz, t[2][0] * kx + t[2][1] * ky + t[2][2] * kz];
            let f = [q[0].floor(), q[1].floor(), q[2].floor()];
            let d = [q[0] - f[0], q[1] - f[1], q[2] - f[2]];
            let (x0, y0, z0) = (f[0] as i32, f[1] as i32, f[2] as i32);
            let xs = [wrap(x0), wrap(x0 + 1)];
            let (mut vr, mut vi) = (0f32, 0f32);
            for (z, wz) in [(wrap(z0), 1.0 - d[2]), (wrap(z0 + 1), d[2])] {
                for (y, wy) in [(wrap(y0), 1.0 - d[1]), (wrap(y0 + 1), d[1])] {
                    let row = (z * side + y) * side;
                    let (a, c) = (row + xs[0], row + xs[1]);
                    let w = wz * wy;
                    vr += w * ((1.0 - d[0]) * reference.re[a] + d[0] * reference.re[c]);
                    vi += w * ((1.0 - d[0]) * reference.im[a] + d[0] * reference.im[c]);
                }
            }
            re.push(vr * b);
            im.push(vi * b);
        }
        Turned { re, im }
    }

    /// Evaluates the exact band-limited cross-correlation `C(t)` at continuous
    /// shift `t` (voxels) along with its unscaled gradient `g` (`∇C = α·g`) and
    /// negative Hessian `neg_h` (`-∇²C = α²·neg_h`), where `α = 2π / n`.
    fn shift_eval_derivs(&self, cr: &[f32], ci: &[f32], t: [f64; 3]) -> (f64, [f64; 3], [[f64; 3]; 3]) {
        let reach = self.band.reach as i32;
        let wide = (2 * reach + 1) as usize;
        let deep = (reach + 1) as usize;
        let alpha = 2.0 * std::f64::consts::PI / self.n as f64;
        let mut wx = vec![(0f64, 0f64); wide];
        let mut wy = vec![(0f64, 0f64); wide];
        let mut wz = vec![(0f64, 0f64); deep];
        for k in -reach..=reach {
            let kf = k as f64;
            let idx = (k + reach) as usize;
            let ax = alpha * kf * t[0];
            wx[idx] = (ax.cos(), ax.sin());
            let ay = alpha * kf * t[1];
            wy[idx] = (ay.cos(), ay.sin());
        }
        for k in 0..=reach {
            let az = alpha * (k as f64) * t[2];
            wz[k as usize] = (az.cos(), az.sin());
        }
        let mut val = 0.0f64;
        let mut g = [0.0f64; 3];
        let mut nh = [[0.0f64; 3]; 3];
        for &(ky, kz, first, last) in &self.band.rows {
            let (cyr, cyi) = wy[(ky as i32 + reach) as usize];
            let (czr, czi) = wz[kz as usize];
            let wyz_r = cyr * czr - cyi * czi;
            let wyz_i = cyr * czi + cyi * czr;
            let kyf = ky as f64;
            let kzf = kz as f64;
            for i in first as usize..last as usize {
                let r = cr[i] as f64;
                let j = ci[i] as f64;
                if r == 0.0 && j == 0.0 {
                    continue;
                }
                let kx = self.band.k[i][0];
                let kxf = kx as f64;
                let (cxr, cxi) = wx[(kx as i32 + reach) as usize];
                let wr = wyz_r * cxr - wyz_i * cxi;
                let wi = wyz_r * cxi + wyz_i * cxr;
                let v = r * wr - j * wi;
                let u = r * wi + j * wr;
                val += v;
                g[0] -= kxf * u;
                g[1] -= kyf * u;
                g[2] -= kzf * u;
                nh[0][0] += kxf * kxf * v;
                nh[0][1] += kxf * kyf * v;
                nh[0][2] += kxf * kzf * v;
                nh[1][1] += kyf * kyf * v;
                nh[1][2] += kyf * kzf * v;
                nh[2][2] += kzf * kzf * v;
            }
        }
        nh[1][0] = nh[0][1];
        nh[2][0] = nh[0][2];
        nh[2][1] = nh[1][2];
        (val, g, nh)
    }

    /// Evaluates the exact band-limited cross-correlation `C(t)` at continuous shift `t`.
    fn shift_eval(&self, cr: &[f32], ci: &[f32], t: [f64; 3]) -> f64 {
        let reach = self.band.reach as i32;
        let wide = (2 * reach + 1) as usize;
        let deep = (reach + 1) as usize;
        let alpha = 2.0 * std::f64::consts::PI / self.n as f64;
        let mut wx = vec![(0f64, 0f64); wide];
        let mut wy = vec![(0f64, 0f64); wide];
        let mut wz = vec![(0f64, 0f64); deep];
        for k in -reach..=reach {
            let kf = k as f64;
            let idx = (k + reach) as usize;
            let ax = alpha * kf * t[0];
            wx[idx] = (ax.cos(), ax.sin());
            let ay = alpha * kf * t[1];
            wy[idx] = (ay.cos(), ay.sin());
        }
        for k in 0..=reach {
            let az = alpha * (k as f64) * t[2];
            wz[k as usize] = (az.cos(), az.sin());
        }
        let mut val = 0.0f64;
        for &(ky, kz, first, last) in &self.band.rows {
            let (cyr, cyi) = wy[(ky as i32 + reach) as usize];
            let (czr, czi) = wz[kz as usize];
            let wyz_r = cyr * czr - cyi * czi;
            let wyz_i = cyr * czi + cyi * czr;
            for i in first as usize..last as usize {
                let r = cr[i] as f64;
                let j = ci[i] as f64;
                if r == 0.0 && j == 0.0 {
                    continue;
                }
                let kx = self.band.k[i][0];
                let (cxr, cxi) = wx[(kx as i32 + reach) as usize];
                let wr = wyz_r * cxr - wyz_i * cxi;
                let wi = wyz_r * cxi + wyz_i * cxr;
                val += r * wr - j * wi;
            }
        }
        val
    }

    /// Best shift within `max_shift` voxels (per axis) and its **sub-voxel**
    /// normalized correlation score. Starts from the parabolic `peak()` guess on
    /// the integer-voxel shift cube and refines `(score, t)` on the exact
    /// band-limited Fourier correlation `Σ Re(X·conj(P)·e^{2πi k·t/n})` via
    /// damped 3D Newton steps so fractional shifts do not bias rotation scoring.
    pub fn score_subvoxel(&self, x: &Prepared, p: &Turned, max_shift: usize) -> (f32, [f64; 3]) {
        let mut pn = 0f64;
        let m = p.re.len();
        let mut cr = Vec::with_capacity(m);
        let mut ci = Vec::with_capacity(m);
        for i in 0..m {
            let (pr, pi) = (p.re[i], p.im[i]);
            if x.open[i] {
                pn += (pr * pr + pi * pi) as f64;
            }
            cr.push(x.re[i] * pr + x.im[i] * pi);
            ci.push(x.im[i] * pr - x.re[i] * pi);
        }
        let denom = (x.norm * pn).sqrt();
        if denom <= 0.0 {
            return (0.0, [0.0; 3]);
        }
        let s = max_shift.min(self.n / 2 - 1) as i32;
        let cube = self.shifts(x, p, max_shift);
        let (best_int, t_para) = peak(&cube, s);
        let t_int = [t_para[0].round(), t_para[1].round(), t_para[2].round()];
        let limit = s as f64;
        let val_para = self.shift_eval(&cr, &ci, t_para);
        let (mut val, mut t) = if val_para >= best_int as f64 { (val_para, t_para) } else { (best_int as f64, t_int) };
        let alpha = 2.0 * std::f64::consts::PI / self.n as f64;
        for _ in 0..6 {
            let (cur, g, nh) = self.shift_eval_derivs(&cr, &ci, t);
            if cur > val {
                val = cur;
            }
            // Solve symmetric positive-definite 3x3 system `nh * d = g` via Cholesky.
            let step = solve_spd3(&nh, &g).map(|d| [d[0] / alpha, d[1] / alpha, d[2] / alpha]);
            let Some(mut dt) = step else {
                break;
            };
            let max_step = dt[0].abs().max(dt[1].abs()).max(dt[2].abs());
            if max_step < 1e-6 {
                break;
            }
            if max_step > 0.5 {
                let scale = 0.5 / max_step;
                dt = [dt[0] * scale, dt[1] * scale, dt[2] * scale];
            }
            let mut improved = false;
            let mut scale = 1.0;
            for _ in 0..5 {
                let cand = [
                    (t[0] + scale * dt[0]).clamp(-limit, limit),
                    (t[1] + scale * dt[1]).clamp(-limit, limit),
                    (t[2] + scale * dt[2]).clamp(-limit, limit),
                ];
                let v = self.shift_eval(&cr, &ci, cand);
                if v > val {
                    let delta = (cand[0] - t[0]).abs().max((cand[1] - t[1]).abs()).max((cand[2] - t[2]).abs());
                    t = cand;
                    val = v;
                    improved = true;
                    if delta < 1e-6 {
                        return ((val / denom) as f32, t);
                    }
                    break;
                }
                scale *= 0.5;
            }
            if !improved {
                break;
            }
        }
        ((val / denom) as f32, t)
    }

    /// The best shift within `max_shift` voxels (per axis) and its score.
    pub fn score(&self, x: &Prepared, p: &Turned, max_shift: usize) -> (f32, [f64; 3]) {
        let mut pn = 0f64;
        for i in 0..p.re.len() {
            if x.open[i] {
                pn += (p.re[i] * p.re[i] + p.im[i] * p.im[i]) as f64;
            }
        }
        let denom = (x.norm * pn).sqrt();
        if denom <= 0.0 {
            return (0.0, [0.0; 3]);
        }
        let s = max_shift.min(self.n / 2 - 1) as i32;
        let cube = self.shifts(x, p, max_shift);
        let (best, t) = peak(&cube, s);
        // Both norms are sums over the half band, as the correlation is.
        ((best as f64 / denom) as f32, t)
    }

    /// Σ w·|P|² over the half band (`w` per band point): the power of a turned
    /// reference under a particle's own weights.
    pub(super) fn power(&self, p: &Turned, w: &[f32]) -> f64 {
        let mut sum = 0f64;
        for i in 0..p.re.len() {
            sum += (w[i] * (p.re[i] * p.re[i] + p.im[i] * p.im[i])) as f64;
        }
        sum
    }

    /// The correlation Σ Re(X·conj P·e^{2πi k·t/n}) over the half band for every
    /// shift t within `max_shift` voxels per axis: a cube of side 2·s + 1 in
    /// z, y, x order with shift 0 at its middle. Not divided by anything.
    pub(super) fn shifts(&self, x: &Prepared, p: &Turned, max_shift: usize) -> Vec<f32> {
        let n = self.n;
        let s = max_shift.min(n / 2 - 1) as i32;
        let side = (2 * s + 1) as usize;
        let reach = self.band.reach;
        let full_side = (2 * self.wave_max_s + 1) as usize;
        let offset = (self.wave_max_s - s) as usize;
        let wave_of = |k: i16| -> &[(f32, f32)] { &self.wave[(k as i32 + reach) as usize * full_side + offset..][..side] };
        // Along kx for each row, then ky into a plane per kz, then kz.
        let mut plane = vec![(0f32, 0f32); side * side];
        let mut cube = vec![0f32; side * side * side];
        let mut line = vec![(0f32, 0f32); side];
        let mut current = i16::MIN;
        let flush = |kz: i16, plane: &mut Vec<(f32, f32)>, cube: &mut Vec<f32>| {
            let w = wave_of(kz);
            for (tz, (c, d)) in w.iter().enumerate() {
                let out = &mut cube[tz * side * side..][..side * side];
                for (o, (a, b)) in out.iter_mut().zip(plane.iter()) {
                    *o += a * c - b * d;
                }
            }
            plane.iter_mut().for_each(|v| *v = (0.0, 0.0));
        };
        for &(ky, kz, first, last) in &self.band.rows {
            if kz != current {
                if current != i16::MIN {
                    flush(current, &mut plane, &mut cube);
                }
                current = kz;
            }
            line.iter_mut().for_each(|v| *v = (0.0, 0.0));
            for i in first as usize..last as usize {
                // X·conj(P).
                let (pr, pi) = (p.re[i], p.im[i]);
                let (cr, ci) = (x.re[i] * pr + x.im[i] * pi, x.im[i] * pr - x.re[i] * pi);
                if cr == 0.0 && ci == 0.0 {
                    continue;
                }
                for (l, (c, d)) in line.iter_mut().zip(wave_of(self.band.k[i][0])) {
                    l.0 += cr * c - ci * d;
                    l.1 += cr * d + ci * c;
                }
            }
            let w = wave_of(ky);
            for (ty, (c, d)) in w.iter().enumerate() {
                for (o, (a, b)) in plane[ty * side..][..side].iter_mut().zip(&line) {
                    o.0 += a * c - b * d;
                    o.1 += a * d + b * c;
                }
            }
        }
        if current != i16::MIN {
            flush(current, &mut plane, &mut cube);
        }
        cube
    }

    /// Every particle against every rotation of one list (a global
    /// search): the reference is turned once per rotation and shared.
    pub fn global(&self, particles: &[Prepared], reference: &[f32], rotations: &[Mat], max_shift: usize, tick: &(dyn Fn(usize, usize) + Sync)) -> Result<Vec<Pose>> {
        let reference = self.reference(reference);
        let mut best: Vec<Pose> = vec![Pose { r: super::IDENTITY, t: [0.0; 3], score: f32::MIN }; particles.len()];
        for (j, r) in rotations.iter().enumerate() {
            check_cancel()?;
            let p = self.turn(&reference, r);
            best.par_iter_mut().enumerate().for_each(|(i, b)| {
                let (score, t) = self.score(&particles[i], &p, max_shift);
                if score > b.score {
                    *b = Pose { r: *r, t, score };
                }
            });
            tick(j + 1, rotations.len());
        }
        Ok(best)
    }

    /// One particle around its previous orientation: every `steps` (small
    /// rotations, e.g. `geom::local`) applied on top of `from.r`.
    pub fn local(&self, x: &Prepared, reference: &Reference, from: &Pose, steps: &[Mat], max_shift: usize) -> Pose {
        let mut best = Pose { score: f32::MIN, ..*from };
        for d in steps {
            let r = mul(d, &from.r);
            let (score, t) = self.score(x, &self.turn(reference, &r), max_shift);
            if score > best.score {
                best = Pose { r, t, score };
            }
        }
        best
    }
    /// One particle around its previous orientation, scoring every candidate
    /// rotation at its refined continuous sub-voxel shift (`score_subvoxel`).
    pub fn local_subvoxel(&self, x: &Prepared, reference: &Reference, from: &Pose, steps: &[Mat], max_shift: usize) -> Pose {
        let mut best = Pose { score: f32::MIN, ..*from };
        for d in steps {
            let r = mul(d, &from.r);
            let (score, t) = self.score_subvoxel(x, &self.turn(reference, &r), max_shift);
            if score > best.score {
                best = Pose { r, t, score };
            }
        }
        best
    }
}

/// Solves a 3×3 symmetric positive-definite system `a * x = b` via Cholesky.
/// Returns `None` if `a` is not strictly positive definite.
fn solve_spd3(a: &[[f64; 3]; 3], b: &[f64; 3]) -> Option<[f64; 3]> {
    let l00 = a[0][0];
    if l00 <= 1e-12 {
        return None;
    }
    let l00 = l00.sqrt();
    let l10 = a[1][0] / l00;
    let l20 = a[2][0] / l00;
    let d11 = a[1][1] - l10 * l10;
    if d11 <= 1e-12 {
        return None;
    }
    let l11 = d11.sqrt();
    let l21 = (a[2][1] - l20 * l10) / l11;
    let d22 = a[2][2] - l20 * l20 - l21 * l21;
    if d22 <= 1e-12 {
        return None;
    }
    let l22 = d22.sqrt();
    // Forward substitution L y = b
    let y0 = b[0] / l00;
    let y1 = (b[1] - l10 * y0) / l11;
    let y2 = (b[2] - l20 * y0 - l21 * y1) / l22;
    // Back substitution L^T x = y
    let x2 = y2 / l22;
    let x1 = (y1 - l21 * x2) / l11;
    let x0 = (y0 - l10 * x1 - l20 * x2) / l00;
    if x0.is_finite() && x1.is_finite() && x2.is_finite() {
        Some([x0, x1, x2])
    } else {
        None
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    /// Precomputed `wave` table produces identical scores and sub-voxel shifts
    /// across different `max_shift` search radii.
    #[test]
    fn precomputed_wave_recovers_consistent_shift_across_radii() {
        let n = 16usize;
        let c = (n / 2) as f64;
        let truth: Vec<f32> = (0..n * n * n)
            .map(|i| {
                let (x, y, z) = ((i % n) as f64 - c, (i / n % n) as f64 - c, (i / n / n) as f64 - c);
                let g = |qx: f64, qy: f64, qz: f64| (-((x - qx).powi(2) + (y - qy).powi(2) + (z - qz).powi(2)) / 3.0).exp();
                (g(2.0, -1.0, 0.5) + 0.7 * g(-2.0, 1.5, -1.0)) as f32
            })
            .collect();
        let shift = [1.25, -0.75, 1.5];
        let moved = transform(&truth, n, &super::super::IDENTITY, [-shift[0], -shift[1], -shift[2]]);
        let w = vec![1.0f32; n * n * n];
        let eng = Engine::new(n, 6.0, 1.0, 6.0);
        let x = eng.prepare(&moved, &w);
        let r = eng.reference(&truth);
        let t = eng.turn(&r, &super::super::IDENTITY);
        let (s3, p3) = eng.score(&x, &t, 3);
        let (s6, p6) = eng.score(&x, &t, 6);
        assert!((s3 - s6).abs() < 1e-6, "score differed across max_shift: {s3} vs {s6}");
        for k in 0..3 {
            assert!((p3[k] - p6[k]).abs() < 1e-6, "shift[{k}] differed: {} vs {}", p3[k], p6[k]);
            assert!((p3[k] - shift[k]).abs() < 0.15, "shift[{k}] off: {} vs {}", p3[k], shift[k]);
        }
    }

    /// `score_subvoxel` recovers a known half-voxel translation (evaluated analytically
    /// on a smooth Gaussian sum, free of trilinear interpolation bias) to < 0.02 px
    /// and scores the true orientation strictly higher than a rotated decoy even
    /// when the true shift sits right between integer voxels.
    #[test]
    fn score_subvoxel_recovers_known_fractional_shift_and_unbiased_rotation() {
        use crate::spa::geom::{axis_angle, distance, local};
        let n = 32usize;
        let c = (n / 2) as f64;
        // Asymmetric sum of off-center Gaussians evaluated analytically at shifted/rotated coordinates.
        let eval = |p: [f64; 3]| -> f32 {
            let g = |q: [f64; 3], s2: f64| {
                let d2 = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2);
                (-d2 / s2).exp()
            };
            (g([3.2, -1.8, 1.1], 4.0) + 0.85 * g([-2.7, 2.4, -1.5], 3.5) + 0.65 * g([0.9, 3.1, -2.6], 3.0) + 0.55 * g([-1.9, -2.5, 2.8], 3.2)) as f32
        };
        let shift = [0.53, -0.47, 0.51];
        let rot_true = axis_angle([0.62, 0.56, -0.52], 3.2);
        let rt = transpose(&rot_true);
        let mut ref_vol = vec![0f32; n * n * n];
        let mut obs_vol = vec![0f32; n * n * n];
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let p = [x as f64 - c, y as f64 - c, z as f64 - c];
                    let idx = (z * n + y) * n + x;
                    ref_vol[idx] = eval(p);
                    // obs(v) = ref(R^T (v - shift)) => CC(R, shift) maximized at (rot_true, shift)
                    let d = [p[0] - shift[0], p[1] - shift[1], p[2] - shift[2]];
                    let q = [
                        rt[0][0] * d[0] + rt[0][1] * d[1] + rt[0][2] * d[2],
                        rt[1][0] * d[0] + rt[1][1] * d[1] + rt[1][2] * d[2],
                        rt[2][0] * d[0] + rt[2][1] * d[1] + rt[2][2] * d[2],
                    ];
                    obs_vol[idx] = eval(q);
                }
            }
        }
        let w = vec![1.0f32; n * n * n];
        let eng = Engine::new(n, 10.0, 1.0, 11.0);
        let x = eng.prepare(&obs_vol, &w);
        let reference = eng.reference(&ref_vol);
        let (sc_int, _) = eng.score(&x, &eng.turn(&reference, &rot_true), 2);
        let (sc_sub, t_sub) = eng.score_subvoxel(&x, &eng.turn(&reference, &rot_true), 2);
        assert!(sc_sub > sc_int + 0.05, "expected sub-voxel score ({sc_sub:.4}) to greatly exceed integer-voxel score ({sc_int:.4}) at half-voxel shift");
        assert!(sc_sub > 0.998, "sub-voxel score at true pose too low: {sc_sub:.5}");
        for a in 0..3 {
            assert!((t_sub[a] - shift[a]).abs() < 0.02, "shift[{a}]: got {:.4}, want {:.4}", t_sub[a], shift[a]);
        }
        let mut pose = Pose { r: super::super::IDENTITY, t: [0.0; 3], score: f32::MIN };
        for step in [3.75, 1.875, 0.9375, 0.47, 0.23, 0.115] {
            pose = eng.local_subvoxel(&x, &reference, &pose, &local(2.0 * step, 2), 2);
        }
        let ang_err = distance(&pose.r, &rot_true);
        let shift_err = (0..3).map(|a| (pose.t[a] - shift[a]).powi(2)).sum::<f64>().sqrt();
        assert!(ang_err < 0.25, "local_subvoxel rotation error too large: {ang_err:.3}°");
        assert!(shift_err < 0.05, "local_subvoxel shift error too large: {shift_err:.4} px");
    }
}
