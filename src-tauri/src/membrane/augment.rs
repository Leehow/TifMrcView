//! Training augmentation for the membrane network, after the list in the
//! MemBrain-seg paper (itself after nnU-Net): random rotation, right-angle
//! turns, mirroring and axis swaps, zoom, blur, noise, brightness, contrast,
//! low resolution, gamma with inversion, blanked boxes, brightness gradients,
//! local gamma, sharpening, and a random change of the amplitude of the
//! middle and high frequencies (their "Fourier amplitude" augmentation, as a
//! cheap band-pass gain). Out-of-volume voxels become "ignore" in the labels.

use rayon::prelude::*;

use crate::fft::Fft;
use crate::wedge::{smooth, Vol};

/// Label values: background, membrane, ignore.
pub const BG: u8 = 0;
pub const MEM: u8 = 1;
pub const IGNORE: u8 = 2;

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [0, 1).
    pub fn f(&mut self) -> f32 {
        ((self.next() >> 40) as f32) / (1u64 << 24) as f32
    }
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
    pub fn chance(&mut self, p: f32) -> bool {
        self.f() < p
    }
    pub fn gauss(&mut self) -> f32 {
        let u = self.f().max(1e-7);
        let v = self.f();
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f32::consts::PI * v).cos()
    }
}

type M3 = [[f32; 3]; 3];

fn mul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn rot(axis: usize, t: f32) -> M3 {
    let (s, c) = t.sin_cos();
    let mut m = [[0.0; 3]; 3];
    m[axis][axis] = 1.0;
    let (i, j) = ((axis + 1) % 3, (axis + 2) % 3);
    m[i][i] = c;
    m[i][j] = -s;
    m[j][i] = s;
    m[j][j] = c;
    m
}

/// A random training sample of side `p` from a source patch: image
/// (standardised) and labels, both X fastest.
pub fn sample(img: &[f32], lab: &[u8], n: [usize; 3], p: usize, rng: &mut Rng) -> (Vec<f32>, Vec<u8>) {
    // Spatial: signed axis permutation (turns, mirrors, swaps), a small
    // rotation and zoom.
    let mut m: M3 = [[0.0; 3]; 3];
    let perm = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]][rng.below(6)];
    for (i, &j) in perm.iter().enumerate() {
        m[i][j] = if rng.chance(0.5) { -1.0 } else { 1.0 };
    }
    if rng.chance(0.75) {
        let a = 30f32.to_radians();
        for axis in 0..3 {
            m = mul(&m, &rot(axis, rng.range(-a, a)));
        }
    }
    let zoom = if rng.chance(0.3) { rng.range(0.7f32.ln(), 1.43f32.ln()).exp() } else { 1.0 };
    m.iter_mut().for_each(|r| r.iter_mut().for_each(|v| *v /= zoom));
    // Centre: anywhere the window fits, biased towards membrane voxels
    // half of the time so thin structures are seen often.
    let reach = p as f32 * 0.5 / zoom;
    let centre: [f32; 3] = {
        let mem: Vec<usize> = if rng.chance(0.5) { lab.iter().enumerate().filter(|(_, &l)| l == MEM).map(|(i, _)| i).step_by(97).collect() } else { vec![] };
        if !mem.is_empty() {
            let i = mem[rng.below(mem.len())];
            let c = [i % n[0], (i / n[0]) % n[1], i / (n[0] * n[1])];
            std::array::from_fn(|a| (c[a] as f32 + rng.range(-reach * 0.5, reach * 0.5)).clamp(0.0, n[a] as f32 - 1.0))
        } else {
            std::array::from_fn(|a| {
                let lo = reach.min(n[a] as f32 / 2.0);
                let hi = (n[a] as f32 - reach).max(n[a] as f32 / 2.0);
                rng.range(lo, hi)
            })
        }
    };
    let half = (p as f32 - 1.0) / 2.0;
    let mut out = vec![0f32; p * p * p];
    let mut lout = vec![IGNORE; p * p * p];
    let at = |x: usize, y: usize, z: usize| (z * n[1] + y) * n[0] + x;
    out.par_chunks_mut(p * p).zip(lout.par_chunks_mut(p * p)).enumerate().for_each(|(z, (plane, lplane))| {
        for y in 0..p {
            for x in 0..p {
                let q = [x as f32 - half, y as f32 - half, z as f32 - half];
                let s: [f32; 3] = std::array::from_fn(|i| centre[i] + m[i][0] * q[0] + m[i][1] * q[1] + m[i][2] * q[2]);
                let o = y * p + x;
                if s.iter().zip(&n).any(|(&v, &k)| v < -0.5 || v > k as f32 - 0.5) {
                    continue;
                }
                let c: [usize; 3] = std::array::from_fn(|a| s[a].round().clamp(0.0, n[a] as f32 - 1.0) as usize);
                lplane[o] = lab[at(c[0], c[1], c[2])];
                let f: [f32; 3] = std::array::from_fn(|a| s[a].clamp(0.0, n[a] as f32 - 1.0));
                let i0: [usize; 3] = std::array::from_fn(|a| f[a].floor() as usize);
                let i1: [usize; 3] = std::array::from_fn(|a| (i0[a] + 1).min(n[a] - 1));
                let t: [f32; 3] = std::array::from_fn(|a| f[a] - i0[a] as f32);
                let mut v = 0.0;
                for (dz, wz) in [(i0[2], 1.0 - t[2]), (i1[2], t[2])] {
                    for (dy, wy) in [(i0[1], 1.0 - t[1]), (i1[1], t[1])] {
                        for (dx, wx) in [(i0[0], 1.0 - t[0]), (i1[0], t[0])] {
                            v += wz * wy * wx * img[at(dx, dy, dz)];
                        }
                    }
                }
                plane[o] = v;
            }
        }
    });
    intensity(&mut out, p, rng);
    (out, lout)
}

fn blur(v: &[f32], p: usize, sigma: f32) -> Vec<f32> {
    smooth(&Vol { n: [p; 3], v: v.to_vec().into() }, sigma).v.into_vec()
}

fn mean_std(v: &[f32]) -> (f32, f32) {
    let n = v.len() as f64;
    let m = v.par_iter().map(|&x| x as f64).sum::<f64>() / n;
    let s = (v.par_iter().map(|&x| (x as f64 - m).powi(2)).sum::<f64>() / n).sqrt();
    (m as f32, (s as f32).max(1e-6))
}

/// A smooth random blob in [0, 1] (Gaussian of random centre and width).
fn blob(p: usize, rng: &mut Rng) -> Vec<f32> {
    let c: [f32; 3] = std::array::from_fn(|_| rng.range(-0.5, 1.5) * p as f32);
    let s: [f32; 3] = std::array::from_fn(|_| rng.range((p as f32 / 6.0).ln(), (p as f32).ln()).exp());
    let mut out = vec![0f32; p * p * p];
    out.par_chunks_mut(p * p).enumerate().for_each(|(z, plane)| {
        for y in 0..p {
            for x in 0..p {
                let d = [(x as f32 - c[0]) / s[0], (y as f32 - c[1]) / s[1], (z as f32 - c[2]) / s[2]];
                plane[y * p + x] = (-0.5 * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2])).exp();
            }
        }
    });
    let mx = out.iter().cloned().fold(1e-6, f32::max);
    out.par_iter_mut().for_each(|v| *v /= mx);
    out
}

fn gamma(v: &mut [f32], g: f32, invert: bool, weight: Option<&[f32]>) {
    let (m, s) = mean_std(v);
    let lo = v.iter().cloned().fold(f32::INFINITY, f32::min);
    let hi = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let r = (hi - lo).max(1e-6);
    v.par_iter_mut().enumerate().for_each(|(i, x)| {
        let mut u = (*x - lo) / r;
        if invert {
            u = 1.0 - u;
        }
        let mut y = u.powf(g);
        if invert {
            y = 1.0 - y;
        }
        let y = y * r + lo;
        *x = match weight {
            Some(w) => *x * (1.0 - w[i]) + y * w[i],
            None => y,
        };
    });
    let (m2, s2) = mean_std(v);
    v.par_iter_mut().for_each(|x| *x = (*x - m2) / s2 * s + m);
}

fn intensity(v: &mut Vec<f32>, p: usize, rng: &mut Rng) {
    // Blur, light or strong (strong stands in for their median filter).
    if rng.chance(0.3) {
        *v = blur(v, p, rng.range(0.3, 1.5));
    } else if rng.chance(0.2) {
        *v = blur(v, p, rng.range(1.0, 2.5));
    }
    // Band-pass gain: changes the amplitude of mid/high frequencies.
    if rng.chance(0.3) {
        let low = blur(v, p, rng.range(1.0, 4.0));
        let a = rng.range(-0.7, 1.5);
        v.par_iter_mut().zip(&low).for_each(|(x, l)| *x += a * (*x - l));
    }
    if rng.chance(0.4) {
        let sd = rng.range(0.0, 0.7);
        let seeds: Vec<u64> = (0..p).map(|_| rng.next() | 1).collect();
        v.par_chunks_mut(p * p).zip(seeds).for_each(|(plane, s)| {
            let mut r = Rng(s);
            plane.iter_mut().for_each(|x| *x += sd * r.gauss());
        });
    }
    if rng.chance(0.3) {
        let b = 0.5 * rng.gauss();
        v.par_iter_mut().for_each(|x| *x += b);
    }
    if rng.chance(0.3) {
        let f = if rng.chance(0.5) { rng.range(0.5, 1.0) } else { rng.range(1.0, 2.0) };
        let (m, _) = mean_std(v);
        let (lo, hi) = (v.iter().cloned().fold(f32::INFINITY, f32::min), v.iter().cloned().fold(f32::NEG_INFINITY, f32::max));
        let keep = rng.chance(0.5);
        v.par_iter_mut().for_each(|x| {
            *x = (*x - m) * f + m;
            if keep {
                *x = x.clamp(lo, hi);
            }
        });
    }
    // Low resolution: shrink by nearest neighbour, grow back trilinearly.
    if rng.chance(0.35) {
        let k = rng.range(0.25, 1.0);
        let q = ((p as f32 * k).round() as usize).max(4);
        if q < p {
            let small: Vec<f32> = (0..q * q * q)
                .map(|i| {
                    let c = [i % q, (i / q) % q, i / (q * q)];
                    let s: [usize; 3] = std::array::from_fn(|a| (((c[a] as f32 + 0.5) * p as f32 / q as f32) as usize).min(p - 1));
                    v[(s[2] * p + s[1]) * p + s[0]]
                })
                .collect();
            *v = super::resample(&small, [q; 3], [p; 3]);
        }
    }
    if rng.chance(0.25) {
        for _ in 0..2 {
            let g = if rng.chance(0.5) { rng.range(0.7, 1.0) } else { rng.range(1.0, 1.5) };
            let inv = rng.chance(0.5);
            gamma(v, g, inv, None);
        }
    }
    if rng.chance(0.4) {
        let (m, _) = mean_std(v);
        for _ in 0..1 + rng.below(5) {
            let side: [usize; 3] = std::array::from_fn(|_| (p / 10 + rng.below(p / 3 - p / 10 + 1)).max(1));
            let o: [usize; 3] = std::array::from_fn(|a| rng.below(p - side[a] + 1));
            for z in o[2]..o[2] + side[2] {
                for y in o[1]..o[1] + side[1] {
                    let row = (z * p + y) * p;
                    v[row + o[0]..row + o[0] + side[0]].fill(m);
                }
            }
        }
    }
    if rng.chance(0.3) {
        let b = blob(p, rng);
        let s = if rng.chance(0.5) { rng.range(-5.0, -1.0) } else { rng.range(1.0, 5.0) };
        let (_, sd) = mean_std(v);
        // Strength relative to the spread (their scale is the raw range).
        let s = s * sd * 0.2;
        v.par_iter_mut().zip(&b).for_each(|(x, w)| *x += s * w);
    }
    if rng.chance(0.3) {
        let b = blob(p, rng);
        let g = if rng.chance(0.5) { rng.range(0.01, 0.8) } else { rng.range(1.5, 4.0) };
        gamma(v, g, false, Some(&b));
    }
    if rng.chance(0.2) {
        let low = blur(v, p, 1.0);
        let s = rng.range(0.1, 1.0);
        v.par_iter_mut().zip(&low).for_each(|(x, l)| *x += s * (*x - l));
    }
    // Back to mean 0, spread 1, as at inference.
    let (m, s) = mean_std(v);
    v.par_iter_mut().for_each(|x| *x = (*x - m) / s);
}

/// Configuration for v2 acquisition-aware Cryo-ET membrane augmentation.
#[derive(Clone, Debug)]
pub struct AugmentV2Config {
    /// Probability of keeping the physical Z-axis aligned (only XY swaps/flips + Z-flip).
    pub preserve_z_prob: f32,
    /// Probability of applying 3D Fourier missing-wedge dropout along Z.
    pub wedge_prob: f32,
    /// Missing-wedge half-angle range in degrees `[min_deg, max_deg]` (e.g. `[45.0, 62.0]`).
    pub wedge_deg_range: [f32; 2],
    /// Probability of adding heavy WBP-like spectrally shaped + white noise.
    pub wbp_noise_prob: f32,
    /// Log-uniform RMS range for WBP noise in standardized patch units (e.g. `[0.35, 3.2]`).
    pub wbp_noise_sd_range: [f32; 2],
    /// Probability of sampling an explicit non-1.0 physical zoom (`7.0–16.0 Å/px`).
    pub zoom_prob: f32,
}

impl Default for AugmentV2Config {
    fn default() -> Self {
        Self {
            preserve_z_prob: 0.75,
            wedge_prob: 0.50,
            wedge_deg_range: [45.0, 62.0],
            wbp_noise_prob: 0.55,
            wbp_noise_sd_range: [0.35, 3.2],
            zoom_prob: 0.65,
        }
    }
}

/// Applies a physically grounded 2D-per-tilt-slice (exact 3D single-axis) Fourier missing-wedge
/// transfer function and/or spectrally shaped WBP noise to a `p^3` power-of-two cube (X fastest).
///
/// `tilt_around_x`: if false, tilt axis is Y (missing wedge in XZ plane); if true, tilt axis is X
/// (missing wedge in YZ plane). Both preserve the Z beam axis, exact DC, and conjugate symmetry.
pub fn apply_acquisition_degradation(
    v: &mut [f32],
    p: usize,
    wedge_deg: Option<f32>,
    wbp_noise_sd: f32,
    tilt_around_x: bool,
    rng: &mut Rng,
) {
    if !p.is_power_of_two() || v.len() != p * p * p {
        return;
    }
    let do_wedge = wedge_deg.is_some();
    let do_noise = wbp_noise_sd > 1e-4;
    if !do_wedge && !do_noise {
        return;
    }

    let fft = Fft::new(p);
    let inv_n2 = 1.0f32 / ((p * p) as f32);
    let half_p = (p / 2) as f32;
    let taper_deg = 5.0f32;
    let floor = 0.08f32;

    // Precompute 2D real symmetric frequency masks W(u, z) and WBP noise spectral shaping S(u, z).
    // Indexing in transposed layout: idx = u * p + z.
    let mut wedge_mask = vec![1.0f32; p * p];
    let mut noise_shape = vec![1.0f32; p * p];
    let theta_max = wedge_deg.unwrap_or(90.0);
    for u in 0..p {
        let fu = if u <= p / 2 { u as f32 } else { (u as isize - p as isize) as f32 };
        for z in 0..p {
            let fz = if z <= p / 2 { z as f32 } else { (z as isize - p as isize) as f32 };
            let idx = u * p + z;
            let w = if !do_wedge || (u == 0 && z == 0) {
                1.0
            } else {
                let ang = fz.abs().atan2(fu.abs()).to_degrees();
                if ang <= theta_max {
                    1.0
                } else if ang < theta_max + taper_deg {
                    let t = (ang - theta_max) / taper_deg;
                    floor + (1.0 - floor) * 0.5 * (1.0 + (std::f32::consts::PI * t).cos())
                } else {
                    floor
                }
            };
            wedge_mask[idx] = w;
            // Real WBP noise has a ramp-shaped high-frequency emphasis inside the measured cone
            // and reduced power inside the missing wedge.
            let r_norm = (fu * fu + fz * fz).sqrt() / (half_p * std::f32::consts::SQRT_2);
            let ramp = (0.55 + 0.90 * r_norm.min(1.0)) * if do_wedge { w } else { 1.0 };
            noise_shape[idx] = if u == 0 && z == 0 { 0.0 } else { ramp };
        }
    }

    let slice_seeds: Vec<u64> = (0..p).map(|_| rng.next() | 1).collect();
    // Transform each (u, z) slice independently in parallel via rayon.
    // Because each slice owns a disjoint set of (x, y, z) coordinates along the tilt axis,
    // collect per-slice filtered vectors then scatter back cleanly without lock contention.
    let slices: Vec<(Vec<f32>, Vec<f32>)> = (0..p)
        .into_par_iter()
        .map(|s| {
            let mut re = vec![0f32; p * p];
            let mut im = vec![0f32; p * p];
            if do_wedge {
                for z in 0..p {
                    for u in 0..p {
                        let vi = if tilt_around_x { (z * p + u) * p + s } else { (z * p + s) * p + u };
                        re[z * p + u] = v[vi];
                    }
                }
                // Forward 2D FFT (rows u, then transpose, then rows z)
                for z in 0..p {
                    fft.run(&mut re[z * p..(z + 1) * p], &mut im[z * p..(z + 1) * p]);
                }
                let mut tre = vec![0f32; p * p];
                let mut tim = vec![0f32; p * p];
                for z in 0..p {
                    for u in 0..p {
                        tre[u * p + z] = re[z * p + u];
                        tim[u * p + z] = im[z * p + u];
                    }
                }
                for u in 0..p {
                    fft.run(&mut tre[u * p..(u + 1) * p], &mut tim[u * p..(u + 1) * p]);
                }
                // Multiply by symmetric real wedge mask + conjugate for inverse FFT
                for idx in 0..p * p {
                    let w = wedge_mask[idx];
                    tre[idx] *= w;
                    tim[idx] = -tim[idx] * w;
                }
                // Inverse 2D FFT (rows z, transpose back, rows u, scale by 1/p^2)
                for u in 0..p {
                    fft.run(&mut tre[u * p..(u + 1) * p], &mut tim[u * p..(u + 1) * p]);
                }
                for z in 0..p {
                    for u in 0..p {
                        re[z * p + u] = tre[u * p + z];
                        im[z * p + u] = tim[u * p + z];
                    }
                }
                for z in 0..p {
                    fft.run(&mut re[z * p..(z + 1) * p], &mut im[z * p..(z + 1) * p]);
                }
                for x in &mut re {
                    *x *= inv_n2;
                }
            }

            let mut nre = if do_noise { vec![0f32; p * p] } else { Vec::new() };
            if do_noise {
                let mut r = Rng(slice_seeds[s]);
                let mut nim = vec![0f32; p * p];
                let mut white = vec![0f32; p * p];
                for i in 0..p * p {
                    let g = r.gauss();
                    nre[i] = g;
                    white[i] = r.gauss();
                }
                for z in 0..p {
                    fft.run(&mut nre[z * p..(z + 1) * p], &mut nim[z * p..(z + 1) * p]);
                }
                let mut tre = vec![0f32; p * p];
                let mut tim = vec![0f32; p * p];
                for z in 0..p {
                    for u in 0..p {
                        tre[u * p + z] = nre[z * p + u];
                        tim[u * p + z] = nim[z * p + u];
                    }
                }
                for u in 0..p {
                    fft.run(&mut tre[u * p..(u + 1) * p], &mut tim[u * p..(u + 1) * p]);
                }
                for idx in 0..p * p {
                    let sh = noise_shape[idx];
                    tre[idx] *= sh;
                    tim[idx] = -tim[idx] * sh;
                }
                for u in 0..p {
                    fft.run(&mut tre[u * p..(u + 1) * p], &mut tim[u * p..(u + 1) * p]);
                }
                for z in 0..p {
                    for u in 0..p {
                        nre[z * p + u] = tre[u * p + z];
                        nim[z * p + u] = tim[u * p + z];
                    }
                }
                for z in 0..p {
                    fft.run(&mut nre[z * p..(z + 1) * p], &mut nim[z * p..(z + 1) * p]);
                }
                // Mix 65% wedge/ramp-shaped WBP noise + 35% uncorrelated detector shot noise
                for i in 0..p * p {
                    nre[i] = 0.65 * (nre[i] * inv_n2) + 0.35 * white[i];
                }
            }
            (re, nre)
        })
        .collect();

    if do_wedge {
        for (s, (re, _)) in slices.iter().enumerate() {
            for z in 0..p {
                for u in 0..p {
                    let vi = if tilt_around_x { (z * p + u) * p + s } else { (z * p + s) * p + u };
                    v[vi] = re[z * p + u];
                }
            }
        }
    }
    if do_noise {
        // Normalize synthesized noise to exact unit RMS across the cube before scaling by wbp_noise_sd
        let mut sum2 = 0.0f64;
        for (_, nre) in &slices {
            for &x in nre {
                sum2 += (x as f64) * (x as f64);
            }
        }
        let rms = (sum2 / (p * p * p) as f64).sqrt().max(1e-6) as f32;
        let gain = wbp_noise_sd / rms;
        for (s, (_, nre)) in slices.iter().enumerate() {
            for z in 0..p {
                for u in 0..p {
                    let vi = if tilt_around_x { (z * p + u) * p + s } else { (z * p + s) * p + u };
                    v[vi] += gain * nre[z * p + u];
                }
            }
        }
    }
}

/// Acquisition-aware v2 training sampler for `TmvSegNet-M v2`:
/// - Preserves physical Z beam-axis orientation on 75% of crops so the network learns genuine
///   missing-wedge arc recovery on cylindrical microvilli & oblique lamellae.
/// - Samples explicit physical pixel spacing across 7–16 Å/px (`zoom ∈ [0.625, 1.43]`) with
///   soft trilinear membrane-indicator thresholding (`>= 0.33`) when shrinking so thin walls
///   never suffer nearest-neighbor holes.
/// - Applies 3D Fourier missing-wedge dropout + heavy spectrally shaped WBP noise (with cutout
///   disabled on acquisition-degraded patches), then standardizes over in-bounds voxels only.
pub fn sample_v2(
    img: &[f32],
    lab: &[u8],
    n: [usize; 3],
    p: usize,
    rng: &mut Rng,
    cfg: &AugmentV2Config,
) -> (Vec<f32>, Vec<u8>) {
    let mut m: M3 = [[0.0; 3]; 3];
    if rng.chance(cfg.preserve_z_prob) {
        // Keep physical Z on axis 2 (with optional Z flip); swap/flip X and Y freely
        let xy = if rng.chance(0.5) { [0, 1] } else { [1, 0] };
        m[0][xy[0]] = if rng.chance(0.5) { -1.0 } else { 1.0 };
        m[1][xy[1]] = if rng.chance(0.5) { -1.0 } else { 1.0 };
        m[2][2] = if rng.chance(0.5) { -1.0 } else { 1.0 };
    } else {
        let perm = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]][rng.below(6)];
        for (i, &j) in perm.iter().enumerate() {
            m[i][j] = if rng.chance(0.5) { -1.0 } else { 1.0 };
        }
    }
    if rng.chance(0.75) {
        let a_xy = 30f32.to_radians();
        let a_tilt = 22f32.to_radians();
        m = mul(&m, &rot(0, rng.range(-a_tilt, a_tilt)));
        m = mul(&m, &rot(1, rng.range(-a_tilt, a_tilt)));
        m = mul(&m, &rot(2, rng.range(-a_xy, a_xy)));
    }
    // Explicit physical spacing coverage: 10 Å / zoom -> [7.0, 16.0] Å/px when zoom ∈ [0.625, 1.43]
    let zoom = if rng.chance(cfg.zoom_prob) {
        if rng.chance(0.45) {
            rng.range(1.0f32.ln(), 1.43f32.ln()).exp()
        } else {
            rng.range(0.625f32.ln(), 1.0f32.ln()).exp()
        }
    } else {
        1.0
    };
    m.iter_mut().for_each(|r| r.iter_mut().for_each(|v| *v /= zoom));

    let reach = p as f32 * 0.5 / zoom;
    let centre: [f32; 3] = {
        let mem: Vec<usize> = if rng.chance(0.55) {
            lab.iter().enumerate().filter(|(_, &l)| l == MEM).map(|(i, _)| i).step_by(97).collect()
        } else {
            vec![]
        };
        if !mem.is_empty() {
            let i = mem[rng.below(mem.len())];
            let c = [i % n[0], (i / n[0]) % n[1], i / (n[0] * n[1])];
            std::array::from_fn(|a| (c[a] as f32 + rng.range(-reach * 0.5, reach * 0.5)).clamp(0.0, n[a] as f32 - 1.0))
        } else {
            std::array::from_fn(|a| {
                let lo = reach.min(n[a] as f32 / 2.0);
                let hi = (n[a] as f32 - reach).max(n[a] as f32 / 2.0);
                rng.range(lo, hi)
            })
        }
    };

    let half = (p as f32 - 1.0) / 2.0;
    let mut out = vec![0f32; p * p * p];
    let mut lout = vec![IGNORE; p * p * p];
    let mut in_bounds = vec![false; p * p * p];
    let soft_lab = zoom < 0.85;
    let at = |x: usize, y: usize, z: usize| (z * n[1] + y) * n[0] + x;
    out.par_chunks_mut(p * p)
        .zip(lout.par_chunks_mut(p * p))
        .zip(in_bounds.par_chunks_mut(p * p))
        .enumerate()
        .for_each(|(z, ((plane, lplane), bplane))| {
            for y in 0..p {
                for x in 0..p {
                    let q = [x as f32 - half, y as f32 - half, z as f32 - half];
                    let s: [f32; 3] = std::array::from_fn(|i| centre[i] + m[i][0] * q[0] + m[i][1] * q[1] + m[i][2] * q[2]);
                    let o = y * p + x;
                    if s.iter().zip(&n).any(|(&v, &k)| v < -0.5 || v > k as f32 - 0.5) {
                        continue;
                    }
                    bplane[o] = true;
                    let c: [usize; 3] = std::array::from_fn(|a| s[a].round().clamp(0.0, n[a] as f32 - 1.0) as usize);
                    let f: [f32; 3] = std::array::from_fn(|a| s[a].clamp(0.0, n[a] as f32 - 1.0));
                    let i0: [usize; 3] = std::array::from_fn(|a| f[a].floor() as usize);
                    let i1: [usize; 3] = std::array::from_fn(|a| (i0[a] + 1).min(n[a] - 1));
                    let t: [f32; 3] = std::array::from_fn(|a| f[a] - i0[a] as f32);
                    let mut v = 0.0f32;
                    let mut mem_f = 0.0f32;
                    for (dz, wz) in [(i0[2], 1.0 - t[2]), (i1[2], t[2])] {
                        for (dy, wy) in [(i0[1], 1.0 - t[1]), (i1[1], t[1])] {
                            for (dx, wx) in [(i0[0], 1.0 - t[0]), (i1[0], t[0])] {
                                let w = wz * wy * wx;
                                let idx = at(dx, dy, dz);
                                v += w * img[idx];
                                if soft_lab && lab[idx] == MEM {
                                    mem_f += w;
                                }
                            }
                        }
                    }
                    plane[o] = v;
                    let nn_l = lab[at(c[0], c[1], c[2])];
                    lplane[o] = if !soft_lab || nn_l == IGNORE {
                        nn_l
                    } else if mem_f >= 0.33 {
                        MEM
                    } else {
                        BG
                    };
                }
            }
        });

    // Band-limit gently before coarsening aliasing when zoomed out strongly
    if zoom < 0.80 {
        let sig = (0.45 / zoom).clamp(0.4, 1.1);
        out = blur(&out, p, sig);
    }

    // Standard intensity augmentations (blur, bandpass, brightness/contrast, gamma, local gamma,
    // gradient) — defer cutout until we know whether acquisition degradation fired.
    let wedge_deg = if rng.chance(cfg.wedge_prob) {
        Some(rng.range(cfg.wedge_deg_range[0], cfg.wedge_deg_range[1]))
    } else {
        None
    };
    let wbp_sd = if rng.chance(cfg.wbp_noise_prob) {
        rng.range(cfg.wbp_noise_sd_range[0].ln(), cfg.wbp_noise_sd_range[1].ln()).exp()
    } else {
        0.0
    };
    let degraded = wedge_deg.is_some() || wbp_sd > 0.0;

    if rng.chance(0.25) {
        out = blur(&out, p, rng.range(0.3, 1.4));
    }
    if rng.chance(0.30) {
        let low = blur(&out, p, rng.range(1.0, 4.0));
        let a = rng.range(-0.6, 1.4);
        out.par_iter_mut().zip(&low).for_each(|(x, l)| *x += a * (*x - l));
    }
    if !degraded && rng.chance(0.35) {
        let sd = rng.range(0.05, 0.7);
        let seeds: Vec<u64> = (0..p).map(|_| rng.next() | 1).collect();
        out.par_chunks_mut(p * p).zip(seeds).for_each(|(plane, s)| {
            let mut r = Rng(s);
            plane.iter_mut().for_each(|x| *x += sd * r.gauss());
        });
    }
    if rng.chance(0.25) {
        let f = if rng.chance(0.5) { rng.range(0.55, 1.0) } else { rng.range(1.0, 1.8) };
        let (m0, _) = mean_std(&out);
        out.par_iter_mut().for_each(|x| *x = (*x - m0) * f + m0);
    }
    if rng.chance(0.20) {
        let g = if rng.chance(0.5) { rng.range(0.7, 1.0) } else { rng.range(1.0, 1.5) };
        gamma(&mut out, g, rng.chance(0.5), None);
    }
    if !degraded && rng.chance(0.30) {
        let (m0, _) = mean_std(&out);
        for _ in 0..1 + rng.below(4) {
            let side: [usize; 3] = std::array::from_fn(|_| (p / 10 + rng.below(p / 3 - p / 10 + 1)).max(1));
            let o: [usize; 3] = std::array::from_fn(|a| rng.below(p - side[a] + 1));
            for z in o[2]..o[2] + side[2] {
                for y in o[1]..o[1] + side[1] {
                    let row = (z * p + y) * p;
                    out[row + o[0]..row + o[0] + side[0]].fill(m0);
                }
            }
        }
    }
    if rng.chance(0.25) {
        let b = blob(p, rng);
        let s = if rng.chance(0.5) { rng.range(-4.0, -1.0) } else { rng.range(1.0, 4.0) };
        let (_, sd) = mean_std(&out);
        let s = s * sd * 0.2;
        out.par_iter_mut().zip(&b).for_each(|(x, w)| *x += s * w);
    }
    if rng.chance(0.20) {
        let low = blur(&out, p, 1.0);
        let s = rng.range(0.1, 0.9);
        out.par_iter_mut().zip(&low).for_each(|(x, l)| *x += s * (*x - l));
    }

    // Apply physical single-axis missing wedge + heavy spectrally shaped WBP noise
    if degraded {
        let tilt_x = rng.chance(0.5);
        apply_acquisition_degradation(&mut out, p, wedge_deg, wbp_sd, tilt_x, rng);
    }

    // Standardize over valid (in-bounds) voxels only, then zero-fill padded border voxels.
    let (sum, cnt) = out
        .par_iter()
        .zip(&in_bounds)
        .filter(|(_, &ok)| ok)
        .map(|(&x, _)| (x as f64, 1usize))
        .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    if cnt > 0 {
        let m0 = sum / cnt as f64;
        let var = out
            .par_iter()
            .zip(&in_bounds)
            .filter(|(_, &ok)| ok)
            .map(|(&x, _)| (x as f64 - m0).powi(2))
            .sum::<f64>()
            / cnt as f64;
        let sd = (var.sqrt() as f32).max(1e-6);
        let m0 = m0 as f32;
        out.par_iter_mut().zip(&in_bounds).for_each(|(x, &ok)| {
            *x = if ok { (*x - m0) / sd } else { 0.0 };
        });
    }
    (out, lout)
}

/// Labels at half the resolution: membrane if any of the 2³ block is,
/// else ignore if any is, else background.
pub fn halve(lab: &[u8], p: usize) -> Vec<u8> {
    let q = p / 2;
    (0..q * q * q)
        .map(|i| {
            let c = [i % q, (i / q) % q, i / (q * q)];
            let mut any_ign = false;
            for dz in 0..2 {
                for dy in 0..2 {
                    for dx in 0..2 {
                        match lab[((2 * c[2] + dz) * p + 2 * c[1] + dy) * p + 2 * c[0] + dx] {
                            MEM => return MEM,
                            IGNORE => any_ign = true,
                            _ => {}
                        }
                    }
                }
            }
            if any_ign { IGNORE } else { BG }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_shapes_and_labels() {
        let n = [40, 40, 40];
        let img: Vec<f32> = (0..n[0] * n[1] * n[2]).map(|i| (i % 7) as f32).collect();
        let lab: Vec<u8> = (0..n[0] * n[1] * n[2]).map(|i| if (i / 40) % 40 == 20 { MEM } else { BG }).collect();
        let mut r = Rng(7);
        for _ in 0..5 {
            let (v, l) = sample(&img, &lab, n, 32, &mut r);
            assert_eq!(v.len(), 32 * 32 * 32);
            assert!(v.iter().all(|x| x.is_finite()));
            assert!(l.iter().all(|&x| x <= IGNORE));
        }
        assert_eq!(halve(&vec![MEM; 8], 2), vec![MEM]);
    }

    #[test]
    fn v2_missing_wedge_attenuates_z_preserves_x_and_dc() {
        let p = 32usize;
        let mut r = Rng(12345);
        // Pure Z cosine + DC offset: lies squarely inside missing wedge (angle = 90 deg)
        let mut vz = vec![0f32; p * p * p];
        let mut vx = vec![0f32; p * p * p];
        for z in 0..p {
            for y in 0..p {
                for x in 0..p {
                    let i = (z * p + y) * p + x;
                    vz[i] = 2.0 + (2.0 * std::f32::consts::PI * 4.0 * z as f32 / p as f32).cos();
                    vx[i] = 2.0 + (2.0 * std::f32::consts::PI * 4.0 * x as f32 / p as f32).cos();
                }
            }
        }
        apply_acquisition_degradation(&mut vz, p, Some(55.0), 0.0, false, &mut r);
        apply_acquisition_degradation(&mut vx, p, Some(55.0), 0.0, false, &mut r);
        let (mz, sz) = mean_std(&vz);
        let (mx, sx) = mean_std(&vx);
        assert!((mz - 2.0).abs() < 1e-3 && (mx - 2.0).abs() < 1e-3, "DC must be preserved: mz={mz} mx={mx}");
        assert!(sz < 0.15, "Z-wave should be attenuated by missing wedge, got std={sz}");
        assert!(sx > 0.65, "X-wave should survive missing wedge, got std={sx}");

        // Smoke-test sample_v2 with all features enabled
        let n = [40, 40, 40];
        let img: Vec<f32> = (0..n[0] * n[1] * n[2]).map(|i| (i % 11) as f32 * 0.1).collect();
        let lab: Vec<u8> = (0..n[0] * n[1] * n[2]).map(|i| if (i / 40) % 40 == 20 { MEM } else { BG }).collect();
        let cfg = AugmentV2Config::default();
        for _ in 0..4 {
            let (v, l) = sample_v2(&img, &lab, n, 32, &mut r, &cfg);
            assert_eq!(v.len(), 32 * 32 * 32);
            assert!(v.iter().all(|x| x.is_finite()));
            assert!(l.iter().all(|&x| x <= IGNORE));
        }
    }
}
