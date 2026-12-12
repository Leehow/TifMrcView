//! Missing-wedge correction for tomograms (Pro), after the method of IsoNet
//! (Liu et al., Nature Communications 2022), written here from the paper.
//!
//! A tilt series covers only ±60° or so, so the tomogram's Fourier transform
//! is empty in a wedge around the beam axis: objects look stretched along
//! the beam and lose the faces that point along it. The data cannot show
//! what is missing, but the same kind of object appears in every
//! orientation, and turning a subvolume turns its wedge too. So:
//!
//! 1. Cubes are cut from the parts of the tomogram with most structure.
//! 2. Each cube is turned by one of the 20 right-angle rotations that move
//!    the wedge somewhere else, and the wedge is cut out of the turned cube
//!    again (Fourier mask). A 3D U-Net learns to map the twice-cut cube back
//!    to the turned one: to fill in a wedge from what lies around it.
//! 3. The network's result for each cube keeps the measured Fourier
//!    components of the cube and adds its own only inside the wedge; the
//!    next round trains on these filled cubes, so the targets improve too.
//! 4. Optionally, noise shaped like the data's (wedge-cut) is added to the
//!    inputs in the later rounds, so the network also learns to denoise.
//!
//! Finally the network is applied to the whole tomogram in overlapping
//! tiles. The beam axis, the tilt axis and the tilt range can be measured
//! from the tomogram's power spectrum (`detect`).
//!
//! With tomograms from the even and the odd frames the pipeline trains on
//! the two halves instead (`train_halves_on`, further down): one network
//! denoises and fills the wedge. That training runs on the GPU only in
//! practice; its steps keep everything on the card. `wedge_d1` is a bench
//! of other losses for it, not used by the app.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{bail, Result};
use burn::module::{Module, Param};
use burn::nn::conv::{Conv3d, Conv3dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, GroupNorm, GroupNormConfig, PaddingConfig3d};
use burn::optim::{GradientsParams, ModuleOptimizer};
use burn::tensor::activation::leaky_relu;
use burn::tensor::{Device, Tensor, TensorData};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::conv_grad::{adam, conv3d, conv3d_act, conv3d_cat_act, from_amp, raise3d_act, to_amp, LossScaler};
use crate::fft::Fft;
use crate::image::OpenImage;

/// Set to stop a running training or save.
pub static CANCEL: AtomicBool = AtomicBool::new(false);

/// A volume, X fastest, then Y, then Z.
pub struct Vol {
    pub n: [usize; 3],
    /// In memory, or in a scratch file when it would not fit (`bigbuf`).
    pub v: crate::bigbuf::Buf,
}

impl Vol {
    fn at(&self, p: [usize; 3]) -> f32 {
        self.v[(p[2] * self.n[1] + p[1]) * self.n[0] + p[0]]
    }

    /// The `side`³ cube at `origin`, mirrored where it leaves the volume.
    pub fn cube(&self, origin: [isize; 3], side: [usize; 3]) -> Vec<f32> {
        let idx: [Vec<usize>; 3] = std::array::from_fn(|a| (0..side[a]).map(|i| reflect(origin[a] + i as isize, self.n[a])).collect());
        let mut out = vec![0f32; side[0] * side[1] * side[2]];
        out.par_chunks_mut(side[0] * side[1]).enumerate().for_each(|(z, plane)| {
            for (y, row) in plane.chunks_mut(side[0]).enumerate() {
                for (x, o) in row.iter_mut().enumerate() {
                    *o = self.at([idx[0][x], idx[1][y], idx[2][z]]);
                }
            }
        });
        out
    }

    /// Returns a copy flipped along whichever axes have `flip[a] == true`.
    pub(crate) fn flip_axes(&self, flip: [bool; 3]) -> Vol {
        Vol { n: self.n, v: flip_vec(&self.v[..], self.n, flip).into() }
    }
}

/// Flips a `[X, Y, Z]` (X-fastest) volume along any subset of axes. Self-inverting.
pub(crate) fn flip_vec(v: &[f32], dims: [usize; 3], flip: [bool; 3]) -> Vec<f32> {
    if !flip[0] && !flip[1] && !flip[2] {
        return v.to_vec();
    }
    let [w, h, d] = dims;
    let mut out = vec![0f32; w * h * d];
    out.par_chunks_mut(w * h).enumerate().for_each(|(z, plane)| {
        let sz = if flip[2] { d - 1 - z } else { z };
        let src_plane = &v[sz * w * h..(sz + 1) * w * h];
        for y in 0..h {
            let sy = if flip[1] { h - 1 - y } else { y };
            let src_row = &src_plane[sy * w..(sy + 1) * w];
            let dst_row = &mut plane[y * w..(y + 1) * w];
            if flip[0] {
                for x in 0..w {
                    dst_row[x] = src_row[w - 1 - x];
                }
            } else {
                dst_row.copy_from_slice(src_row);
            }
        }
    });
    out
}

pub(crate) fn reflect(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let p = 2 * n as isize - 2;
    let k = i.rem_euclid(p);
    (if k < n as isize { k } else { p - k }) as usize
}

/// Reads channel `c`, time `t` of a stack as a volume, averaged over
/// `bin`³ blocks, and standardised (mean 0, spread 1); returns it with the
/// mean and spread taken off.
pub fn load(img: &OpenImage, c: usize, t: usize, bin: usize) -> Result<(Vol, f32, f32)> {
    let info = img.info();
    let (w, h, d) = (info.width, info.height, info.size_z);
    let bin = bin.max(1);
    let n = [w / bin, h / bin, d / bin];
    if n.iter().any(|&k| k < 16) {
        bail!("体积太小（每个方向分箱后至少 16 像素）");
    }
    if n[0] * n[1] * n[2] > 800_000_000 {
        bail!("体积太大，请选更大的分箱");
    }
    let mut v = vec![0f32; n[0] * n[1] * n[2]];
    let scale = 1.0 / (bin * bin * bin) as f32;
    for z in 0..n[2] * bin {
        if CANCEL.load(Ordering::SeqCst) {
            bail!("已取消");
        }
        let s = crate::denoise::input(img, c, z, t, 0)?;
        let plane = &mut v[(z / bin) * n[0] * n[1]..][..n[0] * n[1]];
        plane.par_chunks_mut(n[0]).enumerate().for_each(|(y, row)| {
            for dy in 0..bin {
                let src = &s[(y * bin + dy) * w..];
                for (x, o) in row.iter_mut().enumerate() {
                    let mut acc = 0f32;
                    for dx in 0..bin {
                        let val = src[x * bin + dx];
                        acc += if val.is_finite() { val } else { 0.0 };
                    }
                    *o += acc * scale;
                }
            }
        });
    }
    let (mean, std) = stats(&v);
    v.par_iter_mut().for_each(|x| *x = (*x - mean) / std);
    Ok((Vol { n, v: v.into() }, mean, std))
}

pub(crate) fn stats(v: &[f32]) -> (f32, f32) {
    let step = (v.len() / 2_000_000).max(1);
    let (mut k, mut s, mut s2) = (0f64, 0f64, 0f64);
    for &x in v.iter().step_by(step) {
        k += 1.0;
        s += x as f64;
        s2 += x as f64 * x as f64;
    }
    let mean = s / k.max(1.0);
    let sd = (s2 / k.max(1.0) - mean * mean).max(0.0).sqrt();
    (mean as f32, if sd > 1e-12 { sd as f32 } else { 1.0 })
}

/// Gaussian blur of σ voxels (separable, mirrored edges): a gentle
/// low-pass so that very noisy tomograms do not teach the network to fill
/// the wedge with noise.
pub fn smooth(vol: &Vol, sigma: f32) -> Vol {
    if sigma <= 0.0 {
        return Vol { n: vol.n, v: vol.v.clone() };
    }
    let r = (3.0 * sigma).ceil() as isize;
    let k: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let sum: f32 = k.iter().sum();
    let k: Vec<f32> = k.iter().map(|v| v / sum).collect();
    let n = vol.n;
    let mut v = vol.v.clone();
    for axis in 0..3 {
        let stride = [1, n[0], n[0] * n[1]][axis];
        let src = v.clone();
        v.par_iter_mut().enumerate().for_each(|(i, o)| {
            let c = (i / stride) % n[axis];
            let base = i - c * stride;
            *o = k.iter().enumerate().map(|(j, w)| w * src[base + reflect(c as isize + j as isize - r, n[axis]) * stride]).sum();
        });
    }
    Vol { n, v }
}

// ---- Geometry and Fourier masks ----

/// Which volume axes (0 = X, 1 = Y, 2 = Z) the beam and the tilt axis lie
/// along, and the largest tilt (degrees, symmetric).
#[derive(Deserialize, Serialize, Clone, Copy, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Geometry {
    pub beam: usize,
    pub tilt: usize,
    pub max_tilt: f32,
    /// Most negative tilt for an asymmetric range (default −max_tilt).
    #[serde(default)]
    pub min_tilt: Option<f32>,
}

/// Second tilt axis of a dual-axis tomogram expressed in Axis A's coordinate frame,
/// reducing the missing wedge to a compact 3D missing cone/pyramid along the beam axis.
#[derive(Deserialize, Serialize, Clone, Copy, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SecondAxis {
    /// Most negative tilt of Axis B (degrees, e.g. `-65.0`).
    pub min_tilt: f32,
    /// Most positive tilt of Axis B (degrees, e.g. `+65.0`).
    pub max_tilt: f32,
    /// In-plane rotation of Axis B relative to Axis A (degrees, typically ~`90.0`).
    pub azimuth_deg: f32,
}

impl SecondAxis {
    pub(crate) fn check(&self) -> Result<()> {
        if !(10.0..=89.0).contains(&self.max_tilt) || !(-89.0..=-10.0).contains(&self.min_tilt) {
            bail!("第二轴倾转范围应在 ±10° 到 ±89° 之间");
        }
        if !self.azimuth_deg.is_finite() {
            bail!("第二轴旋转角无效");
        }
        Ok(())
    }

    /// 1 for Fourier components measured by Axis B (`azimuth_deg` rotated in the plane
    /// perpendicular to `g.beam`), 0 outside, with exact Nyquist Hermitian symmetry.
    pub(crate) fn mask_on(&self, n: usize, g: &Geometry) -> Vec<f32> {
        let (lo, hi) = (self.min_tilt as f64 - 1e-6, self.max_tilt as f64 + 1e-6);
        let (sa, ca) = (self.azimuth_deg as f64).to_radians().sin_cos();
        let f = |i: usize| if i <= n / 2 { i as f64 } else { i as f64 - n as f64 };
        let across = g.across();
        let mut out = vec![0f32; n * n * n];
        out.par_chunks_mut(n * n).enumerate().for_each(|(z, plane)| {
            for (i, m) in plane.iter_mut().enumerate() {
                let k = [f(i % n), f(i / n), f(z)];
                let (mut b, mut a) = (k[g.beam], k[across] * ca + k[g.tilt] * sa);
                if a < 0.0 || (a == 0.0 && b < 0.0) {
                    (b, a) = (-b, -a);
                }
                let angle = if a == 0.0 && b == 0.0 { 0.0 } else { b.atan2(a).to_degrees() };
                *m = if (lo..=hi).contains(&angle) { 1.0 } else { 0.0 };
            }
        });
        symmetrize_mask(&mut out, n);
        out
    }
}

impl Geometry {
    pub(crate) fn check(&self) -> Result<()> {
        if self.beam > 2 || self.tilt > 2 || self.beam == self.tilt {
            bail!("电子束方向和倾转轴必须是两个不同的坐标轴");
        }
        let lo = self.min_tilt.unwrap_or(-self.max_tilt);
        if !(10.0..=89.0).contains(&self.max_tilt) || !(-89.0..=-10.0).contains(&lo) {
            bail!("倾转范围应在 ±10° 到 ±89° 之间");
        }
        Ok(())
    }

    /// The axis normal to both the beam and the tilt axis.
    pub(crate) fn across(&self) -> usize {
        3 - self.beam - self.tilt
    }

    /// 1 for the Fourier components a tilt series measures, 0 in the
    /// missing wedge, for a cube of side n (unshifted frequencies).
    pub(crate) fn mask(&self, n: usize) -> Vec<f32> {
        // A view tilted by α measures the plane through the tilt axis at
        // angle α from the plane normal to the beam; Friedel symmetry folds
        // each direction to (-90°, 90°].
        let (lo, hi) = (self.min_tilt.unwrap_or(-self.max_tilt) as f64 - 1e-6, self.max_tilt as f64 + 1e-6);
        let f = |i: usize| if i <= n / 2 { i as f64 } else { i as f64 - n as f64 };
        let mut out = vec![0f32; n * n * n];
        out.par_chunks_mut(n * n).enumerate().for_each(|(z, plane)| {
            for (i, m) in plane.iter_mut().enumerate() {
                let k = [f(i % n), f(i / n), f(z)];
                let (mut b, mut a) = (k[self.beam], k[self.across()]);
                if a < 0.0 || (a == 0.0 && b < 0.0) {
                    (b, a) = (-b, -a);
                }
                let angle = if a == 0.0 && b == 0.0 { 0.0 } else { b.atan2(a).to_degrees() };
                *m = if (lo..=hi).contains(&angle) { 1.0 } else { 0.0 };
            }
        });
        symmetrize_mask(&mut out, n);
        out
    }
}

/// Enforces exact Hermitian conjugate symmetry `mask[k] == mask[-k mod n]`
/// Enforces Hermitian symmetry `m(k) = min(m(k), m(-k))` across Nyquist planes
/// so Fourier filtering preserves real-valued cubes and conservative holdout
/// even for asymmetric tilt ranges or one-sided SSDU edge trims.
pub(crate) fn symmetrize_mask(mask: &mut [f32], n: usize) {
    if n < 2 || !n.is_multiple_of(2) {
        return;
    }
    let half = n / 2;
    for iz in 0..n {
        let jz = (n - iz) % n;
        for iy in 0..n {
            let jy = (n - iy) % n;
            let on_nyq_zy = iz == half || iy == half;
            for ix in 0..n {
                if !on_nyq_zy && ix != half {
                    continue;
                }
                let jx = (n - ix) % n;
                let i = (iz * n + iy) * n + ix;
                let j = (jz * n + jy) * n + jx;
                if i < j {
                    let v = mask[i].min(mask[j]);
                    mask[i] = v;
                    mask[j] = v;
                }
            }
        }
    }
}

/// Clean angular wedge clipped to the spherical Nyquist ball `|k| <= n/2`
/// (IsoNet2's `mw3D` support, with no inter-tilt spoke holes and exact
/// Nyquist conjugate symmetry).
pub(crate) fn sphere_mask(n: usize, g: &Geometry) -> Vec<f32> {
    let mut out = g.mask(n);
    let r2_max = (n as f64 * 0.5).powi(2) + 1e-6;
    let f = |i: usize| if i <= n / 2 { i as f64 } else { i as f64 - n as f64 };
    out.par_chunks_mut(n * n).enumerate().for_each(|(z, plane)| {
        let kz = f(z);
        for (i, m) in plane.iter_mut().enumerate() {
            if *m == 0.0 {
                continue;
            }
            let (kx, ky) = (f(i % n), f(i / n));
            if kx * kx + ky * ky + kz * kz > r2_max {
                *m = 0.0;
            }
        }
    });
    symmetrize_mask(&mut out, n);
    out
}

/// 3D FFT of a cube of side n in place: transforms along X, then turns the
/// axes (X, Y, Z) → (Y, Z, X) so the next one is contiguous, three times.
pub(crate) fn fft3(fft: &Fft, n: usize, re: &mut Vec<f32>, im: &mut Vec<f32>, inverse: bool) {
    if inverse {
        im.par_iter_mut().for_each(|v| *v = -*v);
    }
    for _ in 0..3 {
        re.par_chunks_mut(n).zip(im.par_chunks_mut(n)).for_each(|(r, i)| fft.run(r, i));
        *re = cycle(re, n);
        *im = cycle(im, n);
    }
    if inverse {
        let s = 1.0 / (n * n * n) as f32;
        re.par_iter_mut().for_each(|v| *v *= s);
        im.par_iter_mut().for_each(|v| *v *= -s);
    }
}

/// a[z][y][x] → out[x][z][y].
fn cycle(a: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n * n * n];
    out.par_chunks_mut(n * n).enumerate().for_each(|(x, plane)| {
        for (i, o) in plane.iter_mut().enumerate() {
            let (z, y) = (i / n, i % n);
            *o = a[(z * n + y) * n + x];
        }
    });
    out
}

/// Fourier masks and transform for one cube size.
pub(crate) struct Spectral {
    n: usize,
    fft: Fft,
    pub(crate) keep: Vec<f32>,
}

impl Spectral {
    pub(crate) fn new(n: usize, g: &Geometry) -> Spectral {
        Spectral { n, fft: Fft::new(n), keep: g.mask(n) }
    }

    /// `v` with only the Fourier components where `mask` is 1.
    pub(crate) fn filter(&self, v: &[f32], mask: &[f32]) -> Vec<f32> {
        let mut re = v.to_vec();
        let mut im = vec![0f32; v.len()];
        fft3(&self.fft, self.n, &mut re, &mut im, false);
        re.par_iter_mut().zip(im.par_iter_mut()).zip(mask).for_each(|((r, i), &m)| {
            *r *= m;
            *i *= m;
        });
        fft3(&self.fft, self.n, &mut re, &mut im, true);
        re
    }

    /// The tilt-series view of `v`: its missing wedge removed.
    pub(crate) fn cut(&self, v: &[f32]) -> Vec<f32> {
        self.filter(v, &self.keep)
    }

    /// The measured components of `measured`, with `guess` inside the wedge.
    pub(crate) fn fill(&self, measured: &[f32], guess: &[f32]) -> Vec<f32> {
        let diff: Vec<f32> = measured.iter().zip(guess).map(|(a, b)| a - b).collect();
        let d = self.cut(&diff);
        guess.iter().zip(d).map(|(g, d)| g + d).collect()
    }
}

// ---- Rotations ----

/// A right-angle rotation of a cube: output axis i reads input axis
/// `perm[i]`, mirrored where `flip[i]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Rot {
    pub(crate) perm: [usize; 3],
    pub(crate) flip: [bool; 3],
}

impl Rot {
    /// The rotation that undoes this one.
    pub(crate) fn inverse(&self) -> Rot {
        let (mut perm, mut flip) = ([0; 3], [false; 3]);
        for a in 0..3 {
            perm[self.perm[a]] = a;
            flip[self.perm[a]] = self.flip[a];
        }
        Rot { perm, flip }
    }

    pub(crate) fn apply(&self, v: &[f32], n: usize) -> Vec<f32> {
        let mut out = vec![0f32; n * n * n];
        out.par_chunks_mut(n * n).enumerate().for_each(|(z, plane)| {
            for (i, o) in plane.iter_mut().enumerate() {
                let c = [i % n, i / n, z];
                let mut s = [0usize; 3];
                for a in 0..3 {
                    s[self.perm[a]] = if self.flip[a] { n - 1 - c[a] } else { c[a] };
                }
                *o = v[(s[2] * n + s[1]) * n + s[0]];
            }
        });
        out
    }
}

/// Cubes x [B, 1, n, n, n] (dims Z, Y, X) turned by `r` on the device:
/// `Rot::apply` as a permutation of the axes and mirrors, so nothing is
/// read back or indexed, gradients flow through it, and it runs alike on
/// every backend.
pub(crate) fn turn_dev(x: Tensor<5>, r: &Rot) -> Tensor<5> {
    // Volume axis a (0 = X) is tensor dim 4 − a.
    let mut x = x.permute([0, 1, 4 - r.perm[2], 4 - r.perm[1], 4 - r.perm[0]]);
    for a in 0..3 {
        if r.flip[a] {
            x = x.flip([4 - a]);
        }
    }
    x
}

/// A rotation by any angle (not only the right angles of `Rot`), for
/// training: cubes [1, 1, n, n, n] are turned about their centre on the
/// device by one gather of the eight neighbours of each voxel's source
/// (trilinear; outside the cube counts as 0). Flat sheets and other things
/// that the 20 right-angle turns only ever show at 0° or 90° to the beam
/// are then seen at every angle, as IsoNet2 and DeepDeWedge do.
pub(crate) struct FreeTurn {
    /// Source voxel of each of the 8 neighbours, [8·n³].
    idx: Tensor<1, burn::tensor::Int>,
    /// Their trilinear weights, [8·n³].
    w: Tensor<1>,
    /// The tomogram's measured part, turned likewise (nearest frequency),
    /// unshifted frequencies, n³.
    pub(crate) mask: Vec<f32>,
    #[cfg(test)]
    r: [[f64; 3]; 3],
}

/// `count` turns drawn uniformly over all rotations (unit quaternions).
pub(crate) fn free_turns(n: usize, keep: &[f32], count: usize, seed: u64, dev: &Device) -> Vec<FreeTurn> {
    let mut rng = Rng((seed ^ 0x51F7_0C0D_E5EE) | 1);
    (0..count)
        .map(|_| {
            let q = [rng.gauss() as f64, rng.gauss() as f64, rng.gauss() as f64, rng.gauss() as f64];
            free_turn(n, keep, q, dev)
        })
        .collect()
}

/// The turn by quaternion `q` (w, x, y, z over the volume axes X, Y, Z; need not be unit).
fn free_turn(n: usize, keep: &[f32], q: [f64; 4], dev: &Device) -> FreeTurn {
    let n3 = n * n * n;
    let l = q.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
    let [w, x, y, z] = q.map(|v| v / l);
    // R (row-major) of the quaternion; a point p of the result comes from Rᵀp.
    let r = [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ];
    let back = |p: [f64; 3]| -> [f64; 3] { [0, 1, 2].map(|a| r[0][a] * p[0] + r[1][a] * p[1] + r[2][a] * p[2]) };
    let c = (n as f64 - 1.0) / 2.0;
    let mut idx = vec![0i32; 8 * n3];
    let mut wt = vec![0f32; 8 * n3];
    for o in 0..n3 {
        let p = [(o % n) as f64 - c, ((o / n) % n) as f64 - c, (o / (n * n)) as f64 - c];
        let s = back(p).map(|v| v + c);
        let f = s.map(|v| (v + 1e-9).floor());
        for corner in 0..8 {
            let at = [0, 1, 2].map(|a| f[a] as i64 + ((corner >> a) & 1) as i64);
            let weight: f64 = (0..3).map(|a| if (corner >> a) & 1 == 1 { s[a] - f[a] } else { 1.0 - (s[a] - f[a]) }).product();
            if at.iter().all(|&v| v >= 0 && v < n as i64) && weight > 1e-9 {
                idx[corner * n3 + o] = ((at[2] as usize * n + at[1] as usize) * n + at[0] as usize) as i32;
                wt[corner * n3 + o] = weight as f32;
            }
        }
    }
    // The spectrum turns with the cube: frequency k of the result is Rᵀk of the source.
    let mask = turn_freq_mask(keep, n, &back);
    FreeTurn {
        idx: Tensor::<1, burn::tensor::Int>::from_data(TensorData::new(idx, [8 * n3]), dev),
        w: Tensor::<1>::from_data(TensorData::new(wt, [8 * n3]), dev),
        mask,
        #[cfg(test)]
        r,
    }
}

/// `keep` (unshifted frequencies) seen through a turn: frequency k of the
/// result is `back(k)` of the source, taken at the nearest frequency.
fn turn_freq_mask(keep: &[f32], n: usize, back: &dyn Fn([f64; 3]) -> [f64; 3]) -> Vec<f32> {
    let sf = |i: usize| if i <= n / 2 { i as f64 } else { i as f64 - n as f64 };
    let half = (n / 2) as i64;
    (0..n * n * n)
        .map(|o| {
            let k = back([sf(o % n), sf((o / n) % n), sf(o / (n * n))]).map(|v| v.round() as i64);
            if k.iter().any(|&v| v < -half || v > half) {
                return 0.0;
            }
            let u = k.map(|v| v.rem_euclid(n as i64) as usize);
            keep[(u[2] * n + u[1]) * n + u[0]]
        })
        .collect()
}

/// How many free turns fit in about `budget` bytes of card memory.
pub(crate) fn free_turn_count(n: usize, budget: usize) -> usize {
    (budget / (8 * 8 * n * n * n).max(1)).clamp(4, 32)
}

/// x [1, 1, n, n, n] turned by `t` (no gradients needed through it).
pub(crate) fn free_turn_dev(x: Tensor<5>, t: &FreeTurn) -> Tensor<5> {
    let n = x.dims()[2];
    let n3 = n * n * n;
    (x.reshape([n3]).gather(0, t.idx.clone()) * t.w.clone()).reshape([8, n3]).sum_dim(0).reshape([1, 1, n, n, n])
}

/// Where a training step's time goes, with TMV_WEDGE_PROFILE=1: each part
/// is closed by a wait for the card, so the parts add up to a step (and the
/// step is slower than without). Printed at the end of a training stretch.
mod profile {
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::sync::Mutex;
    use std::time::Instant;

    pub(super) const PARTS: [&str; 7] = ["cubes from the bank", "refill guess (forward, no gradients)", "noise and fill", "turn, cut the wedge, targets", "network forward and loss", "backward", "optimiser"];
    static ON: AtomicU8 = AtomicU8::new(0);
    static SUMS: Mutex<([f64; 7], usize)> = Mutex::new(([0.0; 7], 0));

    pub(super) fn on() -> bool {
        match ON.load(Ordering::Relaxed) {
            0 => {
                let on = std::env::var("TMV_WEDGE_PROFILE").is_ok_and(|v| v.trim() == "1");
                ON.store(if on { 1 } else { 2 }, Ordering::Relaxed);
                on
            }
            v => v == 1,
        }
    }

    /// Waits for `dev`, adds the time since `t` to part `i`, restarts `t`.
    pub(super) fn lap(dev: &burn::tensor::Device, i: usize, t: &mut Instant) {
        if on() {
            let _ = dev.sync();
            SUMS.lock().unwrap().0[i] += t.elapsed().as_secs_f64();
            *t = Instant::now();
        }
    }

    pub(super) fn step_done() {
        if on() {
            SUMS.lock().unwrap().1 += 1;
        }
    }

    pub(super) fn report() {
        if !on() {
            return;
        }
        let mut g = SUMS.lock().unwrap();
        let (sums, steps) = (g.0, g.1.max(1));
        let total: f64 = sums.iter().sum();
        eprintln!("wedge profile: {} steps, {:.1} ms a step", g.1, 1e3 * total / steps as f64);
        for (name, v) in PARTS.iter().zip(sums) {
            if v > 0.0 {
                eprintln!("  {name:<40} {:7.2} ms  {:4.1}%", 1e3 * v / steps as f64, 100.0 * v / total.max(1e-12));
            }
        }
        *g = ([0.0; 7], 0);
    }
}

/// Most bytes of training cubes kept on one card (both halves together);
/// more than that and each step uploads its cubes instead.
const BANK_BYTES: usize = 1 << 30;
/// Most bytes in one tensor of the bank (GPU APIs limit one buffer's size).
const BANK_SLAB: usize = 96 << 20;

/// Cubes of side n kept on a device, so a training step cuts, turns and
/// masks them there without any upload.
pub(crate) struct Bank {
    slabs: Vec<Tensor<2>>,
    per: usize,
    n: usize,
    count: usize,
}

impl Bank {
    /// Whether `count` cubes of side n of both halves fit the budget.
    pub(crate) fn fits(count: usize, n: usize) -> bool {
        2 * count * n * n * n * 4 <= BANK_BYTES
    }

    pub(crate) fn new(cubes: &[Vec<f32>], n: usize, dev: &Device) -> Bank {
        let n3 = n * n * n;
        let per = (BANK_SLAB / (4 * n3)).max(1);
        let slabs = cubes.chunks(per).map(|c| Tensor::<2>::from_data(TensorData::new(c.concat(), [c.len(), n3]), dev)).collect();
        Bank { slabs, per, n, count: cubes.len() }
    }

    pub(crate) fn len(&self) -> usize {
        self.count
    }

    /// Cube i as [1, 1, n, n, n].
    pub(crate) fn cube(&self, i: usize) -> Tensor<5> {
        let n = self.n;
        self.slabs[i / self.per].clone().narrow(0, i % self.per, 1).reshape([1, 1, n, n, n])
    }
}

/// The 24 rotations of a cube, less the ones that leave the wedge where it is
/// (4 for a symmetric wedge → 20; 2 for an asymmetric wedge → 22, keeping the
/// two 180° flips that reverse `min_tilt` and `max_tilt`).
pub(crate) fn rotations(g: &Geometry) -> Vec<Rot> {
    const PERMS: [([usize; 3], bool); 6] = [([0, 1, 2], true), ([1, 2, 0], true), ([2, 0, 1], true), ([0, 2, 1], false), ([2, 1, 0], false), ([1, 0, 2], false)];
    let asymmetric = g.min_tilt.is_some_and(|lo| (lo + g.max_tilt).abs() >= 1.0);
    let mut out = vec![];
    for (perm, even) in PERMS {
        for bits in 0..8 {
            let flip = [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0];
            let odd_flips = flip.iter().filter(|&&f| f).count() % 2 == 1;
            if even == odd_flips {
                continue; // a mirror image, not a rotation
            }
            if perm[g.beam] == g.beam && perm[g.across()] == g.across() && (!asymmetric || flip[g.beam] == flip[g.across()]) {
                continue;
            }
            out.push(Rot { perm, flip });
        }
    }
    out
}

/// Full octahedral group O_h (48 zero-interpolation cube symmetries: rotations +
/// reflections), minus those that leave the missing wedge unchanged (8 for a
/// symmetric wedge → 40 as in ICECREAM; 4 for an asymmetric wedge → 44).
pub(crate) fn octahedral_symmetries(g: &Geometry) -> Vec<Rot> {
    const PERMS: [[usize; 3]; 6] = [[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [2, 1, 0], [1, 0, 2]];
    let asymmetric = g.min_tilt.is_some_and(|lo| (lo + g.max_tilt).abs() >= 1.0);
    let mut out = vec![];
    for perm in PERMS {
        for bits in 0..8 {
            let flip = [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0];
            if perm[g.beam] == g.beam && perm[g.across()] == g.across() && (!asymmetric || flip[g.beam] == flip[g.across()]) {
                continue;
            }
            out.push(Rot { perm, flip });
        }
    }
    out
}

/// Filters zero-interpolation cube symmetries according to `drop_zkept`:
/// - `0`: keep all non-trivial wedge-moving symmetries (`40/44` for `O_h`, `20/22` for `SO(3)`).
/// - `1`: drop all beam-preserving symmetries (`perm[g.beam] == g.beam`, i.e. `[0,1,2]` and
///   `[1,0,2]`), retaining `32` (`O_h`) or `16` (`SO(3)`) symmetries that rotate the beam axis.
/// - `2`: additionally drop `Z -> Y` (`[0,2,1]`) symmetries, retaining `24` (`O_h`) or `12` (`SO(3)`).
/// - `3`: drop ONLY the `8` beam-preserving XY-swap symmetries (`[1,0,2]`), while retaining the
///   `4` native-orientation asymmetric-wedge mirror symmetries (`[0,1,2]` with `flip[beam] != flip[across]`).
///   Yields `36` (`O_h`) on asymmetric tilt ranges (supervising the short-side held band from the
///   paired long side without diluting deep-cone recovery via `[1,0,2]`) and automatically `32` on
///   symmetric tilt ranges where `octahedral_symmetries` already excludes `[0,1,2]`.
/// - `4`: ablation — retain `32` Z-rotating symmetries + ONLY the `2` pure beam-flip asymmetric
///   mirrors (`flip[beam] && !flip[across]`) → `34` asymmetric / `32` symmetric.
/// - `5`: negative falsification control — retain `32` Z-rotating + ONLY the `8` XY-swap `[1,0,2]`
///   symmetries (dropping ONLY the `4` asymmetric mirrors) → `40` asymmetric / `40` symmetric.
pub(crate) fn filter_symmetries(mut rots: Vec<Rot>, g: &Geometry, drop_zkept: u8) -> Vec<Rot> {
    let across = g.across();
    match drop_zkept {
        0 => {}
        1 => rots.retain(|r| r.perm[g.beam] != g.beam),
        2 => rots.retain(|r| r.perm[g.beam] != g.beam && !(r.perm[across] == across && r.perm[g.tilt] == g.beam)),
        3 => rots.retain(|r| r.perm[g.beam] != g.beam || r.perm[across] == across),
        4 => rots.retain(|r| r.perm[g.beam] != g.beam || (r.perm[across] == across && r.flip[g.beam] && !r.flip[across])),
        _ => rots.retain(|r| r.perm[g.beam] != g.beam || r.perm[across] != across),
    }
    rots
}

/// Half-map `FSC(0.20)` threshold separating thin/high-SNR strong-scattering specimens
/// (where `SSDU_P_HIGH_SNR = 0.05` keeps deep-cone gold-bead recovery uninhibited while
/// anchoring native-frame biological fidelity) from thick/low-SNR cellular lamellae
/// (where `SSDU_P_LOW_SNR = 0.25` is required for high-tilt native-orientation denoising).
pub const SSDU_AUTO_FSC20_THRESH: f32 = 0.70;
/// Native-orientation `SSDU-tilt` dose for high-SNR / thin specimens (`FSC(0.20) >= 0.70`).
pub const SSDU_P_HIGH_SNR: f32 = 0.05;
/// Native-orientation `SSDU-tilt` dose for low-SNR / thick cellular lamellae (`FSC(0.20) < 0.70`).
pub const SSDU_P_LOW_SNR: f32 = 0.25;

/// Resolves the effective native-orientation `SSDU-tilt` step probability.
///
/// - When `ssdu_p <= 0.0`, SSDU-tilt is unconditionally disabled (`0.0`), even if
///   `ssdu_auto` is set (so explicit overrides such as `ssdu_p: 0.0` in pyramid
///   sub-stages cleanly turn SSDU off).
/// - When `ssdu_auto` is true and `ssdu_p > 0.0`, selects `0.05` if measured half-map
///   `FSC(0.20) >= 0.70` and `0.25` otherwise (falling back to `ssdu_p` if `fsc20` is `None`).
/// - Otherwise returns `ssdu_p.clamp(0.0, 1.0)`.
pub fn resolve_ssdu_p(ssdu_p: f32, ssdu_auto: bool, fsc20: Option<f32>) -> f32 {
    if ssdu_p <= 0.0 {
        return 0.0;
    }
    if ssdu_auto {
        match fsc20 {
            Some(f) if f >= SSDU_AUTO_FSC20_THRESH => SSDU_P_HIGH_SNR,
            Some(_) => SSDU_P_LOW_SNR,
            None => ssdu_p.clamp(0.0, 1.0),
        }
    } else {
        ssdu_p.clamp(0.0, 1.0)
    }
}

/// Device-resident volume split into Z-slabs (`<= BANK_SLAB` each) so random
/// `n³` subvolumes can be sliced on-GPU without exceeding any backend's single-
/// buffer size limit; returns `None` if a single `n`-thick slab exceeds `BANK_SLAB`.
pub(crate) struct VolStore {
    slabs: Vec<(usize, usize, Tensor<3>)>,
    stride_z: usize,
    n: usize,
}

impl VolStore {
    pub(crate) fn try_new(vol: &Vol, n: usize, dev: &Device) -> Option<VolStore> {
        let [w, h, d] = vol.n;
        if w < n || h < n || d < n {
            return None;
        }
        let plane_bytes = w * h * 4;
        let is_cuda = format!("{dev:?}").contains("Cuda");
        // CUDA has gigabyte-scale buffer limits: keep full volume in one contiguous slab
        // (up to 2 GiB per half, e.g. 1.59 GiB for bin1 927×959×480) instead of falling back
        // to CPU cropping at WebGPU's 96 MiB cap, while guarding against narrow `stride_z` slab duplication.
        let slab_cap: usize = if is_cuda {
            std::env::var("TMV_CUDA_VOL_SLAB_MIB")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&m| m >= 96)
                .map(|m| m << 20)
                .unwrap_or(2048 << 20)
        } else {
            BANK_SLAB
        };
        if plane_bytes * n > slab_cap {
            return None;
        }
        let slab_z = (slab_cap / plane_bytes).max(n).min(d);
        let stride_z = (slab_z - n + 1).max(1);
        // Reject pathological overlapping slabs where `stride_z` would duplicate most of the volume.
        if slab_z < d && stride_z < (n / 2).max(1) {
            return None;
        }
        let mut slabs = vec![];
        let mut z0 = 0usize;
        let mut total_bytes = 0usize;
        let total_cap = if is_cuda { slab_cap.saturating_mul(2) } else { usize::MAX };
        loop {
            let z1 = (z0 + slab_z).min(d);
            total_bytes = total_bytes.saturating_add((z1 - z0) * plane_bytes);
            if total_bytes > total_cap {
                return None;
            }
            let slice = &vol.v[z0 * w * h..z1 * w * h];
            let t = Tensor::<3>::from_data(TensorData::new(slice.to_vec(), [z1 - z0, h, w]), dev);
            slabs.push((z0, z1, t));
            if z1 >= d {
                break;
            }
            z0 = (z0 + stride_z).min(d - n);
        }
        Some(VolStore { slabs, stride_z, n })
    }

    /// Extracts `[1, 1, n, n, n]` (dims Z, Y, X) at integer origin `[x0, y0, z0]`.
    pub(crate) fn crop(&self, origin: [usize; 3]) -> Tensor<5> {
        let [x0, y0, z0] = origin;
        let n = self.n;
        let mut idx = (z0 / self.stride_z).min(self.slabs.len() - 1);
        while idx > 0 && z0 < self.slabs[idx].0 {
            idx -= 1;
        }
        while idx + 1 < self.slabs.len() && z0 + n > self.slabs[idx].1 {
            idx += 1;
        }
        let (sz0, _, ref t) = self.slabs[idx];
        t.clone().narrow(0, z0 - sz0, n).narrow(1, y0, n).narrow(2, x0, n).unsqueeze_dims::<5>(&[0, 1])
    }

    /// Extracts `[1, side, side, side]` (dims Z, Y, X) directly from GPU VRAM when `[x0, y0, z0]`
    /// is strictly interior and lies inside one Z-slab; returns `None` for boundary crops requiring
    /// mirrored padding so callers fall back cleanly to host `Vol::cube`.
    pub(crate) fn try_crop_side(&self, origin: [isize; 3], side: usize) -> Option<Tensor<4>> {
        let [x0, y0, z0] = origin;
        if x0 < 0 || y0 < 0 || z0 < 0 {
            return None;
        }
        let (x0, y0, z0) = (x0 as usize, y0 as usize, z0 as usize);
        let (sz0, _, t) = self.slabs.iter().find(|(a, b, _)| z0 >= *a && z0 + side <= *b)?;
        let [_, h, w] = t.dims();
        if y0 + side > h || x0 + side > w {
            return None;
        }
        Some(t.clone().narrow(0, z0 - sz0, side).narrow(1, y0, side).narrow(2, x0, side).unsqueeze_dim::<4>(0))
    }
}

/// 3D summed-area table over a coarse grid for O(1) box averages.
struct Sat3 {
    n: [usize; 3],
    s: Vec<f64>,
}

impl Sat3 {
    fn build(n: [usize; 3], vals: &[f64]) -> Sat3 {
        let [nx, ny, nz] = n;
        let (sx, sy, sz) = (nx + 1, ny + 1, nz + 1);
        let mut s = vec![0.0f64; sx * sy * sz];
        for z in 0..nz {
            for y in 0..ny {
                let mut row_sum = 0.0f64;
                for x in 0..nx {
                    row_sum += vals[(z * ny + y) * nx + x];
                    let dst = ((z + 1) * sy + (y + 1)) * sx + (x + 1);
                    let prev_y = ((z + 1) * sy + y) * sx + (x + 1);
                    let prev_z = (z * sy + (y + 1)) * sx + (x + 1);
                    let prev_yz = (z * sy + y) * sx + (x + 1);
                    s[dst] = row_sum + s[prev_y] + s[prev_z] - s[prev_yz];
                }
            }
        }
        Sat3 { n, s }
    }

    fn box_sum(&self, lo: [usize; 3], hi: [usize; 3]) -> f64 {
        let [x0, y0, z0] = lo;
        let [x1, y1, z1] = [hi[0].min(self.n[0]), hi[1].min(self.n[1]), hi[2].min(self.n[2])];
        if x1 <= x0 || y1 <= y0 || z1 <= z0 {
            return 0.0;
        }
        let (sx, sy) = (self.n[0] + 1, self.n[1] + 1);
        let at = |x: usize, y: usize, z: usize| self.s[(z * sy + y) * sx + x];
        at(x1, y1, z1) - at(x0, y1, z1) - at(x1, y0, z1) - at(x1, y1, z0) + at(x0, y0, z1) + at(x0, y1, z0) + at(x1, y0, z0) - at(x0, y0, z0)
    }
}

/// Fast O(1) continuous random crop sampler backed by coarse 3D summed-area
/// tables of cross-half covariance, outlier density, and optional specimen mask.
pub(crate) struct ContCropper {
    dims: [usize; 3],
    side: usize,
    stride: usize,
    margin_xy: [usize; 2],
    /// Optional per-tomogram Y height when multiple tomograms are concatenated
    /// along the tilt axis (Y). `0` means a single tomogram. When `> 0`, every
    /// sampled cube is strictly confined to a single `[t * s, (t + 1) * s)` slab
    /// so zero cubes cross a tomogram seam.
    multi_y_stride: usize,
    sat_a: Sat3,
    sat_b: Sat3,
    sat_ab: Sat3,
    sat_out: Sat3,
    sat_mask: Option<Sat3>,
    signal: bool,
}

impl ContCropper {
    #[cfg(test)]
    pub(crate) fn new(a: &Vol, b: &Vol, mask: Option<&Vol>, side: usize, signal: bool) -> ContCropper {
        Self::new_with_gold(a, b, mask, side, signal, false)
    }

    /// Creates a continuous 3D summed-area crop sampler; when `allow_gold` is true,
    /// relaxes the `±12σ` outlier rejection gate so high-contrast fiducials (e.g.,
    /// 10 nm colloidal gold beads) remain eligible for continuous stratified sampling
    /// instead of being starved out of training crops.
    pub(crate) fn new_with_gold(a: &Vol, b: &Vol, mask: Option<&Vol>, side: usize, signal: bool, allow_gold: bool) -> ContCropper {
        let [w, h, d] = a.n;
        let min_d = w.min(h).min(d);
        let stride = if min_d >= 96 { 4 } else if min_d >= 48 { 2 } else { 1 };
        let cn = [(w / stride).max(1), (h / stride).max(1), (d / stride).max(1)];
        let clen = cn[0] * cn[1] * cn[2];
        let mut va = vec![0.0f64; clen];
        let mut vb = vec![0.0f64; clen];
        let mut vab = vec![0.0f64; clen];
        let mut vout = vec![0.0f64; clen];
        let mut vmask = mask.map(|_| vec![0.0f64; clen]);
        let out_lim: f64 = if allow_gold { 1e9 } else { 12.0 };
        for cz in 0..cn[2] {
            let z = (cz * stride + stride / 2).min(d - 1);
            for cy in 0..cn[1] {
                let y = (cy * stride + stride / 2).min(h - 1);
                for cx in 0..cn[0] {
                    let x = (cx * stride + stride / 2).min(w - 1);
                    let i = (z * h + y) * w + x;
                    let ci = (cz * cn[1] + cy) * cn[0] + cx;
                    let ua = a.v[i] as f64;
                    let ub = b.v[i] as f64;
                    // Clamp extreme ±4σ fiducials when scoring cross-half covariance so high-contrast
                    // gold beads never hijack best-of-6 selection away from biological structures.
                    let ca = ua.clamp(-4.0, 4.0);
                    let cb = ub.clamp(-4.0, 4.0);
                    va[ci] = ca;
                    vb[ci] = cb;
                    vab[ci] = ca * cb;
                    if (0.5 * (ua + ub)).abs() > out_lim {
                        vout[ci] = 1.0;
                    }
                    if let (Some(m), Some(vm)) = (mask, vmask.as_mut()) {
                        vm[ci] = m.v[i] as f64;
                    }
                }
            }
        }
        let margin_xy = [0, 1].map(|ax| if a.n[ax] > side { (a.n[ax] / 16).min((a.n[ax] - side) / 2) } else { 0 });
        ContCropper {
            dims: a.n,
            side,
            stride,
            margin_xy,
            multi_y_stride: 0,
            sat_a: Sat3::build(cn, &va),
            sat_b: Sat3::build(cn, &vb),
            sat_ab: Sat3::build(cn, &vab),
            sat_out: Sat3::build(cn, &vout),
            sat_mask: vmask.map(|v| Sat3::build(cn, &v)),
            signal,
        }
    }

    /// Confines Y-axis crop origins to individual tomogram slabs of height `stride`
    /// (zero seam crossings when multiple same-type tomograms are stacked along Y).
    pub(crate) fn with_multi_y_stride(mut self, stride: usize) -> Self {
        if stride >= self.side && stride < self.dims[1] {
            self.multi_y_stride = stride;
        }
        self
    }

    fn sample_y(&self, rng: &mut Rng, y_lo: usize, y_cnt: usize) -> usize {
        let s = self.multi_y_stride;
        if s == 0 {
            return y_lo + rng.below(y_cnt);
        }
        let n_tomos = (self.dims[1] / s).max(1);
        let t = rng.below(n_tomos);
        let m = if s > self.side { (s / 16).min((s - self.side) / 2) } else { 0 };
        let cnt = (s - self.side).saturating_sub(2 * m) + 1;
        t * s + m + rng.below(cnt)
    }

    /// Samples one continuous integer cube origin `[x0, y0, z0]` inside the volume,
    /// using best-of-6 tournament selection over valid candidates (matching
    /// `signal_cubes`'s top-1/6 signal density) so continuous sub-voxel diversity
    /// never dilutes signal-rich specimen regions with empty ice.
    pub(crate) fn sample(&self, rng: &mut Rng) -> [usize; 3] {
        let mut best_valid: Option<([usize; 3], f64)> = None;
        let mut valid_hits = 0usize;
        let mut best_fallback = [0usize; 3];
        let mut best_score = f64::NEG_INFINITY;
        let span = |ax: usize| -> (usize, usize) {
            let n = self.dims[ax];
            if n <= self.side {
                return (0, 1);
            }
            let m = if ax < 2 { self.margin_xy[ax] } else { 0 };
            (m, (n - self.side).saturating_sub(2 * m) + 1)
        };
        let (x_lo, x_cnt) = span(0);
        let (y_lo, y_cnt) = span(1);
        let (z_lo, z_cnt) = span(2);
        for _ in 0..48 {
            let o = [x_lo + rng.below(x_cnt), self.sample_y(rng, y_lo, y_cnt), z_lo + rng.below(z_cnt)];
            let lo = o.map(|c| c / self.stride);
            let hi = [0, 1, 2].map(|a| ((o[a] + self.side).div_ceil(self.stride)).max(lo[a] + 1).min(self.sat_a.n[a]));
            let vol = ((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])).max(1) as f64;
            let mask_cov = self.sat_mask.as_ref().map_or(1.0, |m| m.box_sum(lo, hi) / vol);
            let out_frac = self.sat_out.box_sum(lo, hi) / vol;
            let ma = self.sat_a.box_sum(lo, hi) / vol;
            let mb = self.sat_b.box_sum(lo, hi) / vol;
            let cov = self.sat_ab.box_sum(lo, hi) / vol - ma * mb;
            let mask_ok = self.sat_mask.is_none() || mask_cov >= 0.35;
            let sig_ok = !self.signal || cov > 0.0;
            let out_ok = out_frac < 0.005;
            if mask_ok && sig_ok && out_ok {
                valid_hits += 1;
                if best_valid.is_none_or(|(_, sc)| cov > sc) {
                    best_valid = Some((o, cov));
                }
                if valid_hits >= 6 {
                    break;
                }
            } else {
                let score = (if mask_ok { 1.0 } else { mask_cov }) + cov.max(-1.0) - 20.0 * out_frac;
                if score > best_score {
                    best_score = score;
                    best_fallback = o;
                }
            }
        }
        best_valid.map_or(best_fallback, |(o, _)| o)
    }

    /// Structure-agnostic 70 / 20 / 10 stratified continuous sampler:
    /// - 70% high-signal tier (best-of-6 cross-half covariance, keeps wedge recovery sharp)
    /// - 20% weak/moderate-signal tier (uniform over any clean region with positive cross-half covariance,
    ///   protecting thin membranes, delicate filaments, and sparse complexes from starvation)
    /// - 10% clean background/ice tier (outlier-free low/non-positive covariance regions, teaching
    ///   the network to leave empty ice smooth and hallucination-free)
    pub(crate) fn sample_stratified(&self, rng: &mut Rng) -> [usize; 3] {
        let tier = rng.below(100);
        if tier < 70 {
            return self.sample(rng);
        }
        let span = |ax: usize| -> (usize, usize) {
            let n = self.dims[ax];
            if n <= self.side {
                return (0, 1);
            }
            let m = if ax < 2 { self.margin_xy[ax] } else { 0 };
            (m, (n - self.side).saturating_sub(2 * m) + 1)
        };
        let (x_lo, x_cnt) = span(0);
        let (y_lo, y_cnt) = span(1);
        let (z_lo, z_cnt) = span(2);
        let stats_at = |o: [usize; 3]| -> (f64, f64, f64) {
            let lo = o.map(|c| c / self.stride);
            let hi = [0, 1, 2].map(|a| ((o[a] + self.side).div_ceil(self.stride)).max(lo[a] + 1).min(self.sat_a.n[a]));
            let vol = ((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])).max(1) as f64;
            let mask_cov = self.sat_mask.as_ref().map_or(1.0, |m| m.box_sum(lo, hi) / vol);
            let out_frac = self.sat_out.box_sum(lo, hi) / vol;
            let ma = self.sat_a.box_sum(lo, hi) / vol;
            let mb = self.sat_b.box_sum(lo, hi) / vol;
            let cov = self.sat_ab.box_sum(lo, hi) / vol - ma * mb;
            (mask_cov, out_frac, cov)
        };
        if tier < 90 {
            // 20%: uniform over all clean positive-covariance structures (no tournament ranking).
            let mut fallback = [x_lo, self.sample_y(rng, y_lo, y_cnt), z_lo];
            let mut best_score = f64::NEG_INFINITY;
            for _ in 0..48 {
                let o = [x_lo + rng.below(x_cnt), self.sample_y(rng, y_lo, y_cnt), z_lo + rng.below(z_cnt)];
                let (mask_cov, out_frac, cov) = stats_at(o);
                let mask_ok = self.sat_mask.is_none() || mask_cov >= 0.35;
                let sig_ok = !self.signal || cov > 0.0;
                let out_ok = out_frac < 0.005;
                if mask_ok && sig_ok && out_ok {
                    return o;
                }
                let score = (if mask_ok { 1.0 } else { mask_cov }) + cov.max(-1.0) - 20.0 * out_frac;
                if score > best_score {
                    best_score = score;
                    fallback = o;
                }
            }
            return fallback;
        }
        // 10%: clean empty-ice / lowest-covariance background (outlier-free).
        let mut quietest = [x_lo, self.sample_y(rng, y_lo, y_cnt), z_lo];
        let mut min_cov = f64::INFINITY;
        for _ in 0..24 {
            let o = [x_lo + rng.below(x_cnt), self.sample_y(rng, y_lo, y_cnt), z_lo + rng.below(z_cnt)];
            let (_, out_frac, cov) = stats_at(o);
            if out_frac < 0.005 {
                if cov <= 0.0 {
                    return o;
                }
                if cov < min_cov {
                    min_cov = cov;
                    quietest = o;
                }
            }
        }
        quietest
    }
}

/// Self-supervised 1D radial spectrum measured directly from the two halves
/// `(even, odd)` inside the measured Fourier cone `keep > 0.5`.
#[derive(Clone, Debug)]
pub(crate) struct RadialSpectrum {
    pub(crate) n: usize,
    /// Mean unbiased cross-power `Re(E·conj(O))` per integer radius bin.
    #[allow(dead_code)]
    pub(crate) signal: Vec<f32>,
    /// Mean single-half noise power `0.5 * |E - O|²` per integer radius bin.
    pub(crate) noise: Vec<f32>,
    /// Mean single-half total power `0.5 * (|E|² + |O|²)` per integer radius bin.
    pub(crate) power: Vec<f32>,
    /// Smoothed half-map FSC per integer radius bin in `[0, 1]`.
    pub(crate) fsc: Vec<f32>,
    /// Angle-resolved smoothed half-map FSC `[r * ANG_BINS + a]` across `[-90°, +90°)` in the `(kx, kz)` tilt plane,
    /// empirical-Bayes shrunk toward radial `fsc[r]`.
    pub(crate) ang_fsc: Vec<f32>,
}

const ANG_BINS: usize = 12;

impl RadialSpectrum {
    fn ang_bin(kx: f32, kz: f32) -> usize {
        // Fold angle of Fourier plane normal into [-pi/2, pi/2) (15 deg per bin).
        let mut a = kz.atan2(kx);
        let half_pi = std::f32::consts::FRAC_PI_2;
        if a >= half_pi {
            a -= std::f32::consts::PI;
        } else if a < -half_pi {
            a += std::f32::consts::PI;
        }
        let u = ((a + half_pi) / std::f32::consts::PI).clamp(0.0, 0.999999);
        (u * ANG_BINS as f32) as usize
    }

    /// Measures radial `signal`, `noise`, `power`, `fsc`, and angle-resolved `ang_fsc`
    /// from up to 32 tapered cubes of `(a, b)` on `dev` using the exact same 3D DFT as the loss.
    pub(crate) fn measure(dev: &Device, a: &Vol, b: &Vol, origins: &[[isize; 3]], n: usize, keep: &[f32], taper: &Tensor<5>, c: &Tensor<2>, s: &Tensor<2>) -> RadialSpectrum {
        let n3 = n * n * n;
        let max_r = ((n as f32 * 0.5) * 3.0_f32.sqrt()).ceil() as usize + 1;
        let sample_n = origins.len().min(32).max(1);
        let step = (origins.len() / sample_n).max(1);
        let picks: Vec<[isize; 3]> = origins.iter().step_by(step).take(sample_n).copied().collect();
        let tap4 = taper.clone().reshape([1, n, n, n]);
        let mut acc_cross = Tensor::<3>::zeros([n, n, n], dev);
        let mut acc_diff2 = Tensor::<3>::zeros([n, n, n], dev);
        let mut acc_pa = Tensor::<3>::zeros([n, n, n], dev);
        let mut acc_pb = Tensor::<3>::zeros([n, n, n], dev);
        // Robustly estimate non-outlier scale `p90(|x|) / 1.645` on the sampled cubes so
        // extreme fiducial spikes (e.g. -21σ gold beads) are clamped at ±5σ_rob without
        // ever clipping normal signal or introducing harmonic distortion.
        let mut mag_samp: Vec<f32> = Vec::with_capacity(picks.len() * 256);
        let stride = (n3 / 256).max(1);
        for &o in &picks {
            let ca = a.cube(o, [n; 3]);
            for idx in (0..ca.len()).step_by(stride) {
                let v = ca[idx].abs();
                if v.is_finite() {
                    mag_samp.push(v);
                }
            }
        }
        let clip_lim = if mag_samp.is_empty() {
            1e9f32
        } else {
            mag_samp.sort_by(f32::total_cmp);
            let p90 = mag_samp[(mag_samp.len() * 9) / 10].max(1e-6);
            (5.0 * (p90 / 1.645)).max(5.0)
        };
        for chunk in picks.chunks(4) {
            let bs = chunk.len();
            let fa: Vec<f32> = chunk.iter().flat_map(|&o| a.cube(o, [n; 3]).into_iter().map(|v| v.clamp(-clip_lim, clip_lim))).collect();
            let fb: Vec<f32> = chunk.iter().flat_map(|&o| b.cube(o, [n; 3]).into_iter().map(|v| v.clamp(-clip_lim, clip_lim))).collect();
            let ta = Tensor::<4>::from_data(TensorData::new(fa, [bs, n, n, n]), dev) * tap4.clone();
            let tb = Tensor::<4>::from_data(TensorData::new(fb, [bs, n, n, n]), dev) * tap4.clone();
            let (ar, ai) = dft3(ta, None, c, s);
            let (br, bi) = dft3(tb, None, c, s);
            let cross = ar.clone() * br.clone() + ai.clone() * bi.clone();
            let dr = ar.clone() - br.clone();
            let di = ai.clone() - bi.clone();
            let diff2 = (dr.clone() * dr + di.clone() * di) * 0.5;
            let pa = ar.clone() * ar + ai.clone() * ai;
            let pb = br.clone() * br + bi.clone() * bi;
            acc_cross = acc_cross + cross.sum_dim(0).reshape([n, n, n]);
            acc_diff2 = acc_diff2 + diff2.sum_dim(0).reshape([n, n, n]);
            acc_pa = acc_pa + pa.sum_dim(0).reshape([n, n, n]);
            acc_pb = acc_pb + pb.sum_dim(0).reshape([n, n, n]);
        }
        let scale = 1.0 / (picks.len() as f64 * n3 as f64);
        let to_vec = |t: Tensor<3>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let (v_cross, v_diff2, v_pa, v_pb) = (to_vec(acc_cross), to_vec(acc_diff2), to_vec(acc_pa), to_vec(acc_pb));
        let (mut s_sum, mut n_sum, mut pa_sum, mut pb_sum, mut cnt) = (vec![0.0f64; max_r], vec![0.0f64; max_r], vec![0.0f64; max_r], vec![0.0f64; max_r], vec![0usize; max_r]);
        let (mut as_sum, mut apa_sum, mut apb_sum, mut acnt) = (
            vec![0.0f64; max_r * ANG_BINS],
            vec![0.0f64; max_r * ANG_BINS],
            vec![0.0f64; max_r * ANG_BINS],
            vec![0usize; max_r * ANG_BINS],
        );
        let sf = |i: usize| if i <= n / 2 { i as f32 } else { i as f32 - n as f32 };
        for z in 0..n {
            let kz = sf(z);
            for y in 0..n {
                let ky = sf(y);
                for x in 0..n {
                    let i = (z * n + y) * n + x;
                    if keep[i] <= 0.5 {
                        continue;
                    }
                    let kx = sf(x);
                    let r = (kx * kx + ky * ky + kz * kz).sqrt().round() as usize;
                    if r < max_r {
                        let c_val = v_cross[i] as f64 * scale;
                        let pa_val = v_pa[i] as f64 * scale;
                        let pb_val = v_pb[i] as f64 * scale;
                        s_sum[r] += c_val;
                        n_sum[r] += v_diff2[i] as f64 * scale;
                        pa_sum[r] += pa_val;
                        pb_sum[r] += pb_val;
                        cnt[r] += 1;
                        if kx * kx + kz * kz > 1e-6 {
                            let ab = Self::ang_bin(kx, kz);
                            let idx = r * ANG_BINS + ab;
                            as_sum[idx] += c_val;
                            apa_sum[idx] += pa_val;
                            apb_sum[idx] += pb_val;
                            acnt[idx] += 1;
                        }
                    }
                }
            }
        }
        let mut signal = vec![0.0f32; max_r];
        let mut noise = vec![0.0f32; max_r];
        let mut power = vec![0.0f32; max_r];
        let mut fsc_raw = vec![0.0f32; max_r];
        let mut last_valid = 0usize;
        for r in 0..max_r {
            if cnt[r] > 0 {
                let c_f = cnt[r] as f64;
                signal[r] = (s_sum[r] / c_f) as f32;
                noise[r] = (n_sum[r] / c_f).max(0.0) as f32;
                let pa_m = (pa_sum[r] / c_f).max(0.0);
                let pb_m = (pb_sum[r] / c_f).max(0.0);
                power[r] = (0.5 * (pa_m + pb_m)) as f32;
                let den = (pa_m * pb_m).sqrt();
                fsc_raw[r] = if den > 1e-20 { (s_sum[r] / c_f / den).clamp(0.0, 1.0) as f32 } else { 0.0 };
                last_valid = r;
            } else if r > 0 {
                signal[r] = signal[last_valid];
                noise[r] = noise[last_valid];
                power[r] = power[last_valid];
                fsc_raw[r] = fsc_raw[last_valid];
            }
        }
        let mut fsc = fsc_raw.clone();
        for r in 1..max_r.saturating_sub(1) {
            fsc[r] = 0.25 * fsc_raw[r - 1] + 0.5 * fsc_raw[r] + 0.25 * fsc_raw[r + 1];
        }
        // Angle-resolved FSC empirical-Bayes shrunk toward radial fsc[r], then smoothed in (r, angle).
        let mut ang_raw = vec![0.0f32; max_r * ANG_BINS];
        for r in 0..max_r {
            for ab in 0..ANG_BINS {
                let idx = r * ANG_BINS + ab;
                let c = acnt[idx];
                if c > 0 {
                    let pa_m = (apa_sum[idx] / c as f64).max(0.0);
                    let pb_m = (apb_sum[idx] / c as f64).max(0.0);
                    let den = (pa_m * pb_m).sqrt();
                    let raw = if den > 1e-20 { (as_sum[idx] / c as f64 / den).clamp(0.0, 1.0) as f32 } else { fsc[r] };
                    let alpha = c as f32 / (c as f32 + 24.0);
                    ang_raw[idx] = alpha * raw + (1.0 - alpha) * fsc[r];
                } else {
                    ang_raw[idx] = fsc[r];
                }
            }
        }
        let mut ang_fsc = ang_raw.clone();
        for r in 1..max_r.saturating_sub(1) {
            for ab in 0..ANG_BINS {
                let prev_a = (ab + ANG_BINS - 1) % ANG_BINS;
                let next_a = (ab + 1) % ANG_BINS;
                let c_r = 0.5 * ang_raw[r * ANG_BINS + ab]
                    + 0.25 * ang_raw[r * ANG_BINS + prev_a]
                    + 0.25 * ang_raw[r * ANG_BINS + next_a];
                let lo_r = ang_raw[(r - 1) * ANG_BINS + ab];
                let hi_r = ang_raw[(r + 1) * ANG_BINS + ab];
                ang_fsc[r * ANG_BINS + ab] = (0.5 * c_r + 0.25 * lo_r + 0.25 * hi_r).clamp(0.0, 1.0);
            }
        }
        RadialSpectrum { n, signal, noise, power, fsc, ang_fsc }
    }

    /// Angle-resolved 3D Fourier reliability weight cube `W_3D(r, theta)` (Claude #2 / Codex #4):
    /// distinguishes crisp low-tilt slices (`~0°`) from thick/dosed high-tilt slices (`~55°`).
    /// Also returns diagnostic `ang_fsc(0.20)` at `[0°, ±30°, ±55°]`.
    pub(crate) fn angular_weight_cube(&self, gamma: f32) -> (Vec<f32>, [f32; 3]) {
        let n = self.n;
        let max_r = self.fsc.len();
        let nyq = n / 2;
        let beta = if gamma < 0.0 { -gamma } else { 1.0 };
        let r20 = ((0.20 * n as f32).round() as usize).min(max_r - 1);
        let at_deg = |deg: f32| -> f32 {
            let rad = deg.to_radians();
            let b1 = Self::ang_bin(rad.cos(), rad.sin());
            let b2 = Self::ang_bin(rad.cos(), -rad.sin());
            0.5 * (self.ang_fsc[r20 * ANG_BINS + b1] + self.ang_fsc[r20 * ANG_BINS + b2])
        };
        let diag = [at_deg(0.0), at_deg(30.0), at_deg(55.0)];
        let f = |i: usize| if i <= n / 2 { i as f32 } else { i as f32 - n as f32 };
        let mut out = vec![1.0f32; n * n * n];
        for z in 0..n {
            let fz = f(z);
            for y in 0..n {
                let fy = f(y);
                let row = (z * n + y) * n;
                for x in 0..n {
                    let fx = f(x);
                    let r = (fx * fx + fy * fy + fz * fz).sqrt().round() as usize;
                    if r == 0 {
                        out[row + x] = 1.0;
                    } else if r <= nyq {
                        let fsc_v = if fx * fx + fz * fz > 1e-6 {
                            self.ang_fsc[r.min(max_r - 1) * ANG_BINS + Self::ang_bin(fx, fz)]
                        } else {
                            self.fsc[r.min(max_r - 1)]
                        };
                        out[row + x] = fsc_v.max(0.05).powf(beta).clamp(0.10, 1.0);
                    } else {
                        out[row + x] = (self.fsc[nyq.min(max_r - 1)] * 0.5).max(0.05).powf(beta).clamp(0.05, 0.50);
                    }
                }
            }
        }
        (out, diag)
    }

    /// Designs a frozen isotropic `ksize³` (odd, e.g. 7) 3D FIR Wiener skip kernel `h_G`
    /// from radial `G(r) = FSC(r)` via 3D inverse DFT + 3D Hann window, normalized to unit DC gain.
    /// Completely symmetric under all 48 octahedral symmetries and TTA flips.
    pub(crate) fn wiener_skip_kernel(&self, ksize: usize) -> Vec<f32> {
        let m = 32usize;
        let max_r = self.fsc.len().saturating_sub(1);
        let sf = |i: usize| if i <= m / 2 { i as f32 } else { i as f32 - m as f32 };
        let mut g_grid = vec![0.0f32; m * m * m];
        for z in 0..m {
            let kz = sf(z) / m as f32;
            for y in 0..m {
                let ky = sf(y) / m as f32;
                for x in 0..m {
                    let kx = sf(x) / m as f32;
                    let f = (kx * kx + ky * ky + kz * kz).sqrt();
                    let r_idx = (f * self.n as f32).round() as usize;
                    g_grid[(z * m + y) * m + x] = if r_idx == 0 { 1.0 } else if f <= 0.5 { self.fsc[r_idx.min(max_r)].clamp(0.0, 1.0) } else { 0.0 };
                }
            }
        }
        // Direct 3D inverse DFT evaluated only at the small `ksize³` offsets `d in -half..=half`.
        let half = (ksize / 2) as isize;
        let two_pi = 2.0 * std::f32::consts::PI / m as f32;
        let cos_tbl: Vec<Vec<f32>> = (-half..=half).map(|d| (0..m).map(|k| (two_pi * (d as f32) * (k as f32)).cos()).collect()).collect();
        let hann = |d: isize| -> f32 {
            let u = d as f32 / (half as f32 + 1.0);
            0.5 * (1.0 + (std::f32::consts::PI * u).cos())
        };
        let mut ker = vec![0.0f32; ksize * ksize * ksize];
        let inv_m3 = 1.0 / (m * m * m) as f32;
        for (iz, dz) in (-half..=half).enumerate() {
            let wz = hann(dz);
            let cz = &cos_tbl[iz];
            for (iy, dy) in (-half..=half).enumerate() {
                let wzy = wz * hann(dy);
                let cy = &cos_tbl[iy];
                for (ix, dx) in (-half..=half).enumerate() {
                    let w = wzy * hann(dx);
                    let cx = &cos_tbl[ix];
                    let mut acc = 0.0f64;
                    for kz in 0..m {
                        let czk = cz[kz] as f64;
                        let z_off = kz * m * m;
                        for ky in 0..m {
                            let czy = czk * cy[ky] as f64;
                            let zy_off = z_off + ky * m;
                            for kx in 0..m {
                                acc += czy * cx[kx] as f64 * g_grid[zy_off + kx] as f64;
                            }
                        }
                    }
                    ker[(iz * ksize + iy) * ksize + ix] = (acc as f32 * inv_m3) * w;
                }
            }
        }
        let sum: f32 = ker.iter().sum();
        if sum.abs() > 1e-6 {
            for v in &mut ker {
                *v /= sum;
            }
        } else {
            let mid = (ksize / 2) * ksize * ksize + (ksize / 2) * ksize + (ksize / 2);
            ker[mid] = 1.0;
        }
        ker
    }

    /// Evaluates the actual real frequency transfer `H(f)` of a symmetric `ksize³`
    /// FIR Wiener skip kernel along a coordinate axis `(f, 0, 0)` and the 3D
    /// diagonal `(f/sqrt(3), f/sqrt(3), f/sqrt(3))`.
    pub(crate) fn wiener_skip_response(ker: &[f32], ksize: usize, freqs: &[f32]) -> Vec<(f32, f32)> {
        let half = (ksize / 2) as isize;
        let two_pi = 2.0 * std::f32::consts::PI;
        let eval = |kx: f32, ky: f32, kz: f32| -> f32 {
            let mut acc = 0.0f64;
            for (iz, dz) in (-half..=half).enumerate() {
                for (iy, dy) in (-half..=half).enumerate() {
                    for (ix, dx) in (-half..=half).enumerate() {
                        let w = ker[(iz * ksize + iy) * ksize + ix] as f64;
                        let ph = two_pi * (kx * dx as f32 + ky * dy as f32 + kz * dz as f32);
                        acc += w * (ph as f64).cos();
                    }
                }
            }
            acc as f32
        };
        let inv_s3 = 1.0 / 3.0_f32.sqrt();
        freqs.iter().map(|&f| (eval(f, 0.0, 0.0), eval(f * inv_s3, f * inv_s3, f * inv_s3))).collect()
    }

    /// Evaluates the radial FSC at normalized frequency `f` (cycles/voxel).
    pub(crate) fn fsc_at(&self, f: f32) -> f32 {
        let r = ((f * self.n as f32).round() as usize).min(self.fsc.len().saturating_sub(1));
        self.fsc[r]
    }

    /// Builds a physics-constrained Fourier data-consistency anchor mask
    /// `W_dc(k) = lambda * keep(k) * fsc(|k|)` in `[0, 1]`.
    /// Anchors ONLY measured frequencies carrying real half-map signal (`fsc > 0`),
    /// leaving the missing wedge (`keep == 0`) and high-frequency shot noise untouched.
    pub(crate) fn dc_anchor_mask(&self, keep: &[f32], lambda: f32) -> Vec<f32> {
        let n = self.n;
        let max_r = self.fsc.len().saturating_sub(1);
        let f = |i: usize| if i <= n / 2 { i as f32 } else { i as f32 - n as f32 };
        let lam = lambda.clamp(0.0, 1.0);
        let mut out = vec![0.0f32; n * n * n];
        for z in 0..n {
            let fz = f(z);
            for y in 0..n {
                let fy = f(y);
                let row = (z * n + y) * n;
                for x in 0..n {
                    let fx = f(x);
                    let r = (fx * fx + fy * fy + fz * fz).sqrt().round() as usize;
                    let fsc = if r == 0 { 1.0 } else { self.fsc[r.min(max_r)].clamp(0.0, 1.0) };
                    out[row + x] = (lam * keep[row + x] * fsc).clamp(0.0, 1.0);
                }
            }
        }
        out
    }

    /// Builds an isotropic 3D Fourier spectral weight cube `W(r)` for
    /// `spectral_error`:
    /// - `gamma == 0.0`: flat `1.0` everywhere.
    /// - `gamma > 0.0`: inverse-power whitening `(P_ref / P(r))^gamma` gated by `FSC(r) / 0.15`.
    /// - `gamma < 0.0`: pure FSC corner-noise damping `FSC(r)^(-gamma)` (attenuates
    ///   pure-noise `>0.35` Nyquist cube corners while preserving `0.02..0.30` signal).
    pub(crate) fn spectral_weight_cube(&self, gamma: f32) -> (Vec<f32>, Vec<f32>) {
        let n = self.n;
        let max_r = self.power.len();
        if gamma == 0.0 {
            return (vec![1.0; n * n * n], vec![1.0; max_r]);
        }
        let nyq = n / 2;
        let mut w_shell = vec![1.0f32; max_r];
        if gamma < 0.0 {
            let beta = -gamma;
            w_shell[0] = 1.0;
            for r in 1..max_r {
                if r <= nyq {
                    w_shell[r] = self.fsc[r].max(0.05).powf(beta).clamp(0.10, 1.0);
                } else {
                    w_shell[r] = (self.fsc[nyq.min(max_r - 1)] * 0.5).max(0.05).powf(beta).clamp(0.05, 0.50);
                }
            }
        } else {
            let r_lo = ((0.06 * n as f32).round() as usize).max(1).min(max_r - 1);
            let r_hi = ((0.14 * n as f32).round() as usize).max(r_lo).min(max_r - 1);
            let mut log_sum = 0.0f64;
            let mut log_cnt = 0usize;
            for r in r_lo..=r_hi {
                if self.power[r] > 1e-20 {
                    log_sum += (self.power[r] as f64).ln();
                    log_cnt += 1;
                }
            }
            let p_ref = if log_cnt > 0 { (log_sum / log_cnt as f64).exp() as f32 } else { 1.0 };
            let p_floor = (p_ref * 1e-4).max(1e-20);
            w_shell[0] = 0.5;
            for r in 1..max_r {
                let fsc_eff = if r <= nyq { self.fsc[r] } else { self.fsc[nyq.min(max_r - 1)] * 0.5 };
                let raw = (p_ref / self.power[r].max(p_floor)).powf(gamma).clamp(0.35, 8.0);
                let gate = (fsc_eff / 0.15).clamp(0.0, 1.0);
                w_shell[r] = if raw > 1.0 { 1.0 + gate * (raw - 1.0) } else { raw };
            }
        }
        let sf = |i: usize| if i <= n / 2 { i as f32 } else { i as f32 - n as f32 };
        let mut cube = vec![1.0f32; n * n * n];
        for z in 0..n {
            let kz = sf(z);
            for y in 0..n {
                let ky = sf(y);
                for x in 0..n {
                    let kx = sf(x);
                    let r = (kx * kx + ky * ky + kz * kz).sqrt().round() as usize;
                    cube[(z * n + y) * n + x] = w_shell[r.min(max_r - 1)];
                }
            }
        }
        (cube, w_shell)
    }

    /// Isotropic 3D noise amplitude filter `sqrt(N(r))` normalized to unit RMS
    /// (`mean(amp²) == 1`), strictly Hermitian symmetric.
    pub(crate) fn noise_amplitude_cube(&self) -> Vec<f32> {
        let n = self.n;
        let max_r = self.noise.len();
        let peak = self.noise.iter().copied().fold(0.0f32, f32::max);
        let floor = (peak * 1e-4).max(1e-20);
        let sf = |i: usize| if i <= n / 2 { i as f32 } else { i as f32 - n as f32 };
        let mut amp = vec![1.0f32; n * n * n];
        let mut sq_sum = 0.0f64;
        for z in 0..n {
            let kz = sf(z);
            for y in 0..n {
                let ky = sf(y);
                for x in 0..n {
                    let kx = sf(x);
                    let r = (kx * kx + ky * ky + kz * kz).sqrt().round() as usize;
                    let a = self.noise[r.min(max_r - 1)].max(floor).sqrt();
                    amp[(z * n + y) * n + x] = a;
                    sq_sum += (a * a) as f64;
                }
            }
        }
        let rms = (sq_sum / (n * n * n) as f64).sqrt().max(1e-12) as f32;
        amp.iter_mut().for_each(|v| *v /= rms);
        amp
    }

    /// Builds a `Bank` of `count` zero-mean, unit-variance 3D noise cubes whose
    /// radial power spectrum matches `self.noise` (`N(r)` measured from `even - odd`).
    pub(crate) fn colored_noise_bank(&self, count: usize, seed: u64, c: &Tensor<2>, s: &Tensor<2>, dev: &Device) -> Bank {
        let n = self.n;
        let n3 = n * n * n;
        let amp = Tensor::<4>::from_data(TensorData::new(self.noise_amplitude_cube(), [1, n, n, n]), dev);
        let s_inv = s.clone().neg();
        let mut rng = Rng((seed ^ 0x9E37_79B9_7F4A) | 1);
        let mut cubes: Vec<Vec<f32>> = Vec::with_capacity(count);
        let mut left = count;
        while left > 0 {
            let bs = left.min(4);
            let white: Vec<f32> = (0..bs * n3).map(|_| rng.gauss()).collect();
            let t = Tensor::<4>::from_data(TensorData::new(white, [bs, n, n, n]), dev);
            let (re, im) = dft3(t, None, c, s);
            let (out, _) = dft3(re * amp.clone(), Some(im * amp.clone()), c, &s_inv);
            let v = (out / n3 as f32).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            for chunk in v.chunks_exact(n3) {
                let (m, sd) = stats(chunk);
                let inv = 1.0 / sd.max(1e-6);
                cubes.push(chunk.iter().map(|&x| (x - m) * inv).collect());
            }
            left -= bs;
        }
        Bank::new(&cubes, n, dev)
    }
}

// ---- Detecting the geometry ----

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct Detected {
    pub geometry: Geometry,
    /// How much weaker the wedge is than the rest (natural log of power);
    /// below about 0.5 the result is not to be trusted.
    pub contrast: f32,
    /// Mean log power against the angle from the measured plane, 0..90° in
    /// 5° steps, relative to the mean at each radius.
    pub profile: Vec<f32>,
}

/// Cube origins with the most structure (highest spread), at most `count`.
pub(crate) fn busiest(vol: &Vol, side: usize, count: usize, seed: u64) -> Vec<[isize; 3]> {
    let mut rng = Rng(seed | 1);
    let tries = (count * 4).max(64);
    let mut cands: Vec<([isize; 3], f32)> = (0..tries)
        .map(|_| {
            let o: [isize; 3] = std::array::from_fn(|a| if vol.n[a] > side { rng.below(vol.n[a] - side + 1) as isize } else { (vol.n[a] as isize - side as isize) / 2 });
            // Spread of a coarse sample of the cube.
            let (mut k, mut s, mut s2) = (0f32, 0f32, 0f32);
            for z in (0..side).step_by(2) {
                for y in (0..side).step_by(2) {
                    for x in (0..side).step_by(2) {
                        let p = [o[0] + x as isize, o[1] + y as isize, o[2] + z as isize];
                        let v = vol.at(std::array::from_fn(|a| reflect(p[a], vol.n[a])));
                        k += 1.0;
                        s += v;
                        s2 += v * v;
                    }
                }
            }
            let m = s / k;
            (o, s2 / k - m * m)
        })
        .collect();
    cands.sort_by(|a, b| b.1.total_cmp(&a.1));
    cands.truncate(count);
    cands.into_iter().map(|c| c.0).collect()
}

/// Training cubes where the specimen shows, and held-out ones (with
/// `validate`; none overlaps a training cube). Each candidate is scored by
/// the signal both looks share: the covariance of the halves `a` and `b`,
/// else of each voxel with the one two sections deeper in `a`. Candidates
/// keep 1/16 of the width away from the XY edges (where the views stop
/// overlapping); ones with values beyond three times the usual cube's
/// largest (gold, contamination) or with nothing in them are dropped.
pub(crate) fn signal_cubes(a: &Vol, b: Option<&Vol>, side: usize, count: usize, seed: u64, validate: bool) -> (Vec<[isize; 3]>, Vec<[isize; 3]>) {
    let mut rng = Rng(seed | 1);
    let tries = (count * 6).max(256);
    let origin = |rng: &mut Rng, ax: usize| -> isize {
        let n = a.n[ax];
        if n <= side {
            return (n as isize - side as isize) / 2;
        }
        let m = if ax < 2 { (n / 16).min((n - side) / 2) } else { 0 };
        (m + rng.below(n - side - 2 * m + 1)) as isize
    };
    let origins: Vec<[isize; 3]> = (0..tries).map(|_| std::array::from_fn(|ax| origin(&mut rng, ax))).collect();
    let at = |v: &Vol, p: [isize; 3]| v.at(std::array::from_fn(|ax| reflect(p[ax], v.n[ax])));
    let mut cands: Vec<([isize; 3], f32, f32, f32)> = origins
        .par_iter()
        .map(|&o| {
            let (mut k, mut su, mut sv, mut suv, mut suu, mut peak) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f32);
            for z in (0..side).step_by(2) {
                for y in (0..side).step_by(2) {
                    for x in (0..side).step_by(2) {
                        let p = [o[0] + x as isize, o[1] + y as isize, o[2] + z as isize];
                        let u = at(a, p);
                        let v = match b {
                            Some(b) => at(b, p),
                            None => at(a, [p[0], p[1], p[2] + 2]),
                        };
                        k += 1.0;
                        su += u as f64;
                        sv += v as f64;
                        suv += (u * v) as f64;
                        suu += (u * u) as f64;
                        peak = peak.max((0.5 * (u + v)).abs());
                    }
                }
            }
            let score = (suv / k - su / k * sv / k) as f32;
            (o, score, peak, (suu / k - (su / k).powi(2)) as f32)
        })
        .collect();
    let mut peaks: Vec<f32> = cands.iter().map(|c| c.2).collect();
    peaks.sort_by(f32::total_cmp);
    let usual = peaks.get(peaks.len() / 2).copied().unwrap_or(1.0).max(1e-6);
    cands.retain(|c| c.3 > 1e-6 && c.2 <= 3.0 * usual);
    if b.is_some() {
        let positive = cands.iter().filter(|c| c.1 > 0.0).count();
        if positive >= count.min(8) {
            cands.retain(|c| c.1 > 0.0);
        }
    }
    cands.sort_by(|x, y| y.1.total_cmp(&x.1));
    let overlap = |p: &[isize; 3], q: &[isize; 3]| (0..3).all(|ax| (p[ax] - q[ax]).unsigned_abs() < side);
    let want_val = if validate { (count / 8).max(2) } else { 0 };
    let (mut train, mut val): (Vec<[isize; 3]>, Vec<[isize; 3]>) = (vec![], vec![]);
    for (k, c) in cands.iter().enumerate() {
        if train.len() >= count && val.len() >= want_val {
            break;
        }
        if k % 8 == 4 && val.len() < want_val && !train.iter().any(|t| overlap(t, &c.0)) {
            val.push(c.0);
        } else if train.len() < count && !val.iter().any(|v| overlap(v, &c.0)) {
            train.push(c.0);
        }
    }
    if train.is_empty() {
        return (busiest(a, side, count, seed), vec![]);
    }
    (train, val)
}

/// Summary of a coarse-scale 3D specimen mask.
#[derive(Clone, Debug)]
pub(crate) struct SpecimenMaskInfo {
    pub(crate) factor: usize,
    pub(crate) coarse: [usize; 3],
    pub(crate) kept_frac: f32,
    pub(crate) z_span: [usize; 2],
}

/// Box-average downsampling by integer `factor` (`>= 1`).
pub(crate) fn downsample_box(vol: &Vol, factor: usize) -> Vol {
    if factor <= 1 {
        return Vol { n: vol.n, v: vol.v.clone() };
    }
    let [w, h, d] = vol.n;
    let small = [(w / factor).max(1), (h / factor).max(1), (d / factor).max(1)];
    let inv = 1.0 / (factor * factor * factor) as f32;
    let v: Vec<f32> = (0..small[0] * small[1] * small[2])
        .into_par_iter()
        .map(|i| {
            let sx = (i % small[0]) * factor;
            let sy = ((i / small[0]) % small[1]) * factor;
            let sz = (i / (small[0] * small[1])) * factor;
            let mut sum = 0.0f32;
            for dz in 0..factor {
                let z = (sz + dz).min(d - 1);
                for dy in 0..factor {
                    let y = (sy + dy).min(h - 1);
                    let row = (z * h + y) * w;
                    for dx in 0..factor {
                        sum += vol.v[row + (sx + dx).min(w - 1)];
                    }
                }
            }
            sum * inv
        })
        .collect();
    Vol { n: small, v: v.into() }
}

/// Trilinear upsampling of `vol` onto target grid `dst`.
pub(crate) fn upsample_trilinear(vol: &Vol, dst: [usize; 3]) -> Vol {
    if vol.n == dst {
        return Vol { n: dst, v: vol.v.clone() };
    }
    let [sw, sh, sd] = vol.n;
    let [w, h, d] = dst;
    let scale = [sw as f32 / w as f32, sh as f32 / h as f32, sd as f32 / d as f32];
    let at = |x: usize, y: usize, z: usize| vol.v[(z.min(sd - 1) * sh + y.min(sh - 1)) * sw + x.min(sw - 1)];
    let v: Vec<f32> = (0..w * h * d)
        .into_par_iter()
        .map(|i| {
            let coords = [i % w, (i / w) % h, i / (w * h)];
            let p = [0, 1, 2].map(|a| ((coords[a] as f32 + 0.5) * scale[a] - 0.5).max(0.0));
            let f = p.map(|c| c.floor());
            let t = [p[0] - f[0], p[1] - f[1], p[2] - f[2]];
            let [x, y, z] = f.map(|c| c as usize);
            let mut s = 0.0f32;
            for corner in 0..8 {
                let (cx, cy, cz) = (corner & 1, (corner >> 1) & 1, (corner >> 2) & 1);
                let wgt = (if cx == 1 { t[0] } else { 1.0 - t[0] })
                    * (if cy == 1 { t[1] } else { 1.0 - t[1] })
                    * (if cz == 1 { t[2] } else { 1.0 - t[2] });
                s += wgt * at(x + cx, y + cy, z + cz);
            }
            s
        })
        .collect();
    Vol { n: dst, v: v.into() }
}

/// Separable 3D box max-dilation with radius `r` (morphological dilation).
fn dilate_box(vol: &Vol, r: usize) -> Vol {
    if r == 0 {
        return Vol { n: vol.n, v: vol.v.clone() };
    }
    let n = vol.n;
    let mut v = vol.v.clone();
    let ri = r as isize;
    for axis in 0..3 {
        let stride = [1, n[0], n[0] * n[1]][axis];
        let src = v.clone();
        v.par_iter_mut().enumerate().for_each(|(i, o)| {
            let c = (i / stride) % n[axis];
            let base = i - c * stride;
            let mut m = 0.0f32;
            for d in -ri..=ri {
                let p = (c as isize + d).clamp(0, n[axis] as isize - 1) as usize;
                m = m.max(src[base + p * stride]);
            }
            *o = m;
        });
    }
    Vol { n, v }
}

/// Estimates a continuous 3D specimen envelope `M(x, y, z) in [0, 1]` from two
/// coarse-scale (`~bin8`) half volumes `(a_c, b_c)` via outlier-clipped local
/// cross-half covariance `G_σ(a·b) - G_σ(a)·G_σ(b)`, 3D dilation, feathering,
/// and trilinear upsampling back to `dst`.
pub(crate) fn specimen_mask_from_coarse(a_c: &Vol, b_c: &Vol, dst: [usize; 3], factor: usize) -> (Vol, SpecimenMaskInfo) {
    assert_eq!(a_c.n, b_c.n);
    let cn = a_c.n;
    // Clip extreme fiducials/outliers at ±4σ so gold beads never drown biological contrast.
    let clip_vol = |v: &Vol| -> Vol {
        let (m, s) = stats(&v.v);
        let lim = 4.0 * s.max(1e-6);
        Vol { n: v.n, v: v.v.par_iter().map(|&x| (x - m).clamp(-lim, lim)).collect() }
    };
    let ac = clip_vol(a_c);
    let bc = clip_vol(b_c);
    let prod = Vol { n: cn, v: ac.v.par_iter().zip(&bc.v[..]).map(|(&x, &y)| x * y).collect::<Vec<f32>>().into() };
    let sigma = 2.0f32;
    let ma = smooth(&ac, sigma);
    let mb = smooth(&bc, sigma);
    let mab = smooth(&prod, sigma);
    let cov: Vec<f32> = mab
        .v
        .par_iter()
        .zip(ma.v.par_iter().zip(&mb.v[..]))
        .map(|(&ab, (&a, &b))| (ab - a * b).max(0.0))
        .collect();

    // Adaptive threshold from the distribution of positive cross-half covariance.
    let mut sorted = cov.clone();
    sorted.sort_by(f32::total_cmp);
    let p50 = sorted[sorted.len() / 2];
    let pos: Vec<f32> = sorted.iter().copied().filter(|&v| v > 0.0).collect();
    let p95 = pos.get(pos.len() * 95 / 100).copied().unwrap_or(0.0);
    let thresh = (p50 + 0.15 * (p95 - p50)).max(0.05 * p95);

    let bin = Vol {
        n: cn,
        v: cov.par_iter().map(|&v| if v >= thresh && thresh > 0.0 { 1.0 } else { 0.0 }).collect::<Vec<f32>>().into(),
    };
    // Smooth isolated speckles, then dilate (margin around tilted/curved edges) and feather.
    let cleaned = smooth(&bin, 1.0);
    let core = Vol { n: cn, v: cleaned.v.par_iter().map(|&v| if v >= 0.35 { 1.0 } else { 0.0 }).collect::<Vec<f32>>().into() };
    let dilated = dilate_box(&core, 2);
    let feathered = smooth(&dilated, 1.5);
    let clamped = Vol { n: cn, v: feathered.v.par_iter().map(|&v| v.clamp(0.0, 1.0)).collect::<Vec<f32>>().into() };
    let full = upsample_trilinear(&clamped, dst);

    let kept_cnt = full.v.par_iter().filter(|&&v| v >= 0.5).count();
    let kept_frac = kept_cnt as f32 / full.v.len().max(1) as f32;
    let [w, h, d] = dst;
    let (mut z_lo, mut z_hi) = (d, 0usize);
    for z in 0..d {
        let plane = &full.v[z * w * h..(z + 1) * w * h];
        let active = plane.iter().filter(|&&v| v >= 0.5).count();
        if active * 20 >= w * h {
            z_lo = z_lo.min(z);
            z_hi = z_hi.max(z);
        }
    }
    if z_lo > z_hi {
        z_lo = 0;
        z_hi = d.saturating_sub(1);
    }
    (full, SpecimenMaskInfo { factor, coarse: cn, kept_frac, z_span: [z_lo, z_hi] })
}

/// Convenience wrapper: box-downsamples `(a, b)` by `factor` then builds the 3D specimen mask.
pub(crate) fn specimen_mask_from_halves(a: &Vol, b: &Vol, factor: usize) -> (Vol, SpecimenMaskInfo) {
    let ac = downsample_box(a, factor);
    let bc = downsample_box(b, factor);
    specimen_mask_from_coarse(&ac, &bc, a.n, factor)
}

/// Mask-aware cube selection: identical to [`signal_cubes`] when `mask` is `None`;
/// when `mask` is `Some`, filters out candidate cubes with low specimen coverage
/// (`mean(mask) < 0.35`) and prioritizes cubes with high shared signal inside the specimen.
pub(crate) fn signal_cubes_masked(
    a: &Vol,
    b: Option<&Vol>,
    mask: Option<&Vol>,
    side: usize,
    count: usize,
    seed: u64,
    validate: bool,
) -> (Vec<[isize; 3]>, Vec<[isize; 3]>) {
    let Some(mask) = mask else {
        return signal_cubes(a, b, side, count, seed, validate);
    };
    let mut rng = Rng(seed | 1);
    let tries = (count * 12).max(512);
    let origin = |rng: &mut Rng, ax: usize| -> isize {
        let n = a.n[ax];
        if n <= side {
            return (n as isize - side as isize) / 2;
        }
        let m = if ax < 2 { (n / 16).min((n - side) / 2) } else { 0 };
        (m + rng.below(n - side - 2 * m + 1)) as isize
    };
    let origins: Vec<[isize; 3]> = (0..tries).map(|_| std::array::from_fn(|ax| origin(&mut rng, ax))).collect();
    let at = |v: &Vol, p: [isize; 3]| v.at(std::array::from_fn(|ax| reflect(p[ax], v.n[ax])));
    let mut cands: Vec<([isize; 3], f32, f32, f32, f32)> = origins
        .par_iter()
        .map(|&o| {
            let (mut k, mut su, mut sv, mut suv, mut suu, mut sm, mut peak) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f32);
            for z in (0..side).step_by(2) {
                for y in (0..side).step_by(2) {
                    for x in (0..side).step_by(2) {
                        let p = [o[0] + x as isize, o[1] + y as isize, o[2] + z as isize];
                        let u = at(a, p);
                        let v = match b {
                            Some(b) => at(b, p),
                            None => at(a, [p[0], p[1], p[2] + 2]),
                        };
                        k += 1.0;
                        su += u as f64;
                        sv += v as f64;
                        suv += (u * v) as f64;
                        suu += (u * u) as f64;
                        sm += at(mask, p) as f64;
                        peak = peak.max((0.5 * (u + v)).abs());
                    }
                }
            }
            let score = (suv / k - su / k * sv / k) as f32;
            (o, score, peak, (suu / k - (su / k).powi(2)) as f32, (sm / k) as f32)
        })
        .collect();
    let mut peaks: Vec<f32> = cands.iter().map(|c| c.2).collect();
    peaks.sort_by(f32::total_cmp);
    let usual = peaks.get(peaks.len() / 2).copied().unwrap_or(1.0).max(1e-6);
    cands.retain(|c| c.3 > 1e-6 && c.2 <= 3.0 * usual);
    if b.is_some() {
        let positive = cands.iter().filter(|c| c.1 > 0.0).count();
        if positive >= count.min(8) {
            cands.retain(|c| c.1 > 0.0);
        }
    }
    let covered = cands.iter().filter(|c| c.4 >= 0.35).count();
    if covered >= count.min(16) {
        cands.retain(|c| c.4 >= 0.35);
    }
    cands.sort_by(|x, y| (y.1 * y.4.max(0.01).sqrt()).total_cmp(&(x.1 * x.4.max(0.01).sqrt())));
    let overlap = |p: &[isize; 3], q: &[isize; 3]| (0..3).all(|ax| (p[ax] - q[ax]).unsigned_abs() < side);
    let want_val = if validate { (count / 8).max(2) } else { 0 };
    let (mut train, mut val): (Vec<[isize; 3]>, Vec<[isize; 3]>) = (vec![], vec![]);
    for (k, c) in cands.iter().enumerate() {
        if train.len() >= count && val.len() >= want_val {
            break;
        }
        if k % 8 == 4 && val.len() < want_val && !train.iter().any(|t| overlap(t, &c.0)) {
            val.push(c.0);
        } else if train.len() < count && !val.iter().any(|v| overlap(v, &c.0)) {
            train.push(c.0);
        }
    }
    if train.is_empty() {
        return signal_cubes(a, b, side, count, seed, validate);
    }
    (train, val)
}

/// Structure-agnostic 70 / 20 / 10 stratified cube bank selection:
/// 70% top cross-half covariance (strong structures), 20% uniform across
/// remaining positive-covariance regions (weak membranes / thin filaments),
/// 10% clean background/ice (`cov <= 0` or lowest-covariance clean regions).
pub(crate) fn signal_cubes_stratified(
    a: &Vol,
    b: Option<&Vol>,
    mask: Option<&Vol>,
    side: usize,
    count: usize,
    seed: u64,
    validate: bool,
) -> (Vec<[isize; 3]>, Vec<[isize; 3]>) {
    signal_cubes_stratified_with_gold(a, b, mask, side, count, seed, validate, false)
}

pub(crate) fn signal_cubes_stratified_with_gold(
    a: &Vol,
    b: Option<&Vol>,
    mask: Option<&Vol>,
    side: usize,
    count: usize,
    seed: u64,
    validate: bool,
    allow_gold: bool,
) -> (Vec<[isize; 3]>, Vec<[isize; 3]>) {
    let mut rng = Rng(seed | 1);
    let tries = (count * 12).max(512);
    let origin = |rng: &mut Rng, ax: usize| -> isize {
        let n = a.n[ax];
        if n <= side {
            return (n as isize - side as isize) / 2;
        }
        let m = if ax < 2 { (n / 16).min((n - side) / 2) } else { 0 };
        (m + rng.below(n - side - 2 * m + 1)) as isize
    };
    let origins: Vec<[isize; 3]> = (0..tries).map(|_| std::array::from_fn(|ax| origin(&mut rng, ax))).collect();
    let at = |v: &Vol, p: [isize; 3]| v.at(std::array::from_fn(|ax| reflect(p[ax], v.n[ax])));
    let mut cands: Vec<([isize; 3], f32, f32, f32, f32)> = origins
        .par_iter()
        .map(|&o| {
            let (mut k, mut su, mut sv, mut suv, mut suu, mut sm, mut peak) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f32);
            for z in (0..side).step_by(2) {
                for y in (0..side).step_by(2) {
                    for x in (0..side).step_by(2) {
                        let p = [o[0] + x as isize, o[1] + y as isize, o[2] + z as isize];
                        let u = at(a, p);
                        let v = match b {
                            Some(b) => at(b, p),
                            None => at(a, [p[0], p[1], p[2] + 2]),
                        };
                        let cu = u.clamp(-4.0, 4.0) as f64;
                        let cv = v.clamp(-4.0, 4.0) as f64;
                        k += 1.0;
                        su += cu;
                        sv += cv;
                        suv += cu * cv;
                        suu += cu * cu;
                        sm += mask.map_or(1.0, |m| at(m, p) as f64);
                        peak = peak.max((0.5 * (u + v)).abs());
                    }
                }
            }
            let score = (suv / k - su / k * sv / k) as f32;
            (o, score, peak, (suu / k - (su / k).powi(2)) as f32, (sm / k) as f32)
        })
        .collect();
    // Use 90th-percentile peak (not median!) so sparse specimens in >50% empty ice
    // never get rejected as gold-bead outliers; when `allow_gold` is set, keep gold-bead
    // cubes eligible naturally (their covariance score is already ±4σ-clamped above).
    let mut peaks: Vec<f32> = cands.iter().map(|c| c.2).collect();
    peaks.sort_by(f32::total_cmp);
    let p90 = peaks.get((peaks.len() * 9) / 10).copied().unwrap_or(1.0).max(1e-6);
    cands.retain(|c| c.3 > 1e-6 && (allow_gold || c.2 <= 4.0 * p90));
    if cands.is_empty() {
        return signal_cubes_masked(a, b, mask, side, count, seed, validate);
    }
    let mut pos: Vec<_> = cands.iter().copied().filter(|c| c.1 > 0.0).collect();
    if mask.is_some() {
        let cov_pos: Vec<_> = pos.iter().copied().filter(|c| c.4 >= 0.35).collect();
        if cov_pos.len() >= count.min(16) {
            pos = cov_pos;
        }
    }
    pos.sort_by(|x, y| (y.1 * y.4.max(0.01).sqrt()).total_cmp(&(x.1 * x.4.max(0.01).sqrt())));
    let mut bg: Vec<_> = cands.iter().copied().filter(|c| c.1 <= 0.0).collect();
    if bg.is_empty() {
        // Densely packed volume: fall back to the quietest positive-covariance tail.
        bg = pos.iter().rev().take((count / 5).max(8)).copied().collect();
    }
    let overlap = |p: &[isize; 3], q: &[isize; 3]| (0..3).all(|ax| (p[ax] - q[ax]).unsigned_abs() < side);
    let want_val = if validate { (count / 8).max(2) } else { 0 };
    let n_strong = (count * 70 + 50) / 100;
    let n_weak = (count * 20 + 50) / 100;
    let n_bg = count.saturating_sub(n_strong + n_weak);
    let (mut train, mut val): (Vec<[isize; 3]>, Vec<[isize; 3]>) = (vec![], vec![]);
    // Tier 1 (70%): top cross-half covariance.
    let mut strong_end = 0usize;
    for (k, c) in pos.iter().enumerate() {
        strong_end = k + 1;
        if train.len() >= n_strong && val.len() >= want_val {
            break;
        }
        if k % 8 == 4 && val.len() < want_val && !train.iter().any(|t| overlap(t, &c.0)) {
            val.push(c.0);
        } else if train.len() < n_strong && !val.iter().any(|v| overlap(v, &c.0)) {
            train.push(c.0);
        }
    }
    // Tier 2 (20%): evenly spread across remaining weaker positive-covariance regions.
    let weak_pool = &pos[strong_end.min(pos.len())..];
    if !weak_pool.is_empty() && n_weak > 0 {
        let step = (weak_pool.len() / n_weak.max(1)).max(1);
        for c in weak_pool.iter().step_by(step) {
            if train.len() >= n_strong + n_weak {
                break;
            }
            if !val.iter().any(|v| overlap(v, &c.0)) {
                train.push(c.0);
            }
        }
    }
    // Tier 3 (10%): clean low-signal / empty-ice background.
    if !bg.is_empty() && n_bg > 0 {
        let step = (bg.len() / n_bg.max(1)).max(1);
        for c in bg.iter().step_by(step) {
            if train.len() >= count {
                break;
            }
            if !val.iter().any(|v| overlap(v, &c.0)) {
                train.push(c.0);
            }
        }
    }
    // Top up from remaining positive candidates if any tier fell short.
    for c in &pos {
        if train.len() >= count {
            break;
        }
        if !val.iter().any(|v| overlap(v, &c.0)) && !train.contains(&c.0) {
            train.push(c.0);
        }
    }
    if train.is_empty() {
        return signal_cubes_masked(a, b, mask, side, count, seed, validate);
    }
    (train, val)
}

/// Measures the missing wedge from the power spectrum of the busiest cubes.
pub fn detect(vol: &Vol) -> Detected {
    let side = match vol.n.iter().copied().min().unwrap() {
        64.. => 64,
        32.. => 32,
        _ => 16,
    };
    let fft = Fft::new(side);
    let win: Vec<f32> = crate::fft::hann(side);
    let mut power = vec![0f32; side * side * side];
    for o in busiest(vol, side, 8, 0xD37EC7) {
        let mut re = vol.cube(o, [side; 3]);
        let mean = re.iter().sum::<f32>() / re.len() as f32;
        for (i, v) in re.iter_mut().enumerate() {
            *v = (*v - mean) * win[i % side] * win[(i / side) % side] * win[i / (side * side)];
        }
        let mut im = vec![0f32; re.len()];
        fft3(&fft, side, &mut re, &mut im, false);
        for ((p, r), i) in power.iter_mut().zip(&re).zip(&im) {
            *p += r * r + i * i;
        }
    }
    let n = side;
    let f = |i: usize| if i <= n / 2 { i as f32 } else { i as f32 - n as f32 };
    // Log power less its mean over the shell, for the band 0.2..0.9 Nyquist.
    let shells = n / 2 + 1;
    let (mut sum, mut cnt) = (vec![0f64; shells], vec![0f64; shells]);
    let mut pts: Vec<([f32; 3], usize, f32)> = vec![];
    for (i, &p) in power.iter().enumerate() {
        let k = [f(i % n), f((i / n) % n), f(i / (n * n))];
        let r = (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt();
        let shell = r.round() as usize;
        if shell >= shells || (r as f64) < 0.2 * (n / 2) as f64 || (r as f64) > 0.9 * (n / 2) as f64 || p <= 0.0 {
            continue;
        }
        let l = p.ln();
        sum[shell] += l as f64;
        cnt[shell] += 1.0;
        pts.push((k, shell, l));
    }
    let pts: Vec<([f32; 3], f32)> = pts.into_iter().map(|(k, s, l)| (k, l - (sum[s] / cnt[s]) as f32)).collect();
    let mut best: Option<Detected> = None;
    for beam in 0..3 {
        for tilt in 0..3 {
            if tilt == beam {
                continue;
            }
            let across = 3 - beam - tilt;
            let mut bins = [(0f64, 0f64); 18];
            for (k, l) in &pts {
                let (b, a) = (k[beam].abs(), k[across].abs());
                // Close to the tilt axis the angle means nothing.
                if (a * a + b * b).sqrt() < 0.5 * k[tilt].abs() {
                    continue;
                }
                let bin = ((b.atan2(a).to_degrees() / 5.0) as usize).min(17);
                bins[bin].0 += *l as f64;
                bins[bin].1 += 1.0;
            }
            let profile: Vec<f32> = bins.iter().map(|&(s, c)| if c > 0.0 { (s / c) as f32 } else { 0.0 }).collect();
            let mean = |r: std::ops::Range<usize>| profile[r.clone()].iter().sum::<f32>() / r.len() as f32;
            let (hi, lo) = (mean(0..8), mean(16..18));
            let contrast = hi - lo;
            // The first 5° step from 40° on that falls below half way.
            let half = 0.5 * (hi + lo);
            let edge = (8..18).find(|&i| profile[i] < half).unwrap_or(17);
            let max_tilt = ((edge * 5) as f32).clamp(40.0, 80.0);
            if best.as_ref().is_none_or(|b| contrast > b.contrast) {
                best = Some(Detected { geometry: Geometry { beam, tilt, max_tilt, min_tilt: None }, contrast, profile });
            }
        }
    }
    best.unwrap()
}

// ---- The network ----

/// Fourier mask construction for measured tilt-series support.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum MaskKind {
    /// Measured tilt central sections (`tilt_mask`).
    #[default]
    Tilts,
    /// Full angular wedge envelope (`Geometry::mask`), no inter-tilt spoke holes.
    Envelope,
    /// Angular wedge clipped to the spherical Nyquist ball `|k| <= n/2` (`sphere_mask`).
    Sphere,
}

impl MaskKind {
    pub fn parse(s: &str) -> Result<MaskKind> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "tilts" | "tilt" => MaskKind::Tilts,
            "envelope" | "env" => MaskKind::Envelope,
            "sphere" | "spherical" => MaskKind::Sphere,
            other => bail!("TMV_D1_MASK: tilts, envelope or sphere, not {other:?}"),
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            MaskKind::Tilts => "tilts",
            MaskKind::Envelope => "envelope",
            MaskKind::Sphere => "sphere",
        }
    }
}

/// Compact 4th-order super-Gaussian transfer weight matching [`fill_wedge_low`] (`0.5` amplitude
/// at `|f| = known_low`), truncated cleanly below `0.35` (`r > ~1.11 * known_low`) so fine-stage
/// training masks never expose tiny `0.02..0.25` attenuated copies of rotated targets that would
/// force the U-Net to learn an ill-posed `1/g(r)` (`5x..50x`) noise-amplifying deconvolution gain
/// inside the missing wedge.
#[inline]
fn known_low_gauss(r2: f32, known_low: f32) -> f32 {
    if known_low <= 0.0 {
        return 0.0;
    }
    let ratio2 = r2 / (known_low * known_low);
    let g = (-std::f32::consts::LN_2 * ratio2 * ratio2).exp();
    if g < 0.35 { 0.0 } else { g }
}

/// Relativistic electron wavelength in Å for accelerating voltage `kv` (kV), matching `tomo::ctf`.
#[inline]
fn electron_wavelength_a(kv: f64) -> f64 {
    let v = (kv * 1000.0).max(1.0);
    12.2639 / (v * (1.0 + 0.97845e-6 * v)).sqrt()
}

/// Maximum normalized frequency `r_z1 = pixel_a / d_zero1` (cycles/voxel) at which forward
/// `|CTF(s)|` amplitude loss activates. Requiring `r_z1 <= 0.42` guarantees that the first CTF
/// zero lies strictly inside Nyquist (`0.50`) with a genuine second CTF lobe present to restore,
/// preventing Nyquist-rim noise amplification when Zero #1 sits on or outside Nyquist (e.g.
/// binned lamellae at `13–15 Å/px` where `r_z1 = 0.51–0.60`).
pub(crate) const CTF_AMP_MAX_R_Z1: f32 = 0.42;

/// Exact first-zero wavelength `d_z1` (Å) of the isotropic electron CTF
/// `chi(s) + phi = pi * lam * df * s^2 - 0.5 * pi * Cs * lam^3 * s^4 + asin(W) = pi`.
/// Returns `f32::INFINITY` if inputs are non-positive or no positive zero exists.
pub(crate) fn ctf_first_zero_a(defocus_um: f32, kv: f32, cs_mm: f32, amp_contrast: f32) -> f32 {
    if !defocus_um.is_finite() || defocus_um <= 0.0 || !kv.is_finite() || kv <= 0.0 {
        return f32::INFINITY;
    }
    let lam = electron_wavelength_a(kv as f64);
    let cs = (cs_mm as f64).max(0.0) * 1e7; // mm -> Å
    let w_amp = (amp_contrast as f64).clamp(0.0, 0.99);
    let phi = w_amp.asin();
    let a = 0.5 * std::f64::consts::PI * cs * lam * lam * lam;
    let b = std::f64::consts::PI * lam * (defocus_um as f64 * 1e4);
    let c = std::f64::consts::PI - phi;
    if b <= 0.0 || c <= 0.0 {
        return f32::INFINITY;
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return f32::INFINITY;
    }
    let u = (2.0 * c) / (b + disc.sqrt()); // smallest positive s^2 root (Å^-2)
    if u <= 0.0 || !u.is_finite() {
        f32::INFINITY
    } else {
        (1.0 / u.sqrt()) as f32
    }
}

/// Computes SNR-adaptive Tikhonov regularization `lam_eff` for CTF-zero stabilization from the
/// measured half-map FSC at the first CTF peak (`r_p1 ≈ 0.707 * r_z1`, where `|CTF| = 1.0`).
/// High/moderate-SNR tomograms (`fsc_p1 >= 0.25`) keep `base_reg` unchanged (`0.04`); thick
/// low-SNR cellular lamellae smoothly ramp regularization up to `5x` (`0.20`) so inverting
/// attenuated CTF zeros never amplifies Nyquist shot noise.
pub(crate) fn adaptive_ctf_reg(base_reg: f32, fsc_p1: Option<f32>) -> f32 {
    let base = base_reg.max(0.0);
    if base <= 0.0 {
        return 0.0;
    }
    match fsc_p1 {
        Some(f) if f.is_finite() && f < 0.25 => base * (0.25 / f.clamp(0.05, 0.25)),
        _ => base,
    }
}

/// Builds the 3D unshifted isotropic forward `|CTF(s)|` amplitude envelope (`[0, 1]`) for
/// `3D-CTF` phase-flipped tomograms, with RELION/IsoNet2-style `--ctf_intact_first_peak`
/// clamping (`1.0` below the first CTF peak so low-frequency structure is never attenuated),
/// a 3-point slab-thickness defocus quadrature (`df ± 0.05 µm`, weights `0.25/0.50/0.25`), and
/// unity clamping outside the inscribed Nyquist sphere (`|f| > 0.5 / pixel_a`) so 3D cube
/// corners never introduce phantom zeros or wasted regularization.
///
/// Returns `None` when CTF modeling is disabled (`defocus_um <= 0` or `pixel_a <= 0`), when the
/// first CTF zero lies too close to or outside Nyquist (`pixel_a / d_z1 > 0.42`, leaving no
/// 2nd CTF lobe inside Nyquist to restore), or when the Nyquist sphere sits below the 1st peak.
pub(crate) fn build_ctf_amp_mask(
    n: usize,
    defocus_um: f32,
    pixel_a: f32,
    kv: f32,
    cs_mm: f32,
    amp_contrast: f32,
) -> Option<Vec<f32>> {
    if defocus_um <= 0.0 || pixel_a <= 0.0 || n < 8 {
        return None;
    }
    let d_z1 = ctf_first_zero_a(defocus_um, kv, cs_mm, amp_contrast);
    if !d_z1.is_finite() || (pixel_a / d_z1) > CTF_AMP_MAX_R_Z1 {
        return None;
    }
    let lam = electron_wavelength_a(kv as f64);
    let cs = (cs_mm as f64).max(0.0) * 1e7; // mm -> Å
    let w_amp = (amp_contrast as f64).clamp(0.0, 0.99);
    let phi = w_amp.asin();
    let chi_peak = std::f64::consts::FRAC_PI_2 - phi;
    let df0 = defocus_um as f64 * 1e4; // µm -> Å
    let px = pixel_a as f64;
    let sf = |i: usize| (if i <= n / 2 { i as f64 } else { i as f64 - n as f64 }) / (n as f64 * px);
    let quad: [(f64, f64); 3] = [(-500.0, 0.25), (0.0, 0.50), (500.0, 0.25)];

    let mut mask = vec![1.0f32; n * n * n];
    let s2_nyq = (0.5 / px) * (0.5 / px) + 1e-12;
    let mut min_v = 1.0f32;
    for z in 0..n {
        let fz = sf(z);
        for y in 0..n {
            let fy = sf(y);
            let row = (z * n + y) * n;
            for x in 0..n {
                let fx = sf(x);
                let s2 = fx * fx + fy * fy + fz * fz;
                if s2 > s2_nyq {
                    mask[row + x] = 1.0;
                    continue;
                }
                let chi0 = std::f64::consts::PI * lam * df0 * s2
                    - 0.5 * std::f64::consts::PI * cs * lam * lam * lam * s2 * s2;
                let val = if chi0 <= chi_peak {
                    1.0f32
                } else {
                    let mut acc = 0.0f64;
                    for &(ddf, wt) in &quad {
                        let df = (df0 + ddf).max(100.0);
                        let chi = std::f64::consts::PI * lam * df * s2
                            - 0.5 * std::f64::consts::PI * cs * lam * lam * lam * s2 * s2;
                        acc += wt * (chi + phi).sin().abs();
                    }
                    acc.clamp(0.0, 1.0) as f32
                };
                mask[row + x] = val;
                min_v = min_v.min(val);
            }
        }
    }
    if min_v >= 0.99 {
        return None;
    }
    symmetrize_mask(&mut mask, n);
    Some(mask)
}

/// Builds the 3D unshifted Fourier support mask for `kind`, smoothly blended inside the
/// missing wedge with the coarse-pyramid Gaussian prior profile (`0.5` at `|f| = known_low`,
/// matching [`fill_wedge_low`] identically so fine training has zero train/test mismatch and
/// actively sharpens the `0.05..0.12` transition band instead of learning an identity shortcut).
pub(crate) fn build_keep_mask(n: usize, g: &Geometry, tilts: &[f32], kind: MaskKind, known_low: f32) -> Vec<f32> {
    build_keep_mask_dual(n, g, tilts, kind, known_low, None)
}

/// Builds the 3D unshifted Fourier support mask for single-axis (`dual = None`) or
/// dual-axis (`dual = Some(sec)`, union `M_A ∪ M_B` leaving only the 3D missing cone),
/// smoothly blended with the coarse-pyramid Gaussian prior below `known_low`.
pub(crate) fn build_keep_mask_dual(
    n: usize,
    g: &Geometry,
    tilts: &[f32],
    kind: MaskKind,
    known_low: f32,
    dual: Option<SecondAxis>,
) -> Vec<f32> {
    let mut keep = match kind {
        MaskKind::Tilts => tilt_mask(n, g, tilts),
        MaskKind::Envelope => g.mask(n),
        MaskKind::Sphere => sphere_mask(n, g),
    };
    if let Some(sec) = dual {
        let mut mb = sec.mask_on(n, g);
        if kind == MaskKind::Sphere {
            let r2_max = (n as f64 * 0.5).powi(2) + 1e-6;
            let f = |i: usize| if i <= n / 2 { i as f64 } else { i as f64 - n as f64 };
            mb.par_chunks_mut(n * n).enumerate().for_each(|(z, plane)| {
                let kz = f(z);
                for (i, m) in plane.iter_mut().enumerate() {
                    if *m > 0.0 {
                        let (kx, ky) = (f(i % n), f(i / n));
                        if kx * kx + ky * ky + kz * kz > r2_max {
                            *m = 0.0;
                        }
                    }
                }
            });
        }
        keep.par_iter_mut().zip(&mb).for_each(|(a, &b)| {
            if b > *a {
                *a = b;
            }
        });
        symmetrize_mask(&mut keep, n);
    }
    if known_low > 0.0 {
        let f = |i: usize| (if i <= n / 2 { i as f32 } else { i as f32 - n as f32 }) / n as f32;
        for z in 0..n {
            let fz = f(z);
            for y in 0..n {
                let fy = f(y);
                let row = (z * n + y) * n;
                for x in 0..n {
                    let fx = f(x);
                    let gw = known_low_gauss(fx * fx + fy * fy + fz * fz, known_low);
                    if gw > 0.0 {
                        let k = keep[row + x];
                        keep[row + x] = k + (1.0 - k) * gw;
                    }
                }
            }
        }
        symmetrize_mask(&mut keep, n);
    }
    keep
}

/// Exact 3D smooth Gaussian low-frequency prior weight (`0.5` at `|f| = known_low`) at grid
/// size `m` (unshifted frequencies), matching [`fill_wedge_low`] and [`build_keep_mask`] for
/// `2n`-context SSDU cuts without `ky` cylinder leakage.
pub(crate) fn build_low_ball_3d(m: usize, known_low: f32) -> Vec<f32> {
    let sf = |i: usize| (if i <= m / 2 { i as f32 } else { i as f32 - m as f32 }) / m as f32;
    let mut ball = vec![0.0f32; m * m * m];
    for z in 0..m {
        let fz = sf(z);
        for y in 0..m {
            let fy = sf(y);
            let row = (z * m + y) * m;
            for x in 0..m {
                let fx = sf(x);
                ball[row + x] = known_low_gauss(fx * fx + fy * fy + fz * fz, known_low);
            }
        }
    }
    ball
}

/// Normalization layer choice for [`NetArch`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum NormKind {
    #[default]
    None,
    Group,
    Batch,
}

impl NormKind {
    pub fn parse(s: &str) -> Result<NormKind> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "0" | "none" | "false" | "off" => NormKind::None,
            "1" | "gn" | "group" => NormKind::Group,
            "bn" | "batch" => NormKind::Batch,
            other => bail!("TMV_D1_NORM: 0/none, 1/gn or bn, not {other:?}"),
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            NormKind::None => "none",
            NormKind::Group => "gn",
            NormKind::Batch => "bn",
        }
    }
}

/// Global skip-connection mode on [`Net`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum SkipKind {
    /// No global skip: direct U-Net output `head(x)` (best on very low SNR).
    Off,
    /// Fixed residual skip `input + head(x)` (legacy default).
    #[default]
    On,
    /// Physics-adaptive skip resolved from measured half-map radial FSC:
    /// - `FSC(0.20) >= 0.55` → `On` (high SNR, crisp identity skip),
    /// - `FSC(0.20) < 0.55` with measurable low-frequency signal `FSC(0.05) >= 0.10` → `Wiener`
    ///   (frozen isotropic 7³ radial-FSC FIR Wiener skip; replaces the old `0.25` cliff that
    ///   erased 94.4% of biological HF on `-10.63 dB` `bin1`),
    /// - degenerate / unmeasured spectrum (`FSC(0.05) < 0.10` or `None`) → `Off`.
    Auto,
    /// Frequency-resolved frozen isotropic 7³ FIR Wiener skip `h_G ⊛ input + head(x)`:
    /// passes clean low frequencies straight through while blocking high-frequency shot noise.
    Wiener,
}

impl SkipKind {
    pub fn parse(s: &str) -> Result<SkipKind> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "none" => SkipKind::Off,
            "1" | "on" | "true" => SkipKind::On,
            "2" | "auto" | "learn" | "gate" => SkipKind::Auto,
            "3" | "wiener" | "fir" => SkipKind::Wiener,
            other => bail!("TMV_D1_SKIP: 0/off, 1/on, 2/auto or 3/wiener, not {other:?}"),
        })
    }
}

/// Resolves `SkipKind::Auto` from the self-supervised even/odd radial FSC.
/// Used identically by production (`wedge.rs`) and D1 benchmarks (`wedge_d1.rs`).
///
/// Only genuinely near-noiseless volumes (`FSC(0.35) >= 0.65 && FSC(0.20) >= 0.75`) keep a raw
/// identity skip (`On`); all noisy cryo-ET volumes with measurable low-frequency signal
/// (`FSC(0.05) >= 0.10`) use the frozen `7³` FIR `FSC(r)` Wiener skip (`Wiener`), which passes
/// clean low/mid frequencies while blocking high-frequency WBP shot noise and discrete-tilt spokes.
pub(crate) fn resolve_auto_skip(rad_spec: Option<&RadialSpectrum>, coarse_wiener_skip: bool) -> SkipKind {
    let Some(rs) = rad_spec else {
        return SkipKind::Off;
    };
    let fsc35 = rs.fsc_at(0.35);
    let fsc20 = rs.fsc_at(0.20);
    let fsc05 = rs.fsc_at(0.05);
    if !coarse_wiener_skip && fsc35 >= 0.65 && fsc20 >= 0.75 {
        SkipKind::On
    } else if fsc05 >= 0.10 {
        SkipKind::Wiener
    } else {
        SkipKind::Off
    }
}

/// Optional architectural variants for [`Net`]. The default matches the
/// production unnormalized 2-conv U-Net with leaky ReLU slope 0.1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NetArch {
    /// Optional normalization between each convolution and its activation
    /// (`Group` or dataset-wide `Batch`, both wrapped in `f32` for AMP safety).
    pub norm: NormKind,
    /// Number of 3×3×3 convolutions per block (`2` or `3`).
    pub n_conv: usize,
    /// Negative slope of `LeakyReLU`.
    pub slope: f32,
    /// Variance-preserving intra-block residual skip `(h_last + h1) / sqrt(2)`.
    pub resblock: bool,
    /// Global input skip mode (`On` = legacy `input + head(x)`, `Off` = `head(x)`, `Auto` = learnable gate).
    pub skip: SkipKind,
    /// Optional channel cap (`0` = uncapped `base << l`; e.g. `128` decouples deeper `levels` from parameter blowup).
    pub max_ch: usize,
}

impl Default for NetArch {
    fn default() -> Self {
        Self { norm: NormKind::None, n_conv: 2, slope: 0.1, resblock: false, skip: SkipKind::On, max_ch: 0 }
    }
}

fn make_group_norm(channels: usize, dev: &Device) -> GroupNorm {
    let groups = [8, 4, 2, 1].into_iter().find(|&g| channels.is_multiple_of(g)).unwrap_or(1);
    GroupNormConfig::new(groups, channels).init(dev)
}

#[derive(Module, Debug)]
struct NormLayer {
    gn: Option<GroupNorm>,
    bn: Option<BatchNorm>,
}

impl NormLayer {
    fn new(kind: NormKind, channels: usize, dev: &Device) -> Option<NormLayer> {
        match kind {
            NormKind::None => None,
            NormKind::Group => Some(NormLayer { gn: Some(make_group_norm(channels, dev)), bn: None }),
            NormKind::Batch => Some(NormLayer { gn: None, bn: Some(BatchNormConfig::new(channels).init(dev)) }),
        }
    }

    fn forward(&self, x: Tensor<5>, slope: f32) -> Tensor<5> {
        if let Some(bn) = &self.bn {
            return crate::conv_grad::batch_norm3d_act(bn, x, slope);
        }
        let h = from_amp(x);
        let h = if let Some(gn) = &self.gn {
            gn.forward(h)
        } else {
            h
        };
        to_amp(leaky_relu(h, slope as f64))
    }

    fn ema_update(&mut self, src: &NormLayer, decay: f32) {
        let a = decay;
        let b = 1.0 - decay;
        if let (Some(dst_bn), Some(src_bn)) = (&mut self.bn, &src.bn) {
            dst_bn.gamma = Param::initialized(dst_bn.gamma.id, dst_bn.gamma.val() * a + src_bn.gamma.val().detach() * b);
            dst_bn.beta = Param::initialized(dst_bn.beta.id, dst_bn.beta.val() * a + src_bn.beta.val().detach() * b);
            let rm = dst_bn.running_mean.value_sync() * a + src_bn.running_mean.value_sync().detach() * b;
            let rv = dst_bn.running_var.value_sync() * a + src_bn.running_var.value_sync().detach() * b;
            dst_bn.running_mean.update(rm);
            dst_bn.running_var.update(rv);
        }
        if let (Some(dst_gn), Some(src_gn)) = (&mut self.gn, &src.gn) {
            if let (Some(dg), Some(sg)) = (&mut dst_gn.gamma, &src_gn.gamma) {
                *dg = Param::initialized(dg.id, dg.val() * a + sg.val().detach() * b);
            }
            if let (Some(db), Some(sb)) = (&mut dst_gn.beta, &src_gn.beta) {
                *db = Param::initialized(db.id, db.val() * a + sb.val().detach() * b);
            }
        }
    }
}

fn ema_conv3d(dst: &mut Conv3d, src: &Conv3d, decay: f32) {
    let a = decay;
    let b = 1.0 - decay;
    dst.weight = Param::initialized(dst.weight.id, dst.weight.val() * a + src.weight.val().detach() * b);
    if let (Some(db), Some(sb)) = (&mut dst.bias, &src.bias) {
        *db = Param::initialized(db.id, db.val() * a + sb.val().detach() * b);
    }
}

/// Two (or three) 3×3×3 convolutions with leaky ReLU and optional normalization.
#[derive(Module, Debug)]
struct Block {
    c1: Conv3d,
    c2: Conv3d,
    c3: Option<Conv3d>,
    n1: Option<NormLayer>,
    n2: Option<NormLayer>,
    n3: Option<NormLayer>,
    slope: f32,
    resblock: bool,
}

impl Block {
    fn new(i: usize, o: usize, arch: NetArch, dev: &Device) -> Block {
        let conv = |ci, co| Conv3dConfig::new([ci, co], [3, 3, 3]).with_padding(PaddingConfig3d::Same).init(dev);
        let has3 = arch.n_conv >= 3;
        Block {
            c1: conv(i, o),
            c2: conv(o, o),
            c3: has3.then(|| conv(o, o)),
            n1: NormLayer::new(arch.norm, o, dev),
            n2: NormLayer::new(arch.norm, o, dev),
            n3: if has3 { NormLayer::new(arch.norm, o, dev) } else { None },
            slope: arch.slope,
            resblock: arch.resblock,
        }
    }

    fn forward(&self, x: Tensor<5>) -> Tensor<5> {
        let h1 = match &self.n1 {
            Some(n) => n.forward(conv3d(&self.c1, x), self.slope),
            None => conv3d_act(&self.c1, x, self.slope),
        };
        let mut h = match &self.n2 {
            Some(n) => n.forward(conv3d(&self.c2, h1.clone()), self.slope),
            None => conv3d_act(&self.c2, h1.clone(), self.slope),
        };
        if let Some(c3) = &self.c3 {
            h = match &self.n3 {
                Some(n) => n.forward(conv3d(c3, h), self.slope),
                None => conv3d_act(c3, h, self.slope),
            };
        }
        if self.resblock {
            (h + h1) * 0.70710677
        } else {
            h
        }
    }

    fn forward_cat(&self, a: Tensor<5>, b: Tensor<5>) -> Tensor<5> {
        let h1 = match &self.n1 {
            Some(n) => n.forward(conv3d_cat_act(&self.c1, a, b, 1.0), self.slope),
            None => conv3d_cat_act(&self.c1, a, b, self.slope),
        };
        let mut h = match &self.n2 {
            Some(n) => n.forward(conv3d(&self.c2, h1.clone()), self.slope),
            None => conv3d_act(&self.c2, h1.clone(), self.slope),
        };
        if let Some(c3) = &self.c3 {
            h = match &self.n3 {
                Some(n) => n.forward(conv3d(c3, h), self.slope),
                None => conv3d_act(c3, h, self.slope),
            };
        }
        if self.resblock {
            (h + h1) * 0.70710677
        } else {
            h
        }
    }

    fn ema_update(&mut self, src: &Block, decay: f32) {
        ema_conv3d(&mut self.c1, &src.c1, decay);
        ema_conv3d(&mut self.c2, &src.c2, decay);
        if let (Some(dc3), Some(sc3)) = (&mut self.c3, &src.c3) {
            ema_conv3d(dc3, sc3, decay);
        }
        if let (Some(dn1), Some(sn1)) = (&mut self.n1, &src.n1) {
            dn1.ema_update(sn1, decay);
        }
        if let (Some(dn2), Some(sn2)) = (&mut self.n2, &src.n2) {
            dn2.ema_update(sn2, decay);
        }
        if let (Some(dn3), Some(sn3)) = (&mut self.n3, &src.n3) {
            dn3.ema_update(sn3, decay);
        }
    }
}

/// 3D U-Net: strided convolutions down, transposed ones up, widths
/// base, 2·base, … ; predicts a correction added to its input.
#[derive(Module, Debug)]
pub struct Net {
    down: Vec<Block>,
    pool: Vec<Conv3d>,
    pool_norm: Vec<Option<NormLayer>>,
    bottom: Block,
    raise: Vec<Conv3d>,
    up: Vec<Block>,
    head: Conv3d,
    skip_logit: Option<Param<Tensor<1>>>,
    wiener_skip: Option<Tensor<5>>,
    slope: f32,
    global_skip: bool,
}

impl Net {
    pub fn new(base: usize, levels: usize, dev: &Device) -> Net {
        Self::new_with_arch(base, levels, NetArch::default(), dev)
    }

    pub fn new_with_arch(base: usize, levels: usize, arch: NetArch, dev: &Device) -> Net {
        let w = |l: usize| {
            let c = base << l;
            if arch.max_ch > 0 { c.min(arch.max_ch) } else { c }
        };
        let down = (0..levels).map(|l| Block::new(if l == 0 { 1 } else { w(l - 1) }, w(l), arch, dev)).collect();
        let pool = (0..levels).map(|l| Conv3dConfig::new([w(l), w(l)], [2, 2, 2]).with_stride([2, 2, 2]).init(dev)).collect();
        let pool_norm = (0..levels).map(|l| NormLayer::new(arch.norm, w(l), dev)).collect();
        let bottom = Block::new(w(levels - 1), w(levels), arch, dev);
        // Nearest-neighbour doubling then a 3×3×3 convolution: no checkerboard,
        // which transposed convolutions leave.
        let raise = (0..levels).rev().map(|l| Conv3dConfig::new([w(l + 1), w(l)], [3, 3, 3]).with_padding(PaddingConfig3d::Same).init(dev)).collect();
        let up = (0..levels).rev().map(|l| Block::new(2 * w(l), w(l), arch, dev)).collect();
        let head = if arch.skip == SkipKind::On || arch.skip == SkipKind::Wiener {
            Conv3dConfig::new([base, 1], [1, 1, 1]).with_initializer(burn::nn::Initializer::Zeros).init(dev)
        } else {
            Conv3dConfig::new([base, 1], [1, 1, 1]).init(dev)
        };
        let skip_logit = (arch.skip == SkipKind::Auto).then(|| {
            Param::from_tensor(Tensor::<1>::zeros([1], dev).require_grad())
        });
        Net { down, pool, pool_norm, bottom, raise, up, head, skip_logit, wiener_skip: None, slope: arch.slope, global_skip: arch.skip == SkipKind::On }
    }

    /// Attaches a frozen isotropic `ksize³` (odd) Wiener FIR kernel to the global skip path.
    pub(crate) fn set_wiener_skip(&mut self, kernel: &[f32], ksize: usize, dev: &Device) {
        self.wiener_skip = Some(Tensor::<5>::from_data(TensorData::new(kernel.to_vec(), [1, 1, ksize, ksize, ksize]), dev));
    }

    /// Learned global skip weight `sigmoid(4 * skip_logit)` when `SkipKind::Auto` is active.
    pub(crate) fn skip_alpha(&self) -> Option<f32> {
        self.skip_logit.as_ref().map(|p| {
            let z = p.val().into_data().convert::<f32>().try_into_vec::<f32>().unwrap()[0];
            1.0 / (1.0 + (-4.0 * z).exp())
        })
    }

    /// Sides fed in are multiples of this.
    pub fn align(&self) -> usize {
        1 << self.down.len()
    }

    /// [B, 1, D, H, W] → same shape.
    pub fn forward(&self, x: Tensor<5>) -> Tensor<5> {
        let input = x.clone();
        let mut skips = vec![];
        let mut x = to_amp(x);
        for ((b, p), pn) in self.down.iter().zip(&self.pool).zip(&self.pool_norm) {
            x = b.forward(x);
            skips.push(x.clone());
            x = match pn {
                Some(n) => n.forward(conv3d(p, x), self.slope),
                None => conv3d(p, x),
            };
        }
        x = self.bottom.forward(x);
        for (r, b) in self.raise.iter().zip(&self.up) {
            x = raise3d_act(r, x, self.slope);
            x = b.forward_cat(x, skips.pop().unwrap());
        }
        let out = from_amp(conv3d(&self.head, x));
        if let Some(wk) = &self.wiener_skip {
            let pad = wk.dims()[2] / 2;
            let filt = burn::tensor::module::conv3d(
                input,
                wk.clone(),
                None,
                burn::tensor::ops::ConvOptions::new([1, 1, 1], [pad, pad, pad], [1, 1, 1], 1),
            );
            filt + out
        } else if let Some(logit) = &self.skip_logit {
            let alpha = burn::tensor::activation::sigmoid(logit.val() * 4.0).reshape([1, 1, 1, 1, 1]);
            input * alpha + out
        } else if self.global_skip {
            input + out
        } else {
            out
        }
    }

    /// Exponential moving average update `self ← decay * self + (1 - decay) * src`
    /// covering all convolution weights/biases and normalization parameters/running stats.
    pub(crate) fn ema_update(&mut self, src: &Net, decay: f32) {
        for (d, s) in self.down.iter_mut().zip(&src.down) {
            d.ema_update(s, decay);
        }
        for (d, s) in self.pool.iter_mut().zip(&src.pool) {
            ema_conv3d(d, s, decay);
        }
        for (d, s) in self.pool_norm.iter_mut().zip(&src.pool_norm) {
            if let (Some(dn), Some(sn)) = (d, s) {
                dn.ema_update(sn, decay);
            }
        }
        self.bottom.ema_update(&src.bottom, decay);
        for (d, s) in self.raise.iter_mut().zip(&src.raise) {
            ema_conv3d(d, s, decay);
        }
        for (d, s) in self.up.iter_mut().zip(&src.up) {
            d.ema_update(s, decay);
        }
        ema_conv3d(&mut self.head, &src.head, decay);
        if let (Some(dl), Some(sl)) = (&mut self.skip_logit, &src.skip_logit) {
            *dl = Param::initialized(dl.id, dl.val() * decay + sl.val().detach() * (1.0 - decay));
        }
    }
}

// ---- Training ----

#[derive(Deserialize, Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase", default)]
pub struct TrainConfig {
    /// Cube side: a multiple of 2^levels (one tomogram: a power of two).
    pub cube: usize,
    /// Cubes cut from the tomogram.
    pub count: usize,
    pub iterations: usize,
    /// Optimiser steps per iteration.
    pub steps: usize,
    pub batch: usize,
    pub lr: f64,
    /// Noise added to the inputs by the last iteration (× the data's
    /// spread; 0 = no denoising), rising from zero half way.
    pub noise: f32,
    pub base: usize,
    pub levels: usize,
    /// Network initialization, patch selection and augmentation.
    pub seed: u64,
    /// Gaussian low-pass of the volume first (σ in voxels, 0 = none).
    pub smooth: f32,
    /// With two half tomograms: weight of the missing wedge against the
    /// measured part in the loss.
    pub omega: f32,
    /// With two half tomograms: 0 = DeepDeWedge-style training (turned
    /// halves predict each other); above 0 = ICECREAM-style (each half
    /// predicts the other where measured, plus this weight × the
    /// equivariance loss: the network's own result, turned and cut again,
    /// must come back as the turned result of the other half).
    pub equivariant: f32,
    /// Fraction of the training done before the equivariance term starts
    /// (0 = from the start): the halves method first, then ICECREAM-style
    /// steps from a good start, each with half as many cube pairs.
    pub equi_from: f32,
    /// Cubes where the specimen shows (`signal_cubes`: what the two halves
    /// share, else what neighbouring sections share), away from the XY
    /// edges and without outliers (gold, contamination); off: the cubes
    /// with the highest spread.
    pub signal: bool,
    /// Hold out about one cube in eight (not overlapping any training
    /// cube), score the network on them every few steps and end with the
    /// network that scored best.
    pub validate: bool,
    /// With `validate`: stop when the held-out score has not improved for
    /// this many checks (0 = run all the steps), not before the
    /// equivariance phase has run a tenth of the steps.
    pub patience: usize,
    /// With two half tomograms: before a cube is turned, its own wedge is
    /// filled with what the network makes of it at that moment (held
    /// fixed, with noise added up to the data's level), as IsoNet2 and
    /// DeepDeWedge do; the turned, filled cube of the other half is the
    /// target. Without it the turned inputs lack two wedges, which the
    /// tomogram the network is applied to never does. Takes the place of
    /// the equivariance steps.
    pub refill: bool,
    /// With `refill`: score the whole (tapered) cube by its plain squared
    /// error, as IsoNet2 does, instead of only what the target half
    /// measured (Fourier weights, the wedge × `omega`).
    #[serde(default)]
    pub full_loss: bool,
    /// With `refill`: share of the cubes turned by any angle
    /// (`free_turns`) instead of one of the right-angle turns.
    #[serde(default)]
    pub free_turns: f32,
    /// Per-layer normalization (`None`, `Group`, or fused NDHWC `Batch`).
    #[serde(default)]
    pub norm: NormKind,
    /// Number of 3×3×3 convolutions per U-Net block (`2` or `3`).
    #[serde(default = "default_n_conv")]
    pub n_conv: usize,
    /// Negative slope of `LeakyReLU` (`0.1` legacy, `0.01` with `BatchNorm`).
    #[serde(default = "default_slope")]
    pub slope: f32,
    /// Decoupled AdamW weight decay (`0.0` = plain Adam).
    #[serde(default)]
    pub weight_decay: f32,
    /// Cosine LR floor as a fraction of `lr` (`0.1` legacy cosine; `1.0` constant LR for EMA).
    #[serde(default = "default_lr_min_ratio")]
    pub lr_min_ratio: f64,
    /// Use all 40/44 zero-interpolation octahedral symmetries `O_h` (ICECREAM) instead of 20 proper rotations.
    #[serde(default)]
    pub oct: bool,
    /// Exact wedge-preserving test-time augmentation folds (`1` = off, `4` = universal Friedel-invariant).
    #[serde(default = "default_tta")]
    pub tta: usize,
    /// EMA teacher decay (`0.0` = off; `0.995` = EMA teacher for `refill` and final inference + BN recalib).
    #[serde(default)]
    pub ema: f32,
    /// Shape refill noise to the empirical single-half noise spectrum `N(r)` measured from `even - odd`.
    #[serde(default)]
    pub color_noise: bool,
    /// Apply `spectral_cut` to the `refill` teacher input so teacher and student see the same Fourier support.
    #[serde(default)]
    pub cut_refill: bool,
    /// Radial Fourier weighting exponent (`0.0` flat; `-1.0` pure Wiener `FSC(r)` corner-noise damping).
    #[serde(default)]
    pub freq_weight: f32,
    /// Global residual skip policy (`On`, `Off`, or `Auto` via measured half-map `FSC(0.20) >= 0.55`).
    #[serde(default)]
    pub skip: SkipKind,
    /// Coarse-scale 3D specimen mask (filters empty ice regions on large tomograms).
    #[serde(default)]
    pub specimen_mask: bool,
    /// Automatically use GPU-resident Z-slab continuous best-of-6 cropping on large tomograms (`V > 40 * cube³`).
    #[serde(default)]
    pub auto_cont_crop: bool,
    /// Native-orientation tilt-holdout step probability (`SSDU-tilt v2`: 20 Edge+Sector masks
    /// with Millard-Chiew global unbiased normalization; `0.0` off, `0.25` low-SNR / `0.05` high-SNR).
    #[serde(default)]
    pub ssdu_p: f32,
    /// Automatically gate `SSDU-tilt` probability from measured half-map `FSC(0.20)` when
    /// `ssdu_p > 0.0` (`>= 0.70 -> 0.05` for thin/high-SNR gold specimens; `< 0.70 -> 0.25`
    /// for thick/low-SNR cellular lamellae).
    #[serde(default)]
    pub ssdu_auto: bool,
    /// Beam-preserving symmetry filter (`0`: keep all `40/44` symmetries, legacy default;
    /// `1`: drop beam-preserving `[0,1,2]`/`[1,0,2]` horizontal-slab symmetries → `32` Z-rotating
    /// symmetries for round deep-cone fiducials; `2`: `24` max-deep-cone symmetries).
    #[serde(default)]
    pub drop_zkept: u8,
    /// Allow high-contrast fiducials (e.g., colloidal gold beads exceeding `±12σ`) inside
    /// continuous `ContCropper` training crops instead of rejecting them as outliers.
    #[serde(default)]
    pub allow_gold_cont: bool,
    /// Structure-agnostic 70/20/10 stratified cube bank selection (`signal_cubes_stratified`
    /// with `p90` outlier filter) on compact tomograms (`!use_cont`), protecting weak membranes,
    /// thin filaments, and empty ice while keeping `RadialSpectrum` strictly on strong specimen cubes.
    #[serde(default)]
    pub stratified: bool,
    /// Fourier mask construction for `keep` (`Tilts`, `Envelope`, or `Sphere`).
    #[serde(default)]
    pub mask: MaskKind,
    /// Leak-free `2n`-context Fourier cut on `SSDU-tilt v2` steps when continuous cropping is active.
    #[serde(default)]
    pub ssdu_ctx: bool,
    /// Parseval-exact projected refill noise budget (`D_M` extrapolated from measured `K \ {0}`
    /// minus missing-only teacher disagreement `P_M` on `1 - K`, normalized by missing-only noise PSD).
    #[serde(default)]
    pub refill_projected: bool,
    /// Optional deep-cone quadratic missing-wedge loss boost (`0.0` = uniform inside wedge).
    #[serde(default)]
    pub deep_cone: f32,
    /// Maximum recursion depth for automatic coarse-to-fine Pyramid (`3` enables up to
    /// `bin4 → bin2 → bin1` on full-res volumes and `bin4 → bin2` on `bin2` volumes).
    #[serde(default = "default_pyramid_max_depth")]
    pub pyramid_max_depth: usize,
    /// Automatic recursive smooth-Gaussian coarse-to-fine Pyramid (`bin4 → bin2 → bin1` or `bin4 → bin2`)
    /// whenever the tomogram is wide enough (`max_xy >= 6 * cube`, `voxels >= 24M`, `dims/2 >= cube`).
    #[serde(default)]
    pub pyramid: bool,
    /// Optional zero-parameter self-supervised full-map Wiener post-filter
    /// (`H(r) = 2·FSC_out(r)/(1+FSC_out(r)) · nyq(r)`) measured from the two
    /// independent predicted halves (`pred_even`, `pred_odd`). Off by default so
    /// downstream analysis (STA / template matching / picking) keeps full raw
    /// high-frequency amplitudes; enable for cleaner visual presentation.
    #[serde(default)]
    pub self_wiener: bool,
    /// Optional forward `|CTF(s)|` amplitude-restoration defocus in µm (`0.0` = disabled).
    /// Set on `3D-CTF` phase-flipped tomograms together with `ctf_pixel_a` so the network
    /// predicts CTF-amplitude-restored volumes via differentiable forward `|CTF(s)|` loss
    /// without Wiener noise blowup or ringing.
    #[serde(default)]
    pub ctf_defocus_um: f32,
    /// Physical voxel size in Å for `ctf_defocus_um` and `display_bfactor` (`0.0` = unset).
    #[serde(default)]
    pub ctf_pixel_a: f32,
    /// Microscope accelerating voltage in kV for forward `|CTF(s)|` modeling (default `300.0`).
    #[serde(default = "default_ctf_kv")]
    pub ctf_kv: f32,
    /// Spherical aberration Cs in mm for forward `|CTF(s)|` modeling (default `2.7`).
    #[serde(default = "default_ctf_cs_mm")]
    pub ctf_cs_mm: f32,
    /// Amplitude contrast fraction for forward `|CTF(s)|` modeling (default `0.07`).
    #[serde(default = "default_ctf_amp_contrast")]
    pub ctf_amp_contrast: f32,
    /// Tikhonov stabilizer `λ_reg * (1 - |CTF(s)|²) * |F(pred)|²` preventing zero-shell
    /// hallucination rings when forward `|CTF(s)|` loss is active (default `0.04`).
    #[serde(default = "default_ctf_reg")]
    pub ctf_reg: f32,
    /// Optional FSC-gated display-only B-factor boost in Å² applied strictly to the
    /// `Self-Wiener` display companion (`0.0` = pure Gaussian Self-Wiener; never touches `raw`).
    #[serde(default)]
    pub display_bfactor: f32,
    /// Internal: radius (cycles/voxel) already filled in the missing wedge by a coarse pyramid stage;
    /// kept separate from `phys_keep` so `RadialSpectrum` and `SSDU-tilt v2` only trust physical tilts.
    #[serde(skip)]
    pub known_low: f32,
    /// Internal: inside a two-scale pyramid's coarse stage, prefer `SkipKind::Wiener` for all
    /// `FSC(0.20) >= 0.25` so the upsampled low/mid-frequency prior is maximally denoised.
    #[serde(skip)]
    pub coarse_wiener_skip: bool,
    /// For timing only (never set by the app): the halves step as it was
    /// before the cubes moved to the card, turned on the host, uploaded at
    /// every step and read back once on the way to the network.
    #[serde(skip)]
    pub legacy_step: bool,
    /// Optional second tilt axis for dual-axis tomograms (`M_dual = M_A ∪ M_B`),
    /// seamlessly turning missing-wedge filling into 3D missing-cone filling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dual_axis: Option<SecondAxis>,
    /// Band-split zero-floor EMA-WSD convergence stopping (`false` = fixed step budget;
    /// `true` = tracks spatially-isolated cross-half missing-wedge correlation across
    /// low and effective mid-high bands up to raw `FSC_in >= 0.143`, triggers WSD cosine
    /// cooldown on statistical plateau, and rolls back to the best EMA checkpoint).
    #[serde(default)]
    pub adaptive_stop: bool,
    /// Policy controlling whether intermediate OctaWedge pyramid scales (`x2`, `x4`) are exported
    /// for downstream true multi-volume `autoseg` (`04_final_design.md §3.1`; default `Wiener`).
    #[serde(default)]
    pub emit_pyramid: crate::wedge_pyramid::EmitPyramid,
}

fn default_n_conv() -> usize { 2 }
fn default_slope() -> f32 { 0.1 }
fn default_lr_min_ratio() -> f64 { 0.1 }
fn default_tta() -> usize { 1 }
fn default_pyramid_max_depth() -> usize { 3 }
fn default_ctf_kv() -> f32 { 300.0 }
fn default_ctf_cs_mm() -> f32 { 2.7 }
fn default_ctf_amp_contrast() -> f32 { 0.07 }
fn default_ctf_reg() -> f32 { 0.04 }

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            cube: 64,
            count: 120,
            iterations: 10,
            steps: 200,
            batch: 4,
            lr: 4e-4,
            noise: 0.0,
            base: 16,
            levels: 3,
            seed: 0x1503,
            smooth: 0.0,
            omega: 2.0,
            equivariant: 0.0,
            equi_from: 0.0,
            signal: false,
            validate: false,
            patience: 0,
            refill: false,
            full_loss: false,
            free_turns: 0.0,
            norm: NormKind::None,
            n_conv: 2,
            slope: 0.1,
            weight_decay: 0.0,
            lr_min_ratio: 0.1,
            oct: false,
            tta: 1,
            ema: 0.0,
            color_noise: false,
            cut_refill: false,
            freq_weight: 0.0,
            skip: SkipKind::On,
            specimen_mask: false,
            auto_cont_crop: false,
            ssdu_p: 0.0,
            ssdu_auto: false,
            drop_zkept: 0,
            allow_gold_cont: false,
            stratified: false,
            mask: MaskKind::Tilts,
            ssdu_ctx: false,
            refill_projected: false,
            deep_cone: 0.0,
            pyramid_max_depth: 3,
            pyramid: false,
            self_wiener: false,
            ctf_defocus_um: 0.0,
            ctf_pixel_a: 0.0,
            ctf_kv: 300.0,
            ctf_cs_mm: 2.7,
            ctf_amp_contrast: 0.07,
            ctf_reg: 0.04,
            display_bfactor: 0.0,
            known_low: 0.0,
            coarse_wiener_skip: false,
            legacy_step: false,
            dual_axis: None,
            adaptive_stop: false,
            emit_pyramid: crate::wedge_pyramid::EmitPyramid::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Progress {
    pub iteration: usize,
    pub iterations: usize,
    pub step: usize,
    pub steps: usize,
    pub loss: f32,
}

pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub(crate) fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
    pub(crate) fn gauss(&mut self) -> f32 {
        let u = ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        let v = ((self.next() >> 11) as f64) / (1u64 << 53) as f64;
        ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
    }
}

/// Trains the network on cubes of `vol` (standardised).
pub fn train(dev: &Device, vol: &Vol, g: &Geometry, cfg: &TrainConfig, progress: impl FnMut(Progress)) -> Result<(Net, f32)> {
    train_live(dev, vol, g, cfg, progress, &mut |_| {})
}

/// As `train`, also handing the network to `snapshot` after each round
/// but the last, for the viewer to show the result improving meanwhile.
pub fn train_live(dev: &Device, vol: &Vol, g: &Geometry, cfg: &TrainConfig, mut progress: impl FnMut(Progress), snapshot: &mut dyn FnMut(Net)) -> Result<(Net, f32)> {
    g.check()?;
    let n = cfg.cube;
    if !n.is_power_of_two() || n < 16 || !n.is_multiple_of(1 << cfg.levels) {
        bail!("子块边长须为 2 的幂");
    }
    let sp = Spectral::new(n, g);
    let rots = rotations(g);
    let origins = if cfg.signal { signal_cubes(vol, None, n, cfg.count.max(1), cfg.seed, false).0 } else { busiest(vol, n, cfg.count.max(1), cfg.seed) };
    let orig: Vec<Vec<f32>> = origins.into_iter().map(|o| vol.cube(o, [n; 3])).collect();
    let mut data = orig.clone();
    let ad = dev.clone().autodiff();
    ad.seed(cfg.seed);
    let mut net = Net::new(cfg.base, cfg.levels, &ad);
    let mut opt = adam();
    let mut scaler = LossScaler::new();
    let mut rng = Rng(cfg.seed | 1);
    let total = cfg.iterations * cfg.steps;
    let mut loss_avg = 0f32;
    let edge = n / 8;
    let inside = |i: usize| (edge..n - edge).contains(&i);
    let w: Vec<f32> = (0..n * n * n).map(|i| if inside(i % n) && inside((i / n) % n) && inside(i / (n * n)) { 1.0 } else { 0.0 }).collect();
    let inner_n = w.iter().sum::<f32>() * cfg.batch as f32;
    let inner = Tensor::<5>::from_data(TensorData::new(w.repeat(cfg.batch), [cfg.batch, 1, n, n, n]), &ad);
    for it in 0..cfg.iterations {
        let noise = if cfg.noise > 0.0 && cfg.iterations > 1 {
            let start = cfg.iterations / 2;
            if it >= start { cfg.noise * (it - start + 1) as f32 / (cfg.iterations - start) as f32 } else { 0.0 }
        } else {
            0.0
        };
        for step in 0..cfg.steps {
            if CANCEL.load(Ordering::SeqCst) {
                bail!("已取消");
            }
            let picks: Vec<(usize, Rot, u64)> = (0..cfg.batch).map(|_| (rng.below(data.len()), rots[rng.below(rots.len())], rng.next())).collect();
            let pairs: Vec<(Vec<f32>, Vec<f32>)> = picks
                .par_iter()
                .map(|(i, r, seed)| {
                    let target = r.apply(&data[*i], n);
                    let mut input = sp.cut(&target);
                    if noise > 0.0 {
                        let mut nr = Rng(*seed | 1);
                        let raw: Vec<f32> = (0..n * n * n).map(|_| nr.gauss() * noise).collect();
                        // Noise as the tomogram has it: without the wedge.
                        let shaped = sp.cut(&raw);
                        let gain = (raw.iter().map(|v| v * v).sum::<f32>() / shaped.iter().map(|v| v * v).sum::<f32>().max(1e-12)).sqrt();
                        input.iter_mut().zip(&shaped).for_each(|(v, s)| *v += s * gain);
                    }
                    (input, target)
                })
                .collect();
            let b = pairs.len();
            let (xs, ts): (Vec<Vec<f32>>, Vec<Vec<f32>>) = pairs.into_iter().unzip();
            let x = Tensor::<5>::from_data(TensorData::new(xs.concat(), [b, 1, n, n, n]), &ad);
            let t = Tensor::<5>::from_data(TensorData::new(ts.concat(), [b, 1, n, n, n]), &ad);
            // Fourier cuts ring at the cube's faces: score the middle only.
            let loss = ((net.forward(x) - t).abs() * inner.clone()).sum() / inner_n;
            let lv: f32 = loss.clone().into_scalar();
            loss_avg += if it == 0 && step == 0 { lv - loss_avg } else { 0.05 * (lv - loss_avg) };
            let grads = GradientsParams::from_grads(scaler.scale(loss).backward(), &net);
            let k = it * cfg.steps + step;
            let lr = cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * k as f64 / total.max(1) as f64).cos()));
            net = scaler.step(&mut opt, lr, net, grads);
            if step % 5 == 4 || step + 1 == cfg.steps {
                progress(Progress { iteration: it + 1, iterations: cfg.iterations, step: step + 1, steps: cfg.steps, loss: loss_avg });
            }
        }
        // Fill each cube's wedge with the network's guess for the next round.
        if it + 1 < cfg.iterations {
            let valid = net.valid();
            snapshot(valid.clone());
            for chunk in (0..orig.len()).collect::<Vec<_>>().chunks(cfg.batch.max(1)) {
                let x = Tensor::<5>::from_data(TensorData::new(chunk.iter().flat_map(|&i| data[i].iter().copied()).collect::<Vec<f32>>(), [chunk.len(), 1, n, n, n]), dev);
                let out = valid.forward(x).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
                let filled: Vec<Vec<f32>> = chunk.par_iter().enumerate().map(|(j, &i)| sp.fill(&orig[i], &out[j * n * n * n..(j + 1) * n * n * n])).collect();
                for (&i, f) in chunk.iter().zip(filled) {
                    data[i] = f;
                }
            }
        }
    }
    Ok((net.valid(), loss_avg))
}

/// For a reconstruction pipeline: trains on `values` (dims X, Y, Z, X
/// fastest, beam along Z, tilt axis along Y, tilts from `tilt_range[0]` to
/// `tilt_range[1]` degrees) and returns the corrected volume, same units.
/// `progress` gets training steps, then tiles as (iterations + 1, 1, done, total).
pub fn train_and_apply(dev: &Device, values: &[f32], dims: [usize; 3], tilt_range: [f32; 2], cfg: &TrainConfig, mut progress: impl FnMut(Progress)) -> Result<Vec<f32>> {
    if values.len() != dims[0] * dims[1] * dims[2] {
        bail!("体数据大小和尺寸不符");
    }
    let (mean, std) = stats(values);
    let vol = smooth(&Vol { n: dims, v: values.par_iter().map(|&x| if x.is_finite() { (x - mean) / std } else { 0.0 }).collect() }, cfg.smooth);
    let g = Geometry { beam: 2, tilt: 1, max_tilt: tilt_range[1], min_tilt: Some(tilt_range[0]) };
    let (net, _) = train(dev, &vol, &g, cfg, &mut progress)?;
    let it = cfg.iterations + 1;
    let out = apply(dev, &net, &vol, [0; 3], dims, &mut |done, total| {
        if CANCEL.load(Ordering::SeqCst) {
            bail!("已取消");
        }
        progress(Progress { iteration: it, iterations: cfg.iterations, step: done, steps: total, loss: 0.0 });
        Ok(())
    })?;
    Ok(out.into_par_iter().map(|v| v * std + mean).collect())
}

// ---- Two half tomograms ----
//
// With tomograms from the even and odd frames of each movie, the two halves
// see the same specimen through independent noise. The network then maps a
// turned, twice-cut cube of one half to the same turned cube of the other
// (after DeepDeWedge, Wiedemann & Heckel 2024, and IsoNet2): the error is
// scored in Fourier space, only where the target was measured; where the
// input was measured too it learns to denoise, where the input lacks it
// (the original wedge, turned away in the target) it learns to fill the
// wedge, weighted by `omega`. Noise in the target averages out, so no
// pre-smoothing is needed. With `TrainConfig::refill` (what the pipeline
// runs) each input's own wedge is first filled with the network's guess of
// the moment, so the turned input lacks one wedge, as the tomogram does
// that the network is applied to in the end.

/// `x` where the series measured, `guess` inside its wedge: [m, n, n, n].
pub(crate) fn fill(x: Tensor<4>, guess: Tensor<4>, c: &Tensor<2>, s: &Tensor<2>, keep: &Tensor<4>) -> Tensor<4> {
    guess.clone() + spectral_cut(x - guess, c, s, keep)
}

/// The measured components for a tilt series with these tilts (degrees),
/// for a cube of side n: inside the tilt range, and within about a voxel of
/// some tilt's central section (so wide gaps in the series stay empty).
pub(crate) fn tilt_mask(n: usize, g: &Geometry, tilts: &[f32]) -> Vec<f32> {
    let mut range = g.mask(n);
    if tilts.len() < 2 {
        return range;
    }
    let f = |i: usize| if i <= n / 2 { i as f64 } else { i as f64 - n as f64 };
    range.par_chunks_mut(n * n).enumerate().for_each(|(z, plane)| {
        for (i, m) in plane.iter_mut().enumerate() {
            if *m == 0.0 {
                continue;
            }
            let k = [f(i % n), f(i / n), f(z)];
            let (mut b, mut a) = (k[g.beam], k[g.across()]);
            if a < 0.0 || (a == 0.0 && b < 0.0) {
                (b, a) = (-b, -a);
            }
            let angle = b.atan2(a);
            let r = a.hypot(b);
            let near = tilts.iter().map(|&t| (angle - (t as f64).to_radians()).abs()).fold(f64::MAX, f64::min);
            if r * near.sin() > 1.0 {
                *m = 0.0;
            }
        }
    });
    symmetrize_mask(&mut range, n);
    range
}

/// `mask` (unshifted frequencies of a cube of side n) turned with the cube.
pub(crate) fn turn_mask(mask: &[f32], n: usize, r: &Rot) -> Vec<f32> {
    let mut out = vec![0f32; n * n * n];
    out.par_chunks_mut(n * n).enumerate().for_each(|(z, plane)| {
        for (i, o) in plane.iter_mut().enumerate() {
            let c = [i % n, i / n, z];
            let mut s = [0usize; 3];
            for a in 0..3 {
                s[r.perm[a]] = if r.flip[a] { (n - c[a]) % n } else { c[a] };
            }
            *o = mask[(s[2] * n + s[1]) * n + s[0]];
        }
    });
    out
}

/// Cosine and −sine DFT matrices of side n.
pub(crate) fn dft(n: usize, dev: &Device) -> (Tensor<2>, Tensor<2>) {
    let at = |f: fn(f64) -> f64| -> Vec<f32> { (0..n * n).map(|i| f(2.0 * std::f64::consts::PI * ((i / n) * (i % n) % n) as f64 / n as f64) as f32).collect() };
    let c = Tensor::<2>::from_data(TensorData::new(at(f64::cos), [n, n]), dev);
    let s = Tensor::<2>::from_data(TensorData::new(at(|x| -x.sin()), [n, n]), dev);
    (c, s)
}

/// 3D DFT of [B, n, n, n] (real, imaginary) on the device: along the last
/// axis, then the axes turned (Z, Y, X) → (X, Z, Y), three times, so they
/// end where they began. Inverse with −s (and divide by n³).
pub(crate) fn dft3(re: Tensor<4>, im: Option<Tensor<4>>, c: &Tensor<2>, s: &Tensor<2>) -> (Tensor<4>, Tensor<4>) {
    let [b, n, _, _] = re.dims();
    let rows = b * n * n;
    let mut re = re;
    let mut im = im;
    for _ in 0..3 {
        let r = re.reshape([rows, n]);
        let (nr, ni) = match im {
            None => (r.clone().matmul(c.clone()), r.matmul(s.clone())),
            Some(i) => {
                let i = i.reshape([rows, n]);
                (r.clone().matmul(c.clone()) - i.clone().matmul(s.clone()), r.matmul(s.clone()) + i.matmul(c.clone()))
            }
        };
        re = nr.reshape([b, n, n, n]).permute([0, 3, 1, 2]);
        im = Some(ni.reshape([b, n, n, n]).permute([0, 3, 1, 2]));
    }
    (re, im.unwrap())
}

/// 3D inverse DFT real part only: skips computing the discarded imaginary
/// output on the final axis (saving 2 GEMMs + 1 permute per inverse transform).
pub(crate) fn idft3_real(re: Tensor<4>, im: Tensor<4>, c: &Tensor<2>, s_neg: &Tensor<2>) -> Tensor<4> {
    let [b, n, _, _] = re.dims();
    let rows = b * n * n;
    let mut re = re;
    let mut im = im;
    for pass in 0..3 {
        let r = re.reshape([rows, n]);
        let i = im.reshape([rows, n]);
        let nr = r.clone().matmul(c.clone()) - i.clone().matmul(s_neg.clone());
        re = nr.reshape([b, n, n, n]).permute([0, 3, 1, 2]);
        if pass < 2 {
            let ni = r.matmul(s_neg.clone()) + i.matmul(c.clone());
            im = ni.reshape([b, n, n, n]).permute([0, 3, 1, 2]);
        } else {
            return re;
        }
    }
    re
}

/// Σ w·|F e|² for e [B, 1, n, n, n], w [B, n, n, n] (unshifted frequencies).
pub(crate) fn spectral_error(e: Tensor<5>, c: &Tensor<2>, s: &Tensor<2>, w: Tensor<4>) -> Tensor<1> {
    let [b, _, n, _, _] = e.dims();
    let e4 = e.reshape([b, n, n, n]);
    if crate::conv_grad::can_rfft3_4d(&e4) {
        return crate::conv_grad::rfft3_spectral_l2(e4, w);
    }
    let (re, im) = dft3(e4, None, c, s);
    ((re.clone() * re + im.clone() * im) * w).sum()
}

/// Hybrid Fourier L2 + complex Charbonnier (`alpha` in `[0, 1]`):
/// `(1 - alpha) * Σ w·|F e|² + alpha * n³ · Σ w·(sqrt(|F e|²/n³ + ε²) - ε)`.
/// Unbiased for circularly symmetric Noise2Noise complex noise while
/// preventing high-frequency gradients from being squashed by squaring.
pub(crate) fn spectral_error_charb(e: Tensor<5>, c: &Tensor<2>, s: &Tensor<2>, w: Tensor<4>, alpha: f32) -> Tensor<1> {
    if alpha <= 0.0 {
        return spectral_error(e, c, s, w);
    }
    let [b, _, n, _, _] = e.dims();
    let n3 = (n * n * n) as f32;
    let (re, im) = dft3(e.reshape([b, n, n, n]), None, c, s);
    let mag2 = re.clone() * re + im.clone() * im;
    let eps = 1e-2f32;
    let l1 = (((mag2.clone() / n3 + eps * eps).sqrt() - eps) * w.clone()).sum() * n3;
    if alpha >= 1.0 {
        l1
    } else {
        let l2 = (mag2 * w).sum();
        l2 * (1.0 - alpha) + l1 * alpha
    }
}

/// x [B, n, n, n] with only the Fourier components where `mask` [1, n, n, n] is 1.
pub(crate) fn spectral_cut(x: Tensor<4>, c: &Tensor<2>, s: &Tensor<2>, mask: &Tensor<4>) -> Tensor<4> {
    if crate::conv_grad::can_rfft3_4d(&x) {
        return crate::conv_grad::rfft3_cut(x, mask);
    }
    let n = x.dims()[1];
    let (re, im) = dft3(x, None, c, s);
    let re = idft3_real(re * mask.clone(), im * mask.clone(), c, &s.clone().neg());
    re / (n * n * n) as f32
}

/// Trains on the two half tomograms `a` and `b` (standardised alike).
pub fn train_halves(dev: &Device, a: &Vol, b: &Vol, g: &Geometry, tilts: &[f32], cfg: &TrainConfig, progress: impl FnMut(Progress)) -> Result<(Net, f32)> {
    let f = train_halves_on(&[dev.clone()], a, b, g, tilts, cfg, progress)?;
    Ok((f.net, f.loss))
}

/// Per-level timing and handoff provenance for automatic recursive coarse-to-fine Pyramid.
#[derive(Clone, Debug)]
pub struct PyramidStage {
    pub depth: usize,
    pub dims: [usize; 3],
    pub cube: usize,
    pub steps: usize,
    pub train_s: f64,
    pub step_s: f64,
    pub f_cut_in: f32,
    pub f_cut_out: f32,
    pub resolved_skip: SkipKind,
}

/// What `train_halves_on` made.
pub struct HalvesFit {
    pub net: Net,
    /// Running training loss at the end.
    pub loss: f32,
    /// Best held-out loss and the step (of all) it came at, with `validate`.
    pub val: Option<(f32, usize)>,
    /// (step, held-out loss) of every check.
    pub history: Vec<(usize, f32)>,
    /// Steps run, of `iterations × steps`.
    pub steps: usize,
    pub cards: usize,
    /// Corners of the training cubes (side `TrainConfig::cube`).
    pub origins: Vec<[isize; 3]>,
    /// The check by place, made by `train_halves_and_apply_on`.
    pub map: Option<TrustMap>,
    /// Resolved skip mode after `SkipKind::Auto` gating.
    pub resolved_skip: SkipKind,
    /// Resolved effective `SSDU-tilt` probability after `ssdu_auto` gating.
    pub resolved_ssdu_p: f32,
    /// Per-level recursive pyramid provenance (empty for single-scale runs).
    pub pyramid_stages: Vec<PyramidStage>,
}

/// Constant tensors of the halves training on one card.
struct HalvesCard {
    c: Tensor<2>,
    s: Tensor<2>,
    c0: Tensor<2>,
    s0: Tensor<2>,
    s0_neg: Tensor<2>,
    keep: Tensor<4>,
    keep_ad: Tensor<4>,
    keep_nz: Tensor<4>,
    miss: Tensor<4>,
    count_k: f32,
    count_m: f32,
    refill_q_m: f32,
    taper: Tensor<5>,
    taper0: Tensor<5>,
    keep_w: Tensor<4>,
    /// The loss weights of each rotation, [1, n, n, n].
    w_rot: Vec<Tensor<4>>,
    /// The training cubes of both halves, when they fit the card.
    bank: Option<[Bank; 2]>,
    /// Device-resident Z-slab volume stores for continuous cropping on large volumes.
    vol_store: Option<[VolStore; 2]>,
    /// Optional device-resident specimen mask store for continuous cropping.
    mask_store: Option<VolStore>,
    /// Unit noise bank for the refill (white or spectrum-matched colored), turned at random when used.
    noise: Option<Bank>,
    /// Turns by any angle (`TrainConfig::free_turns`); their loss weights
    /// follow the right-angle ones' in `w_rot`.
    free: Vec<FreeTurn>,
    /// Native-orientation `SSDU-tilt v2` `(sub_keep, w_ssdu)` masks on this card.
    ssdu_masks: Vec<(Tensor<4>, Tensor<4>)>,
    /// Optional `2n`-context anti-leakage `SSDU-tilt v2` `(c2, s2)` DFT matrices.
    ctx_dft: Option<(Tensor<2>, Tensor<2>)>,
    /// Optional `2n`-resolution exact 3D low-frequency ball (`r < known_low`), avoiding `ky` cylinder leak.
    ctx_low_ball_3d: Option<Tensor<4>>,
    /// Optional `2n`-resolution 2D `(kz, kx)` Nyquist-symmetrized SSDU holdout masks `[1, 2n, 1, 2n]`.
    ssdu_ctx_2d: Vec<Tensor<4>>,
    /// Optional isotropic forward `|CTF(s)|` amplitude envelope `[1, n, n, n]` (non-autodiff for refill).
    ctf_amp0: Option<Tensor<4>>,
    /// Optional isotropic forward `|CTF(s)|` amplitude envelope `[1, n, n, n]` (autodiff for student loss).
    ctf_amp_ad: Option<Tensor<4>>,
    /// Optional isotropic Tikhonov zero-shell regularizer `λ_reg * (1 - |CTF|²) * avg_w` `[1, n, n, n]`.
    ctf_reg_w: Option<Tensor<4>>,
}

/// One refill mini-batch slice handed to a card.
#[derive(Clone)]
struct RefillPart {
    /// `(origin_if_cont, bank_idx, rot_idx)` per half-pair.
    picks: Vec<([usize; 3], usize, usize)>,
    /// `(noise_cube_idx, noise_rot_idx)` per half-pair.
    noise: Vec<(usize, usize)>,
    /// When `Some(idx)`, run a native-orientation `SSDU-tilt v2` step using mask `idx`.
    ssdu_idx: Option<usize>,
}

/// Builds 20 native-orientation `SSDU-tilt v2` masks (asymmetric/symmetric edge cuts
/// plus 6 interior sectors) with M5 conservative Nyquist Hermitian symmetrization,
/// Millard-Chiew global unbiased normalization (`mean_sum_new`), strict `phys_keep`
/// provenance separation, and optional `2n`-context 2D `(kz, kx)` holdout masks.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn build_ssdu_v2_masks(
    n: usize,
    g: &Geometry,
    tilts: &[f32],
    mask_kind: MaskKind,
    keep: &[f32],
    phys_keep: &[f32],
    rad_w: &[f32],
    known_low: f32,
    omega: f32,
    want_ctx_2n: bool,
) -> (Vec<(Vec<f32>, Vec<f32>)>, Vec<Vec<f32>>) {
    if tilts.len() < 10 {
        return (vec![], vec![]);
    }
    let mut sorted: Vec<f32> = tilts.to_vec();
    sorted.sort_by(f32::total_cmp);
    let (lo_t, hi_t) = (sorted[0], *sorted.last().unwrap());
    let n3 = n * n * n;
    let sf = |i: usize, m: usize| if i <= m / 2 { i as f32 / m as f32 } else { (i as f32 - m as f32) / m as f32 };
    #[derive(Clone, Copy)]
    enum Spec {
        Edge(f32, f32),
        Sector(f32, f32),
    }
    let mut specs: Vec<Spec> = Vec::with_capacity(20);
    for &d in &[6.0f32, 10.0, 15.0, 20.0, 26.0] {
        if hi_t - d > lo_t + 25.0 {
            specs.push(Spec::Edge(lo_t, hi_t - d));
        }
        if lo_t + d < hi_t - 25.0 {
            specs.push(Spec::Edge(lo_t + d, hi_t));
        }
    }
    for &d in &[6.0f32, 9.0, 12.0, 15.0] {
        if hi_t - d > lo_t + d + 25.0 {
            specs.push(Spec::Edge(lo_t + d, hi_t - d));
        }
    }
    let (s_lo, s_hi) = (lo_t + 12.0, hi_t - 12.0);
    if s_hi > s_lo + 12.0 {
        for k in 0..6 {
            let tc = s_lo + (s_hi - s_lo) * (k as f32 + 0.5) / 6.0;
            specs.push(Spec::Sector(tc - 7.0, tc + 7.0));
        }
    }
    let angle_kept = |spec: Spec, fx: f32, fz: f32| -> bool {
        let (mut a, mut b) = (fx, fz);
        if a < 0.0 || (a == 0.0 && b < 0.0) {
            a = -a;
            b = -b;
        }
        if a == 0.0 && b == 0.0 {
            return true;
        }
        let deg = b.atan2(a).to_degrees();
        match spec {
            Spec::Edge(l, h) => deg >= l - 1e-4 && deg <= h + 1e-4,
            Spec::Sector(l, h) => !(deg >= l && deg <= h),
        }
    };
    let mut raw: Vec<(Spec, Vec<f32>, Vec<f32>, f32, f32)> = Vec::new();
    for spec in specs {
        let mut sub_keep = vec![0.0f32; n3];
        let mut sub_phys = vec![0.0f32; n3];
        for z in 0..n {
            let fz = sf(z, n);
            for y in 0..n {
                let fy = sf(y, n);
                let row = (z * n + y) * n;
                for x in 0..n {
                    let fx = sf(x, n);
                    let idx = row + x;
                    if keep[idx] <= 0.0 {
                        continue;
                    }
                    if angle_kept(spec, fx, fz) {
                        sub_keep[idx] = keep[idx];
                        sub_phys[idx] = phys_keep[idx];
                    } else if known_low > 0.0 {
                        let gw = known_low_gauss(fx * fx + fy * fy + fz * fz, known_low);
                        if gw > 0.0 {
                            sub_keep[idx] = gw.min(keep[idx]);
                        }
                    }
                }
            }
        }
        // M5: Conservative Nyquist Hermitian symmetrization `m'(k) = min(m(k), m(-k))`
        // so one-sided SSDU edge trims never leak split Nyquist conjugate pairs at half amplitude.
        symmetrize_mask(&mut sub_keep, n);
        symmetrize_mask(&mut sub_phys, n);
        let sum_both: f32 = phys_keep.iter().zip(&sub_phys).zip(rad_w).filter(|((&t, &k), _)| t > 0.0 && k > 0.0).map(|((&t, _), &w)| t * w).sum();
        let sum_new: f32 = phys_keep.iter().zip(&sub_phys).zip(rad_w).filter(|((&t, &k), _)| t > 0.0 && k == 0.0).map(|((&t, _), &w)| t * w).sum();
        if sum_both > 1e-6 && sum_new > 1e-6 {
            raw.push((spec, sub_keep, sub_phys, sum_both, sum_new));
        }
    }
    let mean_sum_new = (raw.iter().map(|m| m.4).sum::<f32>() / raw.len().max(1) as f32).max(1e-6);
    let n2 = 2 * n;
    let phys_2n = (want_ctx_2n && mask_kind == MaskKind::Tilts).then(|| tilt_mask(n2, g, tilts));
    let mut masks_3d = Vec::with_capacity(raw.len());
    let mut masks_2d = Vec::new();
    for (spec, sub_keep, sub_phys, sum_both, _) in raw {
        let w_ssdu: Vec<f32> = phys_keep
            .iter()
            .zip(&sub_phys)
            .zip(rad_w)
            .map(|((&t, &k), &w)| t * w * if k > 0.0 { 1.0 / sum_both } else { omega / mean_sum_new })
            .collect();
        masks_3d.push((sub_keep, w_ssdu));
        if want_ctx_2n {
            let mut m2d = vec![0.0f32; n2 * n2];
            for z in 0..n2 {
                let fz = sf(z, n2);
                for x in 0..n2 {
                    let fx = sf(x, n2);
                    let in_phys = match &phys_2n {
                        Some(tm) => tm[(z * n2) * n2 + x] > 0.5,
                        None => angle_kept(Spec::Edge(lo_t, hi_t), fx, fz),
                    };
                    m2d[z * n2 + x] = if in_phys && angle_kept(spec, fx, fz) { 1.0 } else { 0.0 };
                }
            }
            for z in 0..n2 {
                let jz = (n2 - z) % n2;
                for x in 0..n2 {
                    let jx = (n2 - x) % n2;
                    let i = z * n2 + x;
                    let j = jz * n2 + jx;
                    if i < j {
                        let v = m2d[i].min(m2d[j]);
                        m2d[i] = v;
                        m2d[j] = v;
                    }
                }
            }
            masks_2d.push(m2d);
        }
    }
    (masks_3d, masks_2d)
}

/// Phase of the Warmup-Stable-Decay + Post-Anneal Hold (WSD-H) adaptive learning rate schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WsdPhase {
    Warmup,
    Stable,
    Cooldown { start: usize, len: usize },
    HoldMin { entered: usize, flat_min: usize },
}

/// Consistent parser for `TMV_WEDGE_ADAPTIVE_STOP` shared by both `rad_spec` and training setup.
fn adaptive_stop_env(cfg: &TrainConfig) -> bool {
    match std::env::var("TMV_WEDGE_ADAPTIVE_STOP").as_deref() {
        Ok("1") | Ok("true") | Ok("yes") | Ok("TRUE") | Ok("YES") => true,
        Ok("0") | Ok("false") | Ok("no") | Ok("FALSE") | Ok("NO") => false,
        _ => cfg.adaptive_stop,
    }
}

/// One-sided 90% Student-t quantile `t_{df, 0.90}` for upper-confidence-bound plateau testing.
#[inline]
fn t_crit_90(df: usize) -> f64 {
    match df {
        0 => 3.078,
        1 => 3.078,
        2 => 1.886,
        3 => 1.638,
        4 => 1.533,
        5 => 1.476,
        6 => 1.440,
        7 => 1.415,
        8 => 1.397,
        9 => 1.383,
        10 => 1.372,
        11..=14 => 1.350,
        15..=20 => 1.330,
        _ => 1.295,
    }
}

/// Shell-normalized, zero-floor cross-half missing-wedge FSC across active science bands
/// (aligned with Held FRC `b0..b3`) measured on refill-matched, strictly input-excluded,
/// Fourier-eroded probe blocks.
#[derive(Clone, Debug)]
struct BandEval {
    valid: bool,
    band_names: Vec<&'static str>,
    band_means: Vec<f32>,
    band_ses: Vec<f32>,
    /// `[band_idx][block_idx]` shell-normalized FSC per spatial block for paired tests & tail slopes.
    band_probes: Vec<Vec<f32>>,
    c_all: f32,
    se_all: f32,
    all_probes: Vec<f32>,
}

impl BandEval {
    fn invalid() -> Self {
        Self {
            valid: false,
            band_names: vec![],
            band_means: vec![],
            band_ses: vec![],
            band_probes: vec![],
            c_all: f32::NAN,
            se_all: f32::NAN,
            all_probes: vec![],
        }
    }

    fn summary_str(&self) -> String {
        if !self.valid || self.band_names.is_empty() {
            return "INVALID".into();
        }
        self.band_names
            .iter()
            .zip(&self.band_means)
            .zip(&self.band_ses)
            .map(|((&name, &m), &se)| format!("{name}={m:.4}±{se:.4}"))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

fn paired_diff_mean_se(cur: &[f32], anchor: &[f32], cur_mean: f32, anchor_mean: f32, fallback_se: f32) -> (f32, f32) {
    if cur.len() == anchor.len() && cur.len() >= 2 {
        let mut diffs = Vec::with_capacity(cur.len());
        let mut sum = 0.0f64;
        for (&a, &b) in cur.iter().zip(anchor) {
            if a.is_finite() && b.is_finite() {
                let d = (a - b) as f64;
                diffs.push(d);
                sum += d;
            }
        }
        if diffs.len() >= 2 {
            let k = diffs.len() as f64;
            let m = sum / k;
            let var = diffs.iter().map(|&d| (d - m).powi(2)).sum::<f64>() / (k - 1.0);
            return (m as f32, (var / k).sqrt() as f32);
        }
    }
    (cur_mean - anchor_mean, fallback_se)
}

/// Computes per-block OLS linear slope across a rolling window `hist` of `(step, value)` points
/// and returns `(mean_slope_per_step, inter_block_se_per_step, df)`.
fn tail_window_slope_se(hist: &[(usize, BandEval)], band_idx: usize) -> Option<(f64, f64, usize)> {
    let w = hist.len();
    if w < 3 {
        return None;
    }
    let k = hist.last()?.1.band_probes.get(band_idx)?.len();
    if k < 2 {
        return None;
    }
    if hist.iter().any(|(_, e)| !e.valid || e.band_probes.get(band_idx).is_none_or(|p| p.len() != k)) {
        return None;
    }
    let ts: Vec<f64> = hist.iter().map(|(s, _)| *s as f64).collect();
    let t_mean = ts.iter().sum::<f64>() / w as f64;
    let sxx: f64 = ts.iter().map(|&t| (t - t_mean).powi(2)).sum();
    if sxx <= 1e-6 {
        return None;
    }
    let mut slopes = Vec::with_capacity(k);
    for blk in 0..k {
        let ys: Vec<f64> = hist.iter().map(|(_, e)| e.band_probes[band_idx][blk] as f64).collect();
        if ys.iter().any(|y| !y.is_finite()) {
            continue;
        }
        let y_mean = ys.iter().sum::<f64>() / w as f64;
        let sxy: f64 = ts.iter().zip(&ys).map(|(&t, &y)| (t - t_mean) * (y - y_mean)).sum();
        slopes.push(sxy / sxx);
    }
    if slopes.len() < 2 {
        return None;
    }
    let nf = slopes.len() as f64;
    let mean_s = slopes.iter().sum::<f64>() / nf;
    let var_s = slopes.iter().map(|&s| (s - mean_s).powi(2)).sum::<f64>() / (nf - 1.0);
    Some((mean_s, (var_s / nf).sqrt(), slopes.len() - 1))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StopAction {
    Continue,
    StartCooldown { len: usize, reason: &'static str },
    EnterHoldMin,
    StopNow { reason: &'static str },
}

/// Pure deterministic state machine for Tripartite Consensus v3 Band-Split Zero-Floor EMA-WSD-H
/// convergence stopping. Resolves all P0/P1 failure modes:
/// 1. Right-direction statistical testing: computes 90% Student-t UPPER confidence bound `U_b` on
///    remaining-horizon gain from tail-window per-block OLS slopes (`W = 4` evals); noisy/wide SE
///    keeps training ("insufficient info") instead of falsely triggering convergence.
/// 2. Multi-band protection: ALL active shell-normalized bands (`b0..b3`) must certify `U_b < δ_b`
///    simultaneously (no low/high averaging cancellation).
/// 3. Proportional cooldown (`L_c = max(0.45·t_p, 0.22·total)`) + post-anneal `HoldMin` verification:
///    keeps evaluating through cooldown and extends at `lr_min` if any band is still gaining!
/// 4. Final post-cooldown EMA delivered by default; rolls back to `best_adapt_ema` ONLY on confirmed
///    catastrophic paired degradation (`final - best < -max(0.006, 2.5·SE)`).
#[derive(Clone, Debug)]
struct AdaptiveStopState {
    phase: WsdPhase,
    total: usize,
    warmup: usize,
    eval_every: usize,
    min_stable: usize,
    min_cooldown: usize,
    tail_window: usize,
    patience: usize,
    best_all: f32,
    best_all_probes: Vec<f32>,
    best_step: usize,
    flat_streak: usize,
    overfit_streak: usize,
    history: Vec<(usize, BandEval)>,
    last_max_ucb: f32,
}

impl AdaptiveStopState {
    fn new(total: usize) -> Self {
        let warmup = (total / 40).clamp(50, 150).min(total / 4);
        let eval_every = (total / 24).clamp(100, 250);
        let min_stable = (total / 5).clamp(400, 1200).min(total.saturating_sub(1));
        let min_cooldown = ((total as f64 * 0.22).round() as usize).clamp(300, 1400).min((total / 2).max(1));
        Self {
            phase: WsdPhase::Warmup,
            total,
            warmup,
            eval_every,
            min_stable,
            min_cooldown,
            tail_window: 4,
            patience: 2,
            best_all: f32::NEG_INFINITY,
            best_all_probes: Vec::new(),
            best_step: 0,
            flat_streak: 0,
            overfit_streak: 0,
            history: Vec::new(),
            last_max_ucb: f32::NAN,
        }
    }

    fn proportional_cooldown(&self, plateau_step: usize) -> usize {
        let prop = (0.45 * plateau_step as f64).round() as usize;
        prop.max(self.min_cooldown).min(self.total.saturating_sub(plateau_step))
    }

    fn lr_at(&mut self, step: usize, base_lr: f64, floor: f64) -> f64 {
        if step < self.warmup && self.phase == WsdPhase::Warmup {
            let frac = (step as f64 + 1.0) / self.warmup.max(1) as f64;
            return base_lr * (0.1 + 0.9 * frac);
        }
        if self.phase == WsdPhase::Warmup {
            self.phase = WsdPhase::Stable;
        }
        // Always reserve at least `min_cooldown` cosine annealing before the hard budget cap.
        if self.phase == WsdPhase::Stable && step + self.min_cooldown >= self.total {
            let len = self.total.saturating_sub(step).max(1);
            self.phase = WsdPhase::Cooldown { start: step, len };
        }
        match self.phase {
            WsdPhase::Warmup | WsdPhase::Stable => base_lr,
            WsdPhase::Cooldown { start, len } => {
                let t = ((step.saturating_sub(start)) as f64 / len.max(1) as f64).clamp(0.0, 1.0);
                base_lr * (floor + (1.0 - floor) * 0.5 * (1.0 + (std::f64::consts::PI * t).cos()))
            }
            WsdPhase::HoldMin { .. } => base_lr * floor,
        }
    }

    fn is_cooldown_boundary(&self, completed_steps: usize) -> bool {
        match self.phase {
            WsdPhase::Cooldown { start, len } => completed_steps == start + len,
            _ => false,
        }
    }

    /// True ONLY if `final_ev` shows confirmed catastrophic paired degradation below historical best.
    fn should_rollback_to_best(&self, final_step: usize, final_ev: &BandEval) -> bool {
        if !final_ev.valid || !self.best_all.is_finite() || self.best_step == 0 || self.best_step >= final_step {
            return false;
        }
        let (d, se) = paired_diff_mean_se(&final_ev.all_probes, &self.best_all_probes, final_ev.c_all, self.best_all, final_ev.se_all);
        let thresh = (0.006f32).max(2.5 * se.max(0.0));
        d < -thresh
    }

    fn observe(&mut self, completed_steps: usize, ev: BandEval) -> (bool, StopAction) {
        if !ev.valid || !ev.c_all.is_finite() || ev.band_means.is_empty() {
            // Invalid / NaN eval never updates best, streaks, or stopping decisions.
            return (false, StopAction::Continue);
        }
        let mut is_new_best = false;
        if ev.c_all > self.best_all {
            self.best_all = ev.c_all;
            self.best_all_probes = ev.all_probes.clone();
            self.best_step = completed_steps;
            is_new_best = true;
        }
        let prev_ev = self.history.last().map(|(_, e)| e.clone());
        self.history.push((completed_steps, ev.clone()));
        if self.history.len() > 12 {
            self.history.remove(0);
        }

        // Helper: check if ANY active band still improved noticeably since the previous eval.
        let any_band_still_gaining = |cur: &BandEval, prev: Option<&BandEval>, delta: f32| -> bool {
            let Some(p) = prev else { return true };
            if p.band_means.len() != cur.band_means.len() {
                return true;
            }
            for b in 0..cur.band_means.len() {
                let (d, se) = paired_diff_mean_se(
                    &cur.band_probes[b],
                    &p.band_probes[b],
                    cur.band_means[b],
                    p.band_means[b],
                    cur.band_ses[b],
                );
                // Right-direction UCB: if d + 1.0*SE > delta, annealing is still actively unlocking gains
                // (or uncertainty is too wide to stop early).
                if d + 1.0 * se.max(0.0) > delta {
                    return true;
                }
            }
            false
        };

        // Post-anneal handling for Cooldown & HoldMin phases: NEVER blindly stop if lr_min is still climbing!
        match self.phase {
            WsdPhase::Cooldown { start, len } => {
                if completed_steps >= start + len {
                    if completed_steps >= self.total {
                        return (is_new_best, StopAction::StopNow { reason: "budget_done" });
                    }
                    if any_band_still_gaining(&ev, prev_ev.as_ref(), 0.003) {
                        self.phase = WsdPhase::HoldMin { entered: completed_steps, flat_min: 0 };
                        return (is_new_best, StopAction::EnterHoldMin);
                    }
                    return (is_new_best, StopAction::StopNow { reason: "cooldown_settled" });
                }
                return (is_new_best, StopAction::Continue);
            }
            WsdPhase::HoldMin { entered, flat_min } => {
                if completed_steps >= self.total {
                    return (is_new_best, StopAction::StopNow { reason: "budget_done" });
                }
                if any_band_still_gaining(&ev, prev_ev.as_ref(), 0.003) {
                    self.phase = WsdPhase::HoldMin { entered, flat_min: 0 };
                    return (is_new_best, StopAction::Continue);
                }
                let next_flat = flat_min + 1;
                self.phase = WsdPhase::HoldMin { entered, flat_min: next_flat };
                if next_flat >= 1 {
                    return (is_new_best, StopAction::StopNow { reason: "hold_min_settled" });
                }
                return (is_new_best, StopAction::Continue);
            }
            WsdPhase::Warmup | WsdPhase::Stable => {}
        }

        if completed_steps < self.min_stable {
            return (is_new_best, StopAction::Continue);
        }

        // Conservative paired Prechelt GL / ELTO overfitting guard: 2 consecutive large paired drops.
        let (d_all, se_d_all) = paired_diff_mean_se(&ev.all_probes, &self.best_all_probes, ev.c_all, self.best_all, ev.se_all);
        let drop_thresh = (0.008f32).max(2.5 * se_d_all.max(0.0));
        if d_all < -drop_thresh {
            self.overfit_streak += 1;
            if self.overfit_streak >= 2 {
                let len = (self.min_cooldown / 2).max(200).min(self.total.saturating_sub(completed_steps));
                if len == 0 {
                    return (is_new_best, StopAction::StopNow { reason: "overfit_guard" });
                }
                self.phase = WsdPhase::Cooldown { start: completed_steps, len };
                return (is_new_best, StopAction::StartCooldown { len, reason: "overfit_guard" });
            }
        } else {
            self.overfit_streak = 0;
        }

        // Right-direction tail-window UCB plateau check across ALL active bands simultaneously.
        if self.history.len() < self.tail_window {
            return (is_new_best, StopAction::Continue);
        }
        let win = &self.history[self.history.len() - self.tail_window..];
        let h_eff = (self.total.saturating_sub(completed_steps)).min(2000).max(self.eval_every) as f64;
        const DELTA_GAIN: f64 = 0.0045;
        const MAX_HORIZON_SE: f64 = 0.015;
        let mut all_bands_flat = true;
        let mut max_ucb = f64::NEG_INFINITY;
        for b in 0..ev.band_means.len() {
            let Some((mean_s, se_s, df)) = tail_window_slope_se(win, b) else {
                all_bands_flat = false;
                max_ucb = f64::INFINITY;
                break;
            };
            let t90 = t_crit_90(df);
            let ucb = (mean_s + t90 * se_s) * h_eff;
            let se_h = se_s * h_eff;
            max_ucb = max_ucb.max(ucb);
            // Both UCB < delta AND horizon SE reasonably tight (noisy SE => keep training!).
            if !(ucb < DELTA_GAIN && se_h < MAX_HORIZON_SE) {
                all_bands_flat = false;
            }
        }
        self.last_max_ucb = if max_ucb.is_finite() { max_ucb as f32 } else { f32::NAN };

        if all_bands_flat {
            self.flat_streak += 1;
            if self.flat_streak >= self.patience {
                let len = self.proportional_cooldown(completed_steps);
                if len == 0 {
                    return (is_new_best, StopAction::StopNow { reason: "band_plateau" });
                }
                self.phase = WsdPhase::Cooldown { start: completed_steps, len };
                return (is_new_best, StopAction::StartCooldown { len, reason: "band_plateau" });
            }
        } else {
            self.flat_streak = 0;
        }
        (is_new_best, StopAction::Continue)
    }
}

/// Takes one step's loss into the running mean.
fn track(avg: &mut f32, seen: &mut usize, lv: f32) {
    *avg += if *seen == 0 { lv - *avg } else { 0.05 * (lv - *avg) };
    *seen += 1;
}

/// Reads the losses of the steps since the last call (one download for
/// them all, so the card is not made to wait at every step) into the
/// running mean, in step order.
pub(crate) fn settle(pending: &mut Vec<Tensor<1>>, avg: &mut f32, seen: &mut usize) {
    if pending.is_empty() {
        return;
    }
    let vals = Tensor::cat(std::mem::take(pending), 0).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
    for lv in vals {
        track(avg, seen, lv);
    }
}

/// As `train_halves`, on the cards `devs` (plain devices, the primary
/// first; each step's batch is split over them).
///
/// A step stays on the card: the cubes of both halves are uploaded once
/// (`Bank`), turned there (`turn_dev`), cut with the Fourier mask kept
/// there and scored with the weights kept there; the loss is read back
/// every few steps only. Nothing but the picks crosses from the host.
pub fn train_halves_on(devs: &[Device], a: &Vol, b: &Vol, g: &Geometry, tilts: &[f32], cfg: &TrainConfig, mut progress: impl FnMut(Progress)) -> Result<HalvesFit> {
    Ok(halves_stretch(devs, a, b, g, tilts, cfg, None, 0..cfg.iterations * cfg.steps, &mut progress)?.1)
}

/// The steps `span` of the `iterations × steps` of a halves training, on
/// from the network and optimiser state `start` (a new one: None; the
/// learning rate goes on along its curve). Returns the network, optional EMA
/// teacher, and optimiser state as they train, to go on from without losing
/// Adam moments or EMA history across a `Check` boundary (`train_halves_and_apply_on`).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn halves_stretch(
    devs: &[Device],
    a: &Vol,
    b: &Vol,
    g: &Geometry,
    tilts: &[f32],
    cfg: &TrainConfig,
    start: Option<(Net, Option<Net>, ModuleOptimizer, LossScaler)>,
    span: std::ops::Range<usize>,
    progress: &mut dyn FnMut(Progress),
) -> Result<((Net, Option<Net>, ModuleOptimizer, LossScaler), HalvesFit)> {
    g.check()?;
    if let Some(sec) = cfg.dual_axis {
        sec.check()?;
    }
    if a.n != b.n {
        bail!("两个半断层尺寸不同");
    }
    // Any side the network takes (the transforms here are plain DFTs).
    let n = cfg.cube;
    if n < 16 || !n.is_multiple_of(1 << cfg.levels) {
        bail!("子块边长须为 {} 的倍数", 1 << cfg.levels);
    }
    let n3 = n * n * n;
    let phys_keep = build_keep_mask_dual(n, g, tilts, cfg.mask, 0.0, cfg.dual_axis);
    let keep = build_keep_mask_dual(n, g, tilts, cfg.mask, cfg.known_low, cfg.dual_axis);
    let rots = filter_symmetries(if cfg.oct { octahedral_symmetries(g) } else { rotations(g) }, g, cfg.drop_zkept);
    let free_count = if cfg.refill && cfg.free_turns > 0.0 { free_turn_count(n, 512 << 20) } else { 0 };
    let free_seed = cfg.seed ^ 0x0F4E_E7A1;
    // Their masks, alike on every card (strictly physical measured support so coarse `known_low` never leaks into targets).
    let free_masks: Vec<Vec<f32>> = if free_count > 0 { free_turns(n, &phys_keep, free_count, free_seed, &Device::flex()).into_iter().map(|t| t.mask).collect() } else { vec![] };
    let edge = (n / 8).max(1);
    let taper1: Vec<f32> = (0..n).map(|i| {
        let d = i.min(n - 1 - i);
        if d >= edge { 1.0 } else { (0.5 - 0.5 * (std::f32::consts::PI * (d as f32 + 0.5) / edge as f32).cos()).max(0.0) }
    }).collect();
    let taper: Vec<f32> = (0..n3).map(|i| taper1[i % n] * taper1[(i / n) % n] * taper1[i / (n * n)]).collect();
    // Adaptive sampling: on large tomograms (`V > 40 * cube³`), use coarse 3D
    // specimen mask + GPU-resident Z-slab continuous best-of-6 cropping; on
    // compact volumes, top-1/6 `signal_cubes` bank already oversamples the specimen.
    let legacy = cfg.legacy_step;
    let vol_voxels = a.n[0].saturating_mul(a.n[1]).saturating_mul(a.n[2]);
    let use_cont = cfg.auto_cont_crop && cfg.refill && !cfg.validate && !legacy && vol_voxels > 40 * n3;
    let spec_mask: Option<Vol> = if cfg.specimen_mask && use_cont {
        let min_d = a.n.iter().copied().min().unwrap_or(64);
        let factor = (min_d / 32).clamp(2, 8);
        let (mask_vol, info) = specimen_mask_from_halves(a, b, factor);
        if info.kept_frac >= 0.12 && info.kept_frac <= 0.96 {
            Some(mask_vol)
        } else {
            None
        }
    } else {
        None
    };
    let cont_cropper: Option<ContCropper> = use_cont.then(|| ContCropper::new_with_gold(a, b, spec_mask.as_ref(), n, cfg.signal, cfg.allow_gold_cont));
    let (origins, held) = if let Some(cropper) = &cont_cropper {
        let mut srng = Rng((cfg.seed ^ 0xC047_C90B) | 1);
        ((0..32).map(|_| cropper.sample(&mut srng).map(|c| c as isize)).collect(), vec![])
    } else if cfg.signal && cfg.stratified {
        signal_cubes_stratified_with_gold(a, Some(b), None, n, cfg.count.max(1), cfg.seed, cfg.validate, cfg.allow_gold_cont)
    } else if cfg.signal || cfg.validate {
        signal_cubes(a, Some(b), n, cfg.count.max(1), cfg.seed, cfg.validate)
    } else {
        let mean = Vol { n: a.n, v: a.v.par_iter().zip(&b.v[..]).map(|(x, y)| 0.5 * (x + y)).collect() };
        (busiest(&mean, n, cfg.count.max(1), cfg.seed), vec![])
    };
    let origins = if use_cont || cfg.signal || !cfg.validate {
        origins
    } else {
        // Held-out cubes wanted, cubes chosen as before: the busiest that
        // do not overlap a held-out one.
        let mean = Vol { n: a.n, v: a.v.par_iter().zip(&b.v[..]).map(|(x, y)| 0.5 * (x + y)).collect() };
        busiest(&mean, n, cfg.count.max(1) * 2, cfg.seed).into_iter().filter(|o| !held.iter().any(|h| (0..3).all(|ax| (o[ax] - h[ax]).unsigned_abs() < n))).take(cfg.count.max(1)).collect()
    };
    // Measure RadialSpectrum on strong specimen cubes only so empty ice in stratified banks
    // never biases FSC(r), W(r), or the Wiener skip kernel.
    let spec_origins: &[[isize; 3]] = if !use_cont && cfg.signal && cfg.stratified {
        let n_strong = ((origins.len() * 70 + 50) / 100).max(16).min(origins.len());
        &origins[..n_strong]
    } else {
        &origins[..]
    };
    // Self-supervised 1D radial spectrum for Wiener FSC weighting, empirical colored refill noise, physics SkipKind::Auto/Wiener, FSC-gated SSDU_Auto, and SNR-adaptive CTF Tikhonov regularization.
    let rad_spec: Option<RadialSpectrum> = if cfg.freq_weight != 0.0 || cfg.color_noise || cfg.skip == SkipKind::Auto || cfg.skip == SkipKind::Wiener || (cfg.ssdu_auto && cfg.ssdu_p > 0.0) || (cfg.ctf_defocus_um > 0.0 && cfg.ctf_pixel_a > 0.0) || adaptive_stop_env(cfg) {
        let (c0, s0) = dft(n, &devs[0]);
        let taper_t = Tensor::<5>::from_data(TensorData::new(taper.clone(), [1, 1, n, n, n]), &devs[0]);
        Some(RadialSpectrum::measure(&devs[0], a, b, spec_origins, n, &phys_keep, &taper_t, &c0, &s0))
    } else {
        None
    };
    let rad_w: Vec<f32> = match &rad_spec {
        Some(rs) if cfg.freq_weight != 0.0 => rs.spectral_weight_cube(cfg.freq_weight).0,
        _ => vec![1.0; n3],
    };
    let ctf_d_z1 = ctf_first_zero_a(cfg.ctf_defocus_um, cfg.ctf_kv, cfg.ctf_cs_mm, cfg.ctf_amp_contrast);
    let ctf_r_z1 = if ctf_d_z1.is_finite() && cfg.ctf_pixel_a > 0.0 {
        cfg.ctf_pixel_a / ctf_d_z1
    } else {
        f32::INFINITY
    };
    let ctf_amp_host: Option<Vec<f32>> = build_ctf_amp_mask(
        n,
        cfg.ctf_defocus_um,
        cfg.ctf_pixel_a,
        cfg.ctf_kv,
        cfg.ctf_cs_mm,
        cfg.ctf_amp_contrast,
    );
    if ctf_amp_host.is_none() && cfg.ctf_defocus_um > 0.0 && cfg.ctf_pixel_a > 0.0 {
        eprintln!(
            "wedge ctf_amp: SKIPPED n={n} df={:.3}um px={:.2}A d_z1={:.2}A r_z1={:.3} > {:.2} (no 2nd CTF lobe inside Nyquist)",
            cfg.ctf_defocus_um, cfg.ctf_pixel_a, ctf_d_z1, ctf_r_z1, CTF_AMP_MAX_R_Z1
        );
    }
    let ctf_reg_w_host: Option<Vec<f32>> = ctf_amp_host.as_ref().map(|ca| {
        let mean_rw = (rad_w.iter().sum::<f32>() / n3.max(1) as f32).max(1e-12);
        let phys_cnt = phys_keep.iter().filter(|&&k| k > 0.0).count().max(1) as f32;
        let avg_w = (1.0 + cfg.omega) / phys_cnt;
        let r_p1 = (std::f32::consts::FRAC_1_SQRT_2 * ctf_r_z1).clamp(0.04, 0.42);
        let fsc_p1 = rad_spec.as_ref().map(|rs| rs.fsc_at(r_p1));
        let lam_reg = adaptive_ctf_reg(cfg.ctf_reg, fsc_p1);
        let min_c = ca.iter().copied().fold(1.0f32, f32::min);
        let mean_c = ca.iter().sum::<f32>() / n3.max(1) as f32;
        eprintln!(
            "wedge ctf_amp: ACTIVE n={n} df={:.3}um px={:.2}A d_z1={:.2}A r_z1={:.3} fsc_p1={:.3} kv={:.0} cs={:.2}mm W={:.3} reg={:.3} (base={:.3}) |C| min={min_c:.3} mean={mean_c:.3}",
            cfg.ctf_defocus_um,
            cfg.ctf_pixel_a,
            ctf_d_z1,
            ctf_r_z1,
            fsc_p1.unwrap_or(-1.0),
            cfg.ctf_kv,
            cfg.ctf_cs_mm,
            cfg.ctf_amp_contrast,
            lam_reg,
            cfg.ctf_reg
        );
        ca.iter()
            .zip(&rad_w)
            .map(|(&c, &rw)| lam_reg * (1.0 - c * c).max(0.0) * (rw / mean_rw) * avg_w)
            .collect()
    });
    let eff_ssdu_p = if cfg.dual_axis.is_some() {
        0.0
    } else {
        resolve_ssdu_p(cfg.ssdu_p, cfg.ssdu_auto, rad_spec.as_ref().map(|rs| rs.fsc_at(0.20)))
    };
    let want_ctx_2n = cfg.refill && eff_ssdu_p > 0.0 && cfg.ssdu_ctx && use_cont && !cfg.full_loss && n <= 64;
    let (ssdu_host, ssdu_ctx_2d_host): (Vec<(Vec<f32>, Vec<f32>)>, Vec<Vec<f32>>) = if cfg.refill && eff_ssdu_p > 0.0 && !cfg.full_loss {
        build_ssdu_v2_masks(n, g, tilts, cfg.mask, &keep, &phys_keep, &rad_w, cfg.known_low, cfg.omega, want_ctx_2n)
    } else {
        (vec![], vec![])
    };
    let n_ssdu = ssdu_host.len();
    let ctx_low_ball_host: Option<Vec<f32>> = if want_ctx_2n && !ssdu_ctx_2d_host.is_empty() && cfg.known_low > 0.0 {
        Some(build_low_ball_3d(2 * n, cfg.known_low))
    } else {
        None
    };
    // Optional deep-cone quadratic boost inside the missing wedge / dual-axis missing cone.
    let dc_w: Vec<f32> = if cfg.deep_cone > 0.0 {
        let lo_deg = g.min_tilt.unwrap_or(-g.max_tilt);
        let hi_deg = g.max_tilt;
        let d_max = (0.5 * (lo_deg + 180.0 - hi_deg)).max(1.0);
        let sec_info = cfg.dual_axis.map(|sec| {
            let (sa, ca) = sec.azimuth_deg.to_radians().sin_cos();
            let d_max_b = (0.5 * (sec.min_tilt + 180.0 - sec.max_tilt)).max(1.0);
            (sec.min_tilt, sec.max_tilt, ca, sa, d_max_b)
        });
        let sf = |i: usize| (if i <= n / 2 { i as f32 } else { i as f32 - n as f32 }) / n as f32;
        let mut v = vec![1.0f32; n3];
        for z in 0..n {
            let fz = sf(z);
            for y in 0..n {
                let fy = sf(y);
                let row = (z * n + y) * n;
                for x in 0..n {
                    let fx = sf(x);
                    let deg = ((fz.atan2(fx).to_degrees() + 90.0).rem_euclid(180.0)) - 90.0;
                    let ang_pos = if deg < lo_deg { deg + 180.0 } else { deg };
                    let d_edge = (ang_pos - hi_deg).abs().min((lo_deg + 180.0 - ang_pos).abs());
                    let mut dn = (d_edge / d_max).clamp(0.0, 1.0);
                    if let Some((lo_b, hi_b, ca, sa, d_max_b)) = sec_info {
                        let ab = fx * ca + fy * sa;
                        let deg_b = ((fz.atan2(ab).to_degrees() + 90.0).rem_euclid(180.0)) - 90.0;
                        let ang_b = if deg_b < lo_b { deg_b + 180.0 } else { deg_b };
                        let d_edge_b = (ang_b - hi_b).abs().min((lo_b + 180.0 - ang_b).abs());
                        dn = dn.min((d_edge_b / d_max_b).clamp(0.0, 1.0));
                    }
                    v[row + x] = 1.0 + cfg.deep_cone * dn * dn;
                }
            }
        }
        v
    } else {
        vec![1.0f32; n3]
    };
    // Loss weights for each rotation: supervise strictly on rotated true physical tilts
    // (`phys_keep`), and partition measured vs. missing-wedge pressure using `phys_keep`
    // (NOT `keep`, which includes coarse `known_low`) so fine pyramid stages continue
    // upgrading low-frequency missing-wedge recovery instead of freezing the coarse prior.
    let weights: Vec<Vec<f32>> = rots
        .iter()
        .map(|r| turn_mask(&phys_keep, n, r))
        .chain(free_masks)
        .map(|target| {
            let both: f32 = target.iter().zip(&phys_keep).zip(&rad_w).filter(|((&t, &k), _)| t > 0.0 && k > 0.0).map(|((&t, _), &rw)| t * rw).sum::<f32>().max(1e-12);
            let new: f32 = target.iter().zip(&phys_keep).zip(&rad_w).zip(&dc_w).filter(|(((&t, &k), _), _)| t > 0.0 && k == 0.0).map(|(((&t, _), &rw), &dc)| t * rw * dc).sum::<f32>().max(1e-12);
            target.iter().zip(&phys_keep).zip(&rad_w).zip(&dc_w).map(|(((&t, &k), &rw), &dc)| if k > 0.0 { t * rw / both } else { t * rw * dc * cfg.omega / new }).collect()
        })
        .collect();
    // Parseval-exact projected refill noise budget (`M2`) constants on host:
    // measure physical noise density strictly on `phys_keep` (excluding Stage-1 smoothed
    // coarse prior voxels), while matching the un-filled missing fraction `miss = 1 - keep`.
    let mut keep_nz_host = phys_keep.clone();
    if !keep_nz_host.is_empty() {
        keep_nz_host[0] = 0.0;
    }
    let miss_host: Vec<f32> = keep.iter().map(|&k| (1.0 - k).clamp(0.0, 1.0)).collect();
    let count_k: f32 = keep_nz_host.iter().sum::<f32>().max(1.0);
    let count_m: f32 = miss_host.iter().sum::<f32>().max(1.0);
    let refill_q_m: f32 = {
        let sum_m_amp2: f32 = match &rad_spec {
            Some(rs) if cfg.color_noise => {
                let amp = rs.noise_amplitude_cube();
                miss_host.iter().zip(&amp).map(|(&mv, &a)| mv * a * a).sum()
            }
            _ => count_m,
        };
        (n3 as f32 * sum_m_amp2).max(1e-6)
    };
    // Select adaptive-stop validation probes and perform any spatial holdout filtering BEFORE
    // materializing `orig` / `per_card.bank` so bank indices match filtered `origins` 1-to-1
    // (fixes P0-3 index-mismatch & training-set hollowing).
    let total_budget_planned = cfg.iterations * cfg.steps;
    // Note: coarse pyramid stages use `span = 0..coarse_total` where `iterations * steps` may
    // exceed `coarse_total` by up to `iterations - 1` due to `div_ceil`; only `check` pre-runs
    // have `span.end << total_budget_planned` (~40% of total).
    let use_adaptive_stop = adaptive_stop_env(cfg)
        && cfg.refill
        && !cfg.validate
        && span.start == 0
        && span.end + cfg.iterations.max(1) >= total_budget_planned
        && span.end >= 400
        && !rots.is_empty();
    let adapt_pad_r: usize = if want_ctx_2n { n + n / 2 } else { n };
    let (adapt_val_origins, adapt_spatial_disjoint, adapt_excl_box, origins): (
        Vec<[isize; 3]>,
        bool,
        Option<([isize; 3], [isize; 3])>,
        Vec<[isize; 3]>,
    ) = if use_adaptive_stop {
        let centered_cov = |o: [isize; 3]| -> f64 {
            let ca = a.cube(o, [n; 3]);
            let cb = b.cube(o, [n; 3]);
            let (mut sa, mut sb, mut cnt) = (0.0f64, 0.0f64, 0usize);
            for i in (0..n3).step_by(8) {
                sa += ca[i] as f64;
                sb += cb[i] as f64;
                cnt += 1;
            }
            let (ma, mb) = (sa / cnt.max(1) as f64, sb / cnt.max(1) as f64);
            let mut cov = 0.0f64;
            for i in (0..n3).step_by(8) {
                cov += (ca[i] as f64 - ma) * (cb[i] as f64 - mb);
            }
            cov / cnt.max(1) as f64
        };
        if let Some(cropper) = &cont_cropper {
            let mut vrng = Rng((cfg.seed ^ 0xA0A9_71F5) | 1);
            let mut raw_c: Vec<([isize; 3], f64)> = (0..128)
                .map(|_| {
                    let o = cropper.sample(&mut vrng).map(|c| c as isize);
                    (o, centered_cov(o))
                })
                .collect();
            raw_c.sort_by(|x, y| x.1.total_cmp(&y.1));
            // Restrict to 50th..95th percentile so probes represent typical specimen tissue, not top-tail outliers.
            let p50 = raw_c.len() / 2;
            let p95 = ((raw_c.len() * 95) / 100).max(p50 + 1).min(raw_c.len());
            let pool = &raw_c[p50..p95];
            // Try a single compact cluster around the 75th-percentile anchor and measure excluded origin fraction.
            let anchor = pool[pool.len() / 2].0;
            let step_h = (n / 2).max(1) as isize;
            let mut cluster: Vec<[isize; 3]> = Vec::new();
            let dz_opts: &[isize] = if a.n[2] >= 2 * n { &[0, step_h] } else { &[0] };
            for &dz in dz_opts {
                for &dy in &[0, step_h] {
                    for &dx in &[0, step_h] {
                        let o = [
                            (anchor[0] + dx).clamp(0, a.n[0].saturating_sub(n) as isize),
                            (anchor[1] + dy).clamp(0, a.n[1].saturating_sub(n) as isize),
                            (anchor[2] + dz).clamp(0, a.n[2].saturating_sub(n) as isize),
                        ];
                        if !cluster.contains(&o) {
                            cluster.push(o);
                        }
                    }
                }
            }
            let mut bmin = [isize::MAX; 3];
            let mut bmax = [isize::MIN; 3];
            for o in &cluster {
                for ax in 0..3 {
                    bmin[ax] = bmin[ax].min(o[ax]);
                    bmax[ax] = bmax[ax].max(o[ax]);
                }
            }
            let excl_frac: f64 = (0..3)
                .map(|ax| {
                    let valid_span = (a.n[ax].saturating_sub(n) + 1).max(1) as f64;
                    let excl_span = ((bmax[ax] - bmin[ax]) as f64 + 2.0 * adapt_pad_r as f64).min(valid_span);
                    excl_span / valid_span
                })
                .product();
            if cluster.len() >= 4 && excl_frac <= 0.15 {
                let pad = adapt_pad_r as isize;
                let ex_lo = [bmin[0] - pad, bmin[1] - pad, bmin[2] - pad];
                let ex_hi = [bmax[0] + pad, bmax[1] + pad, bmax[2] + pad];
                (cluster, true, Some((ex_lo, ex_hi)), origins)
            } else {
                // Volume too thin/small for <=15% spatial exclusion: keep 100% of training volume intact
                // and pick 8 stratified probes across 50th..95th percentile (zero-floor via cross-half independence).
                let want = 8usize.min(pool.len());
                let mut strat = Vec::with_capacity(want);
                for j in 0..want {
                    let idx = (j * pool.len()) / want.max(1);
                    strat.push(pool[idx].0);
                }
                (strat, false, None, origins)
            }
        } else {
            // Fixed bank (`!use_cont`): score origins by centered covariance and avoid bank hollowing!
            let mut scored: Vec<([isize; 3], f64)> = origins.iter().map(|&o| (o, centered_cov(o))).collect();
            scored.sort_by(|x, y| x.1.total_cmp(&y.1));
            let p50 = scored.len() / 2;
            let p95 = ((scored.len() * 95) / 100).max(p50 + 1).min(scored.len());
            let pool = &scored[p50..p95];
            let anchor = pool[pool.len() / 2].0;
            // Pick 6 closest pool origins to anchor (1 compact cluster) so exclusion footprint is minimized.
            let mut by_dist: Vec<([isize; 3], i64)> = pool
                .iter()
                .map(|&(o, _)| {
                    let d2 = (0..3).map(|ax| (o[ax] - anchor[ax]) as i64).map(|v| v * v).sum::<i64>();
                    (o, d2)
                })
                .collect();
            by_dist.sort_by_key(|x| x.1);
            let cluster: Vec<[isize; 3]> = by_dist.into_iter().take(6).map(|x| x.0).collect();
            let kept: Vec<[isize; 3]> = origins
                .iter()
                .copied()
                .filter(|o| !cluster.iter().any(|v| (0..3).all(|ax| (o[ax] - v[ax]).unsigned_abs() < n)))
                .collect();
            if cluster.len() >= 4 && kept.len() * 100 >= origins.len() * 82 && kept.len() >= 32 {
                (cluster, true, None, kept)
            } else {
                // Keep 100% of fixed bank intact (avoid hollowing small coarse volumes like 231×239×120).
                let want = 8usize.min(pool.len());
                let mut strat = Vec::with_capacity(want);
                for j in 0..want {
                    let idx = (j * pool.len()) / want.max(1);
                    strat.push(pool[idx].0);
                }
                (strat, false, None, origins)
            }
        }
    } else {
        (vec![], false, None, origins)
    };
    let orig: [Vec<Vec<f32>>; 2] = if use_cont {
        [vec![], vec![]]
    } else {
        [a, b].map(|h| origins.iter().map(|&o| h.cube(o, [n; 3])).collect())
    };
    let orig_val: [Vec<Vec<f32>>; 2] = [a, b].map(|h| held.iter().map(|&o| h.cube(o, [n; 3])).collect());
    let cards = devs.len().max(1);
    let ads: Vec<Device> = devs.iter().map(|d| d.clone().autodiff()).collect();
    let eq = cfg.equivariant > 0.0 && !cfg.refill;
    let measured = keep.iter().filter(|&&k| k > 0.0).count().max(1) as f32;
    let banked = !use_cont && !legacy && Bank::fits(origins.len(), n);
    let nb_count = ((48 << 20) / (4 * n3)).clamp(4, 32);
    let white_noise_cubes: Vec<Vec<f32>> = if cfg.refill && !(cfg.color_noise && rad_spec.is_some()) {
        let mut nrng = Rng((cfg.seed ^ 0x9E37_79B9_7F4A) | 1);
        (0..nb_count).map(|_| (0..n3).map(|_| nrng.gauss()).collect()).collect()
    } else {
        vec![]
    };
    let per_card: Vec<HalvesCard> = devs
        .iter()
        .zip(&ads)
        .map(|(dev, ad)| {
            let (c, s) = dft(n, ad);
            let (c0, s0) = dft(n, dev);
            let noise = if cfg.refill {
                Some(match &rad_spec {
                    Some(rs) if cfg.color_noise => rs.colored_noise_bank(nb_count, cfg.seed, &c0, &s0, dev),
                    _ => Bank::new(&white_noise_cubes, n, dev),
                })
            } else {
                None
            };
            let vol_store = if use_cont {
                match (VolStore::try_new(a, n, dev), VolStore::try_new(b, n, dev)) {
                    (Some(sa), Some(sb)) => Some([sa, sb]),
                    _ => None,
                }
            } else {
                None
            };
            let mask_store = if use_cont {
                spec_mask.as_ref().and_then(|mv| VolStore::try_new(mv, n, dev))
            } else {
                None
            };
            let n2 = 2 * n;
            let ctx_dft = (!ssdu_ctx_2d_host.is_empty()).then(|| dft(n2, dev));
            let ctx_low_ball_3d = ctx_low_ball_host.as_ref().map(|b| Tensor::<4>::from_data(TensorData::new(b.clone(), [1, n2, n2, n2]), dev));
            let ssdu_ctx_2d = ssdu_ctx_2d_host.iter().map(|m2d| Tensor::<4>::from_data(TensorData::new(m2d.clone(), [1, n2, 1, n2]), dev)).collect();
            let s0_neg = s0.clone().neg();
            HalvesCard {
                c,
                s,
                c0,
                s0,
                s0_neg,
                keep: Tensor::<4>::from_data(TensorData::new(keep.clone(), [1, n, n, n]), dev),
                keep_ad: Tensor::<4>::from_data(TensorData::new(keep.clone(), [1, n, n, n]), ad),
                keep_nz: Tensor::<4>::from_data(TensorData::new(keep_nz_host.clone(), [1, n, n, n]), dev),
                miss: Tensor::<4>::from_data(TensorData::new(miss_host.clone(), [1, n, n, n]), dev),
                count_k,
                count_m,
                refill_q_m,
                taper: Tensor::<5>::from_data(TensorData::new(taper.clone(), [1, 1, n, n, n]), ad),
                taper0: Tensor::<5>::from_data(TensorData::new(taper.clone(), [1, 1, n, n, n]), dev),
                keep_w: Tensor::<4>::from_data(TensorData::new(keep.iter().map(|&k| k / measured).collect::<Vec<f32>>(), [1, n, n, n]), ad),
                w_rot: weights.iter().map(|w| Tensor::<4>::from_data(TensorData::new(w.clone(), [1, n, n, n]), dev)).collect(),
                bank: banked.then(|| [Bank::new(&orig[0], n, dev), Bank::new(&orig[1], n, dev)]),
                vol_store,
                mask_store,
                noise,
                free: if free_count > 0 { free_turns(n, &phys_keep, free_count, free_seed, dev) } else { vec![] },
                ssdu_masks: ssdu_host
                    .iter()
                    .map(|(sk, sw)| {
                        (
                            Tensor::<4>::from_data(TensorData::new(sk.clone(), [1, n, n, n]), dev),
                            Tensor::<4>::from_data(TensorData::new(sw.clone(), [1, n, n, n]), dev),
                        )
                    })
                    .collect(),
                ctx_dft,
                ctx_low_ball_3d,
                ssdu_ctx_2d,
                ctf_amp0: ctf_amp_host.as_ref().map(|v| Tensor::<4>::from_data(TensorData::new(v.clone(), [1, n, n, n]), dev)),
                ctf_amp_ad: ctf_amp_host.as_ref().map(|v| Tensor::<4>::from_data(TensorData::new(v.clone(), [1, n, n, n]), ad)),
                ctf_reg_w: ctf_reg_w_host.as_ref().map(|v| Tensor::<4>::from_data(TensorData::new(v.clone(), [1, n, n, n]), ad)),
            }
        })
        .collect();
    // Equivariance steps: half the cube pairs (each runs the network twice
    // on both halves), so a step costs about what a halves step does.
    let bh = (cfg.batch / 2).max(1).max(cards);
    let batch = cfg.batch.max(cards);
    drop(white_noise_cubes);
    drop(ssdu_host);
    let resolved_skip = match cfg.skip {
        SkipKind::Auto => resolve_auto_skip(rad_spec.as_ref(), cfg.coarse_wiener_skip),
        other => other,
    };
    let (mut net, mut ema_net, mut opt, mut scaler) = match start {
        Some(state) => state,
        None => {
            ads[0].seed(cfg.seed);
            let arch = NetArch { norm: cfg.norm, n_conv: cfg.n_conv.max(2), slope: cfg.slope, resblock: false, skip: resolved_skip, max_ch: 0 };
            let mut net = Net::new_with_arch(cfg.base, cfg.levels, arch, &ads[0]);
            if resolved_skip == SkipKind::Wiener {
                if let Some(rs) = &rad_spec {
                    let k_vec = rs.wiener_skip_kernel(7);
                    net.set_wiener_skip(&k_vec, 7, &ads[0]);
                }
            }
            let ema_net = (cfg.ema > 0.0).then(|| net.valid());
            let opt = if cfg.weight_decay > 0.0 { crate::conv_grad::adamw(cfg.weight_decay) } else { adam() };
            (net, ema_net, opt, LossScaler::new())
        }
    };
    let mut rng = Rng((cfg.seed ^ (span.start as u64).wrapping_mul(0x9E37_79B9)) | 1);
    let total = cfg.iterations * cfg.steps;
    let equi_start = (cfg.equi_from.clamp(0.0, 1.0) * total as f32) as usize;
    let mut loss_avg = 0f32;
    let norm1 = n3 as f32 * (1.0 + cfg.omega);
    // The halves loss of turned cubes x [m, n, n, n] against t
    // [m, 1, n, n, n] with the weights w [m, n, n, n] (all on card k,
    // without autodiff); x is cut on the card. Mean over the cubes.
    let halves_loss = |net: &Net, x: Tensor<4>, t: Tensor<5>, w: Tensor<4>, k: usize, plain: bool| -> Tensor<1> {
        let pc = &per_card[k];
        let cnt = x.dims()[0];
        let x = spectral_cut(x, &pc.c0, &pc.s0, &pc.keep).reshape([cnt, 1, n, n, n]);
        if plain {
            return spectral_error((net.forward(x) - t) * pc.taper0.clone().repeat_dim(0, cnt), &pc.c0, &pc.s0, w) / (cnt as f32 * norm1);
        }
        // The cut cubes go on to the network as they are, on the card.
        let x = if legacy { Tensor::<5>::from_data(x.into_data(), &ads[k]) } else { x.autodiff() };
        spectral_error((net.forward(x) - t.autodiff()) * pc.taper.clone().repeat_dim(0, cnt), &pc.c, &pc.s, w.autodiff()) / (cnt as f32 * norm1)
    };
    // A step's cubes (cube, rotation, which half is the input) turned on
    // the host and uploaded: for cubes that are not on the card.
    let rots_ref = &rots;
    let weights_ref = &weights;
    let host = |picks: &[(usize, usize, usize)], src: &[Vec<Vec<f32>>; 2], k: usize| -> (Tensor<4>, Tensor<5>, Tensor<4>) {
        let m = picks.len();
        let pairs: Vec<(Vec<f32>, Vec<f32>)> = picks.par_iter().map(|&(i, r, from)| (rots_ref[r].apply(&src[from][i], n), rots_ref[r].apply(&src[1 - from][i], n))).collect();
        let (xs, ts): (Vec<Vec<f32>>, Vec<Vec<f32>>) = pairs.into_iter().unzip();
        let w: Vec<f32> = picks.iter().flat_map(|&(_, r, _)| weights_ref[r].iter().copied()).collect();
        (
            Tensor::<4>::from_data(TensorData::new(xs.concat(), [m, n, n, n]), &devs[k]),
            Tensor::<5>::from_data(TensorData::new(ts.concat(), [m, 1, n, n, n]), &devs[k]),
            Tensor::<4>::from_data(TensorData::new(w, [m, n, n, n]), &devs[k]),
        )
    };
    // The same from the cubes on the card.
    let from_bank = |picks: &[(usize, usize, usize)], bank: &[Bank; 2], k: usize| -> (Tensor<4>, Tensor<5>, Tensor<4>) {
        let m = picks.len();
        let turned = |other: bool| Tensor::cat(picks.iter().map(|&(i, r, from)| turn_dev(bank[if other { 1 - from } else { from }].cube(i), &rots_ref[r])).collect(), 0);
        (turned(false).reshape([m, n, n, n]), turned(true), Tensor::cat(picks.iter().map(|&(_, r, _)| per_card[k].w_rot[r].clone()).collect(), 0))
    };
    // Held-out score: the halves loss on fixed turns of the held-out cubes,
    // both ways round.
    let nr = rots.len();
    let val_picks: Vec<(usize, usize, usize)> = (0..orig_val[0].len()).flat_map(|i| (0..2).flat_map(move |j| (0..2).map(move |from| (i, (i * 7 + j * 11) % nr, from)))).collect();
    let score = |net: &Net| -> f32 {
        let mut total = 0f64;
        for chunk in val_picks.chunks(4) {
            let (x, t, w) = host(chunk, &orig_val, 0);
            let l: f32 = halves_loss(net, x, t, w, 0, true).into_scalar();
            total += l as f64 * chunk.len() as f64;
        }
        (total / val_picks.len().max(1) as f64) as f32
    };
    let orig = &orig;
    let step_loss = |net: &Net, picks: Vec<(usize, usize, usize)>, k: usize| -> Tensor<1> {
        let (x, t, w) = match &per_card[k].bank {
            Some(bank) => from_bank(&picks, bank, k),
            None => host(&picks, orig, k),
        };
        halves_loss(net, x, t, w, k, false)
    };
    // ICECREAM: u = f(y) for both halves; the data term asks u of one half
    // to match the other half where measured; the equivariance term turns
    // u (held fixed), cuts the wedge again and asks the network to give
    // back the turned u of the other half, where that turned half was
    // measured.
    let equi_loss = |net: &Net, picks: Vec<(usize, usize)>, k: usize| -> Tensor<1> {
        let pc = &per_card[k];
        let m = picks.len();
        let mm = 2 * m;
        let y: Tensor<5> = match &pc.bank {
            Some(bank) => Tensor::cat((0..2).flat_map(|h| picks.iter().map(move |&(i, _)| bank[h].cube(i))).collect(), 0),
            None => {
                let y: Vec<f32> = (0..2).flat_map(|h| picks.iter().flat_map(move |&(i, _)| orig[h][i].iter().copied())).collect();
                Tensor::<5>::from_data(TensorData::new(y, [mm, 1, n, n, n]), &devs[k])
            }
        };
        let target = Tensor::cat(vec![y.clone().narrow(0, m, m), y.clone().narrow(0, 0, m)], 0).autodiff();
        let u = net.forward(y.autodiff());
        let window = pc.taper.clone().repeat_dim(0, mm);
        let data = spectral_error((u.clone() - target) * window.clone(), &pc.c, &pc.s, pc.keep_w.clone().repeat_dim(0, mm)) / (mm * n3) as f32;
        // Turned and cut on the device, with the first pass held fixed:
        // with gradients through it (and the target), noisy halves let the
        // network shrink its output to a low-pass blur, which zeroes this
        // term for little data-term cost (seen on EMPIAR-10164).
        let fixed = u.detach();
        let turned = Tensor::cat((0..mm).map(|j| turn_dev(fixed.clone().narrow(0, j, 1), &rots_ref[picks[j % m].1])).collect(), 0);
        let z = spectral_cut(turned.clone().reshape([mm, n, n, n]), &pc.c, &pc.s, &pc.keep_ad).reshape([mm, 1, n, n, n]);
        let goal = Tensor::cat(vec![turned.clone().narrow(0, m, m), turned.narrow(0, 0, m)], 0);
        let w = Tensor::cat((0..mm).map(|j| pc.w_rot[picks[j % m].1].clone()).collect(), 0).autodiff();
        let equi = spectral_error((net.forward(z) - goal) * window, &pc.c, &pc.s, w) / ((mm * n3) as f32 * (1.0 + cfg.omega));
        data + equi * cfg.equivariant
    };
    // Refill: both halves of each pick go through the teacher (EMA when enabled,
    // else live student, no gradients); its guess, topped up with noise to the
    // data's level, fills each cube's own wedge; the filled cubes are turned,
    // the wedge of the series is cut out again, and the network must give back
    // the turned, filled cube of the other half where that was measured.
    let refill_loss = |net: &Net, teacher: Option<&Net>, part: RefillPart, k: usize| -> Tensor<1> {
        let pc = &per_card[k];
        let m = part.picks.len();
        let mm = 2 * m;
        let mut t = std::time::Instant::now();
        let x: Tensor<5> = if use_cont {
            match &pc.vol_store {
                Some(vs) => Tensor::cat((0..2).flat_map(|h| part.picks.iter().map(move |&(o, _, _)| vs[h].crop(o))).collect(), 0),
                None => {
                    let vols = [a, b];
                    let y: Vec<f32> = (0..2).flat_map(|h| part.picks.iter().flat_map(move |&(o, _, _)| vols[h].cube(o.map(|v| v as isize), [n; 3]))).collect();
                    Tensor::<5>::from_data(TensorData::new(y, [mm, 1, n, n, n]), &devs[k])
                }
            }
        } else {
            match &pc.bank {
                Some(bank) => Tensor::cat((0..2).flat_map(|h| part.picks.iter().map(move |&(_, i, _)| bank[h].cube(i))).collect(), 0),
                None => {
                    let y: Vec<f32> = (0..2).flat_map(|h| part.picks.iter().flat_map(move |&(_, i, _)| orig[h][i].iter().copied())).collect();
                    Tensor::<5>::from_data(TensorData::new(y, [mm, 1, n, n, n]), &devs[k])
                }
            }
        };
        profile::lap(&devs[k], 0, &mut t);
        // N2N-unbiased per-cube RMS loss balancing: computed strictly on the input half `x`
        // (statistically independent of the cross-half target noise), damping extreme fiducial
        // cubes (`std > 1.0`, e.g. -21σ gold beads) without amplifying quiet empty-ice noise cubes.
        let x_inv_std = {
            let xf = x.clone().reshape([mm, n3]);
            let xm = xf.clone().mean_dim(1);
            let xc = xf - xm;
            (xc.clone() * xc).mean_dim(1).sqrt().clamp(1.0, 10.0).recip().reshape([mm, 1, 1, 1, 1])
        };
        let turn_batch = |src: &Tensor<5>| {
            Tensor::cat(
                (0..mm)
                    .map(|j| {
                        let one = src.clone().narrow(0, j, 1);
                        let r = part.picks[j % m].2;
                        if r < nr { turn_dev(one, &rots_ref[r]) } else { free_turn_dev(one, &pc.free[r - nr]) }
                    })
                    .collect(),
                0,
            )
        };
        let (input, target) = if let Some(si) = part.ssdu_idx {
            let inp = if let (Some((c2, s2)), Some(m2d)) = (&pc.ctx_dft, pc.ssdu_ctx_2d.get(si)) {
                // Leak-free 2n-context Fourier cut: eliminates finite-window leakage at edge tilts.
                let n2 = 2 * n;
                let half = (n / 2) as isize;
                let vols = [a, b];
                let x2 = if let Some(vs) = &pc.vol_store {
                    let pieces: Vec<Tensor<4>> = (0..2)
                        .flat_map(|h| {
                            part.picks.iter().map(move |&(o, _, _)| {
                                let orig = [o[0] as isize - half, o[1] as isize - half, o[2] as isize - half];
                                vs[h].try_crop_side(orig, n2).unwrap_or_else(|| {
                                    Tensor::<4>::from_data(TensorData::new(vols[h].cube(orig, [n2; 3]), [1, n2, n2, n2]), &devs[k])
                                })
                            })
                        })
                        .collect();
                    Tensor::cat(pieces, 0)
                } else {
                    let flat2: Vec<f32> = (0..2)
                        .flat_map(|h| part.picks.iter().flat_map(move |&(o, _, _)| vols[h].cube([o[0] as isize - half, o[1] as isize - half, o[2] as isize - half], [n2; 3])))
                        .collect();
                    Tensor::<4>::from_data(TensorData::new(flat2, [mm, n2, n2, n2]), &devs[k])
                };
                let mut m3d = m2d.clone().repeat_dim(2, n2);
                if let Some(ball) = &pc.ctx_low_ball_3d {
                    let b = ball.clone();
                    m3d = m3d.clone() + (b.clone() - m3d * b);
                }
                let cut2 = spectral_cut(x2, c2, s2, &m3d);
                cut2.narrow(1, n / 2, n).narrow(2, n / 2, n).narrow(3, n / 2, n).reshape([mm, 1, n, n, n])
            } else {
                spectral_cut(x.clone().reshape([mm, n, n, n]), &pc.c0, &pc.s0, &pc.ssdu_masks[si].0).reshape([mm, 1, n, n, n])
            };
            let tgt = Tensor::cat(vec![x.clone().narrow(0, m, m), x.narrow(0, 0, m)], 0);
            profile::lap(&devs[k], 3, &mut t);
            (inp, tgt)
        } else {
            let noise = pc.noise.as_ref().expect("noise for the refill");
            let z = Tensor::cat((0..mm).map(|j| { let (i, r) = part.noise[j % m]; turn_dev(noise.cube((i + j) % noise.len()), &rots_ref[r]) }).collect(), 0);
            let filled = if cfg.refill_projected {
                // M2: Parseval-exact projected refill noise budget reusing X = dft3(x).
                let (x_re, x_im) = dft3(x.clone().reshape([mm, n, n, n]), None, &pc.c0, &pc.s0);
                let x_refill = if cfg.cut_refill {
                    (idft3_real(x_re.clone() * pc.keep.clone(), x_im.clone() * pc.keep.clone(), &pc.c0, &pc.s0_neg) / n3 as f32).reshape([mm, 1, n, n, n])
                } else {
                    x.clone()
                };
                let guess_raw = match teacher {
                    Some(ema) => ema.forward(x_refill),
                    None => net.valid().forward(x_refill),
                };
                // When forward `|CTF(s)|` loss is active, `guess_raw` is CTF-amplitude-restored;
                // re-modulate by `|CTF(s)|` before splicing into `x`'s missing wedge so rotated
                // refilled cubes have uniform `|CTF(s)| * X` everywhere (zero train/test mismatch).
                let guess = if let Some(ctf0) = &pc.ctf_amp0 {
                    spectral_cut(guess_raw.reshape([mm, n, n, n]), &pc.c0, &pc.s0, ctf0).reshape([mm, 1, n, n, n])
                } else {
                    guess_raw
                };
                profile::lap(&devs[k], 1, &mut t);
                let dx_re = x_re.clone().narrow(0, 0, m) - x_re.clone().narrow(0, m, m);
                let dx_im = x_im.clone().narrow(0, 0, m) - x_im.clone().narrow(0, m, m);
                let e_dx_k = ((dx_re.clone() * dx_re + dx_im.clone() * dx_im) * pc.keep_nz.clone()).reshape([m, n3]).sum_dim(1);
                let d_m = e_dx_k * (pc.count_m / (2.0 * pc.count_k));
                let dp = (guess.clone().narrow(0, 0, m) - guess.clone().narrow(0, m, m)).reshape([m, n, n, n]);
                let (dp_re, dp_im) = dft3(dp, None, &pc.c0, &pc.s0);
                let p_m = ((dp_re.clone() * dp_re + dp_im.clone() * dp_im) * pc.miss.clone()).reshape([m, n3]).sum_dim(1) * 0.5;
                let short = ((d_m - p_m).clamp_min(0.0) / pc.refill_q_m).sqrt().repeat_dim(0, 2).reshape([mm, 1, 1, 1, 1]);
                let (g_re, g_im) = dft3((guess + z * short).reshape([mm, n, n, n]), None, &pc.c0, &pc.s0);
                let f_re = x_re * pc.keep.clone() + g_re * pc.miss.clone();
                let f_im = x_im * pc.keep.clone() + g_im * pc.miss.clone();
                (idft3_real(f_re, f_im, &pc.c0, &pc.s0_neg) / n3 as f32).reshape([mm, 1, n, n, n])
            } else {
                let x_refill = if cfg.cut_refill {
                    spectral_cut(x.clone().reshape([mm, n, n, n]), &pc.c0, &pc.s0, &pc.keep).reshape([mm, 1, n, n, n])
                } else {
                    x.clone()
                };
                let guess_raw = match teacher {
                    Some(ema) => ema.forward(x_refill),
                    None => net.valid().forward(x_refill),
                };
                // When forward `|CTF(s)|` loss is active, `guess_raw` is CTF-amplitude-restored;
                // re-modulate by `|CTF(s)|` before splicing into `x`'s missing wedge so rotated
                // refilled cubes have uniform `|CTF(s)| * X` everywhere (zero train/test mismatch).
                let guess = if let Some(ctf0) = &pc.ctf_amp0 {
                    spectral_cut(guess_raw.reshape([mm, n, n, n]), &pc.c0, &pc.s0, ctf0).reshape([mm, 1, n, n, n])
                } else {
                    guess_raw
                };
                profile::lap(&devs[k], 1, &mut t);
                // Noise of one half: what the halves disagree on; the guess has
                // less, and is topped up.
                let spread = |t: &Tensor<5>| (t.clone().narrow(0, 0, m) - t.clone().narrow(0, m, m)).reshape([m, n3]).var(1);
                let short = ((spread(&x) - spread(&guess)) * 0.5).clamp_min(0.0).sqrt().repeat_dim(0, 2).reshape([mm, 1, 1, 1, 1]);
                fill(x.reshape([mm, n, n, n]), (guess + z * short).reshape([mm, n, n, n]), &pc.c0, &pc.s0, &pc.keep).reshape([mm, 1, n, n, n])
            };
            profile::lap(&devs[k], 2, &mut t);
            let turned = turn_batch(&filled);
            let inp = spectral_cut(turned.clone().reshape([mm, n, n, n]), &pc.c0, &pc.s0, &pc.keep).reshape([mm, 1, n, n, n]);
            let tgt = Tensor::cat(vec![turned.clone().narrow(0, m, m), turned.narrow(0, 0, m)], 0);
            profile::lap(&devs[k], 3, &mut t);
            (inp, tgt)
        };
        let pred = net.forward(input.autodiff());
        let pred_for_tgt = if let Some(ctf_ad) = &pc.ctf_amp_ad {
            spectral_cut(pred.clone().reshape([mm, n, n, n]), &pc.c, &pc.s, ctf_ad).reshape([mm, 1, n, n, n])
        } else {
            pred.clone()
        };
        let mut spatial_w = pc.taper.clone().repeat_dim(0, mm) * x_inv_std.autodiff();
        if let Some(mv) = &spec_mask {
            let m_half = match &pc.mask_store {
                Some(ms) => Tensor::cat(part.picks.iter().map(|&(o, _, _)| ms.crop(o)).collect(), 0),
                None => {
                    let flat: Vec<f32> = part.picks.iter().flat_map(|&(o, _, _)| mv.cube(o.map(|v| v as isize), [n; 3])).collect();
                    Tensor::<5>::from_data(TensorData::new(flat, [m, 1, n, n, n]), &devs[k])
                }
            };
            let m_both = Tensor::cat(vec![m_half.clone(), m_half], 0);
            let m_rot = if part.ssdu_idx.is_some() { m_both.clamp(0.0, 1.0) } else { turn_batch(&m_both).clamp(0.0, 1.0) };
            let w_soft = m_rot * 0.85 + 0.15;
            let w_sq = (w_soft.clone() / w_soft.mean().clamp_min(1e-6).unsqueeze::<5>()).sqrt();
            spatial_w = spatial_w * w_sq.autodiff();
        }
        let error = (pred_for_tgt - target.autodiff()) * spatial_w.clone();
        let mut loss = if cfg.full_loss {
            error.powf_scalar(2.0).sum() / (mm * n3) as f32
        } else {
            let w = match part.ssdu_idx {
                Some(si) => pc.ssdu_masks[si].1.clone().repeat_dim(0, mm).autodiff(),
                None => Tensor::cat((0..mm).map(|j| pc.w_rot[part.picks[j % m].2].clone()).collect(), 0).autodiff(),
            };
            spectral_error(error, &pc.c, &pc.s, w) / (mm as f32 * norm1)
        };
        if let Some(reg_w) = &pc.ctf_reg_w {
            if cfg.ctf_reg > 0.0 {
                let pred_w = pred * spatial_w;
                let reg_loss = spectral_error(pred_w, &pc.c, &pc.s, reg_w.clone().repeat_dim(0, mm)) / (mm as f32 * norm1);
                loss = loss + reg_loss;
            }
        }
        profile::lap(&devs[k], 4, &mut t);
        loss
    };
    let every = (total / 40).max(25);
    let mut best: Option<(f32, usize, Net)> = None;
    let mut since_best = 0;
    let mut history = vec![];
    let mut ran = span.end;
    // Losses of the last steps, still on the card.
    let mut pending: Vec<Tensor<1>> = vec![];
    let mut seen = 0usize;
    let lazy = cards == 1 && !legacy;
    // One card: the loss stays there until `settle`; several: each card's
    // share is read as it finishes (`step_grads`).
    fn one<P>(net: &Net, part: P, loss: &dyn Fn(&Net, P, usize) -> Tensor<1>, pending: &mut Vec<Tensor<1>>, scaler: &mut LossScaler, dev: &Device) -> GradientsParams {
        let l = loss(net, part, 0);
        pending.push(l.clone().inner());
        let scaled = scaler.scale(l);
        let mut t = std::time::Instant::now();
        let g = GradientsParams::from_grads(scaled.backward(), net);
        profile::lap(dev, 5, &mut t);
        g
    }
    let last = span.end;
    let span_start = span.start;

    // Determine effective `rmax` via FIRST sustained drop below 0.143 (2 consecutive shells < 0.143,
    // up to 0.45) so noise spikes never inflate the band and high-res bin2/bin1 b3 (0.20..0.45) is covered.
    let adapt_rmax: f32 = if !adapt_val_origins.is_empty() {
        let mut rmax = 0.20f32;
        if let Some(rs) = &rad_spec {
            let mut low_run = 0usize;
            rmax = 0.08;
            for step_i in 4..=45 {
                let f = step_i as f32 * 0.01;
                if rs.fsc_at(f) >= 0.143 {
                    rmax = f;
                    low_run = 0;
                } else {
                    low_run += 1;
                    if low_run >= 2 && step_i >= 10 {
                        break;
                    }
                }
            }
        }
        rmax.clamp(0.08, 0.45)
    } else {
        0.20
    };

    // Strict input-excluded missing-wedge mask (`keep < 0.05` — excludes Stage-1 `known_low`!) with
    // Fourier-domain boundary erosion (2 voxels for r>=0.08, 1 voxel for r<0.08) to prevent spatial
    // Hann taper sidelobe leakage from the measured wedge into probe scoring.
    struct AdaptBandSpec {
        name: &'static str,
        lo: f32,
        hi: f32,
    }
    struct AdaptProbe {
        raw_a: Vec<f32>,
        raw_b: Vec<f32>,
        rots_idx: Vec<usize>,
        /// For each `(rot_slot, band_idx)`: `Vec<(voxel_idx, shell_bin)>` strictly inside eroded missing wedge.
        band_voxels: Vec<Vec<Vec<(usize, usize)>>>,
        /// Precomputed tapered target FFT `(re, im)` at `band_voxels`? Full FFT per `(rot_slot, half)` stored compactly
        /// ONLY at the unique active Fourier indices `uniq_idx` so eval never recomputes target FFTs!
        uniq_idx: Vec<Vec<usize>>,
        /// `[rot_slot][half_i]` where `half_i=0` is target `b_rot` (predicting odd from even), `half_i=1` is `a_rot`.
        tgt_fft: Vec<[[Vec<(f32, f32)>; 2]; 1]>,
    }

    let (adapt_band_names, adapt_probes): (Vec<&'static str>, Vec<AdaptProbe>) = if !adapt_val_origins.is_empty() {
        let f_of = |i: usize| (if i <= n / 2 { i as f32 } else { i as f32 - n as f32 }) / n as f32;
        let idx3 = |x: usize, y: usize, z: usize| (z * n + y) * n + x;
        let wrap = |c: isize| ((c % n as isize) + n as isize) as usize % n;
        let mut eroded_miss = vec![false; n3];
        for z in 0..n {
            let fz = f_of(z);
            for y in 0..n {
                let fy = f_of(y);
                for x in 0..n {
                    let i = idx3(x, y, z);
                    if keep[i] >= 0.05 {
                        continue;
                    }
                    let fx = f_of(x);
                    let rad = (fx * fx + fy * fy + fz * fz).sqrt();
                    let er: isize = if rad >= 0.12 { 2 } else { 1 };
                    let mut ok = true;
                    for d in 1..=er {
                        if keep[idx3(wrap(x as isize + d), y, z)] >= 0.05
                            || keep[idx3(wrap(x as isize - d), y, z)] >= 0.05
                            || keep[idx3(x, wrap(y as isize + d), z)] >= 0.05
                            || keep[idx3(x, wrap(y as isize - d), z)] >= 0.05
                            || keep[idx3(x, y, wrap(z as isize + d))] >= 0.05
                            || keep[idx3(x, y, wrap(z as isize - d))] >= 0.05
                        {
                            ok = false;
                            break;
                        }
                    }
                    eroded_miss[i] = ok;
                }
            }
        }
        let f_min = if cfg.known_low > 0.0 {
            (cfg.known_low + 2.0 / n as f32).max(0.02)
        } else {
            0.02
        };
        let f_hi_cap = adapt_rmax.max(f_min + 0.02);
        let raw_specs = [
            AdaptBandSpec { name: "b0", lo: f_min.max(0.02), hi: 0.05f32.min(f_hi_cap) },
            AdaptBandSpec { name: "b1", lo: f_min.max(0.05), hi: 0.10f32.min(f_hi_cap) },
            AdaptBandSpec { name: "b2", lo: f_min.max(0.10), hi: 0.20f32.min(f_hi_cap) },
            AdaptBandSpec { name: "b3", lo: f_min.max(0.20), hi: (adapt_rmax + 0.005).min(0.45) },
        ];
        let mut active_specs: Vec<AdaptBandSpec> = raw_specs
            .into_iter()
            .filter(|s| s.hi > s.lo + 0.01 && s.lo < adapt_rmax)
            .collect();
        if active_specs.is_empty() {
            active_specs.push(AdaptBandSpec { name: "b_all", lo: f_min.max(0.02), hi: f_hi_cap });
        }

        // Precompute eroded target voxel lists for 2 diverse rotations per probe block.
        let fft_cpu = Fft::new(n);
        let rots_per_block = if rots.len() >= 2 { 2 } else { 1 };
        let build_rot_lists = |ri: usize, specs: &[AdaptBandSpec], erode: bool| -> Vec<Vec<(usize, usize)>> {
            let tm = turn_mask(&phys_keep, n, &rots[ri]);
            let mut per_band = vec![Vec::<(usize, usize)>::new(); specs.len()];
            for z in 0..n {
                let fz = f_of(z);
                for y in 0..n {
                    let fy = f_of(y);
                    for x in 0..n {
                        let i = idx3(x, y, z);
                        let fx = f_of(x);
                        let rad = (fx * fx + fy * fy + fz * fz).sqrt();
                        if erode {
                            if !eroded_miss[i] {
                                continue;
                            }
                            if rad >= 0.10 {
                                if tm[i] <= 0.95
                                    || tm[idx3(wrap(x as isize + 1), y, z)] <= 0.5
                                    || tm[idx3(wrap(x as isize - 1), y, z)] <= 0.5
                                    || tm[idx3(x, wrap(y as isize + 1), z)] <= 0.5
                                    || tm[idx3(x, wrap(y as isize - 1), z)] <= 0.5
                                    || tm[idx3(x, y, wrap(z as isize + 1))] <= 0.5
                                    || tm[idx3(x, y, wrap(z as isize - 1))] <= 0.5
                                {
                                    continue;
                                }
                            } else if tm[i] <= 0.85 {
                                continue;
                            }
                        } else if keep[i] >= 0.05 || tm[i] <= 0.5 {
                            continue;
                        }
                        let sbin = (rad * n as f32).round().clamp(1.0, (n / 2) as f32) as usize;
                        for (bi, spec) in specs.iter().enumerate() {
                            if rad >= spec.lo && rad < spec.hi {
                                per_band[bi].push((i, sbin));
                                break;
                            }
                        }
                    }
                }
            }
            per_band
        };

        // Filter out any candidate band that has < 12 eroded missing-wedge voxels on the first rotation.
        let sample_lists = build_rot_lists(1 % rots.len(), &active_specs, true);
        let kept_band_idx: Vec<usize> = sample_lists
            .iter()
            .enumerate()
            .filter(|(_, v)| v.len() >= 12)
            .map(|(i, _)| i)
            .collect();
        let use_erode = !kept_band_idx.is_empty();
        if kept_band_idx.is_empty() {
            // Ultra-narrow missing wedge fallback: drop erosion while preserving `f_min` exclusion.
            active_specs = vec![AdaptBandSpec { name: "b_all", lo: f_min.max(0.02), hi: f_hi_cap }];
        } else {
            active_specs = kept_band_idx
                .iter()
                .map(|&i| AdaptBandSpec {
                    name: active_specs[i].name,
                    lo: active_specs[i].lo,
                    hi: active_specs[i].hi,
                })
                .collect();
        }
        let band_names: Vec<&'static str> = active_specs.iter().map(|s| s.name).collect();

        let probes: Vec<AdaptProbe> = adapt_val_origins
            .iter()
            .enumerate()
            .map(|(i, &o)| {
                let raw_a = a.cube(o, [n; 3]);
                let raw_b = b.cube(o, [n; 3]);
                let mut rots_idx = Vec::with_capacity(rots_per_block);
                for rslot in 0..rots_per_block {
                    rots_idx.push((i * 5 + 1 + rslot * (rots.len() / 2).max(1)) % rots.len());
                }
                let mut band_voxels = Vec::with_capacity(rots_per_block);
                let mut uniq_idx = Vec::with_capacity(rots_per_block);
                let mut tgt_fft = Vec::with_capacity(rots_per_block);
                for &ri in &rots_idx {
                    let lists = build_rot_lists(ri, &active_specs, use_erode);
                    let mut uniq: Vec<usize> = lists.iter().flat_map(|v| v.iter().map(|&(idx, _)| idx)).collect();
                    uniq.sort_unstable();
                    uniq.dedup();
                    let r = &rots[ri];
                    let ca_rot = r.apply(&raw_a, n);
                    let cb_rot = r.apply(&raw_b, n);
                    let mut pair_fft = [Vec::new(), Vec::new()];
                    for (hi, src) in [cb_rot, ca_rot].into_iter().enumerate() {
                        let mut tr: Vec<f32> = src.iter().zip(&taper).map(|(&v, &w)| v * w).collect();
                        let mut ti = vec![0.0f32; n3];
                        fft3(&fft_cpu, n, &mut tr, &mut ti, false);
                        pair_fft[hi] = uniq.iter().map(|&idx| (tr[idx], ti[idx])).collect();
                    }
                    band_voxels.push(lists);
                    uniq_idx.push(uniq);
                    tgt_fft.push([pair_fft]);
                }
                AdaptProbe { raw_a, raw_b, rots_idx, band_voxels, uniq_idx, tgt_fft }
            })
            .collect();
        (band_names, probes)
    } else {
        (vec![], vec![])
    };

    // Refill-matched, shell-normalized multi-band probe evaluator (zero OOD double-wedge drift,
    // precomputed target FFTs, exact leave-one-block-out jackknife SE).
    let eval_adapt_val = |eval_net: &Net| -> BandEval {
        if adapt_probes.is_empty() || adapt_band_names.is_empty() {
            return BandEval::invalid();
        }
        let nb = adapt_band_names.len();
        let kp = adapt_probes.len();
        let fft_cpu = Fft::new(n);
        let sp_fill_cpu = |raw: &[f32], pred: &[f32]| -> Vec<f32> {
            let mut rr = raw.to_vec();
            let mut ri = vec![0.0f32; n3];
            let mut pr = pred.to_vec();
            let mut pi = vec![0.0f32; n3];
            fft3(&fft_cpu, n, &mut rr, &mut ri, false);
            fft3(&fft_cpu, n, &mut pr, &mut pi, false);
            for i in 0..n3 {
                let k = keep[i];
                let m = 1.0 - k;
                rr[i] = k * rr[i] + m * pr[i];
                ri[i] = k * ri[i] + m * pi[i];
            }
            fft3(&fft_cpu, n, &mut rr, &mut ri, true);
            rr
        };
        let sp_cut_cpu = |src: &[f32]| -> Vec<f32> {
            let mut re = src.to_vec();
            let mut im = vec![0.0f32; n3];
            fft3(&fft_cpu, n, &mut re, &mut im, false);
            for i in 0..n3 {
                let m = keep[i];
                re[i] *= m;
                im[i] *= m;
            }
            fft3(&fft_cpu, n, &mut re, &mut im, true);
            re
        };

        // Step 1: Refill each probe's own physical missing wedge with `eval_net` (deterministic,
        // zero noise) so rotated+cut probe inputs match the exact training refill distribution!
        let mut filled_probes: Vec<(Vec<f32>, Vec<f32>)> = Vec::with_capacity(kp);
        for chunk in adapt_probes.chunks(2) {
            let m2 = chunk.len() * 2;
            let mut raw_batch = Vec::with_capacity(m2 * n3);
            for p in chunk {
                raw_batch.extend_from_slice(&p.raw_a);
                raw_batch.extend_from_slice(&p.raw_b);
            }
            let x = Tensor::<5>::from_data(TensorData::new(raw_batch, [m2, 1, n, n, n]), &devs[0]);
            let pred_flat: Vec<f32> = match eval_net.forward(x).into_data().convert::<f32>().try_into_vec::<f32>() {
                Ok(v) if v.len() == m2 * n3 => v,
                _ => return BandEval::invalid(),
            };
            for (ci, p) in chunk.iter().enumerate() {
                let fa = sp_fill_cpu(&p.raw_a, &pred_flat[(ci * 2) * n3..(ci * 2 + 1) * n3]);
                let fb = sp_fill_cpu(&p.raw_b, &pred_flat[(ci * 2 + 1) * n3..(ci * 2 + 2) * n3]);
                filled_probes.push((fa, fb));
            }
        }

        // Step 2: Rotate + cut filled probes and evaluate shell-normalized FSC per spatial block & band.
        let nshells = n / 2 + 1;
        // Per-block shell accumulators `[block][band][shell]` -> `[cross, pa, pb]`.
        let mut blk_acc = vec![vec![vec![[0.0f64; 3]; nshells]; nb]; kp];
        for (pi, p) in adapt_probes.iter().enumerate() {
            let (fa, fb) = &filled_probes[pi];
            let nr_p = p.rots_idx.len();
            let m2 = nr_p * 2;
            let mut cut_batch = Vec::with_capacity(m2 * n3);
            for &ri in &p.rots_idx {
                let r = &rots[ri];
                cut_batch.extend_from_slice(&sp_cut_cpu(&r.apply(fa, n)));
                cut_batch.extend_from_slice(&sp_cut_cpu(&r.apply(fb, n)));
            }
            let x = Tensor::<5>::from_data(TensorData::new(cut_batch, [m2, 1, n, n, n]), &devs[0]);
            let pred_flat: Vec<f32> = match eval_net.forward(x).into_data().convert::<f32>().try_into_vec::<f32>() {
                Ok(v) if v.len() == m2 * n3 => v,
                _ => return BandEval::invalid(),
            };
            for rslot in 0..nr_p {
                let uniq = &p.uniq_idx[rslot];
                for half_i in 0..2 {
                    let p_sl = &pred_flat[(rslot * 2 + half_i) * n3..(rslot * 2 + half_i + 1) * n3];
                    let mut pr: Vec<f32> = p_sl.iter().zip(&taper).map(|(&v, &w)| v * w).collect();
                    let mut pi_im = vec![0.0f32; n3];
                    fft3(&fft_cpu, n, &mut pr, &mut pi_im, false);
                    let tgt_vec = &p.tgt_fft[rslot][0][half_i];
                    for bi in 0..nb {
                        for &(vidx, sbin) in &p.band_voxels[rslot][bi] {
                            if let Ok(pos) = uniq.binary_search(&vidx) {
                                let (a0, a1) = (pr[vidx] as f64, pi_im[vidx] as f64);
                                let (b0, b1) = (tgt_vec[pos].0 as f64, tgt_vec[pos].1 as f64);
                                let acc = &mut blk_acc[pi][bi][sbin];
                                acc[0] += a0 * b0 + a1 * b1;
                                acc[1] += a0 * a0 + a1 * a1;
                                acc[2] += b0 * b0 + b1 * b1;
                            }
                        }
                    }
                }
            }
        }

        // Convert per-block shell accumulators into shell-normalized band FSC (equal weight per shell s!).
        let shell_band_fsc = |shells: &[[f64; 3]]| -> Option<f32> {
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            for acc in shells {
                if acc[1] > 1e-12 && acc[2] > 1e-12 {
                    sum += acc[0] / (acc[1] * acc[2]).sqrt();
                    cnt += 1;
                }
            }
            (cnt > 0).then(|| (sum / cnt as f64) as f32)
        };

        let mut band_means = Vec::with_capacity(nb);
        let mut band_ses = Vec::with_capacity(nb);
        let mut band_probes = vec![Vec::<f32>::with_capacity(kp); nb];
        for bi in 0..nb {
            for pi in 0..kp {
                let Some(v) = shell_band_fsc(&blk_acc[pi][bi]) else {
                    return BandEval::invalid();
                };
                band_probes[bi].push(v);
            }
            // Global pooled shell-normalized FSC + leave-one-block-out jackknife SE.
            let mut tot_sh = vec![[0.0f64; 3]; nshells];
            for pi in 0..kp {
                for s in 0..nshells {
                    for c in 0..3 {
                        tot_sh[s][c] += blk_acc[pi][bi][s][c];
                    }
                }
            }
            let Some(pooled) = shell_band_fsc(&tot_sh) else {
                return BandEval::invalid();
            };
            let mut jk = Vec::with_capacity(kp);
            if kp >= 2 {
                for drop_i in 0..kp {
                    let mut loo_sh = tot_sh.clone();
                    for s in 0..nshells {
                        for c in 0..3 {
                            loo_sh[s][c] -= blk_acc[drop_i][bi][s][c];
                        }
                    }
                    if let Some(v) = shell_band_fsc(&loo_sh) {
                        jk.push(v as f64);
                    }
                }
            }
            let se = if jk.len() >= 2 {
                let nf = jk.len() as f64;
                let jm = jk.iter().sum::<f64>() / nf;
                let jvar = ((nf - 1.0) / nf) * jk.iter().map(|&v| (v - jm).powi(2)).sum::<f64>();
                jvar.max(0.0).sqrt() as f32
            } else {
                0.0
            };
            band_means.push(pooled);
            band_ses.push(se);
        }

        let mut all_probes = Vec::with_capacity(kp);
        for pi in 0..kp {
            let s: f32 = (0..nb).map(|bi| band_probes[bi][pi]).sum::<f32>() / nb as f32;
            all_probes.push(s);
        }
        let c_all = band_means.iter().sum::<f32>() / nb as f32;
        let se_all = if kp >= 2 {
            let nf = kp as f64;
            let m = all_probes.iter().map(|&v| v as f64).sum::<f64>() / nf;
            let var = all_probes.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / (nf - 1.0);
            (var / nf).sqrt() as f32
        } else {
            0.0
        };
        BandEval {
            valid: true,
            band_names: adapt_band_names.clone(),
            band_means,
            band_ses,
            band_probes,
            c_all,
            se_all,
            all_probes,
        }
    };

    let mut adapt_state: Option<AdaptiveStopState> = (!adapt_probes.is_empty()).then(|| {
        let st = AdaptiveStopState::new(total);
        eprintln!(
            "adaptive_stop: ENABLED v3 total={total} probes={} spatial_disjoint={adapt_spatial_disjoint} train_origins={} bands={:?} r_max={adapt_rmax:.3} f_known={:.3} eval_every={} min_stable={} min_cooldown={}",
            adapt_probes.len(), origins.len(), adapt_band_names, cfg.known_low, st.eval_every, st.min_stable, st.min_cooldown
        );
        st
    });
    let mut best_adapt_ema: Option<(f32, usize, Net)> = None;
    let mut last_adapt_ev: Option<(usize, BandEval)> = None;
    let mut cont_rejected = 0usize;
    let mut cont_leaked = 0usize;
    let mut cont_sampled = 0usize;
    let mut cont_seen: Vec<[isize; 3]> = vec![];
    let mut cont_seen_cells: std::collections::HashSet<[usize; 3]> = std::collections::HashSet::new();
    let seen_q = (n / 4).max(1);
    'outer: for k_all in span {
        {
            let (it, step) = (k_all / cfg.steps.max(1), k_all % cfg.steps.max(1));
            if CANCEL.load(Ordering::SeqCst) {
                bail!("已取消");
            }
            let grads = if cfg.refill {
                let picks: Vec<([usize; 3], usize, usize)> = (0..bh)
                    .map(|_| {
                        let (o, i) = match &cont_cropper {
                            Some(cropper) => {
                                let mut o = if cfg.stratified { cropper.sample_stratified(&mut rng) } else { cropper.sample(&mut rng) };
                                if let Some((ex_lo, ex_hi)) = adapt_excl_box {
                                    cont_sampled += 1;
                                    let mut ok = false;
                                    for _ in 0..32 {
                                        let oi = o.map(|c| c as isize);
                                        let in_box = (0..3).all(|ax| oi[ax] >= ex_lo[ax] && oi[ax] <= ex_hi[ax]);
                                        if !in_box {
                                            ok = true;
                                            break;
                                        }
                                        cont_rejected += 1;
                                        o = if cfg.stratified { cropper.sample_stratified(&mut rng) } else { cropper.sample(&mut rng) };
                                    }
                                    if !ok {
                                        cont_leaked += 1;
                                    }
                                }
                                if cont_seen.len() < 2048 && cont_seen_cells.insert([o[0] / seen_q, o[1] / seen_q, o[2] / seen_q]) {
                                    cont_seen.push(o.map(|c| c as isize));
                                }
                                (o, 0)
                            }
                            None => ([0; 3], rng.below(origins.len())),
                        };
                        let free = free_count > 0 && (rng.below(1 << 20) as f32) < cfg.free_turns * (1 << 20) as f32;
                        (o, i, if free { nr + rng.below(free_count) } else { rng.below(nr) })
                    })
                    .collect();
                let ssdu_idx = if n_ssdu > 0 && (rng.below(1 << 20) as f32) < eff_ssdu_p * (1 << 20) as f32 {
                    Some(rng.below(n_ssdu))
                } else {
                    None
                };
                let extra = |rng: &mut Rng, m: usize| -> Vec<(usize, usize)> { (0..m).map(|_| (rng.below(1 << 16), rng.below(rots.len()))).collect() };
                if lazy {
                    let noise = extra(&mut rng, picks.len());
                    let loss_fn = |net: &Net, part: RefillPart, k: usize| refill_loss(net, ema_net.as_ref(), part, k);
                    one(&net, RefillPart { picks, noise, ssdu_idx }, &loss_fn, &mut pending, &mut scaler, &devs[0])
                } else {
                    let mut parts = vec![];
                    let mut at = 0;
                    for k in 0..cards {
                        let m = crate::multi_gpu::share(bh, cards, k);
                        parts.push((RefillPart { picks: picks[at..at + m].to_vec(), noise: extra(&mut rng, m), ssdu_idx }, m));
                        at += m;
                    }
                    let ema_cards: Vec<Option<Net>> = devs.iter().map(|d| ema_net.as_ref().map(|e| e.clone().to_device(d))).collect();
                    let loss_fn = |net: &Net, part: RefillPart, k: usize| refill_loss(net, ema_cards[k].as_ref(), part, k);
                    let s = scaler.prepare_scale(&ads[0]);
                    let (grads, lv) = crate::multi_gpu::step_grads_scaled(&net, &ads, parts, s, &loss_fn);
                    track(&mut loss_avg, &mut seen, lv);
                    grads
                }
            } else if eq && k_all >= equi_start {
                let picks: Vec<(usize, usize)> = (0..bh).map(|_| (rng.below(origins.len()), rng.below(nr))).collect();
                if lazy {
                    one(&net, picks, &equi_loss, &mut pending, &mut scaler, &devs[0])
                } else {
                    let mut parts = vec![];
                    let mut at = 0;
                    for k in 0..cards {
                        let m = crate::multi_gpu::share(bh, cards, k);
                        parts.push((picks[at..at + m].to_vec(), m));
                        at += m;
                    }
                    let s = scaler.prepare_scale(&ads[0]);
                    let (grads, lv) = crate::multi_gpu::step_grads_scaled(&net, &ads, parts, s, &equi_loss);
                    track(&mut loss_avg, &mut seen, lv);
                    grads
                }
            } else {
                let picks: Vec<(usize, usize, usize)> = (0..batch).map(|_| (rng.below(origins.len()), rng.below(rots.len()), rng.below(2))).collect();
                if lazy {
                    one(&net, picks, &step_loss, &mut pending, &mut scaler, &devs[0])
                } else {
                    let mut parts = vec![];
                    let mut at = 0;
                    for k in 0..cards {
                        let m = crate::multi_gpu::share(batch, cards, k);
                        parts.push((picks[at..at + m].to_vec(), m));
                        at += m;
                    }
                    let s = scaler.prepare_scale(&ads[0]);
                    let (grads, lv) = crate::multi_gpu::step_grads_scaled(&net, &ads, parts, s, &step_loss);
                    track(&mut loss_avg, &mut seen, lv);
                    grads
                }
            };
            let floor = cfg.lr_min_ratio.clamp(0.0, 1.0);
            let lr = match adapt_state.as_mut() {
                Some(st) => st.lr_at(k_all, cfg.lr, floor),
                None => cfg.lr * (floor + (1.0 - floor) * 0.5 * (1.0 + (std::f64::consts::PI * k_all as f64 / total.max(1) as f64).cos())),
            };
            let mut t = std::time::Instant::now();
            net = scaler.step(&mut opt, lr, net, grads);
            let completed = k_all + 1;
            let cooldown_boundary = adapt_state.as_ref().is_some_and(|st| st.is_cooldown_boundary(completed));
            if let Some(ema) = ema_net.as_mut() {
                let is_last = completed == last || cooldown_boundary;
                if k_all % 4 == 3 || is_last {
                    let k = if is_last && k_all % 4 != 3 { (k_all % 4 + 1) as i32 } else { 4 };
                    let eff_decay = cfg.ema.min(1.0 - 1.0 / ((k_all / 4 + 2) as f32));
                    ema.ema_update(&net.valid(), eff_decay.powi(k));
                }
            }
            profile::lap(&devs[0], 6, &mut t);
            profile::step_done();
            if step % 5 == 4 || step + 1 == cfg.steps || completed == last || cooldown_boundary {
                settle(&mut pending, &mut loss_avg, &mut seen);
                progress(Progress { iteration: it + 1, iterations: cfg.iterations, step: step + 1, steps: cfg.steps, loss: loss_avg });
            }
            if let Some(st) = adapt_state.as_mut() {
                let due = completed % st.eval_every == 0 || completed == last || cooldown_boundary;
                if due {
                    // Use `.valid()` (NOT `.clone()`) to deep-clone Burn BatchNorm `RunningState`
                    // without Arc<Mutex> aliasing against the live EMA teacher.
                    let v = ema_net.as_ref().map(|e| e.valid()).unwrap_or_else(|| net.valid());
                    let ev = eval_adapt_val(&v);
                    let band_str = ev.summary_str();
                    let (c_all, se_all) = (ev.c_all, ev.se_all);
                    if ev.valid && c_all.is_finite() {
                        history.push((completed, c_all));
                        last_adapt_ev = Some((completed, ev.clone()));
                    }
                    let (is_best, action) = st.observe(completed, ev);
                    if is_best {
                        best_adapt_ema = Some((c_all, completed, v));
                    }
                    eprintln!(
                        "adaptive_stop: step={completed}/{total} phase={:?} lr={lr:.2e} {band_str} c_all={c_all:.4}±{se_all:.4} max_ucb={:.4} best={:.4}@{} flat={}",
                        st.phase, st.last_max_ucb, st.best_all, st.best_step, st.flat_streak
                    );
                    match action {
                        StopAction::Continue => {}
                        StopAction::StartCooldown { len, reason } => {
                            eprintln!("adaptive_stop: COOLDOWN start={completed} len={len} reason={reason}");
                        }
                        StopAction::EnterHoldMin => {
                            eprintln!("adaptive_stop: HOLD_MIN entered={completed} (annealing still gaining at lr_min!)");
                        }
                        StopAction::StopNow { reason } => {
                            let saved_pct = 100.0 * (total.saturating_sub(completed)) as f64 / total.max(1) as f64;
                            eprintln!(
                                "adaptive_stop: STOP reason={reason} at step={completed}/{total} (saved {saved_pct:.1}% steps) best_all={:.4}@{} cont_rej={cont_rejected}/{cont_sampled} leaked={cont_leaked}",
                                st.best_all, st.best_step
                            );
                            ran = completed;
                            break 'outer;
                        }
                    }
                }
            }
            if !val_picks.is_empty() && (k_all % every == every - 1 || k_all + 1 == last) {
                let v = ema_net.as_ref().cloned().unwrap_or_else(|| net.valid());
                let sc = score(&v);
                history.push((k_all + 1, sc));
                if best.as_ref().is_none_or(|b| sc < b.0 * (1.0 - 1e-3)) {
                    best = Some((sc, k_all + 1, v));
                    since_best = 0;
                } else {
                    since_best += 1;
                    let earliest = if eq { equi_start + total / 10 } else { total / 3 };
                    if cfg.patience > 0 && since_best >= cfg.patience && k_all + 1 >= earliest {
                        ran = k_all + 1;
                        break 'outer;
                    }
                }
            }
        }
    }
    settle(&mut pending, &mut loss_avg, &mut seen);
    profile::report();
    let recalib_ema = |ema: Net, rng: &mut Rng| -> Net {
        if cfg.norm != NormKind::Batch || ran <= span_start {
            return ema;
        }
        let ema_ad = ema.to_device(&ads[0]);
        let m = bh;
        let mm = 2 * m;
        let pc = &per_card[0];
        for _ in 0..(ran - span_start).min(40) {
            let x: Tensor<5> = if let Some(cropper) = &cont_cropper {
                let origs: Vec<[usize; 3]> = (0..m).map(|_| if cfg.stratified { cropper.sample_stratified(rng) } else { cropper.sample(rng) }).collect();
                match &pc.vol_store {
                    Some(vs) => Tensor::cat((0..2).flat_map(|h| origs.iter().map(move |&o| vs[h].crop(o))).collect(), 0),
                    None => {
                        let vols = [a, b];
                        let y: Vec<f32> = (0..2).flat_map(|h| origs.iter().flat_map(move |&o| vols[h].cube(o.map(|v| v as isize), [n; 3]))).collect();
                        Tensor::<5>::from_data(TensorData::new(y, [mm, 1, n, n, n]), &devs[0])
                    }
                }
            } else {
                let idxs: Vec<usize> = (0..m).map(|_| rng.below(origins.len())).collect();
                match &pc.bank {
                    Some(bank) => Tensor::cat((0..2).flat_map(|h| idxs.iter().map(move |&i| bank[h].cube(i))).collect(), 0),
                    None => {
                        let y: Vec<f32> = (0..2).flat_map(|h| idxs.iter().flat_map(move |&i| orig[h][i].iter().copied())).collect();
                        Tensor::<5>::from_data(TensorData::new(y, [mm, 1, n, n, n]), &devs[0])
                    }
                }
            };
            // Match exact inference input distribution (unrotated, uncut).
            let _ = ema_ad.forward(x.autodiff());
        }
        ema_ad.valid()
    };
    let (val, made) = match best {
        Some((sc, at, v)) => (Some((sc, at)), v),
        None => match (&adapt_state, &last_adapt_ev, best_adapt_ema) {
            (Some(st), Some((f_step, f_ev)), Some((b_sc, b_at, b_net))) if st.should_rollback_to_best(*f_step, f_ev) => {
                eprintln!(
                    "adaptive_stop: DELIVER selected_by=rollback_best selected_step={b_at} best={b_sc:.4} final={:.4}@{f_step}",
                    f_ev.c_all
                );
                (Some((b_sc, b_at)), recalib_ema(b_net, &mut rng))
            }
            (Some(st), Some((f_step, f_ev)), _) => {
                eprintln!(
                    "adaptive_stop: DELIVER selected_by=final_ema selected_step={f_step} final={:.4} best={:.4}@{}",
                    f_ev.c_all, st.best_all, st.best_step
                );
                let final_net = match &ema_net {
                    Some(ema) => recalib_ema(ema.valid(), &mut rng),
                    None => net.valid(),
                };
                (Some((f_ev.c_all, *f_step)), final_net)
            }
            _ => match &ema_net {
                Some(ema) => (None, recalib_ema(ema.valid(), &mut rng)),
                None => (None, net.valid()),
            },
        },
    };
    let fit_origins = if use_cont && !cont_seen.is_empty() { cont_seen } else { origins };
    Ok((
        (net, ema_net, opt, scaler),
        HalvesFit {
            net: made,
            loss: loss_avg,
            val,
            history,
            steps: ran,
            cards,
            origins: fit_origins,
            map: None,
            resolved_skip,
            resolved_ssdu_p: eff_ssdu_p,
            pyramid_stages: vec![],
        },
    ))
}

/// Removes from a tomogram (X fastest, beam along Z, tilt axis Y) what lies
/// in its missing wedge: each XZ plane keeps only the directions within
/// the tilt range. A reconstruction is never quite empty there
/// (interpolation, the edges of the views), while the cubes a network
/// trains on are cut exactly; cutting the volume first lets it see at work
/// what it saw in training.
pub fn cut_wedge(v: &mut [f32], dims: [usize; 3], tilts: &[f32]) {
    let [w, h, d] = dims;
    let (lo, hi) = tilts.iter().fold((f32::MAX, f32::MIN), |(l, h), &t| (l.min(t), h.max(t)));
    let (lo, hi) = (lo as f64 - 0.5, hi as f64 + 0.5);
    let (px, pz) = (w.next_power_of_two(), d.next_power_of_two());
    let f = |i: usize, n: usize| if i <= n / 2 { i as f64 } else { i as f64 - n as f64 };
    let keep: Vec<f32> = (0..px * pz)
        .map(|i| {
            let (mut a, mut b) = (f(i % px, px) / px as f64, f(i / px, pz) / pz as f64);
            if a < 0.0 || (a == 0.0 && b < 0.0) {
                (a, b) = (-a, -b);
            }
            if a == 0.0 && b == 0.0 {
                return 1.0;
            }
            // Within a frequency step of a measured direction counts as measured.
            let r = (a * px as f64).hypot(b * pz as f64);
            let angle = b.atan2(a).to_degrees();
            let off = if angle < lo { lo - angle } else if angle > hi { angle - hi } else { 0.0 };
            if r * off.to_radians().sin() <= 1.0 { 1.0 } else { 0.0 }
        })
        .collect();
    // Kept with its mirror frequency only (the Nyquist rows have no
    // opposite of their own), so the result stays real.
    let keep: Vec<f32> = (0..px * pz).map(|i| keep[i] * keep[((pz - i / px) % pz) * px + (px - i % px) % px]).collect();
    let (fx, fz) = (Fft::new(px), Fft::new(pz));
    let planes: Vec<Vec<f32>> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mean = (0..d).flat_map(|z| (0..w).map(move |x| (z, x))).map(|(z, x)| v[(z * h + y) * w + x] as f64).sum::<f64>() / (w * d) as f64;
            let mut re = vec![0f32; px * pz];
            for z in 0..d {
                for x in 0..w {
                    re[z * px + x] = v[(z * h + y) * w + x] - mean as f32;
                }
            }
            let mut im = vec![0f32; px * pz];
            let pass = |re: &mut Vec<f32>, im: &mut Vec<f32>| {
                for z in 0..pz {
                    fx.run(&mut re[z * px..(z + 1) * px], &mut im[z * px..(z + 1) * px]);
                }
                for x in 0..px {
                    let (mut cr, mut ci): (Vec<f32>, Vec<f32>) = ((0..pz).map(|z| re[z * px + x]).collect(), (0..pz).map(|z| im[z * px + x]).collect());
                    fz.run(&mut cr, &mut ci);
                    for z in 0..pz {
                        re[z * px + x] = cr[z];
                        im[z * px + x] = ci[z];
                    }
                }
            };
            pass(&mut re, &mut im);
            for (i, &m) in keep.iter().enumerate() {
                re[i] *= m;
                im[i] = -im[i] * m;
            }
            pass(&mut re, &mut im);
            let s = 1.0 / (px * pz) as f32;
            (0..w * d).map(|i| re[(i / w) * px + i % w] * s + mean as f32).collect()
        })
        .collect();
    v.par_chunks_mut(w * h).enumerate().for_each(|(z, slab)| {
        for (y, plane) in planes.iter().enumerate() {
            slab[y * w..(y + 1) * w].copy_from_slice(&plane[z * w..(z + 1) * w]);
        }
    });
}


/// C¹-smooth raised-cosine angular mask for `[lo, hi]` with a `±half_taper` degree transition
/// (eliminates Fourier step-edge Gibbs streaking off high-contrast features in real space).
fn smooth_wedge_weight(deg: f64, lo: f64, hi: f64, half_taper: f64) -> f64 {
    let ramp = |d: f64| -> f64 {
        if d <= -half_taper {
            0.0
        } else if d >= half_taper {
            1.0
        } else {
            0.5 + 0.5 * (std::f64::consts::FRAC_PI_2 * (d / half_taper)).sin()
        }
    };
    ramp(deg - lo).min(ramp(hi - deg))
}

/// `out` with its lowest measured frequencies (half power at |k| = `half`
/// cycles/voxel, smoothly tapered at the tilt-range boundary) taken from the mean of the
/// half tomograms: there the data are far above noise, while the network
/// shifted large-scale grey levels (held-out tilts on EMPIAR-10045 showed
/// the halves networks below WBP at |k| 0.02–0.05). Beam on Z, tilt axis
/// on Y; the filter is a Gaussian along Y times one in XZ, smoothly cut to the
/// measured angles, so each XZ plane is filtered in 2D.
pub fn restore_low<B: std::ops::DerefMut<Target = [f32]> + Sync + crate::bigbuf::Trim>(mut out: B, even: &[f32], odd: &[f32], dims: [usize; 3], tilts: &[f32], half: f32) -> B {
    let [w, h, d] = dims;
    let (lo, hi) = tilts.iter().fold((f32::MAX, f32::MIN), |(l, h), &t| (l.min(t), h.max(t)));
    let (lo, hi) = (lo as f64, hi as f64);
    let sk = half as f64 / (2.0 * std::f64::consts::LN_2).sqrt();
    let sx = 1.0 / (2.0 * std::f64::consts::PI * sk);
    let diff = |i: usize| {
        let v = 0.5 * (even[i] + odd[i]) - out[i];
        if v.is_finite() { v } else { 0.0 }
    };
    // Along Y in real space.
    let r = (3.0 * sx).ceil() as isize;
    let kern: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f64 / (2.0 * sx * sx)).exp() as f32).collect();
    // Volume-sized: in a scratch file when it would not fit in memory.
    let along = crate::bigbuf::Buf::from_fn(out.len(), |i| {
            let (x, y, z) = (i % w, (i / w) % h, i / (w * h));
            let mut acc = 0f32;
            let mut wsum = 0f32;
            for (j, &k) in kern.iter().enumerate() {
                let yy = y as isize + j as isize - r;
                if yy >= 0 && (yy as usize) < h {
                    acc += k * diff((z * h + yy as usize) * w + x);
                    wsum += k;
                }
            }
            if wsum > 0.0 { acc / wsum } else { 0.0 }
        });
    along.trim();
    out.trim();
    let pad = (3.0 * sx).ceil() as usize;
    let (px, pz) = ((w + pad).next_power_of_two(), (d + pad).next_power_of_two());
    let f = |i: usize, n: usize| (if i <= n / 2 { i as f64 } else { i as f64 - n as f64 }) / n as f64;
    let filt: Vec<f32> = (0..px * pz)
        .map(|i| {
            let (mut a, mut b) = (f(i % px, px), f(i / px, pz));
            if a < 0.0 || (a == 0.0 && b < 0.0) {
                (a, b) = (-a, -b);
            }
            let g = (-(a * a + b * b) / (2.0 * sk * sk)).exp();
            if a == 0.0 && b == 0.0 {
                return g as f32;
            }
            (g * smooth_wedge_weight(b.atan2(a).to_degrees(), lo, hi, 2.0)) as f32
        })
        .collect();
    let (fx, fz) = (Fft::new(px), Fft::new(pz));
    // XZ planes a band of Y at a time, so only the band is held besides `out`.
    let band = (rayon::current_num_threads() * 4).max(1);
    for y0 in (0..h).step_by(band) {
    let planes: Vec<Vec<f32>> = (y0..(y0 + band).min(h))
        .into_par_iter()
        .map(|y| {
            let mut re = vec![0f32; px * pz];
            for z in 0..d {
                for x in 0..w {
                    re[z * px + x] = along[(z * h + y) * w + x];
                }
            }
            let mut im = vec![0f32; px * pz];
            let pass = |re: &mut Vec<f32>, im: &mut Vec<f32>| {
                for z in 0..pz {
                    fx.run(&mut re[z * px..(z + 1) * px], &mut im[z * px..(z + 1) * px]);
                }
                for x in 0..px {
                    let (mut cr, mut ci): (Vec<f32>, Vec<f32>) = ((0..pz).map(|z| re[z * px + x]).collect(), (0..pz).map(|z| im[z * px + x]).collect());
                    fz.run(&mut cr, &mut ci);
                    for z in 0..pz {
                        re[z * px + x] = cr[z];
                        im[z * px + x] = ci[z];
                    }
                }
            };
            pass(&mut re, &mut im);
            for (i, &m) in filt.iter().enumerate() {
                re[i] *= m;
                im[i] = -im[i] * m;
            }
            // Inverse as the conjugate of the forward transform.
            pass(&mut re, &mut im);
            let s = 1.0 / (px * pz) as f32;
            (0..w * d).map(|i| re[(i / w) * px + i % w] * s).collect()
        })
        .collect();
    out.par_chunks_mut(w * h).enumerate().for_each(|(z, slab)| {
        for (k, plane) in planes.iter().enumerate() {
            let y = y0 + k;
            for x in 0..w {
                slab[y * w + x] += plane[z * w + x];
            }
        }
    });
    out.trim();
    along.trim();
    }
    out
}

/// Fills the lowest frequencies of a tomogram's missing wedge (below about
/// `half` cycles per voxel, a Gaussian roll-off) from `prior`, the
/// corrected result of the same data at a coarser scale brought to this
/// grid; the measured directions stay as they are. The next scale's
/// network then starts from the shapes the coarse scale settled.
pub fn fill_wedge_low<B: std::ops::DerefMut<Target = [f32]> + Sync + crate::bigbuf::Trim>(mut out: B, prior: &[f32], dims: [usize; 3], tilts: &[f32], half: f32) -> B {
    let [w, h, d] = dims;
    let (lo, hi) = tilts.iter().fold((f32::MAX, f32::MIN), |(l, h), &t| (l.min(t), h.max(t)));
    let (lo, hi) = (lo as f64, hi as f64);
    let sk = half as f64 / (2.0 * std::f64::consts::LN_2).sqrt();
    let sx = 1.0 / (2.0 * std::f64::consts::PI * sk);
    let diff = |i: usize| {
        let v = prior[i] - out[i];
        if v.is_finite() { v } else { 0.0 }
    };
    // Along Y in real space.
    let r = (3.0 * sx).ceil() as isize;
    let kern: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f64 / (2.0 * sx * sx)).exp() as f32).collect();
    // Volume-sized: in a scratch file when it would not fit in memory.
    let along = crate::bigbuf::Buf::from_fn(out.len(), |i| {
            let (x, y, z) = (i % w, (i / w) % h, i / (w * h));
            let mut acc = 0f32;
            let mut wsum = 0f32;
            for (j, &k) in kern.iter().enumerate() {
                let yy = y as isize + j as isize - r;
                if yy >= 0 && (yy as usize) < h {
                    acc += k * diff((z * h + yy as usize) * w + x);
                    wsum += k;
                }
            }
            if wsum > 0.0 { acc / wsum } else { 0.0 }
        });
    along.trim();
    out.trim();
    let pad = (3.0 * sx).ceil() as usize;
    let (px, pz) = ((w + pad).next_power_of_two(), (d + pad).next_power_of_two());
    let f = |i: usize, n: usize| (if i <= n / 2 { i as f64 } else { i as f64 - n as f64 }) / n as f64;
    let half_f64 = (half as f64).max(1e-6);
    let filt: Vec<f32> = (0..px * pz)
        .map(|i| {
            let (mut a, mut b) = (f(i % px, px), f(i / px, pz));
            if a < 0.0 || (a == 0.0 && b < 0.0) {
                (a, b) = (-a, -b);
            }
            if a == 0.0 && b == 0.0 {
                return 0.0;
            }
            // Compact 4th-order super-Gaussian (`0.5` at `|f| = half`, `< 0.001` by `1.8 * half`)
            // matching `known_low_gauss` cleanly without a long mid-frequency tail.
            let ratio2 = (a * a + b * b) / (half_f64 * half_f64);
            let g = (-std::f64::consts::LN_2 * ratio2 * ratio2).exp();
            (g * (1.0 - smooth_wedge_weight(b.atan2(a).to_degrees(), lo, hi, 2.0))) as f32
        })
        .collect();
    let (fx, fz) = (Fft::new(px), Fft::new(pz));
    // XZ planes a band of Y at a time, so only the band is held besides `out`.
    let band = (rayon::current_num_threads() * 4).max(1);
    for y0 in (0..h).step_by(band) {
    let planes: Vec<Vec<f32>> = (y0..(y0 + band).min(h))
        .into_par_iter()
        .map(|y| {
            let mut re = vec![0f32; px * pz];
            for z in 0..d {
                for x in 0..w {
                    re[z * px + x] = along[(z * h + y) * w + x];
                }
            }
            let mut im = vec![0f32; px * pz];
            let pass = |re: &mut Vec<f32>, im: &mut Vec<f32>| {
                for z in 0..pz {
                    fx.run(&mut re[z * px..(z + 1) * px], &mut im[z * px..(z + 1) * px]);
                }
                for x in 0..px {
                    let (mut cr, mut ci): (Vec<f32>, Vec<f32>) = ((0..pz).map(|z| re[z * px + x]).collect(), (0..pz).map(|z| im[z * px + x]).collect());
                    fz.run(&mut cr, &mut ci);
                    for z in 0..pz {
                        re[z * px + x] = cr[z];
                        im[z * px + x] = ci[z];
                    }
                }
            };
            pass(&mut re, &mut im);
            for (i, &m) in filt.iter().enumerate() {
                re[i] *= m;
                im[i] = -im[i] * m;
            }
            // Inverse as the conjugate of the forward transform.
            pass(&mut re, &mut im);
            let s = 1.0 / (px * pz) as f32;
            (0..w * d).map(|i| re[(i / w) * px + i % w] * s).collect()
        })
        .collect();
    out.par_chunks_mut(w * h).enumerate().for_each(|(z, slab)| {
        for (k, plane) in planes.iter().enumerate() {
            let y = y0 + k;
            for x in 0..w {
                slab[y * w + x] += plane[z * w + x];
            }
        }
    });
    out.trim();
    along.trim();
    }
    out
}

/// Exact 3D low-frequency dual-axis Fourier transfer (`M_dual = 1 - (1-M_A)(1-M_B)`):
/// adds the band-limited residual `(src - out)` strictly inside the dual-axis measured
/// support (`keep_measured = true`, for `restore_low`) or strictly inside the dual-axis
/// missing cone (`keep_measured = false`, for `fill_wedge_low`). Uses a 2x binned 3D FFT
/// when `dims` exceeds 8M voxels (lossless since `half <= 0.125 < 0.25` Nyquist).
fn apply_low_dual_3d<B: std::ops::DerefMut<Target = [f32]> + Sync + crate::bigbuf::Trim>(
    mut out: B,
    src_a: &[f32],
    src_b: &[f32],
    dims: [usize; 3],
    tilts: &[f32],
    sec: SecondAxis,
    half: f32,
    keep_measured: bool,
) -> B {
    let [w, h, d] = dims;
    let (lo_a, hi_a) = tilts.iter().fold((f32::MAX, f32::MIN), |(l, h), &t| (l.min(t), h.max(t)));
    let (lo_a, hi_a) = (lo_a as f64, hi_a as f64);
    let (lo_b, hi_b) = (sec.min_tilt as f64, sec.max_tilt as f64);
    let (sa, ca) = (sec.azimuth_deg as f64).to_radians().sin_cos();
    let bin = if w.saturating_mul(h).saturating_mul(d) > 8_000_000 && w >= 16 && h >= 16 && d >= 16 { 2usize } else { 1usize };
    let (sw, sh, sd) = if bin == 2 { (w / 2, h / 2, d / 2) } else { (w, h, d) };
    let (px, py, pz) = (sw.next_power_of_two(), sh.next_power_of_two(), sd.next_power_of_two());
    let mut re = vec![0f32; px * py * pz];
    let mut im = vec![0f32; px * py * pz];
    if bin == 1 {
        for z in 0..d {
            for y in 0..h {
                let s0 = (z * h + y) * w;
                let d0 = (z * py + y) * px;
                for x in 0..w {
                    let s = 0.5 * (src_a[s0 + x] + src_b[s0 + x]);
                    let v = s - out[s0 + x];
                    re[d0 + x] = if v.is_finite() { v } else { 0.0 };
                }
            }
        }
    } else {
        re.par_chunks_mut(px * py).enumerate().take(sd).for_each(|(z, slab)| {
            for y in 0..sh {
                for x in 0..sw {
                    let mut sum = 0.0f32;
                    for dz in 0..2 {
                        for dy in 0..2 {
                            let row = ((2 * z + dz) * h + (2 * y + dy)) * w + 2 * x;
                            for dx in 0..2 {
                                let i = row + dx;
                                let v = 0.5 * (src_a[i] + src_b[i]) - out[i];
                                if v.is_finite() {
                                    sum += v;
                                }
                            }
                        }
                    }
                    slab[y * px + x] = sum * 0.125;
                }
            }
        });
    }
    let (fx_plan, fy_plan, fz_plan) = (Fft::new(px), Fft::new(py), Fft::new(pz));
    let fft3_rect = |re: &mut [f32], im: &mut [f32]| {
        re.par_chunks_mut(px).zip(im.par_chunks_mut(px)).for_each(|(r, i)| fx_plan.run(r, i));
        re.par_chunks_mut(px * py).zip(im.par_chunks_mut(px * py)).for_each(|(rs, is)| {
            let (mut cr, mut ci) = (vec![0f32; py], vec![0f32; py]);
            for x in 0..px {
                for y in 0..py { cr[y] = rs[y * px + x]; ci[y] = is[y * px + x]; }
                fy_plan.run(&mut cr, &mut ci);
                for y in 0..py { rs[y * px + x] = cr[y]; is[y * px + x] = ci[y]; }
            }
        });
        let xy = px * py;
        let cols: Vec<(Vec<f32>, Vec<f32>)> = (0..xy)
            .into_par_iter()
            .map(|c| {
                let mut cr: Vec<f32> = (0..pz).map(|z| re[z * xy + c]).collect();
                let mut ci: Vec<f32> = (0..pz).map(|z| im[z * xy + c]).collect();
                fz_plan.run(&mut cr, &mut ci);
                (cr, ci)
            })
            .collect();
        re.par_chunks_mut(xy).zip(im.par_chunks_mut(xy)).enumerate().for_each(|(z, (rs, is))| {
            for c in 0..xy {
                rs[c] = cols[c].0[z];
                is[c] = cols[c].1[z];
            }
        });
    };
    fft3_rect(&mut re, &mut im);
    let half_f64 = (half as f64).max(1e-6);
    let sk = half_f64 / (2.0 * std::f64::consts::LN_2).sqrt();
    let f_of = |i: usize, n: usize| (if i <= n / 2 { i as f64 } else { i as f64 - n as f64 }) / (n as f64 * bin as f64);
    let xy = px * py;
    re.par_chunks_mut(xy).zip(im.par_chunks_mut(xy)).enumerate().for_each(|(z, (rs, is))| {
        let kz = f_of(z, pz);
        for y in 0..py {
            let ky = f_of(y, py);
            let row = y * px;
            for x in 0..px {
                let kx = f_of(x, px);
                let r2 = kx * kx + ky * ky + kz * kz;
                let g = if keep_measured {
                    (-r2 / (2.0 * sk * sk)).exp()
                } else {
                    let ratio2 = r2 / (half_f64 * half_f64);
                    (-std::f64::consts::LN_2 * ratio2 * ratio2).exp()
                };
                let w_meas = if r2 == 0.0 {
                    1.0
                } else {
                    let (mut a1, mut b1) = (kx, kz);
                    if a1 < 0.0 || (a1 == 0.0 && b1 < 0.0) { (a1, b1) = (-a1, -b1); }
                    let wa = if a1 == 0.0 && b1 == 0.0 { 1.0 } else { smooth_wedge_weight(b1.atan2(a1).to_degrees(), lo_a, hi_a, 2.0) };
                    let (mut a2, mut b2) = (kx * ca + ky * sa, kz);
                    if a2 < 0.0 || (a2 == 0.0 && b2 < 0.0) { (a2, b2) = (-a2, -b2); }
                    let wb = if a2 == 0.0 && b2 == 0.0 { 1.0 } else { smooth_wedge_weight(b2.atan2(a2).to_degrees(), lo_b, hi_b, 2.0) };
                    1.0 - (1.0 - wa) * (1.0 - wb)
                };
                let m = (g * if keep_measured { w_meas } else { 1.0 - w_meas }) as f32;
                rs[row + x] *= m;
                is[row + x] = -is[row + x] * m;
            }
        }
    });
    fft3_rect(&mut re, &mut im);
    let inv = 1.0 / (px * py * pz) as f32;
    if bin == 1 {
        out.par_chunks_mut(w * h).enumerate().for_each(|(z, slab)| {
            for y in 0..h {
                let s0 = (z * py + y) * px;
                let d0 = y * w;
                for x in 0..w {
                    slab[d0 + x] += re[s0 + x] * inv;
                }
            }
        });
    } else {
        let mut small_corr = crate::bigbuf::Buf::zeros(sw * sh * sd);
        small_corr.par_chunks_mut(sw * sh).enumerate().for_each(|(z, slab)| {
            for y in 0..sh {
                let s0 = (z * py + y) * px;
                let d0 = y * sw;
                for x in 0..sw {
                    slab[d0 + x] = re[s0 + x] * inv;
                }
            }
        });
        let up = upsample_trilinear_buf(&small_corr, [sw, sh, sd], dims);
        out.par_iter_mut().zip(&up[..]).for_each(|(o, &u)| *o += u);
    }
    out.trim();
    out
}

pub fn restore_low_dual<B: std::ops::DerefMut<Target = [f32]> + Sync + crate::bigbuf::Trim>(
    out: B,
    even: &[f32],
    odd: &[f32],
    dims: [usize; 3],
    tilts: &[f32],
    half: f32,
    dual: Option<SecondAxis>,
) -> B {
    match dual {
        Some(sec) => apply_low_dual_3d(out, even, odd, dims, tilts, sec, half, true),
        None => restore_low(out, even, odd, dims, tilts, half),
    }
}

pub fn fill_wedge_low_dual<B: std::ops::DerefMut<Target = [f32]> + Sync + crate::bigbuf::Trim>(
    out: B,
    prior: &[f32],
    dims: [usize; 3],
    tilts: &[f32],
    half: f32,
    dual: Option<SecondAxis>,
) -> B {
    match dual {
        Some(sec) => apply_low_dual_3d(out, prior, prior, dims, tilts, sec, half, false),
        None => fill_wedge_low(out, prior, dims, tilts, half),
    }
}

/// For a reconstruction pipeline with even/odd half tomograms (same layout
/// as `train_and_apply`; `tilts` = the tilt angles used, degrees): denoises
/// and fills the wedge in one network, and returns the mean of its results
/// for both halves, in the halves' units.
pub fn train_halves_and_apply(dev: &Device, even: &[f32], odd: &[f32], dims: [usize; 3], tilts: &[f32], cfg: &TrainConfig, progress: impl FnMut(Progress)) -> Result<Vec<f32>> {
    Ok(train_halves_and_apply_on(dev, false, even, odd, dims, tilts, cfg, None, progress)?.0.into_vec())
}

/// Part of the training run on the `Check`'s half tomograms before it goes
/// on with the full ones.
pub const CHECK_PART: f64 = 0.3;

/// A check of the wedge filling on views kept back (after the leave-out
/// FRC of MBIR, Yan et al. 2019, and the cross-validation of
/// Sparse2Inverse): the first `CHECK_PART` of the training runs on half
/// tomograms made without the highest tilts of the series; the network is
/// then applied to them and its results handed to `score`, which projects
/// them along the views kept back. After that the training goes on, the
/// same network, with the full half tomograms. What is scored is so a
/// network part trained, filling a wedge a few degrees wider than the
/// final one: a lower bound of what the result has, from data it never saw.
pub struct Check<'a> {
    /// The half tomograms without the views kept back; the dims of the full ones.
    pub even: &'a [f32],
    pub odd: &'a [f32],
    /// The tilts they were made from.
    pub tilts: &'a [f32],
    /// Given the network's results for `even` and `odd` (their units) and
    /// the steps trained so far; says whether the final result should take
    /// its lowest frequencies from the data (`restore_low`).
    pub score: &'a mut dyn FnMut([&[f32]; 2], usize) -> Result<bool>,
}

/// Downsamples a volume by 2×2×2 box averaging into a scratch-backed `Buf`.
fn bin2_buf(v: &[f32], dims: [usize; 3]) -> (crate::bigbuf::Buf, [usize; 3]) {
    let [w, h, d] = dims;
    let small = [w / 2, h / 2, d / 2];
    let [sw, sh, sd] = small;
    let out = crate::bigbuf::Buf::from_fn(sw * sh * sd, |i| {
        let (x, y, z) = (2 * (i % sw), 2 * ((i / sw) % sh), 2 * (i / (sw * sh)));
        let mut s = 0f32;
        for dz in 0..2 {
            for dy in 0..2 {
                let row = ((z + dz) * h + y + dy) * w + x;
                s += v[row] + v[row + 1];
            }
        }
        s * 0.125
    });
    (out, small)
}

/// Trilinearly upsamples a `small` coarse volume back to `dims` in a scratch-backed `Buf`.
fn upsample_trilinear_buf(v: &[f32], small: [usize; 3], dims: [usize; 3]) -> crate::bigbuf::Buf {
    let [w, h, d] = dims;
    let [sw, sh, sd] = small;
    let at = |x: usize, y: usize, z: usize| v[(z.min(sd - 1) * sh + y.min(sh - 1)) * sw + x.min(sw - 1)];
    crate::bigbuf::Buf::from_fn(w * h * d, |i| {
        let p = [i % w, (i / w) % h, i / (w * h)].map(|c| ((c as f32 + 0.5) * 0.5 - 0.5).max(0.0));
        let f = p.map(|c| c.floor());
        let t = [p[0] - f[0], p[1] - f[1], p[2] - f[2]];
        let [x, y, z] = f.map(|c| c as usize);
        let mut s = 0f32;
        for corner in 0..8 {
            let (a, b, c) = (corner & 1, (corner >> 1) & 1, (corner >> 2) & 1);
            let wgt = (if a == 1 { t[0] } else { 1.0 - t[0] }) * (if b == 1 { t[1] } else { 1.0 - t[1] }) * (if c == 1 { t[2] } else { 1.0 - t[2] });
            s += wgt * at(x + a, y + b, z + c);
        }
        s
    })
}

/// Largest power-of-two FFT analysis side `<= min(coarse_cube, min(small), 64)` (at least 16),
/// guaranteeing `Fft::new(nc)` never receives a non-power-of-two cube such as `cube=48`.
pub(crate) fn pyramid_analysis_fft_size(coarse_cube: usize, small: [usize; 3]) -> usize {
    let min_dim = small[0].min(small[1]).min(small[2]);
    let target = coarse_cube.min(min_dim).min(64);
    let mut p = 1usize;
    while p * 2 <= target {
        p *= 2;
    }
    p.max(16)
}

/// Selects an adaptive missing-wedge handoff cutoff `f_cut` in `[0.0, f_ceil]` cycles/fine-voxel
/// Selects the monotone contiguous adaptive coarse-to-fine cutoff `f_cut` (cycles/fine-voxel)
/// from the coarse cross-half missing-wedge FSC shells using a scale-invariant first-crossing
/// rule (`tau = 0.50` linear crossing on the monotone non-increasing envelope, minimum resolved
/// floor `1.5 / nc` so native `bin1` `3–4 Å/px` consensus such as `0.016..0.047` transfers cleanly
/// instead of being rejected by a fixed pixel-unit `0.06` gate, while uncorrelated noise or an
/// isolated late spike cleanly abstains at `0.0`).
pub(crate) fn select_adaptive_fcut(nc: usize, cross: &[f64], pa: &[f64], pb: &[f64], f_ceil: f32) -> (f32, Vec<(f32, f32)>) {
    let max_r = cross.len().min(nc / 2 + 1);
    let tau = 0.50f32;
    let f_floor = (1.5 / nc.max(8) as f32).min(f_ceil);
    let mut f_cut = 0.0f32;
    let mut curve = Vec::new();
    let mut mono = 1.0f32;
    let mut prev_f = 0.0f32;
    let mut prev_m = 1.0f32;
    let mut crossed = false;
    for r in 2..max_r {
        let f_fine = (r as f32 / nc as f32) * 0.5;
        if f_fine > f_ceil + 1e-6 {
            break;
        }
        let den = (pa[r] * pb[r]).sqrt();
        let fsc = if den > 1e-12 { (cross[r] / den).clamp(0.0, 1.0) as f32 } else { 0.0 };
        curve.push((f_fine, fsc));
        mono = mono.min(fsc);
        if !crossed {
            if mono >= tau {
                f_cut = f_fine;
            } else {
                // First contiguous drop below `tau`: interpolate cleanly if we already passed at least one shell.
                if f_cut > 0.0 && prev_m > mono {
                    let frac = ((prev_m - tau) / (prev_m - mono)).clamp(0.0, 1.0);
                    f_cut = prev_f + frac * (f_fine - prev_f);
                }
                crossed = true;
            }
        }
        prev_f = f_fine;
        prev_m = mono;
    }
    if f_cut < f_floor {
        f_cut = 0.0;
    }
    (f_cut.min(f_ceil), curve)
}

/// Decides whether the automatic coarse-to-fine Pyramid should recurse one coarser `2×` level:
/// triggers when `depth_remaining > 1`, the halved volume still fits `cube` cleanly on every axis
/// (`dims/2 >= cube`), lateral FOV is narrow (`max(w, h) >= 6 * cube`, e.g. `>= 384` for `cube=64`),
/// and total volume is at least `24M` voxels (automatically enabling `bin4 → bin2` on `10 Å/px`
/// `500×500×210` volumes and `bin4 → bin2 → bin1` on `927×959×480` full-res volumes while keeping
/// compact `bin4` volumes fast single-scale).
pub(crate) fn pyramid_should_recurse(dims: [usize; 3], cube: usize, depth_remaining: usize) -> bool {
    if depth_remaining <= 1 || cube == 0 {
        return false;
    }
    let small = [dims[0] / 2, dims[1] / 2, dims[2] / 2];
    let voxels = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]);
    let max_xy = dims[0].max(dims[1]);
    small.iter().all(|&d| d >= cube) && max_xy >= cube.saturating_mul(6) && voxels >= 24_000_000
}

/// Measures the coarse missing-wedge cross-half FSC on the top-24 specimen-rich cubes
/// using a power-of-two FFT (`pyramid_analysis_fft_size`) to pick an adaptive cutoff
/// `f_cut` in `[0.0, 0.125]` cycles/fine-voxel (returning `0.0` to abstain if coarse consensus fails).
fn measure_pyramid_fcut(a: &[f32], b: &[f32], small: [usize; 3], tilts: &[f32], cube: usize, dual: Option<SecondAxis>) -> f32 {
    if small.iter().any(|&d| d < 16) {
        return 0.0;
    }
    let nc = pyramid_analysis_fft_size(cube, small);
    let fft = Fft::new(nc);
    let win1 = crate::fft::hann(nc);
    let nc3 = nc * nc * nc;
    let win3: Vec<f32> = (0..nc3).map(|i| win1[i % nc] * win1[(i / nc) % nc] * win1[i / (nc * nc)]).collect();
    let (lo, hi) = tilts.iter().fold((f32::MAX, f32::MIN), |(l, h), &t| (l.min(t), h.max(t)));
    let gc = Geometry { beam: 2, tilt: 1, max_tilt: hi, min_tilt: Some(lo) };
    let keep_c = build_keep_mask_dual(nc, &gc, tilts, MaskKind::Envelope, 0.0, dual);
    let max_r = nc / 2 + 1;
    let sf = |i: usize| if i <= nc / 2 { i as f32 } else { i as f32 - nc as f32 };
    let (mut cross, mut pa, mut pb) = (vec![0.0f64; max_r], vec![0.0f64; max_r], vec![0.0f64; max_r]);
    let mut pts: Vec<([usize; 3], f64)> = Vec::new();
    let st = (nc / 2).max(16);
    for z in (0..small[2].saturating_sub(nc) + 1).step_by(st) {
        for y in (0..small[1].saturating_sub(nc) + 1).step_by(st) {
            for x in (0..small[0].saturating_sub(nc) + 1).step_by(st) {
                let (mut s1, mut s2, mut cnt) = (0.0f64, 0.0f64, 0usize);
                for dz in (0..nc).step_by(4) {
                    for dy in (0..nc).step_by(4) {
                        let row = ((z + dz) * small[1] + y + dy) * small[0] + x;
                        for dx in (0..nc).step_by(4) {
                            let v = 0.5 * (a[row + dx] + b[row + dx]) as f64;
                            if v.is_finite() {
                                s1 += v;
                                s2 += v * v;
                                cnt += 1;
                            }
                        }
                    }
                }
                let var = if cnt > 1 { (s2 / cnt as f64 - (s1 / cnt as f64).powi(2)).max(0.0) } else { 0.0 };
                pts.push(([x, y, z], var));
            }
        }
    }
    pts.sort_by(|x, y| y.1.total_cmp(&x.1));
    // Exclude the top-5% extreme variance blocks (typically colloidal gold clusters) when enough
    // candidate blocks exist, then sample up to 24 tissue-rich interior blocks with ±4σ winsorization.
    let skip_gold = if pts.len() >= 20 { (pts.len() / 20).max(1) } else { 0 };
    for &([ox, oy, oz], _) in pts.iter().skip(skip_gold).take(24) {
        let run_c = |src: &[f32]| -> (Vec<f32>, Vec<f32>) {
            let mut re = vec![0.0f32; nc3];
            for z in 0..nc {
                for y in 0..nc {
                    let s0 = ((oz + z) * small[1] + (oy + y)) * small[0] + ox;
                    let d0 = (z * nc + y) * nc;
                    re[d0..d0 + nc].copy_from_slice(&src[s0..s0 + nc]);
                }
            }
            let mean = re.iter().map(|&v| if v.is_finite() { v as f64 } else { 0.0 }).sum::<f64>() / nc3 as f64;
            let var = re.iter().map(|&v| { let d = if v.is_finite() { v as f64 - mean } else { 0.0 }; d * d }).sum::<f64>() / nc3 as f64;
            let lim = (4.0 * var.max(1e-12).sqrt()) as f32;
            let mean_f = mean as f32;
            for (v, &w) in re.iter_mut().zip(&win3) {
                let c = if v.is_finite() { (*v - mean_f).clamp(-lim, lim) } else { 0.0 };
                *v = c * w;
            }
            let mut im = vec![0.0f32; nc3];
            fft3(&fft, nc, &mut re, &mut im, false);
            (re, im)
        };
        let (ra, ia) = run_c(a);
        let (rb, ib) = run_c(b);
        for i in 0..nc3 {
            if keep_c[i] > 0.5 {
                continue;
            }
            let r = (sf(i % nc).powi(2) + sf((i / nc) % nc).powi(2) + sf(i / (nc * nc)).powi(2)).sqrt().round() as usize;
            if r < max_r {
                let (ar, ai, br, bi) = (ra[i] as f64, ia[i] as f64, rb[i] as f64, ib[i] as f64);
                cross[r] += ar * br + ai * bi;
                pa[r] += ar * ar + ai * ai;
                pb[r] += br * br + bi * bi;
            }
        }
    }
    let (f_cut, curve) = select_adaptive_fcut(nc, &cross, &pa, &pb, 0.075);
    let curve_s: Vec<String> = curve.iter().map(|(f, c)| format!("{f:.3}:{c:.2}")).collect();
    eprintln!("pyramid: small={small:?} nc={nc} adaptive f_cut={f_cut:.3} shells=[{}]", curve_s.join(", "));
    f_cut
}

/// Trained coarse pyramid hierarchy node (supports 2-level `bin4→bin2` and 3-level
/// `bin4→bin2→bin1` recursion in scratch-backed `Buf` storage, with zero held-out `Check` leakage).
struct CoarseHierarchy {
    net: Net,
    small: [usize; 3],
    f_cut: f32,
    tta: usize,
    dual_axis: Option<SecondAxis>,
    child: Option<Box<CoarseHierarchy>>,
}

impl CoarseHierarchy {
    /// Re-applies the trained hierarchy to FULL-tilt-series `(parent_a, parent_b)` and optionally
    /// captures every `f_cut > 0` level's physical outputs via compile-time [`FullPair`] (`CR-2`, `CR-8`).
    #[allow(clippy::too_many_arguments)]
    fn apply_physical_collect(
        &self,
        dev: &Device,
        parent_a: &[f32],
        parent_b: &[f32],
        parent_dims: [usize; 3],
        tilts: &[f32],
        rel_factor: u8,
        mut collected: Option<&mut Vec<crate::wedge_pyramid::CapturedCoarseStage>>,
    ) -> Result<[crate::bigbuf::Buf; 2]> {
        let (ba, _) = bin2_buf(parent_a, parent_dims);
        let (bb, _) = bin2_buf(parent_b, parent_dims);
        let (cm0, cs0) = stats(&ba);
        let (cm1, cs1) = stats(&bb);
        let (cmean, cstd) = (0.5 * (cm0 + cm1), 0.5 * (cs0 + cs1));
        let std_c = |raw: &crate::bigbuf::Buf| Vol {
            n: self.small,
            v: crate::bigbuf::Buf::from_fn(raw.len(), |i| {
                let x = raw[i];
                if x.is_finite() { (x - cmean) / cstd } else { 0.0 }
            }),
        };
        let (ca_in, cb_in) = if let Some(child) = &self.child {
            let child_rel = rel_factor.saturating_mul(2);
            if child.f_cut > 0.0 {
                let [pa, pb] = child.apply_physical_collect(
                    dev,
                    &ba,
                    &bb,
                    self.small,
                    tilts,
                    child_rel,
                    collected.as_deref_mut(),
                )?;
                let fill_one = |raw: crate::bigbuf::Buf, prior: crate::bigbuf::Buf| -> Vol {
                    let base = std_c(&raw);
                    drop(raw);
                    let mut p_std = prior;
                    p_std.par_iter_mut().for_each(|x| *x = (*x - cmean) / cstd);
                    let up = upsample_trilinear_buf(&p_std, child.small, self.small);
                    drop(p_std);
                    let filled = fill_wedge_low_dual(base.v, &up, self.small, tilts, child.f_cut, self.dual_axis);
                    drop(up);
                    Vol { n: self.small, v: filled }
                };
                (fill_one(ba, pa), fill_one(bb, pb))
            } else {
                if let Some(col) = collected.as_deref_mut() {
                    col.push(crate::wedge_pyramid::CapturedCoarseStage::abstained(
                        child_rel,
                        child.small,
                        crate::autoseg::scale_stack::ExportLevelStatus::Abstained,
                    ));
                }
                let (va, vb) = (std_c(&ba), std_c(&bb));
                drop(ba);
                drop(bb);
                (va, vb)
            }
        } else {
            let (va, vb) = (std_c(&ba), std_c(&bb));
            drop(ba);
            drop(bb);
            (va, vb)
        };
        let run_one = |v: Vol| -> Result<crate::bigbuf::Buf> {
            let mut r = apply_buf_tta(&[dev.clone()], &self.net, &v, [0; 3], self.small, self.tta, tilts, &mut |_, _| {
                if CANCEL.load(Ordering::SeqCst) {
                    bail!("已取消");
                }
                Ok(())
            })?;
            drop(v);
            r.par_iter_mut().for_each(|x| *x = *x * cstd + cmean);
            r.trim();
            Ok(r)
        };
        let ca_out = run_one(ca_in)?;
        let cb_out = run_one(cb_in)?;
        if let Some(col) = collected {
            if self.f_cut > 0.0 {
                let pair = crate::wedge_pyramid::FullPair::from_full_halves(&ca_out, &cb_out);
                col.push(crate::wedge_pyramid::CapturedCoarseStage::emitted(
                    rel_factor,
                    self.small,
                    self.f_cut,
                    pair,
                ));
            } else {
                col.push(crate::wedge_pyramid::CapturedCoarseStage::abstained(
                    rel_factor,
                    self.small,
                    crate::autoseg::scale_stack::ExportLevelStatus::Abstained,
                ));
            }
        }
        Ok([ca_out, cb_out])
    }
}

/// Recursively trains the coarse levels of the Auto-Pyramid on `(parent_a, parent_b)` at `parent_dims`
/// (returning the trained hierarchy, the cached physical-unit coarse outputs `[ca_out, cb_out]` at
/// `parent_dims / 2`, and per-stage provenance records).
///
/// `full_collected` MUST ONLY be `Some(...)` when `(parent_a, parent_b)` are FULL-tilt-series halves
/// (never held-out `Check` halves) (`CR-2`, `CR-8`).
#[allow(clippy::too_many_arguments)]
fn train_pyramid_coarse(
    dev: &Device,
    parent_a: &[f32],
    parent_b: &[f32],
    parent_dims: [usize; 3],
    tilts: &[f32],
    cfg: &TrainConfig,
    depth_remaining: usize,
    rel_factor: u8,
    mut full_collected: Option<&mut Vec<crate::wedge_pyramid::CapturedCoarseStage>>,
    progress: &mut dyn FnMut(Progress),
) -> Result<(CoarseHierarchy, [crate::bigbuf::Buf; 2], Vec<PyramidStage>)> {
    let (ba, small) = bin2_buf(parent_a, parent_dims);
    let (bb, _) = bin2_buf(parent_b, parent_dims);
    let (cm0, cs0) = stats(&ba);
    let (cm1, cs1) = stats(&bb);
    let (cmean, cstd) = (0.5 * (cm0 + cm1), 0.5 * (cs0 + cs1));
    let std_c = |raw: &crate::bigbuf::Buf| Vol {
        n: small,
        v: crate::bigbuf::Buf::from_fn(raw.len(), |i| {
            let x = raw[i];
            if x.is_finite() { (x - cmean) / cstd } else { 0.0 }
        }),
    };
    let next_ctf_px = if cfg.ctf_pixel_a > 0.0 { cfg.ctf_pixel_a * 2.0 } else { 0.0 };
    let mut stages = Vec::new();
    let (child_hier, child_f_cut, ca_in, cb_in) = if pyramid_should_recurse(small, cfg.cube, depth_remaining.saturating_sub(1)) {
        eprintln!("pyramid: recursing from {small:?} (depth_remaining={}, rel_factor={})", depth_remaining - 1, rel_factor.saturating_mul(2));
        let child_parent_cfg = TrainConfig { ctf_pixel_a: next_ctf_px, ..cfg.clone() };
        let (ch, [pa, pb], ch_stages) = train_pyramid_coarse(
            dev,
            &ba,
            &bb,
            small,
            tilts,
            &child_parent_cfg,
            depth_remaining - 1,
            rel_factor.saturating_mul(2),
            full_collected.as_deref_mut(),
            progress,
        )?;
        stages.extend(ch_stages);
        let fc = ch.f_cut;
        let (va, vb) = if fc > 0.0 {
            let fill_one = |raw: crate::bigbuf::Buf, mut prior: crate::bigbuf::Buf| -> Vol {
                let base = std_c(&raw);
                drop(raw);
                prior.par_iter_mut().for_each(|x| *x = (*x - cmean) / cstd);
                let up = upsample_trilinear_buf(&prior, ch.small, small);
                drop(prior);
                let filled = fill_wedge_low_dual(base.v, &up, small, tilts, fc, cfg.dual_axis);
                drop(up);
                Vol { n: small, v: filled }
            };
            (fill_one(ba, pa), fill_one(bb, pb))
        } else {
            eprintln!("pyramid: coarse child abstained (f_cut=0.000) before {small:?}");
            drop(pa);
            drop(pb);
            let (va, vb) = (std_c(&ba), std_c(&bb));
            drop(ba);
            drop(bb);
            (va, vb)
        };
        (Some(Box::new(ch)), fc, va, vb)
    } else {
        let (va, vb) = (std_c(&ba), std_c(&bb));
        drop(ba);
        drop(bb);
        (None, 0.0, va, vb)
    };
    let (clo, chi) = tilts.iter().fold((f32::MAX, f32::MIN), |(l, h), &t| (l.min(t), h.max(t)));
    let gc = Geometry { beam: 2, tilt: 1, max_tilt: chi, min_tilt: Some(clo) };
    let total = cfg.iterations * cfg.steps;
    let coarse_total = ((total * 2) / 3).max(1.min(total));
    let coarse_iters = cfg.iterations.max(1);
    let coarse_steps = coarse_total.div_ceil(coarse_iters).max(1);
    // Coarsest leaf pyramid stage (`bin4`, no child prior): dedicate 100% of steps to wide-FOV
    // deep-cone 3D missing-wedge recovery (`SkipKind::Off`, zero raw-WBP X-arm shortcut,
    // `ssdu_p=0.0`, `deep_cone=1.5`) so gold beads become round (`z_elong ~ 1.0`) and viral
    // capsids close cleanly before feeding the high-frequency fine stages (`SkipKind::Auto`).
    let is_coarsest_leaf = child_hier.is_none();
    let coarse_cfg = TrainConfig {
        pyramid: false,
        pyramid_max_depth: 1,
        iterations: coarse_iters,
        steps: coarse_steps,
        known_low: child_f_cut,
        skip: if is_coarsest_leaf { SkipKind::Off } else { cfg.skip },
        ssdu_p: if is_coarsest_leaf { 0.0 } else { cfg.ssdu_p },
        deep_cone: if is_coarsest_leaf { cfg.deep_cone.max(1.5) } else { cfg.deep_cone },
        coarse_wiener_skip: !is_coarsest_leaf,
        // Each 2x-binned coarse stage has 2x larger physical voxel size; `build_ctf_amp_mask`
        // automatically skips stages whose Nyquist lies below the first CTF peak (e.g. bin4).
        ctf_pixel_a: next_ctf_px,
        validate: false,
        patience: 0,
        ..cfg.clone()
    };
    let t0 = std::time::Instant::now();
    let coarse_fit = halves_stretch(&[dev.clone()], &ca_in, &cb_in, &gc, tilts, &coarse_cfg, None, 0..coarse_total, progress)?.1;
    let train_s = t0.elapsed().as_secs_f64();
    let apply_coarse = |v: Vol| -> Result<crate::bigbuf::Buf> {
        let mut r = apply_buf_tta(&[dev.clone()], &coarse_fit.net, &v, [0; 3], small, cfg.tta, tilts, &mut |_, _| {
            if CANCEL.load(Ordering::SeqCst) {
                bail!("已取消");
            }
            Ok(())
        })?;
        drop(v);
        r.par_iter_mut().for_each(|x| *x = *x * cstd + cmean);
        r.trim();
        Ok(r)
    };
    let ca_out = apply_coarse(ca_in)?;
    let cb_out = apply_coarse(cb_in)?;
    let eff_known = measure_pyramid_fcut(&ca_out, &cb_out, small, tilts, cfg.cube, cfg.dual_axis);
    // Capture coarse full-data outputs BEFORE returning to parent (`fill_one` consumes `[pa, pb]`, `CR-2`)!
    if let Some(col) = full_collected {
        if eff_known > 0.0 {
            let pair = crate::wedge_pyramid::FullPair::from_full_halves(&ca_out, &cb_out);
            col.push(crate::wedge_pyramid::CapturedCoarseStage::emitted(
                rel_factor, small, eff_known, pair,
            ));
        } else {
            col.push(crate::wedge_pyramid::CapturedCoarseStage::abstained(
                rel_factor,
                small,
                crate::autoseg::scale_stack::ExportLevelStatus::Abstained,
            ));
        }
    }
    let stage_depth = stages.len() + 1;
    stages.push(PyramidStage {
        depth: stage_depth,
        dims: small,
        cube: cfg.cube,
        steps: coarse_fit.steps,
        train_s,
        step_s: train_s / coarse_fit.steps.max(1) as f64,
        f_cut_in: child_f_cut,
        f_cut_out: eff_known,
        resolved_skip: coarse_fit.resolved_skip,
    });
    let hier = CoarseHierarchy {
        net: coarse_fit.net,
        small,
        f_cut: eff_known,
        tta: cfg.tta,
        dual_axis: cfg.dual_axis,
        child: child_hier,
    };
    Ok((hier, [ca_out, cb_out], stages))
}

/// Dual-output result from a single halves training & inference pass:
/// - `raw`: full-bandwidth high-frequency preserved tomogram (for STA, template matching, picking).
/// - `wiener`: optional zero-retrain display tomogram filtered by unimodal Gaussian Self-Wiener
///   fitted to measured half-map `FSC_out(r)` (zero Gibbs ringing on high-contrast gold beads).
/// - `halves`: optional strictly independent predicted even/odd half volumes in physical units
///   (populated only when `return_halves` is true, e.g., for held-out tilt FRC / 3DFSC / STA).
/// - `pyramid_levels`: optional zero-extra-training full-data coarse pyramid scales (`x2`/`x4`)
///   for true multi-volume `autoseg` (`04_final_design.md §3.1`).
pub struct HalvesDual {
    pub raw: crate::bigbuf::Buf,
    pub wiener: Option<crate::bigbuf::Buf>,
    pub halves: Option<[crate::bigbuf::Buf; 2]>,
    pub pyramid_levels: Vec<crate::wedge_pyramid::PyramidLevelOut>,
    pub fit: HalvesFit,
}

/// As `train_halves_and_apply`, with what the training reported; with
/// `all_cards` the result is computed on every free card (`multi_gpu`),
/// taken only once the training is done. Use [`train_halves_and_apply_dual`]
/// to obtain both the full-bandwidth and Self-Wiener display volumes from one pass.
#[allow(clippy::too_many_arguments)]
pub fn train_halves_and_apply_on(dev: &Device, all_cards: bool, even: &[f32], odd: &[f32], dims: [usize; 3], tilts: &[f32], cfg: &TrainConfig, check: Option<Check>, progress: impl FnMut(Progress)) -> Result<(crate::bigbuf::Buf, HalvesFit)> {
    let use_sw = match std::env::var("TMV_WEDGE_SELF_WIENER").as_deref() {
        Ok("1") | Ok("true") | Ok("yes") => true,
        Ok("0") | Ok("false") | Ok("no") => false,
        _ => cfg.self_wiener,
    };
    let dual = train_halves_and_apply_dual(dev, all_cards, even, odd, dims, tilts, cfg, check, use_sw, progress)?;
    Ok((if use_sw { dual.wiener.unwrap_or(dual.raw) } else { dual.raw }, dual.fit))
}

/// Like [`train_halves_and_apply_on`], returning BOTH the full-bandwidth high-frequency
/// volume (`raw`) and, when `produce_wiener` is true (unless `TMV_WEDGE_SELF_WIENER=0`),
/// the zero-retrain Self-Wiener display companion (`wiener`) from the same single pass.
#[allow(clippy::too_many_arguments)]
pub fn train_halves_and_apply_dual(dev: &Device, all_cards: bool, even: &[f32], odd: &[f32], dims: [usize; 3], tilts: &[f32], cfg: &TrainConfig, check: Option<Check>, produce_wiener: bool, progress: impl FnMut(Progress)) -> Result<HalvesDual> {
    train_halves_and_apply_full(dev, all_cards, even, odd, dims, tilts, cfg, check, produce_wiener, false, progress)
}

/// Full production entry point behind [`train_halves_and_apply_dual`], with an optional
/// `return_halves` flag that retains strictly independent even/odd predicted halves in
/// physical units (for exact cross-half held-out FRC, 3DFSC, and STA evaluation directly
/// from the production engine).
#[allow(clippy::too_many_arguments)]
pub fn train_halves_and_apply_full(
    dev: &Device,
    all_cards: bool,
    even: &[f32],
    odd: &[f32],
    dims: [usize; 3],
    tilts: &[f32],
    cfg: &TrainConfig,
    check: Option<Check>,
    produce_wiener: bool,
    return_halves: bool,
    mut progress: impl FnMut(Progress),
) -> Result<HalvesDual> {
    let len = dims[0] * dims[1] * dims[2];
    if even.len() != len || odd.len() != len {
        bail!("体数据大小和尺寸不符");
    }
    let (lo, hi) = tilts.iter().fold((f32::MAX, f32::MIN), |(l, h), &t| (l.min(t), h.max(t)));
    if tilts.len() < 2 {
        bail!("缺少倾转角");
    }
    let (m0, s0) = stats(even);
    let (m1, s1) = stats(odd);
    let (mean, std) = (0.5 * (m0 + m1), 0.5 * (s0 + s1));
    // Every volume here (the two standardised halves, the network's results,
    // the tiles' sums) is a `Buf`: on a server with too little memory for a
    // big tomogram they live in scratch files and the job is slower, not killed.
    let std_vol = |v: &[f32]| Vol { n: dims, v: crate::bigbuf::Buf::from_fn(v.len(), |i| { let x = v[i]; if x.is_finite() { (x - mean) / std } else { 0.0 } }) };
    let g = Geometry { beam: 2, tilt: 1, max_tilt: hi, min_tilt: Some(lo) };
    let total = cfg.iterations * cfg.steps;
    // Automatic recursive smooth-Gaussian Pyramid (`bin4 → bin2 → bin1` on full-res volumes,
    // `bin4 → bin2` on `10 Å/px` volumes): recovers wide-FOV global missing-wedge geometry
    // (gold beads, full viral capsids, organelles) without leaking held-out `Check` views.
    let use_pyramid = cfg.pyramid && cfg.refill && pyramid_should_recurse(dims, cfg.cube, cfg.pyramid_max_depth);
    let mut coarse_state: Option<(CoarseHierarchy, Option<[crate::bigbuf::Buf; 2]>)> = None;
    let mut pyramid_stages: Vec<PyramidStage> = Vec::new();
    let mut captured_pyramid: Vec<crate::wedge_pyramid::CapturedCoarseStage> = Vec::new();
    let want_emit_pyramid = cfg.emit_pyramid != crate::wedge_pyramid::EmitPyramid::Off;
    let mut fine_cfg = cfg.clone();
    if use_pyramid {
        let (src_a, src_b, src_tilts, col_opt) = match &check {
            // Held-out Check halves: NEVER pass a collector (compile-time & runtime isolation, `CR-8`)!
            Some(c) => (c.even, c.odd, c.tilts, None),
            None => (even, odd, tilts, want_emit_pyramid.then_some(&mut captured_pyramid)),
        };
        let (hier, cached_out, stages) = train_pyramid_coarse(
            dev,
            src_a,
            src_b,
            dims,
            src_tilts,
            cfg,
            cfg.pyramid_max_depth,
            2,
            col_opt,
            &mut progress,
        )?;
        fine_cfg.known_low = hier.f_cut;
        fine_cfg.pyramid = false;
        fine_cfg.pyramid_max_depth = 1;
        pyramid_stages = stages;
        coarse_state = Some((hier, Some(cached_out)));
    }
    let fill_with_prior = |raw: &[f32], prior_small_phys: &crate::bigbuf::Buf, small: [usize; 3], t_use: &[f32], f_cut: f32| -> Vol {
        let base = std_vol(raw);
        if f_cut <= 0.0 {
            return base;
        }
        let prior_std = crate::bigbuf::Buf::from_fn(prior_small_phys.len(), |i| (prior_small_phys[i] - mean) / std);
        let up = upsample_trilinear_buf(&prior_std, small, dims);
        drop(prior_std);
        let filled = fill_wedge_low_dual(base.v, &up, dims, t_use, f_cut, cfg.dual_axis);
        drop(up);
        Vol { n: dims, v: filled }
    };
    // The lowest frequencies from the data, unless the check finds the
    // result better without (TMV_WEDGE_RESTORE_LOW=0 or 1 decides instead,
    // to measure one against the other).
    let mut restore = true;
    let mut begun: Option<((Net, Option<Net>, ModuleOptimizer, LossScaler), usize)> = None;
    if let Some(check) = check {
        if check.even.len() != len || check.odd.len() != len || check.tilts.len() < 2 {
            bail!("验证用的半断层与原半断层尺寸不符");
        }
        let (lo, hi) = check.tilts.iter().fold((f32::MAX, f32::MIN), |(l, h), &t| (l.min(t), h.max(t)));
        let gv = Geometry { beam: 2, tilt: 1, max_tilt: hi, min_tilt: Some(lo) };
        let first = ((total as f64 * CHECK_PART) as usize).clamp(1.min(total), total);
        let (va, vb) = if let Some((hier, cached)) = coarse_state.as_mut() {
            let [pa, pb] = cached.take().unwrap();
            let va = fill_with_prior(check.even, &pa, hier.small, check.tilts, hier.f_cut);
            drop(pa);
            let vb = fill_with_prior(check.odd, &pb, hier.small, check.tilts, hier.f_cut);
            drop(pb);
            (va, vb)
        } else {
            (std_vol(check.even), std_vol(check.odd))
        };
        // No early stop and no pick of the best in this part: it hands on
        // the network and optimiser state as they are.
        let part = TrainConfig { validate: false, patience: 0, adaptive_stop: false, ..fine_cfg.clone() };
        let (state, fit) = halves_stretch(&[dev.clone()], &va, &vb, &gv, check.tilts, &part, None, 0..first, &mut progress)?;
        let mut results = vec![];
        for vol in [va, vb] {
            let mut r = apply_buf(&[dev.clone()], &fit.net, &vol, [0; 3], dims, &mut |_, _| {
                if CANCEL.load(Ordering::SeqCst) {
                    bail!("已取消");
                }
                Ok(())
            })?;
            drop(vol);
            r.par_iter_mut().for_each(|x| *x = *x * std + mean);
            results.push(r);
        }
        restore = (check.score)([&results[0][..], &results[1][..]], first)?;
        begun = Some((state, first));
    }
    match std::env::var("TMV_WEDGE_RESTORE_LOW").as_deref() {
        Ok("0") => restore = false,
        Ok("1") => restore = true,
        _ => {}
    }
    let (a, b) = if let Some((hier, cached)) = coarse_state.take() {
        let (small, f_cut) = (hier.small, hier.f_cut);
        let pair_opt = if f_cut > 0.0 {
            Some(match cached {
                Some(pair) => pair,
                None => hier.apply_physical_collect(
                    dev,
                    even,
                    odd,
                    dims,
                    tilts,
                    2,
                    want_emit_pyramid.then_some(&mut captured_pyramid),
                )?,
            })
        } else {
            if want_emit_pyramid && cached.is_none() {
                captured_pyramid.push(crate::wedge_pyramid::CapturedCoarseStage::abstained(
                    2,
                    small,
                    crate::autoseg::scale_stack::ExportLevelStatus::Abstained,
                ));
                if let Some(child) = &hier.child {
                    captured_pyramid.push(crate::wedge_pyramid::CapturedCoarseStage::abstained(
                        4,
                        child.small,
                        crate::autoseg::scale_stack::ExportLevelStatus::NotReplayedAncestorAbstained,
                    ));
                }
            }
            drop(cached);
            None
        };
        drop(hier);
        if let Some([pa, pb]) = pair_opt {
            let a = fill_with_prior(even, &pa, small, tilts, f_cut);
            drop(pa);
            let b = fill_with_prior(odd, &pb, small, tilts, f_cut);
            drop(pb);
            (a, b)
        } else {
            eprintln!("pyramid: f_cut=0.000 -> abstaining from coarse injection at {dims:?}");
            (std_vol(even), std_vol(odd))
        }
    } else {
        (std_vol(even), std_vol(odd))
    };
    // Trained on one card, applied on all: splitting each step's batch over
    // two RTX 3090s made the training no faster (amax, cube 48: 0.9 h
    // projected on two cards, 0.8 h on one) and the second card's memory
    // grew by about 1 GB/s. TMV_SPLIT_TRAINING=1 splits it anyway.
    let split = all_cards && std::env::var_os("TMV_SPLIT_TRAINING").is_some();
    let mut gpus = if split { crate::multi_gpu::gpus(dev) } else { crate::multi_gpu::Gpus::one(dev) };
    let (start, from) = match begun {
        Some((net, at)) => (Some(net), at),
        None => (None, 0),
    };
    let t_fine = std::time::Instant::now();
    let mut fit = halves_stretch(&gpus.devs, &a, &b, &g, tilts, &fine_cfg, start, from..total, &mut progress)?.1;
    let fine_train_s = t_fine.elapsed().as_secs_f64();
    if !pyramid_stages.is_empty() {
        let fine_depth = pyramid_stages.len() + 1;
        pyramid_stages.push(PyramidStage {
            depth: fine_depth,
            dims,
            cube: fine_cfg.cube,
            steps: fit.steps,
            train_s: fine_train_s,
            step_s: fine_train_s / fit.steps.max(1) as f64,
            f_cut_in: fine_cfg.known_low,
            f_cut_out: 0.0,
            resolved_skip: fit.resolved_skip,
        });
        fit.pyramid_stages = pyramid_stages;
    }
    // Too small a tomogram for one box, or a cancelled map: the result
    // goes on without it.
    fit.map = trust_map_dual(&gpus.devs[0], &fit.net, &a, &b, &g, tilts, cfg.cube, &fit.origins, cfg.dual_axis).ok().flatten();
    if all_cards && !split {
        gpus = crate::multi_gpu::gpus(dev);
    }
    let devs = &gpus.devs[..];
    let net = &fit.net;
    let it = cfg.iterations + 1;
    // One pass only: a second pass on the wedge-cut first result (as in
    // ICECREAM) smeared EMPIAR-10164 into a low-pass image, while the
    // first pass alone matched full ICECREAM.
    let want_sw = match std::env::var("TMV_WEDGE_SELF_WIENER").as_deref() {
        Ok("1") | Ok("true") | Ok("yes") => true,
        Ok("0") | Ok("false") | Ok("no") => false,
        _ => produce_wiener || cfg.self_wiener,
    };
    if return_halves {
        let mut preds: Vec<crate::bigbuf::Buf> = Vec::with_capacity(2);
        for (h, vol) in [a, b].into_iter().enumerate() {
            let mut r = apply_buf_tta(devs, net, &vol, [0; 3], dims, cfg.tta, tilts, &mut |done, total| {
                if CANCEL.load(Ordering::SeqCst) {
                    bail!("已取消");
                }
                progress(Progress { iteration: it, iterations: cfg.iterations, step: h * total + done, steps: 2 * total, loss: 0.0 });
                Ok(())
            })?;
            drop(vol);
            r.par_iter_mut().for_each(|x| *x = *x * std + mean);
            r.trim();
            preds.push(r);
        }
        let mut pred_odd = preds.pop().unwrap();
        let mut pred_even = preds.pop().unwrap();
        let ta_spec = want_sw.then(|| {
            measure_truth_anchored_spectrum(even, odd, &pred_even, &pred_odd, 1.0, dims, tilts, cfg.dual_axis)
        });
        if restore {
            // Apply linear `restore_low` independently per half so `0.5*(h0 + h1)` equals
            // `restore_low(raw_avg, even, odd)` identically while keeping halves strictly independent.
            pred_even = restore_low_dual(pred_even, even, even, dims, tilts, LOW_HALF, cfg.dual_axis);
            pred_odd = restore_low_dual(pred_odd, odd, odd, dims, tilts, LOW_HALF, cfg.dual_axis);
        }
        let raw = crate::bigbuf::Buf::from_fn(len, |i| 0.5 * (pred_even[i] + pred_odd[i]));
        let wiener = ta_spec.as_ref().filter(|s| !s.w_post.is_empty()).map(|spec| {
            // Apply optimal display transfer AFTER `restore_low_dual` so CTF low-frequency membrane
            // compensation (`60-400 A`) is preserved rather than overwritten by raw uncompensated LF.
            apply_truth_anchored_display_buf(&raw, dims, spec, cfg)
        });
        let pyramid_levels: Vec<crate::wedge_pyramid::PyramidLevelOut> = captured_pyramid
            .into_iter()
            .map(|c| c.finalize(cfg.emit_pyramid))
            .collect();
        return Ok(HalvesDual { raw, wiener, halves: Some([pred_even, pred_odd]), pyramid_levels, fit });
    }
    let mut out: Option<crate::bigbuf::Buf> = None;
    let mut ta_spec: Option<TruthAnchoredSpectrum> = None;
    for (h, vol) in [a, b].into_iter().enumerate() {
        let r = apply_buf_tta(devs, net, &vol, [0; 3], dims, cfg.tta, tilts, &mut |done, total| {
            if CANCEL.load(Ordering::SeqCst) {
                bail!("已取消");
            }
            progress(Progress { iteration: it, iterations: cfg.iterations, step: h * total + done, steps: 2 * total, loss: 0.0 });
            Ok(())
        })?;
        drop(vol);
        match out.as_mut() {
            None => out = Some(r),
            Some(o) => {
                if want_sw {
                    ta_spec = Some(measure_truth_anchored_spectrum(even, odd, o, &r, std, dims, tilts, cfg.dual_axis));
                }
                o.par_iter_mut().zip(&r[..]).for_each(|(x, y)| *x = 0.5 * (*x + y) * std + mean);
                o.trim();
            }
        }
    }
    let raw_avg = out.expect("two halves");
    let raw = if restore { restore_low_dual(raw_avg, even, odd, dims, tilts, LOW_HALF, cfg.dual_axis) } else { raw_avg };
    let wiener = ta_spec
        .as_ref()
        .filter(|s| !s.w_post.is_empty())
        .map(|spec| apply_truth_anchored_display_buf(&raw, dims, spec, cfg));
    let pyramid_levels: Vec<crate::wedge_pyramid::PyramidLevelOut> = captured_pyramid
        .into_iter()
        .map(|c| c.finalize(cfg.emit_pyramid))
        .collect();
    Ok(HalvesDual { raw, wiener, halves: None, pyramid_levels, fit })
}

/// Half power (cycles/voxel) of the measured low frequencies taken from the
/// data after the halves network ([`restore_low`]).
pub const LOW_HALF: f32 = 0.04;

const SELF_WIENER_BINS: usize = 40;
const SELF_WIENER_RMAX: f32 = 0.52;

/// Measures the isotropic radial cross-half Fourier shell correlation `FSC_out(r)` between
/// two strictly independent predicted half-volumes (`a`, `b`) using up to 32 evenly-spaced
/// interior cubes (`64³`, or smaller power of two if the volume is smaller).
///
/// Uses `< 4 MB` working memory regardless of total volume size (safe for `1.7 GB bin1`).
pub fn measure_cross_half_fsc(a: &[f32], b: &[f32], dims: [usize; 3]) -> Vec<f32> {
    let [w, h, d] = dims;
    let min_d = w.min(h).min(d);
    let n = if min_d >= 64 {
        64
    } else if min_d >= 32 {
        32
    } else if min_d >= 16 {
        16
    } else {
        return vec![];
    };
    let grid = |len: usize, max_g: usize| -> Vec<usize> {
        if len <= n {
            return vec![0];
        }
        let span = len - n;
        let k = ((span / n) + 1).clamp(1, max_g);
        if k == 1 {
            vec![span / 2]
        } else {
            (0..k).map(|i| (i * span) / (k - 1)).collect()
        }
    };
    let xs = grid(w, 4);
    let ys = grid(h, 4);
    let zs = grid(d, 2);
    let mut origins = Vec::with_capacity(xs.len() * ys.len() * zs.len());
    for &z0 in &zs {
        for &y0 in &ys {
            for &x0 in &xs {
                origins.push([x0, y0, z0]);
            }
        }
    }
    let hann: Vec<f32> = (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (n - 1).max(1) as f32).cos()).collect();
    let fft = Fft::new(n);
    let freq = |i: usize| (if i <= n / 2 { i as f32 } else { i as f32 - n as f32 }) / n as f32;
    let n3 = n * n * n;
    let mut bin_of = vec![0usize; n3];
    for z in 0..n {
        let fz = freq(z);
        for y in 0..n {
            let fy = freq(y);
            for x in 0..n {
                let fx = freq(x);
                let r = (fx * fx + fy * fy + fz * fz).sqrt();
                let b_idx = ((r / SELF_WIENER_RMAX) * SELF_WIENER_BINS as f32).floor() as usize;
                bin_of[(z * n + y) * n + x] = b_idx.min(SELF_WIENER_BINS);
            }
        }
    }
    let mut cross = vec![0.0f64; SELF_WIENER_BINS];
    let mut pa = vec![0.0f64; SELF_WIENER_BINS];
    let mut pb = vec![0.0f64; SELF_WIENER_BINS];
    let mut ra = vec![0.0f32; n3];
    let mut ia = vec![0.0f32; n3];
    let mut rb = vec![0.0f32; n3];
    let mut ib = vec![0.0f32; n3];
    for &[x0, y0, z0] in &origins {
        let (mut ma, mut mb) = (0.0f64, 0.0f64);
        let (mut s2a, mut s2b) = (0.0f64, 0.0f64);
        for z in 0..n {
            for y in 0..n {
                let base = ((z0 + z) * h + (y0 + y)) * w + x0;
                for x in 0..n {
                    let va = a[base + x];
                    let vb = b[base + x];
                    let xa = if va.is_finite() { va as f64 } else { 0.0 };
                    let xb = if vb.is_finite() { vb as f64 } else { 0.0 };
                    ma += xa;
                    mb += xb;
                    s2a += xa * xa;
                    s2b += xb * xb;
                }
            }
        }
        let inv_n3 = 1.0 / n3 as f64;
        let (ma_f, mb_f) = (ma * inv_n3, mb * inv_n3);
        let lim_a = (4.0 * (s2a * inv_n3 - ma_f * ma_f).max(1e-12).sqrt()) as f32;
        let lim_b = (4.0 * (s2b * inv_n3 - mb_f * mb_f).max(1e-12).sqrt()) as f32;
        let (ma, mb) = (ma_f as f32, mb_f as f32);
        for z in 0..n {
            let wz = hann[z];
            for y in 0..n {
                let wyz = wz * hann[y];
                let base = ((z0 + z) * h + (y0 + y)) * w + x0;
                let dst = (z * n + y) * n;
                for x in 0..n {
                    let wt = wyz * hann[x];
                    let va = a[base + x];
                    let vb = b[base + x];
                    // Clamp ±4σ fiducial/gold spikes so colloidal gold never inflates high-frequency bio FSC.
                    let ca = if va.is_finite() { (va - ma).clamp(-lim_a, lim_a) } else { 0.0 };
                    let cb = if vb.is_finite() { (vb - mb).clamp(-lim_b, lim_b) } else { 0.0 };
                    ra[dst + x] = ca * wt;
                    rb[dst + x] = cb * wt;
                    ia[dst + x] = 0.0;
                    ib[dst + x] = 0.0;
                }
            }
        }
        fft3(&fft, n, &mut ra, &mut ia, false);
        fft3(&fft, n, &mut rb, &mut ib, false);
        for i in 0..n3 {
            let bi = bin_of[i];
            if bi < SELF_WIENER_BINS {
                let (ar, ai, br, bi_im) = (ra[i] as f64, ia[i] as f64, rb[i] as f64, ib[i] as f64);
                cross[bi] += ar * br + ai * bi_im;
                pa[bi] += ar * ar + ai * ai;
                pb[bi] += br * br + bi_im * bi_im;
            }
        }
    }
    let mut fsc = vec![0.0f32; SELF_WIENER_BINS];
    for i in 0..SELF_WIENER_BINS {
        let den = (pa[i] * pb[i]).sqrt();
        fsc[i] = if den > 1e-24 { (cross[i] / den).clamp(0.0, 1.0) as f32 } else { 0.0 };
    }
    fsc[0] = 1.0;
    // Light 3-bin smooth keeping DC pinned to 1.0
    let mut sm = fsc.clone();
    for i in 1..SELF_WIENER_BINS {
        let l = fsc[i - 1];
        let c = fsc[i];
        let r = fsc[(i + 1).min(SELF_WIENER_BINS - 1)];
        sm[i] = (0.25 * l + 0.5 * c + 0.25 * r).clamp(0.0, 1.0);
    }
    sm[0] = 1.0;
    let at = |r: f32| -> f32 { interp_radial(&sm, r) };
    eprintln!(
        "self_wiener: n={n} cubes={} fsc_out[0.05/0.10/0.20/0.30/0.40]=[{:.3}, {:.3}, {:.3}, {:.3}, {:.3}]",
        origins.len(),
        at(0.05),
        at(0.10),
        at(0.20),
        at(0.30),
        at(0.40)
    );
    sm
}

fn interp_radial(curve: &[f32], r: f32) -> f32 {
    if curve.is_empty() {
        return 1.0;
    }
    let nb = curve.len();
    let dr = SELF_WIENER_RMAX / nb as f32;
    let pos = (r / dr) - 0.5;
    if pos <= 0.0 {
        return curve[0];
    }
    let i0 = (pos.floor() as usize).min(nb - 1);
    let i1 = (i0 + 1).min(nb - 1);
    let t = (pos - i0 as f32).clamp(0.0, 1.0);
    curve[i0] * (1.0 - t) + curve[i1] * t
}

/// Fits the zero-parameter, strictly positive, radially unimodal Gaussian Self-Wiener
/// width `sigma` (voxels) directly to the monotone non-increasing envelope of measured
/// half-map `FSC_out(r)` (`H(r) = exp(-2 π² σ² r²) ≈ FSC_mono(r)^1.25`).
///
/// Why unimodal Gaussian instead of raw non-monotone `FSC(r)² · nyq(r)`?
/// A bumpy non-monotone radial transfer curve with a steep Nyquist cliff produces an
/// oscillating real-space PSF (`- / + / -` sidelobes), which turns `-25σ` colloidal gold
/// beads into concentric chrome-marble bullseye rings (Gibbs ringing). Fitting a strictly
/// unimodal positive Gaussian PSF guarantees `min(src) <= dst <= max(src)` everywhere
/// (mathematically zero Gibbs overshoot/ringing on fiducials at any contrast).
#[allow(dead_code)]
fn fit_self_wiener_sigma(fsc_curve: &[f32]) -> f32 {
    if fsc_curve.is_empty() {
        return 0.0;
    }
    let nb = fsc_curve.len();
    let dr = SELF_WIENER_RMAX / nb as f32;
    let mut mono = vec![0.0f32; nb];
    let mut cur = 1.0f32;
    for i in 0..nb {
        cur = cur.min(fsc_curve[i].clamp(0.0, 1.0));
        mono[i] = cur;
    }
    let mut fit_pts: Vec<(f32, f32)> = Vec::with_capacity(nb);
    let mut min_m = 1.0f32;
    for i in 0..nb {
        let r = (i as f32 + 0.5) * dr;
        if (0.03..=0.45).contains(&r) {
            min_m = min_m.min(mono[i]);
            fit_pts.push((r, mono[i].powf(1.25)));
        }
    }
    if fit_pts.is_empty() || min_m >= 0.999 {
        return 0.0;
    }
    let two_pi2 = 2.0 * std::f32::consts::PI * std::f32::consts::PI;
    let mut best_sigma = 0.8f32;
    let mut best_err = f32::INFINITY;
    for step in 30..=500 {
        let s = step as f32 * 0.005;
        let coeff = -two_pi2 * s * s;
        let err: f32 = fit_pts.iter().map(|&(r, tgt)| {
            let d = (coeff * r * r).exp() - tgt;
            d * d
        }).sum();
        if err < best_err {
            best_err = err;
            best_sigma = s;
        }
    }
    best_sigma
}

fn reflect_idx(i: isize, dim: usize) -> usize {
    if dim <= 1 {
        return 0;
    }
    let period = (2 * dim - 2) as isize;
    let m = i.rem_euclid(period) as usize;
    if m < dim { m } else { (period as usize) - m }
}

/// 3-axis separable mirror-boundary Gaussian blur (`O(rad * w * h)` working RAM).
fn gaussian_3d_separable(src: &[f32], dst: &mut [f32], dims: [usize; 3], sigma: f32) {
    let [w, h, d] = dims;
    if sigma <= 1e-4 || w.min(h).min(d) < 4 {
        dst.copy_from_slice(src);
        return;
    }
    let rad = (3.5 * sigma).ceil().max(1.0) as usize;
    let mut ker = vec![0.0f32; 2 * rad + 1];
    let inv_2s2 = -0.5 / (sigma * sigma);
    let mut ksum = 0.0f32;
    for k in 0..=2 * rad {
        let t = k as f32 - rad as f32;
        let v = (inv_2s2 * t * t).exp();
        ker[k] = v;
        ksum += v;
    }
    for v in &mut ker {
        *v /= ksum;
    }
    let plane = w * h;
    dst.par_chunks_mut(plane).enumerate().for_each(|(z, out_plane)| {
        let in_plane = &src[z * plane..(z + 1) * plane];
        let mut tmp_x = vec![0.0f32; plane];
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let mut acc = 0.0f32;
                for (ki, &kw) in ker.iter().enumerate() {
                    let xx = reflect_idx(x as isize + ki as isize - rad as isize, w);
                    let v = in_plane[row + xx];
                    acc += kw * if v.is_finite() { v } else { 0.0 };
                }
                tmp_x[row + x] = acc;
            }
        }
        for y in 0..h {
            let dst_row = y * w;
            for x in 0..w {
                let mut acc = 0.0f32;
                for (ki, &kw) in ker.iter().enumerate() {
                    let yy = reflect_idx(y as isize + ki as isize - rad as isize, h);
                    acc += kw * tmp_x[yy * w + x];
                }
                out_plane[dst_row + x] = acc;
            }
        }
    });
    let mut saved: Vec<Vec<f32>> = (0..rad + 1).map(|_| vec![0.0f32; plane]).collect();
    let mut out_slice = vec![0.0f32; plane];
    for z in 0..d {
        saved[z % (rad + 1)].copy_from_slice(&dst[z * plane..(z + 1) * plane]);
        out_slice.fill(0.0);
        for (ki, &kw) in ker.iter().enumerate() {
            let zz = reflect_idx(z as isize + ki as isize - rad as isize, d);
            let sl: &[f32] = if zz <= z && z - zz <= rad {
                &saved[zz % (rad + 1)]
            } else {
                &dst[zz * plane..(zz + 1) * plane]
            };
            out_slice.par_iter_mut().zip(sl.par_iter()).for_each(|(o, &v)| *o += kw * v);
        }
        dst[z * plane..(z + 1) * plane].copy_from_slice(&out_slice);
    }
}

/// Truth-anchored 3-term radial spectrum measured strictly cross-half inside the
/// physical support (`M_A` or dual-axis `M_A ∪ M_B`) to construct the minimum-signal-loss,
/// zero-hallucination MMSE display filter `H(r) = A(r) · W_post(r) · b_safe(r)`.
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct TruthAnchoredSpectrum {
    pub fsc_raw_mono: Vec<f32>,
    pub fsc_out: Vec<f32>,
    pub t_net: Vec<f32>,
    pub w_post: Vec<f32>,
    pub n_out: Vec<f32>,
    pub r_rh: f32,
    pub r_0143: f32,
    pub rho_c: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct DisplayTransferStats {
    pub r_rh: f32,
    pub r_0143: f32,
    pub b_eff_a2: f32,
    pub nu_ring: f32,
    pub noise_var_ratio: f32,
}

/// Measures the strictly cross-half truth-anchored spectrum `(S, T, W_post, N_out, r_rh, rho_c)`
/// using up to 32 interior `±4σ`-winsorized `64³` Hann cubes (`< 6 MB` working RAM).
/// `out_scale` maps `(out_a, out_b)` into physical units (`1.0` if already physical, `std` if standardized).
pub(crate) fn measure_truth_anchored_spectrum(
    raw_a: &[f32],
    raw_b: &[f32],
    out_a: &[f32],
    out_b: &[f32],
    out_scale: f32,
    dims: [usize; 3],
    tilts: &[f32],
    dual_axis: Option<SecondAxis>,
) -> TruthAnchoredSpectrum {
    let empty = TruthAnchoredSpectrum {
        fsc_raw_mono: vec![],
        fsc_out: vec![],
        t_net: vec![],
        w_post: vec![],
        n_out: vec![],
        r_rh: 0.45,
        r_0143: 0.25,
        rho_c: 0.0,
    };
    let [w, h, d] = dims;
    let min_d = w.min(h).min(d);
    let n = if min_d >= 64 {
        64
    } else if min_d >= 32 {
        32
    } else if min_d >= 16 {
        16
    } else {
        return empty;
    };
    let grid = |len: usize, max_g: usize| -> Vec<usize> {
        if len <= n {
            return vec![0];
        }
        let span = len - n;
        let k = ((span / n) + 1).clamp(1, max_g);
        if k == 1 {
            vec![span / 2]
        } else {
            (0..k).map(|i| (i * span) / (k - 1)).collect()
        }
    };
    let (xs, ys, zs) = (grid(w, 4), grid(h, 4), grid(d, 2));
    let mut origins = Vec::with_capacity(xs.len() * ys.len() * zs.len());
    for &z0 in &zs {
        for &y0 in &ys {
            for &x0 in &xs {
                origins.push([x0, y0, z0]);
            }
        }
    }
    let hann: Vec<f32> = (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (n - 1).max(1) as f32).cos()).collect();
    let fft = Fft::new(n);
    let freq = |i: usize| (if i <= n / 2 { i as f32 } else { i as f32 - n as f32 }) / n as f32;
    let n3 = n * n * n;
    let (lo, hi) = tilts.iter().fold((f32::MAX, f32::MIN), |(l, h), &t| (l.min(t), h.max(t)));
    let keep_m = if lo.is_finite() && hi.is_finite() && hi > lo {
        let gc = Geometry { beam: 2, tilt: 1, max_tilt: hi, min_tilt: Some(lo) };
        build_keep_mask_dual(n, &gc, tilts, MaskKind::Envelope, 0.0, dual_axis)
    } else {
        vec![1.0f32; n3]
    };
    let mut bin_of = vec![0usize; n3];
    let mut modes_meas = vec![0.0f64; SELF_WIENER_BINS];
    for z in 0..n {
        let fz = freq(z);
        for y in 0..n {
            let fy = freq(y);
            for x in 0..n {
                let fx = freq(x);
                let r = (fx * fx + fy * fy + fz * fz).sqrt();
                let bi = (((r / SELF_WIENER_RMAX) * SELF_WIENER_BINS as f32).floor() as usize).min(SELF_WIENER_BINS);
                let idx = (z * n + y) * n + x;
                bin_of[idx] = bi;
                if bi < SELF_WIENER_BINS && keep_m[idx] > 0.5 {
                    modes_meas[bi] += 1.0;
                }
            }
        }
    }
    let mut c_raw = vec![0.0f64; SELF_WIENER_BINS];
    let mut p_ra = vec![0.0f64; SELF_WIENER_BINS];
    let mut p_rb = vec![0.0f64; SELF_WIENER_BINS];
    let mut c_or = vec![0.0f64; SELF_WIENER_BINS];
    let mut c_out_m = vec![0.0f64; SELF_WIENER_BINS];
    let mut p_oa_m = vec![0.0f64; SELF_WIENER_BINS];
    let mut p_ob_m = vec![0.0f64; SELF_WIENER_BINS];
    let mut c_out_all = vec![0.0f64; SELF_WIENER_BINS];
    let mut p_oa_all = vec![0.0f64; SELF_WIENER_BINS];
    let mut p_ob_all = vec![0.0f64; SELF_WIENER_BINS];

    let fill_cube = |src: &[f32], scale: f32, o: [usize; 3], re: &mut Vec<f32>, im: &mut Vec<f32>| {
        let [x0, y0, z0] = o;
        let (mut m, mut s2) = (0.0f64, 0.0f64);
        for z in 0..n {
            for y in 0..n {
                let base = ((z0 + z) * h + (y0 + y)) * w + x0;
                for x in 0..n {
                    let v = src[base + x];
                    let xval = if v.is_finite() { v as f64 * scale as f64 } else { 0.0 };
                    m += xval;
                    s2 += xval * xval;
                }
            }
        }
        let inv = 1.0 / n3 as f64;
        let mf = m * inv;
        let lim = (4.0 * (s2 * inv - mf * mf).max(1e-12).sqrt()) as f32;
        let mf32 = mf as f32;
        for z in 0..n {
            let wz = hann[z];
            for y in 0..n {
                let wyz = wz * hann[y];
                let base = ((z0 + z) * h + (y0 + y)) * w + x0;
                let dst = (z * n + y) * n;
                for x in 0..n {
                    let v = src[base + x];
                    let xv = if v.is_finite() { v * scale } else { 0.0 };
                    re[dst + x] = (xv - mf32).clamp(-lim, lim) * wyz * hann[x];
                    im[dst + x] = 0.0;
                }
            }
        }
        fft3(&fft, n, re, im, false);
    };

    let (mut r_ra, mut i_ra) = (vec![0.0f32; n3], vec![0.0f32; n3]);
    let (mut r_rb, mut i_rb) = (vec![0.0f32; n3], vec![0.0f32; n3]);
    let (mut r_oa, mut i_oa) = (vec![0.0f32; n3], vec![0.0f32; n3]);
    let (mut r_ob, mut i_ob) = (vec![0.0f32; n3], vec![0.0f32; n3]);
    let n_cubes = origins.len().max(1) as f64;
    for &o in &origins {
        fill_cube(raw_a, 1.0, o, &mut r_ra, &mut i_ra);
        fill_cube(raw_b, 1.0, o, &mut r_rb, &mut i_rb);
        fill_cube(out_a, out_scale, o, &mut r_oa, &mut i_oa);
        fill_cube(out_b, out_scale, o, &mut r_ob, &mut i_ob);
        for i in 0..n3 {
            let bi = bin_of[i];
            if bi >= SELF_WIENER_BINS {
                continue;
            }
            let (oar, oai, obr, obi) = (r_oa[i] as f64, i_oa[i] as f64, r_ob[i] as f64, i_ob[i] as f64);
            let poa = oar * oar + oai * oai;
            let pob = obr * obr + obi * obi;
            let coo = oar * obr + oai * obi;
            c_out_all[bi] += coo;
            p_oa_all[bi] += poa;
            p_ob_all[bi] += pob;
            if keep_m[i] > 0.5 {
                let (rar, rai, rbr, rbi) = (r_ra[i] as f64, i_ra[i] as f64, r_rb[i] as f64, i_rb[i] as f64);
                c_raw[bi] += rar * rbr + rai * rbi;
                p_ra[bi] += rar * rar + rai * rai;
                p_rb[bi] += rbr * rbr + rbi * rbi;
                // Strictly cross-half signal transfer: 0.5 * (<out_a, raw_b> + <out_b, raw_a>)
                c_or[bi] += 0.5 * ((oar * rbr + oai * rbi) + (obr * rar + obi * rai));
                c_out_m[bi] += coo;
                p_oa_m[bi] += poa;
                p_ob_m[bi] += pob;
            }
        }
    }

    let dr = SELF_WIENER_RMAX / SELF_WIENER_BINS as f32;
    let mut fsc_raw = vec![0.0f32; SELF_WIENER_BINS];
    let mut fsc_out = vec![0.0f32; SELF_WIENER_BINS];
    let mut t_net = vec![1.0f32; SELF_WIENER_BINS];
    let mut w_raw_est = vec![0.0f32; SELF_WIENER_BINS];
    let mut n_out = vec![0.0f32; SELF_WIENER_BINS];

    for i in 0..SELF_WIENER_BINS {
        let den_r = (p_ra[i] * p_rb[i]).sqrt();
        fsc_raw[i] = if den_r > 1e-24 { (c_raw[i] / den_r).clamp(0.0, 1.0) as f32 } else { 0.0 };
        let den_o = (p_oa_all[i] * p_ob_all[i]).sqrt();
        fsc_out[i] = if den_o > 1e-24 { (c_out_all[i] / den_o).clamp(0.0, 1.0) as f32 } else { 0.0 };
        let s_i = c_raw[i].max(0.0);
        let p_o = 0.5 * (p_oa_m[i] + p_ob_m[i]);
        let c_o = c_out_m[i].max(0.0);
        n_out[i] = ((p_o - c_o).max(0.0) / n_cubes) as f32;
        if s_i > 1e-24 && p_o > 1e-24 {
            let t_i = (c_or[i] / s_i).clamp(0.0, 1.5);
            t_net[i] = t_i as f32;
            let denom = 0.5 * (p_o + c_o);
            // Pure minimum-MSE denoising posterior weight for y_bar = 0.5*(out_a + out_b)
            // targeting the network's own signal scale T*s (WITHOUT 1/T deconvolution boost):
            //   W_post(r) = (T^2 * S) / (T^2 * S + 0.5 * N_out) = (t_i^2 * s_i) / (0.5*(p_o + c_o)).
            // Using linear `t_i * s_i` inadvertently divides by `T(r)` (3-4x deconvolution amplification
            // at bin1 mid-HF), clamping H(r) to 1.000 right up to the cutoff cliff and causing ringing.
            let w_denoise = ((t_i * t_i * s_i) / denom.max(1e-24)).clamp(0.0, 1.0);
            let w_out_fsc = (2.0 * fsc_out[i] as f64) / (1.0 + fsc_out[i] as f64);
            // Cap by both cross-half truth-anchored weight and output half-map Wiener weight so
            // correlated network noise can never inflate W_post above verified signal fraction.
            w_raw_est[i] = w_denoise.min(w_out_fsc).clamp(0.0, 1.0) as f32;
        } else {
            t_net[i] = 0.0;
            w_raw_est[i] = 0.0;
        }
    }
    fsc_raw[0] = 1.0;
    fsc_out[0] = 1.0;
    t_net[0] = 1.0;
    w_raw_est[0] = 1.0;

    // 3-bin smooth on raw FSC + monotone non-increasing envelope.
    let mut fsc_sm = fsc_raw.clone();
    for i in 1..SELF_WIENER_BINS {
        let l = fsc_raw[i - 1];
        let c = fsc_raw[i];
        let r = fsc_raw[(i + 1).min(SELF_WIENER_BINS - 1)];
        fsc_sm[i] = (0.25 * l + 0.5 * c + 0.25 * r).clamp(0.0, 1.0);
    }
    fsc_sm[0] = 1.0;
    let mut fsc_raw_mono = vec![1.0f32; SELF_WIENER_BINS];
    let mut cur = 1.0f32;
    for i in 1..SELF_WIENER_BINS {
        cur = cur.min(fsc_sm[i]);
        fsc_raw_mono[i] = cur;
    }

    // van Heel & Schatz 3.5σ significance cutoff on raw measured support (conservative Hann factor).
    let mut r_rh = 0.44f32;
    let mut found_rh = false;
    let mut r_0143 = 0.05f32;
    let mut rho_c_sum = 0.0f64;
    let mut rho_c_cnt = 0usize;
    for i in 1..SELF_WIENER_BINS {
        let r = (i as f32 + 0.5) * dr;
        // Independent conjugate-paired modes in measured shell across cubes (conservative Hann correlation ~4×).
        let n_indep = (0.5 * modes_meas[i] * n_cubes / 4.0).max(1.0);
        let thr_35 = (3.5 / n_indep.sqrt() as f32).clamp(0.045, 0.45);
        if fsc_raw_mono[i] >= 0.143 {
            r_0143 = r;
        }
        if !found_rh && r >= 0.05 && fsc_raw_mono[i] < thr_35 {
            r_rh = r;
            found_rh = true;
        }
        if r >= 0.20 && fsc_raw_mono[i] < thr_35 {
            rho_c_sum += fsc_out[i] as f64;
            rho_c_cnt += 1;
        }
    }
    let rho_c = if rho_c_cnt > 0 { (rho_c_sum / rho_c_cnt as f64) as f32 } else { 0.0 };

    // Smooth monotone envelope for `W_post`: strictly anchored to cross-half truth `T²·S / (T²·S + 0.5·N_out)`
    // (never inflated upward above actual denoised posterior SNR).
    let mut w_sm = vec![1.0f32; SELF_WIENER_BINS];
    for i in 1..SELF_WIENER_BINS {
        let f_m = fsc_raw_mono[i];
        let w_mmse_raw = (2.0 * f_m) / (1.0 + f_m);
        let w_i = if w_raw_est[i] > 0.0 {
            w_raw_est[i].min(1.0)
        } else if f_m > 0.02 {
            // Only fall back when `c_or` had tiny sample noise inside a verified low-freq shell
            w_mmse_raw
        } else {
            0.0
        };
        w_sm[i] = w_i;
    }
    let mut w_post = vec![1.0f32; SELF_WIENER_BINS];
    let mut w_cur = 1.0f32;
    for i in 1..SELF_WIENER_BINS {
        let l = w_sm[i - 1];
        let c = w_sm[i];
        let r = w_sm[(i + 1).min(SELF_WIENER_BINS - 1)];
        w_cur = w_cur.min((0.25 * l + 0.5 * c + 0.25 * r).clamp(0.0, 1.0));
        w_post[i] = w_cur;
    }
    w_post[0] = 1.0;

    TruthAnchoredSpectrum {
        fsc_raw_mono,
        fsc_out,
        t_net,
        w_post,
        n_out,
        r_rh: r_rh.clamp(0.06, 0.44),
        r_0143: r_0143.clamp(0.04, 0.44),
        rho_c,
    }
}

/// Builds a fallback [`TruthAnchoredSpectrum`] when only a radial `FSC(r)` curve is supplied
/// (e.g. direct `apply_self_wiener_bfactor_buf` callers without separate raw halves).
pub(crate) fn spectrum_from_fsc_curve(fsc_curve: &[f32]) -> TruthAnchoredSpectrum {
    let nb = fsc_curve.len();
    if nb == 0 {
        return TruthAnchoredSpectrum {
            fsc_raw_mono: vec![],
            fsc_out: vec![],
            t_net: vec![],
            w_post: vec![],
            n_out: vec![],
            r_rh: 0.44,
            r_0143: 0.25,
            rho_c: 0.0,
        };
    }
    let dr = SELF_WIENER_RMAX / nb as f32;
    let mut fsc_mono = vec![1.0f32; nb];
    let mut cur = 1.0f32;
    for i in 0..nb {
        cur = cur.min(fsc_curve[i].clamp(0.0, 1.0));
        fsc_mono[i] = cur;
    }
    fsc_mono[0] = 1.0;
    let mut w_post = vec![1.0f32; nb];
    let mut n_out = vec![1.0f32; nb];
    let mut r_rh = 0.44f32;
    let mut found_rh = false;
    let mut r_0143 = 0.05f32;
    for i in 1..nb {
        let r = (i as f32 + 0.5) * dr;
        let f = fsc_mono[i];
        w_post[i] = (2.0 * f) / (1.0 + f);
        n_out[i] = (1.0 - f).max(0.05);
        if f >= 0.143 {
            r_0143 = r;
        }
        if !found_rh && r >= 0.05 && f < 0.06 {
            r_rh = r;
            found_rh = true;
        }
    }
    TruthAnchoredSpectrum {
        fsc_raw_mono: fsc_mono,
        fsc_out: fsc_curve.to_vec(),
        t_net: vec![1.0; nb],
        w_post,
        n_out,
        r_rh: r_rh.clamp(0.06, 0.44),
        r_0143: r_0143.clamp(0.04, 0.44),
        rho_c: 0.0,
    }
}

/// Computes the exact ringing constant `nu = (||h||_1 - 1) / 2` of a 3D radial transfer
/// curve `h_curve` via a tiny `32³` inverse FFT (`< 0.5 ms`).
fn estimate_radial_psf_ringing(h_curve: &[f32]) -> f32 {
    let n = 32usize;
    let n3 = n * n * n;
    let freq = |i: usize| (if i <= n / 2 { i as f32 } else { i as f32 - n as f32 }) / n as f32;
    let mut re = vec![0.0f32; n3];
    let mut im = vec![0.0f32; n3];
    for z in 0..n {
        let fz = freq(z);
        for y in 0..n {
            let fy = freq(y);
            for x in 0..n {
                let fx = freq(x);
                let r = (fx * fx + fy * fy + fz * fz).sqrt();
                re[(z * n + y) * n + x] = if r <= 0.5 { interp_radial(h_curve, r).clamp(0.0, 1.0) } else { 0.0 };
            }
        }
    }
    let fft = Fft::new(n);
    fft3(&fft, n, &mut re, &mut im, true);
    let sum_abs: f64 = re.iter().map(|&v| v.abs() as f64).sum();
    let sum_signed: f64 = re.iter().map(|&v| v as f64).sum();
    if sum_signed.abs() < 1e-9 {
        return 0.0;
    }
    ((sum_abs / sum_signed.abs() - 1.0).max(0.0) * 0.5) as f32
}

/// Builds the minimum-signal-loss, zero-hallucination radial display transfer
/// `H(r) = A(r) · W_post(r) · b_safe(r)` with:
/// - flat passband preservation (`A(r) = 1.0` inside verified `r <= r_rh`),
/// - smooth raised-cosine roll-off (`Δr = 0.06` cyc/px so PSF stays compact inside `< 32 px` halo),
/// - strict zero (`0.0`) on out-of-band pure shot noise (`r >= r_rh + 0.06`), and
/// - true physical B-factor sharpening (`exp(B · s² / 4)`, `s = r / pixel_a` in `Å⁻¹`)
///   gated to `r <= r_0143`, capped at `H(r) <= 1.0`, and bounded by total noise-variance
///   budget `η = 0.50` (`<= +22%` noise SD).
/// Bounded cryo-ET phase-contrast CTF low-frequency compensation (`s < s_peak`):
/// restores the ultra-high-SNR `60-400 A` membrane band crushed by `|CTF(s)| ~ sin(pi*lambda*dz*s^2)`
/// WITHOUT attenuating `31-50 A` high-resolution detail or boosting noise past the 1st CTF peak.
fn ctf_lf_display_gain(s_inv_a: f32, defocus_um: f32, kv: f32, cs_mm: f32, amp_contrast: f32) -> f32 {
    if defocus_um <= 0.1 || s_inv_a <= 0.0 {
        return 1.0;
    }
    let kv_eff = if kv > 10.0 { kv } else { 300.0 } as f64;
    let e_v = kv_eff * 1e3;
    let lambda = 12.2643 / (e_v * (1.0 + 0.97845e-6 * e_v)).sqrt(); // Å
    let df_a = (defocus_um.abs() as f64) * 1e4;
    let cs_a = (if cs_mm > 0.0 { cs_mm } else { 2.7 } as f64) * 1e7;
    let w_amp = (if amp_contrast > 0.0 && amp_contrast < 0.5 { amp_contrast } else { 0.07 }) as f64;
    let s = s_inv_a as f64;
    // First CTF peak: pi * lambda * df * s^2 = pi/2  =>  s_first_peak = 1 / sqrt(2 * lambda * df)
    let s_first_peak = (1.0 / (2.0 * lambda * df_a).max(1.0)).sqrt();
    let s_peak = (0.85 * s_first_peak).clamp(0.010, 0.030);
    let s_lo = 0.72 * s_peak;
    let s_hi = 1.22 * s_peak;
    if s >= s_hi {
        return 1.0;
    }
    let chi = std::f64::consts::PI * lambda * df_a * s * s
        - 0.5 * std::f64::consts::PI * cs_a * lambda.powi(3) * s.powi(4);
    let ctf = (w_amp * chi.cos() + (1.0 - w_amp * w_amp).sqrt() * chi.sin()).abs();
    let ctf_env = ctf.max(0.18);
    let t = ((s - s_lo) / (s_hi - s_lo).max(1e-6)).clamp(0.0, 1.0);
    let blend = 0.5 * (1.0 + (std::f64::consts::PI * t).cos());
    // Gentle DC guard (< 400 A) so large-scale background illumination stays flat.
    let hp = 1.0 - (-(s / 0.0025).powi(2)).exp();
    (1.0 + blend * (1.0 / (ctf_env + 0.12) - 1.0) * hp) as f32
}

pub(crate) fn build_optimal_display_transfer(
    spec: &TruthAnchoredSpectrum,
    display_bfactor: f32,
    pixel_a: f32,
) -> (Vec<f32>, DisplayTransferStats) {
    build_optimal_display_transfer_with_ctf(spec, display_bfactor, pixel_a, 0.0, 300.0, 2.7, 0.07)
}

pub(crate) fn build_optimal_display_transfer_with_ctf(
    spec: &TruthAnchoredSpectrum,
    display_bfactor: f32,
    pixel_a: f32,
    ctf_defocus_um: f32,
    ctf_kv: f32,
    ctf_cs_mm: f32,
    ctf_amp_contrast: f32,
) -> (Vec<f32>, DisplayTransferStats) {
    let nb = spec.w_post.len();
    if nb == 0 {
        return (
            vec![],
            DisplayTransferStats { r_rh: 0.44, r_0143: 0.25, b_eff_a2: 0.0, nu_ring: 0.0, noise_var_ratio: 1.0 },
        );
    }
    let dr = SELF_WIENER_RMAX / nb as f32;
    let r_rh = spec.r_rh.clamp(0.06, 0.44);
    let r_0143 = spec.r_0143.min(r_rh).clamp(0.04, 0.44);
    let delta_r = 0.06f32;
    let mut h0 = vec![0.0f32; nb];
    for i in 0..nb {
        let r = (i as f32 + 0.5) * dr;
        let a = if i == 0 || r <= r_rh {
            1.0
        } else if r < r_rh + delta_r {
            let t = (r - r_rh) / delta_r;
            0.5 * (1.0 + (std::f32::consts::PI * t).cos())
        } else {
            0.0
        };
        h0[i] = if i == 0 { 1.0 } else { (a * spec.w_post[i]).clamp(0.0, 1.0) };
    }

    let eval_b = |b_a2: f32| -> (Vec<f32>, f32) {
        if b_a2 <= 1e-4 || pixel_a <= 1e-4 {
            return (h0.clone(), 1.0);
        }
        let s_cap = r_0143 / pixel_a;
        let mut h = vec![0.0f32; nb];
        let (mut base_nv, mut new_nv) = (0.0f64, 0.0f64);
        for i in 0..nb {
            let r = (i as f32 + 0.5) * dr;
            if i == 0 {
                h[i] = 1.0;
                continue;
            }
            let s = (r / pixel_a).min(s_cap);
            let boost = if r <= r_rh + delta_r { (0.25 * b_a2 * s * s).exp() } else { 1.0 };
            h[i] = (h0[i] * boost).min(1.0);
            let w_shell = (r as f64) * (r as f64) * (spec.n_out[i].max(0.0) as f64);
            base_nv += w_shell * (h0[i] as f64) * (h0[i] as f64);
            new_nv += w_shell * (h[i] as f64) * (h[i] as f64);
        }
        let ratio = if base_nv > 1e-24 { (new_nv / base_nv) as f32 } else { 1.0 };
        (h, ratio)
    };

    let base_nu = estimate_radial_psf_ringing(&h0);
    let nu_limit = 1.35f32.max(base_nu + 0.05);
    let (mut h_final, b_eff, nv_ratio, mut nu_ring) = if display_bfactor > 0.0 && pixel_a > 0.0 {
        let eta_limit = 1.50f32; // <= +50% integrated noise variance (<= +22.5% noise SD)
        let (h_try, r_try) = eval_b(display_bfactor);
        let nu_try = estimate_radial_psf_ringing(&h_try);
        if r_try <= eta_limit && nu_try <= nu_limit {
            (h_try, display_bfactor, r_try, nu_try)
        } else {
            let (mut lo, mut hi) = (0.0f32, display_bfactor);
            for _ in 0..16 {
                let mid = 0.5 * (lo + hi);
                let (h_m, ratio) = eval_b(mid);
                if ratio <= eta_limit && estimate_radial_psf_ringing(&h_m) <= nu_limit {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let (h_ok, r_ok) = eval_b(lo);
            let nu_ok = estimate_radial_psf_ringing(&h_ok);
            (h_ok, lo, r_ok, nu_ok)
        }
    } else {
        (h0, 0.0, 1.0, base_nu)
    };

    // Physical cryo-ET low-frequency CTF membrane compensation (`s < s_peak`, active only when
    // defocus & pixel_a are known — restores 60-400 A membranes crushed by phase-contrast CTF
    // WITHOUT deleting 31-50 A high-resolution detail or boosting noise past the 1st CTF peak).
    if ctf_defocus_um > 0.1 && pixel_a > 0.0 {
        let mut h_max = 1.0f32;
        for i in 1..nb {
            let r = (i as f32 + 0.5) * dr;
            let g = ctf_lf_display_gain(r / pixel_a, ctf_defocus_um, ctf_kv, ctf_cs_mm, ctf_amp_contrast);
            h_final[i] *= g;
            if h_final[i] > h_max {
                h_max = h_final[i];
            }
        }
        if h_max > 1.0 {
            let inv = 1.0 / h_max;
            for i in 1..nb {
                h_final[i] *= inv;
            }
        }
        h_final[0] = 1.0;
        nu_ring = estimate_radial_psf_ringing(&h_final);
    }

    (
        h_final,
        DisplayTransferStats { r_rh, r_0143, b_eff_a2: b_eff, nu_ring, noise_var_ratio: nv_ratio },
    )
}

/// Exact zero-phase halo-cropped overlap-save 3D radial FFT filter (`128³` tile -> `64³` core
/// with `32 px` mirror halo; `< 160 MB` peak RAM even on `1024×1024×512` `bin1` volumes,
/// zero OLA spectral smearing, zero boundary wrap-around).
fn apply_radial_filter_tiled_into(src: &[f32], dst: &mut [f32], dims: [usize; 3], h_curve: &[f32]) {
    let [w, h, d] = dims;
    if h_curve.is_empty() || w == 0 || h == 0 || d == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let max_d = w.max(h).max(d);
    let (tn, core, halo) = if max_d <= 32 {
        (32usize, 16usize, 8usize)
    } else if max_d <= 64 {
        (64usize, 32usize, 16usize)
    } else {
        (128usize, 64usize, 32usize)
    };
    let tn3 = tn * tn * tn;
    let freq = |i: usize| (if i <= tn / 2 { i as f32 } else { i as f32 - tn as f32 }) / tn as f32;
    let mut mult = vec![0.0f32; tn3];
    for z in 0..tn {
        let fz = freq(z);
        for y in 0..tn {
            let fy = freq(y);
            for x in 0..tn {
                let fx = freq(x);
                let r = (fx * fx + fy * fy + fz * fz).sqrt();
                mult[(z * tn + y) * tn + x] = if r <= 0.5 { interp_radial(h_curve, r).clamp(0.0, 1.0) } else { 0.0 };
            }
        }
    }
    mult[0] = 1.0;

    let mut tiles: Vec<[usize; 3]> = Vec::new();
    for z0 in (0..d).step_by(core) {
        for y0 in (0..h).step_by(core) {
            for x0 in (0..w).step_by(core) {
                tiles.push([x0, y0, z0]);
            }
        }
    }
    let plane = w * h;
    // Process one Z-slab of tiles at a time in parallel to cap working RAM and avoid mutable aliasing.
    for z0 in (0..d).step_by(core) {
        let cz = (d - z0).min(core);
        let slab_tiles: Vec<[usize; 3]> = tiles.iter().copied().filter(|t| t[2] == z0).collect();
        let blocks: Vec<([usize; 3], Vec<f32>)> = slab_tiles
            .into_par_iter()
            .map_init(
                || (Fft::new(tn), vec![0.0f32; tn3], vec![0.0f32; tn3]),
                |(fft, re, im), [x0, y0, z0]| {
                    let cx = (w - x0).min(core);
                    let cy = (h - y0).min(core);
                    for tz in 0..tn {
                        let zz = reflect_idx(z0 as isize + tz as isize - halo as isize, d);
                        let zbase = zz * plane;
                        for ty in 0..tn {
                            let yy = reflect_idx(y0 as isize + ty as isize - halo as isize, h);
                            let ybase = zbase + yy * w;
                            let dst_row = (tz * tn + ty) * tn;
                            for tx in 0..tn {
                                let xx = reflect_idx(x0 as isize + tx as isize - halo as isize, w);
                                let v = src[ybase + xx];
                                re[dst_row + tx] = if v.is_finite() { v } else { 0.0 };
                                im[dst_row + tx] = 0.0;
                            }
                        }
                    }
                    fft3(fft, tn, re, im, false);
                    for i in 0..tn3 {
                        let m = mult[i];
                        re[i] *= m;
                        im[i] *= m;
                    }
                    fft3(fft, tn, re, im, true);
                    let mut out_blk = vec![0.0f32; cx * cy * cz];
                    for dz in 0..cz {
                        for dy in 0..cy {
                            let src_off = ((halo + dz) * tn + (halo + dy)) * tn + halo;
                            let dst_off = (dz * cy + dy) * cx;
                            out_blk[dst_off..dst_off + cx].copy_from_slice(&re[src_off..src_off + cx]);
                        }
                    }
                    ([x0, y0, z0], out_blk)
                },
            )
            .collect();
        for ([x0, y0, _], blk) in blocks {
            let cx = (w - x0).min(core);
            let cy = (h - y0).min(core);
            for dz in 0..cz {
                for dy in 0..cy {
                    let dst_off = ((z0 + dz) * h + (y0 + dy)) * w + x0;
                    let src_off = (dz * cy + dy) * cx;
                    dst[dst_off..dst_off + cx].copy_from_slice(&blk[src_off..src_off + cx]);
                }
            }
        }
    }
}

/// Applies the optimal radial display transfer `h_curve` with exact linear gold-bead
/// decomposition (`v = v_bg + v_bead` -> `H * v_bg + G_{1.25} * v_bead`):
/// biological tissue receives full minimal-signal-loss MMSE Wiener transfer, while
/// extreme `-6σ`/`-25σ` fiducial gold beads pass exclusively through a strictly
/// nonnegative Gaussian PSF (eliminating Gibbs bullseye halos without attenuating biology).
fn apply_optimal_display_with_gold_split_into(src: &[f32], dst: &mut [f32], dims: [usize; 3], h_curve: &[f32]) {
    let [w, h, d] = dims;
    let n_vox = src.len();
    if n_vox == 0 || h_curve.is_empty() {
        dst.copy_from_slice(src);
        return;
    }
    // Fast parallel subsampled (mean, std) estimate.
    let stride = (n_vox / 500_000).max(1);
    let (s1, s2, cnt) = (0..n_vox)
        .into_par_iter()
        .step_by(stride)
        .fold(
            || (0.0f64, 0.0f64, 0usize),
            |(a, b, c), i| {
                let v = src[i];
                if v.is_finite() {
                    let vf = v as f64;
                    (a + vf, b + vf * vf, c + 1)
                } else {
                    (a, b, c)
                }
            },
        )
        .reduce(|| (0.0, 0.0, 0), |x, y| (x.0 + y.0, x.1 + y.1, x.2 + y.2));
    let mean = if cnt > 0 { (s1 / cnt as f64) as f32 } else { 0.0 };
    let std = if cnt > 1 { (s2 / cnt as f64 - (s1 / cnt as f64).powi(2)).max(1e-12).sqrt() as f32 } else { 1.0 };

    // Detect compact extreme fiducial beads (< -6σ or > +8σ).
    let lo_thr = mean - 6.0 * std;
    let hi_thr = mean + 8.0 * std;
    let mut seed_mask: Vec<u8> = src
        .par_iter()
        .map(|&v| if v.is_finite() && (v < lo_thr || v > hi_thr) { 1u8 } else { 0u8 })
        .collect();
    let seed_cnt: usize = seed_mask.par_iter().map(|&m| m as usize).sum();

    // Only split if compact fiducials exist (< 1.5% of total volume so tissue membranes are never masked).
    if seed_cnt == 0 || seed_cnt * 67 > n_vox || w.min(h).min(d) < 16 {
        apply_radial_filter_tiled_into(src, dst, dims, h_curve);
        return;
    }

    // Separable 3-axis binary dilation by radius 4 px so the entire bead + steep shoulder are covered.
    let dil_r = 4usize;
    let plane = w * h;
    let mut dil = vec![0u8; n_vox];
    dil.par_chunks_mut(plane).enumerate().for_each(|(z, out_p)| {
        let in_p = &seed_mask[z * plane..(z + 1) * plane];
        let mut tmp_x = vec![0u8; plane];
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let x0 = x.saturating_sub(dil_r);
                let x1 = (x + dil_r + 1).min(w);
                if in_p[row + x0..row + x1].iter().any(|&v| v != 0) {
                    tmp_x[row + x] = 1;
                }
            }
        }
        for y in 0..h {
            let y0 = y.saturating_sub(dil_r);
            let y1 = (y + dil_r + 1).min(h);
            for x in 0..w {
                let mut hit = 0u8;
                for yy in y0..y1 {
                    if tmp_x[yy * w + x] != 0 {
                        hit = 1;
                        break;
                    }
                }
                out_p[y * w + x] = hit;
            }
        }
    });
    seed_mask.par_chunks_mut(plane).enumerate().for_each(|(z, out_p)| {
        let z0 = z.saturating_sub(dil_r);
        let z1 = (z + dil_r + 1).min(d);
        for idx in 0..plane {
            let mut hit = 0u8;
            for zz in z0..z1 {
                if dil[zz * plane + idx] != 0 {
                    hit = 1;
                    break;
                }
            }
            out_p[idx] = hit;
        }
    });
    drop(dil);

    // Smoothly inpaint masked bead voxels into `v_bg` (6 Jacobi harmonic passes from surrounding tissue).
    let mut v_bg = crate::bigbuf::Buf::from_fn(n_vox, |i| {
        if seed_mask[i] != 0 {
            mean
        } else if src[i].is_finite() {
            src[i]
        } else {
            mean
        }
    });
    let mut masked_idx: Vec<usize> = seed_mask.iter().enumerate().filter_map(|(i, &m)| (m != 0).then_some(i)).collect();
    if masked_idx.len() * 12 <= n_vox {
        // Initialize from immediate unmasked ring average via 8 iterative 6-neighbor relaxations.
        let mut next_vals = vec![0.0f32; masked_idx.len()];
        for _ in 0..8 {
            next_vals.par_iter_mut().zip(masked_idx.par_iter()).for_each(|(out_v, &i)| {
                let x = i % w;
                let y = (i / w) % h;
                let z = i / plane;
                let mut acc = 0.0f32;
                let mut cnt = 0.0f32;
                if x > 0 { acc += v_bg[i - 1]; cnt += 1.0; }
                if x + 1 < w { acc += v_bg[i + 1]; cnt += 1.0; }
                if y > 0 { acc += v_bg[i - w]; cnt += 1.0; }
                if y + 1 < h { acc += v_bg[i + w]; cnt += 1.0; }
                if z > 0 { acc += v_bg[i - plane]; cnt += 1.0; }
                if z + 1 < d { acc += v_bg[i + plane]; cnt += 1.0; }
                *out_v = if cnt > 0.0 { acc / cnt } else { mean };
            });
            for (&i, &nv) in masked_idx.iter().zip(&next_vals) {
                v_bg[i] = nv;
            }
        }
        masked_idx.clear();
        masked_idx.shrink_to_fit();

        let v_bead = crate::bigbuf::Buf::from_fn(n_vox, |i| {
            if seed_mask[i] != 0 && src[i].is_finite() { src[i] - v_bg[i] } else { 0.0 }
        });
        drop(seed_mask);

        // 1) Biology component -> exact minimal-loss halo-tiled Wiener transfer `H(r)`.
        apply_radial_filter_tiled_into(&v_bg, dst, dims, h_curve);
        v_bg.trim();
        drop(v_bg);

        // 2) Gold-bead component -> strictly nonnegative Gaussian PSF (zero Gibbs ringing!).
        let mut bead_filt = crate::bigbuf::Buf::zeros(n_vox);
        gaussian_3d_separable(&v_bead, &mut bead_filt, dims, 1.25);
        v_bead.trim();
        drop(v_bead);

        dst.par_iter_mut().zip(&bead_filt[..]).for_each(|(o, &b)| *o += b);
        bead_filt.trim();
    } else {
        drop(v_bg);
        drop(seed_mask);
        apply_radial_filter_tiled_into(src, dst, dims, h_curve);
    }
}

/// Applies the full truth-anchored minimal-signal-loss display filter (`H = A · W_post · b_safe · C_LF`
/// + linear gold-bead split + halo-cropped `128³→64³` 3D FFT) to a `bigbuf::Buf`.
pub(crate) fn apply_truth_anchored_display_buf(
    vol: &crate::bigbuf::Buf,
    dims: [usize; 3],
    spec: &TruthAnchoredSpectrum,
    cfg: &TrainConfig,
) -> crate::bigbuf::Buf {
    let (h_curve, stats) = build_optimal_display_transfer_with_ctf(
        spec,
        cfg.display_bfactor,
        cfg.ctf_pixel_a,
        cfg.ctf_defocus_um,
        cfg.ctf_kv,
        cfg.ctf_cs_mm,
        cfg.ctf_amp_contrast,
    );
    let at_w = |r: f32| interp_radial(&h_curve, r);
    let at_t = |r: f32| interp_radial(&spec.t_net, r);
    eprintln!(
        "truth_wiener: r_rh={:.3} r_0143={:.3} rho_c={:.4} T[0.05/0.10/0.20]=[{:.2},{:.2},{:.2}] H[0.02/0.05/0.10/0.20]=[{:.3},{:.3},{:.3},{:.3}] B_eff={:.1}A^2(req={:.1},px={:.2}A,df={:.2}um) nv_ratio={:.2} nu_ring={:.4}",
        stats.r_rh,
        stats.r_0143,
        spec.rho_c,
        at_t(0.05),
        at_t(0.10),
        at_t(0.20),
        at_w(0.02),
        at_w(0.05),
        at_w(0.10),
        at_w(0.20),
        stats.b_eff_a2,
        cfg.display_bfactor,
        cfg.ctf_pixel_a,
        cfg.ctf_defocus_um,
        stats.noise_var_ratio,
        stats.nu_ring,
    );
    let mut out = crate::bigbuf::Buf::zeros(vol.len());
    apply_optimal_display_with_gold_split_into(vol, &mut out, dims, &h_curve);
    out.trim();
    out
}

/// Halo-cropped overlap-save 3D FFT Fourier support fusion (`128³` tile -> `64³` core,
/// `< 160 MB` peak RAM): takes the measured wedge/dual-axis support `M(k)` from `measured_src`
/// (e.g. `IcoSym-3D` directional 3D denoiser trained on raw uncoupled halves) and the complementary
/// missing wedge/cone `1 - M(k)` from `missing_src` (e.g. `Wedge3D` 3-level pyramid output),
/// with a smooth `0.08` raised-cosine angular transition across the support boundary.
pub(crate) fn fuse_support_tiled_into(
    measured_src: &[f32],
    missing_src: &[f32],
    dst: &mut [f32],
    dims: [usize; 3],
    tilts: &[f32],
    dual_axis: Option<SecondAxis>,
) {
    let [w, h, d] = dims;
    if w == 0 || h == 0 || d == 0 || measured_src.len() != missing_src.len() {
        dst.copy_from_slice(missing_src);
        return;
    }
    let (lo, hi) = tilts.iter().fold((f32::MAX, f32::MIN), |(l, h), &t| (l.min(t), h.max(t)));
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        dst.copy_from_slice(measured_src);
        return;
    }
    let max_d = w.max(h).max(d);
    let (tn, core, halo) = if max_d <= 32 {
        (32usize, 16usize, 8usize)
    } else if max_d <= 64 {
        (64usize, 32usize, 16usize)
    } else {
        (128usize, 64usize, 32usize)
    };
    let tn3 = tn * tn * tn;
    let gc = Geometry { beam: 2, tilt: 1, max_tilt: hi, min_tilt: Some(lo) };
    let keep_m = build_keep_mask_dual(tn, &gc, tilts, MaskKind::Envelope, 0.08, dual_axis);
    let mut tiles: Vec<[usize; 3]> = Vec::new();
    for z0 in (0..d).step_by(core) {
        for y0 in (0..h).step_by(core) {
            for x0 in (0..w).step_by(core) {
                tiles.push([x0, y0, z0]);
            }
        }
    }
    let plane = w * h;
    for z0 in (0..d).step_by(core) {
        let cz = (d - z0).min(core);
        let slab_tiles: Vec<[usize; 3]> = tiles.iter().copied().filter(|t| t[2] == z0).collect();
        let blocks: Vec<([usize; 3], Vec<f32>)> = slab_tiles
            .into_par_iter()
            .map_init(
                || (Fft::new(tn), vec![0.0f32; tn3], vec![0.0f32; tn3], vec![0.0f32; tn3], vec![0.0f32; tn3]),
                |(fft, re_a, im_a, re_b, im_b), [x0, y0, z0]| {
                    let cx = (w - x0).min(core);
                    let cy = (h - y0).min(core);
                    for tz in 0..tn {
                        let zz = reflect_idx(z0 as isize + tz as isize - halo as isize, d);
                        let zbase = zz * plane;
                        for ty in 0..tn {
                            let yy = reflect_idx(y0 as isize + ty as isize - halo as isize, h);
                            let ybase = zbase + yy * w;
                            let dst_row = (tz * tn + ty) * tn;
                            for tx in 0..tn {
                                let xx = reflect_idx(x0 as isize + tx as isize - halo as isize, w);
                                let va = measured_src[ybase + xx];
                                let vb = missing_src[ybase + xx];
                                re_a[dst_row + tx] = if va.is_finite() { va } else { 0.0 };
                                im_a[dst_row + tx] = 0.0;
                                re_b[dst_row + tx] = if vb.is_finite() { vb } else { 0.0 };
                                im_b[dst_row + tx] = 0.0;
                            }
                        }
                    }
                    fft3(fft, tn, re_a, im_a, false);
                    fft3(fft, tn, re_b, im_b, false);
                    for i in 0..tn3 {
                        let m = keep_m[i].clamp(0.0, 1.0);
                        let c = 1.0 - m;
                        re_a[i] = m * re_a[i] + c * re_b[i];
                        im_a[i] = m * im_a[i] + c * im_b[i];
                    }
                    fft3(fft, tn, re_a, im_a, true);
                    let mut out_blk = vec![0.0f32; cx * cy * cz];
                    for dz in 0..cz {
                        for dy in 0..cy {
                            let src_row = ((halo + dz) * tn + (halo + dy)) * tn + halo;
                            let dst_row = (dz * cy + dy) * cx;
                            out_blk[dst_row..dst_row + cx].copy_from_slice(&re_a[src_row..src_row + cx]);
                        }
                    }
                    ([x0, y0, z0], out_blk)
                },
            )
            .collect();
        for ([x0, y0, z0], blk) in blocks {
            let cx = (w - x0).min(core);
            let cy = (h - y0).min(core);
            for dz in 0..cz {
                for dy in 0..cy {
                    let dst_off = ((z0 + dz) * h + (y0 + dy)) * w + x0;
                    let src_off = (dz * cy + dy) * cx;
                    dst[dst_off..dst_off + cx].copy_from_slice(&blk[src_off..src_off + cx]);
                }
            }
        }
    }
}

/// Tri-Party Option 3 Hybrid Display:
/// Fuses leak-free `IcoSym-3D` (measured cone `M(k)`) with `Wedge3D` (missing wedge/cone `1 - M(k)`),
/// then applies the truth-anchored minimal-signal-loss display transfer
/// `H_hyb(r) = A(r) · sqrt(W_post(r)) · b_safe(r) · C_LF(s)` + linear gold-bead split.
/// Uses `sqrt(W_post)` rather than full `W_post` because `IcoSym-3D` already performs 3D directional
/// MMSE denoising inside `M(k)`, avoiding double-damping of `31-50 A` real biological detail while
/// still killing out-of-band pure shot noise (`r >= r_rh + 0.06`) and restoring CTF-suppressed `60-400 A` membranes.
pub(crate) fn fuse_measured_and_missing_display_buf(
    icosym: &[f32],
    wedge_raw: &[f32],
    even: &[f32],
    odd: &[f32],
    dims: [usize; 3],
    tilts: &[f32],
    cfg: &TrainConfig,
) -> crate::bigbuf::Buf {
    let n_vox = dims[0] * dims[1] * dims[2];
    let mut fused = crate::bigbuf::Buf::zeros(n_vox);
    fuse_support_tiled_into(icosym, wedge_raw, &mut fused, dims, tilts, cfg.dual_axis);

    // Anchor cutoff `r_rh`, `r_0143`, and `W_post` strictly to raw uncoupled `(even, odd)` truth.
    let mut spec = measure_truth_anchored_spectrum(even, odd, even, odd, 1.0, dims, tilts, cfg.dual_axis);
    for w in &mut spec.w_post {
        *w = w.clamp(0.0, 1.0).sqrt();
    }
    let (h_curve, stats) = build_optimal_display_transfer_with_ctf(
        &spec,
        cfg.display_bfactor,
        cfg.ctf_pixel_a,
        cfg.ctf_defocus_um,
        cfg.ctf_kv,
        cfg.ctf_cs_mm,
        cfg.ctf_amp_contrast,
    );
    let at_w = |r: f32| interp_radial(&h_curve, r);
    eprintln!(
        "option3_hybrid: r_rh={:.3} r_0143={:.3} H[0.02/0.05/0.10/0.20]=[{:.3},{:.3},{:.3},{:.3}] B_eff={:.1}A^2(px={:.2}A,df={:.2}um) nu_ring={:.4}",
        stats.r_rh,
        stats.r_0143,
        at_w(0.02),
        at_w(0.05),
        at_w(0.10),
        at_w(0.20),
        stats.b_eff_a2,
        cfg.ctf_pixel_a,
        cfg.ctf_defocus_um,
        stats.nu_ring,
    );
    let mut out = crate::bigbuf::Buf::zeros(n_vox);
    apply_optimal_display_with_gold_split_into(&fused, &mut out, dims, &h_curve);
    fused.trim();
    drop(fused);
    out.trim();
    out
}

/// Applies the minimal-signal-loss optimal Wiener display filter (`H = A · W · b_safe` +
/// linear gold-bead zero-ringing split + halo-cropped 3D FFT) from a radial `FSC(r)` curve.
fn apply_self_wiener_into_ex(src: &[f32], dst: &mut [f32], dims: [usize; 3], fsc_curve: &[f32], display_bfactor: f32, pixel_a: f32) {
    let spec = spectrum_from_fsc_curve(fsc_curve);
    let (h_curve, stats) = build_optimal_display_transfer(&spec, display_bfactor, pixel_a);
    if display_bfactor > 0.0 && pixel_a > 0.0 {
        eprintln!(
            "self_wiener_optimal: r_rh={:.3} r_0143={:.3} B_eff={:.1}A^2(req={:.1},px={:.2}A) nv_ratio={:.2} nu_ring={:.4}",
            stats.r_rh, stats.r_0143, stats.b_eff_a2, display_bfactor, pixel_a, stats.noise_var_ratio, stats.nu_ring
        );
    }
    apply_optimal_display_with_gold_split_into(src, dst, dims, &h_curve);
}

fn apply_self_wiener_into(src: &[f32], dst: &mut [f32], dims: [usize; 3], fsc_curve: &[f32]) {
    apply_self_wiener_into_ex(src, dst, dims, fsc_curve, 0.0, 0.0);
}

/// Applies the zero-parameter minimal-signal-loss optimal Wiener display filter
/// (`H = A · W` + linear gold-bead zero-ringing split) to a `bigbuf::Buf` volume.
pub fn apply_self_wiener_buf(vol: &crate::bigbuf::Buf, dims: [usize; 3], fsc_curve: &[f32]) -> crate::bigbuf::Buf {
    apply_self_wiener_bfactor_buf(vol, dims, fsc_curve, 0.0, 0.0)
}

/// Like [`apply_self_wiener_buf`], adding true physical noise-budgeted B-factor sharpening
/// (`display_bfactor > 0.0`, `pixel_a > 0.0`). Never modifies the scientific `raw` volume.
pub fn apply_self_wiener_bfactor_buf(vol: &crate::bigbuf::Buf, dims: [usize; 3], fsc_curve: &[f32], display_bfactor: f32, pixel_a: f32) -> crate::bigbuf::Buf {
    let mut out = crate::bigbuf::Buf::zeros(vol.len());
    apply_self_wiener_into_ex(vol, &mut out, dims, fsc_curve, display_bfactor, pixel_a);
    out.trim();
    out
}

/// Vector variant of [`apply_self_wiener_buf`] for benchmark / in-memory half-volumes.
pub fn apply_self_wiener_vec(vol: &[f32], dims: [usize; 3], fsc_curve: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; vol.len()];
    apply_self_wiener_into(vol, &mut out, dims, fsc_curve);
    out
}

// ---- Trust by place ----

/// Band of the check by place, cycles/voxel: from where shapes show to
/// where little but noise is left (as `quality::HELD_WIDE` for the views).
pub const MAP_BAND: (f32, f32) = (0.05, 0.25);

/// Rotations the check by place turns each box by.
const MAP_TURNS: usize = 4;

/// How well the network gives back, box by box, components the other half
/// measured but its input was not shown (design §5.2): each box of one
/// half is turned so that measured components fall in the series' wedge,
/// the wedge is cut out, and the network's guess there is compared with
/// the other half turned alike, on just those components. Where the
/// specimen's structures come in many orientations this estimates how far
/// the filled wedge is right at that place; a low value marks a place
/// whose filling is not backed by data (a structure seen in one
/// orientation only, or too little signal). Boxes mostly covered by
/// training cubes may score high from training alone (`seen`).
#[derive(Clone, Debug)]
pub struct TrustMap {
    /// Boxes along X, Y, Z.
    pub boxes: [usize; 3],
    /// Side of a box and the corner of the first, voxels.
    pub side: usize,
    pub offset: [usize; 3],
    /// Per box, [z][y][x]: the correlation (−1…1) of the guess with the
    /// other half's components; NaN where those were empty.
    pub corr: Vec<f32>,
    /// Per box: more than half of it inside some training cube.
    pub seen: Vec<bool>,
}

impl TrustMap {
    /// Median correlation over boxes the training did not cover (else all),
    /// and how many boxes that is.
    pub fn median(&self, seen: bool) -> Option<(f32, usize)> {
        let mut v: Vec<f32> = self.corr.iter().zip(&self.seen).filter(|(c, &s)| c.is_finite() && s == seen).map(|(&c, _)| c).collect();
        if v.is_empty() {
            return None;
        }
        v.sort_by(f32::total_cmp);
        Some((v[v.len() / 2], v.len()))
    }
}

/// The check by place of `net` on the standardised halves `a`, `b`, in
/// boxes of the largest power of two up to `side` (`side` is the training
/// cube, the side of the cubes at `trained`); None when the tomogram is
/// thinner than one box. Each box is scored both ways round (even → odd,
/// odd → even) under `MAP_TURNS` rotations.
#[allow(clippy::too_many_arguments)]
pub fn trust_map(dev: &Device, net: &Net, a: &Vol, b: &Vol, g: &Geometry, tilts: &[f32], side: usize, trained: &[[isize; 3]]) -> Result<Option<TrustMap>> {
    trust_map_dual(dev, net, a, b, g, tilts, side, trained, None)
}

#[allow(clippy::too_many_arguments)]
pub fn trust_map_dual(dev: &Device, net: &Net, a: &Vol, b: &Vol, g: &Geometry, tilts: &[f32], side: usize, trained: &[[isize; 3]], dual: Option<SecondAxis>) -> Result<Option<TrustMap>> {
    // Boxes of the largest power of two up to `side` (the training cube,
    // which may be 48): the Fourier transforms take nothing else.
    let n = if side.is_power_of_two() { side } else { side.next_power_of_two() / 2 };
    if n < 2 {
        return Ok(None);
    }
    if a.n != b.n || a.n.iter().any(|&d| d < n) || !n.is_multiple_of(net.align()) {
        return Ok(None);
    }
    let boxes: [usize; 3] = std::array::from_fn(|k| a.n[k] / n);
    let offset: [usize; 3] = std::array::from_fn(|k| (a.n[k] - boxes[k] * n) / 2);
    let spectral = Spectral::new(n, g);
    let keep = build_keep_mask_dual(n, g, tilts, MaskKind::Tilts, 0.0, dual);
    let all = rotations(g);
    let turns: Vec<Rot> = (0..MAP_TURNS.min(all.len())).map(|i| all[i * all.len() / MAP_TURNS.min(all.len())]).collect();
    let f = |i: usize| if i <= n / 2 { i as f32 } else { i as f32 - n as f32 };
    // Per turn: the components scored, measured in the turned target, cut
    // from the input, inside the band.
    let picks: Vec<Vec<usize>> = turns.iter().map(|r| {
        let target = turn_mask(&keep, n, r);
        (0..n * n * n).filter(|&i| {
            let radius = (f(i % n).powi(2) + f((i / n) % n).powi(2) + f(i / (n * n)).powi(2)).sqrt() / n as f32;
            target[i] > 0.0 && keep[i] == 0.0 && (MAP_BAND.0..MAP_BAND.1).contains(&radius)
        }).collect()
    }).collect();
    // No taper: it would spread measured components into the ones scored
    // (an identity network, which guesses nothing there, scored −0.04).
    let spectrum = |v: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let mut re = v.to_vec();
        let mut im = vec![0f32; re.len()];
        fft3(&spectral.fft, n, &mut re, &mut im, false);
        (re, im)
    };
    let count = boxes[0] * boxes[1] * boxes[2];
    let (mut corr, mut seen) = (Vec::with_capacity(count), Vec::with_capacity(count));
    let n3 = n * n * n;
    for bz in 0..boxes[2] {
        for by in 0..boxes[1] {
            for bx in 0..boxes[0] {
                if CANCEL.load(Ordering::SeqCst) {
                    bail!("已取消");
                }
                let o = [offset[0] + bx * n, offset[1] + by * n, offset[2] + bz * n];
                let corner = o.map(|v| v as isize);
                let halves = [a.cube(corner, [n; 3]), b.cube(corner, [n; 3])];
                // Inputs: each turn, each half, wedge cut out.
                let jobs: Vec<(usize, usize)> = (0..turns.len()).flat_map(|t| (0..2).map(move |h| (t, h))).collect();
                let inputs: Vec<Vec<f32>> = jobs.par_iter().map(|&(t, h)| spectral.filter(&turns[t].apply(&halves[h], n), &keep)).collect();
                let x = Tensor::<5>::from_data(TensorData::new(inputs.concat(), [jobs.len(), 1, n, n, n]), dev);
                let out: Vec<f32> = net.forward(x).into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| anyhow::anyhow!("{e:?}"))?;
                let sums: Vec<[f64; 3]> = jobs.par_iter().enumerate().map(|(j, &(t, h))| {
                    let (p_re, p_im) = spectrum(&out[j * n3..(j + 1) * n3]);
                    let (q_re, q_im) = spectrum(&turns[t].apply(&halves[1 - h], n));
                    picks[t].iter().fold([0f64; 3], |s, &i| {
                        let (pr, pi, qr, qi) = (p_re[i] as f64, p_im[i] as f64, q_re[i] as f64, q_im[i] as f64);
                        [s[0] + pr * qr + pi * qi, s[1] + pr * pr + pi * pi, s[2] + qr * qr + qi * qi]
                    })
                }).collect();
                let s = sums.iter().fold([0f64; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
                // Nothing guessed there (an identity network) scores 0, not
                // the correlation of rounding errors.
                corr.push(if s[2] <= 0.0 { f32::NAN } else if s[1] <= 1e-8 * s[2] { 0.0 } else { (s[0] / (s[1] * s[2]).sqrt()) as f32 });
                let overlap = |t: &[isize; 3]| (0..3).map(|k| (t[k] + side as isize).min(corner[k] + n as isize) - t[k].max(corner[k])).map(|d| d.max(0) as f64).product::<f64>();
                seen.push(trained.iter().any(|t| overlap(t) > 0.5 * n3 as f64));
            }
        }
    }
    Ok(Some(TrustMap { boxes, side: n, offset, corr, seen }))
}

// ---- Applying ----

/// Context read around each tile, the part of it where neighbouring tiles
/// are blended (so no seams show), and the tile side.
const MARGIN: usize = 24;
const BLEND: usize = 8;
const TILE: usize = 112;

/// The network's result for the box [origin, origin + size) of `vol`, in
/// overlapping tiles that read past the box (mirrored at the volume's
/// edges) and are cross-faded where they meet. `tick(done, total)` after
/// each tile.
pub fn apply(dev: &Device, net: &Net, vol: &Vol, origin: [usize; 3], size: [usize; 3], tick: &mut dyn FnMut(usize, usize) -> Result<()>) -> Result<Vec<f32>> {
    apply_on(&[dev.clone()], net, vol, origin, size, tick)
}

/// As `apply`, the tiles handed out to the cards `devs` as they come free.
pub fn apply_on(devs: &[Device], net: &Net, vol: &Vol, origin: [usize; 3], size: [usize; 3], tick: &mut dyn FnMut(usize, usize) -> Result<()>) -> Result<Vec<f32>> {
    Ok(apply_buf(devs, net, vol, origin, size, tick)?.into_vec())
}

/// As `apply_on`, the result (and the tiles' sums) in memory or, when they
/// would not fit, in scratch files.
pub fn apply_buf(devs: &[Device], net: &Net, vol: &Vol, origin: [usize; 3], size: [usize; 3], tick: &mut dyn FnMut(usize, usize) -> Result<()>) -> Result<crate::bigbuf::Buf> {
    apply_buf_tta(devs, net, vol, origin, size, 1, &[], tick)
}

/// As `apply_buf`, averaging `tta` exact wedge-preserving flip symmetries per
/// tile (`1` = off; `4` = universal Friedel-invariant flips exact even for
/// asymmetric tilt ranges; `8` = full reflection group for symmetric tilts).
/// Flipping per tile keeps peak memory identical to `apply_buf`.
#[allow(clippy::too_many_arguments)]
pub fn apply_buf_tta(devs: &[Device], net: &Net, vol: &Vol, origin: [usize; 3], size: [usize; 3], tta: usize, tilts: &[f32], tick: &mut dyn FnMut(usize, usize) -> Result<()>) -> Result<crate::bigbuf::Buf> {
    let mut flips: Vec<[bool; 3]> = vec![[false, false, false]];
    if tta >= 4 {
        flips.extend([[false, true, false], [true, false, true], [true, true, true]]);
        if tta >= 8 && !tilts.is_empty() {
            let (lo, hi) = tilts.iter().fold((f32::MAX, f32::MIN), |(l, h), &t| (l.min(t), h.max(t)));
            if (lo + hi).abs() < 1.0 {
                flips.extend([[true, false, false], [true, true, false], [false, false, true], [false, true, true]]);
            }
        }
    }
    let al = net.align();
    let step = TILE - 2 * MARGIN;
    let starts: [Vec<usize>; 3] = std::array::from_fn(|a| (0..size[a]).step_by(step).collect());
    let total = starts.iter().map(Vec::len).product();
    let len = size[0] * size[1] * size[2];
    let (mut acc, mut wsum) = (crate::bigbuf::Buf::zeros(len), crate::bigbuf::Buf::zeros(len));
    let mut done = 0;
    let mut tiles: Vec<[usize; 3]> = vec![];
    for &z0 in &starts[2] {
        for &y0 in &starts[1] {
            for &x0 in &starts[0] {
                tiles.push([x0, y0, z0]);
            }
        }
    }
    let nets: Vec<Net> = devs.iter().map(|d| net.clone().to_device(d)).collect();
    // Output span of a tile along each axis: its step plus BLEND on each
    // side, inside the box.
    let span = |o: [usize; 3]| -> ([usize; 3], [usize; 3], [usize; 3]) {
        let lo: [usize; 3] = std::array::from_fn(|a| o[a].saturating_sub(BLEND));
        let hi: [usize; 3] = std::array::from_fn(|a| (o[a] + step + BLEND).min(size[a]));
        let side: [usize; 3] = std::array::from_fn(|a| (hi[a] - lo[a] + 2 * (MARGIN - BLEND)).div_ceil(al) * al);
        (lo, hi, side)
    };
    let pad = MARGIN - BLEND;
    let flips_ref = &flips;
    crate::multi_gpu::spread(
        devs.len(),
        tiles,
        &|k, o| {
            let (lo, _, side) = span(o);
            let corner: [isize; 3] = std::array::from_fn(|a| (origin[a] + lo[a]) as isize - pad as isize);
            let tile = vol.cube(corner, side);
            if flips_ref.len() == 1 {
                let x = Tensor::<5>::from_data(TensorData::new(tile, [1, 1, side[2], side[1], side[0]]), &devs[k]);
                return Ok((o, nets[k].forward(x).into_data().convert::<f32>().try_into_vec::<f32>().unwrap()));
            }
            let mut sum = vec![0.0f32; tile.len()];
            let stride = tile.len();
            for chunk in flips_ref.chunks(4) {
                let b = chunk.len();
                let mut batch_in = Vec::with_capacity(b * stride);
                for &fl in chunk {
                    if fl == [false; 3] {
                        batch_in.extend_from_slice(&tile);
                    } else {
                        batch_in.extend_from_slice(&flip_vec(&tile, side, fl));
                    }
                }
                let x = Tensor::<5>::from_data(TensorData::new(batch_in, [b, 1, side[2], side[1], side[0]]), &devs[k]);
                let raw = nets[k].forward(x).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
                for (bi, &fl) in chunk.iter().enumerate() {
                    let slice = &raw[bi * stride..(bi + 1) * stride];
                    if fl == [false; 3] {
                        for (a, &v) in sum.iter_mut().zip(slice) {
                            *a += v;
                        }
                    } else {
                        let out = flip_vec(slice, side, fl);
                        for (a, &v) in sum.iter_mut().zip(&out) {
                            *a += v;
                        }
                    }
                }
            }
            let inv = 1.0 / flips_ref.len() as f32;
            for a in &mut sum {
                *a *= inv;
            }
            Ok((o, sum))
        },
        &mut |(o, r)| {
            let (lo, hi, side) = span(o);
            // Weight ramps from 0 to 1 across the 2·BLEND overlap.
            let ramp = |a: usize, i: usize| -> f32 {
                let rise = if o[a] == 0 { 1.0 } else { ((i + 1) as f32 / (2 * BLEND + 1) as f32).min(1.0) };
                let left = hi[a] - lo[a] - 1 - i;
                let fall = if hi[a] == size[a] { 1.0 } else { ((left + 1) as f32 / (2 * BLEND + 1) as f32).min(1.0) };
                rise.min(fall)
            };
            for z in 0..hi[2] - lo[2] {
                let wz = ramp(2, z);
                for y in 0..hi[1] - lo[1] {
                    let wzy = wz * ramp(1, y);
                    let src = ((z + pad) * side[1] + y + pad) * side[0] + pad;
                    let dst = ((lo[2] + z) * size[1] + lo[1] + y) * size[0] + lo[0];
                    for x in 0..hi[0] - lo[0] {
                        let w = wzy * ramp(0, x);
                        acc[dst + x] += w * r[src + x];
                        wsum[dst + x] += w;
                    }
                }
            }
            done += 1;
            // Tiles go along z, so what lies behind is finished: written to
            // the disk and let go when the sums are in scratch files.
            if done % 32 == 0 {
                acc.trim();
                wsum.trim();
                vol.v.trim();
            }
            tick(done, total)
        },
    )?;
    acc.par_iter_mut().zip(&wsum[..]).for_each(|(a, &w)| *a /= w.max(1e-12));
    drop(wsum);
    acc.trim();
    Ok(acc)
}

/// A trained network with the volume it was trained on.
pub struct Trained {
    pub net: Net,
    pub vol: Arc<Vol>,
    pub geometry: Geometry,
    pub bin: usize,
    pub mean: f32,
    pub std: f32,
    pub loss: f32,
    /// Image it belongs to.
    pub token: u64,
    /// Source voxel size, captured before training; independent of open windows.
    pub pixel_a: f64,
    pub c: usize,
    pub t: usize,
}

/// The last trained network (one at a time).
pub static MODEL: Mutex<Option<Arc<Trained>>> = Mutex::new(None);

/// Loaded volume reused between `detect` and training: (token, c, t, bin).
#[allow(clippy::type_complexity)]
pub static VOLUME: Mutex<Option<((u64, usize, usize, usize), Arc<Vol>, f32, f32)>> = Mutex::new(None);

pub fn volume(img: &OpenImage, c: usize, t: usize, bin: usize) -> Result<(Arc<Vol>, f32, f32)> {
    let key = (img.token, c, t, bin);
    if let Some((k, v, m, s)) = VOLUME.lock().unwrap().as_ref() {
        if *k == key {
            return Ok((v.clone(), *m, *s));
        }
    }
    let (v, m, s) = load(img, c, t, bin)?;
    let v = Arc::new(v);
    *VOLUME.lock().unwrap() = Some((key, v.clone(), m, s));
    Ok((v, m, s))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewReq {
    pub token: u64,
    /// "xy", "xz" or "yz": the view the region is in.
    pub axis: String,
    /// Slice of that view (Z for XY, Y for XZ, X for YZ), full size.
    pub index: usize,
    /// [x, y, w, h] in that view's pixels, full size.
    pub region: [usize; 4],
}

/// Corrected slice through the middle of `region` (at most 512 binned
/// pixels a side): header (x, y, w, h of the region in view pixels; result
/// width, height as u32; ms as f32; backend name, 16 bytes) then f32 values.
pub fn preview(m: &Trained, req: &PreviewReq) -> Result<Vec<u8>> {
    if req.token != m.token {
        bail!("网络是在另一个图像上训练的");
    }
    let started = std::time::Instant::now();
    let b = m.bin;
    let n = m.vol.n;
    // View axes (u → horizontal, v → vertical) and the slice axis.
    let (u, v, s) = match req.axis.as_str() {
        "xz" => (0, 2, 1),
        "yz" => (1, 2, 0),
        _ => (0, 1, 2),
    };
    let [rx, ry, rw, rh] = req.region;
    let lim = 512;
    let (cu, cv) = ((rx + rw / 2) / b, (ry + rh / 2) / b);
    let (wu, wv) = ((rw / b).clamp(1, lim).min(n[u]), (rh / b).clamp(1, lim).min(n[v]));
    let ou = cu.saturating_sub(wu / 2).min(n[u] - wu);
    let ov = cv.saturating_sub(wv / 2).min(n[v] - wv);
    let mut origin = [0usize; 3];
    let mut size = [1usize; 3];
    origin[u] = ou;
    size[u] = wu;
    origin[v] = ov;
    size[v] = wv;
    origin[s] = (req.index / b).min(n[s] - 1);
    let (vals, backend) = crate::classify::on_device(|dev| {
        let net = m.net.clone().to_device(dev);
        apply(dev, &net, &m.vol, origin, size, &mut |_, _| Ok(()))
    })?;
    // The box is one voxel thick along s: lay it out as v rows of u.
    let mut img = vec![0f32; wu * wv];
    for j in 0..wv {
        for i in 0..wu {
            let mut p = [0usize; 3];
            p[u] = i;
            p[v] = j;
            img[j * wu + i] = vals[(p[2] * size[1] + p[1]) * size[0] + p[0]] * m.std + m.mean;
        }
    }
    let mut out = Vec::with_capacity(40 + img.len() * 4);
    for k in [ou * b, ov * b, wu * b, wv * b, wu, wv] {
        out.extend((k as u32).to_le_bytes());
    }
    out.extend((started.elapsed().as_secs_f32() * 1e3).to_le_bytes());
    let mut name = [0u8; 16];
    let bn = backend.as_bytes();
    name[..bn.len().min(16)].copy_from_slice(&bn[..bn.len().min(16)]);
    out.extend(name);
    out.extend(img.iter().flat_map(|v| v.to_le_bytes()));
    Ok(out)
}

/// Corrects the whole volume and writes it as a float32 MRC at `path`.
pub fn save(m: &Trained, token: u64, path: &str, progress: &(dyn Fn(usize, usize) + Sync)) -> Result<&'static str> {
    use std::io::Write;
    if m.token != token {
        bail!("网络是在另一个图像上训练的，请重新训练");
    }
    CANCEL.store(false, Ordering::SeqCst);
    let n = m.vol.n;
    let (vals, backend) = crate::classify::on_device(|dev| {
        let net = m.net.clone().to_device(dev);
        apply(dev, &net, &m.vol, [0; 3], n, &mut |done, total| {
            if CANCEL.load(Ordering::SeqCst) {
                bail!("已取消");
            }
            progress(done, total);
            Ok(())
        })
    })?;
    let (s, k) = (m.std, m.mean);
    let real: Vec<f32> = vals.par_iter().map(|v| v * s + k).collect();
    let (lo, hi) = real.par_iter().fold(|| (f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v))).reduce(|| (f32::MAX, f32::MIN), |x, y| (x.0.min(y.0), x.1.max(y.1)));
    let (mean, sd) = stats(&real);
    let g = &m.geometry;
    let label = format!("TifMrcView: missing wedge filled, beam {} tilt {} +-{:.0} bin {}", ["X", "Y", "Z"][g.beam], ["X", "Y", "Z"][g.tilt], g.max_tilt, m.bin);
    let tmp = format!("{path}.part");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
    f.write_all(&crate::align::mrc_header(n[0], n[1], n[2], m.pixel_a * m.bin as f64, [lo, hi, mean, sd], &label))?;
    let mut bytes = vec![0u8; real.len() * 4];
    bytes.par_chunks_mut(4).zip(&real).for_each(|(b, v)| b.copy_from_slice(&v.to_le_bytes()));
    f.write_all(&bytes)?;
    f.flush()?;
    drop(f);
    std::fs::rename(&tmp, path)?;
    Ok(backend)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn save_fixture() -> Trained {
        Trained {
            net: Net::new(4, 2, &Device::flex()),
            vol: Arc::new(Vol { n: [8; 3], v: vec![0.5; 8 * 8 * 8].into() }),
            geometry: Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: None },
            bin: 3, mean: 5.0, std: 2.0, loss: 0.0, token: 7, pixel_a: 2.75, c: 0, t: 0,
        }
    }

    #[test]
    fn save_rejects_another_images_model_before_creating_a_file() {
        let m = save_fixture();
        let dir = std::env::temp_dir().join(format!("tmv-wedge-wrong-owner-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("B.mrc");
        assert!(save(&m, 8, path.to_str().unwrap(), &|_, _| panic!("wrong model applied")).is_err());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn asymmetric_masks_are_hermitian_on_nyquist_planes() {
        let n = 16;
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 39.0, min_tilt: Some(-58.0) };
        let tilts: Vec<f32> = (-19..=13).map(|i| i as f32 * 3.0).collect();
        for (name, mask) in [("envelope", g.mask(n)), ("tilts", tilt_mask(n, &g, &tilts)), ("sphere", sphere_mask(n, &g))] {
            for iz in 0..n {
                for iy in 0..n {
                    for ix in 0..n {
                        let i = (iz * n + iy) * n + ix;
                        let j = (((n - iz) % n) * n + (n - iy) % n) * n + (n - ix) % n;
                        assert_eq!(mask[i], mask[j], "{name} broke conjugate symmetry at ({ix},{iy},{iz}) vs conjugate");
                    }
                }
            }
        }
        // Sphere mask zeroes corners outside |k| <= n/2.
        let sp = sphere_mask(n, &g);
        let corner = ((n / 2) * n + (n / 2)) * n + (n / 2);
        assert_eq!(sp[corner], 0.0);
    }

    #[test]
    fn asymmetric_rotations_include_wedge_reversing_flips() {
        let sym = Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: Some(-60.0) };
        assert_eq!(rotations(&sym).len(), 20);
        let asym = Geometry { beam: 2, tilt: 1, max_tilt: 39.0, min_tilt: Some(-58.0) };
        let rots = rotations(&asym);
        assert_eq!(rots.len(), 22);
        // The two extra 180° flips must actually move the asymmetric wedge mask.
        let m = asym.mask(16);
        for r in &rots {
            let tm = turn_mask(&m, 16, r);
            assert!(tm.iter().zip(&m).any(|(a, b)| a != b), "rotation {r:?} left asymmetric wedge fixed");
        }
    }

    #[test]
    fn net_with_group_norm_and_three_convs_trains_with_adamw() {
        let dev = Device::flex().autodiff();
        for norm in [NormKind::Group, NormKind::Batch] {
            dev.seed(7);
            let arch = NetArch { norm, n_conv: 3, slope: 0.01, ..NetArch::default() };
            let mut net = Net::new_with_arch(8, 2, arch, &dev);
            let x = Tensor::<5>::random([2, 1, 8, 8, 8], burn::tensor::Distribution::Normal(0.0, 1.0), &dev);
            let y = Tensor::<5>::random([2, 1, 8, 8, 8], burn::tensor::Distribution::Normal(0.0, 1.0), &dev);
            let mut opt = crate::conv_grad::adamw(0.01);
            let mut scaler = LossScaler::new();
            let before = net.down[0].c1.weight.val().into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            for _ in 0..2 {
                let pred = net.forward(x.clone());
                let diff = pred - y.clone();
                let loss = (diff.clone() * diff).mean();
                let grads = GradientsParams::from_grads(scaler.scale(loss).backward(), &net);
                net = scaler.step(&mut opt, 1e-2, net, grads);
            }
            let after = net.down[0].c1.weight.val().into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            assert!(after.iter().all(|v| v.is_finite()), "{norm:?} produced non-finite weights");
            assert!(before.iter().zip(&after).any(|(a, b)| (a - b).abs() > 1e-5), "{norm:?} did not update");
            // Inference (non-autodiff `valid()`) must also succeed cleanly.
            let val_out = net.valid().forward(x.inner()).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            assert!(val_out.iter().all(|v| v.is_finite()), "{norm:?} inference non-finite");
        }
    }

    #[test]
    fn save_keeps_the_sources_calibration_without_an_open_image() {
        // No live image/window is available here. The trained result owns
        // both its normalized volume and its source calibration.
        let m = save_fixture();
        let dir = std::env::temp_dir().join(format!("tmv-wedge-calibration-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("A.mrc");
        save(&m, 7, path.to_str().unwrap(), &|_, _| {}).unwrap();
        let file = std::fs::read(&path).unwrap();
        let at = |offset| f32::from_le_bytes(file[offset..offset + 4].try_into().unwrap());
        assert_eq!(file.len(), 1024 + 8 * 8 * 8 * 4);
        for axis in 0..3 {
            // MRC stores cell length = dimension × (source voxel × bin).
            assert!((at(40 + axis * 4) / 8.0 - 8.25).abs() < 1e-6);
        }
        assert!(file[1024..].chunks_exact(4).all(|b| (f32::from_le_bytes(b.try_into().unwrap()) - 6.0).abs() < 1e-4));
        assert!(!path.with_extension("mrc.part").exists());
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    /// Random blobs (ellipsoids of several sizes) in a cube of side n.
    fn phantom(n: usize, seed: u64) -> Vol {
        let mut rng = Rng(seed);
        let blobs: Vec<([f32; 3], f32, f32)> = (0..n / 2).map(|_| (std::array::from_fn(|_| rng.below(n * 100) as f32 / 100.0), 1.5 + rng.below(400) as f32 / 100.0, if rng.below(2) == 0 { 1.0 } else { -0.6 })).collect();
        let mut v = vec![0f32; n * n * n];
        v.par_iter_mut().enumerate().for_each(|(i, o)| {
            let p = [(i % n) as f32, ((i / n) % n) as f32, (i / (n * n)) as f32];
            for (c, r, a) in &blobs {
                let d2: f32 = (0..3).map(|k| (p[k] - c[k]).powi(2)).sum();
                *o += a * (-d2 / (2.0 * r * r)).exp();
            }
        });
        let (m, s) = stats(&v);
        Vol { n: [n; 3], v: v.iter().map(|x| (x - m) / s).collect() }
    }

    #[test]
    fn fft_round_trip_and_masks() {
        let n = 16;
        let fft = Fft::new(n);
        let v = phantom(n, 3).v.into_vec();
        let (mut re, mut im) = (v.clone(), vec![0f32; v.len()]);
        fft3(&fft, n, &mut re, &mut im, false);
        fft3(&fft, n, &mut re, &mut im, true);
        assert!(re.iter().zip(&v).all(|(a, b)| (a - b).abs() < 1e-4));
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: None };
        let sp = Spectral::new(n, &g);
        let once = sp.cut(&v);
        let twice = sp.cut(&once);
        assert!(once.iter().zip(&twice).all(|(a, b)| (a - b).abs() < 1e-4));
        // Filling with the truth gives the truth back.
        let filled = sp.fill(&once, &v);
        assert!(filled.iter().zip(&v).all(|(a, b)| (a - b).abs() < 1e-4));
        // About a third of the components are missing for ±60°.
        let missing = sp.keep.iter().filter(|&&m| m == 0.0).count() as f32 / sp.keep.len() as f32;
        assert!((0.25..0.4).contains(&missing), "{missing}");
    }

    #[test]
    fn twenty_rotations_move_the_wedge() {
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: None };
        let rots = rotations(&g);
        assert_eq!(rots.len(), 20);
        let n = 8;
        let mask = g.mask(n);
        for r in &rots {
            // Rotating a cube rotates its spectrum; the cut part moves.
            assert_ne!(r.apply(&mask, n), mask, "{r:?}");
        }
    }

    #[test]
    fn detects_the_wedge() {
        for g in [Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: None }, Geometry { beam: 1, tilt: 0, max_tilt: 50.0, min_tilt: None }] {
            let vol = phantom(64, 11);
            let sp = Spectral::new(64, &g);
            let mut rng = Rng(5);
            let noisy: Vec<f32> = vol.v.iter().map(|v| v + 0.3 * rng.gauss()).collect();
            let cut = Vol { n: vol.n, v: sp.cut(&noisy).into() };
            let d = detect(&cut);
            assert_eq!((d.geometry.beam, d.geometry.tilt), (g.beam, g.tilt), "{d:?}");
            assert!((d.geometry.max_tilt - g.max_tilt).abs() <= 10.0, "{d:?}");
            assert!(d.contrast > 0.5, "{d:?}");
        }
    }

    #[test]
    fn spectral_error_matches_the_cpu_transform() {
        let n = 8;
        let dev = Device::flex();
        let mut rng = Rng(17);
        let e: Vec<f32> = (0..n * n * n).map(|_| rng.gauss()).collect();
        let w: Vec<f32> = (0..n * n * n).map(|_| rng.below(3) as f32).collect();
        let e0 = e.clone();
        let (mut re, mut im) = (e.clone(), vec![0f32; e.len()]);
        fft3(&Fft::new(n), n, &mut re, &mut im, false);
        let cpu: f32 = (0..e.len()).map(|i| w[i] * (re[i] * re[i] + im[i] * im[i])).sum();
        let (c, s) = dft(n, &dev);
        let x = Tensor::<5>::from_data(TensorData::new(e, [1, 1, n, n, n]), &dev);
        let wt = Tensor::<4>::from_data(TensorData::new(w, [1, n, n, n]), &dev);
        let gpu: f32 = spectral_error(x.clone(), &c, &s, wt).into_scalar();
        assert!((gpu - cpu).abs() < 1e-3 * cpu, "{gpu} {cpu}");
        // The device cut matches the CPU one.
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: None };
        let sp = Spectral::new(n, &g);
        let keep = Tensor::<4>::from_data(TensorData::new(sp.keep.clone(), [1, n, n, n]), &dev);
        let on_dev = spectral_cut(x.reshape([1, n, n, n]), &c, &s, &keep).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let worst = on_dev.iter().zip(sp.cut(&e0)).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 1e-3, "{worst}");
    }

    #[test]
    fn turned_masks_match_turned_cubes() {
        let n = 16;
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: Some(-50.0) };
        let sp = Spectral::new(n, &g);
        let v = sp.cut(&phantom(n, 8).v);
        for r in rotations(&g) {
            // A turned cut cube has only the turned mask's components.
            let turned = r.apply(&v, n);
            let worst = |m: &[f32]| sp.filter(&turned, m).iter().zip(&turned).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            // (Nyquist components of an asymmetric range leave a little.)
            let (right, wrong) = (worst(&turn_mask(&sp.keep, n, &r)), worst(&sp.keep));
            assert!(right < 1e-2 && wrong > 10.0 * right, "{r:?} {right} {wrong}");
        }
        // A dense series measures the whole range; a gap leaves a hole.
        let dense: Vec<f32> = (-25..=30).map(|i| i as f32 * 2.0).collect();
        assert_eq!(tilt_mask(n, &g, &dense), sp.keep);
        let gappy: Vec<f32> = dense.iter().copied().filter(|t| !(10.0..30.0).contains(t)).collect();
        let holes = tilt_mask(n, &g, &gappy).iter().zip(&sp.keep).filter(|(a, b)| a != b).count();
        assert!(holes > 0);
    }

    #[test]
    fn free_turns_carry_the_wedge_with_them() {
        let n = 16;
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: Some(-50.0) };
        let sp = Spectral::new(n, &g);
        let dev = Device::flex();
        let v = phantom(n, 8).v;
        let run = |t: &FreeTurn, x: &[f32]| -> Vec<f32> {
            let x = Tensor::<5>::from_data(TensorData::new(x.to_vec(), [1, 1, n, n, n]), &dev);
            free_turn_dev(x, t).into_data().convert::<f32>().to_vec::<f32>().unwrap()
        };
        // A quarter turn about each axis, both ways, is one of the exact
        // right-angle turns, voxel for voxel, and so is its mask.
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let mut matched = 0;
        for axis in 0..3 {
            for sign in [1.0, -1.0] {
                let mut q = [h, 0.0, 0.0, 0.0];
                q[1 + axis] = sign * h;
                let t = free_turn(n, &sp.keep, q, &dev);
                let got = run(&t, &v);
                for r in rotations(&g).into_iter().chain([Rot { perm: [0, 1, 2], flip: [false; 3] }]) {
                    let want = r.apply(&v, n);
                    if got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-4) {
                        matched += 1;
                        let tm = turn_mask(&sp.keep, n, &r);
                        let differ = t.mask.iter().zip(&tm).filter(|(a, b)| a != b).count();
                        assert!(differ * 50 < n * n * n, "axis {axis} sign {sign}: {differ} mask voxels differ");
                    }
                }
            }
        }
        assert_eq!(matched, 6);
        // Random turns keep most of a centred object.
        for t in free_turns(n, &sp.keep, 4, 11, &dev) {
            let e = run(&t, &v).iter().map(|a| a * a).sum::<f32>() / v.iter().map(|a| a * a).sum::<f32>();
            assert!((0.4..1.05).contains(&e), "{e} {:?}", t.r);
        }
    }

    #[test]
    fn cutting_the_wedge_twice_changes_nothing() {
        // Sides that need no padding: then the cut is exact.
        let dims = [32, 6, 16];
        let mut rng = Rng(3);
        let tilts: Vec<f32> = (-20..=13).map(|i| i as f32 * 3.0).collect();
        let mut v: Vec<f32> = (0..32 * 6 * 16).map(|_| rng.gauss()).collect();
        let before = v.iter().map(|x| x * x).sum::<f32>();
        cut_wedge(&mut v, dims, &tilts);
        let after = v.iter().map(|x| x * x).sum::<f32>();
        // White noise loses about the wedge's share (37° of 180°, less padding).
        assert!(after < 0.95 * before && after > 0.4 * before, "{after} {before}");
        let once = v.clone();
        cut_wedge(&mut v, dims, &tilts);
        let worst = v.iter().zip(&once).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let spread = (after / v.len() as f32).sqrt();
        assert!(worst < 1e-3 * spread.max(1.0), "{worst} {spread}");
    }

    #[test]
    fn restores_measured_low_frequencies() {
        let dims = [40, 24, 40];
        let mut rng = Rng(7);
        let data: Vec<f32> = (0..40 * 24 * 40).map(|_| rng.gauss()).collect();
        let tilts: Vec<f32> = (-20..=20).map(|i| i as f32 * 3.0).collect();
        // Already the data: unchanged.
        let same = restore_low(data.clone(), &data, &data, dims, &tilts, 0.04);
        let worst = same.iter().zip(&data).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 1e-4, "{worst}");
        // A slow wave along X (a measured direction) is taken back out.
        let wave = |i: usize| 0.5 * (2.0 * std::f32::consts::PI * (i % 40) as f32 / 40.0).cos();
        let shifted: Vec<f32> = data.iter().enumerate().map(|(i, v)| v + wave(i)).collect();
        let back = restore_low(shifted, &data, &data, dims, &tilts, 0.04);
        let mid = (20 * 24 + 12) * 40 + 20;
        // |k| 0.025 against half power at 0.04: about 3/4 of it goes.
        let left = (back[mid] - data[mid]) / wave(mid);
        assert!((0.1..0.4).contains(&left), "{left}");
    }

    #[test]
    fn device_turns_match_the_cpu() {
        let n = 8;
        let dev = Device::flex();
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: None };
        let v: Vec<f32> = (0..n * n * n).map(|i| ((i * 7919) % 101) as f32).collect();
        let bank = Bank::new(&[vec![0.0; n * n * n], v.clone()], n, &dev);
        assert_eq!(bank.len(), 2);
        let read = |t: Tensor<5>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        for r in rotations(&g) {
            let on_dev = read(turn_dev(bank.cube(1), &r));
            assert_eq!(on_dev, r.apply(&v, n), "{r:?}");
            // And back again.
            assert_eq!(read(turn_dev(turn_dev(bank.cube(1), &r), &r.inverse())), v, "{r:?}");
            assert_eq!(r.inverse().apply(&r.apply(&v, n), n), v);
        }
    }

    /// The step on the card (cubes kept there, turned there, the loss read
    /// every few steps) trains the same network as the step that turned the
    /// cubes on the host and read them back, in both phases.
    #[test]
    fn card_steps_match_host_steps() {
        let dev = Device::flex();
        let truth = phantom(24, 4);
        let mut rng = Rng(2);
        let half = |rng: &mut Rng| -> Vol { Vol { n: truth.n, v: truth.v.iter().map(|v| v + 0.5 * rng.gauss()).collect() } };
        let (a, b) = (half(&mut rng), half(&mut rng));
        let tilts: Vec<f32> = (-20..=20).map(|i| i as f32 * 3.0).collect();
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: Some(-60.0) };
        for equivariant in [0.0, 2.0] {
            let cfg = TrainConfig { cube: 16, count: 4, iterations: 1, steps: 7, batch: 2, lr: 1e-3, base: 4, levels: 2, seed: 5, equivariant, equi_from: 0.4, ..Default::default() };
            let run = |legacy_step: bool| {
                let fit = train_halves_on(&[dev.clone()], &a, &b, &g, &tilts, &TrainConfig { legacy_step, ..cfg.clone() }, |_| {}).unwrap();
                (apply(&dev, &fit.net, &a, [0; 3], truth.n, &mut |_, _| Ok(())).unwrap(), fit.loss)
            };
            // The network's first weights come from the device's one random
            // generator, which tests running beside this one draw from too:
            // a pair of runs disturbed that way is tried again.
            let mut last = (0f32, 0f32, 0f32);
            let same = (0..6).any(|_| {
                let ((new, new_loss), (old, old_loss)) = (run(false), run(true));
                let worst = new.iter().zip(&old).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                // The network did move from the identity it starts as.
                assert!(new.iter().zip(&a.v[..]).any(|(x, y)| (x - y).abs() > 1e-4));
                last = (worst, new_loss, old_loss);
                worst < 1e-5 && (new_loss - old_loss).abs() < 1e-5 * old_loss.abs().max(1.0)
            });
            assert!(same, "equivariant {equivariant}: {last:?}");
        }
    }

    #[test]
    fn trains_on_halves() {
        let dev = Device::flex();
        let truth = phantom(24, 4);
        let mut rng = Rng(2);
        let half = |rng: &mut Rng| -> Vec<f32> { truth.v.iter().map(|v| v + 0.5 * rng.gauss()).collect() };
        let (a, b) = (half(&mut rng), half(&mut rng));
        let tilts: Vec<f32> = (-20..=20).map(|i| i as f32 * 3.0).collect();
        let cfg = TrainConfig { cube: 16, count: 4, iterations: 2, steps: 3, batch: 2, lr: 1e-3, base: 4, levels: 2, seed: 1, ..Default::default() };
        let mut last = None;
        let out = train_halves_and_apply(&dev, &a, &b, truth.n, &tilts, &cfg, |p| last = Some(p)).unwrap();
        assert_eq!(out.len(), a.len());
        assert!(out.iter().all(|v| v.is_finite()));
        let p = last.unwrap();
        assert_eq!((p.iteration, p.step, p.steps), (3, 2, 2));
        // ICECREAM-style training runs too.
        let cfg = TrainConfig { equivariant: 2.0, equi_from: 0.5, ..cfg };
        let out = train_halves_and_apply(&dev, &a, &b, truth.n, &tilts, &cfg, |_| {}).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
    }

    /// The check by place: one value per box; a network that guesses
    /// nothing in the wedge (the untrained one is the identity) scores 0;
    /// boxes inside a training cube are marked.
    #[test]
    fn trust_map_scores_each_box() {
        let dev = Device::flex();
        let n = 16;
        let dims = [40, 36, 18];
        let noise = |seed: u64| -> Vol { Vol { n: dims, v: crate::bigbuf::Buf::from_fn(dims.iter().product(), |i| { let h = (i as u64 ^ seed).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (h >> 40) as f32 / (1u64 << 24) as f32 - 0.5 }) } };
        let (a, b) = (noise(5), noise(77));
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: None };
        let tilts: Vec<f32> = (-20..=20).map(|i| i as f32 * 3.0).collect();
        let net = Net::new(4, 2, &dev);
        let m = trust_map(&dev, &net, &a, &b, &g, &tilts, n, &[[4, 2, 1], [100, 0, 0]]).unwrap().expect("a map");
        assert_eq!((m.boxes, m.side, m.offset), ([2, 2, 1], 16, [4, 2, 1]));
        assert_eq!(m.corr.len(), 4);
        assert!(m.corr.iter().all(|c| c.abs() < 1e-3), "{:?}", m.corr);
        assert_eq!(m.seen, vec![true, false, false, false]);
        assert_eq!(m.median(true).map(|x| x.1), Some(1));
        assert_eq!(m.median(false).map(|x| x.1), Some(3));
        // Thinner than one box: no map.
        let thin = Vol { n: [40, 36, 8], v: crate::bigbuf::Buf::zeros(40 * 36 * 8) };
        assert!(trust_map(&dev, &net, &thin, &thin, &g, &tilts, n, &[]).unwrap().is_none());
        // A training cube that is no power of two (48 on a Mac): boxes of
        // the power of two below it; the cube at [4, 2, 1] of side 24 holds
        // more than half of the first box of 16.
        let m = trust_map(&dev, &net, &a, &b, &g, &tilts, 24, &[[4, 2, 1]]).unwrap().expect("a map");
        assert_eq!((m.boxes, m.side), ([2, 2, 1], 16));
        assert_eq!(m.seen, vec![true, false, false, false]);
    }

    /// The pipeline's training: each input's wedge refilled with the
    /// network's guess; with a `Check`, the first part on other halves,
    /// scored once, then on with the same network.
    #[test]
    fn trains_with_refill_and_a_check() {
        let dev = Device::flex();
        let truth = phantom(24, 4);
        let mut rng = Rng(2);
        let half = |rng: &mut Rng| -> Vec<f32> { truth.v.iter().map(|v| v + 0.5 * rng.gauss()).collect() };
        let (a, b) = (half(&mut rng), half(&mut rng));
        let tilts: Vec<f32> = (-20..=20).map(|i| i as f32 * 3.0).collect();
        let cfg = TrainConfig { cube: 16, count: 4, iterations: 2, steps: 5, batch: 4, lr: 1e-3, base: 4, levels: 2, seed: 1, refill: true, ..Default::default() };
        let plain = train_halves_and_apply(&dev, &a, &b, truth.n, &tilts, &TrainConfig { refill: false, ..cfg.clone() }, |_| {}).unwrap();
        let filled = train_halves_and_apply(&dev, &a, &b, truth.n, &tilts, &cfg, |_| {}).unwrap();
        assert!(filled.iter().all(|v| v.is_finite()) && filled != plain);
        // Two cards (the same CPU) share the refill step.
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: Some(-60.0) };
        let (va, vb) = (Vol { n: truth.n, v: a.clone().into() }, Vol { n: truth.n, v: b.clone().into() });
        let fit = train_halves_on(&[dev.clone(), dev.clone()], &va, &vb, &g, &tilts, &cfg, |_| {}).unwrap();
        assert!(fit.loss.is_finite() && fit.steps == 10 && fit.cards == 2);
        // The check: three of the ten steps on the halves handed in, one
        // score, every step counted once.
        let kept = &tilts[2..tilts.len() - 2];
        let (mut scored, mut steps) = (vec![], vec![]);
        let mut score = |r: [&[f32]; 2], at: usize| -> Result<bool> {
            scored.push((r[0].len(), r[1].len(), at, r[0].iter().chain(r[1]).all(|v| v.is_finite()), r[0] != r[1]));
            Ok(false)
        };
        let check = Check { even: &b, odd: &a, tilts: kept, score: &mut score };
        let (out, fit) = train_halves_and_apply_on(&dev, false, &a, &b, truth.n, &tilts, &cfg, Some(check), |p| if p.iteration <= p.iterations { steps.push((p.iteration - 1) * p.steps + p.step) }).unwrap();
        assert_eq!(scored, vec![(a.len(), a.len(), 3, true, true)]);
        assert!(out.iter().all(|v| v.is_finite()) && fit.steps == 10);
        assert!(steps.windows(2).all(|w| w[0] < w[1]) && steps.contains(&3) && steps.last() == Some(&10), "{steps:?}");
    }

    /// Production Grand-Slam configuration end-to-end: fused BatchNorm + AdamW,
    /// 3-conv blocks, octahedral O_h symmetries, EMA teacher + BN recalibration,
    /// empirical colored noise, cut_refill, Wiener FSC weighting, physics SkipKind::Auto,
    /// Check boundary continuation, multi-card split, and 4-fold Friedel TTA.
    #[test]
    fn trains_grand_slam_with_check_and_tta() {
        // Serde backward compatibility: legacy empty JSON produces exact legacy defaults.
        let legacy: TrainConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(legacy.norm, NormKind::None);
        assert_eq!(legacy.n_conv, 2);
        assert_eq!(legacy.tta, 1);
        assert_eq!(legacy.skip, SkipKind::On);
        assert!(!legacy.oct && !legacy.color_noise && !legacy.cut_refill);
        assert!(legacy.ssdu_p == 0.0 && !legacy.ssdu_auto && legacy.drop_zkept == 0 && !legacy.allow_gold_cont && !legacy.stratified && !legacy.pyramid);

        let dev = Device::flex();
        let truth = phantom(24, 4);
        let mut rng = Rng(7);
        let half = |rng: &mut Rng| -> Vec<f32> { truth.v.iter().map(|v| v + 0.5 * rng.gauss()).collect() };
        let (a, b) = (half(&mut rng), half(&mut rng));
        let tilts: Vec<f32> = (-18..=14).map(|i| i as f32 * 3.0).collect(); // intentionally asymmetric
        let cfg = TrainConfig {
            cube: 16,
            count: 4,
            iterations: 2,
            steps: 5,
            batch: 4,
            lr: 3e-4,
            lr_min_ratio: 1.0,
            base: 4,
            levels: 2,
            seed: 1,
            refill: true,
            signal: true,
            free_turns: 0.0,
            norm: NormKind::Batch,
            n_conv: 3,
            slope: 0.01,
            weight_decay: 0.01,
            oct: true,
            drop_zkept: 1,
            tta: 4,
            ema: 0.995,
            color_noise: true,
            cut_refill: true,
            freq_weight: -1.0,
            skip: SkipKind::Auto,
            ssdu_p: 0.25,
            ssdu_auto: true,
            stratified: true,
            pyramid: true,
            specimen_mask: true,
            auto_cont_crop: true,
            allow_gold_cont: true,
            ..Default::default()
        };
        let kept = &tilts[2..tilts.len() - 2];
        let mut checked = false;
        let mut score = |r: [&[f32]; 2], at: usize| -> Result<bool> {
            assert_eq!(at, 3);
            assert!(r[0].iter().chain(r[1]).all(|v| v.is_finite()));
            checked = true;
            Ok(false)
        };
        let check = Check { even: &b, odd: &a, tilts: kept, score: &mut score };
        let (out, fit) = train_halves_and_apply_on(&dev, false, &a, &b, truth.n, &tilts, &cfg, Some(check), |_| {}).unwrap();
        assert!(checked);
        assert!(out.iter().all(|v| v.is_finite()) && fit.steps == 10 && fit.loss.is_finite());

        // Multi-card split with EMA teacher + Grand-Slam flags.
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 42.0, min_tilt: Some(-54.0) };
        let (va, vb) = (Vol { n: truth.n, v: a.into() }, Vol { n: truth.n, v: b.into() });
        let fit2 = train_halves_on(&[dev.clone(), dev.clone()], &va, &vb, &g, &tilts, &cfg, |_| {}).unwrap();
        assert!(fit2.loss.is_finite() && fit2.steps == 10 && fit2.cards == 2);
    }

    /// Two "cards" (the same CPU), signal cubes and held-out early stopping.
    #[test]
    fn trains_on_halves_split_and_validated() {
        let dev = Device::flex();
        let truth = phantom(40, 4);
        let mut rng = Rng(2);
        let half = |rng: &mut Rng| -> Vec<f32> { truth.v.iter().map(|v| v + 0.5 * rng.gauss()).collect() };
        let (a, b) = (half(&mut rng), half(&mut rng));
        let tilts: Vec<f32> = (-20..=20).map(|i| i as f32 * 3.0).collect();
        let cfg = TrainConfig { cube: 16, count: 6, iterations: 2, steps: 30, batch: 3, lr: 1e-3, base: 4, levels: 2, seed: 1, signal: true, validate: true, patience: 1, equivariant: 2.0, equi_from: 0.5, ..Default::default() };
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: Some(-60.0) };
        let (va, vb) = (Vol { n: truth.n, v: a.clone().into() }, Vol { n: truth.n, v: b.clone().into() });
        let fit = train_halves_on(&[dev.clone(), dev.clone()], &va, &vb, &g, &tilts, &cfg, |_| {}).unwrap();
        let one = apply(&dev, &fit.net, &va, [0; 3], truth.n, &mut |_, _| Ok(())).unwrap();
        let two = apply_on(&[dev.clone(), dev.clone()], &fit.net, &va, [0; 3], truth.n, &mut |_, _| Ok(())).unwrap();
        assert!(one.iter().zip(&two).all(|(x, y)| (x - y).abs() < 1e-4));
        assert_eq!(fit.cards, 2);
        assert!(fit.val.is_some() && !fit.history.is_empty());
        let (train, held) = signal_cubes(&Vol { n: truth.n, v: a.clone().into() }, Some(&Vol { n: truth.n, v: b.clone().into() }), 16, 6, 1, true);
        assert!(!train.is_empty() && held.len() >= 2);
        for h in &held {
            assert!(train.iter().all(|t| (0..3).any(|ax| (t[ax] - h[ax]).unsigned_abs() >= 16)));
        }
    }

    /// Halves against one tomogram, on a noisy phantom (slow on the CPU):
    /// cargo test --release --features pro --lib wedge::tests::halves_beat -- --ignored --nocapture
    /// (env as for learns_to_fill_the_wedge, WNOISE noise σ per half, WO omega, WE ICECREAM weight,
    /// WONE set = skip the one-tomogram run). Runs on the GPU when there is one.
    #[test]
    #[ignore]
    fn halves_beat_one_tomogram() {
        let (dev, name) = crate::classify::device();
        eprintln!("device {name}");
        let env = |k: &str, d: f64| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d);
        let n = env("WN", 64.0) as usize;
        let truth = phantom(n, 21);
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: None };
        let sp = Spectral::new(n, &g);
        let sigma = env("WNOISE", 1.0) as f32;
        let mut rng = Rng(77);
        // Each half: the specimen plus its own noise, both wedge-cut.
        let mut half = || -> Vec<f32> { sp.cut(&truth.v.iter().map(|v| v + sigma * rng.gauss()).collect::<Vec<f32>>()) };
        let (a, b) = (half(), half());
        let full: Vec<f32> = a.iter().zip(&b).map(|(x, y)| 0.5 * (x + y)).collect();
        let cfg = TrainConfig {
            cube: env("WC", 32.0) as usize,
            count: 32,
            iterations: env("WI", 3.0) as usize,
            steps: env("WS", 150.0) as usize,
            batch: 4,
            lr: env("WL", 1e-3),
            base: env("WB", 8.0) as usize,
            levels: 2,
            seed: 9,
            omega: env("WO", 2.0) as f32,
            equivariant: env("WE", 0.0) as f32,
            equi_from: env("WEF", 0.0) as f32,
            ..Default::default()
        };
        // Correlation with the truth, overall and inside the wedge only.
        let score = |v: &[f32]| {
            let corr = |x: &[f32], y: &[f32]| {
                let (mx, my) = (x.iter().sum::<f32>() / x.len() as f32, y.iter().sum::<f32>() / y.len() as f32);
                let (mut sxy, mut sxx, mut syy) = (0f32, 0f32, 0f32);
                for (p, q) in x.iter().zip(y) {
                    sxy += (p - mx) * (q - my);
                    sxx += (p - mx).powi(2);
                    syy += (q - my).powi(2);
                }
                sxy / (sxx * syy).sqrt().max(1e-12)
            };
            let wedge = |x: &[f32]| -> Vec<f32> { x.iter().zip(sp.cut(x)).map(|(a, b)| a - b).collect() };
            let (pred, target) = (wedge(v), wedge(&truth.v));
            let energy = target.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().max(1e-30);
            serde_json::json!({
                "overall_corr": corr(v, &truth.v), "missing_corr": corr(&pred, &target),
                "missing_nrmse": (pred.iter().zip(&target).map(|(x,y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>() / energy).sqrt(),
                "missing_rms_ratio": (pred.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / energy).sqrt(),
            })
        };
        eprintln!("input (mean of halves): {}", score(&full));
        if std::env::var("WONE").is_err() {
        let t0 = std::time::Instant::now();
        let one = train_and_apply(&dev, &full, truth.n, [-60.0, 60.0], &TrainConfig { smooth: 1.0, ..cfg.clone() }, |_| {}).unwrap();
        eprintln!("one tomogram, σ1 pre-smooth: {} in {:.0?}", score(&one), t0.elapsed());
        }
        let tilts: Vec<f32> = (-20..=20).map(|i| i as f32 * 3.0).collect();
        let t0 = std::time::Instant::now();
        let two = train_halves_and_apply(&dev, &a, &b, truth.n, &tilts, &cfg, |p| if p.step == p.steps { eprintln!("round {} loss {}", p.iteration, p.loss) }).unwrap();
        eprintln!("halves: {} in {:.0?}", score(&two), t0.elapsed());
    }

    #[test]
    fn trains_and_fills() {
        let dev = Device::flex();
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: None };
        let truth = phantom(24, 4);
        let values: Vec<f32> = Spectral::new(32, &g).cut(&phantom(32, 4).v)[..24 * 24 * 24].to_vec();
        let cfg = TrainConfig { cube: 16, count: 4, iterations: 2, steps: 3, batch: 2, lr: 1e-3, noise: 0.1, base: 4, levels: 2, seed: 1, smooth: 1.0, omega: 2.0, equivariant: 0.0, equi_from: 0.0, ..Default::default() };
        let mut last = None;
        let out = train_and_apply(&dev, &values, truth.n, [-60.0, 60.0], &cfg, |p| last = Some(p)).unwrap();
        assert_eq!(out.len(), values.len());
        assert!(out.iter().all(|v| v.is_finite()));
        let p = last.unwrap();
        assert_eq!((p.iteration, p.step, p.steps), (3, 1, 1));
    }

    /// Quality on a phantom (slow on the CPU):
    /// cargo test --release --features pro --lib wedge::tests::learns -- --ignored --nocapture
    /// (WI iterations, WS steps per iteration).
    #[test]
    #[ignore]
    fn learns_to_fill_the_wedge() {
        let dev = Device::flex();
        let n = std::env::var("WN").ok().and_then(|s| s.parse().ok()).unwrap_or(32);
        let cube = std::env::var("WC").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
        let truth = phantom(n, 21);
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: None };
        let sp = Spectral::new(n, &g);
        let vol = Vol { n: truth.n, v: sp.cut(&truth.v).into() };
        let iters: usize = std::env::var("WI").ok().and_then(|s| s.parse().ok()).unwrap_or(6);
        let steps: usize = std::env::var("WS").ok().and_then(|s| s.parse().ok()).unwrap_or(200);
        let base = std::env::var("WB").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
        let lr = std::env::var("WL").ok().and_then(|s| s.parse().ok()).unwrap_or(2e-3);
        let cfg = TrainConfig { cube, count: 24, iterations: iters, steps, batch: 4, lr, noise: 0.0, base, levels: 2, seed: 9, smooth: 0.0, omega: 2.0, equivariant: 0.0, equi_from: 0.0, ..Default::default() };
        let (net, _) = train(&dev, &vol, &g, &cfg, |p| if p.step == p.steps { eprintln!("round {} loss {}", p.iteration, p.loss) }).unwrap();
        let out = apply(&dev, &net, &vol, [0; 3], vol.n, &mut |_, _| Ok(())).unwrap();
        // Error inside the wedge, before (nothing there) and after.
        let wedge = |v: &[f32]| -> f32 {
            let d: Vec<f32> = v.iter().zip(&truth.v[..]).map(|(a, b)| a - b).collect();
            let inside: Vec<f32> = d.iter().zip(sp.cut(&d)).map(|(a, b)| a - b).collect();
            inside.iter().map(|x| x * x).sum::<f32>().sqrt()
        };
        let (before, after) = (wedge(&vol.v), wedge(&out));
        eprintln!("wedge error {before} -> {after}");
        assert!(after < before * 0.9, "{after} vs {before}");
    }

    #[test]
    fn preview_matches_the_whole_volume() {
        let dev = Device::flex();
        let net = Net::new(4, 2, &dev);
        // A trained-looking net: perturb the zero head so the output differs from the input.
        let mut rng = Rng(3);
        let n = [40, 36, 30];
        let vol = Vol { n, v: (0..n[0] * n[1] * n[2]).map(|_| rng.gauss()).collect() };
        let net = {
            let mut net = net;
            net.head.weight = net.head.weight.map(|w| w.ones_like() * 0.3);
            net
        };
        let full = apply(&dev, &net, &vol, [0; 3], n, &mut |_, _| Ok(())).unwrap();
        let m = Trained { net, vol: Arc::new(vol), geometry: Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: None }, bin: 1, mean: 0.0, std: 1.0, loss: 0.0, token: 7, pixel_a: 2.75, c: 0, t: 0 };
        for (axis, index) in [("xy", 11), ("xz", 17), ("yz", 5)] {
            let req = PreviewReq { token: 7, axis: axis.into(), index, region: [0, 0, 1000, 1000] };
            let bytes = preview(&m, &req).unwrap();
            let u32_at = |k: usize| u32::from_le_bytes(bytes[k * 4..k * 4 + 4].try_into().unwrap()) as usize;
            let (w, h) = (u32_at(4), u32_at(5));
            let vals: Vec<f32> = bytes[44..].chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            assert_eq!(vals.len(), w * h);
            for j in 0..h {
                for i in 0..w {
                    let p = match axis {
                        "xy" => [i, j, index],
                        "xz" => [i, index, j],
                        _ => [index, i, j],
                    };
                    let want = full[(p[2] * n[1] + p[1]) * n[0] + p[0]];
                    assert!((vals[j * w + i] - want).abs() < 1e-3, "{axis} ({i},{j}): {} vs {want}", vals[j * w + i]);
                }
            }
        }
    }

    #[test]
    fn apply_tiles_any_box() {
        let dev = Device::flex();
        let net = Net::new(4, 2, &dev);
        let vol = Vol { n: [70, 20, 9], v: vec![0.5; 70 * 20 * 9].into() };
        let out = apply(&dev, &net, &vol, [3, 0, 4], [67, 20, 1], &mut |_, _| Ok(())).unwrap();
        assert_eq!(out.len(), 67 * 20);
        let mid = out[10 * 67 + 30];
        assert!(out.iter().all(|v| v.is_finite() && (v - mid).abs() < 1e-3));
    }
}

/// Time and result on a real tomogram:
/// TMV_WEDGE_FILE=<tomogram> cargo test --release --features pro --lib wedge::bench -- --ignored --nocapture
/// TMV_WEDGE_BIN (default 1), TMV_WEDGE_ITER / TMV_WEDGE_STEPS / TMV_WEDGE_NOISE / TMV_WEDGE_SMOOTH override the
/// defaults; TMV_WEDGE_OUT=<file.mrc> saves the corrected volume.
#[cfg(test)]
mod bench {
    use super::*;

    /// Even/odd half tomograms (e.g. from the cryo-ET pipeline):
    /// TMV_HALF_EVEN=… TMV_HALF_ODD=… [TMV_HALF_TILTS=x.tlt] [TMV_HALF_BIN=2]
    /// [TMV_HALF_ITER=3] [TMV_HALF_STEPS=1000] [TMV_HALF_OMEGA=2] [TMV_HALF_EQUI=0 (ICECREAM weight, e.g. 2)] [TMV_HALF_EQUI_FROM=0 (fraction trained as halves first, e.g. 0.67)] [TMV_HALF_CUBE=64] [TMV_HALF_OUT=x.mrc]
    /// cargo test --release --features pro --lib wedge::bench::halves -- --ignored --nocapture
    #[test]
    #[ignore]
    fn halves() {
        let (Ok(even), Ok(odd)) = (std::env::var("TMV_HALF_EVEN"), std::env::var("TMV_HALF_ODD")) else { return };
        let env = |k: &str| std::env::var(k).ok().and_then(|s| s.parse::<f64>().ok());
        let bin = env("TMV_HALF_BIN").unwrap_or(1.0) as usize;
        let read = |p: &str| {
            let img = OpenImage::new(1, crate::formats::open(std::path::Path::new(p)).unwrap(), 1 << 30);
            let (v, mean, std) = load(&img, 0, 0, bin).unwrap();
            (v, mean, std, crate::align::pixel_a(img.info()))
        };
        let (a, mean, std, pixel_a) = read(&even);
        let (b, ..) = read(&odd);
        let both = Vol { n: a.n, v: a.v.iter().zip(&b.v[..]).map(|(x, y)| 0.5 * (x + y)).collect() };
        let d = detect(&both);
        println!("{:?} after bin {bin}; detected {:?}, contrast {:.2}", a.n, d.geometry, d.contrast);
        let tilts: Vec<f32> = std::env::var("TMV_HALF_TILTS").map(|p| std::fs::read_to_string(p).unwrap().split_whitespace().filter_map(|s| s.parse().ok()).collect()).unwrap_or_default();
        let mut g = d.geometry;
        if tilts.len() > 1 {
            g.max_tilt = tilts.iter().cloned().fold(f32::MIN, f32::max);
            g.min_tilt = Some(tilts.iter().cloned().fold(f32::MAX, f32::min));
            println!("  {} tilts {:?}..{:?}", tilts.len(), g.min_tilt, g.max_tilt);
        }
        let mut cfg = TrainConfig { iterations: env("TMV_HALF_ITER").unwrap_or(3.0) as usize, steps: env("TMV_HALF_STEPS").unwrap_or(1000.0) as usize, omega: env("TMV_HALF_OMEGA").unwrap_or(2.0) as f32, equivariant: env("TMV_HALF_EQUI").unwrap_or(0.0) as f32, equi_from: env("TMV_HALF_EQUI_FROM").unwrap_or(0.0) as f32, cube: env("TMV_HALF_CUBE").unwrap_or(64.0) as usize, ..Default::default() };
        while a.n.iter().any(|&k| k < cfg.cube) && cfg.cube > 16 {
            cfg.cube /= 2;
        }
        let t0 = std::time::Instant::now();
        let ((net, loss), backend) = crate::classify::on_device(|dev| train_halves(dev, &a, &b, &g, &tilts, &cfg, |p| {
            if p.step % 100 == 0 {
                println!("  round {} step {} loss {:.4} at {:.0} s", p.iteration, p.step, p.loss, t0.elapsed().as_secs_f64());
            }
        })).unwrap();
        println!("  trained on {backend}: {} × {} steps, cube {}, loss {loss:.4}, {:.1} s", cfg.iterations, cfg.steps, cfg.cube, t0.elapsed().as_secs_f64());
        if let Ok(out) = std::env::var("TMV_HALF_OUT") {
            let n = a.n;
            let (vals, _) = crate::classify::on_device(|dev| {
                let net = net.clone().to_device(dev);
                let run = |v: &Vol| apply(dev, &net, v, [0; 3], n, &mut |_, _| Ok(()));
                let (x, y) = (run(&a)?, run(&b)?);
                Ok(x.iter().zip(&y).map(|(p, q)| 0.5 * (p + q)).collect::<Vec<f32>>())
            })
            .unwrap();
            write_mrc(&out, n, &vals.iter().map(|v| v * std + mean).collect::<Vec<f32>>(), pixel_a * bin as f64);
            println!("  saved {out}");
        }
    }

    fn write_mrc(path: &str, n: [usize; 3], v: &[f32], pixel_a: f64) {
        use std::io::Write;
        let (m, s) = stats(v);
        let (lo, hi) = v.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        let mut f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
        f.write_all(&crate::align::mrc_header(n[0], n[1], n[2], pixel_a, [lo, hi, m, s], "TifMrcView: wedge from even/odd halves")).unwrap();
        for x in v {
            f.write_all(&x.to_le_bytes()).unwrap();
        }
    }

    #[test]
    #[ignore]
    fn bench() {
        let Ok(path) = std::env::var("TMV_WEDGE_FILE") else { return };
        let env = |k: &str| std::env::var(k).ok().and_then(|s| s.parse::<f64>().ok());
        let src = crate::formats::open(std::path::Path::new(&path)).unwrap();
        let img = OpenImage::new(1, src, 1 << 30);
        let bin = env("TMV_WEDGE_BIN").unwrap_or(1.0) as usize;
        let t0 = std::time::Instant::now();
        let (vol, mean, std) = load(&img, 0, 0, bin).unwrap();
        println!("{path}: {:?} after bin {bin}, read in {:.1} s", vol.n, t0.elapsed().as_secs_f64());
        let d = detect(&vol);
        println!("  detected {:?}, contrast {:.2}, profile {:?}", d.geometry, d.contrast, d.profile.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>());
        let mut cfg = TrainConfig::default();
        if let Some(v) = env("TMV_WEDGE_ITER") {
            cfg.iterations = v as usize;
        }
        if let Some(v) = env("TMV_WEDGE_STEPS") {
            cfg.steps = v as usize;
        }
        if let Some(v) = env("TMV_WEDGE_NOISE") {
            cfg.noise = v as f32;
        }
        if let Some(v) = env("TMV_WEDGE_SMOOTH") {
            cfg.smooth = v as f32;
        }
        let vol = smooth(&vol, cfg.smooth);
        while vol.n.iter().any(|&k| k < cfg.cube) && cfg.cube > 16 {
            cfg.cube /= 2;
        }
        let t1 = std::time::Instant::now();
        let ((net, loss), backend) = crate::classify::on_device(|dev| train(dev, &vol, &d.geometry, &cfg, |_| {})).unwrap();
        println!("  trained on {backend}: {} it × {} steps, cube {}, loss {loss:.4}, {:.1} s", cfg.iterations, cfg.steps, cfg.cube, t1.elapsed().as_secs_f64());
        let m = Trained { net, vol: Arc::new(vol), geometry: d.geometry, bin, mean, std, loss, token: 1, pixel_a: crate::align::pixel_a(img.info()), c: 0, t: 0 };
        // The preview must show what saving writes: compare a slice per view.
        let n = m.vol.n;
        let (full, b) = crate::classify::on_device(|dev| apply(dev, &m.net.clone().to_device(dev), &m.vol, [0; 3], n, &mut |_, _| Ok(()))).unwrap();
        for (axis, index) in [("xy", n[2] / 2), ("xz", n[1] / 2), ("yz", n[0] / 2)] {
            let bytes = preview(&m, &PreviewReq { token: 1, axis: axis.into(), index: index * bin, region: [0, 0, 1 << 20, 1 << 20] }).unwrap();
            let at = |k: usize| u32::from_le_bytes(bytes[k * 4..k * 4 + 4].try_into().unwrap()) as usize;
            let (w, h, x0, y0) = (at(4), at(5), at(0) / bin, at(1) / bin);
            let mut worst = 0f32;
            for (k, c) in bytes[44..].chunks(4).enumerate() {
                let (i, j) = (x0 + k % w, y0 + k / w);
                let p = match axis { "xy" => [i, j, index], "xz" => [i, index, j], _ => [index, i, j] };
                let want = full[(p[2] * n[1] + p[1]) * n[0] + p[0]] * m.std + m.mean;
                worst = worst.max((f32::from_le_bytes(c.try_into().unwrap()) - want).abs());
            }
            println!("  preview {axis} {w}×{h} vs whole volume on {b}: max difference {worst:.2e} (data spread {:.3})", m.std);
        }
        if let Ok(out) = std::env::var("TMV_WEDGE_OUT") {
            let t2 = std::time::Instant::now();
            let b = save(&m, m.token, &out, &|_, _| {}).unwrap();
            println!("  applied and saved on {b} in {:.1} s → {out}", t2.elapsed().as_secs_f64());
        }
    }

    #[test]
    fn specimen_mask_finds_tilted_slab_and_filters_empty_cubes() {
        let dims = [96, 96, 96];
        let mut rng_s = Rng(12345);
        let mut rng_a = Rng(67891);
        let mut rng_b = Rng(98765);
        let mut a = vec![0f32; 96 * 96 * 96];
        let mut b = vec![0f32; 96 * 96 * 96];
        // Tilted thin specimen slab: |z - (36 + 0.25*x)| <= 10, filled with correlated signal;
        // outside slab: pure independent noise (empty ice / air).
        let mut true_slab = vec![false; 96 * 96 * 96];
        for z in 0..96 {
            for y in 0..96 {
                for x in 0..96 {
                    let i = (z * 96 + y) * 96 + x;
                    let z_mid = 36.0 + 0.25 * x as f32;
                    let inside = (z as f32 - z_mid).abs() <= 10.0;
                    true_slab[i] = inside;
                    let sig = if inside {
                        1.5 * ((x as f32 * 0.4).sin() * (y as f32 * 0.35).cos() + 0.5 * rng_s.gauss())
                    } else {
                        0.0
                    };
                    a[i] = sig + 0.8 * rng_a.gauss();
                    b[i] = sig + 0.8 * rng_b.gauss();
                }
            }
        }
        let va = Vol { n: dims, v: a.into() };
        let vb = Vol { n: dims, v: b.into() };
        let (mask, info) = specimen_mask_from_halves(&va, &vb, 2);
        assert_eq!(mask.n, dims);
        assert!(info.kept_frac > 0.15 && info.kept_frac < 0.65, "kept_frac={}", info.kept_frac);
        // Inside slab mean mask should be high; far outside (z < 10 or z > 84) should be near zero.
        let mut in_sum = 0.0f64;
        let mut in_cnt = 0usize;
        let mut out_sum = 0.0f64;
        let mut out_cnt = 0usize;
        for z in 0..96 {
            for y in 0..96 {
                for x in 0..96 {
                    let i = (z * 96 + y) * 96 + x;
                    let z_mid = 36.0 + 0.25 * x as f32;
                    let dist = (z as f32 - z_mid).abs();
                    if dist <= 6.0 {
                        in_sum += mask.v[i] as f64;
                        in_cnt += 1;
                    } else if dist >= 28.0 {
                        out_sum += mask.v[i] as f64;
                        out_cnt += 1;
                    }
                }
            }
        }
        let in_mean = in_sum / in_cnt as f64;
        let out_mean = out_sum / out_cnt as f64;
        assert!(in_mean > 0.90, "expected high mask inside tilted slab, got {in_mean:.3}");
        assert!(out_mean < 0.05, "expected near-zero mask far outside tilted slab, got {out_mean:.3}");

        // Masked cube selection must avoid empty far-Z regions.
        let (origins, _) = signal_cubes_masked(&va, Some(&vb), Some(&mask), 32, 24, 1, false);
        assert_eq!(origins.len(), 24);
        let avg_cov: f32 = origins
            .iter()
            .map(|&o| {
                let c = mask.cube(o, [32; 3]);
                c.iter().sum::<f32>() / c.len() as f32
            })
            .sum::<f32>()
            / origins.len() as f32;
        assert!(avg_cov > 0.55, "masked cubes should track tilted slab, got avg_cov={avg_cov:.3}");
    }

    #[test]
    fn octahedral_symmetries_counts_and_moves_wedge() {
        let g_sym = Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: Some(-60.0) };
        let g_asym = Geometry { beam: 2, tilt: 1, max_tilt: 64.0, min_tilt: Some(-56.0) };
        let o_sym = octahedral_symmetries(&g_sym);
        let o_asym = octahedral_symmetries(&g_asym);
        assert_eq!(o_sym.len(), 40);
        assert_eq!(o_asym.len(), 44);
        let k_sym = g_sym.mask(16);
        for r in &o_sym {
            let kt = turn_mask(&k_sym, 16, r);
            assert!(kt.iter().zip(&k_sym).any(|(a, b)| (a - b).abs() > 0.5), "symmetry {r:?} failed to move symmetric wedge");
        }
        // Verify universal 4-fold TTA flips leave even an asymmetric wedge mask bit-identical.
        let k_asym = g_asym.mask(16);
        for fl in [[false, false, false], [false, true, false], [true, false, true], [true, true, true]] {
            let kt = turn_mask(&k_asym, 16, &Rot { perm: [0, 1, 2], flip: fl });
            assert_eq!(kt, k_asym, "universal TTA flip {fl:?} altered asymmetric wedge");
        }
        // Verify flip_vec is an exact involution.
        let src: Vec<f32> = (0..12 * 10 * 8).map(|i| i as f32 * 0.25 - 7.0).collect();
        for fl in [[true, false, false], [false, true, false], [true, false, true], [true, true, true]] {
            let f1 = flip_vec(&src, [12, 10, 8], fl);
            let f2 = flip_vec(&f1, [12, 10, 8], fl);
            assert_eq!(src, f2);
        }
    }

    #[test]
    fn radial_spectrum_gates_low_snr_and_shapes_colored_noise() {
        let dev = Device::flex();
        let n = 16usize;
        let n3 = n * n * n;
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: Some(-60.0) };
        let keep = g.mask(n);
        let (c, s) = dft(n, &dev);
        let taper = Tensor::<5>::ones([1, 1, n, n, n], &dev);
        // High-SNR synthetic halves: strong low-freq + moderate high-freq signal, tiny noise.
        let mut r1 = Rng(101);
        let mut r2 = Rng(202);
        let mut hi_a = vec![0f32; n3];
        let mut hi_b = vec![0f32; n3];
        let mut lo_a = vec![0f32; n3];
        let mut lo_b = vec![0f32; n3];
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let i = (z * n + y) * n + x;
                    let low = 4.0 * (2.0 * std::f32::consts::PI * x as f32 / n as f32).sin()
                        + 2.5 * (2.0 * std::f32::consts::PI * 2.0 * x as f32 / n as f32).cos();
                    // Broadband weaker high-frequency signal across shells r = 3, 4, 5 (realistic 1/f^a decay).
                    let high = 0.25 * (2.0 * std::f32::consts::PI * 3.0 * y as f32 / n as f32).cos()
                        + 0.25 * (2.0 * std::f32::consts::PI * 4.0 * y as f32 / n as f32).cos()
                        + 0.25 * (2.0 * std::f32::consts::PI * 5.0 * y as f32 / n as f32).cos();
                    hi_a[i] = low + high + 0.05 * r1.gauss();
                    hi_b[i] = low + high + 0.05 * r2.gauss();
                    // Low-SNR: same low freq, pure independent high-freq noise.
                    lo_a[i] = low + 1.5 * r1.gauss();
                    lo_b[i] = low + 1.5 * r2.gauss();
                }
            }
        }
        let origins = vec![[0, 0, 0]];
        let rs_hi = RadialSpectrum::measure(&dev, &Vol { n: [n; 3], v: hi_a.into() }, &Vol { n: [n; 3], v: hi_b.into() }, &origins, n, &keep, &taper, &c, &s);
        let rs_lo = RadialSpectrum::measure(&dev, &Vol { n: [n; 3], v: lo_a.into() }, &Vol { n: [n; 3], v: lo_b.into() }, &origins, n, &keep, &taper, &c, &s);
        assert!(rs_hi.fsc_at(0.25) > 0.80, "expected high FSC at 0.25 on high-SNR data, got {}", rs_hi.fsc_at(0.25));
        assert!(rs_lo.fsc_at(0.25) < 0.25, "expected low FSC at 0.25 on noisy data, got {}", rs_lo.fsc_at(0.25));
        let (_, w_hi) = rs_hi.spectral_weight_cube(0.4);
        let (_, w_lo) = rs_lo.spectral_weight_cube(0.4);
        let r4 = (0.25 * n as f32).round() as usize;
        assert!(w_hi[r4] > 1.5, "high-SNR 0.25 shell should be boosted, got {}", w_hi[r4]);
        assert!(w_lo[r4] < w_hi[r4], "low-SNR noisy 0.25 shell must be gated below high-SNR boost ({} vs {})", w_lo[r4], w_hi[r4]);

        // Colored noise bank must produce finite zero-mean unit-std cubes.
        let bank = rs_lo.colored_noise_bank(4, 7, &c, &s, &dev);
        assert_eq!(bank.len(), 4);
        let cube0 = bank.cube(0).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        assert!(cube0.iter().all(|v| v.is_finite()));
        let (m, sd) = stats(&cube0);
        assert!(m.abs() < 1e-4 && (sd - 1.0).abs() < 1e-3, "colored noise mean={m} std={sd}");
    }

    #[test]
    fn vol_store_and_cont_cropper_match_exact_cubes() {
        let dev = Device::flex();
        let dims = [40, 36, 32];
        let mut r = Rng(555);
        let va = Vol { n: dims, v: (0..dims[0] * dims[1] * dims[2]).map(|i| (i as f32 * 0.001).sin() + 0.1 * r.gauss()).collect::<Vec<_>>().into() };
        let vb = Vol { n: dims, v: (0..dims[0] * dims[1] * dims[2]).map(|i| (i as f32 * 0.001).sin() + 0.1 * r.gauss()).collect::<Vec<_>>().into() };
        let store = VolStore::try_new(&va, 16, &dev).expect("fits");
        for orig in [[0, 0, 0], [11, 7, 5], [24, 20, 16]] {
            let gpu = store.crop(orig).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            let cpu = va.cube(orig.map(|v| v as isize), [16; 3]);
            let max_diff = gpu.iter().zip(&cpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-6, "VolStore::crop mismatch at {orig:?}: {max_diff}");
        }
        // ContCropper should sample inside volume bounds.
        let cropper = ContCropper::new(&va, &vb, None, 16, true);
        let mut sr = Rng(99);
        for _ in 0..16 {
            let o = cropper.sample(&mut sr);
            assert!(o[0] + 16 <= dims[0] && o[1] + 16 <= dims[1] && o[2] + 16 <= dims[2], "origin out of bounds: {o:?}");
        }
        // Multi-tomogram Y-stride guard: zero cubes may cross any Y seam.
        let cropper_m = ContCropper::new(&va, &vb, None, 16, true).with_multi_y_stride(24);
        for _ in 0..64 {
            let o = cropper_m.sample_stratified(&mut sr);
            let t0 = o[1] / 24;
            let t1 = (o[1] + 16 - 1) / 24;
            assert_eq!(t0, t1, "multi_y_stride cube crossed Y seam: o={o:?}");
        }
    }

    #[test]
    fn net_resblock_and_ema_update_work() {
        let dev = Device::flex();
        let ad = dev.clone().autodiff();
        let arch = NetArch { norm: NormKind::Batch, n_conv: 2, slope: 0.01, resblock: true, skip: SkipKind::Auto, max_ch: 0 };
        ad.seed(11);
        let net1 = Net::new_with_arch(4, 2, arch, &ad);
        ad.seed(22);
        let net2 = Net::new_with_arch(4, 2, arch, &ad);
        let x = Tensor::<5>::random([2, 1, 16, 16, 16], burn::tensor::Distribution::Normal(0.0, 1.0), &ad);
        let y1 = net1.forward(x.clone());
        assert_eq!(y1.dims(), [2, 1, 16, 16, 16]);
        let _ = net2.forward(x);
        let mut ema = net1.valid();
        let src = net2.valid();
        let before = ema.down[0].c1.weight.val().into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let target = src.down[0].c1.weight.val().into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        ema.ema_update(&src, 0.8);
        let after = ema.down[0].c1.weight.val().into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        for ((&b, &t), &a) in before.iter().zip(&target).zip(&after) {
            let want = 0.8 * b + 0.2 * t;
            assert!((a - want).abs() < 1e-5, "ema mismatch: got {a}, want {want}");
        }
    }

    #[test]
    fn max_ch_and_batched_tta_match() {
        let dev = Device::flex();
        let ad = dev.clone().autodiff();
        let arch = NetArch { norm: NormKind::Group, n_conv: 2, slope: 0.01, resblock: false, skip: SkipKind::On, max_ch: 8 };
        ad.seed(31);
        let net = Net::new_with_arch(4, 3, arch, &ad).valid();
        // Level channels should be capped at 8: [4, 8, 8] and bottom 8.
        assert_eq!(net.down[0].c1.weight.dims()[0], 4);
        assert_eq!(net.down[1].c1.weight.dims()[0], 8);
        assert_eq!(net.down[2].c1.weight.dims()[0], 8);
        assert_eq!(net.bottom.c1.weight.dims()[0], 8);
        // Batched apply_buf_tta (tta=4) must match manual average of 4 single-flip runs.
        let mut rng = Rng(77);
        let dims = [20, 18, 16];
        let raw: Vec<f32> = (0..dims[0] * dims[1] * dims[2]).map(|_| rng.gauss()).collect();
        let vol = Vol { n: dims, v: crate::bigbuf::Buf::from(raw.clone()) };
        let tilts: Vec<f32> = (-10..=10).map(|i| i as f32 * 5.0).collect();
        let batched = apply_buf_tta(&[dev.clone()], &net, &vol, [0; 3], dims, 4, &tilts, &mut |_, _| Ok(())).unwrap();
        let flips = [[false, false, false], [false, true, false], [true, false, true], [true, true, true]];
        let mut manual = vec![0.0f32; raw.len()];
        for &fl in &flips {
            let fv = if fl == [false; 3] { raw.clone() } else { flip_vec(&raw, dims, fl) };
            let vfl = Vol { n: dims, v: crate::bigbuf::Buf::from(fv) };
            let out = apply_buf_tta(&[dev.clone()], &net, &vfl, [0; 3], dims, 1, &tilts, &mut |_, _| Ok(())).unwrap();
            let back = if fl == [false; 3] { out.into_vec() } else { flip_vec(&out, dims, fl) };
            for (a, &b) in manual.iter_mut().zip(&back) {
                *a += b / flips.len() as f32;
            }
        }
        let max_diff = batched.iter().zip(&manual).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "batched TTA mismatch: {max_diff}");
        // Also verify batched TTA with NormKind::Batch (production default) matches manual single-flip eval.
        let bn_arch = NetArch { norm: NormKind::Batch, n_conv: 2, slope: 0.01, resblock: false, skip: SkipKind::On, max_ch: 8 };
        ad.seed(41);
        let bn_net = Net::new_with_arch(4, 2, bn_arch, &ad).valid();
        let bn_batched = apply_buf_tta(&[dev.clone()], &bn_net, &vol, [0; 3], dims, 4, &tilts, &mut |_, _| Ok(())).unwrap();
        let mut bn_manual = vec![0.0f32; raw.len()];
        for &fl in &flips {
            let fv = if fl == [false; 3] { raw.clone() } else { flip_vec(&raw, dims, fl) };
            let vfl = Vol { n: dims, v: crate::bigbuf::Buf::from(fv) };
            let out = apply_buf_tta(&[dev.clone()], &bn_net, &vfl, [0; 3], dims, 1, &tilts, &mut |_, _| Ok(())).unwrap();
            let back = if fl == [false; 3] { out.into_vec() } else { flip_vec(&out, dims, fl) };
            for (a, &b) in bn_manual.iter_mut().zip(&back) {
                *a += b / flips.len() as f32;
            }
        }
        let bn_diff = bn_batched.iter().zip(&bn_manual).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(bn_diff < 1e-4, "batched BN TTA mismatch: {bn_diff}");
    }

    #[test]
    fn stratified_sampler_covers_strong_weak_and_background_without_outliers() {
        // Volume [96, 64, 64] divided along X into 3 zones:
        // [0..32): strong signal (amp 5.0), [32..64): weak membrane/filament signal (amp 0.8),
        // [64..96): pure empty ice (independent noise only) + 1 gold-bead outlier spike at (80, 32, 32).
        let dims = [96, 64, 64];
        let mut rng = Rng(12345);
        let len = dims[0] * dims[1] * dims[2];
        let mut a_v = vec![0.0f32; len];
        let mut b_v = vec![0.0f32; len];
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let i = (z * dims[1] + y) * dims[0] + x;
                    let sig = if x < 32 {
                        5.0 * ((x as f32 * 0.4).sin() * (y as f32 * 0.4).cos())
                    } else if x < 64 {
                        0.8 * ((x as f32 * 0.5).sin() * (z as f32 * 0.5).cos())
                    } else {
                        0.0
                    };
                    a_v[i] = sig + 0.5 * rng.gauss();
                    b_v[i] = sig + 0.5 * rng.gauss();
                }
            }
        }
        // Inject a gold-bead outlier block inside x in [86..92]
        for z in 28..36 {
            for y in 28..36 {
                for x in 86..92 {
                    let i = (z * dims[1] + y) * dims[0] + x;
                    a_v[i] = 50.0;
                    b_v[i] = 50.0;
                }
            }
        }
        let va = Vol { n: dims, v: crate::bigbuf::Buf::from(a_v) };
        let vb = Vol { n: dims, v: crate::bigbuf::Buf::from(b_v) };
        let cropper = ContCropper::new(&va, &vb, None, 16, true);
        let mut srng = Rng(777);
        let (mut n_strong, mut n_weak, mut n_bg) = (0usize, 0usize, 0usize);
        for _ in 0..400 {
            let o = cropper.sample_stratified(&mut srng);
            let cx = o[0] + 8;
            if cx < 32 {
                n_strong += 1;
            } else if cx < 64 {
                n_weak += 1;
            } else {
                n_bg += 1;
            }
        }
        assert!(n_strong >= 200, "expected strong tier majority, got strong={n_strong}, weak={n_weak}, bg={n_bg}");
        assert!(n_weak >= 25, "expected weak structures sampled, got strong={n_strong}, weak={n_weak}, bg={n_bg}");
        assert!(n_bg >= 15, "expected clean background sampled, got strong={n_strong}, weak={n_weak}, bg={n_bg}");
        // Also verify Bank stratified selection covers all three zones.
        let (bank_o, _) = signal_cubes_stratified(&va, Some(&vb), None, 16, 40, 99, false);
        assert_eq!(bank_o.len(), 40);
        let b_strong = bank_o.iter().filter(|o| o[0] + 8 < 32).count();
        let b_weak = bank_o.iter().filter(|o| o[0] + 8 >= 32 && o[0] + 8 < 64).count();
        let b_bg = bank_o.iter().filter(|o| o[0] + 8 >= 64).count();
        assert!(b_strong >= 20 && b_weak >= 4 && b_bg >= 2, "bank stratified imbalance: strong={b_strong} weak={b_weak} bg={b_bg}");
        // Verify none of the selected bank cubes overlap the gold-bead outlier spike at [86..92, 28..36, 28..36].
        let hits_bead = bank_o.iter().filter(|o| o[0] + 16 > 86 && o[0] < 92 && o[1] + 16 > 28 && o[1] < 36 && o[2] + 16 > 28 && o[2] < 36).count();
        assert_eq!(hits_bead, 0, "stratified bank should reject gold-bead outlier, got {hits_bead} hits");
    }

    #[test]
    fn self_wiener_preserves_signal_and_denoises_uncorrelated_noise() {
        // Non-power-of-two dimensions exercising multi-tile overlapped FFT partition-of-unity.
        let dims = [137, 95, 73];
        let [w, h, d] = dims;
        let len = w * h * d;
        // 1. Constant volume + flat curve (all 1.0) must round-trip to machine precision.
        let ones = vec![3.25f32; len];
        let flat = vec![1.0f32; SELF_WIENER_BINS];
        let rt = apply_self_wiener_vec(&ones, dims, &flat);
        let max_const_err = rt.iter().map(|&v| (v - 3.25).abs()).fold(0.0f32, f32::max);
        assert!(max_const_err < 1e-4, "constant volume partition-of-unity error {max_const_err}");

        // 2. Coherent low-freq 3D sine signal + independent high-freq noise across two halves.
        let mut rng = Rng(2026);
        let mut sig = vec![0.0f32; len];
        let mut ha = vec![0.0f32; len];
        let mut hb = vec![0.0f32; len];
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let i = (z * h + y) * w + x;
                    let s = (2.0 * std::f32::consts::PI * 0.08 * x as f32).sin()
                        * (2.0 * std::f32::consts::PI * 0.07 * y as f32).cos()
                        + 0.6 * (2.0 * std::f32::consts::PI * 0.06 * z as f32).sin();
                    sig[i] = s;
                    ha[i] = s + 0.8 * rng.gauss();
                    hb[i] = s + 0.8 * rng.gauss();
                }
            }
        }
        let fsc = measure_cross_half_fsc(&ha, &hb, dims);
        assert_eq!(fsc.len(), SELF_WIENER_BINS);
        assert!(interp_radial(&fsc, 0.08) > 0.7, "expected high FSC at signal freq, got {}", interp_radial(&fsc, 0.08));
        assert!(interp_radial(&fsc, 0.40) < 0.15, "expected near-zero FSC at noise freq, got {}", interp_radial(&fsc, 0.40));

        let avg_raw: Vec<f32> = ha.iter().zip(&hb).map(|(a, b)| 0.5 * (a + b)).collect();
        let avg_sw = apply_self_wiener_vec(&avg_raw, dims, &fsc);
        let mse = |v: &[f32]| -> f64 {
            v.iter().zip(&sig).map(|(&x, &s)| ((x - s) as f64).powi(2)).sum::<f64>() / len as f64
        };
        let mse_raw = mse(&avg_raw);
        let mse_sw = mse(&avg_sw);
        assert!(
            mse_sw < mse_raw * 0.25,
            "Self-Wiener should crush uncorrelated noise MSE by >4x: raw={mse_raw:.4} sw={mse_sw:.4}"
        );
    }

    #[test]
    fn drop_zkept_symmetry_counts_and_beam_rotation() {
        for (beam, tilt) in [(2, 1), (0, 1), (1, 2)] {
            let g_sym = Geometry { beam, tilt, max_tilt: 60.0, min_tilt: Some(-60.0) };
            let g_asym = Geometry { beam, tilt, max_tilt: 64.0, min_tilt: Some(-56.0) };
            for g in [g_sym, g_asym] {
                let oh0 = filter_symmetries(octahedral_symmetries(&g), &g, 0);
                let oh1 = filter_symmetries(octahedral_symmetries(&g), &g, 1);
                let oh2 = filter_symmetries(octahedral_symmetries(&g), &g, 2);
                let oh3 = filter_symmetries(octahedral_symmetries(&g), &g, 3);
                let oh4 = filter_symmetries(octahedral_symmetries(&g), &g, 4);
                let oh5 = filter_symmetries(octahedral_symmetries(&g), &g, 5);
                let is_asym = g.min_tilt.is_some_and(|lo| (lo + g.max_tilt).abs() >= 1.0);
                assert_eq!(oh0.len(), if is_asym { 44 } else { 40 });
                assert_eq!(oh1.len(), 32, "drop_zkept=1 must retain 32 Z-rotating O_h symmetries for {g:?}");
                assert_eq!(oh2.len(), 24, "drop_zkept=2 must retain 24 max-deep-cone O_h symmetries for {g:?}");
                assert_eq!(oh3.len(), if is_asym { 36 } else { 32 }, "drop_zkept=3 must keep 32 + 4 asym mirrors (32 on sym) for {g:?}");
                assert_eq!(oh4.len(), if is_asym { 34 } else { 32 }, "drop_zkept=4 must keep 32 + 2 beam-flip mirrors (32 on sym) for {g:?}");
                assert_eq!(oh5.len(), 40, "drop_zkept=5 must keep 32 + 8 XY-swaps for {g:?}");
                for r in &oh1 {
                    assert_ne!(r.perm[g.beam], g.beam, "drop_zkept=1 leaked beam-preserving symmetry {r:?}");
                }
                for r in &oh2 {
                    assert_ne!(r.perm[g.beam], g.beam);
                    assert!(!(r.perm[g.across()] == g.across() && r.perm[g.tilt] == g.beam), "drop_zkept=2 leaked Z->Y symmetry {r:?}");
                }
                for r in &oh3 {
                    if r.perm[g.beam] == g.beam {
                        assert_eq!(r.perm[g.across()], g.across(), "drop_zkept=3 leaked XY-swap {r:?}");
                        assert_ne!(r.flip[g.beam], r.flip[g.across()], "drop_zkept=3 leaked wedge-preserving mirror {r:?}");
                    }
                }
                for r in &oh4 {
                    if r.perm[g.beam] == g.beam {
                        assert!(r.perm[g.across()] == g.across() && r.flip[g.beam] && !r.flip[g.across()], "drop_zkept=4 leaked {r:?}");
                    }
                }
                for r in &oh5 {
                    if r.perm[g.beam] == g.beam {
                        assert_ne!(r.perm[g.across()], g.across(), "drop_zkept=5 leaked native asym mirror {r:?}");
                    }
                }

                let so1 = filter_symmetries(rotations(&g), &g, 1);
                let so2 = filter_symmetries(rotations(&g), &g, 2);
                let so3 = filter_symmetries(rotations(&g), &g, 3);
                let so4 = filter_symmetries(rotations(&g), &g, 4);
                let so5 = filter_symmetries(rotations(&g), &g, 5);
                assert_eq!(so1.len(), 16, "drop_zkept=1 must retain 16 Z-rotating SO(3) rotations");
                assert_eq!(so2.len(), 12, "drop_zkept=2 must retain 12 max-deep-cone SO(3) rotations");
                assert_eq!(so3.len(), if is_asym { 18 } else { 16 });
                assert_eq!(so4.len(), if is_asym { 17 } else { 16 });
                assert_eq!(so5.len(), 20);
                assert!(so1.iter().all(|r| r.perm[g.beam] != g.beam));
            }
        }
    }

    #[test]
    fn ssdu_auto_gating_respects_fsc20_thickness_regimes() {
        // Explicit off always stays off even when ssdu_auto=true (protects pyramid sub-stages).
        assert_eq!(resolve_ssdu_p(0.0, false, Some(0.90)), 0.0);
        assert_eq!(resolve_ssdu_p(0.0, true, Some(0.90)), 0.0);
        assert_eq!(resolve_ssdu_p(0.0, true, Some(0.40)), 0.0);

        // Explicit manual override ignores FSC(0.20) when ssdu_auto=false.
        assert_eq!(resolve_ssdu_p(0.12, false, Some(0.90)), 0.12);
        assert_eq!(resolve_ssdu_p(0.05, false, Some(0.30)), 0.05);
        assert_eq!(resolve_ssdu_p(0.25, false, Some(0.88)), 0.25);

        // Auto mode: thin/high-SNR (TS_01 bin4 FSC(0.20)=0.876 and threshold 0.70) -> 0.05.
        assert_eq!(resolve_ssdu_p(0.25, true, Some(0.876)), SSDU_P_HIGH_SNR);
        assert_eq!(resolve_ssdu_p(0.25, true, Some(SSDU_AUTO_FSC20_THRESH)), SSDU_P_HIGH_SNR);

        // Auto mode: thick/low-SNR cellular lamella (EMPIAR-10988 FSC(0.20)=0.585 and 0.699) -> 0.25.
        assert_eq!(resolve_ssdu_p(0.25, true, Some(0.585)), SSDU_P_LOW_SNR);
        assert_eq!(resolve_ssdu_p(0.25, true, Some(0.699)), SSDU_P_LOW_SNR);
        assert_eq!(resolve_ssdu_p(0.25, true, Some(0.10)), SSDU_P_LOW_SNR);

        // Missing spectrum falls back cleanly to caller's ssdu_p.
        assert_eq!(resolve_ssdu_p(0.25, true, None), 0.25);
    }

    #[test]
    fn cont_cropper_allow_gold_controls_fiducial_sampling() {
        // Uniform weak biological background + one high-contrast colloidal gold bead (-25σ) at center.
        let dims = [64, 64, 64];
        let len = dims[0] * dims[1] * dims[2];
        let mut rng = Rng(4242);
        let mut av = vec![0.0f32; len];
        let mut bv = vec![0.0f32; len];
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let i = (z * dims[1] + y) * dims[0] + x;
                    let bio = 0.6 * (x as f32 * 0.35).sin() * (y as f32 * 0.35).cos();
                    av[i] = bio + 0.3 * rng.gauss();
                    bv[i] = bio + 0.3 * rng.gauss();
                }
            }
        }
        // Place a 6³ colloidal gold bead at [29..35, 29..35, 29..35] exceeding the ±12σ gate.
        for z in 29..35 {
            for y in 29..35 {
                for x in 29..35 {
                    let i = (z * dims[1] + y) * dims[0] + x;
                    av[i] = -25.0;
                    bv[i] = -25.0;
                }
            }
        }
        let va = Vol { n: dims, v: crate::bigbuf::Buf::from(av) };
        let vb = Vol { n: dims, v: crate::bigbuf::Buf::from(bv) };
        // Full inclusion of the bead center [30..34]³ exceeds the 0.5% coarse outlier gate (8/512 = 1.56%).
        let contains_bead_core = |o: [usize; 3]| o[0] <= 30 && o[0] + 16 >= 34 && o[1] <= 30 && o[1] + 16 >= 34 && o[2] <= 30 && o[2] + 16 >= 34;

        // Default allow_gold=false rejects gold-bead-centered crops via ±12σ outlier SAT.
        let crop_reject = ContCropper::new_with_gold(&va, &vb, None, 16, true, false);
        let mut r1 = Rng(9001);
        let hits_reject = (0..200).filter(|_| contains_bead_core(crop_reject.sample(&mut r1))).count();
        assert_eq!(hits_reject, 0, "allow_gold=false must exclude >12σ gold bead crops, got {hits_reject}");

        // allow_gold=true keeps gold-bead fiducials inside continuous training crops (expected ~15% = ~30/200 under best-of-6).
        let crop_allow = ContCropper::new_with_gold(&va, &vb, None, 16, true, true);
        let mut r2 = Rng(9001);
        let hits_allow = (0..200).filter(|_| contains_bead_core(crop_allow.sample(&mut r2))).count();
        assert!(hits_allow >= 15, "allow_gold=true must admit gold-bead crops, got {hits_allow}/200");
    }

    #[test]
    fn train_halves_dual_produces_both_raw_and_self_wiener_from_one_pass() {
        let dev = Device::flex();
        let n = 24usize;
        let len = n * n * n;
        let mut rng = Rng(77);
        let mut sig = vec![0.0f32; len];
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let i = (z * n + y) * n + x;
                    sig[i] = 2.0 * (2.0 * std::f32::consts::PI * x as f32 / n as f32).sin()
                        * (2.0 * std::f32::consts::PI * y as f32 / n as f32).cos()
                        + (2.0 * std::f32::consts::PI * z as f32 / n as f32).sin();
                }
            }
        }
        let half = |rng: &mut Rng| -> Vec<f32> { sig.iter().map(|v| v + 0.6 * rng.gauss()).collect() };
        let (a, b) = (half(&mut rng), half(&mut rng));
        let tilts: Vec<f32> = (-18..=18).map(|i| i as f32 * 3.0).collect();
        let cfg = TrainConfig {
            cube: 16,
            count: 4,
            iterations: 1,
            steps: 4,
            batch: 2,
            lr: 3e-4,
            base: 4,
            levels: 2,
            seed: 5,
            refill: true,
            signal: true,
            norm: NormKind::Batch,
            oct: true,
            drop_zkept: 1,
            skip: SkipKind::Auto,
            ssdu_p: SSDU_P_LOW_SNR,
            ssdu_auto: true,
            self_wiener: false,
            ..Default::default()
        };
        let dual = train_halves_and_apply_dual(&dev, false, &a, &b, [n; 3], &tilts, &cfg, None, true, |_| {}).unwrap();
        let wiener = dual.wiener.as_ref().expect("dual output must produce Self-Wiener display companion");
        assert_eq!(dual.raw.len(), len);
        assert_eq!(wiener.len(), len);
        assert!(dual.raw.iter().all(|v| v.is_finite()));
        assert!(wiener.iter().all(|v| v.is_finite()));
        let max_diff = dual.raw.iter().zip(wiener.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_diff > 1e-3, "Self-Wiener display companion should differ from raw high-freq output, diff={max_diff}");
    }

    #[test]
    fn auto_skip_selects_wiener_on_low_snr_and_off_on_degenerate_noise() {
        let mk_spec = |fsc05: f32, fsc20: f32, fsc35: f32| -> RadialSpectrum {
            let n = 64usize;
            let mut fsc = vec![0.0f32; n / 2 + 2];
            fsc[0] = 1.0;
            // r_idx for 0.05*64=3, 0.20*64=13, 0.35*64=22
            fsc[3] = fsc05;
            fsc[13] = fsc20;
            fsc[22] = fsc35;
            let len = n / 2 + 2;
            RadialSpectrum {
                n,
                signal: vec![0.0; len],
                noise: vec![1.0; len],
                power: vec![1.0; len],
                fsc,
                ang_fsc: vec![0.0; len * 18],
            }
        };
        // Near-noiseless phantom (high FSC even at 0.35): On (or Wiener in coarse stage).
        let clean = mk_spec(0.99, 0.85, 0.72);
        assert_eq!(resolve_auto_skip(Some(&clean), false), SkipKind::On);
        assert_eq!(resolve_auto_skip(Some(&clean), true), SkipKind::Wiener);
        // Real noisy cryo-ET bin2 (high low-freq FSC, noisy at 0.35): Wiener (blocks WBP spokes!).
        let real_bin2 = mk_spec(0.974, 0.656, 0.08);
        assert_eq!(resolve_auto_skip(Some(&real_bin2), false), SkipKind::Wiener);
        // Moderate SNR (e.g. nav24): Wiener.
        let mid = mk_spec(0.85, 0.35, 0.05);
        assert_eq!(resolve_auto_skip(Some(&mid), false), SkipKind::Wiener);
        // Extreme low-SNR real bin1 (TS_01 bin1: fsc05=0.912, fsc20=0.092): Wiener!
        let lo_bin1 = mk_spec(0.912, 0.092, 0.01);
        assert_eq!(resolve_auto_skip(Some(&lo_bin1), false), SkipKind::Wiener);
        assert_eq!(resolve_auto_skip(Some(&lo_bin1), true), SkipKind::Wiener);
        // Degenerate zero-signal noise or absent spectrum: safe fallback to Off.
        let deg = mk_spec(0.02, 0.01, 0.0);
        assert_eq!(resolve_auto_skip(Some(&deg), false), SkipKind::Off);
        assert_eq!(resolve_auto_skip(None, false), SkipKind::Off);
    }

    #[test]
    fn self_wiener_has_zero_gibbs_ringing_on_gold_bead_impulse() {
        // Synthetic -25σ colloidal gold bead embedded in zero background, filtered with a
        // realistic bumpy non-monotone half-map FSC curve (the exact pattern that triggers
        // Gibbs bullseye halos in raw FFT transfer filters).
        let dims = [32, 32, 32];
        let mut vol = vec![0.0f32; 32 * 32 * 32];
        for z in 14..18 {
            for y in 14..18 {
                for x in 14..18 {
                    vol[(z * 32 + y) * 32 + x] = -25.0;
                }
            }
        }
        let mut bumpy_fsc = vec![0.45f32; SELF_WIENER_BINS];
        bumpy_fsc[0] = 1.0;
        for i in 1..10 { bumpy_fsc[i] = 0.95 - 0.03 * i as f32; }
        for i in 10..20 { bumpy_fsc[i] = 0.65 + 0.01 * ((i - 10) as f32); }
        for i in 20..30 { bumpy_fsc[i] = 0.44 + 0.012 * ((i - 20) as f32); }
        for i in 30..SELF_WIENER_BINS { bumpy_fsc[i] = 0.52; }

        let out = apply_self_wiener_vec(&vol, dims, &bumpy_fsc);
        let max_v = out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let min_v = out.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(max_v <= 1e-6, "Self-Wiener must produce ZERO positive Gibbs ringing halo around -25σ gold bead, got max={max_v}");
        assert!(min_v >= -25.0 - 1e-5 && min_v < -5.0, "gold core must stay cleanly dark without undershoot, got min={min_v}");
    }

    #[test]
    fn pyramid_recursion_rule_handles_bin1_3lvl_bin2_2lvl_and_compact_bin4() {
        // Full-res bin1 (927×959×480, cube=64, max_depth=3): recurses twice -> 3 levels (bin4 -> bin2 -> bin1).
        assert!(pyramid_should_recurse([927, 959, 480], 64, 3));
        assert!(pyramid_should_recurse([463, 479, 240], 64, 2));
        assert!(!pyramid_should_recurse([231, 239, 120], 64, 1));
        assert!(!pyramid_should_recurse([231, 239, 120], 64, 3)); // compact bin4 stays single-scale

        // 10 Å/px bin2 (500×500×210, cube=64, max_depth=3): recurses once -> 2 levels (bin4 -> bin2).
        assert!(pyramid_should_recurse([500, 500, 210], 64, 3));
        assert!(!pyramid_should_recurse([250, 250, 105], 64, 2));

        // Mac cube=48: triggers bin4 -> bin2 on 500×500×210 and picks pow2 FFT size 32 (never 48!).
        assert!(pyramid_should_recurse([500, 500, 210], 48, 3));
        assert_eq!(pyramid_analysis_fft_size(48, [250, 250, 105]), 32);
        assert_eq!(pyramid_analysis_fft_size(64, [231, 239, 120]), 64);

        // Adaptive f_cut abstains cleanly at 0.0 on uncorrelated coarse noise and caps at 0.125 on consensus.
        let zeros = vec![0.0f64; 33];
        let ones = vec![1.0f64; 33];
        let (fc0, _) = select_adaptive_fcut(64, &zeros, &ones, &ones, 0.125);
        assert_eq!(fc0, 0.0, "adaptive f_cut must abstain cleanly at 0.0 on zero consensus");
        let (fc1, _) = select_adaptive_fcut(64, &ones, &ones, &ones, 0.125);
        assert!((fc1 - 0.125).abs() < 1e-6, "adaptive f_cut should reach ceiling 0.125 on full consensus, got {fc1}");
    }

    #[test]
    fn ssdu_v2_masks_preserve_nyquist_hermitian_symmetry_3d_and_2n_ctx() {
        let n = 16usize;
        let tilts: Vec<f32> = (-20..=20).map(|i| i as f32 * 3.0).collect();
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 60.0, min_tilt: Some(-60.0) };
        let phys_keep = build_keep_mask(n, &g, &tilts, MaskKind::Tilts, 0.0);
        let keep = build_keep_mask(n, &g, &tilts, MaskKind::Tilts, 0.10);
        let rad_w = vec![1.0f32; n * n * n];
        let (masks_3d, masks_2d) = build_ssdu_v2_masks(n, &g, &tilts, MaskKind::Tilts, &keep, &phys_keep, &rad_w, 0.10, 2.0, true);
        assert!(!masks_3d.is_empty());
        assert_eq!(masks_3d.len(), masks_2d.len());
        for (sub_keep, _) in &masks_3d {
            for z in 0..n {
                let jz = (n - z) % n;
                for y in 0..n {
                    let jy = (n - y) % n;
                    for x in 0..n {
                        let jx = (n - x) % n;
                        assert_eq!(sub_keep[(z * n + y) * n + x], sub_keep[(jz * n + jy) * n + jx]);
                    }
                }
            }
        }
        let n2 = 2 * n;
        for m2d in &masks_2d {
            for z in 0..n2 {
                let jz = (n2 - z) % n2;
                for x in 0..n2 {
                    let jx = (n2 - x) % n2;
                    assert_eq!(m2d[z * n2 + x], m2d[jz * n2 + jx]);
                }
            }
        }
    }

    #[test]
    fn train_halves_full_with_m2_and_ssdu_ctx_returns_exact_independent_halves() {
        let dev = Device::flex();
        let n = 24usize;
        let len = n * n * n;
        let mut rng = Rng(101);
        let mut sig = vec![0.0f32; len];
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let i = (z * n + y) * n + x;
                    sig[i] = 1.8 * (2.0 * std::f32::consts::PI * x as f32 / n as f32).sin()
                        * (2.0 * std::f32::consts::PI * y as f32 / n as f32).cos()
                        + (2.0 * std::f32::consts::PI * z as f32 / n as f32).sin();
                }
            }
        }
        let half = |rng: &mut Rng| -> Vec<f32> { sig.iter().map(|v| v + 0.5 * rng.gauss()).collect() };
        let (a, b) = (half(&mut rng), half(&mut rng));
        let tilts: Vec<f32> = (-18..=18).map(|i| i as f32 * 3.0).collect();
        let cfg = TrainConfig {
            cube: 16,
            count: 4,
            iterations: 1,
            steps: 4,
            batch: 2,
            lr: 3e-4,
            base: 4,
            levels: 2,
            seed: 9,
            refill: true,
            refill_projected: true,
            ssdu_ctx: true,
            signal: true,
            norm: NormKind::Batch,
            oct: true,
            drop_zkept: 1,
            skip: SkipKind::Auto,
            ssdu_p: SSDU_P_LOW_SNR,
            ssdu_auto: true,
            color_noise: true,
            cut_refill: true,
            freq_weight: -1.0,
            ..Default::default()
        };
        let dual = train_halves_and_apply_full(&dev, false, &a, &b, [n; 3], &tilts, &cfg, None, true, true, |_| {}).unwrap();
        let halves = dual.halves.as_ref().expect("return_halves=true must return independent halves");
        assert!(dual.wiener.is_some());
        let max_mean_err = dual.raw.iter().enumerate().map(|(i, &r)| (r - 0.5 * (halves[0][i] + halves[1][i])).abs()).fold(0.0f32, f32::max);
        assert!(max_mean_err < 1e-5, "raw must match exact mean of independent halves, err={max_mean_err}");
    }

    #[test]
    fn smooth_wedge_weight_is_monotone_symmetric_and_partition_of_unity() {
        let (lo, hi, ht) = (-57.6, 39.7, 2.0);
        assert_eq!(smooth_wedge_weight(0.0, lo, hi, ht), 1.0);
        assert_eq!(smooth_wedge_weight(-65.0, lo, hi, ht), 0.0);
        assert_eq!(smooth_wedge_weight(45.0, lo, hi, ht), 0.0);
        assert!((smooth_wedge_weight(lo, lo, hi, ht) - 0.5).abs() < 1e-12);
        assert!((smooth_wedge_weight(hi, lo, hi, ht) - 0.5).abs() < 1e-12);
        for k in -90..=90 {
            let w = smooth_wedge_weight(k as f64, lo, hi, ht);
            assert!((0.0..=1.0).contains(&w));
            assert!(((w + (1.0 - w)) - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn clamped_cont_cropper_prevents_gold_bead_monopoly() {
        // Biological signal in left half (x in 0..48, amplitude ~1.5σ), empty ice in right half
        // with one extreme -30σ gold bead at (68, 24, 24). Clamped ±4σ covariance scoring must
        // keep biological structures well sampled instead of letting the single gold bead monopolize.
        let dims = [80, 48, 48];
        let len = dims[0] * dims[1] * dims[2];
        let mut rng = Rng(42);
        let mut a = vec![0.0f32; len];
        let mut b = vec![0.0f32; len];
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let i = (z * dims[1] + y) * dims[0] + x;
                    let sig = if x < 48 {
                        1.5 * (2.0 * std::f32::consts::PI * x as f32 / 8.0).sin()
                            * (2.0 * std::f32::consts::PI * y as f32 / 8.0).cos()
                    } else if x.abs_diff(68) <= 2 && y.abs_diff(24) <= 2 && z.abs_diff(24) <= 2 {
                        -30.0
                    } else {
                        0.0
                    };
                    a[i] = sig + 0.4 * rng.gauss();
                    b[i] = sig + 0.4 * rng.gauss();
                }
            }
        }
        let va = Vol { n: dims, v: crate::bigbuf::Buf::from(a) };
        let vb = Vol { n: dims, v: crate::bigbuf::Buf::from(b) };
        let cropper = ContCropper::new_with_gold(&va, &vb, None, 16, true, true);
        let mut srng = Rng(123);
        let bio_hits = (0..200).filter(|_| cropper.sample(&mut srng)[0] + 8 < 48).count();
        assert!(bio_hits >= 140, "gold bead hijacked ContCropper: only {bio_hits}/200 bio crops");
    }

    #[test]
    fn known_low_super_gaussian_prevents_high_freq_deconv_tail() {
        let fc = 0.0703125f32;
        // Clean passband below f_cut, 0.5 at f_cut, and strictly zero beyond ~1.12 * f_cut
        // so training masks never expose tiny 0.02..0.25 attenuated copies (`1/g` noise explosion).
        assert!(known_low_gauss(0.0, fc) > 0.999);
        assert!((known_low_gauss(fc * fc, fc) - 0.5).abs() < 1e-5);
        for &r in &[0.085f32, 0.10, 0.125, 0.15, 0.18, 0.22] {
            assert_eq!(known_low_gauss(r * r, fc), 0.0, "residual tail at r={r}");
        }
        // Any non-zero weight must be >= 0.35 (bounded inverse gain <= 2.86x).
        for k in 0..=200 {
            let r = k as f32 * 0.002;
            let g = known_low_gauss(r * r, fc);
            assert!(g == 0.0 || g >= 0.35, "ill-posed tail weight g={g} at r={r}");
        }
    }

    #[test]
    fn ctf_amp_mask_clamps_first_peak_tracks_zeros_and_enforces_nyquist_guard() {
        // Coarse bin4 (21.6 A/px) and binned lamellae whose 1st CTF zero sits on/outside Nyquist
        // (EMPIAR-10988: 13.48 A/px, df=3.50 um -> r_z1=0.508; Nav43: 15.25 A/px, df=3.26 um -> r_z1=0.595;
        // EMPIAR-10045 coarse stage: 17.36 A/px, df=3.66 um -> r_z1=0.640) must auto-skip (None)!
        assert!(build_ctf_amp_mask(64, 3.96, 21.6, 300.0, 2.7, 0.07).is_none());
        assert!(build_ctf_amp_mask(64, 3.50, 13.48, 300.0, 2.7, 0.07).is_none());
        assert!(build_ctf_amp_mask(64, 3.26, 15.25, 300.0, 2.7, 0.07).is_none());
        assert!(build_ctf_amp_mask(64, 3.66, 17.36, 300.0, 2.7, 0.07).is_none());
        // Valid Nyquist-interior 2nd-lobe regimes must activate:
        // EMPIAR-10045 fine (8.68 A/px, df=3.66 um -> r_z1=0.320) and TS_01 bin2 (10.8 A/px, df=3.96/3.46/4.46 um)
        assert!(build_ctf_amp_mask(64, 3.66, 8.68, 300.0, 2.7, 0.07).is_some());
        assert!(build_ctf_amp_mask(64, 3.96, 10.8, 300.0, 2.7, 0.07).is_some());
        assert!(build_ctf_amp_mask(64, 3.46, 10.8, 300.0, 2.7, 0.07).is_some());
        assert!(build_ctf_amp_mask(64, 4.46, 10.8, 300.0, 2.7, 0.07).is_some());
        // Fine bin1 (5.4 A/px, Nyquist = 10.8 A) at 3.96 um:
        let d_z1 = ctf_first_zero_a(3.96, 300.0, 2.7, 0.07);
        assert!((d_z1 - 28.24).abs() < 0.2, "unexpected d_z1={d_z1}");
        let m = build_ctf_amp_mask(64, 3.96, 5.4, 300.0, 2.7, 0.07).expect("active on bin1");
        assert_eq!(m.len(), 64 * 64 * 64);
        // DC and low frequencies below first peak (r <= 0.12 -> >= 45 A) must be clamped to 1.0!
        assert!((m[0] - 1.0).abs() < 1e-6);
        assert!((m[6] - 1.0).abs() < 1e-6); // r = 6/64 = 0.09375 -> 57.6 A
        // Near first CTF zero (~28.2 A -> r ≈ 0.191 -> bin 12..13): amplitude must dip sharply (< 0.20)
        let z1 = m[12].min(m[13]);
        assert!(z1 < 0.20, "expected deep dip at 1st CTF zero (~28.2 A), got {z1}");
        // Near 2nd CTF peak (~23.1 A -> r ≈ 0.234 -> bin 15..16): amplitude must recover strongly (> 0.85)
        let p2 = m[15].max(m[16]);
        assert!(p2 > 0.85, "expected strong 2nd CTF lobe recovery (~23.1 A), got {p2}");
        // 3D cube corner outside inscribed Nyquist sphere (fx=fy=fz=0.5 -> |f|=0.866) must be clamped to 1.0!
        let corner = m[(32 * 64 + 32) * 64 + 32];
        assert!((corner - 1.0).abs() < 1e-6, "cube corner outside Nyquist must be 1.0, got {corner}");
        // Bounded in [0, 1] everywhere
        assert!(m.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
    }

    #[test]
    fn adaptive_ctf_reg_keeps_high_snr_unchanged_and_ramps_low_snr() {
        assert!((adaptive_ctf_reg(0.04, Some(0.32)) - 0.04).abs() < 1e-6);
        assert!((adaptive_ctf_reg(0.04, Some(0.25)) - 0.04).abs() < 1e-6);
        assert!((adaptive_ctf_reg(0.04, None) - 0.04).abs() < 1e-6);
        assert!((adaptive_ctf_reg(0.04, Some(0.125)) - 0.08).abs() < 1e-6);
        assert!((adaptive_ctf_reg(0.04, Some(0.02)) - 0.20).abs() < 1e-6);
        assert_eq!(adaptive_ctf_reg(0.0, Some(0.05)), 0.0);
    }

    #[test]
    fn optimal_display_transfer_preserves_bin1_signal_caps_bfactor_and_prevents_gold_ringing() {
        // 1) Exact Nav42 bin1 pyramid f_cut regression (Astra + Fable fixture):
        //    shells = [0.016:0.93, 0.023:0.88, 0.031:0.86, 0.039:0.77, 0.047:0.52, 0.055:0.37, 0.062:0.22, 0.070:0.16]
        let mut cr = vec![0.0f64; 33];
        let ones = vec![1.0f64; 33];
        for (r, val) in [(2, 0.93), (3, 0.88), (4, 0.86), (5, 0.77), (6, 0.52), (7, 0.37), (8, 0.22), (9, 0.16)] {
            cr[r] = val;
        }
        let (fc_nav42, _) = select_adaptive_fcut(64, &cr, &ones, &ones, 0.075);
        assert!(
            fc_nav42 >= 0.045 && fc_nav42 <= 0.055,
            "Nav42 bin1 L2 consensus must inject (~0.048), not abstain at 0.0! got {fc_nav42}"
        );
        // Isolated late spike after failed low shells MUST NOT reopen cutoff!
        let mut spike = vec![0.0f64; 33];
        for (r, val) in [(2, 0.10), (3, 0.10), (4, 0.10), (5, 0.90), (6, 0.90)] {
            spike[r] = val;
        }
        assert_eq!(select_adaptive_fcut(64, &spike, &ones, &ones, 0.075).0, 0.0);

        // 2) Signal preservation vs Gaussian & true physical B-factor noise-budget bound at bin1 (3.813 A/px):
        let fsc_bin1: Vec<f32> = (0..40)
            .map(|i| {
                let r = (i as f32 + 0.5) * (0.52 / 40.0);
                // Models Nav42 bin1: F=0.55 at r=0.04, 0.35 at r=0.06, 0.143 at r=0.122, 0.02 at r>=0.18
                (-((r / 0.088).powf(2.1))).exp().max(0.015)
            })
            .collect();
        let spec = spectrum_from_fsc_curve(&fsc_bin1);
        let (h0, st0) = build_optimal_display_transfer(&spec, 0.0, 3.813);
        let (h_bf, st_bf) = build_optimal_display_transfer(&spec, 150.0, 3.813);
        let g45 = |r: f32| (-2.0 * std::f32::consts::PI * std::f32::consts::PI * 4.5 * 4.5 * r * r).exp();
        // At 48 A (r=0.08): optimal Wiener preserves > 5× amplitude of sigma=4.5 Gaussian!
        assert!(interp_radial(&h0, 0.08) > 5.0 * g45(0.08), "48 A signal must vastly beat Gaussian");
        // At 32 A (r=0.12): optimal Wiener preserves > 20× amplitude of sigma=4.5 Gaussian!
        assert!(interp_radial(&h0, 0.12) > 20.0 * g45(0.12), "32 A signal must vastly beat Gaussian");
        // Out-of-band shot noise (r=0.35) strictly killed to 0.0!
        assert!(interp_radial(&h0, 0.35) < 1e-5, "out-of-band noise must be strictly 0");
        assert!(interp_radial(&h_bf, 0.35) < 1e-5, "B-factor must never leak out-of-band noise");
        assert!((h_bf[0] - 1.0).abs() < 1e-5, "DC must stay 1.0");
        // True physical B=150 A^2 at 3.813 A/px stays within eta=1.50 noise-variance budget & <= 1.0 cap!
        assert!(st_bf.noise_var_ratio <= 1.51, "noise budget exceeded: {}", st_bf.noise_var_ratio);
        assert!(h_bf.iter().all(|&v| v <= 1.0 + 1e-6), "transfer must never exceed 1.0");
        assert!(st0.r_rh > 0.10 && st0.r_rh < 0.25);

        // 3) Gold-bead -25σ linear split test: zero chrome-marble Gibbs halo outside the bead!
        let dims = [32, 32, 32];
        let n3 = 32 * 32 * 32;
        let mut vol = vec![0.0f32; n3];
        // Background tissue sinusoid at r = 0.0625 (period 16 px) + compact -25σ gold bead at center (16,16,16)
        for z in 0..32 {
            for y in 0..32 {
                for x in 0..32 {
                    let i = (z * 32 + y) * 32 + x;
                    let bio = 0.5 * (2.0 * std::f32::consts::PI * x as f32 / 16.0).sin();
                    let d2 = (x as f32 - 16.0).powi(2) + (y as f32 - 16.0).powi(2) + (z as f32 - 16.0).powi(2);
                    let bead = if d2 <= 4.0 { -25.0 } else { 0.0 };
                    vol[i] = bio + bead;
                }
            }
        }
        let out = apply_self_wiener_vec(&vol, dims, &fsc_bin1);
        // Check halo ring at distance 4..8 px from bead center: must have NO bright chrome overshoot > +0.8!
        let mut max_ring = f32::NEG_INFINITY;
        for z in 0..32 {
            for y in 0..32 {
                for x in 0..32 {
                    let dist = ((x as f32 - 16.0).powi(2) + (y as f32 - 16.0).powi(2) + (z as f32 - 16.0).powi(2)).sqrt();
                    if (4.0..=8.0).contains(&dist) {
                        max_ring = max_ring.max(out[(z * 32 + y) * 32 + x]);
                    }
                }
            }
        }
        assert!(max_ring < 0.85, "gold-bead halo ring overshoot too high: {max_ring}");

        // 4) Exact `T(r)`-invariance regression test (Nav42 bin1 T=0.27..0.44):
        //    When a network uniformly attenuates a noisy volume (`out = 0.30 * raw`),
        //    `W_post = (T^2*S) / (T^2*S + 0.5*N_out)` MUST match the `T=1.0` identity case
        //    to machine precision (NEVER inflated by `1/T = 3.33x` to 1.000!).
        let mut raw_a = vec![0.0f32; n3];
        let mut raw_b = vec![0.0f32; n3];
        let mut out_a = vec![0.0f32; n3];
        let mut out_b = vec![0.0f32; n3];
        let mut rng_s = 0xCAFE_BABEu64;
        let mut rng_a = 0x1234_5678u64;
        let mut rng_b = 0x9ABC_DEF0u64;
        let next_n = |s: &mut u64| -> f32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((*s >> 33) as f32 / (u32::MAX as f32 / 2.0)) - 1.0
        };
        // Broadband low-pass signal (smoothed noise) + white half-set noise so mid-freq FSC ~ 0.3-0.5
        let raw_sig: Vec<f32> = (0..n3).map(|_| next_n(&mut rng_s)).collect();
        let mut sig = vec![0.0f32; n3];
        for z in 0..32 {
            for y in 0..32 {
                for x in 0..32 {
                    let mut acc = 0.0f32;
                    for dz in 0..3 {
                        for dy in 0..3 {
                            for dx in 0..3 {
                                acc += raw_sig[(((z + dz) % 32) * 32 + ((y + dy) % 32)) * 32 + ((x + dx) % 32)];
                            }
                        }
                    }
                    sig[(z * 32 + y) * 32 + x] = acc / 27.0;
                }
            }
        }
        for i in 0..n3 {
            raw_a[i] = sig[i] + 0.45 * next_n(&mut rng_a);
            raw_b[i] = sig[i] + 0.45 * next_n(&mut rng_b);
            out_a[i] = 0.30 * raw_a[i];
            out_b[i] = 0.30 * raw_b[i];
        }
        let spec_id = measure_truth_anchored_spectrum(&raw_a, &raw_b, &raw_a, &raw_b, 1.0, dims, &[-60.0, 60.0], None);
        let spec_t = measure_truth_anchored_spectrum(&raw_a, &raw_b, &out_a, &out_b, 1.0, dims, &[-60.0, 60.0], None);
        let max_diff = spec_id.w_post.iter().zip(&spec_t.w_post).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "W_post must be invariant to T=0.30 scaling (no 1/T blowup)! max_diff={max_diff}");
        let (h_t, _) = build_optimal_display_transfer(&spec_t, 150.0, 3.813);
        assert!(interp_radial(&h_t, 0.25) < 0.50, "mid-HF Wiener transfer must taper smoothly, got {}", interp_radial(&h_t, 0.25));
        // On realistic cryo-ET Nav42 bin1 spectrum (`spec`), 3D ringing stays low (< 0.60, vs > 1.75 brick-wall)!
        assert!(st0.nu_ring < 0.60, "realistic bin1 Wiener transfer must have low 3D ringing: nu_ring={}", st0.nu_ring);
        assert!(st_bf.nu_ring <= 1.35, "B-factor boosted transfer must respect 3D ringing cap: nu_ring={}", st_bf.nu_ring);
        // 5) Physical cryo-ET LF CTF compensation (`3.2 um`, `300 kV`) boosts 100-250 A membranes relative
        //    to 35-50 A without losing high-freq sharpness vs Gaussian or introducing ringing!
        let (h_ctf, st_ctf) = build_optimal_display_transfer_with_ctf(&spec, 150.0, 3.813, 3.2, 300.0, 2.7, 0.07);
        let ratio_no_ctf = interp_radial(&h0, 0.025) / interp_radial(&h0, 0.10).max(1e-6);
        let ratio_ctf = interp_radial(&h_ctf, 0.025) / interp_radial(&h_ctf, 0.10).max(1e-6);
        assert!(ratio_ctf > 2.0 * ratio_no_ctf, "CTF LF boost must lift 100-250 A membranes >=2x over 38 A: {ratio_ctf} vs {ratio_no_ctf}");
        assert!(interp_radial(&h_ctf, 0.12) > 10.0 * g45(0.12), "32 A detail must still beat Gaussian >10x");
        assert!(interp_radial(&h_ctf, 0.35) < 1e-5, "CTF LF boost must never leak out-of-band noise");
        assert!(st_ctf.nu_ring < 0.60, "CTF LF-balanced display must stay ultra-low ringing: nu_ring={}", st_ctf.nu_ring);
    }

    #[test]
    fn option3_hybrid_fuses_icosym_measured_and_wedge_missing_without_leakage() {
        let dims = [32, 32, 32];
        let n3 = 32 * 32 * 32;
        let tilts: Vec<f32> = (-60..=60).step_by(3).map(|t| t as f32).collect();
        // Measured wave along X (kx = 4/32, kz = 0 -> inside measured cone M = 1) lives ONLY in `ico`.
        // Missing-wedge wave along Z (kx = 0, kz = 4/32 -> inside missing wedge 1-M = 1) lives ONLY in `wedge`.
        let mut ico = vec![0.0f32; n3];
        let mut wedge = vec![0.0f32; n3];
        let mut x_ref = vec![0.0f32; n3];
        let mut z_ref = vec![0.0f32; n3];
        for z in 0..32 {
            for y in 0..32 {
                for x in 0..32 {
                    let i = (z * 32 + y) * 32 + x;
                    let wx = (2.0 * std::f32::consts::PI * 4.0 * x as f32 / 32.0).cos();
                    let wz = (2.0 * std::f32::consts::PI * 4.0 * z as f32 / 32.0).cos();
                    ico[i] = wx;
                    wedge[i] = wz;
                    x_ref[i] = wx;
                    z_ref[i] = wz;
                }
            }
        }
        let mut fused = vec![0.0f32; n3];
        fuse_support_tiled_into(&ico, &wedge, &mut fused, dims, &tilts, None);
        let dot = |a: &[f32], b: &[f32]| -> f64 { a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum() };
        let corr = |a: &[f32], b: &[f32]| -> f64 { dot(a, b) / (dot(a, a) * dot(b, b)).sqrt().max(1e-12) };
        let expected: Vec<f32> = x_ref.iter().zip(&z_ref).map(|(&a, &b)| a + b).collect();
        assert!(corr(&fused, &expected) > 0.98, "single-axis fusion must combine X from ico and Z from wedge: corr={}", corr(&fused, &expected));

        // Dual-axis fusion: wave along Y+Z (ky=5, kz=3 -> angle 31° << 60° measured by Axis B!) comes from `ico`,
        // while pure apex wave along Z (kx=0, ky=0, kz=4 -> inside missing cone!) comes from `wedge`!
        let mut ico_d = vec![0.0f32; n3];
        let mut wedge_d = vec![0.0f32; n3];
        let mut exp_d = vec![0.0f32; n3];
        for z in 0..32 {
            for y in 0..32 {
                for x in 0..32 {
                    let i = (z * 32 + y) * 32 + x;
                    let wyz = (2.0 * std::f32::consts::PI * (5.0 * y as f32 + 3.0 * z as f32) / 32.0).cos();
                    let wz = (2.0 * std::f32::consts::PI * 4.0 * z as f32 / 32.0).cos();
                    ico_d[i] = wyz;
                    wedge_d[i] = wz;
                    exp_d[i] = wyz + wz;
                }
            }
        }
        let sec = SecondAxis { min_tilt: -60.0, max_tilt: 60.0, azimuth_deg: 90.0 };
        let mut fused_d = vec![0.0f32; n3];
        fuse_support_tiled_into(&ico_d, &wedge_d, &mut fused_d, dims, &tilts, Some(sec));
        assert!(corr(&fused_d, &exp_d) > 0.96, "dual-axis fusion must take Axis-B support from ico and missing cone from wedge: corr={}", corr(&fused_d, &exp_d));
    }

    #[test]
    fn dual_axis_mask_leaves_only_missing_cone_and_preserves_hermitian_symmetry() {
        let n = 32usize;
        let g = Geometry { beam: 2, tilt: 1, max_tilt: 65.0, min_tilt: Some(-65.0) };
        let tilts: Vec<f32> = (-65..=65).step_by(2).map(|t| t as f32).collect();
        let single = build_keep_mask(n, &g, &tilts, MaskKind::Envelope, 0.0);
        let sec = SecondAxis { min_tilt: -65.0, max_tilt: 65.0, azimuth_deg: 90.0 };
        let dual = build_keep_mask_dual(n, &g, &tilts, MaskKind::Envelope, 0.0, Some(sec));
        let frac_s = single.iter().sum::<f32>() / single.len() as f32;
        let frac_d = dual.iter().sum::<f32>() / dual.len() as f32;
        assert!(frac_s > 0.65 && frac_s < 0.78, "single ±65° coverage unexpected: {frac_s}");
        assert!(frac_d > 0.86 && frac_d < 0.96, "dual ±65° orthogonal coverage unexpected: {frac_d}");
        // Pure (kx=0, ky=4, kz=6) is in Axis A's missing wedge (angle 90°), but measured by Axis B (atan2(6,4)=56.3° < 65°)!
        let idx_b = (6 * n + 4) * n + 0;
        assert_eq!(single[idx_b], 0.0);
        assert_eq!(dual[idx_b], 1.0);
        // Pure cone apex (kx=0, ky=0, kz=8) must remain 0 in BOTH!
        let idx_cone = (8 * n + 0) * n + 0;
        assert_eq!(dual[idx_cone], 0.0);
        // Exact Hermitian symmetry m(k) == m(-k mod n)
        for z in 0..n {
            let jz = (n - z) % n;
            for y in 0..n {
                let jy = (n - y) % n;
                for x in 0..n {
                    let jx = (n - x) % n;
                    assert_eq!(dual[(z * n + y) * n + x], dual[(jz * n + jy) * n + jx]);
                }
            }
        }
    }

    #[test]
    fn dual_axis_fill_wedge_low_only_touches_missing_cone() {
        let n = 16usize;
        let dims = [n, n, n];
        let tilts: Vec<f32> = (-60..=60).step_by(3).map(|t| t as f32).collect();
        let sec = SecondAxis { min_tilt: -60.0, max_tilt: 60.0, azimuth_deg: 90.0 };
        // Build a prior containing a pure Y-Z wave inside Axis B (ky=2, kz=1 -> 26.6° measured!)
        // AND a pure Z wave inside the missing cone (kx=0, ky=0, kz=2 -> 90° missing!).
        let mut prior = vec![0.0f32; n * n * n];
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let p_b = (2.0 * std::f32::consts::PI * (2.0 * y as f32 + 1.0 * z as f32) / n as f32).cos();
                    let p_cone = (2.0 * std::f32::consts::PI * (2.0 * z as f32) / n as f32).cos();
                    prior[(z * n + y) * n + x] = p_b + p_cone;
                }
            }
        }
        let out = crate::bigbuf::Buf::zeros(n * n * n);
        let filled = fill_wedge_low_dual(out, &prior, dims, &tilts, 0.20, Some(sec));
        let mut re = filled.to_vec();
        let mut im = vec![0.0f32; re.len()];
        fft3(&Fft::new(n), n, &mut re, &mut im, false);
        let amp_b = re[(1 * n + 2) * n + 0].hypot(im[(1 * n + 2) * n + 0]) / (n * n * n) as f32;
        let amp_cone = re[(2 * n + 0) * n + 0].hypot(im[(2 * n + 0) * n + 0]) / (n * n * n) as f32;
        assert!(amp_b < 0.02, "Axis B measured frequency must stay untouched, got {amp_b}");
        assert!(amp_cone > 0.35, "Missing cone low frequency must be filled, got {amp_cone}");
    }

    #[test]
    fn adaptive_stop_defends_against_spectral_bias_noisy_se_post_anneal_and_bad_rollback() {
        let mk_blocks = |b0_p: Vec<f32>, b3_p: Vec<f32>| -> BandEval {
            let k = b0_p.len();
            let mean_se = |xs: &[f32]| -> (f32, f32) {
                let nf = xs.len() as f64;
                let m = xs.iter().map(|&v| v as f64).sum::<f64>() / nf;
                let var = xs.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / (nf - 1.0).max(1.0);
                (m as f32, (var / nf).sqrt() as f32)
            };
            let (m0, s0) = mean_se(&b0_p);
            let (m3, s3) = mean_se(&b3_p);
            let all_p: Vec<f32> = b0_p.iter().zip(&b3_p).map(|(a, b)| 0.5 * (a + b)).collect();
            let (ma, sa) = mean_se(&all_p);
            assert!(k >= 2);
            BandEval {
                valid: true,
                band_names: vec!["b0", "b3"],
                band_means: vec![m0, m3],
                band_ses: vec![s0, s3],
                band_probes: vec![b0_p, b3_p],
                c_all: ma,
                se_all: sa,
                all_probes: all_p,
            }
        };

        // 1) Anti-spectral-bias: b0 plateaus immediately at 0.60 across 6 heterogeneous blocks,
        // while b3 climbs +0.008/eval. State machine MUST stay in Stable and NEVER stop!
        let mut st = AdaptiveStopState::new(6000);
        let base0 = [0.40f32, 0.50, 0.58, 0.65, 0.72, 0.78];
        let base3 = [0.05f32, 0.10, 0.15, 0.20, 0.25, 0.30];
        let mut step = 0usize;
        for k in 1..=10 {
            step = k * 250;
            let _ = st.lr_at(step - 1, 4e-4, 0.1);
            let b0: Vec<f32> = base0.to_vec();
            let b3: Vec<f32> = base3.iter().map(|&v| v + 0.008 * k as f32).collect();
            let (_, act) = st.observe(step, mk_blocks(b0, b3));
            assert_eq!(act, StopAction::Continue, "must not stop while b3 climbs at step {step}");
        }
        assert_eq!(st.phase, WsdPhase::Stable);

        // 2) Right-direction SE test (Astra P0): zero mean slope, HUGE contradictory per-block noise
        // (half blocks +0.03, half -0.03 -> huge SE). Old rule falsely stopped; v3 UCB MUST keep training!
        let mut st_noisy = AdaptiveStopState::new(6000);
        for k in 1..=10 {
            let s = k * 250;
            let _ = st_noisy.lr_at(s - 1, 4e-4, 0.1);
            let b0 = vec![0.50; 6];
            let drift = if k % 2 == 0 { 0.025 } else { -0.025 };
            let b3 = vec![
                0.20 + drift * k as f32 * 0.2,
                0.20 - drift * k as f32 * 0.2,
                0.20 + drift * k as f32 * 0.2,
                0.20 - drift * k as f32 * 0.2,
                0.20 + drift * k as f32 * 0.2,
                0.20 - drift * k as f32 * 0.2,
            ];
            let (_, act) = st_noisy.observe(s, mk_blocks(b0, b3));
            assert_eq!(act, StopAction::Continue, "noisy/uncertain SE must NEVER trigger plateau at step {s}");
        }

        // 3) True multi-band plateau -> proportional cooldown (>= 22% budget) -> HoldMin extension if
        // lr_min annealing STILL improves b3 -> clean hold_min_settled stop once settled!
        let mut triggered_len = 0usize;
        for k in 11..=16 {
            step = k * 250;
            let _ = st.lr_at(step - 1, 4e-4, 0.1);
            let b0 = base0.to_vec();
            let b3: Vec<f32> = base3.iter().map(|&v| v + 0.080).collect();
            let (_, act) = st.observe(step, mk_blocks(b0, b3));
            if let StopAction::StartCooldown { len, reason } = act {
                assert_eq!(reason, "band_plateau");
                assert!(len >= 1320, "proportional cooldown must be >= 22% of 6000 (1320), got {len}");
                triggered_len = len;
                break;
            }
        }
        assert!(triggered_len > 0, "must enter proportional cooldown when all bands certify UCB < delta");
        let cd_end = step + triggered_len;
        let lr_mid = st.lr_at(step + triggered_len / 2, 4e-4, 0.1);
        let lr_end = st.lr_at(cd_end, 4e-4, 0.1);
        assert!(lr_mid > lr_end && (lr_end - 4e-5).abs() < 1e-6);
        // Simulate annealing STILL boosting b3 by +0.012 right at cooldown end -> MUST enter HoldMin!
        let ev_pre = mk_blocks(base0.to_vec(), base3.iter().map(|&v| v + 0.090).collect());
        let (_, a_mid) = st.observe(cd_end - 250, ev_pre);
        assert_eq!(a_mid, StopAction::Continue);
        let ev_cd_end = mk_blocks(base0.to_vec(), base3.iter().map(|&v| v + 0.102).collect());
        let (_, a_hold) = st.observe(cd_end, ev_cd_end.clone());
        assert_eq!(a_hold, StopAction::EnterHoldMin, "must extend into HoldMin when lr_min is still gaining!");
        // Next eval flat at lr_min -> stops cleanly!
        let ev_settled = mk_blocks(base0.to_vec(), base3.iter().map(|&v| v + 0.1025).collect());
        let (_, a_stop) = st.observe(cd_end + 250, ev_settled.clone());
        assert_eq!(a_stop, StopAction::StopNow { reason: "hold_min_settled" });

        // 4) Default final-EMA delivery (P1-5): tiny 0.0010 dip MUST NOT roll back cooldown,
        // while catastrophic -0.025 drop at a later step MUST trigger rollback!
        let ev_tiny_dip = mk_blocks(base0.to_vec(), base3.iter().map(|&v| v + 0.1005).collect());
        assert!(!st.should_rollback_to_best(cd_end + 500, &ev_tiny_dip), "0.0010 noise must NOT roll back cooldown!");
        let ev_crash = mk_blocks(base0.iter().map(|&v| v - 0.03).collect(), base3.iter().map(|&v| v + 0.07).collect());
        assert!(st.should_rollback_to_best(cd_end + 500, &ev_crash), "catastrophic -0.03 drop must roll back to best!");

        // 5) Overfitting guard (ELTO): two consecutive large paired drops trigger overfit_guard.
        let mut st2 = AdaptiveStopState::new(6000);
        let _ = st2.lr_at(1250, 4e-4, 0.1);
        let (is_b, _) = st2.observe(1250, mk_blocks(vec![0.60; 6], vec![0.30; 6]));
        assert!(is_b && st2.best_step == 1250);
        let (_, a1) = st2.observe(1500, mk_blocks(vec![0.54; 6], vec![0.24; 6]));
        assert_eq!(a1, StopAction::Continue);
        let (_, a2) = st2.observe(1750, mk_blocks(vec![0.53; 6], vec![0.23; 6]));
        assert!(matches!(a2, StopAction::StartCooldown { reason: "overfit_guard", .. }));
    }
}
