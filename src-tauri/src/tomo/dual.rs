//! Dual-axis electron tomography support: automatic `a`/`b` stack pairing,
//! 3D affine registration (`Vol_B → Vol_A`, handling ~90° specimen rotation,
//! stage shift, and resin/beam shrinkage), tiled 3D Fourier-space combination
//! on the measured union `M_A ∪ M_B`, and seamless handoff to `wedge.rs` for
//! 3D missing-cone filling and Self-Wiener denoising.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::bigbuf::Buf;
use crate::fft::Fft;
use crate::wedge::SecondAxis;

use super::dataset::Dataset;

/// A verified pair of orthogonal/dual-axis tilt series (`*a.st` + `*b.st`, etc.).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DualPair {
    /// Common series base name with the trailing `a`/`b` axis suffix stripped.
    pub base_name: String,
    pub axis_a: PathBuf,
    pub axis_b: PathBuf,
    /// Human-readable reason describing how the pair was detected (`.edf`, filename, subfolder, or 0° ±90° image match).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Smooth 2D Thin-Plate Spline (TPS) residual warping field (IMOD `findwarp`/`warpvol` style)
/// mapping centered Axis A `(xa, ya)` coordinates to residual Axis B voxel shifts `(dxb, dyb, dzb)`
/// on top of the global 3×4 affine matrix so Axis B is resampled in a single cubic pass.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LocalWarpTps {
    pub centers_xy: Vec<[f64; 2]>,
    pub weights: Vec<[f64; 3]>,
    pub poly: [[f64; 3]; 3],
    pub max_resid_px: f64,
}

impl LocalWarpTps {
    #[inline]
    fn phi(r2: f64) -> f64 {
        if r2 > 1e-12 { 0.5 * r2 * r2.ln() } else { 0.0 }
    }

    /// Evaluates the smooth local residual displacement `(dxb, dyb, dzb)` at centered `(xa, ya)`,
    /// clamped softly to `±3.0` voxels so far-border extrapolation remains bounded.
    #[inline]
    pub fn eval(&self, xa: f64, ya: f64) -> [f64; 3] {
        let mut out = [
            self.poly[0][0] + self.poly[0][1] * xa + self.poly[0][2] * ya,
            self.poly[1][0] + self.poly[1][1] * xa + self.poly[1][2] * ya,
            self.poly[2][0] + self.poly[2][1] * xa + self.poly[2][2] * ya,
        ];
        for (c, w) in self.centers_xy.iter().zip(&self.weights) {
            let dx = xa - c[0];
            let dy = ya - c[1];
            let k = Self::phi(dx * dx + dy * dy);
            out[0] += w[0] * k;
            out[1] += w[1] * k;
            out[2] += w[2] * k;
        }
        let cap = (self.max_resid_px * 1.5).clamp(3.0, 12.0);
        [out[0].clamp(-cap, cap), out[1].clamp(-cap, cap), out[2].clamp(-cap, cap)]
    }

    /// Fits a regularized Thin-Plate Spline to `(xa, ya) -> (dxb, dyb, dzb)` residual vectors.
    fn fit(pts: &[([f64; 2], [f64; 3])]) -> Option<Self> {
        let k = pts.len();
        if k < 6 {
            return None;
        }
        let mut phi_sum = 0.0f64;
        let mut phi_cnt = 0usize;
        for i in 0..k {
            for j in (i + 1)..k {
                let dx = pts[i].0[0] - pts[j].0[0];
                let dy = pts[i].0[1] - pts[j].0[1];
                phi_sum += Self::phi(dx * dx + dy * dy);
                phi_cnt += 1;
            }
        }
        let mean_phi = (phi_sum / phi_cnt.max(1) as f64).max(1.0);
        // Scale-invariant smoothing (~1.5% of mean off-diagonal kernel) suppresses sub-0.1 px
        // patch noise while tracking real 0.3–1.5 px plastic-section beam warping cleanly.
        let reg = 0.015 * mean_phi;
        let m = k + 3;
        let mut mat = vec![vec![0.0f64; m]; m];
        for i in 0..k {
            mat[i][i] = reg;
            for j in (i + 1)..k {
                let dx = pts[i].0[0] - pts[j].0[0];
                let dy = pts[i].0[1] - pts[j].0[1];
                let v = Self::phi(dx * dx + dy * dy);
                mat[i][j] = v;
                mat[j][i] = v;
            }
            mat[i][k] = 1.0;
            mat[i][k + 1] = pts[i].0[0];
            mat[i][k + 2] = pts[i].0[1];
            mat[k][i] = 1.0;
            mat[k + 1][i] = pts[i].0[0];
            mat[k + 2][i] = pts[i].0[1];
        }
        let mut rhs = [vec![0.0f64; m], vec![0.0f64; m], vec![0.0f64; m]];
        for i in 0..k {
            for ax in 0..3 {
                rhs[ax][i] = pts[i].1[ax];
            }
        }
        let sols = solve_dense_multi(mat, rhs)?;
        let centers_xy: Vec<[f64; 2]> = pts.iter().map(|p| p.0).collect();
        let weights: Vec<[f64; 3]> = (0..k).map(|i| [sols[0][i], sols[1][i], sols[2][i]]).collect();
        let poly = [
            [sols[0][k], sols[0][k + 1], sols[0][k + 2]],
            [sols[1][k], sols[1][k + 1], sols[1][k + 2]],
            [sols[2][k], sols[2][k + 1], sols[2][k + 2]],
        ];
        let max_resid_px = pts
            .iter()
            .map(|(_, d)| (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt())
            .fold(0.0f64, f64::max);
        Some(Self { centers_xy, weights, poly, max_resid_px })
    }
}

/// Fitted 3D affine + optional local TPS non-linear registration mapping Axis A centered coordinates
/// into Axis B centered coordinates: `p_b - c_b = M * [p_a - c_a, 1] + local_warp(xa, ya)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DualRegistration {
    /// 3×4 affine matrix mapping centered Axis A voxel coordinates → centered Axis B voxel coordinates.
    pub affine_a_to_b: [[f64; 4]; 3],
    /// Measured in-plane rotation of Axis B relative to Axis A (degrees, typically ~±90°).
    pub azimuth_deg: f64,
    /// Center translation `(dx, dy, dz)` in Axis A voxels.
    pub shift_xyz: [f64; 3],
    /// Mean in-plane scale factor (`~1.0`, captures magnification/shrinkage drift).
    pub scale_xy: f64,
    /// Mean normalized cross-correlation across inlier 3D patches (or coarse 2D projection fallback).
    pub ncc: f64,
    /// Number of inlier 3D patches used in the affine fit (0 if coarse rigid fallback).
    pub inliers: usize,
    /// RMS 3D patch residual in voxels after fitting `affine_a_to_b`.
    pub rms_voxels: f64,
    /// Optional smooth 2D Thin-Plate Spline local warp correcting non-linear beam shrinkage/warping.
    #[serde(default)]
    pub local_warp: Option<LocalWarpTps>,
}

/// Splits a tilt-series stem into `(base_name, 'a' | 'b')` for standard IMOD /
/// SerialEM dual-axis naming conventions:
///   - Explicit axis tags: `foo_axisA`/`foo_axisB`, `foo_axis1`/`foo_axis2`,
///     `foo-ax1`/`foo-ax2`, `foo_tiltA`/`foo_tiltB`
///   - Delimited suffix: `foo_a`/`foo_b`, `foo-A`/`foo-B`, `foo.a`/`foo.b`
///   - Digit-preceded suffix: `B134-...-3a`/`3b`, `TS01A`/`TS01B`
///   - Case-transition suffix: `BBa`/`BBb`, `TSa`/`TSb`, `cellA`/`cellB`
/// Ordinary lowercase words such as `lamella` or `slab` return `None`.
pub fn split_axis_suffix(stem: &str) -> Option<(String, char)> {
    let lower = stem.to_ascii_lowercase();
    // Reject obvious half-map / helper stems
    if lower.ends_with("_even") || lower.ends_with("_odd") || lower.ends_with("_full") {
        return None;
    }
    // 1. Explicit axis tokens (case-insensitive)
    for (tok_a, tok_b) in [
        ("axisa", "axisb"),
        ("axis_a", "axis_b"),
        ("axis-a", "axis-b"),
        ("axis1", "axis2"),
        ("axis_1", "axis_2"),
        ("axis-1", "axis-2"),
        ("axa", "axb"),
        ("ax1", "ax2"),
        ("tilta", "tiltb"),
        ("tilt1", "tilt2"),
    ] {
        for (tok, which) in [(tok_a, 'a'), (tok_b, 'b')] {
            if lower.ends_with(tok) && stem.len() > tok.len() {
                let raw_prefix = &stem[..stem.len() - tok.len()];
                let base = raw_prefix.trim_end_matches(['_', '-', '.']);
                if !base.is_empty() {
                    return Some((base.to_string(), which));
                }
            }
        }
    }

    let bytes = stem.as_bytes();
    if bytes.len() < 2 {
        return None;
    }
    let last_raw = *bytes.last()? as char;
    let last = last_raw.to_ascii_lowercase();
    if last != 'a' && last != 'b' {
        return None;
    }
    let prefix = &stem[..stem.len() - 1];
    // 2. Delimited suffix: `foo_a`, `foo-B`, `foo.a`
    if let Some(base) = prefix.strip_suffix(['_', '-', '.']) {
        if !base.is_empty() {
            return Some((base.to_string(), last));
        }
        return None;
    }
    // 3. Digit or case-transition suffix: `B134-3a`, `BBa`, `TSa`, `cellA`
    let prev = prefix.chars().last()?;
    let case_transition = (prev.is_ascii_uppercase() && last_raw.is_ascii_lowercase())
        || (prev.is_ascii_lowercase() && last_raw.is_ascii_uppercase());
    if prev.is_ascii_digit() || case_transition {
        return Some((prefix.to_string(), last));
    }
    None
}

/// Quick check whether a candidate stack file has tilt angles (external `.rawtlt`/`.tlt`/`.mdoc`
/// or embedded SerialEM extended header) and returns `(width, height, n_tilts, pixel_a)`.
fn probe_tilt_stack(path: &Path) -> Option<(usize, usize, usize, Option<f64>)> {
    if !path.is_file() || crate::project_dirs::is_helper(path) {
        return None;
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if !matches!(ext.as_str(), "st" | "mrc" | "mrcs") {
        return None;
    }
    // Fast path: embedded SerialEM header (reads only header + ext header, < 0.2 ms).
    if let Some(h) = crate::formats::mrc::read_tilt_header(path) {
        if h.angles.len() == h.sections && h.angles.len() >= 10 {
            return Some((h.width, h.height, h.sections, h.pixel_a));
        }
    }
    // Fallback: external `.rawtlt` / `.tlt` / `.mdoc` beside the stack.
    let has_ext_angles = ["rawtlt", "tlt", "mdoc"].iter().any(|e| path.with_extension(e).exists())
        || Path::new(&format!("{}.mdoc", path.display())).exists();
    if !has_ext_angles {
        return None;
    }
    let img = super::pipeline::open(path.to_str()?).ok()?;
    let info = img.info();
    if info.size_z < 10 {
        return None;
    }
    let meta = super::geometry::metadata(path.to_str()?, info.size_z).ok()?;
    if meta.angles.len() != info.size_z {
        return None;
    }
    let px = info.pixel_size.map(|_| crate::align::pixel_a(info)).or(meta.pixel_a);
    Some((info.width, info.height, info.size_z, px))
}

fn stacks_compatible(
    a: (usize, usize, usize, Option<f64>),
    b: (usize, usize, usize, Option<f64>),
) -> bool {
    if a.0 != b.0 || a.1 != b.1 {
        return false;
    }
    if let (Some(pa), Some(pb)) = (a.3, b.3) {
        if pa > 0.0 && pb > 0.0 && (pa - pb).abs() > 0.05 * pa.max(pb) {
            return false;
        }
    }
    true
}

/// Loads the closest-to-0° section of a tilt stack into a 128×128 bandpass-filtered,
/// Hann-windowed normalized fingerprint for fast content-based ±90° dual-axis verification.
fn load_zero_tilt_fingerprint(path: &Path) -> Option<Vec<f32>> {
    const N: usize = 128;
    let img = super::pipeline::open(path.to_str()?).ok()?;
    let info = img.info();
    if info.width < 32 || info.height < 32 || info.size_z == 0 {
        return None;
    }
    let z0 = if let Some(h) = crate::formats::mrc::read_tilt_header(path) {
        h.angles
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|(i, _)| i)
            .unwrap_or(info.size_z / 2)
    } else if let Ok(m) = super::geometry::metadata(path.to_str()?, info.size_z) {
        m.angles
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|(i, _)| i)
            .unwrap_or(info.size_z / 2)
    } else {
        info.size_z / 2
    }
    .min(info.size_z - 1);

    let (page_idx, sample) = info.locate(0, z0, 0);
    let planes = img.page(page_idx).ok()?;
    let p = &planes[sample.min(planes.len() - 1)];
    let (w, h) = (p.w, p.h);

    // Box-downsample to N x N
    let mut small = vec![0.0f32; N * N];
    for iy in 0..N {
        let y0 = (iy * h) / N;
        let y1 = (((iy + 1) * h) / N).max(y0 + 1).min(h);
        for ix in 0..N {
            let x0 = (ix * w) / N;
            let x1 = (((ix + 1) * w) / N).max(x0 + 1).min(w);
            let mut acc = 0.0f64;
            let mut cnt = 0usize;
            for y in y0..y1 {
                let row = y * w;
                for x in x0..x1 {
                    let v = p.data.get_f64(row + x);
                    if v.is_finite() {
                        acc += v;
                        cnt += 1;
                    }
                }
            }
            small[iy * N + ix] = if cnt > 0 { (acc / cnt as f64) as f32 } else { 0.0 };
        }
    }

    // Fast separable box-blur bandpass: blur(r=1) - blur(r=12)
    let box_blur = |src: &[f32], r: usize| -> Vec<f32> {
        let mut tmp = vec![0.0f32; N * N];
        let mut out = vec![0.0f32; N * N];
        for y in 0..N {
            for x in 0..N {
                let x0 = x.saturating_sub(r);
                let x1 = (x + r + 1).min(N);
                let mut s = 0.0f32;
                for k in x0..x1 {
                    s += src[y * N + k];
                }
                tmp[y * N + x] = s / (x1 - x0) as f32;
            }
        }
        for y in 0..N {
            let y0 = y.saturating_sub(r);
            let y1 = (y + r + 1).min(N);
            for x in 0..N {
                let mut s = 0.0f32;
                for k in y0..y1 {
                    s += tmp[k * N + x];
                }
                out[y * N + x] = s / (y1 - y0) as f32;
            }
        }
        out
    };
    let lo = box_blur(&small, 1);
    let hi = box_blur(&small, 12);
    let mut bp = vec![0.0f32; N * N];
    let mut mean = 0.0f64;
    for i in 0..N * N {
        let v = lo[i] - hi[i];
        bp[i] = v;
        mean += v as f64;
    }
    mean /= (N * N) as f64;
    let mut var = 0.0f64;
    for v in &bp {
        let d = *v as f64 - mean;
        var += d * d;
    }
    let sd = (var / (N * N) as f64).sqrt();
    if sd < 1e-6 {
        return None;
    }
    let hann: Vec<f32> = (0..N)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / (N - 1) as f32).cos()))
        .collect();
    for y in 0..N {
        for x in 0..N {
            let idx = y * N + x;
            bp[idx] = ((bp[idx] as f64 - mean) / sd) as f32 * hann[y] * hann[x];
        }
    }
    Some(bp)
}

/// Computes `(z_90, best_angle_90_deg, z_0)` comparing two 128×128 0°-tilt fingerprints
/// across orthogonal rotations `±[65°..115°]` vs unrotated/flipped controls `0°/180° ± 20°`.
fn zero_tilt_orthogonal_score(fp_a: &[f32], fp_b: &[f32]) -> (f64, f64, f64) {
    const N: usize = 128;
    let fft = Fft::new(N);
    let mut fa_re = fp_a.to_vec();
    let mut fa_im = vec![0.0f32; N * N];
    fft2_inplace(&fft, &fft, N, N, &mut fa_re, &mut fa_im, false);

    let center = (N - 1) as f32 * 0.5;
    let eval_angle = |ang_deg: f64| -> f64 {
        let rad = (ang_deg as f32).to_radians();
        let (sn, cs) = rad.sin_cos();
        let mut br = vec![0.0f32; N * N];
        for y in 0..N {
            let dy = y as f32 - center;
            for x in 0..N {
                let dx = x as f32 - center;
                let sx = center + cs * dx + sn * dy;
                let sy = center - sn * dx + cs * dy;
                let ix = sx.floor() as isize;
                let iy = sy.floor() as isize;
                if ix >= 0 && ix + 1 < N as isize && iy >= 0 && iy + 1 < N as isize {
                    let fx = sx - ix as f32;
                    let fy = sy - iy as f32;
                    let i0 = iy as usize * N + ix as usize;
                    let v00 = fp_b[i0];
                    let v10 = fp_b[i0 + 1];
                    let v01 = fp_b[i0 + N];
                    let v11 = fp_b[i0 + N + 1];
                    br[y * N + x] = (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy)
                        + (v01 * (1.0 - fx) + v11 * fx) * fy;
                }
            }
        }
        let mut fb_im = vec![0.0f32; N * N];
        fft2_inplace(&fft, &fft, N, N, &mut br, &mut fb_im, false);
        let mut cc_re = vec![0.0f32; N * N];
        let mut cc_im = vec![0.0f32; N * N];
        for i in 0..N * N {
            // Fa * conj(Fb)
            cc_re[i] = fa_re[i] * br[i] + fa_im[i] * fb_im[i];
            cc_im[i] = fa_im[i] * br[i] - fa_re[i] * fb_im[i];
        }
        fft2_inplace(&fft, &fft, N, N, &mut cc_re, &mut cc_im, true);
        let mut sum = 0.0f64;
        let mut sum2 = 0.0f64;
        let mut mx = f64::NEG_INFINITY;
        for &v in &cc_re {
            let vf = v as f64;
            sum += vf;
            sum2 += vf * vf;
            if vf > mx {
                mx = vf;
            }
        }
        let n = (N * N) as f64;
        let mean = sum / n;
        let sd = (sum2 / n - mean * mean).max(1e-12).sqrt();
        (mx - mean) / sd
    };

    let mut best_90 = (f64::NEG_INFINITY, 90.0f64);
    for step in 0..=10 {
        let a = 65.0 + step as f64 * 5.0;
        for ang in [a, -a] {
            let z = eval_angle(ang);
            if z > best_90.0 {
                best_90 = (z, ang);
            }
        }
    }
    let mut best_0 = f64::NEG_INFINITY;
    for ang in [-20.0, -10.0, 0.0, 10.0, 20.0, 160.0, 170.0, 180.0, -170.0, -160.0] {
        let z = eval_angle(ang);
        if z > best_0 {
            best_0 = z;
        }
    }
    (best_90.0, best_90.1, best_0)
}

/// Reads IMOD `.edf` dual-axis project files in `dir`, returning `(base_name)` entries
/// explicitly declared as `Setup.AxisType=dual`.
fn edf_dual_bases(dir: &Path) -> Vec<String> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut bases = Vec::new();
    for entry in rd.flatten() {
        let p = entry.path();
        if !p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("edf")) {
            continue;
        }
        let Ok(txt) = std::fs::read_to_string(&p) else { continue };
        let mut is_dual = false;
        let mut dataset = None;
        for line in txt.lines().map(str::trim) {
            if let Some((k, v)) = line.split_once('=') {
                let k = k.trim();
                let v = v.trim();
                if k.eq_ignore_ascii_case("Setup.AxisType") && v.eq_ignore_ascii_case("dual") {
                    is_dual = true;
                } else if k.eq_ignore_ascii_case("Setup.DatasetName") && !v.is_empty() {
                    dataset = Some(v.to_string());
                }
            }
        }
        if is_dual {
            if let Some(base) = dataset.or_else(|| p.file_stem().map(|s| s.to_string_lossy().into_owned())) {
                bases.push(base);
            }
        }
    }
    bases
}

fn dir_axis_tag(dir_name: &str) -> Option<char> {
    match dir_name.to_ascii_lowercase().as_str() {
        "a" | "axisa" | "axis_a" | "axis-a" | "axis1" | "axis_1" | "axis-1" | "tilta" | "tilt1" => Some('a'),
        "b" | "axisb" | "axis_b" | "axis-b" | "axis2" | "axis_2" | "axis-2" | "tiltb" | "tilt2" => Some('b'),
        _ => None,
    }
}

fn longest_common_base(a: &str, b: &str) -> String {
    let mut end = 0usize;
    for ((i, ca), cb) in a.char_indices().zip(b.chars()) {
        if ca.eq_ignore_ascii_case(&cb) {
            end = i + ca.len_utf8();
        } else {
            break;
        }
    }
    let trimmed = a[..end].trim_end_matches(['_', '-', '.', ' ']);
    if trimmed.len() >= 2 {
        trimmed.to_string()
    } else {
        format!("{a}+{b}")
    }
}

/// 3-Tier automatic dual-axis scanner across all tilt series discovered in a folder:
///   - Tier 1: Explicit IMOD `.edf` dual-axis project declaration (`Setup.AxisType=dual`).
///   - Tier 2: Broad naming (`BBa`/`BBb`, `*_a`/`*_b`, `*_axis1`/`*_axis2`, all-lowercase exact
///             `<prefix>a`/`<prefix>b` siblings, or `axisA/`+`axisB/` subfolders) + header check
///             + duplicate-scan guard.
///   - Tier 3: Content-based 0°-view `±90°` image fingerprinting (`Z_90 >= 9.0` and
///             `Z_90 >= Z_0 + 2.0`), pairing arbitrarily named orthogonal dual-axis stacks with
///             zero filename clues!
pub fn detect_pairs_in_folder(stacks: &[(String, PathBuf)]) -> Vec<DualPair> {
    use std::collections::{BTreeMap, BTreeSet};

    // Probe every candidate stack once
    let mut probed: Vec<(String, PathBuf, (usize, usize, usize, Option<f64>))> = Vec::new();
    for (stem, p) in stacks {
        if let Some(meta) = probe_tilt_stack(p) {
            probed.push((stem.clone(), p.clone(), meta));
        }
    }
    if probed.len() < 2 {
        return Vec::new();
    }

    let mut used: BTreeSet<PathBuf> = BTreeSet::new();
    let mut pairs: Vec<DualPair> = Vec::new();
    let mut fp_cache: BTreeMap<PathBuf, Option<Vec<f32>>> = BTreeMap::new();
    let mut get_fp = |p: &Path| -> Option<Vec<f32>> {
        if let Some(v) = fp_cache.get(p) {
            return v.clone();
        }
        let v = load_zero_tilt_fingerprint(p);
        fp_cache.insert(p.to_path_buf(), v.clone());
        v
    };

    // Group by parent directory
    let mut by_dir: BTreeMap<PathBuf, Vec<usize>> = BTreeMap::new();
    for (i, (_, p, _)) in probed.iter().enumerate() {
        if let Some(dir) = p.parent() {
            by_dir.entry(dir.to_path_buf()).or_default().push(i);
        }
    }

    // ---- Tier 1: Explicit IMOD `.edf` project declarations ----
    for (dir, idxs) in &by_dir {
        for base in edf_dual_bases(dir) {
            let bl = base.to_ascii_lowercase();
            let mut ia = None;
            let mut ib = None;
            for &i in idxs {
                if used.contains(&probed[i].1) {
                    continue;
                }
                let sl = probed[i].0.to_ascii_lowercase();
                if sl == format!("{bl}a") || sl == format!("{bl}_a") || sl == format!("{bl}-a") {
                    ia = Some(i);
                } else if sl == format!("{bl}b") || sl == format!("{bl}_b") || sl == format!("{bl}-b") {
                    ib = Some(i);
                }
            }
            if let (Some(a), Some(b)) = (ia, ib) {
                if stacks_compatible(probed[a].2, probed[b].2) {
                    used.insert(probed[a].1.clone());
                    used.insert(probed[b].1.clone());
                    pairs.push(DualPair {
                        base_name: base,
                        axis_a: probed[a].1.clone(),
                        axis_b: probed[b].1.clone(),
                        reason: Some("IMOD .edf 双轴工程配置自动识别".into()),
                    });
                }
            }
        }
    }

    // ---- Tier 2a & 2b: Same-directory naming pairs (explicit tokens, case-transition, or exact <prefix>a/<prefix>b siblings) ----
    for (_dir, idxs) in &by_dir {
        // First pass: split_axis_suffix
        let mut buckets: BTreeMap<String, (Option<usize>, Option<usize>, String)> = BTreeMap::new();
        for &i in idxs {
            if used.contains(&probed[i].1) {
                continue;
            }
            if let Some((base, which)) = split_axis_suffix(&probed[i].0) {
                let key = base.to_ascii_lowercase();
                let entry = buckets.entry(key).or_insert((None, None, base));
                if which == 'a' && entry.0.is_none() {
                    entry.0 = Some(i);
                } else if which == 'b' && entry.1.is_none() {
                    entry.1 = Some(i);
                }
            }
        }
        // Second pass: exact 1-char `<prefix>a` + `<prefix>b` siblings in the same folder
        // (catches all-lowercase `cella.st` + `cellb.st` ONLY when both stacks physically exist!)
        let mut raw_ab: BTreeMap<String, (Option<usize>, Option<usize>, String)> = BTreeMap::new();
        for &i in idxs {
            if used.contains(&probed[i].1) {
                continue;
            }
            let st = &probed[i].0;
            if st.len() >= 2 {
                let last = st.chars().last().unwrap().to_ascii_lowercase();
                if last == 'a' || last == 'b' {
                    let pref = &st[..st.len() - 1];
                    let pl = pref.to_ascii_lowercase();
                    if !pl.ends_with("_even") && !pl.ends_with("_odd") {
                        let e = raw_ab.entry(pl).or_insert((None, None, pref.to_string()));
                        if last == 'a' && e.0.is_none() {
                            e.0 = Some(i);
                        } else if last == 'b' && e.1.is_none() {
                            e.1 = Some(i);
                        }
                    }
                }
            }
        }
        for (k, v) in raw_ab {
            if v.0.is_some() && v.1.is_some() {
                buckets.entry(k).or_insert(v);
            }
        }

        for (_k, (oa, ob, base)) in buckets {
            let (Some(a), Some(b)) = (oa, ob) else { continue };
            if used.contains(&probed[a].1) || used.contains(&probed[b].1) {
                continue;
            }
            if !stacks_compatible(probed[a].2, probed[b].2) {
                continue;
            }
            // Fast 0°-view verification: reject unrotated duplicate scans, enrich reason when confirmed
            let mut reason = "双轴命名配对 + 几何头校验确认".to_string();
            if let (Some(fa), Some(fb)) = (get_fp(&probed[a].1), get_fp(&probed[b].1)) {
                let (z90, ang90, z0) = zero_tilt_orthogonal_score(&fa, &fb);
                if z0 > 12.0 && z0 > z90 + 4.0 {
                    // Clearly an unrotated repeat scan of the same axis, NOT a dual-axis pair
                    continue;
                }
                if z90 >= 8.0 {
                    reason = format!("双轴命名 + 0°图像 {:+.0}° 配准确认 (Z={z90:.1})", ang90);
                }
            }
            used.insert(probed[a].1.clone());
            used.insert(probed[b].1.clone());
            pairs.push(DualPair {
                base_name: base,
                axis_a: probed[a].1.clone(),
                axis_b: probed[b].1.clone(),
                reason: Some(reason),
            });
        }
    }

    // ---- Tier 2c: Sibling `axisA/` + `axisB/` (or `a/` + `b/`) subfolder pairs ----
    let mut sub_buckets: BTreeMap<(PathBuf, String), (Option<usize>, Option<usize>, String)> = BTreeMap::new();
    for (i, (stem, p, _)) in probed.iter().enumerate() {
        if used.contains(p) {
            continue;
        }
        let Some(parent) = p.parent() else { continue };
        let Some(grand) = parent.parent() else { continue };
        let Some(dir_name) = parent.file_name().and_then(|s| s.to_str()) else { continue };
        let Some(which) = dir_axis_tag(dir_name) else { continue };
        let norm_stem = split_axis_suffix(stem).map(|(b, _)| b).unwrap_or_else(|| stem.clone());
        let key = (grand.to_path_buf(), norm_stem.to_ascii_lowercase());
        let e = sub_buckets.entry(key).or_insert((None, None, norm_stem));
        if which == 'a' && e.0.is_none() {
            e.0 = Some(i);
        } else if which == 'b' && e.1.is_none() {
            e.1 = Some(i);
        }
    }
    for (_k, (oa, ob, base)) in sub_buckets {
        let (Some(a), Some(b)) = (oa, ob) else { continue };
        if used.contains(&probed[a].1) || used.contains(&probed[b].1) {
            continue;
        }
        if stacks_compatible(probed[a].2, probed[b].2) {
            used.insert(probed[a].1.clone());
            used.insert(probed[b].1.clone());
            pairs.push(DualPair {
                base_name: base,
                axis_a: probed[a].1.clone(),
                axis_b: probed[b].1.clone(),
                reason: Some("子目录 (axisA/axisB) 自动配对识别".into()),
            });
        }
    }

    // ---- Tier 3: Content-based 0°-view ±90° image fingerprinting (zero naming dependency!) ----
    for (_dir, idxs) in &by_dir {
        let rem: Vec<usize> = idxs.iter().copied().filter(|&i| !used.contains(&probed[i].1)).collect();
        if rem.len() < 2 || rem.len() > 24 {
            continue;
        }
        // Score every compatible unpaired pair (i, j)
        let mut best_for: BTreeMap<usize, (usize, f64, f64)> = BTreeMap::new();
        for a_pos in 0..rem.len() {
            let i = rem[a_pos];
            let Some(fa) = get_fp(&probed[i].1) else { continue };
            for &j in &rem[a_pos + 1..] {
                if !stacks_compatible(probed[i].2, probed[j].2) {
                    continue;
                }
                let Some(fb) = get_fp(&probed[j].1) else { continue };
                let (z90, ang90, z0) = zero_tilt_orthogonal_score(&fa, &fb);
                if z90 >= 9.0 && z90 >= z0 + 2.0 {
                    if best_for.get(&i).is_none_or(|b| z90 > b.1) {
                        best_for.insert(i, (j, z90, ang90));
                    }
                    if best_for.get(&j).is_none_or(|b| z90 > b.1) {
                        best_for.insert(j, (i, z90, -ang90));
                    }
                }
            }
        }
        // Accept only mutual-best orthogonal matches so pairing is unique & symmetric
        let mut candidates: Vec<(usize, usize, f64, f64)> = Vec::new();
        for (&i, &(j, z90, ang90)) in &best_for {
            if i < j && best_for.get(&j).is_some_and(|&(back, _, _)| back == i) {
                candidates.push((i, j, z90, ang90));
            }
        }
        candidates.sort_by(|x, y| y.2.total_cmp(&x.2));
        for (i, j, z90, ang90) in candidates {
            if used.contains(&probed[i].1) || used.contains(&probed[j].1) {
                continue;
            }
            let (ia, ib) = if crate::formats::sequence::natural_cmp(&probed[i].0, &probed[j].0).is_le() {
                (i, j)
            } else {
                (j, i)
            };
            let base = longest_common_base(&probed[ia].0, &probed[ib].0);
            used.insert(probed[ia].1.clone());
            used.insert(probed[ib].1.clone());
            pairs.push(DualPair {
                base_name: base,
                axis_a: probed[ia].1.clone(),
                axis_b: probed[ib].1.clone(),
                reason: Some(format!("0°图像内容自动识别双轴 ({:+.0}° 旋转配准, Z={z90:.1})", ang90)),
            });
        }
    }

    pairs
}

/// Checks whether `path` belongs to a valid dual-axis pair in its directory,
/// returning canonical `(axis_a, axis_b)` regardless of whether `path` is Axis A or Axis B.
/// Uses the same 3-tier detection (`.edf` -> broad naming -> 0°-view ±90° image fingerprint).
pub fn detect_pair(path: &Path) -> Option<DualPair> {
    let dir = path.parent()?;
    let mut stacks = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
            if matches!(ext.as_str(), "st" | "mrc" | "mrcs") && !crate::project_dirs::is_helper(&p) {
                let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                stacks.push((stem, p));
            }
        }
    }
    // Also check sibling axisA/axisB folder if parent has an axis tag
    if let (Some(grand), Some(dname)) = (dir.parent(), dir.file_name().and_then(|s| s.to_str())) {
        if let Some(which) = dir_axis_tag(dname) {
            if let Ok(grd) = std::fs::read_dir(grand) {
                for sib in grd.flatten() {
                    let sp = sib.path();
                    if sp.is_dir() && sp != dir {
                        if let Some(sname) = sp.file_name().and_then(|s| s.to_str()) {
                            if dir_axis_tag(sname).is_some_and(|w| w != which) {
                                if let Ok(srd) = std::fs::read_dir(&sp) {
                                    for e in srd.flatten() {
                                        let p = e.path();
                                        let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                                        if matches!(ext.as_str(), "st" | "mrc" | "mrcs") && !crate::project_dirs::is_helper(&p) {
                                            let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                                            stacks.push((stem, p));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    detect_pairs_in_folder(&stacks)
        .into_iter()
        .find(|p| p.axis_a == path || p.axis_b == path)
}

// ---- Low-level 2D/3D FFT & resampling helpers ----

fn fft2_inplace(fx: &Fft, fy: &Fft, w: usize, h: usize, re: &mut [f32], im: &mut [f32], inverse: bool) {
    if inverse {
        im.iter_mut().for_each(|v| *v = -*v);
    }
    for y in 0..h {
        let r0 = y * w;
        fx.run(&mut re[r0..r0 + w], &mut im[r0..r0 + w]);
    }
    let (mut cr, mut ci) = (vec![0f32; h], vec![0f32; h]);
    for x in 0..w {
        for y in 0..h {
            cr[y] = re[y * w + x];
            ci[y] = im[y * w + x];
        }
        fy.run(&mut cr, &mut ci);
        for y in 0..h {
            re[y * w + x] = cr[y];
            im[y * w + x] = ci[y];
        }
    }
    if inverse {
        let s = 1.0 / (w * h) as f32;
        for (r, i) in re.iter_mut().zip(im.iter_mut()) {
            *r *= s;
            *i = -*i * s;
        }
    }
}

fn fft3_rect(fx: &Fft, fy: &Fft, fz: &Fft, w: usize, h: usize, d: usize, re: &mut [f32], im: &mut [f32], inverse: bool) {
    if inverse {
        im.par_iter_mut().for_each(|v| *v = -*v);
    }
    let plane = w * h;
    re.par_chunks_mut(plane).zip(im.par_chunks_mut(plane)).for_each(|(rp, ip)| {
        for y in 0..h {
            let r0 = y * w;
            fx.run(&mut rp[r0..r0 + w], &mut ip[r0..r0 + w]);
        }
        let (mut cr, mut ci) = (vec![0f32; h], vec![0f32; h]);
        for x in 0..w {
            for y in 0..h {
                cr[y] = rp[y * w + x];
                ci[y] = ip[y * w + x];
            }
            fy.run(&mut cr, &mut ci);
            for y in 0..h {
                rp[y * w + x] = cr[y];
                ip[y * w + x] = ci[y];
            }
        }
    });
    let cols: Vec<(Vec<f32>, Vec<f32>)> = (0..plane)
        .into_par_iter()
        .map(|c| {
            let mut cr: Vec<f32> = (0..d).map(|z| re[z * plane + c]).collect();
            let mut ci: Vec<f32> = (0..d).map(|z| im[z * plane + c]).collect();
            fz.run(&mut cr, &mut ci);
            (cr, ci)
        })
        .collect();
    re.par_chunks_mut(plane).zip(im.par_chunks_mut(plane)).enumerate().for_each(|(z, (rp, ip))| {
        for c in 0..plane {
            rp[c] = cols[c].0[z];
            ip[c] = cols[c].1[z];
        }
    });
    if inverse {
        let s = 1.0 / (w * h * d) as f32;
        re.par_iter_mut().zip(im.par_iter_mut()).for_each(|(r, i)| {
            *r *= s;
            *i = -*i * s;
        });
    }
}

/// Unser (1991) exact 1D causal + anti-causal cubic B-spline IIR prefilter (mirror boundary).
/// Transforms voxel samples `s[i]` in-place into cubic B-spline coefficients `c[i]` such that
/// evaluating the positive C2 cubic B-spline basis reproduces `s[i]` exactly at integer coordinates
/// while raising half-pixel MTF from Catmull-Rom's 0.885/0.72 to 0.960/0.830 at r=0.30/0.40.
fn prefilter_bspline3_1d(line: &mut [f32]) {
    let n = line.len();
    if n < 2 {
        return;
    }
    const Z1: f64 = -0.267_949_192_431_122_7; // sqrt(3) - 2
    const LAMBDA: f64 = 6.0;
    for v in line.iter_mut() {
        *v = (*v as f64 * LAMBDA) as f32;
    }
    // Mirror-boundary causal initialization: exact to f64 precision within 24 taps (|Z1|^24 < 1e-14).
    let horizon = n.min(24);
    let mut sum = line[0] as f64;
    let mut zn = Z1;
    let period = 2 * (n - 1);
    for k in 1..horizon {
        let m = k % period;
        let idx = if m < n { m } else { period - m };
        sum += zn * line[idx] as f64;
        zn *= Z1;
    }
    let denom = 1.0 - Z1.powi(period.min(60) as i32);
    let mut prev = if denom.abs() > 1e-12 { sum / denom } else { sum };
    line[0] = prev as f32;
    for v in line.iter_mut().skip(1) {
        prev = *v as f64 + Z1 * prev;
        *v = prev as f32;
    }
    // Anti-causal mirror-boundary recursion.
    let mut next = (Z1 / (Z1 * Z1 - 1.0)) * (line[n - 1] as f64 + Z1 * line[n - 2] as f64);
    line[n - 1] = next as f32;
    for i in (0..n - 1).rev() {
        next = Z1 * (next - line[i] as f64);
        line[i] = next as f32;
    }
}

/// Applies separable 3D cubic B-spline prefiltering (`X → Y → Z`) returning a coefficient buffer.
fn prefilter_bspline3_3d(vol: &[f32], dims: [usize; 3]) -> Buf {
    let [w, h, d] = dims;
    let plane = w * h;
    let mut coeff = Buf::from_fn(vol.len(), |i| if vol[i].is_finite() { vol[i] } else { 0.0 });
    // Pass 1: along X and Y in parallel per Z slice.
    coeff.par_chunks_mut(plane).for_each(|sl| {
        for y in 0..h {
            prefilter_bspline3_1d(&mut sl[y * w..(y + 1) * w]);
        }
        let mut col = vec![0.0f32; h];
        for x in 0..w {
            for y in 0..h {
                col[y] = sl[y * w + x];
            }
            prefilter_bspline3_1d(&mut col);
            for y in 0..h {
                sl[y * w + x] = col[y];
            }
        }
    });
    // Pass 2: along Z in parallel over Y rows.
    if d >= 2 {
        let rows: Vec<Vec<f32>> = (0..h)
            .into_par_iter()
            .map(|y| {
                let mut slab = vec![0.0f32; d * w];
                let mut col = vec![0.0f32; d];
                for x in 0..w {
                    for z in 0..d {
                        col[z] = coeff[z * plane + y * w + x];
                    }
                    prefilter_bspline3_1d(&mut col);
                    for z in 0..d {
                        slab[z * w + x] = col[z];
                    }
                }
                slab
            })
            .collect();
        coeff.par_chunks_mut(plane).enumerate().for_each(|(z, sl)| {
            for y in 0..h {
                sl[y * w..(y + 1) * w].copy_from_slice(&rows[y][z * w..(z + 1) * w]);
            }
        });
    }
    coeff
}

#[inline]
fn bspline3_weights(t: f64) -> [f32; 4] {
    let om = 1.0 - t;
    let t2 = t * t;
    let t3 = t2 * t;
    [
        (om * om * om / 6.0) as f32,
        ((3.0 * t3 - 6.0 * t2 + 4.0) / 6.0) as f32,
        ((-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0) as f32,
        (t3 / 6.0) as f32,
    ]
}

/// Evaluates a prefiltered 3D cubic B-spline volume (`coeff`) at continuous voxel `(x, y, z)`
/// using mirror-clamped indices at volume boundaries (exact Unser 1991 cubic B-spline).
#[inline]
fn sample_bspline3(coeff: &[f32], dims: [usize; 3], x: f64, y: f64, z: f64) -> Option<f32> {
    let [w, h, d] = dims;
    if x < 0.0 || y < 0.0 || z < 0.0 || x > (w - 1) as f64 || y > (h - 1) as f64 || z > (d - 1) as f64 {
        return None;
    }
    let xi = x.floor() as isize;
    let yi = y.floor() as isize;
    let zi = z.floor() as isize;
    let wx = bspline3_weights(x - xi as f64);
    let wy = bspline3_weights(y - yi as f64);
    let wz = bspline3_weights(z - zi as f64);
    let mirror = |v: isize, lim: usize| -> usize {
        if lim <= 1 {
            return 0;
        }
        let max_i = lim as isize - 1;
        let mut idx = v;
        if idx < 0 {
            idx = -idx;
        }
        if idx > max_i {
            idx = (2 * max_i - idx).clamp(0, max_i);
        }
        idx as usize
    };
    let xs = [mirror(xi - 1, w), mirror(xi, w), mirror(xi + 1, w), mirror(xi + 2, w)];
    let ys = [mirror(yi - 1, h), mirror(yi, h), mirror(yi + 1, h), mirror(yi + 2, h)];
    let zs = [mirror(zi - 1, d), mirror(zi, d), mirror(zi + 1, d), mirror(zi + 2, d)];
    let wh = w * h;
    let mut val = 0.0f32;
    for kz in 0..4 {
        let z_off = zs[kz] * wh;
        let mut sy = 0.0f32;
        for ky in 0..4 {
            let row = z_off + ys[ky] * w;
            let sx = wx[0] * coeff[row + xs[0]]
                + wx[1] * coeff[row + xs[1]]
                + wx[2] * coeff[row + xs[2]]
                + wx[3] * coeff[row + xs[3]];
            sy += wy[ky] * sx;
        }
        val += wz[kz] * sy;
    }
    Some(val)
}

#[inline]
fn sample_trilinear(vol: &[f32], dims: [usize; 3], x: f64, y: f64, z: f64) -> Option<f32> {
    let [w, h, d] = dims;
    if x < 0.0 || y < 0.0 || z < 0.0 || x > (w - 1) as f64 || y > (h - 1) as f64 || z > (d - 1) as f64 {
        return None;
    }
    let x0 = (x.floor() as usize).min(w - 1);
    let y0 = (y.floor() as usize).min(h - 1);
    let z0 = (z.floor() as usize).min(d - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let z1 = (z0 + 1).min(d - 1);
    let fx = (x - x0 as f64) as f32;
    let fy = (y - y0 as f64) as f32;
    let fz = (z - z0 as f64) as f32;
    let at = |ix: usize, iy: usize, iz: usize| vol[(iz * h + iy) * w + ix];
    let c00 = at(x0, y0, z0) * (1.0 - fx) + at(x1, y0, z0) * fx;
    let c10 = at(x0, y1, z0) * (1.0 - fx) + at(x1, y1, z0) * fx;
    let c01 = at(x0, y0, z1) * (1.0 - fx) + at(x1, y0, z1) * fx;
    let c11 = at(x0, y1, z1) * (1.0 - fx) + at(x1, y1, z1) * fx;
    let c0 = c00 * (1.0 - fy) + c10 * fy;
    let c1 = c01 * (1.0 - fy) + c11 * fy;
    Some(c0 * (1.0 - fz) + c1 * fz)
}

#[inline]
fn sample_bilinear_2d(img: &[f32], w: usize, h: usize, x: f64, y: f64) -> f32 {
    if x < 0.0 || y < 0.0 || x > (w - 1) as f64 || y > (h - 1) as f64 {
        return 0.0;
    }
    let x0 = (x.floor() as usize).min(w - 1);
    let y0 = (y.floor() as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = (x - x0 as f64) as f32;
    let fy = (y - y0 as f64) as f32;
    let c0 = img[y0 * w + x0] * (1.0 - fx) + img[y0 * w + x1] * fx;
    let c1 = img[y1 * w + x0] * (1.0 - fx) + img[y1 * w + x1] * fx;
    c0 * (1.0 - fy) + c1 * fy
}

/// Central Z-slab projection downsampled into an `s × s` square, zero-mean unit-std, Hann-windowed.
fn coarse_z_proj(vol: &[f32], dims: [usize; 3], s: usize) -> Vec<f32> {
    let [w, h, d] = dims;
    let z0 = d / 5;
    let z1 = (d - z0).max(z0 + 1);
    let mut raw = vec![0.0f64; w * h];
    for z in z0..z1 {
        let sl = &vol[z * w * h..(z + 1) * w * h];
        for i in 0..w * h {
            let v = sl[i];
            if v.is_finite() {
                raw[i] += v as f64;
            }
        }
    }
    let inv_z = 1.0 / (z1 - z0) as f64;
    let mut out = vec![0.0f32; s * s];
    let sx = w as f64 / s as f64;
    let sy = h as f64 / s as f64;
    for y in 0..s {
        let y0 = ((y as f64) * sy).floor() as usize;
        let y1 = (((y + 1) as f64) * sy).ceil().min(h as f64) as usize;
        for x in 0..s {
            let x0 = ((x as f64) * sx).floor() as usize;
            let x1 = (((x + 1) as f64) * sx).ceil().min(w as f64) as usize;
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            for yy in y0..y1.max(y0 + 1) {
                for xx in x0..x1.max(x0 + 1) {
                    sum += raw[yy * w + xx];
                    cnt += 1;
                }
            }
            out[y * s + x] = (sum * inv_z / cnt.max(1) as f64) as f32;
        }
    }
    // Bandpass + normalize
    let fft = Fft::new(s);
    let mean = out.iter().map(|&v| v as f64).sum::<f64>() / (s * s) as f64;
    let mut re: Vec<f32> = out.iter().map(|&v| (v as f64 - mean) as f32).collect();
    let mut im = vec![0.0f32; s * s];
    fft2_inplace(&fft, &fft, s, s, &mut re, &mut im, false);
    let f_of = |i: usize| (if i <= s / 2 { i as f32 } else { i as f32 - s as f32 }) / s as f32;
    for y in 0..s {
        let fy = f_of(y);
        for x in 0..s {
            let fx = f_of(x);
            let r = fx.hypot(fy);
            // Smooth bandpass [0.025, 0.35] so macro shading and high-freq noise don't bias registration.
            let hp = 1.0 - (-(r / 0.025).powi(4)).exp();
            let lp = (-(r / 0.35).powi(4)).exp();
            let wgt = if r == 0.0 { 0.0 } else { hp * lp };
            re[y * s + x] *= wgt;
            im[y * s + x] *= wgt;
        }
    }
    fft2_inplace(&fft, &fft, s, s, &mut re, &mut im, true);
    let win = crate::fft::hann(s);
    for y in 0..s {
        for x in 0..s {
            re[y * s + x] *= win[x] * win[y];
        }
    }
    let m2 = re.iter().map(|&v| v as f64).sum::<f64>() / (s * s) as f64;
    let var = (re.iter().map(|&v| (v as f64 - m2).powi(2)).sum::<f64>() / (s * s) as f64).max(1e-12);
    let inv_std = 1.0 / var.sqrt();
    for v in &mut re {
        *v = ((*v as f64 - m2) * inv_std) as f32;
    }
    re
}

/// Parabolic 1D peak refinement given values at `(p-1, p, p+1)`.
#[inline]
fn parabolic_offset(vm: f64, v0: f64, vp: f64) -> f64 {
    let denom = vm - 2.0 * v0 + vp;
    if denom.abs() < 1e-12 {
        0.0
    } else {
        (0.5 * (vm - vp) / denom).clamp(-0.5, 0.5)
    }
}

/// Solves a 3×3 linear system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut piv = col;
        for r in col + 1..3 {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        let d = a[col][col];
        for r in col + 1..3 {
            let f = a[r][col] / d;
            for c in col..3 {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0f64; 3];
    for r in (0..3).rev() {
        let mut s = b[r];
        for c in r + 1..3 {
            s -= a[r][c] * x[c];
        }
        x[r] = s / a[r][r];
    }
    Some(x)
}

/// Solves `A X = B` for 3 RHS vectors simultaneously via Gaussian elimination with partial pivoting.
fn solve_dense_multi(mut a: Vec<Vec<f64>>, mut rhs: [Vec<f64>; 3]) -> Option<[Vec<f64>; 3]> {
    let n = a.len();
    for col in 0..n {
        let mut piv = col;
        for r in col + 1..n {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        for ax in 0..3 {
            rhs[ax].swap(col, piv);
        }
        let d = a[col][col];
        for r in col + 1..n {
            let f = a[r][col] / d;
            for c in col..n {
                a[r][c] -= f * a[col][c];
            }
            for ax in 0..3 {
                rhs[ax][r] -= f * rhs[ax][col];
            }
        }
    }
    let mut x = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
    for r in (0..n).rev() {
        let d = a[r][r];
        for ax in 0..3 {
            let mut s = rhs[ax][r];
            for c in r + 1..n {
                s -= a[r][c] * x[ax][c];
            }
            x[ax][r] = s / d;
        }
    }
    Some(x)
}

/// Solves a 4×4 symmetric linear system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_4x4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for col in 0..4 {
        let mut piv = col;
        for r in col + 1..4 {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        let d = a[col][col];
        for r in col + 1..4 {
            let f = a[r][col] / d;
            for c in col..4 {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0f64; 4];
    for r in (0..4).rev() {
        let mut s = b[r];
        for c in r + 1..4 {
            s -= a[r][c] * x[c];
        }
        x[r] = s / a[r][r];
    }
    Some(x)
}

/// Automatically registers `vol_b` onto `vol_a` across full 360° in-plane rotation,
/// stage shift, Z offset, and 3D affine deformation (magnification/shear/shrinkage).
pub fn register_b_to_a(
    vol_a: &[f32],
    dims_a: [usize; 3],
    vol_b: &[f32],
    dims_b: [usize; 3],
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<DualRegistration> {
    let [wa, ha, da] = dims_a;
    let [wb, hb, db] = dims_b;
    if vol_a.len() != wa * ha * da || vol_b.len() != wb * hb * db {
        bail!("双轴配准体数据尺寸不符");
    }
    progress("双轴配准：粗搜旋转与平移", 0, 3);
    let s = 128usize;
    let pa = coarse_z_proj(vol_a, dims_a, s);
    let pb = coarse_z_proj(vol_b, dims_b, s);
    let fft = Fft::new(s);
    let mut fa_re = pa.clone();
    let mut fa_im = vec![0.0f32; s * s];
    fft2_inplace(&fft, &fft, s, s, &mut fa_re, &mut fa_im, false);

    // Search candidate rotations `phi_deg`: `pb_rot(x_a, y_a) = pb(cos*x_a + sin*y_a, -sin*x_a + cos*y_a)`.
    let eval_angles = |angles_deg: &[f64]| -> (f64, f64, f64, f64) {
        let max_shift = (s / 3) as isize;
        let c = (s as f64 - 1.0) / 2.0;
        angles_deg
            .par_iter()
            .map(|&phi_deg| {
                let (sn, cs) = phi_deg.to_radians().sin_cos();
                let mut rot = vec![0.0f32; s * s];
                for y in 0..s {
                    let ya = y as f64 - c;
                    for x in 0..s {
                        let xa = x as f64 - c;
                        let xb = cs * xa + sn * ya + c;
                        let yb = -sn * xa + cs * ya + c;
                        rot[y * s + x] = sample_bilinear_2d(&pb, s, s, xb, yb);
                    }
                }
                let mean = rot.iter().map(|&v| v as f64).sum::<f64>() / (s * s) as f64;
                let std = (rot.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / (s * s) as f64).sqrt().max(1e-6);
                let mut re: Vec<f32> = rot.iter().map(|&v| ((v as f64 - mean) / std) as f32).collect();
                let mut im = vec![0.0f32; s * s];
                let fft_loc = Fft::new(s);
                fft2_inplace(&fft_loc, &fft_loc, s, s, &mut re, &mut im, false);
                // Cross-correlation: IFFT(conj(F_a) * F_b_rot) -> peak at shift (dx, dy) where b_rot(x + dx, y + dy) ≈ a(x, y)
                let mut cr = vec![0.0f32; s * s];
                let mut ci = vec![0.0f32; s * s];
                for i in 0..s * s {
                    cr[i] = fa_re[i] * re[i] + fa_im[i] * im[i];
                    ci[i] = fa_re[i] * im[i] - fa_im[i] * re[i];
                }
                fft2_inplace(&fft_loc, &fft_loc, s, s, &mut cr, &mut ci, true);
                let inv_n = 1.0 / (s * s) as f64;
                let (mut best_v, mut best_dx, mut best_dy) = (f64::NEG_INFINITY, 0isize, 0isize);
                for dy in -max_shift..=max_shift {
                    let iy = dy.rem_euclid(s as isize) as usize;
                    for dx in -max_shift..=max_shift {
                        let ix = dx.rem_euclid(s as isize) as usize;
                        let v = cr[iy * s + ix] as f64 * inv_n;
                        if v > best_v {
                            best_v = v;
                            best_dx = dx;
                            best_dy = dy;
                        }
                    }
                }
                // Sub-pixel refinement
                let at = |dx: isize, dy: isize| cr[dy.rem_euclid(s as isize) as usize * s + dx.rem_euclid(s as isize) as usize] as f64 * inv_n;
                let sub_x = parabolic_offset(at(best_dx - 1, best_dy), best_v, at(best_dx + 1, best_dy));
                let sub_y = parabolic_offset(at(best_dx, best_dy - 1), best_v, at(best_dx, best_dy + 1));
                (best_v, phi_deg, best_dx as f64 + sub_x, best_dy as f64 + sub_y)
            })
            .reduce(|| (f64::NEG_INFINITY, 90.0, 0.0, 0.0), |a, b| if b.0 > a.0 { b } else { a })
    };

    let coarse_angles: Vec<f64> = (0..120).map(|i| i as f64 * 3.0).collect();
    let (_, phi0, _, _) = eval_angles(&coarse_angles);
    let fine_angles: Vec<f64> = (-12..=12).map(|k| phi0 + k as f64 * 0.25).collect();
    let (cc_2d, mut phi_deg, dx_s, dy_s) = eval_angles(&fine_angles);
    // Normalize phi_deg into (-180, 180]
    phi_deg = ((phi_deg + 180.0).rem_euclid(360.0)) - 180.0;
    // Convert shift from `s × s` coarse projection pixels to Axis A voxels:
    // b_rot(x_s + dx_s, y_s + dy_s) ≈ a(x_s, y_s) => b(R*(x_a + dx_a, y_a + dy_a)) ≈ a(x_a, y_a).
    let sx = wa as f64 / s as f64;
    let sy = ha as f64 / s as f64;
    let (dx_a, dy_a) = (dx_s * sx, dy_s * sy);
    let (sn0, cs0) = phi_deg.to_radians().sin_cos();
    let tx_b0 = cs0 * dx_a + sn0 * dy_a;
    let ty_b0 = -sn0 * dx_a + cs0 * dy_a;

    // Stage 2: Coarse Z-shift `dz` by correlating central subsampled 3D slabs
    progress("双轴配准：粗搜 Z 轴偏移", 1, 3);
    let (cxa, cya, cza) = ((wa - 1) as f64 / 2.0, (ha - 1) as f64 / 2.0, (da - 1) as f64 / 2.0);
    let (cxb, cyb, czb) = ((wb - 1) as f64 / 2.0, (hb - 1) as f64 / 2.0, (db - 1) as f64 / 2.0);
    let max_dz = (da.min(db) as isize / 3).clamp(4, 48);
    let step_xy = (wa.min(ha) / 48).max(1);
    let x_lo = wa / 4;
    let x_hi = wa - x_lo;
    let y_lo = ha / 4;
    let y_hi = ha - y_lo;
    let (best_dz, _dz_cc) = (-max_dz..=max_dz)
        .into_par_iter()
        .map(|dz| {
            let (mut sa, mut sb, mut sa2, mut sb2, mut sab) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let mut cnt = 0usize;
            for z in (da / 6..da - da / 6).step_by((da / 32).max(1)) {
                let zb = z as f64 - cza + dz as f64 + czb;
                if zb < 0.0 || zb > (db - 1) as f64 {
                    continue;
                }
                for y in (y_lo..y_hi).step_by(step_xy) {
                    let ya = y as f64 - cya;
                    for x in (x_lo..x_hi).step_by(step_xy) {
                        let xa = x as f64 - cxa;
                        let xb = cs0 * xa + sn0 * ya + tx_b0 + cxb;
                        let yb = -sn0 * xa + cs0 * ya + ty_b0 + cyb;
                        if let Some(vb) = sample_trilinear(vol_b, dims_b, xb, yb, zb) {
                            let va = vol_a[(z * ha + y) * wa + x];
                            if va.is_finite() && vb.is_finite() {
                                let (fa, fb) = (va as f64, vb as f64);
                                sa += fa; sb += fb; sa2 += fa * fa; sb2 += fb * fb; sab += fa * fb;
                                cnt += 1;
                            }
                        }
                    }
                }
            }
            if cnt < 64 {
                return (dz, f64::NEG_INFINITY);
            }
            let n = cnt as f64;
            let num = sab - sa * sb / n;
            let den = ((sa2 - sa * sa / n).max(1e-12) * (sb2 - sb * sb / n).max(1e-12)).sqrt();
            (dz, num / den)
        })
        .reduce(|| (0isize, f64::NEG_INFINITY), |a, b| if b.1 > a.1 { b } else { a });
    let tz_b0 = best_dz as f64;

    // Initial 3×4 affine matrix (centered Axis A → centered Axis B)
    let init_m = [
        [cs0, sn0, 0.0, tx_b0],
        [-sn0, cs0, 0.0, ty_b0],
        [0.0, 0.0, 1.0, tz_b0],
    ];

    // Stage 3: 3D subvolume patch correlation + IRLS Huber 3D affine refinement (IMOD matchvol/solvematch style)
    progress("双轴配准：三维图块精配准", 2, 3);
    let pw = if wa.min(ha) >= 128 { 64usize } else { 32usize };
    let pz = if da >= 64 { 64usize } else if da >= 32 { 32usize } else { 16usize };
    let mut centers = Vec::new();
    let margin_x = pw / 2 + 8;
    let margin_y = pw / 2 + 8;
    let margin_z = (pz / 2 + 2).min(da / 2);
    if wa > 2 * margin_x && ha > 2 * margin_y && da >= pz {
        // Locate the actual specimen Z-slab by central XY slice variance so thin sections
        // (e.g. 150 nm plastic sections) place all 3D patches squarely on real signal instead
        // of empty resin/ice above and below.
        let (x0_s, x1_s) = (wa / 5, wa - wa / 5);
        let (y0_s, y1_s) = (ha / 5, ha - ha / 5);
        let stride_xy = ((wa.max(ha)) / 128).max(1);
        let z_vars: Vec<f64> = (0..da)
            .into_par_iter()
            .map(|z| {
                let mut sum = 0.0f64;
                let mut sum2 = 0.0f64;
                let mut cnt = 0usize;
                let mut y = y0_s;
                while y < y1_s {
                    let row = (z * ha + y) * wa;
                    let mut x = x0_s;
                    while x < x1_s {
                        let v = vol_a[row + x] as f64;
                        sum += v;
                        sum2 += v * v;
                        cnt += 1;
                        x += stride_xy;
                    }
                    y += stride_xy;
                }
                if cnt == 0 {
                    0.0
                } else {
                    let m = sum / cnt as f64;
                    (sum2 / cnt as f64 - m * m).max(0.0)
                }
            })
            .collect();
        let (z_peak, v_peak) = z_vars
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, &v)| (i, v))
            .unwrap_or((da / 2, 0.0));
        let z_min_valid = margin_z.min(da.saturating_sub(1));
        let z_max_valid = da.saturating_sub(margin_z + 1).max(z_min_valid);
        let thresh = 0.25 * v_peak;
        let z_lo = z_vars.iter().position(|&v| v >= thresh).unwrap_or(z_peak).clamp(z_min_valid, z_max_valid);
        let z_hi = z_vars.iter().rposition(|&v| v >= thresh).unwrap_or(z_peak).clamp(z_lo, z_max_valid);
        let (z_positions, grid_xy): (Vec<usize>, usize) = if z_hi >= z_lo + pz / 2 {
            (vec![z_lo + (z_hi - z_lo) / 4, z_hi - (z_hi - z_lo) / 4], 4usize)
        } else {
            (vec![z_peak.clamp(z_min_valid, z_max_valid)], 5usize)
        };
        for &cz in &z_positions {
            for gy in 0..grid_xy {
                let cy = margin_y + ((ha - 2 * margin_y) * (2 * gy + 1)) / (2 * grid_xy);
                for gx in 0..grid_xy {
                    let cx = margin_x + ((wa - 2 * margin_x) * (2 * gx + 1)) / (2 * grid_xy);
                    centers.push([cx, cy, cz]);
                }
            }
        }
    }

    let win_xy = crate::fft::hann(pw);
    let win_z = crate::fft::hann(pz);
    let max_dxy = (pw / 3).min(20) as isize;
    let max_dpz = (pz / 4).min(10) as isize;
    let patch_obs: Vec<([f64; 3], [f64; 3], f64)> = centers
        .par_iter()
        .filter_map(|&[cx, cy, cz]| {
            let x0 = cx.saturating_sub(pw / 2).min(wa - pw);
            let y0 = cy.saturating_sub(pw / 2).min(ha - pw);
            let z0 = cz.saturating_sub(pz / 2).min(da - pz);
            let n3 = pw * pw * pz;
            let mut a_buf = vec![0.0f32; n3];
            let mut b_buf = vec![0.0f32; n3];
            let mut valid = 0usize;
            for kz in 0..pz {
                let za = (z0 + kz) as f64 - cza;
                for ky in 0..pw {
                    let ya = (y0 + ky) as f64 - cya;
                    for kx in 0..pw {
                        let xa = (x0 + kx) as f64 - cxa;
                        let idx = (kz * pw + ky) * pw + kx;
                        a_buf[idx] = vol_a[((z0 + kz) * ha + (y0 + ky)) * wa + (x0 + kx)];
                        let xb = init_m[0][0] * xa + init_m[0][1] * ya + init_m[0][2] * za + init_m[0][3] + cxb;
                        let yb = init_m[1][0] * xa + init_m[1][1] * ya + init_m[1][2] * za + init_m[1][3] + cyb;
                        let zb = init_m[2][0] * xa + init_m[2][1] * ya + init_m[2][2] * za + init_m[2][3] + czb;
                        if let Some(vb) = sample_trilinear(vol_b, dims_b, xb, yb, zb) {
                            b_buf[idx] = vb;
                            valid += 1;
                        }
                    }
                }
            }
            if valid < (n3 * 7) / 10 {
                return None;
            }
            let norm_win = |buf: &mut [f32]| -> bool {
                let m = buf.iter().map(|&v| v as f64).sum::<f64>() / n3 as f64;
                let v = buf.iter().map(|&x| (x as f64 - m).powi(2)).sum::<f64>() / n3 as f64;
                if v < 1e-10 {
                    return false;
                }
                let inv = 1.0 / v.sqrt();
                for kz in 0..pz {
                    let wz = win_z[kz];
                    for ky in 0..pw {
                        let wy = win_xy[ky] * wz;
                        for kx in 0..pw {
                            let idx = (kz * pw + ky) * pw + kx;
                            buf[idx] = ((buf[idx] as f64 - m) * inv) as f32 * (wy * win_xy[kx]);
                        }
                    }
                }
                true
            };
            if !norm_win(&mut a_buf) || !norm_win(&mut b_buf) {
                return None;
            }
            let (fx, fy, fz) = (Fft::new(pw), Fft::new(pw), Fft::new(pz));
            let mut ai = vec![0.0f32; n3];
            let mut bi = vec![0.0f32; n3];
            fft3_rect(&fx, &fy, &fz, pw, pw, pz, &mut a_buf, &mut ai, false);
            fft3_rect(&fx, &fy, &fz, pw, pw, pz, &mut b_buf, &mut bi, false);
            let mut cr = vec![0.0f32; n3];
            let mut ci = vec![0.0f32; n3];
            for i in 0..n3 {
                cr[i] = a_buf[i] * b_buf[i] + ai[i] * bi[i];
                ci[i] = a_buf[i] * bi[i] - ai[i] * b_buf[i];
            }
            fft3_rect(&fx, &fy, &fz, pw, pw, pz, &mut cr, &mut ci, true);
            // Energy normalization of windowed patches
            let ea: f64 = a_buf.iter().zip(&ai).map(|(&r, &i)| (r as f64).powi(2) + (i as f64).powi(2)).sum::<f64>() / n3 as f64;
            let eb: f64 = b_buf.iter().zip(&bi).map(|(&r, &i)| (r as f64).powi(2) + (i as f64).powi(2)).sum::<f64>() / n3 as f64;
            let norm = (ea * eb).sqrt().max(1e-12);
            let at = |dx: isize, dy: isize, dz: isize| {
                let ix = dx.rem_euclid(pw as isize) as usize;
                let iy = dy.rem_euclid(pw as isize) as usize;
                let iz = dz.rem_euclid(pz as isize) as usize;
                cr[(iz * pw + iy) * pw + ix] as f64 / norm
            };
            let (mut bv, mut bdx, mut bdy, mut bdz) = (f64::NEG_INFINITY, 0isize, 0isize, 0isize);
            for dz in -max_dpz..=max_dpz {
                for dy in -max_dxy..=max_dxy {
                    for dx in -max_dxy..=max_dxy {
                        let v = at(dx, dy, dz);
                        if v > bv {
                            bv = v;
                            bdx = dx; bdy = dy; bdz = dz;
                        }
                    }
                }
            }
            if bv < 0.12 {
                return None;
            }
            let ddx = bdx as f64 + parabolic_offset(at(bdx - 1, bdy, bdz), bv, at(bdx + 1, bdy, bdz));
            let ddy = bdy as f64 + parabolic_offset(at(bdx, bdy - 1, bdz), bv, at(bdx, bdy + 1, bdz));
            let ddz = bdz as f64 + parabolic_offset(at(bdx, bdy, bdz - 1), bv, at(bdx, bdy, bdz + 1));
            // `b_warped(p + dp) ≈ a(p)` ⇒ true Axis B coordinate for patch center `pa` is `init_m * (pa + dp)`.
            let pa = [
                x0 as f64 + (pw as f64 - 1.0) / 2.0 - cxa,
                y0 as f64 + (pw as f64 - 1.0) / 2.0 - cya,
                z0 as f64 + (pz as f64 - 1.0) / 2.0 - cza,
            ];
            let ps = [pa[0] + ddx, pa[1] + ddy, pa[2] + ddz];
            let pb_true = [
                init_m[0][0] * ps[0] + init_m[0][1] * ps[1] + init_m[0][2] * ps[2] + init_m[0][3],
                init_m[1][0] * ps[0] + init_m[1][1] * ps[1] + init_m[1][2] * ps[2] + init_m[1][3],
                init_m[2][0] * ps[0] + init_m[2][1] * ps[1] + init_m[2][2] * ps[2] + init_m[2][3],
            ];
            Some((pa, pb_true, bv))
        })
        .collect();

    // Fit 3×4 affine with IRLS Huber weights if >= 6 valid 3D patches exist.
    // On thin single-slab specimens (all patches at nearly constant Z), solve the exact 3-variable
    // `(xa, ya, 1)` affine for `(xb, yb, zb)` and preserve the unit normal Z column so rank deficiency
    // along Z never corrupts `det` and discards valid patches.
    let mut final_m = init_m;
    let mut inliers = 0usize;
    let mut rms = 0.0f64;
    let mut mean_ncc = cc_2d;
    let mut local_warp: Option<LocalWarpTps> = None;
    if patch_obs.len() >= 6 {
        let (z_min, z_max) = patch_obs
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), (pa, _, _)| (lo.min(pa[2]), hi.max(pa[2])));
        let single_z_slab = (z_max - z_min) < 8.0;
        let z_mean = patch_obs.iter().map(|(pa, _, _)| pa[2]).sum::<f64>() / patch_obs.len() as f64;
        let mut weights: Vec<f64> = patch_obs.iter().map(|o| o.2.max(0.05)).collect();
        let mut cand_m = init_m;
        let mut ok = true;
        for _iter in 0..4 {
            if single_z_slab {
                let mut ata3 = [[0.0f64; 3]; 3];
                let mut atb3 = [[0.0f64; 3]; 3];
                for (k, (pa, pb_t, _)) in patch_obs.iter().enumerate() {
                    let w = weights[k];
                    let x = [pa[0], pa[1], 1.0];
                    for r in 0..3 {
                        for c in 0..3 {
                            ata3[r][c] += w * x[r] * x[c];
                        }
                        for axis in 0..3 {
                            let target = pb_t[axis] - init_m[axis][2] * pa[2];
                            atb3[axis][r] += w * x[r] * target;
                        }
                    }
                }
                ok = true;
                for axis in 0..3 {
                    if let Some(sol) = solve_3x3(ata3, atb3[axis]) {
                        cand_m[axis] = [sol[0], sol[1], init_m[axis][2], sol[2]];
                    } else {
                        ok = false;
                    }
                }
            } else {
                let mut ata = [[0.0f64; 4]; 4];
                let mut atb = [[0.0f64; 4]; 3];
                for (k, (pa, pb_t, _)) in patch_obs.iter().enumerate() {
                    let w = weights[k];
                    let x = [pa[0], pa[1], pa[2] - z_mean, 1.0];
                    for r in 0..4 {
                        for c in 0..4 {
                            ata[r][c] += w * x[r] * x[c];
                        }
                        for axis in 0..3 {
                            atb[axis][r] += w * x[r] * pb_t[axis];
                        }
                    }
                }
                let ridge = 1e-4;
                for r in 0..4 {
                    ata[r][r] += ridge;
                    for axis in 0..3 {
                        let init_r = if r == 3 { init_m[axis][3] + init_m[axis][2] * z_mean } else { init_m[axis][r] };
                        atb[axis][r] += ridge * init_r;
                    }
                }
                ok = true;
                for axis in 0..3 {
                    if let Some(sol) = solve_4x4(ata, atb[axis]) {
                        cand_m[axis] = [sol[0], sol[1], sol[2], sol[3] - sol[2] * z_mean];
                    } else {
                        ok = false;
                    }
                }
            }
            if !ok {
                break;
            }
            // Compute residuals & Huber reweighting
            let res: Vec<f64> = patch_obs
                .iter()
                .map(|(pa, pb_t, _)| {
                    let pred = [
                        cand_m[0][0] * pa[0] + cand_m[0][1] * pa[1] + cand_m[0][2] * pa[2] + cand_m[0][3],
                        cand_m[1][0] * pa[0] + cand_m[1][1] * pa[1] + cand_m[1][2] * pa[2] + cand_m[1][3],
                        cand_m[2][0] * pa[0] + cand_m[2][1] * pa[1] + cand_m[2][2] * pa[2] + cand_m[2][3],
                    ];
                    ((pred[0] - pb_t[0]).powi(2) + (pred[1] - pb_t[1]).powi(2) + (pred[2] - pb_t[2]).powi(2)).sqrt()
                })
                .collect();
            let mut sorted = res.clone();
            sorted.sort_by(f64::total_cmp);
            let med = sorted[sorted.len() / 2].max(0.5);
            let cut = 2.0 * med;
            for (k, &r) in res.iter().enumerate() {
                let base_w = patch_obs[k].2.max(0.05);
                weights[k] = if r <= cut { base_w } else { base_w * (cut / r) };
            }
        }
        // Sanity check: determinant of 3×3 linear part must stay near 1.0 (0.75..1.35)
        if ok {
            let det = cand_m[0][0] * (cand_m[1][1] * cand_m[2][2] - cand_m[1][2] * cand_m[2][1])
                - cand_m[0][1] * (cand_m[1][0] * cand_m[2][2] - cand_m[1][2] * cand_m[2][0])
                + cand_m[0][2] * (cand_m[1][0] * cand_m[2][1] - cand_m[1][1] * cand_m[2][0]);
            if (0.75..=1.35).contains(&det) {
                final_m = cand_m;
                let mut sq_sum = 0.0;
                let mut ncc_sum = 0.0;
                let mut tps_pts: Vec<([f64; 2], [f64; 3])> = Vec::new();
                for (pa, pb_t, cc) in &patch_obs {
                    let pred = [
                        final_m[0][0] * pa[0] + final_m[0][1] * pa[1] + final_m[0][2] * pa[2] + final_m[0][3],
                        final_m[1][0] * pa[0] + final_m[1][1] * pa[1] + final_m[1][2] * pa[2] + final_m[1][3],
                        final_m[2][0] * pa[0] + final_m[2][1] * pa[1] + final_m[2][2] * pa[2] + final_m[2][3],
                    ];
                    let resid = [pb_t[0] - pred[0], pb_t[1] - pred[1], pb_t[2] - pred[2]];
                    let r2 = resid[0] * resid[0] + resid[1] * resid[1] + resid[2] * resid[2];
                    if r2.sqrt() <= 4.0 {
                        sq_sum += r2;
                        ncc_sum += *cc;
                        inliers += 1;
                        tps_pts.push(([pa[0], pa[1]], resid));
                    }
                }
                if inliers > 0 {
                    rms = (sq_sum / inliers as f64).sqrt();
                    mean_ncc = ncc_sum / inliers as f64;
                }
                // Fit IMOD `findwarp`/`warpvol`-style smooth local TPS warp for non-linear
                // beam-induced plastic shrinkage/warping when >= 8 inliers show residual > 0.15 px.
                if tps_pts.len() >= 8 && rms > 0.15 {
                    local_warp = LocalWarpTps::fit(&tps_pts);
                }
            }
        }
    }

    let azimuth_deg = final_m[0][1].atan2(final_m[0][0]).to_degrees();
    let scale_xy = 0.5 * (final_m[0][0].hypot(final_m[0][1]) + final_m[1][0].hypot(final_m[1][1]));
    progress("双轴配准：完成", 3, 3);
    eprintln!(
        "dual_axis register: azimuth={azimuth_deg:+.2}° shift=({:+.1},{:+.1},{:+.1}) scale_xy={scale_xy:.4} inliers={inliers}/{} rms={rms:.2}px tps={} ncc={mean_ncc:.3} (coarse_2d={cc_2d:.3})",
        final_m[0][3], final_m[1][3], final_m[2][3], patch_obs.len(), local_warp.is_some()
    );
    Ok(DualRegistration {
        affine_a_to_b: final_m,
        azimuth_deg,
        shift_xyz: [final_m[0][3], final_m[1][3], final_m[2][3]],
        scale_xy,
        ncc: mean_ncc,
        inliers,
        rms_voxels: rms,
        local_warp,
    })
}

/// Pure geometric 3D warp of `vol_b` onto Axis A's voxel grid using prefiltered Unser (1991)
/// cubic B-spline interpolation (`reg.affine_a_to_b + reg.local_warp`), with ZERO photometric
/// `std_a/std_b` scaling so anisotropic specimens and `(full, even, odd)` halves remain strictly
/// orientation-invariant and linearly consistent (`W(0.5*(e+o)) == 0.5*(W(e)+W(o))`).
pub fn warp_b_to_a_geom(dims_a: [usize; 3], vol_b: &[f32], dims_b: [usize; 3], reg: &DualRegistration) -> (Buf, Buf) {
    let [wa, ha, da] = dims_a;
    let [wb, hb, db] = dims_b;
    let (cxa, cya, cza) = ((wa - 1) as f64 / 2.0, (ha - 1) as f64 / 2.0, (da - 1) as f64 / 2.0);
    let (cxb, cyb, czb) = ((wb - 1) as f64 / 2.0, (hb - 1) as f64 / 2.0, (db - 1) as f64 / 2.0);
    let m = reg.affine_a_to_b;
    let len = wa * ha * da;
    let mut warped = Buf::zeros(len);
    let mut mask = Buf::zeros(len);
    let border = 8.0f64;
    let coeff_b = prefilter_bspline3_3d(vol_b, dims_b);
    let tps_grid: Option<Vec<[f32; 3]>> = reg.local_warp.as_ref().map(|tps| {
        let mut g = vec![[0.0f32; 3]; wa * ha];
        g.par_chunks_mut(wa).enumerate().for_each(|(y, row)| {
            let ya = y as f64 - cya;
            for x in 0..wa {
                let d = tps.eval(x as f64 - cxa, ya);
                row[x] = [d[0] as f32, d[1] as f32, d[2] as f32];
            }
        });
        g
    });
    warped.par_chunks_mut(wa * ha).zip(mask.par_chunks_mut(wa * ha)).enumerate().for_each(|(z, (w_sl, m_sl))| {
        let za = z as f64 - cza;
        for y in 0..ha {
            let ya = y as f64 - cya;
            let row = y * wa;
            for x in 0..wa {
                let xa = x as f64 - cxa;
                let (dxb, dyb, dzb) = match &tps_grid {
                    Some(g) => {
                        let d = g[row + x];
                        (d[0] as f64, d[1] as f64, d[2] as f64)
                    }
                    None => (0.0, 0.0, 0.0),
                };
                let xb = m[0][0] * xa + m[0][1] * ya + m[0][2] * za + m[0][3] + dxb + cxb;
                let yb = m[1][0] * xa + m[1][1] * ya + m[1][2] * za + m[1][3] + dyb + cyb;
                let zb = m[2][0] * xa + m[2][1] * ya + m[2][2] * za + m[2][3] + dzb + czb;
                if let Some(v) = sample_bspline3(&coeff_b, dims_b, xb, yb, zb) {
                    let dx = xb.min((wb - 1) as f64 - xb);
                    let dy = yb.min((hb - 1) as f64 - yb);
                    let dz = zb.min((db - 1) as f64 - zb);
                    let edge = dx.min(dy).min(dz * 2.0);
                    let wgt = (edge / border).clamp(0.0, 1.0) as f32;
                    w_sl[row + x] = v;
                    m_sl[row + x] = wgt;
                }
            }
        }
    });
    warped.trim();
    mask.trim();
    (warped, mask)
}

/// Computes the global DC mean offset `(mean_a - mean_b)` inside `mask_b > 0.5` ONCE on the full
/// volumes so `full / even / odd` share an identical linear offset (no per-half drift, no mismatched
/// full-volume `std_a/std_b` distortion).
pub fn overlap_mean_offset(vol_a: &[f32], vol_b_reg: &[f32], mask_b: &[f32], dims: [usize; 3]) -> f32 {
    let [wa, ha, da] = dims;
    let (sa, sb, cnt) = (0..da)
        .into_par_iter()
        .map(|z| {
            let (mut la, mut lb, mut lc) = (0.0f64, 0.0f64, 0usize);
            let off = z * wa * ha;
            for i in (0..wa * ha).step_by(2) {
                if mask_b[off + i] > 0.5 {
                    let va = vol_a[off + i];
                    let vb = vol_b_reg[off + i];
                    if va.is_finite() && vb.is_finite() {
                        la += va as f64;
                        lb += vb as f64;
                        lc += 1;
                    }
                }
            }
            (la, lb, lc)
        })
        .reduce(|| (0.0, 0.0, 0), |u, v| (u.0 + v.0, u.1 + v.1, u.2 + v.2));
    if cnt > 64 {
        ((sa - sb) / cnt as f64) as f32
    } else {
        0.0
    }
}

pub fn apply_mean_offset(vol_b_reg: &mut [f32], mask_b: &[f32], delta: f32) {
    if delta.abs() <= 1e-12 {
        return;
    }
    vol_b_reg.par_iter_mut().zip(mask_b).for_each(|(v, &m)| {
        if m > 0.0 {
            *v += delta;
        }
    });
}

/// Warps `vol_b` onto Axis A's exact voxel grid using `reg` with DC mean alignment only
/// (NO mismatched-support `std_a/std_b` scaling; amplitude calibration happens strictly in 3D
/// Fourier overlap inside [`DualMergePlan`]).
pub fn warp_b_to_a(vol_a: &[f32], dims_a: [usize; 3], vol_b: &[f32], dims_b: [usize; 3], reg: &DualRegistration) -> (Buf, Buf) {
    let (mut warped, mask) = warp_b_to_a_geom(dims_a, vol_b, dims_b, reg);
    let delta = overlap_mean_offset(vol_a, &warped, &mask, dims_a);
    apply_mean_offset(&mut warped, &mask, delta);
    (warped, mask)
}

/// Smooth C1 cosine-tapered wedge weight `[0, 1]` over `[lo, hi]` with `margin_deg` transition.
#[inline]
fn smooth_wedge_w(angle_deg: f64, lo: f64, hi: f64, margin_deg: f64) -> f64 {
    let m = margin_deg.max(1e-3);
    if angle_deg >= lo + m && angle_deg <= hi - m {
        1.0
    } else if angle_deg <= lo - m || angle_deg >= hi + m {
        0.0
    } else if angle_deg < lo + m {
        let t = ((angle_deg - (lo - m)) / (2.0 * m)).clamp(0.0, 1.0);
        0.5 - 0.5 * (std::f64::consts::PI * t).cos()
    } else {
        let t = (((hi + m) - angle_deg) / (2.0 * m)).clamp(0.0, 1.0);
        0.5 - 0.5 * (std::f64::consts::PI * t).cos()
    }
}

const MERGE_NBINS: usize = 24;

#[inline]
fn sinc_pi(f: f64) -> f64 {
    let x = std::f64::consts::PI * f;
    if x.abs() < 1e-8 { 1.0 } else { x.sin() / x }
}

/// 1D analytical projection MTF of prefiltered cubic B-spline interpolation (Unser 1991).
/// Clamps `|f|` cleanly to `[0, 0.5]` in BOTH `sinc` and `cos(2πf)` so off-Nyquist corners (`φ ≠ 90°`) stay well-defined.
#[inline]
fn bspline3_mtf_1d(f: f64) -> f64 {
    let fa = f.abs().min(0.5);
    let s = sinc_pi(fa);
    let s4 = (s * s) * (s * s);
    let denom = 2.0 + (2.0 * std::f64::consts::PI * fa).cos();
    (3.0 * s4 / denom.max(0.5)).clamp(0.45, 1.0)
}

/// Exact 3×3 inverse-transpose `J^{-T}` of the affine linear block `x_B = J x_A + t`
/// so B's Fourier coordinates satisfy `k_B = J^{-T} k_A` (handles rotation, anisotropic scale,
/// and Z-tilt slope simultaneously). Falls back to pure XY rotation if near-singular.
fn freq_map_inv_transpose(affine_a_to_b: [[f64; 4]; 3], azimuth_deg: f64) -> [[f64; 3]; 3] {
    let a = [
        [affine_a_to_b[0][0], affine_a_to_b[0][1], affine_a_to_b[0][2]],
        [affine_a_to_b[1][0], affine_a_to_b[1][1], affine_a_to_b[1][2]],
        [affine_a_to_b[2][0], affine_a_to_b[2][1], affine_a_to_b[2][2]],
    ];
    let c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
    let c01 = -(a[1][0] * a[2][2] - a[1][2] * a[2][0]);
    let c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
    let det = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02;
    if det.is_finite() && det.abs() > 0.25 {
        let inv = 1.0 / det;
        let c10 = -(a[0][1] * a[2][2] - a[0][2] * a[2][1]);
        let c11 = a[0][0] * a[2][2] - a[0][2] * a[2][0];
        let c12 = -(a[0][0] * a[2][1] - a[0][1] * a[2][0]);
        let c20 = a[0][1] * a[1][2] - a[0][2] * a[1][1];
        let c21 = -(a[0][0] * a[1][2] - a[0][2] * a[1][0]);
        let c22 = a[0][0] * a[1][1] - a[0][1] * a[1][0];
        // Cofactor matrix divided by det is ALREADY J^{-T} = (adj(J)/det)^T!
        [
            [c00 * inv, c01 * inv, c02 * inv],
            [c10 * inv, c11 * inv, c12 * inv],
            [c20 * inv, c21 * inv, c22 * inv],
        ]
    } else {
        let (sa, ca) = azimuth_deg.to_radians().sin_cos();
        [[ca, sa, 0.0], [-sa, ca, 0.0], [0.0, 0.0, 1.0]]
    }
}

/// Frozen global 3D Fourier merge plan shared identically across `(dual_full, dual_even, dual_odd)`
/// so half-maps preserve identical linear transfer functions (no per-tile or per-half spectral drift)
/// and overlap frequencies are combined by exact WBP sampling-density + directional MTF² weighting.
#[derive(Clone, Debug)]
pub struct DualMergePlan {
    tile_xy: usize,
    ov: usize,
    pz: usize,
    /// Normalized convex weights `(wt_a, wt_b)` at every 3D tile frequency, ALREADY incorporating:
    /// - exact common-line support (`k_⊥ = 0 => w = 1`),
    /// - exact `J^{-T}` Axis B frequency geometry,
    /// - Radermacher/Penczek WBP inverse-variance sampling density `1 / (σ² Δθ max(k_⊥, k_min))`,
    /// - directional backprojection + B-spline MTF² (`H_A²`, `H_B²`),
    /// - frozen global cross-axis radial calibration `s_B(r)` and overlap coherence guard `c_ov(r)`,
    /// - smooth C1 single-axis wedge boundary taper `cover = max(wa, wb)`.
    wt_a_tab: Vec<f32>,
    wt_b_tab: Vec<f32>,
    pub scale_b_radial: [f32; MERGE_NBINS],
    pub coh_ov_radial: [f32; MERGE_NBINS],
    pub noise_var_ratio_b_over_a: f64,
}

impl DualMergePlan {
    /// Builds a frozen linear dual-axis Fourier fusion operator calibrated ONCE inside strictly
    /// uncontaminated 3D interior voxels (`mask_b * hann_3d`, zero A-into-B backfill).
    /// When independent halves `(a_ev, a_od, b_ev_reg, b_od_reg)` are provided:
    /// - Estimates orientation-invariant, MTF-debiased Fourier noise ratio `ν_eff` (canceling 3D
    ///   B-spline noise smoothing and avoiding low-SNR `(1-ρ_B)/(1-ρ_A) → 1` collapse);
    /// - Estimates signal gain `s_B(r)` via Crowther-safe cross-half power with Empirical-Bayes
    ///   shrinkage toward reliable low/mid-frequency global gain `s_glob` (no low-SNR explosion);
    /// - Estimates debiased registration coherence `γ(r) = C_AB / sqrt(C_AA · C_BB)` (never
    ///   mistaking low cryo-ET SNR for misregistration!).
    pub fn build(
        vol_a: &[f32],
        vol_b_reg: &[f32],
        mask_b: &[f32],
        dims: [usize; 3],
        range_a: [f32; 2],
        range_b: [f32; 2],
        affine_a_to_b: [[f64; 4]; 3],
        azimuth_deg: f64,
        dtheta_a_deg: f64,
        dtheta_b_deg: f64,
        halves: Option<(&[f32], &[f32], &[f32], &[f32])>,
    ) -> Self {
        let [w, h, d] = dims;
        let tile_xy = if w.max(h) <= 128 { w.max(h).next_power_of_two().max(32) } else { 256usize };
        let ov = (tile_xy / 8).clamp(8, 32);
        let step = tile_xy - 2 * ov;
        let pz = d.next_power_of_two().max(16);
        let t3 = tile_xy * tile_xy * pz;
        let (lo_a, hi_a) = (range_a[0] as f64, range_a[1] as f64);
        let (lo_b, hi_b) = (range_b[0] as f64, range_b[1] as f64);
        let kmap = freq_map_inv_transpose(affine_a_to_b, azimuth_deg);
        let k_min = (1.0 / d.max(16) as f64).clamp(0.015, 0.04);
        let f_of = |i: usize, n: usize| (if i <= n / 2 { i as f64 } else { i as f64 - n as f64 }) / n as f64;

        let mut wa_tab = vec![0.0f32; t3];
        let mut wb_tab = vec![0.0f32; t3];
        let mut ha_tab = vec![1.0f32; t3];
        let mut hb_tab = vec![1.0f32; t3];
        let mut kpa_tab = vec![0.0f32; t3];
        let mut kpb_tab = vec![0.0f32; t3];
        let mut rho_a_tab = vec![0.0f32; t3];
        let mut rho_b_tab = vec![0.0f32; t3];
        let mut rbin_tab = vec![0u8; t3];

        let dt_a = dtheta_a_deg.abs().clamp(0.25, 10.0);
        let dt_b = dtheta_b_deg.abs().clamp(0.25, 10.0);
        // Crowther half-map sampling bound `k_⊥ <= 1 / (2 D Δθ_rad)` (floored at 0.25 so thick
        // volumes still have ample calibration frequencies) suppresses alternating-tilt `H_e != H_o`.
        let k_crow_a = (1.0 / (2.0 * d.max(16) as f64 * dt_a.to_radians())).clamp(0.25, 0.45) as f32;
        let k_crow_b = (1.0 / (2.0 * d.max(16) as f64 * dt_b.to_radians())).clamp(0.25, 0.45) as f32;

        wa_tab
            .par_chunks_mut(tile_xy * tile_xy)
            .zip(wb_tab.par_chunks_mut(tile_xy * tile_xy))
            .zip(ha_tab.par_chunks_mut(tile_xy * tile_xy))
            .zip(hb_tab.par_chunks_mut(tile_xy * tile_xy))
            .zip(kpa_tab.par_chunks_mut(tile_xy * tile_xy))
            .zip(kpb_tab.par_chunks_mut(tile_xy * tile_xy))
            .zip(rho_a_tab.par_chunks_mut(tile_xy * tile_xy))
            .zip(rho_b_tab.par_chunks_mut(tile_xy * tile_xy))
            .zip(rbin_tab.par_chunks_mut(tile_xy * tile_xy))
            .enumerate()
            .for_each(|(z, ((((((((wa_p, wb_p), ha_p), hb_p), ka_p), kb_p), ra_p), rb_p), bi_p))| {
                let kz = f_of(z, pz);
                for y in 0..tile_xy {
                    let ky = f_of(y, tile_xy);
                    let row = y * tile_xy;
                    for x in 0..tile_xy {
                        let kx = f_of(x, tile_xy);
                        let r = (kx * kx + ky * ky + kz * kz).sqrt();
                        bi_p[row + x] = ((r / 0.55) * MERGE_NBINS as f64)
                            .floor()
                            .clamp(0.0, (MERGE_NBINS - 1) as f64) as u8;

                        // Axis A geometry & analytical WBP linear-interpolation MTF `H_A = sinc²(k_⊥A)`.
                        let kpa = kx.hypot(kz);
                        let (mut a1, mut b1) = (kx, kz);
                        if a1 < 0.0 || (a1 == 0.0 && b1 < 0.0) {
                            (a1, b1) = (-a1, -b1);
                        }
                        // Common-line invariant: EVERY tilt view of Axis A samples `(kx=0, kz=0)`!
                        let wa = if r < 0.015 || kpa < 1e-9 {
                            1.0
                        } else {
                            smooth_wedge_w(b1.atan2(a1).to_degrees(), lo_a, hi_a, 3.0)
                        };
                        let sa_bp = sinc_pi(kpa.min(0.5));
                        let ha = (sa_bp * sa_bp).clamp(0.35, 1.0);

                        // Axis B geometry via exact `k_B = J^{-T} k_A` + Axis B Nyquist cube taper
                        // (prevents cubic B-spline aliasing mirrors at A's cube corners for φ ≠ 90°).
                        let kbx = kmap[0][0] * kx + kmap[0][1] * ky + kmap[0][2] * kz;
                        let kby = kmap[1][0] * kx + kmap[1][1] * ky + kmap[1][2] * kz;
                        let kbz = kmap[2][0] * kx + kmap[2][1] * ky + kmap[2][2] * kz;
                        let kb_max = kbx.abs().max(kby.abs()).max(kbz.abs());
                        let nyq_b = if kb_max <= 0.47 {
                            1.0
                        } else if kb_max >= 0.50 {
                            0.0
                        } else {
                            let t = (0.50 - kb_max) / 0.03;
                            0.5 - 0.5 * (std::f64::consts::PI * t).cos()
                        };
                        let kpb = kbx.hypot(kbz);
                        let (mut a2, mut b2) = (kbx, kbz);
                        if a2 < 0.0 || (a2 == 0.0 && b2 < 0.0) {
                            (a2, b2) = (-a2, -b2);
                        }
                        let wb_raw = if r < 0.015 || kpb < 1e-9 {
                            1.0
                        } else {
                            smooth_wedge_w(b2.atan2(a2).to_degrees(), lo_b, hi_b, 3.0)
                        };
                        let wb = wb_raw * nyq_b;
                        let sb_bp = sinc_pi(kpb.min(0.5));
                        let hb = (sb_bp * sb_bp * bspline3_mtf_1d(kbx) * bspline3_mtf_1d(kby) * bspline3_mtf_1d(kbz))
                            .clamp(0.25, 1.0);

                        // Radermacher / Penczek WBP inverse-variance sampling density × MTF² preference.
                        let rho_a = wa * (ha * ha) / (dt_a * kpa.max(k_min));
                        let rho_b = wb * (hb * hb) / (dt_b * kpb.max(k_min));

                        wa_p[row + x] = wa as f32;
                        wb_p[row + x] = wb as f32;
                        ha_p[row + x] = ha as f32;
                        hb_p[row + x] = hb as f32;
                        ka_p[row + x] = kpa as f32;
                        kb_p[row + x] = kpb as f32;
                        ra_p[row + x] = rho_a as f32;
                        rb_p[row + x] = rho_b as f32;
                    }
                }
            });

        // Calibrate strictly on uncontaminated 3D interior tiles (identical `mask_b * hann_3d`
        // window on BOTH A and B — ZERO A-into-B edge backfill contamination!).
        let (fx, fy, fz) = (Fft::new(tile_xy), Fft::new(tile_xy), Fft::new(pz));
        let mut starts_x: Vec<usize> = (0..w).step_by(step).collect();
        let mut starts_y: Vec<usize> = (0..h).step_by(step).collect();
        if starts_x.is_empty() { starts_x.push(0); }
        if starts_y.is_empty() { starts_y.push(0); }

        let mut pa_bin = [0.0f64; MERGE_NBINS];
        let mut pb_bin = [0.0f64; MERGE_NBINS];
        let mut pa_raw_bin = [0.0f64; MERGE_NBINS];
        let mut pb_raw_bin = [0.0f64; MERGE_NBINS];
        let mut cross_bin = [0.0f64; MERGE_NBINS];
        let mut caa_bin = [0.0f64; MERGE_NBINS];
        let mut cbb_bin = [0.0f64; MERGE_NBINS];
        let mut cab_bin = [0.0f64; MERGE_NBINS];
        let mut naa_bin = [0.0f64; MERGE_NBINS];
        let mut nbb_bin = [0.0f64; MERGE_NBINS];
        let mut norm_na_sum = 0.0f64;
        let mut norm_nb_sum = 0.0f64;
        let mut norm_n_cnt = 0usize;
        let mut used_tiles = 0usize;

        for &y0 in &starts_y {
            let y_lo = y0.saturating_sub(ov);
            let y_hi = (y_lo + tile_xy).min(h);
            let y_lo = y_hi.saturating_sub(tile_xy);
            let th = y_hi - y_lo;
            for &x0 in &starts_x {
                let x_lo = x0.saturating_sub(ov);
                let x_hi = (x_lo + tile_xy).min(w);
                let x_lo = x_hi.saturating_sub(tile_xy);
                let tw = x_hi - x_lo;

                // Check 3D interior coverage across bottom, mid, and top Z planes (not just mid-Z!).
                let z_checks = [d / 8, d / 2, (7 * d / 8).min(d - 1)];
                let mut valid = 0usize;
                let mut tot = 0usize;
                for &zc in &z_checks {
                    for y in (0..th).step_by(4) {
                        let s0 = (zc * h + (y_lo + y)) * w + x_lo;
                        for x in (0..tw).step_by(4) {
                            tot += 1;
                            if mask_b[s0 + x] > 0.90 {
                                valid += 1;
                            }
                        }
                    }
                }
                if valid * 100 < tot * 70 {
                    continue;
                }

                let mut a_re = vec![0.0f32; t3];
                let mut a_im = vec![0.0f32; t3];
                let mut b_re = vec![0.0f32; t3];
                let mut b_im = vec![0.0f32; t3];
                fill_calib_tile_windowed(vol_a, vol_b_reg, mask_b, dims, x_lo, y_lo, tw, th, tile_xy, pz, &mut a_re, &mut b_re);
                fft3_rect(&fx, &fy, &fz, tile_xy, tile_xy, pz, &mut a_re, &mut a_im, false);
                fft3_rect(&fx, &fy, &fz, tile_xy, tile_xy, pz, &mut b_re, &mut b_im, false);

                for i in 0..t3 {
                    if wa_tab[i] > 0.8 && wb_tab[i] > 0.8 {
                        let bi = rbin_tab[i] as usize;
                        let (ar, ai) = (a_re[i] as f64, a_im[i] as f64);
                        let (br, bi_v) = (b_re[i] as f64, b_im[i] as f64);
                        let pa = ar * ar + ai * ai;
                        let pb = br * br + bi_v * bi_v;
                        let ha = ha_tab[i] as f64;
                        let hb = hb_tab[i] as f64;
                        pa_bin[bi] += pa / (ha * ha);
                        pb_bin[bi] += pb / (hb * hb);
                        pa_raw_bin[bi] += pa;
                        pb_raw_bin[bi] += pb;
                        cross_bin[bi] += ar * br + ai * bi_v;
                        cab_bin[bi] += (ar * br + ai * bi_v) / (ha * hb);
                    }
                }

                if let Some((a_ev, a_od, b_ev, b_od)) = halves {
                    let mut ae_re = vec![0.0f32; t3];
                    let mut ae_im = vec![0.0f32; t3];
                    let mut ao_re = vec![0.0f32; t3];
                    let mut ao_im = vec![0.0f32; t3];
                    let mut be_re = vec![0.0f32; t3];
                    let mut be_im = vec![0.0f32; t3];
                    let mut bo_re = vec![0.0f32; t3];
                    let mut bo_im = vec![0.0f32; t3];
                    fill_calib_tile_windowed(a_ev, b_ev, mask_b, dims, x_lo, y_lo, tw, th, tile_xy, pz, &mut ae_re, &mut be_re);
                    fill_calib_tile_windowed(a_od, b_od, mask_b, dims, x_lo, y_lo, tw, th, tile_xy, pz, &mut ao_re, &mut bo_re);
                    fft3_rect(&fx, &fy, &fz, tile_xy, tile_xy, pz, &mut ae_re, &mut ae_im, false);
                    fft3_rect(&fx, &fy, &fz, tile_xy, tile_xy, pz, &mut ao_re, &mut ao_im, false);
                    fft3_rect(&fx, &fy, &fz, tile_xy, tile_xy, pz, &mut be_re, &mut be_im, false);
                    fft3_rect(&fx, &fy, &fz, tile_xy, tile_xy, pz, &mut bo_re, &mut bo_im, false);
                    for i in 0..t3 {
                        if wa_tab[i] > 0.8 && wb_tab[i] > 0.8 && kpa_tab[i] <= k_crow_a && kpb_tab[i] <= k_crow_b {
                            let bi = rbin_tab[i] as usize;
                            let ha2 = (ha_tab[i] as f64).powi(2);
                            let hb2 = (hb_tab[i] as f64).powi(2);
                            let (aer, aei, aor, aoi) = (ae_re[i] as f64, ae_im[i] as f64, ao_re[i] as f64, ao_im[i] as f64);
                            let (ber, bei, bor, boi) = (be_re[i] as f64, be_im[i] as f64, bo_re[i] as f64, bo_im[i] as f64);
                            let caa = (aer * aor + aei * aoi) / ha2;
                            let cbb = (ber * bor + bei * boi) / hb2;
                            let da2 = (aer - aor).powi(2) + (aei - aoi).powi(2);
                            let db2 = (ber - bor).powi(2) + (bei - boi).powi(2);
                            caa_bin[bi] += caa;
                            cbb_bin[bi] += cbb;
                            naa_bin[bi] += 0.25 * da2 / ha2;
                            nbb_bin[bi] += 0.25 * db2 / hb2;
                            // Model-normalized Fourier noise variance `|E - O|² / (H² · Δθ · max(k_⊥, k_min))`:
                            // cancels 3D cubic B-spline noise damping & WBP sampling density identically!
                            if bi >= 2 && bi < MERGE_NBINS - 2 {
                                let den_a = ha2 * dt_a * (kpa_tab[i] as f64).max(k_min);
                                let den_b = hb2 * dt_b * (kpb_tab[i] as f64).max(k_min);
                                norm_na_sum += da2 / den_a;
                                norm_nb_sum += db2 / den_b;
                                norm_n_cnt += 1;
                            }
                        }
                    }
                }
                used_tiles += 1;
            }
        }

        let mut scale_b_radial = [1.0f32; MERGE_NBINS];
        let mut coh_ov_radial = [1.0f32; MERGE_NBINS];
        let mut s_glob = 1.0f64;
        let mut nu_eff = 1.0f64;

        if used_tiles > 0 {
            if halves.is_some() {
                // Step A: Reliable low/mid-frequency global overlap gain `s_glob` (huge DOF, zero noise bias).
                let (mut sum_caa, mut sum_cbb) = (0.0f64, 0.0f64);
                for bi in 1..(MERGE_NBINS * 2 / 3).max(4) {
                    if caa_bin[bi] > 0.0 && cbb_bin[bi] > 0.0 {
                        sum_caa += caa_bin[bi];
                        sum_cbb += cbb_bin[bi];
                    }
                }
                if sum_caa > 1e-12 && sum_cbb > 1e-12 {
                    s_glob = (sum_caa / sum_cbb).sqrt().clamp(0.25, 4.0);
                } else {
                    let pa_tot: f64 = pa_bin[1..MERGE_NBINS / 2].iter().sum();
                    let pb_tot: f64 = pb_bin[1..MERGE_NBINS / 2].iter().sum();
                    if pa_tot > 1e-12 && pb_tot > 1e-12 {
                        s_glob = (pa_tot / pb_tot).sqrt().clamp(0.25, 4.0);
                    }
                }

                // Step B: Per-shell Empirical-Bayes shrinkage gain `s_B(r)` toward `s_glob` (immune to
                // low-SNR cross-half ratio explosion AND immune to high-frequency noise bias!).
                for bi in 0..MERGE_NBINS {
                    let snr_a = caa_bin[bi].max(0.0) / naa_bin[bi].max(1e-12);
                    let snr_b = cbb_bin[bi].max(0.0) / nbb_bin[bi].max(1e-12);
                    let snr_min = snr_a.min(snr_b);
                    let lam = snr_min / (snr_min + 0.5);
                    let s_sh = if caa_bin[bi] > 0.0 && cbb_bin[bi] > 0.0 && snr_min > 0.15 {
                        let s_raw = (caa_bin[bi] / cbb_bin[bi]).sqrt().clamp(s_glob * 0.5, s_glob * 2.0);
                        lam * s_raw + (1.0 - lam) * s_glob
                    } else {
                        s_glob
                    };
                    scale_b_radial[bi] = s_sh as f32;

                    // Debiased registration phase coherence `γ(r) = C_AB / sqrt(C_AA · C_BB)`:
                    // only flags true misregistration when BOTH axes have measurable signal (`snr_min > 0.25`),
                    // never mistaking low cryo-ET SNR for registration failure!
                    if caa_bin[bi] > 0.0 && cbb_bin[bi] > 0.0 && snr_min > 0.25 {
                        let gamma = cab_bin[bi] / (caa_bin[bi] * cbb_bin[bi]).sqrt().max(1e-12);
                        coh_ov_radial[bi] = (gamma / 0.30).clamp(0.0, 1.0) as f32;
                    } else {
                        coh_ov_radial[bi] = 1.0;
                    }
                }

                // Step C: Gauge-invariant dimensionless noise variance ratio `ν_eff = (σ_B² · s_glob²) / σ_A²`.
                if norm_n_cnt > 64 && norm_na_sum > 1e-12 && norm_nb_sum > 1e-12 {
                    nu_eff = ((norm_nb_sum / norm_na_sum) * s_glob * s_glob).clamp(0.15, 8.0);
                }
            } else {
                // Full-volume fallback (when standalone `combine_fourier_3d` is called without halves).
                let pa_tot: f64 = pa_bin[1..MERGE_NBINS / 2].iter().sum();
                let pb_tot: f64 = pb_bin[1..MERGE_NBINS / 2].iter().sum();
                if pa_tot > 1e-12 && pb_tot > 1e-12 {
                    s_glob = (pa_tot / pb_tot).sqrt().clamp(0.25, 4.0);
                }
                for bi in 0..MERGE_NBINS {
                    if pa_bin[bi] > 1e-12 && pb_bin[bi] > 1e-12 {
                        scale_b_radial[bi] = (pa_bin[bi] / pb_bin[bi]).sqrt().clamp(s_glob * 0.5, s_glob * 2.0) as f32;
                        let fsc = cross_bin[bi] / (pa_raw_bin[bi] * pb_raw_bin[bi]).sqrt().max(1e-12);
                        coh_ov_radial[bi] = (fsc / 0.25).clamp(0.0, 1.0) as f32;
                    } else {
                        scale_b_radial[bi] = s_glob as f32;
                    }
                }
            }
            // Gentle 3-tap binomial smoothing across radial bins for continuous frozen gain.
            let raw_s = scale_b_radial;
            for bi in 1..MERGE_NBINS - 1 {
                scale_b_radial[bi] = 0.25 * raw_s[bi - 1] + 0.50 * raw_s[bi] + 0.25 * raw_s[bi + 1];
            }
        }

        let mut wt_a_tab = vec![0.0f32; t3];
        let mut wt_b_tab = vec![0.0f32; t3];
        wt_a_tab
            .par_iter_mut()
            .zip(wt_b_tab.par_iter_mut())
            .enumerate()
            .for_each(|(i, (w_a_out, w_b_out))| {
                let wa = wa_tab[i] as f64;
                let wb = wb_tab[i] as f64;
                let cover = wa.max(wb).clamp(0.0, 1.0);
                if cover <= 1e-4 {
                    *w_a_out = 0.0;
                    *w_b_out = 0.0;
                    return;
                }
                let bi = rbin_tab[i] as usize;
                let sb = scale_b_radial[bi] as f64;
                let sb_rel = (sb / s_glob.max(1e-6)).clamp(0.4, 2.5);
                let coh = if wa > 0.5 && wb > 0.5 { coh_ov_radial[bi] as f64 } else { 1.0 };
                let ra = rho_a_tab[i] as f64;
                // Dimensionless inverse-variance ratio: strictly gauge-invariant to arbitrary Axis B scale!
                let rb = (rho_b_tab[i] as f64 * coh) / (nu_eff * sb_rel * sb_rel);
                let denom = ra + rb;
                if denom > 1e-12 {
                    *w_a_out = (cover * (ra / denom)) as f32;
                    *w_b_out = (cover * (rb / denom) * sb) as f32;
                } else {
                    *w_a_out = 0.0;
                    *w_b_out = 0.0;
                }
            });

        eprintln!(
            "dual_axis merge_plan v4.1: tiles={used_tiles} dtheta=({dt_a:.2}°,{dt_b:.2}°) k_crow=({k_crow_a:.2},{k_crow_b:.2}) s_glob={s_glob:.3} nu_eff_B/A={nu_eff:.3} s_B[lo/mid/hi]=({:.2},{:.2},{:.2}) coh[lo/mid/hi]=({:.2},{:.2},{:.2})",
            scale_b_radial[2],
            scale_b_radial[MERGE_NBINS / 2],
            scale_b_radial[MERGE_NBINS - 4],
            coh_ov_radial[2],
            coh_ov_radial[MERGE_NBINS / 2],
            coh_ov_radial[MERGE_NBINS - 4],
        );

        Self {
            tile_xy,
            ov,
            pz,
            wt_a_tab,
            wt_b_tab,
            scale_b_radial,
            coh_ov_radial,
            noise_var_ratio_b_over_a: nu_eff,
        }
    }

    /// Applies the frozen linear 3D Fourier fusion plan to a pair of aligned volumes `(vol_a, vol_b_reg)`.
    pub fn apply(&self, vol_a: &[f32], vol_b_reg: &[f32], mask_b: &[f32], dims: [usize; 3]) -> Buf {
        let [w, h, d] = dims;
        let len = w * h * d;
        let tile_xy = self.tile_xy;
        let ov = self.ov;
        let step = tile_xy - 2 * ov;
        let pz = self.pz;
        let t3 = tile_xy * tile_xy * pz;

        let mut acc = Buf::zeros(len);
        let mut wsum = Buf::zeros(len);
        let (fx, fy, fz) = (Fft::new(tile_xy), Fft::new(tile_xy), Fft::new(pz));
        let mut starts_x: Vec<usize> = (0..w).step_by(step).collect();
        let mut starts_y: Vec<usize> = (0..h).step_by(step).collect();
        if starts_x.is_empty() { starts_x.push(0); }
        if starts_y.is_empty() { starts_y.push(0); }

        let blend1d = |i: usize, lo: usize, hi: usize, dim: usize| -> f32 {
            let dl = if lo == 0 { ov as f32 } else { (i as f32 + 0.5).min(ov as f32) };
            let dr = if hi == dim { ov as f32 } else { ((hi - lo) as f32 - 0.5 - i as f32).min(ov as f32) };
            let d_min = dl.min(dr).clamp(0.0, ov as f32);
            if d_min >= ov as f32 {
                1.0
            } else {
                0.5 - 0.5 * (std::f32::consts::PI * d_min / ov as f32).cos()
            }
        };

        for &y0 in &starts_y {
            let y_lo = y0.saturating_sub(ov);
            let y_hi = (y_lo + tile_xy).min(h);
            let y_lo = y_hi.saturating_sub(tile_xy);
            let th = y_hi - y_lo;
            for &x0 in &starts_x {
                let x_lo = x0.saturating_sub(ov);
                let x_hi = (x_lo + tile_xy).min(w);
                let x_lo = x_hi.saturating_sub(tile_xy);
                let tw = x_hi - x_lo;

                let mut a_re = vec![0.0f32; t3];
                let mut a_im = vec![0.0f32; t3];
                let mut b_re = vec![0.0f32; t3];
                let mut b_im = vec![0.0f32; t3];
                let ma = fill_tile_pair(vol_a, vol_b_reg, mask_b, dims, x_lo, y_lo, tw, th, tile_xy, pz, &mut a_re, &mut b_re);

                fft3_rect(&fx, &fy, &fz, tile_xy, tile_xy, pz, &mut a_re, &mut a_im, false);
                fft3_rect(&fx, &fy, &fz, tile_xy, tile_xy, pz, &mut b_re, &mut b_im, false);

                a_re.par_iter_mut()
                    .zip(a_im.par_iter_mut())
                    .enumerate()
                    .for_each(|(i, (ar, ai))| {
                        let wa = self.wt_a_tab[i];
                        let wb = self.wt_b_tab[i];
                        *ar = wa * *ar + wb * b_re[i];
                        *ai = wa * *ai + wb * b_im[i];
                    });

                fft3_rect(&fx, &fy, &fz, tile_xy, tile_xy, pz, &mut a_re, &mut a_im, true);

                for z in 0..d {
                    for y in 0..th {
                        let wy = blend1d(y, y_lo, y_hi, h);
                        let d0 = (z * h + (y_lo + y)) * w + x_lo;
                        let s0 = (z * tile_xy + y) * tile_xy;
                        for x in 0..tw {
                            let wgt = wy * blend1d(x, x_lo, x_hi, w);
                            acc[d0 + x] += wgt * (a_re[s0 + x] + ma);
                            wsum[d0 + x] += wgt;
                        }
                    }
                }
            }
        }

        // Outside Axis B's valid FOV (`mask_b < 1.0`), smoothly return pure untouched Axis A
        // so single-axis border regions are never distorted by edge padding.
        let out = Buf::from_fn(len, |i| {
            let ws = wsum[i];
            let merged = if ws > 1e-6 { acc[i] / ws } else { vol_a[i] };
            let m = mask_b[i].clamp(0.0, 1.0);
            if m >= 0.999 {
                merged
            } else if m <= 1e-4 {
                vol_a[i]
            } else {
                m * merged + (1.0 - m) * vol_a[i]
            }
        });
        out.trim();
        out
    }
}

/// Fills a 3D tile `(tile_xy × tile_xy × pz)` with local-mean-centered Axis A & B data,
/// using smoothly cosine-tapered Z mirror padding in `d..pz` to prevent Z-boundary Gibbs ringing.
fn fill_tile_pair(
    vol_a: &[f32],
    vol_b_reg: &[f32],
    mask_b: &[f32],
    dims: [usize; 3],
    x_lo: usize,
    y_lo: usize,
    tw: usize,
    th: usize,
    tile_xy: usize,
    pz: usize,
    a_re: &mut [f32],
    b_re: &mut [f32],
) -> f32 {
    let [w, h, d] = dims;
    let mut mean_a = 0.0f64;
    let mut cnt = 0usize;
    for z in 0..d {
        for y in 0..th {
            let s0 = (z * h + (y_lo + y)) * w + x_lo;
            for x in 0..tw {
                let v = vol_a[s0 + x];
                if v.is_finite() {
                    mean_a += v as f64;
                    cnt += 1;
                }
            }
        }
    }
    let ma = (mean_a / cnt.max(1) as f64) as f32;
    for z in 0..d {
        for y in 0..th {
            let s0 = (z * h + (y_lo + y)) * w + x_lo;
            let d0 = (z * tile_xy + y) * tile_xy;
            for x in 0..tw {
                let va = vol_a[s0 + x] - ma;
                let m = mask_b[s0 + x];
                let vb = if m > 0.0 { m * (vol_b_reg[s0 + x] - ma) + (1.0 - m) * va } else { va };
                a_re[d0 + x] = if va.is_finite() { va } else { 0.0 };
                b_re[d0 + x] = if vb.is_finite() { vb } else { 0.0 };
            }
        }
    }
    // Smooth cosine-tapered mirror continuation across `d..pz` eliminates hard Z-step Gibbs ringing.
    let pad = pz.saturating_sub(d);
    let half = pad / 2;
    let plane = tile_xy * tile_xy;
    for k in 0..half {
        let taper = 0.5 * (1.0 + (std::f32::consts::PI * (k as f32 + 0.5) / half as f32).cos());
        let z_top = d + k;
        let src_top = d.saturating_sub(1 + k.min(d - 1));
        let z_bot = pz - 1 - k;
        let src_bot = k.min(d - 1);
        for p in 0..plane {
            a_re[z_top * plane + p] = a_re[src_top * plane + p] * taper;
            b_re[z_top * plane + p] = b_re[src_top * plane + p] * taper;
            if z_bot > z_top {
                a_re[z_bot * plane + p] = a_re[src_bot * plane + p] * taper;
                b_re[z_bot * plane + p] = b_re[src_bot * plane + p] * taper;
            }
        }
    }
    ma
}

/// Fills a 3D calibration tile using an identical smooth 3D interior window (`mask_b * hann_3d`)
/// on BOTH Axis A and Axis B with ZERO A-into-B backfill so calibration spectra & noise ratios
/// are strictly uncontaminated by copied Axis A signal/noise (Astra P0).
fn fill_calib_tile_windowed(
    vol_a: &[f32],
    vol_b_reg: &[f32],
    mask_b: &[f32],
    dims: [usize; 3],
    x_lo: usize,
    y_lo: usize,
    tw: usize,
    th: usize,
    tile_xy: usize,
    _pz: usize,
    a_re: &mut [f32],
    b_re: &mut [f32],
) {
    let [w, h, d] = dims;
    let hann = |i: usize, len: usize| -> f32 {
        if len <= 1 {
            1.0
        } else {
            0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (len - 1) as f32).cos()
        }
    };
    let wx: Vec<f32> = (0..tw).map(|x| hann(x, tw)).collect();
    let wy: Vec<f32> = (0..th).map(|y| hann(y, th)).collect();
    let wz: Vec<f32> = (0..d).map(|z| hann(z, d)).collect();
    // Compute weighted interior means separately for A and B on the exact same `mask_b * hann_3d` support.
    let (mut sa, mut sb, mut sw) = (0.0f64, 0.0f64, 0.0f64);
    for z in 0..d {
        let wz_v = wz[z] as f64;
        for y in 0..th {
            let wzy = wz_v * wy[y] as f64;
            let s0 = (z * h + (y_lo + y)) * w + x_lo;
            for x in 0..tw {
                let m = mask_b[s0 + x] as f64;
                if m > 0.0 {
                    let va = vol_a[s0 + x];
                    let vb = vol_b_reg[s0 + x];
                    if va.is_finite() && vb.is_finite() {
                        let ww = wzy * wx[x] as f64 * m;
                        sa += ww * va as f64;
                        sb += ww * vb as f64;
                        sw += ww;
                    }
                }
            }
        }
    }
    let ma = if sw > 1e-12 { (sa / sw) as f32 } else { 0.0 };
    let mb = if sw > 1e-12 { (sb / sw) as f32 } else { 0.0 };
    for z in 0..d {
        let wz_v = wz[z];
        for y in 0..th {
            let wzy = wz_v * wy[y];
            let s0 = (z * h + (y_lo + y)) * w + x_lo;
            let d0 = (z * tile_xy + y) * tile_xy;
            for x in 0..tw {
                let m = mask_b[s0 + x].clamp(0.0, 1.0);
                let ww = wzy * wx[x] * m;
                if ww > 0.0 {
                    let va = vol_a[s0 + x];
                    let vb = vol_b_reg[s0 + x];
                    a_re[d0 + x] = if va.is_finite() { (va - ma) * ww } else { 0.0 };
                    b_re[d0 + x] = if vb.is_finite() { (vb - mb) * ww } else { 0.0 };
                }
            }
        }
    }
}

/// Combines aligned Axis A and registered Axis B tomograms in 3D Fourier space on
/// their union support `M_A ∪ M_B` using exact WBP sampling-density + directional MTF² weighting.
pub fn combine_fourier_3d(
    vol_a: &[f32],
    vol_b_reg: &[f32],
    mask_b: &[f32],
    dims: [usize; 3],
    range_a: [f32; 2],
    range_b: [f32; 2],
    azimuth_deg: f64,
) -> Buf {
    let (sa, ca) = azimuth_deg.to_radians().sin_cos();
    let affine = [[ca, sa, 0.0, 0.0], [-sa, ca, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
    let plan = DualMergePlan::build(vol_a, vol_b_reg, mask_b, dims, range_a, range_b, affine, azimuth_deg, 1.0, 1.0, None);
    plan.apply(vol_a, vol_b_reg, mask_b, dims)
}

/// Summary returned by [`run_dual_auto`] for CLI / desktop UI integration.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DualAutoResult {
    pub path: String,
    pub raw: String,
    pub axis_a: String,
    pub axis_b: String,
    pub bin: usize,
    pub thickness: usize,
    pub registration: DualRegistration,
    pub second_axis: SecondAxis,
    pub done: Vec<String>,
    pub note: Option<String>,
    pub ms: f64,
}

/// Runs full automatic dual-axis reconstruction, registration, Fourier combination,
/// and optional 3D missing-cone filling / Self-Wiener denoising on `(ds_a, ds_b)`.
pub fn run_dual_auto(
    dev: &burn::tensor::Device,
    ds_a: &mut Dataset,
    ds_b: &mut Dataset,
    req: &super::auto::AutoReq,
    progress: super::pipeline::Progress,
) -> Result<DualAutoResult> {
    let now = std::time::Instant::now();
    let steps = req.purpose.steps();
    let img_a = super::pipeline::open(&ds_a.stack)?;
    let img_b = super::pipeline::open(&ds_b.stack)?;
    let px = req
        .pixel_a
        .or(ds_a.optics.pixel_a)
        .or_else(|| img_a.info().pixel_size.map(|_| crate::align::pixel_a(img_a.info())))
        .unwrap_or(10.0);
    let bin = match steps.bin.filter(|b| super::validate_bin(*b).is_ok()) {
        Some(b) => b,
        None => super::auto::output_bin(img_a.info().width, img_a.info().height, px, req.purpose.voxel()),
    };
    drop(img_a);
    drop(img_b);

    // Step 1: Align, estimate CTF (optional), and reconstruct each axis with independent halves
    // (movie halves if present, else alternating even/odd tilt-split halves!).
    let base_steps = super::auto::Steps {
        fine_align: steps.fine_align,
        denoise: false,
        wedge: false,
        flatten: steps.flatten,
        bin: Some(bin),
        denoise_method: steps.denoise_method,
    };
    let sub_req = super::auto::AutoReq {
        pixel_a: req.pixel_a,
        purpose: super::auto::Purpose::Custom(base_steps),
        fresh: req.fresh,
        membranes: false,
        denoise_model: req.denoise_model.clone(),
        high_precision: req.high_precision,
    };
    progress("双轴 · 第 1/4 步：对齐并重构 A 轴", 0, 2);
    let _ra = super::auto::run(dev, ds_a, &sub_req, &|s, i, n| progress(&format!("A 轴 · {s}"), i, n))?;
    progress("双轴 · 第 1/4 步：对齐并重构 B 轴", 1, 2);
    let _rb = super::auto::run(dev, ds_b, &sub_req, &|s, i, n| progress(&format!("B 轴 · {s}"), i, n))?;

    // Reconstruct matched-thickness WBP full + even/odd halves for both Axis A and Axis B
    // so dual-axis Fourier combination has linear WBP transfer and independent noise halves.
    let a_align = ds_a.alignment.clone().context("A 轴未完成对齐")?;
    let b_align = ds_b.alignment.clone().context("B 轴未完成对齐")?;
    let a_tomo = ds_a.tomograms.iter().rev().find(|t| t.kind == "full" && t.bin == bin).cloned().context("A 轴未生成断层图")?;
    let b_tomo = ds_b.tomograms.iter().rev().find(|t| t.kind == "full" && t.bin == bin).cloned().context("B 轴未生成断层图")?;
    let thickness = a_tomo.thickness.max(b_tomo.thickness);
    let (z_off_a, y_slope_a) = a_tomo.sloped.map(|s| (s[0], s[1])).unwrap_or((a_tomo.z_offset.unwrap_or(0.0), 0.0));
    let (z_off_b, y_slope_b) = b_tomo.sloped.map(|s| (s[0], s[1])).unwrap_or((b_tomo.z_offset.unwrap_or(0.0), 0.0));

    let out_px_a = px * bin as f64;
    let build_wbp_halves = |d: &mut Dataset, z_off: f64, y_slope: f64, tag_label: &str, prefix: &str| -> Result<(String, [String; 2], bool)> {
        let phase_flip = d.ctf.as_ref().is_some_and(|c| c.tilts.iter().any(|t| !t.estimated && t.score > 0.05));
        let ctf_3d = phase_flip && (out_px_a <= 10.0 || req.purpose == super::auto::Purpose::Sta);
        let recon_req = super::pipeline::ReconStep {
            bin,
            params: super::recon::Params {
                method: super::recon::Method::Wbp,
                thickness,
                iterations: 1,
                lambda: 0.5,
                non_negative: false,
                // Use pure Ramp (matching single-axis WBP): 1D Hamming creates 3x-82x directional
                // anisotropy perpendicular to each tilt axis, causing dual-axis overlap blur.
                filter: super::recon::Filter::Ramp,
                z_offset: z_off,
                y_slope,
                backend: "auto".into(),
            },
            halves: true,
            phase_flip,
            ctf_3d,
            label: Some(tag_label.to_string()),
        };
        let made = super::pipeline::reconstruct(d, &recon_req, &|s, i, n| progress(&format!("{prefix} · {s}"), i, n))?;
        if made.paths.len() < 3 {
            bail!("{prefix} 无法生成奇偶半体积");
        }
        Ok((made.paths[0].clone(), [made.paths[1].clone(), made.paths[2].clone()], phase_flip))
    };

    let (a_full_p, [a_ev_p, a_od_p], flip_a) = build_wbp_halves(ds_a, z_off_a, y_slope_a, "dual_a", "A 轴")?;
    let (b_full_p, [b_ev_p, b_od_p], flip_b) = build_wbp_halves(ds_b, z_off_b, y_slope_b, "dual_b", "B 轴")?;

    // Step 2: 3D Affine + TPS Registration (B → A)
    progress("双轴 · 第 2/4 步：三维配准 B 轴到 A 轴", 0, 1);
    let (va, dims_a, px_out) = load_mrc_vol(&a_full_p)?;
    let (vb, dims_b, _) = load_mrc_vol(&b_full_p)?;
    let reg = register_b_to_a(&va, dims_a, &vb, dims_b, progress)?;

    let range_and_step = |a: &super::Alignment| -> ([f32; 2], f64) {
        let mut used: Vec<f64> = a.views.iter().filter(|v| !v.excluded).map(|v| v.refined()).collect();
        used.sort_by(f64::total_cmp);
        let lo = used.first().copied().unwrap_or(-60.0) as f32;
        let hi = used.last().copied().unwrap_or(60.0) as f32;
        let mut steps: Vec<f64> = used.windows(2).map(|w| (w[1] - w[0]).abs()).filter(|&d| d > 1e-4).collect();
        steps.sort_by(f64::total_cmp);
        let med_dt = steps.get(steps.len() / 2).copied().unwrap_or(1.0);
        ([lo, hi], med_dt)
    };
    let (range_a, dt_a) = range_and_step(&a_align);
    let (range_b, dt_b) = range_and_step(&b_align);
    let second_axis = SecondAxis {
        min_tilt: range_b[0],
        max_tilt: range_b[1],
        azimuth_deg: reg.azimuth_deg as f32,
    };

    // Step 3: Pure geometric 3D cubic B-spline warp of Axis B (full, even, odd) + ONE shared
    // DC mean offset from `full` (ZERO per-half or mismatched `std_a/std_b` scaling!), then build
    // ONE frozen linear `DualMergePlan` using the halves for unbiased Fourier gain & noise calibration,
    // and apply the exact same linear operator identically to `(full, even, odd)`.
    progress("双轴 · 第 3/4 步：重采样与校准双轴合并计划", 0, 4);
    let (mut vb_reg, mask_b) = warp_b_to_a_geom(dims_a, &vb, dims_b, &reg);
    drop(vb);
    let dc_offset = overlap_mean_offset(&va, &vb_reg, &mask_b, dims_a);
    apply_mean_offset(&mut vb_reg, &mask_b, dc_offset);

    progress("双轴 · 第 3/4 步：重采样双半体积", 1, 4);
    let (va_ev, _, _) = load_mrc_vol(&a_ev_p)?;
    let (vb_ev, _, _) = load_mrc_vol(&b_ev_p)?;
    let (mut vb_ev_reg, _) = warp_b_to_a_geom(dims_a, &vb_ev, dims_b, &reg);
    drop(vb_ev);
    apply_mean_offset(&mut vb_ev_reg, &mask_b, dc_offset);

    let (va_od, _, _) = load_mrc_vol(&a_od_p)?;
    let (vb_od, _, _) = load_mrc_vol(&b_od_p)?;
    let (mut vb_od_reg, _) = warp_b_to_a_geom(dims_a, &vb_od, dims_b, &reg);
    drop(vb_od);
    apply_mean_offset(&mut vb_od_reg, &mask_b, dc_offset);

    let merge_plan = DualMergePlan::build(
        &va,
        &vb_reg,
        &mask_b,
        dims_a,
        range_a,
        range_b,
        reg.affine_a_to_b,
        reg.azimuth_deg,
        dt_a,
        dt_b,
        Some((&va_ev, &va_od, &vb_ev_reg, &vb_od_reg)),
    );

    progress("双轴 · 第 3/4 步：傅立叶空间双轴合并（完整体积）", 2, 4);
    let dual_full = merge_plan.apply(&va, &vb_reg, &mask_b, dims_a);
    drop(va); drop(vb_reg);

    progress("双轴 · 第 3/4 步：傅立叶空间双轴合并（奇偶半体积）", 3, 4);
    let dual_ev = merge_plan.apply(&va_ev, &vb_ev_reg, &mask_b, dims_a);
    drop(va_ev); drop(vb_ev_reg);
    let dual_od = merge_plan.apply(&va_od, &vb_od_reg, &mask_b, dims_a);
    drop(va_od); drop(vb_od_reg); drop(mask_b);

    let base_stem = detect_pair(Path::new(&ds_a.stack))
        .map(|p| p.base_name)
        .unwrap_or_else(|| {
            Path::new(&ds_a.stack)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("dual")
                .to_string()
        });
    let root = crate::project_dirs::root_of(Path::new(&ds_a.stack));
    let tomo_dir = root.join(crate::project_dirs::TOMOGRAMS);
    let clean_dir = root.join(crate::project_dirs::CLEAN);
    std::fs::create_dir_all(&tomo_dir)?;
    std::fs::create_dir_all(&clean_dir)?;
    let raw_path = tomo_dir.join(format!("{base_stem}_dual_b{bin}.mrc")).to_string_lossy().into_owned();
    let ev_path = tomo_dir.join(format!("{base_stem}_dual_b{bin}_even.mrc")).to_string_lossy().into_owned();
    let od_path = tomo_dir.join(format!("{base_stem}_dual_b{bin}_odd.mrc")).to_string_lossy().into_owned();
    super::output::write_mrc(&raw_path, &dual_full, dims_a, px_out, false)?;
    super::output::write_mrc(&ev_path, &dual_ev, dims_a, px_out, false)?;
    super::output::write_mrc(&od_path, &dual_od, dims_a, px_out, false)?;
    drop(dual_full);

    let mut done = vec!["双轴合并".to_string()];
    if steps.fine_align { done.insert(0, "精对齐".to_string()); }
    if steps.flatten { done.push("自动展平".to_string()); }
    let mut final_path = raw_path.clone();
    let mut note: Option<String> = None;

    // Step 4: Dual-Axis Missing-Cone Filling + Self-Wiener Denoising via `wedge.rs`
    if steps.wedge {
        if *dev == burn::tensor::Device::flex() && !cfg!(test) && std::env::var_os("TMV_WEDGE_ALLOW_CPU").is_none() {
            note = Some("没有可用 GPU，已跳过双轴去缺失锥（双轴合并断层图已生成）".into());
        } else {
            progress("双轴 · 第 4/4 步：去缺失锥与降噪", 0, 1);
            let tilts_a: Vec<f32> = a_align.views.iter().filter(|v| !v.excluded).map(|v| v.refined() as f32).collect();
            let mut cfg = super::pipeline::halves_config(None);
            cfg.dual_axis = Some(second_axis);
            cfg.self_wiener = true;
            // Respect 3-layer CTF guard automatically via pixel size / defocus
            if px_out.is_finite() && px_out > 0.0 {
                cfg.ctf_pixel_a = px_out as f32;
            }
            let tick = |p: crate::wedge::Progress| {
                if p.iteration > p.iterations {
                    progress("双轴去缺失锥：应用", p.step, p.steps);
                } else {
                    progress(
                        &format!("双轴去缺失锥：第 {}/{} 轮", p.iteration, p.iterations),
                        (p.iteration.max(1) - 1) * p.steps + p.step,
                        p.iterations * p.steps,
                    );
                }
            };
            let res = crate::wedge::train_halves_and_apply_dual(dev, true, &dual_ev, &dual_od, dims_a, &tilts_a, &cfg, None, true, tick)?;
            let cone_path = clean_dir.join(format!("{base_stem}_dual_b{bin}_cone.mrc")).to_string_lossy().into_owned();
            super::output::write_mrc(&cone_path, &res.raw, dims_a, px_out, false)?;
            final_path = cone_path.clone();
            let mut disp_opt = res.wiener;
            let mut hybrid_used = false;
            if steps.denoise && steps.denoise_method == super::auto::DenoiseMethod::IcoSym && dims_a[2] >= 16 && *dev != burn::tensor::Device::flex() {
                use crate::denoise_icosym::{self as ico, IcoSymConfig, IcoSymInferMode};
                ico::clear_cancel();
                let folds: [&[f32]; 2] = [&dual_ev[..], &dual_od[..]];
                let tilt_range = [range_a[0].min(range_b[0]), range_a[1].max(range_b[1])];
                let ico_res = if let Some(mp) = req.denoise_model.as_deref().filter(|s| !s.trim().is_empty()) {
                    progress("双轴混合展示：IcoSym-3D 加载零样本模型", 0, 1);
                    ico::load_icosym_bundle(dev, Path::new(mp)).and_then(|active| {
                        ico::apply_icosym_zeroshot_with_progress(
                            dev,
                            &active.model,
                            &folds,
                            dims_a,
                            IcoSymInferMode::SinglePassFull,
                            true,
                            &mut |done, tot| progress("双轴混合展示：IcoSym-3D 零样本推理", done, tot),
                        )
                    })
                } else {
                    let ico_cfg = IcoSymConfig::for_dims(dims_a, 150, tilt_range);
                    ico::train_icosym_with_progress(dev, &folds, dims_a, &ico_cfg, &mut |s, n, _| {
                        progress("双轴混合展示：IcoSym-3D 训练", s, n);
                    })
                    .and_then(|trained| {
                        ico::apply_icosym_full_dose_with_progress(
                            dev,
                            &trained,
                            &folds,
                            dims_a,
                            IcoSymInferMode::CrossFold,
                            &mut |done, tot| progress("双轴混合展示：IcoSym-3D 推理", done, tot),
                        )
                    })
                };
                if let Ok(ico_vol) = ico_res {
                    progress("双轴混合展示：融合实测锥与缺失锥", 0, 1);
                    disp_opt = Some(crate::wedge::fuse_measured_and_missing_display_buf(
                        &ico_vol,
                        &res.raw,
                        &dual_ev,
                        &dual_od,
                        dims_a,
                        &tilts_a,
                        &cfg,
                    ));
                    hybrid_used = true;
                }
            }
            if let Some(wiener) = &disp_opt {
                let sw_path = clean_dir.join(format!("{base_stem}_dual_b{bin}_cone_wiener.mrc")).to_string_lossy().into_owned();
                super::output::write_mrc(&sw_path, wiener, dims_a, px_out, false)?;
                final_path = sw_path;
                done.push(if hybrid_used { "IcoSym-3D 混合降噪" } else { "Self-Wiener 降噪" }.into());
            }
            done.push("去缺失锥".into());
        }
    } else if steps.denoise {
        // When `IcoSym-3D` is selected and a GPU is available, run zero-phase directional
        // 3D CrossFold denoising on the independent dual-axis halves; otherwise fall back to
        // our truth-anchored optimal display Wiener + linear gold-bead split.
        let use_icosym = steps.denoise_method == super::auto::DenoiseMethod::IcoSym
            && (*dev != burn::tensor::Device::flex() || cfg!(test));
        if use_icosym {
            use crate::denoise_icosym::{self as ico, IcoSymConfig, IcoSymInferMode};
            ico::clear_cancel();
            let deconv_path = clean_dir.join(format!("{base_stem}_dual_b{bin}_icosym.mrc")).to_string_lossy().into_owned();
            let tilt_range = [range_a[0].min(range_b[0]), range_a[1].max(range_b[1])];
            let folds: [&[f32]; 2] = [&dual_ev[..], &dual_od[..]];
            let out_vec = if let Some(model_path) = req.denoise_model.as_deref().filter(|s| !s.trim().is_empty()) {
                progress("双轴 · 第 4/4 步：IcoSym-3D 加载零样本模型", 0, 1);
                let active = ico::load_icosym_bundle(dev, Path::new(model_path))?;
                ico::apply_icosym_zeroshot_with_progress(
                    dev,
                    &active.model,
                    &folds,
                    dims_a,
                    IcoSymInferMode::SinglePassFull,
                    true,
                    &mut |done, tot| progress("双轴 · 第 4/4 步：IcoSym-3D 零样本推理", done, tot),
                )?
            } else {
                let cfg = IcoSymConfig::for_dims(dims_a, 150, tilt_range);
                let trained = ico::train_icosym_with_progress(
                    dev,
                    &folds,
                    dims_a,
                    &cfg,
                    &mut |s, n, _| progress("双轴 · 第 4/4 步：IcoSym-3D 训练", s, n),
                )?;
                ico::apply_icosym_full_dose_with_progress(
                    dev,
                    &trained,
                    &folds,
                    dims_a,
                    IcoSymInferMode::CrossFold,
                    &mut |done, tot| progress("双轴 · 第 4/4 步：IcoSym-3D 推理", done, tot),
                )?
            };
            super::output::write_mrc(&deconv_path, &out_vec, dims_a, px_out, false)?;
            final_path = deconv_path;
            done.push("IcoSym-3D 降噪".into());
        } else {
            let deconv_path = clean_dir.join(format!("{base_stem}_dual_b{bin}_deconv.mrc")).to_string_lossy().into_owned();
            let avg = Buf::from_fn(dims_a[0] * dims_a[1] * dims_a[2], |i| 0.5 * (dual_ev[i] + dual_od[i]));
            let fsc = crate::wedge::measure_cross_half_fsc(&dual_ev, &dual_od, dims_a);
            let cleaned = if !fsc.is_empty() {
                crate::wedge::apply_self_wiener_bfactor_buf(&avg, dims_a, &fsc, 0.0, px_out as f32)
            } else {
                avg
            };
            super::output::write_mrc(&deconv_path, &cleaned, dims_a, px_out, false)?;
            final_path = deconv_path;
            done.push("双半降噪".into());
        }
    }

    ds_a.dual_partner = Some(ds_b.stack.clone());
    ds_a.dual_registration = Some(reg.clone());
    ds_a.add_tomogram(super::dataset::Tomogram {
        path: raw_path.clone(),
        kind: "dual".into(),
        bin,
        thickness,
        method: "dual-wbp".into(),
        phase_flipped: flip_a || flip_b,
        halves: Some([ev_path, od_path]),
        look: None,
        z_offset: Some(z_off_a),
        sloped: (y_slope_a != 0.0).then_some([z_off_a, y_slope_a]),
        trust: None,
        pyramid_manifest: None,
        raw: None,
    });
    let key = match req.purpose {
        super::auto::Purpose::Survey => "survey",
        super::auto::Purpose::Sta => "sta",
        _ => "display",
    };
    ds_a.made.insert(key.into(), final_path.clone());
    ds_a.made_steps.insert(key.into(), done.clone());
    ds_a.save()?;

    Ok(DualAutoResult {
        path: final_path,
        raw: raw_path,
        axis_a: ds_a.stack.clone(),
        axis_b: ds_b.stack.clone(),
        bin,
        thickness,
        registration: reg,
        second_axis,
        done,
        note,
        ms: now.elapsed().as_secs_f64() * 1e3,
    })
}

fn load_mrc_vol(path: &str) -> Result<(Buf, [usize; 3], f64)> {
    let (v, dims, px) = super::pipeline::load(path)?;
    let out: Buf = v.into();
    out.trim();
    Ok((out, dims, px))
}

/// Axis-aligned 3D region of interest inside a full aligned tilt-series frame `[W, H, nz]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RoiBox {
    pub x0: usize,
    pub y0: usize,
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
}

#[inline]
fn lerp_row(row: &[f32], x: f64) -> f32 {
    let w = row.len();
    let i = x.floor();
    if i >= 0.0 && i < (w - 1) as f64 {
        let idx = i as usize;
        let f = (x - i) as f32;
        return row[idx] * (1.0 - f) + row[idx + 1] * f;
    }
    if i < -1.0 || i >= w as f64 {
        return 0.0;
    }
    let f = (x - i) as f32;
    let a = if i >= 0.0 && i < w as f64 { row[i as usize] } else { 0.0 };
    let b = if i + 1.0 >= 0.0 && i + 1.0 < w as f64 { row[(i + 1.0) as usize] } else { 0.0 };
    a * (1.0 - f) + b * f
}

/// Exact streaming ROI Weighted Back-Projection from per-view aligned (and optionally
/// CTF phase-flipped) `full_w × full_h` planes. Applies the FULL-WIDTH 1D ramp filter
/// (`2 * full_w` zero-padded FFT, zero horizontal truncation) only to `roi.y0..roi.y0+roi.ny`,
/// preserves exact full-frame `z_offset` and `y_slope` depth geometry, and accumulates
/// `(full, even, odd)` simultaneously in a single pass over the tilt series.
pub fn wbp_roi_from_planes(
    full_w: usize,
    full_h: usize,
    angles: &[f64],
    roi: RoiBox,
    z_offset: f64,
    y_slope: f64,
    filter: super::recon::Filter,
    get_plane: &mut dyn FnMut(usize) -> Result<Vec<f32>>,
    progress: &(dyn Fn(usize, usize) + Sync),
) -> Result<(Buf, Buf, Buf)> {
    let nv = angles.len();
    if nv < 6 {
        bail!("ROI WBP 需要至少 6 个可用倾角");
    }
    if roi.nx == 0 || roi.ny == 0 || roi.nz == 0 || roi.x0 + roi.nx > full_w || roi.y0 + roi.ny > full_h {
        bail!("ROI 范围超出图像尺寸 ({full_w}x{full_h})");
    }

    // Alternating even/odd tilt split sorted by refined tilt angle (identical to `pipeline::reconstruct`).
    let mut order: Vec<usize> = (0..nv).collect();
    order.sort_by(|&i, &j| angles[i].total_cmp(&angles[j]));
    let mut is_even = vec![false; nv];
    let mut angles_even = Vec::with_capacity((nv + 1) / 2);
    let mut angles_odd = Vec::with_capacity(nv / 2);
    let mut half_idx = vec![0usize; nv];
    for (rank, &v) in order.iter().enumerate() {
        if rank % 2 == 0 {
            is_even[v] = true;
            half_idx[v] = angles_even.len();
            angles_even.push(angles[v]);
        } else {
            is_even[v] = false;
            half_idx[v] = angles_odd.len();
            angles_odd.push(angles[v]);
        }
    }
    // Keep even/odd view weights identical to `pipeline::reconstruct` (which filters `views` in original order).
    let mut ev_angles_orig = Vec::with_capacity(angles_even.len());
    let mut od_angles_orig = Vec::with_capacity(angles_odd.len());
    for v in 0..nv {
        if is_even[v] {
            half_idx[v] = ev_angles_orig.len();
            ev_angles_orig.push(angles[v]);
        } else {
            half_idx[v] = od_angles_orig.len();
            od_angles_orig.push(angles[v]);
        }
    }

    let g_full = super::recon::Geometry::new(full_w, roi.nz, angles, z_offset)?;
    let g_even = super::recon::Geometry::new(full_w, roi.nz, &ev_angles_orig, z_offset)?;
    let g_odd = super::recon::Geometry::new(full_w, roi.nz, &od_angles_orig, z_offset)?;
    let scale_full: Vec<f32> = g_full.weight.iter().map(|&k| (k / nv as f64) as f32).collect();
    let scale_even: Vec<f32> = g_even.weight.iter().map(|&k| (k / ev_angles_orig.len() as f64) as f32).collect();
    let scale_odd: Vec<f32> = g_odd.weight.iter().map(|&k| (k / od_angles_orig.len() as f64) as f32).collect();

    let n_fft = (2 * full_w).next_power_of_two();
    let fft1 = Fft::new(n_fft);
    let ramp = super::recon::ramp(n_fft, filter);
    let hw = (full_w - 1) as f64 / 2.0;
    let hh = (full_h - 1) as f64 / 2.0;
    let hz = (roi.nz - 1) as f64 / 2.0;
    let row_dz: Vec<f64> = (0..roi.ny)
        .map(|iy| {
            let y_full = roi.y0 + iy;
            if y_slope != 0.0 {
                (y_slope * (y_full as f64 - hh)).round()
            } else {
                0.0
            }
        })
        .collect();

    let vox = roi.nx * roi.ny * roi.nz;
    let mut vol_full = Buf::zeros(vox);
    let mut vol_even = Buf::zeros(vox);
    let mut vol_odd = Buf::zeros(vox);
    let plane_roi = roi.nx * roi.ny;

    for v in 0..nv {
        super::check_cancel()?;
        let plane = get_plane(v)?;
        if plane.len() != full_w * full_h {
            bail!("对齐视图尺寸不符: 期望 {}x{}, 实际 {}", full_w, full_h, plane.len());
        }
        // Subtract full-plane mean per view (identical to `recon::reconstruct::view_means`)
        // so exposure/thickness DC drift never biases the WBP ramp zero-bin.
        let plane_mean = (plane.iter().map(|&x| x as f64).sum::<f64>() / (full_w * full_h) as f64) as f32;
        // Full-width 1D ramp filter on ONLY the ROI Y rows (exact zero-truncation).
        let mut filt = vec![0.0f32; roi.ny * full_w];
        filt.par_chunks_mut(full_w).enumerate().for_each(|(iy, dst)| {
            let src = &plane[(roi.y0 + iy) * full_w..(roi.y0 + iy + 1) * full_w];
            let mut re = vec![0.0f32; n_fft];
            let mut im = vec![0.0f32; n_fft];
            for x in 0..full_w {
                re[x] = src[x] - plane_mean;
            }
            fft1.run(&mut re, &mut im);
            for k in 0..n_fft {
                let g = ramp[k.min(n_fft - k)];
                re[k] *= g;
                im[k] *= -g;
            }
            fft1.run(&mut re, &mut im);
            let inv_n = 1.0f32 / n_fft as f32;
            for x in 0..full_w {
                dst[x] = re[x] * inv_n;
            }
        });
        drop(plane);

        let [cos_t, sin_t] = g_full.trig[v];
        let sf = scale_full[v];
        let (sh, half_buf) = if is_even[v] {
            (scale_even[half_idx[v]], &mut vol_even)
        } else {
            (scale_odd[half_idx[v]], &mut vol_odd)
        };
        let x0_base = cos_t * (roi.x0 as f64 - hw) + hw;

        vol_full
            .par_chunks_mut(plane_roi)
            .zip(half_buf.par_chunks_mut(plane_roi))
            .enumerate()
            .for_each(|(z, (f_sl, h_sl))| {
                let z_base = z as f64 - hz + z_offset;
                for iy in 0..roi.ny {
                    let depth = z_base + row_dz[iy];
                    let d0 = x0_base + sin_t * depth;
                    let f_row = &filt[iy * full_w..(iy + 1) * full_w];
                    let dst_off = iy * roi.nx;
                    let df = &mut f_sl[dst_off..dst_off + roi.nx];
                    let dh = &mut h_sl[dst_off..dst_off + roi.nx];
                    for ix in 0..roi.nx {
                        let val = lerp_row(f_row, d0 + cos_t * ix as f64);
                        df[ix] += sf * val;
                        dh[ix] += sh * val;
                    }
                }
            });
        progress(v + 1, nv);
    }

    vol_full.trim();
    vol_even.trim();
    vol_odd.trim();
    Ok((vol_full, vol_even, vol_odd))
}

/// Streams a raw tilt-series image one view at a time (`bin = 1` or higher) to reconstruct an
/// exact native-resolution ROI `(full, even, odd)` WBP triplet without ever holding the full
/// aligned stack in RAM.
pub fn wbp_roi_streaming(
    img: &std::sync::Arc<crate::image::OpenImage>,
    a: &super::Alignment,
    bin: usize,
    ctf: Option<super::output::FlipWith<'_>>,
    roi: RoiBox,
    z_offset: f64,
    y_slope: f64,
    filter: super::recon::Filter,
    progress: &(dyn Fn(usize, usize) + Sync),
) -> Result<(Buf, Buf, Buf)> {
    super::output::validate(img, a, bin)?;
    let info = img.info();
    let (w, h) = (info.width / bin, info.height / bin);
    let kept: Vec<&super::View> = a.views.iter().filter(|v| !v.excluded).collect();
    let angles: Vec<f64> = kept.iter().map(|v| v.refined()).collect();

    wbp_roi_from_planes(
        w,
        h,
        &angles,
        roi,
        z_offset,
        y_slope,
        filter,
        &mut |k| {
            let v = kept[k];
            let r = super::geometry::rotation(a.axis + v.rotation);
            let (page, s) = info.locate(0, v.file_index, 0);
            let pp = img.page(page)?;
            let pp = &pp[s.min(pp.len() - 1)];
            let src: Vec<f32> = (0..pp.w * pp.h).map(|i| pp.data.get_f64(i) as f32).collect();
            let mean = (src.iter().map(|&x| x as f64).sum::<f64>() / src.len() as f64) as f32;
            let fill = |x: f64, y: f64| {
                if x < 0.0 || y < 0.0 || x > (pp.w - 1) as f64 || y > (pp.h - 1) as f64 {
                    mean
                } else {
                    super::track::sample(&src, pp.w, pp.h, x, y)
                }
            };
            let mut plane = vec![0.0f32; w * h];
            let x_c = (info.width - 1) as f64 / 2.0;
            let y_c = (info.height - 1) as f64 / 2.0;
            let x_pad = (info.width - w * bin) as f64 / 2.0;
            let y_pad = (info.height - h * bin) as f64 / 2.0;
            plane.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
                for (x, o) in row.iter_mut().enumerate() {
                    let mut sum = 0.0f32;
                    for dy in 0..bin {
                        let vv = (y * bin + dy) as f64 + y_pad - y_c;
                        for dx in 0..bin {
                            let u = (x * bin + dx) as f64 + x_pad - x_c;
                            let sx = v.mag * (r[0][0] * u + r[0][1] * vv) + v.shift[0] + x_c;
                            let sy = v.mag * (r[1][0] * u + r[1][1] * vv) + v.shift[1] + y_c;
                            sum += fill(sx, sy);
                        }
                    }
                    *o = sum / (bin * bin) as f32;
                }
            });
            if let Some((fits, optics, pixel_a)) = ctf {
                if let Some(f) = fits.tilts.iter().find(|f| f.z == v.file_index) {
                    let psi = 90.0 - (a.axis + v.rotation);
                    super::ctf::flip(&mut plane, w, h, &super::ctf::Flip {
                        optics: crate::ctf::Optics::of(optics.kv, optics.cs_mm, optics.amplitude),
                        df1: f.df1,
                        df2: f.df2,
                        angle: (f.angle - psi).to_radians(),
                        theta: v.refined(),
                        gradient: fits.gradient,
                        pixel_a: pixel_a * bin as f64,
                        offset: 0.0,
                    });
                }
            }
            Ok(plane)
        },
        progress,
    )
}

/// Streams a single tilt-series stack one view at a time to reconstruct ONE native-resolution
/// ROI volume with exact per-slab 3D-CTF phase-flipping (`slab_defocus_a`, typically 150 Å),
/// full-width 1D ramp filtering (zero horizontal truncation), and exact `z_offset` + `y_slope`
/// specimen flattening. Designed for both full and independent movie-frame `even`/`odd` stacks
/// up to full 4096×4096 native camera `bin1` with < 3 GB RAM overhead.
#[allow(clippy::too_many_arguments)]
pub fn wbp_roi_streaming_single_ctf3d(
    img: &std::sync::Arc<crate::image::OpenImage>,
    a: &super::Alignment,
    bin: usize,
    ctf: Option<super::output::FlipWith<'_>>,
    ctf_3d: bool,
    slab_defocus_a: f64,
    roi: RoiBox,
    z_offset: f64,
    y_slope: f64,
    filter: super::recon::Filter,
    progress: &(dyn Fn(usize, usize) + Sync),
) -> Result<Buf> {
    super::output::validate(img, a, bin)?;
    let info = img.info();
    let (w, h) = (info.width / bin, info.height / bin);
    if roi.nx == 0 || roi.ny == 0 || roi.nz == 0 || roi.x0 + roi.nx > w || roi.y0 + roi.ny > h {
        bail!("ROI 范围超出图像尺寸 ({w}x{h})");
    }
    let kept: Vec<&super::View> = a.views.iter().filter(|v| !v.excluded).collect();
    let nv = kept.len();
    if nv < 3 {
        bail!("ROI WBP 需要至少 3 个可用倾角");
    }
    let angles: Vec<f64> = kept.iter().map(|v| v.refined()).collect();
    let g_full = super::recon::Geometry::new(w, roi.nz, &angles, z_offset)?;
    let scale_full: Vec<f32> = g_full.weight.iter().map(|&k| (k / nv as f64) as f32).collect();

    let n_fft = (2 * w).next_power_of_two();
    let fft1 = Fft::new(n_fft);
    let ramp = super::recon::ramp(n_fft, filter);
    let hw = (w - 1) as f64 / 2.0;
    let hh = (h - 1) as f64 / 2.0;
    let hz = (roi.nz - 1) as f64 / 2.0;
    let row_dz: Vec<f64> = (0..roi.ny)
        .map(|iy| {
            let y_full = roi.y0 + iy;
            if y_slope != 0.0 {
                (y_slope * (y_full as f64 - hh)).round()
            } else {
                0.0
            }
        })
        .collect();

    // Compute exact global depth range covered by all ROI voxels and partition into 3D-CTF slabs.
    let min_dz = row_dz.iter().copied().fold(f64::INFINITY, f64::min);
    let max_dz = row_dz.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let d_min = -hz + z_offset + min_dz;
    let d_max = hz + z_offset + max_dz;

    let slab_bounds: Vec<(f64, f64)> = if let Some((_, _, pixel_a)) = ctf.filter(|_| ctf_3d) {
        let px_out = pixel_a * bin as f64;
        let steep = angles.iter().map(|t| t.to_radians().cos()).fold(1.0, f64::min);
        let slab_px = (slab_defocus_a.max(50.0) * steep / px_out).floor().max(4.0);
        let mut bs = Vec::new();
        let mut lo = d_min - 1e-6;
        while lo <= d_max + 1e-6 {
            let hi = (lo + slab_px).min(d_max + 1e-3);
            bs.push((lo, hi));
            lo += slab_px;
        }
        bs
    } else {
        vec![(d_min - 1.0, d_max + 1.0)]
    };

    // Precompute exact (z -> Vec<iy>) active map per slab so every (z, iy) is back-projected ONCE.
    struct SlabPlan {
        d_mid: f64,
        active_iys: Vec<usize>,
        iy_to_slot: Vec<usize>,
        z_rows: Vec<(usize, Vec<usize>)>,
    }
    let slab_plans: Vec<SlabPlan> = slab_bounds
        .iter()
        .enumerate()
        .filter_map(|(si, &(d_lo, d_hi))| {
            let is_last = si + 1 == slab_bounds.len();
            let mut iy_used = vec![false; roi.ny];
            let mut z_rows = Vec::new();
            for z in 0..roi.nz {
                let z_base = z as f64 - hz + z_offset;
                let mut iys = Vec::new();
                for iy in 0..roi.ny {
                    let depth = z_base + row_dz[iy];
                    if depth >= d_lo && (depth < d_hi || (is_last && depth <= d_hi)) {
                        iy_used[iy] = true;
                        iys.push(iy);
                    }
                }
                if !iys.is_empty() {
                    z_rows.push((z, iys));
                }
            }
            if z_rows.is_empty() {
                return None;
            }
            let mut active_iys = Vec::new();
            let mut iy_to_slot = vec![usize::MAX; roi.ny];
            for (iy, &u) in iy_used.iter().enumerate() {
                if u {
                    iy_to_slot[iy] = active_iys.len();
                    active_iys.push(iy);
                }
            }
            Some(SlabPlan { d_mid: 0.5 * (d_lo + d_hi), active_iys, iy_to_slot, z_rows })
        })
        .collect();

    // Crop Y-strip with generous ±64 px CTF delocalization margin (X stays full width `w`).
    let y_margin = 64usize;
    let y_s0 = roi.y0.saturating_sub(y_margin);
    let y_s1 = (roi.y0 + roi.ny + y_margin).min(h);
    let h_strip = y_s1 - y_s0;
    let roi_y_in_strip = roi.y0 - y_s0;

    let mut vol = Buf::zeros(roi.nx * roi.ny * roi.nz);
    let plane_roi = roi.nx * roi.ny;
    let x_c = (info.width - 1) as f64 / 2.0;
    let y_c = (info.height - 1) as f64 / 2.0;
    let x_pad = (info.width - w * bin) as f64 / 2.0;
    let y_pad = (info.height - h * bin) as f64 / 2.0;

    for (k, &v) in kept.iter().enumerate() {
        super::check_cancel()?;
        let r = super::geometry::rotation(a.axis + v.rotation);
        let (page, s) = info.locate(0, v.file_index, 0);
        let pp = img.page(page)?;
        let pp = &pp[s.min(pp.len() - 1)];
        let src: Vec<f32> = (0..pp.w * pp.h).map(|i| pp.data.get_f64(i) as f32).collect();
        let mean = (src.iter().map(|&x| x as f64).sum::<f64>() / src.len() as f64) as f32;
        let fill = |x: f64, y: f64| {
            if x < 0.0 || y < 0.0 || x > (pp.w - 1) as f64 || y > (pp.h - 1) as f64 {
                mean
            } else {
                super::track::sample(&src, pp.w, pp.h, x, y)
            }
        };
        // Resample ONLY the Y-strip [y_s0..y_s1] × [0..w] (exact full-frame coordinates & mean)!
        let mut base_strip = vec![0.0f32; w * h_strip];
        base_strip.par_chunks_mut(w).enumerate().for_each(|(sy_loc, row)| {
            let y = y_s0 + sy_loc;
            for (x, o) in row.iter_mut().enumerate() {
                let mut sum = 0.0f32;
                for dy in 0..bin {
                    let vv = (y * bin + dy) as f64 + y_pad - y_c;
                    for dx in 0..bin {
                        let u = (x * bin + dx) as f64 + x_pad - x_c;
                        let sx = v.mag * (r[0][0] * u + r[0][1] * vv) + v.shift[0] + x_c;
                        let sy = v.mag * (r[1][0] * u + r[1][1] * vv) + v.shift[1] + y_c;
                        sum += fill(sx, sy);
                    }
                }
                *o = sum / (bin * bin) as f32 - mean;
            }
        });
        drop(src);

        let [cos_t, sin_t] = g_full.trig[k];
        let sf = scale_full[k];
        let x0_base = cos_t * (roi.x0 as f64 - hw) + hw;

        for sp in &slab_plans {
            // Slice ONLY the active Y sub-band of this slab (+ 32 px CTF delocalization margin)
            // so tilted-lamella slabs run 2-4x smaller 2D FFTs with identical phase-flip physics.
            let iy_min = *sp.active_iys.first().unwrap();
            let iy_max = *sp.active_iys.last().unwrap();
            let sub_y0 = (roi_y_in_strip + iy_min).saturating_sub(32);
            let sub_y1 = (roi_y_in_strip + iy_max + 1 + 32).min(h_strip);
            let sub_h = sub_y1 - sub_y0;
            let mut strip = base_strip[sub_y0 * w..sub_y1 * w].to_vec();
            if let Some((fits, optics, pixel_a)) = ctf {
                if let Some(f) = fits.tilts.iter().find(|f| f.z == v.file_index) {
                    let psi = 90.0 - (a.axis + v.rotation);
                    let px = pixel_a * bin as f64;
                    let offset = if ctf_3d {
                        super::ctf::depth_defocus(sp.d_mid, v.refined(), fits.gradient, px)
                    } else {
                        0.0
                    };
                    super::ctf::flip(&mut strip, w, sub_h, &super::ctf::Flip {
                        optics: crate::ctf::Optics::of(optics.kv, optics.cs_mm, optics.amplitude),
                        df1: f.df1,
                        df2: f.df2,
                        angle: (f.angle - psi).to_radians(),
                        theta: v.refined(),
                        gradient: fits.gradient,
                        pixel_a: px,
                        offset,
                    });
                }
            }
            // Full-width 1D ramp filter on ONLY the active ROI rows in this slab.
            let mut filt = vec![0.0f32; sp.active_iys.len() * w];
            filt.par_chunks_mut(w).enumerate().for_each(|(slot, dst)| {
                let iy = sp.active_iys[slot];
                let local_y = roi_y_in_strip + iy - sub_y0;
                let src_row = &strip[local_y * w..(local_y + 1) * w];
                let mut re = vec![0.0f32; n_fft];
                let mut im = vec![0.0f32; n_fft];
                re[..w].copy_from_slice(src_row);
                fft1.run(&mut re, &mut im);
                for kk in 0..n_fft {
                    let g = ramp[kk.min(n_fft - kk)];
                    re[kk] *= g;
                    im[kk] *= -g;
                }
                fft1.run(&mut re, &mut im);
                let inv_n = 1.0f32 / n_fft as f32;
                for x in 0..w {
                    dst[x] = re[x] * inv_n;
                }
            });
            drop(strip);

            // Back-project ONLY the (z, iy) voxels assigned to this slab (disjoint Z slices -> lock-free!).
            let vol_ptr = vol.as_mut_ptr() as usize;
            sp.z_rows.par_iter().for_each(|(z, iys)| {
                let z_base = *z as f64 - hz + z_offset;
                let sl_base = *z * plane_roi;
                // SAFETY: Every `z` in `sp.z_rows` is unique, so each rayon worker writes disjoint Z-planes.
                let f_sl = unsafe { std::slice::from_raw_parts_mut((vol_ptr as *mut f32).add(sl_base), plane_roi) };
                for &iy in iys {
                    let slot = sp.iy_to_slot[iy];
                    let depth = z_base + row_dz[iy];
                    let d0 = x0_base + sin_t * depth;
                    let f_row = &filt[slot * w..(slot + 1) * w];
                    let dst_off = iy * roi.nx;
                    let df = &mut f_sl[dst_off..dst_off + roi.nx];
                    for ix in 0..roi.nx {
                        df[ix] += sf * lerp_row(f_row, d0 + cos_t * ix as f64);
                    }
                }
            });
        }
        progress(k + 1, nv);
    }

    vol.trim();
    Ok(vol)
}

/// Refines an initial 3×4 centered ROI affine (`init_m`, e.g. 4×-scaled from `bin4` registration)
/// directly at native `bin1` resolution via 2-pass 3D Hann-windowed patch cross-correlation,
/// IRLS Huber affine estimation, and regularized 2D Thin-Plate Spline (TPS) local warping.
pub fn refine_registration_from_init(
    vol_a: &[f32],
    dims_a: [usize; 3],
    vol_b: &[f32],
    dims_b: [usize; 3],
    init_m: [[f64; 4]; 3],
    patch_xy: usize,
    patch_z: usize,
    max_dxy: isize,
    max_dpz: isize,
    inlier_cut: f64,
) -> Result<DualRegistration> {
    let [wa, ha, da] = dims_a;
    let [wb, hb, db] = dims_b;
    if vol_a.len() != wa * ha * da || vol_b.len() != wb * hb * db {
        bail!("精细配准体数据尺寸不符");
    }
    let pw = patch_xy.next_power_of_two().min(wa.min(ha));
    let pz = patch_z.next_power_of_two().min(da);
    let (cxa, cya, cza) = ((wa - 1) as f64 / 2.0, (ha - 1) as f64 / 2.0, (da - 1) as f64 / 2.0);
    let (cxb, cyb, czb) = ((wb - 1) as f64 / 2.0, (hb - 1) as f64 / 2.0, (db - 1) as f64 / 2.0);

    // Locate the real specimen Z-slab via central slice variance so patches sit squarely on biological signal.
    let stride_xy = (wa.max(ha) / 128).max(1);
    let z_vars: Vec<f64> = (0..da)
        .into_par_iter()
        .map(|z| {
            let (mut s, mut s2, mut c) = (0.0f64, 0.0f64, 0usize);
            let mut y = ha / 6;
            while y < ha - ha / 6 {
                let row = (z * ha + y) * wa;
                let mut x = wa / 6;
                while x < wa - wa / 6 {
                    let v = vol_a[row + x] as f64;
                    s += v;
                    s2 += v * v;
                    c += 1;
                    x += stride_xy;
                }
                y += stride_xy;
            }
            if c == 0 { 0.0 } else { let m = s / c as f64; (s2 / c as f64 - m * m).max(0.0) }
        })
        .collect();
    let (z_peak, v_peak) = z_vars
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, &v)| (i, v))
        .unwrap_or((da / 2, 0.0));
    let margin_z = (pz / 2 + 2).min(da / 2);
    let z_min_valid = margin_z.min(da.saturating_sub(1));
    let z_max_valid = da.saturating_sub(margin_z + 1).max(z_min_valid);
    let thresh = 0.25 * v_peak;
    let z_lo = z_vars.iter().position(|&v| v >= thresh).unwrap_or(z_peak).clamp(z_min_valid, z_max_valid);
    let z_hi = z_vars.iter().rposition(|&v| v >= thresh).unwrap_or(z_peak).clamp(z_lo, z_max_valid);
    let z_positions: Vec<usize> = if z_hi >= z_lo + pz / 2 {
        vec![z_lo + (z_hi - z_lo) / 3, z_hi - (z_hi - z_lo) / 3]
    } else {
        vec![z_peak.clamp(z_min_valid, z_max_valid)]
    };

    let margin_x = pw / 2 + 8;
    let margin_y = pw / 2 + 8;
    let gx_n = ((wa.saturating_sub(2 * margin_x)) / (pw * 2)).clamp(3, 8);
    let gy_n = ((ha.saturating_sub(2 * margin_y)) / (pw * 2)).clamp(3, 6);
    let mut centers = Vec::with_capacity(z_positions.len() * gx_n * gy_n);
    for &cz in &z_positions {
        for gy in 0..gy_n {
            let cy = margin_y + ((ha.saturating_sub(2 * margin_y)) * (2 * gy + 1)) / (2 * gy_n);
            for gx in 0..gx_n {
                let cx = margin_x + ((wa.saturating_sub(2 * margin_x)) * (2 * gx + 1)) / (2 * gx_n);
                centers.push([cx, cy, cz]);
            }
        }
    }

    let win_xy = crate::fft::hann(pw);
    let win_z = crate::fft::hann(pz);
    let n3 = pw * pw * pz;
    let mut cur_m = init_m;
    let mut last_obs: Vec<([f64; 3], [f64; 3], f64)> = Vec::new();
    let mut inliers = 0usize;
    let mut rms = 0.0f64;
    let mut mean_ncc = 0.0f64;

    for pass in 0..3 {
        let search_xy = if pass == 0 { max_dxy } else if pass == 1 { (max_dxy / 2).max(6) } else { 4 };
        let search_z = if pass == 0 { max_dpz } else if pass == 1 { (max_dpz / 2).max(4) } else { 3 };
        let m_ref = cur_m;
        let patch_obs: Vec<([f64; 3], [f64; 3], f64)> = centers
            .par_iter()
            .filter_map(|&[cx, cy, cz]| {
                let x0 = cx.saturating_sub(pw / 2).min(wa - pw);
                let y0 = cy.saturating_sub(pw / 2).min(ha - pw);
                let z0 = cz.saturating_sub(pz / 2).min(da - pz);
                let mut a_buf = vec![0.0f32; n3];
                let mut b_buf = vec![0.0f32; n3];
                let mut valid = 0usize;
                for kz in 0..pz {
                    let za = (z0 + kz) as f64 - cza;
                    for ky in 0..pw {
                        let ya = (y0 + ky) as f64 - cya;
                        for kx in 0..pw {
                            let xa = (x0 + kx) as f64 - cxa;
                            let idx = (kz * pw + ky) * pw + kx;
                            a_buf[idx] = vol_a[((z0 + kz) * ha + (y0 + ky)) * wa + (x0 + kx)];
                            let xb = m_ref[0][0] * xa + m_ref[0][1] * ya + m_ref[0][2] * za + m_ref[0][3] + cxb;
                            let yb = m_ref[1][0] * xa + m_ref[1][1] * ya + m_ref[1][2] * za + m_ref[1][3] + cyb;
                            let zb = m_ref[2][0] * xa + m_ref[2][1] * ya + m_ref[2][2] * za + m_ref[2][3] + czb;
                            if let Some(vb) = sample_trilinear(vol_b, dims_b, xb, yb, zb) {
                                b_buf[idx] = vb;
                                valid += 1;
                            }
                        }
                    }
                }
                if valid < (n3 * 7) / 10 {
                    return None;
                }
                let norm_win = |buf: &mut [f32]| -> bool {
                    // Subtract the Hann-weighted mean so local intensity offsets (e.g. thick membranes
                    // or bright vesicles inside a patch) do NOT create a zero-lag window bias!
                    let (mut sw, mut sx) = (0.0f64, 0.0f64);
                    for kz in 0..pz {
                        let wz = win_z[kz] as f64;
                        for ky in 0..pw {
                            let wzy = wz * win_xy[ky] as f64;
                            let off = (kz * pw + ky) * pw;
                            for kx in 0..pw {
                                let w = wzy * win_xy[kx] as f64;
                                sw += w;
                                sx += w * buf[off + kx] as f64;
                            }
                        }
                    }
                    let mw = sx / sw.max(1e-12);
                    let mut v = 0.0f64;
                    for kz in 0..pz {
                        let wz = win_z[kz] as f64;
                        for ky in 0..pw {
                            let wzy = wz * win_xy[ky] as f64;
                            let off = (kz * pw + ky) * pw;
                            for kx in 0..pw {
                                let d = (buf[off + kx] as f64 - mw) * (wzy * win_xy[kx] as f64);
                                v += d * d;
                            }
                        }
                    }
                    if v < 1e-10 { return false; }
                    let inv = 1.0 / (v / n3 as f64).sqrt();
                    for kz in 0..pz {
                        let wz = win_z[kz];
                        for ky in 0..pw {
                            let wy = win_xy[ky] * wz;
                            let off = (kz * pw + ky) * pw;
                            for kx in 0..pw {
                                buf[off + kx] = ((buf[off + kx] as f64 - mw) * inv) as f32 * (wy * win_xy[kx]);
                            }
                        }
                    }
                    true
                };
                if !norm_win(&mut a_buf) || !norm_win(&mut b_buf) {
                    return None;
                }
                let (fx, fy, fz) = (Fft::new(pw), Fft::new(pw), Fft::new(pz));
                let mut ai = vec![0.0f32; n3];
                let mut bi = vec![0.0f32; n3];
                fft3_rect(&fx, &fy, &fz, pw, pw, pz, &mut a_buf, &mut ai, false);
                fft3_rect(&fx, &fy, &fz, pw, pw, pz, &mut b_buf, &mut bi, false);
                let mut cr = vec![0.0f32; n3];
                let mut ci = vec![0.0f32; n3];
                for i in 0..n3 {
                    cr[i] = a_buf[i] * b_buf[i] + ai[i] * bi[i];
                    ci[i] = a_buf[i] * bi[i] - ai[i] * b_buf[i];
                }
                fft3_rect(&fx, &fy, &fz, pw, pw, pz, &mut cr, &mut ci, true);
                let ea: f64 = a_buf.iter().zip(&ai).map(|(&r, &i)| (r as f64).powi(2) + (i as f64).powi(2)).sum::<f64>() / n3 as f64;
                let eb: f64 = b_buf.iter().zip(&bi).map(|(&r, &i)| (r as f64).powi(2) + (i as f64).powi(2)).sum::<f64>() / n3 as f64;
                let norm = (ea * eb).sqrt().max(1e-12);
                let at = |dx: isize, dy: isize, dz: isize| {
                    let ix = dx.rem_euclid(pw as isize) as usize;
                    let iy = dy.rem_euclid(pw as isize) as usize;
                    let iz = dz.rem_euclid(pz as isize) as usize;
                    cr[(iz * pw + iy) * pw + ix] as f64 / norm
                };
                let (mut bv, mut bdx, mut bdy, mut bdz) = (f64::NEG_INFINITY, 0isize, 0isize, 0isize);
                for dz in -search_z..=search_z {
                    for dy in -search_xy..=search_xy {
                        for dx in -search_xy..=search_xy {
                            let v = at(dx, dy, dz);
                            if v > bv { bv = v; bdx = dx; bdy = dy; bdz = dz; }
                        }
                    }
                }
                if bv < 0.12 {
                    return None;
                }
                let ddx = bdx as f64 + parabolic_offset(at(bdx - 1, bdy, bdz), bv, at(bdx + 1, bdy, bdz));
                let ddy = bdy as f64 + parabolic_offset(at(bdx, bdy - 1, bdz), bv, at(bdx, bdy + 1, bdz));
                let ddz = bdz as f64 + parabolic_offset(at(bdx, bdy, bdz - 1), bv, at(bdx, bdy, bdz + 1));
                let pa = [
                    x0 as f64 + (pw as f64 - 1.0) / 2.0 - cxa,
                    y0 as f64 + (pw as f64 - 1.0) / 2.0 - cya,
                    z0 as f64 + (pz as f64 - 1.0) / 2.0 - cza,
                ];
                let ps = [pa[0] + ddx, pa[1] + ddy, pa[2] + ddz];
                let pb_true = [
                    m_ref[0][0] * ps[0] + m_ref[0][1] * ps[1] + m_ref[0][2] * ps[2] + m_ref[0][3],
                    m_ref[1][0] * ps[0] + m_ref[1][1] * ps[1] + m_ref[1][2] * ps[2] + m_ref[1][3],
                    m_ref[2][0] * ps[0] + m_ref[2][1] * ps[1] + m_ref[2][2] * ps[2] + m_ref[2][3],
                ];
                Some((pa, pb_true, bv))
            })
            .collect();

        if patch_obs.len() < 6 {
            break;
        }
        let (z_min, z_max) = patch_obs
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), (pa, _, _)| (lo.min(pa[2]), hi.max(pa[2])));
        let single_z_slab = (z_max - z_min) < 16.0;
        let z_mean = patch_obs.iter().map(|(pa, _, _)| pa[2]).sum::<f64>() / patch_obs.len() as f64;
        let mut weights: Vec<f64> = patch_obs.iter().map(|o| o.2.max(0.05)).collect();
        let mut cand_m = m_ref;
        let mut ok = true;
        for _iter in 0..4 {
            if single_z_slab {
                let mut ata3 = [[0.0f64; 3]; 3];
                let mut atb3 = [[0.0f64; 3]; 3];
                for (k, (pa, pb_t, _)) in patch_obs.iter().enumerate() {
                    let w = weights[k];
                    let x = [pa[0], pa[1], 1.0];
                    for r in 0..3 {
                        for c in 0..3 { ata3[r][c] += w * x[r] * x[c]; }
                        for axis in 0..3 {
                            let target = pb_t[axis] - m_ref[axis][2] * pa[2];
                            atb3[axis][r] += w * x[r] * target;
                        }
                    }
                }
                ok = true;
                for axis in 0..3 {
                    if let Some(sol) = solve_3x3(ata3, atb3[axis]) {
                        cand_m[axis] = [sol[0], sol[1], m_ref[axis][2], sol[2]];
                    } else { ok = false; }
                }
            } else {
                let mut ata = [[0.0f64; 4]; 4];
                let mut atb = [[0.0f64; 4]; 3];
                for (k, (pa, pb_t, _)) in patch_obs.iter().enumerate() {
                    let w = weights[k];
                    let x = [pa[0], pa[1], pa[2] - z_mean, 1.0];
                    for r in 0..4 {
                        for c in 0..4 { ata[r][c] += w * x[r] * x[c]; }
                        for axis in 0..3 { atb[axis][r] += w * x[r] * pb_t[axis]; }
                    }
                }
                let ridge = 1e-4;
                for r in 0..4 {
                    ata[r][r] += ridge;
                    for axis in 0..3 {
                        let init_r = if r == 3 { m_ref[axis][3] + m_ref[axis][2] * z_mean } else { m_ref[axis][r] };
                        atb[axis][r] += ridge * init_r;
                    }
                }
                ok = true;
                for axis in 0..3 {
                    if let Some(sol) = solve_4x4(ata, atb[axis]) {
                        cand_m[axis] = [sol[0], sol[1], sol[2], sol[3] - sol[2] * z_mean];
                    } else { ok = false; }
                }
            }
            if !ok { break; }
            let res: Vec<f64> = patch_obs
                .iter()
                .map(|(pa, pb_t, _)| {
                    let pred = [
                        cand_m[0][0] * pa[0] + cand_m[0][1] * pa[1] + cand_m[0][2] * pa[2] + cand_m[0][3],
                        cand_m[1][0] * pa[0] + cand_m[1][1] * pa[1] + cand_m[1][2] * pa[2] + cand_m[1][3],
                        cand_m[2][0] * pa[0] + cand_m[2][1] * pa[1] + cand_m[2][2] * pa[2] + cand_m[2][3],
                    ];
                    ((pred[0] - pb_t[0]).powi(2) + (pred[1] - pb_t[1]).powi(2) + (pred[2] - pb_t[2]).powi(2)).sqrt()
                })
                .collect();
            let mut sorted = res.clone();
            sorted.sort_by(f64::total_cmp);
            let med = sorted[sorted.len() / 2].max(0.5);
            let cut = 2.0 * med;
            for (k, &r) in res.iter().enumerate() {
                let base_w = patch_obs[k].2.max(0.05);
                weights[k] = if r <= cut { base_w } else { base_w * (cut / r) };
            }
        }
        let det = cand_m[0][0] * (cand_m[1][1] * cand_m[2][2] - cand_m[1][2] * cand_m[2][1])
            - cand_m[0][1] * (cand_m[1][0] * cand_m[2][2] - cand_m[1][2] * cand_m[2][0])
            + cand_m[0][2] * (cand_m[1][0] * cand_m[2][1] - cand_m[1][1] * cand_m[2][0]);
        if ok && (0.75..=1.35).contains(&det) {
            cur_m = cand_m;
            last_obs = patch_obs;
        }
    }

    let mut local_warp: Option<LocalWarpTps> = None;
    let mut tps_pts: Vec<([f64; 2], [f64; 3])> = Vec::new();
    let mut sq_sum = 0.0f64;
    let mut ncc_sum = 0.0f64;
    // Average multi-Z patches at the same (xa, ya) before fitting 2D TPS so TPS matrix stays well-conditioned.
    let mut xy_buckets: Vec<([f64; 2], [f64; 3], f64)> = Vec::new();
    for (pa, pb_t, cc) in &last_obs {
        let pred = [
            cur_m[0][0] * pa[0] + cur_m[0][1] * pa[1] + cur_m[0][2] * pa[2] + cur_m[0][3],
            cur_m[1][0] * pa[0] + cur_m[1][1] * pa[1] + cur_m[1][2] * pa[2] + cur_m[1][3],
            cur_m[2][0] * pa[0] + cur_m[2][1] * pa[1] + cur_m[2][2] * pa[2] + cur_m[2][3],
        ];
        let resid = [pb_t[0] - pred[0], pb_t[1] - pred[1], pb_t[2] - pred[2]];
        let r2 = resid[0] * resid[0] + resid[1] * resid[1] + resid[2] * resid[2];
        if r2.sqrt() <= inlier_cut {
            sq_sum += r2;
            ncc_sum += *cc;
            inliers += 1;
            if let Some(b) = xy_buckets.iter_mut().find(|b| (b.0[0] - pa[0]).abs() < 1.0 && (b.0[1] - pa[1]).abs() < 1.0) {
                let w = cc.max(0.05);
                b.1[0] += resid[0] * w;
                b.1[1] += resid[1] * w;
                b.1[2] += resid[2] * w;
                b.2 += w;
            } else {
                let w = cc.max(0.05);
                xy_buckets.push(([pa[0], pa[1]], [resid[0] * w, resid[1] * w, resid[2] * w], w));
            }
        }
    }
    if inliers > 0 {
        rms = (sq_sum / inliers as f64).sqrt();
        mean_ncc = ncc_sum / inliers as f64;
    }
    for (xy, rsum, wsum) in xy_buckets {
        tps_pts.push((xy, [rsum[0] / wsum, rsum[1] / wsum, rsum[2] / wsum]));
    }
    let mut rms_after_tps = rms;
    if tps_pts.len() >= 8 && rms > 0.15 {
        if let Some(tps) = LocalWarpTps::fit(&tps_pts) {
            let mut sq_tps = 0.0f64;
            let mut cnt_tps = 0usize;
            for (pa, pb_t, _) in &last_obs {
                let pred = [
                    cur_m[0][0] * pa[0] + cur_m[0][1] * pa[1] + cur_m[0][2] * pa[2] + cur_m[0][3],
                    cur_m[1][0] * pa[0] + cur_m[1][1] * pa[1] + cur_m[1][2] * pa[2] + cur_m[1][3],
                    cur_m[2][0] * pa[0] + cur_m[2][1] * pa[1] + cur_m[2][2] * pa[2] + cur_m[2][3],
                ];
                let resid = [pb_t[0] - pred[0], pb_t[1] - pred[1], pb_t[2] - pred[2]];
                if (resid[0] * resid[0] + resid[1] * resid[1] + resid[2] * resid[2]).sqrt() <= inlier_cut {
                    let d = tps.eval(pa[0], pa[1]);
                    let e2 = (resid[0] - d[0]).powi(2) + (resid[1] - d[1]).powi(2) + (resid[2] - d[2]).powi(2);
                    sq_tps += e2;
                    cnt_tps += 1;
                }
            }
            if cnt_tps > 0 {
                rms_after_tps = (sq_tps / cnt_tps as f64).sqrt();
            }
            local_warp = Some(tps);
        }
    }

    let azimuth_deg = cur_m[0][1].atan2(cur_m[0][0]).to_degrees();
    let scale_xy = 0.5 * (cur_m[0][0].hypot(cur_m[0][1]) + cur_m[1][0].hypot(cur_m[1][1]));
    eprintln!(
        "dual_axis refine_bin1: azimuth={azimuth_deg:+.3}° shift=({:+.2},{:+.2},{:+.2}) scale_xy={scale_xy:.5} inliers={inliers}/{} rms_affine={rms:.3}px rms_tps={rms_after_tps:.3}px tps_pts={} ncc={mean_ncc:.3}",
        cur_m[0][3], cur_m[1][3], cur_m[2][3], last_obs.len(), tps_pts.len()
    );
    Ok(DualRegistration {
        affine_a_to_b: cur_m,
        azimuth_deg,
        shift_xyz: [cur_m[0][3], cur_m[1][3], cur_m[2][3]],
        scale_xy,
        ncc: mean_ncc,
        inliers,
        rms_voxels: rms_after_tps,
        local_warp,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_axis_suffix_recognizes_standard_dual_axis_names() {
        assert_eq!(split_axis_suffix("B134-12L-BX034-F2-150nm-15kx-3a"), Some(("B134-12L-BX034-F2-150nm-15kx-3".into(), 'a')));
        assert_eq!(split_axis_suffix("B134-12L-BX034-F2-150nm-15kx-3b"), Some(("B134-12L-BX034-F2-150nm-15kx-3".into(), 'b')));
        assert_eq!(split_axis_suffix("BBa"), Some(("BB".into(), 'a')));
        assert_eq!(split_axis_suffix("BBb"), Some(("BB".into(), 'b')));
        assert_eq!(split_axis_suffix("cellA"), Some(("cell".into(), 'a')));
        assert_eq!(split_axis_suffix("cellB"), Some(("cell".into(), 'b')));
        assert_eq!(split_axis_suffix("tomo_01_a"), Some(("tomo_01".into(), 'a')));
        assert_eq!(split_axis_suffix("tomo_01-B"), Some(("tomo_01".into(), 'b')));
        assert_eq!(split_axis_suffix("TS01_axis1"), Some(("TS01".into(), 'a')));
        assert_eq!(split_axis_suffix("TS01_axis2"), Some(("TS01".into(), 'b')));
        // Must NOT split ordinary English words ending in a/b or half-maps
        assert_eq!(split_axis_suffix("lamella"), None);
        assert_eq!(split_axis_suffix("slab"), None);
        assert_eq!(split_axis_suffix("tomo_even"), None);
    }

    #[test]
    fn content_fingerprint_pairs_orthogonal_arbitrary_names_and_rejects_unrelated() {
        let dir = tempfile::tempdir().unwrap();
        let (w, h, nz) = (128usize, 128usize, 12usize);
        let mut a0 = vec![0.0f32; w * h];
        let mut c0 = vec![0.0f32; w * h];
        // Rich asymmetric biological-like pattern for A and completely different pattern for C
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 - 64.0;
                let fy = y as f32 - 64.0;
                let mut v = 0.0f32;
                for &(bx, by, sx, sy, amp) in &[
                    (-22.0f32, -14.0, 5.0, 2.0, 3.0),
                    (18.0, -25.0, 2.2, 8.0, -2.5),
                    (12.0, 20.0, 6.0, 3.0, 2.8),
                    (-15.0, 24.0, 3.0, 3.0, -3.2),
                    (3.0, -5.0, 9.0, 1.8, 2.2),
                ] {
                    let r2 = ((fx - bx) / sx).powi(2) + ((fy - by) / sy).powi(2);
                    v += amp * (-0.5 * r2).exp();
                }
                a0[y * w + x] = v;
                // Distinct unrelated pattern for C
                let mut vc = 0.0f32;
                for &(bx, by, r, amp) in &[(-30.0f32, 10.0, 4.0, 3.0), (26.0, 28.0, 5.0, -3.0)] {
                    let r2 = ((fx - bx).powi(2) + (fy - by).powi(2)) / (r * r);
                    vc += amp * (-0.5 * r2).exp();
                }
                c0[y * w + x] = vc;
            }
        }
        // Build B rotated by +90 deg and shifted by (+9, -7) px
        let mut b0 = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                // Inverse of (+90° CCW + shift): sample a0 at rotated coords
                let dx = x as f32 - 64.0 - 9.0;
                let dy = y as f32 - 64.0 + 7.0;
                let sx = (64.0 - dy).round() as isize;
                let sy = (64.0 + dx).round() as isize;
                if sx >= 0 && sx < w as isize && sy >= 0 && sy < h as isize {
                    b0[y * w + x] = a0[sy as usize * w + sx as usize];
                }
            }
        }
        let write_stack = |name: &str, slice: &[f32]| -> PathBuf {
            let p = dir.path().join(format!("{name}.mrc"));
            let mut vol = Vec::with_capacity(w * h * nz);
            for _ in 0..nz {
                vol.extend_from_slice(slice);
            }
            crate::tomo::output::write_mrc(p.to_str().unwrap(), &vol, [w, h, nz], 10.0, false).unwrap();
            let tlt: String = (0..nz).map(|i| format!("{:.1}\n", -55.0 + i as f64 * 10.0)).collect();
            std::fs::write(p.with_extension("rawtlt"), tlt).unwrap();
            p
        };
        let pa = write_stack("scan_first", &a0);
        let pb = write_stack("scan_second", &b0);
        let pc = write_stack("unrelated_cell", &c0);

        let pairs = detect_pairs_in_folder(&[
            ("scan_first".into(), pa.clone()),
            ("scan_second".into(), pb.clone()),
            ("unrelated_cell".into(), pc.clone()),
        ]);
        assert_eq!(pairs.len(), 1, "expected exactly 1 content-matched orthogonal pair: {pairs:?}");
        assert_eq!(pairs[0].axis_a, pa);
        assert_eq!(pairs[0].axis_b, pb);
        assert!(pairs[0].reason.as_deref().unwrap_or("").contains("0°图像内容"));
    }

    #[test]
    fn tutorial_data_bb_auto_scans_as_single_dual_axis_series() {
        let dir = Path::new("/Volumes/samsung/tutorialData");
        if !dir.join("BBa.st").is_file() || !dir.join("BBb.st").is_file() {
            return;
        }
        let h = crate::formats::mrc::read_tilt_header(&dir.join("BBa.st")).unwrap();
        assert_eq!(h.angles.len(), 64);
        assert!((h.axis.unwrap() - 102.5).abs() < 1e-3, "got axis {:?}", h.axis);
        let sess = crate::tomo::session::scan(dir.to_str().unwrap()).unwrap();
        assert_eq!(sess.series.len(), 1, "expected 1 dual-axis series, got {:?}", sess.series);
        let s = &sess.series[0];
        assert_eq!(s.name, "BB");
        assert!(s.stack.ends_with("BBa.st"));
        assert!(s.dual_stack.as_deref().unwrap_or("").ends_with("BBb.st"));
        println!("AUTO-SCAN BB OK: name={}, stack={}, dual={}, reason={:?}", s.name, s.stack, s.dual_stack.as_deref().unwrap_or(""), s.dual_reason);
    }

    #[test]
    fn register_and_combine_recover_orthogonal_rotation_shift_and_missing_wedge() {
        let dims = [64usize, 64, 32];
        let [w, h, d] = dims;
        let len = w * h * d;
        // Build an asymmetric 3D phantom with distinct blobs/filaments in X, Y, and Z
        let eval_gt = |x: f64, y: f64, z: f64| -> f32 {
            let mut v = 0.0f64;
            // Membrane sheet along Y (sharp in X-Z) + orthogonal rib along X (sharp in Y-Z)
            let blobs: [(f64, f64, f64, f64, f64, f64, f64); 5] = [
                (0.0, 4.0, 0.0, 14.0, 2.2, 2.2, 1.0),
                (-10.0, -8.0, 3.0, 2.5, 11.0, 2.5, 0.9),
                (11.0, -6.0, -4.0, 3.0, 3.0, 3.0, 1.2),
                (-6.0, 12.0, 2.0, 4.0, 3.0, 2.5, 0.8),
                (8.0, 9.0, -2.0, 2.5, 5.0, 3.0, -0.9),
            ];
            for (bx, by, bz, sx, sy, sz, amp) in blobs {
                let r2 = ((x - bx) / sx).powi(2) + ((y - by) / sy).powi(2) + ((z - bz) / sz).powi(2);
                v += amp * (-0.5 * r2).exp();
            }
            v as f32
        };
        let (cx, cy, cz) = ((w - 1) as f64 / 2.0, (h - 1) as f64 / 2.0, (d - 1) as f64 / 2.0);
        let mut gt = vec![0.0f32; len];
        let mut vol_b = vec![0.0f32; len];
        // True transform from A to B: rotate +92.0° + shift (+3.2, -2.1, +1.5)
        let phi = 92.0f64.to_radians();
        let (sn, cs) = phi.sin_cos();
        let (tx, ty, tz) = (3.2, -2.1, 1.5);
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let (xa, ya, za) = (x as f64 - cx, y as f64 - cy, z as f64 - cz);
                    gt[(z * h + y) * w + x] = eval_gt(xa, ya, za);
                    // Inverse map: given B coords (xb, yb, zb), find corresponding A coords
                    let dx = xa - tx;
                    let dy = ya - ty;
                    let dz = za - tz;
                    let ax = cs * dx - sn * dy;
                    let ay = sn * dx + cs * dy;
                    vol_b[(z * h + y) * w + x] = eval_gt(ax, ay, dz);
                }
            }
        }
        // Apply single-axis ±60° wedge to gt (Axis A) and to vol_b (Axis B in its own frame)
        let cut_single = |src: &[f32]| -> Vec<f32> {
            let mut re = src.to_vec();
            let mut im = vec![0.0f32; len];
            let (fx, fy, fz) = (Fft::new(w), Fft::new(h), Fft::new(d));
            fft3_rect(&fx, &fy, &fz, w, h, d, &mut re, &mut im, false);
            let f_of = |i: usize, n: usize| (if i <= n / 2 { i as f64 } else { i as f64 - n as f64 }) / n as f64;
            for z in 0..d {
                let kz = f_of(z, d);
                for y in 0..h {
                    for x in 0..w {
                        let kx = f_of(x, w);
                        let (mut a, mut b) = (kx, kz);
                        if a < 0.0 || (a == 0.0 && b < 0.0) { (a, b) = (-a, -b); }
                        let ang = if a == 0.0 && b == 0.0 { 0.0 } else { b.atan2(a).to_degrees() };
                        if ang.abs() > 60.0 {
                            let idx = (z * h + y) * w + x;
                            re[idx] = 0.0;
                            im[idx] = 0.0;
                        }
                    }
                }
            }
            fft3_rect(&fx, &fy, &fz, w, h, d, &mut re, &mut im, true);
            re
        };
        let vol_a = cut_single(&gt);
        let vol_b_w = cut_single(&vol_b);

        let reg = register_b_to_a(&vol_a, dims, &vol_b_w, dims, &|_, _, _| {}).unwrap();
        assert!((reg.azimuth_deg - 92.0).abs() < 1.5, "azimuth expected ~92°, got {}", reg.azimuth_deg);
        assert!((reg.shift_xyz[0] - tx).abs() < 1.0, "tx expected {tx}, got {}", reg.shift_xyz[0]);
        assert!((reg.shift_xyz[1] - ty).abs() < 1.0, "ty expected {ty}, got {}", reg.shift_xyz[1]);
        assert!((reg.shift_xyz[2] - tz).abs() < 1.0, "tz expected {tz}, got {}", reg.shift_xyz[2]);

        let (vb_reg, mask_b) = warp_b_to_a(&vol_a, dims, &vol_b_w, dims, &reg);
        let combined = combine_fourier_3d(&vol_a, &vb_reg, &mask_b, dims, [-60.0, 60.0], [-60.0, 60.0], reg.azimuth_deg);
        let corr = |u: &[f32], v: &[f32]| -> f64 {
            let (mut su, mut sv, mut su2, mut sv2, mut suv) = (0.0, 0.0, 0.0, 0.0, 0.0);
            let mut cnt = 0usize;
            for z in 4..d - 4 {
                for y in 8..h - 8 {
                    for x in 8..w - 8 {
                        let i = (z * h + y) * w + x;
                        let (a, b) = (u[i] as f64, v[i] as f64);
                        su += a; sv += b; su2 += a * a; sv2 += b * b; suv += a * b; cnt += 1;
                    }
                }
            }
            let n = cnt as f64;
            (suv - su * sv / n) / ((su2 - su * su / n) * (sv2 - sv * sv / n)).sqrt()
        };
        let c_single = corr(&vol_a, &gt);
        let c_dual = corr(&combined, &gt);
        assert!(c_dual > c_single + 0.03, "dual-axis merge must improve correlation over single-axis: dual={c_dual:.4} vs single={c_single:.4}");
    }

    #[test]
    fn bspline3_reproduces_integer_samples_and_preserves_high_freq_sine() {
        let dims = [32usize, 32, 16];
        let [w, h, d] = dims;
        let mut vol = vec![0.0f32; w * h * d];
        let f = 0.30f64;
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    vol[(z * h + y) * w + x] = (2.0 * std::f64::consts::PI * (f * x as f64 + 0.15 * y as f64)).sin() as f32;
                }
            }
        }
        let coeff = prefilter_bspline3_3d(&vol, dims);
        let mut max_int_err = 0.0f32;
        for z in 2..d - 2 {
            for y in 2..h - 2 {
                for x in 2..w - 2 {
                    let got = sample_bspline3(&coeff, dims, x as f64, y as f64, z as f64).unwrap();
                    max_int_err = max_int_err.max((got - vol[(z * h + y) * w + x]).abs());
                }
            }
        }
        assert!(max_int_err < 1e-4, "integer grid interpolation error too high: {max_int_err}");
        // At half-pixel shift along X for f=0.30, cubic B-spline should preserve > 93% amplitude.
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for x in 6..w - 6 {
            let exact = (2.0 * std::f64::consts::PI * (f * (x as f64 + 0.5) + 0.15 * 10.0)).sin();
            let got = sample_bspline3(&coeff, dims, x as f64 + 0.5, 10.0, 8.0).unwrap() as f64;
            num += got * exact;
            den += exact * exact;
        }
        let mtf = num / den;
        assert!(mtf > 0.92, "prefiltered cubic B-spline worst-case half-pixel MTF at f=0.30 should exceed 0.92 (vs Catmull-Rom 0.885), got {mtf:.4}");
    }

    #[test]
    fn merge_plan_preserves_common_line_and_directional_tilt_axis_dominance() {
        let dims = [64usize, 64, 32];
        let n = 64 * 64 * 32;
        let ones = vec![1.0f32; n];
        let affine = [[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let plan = DualMergePlan::build(&ones, &ones, &ones, dims, [-60.0, 60.0], [-60.0, 60.0], affine, 90.0, 1.0, 1.0, None);
        // Along Axis A's exact common line (kx=0, kz=0, ky=20/64 ≈ 0.3125), Axis A MUST dominate (> 90%)!
        let idx_ky = 20 * 64;
        assert!(
            plan.wt_a_tab[idx_ky] > 0.90 && plan.wt_a_tab[idx_ky] + plan.wt_b_tab[idx_ky] > 0.99,
            "Axis A common-line (kx=0,kz=0,ky=0.31) must keep A weight > 0.90: wa={}, wb={}",
            plan.wt_a_tab[idx_ky],
            plan.wt_b_tab[idx_ky]
        );
        // Along Axis B's exact common line (ky=0, kz=0, kx=20/64 ≈ 0.3125), Axis B MUST dominate (> 85%)!
        let idx_kx = 20;
        assert!(
            plan.wt_b_tab[idx_kx] > 0.85 && plan.wt_a_tab[idx_kx] + plan.wt_b_tab[idx_kx] > 0.99,
            "Axis B common-line (ky=0,kz=0,kx=0.31) must keep B weight > 0.85: wa={}, wb={}",
            plan.wt_a_tab[idx_kx],
            plan.wt_b_tab[idx_kx]
        );
        // Inside missing cone (kx=0, ky=0, kz=12/32=0.375), BOTH weights must be 0.
        let idx_cone = 12 * 64 * 64;
        assert!(
            plan.wt_a_tab[idx_cone] == 0.0 && plan.wt_b_tab[idx_cone] == 0.0,
            "Missing cone must stay strictly zero: wa={}, wb={}",
            plan.wt_a_tab[idx_cone],
            plan.wt_b_tab[idx_cone]
        );
    }

    #[test]
    fn merge_plan_v41_passes_linearity_nyquist_cutoff_noise_injection_and_gauge_invariance() {
        let dims = [64usize, 64, 32];
        let [w, h, d] = dims;
        let n = w * h * d;
        // T5: At φ = 45°, Axis A cube corner (kx=0.5, ky=0.5, kz=0) maps to kbx=0.707 > 0.5 -> wb MUST be 0!
        let phi45 = 45.0f64.to_radians();
        let (s45, c45) = phi45.sin_cos();
        let aff45 = [[c45, s45, 0.0, 0.0], [-s45, c45, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let ones = vec![1.0f32; n];
        let plan45 = DualMergePlan::build(&ones, &ones, &ones, dims, [-60.0, 60.0], [-60.0, 60.0], aff45, 45.0, 1.0, 1.0, None);
        let idx_corner = 32 * 64 + 32; // kx = 0.5, ky = 0.5, kz = 0
        assert!(
            plan45.wt_b_tab[idx_corner] == 0.0 && plan45.wt_a_tab[idx_corner] > 0.99,
            "At φ=45°, Axis A corner (0.5,0.5,0) lies outside Axis B Nyquist cube -> wb must be 0, got wa={} wb={}",
            plan45.wt_a_tab[idx_corner],
            plan45.wt_b_tab[idx_corner]
        );

        // Build deterministic synthetic signal + independent white/WBP noise halves to test T3 (noise tracking),
        // T4 (exact full == 0.5*(ev+od) linearity), and gauge invariance under arbitrary Axis B scaling!
        let mut sig = vec![0.0f32; n];
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let fx = x as f64 / w as f64;
                    let fy = y as f64 / h as f64;
                    let fz = z as f64 / d as f64;
                    sig[(z * h + y) * w + x] = ((2.0 * std::f64::consts::PI * (3.0 * fx + 2.0 * fy)).sin()
                        + 0.7 * (2.0 * std::f64::consts::PI * (7.0 * fx - 5.0 * fy + 2.0 * fz)).cos()) as f32;
                }
            }
        }
        let mut rng = 0x1234_5678_9ABC_DEF1u64;
        let mut next_g = || -> f32 {
            let mut u = || {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((rng >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
            };
            ((-2.0 * u().ln()).sqrt() * (2.0 * std::f64::consts::PI * u()).cos()) as f32
        };
        let mut ae = vec![0.0f32; n];
        let mut ao = vec![0.0f32; n];
        let mut be = vec![0.0f32; n];
        let mut bo = vec![0.0f32; n];
        let mut be_4x = vec![0.0f32; n];
        let mut bo_4x = vec![0.0f32; n];
        let g_b = 0.65f32; // arbitrary Axis B gain != 1.0 (tests gauge invariance!)
        for i in 0..n {
            let s = sig[i];
            ae[i] = s + 0.25 * next_g();
            ao[i] = s + 0.25 * next_g();
            let nb1 = 0.25 * next_g();
            let nb2 = 0.25 * next_g();
            be[i] = g_b * (s + nb1);
            bo[i] = g_b * (s + nb2);
            // 4x noise variance => 2x noise std on B!
            be_4x[i] = g_b * (s + 2.0 * nb1);
            bo_4x[i] = g_b * (s + 2.0 * nb2);
        }
        let af: Vec<f32> = (0..n).map(|i| 0.5 * (ae[i] + ao[i])).collect();
        let bf: Vec<f32> = (0..n).map(|i| 0.5 * (be[i] + bo[i])).collect();
        let bf_4x: Vec<f32> = (0..n).map(|i| 0.5 * (be_4x[i] + bo_4x[i])).collect();

        let aff90 = [[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let plan_eq = DualMergePlan::build(&af, &bf, &ones, dims, [-60.0, 60.0], [-60.0, 60.0], aff90, 90.0, 1.0, 1.0, Some((&ae, &ao, &be, &bo)));
        let plan_4x = DualMergePlan::build(&af, &bf_4x, &ones, dims, [-60.0, 60.0], [-60.0, 60.0], aff90, 90.0, 1.0, 1.0, Some((&ae, &ao, &be_4x, &bo_4x)));

        // T3: Injecting 4x noise variance into Axis B must increase dimensionless `nu_eff` by ~4x (3.0..5.0x)!
        let ratio = plan_4x.noise_var_ratio_b_over_a / plan_eq.noise_var_ratio_b_over_a;
        assert!(
            ratio > 3.2 && ratio < 4.8,
            "T3 failed: 4x noise variance on B should scale nu_eff by ~4x, got {ratio:.3} ({:.3} -> {:.3})",
            plan_eq.noise_var_ratio_b_over_a,
            plan_4x.noise_var_ratio_b_over_a
        );
        // Gauge invariance: with g_b = 0.65, calibrated s_B should recover ~1/0.65 = 1.538!
        let s_mid = plan_eq.scale_b_radial[3];
        assert!(
            (s_mid - 1.0 / g_b).abs() < 0.20,
            "Gauge invariance failed: expected s_B ≈ {:.3} for g_b={g_b}, got {s_mid:.3}",
            1.0 / g_b
        );

        // T4: Exact linearity — `plan.apply(full) == 0.5 * (plan.apply(even) + plan.apply(odd))` to < 1e-4!
        let out_f = plan_eq.apply(&af, &bf, &ones, dims);
        let out_e = plan_eq.apply(&ae, &be, &ones, dims);
        let out_o = plan_eq.apply(&ao, &bo, &ones, dims);
        let mut max_diff = 0.0f32;
        for i in 0..n {
            let avg = 0.5 * (out_e[i] + out_o[i]);
            max_diff = max_diff.max((out_f[i] - avg).abs());
        }
        assert!(max_diff < 1e-4, "T4 exact linearity failed: max |dual_full - 0.5*(ev+od)| = {max_diff}");
    }

    #[test]
    fn wbp_roi_streaming_matches_full_volume_with_y_slope() {
        let (w, h, nz) = (48usize, 40usize, 16usize);
        let angles: Vec<f64> = (-60..=60).step_by(10).map(|a| a as f64).collect();
        let z_offset = 1.5;
        let y_slope = 0.08;
        // Synthetic projections (smooth 2D pattern varying in x, y, view)
        let mut stack = vec![0.0f32; angles.len() * w * h];
        for (v, &ang) in angles.iter().enumerate() {
            let rad = ang.to_radians();
            for y in 0..h {
                for x in 0..w {
                    let xf = (x as f64 - 23.5) / 10.0;
                    let yf = (y as f64 - 19.5) / 10.0;
                    let val = (xf * rad.cos() + yf * 0.5).sin() + 0.4 * (2.0 * xf - yf).cos();
                    stack[(v * h + y) * w + x] = val as f32;
                }
            }
        }
        // Full-frame reference via `pipeline::volume` (with exact same `y_slope` and `z_offset`)
        let align = super::super::Alignment {
            width: w,
            height: h,
            bin: 1,
            axis: 0.0,
            patch: super::super::track::PatchConfig::default_for(w, h),
            residual: 0.0,
            quality: "ok".into(),
            views: vec![],
            tracks: super::super::track::Tracks {
                observations: vec![],
                edges: vec![],
                points: 0,
                cc: vec![],
                counts: vec![],
                ms: 0.0,
                cpu_pair_ms: 0.0,
                gpu_pair_ms: None,
                backend: String::new(),
            },
            ms: 0.0,
            tilt_offset: 0.0,
            deform: None,
        };
        let params = super::super::recon::Params {
            thickness: nz,
            method: super::super::recon::Method::Wbp,
            iterations: 1,
            lambda: 0.5,
            non_negative: false,
            z_offset,
            y_slope,
            filter: super::super::recon::Filter::Ramp,
            backend: "cpu".into(),
        };
        let how = super::super::pipeline::Build { alignment: &align, bin: 1, params: &params, ctf: None, ctf_3d: false };
        let full_ref = super::super::pipeline::volume(&how, stack.clone(), w, h, &angles).unwrap();

        let roi = RoiBox { x0: 8, y0: 6, nx: 28, ny: 24, nz };
        let (roi_full, roi_ev, roi_od) = wbp_roi_from_planes(
            w,
            h,
            &angles,
            roi,
            z_offset,
            y_slope,
            super::super::recon::Filter::Ramp,
            &mut |v| Ok(stack[v * w * h..(v + 1) * w * h].to_vec()),
            &|_, _| {},
        )
        .unwrap();

        let mut max_err = 0.0f32;
        for z in 0..roi.nz {
            for iy in 0..roi.ny {
                for ix in 0..roi.nx {
                    let got = roi_full[(z * roi.ny + iy) * roi.nx + ix];
                    let exp = full_ref[(z * h + (roi.y0 + iy)) * w + (roi.x0 + ix)];
                    max_err = max_err.max((got - exp).abs());
                }
            }
        }
        assert!(max_err < 1e-4, "wbp_roi_from_planes diverged from full pipeline::volume: max_err={max_err}");
        // Even and odd halves must both be non-trivial and correlated with full
        let ev_norm: f64 = roi_ev.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        let od_norm: f64 = roi_od.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        assert!(ev_norm > 1.0 && od_norm > 1.0, "even/odd halves must have signal");
    }

    #[test]
    fn refine_registration_from_init_recovers_subpixel_bin1_shift() {
        let dims = [128usize, 128, 48];
        let [w, h, d] = dims;
        let len = w * h * d;
        let eval_gt = |x: f64, y: f64, z: f64| -> f32 {
            let mut v = 0.0f64;
            for k in 0..18 {
                let fk = k as f64;
                let bx = -42.0 + (k % 6) as f64 * 16.5 + (fk * 1.7).sin() * 3.0;
                let by = -38.0 + (k / 6) as f64 * 36.0 + (fk * 2.3).cos() * 4.0;
                let bz = ((k % 3) as f64 - 1.0) * 6.0;
                let r2 = ((x - bx) / 3.2).powi(2) + ((y - by) / 3.2).powi(2) + ((z - bz) / 2.8).powi(2);
                v += (if k % 2 == 0 { 1.0 } else { -0.9 }) * (-0.5 * r2).exp();
            }
            v as f32
        };
        let (cx, cy, cz) = ((w - 1) as f64 / 2.0, (h - 1) as f64 / 2.0, (d - 1) as f64 / 2.0);
        let mut va = vec![0.0f32; len];
        let mut vb = vec![0.0f32; len];
        // True transform A -> B: rotate -89.4° + shift (+2.6, -1.8, +1.2)
        let phi = (-89.4f64).to_radians();
        let (sn, cs) = phi.sin_cos();
        let (tx, ty, tz) = (2.6, -1.8, 1.2);
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let (xa, ya, za) = (x as f64 - cx, y as f64 - cy, z as f64 - cz);
                    va[(z * h + y) * w + x] = eval_gt(xa, ya, za);
                    let dx = xa - tx;
                    let dy = ya - ty;
                    let dz = za - tz;
                    let ax = cs * dx - sn * dy;
                    let ay = sn * dx + cs * dy;
                    vb[(z * h + y) * w + x] = eval_gt(ax, ay, dz);
                }
            }
        }
        // Perturbed initial guess (off by ~2.5 px and 0.6° as if scaled 4x from bin4)
        let phi0 = (-90.0f64).to_radians();
        let (s0, c0) = phi0.sin_cos();
        let init_m = [[c0, s0, 0.0, 0.0], [-s0, c0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let reg = refine_registration_from_init(&va, dims, &vb, dims, init_m, 32, 32, 8, 6, 4.0).unwrap();
        assert!((reg.azimuth_deg - (-89.4)).abs() < 0.2, "expected azimuth ≈ -89.4°, got {:.3}°", reg.azimuth_deg);
        assert!((reg.shift_xyz[0] - tx).abs() < 0.15, "expected tx ≈ {tx}, got {:.3}", reg.shift_xyz[0]);
        assert!((reg.shift_xyz[1] - ty).abs() < 0.15, "expected ty ≈ {ty}, got {:.3}", reg.shift_xyz[1]);
        assert!((reg.shift_xyz[2] - tz).abs() < 0.15, "expected tz ≈ {tz}, got {:.3}", reg.shift_xyz[2]);
        assert!(reg.rms_voxels < 0.15, "expected refined RMS < 0.15 px, got {:.3}", reg.rms_voxels);
    }

    #[test]
    fn wbp_roi_streaming_single_ctf3d_matches_pipeline_sheared() {
        let (w, h, nz) = (64usize, 64usize, 16usize);
        let angles: Vec<f64> = (-50..=50).step_by(10).map(|a| a as f64).collect();
        let z_offset = -2.0;
        let y_slope = -0.06;
        let pixel_a = 8.0;
        let mut stack = vec![0.0f32; angles.len() * w * h];
        for (v, &ang) in angles.iter().enumerate() {
            let rad = ang.to_radians();
            for y in 0..h {
                for x in 0..w {
                    let xf = (x as f64 - 31.5) / 8.0;
                    let yf = (y as f64 - 31.5) / 8.0;
                    let val = (xf * rad.cos() + 0.5 * yf).sin() + 0.35 * (2.5 * xf - 1.3 * yf).cos();
                    stack[(v * h + y) * w + x] = val as f32;
                }
            }
        }
        let tmp = std::env::temp_dir().join(format!("tmv_test_ctf3d_roi_{}.mrc", std::process::id()));
        super::super::output::write_mrc(tmp.to_str().unwrap(), &stack, [w, h, angles.len()], pixel_a, false).unwrap();
        let img = super::super::pipeline::open(tmp.to_str().unwrap()).unwrap();
        let views: Vec<super::super::View> = angles
            .iter()
            .enumerate()
            .map(|(i, &a)| super::super::View {
                file_index: i,
                angle: a,
                rotation: 0.0,
                mag: 1.0,
                shift: [0.0, 0.0],
                residual: 0.0,
                tilt: 0.0,
                tilt_set: false,
                cc: 1.0,
                contours: 0,
                flagged: false,
                excluded: false,
            })
            .collect();
        let align = super::super::Alignment {
            width: w,
            height: h,
            bin: 1,
            axis: 90.0, // vertical axis => identity rotation!
            patch: super::super::track::PatchConfig::default_for(w, h),
            residual: 0.0,
            quality: "ok".into(),
            views,
            tracks: super::super::track::Tracks {
                observations: vec![],
                edges: vec![],
                points: 0,
                cc: vec![],
                counts: vec![],
                ms: 0.0,
                cpu_pair_ms: 0.0,
                gpu_pair_ms: None,
                backend: String::new(),
            },
            ms: 0.0,
            tilt_offset: 0.0,
            deform: None,
        };
        let ctf = super::super::dataset::Ctf {
            tilts: (0..angles.len())
                .map(|z| super::super::dataset::TiltCtf {
                    z,
                    df1: 30000.0,
                    df2: 29800.0,
                    angle: 15.0,
                    fit_res: 16.0,
                    score: 0.25,
                    estimated: false,
                })
                .collect(),
            gradient: -1,
            gradient_confidence: 0.0,
            pretilt_x: 0.0,
        };
        let optics = super::super::dataset::Optics { kv: 300.0, cs_mm: 2.7, amplitude: 0.07, pixel_a: Some(pixel_a) };
        let params = super::super::recon::Params {
            thickness: nz,
            method: super::super::recon::Method::Wbp,
            iterations: 1,
            lambda: 0.5,
            non_negative: false,
            z_offset,
            y_slope,
            filter: super::super::recon::Filter::Ramp,
            backend: "cpu".into(),
        };
        let how = super::super::pipeline::Build {
            alignment: &align,
            bin: 1,
            params: &params,
            ctf: Some((&ctf, &optics, pixel_a)),
            ctf_3d: true,
        };
        let (aligned_stack, aw, ah, al_angles) = super::super::output::aligned(&img, &align, 1, 0, 0, &|_, _| {}).unwrap();
        let full_ref = super::super::pipeline::volume(&how, aligned_stack, aw, ah, &al_angles).unwrap();

        let roi = RoiBox { x0: 12, y0: 12, nx: 40, ny: 40, nz };
        let roi_got = wbp_roi_streaming_single_ctf3d(
            &img,
            &align,
            1,
            Some((&ctf, &optics, pixel_a)),
            true,
            150.0,
            roi,
            z_offset,
            y_slope,
            super::super::recon::Filter::Ramp,
            &|_, _| {},
        )
        .unwrap();
        let _ = std::fs::remove_file(&tmp);

        // Compare interior correlation (tiny boundary edge differences from 32px Y-substrip margin vs full-frame wrap)
        let (mut dot, mut n1, mut n2) = (0.0f64, 0.0f64, 0.0f64);
        for z in 1..nz - 1 {
            for iy in 4..roi.ny - 4 {
                for ix in 4..roi.nx - 4 {
                    let g = roi_got[(z * roi.ny + iy) * roi.nx + ix] as f64;
                    let e = full_ref[(z * h + (roi.y0 + iy)) * w + (roi.x0 + ix)] as f64;
                    dot += g * e;
                    n1 += g * g;
                    n2 += e * e;
                }
            }
        }
        let corr = dot / (n1 * n2).sqrt();
        assert!(corr > 0.995, "wbp_roi_streaming_single_ctf3d diverged from pipeline::volume(ctf_3d=true): corr={corr:.5}");
    }
}
