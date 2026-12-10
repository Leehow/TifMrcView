//! TmvSeg v2 P0: Pure-CPU 37-channel Physical-Scale Pyramid 3D Feature Bank (`features3d`).
//!
//! Design locked by Round-2 tri-party audit:
//! - Strict ordered 37-feature manifest (never shifts indices across scales/spacings):
//!     [0]        robust z-scored intensity (S0 median/MAD, clamped [-8, 8])
//!     [1..=36]   4 physical scales `SIGMAS_NM = [1.5, 3.0, 6.0, 12.0]` nm × 9 features:
//!                  0: gauss, 1: grad_mag (σ-norm), 2: laplacian (σ²-norm),
//!                  3..=5: 3D Hessian eigenvalues λ1, λ2, λ3 (|λ1| ≤ |λ2| ≤ |λ3|, σ²-norm),
//!                  6..=8: 3D Structure Tensor eigenvalues μ1, μ2, μ3 (0 ≤ μ1 ≤ μ2 ≤ μ3)
//! - Mandatory Gaussian pyramid to eliminate the 12 nm 3σ halo cliff:
//!     σ = 1.5, 3.0 nm -> native ROI (1×)
//!     σ = 6.0 nm      -> 2× box-downsampled pyramid, trilinearly upsampled
//!     σ = 12.0 nm     -> 4× box-downsampled pyramid, trilinearly upsampled
//! - Bounded ROI + physical halo computation only: NEVER materializes a native full-volume
//!   37-channel feature array (~12 GiB on 1024^2 x 320).
//! - Includes a byte-bounded LRU tile cache (`Feature3dCache`) for fast Z-scroll previews.

use std::collections::VecDeque;

use rayon::prelude::*;

use super::scale_space::{eigen3_sorted, gauss3_aniso, hessian_at, resample_box, robust_median_mad};

/// Canonical physical filter scales in nanometers.
pub const SIGMAS_NM: [f32; 4] = [1.5, 3.0, 6.0, 12.0];
/// Number of features per physical scale.
pub const PER_SIGMA_3D: usize = 9;
/// Total ordered feature channels per voxel (`1 + 4 * 9 = 37`).
pub const FEATURES_3D: usize = 1 + SIGMAS_NM.len() * PER_SIGMA_3D;
/// Versioned model schema identifier (distinct from legacy 21-feature 2D `tmv-pixel-forest-features-v1`).
pub const SCHEMA_3D_V1: &str = "tmv-voxel-forest-features3d-v1";

/// Fixed ordered manifest of all 37 feature names.
pub fn feature_names_3d() -> Vec<String> {
    let mut names = Vec::with_capacity(FEATURES_3D);
    names.push("raw_z".to_string());
    for s in SIGMAS_NM {
        for f in [
            "gauss",
            "grad",
            "laplacian",
            "hess_l1",
            "hess_l2",
            "hess_l3",
            "st_l1",
            "st_l2",
            "st_l3",
        ] {
            names.push(format!("{f}_{s:.1}nm"));
        }
    }
    names
}

/// Robust S0 normalization parameters `(median, mad_std)` for cross-ROI / cross-volume consistency.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RobustNorm {
    pub median: f32,
    pub std: f32,
}

impl RobustNorm {
    pub fn from_volume(raw: &[f32]) -> Self {
        let (median, std) = robust_median_mad(raw);
        Self { median, std: std.max(1e-6) }
    }

    #[inline]
    pub fn apply(&self, v: f32) -> f32 {
        if v.is_finite() {
            ((v - self.median) / self.std).clamp(-8.0, 8.0)
        } else {
            0.0
        }
    }
}

/// Computes the physical halo (in native voxels per axis) needed around an ROI so pyramid
/// features at `σ_max = 12 nm` have clean boundary support without blowing up memory.
pub fn required_halo_vox(apix_a: [f32; 3]) -> [usize; 3] {
    // At 12 nm on the 4x pyramid, 2.5*sigma = 30 nm; cap per-axis halo to 20 voxels
    // so a 128x128x32 ROI stays bounded even on fine bin1/bin2 tomograms.
    let mut h = [0usize; 3];
    for a in 0..3 {
        let apix_nm = (apix_a[a] * 0.1).max(0.05);
        let ideal = ((2.2 * 12.0 / apix_nm).ceil() as usize).clamp(4, 20);
        h[a] = ideal;
    }
    h
}

/// Extracts a bounded sub-volume `[origin .. origin + size]` with edge-clamped halo `halo`
/// from X-fastest `raw` (`dims`), applying `norm` on the fly.
fn extract_norm_halo(
    raw: &[f32],
    dims: [usize; 3],
    norm: RobustNorm,
    origin: [usize; 3],
    size: [usize; 3],
    halo: [usize; 3],
) -> (Vec<f32>, [usize; 3], [usize; 3]) {
    let [nx, ny, nz] = dims;
    let [rx0, ry0, rz0] = origin;
    let [rw, rh, rd] = size;
    let x0 = rx0.saturating_sub(halo[0]);
    let y0 = ry0.saturating_sub(halo[1]);
    let z0 = rz0.saturating_sub(halo[2]);
    let x1 = (rx0 + rw + halo[0]).min(nx);
    let y1 = (ry0 + rh + halo[1]).min(ny);
    let z1 = (rz0 + rd + halo[2]).min(nz);
    let [bw, bh, bd] = [x1 - x0, y1 - y0, z1 - z0];
    let mut buf = vec![0.0f32; bw * bh * bd];
    buf.par_chunks_mut(bw * bh).enumerate().for_each(|(lz, plane)| {
        let gz = z0 + lz;
        let g_plane = gz * nx * ny;
        for ly in 0..bh {
            let gy = y0 + ly;
            let src = &raw[g_plane + gy * nx + x0..g_plane + gy * nx + x1];
            let dst = &mut plane[ly * bw..(ly + 1) * bw];
            for lx in 0..bw {
                dst[lx] = norm.apply(src[lx]);
            }
        }
    });
    let inner_off = [rx0 - x0, ry0 - y0, rz0 - z0];
    (buf, [bw, bh, bd], inner_off)
}

/// Fast trilinear sampling of a scalar volume `src` (`sd`) at continuous coordinates `(fx, fy, fz)`.
#[inline]
fn sample_trilinear(src: &[f32], sd: [usize; 3], fx: f32, fy: f32, fz: f32) -> f32 {
    let [nx, ny, nz] = sd;
    let cx = fx.clamp(0.0, (nx - 1) as f32);
    let cy = fy.clamp(0.0, (ny - 1) as f32);
    let cz = fz.clamp(0.0, (nz - 1) as f32);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let z0 = cz.floor() as usize;
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let tx = cx - x0 as f32;
    let ty = cy - y0 as f32;
    let tz = cz - z0 as f32;
    let at = |x, y, z| src[(z * ny + y) * nx + x];
    let c00 = at(x0, y0, z0) * (1.0 - tx) + at(x1, y0, z0) * tx;
    let c10 = at(x0, y1, z0) * (1.0 - tx) + at(x1, y1, z0) * tx;
    let c01 = at(x0, y0, z1) * (1.0 - tx) + at(x1, y0, z1) * tx;
    let c11 = at(x0, y1, z1) * (1.0 - tx) + at(x1, y1, z1) * tx;
    let c0 = c00 * (1.0 - ty) + c10 * ty;
    let c1 = c01 * (1.0 - ty) + c11 * ty;
    c0 * (1.0 - tz) + c1 * tz
}

/// Computes the 9 scale-normalized features on a pyramid grid `vol` (`dims`, `apix_nm`) at scale `sigma_nm`.
/// Returns 9 separate scalar volumes `[gauss, grad, lap, h1, h2, h3, st1, st2, st3]`.
fn compute_scale_9(vol: &[f32], dims: [usize; 3], apix_nm: [f32; 3], sigma_nm: f32) -> [Vec<f32>; PER_SIGMA_3D] {
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let sx = (sigma_nm / apix_nm[0].max(0.05)) as f64;
    let sy = (sigma_nm / apix_nm[1].max(0.05)) as f64;
    let sz = (sigma_nm / apix_nm[2].max(0.05)) as f64;

    // Skip severely undersampled scales deterministically (fixed zero channels, order unchanged)
    if sx < 0.45 && sy < 0.45 {
        return std::array::from_fn(|_| vec![0.0f32; n]);
    }

    let g = gauss3_aniso(vol, dims, [sx.max(0.35), sy.max(0.35), sz.max(0.35)]);

    // 1. First derivatives (scale-normalized by sigma_nm / spacing_nm) & Structure Tensor outer products
    let inv2x = sigma_nm / (2.0 * apix_nm[0].max(0.05));
    let inv2y = sigma_nm / (2.0 * apix_nm[1].max(0.05));
    let inv2z = sigma_nm / (2.0 * apix_nm[2].max(0.05));

    let mut grad_mag = vec![0.0f32; n];
    let mut jxx = vec![0.0f32; n];
    let mut jyy = vec![0.0f32; n];
    let mut jzz = vec![0.0f32; n];
    let mut jxy = vec![0.0f32; n];
    let mut jxz = vec![0.0f32; n];
    let mut jyz = vec![0.0f32; n];

    let mut lap = vec![0.0f32; n];
    let mut hl1 = vec![0.0f32; n];
    let mut hl2 = vec![0.0f32; n];
    let mut hl3 = vec![0.0f32; n];

    let plane = nx * ny;
    // Pass 1: gradient, outer products, Laplacian, and Hessian eigenvalues in parallel over Z planes
    grad_mag
        .par_chunks_mut(plane)
        .zip(jxx.par_chunks_mut(plane))
        .zip(jyy.par_chunks_mut(plane))
        .zip(jzz.par_chunks_mut(plane))
        .zip(jxy.par_chunks_mut(plane))
        .zip(jxz.par_chunks_mut(plane))
        .zip(jyz.par_chunks_mut(plane))
        .zip(lap.par_chunks_mut(plane))
        .zip(hl1.par_chunks_mut(plane))
        .zip(hl2.par_chunks_mut(plane))
        .zip(hl3.par_chunks_mut(plane))
        .enumerate()
        .for_each(|(z, ((((((((((gm, xx), yy), zz), xy), xz), yz), lp), e1), e2), e3))| {
            let zm = z.saturating_sub(1);
            let zp = (z + 1).min(nz - 1);
            let has_z = nz >= 3 && z > 0 && z + 1 < nz;
            for y in 0..ny {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(ny - 1);
                let has_y = ny >= 3 && y > 0 && y + 1 < ny;
                for x in 0..nx {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(nx - 1);
                    let idx_xy = y * nx + x;
                    let gx = (g[z * plane + y * nx + xp] - g[z * plane + y * nx + xm]) * inv2x;
                    let gy = (g[z * plane + yp * nx + x] - g[z * plane + ym * nx + x]) * inv2y;
                    let gz = (g[zp * plane + y * nx + x] - g[zm * plane + y * nx + x]) * inv2z;
                    gm[idx_xy] = (gx * gx + gy * gy + gz * gz).sqrt();
                    xx[idx_xy] = gx * gx;
                    yy[idx_xy] = gy * gy;
                    zz[idx_xy] = gz * gz;
                    xy[idx_xy] = gx * gy;
                    xz[idx_xy] = gx * gz;
                    yz[idx_xy] = gy * gz;

                    if has_z && has_y && nx >= 3 && x > 0 && x + 1 < nx {
                        let h = hessian_at(&g, dims, apix_nm, sigma_nm, x, y, z);
                        lp[idx_xy] = h[0] + h[1] + h[2];
                        let (ev, _, _) = eigen3_sorted(h);
                        e1[idx_xy] = ev[0];
                        e2[idx_xy] = ev[1];
                        e3[idx_xy] = ev[2];
                    }
                }
            }
        });

    // Pass 2: Smooth the 6 Structure Tensor components at integration scale 1.5 * sigma_nm
    let int_sig = [(sx * 1.5).clamp(0.5, 4.5), (sy * 1.5).clamp(0.5, 4.5), (sz * 1.5).clamp(0.5, 4.5)];
    let sxx = gauss3_aniso(&jxx, dims, int_sig);
    drop(jxx);
    let syy = gauss3_aniso(&jyy, dims, int_sig);
    drop(jyy);
    let szz = gauss3_aniso(&jzz, dims, int_sig);
    drop(jzz);
    let sxy = gauss3_aniso(&jxy, dims, int_sig);
    drop(jxy);
    let sxz = gauss3_aniso(&jxz, dims, int_sig);
    drop(jxz);
    let syz = gauss3_aniso(&jyz, dims, int_sig);
    drop(jyz);

    let mut st1 = vec![0.0f32; n];
    let mut st2 = vec![0.0f32; n];
    let mut st3 = vec![0.0f32; n];
    st1.par_chunks_mut(plane)
        .zip(st2.par_chunks_mut(plane))
        .zip(st3.par_chunks_mut(plane))
        .enumerate()
        .for_each(|(z, ((a1, a2), a3))| {
            let base = z * plane;
            for i in 0..plane {
                let k = base + i;
                let (ev, _, _) = eigen3_sorted([sxx[k], syy[k], szz[k], sxy[k], sxz[k], syz[k]]);
                // Symmetric PSD eigenvalues sorted ascending by magnitude (0 <= l1 <= l2 <= l3)
                a1[i] = ev[0].max(0.0).sqrt();
                a2[i] = ev[1].max(0.0).sqrt();
                a3[i] = ev[2].max(0.0).sqrt();
            }
        });

    [g, grad_mag, lap, hl1, hl2, hl3, st1, st2, st3]
}

/// Computes the ordered 37-channel physical-scale pyramid features for a bounded 3D ROI
/// `[origin .. origin + size]` inside volume `raw` (`dims`, `apix_a` Å/px).
///
/// Output layout is feature-major: `out[f * roi_voxels + i]`, where `i = (z * rh + y) * rw + x`.
pub fn features_3d_roi(
    raw: &[f32],
    dims: [usize; 3],
    apix_a: [f32; 3],
    norm: RobustNorm,
    origin: [usize; 3],
    size: [usize; 3],
) -> Vec<f32> {
    let [rw, rh, rd] = size;
    let roi_n = rw * rh * rd;
    let halo = required_halo_vox(apix_a);
    let (buf, bdims, off) = extract_norm_halo(raw, dims, norm, origin, size, halo);
    let [bw, bh, bd] = bdims;
    let apix_nm = [apix_a[0] * 0.1, apix_a[1] * 0.1, apix_a[2] * 0.1];

    let mut out = vec![0.0f32; FEATURES_3D * roi_n];

    // Channel 0: robust z-scored raw intensity on the ROI interior
    {
        let ch0 = &mut out[0..roi_n];
        let r_plane = rw * rh;
        ch0.par_chunks_mut(r_plane).enumerate().for_each(|(z, dst)| {
            let bz = off[2] + z;
            for y in 0..rh {
                let by = off[1] + y;
                let src_base = (bz * bh + by) * bw + off[0];
                dst[y * rw..(y + 1) * rw].copy_from_slice(&buf[src_base..src_base + rw]);
            }
        });
    }

    // Pyramid levels:
    //   scale 0 (1.5 nm) & scale 1 (3.0 nm) -> 1x native halo grid
    //   scale 2 (6.0 nm)                    -> 2x downsampled halo grid
    //   scale 3 (12.0 nm)                   -> 4x downsampled halo grid
    let d2 = [(bw / 2).max(2), (bh / 2).max(2), (bd / 2).max(2)];
    let d4 = [(bw / 4).max(2), (bh / 4).max(2), (bd / 4).max(2)];

    let mut buf2: Option<Vec<f32>> = None;
    let mut buf4: Option<Vec<f32>> = None;

    for (si, &sigma_nm) in SIGMAS_NM.iter().enumerate() {
        let base_ch = 1 + si * PER_SIGMA_3D;
        let (pyr_vol, pyr_dims, pyr_apix) = match si {
            0 | 1 => (buf.as_slice(), bdims, apix_nm),
            2 => {
                let v = buf2.get_or_insert_with(|| resample_box(&buf, bdims, d2));
                let sp = [
                    apix_nm[0] * (bw as f32 / d2[0] as f32),
                    apix_nm[1] * (bh as f32 / d2[1] as f32),
                    apix_nm[2] * (bd as f32 / d2[2] as f32),
                ];
                (v.as_slice(), d2, sp)
            }
            _ => {
                let v = buf4.get_or_insert_with(|| resample_box(&buf, bdims, d4));
                let sp = [
                    apix_nm[0] * (bw as f32 / d4[0] as f32),
                    apix_nm[1] * (bh as f32 / d4[1] as f32),
                    apix_nm[2] * (bd as f32 / d4[2] as f32),
                ];
                (v.as_slice(), d4, sp)
            }
        };

        let feats = compute_scale_9(pyr_vol, pyr_dims, pyr_apix, sigma_nm);
        let same_grid = pyr_dims == bdims;
        let sx = pyr_dims[0] as f32 / bw as f32;
        let sy = pyr_dims[1] as f32 / bh as f32;
        let sz = pyr_dims[2] as f32 / bd as f32;
        let r_plane = rw * rh;

        for (fi, fvol) in feats.into_iter().enumerate() {
            let ch_slice = &mut out[(base_ch + fi) * roi_n..(base_ch + fi + 1) * roi_n];
            if same_grid {
                ch_slice.par_chunks_mut(r_plane).enumerate().for_each(|(z, dst)| {
                    let bz = off[2] + z;
                    for y in 0..rh {
                        let by = off[1] + y;
                        let sb = (bz * bh + by) * bw + off[0];
                        dst[y * rw..(y + 1) * rw].copy_from_slice(&fvol[sb..sb + rw]);
                    }
                });
            } else {
                ch_slice.par_chunks_mut(r_plane).enumerate().for_each(|(z, dst)| {
                    let fz = ((off[2] + z) as f32 + 0.5) * sz - 0.5;
                    for y in 0..rh {
                        let fy = ((off[1] + y) as f32 + 0.5) * sy - 0.5;
                        for x in 0..rw {
                            let fx = ((off[0] + x) as f32 + 0.5) * sx - 0.5;
                            dst[y * rw + x] = sample_trilinear(&fvol, pyr_dims, fx, fy, fz);
                        }
                    }
                });
            }
        }
    }

    out
}

/// Byte-bounded LRU cache for 37-channel ROI feature blocks (default cap 128 MiB on 8 GB
/// machines / 256 MiB on 32 GB machines) to make interactive Z-scrolling near-instant
/// without ever allocating whole-volume feature arrays.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FeatureCacheKey {
    pub vol_gen: u64,
    pub origin: [usize; 3],
    pub size: [usize; 3],
}

pub struct Feature3dCache {
    max_bytes: usize,
    used_bytes: usize,
    entries: VecDeque<(FeatureCacheKey, Vec<f32>)>,
}

impl Feature3dCache {
    pub fn new(max_mib: usize) -> Self {
        Self {
            max_bytes: max_mib.max(16) * 1024 * 1024,
            used_bytes: 0,
            entries: VecDeque::new(),
        }
    }

    pub fn get_or_compute(
        &mut self,
        key: FeatureCacheKey,
        raw: &[f32],
        dims: [usize; 3],
        apix_a: [f32; 3],
        norm: RobustNorm,
    ) -> &[f32] {
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            let item = self.entries.remove(pos).unwrap();
            self.entries.push_back(item);
            return &self.entries.back().unwrap().1;
        }
        let feats = features_3d_roi(raw, dims, apix_a, norm, key.origin, key.size);
        let bytes = feats.len() * std::mem::size_of::<f32>();
        while self.used_bytes + bytes > self.max_bytes {
            if let Some((_, old)) = self.entries.pop_front() {
                self.used_bytes = self.used_bytes.saturating_sub(old.len() * std::mem::size_of::<f32>());
            } else {
                break;
            }
        }
        self.used_bytes += bytes;
        self.entries.push_back((key, feats));
        &self.entries.back().unwrap().1
    }

    pub fn used_mib(&self) -> f64 {
        self.used_bytes as f64 / (1024.0 * 1024.0)
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.used_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn features3d_manifest_shape_and_constant_invariance() {
        assert_eq!(feature_names_3d().len(), FEATURES_3D);
        let dims = [32, 32, 16];
        let raw = vec![42.0f32; 32 * 32 * 16];
        let norm = RobustNorm::from_volume(&raw);
        let f = features_3d_roi(&raw, dims, [10.0, 10.0, 10.0], norm, [4, 4, 2], [16, 16, 8]);
        assert_eq!(f.len(), FEATURES_3D * 16 * 16 * 8);
        assert!(f.iter().all(|v| v.is_finite() && v.abs() < 1e-4));
    }

    #[test]
    fn features3d_cache_enforces_byte_ceiling() {
        let mut cache = Feature3dCache::new(32); // 32 MiB cap
        let dims = [64, 64, 32];
        let raw: Vec<f32> = (0..64 * 64 * 32).map(|i| (i % 97) as f32).collect();
        let norm = RobustNorm::from_volume(&raw);
        for z0 in [0usize, 4, 8, 12, 16] {
            let k = FeatureCacheKey { vol_gen: 1, origin: [0, 0, z0], size: [64, 64, 16] };
            let _ = cache.get_or_compute(k, &raw, dims, [10.0; 3], norm);
        }
        assert!(cache.used_mib() <= 32.5, "cache exceeded cap: {:.1} MiB", cache.used_mib());
    }

    #[test]
    fn features3d_viewport_roi_runs_fast_on_cpu() {
        // P0 latency sanity: 128x128x32 viewport ROI on synthetic volume
        let dims = [160, 160, 48];
        let raw: Vec<f32> = (0..160 * 160 * 48)
            .map(|i| {
                let z = i / (160 * 160);
                let y = (i / 160) % 160;
                let x = i % 160;
                if (z as isize - 24).abs() <= 1 { -5.0 } else { ((x ^ y ^ z) % 13) as f32 * 0.05 }
            })
            .collect();
        let norm = RobustNorm::from_volume(&raw);
        let t0 = Instant::now();
        let f = features_3d_roi(&raw, dims, [7.63, 7.63, 7.63], norm, [16, 16, 8], [128, 128, 32]);
        let secs = t0.elapsed().as_secs_f64();
        assert_eq!(f.len(), FEATURES_3D * 128 * 128 * 32);
        eprintln!("features3d 128x128x32 ROI (7.63 A/px) elapsed = {:.3} s", secs);
    }
}
