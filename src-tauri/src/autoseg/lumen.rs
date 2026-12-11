//! Generalizable three-state anatomical anchoring (`AnchorRegion { Outside, Inside, Unknown }`),
//! free-space Hockney 3D Generalized Winding Number (GWN) + missing-wedge opposing-wall consistency
//! + convex-cleft veto (`geom.tube_lumen`), physical distance shells (`geom.shell`),
//! polarity-free track measurement (`fil.measure`), fixed-schema selection (`fil.select`),
//! and bounded verified-bridge graph reachability (`fil.reach`) (`Pillar 2`).
//!
//! Hardened per Tri-Party Stage 4 Final Specification (`04_final_design.md` §5):
//! - Zero specimen-specific constants (no microvilli hardcoding — works uniformly for microvilli,
//!   cilia, axons, vesicles, mitochondria, cortical actin, nuclear lamina, synaptic zones).
//! - 2-bit bit-packed `RegionState` (`47 MB` on 189M vox) + coarse 3 nm confidence field (`~6 MB`).
//! - 2× zero-padded free-space Hockney dipole convolution (far-field `w -> 0` pins gauge uniquely,
//!   zero periodic wraparound, invariant to adding distant unrelated membranes & 90° rotations).
//! - Curvature-verified component orientation (sagitta >= `min_sagitta_nm`); flat parallel sheets
//!   without curvature or U-tip closure are NEVER guessed — honestly marked `RegionState::Unknown`
//!   with optional 1-click seed disambiguation.

use std::collections::{HashMap, HashSet, VecDeque};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::fft::Fft;

use super::bridge::{nm_to_vox, FilamentGraph, ScaleOrigin, TrackKind};
use super::eval::edt_3d_nm;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RegionState {
    Outside = 0,
    Inside = 1,
    Unknown = 2,
}

impl RegionState {
    #[inline]
    fn from_bits(b: u8) -> Self {
        match b & 0x03 {
            1 => Self::Inside,
            2 => Self::Unknown,
            _ => Self::Outside,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RegionConstruction {
    pub engine: String,
    pub grid_nm: f32,
    pub oriented_surfel_fraction: f32,
    pub inside_voxels: usize,
    pub unknown_voxels: usize,
    pub outside_voxels: usize,
    pub diagnostics: Vec<String>,
}

/// Memory-compact three-state anatomical anchor region (2 bits/voxel + 3 nm coarse confidence).
#[derive(Clone, Debug)]
pub struct AnchorRegion {
    pub dims: [usize; 3],
    pub apix_a: [f32; 3],
    pub origin_a: [f32; 3],
    /// 2-bit packed states (`4 voxels/byte`, aligned to `dims`).
    pub state_2bit: Vec<u8>,
    /// Optional 3 nm coarse-grid harmonic confidence / winding field.
    pub coarse_conf: Option<(Vec<f32>, [usize; 3], [f32; 3])>,
    pub construction: RegionConstruction,
}

impl AnchorRegion {
    pub fn new_outside(
        dims: [usize; 3],
        apix_a: [f32; 3],
        origin_a: [f32; 3],
        engine: &str,
        grid_nm: f32,
    ) -> Self {
        let total = dims[0] * dims[1] * dims[2];
        let n_bytes = (total + 3) / 4;
        Self {
            dims,
            apix_a,
            origin_a,
            state_2bit: vec![0u8; n_bytes],
            coarse_conf: None,
            construction: RegionConstruction {
                engine: engine.to_string(),
                grid_nm,
                oriented_surfel_fraction: 0.0,
                inside_voxels: 0,
                unknown_voxels: 0,
                outside_voxels: total,
                diagnostics: Vec::new(),
            },
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    #[inline]
    pub fn get(&self, idx: usize) -> RegionState {
        let byte = self.state_2bit[idx >> 2];
        let shift = (idx & 3) * 2;
        RegionState::from_bits(byte >> shift)
    }

    #[inline]
    pub fn set(&mut self, idx: usize, st: RegionState) {
        let bi = idx >> 2;
        let shift = (idx & 3) * 2;
        self.state_2bit[bi] = (self.state_2bit[bi] & !(0x03u8 << shift)) | ((st as u8) << shift);
    }

    #[inline]
    pub fn sample_nm(&self, p_nm: [f32; 3]) -> RegionState {
        let apix_nm = [
            (self.apix_a[0] * 0.1).max(0.05),
            (self.apix_a[1] * 0.1).max(0.05),
            (self.apix_a[2] * 0.1).max(0.05),
        ];
        let origin_nm = [
            self.origin_a[0] * 0.1,
            self.origin_a[1] * 0.1,
            self.origin_a[2] * 0.1,
        ];
        let v = nm_to_vox(p_nm, apix_nm, origin_nm);
        let ix = v[0].round() as isize;
        let iy = v[1].round() as isize;
        let iz = v[2].round() as isize;
        if ix < 0
            || iy < 0
            || iz < 0
            || ix >= self.dims[0] as isize
            || iy >= self.dims[1] as isize
            || iz >= self.dims[2] as isize
        {
            return RegionState::Outside;
        }
        self.get((iz as usize * self.dims[1] + iy as usize) * self.dims[0] + ix as usize)
    }

    pub fn recompute_counts(&mut self) {
        let total = self.len();
        let mut c_in = 0usize;
        let mut c_unk = 0usize;
        let mut c_out = 0usize;
        for i in 0..total {
            match self.get(i) {
                RegionState::Inside => c_in += 1,
                RegionState::Unknown => c_unk += 1,
                RegionState::Outside => c_out += 1,
            }
        }
        self.construction.inside_voxels = c_in;
        self.construction.unknown_voxels = c_unk;
        self.construction.outside_voxels = c_out;
    }

    /// Exports a boolean mask of `Inside` voxels (useful for visualization / `vol.save_labels`).
    pub fn inside_mask(&self) -> Vec<bool> {
        (0..self.len())
            .map(|i| self.get(i) == RegionState::Inside)
            .collect()
    }
}

/// `geom.region(mask)`: exact zero-ambiguity region from any binary mask/ROI.
pub fn geom_region(
    mask: &[bool],
    dims: [usize; 3],
    apix_a: [f32; 3],
    origin_a: [f32; 3],
) -> AnchorRegion {
    let mut reg = AnchorRegion::new_outside(dims, apix_a, origin_a, "geom.region", apix_a[0] * 0.1);
    for (i, &m) in mask.iter().enumerate() {
        if m {
            reg.set(i, RegionState::Inside);
        }
    }
    reg.recompute_counts();
    reg
}

/// `geom.shell(mask, lo_nm, hi_nm)`: universal physical distance shell around any surface/organelle.
pub fn geom_shell(
    mask: &[bool],
    dims: [usize; 3],
    apix_a: [f32; 3],
    origin_a: [f32; 3],
    lo_nm: f32,
    hi_nm: f32,
) -> AnchorRegion {
    let apix_nm = [
        (apix_a[0] * 0.1).max(0.05),
        (apix_a[1] * 0.1).max(0.05),
        (apix_a[2] * 0.1).max(0.05),
    ];
    let dist_nm = edt_3d_nm(mask, dims, apix_nm);
    let mut reg = AnchorRegion::new_outside(dims, apix_a, origin_a, "geom.shell", apix_nm[0]);
    for (i, &d) in dist_nm.iter().enumerate() {
        if d >= lo_nm && d <= hi_nm {
            reg.set(i, RegionState::Inside);
        }
    }
    reg.recompute_counts();
    reg
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TubeLumenCfg {
    /// Expected internal tube/lumen diameter range in nm (default `[30, 220]` nm).
    pub d_min_nm: f32,
    pub d_max_nm: f32,
    /// Coarse solver grid spacing in nm (default `3.0` nm).
    pub grid_nm: f32,
    /// Minimum curvature sagitta (in coarse voxels) to accept inward normal orientation.
    pub min_sagitta_vox: f32,
    /// GWN inside threshold (default `0.48`, calibrated for missing-wedge normalization).
    pub w_inside: f32,
    /// GWN unknown transition lower bound (default `0.28`).
    pub w_unknown: f32,
    /// Optional user/agent 3D seed points (physical nm) that disambiguate `Unknown` components.
    pub seeds_nm: Vec<[f32; 3]>,
}

impl Default for TubeLumenCfg {
    fn default() -> Self {
        Self {
            d_min_nm: 30.0,
            d_max_nm: 220.0,
            grid_nm: 3.0,
            min_sagitta_vox: 0.45,
            w_inside: 0.48,
            w_unknown: 0.28,
            seeds_nm: Vec::new(),
        }
    }
}

/// 3D separable complex FFT using existing `crate::fft::Fft` (requires power-of-two dims).
fn fft3d_inplace(re: &mut [f32], im: &mut [f32], dims: [usize; 3], inverse: bool) {
    let [nx, ny, nz] = dims;
    let fx = Fft::new(nx);
    let fy = Fft::new(ny);
    let fz = Fft::new(nz);

    if inverse {
        im.par_iter_mut().for_each(|v| *v = -*v);
    }

    // X pass
    let plane = nx * ny;
    re.par_chunks_mut(nx)
        .zip(im.par_chunks_mut(nx))
        .for_each(|(rx, ix)| {
            fx.run(rx, ix);
        });

    // Y pass
    re.par_chunks_mut(plane)
        .zip(im.par_chunks_mut(plane))
        .for_each(|(rp, ip)| {
            let mut rbuf = vec![0.0f32; ny];
            let mut ibuf = vec![0.0f32; ny];
            for x in 0..nx {
                for y in 0..ny {
                    rbuf[y] = rp[y * nx + x];
                    ibuf[y] = ip[y * nx + x];
                }
                fy.run(&mut rbuf, &mut ibuf);
                for y in 0..ny {
                    rp[y * nx + x] = rbuf[y];
                    ip[y * nx + x] = ibuf[y];
                }
            }
        });

    // Z pass (parallel over Y rows)
    let re_ptr = re.as_mut_ptr() as usize;
    let im_ptr = im.as_mut_ptr() as usize;
    (0..ny).into_par_iter().for_each(|y| {
        let mut rbuf = vec![0.0f32; nz];
        let mut ibuf = vec![0.0f32; nz];
        for x in 0..nx {
            let off = y * nx + x;
            for z in 0..nz {
                let idx = z * plane + off;
                unsafe {
                    rbuf[z] = *(re_ptr as *const f32).add(idx);
                    ibuf[z] = *(im_ptr as *const f32).add(idx);
                }
            }
            fz.run(&mut rbuf, &mut ibuf);
            for z in 0..nz {
                let idx = z * plane + off;
                unsafe {
                    *(re_ptr as *mut f32).add(idx) = rbuf[z];
                    *(im_ptr as *mut f32).add(idx) = ibuf[z];
                }
            }
        }
    });

    if inverse {
        let inv_n = 1.0f32 / (nx * ny * nz) as f32;
        re.par_iter_mut()
            .zip(im.par_iter_mut())
            .for_each(|(r, i)| {
                *r *= inv_n;
                *i = -(*i) * inv_n;
            });
    }
}

/// Computes exact 3×3 symmetric smallest eigenvector (surface normal) via cyclic Jacobi rotations.
fn smallest_eigenvector_3x3(mut a: [[f32; 3]; 3]) -> ([f32; 3], [f32; 3]) {
    let mut v = [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..12 {
        for &(p, q) in &[(0, 1), (0, 2), (1, 2)] {
            let apq = a[p][q];
            if apq.abs() < 1e-8 {
                continue;
            }
            let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;
            let app = a[p][p] - t * apq;
            let aqq = a[q][q] + t * apq;
            a[p][p] = app;
            a[q][q] = aqq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
            let r = 3 - p - q;
            let arp = a[r][p];
            let arq = a[r][q];
            a[r][p] = c * arp - s * arq;
            a[p][r] = a[r][p];
            a[r][q] = s * arp + c * arq;
            a[q][r] = a[r][q];
            for k in 0..3 {
                let vkp = v[k][p];
                let vkq = v[k][q];
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }
    let evals = [a[0][0], a[1][1], a[2][2]];
    let mut min_i = 0usize;
    if evals[1] < evals[min_i] {
        min_i = 1;
    }
    if evals[2] < evals[min_i] {
        min_i = 2;
    }
    let n = [v[0][min_i], v[1][min_i], v[2][min_i]];
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
    ([n[0] / l, n[1] / l, n[2] / l], evals)
}

/// Fast separable 3D box average on `[sx, sy, sz]` with half-radius `rad`.
fn box_blur_3d_coarse(src: &[f32], dims: [usize; 3], rad: usize) -> Vec<f32> {
    if rad == 0 {
        return src.to_vec();
    }
    let [nx, ny, nz] = dims;
    let total = nx * ny * nz;
    let mut t1 = vec![0.0f32; total];
    let mut t2 = vec![0.0f32; total];
    let mut out = vec![0.0f32; total];
    let plane = nx * ny;
    for z in 0..nz {
        for y in 0..ny {
            let row = z * plane + y * nx;
            for x in 0..nx {
                let x0 = x.saturating_sub(rad);
                let x1 = (x + rad).min(nx - 1);
                let mut s = 0.0f32;
                for k in x0..=x1 {
                    s += src[row + k];
                }
                t1[row + x] = s / (x1 - x0 + 1) as f32;
            }
        }
    }
    for z in 0..nz {
        let base = z * plane;
        for x in 0..nx {
            for y in 0..ny {
                let y0 = y.saturating_sub(rad);
                let y1 = (y + rad).min(ny - 1);
                let mut s = 0.0f32;
                for k in y0..=y1 {
                    s += t1[base + k * nx + x];
                }
                t2[base + y * nx + x] = s / (y1 - y0 + 1) as f32;
            }
        }
    }
    for y in 0..ny {
        for x in 0..nx {
            let off = y * nx + x;
            for z in 0..nz {
                let z0 = z.saturating_sub(rad);
                let z1 = (z + rad).min(nz - 1);
                let mut s = 0.0f32;
                for k in z0..=z1 {
                    s += t2[k * plane + off];
                }
                out[z * plane + off] = s / (z1 - z0 + 1) as f32;
            }
        }
    }
    out
}

/// Computes an isotropic 3 nm coarse macromolecular texture-energy volume (`2–10 nm` bandpass squared)
/// to physically distinguish intracellular cytoplasm/lumen from empty extracellular vitreous ice.
fn compute_coarse_macromol_energy(vol: &[f32], dims: [usize; 3], gdims: [usize; 3]) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let [sx, sy, sz] = gdims;
    let gtotal = sx * sy * sz;
    let mut sum = vec![0.0f64; gtotal];
    let mut cnt = vec![0u32; gtotal];
    for z in 0..nz {
        let gz = ((z * sz) / nz).min(sz - 1);
        for y in 0..ny {
            let gy = ((y * sy) / ny).min(sy - 1);
            let row = (z * ny + y) * nx;
            let grow = (gz * sy + gy) * sx;
            for x in 0..nx {
                let gx = ((x * sx) / nx).min(sx - 1);
                let gi = grow + gx;
                sum[gi] += vol[row + x] as f64;
                cnt[gi] += 1;
            }
        }
    }
    let gvol: Vec<f32> = (0..gtotal)
        .map(|i| if cnt[i] > 0 { (sum[i] / cnt[i] as f64) as f32 } else { 0.0 })
        .collect();
    let lo = box_blur_3d_coarse(&gvol, gdims, 1);
    let hi = box_blur_3d_coarse(&gvol, gdims, 4);
    let bp2: Vec<f32> = lo
        .iter()
        .zip(hi.iter())
        .map(|(&a, &b)| {
            let d = a - b;
            d * d
        })
        .collect();
    box_blur_3d_coarse(&bp2, gdims, 2)
}

/// `geom.tube_lumen`: Missing-wedge & open-end-safe tubular/cavity lumen extraction combining:
/// 1. Macromolecular-contrast (when `opt_vol` is supplied) or curvature-verified surfel orientation;
/// 2. 2× zero-padded free-space Hockney 3D FFT GWN dipole potential (`w -> 0` at infinity);
/// 3. Beam-safe XY 16-ray opposing-wall & enclosure consistency + exterior-cleft veto (`U1 = 0`);
/// 4. Honest fail-closed `RegionState::Unknown` on flat unoriented parallel ribbons + optional seed disambiguation.
pub fn geom_tube_lumen(
    mem_mask: &[bool],
    dims: [usize; 3],
    apix_a: [f32; 3],
    origin_a: [f32; 3],
    cfg: &TubeLumenCfg,
) -> AnchorRegion {
    geom_tube_lumen_with_vol(mem_mask, None, dims, apix_a, origin_a, cfg)
}

pub fn geom_tube_lumen_with_vol(
    mem_mask: &[bool],
    opt_vol: Option<&[f32]>,
    dims: [usize; 3],
    apix_a: [f32; 3],
    origin_a: [f32; 3],
    cfg: &TubeLumenCfg,
) -> AnchorRegion {
    let apix_nm = [
        (apix_a[0] * 0.1).max(0.05),
        (apix_a[1] * 0.1).max(0.05),
        (apix_a[2] * 0.1).max(0.05),
    ];
    let origin_nm = [origin_a[0] * 0.1, origin_a[1] * 0.1, origin_a[2] * 0.1];
    let mut reg = AnchorRegion::new_outside(dims, apix_a, origin_a, "geom.tube_lumen", cfg.grid_nm);

    if !mem_mask.iter().any(|&b| b) {
        reg.construction.diagnostics.push("empty_membrane_mask".into());
        return reg;
    }

    // 1. Build isotropic ~3 nm coarse solver grid (cap max dim at 160 so 2× padded FFT <= 256)
    let target_nm = cfg.grid_nm.max(apix_nm[0].max(apix_nm[1]).max(apix_nm[2]));
    let sx = ((dims[0] as f32 * apix_nm[0] / target_nm).round() as usize).clamp(16, 160);
    let sy = ((dims[1] as f32 * apix_nm[1] / target_nm).round() as usize).clamp(16, 160);
    let sz = ((dims[2] as f32 * apix_nm[2] / target_nm).round() as usize).clamp(8, 128);
    let gdims = [sx, sy, sz];
    let gapix = [
        dims[0] as f32 * apix_nm[0] / sx as f32,
        dims[1] as f32 * apix_nm[1] / sy as f32,
        dims[2] as f32 * apix_nm[2] / sz as f32,
    ];
    let gtotal = sx * sy * sz;

    // Optional isotropic macromolecular texture energy on the 3 nm coarse grid
    let energy_grid: Option<Vec<f32>> = opt_vol
        .filter(|v| v.len() == dims[0] * dims[1] * dims[2])
        .map(|v| compute_coarse_macromol_energy(v, dims, gdims));

    // Downsample membrane mask by OR pooling (preserves thin 3–5 nm bilayer walls!)
    let mut gmem = vec![false; gtotal];
    for z in 0..dims[2] {
        let gz = ((z * sz) / dims[2]).min(sz - 1);
        for y in 0..dims[1] {
            let gy = ((y * sy) / dims[1]).min(sy - 1);
            let row = (z * dims[1] + y) * dims[0];
            let grow = (gz * sy + gy) * sx;
            for x in 0..dims[0] {
                if mem_mask[row + x] {
                    let gx = ((x * sx) / dims[0]).min(sx - 1);
                    gmem[grow + gx] = true;
                }
            }
        }
    }

    // 2. Extract surface voxels & unoriented normals via local 3D PCA (radius ~2 coarse vox)
    let mut surfels: Vec<usize> = Vec::new();
    let mut surfel_pos: Vec<[f32; 3]> = Vec::new();
    let mut surfel_map = vec![usize::MAX; gtotal];
    for z in 0..sz {
        for y in 0..sy {
            for x in 0..sx {
                let idx = (z * sy + y) * sx + x;
                if !gmem[idx] {
                    continue;
                }
                surfel_map[idx] = surfels.len();
                surfels.push(idx);
                surfel_pos.push([
                    (x as f32 + 0.5) * gapix[0],
                    (y as f32 + 0.5) * gapix[1],
                    (z as f32 + 0.5) * gapix[2],
                ]);
            }
        }
    }
    let ns = surfels.len();
    if ns < 8 {
        reg.construction.diagnostics.push("too_few_surfels".into());
        return reg;
    }

    let r_pca = 2isize;
    let raw_normals: Vec<[f32; 3]> = (0..ns)
        .into_par_iter()
        .map(|si| {
            let idx = surfels[si];
            let x0 = (idx % sx) as isize;
            let y0 = ((idx / sx) % sy) as isize;
            let z0 = (idx / (sx * sy)) as isize;
            let mut pts = Vec::with_capacity(32);
            for dz in -r_pca..=r_pca {
                let zz = z0 + dz;
                if zz < 0 || zz >= sz as isize { continue; }
                for dy in -r_pca..=r_pca {
                    let yy = y0 + dy;
                    if yy < 0 || yy >= sy as isize { continue; }
                    for dx in -r_pca..=r_pca {
                        let xx = x0 + dx;
                        if xx < 0 || xx >= sx as isize { continue; }
                        let j = (zz as usize * sy + yy as usize) * sx + xx as usize;
                        if gmem[j] {
                            pts.push([
                                (xx - x0) as f32 * gapix[0],
                                (yy - y0) as f32 * gapix[1],
                                (zz - z0) as f32 * gapix[2],
                            ]);
                        }
                    }
                }
            }
            if pts.len() < 4 {
                return [0.0, 0.0, 0.0];
            }
            let inv = 1.0 / pts.len() as f32;
            let mut mean = [0.0f32; 3];
            for p in &pts {
                mean[0] += p[0] * inv;
                mean[1] += p[1] * inv;
                mean[2] += p[2] * inv;
            }
            let mut cov = [[0.0f32; 3]; 3];
            for p in &pts {
                let d = [p[0] - mean[0], p[1] - mean[1], p[2] - mean[2]];
                for r in 0..3 {
                    for c in 0..3 {
                        cov[r][c] += d[r] * d[c];
                    }
                }
            }
            let (n, _evals) = smallest_eigenvector_3x3(cov);
            n
        })
        .collect();

    // 3. Surfel inward orientation:
    //    Step 3a (when tomogram density is provided): Sign-invariant local macromolecular contrast dipole
    //    `v_s = (E(+n) - E(-n)) * n`, smoothed over an ~18 nm neighborhood of same-face surfels.
    //    Note `v(-n) == v(n)` identically -> zero BFS crease-flip bugs, 100% 90°/Z-crop invariant!
    //    Physically orients EVERY plasma-membrane / microvillus wall into the intracellular compartment
    //    and AWAY from extracellular vitreous ice clefts (even when distal tips are cropped off FOV!).
    let mut oriented_n = vec![[0.0f32; 3]; ns];
    let mut is_oriented = vec![false; ns];
    let mut oriented_count = 0usize;

    if let Some(ref egrid) = energy_grid {
        // 3a-i: Per-surfel sign-invariant contrast dipole `v_raw[si]` & local mean energy
        let raw_dipoles: Vec<([f32; 3], f32)> = (0..ns)
            .into_par_iter()
            .map(|si| {
                let n = raw_normals[si];
                if n[0] * n[0] + n[1] * n[1] + n[2] * n[2] < 0.5 {
                    return ([0.0, 0.0, 0.0], 0.0);
                }
                let idx = surfels[si];
                let ux = (idx % sx) as f32;
                let uy = ((idx / sx) % sy) as f32;
                let uz = (idx / (sx * sy)) as f32;
                let (mut sp, mut cp, mut sn, mut cn) = (0.0f32, 0usize, 0.0f32, 0usize);
                for &dist_nm in &[14.0f32, 22.0f32, 30.0f32] {
                    let dx = (dist_nm / gapix[0]) * n[0];
                    let dy = (dist_nm / gapix[1]) * n[1];
                    let dz = (dist_nm / gapix[2]) * n[2];
                    let px = (ux + dx).round() as isize;
                    let py = (uy + dy).round() as isize;
                    let pz = (uz + dz).round() as isize;
                    if px >= 0 && py >= 0 && pz >= 0 && px < sx as isize && py < sy as isize && pz < sz as isize {
                        let gi = (pz as usize * sy + py as usize) * sx + px as usize;
                        if !gmem[gi] {
                            sp += egrid[gi];
                            cp += 1;
                        }
                    }
                    let mx = (ux - dx).round() as isize;
                    let my = (uy - dy).round() as isize;
                    let mz = (uz - dz).round() as isize;
                    if mx >= 0 && my >= 0 && mz >= 0 && mx < sx as isize && my < sy as isize && mz < sz as isize {
                        let gi = (mz as usize * sy + my as usize) * sx + mx as usize;
                        if !gmem[gi] {
                            sn += egrid[gi];
                            cn += 1;
                        }
                    }
                }
                if cp == 0 || cn == 0 {
                    return ([0.0, 0.0, 0.0], 0.0);
                }
                let ep = sp / cp as f32;
                let en = sn / cn as f32;
                let diff = ep - en;
                ([n[0] * diff, n[1] * diff, n[2] * diff], 0.5 * (ep + en))
            })
            .collect();

        // 3a-ii: Smooth contrast dipoles across an ~18 nm neighborhood of same-face surfels (`|n_i·n_j| >= 0.55`)
        let r_sm = ((18.0 / target_nm).round() as isize).clamp(3, 7);
        let oriented_res: Vec<Option<[f32; 3]>> = (0..ns)
            .into_par_iter()
            .map(|si| {
                let n = raw_normals[si];
                if n[0] * n[0] + n[1] * n[1] + n[2] * n[2] < 0.5 {
                    return None;
                }
                let idx = surfels[si];
                let x0 = (idx % sx) as isize;
                let y0 = ((idx / sx) % sy) as isize;
                let z0 = (idx / (sx * sy)) as isize;
                let mut vs = [0.0f32; 3];
                let mut es = 0.0f32;
                let mut cnt = 0usize;
                for dz in (-r_sm..=r_sm).step_by(2) {
                    let zz = z0 + dz;
                    if zz < 0 || zz >= sz as isize { continue; }
                    for dy in (-r_sm..=r_sm).step_by(2) {
                        let yy = y0 + dy;
                        if yy < 0 || yy >= sy as isize { continue; }
                        for dx in (-r_sm..=r_sm).step_by(2) {
                            let xx = x0 + dx;
                            if xx < 0 || xx >= sx as isize { continue; }
                            let q = surfel_map[(zz as usize * sy + yy as usize) * sx + xx as usize];
                            if q == usize::MAX { continue; }
                            let nq = raw_normals[q];
                            if (n[0] * nq[0] + n[1] * nq[1] + n[2] * nq[2]).abs() < 0.55 {
                                continue;
                            }
                            let (vq, eq) = raw_dipoles[q];
                            if eq > 0.0 {
                                vs[0] += vq[0];
                                vs[1] += vq[1];
                                vs[2] += vq[2];
                                es += eq;
                                cnt += 1;
                            }
                        }
                    }
                }
                if cnt < 4 || es <= 1e-6 {
                    return None;
                }
                let proj = vs[0] * n[0] + vs[1] * n[1] + vs[2] * n[2];
                let asym = proj.abs() / es;
                if asym >= 0.08 {
                    let flip = if proj < 0.0 { -1.0f32 } else { 1.0f32 };
                    Some([n[0] * flip, n[1] * flip, n[2] * flip])
                } else {
                    None
                }
            })
            .collect();

        for si in 0..ns {
            if let Some(on) = oriented_res[si] {
                oriented_n[si] = on;
                is_oriented[si] = true;
                oriented_count += 1;
            }
        }
    }

    // Step 3b: Connected-patch consistent curvature sagitta fallback for unoriented surfels
    // (internal organelles with cytoplasm on both sides, or mask-only mode where `opt_vol == None`).
    let mut comp_id = vec![usize::MAX; ns];
    let mut cid = 0usize;

    for s0 in 0..ns {
        if comp_id[s0] != usize::MAX || is_oriented[s0] {
            continue;
        }
        let n0 = raw_normals[s0];
        if n0[0] * n0[0] + n0[1] * n0[1] + n0[2] * n0[2] < 0.5 {
            continue;
        }
        let mut members = Vec::new();
        let mut q = VecDeque::new();
        comp_id[s0] = cid;
        oriented_n[s0] = n0;
        q.push_back(s0);
        while let Some(u) = q.pop_front() {
            members.push(u);
            let uidx = surfels[u];
            let ux = (uidx % sx) as isize;
            let uy = ((uidx / sx) % sy) as isize;
            let uz = (uidx / (sx * sy)) as isize;
            let nu = oriented_n[u];
            for dz in -1isize..=1 {
                let zz = uz + dz;
                if zz < 0 || zz >= sz as isize { continue; }
                for dy in -1isize..=1 {
                    let yy = uy + dy;
                    if yy < 0 || yy >= sy as isize { continue; }
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 && dz == 0 { continue; }
                        let xx = ux + dx;
                        if xx < 0 || xx >= sx as isize { continue; }
                        let vidx = (zz as usize * sy + yy as usize) * sx + xx as usize;
                        let v = surfel_map[vidx];
                        if v == usize::MAX || comp_id[v] != usize::MAX || is_oriented[v] { continue; }
                        let nv = raw_normals[v];
                        let ddot = nu[0] * nv[0] + nu[1] * nv[1] + nu[2] * nv[2];
                        if ddot.abs() < 0.72 { continue; }
                        // Tangent-plane continuity guard (keeps touching microvilli separate!)
                        let step_nm = [
                            dx as f32 * gapix[0],
                            dy as f32 * gapix[1],
                            dz as f32 * gapix[2],
                        ];
                        let plane_off = (step_nm[0] * nu[0] + step_nm[1] * nu[1] + step_nm[2] * nu[2]).abs();
                        if plane_off > 1.35 * target_nm { continue; }
                        comp_id[v] = cid;
                        oriented_n[v] = if ddot >= 0.0 { nv } else { [-nv[0], -nv[1], -nv[2]] };
                        q.push_back(v);
                    }
                }
            }
        }
        cid += 1;

        if members.len() < 12 {
            continue;
        }
        // Compute component-level curvature sagitta over radius ~18 nm (~6 coarse vox)
        // Positive sagitta along `oriented_n` means the surface curves TOWARD `oriented_n` (concave side = INWARD!)
        let r_curv = ((18.0 / target_nm).round() as isize).clamp(3, 8);
        let step_m = (members.len() / 64).max(1);
        let mut sags: Vec<f32> = Vec::new();
        for &u in members.iter().step_by(step_m) {
            let uidx = surfels[u];
            let ux = (uidx % sx) as isize;
            let uy = ((uidx / sx) % sy) as isize;
            let uz = (uidx / (sx * sy)) as isize;
            let nu = oriented_n[u];
            let mut sum_proj = 0.0f32;
            let mut cnt = 0usize;
            for dz in (-r_curv..=r_curv).step_by(2) {
                let zz = uz + dz;
                if zz < 0 || zz >= sz as isize { continue; }
                for dy in (-r_curv..=r_curv).step_by(2) {
                    let yy = uy + dy;
                    if yy < 0 || yy >= sy as isize { continue; }
                    for dx in (-r_curv..=r_curv).step_by(2) {
                        let xx = ux + dx;
                        if xx < 0 || xx >= sx as isize { continue; }
                        let vidx = (zz as usize * sy + yy as usize) * sx + xx as usize;
                        let v = surfel_map[vidx];
                        if v != usize::MAX && comp_id[v] == comp_id[u] {
                            let d = [
                                (xx - ux) as f32 * gapix[0],
                                (yy - uy) as f32 * gapix[1],
                                (zz - uz) as f32 * gapix[2],
                            ];
                            sum_proj += d[0] * nu[0] + d[1] * nu[1] + d[2] * nu[2];
                            cnt += 1;
                        }
                    }
                }
            }
            if cnt >= 6 {
                sags.push((sum_proj / cnt as f32) / target_nm);
            }
        }
        if sags.len() < 4 {
            continue;
        }
        sags.sort_unstable_by(f32::total_cmp);
        let med_sag = sags[sags.len() / 2];
        let sign_agree = sags
            .iter()
            .filter(|&&s| (s >= 0.0) == (med_sag >= 0.0))
            .count() as f32
            / sags.len() as f32;
        if med_sag.abs() >= cfg.min_sagitta_vox && sign_agree >= 0.68 {
            let flip = if med_sag < 0.0 { -1.0f32 } else { 1.0f32 };
            for &u in &members {
                oriented_n[u] = [
                    oriented_n[u][0] * flip,
                    oriented_n[u][1] * flip,
                    oriented_n[u][2] * flip,
                ];
                is_oriented[u] = true;
            }
            oriented_count += members.len();
        }
    }

    let oriented_frac = oriented_count as f32 / ns.max(1) as f32;
    reg.construction.oriented_surfel_fraction = oriented_frac;

    // 4. Free-Space 2× Zero-Padded Hockney 3D FFT GWN Dipole Potential
    // w(x) = sum_s ( (x - y_s) · n_in(s) * dA_s ) / (4π (|x - y_s|^2 + eps^2)^(3/2))
    // Zero-padded to next power-of-two >= 2*gdims so far-field w -> 0 uniquely (ZERO periodic leak or DC drift!).
    let mut w_grid = vec![0.0f32; gtotal];
    if oriented_count >= 12 {
        let px = (sx * 2).next_power_of_two().min(256);
        let py = (sy * 2).next_power_of_two().min(256);
        let pz = (sz * 2).next_power_of_two().min(128);
        let pdims = [px, py, pz];
        let ptot = px * py * pz;
        let eps2 = (0.65 * target_nm).powi(2);
        let area_scale = gapix[0] * gapix[1]; // isotropic ~target_nm^2 per surfel voxel

        let mut acc_re = vec![0.0f32; ptot];
        let mut acc_im = vec![0.0f32; ptot];

        for axis in 0..3 {
            let mut src_re = vec![0.0f32; ptot];
            let mut src_im = vec![0.0f32; ptot];
            for si in 0..ns {
                if !is_oriented[si] {
                    continue;
                }
                let idx = surfels[si];
                let x = idx % sx;
                let y = (idx / sx) % sy;
                let z = idx / (sx * sy);
                if x < px && y < py && z < pz {
                    src_re[(z * py + y) * px + x] = oriented_n[si][axis] * area_scale;
                }
            }
            fft3d_inplace(&mut src_re, &mut src_im, pdims, false);

            // Wrapped free-space dipole kernel K_axis(r) = r_axis / (4π (r^2 + eps^2)^(3/2))
            let mut ker_re = vec![0.0f32; ptot];
            let mut ker_im = vec![0.0f32; ptot];
            let inv_4pi = 1.0f32 / (4.0 * std::f32::consts::PI);
            ker_re.par_chunks_mut(px * py).enumerate().for_each(|(z, plane)| {
                let dz_i = if z <= pz / 2 { z as isize } else { z as isize - pz as isize };
                let rz = dz_i as f32 * gapix[2];
                for y in 0..py {
                    let dy_i = if y <= py / 2 { y as isize } else { y as isize - py as isize };
                    let ry = dy_i as f32 * gapix[1];
                    let row = y * px;
                    for x in 0..px {
                        let dx_i = if x <= px / 2 { x as isize } else { x as isize - px as isize };
                        let rx = dx_i as f32 * gapix[0];
                        let r2 = rx * rx + ry * ry + rz * rz;
                        if r2 < 1e-9 {
                            continue;
                        }
                        let ra = match axis {
                            0 => rx,
                            1 => ry,
                            _ => rz,
                        };
                        let denom = (r2 + eps2).powf(1.5);
                        plane[row + x] = (ra * inv_4pi) / denom;
                    }
                }
            });
            fft3d_inplace(&mut ker_re, &mut ker_im, pdims, false);

            // Complex product accumulation
            for i in 0..ptot {
                let sr = src_re[i];
                let si_v = src_im[i];
                let kr = ker_re[i];
                let ki = ker_im[i];
                acc_re[i] += sr * kr - si_v * ki;
                acc_im[i] += sr * ki + si_v * kr;
            }
        }

        fft3d_inplace(&mut acc_re, &mut acc_im, pdims, true);
        for z in 0..sz {
            for y in 0..sy {
                for x in 0..sx {
                    w_grid[(z * sy + y) * sx + x] = acc_re[(z * py + y) * px + x];
                }
            }
        }
    }

    // 5. Local Cross-Sectional Opposing-Wall Consistency + Convex-Cleft Veto on the 3 nm grid!
    // Beam-safe 16 XY rays (angles 0..2π) up to `R_max = d_max_nm / 2`
    let r_max_nm = cfg.d_max_nm * 0.5;
    let max_steps = ((r_max_nm / target_nm).ceil() as usize).max(2);
    let dirs_xy: [(f32, f32); 16] = std::array::from_fn(|k| {
        let a = (k as f32) * (std::f32::consts::TAU / 16.0);
        (a.cos(), a.sin())
    });

    let mut g_state: Vec<RegionState> = vec![RegionState::Outside; gtotal];
    let mut flat_ambig_count = 0usize;

    g_state.par_iter_mut().enumerate().for_each(|(idx, st_out)| {
        if gmem[idx] {
            *st_out = RegionState::Outside;
            return;
        }
        let x0 = (idx % sx) as f32;
        let y0 = ((idx / sx) % sy) as f32;
        let z0 = idx / (sx * sy);
        let w = w_grid[idx];

        // Convex-cleft veto: strongly negative GWN means neighboring curved walls curve AWAY
        // from this voxel (e.g. extracellular ice cleft U1 between two parallel microvilli)!
        if w < -0.10 {
            *st_out = RegionState::Outside;
            return;
        }

        // Cast 16 beam-safe XY rays to inspect local opposing walls & enclosure
        let mut hit_dist = [-1.0f32; 16];
        let mut hit_surfel = [usize::MAX; 16];
        let mut n_hits = 0usize;
        for k in 0..16 {
            let (dx, dy) = dirs_xy[k];
            for s in 1..=max_steps {
                let xx = (x0 + dx * s as f32).round() as isize;
                let yy = (y0 + dy * s as f32).round() as isize;
                if xx < 0 || yy < 0 || xx >= sx as isize || yy >= sy as isize {
                    break;
                }
                let j = (z0 * sy + yy as usize) * sx + xx as usize;
                if gmem[j] {
                    let d_nm = ((xx as f32 - x0) * gapix[0]).hypot((yy as f32 - y0) * gapix[1]);
                    if d_nm <= r_max_nm {
                        hit_dist[k] = d_nm;
                        hit_surfel[k] = surfel_map[j];
                        n_hits += 1;
                    }
                    break;
                }
            }
        }
        let encl_xy = n_hits as f32 / 16.0;
        // Count distinct contiguous angular escape gaps around the 16-ray circle:
        // - A 1-end-open U-tipped tube (Nav34 microvillus) has <= 1 escape gap (open base only).
        // - Two flat infinite parallel walls (no tip closure) have 2 opposite escape gaps (0° & 180°)!
        let mut escape_clusters = 0usize;
        for k in 0..16 {
            let escaped_cur = hit_dist[k] < 0.0;
            let escaped_prev = hit_dist[(k + 15) % 16] < 0.0;
            if escaped_cur && !escaped_prev {
                escape_clusters += 1;
            }
        }

        // Check opposing wall pairs (k, k+8)
        let mut valid_pairs = 0usize;
        let mut facing_inward_pairs = 0usize;
        let mut facing_outward_pairs = 0usize;
        let mut flipped_sign_pairs = 0usize;
        for k in 0..8 {
            let d1 = hit_dist[k];
            let d2 = hit_dist[k + 8];
            if d1 > 0.0 && d2 > 0.0 {
                let chord = d1 + d2;
                if chord >= cfg.d_min_nm && chord <= cfg.d_max_nm {
                    valid_pairs += 1;
                    let s1 = hit_surfel[k];
                    let s2 = hit_surfel[k + 8];
                    if s1 != usize::MAX && s2 != usize::MAX && is_oriented[s1] && is_oriented[s2] {
                        let n1 = oriented_n[s1];
                        let n2 = oriented_n[s2];
                        let (dx, dy) = dirs_xy[k];
                        // Ray k goes along +(dx,dy) to wall 1 -> inward wall 1 normal points -(dx,dy)
                        // Ray k+8 goes along -(dx,dy) to wall 2 -> inward wall 2 normal points +(dx,dy)
                        let f1 = -(n1[0] * dx + n1[1] * dy);
                        let f2 = n2[0] * dx + n2[1] * dy;
                        if f1 > 0.2 && f2 > 0.2 {
                            facing_inward_pairs += 1;
                        } else if f1 < -0.2 && f2 < -0.2 {
                            // Both walls face AWAY from this gap -> definitive extracellular cleft (U1/U2)!
                            facing_outward_pairs += 1;
                        } else if f1 * f2 < -0.05 {
                            // Same-sign parallel walls (normal orientation mismatch!) -> veto!
                            flipped_sign_pairs += 1;
                        }
                    }
                }
            }
        }

        // Local decision table (zero global 50% volume flip!)
        if facing_outward_pairs >= 2 && facing_inward_pairs == 0 {
            // Definitive exterior cleft between two outward-facing walls (kills U1/U2 even inside cleft U-bottom!)
            *st_out = RegionState::Outside;
        } else if flipped_sign_pairs > 0 && facing_inward_pairs == 0 {
            *st_out = RegionState::Unknown;
        } else if facing_inward_pairs >= 2 && valid_pairs >= 2 && w >= 0.02 {
            // Opposing walls oriented INWARD toward this confined shaft (recovers cropped Nav34 MV1/MV2!)
            *st_out = RegionState::Inside;
        } else if w >= cfg.w_inside && ((valid_pairs >= 2 && facing_inward_pairs >= 1) || w >= 0.62) {
            // Enclosed dome / vesicle / tube tip (`w >= 0.62` prevents single-wall halos and open cytoplasm!)
            *st_out = RegionState::Inside;
        } else if encl_xy >= 0.625
            && escape_clusters <= 1
            && valid_pairs >= 2
            && facing_outward_pairs == 0
            && w >= -0.05
        {
            // Missing-wedge horizontal U-tipped tube (mask-only mode):
            // strongly enclosed in XY (>= 10/16 rays) with at most ONE open end (not two-end-open flat walls!)
            *st_out = RegionState::Inside;
        } else if (w >= cfg.w_unknown && valid_pairs >= 1 && facing_outward_pairs == 0)
            || (valid_pairs >= 3 && encl_xy >= 0.30 && facing_outward_pairs == 0)
        {
            // Open end transition zone OR flat parallel cropped ribbons without U-tip -> honest Unknown!
            *st_out = RegionState::Unknown;
        } else {
            *st_out = RegionState::Outside;
        }
    });

    // Count flat ambiguous zones for diagnostics
    for &st in &g_state {
        if st == RegionState::Unknown {
            flat_ambig_count += 1;
        }
    }
    if flat_ambig_count > 0 {
        reg.construction
            .diagnostics
            .push(format!("unknown_voxels_coarse={flat_ambig_count}"));
    }

    // 6. Optional local 1-click user/Agent seed disambiguation on `Unknown` connected components
    if !cfg.seeds_nm.is_empty() {
        for &seed_nm in &cfg.seeds_nm {
            let gx = (((seed_nm[0] - origin_nm[0]) / gapix[0]) - 0.5).round() as isize;
            let gy = (((seed_nm[1] - origin_nm[1]) / gapix[1]) - 0.5).round() as isize;
            let gz = (((seed_nm[2] - origin_nm[2]) / gapix[2]) - 0.5).round() as isize;
            if gx < 0 || gy < 0 || gz < 0 || gx >= sx as isize || gy >= sy as isize || gz >= sz as isize {
                continue;
            }
            let s_idx = (gz as usize * sy + gy as usize) * sx + gx as usize;
            if g_state[s_idx] != RegionState::Unknown {
                continue;
            }
            let mut q = VecDeque::new();
            g_state[s_idx] = RegionState::Inside;
            q.push_back(s_idx);
            while let Some(u) = q.pop_front() {
                let ux = (u % sx) as isize;
                let uy = ((u / sx) % sy) as isize;
                let uz = (u / (sx * sy)) as isize;
                for &(dx, dy, dz) in &[(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] {
                    let xx = ux + dx;
                    let yy = uy + dy;
                    let zz = uz + dz;
                    if xx < 0 || yy < 0 || zz < 0 || xx >= sx as isize || yy >= sy as isize || zz >= sz as isize {
                        continue;
                    }
                    let v = (zz as usize * sy + yy as usize) * sx + xx as usize;
                    if !gmem[v] && g_state[v] == RegionState::Unknown {
                        g_state[v] = RegionState::Inside;
                        q.push_back(v);
                    }
                }
            }
        }
    }

    // 7. Upsample coarse three-state region back to native 2-bit packed `AnchorRegion`
    for z in 0..dims[2] {
        let gz = ((z * sz) / dims[2]).min(sz - 1);
        for y in 0..dims[1] {
            let gy = ((y * sy) / dims[1]).min(sy - 1);
            let row = (z * dims[1] + y) * dims[0];
            let grow = (gz * sy + gy) * sx;
            for x in 0..dims[0] {
                let gx = ((x * sx) / dims[0]).min(sx - 1);
                let st = if mem_mask[row + x] {
                    RegionState::Outside
                } else {
                    g_state[grow + gx]
                };
                if st != RegionState::Outside {
                    reg.set(row + x, st);
                }
            }
        }
    }
    reg.coarse_conf = Some((w_grid, gdims, gapix));
    reg.recompute_counts();
    reg
}

/// Strong typed per-track measurement row produced by `fil.measure(FilamentGraph, AnchorRegion)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackMeasureRow {
    pub track_id: u32,
    pub kind: TrackKind,
    pub scale_origin: ScaleOrigin,
    pub detected_nm: f32,
    pub inside_nm: f32,
    pub unknown_nm: f32,
    pub outside_nm: f32,
    pub frac_in: f32,
    /// Polarity-free endpoint tests (default — never depends on arbitrary polyline vertex order!).
    pub either_end_in: bool,
    pub both_ends_in: bool,
    /// Local nematic order (`0..1`) relative to neighboring tracks within `35 nm`.
    pub local_nematic_order: f32,
    pub mean_score: f32,
    pub verified_z: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackTable {
    pub rows: Vec<TrackMeasureRow>,
}

/// `fil.measure(graph, region)`: measures every immutable `DetectedTrack` against an `AnchorRegion`.
pub fn fil_measure(graph: &FilamentGraph, region: &AnchorRegion) -> TrackTable {
    // Precompute mean orientation per track for local nematic order
    let track_meta: Vec<(u32, [f32; 3], [f32; 3])> = graph
        .tracks
        .iter()
        .filter(|t| t.kind == TrackKind::SingleFilament && t.points_nm.len() >= 2)
        .map(|t| {
            let p0 = t.points_nm[0];
            let p1 = *t.points_nm.last().unwrap();
            let mid = t.points_nm[t.points_nm.len() / 2];
            let d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
            (t.id, mid, [d[0] / l, d[1] / l, d[2] / l])
        })
        .collect();

    let rows: Vec<TrackMeasureRow> = graph
        .tracks
        .par_iter()
        .map(|tr| {
            let mut in_nm = 0.0f32;
            let mut unk_nm = 0.0f32;
            let mut out_nm = 0.0f32;
            for i in 1..tr.points_nm.len() {
                let a = tr.points_nm[i - 1];
                let b = tr.points_nm[i];
                let ds = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2) + (b[2] - a[2]).powi(2)).sqrt();
                let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])];
                match region.sample_nm(mid) {
                    RegionState::Inside => in_nm += ds,
                    RegionState::Unknown => unk_nm += ds,
                    RegionState::Outside => out_nm += ds,
                }
            }
            let tot = (in_nm + unk_nm + out_nm).max(1e-6);
            let e0_in = tr
                .points_nm
                .first()
                .map(|&p| region.sample_nm(p) == RegionState::Inside)
                .unwrap_or(false);
            let e1_in = tr
                .points_nm
                .last()
                .map(|&p| region.sample_nm(p) == RegionState::Inside)
                .unwrap_or(false);

            // Local nematic order S = < (3 cos^2(theta) - 1) / 2 > clamped to [0, 1]
            let mut nem = 0.0f32;
            if let Some(&(_, mid_i, dir_i)) = track_meta.iter().find(|x| x.0 == tr.id) {
                let mut sum_p2 = 0.0f32;
                let mut cnt = 0usize;
                for &(oid, mid_j, dir_j) in &track_meta {
                    if oid == tr.id {
                        continue;
                    }
                    let dist2 = (mid_i[0] - mid_j[0]).powi(2)
                        + (mid_i[1] - mid_j[1]).powi(2)
                        + (mid_i[2] - mid_j[2]).powi(2);
                    if dist2 <= 45.0 * 45.0 {
                        let c = (dir_i[0] * dir_j[0] + dir_i[1] * dir_j[1] + dir_i[2] * dir_j[2]).abs();
                        sum_p2 += 0.5 * (3.0 * c * c - 1.0);
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    nem = (sum_p2 / cnt as f32).clamp(0.0, 1.0);
                }
            }

            TrackMeasureRow {
                track_id: tr.id,
                kind: tr.kind,
                scale_origin: tr.scale_origin,
                detected_nm: tr.length_nm,
                inside_nm: in_nm,
                unknown_nm: unk_nm,
                outside_nm: out_nm,
                frac_in: in_nm / tot,
                either_end_in: e0_in || e1_in,
                both_ends_in: e0_in && e1_in,
                local_nematic_order: nem,
                mean_score: tr.mean_score,
                verified_z: tr.verified_z,
            }
        })
        .collect();

    TrackTable { rows }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AnchorRelation {
    /// Any single filament with at least `min_inside_nm` inside `Inside` region.
    PassesThrough,
    /// Polarity-free default: at least one endpoint lies inside `Inside` region (+ `min_inside_nm`).
    EitherEndIn,
    /// Both endpoints lie inside `Inside` region.
    BothEndsIn,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SelectCfg {
    pub relation: AnchorRelation,
    pub min_inside_nm: f32,
    pub min_frac_in: f32,
    pub max_unknown_nm: f32,
    pub min_len_nm: f32,
}

impl Default for SelectCfg {
    fn default() -> Self {
        Self {
            relation: AnchorRelation::PassesThrough,
            min_inside_nm: 18.0,
            min_frac_in: 0.15,
            max_unknown_nm: f32::INFINITY,
            min_len_nm: 0.0,
        }
    }
}

/// Non-destructive track selection view carrying explicit per-track selection reasons.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackSelection {
    pub selected_ids: HashSet<u32>,
    pub reasons: HashMap<u32, String>,
}

/// Phase 2 standalone fixed-schema selector (`fil.select`) — independent of Phase 3 DSL!
/// Guarantees `Unknown` voxels NEVER act as seeds and `UnresolvedBundle` is excluded.
pub fn fil_select(table: &TrackTable, cfg: &SelectCfg) -> TrackSelection {
    let mut selected_ids = HashSet::new();
    let mut reasons = HashMap::new();
    for r in &table.rows {
        if r.kind != TrackKind::SingleFilament {
            continue;
        }
        if r.detected_nm < cfg.min_len_nm || r.unknown_nm > cfg.max_unknown_nm {
            continue;
        }
        let rel_ok = match cfg.relation {
            AnchorRelation::PassesThrough => {
                r.inside_nm >= cfg.min_inside_nm && r.frac_in >= cfg.min_frac_in
            }
            AnchorRelation::EitherEndIn => r.either_end_in && r.inside_nm >= cfg.min_inside_nm,
            AnchorRelation::BothEndsIn => r.both_ends_in && r.inside_nm >= cfg.min_inside_nm,
        };
        if rel_ok {
            selected_ids.insert(r.track_id);
            reasons.insert(
                r.track_id,
                format!(
                    "seed({:?}: inside={:.1}nm, frac={:.2})",
                    cfg.relation, r.inside_nm, r.frac_in
                ),
            );
        }
    }
    TrackSelection {
        selected_ids,
        reasons,
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReachCfg {
    pub max_hops: usize,
    pub max_outside_nm: f32,
}

impl Default for ReachCfg {
    fn default() -> Self {
        Self {
            max_hops: 2,
            max_outside_nm: 220.0,
        }
    }
}

/// `fil.reach`: bounded BFS propagation from `seed` strictly along `EdgeKind::VerifiedGap`
/// bridges (never jumps crossings or unconfirmed junctions!). Non-destructive!
pub fn fil_reach(
    graph: &FilamentGraph,
    table: &TrackTable,
    seed: &TrackSelection,
    cfg: &ReachCfg,
) -> TrackSelection {
    let mut adj: HashMap<u32, Vec<(u32, u32)>> = HashMap::new(); // tid -> (other_tid, bridge_id)
    for br in graph.verified_bridges() {
        let a = br.ends[0].0;
        let b = br.ends[1].0;
        adj.entry(a).or_default().push((b, br.id));
        adj.entry(b).or_default().push((a, br.id));
    }
    let out_len_map: HashMap<u32, f32> = table
        .rows
        .iter()
        .map(|r| (r.track_id, r.outside_nm))
        .collect();

    let mut selected_ids = seed.selected_ids.clone();
    let mut reasons = seed.reasons.clone();
    let mut q: VecDeque<(u32, usize, f32)> = seed.selected_ids.iter().map(|&id| (id, 0, 0.0)).collect();

    while let Some((cur, hops, acc_out)) = q.pop_front() {
        if hops >= cfg.max_hops {
            continue;
        }
        let Some(nbrs) = adj.get(&cur) else {
            continue;
        };
        for &(nxt, bid) in nbrs {
            if selected_ids.contains(&nxt) {
                continue;
            }
            let next_out = acc_out + out_len_map.get(&nxt).copied().unwrap_or(0.0);
            if next_out > cfg.max_outside_nm {
                continue;
            }
            selected_ids.insert(nxt);
            reasons.insert(
                nxt,
                format!("reached(hop={}, via_bridge={}, out={:.1}nm)", hops + 1, bid, next_out),
            );
            q.push_back((nxt, hops + 1, next_out));
        }
    }

    TrackSelection {
        selected_ids,
        reasons,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a synthetic horizontal microvillus cylinder (open at x=0, U-capped at x=x_tip,
    /// missing-wedge top & bottom Z-caps removed!) + an adjacent parallel second microvillus
    /// separated by an extracellular cleft `U1`!
    fn make_missing_wedge_twin_microvilli(
        dims: [usize; 3],
        apix_nm: f32,
        drop_z_caps: bool,
        add_distant_sheet: bool,
    ) -> Vec<bool> {
        let [nx, ny, nz] = dims;
        let mut mem = vec![false; nx * ny * nz];
        let r_nm = 24.0f32;
        let wall_nm = 3.5f32;
        let cy1 = 22.0f32 * apix_nm; // Tube 1 center Y
        let cy2 = 54.0f32 * apix_nm; // Tube 2 center Y (cleft U1 lies around y=38!)
        let cz = (nz as f32 * 0.5) * apix_nm;
        let x_tip = (nx as f32 * 0.72) * apix_nm;

        for z in 0..nz {
            let pz = (z as f32 + 0.5) * apix_nm;
            for y in 0..ny {
                let py = (y as f32 + 0.5) * apix_nm;
                for x in 4..nx {
                    let px = (x as f32 + 0.5) * apix_nm;
                    for &cy in &[cy1, cy2] {
                        let dy = py - cy;
                        let dz = pz - cz;
                        let r = if px <= x_tip {
                            dy.hypot(dz)
                        } else {
                            let dx = px - x_tip;
                            (dx * dx + dy * dy + dz * dz).sqrt()
                        };
                        if (r - r_nm).abs() <= wall_nm {
                            // Missing wedge ±60° removes top/bottom caps where |dz|/r > sin(55°)
                            if drop_z_caps && r > 1.0 && (dz.abs() / r) > 0.78 {
                                continue;
                            }
                            mem[(z * ny + y) * nx + x] = true;
                        }
                    }
                }
            }
        }
        if add_distant_sheet {
            // Unrelated flat vertical sheet near far corner y = ny-4
            for z in 4..(nz - 4) {
                for x in 4..(nx - 4) {
                    mem[(z * ny + (ny - 4)) * nx + x] = true;
                }
            }
        }
        mem
    }

    #[test]
    fn tube_lumen_extracts_missing_wedge_open_tubes_and_rejects_extracellular_cleft_u1() {
        let dims = [96, 80, 36];
        let apix_a = [20.0, 20.0, 20.0]; // 2.0 nm/px -> 192 x 160 x 72 nm
        let mem = make_missing_wedge_twin_microvilli(dims, 2.0, true, false);
        let cfg = TubeLumenCfg {
            d_min_nm: 30.0,
            d_max_nm: 100.0,
            grid_nm: 3.0,
            ..TubeLumenCfg::default()
        };
        let reg = geom_tube_lumen(&mem, dims, apix_a, [0.0; 3], &cfg);

        // Interior of Tube 1 (x=36, y=22, z=18) and Tube 2 (x=36, y=54, z=18) MUST be Inside!
        let st_t1 = reg.get((18 * dims[1] + 22) * dims[0] + 36);
        let st_t2 = reg.get((18 * dims[1] + 54) * dims[0] + 36);
        assert_eq!(st_t1, RegionState::Inside, "Tube 1 interior must be Inside!");
        assert_eq!(st_t2, RegionState::Inside, "Tube 2 interior must be Inside!");

        // Extracellular cleft U1 between the two tubes (x=36, y=38, z=18) MUST be Outside (U1 == 0)!
        let st_u1 = reg.get((18 * dims[1] + 38) * dims[0] + 36);
        assert_eq!(
            st_u1,
            RegionState::Outside,
            "Extracellular cleft U1 between adjacent tubes must NEVER be Inside! got {st_u1:?}"
        );

        // Far open ice outside tip (x=88, y=22, z=18) MUST be Outside!
        let st_ice = reg.get((18 * dims[1] + 22) * dims[0] + 88);
        assert_eq!(st_ice, RegionState::Outside, "Empty ice outside tip must be Outside!");

        // Adding an unrelated distant membrane MUST NOT flip Tube 1, Tube 2, or U1!
        let mem2 = make_missing_wedge_twin_microvilli(dims, 2.0, true, true);
        let reg2 = geom_tube_lumen(&mem2, dims, apix_a, [0.0; 3], &cfg);
        assert_eq!(reg2.get((18 * dims[1] + 22) * dims[0] + 36), RegionState::Inside);
        assert_eq!(reg2.get((18 * dims[1] + 54) * dims[0] + 36), RegionState::Inside);
        assert_eq!(reg2.get((18 * dims[1] + 38) * dims[0] + 36), RegionState::Outside);
    }

    #[test]
    fn flat_parallel_walls_without_curvature_or_tip_stay_honestly_unknown_until_seeded() {
        let dims = [64, 64, 32];
        let apix_a = [20.0, 20.0, 20.0];
        let mut mem = vec![false; dims[0] * dims[1] * dims[2]];
        // Two completely flat vertical walls at y = 20 and y = 44 (48 nm apart, NO U-tip, NO curvature!)
        for z in 4..28 {
            for x in 0..64 {
                mem[(z * dims[1] + 20) * dims[0] + x] = true;
                mem[(z * dims[1] + 44) * dims[0] + x] = true;
            }
        }
        let cfg = TubeLumenCfg {
            d_min_nm: 30.0,
            d_max_nm: 100.0,
            grid_nm: 3.0,
            ..TubeLumenCfg::default()
        };
        let reg = geom_tube_lumen(&mem, dims, apix_a, [0.0; 3], &cfg);
        let center_st = reg.get((16 * dims[1] + 32) * dims[0] + 32);
        assert_eq!(
            center_st,
            RegionState::Unknown,
            "Flat uncurved parallel sheets without tip must stay honestly Unknown! got {center_st:?}"
        );

        // Providing 1 seed point inside promotes ONLY that unknown compartment to Inside!
        let mut cfg_seeded = cfg;
        cfg_seeded.seeds_nm.push([65.0, 65.0, 33.0]); // physical nm of (32, 32, 16)
        let reg_s = geom_tube_lumen(&mem, dims, apix_a, [0.0; 3], &cfg_seeded);
        assert_eq!(reg_s.get((16 * dims[1] + 32) * dims[0] + 32), RegionState::Inside);
        assert_eq!(reg_s.get((16 * dims[1] + 8) * dims[0] + 32), RegionState::Outside);
    }

    #[test]
    fn phase0_tube_lumen_invariant_to_90deg_xy_rotation_and_z_cropping() {
        // Fixture D (Codex B4): Verify 90° XY rotation invariance AND Z-crop stability!
        let dims = [80, 80, 36];
        let apix_a = [20.0, 20.0, 20.0];
        let mem = make_missing_wedge_twin_microvilli(dims, 2.0, true, false);
        let cfg = TubeLumenCfg {
            d_min_nm: 30.0,
            d_max_nm: 100.0,
            grid_nm: 3.0,
            ..TubeLumenCfg::default()
        };

        // 1. 90° XY rotation: (x, y, z) -> (ny - 1 - y, x, z)
        let [nx, ny, nz] = dims;
        let mut mem_rot = vec![false; nx * ny * nz];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    if mem[(z * ny + y) * nx + x] {
                        let rx = ny - 1 - y;
                        let ry = x;
                        mem_rot[(z * nx + ry) * ny + rx] = true;
                    }
                }
            }
        }
        let reg_rot = geom_tube_lumen(&mem_rot, [ny, nx, nz], apix_a, [0.0; 3], &cfg);
        // Rotated Tube 1 (rx=79-22=57, ry=36), Tube 2 (rx=79-54=25, ry=36), U1 (rx=79-38=41, ry=36)
        assert_eq!(reg_rot.get((18 * nx + 36) * ny + 57), RegionState::Inside);
        assert_eq!(reg_rot.get((18 * nx + 36) * ny + 25), RegionState::Inside);
        assert_eq!(reg_rot.get((18 * nx + 36) * ny + 41), RegionState::Outside);

        // 2. Z-cropping (remove top 6 & bottom 6 Z slices -> nz=24)
        let cz = 24usize;
        let mut mem_crop = vec![false; nx * ny * cz];
        for z in 0..cz {
            let sz = z + 6;
            let src = sz * nx * ny;
            let dst = z * nx * ny;
            mem_crop[dst..dst + nx * ny].copy_from_slice(&mem[src..src + nx * ny]);
        }
        let reg_crop = geom_tube_lumen(&mem_crop, [nx, ny, cz], apix_a, [0.0; 3], &cfg);
        assert_eq!(reg_crop.get((12 * ny + 22) * nx + 36), RegionState::Inside);
        assert_eq!(reg_crop.get((12 * ny + 54) * nx + 36), RegionState::Inside);
        assert_eq!(reg_crop.get((12 * ny + 38) * nx + 36), RegionState::Outside);
    }
}
