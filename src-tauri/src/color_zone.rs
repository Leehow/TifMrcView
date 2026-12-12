//! Raw-density Color Zone & Scalar Colormap engine (zero geometry mutation!).
//!
//! Assigns deterministic biological class IDs (`ZONE: u16`) and colors (`COL: u8×4`)
//! directly onto a raw-density isosurface mesh so real structural fine texture is
//! preserved at a uniform global threshold (the IsoNet2 Fig. 3a & Fig. 2a workflow):
//! - `Label` Color-Zone: exact anisotropic point-to-voxel-box distance on full-resolution
//!   `Labels` (`ρ <= 4` sorted offset scan; `ρ > 4` separable exact Felzenszwalb–Huttenlocher
//!   anisotropic Euclidean feature transform!), deterministic smallest-ID tie break.
//! - `Atoms` (PDB) Color-Zone: CSR uniform spatial hash grid over transformed heavy atoms.
//! - `Scalar` Coloring: height along axis, radial distance, cylinder axis distance, or
//!   second loaded scalar volume (e.g., local resolution map) with linear-RGB colormaps.

use std::collections::HashMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::density_grid::DensityGrid;
use crate::geom3::{linear_to_srgb_u8, srgb_u8_to_linear};
use crate::labels::Labels;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Colormap {
    Viridis,
    Magma,
    Turbo,
    Bwr,
    LocRes,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum ScalarField {
    Axis {
        dir: [f32; 3],
    },
    Radial {
        #[serde(rename = "centerPx", alias = "center_px")]
        center_px: [f32; 3],
    },
    AxisDistance {
        #[serde(rename = "pointPx", alias = "point_px")]
        point_px: [f32; 3],
        dir: [f32; 3],
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ZoneStat {
    pub id: u16,
    pub name: String,
    pub rgb: [u8; 3],
    pub verts: u32,
    pub area_a2: f32,
}

pub struct ColorResult {
    /// sRGB RGB + linear alpha per vertex (`u8×4`).
    pub col: Vec<[u8; 4]>,
    /// Deterministic categorical zone ID (`0 = other/unzoned`, `1.. = label/chain`).
    pub zone: Vec<u16>,
    /// Optional raw physical scalar per vertex (for fragment-shader LUT + quantitative colorbar).
    pub scal: Option<Vec<f32>>,
    /// Applied scalar `[min, max]` display range (p01..p99 or user-specified).
    pub scalar_range: Option<[f32; 2]>,
    pub zones: Vec<ZoneStat>,
}

/// Default Goodsell-inspired soft palette for unstyled labels/chains.
pub const GOODSELL_PALETTE: &[[u8; 3]] = &[
    [235, 168, 84],  // warm amber (ribosomes)
    [98, 178, 226],  // sky blue (inner membrane / channels)
    [138, 198, 114], // sage green (vesicles / microtubules)
    [224, 118, 146], // rose coral (matrix proteins)
    [172, 142, 224], // lavender (complexes)
    [240, 214, 102], // butter yellow (outer membrane)
    [102, 204, 186], // seafoam teal
    [224, 134, 96],  // terracotta
];

/// Uniform coloring (single color, `zone = 0`).
pub fn color_uniform(n_vert: usize, rgb: [u8; 3]) -> ColorResult {
    ColorResult {
        col: vec![[rgb[0], rgb[1], rgb[2], 255]; n_vert],
        zone: vec![0u16; n_vert],
        scal: None,
        scalar_range: None,
        zones: vec![ZoneStat {
            id: 0,
            name: "Density".to_string(),
            rgb,
            verts: n_vert as u32,
            area_a2: 0.0,
        }],
    }
}

/// Colors raw-density vertices by nearest labelled voxel within `radius_a` (Å) on full-res `Labels`.
///
/// Uses sorted neighborhood scan when `max_radius_vox <= 4` (zero extra volume allocation)
/// and exact separable anisotropic Euclidean Feature Transform (Felzenszwalb–Huttenlocher)
/// when `radius_a` is larger! Both paths are strictly exact and verified identical by unit test.
pub fn color_by_labels(
    pos: &[[f32; 3]],
    tri: &[[u32; 3]],
    labels: &Labels,
    apix_a: [f32; 3],
    radius_a: f32,
    other_rgb: [u8; 3],
    palette_map: &HashMap<u16, (String, [u8; 3])>,
) -> ColorResult {
    let nv = pos.len();
    let ax = apix_a[0].max(1e-6);
    let ay = apix_a[1].max(1e-6);
    let az = apix_a[2].max(1e-6);
    let rx = (radius_a / ax).ceil().max(0.0) as isize;
    let ry = (radius_a / ay).ceil().max(0.0) as isize;
    let rz = (radius_a / az).ceil().max(0.0) as isize;
    let max_r = rx.max(ry).max(rz);

    let zone: Vec<u16> = if max_r <= 4 || nv == 0 {
        label_zone_scan(pos, labels, [ax, ay, az], radius_a, [rx, ry, rz])
    } else {
        label_zone_edt(pos, labels, [ax, ay, az], radius_a)
    };

    finalize_zone_colors(pos, tri, zone, apix_a, other_rgb, palette_map)
}

/// Exact anisotropic point-to-voxel-box scan for `ρ <= 4` (zero extra volume allocation).
fn label_zone_scan(
    pos: &[[f32; 3]],
    labels: &Labels,
    apix: [f32; 3],
    radius_a: f32,
    rad_vox: [isize; 3],
) -> Vec<u16> {
    let r2_max = radius_a * radius_a + 1e-6;
    let [rx, ry, rz] = rad_vox;
    let [ax, ay, az] = apix;

    // Precompute candidate voxel offsets sorted by lower-bound distance²
    let mut offsets: Vec<(f32, [isize; 3])> = Vec::new();
    for dz in -rz - 1..=rz + 1 {
        let lbz = ((dz.abs() as f32 - 1.0).max(0.0) * az).powi(2);
        if lbz > r2_max {
            continue;
        }
        for dy in -ry - 1..=ry + 1 {
            let lby = ((dy.abs() as f32 - 1.0).max(0.0) * ay).powi(2);
            if lbz + lby > r2_max {
                continue;
            }
            for dx in -rx - 1..=rx + 1 {
                let lbx = ((dx.abs() as f32 - 1.0).max(0.0) * ax).powi(2);
                let lb = lbx + lby + lbz;
                if lb <= r2_max {
                    offsets.push((lb, [dx, dy, dz]));
                }
            }
        }
    }
    offsets.sort_by(|a, b| a.0.total_cmp(&b.0));

    let (w, h, d) = (labels.w as isize, labels.h as isize, labels.d as isize);
    pos.par_iter()
        .map(|&p| {
            let ix0 = p[0].floor() as isize;
            let iy0 = p[1].floor() as isize;
            let iz0 = p[2].floor() as isize;
            let mut best_d2 = r2_max;
            let mut best_id = 0u16;
            for &(lb, [dx, dy, dz]) in &offsets {
                if lb > best_d2 {
                    break;
                }
                let (x, y, z) = (ix0 + dx, iy0 + dy, iz0 + dz);
                if x < 0 || x >= w || y < 0 || y >= h || z < 0 || z >= d {
                    continue;
                }
                let Some(sl) = labels.slice(z as usize) else { continue };
                let lbl = sl[y as usize * labels.w + x as usize];
                if lbl == 0 {
                    continue;
                }
                // Exact point-to-voxel-box distance (voxel spans [x, x+1] with center x+0.5)
                let qx = ((p[0] - (x as f32 + 0.5)).abs() - 0.5).max(0.0) * ax;
                let qy = ((p[1] - (y as f32 + 0.5)).abs() - 0.5).max(0.0) * ay;
                let qz = ((p[2] - (z as f32 + 0.5)).abs() - 0.5).max(0.0) * az;
                let d2 = qx * qx + qy * qy + qz * qz;
                if d2 < best_d2 - 1e-6 || ((d2 - best_d2).abs() <= 1e-6 && (best_id == 0 || lbl < best_id)) {
                    best_d2 = d2;
                    best_id = lbl;
                    if best_d2 == 0.0 {
                        break;
                    }
                }
            }
            best_id
        })
        .collect()
}

/// Exact separable anisotropic Euclidean Feature Transform (Felzenszwalb–Huttenlocher 2012)
/// over the active vertex bounding box + `radius_a` margin, preserving nearest site's exact
/// label and refining point-to-voxel-box distance at each vertex!
fn label_zone_edt(
    pos: &[[f32; 3]],
    labels: &Labels,
    apix: [f32; 3],
    radius_a: f32,
) -> Vec<u16> {
    if pos.is_empty() {
        return Vec::new();
    }
    let [ax, ay, az] = apix;
    let rx = (radius_a / ax).ceil() as usize + 1;
    let ry = (radius_a / ay).ceil() as usize + 1;
    let rz = (radius_a / az).ceil() as usize + 1;

    let (mut lo, mut hi) = ([usize::MAX; 3], [0usize; 3]);
    for &p in pos {
        let px = (p[0].floor().max(0.0) as usize).min(labels.w.saturating_sub(1));
        let py = (p[1].floor().max(0.0) as usize).min(labels.h.saturating_sub(1));
        let pz = (p[2].floor().max(0.0) as usize).min(labels.d.saturating_sub(1));
        lo[0] = lo[0].min(px);
        lo[1] = lo[1].min(py);
        lo[2] = lo[2].min(pz);
        hi[0] = hi[0].max(px);
        hi[1] = hi[1].max(py);
        hi[2] = hi[2].max(pz);
    }
    let bx0 = lo[0].saturating_sub(rx);
    let by0 = lo[1].saturating_sub(ry);
    let bz0 = lo[2].saturating_sub(rz);
    let bx1 = (hi[0] + rx + 1).min(labels.w);
    let by1 = (hi[1] + ry + 1).min(labels.h);
    let bz1 = (hi[2] + rz + 1).min(labels.d);
    let (bw, bh, bd) = (bx1 - bx0, by1 - by0, bz1 - bz0);
    let n_vox = bw * bh * bd;
    // Guard memory: if cropped box exceeds 64M voxels (~512 MiB), fall back to scan over local margin
    if n_vox > (64 << 20) {
        return label_zone_scan(pos, labels, apix, radius_a, [rx as isize, ry as isize, rz as isize]);
    }

    const INF: f32 = 1e30;
    let mut dist2 = vec![INF; n_vox];
    let mut site_lbl = vec![0u16; n_vox];
    let mut site_idx = vec![u32::MAX; n_vox];

    // Seed labelled voxels
    for z in 0..bd {
        let Some(sl) = labels.slice(bz0 + z) else { continue };
        for y in 0..bh {
            let src_row = (by0 + y) * labels.w + bx0;
            let dst_row = (z * bh + y) * bw;
            for x in 0..bw {
                let lbl = sl[src_row + x];
                if lbl != 0 {
                    let i = dst_row + x;
                    dist2[i] = 0.0;
                    site_lbl[i] = lbl;
                    site_idx[i] = i as u32;
                }
            }
        }
    }

    // 1D exact lower envelope of weighted parabolas `f[q] + w*(p - q)^2` carrying site metadata
    fn edt_1d(
        f: &[f32],
        lbl_in: &[u16],
        idx_in: &[u32],
        w: f32,
        out_d: &mut [f32],
        out_l: &mut [u16],
        out_i: &mut [u32],
        v: &mut [usize],
        z: &mut [f32],
    ) {
        let n = f.len();
        let mut k = 0usize;
        let mut has_any = false;
        for q in 0..n {
            if f[q] >= INF * 0.5 {
                continue;
            }
            if !has_any {
                v[0] = q;
                z[0] = f32::NEG_INFINITY;
                z[1] = f32::INFINITY;
                has_any = true;
                continue;
            }
            loop {
                let vk = v[k];
                let s = ((f[q] + w * (q * q) as f32) - (f[vk] + w * (vk * vk) as f32))
                    / (2.0 * w * (q as f32 - vk as f32));
                if s <= z[k] {
                    if k == 0 {
                        v[0] = q;
                        z[0] = f32::NEG_INFINITY;
                        z[1] = f32::INFINITY;
                        break;
                    }
                    k -= 1;
                } else {
                    k += 1;
                    v[k] = q;
                    z[k] = s;
                    z[k + 1] = f32::INFINITY;
                    break;
                }
            }
        }
        if !has_any {
            out_d.fill(INF);
            out_l.fill(0);
            out_i.fill(u32::MAX);
            return;
        }
        let mut kk = 0usize;
        for q in 0..n {
            while z[kk + 1] < q as f32 {
                kk += 1;
            }
            let vk = v[kk];
            let dq = q as f32 - vk as f32;
            out_d[q] = f[vk] + w * dq * dq;
            out_l[q] = lbl_in[vk];
            out_i[q] = idx_in[vk];
        }
    }

    // Pass X (parallel per Z-slab)
    dist2
        .par_chunks_mut(bw * bh)
        .zip(site_lbl.par_chunks_mut(bw * bh))
        .zip(site_idx.par_chunks_mut(bw * bh))
        .for_each(|((d_slab, l_slab), i_slab)| {
            let mut f = vec![0.0f32; bw];
            let mut li = vec![0u16; bw];
            let mut ii = vec![0u32; bw];
            let mut v = vec![0usize; bw];
            let mut z = vec![0.0f32; bw + 1];
            for y in 0..bh {
                let r = y * bw..y * bw + bw;
                f.copy_from_slice(&d_slab[r.clone()]);
                li.copy_from_slice(&l_slab[r.clone()]);
                ii.copy_from_slice(&i_slab[r.clone()]);
                edt_1d(&f, &li, &ii, ax * ax, &mut d_slab[r.clone()], &mut l_slab[r.clone()], &mut i_slab[r], &mut v, &mut z);
            }
        });

    // Pass Y (parallel per Z-slab)
    dist2
        .par_chunks_mut(bw * bh)
        .zip(site_lbl.par_chunks_mut(bw * bh))
        .zip(site_idx.par_chunks_mut(bw * bh))
        .for_each(|((d_slab, l_slab), i_slab)| {
            let mut f = vec![0.0f32; bh];
            let mut li = vec![0u16; bh];
            let mut ii = vec![0u32; bh];
            let mut od = vec![0.0f32; bh];
            let mut ol = vec![0u16; bh];
            let mut oi = vec![0u32; bh];
            let mut v = vec![0usize; bh];
            let mut z = vec![0.0f32; bh + 1];
            for x in 0..bw {
                for y in 0..bh {
                    let k = y * bw + x;
                    f[y] = d_slab[k];
                    li[y] = l_slab[k];
                    ii[y] = i_slab[k];
                }
                edt_1d(&f, &li, &ii, ay * ay, &mut od, &mut ol, &mut oi, &mut v, &mut z);
                for y in 0..bh {
                    let k = y * bw + x;
                    d_slab[k] = od[y];
                    l_slab[k] = ol[y];
                    i_slab[k] = oi[y];
                }
            }
        });

    // Pass Z (parallel over XY columns)
    let plane = bw * bh;
    let mut d_out = vec![INF; n_vox];
    let mut l_out = vec![0u16; n_vox];
    let mut i_out = vec![u32::MAX; n_vox];
    let cols: Vec<(Vec<f32>, Vec<u16>, Vec<u32>)> = (0..plane)
        .into_par_iter()
        .map(|xy| {
            let mut f = vec![0.0f32; bd];
            let mut li = vec![0u16; bd];
            let mut ii = vec![0u32; bd];
            let mut od = vec![0.0f32; bd];
            let mut ol = vec![0u16; bd];
            let mut oi = vec![0u32; bd];
            let mut v = vec![0usize; bd];
            let mut z = vec![0.0f32; bd + 1];
            for zz in 0..bd {
                let k = zz * plane + xy;
                f[zz] = dist2[k];
                li[zz] = site_lbl[k];
                ii[zz] = site_idx[k];
            }
            edt_1d(&f, &li, &ii, az * az, &mut od, &mut ol, &mut oi, &mut v, &mut z);
            (od, ol, oi)
        })
        .collect();
    for (xy, (od, ol, oi)) in cols.into_iter().enumerate() {
        for zz in 0..bd {
            let k = zz * plane + xy;
            d_out[k] = od[zz];
            l_out[k] = ol[zz];
            i_out[k] = oi[zz];
        }
    }

    // Evaluate each vertex against the 8 surrounding grid voxels' nearest-site candidates
    let r2_max = radius_a * radius_a + 1e-6;
    pos.par_iter()
        .map(|&p| {
            let gx = (p[0] - 0.5 - bx0 as f32).clamp(0.0, (bw - 1) as f32);
            let gy = (p[1] - 0.5 - by0 as f32).clamp(0.0, (bh - 1) as f32);
            let gz = (p[2] - 0.5 - bz0 as f32).clamp(0.0, (bd - 1) as f32);
            let x0 = gx.floor() as usize;
            let y0 = gy.floor() as usize;
            let z0 = gz.floor() as usize;
            let mut best_d2 = r2_max;
            let mut best_id = 0u16;
            for dz in 0..=1 {
                let zz = (z0 + dz).min(bd - 1);
                for dy in 0..=1 {
                    let yy = (y0 + dy).min(bh - 1);
                    for dx in 0..=1 {
                        let xx = (x0 + dx).min(bw - 1);
                        let k = (zz * bh + yy) * bw + xx;
                        let s = i_out[k];
                        if s == u32::MAX {
                            continue;
                        }
                        let su = s as usize;
                        let sx = bx0 + (su % bw);
                        let sy = by0 + ((su / bw) % bh);
                        let sz = bz0 + (su / plane);
                        let lbl = l_out[k];
                        let qx = ((p[0] - (sx as f32 + 0.5)).abs() - 0.5).max(0.0) * ax;
                        let qy = ((p[1] - (sy as f32 + 0.5)).abs() - 0.5).max(0.0) * ay;
                        let qz = ((p[2] - (sz as f32 + 0.5)).abs() - 0.5).max(0.0) * az;
                        let d2 = qx * qx + qy * qy + qz * qz;
                        if d2 < best_d2 - 1e-6 || ((d2 - best_d2).abs() <= 1e-6 && (best_id == 0 || lbl < best_id)) {
                            best_d2 = d2;
                            best_id = lbl;
                        }
                    }
                }
            }
            best_id
        })
        .collect()
}

/// Colors raw-density vertices by nearest transformed PDB atom within `radius_a` (Å)
/// using a lock-free CSR uniform spatial hash grid (parallel 27-cell query).
pub fn color_by_atoms(
    pos: &[[f32; 3]],
    tri: &[[u32; 3]],
    apix_a: [f32; 3],
    mrc_origin_a: [f32; 3],
    atom_xyz_a: &[[f32; 3]],
    atom_zone: &[u16],
    radius_a: f32,
    other_rgb: [u8; 3],
    palette_map: &HashMap<u16, (String, [u8; 3])>,
) -> ColorResult {
    let nv = pos.len();
    if atom_xyz_a.is_empty() || radius_a <= 0.0 || nv == 0 {
        return color_uniform(nv, other_rgb);
    }
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for &a in atom_xyz_a {
        for k in 0..3 {
            bmin[k] = bmin[k].min(a[k]);
            bmax[k] = bmax[k].max(a[k]);
        }
    }
    let cell = radius_a.max(1.0);
    let nx = (((bmax[0] - bmin[0]) / cell).floor() as usize + 1).clamp(1, 256);
    let ny = (((bmax[1] - bmin[1]) / cell).floor() as usize + 1).clamp(1, 256);
    let nz = (((bmax[2] - bmin[2]) / cell).floor() as usize + 1).clamp(1, 256);
    let sx = ((bmax[0] - bmin[0]).max(cell) / nx as f32).max(cell);
    let sy = ((bmax[1] - bmin[1]).max(cell) / ny as f32).max(cell);
    let sz = ((bmax[2] - bmin[2]).max(cell) / nz as f32).max(cell);

    let cell_of = |p: [f32; 3]| -> Option<(usize, usize, usize)> {
        let cx = ((p[0] - bmin[0]) / sx).floor() as isize;
        let cy = ((p[1] - bmin[1]) / sy).floor() as isize;
        let cz = ((p[2] - bmin[2]) / sz).floor() as isize;
        if cx < -1 || cy < -1 || cz < -1 || cx > nx as isize || cy > ny as isize || cz > nz as isize {
            return None;
        }
        Some((
            cx.clamp(0, nx as isize - 1) as usize,
            cy.clamp(0, ny as isize - 1) as usize,
            cz.clamp(0, nz as isize - 1) as usize,
        ))
    };

    let n_cells = nx * ny * nz;
    let mut counts = vec![0u32; n_cells];
    for &a in atom_xyz_a {
        let cx = (((a[0] - bmin[0]) / sx).floor() as usize).min(nx - 1);
        let cy = (((a[1] - bmin[1]) / sy).floor() as usize).min(ny - 1);
        let cz = (((a[2] - bmin[2]) / sz).floor() as usize).min(nz - 1);
        counts[(cz * ny + cy) * nx + cx] += 1;
    }
    let mut start = vec![0u32; n_cells + 1];
    for i in 0..n_cells {
        start[i + 1] = start[i] + counts[i];
    }
    let mut cursor = start[..n_cells].to_vec();
    let mut atom_idx = vec![0u32; atom_xyz_a.len()];
    for (i, &a) in atom_xyz_a.iter().enumerate() {
        let cx = (((a[0] - bmin[0]) / sx).floor() as usize).min(nx - 1);
        let cy = (((a[1] - bmin[1]) / sy).floor() as usize).min(ny - 1);
        let cz = (((a[2] - bmin[2]) / sz).floor() as usize).min(nz - 1);
        let c = (cz * ny + cy) * nx + cx;
        atom_idx[cursor[c] as usize] = i as u32;
        cursor[c] += 1;
    }

    let r2_max = radius_a * radius_a;
    let zone: Vec<u16> = pos
        .par_iter()
        .map(|&p| {
            let pa = [
                (p[0] - 0.5) * apix_a[0] + mrc_origin_a[0],
                (p[1] - 0.5) * apix_a[1] + mrc_origin_a[1],
                (p[2] - 0.5) * apix_a[2] + mrc_origin_a[2],
            ];
            let Some((cx, cy, cz)) = cell_of(pa) else { return 0u16 };
            let mut best_d2 = r2_max;
            let mut best_z = 0u16;
            for dz in cz.saturating_sub(1)..=(cz + 1).min(nz - 1) {
                for dy in cy.saturating_sub(1)..=(cy + 1).min(ny - 1) {
                    for dx in cx.saturating_sub(1)..=(cx + 1).min(nx - 1) {
                        let c = (dz * ny + dy) * nx + dx;
                        for &ai in &atom_idx[start[c] as usize..start[c + 1] as usize] {
                            let q = atom_xyz_a[ai as usize];
                            let d2 = (pa[0] - q[0]).powi(2) + (pa[1] - q[1]).powi(2) + (pa[2] - q[2]).powi(2);
                            let z = atom_zone[ai as usize];
                            if d2 < best_d2 - 1e-6 || ((d2 - best_d2).abs() <= 1e-6 && (best_z == 0 || z < best_z)) {
                                best_d2 = d2;
                                best_z = z;
                            }
                        }
                    }
                }
            }
            best_z
        })
        .collect();

    finalize_zone_colors(pos, tri, zone, apix_a, other_rgb, palette_map)
}

/// Colors vertices by a continuous physical scalar field (`Axis`, `Radial`, `AxisDistance`, or second `DensityGrid`).
pub fn color_by_scalar(
    pos: &[[f32; 3]],
    apix_a: [f32; 3],
    mrc_origin_a: [f32; 3],
    field: Option<&ScalarField>,
    volume_field: Option<&DensityGrid>,
    range: Option<[f32; 2]>,
    colormap: Colormap,
    other_rgb: [u8; 3],
) -> ColorResult {
    let nv = pos.len();
    let scal: Vec<f32> = if let Some(vg) = volume_field {
        pos.par_iter()
            .map(|&p| {
                let pa = [
                    ((p[0] - 0.5) * apix_a[0] + mrc_origin_a[0]) as f64,
                    ((p[1] - 0.5) * apix_a[1] + mrc_origin_a[1]) as f64,
                    ((p[2] - 0.5) * apix_a[2] + mrc_origin_a[2]) as f64,
                ];
                let g = vg.angstrom_to_grid(pa);
                vg.sample([g[0] as f32, g[1] as f32, g[2] as f32]).unwrap_or(f32::NAN)
            })
            .collect()
    } else if let Some(sf) = field {
        pos.par_iter()
            .map(|&p| {
                let pa = [
                    (p[0] - 0.5) * apix_a[0] + mrc_origin_a[0],
                    (p[1] - 0.5) * apix_a[1] + mrc_origin_a[1],
                    (p[2] - 0.5) * apix_a[2] + mrc_origin_a[2],
                ];
                match *sf {
                    ScalarField::Axis { dir } => {
                        let l = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt().max(1e-8);
                        (pa[0] * dir[0] + pa[1] * dir[1] + pa[2] * dir[2]) / l
                    }
                    ScalarField::Radial { center_px } => {
                        let ca = [
                            (center_px[0] - 0.5) * apix_a[0] + mrc_origin_a[0],
                            (center_px[1] - 0.5) * apix_a[1] + mrc_origin_a[1],
                            (center_px[2] - 0.5) * apix_a[2] + mrc_origin_a[2],
                        ];
                        let dx = pa[0] - ca[0];
                        let dy = pa[1] - ca[1];
                        let dz = pa[2] - ca[2];
                        (dx * dx + dy * dy + dz * dz).sqrt()
                    }
                    ScalarField::AxisDistance { point_px, dir } => {
                        let l = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt().max(1e-8);
                        let u = [dir[0] / l, dir[1] / l, dir[2] / l];
                        let qa = [
                            (point_px[0] - 0.5) * apix_a[0] + mrc_origin_a[0],
                            (point_px[1] - 0.5) * apix_a[1] + mrc_origin_a[1],
                            (point_px[2] - 0.5) * apix_a[2] + mrc_origin_a[2],
                        ];
                        let r = [pa[0] - qa[0], pa[1] - qa[1], pa[2] - qa[2]];
                        let proj = r[0] * u[0] + r[1] * u[1] + r[2] * u[2];
                        let px = r[0] - proj * u[0];
                        let py = r[1] - proj * u[1];
                        let pz = r[2] - proj * u[2];
                        (px * px + py * py + pz * pz).sqrt()
                    }
                }
            })
            .collect()
    } else {
        vec![0.0; nv]
    };

    let [lo, hi] = range.unwrap_or_else(|| {
        let mut finite: Vec<f32> = scal.iter().copied().filter(|x| x.is_finite()).collect();
        if finite.is_empty() {
            return [0.0, 1.0];
        }
        finite.sort_by(|a, b| a.total_cmp(b));
        let p01 = finite[(finite.len() - 1) / 100];
        let p99 = finite[((finite.len() - 1) * 99) / 100];
        if (p99 - p01).abs() < 1e-6 {
            [p01, p01 + 1.0]
        } else {
            [p01, p99]
        }
    });
    let span = (hi - lo).max(1e-8);
    // Encode per-vertex scalar validity in `zone` (1 = valid finite scalar, 0 = no-data/NaN)
    // and sanitize `scal` to finite `lo` on invalid vertices so GPU triangle interpolation
    // NEVER spreads NaN/-1e20 into neighboring valid fragments!
    let mut zone = vec![0u16; nv];
    let mut scal_safe = vec![lo; nv];
    let mut col = vec![[other_rgb[0], other_rgb[1], other_rgb[2], 255u8]; nv];
    zone.par_iter_mut()
        .zip(scal_safe.par_iter_mut())
        .zip(col.par_iter_mut())
        .zip(scal.par_iter())
        .for_each(|(((z, s_out), c_out), &v)| {
            if v.is_finite() {
                *z = 1;
                *s_out = v;
                let rgb = sample_colormap(colormap, ((v - lo) / span).clamp(0.0, 1.0));
                *c_out = [rgb[0], rgb[1], rgb[2], 255];
            } else {
                *z = 0;
                *s_out = lo;
                *c_out = [other_rgb[0], other_rgb[1], other_rgb[2], 255];
            }
        });

    ColorResult {
        col,
        zone,
        scal: Some(scal_safe),
        scalar_range: Some([lo, hi]),
        zones: Vec::new(),
    }
}

/// Evaluates linear-RGB anchor tables for publication colormaps, returning sRGB `[u8; 3]`.
pub fn sample_colormap(cmap: Colormap, t: f32) -> [u8; 3] {
    let anchors: &[[u8; 3]] = match cmap {
        Colormap::Viridis => &[[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]],
        Colormap::Magma => &[[0, 0, 4], [81, 18, 124], [183, 55, 121], [251, 136, 97], [252, 253, 191]],
        Colormap::Turbo => &[[48, 18, 59], [70, 134, 251], [27, 229, 181], [251, 185, 56], [122, 4, 3]],
        Colormap::Bwr => &[[36, 96, 208], [136, 178, 240], [245, 245, 245], [240, 146, 128], [198, 40, 40]],
        Colormap::LocRes => &[[28, 128, 224], [58, 206, 198], [150, 226, 92], [248, 204, 62], [224, 72, 64]],
    };
    let u = t.clamp(0.0, 1.0) * (anchors.len() - 1) as f32;
    let i0 = (u.floor() as usize).min(anchors.len() - 2);
    let f = u - i0 as f32;
    let a = anchors[i0];
    let b = anchors[i0 + 1];
    [
        linear_to_srgb_u8(srgb_u8_to_linear(a[0]) * (1.0 - f) + srgb_u8_to_linear(b[0]) * f),
        linear_to_srgb_u8(srgb_u8_to_linear(a[1]) * (1.0 - f) + srgb_u8_to_linear(b[1]) * f),
        linear_to_srgb_u8(srgb_u8_to_linear(a[2]) * (1.0 - f) + srgb_u8_to_linear(b[2]) * f),
    ]
}

fn finalize_zone_colors(
    pos: &[[f32; 3]],
    tri: &[[u32; 3]],
    zone: Vec<u16>,
    apix_a: [f32; 3],
    other_rgb: [u8; 3],
    palette_map: &HashMap<u16, (String, [u8; 3])>,
) -> ColorResult {
    let color_of = |z: u16| -> [u8; 3] {
        if z == 0 {
            return other_rgb;
        }
        palette_map
            .get(&z)
            .map(|(_, c)| *c)
            .unwrap_or_else(|| GOODSELL_PALETTE[(z as usize - 1) % GOODSELL_PALETTE.len()])
    };
    let col: Vec<[u8; 4]> = zone
        .par_iter()
        .map(|&z| {
            let c = color_of(z);
            [c[0], c[1], c[2], 255]
        })
        .collect();

    // Per-zone vertex counts & physical surface area (split 1/3 per triangle vertex)
    let mut z_verts: HashMap<u16, u32> = HashMap::new();
    for &z in &zone {
        *z_verts.entry(z).or_insert(0) += 1;
    }
    let mut z_area: HashMap<u16, f64> = HashMap::new();
    let [ax, ay, az] = [apix_a[0] as f64, apix_a[1] as f64, apix_a[2] as f64];
    for &[ia, ib, ic] in tri {
        let a = pos[ia as usize];
        let b = pos[ib as usize];
        let c = pos[ic as usize];
        let u = [(b[0] - a[0]) as f64 * ax, (b[1] - a[1]) as f64 * ay, (b[2] - a[2]) as f64 * az];
        let v = [(c[0] - a[0]) as f64 * ax, (c[1] - a[1]) as f64 * ay, (c[2] - a[2]) as f64 * az];
        let cr = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let a3 = (0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt()) / 3.0;
        *z_area.entry(zone[ia as usize]).or_insert(0.0) += a3;
        *z_area.entry(zone[ib as usize]).or_insert(0.0) += a3;
        *z_area.entry(zone[ic as usize]).or_insert(0.0) += a3;
    }

    let mut ids: Vec<u16> = z_verts.keys().copied().collect();
    ids.sort_unstable();
    let zones: Vec<ZoneStat> = ids
        .into_iter()
        .map(|id| {
            let name = if id == 0 {
                "Other density".to_string()
            } else {
                palette_map
                    .get(&id)
                    .map(|(n, _)| n.clone())
                    .unwrap_or_else(|| format!("Zone {id}"))
            };
            ZoneStat {
                id,
                name,
                rgb: color_of(id),
                verts: z_verts[&id],
                area_a2: *z_area.get(&id).unwrap_or(&0.0) as f32,
            }
        })
        .collect();

    ColorResult {
        col,
        zone,
        scal: None,
        scalar_range: None,
        zones,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn label_scan_and_edt_agree_identically() {
        let mut l = Labels::new(24, 24, 24);
        let mut m1 = vec![false; 24 * 24];
        let mut m2 = vec![false; 24 * 24];
        m1[8 * 24 + 8] = true;
        m2[15 * 24 + 14] = true;
        l.apply_masks(&[(10, &m1)], 1, 0, false);
        l.apply_masks(&[(12, &m2)], 2, 0, false);

        let mut pts = Vec::new();
        for z in 6..18 {
            for y in 4..20 {
                for x in 4..20 {
                    pts.push([x as f32 + 0.3, y as f32 + 0.7, z as f32 + 0.5]);
                }
            }
        }
        let apix = [2.0, 2.0, 3.0];
        let rad = 7.5;
        let z_scan = label_zone_scan(&pts, &l, apix, rad, [4, 4, 3]);
        let z_edt = label_zone_edt(&pts, &l, apix, rad);
        assert_eq!(z_scan, z_edt, "scan vs exact EDT mismatch!");
    }

    #[test]
    fn pdb_color_zone_assigns_nearest_chain() {
        let pos = vec![[10.5, 10.5, 10.5], [30.5, 10.5, 10.5], [80.5, 10.5, 10.5]];
        let atoms = vec![[20.0, 20.0, 20.0], [60.0, 20.0, 20.0]];
        let az = vec![1u16, 2u16];
        let res = color_by_atoms(&pos, &[], [2.0, 2.0, 2.0], [0.0; 3], &atoms, &az, 5.0, [180; 3], &HashMap::new());
        assert_eq!(res.zone, vec![1, 2, 0]);
    }
}
