//! Quantitative 3D segmentation evaluation harness (`tmv seg eval`) for TmvSeg v2.
//!
//! Computes all locked P0–P3 metrics in native physical coordinates:
//! - Volumetric Dice & IoU per class
//! - Area-weighted Symmetric Surface Dice at BOTH:
//!     * `tau = max(2.0 nm, 1 native voxel)` (sampling-fair)
//!     * `tau = 2.0 nm` fixed (prevents coarse sampling from inflating scores)
//! - `clDice` & `clRecall` (centerline topology integrity via 3D skeleton approximation)
//! - 3D Instance metrics on 26-connected components:
//!     * Panoptic Quality `PQ @ IoU > 0.5`
//!     * Variation of Information `VI_split` & `VI_merge` (reported separately!)
//!     * Adapted Rand Error (`ARAND_error`, lower is better)

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{bail, Result};
use rayon::prelude::*;
use serde::Serialize;

use super::grid;

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ClassEvalReport {
    pub label: u16,
    pub gt_voxels: usize,
    pub pred_voxels: usize,
    pub dice: f64,
    pub iou: f64,
    pub surface_dice_adaptive: f64,
    pub surface_dice_2nm: f64,
    pub tau_adaptive_nm: f64,
    pub cl_recall: f64,
    pub cl_precision: f64,
    pub cl_dice: f64,
    pub pq_05: f64,
    pub vi_split: f64,
    pub vi_merge: f64,
    pub arand_error: f64,
    pub gt_components: usize,
    pub pred_components: usize,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SegEvalReport {
    pub pred_path: String,
    pub gt_path: String,
    pub dims: [usize; 3],
    pub apix_a: [f32; 3],
    pub classes: Vec<ClassEvalReport>,
    pub mean_dice: f64,
    pub mean_surface_dice_adaptive: f64,
    pub mean_surface_dice_2nm: f64,
    pub mean_cl_dice: f64,
    pub mean_pq_05: f64,
    pub peak_rss_mib: Option<f64>,
}

/// 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher, exact O(N)).
fn edt_1d_sq(f: &[f32], step: f32, out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let inf = 1e20f32;
    let Some(first) = f.iter().position(|&x| x < 1e19) else {
        out.fill(inf);
        return;
    };
    let s2 = step * step;
    let mut k = 0usize;
    v[0] = first;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in (first + 1)..n {
        let fq = f[q];
        if fq >= 1e19 {
            continue;
        }
        loop {
            let vk = v[k];
            let s = ((fq + (q * q) as f32 * s2) - (f[vk] + (vk * vk) as f32 * s2))
                / (2.0 * (q as f32 - vk as f32) * s2);
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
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
    let mut k = 0usize;
    for q in 0..n {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let vk = v[k];
        let d = (q as f32 - vk as f32) * step;
        out[q] = (f[vk] + d * d).min(inf);
    }
}

/// Exact anisotropic 3D Euclidean Distance Transform (in physical nm) from `mask == true` voxels.
pub fn edt_3d_nm(mask: &[bool], dims: [usize; 3], apix_nm: [f32; 3]) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let plane = nx * ny;
    let total = plane * nz;
    let inf = 1e20f32;
    let mut cur: Vec<f32> = mask.iter().map(|&b| if b { 0.0 } else { inf }).collect();

    // Pass X
    let mut tmp = vec![inf; total];
    tmp.par_chunks_mut(nx).zip(cur.par_chunks(nx)).for_each(|(o, src)| {
        let mut v = vec![0usize; nx];
        let mut z = vec![0.0f32; nx + 1];
        edt_1d_sq(src, apix_nm[0], o, &mut v, &mut z);
    });
    std::mem::swap(&mut cur, &mut tmp);

    // Pass Y
    tmp.par_chunks_mut(plane).zip(cur.par_chunks(plane)).for_each(|(op, sp)| {
        let mut col = vec![0.0f32; ny];
        let mut out_col = vec![0.0f32; ny];
        let mut v = vec![0usize; ny];
        let mut z = vec![0.0f32; ny + 1];
        for x in 0..nx {
            for y in 0..ny {
                col[y] = sp[y * nx + x];
            }
            edt_1d_sq(&col, apix_nm[1], &mut out_col, &mut v, &mut z);
            for y in 0..ny {
                op[y * nx + x] = out_col[y];
            }
        }
    });
    std::mem::swap(&mut cur, &mut tmp);

    // Pass Z
    let cur_ref = &cur;
    let mut out = vec![0.0f32; total];
    let z_cols: Vec<Vec<f32>> = (0..plane)
        .into_par_iter()
        .map(|xy| {
            let mut col = vec![0.0f32; nz];
            let mut ocol = vec![0.0f32; nz];
            let mut v = vec![0usize; nz];
            let mut z = vec![0.0f32; nz + 1];
            for zz in 0..nz {
                col[zz] = cur_ref[zz * plane + xy];
            }
            edt_1d_sq(&col, apix_nm[2], &mut ocol, &mut v, &mut z);
            ocol.into_iter().map(|d2| d2.sqrt()).collect()
        })
        .collect();
    for (xy, col) in z_cols.into_iter().enumerate() {
        for zz in 0..nz {
            out[zz * plane + xy] = col[zz];
        }
    }
    out
}

/// 6-neighbor surface boundary mask (foreground voxels with at least one background face neighbor).
fn surface_voxels(mask: &[bool], dims: [usize; 3]) -> Vec<bool> {
    let [nx, ny, nz] = dims;
    let plane = nx * ny;
    let mut surf = vec![false; mask.len()];
    surf.par_chunks_mut(plane).enumerate().for_each(|(z, dst)| {
        let base = z * plane;
        for y in 0..ny {
            for x in 0..nx {
                let i = base + y * nx + x;
                if !mask[i] {
                    continue;
                }
                let boundary = x == 0
                    || x + 1 == nx
                    || y == 0
                    || y + 1 == ny
                    || z == 0
                    || z + 1 == nz
                    || !mask[i - 1]
                    || !mask[i + 1]
                    || !mask[i - nx]
                    || !mask[i + nx]
                    || !mask[i - plane]
                    || !mask[i + plane];
                if boundary {
                    dst[y * nx + x] = true;
                }
            }
        }
    });
    surf
}

/// Fast morphological skeleton approximation (medial-ridge local maxima of interior EDT)
/// for computing clRecall / clPrecision / clDice on arbitrary 3D masks.
fn medial_skeleton(mask: &[bool], dims: [usize; 3], apix_nm: [f32; 3]) -> Vec<bool> {
    let [nx, ny, nz] = dims;
    let plane = nx * ny;
    let inv: Vec<bool> = mask.iter().map(|&b| !b).collect();
    let dist = edt_3d_nm(&inv, dims, apix_nm);
    let mut skel = vec![false; mask.len()];
    skel.par_chunks_mut(plane).enumerate().for_each(|(z, dst)| {
        let base = z * plane;
        for y in 0..ny {
            for x in 0..nx {
                let i = base + y * nx + x;
                if !mask[i] {
                    continue;
                }
                let d0 = dist[i];
                // Keep voxels that are local ridges (not strictly dominated along >=2 axes)
                let mut dominated_axes = 0u8;
                if x > 0 && x + 1 < nx && dist[i - 1] > d0 + 1e-4 && dist[i + 1] > d0 + 1e-4 {
                    dominated_axes += 1;
                }
                if y > 0 && y + 1 < ny && dist[i - nx] > d0 + 1e-4 && dist[i + nx] > d0 + 1e-4 {
                    dominated_axes += 1;
                }
                if z > 0 && z + 1 < nz && dist[i - plane] > d0 + 1e-4 && dist[i + plane] > d0 + 1e-4 {
                    dominated_axes += 1;
                }
                // Also test single-sided strict uphill neighbors (keeps thin 1-2 vox structures!)
                let mut strictly_higher = 0u8;
                for (dx, dy, dz) in [(-1isize, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)] {
                    let (xx, yy, zz) = (x as isize + dx, y as isize + dy, z as isize + dz);
                    if xx >= 0 && yy >= 0 && zz >= 0 && (xx as usize) < nx && (yy as usize) < ny && (zz as usize) < nz {
                        let j = (zz as usize * ny + yy as usize) * nx + xx as usize;
                        if dist[j] > d0 + 1e-4 {
                            strictly_higher += 1;
                        }
                    }
                }
                if dominated_axes == 0 && strictly_higher <= 1 {
                    dst[y * nx + x] = true;
                }
            }
        }
    });
    skel
}

/// 26-connected component labeling (`0` = background, `1..=K` = component IDs).
fn label_components_26(mask: &[bool], dims: [usize; 3]) -> (Vec<u32>, usize) {
    let [nx, ny, nz] = dims;
    let plane = nx * ny;
    let mut comp = vec![0u32; mask.len()];
    let mut next_id = 0u32;
    let mut stack = Vec::new();
    for start in 0..mask.len() {
        if !mask[start] || comp[start] != 0 {
            continue;
        }
        next_id += 1;
        comp[start] = next_id;
        stack.push(start);
        while let Some(i) = stack.pop() {
            let x = i % nx;
            let y = (i / nx) % ny;
            let z = i / plane;
            for dz in -1isize..=1 {
                let zz = z as isize + dz;
                if zz < 0 || zz >= nz as isize {
                    continue;
                }
                for dy in -1isize..=1 {
                    let yy = y as isize + dy;
                    if yy < 0 || yy >= ny as isize {
                        continue;
                    }
                    for dx in -1isize..=1 {
                        let xx = x as isize + dx;
                        if xx < 0 || xx >= nx as isize {
                            continue;
                        }
                        let j = (zz as usize * ny + yy as usize) * nx + xx as usize;
                        if mask[j] && comp[j] == 0 {
                            comp[j] = next_id;
                            stack.push(j);
                        }
                    }
                }
            }
        }
    }
    (comp, next_id as usize)
}

/// Evaluates `PQ @ 0.5`, `VI_split`, `VI_merge`, and `ARAND_error` between two instance labelings
/// (`0` = background, `1..` = instances).
fn instance_metrics(gt_inst: &[u32], pred_inst: &[u32]) -> (f64, f64, f64, f64) {
    let mut gt_sizes: HashMap<u32, usize> = HashMap::new();
    let mut pr_sizes: HashMap<u32, usize> = HashMap::new();
    let mut overlap: HashMap<(u32, u32), usize> = HashMap::new();
    let mut fg_total = 0usize;

    for (&g, &p) in gt_inst.iter().zip(pred_inst) {
        if g != 0 {
            *gt_sizes.entry(g).or_insert(0) += 1;
        }
        if p != 0 {
            *pr_sizes.entry(p).or_insert(0) += 1;
        }
        if g != 0 && p != 0 {
            *overlap.entry((g, p)).or_insert(0) += 1;
            fg_total += 1;
        }
    }
    if gt_sizes.is_empty() && pr_sizes.is_empty() {
        return (1.0, 0.0, 0.0, 0.0);
    }
    if gt_sizes.is_empty() || pr_sizes.is_empty() || fg_total == 0 {
        return (0.0, 0.0, 0.0, 1.0);
    }

    // Panoptic Quality @ IoU > 0.5 (unique matching guaranteed since IoU > 0.5 implies >50% of both)
    let mut tp = 0usize;
    let mut sum_iou = 0.0f64;
    for (&(g, p), &inter) in &overlap {
        let union = gt_sizes[&g] + pr_sizes[&p] - inter;
        let iou = inter as f64 / union.max(1) as f64;
        if iou > 0.5 {
            tp += 1;
            sum_iou += iou;
        }
    }
    let fp = pr_sizes.len().saturating_sub(tp);
    let fn_cnt = gt_sizes.len().saturating_sub(tp);
    let pq = if tp == 0 {
        0.0
    } else {
        sum_iou / (tp as f64 + 0.5 * fp as f64 + 0.5 * fn_cnt as f64)
    };

    // Foreground-restricted contingency table for VI_split = H(P|G), VI_merge = H(G|P), and ARAND error
    let n = fg_total as f64;
    let mut g_marg: HashMap<u32, f64> = HashMap::new();
    let mut p_marg: HashMap<u32, f64> = HashMap::new();
    for (&(g, p), &cnt) in &overlap {
        *g_marg.entry(g).or_insert(0.0) += cnt as f64;
        *p_marg.entry(p).or_insert(0.0) += cnt as f64;
    }
    let mut vi_split = 0.0f64; // H(P | G)
    let mut vi_merge = 0.0f64; // H(G | P)
    let mut sum_pij2 = 0.0f64;
    for (&(g, p), &cnt) in &overlap {
        let pij = cnt as f64 / n;
        let pg = g_marg[&g] / n;
        let pp = p_marg[&p] / n;
        vi_split -= pij * (pij / pg).log2();
        vi_merge -= pij * (pij / pp).log2();
        sum_pij2 += pij * pij;
    }
    let sum_pg2: f64 = g_marg.values().map(|&v| (v / n).powi(2)).sum();
    let sum_pp2: f64 = p_marg.values().map(|&v| (v / n).powi(2)).sum();
    let arand_f = if sum_pg2 + sum_pp2 > 0.0 {
        2.0 * sum_pij2 / (sum_pg2 + sum_pp2)
    } else {
        0.0
    };
    let arand_error = (1.0 - arand_f).clamp(0.0, 1.0);

    (pq, vi_split.max(0.0), vi_merge.max(0.0), arand_error)
}

/// Evaluates predicted `u16` class volume against ground-truth `u16` class volume.
pub fn evaluate_volumes(
    pred: &[u16],
    gt: &[u16],
    dims: [usize; 3],
    apix_a: [f32; 3],
    pred_path: &str,
    gt_path: &str,
) -> Result<SegEvalReport> {
    let total = dims[0] * dims[1] * dims[2];
    if pred.len() != total || gt.len() != total {
        bail!("evaluate_volumes: buffer length mismatch for dims {:?}", dims);
    }
    let apix_nm = [apix_a[0] * 0.1, apix_a[1] * 0.1, apix_a[2] * 0.1];
    let max_vox_nm = apix_nm[0].max(apix_nm[1]).max(apix_nm[2]) as f64;
    let tau_adaptive = 2.0f64.max(max_vox_nm);

    let mut label_set: BTreeMap<u16, ()> = BTreeMap::new();
    for &v in gt.iter().chain(pred.iter()) {
        if v != 0 {
            label_set.insert(v, ());
        }
    }

    let mut classes = Vec::new();
    for &lid in label_set.keys() {
        let g_mask: Vec<bool> = gt.iter().map(|&v| v == lid).collect();
        let p_mask: Vec<bool> = pred.iter().map(|&v| v == lid).collect();
        let gt_voxels = g_mask.iter().filter(|&&b| b).count();
        let pred_voxels = p_mask.iter().filter(|&&b| b).count();
        let inter = g_mask.iter().zip(&p_mask).filter(|(&a, &b)| a && b).count();
        let union = gt_voxels + pred_voxels - inter;
        let dice = if gt_voxels + pred_voxels == 0 { 1.0 } else { 2.0 * inter as f64 / (gt_voxels + pred_voxels) as f64 };
        let iou = if union == 0 { 1.0 } else { inter as f64 / union as f64 };

        // Symmetric Surface Dice at adaptive tau and fixed 2 nm
        let g_surf = surface_voxels(&g_mask, dims);
        let p_surf = surface_voxels(&p_mask, dims);
        let g_surf_cnt = g_surf.iter().filter(|&&b| b).count();
        let p_surf_cnt = p_surf.iter().filter(|&&b| b).count();
        let (sd_adapt, sd_2nm) = if g_surf_cnt == 0 && p_surf_cnt == 0 {
            (1.0, 1.0)
        } else if g_surf_cnt == 0 || p_surf_cnt == 0 {
            (0.0, 0.0)
        } else {
            let d_to_p = edt_3d_nm(&p_surf, dims, apix_nm);
            let d_to_g = edt_3d_nm(&g_surf, dims, apix_nm);
            let mut hit_g_a = 0usize;
            let mut hit_g_2 = 0usize;
            let mut hit_p_a = 0usize;
            let mut hit_p_2 = 0usize;
            for i in 0..total {
                if g_surf[i] {
                    if (d_to_p[i] as f64) <= tau_adaptive { hit_g_a += 1; }
                    if (d_to_p[i] as f64) <= 2.0 { hit_g_2 += 1; }
                }
                if p_surf[i] {
                    if (d_to_g[i] as f64) <= tau_adaptive { hit_p_a += 1; }
                    if (d_to_g[i] as f64) <= 2.0 { hit_p_2 += 1; }
                }
            }
            let denom = (g_surf_cnt + p_surf_cnt) as f64;
            ((hit_g_a + hit_p_a) as f64 / denom, (hit_g_2 + hit_p_2) as f64 / denom)
        };

        // clDice / clRecall / clPrecision
        let g_skel = medial_skeleton(&g_mask, dims, apix_nm);
        let p_skel = medial_skeleton(&p_mask, dims, apix_nm);
        let gs_n = g_skel.iter().filter(|&&b| b).count();
        let ps_n = p_skel.iter().filter(|&&b| b).count();
        let cl_recall = if gs_n == 0 {
            if ps_n == 0 { 1.0 } else { 0.0 }
        } else {
            g_skel.iter().zip(&p_mask).filter(|(&s, &p)| s && p).count() as f64 / gs_n as f64
        };
        let cl_precision = if ps_n == 0 {
            if gs_n == 0 { 1.0 } else { 0.0 }
        } else {
            p_skel.iter().zip(&g_mask).filter(|(&s, &g)| s && g).count() as f64 / ps_n as f64
        };
        let cl_dice = if cl_recall + cl_precision > 0.0 {
            2.0 * cl_recall * cl_precision / (cl_recall + cl_precision)
        } else {
            0.0
        };

        // Instance metrics via 26-connected components
        let (g_comp, g_n) = label_components_26(&g_mask, dims);
        let (p_comp, p_n) = label_components_26(&p_mask, dims);
        let (pq_05, vi_split, vi_merge, arand_error) = instance_metrics(&g_comp, &p_comp);

        classes.push(ClassEvalReport {
            label: lid,
            gt_voxels,
            pred_voxels,
            dice,
            iou,
            surface_dice_adaptive: sd_adapt,
            surface_dice_2nm: sd_2nm,
            tau_adaptive_nm: tau_adaptive,
            cl_recall,
            cl_precision,
            cl_dice,
            pq_05,
            vi_split,
            vi_merge,
            arand_error,
            gt_components: g_n,
            pred_components: p_n,
        });
    }

    let k = classes.len().max(1) as f64;
    Ok(SegEvalReport {
        pred_path: pred_path.into(),
        gt_path: gt_path.into(),
        dims,
        apix_a,
        mean_dice: classes.iter().map(|c| c.dice).sum::<f64>() / k,
        mean_surface_dice_adaptive: classes.iter().map(|c| c.surface_dice_adaptive).sum::<f64>() / k,
        mean_surface_dice_2nm: classes.iter().map(|c| c.surface_dice_2nm).sum::<f64>() / k,
        mean_cl_dice: classes.iter().map(|c| c.cl_dice).sum::<f64>() / k,
        mean_pq_05: classes.iter().map(|c| c.pq_05).sum::<f64>() / k,
        classes,
        peak_rss_mib: grid::peak_rss_mib(),
    })
}

/// Reads a `Labels` stack from `.labels.tif` into a dense X-fastest `Vec<u16>`.
pub fn load_labels_u16(path: &Path) -> Result<(Vec<u16>, [usize; 3])> {
    let img = crate::tomo::pipeline::open(&path.to_string_lossy())?;
    let info = img.info();
    let (w, h, nz) = (info.width, info.height, info.size_z);
    let mut out = vec![0u16; w * h * nz];
    for z in 0..nz {
        let (page, s) = info.locate(0, z, 0);
        let p = img.page(page)?;
        let plane = &p[s.min(p.len() - 1)];
        let dst = &mut out[z * w * h..(z + 1) * w * h];
        use crate::image::Px;
        crate::with_plane!(&plane.data, src => {
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = v.to_f32().max(0.0).round() as u16;
            }
        });
    }
    Ok((out, [w, h, nz]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_perfect_and_shifted_sheet_metrics() {
        let dims = [24, 24, 16];
        let [nx, ny, nz] = dims;
        let mut gt = vec![0u16; nx * ny * nz];
        let mut pred_shift = vec![0u16; nx * ny * nz];
        for z in 2..14 {
            for x in 2..22 {
                gt[(z * ny + 10) * nx + x] = 1;
                gt[(z * ny + 11) * nx + x] = 1;
                // Shift by 1 voxel (1.0 nm @ 10 A/px) -> voxel Dice drops to 0.5, Surface Dice @ 2nm stays 1.0!
                pred_shift[(z * ny + 11) * nx + x] = 1;
                pred_shift[(z * ny + 12) * nx + x] = 1;
            }
        }
        let r_perf = evaluate_volumes(&gt, &gt, dims, [10.0; 3], "p", "g").unwrap();
        assert!((r_perf.mean_dice - 1.0).abs() < 1e-6);
        assert!((r_perf.mean_surface_dice_2nm - 1.0).abs() < 1e-6);
        assert!((r_perf.mean_pq_05 - 1.0).abs() < 1e-6);
        assert!(r_perf.classes[0].arand_error < 1e-6);

        let r_shift = evaluate_volumes(&pred_shift, &gt, dims, [10.0; 3], "p", "g").unwrap();
        assert!((r_shift.mean_dice - 0.5).abs() < 0.05);
        assert!((r_shift.mean_surface_dice_2nm - 1.0).abs() < 1e-6);
        assert!((r_shift.mean_pq_05 - 0.0).abs() < 1e-6); // IoU = 1/3 < 0.5
    }
}
