//! Memory-safe 3D physical scale-space and symmetric 3×3 Hessian eigenvalue utilities
//! for automated Cryo-ET morphological segmentation.

use rayon::prelude::*;

/// Robust median and MAD-derived standard deviation (`1.4826 * MAD`) from a subsampled slice.
pub fn robust_median_mad(v: &[f32]) -> (f32, f32) {
    let step = (v.len() / 500_000).max(1);
    let mut s: Vec<f32> = v.iter().step_by(step).copied().filter(|x| x.is_finite()).collect();
    if s.is_empty() {
        return (0.0, 1.0);
    }
    s.sort_by(f32::total_cmp);
    let med = s[s.len() / 2];
    let mut d: Vec<f32> = s.iter().map(|&x| (x - med).abs()).collect();
    d.sort_by(f32::total_cmp);
    (med, (1.4826 * d[d.len() / 2]).max(1e-12))
}

/// Robust median and MAD of strictly positive entries (for non-negative Hessian score fields).
pub fn robust_pos(v: &[f32]) -> (f32, f32) {
    let step = (v.len() / 500_000).max(1);
    let mut s: Vec<f32> = v.iter().step_by(step).copied().filter(|&x| x.is_finite() && x > 0.0).collect();
    if s.is_empty() {
        return (0.0, 0.0);
    }
    s.sort_by(f32::total_cmp);
    let med = s[s.len() / 2];
    let mut d: Vec<f32> = s.iter().map(|&x| (x - med).abs()).collect();
    d.sort_by(f32::total_cmp);
    (med, (1.4826 * d[d.len() / 2]).max(1e-12))
}

/// Separable 1D Gaussian kernel (normalized, radius = ceil(3 * sigma)).
pub fn gauss_kernel(sigma: f64) -> Vec<f32> {
    if sigma < 1e-3 {
        return vec![1.0];
    }
    let r = (3.0 * sigma).ceil().max(1.0) as isize;
    let k: Vec<f64> = (-r..=r).map(|i| (-(i * i) as f64 / (2.0 * sigma * sigma)).exp()).collect();
    let s: f64 = k.iter().sum();
    k.iter().map(|&v| (v / s) as f32).collect()
}

/// Anisotropic separable 3D Gaussian blur on `[nx, ny, nz]` (X fastest), edge-clamped.
pub fn gauss3_aniso(v: &[f32], dims: [usize; 3], sigmas: [f64; 3]) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    assert_eq!(v.len(), nx * ny * nz);
    let clamp = |i: isize, n: usize| i.clamp(0, n as isize - 1) as usize;

    // Pass X
    let kx = gauss_kernel(sigmas[0]);
    let rx = (kx.len() / 2) as isize;
    let mut a = vec![0f32; v.len()];
    if kx.len() == 1 {
        a.copy_from_slice(v);
    } else {
        a.par_chunks_mut(nx).zip(v.par_chunks(nx)).for_each(|(o, row)| {
            for x in 0..nx {
                let mut acc = 0.0f32;
                for (j, &w) in kx.iter().enumerate() {
                    acc += w * row[clamp(x as isize + j as isize - rx, nx)];
                }
                o[x] = acc;
            }
        });
    }

    // Pass Y
    let ky = gauss_kernel(sigmas[1]);
    let ry = (ky.len() / 2) as isize;
    let mut b = vec![0f32; v.len()];
    if ky.len() == 1 {
        b.copy_from_slice(&a);
    } else {
        b.par_chunks_mut(nx * ny).zip(a.par_chunks(nx * ny)).for_each(|(o, plane)| {
            for y in 0..ny {
                let dst = &mut o[y * nx..(y + 1) * nx];
                dst.fill(0.0);
                for (j, &w) in ky.iter().enumerate() {
                    let sy = clamp(y as isize + j as isize - ry, ny);
                    let src = &plane[sy * nx..(sy + 1) * nx];
                    for x in 0..nx {
                        dst[x] += w * src[x];
                    }
                }
            }
        });
    }

    // Pass Z
    let kz = gauss_kernel(sigmas[2]);
    let rz = (kz.len() / 2) as isize;
    if kz.len() == 1 {
        return b;
    }
    a.par_chunks_mut(nx * ny).enumerate().for_each(|(z, o)| {
        o.fill(0.0);
        for (j, &w) in kz.iter().enumerate() {
            let sz = clamp(z as isize + j as isize - rz, nz);
            let src = &b[sz * nx * ny..(sz + 1) * nx * ny];
            for i in 0..nx * ny {
                o[i] += w * src[i];
            }
        }
    });
    a
}

/// Resamples a 3D volume to target grid `m` via exact fractional-overlap box averaging
/// (anti-aliased downsample preserving exact half-voxel centroids on odd/non-integer scales).
pub fn resample_box(v: &[f32], n: [usize; 3], m: [usize; 3]) -> Vec<f32> {
    if n == m {
        return v.to_vec();
    }
    let [nx, ny, nz] = n;
    let [mx, my, mz] = m;
    let sx = nx as f64 / mx as f64;
    let sy = ny as f64 / my as f64;
    let sz = nz as f64 / mz as f64;
    // Precompute exact 1D intersection-length weights per output index along each axis
    let axis_spans = |in_n: usize, out_m: usize, s: f64| -> Vec<Vec<(usize, f64)>> {
        (0..out_m)
            .map(|i| {
                let a = i as f64 * s;
                let b = (i + 1) as f64 * s;
                let lo = (a.floor() as usize).min(in_n.saturating_sub(1));
                let hi = (b.ceil() as usize).clamp(lo + 1, in_n);
                let mut w = Vec::with_capacity(hi - lo);
                for k in lo..hi {
                    let ov = (b.min((k + 1) as f64) - a.max(k as f64)).max(0.0);
                    if ov > 1e-12 {
                        w.push((k, ov));
                    }
                }
                if w.is_empty() {
                    w.push((lo, 1.0));
                }
                w
            })
            .collect()
    };
    let wx = axis_spans(nx, mx, sx);
    let wy = axis_spans(ny, my, sy);
    let wz = axis_spans(nz, mz, sz);

    let mut out = vec![0f32; mx * my * mz];
    out.par_chunks_mut(mx * my).enumerate().for_each(|(z, plane)| {
        let sz_w = &wz[z];
        for y in 0..my {
            let sy_w = &wy[y];
            let row = y * mx;
            for x in 0..mx {
                let sx_w = &wx[x];
                let mut sum = 0.0f64;
                let mut wsum = 0.0f64;
                for &(zz, fz) in sz_w {
                    let zoff = zz * ny * nx;
                    for &(yy, fy) in sy_w {
                        let yoff = zoff + yy * nx;
                        let fzy = fz * fy;
                        for &(xx, fx) in sx_w {
                            let val = v[yoff + xx];
                            if val.is_finite() {
                                let w = fzy * fx;
                                sum += val as f64 * w;
                                wsum += w;
                            }
                        }
                    }
                }
                plane[row + x] = if wsum > 1e-12 { (sum / wsum) as f32 } else { 0.0 };
            }
        }
    });
    out
}

/// Downsamples a boolean mask from grid `n` to grid `m` via conservative footprint box-OR
/// (any source voxel overlapping the target voxel's footprint sets it `true`, preventing
/// Swiss-cheese holes in thin 1-voxel membrane sheets without extra morphological dilation).
pub fn downsample_mask_any(mask: &[bool], n: [usize; 3], m: [usize; 3]) -> Vec<bool> {
    if n == m {
        return mask.to_vec();
    }
    let [nx, ny, nz] = n;
    let [mx, my, mz] = m;
    let sx = nx as f64 / mx as f64;
    let sy = ny as f64 / my as f64;
    let sz = nz as f64 / mz as f64;
    let span = |in_n: usize, out_m: usize, s: f64| -> Vec<(usize, usize)> {
        (0..out_m)
            .map(|i| {
                let a = i as f64 * s;
                let b = (i + 1) as f64 * s;
                let lo = (a.floor() as usize).min(in_n.saturating_sub(1));
                let hi = (b.ceil() as usize).clamp(lo + 1, in_n);
                (lo, hi)
            })
            .collect()
    };
    let rx = span(nx, mx, sx);
    let ry = span(ny, my, sy);
    let rz = span(nz, mz, sz);

    let mut out = vec![false; mx * my * mz];
    out.par_chunks_mut(mx * my).enumerate().for_each(|(z, plane)| {
        let (z0, z1) = rz[z];
        for y in 0..my {
            let (y0, y1) = ry[y];
            let row = y * mx;
            for x in 0..mx {
                let (x0, x1) = rx[x];
                let mut any = false;
                'outer: for zz in z0..z1 {
                    let zoff = zz * ny * nx;
                    for yy in y0..y1 {
                        let yoff = zoff + yy * nx;
                        for xx in x0..x1 {
                            if mask[yoff + xx] {
                                any = true;
                                break 'outer;
                            }
                        }
                    }
                }
                plane[row + x] = any;
            }
        }
    });
    out
}

/// Upsamples a boolean mask from working grid `m` back to native grid `n` using voxel-center mapping.
pub fn upsample_mask(mask: &[bool], m: [usize; 3], n: [usize; 3]) -> Vec<bool> {
    if m == n {
        return mask.to_vec();
    }
    let [mx, my, mz] = m;
    let [nx, ny, nz] = n;
    let map_x: Vec<usize> = (0..nx).map(|i| (((i as f64 + 0.5) * mx as f64 / nx as f64) as usize).min(mx - 1)).collect();
    let map_y: Vec<usize> = (0..ny).map(|i| (((i as f64 + 0.5) * my as f64 / ny as f64) as usize).min(my - 1)).collect();
    let map_z: Vec<usize> = (0..nz).map(|i| (((i as f64 + 0.5) * mz as f64 / nz as f64) as usize).min(mz - 1)).collect();
    let mut out = vec![false; nx * ny * nz];
    out.par_chunks_mut(nx * ny).enumerate().for_each(|(z, plane)| {
        let mz_i = map_z[z] * my * mx;
        for y in 0..ny {
            let my_i = mz_i + map_y[y] * mx;
            let row = &mut plane[y * nx..(y + 1) * nx];
            for x in 0..nx {
                row[x] = mask[my_i + map_x[x]];
            }
        }
    });
    out
}

/// Upsamples a u16 label volume from working grid `m` to native grid `n` via voxel-center nearest mapping.
pub fn upsample_u16(src: &[u16], m: [usize; 3], n: [usize; 3]) -> Vec<u16> {
    if m == n {
        return src.to_vec();
    }
    let [mx, my, mz] = m;
    let [nx, ny, nz] = n;
    let map_x: Vec<usize> = (0..nx).map(|i| (((i as f64 + 0.5) * mx as f64 / nx as f64) as usize).min(mx - 1)).collect();
    let map_y: Vec<usize> = (0..ny).map(|i| (((i as f64 + 0.5) * my as f64 / ny as f64) as usize).min(my - 1)).collect();
    let map_z: Vec<usize> = (0..nz).map(|i| (((i as f64 + 0.5) * mz as f64 / nz as f64) as usize).min(mz - 1)).collect();
    let mut out = vec![0u16; nx * ny * nz];
    out.par_chunks_mut(nx * ny).enumerate().for_each(|(z, plane)| {
        let mz_i = map_z[z] * my * mx;
        for y in 0..ny {
            let my_i = mz_i + map_y[y] * mx;
            let row = &mut plane[y * nx..(y + 1) * nx];
            for x in 0..nx {
                row[x] = src[my_i + map_x[x]];
            }
        }
    });
    out
}

/// Computes an isotropic working grid targeting `target_a` Å/voxel, capped so the total
/// voxel count stays within `max_voxels` for bounded RAM and predictable speed.
pub fn work_grid_dims(n: [usize; 3], apix_a: [f32; 3], target_a: f32, max_voxels: usize) -> ([usize; 3], [f32; 3]) {
    let mut m = [0usize; 3];
    for a in 0..3 {
        let ratio = (target_a / apix_a[a].max(0.1)).max(1.0);
        m[a] = ((n[a] as f32 / ratio).round() as usize).clamp(4, n[a]);
    }
    let total = m[0] * m[1] * m[2];
    if total > max_voxels && max_voxels > 0 {
        let s = (total as f64 / max_voxels as f64).cbrt();
        for a in 0..3 {
            m[a] = ((m[a] as f64 / s).floor() as usize).clamp(4, n[a]);
        }
    }
    let work_apix = std::array::from_fn(|a| apix_a[a] * (n[a] as f32 / m[a] as f32));
    (m, work_apix)
}

/// Exact analytical eigenvalues of a symmetric 3×3 matrix `[hxx, hyy, hzz, hxy, hxz, hyz]`
/// sorted by ascending absolute magnitude `|l[0]| <= |l[1]| <= |l[2]|`, plus the unit
/// eigenvectors for `l[0]` (principal tangent) and `l[2]` (principal normal).
pub fn eigen3_sorted(h: [f32; 6]) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let [a, b, c, d, e, f] = h.map(|x| x as f64);
    let p1 = d * d + e * e + f * f;
    let q = (a + b + c) / 3.0;
    let p2 = (a - q).powi(2) + (b - q).powi(2) + (c - q).powi(2) + 2.0 * p1;
    let p = (p2 / 6.0).sqrt();
    let mut l = if p < 1e-12 {
        [a, b, c]
    } else {
        let bm = [(a - q) / p, (b - q) / p, (c - q) / p, d / p, e / p, f / p];
        let det = bm[0] * (bm[1] * bm[2] - bm[5] * bm[5])
            - bm[3] * (bm[3] * bm[2] - bm[5] * bm[4])
            + bm[4] * (bm[3] * bm[5] - bm[1] * bm[4]);
        let r = (det / 2.0).clamp(-1.0, 1.0);
        let phi = r.acos() / 3.0;
        let l1 = q + 2.0 * p * phi.cos();
        let l3 = q + 2.0 * p * (phi + 2.0 * std::f64::consts::PI / 3.0).cos();
        [l1, 3.0 * q - l1 - l3, l3]
    };
    l.sort_by(|x, y| x.abs().total_cmp(&y.abs()));

    let eigvec = |lam: f64| -> [f32; 3] {
        let m = [[a - lam, d, e], [d, b - lam, f], [e, f, c - lam]];
        let cross = |u: [f64; 3], v: [f64; 3]| {
            [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
        };
        let cands = [cross(m[0], m[1]), cross(m[0], m[2]), cross(m[1], m[2])];
        let best = cands
            .iter()
            .max_by(|u, v| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).total_cmp(&(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])))
            .unwrap();
        let len = (best[0] * best[0] + best[1] * best[1] + best[2] * best[2]).sqrt();
        if len < 1e-18 {
            [0.0, 0.0, 1.0]
        } else {
            [(best[0] / len) as f32, (best[1] / len) as f32, (best[2] / len) as f32]
        }
    };
    (l.map(|x| x as f32), eigvec(l[0]), eigvec(l[2]))
}

/// Computes physical-scale 3D Hessian components `[hxx, hyy, hzz, hxy, hxz, hyz]` at `(x, y, z)`
/// scaled by `scale_nm^2` so responses compare across scales.
#[inline]
pub fn hessian_at(g: &[f32], dims: [usize; 3], apix_nm: [f32; 3], scale_nm: f32, x: usize, y: usize, z: usize) -> [f32; 6] {
    let [nx, ny, _] = dims;
    let plane = nx * ny;
    let i = z * plane + y * nx + x;
    let at = |dx: isize, dy: isize, dz: isize| -> f32 {
        g[(i as isize + dx + dy * nx as isize + dz * plane as isize) as usize]
    };
    let c = g[i];
    let s2 = scale_nm * scale_nm;
    let inv_xx = s2 / (apix_nm[0] * apix_nm[0]).max(1e-6);
    let inv_yy = s2 / (apix_nm[1] * apix_nm[1]).max(1e-6);
    let inv_zz = s2 / (apix_nm[2] * apix_nm[2]).max(1e-6);
    let inv_xy = s2 / (4.0 * apix_nm[0] * apix_nm[1]).max(1e-6);
    let inv_xz = s2 / (4.0 * apix_nm[0] * apix_nm[2]).max(1e-6);
    let inv_yz = s2 / (4.0 * apix_nm[1] * apix_nm[2]).max(1e-6);
    [
        (at(1, 0, 0) - 2.0 * c + at(-1, 0, 0)) * inv_xx,
        (at(0, 1, 0) - 2.0 * c + at(0, -1, 0)) * inv_yy,
        (at(0, 0, 1) - 2.0 * c + at(0, 0, -1)) * inv_zz,
        (at(1, 1, 0) - at(1, -1, 0) - at(-1, 1, 0) + at(-1, -1, 0)) * inv_xy,
        (at(1, 0, 1) - at(1, 0, -1) - at(-1, 0, 1) + at(-1, 0, -1)) * inv_xz,
        (at(0, 1, 1) - at(0, 1, -1) - at(0, -1, 1) + at(0, -1, -1)) * inv_yz,
    ]
}

/// 26-connected component filter dropping components with fewer than `min_voxels`.
pub fn clean_components_26(mask: &[bool], dims: [usize; 3], min_voxels: usize) -> (Vec<bool>, usize) {
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let mut seen = vec![false; n];
    let mut keep = vec![false; n];
    let mut stack = Vec::new();
    let mut comp = Vec::new();
    let mut kept_count = 0usize;
    for start in 0..n {
        if !mask[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        comp.clear();
        while let Some(i) = stack.pop() {
            comp.push(i);
            let x = i % nx;
            let y = (i / nx) % ny;
            let z = i / (nx * ny);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(nx - 1);
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(ny - 1);
            let z0 = z.saturating_sub(1);
            let z1 = (z + 1).min(nz - 1);
            for zz in z0..=z1 {
                let zoff = zz * ny * nx;
                for yy in y0..=y1 {
                    let yoff = zoff + yy * nx;
                    for xx in x0..=x1 {
                        let j = yoff + xx;
                        if mask[j] && !seen[j] {
                            seen[j] = true;
                            stack.push(j);
                        }
                    }
                }
            }
        }
        if comp.len() >= min_voxels {
            kept_count += 1;
            for &idx in &comp {
                keep[idx] = true;
            }
        }
    }
    (keep, kept_count)
}

/// Morphological 3D binary dilation by an integer voxel radius `r` (separable box approximation, very fast).
pub fn dilate_box(mask: &[bool], dims: [usize; 3], rx: usize, ry: usize, rz: usize) -> Vec<bool> {
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let mut a = vec![false; n];
    a.par_chunks_mut(nx).zip(mask.par_chunks(nx)).for_each(|(o, row)| {
        for x in 0..nx {
            let x0 = x.saturating_sub(rx);
            let x1 = (x + rx).min(nx - 1);
            o[x] = row[x0..=x1].iter().any(|&b| b);
        }
    });
    let mut b = vec![false; n];
    b.par_chunks_mut(nx * ny).zip(a.par_chunks(nx * ny)).for_each(|(o, plane)| {
        for y in 0..ny {
            let y0 = y.saturating_sub(ry);
            let y1 = (y + ry).min(ny - 1);
            let dst = &mut o[y * nx..(y + 1) * nx];
            for yy in y0..=y1 {
                let src = &plane[yy * nx..(yy + 1) * nx];
                for x in 0..nx {
                    dst[x] |= src[x];
                }
            }
        }
    });
    a.par_chunks_mut(nx * ny).enumerate().for_each(|(z, o)| {
        o.fill(false);
        let z0 = z.saturating_sub(rz);
        let z1 = (z + rz).min(nz - 1);
        for zz in z0..=z1 {
            let src = &b[zz * nx * ny..(zz + 1) * nx * ny];
            for i in 0..nx * ny {
                o[i] |= src[i];
            }
        }
    });
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_box_uses_exact_fractional_overlap_weights() {
        // Codex M4 counterexample: [0, 1, 0] downsampled 3 -> 2 MUST give [1/3, 1/3]
        // (each output bin spans 1.5 input voxels: 1.0 of zero + 0.5 of one -> 0.5 / 1.5 = 1/3!).
        let v = vec![0.0f32, 1.0, 0.0];
        let out = resample_box(&v, [3, 1, 1], [2, 1, 1]);
        assert_eq!(out.len(), 2);
        assert!((out[0] - 1.0 / 3.0).abs() < 1e-5, "expected 1/3, got {}", out[0]);
        assert!((out[1] - 1.0 / 3.0).abs() < 1e-5, "expected 1/3, got {}", out[1]);
    }

    #[test]
    fn downsample_mask_any_preserves_thin_sheet_without_holes() {
        // 1-voxel thin sheet at x=4 in a 9x4x4 grid downsampled to 6x4x4 (non-integer 1.5x)
        let mut mask = vec![false; 9 * 4 * 4];
        for z in 0..4 {
            for y in 0..4 {
                mask[(z * 4 + y) * 9 + 4] = true;
            }
        }
        let ds = downsample_mask_any(&mask, [9, 4, 4], [6, 4, 4]);
        for z in 0..4 {
            for y in 0..4 {
                let any_row = (0..6).any(|x| ds[(z * 4 + y) * 6 + x]);
                assert!(any_row, "thin sheet must never develop holes at (y={y}, z={z})");
            }
        }
    }
}
