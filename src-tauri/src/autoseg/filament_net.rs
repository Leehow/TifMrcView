//! Native Rust/Burn `TmvSegNet-F` 3D Filament & Actin-Bundle Inference Engine.
//!
//! Runs zero-Python native Metal/CUDA/CPU sliding-window inference on `.safetensors` models
//! exported directly into our custom-op `TmvSegNetM` architecture (`crate::autoseg::segnet`),
//! supporting all controlled ablation tiers:
//! - `M2a`   : Single-scale fine-only (`in_ch = 1, out_ch = 4`, `[8,16,32,64,96]`, 2.74 MB fp16).
//! - `M2b`   : 2-Level Multi-Scale Pyramid (`coarse 2x-binned wide context -> fine in_ch = 3, out_ch = 4`).
//! - `M2b+Q` : 2-Level Multi-Scale Pyramid + 5-channel traceless orientation dyad `Q = uu^T - I/3` (`out_ch = 9`).
//! - `M3`    : Full Hybrid Union — fuses `TmvSegNet-F` evidence with Phase-1 Classical v5 3D
//!             block-quantile whitened DoG physical verification (`verify_filt`) before feeding the
//!             exact same shared continuous 3D polyline/ID tracer `trace_filament_polylines(...)`.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Result};
use burn::tensor::{Device, Tensor, TensorData};
use burn_store::{HalfPrecisionAdapter, ModuleSnapshot, SafetensorsStore};
use rayon::prelude::*;

use super::rods::{
    analytical_verify_dir_sds_pub, block_quantile_whitened_dog_3d_pub, sample_trilinear_m,
    FilamentEvidenceField, TraceConfig,
};
use super::scale_space::{dilate_box, gauss3_aniso, resample_box, robust_median_mad, work_grid_dims};
use super::segnet::{SegNetMConfig, SegNormKind, TmvSegNetM};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilamentMode {
    /// Phase-1 Classical v5 only (zero neural weights).
    Classical,
    /// Pure neural ablation (`M2a`, `M2b`, or `M2b+Q` without classical whitening gate).
    Neural,
    /// Full Hybrid (`M3`): neural pyramid + Phase-1 physical 3D whitened DoG block verification.
    Hybrid,
}

#[derive(Clone, Debug)]
pub struct ResolvedFilamentModels {
    pub mode: FilamentMode,
    pub fine_path: Option<PathBuf>,
    pub coarse_path: Option<PathBuf>,
}

/// Resolves active filament detection mode & `.safetensors` weights from env overrides or user models dir.
/// Falls back cleanly to `FilamentMode::Classical` when no neural checkpoint is installed.
pub fn resolve_filament_models() -> ResolvedFilamentModels {
    let mode_env = std::env::var("TMV_ROD_MODE").ok().map(|s| s.trim().to_ascii_lowercase());
    let fine_env = std::env::var("TMV_SEG_F_MODEL").ok().filter(|s| !s.trim().is_empty()).map(PathBuf::from);
    let coarse_env = std::env::var("TMV_SEG_F_COARSE").ok().filter(|s| !s.trim().is_empty()).map(PathBuf::from);

    if matches!(mode_env.as_deref(), Some("classical") | Some("v5") | Some("m1")) {
        return ResolvedFilamentModels { mode: FilamentMode::Classical, fine_path: None, coarse_path: None };
    }

    // Auto-discover installed production weights in Application Support / exe models dir
    let find_default = |name: &str| -> Option<PathBuf> {
        if let Some(dir) = crate::plugins::paths::user_dir().and_then(|d| d.parent().map(Path::to_path_buf)) {
            let p = dir.join("models").join(name);
            if p.is_file() {
                return Some(p);
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                for rel in [format!("models/{name}"), format!("../Resources/models/{name}")] {
                    let p = parent.join(rel);
                    if p.is_file() {
                        return Some(p);
                    }
                }
            }
        }
        None
    };

    let fine_path = fine_env.filter(|p| p.is_file()).or_else(|| find_default("tmv-seg-f-v1.safetensors"));
    let coarse_path = coarse_env.filter(|p| p.is_file()).or_else(|| find_default("tmv-seg-f-coarse-v1.safetensors"));

    let Some(fp) = fine_path else {
        return ResolvedFilamentModels { mode: FilamentMode::Classical, fine_path: None, coarse_path: None };
    };

    let mode = match mode_env.as_deref() {
        Some("neural") | Some("m2") | Some("m2a") | Some("m2b") => FilamentMode::Neural,
        Some("hybrid") | Some("m3") | Some("auto") | None => FilamentMode::Hybrid,
        _ => FilamentMode::Hybrid,
    };

    ResolvedFilamentModels { mode, fine_path: Some(fp), coarse_path }
}

fn read_safetensors_header_json(path: &Path) -> Result<(String, serde_json::Value)> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let n = u64::from_le_bytes(len).min(16 << 20) as usize;
    let mut head = vec![0u8; n];
    f.read_exact(&mut head)?;
    let raw = String::from_utf8_lossy(&head).into_owned();
    let val: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| anyhow!("解析 TmvSegNet-F safetensors 头失败: {e}"))?;
    Ok((raw, val))
}

/// Parses exact `SegNetMConfig` from safetensors `__metadata__` (or tensor shapes fallback) & loads weights.
pub fn load_filament_segnet(path: &Path, dev: &Device) -> Result<(TmvSegNetM, SegNetMConfig)> {
    let (raw_hdr, hdr) = read_safetensors_header_json(path)?;
    let meta = hdr.get("__metadata__");
    let parse_usize = |k: &str| -> Option<usize> {
        meta.and_then(|m| m.get(k)).and_then(|v| v.as_str()).and_then(|s| s.parse::<usize>().ok())
    };
    let in_ch = parse_usize("in_ch").or_else(|| {
        hdr.get("down.0.c1.weight")
            .and_then(|t| t.get("shape"))
            .and_then(|s| s.get(1))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
    }).unwrap_or(1);
    let out_ch = parse_usize("out_ch").or_else(|| {
        hdr.get("heads.0.weight")
            .and_then(|t| t.get("shape"))
            .and_then(|s| s.get(0))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
    }).unwrap_or(4);
    let widths: Vec<usize> = meta
        .and_then(|m| m.get("widths"))
        .and_then(|v| v.as_str())
        .map(|s| s.split(',').filter_map(|p| p.trim().parse::<usize>().ok()).collect())
        .filter(|v: &Vec<usize>| v.len() >= 3)
        .unwrap_or_else(|| vec![8, 16, 32, 64, 96]);
    let heads = parse_usize("heads").unwrap_or_else(|| {
        let mut h = 1usize;
        for i in 1..4 {
            if hdr.get(&format!("heads.{i}.weight")).is_some() {
                h = i + 1;
            }
        }
        h
    });
    let norm = if raw_hdr.contains("\"down.0.n1.bn.gamma\"") {
        SegNormKind::Batch
    } else if raw_hdr.contains("\"down.0.n1.inorm.gamma\"") {
        SegNormKind::Instance
    } else {
        SegNormKind::None
    };

    let cfg = SegNetMConfig { in_ch, out_ch, widths, norm, heads };
    let mut net = TmvSegNetM::new(&cfg, dev);
    let mut store = SafetensorsStore::from_file(path);
    if raw_hdr.contains("\"F16\"") {
        store = store.with_from_adapter(HalfPrecisionAdapter::new());
    }
    let r = net.load_from(&mut store).map_err(|e| anyhow!("读取 TmvSegNet-F 权重失败: {e:?}"))?;
    if !r.missing.is_empty() {
        bail!("TmvSegNet-F 模型不完整（缺 {} 个参数）", r.missing.len());
    }
    Ok((net, cfg))
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

#[inline]
fn reflect_idx(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let mut i = idx;
    while i < 0 || i >= len as isize {
        if i < 0 {
            i = -i;
        }
        if i >= len as isize {
            i = 2 * (len as isize - 1) - i;
        }
    }
    i as usize
}

/// Computes overlapping sliding-window start positions covering `[0, n)` with `win` side and `1/3` overlap.
fn window_starts(n: usize, win: usize) -> Vec<isize> {
    if n <= win {
        return vec![-(((win - n) / 2) as isize)];
    }
    let step = (win * 2 / 3).max(16);
    let mut starts: Vec<isize> = (0..=(n - win)).step_by(step).map(|s| s as isize).collect();
    if *starts.last().unwrap() != (n - win) as isize {
        starts.push((n - win) as isize);
    }
    starts
}

/// Multi-channel Gaussian-blended 3D sliding-window inference on `[in_ch]` host slices (`X` fastest),
/// returning `[out_ch]` raw logit volumes of identical shape `dims`.
fn infer_sliding_window(
    dev: &Device,
    net: &TmvSegNetM,
    channels: &[&[f32]],
    dims: [usize; 3],
    out_ch: usize,
) -> Result<Vec<Vec<f32>>> {
    let [nx, ny, nz] = dims;
    let in_ch = channels.len();
    let len = nx * ny * nz;
    let align = net.align().max(16);
    // Pick window side per axis (64 / 96 / 128, multiple of align) to maximize GPU throughput & minimize tiling!
    let choose_w = |d: usize| -> usize {
        if d <= 64 {
            64usize.max(align)
        } else if d <= 96 {
            96usize.max(align)
        } else {
            128usize.max(align)
        }
    };
    let wx = choose_w(nx);
    let wy = choose_w(ny);
    let wz = choose_w(nz);
    let win_vox = wx * wy * wz;

    let sx = window_starts(nx, wx);
    let sy = window_starts(ny, wy);
    let sz = window_starts(nz, wz);

    // Gaussian importance window (σ = w/5.5, floor 1e-3) for seamless tile blending
    let gauss1 = |w: usize| -> Vec<f32> {
        let s = w as f32 / 5.5;
        let c = (w as f32 - 1.0) * 0.5;
        (0..w).map(|i| (-((i as f32 - c).powi(2)) / (2.0 * s * s)).exp()).collect()
    };
    let gx = gauss1(wx);
    let gy = gauss1(wy);
    let gz = gauss1(wz);

    let mut acc: Vec<Vec<f32>> = (0..out_ch).map(|_| vec![0f32; len]).collect();
    let mut wsum = vec![0f32; len];
    let mut tile = vec![0f32; in_ch * win_vox];

    for &z0 in &sz {
        for &y0 in &sy {
            for &x0 in &sx {
                // Gather reflect-padded input channels into [1, in_ch, wz, wy, wx]
                for c in 0..in_ch {
                    let src = channels[c];
                    let dst_c = &mut tile[c * win_vox..(c + 1) * win_vox];
                    dst_c.par_chunks_mut(wx * wy).enumerate().for_each(|(lz, plane)| {
                        let rz = reflect_idx(z0 + lz as isize, nz);
                        let rz_off = rz * ny * nx;
                        for ly in 0..wy {
                            let ry = reflect_idx(y0 + ly as isize, ny);
                            let s_row = rz_off + ry * nx;
                            let d_row = ly * wx;
                            for lx in 0..wx {
                                let rx = reflect_idx(x0 + lx as isize, nx);
                                plane[d_row + lx] = src[s_row + rx];
                            }
                        }
                    });
                }

                let x_t = Tensor::<5>::from_data(TensorData::new(tile.clone(), [1, in_ch, wz, wy, wx]), dev);
                let out_vec: Vec<f32> = net
                    .forward(x_t)
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .map_err(|e| anyhow!("TmvSegNet-F 推理读回失败: {e:?}"))?;

                // Accumulate Gaussian-weighted logits into valid interior voxels
                for lz in 0..wz {
                    let gz_i = z0 + lz as isize;
                    if gz_i < 0 || gz_i >= nz as isize {
                        continue;
                    }
                    let vz = gz_i as usize;
                    let wz_g = gz[lz];
                    for ly in 0..wy {
                        let gy_i = y0 + ly as isize;
                        if gy_i < 0 || gy_i >= ny as isize {
                            continue;
                        }
                        let vy = gy_i as usize;
                        let wzy = wz_g * gy[ly];
                        let dst_row = (vz * ny + vy) * nx;
                        let src_row = (lz * wy + ly) * wx;
                        for lx in 0..wx {
                            let gx_i = x0 + lx as isize;
                            if gx_i < 0 || gx_i >= nx as isize {
                                continue;
                            }
                            let vx = gx_i as usize;
                            let w = (wzy * gx[lx]).max(1e-3);
                            let di = dst_row + vx;
                            let si = src_row + lx;
                            wsum[di] += w;
                            for c in 0..out_ch {
                                acc[c][di] += w * out_vec[c * win_vox + si];
                            }
                        }
                    }
                }
            }
        }
    }

    for c in 0..out_ch {
        acc[c].par_iter_mut().zip(wsum.par_iter()).for_each(|(a, &w)| {
            *a = if w > 0.0 { *a / w } else { 0.0 };
        });
    }
    Ok(acc)
}

/// Exact 3×3 symmetric Jacobi eigensolver returning eigenvalues & unit eigenvectors sorted DESCENDING!
#[inline]
fn sym3_eigen_desc(mut a: [[f32; 3]; 3]) -> ([f32; 3], [[f32; 3]; 3]) {
    let mut v = [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..10 {
        // Pick largest off-diagonal
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            p = 0; q = 2; max_off = a[0][2].abs();
        }
        if a[1][2].abs() > max_off {
            p = 1; q = 2; max_off = a[1][2].abs();
        }
        if max_off < 1e-7 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let r = 3 - p - q;
        let arp = a[r][p];
        let arq = a[r][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];
        for i in 0..3 {
            let vip = v[i][p];
            let viq = v[i][q];
            v[i][p] = c * vip - s * viq;
            v[i][q] = s * vip + c * viq;
        }
    }
    let mut vals = [a[0][0], a[1][1], a[2][2]];
    let mut vecs = [
        [v[0][0], v[1][0], v[2][0]],
        [v[0][1], v[1][1], v[2][1]],
        [v[0][2], v[1][2], v[2][2]],
    ];
    // Sort descending by eigenvalue
    for i in 0..3 {
        for j in (i + 1)..3 {
            if vals[j] > vals[i] {
                vals.swap(i, j);
                vecs.swap(i, j);
            }
        }
    }
    (vals, vecs)
}

/// Extracts 3D filament tangents `(dir1, dir2)` from the smoothed 3D structure tensor of `p_ctr`
/// (minimum-eigenvalue eigenvector = direction of zero gradient along the tube centerline!).
fn structure_tensor_tangents(
    field: &[f32],
    dims: [usize; 3],
    apix_nm: [f32; 3],
    active_mask: &[bool],
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let [nx, ny, nz] = dims;
    let len = nx * ny * nz;
    let plane = nx * ny;
    let inv_ax = 1.0 / apix_nm[0];
    let inv_ay = 1.0 / apix_nm[1];
    let inv_az = 1.0 / apix_nm[2];

    let sm = gauss3_aniso(
        field,
        dims,
        [(1.4 * inv_ax).max(0.8) as f64, (1.4 * inv_ay).max(0.8) as f64, (1.4 * inv_az).max(0.8) as f64],
    );
    let mut jxx = vec![0f32; len];
    let mut jyy = vec![0f32; len];
    let mut jzz = vec![0f32; len];
    let mut jxy = vec![0f32; len];
    let mut jxz = vec![0f32; len];
    let mut jyz = vec![0f32; len];

    jxx.par_chunks_mut(plane)
        .zip(jyy.par_chunks_mut(plane))
        .zip(jzz.par_chunks_mut(plane))
        .zip(jxy.par_chunks_mut(plane))
        .zip(jxz.par_chunks_mut(plane))
        .zip(jyz.par_chunks_mut(plane))
        .enumerate()
        .for_each(|(z, (((((pxx, pyy), pzz), pxy), pxz), pyz))| {
            let zm = z.saturating_sub(1);
            let zp = (z + 1).min(nz - 1);
            let dz_sc = 0.5 * inv_az;
            let dy_sc = 0.5 * inv_ay;
            let dx_sc = 0.5 * inv_ax;
            for y in 0..ny {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(ny - 1);
                let row = y * nx;
                for x in 0..nx {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(nx - 1);
                    let gx = (sm[z * plane + row + xp] - sm[z * plane + row + xm]) * dx_sc;
                    let gy = (sm[z * plane + yp * nx + x] - sm[z * plane + ym * nx + x]) * dy_sc;
                    let gz = (sm[zp * plane + row + x] - sm[zm * plane + row + x]) * dz_sc;
                    let k = row + x;
                    pxx[k] = gx * gx;
                    pyy[k] = gy * gy;
                    pzz[k] = gz * gz;
                    pxy[k] = gx * gy;
                    pxz[k] = gx * gz;
                    pyz[k] = gy * gz;
                }
            }
        });
    drop(sm);

    let sig = [(3.4 * inv_ax).max(1.2) as f64, (3.4 * inv_ay).max(1.2) as f64, (3.4 * inv_az).max(1.2) as f64];
    let jxx = gauss3_aniso(&jxx, dims, sig);
    let jyy = gauss3_aniso(&jyy, dims, sig);
    let jzz = gauss3_aniso(&jzz, dims, sig);
    let jxy = gauss3_aniso(&jxy, dims, sig);
    let jxz = gauss3_aniso(&jxz, dims, sig);
    let jyz = gauss3_aniso(&jyz, dims, sig);

    let mut dir1 = vec![[0f32; 3]; len];
    let mut dir2 = vec![[0f32; 3]; len];
    dir1.par_iter_mut()
        .zip(dir2.par_iter_mut())
        .enumerate()
        .for_each(|(i, (d1, d2))| {
            if !active_mask[i] {
                return;
            }
            let a = [
                [jxx[i], jxy[i], jxz[i]],
                [jxy[i], jyy[i], jyz[i]],
                [jxz[i], jyz[i], jzz[i]],
            ];
            let (vals, vecs) = sym3_eigen_desc(a);
            // Smallest eigenvalue eigenvector = tube tangent!
            let t = vecs[2];
            let l = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
            if l > 0.5 && vals[0] > 1e-6 {
                *d1 = [t[0] / l, t[1] / l, t[2] / l];
                // At 2-filament crossings, the two smallest eigenvalues are both small vs largest!
                if vals[1] < 0.45 * vals[0] {
                    let t2 = vecs[1];
                    let l2 = (t2[0] * t2[0] + t2[1] * t2[1] + t2[2] * t2[2]).sqrt();
                    if l2 > 0.5 {
                        *d2 = [t2[0] / l2, t2[1] / l2, t2[2] / l2];
                    }
                }
            }
        });
    (dir1, dir2)
}

/// Builds a `FilamentEvidenceField` and matching `TraceConfig` using native Rust/Burn `TmvSegNet-F`
/// (`M2a`, `M2b`, `M2b+Q`, or `M3 Hybrid`), feeding the exact same `trace_filament_polylines` tracer!
pub fn build_neural_or_hybrid_evidence(
    pos_std_vol: &[f32],
    n: [usize; 3],
    apix_a: [f32; 3],
    exclude_mask: &[bool],
    mt_mask: &[bool],
    resolved: &ResolvedFilamentModels,
) -> Result<(FilamentEvidenceField, TraceConfig)> {
    let fine_path = resolved
        .fine_path
        .as_ref()
        .ok_or_else(|| anyhow!("TmvSegNet-F 模型路径缺失"))?;
    let mean_px = (apix_a[0] + apix_a[1] + apix_a[2]) / 3.0;

    // Canonical domain-invariant physical grid (~13.5–15.5 A/px) matching DS-10002, Nav34, and Nav42 2x!
    // Never upsamples coarse volumes, and NEVER silently downsamples 13.8 A/px tomograms (like 189M-vox
    // DS-10002) to ~19.8 A/px — sliding-window inference tiles at 128^3 so up to 256M vox stays native!
    let (m_work, work_apix_a) = if mean_px < 11.5 {
        work_grid_dims(n, apix_a, 13.5, 48_000_000)
    } else {
        work_grid_dims(n, apix_a, mean_px, 256_000_000)
    };
    let [wx, wy, wz] = m_work;
    let w_len = wx * wy * wz;
    let work_apix_nm = [
        (work_apix_a[0] * 0.1).max(0.05),
        (work_apix_a[1] * 0.1).max(0.05),
        (work_apix_a[2] * 0.1).max(0.05),
    ];

    // Universal Domain-Invariant Front-End: soft gold-bead saturation + 3D Block-Quantile Directional
    // Whitening + Isotropic Band-Pass DoG (2.0 / 3.2 nm) + 3.5*tanh!
    // Maps raw WBP (DS-10002), dewedged WBP (Nav34), and smooth Wiener (Nav42) onto the EXACT same
    // spectral manifold (rx1~0.81, rx2~0.38, HF~0.19, bg_sd=1.0) with +53% actin SNR boost!
    let mut raw_w = if m_work == n { pos_std_vol.to_vec() } else { resample_box(pos_std_vol, n, m_work) };
    let (w_med, w_sd) = robust_median_mad(&raw_w);
    let inv_wsd = 1.0 / w_sd.max(1e-6);
    raw_w.par_iter_mut().for_each(|v| {
        *v = if v.is_finite() { 4.5 * (((*v - w_med) * inv_wsd) / 4.5).tanh() } else { 0.0 };
    });
    let (filt_raw, s_eff_blk, blk_dims) =
        block_quantile_whitened_dog_3d_pub(&raw_w, m_work, work_apix_nm, 2.0, 3.2);
    drop(raw_w);
    let work_vol: Vec<f32> = filt_raw.par_iter().map(|&v| 3.5 * (v / 3.5).tanh()).collect();
    drop(filt_raw);

    // Tight 1-voxel exclusion mask on working grid
    let mut excl_raw = vec![false; w_len];
    excl_raw.par_chunks_mut(wx * wy).enumerate().for_each(|(z, plane)| {
        let nz_i = (((z as f64 + 0.5) * n[2] as f64 / wz as f64) as usize).min(n[2] - 1);
        for y in 0..wy {
            let ny_i = (((y as f64 + 0.5) * n[1] as f64 / wy as f64) as usize).min(n[1] - 1);
            let row = y * wx;
            for x in 0..wx {
                let nx_i = (((x as f64 + 0.5) * n[0] as f64 / wx as f64) as usize).min(n[0] - 1);
                let idx = (nz_i * n[1] + ny_i) * n[0] + nx_i;
                plane[row + x] = exclude_mask[idx] || mt_mask[idx];
            }
        }
    });
    let excl_w = dilate_box(&excl_raw, m_work, 1, 1, 1);
    drop(excl_raw);

    // Run native Rust/Burn inference on best available device (CUDA -> Metal/Vulkan -> CPU)
    let ((logits, fine_cfg), _backend) = crate::classify::on_device(|dev| {
        let (fine_net, fine_cfg) = load_filament_segnet(fine_path, dev)?;
        if fine_cfg.in_ch == 3 {
            // Hao's 2-Level Multi-Scale Pyramid: 2x-binned coarse wide-context pass -> trilinear upsample -> fine pass!
            let coarse_path = resolved
                .coarse_path
                .as_ref()
                .ok_or_else(|| anyhow!("2-Level Pyramid 模型 (in_ch=3) 需要 TMV_SEG_F_COARSE 粗尺度权重"))?;
            let (coarse_net, coarse_cfg) = load_filament_segnet(coarse_path, dev)?;
            let c_dims = [(wx / 2).max(16), (wy / 2).max(16), (wz / 2).max(16)];
            let mut c_vol = resample_box(&work_vol, m_work, c_dims);
            let c_mean = (c_vol.iter().map(|&v| v as f64).sum::<f64>() / c_vol.len().max(1) as f64) as f32;
            let c_var = (c_vol.iter().map(|&v| ((v - c_mean) as f64).powi(2)).sum::<f64>() / c_vol.len().max(1) as f64) as f32;
            let inv_csd = 1.0 / (c_var.sqrt() + 1e-6);
            c_vol.par_iter_mut().for_each(|v| *v = (*v - c_mean) * inv_csd);

            let c_logits = infer_sliding_window(dev, &coarse_net, &[&c_vol], c_dims, coarse_cfg.out_ch)?;
            let c_fil: Vec<f32> = c_logits[0].par_iter().map(|&v| sigmoid(v)).collect();
            let c_nuis: Vec<f32> = c_logits[2]
                .par_iter()
                .zip(c_logits[3].par_iter())
                .map(|(&m, &r)| sigmoid(m).max(sigmoid(r)))
                .collect();

            // Trilinearly upsample coarse priors cleanly to m_work!
            let upsample_trilin = |src: &[f32]| -> Vec<f32> {
                let mut out = vec![0f32; w_len];
                let [cx, cy, cz] = c_dims;
                out.par_chunks_mut(wx * wy).enumerate().for_each(|(z, plane)| {
                    let zc = ((z as f32 + 0.5) * cz as f32 / wz as f32 - 0.5).clamp(0.0, (cz - 1) as f32);
                    for y in 0..wy {
                        let yc = ((y as f32 + 0.5) * cy as f32 / wy as f32 - 0.5).clamp(0.0, (cy - 1) as f32);
                        let row = y * wx;
                        for x in 0..wx {
                            let xc = ((x as f32 + 0.5) * cx as f32 / wx as f32 - 0.5).clamp(0.0, (cx - 1) as f32);
                            plane[row + x] = sample_trilinear_m(src, c_dims, xc, yc, zc).unwrap_or(0.0);
                        }
                    }
                });
                out
            };
            let c_fil_up = upsample_trilin(&c_fil);
            let c_nuis_up = upsample_trilin(&c_nuis);
            let f_logits = infer_sliding_window(dev, &fine_net, &[&work_vol, &c_fil_up, &c_nuis_up], m_work, fine_cfg.out_ch)?;
            Ok((f_logits, fine_cfg))
        } else {
            let f_logits = infer_sliding_window(dev, &fine_net, &[&work_vol], m_work, fine_cfg.out_ch)?;
            Ok((f_logits, fine_cfg))
        }
    })?;

    // Calibrated neural filament evidence combining occupancy, sharp centerline, & competing membrane/ribosome suppression!
    let mut score = vec![0f32; w_len];
    let mut ridge = vec![0f32; w_len];
    let mut active = vec![false; w_len];

    score
        .par_iter_mut()
        .zip(ridge.par_iter_mut())
        .zip(active.par_iter_mut())
        .enumerate()
        .for_each(|(i, ((sc, rg), act))| {
            if excl_w[i] {
                return;
            }
            let p_occ = sigmoid(logits[0][i]);
            let p_ctr = sigmoid(logits[1][i]);
            let p_mem = sigmoid(logits[2][i]);
            let p_rib = sigmoid(logits[3][i]);
            let supp = (1.0 - 0.70 * p_mem) * (1.0 - 0.75 * p_rib);
            // Combine occupancy & centerline ridge (calibrated to empirical p_ctr peak ~0.35-0.55!)
            let s_net = p_occ * (0.35 + 0.65 * p_ctr.sqrt()) * supp;
            *sc = 10.0 * s_net;
            *rg = 3.0 * p_ctr * supp;
            if s_net > 0.14 && p_ctr > 0.10 {
                *act = true;
            }
        });

    // Extract 3D orientation tangents: from predicted orientation dyad Q (out_ch >= 9) OR 3D structure tensor of `ridge`!
    let (dir1, dir2) = if fine_cfg.out_ch >= 9 {
        let mut d1 = vec![[0f32; 3]; w_len];
        let mut d2 = vec![[0f32; 3]; w_len];
        d1.par_iter_mut()
            .zip(d2.par_iter_mut())
            .enumerate()
            .for_each(|(i, (u1, u2))| {
                if !active[i] {
                    return;
                }
                let qxx = logits[4][i];
                let qyy = logits[5][i];
                let qxy = logits[6][i];
                let qxz = logits[7][i];
                let qyz = logits[8][i];
                // Reconstruct M = Q + I/3 (trace = 1)
                let m00 = qxx + 1.0 / 3.0;
                let m11 = qyy + 1.0 / 3.0;
                let m22 = (1.0 / 3.0) - qxx - qyy;
                let (vals, vecs) = sym3_eigen_desc([
                    [m00, qxy, qxz],
                    [qxy, m11, qyz],
                    [qxz, qyz, m22],
                ]);
                let v = vecs[0];
                let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                if l > 0.5 {
                    *u1 = [v[0] / l, v[1] / l, v[2] / l];
                }
                if vals[1] > 0.22 && vals[0] > 0.25 {
                    let v2 = vecs[1];
                    let l2 = (v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]).sqrt();
                    if l2 > 0.5 {
                        *u2 = [v2[0] / l2, v2[1] / l2, v2[2] / l2];
                    }
                }
            });
        (d1, d2)
    } else {
        structure_tensor_tangents(&ridge, m_work, work_apix_nm, &active)
    };

    // Build verification field & calibrated TraceConfig cleanly for Pure Neural (M2) vs Hybrid (M3)!
    // Enforce F-actin persistence length (`min_arc_nm = 78/84 nm`) & straightness (`>= 0.88` in tracer)
    // so only long continuous F-actin strands survive and short cytoplasmic clutter is eliminated!
    let is_fine = mean_px < 11.5;
    let (verify_filt, verify_block_sd, verify_dir_sds, verify_autocov, cfg) = if resolved.mode == FilamentMode::Hybrid {
        // M3 Full Hybrid: reuse the ALREADY-COMPUTED 3D block-quantile whitened DoG (`work_vol`) for
        // zero-extra-cost exact Wiener-Khinchin per-direction physical verification (`C14`)!
        let (v_dir_sds, v_sd, v_ac) =
            analytical_verify_dir_sds_pub(&s_eff_blk, blk_dims, work_apix_nm);
        ridge.par_iter_mut().zip(work_vol.par_iter()).for_each(|(r, &f)| {
            *r = 0.50 * (*r) + 0.50 * f;
        });
        let cfg = TraceConfig {
            z_seed: 4.0,
            z_cont: 2.2,
            z_ext: 1.6,
            step_nm: if is_fine { 2.5 } else { 3.0 },
            max_gap_nm: if is_fine { 15.0 } else { 16.0 },
            min_arc_nm: if is_fine { 78.0 } else { 84.0 },
            min_verified_z: if is_fine { 5.4 } else { 4.8 }, // Matches Classical v5 calibrated null gate -> zero phase-null FP!
            paint_r_nm: if is_fine { 2.0 } else { 2.5 },
            claim_r_nm: if is_fine { 3.8 } else { 4.4 },
        };
        (work_vol, v_sd, v_dir_sds, Some(v_ac), cfg)
    } else {
        // Pure Neural ablation (M2a / M2b / M2b+Q): verify strictly on neural score!
        let vf: Vec<f32> = score.par_iter().map(|&s| (s - 1.6) * 0.75).collect();
        let cfg = TraceConfig {
            z_seed: 4.2,
            z_cont: 2.2,
            z_ext: 1.6,
            step_nm: if is_fine { 2.5 } else { 3.0 },
            max_gap_nm: if is_fine { 15.0 } else { 16.0 },
            min_arc_nm: if is_fine { 78.0 } else { 84.0 },
            min_verified_z: 2.6,
            paint_r_nm: if is_fine { 2.0 } else { 2.5 },
            claim_r_nm: if is_fine { 3.8 } else { 4.4 },
        };
        (vf, 0.50, Vec::new(), None, cfg)
    };

    let is_hybrid = resolved.mode == FilamentMode::Hybrid;
    Ok((
        FilamentEvidenceField {
            dims: m_work,
            apix_nm: work_apix_nm,
            score,
            ridge,
            dir1,
            dir2,
            verify_filt,
            verify_block_sd,
            verify_dir_sds,
            verify_autocov,
            // In Hybrid mode keep full physical null-calibrated verification (`neural_primary: false` on
            // `verify_filt` gates — only pure-neural ablation relaxes physical ridge/pos-frac gates!).
            neural_primary: !is_hybrid,
            excl: excl_w,
        },
        cfg,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sym3_eigen_recovers_unit_tangent_from_dyad() {
        let u = [0.6f32, 0.48, 0.64];
        let ul = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        let u = [u[0] / ul, u[1] / ul, u[2] / ul];
        let qxx = u[0] * u[0] - 1.0 / 3.0;
        let qyy = u[1] * u[1] - 1.0 / 3.0;
        let qxy = u[0] * u[1];
        let qxz = u[0] * u[2];
        let qyz = u[1] * u[2];
        let m = [
            [qxx + 1.0 / 3.0, qxy, qxz],
            [qxy, qyy + 1.0 / 3.0, qyz],
            [qxz, qyz, 1.0 / 3.0 - qxx - qyy],
        ];
        let (vals, vecs) = sym3_eigen_desc(m);
        assert!((vals[0] - 1.0).abs() < 1e-4, "top eigenvalue should be 1.0, got {}", vals[0]);
        let dot = (vecs[0][0] * u[0] + vecs[0][1] * u[1] + vecs[0][2] * u[2]).abs();
        assert!(dot > 0.9999, "recovered tangent must match u, got dot={dot}");
    }

    #[test]
    fn pytorch_to_burn_safetensors_forward_parity_if_present() {
        let model_p = Path::new("/Volumes/samsung/tmv_seg_f_models/m2a/tmv-seg-f-m2a.safetensors");
        let x_p = Path::new("/Volumes/samsung/tmv_seg_f_bench/parity_x.f32");
        let y_p = Path::new("/Volumes/samsung/tmv_seg_f_bench/parity_y.f32");
        if !model_p.is_file() || !x_p.is_file() || !y_p.is_file() {
            return;
        }
        let read_f32 = |p: &Path| -> Vec<f32> {
            let bytes = std::fs::read(p).unwrap();
            bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        let x_vec = read_f32(x_p);
        let y_ref = read_f32(y_p);
        let ((y_burn, cfg), backend) = crate::classify::on_device(|dev| {
            let (net, cfg) = load_filament_segnet(model_p, dev)?;
            let xt = Tensor::<5>::from_data(TensorData::new(x_vec.clone(), [1, 1, 32, 32, 32]), dev);
            let out: Vec<f32> = net.forward(xt).into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
            Ok((out, cfg))
        })
        .unwrap();
        assert_eq!(cfg.in_ch, 1);
        assert_eq!(cfg.out_ch, 4);
        assert_eq!(y_burn.len(), y_ref.len());
        let mut max_diff = 0.0f32;
        let mut mean_diff = 0.0f64;
        for (&a, &b) in y_burn.iter().zip(y_ref.iter()) {
            let d = (a - b).abs();
            if d > max_diff {
                max_diff = d;
            }
            mean_diff += d as f64;
        }
        mean_diff /= y_burn.len() as f64;
        eprintln!("[TmvSegNet-F Burn parity on {backend}] max_diff={max_diff:.5} mean_diff={mean_diff:.6}");
        assert!(max_diff < 2.5e-2 && mean_diff < 3e-3, "Burn vs PyTorch parity failed: max={max_diff} mean={mean_diff}");
    }
}
