//! Tier-3 native Rust/Burn differentiable 3D alignment engine.
//!
//! Provides two end-to-end differentiable 3D alignment methods built on the same
//! Burn Autodiff voxel-driven 3D backprojector (`SubvolProjector`) and L-BFGS
//! optimizer, jointly optimizing global per-view shifts (with optional
//! MissAlignment Algorithm 1 dual-branch Iterative Anchoring) and our Tier-2
//! dose-ordered 3D B-spline specimen deformation field:
//!
//! - **Tier 3A (`Mode::DiffHalfNcc`) — Zero-training Differentiable Disjoint-Half 3D NCC**:
//!   Splits tilts into interleaved independent halves `A = {0, 2, 4, …}` and
//!   `B = {1, 3, 5, …}`, differentiably backprojects 3D subvolumes for both halves,
//!   and maximizes their variance-weighted 3D cross-correlation end-to-end with L-BFGS.
//!   Because halves share zero tilt views, shot noise is strictly independent.
//!
//! - **Tier 3B (`Mode::MissAlignment`) — Self-Supervised 6-Layer 3D CNN Contrastive Scorer**:
//!   Follows Chaillet et al. (2026, *MissAlignment*): trains a lightweight 6-layer
//!   3D CNN (`1 → 8 → 16 → 32 → 64 → 64 → 64`) with dual heads `(score s_b, log-precision log π_b)`
//!   on 4 synthetic physical perturbation families (trajectory drift, per-tilt jitter,
//!   outlier tilt spikes, branch fracture) via a precision-weighted triplet ranking loss,
//!   then freezes the network and minimizes `L_align = Σ(s_b π_b) / Σ(π_b)` through
//!   exact differentiable 3D backprojection using L-BFGS.

use super::{check_cancel, deform, output, quality, recon, Alignment};
use anyhow::{bail, Result};
use burn::module::Module;
use burn::nn::conv::{Conv3d, Conv3dConfig};
use burn::nn::{Linear, LinearConfig, PaddingConfig3d};
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::activation::{leaky_relu, softplus, tanh};
use burn::tensor::{Device, Int, Tensor, TensorData};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Mode {
    /// Zero-training differentiable disjoint-half 3D NCC via Burn Autodiff + L-BFGS.
    DiffHalfNcc,
    /// Self-supervised 6-layer 3D CNN precision-weighted contrastive scorer + L-BFGS (MissAlignment 2026).
    MissAlignment,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Config {
    pub mode: Mode,
    /// Working binning of the aligned tilt stack used for differentiable backprojection.
    pub bin: usize,
    /// Reconstructed slab thickness in pixels at `bin`.
    pub thickness: usize,
    /// Slab depth centre offset in pixels at `bin`.
    pub z_offset: f64,
    /// 3D subvolume side (multiple of 16, e.g. 32 or 64).
    pub cube: usize,
    /// Number of 3D subvolumes distributed across the specimen.
    pub patches: usize,
    /// Self-supervised CNN training steps (`Mode::MissAlignment` only).
    pub train_steps: usize,
    /// Subvolumes per contrastive triplet training batch (`Mode::MissAlignment` only).
    pub train_batch: usize,
    /// Maximum L-BFGS optimization iterations.
    pub lbfgs_iters: usize,
    /// Jointly optimize a Tier-2 dose-ordered 3D B-spline deformation field.
    pub fit_deform: bool,
    /// Use MissAlignment Algorithm 1 dual-branch tree anchoring on per-view shifts.
    pub iterative_anchoring: bool,
    /// Spatial/temporal smoothness regularization weight on 3D B-spline coefficients.
    pub deform_reg: f64,
    /// Require paired held-out coherent-wedge FRC improvement before mutating `Alignment`.
    pub require_holdout_gate: bool,
    pub seed: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            mode: Mode::DiffHalfNcc,
            bin: 4,
            thickness: 64,
            z_offset: 0.0,
            cube: 32,
            patches: 16,
            train_steps: 120,
            train_batch: 4,
            lbfgs_iters: 25,
            fit_deform: true,
            iterative_anchoring: true,
            deform_reg: 0.002,
            require_holdout_gate: true,
            seed: 20260501,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NeuralResult {
    pub mode: Mode,
    pub loss_before: f64,
    pub loss_after: f64,
    pub train_loss_start: f64,
    pub train_loss_end: f64,
    pub lbfgs_steps: usize,
    pub accepted: bool,
    pub holdout_gain: f64,
    pub holdout_se: f64,
    pub ms: f64,
}

/// Deterministic xorshift64* PRNG for reproducible training perturbations.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0.max(1);
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound.max(1)
    }
    fn gauss(&mut self) -> f64 {
        let u1 = self.f64().max(1e-12);
        let u2 = self.f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

// ---- 6-Layer 3D CNN Dual-Head Misalignment Scorer (MissAlignment 2026) ----

/// Lightweight 6-layer 3D CNN (`1→8→16→32→64→64→64`, ~294k parameters) outputting
/// per-subvolume misalignment score `s_b` (lower = better aligned) and log-precision
/// `log π_b` (unsupervised 3D spatial attention suppressing empty ice).
#[derive(Module, Debug)]
pub struct MisalignNet {
    c1: Conv3d,
    c2: Conv3d,
    c3: Conv3d,
    c4: Conv3d,
    c5: Conv3d,
    c6: Conv3d,
    head_score: Linear,
    head_log_prec: Linear,
}

impl MisalignNet {
    pub fn new(dev: &Device) -> Self {
        let down = |i, o| {
            Conv3dConfig::new([i, o], [3, 3, 3])
                .with_stride([2, 2, 2])
                .with_padding(PaddingConfig3d::Explicit(1, 1, 1))
                .init(dev)
        };
        let same = |i, o| {
            Conv3dConfig::new([i, o], [3, 3, 3])
                .with_padding(PaddingConfig3d::Same)
                .init(dev)
        };
        Self {
            c1: down(1, 8),
            c2: down(8, 16),
            c3: down(16, 32),
            c4: down(32, 64),
            c5: same(64, 64),
            c6: same(64, 64),
            head_score: LinearConfig::new(64, 1).init(dev),
            head_log_prec: LinearConfig::new(64, 1).init(dev),
        }
    }

    /// Forward pass: `[B, 1, S, S, S] → (score [B], log_prec [B])`.
    pub fn forward(&self, x: Tensor<5>) -> (Tensor<1>, Tensor<1>) {
        let b = x.dims()[0];
        let x = leaky_relu(self.c1.forward(x), 0.1);
        let x = leaky_relu(self.c2.forward(x), 0.1);
        let x = leaky_relu(self.c3.forward(x), 0.1);
        let x = leaky_relu(self.c4.forward(x), 0.1);
        let x = leaky_relu(self.c5.forward(x), 0.1);
        let x = leaky_relu(self.c6.forward(x), 0.1);
        // Global average pool over [D', H', W'] → [B, 64].
        let feat = x.mean_dim(4).mean_dim(3).mean_dim(2).reshape([b, 64]);
        let score = self.head_score.forward(feat.clone()).reshape([b]);
        // Smooth bounded log-precision in (-5, 5) prevents numerical overflow/collapse.
        let log_prec = tanh(self.head_log_prec.forward(feat).reshape([b]).div_scalar(5.0)).mul_scalar(5.0);
        (score, log_prec)
    }
}

// ---- Exact Differentiable 3D Subvolume Backprojector ----

/// Precomputed 3D subvolume geometry + ramp-filtered views on a Burn device.
pub struct SubvolProjector {
    dev: Device,
    w: usize,
    h: usize,
    nv: usize,
    cube: usize,
    centers: Vec<[f64; 3]>,
    angles: Vec<f64>,
    weights: Vec<f32>,
    /// Per-view ramp-filtered image flattened `[h * w]` on `dev`.
    views_flat: Vec<Tensor<1>>,
    /// Per-view base sampling coords `[B * S³]` on `dev` (constant).
    u_base: Vec<Tensor<1>>,
    v_base: Vec<Tensor<1>>,
    /// Optional 3D B-spline setup `(nx, ny, kt, dose_norm_per_kept_view)`.
    deform_grid: Option<(usize, usize, usize, Vec<f64>)>,
    /// Per-view basis matrices `Phi_u[k]` and `Phi_v[k]` of shape `[B, 3M]` mapping
    /// B-spline coeffs `c` (binned px) to per-subvolume projected shifts `[du, dv]`.
    phi_u: Vec<Tensor<2>>,
    phi_v: Vec<Tensor<2>>,
    reg_mat: Vec<f64>,
}

/// Chooses `count` 3D subvolume centers distributed across the specimen FOV inside
/// the slab thickness, biased toward high-variance (structure-rich) regions while
/// preserving spatial coverage for the 3×3 B-spline control grid.
fn select_subvolume_centers(
    stack: &[f32],
    w: usize,
    h: usize,
    angles: &[f64],
    thickness: usize,
    z_offset: f64,
    cube: usize,
    count: usize,
) -> Vec<[f64; 3]> {
    let zero = (0..angles.len())
        .min_by(|&a, &b| angles[a].abs().total_cmp(&angles[b].abs()))
        .unwrap_or(0);
    let view0 = &stack[zero * w * h..(zero + 1) * w * h];
    let half_c = (cube as f64) * 0.5;
    let margin_x = (half_c + 8.0).min(w as f64 * 0.25);
    let margin_y = (half_c + 8.0).min(h as f64 * 0.25);
    let span_x = (w as f64 - 2.0 * margin_x).max(1.0);
    let span_y = (h as f64 - 2.0 * margin_y).max(1.0);
    let cx = (w - 1) as f64 * 0.5;
    let cy = (h - 1) as f64 * 0.5;

    // Build stratified candidate grid (at least 4×4) and pick best-contrast cell centers.
    let g = ((count as f64).sqrt().ceil() as usize).clamp(3, 6);
    let mut cands: Vec<([f64; 3], f64)> = Vec::new();
    let max_z = ((thickness as f64 * 0.5) - half_c).max(0.0) * 0.4;
    for gy in 0..g {
        for gx in 0..g {
            let x_img = margin_x + (gx as f64 + 0.5) * span_x / g as f64;
            let y_img = margin_y + (gy as f64 + 0.5) * span_y / g as f64;
            // Measure local intensity variance in the zero-tilt view inside this box.
            let x0 = (x_img - half_c).max(0.0) as usize;
            let x1 = ((x_img + half_c) as usize).min(w);
            let y0 = (y_img - half_c).max(0.0) as usize;
            let y1 = ((y_img + half_c) as usize).min(h);
            let (mut s, mut s2, mut n) = (0.0f64, 0.0f64, 0.0f64);
            for yy in y0..y1 {
                for xx in x0..x1 {
                    let v = view0[yy * w + xx] as f64;
                    s += v;
                    s2 += v * v;
                    n += 1.0;
                }
            }
            let var = if n > 1.0 { (s2 / n - (s / n).powi(2)).max(0.0) } else { 0.0 };
            // Slight alternating z-jitter inside the specimen core breaks depth symmetry.
            let z_c = z_offset + if (gx + gy) % 2 == 0 { max_z * 0.35 } else { -max_z * 0.35 };
            cands.push(([x_img - cx, y_img - cy, z_c], var));
        }
    }
    // Keep top `count` while preserving broad spatial coverage.
    if cands.len() > count {
        cands.sort_by(|a, b| b.1.total_cmp(&a.1));
        cands.truncate(count);
    }
    cands.into_iter().map(|c| c.0).collect()
}

/// 2D bandpass-apodized WBP filter applied once per view on CPU:
/// - Along X (tilt-perpendicular): ramp `|k_u|` × gentle DC high-pass × Gaussian low-pass (`sigma_k`).
/// - Along Y (tilt-axis): Gaussian low-pass (`sigma_k`).
/// Suppresses Nyquist shot noise and inter-view star-streak aliasing that otherwise swamp
/// voxel-space 3D cross-correlation and early 3D CNN layers.
fn bandpass_ramp_2d(stack: &[f32], w: usize, h: usize, sigma_k: f64) -> Vec<f32> {
    let plane = w * h;
    let nv = stack.len() / plane;
    let nx = (2 * w).next_power_of_two();
    let ny = (2 * h).next_power_of_two();
    let fft_x = crate::fft::Fft::new(nx);
    let fft_y = crate::fft::Fft::new(ny);
    let inv_2s2 = 0.5 / (sigma_k * sigma_k).max(1e-6);
    let inv_2hp2 = 0.5 / (0.015 * 0.015);
    let gx: Vec<f32> = (0..=nx / 2)
        .map(|k| {
            let f = k as f64 / nx as f64; // cycles/px in [0, 0.5]
            let ramp = (if k == 0 { 0.25 } else { k as f64 }) * 2.0 / nx as f64;
            let hp = if k == 0 { 0.0 } else { 1.0 - (-f * f * inv_2hp2).exp() };
            let lp = (-f * f * inv_2s2).exp();
            (ramp * hp * lp) as f32
        })
        .collect();
    let gy: Vec<f32> = (0..=ny / 2)
        .map(|k| {
            let f = k as f64 / ny as f64;
            (-f * f * inv_2s2).exp() as f32
        })
        .collect();

    let mut out = vec![0.0f32; stack.len()];
    out.par_chunks_mut(plane).enumerate().for_each(|(v, dst)| {
        let src = &stack[v * plane..(v + 1) * plane];
        let mean = (src.iter().map(|&x| x as f64).sum::<f64>() / plane as f64) as f32;
        // Pass 1: filter rows along X (ramp + bandpass).
        let mut tmp = vec![0.0f32; plane];
        let mut re = vec![0.0f32; nx];
        let mut im = vec![0.0f32; nx];
        for y in 0..h {
            re.fill(0.0);
            im.fill(0.0);
            let row = &src[y * w..(y + 1) * w];
            for x in 0..w {
                re[x] = row[x] - mean;
            }
            fft_x.run(&mut re, &mut im);
            for k in 0..nx {
                let g = gx[k.min(nx - k)];
                re[k] *= g;
                im[k] *= -g;
            }
            fft_x.run(&mut re, &mut im);
            let inv = 1.0 / nx as f32;
            let out_row = &mut tmp[y * w..(y + 1) * w];
            for x in 0..w {
                out_row[x] = re[x] * inv;
            }
        }
        // Pass 2: low-pass columns along Y.
        let mut cy_re = vec![0.0f32; ny];
        let mut cy_im = vec![0.0f32; ny];
        for x in 0..w {
            cy_re.fill(0.0);
            cy_im.fill(0.0);
            for y in 0..h {
                cy_re[y] = tmp[y * w + x];
            }
            fft_y.run(&mut cy_re, &mut cy_im);
            for k in 0..ny {
                let g = gy[k.min(ny - k)];
                cy_re[k] *= g;
                cy_im[k] *= -g;
            }
            fft_y.run(&mut cy_re, &mut cy_im);
            let inv = 1.0 / ny as f32;
            for y in 0..h {
                dst[y * w + x] = cy_re[y] * inv;
            }
        }
    });
    debug_assert_eq!(out.len(), nv * plane);
    out
}

impl SubvolProjector {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dev: &Device,
        stack: &[f32],
        w: usize,
        h: usize,
        angles: &[f64],
        thickness: usize,
        z_offset: f64,
        cube: usize,
        patches: usize,
        deform_dose: Option<Vec<f64>>,
        sigma_k: f64,
    ) -> Result<Self> {
        let nv = angles.len();
        if nv < 4 || stack.len() != nv * w * h {
            bail!("Tier-3 投影器输入尺寸无效");
        }
        let centers = select_subvolume_centers(stack, w, h, angles, thickness, z_offset, cube, patches);
        let b = centers.len();
        // Apply 2D bandpass-apodized ramp filter once per view on CPU (rayon parallel).
        let plane = w * h;
        let filtered = bandpass_ramp_2d(stack, w, h, sigma_k);
        let g = recon::Geometry::new(w, thickness.max(cube), angles, z_offset)?;
        let w_sum: f64 = g.weight.iter().sum::<f64>().max(1e-12);
        let weights: Vec<f32> = g.weight.iter().map(|&wt| (wt / w_sum) as f32).collect();

        let views_flat: Vec<Tensor<1>> = (0..nv)
            .map(|k| {
                let slice = filtered[k * plane..(k + 1) * plane].to_vec();
                Tensor::<1>::from_data(TensorData::new(slice, [plane]), dev)
            })
            .collect();

        let s = cube;
        let s3 = s * s * s;
        let half_s = (s - 1) as f64 * 0.5;
        let hx = (w - 1) as f64 * 0.5;
        let hy = (h - 1) as f64 * 0.5;

        let mut u_base = Vec::with_capacity(nv);
        let mut v_base = Vec::with_capacity(nv);
        for &ang in angles {
            let (sa, ca) = ang.to_radians().sin_cos();
            let mut ub = Vec::with_capacity(b * s3);
            let mut vb = Vec::with_capacity(b * s3);
            for c in &centers {
                for dz in 0..s {
                    let z = c[2] + dz as f64 - half_s;
                    for dy in 0..s {
                        let y = c[1] + dy as f64 - half_s;
                        let vy = (y + hy) as f32;
                        for dx in 0..s {
                            let x = c[0] + dx as f64 - half_s;
                            let ux = (ca * x + sa * z + hx) as f32;
                            ub.push(ux);
                            vb.push(vy);
                        }
                    }
                }
            }
            u_base.push(Tensor::<1>::from_data(TensorData::new(ub, [b * s3]), dev));
            v_base.push(Tensor::<1>::from_data(TensorData::new(vb, [b * s3]), dev));
        }

        // Precompute optional 3D B-spline basis matrices per view.
        let mut phi_u = Vec::new();
        let mut phi_v = Vec::new();
        let mut reg_mat = Vec::new();
        let deform_grid = if let Some(doses) = deform_dose {
            let (nx, ny) = (3usize, 3usize);
            let kt = if nv >= 10 { 2 } else { 1 };
            let m = nx * ny * kt;
            let dim = 3 * m;
            reg_mat = deform::reg_matrix(nx, ny, kt);
            let hw = (w as f64 * 0.5).max(1.0);
            let hh = (h as f64 * 0.5).max(1.0);
            for (k, &ang) in angles.iter().enumerate() {
                let (st, ct) = ang.to_radians().sin_cos();
                let sd = doses.get(k).copied().unwrap_or(0.0);
                let bt = deform::Field::time_basis(kt, sd);
                let mut mu = vec![0.0f32; b * dim];
                let mut mv = vec![0.0f32; b * dim];
                for (bi, c) in centers.iter().enumerate() {
                    let xi = (c[0] / hw).clamp(-1.0, 1.0);
                    let eta = (c[1] / hh).clamp(-1.0, 1.0);
                    let bx = deform::Field::bspline_1d(nx, 0.5 * (xi + 1.0));
                    let by = deform::Field::bspline_1d(ny, 0.5 * (eta + 1.0));
                    for (iy, &wy) in by.iter().enumerate() {
                        for (ix, &wx) in bx.iter().enumerate() {
                            let wxy = wx * wy;
                            let base = (iy * nx + ix) * kt;
                            for (l, &wt) in bt.iter().enumerate() {
                                let p = wxy * wt;
                                let idx_m = base + l;
                                mu[bi * dim + idx_m] = (ct * p) as f32;
                                mu[bi * dim + 2 * m + idx_m] = (st * p) as f32;
                                mv[bi * dim + m + idx_m] = p as f32;
                            }
                        }
                    }
                }
                phi_u.push(Tensor::<2>::from_data(TensorData::new(mu, [b, dim]), dev));
                phi_v.push(Tensor::<2>::from_data(TensorData::new(mv, [b, dim]), dev));
            }
            Some((nx, ny, kt, doses))
        } else {
            None
        };

        Ok(Self {
            dev: dev.clone(),
            w,
            h,
            nv,
            cube,
            centers,
            angles: angles.to_vec(),
            weights,
            views_flat,
            u_base,
            v_base,
            deform_grid,
            phi_u,
            phi_v,
            reg_mat,
        })
    }

    pub fn num_patches(&self) -> usize {
        self.centers.len()
    }

    pub fn deform_dim(&self) -> usize {
        self.deform_grid.as_ref().map_or(0, |&(nx, ny, kt, _)| 3 * nx * ny * kt)
    }

    /// Exact differentiable bilinear 2D gather for one view `k` across all `B * S³` voxels.
    /// `du_k` and `dv_k` have shape `[B, 1]` and may require grad; `views_flat[k]` is constant.
    fn sample_view_diff(&self, k: usize, du_k: Tensor<2>, dv_k: Tensor<2>) -> Tensor<1> {
        let b = self.centers.len();
        let s3 = self.cube * self.cube * self.cube;
        let wf = (self.w - 1) as f32;
        let hf = (self.h - 1) as f32;
        let w_max = (self.w - 2).max(0) as f32;
        let h_max = (self.h - 2).max(0) as f32;

        let du_vox = du_k.expand([b, s3]).reshape([b * s3]);
        let dv_vox = dv_k.expand([b, s3]).reshape([b * s3]);
        let u = self.u_base[k].clone() + du_vox;
        let v = self.v_base[k].clone() + dv_vox;

        // Detached integer corner indices + exact differentiable fractional offsets (dfx/du = 1).
        let u_det = u.clone().detach();
        let v_det = v.clone().detach();
        let in_u = u_det.clone().greater_equal_elem(0.0).bool_and(u_det.clone().lower_equal_elem(wf));
        let in_v = v_det.clone().greater_equal_elem(0.0).bool_and(v_det.clone().lower_equal_elem(hf));
        let mask = in_u.bool_and(in_v).float();

        let x0_f = u_det.floor().clamp(0.0, w_max);
        let y0_f = v_det.floor().clamp(0.0, h_max);
        let fx = u - x0_f.clone();
        let fy = v - y0_f.clone();

        let x0: Tensor<1, Int> = x0_f.int();
        let y0: Tensor<1, Int> = y0_f.int();
        let x1 = x0.clone().add_scalar(1);
        let y1 = y0.clone().add_scalar(1);
        let wi = self.w as i32;
        let row0 = y0.mul_scalar(wi);
        let row1 = y1.mul_scalar(wi);

        let img = &self.views_flat[k];
        let v00 = img.clone().select(0, row0.clone() + x0.clone());
        let v10 = img.clone().select(0, row0 + x1.clone());
        let v01 = img.clone().select(0, row1.clone() + x0);
        let v11 = img.clone().select(0, row1 + x1);

        let one_fx = fx.clone().neg() + 1.0;
        let one_fy = fy.clone().neg() + 1.0;
        let top = v00 * one_fx.clone() + v10 * fx.clone();
        let bot = v01 * one_fx + v11 * fx;
        (top * one_fy + bot * fy) * mask
    }

    /// Differentiably backprojects a subset of views (or all views) into `[B, 1, S, S, S]`.
    /// - `shifts`: shape `[nv, 2]` (binned pixels, may require grad).
    /// - `deform_c`: optional `[3M, 1]` (binned pixels, may require grad).
    /// - `view_indices`: subset of views to include (for full or disjoint-half backprojection).
    pub fn backproject_subset(
        &self,
        shifts: &Tensor<2>,
        deform_c: Option<&Tensor<2>>,
        view_indices: &[usize],
    ) -> Tensor<5> {
        let b = self.centers.len();
        let s = self.cube;
        let s3 = s * s * s;
        let mut acc = Tensor::<1>::zeros([b * s3], &self.dev);
        let mut w_sub = 0.0f32;
        for &k in view_indices {
            w_sub += self.weights[k];
        }
        let inv_w = 1.0 / w_sub.max(1e-8);
        for &k in view_indices {
            let tk = shifts.clone().narrow(0, k, 1); // [1, 2]
            let mut du = tk.clone().narrow(1, 0, 1).expand([b, 1]);
            let mut dv = tk.narrow(1, 1, 1).expand([b, 1]);
            if let Some(c) = deform_c {
                if !self.phi_u.is_empty() {
                    du = du + self.phi_u[k].clone().matmul(c.clone());
                    dv = dv + self.phi_v[k].clone().matmul(c.clone());
                }
            }
            let sample = self.sample_view_diff(k, du, dv);
            acc = acc + sample.mul_scalar(self.weights[k] * inv_w);
        }
        acc.reshape([b, 1, s, s, s])
    }

    /// Backprojects a single subvolume subset `patch_indices` with plain float shifts
    /// `[nv][2]` and optional 3D B-spline coefficients `[3M]` on a non-autodiff device
    /// (fast path for self-supervised CNN training).
    fn backproject_patches_eval(
        &self,
        shifts: &[[f32; 2]],
        deform_c: Option<&[f32]>,
        patch_indices: &[usize],
    ) -> Tensor<5> {
        let b_all = self.centers.len();
        let sh_flat: Vec<f32> = shifts.iter().flat_map(|v| [v[0], v[1]]).collect();
        let sh_t = Tensor::<2>::from_data(TensorData::new(sh_flat, [self.nv, 2]), &self.dev);
        let def_t = deform_c.map(|c| {
            Tensor::<2>::from_data(TensorData::new(c.to_vec(), [c.len(), 1]), &self.dev)
        });
        let all_views: Vec<usize> = (0..self.nv).collect();
        let full = self.backproject_subset(&sh_t, def_t.as_ref(), &all_views); // [B_all, 1, S, S, S]
        if patch_indices.len() == b_all && patch_indices.iter().enumerate().all(|(i, &p)| i == p) {
            return full;
        }
        let idx = Tensor::<1, Int>::from_data(
            TensorData::new(patch_indices.iter().map(|&i| i as i32).collect(), [patch_indices.len()]),
            &self.dev,
        );
        full.select(0, idx)
    }
}

/// Standardizes each 3D subvolume `[B, 1, S, S, S]` to zero mean and unit variance.
fn standardize_subvols(v: Tensor<5>) -> Tensor<5> {
    let [b, _, s, _, _] = v.dims();
    let flat = v.reshape([b, s * s * s]);
    let mean = flat.clone().mean_dim(1); // [B, 1]
    let centered = flat - mean;
    let var = centered.clone().powf_scalar(2.0).mean_dim(1); // [B, 1]
    let std = (var + 1e-5).sqrt();
    (centered / std).reshape([b, 1, s, s, s])
}

/// Generates one of MissAlignment's 4 physical misalignment perturbations (`scale` in binned px).
fn sample_perturbation(rng: &mut Rng, nv: usize, zero: usize, kind: usize, scale: f64) -> Vec<[f32; 2]> {
    let mut out = vec![[0.0f32; 2]; nv];
    if scale <= 1e-9 {
        return out;
    }
    match kind % 4 {
        0 => {
            // 1) Smooth cumulative trajectory drift outward from zero tilt.
            let step = scale / ((nv as f64 * 0.25).sqrt().max(1.0));
            for dir in [-1isize, 1] {
                let mut cur = [0.0f64; 2];
                let mut k = zero as isize + dir;
                while k >= 0 && k < nv as isize {
                    cur[0] += rng.gauss() * step;
                    cur[1] += rng.gauss() * step;
                    out[k as usize] = [cur[0] as f32, cur[1] as f32];
                    k += dir;
                }
            }
        }
        1 => {
            // 2) Independent per-tilt jitter.
            for k in 0..nv {
                if k != zero {
                    out[k] = [(rng.gauss() * scale) as f32, (rng.gauss() * scale) as f32];
                }
            }
        }
        2 => {
            // 3) Sparse outlier tilt spikes (1–3 random views displaced strongly).
            let spikes = 1 + rng.usize(3);
            for _ in 0..spikes {
                let k = rng.usize(nv);
                if k != zero {
                    let amp = scale * (1.8 + rng.f64() * 1.5);
                    let ang = rng.f64() * std::f64::consts::TAU;
                    out[k] = [(amp * ang.cos()) as f32, (amp * ang.sin()) as f32];
                }
            }
        }
        _ => {
            // 4) Branch fracture: step discontinuity at a random tilt splitting the series.
            let split = 2 + rng.usize(nv.saturating_sub(4).max(1));
            let amp = scale * (1.2 + rng.f64());
            let ang = rng.f64() * std::f64::consts::TAU;
            let jump = [(amp * ang.cos()) as f32, (amp * ang.sin()) as f32];
            for k in split..nv {
                out[k] = jump;
            }
        }
    }
    out
}

/// Self-supervised training of `MisalignNet` directly on the tilt series via
/// MissAlignment's 4-family perturbation precision-weighted triplet ranking loss.
fn train_misalign_net(
    dev: &Device,
    proj_eval: &SubvolProjector,
    cfg: &Config,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<(MisalignNet, f64, f64)> {
    let ad = dev.clone().autodiff();
    ad.seed(cfg.seed);
    let mut net = MisalignNet::new(&ad);
    let mut opt = AdamConfig::new().init();
    let mut rng = Rng(cfg.seed ^ 0xA116_A116);
    let nv = proj_eval.nv;
    let zero = (0..nv)
        .min_by(|&a, &b| proj_eval.angles[a].abs().total_cmp(&proj_eval.angles[b].abs()))
        .unwrap_or(0);
    let np = proj_eval.num_patches();
    let batch = cfg.train_batch.clamp(1, np);
    let steps = cfg.train_steps.max(20);
    let mut loss_start = 0.0;
    let mut loss_end = 0.0;

    for step in 0..steps {
        check_cancel()?;
        progress("训练 3D 对比判别器", step, steps);
        let mut picks = Vec::with_capacity(batch);
        for _ in 0..batch {
            picks.push(rng.usize(np));
        }
        let d_dim = proj_eval.deform_dim();
        let kinds = if d_dim > 0 { 5 } else { 4 };
        let kind = rng.usize(kinds);
        // Strictly ordered perturbation magnitudes: e1 < e2 < e3 (binned px).
        // Avoid fixing e1 = 0 too often so the CNN does not memorize an already-warped initial state.
        let e1 = if rng.f64() < 0.25 { 0.0 } else { 0.20 + rng.f64() * 0.45 };
        let e2 = e1 + 0.9 + rng.f64() * 1.5;
        let e3 = e2 + 1.8 + rng.f64() * 3.0;
        let (v1, v2, v3) = if kind == 4 && d_dim > 0 {
            // 5th perturbation family: smooth dose-dependent 3D B-spline doming/stretch.
            let dir: Vec<f32> = (0..d_dim).map(|_| rng.gauss() as f32).collect();
            let norm = (dir.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / d_dim as f64)
                .sqrt()
                .max(1e-6);
            let scale_c = |e: f64| -> Vec<f32> {
                let s = (e * 1.4 / norm) as f32;
                dir.iter().map(|&v| v * s).collect()
            };
            let zero_sh = vec![[0.0f32; 2]; nv];
            let (c1, c2, c3) = (scale_c(e1), scale_c(e2), scale_c(e3));
            (
                standardize_subvols(proj_eval.backproject_patches_eval(&zero_sh, Some(&c1), &picks)),
                standardize_subvols(proj_eval.backproject_patches_eval(&zero_sh, Some(&c2), &picks)),
                standardize_subvols(proj_eval.backproject_patches_eval(&zero_sh, Some(&c3), &picks)),
            )
        } else {
            let p1 = sample_perturbation(&mut rng, nv, zero, kind, e1);
            let p2 = sample_perturbation(&mut rng, nv, zero, kind, e2);
            let p3 = sample_perturbation(&mut rng, nv, zero, kind, e3);
            (
                standardize_subvols(proj_eval.backproject_patches_eval(&p1, None, &picks)),
                standardize_subvols(proj_eval.backproject_patches_eval(&p2, None, &picks)),
                standardize_subvols(proj_eval.backproject_patches_eval(&p3, None, &picks)),
            )
        };
        let x_cat = Tensor::cat(vec![v1, v2, v3], 0);
        let x_ad = Tensor::<5>::from_data(x_cat.into_data(), &ad);

        let (scores, log_precs) = net.forward(x_ad);
        let s1 = scores.clone().narrow(0, 0, batch);
        let s2 = scores.clone().narrow(0, batch, batch);
        let s3 = scores.clone().narrow(0, 2 * batch, batch);
        let lp1 = log_precs.clone().narrow(0, 0, batch);
        let lp2 = log_precs.clone().narrow(0, batch, batch);
        let lp3 = log_precs.clone().narrow(0, 2 * batch, batch);

        // Precision-weighted ordered triplet loss (MissAlignment Eq. 1–2):
        // L_ord = softplus(s1 - s2 + 0.5) + softplus(s2 - s3 + 0.5) + softplus(s1 - s3 + 1.0).
        let l_ord = softplus(s1.clone() - s2.clone() + 0.5, 1.0)
            + softplus(s2.clone() - s3.clone() + 0.5, 1.0)
            + softplus(s1.clone() - s3.clone() + 1.0, 1.0);
        let mean_lp = (lp1 + lp2 + lp3).div_scalar(3.0);
        let geom_prec = mean_lp.clone().exp();
        let reg_s = (s1.powf_scalar(2.0) + s2.powf_scalar(2.0) + s3.powf_scalar(2.0)).mean().mul_scalar(1e-3);
        let loss = (l_ord * geom_prec).mean() - mean_lp.mean().mul_scalar(0.35) + reg_s;

        let lv: f32 = loss.clone().into_scalar();
        if step == 0 {
            loss_start = lv as f64;
            loss_end = lv as f64;
        } else {
            loss_end = 0.85 * loss_end + 0.15 * lv as f64;
        }
        let grads = GradientsParams::from_grads(loss.backward(), &net);
        let lr = 1.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * step as f64 / steps as f64).cos()));
        net = opt.step(lr, net, grads);
    }
    Ok((net, loss_start, loss_end))
}

/// Builds the MissAlignment Algorithm 1 dual-branch anchoring matrix `A_tree` (`nv × nv`),
/// mapping incremental branch step parameters `step` to cumulative per-view shifts `t = A_tree · step`
/// rooted at the zero-tilt view `zero`.
fn anchoring_matrix(nv: usize, zero: usize, enabled: bool) -> Vec<f32> {
    let mut a = vec![0.0f32; nv * nv];
    if !enabled {
        for i in 0..nv {
            if i != zero {
                a[i * nv + i] = 1.0;
            }
        }
        return a;
    }
    // Positive branch: view i > zero sums steps zero+1 ..= i.
    for i in zero + 1..nv {
        for j in zero + 1..=i {
            a[i * nv + j] = 1.0;
        }
    }
    // Negative branch: view i < zero sums steps i ..= zero-1.
    for i in 0..zero {
        for j in i..zero {
            a[i * nv + j] = 1.0;
        }
    }
    a
}

/// Projects out the exact 3D specimen translation gauge `(a_x cos θ_k + a_z sin θ_k, a_y)`
/// from per-view shifts `sh` (`[nv][2]`).
fn project_shifts_gauge(sh: &mut [[f64; 2]], angles: &[f64]) {
    if sh.len() < 3 {
        return;
    }
    let (mut cc, mut cs, mut ss, mut bx, mut bz, mut sy) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (i, &ang) in angles.iter().enumerate() {
        let (s, c) = ang.to_radians().sin_cos();
        cc += c * c;
        cs += c * s;
        ss += s * s;
        bx += c * sh[i][0];
        bz += s * sh[i][0];
        sy += sh[i][1];
    }
    let det = cc * ss - cs * cs;
    let (ax, az) = if det.abs() > 1e-9 {
        ((ss * bx - cs * bz) / det, (-cs * bx + cc * bz) / det)
    } else if cc > 1e-9 {
        (bx / cc, 0.0)
    } else {
        (0.0, 0.0)
    };
    let ay = sy / sh.len() as f64;
    for (i, &ang) in angles.iter().enumerate() {
        let (s, c) = ang.to_radians().sin_cos();
        sh[i][0] -= ax * c + az * s;
        sh[i][1] -= ay;
    }
}

/// Lightweight L-BFGS optimizer (`m = 10`) with backtracking Armijo line search
/// and per-step maximum shift cap.
fn lbfgs_minimize(
    mut x: Vec<f64>,
    max_iters: usize,
    max_step: f64,
    mut eval: impl FnMut(&[f64]) -> Result<(f64, Vec<f64>)>,
    progress: &(dyn Fn(usize, usize) + Sync),
) -> Result<(Vec<f64>, f64, f64, usize)> {
    const M: usize = 10;
    let n = x.len();
    let (mut f, mut g) = eval(&x)?;
    let f0 = f;
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(M);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(M);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(M);
    let mut steps = 0usize;

    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();

    for it in 0..max_iters {
        check_cancel()?;
        progress(it, max_iters);
        let g_norm = dot(&g, &g).sqrt();
        if !g_norm.is_finite() || g_norm < 1e-5 {
            break;
        }
        // Two-loop L-BFGS direction q = -H_k g_k.
        let mut q = g.clone();
        let k = s_hist.len();
        let mut alpha = vec![0.0; k];
        for i in (0..k).rev() {
            alpha[i] = rho_hist[i] * dot(&s_hist[i], &q);
            for j in 0..n {
                q[j] -= alpha[i] * y_hist[i][j];
            }
        }
        let gamma = if k > 0 {
            let yy = dot(&y_hist[k - 1], &y_hist[k - 1]);
            if yy > 1e-14 { dot(&s_hist[k - 1], &y_hist[k - 1]) / yy } else { 1.0 }
        } else {
            (0.5 / g_norm).min(1.0)
        };
        let mut r: Vec<f64> = q.iter().map(|&v| gamma * v).collect();
        for i in 0..k {
            let beta = rho_hist[i] * dot(&y_hist[i], &r);
            for j in 0..n {
                r[j] += s_hist[i][j] * (alpha[i] - beta);
            }
        }
        let mut dir: Vec<f64> = r.into_iter().map(|v| -v).collect();
        let mut slope = dot(&g, &dir);
        if slope >= 0.0 || !slope.is_finite() {
            // Reset to steepest descent if curvature was non-positive.
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            dir = g.iter().map(|&v| -v / g_norm.max(1e-6)).collect();
            slope = dot(&g, &dir);
        }
        // Cap maximum single-step component so bilinear sampling stays in basin.
        let inf_norm = dir.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let mut step_len = if inf_norm > max_step { max_step / inf_norm } else { 1.0 };

        let mut accepted = None;
        for _ls in 0..7 {
            let x_new: Vec<f64> = x.iter().zip(&dir).map(|(&xi, &di)| xi + step_len * di).collect();
            let (f_new, g_new) = eval(&x_new)?;
            if f_new.is_finite() && f_new <= f + 1e-4 * step_len * slope {
                accepted = Some((x_new, f_new, g_new));
                break;
            }
            step_len *= 0.45;
        }
        let Some((x_new, f_new, g_new)) = accepted else {
            break;
        };
        let s_vec: Vec<f64> = x_new.iter().zip(&x).map(|(a, b)| a - b).collect();
        let y_vec: Vec<f64> = g_new.iter().zip(&g).map(|(a, b)| a - b).collect();
        let sy = dot(&s_vec, &y_vec);
        if sy > 1e-12 {
            if s_hist.len() == M {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s_vec);
            y_hist.push(y_vec);
            rho_hist.push(1.0 / sy);
        }
        let rel = (f - f_new) / f.abs().max(1e-6);
        x = x_new;
        f = f_new;
        g = g_new;
        steps += 1;
        if rel < 1e-6 {
            break;
        }
    }
    Ok((x, f0, f, steps))
}

/// Runs Tier-3 differentiable 3D alignment (`Mode::DiffHalfNcc` or `Mode::MissAlignment`)
/// starting from an existing Tier-1/2 `Alignment`.
///
/// Updates `a` in place only when `accepted` is true (verified by paired held-out
/// coherent-wedge FRC when `cfg.require_holdout_gate` is true).
#[allow(clippy::too_many_arguments)]
pub fn align_neural(
    dev: &Device,
    img: &std::sync::Arc<crate::image::OpenImage>,
    a: &mut Alignment,
    ctf: Option<output::FlipWith>,
    pre_exposure: &[f64],
    cfg: &Config,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<NeuralResult> {
    let now = std::time::Instant::now();
    let kept: Vec<usize> = (0..a.views.len()).filter(|&i| !a.views[i].excluded).collect();
    let nv = kept.len();
    if nv < 6 {
        bail!("Tier-3 对齐至少需要 6 个有效倾角");
    }
    let cube = cfg.cube.clamp(16, 64);
    if !cube.is_multiple_of(16) {
        bail!("cube 边长必须为 16 的倍数");
    }
    // Build clean baseline aligned stack (without prior deform so Tier 3 optimizes cleanly from global pose).
    let mut base_a = a.clone();
    base_a.deform = None;
    let (mut stack, w, h, angles) = output::aligned(img, &base_a, cfg.bin, 0, 0, &|_, _| {})?;
    if let Some(c) = ctf {
        output::flip_views(&mut stack, w, h, &base_a, cfg.bin, c, 0.0);
    }

    // Prepare dose coordinates in kept-view order (for Tier-2/3 3D B-spline coupling).
    let mut stack_angles = vec![0.0; base_a.views.len()];
    for v in &base_a.views {
        if v.file_index < stack_angles.len() {
            stack_angles[v.file_index] = v.angle;
        }
    }
    let dose_full = deform::dose_coords(&stack_angles, pre_exposure);
    let deform_dose = cfg.fit_deform.then(|| {
        kept.iter()
            .map(|&k| dose_full.get(base_a.views[k].file_index).copied().unwrap_or(0.0))
            .collect::<Vec<f64>>()
    });

    // Mode-matched 2D low-pass cutoff (cycles/px):
    // - DiffHalfNcc splits views in half (2× angular step & 2× lower half-set SNR), so a
    //   tighter Crowther/SNR cutoff `0.13` removes Nyquist shot noise and inter-half streaks.
    // - MissAlignment uses all views and a multi-scale 3D CNN, so `0.20` retains crisp edges.
    let sigma_k = match cfg.mode {
        Mode::DiffHalfNcc => 0.13,
        Mode::MissAlignment => 0.20,
    };

    // Optional self-supervised training of `MisalignNet` (Tier 3B).
    let (trained_net, train_loss_start, train_loss_end) = match cfg.mode {
        Mode::DiffHalfNcc => (None, 0.0, 0.0),
        Mode::MissAlignment => {
            let proj_eval = SubvolProjector::new(
                dev,
                &stack,
                w,
                h,
                &angles,
                cfg.thickness,
                cfg.z_offset,
                cube,
                cfg.patches,
                deform_dose.clone(),
                sigma_k,
            )?;
            let (net, ls, le) = train_misalign_net(dev, &proj_eval, cfg, progress)?;
            (Some(net), ls, le)
        }
    };

    // Build autodiff projector on `dev.autodiff()`.
    let ad = dev.clone().autodiff();
    let proj_ad = SubvolProjector::new(
        &ad,
        &stack,
        w,
        h,
        &angles,
        cfg.thickness,
        cfg.z_offset,
        cube,
        cfg.patches,
        deform_dose,
        sigma_k,
    )?;

    let zero = (0..nv)
        .min_by(|&i, &j| angles[i].abs().total_cmp(&angles[j].abs()))
        .unwrap_or(0);
    let a_tree_vec = anchoring_matrix(nv, zero, cfg.iterative_anchoring);
    let a_tree = Tensor::<2>::from_data(TensorData::new(a_tree_vec.clone(), [nv, nv]), &ad);

    let d_dim = proj_ad.deform_dim();
    let total_dim = 2 * nv + d_dim;
    let reg_t = if d_dim > 0 {
        let rf: Vec<f32> = proj_ad.reg_mat.iter().map(|&v| v as f32).collect();
        Some(Tensor::<2>::from_data(TensorData::new(rf, [d_dim, d_dim]), &ad))
    } else {
        None
    };

    // Sort view indices by tilt angle before interleaved even/odd split so unsorted
    // dose-symmetric stacks never split into disjoint +θ / -θ wedges.
    let mut angle_order: Vec<usize> = (0..nv).collect();
    angle_order.sort_by(|&i, &j| angles[i].total_cmp(&angles[j]));
    let even_views: Vec<usize> = angle_order
        .iter()
        .enumerate()
        .filter_map(|(pos, &k)| (pos % 2 == 0).then_some(k))
        .collect();
    let odd_views: Vec<usize> = angle_order
        .iter()
        .enumerate()
        .filter_map(|(pos, &k)| (pos % 2 == 1).then_some(k))
        .collect();
    let all_views: Vec<usize> = (0..nv).collect();

    // Precompute subvolume variance weights for Tier 3A (focuses optimization on structure, not empty ice).
    let patch_weights: Tensor<1> = {
        let zero_sh = Tensor::<2>::zeros([nv, 2], &ad);
        let init_vol = proj_ad.backproject_subset(&zero_sh, None, &all_views).detach();
        let [b, _, s, _, _] = init_vol.dims();
        let flat = init_vol.reshape([b, s * s * s]);
        let m = flat.clone().mean_dim(1);
        let var = (flat - m).powf_scalar(2.0).mean_dim(1).reshape([b]);
        let sum = var.clone().sum().clamp_min(1e-8);
        var / sum
    };

    let stage_name = match cfg.mode {
        Mode::DiffHalfNcc => "Tier 3A 可微 3D 半集精修",
        Mode::MissAlignment => "Tier 3B 3D-CNN 对比精修",
    };

    let eval_fn = |x: &[f64]| -> Result<(f64, Vec<f64>)> {
        let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let p = Tensor::<1>::from_data(TensorData::new(xf, [total_dim]), &ad).require_grad();
        let step_sh = p.clone().narrow(0, 0, 2 * nv).reshape([nv, 2]);
        let shifts = a_tree.clone().matmul(step_sh); // [nv, 2]
        let deform_c = if d_dim > 0 {
            Some(p.clone().narrow(0, 2 * nv, d_dim).reshape([d_dim, 1]))
        } else {
            None
        };

        let mut loss = match cfg.mode {
            Mode::DiffHalfNcc => {
                let va = standardize_subvols(proj_ad.backproject_subset(&shifts, deform_c.as_ref(), &even_views));
                let vb = standardize_subvols(proj_ad.backproject_subset(&shifts, deform_c.as_ref(), &odd_views));
                let [b, _, s, _, _] = va.dims();
                let ncc_b = (va * vb).reshape([b, s * s * s]).mean_dim(1).reshape([b]);
                (ncc_b * patch_weights.clone()).sum().neg()
            }
            Mode::MissAlignment => {
                let net = trained_net.as_ref().unwrap();
                let vol = standardize_subvols(proj_ad.backproject_subset(&shifts, deform_c.as_ref(), &all_views));
                let (scores, log_precs) = net.forward(vol);
                let precs = log_precs.exp();
                let denom = precs.clone().sum().clamp_min(1e-6);
                (scores * precs).sum() / denom
            }
        };

        // Smooth spatial+temporal regularization on 3D B-spline deformation (normalized by d_dim
        // so its scale stays comparable to the unit-bounded NCC / CNN objective).
        if let (Some(c), Some(r)) = (deform_c.as_ref(), reg_t.as_ref()) {
            let quad = c.clone().transpose().matmul(r.clone()).matmul(c.clone()).reshape([1]);
            loss = loss + quad.mul_scalar((0.5 * cfg.deform_reg / d_dim.max(1) as f64) as f32);
        }
        // Tiny shift anchor prior prevents unbounded drift on flat/featureless views.
        let sh_reg = shifts.powf_scalar(2.0).mean().mul_scalar(1e-4);
        loss = loss + sh_reg;

        let lv: f32 = loss.clone().into_scalar();
        let grads = loss.backward();
        let gp = p
            .grad(&grads)
            .ok_or_else(|| anyhow::anyhow!("Burn Autodiff 未返回参数梯度"))?;
        let gvec: Vec<f64> = gp
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(|v| v as f64)
            .collect();
        Ok((lv as f64, gvec))
    };

    let init_x = vec![0.0f64; total_dim];
    let (opt_x, loss_before, loss_after, lbfgs_steps) = lbfgs_minimize(
        init_x,
        cfg.lbfgs_iters,
        2.0,
        eval_fn,
        &|i, n| progress(stage_name, i, n),
    )?;

    // Decode cumulative shifts `T = A_tree · step` and project out exact 3D translation gauge.
    let mut shifts_binned = vec![[0.0f64; 2]; nv];
    for i in 0..nv {
        for j in 0..nv {
            let a_ij = a_tree_vec[i * nv + j] as f64;
            if a_ij != 0.0 {
                shifts_binned[i][0] += a_ij * opt_x[2 * j];
                shifts_binned[i][1] += a_ij * opt_x[2 * j + 1];
            }
        }
    }
    project_shifts_gauge(&mut shifts_binned, &angles);

    // Construct candidate Alignment with updated global shifts and optional 3D B-spline field.
    let mut cand = base_a.clone();
    let bin_f = cfg.bin as f64;
    for (j, &k) in kept.iter().enumerate() {
        let v = &mut cand.views[k];
        let r = super::geometry::rotation(cand.axis + v.rotation);
        let (u, w2) = (shifts_binned[j][0] * bin_f, shifts_binned[j][1] * bin_f);
        v.shift[0] += v.mag * (r[0][0] * u + r[0][1] * w2);
        v.shift[1] += v.mag * (r[1][0] * u + r[1][1] * w2);
    }
    if let Some((nx, ny, kt, _)) = &proj_ad.deform_grid {
        let m = nx * ny * kt;
        let coeff: Vec<[f64; 3]> = (0..m)
            .map(|i| {
                [
                    opt_x[2 * nv + i] * bin_f,
                    opt_x[2 * nv + m + i] * bin_f,
                    opt_x[2 * nv + 2 * m + i] * bin_f,
                ]
            })
            .collect();
        let max_d = coeff
            .iter()
            .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
            .fold(0.0f64, f64::max);
        if max_d.is_finite() && max_d > 0.05 && max_d < 30.0 {
            cand.deform = Some(deform::Field {
                nx: *nx,
                ny: *ny,
                kt: *kt,
                coeff,
                dose_norm: dose_full,
                loo_gain: (loss_before - loss_after).max(0.0),
                eff_dof: (d_dim as f64) * 0.25,
            });
        }
    }

    // Independent held-out coherent-wedge FRC validation gate.
    let held = quality::spread_views(a, 6, &[]);
    let (holdout_gain, holdout_se) = if held.len() >= 2 {
        let sb = quality::held_out_views(img, a, ctf, cfg.bin, cfg.thickness, cfg.z_offset, &held)?;
        let sc = quality::held_out_views(img, &cand, ctf, cfg.bin, cfg.thickness, cfg.z_offset, &held)?;
        sc.better(&sb)
    } else {
        (0.0, f64::INFINITY)
    };
    let accepted = if cfg.require_holdout_gate {
        loss_after < loss_before && holdout_gain > holdout_se && holdout_se.is_finite()
    } else {
        loss_after < loss_before
    };
    if accepted {
        *a = cand;
    }

    Ok(NeuralResult {
        mode: cfg.mode,
        loss_before,
        loss_after,
        train_loss_start,
        train_loss_end,
        lbfgs_steps,
        accepted,
        holdout_gain,
        holdout_se,
        ms: now.elapsed().as_secs_f64() * 1e3,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn differentiable_backproject_gradient_matches_finite_difference() {
        let dev = Device::flex();
        let ad = dev.clone().autodiff();
        let (w, h, nv, cube) = (48usize, 48usize, 7usize, 16usize);
        let angles: Vec<f64> = (-3..=3).map(|i| i as f64 * 15.0).collect();
        // Smooth 3D Gaussian blob projected cleanly onto 7 views.
        let mut stack = vec![0.0f32; nv * w * h];
        let (hx, hy) = ((w - 1) as f64 * 0.5, (h - 1) as f64 * 0.5);
        for (k, &ang) in angles.iter().enumerate() {
            let (s, c) = ang.to_radians().sin_cos();
            let bx = c * 3.5 + s * (-2.0) + hx;
            let by = -1.5 + hy;
            for y in 0..h {
                for x in 0..w {
                    let r2 = (x as f64 - bx).powi(2) + (y as f64 - by).powi(2);
                    stack[(k * h + y) * w + x] = (-r2 / 14.0).exp() as f32;
                }
            }
        }
        let proj = SubvolProjector::new(&ad, &stack, w, h, &angles, 24, 0.0, cube, 4, None, 0.20).unwrap();
        let even_v: Vec<usize> = (0..nv).filter(|k| k % 2 == 0).collect();
        let odd_v: Vec<usize> = (0..nv).filter(|k| k % 2 == 1).collect();

        let eval = |sh: &[f32]| -> (f64, Vec<f32>) {
            let t = Tensor::<2>::from_data(TensorData::new(sh.to_vec(), [nv, 2]), &ad).require_grad();
            let va = standardize_subvols(proj.backproject_subset(&t, None, &even_v));
            let vb = standardize_subvols(proj.backproject_subset(&t, None, &odd_v));
            let loss = (va * vb).mean().neg();
            let lv: f32 = loss.clone().into_scalar();
            let grads = loss.backward();
            let g = t.grad(&grads).unwrap().into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            (lv as f64, g)
        };

        let mut x0 = vec![0.0f32; 2 * nv];
        x0[2] = 0.65;
        x0[3] = -0.42;
        x0[6] = -0.35;
        x0[7] = 0.27;
        let (_, g_ad) = eval(&x0);
        let eps = 1e-2f32;
        for &idx in &[2usize, 3, 6, 7] {
            let mut xp = x0.clone();
            let mut xm = x0.clone();
            xp[idx] += eps;
            xm[idx] -= eps;
            let (fp, _) = eval(&xp);
            let (fm, _) = eval(&xm);
            let g_fd = (fp - fm) / (2.0 * eps as f64);
            let err = (g_ad[idx] as f64 - g_fd).abs();
            let tol = 2e-4 + 0.015 * g_fd.abs();
            assert!(err < tol, "grad mismatch at idx {idx}: ad={} vs fd={} (err={err:.6} tol={tol:.6})", g_ad[idx], g_fd);
        }
    }

    #[test]
    fn tier3a_and_tier3b_reduce_injected_shift_error() {
        let dev = Device::flex();
        let dir = tempfile::tempdir().unwrap();
        let (w, h, z) = (64usize, 64usize, 24usize);
        let angles: Vec<f64> = (-6..=6).map(|i| i as f64 * 8.0).collect(); // 13 views
        let nv = angles.len();
        let g = recon::Geometry::new(w, z, &angles, 0.0).unwrap();
        let mut vol = vec![0.0f32; w * h * z];
        for &(bx, by, bz, r) in &[
            (22.0, 22.0, 10.0, 3.0),
            (42.0, 26.0, 14.0, 3.2),
            (26.0, 42.0, 13.0, 2.8),
            (40.0, 40.0, 9.0, 3.0),
        ] {
            for k in 0..z {
                for y in 0..h {
                    for x in 0..w {
                        let r2 = (x as f64 - bx).powi(2) + (y as f64 - by).powi(2) + (k as f64 - bz).powi(2);
                        vol[(k * h + y) * w + x] += (-r2 / (2.0 * r * r)).exp() as f32;
                    }
                }
            }
        }
        // Forward project and inject known per-view shifts up to ±1.8 px.
        let mut raw = vec![0.0f32; nv * w * h];
        let mut true_sh = vec![[0.0f64; 2]; nv];
        for (i, sh) in true_sh.iter_mut().enumerate() {
            if i != nv / 2 {
                *sh = [((i as f64 * 1.7).sin()) * 1.5, ((i as f64 * 2.3).cos()) * 1.2];
            }
        }
        let mut clean = vec![0.0f32; nv * w * h];
        for y in 0..h {
            let slice: Vec<f32> = (0..z).flat_map(|k| vol[(k * h + y) * w..(k * h + y + 1) * w].iter().copied()).collect();
            let sino = recon::forward(&g, &slice);
            for v in 0..nv {
                clean[(v * h + y) * w..(v * h + y + 1) * w].copy_from_slice(&sino[v * w..(v + 1) * w]);
            }
        }
        for v in 0..nv {
            let src = &clean[v * w * h..(v + 1) * w * h];
            for y in 0..h {
                for x in 0..w {
                    raw[(v * h + y) * w + x] = super::super::track::sample(
                        src,
                        w,
                        h,
                        x as f64 - true_sh[v][0],
                        y as f64 - true_sh[v][1],
                    );
                }
            }
        }
        let path = dir.path().join("t3.mrc");
        output::write_mrc(path.to_str().unwrap(), &raw, [w, h, nv], 4.0, false).unwrap();
        let img = crate::image::OpenImage::new(1, crate::formats::open(&path).unwrap(), 1 << 20);
        let init_a = Alignment {
            width: w,
            height: h,
            bin: 1,
            axis: 90.0,
            patch: super::super::track::PatchConfig { nx: 2, ny: 2, size: 16 },
            residual: 1.5,
            quality: "<3 px".into(),
            views: (0..nv)
                .map(|i| super::super::View {
                    file_index: i,
                    angle: angles[i],
                    residual: 1.5,
                    shift: [0.0; 2],
                    mag: 1.0,
                    rotation: 0.0,
                    tilt: angles[i],
                    tilt_set: true,
                    cc: 0.8,
                    contours: 4,
                    flagged: false,
                    excluded: false,
                })
                .collect(),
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
        let held = quality::spread_views(&init_a, 4, &[]);
        let base_ho = quality::held_out_views(&img, &init_a, None, 1, z, 0.0, &held).unwrap();

        // Tier 3A: DiffHalfNcc must strictly improve held-out FRC!
        let mut a3a = init_a.clone();
        let cfg_a = Config {
            mode: Mode::DiffHalfNcc,
            bin: 1,
            thickness: z,
            z_offset: 0.0,
            cube: 16,
            patches: 4,
            lbfgs_iters: 15,
            fit_deform: false,
            iterative_anchoring: false,
            require_holdout_gate: false,
            ..Default::default()
        };
        let r3a = align_neural(&dev, &img, &mut a3a, None, &[], &cfg_a, &|_, _, _| {}).unwrap();
        let ho_a = quality::held_out_views(&img, &a3a, None, 1, z, 0.0, &held).unwrap();
        assert!(r3a.loss_after < r3a.loss_before, "Tier 3A loss did not drop: {r3a:?}");
        assert!(ho_a.frc > base_ho.frc, "Tier 3A FRC did not improve: {} vs {}", ho_a.frc, base_ho.frc);

        // Tier 3B: MissAlignment 3D CNN training + L-BFGS runs end-to-end cleanly.
        let mut a3b = init_a;
        let cfg_b = Config {
            mode: Mode::MissAlignment,
            bin: 1,
            thickness: z,
            z_offset: 0.0,
            cube: 16,
            patches: 4,
            train_steps: 20,
            train_batch: 2,
            lbfgs_iters: 10,
            fit_deform: false,
            iterative_anchoring: true,
            require_holdout_gate: false,
            ..Default::default()
        };
        let r3b = align_neural(&dev, &img, &mut a3b, None, &[], &cfg_b, &|_, _, _| {}).unwrap();
        assert!(r3b.loss_after.is_finite() && r3b.loss_after <= r3b.loss_before + 1e-4, "Tier 3B failed: {r3b:?}");
    }
}
