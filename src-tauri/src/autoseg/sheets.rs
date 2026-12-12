//! Automated 3D membrane & sheet detection:
//! 1. Primary (when MemBrain-seg model is installed and in-domain): native Rust/Burn 3D DynUNet.
//! 2. Out-of-domain credibility check: verifies foreground volume fraction sanity AND physical
//!    3D Hessian sheetness enrichment so plastic-section resin tomograms or protein plaques
//!    don't silently accept spurious out-of-distribution neural masks.
//! 3. Pure-math multi-scale 3D Hessian sheetness detector (with eigenvector-3 non-maximum
//!    suppression, hysteresis linking, and 3D volume filtering) as both a zero-checkpoint
//!    fallback and a paired-sheet resin-section detector.

use std::path::Path;

use anyhow::Result;
use rayon::prelude::*;
use serde::Serialize;

use super::scale_space::{
    clean_components_26, eigen3_sorted, gauss3_aniso, hessian_at, resample_box, robust_pos,
    upsample_mask, work_grid_dims,
};

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SheetResult {
    /// Full-resolution membrane/sheet voxel mask (`n[0] * n[1] * n[2]`).
    pub mask: Vec<bool>,
    /// Optional discrete per-voxel membrane provenance (`0=none, 1=bin1, 2=bin2, 3=coarseSupported, 4=coarseOnly`).
    #[serde(skip)]
    pub prov: Option<Vec<u8>>,
    /// Number of voxels contributed exclusively as hardened `CoarseOnly` Z-caps (`prov == 4`).
    pub coarse_only_voxels: usize,
    /// Detector provenance (`"membrain"` | `"tmvseg-m"` | `"tmvseg-m-multiscale"` | `"hessian-sheet"` | `"none"`).
    pub detector: String,
    /// Number of kept 3D sheet components.
    pub components: usize,
    /// Foreground fraction of membrane voxels.
    pub fraction: f32,
    /// Sheetness enrichment ratio (mean Hessian sheetness on positives vs background median).
    pub sheetness_ratio: f32,
    /// Warnings / fallback notes (e.g., MemBrain credibility gate trigger).
    pub warnings: Vec<String>,
}

impl SheetResult {
    /// Returns the verified-only membrane mask (`prov != MEM_PROV_COARSE_ONLY`) for filament
    /// hard exclusion and dual-mode vesicle closure auditing (`CR-10`).
    pub fn verified_exclusion_mask(&self) -> std::borrow::Cow<'_, [bool]> {
        match &self.prov {
            Some(p) if self.coarse_only_voxels > 0 => {
                let m: Vec<bool> = self
                    .mask
                    .par_iter()
                    .zip(p.par_iter())
                    .map(|(&b, &pv)| b && pv != crate::membrane::MEM_PROV_COARSE_ONLY)
                    .collect();
                std::borrow::Cow::Owned(m)
            }
            _ => std::borrow::Cow::Borrowed(&self.mask),
        }
    }
}

/// Computes multi-scale 3D Frangi-style sheetness score & principal normal on foreground-positive
/// standardized volume `vol` (`dims`, physical `apix_a` Å/px).
pub fn compute_sheetness_field(
    vol: &[f32],
    dims: [usize; 3],
    apix_a: [f32; 3],
    scales_nm: &[f32],
) -> (Vec<f32>, Vec<[f32; 3]>) {
    let [nx, ny, nz] = dims;
    let apix_nm = [apix_a[0] * 0.1, apix_a[1] * 0.1, apix_a[2] * 0.1];
    let n = nx * ny * nz;
    let mut best_score = vec![0f32; n];
    let mut best_norm = vec![[0f32; 3]; n];
    let beta2 = 2.0 * 0.50f32 * 0.50f32; // tolerates mild sheet curvature

    for &s_nm in scales_nm {
        // Skip scales unresolved by sampling (< 0.85 voxels in XY)
        let sx = (s_nm / apix_nm[0].max(0.05)) as f64;
        let sy = (s_nm / apix_nm[1].max(0.05)) as f64;
        let sz = (s_nm / apix_nm[2].max(0.05)) as f64;
        if sx < 0.7 || sy < 0.7 {
            continue;
        }
        let g = gauss3_aniso(vol, dims, [sx, sy, sz]);
        let mut sc = vec![0f32; n];
        let mut nm = vec![[0f32; 3]; n];
        sc.par_chunks_mut(nx * ny)
            .zip(nm.par_chunks_mut(nx * ny))
            .enumerate()
            .for_each(|(z, (sp, np))| {
                if z == 0 || z + 1 >= nz {
                    return;
                }
                for y in 1..ny.saturating_sub(1) {
                    for x in 1..nx.saturating_sub(1) {
                        let h = hessian_at(&g, dims, apix_nm, s_nm, x, y, z);
                        let (l, _v0, v2) = eigen3_sorted(h);
                        // Bright sheet (flipped Cryo-ET dark density): λ₃ << 0, |λ₁|, |λ₂| << |λ₃|
                        if l[2] < 0.0 {
                            let a2 = l[1].abs();
                            let a3 = -l[2];
                            let rb = a2 / (a3 + 1e-6);
                            let plate = (-rb * rb / beta2).exp();
                            let score = a3 * plate;
                            let j = y * nx + x;
                            sp[j] = score;
                            np[j] = v2;
                        }
                    }
                }
            });
        for i in 0..n {
            if sc[i] > best_score[i] {
                best_score[i] = sc[i];
                best_norm[i] = nm[i];
            }
        }
    }
    (best_score, best_norm)
}

/// Pure-math 3D Hessian sheet detector with normal-direction non-maximum suppression,
/// hysteresis growth, and physical minimum-volume cleanup.
pub fn detect_hessian_sheets(
    pos_std_vol: &[f32],
    n: [usize; 3],
    apix_a: [f32; 3],
    resin_mode: bool,
    min_nm3: f32,
) -> SheetResult {
    let target_a = if resin_mode { 12.0 } else { 14.0 };
    let (m, work_apix) = work_grid_dims(n, apix_a, target_a, 16_000_000);
    let work = resample_box(pos_std_vol, n, m);
    let scales_nm: &[f32] = if resin_mode { &[2.2, 3.8, 5.5] } else { &[2.0, 3.4] };
    let (score, norm) = compute_sheetness_field(&work, m, work_apix, scales_nm);
    let (med, sd) = robust_pos(&score);
    // Compute overall percentile anchor across ALL voxels so clean/high-SNR membranes aren't
    // rejected when positive voxels are dominated by true sheets, while pure noise stays rejected.
    let step = (score.len() / 250_000).max(1);
    let mut all_s: Vec<f32> = score.iter().step_by(step).copied().filter(|x| x.is_finite()).collect();
    if all_s.is_empty() {
        return SheetResult {
            mask: vec![false; n[0] * n[1] * n[2]],
            prov: None,
            coarse_only_voxels: 0,
            detector: "hessian-sheet".into(),
            components: 0,
            fraction: 0.0,
            sheetness_ratio: 0.0,
            warnings: vec!["sheetness score field empty".into()],
        };
    }
    all_s.sort_by(f32::total_cmp);
    let p995 = all_s[((all_s.len() - 1) * 995) / 1000];
    let p90 = all_s[((all_s.len() - 1) * 90) / 100];
    let p50 = all_s[all_s.len() / 2];
    if p995 <= 1e-6 || p95_or_guard(p995, p90, p50) {
        return SheetResult {
            mask: vec![false; n[0] * n[1] * n[2]],
            prov: None,
            coarse_only_voxels: 0,
            detector: "hessian-sheet".into(),
            components: 0,
            fraction: 0.0,
            sheetness_ratio: 0.0,
            warnings: vec![],
        };
    }

    let [mx, my, mz] = m;
    // Combine positive-tail MAD gate with top-percentile dynamic floor (handles both noisy EM & clean slabs)
    let hi_mad = med + if resin_mode { 3.5 } else { 4.2 } * sd;
    let hi_thr = hi_mad.min(p995 * 0.62).max(p90 + 2.5 * (p90 - p50).max(sd * 0.5));
    let lo_thr = (hi_thr * 0.58).max(p50 + 1.5 * sd.min(p995 * 0.2));

    // Non-maximum suppression along principal sheet normal v₂ (suppresses thick blurry halos)
    let is_ridge = |i: usize| -> bool {
        let s0 = score[i];
        if s0 < lo_thr {
            return false;
        }
        let x = (i % mx) as f32;
        let y = ((i / mx) % my) as f32;
        let z = (i / (mx * my)) as f32;
        let v = norm[i];
        let sample_nn = |dir: f32| -> f32 {
            let px = (x + dir * v[0]).round() as isize;
            let py = (y + dir * v[1]).round() as isize;
            let pz = (z + dir * v[2]).round() as isize;
            if px < 0 || py < 0 || pz < 0 || px >= mx as isize || py >= my as isize || pz >= mz as isize {
                return 0.0;
            }
            score[(pz as usize * my + py as usize) * mx + px as usize]
        };
        s0 >= sample_nn(1.0) && s0 >= sample_nn(-1.0)
    };

    let lo_mask: Vec<bool> = (0..score.len()).into_par_iter().map(is_ridge).collect();
    // Hysteresis flood from high-confidence ridge seeds through low-threshold ridge voxels
    let mut hyst = vec![false; score.len()];
    let mut stack = Vec::new();
    for i in 0..score.len() {
        if lo_mask[i] && score[i] >= hi_thr && !hyst[i] {
            hyst[i] = true;
            stack.push(i);
            while let Some(u) = stack.pop() {
                let x = u % mx;
                let y = (u / mx) % my;
                let z = u / (mx * my);
                for zz in z.saturating_sub(1)..=(z + 1).min(mz - 1) {
                    let zoff = zz * my * mx;
                    for yy in y.saturating_sub(1)..=(y + 1).min(my - 1) {
                        let yoff = zoff + yy * mx;
                        for xx in x.saturating_sub(1)..=(x + 1).min(mx - 1) {
                            let j = yoff + xx;
                            if lo_mask[j] && !hyst[j] {
                                hyst[j] = true;
                                stack.push(j);
                            }
                        }
                    }
                }
            }
        }
    }

    // Dilate 1 work voxel to restore full membrane wall thickness for clean Color-Zone coverage
    let vox_nm3 = (work_apix[0] * 0.1) * (work_apix[1] * 0.1) * (work_apix[2] * 0.1);
    let min_vox = ((min_nm3 / vox_nm3.max(1e-4)).round() as usize).max(12);
    let (cleaned, comps) = clean_components_26(&hyst, m, min_vox);

    // Measure sheetness enrichment on kept mask
    let mut pos_sum = 0.0f64;
    let mut pos_cnt = 0usize;
    for (i, &b) in cleaned.iter().enumerate() {
        if b {
            pos_sum += score[i] as f64;
            pos_cnt += 1;
        }
    }
    let ratio = if pos_cnt > 0 && med > 1e-9 {
        ((pos_sum / pos_cnt as f64) as f32) / med
    } else {
        0.0
    };
    let full_mask = upsample_mask(&cleaned, m, n);
    let fg = full_mask.iter().filter(|&&b| b).count();
    SheetResult {
        mask: full_mask,
        prov: None,
        coarse_only_voxels: 0,
        detector: "hessian-sheet".into(),
        components: comps,
        fraction: fg as f32 / (n[0] * n[1] * n[2]).max(1) as f32,
        sheetness_ratio: ratio,
        warnings: vec![],
    }
}

#[inline]
fn p95_or_guard(p995: f32, p90: f32, p50: f32) -> bool {
    p995 < (p90 - p50).max(1e-4) * 3.5
}

/// Runs MemBrain-seg 3D DynUNet when `model_path` is available, performs an out-of-domain
/// physical credibility check (foreground fraction sanity + Hessian sheetness enrichment),
/// and falls back cleanly to `detect_hessian_sheets` when absent or out-of-domain.
pub fn detect_membranes(
    raw_vol: &[f32],
    pos_std_vol: &[f32],
    n: [usize; 3],
    apix_a: [f32; 3],
    model_path: Option<&Path>,
    resin_mode: bool,
    bright_density: bool,
    pass: crate::membrane::Pass,
    cancel: &std::sync::atomic::AtomicBool,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<SheetResult> {
    let mut warnings = Vec::new();
    let mean_px = (apix_a[0] + apix_a[1] + apix_a[2]) / 3.0;
    // Neural membrane models expect Cryo-ET dark biological density; flip polarity once if bright.
    let flipped_storage: Option<Vec<f32>> = if bright_density {
        Some(raw_vol.par_iter().map(|&x| if x.is_finite() { -x } else { 0.0 }).collect())
    } else {
        None
    };
    let neural_vol: &[f32] = flipped_storage.as_deref().unwrap_or(raw_vol);

    if resin_mode {
        warnings.push("Resin/plastic-section profile: bypassing cryo-trained MemBrain-seg and using multi-scale 3D Hessian sheetness".into());
    } else if mean_px > 16.0 {
        warnings.push(format!(
            "Coarse voxel spacing ({:.2} Å/px > 16 Å/px): enforcing never-upsample policy (skipping 10 Å MemBrain-seg; using 3D Hessian sheetness)",
            mean_px
        ));
    } else if let Some(mp) = model_path {
        if mp.is_file() && mean_px >= 1.5 {
            let run_mb = crate::classify::on_device(|dev| {
                let net = crate::membrane::load(mp, dev)?;
                let tag = net.tag().to_string();
                let label = if tag == "tmvseg-m" { "自动分割：TmvSegNet-M 膜检测" } else { "自动分割：MemBrain 膜检测" };
                let seg = crate::membrane::segment_with_cancel(dev, &net, neural_vol, n, mean_px, pass, Some(cancel), &mut |p| {
                    progress(label, p.done, p.total);
                })?;
                Ok((seg, tag))
            });
            match run_mb {
                Ok(((seg, det_tag), _backend)) => {
                    let fg = seg.mask.iter().filter(|&&b| b).count();
                    let frac = fg as f32 / (n[0] * n[1] * n[2]).max(1) as f32;
                    // Out-of-domain credibility check (Fable M10 fix): evaluate sheetness on
                    // high-confidence neural seeds (`score > 0`) when available so recovering faint
                    // weak-wall voxels cannot dilute mean sheetness and trip an accidental fallback!
                    let has_seeds = seg.score.par_iter().any(|&v| v > 0.0);
                    let (m, work_apix) = work_grid_dims(n, apix_a, 16.0, 8_000_000);
                    let work = resample_box(pos_std_vol, n, m);
                    let (sh, _) = compute_sheetness_field(&work, m, work_apix, &[2.5, 4.0]);
                    let (med, _) = robust_pos(&sh);
                    let [mx, my, mz] = m;
                    let mut p_sum = 0.0f64;
                    let mut p_cnt = 0usize;
                    for z in 0..mz {
                        let nz_i = ((z as f64 + 0.5) * n[2] as f64 / mz as f64) as usize;
                        for y in 0..my {
                            let ny_i = ((y as f64 + 0.5) * n[1] as f64 / my as f64) as usize;
                            for x in 0..mx {
                                let nx_i = ((x as f64 + 0.5) * n[0] as f64 / mx as f64) as usize;
                                let orig_i = (nz_i.min(n[2] - 1) * n[1] + ny_i.min(n[1] - 1)) * n[0] + nx_i.min(n[0] - 1);
                                let take = if has_seeds { seg.score[orig_i] > 0.0 } else { seg.mask[orig_i] };
                                if take {
                                    p_sum += sh[(z * my + y) * mx + x] as f64;
                                    p_cnt += 1;
                                }
                            }
                        }
                    }
                    let ratio = if p_cnt > 0 && med > 1e-9 {
                        ((p_sum / p_cnt as f64) as f32) / med
                    } else {
                        0.0
                    };
                    // Credibility criteria:
                    // - Non-empty (>= 0.03%) and not flooding the whole tomogram (<= 35%)
                    // - On resin mode require stronger physical sheetness agreement (>= 1.8x)
                    // - On low-SNR raw Cryo-ET WBP (where Hessian itself degrades), accept >= 1.05x
                    //   so valid neural masks are not silently replaced by an empty Hessian fallback.
                    let min_ratio = if resin_mode { 1.8 } else { 1.05 };
                    let credible = frac >= 0.0003 && frac <= 0.35 && ratio >= min_ratio;
                    if credible {
                        if !resin_mode && ratio < 1.15 {
                            warnings.push(format!(
                                "{det_tag} accepted under low-SNR WBP margin (frac={:.4}, sheetness_ratio={:.2})",
                                frac, ratio
                            ));
                        }
                        return Ok(SheetResult {
                            mask: seg.mask,
                            prov: None,
                            coarse_only_voxels: 0,
                            detector: det_tag,
                            components: seg.components,
                            fraction: frac,
                            sheetness_ratio: ratio,
                            warnings,
                        });
                    }
                    warnings.push(format!(
                        "{det_tag} credibility gate fallback (frac={:.4}, sheetness_ratio={:.2} < {:.2}); switched to 3D Hessian sheetness",
                        frac, ratio, min_ratio
                    ));
                }
                Err(e) => {
                    warnings.push(format!("Neural membrane model failed ({e:#}); fell back to 3D Hessian sheetness"));
                }
            }
        } else {
            warnings.push("Neural membrane checkpoint unavailable or spacing out of range; using 3D Hessian sheetness".into());
        }
    } else {
        warnings.push("MemBrain-seg checkpoint not configured; using pure-math 3D Hessian sheetness".into());
    }

    progress("自动分割：3D Hessian 膜/片状检测", 0, 1);
    let mut fallback = detect_hessian_sheets(pos_std_vol, n, apix_a, resin_mode, 1500.0);
    fallback.warnings.extend(warnings);
    Ok(fallback)
}

/// True multi-volume (`bin4 + bin2 + bin1`) cascading membrane detector operating on the canonical
/// 10 Å working grid `W` with peer high-res base (`bin2 + bin1`), single coarse ridge fold (`bin4`),
/// hardened `CoarseOnly` Z-caps, and XY-tiled `bin1` narrow-band boundary refinement (`04_final_design.md §3.3`).
#[allow(clippy::too_many_arguments)]
pub fn detect_membranes_multiscale(
    stack: &super::scale_stack::ScaleStack,
    target_med_sd: (f32, f32),
    model_path: Option<&Path>,
    resin_mode: bool,
    bright_density: bool,
    pass: crate::membrane::Pass,
    cancel: &std::sync::atomic::AtomicBool,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<SheetResult> {
    let n = stack.target_affine.dims;
    let apix_a = stack.target_affine.spacing_a;
    let mean_px = stack.target_affine.mean_spacing_a();
    let mut warnings = Vec::new();

    // Only use neural multi-volume fusion when Cryo-ET neural model is available & spacing <= 16 Å
    if !resin_mode && mean_px <= 16.0 && mean_px >= 1.5 {
        if let Some(mp) = model_path.filter(|p| p.is_file()) {
            // Canonical 10 Å fusion working grid `W` aligned to target physical box!
            let w_dims = crate::membrane::grid_at(n, mean_px);
            let w_spacing_a = [
                apix_a[0] * (n[0] as f32 / w_dims[0] as f32),
                apix_a[1] * (n[1] as f32 / w_dims[1] as f32),
                apix_a[2] * (n[2] as f32 / w_dims[2] as f32),
            ];
            let w_apix_mean = (w_spacing_a[0] + w_spacing_a[1] + w_spacing_a[2]) / 3.0;
            let w_affine = super::grid::VolumeAffine::new(
                w_dims,
                w_spacing_a,
                stack.target_affine.origin_a,
                true,
            )?;

            let target_is_bin1 = stack.target_slot == Some(super::scale_stack::PhysicalSlot::Fine);
            let coarse_pass = crate::membrane::Pass::Copies(2);

            let run_res = crate::classify::on_device(|dev| {
                let net = crate::membrane::load(mp, dev)?;
                let tag = net.tag().to_string();

                // 1. Target logits on `W` (streamed from SlabSource -> zero full-bin1 RAM spike!)
                let (l_tgt_raw, tgt_gdims, tgt_gapix, _st_t) =
                    crate::membrane::infer_logits_from_slab_source(
                        dev,
                        &net,
                        &stack.target_source,
                        mean_px,
                        bright_density,
                        pass,
                        Some(cancel),
                        &mut |p| progress("多尺度膜检测：目标尺度推理", p.done, p.total),
                    )?;
                let l_tgt_w = if tgt_gdims == w_dims {
                    l_tgt_raw
                } else {
                    let g_aff = super::grid::VolumeAffine::new(
                        tgt_gdims,
                        [tgt_gapix; 3],
                        stack.target_affine.origin_a,
                        true,
                    )?;
                    crate::membrane::resample_logits_world(&l_tgt_raw, &g_aff, &w_affine)
                };

                // 2. External Mid (`bin2`) logits on `W` (when target is `bin1` and Mid is External!)
                let l_mid_w: Option<Vec<f32>> = if target_is_bin1 {
                    if let Some(mid_reg) = stack.mid.external() {
                        let (mut sub_v, sub_aff) =
                            mid_reg.read_target_overlap_box(&stack.target_affine, 24.0)?;
                        if bright_density {
                            sub_v.par_iter_mut().for_each(|v| {
                                *v = if v.is_finite() { -*v } else { 0.0 };
                            });
                        }
                        let (l_m, m_dims, _m_apix, _st_m) = crate::membrane::infer_logits_on_grid(
                            dev,
                            &net,
                            &sub_v,
                            sub_aff.dims,
                            sub_aff.mean_spacing_a(),
                            pass,
                            Some(cancel),
                            &mut |p| progress("多尺度膜检测：bin2 OctaWedge 推理", p.done, p.total),
                        )?;
                        drop(sub_v);
                        let m_sp = [
                            sub_aff.spacing_a[0] * (sub_aff.dims[0] as f32 / m_dims[0] as f32),
                            sub_aff.spacing_a[1] * (sub_aff.dims[1] as f32 / m_dims[1] as f32),
                            sub_aff.spacing_a[2] * (sub_aff.dims[2] as f32 / m_dims[2] as f32),
                        ];
                        let m_aff = super::grid::VolumeAffine::new(m_dims, m_sp, sub_aff.origin_a, true)?;
                        Some(crate::membrane::resample_logits_world(&l_m, &m_aff, &w_affine))
                    } else {
                        None
                    }
                } else {
                    None
                };

                // 3. External Coarse (`bin4`) logits resampled to `W` (native 15.25 Å inference!)
                let l_coarse_w: Option<Vec<f32>> = if let Some(c_reg) = stack.coarse.external() {
                    let (mut sub_v, sub_aff) =
                        c_reg.read_target_overlap_box(&stack.target_affine, 32.0)?;
                    if bright_density {
                        sub_v.par_iter_mut().for_each(|v| {
                            *v = if v.is_finite() { -*v } else { 0.0 };
                        });
                    }
                    let (l_c, c_dims, _c_apix, _st_c) = crate::membrane::infer_logits_on_grid(
                        dev,
                        &net,
                        &sub_v,
                        sub_aff.dims,
                        sub_aff.mean_spacing_a(),
                        coarse_pass,
                        Some(cancel),
                        &mut |p| progress("多尺度膜检测：bin4 OctaWedge 推理", p.done, p.total),
                    )?;
                    drop(sub_v);
                    let c_sp = [
                        sub_aff.spacing_a[0] * (sub_aff.dims[0] as f32 / c_dims[0] as f32),
                        sub_aff.spacing_a[1] * (sub_aff.dims[1] as f32 / c_dims[1] as f32),
                        sub_aff.spacing_a[2] * (sub_aff.dims[2] as f32 / c_dims[2] as f32),
                    ];
                    let c_aff = super::grid::VolumeAffine::new(c_dims, c_sp, sub_aff.origin_a, true)?;
                    Some(crate::membrane::resample_logits_world(&l_c, &c_aff, &w_affine))
                } else {
                    None
                };

                Ok((tag, l_tgt_w, l_mid_w, l_coarse_w))
            });

            match run_res {
                Ok(((det_tag, l_tgt_w, l_mid_w, l_coarse_w), _backend)) => {
                    // Per-layer sanity check (`frac in [0.0003, 0.35]`): drop flooded or empty layers
                    let sane = |v: &[f32]| -> bool {
                        let pos = v.par_iter().filter(|&&x| x > 0.0).count();
                        let fr = pos as f32 / v.len().max(1) as f32;
                        (0.0003..=0.35).contains(&fr)
                    };

                    // Target-anchored Hessian sheetness check on `W` (blocks pure-noise target hallucination!)
                    let mut w_pos_std = stack.target_source.resample_box_streamed(w_dims)?;
                    let sign = if bright_density { 1.0f32 } else { -1.0f32 };
                    let (t_med, t_sd) = target_med_sd;
                    w_pos_std.par_iter_mut().for_each(|x| {
                        *x = if x.is_finite() { sign * (*x - t_med) / t_sd.max(1e-6) } else { 0.0 };
                    });
                    let (sh_w, _) = compute_sheetness_field(&w_pos_std, w_dims, w_spacing_a, &[2.5, 4.0]);
                    drop(w_pos_std);
                    let (sh_med, _) = robust_pos(&sh_w);

                    // Safe lazy companion selection (fixes Codex B1 `then_some(opt.unwrap())` panic!)
                    let (l1_arg, l2_arg, l4_arg) = select_sane_multiscale_layers(
                        target_is_bin1,
                        &l_tgt_w,
                        l_mid_w.as_deref(),
                        l_coarse_w.as_deref(),
                        sane,
                    );

                    if l1_arg.is_some() || l2_arg.is_some() {
                        progress("多尺度膜检测：10 Å 网格脊面融合与 Z-cap 闭合", 0, 1);
                        let mut fused_grid = crate::membrane::fuse_multiscale_membrane_logits(
                            l1_arg,
                            l2_arg,
                            l4_arg,
                            w_dims,
                            w_apix_mean,
                        );
                        // Per-component target sheetness gate (`Codex M6`): prevents one strong real
                        // membrane from pulling an unrelated false component above global 1.05 and
                        // granting it hard filament exclusion!
                        fused_grid.components = filter_membrane_components_by_sheetness(
                            &mut fused_grid.mask_w,
                            &mut fused_grid.prov_w,
                            w_dims,
                            &sh_w,
                            sh_med,
                            1.00,
                        );
                        // Verify target sheetness enrichment on surviving verified positives (`prov in {1,2,3}`)
                        let mut p_sum = 0.0f64;
                        let mut p_cnt = 0usize;
                        for i in 0..fused_grid.mask_w.len() {
                            if fused_grid.mask_w[i]
                                && fused_grid.prov_w[i] != crate::membrane::MEM_PROV_COARSE_ONLY
                            {
                                p_sum += sh_w[i] as f64;
                                p_cnt += 1;
                            }
                        }
                        let ratio = if p_cnt > 0 && sh_med > 1e-9 {
                            ((p_sum / p_cnt as f64) as f32) / sh_med
                        } else {
                            0.0
                        };
                        let w_fg = fused_grid.mask_w.iter().filter(|&&b| b).count();
                        let w_frac = w_fg as f32 / fused_grid.mask_w.len().max(1) as f32;
                        if (0.0003..=0.35).contains(&w_frac) && ratio >= 1.05 {
                            progress("多尺度膜检测：目标分辨率窄带收边", 0, 1);
                            let (full_mask, full_prov) = crate::membrane::refine_membrane_to_target_grid(
                                &fused_grid,
                                &stack.target_source,
                                apix_a,
                                bright_density,
                                target_med_sd,
                            )?;
                            let fg = full_mask.iter().filter(|&&b| b).count();
                            let co_vox = full_prov
                                .par_iter()
                                .filter(|&&p| p == crate::membrane::MEM_PROV_COARSE_ONLY)
                                .count();
                            return Ok(SheetResult {
                                mask: full_mask,
                                prov: Some(full_prov),
                                coarse_only_voxels: co_vox,
                                detector: format!("{det_tag}-multiscale"),
                                components: fused_grid.components,
                                fraction: fg as f32 / (n[0] * n[1] * n[2]).max(1) as f32,
                                sheetness_ratio: ratio,
                                warnings,
                            });
                        }
                        warnings.push(format!(
                            "{det_tag}-multiscale target credibility gate fallback (frac={w_frac:.4}, sheetness_ratio={ratio:.2}); switched to 3D Hessian sheetness"
                        ));
                    }
                }
                Err(e) => {
                    warnings.push(format!(
                        "Multi-volume neural membrane inference failed ({e:#}); fell back to 3D Hessian sheetness"
                    ));
                }
            }
        }
    }

    // Fallback: pure-math 3D Hessian sheetness on target volume (streamed downsample to 14 Å!)
    let (m, work_apix) = work_grid_dims(n, apix_a, if resin_mode { 12.0 } else { 14.0 }, 16_000_000);
    let mut work = stack.target_source.resample_box_streamed(m)?;
    let sign = if bright_density { 1.0f32 } else { -1.0f32 };
    let (t_med, t_sd) = target_med_sd;
    work.par_iter_mut().for_each(|x| {
        *x = if x.is_finite() { sign * (*x - t_med) / t_sd.max(1e-6) } else { 0.0 };
    });
    let mut fb = detect_hessian_sheets(&work, m, work_apix, resin_mode, 1500.0);
    // Upsample work mask back to target dims `n` cleanly
    if m != n {
        fb.mask = upsample_mask(&fb.mask, m, n);
        let fg = fb.mask.iter().filter(|&&b| b).count();
        fb.fraction = fg as f32 / (n[0] * n[1] * n[2]).max(1) as f32;
    }
    fb.warnings.extend(warnings);
    Ok(fb)
}

/// Safe lazy companion layer selection for multi-scale membrane fusion (fixes `Codex B1` panic).
fn select_sane_multiscale_layers<'a, F>(
    target_is_bin1: bool,
    l_tgt_w: &'a [f32],
    l_mid_w: Option<&'a [f32]>,
    l_coarse_w: Option<&'a [f32]>,
    sane: F,
) -> (Option<&'a [f32]>, Option<&'a [f32]>, Option<&'a [f32]>)
where
    F: Fn(&[f32]) -> bool,
{
    let tgt_ok = sane(l_tgt_w).then_some(l_tgt_w);
    let mid_ok = l_mid_w.filter(|v| sane(v));
    let coarse_ok = l_coarse_w.filter(|v| sane(v));
    if target_is_bin1 {
        (tgt_ok, mid_ok, coarse_ok)
    } else {
        (None, tgt_ok, coarse_ok)
    }
}

/// Filters 26-connected membrane components on grid `W` by per-component target sheetness enrichment
/// (`Codex M6`): drops isolated ungrounded components whose own verified voxels have mean target
/// sheetness `< min_ratio * sh_med`, preventing false components from receiving hard exclusion.
fn filter_membrane_components_by_sheetness(
    mask_w: &mut [bool],
    prov_w: &mut [u8],
    dims: [usize; 3],
    sh_w: &[f32],
    sh_med: f32,
    min_ratio: f32,
) -> usize {
    if sh_med <= 1e-9 {
        mask_w.fill(false);
        prov_w.fill(0);
        return 0;
    }
    let [nx, ny, nz] = dims;
    let total = nx * ny * nz;
    let mut seen = vec![false; total];
    let mut stack = Vec::new();
    let mut comp = Vec::new();
    let mut kept_comps = 0usize;
    let thresh = sh_med as f64 * min_ratio as f64;

    // Traverse 26-connected components STRICTLY over verified voxels (`prov != CoarseOnly`, `C13` /
    // gpt-6.3-astra) so a CoarseOnly bridge can NEVER join strong and weak verified components!
    for start in 0..total {
        if !mask_w[start] || seen[start] || prov_w[start] == crate::membrane::MEM_PROV_COARSE_ONLY {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        comp.clear();
        let mut ver_sum = 0.0f64;
        let mut ver_cnt = 0usize;
        while let Some(i) = stack.pop() {
            comp.push(i);
            ver_sum += sh_w[i] as f64;
            ver_cnt += 1;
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
                        if mask_w[j]
                            && !seen[j]
                            && prov_w[j] != crate::membrane::MEM_PROV_COARSE_ONLY
                        {
                            seen[j] = true;
                            stack.push(j);
                        }
                    }
                }
            }
        }
        let ok = ver_cnt > 0 && (ver_sum / ver_cnt as f64) >= thresh;
        if ok {
            kept_comps += 1;
        } else {
            for &idx in &comp {
                mask_w[idx] = false;
                prov_w[idx] = 0;
            }
        }
    }
    // Keep CoarseOnly Z-cap voxels ONLY when anchored within ±2 voxels of a surviving verified membrane!
    for i in 0..total {
        if !mask_w[i] || prov_w[i] != crate::membrane::MEM_PROV_COARSE_ONLY {
            continue;
        }
        let x = i % nx;
        let y = (i / nx) % ny;
        let z = i / (nx * ny);
        let x0 = x.saturating_sub(2);
        let x1 = (x + 2).min(nx - 1);
        let y0 = y.saturating_sub(2);
        let y1 = (y + 2).min(ny - 1);
        let z0 = z.saturating_sub(2);
        let z1 = (z + 2).min(nz - 1);
        let mut anchored = false;
        'chk: for zz in z0..=z1 {
            let zoff = zz * ny * nx;
            for yy in y0..=y1 {
                let yoff = zoff + yy * nx;
                for xx in x0..=x1 {
                    let j = yoff + xx;
                    if mask_w[j] && prov_w[j] != crate::membrane::MEM_PROV_COARSE_ONLY {
                        anchored = true;
                        break 'chk;
                    }
                }
            }
        }
        if !anchored {
            mask_w[i] = false;
            prov_w[i] = 0;
        }
    }
    kept_comps
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_sane_multiscale_layers_never_panics_when_optional_companions_absent() {
        let tgt = vec![1.0f32; 16];
        let mid = vec![1.0f32; 16];
        let coarse = vec![1.0f32; 16];
        // bin1 target with NO mid and NO coarse
        let (l1, l2, l4) = select_sane_multiscale_layers(true, &tgt, None, None, |_| true);
        assert!(l1.is_some() && l2.is_none() && l4.is_none());
        // bin1 target with mid only
        let (l1, l2, l4) = select_sane_multiscale_layers(true, &tgt, Some(&mid), None, |_| true);
        assert!(l1.is_some() && l2.is_some() && l4.is_none());
        // bin1 target with coarse only (the exact Codex B1 crash scenario!)
        let (l1, l2, l4) = select_sane_multiscale_layers(true, &tgt, None, Some(&coarse), |_| true);
        assert!(l1.is_some() && l2.is_none() && l4.is_some());
        // bin2 target with NO coarse (also crashed under old `then_some(unwrap)`)
        let (l1, l2, l4) = select_sane_multiscale_layers(false, &tgt, None, None, |_| true);
        assert!(l1.is_none() && l2.is_some() && l4.is_none());
    }

    #[test]
    fn filter_membrane_components_drops_ungrounded_false_component() {
        let dims = [10, 10, 4];
        let total = 400;
        let mut mask = vec![false; total];
        let mut prov = vec![0u8; total];
        let mut sh = vec![0.5f32; total];
        // Component 1: strong real membrane (x=1..3, y=1..3, z=1) with sh=3.0
        for y in 1..=3 {
            for x in 1..=3 {
                let i = (1 * 10 + y) * 10 + x;
                mask[i] = true;
                prov[i] = 1;
                sh[i] = 3.0;
            }
        }
        // Component 2: false isolated patch (x=7..9, y=7..9, z=2) with sh=0.4 < sh_med=1.0
        for y in 7..=9 {
            for x in 7..=9 {
                let i = (2 * 10 + y) * 10 + x;
                mask[i] = true;
                prov[i] = 1;
                sh[i] = 0.4;
            }
        }
        let kept = filter_membrane_components_by_sheetness(&mut mask, &mut prov, dims, &sh, 1.0, 1.0);
        assert_eq!(kept, 1, "only real sheet component must survive");
        assert!(mask[(1 * 10 + 2) * 10 + 2]);
        assert!(!mask[(2 * 10 + 8) * 10 + 8]);
        assert_eq!(prov[(2 * 10 + 8) * 10 + 8], 0);
    }
}
