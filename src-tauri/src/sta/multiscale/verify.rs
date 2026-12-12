//! Stage 2A: Raw 3D-CTF local dual-band verification (`BandLo` STA admission vs `BandHi`
//! RELION-style `K=8` high-res phase-substitution decoy verification), gold-contamination
//! rejection (`>10%` invalid voxels inside mask), and Mode B non-template evidence ladder
//! (`04_final_design.md` §3.3).

use anyhow::Result;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::deblend::{run_stage2b_deblend, DeblendCalib};
use super::geom::{audit_geometry_drift, GeometryDriftReport, LevelGeom, PhysNm};
use super::kernel::{
    eval_band_score_at_shift, frozen_local_so3_cone, match_roi_over_rotations, prepare_masked_template_ft,
    soft_sphere_mask, whitened_field_and_clutter_denom, PrecomputedTemplates,
};
use super::plan::{MemBudget, PickPyramid};
use super::propose::{NullSite, Proposal};
use super::roi_stream::RoiStream;
use super::weights::{analytic_wedge_mask, make_highres_phase_decoys, SlabPsd};
use crate::spa::fourier::{freq, ft3, ift3, index};
use crate::spa::geom::{angles, euler, Mat};
use crate::sta::cc::rotate;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum EvidenceKind {
    /// Verified on Raw data in independent high-res band `[d_sel .. d_hi]` against external template + `K=8` decoys.
    IdentityVerified,
    /// Verified against cross-half raw `BootstrapRef` (band-capped `>= d_sel`; NEVER promoted to `IdentityVerified`).
    BootstrapVerified,
    /// Verified via independent even/odd raw half-map cross-correlation inside sphere mask.
    HalfCorrSupported,
    /// Verified as a genuine 3D compact object in measured raw wedge (no external structural identity claim).
    RawMorphologySupported,
    /// Proposal-only on enhanced volume (no raw companion; strictly blocked from STA).
    ProposalOnlyFallback,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum StageOp {
    Stage2AVerify,
    Stage2BDeblend,
    Stage2CSupplement,
    Stage1Fallback,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RejectReason {
    BelowLoGate,
    BelowHiDecoy,
    GoldContaminated,
    OutOfBounds,
    InsufficientBand,
    DuplicateShoulder,
    OverSplitRejected,
}

/// Complete audit record for one candidate (both accepted and rejected appear in `decisions.ndjson`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DecisionRecord {
    pub source_idx: usize,
    pub unit_id: u32,
    pub patch_id: u32,
    pub proposal_id: usize,
    pub group_id: u32,
    pub parent_id: Option<usize>,
    pub half_id: u8,
    pub proposal_bin: usize,
    pub evidence_bin: Option<usize>,
    pub stage_op: StageOp,
    pub evidence_kind: EvidenceKind,
    pub accepted_sta: bool,
    pub identity_verified: bool,
    pub reject_reason: Option<RejectReason>,
    pub center_nm: PhysNm,
    pub coarse_center_nm: PhysNm,
    pub diam_nm: f64,
    pub euler_deg: Option<[f64; 3]>,
    pub z_coarse: f32,
    pub s_lo: Option<f32>,
    pub z_lo: Option<f32>,
    pub s_hi: Option<f32>,
    pub delta_hi: Option<f32>,
    pub z_hi: Option<f32>,
    pub verify_band_hi_a: Option<f64>,
    pub gold_invalid_frac: f32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChiralDiag {
    pub evaluated: usize,
    pub target_wins: usize,
    pub median_delta: f32,
}

#[derive(Clone, Debug)]
pub struct VerifyOutput {
    pub decisions: Vec<DecisionRecord>,
    pub geometry_drift: GeometryDriftReport,
    pub slab_null_sigma_lo: f64,
    pub slab_null_sigma_hi: f64,
    pub null_lo_median: f32,
    pub null_lo_mad: f32,
    pub chiral_diag: Option<ChiralDiag>,
    pub psd: SlabPsd,
    pub filter_lo: Vec<f32>,
    pub filter_hi: Vec<f32>,
    pub wedge_mask: Vec<f32>,
}

/// Template provenance tag enforcing `B-M7` at the type level: ONLY `ExternalTemplate` may
/// ever emit `EvidenceKind::IdentityVerified`!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemplateSource {
    ExternalMap,
    CrossHalfBootstrap,
}

pub struct VerifyParams<'a> {
    pub template_cube: Option<&'a [f32]>,
    pub template_source: TemplateSource,
    pub symmetry_ops: &'a [Mat],
    pub dark: bool,
    pub z_lo_threshold: f32,
    pub z_hi_threshold: f32,
    pub k_decoys: usize,
    pub seed: u64,
}

impl<'a> Default for VerifyParams<'a> {
    fn default() -> Self {
        Self {
            template_cube: None,
            template_source: TemplateSource::ExternalMap,
            symmetry_ops: &[],
            dark: true,
            z_lo_threshold: 3.0,
            z_hi_threshold: 2.2,
            k_decoys: 8,
            seed: 0x5EED_2A01,
        }
    }
}

/// Lossless central Fourier crop `n -> n/2` for low-pass `BandLo` (`>= band_sel_a`):
/// `ft3(n/2, fourier_bin2(vol))[k] == (1/8) * ft3(n, vol)[k]` for all `k ∈ [-n/4 .. n/4)³`!
pub(crate) fn crop_ft_half(ft: &(Vec<f32>, Vec<f32>), n: usize) -> (Vec<f32>, Vec<f32>) {
    let m = n / 2;
    let mut re = vec![0.0f32; m * m * m];
    let mut im = vec![0.0f32; m * m * m];
    let scale = 0.125f32;
    for iz in 0..m {
        let kz = freq(iz, m);
        let sz = index(kz, n);
        for iy in 0..m {
            let ky = freq(iy, m);
            let sy = index(ky, n);
            for ix in 0..m {
                let kx = freq(ix, m);
                let sx = index(kx, n);
                let src = (sz * n + sy) * n + sx;
                let dst = (iz * m + iy) * m + ix;
                re[dst] = ft.0[src] * scale;
                im[dst] = ft.1[src] * scale;
            }
        }
    }
    (re, im)
}

fn crop_filter_half(filt: &[f32], n: usize) -> Vec<f32> {
    let m = n / 2;
    let mut out = vec![0.0f32; m * m * m];
    for iz in 0..m {
        let sz = index(freq(iz, m), n);
        for iy in 0..m {
            let sy = index(freq(iy, m), n);
            for ix in 0..m {
                let sx = index(freq(ix, m), n);
                out[(iz * m + iy) * m + ix] = filt[(sz * n + sy) * n + sx];
            }
        }
    }
    out
}

fn fourier_downsample_2x(vol: &[f32], n: usize) -> Vec<f32> {
    let ft = ft3(n, vol);
    let (re, im) = crop_ft_half(&ft, n);
    ift3(n / 2, &re, &im)
}

fn median_mad(vals: &[f32]) -> (f32, f32) {
    if vals.is_empty() {
        return (0.0, 1.0);
    }
    let mut s = vals.to_vec();
    s.sort_by(f32::total_cmp);
    let med = s[s.len() / 2];
    let mut d: Vec<f32> = s.iter().map(|&v| (v - med).abs()).collect();
    d.sort_by(f32::total_cmp);
    (med, (1.4826 * d[d.len() / 2]).max(1e-6))
}

/// Computes fraction of voxels inside particle sphere mask that are flagged as Tier-0 gold
/// (extreme dark outliers `< med - 8*MAD` on raw ROI when explicit mask isn't provided, `B-M4`).
fn estimate_gold_invalid_frac(roi: &[f32], mask: &[f32], global_med: f32, global_mad: f32) -> f32 {
    let gold_thr = global_med - 10.0 * global_mad.max(1e-6);
    let mut tot = 0.0f64;
    let mut bad = 0.0f64;
    for (&v, &w) in roi.iter().zip(mask) {
        if w > 0.1 {
            tot += w as f64;
            if !v.is_finite() || v < gold_thr {
                bad += w as f64;
            }
        }
    }
    if tot <= 1e-9 {
        0.0
    } else {
        (bad / tot) as f32
    }
}

/// Precomputed per-tomogram Stage 2A calibration (cross-fitted `SlabPsd`, lossless `BandLo`
/// Fourier work box `lo_n`, `BandHi` filter, and fold-1 null calibration) enabling bounded-RAM
/// chunked streaming verification of arbitrarily many proposals (`B-B2`).
struct Stage2Calib {
    n: usize,
    lo_n: usize,
    lo_scale: f64,
    use_lo_half: bool,
    apix_eff_a: f64,
    apix_eff_nm: f64,
    ev_bin: Option<usize>,
    prop_bin: usize,
    allow_identity: bool,
    step_deg: f64,
    search_r_lo: f64,
    raw_bg_med: f32,
    raw_bg_mad: f32,
    mask: Vec<f32>,
    mask_lo: Vec<f32>,
    wedge_mask: Vec<f32>,
    psd: SlabPsd,
    filter_lo: Vec<f32>,
    filter_lo_work: Vec<f32>,
    filter_hi: Vec<f32>,
    slab_sigma_lo: f64,
    slab_sigma_hi: f64,
    null_lo_med: f32,
    null_lo_mad: f32,
    tpl_lo: Option<Vec<f32>>,
    base_pre_lo: PrecomputedTemplates,
}

impl Stage2Calib {
    fn build(
        pyr: &PickPyramid,
        diam_nm: f64,
        null_sites: &[NullSite],
        null_rois: &[Vec<f32>],
        params: &VerifyParams<'_>,
    ) -> Self {
        assert_eq!(null_sites.len(), null_rois.len());
        let n = pyr.n_eff;
        let apix_eff_a = pyr.apix_eff_a;
        let apix_eff_nm = apix_eff_a * 0.1;
        let ev_bin = pyr.evidence.as_ref().map(|e| e.bin);
        let prop_bin = pyr.proposal.bin;

        // Lossless 2× Fourier downsampling for `BandLo` (`>= band_sel_a`) when `2 * apix <= band_sel / 2.2`:
        // cuts `BandLo` pose-search compute & scratch RAM by 8× with zero frequency loss!
        let use_lo_half = n >= 64 && n.is_power_of_two() && (apix_eff_a * 2.0) <= (pyr.band_sel_a / 2.2);
        let lo_n = if use_lo_half { n / 2 } else { n };
        let lo_scale = if use_lo_half { 2.0 } else { 1.0 };

        let wedge_mask = analytic_wedge_mask(n, pyr.tilts_deg, pyr.tilt_axis_deg);

        // 1. FFT null ROIs & estimate `SlabPsd` strictly from fold-0 nulls (`B-B3`)
        let null_fts: Vec<(Vec<f32>, Vec<f32>)> = null_rois.par_iter().map(|v| ft3(n, v)).collect();
        let mut psd_indices: Vec<usize> = Vec::new();
        let mut cal_indices: Vec<usize> = Vec::new();
        for (idx, ns) in null_sites.iter().enumerate() {
            if ns.fold == 0 {
                psd_indices.push(idx);
            } else {
                cal_indices.push(idx);
            }
        }
        if psd_indices.is_empty() {
            psd_indices = (0..null_sites.len()).collect();
        }
        if cal_indices.is_empty() {
            cal_indices = (0..null_sites.len()).collect();
        }
        let psd_fts: Vec<(Vec<f32>, Vec<f32>)> = psd_indices.iter().map(|&i| null_fts[i].clone()).collect();

        let psd = SlabPsd::estimate_from_null_fts(n, apix_eff_a, &psd_fts, &wedge_mask, pyr.band_lo_a, pyr.band_hi_a);
        let filter_lo = psd.build_filter(&wedge_mask, pyr.band_lo_a, pyr.band_sel_a);
        let filter_lo_work = if use_lo_half {
            crop_filter_half(&filter_lo, n)
        } else {
            filter_lo.clone()
        };
        let has_hi_band = !pyr.band_limited_by_ctf && (pyr.band_sel_a - pyr.band_hi_a) >= 4.0;
        let filter_hi = if has_hi_band {
            psd.build_filter(&wedge_mask, pyr.band_sel_a, pyr.band_hi_a)
        } else {
            vec![0.0f32; n * n * n]
        };

        // Raw background median/MAD from fold-0 nulls for Tier-0 gold-contamination screening
        let mut bg_sample = Vec::new();
        for &idx in &psd_indices {
            let roi = &null_rois[idx];
            let step = (roi.len() / 256).max(1);
            bg_sample.extend(roi.iter().step_by(step).copied());
        }
        let (raw_bg_med, raw_bg_mad) = median_mad(&bg_sample);

        // Use an outer collar mask (`r = 0.64 D`) so `prepare_masked_template_ft` preserves BOTH
        // internal structural detail AND the full dark-particle-vs-ice mass contrast!
        let radius_vox = (0.64 * diam_nm / apix_eff_nm).clamp(3.5, n as f64 * 0.38);
        let mask = soft_sphere_mask(n, radius_vox, 2.0);
        let mask_lo = soft_sphere_mask(lo_n, (radius_vox / lo_scale).clamp(3.0, lo_n as f64 * 0.38), 1.5);
        let search_r_vox = (pyr.search_r_nm / apix_eff_nm).clamp(2.0, n as f64 * 0.25);
        let search_r_lo = (search_r_vox / lo_scale).clamp(1.5, lo_n as f64 * 0.25);

        let null_fts_lo: Vec<(Vec<f32>, Vec<f32>)> = if use_lo_half {
            null_fts.par_iter().map(|ft| crop_ft_half(ft, n)).collect()
        } else {
            null_fts.clone()
        };

        // Measure reference whitened noise sigma on fold-0 nulls in BandLo (at `lo_n`) and BandHi (at `n`)
        let slab_sigma_lo = if psd_indices.is_empty() || filter_lo_work.iter().all(|&w| w == 0.0) {
            1.0
        } else {
            let mut sigs: Vec<f64> = psd_indices
                .par_iter()
                .map(|&idx| whitened_field_and_clutter_denom(&null_fts_lo[idx], &filter_lo_work, &mask_lo, lo_n, 1.0).2)
                .collect();
            sigs.sort_by(f64::total_cmp);
            sigs[sigs.len() / 2].max(1e-9)
        };
        let slab_sigma_hi = if !has_hi_band || psd_indices.is_empty() || filter_hi.iter().all(|&w| w == 0.0) {
            1.0
        } else {
            let mut sigs: Vec<f64> = psd_indices
                .par_iter()
                .map(|&idx| whitened_field_and_clutter_denom(&null_fts[idx], &filter_hi, &mask, n, 1.0).2)
                .collect();
            sigs.sort_by(f64::total_cmp);
            sigs[sigs.len() / 2].max(1e-9)
        };

        // Crowther-matched BandLo angular step (`Δθ ≈ 90° * band_sel_a / D_Å`, `~9.6°` for 28 nm @ 30 Å):
        // keeps `half_angle = step_lo` (`steps = 1`, `3³ = 27` deltas per hint × top-2 hints <= 54 rotations),
        // covering 100% of the Stage 1 Voronoi cell at BandLo Nyquist resolution (`~20×` faster than 1000-rot cones!).
        let step_deg = (90.0 * pyr.band_sel_a / (diam_nm * 10.0)).clamp(8.0, 12.5);
        let has_tpl = params.template_cube.is_some();
        let (tpl_lo, base_pre_lo) = if let Some(tpl) = params.template_cube {
            assert_eq!(tpl.len(), n * n * n);
            let t_lo = if use_lo_half { fourier_downsample_2x(tpl, n) } else { tpl.to_vec() };
            // Match NullSet extreme-value DOF to the 2-hint Stage 2A local cone (identity + 90° orthogonal hint)
            let base_hints = [
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
            ];
            let base_cone = frozen_local_so3_cone(&base_hints, step_deg, step_deg, params.symmetry_ops);
            let pre = PrecomputedTemplates::build(&t_lo, &mask_lo, lo_n, base_cone);
            (Some(t_lo), pre)
        } else {
            // Template-free Path 2: solid dark (or bright) core (`r = 0.44 D`) surrounded by a
            // zero-valued ice collar inside `mask_lo` (`r = 0.64 D`). When `prepare_masked_template_ft`
            // subtracts the mask-weighted mean, it produces a balanced 3D solid-core-minus-ice-collar
            // matched filter (NEVER zeroed out to a hollow 1-voxel rim!) strictly inside M(k)!
            let sign = if params.dark { -1.0f32 } else { 1.0f32 };
            let core_r = (0.44 * diam_nm / (apix_eff_nm * lo_scale)).clamp(2.0, lo_n as f64 * 0.28);
            let core_mask = soft_sphere_mask(lo_n, core_r, 1.5);
            let sph: Vec<f32> = core_mask.iter().map(|&v| sign * v).collect();
            let id_rot = [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]];
            let pre = PrecomputedTemplates::build(&sph, &mask_lo, lo_n, id_rot.to_vec());
            (None, pre)
        };

        // Calibrate BandLo null distribution on **conjugate-symmetric phase-randomized** fold-1 nulls:
        // preserves the tomogram's EXACT empirical 3D PSD, CTF modulation, and missing wedge M(k)
        // while mathematically destroying any unproposed real particle or carbon edge that accidentally
        // sits inside a random null site (zero circularity, zero top-10% clip, invariant null baseline!).
        let cal_sample: Vec<usize> = if has_tpl && cal_indices.len() > 32 {
            let stride = (cal_indices.len() / 32).max(1);
            cal_indices.iter().step_by(stride).take(32).copied().collect()
        } else {
            cal_indices.clone()
        };
        let k_rep = if has_tpl {
            (32usize / cal_sample.len().max(1)).clamp(1, 2)
        } else {
            (64usize / cal_sample.len().max(1)).clamp(1, 4)
        };
        let lo_apix_a = apix_eff_a * lo_scale;
        let null_scores_lo: Vec<f32> = cal_sample
            .par_iter()
            .flat_map(|&idx| {
                let ft_lo = &null_fts_lo[idx];
                let pr_seed = params.seed ^ 0xA5A5_5A5A_1357_2468u64 ^ ((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let pr_list = make_highres_phase_decoys(&ft_lo.0, &ft_lo.1, lo_n, lo_apix_a, 1e9, k_rep, pr_seed);
                pr_list
                    .into_iter()
                    .map(|pr_ft| {
                        let (_, denom_lo, _) =
                            whitened_field_and_clutter_denom(&pr_ft, &filter_lo_work, &mask_lo, lo_n, slab_sigma_lo);
                        match_roi_over_rotations(
                            &pr_ft,
                            &filter_lo_work,
                            &denom_lo,
                            &base_pre_lo,
                            search_r_lo,
                            slab_sigma_lo,
                        )
                        .score
                    })
                    .collect::<Vec<f32>>()
            })
            .collect();
        let (null_lo_med, raw_null_mad) = if null_scores_lo.len() >= 4 {
            median_mad(&null_scores_lo)
        } else if !null_scores_lo.is_empty() {
            let (m, s) = median_mad(&null_scores_lo);
            (m, s.max(0.55))
        } else {
            (2.2, 0.65)
        };
        let null_lo_mad = raw_null_mad.max(0.35);

        let allow_identity =
            params.template_cube.is_some() && matches!(params.template_source, TemplateSource::ExternalMap) && has_hi_band;

        Self {
            n,
            lo_n,
            lo_scale,
            use_lo_half,
            apix_eff_a,
            apix_eff_nm,
            ev_bin,
            prop_bin,
            allow_identity,
            step_deg,
            search_r_lo,
            raw_bg_med,
            raw_bg_mad,
            mask,
            mask_lo,
            wedge_mask,
            psd,
            filter_lo,
            filter_lo_work,
            filter_hi,
            slab_sigma_lo,
            slab_sigma_hi,
            null_lo_med,
            null_lo_mad,
            tpl_lo,
            base_pre_lo,
        }
    }

    fn verify_slice(
        &self,
        pyr: &PickPyramid,
        proposals: &[Proposal],
        prop_extracted_centers_nm: &[PhysNm],
        prop_rois: &[Vec<f32>],
        prop_in_bounds: &[f32],
        patch_id_offset: u32,
        params: &VerifyParams<'_>,
    ) -> Vec<DecisionRecord> {
        let n = self.n;
        let lo_n = self.lo_n;
        let has_tpl = params.template_cube.is_some();

        proposals
            .par_iter()
            .enumerate()
            .map(|(i, prop)| {
                let patch_id = patch_id_offset + (i as u32) + 1;
                if prop_in_bounds[i] < 0.45 {
                    return DecisionRecord {
                        source_idx: prop.source_idx,
                        unit_id: prop.group_id,
                        patch_id,
                        proposal_id: prop.id,
                        group_id: prop.group_id,
                        parent_id: None,
                        half_id: prop.half_id,
                        proposal_bin: self.prop_bin,
                        evidence_bin: self.ev_bin,
                        stage_op: StageOp::Stage2AVerify,
                        evidence_kind: EvidenceKind::RawMorphologySupported,
                        accepted_sta: false,
                        identity_verified: false,
                        reject_reason: Some(RejectReason::OutOfBounds),
                        center_nm: prop.center_nm,
                        coarse_center_nm: prop.center_nm,
                        diam_nm: prop.diam_nm,
                        euler_deg: None,
                        z_coarse: prop.z_coarse,
                        s_lo: None,
                        z_lo: None,
                        s_hi: None,
                        delta_hi: None,
                        z_hi: None,
                        verify_band_hi_a: Some(if has_tpl { pyr.band_hi_a } else { pyr.band_sel_a }),
                        gold_invalid_frac: 0.0,
                    };
                }
                let roi = &prop_rois[i];
                let gold_frac = estimate_gold_invalid_frac(roi, &self.mask, self.raw_bg_med, self.raw_bg_mad);
                if gold_frac > 0.10 {
                    return DecisionRecord {
                        source_idx: prop.source_idx,
                        unit_id: prop.group_id,
                        patch_id,
                        proposal_id: prop.id,
                        group_id: prop.group_id,
                        parent_id: None,
                        half_id: prop.half_id,
                        proposal_bin: self.prop_bin,
                        evidence_bin: self.ev_bin,
                        stage_op: StageOp::Stage2AVerify,
                        evidence_kind: EvidenceKind::RawMorphologySupported,
                        accepted_sta: false,
                        identity_verified: false,
                        reject_reason: Some(RejectReason::GoldContaminated),
                        center_nm: prop.center_nm,
                        coarse_center_nm: prop.center_nm,
                        diam_nm: prop.diam_nm,
                        euler_deg: None,
                        z_coarse: prop.z_coarse,
                        s_lo: None,
                        z_lo: None,
                        s_hi: None,
                        delta_hi: None,
                        z_hi: None,
                        verify_band_hi_a: Some(if has_tpl { pyr.band_hi_a } else { pyr.band_sel_a }),
                        gold_invalid_frac: gold_frac,
                    };
                }

                // Zero-phase-shift central Fourier crop (`crop_ft_half`) guarantees exact 0.000 nm
                // coordinate alignment between `n` (`128³`) and `lo_n` (`64³`)!
                let full = ft3(n, roi);
                let y_ft_lo = if self.use_lo_half {
                    crop_ft_half(&full, n)
                } else {
                    full.clone()
                };
                let y_ft_full_opt = if self.allow_identity { Some(full) } else { None };

                let (_, denom_lo, _) = whitened_field_and_clutter_denom(
                    &y_ft_lo,
                    &self.filter_lo_work,
                    &self.mask_lo,
                    lo_n,
                    self.slab_sigma_lo,
                );

                // Local SO(3) search in `BandLo` (`lo_n` = 64³ when lossless crop active!):
                // top-2 distinct hints × `steps = 1` (`±step_deg`, <= 54 rotations covering full Stage 1 Voronoi cell).
                let local_pre_opt = if let Some(ref t_lo) = self.tpl_lo {
                    if !prop.rot_hints.is_empty() {
                        let hints = &prop.rot_hints[..prop.rot_hints.len().min(2)];
                        let cone = frozen_local_so3_cone(hints, self.step_deg, self.step_deg, params.symmetry_ops);
                        Some(PrecomputedTemplates::build(t_lo, &self.mask_lo, lo_n, cone))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let pre = local_pre_opt.as_ref().unwrap_or(&self.base_pre_lo);
                let best_lo = match_roi_over_rotations(
                    &y_ft_lo,
                    &self.filter_lo_work,
                    &denom_lo,
                    pre,
                    self.search_r_lo,
                    self.slab_sigma_lo,
                );
                let z_lo = (best_lo.score - self.null_lo_med) / self.null_lo_mad;
                let shift_full = [
                    best_lo.shift_vox[0] * self.lo_scale,
                    best_lo.shift_vox[1] * self.lo_scale,
                    best_lo.shift_vox[2] * self.lo_scale,
                ];
                let base_c = prop_extracted_centers_nm[i];
                let refined_nm = PhysNm([
                    base_c.0[0] + shift_full[0] * self.apix_eff_nm,
                    base_c.0[1] + shift_full[1] * self.apix_eff_nm,
                    base_c.0[2] + shift_full[2] * self.apix_eff_nm,
                ]);
                let best_rot = pre.rotations[best_lo.rot_idx];
                let eul = if has_tpl { Some(angles(&best_rot)) } else { None };

                // Gold-Standard STA admission (`B-B5`): STRICTLY `BandLo` (`>= band_sel_a`)!
                let pass_lo = z_lo >= params.z_lo_threshold;

                // Independent `BandHi` (`[band_sel_a .. band_hi_a]`) + `K=8` RELION-style high-res
                // phase-substitution decoys at full `n` (ONLY 1 template rotation + O(N) phase ramp!)
                let (s_hi_opt, delta_hi_opt, z_hi_opt, pass_hi) = if self.allow_identity && pass_lo {
                    let tpl_full = params.template_cube.unwrap();
                    let y_ft_full = y_ft_full_opt.as_ref().unwrap();
                    let (_, denom_hi, _) =
                        whitened_field_and_clutter_denom(y_ft_full, &self.filter_hi, &self.mask, n, self.slab_sigma_hi);
                    let cx = ((n as isize / 2) + shift_full[0].round() as isize).clamp(0, n as isize - 1) as usize;
                    let cy = ((n as isize / 2) + shift_full[1].round() as isize).clamp(0, n as isize - 1) as usize;
                    let cz = ((n as isize / 2) + shift_full[2].round() as isize).clamp(0, n as isize - 1) as usize;
                    let clut_hi = denom_hi[(cz * n + cy) * n + cx];
                    let t_rot_full = rotate(tpl_full, n, &best_rot);
                    let t_ft_full = prepare_masked_template_ft(&t_rot_full, &self.mask, n);
                    let s_hi = eval_band_score_at_shift(
                        y_ft_full,
                        &t_ft_full,
                        &self.filter_hi,
                        n,
                        shift_full,
                        clut_hi,
                        self.slab_sigma_hi,
                    );

                    let dec_seed = params.seed ^ ((prop.id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let decoys = make_highres_phase_decoys(
                        &t_ft_full.0,
                        &t_ft_full.1,
                        n,
                        self.apix_eff_a,
                        pyr.band_sel_a,
                        params.k_decoys,
                        dec_seed,
                    );
                    let dec_scores: Vec<f32> = decoys
                        .iter()
                        .map(|dft| {
                            eval_band_score_at_shift(
                                y_ft_full,
                                dft,
                                &self.filter_hi,
                                n,
                                shift_full,
                                clut_hi,
                                self.slab_sigma_hi,
                            )
                        })
                        .collect();
                    let max_dec = dec_scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let (med_dec, mad_dec) = median_mad(&dec_scores);
                    let delta_hi = s_hi - max_dec;
                    let z_hi = (s_hi - med_dec) / mad_dec.max(0.25);
                    let ok_hi = delta_hi > 0.0 && z_hi >= params.z_hi_threshold;
                    (Some(s_hi), Some(delta_hi), Some(z_hi), ok_hi)
                } else {
                    (None, None, None, false)
                };

                let (ev_kind, rej) = match (pass_lo, self.allow_identity, pass_hi, params.template_source, has_tpl) {
                    (false, _, _, _, _) => (EvidenceKind::RawMorphologySupported, Some(RejectReason::BelowLoGate)),
                    (true, true, true, TemplateSource::ExternalMap, true) => (EvidenceKind::IdentityVerified, None),
                    (true, true, false, TemplateSource::ExternalMap, true) => (EvidenceKind::RawMorphologySupported, None),
                    (true, _, _, TemplateSource::CrossHalfBootstrap, true) => (EvidenceKind::BootstrapVerified, None),
                    (true, _, _, _, _) => (EvidenceKind::RawMorphologySupported, None),
                };

                DecisionRecord {
                    source_idx: prop.source_idx,
                    unit_id: prop.group_id,
                    patch_id,
                    proposal_id: prop.id,
                    group_id: prop.group_id,
                    parent_id: None,
                    half_id: prop.half_id,
                    proposal_bin: self.prop_bin,
                    evidence_bin: self.ev_bin,
                    stage_op: StageOp::Stage2AVerify,
                    evidence_kind: ev_kind,
                    accepted_sta: pass_lo,
                    identity_verified: ev_kind == EvidenceKind::IdentityVerified,
                    reject_reason: rej,
                    center_nm: refined_nm,
                    coarse_center_nm: prop.center_nm,
                    diam_nm: prop.diam_nm,
                    euler_deg: eul,
                    z_coarse: prop.z_coarse,
                    s_lo: Some(best_lo.score),
                    z_lo: Some(z_lo),
                    s_hi: s_hi_opt,
                    delta_hi: delta_hi_opt,
                    z_hi: z_hi_opt,
                    verify_band_hi_a: Some(if has_tpl { pyr.band_hi_a } else { pyr.band_sel_a }),
                    gold_invalid_frac: gold_frac,
                }
            })
            .collect()
    }
}

/// Runs Stage 2A dual-band raw verification on in-memory extracted ROIs + cross-fitted `NullSite` ROIs.
pub fn verify_proposals_in_memory(
    pyr: &PickPyramid,
    proposals: &[Proposal],
    prop_extracted_centers_nm: &[PhysNm],
    prop_rois: &[Vec<f32>],
    prop_in_bounds: &[f32],
    null_sites: &[NullSite],
    null_rois: &[Vec<f32>],
    params: &VerifyParams<'_>,
) -> Result<VerifyOutput> {
    assert_eq!(proposals.len(), prop_rois.len());
    assert_eq!(proposals.len(), prop_extracted_centers_nm.len());
    assert_eq!(null_sites.len(), null_rois.len());

    let diam_nm = proposals.first().map_or(28.0, |p| p.diam_nm);
    let calib = Stage2Calib::build(pyr, diam_nm, null_sites, null_rois, params);
    let decisions = calib.verify_slice(pyr, proposals, prop_extracted_centers_nm, prop_rois, prop_in_bounds, 0, params);

    let deltas_nm: Vec<[f64; 3]> = decisions
        .iter()
        .filter(|d| d.accepted_sta)
        .map(|d| [
            d.center_nm.0[0] - d.coarse_center_nm.0[0],
            d.center_nm.0[1] - d.coarse_center_nm.0[1],
            d.center_nm.0[2] - d.coarse_center_nm.0[2],
        ])
        .collect();
    let geometry_drift = audit_geometry_drift(&deltas_nm, pyr.proposal.geom.mean_apix_nm(), params.seed);

    let chiral_diag = if calib.allow_identity && pyr.band_hi_a <= 20.0 {
        compute_chiral_diag(&calib, &decisions, prop_rois, params.template_cube.unwrap())
    } else {
        None
    };

    Ok(VerifyOutput {
        decisions,
        geometry_drift,
        slab_null_sigma_lo: calib.slab_sigma_lo,
        slab_null_sigma_hi: calib.slab_sigma_hi,
        null_lo_median: calib.null_lo_med,
        null_lo_mad: calib.null_lo_mad,
        chiral_diag,
        psd: calib.psd,
        filter_lo: calib.filter_lo,
        filter_hi: calib.filter_hi,
        wedge_mask: calib.wedge_mask,
    })
}

fn compute_chiral_diag(
    calib: &Stage2Calib,
    decisions: &[DecisionRecord],
    prop_rois: &[Vec<f32>],
    tpl: &[f32],
) -> Option<ChiralDiag> {
    let n = calib.n;
    let mut top_ids: Vec<usize> = decisions
        .iter()
        .enumerate()
        .filter(|(_, d)| d.identity_verified)
        .map(|(i, _)| i)
        .collect();
    top_ids.sort_by(|&a, &b| decisions[b].z_hi.unwrap_or(0.0).total_cmp(&decisions[a].z_hi.unwrap_or(0.0)));
    top_ids.truncate(24);
    if top_ids.is_empty() {
        return None;
    }
    let mut mirror_tpl = vec![0.0f32; n * n * n];
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                mirror_tpl[(z * n + y) * n + (n - 1 - x)] = tpl[(z * n + y) * n + x];
            }
        }
    }
    let mut deltas = Vec::with_capacity(top_ids.len());
    let mut wins = 0usize;
    for &idx in &top_ids {
        let dec = &decisions[idx];
        let rot = dec
            .euler_deg
            .map(|[r, t, p]| euler(r, t, p))
            .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let m_rot = rotate(&mirror_tpl, n, &rot);
        let m_ft = prepare_masked_template_ft(&m_rot, &calib.mask, n);
        let y_ft = ft3(n, &prop_rois[idx]);
        let (_, denom_hi, _) =
            whitened_field_and_clutter_denom(&y_ft, &calib.filter_hi, &calib.mask, n, calib.slab_sigma_hi);
        let sh = [
            (dec.center_nm.0[0] - dec.coarse_center_nm.0[0]) / calib.apix_eff_nm,
            (dec.center_nm.0[1] - dec.coarse_center_nm.0[1]) / calib.apix_eff_nm,
            (dec.center_nm.0[2] - dec.coarse_center_nm.0[2]) / calib.apix_eff_nm,
        ];
        let cx = ((n as isize / 2) + sh[0].round() as isize).clamp(0, n as isize - 1) as usize;
        let cy = ((n as isize / 2) + sh[1].round() as isize).clamp(0, n as isize - 1) as usize;
        let cz = ((n as isize / 2) + sh[2].round() as isize).clamp(0, n as isize - 1) as usize;
        let clut_hi = denom_hi[(cz * n + cy) * n + cx];
        let s_m = eval_band_score_at_shift(&y_ft, &m_ft, &calib.filter_hi, n, sh, clut_hi, calib.slab_sigma_hi);
        let d = dec.s_hi.unwrap_or(0.0) - s_m;
        if d > 0.0 {
            wins += 1;
        }
        deltas.push(d);
    }
    let (med, _) = median_mad(&deltas);
    Some(ChiralDiag { evaluated: top_ids.len(), target_wins: wins, median_delta: med })
}

/// Memory-bounded streaming Stage 2A + optional Stage 2B executor (`B-B2`):
/// 1. Extracts & calibrates on `null_sites` once (capped to fit cleanly inside `budget`),
///    retaining only compact `lo_n` (`64³`) null ROIs (`<= 32 MiB`) if Stage 2B is enabled.
/// 2. Streams `proposals` in chunks of `<= 64` ROIs (`<= 512 MiB`), verifying + de-blending
///    each chunk and IMMEDIATELY dropping ROI buffers from RAM & `budget` before the next chunk!
pub fn run_stage2a_and_2b_streaming(
    pyr: &PickPyramid,
    proposals: &[Proposal],
    null_sites: &[NullSite],
    params: &VerifyParams<'_>,
    deblend: bool,
    budget: &mut MemBudget,
) -> Result<(VerifyOutput, Vec<DecisionRecord>)> {
    let ev = pyr
        .evidence
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("E_NO_RAW_EVIDENCE: Stage 2A requires RawVolRef"))?;
    let stream = RoiStream::open(&ev.path)?;
    let ev_geom: &LevelGeom = &ev.geom;
    let n = pyr.n_eff;
    let roi_bytes_each = n * n * n * 4;
    let raw_box_n = (((n as f64) * pyr.apix_eff_a / ev_geom.mean_apix_a()).round() as usize).max(n);

    // Cap null extraction count to fit cleanly in <= 35% of remaining host budget (min 16 nulls)
    let max_nulls_budget = ((budget.remaining_host() * 35 / 100) / roi_bytes_each.max(1)).clamp(16, 128);
    let active_nulls = &null_sites[..null_sites.len().min(max_nulls_budget)];
    let null_centers: Vec<(usize, [isize; 3])> = active_nulls
        .iter()
        .enumerate()
        .map(|(i, ns)| {
            let v = ev_geom.nm_to_vox(ns.center_nm);
            (i, [v[0].round() as isize, v[1].round() as isize, v[2].round() as isize])
        })
        .collect();
    let n_extracted = stream.read_rois_resampled(&null_centers, raw_box_n, n, budget)?;
    let n_bytes = n_extracted.len() * roi_bytes_each;
    let null_rois: Vec<Vec<f32>> = n_extracted.into_iter().map(|r| r.data).collect();

    let diam_nm = proposals.first().map_or(28.0, |p| p.diam_nm);
    let calib = Stage2Calib::build(pyr, diam_nm, active_nulls, &null_rois, params);

    // Retain at most 32 compact `lo_n` null ROIs for Stage 2B circularity-free calibration (`<= 32 MiB`)
    let deblend_nulls_lo: Vec<Vec<f32>> = if deblend && calib.tpl_lo.is_some() {
        null_rois
            .iter()
            .take(32)
            .map(|r| if calib.use_lo_half { fourier_downsample_2x(r, n) } else { r.clone() })
            .collect()
    } else {
        Vec::new()
    };
    // Drop full-resolution `null_rois` BEFORE streaming proposal chunks!
    drop(null_rois);
    budget.release_host(n_bytes);

    let chunk_size = ((budget.remaining_host() * 45 / 100) / roi_bytes_each.max(1)).clamp(8, 64);
    let mut all_decisions = Vec::with_capacity(proposals.len());
    let mut all_deblended = Vec::new();
    let mut deblend_calib: Option<DeblendCalib> = None;
    let mut top_chiral_rois: Vec<(f32, DecisionRecord, Vec<f32>)> = Vec::new();

    for chunk_start in (0..proposals.len()).step_by(chunk_size) {
        let chunk_end = (chunk_start + chunk_size).min(proposals.len());
        let p_slice = &proposals[chunk_start..chunk_end];
        let p_centers: Vec<(usize, [isize; 3])> = p_slice
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let v = ev_geom.nm_to_vox(p.center_nm);
                (i, [v[0].round() as isize, v[1].round() as isize, v[2].round() as isize])
            })
            .collect();
        let p_ext_nm: Vec<PhysNm> = p_centers
            .iter()
            .map(|&(_, c)| ev_geom.vox_to_nm([c[0] as f64, c[1] as f64, c[2] as f64]))
            .collect();
        let p_ex = stream.read_rois_resampled(&p_centers, raw_box_n, n, budget)?;
        let p_bytes = p_ex.len() * roi_bytes_each;
        let prop_in: Vec<f32> = p_ex.iter().map(|r| r.in_bounds_frac).collect();
        let prop_rois: Vec<Vec<f32>> = p_ex.into_iter().map(|r| r.data).collect();

        let mut chunk_decs = calib.verify_slice(
            pyr,
            p_slice,
            &p_ext_nm,
            &prop_rois,
            &prop_in,
            chunk_start as u32,
            params,
        );

        // Keep up to 24 highest-z_hi ROIs for dataset-level chiral check
        if calib.allow_identity && pyr.band_hi_a <= 20.0 {
            for (d, roi) in chunk_decs.iter().zip(&prop_rois) {
                if d.identity_verified {
                    let sc = d.z_hi.unwrap_or(0.0);
                    if top_chiral_rois.len() < 24 || sc > top_chiral_rois.last().map_or(f32::NEG_INFINITY, |x| x.0) {
                        top_chiral_rois.push((sc, d.clone(), roi.clone()));
                        top_chiral_rois.sort_by(|a, b| b.0.total_cmp(&a.0));
                        top_chiral_rois.truncate(24);
                    }
                }
            }
        }

        // Optional Stage 2B per-proposal centered local joint NNLS de-blending on `lo_n` (`64³`)!
        if deblend {
            if let Some(ref tpl_lo) = calib.tpl_lo {
                if p_slice.iter().any(|p| p.deblend_trigger) {
                    let rois_lo: Vec<Vec<f32>> = prop_rois
                        .par_iter()
                        .map(|r| if calib.use_lo_half { fourier_downsample_2x(r, n) } else { r.clone() })
                        .collect();
                    let (extra, cal) = run_stage2b_deblend(
                        p_slice,
                        &mut chunk_decs,
                        &rois_lo,
                        &deblend_nulls_lo,
                        tpl_lo,
                        &calib.filter_lo_work,
                        calib.lo_n,
                        calib.apix_eff_nm * calib.lo_scale,
                        deblend_calib,
                    );
                    if deblend_calib.is_none() {
                        deblend_calib = Some(cal);
                    }
                    all_deblended.extend(extra);
                }
            }
        }

        all_decisions.extend(chunk_decs);
        drop(prop_rois);
        budget.release_host(p_bytes);
    }

    let deltas_nm: Vec<[f64; 3]> = all_decisions
        .iter()
        .filter(|d| d.accepted_sta)
        .map(|d| [
            d.center_nm.0[0] - d.coarse_center_nm.0[0],
            d.center_nm.0[1] - d.coarse_center_nm.0[1],
            d.center_nm.0[2] - d.coarse_center_nm.0[2],
        ])
        .collect();
    let geometry_drift = audit_geometry_drift(&deltas_nm, pyr.proposal.geom.mean_apix_nm(), params.seed);

    let chiral_diag = if calib.allow_identity && pyr.band_hi_a <= 20.0 && !top_chiral_rois.is_empty() {
        let c_decs: Vec<DecisionRecord> = top_chiral_rois.iter().map(|x| x.1.clone()).collect();
        let c_rois: Vec<Vec<f32>> = top_chiral_rois.into_iter().map(|x| x.2).collect();
        compute_chiral_diag(&calib, &c_decs, &c_rois, params.template_cube.unwrap())
    } else {
        None
    };

    Ok((
        VerifyOutput {
            decisions: all_decisions,
            geometry_drift,
            slab_null_sigma_lo: calib.slab_sigma_lo,
            slab_null_sigma_hi: calib.slab_sigma_hi,
            null_lo_median: calib.null_lo_med,
            null_lo_mad: calib.null_lo_mad,
            chiral_diag,
            psd: calib.psd,
            filter_lo: calib.filter_lo,
            filter_hi: calib.filter_hi,
            wedge_mask: calib.wedge_mask,
        },
        all_deblended,
    ))
}

/// Convenience streaming wrapper (Stage 2A only).
pub fn run_stage2a_streaming(
    pyr: &PickPyramid,
    proposals: &[Proposal],
    null_sites: &[NullSite],
    params: &VerifyParams<'_>,
    budget: &mut MemBudget,
) -> Result<VerifyOutput> {
    let (out, _) = run_stage2a_and_2b_streaming(pyr, proposals, null_sites, params, false, budget)?;
    Ok(out)
}
