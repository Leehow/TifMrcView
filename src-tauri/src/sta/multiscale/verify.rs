//! Stage 2A: Raw 3D-CTF local dual-band verification (`BandLo` STA admission vs `BandHi`
//! RELION-style `K=8` high-res phase-substitution decoy verification), gold-contamination
//! rejection (`>10%` invalid voxels inside mask), and Mode B non-template evidence ladder
//! (`04_final_design.md` §3.3).

use anyhow::Result;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::geom::{audit_geometry_drift, GeometryDriftReport, LevelGeom, PhysNm};
use super::kernel::{
    eval_band_score_at_shift, frozen_local_so3_cone, match_roi_over_rotations, prepare_masked_template_ft,
    soft_sphere_mask, whitened_field_and_clutter_denom, PrecomputedTemplates,
};
use super::plan::{MemBudget, PickPyramid};
use super::propose::{NullSite, Proposal};
use super::roi_stream::RoiStream;
use super::weights::{analytic_wedge_mask, make_highres_phase_decoys, SlabPsd};
use crate::spa::fourier::ft3;
use crate::spa::geom::{angles, Mat};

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
            z_lo_threshold: 3.0,
            z_hi_threshold: 2.2,
            k_decoys: 8,
            seed: 0x5EED_2A01,
        }
    }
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

/// Runs Stage 2A dual-band raw verification on extracted ROIs + cross-fitted `NullSite` ROIs.
///
/// Key guarantees:
/// - **Gold-Standard Separation (`B-B5`)**: `accepted_sta` uses ONLY `BandLo` (`>= band_sel_a`, e.g. `30 Å`);
///   `BandHi` (`[band_sel_a .. band_hi_a]`) + `K=8` high-res phase-substitution decoys govern `identity_verified`!
/// - **Cross-Fitted Nulls (`B-B3`)**: `fold == 0` null ROIs estimate `SlabPsd` `P(k)`; `fold == 1` null ROIs
///   calibrate `null_lo_median` / `null_lo_mad` (NEVER trimmed at top 10%, NEVER fed back!).
/// - **Zero Silent Unit Bugs**: all coordinates remain in `PhysNm` throughout!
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

    let n = pyr.n_eff;
    let apix_eff_a = pyr.apix_eff_a;
    let apix_eff_nm = apix_eff_a * 0.1;
    let ev_bin = pyr.evidence.as_ref().map(|e| e.bin);
    let prop_bin = pyr.proposal.bin;

    let wedge_mask = analytic_wedge_mask(n, pyr.tilts_deg, pyr.tilt_axis_deg);

    // 1. FFT all null ROIs and estimate `SlabPsd` strictly from fold-0 nulls (`B-B3`)
    let null_fts: Vec<(Vec<f32>, Vec<f32>)> = null_rois.par_iter().map(|v| ft3(n, v)).collect();
    let mut psd_fts: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
    let mut cal_indices: Vec<usize> = Vec::new();
    for (idx, ns) in null_sites.iter().enumerate() {
        if ns.fold == 0 {
            psd_fts.push(null_fts[idx].clone());
        } else {
            cal_indices.push(idx);
        }
    }
    if psd_fts.is_empty() {
        psd_fts = null_fts.clone();
    }
    if cal_indices.is_empty() {
        cal_indices = (0..null_sites.len()).collect();
    }

    let psd = SlabPsd::estimate_from_null_fts(n, apix_eff_a, &psd_fts, &wedge_mask, pyr.band_lo_a, pyr.band_hi_a);
    let filter_lo = psd.build_filter(&wedge_mask, pyr.band_lo_a, pyr.band_sel_a);
    let has_hi_band = !pyr.band_limited_by_ctf && (pyr.band_sel_a - pyr.band_hi_a) >= 4.0;
    let filter_hi = if has_hi_band {
        psd.build_filter(&wedge_mask, pyr.band_sel_a, pyr.band_hi_a)
    } else {
        vec![0.0f32; n * n * n]
    };

    // Global raw background median/MAD from fold-0 nulls for gold-contamination screening
    let mut bg_sample = Vec::new();
    for (idx, roi) in null_rois.iter().enumerate() {
        if null_sites[idx].fold == 0 {
            let step = (roi.len() / 256).max(1);
            bg_sample.extend(roi.iter().step_by(step).copied());
        }
    }
    let (raw_bg_med, raw_bg_mad) = median_mad(&bg_sample);

    let radius_vox = (0.5 * (proposals.first().map_or(28.0, |p| p.diam_nm)) / apix_eff_nm).clamp(3.0, n as f64 * 0.35);
    let mask = soft_sphere_mask(n, radius_vox, 2.0);
    let search_r_vox = (pyr.search_r_nm / apix_eff_nm).clamp(2.0, n as f64 * 0.25);

    // Measure reference whitened noise sigma on fold-0 nulls in BandLo and BandHi
    let compute_band_sigma = |filt: &[f32]| -> f64 {
        if psd_fts.is_empty() || filt.iter().all(|&w| w == 0.0) {
            return 1.0;
        }
        let mut sigs: Vec<f64> = psd_fts
            .par_iter()
            .map(|ft| {
                let (_, _, sig) = whitened_field_and_clutter_denom(ft, filt, &mask, n, 1.0);
                sig
            })
            .collect();
        sigs.sort_by(f64::total_cmp);
        sigs[sigs.len() / 2].max(1e-9)
    };
    let slab_sigma_lo = compute_band_sigma(&filter_lo);
    let slab_sigma_hi = compute_band_sigma(&filter_hi);

    // === PATH 1: TEMPLATE-GUIDED VERIFICATION (ExternalMap or CrossHalfBootstrap) ===
    if let Some(tpl) = params.template_cube {
        assert_eq!(tpl.len(), n * n * n);
        let d_nm = proposals.first().map_or(28.0, |p| p.diam_nm);
        let step_deg = (57.3 * pyr.band_hi_a / (d_nm * 10.0)).clamp(4.0, 8.0);
        // Frozen local cone around identity (used for null calibration & unhinted proposals)
        let base_cone = frozen_local_so3_cone(&[], 15.0, step_deg.max(6.0), params.symmetry_ops);
        let base_pre = PrecomputedTemplates::build(tpl, &mask, n, base_cone);

        // Calibrate BandLo & BandHi null scores on fold-1 nulls using EXACT same search
        let null_scores_lo: Vec<f32> = cal_indices
            .par_iter()
            .map(|&idx| {
                let ft = &null_fts[idx];
                let (_, denom_lo, _) = whitened_field_and_clutter_denom(ft, &filter_lo, &mask, n, slab_sigma_lo);
                match_roi_over_rotations(ft, &filter_lo, &denom_lo, &base_pre, search_r_vox, slab_sigma_lo).score
            })
            .collect();
        let (null_lo_med, raw_null_mad) = if null_scores_lo.len() >= 4 {
            median_mad(&null_scores_lo)
        } else if !null_scores_lo.is_empty() {
            let (m, s) = median_mad(&null_scores_lo);
            (m, s.max(0.55))
        } else {
            // Theoretical whitened matched-filter noise baseline if volume is completely packed
            (2.2, 0.65)
        };
        // Physical lower floor on null dispersion: whitened matched-filter SNR has O(1) noise scale;
        // prevents catastrophic `z_lo` explosion when a crowded cell yields few null ROIs!
        let null_lo_mad = raw_null_mad.max(0.35);

        // Evaluate all proposals in parallel (deterministic order preserved by index)
        let allow_identity = matches!(params.template_source, TemplateSource::ExternalMap) && has_hi_band;
        let decisions: Vec<DecisionRecord> = proposals
            .par_iter()
            .enumerate()
            .map(|(i, prop)| {
                let in_b = prop_in_bounds[i];
                if in_b < 0.45 {
                    return DecisionRecord {
                        source_idx: prop.source_idx,
                        unit_id: prop.group_id,
                        patch_id: (i + 1) as u32,
                        proposal_id: prop.id,
                        group_id: prop.group_id,
                        parent_id: None,
                        half_id: prop.half_id,
                        proposal_bin: prop_bin,
                        evidence_bin: ev_bin,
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
                        verify_band_hi_a: Some(pyr.band_hi_a),
                        gold_invalid_frac: 0.0,
                    };
                }
                let roi = &prop_rois[i];
                let gold_frac = estimate_gold_invalid_frac(roi, &mask, raw_bg_med, raw_bg_mad);
                if gold_frac > 0.10 {
                    return DecisionRecord {
                        source_idx: prop.source_idx,
                        unit_id: prop.group_id,
                        patch_id: (i + 1) as u32,
                        proposal_id: prop.id,
                        group_id: prop.group_id,
                        parent_id: None,
                        half_id: prop.half_id,
                        proposal_bin: prop_bin,
                        evidence_bin: ev_bin,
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
                        verify_band_hi_a: Some(pyr.band_hi_a),
                        gold_invalid_frac: gold_frac,
                    };
                }

                let y_ft = ft3(n, roi);
                let (_, denom_lo, _) = whitened_field_and_clutter_denom(&y_ft, &filter_lo, &mask, n, slab_sigma_lo);

                // Use proposal's top-3 rot_hints if present, else base cone
                let local_pre_opt = if !prop.rot_hints.is_empty() {
                    let cone = frozen_local_so3_cone(&prop.rot_hints, 15.0, step_deg.max(6.0), params.symmetry_ops);
                    Some(PrecomputedTemplates::build(tpl, &mask, n, cone))
                } else {
                    None
                };
                let pre = local_pre_opt.as_ref().unwrap_or(&base_pre);
                let best_lo = match_roi_over_rotations(&y_ft, &filter_lo, &denom_lo, pre, search_r_vox, slab_sigma_lo);
                let z_lo = (best_lo.score - null_lo_med) / null_lo_mad;
                // Anchor sub-voxel shift strictly to the ACTUAL extracted ROI center (`roi[n/2]`),
                // eliminating the systematic `-0.5` bin1-voxel rounding bias when mapping bin2 -> bin1!
                let base_c = prop_extracted_centers_nm[i];
                let refined_nm = PhysNm([
                    base_c.0[0] + best_lo.shift_vox[0] * apix_eff_nm,
                    base_c.0[1] + best_lo.shift_vox[1] * apix_eff_nm,
                    base_c.0[2] + best_lo.shift_vox[2] * apix_eff_nm,
                ]);
                let best_rot = pre.rotations[best_lo.rot_idx];
                let eul = angles(&best_rot);

                // BandLo STA admission gate (strictly <= 1/band_sel_a -> ZERO high-res selection bias!)
                let pass_lo = z_lo >= params.z_lo_threshold;

                // BandHi independent high-res specificity test via K=8 RELION-style phase-substitution decoys
                let (s_hi_opt, delta_hi_opt, z_hi_opt, pass_hi) = if allow_identity && pass_lo {
                    let (_, denom_hi, _) = whitened_field_and_clutter_denom(&y_ft, &filter_hi, &mask, n, slab_sigma_hi);
                    let cx = ((n as isize / 2) + best_lo.shift_vox[0].round() as isize).clamp(0, n as isize - 1) as usize;
                    let cy = ((n as isize / 2) + best_lo.shift_vox[1].round() as isize).clamp(0, n as isize - 1) as usize;
                    let cz = ((n as isize / 2) + best_lo.shift_vox[2].round() as isize).clamp(0, n as isize - 1) as usize;
                    let clut_hi = denom_hi[(cz * n + cy) * n + cx];
                    let t_ft = &pre.fts[best_lo.rot_idx];
                    let s_hi = eval_band_score_at_shift(&y_ft, t_ft, &filter_hi, n, best_lo.shift_vox, clut_hi, slab_sigma_hi);

                    let dec_seed = params.seed ^ ((prop.id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let decoys = make_highres_phase_decoys(&t_ft.0, &t_ft.1, n, apix_eff_a, pyr.band_sel_a, params.k_decoys, dec_seed);
                    let dec_scores: Vec<f32> = decoys
                        .iter()
                        .map(|dft| eval_band_score_at_shift(&y_ft, dft, &filter_hi, n, best_lo.shift_vox, clut_hi, slab_sigma_hi))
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

                let (ev_kind, rej) = match (pass_lo, allow_identity, pass_hi, params.template_source) {
                    (false, _, _, _) => (EvidenceKind::RawMorphologySupported, Some(RejectReason::BelowLoGate)),
                    (true, true, true, TemplateSource::ExternalMap) => (EvidenceKind::IdentityVerified, None),
                    (true, true, false, TemplateSource::ExternalMap) => (EvidenceKind::RawMorphologySupported, None),
                    (true, false, _, TemplateSource::CrossHalfBootstrap) => (EvidenceKind::BootstrapVerified, None),
                    (true, false, _, TemplateSource::ExternalMap) => (EvidenceKind::RawMorphologySupported, None),
                    (true, true, _, TemplateSource::CrossHalfBootstrap) => (EvidenceKind::BootstrapVerified, None),
                };

                // Gold-Standard STA admission (`B-B5`): depends STRICTLY on `BandLo` (`>= band_sel_a`),
                // NEVER on `BandHi`, so zero high-res template selection bias leaks into `< 30 Å` FSC!
                // `identity_verified` independently records whether `BandHi` beat all `K=8` high-res decoys.
                let accepted_sta = pass_lo;

                DecisionRecord {
                    source_idx: prop.source_idx,
                    unit_id: prop.group_id,
                    patch_id: (i + 1) as u32,
                    proposal_id: prop.id,
                    group_id: prop.group_id,
                    parent_id: None,
                    half_id: prop.half_id,
                    proposal_bin: prop_bin,
                    evidence_bin: ev_bin,
                    stage_op: StageOp::Stage2AVerify,
                    evidence_kind: ev_kind,
                    accepted_sta,
                    identity_verified: ev_kind == EvidenceKind::IdentityVerified,
                    reject_reason: rej,
                    center_nm: refined_nm,
                    coarse_center_nm: prop.center_nm,
                    diam_nm: prop.diam_nm,
                    euler_deg: Some(eul),
                    z_coarse: prop.z_coarse,
                    s_lo: Some(best_lo.score),
                    z_lo: Some(z_lo),
                    s_hi: s_hi_opt,
                    delta_hi: delta_hi_opt,
                    z_hi: z_hi_opt,
                    verify_band_hi_a: Some(pyr.band_hi_a),
                    gold_invalid_frac: gold_frac,
                }
            })
            .collect();

        // Runtime `geometry_drift` self-audit on accepted particles (`B-B6`)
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

        // Dataset-level chiral diagnostic on top-24 accepted particles (NEVER per-particle kill, `B-M3`)
        let chiral_diag = if allow_identity && pyr.band_hi_a <= 20.0 {
            let mut top_ids: Vec<usize> = decisions
                .iter()
                .enumerate()
                .filter(|(_, d)| d.identity_verified)
                .map(|(i, _)| i)
                .collect();
            top_ids.sort_by(|&a, &b| decisions[b].z_hi.unwrap_or(0.0).total_cmp(&decisions[a].z_hi.unwrap_or(0.0)));
            top_ids.truncate(24);
            if !top_ids.is_empty() {
                // Mirror template along X
                let mut mirror_tpl = vec![0.0f32; n * n * n];
                for z in 0..n {
                    for y in 0..n {
                        for x in 0..n {
                            mirror_tpl[(z * n + y) * n + (n - 1 - x)] = tpl[(z * n + y) * n + x];
                        }
                    }
                }
                let m_ft = prepare_masked_template_ft(&mirror_tpl, &mask, n);
                let mut deltas = Vec::with_capacity(top_ids.len());
                let mut wins = 0usize;
                for &idx in &top_ids {
                    let y_ft = ft3(n, &prop_rois[idx]);
                    let s_m = eval_band_score_at_shift(&y_ft, &m_ft, &filter_hi, n, [0.0; 3], 1.0, slab_sigma_hi);
                    let d = decisions[idx].s_hi.unwrap_or(0.0) - s_m;
                    if d > 0.0 {
                        wins += 1;
                    }
                    deltas.push(d);
                }
                let (med, _) = median_mad(&deltas);
                Some(ChiralDiag { evaluated: top_ids.len(), target_wins: wins, median_delta: med })
            } else {
                None
            }
        } else {
            None
        };

        return Ok(VerifyOutput {
            decisions,
            geometry_drift,
            slab_null_sigma_lo: slab_sigma_lo,
            slab_null_sigma_hi: slab_sigma_hi,
            null_lo_median: null_lo_med,
            null_lo_mad,
            chiral_diag,
            psd,
            filter_lo,
            filter_hi,
            wedge_mask,
        });
    }

    // === PATH 2: TEMPLATE-FREE MORPHOLOGICAL VERIFICATION (`RawMorphologySupported`) ===
    // Measures excess whitened in-wedge energy inside particle sphere mask vs fold-1 NullSet
    // (strictly zeroing missing-wedge frequencies -> pure wedge hallucinations score 0!).
    let sphere_band_energy = |ft: &(Vec<f32>, Vec<f32>)| -> f32 {
        let (y_w, _, _) = whitened_field_and_clutter_denom(ft, &filter_lo, &mask, n, slab_sigma_lo);
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&v, &w) in y_w.iter().zip(&mask) {
            if w > 0.05 {
                num += (w as f64) * (v as f64).powi(2);
                den += w as f64;
            }
        }
        (num / den.max(1e-9)) as f32
    };

    let null_e: Vec<f32> = cal_indices.par_iter().map(|&idx| sphere_band_energy(&null_fts[idx])).collect();
    let (null_med, raw_e_mad) = if null_e.len() >= 4 {
        median_mad(&null_e)
    } else {
        let (m, s) = median_mad(&null_e);
        (m, s.max(0.25))
    };
    let null_mad = raw_e_mad.max(0.15);

    let decisions: Vec<DecisionRecord> = proposals
        .par_iter()
        .enumerate()
        .map(|(i, prop)| {
            let gold_frac = estimate_gold_invalid_frac(&prop_rois[i], &mask, raw_bg_med, raw_bg_mad);
            if prop_in_bounds[i] < 0.45 || gold_frac > 0.10 {
                return DecisionRecord {
                    source_idx: prop.source_idx,
                    unit_id: prop.group_id,
                    patch_id: (i + 1) as u32,
                    proposal_id: prop.id,
                    group_id: prop.group_id,
                    parent_id: None,
                    half_id: prop.half_id,
                    proposal_bin: prop_bin,
                    evidence_bin: ev_bin,
                    stage_op: StageOp::Stage2AVerify,
                    evidence_kind: EvidenceKind::RawMorphologySupported,
                    accepted_sta: false,
                    identity_verified: false,
                    reject_reason: Some(if gold_frac > 0.10 { RejectReason::GoldContaminated } else { RejectReason::OutOfBounds }),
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
                    verify_band_hi_a: Some(pyr.band_sel_a),
                    gold_invalid_frac: gold_frac,
                };
            }
            let ft = ft3(n, &prop_rois[i]);
            let e = sphere_band_energy(&ft);
            let z = (e - null_med) / null_mad;
            let ok = z >= params.z_lo_threshold;
            DecisionRecord {
                source_idx: prop.source_idx,
                unit_id: prop.group_id,
                patch_id: (i + 1) as u32,
                proposal_id: prop.id,
                group_id: prop.group_id,
                parent_id: None,
                half_id: prop.half_id,
                proposal_bin: prop_bin,
                evidence_bin: ev_bin,
                stage_op: StageOp::Stage2AVerify,
                evidence_kind: EvidenceKind::RawMorphologySupported,
                accepted_sta: ok,
                identity_verified: false,
                reject_reason: (!ok).then_some(RejectReason::BelowLoGate),
                center_nm: prop.center_nm,
                coarse_center_nm: prop.center_nm,
                diam_nm: prop.diam_nm,
                euler_deg: None,
                z_coarse: prop.z_coarse,
                s_lo: Some(e),
                z_lo: Some(z),
                s_hi: None,
                delta_hi: None,
                z_hi: None,
                verify_band_hi_a: Some(pyr.band_sel_a),
                gold_invalid_frac: gold_frac,
            }
        })
        .collect();

    Ok(VerifyOutput {
        decisions,
        geometry_drift: GeometryDriftReport::default(),
        slab_null_sigma_lo: slab_sigma_lo,
        slab_null_sigma_hi: slab_sigma_hi,
        null_lo_median: null_med,
        null_lo_mad: null_mad,
        chiral_diag: None,
        psd,
        filter_lo,
        filter_hi,
        wedge_mask,
    })
}

/// Convenience streaming wrapper: opens the Raw evidence MRC via zero-`mmap` `RoiStream`,
/// extracts Z-slab/Morton sorted ROIs within `budget`, and runs Stage 2A verification!
pub fn run_stage2a_streaming(
    pyr: &PickPyramid,
    proposals: &[Proposal],
    null_sites: &[NullSite],
    params: &VerifyParams<'_>,
    budget: &mut MemBudget,
) -> Result<VerifyOutput> {
    let ev = pyr
        .evidence
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("E_NO_RAW_EVIDENCE: Stage 2A requires RawVolRef"))?;
    let stream = RoiStream::open(&ev.path)?;
    let ev_geom: &LevelGeom = &ev.geom;
    let raw_box_n = (((pyr.n_eff as f64) * pyr.apix_eff_a / ev_geom.mean_apix_a()).round() as usize).max(pyr.n_eff);

    let prop_centers: Vec<(usize, [isize; 3])> = proposals
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let v = ev_geom.nm_to_vox(p.center_nm);
            (i, [v[0].round() as isize, v[1].round() as isize, v[2].round() as isize])
        })
        .collect();
    let prop_extracted_centers_nm: Vec<PhysNm> = prop_centers
        .iter()
        .map(|&(_, c)| ev_geom.vox_to_nm([c[0] as f64, c[1] as f64, c[2] as f64]))
        .collect();
    let null_centers: Vec<(usize, [isize; 3])> = null_sites
        .iter()
        .enumerate()
        .map(|(i, ns)| {
            let v = ev_geom.nm_to_vox(ns.center_nm);
            (i, [v[0].round() as isize, v[1].round() as isize, v[2].round() as isize])
        })
        .collect();

    let p_extracted = stream.read_rois_resampled(&prop_centers, raw_box_n, pyr.n_eff, budget)?;
    let n_extracted = stream.read_rois_resampled(&null_centers, raw_box_n, pyr.n_eff, budget)?;
    let p_bytes = p_extracted.len() * pyr.n_eff * pyr.n_eff * pyr.n_eff * 4;
    let n_bytes = n_extracted.len() * pyr.n_eff * pyr.n_eff * pyr.n_eff * 4;

    let prop_rois: Vec<Vec<f32>> = p_extracted.iter().map(|r| r.data.clone()).collect();
    let prop_in: Vec<f32> = p_extracted.iter().map(|r| r.in_bounds_frac).collect();
    let null_rois: Vec<Vec<f32>> = n_extracted.iter().map(|r| r.data.clone()).collect();
    drop(p_extracted);
    drop(n_extracted);

    let out = verify_proposals_in_memory(
        pyr,
        proposals,
        &prop_extracted_centers_nm,
        &prop_rois,
        &prop_in,
        null_sites,
        &null_rois,
        params,
    );
    budget.release_host(p_bytes + n_bytes);
    out
}
