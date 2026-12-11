//! Multi-Scale Automatic Particle Picking (`bin2` OctaWedge Proposal + Raw/3D-CTF
//! Local Verification, Joint NNLS De-blending, and Bounded `6–14 nm` Small-Particle
//! Supplement) — hardened per 5-stage Tri-Party Final Design (`04_final_design.md`).

pub mod deblend;
pub mod export;
pub mod geom;
pub mod kernel;
pub mod plan;
pub mod propose;
pub mod roi_stream;
pub mod supplement;
pub mod verify;
pub mod weights;

use std::path::Path;
use std::time::Instant;

use anyhow::Result;

use crate::spa::geom::symmetry;
use crate::sta::project::Source;
use crate::tomo::dataset::Dataset;
use deblend::run_stage2b_deblend;
use export::{export_multiscale_outputs, global_physical_nms, ExportArtifacts};
use plan::{resolve_pyramid, DegradeKind, MemBudget, PickPyramid, PlanConfig, SupplementMode};
use propose::{
    generate_stratified_null_sites, resample_template_physical, run_stage1_streaming_blobs,
    run_stage1_streaming_template, Proposal, TemplateSpec,
};
use roi_stream::RoiStream;
use supplement::{run_stage2c_small_supplement, SupplementConfig, SupplementReport};
use verify::{verify_proposals_in_memory, DecisionRecord, EvidenceKind, StageOp, TemplateSource, VerifyParams};

#[derive(Clone, Debug)]
pub struct RunConfig {
    pub plan: PlanConfig,
    pub symmetry: String,
    pub dark: bool,
    pub min_z_coarse: f32,
    pub z_lo_threshold: f32,
    pub z_hi_threshold: f32,
    pub k_decoys: usize,
    /// When true, forces Mode B blob proposer in Stage 1 even if an external template is provided.
    pub force_blob_stage1: bool,
    /// Cap on cross-fitted null sites per tomogram (scaled down automatically on tiny volumes).
    pub max_null_sites: usize,
    pub seed: u64,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            plan: PlanConfig::default(),
            symmetry: "C1".into(),
            dark: true,
            min_z_coarse: 3.5,
            z_lo_threshold: 3.0,
            z_hi_threshold: 2.2,
            k_decoys: 8,
            force_blob_stage1: false,
            max_null_sites: 256,
            seed: 0x5EED_2A01,
        }
    }
}

/// Resolves plans only (`tmv pick plan` / MCP `pick.plan` — pure read-only, zero disk writes!).
pub fn build_plans(
    sources: &[Source],
    datasets: &[Option<Dataset>],
    cfg: &PlanConfig,
) -> Result<Vec<PickPyramid>> {
    sources
        .iter()
        .enumerate()
        .map(|(i, s)| resolve_pyramid(i, s, datasets.get(i).and_then(|d| d.as_ref()), cfg))
        .collect()
}

/// Full end-to-end multi-scale particle picking orchestrator across one or more tomograms:
/// Stage 1 (streaming coarse proposal + explicit RAM drop) -> Stage 2A (raw dual-band verify
/// + K=8 high-res phase decoys) -> Stage 2B (per-proposal centered joint NNLS de-blending) ->
/// Stage 2C (optional bounded `6–14 nm` small-particle supplement) -> global physical NMS ->
/// zero-ABI-break `TMVSEED1` + `decisions.ndjson` + `particles.csv` + `picks.report.json`.
pub fn run_multiscale_picking(
    sources: &[Source],
    datasets: &[Option<Dataset>],
    template_opt: Option<&TemplateSpec>,
    out_dir: &Path,
    cfg: &RunConfig,
) -> Result<ExportArtifacts> {
    let pyramids = build_plans(sources, datasets, &cfg.plan)?;
    let mut budget = MemBudget::new(cfg.plan.host_ram_gb, cfg.plan.vram_gb);
    let sym_ops = symmetry(&cfg.symmetry).unwrap_or_default();

    let t_s1 = Instant::now();
    let mut all_proposals: Vec<Vec<Proposal>> = Vec::with_capacity(pyramids.len());
    let mut all_nulls = Vec::with_capacity(pyramids.len());
    let diams_stage1 = [cfg.plan.target_diam_nm.max(14.0)];

    for pyr in &pyramids {
        let (props, _wgeom) = if let (Some(tpl), false) = (template_opt, cfg.force_blob_stage1) {
            run_stage1_streaming_template(
                pyr,
                tpl,
                cfg.plan.target_diam_nm,
                &cfg.symmetry,
                cfg.dark,
                cfg.min_z_coarse,
                &[],
                pyramids.len(),
                &mut budget,
            )?
        } else {
            run_stage1_streaming_blobs(
                pyr,
                &diams_stage1,
                cfg.dark,
                cfg.min_z_coarse,
                pyramids.len(),
                &mut budget,
            )?
        };
        let vol_nm3 = pyr.proposal.geom.volume_um3() * 1e9;
        let sphere_nm3 = std::f64::consts::PI * cfg.plan.target_diam_nm.powi(3) / 6.0;
        let geom_null_cap = ((0.30 * vol_nm3 / sphere_nm3.max(1.0)).floor() as usize).clamp(16, cfg.max_null_sites.max(16));
        let target_null = (props.len() / 4).clamp(64.min(geom_null_cap), geom_null_cap);
        let (nulls, _under) = generate_stratified_null_sites(
            pyr.source_idx,
            &pyr.proposal.geom,
            &props,
            cfg.plan.target_diam_nm,
            target_null,
            &pyr.input_path,
        );
        all_proposals.push(props);
        all_nulls.push(nulls);
    }
    let stage1_ms = t_s1.elapsed().as_millis();

    let t_s2 = Instant::now();
    let mut all_decisions: Vec<DecisionRecord> = Vec::new();
    let mut all_drifts = Vec::with_capacity(pyramids.len());
    let mut all_chirals = Vec::with_capacity(pyramids.len());
    let mut all_supps = Vec::with_capacity(pyramids.len());

    for (sidx, pyr) in pyramids.iter().enumerate() {
        let props = &all_proposals[sidx];
        let nulls = &all_nulls[sidx];

        if pyr.degrade == DegradeKind::ProposalOnlyNoRaw || pyr.evidence.is_none() {
            // Proposal-only fallback: emit coordinates cleanly but NEVER claim raw evidence!
            for (i, p) in props.iter().enumerate() {
                all_decisions.push(DecisionRecord {
                    source_idx: sidx,
                    unit_id: p.group_id,
                    patch_id: (all_decisions.len() + i + 1) as u32,
                    proposal_id: p.id,
                    group_id: p.group_id,
                    parent_id: None,
                    half_id: p.half_id,
                    proposal_bin: pyr.proposal.bin,
                    evidence_bin: None,
                    stage_op: StageOp::Stage1Fallback,
                    evidence_kind: EvidenceKind::ProposalOnlyFallback,
                    accepted_sta: true,
                    identity_verified: false,
                    reject_reason: None,
                    center_nm: p.center_nm,
                    coarse_center_nm: p.center_nm,
                    diam_nm: p.diam_nm,
                    euler_deg: None,
                    z_coarse: p.z_coarse,
                    s_lo: None,
                    z_lo: None,
                    s_hi: None,
                    delta_hi: None,
                    z_hi: None,
                    verify_band_hi_a: None,
                    gold_invalid_frac: 0.0,
                });
            }
            all_drifts.push(Default::default());
            all_chirals.push(None);
            all_supps.push(SupplementReport::default());
            continue;
        }

        let ev = pyr.evidence.as_ref().unwrap();
        let stream = RoiStream::open(&ev.path)?;
        let raw_box_n = (((pyr.n_eff as f64) * pyr.apix_eff_a / ev.geom.mean_apix_a()).round() as usize).max(pyr.n_eff);

        let prop_centers: Vec<(usize, [isize; 3])> = props
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let v = ev.geom.nm_to_vox(p.center_nm);
                (i, [v[0].round() as isize, v[1].round() as isize, v[2].round() as isize])
            })
            .collect();
        let prop_extracted_centers_nm: Vec<geom::PhysNm> = prop_centers
            .iter()
            .map(|&(_, c)| ev.geom.vox_to_nm([c[0] as f64, c[1] as f64, c[2] as f64]))
            .collect();
        let null_centers: Vec<(usize, [isize; 3])> = nulls
            .iter()
            .enumerate()
            .map(|(i, ns)| {
                let v = ev.geom.nm_to_vox(ns.center_nm);
                (i, [v[0].round() as isize, v[1].round() as isize, v[2].round() as isize])
            })
            .collect();

        let p_ex = stream.read_rois_resampled(&prop_centers, raw_box_n, pyr.n_eff, &mut budget)?;
        let n_ex = stream.read_rois_resampled(&null_centers, raw_box_n, pyr.n_eff, &mut budget)?;
        let roi_bytes = (p_ex.len() + n_ex.len()) * pyr.n_eff * pyr.n_eff * pyr.n_eff * 4;

        let prop_rois: Vec<Vec<f32>> = p_ex.iter().map(|r| r.data.clone()).collect();
        let prop_in: Vec<f32> = p_ex.iter().map(|r| r.in_bounds_frac).collect();
        let null_rois: Vec<Vec<f32>> = n_ex.iter().map(|r| r.data.clone()).collect();
        drop(p_ex);
        drop(n_ex);

        let tpl_resized = template_opt
            .map(|spec| resample_template_physical(spec, pyr.n_eff, pyr.apix_eff_a, cfg.dark));

        let vparams = VerifyParams {
            template_cube: tpl_resized.as_deref(),
            template_source: TemplateSource::ExternalMap,
            symmetry_ops: &sym_ops,
            z_lo_threshold: cfg.z_lo_threshold,
            z_hi_threshold: cfg.z_hi_threshold,
            k_decoys: cfg.k_decoys,
            seed: cfg.seed ^ (sidx as u64),
        };
        let mut vout = verify_proposals_in_memory(
            pyr,
            props,
            &prop_extracted_centers_nm,
            &prop_rois,
            &prop_in,
            nulls,
            &null_rois,
            &vparams,
        )?;

        // Stage 2B: Per-proposal local joint NNLS de-blending
        let mut deblended = Vec::new();
        if cfg.plan.deblend {
            if let Some(ref tpl) = tpl_resized {
                deblended = run_stage2b_deblend(
                    props,
                    &mut vout.decisions,
                    &prop_rois,
                    &null_rois,
                    tpl,
                    &vout.filter_lo,
                    pyr.n_eff,
                    pyr.apix_eff_a * 0.1,
                );
            }
        }

        drop(prop_rois);
        drop(null_rois);
        budget.release_host(roi_bytes);

        let mut src_decisions = vout.decisions;
        src_decisions.extend(deblended);

        // Stage 2C: Optional bounded `6–14 nm` small-particle supplement
        let supp_rep = match &cfg.plan.supplement {
            SupplementMode::Off => SupplementReport::default(),
            SupplementMode::Roi | SupplementMode::RangeNm(_, _) => {
                let (diams, budget_frac) = match cfg.plan.supplement {
                    SupplementMode::RangeNm(lo, hi) => {
                        let mut d = vec![lo, 0.5 * (lo + hi), hi];
                        d.dedup_by(|a, b| (*a - *b).abs() < 0.5);
                        (d, 0.15)
                    }
                    _ => (vec![6.0, 8.0, 10.5, 14.0], 0.12),
                };
                // Stream evidence volume only if it fits within MemBudget
                let ev_bytes = ev.geom.dims[0] * ev.geom.dims[1] * ev.geom.dims[2] * 4;
                if ev_bytes <= budget.remaining_host() {
                    let (ev_vol, _) = stream.stream_box_bin(1, &mut budget)?;
                    let scfg = SupplementConfig {
                        diameters_nm: diams,
                        roi_budget_frac: budget_frac,
                        min_z: 4.5,
                        dark: cfg.dark,
                        membrane_shell_max_nm: 22.0,
                    };
                    let start_pid = (all_decisions.len() + src_decisions.len() + 1) as u32;
                    let (small_hits, rep) = run_stage2c_small_supplement(
                        sidx,
                        &ev_vol,
                        &ev.geom,
                        None,
                        &src_decisions,
                        None,
                        &scfg,
                        pyr.proposal.bin,
                        start_pid,
                    );
                    drop(ev_vol);
                    budget.release_host(ev_bytes);
                    src_decisions.extend(small_hits);
                    rep
                } else {
                    SupplementReport::default()
                }
            }
        };

        all_drifts.push(vout.geometry_drift);
        all_chirals.push(vout.chiral_diag);
        all_supps.push(supp_rep);
        all_decisions.extend(src_decisions);
    }
    let stage2_ms = t_s2.elapsed().as_millis();

    // Global physical NMS + atomic export
    global_physical_nms(&mut all_decisions);
    export_multiscale_outputs(
        out_dir,
        &pyramids,
        &all_decisions,
        &all_drifts,
        &all_chirals,
        &all_supps,
        budget.peak_host_bytes,
        stage1_ms,
        stage2_ms,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spa::fourier::{ft3, ift3};
    use crate::sta::seeds::{SeedFile, SEED_FLAG_HALF_LOCKED};
    use crate::tomo::dataset::{Dataset, Optics, Tomogram, VERSION};
    use crate::tomo::output::write_mrc;

    #[test]
    fn end_to_end_phantom_verifies_true_particles_rejects_wedge_hallucinations_and_exports_deterministic_seeds() {
        let dir = tempfile::tempdir().unwrap();
        // Synthetic bin1 raw (`64×64×48`, 5.0 Å/px) + bin2 OctaWedge (`32×32×24`, 10.0 Å/px)
        // Plant 4 real structured asymmetric 16 nm particles + 2 pure missing-wedge hallucinations
        // (present in bin2 OctaWedge ONLY, zero true measured-wedge signal in bin1 raw!) + 1 gold bead.
        // Synthetic bin1 raw volume (`96×96×64` @ 5 Å/px = 0.5 nm/px) and bin2 OctaWedge (`48×48×32` @ 10 Å/px)
        let d1 = [96usize, 96, 64];
        let d2 = [48usize, 48, 32];
        let mut raw = vec![0.0f32; d1[0] * d1[1] * d1[2]];
        let mut rng = 0x1122_3344_5566_7788u64;
        for v in &mut raw {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let u = (rng.wrapping_mul(0x2545_F491_4F6C_DD1Du64) >> 11) as f64 / ((1u64 << 53) as f64) - 0.5;
            *v = (u * 2.0) as f32; // realistic cryo-ET noise (SD ~ 0.58)
        }

        // Structured asymmetric 14 nm particle (`32 vox` box @ 5 Å/px -> 14 nm = 28 vox, sigma ~ 5.5 vox)
        let tpl_n = 32usize;
        let mut tpl = vec![0.0f32; tpl_n * tpl_n * tpl_n];
        let tc = tpl_n as f64 * 0.5;
        for z in 0..tpl_n {
            for y in 0..tpl_n {
                for x in 0..tpl_n {
                    let dx = x as f64 - tc;
                    let dy = y as f64 - tc;
                    let dz = z as f64 - tc;
                    let r2 = dx * dx + dy * dy + dz * dz;
                    // Asymmetric low- + high-frequency (`18-22 Å`) internal features so BOTH `BandLo`
                    // and RELION-style `BandHi` (`26-14 Å`) phase-substitution decoys discriminate cleanly!
                    let env = (-r2 / (2.0 * 5.2 * 5.2)).exp();
                    let detail = 1.0
                        + 0.55 * (dx * 0.65).sin() * (dy * 0.55).cos()
                        + 0.75 * (dx * 1.55).sin() * (dy * 1.45).cos()
                        + 0.65 * (dz * 1.60).cos();
                    tpl[(z * tpl_n + y) * tpl_n + x] = -(env * detail) as f32 * 2.4;
                }
            }
        }

        // Plant 3 true particles well separated in raw bin1
        let true_c1 = [[24usize, 24, 32], [72, 24, 32], [24, 72, 32]];
        for &[cx, cy, cz] in &true_c1 {
            for dz in 0..tpl_n {
                let gz = cz as isize + dz as isize - (tpl_n / 2) as isize;
                if gz < 0 || gz >= d1[2] as isize {
                    continue;
                }
                for dy in 0..tpl_n {
                    let gy = cy as isize + dy as isize - (tpl_n / 2) as isize;
                    if gy < 0 || gy >= d1[1] as isize {
                        continue;
                    }
                    for dx in 0..tpl_n {
                        let gx = cx as isize + dx as isize - (tpl_n / 2) as isize;
                        if gx < 0 || gx >= d1[0] as isize {
                            continue;
                        }
                        raw[(gz as usize * d1[1] + gy as usize) * d1[0] + gx as usize] +=
                            tpl[(dz * tpl_n + dy) * tpl_n + dx];
                    }
                }
            }
        }

        // Build bin2 OctaWedge volume and inject a FAKE hallucination ONLY in bin2 at `(36, 36, 16)`
        // (bin1 `(72, 72, 32)`) where raw bin1 is pure background noise!
        let mut ow_b2 = vec![0.0f32; d2[0] * d2[1] * d2[2]];
        for z in 0..d2[2] {
            for y in 0..d2[1] {
                for x in 0..d2[0] {
                    let mut acc = 0.0f32;
                    for dz in 0..2 {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                acc += raw[((2 * z + dz) * d1[1] + (2 * y + dy)) * d1[0] + (2 * x + dx)] * 0.125;
                            }
                        }
                    }
                    ow_b2[(z * d2[1] + y) * d2[0] + x] = acc;
                }
            }
        }
        // Inject strong dark hallucination blob into `ow_b2` ONLY at bin2 `(36, 36, 16)` -> bin1 `(72, 72, 32)`!
        let hall_b2 = [36.0f64, 36.0, 16.0];
        for z in 0..d2[2] {
            for y in 0..d2[1] {
                for x in 0..d2[0] {
                    let d2_sq = (x as f64 - hall_b2[0]).powi(2)
                        + (y as f64 - hall_b2[1]).powi(2)
                        + (z as f64 - hall_b2[2]).powi(2);
                    ow_b2[(z * d2[1] + y) * d2[0] + x] -= 3.5 * ((-d2_sq / (2.0 * 2.8 * 2.8)).exp() as f32);
                }
            }
        }

        let raw_p = dir.path().join("ts_b1.mrc").to_string_lossy().into_owned();
        let ow_p = dir.path().join("ts_b2_wedge.mrc").to_string_lossy().into_owned();
        write_mrc(&raw_p, &raw, d1, 5.0, false).unwrap();
        write_mrc(&ow_p, &ow_b2, d2, 10.0, false).unwrap();

        let ds = Dataset {
            version: VERSION,
            stack: dir.path().join("ts.mrcs").to_string_lossy().into_owned(),
            even: None,
            odd: None,
            angles: vec![-60.0, 0.0, 60.0],
            pre_exposure: vec![],
            axis_hint: None,
            optics: Optics { pixel_a: Some(5.0), kv: 300.0, ..Default::default() },
            alignment: None,
            ctf: None,
            tomograms: vec![
                Tomogram {
                    path: raw_p.clone(),
                    kind: "full".into(),
                    bin: 1,
                    thickness: 64,
                    method: "wbp".into(),
                    phase_flipped: true,
                    halves: None,
                    look: None,
                    z_offset: None,
                    sloped: None,
                    trust: None,
                    raw: None,
                },
                Tomogram {
                    path: ow_p.clone(),
                    kind: "wedge".into(),
                    bin: 2,
                    thickness: 32,
                    method: "octawedge".into(),
                    phase_flipped: false,
                    halves: None,
                    look: None,
                    z_offset: None,
                    sloped: None,
                    trust: None,
                    raw: Some(raw_p.clone()),
                },
            ],
            checks: vec![],
            picks: Default::default(),
            verdict: None,
            take: None,
            aligned: None,
            made: Default::default(),
            made_steps: Default::default(),
            fine_aligned: None,
            doses: vec![],
            prior_doses: vec![],
            dual_partner: None,
            dual_registration: None,
        };
        let src = Source { path: ow_p.clone(), tilts: [-60.0, 60.0], look: None, series: None };
        let cfg = RunConfig {
            plan: PlanConfig {
                target_diam_nm: 14.0,
                band_lo_a: 60.0,
                band_sel_a: 26.0,
                band_hi_a: 14.0,
                ctf_flipped: plan::CtfFlippedMode::True,
                deblend: false,
                ..Default::default()
            },
            min_z_coarse: 2.5,
            z_lo_threshold: 2.2,
            z_hi_threshold: 1.5,
            k_decoys: 8,
            force_blob_stage1: true,
            max_null_sites: 16,
            ..Default::default()
        };

        let tpl_spec = TemplateSpec {
            v: tpl,
            n: [tpl_n; 3],
            voxel_a: Some(5.0),
            is_dark: Some(true),
        };
        let out1 = dir.path().join("run1");
        let out2 = dir.path().join("run2");
        let art1 = run_multiscale_picking(&[src.clone()], &[Some(ds.clone())], Some(&tpl_spec), &out1, &cfg).unwrap();
        let art2 = run_multiscale_picking(&[src], &[Some(ds)], Some(&tpl_spec), &out2, &cfg).unwrap();

        // 1. Determinism: identical SHA-256 across runs!
        assert_eq!(art1.report.seeds_sha256, art2.report.seeds_sha256);

        // 2. Verify exported TMVSEED1 reads cleanly with exact Å world coordinates & locked half flags
        let sf = SeedFile::read(&art1.seeds_path).unwrap();
        assert!(!sf.seeds.is_empty(), "must accept planted true particles; report={:?}", art1.report);
        for s in &sf.seeds {
            assert_ne!(s.flags & SEED_FLAG_HALF_LOCKED, 0, "half must be pre-locked in SeedRecord::flags");
        }

        // 3. All 3 true particles recovered & OctaWedge-only hallucination at `(72, 72, 32)` (`360, 360, 160 Å`) REJECTED!
        let hall_a = [72.5f64 * 5.0, 72.5 * 5.0, 32.5 * 5.0];
        let hall_accepted = sf.seeds.iter().any(|s| {
            let d = ((s.pos_world_a[0] as f64 - hall_a[0]).powi(2)
                + (s.pos_world_a[1] as f64 - hall_a[1]).powi(2)
                + (s.pos_world_a[2] as f64 - hall_a[2]).powi(2))
            .sqrt();
            d < 40.0
        });
        assert!(!hall_accepted, "OctaWedge-only hallucination MUST be rejected on Raw bin1! seeds={:?}", sf.seeds);

        let mut true_hits = 0usize;
        for &[cx, cy, cz] in &true_c1 {
            let gt_a = [(cx as f64 + 0.5) * 5.0, (cy as f64 + 0.5) * 5.0, (cz as f64 + 0.5) * 5.0];
            if sf.seeds.iter().any(|s| {
                let d = ((s.pos_world_a[0] as f64 - gt_a[0]).powi(2)
                    + (s.pos_world_a[1] as f64 - gt_a[1]).powi(2)
                    + (s.pos_world_a[2] as f64 - gt_a[2]).powi(2))
                .sqrt();
                d < 25.0
            }) {
                true_hits += 1;
            }
        }
        assert_eq!(true_hits, 3, "all 3 planted true particles must pass Stage 2A; got {true_hits}, seeds={:?}", sf.seeds);
        assert!(!art1.report.sources[0].geometry_drift.failed);

        // Touch ft3/ift3 unused import suppression sanity check
        let (re, im) = ft3(8, &vec![0.0f32; 512]);
        let _ = ift3(8, &re, &im);
    }
}
