//! Zero-ABI-break export of multi-scale picking outputs (`04_final_design.md` §4.2):
//! - Canonical 40-byte `TMVSEED1` (`sta::seeds::SeedFile`) with `pos_world_a` converted
//!   strictly from `PhysNm -> Å` at the export boundary (`C-M5`) and `SEED_FLAG_HALF_LOCKED` /
//!   `SEED_FLAG_HALF_B` carried in `SeedRecord::flags` (`B-B5`, `C-B2`).
//! - Sidecar `decisions.ndjson` (every accepted & rejected record) hash-bound via `producer`.
//! - `particles.csv` (accepted STA-eligible particles with explicit `half` column).
//! - `picks.report.json` (structured funnel, `GeometryDriftReport`, `ChiralDiag`, `SupplementReport`).

use std::path::{Path, PathBuf};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::geom::GeometryDriftReport;
use super::plan::{DegradeKind, PickPyramid};
use super::supplement::SupplementReport;
use super::verify::{ChiralDiag, DecisionRecord, EvidenceKind, RejectReason, StageOp};
use crate::artifacts::atomic_write_bytes;
use crate::sta::seeds::{
    AxisOrder, Handedness, SeedFile, SeedHeader, SeedRecord, SeedSource, VoxelConvention,
    DEFAULT_POLAR_CONE_DEG, FLAG_USER_DERIVED, SEED_FLAG_HALF_B, SEED_FLAG_HALF_LOCKED, VERSION,
};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceStageFunnel {
    pub source_idx: usize,
    pub input_path: String,
    pub proposal_path: String,
    pub evidence_path: Option<String>,
    pub degrade: String,
    pub proposal_bin: usize,
    pub evidence_bin: Option<usize>,
    pub band_lo_a: f64,
    pub band_sel_a: f64,
    pub band_hi_a: f64,
    pub band_limited_by_ctf: bool,
    pub n_eff: usize,
    pub apix_eff_a: f64,
    pub stage1_proposals: usize,
    pub stage2a_accepted_sta: usize,
    pub stage2a_identity_verified: usize,
    pub stage2a_rejected_lo: usize,
    pub stage2a_rejected_hi_decoy: usize,
    pub stage2a_rejected_gold: usize,
    pub stage2a_rejected_oob: usize,
    pub stage2b_deblended_added: usize,
    pub stage2c_small_added: usize,
    pub emitted_final: usize,
    pub geometry_drift: GeometryDriftReport,
    pub chiral_diag: Option<ChiralDiag>,
    pub supplement: SupplementReport,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MultiscaleReport {
    pub schema: String,
    pub seeds_path: Option<String>,
    pub seeds_sha256: Option<String>,
    pub decisions_path: String,
    pub decisions_sha256: String,
    pub particles_csv_path: String,
    pub sta_eligible_all: bool,
    pub verify_band_hi_a_min: Option<f64>,
    pub sta_init_lowpass_a_floor: f64,
    pub peak_host_mib: f64,
    pub stage1_ms: u128,
    pub stage2_ms: u128,
    pub total_emitted: usize,
    pub sources: Vec<SourceStageFunnel>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct ExportArtifacts {
    pub seeds_path: PathBuf,
    pub decisions_path: PathBuf,
    pub particles_csv_path: PathBuf,
    pub report_path: PathBuf,
    pub report: MultiscaleReport,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let d = Sha256::digest(bytes);
    let mut s = String::with_capacity(64);
    for b in d {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Applies deterministic physical-coordinate global hard-shell NMS across all accepted decisions
/// (`d_min = 0.72 * min(D_a, D_b)`) with tie-breaking by `(source_idx, z, y, x, patch_id)`.
pub fn global_physical_nms(decisions: &mut [DecisionRecord]) {
    let mut accepted_indices: Vec<usize> = decisions
        .iter()
        .enumerate()
        .filter(|(_, d)| d.accepted_sta)
        .map(|(i, _)| i)
        .collect();
    // Sort best score first (quantize score to 1e-3 for cross-backend stability, `B-M6`)
    accepted_indices.sort_by(|&a, &b| {
        let sa = (decisions[a].z_hi.or(decisions[a].z_lo).unwrap_or(decisions[a].z_coarse) * 1000.0).round() as i64;
        let sb = (decisions[b].z_hi.or(decisions[b].z_lo).unwrap_or(decisions[b].z_coarse) * 1000.0).round() as i64;
        sb.cmp(&sa)
            .then_with(|| decisions[a].source_idx.cmp(&decisions[b].source_idx))
            .then_with(|| decisions[a].center_nm.0[2].total_cmp(&decisions[b].center_nm.0[2]))
            .then_with(|| decisions[a].center_nm.0[1].total_cmp(&decisions[b].center_nm.0[1]))
            .then_with(|| decisions[a].center_nm.0[0].total_cmp(&decisions[b].center_nm.0[0]))
            .then_with(|| decisions[a].patch_id.cmp(&decisions[b].patch_id))
    });

    let mut kept: Vec<usize> = Vec::with_capacity(accepted_indices.len());
    for idx in accepted_indices {
        let p = decisions[idx].center_nm;
        let d_i = decisions[idx].diam_nm;
        let src_i = decisions[idx].source_idx;
        let clash = kept.iter().any(|&k| {
            decisions[k].source_idx == src_i
                && decisions[k].center_nm.dist_nm(p) < 0.72 * d_i.min(decisions[k].diam_nm)
        });
        if clash {
            decisions[idx].accepted_sta = false;
            decisions[idx].reject_reason = Some(RejectReason::DuplicateShoulder);
        } else {
            kept.push(idx);
        }
    }
}

/// Atomically exports `decisions.ndjson`, `particles.csv`, canonical 40-byte `TMVSEED1`
/// (`seeds.tmvseed`), and `picks.report.json`.
pub fn export_multiscale_outputs(
    out_dir: &Path,
    pyramids: &[PickPyramid],
    decisions: &[DecisionRecord],
    drifts: &[GeometryDriftReport],
    chirals: &[Option<ChiralDiag>],
    supps: &[SupplementReport],
    peak_host_bytes: usize,
    stage1_ms: u128,
    stage2_ms: u128,
) -> Result<ExportArtifacts> {
    std::fs::create_dir_all(out_dir)?;

    // 1. Write `decisions.ndjson` (both accepted and rejected candidates)
    let mut ndjson = String::new();
    for d in decisions {
        ndjson.push_str(&serde_json::to_string(d)?);
        ndjson.push('\n');
    }
    let decisions_path = out_dir.join("decisions.ndjson");
    atomic_write_bytes(&decisions_path, ndjson.as_bytes())?;
    let decisions_sha256 = sha256_hex(ndjson.as_bytes());

    // 2. Write `particles.csv` (accepted particles with explicit `half` & provenance columns)
    let mut csv = String::from(
        "tomogram,x_a,y_a,z_a,rot,tilt,psi,diam_nm,half,group_id,stage_op,evidence_kind,z_coarse,z_lo,z_hi\n",
    );
    let mut seed_records: Vec<SeedRecord> = Vec::new();
    let mut min_hi_a: Option<f64> = None;

    for d in decisions {
        if !d.accepted_sta {
            continue;
        }
        let world_a = d.center_nm.to_angstrom();
        let eul = d.euler_deg.unwrap_or([0.0, 0.0, 0.0]);
        let tpath = pyramids
            .get(d.source_idx)
            .and_then(|p| p.evidence.as_ref().map(|e| e.path.as_str()).or(Some(p.proposal.path.as_str())))
            .unwrap_or("");
        csv.push_str(&format!(
            "{},{:.3},{:.3},{:.3},{:.2},{:.2},{:.2},{:.2},{},{},{:?},{:?},{:.4},{:.4},{:.4}\n",
            tpath,
            world_a[0],
            world_a[1],
            world_a[2],
            eul[0],
            eul[1],
            eul[2],
            d.diam_nm,
            d.half_id + 1,
            d.group_id,
            d.stage_op,
            d.evidence_kind,
            d.z_coarse,
            d.z_lo.unwrap_or(0.0),
            d.z_hi.unwrap_or(0.0),
        ));
        if let Some(hi) = d.verify_band_hi_a {
            min_hi_a = Some(min_hi_a.map_or(hi, |cur| cur.min(hi)));
        }
        // Encode pre-locked gold-standard half inside existing 40-byte `SeedRecord::flags` (zero ABI break!)
        let mut sflags = SEED_FLAG_HALF_LOCKED;
        if (d.half_id & 1) == 1 {
            sflags |= SEED_FLAG_HALF_B;
        }
        let q_score = ((d.z_hi.or(d.z_lo).unwrap_or(d.z_coarse).clamp(0.0, 20.0) / 20.0) * 10000.0).round() as u16;
        seed_records.push(SeedRecord {
            source_idx: d.source_idx as u32,
            unit_id: d.unit_id,
            patch_id: d.patch_id,
            pos_world_a: d.center_nm.to_angstrom_f32(),
            normal: [0.0, 0.0, 1.0],
            sign: 1,
            flags: sflags,
            score_q: q_score,
        });
    }
    let particles_csv_path = out_dir.join("particles.csv");
    atomic_write_bytes(&particles_csv_path, csv.as_bytes())?;

    // 3. Write canonical 40-byte `TMVSEED1` bound to `decisions.ndjson` digest via `producer`
    let sources: Vec<SeedSource> = pyramids
        .iter()
        .map(|p| {
            let lvl = p.evidence.as_ref().unwrap_or(&p.proposal);
            SeedSource {
                path: lvl.path.clone(),
                sha256: String::new(),
                dims: [lvl.geom.dims[0] as u32, lvl.geom.dims[1] as u32, lvl.geom.dims[2] as u32],
                voxel_size_a: [
                    (lvl.geom.apix_nm[0] * 10.0) as f32,
                    (lvl.geom.apix_nm[1] * 10.0) as f32,
                    (lvl.geom.apix_nm[2] * 10.0) as f32,
                ],
                origin_a: [
                    (lvl.geom.origin_nm[0] * 10.0) as f32,
                    (lvl.geom.origin_nm[1] * 10.0) as f32,
                    (lvl.geom.origin_nm[2] * 10.0) as f32,
                ],
            }
        })
        .collect();
    let mean_diam_a = if decisions.is_empty() {
        280.0
    } else {
        (decisions.iter().map(|d| d.diam_nm).sum::<f64>() / decisions.len() as f64 * 10.0) as f32
    };
    let mut sel_hash = Sha256::new();
    sel_hash.update(decisions_sha256.as_bytes());
    let sel_digest: [u8; 32] = sel_hash.finalize().into();

    // Unoriented globular particles intentionally clear `FLAG_ORIENTED` & `FLAG_POLAR_CONE_LOCKED` (`C-m1`)
    let seed_file = SeedFile {
        header: SeedHeader {
            version: VERSION,
            axis_order: AxisOrder::Xyz,
            handedness: Handedness::RightHanded,
            voxel_convention: VoxelConvention::CornerHalf,
            flags: FLAG_USER_DERIVED,
            polar_cone_deg: DEFAULT_POLAR_CONE_DEG,
            size_a: mean_diam_a,
            selection_digest: sel_digest,
            producer: serde_json::json!({
                "kind": "multiscale",
                "decisionsFile": "decisions.ndjson",
                "decisionsSha256": decisions_sha256,
            }),
        },
        sources,
        seeds: seed_records,
    };
    let seeds_path = out_dir.join("seeds.tmvseed");
    let seed_bytes = seed_file.encode()?;
    atomic_write_bytes(&seeds_path, &seed_bytes)?;
    let seeds_sha256 = sha256_hex(&seed_bytes);

    // 4. Build per-source funnel & `picks.report.json`
    let mut src_funnels = Vec::with_capacity(pyramids.len());
    let mut global_warnings = Vec::new();
    for (sidx, pyr) in pyramids.iter().enumerate() {
        let mut f = SourceStageFunnel {
            source_idx: sidx,
            input_path: pyr.input_path.clone(),
            proposal_path: pyr.proposal.path.clone(),
            evidence_path: pyr.evidence.as_ref().map(|e| e.path.clone()),
            degrade: format!("{:?}", pyr.degrade),
            proposal_bin: pyr.proposal.bin,
            evidence_bin: pyr.evidence.as_ref().map(|e| e.bin),
            band_lo_a: pyr.band_lo_a,
            band_sel_a: pyr.band_sel_a,
            band_hi_a: pyr.band_hi_a,
            band_limited_by_ctf: pyr.band_limited_by_ctf,
            n_eff: pyr.n_eff,
            apix_eff_a: pyr.apix_eff_a,
            geometry_drift: drifts.get(sidx).cloned().unwrap_or_default(),
            chiral_diag: chirals.get(sidx).cloned().flatten(),
            supplement: supps.get(sidx).cloned().unwrap_or_default(),
            warnings: pyr.warnings.clone(),
            ..Default::default()
        };
        if f.geometry_drift.failed {
            let msg = format!("E_GEOMETRY_DRIFT: source {sidx} failed half-voxel residual drift audit");
            f.warnings.push(msg.clone());
            global_warnings.push(msg);
        }
        for d in decisions.iter().filter(|d| d.source_idx == sidx) {
            match d.stage_op {
                StageOp::Stage2AVerify | StageOp::Stage1Fallback => {
                    f.stage1_proposals += 1;
                    if d.accepted_sta {
                        f.stage2a_accepted_sta += 1;
                    }
                    if d.identity_verified || d.evidence_kind == EvidenceKind::IdentityVerified {
                        f.stage2a_identity_verified += 1;
                    }
                    match d.reject_reason {
                        Some(RejectReason::BelowLoGate) => f.stage2a_rejected_lo += 1,
                        Some(RejectReason::BelowHiDecoy) => f.stage2a_rejected_hi_decoy += 1,
                        Some(RejectReason::GoldContaminated) => f.stage2a_rejected_gold += 1,
                        Some(RejectReason::OutOfBounds) => f.stage2a_rejected_oob += 1,
                        _ => {}
                    }
                }
                StageOp::Stage2BDeblend => {
                    if d.accepted_sta {
                        f.stage2b_deblended_added += 1;
                    }
                }
                StageOp::Stage2CSupplement => {
                    if d.accepted_sta {
                        f.stage2c_small_added += 1;
                    }
                }
            }
            if d.accepted_sta {
                f.emitted_final += 1;
            }
        }
        if pyr.degrade == DegradeKind::ProposalOnlyNoRaw {
            global_warnings.push(format!("W_STA_BLOCKED_NO_RAW: source {sidx} has no raw companion"));
        }
        src_funnels.push(f);
    }

    let sta_eligible_all = pyramids.iter().all(|p| p.sta_eligible);
    let sta_init_lowpass_a_floor = min_hi_a.map_or(40.0, |h| (2.0 * h).max(40.0));
    let total_emitted = decisions.iter().filter(|d| d.accepted_sta).count();

    let report = MultiscaleReport {
        schema: "tmv-multiscale-pick-v1".into(),
        seeds_path: Some(seeds_path.to_string_lossy().into_owned()),
        seeds_sha256: Some(seeds_sha256),
        decisions_path: decisions_path.to_string_lossy().into_owned(),
        decisions_sha256,
        particles_csv_path: particles_csv_path.to_string_lossy().into_owned(),
        sta_eligible_all,
        verify_band_hi_a_min: min_hi_a,
        sta_init_lowpass_a_floor,
        peak_host_mib: peak_host_bytes as f64 / (1024.0 * 1024.0),
        stage1_ms,
        stage2_ms,
        total_emitted,
        sources: src_funnels,
        warnings: global_warnings,
    };
    let report_path = out_dir.join("picks.report.json");
    atomic_write_bytes(&report_path, &serde_json::to_vec_pretty(&report)?)?;

    Ok(ExportArtifacts {
        seeds_path,
        decisions_path,
        particles_csv_path,
        report_path,
        report,
    })
}
