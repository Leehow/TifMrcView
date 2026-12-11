//! Unified automated Cryo-EM / Cryo-ET molecular docking & in-situ back-mapping engine (`dock`).
//!
//! Two-phase contract:
//! - `dock::plan(request)` — reads headers, resolves model/domain/transfer/feasibility, and freezes
//!   an immutable `DockPlan` with SHA-256 `plan_digest` (safe for `dry_run` without touching scores).
//! - `dock::run(plan)` — executes exact wall-residualized / missing-wedge scoring, two-stage
//!   bounded refinement, honest P0 epistemic gating (`verified_fit` locked OFF until P1 T4/T5),
//!   and atomic `.dock.json` / `.cif` / STA handoff export.

pub mod domain;
pub mod evidence;
pub mod frame;
pub mod io;
pub mod scan;
pub mod score;
pub mod template;
#[cfg(test)]
mod tests;

use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::artifacts::WritePolicy;
use crate::labels::Labels;

use domain::{extract_manifold, resolve_label_id, DomainSpec};
use evidence::{infer_evidence_defaults, MapLineage, Polarity, TransferModel};
use frame::{GridFrame, MrcFrameAudit};
use io::{write_dock_json, write_dock_mmcif_assembly, write_sta_handoff_csv, DockDiagnostics, DockManifest, DOCK_SCHEMA};
use scan::run_sparse_scan;
use template::{evaluate_feasibility, prepare_model, FeasibilityReport, ModelPrepOpts, PreparedModel};

/// Unified docking request across CLI (`tmv dock`), Desktop Tauri IPC, and 3-Tier MCP (`tmv_dock`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct DockRequest {
    /// Measured evidence volume path (`.mrc` / `.tif`).
    pub input: String,
    /// Atomic structure path (`.pdb` / `.cif` / `.mmcif`).
    pub model: String,
    /// Optional co-registered segmentation stack (`.labels.tif`).
    pub labels: Option<String>,
    /// Optional dewedged/denoised proposal/display map (recorded in provenance; NEVER replaces `input`!).
    pub proposal_map: Option<String>,
    /// Named strategy preset (`"auto"` | `"et_in_situ"` | `"et_membrane"` | `"spa_highres"` | `"sta_medium"`).
    pub preset: String,
    pub prep: ModelPrepOpts,
    pub domain: DomainSpec,
    /// `"single"` | `"many"`
    pub multiplicity: String,
    /// Point-group symmetry (`"C1"`, `"C2"`, `"C3"`, `"C8"`, ...).
    pub symmetry: String,
    pub top_k: usize,
    pub pixel_override: Option<f64>,
    pub resolution_a: Option<f64>,
    pub tilts_deg: Option<[f64; 2]>,
    pub tilt_axis_deg: f64,
    pub polarity: Polarity,
    pub lineage: Option<MapLineage>,
    /// Optional output `.dock.json` path.
    pub out_json: Option<String>,
    /// Optional output `.cif` multi-copy assembly path.
    pub out_cif: Option<String>,
    /// Optional output STA candidate handoff `particles.csv` path.
    pub out_sta_csv: Option<String>,
}

impl Default for DockRequest {
    fn default() -> Self {
        Self {
            input: String::new(),
            model: String::new(),
            labels: None,
            proposal_map: None,
            preset: "auto".into(),
            prep: ModelPrepOpts::default(),
            domain: DomainSpec::default(),
            multiplicity: "single".into(),
            symmetry: "C1".into(),
            top_k: 5,
            pixel_override: None,
            resolution_a: None,
            tilts_deg: None,
            tilt_axis_deg: 0.0,
            polarity: Polarity::Auto,
            lineage: None,
            out_json: None,
            out_cif: None,
            out_sta_csv: None,
        }
    }
}

/// Frozen, digest-addressed execution plan produced by `dock::plan()`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DockPlan {
    pub schema: String,
    pub plan_digest: String,
    pub request: DockRequest,
    pub frame: GridFrame,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mrc_audit: Option<MrcFrameAudit>,
    pub model_name: String,
    pub model_sha256: String,
    pub model_mass_da: f64,
    pub model_aspect_ratio: f64,
    pub model_radius_max_a: f64,
    pub is_alphafold: bool,
    pub trimmed_atoms: usize,
    pub lineage: MapLineage,
    pub transfer: TransferModel,
    pub resolved_domain_kind: String,
    pub feasibility: FeasibilityReport,
    pub warnings: Vec<String>,
}

/// Loads a volume + strictly validated `GridFrame` from an `.mrc` or generic volume file.
pub fn load_volume_and_frame(path: &Path, pixel_override: Option<f64>) -> Result<(Vec<f32>, GridFrame, Option<MrcFrameAudit>)> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let is_mrc = matches!(ext.as_str(), "mrc" | "map" | "rec" | "st" | "ali" | "mrcs");
    let (frame, audit) = if is_mrc {
        let (f, a) = GridFrame::from_mrc_header(path, pixel_override)?;
        (f, Some(a))
    } else {
        let img = crate::tomo::pipeline::open(path.to_str().unwrap_or(""))?;
        let info = img.info();
        let px_file = crate::tomo::output::pixel_a(&img);
        let px_known = crate::tomo::output::pixel_known(&img).is_some();
        let (apix, cal) = match pixel_override.filter(|p| p.is_finite() && *p > 0.0) {
            Some(p) => ([p, p, p], true),
            None if px_known => ([px_file, px_file, px_file], true),
            None => ([1.0, 1.0, 1.0], false),
        };
        let f = GridFrame::new([info.width, info.height, info.size_z], apix, [0.0; 3], cal, "image_header")?;
        (f, None)
    };
    let (vol, dims, _) = crate::tomo::pipeline::load(path.to_str().unwrap_or(""))
        .with_context(|| format!("failed to load volume `{}`", path.display()))?;
    if dims != frame.dims {
        bail!("E_FRAME_MISMATCH: loaded dims {:?} != header dims {:?}", dims, frame.dims);
    }
    Ok((vol, frame, audit))
}

/// Validates cross-field semantics of `DockRequest` (rejecting invalid ranges & contradictory args!).
pub fn validate_request(req: &DockRequest) -> Result<()> {
    if req.input.trim().is_empty() {
        bail!("E_INVALID_ARGS: `input` volume path is required");
    }
    if req.model.trim().is_empty() {
        bail!("E_INVALID_ARGS: `model` PDB/mmCIF path is required");
    }
    if let Some([lo, hi]) = req.domain.height_a {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            bail!("E_INVALID_ARGS: `domain.height_a` must be ordered [lo, hi]");
        }
    }
    if let Some([lo, hi]) = req.domain.distance_range_a {
        if !lo.is_finite() || !hi.is_finite() || lo < 0.0 || lo > hi {
            bail!("E_INVALID_ARGS: `domain.distance_range_a` must be ordered non-negative [lo, hi]");
        }
    }
    if let Some([lo, hi]) = req.tilts_deg {
        if !lo.is_finite() || !hi.is_finite() || lo >= hi || lo < -90.0 || hi > 90.0 {
            bail!("E_INVALID_ARGS: `tilts_deg` must satisfy -90 <= lo < hi <= 90");
        }
    }
    if let (Some(lo), Some(hi)) = (req.domain.k1_min_inv_nm, req.domain.k1_max_inv_nm) {
        if lo > hi {
            bail!("E_INVALID_ARGS: `k1_min_inv_nm` ({lo}) > `k1_max_inv_nm` ({hi})");
        }
    }
    if let (Some(lo), Some(hi)) = (req.domain.k2_min_inv_nm, req.domain.k2_max_inv_nm) {
        if lo > hi {
            bail!("E_INVALID_ARGS: `k2_min_inv_nm` ({lo}) > `k2_max_inv_nm` ({hi})");
        }
    }
    let kind = req.domain.kind.trim().to_ascii_lowercase();
    if !matches!(kind.as_str(), "" | "auto" | "free" | "anchor" | "here" | "surface" | "track") {
        bail!("E_INVALID_ARGS: unsupported domain.kind `{kind}` (use auto|free|anchor|surface|track)");
    }
    if !matches!(req.multiplicity.trim().to_ascii_lowercase().as_str(), "single" | "many") {
        bail!("E_INVALID_ARGS: `multiplicity` must be `single` or `many`");
    }
    Ok(())
}

/// Phase 1: Lightweight planning (`dry_run`-safe; reads headers & prepares model metadata without
/// running candidate search, freezing an immutable `DockPlan` with SHA-256 `plan_digest`).
pub fn plan(req: &DockRequest) -> Result<DockPlan> {
    validate_request(req)?;
    let in_path = Path::new(&req.input);
    let mod_path = Path::new(&req.model);

    let ext = in_path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let is_mrc = matches!(ext.as_str(), "mrc" | "map" | "rec" | "st" | "ali" | "mrcs");
    let (frame, mrc_audit) = if is_mrc {
        let (f, a) = GridFrame::from_mrc_header(in_path, req.pixel_override)?;
        (f, Some(a))
    } else {
        let img = crate::tomo::pipeline::open(&req.input)?;
        let info = img.info();
        let px_file = crate::tomo::output::pixel_a(&img);
        let px_known = crate::tomo::output::pixel_known(&img).is_some();
        let (apix, cal) = match req.pixel_override.filter(|p| p.is_finite() && *p > 0.0) {
            Some(p) => ([p, p, p], true),
            None if px_known => ([px_file, px_file, px_file], true),
            None => ([1.0, 1.0, 1.0], false),
        };
        (GridFrame::new([info.width, info.height, info.size_z], apix, [0.0; 3], cal, "image_header")?, None)
    };

    let model = prepare_model(mod_path, &req.prep)?;
    let (lineage, transfer) = infer_evidence_defaults(
        &req.input,
        &frame,
        &[],
        req.polarity,
        req.tilts_deg,
        req.tilt_axis_deg,
        req.resolution_a,
        req.lineage,
    );

    let mut warnings = model.warnings.clone();
    if !frame.spacing_calibrated {
        warnings.push("Pixel spacing was NOT calibrated in input header (using 1.0 Å/px fallback -> unscorable unless `--pixel` is supplied)".into());
    }
    if let Some(ref c) = frame.origin_conflict {
        warnings.push(c.clone());
    }
    if lineage == MapLineage::DewedgedProposalOnly {
        warnings.push("Input looks like a dewedged/denoised map: scores are exploratory only; supply raw linear WBP as `input` and dewedged map as `proposal_map` for formal certification".into());
    }

    let resolved_domain_kind = {
        let k = req.domain.kind.trim().to_ascii_lowercase();
        if k == "auto" || k.is_empty() {
            if req.domain.at_a.is_some() || req.domain.anchors_file.is_some() {
                "anchor".to_string()
            } else if req.labels.is_some() {
                if model.aspect_ratio >= 2.8 { "track".to_string() } else { "surface".to_string() }
            } else {
                "free".to_string()
            }
        } else if k == "here" {
            "anchor".to_string()
        } else {
            k
        }
    };

    let m_eff_est = match resolved_domain_kind.as_str() {
        "anchor" => 1.0e3,
        "track" => 1.0e4,
        "surface" => 1.0e5,
        _ => 1.0e7,
    };
    let feasibility = evaluate_feasibility(
        &model,
        transfer.resolution_a,
        transfer.resolution_assumed,
        transfer.measured_fourier_fraction(),
        m_eff_est,
        0.01,
    );

    let mut p = DockPlan {
        schema: DOCK_SCHEMA.into(),
        plan_digest: String::new(),
        request: req.clone(),
        frame,
        mrc_audit,
        model_name: model.name,
        model_sha256: model.sha256,
        model_mass_da: model.mass_da,
        model_aspect_ratio: model.aspect_ratio,
        model_radius_max_a: model.radius_max_a,
        is_alphafold: model.is_alphafold,
        trimmed_atoms: model.trimmed_atoms,
        lineage,
        transfer,
        resolved_domain_kind,
        feasibility,
        warnings,
    };
    let canonical_json = serde_json::to_vec(&p)?;
    let digest = Sha256::digest(&canonical_json);
    p.plan_digest = format!(
        "plan-{}",
        digest.iter().take(12).map(|b| format!("{b:02x}")).collect::<String>()
    );
    Ok(p)
}

/// Phase 2: Executes a docking request end-to-end (loads evidence, verifies label/proposal co-registration,
/// extracts geometric manifold, runs exact fixed-`Ω` wall-residualized scan & bounded refinement,
/// assigns honest P0 outcomes, and writes requested artifacts atomically).
pub fn run(req: &DockRequest, policy: Option<&WritePolicy>) -> Result<DockManifest> {
    let t0 = Instant::now();
    let mut frozen = plan(req)?;

    let (vol, frame, mrc_audit) = load_volume_and_frame(Path::new(&req.input), req.pixel_override)?;
    let model: PreparedModel = prepare_model(Path::new(&req.model), &req.prep)?;
    let (lineage, transfer) = infer_evidence_defaults(
        &req.input,
        &frame,
        &vol,
        req.polarity,
        req.tilts_deg,
        req.tilt_axis_deg,
        req.resolution_a,
        req.lineage,
    );
    frozen.lineage = lineage;
    frozen.transfer = transfer.clone();

    // Verify optional proposal_map co-registration
    if let Some(ref prop) = req.proposal_map {
        let p_img = crate::tomo::pipeline::open(prop)
            .with_context(|| format!("failed to open proposal_map `{prop}`"))?;
        let pi = p_img.info();
        frame.verify_co_registered(Path::new(prop), [pi.width, pi.height, pi.size_z], "proposal_map")?;
    }

    // Load & co-registration-verify optional segmentation `.labels.tif`
    let mut labels_opt: Option<Labels> = if let Some(ref lp) = req.labels {
        let lbl = Labels::load(Path::new(lp), frame.dims[0], frame.dims[1], frame.dims[2])
            .with_context(|| format!("failed to load labels `{lp}`"))?;
        frame.verify_co_registered(Path::new(lp), [lbl.w, lbl.h, lbl.d], "labels")?;
        Some(lbl)
    } else {
        None
    };

    // Provenance Zero-Contamination Guard (`04_final_design.md` §4.1):
    // When `<labels>.tracks.json` (v2 FilamentGraph) exists beside `.labels.tif`,
    // `tmv dock` strips all inferred `VerifiedBridge` spans from the filament layer by default
    // so atomic models are placed ONLY on `PointProv::Detected` `SingleFilament` segments!
    if let (Some(ref lp), Some(ref mut lbl)) = (&req.labels, &mut labels_opt) {
        let tr_path = std::path::PathBuf::from(format!("{lp}.tracks.json"));
        if tr_path.is_file() {
            if let Ok(raw_tr) = std::fs::read_to_string(&tr_path) {
                if let Ok(graph) = serde_json::from_str::<crate::autoseg::bridge::FilamentGraph>(&raw_tr) {
                    if graph.lineage == crate::autoseg::bridge::EvidenceLineage::UserDerived {
                        frozen.warnings.push(
                            "FilamentGraph carries `EvidenceLineage::UserDerived` (derived from custom `vol.expr`); treat docking placements as exploratory.".into(),
                        );
                    }
                    if graph.verified_bridges().next().is_some() {
                        if let Some((track_lid, _)) = resolve_label_id(lbl, req.domain.layer.as_deref(), "track") {
                            let bridge_mask = crate::autoseg::bridge::rasterize_filament_graph(
                                &graph,
                                None,
                                3.0,
                                crate::autoseg::bridge::RasterProv::BridgesOnly,
                            );
                            let [nx, ny, nz] = frame.dims;
                            if bridge_mask.len() == nx * ny * nz {
                                let plane = nx * ny;
                                let mut removed = 0usize;
                                let mut updates = Vec::new();
                                for z in 0..nz {
                                    let Some(sl) = lbl.slice(z) else { continue };
                                    let base = z * plane;
                                    let mut changed = false;
                                    let mut next = sl.to_vec();
                                    for i in 0..plane {
                                        if next[i] == track_lid && bridge_mask[base + i] {
                                            next[i] = 0;
                                            removed += 1;
                                            changed = true;
                                        }
                                    }
                                    if changed {
                                        updates.push((z, next));
                                    }
                                }
                                if !updates.is_empty() {
                                    lbl.apply_classes(&updates, 0);
                                    frozen.warnings.push(format!(
                                        "Provenance guard excluded {removed} inferred `VerifiedBridge` voxels from track docking (consuming strictly `PointProv::Detected` segments)."
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let membrane_label_id = labels_opt
        .as_ref()
        .and_then(|l| resolve_label_id(l, None, "surface").map(|(id, _)| id));

    // G0 hard gate: uncalibrated spacing -> unscorable
    if !frame.spacing_calibrated {
        let manifest = DockManifest {
            schema: DOCK_SCHEMA.into(),
            software_version: crate::cli::VERSION.into(),
            plan_digest: frozen.plan_digest,
            input_path: req.input.clone(),
            proposal_map: req.proposal_map.clone(),
            labels_path: req.labels.clone(),
            model_path: req.model.clone(),
            model_name: model.name,
            model_sha256: model.sha256,
            model_ref_point_a: model.ref_point_a,
            model_mass_da: model.mass_da,
            is_alphafold: model.is_alphafold,
            trimmed_atoms: model.trimmed_atoms,
            frame,
            mrc_audit,
            lineage,
            transfer,
            domain_kind: frozen.resolved_domain_kind,
            selected_layer: None,
            multiplicity: req.multiplicity.clone(),
            feasibility: frozen.feasibility,
            outcome: "unscorable".into(),
            summary: "Volume lacks calibrated physical pixel spacing (Å/px); supply `--pixel` to enable docking.".into(),
            recommended_next: Some("tmv_inspect".into()),
            certification_locked_p0: true,
            diagnostics: DockDiagnostics {
                seeds_extracted: 0,
                scorable_sites: 0,
                unscorable_sites: 0,
                total_evaluations: 0,
                side_pos_best: None,
                side_neg_best: None,
                side_score_delta: None,
                top_wall_leakage: 0.0,
                has_bundle_tracks: false,
            },
            instances: vec![],
            warnings: frozen.warnings,
            elapsed_s: t0.elapsed().as_secs_f64(),
        };
        emit_outputs(req, &manifest, policy)?;
        return Ok(manifest);
    }

    // Extract geometric manifold (4 universal primitives) on native physical world frame
    let manifold = extract_manifold(
        &req.domain,
        &frame,
        labels_opt.as_ref(),
        model.aspect_ratio,
        model.radius_max_a,
    )?;
    let mut warnings = frozen.warnings;
    warnings.extend(manifold.notes.clone());

    // Automatic complete-block working-grid binning for fine-pixel high-res SPA/STA maps when the
    // template diameter exceeds the 64^3 site window (exact shifted origin -> zero coordinate drift!).
    let need_vox = (2.0 * (model.radius_max_a + 1.5 * transfer.resolution_a.max(frame.mean_apix_a())))
        / frame.mean_apix_a().max(0.5)
        + 4.0;
    let (work_vol_owned, work_frame_opt, work_transfer_opt) = if labels_opt.is_none() && need_vox > 56.0 {
        let auto_bin = (need_vox / 44.0).ceil().clamp(2.0, 8.0) as usize;
        let roi = [0, 0, 0, frame.dims[0], frame.dims[1], frame.dims[2]];
        if let Ok((bvol, bframe)) = frame.extract_complete_binned_roi(&vol, roi, [auto_bin; 3]) {
            let mut btransfer = transfer.clone();
            btransfer.resolution_a = transfer.resolution_a.max(2.2 * bframe.mean_apix_a());
            warnings.push(format!(
                "Auto complete-block working grid bin={}x ({:.2} Å/px, box {:?}) used for scoring so full {:.0} Å model fits cleanly inside site window; output poses remain in native world Å.",
                auto_bin,
                bframe.mean_apix_a(),
                bframe.dims,
                2.0 * model.radius_max_a
            ));
            (Some(bvol), Some(bframe), Some(btransfer))
        } else {
            (None, None, None)
        }
    } else {
        (None, None, None)
    };
    let score_vol: &[f32] = work_vol_owned.as_deref().unwrap_or(&vol);
    let score_frame: &GridFrame = work_frame_opt.as_ref().unwrap_or(&frame);
    let score_transfer: &TransferModel = work_transfer_opt.as_ref().unwrap_or(&transfer);

    let multiplicity_many = req.multiplicity.eq_ignore_ascii_case("many");
    let scan_out = run_sparse_scan(
        score_vol,
        score_frame,
        labels_opt.as_ref(),
        membrane_label_id,
        &model,
        score_transfer,
        &manifold,
        &req.domain,
        &req.symmetry,
        req.top_k.max(1),
        multiplicity_many,
        frozen.feasibility.passes_g1,
        &frozen.feasibility.undetermined_dof,
    );

    let side_delta = match (scan_out.side_pos_best, scan_out.side_neg_best) {
        (Some(a), Some(b)) => Some(a - b),
        _ => None,
    };
    let top_wall_leakage = scan_out
        .candidates
        .first()
        .map(|c| (c.raw_cc - c.score).max(0.0))
        .unwrap_or(0.0);

    let (outcome, summary, recommended_next) = if scan_out.scorable_sites == 0 {
        (
            "unscorable".to_string(),
            "All searched sites were unscorable (outside valid support, zero variance, or wall-collinear).".to_string(),
            Some("tmv_view".to_string()),
        )
    } else if scan_out.candidates.is_empty() || scan_out.candidates[0].score < 0.05 {
        (
            "no_detection".to_string(),
            format!(
                "Completed valid {} search ({} evaluations across {} sites) with no density-supported candidate above baseline.",
                manifold.resolved_kind, scan_out.total_evaluations, scan_out.scorable_sites
            ),
            Some("tmv_view".to_string()),
        )
    } else {
        let top = &scan_out.candidates[0];
        if top.status == "schematic_placement_only" {
            let reason = if top.is_bundle_seed {
                format!(
                    "Schematic bundle-axis placement only on coarse filament bundle (top residual r={:.3}, raw CC={:.3}); single-filament register unresolved.",
                    top.score, top.raw_cc
                )
            } else {
                format!(
                    "Schematic placement only (MW≈{:.0} kDa @ {:.1} Å, N_eff≈{:.1}, top residual r={:.3}, raw CC={:.3}); recommend sending {} constrained candidates to STA averaging.",
                    model.mass_da / 1000.0,
                    transfer.resolution_a,
                    frozen.feasibility.n_eff_prior,
                    top.score,
                    top.raw_cc,
                    scan_out.candidates.len()
                )
            };
            ("schematic_placement_only".to_string(), reason, Some("tmv_sta".to_string()))
        } else {
            (
                "exploratory_candidate".to_string(),
                format!(
                    "Exploratory {} fit (P0 certification locked): top residual r={:.3} (raw CC={:.3}, ellipsoid decoy={:.3}, runner-up gap={:.3}); inspect raw residual via `tmv_view(preset=\"dock\")`.",
                    manifold.resolved_kind, top.score, top.raw_cc, top.decoy_score, top.same_site_runner_up_gap
                ),
                Some("tmv_view".to_string()),
            )
        }
    };

    let manifest = DockManifest {
        schema: DOCK_SCHEMA.into(),
        software_version: crate::cli::VERSION.into(),
        plan_digest: frozen.plan_digest,
        input_path: req.input.clone(),
        proposal_map: req.proposal_map.clone(),
        labels_path: req.labels.clone(),
        model_path: req.model.clone(),
        model_name: model.name,
        model_sha256: model.sha256,
        model_ref_point_a: model.ref_point_a,
        model_mass_da: model.mass_da,
        is_alphafold: model.is_alphafold,
        trimmed_atoms: model.trimmed_atoms,
        frame,
        mrc_audit,
        lineage,
        transfer,
        domain_kind: manifold.resolved_kind,
        selected_layer: manifold.selected_layer_name,
        multiplicity: req.multiplicity.clone(),
        feasibility: frozen.feasibility,
        outcome,
        summary,
        recommended_next,
        certification_locked_p0: true,
        diagnostics: DockDiagnostics {
            seeds_extracted: manifold.seeds.len(),
            scorable_sites: scan_out.scorable_sites,
            unscorable_sites: scan_out.unscorable_sites,
            total_evaluations: scan_out.total_evaluations,
            side_pos_best: scan_out.side_pos_best,
            side_neg_best: scan_out.side_neg_best,
            side_score_delta: side_delta,
            top_wall_leakage,
            has_bundle_tracks: manifold.has_bundle_tracks,
        },
        instances: scan_out.candidates,
        warnings,
        elapsed_s: t0.elapsed().as_secs_f64(),
    };

    emit_outputs(req, &manifest, policy)?;
    Ok(manifest)
}

fn emit_outputs(req: &DockRequest, manifest: &DockManifest, policy: Option<&WritePolicy>) -> Result<()> {
    if let Some(ref jp) = req.out_json {
        write_dock_json(Path::new(jp), manifest, policy)?;
    }
    if let Some(ref cp) = req.out_cif {
        write_dock_mmcif_assembly(Path::new(cp), Path::new(&req.model), manifest, policy)?;
    }
    if let Some(ref sp) = req.out_sta_csv {
        write_sta_handoff_csv(Path::new(sp), manifest, policy)?;
    }
    Ok(())
}

/// Convenience helper for in-memory volumes (used by P0 synthetic verification tests T1 / T5-lite / T7!).
pub fn run_in_memory(
    vol: &[f32],
    frame: GridFrame,
    labels: Option<&Labels>,
    model: &PreparedModel,
    transfer: &TransferModel,
    domain: &DomainSpec,
    symmetry: &str,
    top_k: usize,
    multiplicity_many: bool,
) -> Result<(FeasibilityReport, scan::ScanOutcome)> {
    let manifold = extract_manifold(domain, &frame, labels, model.aspect_ratio, model.radius_max_a)?;
    let feas = evaluate_feasibility(
        model,
        transfer.resolution_a,
        transfer.resolution_assumed,
        transfer.measured_fourier_fraction(),
        1.0e4,
        0.01,
    );
    let mem_id = labels.and_then(|l| resolve_label_id(l, None, "surface").map(|(id, _)| id));
    let out = run_sparse_scan(
        vol,
        &frame,
        labels,
        mem_id,
        model,
        transfer,
        &manifold,
        domain,
        symmetry,
        top_k,
        multiplicity_many,
        feas.passes_g1,
        &feas.undetermined_dof,
    );
    Ok((feas, out))
}
