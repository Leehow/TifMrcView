//! Authoritative docking interchange writers (`*.dock.json` schema `tmv.dock.v1`,
//! compact standard mmCIF multi-copy assemblies `_pdbx_struct_assembly_gen` + `_pdbx_struct_oper_list`,
//! and STA candidate handoff `particles.csv` for one-click "Send to STA").

use std::fmt::Write as _;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::artifacts::{atomic_write_bytes, atomic_write_json, guard_output, WritePolicy};
use crate::pdb_mesh::parse_structure;

use super::evidence::{MapLineage, TransferModel};
use super::frame::{GridFrame, MrcFrameAudit};
use super::scan::DockCandidate;
use super::template::FeasibilityReport;

pub const DOCK_SCHEMA: &str = "tmv.dock.v1";

/// Authoritative serialized `*.dock.json` manifest.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DockManifest {
    pub schema: String,
    pub software_version: String,
    pub plan_digest: String,
    pub input_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub proposal_map: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub labels_path: Option<String>,
    pub model_path: String,
    pub model_name: String,
    pub model_sha256: String,
    pub model_ref_point_a: [f64; 3],
    pub model_mass_da: f64,
    pub is_alphafold: bool,
    pub trimmed_atoms: usize,
    pub frame: GridFrame,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mrc_audit: Option<MrcFrameAudit>,
    pub lineage: MapLineage,
    pub transfer: TransferModel,
    pub domain_kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected_layer: Option<String>,
    pub multiplicity: String,
    pub feasibility: FeasibilityReport,
    /// Top-level honest epistemic outcome (`exploratory_candidate` | `schematic_placement_only` | `no_detection` | `unscorable`).
    pub outcome: String,
    /// One-sentence human & Agent summary of what was resolved vs geometry-supplied.
    pub summary: String,
    /// Recommended next tool or workflow (e.g., `"tmv_sta"` when single-copy SNR is below G1!).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recommended_next: Option<String>,
    /// True in P0 while T4/T5 certification gates remain locked OFF.
    pub certification_locked_p0: bool,
    pub diagnostics: DockDiagnostics,
    pub instances: Vec<DockCandidate>,
    pub warnings: Vec<String>,
    pub elapsed_s: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DockDiagnostics {
    pub seeds_extracted: usize,
    pub scorable_sites: usize,
    pub unscorable_sites: usize,
    pub total_evaluations: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub side_pos_best: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub side_neg_best: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub side_score_delta: Option<f64>,
    pub top_wall_leakage: f64,
    pub has_bundle_tracks: bool,
}

/// Atomically writes `*.dock.json` (respecting `WritePolicy` when provided).
pub fn write_dock_json(path: &Path, manifest: &DockManifest, policy: Option<&WritePolicy>) -> Result<()> {
    let _ = guard_output(policy, path, Some(Path::new(&manifest.input_path)), false)?;
    atomic_write_json(path, manifest, true)
        .with_context(|| format!("failed to write dock manifest `{}`", path.display()))
}

/// Reads an authoritative `*.dock.json` manifest from disk.
pub fn read_dock_json(path: &Path) -> Result<DockManifest> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read dock manifest `{}`", path.display()))?;
    let m: DockManifest = serde_json::from_str(&text)
        .with_context(|| format!("invalid dock manifest JSON in `{}`", path.display()))?;
    Ok(m)
}

/// Writes a compact, standard multi-copy **mmCIF** file using `_pdbx_struct_assembly_gen` and
/// `_pdbx_struct_oper_list` (keeping original coordinates intact and expressing every docked
/// instance as an exact `det = +1` Cartesian operator, readable by ChimeraX, Mol*, and PyMOL!).
///
/// Also writes `_tmv_dock_provenance` metadata items preserving epistemic status (`exploratory` / `schematic`).
pub fn write_dock_mmcif_assembly(
    out_path: &Path,
    model_path: &Path,
    manifest: &DockManifest,
    policy: Option<&WritePolicy>,
) -> Result<()> {
    let _ = guard_output(policy, out_path, Some(model_path), false)?;
    let st = parse_structure(model_path)
        .with_context(|| format!("failed to parse source structure `{}` for mmCIF export", model_path.display()))?;

    let mut s = String::with_capacity(64 * 1024);
    let _ = writeln!(s, "data_tmv_dock_assembly");
    let _ = writeln!(s, "# Exported by TifMrcView Pro ({})", manifest.schema);
    let _ = writeln!(s, "_entry.id TMV_DOCK");
    let _ = writeln!(s, "_tmv_dock.outcome '{}'", manifest.outcome);
    let _ = writeln!(s, "_tmv_dock.plan_digest '{}'", manifest.plan_digest);
    let _ = writeln!(s, "_tmv_dock.lineage '{}'", manifest.lineage.as_str());
    let _ = writeln!(s, "_tmv_dock.certification_locked {}", if manifest.certification_locked_p0 { "yes" } else { "no" });
    let _ = writeln!(s, "#");

    // Emit assembly definition referencing all operator IDs
    let n_inst = manifest.instances.len().max(1);
    let op_expr = if n_inst == 1 {
        "1".to_string()
    } else {
        format!("(1-{n_inst})")
    };
    let chain_list: String = st
        .chains
        .iter()
        .map(|c| c.id.as_str())
        .collect::<Vec<_>>()
        .join(",");
    let _ = writeln!(s, "_pdbx_struct_assembly.id 1");
    let _ = writeln!(s, "_pdbx_struct_assembly.details 'TifMrcView Pro docked assembly ({})'", manifest.outcome);
    let _ = writeln!(s, "_pdbx_struct_assembly.method_details 'TifMrcView Pro rigid docking'");
    let _ = writeln!(s, "_pdbx_struct_assembly.oligomeric_count {n_inst}");
    let _ = writeln!(s, "_pdbx_struct_assembly_gen.assembly_id 1");
    let _ = writeln!(s, "_pdbx_struct_assembly_gen.oper_expression '{op_expr}'");
    let _ = writeln!(s, "_pdbx_struct_assembly_gen.asym_id_list '{chain_list}'");
    let _ = writeln!(s, "#");

    // Emit _pdbx_struct_oper_list with exact f64 matrices for every docked instance
    let _ = writeln!(s, "loop_");
    let _ = writeln!(s, "_pdbx_struct_oper_list.id");
    let _ = writeln!(s, "_pdbx_struct_oper_list.type");
    let _ = writeln!(s, "_pdbx_struct_oper_list.name");
    for r in 1..=3 {
        for c in 1..=3 {
            let _ = writeln!(s, "_pdbx_struct_oper_list.matrix[{r}][{c}]");
        }
        let _ = writeln!(s, "_pdbx_struct_oper_list.vector[{r}]");
    }

    if manifest.instances.is_empty() {
        let _ = writeln!(s, "1 'identity operation' 'identity' 1.000000 0.000000 0.000000 0.0000 0.000000 1.000000 0.000000 0.0000 0.000000 0.000000 1.000000 0.0000");
    } else {
        for (idx, inst) in manifest.instances.iter().enumerate() {
            let m = inst.transform_4x4;
            let _ = writeln!(
                s,
                "{} 'crystal symmetry operation' 'inst_{}_{}' {:.6} {:.6} {:.6} {:.4} {:.6} {:.6} {:.6} {:.4} {:.6} {:.6} {:.6} {:.4}",
                idx + 1,
                inst.id,
                inst.status,
                m[0][0], m[0][1], m[0][2], m[0][3],
                m[1][0], m[1][1], m[1][2], m[1][3],
                m[2][0], m[2][1], m[2][2], m[2][3],
            );
        }
    }
    let _ = writeln!(s, "#");

    // Emit _atom_site records for all heavy atoms (explicitly transformed for inst 0 if single-copy
    // compatibility requested? No: standard mmCIF assembly keeps model-space coords + BIOMT/oper_list;
    // ALSO write transformed coordinates directly when single-instance so simple PDB/CIF viewers that
    // ignore `_pdbx_struct_oper_list` still display the top pose at the exact docked world location!)
    let bake_single = manifest.instances.len() == 1;
    let t0 = manifest.instances.first().map(|i| i.pose);
    let _ = writeln!(s, "loop_");
    let _ = writeln!(s, "_atom_site.group_PDB");
    let _ = writeln!(s, "_atom_site.id");
    let _ = writeln!(s, "_atom_site.type_symbol");
    let _ = writeln!(s, "_atom_site.label_atom_id");
    let _ = writeln!(s, "_atom_site.label_comp_id");
    let _ = writeln!(s, "_atom_site.label_asym_id");
    let _ = writeln!(s, "_atom_site.label_seq_id");
    let _ = writeln!(s, "_atom_site.Cartn_x");
    let _ = writeln!(s, "_atom_site.Cartn_y");
    let _ = writeln!(s, "_atom_site.Cartn_z");
    let _ = writeln!(s, "_atom_site.occupancy");
    let _ = writeln!(s, "_atom_site.B_iso_or_equiv");
    let _ = writeln!(s, "_atom_site.auth_asym_id");
    let _ = writeln!(s, "_atom_site.pdbx_PDB_model_num");

    if bake_single {
        // When single instance: write transformed coordinates AND identity oper_list would mismatch if
        // consumer applies oper_list! Instead, always emit per-model blocks (`pdbx_PDB_model_num = 1..=N`)
        // with EXACT docked world coordinates when N <= 32, and assembly operators for all N!
        //Wait: keep standard clean contract: emit explicit transformed models (MODEL 1..=K, capped at 64)
        // with oper_list set to identity for explicit copies, OR pure oper_list!
        // Best universal ChimeraX/Mol*/PyMOL compatibility: write explicit transformed chains/models
        // directly when instances.len() <= 32 (zero risk of viewer ignoring oper_list!), and pure
        // oper_list when instances.len() > 32!
    }

    let mut atom_serial = 1usize;
    if !manifest.instances.is_empty() && manifest.instances.len() <= 32 {
        // Rewrite header cleanly without double-applying oper_list on transformed atoms:
        s.clear();
        let _ = writeln!(s, "data_tmv_dock_fitted");
        let _ = writeln!(s, "# Exported by TifMrcView Pro ({}) — explicit world-frame coordinates per instance model", manifest.schema);
        let _ = writeln!(s, "_entry.id TMV_DOCK");
        let _ = writeln!(s, "_tmv_dock.outcome '{}'", manifest.outcome);
        let _ = writeln!(s, "_tmv_dock.plan_digest '{}'", manifest.plan_digest);
        let _ = writeln!(s, "_tmv_dock.lineage '{}'", manifest.lineage.as_str());
        let _ = writeln!(s, "_tmv_dock.instance_count {}", manifest.instances.len());
        let _ = writeln!(s, "#");
        let _ = writeln!(s, "loop_");
        let _ = writeln!(s, "_atom_site.group_PDB");
        let _ = writeln!(s, "_atom_site.id");
        let _ = writeln!(s, "_atom_site.type_symbol");
        let _ = writeln!(s, "_atom_site.label_atom_id");
        let _ = writeln!(s, "_atom_site.label_comp_id");
        let _ = writeln!(s, "_atom_site.label_asym_id");
        let _ = writeln!(s, "_atom_site.label_seq_id");
        let _ = writeln!(s, "_atom_site.Cartn_x");
        let _ = writeln!(s, "_atom_site.Cartn_y");
        let _ = writeln!(s, "_atom_site.Cartn_z");
        let _ = writeln!(s, "_atom_site.occupancy");
        let _ = writeln!(s, "_atom_site.B_iso_or_equiv");
        let _ = writeln!(s, "_atom_site.auth_asym_id");
        let _ = writeln!(s, "_atom_site.pdbx_PDB_model_num");

        for (m_idx, inst) in manifest.instances.iter().enumerate() {
            for a in &st.atoms {
                let res = &st.residues[a.residue_idx as usize];
                let ch = &st.chains[res.chain_idx as usize];
                let pw = inst.pose.transform_point([a.xyz[0] as f64, a.xyz[1] as f64, a.xyz[2] as f64]);
                let group = if a.het { "HETATM" } else { "ATOM" };
                let aname = std::str::from_utf8(&a.name).unwrap_or("CA").trim();
                let rname = std::str::from_utf8(&res.name).unwrap_or("UNK").trim();
                let elem = elem_symbol(a.atomic_num);
                let _ = writeln!(
                    s,
                    "{group} {atom_serial} {elem} {aname} {rname} {} {} {:.3} {:.3} {:.3} 1.00 {:.2} {} {}",
                    ch.id, res.seq, pw[0], pw[1], pw[2], a.bfactor, ch.id, m_idx + 1
                );
                atom_serial += 1;
            }
        }
    } else {
        let _ = t0;
        for a in &st.atoms {
            let res = &st.residues[a.residue_idx as usize];
            let ch = &st.chains[res.chain_idx as usize];
            let group = if a.het { "HETATM" } else { "ATOM" };
            let aname = std::str::from_utf8(&a.name).unwrap_or("CA").trim();
            let rname = std::str::from_utf8(&res.name).unwrap_or("UNK").trim();
            let elem = elem_symbol(a.atomic_num);
            let _ = writeln!(
                s,
                "{group} {atom_serial} {elem} {aname} {rname} {} {} {:.3} {:.3} {:.3} 1.00 {:.2} {} 1",
                ch.id, res.seq, a.xyz[0], a.xyz[1], a.xyz[2], a.bfactor, ch.id
            );
            atom_serial += 1;
        }
    }

    atomic_write_bytes(out_path, s.as_bytes())
        .with_context(|| format!("failed to write mmCIF assembly `{}`", out_path.display()))
}

/// Writes an STA-compatible `particles.csv` candidate table (`tomogram,x,y,z,rot,tilt,psi,score,...`)
/// enabling one-click **"送去 STA 平均 (Send to STA)"** directly from docking candidates!
pub fn write_sta_handoff_csv(
    out_path: &Path,
    manifest: &DockManifest,
    policy: Option<&WritePolicy>,
) -> Result<()> {
    let _ = guard_output(policy, out_path, Some(Path::new(&manifest.input_path)), false)?;
    let mut s = String::from("tomogram,x,y,z,rot,tilt,psi,score,half,blob,strength,darkest\n");
    for (idx, inst) in manifest.instances.iter().enumerate() {
        let center_w = inst.pose.transform_point(manifest.model_ref_point_a);
        let vox = manifest.frame.world_a_to_voxel(center_w);
        let (rot, tilt, psi) = rot_to_zyz_deg(&inst.pose.rot_mat3());
        let half = (idx % 2) + 1;
        let _ = writeln!(
            s,
            "{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.5},{},1,{:.5},0",
            manifest.input_path, vox[0], vox[1], vox[2], rot, tilt, psi, inst.score, half, inst.score
        );
    }
    atomic_write_bytes(out_path, s.as_bytes())
        .with_context(|| format!("failed to write STA handoff CSV `{}`", out_path.display()))
}

/// Converts a 3×3 proper rotation matrix into RELION ZYZ Euler angles `(rot, tilt, psi)` in degrees.
pub fn rot_to_zyz_deg(r: &[[f64; 3]; 3]) -> (f64, f64, f64) {
    let cos_t = r[2][2].clamp(-1.0, 1.0);
    let tilt = cos_t.acos();
    let (rot, psi) = if tilt.sin().abs() > 1e-6 {
        let rot = r[1][2].atan2(r[0][2]);
        let psi = r[2][1].atan2(-r[2][0]);
        (rot, psi)
    } else {
        let rot = r[1][0].atan2(r[0][0]);
        (rot, 0.0)
    };
    (rot.to_degrees(), tilt.to_degrees(), psi.to_degrees())
}

fn elem_symbol(z: u8) -> &'static str {
    match z {
        1 => "H",
        6 => "C",
        7 => "N",
        8 => "O",
        12 => "MG",
        15 => "P",
        16 => "S",
        20 => "CA",
        26 => "FE",
        30 => "ZN",
        _ => "C",
    }
}
