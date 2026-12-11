//! Dual-entrypoint machine-first documentation (`tmv_help` & `tmv://docs/*` MCP resources)
//! generated from the exact same `contract/` single source of truth.
//!
//! Hard budget: every `tmv_help` page stays <= 600 tokens!

use anyhow::{bail, Result};
use serde_json::{json, Value};

use super::{all_ops, find_op, tool_definitions_for_profile, ErrorCode, Profile};

const CONVENTIONS_DOC: &str = r#"# TifMrcView Physical & Coordinate Conventions
- Voxel index order: X fastest (`idx = (z * ny + y) * nx + x`), right-handed `(x, y, z)`.
- Physical center of voxel `(i, j, k)`: `origin_a + (roi_origin + [i, j, k]) * voxel_size_a` in Å (WebGL display pixels add `+0.5` only in display space; block-binned voxel `j` centers at `b + f*j + (f-1)/2`).
- ROI boxes: half-open 0-based `[x0, y0, z0, x1, y1, z1]` (`0 <= x0 < x1 <= nx`).
- Contrast polarity: Cryo-EM biological density is DARK (more negative) by default; pass `bright: true` for inverted/positive density.
- Tilt angle sign: IMOD convention (positive tilt rotates +X toward -Z around Y tilt axis).
- `y_slope`: lamella plane slope in Z-sections per Y-row (`dz/dy`, dimensionless).
- Missing-wedge FFT QC: `tmv_view(preset="audit"|"fft")` maps `log10(power)` linearly across fixed 5 decades `[L-5, L]` with Nyquist circle and ±60° wedge guides.
- Half-map FSC: ONLY genuine independent splits (`true_tilt_split`, `true_movie_frame_split`, `manual_half_files`) are valid; `z_interleaved` & `adjacent_slice_shift` pseudo-halves are rejected (`E_PSEUDO_HALVES`).
- Provenance sidecar: `<artifact>.tmv-meta.json` (distinct from CLI `<input>.tmv.json`). Manual `.labels.tif` stacks are never silently overwritten."#;

const PROFILES_DOC: &str = r#"# MCP Startup Profiles (`tmv mcp --profile <name>` or `TMV_MCP_PROFILE`)
Tool list is constant per session (`listChanged: false`) to preserve LLM prompt KV-cache.
- `l1` (12 tools, <=2.0k tok): Autopilot one-click workflows (`tmv_tomo`, `tmv_denoise`, `tmv_autoseg`, `tmv_dock`, `tmv_sta`, `tmv_spa`, `tmv_figure`); zero overrides.
- `standard` (15 tools, <=2.8k tok, default): L1 + small closed `tune` knobs + EXPERT L3 gateway (`tmv_ops`, `tmv_op`, `tmv_pipeline`).
- `l2` (28 tools, <=12.5k tok): Full closed typed DTOs across all domain workflows (incl. `tmv_dock` manifold/curvature filters) + L3.
- `legacy` (21 tools): Frozen 19 historical tool schemas + `tmv_view` + `tmv_job`.
- `l3-native` (~66 tools, <=24k tok): `l2` + statically projected `tmv_op_*` tools.
Security flags: `--root <dir>` (repeatable write ceiling), `--workspace <dir>` (`.tmv/jobs` & `.tmv/scratch`)."#;

const INDEX_DOC: &str = r#"# TifMrcView Pro MCP Help Index
Call `tmv_help({ topic })` or read `tmv://docs/<topic>`:
- `conventions`: Coordinate frames, half-open ROI, dark polarity, `y_slope`, 5-decade FFT, FSC rules.
- `profiles`: L1 / standard / L2 / legacy / l3-native selection & `--root`/`--workspace` flags.
- `script_api`: Machine-generated `TMS-1` sandboxed recipe language & 3D object/surface operator reference.
- `tool/<name>`: Compact schema & usage for any tool (e.g. `tool/tmv_dock`, `tool/tmv_tomo`).
- `op/<id>`: Full port types, execution class & memory formula for any L3 op (e.g. `op/seg.sheetness`).
- `flag/<code>`: Meaning & remediation for diagnostic flags (`F_LAMELLA_TILT`, `F_Z_CLIPPED`, `F_OOD_MEMBRANE`, `F_DUAL_REG_WEAK`, `F_PSEUDO_HALVES`).
- `error/<code>`: Recovery guide for error codes (`E_TYPE_MISMATCH`, `E_FRAME_MISMATCH`, `E_OVERWRITE_PROTECTED`, `E_MEMORY_BUDGET`, `E_PSEUDO_HALVES`).
- `recipe/<name>`: End-to-end patterns (`lamella_audit`, `resin_seg_dag`, `dual_axis_repair`, `halfmap_fsc`, `domain_training`, `docking`, `docking_custom_dag`, `filament_custom_dsl`)."#;

pub fn help_page(topic: Option<&str>, profile: Profile) -> Result<Value> {
    let t = topic.unwrap_or("index").trim();
    let (resolved, body) = render_topic(t, profile)?;
    Ok(json!({
        "ok": true,
        "topic": resolved,
        "profile": profile.as_str(),
        "content": body
    }))
}

pub fn render_topic(topic: &str, profile: Profile) -> Result<(String, String)> {
    let norm = topic.trim().trim_start_matches("tmv://docs/").trim_matches('/');
    if norm.is_empty() || norm == "index" {
        return Ok(("index".into(), INDEX_DOC.into()));
    }
    if norm == "conventions" {
        return Ok(("conventions".into(), CONVENTIONS_DOC.into()));
    }
    if norm == "profiles" {
        return Ok(("profiles".into(), PROFILES_DOC.into()));
    }
    if norm == "script_api" || norm == "script" {
        let doc = crate::script::render_script_api_docs();
        return Ok(("script_api".into(), serde_json::to_string(&doc)?));
    }
    if norm == "system" {
        let mem = crate::artifacts::SystemMemory::detect();
        let body = format!(
            "# Runtime System Summary (No GPU Init in MCP Server)\n- tmv_version: {}\n- profile: {}\n- cpu_threads: {}\n- total_ram_gib: {:.1}\n- unified_memory: {}\n- safe_host_budget_gib: {:.1}\n- safe_gpu_budget_gib: {:.1}\n- gpu_probe: deferred to isolated worker (`tmv_info` / `tmv_job`)",
            crate::cli::VERSION,
            profile.as_str(),
            rayon::current_num_threads(),
            mem.total_ram_bytes as f64 / (1u64 << 30) as f64,
            mem.unified_memory,
            mem.safe_host_budget_bytes as f64 / (1u64 << 30) as f64,
            mem.safe_gpu_budget_bytes as f64 / (1u64 << 30) as f64,
        );
        return Ok(("system".into(), body));
    }
    if let Some(tname) = norm.strip_prefix("tool/") {
        // Look up in L2 so help works even when advising upgrade from L1.
        let tools = tool_definitions_for_profile(Profile::L2);
        let Some(tool) = tools.iter().find(|x| x["name"].as_str() == Some(tname)) else {
            bail!("E_INVALID_ARGS: unknown help topic `tool/{tname}`");
        };
        let props: Vec<String> = tool["inputSchema"]["properties"]
            .as_object()
            .map(|m| m.keys().cloned().collect())
            .unwrap_or_default();
        let req: Vec<String> = tool["inputSchema"]["required"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
            .unwrap_or_default();
        let body = format!(
            "# Tool `{tname}`\n{}\n- Required: [{}]\n- Parameters: [{}]\n- Notes: Strict closed schema (`additionalProperties: false`). Heavy calls execute in isolated `tmv job-worker` subprocesses.",
            tool["description"].as_str().unwrap_or(""),
            req.join(", "),
            props.join(", ")
        );
        return Ok((format!("tool/{tname}"), body));
    }
    if let Some(op_id) = norm.strip_prefix("op/") {
        let Some(op) = find_op(op_id) else {
            bail!("E_INVALID_ARGS: unknown operator `{op_id}`; call `tmv_ops` to search");
        };
        let ins: Vec<String> = op
            .inputs
            .iter()
            .map(|p| format!("{}: {} ({})", p.name, p.port_type.as_str(), p.description))
            .collect();
        let outs: Vec<String> = op
            .outputs
            .iter()
            .map(|p| format!("{}: {} ({})", p.name, p.port_type.as_str(), p.description))
            .collect();
        let body = format!(
            "# L3 Operator `{}`\n{}\n- Category: {} | ExecClass: {} | GPU: {}\n- Peak memory formula: {} B/voxel + {} MiB host, {} MiB GPU\n- Inputs: {}\n- Outputs: {}\n- Params: {}",
            op.id,
            op.summary,
            op.category,
            op.exec_class.as_str(),
            op.needs_gpu,
            op.host_bytes_per_voxel,
            op.host_fixed_bytes >> 20,
            op.gpu_peak_bytes >> 20,
            if ins.is_empty() { "none".into() } else { ins.join("; ") },
            outs.join("; "),
            op.params_hint,
        );
        return Ok((format!("op/{op_id}"), body));
    }
    if let Some(flag) = norm.strip_prefix("flag/") {
        let body = match flag {
            "F_LAMELLA_TILT" => "# Flag `F_LAMELLA_TILT`\nFitted specimen mid-plane tilts >= 6 deg. Inspect via `tmv_view(preset=\"audit\")`, measure exact slope via `tmv_op(op=\"geometry.plane\")`, then either level via `geometry.level` or re-reconstruct with `recon.y_slope` in L2 `tmv_tomo`.",
            "F_Z_CLIPPED" => "# Flag `F_Z_CLIPPED`\nSpecimen density touches Z volume boundary. Increase `recon.thickness` or shift `recon.z_offset` in L2 `tmv_tomo` and re-check with `tmv_view(preset=\"audit\")`.",
            "F_OOD_MEMBRANE" => "# Flag `F_OOD_MEMBRANE`\nNeural membrane detector fell back to 3D Hessian sheetness due to out-of-domain contrast (e.g. heavy-metal resin). Retry with `specimen_profile: \"resin\"`, train a 37-ch 3D Forest (`tmv_seg_learn`), compose an L3 `tmv_pipeline` (`seg.sheetness -> seg.score_to_logodds -> seg.cut_unary`), or follow `tmv_help(topic=\"recipe/domain_training\")` to source specimen-matched CC0/CC-BY training data.",
            "F_DUAL_REG_WEAK" => "# Flag `F_DUAL_REG_WEAK`\nDual-axis A/B registration score was below safe merge threshold; single-axis A and B tomograms were preserved unmerged. Compare via `tmv_view(preset=\"compare\")` and refine via `dual.register` -> `dual.warp` -> `dual.combine`.",
            "F_PSEUDO_HALVES" => "# Flag `F_PSEUDO_HALVES`\nSelf-supervised denoising used single-volume Z-interleaved or adjacent-shift pseudo-halves. Visual SNR improves, but FSC resolution metrics are invalid until genuine split-tilt or split-frame halves are provided.",
            _ => bail!("E_INVALID_ARGS: unknown flag `{flag}`"),
        };
        return Ok((format!("flag/{flag}"), body.into()));
    }
    if let Some(code) = norm.strip_prefix("error/") {
        let ec = ErrorCode::from_message(code);
        let body = format!(
            "# Error `{}`\n{}\nUse `tmv_help(topic=\"conventions\")` or `tmv_ops` for valid schemas and converters.",
            ec.as_str(),
            ec.summary()
        );
        return Ok((format!("error/{}", ec.as_str()), body));
    }
    if let Some(rec) = norm.strip_prefix("recipe/") {
        let body = match rec {
            "lamella_audit" => "# Recipe `lamella_audit`\n1. `tmv_inspect({ path })` -> confirm pixel size & tilt angles.\n2. `tmv_tomo({ input, purpose: \"display\" })` -> wait via `tmv_job`.\n3. `tmv_view({ input: out_mrc, preset: \"audit\" })` -> check XZ tilt, Z clipping, and 5-decade XZ FFT.\n4. If `F_LAMELLA_TILT`/`F_Z_CLIPPED`, adjust `y_slope`/`thickness` in L2 `tmv_tomo`.",
            "resin_seg_dag" => "# Recipe `resin_seg_dag` (L3 `tmv_pipeline`)\nNodes: `n1=vol.crop` -> `n2=seg.sheetness` (`ScoreField`) -> `n3=seg.score_to_logodds` (`LogOdds`) + `n4=seg.edge_weights` (`EdgeCost`) -> `n5=seg.cut_unary` (`Mask`) -> `n6=vol.save_labels` (`.labels.tif` + `.tmv-meta.json`).\nInspect result with `tmv_view({ input, preset: \"overlay\", labels })`.",
            "dual_axis_repair" => "# Recipe `dual_axis_repair`\n1. `tmv_op({ op: \"dual.detect\", input })`.\n2. `tmv_view({ input: axis_a, compare: axis_b, preset: \"compare\" })`.\n3. `tmv_pipeline`: `dual.register` -> `dual.warp` -> `dual.combine` -> `vol.save_mrc` -> `view.sheet(audit)`.",
            "halfmap_fsc" => "# Recipe `halfmap_fsc`\n1. Verify halves come from `true_tilt_split` or `true_movie_frame_split`.\n2. Run `tmv_op({ op: \"qc.fsc_radial\", input: even, input_b: odd, pixel, half_origin: \"true_tilt_split\" })`.\n3. Run `tmv_op({ op: \"qc.fsc_conical\", input: even, input_b: odd, pixel, cone_deg: 20, mode: \"conical_z\", half_origin: \"true_tilt_split\" })` to check Z missing-wedge closure.",
            "domain_training" => "# Recipe `domain_training` (Specimen-Matched Model Adaptation)\nWhen default `TmvSegNet-M` under-recalls a user's specimen, match open `CC0`/`CC-BY-4.0` corpora to the specimen before fine-tuning (never ship Apache-2.0 weights trained on non-commercial `MitoEM`/`CREMI`):\n1. Audit specimen via `tmv_inspect` + `tmv_view(preset=\"audit\")`: check pixel size, Cryo-ET vs resin contrast, raw-WBP vs denoised SNR, and target geometry.\n2. Match permissive datasets:\n   - General Cryo-ET organelles: Zenodo `15089686` (CC-BY-4.0) + CZI CryoET Data Portal `DS 10010` (organellar GT, CC0) + `DS 10301/10302` (*Chlamydomonas* lamellae).\n   - Tubular / densely packed plasma membranes (intestinal microvilli, axons, filopodia): CZI `DS 10512`/`DS 10515` (neuronal axons, 10.8 A/px, CC0) + `DS 10155`/`10226`/`10281` (high-curvature bacterial GT).\n   - Actin / cytoskeletal bundles: CZI `DS 10002` (manual actin GT, CC0) + user-tomogram bootstrapping via `tmv_seg_learn`.\n   - Room-temp heavy-metal resin sections: HHMI Janelia OpenOrganelle (CC-BY-4.0).\n3. Data hygiene: on partial CZI masks set `1=membrane surface`, `0=2-6 vox outer halo + annotated non-membranes`, `2=IGNORE` elsewhere so unlabeled organelles never become false negatives. Lock held-out specimen groups (`--val-names`), warm-start `segnet_train --v2`, and verify overlays via `tmv_view(preset=\"overlay\")`.",
            "docking" => "# Recipe `docking` (Universal Cryo-EM/ET Docking & Back-Mapping)\n1. Audit volume via `tmv_inspect`: confirm calibrated pixel size (Å/px) and separate linear `input` (raw WBP / SPA / STA) from optional dewedged `proposal_map`.\n2. Obtain atomic PDB/mmCIF externally (RCSB / AlphaFold); `tmv_dock` auto-detects AlphaFold pLDDT and trims `<50` (never treats pLDDT as B-factor).\n3. Segment geometry via `tmv_autoseg` when docking to membranes/filaments, then map ANY specimen to 4 universal domains:\n   - `surface` (+ `side: inside|outside|toward_layer|away_from_layer|both`, numeric `k1_min_inv_nm` for cristae ridges / vesicles, `distance_range_a` for lateral bridges).\n   - `track` (F-actin, microtubules, fibrils; detects `is_bundle` on coarse tomograms).\n   - `anchor` (`at_a: [x,y,z]` or `anchors_file` JSON for NPC pores, clefts, custom landmarks).\n   - `free` (whole volume / ROI ribosomes, proteasomes, SPA/STA maps).\n4. Run `tmv_dock` (`dry_run: true` first to inspect pre-data `feasibility` & `N_eff`), then audit with `tmv_view(input, preset=\"dock\", dock=out_json)`.\n5. Self-correct using BOTH `dockQc` numbers (`sideScoreDelta`, `topWallLeakage`, `topMembranePenetration`) and PNG. If `outcome == schematic_placement_only` (e.g. <200 kDa @ 25-35 Å), export `out_sta_csv` and escalate to `tmv_sta` (respecting `needs_choice`), then dock into STA average and render via `tmv_figure(dock=...)`.",
            "docking_custom_dag" => "# Recipe `docking_custom_dag` (Bespoke Long-Tail Specimen Workflows)\nWhen the minimalist UI lacks a custom biological filter, compose L2 `tmv_dock` + `tmv_view(preset=\"dock\")`:\n- **Cristae-ridge ATP synthase**: `domain.kind=\"surface\"`, `k1_min_inv_nm=0.04`, `symmetry=\"C2\"`, `multiplicity=\"many\"`; check `sideScoreDelta` to verify matrix vs intermembrane side.\n- **Nuclear pore (NPC) or cleft bridges**: compute pore/cleft centers externally -> save `anchors.json` (`[{id, posA, axis, radiusA}]`) -> pass `domain.kind=\"anchor\", anchors_file=\"anchors.json\"`.\n- **Microvillus lateral bridges (Myosin-1a)**: `domain.kind=\"surface\", side=\"toward_layer\", reference_layer=\"filament\", distance_range_a=[0,150]`, export `out_sta_csv` for STA.\n- **Epistemic rule**: After inspecting `tmv_view(dock)` and editing parameters on the SAME map, report the rerun as exploratory until confirmed on a held-out half-map or independent tomogram.",
            "filament_custom_dsl" => "# Recipe `filament_custom_dsl` (Pillar 0-3 Filament Pyramid, 1-DOF Bridging, Three-State Anchoring & Sandboxed DSL)\n1. Static dry-run any formula before touching voxels: `tmv_op({ op: \"expr.check\", expr: \"inside_nm >= 20nm && local_nematic_order >= 0.4 && verified_z >= 6.0sd\" })` (units: `nm`, `ang`, `deg`, `rad`, `sd`; rejects `A` & `vox`).\n2. Compose zero-I/O L3 `tmv_pipeline`:\n   - `n1=fil.pyramid_detect` -> `tracks` (`TrackSet`), `verify` (`VerifyField`, unforgeable).\n   - `n2=fil.bridge(tracks, verify)` -> `graph` (`FilamentGraph`: immutable `Detected` + `VerifiedGap` + Arp2/3 `JunctionRecord`).\n   - `n3=geom.tube_lumen(mask)` (or `geom.shell` / `geom.region`) -> three-state `AnchorRegion {Inside, Unknown, Outside}`.\n   - `n4=fil.measure(graph, region)` -> `table` (`TrackTable`).\n   - `n5=track.filter(table, expr)` (or `fil.select`) -> `seed` (`TrackSelection`).\n   - `n6=fil.reach(graph, table, seed, max_hops=2, max_outside_nm=220)` -> `selection`.\n   - `n7=fil.rasterize(graph, selection, prov=\"all_verified\")` -> `vol.save_labels`.\n3. Provenance: `vol.expr` taints downstream tracks as `UserDerived`; STA/docking consume strictly `Canonical` `PointProv::Detected` `SingleFilament` segments.",
            _ => bail!("E_INVALID_ARGS: unknown recipe `{rec}` (available: lamella_audit, resin_seg_dag, dual_axis_repair, halfmap_fsc, domain_training, docking, docking_custom_dag, filament_custom_dsl)"),
        };
        return Ok((format!("recipe/{rec}"), body.into()));
    }
    bail!("E_INVALID_ARGS: unknown help topic `{norm}`; call `tmv_help()` for index")
}

/// Static MCP `resources/list` entries for `tmv://docs/*`.
pub fn list_doc_resources() -> Vec<Value> {
    vec![
        json!({ "uri": "tmv://docs/index", "name": "MCP Help Index", "mimeType": "text/markdown" }),
        json!({ "uri": "tmv://docs/conventions", "name": "Physical & Coordinate Conventions", "mimeType": "text/markdown" }),
        json!({ "uri": "tmv://docs/profiles", "name": "3-Tier MCP Profiles", "mimeType": "text/markdown" }),
        json!({ "uri": "tmv://docs/system", "name": "System Memory & Runtime Summary", "mimeType": "text/markdown" }),
        json!({ "uri": "tmv://docs/recipe/lamella_audit", "name": "Recipe: Lamella Audit", "mimeType": "text/markdown" }),
        json!({ "uri": "tmv://docs/recipe/resin_seg_dag", "name": "Recipe: Resin Segmentation DAG", "mimeType": "text/markdown" }),
        json!({ "uri": "tmv://docs/recipe/dual_axis_repair", "name": "Recipe: Dual-Axis Repair", "mimeType": "text/markdown" }),
        json!({ "uri": "tmv://docs/recipe/halfmap_fsc", "name": "Recipe: Half-Map Conical FSC", "mimeType": "text/markdown" }),
        json!({ "uri": "tmv://docs/recipe/domain_training", "name": "Recipe: Specimen-Matched Domain Training", "mimeType": "text/markdown" }),
        json!({ "uri": "tmv://docs/recipe/docking", "name": "Recipe: Universal Automated Docking", "mimeType": "text/markdown" }),
        json!({ "uri": "tmv://docs/recipe/docking_custom_dag", "name": "Recipe: Bespoke Docking & Custom Anchors", "mimeType": "text/markdown" }),
        json!({ "uri": "tmv://docs/recipe/filament_custom_dsl", "name": "Recipe: Filament Pyramid, Bridging & Sandboxed DSL", "mimeType": "text/markdown" }),
    ]
}

pub fn read_doc_resource(uri: &str, profile: Profile) -> Result<(String, String)> {
    let topic = uri
        .strip_prefix("tmv://docs/")
        .ok_or_else(|| anyhow::anyhow!("E_INVALID_ARGS: unsupported doc URI `{uri}`"))?;
    let (_resolved, text) = render_topic(topic, profile)?;
    Ok(("text/markdown".into(), text))
}

/// Generates complete reference Markdown (`docs/mcp.md`) directly from the `contract/` source of truth.
pub fn render_mcp_markdown() -> String {
    let mut s = String::new();
    s.push_str("# TifMrcView Pro (`tmv`) 3-Tier Agent-First MCP Reference\n\n");
    s.push_str("> Auto-generated from `src-tauri/src/contract/` — single source of truth.\n\n");
    s.push_str(PROFILES_DOC);
    s.push_str("\n\n");
    s.push_str(CONVENTIONS_DOC);
    s.push_str("\n\n");
    if let Ok((_, dom)) = render_topic("recipe/domain_training", Profile::Standard) {
        s.push_str(&dom);
        s.push_str("\n\n");
    }
    s.push_str("## Tools by Profile\n\n");
    for prof in [Profile::L1, Profile::Standard, Profile::L2, Profile::Legacy] {
        let tools = tool_definitions_for_profile(prof);
        s.push_str(&format!("### Profile `{}` ({} tools)\n\n", prof.as_str(), tools.len()));
        s.push_str("| Tool | Description |\n|---|---|\n");
        for t in &tools {
            let name = t["name"].as_str().unwrap_or("");
            let desc = t["description"].as_str().unwrap_or("").replace('|', "\\|");
            s.push_str(&format!("| `{name}` | {desc} |\n"));
        }
        s.push('\n');
    }
    s.push_str("## L3 Operator Catalog\n\n| Op ID | ExecClass | GPU | Inputs | Outputs | Summary |\n|---|---|---|---|---|---|\n");
    for op in all_ops() {
        let ins: Vec<String> = op.inputs.iter().map(|p| format!("`{}:{}`", p.name, p.port_type.as_str())).collect();
        let outs: Vec<String> = op.outputs.iter().map(|p| format!("`{}:{}`", p.name, p.port_type.as_str())).collect();
        s.push_str(&format!(
            "| `{}` | `{}` | {} | {} | {} | {} |\n",
            op.id,
            op.exec_class.as_str(),
            if op.needs_gpu { "yes" } else { "no" },
            if ins.is_empty() { "-" .into() } else { ins.join(", ") },
            outs.join(", "),
            op.summary.replace('|', "\\|"),
        ));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::estimate_tokens;

    #[test]
    fn help_pages_stay_within_600_token_budget() {
        for topic in [
            "index",
            "conventions",
            "profiles",
            "system",
            "tool/tmv_tomo",
            "op/seg.sheetness",
            "op/seg.cut_unary",
            "flag/F_LAMELLA_TILT",
            "error/E_TYPE_MISMATCH",
            "recipe/resin_seg_dag",
            "recipe/domain_training",
            "recipe/docking",
            "recipe/docking_custom_dag",
            "recipe/filament_custom_dsl",
        ] {
            let (_, body) = render_topic(topic, Profile::Standard).unwrap();
            let toks = estimate_tokens(&body);
            assert!(toks <= 600, "help topic `{topic}` was {toks} tokens > 600");
        }
    }
}
