//! Static DAG validator (node/edge limits, acyclicity, port types, unified-memory budget)
//! and topological zero-I/O executor with consumer refcount dropping & scratch spill.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::ops_exec::{execute_operator, PortMap};
use super::types::SlotValue;
use crate::artifacts::{memory::check_budget, SystemMemory, WritePolicy};
use crate::autoseg::bridge::EvidenceLineage;
use crate::contract::{find_op, OpSpec};

pub const MAX_NODES: usize = 32;
pub const MAX_EDGES: usize = 64;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PipelineNode {
    pub id: String,
    pub op: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_b: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub labels: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub out: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub roi: Option<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pixel: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sigma_nm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub iterations: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cone_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bin: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bright: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub half_origin: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expr: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expr_schema: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_dtype: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nan_policy: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lo_nm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hi_nm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relation: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_hops: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_outside_nm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prov: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe_sha: Option<String>,
    /// JSON object or JSON-encoded string mapping script input alias -> authorized file path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub named_inputs: Option<Value>,
    /// JSON object or JSON-encoded string of TMS-1 `params(...)` overrides.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PipelineEdge {
    pub from_node: String,
    pub from_port: String,
    pub to_node: String,
    pub to_port: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PipelineSpec {
    #[serde(default)]
    pub name: Option<String>,
    pub nodes: Vec<PipelineNode>,
    #[serde(default)]
    pub edges: Vec<PipelineEdge>,
    #[serde(default)]
    pub dry_run: bool,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DagPlan {
    pub order: Vec<String>,
    pub estimated_voxels: u64,
    pub peak_host_bytes: u64,
    pub peak_gpu_bytes: u64,
    pub unified_memory: bool,
    pub admitted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suggestion: Option<String>,
}

/// Statically validates a DAG BEFORE allocating a single voxel:
/// 1. Node/edge limits (<=32 / <=64), unique IDs, known operators.
/// 2. Acyclicity via Kahn topological sort.
/// 3. Strict port existence & `PortType` equality on EVERY edge (`ScoreField != LogOdds`!).
/// 4. Unified-memory peak budget estimation.
pub fn validate_pipeline(spec: &PipelineSpec) -> Result<DagPlan> {
    if spec.nodes.is_empty() {
        bail!("E_PIPELINE_INVALID: pipeline must contain at least 1 node");
    }
    if spec.nodes.len() > MAX_NODES {
        bail!("E_PIPELINE_INVALID: pipeline has {} nodes (max {MAX_NODES})", spec.nodes.len());
    }
    if spec.edges.len() > MAX_EDGES {
        bail!("E_PIPELINE_INVALID: pipeline has {} edges (max {MAX_EDGES})", spec.edges.len());
    }

    let mut op_by_id: HashMap<&str, (&PipelineNode, &'static OpSpec)> = HashMap::new();
    for node in &spec.nodes {
        if node.id.trim().is_empty() {
            bail!("E_PIPELINE_INVALID: node id must not be empty");
        }
        let Some(op) = find_op(&node.op) else {
            bail!("E_PIPELINE_INVALID: unknown operator `{}` on node `{}`", node.op, node.id);
        };
        if op_by_id.insert(node.id.as_str(), (node, op)).is_some() {
            bail!("E_PIPELINE_INVALID: duplicate node id `{}`", node.id);
        }
    }

    // Build adjacency & check strict port types on every edge!
    let mut indeg: HashMap<&str, usize> = spec.nodes.iter().map(|n| (n.id.as_str(), 0)).collect();
    let mut adj: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut wired_inputs: HashSet<(&str, &str)> = HashSet::new();

    for e in &spec.edges {
        let Some((_, from_op)) = op_by_id.get(e.from_node.as_str()) else {
            bail!("E_PIPELINE_INVALID: edge references unknown from_node `{}`", e.from_node);
        };
        let Some((_, to_op)) = op_by_id.get(e.to_node.as_str()) else {
            bail!("E_PIPELINE_INVALID: edge references unknown to_node `{}`", e.to_node);
        };
        let Some(out_port) = from_op.output_port(&e.from_port) else {
            bail!(
                "E_PIPELINE_INVALID: node `{}` ({}) has no output port `{}`",
                e.from_node,
                from_op.id,
                e.from_port
            );
        };
        let dynamic_script_in = to_op.id == "script.run" && e.to_port.starts_with("inp.");
        if !dynamic_script_in {
            let Some(in_port) = to_op.input_port(&e.to_port) else {
                bail!(
                    "E_PIPELINE_INVALID: node `{}` ({}) has no input port `{}`",
                    e.to_node,
                    to_op.id,
                    e.to_port
                );
            };
            if out_port.port_type != in_port.port_type {
                let hint = if out_port.port_type == crate::contract::PortType::ScoreFieldF32
                    && in_port.port_type == crate::contract::PortType::LogOddsF32
                {
                    "; insert `seg.score_to_logodds` to calibrate ScoreField -> LogOdds"
                } else {
                    ""
                };
                bail!(
                    "E_TYPE_MISMATCH: edge `{}#{} [{}]` -> `{}#{} [{}]` has incompatible port types{}",
                    e.from_node,
                    e.from_port,
                    out_port.port_type.as_str(),
                    e.to_node,
                    e.to_port,
                    in_port.port_type.as_str(),
                    hint
                );
            }
        }
        if !wired_inputs.insert((e.to_node.as_str(), e.to_port.as_str())) {
            bail!("E_PIPELINE_INVALID: multiple edges target `{}#{}`", e.to_node, e.to_port);
        }
        *indeg.get_mut(e.to_node.as_str()).unwrap() += 1;
        adj.entry(e.from_node.as_str()).or_default().push(e.to_node.as_str());
    }

    // Check required input ports
    for node in &spec.nodes {
        let (_, op) = op_by_id[node.id.as_str()];
        for port in op.inputs {
            if port.required && !wired_inputs.contains(&(node.id.as_str(), port.name)) {
                bail!(
                    "E_PIPELINE_INVALID: node `{}` ({}) missing required input edge `{}` ({})",
                    node.id,
                    op.id,
                    port.name,
                    port.port_type.as_str()
                );
            }
        }
    }

    // Kahn topological sort (cycle detection)
    let mut q: VecDeque<&str> = spec
        .nodes
        .iter()
        .filter(|n| indeg[n.id.as_str()] == 0)
        .map(|n| n.id.as_str())
        .collect();
    let mut order: Vec<String> = Vec::with_capacity(spec.nodes.len());
    while let Some(u) = q.pop_front() {
        order.push(u.to_string());
        if let Some(nbrs) = adj.get(u) {
            for &v in nbrs {
                let d = indeg.get_mut(v).unwrap();
                *d -= 1;
                if *d == 0 {
                    q.push_back(v);
                }
            }
        }
    }
    if order.len() != spec.nodes.len() {
        bail!("E_PIPELINE_INVALID: cycle detected in pipeline DAG");
    }

    // Estimate voxel count from any readable header or ROI box, then compute peak host+GPU demand.
    let est_voxels = estimate_pipeline_voxels(spec);
    let mut peak_host = 0u64;
    let mut peak_gpu = 0u64;
    for id in &order {
        let (_, op) = op_by_id[id.as_str()];
        let (h, g) = op.estimate_peak_bytes(est_voxels);
        peak_host = peak_host.max(h);
        peak_gpu = peak_gpu.max(g);
    }
    let sys = SystemMemory::detect();
    let budget = check_budget(&sys, peak_host, peak_gpu, false, 0, 0);

    Ok(DagPlan {
        order,
        estimated_voxels: est_voxels,
        peak_host_bytes: peak_host,
        peak_gpu_bytes: peak_gpu,
        unified_memory: sys.unified_memory,
        admitted: budget.admitted,
        suggestion: budget.suggestion,
    })
}

fn estimate_pipeline_voxels(spec: &PipelineSpec) -> u64 {
    // Prefer an explicit ROI size if a crop node restricts the working volume.
    let mut min_roi: Option<u64> = None;
    let mut max_header: u64 = 0;
    for n in &spec.nodes {
        if let Some(roi) = &n.roi {
            if roi.len() == 6 && roi[3] > roi[0] && roi[4] > roi[1] && roi[5] > roi[2] {
                let v = (roi[3] - roi[0]) as u64 * (roi[4] - roi[1]) as u64 * (roi[5] - roi[2]) as u64;
                min_roi = Some(min_roi.map_or(v, |m| m.min(v)));
            }
        }
        if let Some(inp) = n.input.as_deref() {
            if Path::new(inp).is_file() {
                if let Ok(img) = crate::tomo::pipeline::open(inp) {
                    let info = img.info();
                    let v = info.width as u64 * info.height as u64 * info.size_z.max(1) as u64;
                    max_header = max_header.max(v);
                }
            }
        }
    }
    if let Some(r) = min_roi {
        r
    } else if max_header > 0 {
        max_header
    } else {
        128 * 128 * 64
    }
}

/// Runs a single L3 operator JSON request (`tmv_op`).
pub fn exec_single_op_json(
    payload: &Value,
    policy: &WritePolicy,
    emit: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<Value> {
    let op = payload
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("E_INVALID_ARGS: missing `op`"))?;
    let dry_run = payload.get("dry_run").and_then(Value::as_bool).unwrap_or(false);
    let mut node: PipelineNode = serde_json::from_value(json!({
        "id": "n0",
        "op": op,
        "input": payload.get("input"),
        "input_b": payload.get("input_b"),
        "labels": payload.get("labels"),
        "out": payload.get("out"),
        "roi": payload.get("roi"),
        "pixel": payload.get("pixel"),
        "sigma_nm": payload.get("sigma_nm"),
        "threshold": payload.get("threshold"),
        "iterations": payload.get("iterations"),
        "cone_deg": payload.get("cone_deg"),
        "bin": payload.get("bin"),
        "bright": payload.get("bright"),
        "mode": payload.get("mode"),
        "half_origin": payload.get("half_origin"),
        "expr": payload.get("expr"),
        "expr_schema": payload.get("expr_schema"),
        "out_dtype": payload.get("out_dtype"),
        "nan_policy": payload.get("nan_policy"),
        "lo_nm": payload.get("lo_nm"),
        "hi_nm": payload.get("hi_nm"),
        "relation": payload.get("relation"),
        "max_hops": payload.get("max_hops"),
        "max_outside_nm": payload.get("max_outside_nm"),
        "prov": payload.get("prov"),
        "recipe": payload.get("recipe"),
        "recipe_sha": payload.get("recipe_sha"),
        "named_inputs": payload.get("named_inputs"),
        "params": payload.get("params"),
    }))?;
    node.id = "n0".into();

    let spec = PipelineSpec {
        name: Some(format!("single:{op}")),
        nodes: vec![node],
        edges: vec![],
        dry_run,
    };
    exec_pipeline(&spec, policy, emit)
}

/// Parses and runs a full `tmv_pipeline` JSON payload.
pub fn exec_pipeline_json(
    payload: &Value,
    policy: &WritePolicy,
    emit: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<Value> {
    let spec: PipelineSpec = serde_json::from_value(payload.clone())
        .map_err(|e| anyhow!("E_INVALID_ARGS: invalid pipeline spec: {e}"))?;
    exec_pipeline(&spec, policy, emit)
}

/// Executes a statically validated DAG with consumer refcount release & scratch spill.
pub fn exec_pipeline(
    spec: &PipelineSpec,
    policy: &WritePolicy,
    emit: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<Value> {
    let t0 = Instant::now();
    let plan = validate_pipeline(spec)?;
    if !plan.admitted {
        bail!(
            "E_MEMORY_BUDGET: {}",
            plan.suggestion.as_deref().unwrap_or("pipeline exceeds safe memory ceiling")
        );
    }
    if spec.dry_run {
        // Pure read-only TMS-1 static recipe check (<= 20 ms, zero disk writes!)
        let mut script_checks = serde_json::Map::new();
        for node in &spec.nodes {
            if node.op == "script.run" {
                let src = crate::script::runtime::load_recipe_source(
                    node.recipe.as_deref(),
                    node.recipe_sha.as_deref(),
                    policy,
                )?;
                let params_val = parse_opt_json_map(node.params.as_ref())?;
                let check = crate::script::check_recipe(&src, params_val.as_ref())
                    .map_err(|d| anyhow!("{d}"))?;
                script_checks.insert(node.id.clone(), serde_json::to_value(&check)?);
            }
        }
        return Ok(json!({
            "ok": true,
            "dryRun": true,
            "name": spec.name,
            "plan": plan,
            "nodeCount": spec.nodes.len(),
            "edgeCount": spec.edges.len(),
            "scriptChecks": script_checks,
        }));
    }

    let node_map: HashMap<&str, &PipelineNode> =
        spec.nodes.iter().map(|n| (n.id.as_str(), n)).collect();

    // Consumer refcount per `(from_node, from_port)` so buffers are dropped immediately after last use!
    let mut refcount: HashMap<(String, String), usize> = HashMap::new();
    for e in &spec.edges {
        *refcount
            .entry((e.from_node.clone(), e.from_port.clone()))
            .or_insert(0) += 1;
    }

    let scratch_dir = policy
        .state_dir()
        .join("scratch")
        .join(format!("dag-{}", std::process::id()));
    let sys = SystemMemory::detect();
    let spill_threshold = sys.safe_host_budget_bytes / 2;

    let mut live_slots: HashMap<(String, String), SlotValue> = HashMap::new();
    let mut tainted_slots: HashSet<(String, String)> = HashSet::new();
    let mut node_reports: serde_json::Map<String, Value> = serde_json::Map::new();
    let mut inline_png: Option<Value> = None;
    let mut spilled_bytes_total = 0u64;
    let spec_val = serde_json::to_value(spec)?;
    let total = plan.order.len();

    for (idx, node_id) in plan.order.iter().enumerate() {
        let node = node_map[node_id.as_str()];
        emit(&format!("dag {}/{}: {} ({})", idx + 1, total, node.id, node.op), idx, total);

        // Gather input ports for this node & track end-to-end UserDerived taint propagation.
        let mut node_inputs: PortMap = HashMap::new();
        let mut consumed_keys: Vec<(String, String)> = Vec::new();
        let mut input_tainted = node.op == "vol.expr" || node.op == "script.run";
        for e in &spec.edges {
            if e.to_node == *node_id {
                let key = (e.from_node.clone(), e.from_port.clone());
                if tainted_slots.contains(&key) {
                    input_tainted = true;
                }
                if let Some(val) = live_slots.get(&key) {
                    node_inputs.insert(e.to_port.clone(), val.clone());
                    consumed_keys.push(key);
                }
            }
        }

        let mut outputs = execute_operator(node, &node_inputs, policy, Some(&spec_val))?;
        if input_tainted {
            for (pname, slot) in outputs.iter_mut() {
                tainted_slots.insert((node.id.clone(), pname.clone()));
                match slot {
                    SlotValue::VerifyField { lineage, .. } => {
                        *lineage = EvidenceLineage::UserDerived;
                    }
                    SlotValue::TrackSet { lineage, .. } => {
                        *lineage = EvidenceLineage::UserDerived;
                    }
                    SlotValue::FilamentGraph(g) => {
                        let mut cloned = (**g).clone();
                        cloned.lineage = EvidenceLineage::UserDerived;
                        *g = std::sync::Arc::new(cloned);
                    }
                    _ => {}
                }
            }
        }

        // Decrement refcounts & drop finished intermediates immediately!
        for key in consumed_keys {
            if let Some(rc) = refcount.get_mut(&key) {
                *rc = rc.saturating_sub(1);
                if *rc == 0 {
                    if let Some(removed) = live_slots.remove(&key) {
                        removed.cleanup();
                    }
                }
            }
        }

        // Store newly produced slots (or record terminal Json/Png summaries).
        let mut summary = serde_json::Map::new();
        for (port_name, slot) in outputs {
            let needed_downstream = refcount.get(&(node.id.clone(), port_name.clone())).copied().unwrap_or(0) > 0;
            match &slot {
                SlotValue::Json(v) => {
                    summary.insert(port_name.clone(), v.clone());
                }
                SlotValue::Png { bytes, width, height, saved_path, metrics } => {
                    summary.insert(
                        port_name.clone(),
                        json!({ "widthPx": width, "heightPx": height, "pngBytes": bytes.len(), "savedPath": saved_path }),
                    );
                    if !bytes.is_empty() {
                        inline_png = Some(json!({
                            "pngBase64": base64::Engine::encode(&base64::engine::general_purpose::STANDARD, bytes),
                            "widthPx": width,
                            "heightPx": height,
                            "savedPath": saved_path,
                            "metrics": metrics,
                        }));
                    }
                }
                SlotValue::Volume { frame, .. }
                | SlotValue::ScoreField { frame, .. }
                | SlotValue::LogOdds { frame, .. }
                | SlotValue::EdgeCost { frame, .. }
                | SlotValue::Labels { frame, .. }
                | SlotValue::Mask { frame, .. }
                | SlotValue::VerifyField { frame, .. }
                | SlotValue::AxisFieldU8 { frame, .. } => {
                    summary.insert(
                        port_name.clone(),
                        json!({ "type": slot.port_type().as_str(), "dims": frame.dims }),
                    );
                }
                SlotValue::TrackSet { tracks, lineage, .. } => {
                    summary.insert(
                        port_name.clone(),
                        json!({ "type": "TrackSet", "tracks": tracks.len(), "lineage": lineage }),
                    );
                }
                SlotValue::FilamentGraph(g) => {
                    let n_ver = g.verified_bridges().count();
                    summary.insert(
                        port_name.clone(),
                        json!({
                            "type": "FilamentGraph",
                            "tracks": g.tracks.len(),
                            "verifiedBridges": n_ver,
                            "junctions": g.junctions.len(),
                            "lineage": g.lineage,
                        }),
                    );
                }
                SlotValue::AnchorRegion(r) => {
                    summary.insert(
                        port_name.clone(),
                        json!({
                            "type": "AnchorRegion",
                            "engine": r.construction.engine,
                            "insideVoxels": r.construction.inside_voxels,
                            "unknownVoxels": r.construction.unknown_voxels,
                        }),
                    );
                }
                SlotValue::TrackTable(t) => {
                    summary.insert(
                        port_name.clone(),
                        json!({ "type": "TrackTable", "rows": t.rows.len() }),
                    );
                }
                SlotValue::TrackSelection(s) => {
                    summary.insert(
                        port_name.clone(),
                        json!({ "type": "TrackSelection", "selected": s.selected_ids.len() }),
                    );
                }
                SlotValue::ObjectMap(o) => {
                    summary.insert(
                        port_name.clone(),
                        json!({ "type": "ObjectMap", "nObjects": o.n_objects, "dims": o.dims }),
                    );
                }
                SlotValue::ObjTable(t) => {
                    summary.insert(
                        port_name.clone(),
                        json!({ "type": "ObjTable", "nRows": t.n_rows, "cols": t.columns.len() }),
                    );
                }
                SlotValue::SurfelSet(s) => {
                    summary.insert(
                        port_name.clone(),
                        json!({ "type": "SurfelSet", "nSurfels": s.surfels.len(), "runs": s.run_diags.len() }),
                    );
                }
            }
            if needed_downstream {
                live_slots.insert((node.id.clone(), port_name), slot);
            } else {
                slot.cleanup();
            }
        }
        node_reports.insert(node.id.clone(), Value::Object(summary));

        // Spill inactive resident f32 slots to scratch dir if resident memory exceeds half budget.
        let resident: u64 = live_slots.values().map(SlotValue::resident_bytes).sum();
        if resident > spill_threshold {
            for ((nid, pname), slot) in &mut live_slots {
                if nid != node_id {
                    spilled_bytes_total += slot.spill_if_large(&scratch_dir, &format!("{nid}_{pname}"))?;
                }
            }
        }
    }

    // Clean up any leftover scratch files.
    for (_, slot) in live_slots {
        slot.cleanup();
    }
    let _ = std::fs::remove_dir_all(&scratch_dir);

    emit("dag complete", total, total);
    let mut resp = json!({
        "ok": true,
        "name": spec.name,
        "order": plan.order,
        "seconds": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        "spilledBytes": spilled_bytes_total,
        "nodes": Value::Object(node_reports),
    });
    if let Some(png) = inline_png {
        resp["viewImage"] = png;
    }
    Ok(resp)
}

fn parse_opt_json_map(v: Option<&Value>) -> Result<Option<Value>> {
    let Some(v) = v else { return Ok(None); };
    if v.is_null() {
        return Ok(None);
    }
    if let Some(s) = v.as_str() {
        if s.trim().is_empty() {
            return Ok(None);
        }
        let parsed: Value = serde_json::from_str(s)
            .map_err(|e| anyhow!("E_INVALID_ARGS: `params` JSON parse error: {e}"))?;
        return Ok(Some(parsed));
    }
    Ok(Some(v.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_validator_rejects_scorefield_to_logodds_and_cycles() {
        // 1. ScoreField -> LogOdds MUST fail statically with E_TYPE_MISMATCH!
        let bad = PipelineSpec {
            name: Some("bad_wiring".into()),
            nodes: vec![
                PipelineNode { id: "s".into(), op: "seg.sheetness".into(), input: Some("a.mrc".into()), pixel: Some(10.0), ..Default::default() },
                PipelineNode { id: "c".into(), op: "seg.cut_unary".into(), ..Default::default() },
            ],
            edges: vec![PipelineEdge {
                from_node: "s".into(),
                from_port: "score".into(),
                to_node: "c".into(),
                to_port: "log_odds_fg".into(),
            }],
            dry_run: true,
        };
        let err = validate_pipeline(&bad).unwrap_err().to_string();
        assert!(err.contains("E_TYPE_MISMATCH"), "got: {err}");
        assert!(err.contains("seg.score_to_logodds"), "missing converter hint: {err}");

        // 2. Cycle MUST fail statically!
        let cyc = PipelineSpec {
            name: Some("cycle".into()),
            nodes: vec![
                PipelineNode { id: "a".into(), op: "vol.standardize".into(), ..Default::default() },
                PipelineNode { id: "b".into(), op: "vol.standardize".into(), ..Default::default() },
            ],
            edges: vec![
                PipelineEdge { from_node: "a".into(), from_port: "volume".into(), to_node: "b".into(), to_port: "volume".into() },
                PipelineEdge { from_node: "b".into(), from_port: "volume".into(), to_node: "a".into(), to_port: "volume".into() },
            ],
            dry_run: true,
        };
        assert!(validate_pipeline(&cyc).unwrap_err().to_string().contains("cycle"));
    }

    #[test]
    fn six_node_resin_seg_dag_executes_and_replays_from_tmv_meta_json() {
        let tmp = tempfile::tempdir().unwrap();
        let dims = [24, 24, 16];
        let mut vol = vec![0.0f32; dims[0] * dims[1] * dims[2]];
        // Create a dark planar sheet at z = 7..=9
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let is_sheet = (7..=9).contains(&z) && (3..21).contains(&x) && (3..21).contains(&y);
                    vol[(z * dims[1] + y) * dims[0] + x] = if is_sheet { -5.0 } else { 0.5 };
                }
            }
        }
        let in_mrc = tmp.path().join("resin.mrc");
        crate::tomo::output::write_mrc(in_mrc.to_str().unwrap(), &vol, dims, 10.0, false).unwrap();
        let out_lbl = tmp.path().join("resin_seg.labels.tif");
        let pol = WritePolicy::from_startup(vec![tmp.path().to_path_buf()], Some(tmp.path().to_path_buf())).unwrap();

        // 6-node zero-I/O DAG:
        // crop -> sheetness (ScoreField) -> score_to_logodds (LogOdds) + edge_weights (EdgeCost) -> cut_unary (Mask) -> save_labels (.labels.tif + .tmv-meta.json)
        let spec = PipelineSpec {
            name: Some("resin_6node".into()),
            nodes: vec![
                PipelineNode { id: "crop".into(), op: "vol.crop".into(), input: Some(in_mrc.to_string_lossy().into()), roi: Some(vec![2, 2, 2, 22, 22, 14]), ..Default::default() },
                PipelineNode { id: "sheet".into(), op: "seg.sheetness".into(), sigma_nm: Some(1.5), ..Default::default() },
                PipelineNode { id: "cal".into(), op: "seg.score_to_logodds".into(), threshold: Some(0.35), sigma_nm: Some(3.0), ..Default::default() },
                PipelineNode { id: "edge".into(), op: "seg.edge_weights".into(), sigma_nm: Some(1.0), ..Default::default() },
                PipelineNode { id: "cut".into(), op: "seg.cut_unary".into(), iterations: Some(16), threshold: Some(0.25), ..Default::default() },
                PipelineNode { id: "save".into(), op: "vol.save_labels".into(), out: Some(out_lbl.to_string_lossy().into()), ..Default::default() },
            ],
            edges: vec![
                PipelineEdge { from_node: "crop".into(), from_port: "volume".into(), to_node: "sheet".into(), to_port: "volume".into() },
                PipelineEdge { from_node: "crop".into(), from_port: "volume".into(), to_node: "edge".into(), to_port: "volume".into() },
                PipelineEdge { from_node: "sheet".into(), from_port: "score".into(), to_node: "cal".into(), to_port: "score".into() },
                PipelineEdge { from_node: "cal".into(), from_port: "log_odds".into(), to_node: "cut".into(), to_port: "log_odds_fg".into() },
                PipelineEdge { from_node: "edge".into(), from_port: "edges".into(), to_node: "cut".into(), to_port: "edges".into() },
                PipelineEdge { from_node: "cut".into(), from_port: "mask".into(), to_node: "save".into(), to_port: "mask".into() },
            ],
            dry_run: false,
        };

        let r1 = exec_pipeline(&spec, &pol, &|_, _, _| {}).unwrap();
        assert_eq!(r1["ok"], true);
        assert!(out_lbl.is_file());
        let meta = crate::artifacts::read_meta(&out_lbl).unwrap();
        let dag_saved = meta.pipeline_dag.expect("pipeline_dag missing in .tmv-meta.json");

        // Replay deterministically from `.tmv-meta.json`!
        let mut replay_spec: PipelineSpec = serde_json::from_value(dag_saved).unwrap();
        let out_lbl2 = tmp.path().join("resin_seg_replay.labels.tif");
        replay_spec.nodes.last_mut().unwrap().out = Some(out_lbl2.to_string_lossy().into());
        let r2 = exec_pipeline(&replay_spec, &pol, &|_, _, _| {}).unwrap();
        assert_eq!(r2["ok"], true);
        assert_eq!(
            r1["nodes"]["save"]["report"]["foregroundVoxels"],
            r2["nodes"]["save"]["report"]["foregroundVoxels"]
        );
    }

    #[test]
    fn expr_check_and_vol_expr_taint_propagation_enforce_scientific_provenance() {
        let tmp = tempfile::tempdir().unwrap();
        let pol = WritePolicy::from_startup(vec![tmp.path().to_path_buf()], Some(tmp.path().to_path_buf())).unwrap();

        // 1. Zero-data `expr.check` validates units statically
        let ok = exec_single_op_json(
            &json!({
                "op": "expr.check",
                "expr": "inside_nm >= 20nm && verified_z >= 5.5sd && either_end_in"
            }),
            &pol,
            &|_, _, _| {},
        )
        .unwrap();
        assert_eq!(ok["nodes"]["n0"]["report"]["ok"], true);
        assert_eq!(ok["nodes"]["n0"]["report"]["outType"], "Bool");

        let bad = exec_single_op_json(
            &json!({
                "op": "expr.check",
                "expr": "inside_nm >= 20"
            }),
            &pol,
            &|_, _, _| {},
        )
        .unwrap();
        assert_eq!(bad["nodes"]["n0"]["report"]["ok"], false);
        assert_eq!(bad["nodes"]["n0"]["report"]["code"], "E_UNIT_MISMATCH");

        // 2. Feeding `vol.expr` into `fil.pyramid_detect -> fil.bridge` MUST propagate `UserDerived` taint!
        let dims = [32, 32, 16];
        let mut vol = vec![0.0f32; dims[0] * dims[1] * dims[2]];
        for (i, v) in vol.iter_mut().enumerate() {
            *v = ((i * 37) % 100) as f32 * 0.01;
        }
        let in_mrc = tmp.path().join("taint_test.mrc");
        crate::tomo::output::write_mrc(in_mrc.to_str().unwrap(), &vol, dims, 14.0, false).unwrap();

        let taint_spec = PipelineSpec {
            name: Some("taint_check".into()),
            nodes: vec![
                PipelineNode {
                    id: "f".into(),
                    op: "vol.expr".into(),
                    input: Some(in_mrc.to_string_lossy().into()),
                    expr: Some("a * 2.0 + 0.5".into()),
                    ..Default::default()
                },
                PipelineNode {
                    id: "det".into(),
                    op: "fil.pyramid_detect".into(),
                    mode: Some("native".into()),
                    ..Default::default()
                },
                PipelineNode {
                    id: "br".into(),
                    op: "fil.bridge".into(),
                    ..Default::default()
                },
            ],
            edges: vec![
                PipelineEdge { from_node: "f".into(), from_port: "volume".into(), to_node: "det".into(), to_port: "volume".into() },
                PipelineEdge { from_node: "det".into(), from_port: "tracks".into(), to_node: "br".into(), to_port: "tracks".into() },
                PipelineEdge { from_node: "det".into(), from_port: "verify".into(), to_node: "br".into(), to_port: "verify".into() },
            ],
            dry_run: false,
        };
        let res = exec_pipeline(&taint_spec, &pol, &|_, _, _| {}).unwrap();
        assert_eq!(res["ok"], true);
        assert_eq!(
            res["nodes"]["br"]["graph"]["lineage"], "userDerived",
            "vol.expr output MUST taint downstream FilamentGraph as userDerived! got: {res}"
        );
    }
}
