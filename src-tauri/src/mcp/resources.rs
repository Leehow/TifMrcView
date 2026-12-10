//! MCP `resources/*` and `prompts/*` handlers serving:
//! - `tmv://docs/*` (index, conventions, profiles, system, tool/*, op/*, flag/*, error/*, recipe/*)
//! - `tmv://jobs/{id}` (live job status & events)
//! - `tmv://artifacts/{path}` (artifact `.tmv-meta.json` provenance sidecar)
//! - Structured scientific prompts (`lamella_audit`, `resin_segmentation`, `dual_axis_repair`, `halfmap_fsc`)

use std::path::Path;

use anyhow::{bail, Result};
use serde_json::{json, Value};

use super::session::Session;
use crate::artifacts::read_meta;
use crate::contract::{list_doc_resources, read_doc_resource};

pub fn handle_resources_list(session: &Session) -> Value {
    let mut list = list_doc_resources();
    if let Ok(jobs) = session.jobs.list(10) {
        for j in jobs {
            list.push(json!({
                "uri": format!("tmv://jobs/{}", j.job_id),
                "name": format!("Job {} ({})", j.job_id, j.tool),
                "mimeType": "application/json"
            }));
        }
    }
    json!({ "resources": list })
}

pub fn handle_resource_templates_list() -> Value {
    json!({
        "resourceTemplates": [
            { "uriTemplate": "tmv://docs/tool/{name}", "name": "Tool Reference", "mimeType": "text/markdown" },
            { "uriTemplate": "tmv://docs/op/{id}", "name": "L3 Operator Contract", "mimeType": "text/markdown" },
            { "uriTemplate": "tmv://docs/flag/{code}", "name": "Diagnostic Flag Guide", "mimeType": "text/markdown" },
            { "uriTemplate": "tmv://docs/error/{code}", "name": "Error Recovery Guide", "mimeType": "text/markdown" },
            { "uriTemplate": "tmv://docs/recipe/{name}", "name": "Workflow Recipe", "mimeType": "text/markdown" },
            { "uriTemplate": "tmv://jobs/{job_id}", "name": "Job Status & Events", "mimeType": "application/json" },
            { "uriTemplate": "tmv://artifacts/{path}", "name": "Artifact Provenance Sidecar", "mimeType": "application/json" }
        ]
    })
}

pub fn handle_resources_read(session: &Session, uri: &str) -> Result<Value> {
    if uri.starts_with("tmv://docs/") {
        let (mime, text) = read_doc_resource(uri, session.profile())?;
        return Ok(json!({
            "contents": [{ "uri": uri, "mimeType": mime, "text": text }]
        }));
    }
    if let Some(job_id) = uri.strip_prefix("tmv://jobs/") {
        let st = session.jobs.status(job_id, 0)?;
        let text = serde_json::to_string(&st)?;
        return Ok(json!({
            "contents": [{ "uri": uri, "mimeType": "application/json", "text": text }]
        }));
    }
    if let Some(raw_path) = uri.strip_prefix("tmv://artifacts/") {
        let p = Path::new(raw_path);
        let pol = session.policy_snapshot();
        let checked = pol.check_allowed(p)?;
        let meta = read_meta(&checked)?;
        let text = serde_json::to_string(&meta)?;
        return Ok(json!({
            "contents": [{ "uri": uri, "mimeType": "application/json", "text": text }]
        }));
    }
    bail!("E_INVALID_ARGS: unknown resource URI `{uri}`")
}

pub fn handle_prompts_list() -> Value {
    json!({
        "prompts": [
            {
                "name": "lamella_audit",
                "description": "Reconstruct or inspect a cryo-FIB lamella tomogram and perform mandatory slice + 5-decade XZ FFT visual QC.",
                "arguments": [{ "name": "path", "description": "Tilt series, .mdoc, or tomogram path", "required": true }]
            },
            {
                "name": "resin_segmentation",
                "description": "Segment heavy-metal resin or out-of-domain tomogram membranes using 3D Hessian / 3D Forest or an L3 `tmv_pipeline` DAG.",
                "arguments": [{ "name": "path", "description": "3D tomogram path", "required": true }]
            },
            {
                "name": "halfmap_fsc",
                "description": "Verify true even/odd half tomograms with Radial FSC and Directional Conical Z-FSC.",
                "arguments": [
                    { "name": "even", "description": "Even half tomogram", "required": true },
                    { "name": "odd", "description": "Odd half tomogram", "required": true }
                ]
            }
        ]
    })
}

pub fn handle_prompts_get(name: &str, args: &Value) -> Result<Value> {
    let text = match name {
        "lamella_audit" => {
            let p = args.get("path").and_then(Value::as_str).unwrap_or("<path>");
            format!("Inspect `{p}` with `tmv_inspect`, reconstruct or denoise as appropriate, then run `tmv_view({{ input, preset: \"audit\" }})` and check for `F_LAMELLA_TILT` / `F_Z_CLIPPED` / missing-wedge closure before finalizing.")
        }
        "resin_segmentation" => {
            let p = args.get("path").and_then(Value::as_str).unwrap_or("<path>");
            format!("Inspect `{p}` with `tmv_inspect` and `tmv_view(audit)`. Run `tmv_autoseg` with `specimen_profile: \"resin\"` into an isolated `.labels.tif` (never overwriting manual labels), or build an L3 `tmv_pipeline` (`vol.crop -> seg.sheetness -> seg.score_to_logodds -> seg.cut_unary -> vol.save_labels`). Verify with `tmv_view(overlay)`.")
        }
        "halfmap_fsc" => {
            let ev = args.get("even").and_then(Value::as_str).unwrap_or("<even.mrc>");
            let od = args.get("odd").and_then(Value::as_str).unwrap_or("<odd.mrc>");
            format!("Verify independent half maps `{ev}` and `{od}` using `tmv_op(op=\"qc.fsc_radial\")` and `tmv_op(op=\"qc.fsc_conical\", cone_deg=20, mode=\"conical_z\")`, reporting crop_box and any `no_crossing` honestly.")
        }
        other => bail!("E_INVALID_ARGS: unknown prompt `{other}`"),
    };
    Ok(json!({
        "description": format!("TifMrcView Pro scientific workflow prompt `{name}`"),
        "messages": [{ "role": "user", "content": { "type": "text", "text": text } }]
    }))
}
