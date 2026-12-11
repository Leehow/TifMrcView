//! Single-source tool registry & strict closed JSON Schema projection for all 5 MCP profiles:
//! - `l1`        (11 tools, <= 2,000 tok)
//! - `standard`  (14 tools, <= 2,800 tok — default)
//! - `legacy`    (21 tools: 19 frozen historical schemas + `tmv_job` + `tmv_view`)
//! - `l2`        (27 tools, <= 12,500 tok — complete closed typed DTOs)
//! - `l3-native` (~65 tools, <= 24,000 tok — `l2` + generated `tmv_op_*`)
//!
//! ZERO untyped `object`, ZERO `oneOf`/`$ref`, ZERO `overrides_json` string bypasses,
//! and strict `additionalProperties: false` on EVERY object node.

use serde_json::{json, Value};

use super::{ops_schema_native_tools, ErrorCode, Profile, TmvError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolExecClass {
    /// Fast pure-CPU metadata/doc/job control executed inline in the MCP server process (NEVER touches GPU!).
    InlineCpu,
    /// Heavy or GPU task executed in an isolated detached `tmv job-worker` subprocess.
    WorkerJob,
}

pub fn tool_exec_class(name: &str, args: &Value) -> ToolExecClass {
    // Pure planning dry_run executes inline with zero side effects and zero GPU init!
    if args.get("dry_run").and_then(Value::as_bool) == Some(true)
        && !matches!(name, "tmv_job" | "tmv_help" | "tmv_ops")
    {
        return ToolExecClass::InlineCpu;
    }
    match name {
        "tmv_info" | "tmv_inspect" | "tmv_help" | "tmv_job" | "tmv_ops" | "tmv_view" => {
            // `tmv_info(capabilities: true)` probes Chromium WebGL2 -> run in isolated worker.
            if name == "tmv_info" && args.get("capabilities").and_then(Value::as_bool) == Some(true) {
                ToolExecClass::WorkerJob
            } else {
                ToolExecClass::InlineCpu
            }
        }
        _ => ToolExecClass::WorkerJob,
    }
}

/// Concise routing-only `initialize.instructions` (strictly <= 200 tokens!).
pub fn profile_instructions(profile: Profile) -> &'static str {
    match profile {
        Profile::L1 => "TifMrcView Pro (L1 Autopilot). Workflow: 1) Call `tmv_inspect` first to check dims, pixel size, and tilts. 2) Call one top-level tool (`tmv_run`, `tmv_tomo`, `tmv_denoise`, `tmv_autoseg`, `tmv_sta`, `tmv_spa`, `tmv_figure`). 3) Always audit outputs with `tmv_view(preset=\"audit\")`. 4) Poll long runs via `tmv_job(action=\"wait\")`; stop via `tmv_job(action=\"cancel\")`. 5) Never invent paths outside workspace or pick STA classes without user choice. Call `tmv_help` for conventions.",
        Profile::Standard => "TifMrcView Pro (Standard 3-Tier MCP). Start with L1 tools (`tmv_inspect` -> `tmv_tomo`/`tmv_denoise`/`tmv_autoseg`/`tmv_figure` -> mandatory `tmv_view(preset=\"audit\")`). Use small typed `tune` knobs only when QC flags issues. Reserve EXPERT L3 tools (`tmv_ops`/`tmv_op`/`tmv_pipeline`) for custom diagnostics, ROI reconstruction, or multi-step segmentation DAGs. Poll/cancel async jobs via `tmv_job`. Never auto-pick STA/SPA classes without user approval. Call `tmv_help` for conventions.",
        Profile::L2 => "TifMrcView Pro (L2 Domain Pro + L3 Ops). Full typed cryo-ET/EM workflows (`tmv_motion`, `tmv_ctf`, `tmv_tomo`, `tmv_wedge`, `tmv_denoise`, `tmv_autoseg`, `tmv_seg_*`, `tmv_sta`, `tmv_spa`, `tmv_ncc`, `tmv_iso`, `tmv_mol`, `tmv_fitmap`, `tmv_figure`) + `tmv_ops`/`tmv_op`/`tmv_pipeline`. Always run `tmv_view(preset=\"audit\")` after reconstruction/denoise/wedge. Respect `needs_choice` on STA/SPA and never overwrite manual `.labels.tif`. Use `tmv_job` for async execution.",
        Profile::Legacy => "TifMrcView Pro MCP (Legacy compatibility profile). Exposes the 19 historical `tmv_*` tools plus `tmv_job` and `tmv_view`. Run `tmv_inspect` before heavy workflows and `tmv_view(preset=\"audit\")` to verify slices and XZ FFT. Set `--profile standard` for the compact 3-tier layout.",
        Profile::L3Native => "TifMrcView Pro (L3 Native). Includes all L2 workflows plus statically projected `tmv_op_*` operators and `tmv_pipeline`. Prefer L1/L2 for standard pipelines; compose `tmv_pipeline` for zero-I/O multi-operator DAGs with strict port/frame checking. Always verify outputs with `tmv_view`.",
    }
}

pub fn tool_definitions_for_profile(profile: Profile) -> Vec<Value> {
    match profile {
        Profile::L1 => build_l1_tools(),
        Profile::Standard => build_standard_tools(),
        Profile::Legacy => build_legacy_tools(),
        Profile::L2 => build_l2_tools(),
        Profile::L3Native => {
            let mut v = build_l2_tools();
            v.extend(ops_schema_native_tools());
            v
        }
    }
}

pub fn tool_names_for_profile(profile: Profile) -> Vec<String> {
    tool_definitions_for_profile(profile)
        .into_iter()
        .filter_map(|t| t.get("name").and_then(Value::as_str).map(str::to_string))
        .collect()
}

/// Validates `args` against the active profile's exact closed JSON schema for `tool_name`.
/// Rejects unknown keys with `E_INVALID_ARGS` + `valid_keys` so models self-correct immediately!
pub fn validate_tool_args(profile: Profile, tool_name: &str, args: &Value) -> Result<(), TmvError> {
    let tools = tool_definitions_for_profile(profile);
    let Some(tool) = tools.iter().find(|t| t.get("name").and_then(Value::as_str) == Some(tool_name)) else {
        let mut err = TmvError::new(
            ErrorCode::EUnknownTool,
            format!("tool `{tool_name}` is not available in profile `{}`", profile.as_str()),
        );
        if profile == Profile::L1 {
            err = TmvError::new(
                ErrorCode::EProfileRequired,
                format!(
                    "tool `{tool_name}` requires a higher profile; restart with `tmv mcp --profile standard` or `--profile l2`"
                ),
            );
        }
        return Err(err);
    };
    let schema = &tool["inputSchema"];
    validate_object_against_schema(args, schema, tool_name)
}

fn validate_object_against_schema(val: &Value, schema: &Value, ctx: &str) -> Result<(), TmvError> {
    let Some(obj) = val.as_object() else {
        return Err(TmvError::new(
            ErrorCode::EInvalidArgs,
            format!("{ctx}: arguments must be a JSON object"),
        ));
    };
    let props = schema.get("properties").and_then(Value::as_object);
    let valid_keys: Vec<String> = props
        .map(|p| p.keys().cloned().collect())
        .unwrap_or_default();

    // Check required keys
    if let Some(req) = schema.get("required").and_then(Value::as_array) {
        for r in req {
            if let Some(rk) = r.as_str() {
                if !obj.contains_key(rk) || obj.get(rk).is_some_and(Value::is_null) {
                    return Err(TmvError::new(
                        ErrorCode::EInvalidArgs,
                        format!("{ctx}: missing required argument `{rk}`"),
                    )
                    .with_valid_keys(valid_keys));
                }
            }
        }
    }

    // Check unknown keys BEFORE skipping nulls (`additionalProperties: false` must catch bogus null keys!)
    for (k, v) in obj {
        let Some(pschema) = props.and_then(|p| p.get(k)) else {
            return Err(TmvError::new(
                ErrorCode::EInvalidArgs,
                format!("{ctx}: unknown argument `{k}`"),
            )
            .with_valid_keys(valid_keys));
        };
        if v.is_null() {
            continue;
        }
        validate_value_type(v, pschema, &format!("{ctx}.{k}"))?;
    }
    Ok(())
}

fn validate_value_type(v: &Value, schema: &Value, ctx: &str) -> Result<(), TmvError> {
    if let Some(t) = schema.get("type").and_then(Value::as_str) {
        let ok = match t {
            "string" => v.is_string(),
            "boolean" => v.is_boolean(),
            "integer" => v.as_i64().is_some() || v.as_u64().is_some(),
            "number" => v.is_number(),
            "array" => v.is_array(),
            "object" => v.is_object(),
            _ => true,
        };
        if !ok {
            return Err(TmvError::new(
                ErrorCode::EInvalidArgs,
                format!("{ctx}: expected `{t}`"),
            ));
        }
    }
    if let Some(en) = schema.get("enum").and_then(Value::as_array) {
        if !en.contains(v) {
            let allowed: Vec<String> = en.iter().map(|x| x.to_string()).collect();
            return Err(TmvError::new(
                ErrorCode::EInvalidArgs,
                format!("{ctx}: invalid value `{v}`; allowed: [{}]", allowed.join(", ")),
            ));
        }
    }
    if let Some(min) = schema.get("minimum").and_then(Value::as_f64) {
        if let Some(n) = v.as_f64() {
            if n < min {
                return Err(TmvError::new(
                    ErrorCode::EInvalidArgs,
                    format!("{ctx}: value {n} < minimum {min}"),
                ));
            }
        }
    }
    if let Some(max) = schema.get("maximum").and_then(Value::as_f64) {
        if let Some(n) = v.as_f64() {
            if n > max {
                return Err(TmvError::new(
                    ErrorCode::EInvalidArgs,
                    format!("{ctx}: value {n} > maximum {max}"),
                ));
            }
        }
    }
    if schema.get("type").and_then(Value::as_str) == Some("object") {
        validate_object_against_schema(v, schema, ctx)?;
    }
    if schema.get("type").and_then(Value::as_str) == Some("array") {
        if let Some(arr) = v.as_array() {
            if let Some(min_i) = schema.get("minItems").and_then(Value::as_u64) {
                if (arr.len() as u64) < min_i {
                    return Err(TmvError::new(
                        ErrorCode::EInvalidArgs,
                        format!("{ctx}: array length {} < minItems {min_i}", arr.len()),
                    ));
                }
            }
            if let Some(max_i) = schema.get("maxItems").and_then(Value::as_u64) {
                if (arr.len() as u64) > max_i {
                    return Err(TmvError::new(
                        ErrorCode::EInvalidArgs,
                        format!("{ctx}: array length {} > maxItems {max_i}", arr.len()),
                    ));
                }
            }
            if let Some(item_schema) = schema.get("items") {
                for (idx, item) in arr.iter().enumerate() {
                    validate_value_type(item, item_schema, &format!("{ctx}[{idx}]"))?;
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// L1 (11 tools, <= 2,000 tok) — flat, minimal, zero overrides
// ---------------------------------------------------------------------------

fn tmv_job_schema_compact() -> Value {
    json!({
        "name": "tmv_job",
        "description": "Manage async background jobs (`status`|`wait`|`cancel`|`list`|`log`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": { "type": "string", "enum": ["status", "wait", "cancel", "list", "log"] },
                "job_id": { "type": "string" },
                "after_seq": { "type": "integer", "minimum": 0 },
                "wait_s": { "type": "integer", "minimum": 0, "maximum": 45 }
            },
            "required": ["action"],
            "additionalProperties": false
        }
    })
}

fn tmv_help_schema_compact() -> Value {
    json!({
        "name": "tmv_help",
        "description": "Concise docs (<=600 tok): `index`, `conventions`, `profiles`, `tool/<name>`, `op/<id>`, `flag/<code>`, `error/<code>`, `recipe/<name>`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": { "type": "string" }
            },
            "additionalProperties": false
        },
        "annotations": { "readOnlyHint": true, "idempotentHint": true }
    })
}

fn tmv_view_schema_l1() -> Value {
    json!({
        "name": "tmv_view",
        "description": "Pure-Rust QC sheet (`audit|slices|fft|overlay|compare|ctf|dock`) & metrics.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input": { "type": "string" },
                "preset": { "type": "string", "enum": ["audit", "slices", "fft", "overlay", "compare", "ctf", "dock"] },
                "labels": { "type": "string" },
                "compare": { "type": "string" },
                "dock": { "type": "string" },
                "save": { "type": "string" }
            },
            "required": ["input"],
            "additionalProperties": false
        },
        "annotations": { "readOnlyHint": true }
    })
}

fn build_l1_tools() -> Vec<Value> {
    vec![
        json!({
            "name": "tmv_inspect",
            "description": "Inspect MRC/TIFF dims, pixel size (Å), tilts, halves, and recommended pipeline.",
            "inputSchema": {
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"],
                "additionalProperties": false
            },
            "annotations": { "readOnlyHint": true, "idempotentHint": true }
        }),
        tmv_view_schema_l1(),
        json!({
            "name": "tmv_run",
            "description": "Auto-detect input type and run matching pipeline (non-destructive).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" },
                    "pixel": { "type": "number" },
                    "kv": { "type": "number" },
                    "dry_run": { "type": "boolean" }
                },
                "required": ["input"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "tmv_tomo",
            "description": "One-click cryo-ET reconstruction (single or auto dual-axis) from tilt series/.mdoc/folder.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" },
                    "purpose": { "type": "string", "enum": ["display", "sta", "survey"] },
                    "pixel": { "type": "number" },
                    "dry_run": { "type": "boolean" }
                },
                "required": ["input"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "tmv_denoise",
            "description": "Denoise 3D tomogram (IcoSym-3D) or 2D micrograph (auto halves).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" },
                    "out": { "type": "string" },
                    "dry_run": { "type": "boolean" }
                },
                "required": ["input"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "tmv_autoseg",
            "description": "Zero-click 3D segmentation (membranes, vesicles, microtubules, filaments, particles) into isolated .labels.tif.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" },
                    "out": { "type": "string" },
                    "specimen_profile": { "type": "string", "enum": ["auto", "cell", "complex", "resin"] },
                    "pixel": { "type": "number" },
                    "dry_run": { "type": "boolean" }
                },
                "required": ["input"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "tmv_dock",
            "description": "Auto-dock PDB/mmCIF into volume with geometry constraints, wall residualization & honest P0 tiers.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" },
                    "model": { "type": "string" },
                    "labels": { "type": "string" },
                    "target": { "type": "string", "enum": ["auto", "free", "here", "anchor", "surface", "track"] },
                    "at_a": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "out": { "type": "string" },
                    "dry_run": { "type": "boolean" }
                },
                "required": ["input", "model"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "tmv_sta",
            "description": "Subtomogram averaging (returns `needsChoice` cards for human selection).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "inputs": { "type": "array", "items": { "type": "string" } },
                    "pick": { "type": "integer", "minimum": 0 },
                    "out": { "type": "string" },
                    "pixel": { "type": "number" }
                },
                "required": ["inputs"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "tmv_spa",
            "description": "One-click SPA reconstruction on micrographs/movies folder.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "folder": { "type": "string" },
                    "kind": { "type": "string" },
                    "pixel": { "type": "number" },
                    "kv": { "type": "number" }
                },
                "required": ["folder"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "tmv_figure",
            "description": "Publication 3D figure PNG + `.figure.json` (single or 3-panel Goodsell panorama).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" },
                    "out": { "type": "string" },
                    "preset": { "type": "string", "enum": ["goodsell", "glass", "surface", "cartoon"] },
                    "view": { "type": "string" },
                    "dry_run": { "type": "boolean" }
                },
                "required": ["input"],
                "additionalProperties": false
            }
        }),
        tmv_job_schema_compact(),
        tmv_help_schema_compact(),
    ]
}

// ---------------------------------------------------------------------------
// Standard (14 tools, <= 2,800 tok — 11 L1 + tiny closed tune knobs + L3 trio)
// ---------------------------------------------------------------------------

fn l3_trio_compact() -> Vec<Value> {
    let op_props = json!({
        "op": { "type": "string" },
        "input": { "type": "string" },
        "input_b": { "type": "string" },
        "labels": { "type": "string" },
        "out": { "type": "string" },
        "roi": { "type": "array", "items": { "type": "integer" } },
        "pixel": { "type": "number" },
        "sigma_nm": { "type": "number" },
        "threshold": { "type": "number" },
        "iterations": { "type": "integer" },
        "cone_deg": { "type": "number" },
        "bin": { "type": "integer" },
        "bright": { "type": "boolean" },
        "mode": { "type": "string" },
        "half_origin": { "type": "string", "enum": ["true_tilt_split", "true_movie_frame_split", "manual_half_files", "z_interleaved", "adjacent_slice_shift", "unavailable"] },
        "expr": { "type": "string" },
        "expr_schema": { "type": "string" },
        "out_dtype": { "type": "string" },
        "nan_policy": { "type": "string" },
        "lo_nm": { "type": "number" },
        "hi_nm": { "type": "number" },
        "relation": { "type": "string" },
        "max_hops": { "type": "integer" },
        "max_outside_nm": { "type": "number" },
        "prov": { "type": "string" },
        "recipe": { "type": "string" },
        "recipe_sha": { "type": "string" },
        "named_inputs": { "type": "string" },
        "params": { "type": "string" },
        "dry_run": { "type": "boolean" }
    });
    let mut node_props = op_props.as_object().unwrap().clone();
    node_props.remove("dry_run");
    node_props.insert("id".into(), json!({ "type": "string" }));
    vec![
        json!({
            "name": "tmv_ops",
            "description": "Search L3 ops (<=8) or inspect `op`.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "category": { "type": "string", "enum": ["vol", "fft", "qc", "view", "geometry", "tilt", "recon", "dual", "denoise", "wedge", "seg", "fil", "geom", "expr", "surface", "fit", "script", "obj", "surf"] },
                    "op": { "type": "string" }
                },
                "additionalProperties": false
            },
            "annotations": { "readOnlyHint": true, "idempotentHint": true }
        }),
        json!({
            "name": "tmv_op",
            "description": "Run one L3 op (`script.run` runs TMS-1; see `tmv_help(script_api)`).",
            "inputSchema": {
                "type": "object",
                "properties": op_props,
                "required": ["op"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "tmv_pipeline",
            "description": "Run typed zero-I/O L3 DAG (<=32 nodes, <=64 edges).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "nodes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": Value::Object(node_props),
                            "required": ["id", "op"],
                            "additionalProperties": false
                        }
                    },
                    "edges": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "from_node": { "type": "string" },
                                "from_port": { "type": "string" },
                                "to_node": { "type": "string" },
                                "to_port": { "type": "string" }
                            },
                            "required": ["from_node", "from_port", "to_node", "to_port"],
                            "additionalProperties": false
                        }
                    },
                    "dry_run": { "type": "boolean" },
                    "wait_s": { "type": "integer", "minimum": 0, "maximum": 45 }
                },
                "required": ["nodes"],
                "additionalProperties": false
            }
        }),
    ]
}

fn build_standard_tools() -> Vec<Value> {
    let mut tools = build_l1_tools();
    // Add tiny closed typed `tune` objects (4-5 highest-frequency knobs) on core workflows.
    for t in &mut tools {
        let name = t["name"].as_str().unwrap_or("");
        match name {
            "tmv_tomo" => {
                t["inputSchema"]["properties"]["tune"] = json!({
                    "type": "object",
                    "properties": {
                        "steps": { "type": "string" },
                        "denoise": { "type": "string", "enum": ["icosym", "n2n"] },
                        "denoise_model": { "type": "string" },
                        "fresh": { "type": "boolean" },
                        "y_slope": { "type": "number" },
                        "thickness": { "type": "integer", "minimum": 16 }
                    },
                    "additionalProperties": false
                });
                t["inputSchema"]["properties"]["wait_s"] = json!({ "type": "integer", "minimum": 0, "maximum": 45 });
            }
            "tmv_denoise" => {
                t["inputSchema"]["properties"]["tune"] = json!({
                    "type": "object",
                    "properties": {
                        "method": { "type": "string", "enum": ["auto", "icosym", "n2v", "nad3d", "nlm", "diffusion", "gaussian", "median"] },
                        "model": { "type": "string" },
                        "save_model": { "type": "string" },
                        "rh_guard": { "type": "boolean" },
                        "steps": { "type": "integer", "minimum": 10, "maximum": 20000 }
                    },
                    "additionalProperties": false
                });
                t["inputSchema"]["properties"]["wait_s"] = json!({ "type": "integer", "minimum": 0, "maximum": 45 });
            }
            "tmv_autoseg" => {
                t["inputSchema"]["properties"]["tune"] = json!({
                    "type": "object",
                    "properties": {
                        "quality": { "type": "string", "enum": ["fast", "standard", "full"] },
                        "classes": { "type": "string" },
                        "no_membrain": { "type": "boolean" },
                        "bright": { "type": "boolean" },
                        "membrane_model": { "type": "string" },
                        "pyramid_volumes": { "type": "array", "items": { "type": "string" }, "description": "Optional explicit OctaWedge companion volumes (`<path>[@ox,oy,oz][:pixelA]`). Auto-discovered by default." },
                        "no_auto_pyramid_volumes": { "type": "boolean" },
                        "require_pyramid_volumes": { "type": "boolean" }
                    },
                    "additionalProperties": false
                });
                t["inputSchema"]["properties"]["wait_s"] = json!({ "type": "integer", "minimum": 0, "maximum": 45 });
            }
            "tmv_figure" => {
                t["inputSchema"]["properties"]["tune"] = json!({
                    "type": "object",
                    "properties": {
                        "labels": { "type": "string" },
                        "pdb": { "type": "string" },
                        "dock": { "type": "string" },
                        "panorama": { "type": "boolean" },
                        "sigma": { "type": "number" },
                        "size": { "type": "integer" }
                    },
                    "additionalProperties": false
                });
            }
            "tmv_dock" => {
                t["inputSchema"]["properties"]["tune"] = json!({
                    "type": "object",
                    "properties": {
                        "layer": { "type": "string" },
                        "side": { "type": "string", "enum": ["inside", "outside", "toward_layer", "away_from_layer", "both"] },
                        "multiplicity": { "type": "string", "enum": ["single", "many"] },
                        "symmetry": { "type": "string" },
                        "top_k": { "type": "integer", "minimum": 1, "maximum": 64 }
                    },
                    "additionalProperties": false
                });
                t["inputSchema"]["properties"]["wait_s"] = json!({ "type": "integer", "minimum": 0, "maximum": 45 });
            }
            _ => {}
        }
    }
    tools.extend(l3_trio_compact());
    tools
}

// ---------------------------------------------------------------------------
// Legacy (frozen 19 historical schemas + tmv_job + tmv_view)
// ---------------------------------------------------------------------------

pub fn legacy_19_tools() -> Vec<Value> {
    crate::mcp::legacy::frozen_19_tool_definitions()
}

fn build_legacy_tools() -> Vec<Value> {
    let mut v = legacy_19_tools();
    v.push(tmv_view_schema_l1());
    v.push(tmv_job_schema_compact());
    v
}

// ---------------------------------------------------------------------------
// L2 (27 tools, <= 12,500 tok — full closed typed domain DTOs + L3 trio)
// ---------------------------------------------------------------------------

fn build_l2_tools() -> Vec<Value> {
    let mut tools = legacy_19_tools();
    // Upgrade `tmv_autoseg` in L2 to support `specimen_profile` (alongside backward-compat `profile`) + `dry_run`.
    for t in &mut tools {
        let name = t["name"].as_str().unwrap_or("").to_string();
        if let Some(props) = t["inputSchema"]["properties"].as_object_mut() {
            match name.as_str() {
                "tmv_tomo" => {
                    props.insert("dry_run".into(), json!({ "type": "boolean", "description": "Plan steps & memory without running." }));
                    props.insert("wait_s".into(), json!({ "type": "integer", "minimum": 0, "maximum": 45 }));
                    props.insert("idempotency_key".into(), json!({ "type": "string" }));
                    props.insert("recon".into(), json!({
                        "type": "object",
                        "description": "Explicit reconstruction overrides.",
                        "properties": {
                            "method": { "type": "string", "enum": ["wbp", "sirt", "sart"] },
                            "iterations": { "type": "integer", "minimum": 1, "maximum": 100 },
                            "lambda": { "type": "number" },
                            "non_negative": { "type": "boolean" },
                            "thickness": { "type": "integer", "minimum": 16 },
                            "z_offset": { "type": "integer" },
                            "y_slope": { "type": "number", "description": "Lamella tilt in sections per Y row." },
                            "filter": { "type": "string", "enum": ["ramlak", "shepplogan", "cosine", "hamming", "exact"] }
                        },
                        "additionalProperties": false
                    }));
                    props.insert("ctf_3d".into(), json!({ "type": "boolean" }));
                    props.insert("phase_flip".into(), json!({ "type": "boolean" }));
                    props.insert("halves".into(), json!({ "type": "boolean" }));
                    props.insert("exclude_views".into(), json!({ "type": "array", "items": { "type": "integer" } }));
                    props.insert("dual".into(), json!({
                        "type": "object",
                        "properties": {
                            "mode": { "type": "string", "enum": ["auto", "force", "off"] },
                            "pair": { "type": "string" },
                            "refine_reg": { "type": "boolean" }
                        },
                        "additionalProperties": false
                    }));
                    props.insert("roi".into(), json!({ "type": "array", "items": { "type": "integer" }, "description": "Half-open [x0,y0,z0,x1,y1,z1]." }));
                }
                "tmv_denoise" | "tmv_denoise_batch" => {
                    props.insert("dry_run".into(), json!({ "type": "boolean" }));
                    props.insert("wait_s".into(), json!({ "type": "integer", "minimum": 0, "maximum": 45 }));
                    props.insert("idempotency_key".into(), json!({ "type": "string" }));
                }
                "tmv_autoseg" => {
                    props.insert("specimen_profile".into(), json!({ "type": "string", "enum": ["auto", "cell", "complex", "resin"], "description": "Specimen profile (preferred over `profile` to avoid confusion with MCP startup `--profile`)." }));
                    props.insert("filament_bridge".into(), json!({ "type": "string", "enum": ["auto", "off"], "description": "1-DOF contrast-verified gap completion (`auto` default, `off` for raw detected fragments)." }));
                    props.insert("filament_pyramid".into(), json!({ "type": "string", "enum": ["auto", "off"], "description": "Physical-scale `bin4->bin2` cascading inheritance bundle-splitting pyramid (`auto` default)." }));
                    props.insert("filament_anchor".into(), json!({ "type": "string", "description": "Optional non-destructive anatomical anchor (`none` default, `lumen`, `shell:0..40nm`, or `mask:<path>`)." }));
                    props.insert("dry_run".into(), json!({ "type": "boolean" }));
                    props.insert("wait_s".into(), json!({ "type": "integer", "minimum": 0, "maximum": 45 }));
                }
                "tmv_membranes" => {
                    props.insert("out".into(), json!({ "type": "string", "description": "Isolated output `.labels.tif` path (protects existing manual labels)." }));
                    props.insert("merge_into_labels".into(), json!({ "type": "boolean", "description": "Explicitly allow merging into default `.labels.tif`." }));
                    props.insert("dry_run".into(), json!({ "type": "boolean" }));
                }
                "tmv_ctf" => {
                    props.insert("cs_mm".into(), json!({ "type": "number" }));
                    props.insert("amp_contrast".into(), json!({ "type": "number" }));
                    props.insert("defocus_min_um".into(), json!({ "type": "number" }));
                    props.insert("defocus_max_um".into(), json!({ "type": "number" }));
                    props.insert("dry_run".into(), json!({ "type": "boolean" }));
                }
                "tmv_run" => {
                    props.insert("dry_run".into(), json!({ "type": "boolean" }));
                }
                _ => {}
            }
        }
    }

    // Add L2-exclusive domain workflows + full tmv_view + tmv_job + tmv_help + L3 trio!
    tools.push(json!({
        "name": "tmv_wedge",
        "description": "Production missing-wedge compensation (`tomo::pipeline::wedge`, never `wedge_d1`). Always resolves dataset CTF before applying whitelisted overrides; non-default params are tagged `NON_DEFAULT_CONFIG`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input": { "type": "string", "description": "Path to tomogram `.mrc` (or dataset)." },
                "even": { "type": "string", "description": "Optional even-half tomogram `.mrc`." },
                "odd": { "type": "string", "description": "Optional odd-half tomogram `.mrc`." },
                "out": { "type": "string", "description": "Guarded output `.mrc` path." },
                "single": { "type": "boolean", "description": "Run single-volume IsoNet mode when true halves are unavailable." },
                "self_wiener": { "type": "boolean", "description": "Apply self-consistent 3D Wiener display filtering." },
                "bfactor": { "type": "number", "description": "Optional display B-factor (Å²) compensation." },
                "pixel": { "type": "number", "description": "Pixel size in Å/px if missing from header." },
                "tilt_min_deg": { "type": "number", "description": "Minimum tilt angle (deg, default -60)." },
                "tilt_max_deg": { "type": "number", "description": "Maximum tilt angle (deg, default +60)." },
                "emit_pyramid": { "type": "string", "enum": ["wiener", "raw", "off"], "description": "Persist intermediate x2/x4 OctaWedge pyramid scales for downstream true multi-volume autoseg (default `wiener`)." },
                "iterations": { "type": "integer", "minimum": 1, "maximum": 20 },
                "steps": { "type": "integer", "minimum": 50, "maximum": 20000 },
                "dry_run": { "type": "boolean" },
                "wait_s": { "type": "integer", "minimum": 0, "maximum": 45 }
            },
            "required": ["input"],
            "additionalProperties": false
        }
    }));

    tools.push(json!({
        "name": "tmv_motion",
        "description": "Movie frame motion correction & dose weighting (`motion::series`) for `.mdoc` tilt series or movie folders, with optional even/odd frame half splitting.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input": { "type": "string", "description": "Path to `.mdoc`, movie file, or folder of movies." },
                "out": { "type": "string", "description": "Guarded output directory." },
                "pixel": { "type": "number" },
                "kv": { "type": "number" },
                "dose": { "type": "number", "description": "Total dose in e/Å² per movie." },
                "gain": { "type": "string", "description": "Gain reference path." },
                "eer_groups": { "type": "integer", "minimum": 1, "maximum": 256 },
                "halves": { "type": "boolean", "description": "Emit true even/odd frame-split halves." },
                "fresh": { "type": "boolean" },
                "dry_run": { "type": "boolean" },
                "wait_s": { "type": "integer", "minimum": 0, "maximum": 45 }
            },
            "required": ["input"],
            "additionalProperties": false
        }
    }));

    let dock_domain_schema = json!({
        "type": "object",
        "properties": {
            "kind": { "type": "string", "enum": ["auto", "free", "anchor", "surface", "track"] },
            "layer": { "type": "string" },
            "reference_layer": { "type": "string" },
            "side": { "type": "string", "enum": ["inside", "outside", "toward_layer", "away_from_layer", "both"] },
            "at_a": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
            "radius_a": { "type": "number", "minimum": 0 },
            "anchors_file": { "type": "string" },
            "roi_vox": { "type": "array", "items": { "type": "integer" }, "minItems": 6, "maxItems": 6 },
            "height_a": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 },
            "distance_range_a": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 },
            "k1_min_inv_nm": { "type": "number" },
            "k1_max_inv_nm": { "type": "number" },
            "k2_min_inv_nm": { "type": "number" },
            "k2_max_inv_nm": { "type": "number" },
            "tilt_max_deg": { "type": "number", "minimum": 0, "maximum": 90 },
            "spin_step_deg": { "type": "number", "minimum": 5, "maximum": 90 }
        },
        "additionalProperties": false
    });

    tools.push(json!({
        "name": "tmv_dock",
        "description": "Domain Pro cryo-EM/ET docking & back-mapping (closed typed DTO, zero oneOf; see `tmv_help(topic=\"recipe/docking\")`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input": { "type": "string" },
                "model": { "type": "string" },
                "labels": { "type": "string" },
                "proposal_map": { "type": "string" },
                "preset": { "type": "string", "enum": ["auto", "et_in_situ", "et_membrane", "spa_highres", "sta_medium"] },
                "multiplicity": { "type": "string", "enum": ["single", "many"] },
                "symmetry": { "type": "string" },
                "top_k": { "type": "integer", "minimum": 1, "maximum": 128 },
                "pixel": { "type": "number" },
                "resolution_a": { "type": "number" },
                "tilts_deg": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 },
                "tilt_axis_deg": { "type": "number" },
                "polarity": { "type": "string", "enum": ["auto", "dark", "bright"] },
                "min_plddt": { "type": "number", "minimum": 0, "maximum": 100 },
                "domain": dock_domain_schema,
                "out": { "type": "string" },
                "out_cif": { "type": "string" },
                "out_sta_csv": { "type": "string" },
                "dry_run": { "type": "boolean" },
                "wait_s": { "type": "integer", "minimum": 0, "maximum": 45 },
                "idempotency_key": { "type": "string" }
            },
            "required": ["input", "model"],
            "additionalProperties": false
        }
    }));

    tools.push(json!({
        "name": "tmv_view",
        "description": "Pure-Rust visual QC sheet (`audit|slices|fft|overlay|compare|ctf|dock`) returning annotated PNG (<=1024px, <=256 KiB) + exact geometry/FFT/docking metrics.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input": { "type": "string" },
                "preset": { "type": "string", "enum": ["audit", "slices", "fft", "overlay", "compare", "ctf", "dock"] },
                "at": { "type": "array", "items": { "type": "integer" }, "minItems": 3, "maxItems": 3, "description": "Center slice [x, y, z]." },
                "slab_nm": { "type": "number", "description": "Thick-slab averaging depth in nm." },
                "roi": { "type": "array", "items": { "type": "integer" }, "minItems": 6, "maxItems": 6, "description": "Half-open [x0,y0,z0,x1,y1,z1]." },
                "labels": { "type": "string", "description": "16-bit `.labels.tif` for `overlay`." },
                "compare": { "type": "string", "description": "Second `.mrc` for shared-contrast `compare`." },
                "dock": { "type": "string", "description": "Authoritative `.dock.json` manifest for `dock` QC." },
                "pixel": { "type": "number" },
                "size": { "type": "integer", "minimum": 256, "maximum": 1024 },
                "inline": { "type": "boolean", "description": "Return inline MCP image block (default true)." },
                "save": { "type": "string", "description": "Optional guarded output `.png` path." }
            },
            "required": ["input"],
            "additionalProperties": false
        },
        "annotations": { "readOnlyHint": true }
    }));

    tools.push(tmv_job_schema_compact());
    tools.push(tmv_help_schema_compact());
    tools.extend(l3_trio_compact());
    tools
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::estimate_tokens;

    fn assert_strict_closed_schema(node: &Value, path: &str) {
        if node.get("oneOf").is_some() || node.get("anyOf").is_some() || node.get("$ref").is_some() {
            panic!("{path}: forbidden oneOf/anyOf/$ref in MCP schema");
        }
        if node.get("type").and_then(Value::as_str) == Some("object") {
            assert_eq!(
                node.get("additionalProperties"),
                Some(&json!(false)),
                "{path}: missing additionalProperties: false"
            );
            let props = node
                .get("properties")
                .and_then(Value::as_object)
                .unwrap_or_else(|| panic!("{path}: untyped empty object without properties!"));
            assert!(!props.is_empty(), "{path}: empty properties object forbidden!");
            for (k, v) in props {
                assert_ne!(k, "overrides_json", "{path}: forbidden overrides_json bypass!");
                assert_strict_closed_schema(v, &format!("{path}.{k}"));
            }
        }
        if let Some(items) = node.get("items") {
            assert_strict_closed_schema(items, &format!("{path}[]"));
        }
    }

    #[test]
    fn all_profiles_pass_strict_closed_schema_and_token_ceilings() {
        for prof in [
            Profile::L1,
            Profile::Standard,
            Profile::Legacy,
            Profile::L2,
            Profile::L3Native,
        ] {
            let tools = tool_definitions_for_profile(prof);
            for t in &tools {
                let name = t["name"].as_str().unwrap();
                assert_strict_closed_schema(&t["inputSchema"], &format!("{}:{name}", prof.as_str()));
            }
            let compact = serde_json::to_string(&json!({ "tools": tools })).unwrap();
            let toks = estimate_tokens(&compact);
            assert!(
                toks <= prof.token_ceiling(),
                "profile `{}` tools/list estimated {} tokens > ceiling {}",
                prof.as_str(),
                toks,
                prof.token_ceiling()
            );
            let instr_toks = estimate_tokens(profile_instructions(prof));
            assert!(
                instr_toks <= 200,
                "profile `{}` instructions {} tokens > 200",
                prof.as_str(),
                instr_toks
            );
        }
        assert_eq!(tool_definitions_for_profile(Profile::L1).len(), 12);
        assert_eq!(tool_definitions_for_profile(Profile::Standard).len(), 15);
        assert_eq!(tool_definitions_for_profile(Profile::L2).len(), 28);
    }
}
