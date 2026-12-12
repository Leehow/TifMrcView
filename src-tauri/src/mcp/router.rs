//! Profile-aware MCP tool router:
//! - Validates arguments strictly against the active profile's closed schema (`E_INVALID_ARGS` + `valid_keys`).
//! - Executes fast pure-CPU tools inline (NEVER initializing GPU in the MCP server!).
//! - Dispatches heavy/GPU/DAG tools to isolated `tmv job-worker` subprocesses with phase-exact cancellation.
//! - Encodes compact non-pretty JSON in `content[0].text`, June-only `structuredContent`,
//!   and inline PNG `image` blocks for `tmv_view` & `view.sheet`.
//! - Attaches `diagnose()` verdicts & profile-validated `flags[].next[]`.

use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};

use super::session::Session;
use crate::artifacts::{guard_output, SystemMemory};
use crate::cli::exec_for_mcp;
use crate::contract::{
    find_op, help_page, search_ops, tool_names_for_profile, validate_tool_args, ErrorCode,
    TmvError,
};
use crate::jobs::{CancelPhase, JobState, WaitOutcome};
use crate::qc::{
    adapt_flags_for_profile, diagnose_autoseg, diagnose_denoise, diagnose_inspect, diagnose_tomo,
    diagnose_view, render_view_sheet, ViewPreset, ViewRequest,
};

pub fn dispatch_tool_call(
    session: &Arc<Session>,
    name: &str,
    args: &Value,
    progress_token: Option<&Value>,
    cancel_flag: &Arc<AtomicBool>,
) -> Value {
    if let Err(err) = validate_tool_args(session.profile(), name, args) {
        return encode_tool_err(session, &err);
    }

    // Inline pure-CPU tools (ZERO GPU initialization inside MCP server process!)
    match name {
        "tmv_help" => {
            let topic = str_arg(args, "topic");
            return match help_page(topic, session.profile()) {
                Ok(v) => encode_tool_ok(session, v, None),
                Err(e) => encode_tool_err(session, &TmvError::from_anyhow(&e)),
            };
        }
        "tmv_ops" => {
            if let Some(op_id) = str_arg(args, "op") {
                return match find_op(op_id) {
                    Some(op) => encode_tool_ok(
                        session,
                        json!({ "ok": true, "op": op }),
                        None,
                    ),
                    None => encode_tool_err(
                        session,
                        &TmvError::new(
                            ErrorCode::EInvalidArgs,
                            format!("unknown operator `{op_id}`; call `tmv_ops({{}})` to search"),
                        ),
                    ),
                };
            }
            let res = search_ops(str_arg(args, "query"), str_arg(args, "category"), 8);
            return encode_tool_ok(session, res, None);
        }
        "tmv_job" => {
            return handle_job_tool(session, args, progress_token, cancel_flag);
        }
        "tmv_info" if !bool_arg(args, "capabilities") => {
            // NEVER touch `cli::gpu()` / Burn device inside the MCP server process!
            let res = inline_info_no_gpu_init(session);
            return encode_tool_ok(session, res, None);
        }
        "tmv_inspect" => {
            let res = (|| -> Result<Value> {
                let path = str_arg(args, "path").ok_or_else(|| anyhow!("missing required `path`"))?;
                let mut v = exec_for_mcp("inspect", &[path.to_string()])?;
                let (verdict, flags) = diagnose_inspect(path, &v);
                attach_diagnosis(&mut v, verdict, flags, session);
                Ok(v)
            })();
            return match res {
                Ok(v) => encode_tool_ok(session, v, None),
                Err(e) => encode_tool_err(session, &TmvError::from_anyhow(&e)),
            };
        }
        "tmv_view" => {
            return handle_view_tool(session, args);
        }
        _ => {}
    }

    // L3 operators (`tmv_op`, `tmv_pipeline`, `tmv_op_*`)
    if name == "tmv_op" || name == "tmv_pipeline" || name.starts_with("tmv_op_") {
        return handle_l3_tool(session, name, args, progress_token, cancel_flag);
    }

    // Pure-planning dry_run runs inline with ZERO side effects and ZERO GPU init!
    if bool_arg(args, "dry_run") && name != "tmv_figure" {
        let res = plan_dry_run(session, name, args);
        return match res {
            Ok(v) => encode_tool_ok(session, v, None),
            Err(e) => encode_tool_err(session, &TmvError::from_anyhow(&e)),
        };
    }

    // Convert MCP tool arguments -> canonical CLI `(cmd, argv)` with write-policy guards!
    let (cmd, argv) = match build_cli_invocation(session, name, args) {
        Ok(pair) => pair,
        Err(e) => return encode_tool_err(session, &TmvError::from_anyhow(&e)),
    };

    // Execute via isolated `tmv job-worker` subprocess (or in-process when unit-testing without binary).
    let wait_s = u64_arg(args, "wait_s")
        .unwrap_or(session.opts.default_wait_s)
        .min(session.opts.max_wait_s);
    let idem_key = str_arg(args, "idempotency_key").map(str::to_string);

    if session.opts.in_process_workers || (name == "tmv_figure" && bool_arg(args, "dry_run")) {
        return match exec_for_mcp(&cmd, &argv) {
            Ok(mut v) => {
                post_diagnose(name, args, &mut v, session);
                encode_tool_ok(session, v, None)
            }
            Err(e) => encode_tool_err(session, &TmvError::from_anyhow(&e)),
        };
    }

    run_via_worker_job(
        session,
        name,
        "cli",
        Some(cmd),
        argv,
        None,
        idem_key,
        wait_s,
        args,
        progress_token,
        cancel_flag,
    )
}

fn inline_info_no_gpu_init(session: &Session) -> Value {
    let mem = SystemMemory::detect();
    let ch = crate::figure_render::find_chromium();
    let discovered_gpus = crate::resources::discover();
    let card = discovered_gpus.first().map(|g| g.name.clone());
    let gpu_label = if cfg!(target_os = "macos") {
        "Metal (deferred to worker)"
    } else if !discovered_gpus.is_empty() {
        "CUDA/GPU (deferred to worker)"
    } else {
        "CPU"
    };
    json!({
        "ok": true,
        "command": "info",
        "version": crate::cli::VERSION,
        "profile": session.profile().as_str(),
        "gpu": gpu_label,
        "gpuInitInMcpProcess": false,
        "card": card,
        "gpusDetected": discovered_gpus.len(),
        "threads": rayon::current_num_threads(),
        "memory": {
            "totalRamGib": (mem.total_ram_bytes as f64 / (1u64 << 30) as f64 * 10.0).round() / 10.0,
            "unifiedMemory": mem.unified_memory,
            "safeHostBudgetGib": (mem.safe_host_budget_bytes as f64 / (1u64 << 30) as f64 * 10.0).round() / 10.0,
            "safeGpuBudgetGib": (mem.safe_gpu_budget_bytes as f64 / (1u64 << 30) as f64 * 10.0).round() / 10.0,
        },
        "denoiseMethods": ["icosym", "n2v", "nad3d", "nlm", "diffusion", "gaussian", "median"],
        "mcp": true,
        "membraneModel": crate::membrane::model_path(),
        "figureRenderer": {
            "available": ch.is_some(),
            "runner": ch.as_ref().map(|_| "chrome"),
            "path": ch.map(|p| p.to_string_lossy().into_owned()),
            "hint": "pass `capabilities: true` to run an isolated WebGL2 probe"
        }
    })
}

fn handle_view_tool(session: &Arc<Session>, args: &Value) -> Value {
    let pol = session.policy_snapshot();
    let res = (|| -> Result<(Value, Option<String>)> {
        let input = str_arg(args, "input").ok_or_else(|| anyhow!("missing required `input`"))?;
        let preset = ViewPreset::parse(str_arg(args, "preset").unwrap_or("audit"))?;
        let at = args.get("at").and_then(Value::as_array).and_then(|a| {
            if a.len() == 3 {
                Some([
                    a[0].as_u64()? as usize,
                    a[1].as_u64()? as usize,
                    a[2].as_u64()? as usize,
                ])
            } else {
                None
            }
        });
        let roi = args.get("roi").and_then(Value::as_array).and_then(|a| {
            if a.len() == 6 {
                Some([
                    a[0].as_u64()? as usize,
                    a[1].as_u64()? as usize,
                    a[2].as_u64()? as usize,
                    a[3].as_u64()? as usize,
                    a[4].as_u64()? as usize,
                    a[5].as_u64()? as usize,
                ])
            } else {
                None
            }
        });
        let inline = args.get("inline").and_then(Value::as_bool).unwrap_or(true);
        let vr = render_view_sheet(
            &ViewRequest {
                input: input.to_string(),
                preset,
                at,
                slab_nm: num_arg(args, "slab_nm"),
                roi,
                labels: str_arg(args, "labels").map(str::to_string),
                compare: str_arg(args, "compare").map(str::to_string),
                dock: str_arg(args, "dock").map(str::to_string),
                pixel_override: num_arg(args, "pixel"),
                max_size: u64_arg(args, "size").unwrap_or(768) as u32,
                inline,
                save: str_arg(args, "save").map(str::to_string),
            },
            Some(&pol),
        )?;
        let (verdict, flags) = diagnose_view(input, &vr.metrics);
        let mut payload = json!({
            "ok": true,
            "command": "view",
            "preset": vr.preset,
            "input": vr.input,
            "widthPx": vr.width_px,
            "heightPx": vr.height_px,
            "pngBytes": vr.png_bytes,
            "savedPath": vr.saved_path,
            "metrics": vr.metrics,
        });
        attach_diagnosis(&mut payload, verdict, flags, session);
        Ok((payload, vr.png_base64))
    })();

    match res {
        Ok((val, png_b64)) => encode_tool_ok(session, val, png_b64),
        Err(e) => encode_tool_err(session, &TmvError::from_anyhow(&e)),
    }
}

fn handle_job_tool(
    session: &Arc<Session>,
    args: &Value,
    progress_token: Option<&Value>,
    cancel_flag: &Arc<AtomicBool>,
) -> Value {
    let action = str_arg(args, "action").unwrap_or("status");
    let res: Result<Value> = (|| match action {
        "list" => {
            let jobs = session.jobs.list(25)?;
            Ok(json!({ "ok": true, "jobs": jobs }))
        }
        "status" => {
            let id = str_arg(args, "job_id").ok_or_else(|| anyhow!("E_INVALID_ARGS: `tmv_job(status)` requires `job_id`"))?;
            let after = u64_arg(args, "after_seq").unwrap_or(0);
            let st = session.jobs.status(id, after)?;
            Ok(json!({ "ok": true, "job": st }))
        }
        "cancel" => {
            let id = str_arg(args, "job_id").ok_or_else(|| anyhow!("E_INVALID_ARGS: `tmv_job(cancel)` requires `job_id`"))?;
            let st = session.jobs.cancel(id)?;
            Ok(json!({ "ok": true, "cancelled": true, "job": st }))
        }
        "log" => {
            let id = str_arg(args, "job_id").ok_or_else(|| anyhow!("E_INVALID_ARGS: `tmv_job(log)` requires `job_id`"))?;
            let log = session.jobs.log(id, 40)?;
            Ok(json!({ "ok": true, "log": log }))
        }
        "wait" => {
            let id = str_arg(args, "job_id").ok_or_else(|| anyhow!("E_INVALID_ARGS: `tmv_job(wait)` requires `job_id`"))?;
            let after = u64_arg(args, "after_seq").unwrap_or(0);
            let wait_s = u64_arg(args, "wait_s")
                .unwrap_or(session.opts.default_wait_s)
                .min(session.opts.max_wait_s);
            let mut last_emit = Instant::now() - Duration::from_secs(2);
            let outcome = session.jobs.wait(
                id,
                after,
                wait_s,
                CancelPhase::WaitPostHandle,
                cancel_flag,
                |ev| {
                    if let Some(tok) = progress_token {
                        if last_emit.elapsed() >= Duration::from_secs(1) || ev.done == ev.total {
                            last_emit = Instant::now();
                            session.send_progress(tok, ev.seq, None, Some(&ev.stage));
                        }
                    }
                },
            )?;
            match outcome {
                WaitOutcome::Finished(st) => Ok(json!({ "ok": st.record.state != JobState::Failed, "done": true, "job": st })),
                WaitOutcome::Running(st) => Ok(json!({ "ok": true, "done": false, "job": st, "hint": "Job still running; call `tmv_job(action=\"wait\", job_id, after_seq)` to continue." })),
                WaitOutcome::Detached(st) => {
                    session.send_log_message(
                        "info",
                        &format!("Detached wait on job `{id}`; background worker is still running. Call `tmv_job({{\"action\":\"cancel\",\"job_id\":\"{id}\"}})` to stop it."),
                    );
                    Ok(json!({ "ok": true, "done": false, "detached": true, "job": st }))
                }
                WaitOutcome::CancelledKilled(st) => Ok(json!({ "ok": false, "cancelled": true, "job": st })),
            }
        }
        other => Err(anyhow!("E_INVALID_ARGS: unknown `tmv_job` action `{other}`")),
    })();
    match res {
        Ok(v) => encode_tool_ok(session, v, None),
        Err(e) => encode_tool_err(session, &TmvError::from_anyhow(&e)),
    }
}

fn handle_l3_tool(
    session: &Arc<Session>,
    name: &str,
    args: &Value,
    progress_token: Option<&Value>,
    cancel_flag: &Arc<AtomicBool>,
) -> Value {
    let pol = session.policy_snapshot();
    let (kind, payload) = if name == "tmv_pipeline" {
        ("pipeline", args.clone())
    } else if let Some(suffix) = name.strip_prefix("tmv_op_") {
        let op_id = suffix.replacen('_', ".", 1);
        let mut obj = args.as_object().cloned().unwrap_or_default();
        obj.insert("op".into(), json!(op_id));
        ("op", Value::Object(obj))
    } else {
        ("op", args.clone())
    };

    // Fast static validation BEFORE spawning a worker!
    if kind == "pipeline" {
        match serde_json::from_value::<crate::pipeline_dag::PipelineSpec>(payload.clone()) {
            Ok(spec) => {
                if let Err(e) = crate::pipeline_dag::validate_pipeline(&spec) {
                    return encode_tool_err(session, &TmvError::from_anyhow(&e));
                }
            }
            Err(e) => {
                return encode_tool_err(
                    session,
                    &TmvError::new(ErrorCode::EInvalidArgs, format!("invalid pipeline spec: {e}")),
                );
            }
        }
    }

    let is_dry = bool_arg(args, "dry_run");
    if is_dry || session.opts.in_process_workers {
        let res = match kind {
            "pipeline" => crate::pipeline_dag::exec_pipeline_json(&payload, &pol, &|_, _, _| {}),
            _ => crate::pipeline_dag::exec_single_op_json(&payload, &pol, &|_, _, _| {}),
        };
        return match res {
            Ok(mut v) => {
                let png = v
                    .get("viewImage")
                    .and_then(|x| x.get("pngBase64"))
                    .and_then(Value::as_str)
                    .map(str::to_string);
                if let Some(obj) = v.get_mut("viewImage").and_then(Value::as_object_mut) {
                    obj.remove("pngBase64");
                }
                encode_tool_ok(session, v, png)
            }
            Err(e) => encode_tool_err(session, &TmvError::from_anyhow(&e)),
        };
    }

    let wait_s = u64_arg(args, "wait_s")
        .unwrap_or(session.opts.default_wait_s)
        .min(session.opts.max_wait_s);
    run_via_worker_job(
        session,
        name,
        kind,
        None,
        vec![],
        Some(payload),
        None,
        wait_s,
        args,
        progress_token,
        cancel_flag,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_via_worker_job(
    session: &Arc<Session>,
    tool_name: &str,
    kind: &str,
    cli_command: Option<String>,
    cli_args: Vec<String>,
    payload: Option<Value>,
    idempotency_key: Option<String>,
    wait_s: u64,
    orig_args: &Value,
    progress_token: Option<&Value>,
    cancel_flag: &Arc<AtomicBool>,
) -> Value {
    let pol = session.policy_snapshot();
    let sub = match session.jobs.submit(
        tool_name,
        kind,
        cli_command,
        cli_args,
        payload,
        idempotency_key,
        &pol,
    ) {
        Ok(s) => s,
        Err(e) => return encode_tool_err(session, &TmvError::from_anyhow(&e)),
    };

    let mut last_emit = Instant::now() - Duration::from_secs(2);
    let waited = match session.jobs.wait(
        &sub.job_id,
        0,
        wait_s,
        CancelPhase::SubmitPreHandle, // Pre-handle cancel MUST kill worker (no orphaned GPU jobs)!
        cancel_flag,
        |ev| {
            if let Some(tok) = progress_token {
                if last_emit.elapsed() >= Duration::from_secs(1) || ev.done == ev.total {
                    last_emit = Instant::now();
                    session.send_progress(tok, ev.seq, None, Some(&ev.stage));
                }
            }
        },
    ) {
        Ok(w) => w,
        Err(e) => return encode_tool_err(session, &TmvError::from_anyhow(&e)),
    };

    match waited {
        WaitOutcome::Finished(st) => {
            if st.record.state == JobState::Failed {
                let msg = st.record.error.unwrap_or_else(|| "job failed".into());
                return encode_tool_err(
                    session,
                    &TmvError::new(ErrorCode::from_message(&msg), msg),
                );
            }
            if st.record.state == JobState::Cancelled {
                return encode_tool_err(
                    session,
                    &TmvError::new(ErrorCode::ECancelled, "job was cancelled"),
                );
            }
            let mut val = st.result.unwrap_or_else(|| json!({ "ok": true, "jobId": sub.job_id }));
            if let Some(obj) = val.as_object_mut() {
                obj.insert("jobId".into(), json!(sub.job_id));
            }
            let png = val
                .get("viewImage")
                .and_then(|x| x.get("pngBase64"))
                .and_then(Value::as_str)
                .map(str::to_string);
            if let Some(obj) = val.get_mut("viewImage").and_then(Value::as_object_mut) {
                obj.remove("pngBase64");
            }
            post_diagnose(tool_name, orig_args, &mut val, session);
            encode_tool_ok(session, val, png)
        }
        WaitOutcome::Running(st) => encode_tool_ok(
            session,
            json!({
                "ok": true,
                "async": true,
                "jobId": sub.job_id,
                "reused": sub.reused,
                "state": st.record.state,
                "lastSeq": st.last_seq,
                "events": st.events,
                "next": [{
                    "tool": "tmv_job",
                    "args": { "action": "wait", "job_id": sub.job_id, "after_seq": st.last_seq },
                    "why": "Wait for background job completion"
                }]
            }),
            None,
        ),
        WaitOutcome::CancelledKilled(_) => encode_tool_err(
            session,
            &TmvError::new(
                ErrorCode::ECancelled,
                format!("request cancelled before job_id handoff; worker `{}` terminated cleanly", sub.job_id),
            ),
        ),
        WaitOutcome::Detached(st) => encode_tool_ok(session, json!({ "ok": true, "detached": true, "job": st }), None),
    }
}

fn plan_dry_run(session: &Session, name: &str, args: &Value) -> Result<Value> {
    let pol = session.policy_snapshot();
    // Validate write paths cleanly without creating or writing any file!
    if let Some(out) = str_arg(args, "out") {
        let inp = str_arg(args, "input").map(Path::new);
        let allow_merge = bool_arg(args, "merge_into_labels");
        let _ = guard_output(Some(&pol), Path::new(out), inp, allow_merge)?;
    }
    if name == "tmv_dock" {
        let mut req = crate::dock::DockRequest::default();
        req.input = str_arg(args, "input").unwrap_or("").to_string();
        req.model = str_arg(args, "model").unwrap_or("").to_string();
        req.labels = str_arg(args, "labels").map(str::to_string);
        req.proposal_map = str_arg(args, "proposal_map").map(str::to_string);
        if let Some(t) = str_arg(args, "target") {
            req.domain.kind = t.to_string();
        }
        if let Some(d) = args.get("domain") {
            if let Some(k) = str_arg(d, "kind") { req.domain.kind = k.to_string(); }
            if let Some(l) = str_arg(d, "layer") { req.domain.layer = Some(l.to_string()); }
            if let Some(af) = str_arg(d, "anchors_file") { req.domain.anchors_file = Some(af.to_string()); }
        }
        req.pixel_override = num_arg(args, "pixel");
        req.resolution_a = num_arg(args, "resolution_a");
        if let Some(p) = crate::dock::plan(&req).ok() {
            return Ok(json!({
                "ok": true,
                "dryRun": true,
                "tool": name,
                "profile": session.profile().as_str(),
                "plan": p,
                "sideEffects": "none",
            }));
        }
    }
    let input = str_arg(args, "input").or_else(|| str_arg(args, "folder"));
    let mut header_info = Value::Null;
    let mut est_voxels = 0u64;
    if let Some(inp) = input {
        if Path::new(inp).is_file() {
            if let Ok(img) = crate::tomo::pipeline::open(inp) {
                let info = img.info();
                est_voxels = info.width as u64 * info.height as u64 * info.size_z.max(1) as u64;
                header_info = json!({
                    "dims": [info.width, info.height, info.size_z],
                    "pixelA": crate::tomo::output::pixel_a(&img),
                    "spacingCalibrated": crate::tomo::output::pixel_known(&img).is_some(),
                });
            }
        }
    }
    let sys = SystemMemory::detect();
    let host_est = est_voxels.saturating_mul(16);
    let gpu_est = if matches!(name, "tmv_tomo" | "tmv_denoise" | "tmv_wedge" | "tmv_autoseg" | "tmv_membranes") {
        (est_voxels.saturating_mul(12)).max(512 << 20)
    } else {
        0
    };
    let budget = crate::artifacts::memory::check_budget(&sys, host_est, gpu_est, name == "tmv_figure", 0, 0);
    Ok(json!({
        "ok": true,
        "dryRun": true,
        "tool": name,
        "profile": session.profile().as_str(),
        "input": input,
        "header": header_info,
        "memoryBudget": budget,
        "sideEffects": "none",
    }))
}

fn build_cli_invocation(session: &Session, name: &str, args: &Value) -> Result<(String, Vec<String>)> {
    let pol = session.policy_snapshot();
    let check_out = |out: Option<&str>, input: Option<&str>, allow_merge: bool| -> Result<()> {
        if let Some(o) = out {
            let _ = guard_output(Some(&pol), Path::new(o), input.map(Path::new), allow_merge)?;
        }
        Ok(())
    };

    // Flatten optional Standard `tune` sub-object into top-level lookups cleanly.
    let tune = args.get("tune");
    let s_arg = |k: &str| -> Option<&str> {
        str_arg(args, k).or_else(|| tune.and_then(|t| str_arg(t, k)))
    };
    let b_arg = |k: &str| -> bool {
        bool_arg(args, k) || tune.is_some_and(|t| bool_arg(t, k))
    };
    let n_arg = |k: &str| -> Option<f64> {
        num_arg(args, k).or_else(|| tune.and_then(|t| num_arg(t, k)))
    };
    let u_arg = |k: &str| -> Option<u64> {
        u64_arg(args, k).or_else(|| tune.and_then(|t| u64_arg(t, k)))
    };

    match name {
        "tmv_info" => {
            let mut argv = Vec::new();
            if b_arg("capabilities") {
                argv.push("--capabilities".into());
            }
            Ok(("info".into(), argv))
        }
        "tmv_denoise" => {
            let input = s_arg("input").ok_or_else(|| anyhow!("missing required `input`"))?;
            check_out(s_arg("out"), Some(input), false)?;
            check_out(s_arg("save_model"), Some(input), false)?;
            let mut argv = vec![input.to_string()];
            push_opt(&mut argv, "method", s_arg("method"));
            push_opt(&mut argv, "even", s_arg("even"));
            push_opt(&mut argv, "odd", s_arg("odd"));
            push_opt(&mut argv, "model", s_arg("model"));
            push_opt(&mut argv, "save-model", s_arg("save_model"));
            push_u64(&mut argv, "steps", u_arg("steps"));
            if b_arg("rh_guard") { argv.push("--rh-guard".into()); }
            push_opt(&mut argv, "infer", s_arg("infer"));
            if args.get("recal").and_then(Value::as_bool) == Some(false) { argv.push("--no-recal".into()); }
            if b_arg("no_halves") { argv.push("--no-halves".into()); }
            push_num(&mut argv, "strength", n_arg("strength"));
            push_u64(&mut argv, "iterations", u_arg("iterations"));
            push_opt(&mut argv, "out", s_arg("out"));
            Ok(("denoise".into(), argv))
        }
        "tmv_denoise_batch" => {
            let mut files: Vec<String> = Vec::new();
            if let Some(arr) = args.get("inputs").and_then(Value::as_array) {
                for v in arr {
                    if let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                        files.push(s.to_string());
                    }
                }
            }
            if let Some(dir) = str_arg(args, "directory") {
                let ext = str_arg(args, "extension").unwrap_or("mrc").trim_start_matches('.').to_ascii_lowercase();
                let mut found: Vec<String> = Vec::new();
                for entry in std::fs::read_dir(dir)? {
                    let p = entry?.path();
                    if !p.is_file() { continue; }
                    let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    if fname.ends_with("_even.mrc") || fname.ends_with("_odd.mrc") || fname.ends_with("_icosym.mrc") || fname.ends_with("_denoised.mrc") {
                        continue;
                    }
                    if p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case(&ext)) {
                        found.push(p.to_string_lossy().into_owned());
                    }
                }
                found.sort();
                files.extend(found);
            }
            if files.is_empty() {
                bail!("E_INVALID_ARGS: provide `inputs` or `directory`");
            }
            check_out(s_arg("save_model"), None, false)?;
            let mut argv = files;
            argv.push("--method".into());
            argv.push("icosym".into());
            push_opt(&mut argv, "model", s_arg("model"));
            push_opt(&mut argv, "save-model", s_arg("save_model"));
            push_u64(&mut argv, "steps", u_arg("steps"));
            if b_arg("rh_guard") { argv.push("--rh-guard".into()); }
            if args.get("recal").and_then(Value::as_bool) == Some(false) { argv.push("--no-recal".into()); }
            if b_arg("no_halves") { argv.push("--no-halves".into()); }
            push_num(&mut argv, "strength", n_arg("strength"));
            Ok(("denoise".into(), argv))
        }
        "tmv_tomo" => {
            let input = s_arg("input").ok_or_else(|| anyhow!("missing required `input`"))?;
            let mut argv = vec![input.to_string()];
            push_opt(&mut argv, "for", s_arg("purpose"));
            push_opt(&mut argv, "steps", s_arg("steps"));
            push_opt(&mut argv, "denoise", s_arg("denoise"));
            push_opt(&mut argv, "denoise-model", s_arg("denoise_model"));
            push_num(&mut argv, "pixel", n_arg("pixel"));
            if b_arg("fresh") { argv.push("--fresh".into()); }
            if b_arg("membranes") { argv.push("--membranes".into()); }
            // L2 recon overrides
            if let Some(recon) = args.get("recon").and_then(Value::as_object) {
                if let Some(m) = recon.get("method").and_then(Value::as_str) { push_opt(&mut argv, "recon-method", Some(m)); }
                if let Some(th) = recon.get("thickness").and_then(Value::as_u64) { push_u64(&mut argv, "thickness", Some(th)); }
                if let Some(zo) = recon.get("z_offset").and_then(Value::as_i64) { argv.push(format!("--z-offset={zo}")); }
                if let Some(ys) = recon.get("y_slope").and_then(Value::as_f64) { argv.push(format!("--y-slope={ys}")); }
            } else {
                push_num(&mut argv, "y-slope", n_arg("y_slope"));
                push_u64(&mut argv, "thickness", u_arg("thickness"));
            }
            Ok(("tomo".into(), argv))
        }
        "tmv_wedge" => {
            let input = s_arg("input").ok_or_else(|| anyhow!("missing required `input`"))?;
            check_out(s_arg("out"), Some(input), false)?;
            let mut argv = vec![input.to_string()];
            push_opt(&mut argv, "even", s_arg("even"));
            push_opt(&mut argv, "odd", s_arg("odd"));
            push_opt(&mut argv, "out", s_arg("out"));
            if b_arg("single") { argv.push("--single".into()); }
            if b_arg("self_wiener") { argv.push("--self-wiener".into()); }
            push_num(&mut argv, "bfactor", n_arg("bfactor"));
            push_num(&mut argv, "pixel", n_arg("pixel"));
            push_num(&mut argv, "tilt-min", n_arg("tilt_min_deg"));
            push_num(&mut argv, "tilt-max", n_arg("tilt_max_deg"));
            push_opt(&mut argv, "emit-pyramid", s_arg("emit_pyramid"));
            push_u64(&mut argv, "iterations", u_arg("iterations"));
            push_u64(&mut argv, "steps", u_arg("steps"));
            Ok(("wedge".into(), argv))
        }
        "tmv_motion" => {
            let input = s_arg("input").ok_or_else(|| anyhow!("missing required `input`"))?;
            check_out(s_arg("out"), Some(input), false)?;
            let mut argv = vec![input.to_string()];
            push_opt(&mut argv, "out", s_arg("out"));
            push_num(&mut argv, "pixel", n_arg("pixel"));
            push_num(&mut argv, "kv", n_arg("kv"));
            push_num(&mut argv, "dose", n_arg("dose"));
            push_opt(&mut argv, "gain", s_arg("gain"));
            push_u64(&mut argv, "eer-groups", u_arg("eer_groups"));
            if b_arg("halves") { argv.push("--halves".into()); }
            if b_arg("fresh") { argv.push("--fresh".into()); }
            Ok(("motion".into(), argv))
        }
        "tmv_membranes" => {
            let input = s_arg("input").ok_or_else(|| anyhow!("missing required `input`"))?;
            check_out(s_arg("out"), Some(input), b_arg("merge_into_labels"))?;
            let mut argv = vec![input.to_string()];
            push_opt(&mut argv, "model", s_arg("model"));
            push_opt(&mut argv, "out", s_arg("out"));
            if b_arg("merge_into_labels") { argv.push("--merge-into-labels".into()); }
            Ok(("membranes".into(), argv))
        }
        "tmv_autoseg" => {
            let input = s_arg("input").ok_or_else(|| anyhow!("missing required `input`"))?;
            let merge = b_arg("merge_into_labels");
            check_out(s_arg("out"), Some(input), merge)?;
            let mut argv = vec![input.to_string()];
            push_opt(&mut argv, "out", s_arg("out"));
            let spec_prof = s_arg("specimen_profile").or_else(|| s_arg("profile"));
            push_opt(&mut argv, "profile", spec_prof);
            push_opt(&mut argv, "quality", s_arg("quality"));
            push_opt(&mut argv, "sam", s_arg("sam"));
            push_opt(&mut argv, "classes", s_arg("classes"));
            push_opt(&mut argv, "membrane-model", s_arg("membrane_model"));
            if b_arg("no_membrain") { argv.push("--no-membrain".into()); }
            push_opt(&mut argv, "require", s_arg("require"));
            push_opt(&mut argv, "rename", s_arg("rename"));
            push_opt(&mut argv, "filament-bridge", s_arg("filament_bridge"));
            push_opt(&mut argv, "filament-pyramid", s_arg("filament_pyramid"));
            push_opt(&mut argv, "filament-anchor", s_arg("filament_anchor"));
            push_num(&mut argv, "pixel", n_arg("pixel"));
            if b_arg("bright") { argv.push("--bright".into()); }
            push_num(&mut argv, "budget-s", n_arg("budget_s"));
            if b_arg("no_auto_pyramid_volumes") { argv.push("--no-auto-pyramid-volumes".into()); }
            if b_arg("require_pyramid_volumes") { argv.push("--require-pyramid-volumes".into()); }
            if let Some(arr) = args
                .get("pyramid_volumes")
                .or_else(|| tune.and_then(|t| t.get("pyramid_volumes")))
                .and_then(|v| v.as_array())
            {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        argv.push("--pyramid-volumes".into());
                        argv.push(s.to_string());
                    }
                }
            }
            if merge { argv.push("--merge-into-labels".into()); }
            Ok(("autoseg".into(), argv))
        }
        "tmv_seg_learn" => {
            let input = s_arg("input").ok_or_else(|| anyhow!("missing required `input`"))?;
            let scribbles = s_arg("scribbles").ok_or_else(|| anyhow!("missing required `scribbles`"))?;
            let out = s_arg("out").ok_or_else(|| anyhow!("missing required `out`"))?;
            check_out(Some(out), Some(input), false)?;
            let mut argv = vec![input.to_string()];
            push_opt(&mut argv, "scribbles", Some(scribbles));
            push_opt(&mut argv, "out", Some(out));
            push_num(&mut argv, "pixel", n_arg("pixel"));
            push_u64(&mut argv, "trees", u_arg("trees"));
            Ok(("seg-learn".into(), argv))
        }
        "tmv_seg_apply" => {
            let input = s_arg("input").ok_or_else(|| anyhow!("missing required `input`"))?;
            let model = s_arg("model").ok_or_else(|| anyhow!("missing required `model`"))?;
            let out = s_arg("out").ok_or_else(|| anyhow!("missing required `out`"))?;
            check_out(Some(out), Some(input), false)?;
            let mut argv = vec![input.to_string()];
            push_opt(&mut argv, "model", Some(model));
            push_opt(&mut argv, "out", Some(out));
            push_num(&mut argv, "pixel", n_arg("pixel"));
            push_num(&mut argv, "min-conf", n_arg("min_conf"));
            push_u64(&mut argv, "tile-xy", u_arg("tile_xy"));
            push_u64(&mut argv, "tile-z", u_arg("tile_z"));
            Ok(("seg-apply".into(), argv))
        }
        "tmv_seg_eval" => {
            let pred = s_arg("pred").ok_or_else(|| anyhow!("missing required `pred`"))?;
            let gt = s_arg("gt").ok_or_else(|| anyhow!("missing required `gt`"))?;
            check_out(s_arg("json"), Some(pred), false)?;
            let mut argv = vec![pred.to_string()];
            push_opt(&mut argv, "gt", Some(gt));
            push_num(&mut argv, "pixel", n_arg("pixel"));
            push_opt(&mut argv, "json", s_arg("json"));
            Ok(("seg-eval".into(), argv))
        }
        "tmv_ncc" => {
            let even = s_arg("even").ok_or_else(|| anyhow!("missing required `even`"))?;
            let odd = s_arg("odd").ok_or_else(|| anyhow!("missing required `odd`"))?;
            let out = s_arg("out").ok_or_else(|| anyhow!("missing required `out`"))?;
            check_out(Some(out), Some(even), false)?;
            let mut argv = vec![even.to_string(), odd.to_string()];
            push_opt(&mut argv, "out", Some(out));
            push_num(&mut argv, "window-a", n_arg("window_a"));
            push_num(&mut argv, "pixel", n_arg("pixel"));
            Ok(("ncc".into(), argv))
        }
        "tmv_ctf" => {
            let folder = s_arg("folder").ok_or_else(|| anyhow!("missing required `folder`"))?;
            let mut argv = vec![folder.to_string()];
            push_num(&mut argv, "pixel", n_arg("pixel"));
            push_num(&mut argv, "kv", n_arg("kv"));
            push_num(&mut argv, "dose", n_arg("dose"));
            push_opt(&mut argv, "gain", s_arg("gain"));
            if b_arg("fresh") { argv.push("--fresh".into()); }
            Ok(("ctf".into(), argv))
        }
        "tmv_sta" => {
            let mut argv = Vec::new();
            if let Some(arr) = args.get("inputs").and_then(Value::as_array) {
                for v in arr {
                    if let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                        argv.push(s.to_string());
                    }
                }
            }
            if argv.is_empty() { bail!("E_INVALID_ARGS: missing `inputs`"); }
            check_out(s_arg("out"), None, false)?;
            push_u64(&mut argv, "pick", u_arg("pick"));
            push_opt(&mut argv, "points", s_arg("points"));
            push_opt(&mut argv, "marks", s_arg("marks"));
            push_opt(&mut argv, "size", s_arg("size"));
            push_opt(&mut argv, "template", s_arg("template"));
            if b_arg("auto") { argv.push("--auto".into()); }
            if b_arg("kinds") { argv.push("--kinds".into()); }
            if b_arg("only") { argv.push("--only".into()); }
            push_opt(&mut argv, "keep", s_arg("keep"));
            push_opt(&mut argv, "out", s_arg("out"));
            push_num(&mut argv, "pixel", n_arg("pixel"));
            Ok(("sta".into(), argv))
        }
        "tmv_spa" => {
            let folder = s_arg("folder").ok_or_else(|| anyhow!("missing required `folder`"))?;
            let mut argv = vec![folder.to_string()];
            push_opt(&mut argv, "kind", s_arg("kind"));
            push_opt(&mut argv, "symmetry", s_arg("symmetry"));
            push_num(&mut argv, "pixel", n_arg("pixel"));
            push_num(&mut argv, "kv", n_arg("kv"));
            push_num(&mut argv, "dose", n_arg("dose"));
            push_opt(&mut argv, "gain", s_arg("gain"));
            if b_arg("fresh") { argv.push("--fresh".into()); }
            Ok(("spa".into(), argv))
        }
        "tmv_run" => {
            let input = s_arg("input").ok_or_else(|| anyhow!("missing required `input`"))?;
            let mut argv = vec![input.to_string()];
            push_num(&mut argv, "pixel", n_arg("pixel"));
            push_num(&mut argv, "kv", n_arg("kv"));
            if b_arg("fresh") { argv.push("--fresh".into()); }
            Ok(("run".into(), argv))
        }
        "tmv_iso" => {
            let input = s_arg("input").ok_or_else(|| anyhow!("missing required `input`"))?;
            check_out(s_arg("out"), Some(input), false)?;
            check_out(s_arg("glb"), Some(input), false)?;
            check_out(s_arg("obj"), Some(input), false)?;
            let mut argv = vec![input.to_string()];
            push_opt(&mut argv, "out", s_arg("out"));
            push_opt(&mut argv, "from", s_arg("from"));
            push_num(&mut argv, "sigma", n_arg("sigma"));
            push_num(&mut argv, "level", n_arg("level"));
            push_num(&mut argv, "volume-frac", n_arg("volume_frac"));
            if b_arg("bright") { argv.push("--bright".into()); }
            push_num(&mut argv, "smooth", n_arg("smooth"));
            push_u64(&mut argv, "stride", u_arg("stride"));
            if b_arg("cap") { argv.push("--cap".into()); }
            push_opt(&mut argv, "roi", s_arg("roi"));
            push_u64(&mut argv, "bin", u_arg("bin"));
            push_num(&mut argv, "pixel", n_arg("pixel"));
            push_num(&mut argv, "dust-size", n_arg("dust_size"));
            push_opt(&mut argv, "labels", s_arg("labels"));
            push_opt(&mut argv, "pdb", s_arg("pdb"));
            push_opt(&mut argv, "transform", s_arg("transform"));
            if b_arg("fitmap") { argv.push("--fitmap".into()); }
            push_opt(&mut argv, "scalar", s_arg("scalar"));
            push_opt(&mut argv, "scalar-volume", s_arg("scalar_volume"));
            push_num(&mut argv, "zone-radius", n_arg("zone_radius"));
            push_opt(&mut argv, "colormap", s_arg("colormap"));
            push_opt(&mut argv, "range", s_arg("range"));
            push_opt(&mut argv, "glb", s_arg("glb"));
            push_opt(&mut argv, "obj", s_arg("obj"));
            Ok(("iso".into(), argv))
        }
        "tmv_mol" => {
            let input = s_arg("input").ok_or_else(|| anyhow!("missing required `input`"))?;
            check_out(s_arg("out"), Some(input), false)?;
            let mut argv = vec![input.to_string()];
            push_opt(&mut argv, "out", s_arg("out"));
            push_opt(&mut argv, "ref", s_arg("ref"));
            push_opt(&mut argv, "repr", s_arg("repr"));
            push_num(&mut argv, "res", n_arg("res"));
            push_opt(&mut argv, "color", s_arg("color"));
            push_opt(&mut argv, "transform", s_arg("transform"));
            push_num(&mut argv, "scale", n_arg("scale"));
            push_num(&mut argv, "radius", n_arg("radius"));
            push_num(&mut argv, "pixel", n_arg("pixel"));
            Ok(("mol".into(), argv))
        }
        "tmv_dock" => {
            let input = s_arg("input").ok_or_else(|| anyhow!("missing required `input`"))?;
            let model = s_arg("model").ok_or_else(|| anyhow!("missing required `model`"))?;
            check_out(s_arg("out"), Some(input), false)?;
            check_out(s_arg("out_cif"), Some(model), false)?;
            check_out(s_arg("out_sta_csv"), Some(input), false)?;
            let mut argv = vec![input.to_string(), model.to_string()];
            push_opt(&mut argv, "labels", s_arg("labels"));
            push_opt(&mut argv, "proposal-map", s_arg("proposal_map"));
            push_opt(&mut argv, "preset", s_arg("preset"));
            push_opt(&mut argv, "multiplicity", s_arg("multiplicity"));
            push_opt(&mut argv, "symmetry", s_arg("symmetry"));
            push_u64(&mut argv, "top", u_arg("top_k"));
            push_num(&mut argv, "pixel", n_arg("pixel"));
            push_num(&mut argv, "res", n_arg("resolution_a"));
            push_num(&mut argv, "tilt-axis", n_arg("tilt_axis_deg"));
            push_opt(&mut argv, "polarity", s_arg("polarity"));
            push_num(&mut argv, "min-plddt", n_arg("min_plddt"));
            if let Some(arr) = args.get("tilts_deg").and_then(Value::as_array) {
                if arr.len() == 2 {
                    if let (Some(a), Some(b)) = (arr[0].as_f64(), arr[1].as_f64()) {
                        argv.push("--tilts".into());
                        argv.push(format!("{a},{b}"));
                    }
                }
            }
            // Domain args (from L1 flat `target`/`at_a`, Standard `tune`, or L2 nested `domain`)
            let dom = args.get("domain");
            let d_str = |k: &str| dom.and_then(|d| str_arg(d, k)).or_else(|| s_arg(k));
            let d_num = |k: &str| dom.and_then(|d| num_arg(d, k)).or_else(|| n_arg(k));
            push_opt(&mut argv, "target", d_str("kind").or_else(|| s_arg("target")));
            push_opt(&mut argv, "layer", d_str("layer"));
            push_opt(&mut argv, "reference-layer", d_str("reference_layer"));
            push_opt(&mut argv, "side", d_str("side"));
            push_num(&mut argv, "radius-a", d_num("radius_a"));
            push_opt(&mut argv, "anchors-file", d_str("anchors_file"));
            push_num(&mut argv, "k1-min", d_num("k1_min_inv_nm"));
            push_num(&mut argv, "k1-max", d_num("k1_max_inv_nm"));
            push_num(&mut argv, "k2-min", d_num("k2_min_inv_nm"));
            push_num(&mut argv, "k2-max", d_num("k2_max_inv_nm"));
            push_num(&mut argv, "tilt-max", d_num("tilt_max_deg"));
            push_num(&mut argv, "spin-step", d_num("spin_step_deg"));
            let at_arr = dom.and_then(|d| d.get("at_a")).or_else(|| args.get("at_a")).and_then(Value::as_array);
            if let Some(arr) = at_arr {
                if arr.len() == 3 {
                    if let (Some(x), Some(y), Some(z)) = (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64()) {
                        argv.push("--at-a".into());
                        argv.push(format!("{x},{y},{z}"));
                    }
                }
            }
            if let Some(arr) = dom.and_then(|d| d.get("height_a")).and_then(Value::as_array) {
                if arr.len() == 2 {
                    if let (Some(a), Some(b)) = (arr[0].as_f64(), arr[1].as_f64()) {
                        argv.push("--height-a".into());
                        argv.push(format!("{a},{b}"));
                    }
                }
            }
            if let Some(arr) = dom.and_then(|d| d.get("distance_range_a")).and_then(Value::as_array) {
                if arr.len() == 2 {
                    if let (Some(a), Some(b)) = (arr[0].as_f64(), arr[1].as_f64()) {
                        argv.push("--distance-a".into());
                        argv.push(format!("{a},{b}"));
                    }
                }
            }
            if let Some(arr) = dom.and_then(|d| d.get("roi_vox")).and_then(Value::as_array) {
                if arr.len() == 6 {
                    let s: Vec<String> = arr.iter().filter_map(|v| v.as_u64().map(|n| n.to_string())).collect();
                    if s.len() == 6 {
                        argv.push("--roi".into());
                        argv.push(s.join(","));
                    }
                }
            }
            push_opt(&mut argv, "out", s_arg("out"));
            push_opt(&mut argv, "out-cif", s_arg("out_cif"));
            push_opt(&mut argv, "out-sta", s_arg("out_sta_csv"));
            Ok(("dock".into(), argv))
        }
        "tmv_fitmap" => {
            let vol = s_arg("volume").ok_or_else(|| anyhow!("missing required `volume`"))?;
            let pdb = s_arg("pdb").ok_or_else(|| anyhow!("missing required `pdb`"))?;
            check_out(s_arg("out"), Some(vol), false)?;
            check_out(s_arg("out_pdb"), Some(pdb), false)?;
            let mut argv = vec![vol.to_string(), pdb.to_string()];
            push_opt(&mut argv, "start", s_arg("start"));
            push_num(&mut argv, "res", n_arg("res"));
            push_num(&mut argv, "smooth", n_arg("smooth"));
            if b_arg("bright") { argv.push("--bright".into()); }
            if b_arg("atoms") { argv.push("--atoms".into()); }
            push_num(&mut argv, "max-shift", n_arg("max_shift"));
            push_num(&mut argv, "max-angle", n_arg("max_angle"));
            push_num(&mut argv, "pixel", n_arg("pixel"));
            push_opt(&mut argv, "out", s_arg("out"));
            push_opt(&mut argv, "out-pdb", s_arg("out_pdb"));
            Ok(("fitmap".into(), argv))
        }
        "tmv_figure" => {
            let mut argv = Vec::new();
            if let Some(inp) = s_arg("input") {
                argv.push(inp.to_string());
            }
            check_out(s_arg("out"), s_arg("input"), false)?;
            check_out(s_arg("bundle"), s_arg("input"), false)?;
            check_out(s_arg("glb"), s_arg("input"), false)?;
            check_out(s_arg("obj"), s_arg("input"), false)?;
            push_opt(&mut argv, "out", s_arg("out"));
            push_opt(&mut argv, "from", s_arg("from"));
            push_opt(&mut argv, "threshold", s_arg("threshold"));
            if b_arg("force_level") { argv.push("--force-level".into()); }
            if b_arg("autoseg") { argv.push("--autoseg".into()); }
            push_opt(&mut argv, "profile", s_arg("specimen_profile").or_else(|| s_arg("profile")));
            push_opt(&mut argv, "quality", s_arg("quality"));
            push_opt(&mut argv, "sam", s_arg("sam"));
            push_opt(&mut argv, "classes", s_arg("classes"));
            if b_arg("no_membrain") { argv.push("--no-membrain".into()); }
            push_opt(&mut argv, "rename", s_arg("rename"));
            push_opt(&mut argv, "labels", s_arg("labels"));
            push_opt(&mut argv, "scalar", s_arg("scalar"));
            push_opt(&mut argv, "scalar-volume", s_arg("scalar_volume"));
            push_opt(&mut argv, "scalar-label", s_arg("scalar_label"));
            push_opt(&mut argv, "scalar-unit", s_arg("scalar_unit"));
            push_opt(&mut argv, "pdb", s_arg("pdb"));
            push_opt(&mut argv, "dock", s_arg("dock"));
            if b_arg("fitmap") { argv.push("--fitmap".into()); }
            push_opt(&mut argv, "transform", s_arg("transform"));
            push_opt(&mut argv, "repr", s_arg("repr"));
            push_num(&mut argv, "res", n_arg("res"));
            push_opt(&mut argv, "mol-color", s_arg("mol_color"));
            push_opt(&mut argv, "preset", s_arg("preset"));
            push_opt(&mut argv, "view", s_arg("view"));
            if b_arg("panorama") { argv.push("--panorama".into()); }
            push_num(&mut argv, "yaw", n_arg("yaw"));
            push_num(&mut argv, "pitch", n_arg("pitch"));
            push_num(&mut argv, "sigma", n_arg("sigma"));
            push_num(&mut argv, "level", n_arg("level"));
            push_num(&mut argv, "volume-frac", n_arg("volume_frac"));
            if b_arg("bright") { argv.push("--bright".into()); }
            push_num(&mut argv, "smooth", n_arg("smooth"));
            push_u64(&mut argv, "stride", u_arg("stride"));
            if b_arg("cap") { argv.push("--cap".into()); }
            push_opt(&mut argv, "roi", s_arg("roi"));
            push_u64(&mut argv, "bin", u_arg("bin"));
            push_num(&mut argv, "dust-size", n_arg("dust_size"));
            push_num(&mut argv, "glass", n_arg("glass"));
            push_num(&mut argv, "slice", n_arg("slice"));
            push_opt(&mut argv, "colormap", s_arg("colormap"));
            push_opt(&mut argv, "range", s_arg("range"));
            push_num(&mut argv, "zone-radius", n_arg("zone_radius"));
            push_num(&mut argv, "pixel", n_arg("pixel"));
            push_u64(&mut argv, "size", u_arg("size"));
            if args.get("legend").and_then(Value::as_bool) == Some(false) {
                argv.push("--no-legend".into());
            } else if args.get("legend").and_then(Value::as_bool) == Some(true) {
                argv.push("--legend".into());
            }
            if args.get("scale_bar").and_then(Value::as_bool) == Some(false) {
                argv.push("--no-bar".into());
            }
            if b_arg("transparent") { argv.push("--transparent".into()); }
            push_opt(&mut argv, "glb", s_arg("glb"));
            push_opt(&mut argv, "obj", s_arg("obj"));
            push_opt(&mut argv, "bundle", s_arg("bundle"));
            push_opt(&mut argv, "render-bundle", s_arg("render_bundle"));
            if b_arg("dry_run") { argv.push("--dry-run".into()); }
            Ok(("figure".into(), argv))
        }
        other => bail!("E_UNKNOWN_TOOL: unsupported tool `{other}`"),
    }
}

fn post_diagnose(name: &str, args: &Value, val: &mut Value, session: &Session) {
    match name {
        "tmv_denoise" | "tmv_wedge" => {
            let out = val.get("output").and_then(Value::as_str).map(str::to_string);
            let (v, f) = diagnose_denoise(out.as_deref(), val);
            attach_diagnosis(val, v, f, session);
        }
        "tmv_tomo" => {
            let out = val
                .get("display")
                .or_else(|| val.get("open"))
                .or_else(|| val.get("output"))
                .and_then(Value::as_str)
                .map(str::to_string);
            let (v, f) = diagnose_tomo(out.as_deref(), val);
            attach_diagnosis(val, v, f, session);
        }
        "tmv_autoseg" => {
            let inp = str_arg(args, "input").unwrap_or("");
            let lbl = val.get("labels").and_then(Value::as_str).map(str::to_string);
            let (v, f) = diagnose_autoseg(inp, lbl.as_deref(), val);
            attach_diagnosis(val, v, f, session);
        }
        _ => {}
    }
}

fn attach_diagnosis(
    val: &mut Value,
    verdict: crate::qc::Verdict,
    flags: Vec<crate::qc::Flag>,
    session: &Session,
) {
    let visible = tool_names_for_profile(session.profile());
    let adapted = adapt_flags_for_profile(flags, &visible);
    if let Some(obj) = val.as_object_mut() {
        obj.insert("verdict".into(), json!(verdict));
        if !adapted.is_empty() {
            obj.insert("flags".into(), json!(adapted));
        }
    }
}

/// Encodes a successful MCP tool call with **compact non-pretty JSON** in `content[0].text`,
/// optional inline PNG `image` block, and **June-only** `structuredContent`!
pub fn encode_tool_ok(session: &Session, val: Value, png_base64: Option<String>) -> Value {
    let text = serde_json::to_string(&val).unwrap_or_else(|_| val.to_string());
    let mut content = vec![json!({ "type": "text", "text": text })];
    if let Some(b64) = png_base64 {
        content.push(json!({
            "type": "image",
            "data": b64,
            "mimeType": "image/png"
        }));
    }
    let mut out = json!({
        "content": content,
        "isError": false
    });
    if session.protocol_rev().supports_structured_content() {
        out["structuredContent"] = val;
    }
    out
}

pub fn encode_tool_err(session: &Session, err: &TmvError) -> Value {
    let val = err.to_value();
    let text = serde_json::to_string(&val).unwrap_or_else(|_| val.to_string());
    let mut out = json!({
        "content": [{ "type": "text", "text": text }],
        "isError": true
    });
    if session.protocol_rev().supports_structured_content() {
        out["structuredContent"] = val;
    }
    out
}

fn str_arg<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn bool_arg(args: &Value, key: &str) -> bool {
    args.get(key).and_then(Value::as_bool).unwrap_or(false)
}

fn num_arg(args: &Value, key: &str) -> Option<f64> {
    args.get(key).and_then(Value::as_f64)
}

fn u64_arg(args: &Value, key: &str) -> Option<u64> {
    args.get(key).and_then(Value::as_u64)
}

fn push_opt(out: &mut Vec<String>, flag: &str, val: Option<&str>) {
    if let Some(v) = val {
        out.push(format!("--{flag}"));
        out.push(v.to_string());
    }
}

fn push_num(argv: &mut Vec<String>, flag: &str, v: Option<f64>) {
    if let Some(x) = v {
        argv.push(format!("--{flag}={x}"));
    }
}

fn push_u64(argv: &mut Vec<String>, flag: &str, v: Option<u64>) {
    if let Some(x) = v {
        argv.push(format!("--{flag}"));
        argv.push(x.to_string());
    }
}
