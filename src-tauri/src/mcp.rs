//! Model Context Protocol (MCP) JSON-RPC 2.0 stdio server for `tmv` (`tmv mcp`).
//!
//! Exposes TifMrcView Pro's full cryo-EM / cryo-ET processing suite — including
//! `IcoSym-3D` zero-phase 3D denoising, `0.27 MB` zero-shot cross-tomogram transfer,
//! batch denoising, cryo-ET reconstruction, membrane segmentation, CTF, STA, and SPA —
//! directly to MCP hosts (Claude Code, Codex, Antigravity, Cursor, etc.).
//!
//! Protocol notes:
//! - Transport: newline-delimited JSON-RPC 2.0 over stdin/stdout (MCP `2024-11-05` / `2025-03-26`).
//! - All progress and diagnostic messages go strictly to `stderr`; `stdout` carries ONLY JSON-RPC.

use std::io::{self, BufRead, Write};
use std::path::Path;

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};

use crate::cli::{exec_for_mcp, VERSION};

const SUPPORTED_VERSIONS: [&str; 3] = ["2025-06-18", "2025-03-26", "2024-11-05"];
const DEFAULT_PROTOCOL_VERSION: &str = "2025-03-26";

const SERVER_INSTRUCTIONS: &str = "TifMrcView Pro (`tmv`) cryo-EM / cryo-ET processing & publication figure server. \
Use `tmv_info` (with `capabilities: true` to probe headless WebGL2 rendering) to check GPU/models, \
`tmv_inspect` to inspect an MRC/TIFF file before running, \
`tmv_denoise` / `tmv_denoise_batch` for 3D zero-phase IcoSym-3D denoising, \
`tmv_tomo` / `tmv_membranes` / `tmv_ctf` / `tmv_sta` / `tmv_spa` for reconstruction & averaging, \
and the zero-click 3D segmentation & publication figure suite: `tmv_autoseg` (automated native TmvSegNet-M / Hessian / RANSAC / Filaments / DoG 3D segmentation), \
`tmv_seg_learn`/`tmv_seg_apply`/`tmv_seg_eval` (pure-CPU 37-channel physical-scale 3D Forest few-stroke segmentation & quantitative 3D evaluation), \
`tmv_ncc` (streaming local half-map NCC), `tmv_fitmap` (bounded rigid-body PDB fit), `tmv_iso`, `tmv_mol`, \
and `tmv_figure` (headless WebGL2 single-panel or 3-panel Goodsell panorama PNG + reproducible `.figure.json` v2).";

/// Runs the MCP JSON-RPC 2.0 server over process stdin/stdout.
pub fn serve_stdio() -> i32 {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = io::BufReader::new(stdin.lock());
    let mut writer = io::BufWriter::new(stdout.lock());
    if let Err(e) = serve_io(&mut reader, &mut writer) {
        eprintln!("tmv mcp: fatal I/O error: {e:#}");
        return 1;
    }
    0
}

/// Core JSON-RPC loop abstracted over `BufRead`/`Write` for deterministic unit testing.
pub fn serve_io<R: BufRead, W: Write>(reader: &mut R, writer: &mut W) -> Result<()> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Gracefully accept optional LSP-style Content-Length framing if a client sends it.
        let payload = if let Some(rest) = trimmed.strip_prefix("Content-Length:").or_else(|| trimmed.strip_prefix("content-length:")) {
            let len: usize = rest.trim().parse().unwrap_or(0);
            // Consume remaining header lines until empty line.
            loop {
                line.clear();
                let h = reader.read_line(&mut line)?;
                if h == 0 || line.trim().is_empty() {
                    break;
                }
            }
            if len == 0 {
                continue;
            }
            let mut buf = vec![0u8; len];
            reader.read_exact(&mut buf)?;
            String::from_utf8(buf)?
        } else {
            trimmed.to_string()
        };

        let msg: Value = match serde_json::from_str(&payload) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                write_msg(writer, &err)?;
                continue;
            }
        };

        if let Some(resp) = handle_message(&msg) {
            write_msg(writer, &resp)?;
        }
    }
    Ok(())
}

fn write_msg<W: Write>(writer: &mut W, msg: &Value) -> Result<()> {
    let s = serde_json::to_string(msg)?;
    writer.write_all(s.as_bytes())?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

fn handle_message(msg: &Value) -> Option<Value> {
    let id = msg.get("id").cloned();
    let method = msg.get("method").and_then(Value::as_str);

    // Notifications (no id) must never produce a JSON-RPC response.
    if id.is_none() || id.as_ref().is_some_and(Value::is_null) {
        if matches!(method, Some("notifications/initialized" | "notifications/cancelled" | "exit")) {
            return None;
        }
        if method.is_none() {
            return None;
        }
        return None;
    }
    let id = id.unwrap();
    let Some(method) = method else {
        return Some(rpc_err(id, -32600, "Invalid Request: missing method"));
    };
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

    match method {
        "initialize" => {
            let client_ver = params.get("protocolVersion").and_then(Value::as_str).unwrap_or(DEFAULT_PROTOCOL_VERSION);
            let negotiated = if SUPPORTED_VERSIONS.contains(&client_ver) { client_ver } else { DEFAULT_PROTOCOL_VERSION };
            Some(rpc_ok(
                id,
                json!({
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "tmv",
                        "title": "TifMrcView Pro MCP",
                        "version": VERSION
                    },
                    "instructions": SERVER_INSTRUCTIONS
                }),
            ))
        }
        "ping" => Some(rpc_ok(id, json!({}))),
        "tools/list" => Some(rpc_ok(id, json!({ "tools": tool_definitions() }))),
        "tools/call" => {
            let Some(name) = params.get("name").and_then(Value::as_str) else {
                return Some(rpc_err(id, -32602, "Invalid params: missing tool name"));
            };
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            Some(rpc_ok(id, call_tool(name, &args)))
        }
        "resources/list" => Some(rpc_ok(id, json!({ "resources": [] }))),
        "prompts/list" => Some(rpc_ok(id, json!({ "prompts": [] }))),
        other => Some(rpc_err(id, -32601, &format!("Method not found: {other}"))),
    }
}

fn rpc_ok(id: Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

fn rpc_err(id: Value, code: i64, message: &str) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
}

fn tool_ok(val: Value) -> Value {
    let text = serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string());
    json!({
        "content": [{ "type": "text", "text": text }],
        "structuredContent": val,
        "isError": false
    })
}

fn tool_err(msg: String) -> Value {
    let val = json!({ "ok": false, "error": msg });
    let text = serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string());
    json!({
        "content": [{ "type": "text", "text": text }],
        "isError": true
    })
}

fn str_arg<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())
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

fn call_tool(name: &str, args: &Value) -> Value {
    let res: Result<Value> = match name {
        "tmv_info" => {
            let mut argv = Vec::new();
            if bool_arg(args, "capabilities") {
                argv.push("--capabilities".into());
            }
            exec_for_mcp("info", &argv)
        }
        "tmv_inspect" => (|| {
            let path = str_arg(args, "path").ok_or_else(|| anyhow!("missing required argument `path`"))?;
            exec_for_mcp("inspect", &[path.to_string()])
        })(),
        "tmv_denoise" => run_denoise_tool(args),
        "tmv_denoise_batch" => run_denoise_batch_tool(args),
        "tmv_tomo" => run_tomo_tool(args),
        "tmv_membranes" => (|| {
            let input = str_arg(args, "input").ok_or_else(|| anyhow!("missing required argument `input`"))?;
            let mut argv = vec![input.to_string()];
            push_opt(&mut argv, "model", str_arg(args, "model"));
            exec_for_mcp("membranes", &argv)
        })(),
        "tmv_autoseg" => run_autoseg_tool(args),
        "tmv_seg_learn" => run_seg_learn_tool(args),
        "tmv_seg_apply" => run_seg_apply_tool(args),
        "tmv_seg_eval" => run_seg_eval_tool(args),
        "tmv_ncc" => run_ncc_tool(args),
        "tmv_iso" => run_iso_tool(args),
        "tmv_mol" => run_mol_tool(args),
        "tmv_fitmap" => run_fitmap_tool(args),
        "tmv_figure" => run_figure_tool(args),
        "tmv_ctf" => (|| {
            let folder = str_arg(args, "folder").ok_or_else(|| anyhow!("missing required argument `folder`"))?;
            let mut argv = vec![folder.to_string()];
            if let Some(v) = num_arg(args, "pixel") { push_opt(&mut argv, "pixel", Some(&v.to_string())); }
            if let Some(v) = num_arg(args, "kv") { push_opt(&mut argv, "kv", Some(&v.to_string())); }
            if let Some(v) = num_arg(args, "dose") { push_opt(&mut argv, "dose", Some(&v.to_string())); }
            push_opt(&mut argv, "gain", str_arg(args, "gain"));
            if bool_arg(args, "fresh") { argv.push("--fresh".into()); }
            exec_for_mcp("ctf", &argv)
        })(),
        "tmv_sta" => run_sta_tool(args),
        "tmv_spa" => (|| {
            let folder = str_arg(args, "folder").ok_or_else(|| anyhow!("missing required argument `folder`"))?;
            let mut argv = vec![folder.to_string()];
            push_opt(&mut argv, "kind", str_arg(args, "kind"));
            push_opt(&mut argv, "symmetry", str_arg(args, "symmetry"));
            if let Some(v) = num_arg(args, "pixel") { push_opt(&mut argv, "pixel", Some(&v.to_string())); }
            if let Some(v) = num_arg(args, "kv") { push_opt(&mut argv, "kv", Some(&v.to_string())); }
            if let Some(v) = num_arg(args, "dose") { push_opt(&mut argv, "dose", Some(&v.to_string())); }
            push_opt(&mut argv, "gain", str_arg(args, "gain"));
            if bool_arg(args, "fresh") { argv.push("--fresh".into()); }
            exec_for_mcp("spa", &argv)
        })(),
        "tmv_run" => (|| {
            let input = str_arg(args, "input").ok_or_else(|| anyhow!("missing required argument `input`"))?;
            let mut argv = vec![input.to_string()];
            if let Some(v) = num_arg(args, "pixel") { push_opt(&mut argv, "pixel", Some(&v.to_string())); }
            if let Some(v) = num_arg(args, "kv") { push_opt(&mut argv, "kv", Some(&v.to_string())); }
            if bool_arg(args, "fresh") { argv.push("--fresh".into()); }
            exec_for_mcp("run", &argv)
        })(),
        other => Err(anyhow!("unknown tool `{other}`")),
    };
    match res {
        Ok(v) => tool_ok(v),
        Err(e) => tool_err(format!("{e:#}")),
    }
}

fn run_denoise_tool(args: &Value) -> Result<Value> {
    let input = str_arg(args, "input").ok_or_else(|| anyhow!("missing required argument `input`"))?;
    let mut argv = vec![input.to_string()];
    push_opt(&mut argv, "method", str_arg(args, "method"));
    push_opt(&mut argv, "even", str_arg(args, "even"));
    push_opt(&mut argv, "odd", str_arg(args, "odd"));
    push_opt(&mut argv, "model", str_arg(args, "model"));
    push_opt(&mut argv, "save-model", str_arg(args, "save_model"));
    if let Some(steps) = u64_arg(args, "steps") {
        push_opt(&mut argv, "steps", Some(&steps.to_string()));
    }
    if bool_arg(args, "rh_guard") {
        argv.push("--rh-guard".into());
    }
    push_opt(&mut argv, "infer", str_arg(args, "infer"));
    if args.get("recal").and_then(Value::as_bool) == Some(false) {
        argv.push("--no-recal".into());
    }
    if bool_arg(args, "no_halves") {
        argv.push("--no-halves".into());
    }
    if let Some(s) = num_arg(args, "strength") {
        push_opt(&mut argv, "strength", Some(&s.to_string()));
    }
    if let Some(it) = u64_arg(args, "iterations") {
        push_opt(&mut argv, "iterations", Some(&it.to_string()));
    }
    push_opt(&mut argv, "out", str_arg(args, "out"));
    exec_for_mcp("denoise", &argv)
}

fn run_denoise_batch_tool(args: &Value) -> Result<Value> {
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
            if !p.is_file() {
                continue;
            }
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name.ends_with("_even.mrc") || name.ends_with("_odd.mrc") || name.ends_with("_icosym.mrc") || name.ends_with("_denoised.mrc") {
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
        bail!("provide `inputs` (array of file paths) or `directory` containing .{ext} volumes", ext = str_arg(args, "extension").unwrap_or("mrc"));
    }
    let mut argv = files;
    argv.push("--method".into());
    argv.push("icosym".into());
    push_opt(&mut argv, "model", str_arg(args, "model"));
    push_opt(&mut argv, "save-model", str_arg(args, "save_model"));
    if let Some(steps) = u64_arg(args, "steps") {
        push_opt(&mut argv, "steps", Some(&steps.to_string()));
    }
    if bool_arg(args, "rh_guard") {
        argv.push("--rh-guard".into());
    }
    if args.get("recal").and_then(Value::as_bool) == Some(false) {
        argv.push("--no-recal".into());
    }
    if bool_arg(args, "no_halves") {
        argv.push("--no-halves".into());
    }
    if let Some(s) = num_arg(args, "strength") {
        push_opt(&mut argv, "strength", Some(&s.to_string()));
    }
    exec_for_mcp("denoise", &argv)
}

fn run_tomo_tool(args: &Value) -> Result<Value> {
    let input = str_arg(args, "input").ok_or_else(|| anyhow!("missing required argument `input`"))?;
    let mut argv = vec![input.to_string()];
    push_opt(&mut argv, "for", str_arg(args, "purpose"));
    push_opt(&mut argv, "steps", str_arg(args, "steps"));
    push_opt(&mut argv, "denoise", str_arg(args, "denoise"));
    push_opt(&mut argv, "denoise-model", str_arg(args, "denoise_model"));
    if let Some(px) = num_arg(args, "pixel") {
        push_opt(&mut argv, "pixel", Some(&px.to_string()));
    }
    if bool_arg(args, "fresh") {
        argv.push("--fresh".into());
    }
    if bool_arg(args, "membranes") {
        argv.push("--membranes".into());
    }
    exec_for_mcp("tomo", &argv)
}

fn run_sta_tool(args: &Value) -> Result<Value> {
    let mut argv: Vec<String> = Vec::new();
    if let Some(arr) = args.get("inputs").and_then(Value::as_array) {
        for v in arr {
            if let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                argv.push(s.to_string());
            }
        }
    } else if let Some(one) = str_arg(args, "input") {
        argv.push(one.to_string());
    }
    if argv.is_empty() {
        bail!("missing required argument `inputs` (array of tilt-series or tomogram paths)");
    }
    if let Some(p) = u64_arg(args, "pick") {
        push_opt(&mut argv, "pick", Some(&p.to_string()));
    }
    push_opt(&mut argv, "points", str_arg(args, "points"));
    push_opt(&mut argv, "marks", str_arg(args, "marks"));
    push_opt(&mut argv, "size", str_arg(args, "size"));
    push_opt(&mut argv, "template", str_arg(args, "template"));
    if bool_arg(args, "auto") { argv.push("--auto".into()); }
    if bool_arg(args, "kinds") { argv.push("--kinds".into()); }
    if bool_arg(args, "only") { argv.push("--only".into()); }
    push_opt(&mut argv, "keep", str_arg(args, "keep"));
    push_opt(&mut argv, "out", str_arg(args, "out"));
    if let Some(px) = num_arg(args, "pixel") {
        push_opt(&mut argv, "pixel", Some(&px.to_string()));
    }
    exec_for_mcp("sta", &argv)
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

fn run_autoseg_tool(args: &Value) -> Result<Value> {
    let input = str_arg(args, "input").ok_or_else(|| anyhow!("missing required argument `input`"))?;
    let mut argv = vec![input.to_string()];
    push_opt(&mut argv, "out", str_arg(args, "out"));
    push_opt(&mut argv, "profile", str_arg(args, "profile"));
    push_opt(&mut argv, "quality", str_arg(args, "quality"));
    push_opt(&mut argv, "sam", str_arg(args, "sam"));
    push_opt(&mut argv, "classes", str_arg(args, "classes"));
    push_opt(&mut argv, "membrane-model", str_arg(args, "membrane_model"));
    if bool_arg(args, "no_membrain") { argv.push("--no-membrain".into()); }
    push_opt(&mut argv, "require", str_arg(args, "require"));
    push_opt(&mut argv, "rename", str_arg(args, "rename"));
    push_num(&mut argv, "pixel", num_arg(args, "pixel"));
    if bool_arg(args, "bright") { argv.push("--bright".into()); }
    push_num(&mut argv, "budget-s", num_arg(args, "budget_s"));
    if bool_arg(args, "merge_into_labels") { argv.push("--merge-into-labels".into()); }
    exec_for_mcp("autoseg", &argv)
}

fn run_seg_learn_tool(args: &Value) -> Result<Value> {
    let input = str_arg(args, "input").ok_or_else(|| anyhow!("missing required argument `input`"))?;
    let scribbles = str_arg(args, "scribbles").ok_or_else(|| anyhow!("missing required argument `scribbles`"))?;
    let out = str_arg(args, "out").ok_or_else(|| anyhow!("missing required argument `out`"))?;
    let mut argv = vec![input.to_string()];
    push_opt(&mut argv, "scribbles", Some(scribbles));
    push_opt(&mut argv, "out", Some(out));
    push_num(&mut argv, "pixel", num_arg(args, "pixel"));
    push_u64(&mut argv, "trees", args.get("trees").and_then(Value::as_u64));
    exec_for_mcp("seg-learn", &argv)
}

fn run_seg_apply_tool(args: &Value) -> Result<Value> {
    let input = str_arg(args, "input").ok_or_else(|| anyhow!("missing required argument `input`"))?;
    let model = str_arg(args, "model").ok_or_else(|| anyhow!("missing required argument `model`"))?;
    let out = str_arg(args, "out").ok_or_else(|| anyhow!("missing required argument `out`"))?;
    let mut argv = vec![input.to_string()];
    push_opt(&mut argv, "model", Some(model));
    push_opt(&mut argv, "out", Some(out));
    push_num(&mut argv, "pixel", num_arg(args, "pixel"));
    push_num(&mut argv, "min-conf", num_arg(args, "min_conf"));
    push_u64(&mut argv, "tile-xy", args.get("tile_xy").and_then(Value::as_u64));
    push_u64(&mut argv, "tile-z", args.get("tile_z").and_then(Value::as_u64));
    exec_for_mcp("seg-apply", &argv)
}

fn run_seg_eval_tool(args: &Value) -> Result<Value> {
    let pred = str_arg(args, "pred").ok_or_else(|| anyhow!("missing required argument `pred`"))?;
    let gt = str_arg(args, "gt").ok_or_else(|| anyhow!("missing required argument `gt`"))?;
    let mut argv = vec![pred.to_string()];
    push_opt(&mut argv, "gt", Some(gt));
    push_num(&mut argv, "pixel", num_arg(args, "pixel"));
    push_opt(&mut argv, "json", str_arg(args, "json"));
    exec_for_mcp("seg-eval", &argv)
}

fn run_ncc_tool(args: &Value) -> Result<Value> {
    let even = str_arg(args, "even").ok_or_else(|| anyhow!("missing required argument `even`"))?;
    let odd = str_arg(args, "odd").ok_or_else(|| anyhow!("missing required argument `odd`"))?;
    let out = str_arg(args, "out").ok_or_else(|| anyhow!("missing required argument `out`"))?;
    let mut argv = vec![even.to_string(), odd.to_string()];
    push_opt(&mut argv, "out", Some(out));
    push_num(&mut argv, "window-a", num_arg(args, "window_a"));
    push_num(&mut argv, "pixel", num_arg(args, "pixel"));
    exec_for_mcp("ncc", &argv)
}

fn run_iso_tool(args: &Value) -> Result<Value> {
    let input = str_arg(args, "input").ok_or_else(|| anyhow!("missing required argument `input`"))?;
    let mut argv = vec![input.to_string()];
    push_opt(&mut argv, "out", str_arg(args, "out"));
    push_opt(&mut argv, "from", str_arg(args, "from"));
    push_num(&mut argv, "sigma", num_arg(args, "sigma"));
    push_num(&mut argv, "level", num_arg(args, "level"));
    push_num(&mut argv, "volume-frac", num_arg(args, "volume_frac"));
    if bool_arg(args, "bright") { argv.push("--bright".into()); }
    push_num(&mut argv, "smooth", num_arg(args, "smooth"));
    push_u64(&mut argv, "stride", u64_arg(args, "stride"));
    if bool_arg(args, "cap") { argv.push("--cap".into()); }
    push_opt(&mut argv, "roi", str_arg(args, "roi"));
    push_u64(&mut argv, "bin", u64_arg(args, "bin"));
    push_num(&mut argv, "pixel", num_arg(args, "pixel"));
    push_num(&mut argv, "dust-size", num_arg(args, "dust_size"));
    push_opt(&mut argv, "labels", str_arg(args, "labels"));
    push_opt(&mut argv, "pdb", str_arg(args, "pdb"));
    push_opt(&mut argv, "transform", str_arg(args, "transform"));
    if bool_arg(args, "fitmap") { argv.push("--fitmap".into()); }
    push_opt(&mut argv, "scalar", str_arg(args, "scalar"));
    push_opt(&mut argv, "scalar-volume", str_arg(args, "scalar_volume"));
    push_num(&mut argv, "zone-radius", num_arg(args, "zone_radius"));
    push_opt(&mut argv, "colormap", str_arg(args, "colormap"));
    push_opt(&mut argv, "range", str_arg(args, "range"));
    push_opt(&mut argv, "glb", str_arg(args, "glb"));
    push_opt(&mut argv, "obj", str_arg(args, "obj"));
    exec_for_mcp("iso", &argv)
}

fn run_mol_tool(args: &Value) -> Result<Value> {
    let input = str_arg(args, "input").ok_or_else(|| anyhow!("missing required argument `input`"))?;
    let mut argv = vec![input.to_string()];
    push_opt(&mut argv, "out", str_arg(args, "out"));
    push_opt(&mut argv, "ref", str_arg(args, "ref"));
    push_opt(&mut argv, "repr", str_arg(args, "repr"));
    push_num(&mut argv, "res", num_arg(args, "res"));
    push_opt(&mut argv, "color", str_arg(args, "color"));
    push_opt(&mut argv, "transform", str_arg(args, "transform"));
    push_num(&mut argv, "scale", num_arg(args, "scale"));
    push_num(&mut argv, "radius", num_arg(args, "radius"));
    push_num(&mut argv, "pixel", num_arg(args, "pixel"));
    exec_for_mcp("mol", &argv)
}

fn run_fitmap_tool(args: &Value) -> Result<Value> {
    let volume = str_arg(args, "volume").ok_or_else(|| anyhow!("missing required argument `volume`"))?;
    let pdb = str_arg(args, "pdb").ok_or_else(|| anyhow!("missing required argument `pdb`"))?;
    let mut argv = vec![volume.to_string(), pdb.to_string()];
    push_opt(&mut argv, "start", str_arg(args, "start"));
    push_num(&mut argv, "res", num_arg(args, "res"));
    push_num(&mut argv, "smooth", num_arg(args, "smooth"));
    if bool_arg(args, "bright") { argv.push("--bright".into()); }
    if bool_arg(args, "atoms") { argv.push("--atoms".into()); }
    push_num(&mut argv, "max-shift", num_arg(args, "max_shift"));
    push_num(&mut argv, "max-angle", num_arg(args, "max_angle"));
    push_num(&mut argv, "pixel", num_arg(args, "pixel"));
    push_opt(&mut argv, "out", str_arg(args, "out"));
    push_opt(&mut argv, "out-pdb", str_arg(args, "out_pdb"));
    exec_for_mcp("fitmap", &argv)
}

fn run_figure_tool(args: &Value) -> Result<Value> {
    let mut argv: Vec<String> = Vec::new();
    if let Some(input) = str_arg(args, "input") {
        argv.push(input.to_string());
    }
    push_opt(&mut argv, "out", str_arg(args, "out"));
    push_opt(&mut argv, "from", str_arg(args, "from"));
    push_opt(&mut argv, "threshold", str_arg(args, "threshold"));
    if bool_arg(args, "force_level") { argv.push("--force-level".into()); }
    if bool_arg(args, "autoseg") { argv.push("--autoseg".into()); }
    push_opt(&mut argv, "profile", str_arg(args, "profile"));
    push_opt(&mut argv, "quality", str_arg(args, "quality"));
    push_opt(&mut argv, "sam", str_arg(args, "sam"));
    push_opt(&mut argv, "classes", str_arg(args, "classes"));
    if bool_arg(args, "no_membrain") { argv.push("--no-membrain".into()); }
    push_opt(&mut argv, "rename", str_arg(args, "rename"));
    push_opt(&mut argv, "labels", str_arg(args, "labels"));
    push_opt(&mut argv, "scalar", str_arg(args, "scalar"));
    push_opt(&mut argv, "scalar-volume", str_arg(args, "scalar_volume"));
    push_opt(&mut argv, "scalar-label", str_arg(args, "scalar_label"));
    push_opt(&mut argv, "scalar-unit", str_arg(args, "scalar_unit"));
    push_opt(&mut argv, "pdb", str_arg(args, "pdb"));
    if bool_arg(args, "fitmap") { argv.push("--fitmap".into()); }
    push_opt(&mut argv, "transform", str_arg(args, "transform"));
    push_opt(&mut argv, "repr", str_arg(args, "repr"));
    push_num(&mut argv, "res", num_arg(args, "res"));
    push_opt(&mut argv, "mol-color", str_arg(args, "mol_color"));
    push_opt(&mut argv, "preset", str_arg(args, "preset"));
    push_opt(&mut argv, "view", str_arg(args, "view"));
    if bool_arg(args, "panorama") { argv.push("--panorama".into()); }
    push_num(&mut argv, "yaw", num_arg(args, "yaw"));
    push_num(&mut argv, "pitch", num_arg(args, "pitch"));
    push_num(&mut argv, "sigma", num_arg(args, "sigma"));
    push_num(&mut argv, "level", num_arg(args, "level"));
    push_num(&mut argv, "volume-frac", num_arg(args, "volume_frac"));
    if bool_arg(args, "bright") { argv.push("--bright".into()); }
    push_num(&mut argv, "smooth", num_arg(args, "smooth"));
    push_u64(&mut argv, "stride", u64_arg(args, "stride"));
    if bool_arg(args, "cap") { argv.push("--cap".into()); }
    push_opt(&mut argv, "roi", str_arg(args, "roi"));
    push_u64(&mut argv, "bin", u64_arg(args, "bin"));
    push_num(&mut argv, "dust-size", num_arg(args, "dust_size"));
    push_num(&mut argv, "glass", num_arg(args, "glass"));
    push_num(&mut argv, "slice", num_arg(args, "slice"));
    push_opt(&mut argv, "colormap", str_arg(args, "colormap"));
    push_opt(&mut argv, "range", str_arg(args, "range"));
    push_num(&mut argv, "zone-radius", num_arg(args, "zone_radius"));
    push_num(&mut argv, "pixel", num_arg(args, "pixel"));
    push_u64(&mut argv, "size", u64_arg(args, "size"));
    if args.get("legend").and_then(Value::as_bool) == Some(false) {
        argv.push("--no-legend".into());
    } else if args.get("legend").and_then(Value::as_bool) == Some(true) {
        argv.push("--legend".into());
    }
    if args.get("scale_bar").and_then(Value::as_bool) == Some(false) {
        argv.push("--no-bar".into());
    }
    if bool_arg(args, "transparent") { argv.push("--transparent".into()); }
    push_opt(&mut argv, "glb", str_arg(args, "glb"));
    push_opt(&mut argv, "obj", str_arg(args, "obj"));
    push_opt(&mut argv, "bundle", str_arg(args, "bundle"));
    push_opt(&mut argv, "render-bundle", str_arg(args, "render_bundle"));
    if bool_arg(args, "dry_run") { argv.push("--dry-run".into()); }
    exec_for_mcp("figure", &argv)
}

fn tool_definitions() -> Value {
    let _ = Path::new("");
    let mut tools: Vec<Value> = serde_json::from_value(json!([
        {
            "name": "tmv_info",
            "description": "Report TifMrcView Pro (`tmv`) version, detected GPU backend/card (CUDA/Metal/Vulkan/CPU), CPU threads, supported denoising methods, MemBrain/SAM 2.1/SAM 3.1 models, and headless WebGL2 figure renderer status.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "capabilities": { "type": "boolean", "description": "Run a live headless WebGL2 context probe and return glRenderer/maxTex." }
                },
                "additionalProperties": false
            },
            "annotations": { "readOnlyHint": true, "idempotentHint": true }
        },
        {
            "name": "tmv_inspect",
            "description": "Inspect a cryo-EM / cryo-ET MRC or TIFF file: returns dimensions [w, h, nz], pixel size in Å, estimated noise sigma, neighbor noise correlation, whether tilt angles exist beside it, auto-discovered sibling `_even/_odd` half tomograms, and the recommended processing method.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Path to an MRC, TIFF, or stack file." }
                },
                "required": ["path"],
                "additionalProperties": false
            },
            "annotations": { "readOnlyHint": true, "idempotentHint": true }
        },
        {
            "name": "tmv_denoise",
            "description": "Denoise a 3D cryo-ET tomogram or 2D micrograph. Defaults to `icosym` (68k-param zero-phase 3D IcoSym-3D) for 3D volumes (nz >= 16) and `n2v` for 2D images. Supports true even/odd halves (`even`/`odd` or auto-discovered sibling `_even/_odd`), single-volume Z-interleaved self-supervision, ~2s Zero-Shot inference using a portable 0.27 MB `.icosym` checkpoint (`model`), checkpoint export (`save_model`), 3.5σ Rosenthal–Henderson raw-FSC spectral guard (`rh_guard`), and classical filters (`nad3d`, `nlm`, `diffusion`, `gaussian`, `median`).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string", "description": "Path to the input 3D tomogram or 2D image/stack." },
                    "method": { "type": "string", "enum": ["auto", "icosym", "n2v", "nad3d", "nlm", "diffusion", "gaussian", "median"], "description": "Denoising algorithm (default: `auto` -> `icosym` for 3D volumes, `n2v` for 2D)." },
                    "even": { "type": "string", "description": "Optional path to even-frame half tomogram (must pair with `odd`)." },
                    "odd": { "type": "string", "description": "Optional path to odd-frame half tomogram (must pair with `even`)." },
                    "model": { "type": "string", "description": "Optional path to a 0.27 MB `.icosym` (or `model.json`) checkpoint for ~2s Zero-Shot inference with 0 training steps." },
                    "save_model": { "type": "string", "description": "Optional output path to save the trained `.icosym` checkpoint for Zero-Shot reuse." },
                    "steps": { "type": "integer", "minimum": 10, "maximum": 20000, "description": "Training steps (default: 150 for `icosym`, 1000 for `n2v`)." },
                    "rh_guard": { "type": "boolean", "description": "Enable data-driven 3.5σ Rosenthal–Henderson raw-FSC spectral guard when even/odd halves are available." },
                    "infer": { "type": "string", "enum": ["cross", "full", "avg"], "description": "IcoSym-3D inference mode: `cross` (zero-bias CrossFold, default when training on halves), `full` (1x full-dose, default for zero-shot), or `avg`." },
                    "recal": { "type": "boolean", "description": "Recalibrate 25-band RMS on target volume during Zero-Shot transfer (default: true; strongly recommended across detectors/pixel sizes)." },
                    "no_halves": { "type": "boolean", "description": "Disable automatic discovery of sibling `_even/_odd` half files." },
                    "strength": { "type": "number", "description": "Blend mix (0..1, default 1.0) for `icosym`/`n2v`, or filter strength for classical methods (`nad3d`, `nlm`, `diffusion`, `gaussian`, `median`)." },
                    "iterations": { "type": "integer", "minimum": 1, "maximum": 200, "description": "Iteration count for `nad3d` or `diffusion`." },
                    "out": { "type": "string", "description": "Optional output `.mrc` file path." }
                },
                "required": ["input"],
                "additionalProperties": false
            }
        },
        {
            "name": "tmv_denoise_batch",
            "description": "Batch Zero-Shot 3D `IcoSym-3D` denoising across multiple tomograms or a directory. If `model` (`.icosym`) is supplied, every tomogram runs in ~2s with 0 training steps; otherwise trains once on the first volume (optionally saving `save_model`) and applies Zero-Shot to all remaining tomograms.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "inputs": { "type": "array", "items": { "type": "string" }, "description": "Explicit list of tomogram file paths." },
                    "directory": { "type": "string", "description": "Directory to scan for tomogram files (skips `_even`, `_odd`, `_icosym`, `_denoised`)." },
                    "extension": { "type": "string", "description": "File extension to match in `directory` (default: `mrc`)." },
                    "model": { "type": "string", "description": "Optional `.icosym` checkpoint for 0-step Zero-Shot batch processing." },
                    "save_model": { "type": "string", "description": "Optional path to export the trained `.icosym` checkpoint after training on the first volume." },
                    "steps": { "type": "integer", "minimum": 10, "maximum": 2000, "description": "Training steps if no `model` is given (default: 150)." },
                    "rh_guard": { "type": "boolean", "description": "Apply 3.5σ RH-FSC guard on tomograms that have sibling `_even/_odd` halves." },
                    "recal": { "type": "boolean", "description": "Recalibrate 25-band RMS on each target volume (default: true)." },
                    "no_halves": { "type": "boolean", "description": "Ignore sibling `_even/_odd` files." },
                    "strength": { "type": "number", "description": "Blend mix 0..1 (default: 1.0)." }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "tmv_tomo",
            "description": "One-click cryo-ET reconstruction from a tilt series (`.mrc`/`.st`), `.mdoc` (with movie frames), or session folder. Supports `--for display|sta|survey`, custom `--steps align,icosym,n2n,wedge,flat,binN`, and optional Zero-Shot `denoise_model` (`.icosym`).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string", "description": "Path to tilt series, `.mdoc`, or session folder." },
                    "purpose": { "type": "string", "enum": ["display", "sta", "survey"], "description": "Pipeline preset (default: `display`)." },
                    "steps": { "type": "string", "description": "Comma-separated custom steps: `align`, `icosym`, `n2n`, `wedge`, `flat`, `bin1`..`bin16`, or `none`." },
                    "denoise": { "type": "string", "enum": ["icosym", "n2n"], "description": "Denoiser choice (`icosym` default or legacy `n2n`)." },
                    "denoise_model": { "type": "string", "description": "Optional `.icosym` model for ~2s Zero-Shot denoising during reconstruction." },
                    "pixel": { "type": "number", "description": "Raw pixel size in Å (only needed when file/mdoc omits it)." },
                    "fresh": { "type": "boolean", "description": "Redo alignment and CTF instead of reusing existing steps." },
                    "membranes": { "type": "boolean", "description": "Also run MemBrain-seg membrane segmentation on display tomogram." }
                },
                "required": ["input"],
                "additionalProperties": false
            }
        },
        {
            "name": "tmv_membranes",
            "description": "Segment membranes, vesicles, and microtubules in a 3D tomogram using MemBrain-seg.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string", "description": "Path to 3D tomogram `.mrc`." },
                    "model": { "type": "string", "description": "Optional path to MemBrain-seg `.ckpt` (uses configured default if omitted)." }
                },
                "required": ["input"],
                "additionalProperties": false
            }
        },
        {
            "name": "tmv_ctf",
            "description": "Estimate CTF defocus for every micrograph or movie in a folder.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "folder": { "type": "string", "description": "Folder of micrographs or movies." },
                    "pixel": { "type": "number", "description": "Pixel size in Å if missing from metadata." },
                    "kv": { "type": "number", "description": "Acceleration voltage in kV if missing from metadata." },
                    "dose": { "type": "number", "description": "Total dose in e/Å² per movie." },
                    "gain": { "type": "string", "description": "Optional gain reference path." },
                    "fresh": { "type": "boolean", "description": "Recompute instead of reusing finished outputs." }
                },
                "required": ["folder"],
                "additionalProperties": false
            }
        },
        {
            "name": "tmv_sta",
            "description": "Subtomogram averaging (STA). Without `pick`/`points`/`marks`/`template`/`auto`, builds class-average cards and returns `needsChoice: true` so the user can choose.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "inputs": { "type": "array", "items": { "type": "string" }, "description": "One or more tilt-series or tomogram paths." },
                    "pick": { "type": "integer", "minimum": 0, "description": "Card ID chosen by the user." },
                    "points": { "type": "string", "description": "Path to workspace `marks.json` with point marks." },
                    "marks": { "type": "string", "description": "Path to workspace `marks.json` (points, lines, surfaces, spheres, examples)." },
                    "size": { "type": "string", "enum": ["small", "medium", "large"], "description": "Particle size preset for line/surface/membrane marks." },
                    "template": { "type": "string", "description": "Path to an external density map template (`.mrc` or `.em`)." },
                    "auto": { "type": "boolean", "description": "Unattended batch mode: trial cards and pick the strongest." },
                    "kinds": { "type": "boolean", "description": "Sort particles of a finished average into structural classes." },
                    "keep": { "type": "string", "description": "Comma-separated kind IDs to keep when `kinds` is true (e.g. `1,3`)." },
                    "only": { "type": "boolean", "description": "Average only circled examples without searching." },
                    "out": { "type": "string", "description": "Output STA directory." },
                    "pixel": { "type": "number", "description": "Pixel size in Å if missing from files." }
                },
                "required": ["inputs"],
                "additionalProperties": false
            }
        },
        {
            "name": "tmv_spa",
            "description": "One-click single-particle cryo-EM reconstruction on a folder of micrographs or movies.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "folder": { "type": "string", "description": "Folder of micrographs or movies." },
                    "kind": { "type": "string", "description": "Selected particle class ID(s), e.g. `1` or `1,3`." },
                    "symmetry": { "type": "string", "description": "Point-group symmetry, e.g. `C1`, `D7`." },
                    "pixel": { "type": "number", "description": "Pixel size in Å if missing." },
                    "kv": { "type": "number", "description": "Voltage in kV if missing." },
                    "dose": { "type": "number", "description": "Total dose in e/Å² per movie." },
                    "gain": { "type": "string", "description": "Optional gain reference path." },
                    "fresh": { "type": "boolean", "description": "Start over instead of reusing finished steps." }
                },
                "required": ["folder"],
                "additionalProperties": false
            }
        },
        {
            "name": "tmv_run",
            "description": "Auto-detect input data type (tilt series, tomogram, SPA folder, or 2D image) and run the matching TifMrcView Pro pipeline.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string", "description": "Input file or folder path." },
                    "pixel": { "type": "number", "description": "Pixel size in Å if missing." },
                    "kv": { "type": "number", "description": "Voltage in kV if missing." },
                    "fresh": { "type": "boolean", "description": "Start over instead of reusing finished steps." }
                },
                "required": ["input"],
                "additionalProperties": false
            }
        }
    ])).unwrap_or_default();

    tools.push(json!({
        "name": "tmv_autoseg",
        "description": "Zero-click 3D Cryo-ET & resin morphological segmentation combining native Apache-2.0 TmvSegNet-M (or optional MemBrain-seg with out-of-domain credibility check & pure-math 3D Hessian Sheetness fallback), RANSAC spherical vesicles, lumen-verified microtubules vs tube bundles, fine-scale thin filaments, and multi-scale 3D DoG/Hessian particles. Writes isolated `.labels.tif` + `.autoseg.json` manifest without touching raw input folders.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input": { "type": "string", "description": "Path to 3D tomogram `.mrc` / `.tif`." },
                "out": { "type": "string", "description": "Output `.labels.tif` path (required unless `merge_into_labels: true`)." },
                "profile": { "type": "string", "enum": ["auto", "cell", "complex", "resin"], "description": "Specimen profile (`cell` cryo-FIB lamella, `complex` macromolecular/basal-body, `resin` plastic section)." },
                "quality": { "type": "string", "enum": ["fast", "standard", "full"], "description": "Accuracy/speed budget (default: `standard`)." },
                "sam": { "type": "string", "enum": ["auto", "2.1", "3.1", "hybrid", "off"], "description": "Deprecated compatibility flag (SAM removed from 3D autoseg)." },
                "classes": { "type": "string", "description": "Comma-separated morphological classes to enable: `membrane,vesicle,microtubule,bundle,filament,particle`." },
                "membrane_model": { "type": "string", "description": "Optional explicit `.safetensors` (TmvSegNet-M) or `.ckpt` (MemBrain-seg) path." },
                "no_membrain": { "type": "boolean", "description": "Force pure-math 3D Hessian sheetness detector (skip neural membrane detector)." },
                "require": { "type": "string", "description": "Comma-separated required backends (`membrain`) that must fail fast if unavailable." },
                "rename": { "type": "string", "description": "Comma-separated morphological-to-biological display renames, e.g. `膜=微绒毛质膜,丝束=肌动蛋白丝束`." },
                "pixel": { "type": "number", "description": "Pixel size in Å if missing from header." },
                "bright": { "type": "boolean", "description": "Set true if biological density is bright (positive) rather than dark EM density." },
                "budget_s": { "type": "number", "description": "Time budget in seconds for neural membrane inference." },
                "merge_into_labels": { "type": "boolean", "description": "Allow writing directly to the input's default `.labels.tif` path." }
            },
            "required": ["input"],
            "additionalProperties": false
        }
    }));

    tools.push(json!({
        "name": "tmv_seg_learn",
        "description": "Train a pure-CPU 37-channel physical-scale pyramid 3D Random Forest (`tmv-voxel-forest-features3d-v1`) from sparse multi-class scribbles on 1-5 slices of a Cryo-ET or heavy-metal resin tomogram, saving a reusable `.tmvseg.json` model.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input": { "type": "string", "description": "Path to 3D tomogram `.mrc` / `.tif`." },
                "scribbles": { "type": "string", "description": "Path to 16-bit sparse scribble `.tif` stack (`0`=unlabelled, `>0`=class ID)." },
                "out": { "type": "string", "description": "Output `.tmvseg.json` model path." },
                "pixel": { "type": "number", "description": "Pixel size in Å if missing from header." },
                "trees": { "type": "integer", "description": "Number of trees in the 3D random forest (default: 32)." }
            },
            "required": ["input", "scribbles", "out"],
            "additionalProperties": false
        }
    }));

    tools.push(json!({
        "name": "tmv_seg_apply",
        "description": "Apply a trained physical-scale 3D Forest `.tmvseg.json` model across an entire 3D tomogram using memory-bounded tiled streaming (`<= 1 GiB` scratch) and write a 16-bit `.labels.tif` stack.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input": { "type": "string", "description": "Path to 3D tomogram `.mrc` / `.tif`." },
                "model": { "type": "string", "description": "Path to `.tmvseg.json` model created by `tmv_seg_learn`." },
                "out": { "type": "string", "description": "Output 16-bit `.labels.tif` path." },
                "pixel": { "type": "number", "description": "Pixel size in Å if missing from header." },
                "min_conf": { "type": "number", "description": "Minimum confidence threshold in `[0, 1]` (voxels below are set to 0)." },
                "tile_xy": { "type": "integer", "description": "Streaming XY tile size (default: 256)." },
                "tile_z": { "type": "integer", "description": "Streaming Z tile size (default: 64)." }
            },
            "required": ["input", "model", "out"],
            "additionalProperties": false
        }
    }));

    tools.push(json!({
        "name": "tmv_seg_eval",
        "description": "Quantitatively evaluate a 3D segmentation `.labels.tif` against ground truth using exact anisotropic 3D EDT Surface Dice (`τ=max(2nm,1vox)` & fixed `2nm`), 3D `clDice/clRecall/clPrecision`, `PQ@0.5`, `VI_split`, `VI_merge`, and `ARAND`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pred": { "type": "string", "description": "Path to predicted 16-bit `.labels.tif`." },
                "gt": { "type": "string", "description": "Path to ground-truth 16-bit `.labels.tif`." },
                "pixel": { "type": "number", "description": "Isotropic voxel size in Å (default: 10.0)." },
                "json": { "type": "string", "description": "Optional path to write full JSON metrics report." }
            },
            "required": ["pred", "gt"],
            "additionalProperties": false
        }
    }));

    tools.push(json!({
        "name": "tmv_ncc",
        "description": "Compute streaming Z-slab double-precision 3D Gaussian-weighted local half-map normalized cross-correlation (Even↔Odd) on two co-registered tomograms and write a float32 scalar `.mrc` map (invalid/zero-variance voxels written as NaN for honest no-data rendering).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "even": { "type": "string", "description": "Path to Even half-map `.mrc`." },
                "odd": { "type": "string", "description": "Path to Odd half-map `.mrc`." },
                "out": { "type": "string", "description": "Output local-NCC scalar `.mrc` path." },
                "window_a": { "type": "number", "description": "Gaussian window FWHM in Å (default: `clamp(16 * apix, 40, 180)`)." },
                "pixel": { "type": "number", "description": "Pixel size in Å override." }
            },
            "required": ["even", "odd", "out"],
            "additionalProperties": false
        }
    }));

    tools.push(json!({
        "name": "tmv_iso",
        "description": "Extract a raw-density Flying-Edges isosurface mesh (`.tmvm`, `.glb`, `.obj`) with optional Label Color-Zone, PDB Color-Zone, or Scalar/Volume colormap coloring.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input": { "type": "string", "description": "Path to 3D density volume `.mrc` / `.tif`." },
                "out": { "type": "string", "description": "Optional output `.tmvm` mesh path." },
                "from": { "type": "string", "description": "Optional reference `.figure.json` v2 to inherit threshold/smooth/color settings." },
                "sigma": { "type": "number", "description": "Isosurface threshold in σ units." },
                "level": { "type": "number", "description": "Explicit absolute density threshold." },
                "volume_frac": { "type": "number", "description": "Foreground voxel fraction (0..1) for quantile-matched isosurface." },
                "bright": { "type": "boolean", "description": "Positive-is-density polarity (default false = cryo-EM dark density)." },
                "smooth": { "type": "number", "description": "3D Gaussian pre-smoothing σ in voxels (default 0)." },
                "stride": { "type": "integer", "minimum": 1, "description": "Mesh extraction stride (1 = full resolution)." },
                "cap": { "type": "boolean", "description": "Cap open volume boundary faces." },
                "roi": { "type": "string", "description": "Sub-box ROI `x0,y0,z0,x1,y1,z1`." },
                "bin": { "type": "integer", "minimum": 1, "description": "Override voxel binning factor." },
                "pixel": { "type": "number", "description": "Pixel size override in Å." },
                "dust_size": { "type": "number", "description": "Hide disconnected components smaller than this size in Å." },
                "labels": { "type": "string", "description": "`.labels.tif` path for Label Color-Zone coloring." },
                "pdb": { "type": "string", "description": "PDB/mmCIF path for atomic Color-Zone coloring." },
                "transform": { "type": "string", "description": "JSON file with 4×4 physical rigid transform for `pdb`." },
                "fitmap": { "type": "boolean", "description": "Run bounded rigid-body fitmap on `pdb` before coloring." },
                "scalar": { "type": "string", "enum": ["height", "radial"], "description": "Analytic scalar coloring field." },
                "scalar_volume": { "type": "string", "description": "External float32 scalar `.mrc` map (e.g. `tmv_ncc` or local resolution)." },
                "zone_radius": { "type": "number", "description": "Color-Zone propagation radius in Å (default 18)." },
                "colormap": { "type": "string", "enum": ["viridis", "magma", "turbo", "bwr", "locres"], "description": "Scalar colormap name." },
                "range": { "type": "string", "description": "Scalar display range `lo,hi` (e.g. `0,0.85`)." },
                "glb": { "type": "string", "description": "Optional glTF `.glb` export path." },
                "obj": { "type": "string", "description": "Optional Wavefront `.obj` export path." }
            },
            "required": ["input"],
            "additionalProperties": false
        }
    }));

    tools.push(json!({
        "name": "tmv_mol",
        "description": "Generate an atomic molecular mesh (`.tmvm`) in Cartoon, Surface (MolMap), Tube, or Goodsell Spheres representation aligned to an optional reference density volume and rigid transform.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input": { "type": "string", "description": "Input `.pdb` or `.cif` file." },
                "out": { "type": "string", "description": "Output `.tmvm` mesh path." },
                "ref": { "type": "string", "description": "Optional reference density `.mrc` for coordinate frame alignment." },
                "repr": { "type": "string", "enum": ["cartoon", "surface", "tube", "spheres", "goodsell"], "description": "Molecular representation." },
                "res": { "type": "number", "description": "Gaussian surface resolution in Å (for `surface`)." },
                "color": { "type": "string", "enum": ["chain", "ss", "bfactor", "goodsell", "element"], "description": "Molecular color scheme." },
                "transform": { "type": "string", "description": "Optional JSON file with 4×4 physical Å rigid transform." },
                "scale": { "type": "number", "description": "Ribbon width scale for `cartoon`." },
                "radius": { "type": "number", "description": "Backbone radius in Å for `tube`." },
                "pixel": { "type": "number", "description": "Pixel size override in Å." }
            },
            "required": ["input"],
            "additionalProperties": false
        }
    }));

    tools.push(json!({
        "name": "tmv_fitmap",
        "description": "Bounded local rigid-body correlation fitting of an atomic PDB/mmCIF model into a 3D density map. Can export both the transform JSON (`out`) and a provenance-tagged transformed PDB (`out_pdb`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "volume": { "type": "string", "description": "Path to 3D density map `.mrc`." },
                "pdb": { "type": "string", "description": "Path to atomic model `.pdb` or `.cif`." },
                "start": { "type": "string", "description": "Optional initial 4×4 transform JSON." },
                "res": { "type": "number", "description": "Simulated-map resolution in Å (default 10)." },
                "smooth": { "type": "number", "description": "Optional Gaussian smoothing σ on target density." },
                "bright": { "type": "boolean", "description": "Set true if target density is positive-bright." },
                "atoms": { "type": "boolean", "description": "Fit raw heavy-atom positions instead of simulated map." },
                "max_shift": { "type": "number", "description": "Maximum allowed translation in Å (default 20)." },
                "max_angle": { "type": "number", "description": "Maximum allowed rotation in degrees (default 30)." },
                "pixel": { "type": "number", "description": "Pixel size override in Å." },
                "out": { "type": "string", "description": "Optional JSON output path for transform and correlation report." },
                "out_pdb": { "type": "string", "description": "Optional transformed `.pdb` output path (applied once with SHA-256 REMARK)." }
            },
            "required": ["volume", "pdb"],
            "additionalProperties": false
        }
    }));

    let mut fig_props = serde_json::Map::new();
    for (k, v) in [
        ("input", json!({ "type": "string", "description": "Input 3D tomogram `.mrc` / `.tif` (optional if `from`, `pdb`, or `render_bundle` is provided)." })),
        ("out", json!({ "type": "string", "description": "Output `.png` file path (also writes `<out>.figure.json`)." })),
        ("from", json!({ "type": "string", "description": "Reference `.figure.json` v2 to replay camera, style, threshold, and annotations." })),
        ("threshold", json!({ "type": "string", "enum": ["sigma", "volume", "level"], "description": "Threshold transfer mode when replaying `from` on a new volume (default: `sigma`)." })),
        ("force_level", json!({ "type": "boolean", "description": "Explicitly allow absolute `level` lock across two different volumes." })),
        ("autoseg", json!({ "type": "boolean", "description": "Run zero-click 3D morphological segmentation before Color-Zone rendering." })),
        ("profile", json!({ "type": "string", "enum": ["auto", "cell", "complex", "resin"], "description": "Specimen profile for `autoseg`." })),
        ("quality", json!({ "type": "string", "enum": ["fast", "standard", "full"], "description": "Quality tier for `autoseg`." })),
        ("sam", json!({ "type": "string", "enum": ["auto", "2.1", "3.1", "hybrid", "off"], "description": "SAM policy for `autoseg`." })),
        ("classes", json!({ "type": "string", "description": "Comma-separated classes for `autoseg`." })),
        ("no_membrain", json!({ "type": "boolean", "description": "Force pure-math Hessian sheetness in `autoseg`." })),
        ("rename", json!({ "type": "string", "description": "Comma-separated label renames for `autoseg`." })),
        ("labels", json!({ "type": "string", "description": "Existing `.labels.tif` path for Color-Zone coloring." })),
        ("scalar", json!({ "type": "string", "enum": ["height", "radial"], "description": "Analytic scalar field coloring." })),
        ("scalar_volume", json!({ "type": "string", "description": "External float32 scalar `.mrc` map (e.g. from `tmv_ncc`)." })),
        ("scalar_label", json!({ "type": "string", "description": "Custom colorbar title (e.g. `Even-Odd Local NCC`)." })),
        ("scalar_unit", json!({ "type": "string", "description": "Optional colorbar unit string." })),
        ("pdb", json!({ "type": "string", "description": "Atomic model `.pdb` or `.cif` overlay." })),
        ("fitmap", json!({ "type": "boolean", "description": "Run rigid-body fitmap on `pdb` into `input` before rendering." })),
        ("transform", json!({ "type": "string", "description": "Precomputed 4×4 transform JSON for `pdb`." })),
        ("repr", json!({ "type": "string", "enum": ["cartoon", "surface", "tube", "spheres", "goodsell"], "description": "Atomic representation (default: `cartoon`)." })),
        ("res", json!({ "type": "number", "description": "Surface / fitmap resolution in Å." })),
        ("mol_color", json!({ "type": "string", "enum": ["chain", "ss", "bfactor", "goodsell", "element"], "description": "Atomic color mode." })),
        ("preset", json!({ "type": "string", "enum": ["soft", "goodsell", "studio", "glass", "classic"], "description": "Lighting / rendering preset." })),
        ("view", json!({ "type": "string", "enum": ["front", "oblique", "side", "yz", "panorama"], "description": "Camera view preset or 3-panel `panorama`." })),
        ("panorama", json!({ "type": "boolean", "description": "Render calibrated 3-panel XY/XZ/YZ orthographic Goodsell panorama." })),
        ("yaw", json!({ "type": "number", "description": "Camera yaw angle in radians." })),
        ("pitch", json!({ "type": "number", "description": "Camera pitch angle in radians." })),
        ("sigma", json!({ "type": "number", "description": "Isosurface threshold in σ." })),
        ("level", json!({ "type": "number", "description": "Explicit absolute isosurface threshold." })),
        ("volume_frac", json!({ "type": "number", "description": "Foreground voxel fraction (0..1) for quantile-matched isosurface." })),
        ("bright", json!({ "type": "boolean", "description": "Positive-is-density polarity." })),
        ("smooth", json!({ "type": "number", "description": "3D Gaussian pre-smoothing σ in voxels." })),
        ("stride", json!({ "type": "integer", "minimum": 1, "description": "Mesh extraction stride." })),
        ("cap", json!({ "type": "boolean", "description": "Cap open volume boundaries (leave false to demonstrate true wedge closure)." })),
        ("roi", json!({ "type": "string", "description": "Sub-box ROI `x0,y0,z0,x1,y1,z1`." })),
        ("bin", json!({ "type": "integer", "minimum": 1, "description": "Voxel binning factor override." })),
        ("dust_size", json!({ "type": "number", "description": "Hide disconnected dust components smaller than this size in Å." })),
        ("glass", json!({ "type": "number", "description": "Fresnel glass opacity (0..0.95) for density shell over docked PDB." })),
        ("slice", json!({ "type": "number", "description": "Normalized Z position (0..1) to composite an XY tomogram slice plane." })),
        ("colormap", json!({ "type": "string", "enum": ["viridis", "magma", "turbo", "bwr", "locres"], "description": "Scalar colormap name." })),
        ("range", json!({ "type": "string", "description": "Scalar display range `lo,hi`." })),
        ("zone_radius", json!({ "type": "number", "description": "Color-Zone propagation radius in Å." })),
        ("pixel", json!({ "type": "number", "description": "Pixel size override in Å." })),
        ("size", json!({ "type": "integer", "minimum": 256, "maximum": 8192, "description": "Output long-side resolution in pixels (default 2400)." })),
        ("legend", json!({ "type": "boolean", "description": "Include automatic Color Legend / scalar colorbar (default true)." })),
        ("scale_bar", json!({ "type": "boolean", "description": "Include calibrated physical scale bar (default true)." })),
        ("transparent", json!({ "type": "boolean", "description": "Render with transparent background." })),
        ("glb", json!({ "type": "string", "description": "Optional glTF `.glb` export alongside PNG." })),
        ("obj", json!({ "type": "string", "description": "Optional `.obj` export alongside PNG." })),
        ("bundle", json!({ "type": "string", "description": "Export portable offline render bundle directory (`scene.figure.json` + `.tmvm`)." })),
        ("render_bundle", json!({ "type": "string", "description": "Render an existing portable bundle directory to `out` PNG." })),
        ("dry_run", json!({ "type": "boolean", "description": "Resolve and return `FigureSpecV2` JSON without running autoseg or WebGL2." })),
    ] {
        fig_props.insert(k.to_string(), v);
    }
    tools.push(json!({
        "name": "tmv_figure",
        "description": "End-to-end headless WebGL2 publication 3D figure renderer (identical shaders, 64-dir AO, hybrid contours, Fresnel glass, scale bar, and calibrated Color Legend / Colorbar as Desktop Figure Studio). Supports zero-click `autoseg: true`, `from` `.figure.json` v2 cross-volume replay, 3-panel XY/XZ/YZ `panorama`, `scalar_volume` (NCC/LocRes), `pdb` + `fitmap`, `dry_run`, and portable `bundle`/`render_bundle` handoff.",
        "inputSchema": {
            "type": "object",
            "properties": Value::Object(fig_props),
            "additionalProperties": false
        }
    }));

    Value::Array(tools)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn mcp_handshake_tools_list_and_errors() {
        let input = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{},\"clientInfo\":{\"name\":\"test\",\"version\":\"1\"}}}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/list\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"nonexistent/method\"}\n",
        );
        let mut reader = Cursor::new(input.as_bytes());
        let mut out = Vec::new();
        serve_io(&mut reader, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        // Notification must NOT produce a response -> 4 responses total.
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[0]["id"], 1);
        assert_eq!(lines[0]["result"]["protocolVersion"], "2025-03-26");
        assert_eq!(lines[0]["result"]["serverInfo"]["name"], "tmv");
        assert_eq!(lines[1]["id"], 2);
        assert_eq!(lines[1]["result"], json!({}));
        assert_eq!(lines[2]["id"], 3);
        let tools = lines[2]["result"]["tools"].as_array().unwrap();
        let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
        for expected in [
            "tmv_info", "tmv_inspect", "tmv_denoise", "tmv_denoise_batch", "tmv_tomo",
            "tmv_autoseg", "tmv_seg_learn", "tmv_seg_apply", "tmv_seg_eval", "tmv_ncc", "tmv_iso", "tmv_mol", "tmv_fitmap", "tmv_figure",
        ] {
            assert!(names.contains(&expected), "missing MCP tool `{expected}`");
        }
        // Every tool must enforce strict additionalProperties: false
        for t in tools {
            assert_eq!(
                t["inputSchema"]["additionalProperties"],
                json!(false),
                "tool {} missing additionalProperties: false",
                t["name"]
            );
        }
        assert_eq!(lines[3]["id"], 4);
        assert_eq!(lines[3]["error"]["code"], -32601);
    }

    #[test]
    fn mcp_ncc_and_figure_dry_run_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let dims = [16usize, 16, 12];
        let vol: Vec<f32> = (0..dims[0] * dims[1] * dims[2])
            .map(|i| ((i % 16) as f32 * 0.4).sin() + ((i / 16) as f32 * 0.3).cos())
            .collect();
        let ev = dir.path().join("ev.mrc");
        let od = dir.path().join("od.mrc");
        let ncc_out = dir.path().join("ncc.mrc");
        crate::tomo::output::write_mrc(ev.to_str().unwrap(), &vol, dims, 10.0, false).unwrap();
        crate::tomo::output::write_mrc(od.to_str().unwrap(), &vol, dims, 10.0, false).unwrap();

        let reqs = [
            json!({"jsonrpc":"2.0","id":20,"method":"tools/call","params":{"name":"tmv_ncc","arguments":{
                "even": ev.to_str().unwrap(),
                "odd": od.to_str().unwrap(),
                "out": ncc_out.to_str().unwrap(),
                "window_a": 40.0
            }}}),
            json!({"jsonrpc":"2.0","id":21,"method":"tools/call","params":{"name":"tmv_figure","arguments":{
                "input": ev.to_str().unwrap(),
                "preset": "goodsell",
                "panorama": true,
                "sigma": 1.8,
                "dry_run": true
            }}}),
        ];
        let payload = reqs.iter().map(|v| serde_json::to_string(v).unwrap()).collect::<Vec<_>>().join("\n") + "\n";
        let mut reader = Cursor::new(payload.as_bytes());
        let mut out = Vec::new();
        serve_io(&mut reader, &mut out).unwrap();
        let lines: Vec<Value> = String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["result"]["isError"], false, "ncc err: {}", lines[0]);
        assert!(ncc_out.is_file());
        assert_eq!(lines[1]["result"]["isError"], false, "figure dry_run err: {}", lines[1]);
        assert_eq!(lines[1]["result"]["structuredContent"]["dryRun"], true);
        assert_eq!(lines[1]["result"]["structuredContent"]["spec"]["output"]["kind"], "panorama");
        assert_eq!(lines[1]["result"]["structuredContent"]["spec"]["style"]["preset"], "goodsell");
    }

    #[test]
    fn mcp_inspect_and_icosym_zeroshot_batch_roundtrip() {
        std::env::set_var("TMV_GPU", "cpu");
        let dir = tempfile::tempdir().unwrap();
        let dims = [24usize, 24, 32];
        let n = dims[0] * dims[1] * dims[2];
        let mk_vol = |seed: u64, scale: f32| -> Vec<f32> {
            let mut s = seed | 1;
            (0..n).map(|i| {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                let u = ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
                let x = (i % 24) as f32 * 0.26;
                let y = ((i / 24) % 24) as f32 * 0.26;
                let z = (i / (24 * 24)) as f32 * 0.2;
                scale * (x.sin() * y.cos() + z.cos() + 0.5 * u)
            }).collect()
        };
        let p1 = dir.path().join("tomo_a.mrc");
        let p2 = dir.path().join("tomo_b.mrc");
        let mpath = dir.path().join("shared.icosym");
        crate::tomo::output::write_mrc(p1.to_str().unwrap(), &mk_vol(11, 1.0), dims, 20.0, false).unwrap();
        crate::tomo::output::write_mrc(p2.to_str().unwrap(), &mk_vol(22, 5.0), dims, 20.0, false).unwrap();

        let reqs = [
            json!({"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"tmv_inspect","arguments":{"path": p1.to_str().unwrap()}}}),
            json!({"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"tmv_denoise","arguments":{
                "input": p1.to_str().unwrap(),
                "method": "icosym",
                "steps": 10,
                "save_model": mpath.to_str().unwrap()
            }}}),
            json!({"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"tmv_denoise_batch","arguments":{
                "inputs": [p2.to_str().unwrap()],
                "model": mpath.to_str().unwrap()
            }}}),
        ];
        let payload = reqs.iter().map(|v| serde_json::to_string(v).unwrap()).collect::<Vec<_>>().join("\n") + "\n";
        let mut reader = Cursor::new(payload.as_bytes());
        let mut out = Vec::new();
        serve_io(&mut reader, &mut out).unwrap();
        let lines: Vec<Value> = String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(lines.len(), 3);

        // 1. Inspect result
        let r0 = &lines[0]["result"];
        assert_eq!(r0["isError"], false);
        assert_eq!(r0["structuredContent"]["dims"], json!([24, 24, 32]));
        assert_eq!(r0["structuredContent"]["recommended"], "icosym");

        // 2. Train + save .icosym bundle
        let r1 = &lines[1]["result"];
        assert_eq!(r1["isError"], false, "denoise err: {r1}");
        assert_eq!(r1["structuredContent"]["method"], "icosym");
        assert!(mpath.is_file(), "saved .icosym model missing");
        let out1 = r1["structuredContent"]["output"].as_str().unwrap();
        assert!(Path::new(out1).is_file());

        // 3. Zero-shot batch inference on tomo_b with 0 training steps
        let r2 = &lines[2]["result"];
        assert_eq!(r2["isError"], false, "batch err: {r2}");
        assert_eq!(r2["structuredContent"]["mode"], "zeroshot-recal");
        assert_eq!(r2["structuredContent"]["trainSeconds"], 0.0);
        let out2 = r2["structuredContent"]["output"].as_str().unwrap();
        assert!(Path::new(out2).is_file());
    }

    #[test]
    fn mcp_seg_learn_apply_eval_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let dims = [20usize, 20, 12];
        let plane = dims[0] * dims[1];
        let mut vol = vec![0.0f32; plane * dims[2]];
        let mut gt_slices: Vec<(usize, Vec<u16>)> = Vec::new();
        for z in 0..dims[2] {
            let mut sl = vec![0u16; plane];
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let inside = (5..=14).contains(&x) && (5..=14).contains(&y) && (2..=9).contains(&z);
                    vol[z * plane + y * dims[0] + x] = if inside { -4.0 } else { 2.0 };
                    sl[y * dims[0] + x] = if inside { 1 } else { 2 };
                }
            }
            gt_slices.push((z, sl));
        }
        let vol_path = dir.path().join("synth.mrc");
        crate::tomo::output::write_mrc(vol_path.to_str().unwrap(), &vol, dims, 10.0, false).unwrap();

        let mut scrib = crate::labels::Labels::new(dims[0], dims[1], dims[2]);
        let mut s5 = vec![0u16; plane];
        for y in 7..=12 {
            for x in 7..=12 {
                s5[y * dims[0] + x] = 1;
            }
        }
        for y in 0..=3 {
            for x in 0..=3 {
                s5[y * dims[0] + x] = 2;
            }
        }
        scrib.apply_classes(&[(5, s5)], 0);
        let scrib_path = dir.path().join("scribbles.labels.tif");
        scrib.write_stack(&scrib_path).unwrap();

        let mut gt = crate::labels::Labels::new(dims[0], dims[1], dims[2]);
        gt.apply_classes(&gt_slices, 0);
        let gt_path = dir.path().join("gt.labels.tif");
        gt.write_stack(&gt_path).unwrap();

        let model_path = dir.path().join("forest.tmvseg.json");
        let pred_path = dir.path().join("pred.labels.tif");
        let eval_json = dir.path().join("eval.json");

        let reqs = [
            json!({"jsonrpc":"2.0","id":30,"method":"tools/call","params":{"name":"tmv_seg_learn","arguments":{
                "input": vol_path.to_str().unwrap(),
                "scribbles": scrib_path.to_str().unwrap(),
                "out": model_path.to_str().unwrap(),
                "trees": 8
            }}}),
            json!({"jsonrpc":"2.0","id":31,"method":"tools/call","params":{"name":"tmv_seg_apply","arguments":{
                "input": vol_path.to_str().unwrap(),
                "model": model_path.to_str().unwrap(),
                "out": pred_path.to_str().unwrap(),
                "tile_xy": 16,
                "tile_z": 8
            }}}),
            json!({"jsonrpc":"2.0","id":32,"method":"tools/call","params":{"name":"tmv_seg_eval","arguments":{
                "pred": pred_path.to_str().unwrap(),
                "gt": gt_path.to_str().unwrap(),
                "pixel": 10.0,
                "json": eval_json.to_str().unwrap()
            }}}),
        ];
        let payload = reqs.iter().map(|v| serde_json::to_string(v).unwrap()).collect::<Vec<_>>().join("\n") + "\n";
        let mut reader = Cursor::new(payload.as_bytes());
        let mut out = Vec::new();
        serve_io(&mut reader, &mut out).unwrap();
        let lines: Vec<Value> = String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(lines.len(), 3);

        assert_eq!(lines[0]["result"]["isError"], false, "seg_learn err: {}", lines[0]);
        assert_eq!(lines[0]["result"]["structuredContent"]["command"], "seg-learn");
        assert!(model_path.is_file());

        assert_eq!(lines[1]["result"]["isError"], false, "seg_apply err: {}", lines[1]);
        assert_eq!(lines[1]["result"]["structuredContent"]["command"], "seg-apply");
        assert!(pred_path.is_file());

        assert_eq!(lines[2]["result"]["isError"], false, "seg_eval err: {}", lines[2]);
        assert!(eval_json.is_file());
        assert!(lines[2]["result"]["structuredContent"]["classes"].as_array().is_some_and(|c| !c.is_empty()));
    }
}
