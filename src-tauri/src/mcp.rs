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

const SERVER_INSTRUCTIONS: &str = "TifMrcView Pro (`tmv`) cryo-EM / cryo-ET processing server. \
Use `tmv_info` to check GPU/models, `tmv_inspect` to inspect an MRC/TIFF file before running, \
`tmv_denoise` for 3D zero-phase IcoSym-3D denoising (self-supervised or ~2s zero-shot via a 0.27 MB `.icosym` model) \
or 2D N2V/NLM/NAD3D, `tmv_denoise_batch` to denoise many tomograms in ~2s each with one `.icosym` model, \
and `tmv_tomo` / `tmv_membranes` / `tmv_ctf` / `tmv_sta` / `tmv_spa` for full pipelines.";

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
        "tmv_info" => exec_for_mcp("info", &[]),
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

fn tool_definitions() -> Value {
    let _ = Path::new("");
    json!([
        {
            "name": "tmv_info",
            "description": "Report TifMrcView Pro (`tmv`) version, detected GPU backend/card (CUDA/Metal/Vulkan/CPU), CPU threads, supported denoising methods (including IcoSym-3D), and configured MemBrain/SAM models.",
            "inputSchema": {
                "type": "object",
                "properties": {},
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
    ])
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
        assert!(names.contains(&"tmv_info"));
        assert!(names.contains(&"tmv_inspect"));
        assert!(names.contains(&"tmv_denoise"));
        assert!(names.contains(&"tmv_denoise_batch"));
        assert!(names.contains(&"tmv_tomo"));
        assert_eq!(lines[3]["id"], 4);
        assert_eq!(lines[3]["error"]["code"], -32601);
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
}
