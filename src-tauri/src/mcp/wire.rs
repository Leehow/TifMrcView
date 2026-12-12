//! Concurrent duplex MCP JSON-RPC 2.0 wire transport.
//!
//! Fixes all legacy single-threaded wire bugs:
//! - Bounded frame/line reading (16 MiB limit) supporting NDJSON & LSP `Content-Length`.
//! - Dedicated writer thread + concurrent worker threads so `ping`, `tmv_job(status/cancel)`,
//!   and `notifications/cancelled` respond in <10 ms while heavy jobs run.
//! - Bidirectional client response correlation (`roots/list` replies never cause `-32600`).
//! - Protocol-version-strict batching (allowed ONLY in `2025-03-26`, rejected with `-32600` in `2025-06-18`).
//! - Protocol-version-strict `structuredContent` (emitted ONLY in `2025-06-18`).
//! - Compact non-pretty JSON in `content[0].text`.

use std::io::{BufRead, Write};
use std::sync::atomic::Ordering;
use std::sync::{mpsc, Arc};

use anyhow::{bail, Result};
use serde_json::{json, Value};

use super::resources::{
    handle_prompts_get, handle_prompts_list, handle_resource_templates_list, handle_resources_list,
    handle_resources_read,
};
use super::router::dispatch_tool_call;
use super::session::{ProtocolRev, Session};
use super::McpOptions;
use crate::cli::VERSION;
use crate::contract::{profile_instructions, tool_definitions_for_profile, tool_exec_class, ToolExecClass};

const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;

pub fn run_wire_loop<R: BufRead, W: Write + Send>(
    reader: &mut R,
    writer: &mut W,
    opts: McpOptions,
) -> Result<()> {
    let (out_tx, out_rx) = mpsc::channel::<Value>();
    let session = Session::new(opts, out_tx.clone())?;

    std::thread::scope(|scope| -> Result<()> {
        // Dedicated writer thread: serializes all outbound JSON-RPC responses & notifications cleanly.
        let writer_handle = scope.spawn(move || -> Result<()> {
            while let Ok(msg) = out_rx.recv() {
                let s = serde_json::to_string(&msg)?;
                writer.write_all(s.as_bytes())?;
                writer.write_all(b"\n")?;
                writer.flush()?;
            }
            Ok(())
        });

        let mut in_flight = Vec::new();
        loop {
            let Some(payload) = read_bounded_frame(reader)? else {
                break;
            };
            let parsed: Value = match serde_json::from_str(&payload) {
                Ok(v) => v,
                Err(e) => {
                    let _ = out_tx.send(json!({
                        "jsonrpc": "2.0",
                        "id": Value::Null,
                        "error": { "code": -32700, "message": format!("Parse error: {e}") }
                    }));
                    continue;
                }
            };

            // Handle JSON-RPC batch arrays strictly by negotiated MCP revision.
            if let Value::Array(items) = parsed {
                if !session.protocol_rev().allows_batch() {
                    let _ = out_tx.send(json!({
                        "jsonrpc": "2.0",
                        "id": Value::Null,
                        "error": { "code": -32600, "message": format!("Invalid Request: JSON-RPC batching is not supported in MCP {}", session.protocol_rev().as_str()) }
                    }));
                    continue;
                }
                if items.is_empty() {
                    let _ = out_tx.send(json!({
                        "jsonrpc": "2.0",
                        "id": Value::Null,
                        "error": { "code": -32600, "message": "Invalid Request: empty batch" }
                    }));
                    continue;
                }
                let mut batch_resps = Vec::new();
                for item in items {
                    if let Some(r) = handle_single_sync(&session, &item) {
                        batch_resps.push(r);
                    }
                }
                if !batch_resps.is_empty() {
                    let _ = out_tx.send(Value::Array(batch_resps));
                }
                continue;
            }

            // Fast control messages / notifications / client responses execute immediately on reader loop!
            if should_handle_immediately(&parsed) {
                if let Some(resp) = handle_single_sync(&session, &parsed) {
                    let _ = out_tx.send(resp);
                }
                continue;
            }

            // Heavy / async `tools/call` runs on a concurrent scoped thread so `ping`, `tmv_job`,
            // `notifications/cancelled`, and `roots/list` replies stay non-blocking (<10 ms)!
            let sess = session.clone();
            let tx = out_tx.clone();
            let h = scope.spawn(move || {
                if let Some(resp) = handle_single_sync(&sess, &parsed) {
                    let _ = tx.send(resp);
                }
            });
            in_flight.push(h);
        }

        // Wait for all concurrent handlers to finish before closing writer channel.
        for h in in_flight {
            let _ = h.join();
        }
        drop(out_tx);
        drop(session);
        writer_handle
            .join()
            .map_err(|_| anyhow::anyhow!("MCP writer thread panicked"))??;
        Ok(())
    })
}

fn should_handle_immediately(msg: &Value) -> bool {
    let method = msg.get("method").and_then(Value::as_str);
    // Client response (no `method`, has `id`) or notification (no `id`) -> immediate!
    if method.is_none() || msg.get("id").is_none() || msg.get("id").is_some_and(Value::is_null) {
        return true;
    }
    match method {
        Some("initialize" | "ping" | "tools/list" | "resources/list" | "resources/templates/list" | "resources/read" | "resources/subscribe" | "resources/unsubscribe" | "prompts/list" | "prompts/get") => true,
        Some("tools/call") => {
            let params = msg.get("params");
            let name = params.and_then(|p| p.get("name")).and_then(Value::as_str).unwrap_or("");
            let args = params.and_then(|p| p.get("arguments")).cloned().unwrap_or_else(|| json!({}));
            // `tmv_job(wait)` blocks up to wait_s so spawn it concurrently; `status`/`cancel`/`list`/`help`/`ops`/`inspect`/`info` stay instant!
            if name == "tmv_job" && args.get("action").and_then(Value::as_str) == Some("wait") {
                false
            } else {
                tool_exec_class(name, &args) == ToolExecClass::InlineCpu
            }
        }
        _ => true,
    }
}

fn handle_single_sync(session: &Arc<Session>, msg: &Value) -> Option<Value> {
    let id = msg.get("id").cloned();
    let method = msg.get("method").and_then(Value::as_str);

    // 1. Bidirectional client response to a server-initiated request (has `id`, has `result` or `error`, NO `method`).
    if method.is_none() && id.as_ref().is_some_and(|v| !v.is_null()) {
        if msg.get("result").is_some() || msg.get("error").is_some() {
            session.deliver_client_response(msg);
            return None;
        }
        return Some(rpc_err(id.unwrap(), -32600, "Invalid Request: missing method"));
    }

    // 2. Notifications (no `id` or `id: null`) — NEVER emit a JSON-RPC response.
    if id.is_none() || id.as_ref().is_some_and(Value::is_null) {
        match method {
            Some("notifications/initialized") => {
                session.request_client_roots_async();
            }
            Some("notifications/roots/list_changed") => {
                session.request_client_roots_async();
            }
            Some("notifications/cancelled") => {
                if let Some(req_id) = msg.get("params").and_then(|p| p.get("requestId")) {
                    session.cancel_request(req_id);
                }
            }
            _ => {}
        }
        return None;
    }

    let id = id.unwrap();
    let method = method.unwrap();
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

    match method {
        "initialize" => {
            let client_ver = params.get("protocolVersion").and_then(Value::as_str);
            let negotiated = ProtocolRev::negotiate(client_ver);
            session.set_protocol_rev(negotiated);
            let has_roots = params
                .get("capabilities")
                .and_then(|c| c.get("roots"))
                .is_some();
            session.client_supports_roots.store(has_roots, Ordering::SeqCst);

            Some(rpc_ok(
                id,
                json!({
                    "protocolVersion": negotiated.as_str(),
                    "capabilities": {
                        "tools": { "listChanged": false },
                        "resources": { "subscribe": true, "listChanged": false },
                        "prompts": { "listChanged": false },
                        "logging": {}
                    },
                    "serverInfo": {
                        "name": "tmv",
                        "title": "TifMrcView Pro MCP",
                        "version": VERSION
                    },
                    "instructions": profile_instructions(session.profile())
                }),
            ))
        }
        "ping" => Some(rpc_ok(id, json!({}))),
        "tools/list" => Some(rpc_ok(
            id,
            json!({ "tools": tool_definitions_for_profile(session.profile()) }),
        )),
        "tools/call" => {
            let Some(name) = params.get("name").and_then(Value::as_str) else {
                return Some(rpc_err(id, -32602, "Invalid params: missing tool name"));
            };
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let progress_token = params
                .get("_meta")
                .and_then(|m| m.get("progressToken"))
                .cloned();
            let cancel_flag = session.register_active(&id);
            let res = dispatch_tool_call(session, name, &args, progress_token.as_ref(), &cancel_flag);
            session.unregister_active(&id);
            Some(rpc_ok(id, res))
        }
        "resources/list" => Some(rpc_ok(id, handle_resources_list(session))),
        "resources/templates/list" => Some(rpc_ok(id, handle_resource_templates_list())),
        "resources/read" => {
            let Some(uri) = params.get("uri").and_then(Value::as_str) else {
                return Some(rpc_err(id, -32602, "Invalid params: missing `uri`"));
            };
            match handle_resources_read(session, uri) {
                Ok(v) => Some(rpc_ok(id, v)),
                Err(e) => Some(rpc_err(id, -32602, &format!("{e:#}"))),
            }
        }
        "resources/subscribe" => {
            if let Some(uri) = params.get("uri").and_then(Value::as_str) {
                session
                    .subscriptions
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(uri.to_string());
            }
            Some(rpc_ok(id, json!({})))
        }
        "resources/unsubscribe" => {
            if let Some(uri) = params.get("uri").and_then(Value::as_str) {
                session
                    .subscriptions
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(uri);
            }
            Some(rpc_ok(id, json!({})))
        }
        "prompts/list" => Some(rpc_ok(id, handle_prompts_list())),
        "prompts/get" => {
            let Some(name) = params.get("name").and_then(Value::as_str) else {
                return Some(rpc_err(id, -32602, "Invalid params: missing prompt `name`"));
            };
            let pargs = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            match handle_prompts_get(name, &pargs) {
                Ok(v) => Some(rpc_ok(id, v)),
                Err(e) => Some(rpc_err(id, -32602, &format!("{e:#}"))),
            }
        }
        other => Some(rpc_err(id, -32601, &format!("Method not found: {other}"))),
    }
}

fn read_bounded_frame<R: BufRead>(reader: &mut R) -> Result<Option<String>> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = read_line_bounded(reader, &mut line, MAX_FRAME_BYTES)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed
            .strip_prefix("Content-Length:")
            .or_else(|| trimmed.strip_prefix("content-length:"))
        {
            let len: usize = rest.trim().parse().unwrap_or(0);
            if len > MAX_FRAME_BYTES {
                bail!("frame length {len} exceeds maximum {MAX_FRAME_BYTES} bytes");
            }
            loop {
                line.clear();
                let h = read_line_bounded(reader, &mut line, 8192)?;
                if h == 0 || line.trim().is_empty() {
                    break;
                }
            }
            if len == 0 {
                continue;
            }
            let mut buf = vec![0u8; len];
            reader.read_exact(&mut buf)?;
            return Ok(Some(String::from_utf8(buf)?));
        }
        return Ok(Some(trimmed.to_string()));
    }
}

fn read_line_bounded<R: BufRead>(reader: &mut R, out: &mut String, max_bytes: usize) -> Result<usize> {
    let mut total = 0usize;
    loop {
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            return Ok(total);
        }
        let newline_pos = buf.iter().position(|&b| b == b'\n');
        let take = match newline_pos {
            Some(pos) => pos + 1,
            None => buf.len(),
        };
        if total + take > max_bytes {
            bail!("incoming JSON-RPC line exceeds maximum {max_bytes} bytes");
        }
        out.push_str(std::str::from_utf8(&buf[..take])?);
        reader.consume(take);
        total += take;
        if newline_pos.is_some() {
            return Ok(total);
        }
    }
}

pub fn rpc_ok(id: Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

pub fn rpc_err(id: Value, code: i64, message: &str) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
}
