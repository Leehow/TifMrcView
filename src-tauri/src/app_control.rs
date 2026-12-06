//! Lets a coding agent (Codex, Claude Code…) drive the running Pro app, so
//! the user watches it happen in the window.
//!
//! The app listens on 127.0.0.1 only, on a port chosen by the system, and
//! writes the port and a random token to `agent.json` in its config folder
//! (readable by this user only). `tmv app …` and `tmv mcp` read that file and
//! post `{action, args}` here; the call is handed to the window, whose page
//! runs it with the same code its buttons use (ui/pro/agent.js) and answers
//! with `agent_reply`. Nothing listens on other interfaces; a request must
//! carry the token, name 127.0.0.1/localhost as its host (no DNS rebinding)
//! and come from no web page (no Origin header). The page also asks the user
//! once before the first call is run.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

/// The app's bundle identifier: its config folder carries this name.
const IDENTIFIER: &str = "com.leehow.tifmrcview.pro";

/// Where the running app says how to reach it (TMV_APP_CONTROL overrides).
pub fn discovery_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("TMV_APP_CONTROL") {
        return Some(PathBuf::from(p));
    }
    Some(dirs::config_dir()?.join(IDENTIFIER).join("agent.json"))
}

/// What `agent.json` holds.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Endpoint {
    pub port: u16,
    pub token: String,
    pub pid: u32,
    #[serde(default)]
    pub version: String,
}

pub fn read_endpoint() -> Option<Endpoint> {
    let text = std::fs::read_to_string(discovery_path()?).ok()?;
    serde_json::from_str(&text).ok()
}

// ---------- base64 (PNG pictures in answers) ----------

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn b64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            if i <= c.len() {
                out.push(B64[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

pub fn b64_decode(text: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut acc, mut bits) = (0u32, 0);
    for b in text.bytes() {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\r' | b'\n' => continue,
            _ => bail!("invalid base64"),
        };
        acc = acc << 6 | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Ok(out)
}

// ---------- client (tmv app, tmv mcp) ----------

/// Calls `action` in the running app; the answer is `{ok, …}` as the page gave it.
pub fn call(action: &str, args: &Value, timeout: Duration) -> Result<Value> {
    let ep = read_endpoint().ok_or_else(|| anyhow!(NOT_RUNNING))?;
    let body = serde_json::to_vec(&json!({ "action": action, "args": args, "timeoutMs": timeout.as_millis() as u64 }))?;
    post(&ep, "/v1/call", &body, timeout + Duration::from_secs(10))
}

pub const NOT_RUNNING: &str = "TifMrcView Pro is not running (or is too old for AI assistants). Open TifMrcView Pro first";

/// True when the app answers.
pub fn running() -> Option<Endpoint> {
    let ep = read_endpoint()?;
    post(&ep, "/v1/ping", b"{}", Duration::from_secs(3)).ok().map(|_| ep)
}

fn post(ep: &Endpoint, path: &str, body: &[u8], timeout: Duration) -> Result<Value> {
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], ep.port));
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(3)).map_err(|_| anyhow!(NOT_RUNNING))?;
    s.set_read_timeout(Some(timeout))?;
    s.set_write_timeout(Some(Duration::from_secs(10)))?;
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        ep.port,
        ep.token,
        body.len()
    );
    s.write_all(head.as_bytes())?;
    s.write_all(body)?;
    let mut r = BufReader::new(s);
    let mut status = String::new();
    r.read_line(&mut status).context("TifMrcView Pro did not answer")?;
    let code: u16 = status.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
    let mut len = None;
    loop {
        let mut line = String::new();
        if r.read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                len = v.trim().parse::<usize>().ok();
            }
        }
    }
    let mut buf = Vec::new();
    match len {
        Some(n) => {
            buf.resize(n, 0);
            r.read_exact(&mut buf)?;
        }
        None => {
            r.read_to_end(&mut buf)?;
        }
    }
    let v: Value = serde_json::from_slice(&buf).with_context(|| format!("TifMrcView Pro's answer is not JSON (HTTP {code})"))?;
    if code == 401 || code == 403 {
        bail!("{}", v.get("error").and_then(Value::as_str).unwrap_or("access denied"));
    }
    Ok(v)
}

/// Starts the app when it is not running and waits until it answers.
pub fn ensure_running(wait: Duration) -> Result<Endpoint> {
    if let Some(ep) = running() {
        return Ok(ep);
    }
    launch()?;
    let start = std::time::Instant::now();
    while start.elapsed() < wait {
        std::thread::sleep(Duration::from_millis(500));
        if let Some(ep) = running() {
            return Ok(ep);
        }
    }
    bail!("tried to open TifMrcView Pro but it did not connect within {} s; open it by hand and try again", wait.as_secs())
}

fn launch() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let ok = std::process::Command::new("open").args(["-g", "-b", IDENTIFIER]).status().map(|s| s.success()).unwrap_or(false);
        if ok {
            return Ok(());
        }
    }
    // `tmv` run from inside the app's own binary (`tifmrcview-pro tmv …`, or a
    // `tmv` link to it): start that binary as the app.
    let exe = std::env::current_exe()?;
    let name = exe.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    let exe = std::fs::canonicalize(&exe).unwrap_or(exe);
    let real = exe.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    if name.starts_with("tifmrcview") || real.starts_with("tifmrcview") {
        std::process::Command::new(exe)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()?;
        return Ok(());
    }
    bail!(NOT_RUNNING)
}


// ---------- tmv app / tmv mcp ----------

pub const APP_HELP: &str = r#"tmv app — drive the open TifMrcView Pro window (the user sees every step)

USAGE
  tmv app                         List the actions the app offers (JSON)
  tmv app <action> [key=value …] [--json '{…}'] [--timeout S] [--no-launch]

  Values are read as JSON when they parse (z=12, on=true, pts=[[1,2],[3,4]]),
  else as text (path=/data/ts01.mrc, text=find candidates); key=@file.json reads a JSON
  file (tmv app labels layers=@marks.json). The app is started when it
  is not running (--no-launch: fail instead). The first call asks the user in
  the window to allow the agent. The answer is one JSON object on stdout;
  exit status 0 when "ok" is true, else 1.

  Typical: tmv app status · tmv app open path=… · tmv app ui · tmv app click text=…
           tmv app set ref=… value=… · tmv app wait · tmv app screenshot
"#;

fn parse_value(v: &str) -> Value {
    // key=@file.json reads the value from a JSON file (marks for `tmv app labels`).
    if let Some(Ok(text)) = v.strip_prefix('@').map(std::fs::read_to_string) {
        if let Ok(j) = serde_json::from_str(&text) {
            return j;
        }
    }
    serde_json::from_str(v).unwrap_or_else(|_| Value::String(v.to_string()))
}

/// `tmv app …`; returns the exit status.
pub fn cli_app(args: &[String]) -> i32 {
    if args.first().is_some_and(|a| matches!(a.as_str(), "-h" | "--help")) {
        print!("{APP_HELP}");
        return 0;
    }
    let mut action = None;
    let mut map = serde_json::Map::new();
    let mut timeout = 120u64;
    let mut launch_app = true;
    let mut it = args.iter();
    let fail = |msg: String| {
        println!("{}", json!({"ok": false, "error": msg}));
        1
    };
    while let Some(a) = it.next() {
        match a.as_str() {
            "--json" => match it.next().map(|j| serde_json::from_str::<Value>(j)) {
                Some(Ok(Value::Object(o))) => map.extend(o),
                _ => return fail("--json must be followed by a JSON object".into()),
            },
            "--timeout" => match it.next().and_then(|t| t.parse::<f64>().ok()) {
                Some(t) if t > 0.0 => timeout = t.ceil() as u64,
                _ => return fail("--timeout must be followed by a number of seconds".into()),
            },
            "--no-launch" => launch_app = false,
            _ if action.is_none() && !a.contains('=') => action = Some(a.clone()),
            _ => match a.split_once('=') {
                Some((k, v)) => {
                    map.insert(k.to_string(), parse_value(v));
                }
                None => return fail(format!("cannot read argument `{a}` (write key=value)")),
            },
        }
    }
    let action = action.unwrap_or_else(|| "help".into());
    let ready = if launch_app { ensure_running(Duration::from_secs(60)).map(|_| ()) } else { running().map(|_| ()).ok_or_else(|| anyhow!(NOT_RUNNING)) };
    if let Err(e) = ready {
        return fail(e.to_string());
    }
    match call(&action, &Value::Object(map), Duration::from_secs(timeout)) {
        Ok(v) => {
            println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
            if v.get("ok").and_then(Value::as_bool) == Some(true) { 0 } else { 1 }
        }
        Err(e) => fail(e.to_string()),
    }
}

const MCP_INSTRUCTIONS: &str = "TifMrcView Pro: cryo-ET / cryo-EM processing (motion, CTF, tilt alignment, reconstruction, denoising, membranes, subtomogram averaging, single particles) and a viewer. Two ways in, one set of jobs:\n\
1. tmv_run runs a processing command (tomo, sta, spa, ctf, denoise, membranes, labels, run) as a background job and returns its id; tmv_job follows it (progress, time per step, the result's numbers and output files, the log) and can cancel it; tmv_jobs lists jobs. Every job is recorded with its command line, version and machine, so results can be traced and made again; quote the job id when you report a result. If TifMrcView Pro is open on the user's screen, it shows these jobs and their progress live. tmv_run command=look renders any slice of any input or output (a PNG with a pixel grid) so you can inspect intermediate results before deciding the next step; command=info says the version and GPU. tmv_help explains every command and option.\n\
2. app_* drive the open Pro window itself (open files, press its buttons, mark labels), the user watching every step: start with app_actions and app_call action=status.\n\
Rules: by default the program chooses every processing parameter: pass only what the data needs (--pixel, --kv). To tune, call tmv_params (command=tomo) for the options you may turn, with defaults and ranges; change one at a time, give it in tmv_run options, and compare the job records: result.settings is every value used, result.tuned the ones you gave, result.stepMetrics the numbers of each step (tmv_params metrics=true says what they are) and steps[].summary one sentence per step. A job that ends in state needs_choice waits for the USER's choice (e.g. which STA card or SPA kind): show them the candidates and ask; never choose for them. Report numbers (residuals, FSC resolution, particle counts) as the result gives them.";

const RUN_COMMANDS: [&str; 10] = ["tomo", "sta", "spa", "ctf", "denoise", "membranes", "labels", "run", "look", "info"];

fn mcp_tools() -> Value {
    json!([
        {"name": "tmv_help", "description": "The tmv command reference: every command, its options and what it writes.", "inputSchema": {"type": "object", "properties": {}}},
        {"name": "tmv_params", "description": "Every option an agent may turn: per command and option its step of the pipeline, type, unit, default (or how the program chooses it), allowed range or choices and its effect. Give command (tomo, sta, spa, …) to list one command's. metrics=true lists instead the numbers each step reports (job record steps[i].metrics, result stepMetrics) with units. Pass options to tmv_run as {name: value}; the result's settings say what was used.", "inputSchema": {"type": "object", "properties": {"command": {"type": "string", "description": "tomo, sta, spa, ctf, membranes, look, labels, jobs, setup (default: all)"}, "metrics": {"type": "boolean"}}}},
        {"name": "tmv_run", "description": "Run a TifMrcView Pro processing command (tmv <command> <input> --option value …). Processing commands run as recorded background jobs: the answer comes when the job ends or after waitSeconds, with its id to follow with tmv_job. look and info answer at once (look returns the picture). The open Pro window shows running jobs live.", "inputSchema": {"type": "object", "properties": {
            "command": {"type": "string", "enum": RUN_COMMANDS, "description": "tomo: tilt series → tomogram; sta: subtomogram averaging; spa: single particles; ctf; denoise; membranes; labels: marks → label layers; run: detect and process; look: picture of a slice; info: version and GPU"},
            "input": {"type": "string", "description": "Absolute path of the input file or folder"},
            "inputs": {"type": "array", "items": {"type": "string"}, "description": "More inputs (tmv sta takes several tomograms)"},
            "options": {"type": "object", "description": "Options without the leading --, e.g. {\"for\": \"sta\", \"pixel\": 1.35} or {\"z\": 40, \"region\": \"100,100,300,300\"}; true for a flag such as {\"kinds\": true}", "additionalProperties": {"type": ["string", "number", "boolean"]}},
            "waitSeconds": {"type": "number", "description": "How long to wait for a job to end before answering with its progress (default 30, at most 600)"}
        }, "required": ["command"]}},
        {"name": "tmv_job", "description": "One recorded job: state (running, done, failed, needs_choice, cancelled, stopped), current step and progress, seconds per step, the full result (numbers and intermediate/output files) and the last lines of its log. waitSeconds waits for it to end; cancel=true stops it.", "inputSchema": {"type": "object", "properties": {
            "id": {"type": "string"},
            "waitSeconds": {"type": "number", "description": "Wait up to this long for the job to end (at most 600)"},
            "cancel": {"type": "boolean"}
        }, "required": ["id"]}},
        {"name": "tmv_jobs", "description": "Recorded jobs, newest first: running ones and those of the last day (all=true: the last 30 days), started by agents, in a terminal or by the user.", "inputSchema": {"type": "object", "properties": {"all": {"type": "boolean"}}}},
        {"name": "app_actions", "description": "List the actions the open TifMrcView Pro window offers, with their arguments. Starts the app if needed.", "inputSchema": {"type": "object", "properties": {}}},
        {"name": "app_call", "description": "Run one action in the TifMrcView Pro window (status, open, tabs, ui, click, set, wait, labels, look, screenshot, …; see app_actions). The user sees it happen.", "inputSchema": {"type": "object", "properties": {
            "action": {"type": "string", "description": "Action name from app_actions"},
            "args": {"type": "object", "description": "Arguments of the action"},
            "timeoutSeconds": {"type": "number", "description": "How long to wait for the answer (default 120)"}
        }, "required": ["action"]}},
        {"name": "app_screenshot", "description": "A picture of the image view the user sees in TifMrcView Pro.", "inputSchema": {"type": "object", "properties": {}}}
    ])
}

/// The PNG files an answer names (pictures for the agent to see).
fn png_paths(v: &Value, out: &mut Vec<String>) {
    match v {
        Value::String(s) if s.ends_with(".png") && Path::new(s).is_file() && !out.contains(s) => out.push(s.clone()),
        Value::Array(a) => a.iter().for_each(|x| png_paths(x, out)),
        Value::Object(o) => o.values().for_each(|x| png_paths(x, out)),
        _ => {}
    }
}

/// An MCP answer: the JSON as text, the pictures it names as images.
fn answer(v: &Value, error: bool) -> Value {
    let mut content = vec![json!({"type": "text", "text": serde_json::to_string_pretty(v).unwrap_or_default()})];
    let mut pngs = Vec::new();
    png_paths(v, &mut pngs);
    for p in pngs.into_iter().take(3) {
        if let Ok(bytes) = std::fs::read(&p) {
            content.push(json!({"type": "image", "data": b64_encode(&bytes), "mimeType": "image/png"}));
        }
    }
    json!({"content": content, "isError": error})
}

fn text_error(msg: impl std::fmt::Display) -> Value {
    json!({"content": [{"type": "text", "text": msg.to_string()}], "isError": true})
}

/// The command line `tmv_run` stands for.
fn run_args(args: &Value) -> Result<(String, Vec<String>)> {
    let cmd = args.get("command").and_then(Value::as_str).unwrap_or("");
    if !RUN_COMMANDS.contains(&cmd) {
        bail!("command must be one of {}", RUN_COMMANDS.join(", "));
    }
    let mut out = vec![cmd.to_string()];
    if let Some(i) = args.get("input").and_then(Value::as_str) {
        out.push(i.to_string());
    }
    if let Some(more) = args.get("inputs").and_then(Value::as_array) {
        out.extend(more.iter().filter_map(Value::as_str).map(str::to_string));
    }
    if let Some(opts) = args.get("options").and_then(Value::as_object) {
        for (k, v) in opts {
            let k = k.trim_start_matches('-');
            if k.is_empty() || k.contains(char::is_whitespace) {
                bail!("option name `{k}`");
            }
            match v {
                Value::Bool(true) => out.push(format!("--{k}")),
                Value::Bool(false) | Value::Null => {}
                Value::String(s) => out.extend([format!("--{k}"), s.clone()]),
                other => out.extend([format!("--{k}"), other.to_string()]),
            }
        }
    }
    Ok((cmd.to_string(), out))
}

fn wait_arg(args: &Value, default: f64) -> Duration {
    Duration::from_secs_f64(args.get("waitSeconds").and_then(Value::as_f64).unwrap_or(default).clamp(0.0, 600.0))
}

/// `tmv_run`: a recorded job in the background, or a quick command at once.
fn mcp_run(args: &Value) -> Value {
    let (cmd, argv) = match run_args(args) {
        Ok(x) => x,
        Err(e) => return text_error(e),
    };
    if !crate::jobs::RECORDED.contains(&cmd.as_str()) {
        // look, info: quick, answered straight from their output.
        let exe = match std::env::current_exe() {
            Ok(e) => e,
            Err(e) => return text_error(e),
        };
        let named_tmv = exe.file_stem().and_then(|s| s.to_str()).is_some_and(|s| s.eq_ignore_ascii_case("tmv"));
        let mut c = std::process::Command::new(exe);
        if !named_tmv {
            c.arg("tmv");
        }
        return match c.args(&argv).stdin(std::process::Stdio::null()).output() {
            Ok(o) => {
                let text = String::from_utf8_lossy(&o.stdout);
                match serde_json::from_str::<Value>(text.trim()) {
                    Ok(v) => answer(&v, v.get("ok").and_then(Value::as_bool) != Some(true)),
                    Err(_) => text_error(format!("{text}\n{}", String::from_utf8_lossy(&o.stderr))),
                }
            }
            Err(e) => text_error(e),
        };
    }
    match crate::jobs::spawn(&argv, "agent").and_then(|id| crate::jobs::wait(&id, wait_arg(args, 30.0))) {
        Ok(v) => job_answer(v),
        Err(e) => text_error(e),
    }
}

/// A job record as an MCP answer (failed jobs are errors).
fn job_answer(mut v: Value) -> Value {
    let state = v["state"].as_str().unwrap_or("").to_string();
    v["hint"] = json!(match state.as_str() {
        "running" => "still running: call tmv_job with this id and waitSeconds to follow it",
        "needs_choice" => "waiting for the user's choice: show them the candidates in the result and ask; then run again with their choice",
        "done" => "done: result holds the numbers, outputs lists the files (tmv_run command=look input=<file> shows one)",
        _ => "see result.error / logTail",
    });
    answer(&v, matches!(state.as_str(), "failed" | "stopped"))
}

fn mcp_tool(name: &str, args: &Value) -> Value {
    match name {
        "tmv_help" => return json!({"content": [{"type": "text", "text": crate::cli::help()}]}),
        "tmv_run" => return mcp_run(args),
        "tmv_params" => {
            let c = args.get("command").and_then(Value::as_str);
            if c.is_some_and(|c| c != "all" && !crate::params::command_known(c)) {
                return text_error(format!("no command {} with options", c.unwrap_or("")));
            }
            return answer(&crate::params::json_for(c, args.get("metrics").and_then(Value::as_bool) == Some(true)), false);
        }
        "tmv_jobs" => {
            let recent = if args.get("all").and_then(Value::as_bool) == Some(true) { None } else { Some(Duration::from_secs(24 * 3600)) };
            let list: Vec<Value> = crate::jobs::list(recent).iter().map(crate::jobs::brief).collect();
            return answer(&json!({"jobs": list}), false);
        }
        "tmv_job" => {
            let id = args.get("id").and_then(Value::as_str).unwrap_or("");
            if args.get("cancel").and_then(Value::as_bool) == Some(true) {
                return match crate::jobs::cancel(id) {
                    Ok(v) => answer(&v, false),
                    Err(e) => text_error(e),
                };
            }
            return match crate::jobs::wait(id, wait_arg(args, 0.0)) {
                Ok(v) => job_answer(v),
                Err(e) => text_error(e),
            };
        }
        _ => {}
    }
    let (action, a, timeout) = match name {
        "app_actions" => ("help".to_string(), json!({}), 60),
        "app_screenshot" => ("screenshot".to_string(), json!({}), 60),
        "app_call" => (
            args.get("action").and_then(Value::as_str).unwrap_or("").to_string(),
            args.get("args").cloned().unwrap_or(json!({})),
            args.get("timeoutSeconds").and_then(Value::as_f64).map(|t| t.max(1.0) as u64).unwrap_or(120),
        ),
        _ => return text_error(format!("unknown tool {name}")),
    };
    match ensure_running(Duration::from_secs(60)).and_then(|_| call(&action, &a, Duration::from_secs(timeout))) {
        Ok(v) => answer(&v, v.get("ok").and_then(Value::as_bool) != Some(true)),
        Err(e) => text_error(e),
    }
}

/// `tmv mcp`: a Model Context Protocol server on stdin/stdout for agents
/// that prefer tools to a shell (claude mcp add / codex mcp add).
pub fn cli_mcp(version: &str) -> i32 {
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let Ok(msg) = serde_json::from_str::<Value>(&line) else {
            let _ = writeln!(out, "{}", json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": "parse error"}}));
            continue;
        };
        let Some(id) = msg.get("id").cloned() else { continue }; // a notification
        let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
        let params = msg.get("params").cloned().unwrap_or(json!({}));
        let result = match method {
            "initialize" => Ok(json!({
                "protocolVersion": params.get("protocolVersion").and_then(Value::as_str).unwrap_or("2025-06-18"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "tifmrcview", "version": version},
                "instructions": MCP_INSTRUCTIONS,
            })),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({"tools": mcp_tools()})),
            "tools/call" => Ok(mcp_tool(params.get("name").and_then(Value::as_str).unwrap_or(""), params.get("arguments").unwrap_or(&json!({})))),
            _ => Err(json!({"code": -32601, "message": format!("method not found: {method}")})),
        };
        let reply = match result {
            Ok(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
            Err(e) => json!({"jsonrpc": "2.0", "id": id, "error": e}),
        };
        let _ = writeln!(out, "{reply}");
        let _ = out.flush();
    }
    0
}

// ---------- the `tmv` command of the desktop app ----------

/// Where the app puts its `tmv` command: beside the one the server installer
/// uses (~/.local/bin), so agents find the same name everywhere.
pub fn tmv_link() -> Option<PathBuf> {
    if cfg!(windows) {
        return None;
    }
    Some(dirs::home_dir()?.join(".local").join("bin").join("tmv"))
}

/// Links `tmv` to this app's binary (the binary runs as `tmv` under that
/// name). A real `tmv` already there (the server package) is left alone.
pub fn install_tmv_link() -> Result<PathBuf> {
    let link = tmv_link().ok_or_else(|| anyhow!("on Windows run the program by its full path followed by tmv (see the command in the dialog)"))?;
    #[cfg(unix)]
    let exe = std::env::current_exe()?;
    if let Ok(meta) = std::fs::symlink_metadata(&link) {
        if !meta.file_type().is_symlink() {
            bail!("{} is already another tmv (the server version) and was not replaced; use the full path from the dialog instead", link.display());
        }
        std::fs::remove_file(&link)?;
    }
    std::fs::create_dir_all(link.parent().unwrap())?;
    #[cfg(unix)]
    std::os::unix::fs::symlink(&exe, &link)?;
    Ok(link)
}

// ---------- server (in the app) ----------

#[cfg(feature = "desktop")]
pub mod server {
    use super::*;
    use std::collections::HashMap;
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{mpsc, Arc, Mutex};
    use tauri::{AppHandle, Emitter, Manager};

    /// Calls handed to a window and not answered yet.
    #[derive(Default)]
    pub struct Pending {
        next: AtomicU64,
        waiting: Mutex<HashMap<u64, mpsc::Sender<Value>>>,
    }

    impl Pending {
        pub fn answer(&self, id: u64, reply: Value) -> bool {
            match self.waiting.lock().unwrap().remove(&id) {
                Some(tx) => tx.send(reply).is_ok(),
                None => false,
            }
        }
    }

    fn token() -> String {
        let mut b = [0u8; 24];
        if getrandom::fill(&mut b).is_err() {
            // No OS randomness (never seen): a weaker but unguessable-enough mix.
            let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos();
            for (i, x) in b.iter_mut().enumerate() {
                *x = (t >> ((i % 16) * 8)) as u8 ^ (std::process::id() >> (i % 4 * 8)) as u8;
            }
        }
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    fn write_private(path: &std::path::Path, text: &str) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = path.with_extension("json.tmp");
        let _ = std::fs::remove_file(&tmp);
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            o.mode(0o600);
        }
        let mut f = o.open(&tmp)?;
        f.write_all(text.as_bytes())?;
        drop(f);
        std::fs::rename(&tmp, path)
    }

    /// Starts listening (once per app); errors only print, the app works without it.
    pub fn start(app: AppHandle, pending: Arc<Pending>) {
        let listener = match TcpListener::bind(("127.0.0.1", 0)) {
            Ok(l) => l,
            Err(e) => return eprintln!("agent control: cannot listen: {e}"),
        };
        let port = listener.local_addr().map(|a| a.port()).unwrap_or(0);
        let ep = Endpoint { port, token: token(), pid: std::process::id(), version: app.package_info().version.to_string() };
        match discovery_path() {
            Some(p) => {
                if let Err(e) = write_private(&p, &serde_json::to_string_pretty(&ep).unwrap()) {
                    eprintln!("agent control: cannot write {}: {e}", p.display());
                }
            }
            None => eprintln!("agent control: no config folder"),
        }
        let ep = Arc::new(ep);
        std::thread::Builder::new()
            .name("agent-control".into())
            .spawn(move || {
                for conn in listener.incoming() {
                    let Ok(conn) = conn else { continue };
                    let (app, pending, ep) = (app.clone(), pending.clone(), ep.clone());
                    std::thread::spawn(move || {
                        let _ = handle(conn, &app, &pending, &ep);
                    });
                }
            })
            .ok();
    }

    /// Removes `agent.json` when it is still ours (on quit).
    pub fn stop() {
        if let (Some(p), Some(ep)) = (discovery_path(), read_endpoint()) {
            if ep.pid == std::process::id() {
                let _ = std::fs::remove_file(p);
            }
        }
    }

    struct Request {
        path: String,
        headers: HashMap<String, String>,
        body: Vec<u8>,
    }

    fn read_request(s: &mut TcpStream) -> Result<Request> {
        let mut r = BufReader::new(s.try_clone()?);
        let mut line = String::new();
        r.read_line(&mut line)?;
        let mut parts = line.split_whitespace();
        let method = parts.next().unwrap_or("").to_string();
        let path = parts.next().unwrap_or("").to_string();
        if method != "POST" {
            bail!("method");
        }
        let mut headers = HashMap::new();
        let mut total = 0;
        loop {
            let mut h = String::new();
            let n = r.read_line(&mut h)?;
            total += n;
            if n == 0 || total > 16 * 1024 {
                bail!("headers");
            }
            let h = h.trim_end();
            if h.is_empty() {
                break;
            }
            if let Some((k, v)) = h.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
            }
        }
        let len: usize = headers.get("content-length").and_then(|v| v.parse().ok()).unwrap_or(0);
        if len > 4 << 20 {
            bail!("body");
        }
        let mut body = vec![0; len];
        r.read_exact(&mut body)?;
        Ok(Request { path, headers, body })
    }

    fn respond(s: &mut TcpStream, code: u16, v: &Value) -> std::io::Result<()> {
        let body = serde_json::to_vec(v).unwrap_or_default();
        let reason = match code {
            200 => "OK",
            400 => "Bad Request",
            401 => "Unauthorized",
            403 => "Forbidden",
            404 => "Not Found",
            _ => "Error",
        };
        write!(s, "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len())?;
        s.write_all(&body)
    }

    /// Constant-time comparison of the token.
    fn same(a: &str, b: &str) -> bool {
        a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
    }

    /// Why a request may not be served, if it may not.
    pub(super) fn refuse(headers: &HashMap<String, String>, port: u16, token: &str) -> Option<(u16, &'static str)> {
        // Web pages always send Origin with a POST (and Sec-Fetch-*): never theirs.
        if headers.contains_key("origin") || headers.keys().any(|k| k.starts_with("sec-fetch-")) {
            return Some((403, "requests from web pages are not accepted"));
        }
        let host = headers.get("host").map(String::as_str).unwrap_or("");
        if host != format!("127.0.0.1:{port}") && host != format!("localhost:{port}") {
            return Some((403, "only requests from this computer are accepted"));
        }
        let auth = headers.get("authorization").and_then(|v| v.strip_prefix("Bearer ")).unwrap_or("");
        if !same(auth, token) {
            return Some((401, "wrong token: connect with tmv app (it reads the token TifMrcView Pro wrote)"));
        }
        None
    }

    fn handle(mut s: TcpStream, app: &AppHandle, pending: &Pending, ep: &Endpoint) -> Result<()> {
        if !s.peer_addr()?.ip().is_loopback() {
            return Ok(());
        }
        s.set_read_timeout(Some(Duration::from_secs(10)))?;
        let req = match read_request(&mut s) {
            Ok(r) => r,
            Err(_) => return Ok(respond(&mut s, 400, &json!({"ok": false, "error": "bad request"}))?),
        };
        if let Some((code, msg)) = refuse(&req.headers, ep.port, &ep.token) {
            return Ok(respond(&mut s, code, &json!({"ok": false, "error": msg}))?);
        }
        let reply = match req.path.as_str() {
            "/v1/ping" => json!({"ok": true, "app": app.package_info().name, "version": ep.version, "pid": ep.pid}),
            "/v1/call" => match serde_json::from_slice::<Value>(&req.body) {
                Ok(v) => dispatch(app, pending, v),
                Err(e) => json!({"ok": false, "error": format!("the request is not JSON: {e}")}),
            },
            _ => return Ok(respond(&mut s, 404, &json!({"ok": false, "error": "not found"}))?),
        };
        respond(&mut s, 200, &reply)?;
        Ok(())
    }

    /// The window an agent works in: the one in front, else the main one.
    fn window(app: &AppHandle, want: Option<&str>) -> Option<tauri::WebviewWindow> {
        let windows = app.webview_windows();
        if let Some(w) = want.and_then(|l| windows.get(l)) {
            return Some(w.clone());
        }
        windows
            .values()
            .find(|w| w.is_focused().unwrap_or(false))
            .or_else(|| windows.get("main"))
            .or_else(|| windows.values().min_by_key(|w| w.label().to_string()))
            .cloned()
    }

    fn dispatch(app: &AppHandle, pending: &Pending, v: Value) -> Value {
        let Some(action) = v.get("action").and_then(Value::as_str).map(str::to_string) else {
            return json!({"ok": false, "error": "missing action"});
        };
        let args = v.get("args").cloned().unwrap_or(json!({}));
        let timeout = v.get("timeoutMs").and_then(Value::as_u64).unwrap_or(60_000).clamp(1_000, 30 * 60_000);
        if action == "windows" {
            let list: Vec<Value> = app
                .webview_windows()
                .values()
                .map(|w| json!({"label": w.label(), "title": w.title().unwrap_or_default(), "focused": w.is_focused().unwrap_or(false)}))
                .collect();
            return json!({"ok": true, "windows": list});
        }
        let Some(w) = window(app, args.get("window").and_then(Value::as_str)) else {
            return json!({"ok": false, "error": "TifMrcView Pro has no open window"});
        };
        let id = pending.next.fetch_add(1, Ordering::Relaxed) + 1;
        let (tx, rx) = mpsc::channel();
        pending.waiting.lock().unwrap().insert(id, tx);
        if let Err(e) = app.emit_to(w.label(), "agent-call", json!({"id": id, "action": action, "args": args, "timeoutMs": timeout})) {
            pending.waiting.lock().unwrap().remove(&id);
            return json!({"ok": false, "error": format!("could not hand it to the window: {e}")});
        }
        let reply = rx.recv_timeout(Duration::from_millis(timeout));
        pending.waiting.lock().unwrap().remove(&id);
        match reply {
            Ok(mut r) => {
                save_pictures(&mut r);
                r
            }
            Err(_) => json!({"ok": false, "error": format!("{action} did not finish within {} s (if the window is still working, use wait)", timeout / 1000), "timeout": true}),
        }
    }

    /// A picture comes back from the page as a data URL; the agent gets a PNG file instead.
    fn save_pictures(v: &mut Value) {
        match v {
            Value::Object(o) => {
                for (k, x) in o.iter_mut() {
                    if let Some(png) = x.as_str().and_then(|s| s.strip_prefix("data:image/png;base64,")) {
                        if let Ok(bytes) = b64_decode(png) {
                            let dir = std::env::temp_dir().join("tifmrcview-agent");
                            let _ = std::fs::create_dir_all(&dir);
                            let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis();
                            let p = dir.join(format!("{k}-{stamp}.png"));
                            if std::fs::write(&p, bytes).is_ok() {
                                *x = json!(p.to_string_lossy());
                            }
                        }
                    } else {
                        save_pictures(x);
                    }
                }
            }
            Value::Array(a) => a.iter_mut().for_each(save_pictures),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_round_trip() {
        for n in 0..10 {
            let data: Vec<u8> = (0..n as u8).map(|i| i.wrapping_mul(37)).collect();
            assert_eq!(b64_decode(&b64_encode(&data)).unwrap(), data);
        }
        assert_eq!(b64_encode(b"Man"), "TWFu");
        assert_eq!(b64_encode(b"Ma"), "TWE=");
    }

    #[test]
    fn app_arguments_read_json_or_text() {
        assert_eq!(parse_value("12"), json!(12));
        assert_eq!(parse_value("[[1,2]]"), json!([[1, 2]]));
        assert_eq!(parse_value("/data/ts01.mrc"), json!("/data/ts01.mrc"));
        assert_eq!(parse_value("find candidates"), json!("find candidates"));
        let f = std::env::temp_dir().join(format!("tmv-marks-{}.json", std::process::id()));
        std::fs::write(&f, r#"{"layers":[]}"#).unwrap();
        assert_eq!(parse_value(&format!("@{}", f.display())), json!({"layers": []}));
        let _ = std::fs::remove_file(f);
    }

    #[test]
    fn mcp_run_builds_the_command_line() {
        let (cmd, argv) = run_args(&json!({"command": "tomo", "input": "/d/ts.mrc", "options": {"for": "sta", "pixel": 1.35, "fresh": true, "only": false}})).unwrap();
        assert_eq!(cmd, "tomo");
        assert_eq!(argv, ["tomo", "/d/ts.mrc", "--for", "sta", "--fresh", "--pixel", "1.35"]);
        let (cmd2, argv2) = run_args(&json!({"command": "sta", "input": "/d/t1.mrc", "options": {"seeds": 4, "resume": true, "out": "/d/out"}})).unwrap();
        assert_eq!(cmd2, "sta");
        assert_eq!(argv2, ["sta", "/d/t1.mrc", "--out", "/d/out", "--resume", "--seeds", "4"]);
        let sta_params = crate::params::json_for(Some("sta"), false);
        assert!(sta_params["params"].as_array().unwrap().iter().any(|p| p["name"] == "resume"));
        assert!(sta_params["params"].as_array().unwrap().iter().any(|p| p["name"] == "seeds"));
        assert!(run_args(&json!({"command": "rm"})).is_err());
        assert!(run_args(&json!({"command": "tomo", "options": {"a b": 1}})).is_err());
    }

    #[cfg(feature = "desktop")]
    #[test]
    fn only_local_requests_with_the_token_are_served() {
        use std::collections::HashMap;
        let h = |pairs: &[(&str, &str)]| pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect::<HashMap<_, _>>();
        let ok = h(&[("host", "127.0.0.1:4000"), ("authorization", "Bearer abc")]);
        assert!(server::refuse(&ok, 4000, "abc").is_none());
        assert!(server::refuse(&h(&[("host", "localhost:4000"), ("authorization", "Bearer abc")]), 4000, "abc").is_none());
        assert_eq!(server::refuse(&h(&[("host", "127.0.0.1:4000"), ("authorization", "Bearer abd")]), 4000, "abc").unwrap().0, 401);
        assert_eq!(server::refuse(&h(&[("host", "evil.example:4000"), ("authorization", "Bearer abc")]), 4000, "abc").unwrap().0, 403);
        assert_eq!(server::refuse(&h(&[("host", "127.0.0.1:4000"), ("authorization", "Bearer abc"), ("origin", "https://x")]), 4000, "abc").unwrap().0, 403);
        assert_eq!(server::refuse(&h(&[("host", "127.0.0.1:4000"), ("authorization", "Bearer abc"), ("sec-fetch-mode", "cors")]), 4000, "abc").unwrap().0, 403);
    }
}
