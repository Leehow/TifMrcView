//! Model Context Protocol (MCP) 3-Tier Agent-First JSON-RPC 2.0 stdio server (`tmv mcp`).
//!
//! Architecture:
//! - `wire.rs`: Bounded NDJSON / `Content-Length` reader, dedicated writer thread, concurrent
//!   request handling (<10 ms `ping`/`tmv_job(status/cancel)` while jobs run), protocol-version-strict
//!   March batch arrays & June `structuredContent`, bidirectional client response correlation (`roots/list`).
//! - `session.rs`: Protocol negotiation (default latest `2025-06-18`), startup `WritePolicy`
//!   (narrowed only by `roots/list`), active request cancel tokens, `JobStore`.
//! - `router.rs`: Strict closed-schema validation, fast pure-CPU inline execution (ZERO GPU init
//!   in MCP server!), detached `tmv job-worker` subprocesses with phase-exact cancellation,
//!   pure-Rust `tmv_view` inline PNG `image` blocks, and `diagnose()` escalation hints.
//! - `resources.rs`: `tmv://docs/*`, `tmv://jobs/{id}`, `tmv://artifacts/*`, plus `prompts/list`.
//! - `legacy.rs`: Frozen 19 historical tool schemas for `--profile legacy`.

pub mod legacy;
pub mod resources;
pub mod router;
pub mod session;
pub mod wire;

use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use anyhow::{bail, Result};

use crate::artifacts::WritePolicy;
use crate::contract::Profile;
use crate::jobs::{DEFAULT_WAIT_S, MAX_WAIT_S};

/// Startup options for `tmv mcp [--profile ...] [--root ...] [--workspace ...]`.
#[derive(Clone, Debug)]
pub struct McpOptions {
    pub profile: Profile,
    pub roots: Vec<PathBuf>,
    pub workspace: Option<PathBuf>,
    pub default_wait_s: u64,
    pub max_wait_s: u64,
    /// When true (unit tests without spawning external `tmv` binary), executes heavy
    /// CLI/op tools inline on a worker thread instead of spawning `tmv job-worker`.
    pub in_process_workers: bool,
}

impl Default for McpOptions {
    fn default() -> Self {
        let env_profile = std::env::var("TMV_MCP_PROFILE")
            .ok()
            .and_then(|s| Profile::parse(&s).ok())
            .unwrap_or(Profile::Standard);
        let env_roots = std::env::var("TMV_MCP_ROOT")
            .ok()
            .map(|s| {
                s.split(':')
                    .filter(|x| !x.trim().is_empty())
                    .map(PathBuf::from)
                    .collect()
            })
            .unwrap_or_default();
        let env_ws = std::env::var("TMV_MCP_WORKSPACE")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);
        Self {
            profile: env_profile,
            roots: env_roots,
            workspace: env_ws,
            default_wait_s: DEFAULT_WAIT_S,
            max_wait_s: MAX_WAIT_S,
            in_process_workers: false,
        }
    }
}

impl McpOptions {
    pub fn parse_cli_args(args: &[String]) -> Result<Self> {
        let mut opts = Self::default();
        let mut it = args.iter();
        while let Some(a) = it.next() {
            match a.as_str() {
                "--profile" => {
                    let val = it.next().ok_or_else(|| anyhow::anyhow!("--profile requires a value"))?;
                    opts.profile = Profile::parse(val)?;
                }
                s if s.starts_with("--profile=") => {
                    opts.profile = Profile::parse(&s["--profile=".len()..])?;
                }
                "--root" => {
                    let val = it.next().ok_or_else(|| anyhow::anyhow!("--root requires a directory path"))?;
                    opts.roots.push(PathBuf::from(val));
                }
                s if s.starts_with("--root=") => {
                    opts.roots.push(PathBuf::from(&s["--root=".len()..]));
                }
                "--workspace" => {
                    let val = it.next().ok_or_else(|| anyhow::anyhow!("--workspace requires a directory path"))?;
                    opts.workspace = Some(PathBuf::from(val));
                }
                s if s.starts_with("--workspace=") => {
                    opts.workspace = Some(PathBuf::from(&s["--workspace=".len()..]));
                }
                "--default-wait-s" => {
                    let val = it.next().ok_or_else(|| anyhow::anyhow!("--default-wait-s requires seconds"))?;
                    opts.default_wait_s = val.parse::<u64>()?.min(MAX_WAIT_S);
                }
                s if s.starts_with("--default-wait-s=") => {
                    opts.default_wait_s = s["--default-wait-s=".len()..].parse::<u64>()?.min(MAX_WAIT_S);
                }
                "--max-wait-s" => {
                    let val = it.next().ok_or_else(|| anyhow::anyhow!("--max-wait-s requires seconds"))?;
                    opts.max_wait_s = val.parse::<u64>()?.min(MAX_WAIT_S);
                }
                s if s.starts_with("--max-wait-s=") => {
                    opts.max_wait_s = s["--max-wait-s=".len()..].parse::<u64>()?.min(MAX_WAIT_S);
                }
                "-h" | "--help" => {
                    eprintln!("Usage: tmv mcp [--profile standard|l1|l2|legacy|l3-native] [--root <dir>]... [--workspace <dir>] [--default-wait-s <0..45>]");
                    std::process::exit(0);
                }
                other => bail!("unknown `tmv mcp` option `{other}`"),
            }
        }
        Ok(opts)
    }

    pub fn build_policy(&self) -> Result<WritePolicy> {
        WritePolicy::from_startup(self.roots.clone(), self.workspace.clone())
    }
}

/// Runs the MCP JSON-RPC 2.0 server over process stdin/stdout using default options.
pub fn serve_stdio() -> i32 {
    serve_stdio_with(McpOptions::default())
}

/// Runs the MCP JSON-RPC 2.0 server over process stdin/stdout with explicit `McpOptions`.
pub fn serve_stdio_with(opts: McpOptions) -> i32 {
    let stdin = io::stdin();
    let mut reader = io::BufReader::new(stdin.lock());
    let mut writer = io::BufWriter::new(io::stdout());
    if let Err(e) = serve_io_with(&mut reader, &mut writer, opts) {
        eprintln!("tmv mcp: fatal I/O error: {e:#}");
        return 1;
    }
    0
}

/// Core JSON-RPC loop abstracted over `BufRead`/`Write` (defaults to `Legacy` in-process for old tests;
/// use `serve_io_with` for explicit profiles).
pub fn serve_io<R: BufRead, W: Write + Send>(reader: &mut R, writer: &mut W) -> Result<()> {
    let mut opts = McpOptions::default();
    opts.profile = Profile::Legacy;
    opts.in_process_workers = true;
    serve_io_with(reader, writer, opts)
}

/// Core concurrent duplex JSON-RPC loop with explicit `McpOptions`.
pub fn serve_io_with<R: BufRead, W: Write + Send>(
    reader: &mut R,
    writer: &mut W,
    opts: McpOptions,
) -> Result<()> {
    wire::run_wire_loop(reader, writer, opts)
}

#[cfg(test)]
mod tests;
