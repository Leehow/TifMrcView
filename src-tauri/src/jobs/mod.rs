//! Isolated background job supervisor & detached CLI/DAG worker runtime.
//!
//! Guarantees:
//! - Heavy / GPU commands NEVER run inside the MCP stdio server process.
//! - Each job runs in a detached child process (`tmv job-worker <job_dir>`) in its
//!   own Unix process group (`setsid`), with private stdout/stderr logs and isolated
//!   module `CANCEL` statics and GPU `HELD_HERE` tracking.
//! - Live-only idempotency deduplication: only active (`queued`/`running`) jobs match
//!   an `idempotency_key`; terminal (`failed`/`cancelled`/`completed`) jobs never poison
//!   subsequent retries.
//! - PID-reuse-safe cancellation: signals `-pgid` ONLY while `worker.lock` proves the
//!   worker is still alive.
//! - Phase-exact MCP cancellation semantics:
//!   - `SubmitPreHandle` / `Sync`: kill worker immediately (no orphaned GPU jobs).
//!   - `WaitPostHandle` (`tmv_job(wait)`): detach only; background job keeps running.

use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::artifacts::{atomic_write_bytes, atomic_write_json, WritePolicy};

pub const DEFAULT_WAIT_S: u64 = 20;
pub const MAX_WAIT_S: u64 = 45;
pub const DEFAULT_HARD_TIMEOUT_S: u64 = 6 * 3600;

/// Global CLI-level cancel flag wired into commands that previously used local `AtomicBool::new(false)`.
pub static CLI_CANCEL: AtomicBool = AtomicBool::new(false);

/// Raises ALL 15 module-level cancellation flags across TifMrcView Pro.
pub fn cancel_all_modules() {
    CLI_CANCEL.store(true, Ordering::SeqCst);
    crate::classify::CANCEL.store(true, Ordering::SeqCst);
    crate::unet::CANCEL.store(true, Ordering::SeqCst);
    crate::align::CANCEL.store(true, Ordering::SeqCst);
    crate::autoseg::CANCEL.store(true, Ordering::SeqCst);
    crate::motion::cancel();
    crate::ctf::CANCEL.store(true, Ordering::SeqCst);
    crate::spa::CANCEL.store(true, Ordering::SeqCst);
    crate::denoise_learn::CANCEL.store(true, Ordering::SeqCst);
    crate::tomo::CANCEL.store(true, Ordering::SeqCst);
    crate::denoise::CANCEL.store(true, Ordering::SeqCst);
    crate::wedge::CANCEL.store(true, Ordering::SeqCst);
    crate::denoise_icosym::cancel();
    crate::membrane::CANCEL.store(true, Ordering::SeqCst);
    crate::sta::CANCEL.store(true, Ordering::SeqCst);
}

/// Clears all module-level cancellation flags at the start of a fresh run.
pub fn clear_all_cancel() {
    CLI_CANCEL.store(false, Ordering::SeqCst);
    crate::classify::CANCEL.store(false, Ordering::SeqCst);
    crate::unet::CANCEL.store(false, Ordering::SeqCst);
    crate::align::CANCEL.store(false, Ordering::SeqCst);
    crate::autoseg::CANCEL.store(false, Ordering::SeqCst);
    crate::motion::CANCEL.store(false, Ordering::SeqCst);
    crate::ctf::CANCEL.store(false, Ordering::SeqCst);
    crate::spa::CANCEL.store(false, Ordering::SeqCst);
    crate::denoise_learn::CANCEL.store(false, Ordering::SeqCst);
    crate::tomo::CANCEL.store(false, Ordering::SeqCst);
    crate::denoise::CANCEL.store(false, Ordering::SeqCst);
    crate::wedge::CANCEL.store(false, Ordering::SeqCst);
    crate::denoise_icosym::clear_cancel();
    crate::membrane::CANCEL.store(false, Ordering::SeqCst);
    crate::sta::CANCEL.store(false, Ordering::SeqCst);
}

/// Spawns a daemon thread inside a worker process that watches `cancel_file` and
/// flips every module `CANCEL` static as soon as cancellation is requested.
pub fn spawn_cancel_watcher(cancel_file: PathBuf, hard_timeout: Option<Duration>) {
    let started = Instant::now();
    let _ = std::thread::Builder::new()
        .name("tmv-cancel-watch".into())
        .spawn(move || loop {
            if cancel_file.exists() {
                cancel_all_modules();
                break;
            }
            if let Some(limit) = hard_timeout {
                if started.elapsed() >= limit {
                    let _ = fs::write(&cancel_file, b"timeout\n");
                    cancel_all_modules();
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(150));
        });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
    NeedsChoice,
}

impl JobState {
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Failed | Self::Cancelled | Self::NeedsChoice
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CancelPhase {
    /// Before `job_id` has been returned to the model (submit auto-wait window): kill worker.
    SubmitPreHandle,
    /// After `job_id` has been returned (`tmv_job(wait)`): detach only, worker continues.
    WaitPostHandle,
    /// Explicit `mode="sync"` call: kill worker.
    Sync,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JobRequest {
    pub job_id: String,
    pub tool: String,
    /// `"cli"` | `"op"` | `"pipeline"`
    pub kind: String,
    /// For `kind == "cli"`: canonical subcommand name (e.g. `"denoise"`, `"tomo"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cli_command: Option<String>,
    /// For `kind == "cli"`: argument vector.
    #[serde(default)]
    pub cli_args: Vec<String>,
    /// For `kind == "op"` or `"pipeline"`: JSON payload.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub payload: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub idempotency_key: Option<String>,
    #[serde(default)]
    pub allowed_roots: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workspace: Option<String>,
    #[serde(default = "default_timeout_s")]
    pub hard_timeout_s: u64,
    pub created_utc_s: u64,
}

fn default_timeout_s() -> u64 {
    DEFAULT_HARD_TIMEOUT_S
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JobRecord {
    pub job_id: String,
    pub tool: String,
    pub kind: String,
    pub state: JobState,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pgid: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub idempotency_key: Option<String>,
    pub created_utc_s: u64,
    pub updated_utc_s: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default)]
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JobEvent {
    pub seq: u64,
    pub ts_utc_s: u64,
    pub stage: String,
    pub done: usize,
    pub total: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JobStatusView {
    pub record: JobRecord,
    pub events: Vec<JobEvent>,
    pub last_seq: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
}

#[derive(Clone, Debug)]
pub struct SubmitOutcome {
    pub job_id: String,
    pub reused: bool,
    pub job_dir: PathBuf,
}

#[derive(Clone, Debug)]
pub enum WaitOutcome {
    Finished(JobStatusView),
    Running(JobStatusView),
    CancelledKilled(JobStatusView),
    Detached(JobStatusView),
}

fn now_s() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

static JOB_COUNTER: AtomicU64 = AtomicU64::new(1);

fn new_job_id() -> String {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let pid = std::process::id();
    let seq = JOB_COUNTER.fetch_add(1, Ordering::Relaxed);
    let raw = format!("{ts}-{pid}-{seq}");
    let digest = crate::artifacts::sha256_bytes(raw.as_bytes());
    format!("j_{}", &digest[..16])
}

#[derive(Clone, Debug)]
pub struct JobStore {
    root: PathBuf,
}

impl JobStore {
    pub fn new(state_dir: PathBuf) -> Result<Self> {
        let root = state_dir.join("jobs");
        fs::create_dir_all(&root)
            .with_context(|| format!("failed to create job store `{}`", root.display()))?;
        Ok(Self { root })
    }

    pub fn jobs_root(&self) -> &Path {
        &self.root
    }

    pub fn job_dir(&self, job_id: &str) -> Result<PathBuf> {
        if job_id.is_empty()
            || job_id.len() > 64
            || !job_id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            bail!("E_JOB_NOT_FOUND: invalid job_id `{job_id}`");
        }
        Ok(self.root.join(job_id))
    }

    /// Checks whether the worker's exclusive `worker.lock` is currently held by a live process.
    pub fn is_worker_lock_held(dir: &Path) -> bool {
        let lp = dir.join("worker.lock");
        if !lp.exists() {
            return false;
        }
        let Ok(f) = OpenOptions::new().read(true).write(true).open(&lp) else {
            return false;
        };
        matches!(f.try_lock(), Err(std::fs::TryLockError::WouldBlock))
    }

    /// Submits a job to an isolated detached worker subprocess (or reuses an ACTIVE live job
    /// matching `idempotency_key`). Terminal jobs never poison future idempotency keys.
    pub fn submit(
        &self,
        tool: &str,
        kind: &str,
        cli_command: Option<String>,
        cli_args: Vec<String>,
        payload: Option<Value>,
        idempotency_key: Option<String>,
        policy: &WritePolicy,
    ) -> Result<SubmitOutcome> {
        // 1. Live-only idempotency lookup under store lock.
        if let Some(ref key) = idempotency_key {
            if let Some(existing_id) = self.find_live_idempotent(key, tool, kind, &cli_command, &cli_args, &payload)? {
                let dir = self.job_dir(&existing_id)?;
                return Ok(SubmitOutcome {
                    job_id: existing_id,
                    reused: true,
                    job_dir: dir,
                });
            }
        }

        // 2. Allocate fresh job directory & atomically persist request + queued state.
        let job_id = new_job_id();
        let dir = self.job_dir(&job_id)?;
        fs::create_dir_all(&dir)?;

        let ts = now_s();
        let req = JobRequest {
            job_id: job_id.clone(),
            tool: tool.to_string(),
            kind: kind.to_string(),
            cli_command,
            cli_args,
            payload,
            idempotency_key: idempotency_key.clone(),
            allowed_roots: policy
                .effective_roots()
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect(),
            workspace: policy.workspace.as_ref().map(|p| p.to_string_lossy().into_owned()),
            hard_timeout_s: DEFAULT_HARD_TIMEOUT_S,
            created_utc_s: ts,
        };
        let rec = JobRecord {
            job_id: job_id.clone(),
            tool: tool.to_string(),
            kind: kind.to_string(),
            state: JobState::Queued,
            pid: None,
            pgid: None,
            idempotency_key: idempotency_key.clone(),
            created_utc_s: ts,
            updated_utc_s: ts,
            seconds: None,
            error: None,
            warnings: Vec::new(),
        };
        atomic_write_json(&dir.join("request.json"), &req, true)?;
        atomic_write_json(&dir.join("state.json"), &rec, true)?;
        if let Some(ref key) = idempotency_key {
            let _ = self.record_idempotency(key, &job_id);
        }

        // 3. Spawn isolated detached child worker.
        self.spawn_worker(&dir)?;
        Ok(SubmitOutcome {
            job_id,
            reused: false,
            job_dir: dir,
        })
    }

    fn spawn_worker(&self, dir: &Path) -> Result<()> {
        let exe = resolve_worker_exe()?;
        let stdout_f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("stdout.log"))?;
        let stderr_f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("stderr.log"))?;
        let mut cmd = Command::new(&exe);
        cmd.arg("job-worker")
            .arg(dir)
            .stdin(Stdio::null())
            .stdout(Stdio::from(stdout_f))
            .stderr(Stdio::from(stderr_f));

        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            unsafe {
                cmd.pre_exec(|| {
                    if libc::setsid() < 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
        }

        if let Err(e) = cmd.spawn() {
            let mut rec: JobRecord = read_json(&dir.join("state.json"))?;
            rec.state = JobState::Failed;
            rec.updated_utc_s = now_s();
            rec.error = Some(format!("failed to spawn worker `{}`: {e}", exe.display()));
            let _ = atomic_write_json(&dir.join("state.json"), &rec, true);
            bail!("failed to spawn job worker: {e}");
        }
        Ok(())
    }

    fn idempotency_path(&self) -> PathBuf {
        self.root.join("idempotency.json")
    }

    fn find_live_idempotent(
        &self,
        key: &str,
        tool: &str,
        kind: &str,
        cli_command: &Option<String>,
        cli_args: &[String],
        payload: &Option<Value>,
    ) -> Result<Option<String>> {
        let map: serde_json::Map<String, Value> = fs::read(&self.idempotency_path())
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        let Some(existing_id) = map.get(key).and_then(Value::as_str) else {
            return Ok(None);
        };
        let Ok(dir) = self.job_dir(existing_id) else {
            return Ok(None);
        };
        let Ok(status) = self.status(existing_id, 0) else {
            return Ok(None);
        };
        // CRITICAL: terminal jobs NEVER poison idempotency keys!
        if status.record.state.is_terminal() {
            return Ok(None);
        }
        // Verify parameters match to prevent silent rebinding.
        if let Ok(prev_req) = read_json::<JobRequest>(&dir.join("request.json")) {
            if prev_req.tool != tool
                || prev_req.kind != kind
                || prev_req.cli_command != *cli_command
                || prev_req.cli_args != cli_args
                || prev_req.payload != *payload
            {
                bail!(
                    "E_INVALID_ARGS: idempotency_key `{key}` is already active for a different request (`{existing_id}`)"
                );
            }
        }
        Ok(Some(existing_id.to_string()))
    }

    fn record_idempotency(&self, key: &str, job_id: &str) -> Result<()> {
        let path = self.idempotency_path();
        let mut map: serde_json::Map<String, Value> = fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        map.insert(key.to_string(), json!(job_id));
        atomic_write_json(&path, &Value::Object(map), false)
    }

    /// Reads current job status, reconciling dead workers via `worker.lock`, plus events > `after_seq`.
    pub fn status(&self, job_id: &str, after_seq: u64) -> Result<JobStatusView> {
        let dir = self.job_dir(job_id)?;
        let state_p = dir.join("state.json");
        if !state_p.is_file() {
            bail!("E_JOB_NOT_FOUND: unknown job `{job_id}`");
        }
        let mut rec: JobRecord = read_json(&state_p)?;
        // Reconcile unexpectedly exited workers using worker.lock (accurate across macOS/Linux/Windows).
        if !rec.state.is_terminal() {
            let lock_held = Self::is_worker_lock_held(&dir);
            let age_s = now_s().saturating_sub(rec.created_utc_s);
            let orphaned_running = rec.state == JobState::Running && !lock_held;
            let orphaned_queued = rec.state == JobState::Queued && rec.pid.is_some() && !lock_held && age_s > 5;
            if orphaned_running || orphaned_queued {
                // Re-read state.json once in case the worker just finished atomically before unlocking!
                if let Ok(fresh) = read_json::<JobRecord>(&state_p) {
                    rec = fresh;
                }
                if !rec.state.is_terminal() && !Self::is_worker_lock_held(&dir) {
                    let tail = read_tail(&dir.join("stderr.log"), 12);
                    rec.state = if dir.join("cancel").exists() {
                        JobState::Cancelled
                    } else {
                        JobState::Failed
                    };
                    rec.updated_utc_s = now_s();
                    if rec.error.is_none() {
                        rec.error = Some(if tail.is_empty() {
                            "worker exited unexpectedly".into()
                        } else {
                            format!("worker exited unexpectedly: {tail}")
                        });
                    }
                    let _ = atomic_write_json(&state_p, &rec, true);
                }
            }
        }
        let (events, last_seq) = read_events_after(&dir.join("events.jsonl"), after_seq, 64);
        let result = if rec.state.is_terminal() {
            read_json::<Value>(&dir.join("result.json")).ok()
        } else {
            None
        };
        Ok(JobStatusView {
            record: rec,
            events,
            last_seq,
            result,
        })
    }

    /// Waits up to `wait_s` (clamped to `MAX_WAIT_S`) for a job to finish or emit events,
    /// obeying phase-exact MCP cancellation ownership.
    pub fn wait(
        &self,
        job_id: &str,
        mut after_seq: u64,
        wait_s: u64,
        phase: CancelPhase,
        cancel_flag: &Arc<AtomicBool>,
        mut on_event: impl FnMut(&JobEvent),
    ) -> Result<WaitOutcome> {
        let budget = Duration::from_secs(wait_s.min(MAX_WAIT_S));
        let started = Instant::now();
        loop {
            if cancel_flag.load(Ordering::SeqCst) {
                return match phase {
                    CancelPhase::SubmitPreHandle | CancelPhase::Sync => {
                        let st = self.cancel(job_id)?;
                        Ok(WaitOutcome::CancelledKilled(st))
                    }
                    CancelPhase::WaitPostHandle => {
                        let st = self.status(job_id, after_seq)?;
                        Ok(WaitOutcome::Detached(st))
                    }
                };
            }
            let st = self.status(job_id, after_seq)?;
            for ev in &st.events {
                if ev.seq > after_seq {
                    after_seq = ev.seq;
                    on_event(ev);
                }
            }
            if st.record.state.is_terminal() {
                return Ok(WaitOutcome::Finished(st));
            }
            if started.elapsed() >= budget {
                return Ok(WaitOutcome::Running(st));
            }
            std::thread::sleep(Duration::from_millis(80));
        }
    }

    /// Authoritatively cancels a job: writes `cancel` sentinel, checks `worker.lock` to avoid
    /// PID-reuse kills, signals process group (`-pgid`), and updates `state.json`.
    pub fn cancel(&self, job_id: &str) -> Result<JobStatusView> {
        let dir = self.job_dir(job_id)?;
        let state_p = dir.join("state.json");
        if !state_p.is_file() {
            bail!("E_JOB_NOT_FOUND: unknown job `{job_id}`");
        }
        atomic_write_bytes(&dir.join("cancel"), b"cancelled\n")?;
        let mut rec: JobRecord = read_json(&state_p)?;
        if !rec.state.is_terminal() {
            #[cfg(unix)]
            if Self::is_worker_lock_held(&dir) {
                if let Some(pgid) = rec.pgid.or(rec.pid) {
                    unsafe {
                        // Signal entire worker process group (safe because worker.lock proves liveness).
                        let _ = libc::kill(-(pgid as libc::pid_t), libc::SIGTERM);
                    }
                    let deadline = Instant::now() + Duration::from_millis(800);
                    while Instant::now() < deadline && Self::is_worker_lock_held(&dir) {
                        std::thread::sleep(Duration::from_millis(40));
                    }
                    if Self::is_worker_lock_held(&dir) {
                        unsafe {
                            let _ = libc::kill(-(pgid as libc::pid_t), libc::SIGKILL);
                        }
                        let kill_deadline = Instant::now() + Duration::from_millis(400);
                        while Instant::now() < kill_deadline && Self::is_worker_lock_held(&dir) {
                            std::thread::sleep(Duration::from_millis(30));
                        }
                    }
                }
            }
            rec.state = JobState::Cancelled;
            rec.updated_utc_s = now_s();
            rec.error.get_or_insert_with(|| "E_CANCELLED: cancelled by user/client".into());
            let _ = atomic_write_json(&state_p, &rec, true);
        }
        self.status(job_id, 0)
    }

    pub fn list(&self, limit: usize) -> Result<Vec<JobRecord>> {
        let mut out = Vec::new();
        if !self.root.is_dir() {
            return Ok(out);
        }
        for entry in fs::read_dir(&self.root)? {
            let p = entry?.path();
            if !p.is_dir() {
                continue;
            }
            if let Some(id) = p.file_name().and_then(|s| s.to_str()) {
                if let Ok(st) = self.status(id, u64::MAX) {
                    out.push(st.record);
                }
            }
        }
        out.sort_by(|a, b| b.updated_utc_s.cmp(&a.updated_utc_s));
        out.truncate(limit.clamp(1, 100));
        Ok(out)
    }

    pub fn log(&self, job_id: &str, tail_lines: usize) -> Result<Value> {
        let dir = self.job_dir(job_id)?;
        if !dir.is_dir() {
            bail!("E_JOB_NOT_FOUND: unknown job `{job_id}`");
        }
        let n = tail_lines.clamp(1, 200);
        Ok(json!({
            "jobId": job_id,
            "stderrTail": read_tail(&dir.join("stderr.log"), n),
            "stdoutTail": read_tail(&dir.join("stdout.log"), n),
        }))
    }
}

/// Resolves the `tmv` binary for spawning isolated `job-worker` subprocesses.
/// In unit tests (`cargo test`), falls back cleanly to sibling `target/*/tmv` or env `TMV_WORKER_BIN`.
fn resolve_worker_exe() -> Result<PathBuf> {
    if let Ok(p) = std::env::var("TMV_WORKER_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Ok(pb);
        }
    }
    let cur = std::env::current_exe().context("cannot determine current executable")?;
    let name = cur.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if name == "tmv" || name == "tmv.exe" {
        return Ok(cur);
    }
    // When running under `cargo test`, locate the built `tmv` binary in target/{fast,release,debug}.
    if let Some(manifest) = option_env!("CARGO_MANIFEST_DIR") {
        let root = Path::new(manifest).join("target");
        for prof in ["fast", "release", "debug"] {
            let cand = root.join(prof).join(if cfg!(windows) { "tmv.exe" } else { "tmv" });
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    Ok(cur)
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let data = fs::read(path).with_context(|| format!("failed to read `{}`", path.display()))?;
    serde_json::from_slice(&data).with_context(|| format!("invalid JSON in `{}`", path.display()))
}

fn read_events_after(path: &Path, after_seq: u64, limit: usize) -> (Vec<JobEvent>, u64) {
    let Ok(f) = fs::File::open(path) else {
        return (Vec::new(), after_seq);
    };
    let mut out = Vec::new();
    let mut last = after_seq;
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        if let Ok(ev) = serde_json::from_str::<JobEvent>(&line) {
            if ev.seq > last {
                last = ev.seq;
            }
            if ev.seq > after_seq && out.len() < limit {
                out.push(ev);
            }
        }
    }
    (out, last)
}

fn read_tail(path: &Path, lines: usize) -> String {
    let Ok(text) = fs::read_to_string(path) else {
        return String::new();
    };
    let all: Vec<&str> = text.lines().collect();
    let start = all.len().saturating_sub(lines);
    all[start..].join("\n")
}

/// Entrypoint executed inside `tmv job-worker <job_dir>`.
pub fn run_job_worker(job_dir: &Path) -> i32 {
    clear_all_cancel();
    if let Err(e) = run_job_worker_inner(job_dir) {
        eprintln!("tmv job-worker fatal: {e:#}");
        return 1;
    }
    0
}

fn run_job_worker_inner(dir: &Path) -> Result<()> {
    let lock_file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join("worker.lock"))?;
    match lock_file.try_lock() {
        Ok(()) => {}
        Err(std::fs::TryLockError::WouldBlock) => return Ok(()),
        Err(e) => bail!("failed to lock worker.lock: {e}"),
    }

    let req: JobRequest = read_json(&dir.join("request.json"))?;
    let state_p = dir.join("state.json");
    let mut rec: JobRecord = read_json(&state_p)?;
    if rec.state.is_terminal() {
        return Ok(());
    }

    let pid = std::process::id();
    #[cfg(unix)]
    let pgid = Some(unsafe { libc::getpgrp() } as u32);
    #[cfg(not(unix))]
    let pgid = Some(pid);

    let cancel_file = dir.join("cancel");
    std::env::set_var("TMV_CANCEL_FILE", &cancel_file);
    std::env::set_var("TMV_JOB_ID", &req.job_id);
    if !req.allowed_roots.is_empty() {
        std::env::set_var("TMV_MCP_ALLOWED_ROOTS", req.allowed_roots.join("\n"));
    }
    if cancel_file.exists() {
        rec.state = JobState::Cancelled;
        rec.pid = Some(pid);
        rec.pgid = pgid;
        rec.updated_utc_s = now_s();
        atomic_write_json(&state_p, &rec, true)?;
        return Ok(());
    }

    rec.state = JobState::Running;
    rec.pid = Some(pid);
    rec.pgid = pgid;
    rec.updated_utc_s = now_s();
    atomic_write_json(&state_p, &rec, true)?;

    spawn_cancel_watcher(
        cancel_file.clone(),
        Some(Duration::from_secs(req.hard_timeout_s.max(30))),
    );

    let events_file = Arc::new(Mutex::new(
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("events.jsonl"))?,
    ));
    let seq = Arc::new(AtomicU64::new(0));
    let emit = {
        let ef = events_file.clone();
        let sq = seq.clone();
        move |stage: &str, done: usize, total: usize| {
            let n = sq.fetch_add(1, Ordering::SeqCst) + 1;
            let ev = JobEvent {
                seq: n,
                ts_utc_s: now_s(),
                stage: stage.to_string(),
                done,
                total,
                message: None,
            };
            if let Ok(mut f) = ef.lock() {
                if let Ok(line) = serde_json::to_string(&ev) {
                    let _ = writeln!(f, "{line}");
                    let _ = f.flush();
                }
            }
        }
    };

    emit("starting", 0, 1);
    let t0 = Instant::now();

    let policy = WritePolicy::from_startup(
        req.allowed_roots.iter().map(PathBuf::from).collect(),
        req.workspace.as_ref().map(PathBuf::from),
    )?;

    let exec_res: Result<Value> = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        match req.kind.as_str() {
            "cli" => {
                let cmd = req
                    .cli_command
                    .as_deref()
                    .ok_or_else(|| anyhow!("missing cli_command"))?;
                emit(&format!("running {cmd}"), 0, 1);
                crate::cli::exec_for_mcp(cmd, &req.cli_args)
            }
            "op" => {
                let _sandbox = crate::artifacts::apply_worker_sandbox_limits(req.hard_timeout_s, 16u64 << 30, 1024);
                let payload = req
                    .payload
                    .as_ref()
                    .ok_or_else(|| anyhow!("missing op payload"))?;
                crate::pipeline_dag::exec_single_op_json(payload, &policy, &emit)
            }
            "pipeline" => {
                let _sandbox = crate::artifacts::apply_worker_sandbox_limits(req.hard_timeout_s, 16u64 << 30, 1024);
                let payload = req
                    .payload
                    .as_ref()
                    .ok_or_else(|| anyhow!("missing pipeline payload"))?;
                crate::pipeline_dag::exec_pipeline_json(payload, &policy, &emit)
            }
            other => bail!("unknown job kind `{other}`"),
        }
    }))
    .unwrap_or_else(|_| Err(anyhow!("E_INTERNAL: worker panicked")));

    let elapsed = (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    rec.seconds = Some(elapsed);
    rec.updated_utc_s = now_s();

    match exec_res {
        Ok(val) => {
            emit("done", 1, 1);
            atomic_write_json(&dir.join("result.json"), &val, false)?;
            rec.state = if cancel_file.exists() || CLI_CANCEL.load(Ordering::SeqCst) {
                JobState::Cancelled
            } else if val.get("needsChoice").and_then(Value::as_bool) == Some(true)
                || val.get("verdict").and_then(Value::as_str) == Some("needs_choice")
            {
                JobState::NeedsChoice
            } else {
                JobState::Completed
            };
            atomic_write_json(&state_p, &rec, true)?;
        }
        Err(e) => {
            rec.state = if cancel_file.exists() || CLI_CANCEL.load(Ordering::SeqCst) {
                JobState::Cancelled
            } else {
                JobState::Failed
            };
            rec.error = Some(format!("{e:#}"));
            atomic_write_json(&state_p, &rec, true)?;
        }
    }
    drop(lock_file);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_job_never_poisons_idempotency_key() {
        let tmp = tempfile::tempdir().unwrap();
        let store = JobStore::new(tmp.path().to_path_buf()).unwrap();
        let dir = store.job_dir("j_deadbeef00000001").unwrap();
        fs::create_dir_all(&dir).unwrap();
        let rec = JobRecord {
            job_id: "j_deadbeef00000001".into(),
            tool: "tmv_denoise".into(),
            kind: "cli".into(),
            state: JobState::Failed,
            pid: None,
            pgid: None,
            idempotency_key: Some("req-1".into()),
            created_utc_s: now_s(),
            updated_utc_s: now_s(),
            seconds: Some(0.1),
            error: Some("boom".into()),
            warnings: vec![],
        };
        atomic_write_json(&dir.join("state.json"), &rec, true).unwrap();
        store.record_idempotency("req-1", "j_deadbeef00000001").unwrap();

        // Failed job must NOT be reused!
        let found = store
            .find_live_idempotent("req-1", "tmv_denoise", "cli", &Some("denoise".into()), &[], &None)
            .unwrap();
        assert!(found.is_none());
    }
}
