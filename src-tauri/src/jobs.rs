//! A record of every `tmv` job, shared by the command line, `tmv mcp` and
//! the window.
//!
//! Each processing command (`tmv tomo`, `sta`, `spa`, …) keeps one JSON file
//! in the jobs folder while it runs: what was asked (the command line, the
//! input, the folder it ran in, the version and the machine), where it is
//! (step, done/total, updated about twice a second) and, at the end, its
//! result (the same JSON it prints) or its error. So
//! - the open Pro window shows jobs started from a terminal or by an agent,
//!   with their progress, and can stop them (ui/pro/agent.js polls `list`);
//! - an agent (`tmv mcp`, `tmv jobs`) starts a long job, goes on, and reads
//!   its progress and its intermediate results (the outputs and numbers in
//!   the result) when it likes;
//! - every result says exactly how it was made, so it can be made again.
//!
//! The folder is `jobs` beside the app's `agent.json` (TMV_JOBS_DIR
//! overrides); records older than 30 days are removed when a job starts.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

/// The commands that do work worth recording (not info, setup, jobs, look…).
pub const RECORDED: [&str; 9] = ["run", "tomo", "sta", "membranes", "membrane", "spa", "ctf", "denoise", "labels"];

pub fn dir() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("TMV_JOBS_DIR") {
        return Some(PathBuf::from(p));
    }
    Some(crate::app_control::discovery_path()?.parent()?.join("jobs"))
}

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// A new job id: the time and a few random letters (sorts by start).
pub fn new_id() -> String {
    let mut b = [0u8; 3];
    let _ = getrandom::fill(&mut b);
    let t = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    format!("{t}-{}", b.iter().map(|x| format!("{x:02x}")).collect::<String>())
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() < 64 && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn record_path(id: &str) -> Option<PathBuf> {
    valid_id(id).then(|| dir().map(|d| d.join(format!("{id}.json")))).flatten()
}

/// Where the output of a job started by `spawn` goes.
pub fn log_path(id: &str) -> Option<PathBuf> {
    valid_id(id).then(|| dir().map(|d| d.join(format!("{id}.log")))).flatten()
}

fn write_atomic(path: &Path, v: &Value) -> std::io::Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = path.with_extension(format!("json.{}.tmp", std::process::id()));
    std::fs::write(&tmp, serde_json::to_vec_pretty(v).unwrap_or_default())?;
    std::fs::rename(&tmp, path)
}

pub fn read(id: &str) -> Option<Value> {
    let text = std::fs::read_to_string(record_path(id)?).ok()?;
    serde_json::from_str(&text).ok()
}

// ---------- the job this process runs ----------

struct Current {
    path: PathBuf,
    record: Value,
    started: Instant,
    last_write: Instant,
}

static CURRENT: OnceLock<Mutex<Option<Current>>> = OnceLock::new();

fn current() -> &'static Mutex<Option<Current>> {
    CURRENT.get_or_init(|| Mutex::new(None))
}

/// Starts the record of this process's job (`args` without the program
/// name). Errors are ignored: a job runs the same without its record.
pub fn begin(cmd: &str, args: &[String], input: Option<&str>) {
    let Some(d) = dir() else { return };
    let id = std::env::var("TMV_JOB_ID").ok().filter(|i| valid_id(i)).unwrap_or_else(new_id);
    let path = d.join(format!("{id}.json"));
    prune(&d);
    let record = json!({
        "id": id.clone(),
        "state": "running",
        "command": cmd,
        "args": args,
        "input": input,
        "cwd": std::env::current_dir().ok(),
        "version": crate::cli::VERSION,
        "host": hostname(),
        "pid": std::process::id(),
        "cpus": std::thread::available_parallelism().map_or(0, |n| n.get()),
        "load": load(),
        "by": std::env::var("TMV_JOB_BY").unwrap_or_else(|_| "terminal".into()),
        "log": std::env::var("TMV_JOB_ID").ok().and_then(|i| log_path(&i)),
        "started": now_ms(),
        "updated": now_ms(),
        "stage": "",
        "done": 0,
        "total": 0,
        "steps": [],
    });
    if write_atomic(&path, &record).is_ok() {
        *current().lock().unwrap() = Some(Current { path, record, started: Instant::now(), last_write: Instant::now() });
        publish_frames(d, id);
    }
}

/// Where a job's newest picture is: `<id>.picture` (live.rs `picture`
/// format, a section as it is made) or `<id>.png` (a finished picture).
pub fn frame_path(id: &str, png: bool) -> Option<PathBuf> {
    valid_id(id).then(|| dir().map(|d| d.join(format!("{id}.{}", if png { "png" } else { "picture" })))).flatten()
}

/// Copies what the job shows (live.rs: the section being made, the
/// picture of a round) to the jobs folder whenever it changes, at most
/// about three times a second, so the open window shows the same pictures
/// as when the job runs inside it. The record's `frame` names the newest.
fn publish_frames(d: PathBuf, id: String) {
    let _ = std::thread::Builder::new().name("job-frames".into()).spawn(move || {
        let mut seen = 0;
        loop {
            std::thread::sleep(Duration::from_millis(350));
            let g = crate::live::GEN.load(std::sync::atomic::Ordering::Relaxed);
            if g == seen {
                continue;
            }
            seen = g;
            let png = crate::live::PNG.lock().unwrap().clone();
            let (kind, title) = match png {
                // The PNG is the newest when nothing was drawn after it.
                Some((title, bytes, at)) if at == g => {
                    let tmp = d.join(format!("{id}.png.tmp"));
                    if std::fs::write(&tmp, bytes).and_then(|_| std::fs::rename(&tmp, d.join(format!("{id}.png")))).is_err() {
                        continue;
                    }
                    ("png", title)
                }
                _ => {
                    let Some(bytes) = crate::live::picture() else { continue };
                    let tmp = d.join(format!("{id}.picture.tmp"));
                    if std::fs::write(&tmp, bytes).and_then(|_| std::fs::rename(&tmp, d.join(format!("{id}.picture")))).is_err() {
                        continue;
                    }
                    ("picture", String::new())
                }
            };
            let mut g2 = current().lock().unwrap();
            let Some(c) = g2.as_mut() else { return };
            if c.record["state"] != "running" {
                return;
            }
            c.record["frame"] = json!({"kind": kind, "gen": g, "title": title});
            let _ = write_atomic(&c.path, &c.record);
            c.last_write = Instant::now();
        }
    });
}

/// The id of this process's job, if it is recorded.
pub fn current_id() -> Option<String> {
    current().lock().unwrap().as_ref().and_then(|c| c.record["id"].as_str().map(str::to_string))
}

/// Progress of this process's job. A new step (the text before " · " or a
/// number) is kept in `steps` with the seconds it started at, so the record
/// says how long each step took.
pub fn progress(stage: &str, done: usize, total: usize) {
    let mut g = current().lock().unwrap();
    let Some(c) = g.as_mut() else { return };
    let step = stage.split(" · ").next().unwrap_or(stage).trim().to_string();
    let (index, label) = crate::tomo::steps::parse(stage).unwrap_or((0, ""));
    let t = (c.started.elapsed().as_secs_f64() * 10.0).round() / 10.0;
    let mut new_step = false;
    if let Some(steps) = c.record["steps"].as_array_mut() {
        if steps.last().and_then(|s| s["name"].as_str()) != Some(step.as_str()) && !step.is_empty() {
            if let Some(last) = steps.last_mut() {
                last["seconds"] = json!(((t - last["at"].as_f64().unwrap_or(0.0)) * 10.0).round() / 10.0);
            }
            // `index` is the k of "Step k/N", `id` the stable name of the step when it is a known one.
            steps.push(json!({"name": step, "index": index, "label": label, "id": crate::tomo::steps::id_of(label), "at": t, "load": load()}));
            new_step = true;
        }
    }
    c.record["stage"] = json!(stage);
    c.record["done"] = json!(done);
    c.record["total"] = json!(total);
    c.record["updated"] = json!(now_ms());
    if new_step || done == total || c.last_write.elapsed() >= Duration::from_millis(500) {
        let _ = write_atomic(&c.path, &c.record);
        c.last_write = Instant::now();
    }
}

/// What step number `index` (the k of "Step k/N") found: one plain
/// sentence for a person (`summary`, several joined by a new line) and the
/// numbers for an agent (`metrics`, an object keyed by `id`). Also printed
/// on stderr, so a terminal or log shows each step's finding as it ends.
/// Nothing is recorded (or printed) outside a recorded job.
pub fn note(index: usize, id: &str, summary: &str, metrics: &Value) {
    let mut g = current().lock().unwrap();
    let Some(c) = g.as_mut() else { return };
    let t = (c.started.elapsed().as_secs_f64() * 10.0).round() / 10.0;
    apply_note(&mut c.record, index, id, summary, metrics, t);
    c.record["updated"] = json!(now_ms());
    let _ = write_atomic(&c.path, &c.record);
    c.last_write = Instant::now();
    drop(g);
    if std::io::IsTerminal::is_terminal(&std::io::stderr()) {
        eprint!("\r\x1b[2K");
    }
    eprintln!("{summary}");
}

/// `note` for the step that is running (the last one of the record): for
/// what a step finds while it works, such as each round of an alignment.
pub fn note_here(id: &str, summary: &str, metrics: &Value) {
    let index = {
        let g = current().lock().unwrap();
        let Some(c) = g.as_ref() else { return };
        c.record["steps"].as_array().and_then(|s| s.last()).and_then(|s| s["index"].as_u64()).unwrap_or(0) as usize
    };
    note(index, id, summary, metrics);
}

fn apply_note(record: &mut Value, index: usize, id: &str, summary: &str, metrics: &Value, t: f64) {
    let Some(steps) = record["steps"].as_array_mut() else { return };
    if !steps.iter().any(|s| s["index"] == index) {
        steps.push(json!({"name": format!("Step {index}"), "index": index, "at": t}));
    }
    let s = steps.iter_mut().rev().find(|s| s["index"] == index).unwrap();
    s["summary"] = match s["summary"].as_str() {
        Some(old) if !old.is_empty() => json!(format!("{old}\n{summary}")),
        _ => json!(summary),
    };
    if !s["metrics"].is_object() {
        s["metrics"] = json!({});
    }
    s["metrics"][id] = metrics.clone();
}

/// Ends the record with the result the command printed (`ok` false: failed;
/// `needsChoice`: waiting for the user's choice).
pub fn finish(result: &Value) {
    let mut g = current().lock().unwrap();
    let Some(c) = g.as_mut() else { return };
    let t = (c.started.elapsed().as_secs_f64() * 10.0).round() / 10.0;
    if let Some(last) = c.record["steps"].as_array_mut().and_then(|s| s.last_mut()) {
        if last.get("seconds").is_none() {
            last["seconds"] = json!(((t - last["at"].as_f64().unwrap_or(0.0)) * 10.0).round() / 10.0);
        }
    }
    let state = if result.get("needsChoice").and_then(Value::as_bool) == Some(true) {
        "needs_choice"
    } else if result.get("ok").and_then(Value::as_bool) == Some(true) {
        "done"
    } else {
        "failed"
    };
    c.record["state"] = json!(state);
    c.record["result"] = result.clone();
    c.record["outputs"] = json!(outputs(result));
    c.record["seconds"] = json!(t);
    c.record["loadEnd"] = json!(load());
    c.record["ended"] = json!(now_ms());
    c.record["updated"] = json!(now_ms());
    let _ = write_atomic(&c.path, &c.record);
}

/// The files a result names that exist (outputs, intermediate results, pictures).
pub fn outputs(result: &Value) -> Vec<String> {
    fn walk(v: &Value, out: &mut Vec<String>) {
        match v {
            Value::String(s) if (s.starts_with('/') || s.get(1..3) == Some(":\\")) && s.len() < 4096 => {
                if Path::new(s).is_file() && !out.contains(s) {
                    out.push(s.clone());
                }
            }
            Value::Array(a) => a.iter().for_each(|x| walk(x, out)),
            Value::Object(o) => o.iter().filter(|(k, _)| k.as_str() != "input" && k.as_str() != "open").for_each(|(_, x)| walk(x, out)),
            _ => {}
        }
    }
    let mut out = Vec::new();
    walk(result, &mut out);
    out
}

/// The machine's 1-minute load average (runnable processes), so a time
/// measured while other work ran on the machine can be told apart from one
/// on an idle machine (`cpus` beside it). None where the system does not say.
fn load() -> Option<f64> {
    #[cfg(unix)]
    {
        let mut l = [0f64; 3];
        // SAFETY: getloadavg writes at most the 3 values asked for.
        let n = unsafe { libc::getloadavg(l.as_mut_ptr(), 3) };
        (n >= 1).then(|| (l[0] * 100.0).round() / 100.0)
    }
    #[cfg(not(unix))]
    {
        None
    }
}

fn hostname() -> String {
    std::env::var("HOSTNAME")
        .ok()
        .or_else(|| std::env::var("COMPUTERNAME").ok())
        .or_else(|| std::fs::read_to_string("/etc/hostname").ok().map(|s| s.trim().to_string()))
        .or_else(|| std::process::Command::new("hostname").output().ok().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()))
        .unwrap_or_default()
}

fn prune(d: &Path) {
    let Ok(rd) = std::fs::read_dir(d) else { return };
    let old = SystemTime::now() - Duration::from_secs(30 * 86400);
    for e in rd.flatten() {
        if e.metadata().and_then(|m| m.modified()).is_ok_and(|t| t < old) {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

// ---------- looking at jobs (window, tmv jobs, tmv mcp) ----------

/// Whether process `pid` is alive.
pub fn alive(pid: u32) -> bool {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    unsafe {
        libc::kill(pid as libc::pid_t, 0) == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::Foundation::{CloseHandle, STILL_ACTIVE};
        use windows_sys::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            return false;
        }
        let mut code = 0u32;
        let ok = GetExitCodeProcess(h, &mut code) != 0;
        CloseHandle(h);
        ok && code == STILL_ACTIVE as u32
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        let _ = pid;
        true
    }
}

/// A record as it is now: a "running" job whose process is gone (killed,
/// machine restarted) is "stopped". Only jobs of this machine are checked.
fn settle(mut v: Value) -> Value {
    if v["state"] == "running" && v["host"].as_str() == Some(hostname().as_str()) {
        let pid = v["pid"].as_u64().unwrap_or(0) as u32;
        if pid != 0 && !alive(pid) {
            v["state"] = json!(if v["cancelled"].as_bool() == Some(true) { "cancelled" } else { "stopped" });
        }
    }
    v
}

/// One job, with its log's last lines when it has a log.
pub fn get(id: &str, log_lines: usize) -> Result<Value> {
    let mut v = settle(read(id).ok_or_else(|| anyhow!("no such job: {id}"))?);
    if log_lines > 0 {
        if let Some(text) = log_path(id).and_then(|p| std::fs::read(p).ok()) {
            let text = String::from_utf8_lossy(&text);
            // Progress on a terminal rewrites one line with \r: keep the last state.
            let lines: Vec<&str> = text.lines().map(|l| l.rsplit('\r').next().unwrap_or(l)).filter(|l| !l.trim().is_empty()).collect();
            v["logTail"] = json!(lines[lines.len().saturating_sub(log_lines)..].join("\n"));
        }
    }
    Ok(v)
}

/// The jobs, newest first: all running ones and those that ended within
/// `recent` (all when None).
pub fn list(recent: Option<Duration>) -> Vec<Value> {
    let Some(d) = dir() else { return vec![] };
    let Ok(rd) = std::fs::read_dir(&d) else { return vec![] };
    let cutoff = recent.map(|r| now_ms().saturating_sub(r.as_millis() as u64));
    let mut jobs: Vec<Value> = rd
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
        .filter_map(|e| serde_json::from_slice::<Value>(&std::fs::read(e.path()).ok()?).ok())
        .map(settle)
        .filter(|v| v["state"] == "running" || cutoff.is_none_or(|c| v["updated"].as_u64().unwrap_or(0) >= c))
        .collect();
    jobs.sort_by_key(|v| std::cmp::Reverse(v["started"].as_u64().unwrap_or(0)));
    jobs
}

/// A short form of a record for lists (no result body).
pub fn brief(v: &Value) -> Value {
    let mut b = serde_json::Map::new();
    for k in ["id", "state", "command", "input", "stage", "done", "total", "started", "updated", "seconds", "by", "host", "version"] {
        if let Some(x) = v.get(k) {
            b.insert(k.into(), x.clone());
        }
    }
    // What the newest step that has one found.
    if let Some(t) = v["steps"].as_array().and_then(|s| s.iter().rev().find_map(|s| s["summary"].as_str())) {
        b.insert("summary".into(), json!(t));
    }
    if let Some(e) = v.pointer("/result/error") {
        b.insert("error".into(), e.clone());
    }
    Value::Object(b)
}

/// Stops a running job of this machine (its whole process group on Unix).
pub fn cancel(id: &str) -> Result<Value> {
    let path = record_path(id).ok_or_else(|| anyhow!("no such job: {id}"))?;
    let mut v = read(id).ok_or_else(|| anyhow!("no such job: {id}"))?;
    if settle(v.clone())["state"] != "running" {
        bail!("job {id} is not running ({})", v["state"].as_str().unwrap_or("?"));
    }
    if v["host"].as_str() != Some(hostname().as_str()) {
        bail!("job {id} runs on another machine ({})", v["host"].as_str().unwrap_or("?"));
    }
    let pid = v["pid"].as_u64().context("the job did not record its process id")? as u32;
    v["cancelled"] = json!(true);
    let _ = write_atomic(&path, &v);
    kill(pid)?;
    for _ in 0..30 {
        if !alive(pid) {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    if !alive(pid) {
        v["state"] = json!("cancelled");
        v["ended"] = json!(now_ms());
        v["updated"] = json!(now_ms());
        let _ = write_atomic(&path, &v);
    }
    Ok(brief(&v))
}

fn kill(pid: u32) -> Result<()> {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    unsafe {
        // A job started by `spawn` leads its own group (its GPU workers too).
        if libc::getpgid(pid as libc::pid_t) == pid as libc::pid_t {
            libc::kill(-(pid as libc::pid_t), libc::SIGTERM);
        } else {
            libc::kill(pid as libc::pid_t, libc::SIGTERM);
        }
        return Ok(());
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let ok = std::process::Command::new("taskkill").args(["/PID", &pid.to_string(), "/T", "/F"]).creation_flags(0x0800_0000).status().map(|s| s.success()).unwrap_or(false);
        if !ok {
            bail!("could not stop process {pid}");
        }
        return Ok(());
    }
    #[allow(unreachable_code)]
    {
        let _ = pid;
        bail!("jobs cannot be stopped on this system")
    }
}

/// Starts `tmv <args>` in the background as a recorded job; returns its id.
/// The job outlives whoever started it (an agent's session may end first).
pub fn spawn(args: &[String], by: &str) -> Result<String> {
    let id = new_id();
    let log = log_path(&id).context("there is no folder for job records")?;
    std::fs::create_dir_all(log.parent().unwrap())?;
    let exe = std::env::current_exe()?;
    let named_tmv = exe.file_stem().and_then(|s| s.to_str()).is_some_and(|s| s.eq_ignore_ascii_case("tmv"));
    let mut cmd = std::process::Command::new(&exe);
    if !named_tmv {
        cmd.arg("tmv");
    }
    let out = std::fs::File::create(&log)?;
    cmd.args(args)
        .env("TMV_JOB_ID", &id)
        .env("TMV_JOB_BY", by)
        .stdin(std::process::Stdio::null())
        .stdout(out.try_clone()?)
        .stderr(out);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
        cmd.creation_flags(0x0000_0008 | 0x0000_0200 | 0x0800_0000);
    }
    let mut child = cmd.spawn().context("could not start tmv")?;
    // Reap it when it ends, so it leaves no zombie while this process lives.
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(id)
}

/// Waits up to `wait` for job `id` to leave "running" (or to have a record
/// at all, just after `spawn`).
pub fn wait(id: &str, wait: Duration) -> Result<Value> {
    if !valid_id(id) {
        bail!("no such job: {id}");
    }
    let start = Instant::now();
    loop {
        if let Some(v) = read(id) {
            let v = settle(v);
            if v["state"] != "running" || start.elapsed() >= wait {
                return get(id, 15);
            }
        } else if start.elapsed() >= wait.max(Duration::from_secs(5)) {
            // No record: the job failed before it began; its log says why.
            let tail = log_path(id).and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
            return Ok(json!({"id": id, "state": "failed", "logTail": tail.lines().rev().take(15).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n")}));
        }
        std::thread::sleep(Duration::from_millis(250));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_safe_file_names() {
        let id = new_id();
        assert!(valid_id(&id), "{id}");
        assert!(!valid_id("../x"));
        assert!(!valid_id("a/b"));
        assert!(!valid_id(""));
    }

    #[test]
    fn notes_join_the_step_they_belong_to_and_round_trip() {
        let mut r = json!({"steps": [{"name": "Step 1/5", "index": 1, "at": 0.0}, {"name": "Step 3/5", "index": 3, "at": 4.0}]});
        apply_note(&mut r, 3, "select", "Fine alignment: compared 3 candidates", &json!({"sigma": 2.0}), 9.0);
        apply_note(&mut r, 3, "level", "Placement: thickness about 300", &json!({"thickness": 300}), 9.5);
        apply_note(&mut r, 2, "ctf", "CTF: x", &json!({}), 5.0);
        assert_eq!(r["steps"][1]["summary"], "Fine alignment: compared 3 candidates\nPlacement: thickness about 300");
        assert_eq!(r["steps"][1]["metrics"]["level"]["thickness"], 300);
        assert_eq!(r["steps"][2]["index"], 2);
        // A record survives writing and reading back.
        let f = std::env::temp_dir().join(format!("tmv-note-{}.json", std::process::id()));
        write_atomic(&f, &r).unwrap();
        let back: Value = serde_json::from_slice(&std::fs::read(&f).unwrap()).unwrap();
        assert_eq!(back, r);
        let _ = std::fs::remove_file(f);
        let b = brief(&back);
        assert_eq!(b["summary"], "CTF: x");
    }

    #[test]
    fn outputs_are_the_existing_files_a_result_names() {
        let f = std::env::temp_dir().join(format!("tmv-out-{}.mrc", std::process::id()));
        std::fs::write(&f, b"x").unwrap();
        let s = f.to_string_lossy().to_string();
        let r = json!({"ok": true, "input": s, "tomogram": s, "steps": [{"png": s}], "missing": "/no/such/file"});
        assert_eq!(outputs(&r), vec![s.clone()]);
        let _ = std::fs::remove_file(f);
    }
}
