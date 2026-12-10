//! Zero-Crate Headless WebGL2 Publication Figure Renderer (`tmv figure`).
//!
//! Runs the EXACT same WebGL2 renderer as the desktop app (`surfaces.js` + `figure-spec.js` +
//! `figure-compose.js` + `figure-scene.js` + `figure-host.html`, all embedded via `include_str!`)
//! by spawning an installed Chrome/Chromium (`--headless=new`) pointed at an ephemeral per-job
//! loopback `127.0.0.1:0` HTTP server protected by a random token — ZERO Node.js, ZERO Playwright,
//! ZERO new Cargo crates!
//!
//! When no Chromium browser is available on a headless compute node, exports a self-contained
//! portable bundle (`scene.json` + `iso.tmvm` + optional `mol.tmvm` + optional `slice.bin`) that
//! can be rendered in 1 second on any workstation via `tmv figure --render-bundle DIR --out fig.png`.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::figure_spec::FigureSpecV2;

const HOST_HTML: &str = include_str!("../../ui/pro/figure-host.html");
const SURFACES_JS: &str = include_str!("../../ui/pro/surfaces.js");
const SPEC_JS: &str = include_str!("../../ui/pro/figure-spec.js");
const COMPOSE_JS: &str = include_str!("../../ui/pro/figure-compose.js");
const SCENE_JS: &str = include_str!("../../ui/pro/figure-scene.js");

const MAX_POST_BYTES: usize = 96 * 1024 * 1024; // 96 MiB safety cap for PNG readback

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RendererCapability {
    pub available: bool,
    pub runner: Option<String>,
    pub path: Option<String>,
    pub gl_renderer: Option<String>,
    pub max_tex: Option<u32>,
    pub note: Option<String>,
}

#[derive(Clone, Debug)]
pub struct SlicePayload {
    pub w: u32,
    pub h: u32,
    pub u8_bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct RenderAssets {
    pub spec: FigureSpecV2,
    pub iso_tmvm: Option<Vec<u8>>,
    pub mol_tmvm: Option<Vec<u8>>,
    pub slice: Option<SlicePayload>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderOutcome {
    pub png_bytes: Vec<u8>,
    pub width_px: u32,
    pub height_px: u32,
    pub actual_ss: u32,
    pub gl_renderer: String,
    pub gl_vendor: String,
    pub max_tex: u32,
    pub runner_path: String,
    pub legend_spec: Value,
    pub scale_bar: Value,
}

/// Discovers an installed Chrome/Chromium executable on macOS, Linux, or Windows.
pub fn find_chromium() -> Option<PathBuf> {
    for env_key in ["TMV_CHROME", "GOOGLE_CHROME_BIN", "CHROME_PATH"] {
        if let Some(p) = std::env::var_os(env_key).map(PathBuf::from) {
            if p.is_file() {
                return Some(p);
            }
        }
    }
    let candidates: &[&str] = &[
        // macOS
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        // Linux
        "/usr/bin/google-chrome",
        "/usr/bin/google-chrome-stable",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
        "/snap/bin/chromium",
        // Windows
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ];
    for c in candidates {
        let p = Path::new(c);
        if p.is_file() {
            return Some(p.to_path_buf());
        }
    }
    // Search PATH for google-chrome / chromium
    if let Ok(path_env) = std::env::var("PATH") {
        let sep = if cfg!(windows) { ';' } else { ':' };
        for dir in path_env.split(sep) {
            for bin in ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome.exe"] {
                let p = Path::new(dir).join(bin);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }
    None
}

fn random_token() -> String {
    let mut h = Sha256::new();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    h.update(now.as_nanos().to_le_bytes());
    h.update(std::process::id().to_le_bytes());
    let addr = (&h as *const Sha256) as usize;
    h.update(addr.to_le_bytes());
    format!("{:x}", h.finalize())[..24].to_string()
}

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Core one-shot loopback HTTP + Chrome `--headless=new` runner.
fn run_chromium_session(
    chrome: &Path,
    scene_json: Value,
    iso_tmvm: Option<Arc<Vec<u8>>>,
    mol_tmvm: Option<Arc<Vec<u8>>>,
    slice_bin: Option<Arc<Vec<u8>>>,
    timeout: Duration,
) -> Result<(Option<Vec<u8>>, Value)> {
    let token = random_token();
    let listener = TcpListener::bind("127.0.0.1:0").context("failed to bind loopback HTTP listener")?;
    let port = listener.local_addr()?.port();
    listener.set_nonblocking(true)?;

    let scene_bytes = Arc::new(serde_json::to_vec(&scene_json)?);
    let result_png: Arc<Mutex<Option<Vec<u8>>>> = Arc::new(Mutex::new(None));
    let done_meta: Arc<Mutex<Option<Result<Value>>>> = Arc::new(Mutex::new(None));
    let stop_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));

    let tok_srv = token.clone();
    let png_srv = result_png.clone();
    let done_srv = done_meta.clone();
    let stop_srv = stop_flag.clone();
    let scene_srv = scene_bytes.clone();
    let iso_srv = iso_tmvm.clone();
    let mol_srv = mol_tmvm.clone();
    let slice_srv = slice_bin.clone();

    let server_thread = std::thread::spawn(move || {
        let prefix = format!("/{tok_srv}/");
        while !stop_srv.load(std::sync::atomic::Ordering::SeqCst) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));
                    let mut reader = BufReader::new(match stream.try_clone() {
                        Ok(s) => s,
                        Err(_) => continue,
                    });
                    let mut req_line = String::new();
                    if reader.read_line(&mut req_line).is_err() || req_line.is_empty() {
                        continue;
                    }
                    let mut parts = req_line.split_whitespace();
                    let method = parts.next().unwrap_or("");
                    let raw_path = parts.next().unwrap_or("");
                    let path = raw_path.split('?').next().unwrap_or("");

                    let mut content_len = 0usize;
                    let mut hdr = String::new();
                    while reader.read_line(&mut hdr).is_ok() {
                        let t = hdr.trim();
                        if t.is_empty() {
                            break;
                        }
                        if let Some((k, v)) = t.split_once(':') {
                            if k.eq_ignore_ascii_case("content-length") {
                                content_len = v.trim().parse().unwrap_or(0);
                            }
                        }
                        hdr.clear();
                    }

                    let send_resp = |st: &mut std::net::TcpStream, code: &str, ctype: &str, body: &[u8]| {
                        let head = format!(
                            "HTTP/1.1 {code}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = st.write_all(head.as_bytes());
                        let _ = st.write_all(body);
                        let _ = st.flush();
                    };

                    let Some(rel) = path.strip_prefix(&prefix) else {
                        send_resp(&mut stream, "404 Not Found", "text/plain", b"not found");
                        continue;
                    };

                    if method == "GET" {
                        match rel {
                            "render.html" => send_resp(&mut stream, "200 OK", "text/html; charset=utf-8", HOST_HTML.as_bytes()),
                            "surfaces.js" => send_resp(&mut stream, "200 OK", "application/javascript; charset=utf-8", SURFACES_JS.as_bytes()),
                            "figure-spec.js" => send_resp(&mut stream, "200 OK", "application/javascript; charset=utf-8", SPEC_JS.as_bytes()),
                            "figure-compose.js" => send_resp(&mut stream, "200 OK", "application/javascript; charset=utf-8", COMPOSE_JS.as_bytes()),
                            "figure-scene.js" => send_resp(&mut stream, "200 OK", "application/javascript; charset=utf-8", SCENE_JS.as_bytes()),
                            "scene.json" => send_resp(&mut stream, "200 OK", "application/json", &scene_srv),
                            "iso.tmvm" => {
                                if let Some(ref b) = iso_srv {
                                    send_resp(&mut stream, "200 OK", "application/octet-stream", b);
                                } else {
                                    send_resp(&mut stream, "404 Not Found", "text/plain", b"no iso");
                                }
                            }
                            "mol.tmvm" => {
                                if let Some(ref b) = mol_srv {
                                    send_resp(&mut stream, "200 OK", "application/octet-stream", b);
                                } else {
                                    send_resp(&mut stream, "404 Not Found", "text/plain", b"no mol");
                                }
                            }
                            "slice.bin" => {
                                if let Some(ref b) = slice_srv {
                                    send_resp(&mut stream, "200 OK", "application/octet-stream", b);
                                } else {
                                    send_resp(&mut stream, "404 Not Found", "text/plain", b"no slice");
                                }
                            }
                            _ => send_resp(&mut stream, "404 Not Found", "text/plain", b"not found"),
                        }
                    } else if method == "POST" {
                        if content_len > MAX_POST_BYTES {
                            send_resp(&mut stream, "413 Payload Too Large", "text/plain", b"too large");
                            *done_srv.lock().unwrap() = Some(Err(anyhow!("rendered PNG exceeded {MAX_POST_BYTES} bytes")));
                            stop_srv.store(true, std::sync::atomic::Ordering::SeqCst);
                            continue;
                        }
                        let mut body = vec![0u8; content_len];
                        if reader.read_exact(&mut body).is_err() {
                            send_resp(&mut stream, "400 Bad Request", "text/plain", b"incomplete body");
                            continue;
                        }
                        match rel {
                            "result.png" => {
                                *png_srv.lock().unwrap() = Some(body);
                                send_resp(&mut stream, "200 OK", "text/plain", b"ok");
                            }
                            "done" => {
                                let parsed = serde_json::from_slice::<Value>(&body)
                                    .map_err(|e| anyhow!("invalid renderer done JSON: {e}"));
                                *done_srv.lock().unwrap() = Some(parsed);
                                send_resp(&mut stream, "200 OK", "text/plain", b"ok");
                                stop_srv.store(true, std::sync::atomic::Ordering::SeqCst);
                            }
                            "error" => {
                                let msg = String::from_utf8_lossy(&body).into_owned();
                                *done_srv.lock().unwrap() = Some(Err(anyhow!("headless WebGL2 error: {msg}")));
                                send_resp(&mut stream, "200 OK", "text/plain", b"ok");
                                stop_srv.store(true, std::sync::atomic::Ordering::SeqCst);
                            }
                            _ => send_resp(&mut stream, "404 Not Found", "text/plain", b"not found"),
                        }
                    } else {
                        send_resp(&mut stream, "405 Method Not Allowed", "text/plain", b"method");
                    }
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(8));
                }
                Err(_) => break,
            }
        }
    });

    let profile_dir = TempDirGuard(std::env::temp_dir().join(format!("tmv-chrome-{}", token)));
    let _ = std::fs::create_dir_all(&profile_dir.0);
    let url = format!("http://127.0.0.1:{port}/{token}/render.html");

    let mut cmd = Command::new(chrome);
    cmd.args([
        "--headless=new",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-networking",
        "--disable-extensions",
        "--disable-sync",
        "--metrics-recording-only",
        "--mute-audio",
        "--enable-webgl",
        "--ignore-gpu-blocklist",
        "--enable-unsafe-swiftshader",
    ])
    .arg(format!("--user-data-dir={}", profile_dir.0.display()))
    .arg(&url)
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::null());

    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to launch headless browser `{}`", chrome.display()))?;

    let start = Instant::now();
    let meta_res = loop {
        if let Some(res) = done_meta.lock().unwrap().take() {
            break res;
        }
        if start.elapsed() >= timeout {
            break Err(anyhow!("headless figure render timed out after {:.0}s", timeout.as_secs_f64()));
        }
        if let Ok(Some(status)) = child.try_wait() {
            if let Some(res) = done_meta.lock().unwrap().take() {
                break res;
            }
            break Err(anyhow!("headless browser exited early with {status}"));
        }
        std::thread::sleep(Duration::from_millis(20));
    };

    stop_flag.store(true, std::sync::atomic::Ordering::SeqCst);
    let _ = child.kill();
    let _ = child.wait();
    let _ = server_thread.join();

    let meta = meta_res?;
    let png = result_png.lock().unwrap().take();
    Ok((png, meta))
}

/// Probes whether the headless WebGL2 figure renderer actually creates a WebGL2 context.
pub fn probe_renderer() -> RendererCapability {
    let Some(chrome) = find_chromium() else {
        return RendererCapability {
            available: false,
            runner: None,
            path: None,
            gl_renderer: None,
            max_tex: None,
            note: Some("No Chrome/Chromium binary found (set TMV_CHROME or install Chrome/Chromium; --bundle DIR remains available)".into()),
        };
    };
    let probe_json = json!({ "probeOnly": true });
    match run_chromium_session(&chrome, probe_json, None, None, None, Duration::from_secs(15)) {
        Ok((_, meta)) => RendererCapability {
            available: true,
            runner: Some("chrome".into()),
            path: Some(chrome.to_string_lossy().into_owned()),
            gl_renderer: meta.get("glRenderer").and_then(Value::as_str).map(String::from),
            max_tex: meta.get("maxTex").and_then(Value::as_u64).map(|x| x as u32),
            note: None,
        },
        Err(e) => RendererCapability {
            available: false,
            runner: Some("chrome".into()),
            path: Some(chrome.to_string_lossy().into_owned()),
            gl_renderer: None,
            max_tex: None,
            note: Some(format!("Browser probe failed: {e:#}")),
        },
    }
}

/// Renders publication figure assets via headless WebGL2 Chrome and returns PNG bytes + metadata.
pub fn render_headless(assets: &RenderAssets, timeout: Duration) -> Result<RenderOutcome> {
    let chrome = find_chromium().ok_or_else(|| {
        anyhow!("RENDERER_UNAVAILABLE: no Chrome/Chromium executable found (set TMV_CHROME or export --bundle DIR)")
    })?;
    let slice_meta = assets.slice.as_ref().map(|s| json!({ "w": s.w, "h": s.h }));
    let payload = json!({
        "probeOnly": false,
        "hasIso": assets.iso_tmvm.is_some(),
        "hasMol": assets.mol_tmvm.is_some(),
        "sliceMeta": slice_meta,
        "spec": assets.spec,
    });
    let (png_opt, meta) = run_chromium_session(
        &chrome,
        payload,
        assets.iso_tmvm.clone().map(Arc::new),
        assets.mol_tmvm.clone().map(Arc::new),
        assets.slice.as_ref().map(|s| Arc::new(s.u8_bytes.clone())),
        timeout,
    )?;
    let png_bytes = png_opt.ok_or_else(|| anyhow!("headless renderer finished without posting PNG"))?;
    if png_bytes.len() < 32 || &png_bytes[..8] != b"\x89PNG\r\n\x1a\n" {
        bail!("headless renderer returned invalid PNG bytes ({} B)", png_bytes.len());
    }
    Ok(RenderOutcome {
        png_bytes,
        width_px: meta.get("widthPx").and_then(Value::as_u64).unwrap_or(0) as u32,
        height_px: meta.get("heightPx").and_then(Value::as_u64).unwrap_or(0) as u32,
        actual_ss: meta.get("actualSS").and_then(Value::as_u64).unwrap_or(1) as u32,
        gl_renderer: meta.get("glRenderer").and_then(Value::as_str).unwrap_or("unknown").to_string(),
        gl_vendor: meta.get("glVendor").and_then(Value::as_str).unwrap_or("unknown").to_string(),
        max_tex: meta.get("maxTex").and_then(Value::as_u64).unwrap_or(0) as u32,
        runner_path: chrome.to_string_lossy().into_owned(),
        legend_spec: meta.get("legendSpec").cloned().unwrap_or(Value::Null),
        scale_bar: meta.get("scaleBar").cloned().unwrap_or(Value::Null),
    })
}

/// Writes a self-contained portable render bundle (`scene.json`, `iso.tmvm`, optional `mol.tmvm` & `slice.bin`)
/// so a headless Linux GPU node without Chrome can hand off rendering cleanly to any workstation.
pub fn write_bundle(dir: &Path, assets: &RenderAssets) -> Result<HashMap<String, String>> {
    std::fs::create_dir_all(dir)?;
    let mut manifest = HashMap::new();
    let spec_path = dir.join("scene.figure.json");
    std::fs::write(&spec_path, serde_json::to_vec_pretty(&assets.spec)?)?;
    manifest.insert("scene".into(), spec_path.to_string_lossy().into_owned());
    if let Some(ref iso) = assets.iso_tmvm {
        let p = dir.join("iso.tmvm");
        std::fs::write(&p, iso)?;
        manifest.insert("iso".into(), p.to_string_lossy().into_owned());
    }
    if let Some(ref mol) = assets.mol_tmvm {
        let p = dir.join("mol.tmvm");
        std::fs::write(&p, mol)?;
        manifest.insert("mol".into(), p.to_string_lossy().into_owned());
    }
    if let Some(ref sl) = assets.slice {
        let p = dir.join("slice.bin");
        std::fs::write(&p, &sl.u8_bytes)?;
        let meta_p = dir.join("slice.meta.json");
        std::fs::write(&meta_p, serde_json::to_vec_pretty(&json!({ "w": sl.w, "h": sl.h }))?)?;
        manifest.insert("slice".into(), p.to_string_lossy().into_owned());
    }
    Ok(manifest)
}

/// Reads back a portable render bundle written by `write_bundle`.
pub fn load_bundle(dir: &Path) -> Result<RenderAssets> {
    let (spec, _) = crate::figure_spec::load_figure_spec(&dir.join("scene.figure.json"))?;
    let iso_tmvm = std::fs::read(dir.join("iso.tmvm")).ok();
    let mol_tmvm = std::fs::read(dir.join("mol.tmvm")).ok();
    let slice = if let (Ok(meta_txt), Ok(u8_bytes)) = (
        std::fs::read_to_string(dir.join("slice.meta.json")),
        std::fs::read(dir.join("slice.bin")),
    ) {
        let m: Value = serde_json::from_str(&meta_txt)?;
        Some(SlicePayload {
            w: m.get("w").and_then(Value::as_u64).unwrap_or(0) as u32,
            h: m.get("h").and_then(Value::as_u64).unwrap_or(0) as u32,
            u8_bytes,
        })
    } else {
        None
    };
    Ok(RenderAssets { spec, iso_tmvm, mol_tmvm, slice })
}
