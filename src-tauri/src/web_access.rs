//! 网页访问 (`plugins/web`): serves this app's own interface to browsers so
//! a computer without a screen nearby, typically a Linux server, can be used
//! from anywhere through a web page. Optional: its native half stays dormant
//! until the `web` package is installed (see `plugins::desktop::plugin_call`),
//! and every request checks again, so uninstalling it closes the door.
//!
//! Nothing here reimplements the app. The page is the bundled `ui/` (from
//! Tauri's asset resolver) plus `ui/web/shim.js`, which stands in for
//! `window.__TAURI__` the way the website demo's `tauri-mock.js` does, but
//! sends every command back here. Each browser tab gets a hidden window
//! (`web-<n>`) and its commands are handed to that window's normal IPC
//! entry point (`Webview::on_message`), so the same Rust commands, ACL and
//! per-window image state apply as on the desktop. Events reach the tab
//! through Server-Sent Events.
//!
//! There is no login (the user's choice: most users are not computer people);
//! whoever reaches the port can use the app with this account's rights. The
//! in-app guide explains SSH tunnels and reverse proxies with a password.
//! Commands that would open a dialog, a browser or a file manager on the
//! server are refused; the page offers its own file picker on the server's
//! files instead.

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use tauri::{AppHandle, Listener, Manager};

pub const ID: &str = "web";
pub const DEFAULT_PORT: u16 = 8765;
const LABEL_PREFIX: &str = "web-";
/// How many free ports after the preferred one are tried before any port.
const PORT_TRIES: u16 = 20;
const MAX_CLIENTS: usize = 16;
const MAX_CONNECTIONS: usize = 256;
const MAX_HEADER: usize = 64 * 1024;
const MAX_BODY: usize = 1 << 30;
/// A tab that has been gone this long loses its hidden window.
const CLIENT_GRACE: Duration = Duration::from_secs(60);

static APP: OnceLock<AppHandle> = OnceLock::new();
static SERVER: Mutex<Option<Server>> = Mutex::new(None);

/// The hidden windows that stand for browser tabs. They never take files
/// opened on the desktop and do not keep the app running.
pub fn is_web_window(label: &str) -> bool {
    label.starts_with(LABEL_PREFIX)
}

struct Server {
    port: u16,
    stop: Arc<AtomicBool>,
    clients: Clients,
}

type Clients = Arc<Mutex<HashMap<String, Client>>>;

struct Client {
    label: String,
    last: Instant,
    events: Option<mpsc::Sender<String>>,
    listening: HashSet<String>,
    listeners: Vec<tauri::EventId>,
}

#[derive(Default)]
pub struct Web;

impl crate::plugins::NativePlugin for Web {
    fn id(&self) -> &'static str {
        ID
    }
    fn call(&self, method: &str, args: Value, _body: &[u8]) -> Result<Value> {
        match method {
            "status" => Ok(status()),
            "start" => {
                let port = args.get("port").and_then(Value::as_u64).map(|p| p as u16).unwrap_or(saved().port);
                start(port)?;
                save(&Saved { on: true, port: preferred_port(port) });
                Ok(status())
            }
            "stop" => {
                stop();
                save(&Saved { on: false, port: saved().port });
                Ok(status())
            }
            _ => bail!("unknown method {method}"),
        }
    }
}

/// Called once at startup: remembers the app and brings the service back if
/// it was on when the app last ran, or if the app was started with `--web`
/// (for servers without a desktop, see docs/web-access.md).
pub fn init(app: &AppHandle) {
    let _ = APP.set(app.clone());
    let forced = std::env::args().any(|a| a == "--web") || std::env::var_os("TMV_WEB").is_some();
    if !installed() {
        if forced {
            eprintln!("--web: the 网页访问 (web) plugin is not installed; install it from the plugin market first");
        }
        return;
    }
    let saved = saved();
    if !(saved.on || forced) {
        return;
    }
    let port = std::env::var("TMV_WEB_PORT").ok().and_then(|p| p.parse().ok()).unwrap_or(saved.port);
    match start(port) {
        Ok(()) => {
            for url in urls() {
                println!("TifMrcView web access: {url}");
            }
            if forced && !saved.on {
                save(&Saved { on: true, port });
            }
        }
        Err(e) => eprintln!("TifMrcView web access could not start: {e:#}"),
    }
}

/// Closes every browser tab's window and the port (app quitting, or the last
/// desktop window closed).
pub fn shutdown() {
    stop();
}

fn installed() -> bool {
    crate::plugins::paths::user_dir().is_some_and(|d| crate::plugins::package::is_installed(&d, ID))
}

fn app() -> Result<&'static AppHandle> {
    APP.get().ok_or_else(|| anyhow!("app not ready"))
}

// ---------- settings ----------

#[derive(serde::Serialize, serde::Deserialize)]
struct Saved {
    on: bool,
    port: u16,
}

fn config_path() -> Option<PathBuf> {
    APP.get()?.path().app_config_dir().ok().map(|d| d.join("web-access.json"))
}

fn saved() -> Saved {
    config_path()
        .and_then(|p| std::fs::read(p).ok())
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or(Saved { on: false, port: DEFAULT_PORT })
}

fn save(s: &Saved) {
    if let Some(p) = config_path() {
        let _ = std::fs::create_dir_all(p.parent().unwrap());
        let _ = std::fs::write(p, serde_json::to_vec(s).unwrap());
    }
}

fn preferred_port(p: u16) -> u16 {
    if p == 0 { DEFAULT_PORT } else { p }
}

// ---------- server ----------

fn status() -> Value {
    let server = SERVER.lock().unwrap();
    match &*server {
        Some(s) => json!({"running": true, "port": s.port, "urls": urls_for(s.port), "clients": s.clients.lock().unwrap().len()}),
        None => json!({"running": false, "port": saved().port}),
    }
}

fn urls() -> Vec<String> {
    SERVER.lock().unwrap().as_ref().map(|s| urls_for(s.port)).unwrap_or_default()
}

/// The addresses other computers can try: the one this computer uses on
/// its network first, then this computer itself.
fn urls_for(port: u16) -> Vec<String> {
    let mut out = vec![];
    // No packet is sent: connecting a UDP socket only picks the route.
    if let Some(ip) = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))
        .and_then(|s| s.connect((Ipv4Addr::new(10, 254, 254, 254), 9)).map(|_| s))
        .and_then(|s| s.local_addr())
        .ok()
        .map(|a| a.ip())
        .filter(|ip| !ip.is_loopback() && !ip.is_unspecified())
    {
        out.push(format!("http://{ip}:{port}/"));
    }
    out.push(format!("http://127.0.0.1:{port}/"));
    out
}

/// The preferred port, or the next free one, or any free port.
fn bind(port: u16) -> Result<TcpListener> {
    let port = preferred_port(port);
    for p in port..port.saturating_add(PORT_TRIES) {
        if let Ok(l) = TcpListener::bind((Ipv4Addr::UNSPECIFIED, p)) {
            return Ok(l);
        }
    }
    TcpListener::bind((Ipv4Addr::UNSPECIFIED, 0)).context("no free port")
}

fn start(port: u16) -> Result<()> {
    let mut server = SERVER.lock().unwrap();
    if server.is_some() {
        return Ok(());
    }
    app()?;
    let listener = bind(port)?;
    let port = listener.local_addr()?.port();
    let stop = Arc::new(AtomicBool::new(false));
    let clients: Clients = Arc::default();
    {
        let (stop, clients) = (stop.clone(), clients.clone());
        std::thread::Builder::new().name("web-accept".into()).spawn(move || accept(listener, stop, clients))?;
    }
    {
        let (stop, clients) = (stop.clone(), clients.clone());
        std::thread::Builder::new().name("web-reaper".into()).spawn(move || {
            while !stop.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_secs(5));
                reap(&clients, false);
            }
        })?;
    }
    *server = Some(Server { port, stop, clients });
    Ok(())
}

fn stop() {
    let Some(s) = SERVER.lock().unwrap().take() else { return };
    s.stop.store(true, Ordering::SeqCst);
    // Wakes the accept loop so it sees the flag and drops the port.
    let _ = TcpStream::connect_timeout(&SocketAddr::from((Ipv4Addr::LOCALHOST, s.port)), Duration::from_millis(300));
    reap(&s.clients, true);
}

/// Drops tabs that are gone (all of them with `all`) and their windows.
fn reap(clients: &Clients, all: bool) {
    let gone: Vec<Client> = {
        let mut map = clients.lock().unwrap();
        let ids: Vec<String> = map
            .iter()
            .filter(|(_, c)| all || (c.events.is_none() && c.last.elapsed() > CLIENT_GRACE))
            .map(|(id, _)| id.clone())
            .collect();
        ids.into_iter().filter_map(|id| map.remove(&id)).collect()
    };
    let Some(app) = APP.get() else { return };
    for c in gone {
        for id in c.listeners {
            app.unlisten(id);
        }
        if let Some(w) = app.get_webview_window(&c.label) {
            let _ = w.destroy();
        }
    }
}

static ACTIVE: AtomicUsize = AtomicUsize::new(0);

fn accept(listener: TcpListener, stop: Arc<AtomicBool>, clients: Clients) {
    for stream in listener.incoming() {
        if stop.load(Ordering::SeqCst) {
            break;
        }
        let Ok(mut stream) = stream else { continue };
        if ACTIVE.load(Ordering::SeqCst) >= MAX_CONNECTIONS {
            let _ = respond(&mut stream, 503, "text/plain; charset=utf-8", &[], b"busy", false);
            continue;
        }
        ACTIVE.fetch_add(1, Ordering::SeqCst);
        let (stop, clients) = (stop.clone(), clients.clone());
        let spawned = std::thread::Builder::new().name("web-conn".into()).spawn(move || {
            let _ = connection(stream, &stop, &clients);
            ACTIVE.fetch_sub(1, Ordering::SeqCst);
        });
        if spawned.is_err() {
            ACTIVE.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

struct Request {
    method: String,
    path: String,
    query: HashMap<String, String>,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
    /// Requests that change something must come from our own page: a header
    /// another website's page cannot add without our (never given) consent.
    fn from_page(&self) -> bool {
        self.header("x-tmv-web") == Some("1")
    }
    fn client(&self) -> Option<String> {
        let id = self.header("x-tmv-client").map(str::to_string).or_else(|| self.query.get("client").cloned())?;
        (id.len() >= 8 && id.len() <= 64 && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')).then_some(id)
    }
}

fn read_request(reader: &mut BufReader<TcpStream>) -> Result<Option<Request>> {
    let mut head = Vec::new();
    loop {
        let n = reader.read_until(b'\n', &mut head)?;
        if n == 0 {
            return if head.is_empty() { Ok(None) } else { bail!("truncated") };
        }
        if head.len() > MAX_HEADER {
            bail!("header too large");
        }
        if head.ends_with(b"\r\n\r\n") || head.ends_with(b"\n\n") {
            break;
        }
        if head == b"\r\n" || head == b"\n" {
            head.clear(); // stray blank line between requests
        }
    }
    let mut raw = [httparse::EMPTY_HEADER; 64];
    let mut req = httparse::Request::new(&mut raw);
    if !req.parse(&head)?.is_complete() {
        bail!("incomplete request");
    }
    let method = req.method.unwrap_or("").to_string();
    let target = req.path.unwrap_or("/");
    let headers: Vec<(String, String)> = req
        .headers
        .iter()
        .map(|h| (h.name.to_string(), String::from_utf8_lossy(h.value).into_owned()))
        .collect();
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let query = query
        .split('&')
        .filter_map(|kv| kv.split_once('=').or(Some((kv, ""))))
        .filter(|(k, _)| !k.is_empty())
        .map(|(k, v)| (crate::percent_decode(&k.replace('+', " ")), crate::percent_decode(&v.replace('+', " "))))
        .collect();
    let mut out = Request { method, path: crate::percent_decode(path), query, headers, body: vec![] };
    if out.header("transfer-encoding").is_some() {
        bail!("chunked bodies are not supported");
    }
    let len: usize = out.header("content-length").map(|v| v.trim().parse()).transpose()?.unwrap_or(0);
    if len > MAX_BODY {
        bail!("body too large");
    }
    out.body = vec![0; len];
    reader.read_exact(&mut out.body)?;
    Ok(Some(out))
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

const CSP: &str = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; \
                   connect-src 'self'; frame-src 'none'; object-src 'none'; base-uri 'self'; form-action 'none'";

fn respond(s: &mut TcpStream, status: u16, mime: &str, extra: &[(&str, String)], body: &[u8], keep: bool) -> std::io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nCache-Control: no-store\r\n\
         X-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\nContent-Security-Policy: {CSP}\r\nConnection: {}\r\n",
        reason(status),
        body.len(),
        if keep { "keep-alive" } else { "close" }
    );
    for (k, v) in extra {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    s.write_all(head.as_bytes())?;
    s.write_all(body)?;
    s.flush()
}

fn text(s: &mut TcpStream, status: u16, msg: &str) -> std::io::Result<()> {
    respond(s, status, "text/plain; charset=utf-8", &[], msg.as_bytes(), true)
}

fn json_reply(s: &mut TcpStream, status: u16, v: &Value) -> std::io::Result<()> {
    respond(s, status, "application/json", &[], v.to_string().as_bytes(), true)
}

fn connection(stream: TcpStream, stop: &AtomicBool, clients: &Clients) -> Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(75)))?;
    let _ = stream.set_nodelay(true);
    let mut out = stream.try_clone()?;
    let mut reader = BufReader::new(stream);
    while !stop.load(Ordering::SeqCst) {
        let req = match read_request(&mut reader) {
            Ok(Some(r)) => r,
            Ok(None) => break,
            Err(e) => {
                let _ = respond(&mut out, 400, "text/plain; charset=utf-8", &[], format!("{e}").as_bytes(), false);
                break;
            }
        };
        // Uninstalled while running: refuse and close the port.
        if !installed() {
            let _ = text(&mut out, 404, "网页访问插件已卸载");
            std::thread::spawn(stop_and_forget);
            break;
        }
        let close = req.header("connection").is_some_and(|v| v.eq_ignore_ascii_case("close"));
        if route(&mut out, req, stop, clients)? || close {
            break;
        }
    }
    Ok(())
}

fn stop_and_forget() {
    stop();
    save(&Saved { on: false, port: saved().port });
}

/// Handles one request; `true` when the connection is finished (event stream).
fn route(out: &mut TcpStream, req: Request, stop: &AtomicBool, clients: &Clients) -> Result<bool> {
    let app = app()?;
    let get = req.method == "GET" || req.method == "HEAD";
    let post = req.method == "POST";
    let path = req.path.clone();
    match path.as_str() {
        "/" | "/index.html" if get => {
            let html = index_html(app).ok_or_else(|| anyhow!("index.html missing"))?;
            respond(out, 200, "text/html; charset=utf-8", &[], html.as_bytes(), true)?;
        }
        "/__web/shim.js" if get => {
            respond(out, 200, "text/javascript; charset=utf-8", &[], include_bytes!("../../ui/web/shim.js"), true)?;
        }
        "/__web/events" if get => {
            let Some(id) = req.client() else { text(out, 400, "no client")?; return Ok(false) };
            events(out, &id, stop, clients);
            return Ok(true);
        }
        "/__web/bye" if post => {
            // sendBeacon cannot add headers; this only lets the tab's window go sooner.
            if let Some(id) = req.client().or_else(|| std::str::from_utf8(&req.body).ok().map(str::to_string)) {
                if let Some(c) = clients.lock().unwrap().get_mut(&id) {
                    c.last = Instant::now() - CLIENT_GRACE;
                }
            }
            respond(out, 200, "text/plain", &[], b"", true)?;
        }
        _ if path.starts_with("/__web/") && !req.from_page() => text(out, 403, "forbidden")?,
        _ if path.starts_with("/__web/invoke/") && post => {
            let Some(id) = req.client() else { text(out, 400, "no client")?; return Ok(false) };
            let cmd = path.trim_start_matches("/__web/invoke/").to_string();
            match invoke(app, clients, &id, cmd, &req) {
                Ok(tauri::ipc::InvokeResponseBody::Json(s)) => respond(out, 200, "application/json", &[], s.as_bytes(), true)?,
                Ok(tauri::ipc::InvokeResponseBody::Raw(b)) => respond(out, 200, "application/octet-stream", &[], &b, true)?,
                Err(v) => json_reply(out, 400, &v)?,
            }
        }
        "/__web/listen" if post => {
            let Some(id) = req.client() else { text(out, 400, "no client")?; return Ok(false) };
            let name = serde_json::from_slice::<Value>(&req.body).ok().and_then(|v| v["event"].as_str().map(str::to_string));
            match name.ok_or_else(|| anyhow!("no event")).and_then(|n| listen(app, clients, &id, &n)) {
                Ok(()) => json_reply(out, 200, &Value::Null)?,
                Err(e) => json_reply(out, 400, &json!(format!("{e:#}")))?,
            }
        }
        "/__web/ls" if get => match list(req.query.get("path").map(String::as_str).unwrap_or("")) {
            Ok(v) => json_reply(out, 200, &v)?,
            Err(e) => json_reply(out, 400, &json!(format!("{e:#}")))?,
        },
        "/__web/allow-save" if post => {
            let p = serde_json::from_slice::<Value>(&req.body).ok().and_then(|v| v["path"].as_str().map(str::to_string));
            match p {
                Some(p) if Path::new(&p).is_absolute() && Path::new(&p).parent().is_some_and(Path::is_dir) => {
                    crate::allow_save_path(app, &p);
                    json_reply(out, 200, &Value::Null)?;
                }
                _ => json_reply(out, 400, &json!("不能存到这个位置"))?,
            }
        }
        "/__web/download" if get => download(out, req.query.get("path").map(String::as_str).unwrap_or(""))?,
        _ if path.starts_with("/tmvplugin/") && get => {
            match crate::plugins::user_dir(app).and_then(|d| crate::plugins::plugin_file(&d, path.trim_start_matches("/tmvplugin/"))) {
                Some((body, mime)) => respond(out, 200, &mime, &[], &body, true)?,
                None => text(out, 404, "not found")?,
            }
        }
        _ if get && !path.starts_with("/__web/") => match app.asset_resolver().get(path.trim_start_matches('/').to_string()) {
            Some(a) => respond(out, 200, &a.mime_type, &[], &a.bytes, true)?,
            None => text(out, 404, "not found")?,
        },
        _ => text(out, 405, "not allowed")?,
    }
    Ok(false)
}

/// The app's page with the browser stand-in for Tauri loaded first. The
/// desktop page's CSP names Tauri's own schemes; the server sends its own.
fn index_html(app: &AppHandle) -> Option<String> {
    let mut html = String::from_utf8(app.asset_resolver().get("index.html".into())?.bytes).ok()?;
    while let Some(start) = html.find("<meta http-equiv=\"Content-Security-Policy\"") {
        let end = html[start..].find('>').map(|e| start + e + 1)?;
        html.replace_range(start..end, "");
    }
    let at = html.find("<head>").map(|i| i + 6).unwrap_or(0);
    html.insert_str(at, "\n  <script src=\"__web/shim.js\"></script>");
    Some(html)
}

/// The hidden window standing for this browser tab, created on first use.
fn window_of(app: &AppHandle, clients: &Clients, id: &str) -> Result<String> {
    {
        let mut map = clients.lock().unwrap();
        if let Some(c) = map.get_mut(id) {
            c.last = Instant::now();
            return Ok(c.label.clone());
        }
        if map.len() >= MAX_CLIENTS {
            bail!("同时打开的网页太多了（最多 {MAX_CLIENTS} 个），请关掉一些再试");
        }
    }
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    let label = format!("{LABEL_PREFIX}{}", NEXT.fetch_add(1, Ordering::SeqCst));
    // Never while holding the lock: building waits for the main thread,
    // which may be delivering an event to one of our listeners.
    tauri::WebviewWindowBuilder::new(app, &label, tauri::WebviewUrl::External("about:blank".parse()?))
        .title("web")
        .visible(false)
        .focused(false)
        .skip_taskbar(true)
        .build()?;
    let mut map = clients.lock().unwrap();
    if let Some(c) = map.get(id) {
        // Another request of this tab won the race.
        if let Some(w) = app.get_webview_window(&label) {
            let _ = w.destroy();
        }
        return Ok(c.label.clone());
    }
    map.insert(id.into(), Client { label: label.clone(), last: Instant::now(), events: None, listening: HashSet::new(), listeners: vec![] });
    Ok(label)
}

/// Commands that would open something on the server's screen or change the
/// installation. The page replaces the pickers with its own.
fn refused(cmd: &str, req: &Request) -> bool {
    const PREFIXES: &[&str] = &["pick_", "plugin:window|", "plugin:webview|", "plugin:dialog|", "plugin:updater|", "plugin:deep-link|", "plugin:event|listen", "plugin:event|unlisten"];
    const NAMES: &[&str] = &[
        "ssh_pick_key", "motion_pick", "sta_pick_map", "open_folder", "reveal_in_folder", "open_plugin_dir",
        "open_market", "open_link", "open_website", "install_update", "close_pro_window",
    ];
    if PREFIXES.iter().any(|p| cmd.starts_with(p)) || NAMES.contains(&cmd) {
        return true;
    }
    // The page never turns its own service off.
    if cmd == "plugin_call" && req.header("x-plugin") == Some(ID) {
        return true;
    }
    // Without a path it would open a dialog.
    cmd == "membrane_choose" && serde_json::from_slice::<Value>(&req.body).ok().and_then(|v| v.get("path").cloned()).is_none_or(|p| p.is_null())
}

fn invoke(app: &AppHandle, clients: &Clients, id: &str, cmd: String, req: &Request) -> std::result::Result<tauri::ipc::InvokeResponseBody, Value> {
    if cmd.is_empty() || refused(&cmd, req) {
        return Err(json!(format!("网页版里不能用这个功能（{cmd}）")));
    }
    let label = window_of(app, clients, id).map_err(|e| json!(format!("{e:#}")))?;
    let webview = app.get_webview_window(&label).ok_or_else(|| json!("window closed"))?.as_ref().clone();
    let json = req.header("content-type").is_some_and(|t| t.starts_with("application/json"));
    let body = if json {
        tauri::ipc::InvokeBody::Json(if req.body.is_empty() { json!({}) } else { serde_json::from_slice(&req.body).map_err(|e| json!(e.to_string()))? })
    } else {
        tauri::ipc::InvokeBody::Raw(req.body.clone())
    };
    let mut headers = tauri::http::HeaderMap::new();
    for (k, v) in &req.headers {
        let lower = k.to_ascii_lowercase();
        if (lower.starts_with("x-") && !lower.starts_with("x-tmv-")) || lower == "content-type" {
            if let (Ok(k), Ok(v)) = (tauri::http::HeaderName::from_bytes(lower.as_bytes()), tauri::http::HeaderValue::from_str(v)) {
                headers.insert(k, v);
            }
        }
    }
    // The same URL the desktop page has, so the app's ACL treats the call
    // exactly like one from the desktop window.
    let url = if cfg!(windows) { "http://tauri.localhost/" } else { "tauri://localhost/" };
    let request = tauri::webview::InvokeRequest {
        cmd,
        callback: tauri::ipc::CallbackFn(0),
        error: tauri::ipc::CallbackFn(1),
        url: url.parse().unwrap(),
        body,
        headers,
        invoke_key: app.invoke_key().to_string(),
    };
    let (tx, rx) = mpsc::sync_channel(1);
    let posted = app.run_on_main_thread(move || {
        webview.on_message(
            request,
            Box::new(move |_w, _cmd, response, _ok, _err| {
                let _ = tx.send(response);
            }),
        )
    });
    if posted.is_err() {
        return Err(json!("app is closing"));
    }
    match rx.recv() {
        Ok(tauri::ipc::InvokeResponse::Ok(b)) => Ok(b),
        Ok(tauri::ipc::InvokeResponse::Err(e)) => Err(e.0),
        Err(_) => Err(json!("no answer")),
    }
}

fn valid_event(name: &str) -> bool {
    !name.is_empty() && name.len() <= 128 && name.bytes().all(|b| b.is_ascii_alphanumeric() || b"-/:_".contains(&b))
}

/// Forwards one event name to this tab from now on.
fn listen(app: &AppHandle, clients: &Clients, id: &str, name: &str) -> Result<()> {
    if !valid_event(name) {
        bail!("bad event name");
    }
    let label = window_of(app, clients, id)?;
    if clients.lock().unwrap().get(id).is_some_and(|c| c.listening.contains(name)) {
        return Ok(());
    }
    let w = app.get_webview_window(&label).ok_or_else(|| anyhow!("window closed"))?;
    let (event, map, who) = (serde_json::to_string(name)?, clients.clone(), id.to_string());
    let handle = w.listen(name, move |e| {
        let msg = format!("{{\"event\":{event},\"payload\":{}}}", if e.payload().is_empty() { "null" } else { e.payload() });
        if let Some(tx) = map.lock().unwrap().get(&who).and_then(|c| c.events.as_ref()) {
            let _ = tx.send(msg);
        }
    });
    let mut map = clients.lock().unwrap();
    match map.get_mut(id) {
        Some(c) if !c.listening.contains(name) => {
            c.listening.insert(name.to_string());
            c.listeners.push(handle);
        }
        _ => app.unlisten(handle),
    }
    Ok(())
}

/// The tab's event stream (Server-Sent Events). The first message says
/// whether the tab's window is new, so a tab whose window was dropped while
/// it was away (a sleeping laptop) knows to reload.
fn events(out: &mut TcpStream, id: &str, stop: &AtomicBool, clients: &Clients) {
    let Ok(app) = app() else { return };
    let fresh = !clients.lock().unwrap().contains_key(id);
    if let Err(e) = window_of(app, clients, id) {
        let _ = json_reply(out, 503, &json!(format!("{e:#}")));
        return;
    }
    let (tx, rx) = mpsc::channel::<String>();
    if let Some(c) = clients.lock().unwrap().get_mut(id) {
        c.events = Some(tx);
    }
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nX-Accel-Buffering: no\r\nConnection: keep-alive\r\n\r\n";
    let mut ok = out.write_all(head.as_bytes()).is_ok()
        && out.write_all(format!("retry: 2000\ndata: {}\n\n", json!({"hello": true, "fresh": fresh})).as_bytes()).is_ok()
        && out.flush().is_ok();
    while ok && !stop.load(Ordering::SeqCst) {
        let chunk = match rx.recv_timeout(Duration::from_secs(15)) {
            Ok(msg) => format!("data: {msg}\n\n"),
            Err(mpsc::RecvTimeoutError::Timeout) => ": ping\n\n".into(),
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        ok = out.write_all(chunk.as_bytes()).is_ok() && out.flush().is_ok();
    }
    if let Some(c) = clients.lock().unwrap().get_mut(id) {
        c.events = None;
        c.last = Instant::now();
    }
}

/// One folder on the server for the page's file picker.
fn list(path: &str) -> Result<Value> {
    let dir = match path {
        "" | "~" => dirs::home_dir().ok_or_else(|| anyhow!("no home folder"))?,
        p if p.starts_with("~/") => dirs::home_dir().ok_or_else(|| anyhow!("no home folder"))?.join(&p[2..]),
        p => PathBuf::from(p),
    };
    if !dir.is_absolute() {
        bail!("请填写完整路径");
    }
    let dir = if dir.is_file() { dir.parent().map(Path::to_path_buf).unwrap_or(dir) } else { dir };
    let mut entries = vec![];
    for e in std::fs::read_dir(&dir).with_context(|| format!("打不开 {}", dir.display()))?.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let p = e.path();
        let Ok(meta) = std::fs::metadata(&p) else { continue };
        if !meta.is_dir() && !meta.is_file() {
            continue;
        }
        entries.push((meta.is_dir(), name, p, meta.len()));
    }
    entries.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| crate::formats::sequence::natural_cmp(&a.1, &b.1)));
    let entries: Vec<Value> = entries
        .into_iter()
        .map(|(d, name, p, size)| {
            json!({"name": name, "path": p.to_string_lossy(), "directory": d,
                   "supported": !d && crate::formats::is_supported(&p), "size": if d { 0 } else { size }})
        })
        .collect();
    Ok(json!({
        "path": dir.to_string_lossy(),
        "parent": dir.parent().map(|p| p.to_string_lossy().into_owned()),
        "home": dirs::home_dir().map(|h| h.to_string_lossy().into_owned()),
        "sep": std::path::MAIN_SEPARATOR.to_string(),
        "entries": entries,
    }))
}

/// Sends a file on the server to the browser (results, exported pictures).
fn download(out: &mut TcpStream, path: &str) -> std::io::Result<()> {
    let p = Path::new(path);
    let Ok(mut file) = std::fs::File::open(p) else { return text(out, 404, "not found") };
    let Ok(meta) = file.metadata() else { return text(out, 404, "not found") };
    if !p.is_absolute() || !meta.is_file() {
        return text(out, 404, "not found");
    }
    let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "download".into());
    let ascii: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || ".-_".contains(c) { c } else { '_' }).collect();
    let encoded: String = name.bytes().map(|b| if b.is_ascii_alphanumeric() || b".-_".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect();
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nCache-Control: no-store\r\n\
         X-Content-Type-Options: nosniff\r\nContent-Disposition: attachment; filename=\"{ascii}\"; filename*=UTF-8''{encoded}\r\nConnection: keep-alive\r\n\r\n",
        meta.len()
    );
    out.write_all(head.as_bytes())?;
    std::io::copy(&mut file, out)?;
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn web_windows_are_recognised() {
        assert!(is_web_window("web-1"));
        assert!(!is_web_window("main"));
        assert!(!is_web_window("w3"));
    }

    #[test]
    fn event_names_are_checked() {
        assert!(valid_event("open-pending"));
        assert!(valid_event("tomo:progress"));
        assert!(!valid_event(""));
        assert!(!valid_event("a b"));
        assert!(!valid_event("x\"y"));
    }

    #[test]
    fn busy_preferred_port_moves_on() {
        let held = TcpListener::bind((Ipv4Addr::UNSPECIFIED, 0)).unwrap();
        let port = held.local_addr().unwrap().port();
        let got = bind(port).unwrap().local_addr().unwrap().port();
        assert_ne!(got, port);
    }

    #[test]
    fn listing_puts_folders_first() {
        let d = tempfile::tempdir().unwrap();
        std::fs::create_dir(d.path().join("b")).unwrap();
        std::fs::write(d.path().join("a.tif"), b"x").unwrap();
        std::fs::write(d.path().join(".hidden"), b"x").unwrap();
        let v = list(&d.path().to_string_lossy()).unwrap();
        let names: Vec<_> = v["entries"].as_array().unwrap().iter().map(|e| e["name"].as_str().unwrap().to_string()).collect();
        assert_eq!(names, ["b", "a.tif"]);
        assert!(list("relative/path").is_err());
    }
}
