//! MCP session state: protocol version negotiation, WritePolicy narrowing via
//! `roots/list`, active request cancel map, server-initiated request correlation,
//! and shared `JobStore`.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};

use anyhow::Result;
use serde_json::{json, Value};

use super::McpOptions;
use crate::artifacts::WritePolicy;
use crate::contract::Profile;
use crate::jobs::JobStore;

pub const SUPPORTED_VERSIONS: [&str; 3] = ["2025-06-18", "2025-03-26", "2024-11-05"];
pub const LATEST_PROTOCOL_VERSION: &str = "2025-06-18";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProtocolRev {
    V2024_11_05,
    V2025_03_26,
    V2025_06_18,
}

impl ProtocolRev {
    pub fn negotiate(client_version: Option<&str>) -> Self {
        match client_version {
            Some("2024-11-05") => Self::V2024_11_05,
            Some("2025-03-26") => Self::V2025_03_26,
            Some("2025-06-18") => Self::V2025_06_18,
            // Per MCP spec: unsupported client version falls back to server's LATEST supported version!
            _ => Self::V2025_06_18,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::V2024_11_05 => "2024-11-05",
            Self::V2025_03_26 => "2025-03-26",
            Self::V2025_06_18 => "2025-06-18",
        }
    }

    /// JSON-RPC batch arrays are allowed ONLY in `2025-03-26` (removed in `2025-06-18`!).
    pub fn allows_batch(self) -> bool {
        self == Self::V2025_03_26
    }

    /// `structuredContent` on tool results was introduced in `2025-06-18` (omitted in earlier revisions!).
    pub fn supports_structured_content(self) -> bool {
        self == Self::V2025_06_18
    }
}

/// Shared concurrent state for one MCP stdio session.
pub struct Session {
    pub opts: McpOptions,
    pub rev: Mutex<ProtocolRev>,
    pub policy: Mutex<WritePolicy>,
    pub jobs: JobStore,
    pub client_supports_roots: AtomicBool,
    /// Maps JSON-RPC request ID string -> cancel flag for active requests.
    pub active_cancels: Mutex<HashMap<String, Arc<AtomicBool>>>,
    /// Maps server-initiated request ID string -> response channel (for `roots/list` etc.).
    pub pending_client_resps: Mutex<HashMap<String, mpsc::Sender<Value>>>,
    /// Subscribed resource URIs (`resources/subscribe`).
    pub subscriptions: Mutex<HashSet<String>>,
    pub next_server_req_id: AtomicU64,
    pub out_tx: mpsc::Sender<Value>,
}

impl Session {
    pub fn new(opts: McpOptions, out_tx: mpsc::Sender<Value>) -> Result<Arc<Self>> {
        let policy = opts.build_policy()?;
        let jobs = JobStore::new(policy.state_dir())?;
        Ok(Arc::new(Self {
            opts,
            rev: Mutex::new(ProtocolRev::V2025_06_18),
            policy: Mutex::new(policy),
            jobs,
            client_supports_roots: AtomicBool::new(false),
            active_cancels: Mutex::new(HashMap::new()),
            pending_client_resps: Mutex::new(HashMap::new()),
            subscriptions: Mutex::new(HashSet::new()),
            next_server_req_id: AtomicU64::new(1),
            out_tx,
        }))
    }

    pub fn profile(&self) -> Profile {
        self.opts.profile
    }

    pub fn protocol_rev(&self) -> ProtocolRev {
        *self.rev.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn set_protocol_rev(&self, r: ProtocolRev) {
        *self.rev.lock().unwrap_or_else(|e| e.into_inner()) = r;
    }

    pub fn policy_snapshot(&self) -> WritePolicy {
        self.policy.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn id_key(id: &Value) -> String {
        match id {
            Value::String(s) => format!("s:{s}"),
            Value::Number(n) => format!("n:{n}"),
            other => other.to_string(),
        }
    }

    pub fn register_active(&self, id: &Value) -> Arc<AtomicBool> {
        let flag = Arc::new(AtomicBool::new(false));
        self.active_cancels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(Self::id_key(id), flag.clone());
        flag
    }

    pub fn unregister_active(&self, id: &Value) {
        self.active_cancels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&Self::id_key(id));
    }

    pub fn cancel_request(&self, id: &Value) -> bool {
        if let Some(flag) = self
            .active_cancels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&Self::id_key(id))
        {
            flag.store(true, Ordering::SeqCst);
            true
        } else {
            false
        }
    }

    /// Resolves a client response (message with `id` and `result`/`error`, no `method`)
    /// for a server-initiated request like `roots/list`.
    pub fn deliver_client_response(&self, msg: &Value) -> bool {
        let Some(id) = msg.get("id") else {
            return false;
        };
        let key = Self::id_key(id);
        let sender = self
            .pending_client_resps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
        if let Some(tx) = sender {
            let _ = tx.send(msg.clone());
            true
        } else {
            // Even if no caller is waiting synchronously, apply `roots` array if present!
            if let Some(roots) = msg.get("result").and_then(|r| r.get("roots")).and_then(Value::as_array) {
                self.apply_client_roots_json(roots);
            }
            true
        }
    }

    /// Sends a server-initiated `roots/list` request if the client advertised `roots` capability.
    pub fn request_client_roots_async(&self) {
        if !self.client_supports_roots.load(Ordering::SeqCst) {
            return;
        }
        let req_num = self.next_server_req_id.fetch_add(1, Ordering::Relaxed);
        let id = json!(format!("srv-roots-{req_num}"));
        let _ = self.out_tx.send(json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "roots/list",
            "params": {}
        }));
    }

    pub fn apply_client_roots_json(&self, roots: &[Value]) {
        let paths: Vec<PathBuf> = roots
            .iter()
            .filter_map(|r| r.get("uri").and_then(Value::as_str))
            .filter_map(|u| u.strip_prefix("file://"))
            .map(PathBuf::from)
            .collect();
        if !paths.is_empty() {
            self.policy
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .narrow_with_client_roots(&paths);
        }
    }

    /// Emits an MCP `notifications/progress` notification.
    pub fn send_progress(&self, token: &Value, progress: u64, total: Option<u64>, message: Option<&str>) {
        let mut params = json!({
            "progressToken": token,
            "progress": progress,
        });
        if let Some(t) = total {
            params["total"] = json!(t);
        }
        if let Some(m) = message {
            params["message"] = json!(m);
        }
        let _ = self.out_tx.send(json!({
            "jsonrpc": "2.0",
            "method": "notifications/progress",
            "params": params
        }));
    }

    /// Emits an MCP `notifications/message` advisory (e.g. when detaching from `tmv_job(wait)`).
    pub fn send_log_message(&self, level: &str, message: &str) {
        let _ = self.out_tx.send(json!({
            "jsonrpc": "2.0",
            "method": "notifications/message",
            "params": {
                "level": level,
                "logger": "tmv",
                "data": message
            }
        }));
    }
}
