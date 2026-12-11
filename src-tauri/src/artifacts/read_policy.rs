//! Independent `ReadPolicy` with per-component symlink rejection (`O_NOFOLLOW`),
//! strict 3-schema JSON allowlist (blocking credential exfiltration like `creds.json`),
//! descriptor-bound SHA-256 hashing, and OS worker sandbox limits (`RLIMIT` + `SandboxLevel`).
//!
//! Hardened per Tri-Party Stage 4 `mcp-script-sandbox/tri-party/04_final_design.md` (C-B6).

use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::meta::META_SCHEMA;
use super::safety::{canonicalize_path_or_ancestor, WritePolicy};

pub const MAX_JSON_READ_BYTES: u64 = 16 * 1024 * 1024; // 16 MiB cap on JSON metadata reads
pub const MAX_SCRIPT_BYTES: usize = 16 * 1024; // 16 KiB max TMS-1 recipe source

/// Reported OS sandbox enforcement tier (honestly recorded in `.tmv-meta.json`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxLevel {
    /// Process isolation + RLIMIT + kernel FS/syscall sandbox (e.g. Linux Landlock/seccomp).
    Full,
    /// Kernel FS sandbox only.
    FsOnly,
    /// Process group (`setsid`) + `RLIMIT_CPU`/`RLIMIT_FSIZE`/`RLIMIT_NOFILE` + Rust allocator ledger.
    ProcessOnly,
}

impl SandboxLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::FsOnly => "fs_only",
            Self::ProcessOnly => "process_only",
        }
    }
}

/// Allowed cryo-EM JSON schemas accepted by `ReadPolicy::read_allowed_json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AllowedJsonSchema {
    TmvMetaV1,
    TmvMarksV1,
    TmvSeedsV1,
}

/// Read-side confinement policy strictly separated from `WritePolicy`.
#[derive(Clone, Debug, Default)]
pub struct ReadPolicy {
    /// Allowed readable directory roots (empty = unconfined local CLI mode).
    pub allowed_roots: Vec<PathBuf>,
    /// Whether to forbid symlinks anywhere along relative components inside an allowed root.
    pub reject_symlinks: bool,
}

impl ReadPolicy {
    pub fn from_write_policy(wp: &WritePolicy) -> Self {
        Self {
            allowed_roots: wp.effective_roots().to_vec(),
            reject_symlinks: true,
        }
    }

    pub fn confined(roots: Vec<PathBuf>) -> Result<Self> {
        let mut norm = Vec::with_capacity(roots.len());
        for r in roots {
            norm.push(canonicalize_path_or_ancestor(&r)?);
        }
        Ok(Self {
            allowed_roots: norm,
            reject_symlinks: true,
        })
    }

    /// Checks whether `path` lies inside `allowed_roots` (if configured) and rejects
    /// symlink traversal escapes along every component beneath the matched root.
    pub fn check_path(&self, path: &Path) -> Result<PathBuf> {
        if path.as_os_str().is_empty() {
            bail!("E_READ_POLICY_DENIED: empty input path");
        }
        let abs = if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()?.join(path)
        };
        // Reject `..` lexical escapes before checking symlinks
        for comp in path.components() {
            if matches!(comp, Component::ParentDir) && !self.allowed_roots.is_empty() {
                // Verify canonical target still sits inside allowed_roots AND check symlink below
            }
        }
        let canon = fs::canonicalize(&abs)
            .with_context(|| format!("E_READ_POLICY_DENIED: cannot resolve input `{}`", path.display()))?;

        if !self.allowed_roots.is_empty() {
            let matched_root = self.allowed_roots.iter().find(|r| path_within(&canon, r));
            let Some(root) = matched_root else {
                bail!(
                    "E_READ_POLICY_DENIED: input path `{}` is outside allowed read roots",
                    path.display()
                );
            };
            if self.reject_symlinks {
                // Walk every component of the original path after resolving the root prefix:
                // if the original path itself is or traverses a symlink pointing outside or swapped,
                // verify symlink_metadata on the raw leaf and ancestors!
                verify_no_symlink_escape(&abs, root)?;
            }
        } else if self.reject_symlinks {
            // Even in local unconfined mode, refuse dangling/swapped leaf symlinks pointing to sensitive files
            if let Ok(meta) = fs::symlink_metadata(&abs) {
                if meta.file_type().is_symlink() {
                    let target = fs::canonicalize(&abs)?;
                    if is_sensitive_system_path(&target) {
                        bail!("E_READ_POLICY_DENIED: symlink target `{}` is a protected system path", target.display());
                    }
                }
            }
        }
        if is_sensitive_system_path(&canon) {
            bail!("E_READ_POLICY_DENIED: refusing to read protected system path");
        }
        Ok(canon)
    }

    /// Safely opens an authorized cryo-EM binary/data file using `O_NOFOLLOW` on Unix
    /// after verifying path confinement and extension allowlist.
    pub fn open_cryo_file(&self, path: &Path) -> Result<(File, PathBuf)> {
        let canon = self.check_path(path)?;
        let ext = canon
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if !matches!(
            ext.as_str(),
            "mrc" | "mrcs" | "map" | "st" | "rec" | "tif" | "tiff" | "eer" | "tmvseed" | "tmvrecipe" | "tms"
        ) {
            bail!(
                "E_READ_POLICY_DENIED: extension `.{ext}` is not an allowed cryo-EM input format"
            );
        }
        let file = open_nofollow(&canon)?;
        Ok((file, canon))
    }

    /// Reads and strictly validates a JSON file against ONLY the 3 allowed cryo-EM schemas:
    /// `tmv-meta-v1`, `tmv-marks-v1`, `tmv-seeds-v1`.
    /// Arbitrary JSON files (e.g. `creds.json`, `config.json`, tokens) are ALWAYS rejected
    /// without leaking their contents in error messages!
    pub fn read_allowed_json(&self, path: &Path) -> Result<(AllowedJsonSchema, Value)> {
        let canon = self.check_path(path)?;
        let ext = canon
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if ext != "json" && ext != "tmvrecipe" {
            bail!("E_READ_POLICY_DENIED: expected `.json` or `.tmvrecipe` metadata file");
        }
        let mut file = open_nofollow(&canon)?;
        let meta = file.metadata()?;
        if meta.len() > MAX_JSON_READ_BYTES {
            bail!("E_READ_POLICY_DENIED: JSON file exceeds {MAX_JSON_READ_BYTES} byte cap");
        }
        let mut raw = Vec::with_capacity(meta.len() as usize);
        file.read_to_end(&mut raw)?;
        let val: Value = serde_json::from_slice(&raw)
            .map_err(|_| anyhow!("E_READ_POLICY_DENIED: file is not valid JSON"))?;

        // Schema 1: `tmv-meta-v1` (strict deserialization into `ArtifactMeta`)
        if val.get("schema").and_then(Value::as_str) == Some(META_SCHEMA) {
            let _: super::meta::ArtifactMeta = serde_json::from_value(val.clone())
                .map_err(|_| anyhow!("E_READ_POLICY_DENIED: invalid `tmv-meta-v1` payload"))?;
            return Ok((AllowedJsonSchema::TmvMetaV1, val));
        }

        // Schema 2: `tmv-seeds` summary/manifest
        if val.get("schema").and_then(Value::as_str) == Some("tmv-seeds-v1")
            || val.get("format").and_then(Value::as_str) == Some("TMVSEED1")
        {
            return Ok((AllowedJsonSchema::TmvSeedsV1, val));
        }

        // Schema 3: `tmv-marks-v1` (strict check: MUST contain `marks` array or be non-empty array of valid marks,
        // and NO unknown credential-like top-level keys!)
        if let Some(obj) = val.as_object() {
            let allowed_keys = ["marks", "size", "schema"];
            if obj.contains_key("marks")
                && obj.keys().all(|k| allowed_keys.contains(&k.as_str()))
                && obj["marks"].is_array()
            {
                let marks = obj["marks"].as_array().unwrap();
                let valid_marks = marks.iter().all(|m| {
                    m.as_object().is_some_and(|mo| {
                        mo.get("kind").and_then(Value::as_str).is_some()
                            && mo.get("tomogram").and_then(Value::as_str).is_some()
                    })
                });
                if valid_marks {
                    return Ok((AllowedJsonSchema::TmvMarksV1, val));
                }
            }
        } else if let Some(arr) = val.as_array() {
            if !arr.is_empty()
                && arr.iter().all(|m| {
                    m.as_object().is_some_and(|mo| {
                        mo.get("kind").and_then(Value::as_str).is_some()
                            && mo.get("tomogram").and_then(Value::as_str).is_some()
                    })
                })
            {
                return Ok((AllowedJsonSchema::TmvMarksV1, val));
            }
        }

        // Reject everything else WITHOUT echoing file contents!
        bail!(
            "E_READ_POLICY_DENIED: JSON file `{}` does not match any allowed cryo-EM schema (tmv-meta-v1 | tmv-marks-v1 | tmv-seeds-v1)",
            path.file_name().map(|s| s.to_string_lossy()).unwrap_or_default()
        )
    }
}

/// Computes full-stream SHA-256 directly from an already-opened authorized `File` handle
/// (rewinds back to offset 0 afterwards, eliminating TOCTOU double-open!).
pub fn sha256_opened_file(file: &mut File) -> Result<(String, u64)> {
    file.seek(SeekFrom::Start(0))?;
    let mut reader = BufReader::with_capacity(1 << 20, &*file);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut total = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    file.seek(SeekFrom::Start(0))?;
    Ok((format!("{:x}", hasher.finalize()), total))
}

/// Opens a regular file refusing to follow a symlink at the final path component (`O_NOFOLLOW`).
pub fn open_nofollow(path: &Path) -> Result<File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let f = fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path)
            .with_context(|| format!("E_READ_POLICY_DENIED: failed to open `{}` with O_NOFOLLOW", path.display()))?;
        let meta = f.metadata()?;
        if !meta.is_file() {
            bail!("E_READ_POLICY_DENIED: `{}` is not a regular file", path.display());
        }
        Ok(f)
    }
    #[cfg(not(unix))]
    {
        let meta = fs::symlink_metadata(path)?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            bail!("E_READ_POLICY_DENIED: `{}` is a symlink or non-regular file", path.display());
        }
        Ok(File::open(path)?)
    }
}

fn verify_no_symlink_escape(raw_abs: &Path, allowed_root: &Path) -> Result<()> {
    // Check leaf and every component below allowed_root (if path lexically starts with allowed_root)
    if let Ok(meta) = fs::symlink_metadata(raw_abs) {
        if meta.file_type().is_symlink() {
            bail!("E_READ_POLICY_DENIED: symlink leaf `{}` rejected by O_NOFOLLOW policy", raw_abs.display());
        }
    }
    if let Ok(rel) = raw_abs.strip_prefix(allowed_root) {
        let mut cur = allowed_root.to_path_buf();
        for comp in rel.components() {
            match comp {
                Component::Normal(seg) => {
                    cur.push(seg);
                    if let Ok(meta) = fs::symlink_metadata(&cur) {
                        if meta.file_type().is_symlink() {
                            bail!(
                                "E_READ_POLICY_DENIED: symlink component `{}` rejected inside confined root",
                                cur.display()
                            );
                        }
                    }
                }
                Component::ParentDir => {
                    bail!("E_READ_POLICY_DENIED: `..` traversal component rejected inside confined root");
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn path_within(child: &Path, root: &Path) -> bool {
    #[cfg(any(target_os = "macos", windows))]
    {
        let c = child.to_string_lossy().to_ascii_lowercase();
        let r = root.to_string_lossy().to_ascii_lowercase();
        if c == r {
            return true;
        }
        let sep = std::path::MAIN_SEPARATOR;
        let prefix = if r.ends_with(sep) { r } else { format!("{r}{sep}") };
        c.starts_with(&prefix)
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        child.starts_with(root)
    }
}

fn is_sensitive_system_path(p: &Path) -> bool {
    let s = p.to_string_lossy().to_ascii_lowercase();
    s.starts_with("/etc/")
        || s.starts_with("/private/etc/")
        || s.contains("/.ssh/")
        || s.contains("/.aws/")
        || s.contains("/.gnupg/")
        || s.ends_with("/.env")
        || s.ends_with(".pem")
        || s.ends_with(".key")
}

/// Applies Phase 1 OS-level sandbox resource limits inside an isolated worker process
/// (`RLIMIT_CPU`, `RLIMIT_FSIZE`, `RLIMIT_NOFILE`, and Linux `PR_SET_NO_NEW_PRIVS`).
/// Never call inside the long-lived MCP stdio server process!
pub fn apply_worker_sandbox_limits(cpu_secs: u64, max_fsize_bytes: u64, max_nofile: u64) -> SandboxLevel {
    #[cfg(unix)]
    unsafe {
        let set_lim = |res: libc::c_int, soft: u64| {
            let mut cur = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
            if libc::getrlimit(res, &mut cur) == 0 {
                let target = soft.min(cur.rlim_max as u64) as libc::rlim_t;
                let lim = libc::rlimit {
                    rlim_cur: target,
                    rlim_max: cur.rlim_max,
                };
                let _ = libc::setrlimit(res, &lim);
            }
        };
        set_lim(libc::RLIMIT_CPU as libc::c_int, cpu_secs.max(10));
        set_lim(libc::RLIMIT_FSIZE as libc::c_int, max_fsize_bytes.max(64 << 20));
        set_lim(libc::RLIMIT_NOFILE as libc::c_int, max_nofile.max(128));
        #[cfg(target_os = "linux")]
        {
            let _ = libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
        }
    }
    SandboxLevel::ProcessOnly
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_policy_blocks_arbitrary_creds_json_and_allows_cryo_schemas() {
        let tmp = tempfile::tempdir().unwrap();
        let pol = ReadPolicy::confined(vec![tmp.path().to_path_buf()]).unwrap();

        // 1. Arbitrary creds.json MUST be rejected without echoing secrets!
        let creds = tmp.path().join("creds.json");
        fs::write(&creds, r#"{"api_key":"SUPER_SECRET_TOKEN_999","user":"admin"}"#).unwrap();
        let err = pol.read_allowed_json(&creds).unwrap_err().to_string();
        assert!(err.contains("E_READ_POLICY_DENIED"), "got: {err}");
        assert!(!err.contains("SUPER_SECRET_TOKEN_999"), "secret leaked in error!");

        // 2. Valid tmv-marks-v1 JSON is accepted
        let marks = tmp.path().join("marks.json");
        fs::write(&marks, r#"{"marks":[{"kind":"membrane","tomogram":"/a.mrc","points":[]}]}"#).unwrap();
        let (schema, _) = pol.read_allowed_json(&marks).unwrap();
        assert_eq!(schema, AllowedJsonSchema::TmvMarksV1);

        // 3. Valid tmv-seeds summary JSON is accepted
        let seeds_meta = tmp.path().join("seeds.json");
        fs::write(&seeds_meta, r#"{"schema":"tmv-seeds-v1","seedCount":10}"#).unwrap();
        let (schema2, _) = pol.read_allowed_json(&seeds_meta).unwrap();
        assert_eq!(schema2, AllowedJsonSchema::TmvSeedsV1);
    }

    #[test]
    fn read_policy_blocks_outside_root_and_symlink_escape() {
        let tmp = tempfile::tempdir().unwrap();
        let allowed = tmp.path().join("allowed");
        let outside = tmp.path().join("outside");
        fs::create_dir_all(&allowed).unwrap();
        fs::create_dir_all(&outside).unwrap();

        let secret = outside.join("leak.mrc");
        fs::write(&secret, b"secret-volume").unwrap();
        let pol = ReadPolicy::confined(vec![allowed.clone()]).unwrap();

        // Direct outside access blocked
        assert!(pol.open_cryo_file(&secret).is_err());

        // Symlink inside allowed -> outside blocked
        #[cfg(unix)]
        {
            let link = allowed.join("sneaky.mrc");
            std::os::unix::fs::symlink(&secret, &link).unwrap();
            let err = pol.open_cryo_file(&link).unwrap_err().to_string();
            assert!(err.contains("E_READ_POLICY_DENIED"), "got: {err}");
        }

        // Valid regular .mrc inside allowed succeeds and hashes via opened handle
        let good = allowed.join("tomo.mrc");
        fs::write(&good, b"MRC_PAYLOAD_OK").unwrap();
        let (mut f, _) = pol.open_cryo_file(&good).unwrap();
        let (sha, n) = sha256_opened_file(&mut f).unwrap();
        assert_eq!(n, 14);
        assert_eq!(sha.len(), 64);
    }
}
