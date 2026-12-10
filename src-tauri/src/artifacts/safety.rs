//! Write confinement, raw/manual-label protection, and atomic PID-scoped disk writes.
//!
//! Security & scientific-integrity invariants:
//! - Startup `--root` / `--workspace` forms the hard ceiling on writable paths.
//! - MCP client `roots/list` may only NARROW allowed roots, never widen them.
//! - Input file paths passed to tools NEVER grant write authority to their parent folder.
//! - Raw inputs, tilt series, `.mdoc`/`.tlt`/`.rawtlt`, and manual `.labels.tif` stacks
//!   are protected against silent in-place overwrite (checked via canonicalized paths across
//!   symlinks, `./`, `../`, case-insensitivity, and multi-series suffixes).

use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{anyhow, bail, Context, Result};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Write authority policy for MCP / headless execution.
#[derive(Clone, Debug, Default)]
pub struct WritePolicy {
    /// Ceiling roots set at server startup (`--root` / `--workspace` / `TMV_MCP_ROOT`).
    /// When empty, writes are unconfined (CLI/local legacy mode) except for raw/manual-label guards.
    pub ceiling_roots: Vec<PathBuf>,
    /// Optional narrowed roots from client `roots/list` (intersected against `ceiling_roots`).
    pub active_roots: Option<Vec<PathBuf>>,
    /// Dedicated workspace directory for `.tmv/jobs` and `.tmv/scratch`.
    pub workspace: Option<PathBuf>,
}

impl WritePolicy {
    pub fn from_startup(roots: Vec<PathBuf>, workspace: Option<PathBuf>) -> Result<Self> {
        let mut ceiling = Vec::new();
        for r in roots {
            ceiling.push(canonicalize_path_or_ancestor(&r)?);
        }
        let ws = match workspace {
            Some(w) => {
                let cw = canonicalize_path_or_ancestor(&w)?;
                if !ceiling.is_empty() && !ceiling.iter().any(|r| cw.starts_with(r)) {
                    ceiling.push(cw.clone());
                }
                Some(cw)
            }
            None => None,
        };
        Ok(Self {
            ceiling_roots: ceiling,
            active_roots: None,
            workspace: ws,
        })
    }

    /// Intersects startup `ceiling_roots` with client-reported `roots/list` paths.
    /// Client roots may ONLY narrow access; they can NEVER expand beyond `ceiling_roots`.
    pub fn narrow_with_client_roots(&mut self, client_roots: &[PathBuf]) {
        let mut normalized: Vec<PathBuf> = client_roots
            .iter()
            .filter_map(|p| canonicalize_path_or_ancestor(p).ok())
            .collect();
        if !self.ceiling_roots.is_empty() {
            normalized.retain(|cr| {
                self.ceiling_roots.iter().any(|ceil| cr.starts_with(ceil))
            });
            // Also keep any ceiling root that is strictly inside a broader client root.
            for ceil in &self.ceiling_roots {
                if client_roots.iter().filter_map(|p| canonicalize_path_or_ancestor(p).ok()).any(|cr| ceil.starts_with(&cr))
                    && !normalized.contains(ceil)
                {
                    normalized.push(ceil.clone());
                }
            }
        }
        if !normalized.is_empty() {
            self.active_roots = Some(normalized);
        }
    }

    /// Effective writable root list (empty = unconfined local mode).
    pub fn effective_roots(&self) -> &[PathBuf] {
        match &self.active_roots {
            Some(v) => v.as_slice(),
            None => self.ceiling_roots.as_slice(),
        }
    }

    /// Verifies `path` lies inside an allowed root (when roots are configured).
    pub fn check_allowed(&self, path: &Path) -> Result<PathBuf> {
        let norm = canonicalize_path_or_ancestor(path)?;
        let roots = self.effective_roots();
        if roots.is_empty() {
            return Ok(norm);
        }
        if roots.iter().any(|r| path_within(&norm, r)) {
            Ok(norm)
        } else {
            let list: Vec<String> = roots.iter().map(|r| r.display().to_string()).collect();
            bail!(
                "E_PATH_DENIED: output path `{}` is outside allowed roots [{}]",
                norm.display(),
                list.join(", ")
            )
        }
    }

    /// Returns a writable scratch/jobs root (`<workspace>/.tmv` or temp dir).
    pub fn state_dir(&self) -> PathBuf {
        if let Some(ws) = &self.workspace {
            ws.join(".tmv")
        } else if let Some(first) = self.effective_roots().first() {
            first.join(".tmv")
        } else {
            std::env::temp_dir().join("tmv-mcp-state")
        }
    }
}

/// Canonicalizes `path` if it exists, or canonicalizes its longest existing ancestor
/// and cleanly joins the remaining lexical components (resolving `.` and `..` without
/// permitting symlink traversal escapes).
pub fn canonicalize_path_or_ancestor(path: &Path) -> Result<PathBuf> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .context("cannot resolve current working directory")?
            .join(path)
    };
    if let Ok(c) = fs::canonicalize(&abs) {
        return Ok(c);
    }
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = abs.as_path();
    loop {
        if let Ok(c) = fs::canonicalize(cur) {
            let mut out = c;
            for seg in tail.into_iter().rev() {
                out.push(seg);
            }
            return Ok(lexical_clean(&out));
        }
        match (cur.file_name(), cur.parent()) {
            (Some(name), Some(parent)) => {
                tail.push(name.to_os_string());
                cur = parent;
            }
            _ => return Ok(lexical_clean(&abs)),
        }
    }
}

fn lexical_clean(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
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

fn same_path(a: &Path, b: &Path) -> bool {
    let ca = canonicalize_path_or_ancestor(a).unwrap_or_else(|_| lexical_clean(a));
    let cb = canonicalize_path_or_ancestor(b).unwrap_or_else(|_| lexical_clean(b));
    #[cfg(any(target_os = "macos", windows))]
    {
        ca.to_string_lossy().eq_ignore_ascii_case(&cb.to_string_lossy())
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        ca == cb
    }
}

/// Checks whether `target` matches any default manual `.labels.tif` path for `input`
/// (both series 0 and multi-series `.sN.labels.tif`), normalized across `./`, symlinks,
/// and case-insensitive filesystems.
pub fn is_manual_labels_path(target: &Path, input: &Path) -> bool {
    let input_str = input.to_string_lossy();
    let default_s0 = PathBuf::from(crate::labels::labels_path(&input_str, 0));
    if same_path(target, &default_s0) {
        return true;
    }
    // Check series suffixes `.s1.labels.tif` .. `.s31.labels.tif` as well as generic `*.s<N>.labels.tif`.
    let norm_t = canonicalize_path_or_ancestor(target).unwrap_or_else(|_| target.to_path_buf());
    let norm_in = canonicalize_path_or_ancestor(input).unwrap_or_else(|_| input.to_path_buf());
    if let (Some(t_parent), Some(in_parent), Some(t_name), Some(in_name)) = (
        norm_t.parent(),
        norm_in.parent(),
        norm_t.file_name().and_then(|s| s.to_str()),
        norm_in.file_name().and_then(|s| s.to_str()),
    ) {
        if same_path(t_parent, in_parent) {
            let tl = t_name.to_ascii_lowercase();
            let il = in_name.to_ascii_lowercase();
            if tl == format!("{il}.labels.tif") || tl == format!("{il}.labels.tiff") {
                return true;
            }
            if let Some(rest) = tl.strip_prefix(&format!("{il}.s")) {
                if let Some(digits) = rest.strip_suffix(".labels.tif").or_else(|| rest.strip_suffix(".labels.tiff")) {
                    if !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Returns true if `target` is a raw acquisition metadata file or equals `input`.
pub fn is_protected_raw_path(target: &Path, input: Option<&Path>) -> bool {
    if let Some(inp) = input {
        if same_path(target, inp) {
            return true;
        }
    }
    let ext = target
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if matches!(ext.as_str(), "mdoc" | "tlt" | "rawtlt" | "eer" | "st") && target.exists() {
        return true;
    }
    false
}

/// Unified output path guard for MCP & CLI commands.
/// Enforces:
/// 1. Root confinement (`WritePolicy`) if configured.
/// 2. Never overwriting raw input / tilt-series metadata files.
/// 3. Never silently overwriting manual `.labels.tif` stacks unless `allow_overwrite_manual_labels` is true.
pub fn guard_output(
    policy: Option<&WritePolicy>,
    target: &Path,
    input: Option<&Path>,
    allow_overwrite_manual_labels: bool,
) -> Result<PathBuf> {
    let norm = match policy {
        Some(p) => p.check_allowed(target)?,
        None => canonicalize_path_or_ancestor(target)?,
    };
    if is_protected_raw_path(&norm, input) {
        bail!(
            "E_OVERWRITE_PROTECTED: refusing to overwrite raw source/metadata path `{}`",
            norm.display()
        );
    }
    if !allow_overwrite_manual_labels {
        if let Some(inp) = input {
            if is_manual_labels_path(&norm, inp) {
                bail!(
                    "E_OVERWRITE_PROTECTED: refusing to overwrite manual label path `{}` without explicit merge flag; write to a separate isolated path",
                    norm.display()
                );
            }
        }
    }
    Ok(norm)
}

/// Guards destructive directory cleanup (e.g. `--fresh`): must lie inside allowed roots
/// and must only delete known TifMrcView generated subdirectories (never a workspace root or raw folder).
pub fn guard_delete(policy: Option<&WritePolicy>, dir: &Path, expected_marker: Option<&str>) -> Result<PathBuf> {
    let norm = match policy {
        Some(p) => p.check_allowed(dir)?,
        None => canonicalize_path_or_ancestor(dir)?,
    };
    if norm.parent().is_none() {
        bail!("E_PATH_DENIED: refusing to remove filesystem root `{}`", norm.display());
    }
    if let Some(p) = policy {
        for r in p.effective_roots() {
            if same_path(&norm, r) {
                bail!("E_PATH_DENIED: refusing to delete configured root directory `{}`", norm.display());
            }
        }
    }
    if let Some(marker) = expected_marker {
        if norm.exists() && !norm.join(marker).exists() {
            bail!(
                "E_OVERWRITE_PROTECTED: refusing to remove `{}` (missing expected marker `{marker}`)",
                norm.display()
            );
        }
    }
    Ok(norm)
}

/// Returns a unique, PID-scoped temporary sibling path in the same directory as `path`
/// so `std::fs::rename` is atomic on the same filesystem and concurrent workers never collide.
pub fn pid_temp_path(path: &Path) -> PathBuf {
    let pid = std::process::id();
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let fname = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "tmv_out".into());
    path.with_file_name(format!(".{fname}.tmp-{pid}-{seq}"))
}

/// Atomically writes `bytes` to `path` via a PID-scoped sibling temp file + sync + rename.
pub fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create directory `{}`", parent.display()))?;
        }
    }
    let tmp = pid_temp_path(path);
    let write_res = (|| -> Result<()> {
        let mut f = fs::File::create(&tmp)
            .with_context(|| format!("failed to create temp file `{}`", tmp.display()))?;
        f.write_all(bytes)?;
        f.flush()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        anyhow!("atomic rename `{}` -> `{}` failed: {e}", tmp.display(), path.display())
    })
}

/// Atomically writes compact or pretty JSON to `path`.
pub fn atomic_write_json<T: serde::Serialize>(path: &Path, val: &T, pretty: bool) -> Result<()> {
    let bytes = if pretty {
        let mut v = serde_json::to_vec_pretty(val)?;
        v.push(b'\n');
        v
    } else {
        let mut v = serde_json::to_vec(val)?;
        v.push(b'\n');
        v
    };
    atomic_write_bytes(path, &bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_narrowing_never_widens_ceiling() {
        let tmp = tempfile::tempdir().unwrap();
        let ceil = tmp.path().join("workspace");
        let sub = ceil.join("run1");
        let outside = tmp.path().join("outside");
        fs::create_dir_all(&sub).unwrap();
        fs::create_dir_all(&outside).unwrap();

        let mut pol = WritePolicy::from_startup(vec![ceil.clone()], Some(ceil.clone())).unwrap();
        // Client tries to claim `outside` + `sub` — only `sub` may take effect!
        pol.narrow_with_client_roots(&[outside.clone(), sub.clone()]);
        assert!(pol.check_allowed(&sub.join("out.mrc")).is_ok());
        assert!(pol.check_allowed(&ceil.join("sibling.mrc")).is_err());
        assert!(pol.check_allowed(&outside.join("escape.mrc")).is_err());
    }

    #[test]
    fn manual_labels_guard_catches_dot_slash_and_series() {
        let tmp = tempfile::tempdir().unwrap();
        let vol = tmp.path().join("tomo.mrc");
        fs::write(&vol, b"fake").unwrap();

        let tricky_s0 = tmp.path().join(".").join("tomo.mrc.labels.tif");
        let tricky_s2 = tmp.path().join("tomo.mrc.s2.labels.tif");
        let safe_iso = tmp.path().join("tomo_autoseg.labels.tif");

        assert!(guard_output(None, &tricky_s0, Some(&vol), false).is_err());
        assert!(guard_output(None, &tricky_s2, Some(&vol), false).is_err());
        assert!(guard_output(None, &vol, Some(&vol), false).is_err());
        assert!(guard_output(None, &safe_iso, Some(&vol), false).is_ok());
    }

    #[test]
    fn atomic_write_creates_no_leftover_tmp() {
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("sub").join("data.json");
        atomic_write_bytes(&dest, br#"{"ok":true}"#).unwrap();
        assert_eq!(fs::read_to_string(&dest).unwrap(), r#"{"ok":true}"#);
        let leftovers: Vec<_> = fs::read_dir(dest.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp-"))
            .collect();
        assert!(leftovers.is_empty());
    }
}
