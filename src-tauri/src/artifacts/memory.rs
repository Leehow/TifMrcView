//! Unified-memory-aware system budget & cross-process reservation accounting.
//!
//! Fixes the Apple Silicon unified-memory double-counting hazard: on macOS unified
//! memory, CPU RAM + GPU VRAM share ONE physical pool (`ram_bytes`), so we NEVER add
//! `0.65 * RAM + 0.75 * VRAM`. Also reserves headless Chromium headroom when WebGL2
//! rendering is planned, and tracks live worker reservations via a locked ledger file.

use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

/// Detected physical memory topology.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SystemMemory {
    pub total_ram_bytes: u64,
    pub unified_memory: bool,
    pub gpu_vram_bytes: Option<u64>,
    /// Safe single-pool ceiling for combined CPU+GPU allocations on unified systems,
    /// or CPU RAM ceiling on discrete systems.
    pub safe_host_budget_bytes: u64,
    /// Safe GPU VRAM ceiling (equals `safe_host_budget_bytes` when `unified_memory` is true).
    pub safe_gpu_budget_bytes: u64,
}

impl SystemMemory {
    pub fn detect() -> Self {
        let total_ram = detect_total_ram_bytes().unwrap_or(16u64 << 30);
        let unified = cfg!(target_os = "macos");
        let gpu_vram = if unified {
            Some(total_ram)
        } else {
            // Query nvidia-smi / resources discovery without initializing a Burn GPU context!
            let devs = crate::resources::discover();
            devs.first().map(|g| g.total_mb * (1u64 << 20))
        };
        if unified {
            // Single shared physical pool: cap combined CPU + GPU to 70% of total RAM.
            let pool = (total_ram as f64 * 0.70) as u64;
            Self {
                total_ram_bytes: total_ram,
                unified_memory: true,
                gpu_vram_bytes: Some(total_ram),
                safe_host_budget_bytes: pool,
                safe_gpu_budget_bytes: pool,
            }
        } else {
            let host = (total_ram as f64 * 0.72) as u64;
            let gpu = gpu_vram.map(|v| (v as f64 * 0.80) as u64).unwrap_or(0);
            Self {
                total_ram_bytes: total_ram,
                unified_memory: false,
                gpu_vram_bytes: gpu_vram,
                safe_host_budget_bytes: host,
                safe_gpu_budget_bytes: gpu,
            }
        }
    }
}

fn detect_total_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    unsafe {
        let mut mem: u64 = 0;
        let mut size = std::mem::size_of::<u64>();
        let name = b"hw.memsize\0";
        if libc::sysctlbyname(
            name.as_ptr() as *const libc::c_char,
            &mut mem as *mut u64 as *mut libc::c_void,
            &mut size,
            std::ptr::null_mut(),
            0,
        ) == 0
            && mem > 0
        {
            return Some(mem);
        }
        None
    }
    #[cfg(target_os = "linux")]
    {
        let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb * 1024);
            }
        }
        None
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LedgerEntry {
    pid: u32,
    job_id: String,
    host_bytes: u64,
    gpu_bytes: u64,
    chromium_reserve_bytes: u64,
}

/// Admission check result and live cross-process reservation guard.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryBudget {
    pub unified_memory: bool,
    pub requested_host_bytes: u64,
    pub requested_gpu_bytes: u64,
    pub chromium_reserve_bytes: u64,
    pub existing_reserved_bytes: u64,
    pub limit_host_bytes: u64,
    pub limit_gpu_bytes: u64,
    pub admitted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suggestion: Option<String>,
}

pub struct MemoryReservation {
    ledger_path: PathBuf,
    job_id: String,
}

impl Drop for MemoryReservation {
    fn drop(&mut self) {
        let _ = update_ledger(&self.ledger_path, |entries| {
            entries.retain(|e| e.job_id != self.job_id);
        });
    }
}

fn ledger_file() -> PathBuf {
    std::env::temp_dir().join("tifmrcview-mem-ledger.json")
}

fn pid_alive(pid: u32) -> bool {
    #[cfg(unix)]
    unsafe {
        if pid == 0 {
            return false;
        }
        let rc = libc::kill(pid as libc::pid_t, 0);
        rc == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }
    #[cfg(not(unix))]
    {
        pid != 0
    }
}

fn update_ledger<R>(path: &Path, f: impl FnOnce(&mut Vec<LedgerEntry>) -> R) -> Result<R> {
    let mut file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .open(path)?;
    file.lock()?;
    let mut text = String::new();
    file.read_to_string(&mut text)?;
    let mut entries: Vec<LedgerEntry> = serde_json::from_str(&text).unwrap_or_default();
    entries.retain(|e| pid_alive(e.pid));
    let out = f(&mut entries);
    file.set_len(0)?;
    file.seek(SeekFrom::Start(0))?;
    let encoded = serde_json::to_vec(&entries)?;
    file.write_all(&encoded)?;
    file.flush()?;
    Ok(out)
}

/// Checks whether `(host_bytes, gpu_bytes)` plus optional Chromium headroom fits
/// within physical limits (summing host + gpu + chromium on unified memory!).
pub fn check_budget(
    sys: &SystemMemory,
    host_bytes: u64,
    gpu_bytes: u64,
    needs_chromium: bool,
    existing_host: u64,
    existing_gpu: u64,
) -> MemoryBudget {
    let chromium_reserve = if needs_chromium { 1536u64 << 20 } else { 0 };
    let (admitted, existing_total, suggestion) = if sys.unified_memory {
        let existing = existing_host.saturating_add(existing_gpu);
        let needed = host_bytes
            .saturating_add(gpu_bytes)
            .saturating_add(chromium_reserve);
        let total = existing.saturating_add(needed);
        let ok = total <= sys.safe_host_budget_bytes;
        let sug = if ok {
            None
        } else {
            let ratio = (total as f64 / sys.safe_host_budget_bytes.max(1) as f64).cbrt();
            let bin = ratio.ceil().max(2.0) as usize;
            Some(format!(
                "Unified memory demand ({:.2} GiB combined RAM+GPU) exceeds safe pool ({:.2} GiB); crop an `roi` or downsample with `bin: {bin}`",
                total as f64 / (1u64 << 30) as f64,
                sys.safe_host_budget_bytes as f64 / (1u64 << 30) as f64,
            ))
        };
        (ok, existing, sug)
    } else {
        let host_total = existing_host.saturating_add(host_bytes).saturating_add(chromium_reserve);
        let gpu_total = existing_gpu.saturating_add(gpu_bytes);
        let host_ok = host_total <= sys.safe_host_budget_bytes;
        let gpu_ok = gpu_bytes == 0 || sys.safe_gpu_budget_bytes == 0 || gpu_total <= sys.safe_gpu_budget_bytes;
        let ok = host_ok && gpu_ok;
        let sug = if ok {
            None
        } else {
            Some(format!(
                "Memory demand (host {:.2}/{:.2} GiB, GPU {:.2}/{:.2} GiB) exceeds safe budget; specify a smaller `roi` or `bin: 2`",
                host_total as f64 / (1u64 << 30) as f64,
                sys.safe_host_budget_bytes as f64 / (1u64 << 30) as f64,
                gpu_total as f64 / (1u64 << 30) as f64,
                sys.safe_gpu_budget_bytes as f64 / (1u64 << 30) as f64,
            ))
        };
        (ok, existing_host.saturating_add(existing_gpu), sug)
    };
    MemoryBudget {
        unified_memory: sys.unified_memory,
        requested_host_bytes: host_bytes,
        requested_gpu_bytes: gpu_bytes,
        chromium_reserve_bytes: chromium_reserve,
        existing_reserved_bytes: existing_total,
        limit_host_bytes: sys.safe_host_budget_bytes,
        limit_gpu_bytes: sys.safe_gpu_budget_bytes,
        admitted,
        suggestion,
    }
}

/// Atomically checks and reserves memory in the cross-process ledger.
pub fn reserve_memory(
    job_id: &str,
    host_bytes: u64,
    gpu_bytes: u64,
    needs_chromium: bool,
) -> Result<(MemoryBudget, MemoryReservation)> {
    let sys = SystemMemory::detect();
    let path = ledger_file();
    let budget = update_ledger(&path, |entries| {
        entries.retain(|e| e.job_id != job_id);
        let ex_host: u64 = entries.iter().map(|e| e.host_bytes + e.chromium_reserve_bytes).sum();
        let ex_gpu: u64 = entries.iter().map(|e| e.gpu_bytes).sum();
        let b = check_budget(&sys, host_bytes, gpu_bytes, needs_chromium, ex_host, ex_gpu);
        if b.admitted {
            entries.push(LedgerEntry {
                pid: std::process::id(),
                job_id: job_id.to_string(),
                host_bytes,
                gpu_bytes,
                chromium_reserve_bytes: b.chromium_reserve_bytes,
            });
        }
        b
    })?;
    if !budget.admitted {
        bail!(
            "E_MEMORY_BUDGET: {}",
            budget.suggestion.as_deref().unwrap_or("memory budget exceeded")
        );
    }
    Ok((
        budget,
        MemoryReservation {
            ledger_path: path,
            job_id: job_id.to_string(),
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_memory_never_double_counts_ram_and_vram() {
        let sys = SystemMemory {
            total_ram_bytes: 32u64 << 30,
            unified_memory: true,
            gpu_vram_bytes: Some(32u64 << 30),
            safe_host_budget_bytes: 22u64 << 30,
            safe_gpu_budget_bytes: 22u64 << 30,
        };
        // 14 GiB CPU + 14 GiB GPU = 28 GiB > 22 GiB unified pool -> MUST reject!
        let b = check_budget(&sys, 14u64 << 30, 14u64 << 30, false, 0, 0);
        assert!(!b.admitted);
        assert!(b.suggestion.as_deref().unwrap().contains("Unified memory"));

        // 8 GiB CPU + 8 GiB GPU = 16 GiB <= 22 GiB -> admitted!
        let ok = check_budget(&sys, 8u64 << 30, 8u64 << 30, false, 0, 0);
        assert!(ok.admitted);
    }
}
