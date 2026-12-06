//! GPU (CubeCL) acceleration for the tilt-image subtomogram aligner
//! (`sta::tilt_align`).
//!
//! Design principles (see `plan_gpu.md`):
//! - Reuse the single shared Burn / CubeCL device from `crate::ctf_gpu::device()`
//!   and `crate::motion::sum_gpu::client_of()`.
//! - Allocate every CubeCL kernel buffer as a strictly flat, contiguous 1D handle
//!   via `client.empty(bytes)` / `client.create_from_slice(...)` — never via
//!   `Tensor::empty`, which on CUDA returns a pitched (padded-stride) layout.
//!   When invoking Burn's hardware-accelerated `Tensor::matmul` (Design 1B),
//!   wrap contiguous handles with `CubeTensor::new_contiguous` and ensure output
//!   contiguity via `burn_cubecl::kernel::into_contiguous`.
//! - Keep patch stacks resident on the device across rounds (updated in-place on
//!   per-view scaling), fuse work into coarse-grained kernels, and limit each
//!   round to a handful of host↔device syncs.
//! - Enforce a hard 12 GiB VRAM residency cap (`MAX_GPU_BYTES`), intersecting
//!   with `crate::resources::gpu_available_bytes()`, and fall back cleanly to
//!   CPU with one English line printed when GPU is unavailable or over budget.

use anyhow::{anyhow, bail, Result};
use burn::tensor::{DType, Device, Shape, Tensor as BurnTensor};
use burn_cubecl::{
    cubecl::{
        client::Client,
        ir::{features::AtomicUsage, FloatKind, Type},
        prelude::{BufferArg, CubeCount, CubeDim, CubeElement},
        server::Handle,
        MemoryScope,
    },
    kernel::into_contiguous,
    tensor::CubeTensor,
    CubeBackend, CubeDevice,
};

use super::cc::{self, Engine, Prepared};
use super::tilt_align::{AlignDevice, Group, Prior, Stack, State, Sub};
use crate::spa::fourier::Half;
use crate::spa::geom::Mat;
use crate::spa::volume::{Accum, Projector};

/// Hard device-memory cap (12 GiB) so a 16 GB consumer card (e.g. RTX 5080)
/// never approaches driver OOM / BSOD, and Apple unified memory leaves room
/// for the desktop.
pub const MAX_GPU_BYTES: u64 = 12 * 1024 * 1024 * 1024;

/// Maximum top candidates retained per particle on the GPU before exact
/// CPU `Best::add` angular deduplication.
const GPU_TOPK: usize = 256;

/// Target scratch memory per batch for `exact_rescore` `z` buffer (bytes).
const EXACT_SCRATCH_TARGET: usize = 128 << 20;

/// Target scratch memory per batch for `place` shift-cube buffer (bytes).
const PLACE_SCRATCH_TARGET: usize = 160 << 20;

/// Target scratch memory per batch for GEMM shifted particles / turned refs.
const GLOBAL_SCRATCH_TARGET: usize = 160 << 20;

/// Target scratch memory per particle chunk for `local_search` `prepared` buffers (bytes).
const LOCAL_PREPARED_TARGET: usize = 256 << 20;

fn fold_grid(groups: usize) -> (CubeCount, u32) {
    let g = groups.max(1) as u32;
    let gx = g.min(65535);
    let gy = g.div_ceil(gx);
    (CubeCount::Static(gx, gy, 1), gx)
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    f32::as_bytes(v)
}

fn u32_bytes(v: &[u32]) -> &[u8] {
    u32::as_bytes(v)
}

fn i32_bytes(v: &[i32]) -> &[u8] {
    i32::as_bytes(v)
}

fn upload_f32(client: &Client, v: &[f32]) -> Handle {
    if v.is_empty() {
        return client.create_from_slice(f32_bytes(&[0.0]));
    }
    if v.len() >= 65536 {
        client.create(crate::motion::sum_gpu::pinned(client, &[v]))
    } else {
        client.create_from_slice(f32_bytes(v))
    }
}

fn upload_u32(client: &Client, v: &[u32]) -> Handle {
    if v.is_empty() {
        return client.create_from_slice(u32_bytes(&[0]));
    }
    client.create_from_slice(u32_bytes(v))
}

fn upload_i32(client: &Client, v: &[i32]) -> Handle {
    if v.is_empty() {
        return client.create_from_slice(i32_bytes(&[0]));
    }
    client.create_from_slice(i32_bytes(v))
}

fn alloc_f32(client: &Client, len: usize) -> Handle {
    client.empty(len.max(1) * 4)
}

fn alloc_u32(client: &Client, len: usize) -> Handle {
    client.empty(len.max(1) * 4)
}

fn download_f32(client: &Client, handle: Handle, len: usize) -> Result<Vec<f32>> {
    if len == 0 {
        return Ok(vec![]);
    }
    let bufs = client.read(vec![handle])?;
    anyhow::ensure!(bufs.len() == 1 && bufs[0].len() >= len * 4, "GPU f32 readback size mismatch");
    Ok(bufs[0][..len * 4]
        .chunks_exact(4)
        .map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
        .collect())
}

fn download_u32(client: &Client, handle: Handle, len: usize) -> Result<Vec<u32>> {
    if len == 0 {
        return Ok(vec![]);
    }
    let bufs = client.read(vec![handle])?;
    anyhow::ensure!(bufs.len() == 1 && bufs[0].len() >= len * 4, "GPU u32 readback size mismatch");
    Ok(bufs[0][..len * 4]
        .chunks_exact(4)
        .map(|b| u32::from_ne_bytes(b.try_into().unwrap()))
        .collect())
}

/// Strictly contiguous 2D Burn tensor wrapping a flat `client.empty()` handle.
fn wrap_2d_f32(client: &Client, cube_dev: &CubeDevice, handle: Handle, rows: usize, cols: usize) -> BurnTensor<2> {
    let ct = CubeTensor::new_contiguous(client.clone(), cube_dev.clone(), Shape::from([rows, cols]), handle, DType::F32);
    BurnTensor::from_primitive::<CubeBackend>(ct)
}

/// Ensures a Burn 2D tensor's underlying handle is strictly contiguous (vital on CUDA).
fn unwrap_contiguous_f32(t: BurnTensor<2>) -> Result<Handle> {
    let mut prim = t
        .try_into_primitive::<CubeBackend>()
        .map_err(|_| anyhow!("GPU backend does not expose CubeBackend primitive"))?;
    if !prim.is_contiguous() {
        prim = into_contiguous(prim);
    }
    Ok(prim.handle)
}

/// Idle bytes currently held by this process's CubeCL allocator pools that can
/// be immediately reused by subsequent allocations without asking the GPU
/// driver for additional VRAM.
fn reusable_pool_bytes(client: &Client) -> u64 {
    let u = client.memory_report(MemoryScope::Device).usage();
    u.bytes_reserved.saturating_sub(u.bytes_in_use.saturating_add(u.bytes_padding))
}

/// Computes the VRAM budget available to a new `GpuCtx`, keeping total VRAM
/// (`other_processes + ours`) <= `MAX_GPU_BYTES` (12 GiB) on <= 18 GiB cards
/// while not double-counting idle pooled slabs already reserved by this
/// process's CubeCL allocator (e.g. from an earlier seed in `--seeds N`).
fn compute_vram_budget(total: u64, free: u64, reusable_pool: u64) -> u64 {
    let used = total.saturating_sub(free);
    let used_other = used.saturating_sub(reusable_pool);
    let eff_free = free.saturating_add(reusable_pool).min(total);
    let soft = eff_free.saturating_mul(85) / 100;
    // On <= 16 GiB consumer cards (e.g. RTX 5080), keep total VRAM (other processes + ours) <= 12 GiB.
    let cap = if total > 0 && total <= 18 * 1024 * 1024 * 1024 {
        MAX_GPU_BYTES.saturating_sub(used_other)
    } else {
        MAX_GPU_BYTES
    };
    cap.min(soft)
}

fn effective_vram_budget(client: &Client) -> u64 {
    // Return idle pooled blocks to the driver before querying device free memory.
    let _ = client.memory_cleanup();
    let reusable = reusable_pool_bytes(client);
    #[cfg(not(target_os = "macos"))]
    {
        let devices = crate::resources::discover();
        let mask = std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default();
        let selected = devices
            .iter()
            .find(|g| {
                mask.split(',').next() == Some(g.uuid.as_str())
                    || mask.split(',').next() == Some(g.index.to_string().as_str())
            })
            .or_else(|| devices.first());
        if let Some(g) = selected {
            let total = g.total_mb.saturating_mul(1024 * 1024);
            let free = g.free_mb.saturating_mul(1024 * 1024);
            return compute_vram_budget(total, free, reusable);
        }
    }
    let avail = crate::resources::gpu_available_bytes().saturating_add(reusable);
    let soft = if avail > 0 { avail.saturating_mul(85) / 100 } else { MAX_GPU_BYTES };
    MAX_GPU_BYTES.min(soft)
}

/// Default interval (seconds) between VRAM availability checks while waiting
/// for shared GPU memory to free up (bounded timeout = `VRAM_WAIT_MAX_INTERVALS * VRAM_WAIT_INTERVAL_SECS`).
pub(super) const VRAM_WAIT_INTERVAL_SECS: u64 = 30;
/// Maximum number of wait intervals before moving to smaller GPU blocks / CPU fallback (30 min default).
pub(super) const VRAM_WAIT_MAX_INTERVALS: usize = 60;

/// Bounded wait policy when GPU VRAM budget is temporarily short due to shared jobs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct VramWaitPolicy {
    pub max_waits: usize,
    pub interval: std::time::Duration,
    pub max_gpu_bytes: u64,
}

impl Default for VramWaitPolicy {
    fn default() -> Self {
        Self {
            max_waits: VRAM_WAIT_MAX_INTERVALS,
            interval: std::time::Duration::from_secs(VRAM_WAIT_INTERVAL_SECS),
            max_gpu_bytes: MAX_GPU_BYTES,
        }
    }
}

impl VramWaitPolicy {
    /// Reads optional environment overrides (`TMV_STA_VRAM_WAIT_MAX_SECS`,
    /// `TMV_STA_VRAM_WAIT_INTERVAL_SECS`) on top of the 30 min / 30 s default.
    pub(super) fn from_env() -> Self {
        let mut p = Self::default();
        if let Ok(v) = std::env::var("TMV_STA_VRAM_WAIT_INTERVAL_SECS") {
            if let Ok(secs) = v.trim().parse::<u64>() {
                p.interval = std::time::Duration::from_secs(secs.max(1));
            }
        }
        if let Ok(v) = std::env::var("TMV_STA_VRAM_WAIT_MAX_SECS") {
            if let Ok(total_secs) = v.trim().parse::<u64>() {
                let step = p.interval.as_secs().max(1);
                p.max_waits = (total_secs / step) as usize;
            }
        }
        p
    }
}

/// Outcome of waiting for GPU VRAM budget to fit a requested residency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VramWaitOutcome {
    Ready { budget_bytes: u64, waited_intervals: usize },
    TimedOut { needed_bytes: u64, budget_bytes: u64, waited_intervals: usize },
    ExceedsHardCap { needed_bytes: u64, hard_cap_bytes: u64, budget_bytes: u64 },
}

/// Execution plan for tilt-image stacks under the current GPU VRAM budget:
/// 1) Wait for VRAM -> full resident GPU;
/// 2) Process particle stacks in smaller GPU blocks;
/// 3) Last resort -> CPU tilt-image alignment (never panic / never silent).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum StackPlan {
    FullResident { budget_bytes: u64, waited_intervals: usize, warning: Option<String> },
    ChunkedGpu { block_particles: usize, budget_bytes: u64, waited_intervals: usize, warning: String },
    FallbackCpu { budget_bytes: u64, waited_intervals: usize, warning: String },
}

/// Returns true when an error message indicates GPU VRAM / memory-budget exhaustion
/// (reusing `search_gpu::out_of_memory` plus STA memory-guard diagnostics).
pub(super) fn is_vram_shortage(msg: &str) -> bool {
    if super::search_gpu::out_of_memory(msg) {
        return true;
    }
    let m = msg.to_ascii_lowercase();
    m.contains("memory guard") || m.contains("memory budget") || m.contains("gpu residency") || m.contains("vram")
}

/// Sleeps for `dur` in <= 1s slices while checking `sta::check_cancel()`.
pub(super) fn sleep_with_cancel(dur: std::time::Duration) -> Result<()> {
    let end = std::time::Instant::now() + dur;
    while std::time::Instant::now() < end {
        super::check_cancel()?;
        let rem = end.saturating_duration_since(std::time::Instant::now());
        std::thread::sleep(rem.min(std::time::Duration::from_secs(1)));
    }
    super::check_cancel()?;
    Ok(())
}

/// Waits up to `policy.max_waits` intervals for `query_budget()` to reach `needed_bytes`,
/// emitting English progress messages on every wait interval.
pub(super) fn wait_for_vram_budget_with(
    needed_bytes: u64,
    stage: &str,
    policy: &VramWaitPolicy,
    mut query_budget: impl FnMut() -> u64,
    mut on_sleep: impl FnMut(std::time::Duration) -> Result<()>,
    mut on_msg: impl FnMut(&str),
) -> Result<VramWaitOutcome> {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let mut budget = query_budget().min(policy.max_gpu_bytes);
    if needed_bytes > policy.max_gpu_bytes {
        return Ok(VramWaitOutcome::ExceedsHardCap {
            needed_bytes,
            hard_cap_bytes: policy.max_gpu_bytes,
            budget_bytes: budget,
        });
    }
    if needed_bytes <= budget {
        return Ok(VramWaitOutcome::Ready { budget_bytes: budget, waited_intervals: 0 });
    }
    let mut waited = 0usize;
    while waited < policy.max_waits {
        waited += 1;
        let msg = format!(
            "sta: {stage}: GPU memory budget is short ({:.2} GiB needed > {:.2} GiB available, cap {:.2} GiB); waiting {}s for VRAM to free up ({waited}/{})",
            needed_bytes as f64 / GIB,
            budget as f64 / GIB,
            policy.max_gpu_bytes as f64 / GIB,
            policy.interval.as_secs().max(1),
            policy.max_waits
        );
        on_msg(&msg);
        on_sleep(policy.interval)?;
        budget = query_budget().min(policy.max_gpu_bytes);
        if needed_bytes <= budget {
            let ok_msg = format!(
                "sta: {stage}: GPU memory became available after {waited} wait interval(s) ({:.2} GiB >= {:.2} GiB); continuing on GPU",
                budget as f64 / GIB,
                needed_bytes as f64 / GIB
            );
            on_msg(&ok_msg);
            return Ok(VramWaitOutcome::Ready { budget_bytes: budget, waited_intervals: waited });
        }
    }
    Ok(VramWaitOutcome::TimedOut { needed_bytes, budget_bytes: budget, waited_intervals: waited })
}

/// Non-stack GPU memory required by band refs / projectors / fold accumulators plus working headroom.
pub(super) fn fixed_op_bytes(b: usize, pad: usize) -> u64 {
    let ref_vol = (2 * b as u64).pow(3);
    let proj_vol = (pad as u64 * b as u64).pow(3);
    let refs_b = 8u64.saturating_mul(ref_vol.saturating_add(proj_vol)).saturating_mul(8);
    let accum_b = 8u64.saturating_mul(proj_vol).saturating_mul(12);
    refs_b.max(accum_b).saturating_add(256 << 20)
}

/// Device bytes required to hold one particle's tilt stacks (`y_re`, `y_im`, `w`, view metadata).
pub(super) fn per_particle_stack_bytes(v_max: usize, k: usize) -> u64 {
    (v_max.max(1) as u64).saturating_mul((k as u64).saturating_mul(12).saturating_add(8))
}

/// Estimates resident GPU memory (stacks + 8 band refs + 8 projectors) in bytes.
pub(super) fn estimate_gpu_bytes(n_particles: usize, v_max: usize, k: usize, b: usize, pad: usize) -> u64 {
    let stacks_b = (n_particles as u64).saturating_mul(per_particle_stack_bytes(v_max, k));
    let ref_vol = (2 * b as u64).pow(3);
    let proj_vol = (pad as u64 * b as u64).pow(3);
    let refs_b = 8u64.saturating_mul(ref_vol.saturating_add(proj_vol)).saturating_mul(8);
    stacks_b.saturating_add(refs_b)
}

/// Chooses the largest particle block size `1..=n_particles` whose stack slice plus
/// fixed workspace fits in `budget_bytes.min(MAX_GPU_BYTES)`, or `None` if even 1
/// particle cannot fit safely on GPU.
pub(super) fn choose_stack_block_size(n_particles: usize, v_max: usize, k: usize, b: usize, pad: usize, budget_bytes: u64) -> Option<usize> {
    if n_particles == 0 {
        return Some(1);
    }
    let cap = budget_bytes.min(MAX_GPU_BYTES);
    let fixed = fixed_op_bytes(b, pad);
    if cap <= fixed {
        return None;
    }
    let avail = cap - fixed;
    let per_p = per_particle_stack_bytes(v_max, k).max(1);
    let max_blk = (avail / per_p) as usize;
    if max_blk == 0 {
        None
    } else {
        Some(max_blk.min(n_particles))
    }
}

/// Runs the VRAM recovery ladder for a stage's tilt stacks:
/// 1. Wait for VRAM (bounded timeout, English progress messages) when below the 12 GiB hard cap;
/// 2. If still over budget (or above the 12 GiB hard cap), process in smaller GPU particle blocks;
/// 3. If even a 1-particle GPU block cannot fit, fall back to CPU tilt-image alignment.
/// Every non-trivial action produces an English warning string for JSON `guards/warnings`.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_stack_residency_with(
    stage: &str,
    n_particles: usize,
    v_max: usize,
    k: usize,
    b: usize,
    pad: usize,
    policy: &VramWaitPolicy,
    query_budget: impl FnMut() -> u64,
    on_sleep: impl FnMut(std::time::Duration) -> Result<()>,
    on_msg: impl FnMut(&str),
) -> Result<StackPlan> {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let needed = estimate_gpu_bytes(n_particles, v_max, k, b, pad).saturating_add(256 << 20);
    match wait_for_vram_budget_with(needed, stage, policy, query_budget, on_sleep, on_msg)? {
        VramWaitOutcome::Ready { budget_bytes, waited_intervals } => {
            let warning = (waited_intervals > 0).then(|| {
                format!(
                    "{stage}: waited {}s ({waited_intervals} wait interval(s)) for GPU VRAM ({:.2} GiB needed <= {:.2} GiB available); continued on GPU",
                    waited_intervals as u64 * policy.interval.as_secs().max(1),
                    needed as f64 / GIB,
                    budget_bytes as f64 / GIB
                )
            });
            Ok(StackPlan::FullResident { budget_bytes, waited_intervals, warning })
        }
        VramWaitOutcome::TimedOut { needed_bytes, budget_bytes, waited_intervals } => {
            let wait_note = format!(" after waiting {}s", waited_intervals as u64 * policy.interval.as_secs().max(1));
            if let Some(blk) = choose_stack_block_size(n_particles, v_max, k, b, pad, budget_bytes) {
                let blk = blk.min(n_particles.saturating_sub(1).max(1));
                let warning = format!(
                    "{stage}: GPU memory budget short ({:.2} GiB needed > {:.2} GiB available{wait_note}); processing tilt stacks in smaller GPU blocks ({blk}/{n_particles} particles per block)",
                    needed_bytes as f64 / GIB,
                    budget_bytes as f64 / GIB
                );
                Ok(StackPlan::ChunkedGpu { block_particles: blk, budget_bytes, waited_intervals, warning })
            } else {
                let warning = format!(
                    "{stage}: GPU memory budget too small even for smaller blocks ({:.2} GiB needed, {:.2} GiB available{wait_note}); falling back to CPU tilt-image alignment",
                    needed_bytes as f64 / GIB,
                    budget_bytes as f64 / GIB
                );
                Ok(StackPlan::FallbackCpu { budget_bytes, waited_intervals, warning })
            }
        }
        VramWaitOutcome::ExceedsHardCap { needed_bytes, hard_cap_bytes, budget_bytes } => {
            if let Some(blk) = choose_stack_block_size(n_particles, v_max, k, b, pad, budget_bytes) {
                let blk = blk.min(n_particles.saturating_sub(1).max(1));
                let warning = format!(
                    "{stage}: full-resident GPU stacks ({:.2} GiB) exceed the {:.2} GiB safety cap (budget {:.2} GiB); processing tilt stacks in smaller GPU blocks ({blk}/{n_particles} particles per block)",
                    needed_bytes as f64 / GIB,
                    hard_cap_bytes as f64 / GIB,
                    budget_bytes as f64 / GIB
                );
                Ok(StackPlan::ChunkedGpu { block_particles: blk, budget_bytes, waited_intervals: 0, warning })
            } else {
                let warning = format!(
                    "{stage}: full-resident GPU stacks ({:.2} GiB) exceed the {:.2} GiB safety cap and budget ({:.2} GiB) is too small for smaller GPU blocks; falling back to CPU tilt-image alignment",
                    needed_bytes as f64 / GIB,
                    hard_cap_bytes as f64 / GIB,
                    budget_bytes as f64 / GIB
                );
                Ok(StackPlan::FallbackCpu { budget_bytes, waited_intervals: 0, warning })
            }
        }
    }
}

/// Available GPU backends and device selection for tilt-image alignment.
pub struct GpuCtx {
    pub dev: &'static Device,
    pub backend_name: &'static str,
    pub client: Client,
    pub cube_dev: CubeDevice,
    pub supports_f32_atomic_add: bool,
    pub budget_bytes: u64,
    pub peak_estimated_bytes: u64,
    /// Resident stacks state (uploaded once per `cut()` in full-resident mode, or per block in chunked mode).
    stacks: Option<ResidentStacks>,
    /// When `Some(blk)`, tilt stacks stay in host RAM and are streamed to GPU in
    /// particle blocks of at most `blk` particles to stay within the VRAM budget.
    stack_block_size: Option<usize>,
}

impl Drop for GpuCtx {
    fn drop(&mut self) {
        self.stacks = None;
        let _ = self.client.memory_cleanup();
    }
}

struct ResidentStacks {
    n_particles: usize,
    v_max: usize,
    k: usize,
    /// `[P * v_max * k]` flattened (`(p * v_max + n) * k + j`), zero-padded beyond `st.views.len()`.
    y_re: Handle,
    y_im: Handle,
    w: Handle,
    /// `[P]` number of views for particle `p`.
    n_views: Handle,
    /// `[P * v_max]` global view index (into `view_frames` / `view_cs`) for `(p, n)`.
    view_gidx: Handle,
    /// `[P * v_max]` `1` if view `n` of particle `p` is held out (skipped in search), else `0`.
    skip_mask: Handle,
    /// `[total_views * 6]` rows 0 and 1 of `E_θ` per `(source, view)`.
    view_frames: Handle,
    /// `[total_views * 2]` `(cos θ, sin θ)` per `(source, view)`.
    view_cs: Handle,
    total_views: usize,
    /// Base offset of each source into `view_frames` / `view_cs`.
    source_view_base: Vec<usize>,
    resident_bytes: u64,
}

impl GpuCtx {
    /// Selects GPU or returns `Ok(None)` for CPU fallback according to `pref`.
    /// Prints one English line when `Auto` falls back to CPU.
    pub fn select(pref: AlignDevice, est_resident_bytes: u64) -> Result<Option<GpuCtx>> {
        match pref {
            AlignDevice::Cpu => {
                crate::compute::cpu_stage("STA tilt alignment", "CPU explicitly requested (--align-device cpu)");
                return Ok(None);
            }
            AlignDevice::Auto | AlignDevice::Gpu => {}
        }
        let fail = |reason: String| -> Result<Option<GpuCtx>> {
            if pref == AlignDevice::Gpu {
                bail!("STA tilt alignment requires GPU (--align-device gpu), but: {reason}");
            }
            eprintln!("sta: GPU tilt alignment unavailable ({reason}); falling back to CPU");
            crate::compute::report("STA tilt alignment", "CPU", Some(reason));
            Ok(None)
        };
        let Some((dev, name)) = crate::ctf_gpu::device() else {
            return fail(crate::compute::no_gpu());
        };
        let prim = match crate::ctf_gpu::guarded(|| BurnTensor::<1>::zeros([1], dev).try_into_primitive::<CubeBackend>()) {
            Ok(Ok(p)) => p,
            Ok(Err(_)) => return fail(format!("{name} does not expose CubeCL custom compute")),
            Err(e) => return fail(format!("{name} CubeCL probe failed: {e:#}")),
        };
        let client = prim.client;
        let cube_dev = prim.device;
        let budget = effective_vram_budget(&client);
        let min_needed = est_resident_bytes.saturating_add(256 << 20);
        if min_needed > MAX_GPU_BYTES {
            return fail(format!(
                "estimated GPU residency {:.2} GiB exceeds the 12 GiB safety limit",
                min_needed as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }
        if min_needed > budget {
            return fail(format!(
                "estimated GPU residency {:.2} GiB exceeds available GPU memory budget {:.2} GiB",
                min_needed as f64 / (1024.0 * 1024.0 * 1024.0),
                budget as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }
        let supports_f32_atomic_add = client
            .properties()
            .atomic_type_usage(Type::atomic(FloatKind::F32))
            .contains(AtomicUsage::Add);
        crate::compute::report("STA tilt alignment", name, None);
        Ok(Some(GpuCtx {
            dev,
            backend_name: name,
            client,
            cube_dev,
            supports_f32_atomic_add,
            budget_bytes: budget,
            peak_estimated_bytes: est_resident_bytes,
            stacks: None,
            stack_block_size: None,
        }))
    }

    /// Selects GPU for tilt-image alignment using the full VRAM recovery ladder
    /// (Wait for VRAM -> smaller GPU particle blocks -> CPU tilt-image fallback)
    /// so shared-GPU VRAM pressure never panics or aborts alignment.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn select_for_alignment(
        pref: AlignDevice,
        stage: &str,
        n_particles: usize,
        v_max: usize,
        k: usize,
        b: usize,
        pad: usize,
        warnings: &mut Vec<String>,
    ) -> Result<Option<GpuCtx>> {
        match pref {
            AlignDevice::Cpu => {
                crate::compute::cpu_stage("STA tilt alignment", "CPU explicitly requested (--align-device cpu)");
                return Ok(None);
            }
            AlignDevice::Auto | AlignDevice::Gpu => {}
        }
        let no_hw = |reason: String, warnings: &mut Vec<String>| -> Result<Option<GpuCtx>> {
            if pref == AlignDevice::Gpu {
                bail!("STA tilt alignment requires GPU (--align-device gpu), but: {reason}");
            }
            let w = format!("{stage}: GPU tilt alignment unavailable ({reason}); fell back to CPU tilt-image alignment");
            eprintln!("sta: warning: {w}");
            warnings.push(w);
            crate::compute::report("STA tilt alignment", "CPU", Some(reason));
            Ok(None)
        };
        let Some((dev, name)) = crate::ctf_gpu::device() else {
            return no_hw(crate::compute::no_gpu(), warnings);
        };
        let prim = match crate::ctf_gpu::guarded(|| BurnTensor::<1>::zeros([1], dev).try_into_primitive::<CubeBackend>()) {
            Ok(Ok(p)) => p,
            Ok(Err(_)) => return no_hw(format!("{name} does not expose CubeCL custom compute"), warnings),
            Err(e) => return no_hw(format!("{name} CubeCL probe failed: {e:#}"), warnings),
        };
        let client = prim.client;
        let cube_dev = prim.device;
        let policy = VramWaitPolicy::from_env();
        let plan = plan_stack_residency_with(
            stage,
            n_particles,
            v_max,
            k,
            b,
            pad,
            &policy,
            || effective_vram_budget(&client),
            sleep_with_cancel,
            |m| eprintln!("{m}"),
        )?;
        let (budget, stack_block_size, est_peak) = match plan {
            StackPlan::FullResident { budget_bytes, warning, .. } => {
                if let Some(w) = warning {
                    eprintln!("sta: warning: {w}");
                    warnings.push(w);
                }
                (budget_bytes, None, estimate_gpu_bytes(n_particles, v_max, k, b, pad))
            }
            StackPlan::ChunkedGpu { block_particles, budget_bytes, warning, .. } => {
                eprintln!("sta: warning: {warning}");
                warnings.push(warning);
                (budget_bytes, Some(block_particles), estimate_gpu_bytes(block_particles, v_max, k, b, pad))
            }
            StackPlan::FallbackCpu { warning, .. } => {
                eprintln!("sta: warning: {warning}");
                warnings.push(warning.clone());
                crate::compute::report("STA tilt alignment", "CPU", Some(warning));
                return Ok(None);
            }
        };
        let supports_f32_atomic_add = client
            .properties()
            .atomic_type_usage(Type::atomic(FloatKind::F32))
            .contains(AtomicUsage::Add);
        crate::compute::report("STA tilt alignment", name, None);
        Ok(Some(GpuCtx {
            dev,
            backend_name: name,
            client,
            cube_dev,
            supports_f32_atomic_add,
            budget_bytes: budget,
            peak_estimated_bytes: est_peak,
            stacks: None,
            stack_block_size,
        }))
    }

    pub(super) fn stack_block_size(&self) -> Option<usize> {
        self.stack_block_size
    }

    #[cfg(test)]
    pub(super) fn set_stack_block_size(&mut self, blk: Option<usize>) {
        self.stack_block_size = blk;
    }

    pub(super) fn available_extra_bytes(&self) -> u64 {
        let cur = self.stacks.as_ref().map_or(0, |s| s.resident_bytes);
        self.budget_bytes.min(MAX_GPU_BYTES).saturating_sub(cur)
    }

    /// Re-evaluates GPU VRAM residency at a box switch (e.g. global box 32 -> local box 64)
    /// using the full recovery ladder (Wait -> smaller GPU blocks -> CPU fallback).
    /// Returns `Ok(true)` to continue on GPU (full or block-chunked), or `Ok(false)` to fall back to CPU.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn reconfigure_for_box(
        &mut self,
        stage: &str,
        n_particles: usize,
        v_max: usize,
        k: usize,
        b: usize,
        pad: usize,
        warnings: &mut Vec<String>,
    ) -> Result<bool> {
        self.drop_stacks();
        self.stack_block_size = None;
        let policy = VramWaitPolicy::from_env();
        let client = self.client.clone();
        let plan = plan_stack_residency_with(
            stage,
            n_particles,
            v_max,
            k,
            b,
            pad,
            &policy,
            || effective_vram_budget(&client),
            sleep_with_cancel,
            |m| eprintln!("{m}"),
        )?;
        match plan {
            StackPlan::FullResident { budget_bytes, warning, .. } => {
                self.budget_bytes = budget_bytes;
                self.stack_block_size = None;
                if let Some(w) = warning {
                    eprintln!("sta: warning: {w}");
                    warnings.push(w);
                }
                Ok(true)
            }
            StackPlan::ChunkedGpu { block_particles, budget_bytes, warning, .. } => {
                self.budget_bytes = budget_bytes;
                self.stack_block_size = Some(block_particles);
                eprintln!("sta: warning: {warning}");
                warnings.push(warning);
                Ok(true)
            }
            StackPlan::FallbackCpu { budget_bytes, warning, .. } => {
                self.budget_bytes = budget_bytes;
                eprintln!("sta: warning: {warning}");
                warnings.push(warning);
                Ok(false)
            }
        }
    }

    pub fn drop_stacks(&mut self) {
        self.stacks = None;
        let _ = self.client.memory_cleanup();
    }

    pub fn check_budget(&mut self, extra_bytes: u64) -> Result<()> {
        let cur = self.stacks.as_ref().map_or(0, |s| s.resident_bytes);
        let total = cur.saturating_add(extra_bytes);
        if total > self.budget_bytes && total <= MAX_GPU_BYTES {
            let policy = VramWaitPolicy::from_env();
            let client = self.client.clone();
            match wait_for_vram_budget_with(
                total,
                "GPU workspace",
                &policy,
                || effective_vram_budget(&client),
                sleep_with_cancel,
                |m| eprintln!("{m}"),
            )? {
                VramWaitOutcome::Ready { budget_bytes, .. } => {
                    self.budget_bytes = budget_bytes;
                }
                VramWaitOutcome::TimedOut { budget_bytes, .. } | VramWaitOutcome::ExceedsHardCap { budget_bytes, .. } => {
                    self.budget_bytes = budget_bytes;
                }
            }
        }
        if total > MAX_GPU_BYTES || total > self.budget_bytes {
            bail!(
                "STA GPU memory guard triggered: {:.2} GiB > budget {:.2} GiB (cap 12.00 GiB)",
                total as f64 / (1024.0 * 1024.0 * 1024.0),
                self.budget_bytes.min(MAX_GPU_BYTES) as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        }
        if total > self.peak_estimated_bytes {
            self.peak_estimated_bytes = total;
        }
        Ok(())
    }

    /// Uploads all particle patch stacks and per-source view geometry once per `cut()`.
    pub(super) fn upload_stacks(&mut self, stacks: &[Stack], groups: &[Group], source_of: &[usize], skip: &[Vec<bool>], k: usize) -> Result<()> {
        let n_particles = stacks.len();
        let v_max = stacks.iter().map(|s| s.views.len()).max().unwrap_or(1).max(1);
        let mut source_view_base = Vec::with_capacity(groups.len());
        let mut view_frames = Vec::<f32>::new();
        let mut view_cs = Vec::<f32>::new();
        let mut total_views = 0usize;
        for g in groups {
            source_view_base.push(total_views);
            for (f, &(cs, sn)) in g.frames.iter().zip(&g.cs) {
                view_frames.extend_from_slice(&[
                    f[0][0] as f32, f[0][1] as f32, f[0][2] as f32,
                    f[1][0] as f32, f[1][1] as f32, f[1][2] as f32,
                ]);
                view_cs.push(cs as f32);
                view_cs.push(sn as f32);
                total_views += 1;
            }
        }
        let total_elems = n_particles * v_max * k;
        let bytes = (total_elems as u64) * 12 + (n_particles * v_max * 8) as u64 + (total_views * 32) as u64;
        self.stacks = None;
        self.check_budget(bytes)?;

        let mut y_re = vec![0f32; total_elems];
        let mut y_im = vec![0f32; total_elems];
        let mut w = vec![0f32; total_elems];
        let mut n_views = vec![0u32; n_particles];
        let mut view_gidx = vec![0u32; n_particles * v_max];
        let mut skip_mask = vec![0u32; n_particles * v_max];

        for (i, st) in stacks.iter().enumerate() {
            let base = source_view_base[source_of[i]];
            let nv = st.views.len();
            n_views[i] = nv as u32;
            for n in 0..nv {
                view_gidx[i * v_max + n] = (base + st.views[n] as usize) as u32;
                skip_mask[i * v_max + n] = skip.get(i).and_then(|s| s.get(n)).copied().unwrap_or(false) as u32;
                let dst = (i * v_max + n) * k;
                let src_w = n * k;
                let src_y = n * 2 * k;
                for j in 0..k {
                    y_re[dst + j] = st.y[src_y + 2 * j];
                    y_im[dst + j] = st.y[src_y + 2 * j + 1];
                    w[dst + j] = st.w[src_w + j];
                }
            }
        }

        let res = ResidentStacks {
            n_particles,
            v_max,
            k,
            y_re: upload_f32(&self.client, &y_re),
            y_im: upload_f32(&self.client, &y_im),
            w: upload_f32(&self.client, &w),
            n_views: upload_u32(&self.client, &n_views),
            view_gidx: upload_u32(&self.client, &view_gidx),
            skip_mask: upload_u32(&self.client, &skip_mask),
            view_frames: upload_f32(&self.client, &view_frames),
            view_cs: upload_f32(&self.client, &view_cs),
            total_views: total_views.max(1),
            source_view_base,
            resident_bytes: bytes,
        };
        self.stacks = Some(res);
        Ok(())
    }

    /// Scales device-resident patch stacks in-place after `Job::scaled` updates view factors.
    pub fn scale_stacks(&self, factors: &[Vec<f64>]) -> Result<()> {
        let st = self.stacks.as_ref().ok_or_else(|| anyhow!("resident stacks not uploaded"))?;
        let mut flat = vec![1.0f32; st.total_views];
        let mut any = false;
        for (s, fs) in factors.iter().enumerate() {
            let base = st.source_view_base[s];
            for (v, &f) in fs.iter().enumerate() {
                let f32v = f as f32;
                if f32v != 1.0 {
                    flat[base + v] = f32v;
                    any = true;
                }
            }
        }
        if !any || st.n_particles == 0 {
            return Ok(());
        }
        let h_fac = upload_f32(&self.client, &flat);
        let len = st.n_particles * st.v_max * st.k;
        let groups = len.div_ceil(256);
        let (cube_count, grid_x) = fold_grid(groups);
        kernels::tmv_sta_scale_stacks::launch(
            &self.client,
            cube_count,
            CubeDim::new_1d(256),
            unsafe { BufferArg::from_raw_parts(st.y_re.clone(), len) },
            unsafe { BufferArg::from_raw_parts(st.y_im.clone(), len) },
            unsafe { BufferArg::from_raw_parts(st.w.clone(), len) },
            unsafe { BufferArg::from_raw_parts(st.n_views.clone(), st.n_particles) },
            unsafe { BufferArg::from_raw_parts(st.view_gidx.clone(), st.n_particles * st.v_max) },
            unsafe { BufferArg::from_raw_parts(h_fac, flat.len()) },
            st.v_max as u32,
            st.k as u32,
            len as u32,
            grid_x,
        );
        Ok(())
    }
}

/// Helper: precomputed 1D shift-wave tables (`cos`, `sin`) for `k in -reach_band..=reach_band`
/// and `t in -s..=s`, layout `[(k + reach_band) * side + (t + s)]`.
fn build_wave_tables(reach_band: i32, s: i32, n: usize) -> (Vec<f32>, Vec<f32>) {
    let side = (2 * s + 1) as usize;
    let wide = (2 * reach_band + 1) as usize;
    let mut wc = vec![0f32; wide * side];
    let mut ws = vec![0f32; wide * side];
    for k in -reach_band..=reach_band {
        for t in -s..=s {
            let a = 2.0 * std::f64::consts::PI * (k * t).rem_euclid(n as i32) as f64 / n as f64;
            let idx = (k + reach_band) as usize * side + (t + s) as usize;
            wc[idx] = a.cos() as f32;
            ws[idx] = a.sin() as f32;
        }
    }
    (wc, ws)
}

/// Packs `engine.band` row structure grouped by `kz in 0..=reach_band`.
struct BandGpu {
    reach_band: i32,
    deep: usize,
    n_rows: usize,
    max_rows_per_kz: usize,
    k_xyz: Handle,      // [m * 3] i32
    kx: Handle,         // [m] i32
    weight: Handle,     // [m] f32
    kz_start: Handle,   // [deep] u32
    kz_end: Handle,     // [deep] u32
    row_ky: Handle,     // [n_rows] i32
    row_first: Handle,  // [n_rows] u32
    row_last: Handle,   // [n_rows] u32
}

impl BandGpu {
    fn upload(client: &Client, engine: &Engine) -> BandGpu {
        let band = &engine.band;
        let m = band.k.len();
        let reach_band = band.reach;
        let deep = (reach_band + 1) as usize;
        let mut k_xyz = Vec::with_capacity(m * 3);
        let mut kx = Vec::with_capacity(m);
        for k in &band.k {
            k_xyz.push(k[0] as i32);
            k_xyz.push(k[1] as i32);
            k_xyz.push(k[2] as i32);
            kx.push(k[0] as i32);
        }
        let n_rows = band.rows.len();
        let mut kz_start = vec![0u32; deep];
        let mut kz_end = vec![0u32; deep];
        let mut row_ky = Vec::with_capacity(n_rows);
        let mut row_first = Vec::with_capacity(n_rows);
        let mut row_last = Vec::with_capacity(n_rows);
        let mut cur_kz = 0usize;
        for (idx, &(ky, kz, first, last)) in band.rows.iter().enumerate() {
            let kzu = kz as usize;
            while cur_kz < kzu {
                kz_end[cur_kz] = idx as u32;
                cur_kz += 1;
                kz_start[cur_kz] = idx as u32;
            }
            row_ky.push(ky as i32);
            row_first.push(first);
            row_last.push(last);
        }
        kz_end[cur_kz] = n_rows as u32;
        for z in (cur_kz + 1)..deep {
            kz_start[z] = n_rows as u32;
            kz_end[z] = n_rows as u32;
        }
        let max_rows_per_kz = kz_start
            .iter()
            .zip(&kz_end)
            .map(|(a, b)| b.saturating_sub(*a) as usize)
            .max()
            .unwrap_or(0);
        BandGpu {
            reach_band,
            deep,
            n_rows: n_rows.max(1),
            max_rows_per_kz,
            k_xyz: upload_i32(client, &k_xyz),
            kx: upload_i32(client, &kx),
            weight: upload_f32(client, &band.weight),
            kz_start: upload_u32(client, &kz_start),
            kz_end: upload_u32(client, &kz_end),
            row_ky: upload_i32(client, &row_ky),
            row_first: upload_u32(client, &row_first),
            row_last: upload_u32(client, &row_last),
        }
    }
}

fn pack_refs_2b(refs: &[cc::Reference]) -> (Vec<f32>, Vec<f32>, usize) {
    let vol = refs[0].re.len();
    let mut re = Vec::with_capacity(refs.len() * vol);
    let mut im = Vec::with_capacity(refs.len() * vol);
    for r in refs {
        re.extend_from_slice(&r.re);
        im.extend_from_slice(&r.im);
    }
    (re, im, vol)
}

fn pack_turns_2rt(rots: &[Mat]) -> Vec<f32> {
    let mut out = Vec::with_capacity(rots.len() * 9);
    for r in rots {
        for i in 0..3 {
            for j in 0..3 {
                out.push((2.0 * r[j][i]) as f32);
            }
        }
    }
    out
}

/// Which algorithm to use for 3D-band global scoring (`reach <= 2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlobalAlgo {
    /// Design 1A: Fused separable 3D shift-DFT CubeCL kernel (CubeDim = 32).
    Separable,
    /// Design 1B: Shifted-particle contiguous GEMM (`Tensor::matmul`) + fused peak kernel.
    Gemm,
}

impl GpuCtx {
    /// Global 3D-band search over `rotations` for all particles using `algo`.
    /// Returns per-particle top candidates `(score, rot_idx, [tx, ty, tz])` (up to `GPU_TOPK`
    /// per particle), ready for exact CPU `Best::add` angular deduplication.
    #[allow(clippy::too_many_arguments)]
    pub fn global_search(
        &mut self,
        engine: &Engine,
        on_band: &[cc::Reference],
        prepared: &[(Prepared, Vec<f32>)],
        set_of: &[usize],
        has_views: &[bool],
        rotations: &[Mat],
        reach: usize,
        fall_axis: &[f32],
        free: bool,
        algo: GlobalAlgo,
    ) -> Result<Vec<Vec<(f32, usize, [f64; 3])>>> {
        let p_total = prepared.len();
        let n_rots = rotations.len();
        let m = engine.band.k.len();
        if p_total == 0 || n_rots == 0 || m == 0 {
            return Ok(vec![vec![]; p_total]);
        }
        let s = reach.min(engine.n / 2 - 1);
        anyhow::ensure!(engine.n.is_power_of_two(), "GPU global_search requires power-of-2 box (got {})", engine.n);
        anyhow::ensure!(s <= 2, "GPU global_search supports reach <= 2 (got {s})");
        let side = 2 * s + 1;
        let big = 2 * engine.n;
        let vol = big * big * big;
        let n_sets = on_band.len();

        let (ref_re_host, ref_im_host, _) = pack_refs_2b(on_band);
        let ref_re = upload_f32(&self.client, &ref_re_host);
        let ref_im = upload_f32(&self.client, &ref_im_host);
        let band_gpu = BandGpu::upload(&self.client, engine);
        let (wc_host, ws_host) = build_wave_tables(engine.band.reach, s as i32, engine.n);
        let wave_c = upload_f32(&self.client, &wc_host);
        let wave_s = upload_f32(&self.client, &ws_host);
        let h_fall = upload_f32(&self.client, fall_axis);

        let k_keep = GPU_TOPK.min(n_rots);
        // Per-particle top-K accumulator on host (merged from per-chunk GPU top-K).
        let mut results: Vec<Vec<(f32, usize, [f64; 3])>> = vec![Vec::new(); p_total];

        // Group active particles by fold `set_of[i]`.
        let mut fold_particles: Vec<Vec<usize>> = vec![vec![]; n_sets];
        for i in 0..p_total {
            if has_views[i] {
                fold_particles[set_of[i]].push(i);
            }
        }

        let rots_2rt = pack_turns_2rt(rotations);
        let h_rots_all = upload_f32(&self.client, &rots_2rt);

        let shifts_cube = side * side * side;
        let use_gemm = algo == GlobalAlgo::Gemm && s <= 2;

        // Precompute shift offsets for GEMM mode: `[shifts_cube * 3]` i32.
        let (h_shift_xyz, h_prior_s) = if use_gemm {
            let mut sxyz = Vec::with_capacity(shifts_cube * 3);
            let mut ps = Vec::with_capacity(shifts_cube);
            for tz in 0..side {
                for ty in 0..side {
                    for tx in 0..side {
                        sxyz.push(tx as i32 - s as i32);
                        sxyz.push(ty as i32 - s as i32);
                        sxyz.push(tz as i32 - s as i32);
                        ps.push(fall_axis[tx] + fall_axis[ty] + fall_axis[tz]);
                    }
                }
            }
            (Some(upload_i32(&self.client, &sxyz)), Some(upload_f32(&self.client, &ps)))
        } else {
            (None, None)
        };

        // Rotation batch size (multiple of 32 for full warp occupancy): keep turned refs + output scores compact.
        let r_batch_raw = (GLOBAL_SCRATCH_TARGET / (3 * m * 4).max(1)).clamp(64, 2048);
        let r_batch_max = ((r_batch_raw / 32) * 32).max(32).min(n_rots);

        for (fold, pids) in fold_particles.iter().enumerate() {
            if pids.is_empty() {
                continue;
            }
            let pf = pids.len();
            // Pack this fold's particles `[pf, m]`.
            let mut xr_h = Vec::with_capacity(pf * m);
            let mut xi_h = Vec::with_capacity(pf * m);
            let mut w_h = Vec::with_capacity(pf * m);
            for &pi in pids {
                xr_h.extend_from_slice(&prepared[pi].0.re);
                xi_h.extend_from_slice(&prepared[pi].0.im);
                w_h.extend_from_slice(&prepared[pi].1);
            }
            let h_xr = upload_f32(&self.client, &xr_h);
            let h_xi = upload_f32(&self.client, &xi_h);
            let h_w = upload_f32(&self.client, &w_h);

            // Accumulate all `n_rots` scores & shifts for this fold on GPU: `[pf, n_rots, 4]`
            // OR chunk by particle if `pf * n_rots * 16` exceeds 96 MB.
            let p_chunk_max = if use_gemm {
                let by_xshift = (GLOBAL_SCRATCH_TARGET / (shifts_cube * 2 * m * 4).max(1)).max(1);
                let by_scores = ((96usize << 20) / (n_rots * 16).max(1)).max(1);
                by_xshift.min(by_scores).min(pf)
            } else {
                ((96usize << 20) / (n_rots * 16).max(1)).max(1).min(pf)
            };

            let extra_est = (n_sets * vol * 8 + pf * m * 12 + r_batch_max * m * 12 + p_chunk_max * n_rots * 16) as u64;
            self.check_budget(extra_est)?;

            // Allocate reusable turned-ref scratch (`[2*m, rb]` + `[m, rb]`, shared by both GEMM and coalesced Separable).
            let h_turn_a = alloc_f32(&self.client, 2 * m * r_batch_max);
            let h_turn_b = alloc_f32(&self.client, m * r_batch_max);

            if use_gemm {
                // Allocate per-fold full `[pf, n_rots]` score+shift? Better: chunk over `r0`
                // and reduce top-K on GPU per `(p_chunk, r_batch)` or keep `[pf, n_rots]` scores on GPU
                // when `pf * n_rots * 16 <= 96 MB` (for TS_026: 101 * 4392 * 16 = 7.1 MB!!).
                // Wait: keeping `[pf, n_rots * 4]` on GPU for the fold is ONLY 7.1 MB (or chunked in `p_chunk_out`)
                // and lets us do ONE single GPU top-K kernel + ONE readback per fold!
                let p_out_chunk = ((96usize << 20) / (n_rots * 16).max(1)).max(1).min(pf);
                let h_out_all = alloc_f32(&self.client, p_out_chunk * n_rots * 4);
                let h_topk_sc = alloc_f32(&self.client, p_out_chunk * k_keep);
                let h_topk_idx = alloc_u32(&self.client, p_out_chunk * k_keep);
                let h_topk_t = alloc_f32(&self.client, p_out_chunk * k_keep * 3);

                let h_sxyz = h_shift_xyz.as_ref().unwrap();
                let h_ps = h_prior_s.as_ref().unwrap();

                for p0_out in (0..pf).step_by(p_out_chunk) {
                    let p1_out = (p0_out + p_out_chunk).min(pf);
                    let po = p1_out - p0_out;
                    // For each rotation batch: turn once, share across all particle sub-chunks in `p0_out..p1_out`.
                    for r0 in (0..n_rots).step_by(r_batch_max) {
                        let rb = (n_rots - r0).min(r_batch_max);
                        // 1) Turn `rb` rotations of fold `fold` into `P_ri[2*m, rb]` and `P_p2[m, rb]`.
                        let total_t = rb * m;
                        let (cc_t, gx_t) = fold_grid(total_t.div_ceil(256));
                        kernels::tmv_sta_turn_band_mr::launch(
                            &self.client,
                            cc_t,
                            CubeDim::new_1d(256),
                            unsafe { BufferArg::from_raw_parts(ref_re.clone(), n_sets * vol) },
                            unsafe { BufferArg::from_raw_parts(ref_im.clone(), n_sets * vol) },
                            unsafe { BufferArg::from_raw_parts(band_gpu.k_xyz.clone(), m * 3) },
                            unsafe { BufferArg::from_raw_parts(band_gpu.weight.clone(), m) },
                            unsafe { BufferArg::from_raw_parts(h_rots_all.clone(), n_rots * 9) },
                            unsafe { BufferArg::from_raw_parts(h_turn_a.clone(), 2 * m * rb) },
                            unsafe { BufferArg::from_raw_parts(h_turn_b.clone(), m * rb) },
                            fold as u32,
                            r0 as u32,
                            rb as u32,
                            m as u32,
                            big as u32,
                            vol as u32,
                            gx_t,
                        );

                        let p_ri_t = wrap_2d_f32(&self.client, &self.cube_dev, h_turn_a.clone(), 2 * m, rb);
                        let p_p2_t = wrap_2d_f32(&self.client, &self.cube_dev, h_turn_b.clone(), m, rb);

                        for dp in (0..po).step_by(p_chunk_max) {
                            let pc = (po - dp).min(p_chunk_max);
                            let p_abs = p0_out + dp;
                            // 2) Materialize `X_shifted[pc * S, 2*m]` and `W_slice[pc, m]`.
                            let h_xsh = alloc_f32(&self.client, pc * shifts_cube * 2 * m);
                            let h_wsub = alloc_f32(&self.client, pc * m);
                            let total_sh = pc * shifts_cube * m;
                            let (cc_sh, gx_sh) = fold_grid(total_sh.div_ceil(256));
                            kernels::tmv_sta_shift_particles::launch(
                                &self.client,
                                cc_sh,
                                CubeDim::new_1d(256),
                                unsafe { BufferArg::from_raw_parts(h_xr.clone(), pf * m) },
                                unsafe { BufferArg::from_raw_parts(h_xi.clone(), pf * m) },
                                unsafe { BufferArg::from_raw_parts(h_w.clone(), pf * m) },
                                unsafe { BufferArg::from_raw_parts(band_gpu.k_xyz.clone(), m * 3) },
                                unsafe { BufferArg::from_raw_parts(h_sxyz.clone(), shifts_cube * 3) },
                                unsafe { BufferArg::from_raw_parts(h_xsh.clone(), pc * shifts_cube * 2 * m) },
                                unsafe { BufferArg::from_raw_parts(h_wsub.clone(), pc * m) },
                                p_abs as u32,
                                pc as u32,
                                shifts_cube as u32,
                                m as u32,
                                engine.n as u32,
                                gx_sh,
                            );

                            // 3) Hardware-accelerated contiguous GEMMs.
                            let xsh_t = wrap_2d_f32(&self.client, &self.cube_dev, h_xsh, pc * shifts_cube, 2 * m);
                            let wsub_t = wrap_2d_f32(&self.client, &self.cube_dev, h_wsub, pc, m);
                            let c_handle = unwrap_contiguous_f32(xsh_t.matmul(p_ri_t.clone()))?;
                            let pow_handle = unwrap_contiguous_f32(wsub_t.matmul(p_p2_t.clone()))?;

                            // 4) Fused shift-cube peak + parabola + LLR into `h_out_all[(dp + p) * n_rots + r0 + r]`.
                            let total_pr = pc * rb;
                            let (cc_pk, gx_pk) = fold_grid(total_pr.div_ceil(128));
                            kernels::tmv_sta_shift_peak::launch(
                                &self.client,
                                cc_pk,
                                CubeDim::new_1d(128),
                                unsafe { BufferArg::from_raw_parts(c_handle, pc * shifts_cube * rb) },
                                unsafe { BufferArg::from_raw_parts(pow_handle, pc * rb) },
                                unsafe { BufferArg::from_raw_parts(h_ps.clone(), shifts_cube) },
                                unsafe { BufferArg::from_raw_parts(h_out_all.clone(), p_out_chunk * n_rots * 4) },
                                dp as u32,
                                pc as u32,
                                r0 as u32,
                                rb as u32,
                                n_rots as u32,
                                side as u32,
                                s as i32,
                                free as u32,
                                gx_pk,
                            );
                        }
                    }

                    // 5) GPU per-particle top-K selection (1 sync for entire fold chunk!).
                    let (cc_tk, gx_tk) = fold_grid(po);
                    kernels::tmv_sta_select_topk::launch(
                        &self.client,
                        cc_tk,
                        CubeDim::new_1d(128),
                        unsafe { BufferArg::from_raw_parts(h_out_all.clone(), p_out_chunk * n_rots * 4) },
                        unsafe { BufferArg::from_raw_parts(h_topk_sc.clone(), p_out_chunk * k_keep) },
                        unsafe { BufferArg::from_raw_parts(h_topk_idx.clone(), p_out_chunk * k_keep) },
                        unsafe { BufferArg::from_raw_parts(h_topk_t.clone(), p_out_chunk * k_keep * 3) },
                        po as u32,
                        n_rots as u32,
                        k_keep as u32,
                        gx_tk,
                    );

                    let sc = download_f32(&self.client, h_topk_sc.clone(), po * k_keep)?;
                    let idx = download_u32(&self.client, h_topk_idx.clone(), po * k_keep)?;
                    let tv = download_f32(&self.client, h_topk_t.clone(), po * k_keep * 3)?;
                    for local_p in 0..po {
                        let pi = pids[p0_out + local_p];
                        let mut list = Vec::with_capacity(k_keep);
                        for k_i in 0..k_keep {
                            let off = local_p * k_keep + k_i;
                            let r_idx = idx[off] as usize;
                            if r_idx < n_rots && sc[off].is_finite() {
                                list.push((
                                    sc[off],
                                    r_idx,
                                    [tv[off * 3] as f64, tv[off * 3 + 1] as f64, tv[off * 3 + 2] as f64],
                                ));
                            }
                        }
                        results[pi] = list;
                    }
                }
            } else {
                // Design 1A: Coalesced Warp-Across-Rotations fused separable 3D shift-DFT (`CubeDim = 32`, 0 barriers!).
                let p_out_chunk = ((96usize << 20) / (n_rots * 16).max(1)).max(1).min(pf);
                let h_out_all = alloc_f32(&self.client, p_out_chunk * n_rots * 4);
                let h_topk_sc = alloc_f32(&self.client, p_out_chunk * k_keep);
                let h_topk_idx = alloc_u32(&self.client, p_out_chunk * k_keep);
                let h_topk_t = alloc_f32(&self.client, p_out_chunk * k_keep * 3);

                for p0_out in (0..pf).step_by(p_out_chunk) {
                    let p1_out = (p0_out + p_out_chunk).min(pf);
                    let po = p1_out - p0_out;
                    for r0 in (0..n_rots).step_by(r_batch_max) {
                        let rb = (n_rots - r0).min(r_batch_max);
                        let total_t = rb * m;
                        let (cc_t, gx_t) = fold_grid(total_t.div_ceil(256));
                        kernels::tmv_sta_turn_band_mr::launch(
                            &self.client,
                            cc_t,
                            CubeDim::new_1d(256),
                            unsafe { BufferArg::from_raw_parts(ref_re.clone(), n_sets * vol) },
                            unsafe { BufferArg::from_raw_parts(ref_im.clone(), n_sets * vol) },
                            unsafe { BufferArg::from_raw_parts(band_gpu.k_xyz.clone(), m * 3) },
                            unsafe { BufferArg::from_raw_parts(band_gpu.weight.clone(), m) },
                            unsafe { BufferArg::from_raw_parts(h_rots_all.clone(), n_rots * 9) },
                            unsafe { BufferArg::from_raw_parts(h_turn_a.clone(), 2 * m * rb) },
                            unsafe { BufferArg::from_raw_parts(h_turn_b.clone(), m * rb) },
                            fold as u32,
                            r0 as u32,
                            rb as u32,
                            m as u32,
                            big as u32,
                            vol as u32,
                            gx_t,
                        );

                        let r_tiles = rb.div_ceil(32);
                        let (cc_s, gx_s) = fold_grid(po * r_tiles);
                        kernels::tmv_sta_score_band_sep::launch(
                            &self.client,
                            cc_s,
                            CubeDim::new_1d(32),
                            unsafe { BufferArg::from_raw_parts(h_xr.clone(), pf * m) },
                            unsafe { BufferArg::from_raw_parts(h_xi.clone(), pf * m) },
                            unsafe { BufferArg::from_raw_parts(h_w.clone(), pf * m) },
                            unsafe { BufferArg::from_raw_parts(h_turn_a.clone(), 2 * m * rb) },
                            unsafe { BufferArg::from_raw_parts(band_gpu.kx.clone(), m) },
                            unsafe { BufferArg::from_raw_parts(band_gpu.kz_start.clone(), band_gpu.deep) },
                            unsafe { BufferArg::from_raw_parts(band_gpu.kz_end.clone(), band_gpu.deep) },
                            unsafe { BufferArg::from_raw_parts(band_gpu.row_ky.clone(), band_gpu.n_rows) },
                            unsafe { BufferArg::from_raw_parts(band_gpu.row_first.clone(), band_gpu.n_rows) },
                            unsafe { BufferArg::from_raw_parts(band_gpu.row_last.clone(), band_gpu.n_rows) },
                            unsafe { BufferArg::from_raw_parts(wave_c.clone(), wc_host.len()) },
                            unsafe { BufferArg::from_raw_parts(wave_s.clone(), ws_host.len()) },
                            unsafe { BufferArg::from_raw_parts(h_fall.clone(), side) },
                            unsafe { BufferArg::from_raw_parts(h_out_all.clone(), p_out_chunk * n_rots * 4) },
                            p0_out as u32,
                            po as u32,
                            r0 as u32,
                            rb as u32,
                            r_tiles as u32,
                            n_rots as u32,
                            m as u32,
                            band_gpu.deep as u32,
                            band_gpu.reach_band,
                            free as u32,
                            gx_s,
                            side,
                        );
                    }

                    let (cc_tk, gx_tk) = fold_grid(po);
                    kernels::tmv_sta_select_topk::launch(
                        &self.client,
                        cc_tk,
                        CubeDim::new_1d(128),
                        unsafe { BufferArg::from_raw_parts(h_out_all.clone(), p_out_chunk * n_rots * 4) },
                        unsafe { BufferArg::from_raw_parts(h_topk_sc.clone(), p_out_chunk * k_keep) },
                        unsafe { BufferArg::from_raw_parts(h_topk_idx.clone(), p_out_chunk * k_keep) },
                        unsafe { BufferArg::from_raw_parts(h_topk_t.clone(), p_out_chunk * k_keep * 3) },
                        po as u32,
                        n_rots as u32,
                        k_keep as u32,
                        gx_tk,
                    );

                    let sc = download_f32(&self.client, h_topk_sc.clone(), po * k_keep)?;
                    let idx = download_u32(&self.client, h_topk_idx.clone(), po * k_keep)?;
                    let tv = download_f32(&self.client, h_topk_t.clone(), po * k_keep * 3)?;
                    for local_p in 0..po {
                        let pi = pids[p0_out + local_p];
                        let mut list = Vec::with_capacity(k_keep);
                        for k_i in 0..k_keep {
                            let off = local_p * k_keep + k_i;
                            let r_idx = idx[off] as usize;
                            if r_idx < n_rots && sc[off].is_finite() {
                                list.push((
                                    sc[off],
                                    r_idx,
                                    [tv[off * 3] as f64, tv[off * 3 + 1] as f64, tv[off * 3 + 2] as f64],
                                ));
                            }
                        }
                        results[pi] = list;
                    }
                }
            }
        }
        Ok(results)
    }

    /// Scores ALL `(particle, rotation)` pairs for a small test/comparison grid and returns
    /// dense `[P * R]` `(score, [tx, ty, tz])` (used by unit tests to check per-item parity).
    #[allow(clippy::too_many_arguments)]
    pub fn global_scores_dense(
        &mut self,
        engine: &Engine,
        on_band: &[cc::Reference],
        prepared: &[(Prepared, Vec<f32>)],
        set_of: &[usize],
        rotations: &[Mat],
        reach: usize,
        fall_axis: &[f32],
        free: bool,
        algo: GlobalAlgo,
    ) -> Result<Vec<(f32, [f64; 3])>> {
        let p_total = prepared.len();
        let n_rots = rotations.len();
        let m = engine.band.k.len();
        let s = reach.min(engine.n / 2 - 1);
        let side = 2 * s + 1;
        let big = 2 * engine.n;
        let vol = big * big * big;
        let n_sets = on_band.len();
        let (ref_re_host, ref_im_host, _) = pack_refs_2b(on_band);
        let ref_re = upload_f32(&self.client, &ref_re_host);
        let ref_im = upload_f32(&self.client, &ref_im_host);
        let band_gpu = BandGpu::upload(&self.client, engine);
        let (wc_host, ws_host) = build_wave_tables(engine.band.reach, s as i32, engine.n);
        let wave_c = upload_f32(&self.client, &wc_host);
        let wave_s = upload_f32(&self.client, &ws_host);
        let h_fall = upload_f32(&self.client, fall_axis);
        let h_rots = upload_f32(&self.client, &pack_turns_2rt(rotations));
        let mut out = vec![(0f32, [0.0; 3]); p_total * n_rots];
        let shifts_cube = side * side * side;
        for fold in 0..n_sets {
            let pids: Vec<usize> = (0..p_total).filter(|&i| set_of[i] == fold).collect();
            if pids.is_empty() {
                continue;
            }
            let pf = pids.len();
            let mut xr_h = Vec::with_capacity(pf * m);
            let mut xi_h = Vec::with_capacity(pf * m);
            let mut w_h = Vec::with_capacity(pf * m);
            for &pi in &pids {
                xr_h.extend_from_slice(&prepared[pi].0.re);
                xi_h.extend_from_slice(&prepared[pi].0.im);
                w_h.extend_from_slice(&prepared[pi].1);
            }
            let h_xr = upload_f32(&self.client, &xr_h);
            let h_xi = upload_f32(&self.client, &xi_h);
            let h_w = upload_f32(&self.client, &w_h);
            let h_out = alloc_f32(&self.client, pf * n_rots * 4);
            if algo == GlobalAlgo::Gemm && s <= 2 {
                let mut sxyz = Vec::with_capacity(shifts_cube * 3);
                let mut ps = Vec::with_capacity(shifts_cube);
                for tz in 0..side {
                    for ty in 0..side {
                        for tx in 0..side {
                            sxyz.push(tx as i32 - s as i32);
                            sxyz.push(ty as i32 - s as i32);
                            sxyz.push(tz as i32 - s as i32);
                            ps.push(fall_axis[tx] + fall_axis[ty] + fall_axis[tz]);
                        }
                    }
                }
                let h_sxyz = upload_i32(&self.client, &sxyz);
                let h_ps = upload_f32(&self.client, &ps);
                let h_pri = alloc_f32(&self.client, 2 * m * n_rots);
                let h_pp2 = alloc_f32(&self.client, m * n_rots);
                let (cc_t, gx_t) = fold_grid((n_rots * m).div_ceil(256));
                kernels::tmv_sta_turn_band_mr::launch(
                    &self.client,
                    cc_t,
                    CubeDim::new_1d(256),
                    unsafe { BufferArg::from_raw_parts(ref_re.clone(), n_sets * vol) },
                    unsafe { BufferArg::from_raw_parts(ref_im.clone(), n_sets * vol) },
                    unsafe { BufferArg::from_raw_parts(band_gpu.k_xyz.clone(), m * 3) },
                    unsafe { BufferArg::from_raw_parts(band_gpu.weight.clone(), m) },
                    unsafe { BufferArg::from_raw_parts(h_rots.clone(), n_rots * 9) },
                    unsafe { BufferArg::from_raw_parts(h_pri.clone(), 2 * m * n_rots) },
                    unsafe { BufferArg::from_raw_parts(h_pp2.clone(), m * n_rots) },
                    fold as u32,
                    0,
                    n_rots as u32,
                    m as u32,
                    big as u32,
                    vol as u32,
                    gx_t,
                );
                let h_xsh = alloc_f32(&self.client, pf * shifts_cube * 2 * m);
                let h_wsub = alloc_f32(&self.client, pf * m);
                let (cc_sh, gx_sh) = fold_grid((pf * shifts_cube * m).div_ceil(256));
                kernels::tmv_sta_shift_particles::launch(
                    &self.client,
                    cc_sh,
                    CubeDim::new_1d(256),
                    unsafe { BufferArg::from_raw_parts(h_xr, pf * m) },
                    unsafe { BufferArg::from_raw_parts(h_xi, pf * m) },
                    unsafe { BufferArg::from_raw_parts(h_w, pf * m) },
                    unsafe { BufferArg::from_raw_parts(band_gpu.k_xyz.clone(), m * 3) },
                    unsafe { BufferArg::from_raw_parts(h_sxyz, shifts_cube * 3) },
                    unsafe { BufferArg::from_raw_parts(h_xsh.clone(), pf * shifts_cube * 2 * m) },
                    unsafe { BufferArg::from_raw_parts(h_wsub.clone(), pf * m) },
                    0,
                    pf as u32,
                    shifts_cube as u32,
                    m as u32,
                    engine.n as u32,
                    gx_sh,
                );
                let p_ri_t = wrap_2d_f32(&self.client, &self.cube_dev, h_pri, 2 * m, n_rots);
                let p_p2_t = wrap_2d_f32(&self.client, &self.cube_dev, h_pp2, m, n_rots);
                let xsh_t = wrap_2d_f32(&self.client, &self.cube_dev, h_xsh, pf * shifts_cube, 2 * m);
                let wsub_t = wrap_2d_f32(&self.client, &self.cube_dev, h_wsub, pf, m);
                let c_h = unwrap_contiguous_f32(xsh_t.matmul(p_ri_t))?;
                let pow_h = unwrap_contiguous_f32(wsub_t.matmul(p_p2_t))?;
                let (cc_pk, gx_pk) = fold_grid((pf * n_rots).div_ceil(128));
                kernels::tmv_sta_shift_peak::launch(
                    &self.client,
                    cc_pk,
                    CubeDim::new_1d(128),
                    unsafe { BufferArg::from_raw_parts(c_h, pf * shifts_cube * n_rots) },
                    unsafe { BufferArg::from_raw_parts(pow_h, pf * n_rots) },
                    unsafe { BufferArg::from_raw_parts(h_ps, shifts_cube) },
                    unsafe { BufferArg::from_raw_parts(h_out.clone(), pf * n_rots * 4) },
                    0,
                    pf as u32,
                    0,
                    n_rots as u32,
                    n_rots as u32,
                    side as u32,
                    s as i32,
                    free as u32,
                    gx_pk,
                );
            } else {
                let h_pri = alloc_f32(&self.client, 2 * m * n_rots);
                let h_pp2 = alloc_f32(&self.client, m * n_rots);
                let (cc_t, gx_t) = fold_grid((n_rots * m).div_ceil(256));
                kernels::tmv_sta_turn_band_mr::launch(
                    &self.client,
                    cc_t,
                    CubeDim::new_1d(256),
                    unsafe { BufferArg::from_raw_parts(ref_re.clone(), n_sets * vol) },
                    unsafe { BufferArg::from_raw_parts(ref_im.clone(), n_sets * vol) },
                    unsafe { BufferArg::from_raw_parts(band_gpu.k_xyz.clone(), m * 3) },
                    unsafe { BufferArg::from_raw_parts(band_gpu.weight.clone(), m) },
                    unsafe { BufferArg::from_raw_parts(h_rots.clone(), n_rots * 9) },
                    unsafe { BufferArg::from_raw_parts(h_pri.clone(), 2 * m * n_rots) },
                    unsafe { BufferArg::from_raw_parts(h_pp2, m * n_rots) },
                    fold as u32,
                    0,
                    n_rots as u32,
                    m as u32,
                    big as u32,
                    vol as u32,
                    gx_t,
                );
                let r_tiles = n_rots.div_ceil(32);
                let (cc_s, gx_s) = fold_grid(pf * r_tiles);
                kernels::tmv_sta_score_band_sep::launch(
                    &self.client,
                    cc_s,
                    CubeDim::new_1d(32),
                    unsafe { BufferArg::from_raw_parts(h_xr, pf * m) },
                    unsafe { BufferArg::from_raw_parts(h_xi, pf * m) },
                    unsafe { BufferArg::from_raw_parts(h_w, pf * m) },
                    unsafe { BufferArg::from_raw_parts(h_pri, 2 * m * n_rots) },
                    unsafe { BufferArg::from_raw_parts(band_gpu.kx.clone(), m) },
                    unsafe { BufferArg::from_raw_parts(band_gpu.kz_start.clone(), band_gpu.deep) },
                    unsafe { BufferArg::from_raw_parts(band_gpu.kz_end.clone(), band_gpu.deep) },
                    unsafe { BufferArg::from_raw_parts(band_gpu.row_ky.clone(), band_gpu.n_rows) },
                    unsafe { BufferArg::from_raw_parts(band_gpu.row_first.clone(), band_gpu.n_rows) },
                    unsafe { BufferArg::from_raw_parts(band_gpu.row_last.clone(), band_gpu.n_rows) },
                    unsafe { BufferArg::from_raw_parts(wave_c.clone(), wc_host.len()) },
                    unsafe { BufferArg::from_raw_parts(wave_s.clone(), ws_host.len()) },
                    unsafe { BufferArg::from_raw_parts(h_fall.clone(), side) },
                    unsafe { BufferArg::from_raw_parts(h_out.clone(), pf * n_rots * 4) },
                    0,
                    pf as u32,
                    0,
                    n_rots as u32,
                    r_tiles as u32,
                    n_rots as u32,
                    m as u32,
                    band_gpu.deep as u32,
                    band_gpu.reach_band,
                    free as u32,
                    gx_s,
                    side,
                );
            }
            let raw = download_f32(&self.client, h_out, pf * n_rots * 4)?;
            for (lp, &pi) in pids.iter().enumerate() {
                for r in 0..n_rots {
                    let off = (lp * n_rots + r) * 4;
                    out[pi * n_rots + r] = (raw[off], [raw[off + 1] as f64, raw[off + 2] as f64, raw[off + 3] as f64]);
                }
            }
        }
        Ok(out)
    }

    /// Position pre-lock (`place`) on GPU: computes shift cubes over `rotations` (`grid(30°)`),
    /// `scatter`, `logsumexp` over orientations + pick prior, and returns `Option<([f64; 3], f64)>`
    /// per particle (`(delta_t, scatter)`). Single readback of `4 * P` floats!
    #[allow(clippy::too_many_arguments)]
    pub fn place_search(
        &mut self,
        engine: &Engine,
        on_band: &[cc::Reference],
        prepared: &[(Prepared, Vec<f32>)],
        set_of: &[usize],
        has_views: &[bool],
        rotations: &[Mat],
        about: &[[f64; 3]],
        pick_centre: &[[f64; 3]],
        reach: usize,
        prior_fall: f64,
        free: bool,
    ) -> Result<Vec<Option<([f64; 3], f64)>>> {
        let p_total = prepared.len();
        let n_rots = rotations.len();
        let m = engine.band.k.len();
        if p_total == 0 || n_rots == 0 || m == 0 {
            return Ok(vec![None; p_total]);
        }
        let s = reach.min(engine.n / 2 - 1);
        let side = 2 * s + 1;
        let shifts_cube = side * side * side;
        let big = 2 * engine.n;
        let vol = big * big * big;
        let n_sets = on_band.len();

        let (ref_re_host, ref_im_host, _) = pack_refs_2b(on_band);
        let ref_re = upload_f32(&self.client, &ref_re_host);
        let ref_im = upload_f32(&self.client, &ref_im_host);
        let band_gpu = BandGpu::upload(&self.client, engine);
        anyhow::ensure!(engine.n.is_power_of_two(), "GPU place_search requires power-of-2 box (got {})", engine.n);
        anyhow::ensure!(
            band_gpu.max_rows_per_kz * side <= 1024,
            "GPU place_search shared table overflow: rows={} * side={} > 1024",
            band_gpu.max_rows_per_kz,
            side
        );
        let (wc_host, ws_host) = build_wave_tables(engine.band.reach, s as i32, engine.n);
        let wave_c = upload_f32(&self.client, &wc_host);
        let wave_s = upload_f32(&self.client, &ws_host);
        let h_rots = upload_f32(&self.client, &pack_turns_2rt(rotations));

        let mut xr_h = Vec::with_capacity(p_total * m);
        let mut xi_h = Vec::with_capacity(p_total * m);
        let mut w_h = Vec::with_capacity(p_total * m);
        let mut delta_h = Vec::with_capacity(p_total * 3);
        for i in 0..p_total {
            xr_h.extend_from_slice(&prepared[i].0.re);
            xi_h.extend_from_slice(&prepared[i].0.im);
            w_h.extend_from_slice(&prepared[i].1);
            for a in 0..3 {
                delta_h.push((about[i][a] - pick_centre[i][a]) as f32);
            }
        }
        let h_xr = upload_f32(&self.client, &xr_h);
        let h_xi = upload_f32(&self.client, &xi_h);
        let h_w = upload_f32(&self.client, &w_h);
        let h_delta = upload_f32(&self.client, &delta_h);

        let place_target = PLACE_SCRATCH_TARGET.min((self.available_extra_bytes() as usize / 2).max(16 << 20));
        let p_chunk_max = (place_target / (n_rots * shifts_cube * 4).max(1)).clamp(1, 64);
        let extra_est = (n_sets * vol * 8 + p_total * m * 12 + n_rots * m * 8 + p_chunk_max * n_rots * shifts_cube * 4) as u64;
        self.check_budget(extra_est)?;

        let h_turn_re = alloc_f32(&self.client, n_rots * m);
        let h_turn_im = alloc_f32(&self.client, n_rots * m);
        let h_cubes = alloc_f32(&self.client, p_chunk_max * n_rots * shifts_cube);
        let h_powers = alloc_f32(&self.client, p_chunk_max * n_rots);
        let h_out = alloc_f32(&self.client, p_total * 4);

        let mut fold_particles: Vec<Vec<usize>> = vec![vec![]; n_sets];
        for i in 0..p_total {
            if has_views[i] {
                fold_particles[set_of[i]].push(i);
            }
        }

        // Enqueue all folds & chunks without syncing; ONE single readback of `[P, 4]` at end!
        for (fold, pids) in fold_particles.iter().enumerate() {
            if pids.is_empty() {
                continue;
            }
            let (cc_t, gx_t) = fold_grid((n_rots * m).div_ceil(256));
            kernels::tmv_sta_turn_band_rm::launch(
                &self.client,
                cc_t,
                CubeDim::new_1d(256),
                unsafe { BufferArg::from_raw_parts(ref_re.clone(), n_sets * vol) },
                unsafe { BufferArg::from_raw_parts(ref_im.clone(), n_sets * vol) },
                unsafe { BufferArg::from_raw_parts(band_gpu.k_xyz.clone(), m * 3) },
                unsafe { BufferArg::from_raw_parts(band_gpu.weight.clone(), m) },
                unsafe { BufferArg::from_raw_parts(h_rots.clone(), n_rots * 9) },
                unsafe { BufferArg::from_raw_parts(h_turn_re.clone(), n_rots * m) },
                unsafe { BufferArg::from_raw_parts(h_turn_im.clone(), n_rots * m) },
                fold as u32,
                0,
                n_rots as u32,
                m as u32,
                big as u32,
                vol as u32,
                gx_t,
            );

            for chunk in pids.chunks(p_chunk_max) {
                let pc = chunk.len();
                let pids_u32: Vec<u32> = chunk.iter().map(|&i| i as u32).collect();
                let h_pids = upload_u32(&self.client, &pids_u32);
                // 1) Compute full shift cubes + power for `(pc × n_rots)` pairs.
                let (cc_c, gx_c) = fold_grid(pc * n_rots);
                kernels::tmv_sta_place_cubes::launch(
                    &self.client,
                    cc_c,
                    CubeDim::new_1d(256),
                    unsafe { BufferArg::from_raw_parts(h_xr.clone(), p_total * m) },
                    unsafe { BufferArg::from_raw_parts(h_xi.clone(), p_total * m) },
                    unsafe { BufferArg::from_raw_parts(h_w.clone(), p_total * m) },
                    unsafe { BufferArg::from_raw_parts(h_pids.clone(), pc) },
                    unsafe { BufferArg::from_raw_parts(h_turn_re.clone(), n_rots * m) },
                    unsafe { BufferArg::from_raw_parts(h_turn_im.clone(), n_rots * m) },
                    unsafe { BufferArg::from_raw_parts(band_gpu.kx.clone(), m) },
                    unsafe { BufferArg::from_raw_parts(band_gpu.kz_start.clone(), band_gpu.deep) },
                    unsafe { BufferArg::from_raw_parts(band_gpu.kz_end.clone(), band_gpu.deep) },
                    unsafe { BufferArg::from_raw_parts(band_gpu.row_ky.clone(), band_gpu.n_rows) },
                    unsafe { BufferArg::from_raw_parts(band_gpu.row_first.clone(), band_gpu.n_rows) },
                    unsafe { BufferArg::from_raw_parts(band_gpu.row_last.clone(), band_gpu.n_rows) },
                    unsafe { BufferArg::from_raw_parts(wave_c.clone(), wc_host.len()) },
                    unsafe { BufferArg::from_raw_parts(wave_s.clone(), ws_host.len()) },
                    unsafe { BufferArg::from_raw_parts(h_cubes.clone(), p_chunk_max * n_rots * shifts_cube) },
                    unsafe { BufferArg::from_raw_parts(h_powers.clone(), p_chunk_max * n_rots) },
                    pc as u32,
                    n_rots as u32,
                    m as u32,
                    band_gpu.deep as u32,
                    band_gpu.reach_band,
                    side as u32,
                    shifts_cube as u32,
                    gx_c,
                );
                // 2) Reduce over `n_rots` orientations -> `(t[0], t[1], t[2], scatter)` per particle.
                let (cc_r, gx_r) = fold_grid(pc);
                kernels::tmv_sta_place_reduce::launch(
                    &self.client,
                    cc_r,
                    CubeDim::new_1d(256),
                    unsafe { BufferArg::from_raw_parts(h_cubes.clone(), p_chunk_max * n_rots * shifts_cube) },
                    unsafe { BufferArg::from_raw_parts(h_powers.clone(), p_chunk_max * n_rots) },
                    unsafe { BufferArg::from_raw_parts(h_pids, pc) },
                    unsafe { BufferArg::from_raw_parts(h_delta.clone(), p_total * 3) },
                    unsafe { BufferArg::from_raw_parts(h_out.clone(), p_total * 4) },
                    pc as u32,
                    n_rots as u32,
                    side as u32,
                    s as i32,
                    shifts_cube as u32,
                    prior_fall as f32,
                    free as u32,
                    gx_r,
                );
            }
        }

        let raw = download_f32(&self.client, h_out, p_total * 4)?;
        let mut out = vec![None; p_total];
        for i in 0..p_total {
            if has_views[i] {
                let off = i * 4;
                out[i] = Some(([raw[off] as f64, raw[off + 1] as f64, raw[off + 2] as f64], raw[off + 3] as f64));
            }
        }
        Ok(out)
    }

    /// Local 3D-band search (`stage.local`): scores arbitrary per-particle candidate rotations
    /// `items: &[(particle_idx, rot)]` directly on GPU with on-the-fly trilinear reference lookup.
    /// Single readback of `4 * items.len()` floats!
    #[allow(clippy::too_many_arguments)]
    pub fn local_search(
        &mut self,
        engine: &Engine,
        on_band: &[cc::Reference],
        prepared: &[(Prepared, Vec<f32>)],
        set_of: &[usize],
        items: &[(usize, Mat)],
        reach: usize,
        fall_axis: &[f32],
        free: bool,
    ) -> Result<Vec<(f32, [f64; 3])>> {
        let n_items = items.len();
        let p_total = prepared.len();
        let m = engine.band.k.len();
        if n_items == 0 || p_total == 0 || m == 0 {
            return Ok(vec![]);
        }
        let s = reach.min(engine.n / 2 - 1);
        anyhow::ensure!(engine.n.is_power_of_two(), "GPU local_search requires power-of-2 box (got {})", engine.n);
        anyhow::ensure!(s <= 4, "GPU local_search supports reach <= 4 (got {s})");
        let side = 2 * s + 1;
        let big = 2 * engine.n;
        let vol = big * big * big;
        let n_sets = on_band.len();

        // Chunk particles so `prepared` GPU buffers stay within `LOCAL_PREPARED_TARGET`
        // (essential for `b = 64` at large `P` and high `low_pass`).
        let local_target = LOCAL_PREPARED_TARGET.min((self.available_extra_bytes() as usize / 2).max(16 << 20));
        let p_chunk_max = (local_target / (m * 12).max(1)).clamp(1, p_total);
        let n_chunks = p_total.div_ceil(p_chunk_max);
        let mut chunk_items: Vec<Vec<(usize, usize, Mat)>> = vec![Vec::new(); n_chunks];
        for (orig_idx, &(pi, r)) in items.iter().enumerate() {
            chunk_items[pi / p_chunk_max].push((orig_idx, pi, r));
        }
        let max_chunk_items = chunk_items.iter().map(|c| c.len()).max().unwrap_or(0);
        let extra_est = (n_sets * vol * 8 + p_chunk_max * m * 12 + max_chunk_items * 60) as u64;
        self.check_budget(extra_est)?;

        let (ref_re_host, ref_im_host, _) = pack_refs_2b(on_band);
        let ref_re = upload_f32(&self.client, &ref_re_host);
        let ref_im = upload_f32(&self.client, &ref_im_host);
        let band_gpu = BandGpu::upload(&self.client, engine);
        anyhow::ensure!(
            band_gpu.max_rows_per_kz <= 64,
            "GPU local_search shared table overflow: rows={} > 64",
            band_gpu.max_rows_per_kz
        );
        let (wc_host, ws_host) = build_wave_tables(engine.band.reach, s as i32, engine.n);
        let wave_c = upload_f32(&self.client, &wc_host);
        let wave_s = upload_f32(&self.client, &ws_host);
        let h_fall = upload_f32(&self.client, fall_axis);

        let mut out = vec![(0f32, [0.0; 3]); n_items];
        for (chunk_idx, citems) in chunk_items.iter().enumerate() {
            if citems.is_empty() {
                continue;
            }
            let p0 = chunk_idx * p_chunk_max;
            let p1 = (p0 + p_chunk_max).min(p_total);
            let pc = p1 - p0;
            let mut xr_h = Vec::with_capacity(pc * m);
            let mut xi_h = Vec::with_capacity(pc * m);
            let mut w_h = Vec::with_capacity(pc * m);
            for (p, w) in &prepared[p0..p1] {
                xr_h.extend_from_slice(&p.re);
                xi_h.extend_from_slice(&p.im);
                w_h.extend_from_slice(w);
            }
            let h_xr = upload_f32(&self.client, &xr_h);
            let h_xi = upload_f32(&self.client, &xi_h);
            let h_w = upload_f32(&self.client, &w_h);

            let nc = citems.len();
            let mut item_p = Vec::with_capacity(nc);
            let mut item_s = Vec::with_capacity(nc);
            let mut item_r = Vec::with_capacity(nc * 9);
            for &(_, pi, ref r) in citems {
                item_p.push((pi - p0) as u32);
                item_s.push(set_of[pi] as u32);
                for i in 0..3 {
                    for j in 0..3 {
                        item_r.push((2.0 * r[j][i]) as f32);
                    }
                }
            }
            let h_ip = upload_u32(&self.client, &item_p);
            let h_is = upload_u32(&self.client, &item_s);
            let h_ir = upload_f32(&self.client, &item_r);
            let h_out = alloc_f32(&self.client, nc * 4);

            let (cc, gx) = fold_grid(nc);
            kernels::tmv_sta_local_fused::launch(
                &self.client,
                cc,
                CubeDim::new_1d(32),
                unsafe { BufferArg::from_raw_parts(ref_re.clone(), n_sets * vol) },
                unsafe { BufferArg::from_raw_parts(ref_im.clone(), n_sets * vol) },
                unsafe { BufferArg::from_raw_parts(h_xr, pc * m) },
                unsafe { BufferArg::from_raw_parts(h_xi, pc * m) },
                unsafe { BufferArg::from_raw_parts(h_w, pc * m) },
                unsafe { BufferArg::from_raw_parts(h_ip, nc) },
                unsafe { BufferArg::from_raw_parts(h_is, nc) },
                unsafe { BufferArg::from_raw_parts(h_ir, nc * 9) },
                unsafe { BufferArg::from_raw_parts(band_gpu.k_xyz.clone(), m * 3) },
                unsafe { BufferArg::from_raw_parts(band_gpu.weight.clone(), m) },
                unsafe { BufferArg::from_raw_parts(band_gpu.kz_start.clone(), band_gpu.deep) },
                unsafe { BufferArg::from_raw_parts(band_gpu.kz_end.clone(), band_gpu.deep) },
                unsafe { BufferArg::from_raw_parts(band_gpu.row_ky.clone(), band_gpu.n_rows) },
                unsafe { BufferArg::from_raw_parts(band_gpu.row_first.clone(), band_gpu.n_rows) },
                unsafe { BufferArg::from_raw_parts(band_gpu.row_last.clone(), band_gpu.n_rows) },
                unsafe { BufferArg::from_raw_parts(wave_c.clone(), wc_host.len()) },
                unsafe { BufferArg::from_raw_parts(wave_s.clone(), ws_host.len()) },
                unsafe { BufferArg::from_raw_parts(h_fall.clone(), side) },
                unsafe { BufferArg::from_raw_parts(h_out.clone(), nc * 4) },
                nc as u32,
                m as u32,
                big as u32,
                vol as u32,
                band_gpu.deep as u32,
                band_gpu.reach_band,
                free as u32,
                gx,
                side,
            );

            let raw = download_f32(&self.client, h_out, nc * 4)?;
            for (k_i, &(orig_idx, _, _)) in citems.iter().enumerate() {
                let off = k_i * 4;
                out[orig_idx] = (raw[off], [raw[off + 1] as f64, raw[off + 2] as f64, raw[off + 3] as f64]);
            }
        }
        Ok(out)
    }

    /// Exact 2D-slice rescoring of all `(particle, candidate)` items on GPU:
    /// `items`: `(particle_idx, set_idx, rot, t0, prior)`.
    /// Returns `(score, t, cross, power)` per item with ONE single host sync!
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exact_rescore_batch(
        &mut self,
        projectors: &[Projector],
        whole: &Half,
        sub: &Sub,
        items: &[(usize, usize, Mat, [f64; 3], Prior)],
        free: bool,
    ) -> Result<Vec<(f64, [f64; 3], f64, f64)>> {
        let n_items = items.len();
        let ks = sub.half.len();
        if n_items == 0 || ks == 0 {
            return Ok(vec![(0.0, [0.0; 3], 0.0, 0.0); n_items]);
        }
        let st = self.stacks.as_ref().ok_or_else(|| anyhow!("resident stacks not uploaded"))?;
        let n_proj = projectors.len();
        let pn = projectors[0].n;
        let pad = projectors[0].pad as f32;
        let pvol = pn * pn * pn;
        let v_max = st.v_max;
        let k_whole = st.k;
        let b_f32 = whole.b as f32;

        let lim = sub.half.k.iter().map(|q| q[0].abs().max(q[1].abs())).fold(0f32, f32::max) as u32;
        anyhow::ensure!(lim <= 62, "exact_rescore GPU shared wave table supports lim <= 62 (got {lim})");

        let exact_target = EXACT_SCRATCH_TARGET.min((self.available_extra_bytes() as usize / 2).max(16 << 20));
        let b_items = (exact_target / (v_max * ks * 8).max(1)).clamp(1, 4096).min(n_items);
        let extra_est = (n_proj * pvol * 8 + b_items * v_max * ks * 8 + n_items * 96) as u64;
        self.check_budget(extra_est)?;

        // Re-borrow `st` after `check_budget`.
        let st = self.stacks.as_ref().unwrap();
        let mut proj_re_h = Vec::with_capacity(n_proj * pvol);
        let mut proj_im_h = Vec::with_capacity(n_proj * pvol);
        for p in projectors {
            let (r, i) = p.data();
            proj_re_h.extend_from_slice(r);
            proj_im_h.extend_from_slice(i);
        }
        let h_proj_re = upload_f32(&self.client, &proj_re_h);
        let h_proj_im = upload_f32(&self.client, &proj_im_h);

        let mut sub_k_h = Vec::with_capacity(ks * 2);
        for &[kx, ky] in &sub.half.k {
            sub_k_h.push(kx);
            sub_k_h.push(ky);
        }
        let h_sub_k = upload_f32(&self.client, &sub_k_h);
        let h_sub_from = upload_u32(&self.client, &sub.from);
        let h_sub_w = upload_f32(&self.client, &sub.weight);

        let mut ip_h = Vec::with_capacity(n_items);
        let mut is_h = Vec::with_capacity(n_items);
        let mut ir_h = Vec::with_capacity(n_items * 9);
        let mut it0_h = Vec::with_capacity(n_items * 3);
        let mut iprior_h = Vec::with_capacity(n_items * 4);
        for &(pi, si, ref r, t0, pr) in items {
            ip_h.push(pi as u32);
            is_h.push(si as u32);
            for row in 0..3 {
                for col in 0..3 {
                    ir_h.push(r[row][col] as f32);
                }
            }
            it0_h.extend_from_slice(&[t0[0] as f32, t0[1] as f32, t0[2] as f32]);
            iprior_h.extend_from_slice(&[pr.centre[0] as f32, pr.centre[1] as f32, pr.centre[2] as f32, pr.fall as f32]);
        }
        let h_ip = upload_u32(&self.client, &ip_h);
        let h_is = upload_u32(&self.client, &is_h);
        let h_ir = upload_f32(&self.client, &ir_h);
        let h_it0 = upload_f32(&self.client, &it0_h);
        let h_iprior = upload_f32(&self.client, &iprior_h);

        // Reusable scratch buffers for `b_items` at a time; all batches enqueued without intermediate syncs.
        let h_z_re = alloc_f32(&self.client, b_items * v_max * ks);
        let h_z_im = alloc_f32(&self.client, b_items * v_max * ks);
        let h_pow_v = alloc_f32(&self.client, b_items * v_max);
        let h_out = alloc_f32(&self.client, n_items * 6);

        for start in (0..n_items).step_by(b_items) {
            let cnt = (n_items - start).min(b_items);
            // Kernel E1: 1 workgroup per `(item_in_batch, view)` -> computes `z_re, z_im` and `pow_v`.
            let (cc1, gx1) = fold_grid(cnt * v_max);
            kernels::tmv_sta_exact_z::launch(
                &self.client,
                cc1,
                CubeDim::new_1d(128),
                unsafe { BufferArg::from_raw_parts(h_proj_re.clone(), n_proj * pvol) },
                unsafe { BufferArg::from_raw_parts(h_proj_im.clone(), n_proj * pvol) },
                unsafe { BufferArg::from_raw_parts(st.y_re.clone(), st.n_particles * v_max * k_whole) },
                unsafe { BufferArg::from_raw_parts(st.y_im.clone(), st.n_particles * v_max * k_whole) },
                unsafe { BufferArg::from_raw_parts(st.w.clone(), st.n_particles * v_max * k_whole) },
                unsafe { BufferArg::from_raw_parts(st.n_views.clone(), st.n_particles) },
                unsafe { BufferArg::from_raw_parts(st.view_gidx.clone(), st.n_particles * v_max) },
                unsafe { BufferArg::from_raw_parts(st.skip_mask.clone(), st.n_particles * v_max) },
                unsafe { BufferArg::from_raw_parts(st.view_frames.clone(), st.total_views * 6) },
                unsafe { BufferArg::from_raw_parts(h_sub_k.clone(), ks * 2) },
                unsafe { BufferArg::from_raw_parts(h_sub_from.clone(), ks) },
                unsafe { BufferArg::from_raw_parts(h_sub_w.clone(), ks) },
                unsafe { BufferArg::from_raw_parts(h_ip.clone(), n_items) },
                unsafe { BufferArg::from_raw_parts(h_is.clone(), n_items) },
                unsafe { BufferArg::from_raw_parts(h_ir.clone(), n_items * 9) },
                unsafe { BufferArg::from_raw_parts(h_z_re.clone(), b_items * v_max * ks) },
                unsafe { BufferArg::from_raw_parts(h_z_im.clone(), b_items * v_max * ks) },
                unsafe { BufferArg::from_raw_parts(h_pow_v.clone(), b_items * v_max) },
                start as u32,
                cnt as u32,
                v_max as u32,
                k_whole as u32,
                ks as u32,
                pn as u32,
                pvol as u32,
                pad,
                gx1,
            );

            // Kernel E2: 1 workgroup per item (`CubeDim = 64`) -> 4-move 27-shift hill climb + parabola + `at_t`.
            let (cc2, gx2) = fold_grid(cnt);
            kernels::tmv_sta_exact_refine::launch(
                &self.client,
                cc2,
                CubeDim::new_1d(64),
                unsafe { BufferArg::from_raw_parts(h_z_re.clone(), b_items * v_max * ks) },
                unsafe { BufferArg::from_raw_parts(h_z_im.clone(), b_items * v_max * ks) },
                unsafe { BufferArg::from_raw_parts(h_pow_v.clone(), b_items * v_max) },
                unsafe { BufferArg::from_raw_parts(st.n_views.clone(), st.n_particles) },
                unsafe { BufferArg::from_raw_parts(st.view_gidx.clone(), st.n_particles * v_max) },
                unsafe { BufferArg::from_raw_parts(st.skip_mask.clone(), st.n_particles * v_max) },
                unsafe { BufferArg::from_raw_parts(st.view_cs.clone(), st.total_views * 2) },
                unsafe { BufferArg::from_raw_parts(h_sub_k.clone(), ks * 2) },
                unsafe { BufferArg::from_raw_parts(h_ip.clone(), n_items) },
                unsafe { BufferArg::from_raw_parts(h_it0.clone(), n_items * 3) },
                unsafe { BufferArg::from_raw_parts(h_iprior.clone(), n_items * 4) },
                unsafe { BufferArg::from_raw_parts(h_out.clone(), n_items * 6) },
                start as u32,
                cnt as u32,
                v_max as u32,
                ks as u32,
                lim,
                b_f32,
                free as u32,
                gx2,
            );
        }

        let raw = download_f32(&self.client, h_out, n_items * 6)?;
        Ok((0..n_items)
            .map(|i| {
                let off = i * 6;
                (
                    raw[off] as f64,
                    [raw[off + 1] as f64, raw[off + 2] as f64, raw[off + 3] as f64],
                    raw[off + 4] as f64,
                    raw[off + 5] as f64,
                )
            })
            .collect())
    }

    /// Evaluates per-view `(cross, power)` for a batch of `(particle_idx, set_idx, rot, t)` on GPU
    /// (matches `tilt_align::per_view` for every view `n` of each particle).
    pub(super) fn per_view_batch(
        &mut self,
        projectors: &[Projector],
        whole: &Half,
        sub: &Sub,
        items: &[(usize, usize, Mat, [f64; 3])],
    ) -> Result<Vec<Vec<(f64, f64)>>> {
        let n_items = items.len();
        let ks = sub.half.len();
        if n_items == 0 {
            return Ok(vec![]);
        }
        let st = self.stacks.as_ref().ok_or_else(|| anyhow!("resident stacks not uploaded"))?;
        let v_max = st.v_max;
        let k_whole = st.k;
        let n_proj = projectors.len();
        let pn = projectors[0].n;
        let pad = projectors[0].pad as f32;
        let pvol = pn * pn * pn;
        let b_f32 = whole.b as f32;

        let extra_est = (n_proj * pvol * 8 + n_items * v_max * 8 + n_items * 64) as u64;
        self.check_budget(extra_est)?;
        let st = self.stacks.as_ref().unwrap();

        let mut proj_re_h = Vec::with_capacity(n_proj * pvol);
        let mut proj_im_h = Vec::with_capacity(n_proj * pvol);
        for p in projectors {
            let (r, i) = p.data();
            proj_re_h.extend_from_slice(r);
            proj_im_h.extend_from_slice(i);
        }
        let h_proj_re = upload_f32(&self.client, &proj_re_h);
        let h_proj_im = upload_f32(&self.client, &proj_im_h);
        let mut sub_k_h = Vec::with_capacity(ks * 2);
        for &[kx, ky] in &sub.half.k {
            sub_k_h.push(kx);
            sub_k_h.push(ky);
        }
        let h_sub_k = upload_f32(&self.client, &sub_k_h);
        let h_sub_from = upload_u32(&self.client, &sub.from);
        let h_sub_w = upload_f32(&self.client, &sub.weight);

        let mut ip_h = Vec::with_capacity(n_items);
        let mut is_h = Vec::with_capacity(n_items);
        let mut ir_h = Vec::with_capacity(n_items * 9);
        let mut it_h = Vec::with_capacity(n_items * 3);
        for &(pi, si, ref r, t) in items {
            ip_h.push(pi as u32);
            is_h.push(si as u32);
            for row in 0..3 {
                for col in 0..3 {
                    ir_h.push(r[row][col] as f32);
                }
            }
            it_h.extend_from_slice(&[t[0] as f32, t[1] as f32, t[2] as f32]);
        }
        let h_ip = upload_u32(&self.client, &ip_h);
        let h_is = upload_u32(&self.client, &is_h);
        let h_ir = upload_f32(&self.client, &ir_h);
        let h_it = upload_f32(&self.client, &it_h);
        let h_out = alloc_f32(&self.client, n_items * v_max * 2);

        let (cc, gx) = fold_grid(n_items * v_max);
        kernels::tmv_sta_per_view::launch(
            &self.client,
            cc,
            CubeDim::new_1d(128),
            unsafe { BufferArg::from_raw_parts(h_proj_re, n_proj * pvol) },
            unsafe { BufferArg::from_raw_parts(h_proj_im, n_proj * pvol) },
            unsafe { BufferArg::from_raw_parts(st.y_re.clone(), st.n_particles * v_max * k_whole) },
            unsafe { BufferArg::from_raw_parts(st.y_im.clone(), st.n_particles * v_max * k_whole) },
            unsafe { BufferArg::from_raw_parts(st.w.clone(), st.n_particles * v_max * k_whole) },
            unsafe { BufferArg::from_raw_parts(st.n_views.clone(), st.n_particles) },
            unsafe { BufferArg::from_raw_parts(st.view_gidx.clone(), st.n_particles * v_max) },
            unsafe { BufferArg::from_raw_parts(st.view_frames.clone(), st.total_views * 6) },
            unsafe { BufferArg::from_raw_parts(st.view_cs.clone(), st.total_views * 2) },
            unsafe { BufferArg::from_raw_parts(h_sub_k, ks * 2) },
            unsafe { BufferArg::from_raw_parts(h_sub_from, ks) },
            unsafe { BufferArg::from_raw_parts(h_sub_w, ks) },
            unsafe { BufferArg::from_raw_parts(h_ip, n_items) },
            unsafe { BufferArg::from_raw_parts(h_is, n_items) },
            unsafe { BufferArg::from_raw_parts(h_ir, n_items * 9) },
            unsafe { BufferArg::from_raw_parts(h_it, n_items * 3) },
            unsafe { BufferArg::from_raw_parts(h_out.clone(), n_items * v_max * 2) },
            n_items as u32,
            v_max as u32,
            k_whole as u32,
            ks as u32,
            pn as u32,
            pvol as u32,
            pad,
            b_f32,
            gx,
        );

        let nv_host = download_u32(&self.client, st.n_views.clone(), st.n_particles)?;
        let raw = download_f32(&self.client, h_out, n_items * v_max * 2)?;
        let mut out = Vec::with_capacity(n_items);
        for (idx, &(pi, _, _, _)) in items.iter().enumerate() {
            let nv = nv_host[pi] as usize;
            let mut row = Vec::with_capacity(nv);
            for n in 0..nv {
                let off = (idx * v_max + n) * 2;
                row.push((raw[off] as f64, raw[off + 1] as f64));
            }
            out.push(row);
        }
        Ok(out)
    }

    /// G2: Fold-out Fourier accumulation (`Job::sums`) on GPU.
    /// Directly splats all weighted particle hypotheses from device-resident patch stacks
    /// into `n_folds` padded `Accum` grids via atomic add (native `Atomic<f32>` or CAS fallback),
    /// with ONE single readback!
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sums(
        &mut self,
        b: usize,
        pad: usize,
        n_folds: usize,
        whole: &Half,
        state: &[State],
        set_of: &[usize],
        sym: &[Mat],
    ) -> Result<Vec<Accum>> {
        let st = self.stacks.as_ref().ok_or_else(|| anyhow!("resident stacks not uploaded"))?;
        let n = b * pad;
        let vol = n * n * n;
        let total_vox = n_folds * vol;
        let k = whole.len();
        let v_max = st.v_max;

        let mut hyp_p = Vec::<u32>::new();
        let mut hyp_fold = Vec::<u32>::new();
        let mut hyp_wt = Vec::<f32>::new(); // [w, tx, ty, tz]
        let mut hyp_r = Vec::<f32>::new();  // [9] per hyp
        for (i, s) in state.iter().enumerate() {
            let fold = set_of[i] as u32;
            for h in &s.hyps {
                hyp_p.push(i as u32);
                hyp_fold.push(fold);
                hyp_wt.extend_from_slice(&[h.w as f32, h.t[0] as f32, h.t[1] as f32, h.t[2] as f32]);
                for row in 0..3 {
                    for col in 0..3 {
                        hyp_r.push(h.r[row][col] as f32);
                    }
                }
            }
        }
        let n_hyps = hyp_p.len();
        if n_hyps == 0 {
            return Ok((0..n_folds).map(|_| Accum::new(b, pad)).collect());
        }

        let max_hyps_chunk = (1_000_000_000usize / k.max(1)).max(1).min(n_hyps);
        let extra_est = (total_vox as u64) * 12 + (max_hyps_chunk as u64) * 64;
        self.check_budget(extra_est)?;

        let st = self.stacks.as_ref().unwrap();
        let mut k_h = Vec::with_capacity(k * 2);
        for &[kx, ky] in &whole.k {
            k_h.push(kx);
            k_h.push(ky);
        }
        let mut sym_h = Vec::with_capacity(sym.len() * 9);
        for g in sym {
            for row in 0..3 {
                for col in 0..3 {
                    sym_h.push(g[row][col] as f32);
                }
            }
        }
        let h_k = upload_f32(&self.client, &k_h);
        let h_sym = upload_f32(&self.client, &sym_h);

        // Allocate and zero the 3 flat accumulation buffers `[n_folds * vol]`.
        let h_re = alloc_f32(&self.client, total_vox);
        let h_im = alloc_f32(&self.client, total_vox);
        let h_den = alloc_f32(&self.client, total_vox);
        let (cc_z, gx_z) = fold_grid(total_vox.div_ceil(256));
        kernels::tmv_sta_zero3::launch(
            &self.client,
            cc_z,
            CubeDim::new_1d(256),
            unsafe { BufferArg::from_raw_parts(h_re.clone(), total_vox) },
            unsafe { BufferArg::from_raw_parts(h_im.clone(), total_vox) },
            unsafe { BufferArg::from_raw_parts(h_den.clone(), total_vox) },
            total_vox as u32,
            gx_z,
        );

        for h0 in (0..n_hyps).step_by(max_hyps_chunk) {
            let h1 = (h0 + max_hyps_chunk).min(n_hyps);
            let hc = h1 - h0;
            let h_hp = upload_u32(&self.client, &hyp_p[h0..h1]);
            let h_hf = upload_u32(&self.client, &hyp_fold[h0..h1]);
            let h_hwt = upload_f32(&self.client, &hyp_wt[h0 * 4..h1 * 4]);
            let h_hr = upload_f32(&self.client, &hyp_r[h0 * 9..h1 * 9]);
            let total_work = hc * k;
            let (cc_s, gx_s) = fold_grid(total_work.div_ceil(256));
            if self.supports_f32_atomic_add {
                kernels::tmv_sta_accum_splat_f32::launch(
                    &self.client,
                    cc_s,
                    CubeDim::new_1d(256),
                    unsafe { BufferArg::from_raw_parts(st.y_re.clone(), st.n_particles * v_max * k) },
                    unsafe { BufferArg::from_raw_parts(st.y_im.clone(), st.n_particles * v_max * k) },
                    unsafe { BufferArg::from_raw_parts(st.w.clone(), st.n_particles * v_max * k) },
                    unsafe { BufferArg::from_raw_parts(st.n_views.clone(), st.n_particles) },
                    unsafe { BufferArg::from_raw_parts(st.view_gidx.clone(), st.n_particles * v_max) },
                    unsafe { BufferArg::from_raw_parts(st.view_frames.clone(), st.total_views * 6) },
                    unsafe { BufferArg::from_raw_parts(st.view_cs.clone(), st.total_views * 2) },
                    unsafe { BufferArg::from_raw_parts(h_k.clone(), k * 2) },
                    unsafe { BufferArg::from_raw_parts(h_sym.clone(), sym.len() * 9) },
                    unsafe { BufferArg::from_raw_parts(h_hp, hc) },
                    unsafe { BufferArg::from_raw_parts(h_hf, hc) },
                    unsafe { BufferArg::from_raw_parts(h_hwt, hc * 4) },
                    unsafe { BufferArg::from_raw_parts(h_hr, hc * 9) },
                    unsafe { BufferArg::from_raw_parts(h_re.clone(), total_vox) },
                    unsafe { BufferArg::from_raw_parts(h_im.clone(), total_vox) },
                    unsafe { BufferArg::from_raw_parts(h_den.clone(), total_vox) },
                    hc as u32,
                    v_max as u32,
                    k as u32,
                    sym.len() as u32,
                    n as u32,
                    vol as u32,
                    pad as f32,
                    b as f32,
                    gx_s,
                );
            } else {
                kernels::tmv_sta_accum_splat_cas::launch(
                    &self.client,
                    cc_s,
                    CubeDim::new_1d(256),
                    unsafe { BufferArg::from_raw_parts(st.y_re.clone(), st.n_particles * v_max * k) },
                    unsafe { BufferArg::from_raw_parts(st.y_im.clone(), st.n_particles * v_max * k) },
                    unsafe { BufferArg::from_raw_parts(st.w.clone(), st.n_particles * v_max * k) },
                    unsafe { BufferArg::from_raw_parts(st.n_views.clone(), st.n_particles) },
                    unsafe { BufferArg::from_raw_parts(st.view_gidx.clone(), st.n_particles * v_max) },
                    unsafe { BufferArg::from_raw_parts(st.view_frames.clone(), st.total_views * 6) },
                    unsafe { BufferArg::from_raw_parts(st.view_cs.clone(), st.total_views * 2) },
                    unsafe { BufferArg::from_raw_parts(h_k.clone(), k * 2) },
                    unsafe { BufferArg::from_raw_parts(h_sym.clone(), sym.len() * 9) },
                    unsafe { BufferArg::from_raw_parts(h_hp, hc) },
                    unsafe { BufferArg::from_raw_parts(h_hf, hc) },
                    unsafe { BufferArg::from_raw_parts(h_hwt, hc * 4) },
                    unsafe { BufferArg::from_raw_parts(h_hr, hc * 9) },
                    unsafe { BufferArg::from_raw_parts(h_re.clone(), total_vox) },
                    unsafe { BufferArg::from_raw_parts(h_im.clone(), total_vox) },
                    unsafe { BufferArg::from_raw_parts(h_den.clone(), total_vox) },
                    hc as u32,
                    v_max as u32,
                    k as u32,
                    sym.len() as u32,
                    n as u32,
                    vol as u32,
                    pad as f32,
                    b as f32,
                    gx_s,
                );
            }
        }

        // One single batched readback for all 3 buffers!
        let bufs = self.client.read(vec![h_re, h_im, h_den])?;
        anyhow::ensure!(bufs.len() == 3 && bufs.iter().all(|x| x.len() >= total_vox * 4), "GPU sums readback size mismatch");
        let to_vec = |raw: &[u8], off: usize| -> Vec<f32> {
            raw[off * 4..(off + vol) * 4]
                .chunks_exact(4)
                .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
                .collect()
        };
        let mut out = Vec::with_capacity(n_folds);
        for f in 0..n_folds {
            let off = f * vol;
            out.push(Accum {
                n,
                pad,
                b,
                re: to_vec(&bufs[0], off),
                im: to_vec(&bufs[1], off),
                den: to_vec(&bufs[2], off),
            });
        }
        Ok(out)
    }
}

/// Pure-CubeCL kernels (all buffers are flat, contiguous 1D `BufferArg` slices).
mod kernels {
    use burn_cubecl::cubecl;
    use cubecl::prelude::*;

    #[cube]
    fn llr_f32(c: f32, n: f32, free: u32) -> f32 {
        if free != 0u32 {
            if n > 0.0f32 {
                c * c.abs() / n
            } else {
                0.0f32
            }
        } else {
            2.0f32 * c - n
        }
    }

    #[cube]
    fn round_away(x: f32) -> i32 {
        if x >= 0.0f32 {
            i32::cast_from((x + 0.5f32).floor())
        } else {
            -i32::cast_from((0.5f32 - x).floor())
        }
    }

    #[cube]
    fn clamp_f32(v: f32, lo: f32, hi: f32) -> f32 {
        let a = if v < lo { lo } else { v };
        if a > hi { hi } else { a }
    }

    #[cube]
    fn clamp_i32(v: i32, lo: i32, hi: i32) -> i32 {
        let a = if v < lo { lo } else { v };
        if a > hi { hi } else { a }
    }

    #[cube]
    fn trilinear_wrapped(
        ref_re: &[f32],
        ref_im: &[f32],
        base: usize,
        qx: f32,
        qy: f32,
        qz: f32,
        big: usize,
        mask: i32,
    ) -> (f32, f32) {
        let fx = qx.floor();
        let fy = qy.floor();
        let fz = qz.floor();
        let dx = qx - fx;
        let dy = qy - fy;
        let dz = qz - fz;
        let ix0 = i32::cast_from(fx);
        let iy0 = i32::cast_from(fy);
        let iz0 = i32::cast_from(fz);
        let x0 = usize::cast_from(ix0 & mask);
        let x1 = usize::cast_from((ix0 + 1i32) & mask);
        let y0 = usize::cast_from(iy0 & mask);
        let y1 = usize::cast_from((iy0 + 1i32) & mask);
        let z0 = usize::cast_from(iz0 & mask);
        let z1 = usize::cast_from((iz0 + 1i32) & mask);

        let w00 = (1.0f32 - dz) * (1.0f32 - dy);
        let w01 = (1.0f32 - dz) * dy;
        let w10 = dz * (1.0f32 - dy);
        let w11 = dz * dy;
        let ox = 1.0f32 - dx;

        let r00 = base + (z0 * big + y0) * big;
        let r01 = base + (z0 * big + y1) * big;
        let r10 = base + (z1 * big + y0) * big;
        let r11 = base + (z1 * big + y1) * big;

        let vr = w00 * (ox * ref_re[r00 + x0] + dx * ref_re[r00 + x1])
            + w01 * (ox * ref_re[r01 + x0] + dx * ref_re[r01 + x1])
            + w10 * (ox * ref_re[r10 + x0] + dx * ref_re[r10 + x1])
            + w11 * (ox * ref_re[r11 + x0] + dx * ref_re[r11 + x1]);
        let vi = w00 * (ox * ref_im[r00 + x0] + dx * ref_im[r00 + x1])
            + w01 * (ox * ref_im[r01 + x0] + dx * ref_im[r01 + x1])
            + w10 * (ox * ref_im[r10 + x0] + dx * ref_im[r10 + x1])
            + w11 * (ox * ref_im[r11 + x0] + dx * ref_im[r11 + x1]);
        (vr, vi)
    }

    #[cube]
    fn trilinear_proj(
        proj_re: &[f32],
        proj_im: &[f32],
        base: usize,
        qx: f32,
        qy: f32,
        qz: f32,
        pn: usize,
        mask: i32,
        lim: f32,
    ) -> (f32, f32) {
        if qx.abs() > lim || qy.abs() > lim || qz.abs() > lim {
            (0.0f32, 0.0f32)
        } else {
            trilinear_wrapped(proj_re, proj_im, base, qx, qy, qz, pn, mask)
        }
    }

    /// Scale device-resident patch stacks in-place by per-view scale factor `f` (`y *= f`, `w *= f²`).
    #[cube(launch)]
    pub fn tmv_sta_scale_stacks(
        y_re: &mut [f32],
        y_im: &mut [f32],
        w: &mut [f32],
        n_views: &[u32],
        view_gidx: &[u32],
        factors: &[f32],
        v_max: u32,
        k: u32,
        len: u32,
        grid_x: u32,
    ) {
        let gid = (CUBE_POS_Y * grid_x + CUBE_POS_X) * 256u32 + UNIT_POS_X;
        if gid < len {
            let idx = usize::cast_from(gid);
            let kv = usize::cast_from(k);
            let vm = usize::cast_from(v_max);
            let slot = idx / kv;
            let p = slot / vm;
            let n = slot % vm;
            if n < usize::cast_from(n_views[p]) {
                let gidx = usize::cast_from(view_gidx[slot]);
                let f = factors[gidx];
                if f != 1.0f32 {
                    y_re[idx] *= f;
                    y_im[idx] *= f;
                    w[idx] *= f * f;
                }
            }
        }
    }

    /// Zero 3 flat f32 buffers in one launch.
    #[cube(launch)]
    pub fn tmv_sta_zero3(
        a: &mut [f32],
        b: &mut [f32],
        c: &mut [f32],
        len: u32,
        grid_x: u32,
    ) {
        let gid = (CUBE_POS_Y * grid_x + CUBE_POS_X) * 256u32 + UNIT_POS_X;
        if gid < len {
            let i = usize::cast_from(gid);
            a[i] = 0.0f32;
            b[i] = 0.0f32;
            c[i] = 0.0f32;
        }
    }

    /// Turn `rb` rotations of fold `fold` into `[rb, m]` layout (for Design 1A separable & `place`).
    #[cube(launch)]
    pub fn tmv_sta_turn_band_rm(
        ref_re: &[f32],
        ref_im: &[f32],
        band_k: &[i32],
        band_w: &[f32],
        rots: &[f32],
        out_re: &mut [f32],
        out_im: &mut [f32],
        fold: u32,
        r0: u32,
        rb: u32,
        m: u32,
        big: u32,
        vol: u32,
        grid_x: u32,
    ) {
        let gid = (CUBE_POS_Y * grid_x + CUBE_POS_X) * 256u32 + UNIT_POS_X;
        let total = rb * m;
        if gid < total {
            let r_loc = usize::cast_from(gid / m);
            let mi = usize::cast_from(gid % m);
            let r_abs = usize::cast_from(r0) + r_loc;
            let roff = r_abs * 9usize;
            let kx = f32::cast_from(band_k[mi * 3usize]);
            let ky = f32::cast_from(band_k[mi * 3usize + 1usize]);
            let kz = f32::cast_from(band_k[mi * 3usize + 2usize]);
            let qx = rots[roff] * kx + rots[roff + 1usize] * ky + rots[roff + 2usize] * kz;
            let qy = rots[roff + 3usize] * kx + rots[roff + 4usize] * ky + rots[roff + 5usize] * kz;
            let qz = rots[roff + 6usize] * kx + rots[roff + 7usize] * ky + rots[roff + 8usize] * kz;
            let base = usize::cast_from(fold) * usize::cast_from(vol);
            let big_u = usize::cast_from(big);
            let mask = i32::cast_from(big) - 1i32;
            let (vr, vi) = trilinear_wrapped(ref_re, ref_im, base, qx, qy, qz, big_u, mask);
            let bw = band_w[mi];
            let dst = usize::cast_from(gid);
            out_re[dst] = vr * bw;
            out_im[dst] = vi * bw;
        }
    }

    /// Turn `rb` rotations of fold `fold` into `[2*m, rb]` (`P_ri`) and `[m, rb]` (`P_p2`) for GEMM (Design 1B).
    #[cube(launch)]
    pub fn tmv_sta_turn_band_mr(
        ref_re: &[f32],
        ref_im: &[f32],
        band_k: &[i32],
        band_w: &[f32],
        rots: &[f32],
        out_ri: &mut [f32],
        out_p2: &mut [f32],
        fold: u32,
        r0: u32,
        rb: u32,
        m: u32,
        big: u32,
        vol: u32,
        grid_x: u32,
    ) {
        let gid = (CUBE_POS_Y * grid_x + CUBE_POS_X) * 256u32 + UNIT_POS_X;
        let total = rb * m;
        if gid < total {
            let mi = usize::cast_from(gid / rb);
            let r_loc = usize::cast_from(gid % rb);
            let r_abs = usize::cast_from(r0) + r_loc;
            let roff = r_abs * 9usize;
            let kx = f32::cast_from(band_k[mi * 3usize]);
            let ky = f32::cast_from(band_k[mi * 3usize + 1usize]);
            let kz = f32::cast_from(band_k[mi * 3usize + 2usize]);
            let qx = rots[roff] * kx + rots[roff + 1usize] * ky + rots[roff + 2usize] * kz;
            let qy = rots[roff + 3usize] * kx + rots[roff + 4usize] * ky + rots[roff + 5usize] * kz;
            let qz = rots[roff + 6usize] * kx + rots[roff + 7usize] * ky + rots[roff + 8usize] * kz;
            let base = usize::cast_from(fold) * usize::cast_from(vol);
            let big_u = usize::cast_from(big);
            let mask = i32::cast_from(big) - 1i32;
            let (vr, vi) = trilinear_wrapped(ref_re, ref_im, base, qx, qy, qz, big_u, mask);
            let bw = band_w[mi];
            let pr = vr * bw;
            let pi = vi * bw;
            let rb_u = usize::cast_from(rb);
            let m_u = usize::cast_from(m);
            let idx = mi * rb_u + r_loc;
            out_ri[idx] = pr;
            out_ri[(m_u + mi) * rb_u + r_loc] = pi;
            out_p2[idx] = pr * pr + pi * pi;
        }
    }

    /// Build phase-shifted particle matrix `X_shifted[pc * S, 2*m]` and `W_sub[pc, m]` for Design 1B GEMM.
    #[cube(launch)]
    pub fn tmv_sta_shift_particles(
        xr: &[f32],
        xi: &[f32],
        w: &[f32],
        band_k: &[i32],
        shift_xyz: &[i32],
        out_xsh: &mut [f32],
        out_w: &mut [f32],
        p_abs: u32,
        pc: u32,
        shifts_cube: u32,
        m: u32,
        n_box: u32,
        grid_x: u32,
    ) {
        let gid = (CUBE_POS_Y * grid_x + CUBE_POS_X) * 256u32 + UNIT_POS_X;
        let total = pc * shifts_cube * m;
        if gid < total {
            let mu = usize::cast_from(m);
            let su = usize::cast_from(shifts_cube);
            let mi = usize::cast_from(gid % m);
            let ps = usize::cast_from(gid / m);
            let p_loc = ps / su;
            let s_idx = ps % su;
            let src = (usize::cast_from(p_abs) + p_loc) * mu + mi;
            if s_idx == 0usize {
                out_w[p_loc * mu + mi] = w[src];
            }
            let kx = band_k[mi * 3usize];
            let ky = band_k[mi * 3usize + 1usize];
            let kz = band_k[mi * 3usize + 2usize];
            let tx = shift_xyz[s_idx * 3usize];
            let ty = shift_xyz[s_idx * 3usize + 1usize];
            let tz = shift_xyz[s_idx * 3usize + 2usize];
            let ni = i32::cast_from(n_box);
            let mask = ni - 1i32;
            let dot = (kx * tx + ky * ty + kz * tz) & mask;
            let angle = 6.283185307179586f32 * f32::cast_from(dot) / f32::cast_from(n_box);
            let ca = angle.cos();
            let sa = angle.sin();
            let a = xr[src];
            let b = xi[src];
            let row_base = ps * (2usize * mu);
            out_xsh[row_base + mi] = a * ca - b * sa;
            out_xsh[row_base + mu + mi] = a * sa + b * ca;
        }
    }

    /// Fused shift-cube peak + parabolic offset + LLR after Design 1B GEMM.
    /// `c_mat` has layout `[(p_loc * S + s_idx) * rb + r_loc]` (coalesced across `r_loc`!).
    #[cube(launch)]
    pub fn tmv_sta_shift_peak(
        c_mat: &[f32],
        pow_mat: &[f32],
        prior_s: &[f32],
        out_all: &mut [f32],
        dp: u32,
        pc: u32,
        r0: u32,
        rb: u32,
        n_rots: u32,
        side: u32,
        s_i32: i32,
        free: u32,
        grid_x: u32,
    ) {
        let gid = (CUBE_POS_Y * grid_x + CUBE_POS_X) * 128u32 + UNIT_POS_X;
        let total = pc * rb;
        if gid < total {
            let p_loc = usize::cast_from(gid / rb);
            let r_loc = usize::cast_from(gid % rb);
            let rb_u = usize::cast_from(rb);
            let sd = usize::cast_from(side);
            let s2 = sd * sd;
            let scube = s2 * sd;
            let base = p_loc * scube * rb_u + r_loc;

            let mut best_v = 0.0f32;
            best_v -= 3.4028234e38f32;
            let mut bx = 0usize;
            let mut by = 0usize;
            let mut bz = 0usize;
            for idx in 0..scube {
                let v = c_mat[base + idx * rb_u] - 0.5f32 * prior_s[idx];
                if v > best_v {
                    best_v = v;
                    bz = idx / s2;
                    let rem = idx % s2;
                    by = rem / sd;
                    bx = rem % sd;
                }
            }
            let mut tx = f32::cast_from(i32::cast_from(bx) - s_i32);
            let mut ty = f32::cast_from(i32::cast_from(by) - s_i32);
            let mut tz = f32::cast_from(i32::cast_from(bz) - s_i32);
            let bidx = bz * s2 + by * sd + bx;
            if bx > 0usize && bx + 1usize < sd {
                let lo = c_mat[base + (bidx - 1usize) * rb_u] - 0.5f32 * prior_s[bidx - 1usize];
                let hi = c_mat[base + (bidx + 1usize) * rb_u] - 0.5f32 * prior_s[bidx + 1usize];
                let d = lo - 2.0f32 * best_v + hi;
                if d < 0.0f32 {
                    tx += clamp_f32(0.5f32 * (lo - hi) / d, -0.5f32, 0.5f32);
                }
            }
            if by > 0usize && by + 1usize < sd {
                let lo = c_mat[base + (bidx - sd) * rb_u] - 0.5f32 * prior_s[bidx - sd];
                let hi = c_mat[base + (bidx + sd) * rb_u] - 0.5f32 * prior_s[bidx + sd];
                let d = lo - 2.0f32 * best_v + hi;
                if d < 0.0f32 {
                    ty += clamp_f32(0.5f32 * (lo - hi) / d, -0.5f32, 0.5f32);
                }
            }
            if bz > 0usize && bz + 1usize < sd {
                let lo = c_mat[base + (bidx - s2) * rb_u] - 0.5f32 * prior_s[bidx - s2];
                let hi = c_mat[base + (bidx + s2) * rb_u] - 0.5f32 * prior_s[bidx + s2];
                let d = lo - 2.0f32 * best_v + hi;
                if d < 0.0f32 {
                    tz += clamp_f32(0.5f32 * (lo - hi) / d, -0.5f32, 0.5f32);
                }
            }
            let lim_hi = i32::cast_from(side) - 1i32;
            let nx = usize::cast_from(clamp_i32(round_away(tx) + s_i32, 0i32, lim_hi));
            let ny = usize::cast_from(clamp_i32(round_away(ty) + s_i32, 0i32, lim_hi));
            let nz = usize::cast_from(clamp_i32(round_away(tz) + s_i32, 0i32, lim_hi));
            let nidx = nz * s2 + ny * sd + nx;
            let top = c_mat[base + nidx * rb_u];
            let prior = -prior_s[nidx];
            let power = pow_mat[p_loc * rb_u + r_loc];
            let score = llr_f32(top, power, free) + prior;

            let p_out = usize::cast_from(dp) + p_loc;
            let r_out = usize::cast_from(r0) + r_loc;
            let dst = (p_out * usize::cast_from(n_rots) + r_out) * 4usize;
            out_all[dst] = score;
            out_all[dst + 1usize] = tx;
            out_all[dst + 2usize] = ty;
            out_all[dst + 3usize] = tz;
        }
    }

    /// Design 1A: Coalesced Warp-Across-Rotations fused separable 3D shift-DFT (`CubeDim = 32`).
    /// 1 warp processes `(1 particle, 32 consecutive rotations)`:
    /// - Particle coeffs `(xr, xi, w)` and wave tables are uniform across all 32 lanes (broadcast).
    /// - Turned reference `p_ri[mi * rb + r]` and `p_ri[(m + mi) * rb + r]` are 100% coalesced across lanes.
    /// - Stride-32 shared arrays (`slot * 32 + tid`) are 100% bank-conflict-free with ZERO `sync_cube()`!
    /// Supports `side <= 5` (`reach <= 2`).
    #[cube(launch)]
    pub fn tmv_sta_score_band_sep(
        xr: &[f32],
        xi: &[f32],
        w: &[f32],
        p_ri: &[f32],
        band_kx: &[i32],
        kz_start: &[u32],
        kz_end: &[u32],
        row_ky: &[i32],
        row_first: &[u32],
        row_last: &[u32],
        wave_c: &[f32],
        wave_s: &[f32],
        fall_axis: &[f32],
        out_all: &mut [f32],
        p0_out: u32,
        po: u32,
        r0: u32,
        rb: u32,
        r_tiles: u32,
        n_rots: u32,
        m: u32,
        deep: u32,
        reach_band: i32,
        free: u32,
        grid_x: u32,
        #[comptime] side: usize,
    ) {
        let tile_id = CUBE_POS_Y * grid_x + CUBE_POS_X;
        if tile_id < po * r_tiles {
            let tid = usize::cast_from(UNIT_POS_X);
            let p_loc = usize::cast_from(tile_id / r_tiles);
            let r_tile = usize::cast_from(tile_id % r_tiles);
            let r_loc = r_tile * 32usize + tid;
            let rb_u = usize::cast_from(rb);
            let active = r_loc < rb_u;
            let r_safe = if active { r_loc } else { 0usize };
            let mu = usize::cast_from(m);
            let s2 = comptime!(side * side);
            let scube = comptime!(side * side * side);
            let s_i32 = comptime!((side as i32) / 2);
            let lim_hi = comptime!(side as i32 - 1);
            let p_base = (usize::cast_from(p0_out) + p_loc) * mu;

            let mut s_cube = Shared::<[f32]>::new_slice(comptime!(32usize * side * side * side));
            let mut s_pr = Shared::<[f32]>::new_slice(comptime!(32usize * side * side));
            let mut s_pi = Shared::<[f32]>::new_slice(comptime!(32usize * side * side));

            for ci in 0..scube {
                s_cube[ci * 32usize + tid] = 0.0f32;
            }
            let mut power = 0.0f32;

            for kz_u in 0..usize::cast_from(deep) {
                for slot in 0..s2 {
                    let off = slot * 32usize + tid;
                    s_pr[off] = 0.0f32;
                    s_pi[off] = 0.0f32;
                }
                let rs = usize::cast_from(kz_start[kz_u]);
                let re = usize::cast_from(kz_end[kz_u]);
                for row in rs..re {
                    let first = usize::cast_from(row_first[row]);
                    let last = usize::cast_from(row_last[row]);
                    let mut lr = Array::<f32>::new(side);
                    let mut li = Array::<f32>::new(side);
                    #[unroll]
                    for t in 0..side {
                        lr[t] = 0.0f32;
                        li[t] = 0.0f32;
                    }
                    for mi in first..last {
                        let a = xr[p_base + mi];
                        let b = xi[p_base + mi];
                        let wm = w[p_base + mi];
                        let pr = p_ri[mi * rb_u + r_safe];
                        let pi = p_ri[(mu + mi) * rb_u + r_safe];
                        power += wm * (pr * pr + pi * pi);
                        let cr = a * pr + b * pi;
                        let ci = b * pr - a * pi;
                        let kxo = usize::cast_from(band_kx[mi] + reach_band) * side;
                        #[unroll]
                        for tx in 0..side {
                            let wc = wave_c[kxo + tx];
                            let ws = wave_s[kxo + tx];
                            lr[tx] += cr * wc - ci * ws;
                            li[tx] += cr * ws + ci * wc;
                        }
                    }
                    let ky = row_ky[row];
                    let kyo = usize::cast_from(ky + reach_band) * side;
                    #[unroll]
                    for ty in 0..side {
                        let wc = wave_c[kyo + ty];
                        let ws = wave_s[kyo + ty];
                        #[unroll]
                        for tx in 0..side {
                            let off = (ty * side + tx) * 32usize + tid;
                            s_pr[off] += lr[tx] * wc - li[tx] * ws;
                            s_pi[off] += lr[tx] * ws + li[tx] * wc;
                        }
                    }
                }
                let kzo = usize::cast_from(i32::cast_from(kz_u) + reach_band) * side;
                #[unroll]
                for tz in 0..side {
                    let wc = wave_c[kzo + tz];
                    let ws = wave_s[kzo + tz];
                    for slot_xy in 0..s2 {
                        let off_xy = slot_xy * 32usize + tid;
                        let pr_y = s_pr[off_xy];
                        let pi_y = s_pi[off_xy];
                        let off_c = (tz * s2 + slot_xy) * 32usize + tid;
                        s_cube[off_c] += pr_y * wc - pi_y * ws;
                    }
                }
            }

            if active {
                let mut best_v = 0.0f32;
                best_v -= 3.4028234e38f32;
                let mut bx = 0usize;
                let mut by = 0usize;
                let mut bz = 0usize;
                for z in 0..side {
                    let fz = fall_axis[z];
                    for y in 0..side {
                        let off = 0.5f32 * (fz + fall_axis[y]);
                        for x in 0..side {
                            let idx = (z * side + y) * side + x;
                            let v = s_cube[idx * 32usize + tid] - (off + 0.5f32 * fall_axis[x]);
                            if v > best_v {
                                best_v = v;
                                bx = x;
                                by = y;
                                bz = z;
                            }
                        }
                    }
                }
                let mut tx = f32::cast_from(i32::cast_from(bx) - s_i32);
                let mut ty = f32::cast_from(i32::cast_from(by) - s_i32);
                let mut tz = f32::cast_from(i32::cast_from(bz) - s_i32);
                let bidx = bz * s2 + by * side + bx;
                if bx > 0usize && bx + 1usize < side {
                    let lo = s_cube[(bidx - 1usize) * 32usize + tid] - 0.5f32 * (fall_axis[bz] + fall_axis[by] + fall_axis[bx - 1usize]);
                    let hi = s_cube[(bidx + 1usize) * 32usize + tid] - 0.5f32 * (fall_axis[bz] + fall_axis[by] + fall_axis[bx + 1usize]);
                    let d = lo - 2.0f32 * best_v + hi;
                    if d < 0.0f32 {
                        tx += clamp_f32(0.5f32 * (lo - hi) / d, -0.5f32, 0.5f32);
                    }
                }
                if by > 0usize && by + 1usize < side {
                    let lo = s_cube[(bidx - side) * 32usize + tid] - 0.5f32 * (fall_axis[bz] + fall_axis[by - 1usize] + fall_axis[bx]);
                    let hi = s_cube[(bidx + side) * 32usize + tid] - 0.5f32 * (fall_axis[bz] + fall_axis[by + 1usize] + fall_axis[bx]);
                    let d = lo - 2.0f32 * best_v + hi;
                    if d < 0.0f32 {
                        ty += clamp_f32(0.5f32 * (lo - hi) / d, -0.5f32, 0.5f32);
                    }
                }
                if bz > 0usize && bz + 1usize < side {
                    let lo = s_cube[(bidx - s2) * 32usize + tid] - 0.5f32 * (fall_axis[bz - 1usize] + fall_axis[by] + fall_axis[bx]);
                    let hi = s_cube[(bidx + s2) * 32usize + tid] - 0.5f32 * (fall_axis[bz + 1usize] + fall_axis[by] + fall_axis[bx]);
                    let d = lo - 2.0f32 * best_v + hi;
                    if d < 0.0f32 {
                        tz += clamp_f32(0.5f32 * (lo - hi) / d, -0.5f32, 0.5f32);
                    }
                }
                let nx = usize::cast_from(clamp_i32(round_away(tx) + s_i32, 0i32, lim_hi));
                let ny = usize::cast_from(clamp_i32(round_away(ty) + s_i32, 0i32, lim_hi));
                let nz = usize::cast_from(clamp_i32(round_away(tz) + s_i32, 0i32, lim_hi));
                let nidx = nz * s2 + ny * side + nx;
                let top = s_cube[nidx * 32usize + tid];
                let prior = -(fall_axis[nx] + fall_axis[ny] + fall_axis[nz]);
                let score = llr_f32(top, power, free) + prior;

                let r_out = usize::cast_from(r0) + r_loc;
                let dst = (p_loc * usize::cast_from(n_rots) + r_out) * 4usize;
                out_all[dst] = score;
                out_all[dst + 1usize] = tx;
                out_all[dst + 2usize] = ty;
                out_all[dst + 3usize] = tz;
            }
        }
    }

    /// Per-particle top-K selection over `[po, n_rots, 4]` on GPU (`CubeDim = 128`, 1 workgroup per particle).
    /// Iteratively finds the global argmax across 128 threads (`k_keep <= 256` rounds of parallel max-reduce
    /// over `n_rots = 4392` -> ~0.3 ms total, downloading only `k_keep` items!).
    #[cube(launch)]
    pub fn tmv_sta_select_topk(
        all_scores: &[f32],
        out_sc: &mut [f32],
        out_idx: &mut [u32],
        out_t: &mut [f32],
        po: u32,
        n_rots: u32,
        k_keep: u32,
        grid_x: u32,
    ) {
        let p_loc = CUBE_POS_Y * grid_x + CUBE_POS_X;
        if p_loc < po {
            let tid = usize::cast_from(UNIT_POS_X);
            let nr = usize::cast_from(n_rots);
            let kk = usize::cast_from(k_keep);
            let p_base = usize::cast_from(p_loc) * nr * 4usize;

            let mut s_val = Shared::<[f32]>::new_slice(128usize);
            let mut s_arg = Shared::<[u32]>::new_slice(128usize);
            // Track already-picked indices in shared memory (`k_keep <= 256`).
            let mut s_picked = Shared::<[u32]>::new_slice(256usize);
            // Upper-bound threshold from the previous selection to speed skipping.
            let mut s_ceil = Shared::<[f32]>::new_slice(2usize);

            if tid == 0usize {
                s_ceil[0usize] = 3.4028234e38f32;
            }
            sync_cube();

            for rank in 0..kk {
                let ceil = s_ceil[0usize];
                let mut best_v = 0.0f32;
            best_v -= 3.4028234e38f32;
                let mut best_i = 0xFFFF_FFFFu32;
                let mut r = tid;
                while r < nr {
                    let v = all_scores[p_base + r * 4usize];
                    if v > best_v && v <= ceil {
                        // Check if `r` was already picked only when `v == ceil` or near ties.
                        let mut taken = 0u32;
                        let ru = u32::cast_from(r);
                        for prev in 0..rank {
                            if s_picked[prev] == ru {
                                taken = 1u32;
                            }
                        }
                        if taken == 0u32 {
                            best_v = v;
                            best_i = ru;
                        }
                    }
                    r += 128usize;
                }
                s_val[tid] = best_v;
                s_arg[tid] = best_i;
                sync_cube();

                let mut step = 64usize;
                while step > 0usize {
                    if tid < step {
                        let ov = s_val[tid + step];
                        let oi = s_arg[tid + step];
                        if ov > s_val[tid] || (ov == s_val[tid] && oi < s_arg[tid]) {
                            s_val[tid] = ov;
                            s_arg[tid] = oi;
                        }
                    }
                    sync_cube();
                    step /= 2usize;
                }

                if tid == 0usize {
                    let win_i = s_arg[0usize];
                    let win_v = s_val[0usize];
                    s_picked[rank] = win_i;
                    s_ceil[0usize] = win_v;
                    let dst = usize::cast_from(p_loc) * kk + rank;
                    out_sc[dst] = win_v;
                    out_idx[dst] = win_i;
                    if win_i != 0xFFFF_FFFFu32 {
                        let src = p_base + usize::cast_from(win_i) * 4usize;
                        out_t[dst * 3usize] = all_scores[src + 1usize];
                        out_t[dst * 3usize + 1usize] = all_scores[src + 2usize];
                        out_t[dst * 3usize + 2usize] = all_scores[src + 3usize];
                    } else {
                        out_t[dst * 3usize] = 0.0f32;
                        out_t[dst * 3usize + 1usize] = 0.0f32;
                        out_t[dst * 3usize + 2usize] = 0.0f32;
                    }
                }
                sync_cube();
            }
        }
    }

    /// Fused `local` 3D-band scoring: on-the-fly trilinear reference lookup + separable 3D shift DFT
    /// + shift prior + parabolic peak (`CubeDim = 32`, 1 warp per candidate `(particle, rot)`).
    /// Supports `side <= 9` (`reach <= 4`) and `max_rows_per_kz <= 64` (up to `b = 64` Nyquist).
    #[cube(launch)]
    pub fn tmv_sta_local_fused(
        ref_re: &[f32],
        ref_im: &[f32],
        xr: &[f32],
        xi: &[f32],
        w: &[f32],
        item_p: &[u32],
        item_s: &[u32],
        item_r: &[f32],
        band_k: &[i32],
        band_w: &[f32],
        kz_start: &[u32],
        kz_end: &[u32],
        row_ky: &[i32],
        row_first: &[u32],
        row_last: &[u32],
        wave_c: &[f32],
        wave_s: &[f32],
        fall_axis: &[f32],
        out: &mut [f32],
        n_items: u32,
        m: u32,
        big: u32,
        vol: u32,
        deep: u32,
        reach_band: i32,
        free: u32,
        grid_x: u32,
        #[comptime] side: usize,
    ) {
        let item_id = CUBE_POS_Y * grid_x + CUBE_POS_X;
        if item_id < n_items {
            let tid = usize::cast_from(UNIT_POS_X);
            let iid = usize::cast_from(item_id);
            let mu = usize::cast_from(m);
            let s2 = comptime!(side * side);
            let scube = comptime!(side * side * side);
            let s_i32 = comptime!((side as i32) / 2);
            let lim_hi = comptime!(side as i32 - 1);
            let p_base = usize::cast_from(item_p[iid]) * mu;
            let r_base = usize::cast_from(item_s[iid]) * usize::cast_from(vol);
            let roff = iid * 9usize;
            let r00 = item_r[roff];
            let r01 = item_r[roff + 1usize];
            let r02 = item_r[roff + 2usize];
            let r10 = item_r[roff + 3usize];
            let r11 = item_r[roff + 4usize];
            let r12 = item_r[roff + 5usize];
            let r20 = item_r[roff + 6usize];
            let r21 = item_r[roff + 7usize];
            let r22 = item_r[roff + 8usize];
            let big_u = usize::cast_from(big);
            let mask = i32::cast_from(big) - 1i32;

            let mut s_lr = Shared::<[f32]>::new_slice(comptime!(64usize * side));
            let mut s_li = Shared::<[f32]>::new_slice(comptime!(64usize * side));
            let mut s_cube = Shared::<[f32]>::new_slice(comptime!(side * side * side));
            let mut s_pow = Shared::<[f32]>::new_slice(32usize);

            let mut ci_init = tid;
            while ci_init < scube {
                s_cube[ci_init] = 0.0f32;
                ci_init += 32usize;
            }
            let mut my_pow = 0.0f32;
            sync_cube();

            for kz_u in 0..usize::cast_from(deep) {
                let rs = usize::cast_from(kz_start[kz_u]);
                let re = usize::cast_from(kz_end[kz_u]);
                let nr = re - rs;
                let mut ri = tid;
                while ri < nr {
                    let row = rs + ri;
                    let first = usize::cast_from(row_first[row]);
                    let last = usize::cast_from(row_last[row]);
                    let mut lr = Array::<f32>::new(side);
                    let mut li = Array::<f32>::new(side);
                    #[unroll]
                    for t in 0..side {
                        lr[t] = 0.0f32;
                        li[t] = 0.0f32;
                    }
                    for mi in first..last {
                        let kx_i = band_k[mi * 3usize];
                        let ky_i = band_k[mi * 3usize + 1usize];
                        let kz_i = band_k[mi * 3usize + 2usize];
                        let kx = f32::cast_from(kx_i);
                        let ky = f32::cast_from(ky_i);
                        let kz = f32::cast_from(kz_i);
                        let qx = r00 * kx + r01 * ky + r02 * kz;
                        let qy = r10 * kx + r11 * ky + r12 * kz;
                        let qz = r20 * kx + r21 * ky + r22 * kz;
                        let (vr, vi) = trilinear_wrapped(ref_re, ref_im, r_base, qx, qy, qz, big_u, mask);
                        let bw = band_w[mi];
                        let pr = vr * bw;
                        let pi = vi * bw;
                        let a = xr[p_base + mi];
                        let b = xi[p_base + mi];
                        my_pow += w[p_base + mi] * (pr * pr + pi * pi);
                        let cr = a * pr + b * pi;
                        let ci = b * pr - a * pi;
                        let kxo = usize::cast_from(kx_i + reach_band) * side;
                        #[unroll]
                        for tx in 0..side {
                            let wc = wave_c[kxo + tx];
                            let ws = wave_s[kxo + tx];
                            lr[tx] += cr * wc - ci * ws;
                            li[tx] += cr * ws + ci * wc;
                        }
                    }
                    #[unroll]
                    for tx in 0..side {
                        s_lr[ri * side + tx] = lr[tx];
                        s_li[ri * side + tx] = li[tx];
                    }
                    ri += 32usize;
                }
                sync_cube();

                let mut t_xy = tid;
                while t_xy < s2 {
                    let ty = t_xy / side;
                    let tx = t_xy % side;
                    let mut pr_y = 0.0f32;
                    let mut pi_y = 0.0f32;
                    for ri2 in 0..nr {
                        let ky = row_ky[rs + ri2];
                        let kyo = usize::cast_from(ky + reach_band) * side + ty;
                        let wc = wave_c[kyo];
                        let ws = wave_s[kyo];
                        let lr_v = s_lr[ri2 * side + tx];
                        let li_v = s_li[ri2 * side + tx];
                        pr_y += lr_v * wc - li_v * ws;
                        pi_y += lr_v * ws + li_v * wc;
                    }
                    let kzo = usize::cast_from(i32::cast_from(kz_u) + reach_band) * side;
                    #[unroll]
                    for tz in 0..side {
                        let wc = wave_c[kzo + tz];
                        let ws = wave_s[kzo + tz];
                        let idx = tz * s2 + t_xy;
                        s_cube[idx] += pr_y * wc - pi_y * ws;
                    }
                    t_xy += 32usize;
                }
                sync_cube();
            }

            s_pow[tid] = my_pow;
            sync_cube();
            if tid == 0usize {
                let mut power = 0.0f32;
                for k_i in 0..32usize {
                    power += s_pow[k_i];
                }
                let mut best_v = 0.0f32;
                best_v -= 3.4028234e38f32;
                let mut bx = 0usize;
                let mut by = 0usize;
                let mut bz = 0usize;
                for z in 0..side {
                    let fz = fall_axis[z];
                    for y in 0..side {
                        let off = 0.5f32 * (fz + fall_axis[y]);
                        for x in 0..side {
                            let idx = (z * side + y) * side + x;
                            let v = s_cube[idx] - (off + 0.5f32 * fall_axis[x]);
                            if v > best_v {
                                best_v = v;
                                bx = x;
                                by = y;
                                bz = z;
                            }
                        }
                    }
                }
                let mut tx = f32::cast_from(i32::cast_from(bx) - s_i32);
                let mut ty = f32::cast_from(i32::cast_from(by) - s_i32);
                let mut tz = f32::cast_from(i32::cast_from(bz) - s_i32);
                let bidx = bz * s2 + by * side + bx;
                if bx > 0usize && bx + 1usize < side {
                    let lo = s_cube[bidx - 1usize] - 0.5f32 * (fall_axis[bz] + fall_axis[by] + fall_axis[bx - 1usize]);
                    let hi = s_cube[bidx + 1usize] - 0.5f32 * (fall_axis[bz] + fall_axis[by] + fall_axis[bx + 1usize]);
                    let d = lo - 2.0f32 * best_v + hi;
                    if d < 0.0f32 {
                        tx += clamp_f32(0.5f32 * (lo - hi) / d, -0.5f32, 0.5f32);
                    }
                }
                if by > 0usize && by + 1usize < side {
                    let lo = s_cube[bidx - side] - 0.5f32 * (fall_axis[bz] + fall_axis[by - 1usize] + fall_axis[bx]);
                    let hi = s_cube[bidx + side] - 0.5f32 * (fall_axis[bz] + fall_axis[by + 1usize] + fall_axis[bx]);
                    let d = lo - 2.0f32 * best_v + hi;
                    if d < 0.0f32 {
                        ty += clamp_f32(0.5f32 * (lo - hi) / d, -0.5f32, 0.5f32);
                    }
                }
                if bz > 0usize && bz + 1usize < side {
                    let lo = s_cube[bidx - s2] - 0.5f32 * (fall_axis[bz - 1usize] + fall_axis[by] + fall_axis[bx]);
                    let hi = s_cube[bidx + s2] - 0.5f32 * (fall_axis[bz + 1usize] + fall_axis[by] + fall_axis[bx]);
                    let d = lo - 2.0f32 * best_v + hi;
                    if d < 0.0f32 {
                        tz += clamp_f32(0.5f32 * (lo - hi) / d, -0.5f32, 0.5f32);
                    }
                }
                let nx = usize::cast_from(clamp_i32(round_away(tx) + s_i32, 0i32, lim_hi));
                let ny = usize::cast_from(clamp_i32(round_away(ty) + s_i32, 0i32, lim_hi));
                let nz = usize::cast_from(clamp_i32(round_away(tz) + s_i32, 0i32, lim_hi));
                let nidx = nz * s2 + ny * side + nx;
                let top = s_cube[nidx];
                let prior = -(fall_axis[nx] + fall_axis[ny] + fall_axis[nz]);
                let score = llr_f32(top, power, free) + prior;

                out[iid * 4usize] = score;
                out[iid * 4usize + 1usize] = tx;
                out[iid * 4usize + 2usize] = ty;
                out[iid * 4usize + 3usize] = tz;
            }
        }
    }

    /// `place` Step 1: Separable 3D shift cubes (`side <= 17`) + `power` for `(pc * n_rots)` pairs (`CubeDim = 256`).
    #[cube(launch)]
    pub fn tmv_sta_place_cubes(
        xr: &[f32],
        xi: &[f32],
        w: &[f32],
        pids: &[u32],
        p_re: &[f32],
        p_im: &[f32],
        band_kx: &[i32],
        kz_start: &[u32],
        kz_end: &[u32],
        row_ky: &[i32],
        row_first: &[u32],
        row_last: &[u32],
        wave_c: &[f32],
        wave_s: &[f32],
        out_cubes: &mut [f32],
        out_powers: &mut [f32],
        pc: u32,
        n_rots: u32,
        m: u32,
        deep: u32,
        reach_band: i32,
        side: u32,
        shifts_cube: u32,
        grid_x: u32,
    ) {
        let pair_id = CUBE_POS_Y * grid_x + CUBE_POS_X;
        if pair_id < pc * n_rots {
            let tid = usize::cast_from(UNIT_POS_X);
            let p_loc = usize::cast_from(pair_id / n_rots);
            let r_loc = usize::cast_from(pair_id % n_rots);
            let mu = usize::cast_from(m);
            let sd = usize::cast_from(side);
            let s2 = sd * sd;
            let scube = usize::cast_from(shifts_cube);
            let p_abs = usize::cast_from(pids[p_loc]);
            let p_base = p_abs * mu;
            let r_base = r_loc * mu;
            let cube_base = usize::cast_from(pair_id) * scube;

            // `max_rows_per_kz * side`: at b=32 place, max_rows <= 19, side <= 17 -> 323 <= 1024.
            let mut s_lr = Shared::<[f32]>::new_slice(1024usize);
            let mut s_li = Shared::<[f32]>::new_slice(1024usize);
            let mut s_pow = Shared::<[f32]>::new_slice(256usize);

            let mut ci_init = tid;
            while ci_init < scube {
                out_cubes[cube_base + ci_init] = 0.0f32;
                ci_init += 256usize;
            }
            let mut my_pow = 0.0f32;
            sync_cube();

            for kz_u in 0..usize::cast_from(deep) {
                let rs = usize::cast_from(kz_start[kz_u]);
                let re = usize::cast_from(kz_end[kz_u]);
                let nr = re - rs;
                let total_rt = nr * sd;
                let mut idx = tid;
                while idx < total_rt {
                    let ri = idx / sd;
                    let tx = idx % sd;
                    let row = rs + ri;
                    let first = usize::cast_from(row_first[row]);
                    let last = usize::cast_from(row_last[row]);
                    let mut lr = 0.0f32;
                    let mut li = 0.0f32;
                    for mi in first..last {
                        let a = xr[p_base + mi];
                        let b = xi[p_base + mi];
                        let pr = p_re[r_base + mi];
                        let pi = p_im[r_base + mi];
                        if tx == 0usize {
                            my_pow += w[p_base + mi] * (pr * pr + pi * pi);
                        }
                        let cr = a * pr + b * pi;
                        let ci = b * pr - a * pi;
                        let kxo = usize::cast_from(band_kx[mi] + reach_band) * sd + tx;
                        let wc = wave_c[kxo];
                        let ws = wave_s[kxo];
                        lr += cr * wc - ci * ws;
                        li += cr * ws + ci * wc;
                    }
                    s_lr[idx] = lr;
                    s_li[idx] = li;
                    idx += 256usize;
                }
                sync_cube();

                let mut t = tid;
                while t < s2 {
                    let ty = t / sd;
                    let tx = t % sd;
                    let mut pr_y = 0.0f32;
                    let mut pi_y = 0.0f32;
                    for ri2 in 0..nr {
                        let ky = row_ky[rs + ri2];
                        let kyo = usize::cast_from(ky + reach_band) * sd + ty;
                        let wc = wave_c[kyo];
                        let ws = wave_s[kyo];
                        let lr_v = s_lr[ri2 * sd + tx];
                        let li_v = s_li[ri2 * sd + tx];
                        pr_y += lr_v * wc - li_v * ws;
                        pi_y += lr_v * ws + li_v * wc;
                    }
                    let kzo = usize::cast_from(i32::cast_from(kz_u) + reach_band) * sd;
                    for tz in 0..sd {
                        let wc = wave_c[kzo + tz];
                        let ws = wave_s[kzo + tz];
                        out_cubes[cube_base + tz * s2 + t] += pr_y * wc - pi_y * ws;
                    }
                    t += 256usize;
                }
                sync_cube();
            }

            s_pow[tid] = my_pow;
            sync_cube();
            let mut step = 128usize;
            while step > 0usize {
                if tid < step {
                    s_pow[tid] += s_pow[tid + step];
                }
                sync_cube();
                step /= 2usize;
            }
            if tid == 0usize {
                out_powers[usize::cast_from(pair_id)] = s_pow[0usize];
            }
        }
    }

    /// Exact per-voxel `max(ln(sum_r exp(llr(r, v) - top)), ln(1e-300))` with zero f32 underflow.
    #[cube]
    fn voxel_lse_minus_top(
        cubes: &[f32],
        powers: &[f32],
        p_base_c: usize,
        p_base_p: usize,
        nr: usize,
        scube: usize,
        voxel: usize,
        top: f32,
        free: u32,
    ) -> f32 {
        let mut mj = 0.0f32;
        mj -= 3.4028234e38f32;
        for r in 0..nr {
            let v = llr_f32(cubes[p_base_c + r * scube + voxel], powers[p_base_p + r], free);
            if v > mj {
                mj = v;
            }
        }
        let mut lse = 0.0f32;
        for r in 0..nr {
            let v = llr_f32(cubes[p_base_c + r * scube + voxel], powers[p_base_p + r], free) - mj;
            if v > -88.0f32 {
                lse += v.exp();
            }
        }
        let raw = (mj - top) + lse.ln();
        let floor_v = 0.0f32 - 690.7755f32;
        if raw > floor_v { raw } else { floor_v }
    }

    /// `place` Step 2: Reduces `n_rots` shift cubes per particle -> `(tx, ty, tz, scatter)` (`CubeDim = 256`).
    #[cube(launch)]
    pub fn tmv_sta_place_reduce(
        cubes: &[f32],
        powers: &[f32],
        pids: &[u32],
        delta_about_pick: &[f32],
        out: &mut [f32],
        pc: u32,
        n_rots: u32,
        side: u32,
        s_i32: i32,
        shifts_cube: u32,
        prior_fall: f32,
        free: u32,
        grid_x: u32,
    ) {
        let p_loc = CUBE_POS_Y * grid_x + CUBE_POS_X;
        if p_loc < pc {
            let tid = usize::cast_from(UNIT_POS_X);
            let pl = usize::cast_from(p_loc);
            let nr = usize::cast_from(n_rots);
            let scube = usize::cast_from(shifts_cube);
            let sd = usize::cast_from(side);
            let s2 = sd * sd;
            let mid_idx = scube / 2usize;
            let p_base_c = pl * nr * scube;
            let p_base_p = pl * nr;

            let mut s_red = Shared::<[f32]>::new_slice(256usize);
            let mut s_red2 = Shared::<[f32]>::new_slice(256usize);
            let mut s_arg = Shared::<[u32]>::new_slice(256usize);
            let mut s_scalars = Shared::<[f32]>::new_slice(8usize);

            // 1) Scatter from `middle` across `n_rots` + global max LLR `top`.
            let mut sum_mid = 0.0f32;
            let mut sum_pow = 0.0f32;
            let mut my_top = 0.0f32;
            my_top -= 3.4028234e38f32;
            let mut r = tid;
            while r < nr {
                let c_mid = cubes[p_base_c + r * scube + mid_idx];
                let pw = powers[p_base_p + r];
                sum_mid += c_mid;
                sum_pow += pw;
                r += 256usize;
            }
            s_red[tid] = sum_mid;
            s_red2[tid] = sum_pow;
            sync_cube();
            let mut step = 128usize;
            while step > 0usize {
                if tid < step {
                    s_red[tid] += s_red[tid + step];
                    s_red2[tid] += s_red2[tid + step];
                }
                sync_cube();
                step /= 2usize;
            }
            if tid == 0usize {
                let cnt = f32::cast_from(n_rots);
                s_scalars[0usize] = s_red[0usize] / cnt; // mean
                s_scalars[1usize] = 0.5f32 * s_red2[0usize] / cnt; // expected
            }
            sync_cube();
            let mean = s_scalars[0usize];
            let mut sum_var = 0.0f32;
            let mut r2 = tid;
            while r2 < nr {
                let d = cubes[p_base_c + r2 * scube + mid_idx] - mean;
                sum_var += d * d;
                r2 += 256usize;
            }
            s_red[tid] = sum_var;
            sync_cube();
            let mut step2 = 128usize;
            while step2 > 0usize {
                if tid < step2 {
                    s_red[tid] += s_red[tid + step2];
                }
                sync_cube();
                step2 /= 2usize;
            }
            if tid == 0usize {
                let var = s_red[0usize] / f32::cast_from(n_rots);
                let exp_v = s_scalars[1usize];
                s_scalars[2usize] = if exp_v > 0.0f32 { var / exp_v } else { 1.0f32 };
            }

            // 2) Global max `top = max_{r, j} llr(cube[r, j], power[r], free)`.
            let mut j = tid;
            while j < scube {
                for r3 in 0..nr {
                    let v = llr_f32(cubes[p_base_c + r3 * scube + j], powers[p_base_p + r3], free);
                    if v > my_top {
                        my_top = v;
                    }
                }
                j += 256usize;
            }
            s_red[tid] = my_top;
            sync_cube();
            let mut step3 = 128usize;
            while step3 > 0usize {
                if tid < step3 {
                    let ov = s_red[tid + step3];
                    if ov > s_red[tid] {
                        s_red[tid] = ov;
                    }
                }
                sync_cube();
                step3 /= 2usize;
            }
            let top = s_red[0usize];
            let p_abs = usize::cast_from(pids[pl]);
            let d0 = delta_about_pick[p_abs * 3usize];
            let d1 = delta_about_pick[p_abs * 3usize + 1usize];
            let d2 = delta_about_pick[p_abs * 3usize + 2usize];

            // 3) Compute exact per-voxel `ln(sum_r exp(llr - top)) - prior` (underflow-free in fp32).
            let mut my_best = 0.0f32;
            my_best -= 3.4028234e38f32;
            let mut my_bidx = 0u32;
            let mut j2 = tid;
            while j2 < scube {
                let lz = voxel_lse_minus_top(cubes, powers, p_base_c, p_base_p, nr, scube, j2, top, free);
                let z = j2 / s2;
                let rem = j2 % s2;
                let y = rem / sd;
                let x = rem % sd;
                let dx = d0 + f32::cast_from(i32::cast_from(x) - s_i32);
                let dy = d1 + f32::cast_from(i32::cast_from(y) - s_i32);
                let dz = d2 + f32::cast_from(i32::cast_from(z) - s_i32);
                let val = lz - (dx * dx + dy * dy + dz * dz) * prior_fall;
                if val > my_best || (val == my_best && u32::cast_from(j2) < my_bidx) {
                    my_best = val;
                    my_bidx = u32::cast_from(j2);
                }
                j2 += 256usize;
            }
            s_red[tid] = my_best;
            s_arg[tid] = my_bidx;
            sync_cube();
            let mut step4 = 128usize;
            while step4 > 0usize {
                if tid < step4 {
                    let ov = s_red[tid + step4];
                    let oi = s_arg[tid + step4];
                    let ci = s_arg[tid];
                    if ov > s_red[tid] || (ov == s_red[tid] && oi < ci) {
                        s_red[tid] = ov;
                        s_arg[tid] = oi;
                    }
                }
                sync_cube();
                step4 /= 2usize;
            }

            if tid == 0usize {
                let best_v = s_red[0usize];
                let bidx = usize::cast_from(s_arg[0usize]);
                let bz = bidx / s2;
                let rem = bidx % s2;
                let by = rem / sd;
                let bx = rem % sd;
                let mut tx = f32::cast_from(i32::cast_from(bx) - s_i32);
                let mut ty = f32::cast_from(i32::cast_from(by) - s_i32);
                let mut tz = f32::cast_from(i32::cast_from(bz) - s_i32);

                // Recompute only the <=6 axis neighbors for exact parabolic sub-voxel peak.
                if bx > 0usize && bx + 1usize < sd {
                    let lo_lz = voxel_lse_minus_top(cubes, powers, p_base_c, p_base_p, nr, scube, bidx - 1usize, top, free);
                    let hi_lz = voxel_lse_minus_top(cubes, powers, p_base_c, p_base_p, nr, scube, bidx + 1usize, top, free);
                    let dy = d1 + ty;
                    let dz = d2 + tz;
                    let dx_lo = d0 + tx - 1.0f32;
                    let dx_hi = d0 + tx + 1.0f32;
                    let lo = lo_lz - (dx_lo * dx_lo + dy * dy + dz * dz) * prior_fall;
                    let hi = hi_lz - (dx_hi * dx_hi + dy * dy + dz * dz) * prior_fall;
                    let denom = lo - 2.0f32 * best_v + hi;
                    if denom < 0.0f32 {
                        tx += clamp_f32(0.5f32 * (lo - hi) / denom, -0.5f32, 0.5f32);
                    }
                }
                if by > 0usize && by + 1usize < sd {
                    let lo_lz = voxel_lse_minus_top(cubes, powers, p_base_c, p_base_p, nr, scube, bidx - sd, top, free);
                    let hi_lz = voxel_lse_minus_top(cubes, powers, p_base_c, p_base_p, nr, scube, bidx + sd, top, free);
                    let dx = d0 + f32::cast_from(i32::cast_from(bx) - s_i32);
                    let dz = d2 + tz;
                    let dy_lo = d1 + ty - 1.0f32;
                    let dy_hi = d1 + ty + 1.0f32;
                    let lo = lo_lz - (dx * dx + dy_lo * dy_lo + dz * dz) * prior_fall;
                    let hi = hi_lz - (dx * dx + dy_hi * dy_hi + dz * dz) * prior_fall;
                    let denom = lo - 2.0f32 * best_v + hi;
                    if denom < 0.0f32 {
                        ty += clamp_f32(0.5f32 * (lo - hi) / denom, -0.5f32, 0.5f32);
                    }
                }
                if bz > 0usize && bz + 1usize < sd {
                    let lo_lz = voxel_lse_minus_top(cubes, powers, p_base_c, p_base_p, nr, scube, bidx - s2, top, free);
                    let hi_lz = voxel_lse_minus_top(cubes, powers, p_base_c, p_base_p, nr, scube, bidx + s2, top, free);
                    let dx = d0 + f32::cast_from(i32::cast_from(bx) - s_i32);
                    let dy = d1 + f32::cast_from(i32::cast_from(by) - s_i32);
                    let dz_lo = d2 + tz - 1.0f32;
                    let dz_hi = d2 + tz + 1.0f32;
                    let lo = lo_lz - (dx * dx + dy * dy + dz_lo * dz_lo) * prior_fall;
                    let hi = hi_lz - (dx * dx + dy * dy + dz_hi * dz_hi) * prior_fall;
                    let denom = lo - 2.0f32 * best_v + hi;
                    if denom < 0.0f32 {
                        tz += clamp_f32(0.5f32 * (lo - hi) / denom, -0.5f32, 0.5f32);
                    }
                }
                out[p_abs * 4usize] = tx;
                out[p_abs * 4usize + 1usize] = ty;
                out[p_abs * 4usize + 2usize] = tz;
                out[p_abs * 4usize + 3usize] = s_scalars[2usize];
            }
        }
    }

    /// Exact rescoring Kernel E1: 2D Fourier slice from `Projector` + `z = Y · conj(P)` + per-view power.
    /// 1 workgroup (`CubeDim = 128`) per `(item_in_batch, view)`.
    #[cube(launch)]
    pub fn tmv_sta_exact_z(
        proj_re: &[f32],
        proj_im: &[f32],
        y_re: &[f32],
        y_im: &[f32],
        w: &[f32],
        n_views: &[u32],
        view_gidx: &[u32],
        skip_mask: &[u32],
        view_frames: &[f32],
        sub_k: &[f32],
        sub_from: &[u32],
        sub_w: &[f32],
        item_p: &[u32],
        item_s: &[u32],
        item_r: &[f32],
        out_z_re: &mut [f32],
        out_z_im: &mut [f32],
        out_pow_v: &mut [f32],
        start: u32,
        cnt: u32,
        v_max: u32,
        k_whole: u32,
        ks: u32,
        pn: u32,
        pvol: u32,
        pad: f32,
        grid_x: u32,
    ) {
        let g = CUBE_POS_Y * grid_x + CUBE_POS_X;
        if g < cnt * v_max {
            let tid = usize::cast_from(UNIT_POS_X);
            let vm = usize::cast_from(v_max);
            let item_loc = usize::cast_from(g / v_max);
            let n = usize::cast_from(g % v_max);
            let item_abs = usize::cast_from(start) + item_loc;
            let pi = usize::cast_from(item_p[item_abs]);
            let nv = usize::cast_from(n_views[pi]);
            let ksu = usize::cast_from(ks);
            let z_base = (item_loc * vm + n) * ksu;

            let active = n < nv && skip_mask[pi * vm + n] == 0u32;
            let mut s_pow = Shared::<[f32]>::new_slice(128usize);
            let mut my_pow = 0.0f32;

            if active {
                let si = usize::cast_from(item_s[item_abs]);
                let p_base = si * usize::cast_from(pvol);
                let gidx = usize::cast_from(view_gidx[pi * vm + n]);
                let foff = gidx * 6usize;
                let e00 = view_frames[foff];
                let e01 = view_frames[foff + 1usize];
                let e02 = view_frames[foff + 2usize];
                let e10 = view_frames[foff + 3usize];
                let e11 = view_frames[foff + 4usize];
                let e12 = view_frames[foff + 5usize];

                let roff = item_abs * 9usize;
                let r00 = item_r[roff];
                let r01 = item_r[roff + 1usize];
                let r02 = item_r[roff + 2usize];
                let r10 = item_r[roff + 3usize];
                let r11 = item_r[roff + 4usize];
                let r12 = item_r[roff + 5usize];
                let r20 = item_r[roff + 6usize];
                let r21 = item_r[roff + 7usize];
                let r22 = item_r[roff + 8usize];

                // Rows 0 and 1 of M = E_θ · R, pre-scaled by `pad`.
                let m00 = (e00 * r00 + e01 * r10 + e02 * r20) * pad;
                let m01 = (e00 * r01 + e01 * r11 + e02 * r21) * pad;
                let m02 = (e00 * r02 + e01 * r12 + e02 * r22) * pad;
                let m10 = (e10 * r00 + e11 * r10 + e12 * r20) * pad;
                let m11 = (e10 * r01 + e11 * r11 + e12 * r21) * pad;
                let m12 = (e10 * r02 + e11 * r12 + e12 * r22) * pad;

                let pnu = usize::cast_from(pn);
                let mask = i32::cast_from(pn) - 1i32;
                let lim = f32::cast_from(pn / 2u32) - 1.0f32;
                let y_base = (pi * vm + n) * usize::cast_from(k_whole);

                let mut i = tid;
                while i < ksu {
                    let kx = sub_k[i * 2usize];
                    let ky = sub_k[i * 2usize + 1usize];
                    let qx = m00 * kx + m10 * ky;
                    let qy = m01 * kx + m11 * ky;
                    let qz = m02 * kx + m12 * ky;
                    let (sr, si_v) = trilinear_proj(proj_re, proj_im, p_base, qx, qy, qz, pnu, mask, lim);
                    let bw = sub_w[i];
                    let pr = sr * bw;
                    let pi_v = si_v * bw;
                    let j = usize::cast_from(sub_from[i]);
                    let yr = y_re[y_base + j];
                    let yi = y_im[y_base + j];
                    out_z_re[z_base + i] = yr * pr + yi * pi_v;
                    out_z_im[z_base + i] = yi * pr - yr * pi_v;
                    my_pow += w[y_base + j] * (pr * pr + pi_v * pi_v);
                    i += 128usize;
                }
            } else {
                let mut i = tid;
                while i < ksu {
                    out_z_re[z_base + i] = 0.0f32;
                    out_z_im[z_base + i] = 0.0f32;
                    i += 128usize;
                }
            }

            s_pow[tid] = my_pow;
            sync_cube();
            let mut step = 64usize;
            while step > 0usize {
                if tid < step {
                    s_pow[tid] += s_pow[tid + step];
                }
                sync_cube();
                step /= 2usize;
            }
            if tid == 0usize {
                out_pow_v[usize::cast_from(g)] = s_pow[0usize];
            }
        }
    }

    /// Exact rescoring Kernel E2: Complete 4-move 27-shift (±0.5 px) hill climb + 3-axis parabola + `at_t`
    /// on GPU (`CubeDim = 64`, 1 workgroup per item). Zero host syncs during refinement!
    #[cube(launch)]
    pub fn tmv_sta_exact_refine(
        z_re: &[f32],
        z_im: &[f32],
        pow_v: &[f32],
        n_views: &[u32],
        view_gidx: &[u32],
        skip_mask: &[u32],
        view_cs: &[f32],
        sub_k: &[f32],
        item_p: &[u32],
        item_t0: &[f32],
        item_prior: &[f32],
        out: &mut [f32],
        start: u32,
        cnt: u32,
        v_max: u32,
        ks: u32,
        lim: u32,
        b_f32: f32,
        free: u32,
        grid_x: u32,
    ) {
        let item_loc_u = CUBE_POS_Y * grid_x + CUBE_POS_X;
        if item_loc_u < cnt {
            let tid = usize::cast_from(UNIT_POS_X);
            let item_loc = usize::cast_from(item_loc_u);
            let item_abs = usize::cast_from(start) + item_loc;
            let pi = usize::cast_from(item_p[item_abs]);
            let vm = usize::cast_from(v_max);
            let nv = usize::cast_from(n_views[pi]);
            let ksu = usize::cast_from(ks);
            let lim_u = usize::cast_from(lim);
            let nx_len = lim_u + 1usize;
            let ny_len = 2usize * lim_u + 1usize;
            let inv_b = 1.0f32 / b_f32;
            let tau = 6.283185307179586f32;

            // Shared memory (fits easily within 32 KB even up to `lim = 31` for `b = 64`):
            // `s_wy_c/s`: 3 * 128 = 384 floats each (3 KB)
            // `s_wx_c/s`: 9 * 64 = 576 floats each (4.6 KB)
            // `s_red`: 27 * 64 = 1728 floats (6.9 KB)
            // `s_vals`: 28 floats + `s_ctrl`: 8 floats
            let mut s_wy_c = Shared::<[f32]>::new_slice(384usize);
            let mut s_wy_s = Shared::<[f32]>::new_slice(384usize);
            let mut s_wx_c = Shared::<[f32]>::new_slice(576usize);
            let mut s_wx_s = Shared::<[f32]>::new_slice(576usize);
            let mut s_red = Shared::<[f32]>::new_slice(1728usize);
            let mut s_vals = Shared::<[f32]>::new_slice(32usize);
            let mut s_ctrl = Shared::<[f32]>::new_slice(8usize);

            // Sum `power` across views.
            if tid == 0usize {
                let mut p_sum = 0.0f32;
                let base_pv = item_loc * vm;
                for n in 0..nv {
                    p_sum += pow_v[base_pv + n];
                }
                s_ctrl[0usize] = item_t0[item_abs * 3usize];
                s_ctrl[1usize] = item_t0[item_abs * 3usize + 1usize];
                s_ctrl[2usize] = item_t0[item_abs * 3usize + 2usize];
                s_ctrl[3usize] = p_sum;
                s_ctrl[4usize] = 0.0f32; // done flag
            }
            sync_cube();
            let power = s_ctrl[3usize];
            let pr_cx = item_prior[item_abs * 4usize];
            let pr_cy = item_prior[item_abs * 4usize + 1usize];
            let pr_cz = item_prior[item_abs * 4usize + 2usize];
            let pr_fall = item_prior[item_abs * 4usize + 3usize];

            for moves in 0..4u32 {
                if s_ctrl[4usize] == 0.0f32 {
                    let cx = s_ctrl[0usize];
                    let cy = s_ctrl[1usize];
                    let cz = s_ctrl[2usize];

                    // Precompute `wy` for the 3 y-shifts (`cy - 0.5, cy, cy + 0.5`).
                    let total_y = 3usize * ny_len;
                    let mut yi = tid;
                    while yi < total_y {
                        let dy_i = yi / ny_len;
                        let ky_slot = yi % ny_len;
                        let ky_val = f32::cast_from(i32::cast_from(ky_slot) - i32::cast_from(lim));
                        let ty = cy + 0.5f32 * (f32::cast_from(dy_i) - 1.0f32);
                        let f = ky_val * ty * inv_b;
                        let a = tau * (f - f.floor());
                        s_wy_c[yi] = a.cos();
                        s_wy_s[yi] = a.sin();
                        yi += 64usize;
                    }
                    sync_cube();

                    let mut acc = Array::<f32>::new(27usize);
                    #[unroll]
                    for s_i in 0..27usize {
                        acc[s_i] = 0.0f32;
                    }

                    for n in 0..nv {
                        if skip_mask[pi * vm + n] == 0u32 {
                            let gidx = usize::cast_from(view_gidx[pi * vm + n]);
                            let cs = view_cs[gidx * 2usize];
                            let sn = view_cs[gidx * 2usize + 1usize];

                            // Precompute `wx` for the 9 (dz, dx) combinations of this view.
                            let total_x = 9usize * nx_len;
                            let mut xi = tid;
                            while xi < total_x {
                                let u_i = xi / nx_len;
                                let kx_slot = xi % nx_len;
                                let dz_i = u_i / 3usize;
                                let dx_i = u_i % 3usize;
                                let tx = cx + 0.5f32 * (f32::cast_from(dx_i) - 1.0f32);
                                let tz = cz + 0.5f32 * (f32::cast_from(dz_i) - 1.0f32);
                                let u = cs * tx + sn * tz;
                                let f = f32::cast_from(kx_slot) * u * inv_b;
                                let a = tau * (f - f.floor());
                                s_wx_c[xi] = a.cos();
                                s_wx_s[xi] = a.sin();
                                xi += 64usize;
                            }
                            sync_cube();

                            let z_base = (item_loc * vm + n) * ksu;
                            let mut j = tid;
                            while j < ksu {
                                let zr = z_re[z_base + j];
                                let zi_v = z_im[z_base + j];
                                let kx_u = usize::cast_from(sub_k[j * 2usize]);
                                let ky_u = usize::cast_from(i32::cast_from(sub_k[j * 2usize + 1usize]) + i32::cast_from(lim));

                                // Pre-multiply `z` by the 3 y-phases (`dy = 0, 1, 2`).
                                let cy0 = s_wy_c[ky_u];
                                let sy0 = s_wy_s[ky_u];
                                let zy0_r = zr * cy0 - zi_v * sy0;
                                let zy0_i = zr * sy0 + zi_v * cy0;

                                let cy1 = s_wy_c[ny_len + ky_u];
                                let sy1 = s_wy_s[ny_len + ky_u];
                                let zy1_r = zr * cy1 - zi_v * sy1;
                                let zy1_i = zr * sy1 + zi_v * cy1;

                                let cy2 = s_wy_c[2usize * ny_len + ky_u];
                                let sy2 = s_wy_s[2usize * ny_len + ky_u];
                                let zy2_r = zr * cy2 - zi_v * sy2;
                                let zy2_i = zr * sy2 + zi_v * cy2;

                                #[unroll]
                                for dz_i in 0..3usize {
                                    #[unroll]
                                    for dx_i in 0..3usize {
                                        let u_i = dz_i * 3usize + dx_i;
                                        let cx_v = s_wx_c[u_i * nx_len + kx_u];
                                        let sx_v = s_wx_s[u_i * nx_len + kx_u];
                                        let b0 = dz_i * 9usize + dx_i;
                                        acc[b0] += zy0_r * cx_v - zy0_i * sx_v;
                                        acc[b0 + 3usize] += zy1_r * cx_v - zy1_i * sx_v;
                                        acc[b0 + 6usize] += zy2_r * cx_v - zy2_i * sx_v;
                                    }
                                }
                                j += 64usize;
                            }
                            sync_cube();
                        }
                    }

                    // Store per-thread partial sums into `s_red[shift * 64 + tid]` and reduce.
                    for s_i in 0..27usize {
                        s_red[s_i * 64usize + tid] = acc[s_i];
                    }
                    sync_cube();
                    // Threads `0..27` each reduce one shift across 64 lanes!
                    if tid < 27usize {
                        let mut sum = 0.0f32;
                        let rbase = tid * 64usize;
                        for lane in 0..64usize {
                            sum += s_red[rbase + lane];
                        }
                        if tid == 13usize {
                            s_vals[27usize] = sum; // cross at centre
                        }
                        let dx = f32::cast_from(tid % 3usize) - 1.0f32;
                        let dy = f32::cast_from((tid / 3usize) % 3usize) - 1.0f32;
                        let dz = f32::cast_from(tid / 9usize) - 1.0f32;
                        let tx = cx + 0.5f32 * dx;
                        let ty = cy + 0.5f32 * dy;
                        let tz = cz + 0.5f32 * dz;
                        let pr = -((tx - pr_cx) * (tx - pr_cx) + (ty - pr_cy) * (ty - pr_cy) + (tz - pr_cz) * (tz - pr_cz)) * pr_fall;
                        s_vals[tid] = llr_f32(sum, power, free) + pr;
                    }
                    sync_cube();

                    if tid == 0usize {
                        let mut best_i = 0usize;
                        let mut best_v = s_vals[0usize];
                        for idx in 1..27usize {
                            let v = s_vals[idx];
                            if v > best_v {
                                best_v = v;
                                best_i = idx;
                            }
                        }
                        if best_i == 13usize || moves == 3u32 {
                            s_ctrl[4usize] = 1.0f32;
                        } else {
                            let dx = f32::cast_from(best_i % 3usize) - 1.0f32;
                            let dy = f32::cast_from((best_i / 3usize) % 3usize) - 1.0f32;
                            let dz = f32::cast_from(best_i / 9usize) - 1.0f32;
                            s_ctrl[0usize] = cx + 0.5f32 * dx;
                            s_ctrl[1usize] = cy + 0.5f32 * dy;
                            s_ctrl[2usize] = cz + 0.5f32 * dz;
                        }
                    }
                    sync_cube();
                }
            }

            // 3-axis parabola about final `centre` -> candidate `t`.
            if tid == 0usize {
                let mid = s_vals[13usize];
                let mut tx = s_ctrl[0usize];
                let mut ty = s_ctrl[1usize];
                let mut tz = s_ctrl[2usize];
                let d0 = s_vals[12usize] - 2.0f32 * mid + s_vals[14usize];
                if d0 < 0.0f32 {
                    tx += 0.5f32 * clamp_f32(0.5f32 * (s_vals[12usize] - s_vals[14usize]) / d0, -0.5f32, 0.5f32);
                }
                let d1 = s_vals[10usize] - 2.0f32 * mid + s_vals[16usize];
                if d1 < 0.0f32 {
                    ty += 0.5f32 * clamp_f32(0.5f32 * (s_vals[10usize] - s_vals[16usize]) / d1, -0.5f32, 0.5f32);
                }
                let d2 = s_vals[4usize] - 2.0f32 * mid + s_vals[22usize];
                if d2 < 0.0f32 {
                    tz += 0.5f32 * clamp_f32(0.5f32 * (s_vals[4usize] - s_vals[22usize]) / d2, -0.5f32, 0.5f32);
                }
                s_ctrl[5usize] = tx;
                s_ctrl[6usize] = ty;
                s_ctrl[7usize] = tz;
            }
            sync_cube();

            // Parallel evaluation of `cross(t)` at parabolic point `(tx, ty, tz)`.
            let tx = s_ctrl[5usize];
            let ty = s_ctrl[6usize];
            let tz = s_ctrl[7usize];
            let mut c_par = 0.0f32;
            for n in 0..nv {
                if skip_mask[pi * vm + n] == 0u32 {
                    let gidx = usize::cast_from(view_gidx[pi * vm + n]);
                    let cs = view_cs[gidx * 2usize];
                    let sn = view_cs[gidx * 2usize + 1usize];
                    let u = cs * tx + sn * tz;
                    let z_base = (item_loc * vm + n) * ksu;
                    let mut j = tid;
                    while j < ksu {
                        let kx = sub_k[j * 2usize];
                        let ky = sub_k[j * 2usize + 1usize];
                        let f = (kx * u + ky * ty) * inv_b;
                        let a = tau * (f - f.floor());
                        c_par += z_re[z_base + j] * a.cos() - z_im[z_base + j] * a.sin();
                        j += 64usize;
                    }
                }
            }
            s_red[tid] = c_par;
            sync_cube();
            if tid == 0usize {
                let mut c_t = 0.0f32;
                for lane in 0..64usize {
                    c_t += s_red[lane];
                }
                let pr_t = -((tx - pr_cx) * (tx - pr_cx) + (ty - pr_cy) * (ty - pr_cy) + (tz - pr_cz) * (tz - pr_cz)) * pr_fall;
                let at_t = llr_f32(c_t, power, free) + pr_t;
                let dst = item_abs * 6usize;
                if at_t >= s_vals[13usize] {
                    out[dst] = at_t;
                    out[dst + 1usize] = tx;
                    out[dst + 2usize] = ty;
                    out[dst + 3usize] = tz;
                    out[dst + 4usize] = c_t;
                    out[dst + 5usize] = power;
                } else {
                    out[dst] = s_vals[13usize];
                    out[dst + 1usize] = s_ctrl[0usize];
                    out[dst + 2usize] = s_ctrl[1usize];
                    out[dst + 3usize] = s_ctrl[2usize];
                    out[dst + 4usize] = s_vals[27usize];
                    out[dst + 5usize] = power;
                }
            }
        }
    }

    /// Per-view `(cross, power)` kernel (`CubeDim = 128`, 1 workgroup per `(item, view)`).
    #[cube(launch)]
    pub fn tmv_sta_per_view(
        proj_re: &[f32],
        proj_im: &[f32],
        y_re: &[f32],
        y_im: &[f32],
        w: &[f32],
        n_views: &[u32],
        view_gidx: &[u32],
        view_frames: &[f32],
        view_cs: &[f32],
        sub_k: &[f32],
        sub_from: &[u32],
        sub_w: &[f32],
        item_p: &[u32],
        item_s: &[u32],
        item_r: &[f32],
        item_t: &[f32],
        out: &mut [f32],
        n_items: u32,
        v_max: u32,
        k_whole: u32,
        ks: u32,
        pn: u32,
        pvol: u32,
        pad: f32,
        b_f32: f32,
        grid_x: u32,
    ) {
        let g = CUBE_POS_Y * grid_x + CUBE_POS_X;
        if g < n_items * v_max {
            let tid = usize::cast_from(UNIT_POS_X);
            let vm = usize::cast_from(v_max);
            let item = usize::cast_from(g / v_max);
            let n = usize::cast_from(g % v_max);
            let pi = usize::cast_from(item_p[item]);
            let nv = usize::cast_from(n_views[pi]);

            let mut s_c = Shared::<[f32]>::new_slice(128usize);
            let mut s_p = Shared::<[f32]>::new_slice(128usize);
            let mut my_c = 0.0f32;
            let mut my_p = 0.0f32;

            if n < nv {
                let si = usize::cast_from(item_s[item]);
                let p_base = si * usize::cast_from(pvol);
                let gidx = usize::cast_from(view_gidx[pi * vm + n]);
                let foff = gidx * 6usize;
                let e00 = view_frames[foff];
                let e01 = view_frames[foff + 1usize];
                let e02 = view_frames[foff + 2usize];
                let e10 = view_frames[foff + 3usize];
                let e11 = view_frames[foff + 4usize];
                let e12 = view_frames[foff + 5usize];
                let cs = view_cs[gidx * 2usize];
                let sn = view_cs[gidx * 2usize + 1usize];

                let roff = item * 9usize;
                let r00 = item_r[roff];
                let r01 = item_r[roff + 1usize];
                let r02 = item_r[roff + 2usize];
                let r10 = item_r[roff + 3usize];
                let r11 = item_r[roff + 4usize];
                let r12 = item_r[roff + 5usize];
                let r20 = item_r[roff + 6usize];
                let r21 = item_r[roff + 7usize];
                let r22 = item_r[roff + 8usize];

                let m00 = (e00 * r00 + e01 * r10 + e02 * r20) * pad;
                let m01 = (e00 * r01 + e01 * r11 + e02 * r21) * pad;
                let m02 = (e00 * r02 + e01 * r12 + e02 * r22) * pad;
                let m10 = (e10 * r00 + e11 * r10 + e12 * r20) * pad;
                let m11 = (e10 * r01 + e11 * r11 + e12 * r21) * pad;
                let m12 = (e10 * r02 + e11 * r12 + e12 * r22) * pad;

                let tx = item_t[item * 3usize];
                let ty = item_t[item * 3usize + 1usize];
                let tz = item_t[item * 3usize + 2usize];
                let u = cs * tx + sn * tz;
                let inv_b = 1.0f32 / b_f32;
                let tau = 6.283185307179586f32;

                let pnu = usize::cast_from(pn);
                let mask = i32::cast_from(pn) - 1i32;
                let lim = f32::cast_from(pn / 2u32) - 1.0f32;
                let y_base = (pi * vm + n) * usize::cast_from(k_whole);
                let ksu = usize::cast_from(ks);

                let mut i = tid;
                while i < ksu {
                    let kx = sub_k[i * 2usize];
                    let ky = sub_k[i * 2usize + 1usize];
                    let qx = m00 * kx + m10 * ky;
                    let qy = m01 * kx + m11 * ky;
                    let qz = m02 * kx + m12 * ky;
                    let (sr, si_v) = trilinear_proj(proj_re, proj_im, p_base, qx, qy, qz, pnu, mask, lim);
                    let bw = sub_w[i];
                    let pr = sr * bw;
                    let pi_v = si_v * bw;
                    let j = usize::cast_from(sub_from[i]);
                    let yr = y_re[y_base + j];
                    let yi = y_im[y_base + j];
                    let f = (kx * u + ky * ty) * inv_b;
                    let a = tau * (f - f.floor());
                    my_c += (yr * pr + yi * pi_v) * a.cos() - (yi * pr - yr * pi_v) * a.sin();
                    my_p += w[y_base + j] * (pr * pr + pi_v * pi_v);
                    i += 128usize;
                }
            }
            s_c[tid] = my_c;
            s_p[tid] = my_p;
            sync_cube();
            let mut step = 64usize;
            while step > 0usize {
                if tid < step {
                    s_c[tid] += s_c[tid + step];
                    s_p[tid] += s_p[tid + step];
                }
                sync_cube();
                step /= 2usize;
            }
            if tid == 0usize {
                let dst = usize::cast_from(g) * 2usize;
                out[dst] = s_c[0usize];
                out[dst + 1usize] = s_p[0usize];
            }
        }
    }

    #[cube]
    fn splat_point_f32(
        acc_re: &mut [Atomic<f32>],
        acc_im: &mut [Atomic<f32>],
        acc_den: &mut [Atomic<f32>],
        base: usize,
        qx: f32,
        qy: f32,
        qz: f32,
        xr: f32,
        xi: f32,
        c2: f32,
        n: usize,
        mask: i32,
    ) {
        let fx = qx.floor();
        let fy = qy.floor();
        let fz = qz.floor();
        let tx = qx - fx;
        let ty = qy - fy;
        let tz = qz - fz;
        let ix0 = i32::cast_from(fx);
        let iy0 = i32::cast_from(fy);
        let iz0 = i32::cast_from(fz);
        let x0 = usize::cast_from(ix0 & mask);
        let x1 = usize::cast_from((ix0 + 1i32) & mask);
        let y0 = usize::cast_from(iy0 & mask);
        let y1 = usize::cast_from((iy0 + 1i32) & mask);
        let z0 = usize::cast_from(iz0 & mask);
        let z1 = usize::cast_from((iz0 + 1i32) & mask);
        let ox = 1.0f32 - tx;
        let oy = 1.0f32 - ty;
        let oz = 1.0f32 - tz;

        let idx000 = base + (z0 * n + y0) * n + x0;
        let w000 = ox * oy * oz;
        acc_re[idx000].fetch_add(w000 * xr);
        acc_im[idx000].fetch_add(w000 * xi);
        acc_den[idx000].fetch_add(w000 * c2);

        let idx001 = base + (z0 * n + y0) * n + x1;
        let w001 = tx * oy * oz;
        acc_re[idx001].fetch_add(w001 * xr);
        acc_im[idx001].fetch_add(w001 * xi);
        acc_den[idx001].fetch_add(w001 * c2);

        let idx010 = base + (z0 * n + y1) * n + x0;
        let w010 = ox * ty * oz;
        acc_re[idx010].fetch_add(w010 * xr);
        acc_im[idx010].fetch_add(w010 * xi);
        acc_den[idx010].fetch_add(w010 * c2);

        let idx011 = base + (z0 * n + y1) * n + x1;
        let w011 = tx * ty * oz;
        acc_re[idx011].fetch_add(w011 * xr);
        acc_im[idx011].fetch_add(w011 * xi);
        acc_den[idx011].fetch_add(w011 * c2);

        let idx100 = base + (z1 * n + y0) * n + x0;
        let w100 = ox * oy * tz;
        acc_re[idx100].fetch_add(w100 * xr);
        acc_im[idx100].fetch_add(w100 * xi);
        acc_den[idx100].fetch_add(w100 * c2);

        let idx101 = base + (z1 * n + y0) * n + x1;
        let w101 = tx * oy * tz;
        acc_re[idx101].fetch_add(w101 * xr);
        acc_im[idx101].fetch_add(w101 * xi);
        acc_den[idx101].fetch_add(w101 * c2);

        let idx110 = base + (z1 * n + y1) * n + x0;
        let w110 = ox * ty * tz;
        acc_re[idx110].fetch_add(w110 * xr);
        acc_im[idx110].fetch_add(w110 * xi);
        acc_den[idx110].fetch_add(w110 * c2);

        let idx111 = base + (z1 * n + y1) * n + x1;
        let w111 = tx * ty * tz;
        acc_re[idx111].fetch_add(w111 * xr);
        acc_im[idx111].fetch_add(w111 * xi);
        acc_den[idx111].fetch_add(w111 * c2);
    }

    #[cube]
    fn cas_add(buf: &mut [Atomic<u32>], idx: usize, val: f32) {
        if val != 0.0f32 {
            let mut v = buf[idx].load();
            loop {
                let prev = v;
                let next = (f32::from_bits(v) + val).to_bits();
                v = buf[idx].compare_exchange_weak(v, next);
                if prev == v {
                    break;
                }
            }
        }
    }

    #[cube]
    fn splat_point_cas(
        acc_re: &mut [Atomic<u32>],
        acc_im: &mut [Atomic<u32>],
        acc_den: &mut [Atomic<u32>],
        base: usize,
        qx: f32,
        qy: f32,
        qz: f32,
        xr: f32,
        xi: f32,
        c2: f32,
        n: usize,
        mask: i32,
    ) {
        let fx = qx.floor();
        let fy = qy.floor();
        let fz = qz.floor();
        let tx = qx - fx;
        let ty = qy - fy;
        let tz = qz - fz;
        let ix0 = i32::cast_from(fx);
        let iy0 = i32::cast_from(fy);
        let iz0 = i32::cast_from(fz);
        let x0 = usize::cast_from(ix0 & mask);
        let x1 = usize::cast_from((ix0 + 1i32) & mask);
        let y0 = usize::cast_from(iy0 & mask);
        let y1 = usize::cast_from((iy0 + 1i32) & mask);
        let z0 = usize::cast_from(iz0 & mask);
        let z1 = usize::cast_from((iz0 + 1i32) & mask);
        let ox = 1.0f32 - tx;
        let oy = 1.0f32 - ty;
        let oz = 1.0f32 - tz;

        let idx000 = base + (z0 * n + y0) * n + x0;
        let w000 = ox * oy * oz;
        cas_add(acc_re, idx000, w000 * xr);
        cas_add(acc_im, idx000, w000 * xi);
        cas_add(acc_den, idx000, w000 * c2);

        let idx001 = base + (z0 * n + y0) * n + x1;
        let w001 = tx * oy * oz;
        cas_add(acc_re, idx001, w001 * xr);
        cas_add(acc_im, idx001, w001 * xi);
        cas_add(acc_den, idx001, w001 * c2);

        let idx010 = base + (z0 * n + y1) * n + x0;
        let w010 = ox * ty * oz;
        cas_add(acc_re, idx010, w010 * xr);
        cas_add(acc_im, idx010, w010 * xi);
        cas_add(acc_den, idx010, w010 * c2);

        let idx011 = base + (z0 * n + y1) * n + x1;
        let w011 = tx * ty * oz;
        cas_add(acc_re, idx011, w011 * xr);
        cas_add(acc_im, idx011, w011 * xi);
        cas_add(acc_den, idx011, w011 * c2);

        let idx100 = base + (z1 * n + y0) * n + x0;
        let w100 = ox * oy * tz;
        cas_add(acc_re, idx100, w100 * xr);
        cas_add(acc_im, idx100, w100 * xi);
        cas_add(acc_den, idx100, w100 * c2);

        let idx101 = base + (z1 * n + y0) * n + x1;
        let w101 = tx * oy * tz;
        cas_add(acc_re, idx101, w101 * xr);
        cas_add(acc_im, idx101, w101 * xi);
        cas_add(acc_den, idx101, w101 * c2);

        let idx110 = base + (z1 * n + y1) * n + x0;
        let w110 = ox * ty * tz;
        cas_add(acc_re, idx110, w110 * xr);
        cas_add(acc_im, idx110, w110 * xi);
        cas_add(acc_den, idx110, w110 * c2);

        let idx111 = base + (z1 * n + y1) * n + x1;
        let w111 = tx * ty * tz;
        cas_add(acc_re, idx111, w111 * xr);
        cas_add(acc_im, idx111, w111 * xi);
        cas_add(acc_den, idx111, w111 * c2);
    }

    /// G2 fold-out Fourier splatting (native `Atomic<f32>::fetch_add` for Metal & CUDA).
    #[cube(launch)]
    pub fn tmv_sta_accum_splat_f32(
        y_re: &[f32],
        y_im: &[f32],
        w: &[f32],
        n_views: &[u32],
        view_gidx: &[u32],
        view_frames: &[f32],
        view_cs: &[f32],
        whole_k: &[f32],
        sym_mats: &[f32],
        hyp_p: &[u32],
        hyp_fold: &[u32],
        hyp_wt: &[f32],
        hyp_r: &[f32],
        acc_re: &mut [Atomic<f32>],
        acc_im: &mut [Atomic<f32>],
        acc_den: &mut [Atomic<f32>],
        n_hyps: u32,
        v_max: u32,
        k: u32,
        n_sym: u32,
        n_grid: u32,
        vol: u32,
        pad: f32,
        b_f32: f32,
        grid_x: u32,
    ) {
        let gid = (CUBE_POS_Y * grid_x + CUBE_POS_X) * 256u32 + UNIT_POS_X;
        if gid < n_hyps * k {
            let hi = usize::cast_from(gid / k);
            let j = usize::cast_from(gid % k);
            let pi = usize::cast_from(hyp_p[hi]);
            let fold = usize::cast_from(hyp_fold[hi]);
            let nv = usize::cast_from(n_views[pi]);
            let vm = usize::cast_from(v_max);
            let ku = usize::cast_from(k);
            let nu = usize::cast_from(n_grid);
            let mask = i32::cast_from(n_grid) - 1i32;
            let lim = f32::cast_from(n_grid / 2u32) - 1.0f32;
            let base = fold * usize::cast_from(vol);

            let wt = hyp_wt[hi * 4usize];
            let tx = hyp_wt[hi * 4usize + 1usize];
            let ty = hyp_wt[hi * 4usize + 2usize];
            let tz = hyp_wt[hi * 4usize + 3usize];
            let roff = hi * 9usize;
            let r00 = hyp_r[roff];
            let r01 = hyp_r[roff + 1usize];
            let r02 = hyp_r[roff + 2usize];
            let r10 = hyp_r[roff + 3usize];
            let r11 = hyp_r[roff + 4usize];
            let r12 = hyp_r[roff + 5usize];
            let r20 = hyp_r[roff + 6usize];
            let r21 = hyp_r[roff + 7usize];
            let r22 = hyp_r[roff + 8usize];

            let kx = whole_k[j * 2usize];
            let ky = whole_k[j * 2usize + 1usize];
            let kxp = kx * pad;
            let kyp = ky * pad;
            let inv_b = 1.0f32 / b_f32;
            let tau = 6.283185307179586f32;

            for n in 0..nv {
                let gidx = usize::cast_from(view_gidx[pi * vm + n]);
                let cs = view_cs[gidx * 2usize];
                let sn = view_cs[gidx * 2usize + 1usize];
                let u = cs * tx + sn * tz;
                let f = (kx * u + ky * ty) * inv_b;
                let a = tau * (f - f.floor());
                let ca = a.cos();
                let sa = a.sin();
                let y_idx = (pi * vm + n) * ku + j;
                let yr = y_re[y_idx];
                let yi = y_im[y_idx];
                let xr = (yr * ca - yi * sa) * wt;
                let xi = (yr * sa + yi * ca) * wt;
                let c2 = w[y_idx] * wt;

                let foff = gidx * 6usize;
                let e00 = view_frames[foff];
                let e01 = view_frames[foff + 1usize];
                let e02 = view_frames[foff + 2usize];
                let e10 = view_frames[foff + 3usize];
                let e11 = view_frames[foff + 4usize];
                let e12 = view_frames[foff + 5usize];

                // Rows 0 and 1 of E_θ · R
                let er00 = e00 * r00 + e01 * r10 + e02 * r20;
                let er01 = e00 * r01 + e01 * r11 + e02 * r21;
                let er02 = e00 * r02 + e01 * r12 + e02 * r22;
                let er10 = e10 * r00 + e11 * r10 + e12 * r20;
                let er11 = e10 * r01 + e11 * r11 + e12 * r21;
                let er12 = e10 * r02 + e11 * r12 + e12 * r22;

                // Base vector v = (E_θ · R)^T · (kxp, kyp, 0)
                let vx = er00 * kxp + er10 * kyp;
                let vy = er01 * kxp + er11 * kyp;
                let vz = er02 * kxp + er12 * kyp;

                for sg in 0..usize::cast_from(n_sym) {
                    let goff = sg * 9usize;
                    // q = g^T · v (since (E_θ · R · g)^T · k = g^T · (E_θ · R)^T · k)
                    let qx = sym_mats[goff] * vx + sym_mats[goff + 3usize] * vy + sym_mats[goff + 6usize] * vz;
                    let qy = sym_mats[goff + 1usize] * vx + sym_mats[goff + 4usize] * vy + sym_mats[goff + 7usize] * vz;
                    let qz = sym_mats[goff + 2usize] * vx + sym_mats[goff + 5usize] * vy + sym_mats[goff + 8usize] * vz;
                    if qx.abs() <= lim && qy.abs() <= lim && qz.abs() <= lim {
                        splat_point_f32(acc_re, acc_im, acc_den, base, qx, qy, qz, xr, xi, c2, nu, mask);
                        splat_point_f32(acc_re, acc_im, acc_den, base, -qx, -qy, -qz, xr, -xi, c2, nu, mask);
                    }
                }
            }
        }
    }

    /// G2 fold-out Fourier splatting (portable `Atomic<u32>` CAS fallback).
    #[cube(launch)]
    pub fn tmv_sta_accum_splat_cas(
        y_re: &[f32],
        y_im: &[f32],
        w: &[f32],
        n_views: &[u32],
        view_gidx: &[u32],
        view_frames: &[f32],
        view_cs: &[f32],
        whole_k: &[f32],
        sym_mats: &[f32],
        hyp_p: &[u32],
        hyp_fold: &[u32],
        hyp_wt: &[f32],
        hyp_r: &[f32],
        acc_re: &mut [Atomic<u32>],
        acc_im: &mut [Atomic<u32>],
        acc_den: &mut [Atomic<u32>],
        n_hyps: u32,
        v_max: u32,
        k: u32,
        n_sym: u32,
        n_grid: u32,
        vol: u32,
        pad: f32,
        b_f32: f32,
        grid_x: u32,
    ) {
        let gid = (CUBE_POS_Y * grid_x + CUBE_POS_X) * 256u32 + UNIT_POS_X;
        if gid < n_hyps * k {
            let hi = usize::cast_from(gid / k);
            let j = usize::cast_from(gid % k);
            let pi = usize::cast_from(hyp_p[hi]);
            let fold = usize::cast_from(hyp_fold[hi]);
            let nv = usize::cast_from(n_views[pi]);
            let vm = usize::cast_from(v_max);
            let ku = usize::cast_from(k);
            let nu = usize::cast_from(n_grid);
            let mask = i32::cast_from(n_grid) - 1i32;
            let lim = f32::cast_from(n_grid / 2u32) - 1.0f32;
            let base = fold * usize::cast_from(vol);

            let wt = hyp_wt[hi * 4usize];
            let tx = hyp_wt[hi * 4usize + 1usize];
            let ty = hyp_wt[hi * 4usize + 2usize];
            let tz = hyp_wt[hi * 4usize + 3usize];
            let roff = hi * 9usize;
            let r00 = hyp_r[roff];
            let r01 = hyp_r[roff + 1usize];
            let r02 = hyp_r[roff + 2usize];
            let r10 = hyp_r[roff + 3usize];
            let r11 = hyp_r[roff + 4usize];
            let r12 = hyp_r[roff + 5usize];
            let r20 = hyp_r[roff + 6usize];
            let r21 = hyp_r[roff + 7usize];
            let r22 = hyp_r[roff + 8usize];

            let kx = whole_k[j * 2usize];
            let ky = whole_k[j * 2usize + 1usize];
            let kxp = kx * pad;
            let kyp = ky * pad;
            let inv_b = 1.0f32 / b_f32;
            let tau = 6.283185307179586f32;

            for n in 0..nv {
                let gidx = usize::cast_from(view_gidx[pi * vm + n]);
                let cs = view_cs[gidx * 2usize];
                let sn = view_cs[gidx * 2usize + 1usize];
                let u = cs * tx + sn * tz;
                let f = (kx * u + ky * ty) * inv_b;
                let a = tau * (f - f.floor());
                let ca = a.cos();
                let sa = a.sin();
                let y_idx = (pi * vm + n) * ku + j;
                let yr = y_re[y_idx];
                let yi = y_im[y_idx];
                let xr = (yr * ca - yi * sa) * wt;
                let xi = (yr * sa + yi * ca) * wt;
                let c2 = w[y_idx] * wt;

                let foff = gidx * 6usize;
                let e00 = view_frames[foff];
                let e01 = view_frames[foff + 1usize];
                let e02 = view_frames[foff + 2usize];
                let e10 = view_frames[foff + 3usize];
                let e11 = view_frames[foff + 4usize];
                let e12 = view_frames[foff + 5usize];

                let er00 = e00 * r00 + e01 * r10 + e02 * r20;
                let er01 = e00 * r01 + e01 * r11 + e02 * r21;
                let er02 = e00 * r02 + e01 * r12 + e02 * r22;
                let er10 = e10 * r00 + e11 * r10 + e12 * r20;
                let er11 = e10 * r01 + e11 * r11 + e12 * r21;
                let er12 = e10 * r02 + e11 * r12 + e12 * r22;

                let vx = er00 * kxp + er10 * kyp;
                let vy = er01 * kxp + er11 * kyp;
                let vz = er02 * kxp + er12 * kyp;

                for sg in 0..usize::cast_from(n_sym) {
                    let goff = sg * 9usize;
                    let qx = sym_mats[goff] * vx + sym_mats[goff + 3usize] * vy + sym_mats[goff + 6usize] * vz;
                    let qy = sym_mats[goff + 1usize] * vx + sym_mats[goff + 4usize] * vy + sym_mats[goff + 7usize] * vz;
                    let qz = sym_mats[goff + 2usize] * vx + sym_mats[goff + 5usize] * vy + sym_mats[goff + 8usize] * vz;
                    if qx.abs() <= lim && qy.abs() <= lim && qz.abs() <= lim {
                        splat_point_cas(acc_re, acc_im, acc_den, base, qx, qy, qz, xr, xi, c2, nu, mask);
                        splat_point_cas(acc_re, acc_im, acc_den, base, -qx, -qy, -qz, xr, -xi, c2, nu, mask);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spa::geom::{grid, local, mul};
    use crate::spa::refine::random_rotation;
    use crate::spa::volume::{pad_for, Accum, Projector};
    use crate::spa::Rng;
    use crate::sta::tilt::frame;
    use crate::sta::tilt::tests::{corr, particles, phantom, series, N};
    use crate::sta::tilt_align::{exact, llr, per_view, AlignDevice, Group, Hyp, Prior, Stack, State, Sub};
    use crate::sta::IDENTITY;
    use std::time::Instant;

    fn make_synthetic(n_particles: usize, n_views: usize) -> (Half, Vec<Stack>, Vec<Group>, Vec<usize>, Vec<usize>, Vec<Vec<bool>>, Vec<f32>) {
        let truth = particles(n_particles);
        let thetas: Vec<f64> = (0..n_views).map(|i| -40.0 + 80.0 * i as f64 / (n_views - 1).max(1) as f64).collect();
        let defocus: Vec<f64> = (0..n_views).map(|i| 20000.0 + 400.0 * i as f64).collect();
        let ser = series(&truth, &thetas, Some(&defocus));
        let whole = Half::new(N, N as f64 / 2.0 - 2.0);
        let k = whole.len();
        let fft = crate::fft::Fft::new(N);
        let mut stacks = Vec::with_capacity(n_particles);
        for p in &truth {
            let mut st = Stack { views: vec![], y: vec![], w: vec![] };
            for v in 0..n_views {
                let (centre, df) = ser.place(p.at, v);
                let Some((re, im, off)) = ser.patch(v, centre, N, &fft) else { continue };
                st.views.push(v as u16);
                let tr = ser.transfer(v, df, &whole);
                for j in 0..k {
                    let [kx, ky] = whole.k[j];
                    let a = 2.0 * std::f64::consts::PI * (kx as f64 * off[0] + ky as f64 * off[1]) / N as f64;
                    let (sn, cs) = (a.sin() as f32, a.cos() as f32);
                    let (r, m) = (re[whole.idx[j] as usize], im[whole.idx[j] as usize]);
                    let c = tr[j];
                    st.y.push((r * cs - m * sn) * c * 0.01);
                    st.y.push((r * sn + m * cs) * c * 0.01);
                    st.w.push(c * c * 0.01);
                }
            }
            stacks.push(st);
        }
        let group = Group {
            frames: ser.views.iter().map(|v| frame(v.theta)).collect(),
            cs: ser.views.iter().map(|v| (v.theta.to_radians().cos(), v.theta.to_radians().sin())).collect(),
            g: 1.0,
            noise: vec![100.0; N / 2 + 2],
            inv_noise: vec![0.01; n_views * (N / 2 + 2)],
            scale: vec![1.0; n_views],
        };
        let source_of = vec![0; n_particles];
        let set_of: Vec<usize> = (0..n_particles).map(|i| i % 8).collect();
        let skip: Vec<Vec<bool>> = (0..n_particles)
            .map(|i| (0..stacks[i].views.len()).map(|n| (i + n) % 8 == 0).collect())
            .collect();
        (whole, stacks, vec![group], source_of, set_of, skip, phantom())
    }

    fn require_gpu_or_skip() -> Option<GpuCtx> {
        match GpuCtx::select(AlignDevice::Auto, 64 << 20).unwrap() {
            Some(ctx) => Some(ctx),
            None => {
                assert!(std::env::var_os("TMV_REQUIRE_GPU").is_none(), "GPU required by TMV_REQUIRE_GPU");
                None
            }
        }
    }

    /// Unit test: GPU vs CPU per-(particle, orientation) 3D-band scores for BOTH Design 1A (Separable)
    /// and Design 1B (GEMM), plus `local` fused kernel.
    ///
    /// fp32 error budget:
    /// - 3D-band LLR score: |gpu - cpu| <= max(5e-2, 5e-4 * |cpu|) (fp32 sum over <=6800 complex terms + peak)
    /// - shift vector (when peak voxel agrees): |t_gpu - t_cpu| <= 0.02 px
    #[test]
    fn gpu_vs_cpu_3d_band_scores_match() {
        let Some(mut gpu) = require_gpu_or_skip() else { return };
        eprintln!("gpu_vs_cpu_3d_band_scores_match on {}", gpu.backend_name);
        let (whole, stacks, groups, source_of, set_of, skip, model) = make_synthetic(16, 15);
        let engine = Engine::new(N, 8.5, 1.0, 11.0);
        let m = engine.band.k.len();
        let mut rng = Rng(17);
        let on_band: Vec<cc::Reference> = (0..8).map(|_| engine.reference(&model)).collect();
        let prepared: Vec<(Prepared, Vec<f32>)> = (0..16)
            .map(|_| {
                let re: Vec<f32> = (0..m).map(|_| rng.gauss() as f32 * 0.5).collect();
                let im: Vec<f32> = (0..m).map(|_| rng.gauss() as f32 * 0.5).collect();
                let w: Vec<f32> = (0..m).map(|_| 0.1 + rng.unit() as f32).collect();
                (Prepared { re, im, open: vec![true; m], norm: 1.0 }, w)
            })
            .collect();
        let rots: Vec<Mat> = (0..32).map(|_| random_rotation(&mut rng)).collect();

        for (reach, free) in [(1usize, false), (2usize, false), (2usize, true)] {
            let s = reach as i32;
            let side = 2 * reach + 1;
            let fall_near = 0.25;
            let fall_axis: Vec<f32> = (-s..=s).map(|d| ((d as f64).powi(2) * fall_near) as f32).collect();

            // CPU reference
            let mut cpu_scores = Vec::with_capacity(16 * rots.len());
            for i in 0..16 {
                let (x, w) = &prepared[i];
                for r in &rots {
                    let turned = engine.turn(&on_band[set_of[i]], r);
                    let power = engine.power(&turned, w);
                    let mut cube = engine.shifts(x, &turned, reach);
                    for z in 0..side {
                        for y in 0..side {
                            for xx in 0..side {
                                cube[(z * side + y) * side + xx] -= 0.5 * (fall_axis[z] + fall_axis[y] + fall_axis[xx]);
                            }
                        }
                    }
                    let (_, t) = cc::peak(&cube, s);
                    let near: [usize; 3] = std::array::from_fn(|a| (t[a].round() as i32 + s) as usize);
                    let top = cube[(near[2] * side + near[1]) * side + near[0]] as f64
                        + 0.5 * (fall_axis[near[2]] + fall_axis[near[1]] + fall_axis[near[0]]) as f64;
                    let prior = -(fall_axis[near[2]] + fall_axis[near[1]] + fall_axis[near[0]]) as f64;
                    cpu_scores.push(((llr(top, power, free) + prior) as f32, t));
                }
            }

            for algo in [GlobalAlgo::Separable, GlobalAlgo::Gemm] {
                let got = gpu
                    .global_scores_dense(&engine, &on_band, &prepared, &set_of, &rots, reach, &fall_axis, free, algo)
                    .unwrap();
                let mut max_abs = 0f32;
                let mut max_rel = 0f32;
                let mut max_dt = 0f64;
                for (idx, (&(cs, ct), &(gs, gt))) in cpu_scores.iter().zip(&got).enumerate() {
                    let abs_err = (cs - gs).abs();
                    let rel_err = abs_err / cs.abs().max(1.0);
                    let dt = (0..3).map(|a| (ct[a] - gt[a]).powi(2)).sum::<f64>().sqrt();
                    max_abs = max_abs.max(abs_err);
                    max_rel = max_rel.max(rel_err);
                    max_dt = max_dt.max(dt);
                    let tol = (5e-2f32).max(5e-4 * cs.abs());
                    assert!(abs_err <= tol, "algo={algo:?} reach={reach} free={free} idx={idx}: cpu={cs} gpu={gs} err={abs_err} tol={tol}");
                    assert!(dt <= 0.02, "algo={algo:?} reach={reach} free={free} idx={idx}: cpu_t={ct:?} gpu_t={gt:?} dt={dt}");
                }
                eprintln!("  3D band {algo:?} reach={reach} free={free}: max_abs={max_abs:.5} max_rel={max_rel:.2e} max_dt={max_dt:.5}px");
            }

            // Also test `local_search` on a subset of pairs.
            let items: Vec<(usize, Mat)> = (0..16).flat_map(|i| rots[..8].iter().map(move |&r| (i, r))).collect();
            let got_loc = gpu.local_search(&engine, &on_band, &prepared, &set_of, &items, reach, &fall_axis, free).unwrap();
            let mut max_loc_err = 0f32;
            for (k_i, &(pi, _)) in items.iter().enumerate() {
                let r_idx = k_i % 8;
                let (cs, ct) = cpu_scores[pi * rots.len() + r_idx];
                let (gs, gt) = got_loc[k_i];
                let err = (cs - gs).abs();
                let dt = (0..3).map(|a| (ct[a] - gt[a]).powi(2)).sum::<f64>().sqrt();
                max_loc_err = max_loc_err.max(err);
                let tol = (5e-2f32).max(5e-4 * cs.abs());
                assert!(err <= tol && dt <= 0.02, "local reach={reach} free={free} k={k_i}: cpu=({cs},{ct:?}) gpu=({gs},{gt:?})");
            }
            eprintln!("  3D local_fused reach={reach} free={free}: max_abs={max_loc_err:.5}");
        }
        let _ = (whole, stacks, groups, source_of, skip);
    }

    /// Unit test: GPU vs CPU `place_search` (`scatter` and sub-voxel shift peak) for `reach = 4`
    /// with both `free = false` and `free = true`.
    ///
    /// fp32 error budget:
    /// - shift vector: |t_gpu - t_cpu| <= 0.02 px
    /// - scatter: |s_gpu - s_cpu| <= max(1e-3, 1e-3 * |s_cpu|)
    #[test]
    fn gpu_vs_cpu_place_match() {
        let Some(mut gpu) = require_gpu_or_skip() else { return };
        eprintln!("gpu_vs_cpu_place_match on {}", gpu.backend_name);
        let (_, _, _, _, set_of, _, model) = make_synthetic(12, 15);
        let engine = Engine::new(N, 6.5, 1.0, 11.0);
        let m = engine.band.k.len();
        let mut rng = Rng(29);
        let on_band: Vec<cc::Reference> = (0..8).map(|_| engine.reference(&model)).collect();
        let prepared: Vec<(Prepared, Vec<f32>)> = (0..12)
            .map(|_| {
                let re: Vec<f32> = (0..m).map(|_| rng.gauss() as f32 * 0.3).collect();
                let im: Vec<f32> = (0..m).map(|_| rng.gauss() as f32 * 0.3).collect();
                let w: Vec<f32> = (0..m).map(|_| 0.1 + rng.unit() as f32).collect();
                (Prepared { re, im, open: vec![true; m], norm: 1.0 }, w)
            })
            .collect();
        let rots: Vec<Mat> = (0..48).map(|_| random_rotation(&mut rng)).collect();
        let has_views = vec![true; 12];
        let about: Vec<[f64; 3]> = (0..12).map(|_| [rng.gauss() * 0.5, rng.gauss() * 0.5, rng.gauss() * 0.5]).collect();
        let pick: Vec<[f64; 3]> = (0..12).map(|_| [rng.gauss() * 0.3, rng.gauss() * 0.3, rng.gauss() * 0.3]).collect();
        let reach = 4usize;
        let s = reach as i32;
        let side = 2 * reach + 1;
        let prior_fall = 0.08;
        let turned: Vec<Vec<cc::Turned>> = rots.iter().map(|r| on_band.iter().map(|o| engine.turn(o, r)).collect()).collect();

        for free in [false, true] {
            let gpu_res = gpu
                .place_search(&engine, &on_band, &prepared, &set_of, &has_views, &rots, &about, &pick, reach, prior_fall, free)
                .unwrap();
            let mut max_dt = 0f64;
            let mut max_ds = 0f64;
            let count = rots.len() as f64;
            for i in 0..12 {
                let (x, w) = &prepared[i];
                let powers: Vec<f64> = turned.iter().map(|t| engine.power(&t[set_of[i]], w)).collect();
                let cubes: Vec<Vec<f32>> = turned.iter().map(|t| engine.shifts(x, &t[set_of[i]], reach)).collect();
                let middle = |c: &Vec<f32>| c[c.len() / 2] as f64;
                let mean = cubes.iter().map(middle).sum::<f64>() / count;
                let var = cubes.iter().map(|c| (middle(c) - mean).powi(2)).sum::<f64>() / count;
                let expected = 0.5 * powers.iter().sum::<f64>() / count;
                let scatter_c = if expected > 0.0 { var / expected } else { 1.0 };
                let top = cubes.iter().zip(&powers).flat_map(|(c, n)| c.iter().map(|v| llr(*v as f64, *n, free))).fold(f64::MIN, f64::max);
                let mut sum = vec![0f64; side * side * side];
                for (c, n) in cubes.iter().zip(&powers) {
                    for (o, v) in sum.iter_mut().zip(c) {
                        *o += (llr(*v as f64, *n, free) - top).exp();
                    }
                }
                let mut cube = vec![0f32; side * side * side];
                for z in 0..side {
                    for y in 0..side {
                        for xx in 0..side {
                            let j = (z * side + y) * side + xx;
                            let d = [xx, y, z];
                            let pr: f64 = (0..3).map(|a| (about[i][a] + d[a] as f64 - s as f64 - pick[i][a]).powi(2)).sum::<f64>() * prior_fall;
                            cube[j] = (sum[j].max(1e-300).ln() - pr) as f32;
                        }
                    }
                }
                let (_, tc) = cc::peak(&cube, s);
                let (tg, scatter_g) = gpu_res[i].unwrap();
                let dt = (0..3).map(|a| (tc[a] - tg[a]).powi(2)).sum::<f64>().sqrt();
                let ds = (scatter_c - scatter_g).abs();
                max_dt = max_dt.max(dt);
                max_ds = max_ds.max(ds);
                assert!(dt <= 0.02, "place free={free} i={i}: cpu_t={tc:?} gpu_t={tg:?} dt={dt}");
                assert!(ds <= (1e-3f64).max(1e-3 * scatter_c.abs()), "place free={free} i={i}: cpu_s={scatter_c} gpu_s={scatter_g}");
            }
            eprintln!("  place free={free} (12 parts × 48 rots, reach=4): max_dt={max_dt:.6}px max_dscatter={max_ds:.6}");
        }
    }

    /// Unit test: GPU vs CPU `exact` rescoring (per particle x orientation) and `per_view`
    /// contributions (per particle x view).
    ///
    /// fp32 error budget:
    /// - per-view cross & power: |gpu - cpu| <= max(5e-3, 5e-4 * |cpu|)
    /// - exact LLR score: |gpu - cpu| <= max(5e-2, 5e-4 * |cpu|), shift |dt| <= 0.02 px
    #[test]
    fn gpu_vs_cpu_exact_and_per_view_match() {
        let Some(mut gpu) = require_gpu_or_skip() else { return };
        eprintln!("gpu_vs_cpu_exact_and_per_view_match on {}", gpu.backend_name);
        let (whole, stacks, groups, source_of, set_of, skip, model) = make_synthetic(16, 21);
        gpu.upload_stacks(&stacks, &groups, &source_of, &skip, whole.len()).unwrap();
        let ball = cc::ball(N, 11.0, 3.0);
        let masked: Vec<f32> = model.iter().zip(&ball).map(|(a, m)| a * m).collect();
        let projectors: Vec<Projector> = (0..8).map(|_| Projector::new(&masked, N, pad_for(N))).collect();
        let sub = Sub::new(&whole, 9.5, 1.0);
        let mut rng = Rng(23);

        // 1) Per-view check
        let pv_items: Vec<(usize, usize, Mat, [f64; 3])> = (0..16)
            .map(|i| (i, set_of[i], random_rotation(&mut rng), [rng.gauss() * 0.8, rng.gauss() * 0.8, rng.gauss() * 0.8]))
            .collect();
        let gpu_pv = gpu.per_view_batch(&projectors, &whole, &sub, &pv_items).unwrap();
        let mut max_dc = 0f64;
        let mut max_dp = 0f64;
        for (idx, &(pi, si, r, t)) in pv_items.iter().enumerate() {
            let cpu_v = per_view(&stacks[pi], &groups[source_of[pi]], &projectors[si], &whole, &sub, &r, t);
            assert_eq!(cpu_v.len(), gpu_pv[idx].len());
            for (v, (&(cc, cp), &(gc, gp))) in cpu_v.iter().zip(&gpu_pv[idx]).enumerate() {
                let dc = (cc - gc).abs();
                let dp = (cp - gp).abs();
                max_dc = max_dc.max(dc);
                max_dp = max_dp.max(dp);
                assert!(dc <= (5e-3f64).max(5e-4 * cc.abs()), "per_view item={idx} v={v}: c cpu={cc} gpu={gc}");
                assert!(dp <= (5e-3f64).max(5e-4 * cp.abs()), "per_view item={idx} v={v}: p cpu={cp} gpu={gp}");
            }
        }
        eprintln!("  per_view (16×21): max_dc={max_dc:.6} max_dp={max_dp:.6}");

        // 2) Exact rescoring check (both free=false and free=true)
        let ex_items: Vec<(usize, usize, Mat, [f64; 3], Prior)> = (0..16)
            .flat_map(|i| {
                let mut v = vec![];
                for _ in 0..8 {
                    let r = random_rotation(&mut rng);
                    let t0 = [rng.gauss() * 0.5, rng.gauss() * 0.5, rng.gauss() * 0.5];
                    let pr = Prior { centre: [0.2, -0.1, 0.3], fall: 0.15 };
                    v.push((i, set_of[i], r, t0, pr));
                }
                v
            })
            .collect();
        for free in [false, true] {
            let gpu_ex = gpu.exact_rescore_batch(&projectors, &whole, &sub, &ex_items, free).unwrap();
            let mut max_ds = 0f64;
            let mut max_dt = 0f64;
            for (idx, &(pi, si, r, t0, pr)) in ex_items.iter().enumerate() {
                let (cs, ct, _, _) = exact(&stacks[pi], &groups[source_of[pi]], &projectors[si], &whole, &sub, &r, t0, &pr, free, &skip[pi]);
                let (gs, gt, _, _) = gpu_ex[idx];
                let ds = (cs - gs).abs();
                let dt = (0..3).map(|a| (ct[a] - gt[a]).powi(2)).sum::<f64>().sqrt();
                max_ds = max_ds.max(ds);
                max_dt = max_dt.max(dt);
                let tol = (5e-2f64).max(5e-4 * cs.abs());
                assert!(ds <= tol, "exact free={free} idx={idx}: cpu={cs} gpu={gs} ds={ds} tol={tol}");
                assert!(dt <= 0.02, "exact free={free} idx={idx}: cpu_t={ct:?} gpu_t={gt:?} dt={dt}");
            }
            eprintln!("  exact free={free} (128 items): max_ds={max_ds:.6} max_dt={max_dt:.6}px");
        }
    }

    /// Unit test: GPU vs CPU `sums()` fold-out Fourier accumulation (G2).
    ///
    /// fp32 error budget:
    /// - relative L2 error across all 8 fold Accum grids (re, im, den) < 1e-4
    /// - reconstructed half-map correlation > 0.99999
    #[test]
    fn gpu_vs_cpu_sums_match() {
        let Some(mut gpu) = require_gpu_or_skip() else { return };
        eprintln!("gpu_vs_cpu_sums_match on {} (f32_atomic={})", gpu.backend_name, gpu.supports_f32_atomic_add);
        let (whole, stacks, groups, source_of, set_of, skip, _) = make_synthetic(16, 21);
        gpu.upload_stacks(&stacks, &groups, &source_of, &skip, whole.len()).unwrap();
        let mut rng = Rng(31);
        let state: Vec<State> = (0..16)
            .map(|_| {
                let hyps: Vec<Hyp> = (0..6)
                    .map(|h| Hyp {
                        r: random_rotation(&mut rng),
                        t: [rng.gauss() * 0.7, rng.gauss() * 0.7, rng.gauss() * 0.7],
                        llr: 0.0,
                        w: 1.0 / (h + 1) as f64,
                    })
                    .collect();
                State { at: [0.0; 3], pick: [0.0; 3], hyps, scatter: 1.0 }
            })
            .collect();
        let pad = pad_for(N);
        let sym = [IDENTITY];
        let k = whole.len();
        // CPU reference sums
        let mut cpu_acc: Vec<Accum> = (0..8).map(|_| Accum::new(N, pad)).collect();
        for i in 0..16 {
            let st = &stacks[i];
            let gr = &groups[source_of[i]];
            let mut out = vec![];
            let (mut x, mut c2) = (vec![0f32; 2 * k], vec![0f32; k]);
            for h in &state[i].hyps {
                let wt = h.w as f32;
                for (n, &v) in st.views.iter().enumerate() {
                    let (cs, sn) = gr.cs[v as usize];
                    let u = cs * h.t[0] + sn * h.t[2];
                    for j in 0..k {
                        let [kx, ky] = whole.k[j];
                        let a = 2.0 * std::f64::consts::PI * (kx as f64 * u + ky as f64 * h.t[1]) / N as f64;
                        let (sa, ca) = (a.sin() as f32, a.cos() as f32);
                        let (yr, yi) = (st.y[(n * k + j) * 2], st.y[(n * k + j) * 2 + 1]);
                        x[2 * j] = (yr * ca - yi * sa) * wt;
                        x[2 * j + 1] = (yr * sa + yi * ca) * wt;
                        c2[j] = st.w[n * k + j] * wt;
                    }
                    cpu_acc[set_of[i]].points(&mul(&gr.frames[v as usize], &h.r), &sym, &whole, &x, &c2, &mut out);
                }
            }
            cpu_acc[set_of[i]].insert(&out);
        }

        let gpu_acc = gpu.sums(N, pad, 8, &whole, &state, &set_of, &sym).unwrap();
        let mut sq_err = 0f64;
        let mut sq_ref = 0f64;
        for f in 0..8 {
            for (a, b) in cpu_acc[f].re.iter().zip(&gpu_acc[f].re) {
                sq_err += (*a as f64 - *b as f64).powi(2);
                sq_ref += (*a as f64).powi(2);
            }
            for (a, b) in cpu_acc[f].im.iter().zip(&gpu_acc[f].im) {
                sq_err += (*a as f64 - *b as f64).powi(2);
                sq_ref += (*a as f64).powi(2);
            }
            for (a, b) in cpu_acc[f].den.iter().zip(&gpu_acc[f].den) {
                sq_err += (*a as f64 - *b as f64).powi(2);
                sq_ref += (*a as f64).powi(2);
            }
        }
        let rel_l2 = (sq_err / sq_ref.max(1e-30)).sqrt();
        let rec_cpu = cpu_acc[0].reconstruct(None);
        let rec_gpu = gpu_acc[0].reconstruct(None);
        let c = corr(&rec_cpu, &rec_gpu);
        eprintln!("  sums (16 parts × 6 hyps × 21 views): rel_l2={rel_l2:.2e}, reconstruct corr={c:.7}");
        assert!(rel_l2 < 1e-4, "sums rel_l2 too high: {rel_l2}");
        assert!(c > 0.99999, "reconstruct corr too low: {c}");
    }

    #[test]
    fn gpu_memory_cap_12gb_guard_triggers() {
        assert!(GpuCtx::select(AlignDevice::Cpu, 1 << 20).unwrap().is_none());
        let over = MAX_GPU_BYTES + (512 << 20);
        // `Auto` falls back cleanly to CPU (`Ok(None)`) when over 12 GiB cap.
        assert!(GpuCtx::select(AlignDevice::Auto, over).unwrap().is_none());
        // `Gpu` returns an error when over 12 GiB cap.
        assert!(GpuCtx::select(AlignDevice::Gpu, over).is_err());
        // At 4,858 particles × 21 views × 64² patches (`k = 1409`, `pad = 2`),
        // resident estimate must stay well below the 12 GiB cap.
        let k64 = Half::new(64, 30.0).len();
        let est64 = estimate_gpu_bytes(4858, 21, k64, 64, pad_for(64));
        eprintln!("estimate_gpu_bytes(4858, 21, k={k64}, b=64, pad=2) = {:.1} MiB", est64 as f64 / (1024.0 * 1024.0));
        assert!(est64 < 3u64 * 1024 * 1024 * 1024, "b=64 residency estimate unexpectedly large: {est64}");
        assert!(est64 + (512 << 20) < MAX_GPU_BYTES);
    }

    /// (c) CPU vs GPU parity at box 64 (`low_pass = 21.5` shells, past the b=32 Nyquist):
    /// checks `local_search` (for `reach = 1, 2, 3`, `side = 3, 5, 7`), `per_view_batch`,
    /// `exact_rescore_batch` (`free = false, true`), and `sums` (`128³ × 8 folds`).
    #[test]
    fn gpu_vs_cpu_box64_parity() {
        use crate::sta::tilt::tests::{corr_n, phantom64, series64};
        let Some(mut gpu) = require_gpu_or_skip() else { return };
        eprintln!("gpu_vs_cpu_box64_parity on {} (f32_atomic={})", gpu.backend_name, gpu.supports_f32_atomic_add);
        let b = 64usize;
        let n_particles = 12usize;
        let n_views = 21usize;
        let truth = particles(n_particles);
        let thetas: Vec<f64> = (0..n_views).map(|i| -40.0 + 80.0 * i as f64 / (n_views - 1) as f64).collect();
        let defocus: Vec<f64> = (0..n_views).map(|i| 18000.0 + 400.0 * i as f64).collect();
        let ser = series64(&truth, &thetas, Some(&defocus), 2, 1, 0.5, 19);
        let whole = Half::new(b, b as f64 / 2.0 - 2.0);
        let k = whole.len();
        let fft = crate::fft::Fft::new(b);
        let mut stacks = Vec::with_capacity(n_particles);
        for p in &truth {
            let mut st = Stack { views: vec![], y: vec![], w: vec![] };
            for v in 0..n_views {
                let (centre, df) = ser.place(p.at, v);
                let Some((re, im, off)) = ser.patch(v, centre, b, &fft) else { continue };
                st.views.push(v as u16);
                let tr = ser.transfer(v, df, &whole);
                for j in 0..k {
                    let [kx, ky] = whole.k[j];
                    let a = 2.0 * std::f64::consts::PI * (kx as f64 * off[0] + ky as f64 * off[1]) / b as f64;
                    let (sn, cs) = (a.sin() as f32, a.cos() as f32);
                    let (r, m) = (re[whole.idx[j] as usize], im[whole.idx[j] as usize]);
                    let c = tr[j];
                    st.y.push((r * cs - m * sn) * c * 0.01);
                    st.y.push((r * sn + m * cs) * c * 0.01);
                    st.w.push(c * c * 0.01);
                }
            }
            stacks.push(st);
        }
        let group = Group {
            frames: ser.views.iter().map(|v| frame(v.theta)).collect(),
            cs: ser.views.iter().map(|v| (v.theta.to_radians().cos(), v.theta.to_radians().sin())).collect(),
            g: 2.0,
            noise: vec![100.0; b / 2 + 2],
            inv_noise: vec![0.01; n_views * (b / 2 + 2)],
            scale: vec![1.0; n_views],
        };
        let groups = vec![group];
        let source_of = vec![0usize; n_particles];
        let set_of: Vec<usize> = (0..n_particles).map(|i| i % 8).collect();
        let skip: Vec<Vec<bool>> = (0..n_particles).map(|i| (0..stacks[i].views.len()).map(|n| (i + n) % 8 == 0).collect()).collect();
        gpu.upload_stacks(&stacks, &groups, &source_of, &skip, k).unwrap();

        let model = phantom64();
        let lp = 21.5f64;
        let radius = 22.0f64;
        let mut rng = Rng(41);

        // 1) `local_search` at b=64, low_pass=21.5, reach = 1, 2, 3, 4 (`side = 3, 5, 7, 9`)
        let engine = Engine::new(b, lp, 1.0, radius);
        let m = engine.band.k.len();
        eprintln!("  b=64 lp={lp} band_m={m} k_whole={k}");
        let on_band: Vec<cc::Reference> = (0..8).map(|_| engine.reference(&model)).collect();
        let prepared: Vec<(Prepared, Vec<f32>)> = (0..n_particles)
            .map(|_| {
                let re: Vec<f32> = (0..m).map(|_| rng.gauss() as f32 * 0.25).collect();
                let im: Vec<f32> = (0..m).map(|_| rng.gauss() as f32 * 0.25).collect();
                let w: Vec<f32> = (0..m).map(|_| 0.05 + 0.5 * rng.unit() as f32).collect();
                (Prepared { re, im, open: vec![true; m], norm: 1.0 }, w)
            })
            .collect();
        let items: Vec<(usize, Mat)> = (0..n_particles)
            .flat_map(|i| (0..4).map(move |_| (i, random_rotation(&mut Rng(100 + i as u64)))))
            .collect();
        for (reach, free) in [(1usize, false), (2usize, false), (3usize, false), (3usize, true), (4usize, false)] {
            let s = reach as i32;
            let side = 2 * reach + 1;
            let fall_near = 0.12;
            let fall_axis: Vec<f32> = (-s..=s).map(|d| ((d as f64).powi(2) * fall_near) as f32).collect();
            let got = gpu.local_search(&engine, &on_band, &prepared, &set_of, &items, reach, &fall_axis, free).unwrap();
            let mut max_abs = 0f32;
            let mut max_rel = 0f32;
            let mut max_dt = 0f64;
            for (idx, &(pi, ref r)) in items.iter().enumerate() {
                let (x, w) = &prepared[pi];
                let turned = engine.turn(&on_band[set_of[pi]], r);
                let power = engine.power(&turned, w);
                let mut cube = engine.shifts(x, &turned, reach);
                for z in 0..side {
                    for y in 0..side {
                        for xx in 0..side {
                            cube[(z * side + y) * side + xx] -= 0.5 * (fall_axis[z] + fall_axis[y] + fall_axis[xx]);
                        }
                    }
                }
                let (_, ct) = cc::peak(&cube, s);
                let near: [usize; 3] = std::array::from_fn(|a| (ct[a].round() as i32 + s) as usize);
                let top = cube[(near[2] * side + near[1]) * side + near[0]] as f64
                    + 0.5 * (fall_axis[near[2]] + fall_axis[near[1]] + fall_axis[near[0]]) as f64;
                let prior = -(fall_axis[near[2]] + fall_axis[near[1]] + fall_axis[near[0]]) as f64;
                let cs = (llr(top, power, free) + prior) as f32;
                let (gs, gt) = got[idx];
                let abs_err = (cs - gs).abs();
                let rel_err = abs_err / cs.abs().max(1.0);
                let dt = (0..3).map(|a| (ct[a] - gt[a]).powi(2)).sum::<f64>().sqrt();
                max_abs = max_abs.max(abs_err);
                max_rel = max_rel.max(rel_err);
                max_dt = max_dt.max(dt);
                let tol = (5e-2f32).max(5e-4 * cs.abs());
                assert!(abs_err <= tol, "b64 local reach={reach} free={free} idx={idx}: cpu={cs} gpu={gs} err={abs_err} tol={tol}");
                assert!(dt <= 0.02, "b64 local reach={reach} free={free} idx={idx}: cpu_t={ct:?} gpu_t={gt:?} dt={dt}");
            }
            eprintln!("  b64 local_fused reach={reach} free={free}: max_abs={max_abs:.5} max_rel={max_rel:.2e} max_dt={max_dt:.5}px");
        }

        // 2) `per_view_batch` and `exact_rescore_batch` at b=64, low_pass=21.5
        let ball = cc::ball(b, radius, 3.0);
        let masked: Vec<f32> = model.iter().zip(&ball).map(|(a, m)| a * m).collect();
        let projectors: Vec<Projector> = (0..8).map(|_| Projector::new(&masked, b, pad_for(b))).collect();
        let sub = Sub::new(&whole, lp, 1.0);
        let pv_items: Vec<(usize, usize, Mat, [f64; 3])> = (0..n_particles)
            .map(|i| (i, set_of[i], random_rotation(&mut rng), [rng.gauss() * 0.8, rng.gauss() * 0.8, rng.gauss() * 0.8]))
            .collect();
        let gpu_pv = gpu.per_view_batch(&projectors, &whole, &sub, &pv_items).unwrap();
        let (mut max_dc, mut max_dp) = (0f64, 0f64);
        for (idx, &(pi, si, r, t)) in pv_items.iter().enumerate() {
            let cpu_v = per_view(&stacks[pi], &groups[0], &projectors[si], &whole, &sub, &r, t);
            for (v, (&(cc, cp), &(gc, gp))) in cpu_v.iter().zip(&gpu_pv[idx]).enumerate() {
                let (dc, dp) = ((cc - gc).abs(), (cp - gp).abs());
                max_dc = max_dc.max(dc);
                max_dp = max_dp.max(dp);
                assert!(dc <= (5e-3f64).max(5e-4 * cc.abs()), "b64 per_view item={idx} v={v}: c cpu={cc} gpu={gc}");
                assert!(dp <= (5e-3f64).max(5e-4 * cp.abs()), "b64 per_view item={idx} v={v}: p cpu={cp} gpu={gp}");
            }
        }
        eprintln!("  b64 per_view (12×21, ks={}): max_dc={max_dc:.6} max_dp={max_dp:.6}", sub.half.len());

        let ex_items: Vec<(usize, usize, Mat, [f64; 3], Prior)> = (0..n_particles)
            .flat_map(|i| {
                let mut v = vec![];
                for _ in 0..4 {
                    v.push((i, set_of[i], random_rotation(&mut rng), [rng.gauss() * 0.6, rng.gauss() * 0.6, rng.gauss() * 0.6], Prior { centre: [0.1, -0.2, 0.2], fall: 0.08 }));
                }
                v
            })
            .collect();
        for free in [false, true] {
            let gpu_ex = gpu.exact_rescore_batch(&projectors, &whole, &sub, &ex_items, free).unwrap();
            let (mut max_ds, mut max_dt) = (0f64, 0f64);
            for (idx, &(pi, si, r, t0, pr)) in ex_items.iter().enumerate() {
                let (cs, ct, _, _) = exact(&stacks[pi], &groups[0], &projectors[si], &whole, &sub, &r, t0, &pr, free, &skip[pi]);
                let (gs, gt, _, _) = gpu_ex[idx];
                let ds = (cs - gs).abs();
                let dt = (0..3).map(|a| (ct[a] - gt[a]).powi(2)).sum::<f64>().sqrt();
                max_ds = max_ds.max(ds);
                max_dt = max_dt.max(dt);
                let tol = (5e-2f64).max(5e-4 * cs.abs());
                assert!(ds <= tol, "b64 exact free={free} idx={idx}: cpu={cs} gpu={gs} ds={ds} tol={tol}");
                assert!(dt <= 0.02, "b64 exact free={free} idx={idx}: cpu_t={ct:?} gpu_t={gt:?} dt={dt}");
            }
            eprintln!("  b64 exact free={free} (48 items, ks={}): max_ds={max_ds:.6} max_dt={max_dt:.6}px", sub.half.len());
        }

        // 3) `sums` at b=64, pad=2 (128³ × 8 folds)
        let state: Vec<State> = (0..n_particles)
            .map(|_| State {
                at: [0.0; 3],
                pick: [0.0; 3],
                hyps: (0..4)
                    .map(|h| Hyp {
                        r: random_rotation(&mut rng),
                        t: [rng.gauss() * 0.8, rng.gauss() * 0.8, rng.gauss() * 0.8],
                        llr: 0.0,
                        w: 1.0 / (h + 1) as f64,
                    })
                    .collect(),
                scatter: 1.0,
            })
            .collect();
        let pad = pad_for(b);
        let sym = [IDENTITY];
        let mut cpu_acc: Vec<Accum> = (0..8).map(|_| Accum::new(b, pad)).collect();
        for i in 0..n_particles {
            let st = &stacks[i];
            let gr = &groups[0];
            let mut out = vec![];
            let (mut x, mut c2) = (vec![0f32; 2 * k], vec![0f32; k]);
            for h in &state[i].hyps {
                let wt = h.w as f32;
                for (n, &v) in st.views.iter().enumerate() {
                    let (cs, sn) = gr.cs[v as usize];
                    let u = cs * h.t[0] + sn * h.t[2];
                    for j in 0..k {
                        let [kx, ky] = whole.k[j];
                        let a = 2.0 * std::f64::consts::PI * (kx as f64 * u + ky as f64 * h.t[1]) / b as f64;
                        let (sa, ca) = (a.sin() as f32, a.cos() as f32);
                        let (yr, yi) = (st.y[(n * k + j) * 2], st.y[(n * k + j) * 2 + 1]);
                        x[2 * j] = (yr * ca - yi * sa) * wt;
                        x[2 * j + 1] = (yr * sa + yi * ca) * wt;
                        c2[j] = st.w[n * k + j] * wt;
                    }
                    cpu_acc[set_of[i]].points(&mul(&gr.frames[v as usize], &h.r), &sym, &whole, &x, &c2, &mut out);
                }
            }
            cpu_acc[set_of[i]].insert(&out);
        }
        let gpu_acc = gpu.sums(b, pad, 8, &whole, &state, &set_of, &sym).unwrap();
        let (mut sq_err, mut sq_ref) = (0f64, 0f64);
        for f in 0..8 {
            for (a, c) in cpu_acc[f].re.iter().zip(&gpu_acc[f].re) {
                sq_err += (*a as f64 - *c as f64).powi(2);
                sq_ref += (*a as f64).powi(2);
            }
            for (a, c) in cpu_acc[f].im.iter().zip(&gpu_acc[f].im) {
                sq_err += (*a as f64 - *c as f64).powi(2);
                sq_ref += (*a as f64).powi(2);
            }
            for (a, c) in cpu_acc[f].den.iter().zip(&gpu_acc[f].den) {
                sq_err += (*a as f64 - *c as f64).powi(2);
                sq_ref += (*a as f64).powi(2);
            }
        }
        let rel_l2 = (sq_err / sq_ref.max(1e-30)).sqrt();
        let rec_cpu = cpu_acc[0].reconstruct(None);
        let rec_gpu = gpu_acc[0].reconstruct(None);
        let c = corr_n(&rec_cpu, &rec_gpu, b, radius);
        eprintln!("  b64 sums (12 parts × 4 hyps × 21 views, 128³×8): rel_l2={rel_l2:.2e}, reconstruct corr={c:.7}");
        assert!(rel_l2 < 1e-4, "b64 sums rel_l2 too high: {rel_l2}");
        assert!(c > 0.99999, "b64 reconstruct corr too low: {c}");
    }

    /// G0 Microbenchmark: Head-to-head CPU vs GPU Design 1A (Separable) vs Design 1B (GEMM)
    /// on realistic TS_026 shapes (`P = 806, V = 21, R = 4392, reach = 1 & 2`), plus `place`,
    /// `local`, `exact` (`806 * 48 = 38,688` items), and `sums` (`16,000` hyps).
    ///
    /// Run explicitly:
    /// `cargo test --release --no-default-features --features cli --lib sta::tilt_align_gpu::tests::g0_microbench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn g0_microbench() {
        let Some(mut gpu) = require_gpu_or_skip() else {
            eprintln!("G0: no GPU available");
            return;
        };
        eprintln!("=== G0 MICROBENCHMARK on {} (budget {:.2} GiB, f32_atomic={}) ===", gpu.backend_name, gpu.budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0), gpu.supports_f32_atomic_add);
        let p_n = 806usize;
        let v_n = 21usize;
        let whole = Half::new(N, N as f64 / 2.0 - 2.0);
        let k = whole.len();
        let mut rng = Rng(42);
        let model = phantom();
        let ball = cc::ball(N, 11.0, 3.0);
        let masked: Vec<f32> = model.iter().zip(&ball).map(|(a, m)| a * m).collect();

        // Build synthetic TS_026-sized stacks (806 particles × 21 views × 306 coeffs).
        let thetas: Vec<f64> = (0..v_n).map(|i| -20.0 + 2.0 * i as f64).collect();
        let group = Group {
            frames: thetas.iter().map(|&t| frame(t)).collect(),
            cs: thetas.iter().map(|&t| (t.to_radians().cos(), t.to_radians().sin())).collect(),
            g: 1.0,
            noise: vec![100.0; N / 2 + 2],
            inv_noise: vec![0.01; v_n * (N / 2 + 2)],
            scale: vec![1.0; v_n],
        };
        let stacks: Vec<Stack> = (0..p_n)
            .map(|_| Stack {
                views: (0..v_n as u16).collect(),
                y: (0..v_n * 2 * k).map(|_| rng.gauss() as f32 * 0.1).collect(),
                w: (0..v_n * k).map(|_| 0.05 + 0.05 * rng.unit() as f32).collect(),
            })
            .collect();
        let groups = vec![group];
        let source_of = vec![0usize; p_n];
        let set_of: Vec<usize> = (0..p_n).map(|i| i % 8).collect();
        let has_views = vec![true; p_n];
        let skip: Vec<Vec<bool>> = (0..p_n).map(|i| (0..v_n).map(|n| (i + n) % 8 == 0).collect()).collect();

        let t_up = Instant::now();
        gpu.upload_stacks(&stacks, &groups, &source_of, &skip, k).unwrap();
        eprintln!("G0 upload_stacks (P={p_n}, V={v_n}, k={k}): {:.3} s", t_up.elapsed().as_secs_f64());

        // 1) Global 3D-band: reach=1 (M~1619) and reach=2 (M~3177 and M~5800)
        let rots = grid(15.0);
        eprintln!("G0 global grid(15°) = {} rotations", rots.len());
        for (lp, reach) in [(7.19, 1usize), (9.45, 2usize), (11.5, 2usize)] {
            let engine = Engine::new(N, lp, 1.0, 11.0);
            let m = engine.band.k.len();
            let on_band: Vec<cc::Reference> = (0..8).map(|_| engine.reference(&model)).collect();
            let prepared: Vec<(Prepared, Vec<f32>)> = (0..p_n)
                .map(|_| {
                    let re: Vec<f32> = (0..m).map(|_| rng.gauss() as f32 * 0.1).collect();
                    let im: Vec<f32> = (0..m).map(|_| rng.gauss() as f32 * 0.1).collect();
                    let w: Vec<f32> = (0..m).map(|_| 0.1 + rng.unit() as f32).collect();
                    (Prepared { re, im, open: vec![true; m], norm: 1.0 }, w)
                })
                .collect();
            let s = reach as i32;
            let fall_axis: Vec<f32> = (-s..=s).map(|d| (d as f32).powi(2) * 0.25).collect();

            // Warm-up on 64 rotations, then full 4392 rotations for BOTH Design 1A and 1B!
            for algo in [GlobalAlgo::Gemm, GlobalAlgo::Separable] {
                let _ = gpu.global_search(&engine, &on_band, &prepared, &set_of, &has_views, &rots[..64], reach, &fall_axis, false, algo).unwrap();
                let t0 = Instant::now();
                let _ = gpu.global_search(&engine, &on_band, &prepared, &set_of, &has_views, &rots, reach, &fall_axis, false, algo).unwrap();
                let dt = t0.elapsed().as_secs_f64();
                eprintln!("G0 GLOBAL lp={lp:.2} M={m} reach={reach} algo={algo:?}: {dt:.3} s (4392 rots × {p_n} parts)");
            }
        }

        // 2) Place search: 552 rotations, reach=6
        {
            let engine = Engine::new(N, 6.34, 1.0, 11.0);
            let m = engine.band.k.len();
            let on_band: Vec<cc::Reference> = (0..8).map(|_| engine.reference(&model)).collect();
            let prepared: Vec<(Prepared, Vec<f32>)> = (0..p_n)
                .map(|_| (Prepared { re: vec![0.1; m], im: vec![-0.05; m], open: vec![true; m], norm: 1.0 }, vec![0.2; m]))
                .collect();
            let prots = grid(30.0);
            let about = vec![[0.0; 3]; p_n];
            let pick = vec![[0.0; 3]; p_n];
            let _ = gpu.place_search(&engine, &on_band, &prepared[..16], &set_of[..16], &has_views[..16], &prots, &about[..16], &pick[..16], 6, 0.1, false).unwrap();
            let t0 = Instant::now();
            let _ = gpu.place_search(&engine, &on_band, &prepared, &set_of, &has_views, &prots, &about, &pick, 6, 0.1, false).unwrap();
            eprintln!("G0 PLACE M={m} rots={} reach=6 P={p_n}: {:.3} s", prots.len(), t0.elapsed().as_secs_f64());
        }

        // 3) Local search: 806 × 99 = 79,794 items, M~3177, reach=2
        {
            let engine = Engine::new(N, 9.45, 1.0, 11.0);
            let m = engine.band.k.len();
            let on_band: Vec<cc::Reference> = (0..8).map(|_| engine.reference(&model)).collect();
            let prepared: Vec<(Prepared, Vec<f32>)> = (0..p_n)
                .map(|_| (Prepared { re: vec![0.1; m], im: vec![-0.05; m], open: vec![true; m], norm: 1.0 }, vec![0.2; m]))
                .collect();
            let steps = local(7.5, 2);
            let items: Vec<(usize, Mat)> = (0..p_n).flat_map(|i| steps.iter().cycle().take(99).map(move |&r| (i, r))).collect();
            let fall_axis: Vec<f32> = (-2..=2).map(|d| (d as f32).powi(2) * 0.25).collect();
            let _ = gpu.local_search(&engine, &on_band, &prepared, &set_of, &items[..128], 2, &fall_axis, false).unwrap();
            let t0 = Instant::now();
            let _ = gpu.local_search(&engine, &on_band, &prepared, &set_of, &items, 2, &fall_axis, false).unwrap();
            eprintln!("G0 LOCAL M={m} items={} reach=2: {:.3} s", items.len(), t0.elapsed().as_secs_f64());
        }

        // 4) Exact rescore: 806 × 48 = 38,688 items × 21 views × ~210 coeffs
        {
            let projectors: Vec<Projector> = (0..8).map(|_| Projector::new(&masked, N, pad_for(N))).collect();
            let sub = Sub::new(&whole, 9.45, 1.0);
            let items: Vec<(usize, usize, Mat, [f64; 3], Prior)> = (0..p_n)
                .flat_map(|i| (0..48).map(move |_| (i, i % 8, IDENTITY, [0.1, -0.1, 0.2], Prior { centre: [0.0; 3], fall: 0.2 })))
                .collect();
            let _ = gpu.exact_rescore_batch(&projectors, &whole, &sub, &items[..128], false).unwrap();
            let t0 = Instant::now();
            let _ = gpu.exact_rescore_batch(&projectors, &whole, &sub, &items, false).unwrap();
            eprintln!("G0 EXACT items={} V={v_n} ks={}: {:.3} s", items.len(), sub.half.len(), t0.elapsed().as_secs_f64());
        }

        // 5) Sums (G2): 806 × 20 = 16,120 hyps × 21 views × 306 coeffs
        {
            let state: Vec<State> = (0..p_n)
                .map(|_| State {
                    at: [0.0; 3],
                    pick: [0.0; 3],
                    hyps: (0..20).map(|_| Hyp { r: IDENTITY, t: [0.1, -0.2, 0.3], llr: 0.0, w: 0.05 }).collect(),
                    scatter: 1.0,
                })
                .collect();
            let _ = gpu.sums(N, pad_for(N), 8, &whole, &state[..16], &set_of[..16], &[IDENTITY]).unwrap();
            let t0 = Instant::now();
            let _ = gpu.sums(N, pad_for(N), 8, &whole, &state, &set_of, &[IDENTITY]).unwrap();
            eprintln!("G0 SUMS hyps={} V={v_n} k={k}: {:.3} s", p_n * 20, t0.elapsed().as_secs_f64());
        }

        eprintln!("=== G0 PEAK ESTIMATED VRAM: {:.2} MiB ===", gpu.peak_estimated_bytes as f64 / (1024.0 * 1024.0));
    }

    #[test]
    fn multi_seed_vram_budget_does_not_double_count_reusable_pool() {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;
        // 16 GiB RTX 5080 with 3.24 GiB used by another process + 6.11 GiB idle in our own CubeCL pool.
        let total = 16_303 * mib;
        let free = 6_724 * mib;
        let reusable = 6_110 * mib;
        let b_with_pool = compute_vram_budget(total, free, reusable);
        // Should keep total <= 12 GiB -> ~8.61 GiB available (>= 3.80 GiB needed for 4-source box-64).
        assert!(b_with_pool >= 8 * gib && b_with_pool <= 10 * gib, "unexpected pooled budget: {b_with_pool}");
        // Without reusable pool (all 9.35 GiB genuinely held by another process), budget stays ~2.65 GiB < 3.80 GiB.
        let b_other_only = compute_vram_budget(total, free, 0);
        assert!(b_other_only < 3 * gib, "must still cap against genuine external VRAM pressure: {b_other_only}");
    }

    #[test]
    fn vram_wait_recovers_when_budget_frees_up() {
        let gib = 1024u64 * 1024 * 1024;
        let policy = VramWaitPolicy {
            max_waits: 5,
            interval: std::time::Duration::from_secs(10),
            max_gpu_bytes: MAX_GPU_BYTES,
        };
        // Simulate 4-source box-64 needing ~3.80 GiB while another job holds VRAM
        // (budget starts at 2.65 GiB, then frees up to 8.0 GiB on wait interval 2).
        let k64 = Half::new(64, 30.0).len();
        let budgets = [2_845_000_000u64, 2_845_000_000u64, 8 * gib];
        let mut idx = 0usize;
        let mut sleeps = 0usize;
        let mut msgs = Vec::<String>::new();
        let plan = plan_stack_residency_with(
            "local stage (box 64)",
            9974,
            21,
            k64,
            64,
            pad_for(64),
            &policy,
            || {
                let v = budgets[idx.min(budgets.len() - 1)];
                idx += 1;
                v
            },
            |_| {
                sleeps += 1;
                Ok(())
            },
            |m| msgs.push(m.to_string()),
        )
        .unwrap();
        match plan {
            StackPlan::FullResident { budget_bytes, waited_intervals, warning } => {
                assert_eq!(budget_bytes, 8 * gib);
                assert_eq!(waited_intervals, 2);
                assert_eq!(sleeps, 2);
                assert!(msgs.iter().any(|m| m.contains("waiting 10s for VRAM to free up (1/5)")), "msgs={msgs:?}");
                assert!(msgs.iter().any(|m| m.contains("GPU memory became available after 2 wait interval")), "msgs={msgs:?}");
                let w = warning.expect("waiting for VRAM must emit an English warning/note");
                assert!(w.contains("local stage (box 64)") && w.contains("waited 20s"), "w={w}");
            }
            other => panic!("expected FullResident after VRAM freed up, got {other:?}"),
        }
    }

    #[test]
    fn vram_shortage_uses_smaller_blocks_then_cpu_fallback_with_warnings() {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;
        let k64 = Half::new(64, 30.0).len();
        let policy = VramWaitPolicy {
            max_waits: 3,
            interval: std::time::Duration::from_secs(5),
            max_gpu_bytes: MAX_GPU_BYTES,
        };
        // Case 1: exact 10164 / 4-source shared-GPU shortage (needed ~3.8-6.2 GiB, budget stuck at 2.65 GiB).
        // Must wait 3 intervals, then switch to smaller GPU blocks with an English warning (no panic!).
        let mut sleeps = 0usize;
        let mut msgs = Vec::<String>::new();
        let plan_blk = plan_stack_residency_with(
            "local stage (box 64)",
            9974,
            21,
            k64,
            64,
            pad_for(64),
            &policy,
            || 2_845_000_000u64, // ~2.65 GiB
            |_| {
                sleeps += 1;
                Ok(())
            },
            |m| msgs.push(m.to_string()),
        )
        .unwrap();
        assert_eq!(sleeps, 3);
        assert_eq!(msgs.len(), 3);
        match plan_blk {
            StackPlan::ChunkedGpu { block_particles, waited_intervals, warning, .. } => {
                assert_eq!(waited_intervals, 3);
                assert!(block_particles >= 100 && block_particles < 9974, "unexpected block size: {block_particles}");
                assert!(warning.contains("smaller GPU blocks") && warning.contains("local stage (box 64)"), "warning={warning}");
            }
            other => panic!("expected ChunkedGpu when 2.65 GiB budget stays tight, got {other:?}"),
        }

        // Case 2: budget too small even for fixed refs/accumulators (128 MiB) -> last-resort CPU fallback with warning.
        let plan_cpu = plan_stack_residency_with(
            "local stage (box 64)",
            9974,
            21,
            k64,
            64,
            pad_for(64),
            &policy,
            || 128 * mib,
            |_| Ok(()),
            |_| {},
        )
        .unwrap();
        match plan_cpu {
            StackPlan::FallbackCpu { waited_intervals, warning, .. } => {
                assert_eq!(waited_intervals, 3);
                assert!(warning.contains("falling back to CPU tilt-image alignment"), "warning={warning}");
            }
            other => panic!("expected FallbackCpu under extreme 128 MiB budget, got {other:?}"),
        }

        // Case 3: huge dataset exceeding the 12 GiB hard cap -> zero pointless waits, directly enters smaller GPU blocks.
        let mut cap_sleeps = 0usize;
        let plan_cap = plan_stack_residency_with(
            "local stage (box 64)",
            40_000,
            21,
            k64,
            64,
            pad_for(64),
            &policy,
            || 8 * gib,
            |_| {
                cap_sleeps += 1;
                Ok(())
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(cap_sleeps, 0, "must not waste wait intervals when full residency exceeds 12 GiB hard cap");
        match plan_cap {
            StackPlan::ChunkedGpu { block_particles, waited_intervals, warning, .. } => {
                assert_eq!(waited_intervals, 0);
                assert!(block_particles >= 1000 && block_particles < 40_000, "unexpected block size: {block_particles}");
                assert!(warning.contains("exceed the 12.00 GiB safety cap") && warning.contains("smaller GPU blocks"), "warning={warning}");
            }
            other => panic!("expected ChunkedGpu above 12 GiB hard cap, got {other:?}"),
        }

        assert!(is_vram_shortage("STA GPU memory guard triggered: 6.21 GiB > budget 4.30 GiB (cap 12.00 GiB)"));
        assert!(is_vram_shortage("CUDA error: out of device memory"));
        assert!(!is_vram_shortage("corrupted tilt series header"));
    }

    #[test]
    fn chunked_gpu_stacks_matches_full_resident_parity() {
        let Some(mut gpu) = require_gpu_or_skip() else { return };
        let b = N;
        let n_particles = 12usize;
        let (whole, stacks, groups, source_of, set_of, skip, model) = make_synthetic(n_particles, 15);
        let k = whole.len();
        let ball = cc::ball(b, 11.0, 3.0);
        let masked: Vec<f32> = model.iter().zip(&ball).map(|(a, m)| a * m).collect();
        let projs: Vec<Projector> = (0..8).map(|_| Projector::new(&masked, b, pad_for(b))).collect();
        let sub = Sub::new(&whole, 9.5, 1.0);
        let mut rng = Rng(41);
        let rots: Vec<Mat> = (0..n_particles).map(|_| random_rotation(&mut rng)).collect();
        let state: Vec<State> = (0..n_particles)
            .map(|i| State {
                at: [0.0; 3],
                pick: [0.0; 3],
                hyps: vec![Hyp { r: rots[i], t: [0.1, -0.15, 0.05], llr: 0.0, w: 1.0 }],
                scatter: 1.0,
            })
            .collect();
        let items: Vec<(usize, usize, Mat, [f64; 3], Prior)> = (0..n_particles)
            .map(|i| (i, set_of[i], rots[i], [0.1, -0.1, 0.05], Prior { centre: [0.0; 3], fall: 0.25 }))
            .collect();
        let pv_items: Vec<(usize, usize, Mat, [f64; 3])> = (0..n_particles).map(|i| (i, set_of[i], rots[i], [0.1, -0.1, 0.05])).collect();

        // Full-resident baseline
        gpu.set_stack_block_size(None);
        gpu.upload_stacks(&stacks, &groups, &source_of, &skip, k).unwrap();
        let full_exact = gpu.exact_rescore_batch(&projs, &whole, &sub, &items, false).unwrap();
        let full_pv = gpu.per_view_batch(&projs, &whole, &sub, &pv_items).unwrap();
        let full_sums = gpu.sums(b, pad_for(b), 8, &whole, &state, &set_of, &[IDENTITY]).unwrap();

        // Chunked block size = 4 (3 blocks)
        let blk = 4usize;
        let mut blk_exact = vec![(0.0, [0.0; 3], 0.0, 0.0); items.len()];
        let mut blk_pv = vec![vec![]; pv_items.len()];
        let mut blk_sums: Vec<Accum> = (0..8).map(|_| Accum::new(b, pad_for(b))).collect();
        for p0 in (0..n_particles).step_by(blk) {
            let p1 = (p0 + blk).min(n_particles);
            gpu.upload_stacks(&stacks[p0..p1], &groups, &source_of[p0..p1], &skip[p0..p1], k).unwrap();
            let ex_local: Vec<_> = items[p0..p1].iter().map(|&(pi, si, r, t, pr)| (pi - p0, si, r, t, pr)).collect();
            let ex_res = gpu.exact_rescore_batch(&projs, &whole, &sub, &ex_local, false).unwrap();
            blk_exact[p0..p1].copy_from_slice(&ex_res);
            let pv_local: Vec<_> = pv_items[p0..p1].iter().map(|&(pi, si, r, t)| (pi - p0, si, r, t)).collect();
            let pv_res = gpu.per_view_batch(&projs, &whole, &sub, &pv_local).unwrap();
            for (o, v) in (p0..p1).zip(pv_res) {
                blk_pv[o] = v;
            }
            let part = gpu.sums(b, pad_for(b), 8, &whole, &state[p0..p1], &set_of[p0..p1], &[IDENTITY]).unwrap();
            for f in 0..8 {
                for (a, x) in blk_sums[f].re.iter_mut().zip(&part[f].re) { *a += *x; }
                for (a, x) in blk_sums[f].im.iter_mut().zip(&part[f].im) { *a += *x; }
                for (a, x) in blk_sums[f].den.iter_mut().zip(&part[f].den) { *a += *x; }
            }
            gpu.drop_stacks();
        }

        for i in 0..n_particles {
            assert!((full_exact[i].0 - blk_exact[i].0).abs() < 1e-4, "exact llr mismatch at {i}: {:?} vs {:?}", full_exact[i], blk_exact[i]);
            assert_eq!(full_pv[i].len(), blk_pv[i].len());
            for (a, c) in full_pv[i].iter().zip(&blk_pv[i]) {
                assert!((a.0 - c.0).abs() < 1e-4 && (a.1 - c.1).abs() < 1e-4);
            }
        }
        for f in 0..8 {
            let max_diff = full_sums[f].re.iter().zip(&blk_sums[f].re).map(|(a, c)| (a - c).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "sums fold {f} re max_diff={max_diff}");
        }
    }
}
