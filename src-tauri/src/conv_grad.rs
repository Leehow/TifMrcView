//! 3D convolutions for training on the GPU: for every layer, the fastest of
//! the ways the device has for its forward pass and its two gradients.
//!
//! Burn's CubeCL backend picks its convolution kernels by autotuning, which
//! the app's builds leave off (it tunes every operation of every task at
//! first use). Without it a convolution is the direct kernel (a thread per
//! output voxel) and its two gradients fall back to:
//!
//! * weights: "convolve the input by the output gradient" with the batch as
//!   channels, one direct convolution whose kernel is the whole feature map.
//!   The card runs one thread per weight (C_in·27·C_out/4: 1728 for a 16→16
//!   layer) and each walks every voxel of the batch in a serial loop (442 368
//!   steps at 48³, batch 4), so a few of its cores do all the work;
//! * input: a transposed convolution in NCDHW, one scalar thread per voxel
//!   and channel, with a division and a remainder for every tap.
//!
//! Here each of the three has several forms, across CUDA, Metal and Vulkan:
//!
//! * forward: `direct`, or Burn's implicit-GEMM kernel (`gemm`) where the
//!   device has matrix instructions;
//! * input gradient (stride 1): the convolution of the output gradient by
//!   the flipped kernel with its channel axes swapped, through the direct
//!   kernel (`flip`) or the GEMM one (`flip-gemm`), or Burn's GEMM gradient
//!   (`gemm`);
//! * weight gradient: `grouped` (the depth axis in the groups of a 2D direct
//!   convolution: D times the threads, 1/D the loop; best for few channels),
//!   `tiles` (a batched matrix product per depth slice of the output gradient
//!   with the input's columns built in one CubeCL kernel slab by slab within
//!   `TMV_CONV_TILE_MB`, 256 by default), `kernel` (this module's CubeCL
//!   weight-gradient kernel with no column matrix), or Burn's implicit-GEMM
//!   gradient (`gemm`, off unless `TMV_CONV_WGRAD_GEMM=1` because
//!   `cubek-convolution` 0.3.1 swaps row/col bounds checks under `Transpose`
//!   in `WeightLayout` and `OutLayout`).
//!
//! Which is fastest depends on the layer and on the card, so on a GPU the
//! first call for a shape times each form once on non-zero probe tensors
//! (never on step 0's zero gradients from a zero-initialised head), leaves
//! out any form that differs from the first beyond `TOLERANCE`, and keeps
//! the winner (`choices` lists them). Nothing is timed on the CPU of the
//! unit tests: there the first form of each list runs.
//!
//! Element-wise LeakyReLU, its backward pass, nearest-neighbour doubling and
//! its 2×2×2 sum backward pass are single vectorised CubeCL kernels using
//! `LinearView` / `LinearViewMut` and keeping Burn's channels-last memory
//! order from one convolution to the next without intermediate copies.
//! `TMV_CONV_KERNELS=0` falls back to Burn's tensor operations; `TMV_CONV_FUSE=0`
//! runs activation and doubling outside the convolution extension; and
//! `TMV_CONV_GRAD=burn` (or `set_stock`) gives Burn's own backward pass back.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use burn::backend::autodiff::checkpoint::base::Checkpointer;
use burn::backend::autodiff::checkpoint::strategy::CheckpointStrategy;
use burn::backend::autodiff::grads::Gradients;
use burn::backend::autodiff::ops::{Backward, Ops, OpsKind};
use burn::backend::tensor::FloatTensor;
use burn::backend::{backend_extension, Autodiff, AutodiffBackend, Backend, Cube, Dispatch, Flex, TensorMetadata};
use burn::module::{Module, ModuleVisitor, Param};
use burn::nn::conv::Conv3d;
use burn::nn::BatchNorm;
use burn::optim::{Adam, AdamConfig, AdamState, GradientsParams, LearningRate, ModuleOptimizer, Optimizer};
use burn::tensor::ops::ConvOptions;
use burn::tensor::{DType, Device, Distribution, FloatDType, Shape, Slice, Tensor};

/// 0: not read yet, 1: the gradients of this module, 2: Burn's.
static MODE: AtomicU8 = AtomicU8::new(0);

pub(crate) fn stock() -> bool {
    match MODE.load(Ordering::Relaxed) {
        0 => {
            let burn = std::env::var("TMV_CONV_GRAD").is_ok_and(|v| v.trim().eq_ignore_ascii_case("burn"));
            MODE.store(if burn { 2 } else { 1 }, Ordering::Relaxed);
            burn
        }
        m => m == 2,
    }
}

/// Burn's own gradients (`true`) or this module's, for benchmarks.
pub fn set_stock(on: bool) {
    MODE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// 0: not read yet, 1: custom CubeCL kernels enabled (default), 2: disabled.
static KERNELS: AtomicU8 = AtomicU8::new(0);

/// Whether this module's own CubeCL kernels run (default `true`; `TMV_CONV_KERNELS=0` turns them off).
pub fn kernels_enabled() -> bool {
    match KERNELS.load(Ordering::Relaxed) {
        0 => {
            let off = std::env::var("TMV_CONV_KERNELS").is_ok_and(|v| v.trim() == "0");
            KERNELS.store(if off { 2 } else { 1 }, Ordering::Relaxed);
            !off
        }
        v => v == 1,
    }
}

/// Turn this module's CubeCL kernels on or off, for tests and benchmarks.
pub fn set_kernels(on: bool) {
    KERNELS.store(if on { 1 } else { 2 }, Ordering::Relaxed);
}

/// 0: not read yet, 1: native cubek-fft 3D GPU RFFT enabled (default), 2: disabled (`TMV_FFT_CUBE=0`).
static FFT_CUBE: AtomicU8 = AtomicU8::new(0);

pub fn fft_cube_enabled() -> bool {
    match FFT_CUBE.load(Ordering::Relaxed) {
        0 => {
            let off = std::env::var("TMV_FFT_CUBE").is_ok_and(|v| v.trim() == "0");
            FFT_CUBE.store(if off { 2 } else { 1 }, Ordering::Relaxed);
            !off
        }
        v => v == 1,
    }
}

/// 0: not read yet, 1: Auto AMP (BF16 on `sm_80+` bf16-MMA GPUs, else F16 on f16-MMA GPUs; default),
/// 2: disabled (`TMV_CONV_AMP=0`), 3: forced F16 on any f16 Cube device (`force`),
/// 4: explicit BF16 (`bf16`), 5: explicit F16 (`f16` / `fp16`).
static AMP: AtomicU8 = AtomicU8::new(0);

fn amp_state() -> u8 {
    match AMP.load(Ordering::Relaxed) {
        0 => {
            let s = match std::env::var("TMV_CONV_AMP").ok().as_deref().map(str::trim) {
                Some("0") => 2,
                Some(v) if v.eq_ignore_ascii_case("force") => 3,
                Some(v) if v.eq_ignore_ascii_case("bf16") => 4,
                Some(v) if v.eq_ignore_ascii_case("f16") || v.eq_ignore_ascii_case("fp16") => 5,
                _ => 1,
            };
            AMP.store(s, Ordering::Relaxed);
            s
        }
        s => s,
    }
}

/// Whether mixed precision (`f16` or `bf16`) is enabled (`TMV_CONV_AMP=0` turns it off; default `true`).
pub fn amp_enabled() -> bool {
    amp_state() != 2
}

/// Turn `f16` mixed precision on or off, for tests and benchmarks.
pub fn set_amp(on: bool) {
    AMP.store(if on { 1 } else { 2 }, Ordering::Relaxed);
}

#[cfg(all(test, feature = "train-cpu"))]
fn set_amp_force(on: bool) {
    AMP.store(if on { 3 } else { 1 }, Ordering::Relaxed);
}

/// Whether `dev` exposes hardware `f16` matrix-multiply-accumulate instructions
/// (CUDA Tensor Cores, Metal `simdgroup_matrix<half>`, Vulkan `cooperativeMatrix`).
pub fn has_f16_mma(dev: &Device) -> bool {
    #[cfg(not(feature = "train-fusion"))]
    if let burn::backend::DispatchDevice::Cube(d) = dev.as_dispatch().clone().inner() {
        return cube::has_f16_mma_client(&d.client());
    }
    #[cfg(feature = "train-fusion")]
    let _ = dev;
    false
}

/// Whether `dev` exposes hardware `bf16` matrix-multiply-accumulate instructions (CUDA Ampere `sm_80+`).
pub fn has_bf16_mma(dev: &Device) -> bool {
    #[cfg(not(feature = "train-fusion"))]
    if let burn::backend::DispatchDevice::Cube(d) = dev.as_dispatch().clone().inner() {
        return cube::has_bf16_mma_client(&d.client());
    }
    #[cfg(feature = "train-fusion")]
    let _ = dev;
    false
}

fn supports_f16_storage(dev: &Device) -> bool {
    #[cfg(not(feature = "train-fusion"))]
    if let burn::backend::DispatchDevice::Cube(d) = dev.as_dispatch().clone().inner() {
        return cube::supports_f16_client(&d.client());
    }
    #[cfg(feature = "train-fusion")]
    let _ = dev;
    false
}

/// Whether `dev` is a CUDA GPU (Ampere+ CUDA defaults to native `BF16`, while Apple Metal and
/// Vulkan keep native `F16` where 10-bit `half` `simdgroup_matrix` is faster and higher precision).
fn is_cuda_dev(dev: &Device) -> bool {
    format!("{dev:?}").contains("Cuda")
}

/// Active mixed-precision element type on `dev`, or `None` when running pure `F32`.
pub fn amp_dtype_on(dev: &Device) -> Option<DType> {
    if plain() || !fused() || !kernels_enabled() {
        return None;
    }
    match amp_state() {
        1 if is_cuda_dev(dev) && has_bf16_mma(dev) => Some(DType::BF16),
        4 if has_bf16_mma(dev) => Some(DType::BF16),
        1 | 4 | 5 if has_f16_mma(dev) => Some(DType::F16),
        3 if supports_f16_storage(dev) => Some(DType::F16),
        _ => None,
    }
}

/// Whether mixed precision (`f16` or `bf16`) runs on `dev` right now.
pub fn amp_active_on(dev: &Device) -> bool {
    amp_dtype_on(dev).is_some()
}

/// Casts `x` (`F32`) to the active AMP dtype (`F16` or `BF16`) on its device
/// (differentiable: casts gradients back to `F32` in backward); no-op otherwise.
pub fn to_amp<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    if let Some(dt) = amp_dtype_on(&x.device()) {
        x.cast(dt)
    } else {
        x
    }
}

/// Casts `x` back to `F32` if it was lowered by `to_amp` (differentiable:
/// casts incoming `F32` gradients to `F16` in backward); no-op if already `F32`.
pub fn from_amp<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    if x.dtype() != DType::F32 {
        x.cast(DType::F32)
    } else {
        x
    }
}

/// The three computations of a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Forward = 0,
    XGrad = 1,
    WeightGrad = 2,
}

const OP_ENV: [&str; 3] = ["TMV_CONV_FWD", "TMV_CONV_XGRAD", "TMV_CONV_WGRAD"];

/// A form named for every layer (from the environment until `force`), and
/// the form that ran last, per computation.
static FORCED: Mutex<[Option<Option<String>>; 3]> = Mutex::new([None, None, None]);
static LAST: Mutex<[&'static str; 3]> = Mutex::new([""; 3]);

fn forced(op: Op) -> Option<String> {
    let mut all = FORCED.lock().unwrap();
    all[op as usize]
        .get_or_insert_with(|| {
            std::env::var(OP_ENV[op as usize])
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .filter(|v| !v.is_empty() && v != "auto")
        })
        .clone()
}

/// One form for every layer (`None`: the fastest again), for benchmarks.
pub fn force(op: Op, name: Option<&str>) {
    FORCED.lock().unwrap()[op as usize] = Some(name.map(str::to_owned));
}

/// The form that ran last: a forced one the device does not have is
/// replaced by the first of the list.
pub fn last(op: Op) -> &'static str {
    LAST.lock().unwrap()[op as usize]
}

/// 0: not read yet; else the bytes a slab of columns may take.
static TILE: AtomicUsize = AtomicUsize::new(0);

fn tile_bytes() -> usize {
    match TILE.load(Ordering::Relaxed) {
        0 => {
            let mb = std::env::var("TMV_CONV_TILE_MB")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&v| v > 0)
                .unwrap_or(256);
            TILE.store(mb << 20, Ordering::Relaxed);
            mb << 20
        }
        b => b,
    }
}

/// A shape's fastest form, the milliseconds of each form timed, and the
/// memory the weight gradient's form takes beside its inputs.
#[derive(Clone, Debug)]
pub struct Choice {
    pub name: &'static str,
    pub ms: Vec<(&'static str, f64)>,
    pub bytes: usize,
    /// Forms left out because their result differed from the first form's
    /// (`TOLERANCE`), and by how much.
    pub off: Vec<(&'static str, f64)>,
}

static CHOICES: Mutex<BTreeMap<String, Choice>> = Mutex::new(BTreeMap::new());

/// What was timed so far: "fwd|xgrad|wgrad N×Cin×D×H×W>Cout k s p device".
pub fn choices() -> Vec<(String, Choice)> {
    CHOICES.lock().unwrap().iter().map(|(k, c)| (k.clone(), c.clone())).collect()
}

/// Forget what was timed (benchmarks).
pub fn forget() {
    CHOICES.lock().unwrap().clear();
}

/// Implicit-GEMM routine variants exposed by `cubek-convolution`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmKind {
    /// Synchronous cyclic global loading + cooperative warp-matrix (`Cmma`).
    SyncCmma,
    /// Synchronous strided global loading + warp-level `mma.sync` (`Mma`).
    SyncMma,
    /// Asynchronous (`cp.async`) cyclic loading + `Cmma`.
    AsyncCmma,
    /// Asynchronous (`cp.async`) strided loading + `Mma`.
    AsyncMma,
}

const GEMM_FORMS: [(&str, GemmKind); 4] = [
    ("gemm", GemmKind::SyncCmma),
    ("gemm-mma", GemmKind::SyncMma),
    ("gemm-async", GemmKind::AsyncCmma),
    ("gemm-async-mma", GemmKind::AsyncMma),
];

const FLIP_GEMM_FORMS: [(&str, GemmKind); 4] = [
    ("flip-gemm", GemmKind::SyncCmma),
    ("flip-gemm-mma", GemmKind::SyncMma),
    ("flip-gemm-async", GemmKind::AsyncCmma),
    ("flip-gemm-async-mma", GemmKind::AsyncMma),
];

/// For output depth slice range `z0..z1` (`0 <= z0 < z1`), computes `(in_z0, in_z1, pad_z)`
/// on input depth `0..d` so a sub-convolution on `x[:, in_z0..in_z1, ...]` with begin-padding
/// `pad_z` produces the exact partial weight gradient of `grad[:, z0..z1, ...]`.
fn wgrad_depth_slab(
    z0: usize,
    z1: usize,
    d: usize,
    kd: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
) -> Option<(usize, usize, i32)> {
    let kd_ext = dilation * (kd - 1) + 1;
    let (in_z0, pad_z) = if z0 * stride >= pad {
        (z0 * stride - pad, 0i32)
    } else {
        (0usize, (pad - z0 * stride) as i32)
    };
    let raw_end = (z1 - 1) * stride + kd_ext;
    if in_z0 >= d || raw_end <= pad {
        return None;
    }
    let in_z1 = (raw_end - pad).min(d);
    (in_z1 > in_z0).then_some((in_z0, in_z1, pad_z))
}

/// What a backend has beside Burn's defaults.
pub trait Algo: Backend {
    /// Whether timing the forms on this device says anything.
    fn tunes() -> bool {
        false
    }
    /// `cubek`'s implicit-GEMM convolution for `kind`, where the device supports it.
    fn gemm_forward_kind(
        _x: FloatTensor<Self>,
        _weight: FloatTensor<Self>,
        _bias: Option<FloatTensor<Self>>,
        _options: ConvOptions<3>,
        _kind: GemmKind,
    ) -> Option<FloatTensor<Self>> {
        None
    }
    fn gemm_forward(x: FloatTensor<Self>, weight: FloatTensor<Self>, bias: Option<FloatTensor<Self>>, options: ConvOptions<3>) -> Option<FloatTensor<Self>> {
        Self::gemm_forward_kind(x, weight, bias, options, GemmKind::SyncCmma)
    }
    fn gemm_x_grad_kind(
        _grad: FloatTensor<Self>,
        _weight: FloatTensor<Self>,
        _x: Shape,
        _options: ConvOptions<3>,
        _kind: GemmKind,
    ) -> Option<FloatTensor<Self>> {
        None
    }
    fn gemm_x_grad(grad: FloatTensor<Self>, weight: FloatTensor<Self>, x: Shape, options: ConvOptions<3>) -> Option<FloatTensor<Self>> {
        Self::gemm_x_grad_kind(grad, weight, x, options, GemmKind::SyncCmma)
    }
    fn gemm_weight_grad_kind(
        _x: FloatTensor<Self>,
        _grad: FloatTensor<Self>,
        _weight: Shape,
        _options: ConvOptions<3>,
        _kind: GemmKind,
    ) -> Option<FloatTensor<Self>> {
        None
    }
    fn gemm_weight_grad(x: FloatTensor<Self>, grad: FloatTensor<Self>, weight: Shape, options: ConvOptions<3>) -> Option<FloatTensor<Self>> {
        Self::gemm_weight_grad_kind(x, grad, weight, options, GemmKind::SyncCmma)
    }
    /// Batched-matmul weight gradient with a single-kernel im2col per slab.
    fn tiles_weight_grad(_x: FloatTensor<Self>, _weight: Shape, _grad: FloatTensor<Self>, _stride: usize, _pad: usize, _budget: usize) -> Option<FloatTensor<Self>> {
        None
    }
    /// The weight gradient by this module's own kernel (`cube::tmv_wgrad_4`).
    fn kernel_weight_grad(_x: FloatTensor<Self>, _grad: FloatTensor<Self>, _weight: Shape, _stride: usize, _pad: usize) -> Option<FloatTensor<Self>> {
        None
    }
    /// Direct NDHWC Tensor-Core (`16×16×16` CMMA) parallel Split-K weight gradient.
    fn cmma_weight_grad(_x: FloatTensor<Self>, _grad: FloatTensor<Self>, _weight: Shape, _stride: usize, _pad: usize) -> Option<FloatTensor<Self>> {
        None
    }
    /// Exact non-overlapping `2×2×2` stride-2 pad-0 input gradient (`pool` layers):
    /// single Tensor-Core GEMM `[P, Co] @ [Co, 8*Ci]` + fused NDHWC depth-to-space scatter.
    fn patch2_x_grad(_grad: FloatTensor<Self>, _weight: FloatTensor<Self>, _x: Shape) -> Option<FloatTensor<Self>> {
        None
    }
    /// x where x ≥ 0, slope·x elsewhere.
    fn leaky(x: FloatTensor<Self>, slope: f32) -> FloatTensor<Self> {
        Self::leaky_relu(x, slope.into())
    }
    /// The gradient for `leaky`'s input from the one for its output `out`.
    fn leaky_grad(out: FloatTensor<Self>, grad: FloatTensor<Self>, slope: f32) -> FloatTensor<Self> {
        leaky_grad_plain::<Self>(out, grad, slope)
    }
    /// [B, C, D, H, W] → [B, C, 2D, 2H, 2W], each voxel repeated.
    fn double(x: FloatTensor<Self>) -> FloatTensor<Self> {
        double_plain::<Self>(x)
    }
    /// The gradient for `double`'s input: the sums of 2×2×2 voxels.
    fn halve(grad: FloatTensor<Self>) -> FloatTensor<Self> {
        halve_plain::<Self>(grad)
    }
    /// Sum of `grad` over `[N, D, H, W]` into `shape` (`[C_out, 1, 1, 1]`),
    /// respecting channels-last layout without a full-volume transpose copy.
    fn bias_grad(grad: FloatTensor<Self>, shape: Shape) -> FloatTensor<Self> {
        bias_grad_plain::<Self>(grad, shape)
    }
    /// Concatenate `[B, C1, D, H, W]` and `[B, C2, D, H, W]` along axis 1,
    /// preserving channels-last memory order when inputs are NDHWC.
    fn cat_channels(a: FloatTensor<Self>, b: FloatTensor<Self>) -> FloatTensor<Self> {
        Self::float_cat(vec![a, b], 1)
    }
    /// Backward of `cat_channels`: split `grad` `[B, C1 + C2, D, H, W]` into `(ga, gb)`.
    fn split_channels(grad: FloatTensor<Self>, c1: usize) -> (FloatTensor<Self>, FloatTensor<Self>) {
        split_channels_plain::<Self>(grad, c1)
    }
    /// Fused `leaky_relu(a + b, slope)` (`slope == 1.0`: plain `a + b`).
    fn add_leaky(a: FloatTensor<Self>, b: FloatTensor<Self>, slope: f32) -> FloatTensor<Self> {
        let y = Self::float_add(a, b);
        if slope == 1.0 { y } else { Self::leaky_relu(y, slope.into()) }
    }
    /// Folds a `3×3×3` weight `[C_out, C_in, 3, 3, 3]` into the exact 8-phase
    /// `2×2×2` polyphase weight `[8·C_out, C_in, 2, 2, 2]` for `conv3d(double(x), w)`.
    fn poly_fold_weight(weight: FloatTensor<Self>) -> FloatTensor<Self> {
        poly_fold_weight_plain::<Self>(weight)
    }
    /// Exact adjoint of [`Algo::poly_fold_weight`]: `[8·C_out, C_in, 2, 2, 2]` -> `[C_out, C_in, 3, 3, 3]`.
    fn poly_unfold_weight_grad(dw_hat: FloatTensor<Self>) -> FloatTensor<Self> {
        poly_unfold_weight_grad_plain::<Self>(dw_hat)
    }
    /// Unpacks polyphase conv output `[B, 8·C_out, D+1, H+1, W+1]` into
    /// `[B, C_out, 2D, 2H, 2W]` while adding `bias` and applying `leaky_relu(slope)`.
    fn poly_phase_to_space(u: FloatTensor<Self>, bias: FloatTensor<Self>, slope: f32) -> FloatTensor<Self> {
        poly_phase_to_space_plain::<Self>(u, bias, slope)
    }
    /// Exact adjoint of [`Algo::poly_phase_to_space`]: applies `leaky_grad` (when `out` is `Some`)
    /// and packs `[B, C_out, 2D, 2H, 2W]` into zero-padded `[B, 8·C_out, D+1, H+1, W+1]`.
    fn poly_space_to_phase_grad(out: Option<FloatTensor<Self>>, grad: FloatTensor<Self>, slope: f32) -> FloatTensor<Self> {
        poly_space_to_phase_grad_plain::<Self>(out, grad, slope)
    }
    /// Per-channel training statistics `(mean, inv_std, new_rm, new_rv)` in `f32`
    /// for a 5D activation `[N, C, D, H, W]`, preserving NDHWC without transposes.
    fn bn_train_stats(
        x: FloatTensor<Self>,
        old_rm: FloatTensor<Self>,
        old_rv: FloatTensor<Self>,
        eps: f32,
        momentum: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        bn_train_stats_plain::<Self>(x, old_rm, old_rv, eps, momentum)
    }
    /// Fused `leaky_relu((x - mean) * inv_std * gamma + beta, slope)` directly on `x`'s dtype.
    fn bn_fwd_act(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        mean: FloatTensor<Self>,
        inv_std: FloatTensor<Self>,
        slope: f32,
    ) -> FloatTensor<Self> {
        bn_fwd_act_plain::<Self>(x, gamma, beta, mean, inv_std, slope)
    }
    /// Fused backward of `bn_fwd_act`: returns `(dx, dgamma, dbeta)` with `dgamma`/`dbeta` in `f32`.
    #[allow(clippy::too_many_arguments)]
    fn bn_bwd_act(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        mean: FloatTensor<Self>,
        inv_std: FloatTensor<Self>,
        grad: FloatTensor<Self>,
        slope: f32,
        is_train: bool,
        need_x: bool,
    ) -> (Option<FloatTensor<Self>>, FloatTensor<Self>, FloatTensor<Self>) {
        bn_bwd_act_plain::<Self>(x, gamma, beta, mean, inv_std, grad, slope, is_train, need_x)
    }
    /// Native 3D real-to-complex GPU spectral filter `F^{-1}(mask_sym * F(x))` on `[B, D, H, W]` `f32`.
    fn rfft3_cut_cube(_x: FloatTensor<Self>, _mask: FloatTensor<Self>) -> FloatTensor<Self> {
        unreachable!("rfft3_cut_cube is only called when can_rfft3 is true on Cube")
    }
    /// Native 3D real-to-complex GPU spectral L2 energy `sum(w_sym * |F(e)|^2)` on `[B, D, H, W]` `f32`,
    /// optionally returning pre-scaled `(grad_re, grad_im)` half-spectra for exact analytic backward.
    fn rfft3_l2_fwd_cube(
        _e: FloatTensor<Self>,
        _w: FloatTensor<Self>,
        _need_grad: bool,
    ) -> (FloatTensor<Self>, Option<(FloatTensor<Self>, FloatTensor<Self>)>) {
        unreachable!("rfft3_l2_fwd_cube is only called when can_rfft3 is true on Cube")
    }
    /// Exact analytic backward of `rfft3_l2_fwd_cube`: `grad_out * 2*W * irfft3_dh(grad_re, grad_im)`.
    fn rfft3_l2_bwd_cube(
        _gre: FloatTensor<Self>,
        _gim: FloatTensor<Self>,
        _grad_out: FloatTensor<Self>,
        _w_len: usize,
    ) -> FloatTensor<Self> {
        unreachable!("rfft3_l2_bwd_cube is only called when can_rfft3 is true on Cube")
    }
}

/// 1 where the output is not negative (as Burn's `leaky_relu` has it at 0),
/// `slope` elsewhere, times `grad`.
fn leaky_grad_plain<B: Backend>(out: FloatTensor<B>, grad: FloatTensor<B>, slope: f32) -> FloatTensor<B> {
    let negative = B::relu(B::float_neg(B::float_sign(out)));
    B::float_mul(grad, B::float_add_scalar(B::float_mul_scalar(negative, (slope - 1.0).into()), 1f32.into()))
}

fn double_plain<B: Backend>(x: FloatTensor<B>) -> FloatTensor<B> {
    let [b, c, d, h, w] = x.shape().dims();
    let x = B::float_repeat_dim(B::float_reshape(x, Shape::new([b, c, d, h, w, 1])), 5, 2);
    let x = B::float_repeat_dim(B::float_reshape(x, Shape::new([b, c, d, h, 1, 2 * w])), 4, 2);
    let x = B::float_repeat_dim(B::float_reshape(x, Shape::new([b, c, d, 1, 2 * h, 2 * w])), 3, 2);
    B::float_reshape(x, Shape::new([b, c, 2 * d, 2 * h, 2 * w]))
}

fn halve_plain<B: Backend>(grad: FloatTensor<B>) -> FloatTensor<B> {
    let dtype = grad.dtype();
    let grad = if dtype != DType::F32 {
        B::float_cast(grad, FloatDType::F32)
    } else {
        grad
    };
    let [b, c, d, h, w] = grad.shape().dims();
    let (d, h, w) = (d / 2, h / 2, w / 2);
    let grad = B::float_reshape(grad, Shape::new([b, c, d, 2, h, 2, w, 2]));
    let grad = B::float_sum_dim(B::float_sum_dim(B::float_sum_dim(grad, 7), 5), 3);
    let out = B::float_reshape(grad, Shape::new([b, c, d, h, w]));
    if dtype != DType::F32 {
        B::float_cast(out, dtype.into())
    } else {
        out
    }
}

fn bias_grad_plain<B: Backend>(grad: FloatTensor<B>, shape: Shape) -> FloatTensor<B> {
    let grad = if grad.dtype() != DType::F32 {
        B::float_cast(grad, FloatDType::F32)
    } else {
        grad
    };
    let [n, co, d, h, w] = grad.shape().dims();
    let spatial = B::float_sum_dim(B::float_reshape(grad, Shape::new([n, co, d * h * w])), 2);
    B::float_reshape(B::float_sum_dim(spatial, 0), shape)
}

fn split_channels_plain<B: Backend>(grad: FloatTensor<B>, c1: usize) -> (FloatTensor<B>, FloatTensor<B>) {
    let [b, c, d, h, w] = grad.shape().dims();
    (
        B::float_slice(grad.clone(), &[all(b), Slice::from(0..c1), all(d), all(h), all(w)]),
        B::float_slice(grad, &[all(b), Slice::from(c1..c), all(d), all(h), all(w)]),
    )
}

fn poly_fold_weight_plain<B: Backend>(weight: FloatTensor<B>) -> FloatTensor<B> {
    let [co, ci, _, _, _] = weight.shape().dims();
    let c = co * ci;
    let w0 = B::float_slice(weight.clone(), &[all(co), all(ci), Slice::from(0..1), all(3), all(3)]);
    let w1 = B::float_slice(weight.clone(), &[all(co), all(ci), Slice::from(1..2), all(3), all(3)]);
    let w2 = B::float_slice(weight, &[all(co), all(ci), Slice::from(2..3), all(3), all(3)]);
    let z4 = B::float_cat(vec![w0.clone(), B::float_add(w1.clone(), w2.clone()), B::float_add(w0, w1), w2], 2);

    let y0 = B::float_slice(z4.clone(), &[all(co), all(ci), all(4), Slice::from(0..1), all(3)]);
    let y1 = B::float_slice(z4.clone(), &[all(co), all(ci), all(4), Slice::from(1..2), all(3)]);
    let y2 = B::float_slice(z4, &[all(co), all(ci), all(4), Slice::from(2..3), all(3)]);
    let zy4 = B::float_cat(vec![y0.clone(), B::float_add(y1.clone(), y2.clone()), B::float_add(y0, y1), y2], 3);

    let x0 = B::float_slice(zy4.clone(), &[all(co), all(ci), all(4), all(4), Slice::from(0..1)]);
    let x1 = B::float_slice(zy4.clone(), &[all(co), all(ci), all(4), all(4), Slice::from(1..2)]);
    let x2 = B::float_slice(zy4, &[all(co), all(ci), all(4), all(4), Slice::from(2..3)]);
    let zyx4 = B::float_cat(vec![x0.clone(), B::float_add(x1.clone(), x2.clone()), B::float_add(x0, x1), x2], 4);

    let s1 = B::float_permute(B::float_reshape(zyx4, Shape::new([c, 2, 2, 16])), &[1, 0, 2, 3]);
    let s2 = B::float_permute(B::float_reshape(s1, Shape::new([2, c, 2, 2, 2, 4])), &[0, 3, 1, 2, 4, 5]);
    let s3 = B::float_permute(B::float_reshape(s2, Shape::new([4, c, 4, 2, 2])), &[0, 3, 1, 2, 4]);
    B::float_reshape(s3, Shape::new([8 * co, ci, 2, 2, 2]))
}

fn poly_unfold_weight_grad_plain<B: Backend>(dw_hat: FloatTensor<B>) -> FloatTensor<B> {
    let [co8, ci, _, _, _] = dw_hat.shape().dims();
    let co = co8 / 8;
    let c = co * ci;
    let s3 = B::float_permute(B::float_reshape(dw_hat, Shape::new([4, 2, c, 4, 2])), &[0, 2, 3, 1, 4]);
    let s2 = B::float_permute(B::float_reshape(s3, Shape::new([2, 2, c, 2, 2, 4])), &[0, 2, 3, 1, 4, 5]);
    let s1 = B::float_permute(B::float_reshape(s2, Shape::new([2, c, 2, 16])), &[1, 0, 2, 3]);
    let zyx4 = B::float_reshape(s1, Shape::new([co, ci, 4, 4, 4]));

    let x0 = B::float_slice(zyx4.clone(), &[all(co), all(ci), all(4), all(4), Slice::from(0..1)]);
    let x1 = B::float_slice(zyx4.clone(), &[all(co), all(ci), all(4), all(4), Slice::from(1..2)]);
    let x2 = B::float_slice(zyx4.clone(), &[all(co), all(ci), all(4), all(4), Slice::from(2..3)]);
    let x3 = B::float_slice(zyx4, &[all(co), all(ci), all(4), all(4), Slice::from(3..4)]);
    let zy4 = B::float_cat(vec![B::float_add(x0, x2.clone()), B::float_add(x1.clone(), x2), B::float_add(x1, x3)], 4);

    let y0 = B::float_slice(zy4.clone(), &[all(co), all(ci), all(4), Slice::from(0..1), all(3)]);
    let y1 = B::float_slice(zy4.clone(), &[all(co), all(ci), all(4), Slice::from(1..2), all(3)]);
    let y2 = B::float_slice(zy4.clone(), &[all(co), all(ci), all(4), Slice::from(2..3), all(3)]);
    let y3 = B::float_slice(zy4, &[all(co), all(ci), all(4), Slice::from(3..4), all(3)]);
    let z4 = B::float_cat(vec![B::float_add(y0, y2.clone()), B::float_add(y1.clone(), y2), B::float_add(y1, y3)], 3);

    let z0 = B::float_slice(z4.clone(), &[all(co), all(ci), Slice::from(0..1), all(3), all(3)]);
    let z1 = B::float_slice(z4.clone(), &[all(co), all(ci), Slice::from(1..2), all(3), all(3)]);
    let z2 = B::float_slice(z4.clone(), &[all(co), all(ci), Slice::from(2..3), all(3), all(3)]);
    let z3 = B::float_slice(z4, &[all(co), all(ci), Slice::from(3..4), all(3), all(3)]);
    B::float_cat(vec![B::float_add(z0, z2.clone()), B::float_add(z1.clone(), z2), B::float_add(z1, z3)], 2)
}

fn poly_phase_to_space_plain<B: Backend>(u: FloatTensor<B>, bias: FloatTensor<B>, slope: f32) -> FloatTensor<B> {
    let [b, co8, dp1, hp1, wp1] = u.shape().dims();
    let (co, d, h, w) = (co8 / 8, dp1 - 1, hp1 - 1, wp1 - 1);
    let dtype = u.dtype();
    let bias = if bias.dtype() != dtype { B::float_cast(bias, dtype.into()) } else { bias };
    let slice_p = |pz: usize, py: usize, px: usize| {
        let p = (pz * 2 + py) * 2 + px;
        B::float_slice(
            u.clone(),
            &[
                all(b),
                Slice::from(p * co..(p + 1) * co),
                Slice::from(pz..pz + d),
                Slice::from(py..py + h),
                Slice::from(px..px + w),
            ],
        )
    };
    let join_x = |pz: usize, py: usize| {
        let a = B::float_reshape(slice_p(pz, py, 0), Shape::new([b, co, d, h, w, 1]));
        let c = B::float_reshape(slice_p(pz, py, 1), Shape::new([b, co, d, h, w, 1]));
        B::float_reshape(B::float_cat(vec![a, c], 5), Shape::new([b, co, d, h, 2 * w]))
    };
    let join_xy = |pz: usize| {
        let a = B::float_reshape(join_x(pz, 0), Shape::new([b, co, d, h, 1, 2 * w]));
        let c = B::float_reshape(join_x(pz, 1), Shape::new([b, co, d, h, 1, 2 * w]));
        B::float_reshape(B::float_cat(vec![a, c], 4), Shape::new([b, co, d, 2 * h, 2 * w]))
    };
    let z0 = B::float_reshape(join_xy(0), Shape::new([b, co, d, 1, 2 * h, 2 * w]));
    let z1 = B::float_reshape(join_xy(1), Shape::new([b, co, d, 1, 2 * h, 2 * w]));
    let y = B::float_reshape(B::float_cat(vec![z0, z1], 3), Shape::new([b, co, 2 * d, 2 * h, 2 * w]));
    let y = B::float_add(y, B::float_reshape(bias, Shape::new([1, co, 1, 1, 1])));
    if slope == 1.0 {
        y
    } else {
        B::leaky_relu(y, slope.into())
    }
}

fn poly_space_to_phase_grad_plain<B: Backend>(out: Option<FloatTensor<B>>, grad: FloatTensor<B>, slope: f32) -> FloatTensor<B> {
    let [b, co, d2, h2, w2] = grad.shape().dims();
    let (d, h, w) = (d2 / 2, h2 / 2, w2 / 2);
    let (device, dtype) = (grad.device(), grad.dtype());
    let g = match out {
        Some(o) => leaky_grad_plain::<B>(o, grad, slope),
        None => grad,
    };
    let mut gu = B::float_zeros(Shape::new([b, 8 * co, d + 1, h + 1, w + 1]), &device, dtype.into());
    for pz in 0..2 {
        for py in 0..2 {
            for px in 0..2 {
                let p = (pz * 2 + py) * 2 + px;
                let sub = B::float_slice(
                    g.clone(),
                    &[
                        all(b),
                        all(co),
                        Slice::new(pz as isize, Some(d2 as isize), 2),
                        Slice::new(py as isize, Some(h2 as isize), 2),
                        Slice::new(px as isize, Some(w2 as isize), 2),
                    ],
                );
                gu = B::float_slice_assign(
                    gu,
                    &[
                        all(b),
                        Slice::from(p * co..(p + 1) * co),
                        Slice::from(pz..pz + d),
                        Slice::from(py..py + h),
                        Slice::from(px..px + w),
                    ],
                    sub,
                );
            }
        }
    }
    gu
}

fn bn_train_stats_plain<B: Backend>(
    x: FloatTensor<B>,
    old_rm: FloatTensor<B>,
    old_rv: FloatTensor<B>,
    eps: f32,
    momentum: f32,
) -> (FloatTensor<B>, FloatTensor<B>, FloatTensor<B>, FloatTensor<B>) {
    let [n, c, d, h, w] = x.shape().dims();
    let m = n * d * h * w;
    let to_f32 = |t: FloatTensor<B>| if t.dtype() != DType::F32 { B::float_cast(t, FloatDType::F32) } else { t };
    let x = to_f32(x);
    let old_rm = to_f32(old_rm);
    let old_rv = to_f32(old_rv);
    let flat = Shape::new([c, m]);
    let x_flat = B::float_reshape(B::float_swap_dims(x.clone(), 0, 1), flat.clone());
    let mean = B::float_reshape(B::float_mean_dim(x_flat, 1), Shape::new([c]));
    let centered = B::float_sub(x, B::float_reshape(mean.clone(), Shape::new([1, c, 1, 1, 1])));
    let var_flat = B::float_reshape(B::float_swap_dims(B::float_mul(centered.clone(), centered), 0, 1), flat);
    let var = B::float_reshape(B::float_mean_dim(var_flat, 1), Shape::new([c]));
    let inv_std = B::float_recip(B::float_sqrt(B::float_add_scalar(var.clone(), eps.into())));
    let keep = 1.0f32 - momentum;
    let new_rm = B::float_add(B::float_mul_scalar(old_rm, keep.into()), B::float_mul_scalar(mean.clone(), momentum.into()));
    let new_rv = B::float_add(B::float_mul_scalar(old_rv, keep.into()), B::float_mul_scalar(var, momentum.into()));
    (mean, inv_std, new_rm, new_rv)
}

fn bn_fwd_act_plain<B: Backend>(
    x: FloatTensor<B>,
    gamma: FloatTensor<B>,
    beta: FloatTensor<B>,
    mean: FloatTensor<B>,
    inv_std: FloatTensor<B>,
    slope: f32,
) -> FloatTensor<B> {
    let dtype = x.dtype();
    let [_, c, _, _, _] = x.shape().dims();
    let to_f32 = |t: FloatTensor<B>| if t.dtype() != DType::F32 { B::float_cast(t, FloatDType::F32) } else { t };
    let x = to_f32(x);
    let pc = Shape::new([1, c, 1, 1, 1]);
    let mean = B::float_reshape(to_f32(mean), pc.clone());
    let inv_std = B::float_reshape(to_f32(inv_std), pc.clone());
    let gamma = B::float_reshape(to_f32(gamma), pc.clone());
    let beta = B::float_reshape(to_f32(beta), pc);
    let z = B::float_add(B::float_mul(B::float_mul(B::float_sub(x, mean), inv_std), gamma), beta);
    let y = if slope == 1.0 { z } else { B::leaky_relu(z, slope.into()) };
    if dtype != DType::F32 { B::float_cast(y, dtype.into()) } else { y }
}

#[allow(clippy::too_many_arguments)]
fn bn_bwd_act_plain<B: Backend>(
    x: FloatTensor<B>,
    gamma: FloatTensor<B>,
    beta: FloatTensor<B>,
    mean: FloatTensor<B>,
    inv_std: FloatTensor<B>,
    grad: FloatTensor<B>,
    slope: f32,
    is_train: bool,
    need_x: bool,
) -> (Option<FloatTensor<B>>, FloatTensor<B>, FloatTensor<B>) {
    let dtype = x.dtype();
    let [n, c, d, h, w] = x.shape().dims();
    let m = n * d * h * w;
    let to_f32 = |t: FloatTensor<B>| if t.dtype() != DType::F32 { B::float_cast(t, FloatDType::F32) } else { t };
    let x = to_f32(x);
    let grad = to_f32(grad);
    let pc = Shape::new([1, c, 1, 1, 1]);
    let mean_pc = B::float_reshape(to_f32(mean), pc.clone());
    let inv_pc = B::float_reshape(to_f32(inv_std), pc.clone());
    let gamma_pc = B::float_reshape(to_f32(gamma), pc.clone());
    let beta_pc = B::float_reshape(to_f32(beta), pc.clone());
    let xh = B::float_mul(B::float_sub(x, mean_pc), inv_pc.clone());
    let dz = if slope == 1.0 {
        grad
    } else {
        let z = B::float_add(B::float_mul(xh.clone(), gamma_pc.clone()), beta_pc);
        leaky_grad_plain::<B>(z, grad, slope)
    };
    let flat = Shape::new([c, m]);
    let dz_flat = B::float_reshape(B::float_swap_dims(dz.clone(), 0, 1), flat.clone());
    let dxh_flat = B::float_reshape(B::float_swap_dims(B::float_mul(dz.clone(), xh.clone()), 0, 1), flat);
    let dbeta = B::float_reshape(B::float_sum_dim(dz_flat, 1), Shape::new([c]));
    let dgamma = B::float_reshape(B::float_sum_dim(dxh_flat, 1), Shape::new([c]));
    let dx = need_x.then(|| {
        let scale = B::float_mul(gamma_pc, inv_pc);
        let core = if is_train && m > 0 {
            let inv_m = 1.0f32 / (m as f32);
            let mean_db = B::float_mul_scalar(B::float_reshape(dbeta.clone(), pc.clone()), inv_m.into());
            let mean_dg = B::float_mul_scalar(B::float_reshape(dgamma.clone(), pc), inv_m.into());
            B::float_sub(B::float_sub(dz, mean_db), B::float_mul(xh, mean_dg))
        } else {
            dz
        };
        let dx = B::float_mul(scale, core);
        if dtype != DType::F32 { B::float_cast(dx, dtype.into()) } else { dx }
    });
    (dx, dgamma, dbeta)
}

impl Algo for Flex {}

#[cfg(feature = "train-fusion")]
use cubek as _;
#[cfg(feature = "train-fusion")]
impl Algo for Cube {}

#[cfg(not(feature = "train-fusion"))]
mod cube {
    use super::*;
    use burn::backend::ops::{ActivationOps, FloatTensorOps};
    use burn::tensor::DType;
    use burn_cubecl::cubecl;
    use burn_cubecl::cubecl::client::Client;
    use burn_cubecl::cubecl::ir::{AddressType, ElemType, FloatKind, VectorSize};
    use burn_cubecl::cubecl::prelude::*;
    use burn_cubecl::cubecl::std::tensor::layout::linear::{LinearView, LinearViewMut};
    use burn_cubecl::cubecl::zspace::metadata::Metadata;
    use burn_cubecl::cubecl::{calculate_cube_count_elemwise, tensor_vector_size_parallel};
    use burn_cubecl::kernel::matmul::{matmul, MatmulStrategy};
    use burn_cubecl::kernel::{into_contiguous, slice as cube_slice, untile};
    use burn_cubecl::ops::numeric::{empty_device_contiguous_dtype, empty_device_dtype};
    use burn_cubecl::tensor::CubeTensor;
    use cubek::convolution::{
        AcceleratedTileKind, ConvAlgorithm, ConvolutionArgs, ConvolutionInputs, Strategy,
        backward_weight::args::{ConcreteArgs as WgradConcreteArgs, ConcreteInputsFactory, ConcreteOutputFactory},
        components::{ConvSetupError, ConvolutionOperation, ConvolutionProblem, Dimensionality, global::args::RuntimeArgs},
        routines::{
            Routine as ConvRoutine,
            simple::{SimpleAsyncCyclicConv, SimpleAsyncStridedConv, SimpleSyncCyclicConv, SimpleSyncStridedConv},
        },
    };
    use cubek::fft::{CfftBindings, FftMode, cfft_launch_any_size, irfft_launch, rfft_launch};
    use cubek::matmul::{
        definition::{AccumulatorOperand, AvailableVectorSizes, MatmulElems, MatmulGlobalElems},
        multi_level::{
            BatchMatmulRoutine,
            args::{InputArg, OutputArg},
            components::tile::TileMatmulKind,
            definition::BatchMatmulBlueprint,
            routines::TilingArgs,
        },
        routine::BlueprintStrategy,
    };
    use cubek::std::{InputBinding, MatrixLayout};

    pub(super) fn supports_f16_client(client: &cubecl::client::Client) -> bool {
        client.properties().supports_type(ElemType::Float(FloatKind::F16))
    }

    pub(super) fn has_f16_mma_client(client: &cubecl::client::Client) -> bool {
        let f16_el = ElemType::Float(FloatKind::F16);
        let props = client.properties();
        if !props.supports_type(f16_el) {
            return false;
        }
        let mm = &props.features.matmul;
        mm.cmma.iter().any(|c| c.a_type == f16_el && c.b_type == f16_el)
            || mm.mma.iter().any(|c| c.a_type == f16_el && c.b_type == f16_el)
            || mm.cube_mma.iter().any(|c| c.a_type == f16_el && c.b_type == f16_el)
    }

    pub(super) fn has_bf16_mma_client(client: &cubecl::client::Client) -> bool {
        let bf16_el = ElemType::Float(FloatKind::BF16);
        let props = client.properties();
        if !props.supports_type(bf16_el) {
            return false;
        }
        let mm = &props.features.matmul;
        mm.cmma.iter().any(|c| c.a_type == bf16_el && c.b_type == bf16_el)
            || mm.mma.iter().any(|c| c.a_type == bf16_el && c.b_type == bf16_el)
            || mm.cube_mma.iter().any(|c| c.a_type == bf16_el && c.b_type == bf16_el)
    }

    fn has_cmma_16x16x16(t: &CubeTensor) -> bool {
        let Some(el) = dtype_elem(t.dtype) else { return false };
        if !matches!(t.dtype, DType::F16 | DType::BF16) {
            return false;
        }
        let f32_el = ElemType::Float(FloatKind::F32);
        t.client.properties().features.matmul.cmma.iter().any(|c| {
            c.a_type == el && c.b_type == el && c.cd_type == f32_el && c.m == 16 && c.n == 16 && c.k == 16
        })
    }

    fn supported_dtype(dtype: DType) -> bool {
        matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
    }

    fn elem_type(dtype: DType) -> ElemType {
        match dtype {
            DType::F16 => ElemType::Float(FloatKind::F16),
            DType::BF16 => ElemType::Float(FloatKind::BF16),
            _ => ElemType::Float(FloatKind::F32),
        }
    }

    fn dtype_elem(dtype: DType) -> Option<ElemType> {
        match dtype {
            DType::F32 => Some(ElemType::Float(FloatKind::F32)),
            DType::F16 => Some(ElemType::Float(FloatKind::F16)),
            DType::BF16 => Some(ElemType::Float(FloatKind::BF16)),
            _ => None,
        }
    }

    fn gemm_spec(kind: GemmKind) -> (ConvAlgorithm, AcceleratedTileKind) {
        match kind {
            GemmKind::SyncCmma => (ConvAlgorithm::SimpleSyncCyclic, AcceleratedTileKind::Cmma),
            GemmKind::SyncMma => (ConvAlgorithm::SimpleSyncStrided, AcceleratedTileKind::Mma),
            GemmKind::AsyncCmma => (ConvAlgorithm::SimpleAsyncCyclic, AcceleratedTileKind::Cmma),
            GemmKind::AsyncMma => (ConvAlgorithm::SimpleAsyncStrided, AcceleratedTileKind::Mma),
        }
    }

    /// CUDA answers a convolution it has no matrix kernel for with an error
    /// (and the caller takes another form). On wgpu (Metal, Vulkan) only
    /// what the device lists is tried; async forms require `copy_async`.
    fn has_gemm(t: &CubeTensor, kind: GemmKind) -> bool {
        let Some(elem) = dtype_elem(t.dtype) else { return false };
        let (_, tile_kind) = gemm_spec(kind);
        let props = t.client.properties();
        if matches!(kind, GemmKind::AsyncCmma | GemmKind::AsyncMma) && !props.features.copy_async {
            return false;
        }
        if !t.client.name().starts_with("wgpu") {
            return true;
        }
        let f32_ty = ElemType::Float(FloatKind::F32);
        let list = match tile_kind {
            AcceleratedTileKind::Cmma => &props.features.matmul.cmma,
            AcceleratedTileKind::Mma => &props.features.matmul.mma,
        };
        list.iter()
            .any(|c| c.a_type == elem && c.b_type == elem && (c.cd_type == elem || c.cd_type == f32_ty))
    }

    /// Tensor-Core implicit-GEMM `wgrad` is enabled by default (`TMV_CONV_WGRAD_GEMM=0` turns it off).
    fn wgrad_gemm_enabled() -> bool {
        static ON: AtomicU8 = AtomicU8::new(0);
        match ON.load(Ordering::Relaxed) {
            0 => {
                let off = std::env::var("TMV_CONV_WGRAD_GEMM").is_ok_and(|v| v.trim() == "0");
                ON.store(if off { 2 } else { 1 }, Ordering::Relaxed);
                !off
            }
            v => v == 1,
        }
    }

    fn wgrad_split_k(dtype: DType) -> usize {
        static OVERRIDE: AtomicUsize = AtomicUsize::new(0);
        let custom = match OVERRIDE.load(Ordering::Relaxed) {
            0 => {
                let v = std::env::var("TMV_CONV_WGRAD_SPLIT_K")
                    .ok()
                    .and_then(|s| s.trim().parse::<usize>().ok())
                    .filter(|&v| v > 0)
                    .unwrap_or(usize::MAX);
                OVERRIDE.store(v, Ordering::Relaxed);
                v
            }
            v => v,
        };
        if custom != usize::MAX {
            custom
        } else if dtype == DType::F32 {
            65_536
        } else {
            // Keep f16 MMA RTZ accumulation drift `< 5e-4` even on 96³–256³ cubes
            // while avoiding depth-slicing on 48³/64³ (`64³ == 262_144`).
            262_144
        }
    }

    fn addr_type(tensors: &[&CubeTensor]) -> AddressType {
        tensors.iter().map(|t| t.required_address_type()).max().unwrap_or_default()
    }

    fn vec_size(t: &CubeTensor) -> VectorSize {
        let rank = t.meta.num_dims();
        if rank == 0 {
            return 1;
        }
        tensor_vector_size_parallel(
            t.client.io_optimized_vector_sizes(t.dtype.size()),
            t.meta.shape(),
            t.meta.strides(),
            rank - 1,
        )
    }

    /// Unpitched contiguous tensor for kernels that index flat offsets directly.
    fn fresh_contiguous(like: &CubeTensor, shape: Shape, dtype: DType) -> CubeTensor {
        empty_device_contiguous_dtype(like.client.clone(), like.device.clone(), shape, dtype)
    }

    /// Whether a 5D `[N, C, D, H, W]` tensor is physically channels-last in memory.
    fn is_ndhwc(t: &CubeTensor) -> bool {
        t.meta.num_dims() == 5 && t.meta.shape()[1] > 1 && t.meta.strides()[1] == 1
    }

    /// `[N, C, D, H, W]` -> `[N, D, H, W, C]` without copying when `t` is already
    /// physically NDHWC (`strides[1] == 1`) or `C == 1` with unit inner stride.
    pub(super) fn to_nhwc(t: CubeTensor) -> CubeTensor {
        let mut t = untile(t);
        if t.meta.num_dims() == 5 {
            let [n, c, d, h, w] = t.meta.shape().dims();
            let s = t.meta.strides();
            if c == 1 && s[4] == 1 {
                let (s0, s2, s3) = (s[0], s[2], s[3]);
                *t.meta = Metadata::new([n, d, h, w, 1], [s0, s2, s3, 1, 1]);
                return t;
            }
        }
        Cube::float_permute(t, &[0, 2, 3, 4, 1])
    }

    /// `[N, D, H, W, C]` -> `[N, C, D, H, W]`, preserving standard contiguous NCHW
    /// when `C == 1` and unpitched, or logical NDHWC (`strides[1] == 1`) when `C > 1`.
    pub(super) fn from_nhwc(t: CubeTensor) -> CubeTensor {
        let mut t = untile(t);
        if t.meta.num_dims() == 5 {
            let [n, d, h, w, c] = t.meta.shape().dims();
            let s = t.meta.strides();
            if c == 1 && s[3] == 1 && s[4] == 1 {
                let (s0, s1, s2) = (s[0], s[1], s[2]);
                *t.meta = Metadata::new([n, 1, d, h, w], [s0, d.max(1) * s1, s1, s2, 1]);
                return t;
            }
        }
        Cube::float_permute(t, &[0, 4, 1, 2, 3])
    }

    /// Launches a `cubek` implicit-GEMM backward-weight routine with all three
    /// `cubek-convolution 0.3.1` setup bugs fixed:
    /// 1. `n` is padded to `taps * padded_channels` BEFORE `expand_blueprint`.
    /// 2. `lhs_strides` (`out_grad`) and `rhs_strides` (`input`) match the actual
    ///    `LHS = out_grad` (`ColMajor`) and `RHS = input` (`RowMajor`) operands.
    /// 3. `check_{m,n,k}_bounds` are forced `true` on the expanded `BatchMatmulBlueprint`
    ///    before `prepare` (while keeping `expand_info.dtypes`, because
    ///    `SimpleAlgorithm::expand_blueprint` skips `adjust_dtypes` on `BlueprintStrategy::Forced`).
    #[allow(clippy::too_many_arguments, clippy::result_large_err)]
    fn launch_wgrad_routine<Rt>(
        client: &Client,
        mut input: InputBinding,
        mut out_grad: InputBinding,
        weight_grad: TensorBinding,
        stride: [usize; 3],
        padding: [i32; 3],
        dilation: [usize; 3],
        tile_kind: TileMatmulKind,
        dtypes: MatmulElems,
    ) -> Result<(), ConvSetupError>
    where
        Rt: ConvRoutine<Blueprint = BatchMatmulBlueprint>,
        Rt::Args: WgradConcreteArgs<Rt::MatmulRoutine>,
        Rt::Strategy: TilingArgs,
    {
        let rank = input.data().shape.len();
        let dim_c = rank - 1;
        let n = input.shape()[0];
        let c = input.shape()[dim_c];
        let out_c = out_grad.shape()[dim_c];
        let in_shape: Vec<usize> = input.shape()[1..dim_c].to_vec();
        let kernel_shape: Vec<usize> = weight_grad.shape[1..dim_c].to_vec();
        let out_shape: Vec<usize> = out_grad.shape()[1..dim_c].to_vec();

        let op = ConvolutionOperation::BackwardWeight;
        let input_data = Rt::correct_layout(client, input.clone().into_data(), dtypes.lhs_global, op)?;
        let out_grad_data = Rt::correct_layout(client, out_grad.clone().into_data(), dtypes.rhs_global, op)?;
        *input.data_mut() = input_data;
        *out_grad.data_mut() = out_grad_data;

        let address_type = input
            .required_address_type()
            .max(out_grad.required_address_type())
            .max(weight_grad.required_address_type(dtypes.acc_global.size()));

        let io_width = client.properties().io_width() as usize;
        let channel_align = (io_width / dtypes.lhs_global.size_bits()).max(1);
        let padded_channels = c.next_multiple_of(channel_align);
        let taps: usize = kernel_shape.iter().product();

        let problem = ConvolutionProblem {
            m: out_c,
            n: taps * padded_channels,
            k: n * out_shape.iter().product::<usize>(),
            lhs_strides: out_grad.data().strides.clone(),
            rhs_strides: input.data().strides.clone(),
            lhs_layout: MatrixLayout::ColMajor,
            rhs_layout: MatrixLayout::RowMajor,
            kernel_size: kernel_shape.iter().map(|&it| it as u32).collect(),
            stride: stride.iter().map(|&it| it as u32).collect(),
            padding: padding.to_vec(),
            dilation: dilation.iter().map(|&it| it as u32).collect(),
            batches: n,
            in_shape: in_shape.as_slice().into(),
            out_shape: out_shape.as_slice().into(),
            channels: c,
            out_channels: out_c,
            padded_channels,
            operation: op,
            dimensionality: Dimensionality::Dim3,
            global_dtypes: dtypes.as_global_elems(),
            address_type,
        };

        let vector_sizes = AvailableVectorSizes::from_type_sizes(
            client,
            input.data_elem_size(),
            out_grad.data_elem_size(),
            dtypes.acc_global.size(),
        )
        .filter_lhs_with_tensor(&out_grad.data().strides, &out_grad.data().shape, MatrixLayout::RowMajor)
        .filter_rhs_with_tensor(&input.data().strides, &input.data().shape, MatrixLayout::RowMajor)
        .filter_out_with_tensor(&weight_grad.strides, &weight_grad.shape);

        let vector_sizes = Rt::filter_vector_sizes(vector_sizes).pick_max()?;

        let matmul_problem = problem.as_matmul_problem(AccumulatorOperand::Absent);
        let device_settings = <Rt::MatmulRoutine as BatchMatmulRoutine<RuntimeArgs>>::device_settings(client, vector_sizes);
        let mut strategy_args = Rt::Strategy::default();
        strategy_args.set_tile_matmul(tile_kind);
        let blueprint_strategy = BlueprintStrategy::Inferred(strategy_args);

        let mut expand_info = <Rt::MatmulRoutine as BatchMatmulRoutine<RuntimeArgs>>::expand_blueprint(
            &matmul_problem,
            &device_settings,
            &blueprint_strategy,
        )?;
        expand_info.blueprint.check_m_bounds = true;
        expand_info.blueprint.check_n_bounds = true;
        expand_info.blueprint.check_k_bounds = true;

        let launch_info = <Rt::MatmulRoutine as BatchMatmulRoutine<RuntimeArgs>>::prepare(
            &matmul_problem,
            &device_settings,
            expand_info,
        )?;

        let (inputs, runtime_args) = <InputArg<Rt::Args> as ConcreteInputsFactory<Rt::MatmulRoutine>>::create(
            input,
            out_grad,
            &launch_info.blueprint,
            &problem,
            &dtypes,
        );
        let output = <OutputArg<Rt::Args> as ConcreteOutputFactory<Rt::MatmulRoutine>>::create(
            weight_grad,
            &launch_info.blueprint,
            &problem,
        );

        cubek::matmul::multi_level::launch_kernel::<Rt::Args, Rt::MatmulRoutine>(
            client,
            inputs,
            output,
            runtime_args,
            launch_info,
        )
        .map_err(ConvSetupError::Matmul)
    }

    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_leaky<F: Float, N: Size>(
        x: LinearView<'_, Vector<F, N>>,
        mut out: LinearViewMut<'_, Vector<F, N>>,
        slope: f32,
        #[define(F)] _dtype: ElemType,
    ) {
        if !out.is_in_bounds(ABSOLUTE_POS) {
            terminate!();
        }
        let v = x.read(ABSOLUTE_POS);
        let zero = Vector::new(F::from_int(0));
        let scaled = Vector::<F, N>::cast_from(Vector::<f32, N>::cast_from(v) * Vector::new(slope));
        out.write(ABSOLUTE_POS, select_many(v.less_than(&zero), scaled, v));
    }

    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_leaky_grad<F: Float, N: Size>(
        y: LinearView<'_, Vector<F, N>>,
        grad: LinearView<'_, Vector<F, N>>,
        mut out: LinearViewMut<'_, Vector<F, N>>,
        slope: f32,
        #[define(F)] _dtype: ElemType,
    ) {
        if !out.is_in_bounds(ABSOLUTE_POS) {
            terminate!();
        }
        let yv = y.read(ABSOLUTE_POS);
        let gv = grad.read(ABSOLUTE_POS);
        let zero = Vector::new(F::from_int(0));
        let scaled = Vector::<F, N>::cast_from(Vector::<f32, N>::cast_from(gv) * Vector::new(slope));
        out.write(ABSOLUTE_POS, select_many(yv.less_than(&zero), scaled, gv));
    }

    /// `x` is contiguous `[Outer, d, h, w, iv·N]`, `out` `[Outer, 2d, 2h, 2w, iv·N]`.
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_double<F: Float, N: Size>(
        x: LinearView<'_, Vector<F, N>>,
        mut out: LinearViewMut<'_, Vector<F, N>>,
        d: usize,
        h: usize,
        w: usize,
        iv: usize,
        #[define(F)] _dtype: ElemType,
    ) {
        let i = ABSOLUTE_POS;
        if !out.is_in_bounds(i) {
            terminate!();
        }
        let ch = i % iv;
        let t = i / iv;
        let h2 = 2 * h;
        let w2 = 2 * w;
        let px = t % w2;
        let py = (t / w2) % h2;
        let pz = (t / (w2 * h2)) % (2 * d);
        let b = t / (w2 * h2 * 2 * d);
        let src = (((b * d + pz / 2) * h + py / 2) * w + px / 2) * iv + ch;
        out.write(i, x.read(src));
    }

    /// `grad` is contiguous `[Outer, 2d, 2h, 2w, iv·N]`, `out` `[Outer, d, h, w, iv·N]`.
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_halve<F: Float, N: Size>(
        grad: LinearView<'_, Vector<F, N>>,
        mut out: LinearViewMut<'_, Vector<F, N>>,
        d: usize,
        h: usize,
        w: usize,
        iv: usize,
        #[define(F)] _dtype: ElemType,
    ) {
        let i = ABSOLUTE_POS;
        if !out.is_in_bounds(i) {
            terminate!();
        }
        let ch = i % iv;
        let t = i / iv;
        let h2 = 2 * h;
        let w2 = 2 * w;
        let px = t % w;
        let py = (t / w) % h;
        let pz = (t / (w * h)) % d;
        let b = t / (w * h * d);
        let mut sum = Vector::new(0.0f32);
        #[unroll]
        for a in 0..2usize {
            #[unroll]
            for r in 0..2usize {
                let row = (((b * 2 * d + 2 * pz + a) * h2 + 2 * py + r) * w2 + 2 * px) * iv + ch;
                sum += Vector::<f32, N>::cast_from(grad.read(row)) + Vector::<f32, N>::cast_from(grad.read(row + iv));
            }
        }
        out.write(i, Vector::<F, N>::cast_from(sum));
    }

    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_bgrad_part<F: Float, N: Size>(
        grad: LinearView<'_, Vector<F, N>>,
        mut part: LinearViewMut<'_, Vector<f32, N>>,
        total_vecs: usize,
        units: usize,
        steps: usize,
        #[define(F)] _dtype: ElemType,
    ) {
        let i = ABSOLUTE_POS;
        if !part.is_in_bounds(i) {
            terminate!();
        }
        let mut acc = Vector::new(0.0f32);
        for s in 0..steps {
            let idx = s * units + i;
            if idx < total_vecs {
                acc += Vector::<f32, N>::cast_from(grad.read(idx));
            }
        }
        part.write(i, acc);
    }

    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_cat2<F: Float, N: Size>(
        a: LinearView<'_, Vector<F, N>>,
        b: LinearView<'_, Vector<F, N>>,
        mut out: LinearViewMut<'_, Vector<F, N>>,
        ia: usize,
        io: usize,
        #[define(F)] _dtype: ElemType,
    ) {
        let i = ABSOLUTE_POS;
        if !out.is_in_bounds(i) {
            terminate!();
        }
        let c = i % io;
        let vox = i / io;
        let val = if c < ia {
            a.read(vox * ia + c)
        } else {
            b.read(vox * (io - ia) + (c - ia))
        };
        out.write(i, val);
    }

    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_split2<F: Float, N: Size>(
        grad: LinearView<'_, Vector<F, N>>,
        mut ga: LinearViewMut<'_, Vector<F, N>>,
        mut gb: LinearViewMut<'_, Vector<F, N>>,
        units: usize,
        ia: usize,
        io: usize,
        #[define(F)] _dtype: ElemType,
    ) {
        let i = ABSOLUTE_POS;
        if i >= units {
            terminate!();
        }
        let c = i % io;
        let vox = i / io;
        let val = grad.read(i);
        if c < ia {
            ga.write(vox * ia + c, val);
        } else {
            gb.write(vox * (io - ia) + (c - ia), val);
        }
    }

    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_add_leaky<F: Float, N: Size>(
        a: LinearView<'_, Vector<F, N>>,
        b: LinearView<'_, Vector<F, N>>,
        mut out: LinearViewMut<'_, Vector<F, N>>,
        slope: f32,
        #[define(F)] _dtype: ElemType,
    ) {
        if !out.is_in_bounds(ABSOLUTE_POS) {
            terminate!();
        }
        let v = a.read(ABSOLUTE_POS) + b.read(ABSOLUTE_POS);
        let zero = Vector::new(F::from_int(0));
        let res = if slope == 1.0f32 {
            v
        } else {
            let scaled = Vector::<F, N>::cast_from(Vector::<f32, N>::cast_from(v) * Vector::new(slope));
            select_many(v.less_than(&zero), scaled, v)
        };
        out.write(ABSOLUTE_POS, res);
    }

    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_poly_w_fold(
        w: LinearView<'_, f32>,
        mut out: LinearViewMut<'_, f32>,
        co: usize,
        ci: usize,
    ) {
        let i = ABSOLUTE_POS;
        if !out.is_in_bounds(i) {
            terminate!();
        }
        let dx = i % 2usize;
        let dy = (i / 2usize) % 2usize;
        let dz = (i / 4usize) % 2usize;
        let t = i / 8usize;
        let c_in = t % ci;
        let pc = t / ci;
        let c_out = pc % co;
        let p = pc / co;
        let px = p % 2usize;
        let py = (p / 2usize) % 2usize;
        let pz = p / 4usize;

        let lo_z = dz * (1usize + pz);
        let hi_z = 1usize + pz + dz * (2usize - pz);
        let lo_y = dy * (1usize + py);
        let hi_y = 1usize + py + dy * (2usize - py);
        let lo_x = dx * (1usize + px);
        let hi_x = 1usize + px + dx * (2usize - px);
        let w_base = (c_out * ci + c_in) * 27usize;
        let mut sum = 0.0f32;
        for uz in lo_z..hi_z {
            for uy in lo_y..hi_y {
                for ux in lo_x..hi_x {
                    sum += w.read(w_base + (uz * 3usize + uy) * 3usize + ux);
                }
            }
        }
        out.write(i, sum);
    }

    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_poly_dw_fold(
        dw_hat: LinearView<'_, f32>,
        mut out: LinearViewMut<'_, f32>,
        co: usize,
        ci: usize,
    ) {
        let i = ABSOLUTE_POS;
        if !out.is_in_bounds(i) {
            terminate!();
        }
        let ux = i % 3usize;
        let uy = (i / 3usize) % 3usize;
        let uz = (i / 9usize) % 3usize;
        let t = i / 27usize;
        let c_in = t % ci;
        let c_out = t / ci;
        let mut sum = 0.0f32;
        #[unroll]
        for p in 0..8usize {
            let px = p % 2usize;
            let py = (p / 2usize) % 2usize;
            let pz = p / 4usize;
            let dz = if pz == 0usize {
                if uz == 0usize { 0usize } else { 1usize }
            } else if uz == 2usize {
                1usize
            } else {
                0usize
            };
            let dy = if py == 0usize {
                if uy == 0usize { 0usize } else { 1usize }
            } else if uy == 2usize {
                1usize
            } else {
                0usize
            };
            let dx = if px == 0usize {
                if ux == 0usize { 0usize } else { 1usize }
            } else if ux == 2usize {
                1usize
            } else {
                0usize
            };
            let tap = (dz * 2usize + dy) * 2usize + dx;
            let src = ((p * co + c_out) * ci + c_in) * 8usize + tap;
            sum += dw_hat.read(src);
        }
        out.write(i, sum);
    }

    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_phase_to_space<F: Float, N: Size>(
        u: LinearView<'_, Vector<F, N>>,
        bias: LinearView<'_, Vector<F, N>>,
        mut out: LinearViewMut<'_, Vector<F, N>>,
        d: usize,
        h: usize,
        w: usize,
        iv: usize,
        slope: f32,
        #[define(F)] _dtype: ElemType,
    ) {
        let i = ABSOLUTE_POS;
        if !out.is_in_bounds(i) {
            terminate!();
        }
        let ch = i % iv;
        let t = i / iv;
        let d2 = 2usize * d;
        let h2 = 2usize * h;
        let w2 = 2usize * w;
        let tx = t % w2;
        let ty = (t / w2) % h2;
        let tz = (t / (w2 * h2)) % d2;
        let b = t / (w2 * h2 * d2);

        let px = tx % 2usize;
        let py = ty % 2usize;
        let pz = tz % 2usize;
        let ux = tx / 2usize + px;
        let uy = ty / 2usize + py;
        let uz = tz / 2usize + pz;
        let p = (pz * 2usize + py) * 2usize + px;

        let dp1 = d + 1usize;
        let hp1 = h + 1usize;
        let wp1 = w + 1usize;
        let src = ((((b * dp1 + uz) * hp1 + uy) * wp1 + ux) * 8usize + p) * iv + ch;
        let val = u.read(src) + bias.read(ch);
        let zero = Vector::new(F::from_int(0));
        let res = if slope == 1.0f32 {
            val
        } else {
            let scaled = Vector::<F, N>::cast_from(Vector::<f32, N>::cast_from(val) * Vector::new(slope));
            select_many(val.less_than(&zero), scaled, val)
        };
        out.write(i, res);
    }

    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_space_to_phase_grad<F: Float, N: Size>(
        out: LinearView<'_, Vector<F, N>>,
        grad: LinearView<'_, Vector<F, N>>,
        mut gu: LinearViewMut<'_, Vector<F, N>>,
        d: usize,
        h: usize,
        w: usize,
        iv: usize,
        has_act: u32,
        slope: f32,
        #[define(F)] _dtype: ElemType,
    ) {
        let i = ABSOLUTE_POS;
        if !gu.is_in_bounds(i) {
            terminate!();
        }
        let ch = i % iv;
        let t0 = i / iv;
        let p = t0 % 8usize;
        let t1 = t0 / 8usize;
        let dp1 = d + 1usize;
        let hp1 = h + 1usize;
        let wp1 = w + 1usize;
        let ux = t1 % wp1;
        let uy = (t1 / wp1) % hp1;
        let uz = (t1 / (wp1 * hp1)) % dp1;
        let b = t1 / (wp1 * hp1 * dp1);

        let px = p % 2usize;
        let py = (p / 2usize) % 2usize;
        let pz = p / 4usize;

        let mut val = Vector::new(F::from_int(0));
        if uz >= pz && uz < d + pz && uy >= py && uy < h + py && ux >= px && ux < w + px {
            let tz = 2usize * uz - pz;
            let ty = 2usize * uy - py;
            let tx = 2usize * ux - px;
            let d2 = 2usize * d;
            let h2 = 2usize * h;
            let w2 = 2usize * w;
            let src = (((b * d2 + tz) * h2 + ty) * w2 + tx) * iv + ch;
            let gv = grad.read(src);
            if has_act != 0u32 {
                let yv = out.read(src);
                let zero = Vector::new(F::from_int(0));
                let scaled = Vector::<F, N>::cast_from(Vector::<f32, N>::cast_from(gv) * Vector::new(slope));
                val = select_many(yv.less_than(&zero), scaled, gv);
            } else {
                val = gv;
            }
        }
        gu.write(i, val);
    }

    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_grad_bad<F: Float, N: Size>(
        g: LinearView<'_, Vector<F, N>>,
        mut out: LinearViewMut<'_, f32>,
        total_vecs: usize,
        units: usize,
        steps: usize,
        base_idx: usize,
        #[define(F)] _dtype: ElemType,
    ) {
        let i = ABSOLUTE_POS;
        if i >= units {
            terminate!();
        }
        let mut bad = Vector::new(0u32);
        for s in 0..steps {
            let idx = s * units + i;
            if idx < total_vecs {
                let v = g.read(idx);
                bad |= Vector::<u32, N>::cast_from(Vector::is_nan(v));
                bad |= Vector::<u32, N>::cast_from(Vector::is_inf(v));
            }
        }
        let mut any = 0u32;
        #[unroll]
        for k in 0..N::value() {
            any |= bad.extract(k);
        }
        out.write(base_idx + i, f32::cast_from(any));
    }

    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_adam<N: Size>(
        g: LinearView<'_, Vector<f32, N>>,
        mut p: LinearViewMut<'_, Vector<f32, N>>,
        mut m1: LinearViewMut<'_, Vector<f32, N>>,
        mut m2: LinearViewMut<'_, Vector<f32, N>>,
        units: usize,
        first: u32,
        inv_scale: f32,
        decay_mul: f32,
        beta1: f32,
        beta2: f32,
        lr: f32,
        combined_factor: f32,
        eps_scaled: f32,
    ) {
        let i = ABSOLUTE_POS;
        if i >= units {
            terminate!();
        }
        let gv = g.read(i) * Vector::new(inv_scale);
        let b1 = Vector::new(beta1);
        let b1c = Vector::new(1.0f32 - beta1);
        let b2 = Vector::new(beta2);
        let b2c = Vector::new(1.0f32 - beta2);
        let m1_new = if first != 0u32 {
            gv * b1c
        } else {
            m1.read(i) * b1 + gv * b1c
        };
        let m2_new = if first != 0u32 {
            gv * gv * b2c
        } else {
            m2.read(i) * b2 + gv * gv * b2c
        };
        let step_dir = (m1_new * Vector::new(combined_factor)) / (Vector::sqrt(m2_new) + Vector::new(eps_scaled));
        let p_new = p.read(i) * Vector::new(decay_mul) - step_dir * Vector::new(lr);
        m1.write(i, m1_new);
        m2.write(i, m2_new);
        p.write(i, p_new);
    }

    /// Builds one slab of `tiles` columns `[m_planes, oh·ow, taps·ci]` directly from
    /// contiguous NDHWC `x` `[n, d, h, w, ci]`, ordered by `p = p0 + mp = b·od + oz`.
    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_im2col_slab<F: Float, N: Size>(
        x: LinearView<'_, Vector<F, N>>,
        mut cols: LinearViewMut<'_, Vector<F, N>>,
        od: usize,
        d: usize,
        h: usize,
        w: usize,
        p0: usize,
        oh: usize,
        ow: usize,
        kd: usize,
        kh: usize,
        kw: usize,
        stride: usize,
        pad: usize,
        iv: usize,
        #[define(F)] _dtype: ElemType,
    ) {
        let i = ABSOLUTE_POS;
        if !cols.is_in_bounds(i) {
            terminate!();
        }
        let ch = i % iv;
        let t0 = i / iv;
        let taps = kd * kh * kw;
        let tap = t0 % taps;
        let t1 = t0 / taps;
        let spatial = oh * ow;
        let yx = t1 % spatial;
        let mp = t1 / spatial;

        let ox = yx % ow;
        let oy = yx / ow;
        let p = p0 + mp;
        let oz = p % od;
        let b = p / od;

        let kx = tap % kw;
        let ky = (tap / kw) % kh;
        let kz = tap / (kw * kh);

        let zz = oz * stride + kz;
        let yy = oy * stride + ky;
        let xx = ox * stride + kx;

        let mut val = Vector::new(F::from_int(0));
        if zz >= pad && zz < pad + d && yy >= pad && yy < pad + h && xx >= pad && xx < pad + w {
            let src = (((b * d + (zz - pad)) * h + (yy - pad)) * w + (xx - pad)) * iv + ch;
            val = x.read(src);
        }
        cols.write(i, val);
    }

    /// Weight gradient of one depth slice of the output of one batch item, for
    /// one tap, one input channel and one output channel.
    /// `x` is contiguous `[N, D, H, W, C_in]`, `grad` `[N, D', H', W', C_out]`,
    /// `out` `[N·D', taps, C_in, C_out]` (`f32`).
    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_wgrad_1<F: Float>(
        x: LinearView<'_, F>,
        grad: LinearView<'_, F>,
        mut out: LinearViewMut<'_, f32>,
        d: usize,
        h: usize,
        w: usize,
        ci: usize,
        od: usize,
        oh: usize,
        ow: usize,
        co: usize,
        kd: usize,
        kh: usize,
        kw: usize,
        stride: usize,
        pad: usize,
        #[define(F)] _dtype: ElemType,
    ) {
        let i = ABSOLUTE_POS;
        if !out.is_in_bounds(i) {
            terminate!();
        }
        let taps = kd * kh * kw;
        let o = i % co;
        let c = (i / co) % ci;
        let tap = (i / (co * ci)) % taps;
        let p = i / (co * ci * taps);
        let kx = tap % kw;
        let ky = (tap / kw) % kh;
        let kz = tap / (kw * kh);
        let z = p % od;
        let b = p / od;
        let mut sum = 0.0f32;
        let zz = z * stride + kz;
        if zz >= pad && zz < pad + d {
            let oy_start = if pad > ky { (pad - ky + stride - 1) / stride } else { 0usize };
            let oy_end = if pad + h > ky {
                let lim = (pad + h - 1 - ky) / stride + 1;
                if lim < oh { lim } else { oh }
            } else {
                0usize
            };
            let ox_start = if pad > kx { (pad - kx + stride - 1) / stride } else { 0usize };
            let ox_end = if pad + w > kx {
                let lim = (pad + w - 1 - kx) / stride + 1;
                if lim < ow { lim } else { ow }
            } else {
                0usize
            };
            for oy in oy_start..oy_end {
                let yy = oy * stride + ky - pad;
                let grow = ((b * od + z) * oh + oy) * ow;
                let xrow = ((b * d + (zz - pad)) * h + yy) * w;
                for ox in ox_start..ox_end {
                    let xx = ox * stride + kx - pad;
                    sum += f32::cast_from(grad.read((grow + ox) * co + o)) * f32::cast_from(x.read((xrow + xx) * ci + c));
                }
            }
        }
        out.write(i, sum);
    }

    /// Exact non-overlapping `2×2×2` depth-to-space scatter for `pool` (`k=2, s=2, p=0`) `x_grad`:
    /// unpacks `t` `[B·od·oh·ow, 8·Ci]` (contiguous) into `out` `[B, 2·od, 2·oh, 2·ow, Ci]`.
    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_patch2_to_space<F: Float, N: Size>(
        t: LinearView<'_, Vector<F, N>>,
        mut out: LinearViewMut<'_, Vector<F, N>>,
        d: usize,
        h: usize,
        w: usize,
        iv: usize,
        #[define(F)] _dtype: ElemType,
    ) {
        let i = ABSOLUTE_POS;
        if !out.is_in_bounds(i) {
            terminate!();
        }
        let ch = i % iv;
        let vox = i / iv;
        let x = vox % w;
        let y = (vox / w) % h;
        let z = (vox / (w * h)) % d;
        let b = vox / (w * h * d);
        let od = d / 2usize;
        let oh = h / 2usize;
        let ow = w / 2usize;
        let phase = (z % 2usize) * 4usize + (y % 2usize) * 2usize + (x % 2usize);
        let row = ((b * od + z / 2usize) * oh + y / 2usize) * ow + x / 2usize;
        out.write(i, t.read((row * 8usize + phase) * iv + ch));
    }

    /// Vectorized `4×4` channel-tile weight gradient (`Vector<F, 4>` loads & `Vector<f32, 4>` stores):
    /// 2 vectorized loads for 16 products, accumulated in `f32`, with branch-free inner bounds.
    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_wgrad_4<F: Float, N: Size>(
        x: LinearView<'_, Vector<F, N>>,
        grad: LinearView<'_, Vector<F, N>>,
        mut out: LinearViewMut<'_, Vector<f32, N>>,
        units: usize,
        d: usize,
        h: usize,
        w: usize,
        ci: usize,
        od: usize,
        oh: usize,
        ow: usize,
        co: usize,
        kd: usize,
        kh: usize,
        kw: usize,
        stride: usize,
        pad: usize,
        #[define(F)] _dtype: ElemType,
    ) {
        let i = ABSOLUTE_POS;
        if i >= units {
            terminate!();
        }
        let cq = ci / 4usize;
        let oq = co / 4usize;
        let taps = kd * kh * kw;
        let oq_i = i % oq;
        let cq_i = (i / oq) % cq;
        let c = cq_i * 4usize;
        let tap = (i / (oq * cq)) % taps;
        let p = i / (oq * cq * taps);
        let kx = tap % kw;
        let ky = (tap / kw) % kh;
        let kz = tap / (kw * kh);
        let z = p % od;
        let b = p / od;
        let mut a0 = Vector::<f32, N>::new(0.0f32);
        let mut a1 = Vector::<f32, N>::new(0.0f32);
        let mut a2 = Vector::<f32, N>::new(0.0f32);
        let mut a3 = Vector::<f32, N>::new(0.0f32);
        let zz = z * stride + kz;
        if zz >= pad && zz < pad + d {
            let oy_start = if pad > ky { (pad - ky + stride - 1) / stride } else { 0usize };
            let oy_end = if pad + h > ky {
                let lim = (pad + h - 1 - ky) / stride + 1;
                if lim < oh { lim } else { oh }
            } else {
                0usize
            };
            let ox_start = if pad > kx { (pad - kx + stride - 1) / stride } else { 0usize };
            let ox_end = if pad + w > kx {
                let lim = (pad + w - 1 - kx) / stride + 1;
                if lim < ow { lim } else { ow }
            } else {
                0usize
            };
            for oy in oy_start..oy_end {
                let yy = oy * stride + ky - pad;
                let grow = ((b * od + z) * oh + oy) * ow;
                let xrow = ((b * d + (zz - pad)) * h + yy) * w;
                for ox in ox_start..ox_end {
                    let xx = ox * stride + kx - pad;
                    let gv = Vector::<f32, N>::cast_from(grad.read((grow + ox) * oq + oq_i));
                    let xv = Vector::<f32, N>::cast_from(x.read((xrow + xx) * cq + cq_i));
                    a0 += gv * Vector::new(xv.extract(0usize));
                    a1 += gv * Vector::new(xv.extract(1usize));
                    a2 += gv * Vector::new(xv.extract(2usize));
                    a3 += gv * Vector::new(xv.extract(3usize));
                }
            }
        }
        let at = ((p * taps + tap) * ci + c) * oq + oq_i;
        out.write(at, a0);
        out.write(at + oq, a1);
        out.write(at + 2usize * oq, a2);
        out.write(at + 3usize * oq, a3);
    }

    /// Direct NDHWC Tensor-Core (`16×16×16` CMMA) parallel Split-K 3D weight gradient.
    /// Each 32-lane warp CTA owns one `(split, tap, co_tile, ci_tile)` `16×16` FP32 accumulator,
    /// streaming `Vector<F, 4>` tiles from `grad` (`ColMajor` A) and `x` (`RowMajor` B) through
    /// 1 KB of shared memory and writing `[n_splits, taps, co, ci]` partials in `f32`.
    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_wgrad_cmma<F: Float, N: Size>(
        x: LinearView<'_, Vector<F, N>>,
        grad: LinearView<'_, Vector<F, N>>,
        mut out: LinearViewMut<'_, f32>,
        total_work: usize,
        total_planes: usize,
        planes_per_split: usize,
        d: usize,
        h: usize,
        w: usize,
        ci: usize,
        od: usize,
        oh: usize,
        ow: usize,
        co: usize,
        kd: usize,
        kh: usize,
        kw: usize,
        stride: usize,
        pad: usize,
        #[define(F)] _dtype: ElemType,
    ) {
        let work_idx = CUBE_POS;
        if work_idx >= total_work {
            terminate!();
        }
        let lane = UNIT_POS as usize;
        let ci_tiles = ci / 16usize;
        let co_tiles = co / 16usize;
        let taps = kd * kh * kw;
        let ci_t = work_idx % ci_tiles;
        let co_t = (work_idx / ci_tiles) % co_tiles;
        let tap = (work_idx / (ci_tiles * co_tiles)) % taps;
        let split = work_idx / (ci_tiles * co_tiles * taps);

        let kx = tap % kw;
        let ky = (tap / kw) % kh;
        let kz = tap / (kw * kh);
        let cq = ci / 4usize;
        let oq = co / 4usize;

        let acc = cmma::Matrix::<f32>::from_value(
            cmma::MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            cmma::MatrixLayout::Undefined,
            0.0f32,
        );
        let mut mat_a = unsafe {
            cmma::Matrix::<F>::uninitialized(
                cmma::MatrixIdent::A,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::ColMajor,
            )
        };
        let mut mat_b = unsafe {
            cmma::Matrix::<F>::uninitialized(
                cmma::MatrixIdent::B,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::RowMajor,
            )
        };

        let mut smem_g = Shared::<[F]>::new_slice(256usize);
        let mut smem_x = Shared::<[F]>::new_slice(256usize);
        let mut smem_out = Shared::<[f32]>::new_slice(256usize);

        let p_start = split * planes_per_split;
        let p_end_raw = p_start + planes_per_split;
        let p_end = if p_end_raw < total_planes { p_end_raw } else { total_planes };

        let oy_start = if pad > ky { (pad - ky + stride - 1) / stride } else { 0usize };
        let oy_end = if pad + h > ky {
            let lim = (pad + h - 1 - ky) / stride + 1;
            if lim < oh { lim } else { oh }
        } else {
            0usize
        };
        let ox_start = if pad > kx { (pad - kx + stride - 1) / stride } else { 0usize };
        let ox_end = if pad + w > kx {
            let lim = (pad + w - 1 - kx) / stride + 1;
            if lim < ow { lim } else { ow }
        } else {
            0usize
        };

        let k_row = lane / 2usize;
        let half = lane % 2usize;
        let s_base = k_row * 16usize + half * 8usize;
        let g_vec_off = co_t * 4usize + half * 2usize;
        let x_vec_off = ci_t * 4usize + half * 2usize;
        let zero_f = F::from_int(0);

        for p in p_start..p_end {
            let z = p % od;
            let b = p / od;
            let zz = z * stride + kz;
            if zz >= pad && zz < pad + d {
                let in_z = zz - pad;
                for oy in oy_start..oy_end {
                    let yy = oy * stride + ky - pad;
                    let grow = ((b * od + z) * oh + oy) * ow;
                    let xrow = ((b * d + in_z) * h + yy) * w;
                    let mut ox0 = ox_start;
                    while ox0 < ox_end {
                        let ox = ox0 + k_row;
                        if ox < ox_end {
                            let xx = ox * stride + kx - pad;
                            let gv0 = grad.read((grow + ox) * oq + g_vec_off);
                            let gv1 = grad.read((grow + ox) * oq + g_vec_off + 1usize);
                            let xv0 = x.read((xrow + xx) * cq + x_vec_off);
                            let xv1 = x.read((xrow + xx) * cq + x_vec_off + 1usize);
                            #[unroll]
                            for j in 0..4usize {
                                smem_g[s_base + j] = gv0.extract(j);
                                smem_g[s_base + 4usize + j] = gv1.extract(j);
                                smem_x[s_base + j] = xv0.extract(j);
                                smem_x[s_base + 4usize + j] = xv1.extract(j);
                            }
                        } else {
                            #[unroll]
                            for j in 0..8usize {
                                smem_g[s_base + j] = zero_f;
                                smem_x[s_base + j] = zero_f;
                            }
                        }
                        sync_cube();
                        cmma::load(&mut mat_a, &smem_g, 16u32);
                        cmma::load(&mut mat_b, &smem_x, 16u32);
                        cmma::execute(&mat_a, &mat_b, &acc, &acc);
                        sync_cube();
                        ox0 += 16usize;
                    }
                }
            }
        }

        cmma::store(&mut smem_out, &acc, 16u32, cmma::MatrixLayout::RowMajor);
        sync_cube();
        let m = lane / 2usize;
        let out_row = ((split * taps + tap) * co + co_t * 16usize + m) * ci + ci_t * 16usize + half * 8usize;
        #[unroll]
        for j in 0..8usize {
            out.write(out_row + j, smem_out[m * 16usize + half * 8usize + j]);
        }
    }

    /// Cooperative 2-stage shifted-mean partial reduction over contiguous NDHWC `x` `[M, C]`.
    /// Each 256-thread CTA reduces a strided slice of `[M, C]` through shared memory and emits
    /// `iv` channel-vector partials into `part` (`[0..num_ctas*iv]` = `sum_d`, `[num_ctas*iv..]` = `sum_d2`).
    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_bn_stats_part<F: Float, N: Size>(
        x: LinearView<'_, Vector<F, N>>,
        mut part: LinearViewMut<'_, Vector<f32, N>>,
        total_vecs: usize,
        num_ctas: usize,
        iv: usize,
        #[comptime] pow2_iv: bool,
        #[define(F)] _dtype: ElemType,
    ) {
        let tid = UNIT_POS as usize;
        let cta = CUBE_POS;
        let active_lanes = (256usize / iv) * iv;
        let mut smem_d = Shared::<[Vector<f32, N>]>::new_slice(256usize);
        let mut smem_d2 = Shared::<[Vector<f32, N>]>::new_slice(256usize);
        let mut sum_d = Vector::new(0.0f32);
        let mut sum_d2 = Vector::new(0.0f32);
        if tid < active_lanes {
            let ch = tid % iv;
            let anchor = Vector::<f32, N>::cast_from(x.read(ch));
            let grid_stride = num_ctas * active_lanes;
            let mut idx = cta * active_lanes + tid;
            while idx < total_vecs {
                let d = Vector::<f32, N>::cast_from(x.read(idx)) - anchor;
                sum_d += d;
                sum_d2 += d * d;
                idx += grid_stride;
            }
        }
        smem_d[tid] = sum_d;
        smem_d2[tid] = sum_d2;
        sync_cube();
        if comptime![pow2_iv] {
            let mut s = 128usize;
            while s >= iv {
                if tid < s {
                    smem_d[tid] = smem_d[tid] + smem_d[tid + s];
                    smem_d2[tid] = smem_d2[tid] + smem_d2[tid + s];
                }
                sync_cube();
                s /= 2usize;
            }
            if tid < iv {
                let out_idx = cta * iv + tid;
                part.write(out_idx, smem_d[tid]);
                part.write(num_ctas * iv + out_idx, smem_d2[tid]);
            }
        } else if tid < iv {
            let mut acc_d = smem_d[tid];
            let mut acc_d2 = smem_d2[tid];
            let mut k = tid + iv;
            while k < active_lanes {
                acc_d += smem_d[k];
                acc_d2 += smem_d2[k];
                k += iv;
            }
            let out_idx = cta * iv + tid;
            part.write(out_idx, acc_d);
            part.write(num_ctas * iv + out_idx, acc_d2);
        }
    }

    /// Cooperative CTA-per-channel finalizer reducing `num_ctas <= 256` partials into
    /// `(mean, inv_std, new_rm, new_rv)` in `f32` in one launch.
    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_bn_stats_finalize<F: Float, N: Size>(
        x: LinearView<'_, Vector<F, N>>,
        part: LinearView<'_, Vector<f32, N>>,
        old_rm: LinearView<'_, Vector<f32, N>>,
        old_rv: LinearView<'_, Vector<f32, N>>,
        mut mean: LinearViewMut<'_, Vector<f32, N>>,
        mut inv_std: LinearViewMut<'_, Vector<f32, N>>,
        mut new_rm: LinearViewMut<'_, Vector<f32, N>>,
        mut new_rv: LinearViewMut<'_, Vector<f32, N>>,
        iv: usize,
        num_ctas: usize,
        inv_m: f32,
        eps: f32,
        keep: f32,
        momentum: f32,
        #[define(F)] _dtype: ElemType,
    ) {
        let ch = CUBE_POS;
        let tid = UNIT_POS as usize;
        let stride = num_ctas * iv;
        let mut smem_d = Shared::<[Vector<f32, N>]>::new_slice(256usize);
        let mut smem_d2 = Shared::<[Vector<f32, N>]>::new_slice(256usize);
        let mut acc_d = Vector::new(0.0f32);
        let mut acc_d2 = Vector::new(0.0f32);
        let mut b = tid;
        while b < num_ctas {
            let idx = b * iv + ch;
            acc_d += part.read(idx);
            acc_d2 += part.read(stride + idx);
            b += 256usize;
        }
        smem_d[tid] = acc_d;
        smem_d2[tid] = acc_d2;
        sync_cube();
        let mut s = 128usize;
        while s >= 1usize {
            if tid < s {
                smem_d[tid] = smem_d[tid] + smem_d[tid + s];
                smem_d2[tid] = smem_d2[tid] + smem_d2[tid + s];
            }
            sync_cube();
            s /= 2usize;
        }
        if tid == 0usize {
            let anchor = Vector::<f32, N>::cast_from(x.read(ch));
            let tot_d = smem_d[0];
            let tot_d2 = smem_d2[0];
            let inv_m_v = Vector::new(inv_m);
            let mean_d = tot_d * inv_m_v;
            let mean_v = anchor + mean_d;
            let raw_var = tot_d2 * inv_m_v - mean_d * mean_d;
            let zero = Vector::new(0.0f32);
            let var_v = select_many(raw_var.less_than(&zero), zero, raw_var);
            let inv_std_v = Vector::new(1.0f32) / Vector::sqrt(var_v + Vector::new(eps));
            let keep_v = Vector::new(keep);
            let mom_v = Vector::new(momentum);
            mean.write(ch, mean_v);
            inv_std.write(ch, inv_std_v);
            new_rm.write(ch, old_rm.read(ch) * keep_v + mean_v * mom_v);
            new_rv.write(ch, old_rv.read(ch) * keep_v + var_v * mom_v);
        }
    }

    /// Fused BatchNorm + LeakyReLU directly on contiguous NDHWC `x` `[M, C]`,
    /// taking `mean`, `inv_std`, `gamma`, `beta` directly with zero parameter `cat` launches.
    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_bn_fwd_act<F: Float, N: Size>(
        x: LinearView<'_, Vector<F, N>>,
        mean: LinearView<'_, Vector<f32, N>>,
        inv_std: LinearView<'_, Vector<f32, N>>,
        gamma: LinearView<'_, Vector<f32, N>>,
        beta: LinearView<'_, Vector<f32, N>>,
        mut out: LinearViewMut<'_, Vector<F, N>>,
        iv: usize,
        slope: f32,
        #[define(F)] _dtype: ElemType,
    ) {
        let i = ABSOLUTE_POS;
        if !out.is_in_bounds(i) {
            terminate!();
        }
        let ch = i % iv;
        let xv = Vector::<f32, N>::cast_from(x.read(i));
        let mv = mean.read(ch);
        let ivs = inv_std.read(ch);
        let gv = gamma.read(ch);
        let bv = beta.read(ch);
        let z = (xv - mv) * ivs * gv + bv;
        let y = if slope == 1.0f32 {
            z
        } else {
            let zero = Vector::new(0.0f32);
            select_many(z.less_than(&zero), z * Vector::new(slope), z)
        };
        out.write(i, Vector::<F, N>::cast_from(y));
    }

    /// Cooperative 2-stage partial sums for `dgamma = sum(dz * xh)` and `dbeta = sum(dz)`
    /// over NDHWC `[M, C]`, taking separate parameter views (zero `cat`).
    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_bn_bwd_part<F: Float, N: Size>(
        x: LinearView<'_, Vector<F, N>>,
        dy: LinearView<'_, Vector<F, N>>,
        mean: LinearView<'_, Vector<f32, N>>,
        inv_std: LinearView<'_, Vector<f32, N>>,
        gamma: LinearView<'_, Vector<f32, N>>,
        beta: LinearView<'_, Vector<f32, N>>,
        mut part: LinearViewMut<'_, Vector<f32, N>>,
        total_vecs: usize,
        num_ctas: usize,
        iv: usize,
        slope: f32,
        #[comptime] pow2_iv: bool,
        #[define(F)] _dtype: ElemType,
    ) {
        let tid = UNIT_POS as usize;
        let cta = CUBE_POS;
        let active_lanes = (256usize / iv) * iv;
        let mut smem_dg = Shared::<[Vector<f32, N>]>::new_slice(256usize);
        let mut smem_db = Shared::<[Vector<f32, N>]>::new_slice(256usize);
        let mut acc_dg = Vector::new(0.0f32);
        let mut acc_db = Vector::new(0.0f32);
        if tid < active_lanes {
            let ch = tid % iv;
            let mv = mean.read(ch);
            let ivs = inv_std.read(ch);
            let gv = gamma.read(ch);
            let bv = beta.read(ch);
            let zero = Vector::new(0.0f32);
            let sl = Vector::new(slope);
            let grid_stride = num_ctas * active_lanes;
            let mut idx = cta * active_lanes + tid;
            while idx < total_vecs {
                let xv = Vector::<f32, N>::cast_from(x.read(idx));
                let dyv = Vector::<f32, N>::cast_from(dy.read(idx));
                let xh = (xv - mv) * ivs;
                let dz = if slope == 1.0f32 {
                    dyv
                } else {
                    let z = xh * gv + bv;
                    select_many(z.less_than(&zero), dyv * sl, dyv)
                };
                acc_dg += dz * xh;
                acc_db += dz;
                idx += grid_stride;
            }
        }
        smem_dg[tid] = acc_dg;
        smem_db[tid] = acc_db;
        sync_cube();
        if comptime![pow2_iv] {
            let mut s = 128usize;
            while s >= iv {
                if tid < s {
                    smem_dg[tid] = smem_dg[tid] + smem_dg[tid + s];
                    smem_db[tid] = smem_db[tid] + smem_db[tid + s];
                }
                sync_cube();
                s /= 2usize;
            }
            if tid < iv {
                let out_idx = cta * iv + tid;
                part.write(out_idx, smem_dg[tid]);
                part.write(num_ctas * iv + out_idx, smem_db[tid]);
            }
        } else if tid < iv {
            let mut sdg = smem_dg[tid];
            let mut sdb = smem_db[tid];
            let mut k = tid + iv;
            while k < active_lanes {
                sdg += smem_dg[k];
                sdb += smem_db[k];
                k += iv;
            }
            let out_idx = cta * iv + tid;
            part.write(out_idx, sdg);
            part.write(num_ctas * iv + out_idx, sdb);
        }
    }

    /// Cooperative CTA-per-channel reducer for `(dgamma, dbeta)` across `num_ctas` partials.
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_bn_bwd_reduce<N: Size>(
        part: LinearView<'_, Vector<f32, N>>,
        mut dgamma: LinearViewMut<'_, Vector<f32, N>>,
        mut dbeta: LinearViewMut<'_, Vector<f32, N>>,
        iv: usize,
        num_ctas: usize,
    ) {
        let ch = CUBE_POS;
        let tid = UNIT_POS as usize;
        let stride = num_ctas * iv;
        let mut smem_dg = Shared::<[Vector<f32, N>]>::new_slice(256usize);
        let mut smem_db = Shared::<[Vector<f32, N>]>::new_slice(256usize);
        let mut sdg = Vector::new(0.0f32);
        let mut sdb = Vector::new(0.0f32);
        let mut b = tid;
        while b < num_ctas {
            let idx = b * iv + ch;
            sdg += part.read(idx);
            sdb += part.read(stride + idx);
            b += 256usize;
        }
        smem_dg[tid] = sdg;
        smem_db[tid] = sdb;
        sync_cube();
        let mut s = 128usize;
        while s >= 1usize {
            if tid < s {
                smem_dg[tid] = smem_dg[tid] + smem_dg[tid + s];
                smem_db[tid] = smem_db[tid] + smem_db[tid + s];
            }
            sync_cube();
            s /= 2usize;
        }
        if tid == 0usize {
            dgamma.write(ch, smem_dg[0]);
            dbeta.write(ch, smem_db[0]);
        }
    }

    /// Computes `dx` directly on contiguous NDHWC `[M, C]` for train (`is_train != 0`) or eval,
    /// taking separate parameter views with zero `cat` launches.
    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_bn_bwd_dx<F: Float, N: Size>(
        x: LinearView<'_, Vector<F, N>>,
        dy: LinearView<'_, Vector<F, N>>,
        mean: LinearView<'_, Vector<f32, N>>,
        inv_std: LinearView<'_, Vector<f32, N>>,
        gamma: LinearView<'_, Vector<f32, N>>,
        beta: LinearView<'_, Vector<f32, N>>,
        dgamma: LinearView<'_, Vector<f32, N>>,
        dbeta: LinearView<'_, Vector<f32, N>>,
        mut dx: LinearViewMut<'_, Vector<F, N>>,
        iv: usize,
        inv_m: f32,
        slope: f32,
        is_train: u32,
        #[define(F)] _dtype: ElemType,
    ) {
        let i = ABSOLUTE_POS;
        if !dx.is_in_bounds(i) {
            terminate!();
        }
        let ch = i % iv;
        let xv = Vector::<f32, N>::cast_from(x.read(i));
        let dyv = Vector::<f32, N>::cast_from(dy.read(i));
        let mv = mean.read(ch);
        let ivs = inv_std.read(ch);
        let gv = gamma.read(ch);
        let bv = beta.read(ch);
        let xh = (xv - mv) * ivs;
        let dz = if slope == 1.0f32 {
            dyv
        } else {
            let zero = Vector::new(0.0f32);
            let z = xh * gv + bv;
            select_many(z.less_than(&zero), dyv * Vector::new(slope), dyv)
        };
        let scale = gv * ivs;
        let dxv = if is_train != 0u32 {
            let dg = dgamma.read(ch);
            let db = dbeta.read(ch);
            scale * (dz - (db + xh * dg) * Vector::new(inv_m))
        } else {
            scale * dz
        };
        dx.write(i, Vector::<F, N>::cast_from(dxv));
    }

    /// Applies Hermitian-symmetrized real mask `0.5 * (mask[k] + mask[-k]) * scale` in-place
    /// on half-spectrum `(re, im)` of shape `[B, D, H, W/2 + 1]` (`f32`).
    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_rfft3_apply_mask(
        re_in: LinearView<'_, f32>,
        im_in: LinearView<'_, f32>,
        mask: LinearView<'_, f32>,
        mut re_out: LinearViewMut<'_, f32>,
        mut im_out: LinearViewMut<'_, f32>,
        d: usize,
        h: usize,
        w: usize,
        bm: usize,
        scale: f32,
    ) {
        let i = ABSOLUTE_POS;
        if !re_out.is_in_bounds(i) {
            terminate!();
        }
        let hw = w / 2usize + 1usize;
        let kx = i % hw;
        let t0 = i / hw;
        let ky = t0 % h;
        let t1 = t0 / h;
        let kz = t1 % d;
        let b = t1 / d;
        let mb = if bm == 1usize { 0usize } else { b };
        let iz = if kz == 0usize { 0usize } else { d - kz };
        let iy = if ky == 0usize { 0usize } else { h - ky };
        let ix = if kx == 0usize { 0usize } else { w - kx };
        let m1 = mask.read(((mb * d + kz) * h + ky) * w + kx);
        let m2 = mask.read(((mb * d + iz) * h + iy) * w + ix);
        let ms = 0.5f32 * (m1 + m2) * scale;
        re_out.write(i, re_in.read(i) * ms);
        im_out.write(i, im_in.read(i) * ms);
    }

    /// Computes exact half-spectrum weighted L2 energy `(re^2 + im^2) * ws * mult`
    /// and (when `need_grad != 0`) pre-scaled `(grad_re, grad_im)` for analytic backward.
    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_rfft3_l2_prep(
        re: LinearView<'_, f32>,
        im: LinearView<'_, f32>,
        weight: LinearView<'_, f32>,
        mut energy: LinearViewMut<'_, f32>,
        mut gre: LinearViewMut<'_, f32>,
        mut gim: LinearViewMut<'_, f32>,
        d: usize,
        h: usize,
        w: usize,
        bw: usize,
        need_grad: u32,
        grad_scale: f32,
    ) {
        let i = ABSOLUTE_POS;
        if !energy.is_in_bounds(i) {
            terminate!();
        }
        let hw = w / 2usize + 1usize;
        let kx = i % hw;
        let t0 = i / hw;
        let ky = t0 % h;
        let t1 = t0 / h;
        let kz = t1 % d;
        let b = t1 / d;
        let wb = if bw == 1usize { 0usize } else { b };
        let iz = if kz == 0usize { 0usize } else { d - kz };
        let iy = if ky == 0usize { 0usize } else { h - ky };
        let ix = if kx == 0usize { 0usize } else { w - kx };
        let w1 = weight.read(((wb * d + kz) * h + ky) * w + kx);
        let w2 = weight.read(((wb * d + iz) * h + iy) * w + ix);
        let ws = 0.5f32 * (w1 + w2);
        let mult = if kx == 0usize || kx == w / 2usize { 1.0f32 } else { 2.0f32 };
        let rv = re.read(i);
        let iv = im.read(i);
        energy.write(i, (rv * rv + iv * iv) * ws * mult);
        if need_grad != 0u32 {
            let g = ws * grad_scale;
            gre.write(i, rv * g);
            gim.write(i, iv * g);
        }
    }

    fn rfft3_cube(x: CubeTensor) -> (CubeTensor, CubeTensor) {
        let x = into_contiguous(x);
        let [b, d, h, w] = x.meta.shape().dims();
        let hw = w / 2 + 1;
        let half_shape = Shape::new([b, d, h, hw]);
        let client = x.client.clone();
        let f32_el = ElemType::Float(FloatKind::F32);
        let re1 = fresh_contiguous(&x, half_shape.clone(), DType::F32);
        let im1 = fresh_contiguous(&x, half_shape.clone(), DType::F32);
        rfft_launch(&client, x.binding(), re1.clone().binding(), im1.clone().binding(), 3, f32_el)
            .expect("cubek rfft dim=3");
        let re2 = fresh_contiguous(&re1, half_shape.clone(), DType::F32);
        let im2 = fresh_contiguous(&re1, half_shape.clone(), DType::F32);
        cfft_launch_any_size(
            &client,
            CfftBindings {
                input_re: re1.binding(),
                input_im: im1.binding(),
                output_re: re2.clone().binding(),
                output_im: im2.clone().binding(),
            },
            2,
            f32_el,
            FftMode::Forward,
        )
        .expect("cubek cfft dim=2");
        let re3 = fresh_contiguous(&re2, half_shape.clone(), DType::F32);
        let im3 = fresh_contiguous(&re2, half_shape, DType::F32);
        cfft_launch_any_size(
            &client,
            CfftBindings {
                input_re: re2.binding(),
                input_im: im2.binding(),
                output_re: re3.clone().binding(),
                output_im: im3.clone().binding(),
            },
            1,
            f32_el,
            FftMode::Forward,
        )
        .expect("cubek cfft dim=1");
        (re3, im3)
    }

    /// Inverse 3D real FFT using native `cubek::fft` (unnormalized along D, H; `1/W` supplied by `irfft`).
    fn irfft3_dh_cube(re: CubeTensor, im: CubeTensor, w: usize) -> CubeTensor {
        let re = into_contiguous(re);
        let im = into_contiguous(im);
        let [b, d, h, hw] = re.meta.shape().dims();
        let half_shape = Shape::new([b, d, h, hw]);
        let client = re.client.clone();
        let f32_el = ElemType::Float(FloatKind::F32);
        let t1_re = fresh_contiguous(&re, half_shape.clone(), DType::F32);
        let t1_im = fresh_contiguous(&re, half_shape.clone(), DType::F32);
        cfft_launch_any_size(
            &client,
            CfftBindings {
                input_re: re.binding(),
                input_im: im.binding(),
                output_re: t1_re.clone().binding(),
                output_im: t1_im.clone().binding(),
            },
            1,
            f32_el,
            FftMode::Inverse,
        )
        .expect("cubek icfft dim=1");
        let t2_re = fresh_contiguous(&t1_re, half_shape.clone(), DType::F32);
        let t2_im = fresh_contiguous(&t1_re, half_shape, DType::F32);
        cfft_launch_any_size(
            &client,
            CfftBindings {
                input_re: t1_re.binding(),
                input_im: t1_im.binding(),
                output_re: t2_re.clone().binding(),
                output_im: t2_im.clone().binding(),
            },
            2,
            f32_el,
            FftMode::Inverse,
        )
        .expect("cubek icfft dim=2");
        let out = fresh_contiguous(&t2_re, Shape::new([b, d, h, w]), DType::F32);
        irfft_launch(&client, t2_re.binding(), t2_im.binding(), out.clone().binding(), 3, f32_el)
            .expect("cubek irfft dim=3");
        out
    }

    impl Algo for Cube {
        fn tunes() -> bool {
            true
        }
        fn tiles_weight_grad(x: CubeTensor, weight: Shape, grad: CubeTensor, stride: usize, pad: usize, budget: usize) -> Option<CubeTensor> {
            let dtype = x.dtype;
            if !kernels_enabled() || !supported_dtype(dtype) || grad.dtype != dtype {
                return None;
            }
            let el = elem_type(dtype);
            let [n, ci, d, h, w] = x.meta.shape().dims();
            let [_, co, od, oh, ow] = grad.meta.shape().dims();
            let [_, _, kd, kh, kw] = weight.dims();
            let taps = kd * kh * kw;
            let spatial = oh * ow;
            let total_planes = n * od;
            let (slabs, _) = tile_plan(&x.shape(), &grad.shape(), taps, dtype.size(), budget);
            let slab_planes = (slabs * n).clamp(1, total_planes);

            // Both `x` and `grad` stay NDHWC across U-Net layers (and `to_nhwc` is zero-copy for `ci == 1`),
            // so `into_contiguous` is a no-op during network training.
            let x_ndhwc = into_contiguous(to_nhwc(x));
            let grad_nhwc = Cube::float_reshape(into_contiguous(to_nhwc(grad)), Shape::new([total_planes, spatial, co]));
            let v_x = vec_size(&x_ndhwc);

            // Group `g` planes into one contraction `K = g * oh * ow` (`<= 65_536`) while keeping
            // enough batch tiles (`batches * ctas_mn >= 64`) to saturate SMs.
            let ctas_mn = (co.div_ceil(32) * (taps * ci).div_ceil(64)).max(1);
            let min_batches = (64usize / ctas_mn).max(1);
            let max_g_k = (65_536usize / spatial.max(1)).max(1);

            let mm_f32 = |lhs: CubeTensor, rhs: CubeTensor| -> CubeTensor {
                if dtype == DType::F32 {
                    Cube::float_matmul(lhs, rhs)
                } else {
                    match matmul(lhs.clone(), rhs.clone(), None, MatmulStrategy::default(), DType::F32) {
                        Ok(p) => p,
                        Err(_) => Cube::float_matmul(
                            Cube::float_cast(lhs, FloatDType::F32),
                            Cube::float_cast(rhs, FloatDType::F32),
                        ),
                    }
                }
            };
            let matmul_chunk = |g_slice: CubeTensor, c_slice: CubeTensor, planes: usize, g: usize| -> CubeTensor {
                let batches = planes / g;
                let k_len = g * spatial;
                if batches == 1 {
                    let lhs = Cube::float_swap_dims(Cube::float_reshape(g_slice, Shape::new([k_len, co])), 0, 1);
                    let rhs = Cube::float_reshape(c_slice, Shape::new([k_len, taps * ci]));
                    mm_f32(lhs, rhs)
                } else {
                    let lhs = Cube::float_swap_dims(Cube::float_reshape(g_slice, Shape::new([batches, k_len, co])), 1, 2);
                    let rhs = Cube::float_reshape(c_slice, Shape::new([batches, k_len, taps * ci]));
                    Cube::float_reshape(Cube::float_sum_dim(mm_f32(lhs, rhs), 0), Shape::new([co, taps * ci]))
                }
            };

            let mut sum: Option<CubeTensor> = None;
            let mut add_part = |part: CubeTensor| {
                sum = Some(match sum.take() {
                    Some(s) => Cube::float_add(s, part),
                    None => part,
                });
            };

            for p0 in (0..total_planes).step_by(slab_planes) {
                let p1 = (p0 + slab_planes).min(total_planes);
                let m_planes = p1 - p0;
                let cols = fresh_contiguous(&x_ndhwc, Shape::new([m_planes, spatial, taps * ci]), dtype);
                let v = v_x.min(vec_size(&cols));
                let iv = ci / v as usize;
                let units = m_planes * spatial * taps * iv;
                let dim = CubeDim::new(&x_ndhwc.client, units);
                let count = calculate_cube_count_elemwise(&x_ndhwc.client, units, dim);
                unsafe {
                    tmv_im2col_slab::launch_unchecked(
                        &x_ndhwc.client,
                        count,
                        dim,
                        addr_type(&[&x_ndhwc, &cols]),
                        v,
                        x_ndhwc.clone().into_linear_view(),
                        cols.clone().into_linear_view(),
                        od,
                        d,
                        h,
                        w,
                        p0,
                        oh,
                        ow,
                        kd,
                        kh,
                        kw,
                        stride,
                        pad,
                        iv,
                        el,
                    );
                }
                let g_slab = if p0 == 0 && p1 == total_planes {
                    grad_nhwc.clone()
                } else {
                    cube_slice(grad_nhwc.clone(), &[p0..p1, 0..spatial, 0..co])
                };

                let max_g_occ = (m_planes / min_batches).max(1);
                let g_cap = max_g_occ.min(max_g_k).min(m_planes);
                let half_cap = (g_cap / 2).max(1);
                let g = (half_cap..=g_cap)
                    .rev()
                    .find(|&cand| m_planes.is_multiple_of(cand))
                    .unwrap_or(g_cap);
                let main_planes = (m_planes / g) * g;
                if main_planes == m_planes {
                    add_part(matmul_chunk(g_slab, cols, m_planes, g));
                } else {
                    let g_main = cube_slice(g_slab.clone(), &[0..main_planes, 0..spatial, 0..co]);
                    let c_main = cube_slice(cols.clone(), &[0..main_planes, 0..spatial, 0..taps * ci]);
                    add_part(matmul_chunk(g_main, c_main, main_planes, g));
                    let rem = m_planes - main_planes;
                    let g_rem = cube_slice(g_slab, &[main_planes..m_planes, 0..spatial, 0..co]);
                    let c_rem = cube_slice(cols, &[main_planes..m_planes, 0..spatial, 0..taps * ci]);
                    add_part(matmul_chunk(g_rem, c_rem, rem, rem));
                }
            }
            let sum = Cube::float_reshape(sum.expect("an output has a depth"), Shape::new([co, kd, kh, kw, ci]));
            Some(Cube::float_permute(sum, &[0, 4, 1, 2, 3]))
        }
        fn kernel_weight_grad(x: CubeTensor, grad: CubeTensor, weight: Shape, stride: usize, pad: usize) -> Option<CubeTensor> {
            let dtype = x.dtype;
            if !kernels_enabled() || !supported_dtype(dtype) || grad.dtype != dtype {
                return None;
            }
            let el = elem_type(dtype);
            let [n, ci, d, h, w] = x.meta.shape().dims();
            let [_, co, od, oh, ow] = grad.meta.shape().dims();
            let [_, _, kd, kh, kw] = weight.dims();
            let taps = kd * kh * kw;
            // Channels last: when activations stay NDHWC across layers (or `ci == 1`), into_contiguous is a no-op.
            let x = into_contiguous(to_nhwc(x));
            let grad = into_contiguous(to_nhwc(grad));
            let out = fresh_contiguous(&x, Shape::new([n * od, taps * ci * co]), DType::F32);
            let four = ci % 4 == 0 && co % 4 == 0 && vec_size(&x) >= 4 && vec_size(&grad) >= 4 && vec_size(&out) >= 4;
            let units = n * od * taps * ci * co / if four { 16 } else { 1 };
            let dim = CubeDim::new(&x.client, units);
            let count = calculate_cube_count_elemwise(&x.client, units, dim);
            let addr = addr_type(&[&x, &grad, &out]);
            unsafe {
                if four {
                    tmv_wgrad_4::launch_unchecked(
                        &out.client,
                        count,
                        dim,
                        addr,
                        4usize,
                        x.into_linear_view(),
                        grad.into_linear_view(),
                        out.clone().into_linear_view(),
                        units,
                        d,
                        h,
                        w,
                        ci,
                        od,
                        oh,
                        ow,
                        co,
                        kd,
                        kh,
                        kw,
                        stride,
                        pad,
                        el,
                    );
                } else {
                    tmv_wgrad_1::launch_unchecked(
                        &out.client,
                        count,
                        dim,
                        addr,
                        x.into_linear_view(),
                        grad.into_linear_view(),
                        out.clone().into_linear_view(),
                        d,
                        h,
                        w,
                        ci,
                        od,
                        oh,
                        ow,
                        co,
                        kd,
                        kh,
                        kw,
                        stride,
                        pad,
                        el,
                    );
                }
            }
            let sum = Cube::float_reshape(Cube::float_sum_dim(out, 0), Shape::new([kd, kh, kw, ci, co]));
            Some(Cube::float_permute(sum, &[4, 3, 0, 1, 2]))
        }
        fn cmma_weight_grad(x: CubeTensor, grad: CubeTensor, weight: Shape, stride: usize, pad: usize) -> Option<CubeTensor> {
            let dtype = x.dtype;
            if !kernels_enabled() || !has_cmma_16x16x16(&x) || grad.dtype != dtype {
                return None;
            }
            let [n, ci, d, h, w] = x.meta.shape().dims();
            let [_, co, od, oh, ow] = grad.meta.shape().dims();
            let [_, _, kd, kh, kw] = weight.dims();
            let total_planes = n * od;
            let taps = kd * kh * kw;
            if ci == 0 || co == 0 || ci % 16 != 0 || co % 16 != 0 || total_planes == 0 || taps == 0 {
                return None;
            }
            let el = elem_type(dtype);
            let x = into_contiguous(to_nhwc(x));
            let grad = into_contiguous(to_nhwc(grad));
            if vec_size(&x) < 4 || vec_size(&grad) < 4 {
                return None;
            }
            let max_splits = ((64usize << 20) / (taps * co * ci * 4).max(1)).clamp(1, total_planes);
            let planes_per_split = total_planes.div_ceil(max_splits).max(1);
            let n_splits = total_planes.div_ceil(planes_per_split);
            let out = fresh_contiguous(&x, Shape::new([n_splits, taps * co * ci]), DType::F32);
            let total_work = n_splits * taps * (co / 16) * (ci / 16);
            let dim = CubeDim::new_1d(32);
            let count = calculate_cube_count_elemwise(&x.client, total_work, CubeDim::new_single());
            let addr = addr_type(&[&x, &grad, &out]);
            unsafe {
                tmv_wgrad_cmma::launch_unchecked(
                    &out.client,
                    count,
                    dim,
                    addr,
                    4usize,
                    x.into_linear_view(),
                    grad.into_linear_view(),
                    out.clone().into_linear_view(),
                    total_work,
                    total_planes,
                    planes_per_split,
                    d,
                    h,
                    w,
                    ci,
                    od,
                    oh,
                    ow,
                    co,
                    kd,
                    kh,
                    kw,
                    stride,
                    pad,
                    el,
                );
            }
            let sum = Cube::float_reshape(Cube::float_sum_dim(out, 0), Shape::new([kd, kh, kw, co, ci]));
            Some(Cube::float_permute(sum, &[3, 4, 0, 1, 2]))
        }
        fn patch2_x_grad(grad: CubeTensor, weight: CubeTensor, x: Shape) -> Option<CubeTensor> {
            let dtype = grad.dtype;
            if !kernels_enabled() || !supported_dtype(dtype) || weight.dtype != dtype {
                return None;
            }
            let [n, ci, d, h, w] = x.dims();
            let [_, co, od, oh, ow] = grad.meta.shape().dims();
            if d != 2 * od || h != 2 * oh || w != 2 * ow || n * ci * co * od * oh * ow == 0 {
                return None;
            }
            let p = n * od * oh * ow;
            let g_mat = Cube::float_reshape(into_contiguous(to_nhwc(grad)), Shape::new([p, co]));
            let w_mat = Cube::float_reshape(into_contiguous(to_nhwc(weight)), Shape::new([co, 8 * ci]));
            let t = if dtype == DType::F32 {
                Cube::float_matmul(g_mat, w_mat)
            } else {
                match matmul(g_mat.clone(), w_mat.clone(), None, MatmulStrategy::default(), dtype) {
                    Ok(res) => res,
                    Err(_) => Cube::float_cast(
                        Cube::float_matmul(
                            Cube::float_cast(g_mat, FloatDType::F32),
                            Cube::float_cast(w_mat, FloatDType::F32),
                        ),
                        dtype.into(),
                    ),
                }
            };
            let t = into_contiguous(t);
            let out = fresh_contiguous(&t, Shape::new([n, d, h, w, ci]), dtype);
            let v_raw = vec_size(&t).min(vec_size(&out));
            let v = if ci % (v_raw as usize) == 0 { v_raw } else { 1 };
            let iv = ci / v as usize;
            let units = out.meta.shape().num_elements() / v as usize;
            let dim = CubeDim::new(&out.client, units);
            let count = calculate_cube_count_elemwise(&out.client, units, dim);
            let addr = addr_type(&[&t, &out]);
            let el = elem_type(dtype);
            unsafe {
                tmv_patch2_to_space::launch_unchecked(
                    &out.client,
                    count,
                    dim,
                    addr,
                    v,
                    t.into_linear_view(),
                    out.clone().into_linear_view(),
                    d,
                    h,
                    w,
                    iv,
                    el,
                );
            }
            Some(from_nhwc(out))
        }
        fn leaky(x: CubeTensor, slope: f32) -> CubeTensor {
            let dtype = x.dtype;
            if !kernels_enabled() || !supported_dtype(dtype) {
                return Cube::leaky_relu(x, slope.into());
            }
            let el = elem_type(dtype);
            let x = untile(x);
            let num_elems = x.meta.shape().num_elements();
            if num_elems == 0 {
                return x;
            }
            let ndhwc = is_ndhwc(&x);
            let x = if ndhwc { Cube::float_permute(x, &[0, 2, 3, 4, 1]) } else { x };
            let v = vec_size(&x);
            let y = unsafe {
                if x.can_mut() && x.is_nonoverlapping() {
                    let units = num_elems / v as usize;
                    let dim = CubeDim::new(&x.client, units);
                    let count = calculate_cube_count_elemwise(&x.client, units, dim);
                    tmv_leaky::launch_unchecked(
                        &x.client,
                        count,
                        dim,
                        addr_type(&[&x]),
                        v,
                        x.clone().into_linear_view(),
                        x.as_linear_view_alias(0),
                        slope,
                        el,
                    );
                    x
                } else {
                    let out = empty_device_dtype(x.client.clone(), x.device.clone(), x.meta.shape().clone(), dtype);
                    let v = v.min(vec_size(&out));
                    let units = num_elems / v as usize;
                    let dim = CubeDim::new(&x.client, units);
                    let count = calculate_cube_count_elemwise(&x.client, units, dim);
                    tmv_leaky::launch_unchecked(
                        &out.client,
                        count,
                        dim,
                        addr_type(&[&x, &out]),
                        v,
                        x.into_linear_view_like(&out),
                        out.clone().into_linear_view(),
                        slope,
                        el,
                    );
                    out
                }
            };
            if ndhwc { Cube::float_permute(y, &[0, 4, 1, 2, 3]) } else { y }
        }
        fn leaky_grad(y: CubeTensor, grad: CubeTensor, slope: f32) -> CubeTensor {
            let dtype = grad.dtype;
            if !kernels_enabled() || !supported_dtype(dtype) || y.dtype != dtype {
                return leaky_grad_plain::<Cube>(y, grad, slope);
            }
            let el = elem_type(dtype);
            let (y, grad) = (untile(y), untile(grad));
            let num_elems = grad.meta.shape().num_elements();
            if num_elems == 0 {
                return grad;
            }
            let ndhwc = is_ndhwc(&y) && is_ndhwc(&grad);
            let (y, grad) = if ndhwc {
                (Cube::float_permute(y, &[0, 2, 3, 4, 1]), Cube::float_permute(grad, &[0, 2, 3, 4, 1]))
            } else {
                (y, grad)
            };
            let v_in = vec_size(&y).min(vec_size(&grad));
            let res = unsafe {
                if grad.can_mut() && grad.is_nonoverlapping() {
                    let units = num_elems / v_in as usize;
                    let dim = CubeDim::new(&grad.client, units);
                    let count = calculate_cube_count_elemwise(&grad.client, units, dim);
                    tmv_leaky_grad::launch_unchecked(
                        &grad.client,
                        count,
                        dim,
                        addr_type(&[&y, &grad]),
                        v_in,
                        y.into_linear_view_like(&grad),
                        grad.clone().into_linear_view(),
                        grad.as_linear_view_alias(1),
                        slope,
                        el,
                    );
                    grad
                } else {
                    let out = empty_device_dtype(grad.client.clone(), grad.device.clone(), grad.meta.shape().clone(), dtype);
                    let v = v_in.min(vec_size(&out));
                    let units = num_elems / v as usize;
                    let dim = CubeDim::new(&grad.client, units);
                    let count = calculate_cube_count_elemwise(&grad.client, units, dim);
                    tmv_leaky_grad::launch_unchecked(
                        &out.client,
                        count,
                        dim,
                        addr_type(&[&y, &grad, &out]),
                        v,
                        y.into_linear_view_like(&out),
                        grad.into_linear_view_like(&out),
                        out.clone().into_linear_view(),
                        slope,
                        el,
                    );
                    out
                }
            };
            if ndhwc { Cube::float_permute(res, &[0, 4, 1, 2, 3]) } else { res }
        }
        fn double(x: CubeTensor) -> CubeTensor {
            let dtype = x.dtype;
            if !kernels_enabled() || !supported_dtype(dtype) {
                return double_plain::<Cube>(x);
            }
            let el = elem_type(dtype);
            let [b, c, d, h, w] = x.meta.shape().dims();
            if b * c * d * h * w == 0 {
                return double_plain::<Cube>(x);
            }
            let ndhwc = is_ndhwc(&x);
            if ndhwc {
                let x = into_contiguous(Cube::float_permute(x, &[0, 2, 3, 4, 1]));
                let out = fresh_contiguous(&x, Shape::new([b, 2 * d, 2 * h, 2 * w, c]), dtype);
                let v = vec_size(&x).min(vec_size(&out));
                let iv = c / v as usize;
                let units = out.meta.shape().num_elements() / v as usize;
                let dim = CubeDim::new(&x.client, units);
                let count = calculate_cube_count_elemwise(&x.client, units, dim);
                unsafe {
                    tmv_double::launch_unchecked(
                        &out.client,
                        count,
                        dim,
                        addr_type(&[&x, &out]),
                        v,
                        x.into_linear_view(),
                        out.clone().into_linear_view(),
                        d,
                        h,
                        w,
                        iv,
                        el,
                    );
                }
                Cube::float_permute(out, &[0, 4, 1, 2, 3])
            } else {
                let x = into_contiguous(x);
                let out = fresh_contiguous(&x, Shape::new([b, c, 2 * d, 2 * h, 2 * w]), dtype);
                let units = out.meta.shape().num_elements();
                let dim = CubeDim::new(&x.client, units);
                let count = calculate_cube_count_elemwise(&x.client, units, dim);
                unsafe {
                    tmv_double::launch_unchecked(
                        &out.client,
                        count,
                        dim,
                        addr_type(&[&x, &out]),
                        1usize,
                        x.into_linear_view(),
                        out.clone().into_linear_view(),
                        d,
                        h,
                        w,
                        1usize,
                        el,
                    );
                }
                out
            }
        }
        fn halve(grad: CubeTensor) -> CubeTensor {
            let dtype = grad.dtype;
            if !kernels_enabled() || !supported_dtype(dtype) {
                return halve_plain::<Cube>(grad);
            }
            let el = elem_type(dtype);
            let [b, c, d2, h2, w2] = grad.meta.shape().dims();
            let (d, h, w) = (d2 / 2, h2 / 2, w2 / 2);
            if b * c * d * h * w == 0 {
                return halve_plain::<Cube>(grad);
            }
            let ndhwc = is_ndhwc(&grad);
            if ndhwc {
                let grad = into_contiguous(Cube::float_permute(grad, &[0, 2, 3, 4, 1]));
                let out = fresh_contiguous(&grad, Shape::new([b, d, h, w, c]), dtype);
                let v = vec_size(&grad).min(vec_size(&out));
                let iv = c / v as usize;
                let units = out.meta.shape().num_elements() / v as usize;
                let dim = CubeDim::new(&grad.client, units);
                let count = calculate_cube_count_elemwise(&grad.client, units, dim);
                unsafe {
                    tmv_halve::launch_unchecked(
                        &out.client,
                        count,
                        dim,
                        addr_type(&[&grad, &out]),
                        v,
                        grad.into_linear_view(),
                        out.clone().into_linear_view(),
                        d,
                        h,
                        w,
                        iv,
                        el,
                    );
                }
                Cube::float_permute(out, &[0, 4, 1, 2, 3])
            } else {
                let grad = into_contiguous(grad);
                let out = fresh_contiguous(&grad, Shape::new([b, c, d, h, w]), dtype);
                let units = out.meta.shape().num_elements();
                let dim = CubeDim::new(&grad.client, units);
                let count = calculate_cube_count_elemwise(&grad.client, units, dim);
                unsafe {
                    tmv_halve::launch_unchecked(
                        &out.client,
                        count,
                        dim,
                        addr_type(&[&grad, &out]),
                        1usize,
                        grad.into_linear_view(),
                        out.clone().into_linear_view(),
                        d,
                        h,
                        w,
                        1usize,
                        el,
                    );
                }
                out
            }
        }
        fn bias_grad(grad: CubeTensor, shape: Shape) -> CubeTensor {
            let dtype = grad.dtype;
            if !kernels_enabled() || !supported_dtype(dtype) {
                return bias_grad_plain::<Cube>(grad, shape);
            }
            let el = elem_type(dtype);
            let [n, co, d, h, w] = grad.meta.shape().dims();
            let voxels = n * d * h * w;
            if co == 0 || voxels == 0 {
                return bias_grad_plain::<Cube>(grad, shape);
            }
            if is_ndhwc(&grad) || co == 1 {
                let ndhwc = if co == 1 {
                    into_contiguous(grad)
                } else {
                    into_contiguous(Cube::float_permute(grad, &[0, 2, 3, 4, 1]))
                };
                let flat = Cube::float_reshape(ndhwc, Shape::new([voxels, co]));
                let blocks = (8192 / co.max(1)).clamp(1, 512).min(voxels);
                let part = fresh_contiguous(&flat, Shape::new([blocks, co]), DType::F32);
                let v = vec_size(&flat).min(vec_size(&part));
                let iv = co / v as usize;
                let units = blocks * iv;
                let total_vecs = voxels * iv;
                let steps = total_vecs.div_ceil(units);
                let dim = CubeDim::new(&part.client, units);
                let count = calculate_cube_count_elemwise(&part.client, units, dim);
                unsafe {
                    tmv_bgrad_part::launch_unchecked(
                        &part.client,
                        count,
                        dim,
                        addr_type(&[&flat, &part]),
                        v,
                        flat.into_linear_view(),
                        part.clone().into_linear_view(),
                        total_vecs,
                        units,
                        steps,
                        el,
                    );
                }
                Cube::float_reshape(Cube::float_sum_dim(part, 0), shape)
            } else {
                bias_grad_plain::<Cube>(grad, shape)
            }
        }
        fn cat_channels(a: CubeTensor, b: CubeTensor) -> CubeTensor {
            let dtype = a.dtype;
            if !kernels_enabled() || !supported_dtype(dtype) || b.dtype != dtype {
                return Cube::float_cat(vec![a, b], 1);
            }
            let el = elem_type(dtype);
            let [batch, c1, d, h, w] = a.meta.shape().dims();
            let [_, c2, _, _, _] = b.meta.shape().dims();
            if batch * (c1 + c2) * d * h * w == 0 || !((is_ndhwc(&a) || c1 == 1) && (is_ndhwc(&b) || c2 == 1)) {
                return Cube::float_cat(vec![a, b], 1);
            }
            let pa = into_contiguous(Cube::float_permute(a, &[0, 2, 3, 4, 1]));
            let pb = into_contiguous(Cube::float_permute(b, &[0, 2, 3, 4, 1]));
            let out = fresh_contiguous(&pa, Shape::new([batch, d, h, w, c1 + c2]), dtype);
            let v = vec_size(&pa).min(vec_size(&pb)).min(vec_size(&out));
            let ia = c1 / v as usize;
            let io = (c1 + c2) / v as usize;
            let units = out.meta.shape().num_elements() / v as usize;
            let dim = CubeDim::new(&out.client, units);
            let count = calculate_cube_count_elemwise(&out.client, units, dim);
            unsafe {
                tmv_cat2::launch_unchecked(
                    &out.client,
                    count,
                    dim,
                    addr_type(&[&pa, &pb, &out]),
                    v,
                    pa.into_linear_view(),
                    pb.into_linear_view(),
                    out.clone().into_linear_view(),
                    ia,
                    io,
                    el,
                );
            }
            Cube::float_permute(out, &[0, 4, 1, 2, 3])
        }
        fn split_channels(grad: CubeTensor, c1: usize) -> (CubeTensor, CubeTensor) {
            let dtype = grad.dtype;
            if !kernels_enabled() || !supported_dtype(dtype) {
                return split_channels_plain::<Cube>(grad, c1);
            }
            let el = elem_type(dtype);
            let [batch, c, d, h, w] = grad.meta.shape().dims();
            let c2 = c - c1;
            if batch * c1 * d * h * w == 0 || c2 == 0 || !is_ndhwc(&grad) {
                return split_channels_plain::<Cube>(grad, c1);
            }
            let pg = into_contiguous(Cube::float_permute(grad, &[0, 2, 3, 4, 1]));
            let ga = fresh_contiguous(&pg, Shape::new([batch, d, h, w, c1]), dtype);
            let gb = fresh_contiguous(&pg, Shape::new([batch, d, h, w, c2]), dtype);
            let v = vec_size(&pg).min(vec_size(&ga)).min(vec_size(&gb));
            let ia = c1 / v as usize;
            let io = c / v as usize;
            let units = pg.meta.shape().num_elements() / v as usize;
            let dim = CubeDim::new(&ga.client, units);
            let count = calculate_cube_count_elemwise(&ga.client, units, dim);
            unsafe {
                tmv_split2::launch_unchecked(
                    &ga.client,
                    count,
                    dim,
                    addr_type(&[&pg, &ga, &gb]),
                    v,
                    pg.into_linear_view(),
                    ga.clone().into_linear_view(),
                    gb.clone().into_linear_view(),
                    units,
                    ia,
                    io,
                    el,
                );
            }
            (Cube::float_permute(ga, &[0, 4, 1, 2, 3]), Cube::float_permute(gb, &[0, 4, 1, 2, 3]))
        }
        fn add_leaky(a: CubeTensor, b: CubeTensor, slope: f32) -> CubeTensor {
            let dtype = a.dtype;
            if !kernels_enabled() || !supported_dtype(dtype) || b.dtype != dtype {
                let y = Cube::float_add(a, b);
                return if slope == 1.0 { y } else { Cube::leaky_relu(y, slope.into()) };
            }
            let el = elem_type(dtype);
            let (a, b) = (untile(a), untile(b));
            let num_elems = a.meta.shape().num_elements();
            if num_elems == 0 {
                return a;
            }
            let ndhwc = is_ndhwc(&a) && is_ndhwc(&b);
            let (a, b) = if ndhwc {
                (Cube::float_permute(a, &[0, 2, 3, 4, 1]), Cube::float_permute(b, &[0, 2, 3, 4, 1]))
            } else {
                (a, b)
            };
            let v_in = vec_size(&a).min(vec_size(&b));
            let res = unsafe {
                if a.can_mut() && a.is_nonoverlapping() {
                    let units = num_elems / v_in as usize;
                    let dim = CubeDim::new(&a.client, units);
                    let count = calculate_cube_count_elemwise(&a.client, units, dim);
                    let client = a.client.clone();
                    tmv_add_leaky::launch_unchecked(
                        &client,
                        count,
                        dim,
                        addr_type(&[&a, &b]),
                        v_in,
                        a.clone().into_linear_view(),
                        b.into_linear_view_like(&a),
                        a.as_linear_view_alias(0),
                        slope,
                        el,
                    );
                    a
                } else if b.can_mut() && b.is_nonoverlapping() {
                    let units = num_elems / v_in as usize;
                    let dim = CubeDim::new(&b.client, units);
                    let count = calculate_cube_count_elemwise(&b.client, units, dim);
                    let client = b.client.clone();
                    tmv_add_leaky::launch_unchecked(
                        &client,
                        count,
                        dim,
                        addr_type(&[&a, &b]),
                        v_in,
                        a.into_linear_view_like(&b),
                        b.clone().into_linear_view(),
                        b.as_linear_view_alias(1),
                        slope,
                        el,
                    );
                    b
                } else {
                    let out = empty_device_dtype(a.client.clone(), a.device.clone(), a.meta.shape().clone(), dtype);
                    let v = v_in.min(vec_size(&out));
                    let units = num_elems / v as usize;
                    let dim = CubeDim::new(&out.client, units);
                    let count = calculate_cube_count_elemwise(&out.client, units, dim);
                    let client = out.client.clone();
                    tmv_add_leaky::launch_unchecked(
                        &client,
                        count,
                        dim,
                        addr_type(&[&a, &b, &out]),
                        v,
                        a.into_linear_view_like(&out),
                        b.into_linear_view_like(&out),
                        out.clone().into_linear_view(),
                        slope,
                        el,
                    );
                    out
                }
            };
            if ndhwc { Cube::float_permute(res, &[0, 4, 1, 2, 3]) } else { res }
        }
        fn poly_fold_weight(weight: CubeTensor) -> CubeTensor {
            if !kernels_enabled() || weight.dtype != DType::F32 {
                return poly_fold_weight_plain::<Cube>(weight);
            }
            let [co, ci, _, _, _] = weight.meta.shape().dims();
            if co * ci == 0 {
                return poly_fold_weight_plain::<Cube>(weight);
            }
            let w = into_contiguous(weight);
            let out = fresh_contiguous(&w, Shape::new([8 * co, ci, 2, 2, 2]), DType::F32);
            let units = out.meta.shape().num_elements();
            let dim = CubeDim::new(&out.client, units);
            let count = calculate_cube_count_elemwise(&out.client, units, dim);
            let addr = addr_type(&[&w, &out]);
            let client = out.client.clone();
            unsafe {
                tmv_poly_w_fold::launch_unchecked(
                    &client,
                    count,
                    dim,
                    addr,
                    w.into_linear_view(),
                    out.clone().into_linear_view(),
                    co,
                    ci,
                );
            }
            out
        }
        fn poly_unfold_weight_grad(dw_hat: CubeTensor) -> CubeTensor {
            if !kernels_enabled() || dw_hat.dtype != DType::F32 {
                return poly_unfold_weight_grad_plain::<Cube>(dw_hat);
            }
            let [co8, ci, _, _, _] = dw_hat.meta.shape().dims();
            let co = co8 / 8;
            if co * ci == 0 {
                return poly_unfold_weight_grad_plain::<Cube>(dw_hat);
            }
            let dw = into_contiguous(dw_hat);
            let out = fresh_contiguous(&dw, Shape::new([co, ci, 3, 3, 3]), DType::F32);
            let units = out.meta.shape().num_elements();
            let dim = CubeDim::new(&out.client, units);
            let count = calculate_cube_count_elemwise(&out.client, units, dim);
            let addr = addr_type(&[&dw, &out]);
            let client = out.client.clone();
            unsafe {
                tmv_poly_dw_fold::launch_unchecked(
                    &client,
                    count,
                    dim,
                    addr,
                    dw.into_linear_view(),
                    out.clone().into_linear_view(),
                    co,
                    ci,
                );
            }
            out
        }
        fn poly_phase_to_space(u: CubeTensor, bias: CubeTensor, slope: f32) -> CubeTensor {
            let dtype = u.dtype;
            if !kernels_enabled() || !supported_dtype(dtype) {
                return poly_phase_to_space_plain::<Cube>(u, bias, slope);
            }
            let bias = if bias.dtype != dtype { Cube::float_cast(bias, dtype.into()) } else { bias };
            let [b, co8, dp1, hp1, wp1] = u.meta.shape().dims();
            let (co, d, h, w) = (co8 / 8, dp1 - 1, hp1 - 1, wp1 - 1);
            if b * co * d * h * w == 0 {
                return poly_phase_to_space_plain::<Cube>(u, bias, slope);
            }
            let el = elem_type(dtype);
            let u_cl = into_contiguous(Cube::float_permute(u, &[0, 2, 3, 4, 1]));
            let bias_c = into_contiguous(Cube::float_reshape(bias, Shape::new([co])));
            let out = fresh_contiguous(&u_cl, Shape::new([b, 2 * d, 2 * h, 2 * w, co]), dtype);
            let v_raw = vec_size(&u_cl).min(vec_size(&out)).min(vec_size(&bias_c));
            let v = if co % (v_raw as usize) == 0 { v_raw } else { 1 };
            let iv = co / v as usize;
            let units = out.meta.shape().num_elements() / v as usize;
            let dim = CubeDim::new(&out.client, units);
            let count = calculate_cube_count_elemwise(&out.client, units, dim);
            let addr = addr_type(&[&u_cl, &bias_c, &out]);
            let client = out.client.clone();
            unsafe {
                tmv_phase_to_space::launch_unchecked(
                    &client,
                    count,
                    dim,
                    addr,
                    v,
                    u_cl.into_linear_view(),
                    bias_c.into_linear_view(),
                    out.clone().into_linear_view(),
                    d,
                    h,
                    w,
                    iv,
                    slope,
                    el,
                );
            }
            Cube::float_permute(out, &[0, 4, 1, 2, 3])
        }
        fn poly_space_to_phase_grad(out: Option<CubeTensor>, grad: CubeTensor, slope: f32) -> CubeTensor {
            let dtype = grad.dtype;
            if !kernels_enabled() || !supported_dtype(dtype) || out.as_ref().is_some_and(|o| o.dtype != dtype) {
                return poly_space_to_phase_grad_plain::<Cube>(out, grad, slope);
            }
            let [b, co, d2, h2, w2] = grad.meta.shape().dims();
            let (d, h, w) = (d2 / 2, h2 / 2, w2 / 2);
            if b * co * d * h * w == 0 {
                return poly_space_to_phase_grad_plain::<Cube>(out, grad, slope);
            }
            let el = elem_type(dtype);
            let grad_cl = into_contiguous(Cube::float_permute(grad, &[0, 2, 3, 4, 1]));
            let out_cl = out.map(|o| into_contiguous(Cube::float_permute(o, &[0, 2, 3, 4, 1])));
            let gu = fresh_contiguous(&grad_cl, Shape::new([b, d + 1, h + 1, w + 1, 8 * co]), dtype);
            let mut v_raw = vec_size(&grad_cl).min(vec_size(&gu));
            if let Some(ref o) = out_cl {
                v_raw = v_raw.min(vec_size(o));
            }
            let v = if co % (v_raw as usize) == 0 { v_raw } else { 1 };
            let iv = co / v as usize;
            let units = gu.meta.shape().num_elements() / v as usize;
            let dim = CubeDim::new(&gu.client, units);
            let count = calculate_cube_count_elemwise(&gu.client, units, dim);
            let client = gu.client.clone();
            let (has_act, addr, out_view) = match out_cl {
                Some(o) => {
                    let a = addr_type(&[&o, &grad_cl, &gu]);
                    (1u32, a, o.into_linear_view())
                }
                None => {
                    let a = addr_type(&[&grad_cl, &gu]);
                    (0u32, a, grad_cl.clone().into_linear_view())
                }
            };
            unsafe {
                tmv_space_to_phase_grad::launch_unchecked(
                    &client,
                    count,
                    dim,
                    addr,
                    v,
                    out_view,
                    grad_cl.into_linear_view(),
                    gu.clone().into_linear_view(),
                    d,
                    h,
                    w,
                    iv,
                    has_act,
                    slope,
                    el,
                );
            }
            Cube::float_permute(gu, &[0, 4, 1, 2, 3])
        }
        fn gemm_forward_kind(
            x: CubeTensor,
            weight: CubeTensor,
            bias: Option<CubeTensor>,
            options: ConvOptions<3>,
            kind: GemmKind,
        ) -> Option<CubeTensor> {
            if options.groups != 1 || !has_gemm(&x, kind) || x.dtype != weight.dtype {
                return None;
            }
            let elem = dtype_elem(x.dtype)?;
            if bias.as_ref().is_some_and(|b| b.dtype != x.dtype) {
                return None;
            }
            let (algorithm, tile_kind) = gemm_spec(kind);
            let input = to_nhwc(x);
            let weight = to_nhwc(weight);
            let [n, d, h, w, _] = input.meta.shape().dims();
            let [co, kd, kh, kw, _] = weight.meta.shape().dims();
            let out_dim = |sz: usize, k: usize, s: usize, (p0, p1): (usize, usize), dil: usize| {
                (sz + p0 + p1 - dil * (k - 1) - 1) / s + 1
            };
            let od = out_dim(d, kd, options.stride[0], options.padding[0], options.dilation[0]);
            let oh = out_dim(h, kh, options.stride[1], options.padding[1], options.dilation[1]);
            let ow = out_dim(w, kw, options.stride[2], options.padding[2], options.dilation[2]);
            let out_shape = Shape::new([n, od, oh, ow, co]);
            let out = if co == 1 {
                empty_device_contiguous_dtype(input.client.clone(), input.device.clone(), out_shape, input.dtype)
            } else {
                empty_device_dtype(input.client.clone(), input.device.clone(), out_shape, input.dtype)
            };
            let client = input.client.clone();
            let dtypes = MatmulElems::from_globals(&MatmulGlobalElems { lhs: elem, rhs: elem, out: elem });
            let strategy = Strategy::Inferred { algorithm, tile_kind };
            let args = ConvolutionArgs {
                stride: options.stride,
                padding: options.padding.map(|(p, _)| p),
                dilation: options.dilation,
            };
            let bias_binding = bias.as_ref().map(|b| InputBinding::Normal(b.clone().binding(), elem));
            let res = cubek::convolution::launch_ref::<3>(
                &strategy,
                &client,
                ConvolutionInputs::Forward {
                    input: InputBinding::new(input.clone().binding(), elem),
                    weight: InputBinding::new(weight.clone().binding(), elem),
                    bias: bias_binding,
                    out: out.clone().binding(),
                },
                args.clone(),
                dtypes.clone(),
            );
            if res.is_ok() {
                return Some(from_nhwc(out));
            }
            // In f16 with C_out >= 64, cubek-convolution stages `bias` in an f32
            // accumulator tile that exceeds 48 KB shared memory; retrying with
            // `bias = None` (`AccumulatorOperand::Absent`) avoids that stage and
            // adds `bias` in-place in NDHWC order.
            let bias = bias?;
            cubek::convolution::launch_ref::<3>(
                &strategy,
                &client,
                ConvolutionInputs::Forward {
                    input: InputBinding::new(input.binding(), elem),
                    weight: InputBinding::new(weight.binding(), elem),
                    bias: None,
                    out: out.clone().binding(),
                },
                args,
                dtypes,
            )
            .ok()?;
            let out = from_nhwc(out);
            Some(Cube::float_add(out, Cube::float_reshape(bias, Shape::new([1, co, 1, 1, 1]))))
        }
        fn gemm_x_grad_kind(
            grad: CubeTensor,
            weight: CubeTensor,
            x: Shape,
            options: ConvOptions<3>,
            kind: GemmKind,
        ) -> Option<CubeTensor> {
            if options.groups != 1
                || options.stride.iter().any(|&s| s != 1)
                || !has_gemm(&grad, kind)
                || grad.dtype != weight.dtype
            {
                return None;
            }
            let elem = dtype_elem(grad.dtype)?;
            let (algorithm, tile_kind) = gemm_spec(kind);
            let out_grad = to_nhwc(grad);
            let weights = to_nhwc(weight);
            let [n, ci, d, h, w] = x.dims();
            let in_nhwc_shape = Shape::new([n, d, h, w, ci]);
            let in_grad = if ci == 1 {
                empty_device_contiguous_dtype(out_grad.client.clone(), out_grad.device.clone(), in_nhwc_shape, out_grad.dtype)
            } else {
                empty_device_dtype(out_grad.client.clone(), out_grad.device.clone(), in_nhwc_shape, out_grad.dtype)
            };
            let client = out_grad.client.clone();
            let dtypes = MatmulElems::from_globals(&MatmulGlobalElems { lhs: elem, rhs: elem, out: elem });
            let strategy = Strategy::Inferred { algorithm, tile_kind };
            cubek::convolution::launch_ref::<3>(
                &strategy,
                &client,
                ConvolutionInputs::BackwardData {
                    out_grad: InputBinding::new(out_grad.binding(), elem),
                    weights: InputBinding::new(weights.binding(), elem),
                    in_grad: in_grad.clone().binding(),
                },
                ConvolutionArgs {
                    stride: options.stride,
                    padding: options.padding.map(|(p, _)| p),
                    dilation: options.dilation,
                },
                dtypes,
            )
            .ok()?;
            Some(from_nhwc(in_grad))
        }
        fn gemm_weight_grad_kind(
            x: CubeTensor,
            grad: CubeTensor,
            weight: Shape,
            options: ConvOptions<3>,
            kind: GemmKind,
        ) -> Option<CubeTensor> {
            if !wgrad_gemm_enabled() || options.groups != 1 || !has_gemm(&x, kind) || x.dtype != grad.dtype {
                return None;
            }
            let elem = dtype_elem(x.dtype)?;
            let out_elem = ElemType::Float(FloatKind::F32);
            let pad = options.padding.map(|(p, _)| p);
            let x_nhwc = to_nhwc(x);
            let grad_nhwc = to_nhwc(grad);
            let [n, d, h, w, ci] = x_nhwc.meta.shape().dims();
            let [_, od, oh, ow, co] = grad_nhwc.meta.shape().dims();
            // Tiny output channels (e.g. head `16>1 k1`) launch 1 CTA and stall `pick()` for ~1 s;
            // skip in auto mode while still allowing explicit `TMV_CONV_WGRAD=gemm*` checks.
            if co < 16 && forced(Op::WeightGrad).is_none() {
                return None;
            }
            let [_, _, kd, kh, kw] = weight.dims();
            let out_nhwc_shape = Shape::new([co, kd, kh, kw, ci]);
            let vol = od * oh * ow;
            let max_k = wgrad_split_k(x_nhwc.dtype);
            let split = n * vol > max_k;

            // Materialize contiguous NHWC once up front only if inputs arrived in NCDHW (`strides[4] != 1`)
            // and Split-K will slice them multiple times; when already NDHWC (or `ci == 1`), zero-copy.
            let x_nhwc = if split && x_nhwc.meta.strides()[4] != 1 { into_contiguous(x_nhwc) } else { x_nhwc };
            let grad_nhwc = if split && grad_nhwc.meta.strides()[4] != 1 { into_contiguous(grad_nhwc) } else { grad_nhwc };

            let run_one = |xi: CubeTensor, gi: CubeTensor, pad_z: i32| -> Result<CubeTensor, ConvSetupError> {
                let out = empty_device_contiguous_dtype(
                    xi.client.clone(),
                    xi.device.clone(),
                    out_nhwc_shape.clone(),
                    DType::F32,
                );
                let client = xi.client.clone();
                let dtypes = MatmulElems::from_globals(&MatmulGlobalElems { lhs: elem, rhs: elem, out: out_elem });
                let x_bind = InputBinding::new(xi.binding(), elem);
                let g_bind = InputBinding::new(gi.binding(), elem);
                let w_bind = out.clone().binding();
                let p_arr = [pad_z, pad[1] as i32, pad[2] as i32];
                match kind {
                    GemmKind::SyncCmma => launch_wgrad_routine::<SimpleSyncCyclicConv>(
                        &client, x_bind, g_bind, w_bind, options.stride, p_arr, options.dilation, TileMatmulKind::Cmma, dtypes,
                    ),
                    GemmKind::SyncMma => launch_wgrad_routine::<SimpleSyncStridedConv>(
                        &client, x_bind, g_bind, w_bind, options.stride, p_arr, options.dilation, TileMatmulKind::Mma, dtypes,
                    ),
                    GemmKind::AsyncCmma => launch_wgrad_routine::<SimpleAsyncCyclicConv>(
                        &client, x_bind, g_bind, w_bind, options.stride, p_arr, options.dilation, TileMatmulKind::Cmma, dtypes,
                    ),
                    GemmKind::AsyncMma => launch_wgrad_routine::<SimpleAsyncStridedConv>(
                        &client, x_bind, g_bind, w_bind, options.stride, p_arr, options.dilation, TileMatmulKind::Mma, dtypes,
                    ),
                }?;
                Ok(out)
            };

            if !split {
                let out = run_one(x_nhwc, grad_nhwc, pad[0] as i32).ok()?;
                return Some(Cube::float_permute(out, &[0, 4, 1, 2, 3]));
            }

            if vol <= max_k {
                let chunks = (n * vol).div_ceil(max_k);
                let b_step = n.div_ceil(chunks).max(1);
                let mut acc: Option<CubeTensor> = None;
                for b0 in (0..n).step_by(b_step) {
                    let b1 = (b0 + b_step).min(n);
                    let xi = cube_slice(x_nhwc.clone(), &[b0..b1, 0..d, 0..h, 0..w, 0..ci]);
                    let gi = cube_slice(grad_nhwc.clone(), &[b0..b1, 0..od, 0..oh, 0..ow, 0..co]);
                    let part = run_one(xi, gi, pad[0] as i32).ok()?;
                    acc = Some(match acc {
                        Some(s) => Cube::float_add(s, part),
                        None => part,
                    });
                }
                return Some(Cube::float_permute(acc?, &[0, 4, 1, 2, 3]));
            }

            let max_slices = (max_k / (oh * ow).max(1)).max(1);
            let z_chunks = od.div_ceil(max_slices);
            let z_step = od.div_ceil(z_chunks).max(1);
            let mut acc: Option<CubeTensor> = None;
            for b in 0..n {
                for z0 in (0..od).step_by(z_step) {
                    let z1 = (z0 + z_step).min(od);
                    let Some((in_z0, in_z1, pad_z)) =
                        wgrad_depth_slab(z0, z1, d, kd, options.stride[0], pad[0], options.dilation[0])
                    else {
                        continue;
                    };
                    let xi = cube_slice(x_nhwc.clone(), &[b..b + 1, in_z0..in_z1, 0..h, 0..w, 0..ci]);
                    let gi = cube_slice(grad_nhwc.clone(), &[b..b + 1, z0..z1, 0..oh, 0..ow, 0..co]);
                    let part = run_one(xi, gi, pad_z).ok()?;
                    acc = Some(match acc {
                        Some(s) => Cube::float_add(s, part),
                        None => part,
                    });
                }
            }
            let out = acc.unwrap_or_else(|| Cube::float_zeros(out_nhwc_shape, &x_nhwc.device, DType::F32.into()));
            Some(Cube::float_permute(out, &[0, 4, 1, 2, 3]))
        }
        fn bn_train_stats(
            x: CubeTensor,
            old_rm: CubeTensor,
            old_rv: CubeTensor,
            eps: f32,
            momentum: f32,
        ) -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
            let dtype = x.dtype;
            let [n, c, d, h, w] = x.meta.shape().dims();
            let m = n * d * h * w;
            if !kernels_enabled() || !supported_dtype(dtype) || m == 0 || c == 0 {
                return bn_train_stats_plain::<Cube>(x, old_rm, old_rv, eps, momentum);
            }
            let el = elem_type(dtype);
            let old_rm = into_contiguous(if old_rm.dtype != DType::F32 { Cube::float_cast(old_rm, FloatDType::F32) } else { old_rm });
            let old_rv = into_contiguous(if old_rv.dtype != DType::F32 { Cube::float_cast(old_rv, FloatDType::F32) } else { old_rv });
            let x_cl = into_contiguous(to_nhwc(x));
            let flat = Cube::float_reshape(x_cl, Shape::new([m, c]));
            let mean = fresh_contiguous(&flat, Shape::new([c]), DType::F32);
            let inv_std = fresh_contiguous(&flat, Shape::new([c]), DType::F32);
            let new_rm = fresh_contiguous(&flat, Shape::new([c]), DType::F32);
            let new_rv = fresh_contiguous(&flat, Shape::new([c]), DType::F32);
            let v_raw = vec_size(&flat).min(vec_size(&mean)).min(vec_size(&old_rm)).min(vec_size(&old_rv));
            let v = if c % (v_raw as usize) == 0 { v_raw } else { 1 };
            let iv = c / v as usize;
            if iv == 0 || iv > 256 {
                return bn_train_stats_plain::<Cube>(Cube::float_permute(Cube::float_reshape(flat, Shape::new([n, d, h, w, c])), &[0, 4, 1, 2, 3]), old_rm, old_rv, eps, momentum);
            }
            let active_lanes = (256usize / iv) * iv;
            let total_vecs = m * iv;
            let num_ctas = total_vecs.div_ceil(active_lanes * 32).clamp(1, 256);
            let part = fresh_contiguous(&flat, Shape::new([2 * num_ctas, c]), DType::F32);
            let pow2_iv = iv.is_power_of_two();
            let client = flat.client.clone();
            unsafe {
                tmv_bn_stats_part::launch_unchecked(
                    &client,
                    CubeCount::Static(num_ctas as u32, 1, 1),
                    CubeDim::new_1d(256),
                    addr_type(&[&flat, &part]),
                    v,
                    flat.clone().into_linear_view(),
                    part.clone().into_linear_view(),
                    total_vecs,
                    num_ctas,
                    iv,
                    pow2_iv,
                    el,
                );
            }
            let keep = 1.0f32 - momentum;
            unsafe {
                tmv_bn_stats_finalize::launch_unchecked(
                    &client,
                    CubeCount::Static(iv as u32, 1, 1),
                    CubeDim::new_1d(256),
                    addr_type(&[&flat, &part, &old_rm, &old_rv, &mean, &inv_std, &new_rm, &new_rv]),
                    v,
                    flat.into_linear_view(),
                    part.into_linear_view(),
                    old_rm.into_linear_view(),
                    old_rv.into_linear_view(),
                    mean.clone().into_linear_view(),
                    inv_std.clone().into_linear_view(),
                    new_rm.clone().into_linear_view(),
                    new_rv.clone().into_linear_view(),
                    iv,
                    num_ctas,
                    1.0f32 / (m as f32),
                    eps,
                    keep,
                    momentum,
                    el,
                );
            }
            (mean, inv_std, new_rm, new_rv)
        }
        fn bn_fwd_act(
            x: CubeTensor,
            gamma: CubeTensor,
            beta: CubeTensor,
            mean: CubeTensor,
            inv_std: CubeTensor,
            slope: f32,
        ) -> CubeTensor {
            let dtype = x.dtype;
            let [n, c, d, h, w] = x.meta.shape().dims();
            let m = n * d * h * w;
            if !kernels_enabled() || !supported_dtype(dtype) || m == 0 || c == 0 {
                return bn_fwd_act_plain::<Cube>(x, gamma, beta, mean, inv_std, slope);
            }
            let el = elem_type(dtype);
            let to_f32_1d = |t: CubeTensor| {
                let t = if t.dtype != DType::F32 { Cube::float_cast(t, FloatDType::F32) } else { t };
                into_contiguous(Cube::float_reshape(t, Shape::new([c])))
            };
            let mean = to_f32_1d(mean);
            let inv_std = to_f32_1d(inv_std);
            let gamma = to_f32_1d(gamma);
            let beta = to_f32_1d(beta);
            let x_cl = into_contiguous(to_nhwc(x));
            let out_cl = fresh_contiguous(&x_cl, Shape::new([n, d, h, w, c]), dtype);
            let v_raw = vec_size(&x_cl)
                .min(vec_size(&out_cl))
                .min(vec_size(&mean))
                .min(vec_size(&inv_std))
                .min(vec_size(&gamma))
                .min(vec_size(&beta));
            let v = if c % (v_raw as usize) == 0 { v_raw } else { 1 };
            let iv = c / v as usize;
            let units = m * iv;
            let client = out_cl.client.clone();
            let dim = CubeDim::new(&client, units);
            let count = calculate_cube_count_elemwise(&client, units, dim);
            unsafe {
                tmv_bn_fwd_act::launch_unchecked(
                    &client,
                    count,
                    dim,
                    addr_type(&[&x_cl, &mean, &inv_std, &gamma, &beta, &out_cl]),
                    v,
                    x_cl.into_linear_view(),
                    mean.into_linear_view(),
                    inv_std.into_linear_view(),
                    gamma.into_linear_view(),
                    beta.into_linear_view(),
                    out_cl.clone().into_linear_view(),
                    iv,
                    slope,
                    el,
                );
            }
            from_nhwc(out_cl)
        }
        fn bn_bwd_act(
            x: CubeTensor,
            gamma: CubeTensor,
            beta: CubeTensor,
            mean: CubeTensor,
            inv_std: CubeTensor,
            grad: CubeTensor,
            slope: f32,
            is_train: bool,
            need_x: bool,
        ) -> (Option<CubeTensor>, CubeTensor, CubeTensor) {
            let dtype = x.dtype;
            let [n, c, d, h, w] = x.meta.shape().dims();
            let m = n * d * h * w;
            if !kernels_enabled() || !supported_dtype(dtype) || grad.dtype != dtype || m == 0 || c == 0 {
                return bn_bwd_act_plain::<Cube>(x, gamma, beta, mean, inv_std, grad, slope, is_train, need_x);
            }
            let el = elem_type(dtype);
            let to_f32_1d = |t: CubeTensor| {
                let t = if t.dtype != DType::F32 { Cube::float_cast(t, FloatDType::F32) } else { t };
                into_contiguous(Cube::float_reshape(t, Shape::new([c])))
            };
            let mean = to_f32_1d(mean);
            let inv_std = to_f32_1d(inv_std);
            let gamma = to_f32_1d(gamma);
            let beta = to_f32_1d(beta);
            let x_cl = into_contiguous(to_nhwc(x));
            let dy_cl = into_contiguous(to_nhwc(grad));
            let dgamma = fresh_contiguous(&x_cl, Shape::new([c]), DType::F32);
            let dbeta = fresh_contiguous(&x_cl, Shape::new([c]), DType::F32);
            let v_raw = vec_size(&x_cl)
                .min(vec_size(&dy_cl))
                .min(vec_size(&dgamma))
                .min(vec_size(&mean))
                .min(vec_size(&inv_std))
                .min(vec_size(&gamma))
                .min(vec_size(&beta));
            let v = if c % (v_raw as usize) == 0 { v_raw } else { 1 };
            let iv = c / v as usize;
            if iv == 0 || iv > 256 {
                return bn_bwd_act_plain::<Cube>(from_nhwc(x_cl), gamma, beta, mean, inv_std, from_nhwc(dy_cl), slope, is_train, need_x);
            }
            let active_lanes = (256usize / iv) * iv;
            let total_vecs = m * iv;
            let num_ctas = total_vecs.div_ceil(active_lanes * 32).clamp(1, 256);
            let part = fresh_contiguous(&x_cl, Shape::new([2 * num_ctas, c]), DType::F32);
            let pow2_iv = iv.is_power_of_two();
            let client = x_cl.client.clone();
            unsafe {
                tmv_bn_bwd_part::launch_unchecked(
                    &client,
                    CubeCount::Static(num_ctas as u32, 1, 1),
                    CubeDim::new_1d(256),
                    addr_type(&[&x_cl, &dy_cl, &mean, &inv_std, &gamma, &beta, &part]),
                    v,
                    x_cl.clone().into_linear_view(),
                    dy_cl.clone().into_linear_view(),
                    mean.clone().into_linear_view(),
                    inv_std.clone().into_linear_view(),
                    gamma.clone().into_linear_view(),
                    beta.clone().into_linear_view(),
                    part.clone().into_linear_view(),
                    total_vecs,
                    num_ctas,
                    iv,
                    slope,
                    pow2_iv,
                    el,
                );
            }
            unsafe {
                tmv_bn_bwd_reduce::launch_unchecked(
                    &client,
                    CubeCount::Static(iv as u32, 1, 1),
                    CubeDim::new_1d(256),
                    addr_type(&[&part, &dgamma, &dbeta]),
                    v,
                    part.into_linear_view(),
                    dgamma.clone().into_linear_view(),
                    dbeta.clone().into_linear_view(),
                    iv,
                    num_ctas,
                );
            }
            let dx = need_x.then(|| {
                let dx_cl = fresh_contiguous(&x_cl, Shape::new([n, d, h, w, c]), dtype);
                let dx_units = m * iv;
                let dim_dx = CubeDim::new(&client, dx_units);
                let count_dx = calculate_cube_count_elemwise(&client, dx_units, dim_dx);
                unsafe {
                    tmv_bn_bwd_dx::launch_unchecked(
                        &client,
                        count_dx,
                        dim_dx,
                        addr_type(&[&x_cl, &dy_cl, &mean, &inv_std, &gamma, &beta, &dgamma, &dbeta, &dx_cl]),
                        v,
                        x_cl.into_linear_view(),
                        dy_cl.into_linear_view(),
                        mean.into_linear_view(),
                        inv_std.into_linear_view(),
                        gamma.into_linear_view(),
                        beta.into_linear_view(),
                        dgamma.clone().into_linear_view(),
                        dbeta.clone().into_linear_view(),
                        dx_cl.clone().into_linear_view(),
                        iv,
                        1.0f32 / (m as f32),
                        slope,
                        u32::from(is_train),
                        el,
                    );
                }
                from_nhwc(dx_cl)
            });
            (dx, dgamma, dbeta)
        }
        fn rfft3_cut_cube(x: CubeTensor, mask: CubeTensor) -> CubeTensor {
            let [_, d, h, w] = x.meta.shape().dims();
            let mask = into_contiguous(if mask.dtype != DType::F32 { Cube::float_cast(mask, FloatDType::F32) } else { mask });
            let bm = mask.meta.shape().dims::<4>()[0];
            let (re, im) = rfft3_cube(x);
            let units = re.meta.shape().num_elements();
            let client = re.client.clone();
            let dim = CubeDim::new(&client, units);
            let count = calculate_cube_count_elemwise(&client, units, dim);
            let scale = 1.0f32 / (d * h) as f32;
            unsafe {
                tmv_rfft3_apply_mask::launch_unchecked(
                    &client,
                    count,
                    dim,
                    addr_type(&[&re, &im, &mask]),
                    re.clone().into_linear_view(),
                    im.clone().into_linear_view(),
                    mask.into_linear_view(),
                    re.as_linear_view_alias(0),
                    im.as_linear_view_alias(1),
                    d,
                    h,
                    w,
                    bm,
                    scale,
                );
            }
            irfft3_dh_cube(re, im, w)
        }
        fn rfft3_l2_fwd_cube(
            e: CubeTensor,
            w_t: CubeTensor,
            need_grad: bool,
        ) -> (CubeTensor, Option<(CubeTensor, CubeTensor)>) {
            let [b, d, h, w] = e.meta.shape().dims();
            let w_t = into_contiguous(if w_t.dtype != DType::F32 { Cube::float_cast(w_t, FloatDType::F32) } else { w_t });
            let bw = w_t.meta.shape().dims::<4>()[0];
            let (re, im) = rfft3_cube(e);
            let half_shape = re.meta.shape().clone();
            let units = half_shape.num_elements();
            let energy = fresh_contiguous(&re, half_shape.clone(), DType::F32);
            let (gre, gim) = if need_grad {
                (
                    fresh_contiguous(&re, half_shape.clone(), DType::F32),
                    fresh_contiguous(&re, half_shape, DType::F32),
                )
            } else {
                (
                    fresh_contiguous(&re, Shape::new([1]), DType::F32),
                    fresh_contiguous(&re, Shape::new([1]), DType::F32),
                )
            };
            let client = re.client.clone();
            let dim = CubeDim::new(&client, units);
            let count = calculate_cube_count_elemwise(&client, units, dim);
            let _ = b;
            unsafe {
                tmv_rfft3_l2_prep::launch_unchecked(
                    &client,
                    count,
                    dim,
                    addr_type(&[&re, &im, &w_t, &energy, &gre, &gim]),
                    re.into_linear_view(),
                    im.into_linear_view(),
                    w_t.into_linear_view(),
                    energy.clone().into_linear_view(),
                    gre.clone().into_linear_view(),
                    gim.clone().into_linear_view(),
                    d,
                    h,
                    w,
                    bw,
                    u32::from(need_grad),
                    2.0f32 * (w as f32),
                );
            }
            let sum = Cube::float_sum(energy);
            (sum, need_grad.then_some((gre, gim)))
        }
        fn rfft3_l2_bwd_cube(gre: CubeTensor, gim: CubeTensor, grad_out: CubeTensor, w_len: usize) -> CubeTensor {
            let dx = irfft3_dh_cube(gre, gim, w_len);
            let shape = dx.meta.shape().clone();
            let g_f32 = if grad_out.dtype != DType::F32 { Cube::float_cast(grad_out, FloatDType::F32) } else { grad_out };
            let g_exp = Cube::float_expand(Cube::float_reshape(g_f32, Shape::new([1, 1, 1, 1])), shape);
            Cube::float_mul(dx, g_exp)
        }
    }

    pub(super) fn all_finite(grads: Vec<CubeTensor>) -> bool {
        let mut jobs: Vec<(CubeTensor, VectorSize, usize, usize, usize)> = Vec::with_capacity(grads.len());
        let mut total_units = 0usize;
        for g in grads {
            let g = untile(g);
            let g = if supported_dtype(g.dtype) {
                g
            } else {
                Cube::float_cast(g, FloatDType::F32)
            };
            let num_elems = g.meta.shape().num_elements();
            if num_elems == 0 {
                continue;
            }
            let rank = g.meta.num_dims();
            let g = if rank > 1 {
                let mut axes: Vec<usize> = (0..rank).collect();
                axes.sort_by(|&a, &b| g.meta.strides()[b].cmp(&g.meta.strides()[a]).then(a.cmp(&b)));
                if axes.iter().enumerate().any(|(i, &a)| i != a) {
                    Cube::float_permute(g, &axes)
                } else {
                    g
                }
            } else {
                g
            };
            let v = vec_size(&g);
            let total_vecs = num_elems / v as usize;
            let units = total_vecs.clamp(1, 256);
            let steps = total_vecs.div_ceil(units);
            jobs.push((g, v, total_vecs, units, steps));
            total_units += units;
        }
        let Some((first, _, _, _, _)) = jobs.first() else {
            return true;
        };
        let flags = fresh_contiguous(first, Shape::new([total_units]), DType::F32);
        let mut base_idx = 0usize;
        for (g, v, total_vecs, units, steps) in jobs {
            let el = elem_type(g.dtype);
            let dim = CubeDim::new(&flags.client, units);
            let count = calculate_cube_count_elemwise(&flags.client, units, dim);
            let addr = addr_type(&[&g, &flags]);
            unsafe {
                tmv_grad_bad::launch_unchecked(
                    &flags.client,
                    count,
                    dim,
                    addr,
                    v,
                    g.into_linear_view(),
                    flags.clone().into_linear_view(),
                    total_vecs,
                    units,
                    steps,
                    base_idx,
                    el,
                );
            }
            base_idx += units;
        }
        scalar::<Cube>(Cube::float_sum(flags)) == 0.0
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn adam_step<const D: usize>(
        lr: f64,
        beta1: f32,
        beta2: f32,
        eps: f32,
        inv_scale: f32,
        decay_mul: f32,
        tensor: super::Tensor<D>,
        grad: super::Tensor<D>,
        state: Option<AdamState<D>>,
    ) -> (super::Tensor<D>, Option<AdamState<D>>) {
        let p = tensor.try_into_primitive::<Cube>().expect("checked Cube device");
        let g = grad.try_into_primitive::<Cube>().expect("checked Cube device");
        let num_elems = p.meta.shape().num_elements();
        let ensure_unique = |t: CubeTensor| -> CubeTensor {
            if t.can_mut() && t.is_nonoverlapping() {
                t
            } else {
                Cube::float_add_scalar(t, 0.0f32.into())
            }
        };
        let p = ensure_unique(p);
        let (time, m1, m2, first) = match state {
            Some(s) => {
                let m1 = ensure_unique(s.momentum.moment_1.try_into_primitive::<Cube>().expect("checked Cube device"));
                let m2 = ensure_unique(s.momentum.moment_2.try_into_primitive::<Cube>().expect("checked Cube device"));
                (s.momentum.time + 1, m1, m2, 0u32)
            }
            None => {
                let m1 = empty_device_dtype(p.client.clone(), p.device.clone(), p.meta.shape().clone(), DType::F32);
                let m2 = empty_device_dtype(p.client.clone(), p.device.clone(), p.meta.shape().clone(), DType::F32);
                (1usize, m1, m2, 1u32)
            }
        };
        if num_elems > 0 {
            let bc2_sqrt = (1.0f32 - beta2.powi(time as i32)).sqrt();
            let combined_factor = bc2_sqrt / (1.0f32 - beta1.powi(time as i32));
            let eps_scaled = eps * bc2_sqrt;
            let v = vec_size(&p).min(vec_size(&m1)).min(vec_size(&m2)).min(vec_size(&g));
            let units = num_elems / v as usize;
            let dim = CubeDim::new(&p.client, units);
            let count = calculate_cube_count_elemwise(&p.client, units, dim);
            let addr = addr_type(&[&g, &p, &m1, &m2]);
            let client = p.client.clone();
            unsafe {
                tmv_adam::launch_unchecked(
                    &client,
                    count,
                    dim,
                    addr,
                    v,
                    g.into_linear_view_like(&p),
                    p.clone().into_linear_view(),
                    m1.clone().into_linear_view_like(&p),
                    m2.clone().into_linear_view_like(&p),
                    units,
                    first,
                    inv_scale,
                    decay_mul,
                    beta1,
                    beta2,
                    lr as f32,
                    combined_factor,
                    eps_scaled,
                );
            }
        }
        let next_state = AdamState::new(burn::optim::AdaptiveMomentumState::new(
            time,
            super::Tensor::<D>::from_primitive::<Cube>(m1),
            super::Tensor::<D>::from_primitive::<Cube>(m2),
        ));
        (super::Tensor::<D>::from_primitive::<Cube>(p), Some(next_state))
    }
}

/// Largest difference a form may have from the first form of its list
/// (Burn's direct convolution, or forms made of it), relative to the
/// largest value of that one's result. TF32-like matrix units land near
/// 1e-4; a wrong kernel lands near 1.
pub const TOLERANCE: f64 = 1e-3;
pub const TOLERANCE_F16: f64 = 5e-3;
pub const TOLERANCE_BF16: f64 = 2.5e-2;

fn tol_for(dtype: DType) -> f64 {
    match dtype {
        DType::F16 => TOLERANCE_F16,
        DType::BF16 => TOLERANCE_BF16,
        _ => TOLERANCE,
    }
}

fn block_on<F: std::future::Future>(f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

/// The one value of a one-element tensor, read back (NaN if it cannot be).
fn scalar<B: Backend>(t: FloatTensor<B>) -> f64 {
    block_on(B::float_into_data(t))
        .ok()
        .and_then(|d| d.convert::<f32>().try_into_vec::<f32>().ok())
        .and_then(|v| v.first().copied())
        .map_or(f64::NAN, |v| v as f64)
}

/// How far `got` is from `want`: the largest difference over the largest
/// value of `want`; infinite for another shape or values that are not
/// finite (summed in f32 so large f16 tensors cannot overflow 65504, while
/// a NaN/Inf anywhere still propagates).
fn deviation<B: Backend>(want: &FloatTensor<B>, got: &FloatTensor<B>) -> f64 {
    if want.shape() != got.shape() {
        return f64::INFINITY;
    }
    let want = if want.dtype() != DType::F32 {
        B::float_cast(want.clone(), FloatDType::F32)
    } else {
        want.clone()
    };
    let got = if got.dtype() != DType::F32 {
        B::float_cast(got.clone(), FloatDType::F32)
    } else {
        got.clone()
    };
    let diff = B::float_abs(B::float_sub(want.clone(), got));
    let (worst, total, scale) = (
        scalar::<B>(B::float_max(diff.clone())),
        scalar::<B>(B::float_sum(diff)),
        scalar::<B>(B::float_max(B::float_abs(want))),
    );
    if !(worst.is_finite() && total.is_finite() && scale.is_finite()) {
        return f64::INFINITY;
    }
    worst / scale.max(1e-30)
}

type Form<'a, B> = (&'static str, Box<dyn Fn() -> Option<FloatTensor<B>> + 'a>);

fn needs_tune(op: Op, tunes: bool, forms_len: usize, key: &str) -> bool {
    tunes && forms_len > 1 && forced(op).is_none() && !CHOICES.lock().unwrap().contains_key(key)
}

/// Runs one of `forms` (the first always applies): the forced one, the one
/// that was fastest for `key`, or, the first time on a GPU, each of them to
/// find that out.
fn pick<B: Backend>(op: Op, tunes: bool, tol: f64, key: impl FnOnce() -> String, bytes: &dyn Fn(&str) -> usize, device: &B::Device, forms: Vec<Form<'_, B>>) -> FloatTensor<B> {
    pick_against::<B>(op, tunes, tol, None, key, bytes, device, forms)
}

fn pick_against<B: Backend>(
    op: Op,
    tunes: bool,
    tol: f64,
    want_ref: Option<FloatTensor<B>>,
    key: impl FnOnce() -> String,
    bytes: &dyn Fn(&str) -> usize,
    device: &B::Device,
    forms: Vec<Form<'_, B>>,
) -> FloatTensor<B> {
    let ran = |name: &'static str, out: FloatTensor<B>| {
        LAST.lock().unwrap()[op as usize] = name;
        out
    };
    let first = || forms.iter().find_map(|(name, f)| f().map(|out| ran(name, out))).expect("the first form applies everywhere");
    let named = |wanted: &str| forms.iter().find(|(name, _)| *name == wanted).and_then(|(name, f)| f().map(|out| ran(name, out)));
    if let Some(name) = forced(op) {
        return named(&name).unwrap_or_else(first);
    }
    if !tunes || forms.len() == 1 {
        return first();
    }
    let key = key();
    let known = CHOICES.lock().unwrap().get(&key).map(|c| c.name);
    if let Some(name) = known {
        return named(name).unwrap_or_else(first);
    }
    let had_ref = want_ref.is_some();
    let mut best: Option<(f64, &'static str, FloatTensor<B>)> = None;
    let (mut ms, mut off) = (vec![], vec![]);
    // Either an explicit f32 reference (when tuning f16 forms whose direct
    // kernel accumulates in f16 while implicit-GEMM accumulates in f32) or
    // the first form's result.
    let mut want: Option<FloatTensor<B>> = want_ref;
    for (name, f) in &forms {
        // Once to compile the kernel, then twice on the clock.
        if f().is_none() || B::sync(device).is_err() {
            continue;
        }
        let t = Instant::now();
        let (Some(_), Some(out)) = (f(), f()) else { continue };
        if B::sync(device).is_err() {
            continue;
        }
        let took = t.elapsed().as_secs_f64() * 500.0;
        match &want {
            None => want = Some(out.clone()),
            Some(w) => {
                let d = deviation::<B>(w, &out);
                if !(d <= tol) {
                    eprintln!("conv_grad: {name} left out for {}: off by {d:.1e}", key);
                    off.push((*name, d));
                    continue;
                }
            }
        }
        ms.push((*name, took));
        if best.as_ref().is_none_or(|b| took < b.0) {
            best = Some((took, name, out));
        }
    }
    match best {
        Some((_, name, out)) => {
            CHOICES.lock().unwrap().insert(key, Choice { name, ms, bytes: bytes(name), off });
            ran(name, out)
        }
        None => {
            let out = first();
            if had_ref {
                let name = LAST.lock().unwrap()[op as usize];
                CHOICES.lock().unwrap().insert(key, Choice { name, ms, bytes: bytes(name), off });
            }
            out
        }
    }
}

fn key<B: Backend>(op: &str, x: &Shape, weight: &Shape, stride: usize, pad: usize, dtype: DType, device: &B::Device) -> String {
    let (x, w) = (x.dims::<5>(), weight.dims::<5>());
    let prec = match dtype {
        DType::F16 => " f16",
        DType::BF16 => " bf16",
        _ => "",
    };
    format!("{op} {}x{}x{}x{}x{}>{} k{} s{stride} p{pad}{prec} {device:?}", x[0], x[1], x[2], x[3], x[4], w[0], w[2])
}

fn options(stride: usize, pad: usize) -> ConvOptions<3> {
    ConvOptions::new([stride; 3], [pad; 3], [1; 3], 1)
}

#[backend_extension(Cube, Flex, Autodiff)]
pub trait ConvGrad: Backend {
    /// 3D convolution with a bias, then leaky ReLU of slope `slope` (1: no
    /// activation); `stride` and `pad` on every axis, no dilation, one group.
    fn conv3d_grad(x: FloatTensor<Self>, weight: FloatTensor<Self>, bias: FloatTensor<Self>, stride: usize, pad: usize, slope: f32) -> FloatTensor<Self> {
        let dtype = x.dtype();
        let weight = if weight.dtype() != dtype { Self::float_cast(weight, dtype.into()) } else { weight };
        let bias = if bias.dtype() != dtype { Self::float_cast(bias, dtype.into()) } else { bias };
        let y = Self::conv3d(x, weight, Some(bias), options(stride, pad));
        if slope == 1.0 {
            y
        } else {
            Self::leaky_relu(y, slope.into())
        }
    }
    /// [B, C, D, H, W] → [B, C, 2D, 2H, 2W], each voxel repeated.
    fn double3d(x: FloatTensor<Self>) -> FloatTensor<Self> {
        double_plain::<Self>(x)
    }
    /// Concatenate `[B, C1, D, H, W]` and `[B, C2, D, H, W]` along axis 1.
    fn cat3d(a: FloatTensor<Self>, b: FloatTensor<Self>) -> FloatTensor<Self> {
        Self::float_cat(vec![a, b], 1)
    }
    /// Exact polyphase specialization of `conv3d_grad(double3d(x), weight, bias, 1, 1, slope)`
    /// for `3×3×3` `Same` (`stride = 1, pad = 1`) convolutions.
    fn raise3d_grad(x: FloatTensor<Self>, weight: FloatTensor<Self>, bias: FloatTensor<Self>, slope: f32) -> FloatTensor<Self> {
        let dtype = x.dtype();
        let w_hat = poly_fold_weight_plain::<Self>(weight);
        let w_hat = if w_hat.dtype() != dtype { Self::float_cast(w_hat, dtype.into()) } else { w_hat };
        let bias = if bias.dtype() != dtype { Self::float_cast(bias, dtype.into()) } else { bias };
        let u = Self::conv3d(x, w_hat, None, options(1, 1));
        poly_phase_to_space_plain::<Self>(u, bias, slope)
    }
    /// Split-input specialization of `conv3d_grad(cat3d(a, b), weight, bias, stride, pad, slope)`.
    fn conv3d_cat_grad(
        a: FloatTensor<Self>,
        b: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        stride: usize,
        pad: usize,
        slope: f32,
    ) -> FloatTensor<Self> {
        let dtype = a.dtype();
        let weight = if weight.dtype() != dtype { Self::float_cast(weight, dtype.into()) } else { weight };
        let bias = if bias.dtype() != dtype { Self::float_cast(bias, dtype.into()) } else { bias };
        let ca = a.shape().dims::<5>()[1];
        let [co, c_tot, kd, kh, kw] = weight.shape().dims();
        let wa = Self::float_slice(weight.clone(), &[all(co), Slice::from(0..ca), all(kd), all(kh), all(kw)]);
        let wb = Self::float_slice(weight, &[all(co), Slice::from(ca..c_tot), all(kd), all(kh), all(kw)]);
        let ya = Self::conv3d(a, wa, Some(bias), options(stride, pad));
        let yb = Self::conv3d(b, wb, None, options(stride, pad));
        let y = Self::float_add(ya, yb);
        if slope == 1.0 { y } else { Self::leaky_relu(y, slope.into()) }
    }
    /// Fused 5D BatchNorm (training stats + running EMA update) + LeakyReLU (`slope == 1.0`: none).
    #[allow(clippy::too_many_arguments)]
    fn bn3d_train_act(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        old_rm: FloatTensor<Self>,
        old_rv: FloatTensor<Self>,
        eps: f32,
        momentum: f32,
        slope: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let (mean, inv_std, new_rm, new_rv) = bn_train_stats_plain::<Self>(x.clone(), old_rm, old_rv, eps, momentum);
        let out = bn_fwd_act_plain::<Self>(x, gamma, beta, mean, inv_std, slope);
        (out, new_rm, new_rv)
    }
    /// Fused 5D BatchNorm (inference / frozen stats) + LeakyReLU (`slope == 1.0`: none).
    fn bn3d_eval_act(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        mean: FloatTensor<Self>,
        var: FloatTensor<Self>,
        eps: f32,
        slope: f32,
    ) -> FloatTensor<Self> {
        let var_f32 = if var.dtype() != DType::F32 { Self::float_cast(var, FloatDType::F32) } else { var };
        let inv_std = Self::float_recip(Self::float_sqrt(Self::float_add_scalar(var_f32, eps.into())));
        bn_fwd_act_plain::<Self>(x, gamma, beta, mean, inv_std, slope)
    }
    /// Native 3D real-to-complex GPU spectral filter `F^{-1}(mask_sym * F(x))` with exact analytic backward.
    fn rfft3_cut(x: FloatTensor<Self>, mask: FloatTensor<Self>) -> FloatTensor<Self> {
        let _ = (x, mask);
        unreachable!("rfft3_cut only dispatched on Cube/Autodiff<Cube>")
    }
    /// Native 3D real-to-complex GPU weighted spectral L2 sum `sum(w_sym * |F(e)|^2)` with exact analytic backward.
    fn rfft3_spectral_l2(e: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self> {
        let _ = (e, w);
        unreachable!("rfft3_spectral_l2 only dispatched on Cube/Autodiff<Cube>")
    }
}

/// Without gradients (the refill's guess, applying the network, the check
/// by place) the same forms as in training: the trait's defaults would be
/// Burn's direct convolution and separate activation and doubling, two to
/// three times slower on a 5080.
impl ConvGrad for Cube {
    fn conv3d_grad(x: FloatTensor<Self>, weight: FloatTensor<Self>, bias: FloatTensor<Self>, stride: usize, pad: usize, slope: f32) -> FloatTensor<Self> {
        use burn::backend::ops::FloatTensorOps;
        let dtype = x.dtype();
        let weight = if weight.dtype() != dtype { Self::float_cast(weight, dtype.into()) } else { weight };
        let bias = if bias.dtype() != dtype { Self::float_cast(bias, dtype.into()) } else { bias };
        let y = forward::<Self>(x, weight, bias, stride, pad);
        if slope == 1.0 {
            y
        } else {
            <Self as Algo>::leaky(y, slope)
        }
    }
    fn double3d(x: FloatTensor<Self>) -> FloatTensor<Self> {
        <Self as Algo>::double(x)
    }
    fn cat3d(a: FloatTensor<Self>, b: FloatTensor<Self>) -> FloatTensor<Self> {
        <Self as Algo>::cat_channels(a, b)
    }
    fn raise3d_grad(x: FloatTensor<Self>, weight: FloatTensor<Self>, bias: FloatTensor<Self>, slope: f32) -> FloatTensor<Self> {
        use burn::backend::ops::FloatTensorOps;
        let dtype = x.dtype();
        let w_hat = <Self as Algo>::poly_fold_weight(weight);
        let w_hat = if w_hat.dtype() != dtype { Self::float_cast(w_hat, dtype.into()) } else { w_hat };
        let bias = if bias.dtype() != dtype { Self::float_cast(bias, dtype.into()) } else { bias };
        let u = forward_opt::<Self>(x, w_hat, None, 1, 1);
        <Self as Algo>::poly_phase_to_space(u, bias, slope)
    }
    fn conv3d_cat_grad(
        a: FloatTensor<Self>,
        b: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        stride: usize,
        pad: usize,
        slope: f32,
    ) -> FloatTensor<Self> {
        use burn::backend::ops::FloatTensorOps;
        let dtype = a.dtype();
        let weight = if weight.dtype() != dtype { Self::float_cast(weight, dtype.into()) } else { weight };
        let bias = if bias.dtype() != dtype { Self::float_cast(bias, dtype.into()) } else { bias };
        let ca = a.shape().dims::<5>()[1];
        let [co, c_tot, kd, kh, kw] = weight.shape().dims();
        let wa = Self::float_slice(weight.clone(), &[all(co), Slice::from(0..ca), all(kd), all(kh), all(kw)]);
        let wb = Self::float_slice(weight, &[all(co), Slice::from(ca..c_tot), all(kd), all(kh), all(kw)]);
        let ya = forward_opt::<Self>(a, wa, Some(bias), stride, pad);
        let yb = forward_opt::<Self>(b, wb, None, stride, pad);
        <Self as Algo>::add_leaky(ya, yb, slope)
    }
    fn bn3d_train_act(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        old_rm: FloatTensor<Self>,
        old_rv: FloatTensor<Self>,
        eps: f32,
        momentum: f32,
        slope: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let (mean, inv_std, new_rm, new_rv) = <Self as Algo>::bn_train_stats(x.clone(), old_rm, old_rv, eps, momentum);
        let out = <Self as Algo>::bn_fwd_act(x, gamma, beta, mean, inv_std, slope);
        (out, new_rm, new_rv)
    }
    fn bn3d_eval_act(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        mean: FloatTensor<Self>,
        var: FloatTensor<Self>,
        eps: f32,
        slope: f32,
    ) -> FloatTensor<Self> {
        use burn::backend::ops::FloatTensorOps;
        let var_f32 = if var.dtype() != DType::F32 { Self::float_cast(var, FloatDType::F32) } else { var };
        let inv_std = Self::float_recip(Self::float_sqrt(Self::float_add_scalar(var_f32, eps.into())));
        <Self as Algo>::bn_fwd_act(x, gamma, beta, mean, inv_std, slope)
    }
    fn rfft3_cut(x: FloatTensor<Self>, mask: FloatTensor<Self>) -> FloatTensor<Self> {
        <Self as Algo>::rfft3_cut_cube(x, mask)
    }
    fn rfft3_spectral_l2(e: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self> {
        <Self as Algo>::rfft3_l2_fwd_cube(e, w, false).0
    }
}
impl ConvGrad for Flex {}

impl<B: Algo, C: CheckpointStrategy> ConvGrad for Autodiff<B, C> {
    fn conv3d_grad(x: FloatTensor<Self>, weight: FloatTensor<Self>, bias: FloatTensor<Self>, stride: usize, pad: usize, slope: f32) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct Conv3dGrad;

        impl<B: Algo> Backward<B, 3> for Conv3dGrad {
            /// Input, cast weight, the output where it was activated, the bias's
            /// shape, master weight/bias dtypes, stride, padding and slope.
            type State = (FloatTensor<B>, FloatTensor<B>, Option<FloatTensor<B>>, Shape, DType, DType, usize, usize, f32);

            fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node_x, node_weight, node_bias] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let (x, weight, out, bias_shape, w_dtype, b_dtype, stride, pad, slope) = ops.state;
                let x_dtype = x.dtype();
                let grad = if grad.dtype() != x_dtype { B::float_cast(grad, x_dtype.into()) } else { grad };
                let grad = match out {
                    Some(out) => B::leaky_grad(out, grad, slope),
                    None => grad,
                };
                if let Some(node) = node_x {
                    grads.register::<B>(node.id, x_grad::<B>(x.clone(), weight.clone(), grad.clone(), stride, pad));
                }
                if let Some(node) = node_weight {
                    let wg = weight_grad::<B>(x, weight.shape(), grad.clone(), stride, pad);
                    let wg = if wg.dtype() != w_dtype { B::float_cast(wg, w_dtype.into()) } else { wg };
                    grads.register::<B>(node.id, wg);
                }
                if let Some(node) = node_bias {
                    let bg = B::bias_grad(grad, bias_shape);
                    let bg = if bg.dtype() != b_dtype { B::float_cast(bg, b_dtype.into()) } else { bg };
                    grads.register::<B>(node.id, bg);
                }
            }
        }

        let act = |y: FloatTensor<B>| if slope == 1.0 { y } else { B::leaky(y, slope) };
        match Conv3dGrad.prepare::<C>([x.node(), weight.node(), bias.node()]).compute_bound().stateful() {
            OpsKind::Tracked(prep) => {
                let (xp, wp, bp) = (x.primitive().clone(), weight.primitive().clone(), bias.primitive().clone());
                let (x_dtype, w_dtype, b_dtype) = (xp.dtype(), wp.dtype(), bp.dtype());
                let bias_shape = bp.shape();
                let wp = if w_dtype != x_dtype { B::float_cast(wp, x_dtype.into()) } else { wp };
                let bp = if b_dtype != x_dtype { B::float_cast(bp, x_dtype.into()) } else { bp };
                let out = act(forward::<B>(xp.clone(), wp.clone(), bp, stride, pad));
                prep.finish((xp, wp, (slope != 1.0).then(|| out.clone()), bias_shape, w_dtype, b_dtype, stride, pad, slope), out)
            }
            OpsKind::UnTracked(prep) => {
                let (xp, wp, bp) = (x.into_primitive(), weight.into_primitive(), bias.into_primitive());
                let x_dtype = xp.dtype();
                let wp = if wp.dtype() != x_dtype { B::float_cast(wp, x_dtype.into()) } else { wp };
                let bp = if bp.dtype() != x_dtype { B::float_cast(bp, x_dtype.into()) } else { bp };
                prep.finish(act(forward::<B>(xp, wp, bp, stride, pad)))
            }
        }
    }

    fn double3d(x: FloatTensor<Self>) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct Double3d;

        impl<B: Algo> Backward<B, 1> for Double3d {
            type State = ();

            fn backward(self, ops: Ops<Self::State, 1>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                if let Some(node) = node {
                    grads.register::<B>(node.id, B::halve(grad));
                }
            }
        }

        match Double3d.prepare::<C>([x.node()]).compute_bound().stateful() {
            OpsKind::Tracked(prep) => {
                let out = B::double(x.primitive().clone());
                prep.finish((), out)
            }
            OpsKind::UnTracked(prep) => prep.finish(B::double(x.into_primitive())),
        }
    }

    fn cat3d(a: FloatTensor<Self>, b: FloatTensor<Self>) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct Cat3d;

        impl<B: Algo> Backward<B, 2> for Cat3d {
            type State = usize;

            fn backward(self, ops: Ops<Self::State, 2>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node_a, node_b] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let (ga, gb) = B::split_channels(grad, ops.state);
                if let Some(node) = node_a {
                    grads.register::<B>(node.id, ga);
                }
                if let Some(node) = node_b {
                    grads.register::<B>(node.id, gb);
                }
            }
        }

        let c1 = a.shape().dims::<5>()[1];
        match Cat3d.prepare::<C>([a.node(), b.node()]).compute_bound().stateful() {
            OpsKind::Tracked(prep) => {
                let out = B::cat_channels(a.primitive().clone(), b.primitive().clone());
                prep.finish(c1, out)
            }
            OpsKind::UnTracked(prep) => prep.finish(B::cat_channels(a.into_primitive(), b.into_primitive())),
        }
    }

    fn raise3d_grad(x: FloatTensor<Self>, weight: FloatTensor<Self>, bias: FloatTensor<Self>, slope: f32) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct Raise3dGrad;

        impl<B: Algo> Backward<B, 3> for Raise3dGrad {
            type State = (FloatTensor<B>, FloatTensor<B>, Option<FloatTensor<B>>, Shape, DType, DType, f32);

            fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node_x, node_weight, node_bias] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let (x, w_hat, out, bias_shape, w_dtype, b_dtype, slope) = ops.state;
                let x_dtype = x.dtype();
                let grad = if grad.dtype() != x_dtype { B::float_cast(grad, x_dtype.into()) } else { grad };
                let gu = B::poly_space_to_phase_grad(out, grad, slope);
                if let Some(node) = node_x {
                    grads.register::<B>(node.id, x_grad::<B>(x.clone(), w_hat.clone(), gu.clone(), 1, 1));
                }
                if let Some(node) = node_weight {
                    let dw_hat = weight_grad::<B>(x, w_hat.shape(), gu.clone(), 1, 1);
                    let dw = B::poly_unfold_weight_grad(dw_hat);
                    let dw = if dw.dtype() != w_dtype { B::float_cast(dw, w_dtype.into()) } else { dw };
                    grads.register::<B>(node.id, dw);
                }
                if let Some(node) = node_bias {
                    let co = bias_shape.num_elements();
                    let bg8 = B::bias_grad(gu, Shape::new([8 * co, 1, 1, 1]));
                    let bg = B::float_reshape(B::float_sum_dim(B::float_reshape(bg8, Shape::new([8, co])), 0), bias_shape);
                    let bg = if bg.dtype() != b_dtype { B::float_cast(bg, b_dtype.into()) } else { bg };
                    grads.register::<B>(node.id, bg);
                }
            }
        }

        match Raise3dGrad.prepare::<C>([x.node(), weight.node(), bias.node()]).compute_bound().stateful() {
            OpsKind::Tracked(prep) => {
                let (xp, wp, bp) = (x.primitive().clone(), weight.primitive().clone(), bias.primitive().clone());
                let (x_dtype, w_dtype, b_dtype) = (xp.dtype(), wp.dtype(), bp.dtype());
                let bias_shape = bp.shape();
                let w_hat = B::poly_fold_weight(wp);
                let w_hat = if w_hat.dtype() != x_dtype { B::float_cast(w_hat, x_dtype.into()) } else { w_hat };
                let bp = if b_dtype != x_dtype { B::float_cast(bp, x_dtype.into()) } else { bp };
                let u = forward_opt::<B>(xp.clone(), w_hat.clone(), None, 1, 1);
                let out = B::poly_phase_to_space(u, bp, slope);
                prep.finish((xp, w_hat, (slope != 1.0).then(|| out.clone()), bias_shape, w_dtype, b_dtype, slope), out)
            }
            OpsKind::UnTracked(prep) => {
                let (xp, wp, bp) = (x.into_primitive(), weight.into_primitive(), bias.into_primitive());
                let x_dtype = xp.dtype();
                let w_hat = B::poly_fold_weight(wp);
                let w_hat = if w_hat.dtype() != x_dtype { B::float_cast(w_hat, x_dtype.into()) } else { w_hat };
                let bp = if bp.dtype() != x_dtype { B::float_cast(bp, x_dtype.into()) } else { bp };
                let u = forward_opt::<B>(xp, w_hat, None, 1, 1);
                prep.finish(B::poly_phase_to_space(u, bp, slope))
            }
        }
    }

    fn conv3d_cat_grad(
        a: FloatTensor<Self>,
        b: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        stride: usize,
        pad: usize,
        slope: f32,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct Conv3dCatGrad;

        impl<B: Algo> Backward<B, 4> for Conv3dCatGrad {
            type State = (
                FloatTensor<B>,
                FloatTensor<B>,
                FloatTensor<B>,
                FloatTensor<B>,
                Option<FloatTensor<B>>,
                Shape,
                DType,
                DType,
                usize,
                usize,
                f32,
            );

            fn backward(self, ops: Ops<Self::State, 4>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node_a, node_b, node_weight, node_bias] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let (a, b, wa, wb, out, bias_shape, w_dtype, b_dtype, stride, pad, slope) = ops.state;
                let x_dtype = a.dtype();
                let grad = if grad.dtype() != x_dtype { B::float_cast(grad, x_dtype.into()) } else { grad };
                let grad = match out {
                    Some(out) => B::leaky_grad(out, grad, slope),
                    None => grad,
                };
                if let Some(node) = node_a {
                    grads.register::<B>(node.id, x_grad::<B>(a.clone(), wa.clone(), grad.clone(), stride, pad));
                }
                if let Some(node) = node_b {
                    grads.register::<B>(node.id, x_grad::<B>(b.clone(), wb.clone(), grad.clone(), stride, pad));
                }
                if let Some(node) = node_weight {
                    let dwa = weight_grad::<B>(a, wa.shape(), grad.clone(), stride, pad);
                    let dwb = weight_grad::<B>(b, wb.shape(), grad.clone(), stride, pad);
                    let dw = B::float_cat(vec![dwa, dwb], 1);
                    let dw = if dw.dtype() != w_dtype { B::float_cast(dw, w_dtype.into()) } else { dw };
                    grads.register::<B>(node.id, dw);
                }
                if let Some(node) = node_bias {
                    let bg = B::bias_grad(grad, bias_shape);
                    let bg = if bg.dtype() != b_dtype { B::float_cast(bg, b_dtype.into()) } else { bg };
                    grads.register::<B>(node.id, bg);
                }
            }
        }

        match Conv3dCatGrad
            .prepare::<C>([a.node(), b.node(), weight.node(), bias.node()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let (ap, bp_in, wp, bias_p) = (
                    a.primitive().clone(),
                    b.primitive().clone(),
                    weight.primitive().clone(),
                    bias.primitive().clone(),
                );
                let (x_dtype, w_dtype, b_dtype) = (ap.dtype(), wp.dtype(), bias_p.dtype());
                let bias_shape = bias_p.shape();
                let wp = if w_dtype != x_dtype { B::float_cast(wp, x_dtype.into()) } else { wp };
                let bias_p = if b_dtype != x_dtype { B::float_cast(bias_p, x_dtype.into()) } else { bias_p };
                let ca = ap.shape().dims::<5>()[1];
                let [co, c_tot, kd, kh, kw] = wp.shape().dims();
                let wa = B::float_slice(wp.clone(), &[all(co), Slice::from(0..ca), all(kd), all(kh), all(kw)]);
                let wb = B::float_slice(wp, &[all(co), Slice::from(ca..c_tot), all(kd), all(kh), all(kw)]);
                let ya = forward_opt::<B>(ap.clone(), wa.clone(), Some(bias_p), stride, pad);
                let yb = forward_opt::<B>(bp_in.clone(), wb.clone(), None, stride, pad);
                let out = B::add_leaky(ya, yb, slope);
                prep.finish(
                    (ap, bp_in, wa, wb, (slope != 1.0).then(|| out.clone()), bias_shape, w_dtype, b_dtype, stride, pad, slope),
                    out,
                )
            }
            OpsKind::UnTracked(prep) => {
                let (ap, bp_in, wp, bias_p) = (
                    a.into_primitive(),
                    b.into_primitive(),
                    weight.into_primitive(),
                    bias.into_primitive(),
                );
                let x_dtype = ap.dtype();
                let wp = if wp.dtype() != x_dtype { B::float_cast(wp, x_dtype.into()) } else { wp };
                let bias_p = if bias_p.dtype() != x_dtype { B::float_cast(bias_p, x_dtype.into()) } else { bias_p };
                let ca = ap.shape().dims::<5>()[1];
                let [co, c_tot, kd, kh, kw] = wp.shape().dims();
                let wa = B::float_slice(wp.clone(), &[all(co), Slice::from(0..ca), all(kd), all(kh), all(kw)]);
                let wb = B::float_slice(wp, &[all(co), Slice::from(ca..c_tot), all(kd), all(kh), all(kw)]);
                let ya = forward_opt::<B>(ap, wa, Some(bias_p), stride, pad);
                let yb = forward_opt::<B>(bp_in, wb, None, stride, pad);
                prep.finish(B::add_leaky(ya, yb, slope))
            }
        }
    }

    fn bn3d_train_act(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        old_rm: FloatTensor<Self>,
        old_rv: FloatTensor<Self>,
        eps: f32,
        momentum: f32,
        slope: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        #[derive(Debug)]
        struct Bn3dActGrad;

        impl<B: Algo> Backward<B, 3> for Bn3dActGrad {
            /// `(x, gamma, beta, mean, inv_std, g_dtype, b_dtype, slope, is_train)`.
            type State = (FloatTensor<B>, FloatTensor<B>, FloatTensor<B>, FloatTensor<B>, FloatTensor<B>, DType, DType, f32, bool);

            fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node_x, node_gamma, node_beta] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let (x, gamma, beta, mean, inv_std, g_dtype, b_dtype, slope, is_train) = ops.state;
                let x_dtype = x.dtype();
                let grad = if grad.dtype() != x_dtype { B::float_cast(grad, x_dtype.into()) } else { grad };
                let (dx, dgamma, dbeta) = B::bn_bwd_act(x, gamma, beta, mean, inv_std, grad, slope, is_train, node_x.is_some());
                if let (Some(node), Some(dx)) = (node_x, dx) {
                    grads.register::<B>(node.id, dx);
                }
                if let Some(node) = node_gamma {
                    let dg = if dgamma.dtype() != g_dtype { B::float_cast(dgamma, g_dtype.into()) } else { dgamma };
                    grads.register::<B>(node.id, dg);
                }
                if let Some(node) = node_beta {
                    let db = if dbeta.dtype() != b_dtype { B::float_cast(dbeta, b_dtype.into()) } else { dbeta };
                    grads.register::<B>(node.id, db);
                }
            }
        }

        let rm_p = old_rm.into_primitive();
        let rv_p = old_rv.into_primitive();
        match Bn3dActGrad.prepare::<C>([x.node(), gamma.node(), beta.node()]).compute_bound().stateful() {
            OpsKind::Tracked(prep) => {
                let (xp, gp, bp) = (x.primitive().clone(), gamma.primitive().clone(), beta.primitive().clone());
                let (g_dtype, b_dtype) = (gp.dtype(), bp.dtype());
                let (mean, inv_std, new_rm, new_rv) = B::bn_train_stats(xp.clone(), rm_p, rv_p, eps, momentum);
                let out = B::bn_fwd_act(xp.clone(), gp.clone(), bp.clone(), mean.clone(), inv_std.clone(), slope);
                let out = prep.finish((xp, gp, bp, mean, inv_std, g_dtype, b_dtype, slope, true), out);
                (out, Self::from_inner(new_rm), Self::from_inner(new_rv))
            }
            OpsKind::UnTracked(prep) => {
                let (xp, gp, bp) = (x.into_primitive(), gamma.into_primitive(), beta.into_primitive());
                let (mean, inv_std, new_rm, new_rv) = B::bn_train_stats(xp.clone(), rm_p, rv_p, eps, momentum);
                let out = B::bn_fwd_act(xp, gp, bp, mean, inv_std, slope);
                (prep.finish(out), Self::from_inner(new_rm), Self::from_inner(new_rv))
            }
        }
    }

    fn bn3d_eval_act(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        mean: FloatTensor<Self>,
        var: FloatTensor<Self>,
        eps: f32,
        slope: f32,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct Bn3dEvalActGrad;

        impl<B: Algo> Backward<B, 3> for Bn3dEvalActGrad {
            type State = (FloatTensor<B>, FloatTensor<B>, FloatTensor<B>, FloatTensor<B>, FloatTensor<B>, DType, DType, f32);

            fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node_x, node_gamma, node_beta] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let (x, gamma, beta, mean, inv_std, g_dtype, b_dtype, slope) = ops.state;
                let x_dtype = x.dtype();
                let grad = if grad.dtype() != x_dtype { B::float_cast(grad, x_dtype.into()) } else { grad };
                let (dx, dgamma, dbeta) = B::bn_bwd_act(x, gamma, beta, mean, inv_std, grad, slope, false, node_x.is_some());
                if let (Some(node), Some(dx)) = (node_x, dx) {
                    grads.register::<B>(node.id, dx);
                }
                if let Some(node) = node_gamma {
                    let dg = if dgamma.dtype() != g_dtype { B::float_cast(dgamma, g_dtype.into()) } else { dgamma };
                    grads.register::<B>(node.id, dg);
                }
                if let Some(node) = node_beta {
                    let db = if dbeta.dtype() != b_dtype { B::float_cast(dbeta, b_dtype.into()) } else { dbeta };
                    grads.register::<B>(node.id, db);
                }
            }
        }

        let mean_p = mean.into_primitive();
        let var_p = var.into_primitive();
        let var_f32 = if var_p.dtype() != DType::F32 { B::float_cast(var_p, FloatDType::F32) } else { var_p };
        let inv_std = B::float_recip(B::float_sqrt(B::float_add_scalar(var_f32, eps.into())));
        match Bn3dEvalActGrad.prepare::<C>([x.node(), gamma.node(), beta.node()]).compute_bound().stateful() {
            OpsKind::Tracked(prep) => {
                let (xp, gp, bp) = (x.primitive().clone(), gamma.primitive().clone(), beta.primitive().clone());
                let (g_dtype, b_dtype) = (gp.dtype(), bp.dtype());
                let out = B::bn_fwd_act(xp.clone(), gp.clone(), bp.clone(), mean_p.clone(), inv_std.clone(), slope);
                prep.finish((xp, gp, bp, mean_p, inv_std, g_dtype, b_dtype, slope), out)
            }
            OpsKind::UnTracked(prep) => {
                let (xp, gp, bp) = (x.into_primitive(), gamma.into_primitive(), beta.into_primitive());
                prep.finish(B::bn_fwd_act(xp, gp, bp, mean_p, inv_std, slope))
            }
        }
    }

    fn rfft3_cut(x: FloatTensor<Self>, mask: FloatTensor<Self>) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct Rfft3CutGrad;

        impl<B: Algo> Backward<B, 1> for Rfft3CutGrad {
            type State = FloatTensor<B>;

            fn backward(self, ops: Ops<Self::State, 1>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node_x] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                if let Some(node) = node_x {
                    grads.register::<B>(node.id, B::rfft3_cut_cube(grad, ops.state));
                }
            }
        }

        let mask_p = mask.into_primitive();
        match Rfft3CutGrad.prepare::<C>([x.node()]).compute_bound().stateful() {
            OpsKind::Tracked(prep) => {
                let xp = x.primitive().clone();
                let out = B::rfft3_cut_cube(xp, mask_p.clone());
                prep.finish(mask_p, out)
            }
            OpsKind::UnTracked(prep) => {
                let xp = x.into_primitive();
                prep.finish(B::rfft3_cut_cube(xp, mask_p))
            }
        }
    }

    fn rfft3_spectral_l2(e: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct Rfft3L2Grad;

        impl<B: Algo> Backward<B, 1> for Rfft3L2Grad {
            type State = (FloatTensor<B>, FloatTensor<B>, usize);

            fn backward(self, ops: Ops<Self::State, 1>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node_e] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let (gre, gim, w_len) = ops.state;
                if let Some(node) = node_e {
                    grads.register::<B>(node.id, B::rfft3_l2_bwd_cube(gre, gim, grad, w_len));
                }
            }
        }

        let w_p = w.into_primitive();
        match Rfft3L2Grad.prepare::<C>([e.node()]).compute_bound().stateful() {
            OpsKind::Tracked(prep) => {
                let ep = e.primitive().clone();
                let w_len = ep.shape().dims::<4>()[3];
                let (energy, saved) = B::rfft3_l2_fwd_cube(ep, w_p, true);
                let (gre, gim) = saved.expect("saved half-spectrum gradients");
                prep.finish((gre, gim, w_len), energy)
            }
            OpsKind::UnTracked(prep) => {
                let ep = e.into_primitive();
                let (energy, _) = B::rfft3_l2_fwd_cube(ep, w_p, false);
                prep.finish(energy)
            }
        }
    }
}

fn all(n: usize) -> Slice {
    Slice::from(0..n)
}

/// The convolution of a training step, with optional bias.
fn forward_opt<B: Algo>(x: FloatTensor<B>, weight: FloatTensor<B>, bias: Option<FloatTensor<B>>, stride: usize, pad: usize) -> FloatTensor<B> {
    let (device, dtype) = (x.device(), x.dtype());
    let tol = tol_for(dtype);
    let (xs, ws) = (x.shape(), weight.shape());
    let op_tag = if bias.is_some() { "fwd" } else { "fwd0" };
    let k = key::<B>(op_tag, &xs, &ws, stride, pad, dtype, &device);
    let n_forms = 1 + GEMM_FORMS.len();
    if needs_tune(Op::Forward, B::tunes(), n_forms, &k) {
        let dist = Distribution::Uniform(-1.0, 1.0);
        let px = B::float_random(xs.clone(), dist, &device, dtype.into());
        let pw = B::float_random(ws.clone(), dist, &device, dtype.into());
        let pb = bias.as_ref().map(|b| B::float_random(b.shape(), dist, &device, dtype.into()));
        let ref_out = (dtype != DType::F32).then(|| {
            B::conv3d(
                B::float_cast(px.clone(), FloatDType::F32),
                B::float_cast(pw.clone(), FloatDType::F32),
                pb.as_ref().map(|b| B::float_cast(b.clone(), FloatDType::F32)),
                options(stride, pad),
            )
        });
        let mut probes: Vec<Form<'_, B>> = vec![
            ("direct", Box::new(|| Some(B::conv3d(px.clone(), pw.clone(), pb.clone(), options(stride, pad))))),
        ];
        for &(name, kind) in &GEMM_FORMS {
            let (px, pw, pb) = (px.clone(), pw.clone(), pb.clone());
            probes.push((name, Box::new(move || B::gemm_forward_kind(px.clone(), pw.clone(), pb.clone(), options(stride, pad), kind))));
        }
        let _ = pick_against::<B>(Op::Forward, true, tol, ref_out, || k.clone(), &|_| 0, &device, probes);
    }
    let mut forms: Vec<Form<'_, B>> = vec![
        ("direct", Box::new(|| Some(B::conv3d(x.clone(), weight.clone(), bias.clone(), options(stride, pad))))),
    ];
    for &(name, kind) in &GEMM_FORMS {
        let (x, weight, bias) = (x.clone(), weight.clone(), bias.clone());
        forms.push((name, Box::new(move || B::gemm_forward_kind(x.clone(), weight.clone(), bias.clone(), options(stride, pad), kind))));
    }
    pick::<B>(Op::Forward, B::tunes(), tol, || k, &|_| 0, &device, forms)
}

/// The convolution of a training step.
fn forward<B: Algo>(x: FloatTensor<B>, weight: FloatTensor<B>, bias: FloatTensor<B>, stride: usize, pad: usize) -> FloatTensor<B> {
    forward_opt::<B>(x, weight, Some(bias), stride, pad)
}

/// `conv3d(grad, weight turned around)`: dx[ci, v] = Σ grad[co, v + pad − k]
/// · w[co, ci, k], with the kernel flipped and as [C_in, C_out, …].
fn turned<B: Backend>(weight: FloatTensor<B>, pad: usize) -> (FloatTensor<B>, ConvOptions<3>) {
    let [_, _, kd, kh, kw] = weight.shape().dims();
    (B::float_flip(B::float_swap_dims(weight, 0, 1), &[2, 3, 4]), ConvOptions::new([1; 3], [kd - 1 - pad, kh - 1 - pad, kw - 1 - pad], [1; 3], 1))
}

fn x_grad_flip<B: Backend>(weight: FloatTensor<B>, grad: FloatTensor<B>, pad: usize) -> FloatTensor<B> {
    let (weight, options) = turned::<B>(weight, pad);
    B::conv3d(grad, weight, None, options)
}

/// The loss's gradient for the input `x` of `conv3d(x, weight)`, from the
/// gradient `grad` for its output.
fn x_grad<B: Algo>(x: FloatTensor<B>, weight: FloatTensor<B>, grad: FloatTensor<B>, stride: usize, pad: usize) -> FloatTensor<B> {
    let [_, _, kd, kh, kw] = weight.shape().dims();
    let (device, dtype) = (x.device(), x.dtype());
    let tol = tol_for(dtype);
    let (xs, ws, gs) = (x.shape(), weight.shape(), grad.shape());
    let [_, _, d, h, w] = xs.dims();
    let [_, _, od, oh, ow] = gs.dims();
    let k = key::<B>("xgrad", &xs, &ws, stride, pad, dtype, &device);
    let is_patch2 = stride == 2 && pad == 0 && kd == 2 && kh == 2 && kw == 2 && d == 2 * od && h == 2 * oh && w == 2 * ow;
    let single = !is_patch2 && (stride != 1 || pad >= kd.min(kh).min(kw));
    let n_forms = if is_patch2 { 2 } else { 1 + FLIP_GEMM_FORMS.len() + GEMM_FORMS.len() };
    if !single && needs_tune(Op::XGrad, B::tunes(), n_forms, &k) {
        let dist = Distribution::Uniform(-1.0, 1.0);
        let (pw, pg) = (
            B::float_random(ws.clone(), dist, &device, dtype.into()),
            B::float_random(gs.clone(), dist, &device, dtype.into()),
        );
        if is_patch2 {
            let px = B::float_random(xs.clone(), dist, &device, dtype.into());
            let ref_out = (dtype != DType::F32).then(|| {
                B::conv3d_x_backward(
                    B::float_cast(px.clone(), FloatDType::F32),
                    B::float_cast(pw.clone(), FloatDType::F32),
                    B::float_cast(pg.clone(), FloatDType::F32),
                    options(stride, pad),
                )
            });
            let probes: Vec<Form<'_, B>> = vec![
                ("burn", Box::new(|| Some(B::conv3d_x_backward(px.clone(), pw.clone(), pg.clone(), options(stride, pad))))),
                ("patch", Box::new(|| B::patch2_x_grad(pg.clone(), pw.clone(), xs.clone()))),
            ];
            let _ = pick_against::<B>(Op::XGrad, true, tol, ref_out, || k.clone(), &|_| 0, &device, probes);
        } else {
            let ref_out = (dtype != DType::F32).then(|| {
                x_grad_flip::<B>(
                    B::float_cast(pw.clone(), FloatDType::F32),
                    B::float_cast(pg.clone(), FloatDType::F32),
                    pad,
                )
            });
            let mut probes: Vec<Form<'_, B>> = vec![
                ("flip", Box::new(|| Some(x_grad_flip::<B>(pw.clone(), pg.clone(), pad)))),
            ];
            for &(name, kind) in &FLIP_GEMM_FORMS {
                let (pw, pg) = (pw.clone(), pg.clone());
                probes.push((
                    name,
                    Box::new(move || {
                        let (w, opts) = turned::<B>(pw.clone(), pad);
                        B::gemm_forward_kind(pg.clone(), w, None, opts, kind)
                    }),
                ));
            }
            for &(name, kind) in &GEMM_FORMS {
                let (pw, pg, xs) = (pw.clone(), pg.clone(), xs.clone());
                probes.push((name, Box::new(move || B::gemm_x_grad_kind(pg.clone(), pw.clone(), xs.clone(), options(stride, pad), kind))));
            }
            let _ = pick_against::<B>(Op::XGrad, true, tol, ref_out, || k.clone(), &|_| 0, &device, probes);
        }
    }
    let forms: Vec<Form<'_, B>> = if is_patch2 {
        vec![
            ("burn", Box::new(|| Some(B::conv3d_x_backward(x.clone(), weight.clone(), grad.clone(), options(stride, pad))))),
            ("patch", Box::new(|| B::patch2_x_grad(grad.clone(), weight.clone(), xs.clone()))),
        ]
    } else if single {
        vec![("burn", Box::new(|| Some(B::conv3d_x_backward(x.clone(), weight.clone(), grad.clone(), options(stride, pad)))))]
    } else {
        let mut list: Vec<Form<'_, B>> = vec![
            ("flip", Box::new(|| Some(x_grad_flip::<B>(weight.clone(), grad.clone(), pad)))),
        ];
        for &(name, kind) in &FLIP_GEMM_FORMS {
            let (weight, grad) = (weight.clone(), grad.clone());
            list.push((
                name,
                Box::new(move || {
                    let (weight, opts) = turned::<B>(weight.clone(), pad);
                    B::gemm_forward_kind(grad.clone(), weight, None, opts, kind)
                }),
            ));
        }
        for &(name, kind) in &GEMM_FORMS {
            let (weight, grad, xs) = (weight.clone(), grad.clone(), xs.clone());
            list.push((name, Box::new(move || B::gemm_x_grad_kind(grad.clone(), weight.clone(), xs.clone(), options(stride, pad), kind))));
        }
        list
    };
    pick::<B>(Op::XGrad, B::tunes(), tol, || k, &|_| 0, &device, forms)
}

/// Bytes the grouped form takes beside its inputs: the image and the
/// filters, each once more inside the convolution.
fn grouped_bytes(x: &Shape, grad: &Shape, kd: usize, elem: usize) -> usize {
    let (x, g) = (x.dims::<5>(), grad.dims::<5>());
    2 * elem * (kd * x[0] * x[1] * g[2] * x[3] * x[4] + g.iter().product::<usize>())
}

/// Bytes of the columns of one depth slice of the output, and of a slab.
fn tile_plan(x: &Shape, grad: &Shape, taps: usize, elem: usize, budget: usize) -> (usize, usize) {
    let (x, g) = (x.dims::<5>(), grad.dims::<5>());
    let slice = (elem * x[0] * taps * x[1] * g[3] * g[4]).max(1);
    let slabs = (budget / slice).clamp(1, g[2]);
    (slabs, slabs * slice)
}

/// The loss's gradient for the weight (of shape `shape`) of `conv3d(x, weight)`.
/// Accumulates and returns in `DType::F32` even when `x` and `grad` are `DType::F16`.
fn weight_grad<B: Algo>(x: FloatTensor<B>, shape: Shape, grad: FloatTensor<B>, stride: usize, pad: usize) -> FloatTensor<B> {
    let [_, _, kd, kh, kw] = shape.dims();
    let (device, dtype) = (x.device(), x.dtype());
    let tol = tol_for(dtype);
    let (xs, gs, elem, budget) = (x.shape(), grad.shape(), dtype.size(), tile_bytes());
    let [_, _, od, oh, ow] = gs.dims();
    let grouped_ok = od >= kd && oh >= kh && ow >= kw && grouped_bytes(&xs, &gs, kd, 4) <= 4 * budget;
    let bytes = |name: &str| match name {
        "grouped" => grouped_bytes(&xs, &gs, kd, 4),
        "tiles" => tile_plan(&xs, &gs, kd * kh * kw, elem, budget).1,
        "kernel" => 4 * xs.dims::<5>()[0] * gs.dims::<5>()[2] * shape.num_elements(),
        "tc-splitk" => (4 * xs.dims::<5>()[0] * gs.dims::<5>()[2] * shape.num_elements()).min(64usize << 20),
        _ => 0,
    };
    let k = key::<B>("wgrad", &xs, &shape, stride, pad, dtype, &device);
    let n_forms = 3 + GEMM_FORMS.len() + usize::from(grouped_ok);
    if needs_tune(Op::WeightGrad, B::tunes(), n_forms, &k) {
        let dist = Distribution::Uniform(-1.0, 1.0);
        let (px, pg) = (
            B::float_random(xs.clone(), dist, &device, dtype.into()),
            B::float_random(gs.clone(), dist, &device, dtype.into()),
        );
        let mut probes: Vec<Form<'_, B>> = vec![];
        if grouped_ok {
            probes.push(("grouped", Box::new(|| Some(weight_grad_grouped::<B>(px.clone(), shape.clone(), pg.clone(), stride, pad)))));
        }
        probes.push(("tiles", Box::new(|| Some(weight_grad_tiles::<B>(px.clone(), shape.clone(), pg.clone(), stride, pad, budget)))));
        for &(name, kind) in &GEMM_FORMS {
            let (px, pg, shape) = (px.clone(), pg.clone(), shape.clone());
            probes.push((name, Box::new(move || B::gemm_weight_grad_kind(px.clone(), pg.clone(), shape.clone(), options(stride, pad), kind))));
        }
        probes.push(("kernel", Box::new(|| B::kernel_weight_grad(px.clone(), pg.clone(), shape.clone(), stride, pad))));
        probes.push(("tc-splitk", Box::new(|| B::cmma_weight_grad(px.clone(), pg.clone(), shape.clone(), stride, pad))));
        let _ = pick::<B>(Op::WeightGrad, true, tol, || k.clone(), &bytes, &device, probes);
    }
    let mut forms: Vec<Form<'_, B>> = vec![];
    if grouped_ok {
        forms.push(("grouped", Box::new(|| Some(weight_grad_grouped::<B>(x.clone(), shape.clone(), grad.clone(), stride, pad)))));
    }
    forms.push(("tiles", Box::new(|| Some(weight_grad_tiles::<B>(x.clone(), shape.clone(), grad.clone(), stride, pad, budget)))));
    for &(name, kind) in &GEMM_FORMS {
        let (x, grad, shape) = (x.clone(), grad.clone(), shape.clone());
        forms.push((name, Box::new(move || B::gemm_weight_grad_kind(x.clone(), grad.clone(), shape.clone(), options(stride, pad), kind))));
    }
    forms.push(("kernel", Box::new(|| B::kernel_weight_grad(x.clone(), grad.clone(), shape.clone(), stride, pad))));
    forms.push(("tc-splitk", Box::new(|| B::cmma_weight_grad(x.clone(), grad.clone(), shape.clone(), stride, pad))));
    pick::<B>(Op::WeightGrad, B::tunes(), tol, || k, &bytes, &device, forms)
}

/// Output positions in `lo..hi` whose tap `k` reads inside an input of
/// length `len` (position o reads s·o + k − p): the first and the last.
fn inside(k: usize, len: usize, stride: usize, pad: usize, lo: usize, hi: usize) -> Option<(usize, usize)> {
    if pad + len <= k || hi == 0 {
        return None;
    }
    let first = pad.saturating_sub(k).div_ceil(stride).max(lo);
    let last = ((len + pad - 1 - k) / stride).min(hi - 1);
    (first <= last).then_some((first, last))
}

/// The weight gradient as a 2D convolution with the depth axis in its groups.
fn weight_grad_grouped<B: Backend>(x: FloatTensor<B>, shape: Shape, grad: FloatTensor<B>, stride: usize, pad: usize) -> FloatTensor<B> {
    let x = if x.dtype() != DType::F32 { B::float_cast(x, FloatDType::F32) } else { x };
    let grad = if grad.dtype() != DType::F32 { B::float_cast(grad, FloatDType::F32) } else { grad };
    let [n, ci, d, h, w] = x.shape().dims();
    let [_, co, od, oh, ow] = grad.shape().dims();
    let [_, _, kd, kh, kw] = shape.dims();
    let (device, dtype) = (x.device(), x.dtype());
    let x = B::float_permute(x, &[1, 2, 0, 3, 4]);
    let mut image = B::float_zeros(Shape::new([kd * ci, od, n, h, w]), &device, dtype.into());
    for kz in 0..kd {
        let Some((first, last)) = inside(kz, d, stride, pad, 0, od) else { continue };
        let (from, to) = (stride * first + kz - pad, stride * last + kz - pad);
        let window = B::float_slice(x.clone(), &[all(ci), Slice::new(from as isize, Some(to as isize + 1), stride as isize), all(n), all(h), all(w)]);
        image = B::float_slice_assign(image, &[Slice::from(kz * ci..(kz + 1) * ci), Slice::from(first..last + 1), all(n), all(h), all(w)], window);
    }
    let image = B::float_reshape(image, Shape::new([kd * ci, od * n, h, w]));
    let filters = B::float_reshape(B::float_permute(grad, &[2, 1, 0, 3, 4]), Shape::new([od * co, n, oh, ow]));
    let out = B::conv2d(image, filters, None, ConvOptions::new([1, 1], [pad, pad], [stride, stride], od));
    let [_, _, gh, gw] = out.shape().dims();
    let out = if gh != kh || gw != kw { B::float_slice(out, &[all(kd * ci), all(od * co), all(kh), all(kw)]) } else { out };
    let out = B::float_sum_dim(B::float_reshape(out, Shape::new([kd, ci, od, co, kh, kw])), 2);
    B::float_permute(B::float_reshape(out, Shape::new([kd, ci, co, kh, kw])), &[2, 1, 0, 3, 4])
}

/// The weight gradient as batched matrix products per depth slice of the
/// output, using a single CubeCL im2col kernel per slab when available.
fn weight_grad_tiles<B: Algo>(x: FloatTensor<B>, shape: Shape, grad: FloatTensor<B>, stride: usize, pad: usize, budget: usize) -> FloatTensor<B> {
    if let Some(out) = B::tiles_weight_grad(x.clone(), shape.clone(), grad.clone(), stride, pad, budget) {
        return out;
    }
    let x = if x.dtype() != DType::F32 { B::float_cast(x, FloatDType::F32) } else { x };
    let grad = if grad.dtype() != DType::F32 { B::float_cast(grad, FloatDType::F32) } else { grad };
    let [n, ci, d, h, w] = x.shape().dims();
    let [_, co, od, oh, ow] = grad.shape().dims();
    let [_, _, kd, kh, kw] = shape.dims();
    let (device, dtype) = (x.device(), x.dtype());
    let taps = kd * kh * kw;
    let (slabs, _) = tile_plan(&x.shape(), &grad.shape(), taps, dtype.size(), budget);
    let x = B::float_reshape(B::float_permute(x, &[2, 0, 1, 3, 4]), Shape::new([d, n, 1, ci, h, w]));
    let grad = B::float_reshape(B::float_permute(grad, &[2, 0, 1, 3, 4]), Shape::new([od, n, co, oh * ow]));
    let step = |from: usize, to: usize| Slice::new(from as isize, Some(to as isize + 1), stride as isize);
    let mut sum: Option<FloatTensor<B>> = None;
    for z0 in (0..od).step_by(slabs) {
        let z1 = (z0 + slabs).min(od);
        let m = z1 - z0;
        let mut cols = B::float_zeros(Shape::new([m, n, taps, ci, oh, ow]), &device, dtype.into());
        for kz in 0..kd {
            let Some((fz, lz)) = inside(kz, d, stride, pad, z0, z1) else { continue };
            for ky in 0..kh {
                let Some((fy, ly)) = inside(ky, h, stride, pad, 0, oh) else { continue };
                for kx in 0..kw {
                    let Some((fx, lx)) = inside(kx, w, stride, pad, 0, ow) else { continue };
                    let tap = (kz * kh + ky) * kw + kx;
                    let at = |o: usize, k: usize| stride * o + k - pad;
                    let window = B::float_slice(x.clone(), &[step(at(fz, kz), at(lz, kz)), all(n), all(1), all(ci), step(at(fy, ky), at(ly, ky)), step(at(fx, kx), at(lx, kx))]);
                    cols = B::float_slice_assign(cols, &[Slice::from(fz - z0..lz + 1 - z0), all(n), Slice::from(tap..tap + 1), all(ci), Slice::from(fy..ly + 1), Slice::from(fx..lx + 1)], window);
                }
            }
        }
        let cols = B::float_swap_dims(B::float_reshape(cols, Shape::new([m * n, taps * ci, oh * ow])), 1, 2);
        let part = B::float_reshape(B::float_slice(grad.clone(), &[Slice::from(z0..z1), all(n), all(co), all(oh * ow)]), Shape::new([m * n, co, oh * ow]));
        let part = B::float_sum_dim(B::float_matmul(part, cols), 0);
        sum = Some(match sum {
            Some(sum) => B::float_add(sum, part),
            None => part,
        });
    }
    B::float_permute(B::float_reshape(sum.expect("an output has a depth"), Shape::new([co, kd, kh, kw, ci])), &[0, 4, 1, 2, 3])
}

/// 0: not read yet, 1: activation and doubling inside the convolution's own
/// operations, 2: as tensor operations (as they were).
static FUSED: AtomicU8 = AtomicU8::new(0);

fn fused() -> bool {
    match FUSED.load(Ordering::Relaxed) {
        0 => {
            let off = std::env::var("TMV_CONV_FUSE").is_ok_and(|v| v.trim() == "0");
            FUSED.store(if off { 2 } else { 1 }, Ordering::Relaxed);
            !off
        }
        m => m == 1,
    }
}

/// The activation and the doubling as tensor operations (`false`), for benchmarks.
pub fn set_fused(on: bool) {
    FUSED.store(if on { 1 } else { 2 }, Ordering::Relaxed);
}

/// 0: not read yet, 1: polyphase `raise3d_act` enabled (default), 2: disabled.
static POLYPHASE: AtomicU8 = AtomicU8::new(0);

/// Whether `raise3d_act` runs as an 8-phase `2×2×2` polyphase half-res conv
/// (default `true`; `TMV_CONV_POLYPHASE=0` falls back to `conv3d_act(r, double(x), slope)`).
pub fn polyphase_enabled() -> bool {
    match POLYPHASE.load(Ordering::Relaxed) {
        0 => {
            let off = std::env::var("TMV_CONV_POLYPHASE").is_ok_and(|v| v.trim() == "0");
            POLYPHASE.store(if off { 2 } else { 1 }, Ordering::Relaxed);
            !off
        }
        m => m == 1,
    }
}

/// Turn polyphase `raise3d_act` on or off, for tests and benchmarks.
pub fn set_polyphase(on: bool) {
    POLYPHASE.store(if on { 1 } else { 2 }, Ordering::Relaxed);
}

/// 0: not read yet, 1: split-input skip conv enabled, 2: disabled (default).
static SKIP_SPLIT: AtomicU8 = AtomicU8::new(0);

/// Whether `conv3d_cat_act` splits `conv([a, b])` into `conv(a) + conv(b)`
/// without materialising `cat_channels(a, b)` (`TMV_CONV_SKIP_SPLIT=1` enables;
/// default `false` because NDHWC `cat_channels` + single `2C->C` conv is faster
/// in `wgrad` on `48³` and `64³`).
pub fn skip_split_enabled() -> bool {
    match SKIP_SPLIT.load(Ordering::Relaxed) {
        0 => {
            let on = std::env::var("TMV_CONV_SKIP_SPLIT").is_ok_and(|v| v.trim() == "1");
            SKIP_SPLIT.store(if on { 1 } else { 2 }, Ordering::Relaxed);
            on
        }
        m => m == 1,
    }
}

/// Turn split-input `conv3d_cat_act` on or off, for tests and benchmarks.
pub fn set_skip_split(on: bool) {
    SKIP_SPLIT.store(if on { 1 } else { 2 }, Ordering::Relaxed);
}

/// Whether Burn's own operations run instead of this module's.
fn plain() -> bool {
    cfg!(feature = "train-fusion") || cfg!(feature = "train-tch") || stock()
}

/// `conv.forward(x)`, with this module's gradients where they apply (one
/// stride and one padding for all axes, no dilation, one group, a bias).
pub fn conv3d(conv: &Conv3d, x: Tensor<5>) -> Tensor<5> {
    conv3d_act(conv, x, 1.0)
}

/// `leaky_relu(conv.forward(x), slope)` (slope 1: no activation).
pub fn conv3d_act(conv: &Conv3d, x: Tensor<5>, slope: f32) -> Tensor<5> {
    use burn::nn::PaddingConfig3d::{Explicit, Same, Valid};
    let act = |y: Tensor<5>| if slope == 1.0 { y } else { burn::tensor::activation::leaky_relu(y, slope as f64) };
    let s = conv.stride[0];
    let pad = match conv.padding {
        Valid => Some([0; 3]),
        Explicit(a, b, c) => Some([a, b, c]),
        Same if s == 1 && conv.kernel_size.iter().all(|k| k % 2 == 1) => Some(conv.kernel_size.map(|k| (k - 1) / 2)),
        Same => None,
    };
    let p = pad.map_or(0, |p| p[0]);
    let uniform = conv.stride == [s; 3] && pad == Some([p; 3]) && conv.dilation == [1; 3] && conv.groups == 1;
    match &conv.bias {
        Some(bias) if uniform && !plain() => {
            let inside = if fused() { slope } else { 1.0 };
            let y = Tensor::from_dispatch(<Dispatch as ConvGrad>::conv3d_grad(
                x.into_dispatch(),
                conv.weight.val().into_dispatch(),
                bias.val().into_dispatch(),
                s,
                p,
                inside,
            ));
            if fused() {
                y
            } else {
                act(y)
            }
        }
        _ => act(conv.forward(x)),
    }
}

/// [B, C, D, H, W] → [B, C, 2D, 2H, 2W], each voxel repeated.
pub fn double(x: Tensor<5>) -> Tensor<5> {
    if plain() || !fused() {
        let [b, c, d, h, w] = x.dims();
        let x: Tensor<6> = x.reshape([b, c, d, h, w, 1]).repeat_dim(5, 2);
        let x: Tensor<6> = x.reshape([b, c, d, h, 1, 2 * w]).repeat_dim(4, 2);
        let x: Tensor<6> = x.reshape([b, c, d, 1, 2 * h, 2 * w]).repeat_dim(3, 2);
        return x.reshape([b, c, 2 * d, 2 * h, 2 * w]);
    }
    Tensor::from_dispatch(<Dispatch as ConvGrad>::double3d(x.into_dispatch()))
}

/// Concatenate `[B, C1, D, H, W]` and `[B, C2, D, H, W]` along axis 1,
/// keeping channels-last memory order when fused kernels are active.
pub fn cat_channels(a: Tensor<5>, b: Tensor<5>) -> Tensor<5> {
    if plain() || !fused() {
        return Tensor::cat(vec![a, b], 1);
    }
    Tensor::from_dispatch(<Dispatch as ConvGrad>::cat3d(a.into_dispatch(), b.into_dispatch()))
}

/// Exact polyphase specialization of `conv3d_act(conv, double(x), slope)` for
/// `3×3×3` `Same` (`stride = 1, pad = 1`) convolutions.
pub fn raise3d_act(conv: &Conv3d, x: Tensor<5>, slope: f32) -> Tensor<5> {
    use burn::nn::PaddingConfig3d::{Explicit, Same};
    let is_same3 = conv.kernel_size == [3, 3, 3]
        && conv.stride == [1, 1, 1]
        && matches!(conv.padding, Same | Explicit(1, 1, 1))
        && conv.dilation == [1, 1, 1]
        && conv.groups == 1;
    match &conv.bias {
        Some(bias) if is_same3 && polyphase_enabled() && fused() && !plain() => {
            Tensor::from_dispatch(<Dispatch as ConvGrad>::raise3d_grad(
                x.into_dispatch(),
                conv.weight.val().into_dispatch(),
                bias.val().into_dispatch(),
                slope,
            ))
        }
        _ => conv3d_act(conv, double(x), slope),
    }
}

/// Split-input specialization of `conv3d_act(conv, cat_channels(a, b), slope)`.
pub fn conv3d_cat_act(conv: &Conv3d, a: Tensor<5>, b: Tensor<5>, slope: f32) -> Tensor<5> {
    use burn::nn::PaddingConfig3d::{Explicit, Same, Valid};
    let s = conv.stride[0];
    let pad = match conv.padding {
        Valid => Some([0; 3]),
        Explicit(pa, pb, pc) => Some([pa, pb, pc]),
        Same if s == 1 && conv.kernel_size.iter().all(|k| k % 2 == 1) => Some(conv.kernel_size.map(|k| (k - 1) / 2)),
        Same => None,
    };
    let p = pad.map_or(0, |p| p[0]);
    let uniform = conv.stride == [s; 3] && pad == Some([p; 3]) && conv.dilation == [1; 3] && conv.groups == 1;
    match &conv.bias {
        Some(bias) if uniform && skip_split_enabled() && fused() && !plain() => {
            Tensor::from_dispatch(<Dispatch as ConvGrad>::conv3d_cat_grad(
                a.into_dispatch(),
                b.into_dispatch(),
                conv.weight.val().into_dispatch(),
                bias.val().into_dispatch(),
                s,
                p,
                slope,
            ))
        }
        _ => conv3d_act(conv, cat_channels(a, b), slope),
    }
}

thread_local! {
    static SPLIT_HALF_BN: Cell<bool> = const { Cell::new(false) };
}

/// RAII guard enabling split-half BatchNorm during training: normalizes `[0..B/2]`
/// and `[B/2..B]` independently (zero cross-half Noise2Noise correlation leakage),
/// sharing `(gamma, beta)` and pooling the two half moments (including the exact
/// between-half mean-variance term) into one running-stat update.
pub struct SplitHalfBnGuard(bool);

impl SplitHalfBnGuard {
    pub fn set(on: bool) -> Self {
        let prev = SPLIT_HALF_BN.with(|c| c.replace(on));
        SplitHalfBnGuard(prev)
    }
}

impl Drop for SplitHalfBnGuard {
    fn drop(&mut self) {
        SPLIT_HALF_BN.with(|c| c.set(self.0));
    }
}

fn split_half_bn_active() -> bool {
    SPLIT_HALF_BN.with(Cell::get)
}

/// Whether `x` `[B, D, H, W]` can run native `cubek-fft` 3D real-to-complex GPU FFT.
pub fn can_rfft3_4d(x: &Tensor<4>) -> bool {
    if cfg!(feature = "train-fusion") || cfg!(feature = "train-tch") || !fft_cube_enabled() || !kernels_enabled() {
        return false;
    }
    if !matches!(x.device().as_dispatch().clone().inner(), burn::backend::DispatchDevice::Cube(_)) || x.dtype() != DType::F32 {
        return false;
    }
    let [b, d, h, w] = x.dims();
    b > 0 && d >= 2 && h >= 2 && w >= 2 && d.is_power_of_two() && h.is_power_of_two() && w.is_power_of_two()
}

/// Native 3D GPU spectral filter `F^{-1}(mask_sym * F(x))` on `[B, D, H, W]` `f32`
/// (with exact self-adjoint analytic backward under Autodiff).
pub fn rfft3_cut(x: Tensor<4>, mask: &Tensor<4>) -> Tensor<4> {
    Tensor::from_dispatch(<Dispatch as ConvGrad>::rfft3_cut(x.into_dispatch(), mask.clone().into_dispatch()))
}

/// Native 3D GPU weighted spectral L2 sum `sum(w_sym * |F(e)|^2)` on `[B, D, H, W]` `f32`
/// (with exact analytic backward `grad_out * 2*W * irfft3_dh(w_sym * F(e))` under Autodiff).
pub fn rfft3_spectral_l2(e: Tensor<4>, w: Tensor<4>) -> Tensor<1> {
    Tensor::from_dispatch(<Dispatch as ConvGrad>::rfft3_spectral_l2(e.into_dispatch(), w.into_dispatch()))
}

/// Fused 5D BatchNorm + LeakyReLU (`slope == 1.0`: no activation) operating
/// directly on channels-last (`NDHWC`) `f16`/`bf16`/`f32` activations without
/// layout transposes or 5D `f16 <-> f32` copies; statistics and parameter
/// gradients are accumulated in `f32`.
pub fn batch_norm3d_act(bn: &BatchNorm, x: Tensor<5>, slope: f32) -> Tensor<5> {
    let split = split_half_bn_active();
    if !split && (plain() || !fused() || !kernels_enabled()) {
        let orig_dtype = x.dtype();
        let h = if orig_dtype != DType::F32 { x.cast(DType::F32) } else { x };
        let h = bn.forward(h);
        let h = if slope == 1.0 { h } else { burn::tensor::activation::leaky_relu(h, slope as f64) };
        return if orig_dtype != DType::F32 { h.cast(orig_dtype) } else { h };
    }
    let dev = x.device();
    if dev.is_autodiff() && bn.training.is_enabled() {
        let old_rm = bn.running_mean.value_sync().to_device(&dev);
        let old_rv = bn.running_var.value_sync().to_device(&dev);
        let bsz = x.dims()[0];
        if split && bsz >= 2 && bsz.is_multiple_of(2) {
            let half = bsz / 2;
            let xa = x.clone().narrow(0, 0, half);
            let xb = x.narrow(0, half, half);
            let mom = bn.momentum as f32;
            let (out_a, rm_a, rv_a) = <Dispatch as ConvGrad>::bn3d_train_act(
                xa.into_dispatch(),
                bn.gamma.val().into_dispatch(),
                bn.beta.val().into_dispatch(),
                old_rm.clone().into_dispatch(),
                old_rv.clone().into_dispatch(),
                bn.epsilon as f32,
                mom,
                slope,
            );
            let (out_b, rm_b, rv_b) = <Dispatch as ConvGrad>::bn3d_train_act(
                xb.into_dispatch(),
                bn.gamma.val().into_dispatch(),
                bn.beta.val().into_dispatch(),
                old_rm.into_dispatch(),
                old_rv.into_dispatch(),
                bn.epsilon as f32,
                mom,
                slope,
            );
            let rm_a = Tensor::<1>::from_dispatch(rm_a).detach();
            let rm_b = Tensor::<1>::from_dispatch(rm_b).detach();
            let rv_a = Tensor::<1>::from_dispatch(rv_a).detach();
            let rv_b = Tensor::<1>::from_dispatch(rv_b).detach();
            // Exact Law-of-Total-Variance pooled running stats:
            // rm_a - rm_b = mom * (mu_a - mu_b) => (rm_a - rm_b)^2 / (4 * mom) = mom * (mu_a - mu_b)^2 / 4.
            let rm_pool = (rm_a.clone() + rm_b.clone()) * 0.5;
            let dm = rm_a - rm_b;
            let between = if mom > 1e-6 { dm.clone() * dm * (0.25 / mom) } else { dm.zeros_like() };
            let rv_pool = (rv_a + rv_b) * 0.5 + between;
            bn.running_mean.update(rm_pool);
            bn.running_var.update(rv_pool);
            return Tensor::cat(vec![Tensor::from_dispatch(out_a), Tensor::from_dispatch(out_b)], 0);
        }
        let (out, new_rm, new_rv) = <Dispatch as ConvGrad>::bn3d_train_act(
            x.into_dispatch(),
            bn.gamma.val().into_dispatch(),
            bn.beta.val().into_dispatch(),
            old_rm.into_dispatch(),
            old_rv.into_dispatch(),
            bn.epsilon as f32,
            bn.momentum as f32,
            slope,
        );
        bn.running_mean.update(Tensor::<1>::from_dispatch(new_rm).detach());
        bn.running_var.update(Tensor::<1>::from_dispatch(new_rv).detach());
        Tensor::from_dispatch(out)
    } else {
        let mean = bn.running_mean.value().to_device(&dev);
        let var = bn.running_var.value().to_device(&dev);
        Tensor::from_dispatch(<Dispatch as ConvGrad>::bn3d_eval_act(
            x.into_dispatch(),
            bn.gamma.val().into_dispatch(),
            bn.beta.val().into_dispatch(),
            mean.into_dispatch(),
            var.into_dispatch(),
            bn.epsilon as f32,
            slope,
        ))
    }
}

thread_local! {
    static INV_SCALE: Cell<f32> = const { Cell::new(1.0) };
}

struct InvScaleGuard(f32);

impl InvScaleGuard {
    fn set(inv_scale: f32) -> Self {
        let prev = INV_SCALE.with(|c| c.replace(inv_scale));
        InvScaleGuard(prev)
    }
}

impl Drop for InvScaleGuard {
    fn drop(&mut self) {
        INV_SCALE.with(|c| c.set(self.0));
    }
}

fn current_inv_scale() -> f32 {
    INV_SCALE.with(Cell::get)
}

#[derive(Clone)]
struct FusedAdam {
    fallback: Adam,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
}

impl Optimizer for FusedAdam {
    type State<const D: usize> = AdamState<D>;

    fn step<const D: usize>(
        &self,
        lr: LearningRate,
        tensor: Tensor<D>,
        grad: Tensor<D>,
        state: Option<Self::State<D>>,
    ) -> (Tensor<D>, Option<Self::State<D>>) {
        let inv_scale = current_inv_scale();
        // Decoupled AdamW weight decay applies to multi-dimensional kernels (D > 1),
        // leaving 1D biases and normalization affine parameters untouched.
        let decay_mul = if D > 1 && self.weight_decay > 0.0 {
            (1.0 - (lr as f32) * self.weight_decay).max(0.0)
        } else {
            1.0
        };
        #[cfg(not(feature = "train-fusion"))]
        if !plain() && fused() && kernels_enabled() && tensor.dtype() == DType::F32 && tensor.device() != Device::flex() {
            return cube::adam_step(lr, self.beta1, self.beta2, self.eps, inv_scale, decay_mul, tensor, grad, state);
        }
        let grad = if inv_scale != 1.0 { grad * inv_scale } else { grad };
        let tensor = if decay_mul != 1.0 { tensor * decay_mul } else { tensor };
        self.fallback.step(lr, tensor, grad, state)
    }

    fn to_device<const D: usize>(state: Self::State<D>, device: &Device) -> Self::State<D> {
        <Adam as Optimizer>::to_device(state, device)
    }
}

/// Adam optimizer (`AdamConfig::new()`) using a single in-place CubeCL kernel
/// per parameter when custom kernels and fusion are enabled.
pub fn adam() -> ModuleOptimizer {
    adamw(0.0)
}

/// Decoupled AdamW optimizer (`weight_decay = 0.0` matches [`adam`]).
pub fn adamw(weight_decay: f32) -> ModuleOptimizer {
    let cfg = AdamConfig::new();
    ModuleOptimizer::from(FusedAdam {
        fallback: cfg.build(),
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-5,
        weight_decay: weight_decay.max(0.0),
    })
}

fn grads_all_finite<M: Module>(module: &M, grads: &GradientsParams) -> bool {
    struct Visitor<'a> {
        grads: &'a GradientsParams,
        bad: bool,
        #[cfg(not(feature = "train-fusion"))]
        cube: Vec<burn_cubecl::tensor::CubeTensor>,
    }

    impl ModuleVisitor for Visitor<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if self.bad {
                return;
            }
            let Some(g) = self.grads.get::<D>(param.id) else {
                return;
            };
            #[cfg(not(feature = "train-fusion"))]
            if g.device() != Device::flex() {
                if let Ok(ct) = g.clone().try_into_primitive::<Cube>() {
                    self.cube.push(ct);
                    return;
                }
            }
            let ok = g
                .into_data()
                .convert::<f32>()
                .try_into_vec::<f32>()
                .is_ok_and(|v| v.iter().all(|x| x.is_finite()));
            if !ok {
                self.bad = true;
            }
        }
    }

    let mut v = Visitor {
        grads,
        bad: false,
        #[cfg(not(feature = "train-fusion"))]
        cube: Vec::new(),
    };
    module.visit(&mut v);
    if v.bad {
        return false;
    }
    #[cfg(not(feature = "train-fusion"))]
    if !v.cube.is_empty() {
        return cube::all_finite(v.cube);
    }
    true
}

/// Dynamic loss scaler for `f16` mixed-precision training (`AMP`), paired with
/// zero-overhead gradient unscaling inside [`FusedAdam`].
#[derive(Clone, Debug)]
pub struct LossScaler {
    scale: f32,
    growth_interval: usize,
    good_steps: usize,
    skipped: usize,
    last_active: bool,
    last_scale: f32,
}

impl Default for LossScaler {
    fn default() -> Self {
        Self::new()
    }
}

impl LossScaler {
    pub const INIT_SCALE: f32 = 4096.0;
    pub const MAX_SCALE: f32 = 65536.0;
    pub const MIN_SCALE: f32 = 1.0;
    pub const DEFAULT_GROWTH_INTERVAL: usize = 1000;

    pub fn new() -> Self {
        Self::with_scale(Self::INIT_SCALE, Self::DEFAULT_GROWTH_INTERVAL)
    }

    pub fn with_scale(scale: f32, growth_interval: usize) -> Self {
        Self {
            scale: scale.clamp(Self::MIN_SCALE, Self::MAX_SCALE),
            growth_interval: growth_interval.max(1),
            good_steps: 0,
            skipped: 0,
            last_active: false,
            last_scale: 1.0,
        }
    }

    pub fn current_scale(&self) -> f32 {
        self.scale
    }

    pub fn applied_scale(&self) -> f32 {
        self.last_scale
    }

    pub fn skipped_steps(&self) -> usize {
        self.skipped
    }

    /// Records whether `F16` AMP loss scaling is active on `dev` for the upcoming backward pass
    /// and returns the loss scale factor (`1.0` when AMP is off or running native `BF16`, which
    /// shares FP32's exponent range and needs neither dynamic loss scaling nor per-step `all_finite` host sync).
    pub fn prepare_scale(&mut self, dev: &Device) -> f32 {
        if amp_dtype_on(dev) == Some(DType::F16) {
            self.last_active = true;
            self.last_scale = self.scale;
            self.scale
        } else {
            self.last_active = false;
            self.last_scale = 1.0;
            1.0
        }
    }

    /// Scales `loss` by `current_scale()` when AMP is active on `loss.device()`,
    /// or returns `loss` unchanged (`scale = 1.0`) when AMP is off.
    pub fn scale<const D: usize>(&mut self, loss: Tensor<D>) -> Tensor<D> {
        let s = self.prepare_scale(&loss.device());
        if s != 1.0 {
            loss * s
        } else {
            loss
        }
    }

    /// Checks parameter gradients for `NaN`/`Inf` when AMP scaled the step: if any
    /// gradient is non-finite, skips `opt.step` (leaving `module` and Adam moments
    /// untouched) and halves `scale`; otherwise steps `opt` with fused `1 / scale`
    /// inside [`FusedAdam`] and grows `scale` every `growth_interval` finite steps.
    pub fn step<M: Module>(
        &mut self,
        opt: &mut ModuleOptimizer,
        lr: LearningRate,
        module: M,
        grads: GradientsParams,
    ) -> M {
        let active = std::mem::replace(&mut self.last_active, false);
        let scale = std::mem::replace(&mut self.last_scale, 1.0);
        if !active {
            return opt.step(lr, module, grads);
        }
        if !grads_all_finite(&module, &grads) {
            self.scale = (self.scale * 0.5).max(Self::MIN_SCALE);
            self.good_steps = 0;
            self.skipped += 1;
            return module;
        }
        let inv_scale = 1.0 / scale;
        let _guard = InvScaleGuard::set(inv_scale);
        let stepped = opt.step(lr, module, grads);
        drop(_guard);
        self.good_steps += 1;
        if self.good_steps >= self.growth_interval {
            self.scale = (self.scale * 2.0).min(Self::MAX_SCALE);
            self.good_steps = 0;
        }
        stepped
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::ops::ModuleOps;
    use burn::nn::conv::Conv3dConfig;
    use burn::nn::PaddingConfig3d;
    use burn::optim::GradientsParams;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn close(what: &str, a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len(), "{what}");
        let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let worst = a.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
        assert!(worst <= 2e-4 * scale, "{what}: {worst} against a scale of {scale}");
    }

    /// Every form of both gradients against Burn's, and the gradients of a
    /// sum of squares through the layer as the network calls it.
    fn layer(channels: [usize; 2], kernel: usize, stride: usize, same: bool, side: [usize; 3], batch: usize) {
        let what = format!("{channels:?}, kernel {kernel}, stride {stride}, same {same}, {side:?}, batch {batch}");
        let dev = Device::flex();
        let pad = if same { (kernel - 1) / 2 } else { 0 };
        let out = side.map(|n| (n + 2 * pad - kernel) / stride + 1);
        let normal = Distribution::Normal(0.0, 1.0);
        let x = Tensor::<5>::random([batch, channels[0], side[0], side[1], side[2]], normal, &dev);
        let w = Tensor::<5>::random([channels[1], channels[0], kernel, kernel, kernel], normal, &dev);
        let g = Tensor::<5>::random([batch, channels[1], out[0], out[1], out[2]], normal, &dev);
        let raw = |t: &Tensor<5>| t.clone().try_into_primitive::<Flex>().unwrap();
        let read = |t: FloatTensor<Flex>| Tensor::<5>::from_primitive::<Flex>(t).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let (xp, wp, gp) = (raw(&x), raw(&w), raw(&g));
        let burn = read(Flex::conv3d_weight_backward(xp.clone(), wp.clone(), gp.clone(), options(stride, pad)));
        close(&format!("grouped, {what}"), &burn, &read(weight_grad_grouped::<Flex>(xp.clone(), wp.shape(), gp.clone(), stride, pad)));
        for budget in [usize::MAX, 1] {
            close(&format!("tiles, {what}"), &burn, &read(weight_grad_tiles::<Flex>(xp.clone(), wp.shape(), gp.clone(), stride, pad, budget)));
        }
        close(&format!("picked, {what}"), &burn, &read(weight_grad::<Flex>(xp.clone(), wp.shape(), gp.clone(), stride, pad)));
        let burn = read(Flex::conv3d_x_backward(xp.clone(), wp.clone(), gp.clone(), options(stride, pad)));
        if stride == 1 {
            close(&format!("flip, {what}"), &burn, &read(x_grad_flip::<Flex>(wp.clone(), gp.clone(), pad)));
        }
        close(&format!("picked input gradient, {what}"), &burn, &read(x_grad::<Flex>(xp, wp, gp, stride, pad)));

        let ad = dev.autodiff();
        let mut config = Conv3dConfig::new(channels, [kernel; 3]).with_stride([stride; 3]);
        if same {
            config = config.with_padding(PaddingConfig3d::Same);
        }
        let conv = config.init(&ad);
        let x = x.autodiff().require_grad();
        let run = |ours: bool| {
            let y = if ours { conv3d(&conv, x.clone()) } else { conv.forward(x.clone()) };
            let grads = (y.clone() * y.clone()).sum().backward();
            let read = |t: Tensor<5>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            let bias = conv.bias.as_ref().unwrap().val().grad(&grads).unwrap().into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            (read(y.inner()), read(x.grad(&grads).unwrap()), read(conv.weight.val().grad(&grads).unwrap()), bias)
        };
        let (a, b) = (run(false), run(true));
        close(&format!("output, {what}"), &a.0, &b.0);
        close(&format!("input gradient, {what}"), &a.1, &b.1);
        close(&format!("weight gradient, {what}"), &a.2, &b.2);
        close(&format!("bias gradient, {what}"), &a.3, &b.3);
    }

    #[test]
    fn gradients_match_burns() {
        let _guard = TEST_LOCK.lock().unwrap();
        layer([3, 4], 3, 1, true, [6, 5, 4], 2);
        layer([1, 4], 3, 1, true, [4, 6, 6], 4);
        layer([4, 4], 2, 2, false, [6, 4, 8], 2);
        layer([4, 1], 1, 1, false, [4, 4, 4], 3);
        layer([2, 3], 3, 1, false, [5, 6, 7], 1);
        layer([2, 2], 3, 2, false, [8, 6, 7], 2);
        layer([2, 3], 2, 1, false, [4, 4, 5], 2);
    }

    #[test]
    fn activation_and_doubling_match_the_tensor_operations() {
        let _guard = TEST_LOCK.lock().unwrap();
        let ad = Device::flex().autodiff();
        let conv = Conv3dConfig::new([3, 4], [3; 3]).with_padding(PaddingConfig3d::Same).init(&ad);
        let x = Tensor::<5>::random([2, 3, 4, 6, 2], Distribution::Normal(0.0, 1.0), &ad).require_grad();
        let read = |t: Tensor<5>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let run = |ours: bool| {
            let y = if ours {
                double(conv3d_act(&conv, x.clone(), 0.1))
            } else {
                let y = burn::tensor::activation::leaky_relu(conv.forward(x.clone()), 0.1);
                let [b, c, d, h, w] = y.dims();
                let y: Tensor<6> = y.reshape([b, c, d, h, w, 1]).repeat_dim(5, 2);
                let y: Tensor<6> = y.reshape([b, c, d, h, 1, 2 * w]).repeat_dim(4, 2);
                let y: Tensor<6> = y.reshape([b, c, d, 1, 2 * h, 2 * w]).repeat_dim(3, 2);
                y.reshape([b, c, 2 * d, 2 * h, 2 * w])
            };
            let weights = Tensor::<5>::from_data(
                burn::tensor::TensorData::new(
                    (0..y.dims().iter().product::<usize>()).map(|i| ((i * 7919) % 13) as f32 - 6.0).collect::<Vec<f32>>(),
                    y.dims(),
                ),
                &ad,
            );
            let grads = (y.clone() * y.clone() * weights).sum().backward();
            (read(y.inner()), read(x.grad(&grads).unwrap()), read(conv.weight.val().grad(&grads).unwrap()))
        };
        let (a, b) = (run(false), run(true));
        close("output", &a.0, &b.0);
        close("input gradient", &a.1, &b.1);
        close("weight gradient", &a.2, &b.2);
    }

    /// The kernels of the GPU backends, run by CubeCL's CPU runtime:
    /// cargo test --no-default-features --features train-cpu --lib conv_grad
    #[cfg(feature = "train-cpu")]
    #[test]
    fn kernels_match_on_cubecls_cpu() {
        let _guard = TEST_LOCK.lock().unwrap();
        set_kernels(true);
        let (flex, cube) = (Device::flex(), Device::cpu());
        let normal = Distribution::Normal(0.0, 1.0);
        let read = |t: Tensor<5>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let raw = |t: &Tensor<5>| t.clone().to_device(&cube).try_into_primitive::<Cube>().unwrap();
        let raw_ndhwc = |t: &Tensor<5>| {
            let p = raw(t);
            let ndhwc = burn_cubecl::kernel::into_contiguous(<Cube as burn::backend::ops::FloatTensorOps<Cube>>::float_permute(p, &[0, 2, 3, 4, 1]));
            <Cube as burn::backend::ops::FloatTensorOps<Cube>>::float_permute(ndhwc, &[0, 4, 1, 2, 3])
        };
        let back = |t: FloatTensor<Cube>| read(Tensor::<5>::from_primitive::<Cube>(t));
        let flat = |t: &Tensor<5>| t.clone().try_into_primitive::<Flex>().unwrap();
        let from_flex = |t: FloatTensor<Flex>| read(Tensor::<5>::from_primitive::<Flex>(t));

        // Channels in fours, ci=1, non-multiples of 4, non-256 element counts, strides 1 & 2, pads 0 & 1.
        for (channels, kernel, stride, pad, side, batch) in [
            ([1, 16], 3, 1, 1, [5, 6, 7], 2),
            ([4, 8], 3, 1, 1, [5, 6, 4], 2),
            ([3, 4], 3, 1, 1, [4, 5, 6], 2),
            ([8, 4], 2, 2, 0, [6, 4, 8], 3),
            ([4, 4], 3, 1, 0, [5, 5, 6], 1),
            ([4, 1], 1, 1, 0, [3, 4, 5], 2),
            ([8, 8], 3, 1, 1, [3, 5, 7], 1),
        ] {
            let out = side.map(|n: usize| (n + 2 * pad - kernel) / stride + 1);
            let x = Tensor::<5>::random([batch, channels[0], side[0], side[1], side[2]], normal, &flex);
            let g = Tensor::<5>::random([batch, channels[1], out[0], out[1], out[2]], normal, &flex);
            let shape = Shape::new([channels[1], channels[0], kernel, kernel, kernel]);
            let w = Tensor::<5>::zeros(shape.clone(), &flex);
            let burn = from_flex(Flex::conv3d_weight_backward(flat(&x), flat(&w), flat(&g), options(stride, pad)));
            let ours = <Cube as Algo>::kernel_weight_grad(raw(&x), raw(&g), shape.clone(), stride, pad).expect("f32 has the kernel");
            close(&format!("kernel nchw {channels:?} k{kernel} s{stride} p{pad}"), &burn, &back(ours));
            let ours_cl = <Cube as Algo>::kernel_weight_grad(raw_ndhwc(&x), raw_ndhwc(&g), shape.clone(), stride, pad).expect("f32 has the kernel");
            close(&format!("kernel ndhwc {channels:?} k{kernel} s{stride} p{pad}"), &burn, &back(ours_cl));
            for budget in [usize::MAX, 1] {
                let tiles = <Cube as Algo>::tiles_weight_grad(raw_ndhwc(&x), shape.clone(), raw_ndhwc(&g), stride, pad, budget).expect("f32 has slab im2col");
                close(&format!("tiles slab budget={budget} {channels:?} k{kernel} s{stride} p{pad}"), &burn, &back(tiles));
            }
            if kernel == 2 && stride == 2 && pad == 0 {
                let w_rand = Tensor::<5>::random(shape.clone(), normal, &flex);
                let want_x = from_flex(Flex::conv3d_x_backward(flat(&x), flat(&w_rand), flat(&g), options(stride, pad)));
                let got_x = <Cube as Algo>::patch2_x_grad(raw_ndhwc(&g), raw(&w_rand), x.shape()).expect("patch2_x_grad");
                close(&format!("patch2_x_grad {channels:?} {side:?}"), &want_x, &back(got_x));
            }
        }

        // Both NCHW and NDHWC layouts, including non-256 sizes (2*8*3*5*7 = 1680) and ci=1.
        for dims in [[2, 8, 4, 2, 6], [1, 4, 3, 5, 7], [3, 1, 5, 6, 7]] {
            let x = Tensor::<5>::random(dims, normal, &flex);
            let g = Tensor::<5>::random(dims, normal, &flex);
            let want_leaky = read(burn::tensor::activation::leaky_relu(x.clone(), 0.1));
            close(&format!("leaky nchw {dims:?}"), &want_leaky, &back(<Cube as Algo>::leaky(raw(&x), 0.1)));
            close(&format!("leaky ndhwc {dims:?}"), &want_leaky, &back(<Cube as Algo>::leaky(raw_ndhwc(&x), 0.1)));
            // Also non-inplace (shared handle) path.
            let shared = raw_ndhwc(&x);
            let _keep = shared.clone();
            close(&format!("leaky shared {dims:?}"), &want_leaky, &back(<Cube as Algo>::leaky(shared, 0.1)));

            let want_lgrad = from_flex(leaky_grad_plain::<Flex>(flat(&x), flat(&g), 0.1));
            close(&format!("leaky_grad nchw {dims:?}"), &want_lgrad, &back(<Cube as Algo>::leaky_grad(raw(&x), raw(&g), 0.1)));
            close(&format!("leaky_grad ndhwc {dims:?}"), &want_lgrad, &back(<Cube as Algo>::leaky_grad(raw_ndhwc(&x), raw_ndhwc(&g), 0.1)));
            let (sy, sg) = (raw_ndhwc(&x), raw_ndhwc(&g));
            let _keep_g = sg.clone();
            close(&format!("leaky_grad shared {dims:?}"), &want_lgrad, &back(<Cube as Algo>::leaky_grad(sy, sg, 0.1)));

            let want_double = from_flex(double_plain::<Flex>(flat(&x)));
            close(&format!("double nchw {dims:?}"), &want_double, &back(<Cube as Algo>::double(raw(&x))));
            close(&format!("double ndhwc {dims:?}"), &want_double, &back(<Cube as Algo>::double(raw_ndhwc(&x))));

            let big = Tensor::<5>::random([dims[0], dims[1], 2 * dims[2], 2 * dims[3], 2 * dims[4]], normal, &flex);
            let want_halve = from_flex(halve_plain::<Flex>(flat(&big)));
            close(&format!("halve nchw {dims:?}"), &want_halve, &back(<Cube as Algo>::halve(raw(&big))));
            close(&format!("halve ndhwc {dims:?}"), &want_halve, &back(<Cube as Algo>::halve(raw_ndhwc(&big))));

            let bshape = Shape::new([dims[1], 1, 1, 1]);
            let want_bgrad = Tensor::<4>::from_primitive::<Flex>(bias_grad_plain::<Flex>(flat(&g), bshape.clone())).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            let got_bgrad_cl = Tensor::<4>::from_primitive::<Cube>(<Cube as Algo>::bias_grad(raw_ndhwc(&g), bshape.clone())).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            close(&format!("bias_grad ndhwc {dims:?}"), &want_bgrad, &got_bgrad_cl);
            if dims[1] == 1 {
                let got_bgrad_c1 = Tensor::<4>::from_primitive::<Cube>(<Cube as Algo>::bias_grad(raw(&g), bshape)).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
                close(&format!("bias_grad c1 {dims:?}"), &want_bgrad, &got_bgrad_c1);
            }

            let y = Tensor::<5>::random(dims, normal, &flex);
            let want_cat = read(Tensor::cat(vec![x.clone(), y.clone()], 1));
            let got_cat = back(<Cube as Algo>::cat_channels(raw_ndhwc(&x), raw_ndhwc(&y)));
            close(&format!("cat_channels ndhwc {dims:?}"), &want_cat, &got_cat);
            if dims[1] > 1 {
                let gcat = Tensor::<5>::random([dims[0], 2 * dims[1], dims[2], dims[3], dims[4]], normal, &flex);
                let (wa, wb) = split_channels_plain::<Flex>(flat(&gcat), dims[1]);
                let (ga, gb) = <Cube as Algo>::split_channels(raw_ndhwc(&gcat), dims[1]);
                close(&format!("split_channels a {dims:?}"), &from_flex(wa), &back(ga));
                close(&format!("split_channels b {dims:?}"), &from_flex(wb), &back(gb));
            }
        }

        // Fused single-kernel Adam matches stock Burn Adam over multiple steps (including permuted wgrad).
        let ad = cube.clone().autodiff();
        ad.seed(42);
        let c_ref = Conv3dConfig::new([4, 8], [3, 3, 3]).with_padding(PaddingConfig3d::Same).init(&ad);
        let (mut c_stock, mut c_fused) = (c_ref.clone(), c_ref);
        let mut opt_stock = AdamConfig::new().init();
        let mut opt_fused = adam();
        for step in 0..4 {
            let x_in = Tensor::<5>::random([2, 4, 5, 6, 7], normal, &cube);
            let target = Tensor::<5>::random([2, 8, 5, 6, 7], normal, &cube);
            let lr = 1e-3 * (step + 1) as f64;
            set_stock(true);
            let d1 = conv3d_act(&c_stock, x_in.clone().autodiff(), 0.1) - target.clone().autodiff();
            let g1 = GradientsParams::from_grads((d1.clone() * d1).mean().backward(), &c_stock);
            c_stock = opt_stock.step(lr, c_stock, g1);

            set_stock(false);
            set_fused(true);
            let d2 = conv3d_act(&c_fused, x_in.autodiff(), 0.1) - target.autodiff();
            let g2 = GradientsParams::from_grads((d2.clone() * d2).mean().backward(), &c_fused);
            c_fused = opt_fused.step(lr, c_fused, g2);
        }
        close("fused adam weight", &read(c_stock.weight.val().inner()), &read(c_fused.weight.val().inner()));
        let b_stock = c_stock.bias.unwrap().val().inner().into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let b_fused = c_fused.bias.unwrap().val().inner().into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        close("fused adam bias", &b_stock, &b_fused);

        // Step-0 zero-gradient regression: tuning when incoming `grad` is all zeros must still reject a wrong form.
        forget();
        let ad = cube.clone().autodiff();
        let head = Conv3dConfig::new([4, 1], [1, 1, 1]).with_initializer(burn::nn::Initializer::Zeros).init(&ad);
        let body = Conv3dConfig::new([1, 4], [3, 3, 3]).with_padding(PaddingConfig3d::Same).init(&ad);
        let x0 = Tensor::<5>::random([2, 1, 6, 6, 6], normal, &ad).require_grad();
        let y0 = conv3d(&head, double(conv3d_act(&body, x0.clone(), 0.1)));
        let _ = y0.sum().backward();
        assert!(!choices().is_empty(), "step 0 populated choices via non-zero probes");

        // f16 kernels on CubeCL CPU: every kernel (`wgrad=kernel`, `wgrad=tiles`, `leaky`, `leaky_grad`,
        // `double`, `halve`, `bias_grad`, `cat_channels`, `split_channels`) plus end-to-end AMP + LossScaler + FusedAdam.
        let close_f16 = |what: &str, a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len(), "{what}");
            let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
            let worst = a.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
            assert!(worst <= 5e-3 * scale, "{what}: {worst} against a scale of {scale}");
        };
        let raw_f16 = |t: &Tensor<5>| t.clone().to_device(&cube).cast(DType::F16).try_into_primitive::<Cube>().unwrap();
        let raw_f16_ndhwc = |t: &Tensor<5>| {
            let p = raw_f16(t);
            let ndhwc = burn_cubecl::kernel::into_contiguous(<Cube as burn::backend::ops::FloatTensorOps<Cube>>::float_permute(p, &[0, 2, 3, 4, 1]));
            <Cube as burn::backend::ops::FloatTensorOps<Cube>>::float_permute(ndhwc, &[0, 4, 1, 2, 3])
        };
        let back_any = |t: FloatTensor<Cube>| read(Tensor::<5>::from_primitive::<Cube>(t).cast(DType::F32));

        for (channels, kernel, stride, pad, side, batch) in [
            ([1, 16], 3, 1, 1, [5, 6, 7], 2),
            ([4, 8], 3, 1, 1, [5, 6, 4], 2),
            ([3, 4], 3, 1, 1, [4, 5, 6], 2),
            ([8, 4], 2, 2, 0, [6, 4, 8], 3),
        ] {
            let out = side.map(|n: usize| (n + 2 * pad - kernel) / stride + 1);
            let x = Tensor::<5>::random([batch, channels[0], side[0], side[1], side[2]], normal, &flex);
            let g = Tensor::<5>::random([batch, channels[1], out[0], out[1], out[2]], normal, &flex);
            // Quantize reference inputs to f16 so f32-accumulated wgrad matches within f32 tolerance.
            let x_q = Tensor::<5>::from_primitive::<Cube>(raw_f16(&x)).cast(DType::F32).to_device(&flex);
            let g_q = Tensor::<5>::from_primitive::<Cube>(raw_f16(&g)).cast(DType::F32).to_device(&flex);
            let shape = Shape::new([channels[1], channels[0], kernel, kernel, kernel]);
            let w = Tensor::<5>::zeros(shape.clone(), &flex);
            let burn_q = from_flex(Flex::conv3d_weight_backward(flat(&x_q), flat(&w), flat(&g_q), options(stride, pad)));
            let ours = <Cube as Algo>::kernel_weight_grad(raw_f16(&x), raw_f16(&g), shape.clone(), stride, pad).expect("f16 has wgrad kernel");
            assert_eq!(ours.dtype, DType::F32);
            close(&format!("f16 kernel nchw {channels:?} k{kernel}"), &burn_q, &back(ours));
            let ours_cl = <Cube as Algo>::kernel_weight_grad(raw_f16_ndhwc(&x), raw_f16_ndhwc(&g), shape.clone(), stride, pad).expect("f16 has wgrad kernel");
            assert_eq!(ours_cl.dtype, DType::F32);
            close(&format!("f16 kernel ndhwc {channels:?} k{kernel}"), &burn_q, &back(ours_cl));
            for budget in [usize::MAX, 1] {
                let tiles = <Cube as Algo>::tiles_weight_grad(raw_f16_ndhwc(&x), shape.clone(), raw_f16_ndhwc(&g), stride, pad, budget).expect("f16 has slab im2col");
                assert_eq!(tiles.dtype, DType::F32);
                close(&format!("f16 tiles budget={budget} {channels:?}"), &burn_q, &back(tiles));
            }
        }

        for dims in [[2, 8, 4, 2, 6], [1, 4, 3, 5, 7], [3, 1, 5, 6, 7]] {
            let x = Tensor::<5>::random(dims, normal, &flex);
            let g = Tensor::<5>::random(dims, normal, &flex);
            let want_leaky = read(burn::tensor::activation::leaky_relu(x.clone(), 0.1));
            close_f16(&format!("f16 leaky ndhwc {dims:?}"), &want_leaky, &back_any(<Cube as Algo>::leaky(raw_f16_ndhwc(&x), 0.1)));
            let shared = raw_f16_ndhwc(&x);
            let _keep = shared.clone();
            close_f16(&format!("f16 leaky shared {dims:?}"), &want_leaky, &back_any(<Cube as Algo>::leaky(shared, 0.1)));

            let x_q = Tensor::<5>::from_primitive::<Cube>(raw_f16(&x)).cast(DType::F32).to_device(&flex);
            let want_lgrad = from_flex(leaky_grad_plain::<Flex>(flat(&x_q), flat(&g), 0.1));
            close_f16(&format!("f16 leaky_grad ndhwc {dims:?}"), &want_lgrad, &back_any(<Cube as Algo>::leaky_grad(raw_f16_ndhwc(&x), raw_f16_ndhwc(&g), 0.1)));

            let want_double = from_flex(double_plain::<Flex>(flat(&x)));
            close_f16(&format!("f16 double ndhwc {dims:?}"), &want_double, &back_any(<Cube as Algo>::double(raw_f16_ndhwc(&x))));

            let big = Tensor::<5>::random([dims[0], dims[1], 2 * dims[2], 2 * dims[3], 2 * dims[4]], normal, &flex);
            let want_halve = from_flex(halve_plain::<Flex>(flat(&big)));
            close_f16(&format!("f16 halve ndhwc {dims:?}"), &want_halve, &back_any(<Cube as Algo>::halve(raw_f16_ndhwc(&big))));

            let g_q = Tensor::<5>::from_primitive::<Cube>(raw_f16(&g)).cast(DType::F32).to_device(&flex);
            let bshape = Shape::new([dims[1], 1, 1, 1]);
            let want_bgrad = Tensor::<4>::from_primitive::<Flex>(bias_grad_plain::<Flex>(flat(&g_q), bshape.clone())).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            let bgrad_ct = <Cube as Algo>::bias_grad(raw_f16_ndhwc(&g), bshape);
            assert_eq!(bgrad_ct.dtype, DType::F32);
            let got_bgrad = Tensor::<4>::from_primitive::<Cube>(bgrad_ct).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            close(&format!("f16 bias_grad ndhwc {dims:?}"), &want_bgrad, &got_bgrad);

            let y = Tensor::<5>::random(dims, normal, &flex);
            let want_cat = read(Tensor::cat(vec![x.clone(), y.clone()], 1));
            close_f16(&format!("f16 cat_channels {dims:?}"), &want_cat, &back_any(<Cube as Algo>::cat_channels(raw_f16_ndhwc(&x), raw_f16_ndhwc(&y))));
            if dims[1] > 1 {
                let gcat = Tensor::<5>::random([dims[0], 2 * dims[1], dims[2], dims[3], dims[4]], normal, &flex);
                let (wa, wb) = split_channels_plain::<Flex>(flat(&gcat), dims[1]);
                let (ga, gb) = <Cube as Algo>::split_channels(raw_f16_ndhwc(&gcat), dims[1]);
                close_f16(&format!("f16 split a {dims:?}"), &from_flex(wa), &back_any(ga));
                close_f16(&format!("f16 split b {dims:?}"), &from_flex(wb), &back_any(gb));
            }
        }

        // End-to-end AMP (`to_amp` -> `conv3d_act` -> `double` -> `cat_channels` -> `from_amp`) + LossScaler + FusedAdam.
        set_amp_force(true);
        set_stock(false);
        set_fused(true);
        forget();
        let ad = cube.clone().autodiff();
        ad.seed(99);
        let c1_ref = Conv3dConfig::new([1, 4], [3, 3, 3]).with_padding(PaddingConfig3d::Same).init(&ad);
        let c2_ref = Conv3dConfig::new([8, 1], [1, 1, 1]).init(&ad);
        #[derive(Module, Debug)]
        struct TinyAmp {
            c1: Conv3d,
            c2: Conv3d,
        }
        let mut m_f32 = TinyAmp { c1: c1_ref.clone(), c2: c2_ref.clone() };
        let mut m_amp = TinyAmp { c1: c1_ref, c2: c2_ref };
        let mut opt_f32 = AdamConfig::new().init();
        let mut opt_amp = adam();
        let mut scaler = LossScaler::with_scale(4096.0, 2);

        for step in 0..2 {
            let x_in = Tensor::<5>::random([2, 1, 4, 4, 4], normal, &cube);
            let tgt = Tensor::<5>::random([2, 1, 8, 8, 8], normal, &cube);
            let lr = 1e-3 * (step + 1) as f64;

            set_amp(false);
            let h1 = double(conv3d_act(&m_f32.c1, x_in.clone().autodiff(), 0.1));
            let y1 = conv3d(&m_f32.c2, cat_channels(h1.clone(), h1));
            let d1 = y1 - tgt.clone().autodiff();
            let g1 = GradientsParams::from_grads((d1.clone() * d1).mean().backward(), &m_f32);
            m_f32 = opt_f32.step(lr, m_f32, g1);

            set_amp_force(true);
            let xa = to_amp(x_in.autodiff());
            assert_eq!(xa.dtype(), DType::F16);
            let h2 = double(conv3d_act(&m_amp.c1, xa, 0.1));
            assert_eq!(h2.dtype(), DType::F16);
            let y2 = from_amp(conv3d(&m_amp.c2, cat_channels(h2.clone(), h2)));
            assert_eq!(y2.dtype(), DType::F32);
            let d2 = y2 - tgt.autodiff();
            let l2 = scaler.scale((d2.clone() * d2).mean());
            let g2 = GradientsParams::from_grads(l2.backward(), &m_amp);
            m_amp = scaler.step(&mut opt_amp, lr, m_amp, g2);
            assert_eq!(m_amp.c1.weight.val().dtype(), DType::F32);
        }
        assert_eq!(scaler.current_scale(), 8192.0);
        assert_eq!(scaler.skipped_steps(), 0);
        close_f16("amp c1 weight", &read(m_f32.c1.weight.val().inner()), &read(m_amp.c1.weight.val().inner()));
        close_f16("amp c2 weight", &read(m_f32.c2.weight.val().inner()), &read(m_amp.c2.weight.val().inner()));

        // Non-finite gradient check: Inf and NaN skip the step cleanly and halve scale.
        let before_w = read(m_amp.c1.weight.val().inner());
        for bad_val in [f32::INFINITY, f32::NAN] {
            let dummy = Tensor::<1>::from_floats([1.0], &ad);
            let _ = scaler.scale(dummy);
            let mut bad_grads = GradientsParams::new();
            let mut bad_w = before_w.clone();
            let mid = bad_w.len() / 2;
            bad_w[mid] = bad_val;
            bad_grads.register(
                m_amp.c1.weight.id,
                Tensor::<5>::from_data(burn::tensor::TensorData::new(bad_w, m_amp.c1.weight.dims()), &cube),
            );
            m_amp = scaler.step(&mut opt_amp, 1e-2, m_amp, bad_grads);
            assert_eq!(read(m_amp.c1.weight.val().inner()), before_w, "non-finite step must not touch weights");
        }
        assert_eq!(scaler.skipped_steps(), 2);
        assert_eq!(scaler.current_scale(), 2048.0);
        set_amp_force(false);
        set_amp(true);
    }

    #[cfg(feature = "train-cpu")]
    #[test]
    fn polyphase_raise_and_skip_split_match_reference() {
        let _guard = TEST_LOCK.lock().unwrap();
        set_kernels(true);
        set_amp(false);
        let (flex, cube) = (Device::flex(), Device::cpu());
        let ad = cube.clone().autodiff();
        let normal = Distribution::Normal(0.0, 1.0);
        let read = |t: Tensor<5>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let read1 = |t: Tensor<1>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let raw = |t: &Tensor<5>| t.clone().to_device(&cube).try_into_primitive::<Cube>().unwrap();
        let back = |t: FloatTensor<Cube>| read(Tensor::<5>::from_primitive::<Cube>(t));
        let flat = |t: &Tensor<5>| t.clone().try_into_primitive::<Flex>().unwrap();
        let from_flex = |t: FloatTensor<Flex>| read(Tensor::<5>::from_primitive::<Flex>(t));
        let close_f16 = |what: &str, a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len(), "{what}");
            let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-4);
            let worst = a.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
            assert!(worst <= 2e-2 * scale, "{what}: {worst} against a scale of {scale}");
        };

        for (ci, co, side, batch, slope) in [
            (4, 4, [3, 4, 5], 2, 1.0f32),
            (8, 4, [4, 3, 2], 2, 0.1f32),
            (3, 5, [2, 3, 4], 1, 1.0f32),
            (2, 3, [3, 2, 2], 2, 0.1f32),
        ] {
            let w_ref = Tensor::<5>::random([co, ci, 3, 3, 3], normal, &flex);
            let want_w = from_flex(poly_fold_weight_plain::<Flex>(flat(&w_ref)));
            let got_w = back(<Cube as Algo>::poly_fold_weight(raw(&w_ref)));
            close(&format!("cube poly_fold_weight {ci}->{co}"), &want_w, &got_w);

            let dw_hat = Tensor::<5>::random([8 * co, ci, 2, 2, 2], normal, &flex);
            let want_dw = from_flex(poly_unfold_weight_grad_plain::<Flex>(flat(&dw_hat)));
            let got_dw = back(<Cube as Algo>::poly_unfold_weight_grad(raw(&dw_hat)));
            close(&format!("cube poly_unfold_weight_grad {ci}->{co}"), &want_dw, &got_dw);

            let conv = Conv3dConfig::new([ci, co], [3, 3, 3]).with_padding(PaddingConfig3d::Same).init(&ad);
            let x_in = Tensor::<5>::random([batch, ci, side[0], side[1], side[2]], normal, &cube);
            let r_out = Tensor::<5>::random([batch, co, 2 * side[0], 2 * side[1], 2 * side[2]], normal, &cube);
            let run_raise = |stock_mode: bool| {
                set_stock(stock_mode);
                set_fused(!stock_mode);
                set_polyphase(!stock_mode);
                let xa = x_in.clone().autodiff().require_grad();
                let y = if stock_mode {
                    conv3d_act(&conv, double(xa.clone()), slope)
                } else {
                    raise3d_act(&conv, xa.clone(), slope)
                };
                let grads = (y.clone() * r_out.clone().autodiff()).sum().backward();
                (
                    read(y.inner()),
                    read(xa.grad(&grads).unwrap()),
                    read(conv.weight.val().grad(&grads).unwrap()),
                    read1(conv.bias.as_ref().unwrap().val().grad(&grads).unwrap()),
                )
            };
            let (want_r, got_r) = (run_raise(true), run_raise(false));
            let rtag = format!("cube raise3d_act {ci}->{co} {side:?} b{batch} s{slope}");
            close(&format!("{rtag} out"), &want_r.0, &got_r.0);
            close(&format!("{rtag} xgrad"), &want_r.1, &got_r.1);
            close(&format!("{rtag} wgrad"), &want_r.2, &got_r.2);
            close(&format!("{rtag} bgrad"), &want_r.3, &got_r.3);

            // Inference (untracked Cube ConvGrad::raise3d_grad)
            set_stock(false);
            set_fused(true);
            set_polyphase(true);
            let got_inf = read(raise3d_act(&conv.clone().valid(), x_in.clone(), slope));
            close(&format!("{rtag} untracked"), &want_r.0, &got_inf);

            // f16 AMP polyphase raise3d_act (tracked + untracked).
            // For `slope < 1`, f16 quantization can flip the sign of pre-activations
            // near 0 (changing LeakyReLU's derivative between 1 and `slope`); check
            // forward on the raw random tensor and check f16 gradients when `slope == 1`
            // or when all output signs agree with the f32 reference.
            set_amp_force(true);
            let xa16 = to_amp(x_in.clone().autodiff()).require_grad();
            assert_eq!(xa16.dtype(), DType::F16);
            let y16 = raise3d_act(&conv, xa16.clone(), slope);
            assert_eq!(y16.dtype(), DType::F16);
            let g16 = (from_amp(y16.clone()) * r_out.clone().autodiff()).sum().backward();
            let got_y16 = read(y16.inner());
            close_f16(&format!("{rtag} f16 out"), &want_r.0, &got_y16);
            let same_signs = slope == 1.0 || want_r.0.iter().zip(&got_y16).all(|(a, b)| (*a < 0.0) == (*b < 0.0));
            if same_signs {
                close_f16(&format!("{rtag} f16 xgrad"), &want_r.1, &read(xa16.grad(&g16).unwrap()));
                close_f16(&format!("{rtag} f16 wgrad"), &want_r.2, &read(conv.weight.val().grad(&g16).unwrap()));
                close_f16(&format!("{rtag} f16 bgrad"), &want_r.3, &read1(conv.bias.as_ref().unwrap().val().grad(&g16).unwrap()));
            }
            let got_inf16 = read(raise3d_act(&conv.clone().valid(), x_in.clone().cast(DType::F16), slope));
            close_f16(&format!("{rtag} f16 untracked"), &want_r.0, &got_inf16);
            set_amp_force(false);
            set_amp(false);

            let c_cat = Conv3dConfig::new([ci + co, co], [3, 3, 3]).with_padding(PaddingConfig3d::Same).init(&ad);
            let a_in = Tensor::<5>::random([batch, ci, side[0], side[1], side[2]], normal, &cube);
            let b_in = Tensor::<5>::random([batch, co, side[0], side[1], side[2]], normal, &cube);
            let rc = Tensor::<5>::random([batch, co, side[0], side[1], side[2]], normal, &cube);
            let run_cat = |stock_mode: bool| {
                set_stock(stock_mode);
                set_fused(!stock_mode);
                set_skip_split(!stock_mode);
                let aa = a_in.clone().autodiff().require_grad();
                let ba = b_in.clone().autodiff().require_grad();
                let y = if stock_mode {
                    conv3d_act(&c_cat, cat_channels(aa.clone(), ba.clone()), slope)
                } else {
                    conv3d_cat_act(&c_cat, aa.clone(), ba.clone(), slope)
                };
                let grads = (y.clone() * rc.clone().autodiff()).sum().backward();
                (
                    read(y.inner()),
                    read(aa.grad(&grads).unwrap()),
                    read(ba.grad(&grads).unwrap()),
                    read(c_cat.weight.val().grad(&grads).unwrap()),
                    read1(c_cat.bias.as_ref().unwrap().val().grad(&grads).unwrap()),
                )
            };
            let (want_c, got_c) = (run_cat(true), run_cat(false));
            let ctag = format!("cube conv3d_cat_act ({ci}+{co})->{co} {side:?} b{batch} s{slope}");
            close(&format!("{ctag} out"), &want_c.0, &got_c.0);
            close(&format!("{ctag} agrad"), &want_c.1, &got_c.1);
            close(&format!("{ctag} bgrad_in"), &want_c.2, &got_c.2);
            close(&format!("{ctag} wgrad"), &want_c.3, &got_c.3);
            close(&format!("{ctag} bgrad"), &want_c.4, &got_c.4);

            set_stock(false);
            set_fused(true);
            set_skip_split(true);
            let got_cat_inf = read(conv3d_cat_act(&c_cat.clone().valid(), a_in, b_in, slope));
            close(&format!("{ctag} untracked"), &want_c.0, &got_cat_inf);
        }
        set_polyphase(true);
        set_skip_split(false);
        set_amp(true);
    }

    #[cfg(feature = "train-cpu")]
    #[test]
    fn fused_batch_norm3d_act_matches_burn_reference() {
        let _guard = TEST_LOCK.lock().unwrap();
        use burn::nn::BatchNormConfig;
        set_kernels(true);
        set_stock(false);
        set_fused(true);
        set_amp(false);

        let cube = Device::cpu();
        let ad = cube.clone().autodiff();
        let normal = Distribution::Normal(0.0, 1.0);
        let read5 = |t: Tensor<5>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let read1 = |t: Tensor<1>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let to_ndhwc = |t: Tensor<5>| -> Tensor<5> {
            let p = t.try_into_primitive::<Cube>().unwrap();
            let cl = burn_cubecl::kernel::into_contiguous(<Cube as burn::backend::ops::FloatTensorOps<Cube>>::float_permute(p, &[0, 2, 3, 4, 1]));
            Tensor::from_primitive::<Cube>(<Cube as burn::backend::ops::FloatTensorOps<Cube>>::float_permute(cl, &[0, 4, 1, 2, 3]))
        };
        let close_f16 = |what: &str, a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len(), "{what}");
            let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-4);
            let worst = a.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
            assert!(worst <= 5e-3 * scale, "{what}: {worst} against a scale of {scale}");
        };

        // Shapes covering C=1, non-multiple-of-4 C=3, C=4, C=16, non-256 sizes, DC offset, and slopes 1.0 & 0.01.
        for (dims, slope, offset, use_ndhwc) in [
            ([2, 16, 4, 5, 6], 0.01f32, 0.0f32, true),
            ([2, 3, 3, 5, 7], 0.1f32, 0.0f32, true),
            ([3, 1, 5, 6, 7], 0.01f32, 0.0f32, false),
            ([2, 4, 4, 4, 4], 1.0f32, 100.0f32, true),
            ([2, 8, 3, 4, 5], 0.01f32, -50.0f32, false),
        ] {
            let c = dims[1];
            let bn_ref = BatchNormConfig::new(c).init(&ad);
            let bn_fused = BatchNormConfig::new(c).init(&ad);
            // Non-trivial gamma and beta.
            let g_init = Tensor::<1>::random([c], Distribution::Uniform(0.5, 1.5), &ad);
            let b_init = Tensor::<1>::random([c], Distribution::Uniform(-0.5, 0.5), &ad);
            let mut bn_ref = bn_ref;
            let mut bn_fused = bn_fused;
            bn_ref.gamma = Param::initialized(bn_ref.gamma.id, g_init.clone().require_grad());
            bn_ref.beta = Param::initialized(bn_ref.beta.id, b_init.clone().require_grad());
            bn_fused.gamma = Param::initialized(bn_fused.gamma.id, g_init.require_grad());
            bn_fused.beta = Param::initialized(bn_fused.beta.id, b_init.require_grad());

            for step in 0..2 {
                let base_x = Tensor::<5>::random(dims, normal, &cube) + offset;
                let x_in = if use_ndhwc && c > 1 { to_ndhwc(base_x) } else { base_x };
                let w_out = Tensor::<5>::random(dims, normal, &cube);

                set_stock(true);
                let xa_r = x_in.clone().autodiff().require_grad();
                let y_r = batch_norm3d_act(&bn_ref, xa_r.clone(), slope);
                let g_r = (y_r.clone() * w_out.clone().autodiff()).sum().backward();

                set_stock(false);
                let xa_f = x_in.clone().autodiff().require_grad();
                let y_f = batch_norm3d_act(&bn_fused, xa_f.clone(), slope);
                let g_f = (y_f.clone() * w_out.clone().autodiff()).sum().backward();

                let tag = format!("bn3d f32 step={step} {dims:?} s={slope} off={offset} cl={use_ndhwc}");
                let yr_v = read5(y_r.inner());
                let yf_v = read5(y_f.inner());
                close(&format!("{tag} out"), &yr_v, &yf_v);
                close(&format!("{tag} rm"), &read1(bn_ref.running_mean.value_sync()), &read1(bn_fused.running_mean.value_sync()));
                close(&format!("{tag} rv"), &read1(bn_ref.running_var.value_sync()), &read1(bn_fused.running_var.value_sync()));
                let same_signs = slope == 1.0 || yr_v.iter().zip(&yf_v).all(|(a, b)| (*a < 0.0) == (*b < 0.0));
                if same_signs {
                    close(&format!("{tag} xgrad"), &read5(xa_r.grad(&g_r).unwrap()), &read5(xa_f.grad(&g_f).unwrap()));
                    close(&format!("{tag} ggrad"), &read1(bn_ref.gamma.val().grad(&g_r).unwrap()), &read1(bn_fused.gamma.val().grad(&g_f).unwrap()));
                    close(&format!("{tag} bgrad"), &read1(bn_ref.beta.val().grad(&g_r).unwrap()), &read1(bn_fused.beta.val().grad(&g_f).unwrap()));
                }
            }

            // Eval / valid() inference parity.
            let x_eval = Tensor::<5>::random(dims, normal, &cube) + offset;
            let x_eval = if use_ndhwc && c > 1 { to_ndhwc(x_eval) } else { x_eval };
            set_stock(true);
            let e_r = read5(batch_norm3d_act(&bn_ref.clone().valid(), x_eval.clone(), slope));
            set_stock(false);
            let e_f = read5(batch_norm3d_act(&bn_fused.clone().valid(), x_eval.clone(), slope));
            close(&format!("bn3d eval {dims:?} s={slope}"), &e_r, &e_f);

            // Frozen BN on autodiff device (training disabled, gradients still flow to x).
            let bn_ref_frz = bn_ref.clone().freeze();
            let bn_fused_frz = bn_fused.clone().freeze();
            let w_frz = Tensor::<5>::random(dims, normal, &cube);
            set_stock(true);
            let xf_r = x_eval.clone().autodiff().require_grad();
            let yf_r = batch_norm3d_act(&bn_ref_frz, xf_r.clone(), slope);
            let gf_r = (yf_r.clone() * w_frz.clone().autodiff()).sum().backward();
            set_stock(false);
            let xf_f = x_eval.clone().autodiff().require_grad();
            let yf_f = batch_norm3d_act(&bn_fused_frz, xf_f.clone(), slope);
            let gf_f = (yf_f.clone() * w_frz.autodiff()).sum().backward();
            let yr_v = read5(yf_r.inner());
            let yf_v = read5(yf_f.inner());
            close(&format!("bn3d frozen out {dims:?}"), &yr_v, &yf_v);
            if slope == 1.0 || yr_v.iter().zip(&yf_v).all(|(a, b)| (*a < 0.0) == (*b < 0.0)) {
                close(&format!("bn3d frozen xgrad {dims:?}"), &read5(xf_r.grad(&gf_r).unwrap()), &read5(xf_f.grad(&gf_f).unwrap()));
            }
        }

        // f16 AMP train + eval parity (quantized input fed to both reference and fused).
        for (dims, slope) in [([2, 16, 4, 5, 6], 0.01f32), ([2, 3, 3, 4, 5], 1.0f32), ([2, 1, 4, 4, 4], 0.1f32)] {
            let c = dims[1];
            let bn_ref = BatchNormConfig::new(c).init(&ad);
            let bn_fused = BatchNormConfig::new(c).init(&ad);
            let x16 = {
                let x = Tensor::<5>::random(dims, normal, &cube).cast(DType::F16);
                if c > 1 { to_ndhwc(x) } else { x }
            };
            let w_out = Tensor::<5>::random(dims, normal, &cube);

            set_stock(true);
            let xa_r = x16.clone().autodiff().require_grad();
            let y_r = batch_norm3d_act(&bn_ref, xa_r.clone(), slope);
            assert_eq!(y_r.dtype(), DType::F16);
            let g_r = (from_amp(y_r.clone()) * w_out.clone().autodiff()).sum().backward();

            set_stock(false);
            let xa_f = x16.clone().autodiff().require_grad();
            let y_f = batch_norm3d_act(&bn_fused, xa_f.clone(), slope);
            assert_eq!(y_f.dtype(), DType::F16);
            let g_f = (from_amp(y_f.clone()) * w_out.autodiff()).sum().backward();

            let yr_v = read5(y_r.inner());
            let yf_v = read5(y_f.inner());
            close_f16(&format!("bn3d f16 out {dims:?} s={slope}"), &yr_v, &yf_v);
            close_f16(&format!("bn3d f16 rm {dims:?}"), &read1(bn_ref.running_mean.value_sync()), &read1(bn_fused.running_mean.value_sync()));
            close_f16(&format!("bn3d f16 rv {dims:?}"), &read1(bn_ref.running_var.value_sync()), &read1(bn_fused.running_var.value_sync()));
            if slope == 1.0 || yr_v.iter().zip(&yf_v).all(|(a, b)| (*a < 0.0) == (*b < 0.0)) {
                close_f16(&format!("bn3d f16 xgrad {dims:?}"), &read5(xa_r.grad(&g_r).unwrap()), &read5(xa_f.grad(&g_f).unwrap()));
                close_f16(&format!("bn3d f16 ggrad {dims:?}"), &read1(bn_ref.gamma.val().grad(&g_r).unwrap()), &read1(bn_fused.gamma.val().grad(&g_f).unwrap()));
                close_f16(&format!("bn3d f16 bgrad {dims:?}"), &read1(bn_ref.beta.val().grad(&g_r).unwrap()), &read1(bn_fused.beta.val().grad(&g_f).unwrap()));
            }
            set_stock(true);
            let e_r = read5(batch_norm3d_act(&bn_ref.valid(), x16.clone(), slope));
            set_stock(false);
            let e_f = read5(batch_norm3d_act(&bn_fused.valid(), x16, slope));
            close_f16(&format!("bn3d f16 eval {dims:?}"), &e_r, &e_f);
        }
        set_stock(false);
        set_amp(true);
    }

    #[test]
    fn the_fastest_form_is_kept() {
        let _guard = TEST_LOCK.lock().unwrap();
        let dev = Device::flex();
        let one = |v: f32| Tensor::<1>::from_floats([v], &dev).try_into_primitive::<Flex>().unwrap();
        let read = |t: FloatTensor<Flex>| Tensor::<1>::from_primitive::<Flex>(t).into_data().convert::<f32>().try_into_vec::<f32>().unwrap()[0];
        let device = one(0.0).device();
        let calls = std::cell::Cell::new(0);
        let forms = || -> Vec<Form<'_, Flex>> {
            vec![
                (
                    "slow",
                    Box::new(|| {
                        std::thread::sleep(std::time::Duration::from_millis(30));
                        Some(one(1.0))
                    }),
                ),
                ("missing", Box::new(|| None)),
                // Fastest of all, but wrong: left out.
                ("wrong", Box::new(|| Some(one(1.5)))),
                (
                    "fast",
                    Box::new(|| {
                        calls.set(calls.get() + 1);
                        Some(one(1.0 + 1e-5))
                    }),
                ),
            ]
        };
        let key = || "test the_fastest_form_is_kept".to_string();
        assert_eq!(read(pick::<Flex>(Op::Forward, false, TOLERANCE, key, &|_| 0, &device, forms())), 1.0);
        assert_eq!(read(pick::<Flex>(Op::Forward, true, TOLERANCE, key, &|_| 7, &device, forms())), 1.0 + 1e-5);
        assert_eq!(calls.get(), 3);
        assert_eq!(read(pick::<Flex>(Op::Forward, true, TOLERANCE, key, &|_| 7, &device, forms())), 1.0 + 1e-5);
        assert_eq!(calls.get(), 4);
        let kept = choices().into_iter().find(|(k, _)| *k == key()).unwrap().1;
        assert_eq!((kept.name, kept.bytes, kept.ms.len()), ("fast", 7, 2));
        assert_eq!(kept.off.iter().map(|o| o.0).collect::<Vec<_>>(), vec!["wrong"]);
        assert!((kept.off[0].1 - 0.5).abs() < 1e-6);
    }

    #[test]
    fn slabs_fit_the_budget() {
        let (x, g) = (Shape::new([4, 16, 48, 48, 48]), Shape::new([4, 16, 48, 48, 48]));
        assert_eq!(tile_plan(&x, &g, 27, 4, 256 << 20), (16, 16 * 4 * 27 * 16 * 48 * 48 * 4));
        assert_eq!(tile_plan(&x, &g, 27, 4, 1).0, 1);
        assert_eq!(tile_plan(&x, &g, 27, 4, usize::MAX).0, 48);
        assert_eq!(inside(0, 6, 1, 1, 0, 6), Some((1, 5)));
        assert_eq!(inside(2, 6, 1, 1, 0, 6), Some((0, 4)));
        assert_eq!(inside(0, 6, 1, 1, 2, 4), Some((2, 3)));
        assert_eq!(inside(1, 7, 2, 0, 0, 3), Some((0, 2)));
    }

    #[test]
    fn depth_slabs_match_full_weight_backward() {
        let dev = Device::flex();
        let normal = Distribution::Normal(0.0, 1.0);
        let raw = |t: &Tensor<5>| t.clone().try_into_primitive::<Flex>().unwrap();
        let read = |t: FloatTensor<Flex>| Tensor::<5>::from_primitive::<Flex>(t).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();

        for (channels, kernel, stride, pad, side, batch) in [
            ([3, 4], 3, 1, 1, [7, 5, 6], 2),
            ([1, 4], 3, 1, 1, [8, 4, 4], 2),
            ([2, 3], 3, 1, 0, [6, 5, 5], 1),
            ([4, 4], 2, 2, 0, [8, 4, 6], 2),
            ([2, 2], 3, 2, 1, [7, 5, 5], 2),
            ([4, 1], 1, 1, 0, [5, 4, 4], 2),
        ] {
            let od = (side[0] + 2 * pad - kernel) / stride + 1;
            let oh = (side[1] + 2 * pad - kernel) / stride + 1;
            let ow = (side[2] + 2 * pad - kernel) / stride + 1;
            let x = Tensor::<5>::random([batch, channels[0], side[0], side[1], side[2]], normal, &dev);
            let w = Tensor::<5>::zeros([channels[1], channels[0], kernel, kernel, kernel], &dev);
            let g = Tensor::<5>::random([batch, channels[1], od, oh, ow], normal, &dev);
            let want = read(Flex::conv3d_weight_backward(raw(&x), raw(&w), raw(&g), options(stride, pad)));
            let [ci, co] = channels;
            let [_, h, w_dim] = side;
            let k3 = kernel * kernel * kernel;

            for z_step in [1usize, 2, 3] {
                let mut got = vec![0.0f32; co * ci * k3];
                for b in 0..batch {
                    for z0 in (0..od).step_by(z_step) {
                        let z1 = (z0 + z_step).min(od);
                        let Some((in_z0, in_z1, pad_z)) = wgrad_depth_slab(z0, z1, side[0], kernel, stride, pad, 1) else {
                            continue;
                        };
                        let d_sub = in_z1 - in_z0;
                        let slab_od = z1 - z0;
                        let xs = x.clone().slice([b..b + 1, 0..ci, in_z0..in_z1, 0..h, 0..w_dim]).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
                        let gs = g.clone().slice([b..b + 1, 0..co, z0..z1, 0..oh, 0..ow]).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();

                        for oz_local in 0..slab_od {
                            let oz = z0 + oz_local;
                            for kz in 0..kernel {
                                let orig = (oz * stride + kz) as isize - pad as isize;
                                let sub = (oz_local * stride + kz) as isize - pad_z as isize;
                                let orig_ok = orig >= 0 && (orig as usize) < side[0];
                                let sub_ok = sub >= 0 && (sub as usize) < d_sub;
                                assert_eq!(sub_ok, orig_ok, "bounds mismatch at oz={oz} kz={kz}");
                                if !sub_ok {
                                    continue;
                                }
                                let iz = sub as usize;
                                assert_eq!(in_z0 + iz, orig as usize);
                                for oy in 0..oh {
                                    for ky in 0..kernel {
                                        let iy = (oy * stride + ky) as isize - pad as isize;
                                        if iy < 0 || (iy as usize) >= h {
                                            continue;
                                        }
                                        let iy = iy as usize;
                                        for ox in 0..ow {
                                            for kx in 0..kernel {
                                                let ix = (ox * stride + kx) as isize - pad as isize;
                                                if ix < 0 || (ix as usize) >= w_dim {
                                                    continue;
                                                }
                                                let ix = ix as usize;
                                                let tap = (kz * kernel + ky) * kernel + kx;
                                                for o_ch in 0..co {
                                                    let gv = gs[((o_ch * slab_od + oz_local) * oh + oy) * ow + ox];
                                                    for i_ch in 0..ci {
                                                        let xv = xs[((i_ch * d_sub + iz) * h + iy) * w_dim + ix];
                                                        got[(o_ch * ci + i_ch) * k3 + tap] += gv * xv;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                close(
                    &format!("depth_slab z_step={z_step} {channels:?} k{kernel} s{stride} p{pad} d={}", side[0]),
                    &want,
                    &got,
                );
            }
        }
    }

    #[cfg(feature = "train-cpu")]
    #[test]
    fn rfft3_cut_and_l2_match_dft3_forward_and_backward() {
        let _guard = TEST_LOCK.lock().unwrap();
        set_kernels(true);
        let (flex, cube) = (Device::flex(), Device::cpu());
        let flex_ad = flex.clone().autodiff();
        let normal = Distribution::Normal(0.0, 1.0);
        let read4 = |t: Tensor<4>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let n = 8usize;
        let b = 2usize;
        let (c_f, s_f) = crate::wedge::dft(n, &flex_ad);
        let s_f_neg = s_f.clone().neg();
        let n3 = (n * n * n) as f32;

        // Deliberately asymmetric random real mask/weights to verify Hermitian symmetrization.
        let x_f = Tensor::<4>::random([b, n, n, n], normal, &flex);
        let g_f = Tensor::<4>::random([b, n, n, n], normal, &flex);
        let w_asym_batch = Tensor::<4>::random([b, n, n, n], Distribution::Uniform(0.1, 2.0), &flex);
        let m_asym_one = Tensor::<4>::random([1, n, n, n], Distribution::Uniform(0.0, 1.0), &flex);

        // Reference full-DFT spectral_cut forward + backward (on Flex Autodiff).
        let x_ref = x_f.clone().autodiff().require_grad();
        let (re, im) = crate::wedge::dft3(x_ref.clone(), None, &c_f, &s_f);
        let y_ref = crate::wedge::idft3_real(re * m_asym_one.clone().autodiff(), im * m_asym_one.clone().autodiff(), &c_f, &s_f_neg) / n3;
        let gr_ref = (y_ref.clone() * g_f.clone().autodiff()).sum().backward();
        let y_ref_v = read4(y_ref.inner());
        let gx_ref_v = read4(x_ref.grad(&gr_ref).unwrap());

        // Fast native cubek-fft rfft3_cut forward + analytic backward (on Cube CPU Autodiff).
        let x_cb = x_f.clone().to_device(&cube).autodiff().require_grad();
        let m_cb = m_asym_one.clone().to_device(&cube).autodiff();
        let g_cb = g_f.clone().to_device(&cube).autodiff();
        assert!(can_rfft3_4d(&x_cb));
        let y_cb = rfft3_cut(x_cb.clone(), &m_cb);
        let gr_cb = (y_cb.clone() * g_cb).sum().backward();
        close("rfft3_cut fwd", &y_ref_v, &read4(y_cb.inner()));
        close("rfft3_cut bwd", &gx_ref_v, &read4(x_cb.grad(&gr_cb).unwrap()));

        // Reference full-DFT spectral L2 forward + backward with asymmetric per-batch weights.
        let e_ref = x_f.clone().autodiff().require_grad();
        let (re2, im2) = crate::wedge::dft3(e_ref.clone(), None, &c_f, &s_f);
        let l_ref = ((re2.clone() * re2 + im2.clone() * im2) * w_asym_batch.clone().autodiff()).sum();
        let gl_ref = (l_ref.clone() * 0.37f32).backward();
        let l_ref_val: f32 = l_ref.inner().into_scalar();
        let ge_ref_v = read4(e_ref.grad(&gl_ref).unwrap());

        // Fast native cubek-fft rfft3_spectral_l2 forward + analytic backward.
        let e_cb = x_f.to_device(&cube).autodiff().require_grad();
        let w_cb = w_asym_batch.to_device(&cube).autodiff();
        let l_cb = rfft3_spectral_l2(e_cb.clone(), w_cb);
        let gl_cb = (l_cb.clone() * 0.37f32).backward();
        let l_cb_val: f32 = l_cb.inner().into_scalar();
        assert!((l_ref_val - l_cb_val).abs() <= 1e-3 * l_ref_val.abs().max(1.0), "rfft3_l2 fwd: ref={l_ref_val} got={l_cb_val}");
        close("rfft3_l2 bwd", &ge_ref_v, &read4(e_cb.grad(&gl_cb).unwrap()));
    }
}
