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
use burn::backend::{backend_extension, Autodiff, Backend, Cube, Dispatch, Flex, TensorMetadata};
use burn::module::{Module, ModuleVisitor, Param};
use burn::nn::conv::Conv3d;
use burn::optim::{Adam, AdamConfig, AdamState, GradientsParams, LearningRate, ModuleOptimizer, Optimizer};
use burn::tensor::ops::ConvOptions;
use burn::tensor::{DType, Device, Distribution, FloatDType, Shape, Slice, Tensor};

/// 0: not read yet, 1: the gradients of this module, 2: Burn's.
static MODE: AtomicU8 = AtomicU8::new(0);

fn stock() -> bool {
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

/// 0: not read yet, 1: AMP on f16-MMA GPUs (default), 2: disabled, 3: forced on any f16 Cube device.
static AMP: AtomicU8 = AtomicU8::new(0);

fn amp_state() -> u8 {
    match AMP.load(Ordering::Relaxed) {
        0 => {
            let s = match std::env::var("TMV_CONV_AMP").ok().as_deref().map(str::trim) {
                Some("0") => 2,
                Some(v) if v.eq_ignore_ascii_case("force") => 3,
                _ => 1,
            };
            AMP.store(s, Ordering::Relaxed);
            s
        }
        s => s,
    }
}

/// Whether `f16` mixed precision is enabled (`TMV_CONV_AMP=0` turns it off; default `true`).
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

fn supports_f16_storage(dev: &Device) -> bool {
    #[cfg(not(feature = "train-fusion"))]
    if let burn::backend::DispatchDevice::Cube(d) = dev.as_dispatch().clone().inner() {
        return cube::supports_f16_client(&d.client());
    }
    #[cfg(feature = "train-fusion")]
    let _ = dev;
    false
}

/// Whether `f16` mixed precision runs on `dev` right now.
pub fn amp_active_on(dev: &Device) -> bool {
    if plain() || !fused() || !kernels_enabled() {
        return false;
    }
    match amp_state() {
        1 => has_f16_mma(dev),
        3 => supports_f16_storage(dev),
        _ => false,
    }
}

/// Casts `x` (`F32`) to `F16` when AMP is active on its device (differentiable:
/// casts gradients back `F16 -> F32` in backward); no-op otherwise.
pub fn to_amp<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    if amp_active_on(&x.device()) {
        x.cast(DType::F16)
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

/// What a backend has beside Burn's defaults.
pub trait Algo: Backend {
    /// Whether timing the forms on this device says anything.
    fn tunes() -> bool {
        false
    }
    /// Burn's implicit-GEMM convolution, where the device has one.
    fn gemm_forward(_x: FloatTensor<Self>, _weight: FloatTensor<Self>, _bias: Option<FloatTensor<Self>>, _options: ConvOptions<3>) -> Option<FloatTensor<Self>> {
        None
    }
    fn gemm_x_grad(_grad: FloatTensor<Self>, _weight: FloatTensor<Self>, _x: Shape, _options: ConvOptions<3>) -> Option<FloatTensor<Self>> {
        None
    }
    fn gemm_weight_grad(_x: FloatTensor<Self>, _grad: FloatTensor<Self>, _weight: Shape, _options: ConvOptions<3>) -> Option<FloatTensor<Self>> {
        None
    }
    /// Batched-matmul weight gradient with a single-kernel im2col per slab.
    fn tiles_weight_grad(_x: FloatTensor<Self>, _weight: Shape, _grad: FloatTensor<Self>, _stride: usize, _pad: usize, _budget: usize) -> Option<FloatTensor<Self>> {
        None
    }
    /// The weight gradient by this module's own kernel (`cube::tmv_wgrad_4`).
    fn kernel_weight_grad(_x: FloatTensor<Self>, _grad: FloatTensor<Self>, _weight: Shape, _stride: usize, _pad: usize) -> Option<FloatTensor<Self>> {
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

impl Algo for Flex {}

#[cfg(feature = "train-fusion")]
impl Algo for Cube {}

#[cfg(not(feature = "train-fusion"))]
mod cube {
    use super::*;
    use burn::backend::ops::{ActivationOps, FloatTensorOps};
    use burn::tensor::DType;
    use burn_cubecl::cubecl;
    use burn_cubecl::cubecl::ir::{AddressType, ElemType, FloatKind, VectorSize};
    use burn_cubecl::cubecl::prelude::*;
    use burn_cubecl::cubecl::std::tensor::layout::linear::{LinearView, LinearViewMut};
    use burn_cubecl::cubecl::{calculate_cube_count_elemwise, tensor_vector_size_parallel};
    use burn_cubecl::kernel::conv::{conv_data_backward, conv_forward, conv_weight_backward, ConvStrategy};
    use burn_cubecl::kernel::matmul::{matmul, MatmulStrategy};
    use burn_cubecl::kernel::{into_contiguous, untile};
    use burn_cubecl::ops::numeric::{empty_device_contiguous_dtype, empty_device_dtype};
    use burn_cubecl::tensor::CubeTensor;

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

    fn supported_dtype(dtype: DType) -> bool {
        matches!(dtype, DType::F32 | DType::F16)
    }

    fn elem_type(dtype: DType) -> ElemType {
        match dtype {
            DType::F16 => ElemType::Float(FloatKind::F16),
            _ => ElemType::Float(FloatKind::F32),
        }
    }

    /// CUDA answers a convolution it has no matrix kernel for with an error
    /// (and the caller takes another form). On wgpu (Metal, Vulkan) only
    /// what the device lists is tried: f32 or f16 matrix instructions.
    fn has(t: &CubeTensor) -> bool {
        if !t.client.name().starts_with("wgpu") {
            return true;
        }
        let mm = &t.client.properties().features.matmul;
        match t.dtype {
            DType::F32 => {
                let f32_el = ElemType::Float(FloatKind::F32);
                mm.cmma.iter().any(|c| c.a_type == f32_el && c.b_type == f32_el && c.cd_type == f32_el)
            }
            DType::F16 => {
                let f16_el = ElemType::Float(FloatKind::F16);
                mm.cmma.iter().any(|c| c.a_type == f16_el && c.b_type == f16_el)
            }
            _ => false,
        }
    }

    fn wgrad_gemm_enabled() -> bool {
        static ON: AtomicU8 = AtomicU8::new(0);
        match ON.load(Ordering::Relaxed) {
            0 => {
                let on = std::env::var("TMV_CONV_WGRAD_GEMM").is_ok_and(|v| v.trim() == "1");
                ON.store(if on { 1 } else { 2 }, Ordering::Relaxed);
                on
            }
            v => v == 1,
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
        let p_new = p.read(i) - step_dir * Vector::new(lr);
        m1.write(i, m1_new);
        m2.write(i, m2_new);
        p.write(i, p_new);
    }

    /// Builds one slab of `tiles` columns `[m·n, oh·ow, taps·ci]` directly from
    /// contiguous NDHWC `x` `[n, d, h, w, ci]`.
    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_im2col_slab<F: Float, N: Size>(
        x: LinearView<'_, Vector<F, N>>,
        mut cols: LinearViewMut<'_, Vector<F, N>>,
        n: usize,
        d: usize,
        h: usize,
        w: usize,
        z0: usize,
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
        let mn = t1 / spatial;

        let ox = yx % ow;
        let oy = yx / ow;
        let b = mn % n;
        let oz = z0 + mn / n;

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

    /// As `tmv_wgrad_1`, a thread for 4 input channels times 4 output channels:
    /// 8 values read for 16 products, accumulated in `f32`, with branch-free inner bounds.
    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_wgrad_4<F: Float>(
        x: LinearView<'_, F>,
        grad: LinearView<'_, F>,
        mut out: LinearViewMut<'_, f32>,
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
        let cq = ci / 4;
        let oq = co / 4;
        let taps = kd * kh * kw;
        let o = (i % oq) * 4;
        let c = ((i / oq) % cq) * 4;
        let tap = (i / (oq * cq)) % taps;
        let p = i / (oq * cq * taps);
        let kx = tap % kw;
        let ky = (tap / kw) % kh;
        let kz = tap / (kw * kh);
        let z = p % od;
        let b = p / od;
        let mut a00 = 0.0f32;
        let mut a01 = 0.0f32;
        let mut a02 = 0.0f32;
        let mut a03 = 0.0f32;
        let mut a10 = 0.0f32;
        let mut a11 = 0.0f32;
        let mut a12 = 0.0f32;
        let mut a13 = 0.0f32;
        let mut a20 = 0.0f32;
        let mut a21 = 0.0f32;
        let mut a22 = 0.0f32;
        let mut a23 = 0.0f32;
        let mut a30 = 0.0f32;
        let mut a31 = 0.0f32;
        let mut a32 = 0.0f32;
        let mut a33 = 0.0f32;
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
                    let gi = (grow + ox) * co + o;
                    let xi = (xrow + xx) * ci + c;
                    let g0 = f32::cast_from(grad.read(gi));
                    let g1 = f32::cast_from(grad.read(gi + 1));
                    let g2 = f32::cast_from(grad.read(gi + 2));
                    let g3 = f32::cast_from(grad.read(gi + 3));
                    let x0 = f32::cast_from(x.read(xi));
                    let x1 = f32::cast_from(x.read(xi + 1));
                    let x2 = f32::cast_from(x.read(xi + 2));
                    let x3 = f32::cast_from(x.read(xi + 3));
                    a00 += x0 * g0;
                    a01 += x0 * g1;
                    a02 += x0 * g2;
                    a03 += x0 * g3;
                    a10 += x1 * g0;
                    a11 += x1 * g1;
                    a12 += x1 * g2;
                    a13 += x1 * g3;
                    a20 += x2 * g0;
                    a21 += x2 * g1;
                    a22 += x2 * g2;
                    a23 += x2 * g3;
                    a30 += x3 * g0;
                    a31 += x3 * g1;
                    a32 += x3 * g2;
                    a33 += x3 * g3;
                }
            }
        }
        let at = ((p * taps + tap) * ci + c) * co + o;
        out.write(at, a00);
        out.write(at + 1, a01);
        out.write(at + 2, a02);
        out.write(at + 3, a03);
        out.write(at + co, a10);
        out.write(at + co + 1, a11);
        out.write(at + co + 2, a12);
        out.write(at + co + 3, a13);
        out.write(at + 2 * co, a20);
        out.write(at + 2 * co + 1, a21);
        out.write(at + 2 * co + 2, a22);
        out.write(at + 2 * co + 3, a23);
        out.write(at + 3 * co, a30);
        out.write(at + 3 * co + 1, a31);
        out.write(at + 3 * co + 2, a32);
        out.write(at + 3 * co + 3, a33);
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
            let (slabs, _) = tile_plan(&x.shape(), &grad.shape(), taps, dtype.size(), budget);
            let x_ndhwc = into_contiguous(Cube::float_permute(x, &[0, 2, 3, 4, 1]));
            let grad_dn = Cube::float_reshape(into_contiguous(Cube::float_permute(grad, &[2, 0, 1, 3, 4])), Shape::new([od, n, co, oh * ow]));
            let v_x = vec_size(&x_ndhwc);
            let mut sum: Option<CubeTensor> = None;
            for z0 in (0..od).step_by(slabs) {
                let z1 = (z0 + slabs).min(od);
                let m = z1 - z0;
                let cols = fresh_contiguous(&x_ndhwc, Shape::new([m * n, oh * ow, taps * ci]), dtype);
                let v = v_x.min(vec_size(&cols));
                let iv = ci / v as usize;
                let units = m * n * oh * ow * taps * iv;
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
                        n,
                        d,
                        h,
                        w,
                        z0,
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
                let slice = if z0 == 0 && z1 == od {
                    grad_dn.clone()
                } else {
                    Cube::float_slice(grad_dn.clone(), &[Slice::from(z0..z1), all(n), all(co), all(oh * ow)])
                };
                let part = Cube::float_reshape(slice, Shape::new([m * n, co, oh * ow]));
                let prod = if dtype == DType::F32 {
                    Cube::float_matmul(part, cols)
                } else {
                    match matmul(part.clone(), cols.clone(), None, MatmulStrategy::default(), DType::F32) {
                        Ok(p) => p,
                        Err(_) => Cube::float_matmul(
                            Cube::float_cast(part, FloatDType::F32),
                            Cube::float_cast(cols, FloatDType::F32),
                        ),
                    }
                };
                let part = Cube::float_sum_dim(prod, 0);
                sum = Some(match sum {
                    Some(s) => Cube::float_add(s, part),
                    None => part,
                });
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
            // Channels last: when activations stay NDHWC across layers, into_contiguous is a no-op.
            let x = into_contiguous(Cube::float_permute(x, &[0, 2, 3, 4, 1]));
            let grad = into_contiguous(Cube::float_permute(grad, &[0, 2, 3, 4, 1]));
            let out = fresh_contiguous(&x, Shape::new([n * od, taps * ci * co]), DType::F32);
            let four = ci % 4 == 0 && co % 4 == 0;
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
        fn gemm_forward(x: CubeTensor, weight: CubeTensor, bias: Option<CubeTensor>, options: ConvOptions<3>) -> Option<CubeTensor> {
            if !has(&x) {
                return None;
            }
            if let Ok(out) = conv_forward::<3>(x.clone(), weight.clone(), bias.clone(), options.clone(), ConvStrategy::ImplicitGemm) {
                return Some(out);
            }
            // In f16 with C_out >= 64, cubek-convolution stages `bias` in an f32
            // accumulator tile that exceeds 48 KB shared memory; running `ImplicitGemm`
            // without `bias` (`AccumulatorOperand::Absent`) avoids that stage and adds
            // `bias` in-place in NDHWC order.
            let bias = bias?;
            let co = bias.meta.shape().num_elements();
            let out = conv_forward::<3>(x, weight, None, options, ConvStrategy::ImplicitGemm).ok()?;
            Some(Cube::float_add(out, Cube::float_reshape(bias, Shape::new([1, co, 1, 1, 1]))))
        }
        fn gemm_x_grad(grad: CubeTensor, weight: CubeTensor, x: Shape, options: ConvOptions<3>) -> Option<CubeTensor> {
            if !has(&grad) {
                return None;
            }
            conv_data_backward::<3>(grad, weight, x, options, ConvStrategy::ImplicitGemm).ok()
        }
        fn gemm_weight_grad(x: CubeTensor, grad: CubeTensor, weight: Shape, options: ConvOptions<3>) -> Option<CubeTensor> {
            if !wgrad_gemm_enabled() || !has(&x) {
                return None;
            }
            let out = conv_weight_backward::<3>(x, grad, weight, options, ConvStrategy::ImplicitGemm).ok()?;
            Some(if out.dtype != DType::F32 {
                Cube::float_cast(out, FloatDType::F32)
            } else {
                out
            })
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

    pub(super) fn adam_step<const D: usize>(
        lr: f64,
        beta1: f32,
        beta2: f32,
        eps: f32,
        inv_scale: f32,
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

fn tol_for(dtype: DType) -> f64 {
    match dtype {
        DType::F16 => TOLERANCE_F16,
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
}

fn all(n: usize) -> Slice {
    Slice::from(0..n)
}

/// The convolution of a training step.
fn forward<B: Algo>(x: FloatTensor<B>, weight: FloatTensor<B>, bias: FloatTensor<B>, stride: usize, pad: usize) -> FloatTensor<B> {
    let (device, dtype) = (x.device(), x.dtype());
    let tol = tol_for(dtype);
    let (xs, ws, bs) = (x.shape(), weight.shape(), bias.shape());
    let k = key::<B>("fwd", &xs, &ws, stride, pad, dtype, &device);
    if needs_tune(Op::Forward, B::tunes(), 2, &k) {
        let dist = Distribution::Uniform(-1.0, 1.0);
        let (px, pw, pb) = (
            B::float_random(xs.clone(), dist, &device, dtype.into()),
            B::float_random(ws.clone(), dist, &device, dtype.into()),
            B::float_random(bs, dist, &device, dtype.into()),
        );
        let ref_out = (dtype != DType::F32).then(|| {
            B::conv3d(
                B::float_cast(px.clone(), FloatDType::F32),
                B::float_cast(pw.clone(), FloatDType::F32),
                Some(B::float_cast(pb.clone(), FloatDType::F32)),
                options(stride, pad),
            )
        });
        let probes: Vec<Form<'_, B>> = vec![
            ("direct", Box::new(|| Some(B::conv3d(px.clone(), pw.clone(), Some(pb.clone()), options(stride, pad))))),
            ("gemm", Box::new(|| B::gemm_forward(px.clone(), pw.clone(), Some(pb.clone()), options(stride, pad)))),
        ];
        let _ = pick_against::<B>(Op::Forward, true, tol, ref_out, || k.clone(), &|_| 0, &device, probes);
    }
    let forms: Vec<Form<'_, B>> = vec![
        ("direct", Box::new(|| Some(B::conv3d(x.clone(), weight.clone(), Some(bias.clone()), options(stride, pad))))),
        ("gemm", Box::new(|| B::gemm_forward(x.clone(), weight.clone(), Some(bias.clone()), options(stride, pad)))),
    ];
    pick::<B>(Op::Forward, B::tunes(), tol, || k, &|_| 0, &device, forms)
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
    let k = key::<B>("xgrad", &xs, &ws, stride, pad, dtype, &device);
    let single = stride != 1 || pad >= kd.min(kh).min(kw);
    if !single && needs_tune(Op::XGrad, B::tunes(), 3, &k) {
        let dist = Distribution::Uniform(-1.0, 1.0);
        let (pw, pg) = (
            B::float_random(ws.clone(), dist, &device, dtype.into()),
            B::float_random(gs, dist, &device, dtype.into()),
        );
        let ref_out = (dtype != DType::F32).then(|| {
            x_grad_flip::<B>(
                B::float_cast(pw.clone(), FloatDType::F32),
                B::float_cast(pg.clone(), FloatDType::F32),
                pad,
            )
        });
        let probes: Vec<Form<'_, B>> = vec![
            ("flip", Box::new(|| Some(x_grad_flip::<B>(pw.clone(), pg.clone(), pad)))),
            (
                "flip-gemm",
                Box::new(|| {
                    let (w, opts) = turned::<B>(pw.clone(), pad);
                    B::gemm_forward(pg.clone(), w, None, opts)
                }),
            ),
            ("gemm", Box::new(|| B::gemm_x_grad(pg.clone(), pw.clone(), xs.clone(), options(stride, pad)))),
        ];
        let _ = pick_against::<B>(Op::XGrad, true, tol, ref_out, || k.clone(), &|_| 0, &device, probes);
    }
    let forms: Vec<Form<'_, B>> = if single {
        vec![("burn", Box::new(|| Some(B::conv3d_x_backward(x.clone(), weight.clone(), grad.clone(), options(stride, pad)))))]
    } else {
        vec![
            ("flip", Box::new(|| Some(x_grad_flip::<B>(weight.clone(), grad.clone(), pad)))),
            (
                "flip-gemm",
                Box::new(|| {
                    let (weight, options) = turned::<B>(weight.clone(), pad);
                    B::gemm_forward(grad.clone(), weight, None, options)
                }),
            ),
            ("gemm", Box::new(|| B::gemm_x_grad(grad.clone(), weight.clone(), xs.clone(), options(stride, pad)))),
        ]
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
    let grouped_ok = grouped_bytes(&xs, &gs, kd, 4) <= 4 * budget;
    let bytes = |name: &str| match name {
        "grouped" => grouped_bytes(&xs, &gs, kd, 4),
        "tiles" => tile_plan(&xs, &gs, kd * kh * kw, elem, budget).1,
        "kernel" => 4 * xs.dims::<5>()[0] * gs.dims::<5>()[2] * shape.num_elements(),
        _ => 0,
    };
    let k = key::<B>("wgrad", &xs, &shape, stride, pad, dtype, &device);
    let n_forms = 3 + usize::from(grouped_ok);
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
        probes.push(("gemm", Box::new(|| B::gemm_weight_grad(px.clone(), pg.clone(), shape.clone(), options(stride, pad)))));
        probes.push(("kernel", Box::new(|| B::kernel_weight_grad(px.clone(), pg.clone(), shape.clone(), stride, pad))));
        let _ = pick::<B>(Op::WeightGrad, true, tol, || k.clone(), &bytes, &device, probes);
    }
    let mut forms: Vec<Form<'_, B>> = vec![];
    if grouped_ok {
        forms.push(("grouped", Box::new(|| Some(weight_grad_grouped::<B>(x.clone(), shape.clone(), grad.clone(), stride, pad)))));
    }
    forms.push(("tiles", Box::new(|| Some(weight_grad_tiles::<B>(x.clone(), shape.clone(), grad.clone(), stride, pad, budget)))));
    forms.push(("gemm", Box::new(|| B::gemm_weight_grad(x.clone(), grad.clone(), shape.clone(), options(stride, pad)))));
    forms.push(("kernel", Box::new(|| B::kernel_weight_grad(x.clone(), grad.clone(), shape.clone(), stride, pad))));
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
        #[cfg(not(feature = "train-fusion"))]
        if !plain() && fused() && kernels_enabled() && tensor.dtype() == DType::F32 && tensor.device() != Device::flex() {
            return cube::adam_step(lr, self.beta1, self.beta2, self.eps, inv_scale, tensor, grad, state);
        }
        let grad = if inv_scale != 1.0 { grad * inv_scale } else { grad };
        self.fallback.step(lr, tensor, grad, state)
    }

    fn to_device<const D: usize>(state: Self::State<D>, device: &Device) -> Self::State<D> {
        <Adam as Optimizer>::to_device(state, device)
    }
}

/// Adam optimizer (`AdamConfig::new()`) using a single in-place CubeCL kernel
/// per parameter when custom kernels and fusion are enabled.
pub fn adam() -> ModuleOptimizer {
    let cfg = AdamConfig::new();
    ModuleOptimizer::from(FusedAdam {
        fallback: cfg.build(),
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-5,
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

    /// Records whether AMP is active on `dev` for the upcoming backward pass and
    /// returns the loss scale factor to multiply (`1.0` when AMP is off).
    pub fn prepare_scale(&mut self, dev: &Device) -> f32 {
        if amp_active_on(dev) {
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

    #[test]
    fn the_fastest_form_is_kept() {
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
}
