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
//! * forward: `direct`, or `cubek`'s implicit-GEMM routines (`gemm`, `gemm-mma`,
//!   `gemm-async`, `gemm-async-mma`) where the device has matrix instructions;
//! * input gradient (stride 1): the convolution of the output gradient by
//!   the flipped kernel with its channel axes swapped, through the direct
//!   kernel (`flip`) or the GEMM routines (`flip-gemm*`), or `cubek`'s own
//!   backward-data GEMM routines (`gemm*`);
//! * weight gradient: `grouped` (the depth axis in the groups of a 2D direct
//!   convolution: D times the threads, 1/D the loop; best for few channels),
//!   `tiles` (grouped-K batched matrix products with the input's columns built
//!   in one CubeCL kernel slab by slab within `TMV_CONV_TILE_MB`, 256 by
//!   default, and zero-copy NHWC gradient views), `gemm*` (`cubek`'s
//!   Tensor-Core implicit-GEMM backward-weight routines with explicit
//!   `(m, n, k)` bounds checks, pre-padded `n`, corrected operand strides, and
//!   zero-copy Split-K for f32 precision; `TMV_CONV_WGRAD_GEMM=0` turns them
//!   off), or `kernel` (this module's CubeCL weight-gradient kernel with no
//!   column matrix).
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
use burn::nn::conv::Conv3d;
use burn::optim::{Adam, AdamConfig, AdamState, LearningRate, ModuleOptimizer, Optimizer};
use burn::tensor::ops::ConvOptions;
use burn::tensor::{Device, Distribution, Shape, Slice, Tensor};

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
    let [b, c, d, h, w] = grad.shape().dims();
    let (d, h, w) = (d / 2, h / 2, w / 2);
    let grad = B::float_reshape(grad, Shape::new([b, c, d, 2, h, 2, w, 2]));
    let grad = B::float_sum_dim(B::float_sum_dim(B::float_sum_dim(grad, 7), 5), 3);
    B::float_reshape(grad, Shape::new([b, c, d, h, w]))
}

fn bias_grad_plain<B: Backend>(grad: FloatTensor<B>, shape: Shape) -> FloatTensor<B> {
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

    fn wgrad_split_k() -> usize {
        static SPLIT: AtomicUsize = AtomicUsize::new(0);
        match SPLIT.load(Ordering::Relaxed) {
            0 => {
                let v = std::env::var("TMV_CONV_WGRAD_SPLIT_K")
                    .ok()
                    .and_then(|s| s.trim().parse::<usize>().ok())
                    .filter(|&v| v > 0)
                    .unwrap_or(65_536);
                SPLIT.store(v, Ordering::Relaxed);
                v
            }
            v => v,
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
    fn fresh_contiguous(like: &CubeTensor, shape: Shape) -> CubeTensor {
        empty_device_contiguous_dtype(like.client.clone(), like.device.clone(), shape, DType::F32)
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
    ///    `SimpleAlgorithm::expand_blueprint` skips `adjust_dtypes` on `BlueprintStrategy::Forced`),
    ///    preventing out-of-bounds corruption under `Transpose<WeightLayout>` and `Transpose<OutLayout>`.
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
    fn tmv_leaky<N: Size>(x: LinearView<'_, Vector<f32, N>>, mut out: LinearViewMut<'_, Vector<f32, N>>, slope: f32) {
        if !out.is_in_bounds(ABSOLUTE_POS) {
            terminate!();
        }
        let v = x.read(ABSOLUTE_POS);
        let zero = Vector::new(0.0f32);
        out.write(ABSOLUTE_POS, select_many(v.less_than(&zero), v * Vector::new(slope), v));
    }

    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_leaky_grad<N: Size>(
        y: LinearView<'_, Vector<f32, N>>,
        grad: LinearView<'_, Vector<f32, N>>,
        mut out: LinearViewMut<'_, Vector<f32, N>>,
        slope: f32,
    ) {
        if !out.is_in_bounds(ABSOLUTE_POS) {
            terminate!();
        }
        let yv = y.read(ABSOLUTE_POS);
        let gv = grad.read(ABSOLUTE_POS);
        let zero = Vector::new(0.0f32);
        out.write(ABSOLUTE_POS, select_many(yv.less_than(&zero), gv * Vector::new(slope), gv));
    }

    /// `x` is contiguous `[Outer, d, h, w, iv·N]`, `out` `[Outer, 2d, 2h, 2w, iv·N]`.
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_double<N: Size>(
        x: LinearView<'_, Vector<f32, N>>,
        mut out: LinearViewMut<'_, Vector<f32, N>>,
        d: usize,
        h: usize,
        w: usize,
        iv: usize,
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
    fn tmv_halve<N: Size>(
        grad: LinearView<'_, Vector<f32, N>>,
        mut out: LinearViewMut<'_, Vector<f32, N>>,
        d: usize,
        h: usize,
        w: usize,
        iv: usize,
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
                sum += grad.read(row) + grad.read(row + iv);
            }
        }
        out.write(i, sum);
    }

    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_bgrad_part<N: Size>(
        grad: LinearView<'_, Vector<f32, N>>,
        mut part: LinearViewMut<'_, Vector<f32, N>>,
        total_vecs: usize,
        units: usize,
        steps: usize,
    ) {
        let i = ABSOLUTE_POS;
        if !part.is_in_bounds(i) {
            terminate!();
        }
        let mut acc = Vector::new(0.0f32);
        for s in 0..steps {
            let idx = s * units + i;
            if idx < total_vecs {
                acc += grad.read(idx);
            }
        }
        part.write(i, acc);
    }

    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_cat2<N: Size>(
        a: LinearView<'_, Vector<f32, N>>,
        b: LinearView<'_, Vector<f32, N>>,
        mut out: LinearViewMut<'_, Vector<f32, N>>,
        ia: usize,
        io: usize,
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
    fn tmv_split2<N: Size>(
        grad: LinearView<'_, Vector<f32, N>>,
        mut ga: LinearViewMut<'_, Vector<f32, N>>,
        mut gb: LinearViewMut<'_, Vector<f32, N>>,
        units: usize,
        ia: usize,
        io: usize,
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

    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_adam<N: Size>(
        g: LinearView<'_, Vector<f32, N>>,
        mut p: LinearViewMut<'_, Vector<f32, N>>,
        mut m1: LinearViewMut<'_, Vector<f32, N>>,
        mut m2: LinearViewMut<'_, Vector<f32, N>>,
        units: usize,
        first: u32,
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
        let gv = g.read(i);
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

    /// Builds one slab of `tiles` columns `[m_planes, oh·ow, taps·ci]` directly from
    /// contiguous NDHWC `x` `[n, d, h, w, ci]`, ordered by `p = p0 + mp = b·od + oz`.
    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_im2col_slab<N: Size>(
        x: LinearView<'_, Vector<f32, N>>,
        mut cols: LinearViewMut<'_, Vector<f32, N>>,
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

        let mut val = Vector::new(0.0f32);
        if zz >= pad && zz < pad + d && yy >= pad && yy < pad + h && xx >= pad && xx < pad + w {
            let src = (((b * d + (zz - pad)) * h + (yy - pad)) * w + (xx - pad)) * iv + ch;
            val = x.read(src);
        }
        cols.write(i, val);
    }

    /// Weight gradient of one depth slice of the output of one batch item, for
    /// one tap, one input channel and one output channel.
    /// `x` is contiguous `[N, D, H, W, C_in]`, `grad` `[N, D', H', W', C_out]`,
    /// `out` `[N·D', taps, C_in, C_out]`.
    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_wgrad_1(
        x: LinearView<'_, f32>,
        grad: LinearView<'_, f32>,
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
                    sum += grad.read((grow + ox) * co + o) * x.read((xrow + xx) * ci + c);
                }
            }
        }
        out.write(i, sum);
    }

    /// As `tmv_wgrad_1`, a thread for 4 input channels times 4 output channels:
    /// 8 values read for 16 products, with branch-free inner bounds.
    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_wgrad_4(
        x: LinearView<'_, f32>,
        grad: LinearView<'_, f32>,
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
                    let g0 = grad.read(gi);
                    let g1 = grad.read(gi + 1);
                    let g2 = grad.read(gi + 2);
                    let g3 = grad.read(gi + 3);
                    let x0 = x.read(xi);
                    let x1 = x.read(xi + 1);
                    let x2 = x.read(xi + 2);
                    let x3 = x.read(xi + 3);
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
            if !kernels_enabled() || x.dtype != DType::F32 || grad.dtype != DType::F32 {
                return None;
            }
            let [n, ci, d, h, w] = x.meta.shape().dims();
            let [_, co, od, oh, ow] = grad.meta.shape().dims();
            let [_, _, kd, kh, kw] = weight.dims();
            let taps = kd * kh * kw;
            let spatial = oh * ow;
            let total_planes = n * od;
            let (slabs, _) = tile_plan(&x.shape(), &grad.shape(), taps, 4, budget);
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

            let matmul_chunk = |g_slice: CubeTensor, c_slice: CubeTensor, planes: usize, g: usize| -> CubeTensor {
                let batches = planes / g;
                let k_len = g * spatial;
                if batches == 1 {
                    let lhs = Cube::float_swap_dims(Cube::float_reshape(g_slice, Shape::new([k_len, co])), 0, 1);
                    let rhs = Cube::float_reshape(c_slice, Shape::new([k_len, taps * ci]));
                    Cube::float_matmul(lhs, rhs)
                } else {
                    let lhs = Cube::float_swap_dims(Cube::float_reshape(g_slice, Shape::new([batches, k_len, co])), 1, 2);
                    let rhs = Cube::float_reshape(c_slice, Shape::new([batches, k_len, taps * ci]));
                    Cube::float_reshape(Cube::float_sum_dim(Cube::float_matmul(lhs, rhs), 0), Shape::new([co, taps * ci]))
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
                let cols = fresh_contiguous(&x_ndhwc, Shape::new([m_planes, spatial, taps * ci]));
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
            if !kernels_enabled() || x.dtype != DType::F32 || grad.dtype != DType::F32 {
                return None;
            }
            let [n, ci, d, h, w] = x.meta.shape().dims();
            let [_, co, od, oh, ow] = grad.meta.shape().dims();
            let [_, _, kd, kh, kw] = weight.dims();
            let taps = kd * kh * kw;
            // Channels last: when activations stay NDHWC across layers (or `ci == 1`), into_contiguous is a no-op.
            let x = into_contiguous(to_nhwc(x));
            let grad = into_contiguous(to_nhwc(grad));
            let out = fresh_contiguous(&x, Shape::new([n * od, taps * ci * co]));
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
                    );
                }
            }
            let sum = Cube::float_reshape(Cube::float_sum_dim(out, 0), Shape::new([kd, kh, kw, ci, co]));
            Some(Cube::float_permute(sum, &[4, 3, 0, 1, 2]))
        }
        fn leaky(x: CubeTensor, slope: f32) -> CubeTensor {
            if !kernels_enabled() || x.dtype != DType::F32 {
                return Cube::leaky_relu(x, slope.into());
            }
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
                    );
                    x
                } else {
                    let out = empty_device_dtype(x.client.clone(), x.device.clone(), x.meta.shape().clone(), DType::F32);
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
                    );
                    out
                }
            };
            if ndhwc { Cube::float_permute(y, &[0, 4, 1, 2, 3]) } else { y }
        }
        fn leaky_grad(y: CubeTensor, grad: CubeTensor, slope: f32) -> CubeTensor {
            if !kernels_enabled() || y.dtype != DType::F32 || grad.dtype != DType::F32 {
                return leaky_grad_plain::<Cube>(y, grad, slope);
            }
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
                    );
                    grad
                } else {
                    let out = empty_device_dtype(grad.client.clone(), grad.device.clone(), grad.meta.shape().clone(), DType::F32);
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
                    );
                    out
                }
            };
            if ndhwc { Cube::float_permute(res, &[0, 4, 1, 2, 3]) } else { res }
        }
        fn double(x: CubeTensor) -> CubeTensor {
            if !kernels_enabled() || x.dtype != DType::F32 {
                return double_plain::<Cube>(x);
            }
            let [b, c, d, h, w] = x.meta.shape().dims();
            if b * c * d * h * w == 0 {
                return double_plain::<Cube>(x);
            }
            let ndhwc = is_ndhwc(&x);
            if ndhwc {
                let x = into_contiguous(Cube::float_permute(x, &[0, 2, 3, 4, 1]));
                let out = fresh_contiguous(&x, Shape::new([b, 2 * d, 2 * h, 2 * w, c]));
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
                    );
                }
                Cube::float_permute(out, &[0, 4, 1, 2, 3])
            } else {
                let x = into_contiguous(x);
                let out = fresh_contiguous(&x, Shape::new([b, c, 2 * d, 2 * h, 2 * w]));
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
                    );
                }
                out
            }
        }
        fn halve(grad: CubeTensor) -> CubeTensor {
            if !kernels_enabled() || grad.dtype != DType::F32 {
                return halve_plain::<Cube>(grad);
            }
            let [b, c, d2, h2, w2] = grad.meta.shape().dims();
            let (d, h, w) = (d2 / 2, h2 / 2, w2 / 2);
            if b * c * d * h * w == 0 {
                return halve_plain::<Cube>(grad);
            }
            let ndhwc = is_ndhwc(&grad);
            if ndhwc {
                let grad = into_contiguous(Cube::float_permute(grad, &[0, 2, 3, 4, 1]));
                let out = fresh_contiguous(&grad, Shape::new([b, d, h, w, c]));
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
                    );
                }
                Cube::float_permute(out, &[0, 4, 1, 2, 3])
            } else {
                let grad = into_contiguous(grad);
                let out = fresh_contiguous(&grad, Shape::new([b, c, d, h, w]));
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
                    );
                }
                out
            }
        }
        fn bias_grad(grad: CubeTensor, shape: Shape) -> CubeTensor {
            if !kernels_enabled() || grad.dtype != DType::F32 {
                return bias_grad_plain::<Cube>(grad, shape);
            }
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
                let part = fresh_contiguous(&flat, Shape::new([blocks, co]));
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
                    );
                }
                Cube::float_reshape(Cube::float_sum_dim(part, 0), shape)
            } else {
                bias_grad_plain::<Cube>(grad, shape)
            }
        }
        fn cat_channels(a: CubeTensor, b: CubeTensor) -> CubeTensor {
            if !kernels_enabled() || a.dtype != DType::F32 || b.dtype != DType::F32 {
                return Cube::float_cat(vec![a, b], 1);
            }
            let [batch, c1, d, h, w] = a.meta.shape().dims();
            let [_, c2, _, _, _] = b.meta.shape().dims();
            if batch * (c1 + c2) * d * h * w == 0 || !((is_ndhwc(&a) || c1 == 1) && (is_ndhwc(&b) || c2 == 1)) {
                return Cube::float_cat(vec![a, b], 1);
            }
            let pa = into_contiguous(Cube::float_permute(a, &[0, 2, 3, 4, 1]));
            let pb = into_contiguous(Cube::float_permute(b, &[0, 2, 3, 4, 1]));
            let out = fresh_contiguous(&pa, Shape::new([batch, d, h, w, c1 + c2]));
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
                );
            }
            Cube::float_permute(out, &[0, 4, 1, 2, 3])
        }
        fn split_channels(grad: CubeTensor, c1: usize) -> (CubeTensor, CubeTensor) {
            if !kernels_enabled() || grad.dtype != DType::F32 {
                return split_channels_plain::<Cube>(grad, c1);
            }
            let [batch, c, d, h, w] = grad.meta.shape().dims();
            let c2 = c - c1;
            if batch * c1 * d * h * w == 0 || c2 == 0 || !is_ndhwc(&grad) {
                return split_channels_plain::<Cube>(grad, c1);
            }
            let pg = into_contiguous(Cube::float_permute(grad, &[0, 2, 3, 4, 1]));
            let ga = fresh_contiguous(&pg, Shape::new([batch, d, h, w, c1]));
            let gb = fresh_contiguous(&pg, Shape::new([batch, d, h, w, c2]));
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
                );
            }
            (Cube::float_permute(ga, &[0, 4, 1, 2, 3]), Cube::float_permute(gb, &[0, 4, 1, 2, 3]))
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
            let bias_binding = bias.map(|b| InputBinding::Normal(b.binding(), elem));
            let client = input.client.clone();
            let dtypes = MatmulElems::from_globals(&MatmulGlobalElems { lhs: elem, rhs: elem, out: elem });
            let strategy = Strategy::Inferred { algorithm, tile_kind };
            cubek::convolution::launch_ref::<3>(
                &strategy,
                &client,
                ConvolutionInputs::Forward {
                    input: InputBinding::new(input.binding(), elem),
                    weight: InputBinding::new(weight.binding(), elem),
                    bias: bias_binding,
                    out: out.clone().binding(),
                },
                ConvolutionArgs {
                    stride: options.stride,
                    padding: options.padding.map(|(p, _)| p),
                    dilation: options.dilation,
                },
                dtypes,
            )
            .ok()?;
            Some(from_nhwc(out))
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
            let pad = options.padding.map(|(p, _)| p);
            let x_nhwc = to_nhwc(x);
            let grad_nhwc = to_nhwc(grad);
            let [n, d, h, w, ci] = x_nhwc.meta.shape().dims();
            let [_, od, oh, ow, co] = grad_nhwc.meta.shape().dims();
            let [_, _, kd, kh, kw] = weight.dims();
            let out_nhwc_shape = Shape::new([co, kd, kh, kw, ci]);
            let vol = od * oh * ow;
            let max_k = wgrad_split_k();
            let split = x_nhwc.dtype == DType::F32 && n * vol > max_k;

            // Materialize contiguous NHWC once up front only if inputs arrived in NCDHW (`strides[4] != 1`)
            // and Split-K will slice them multiple times; when already NDHWC (or `ci == 1`), zero-copy.
            let x_nhwc = if split && x_nhwc.meta.strides()[4] != 1 { into_contiguous(x_nhwc) } else { x_nhwc };
            let grad_nhwc = if split && grad_nhwc.meta.strides()[4] != 1 { into_contiguous(grad_nhwc) } else { grad_nhwc };

            let run_one = |xi: CubeTensor, gi: CubeTensor, pad_z: i32| -> Result<CubeTensor, ConvSetupError> {
                let out = empty_device_contiguous_dtype(
                    xi.client.clone(),
                    xi.device.clone(),
                    out_nhwc_shape.clone(),
                    xi.dtype,
                );
                let client = xi.client.clone();
                let dtypes = MatmulElems::from_globals(&MatmulGlobalElems { lhs: elem, rhs: elem, out: elem });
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
            let out = acc.unwrap_or_else(|| Cube::float_zeros(out_nhwc_shape, &x_nhwc.device, x_nhwc.dtype.into()));
            Some(Cube::float_permute(out, &[0, 4, 1, 2, 3]))
        }
    }

    pub(super) fn adam_step<const D: usize>(
        lr: f64,
        beta1: f32,
        beta2: f32,
        eps: f32,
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
/// finite (summed, so a NaN anywhere shows).
fn deviation<B: Backend>(want: &FloatTensor<B>, got: &FloatTensor<B>) -> f64 {
    if want.shape() != got.shape() {
        return f64::INFINITY;
    }
    let diff = B::float_abs(B::float_sub(want.clone(), got.clone()));
    let (worst, total, scale) = (
        scalar::<B>(B::float_max(diff.clone())),
        scalar::<B>(B::float_sum(diff)),
        scalar::<B>(B::float_max(B::float_abs(want.clone()))),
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
fn pick<B: Backend>(op: Op, tunes: bool, key: impl FnOnce() -> String, bytes: &dyn Fn(&str) -> usize, device: &B::Device, forms: Vec<Form<'_, B>>) -> FloatTensor<B> {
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
    let mut best: Option<(f64, &'static str, FloatTensor<B>)> = None;
    let (mut ms, mut off) = (vec![], vec![]);
    // The first form's result: what the others must give too.
    let mut want: Option<FloatTensor<B>> = None;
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
                if !(d <= TOLERANCE) {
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
        None => first(),
    }
}

fn key<B: Backend>(op: &str, x: &Shape, weight: &Shape, stride: usize, pad: usize, device: &B::Device) -> String {
    let (x, w) = (x.dims::<5>(), weight.dims::<5>());
    format!("{op} {}x{}x{}x{}x{}>{} k{} s{stride} p{pad} {device:?}", x[0], x[1], x[2], x[3], x[4], w[0], w[2])
}

fn options(stride: usize, pad: usize) -> ConvOptions<3> {
    ConvOptions::new([stride; 3], [pad; 3], [1; 3], 1)
}

#[backend_extension(Cube, Flex, Autodiff)]
pub trait ConvGrad: Backend {
    /// 3D convolution with a bias, then leaky ReLU of slope `slope` (1: no
    /// activation); `stride` and `pad` on every axis, no dilation, one group.
    fn conv3d_grad(x: FloatTensor<Self>, weight: FloatTensor<Self>, bias: FloatTensor<Self>, stride: usize, pad: usize, slope: f32) -> FloatTensor<Self> {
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
            /// Input, weight, the output where it was activated, the bias's
            /// shape, stride, padding and slope.
            type State = (FloatTensor<B>, FloatTensor<B>, Option<FloatTensor<B>>, Shape, usize, usize, f32);

            fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node_x, node_weight, node_bias] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let (x, weight, out, bias_shape, stride, pad, slope) = ops.state;
                let grad = match out {
                    Some(out) => B::leaky_grad(out, grad, slope),
                    None => grad,
                };
                if let Some(node) = node_x {
                    grads.register::<B>(node.id, x_grad::<B>(x.clone(), weight.clone(), grad.clone(), stride, pad));
                }
                if let Some(node) = node_weight {
                    grads.register::<B>(node.id, weight_grad::<B>(x, weight.shape(), grad.clone(), stride, pad));
                }
                if let Some(node) = node_bias {
                    grads.register::<B>(node.id, B::bias_grad(grad, bias_shape));
                }
            }
        }

        let act = |y: FloatTensor<B>| if slope == 1.0 { y } else { B::leaky(y, slope) };
        match Conv3dGrad.prepare::<C>([x.node(), weight.node(), bias.node()]).compute_bound().stateful() {
            OpsKind::Tracked(prep) => {
                let (xp, wp, bp) = (x.primitive().clone(), weight.primitive().clone(), bias.primitive().clone());
                let bias_shape = bp.shape();
                let out = act(forward::<B>(xp.clone(), wp.clone(), bp, stride, pad));
                prep.finish((xp, wp, (slope != 1.0).then(|| out.clone()), bias_shape, stride, pad, slope), out)
            }
            OpsKind::UnTracked(prep) => prep.finish(act(forward::<B>(x.into_primitive(), weight.into_primitive(), bias.into_primitive(), stride, pad))),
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
    let (xs, ws, bs) = (x.shape(), weight.shape(), bias.shape());
    let k = key::<B>("fwd", &xs, &ws, stride, pad, &device);
    let n_forms = 1 + GEMM_FORMS.len();
    if needs_tune(Op::Forward, B::tunes(), n_forms, &k) {
        let dist = Distribution::Uniform(-1.0, 1.0);
        let (px, pw, pb) = (
            B::float_random(xs.clone(), dist, &device, dtype.into()),
            B::float_random(ws.clone(), dist, &device, dtype.into()),
            B::float_random(bs, dist, &device, dtype.into()),
        );
        let mut probes: Vec<Form<'_, B>> = vec![
            ("direct", Box::new(|| Some(B::conv3d(px.clone(), pw.clone(), Some(pb.clone()), options(stride, pad))))),
        ];
        for &(name, kind) in &GEMM_FORMS {
            let (px, pw, pb) = (px.clone(), pw.clone(), pb.clone());
            probes.push((name, Box::new(move || B::gemm_forward_kind(px.clone(), pw.clone(), Some(pb.clone()), options(stride, pad), kind))));
        }
        let _ = pick::<B>(Op::Forward, true, || k.clone(), &|_| 0, &device, probes);
    }
    let mut forms: Vec<Form<'_, B>> = vec![
        ("direct", Box::new(|| Some(B::conv3d(x.clone(), weight.clone(), Some(bias.clone()), options(stride, pad))))),
    ];
    for &(name, kind) in &GEMM_FORMS {
        let (x, weight, bias) = (x.clone(), weight.clone(), bias.clone());
        forms.push((name, Box::new(move || B::gemm_forward_kind(x.clone(), weight.clone(), Some(bias.clone()), options(stride, pad), kind))));
    }
    pick::<B>(Op::Forward, B::tunes(), || k, &|_| 0, &device, forms)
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
    let (xs, ws, gs) = (x.shape(), weight.shape(), grad.shape());
    let k = key::<B>("xgrad", &xs, &ws, stride, pad, &device);
    let single = stride != 1 || pad >= kd.min(kh).min(kw);
    let n_forms = 1 + FLIP_GEMM_FORMS.len() + GEMM_FORMS.len();
    if !single && needs_tune(Op::XGrad, B::tunes(), n_forms, &k) {
        let dist = Distribution::Uniform(-1.0, 1.0);
        let (pw, pg) = (
            B::float_random(ws.clone(), dist, &device, dtype.into()),
            B::float_random(gs, dist, &device, dtype.into()),
        );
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
        let _ = pick::<B>(Op::XGrad, true, || k.clone(), &|_| 0, &device, probes);
    }
    let forms: Vec<Form<'_, B>> = if single {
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
    pick::<B>(Op::XGrad, B::tunes(), || k, &|_| 0, &device, forms)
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
fn weight_grad<B: Algo>(x: FloatTensor<B>, shape: Shape, grad: FloatTensor<B>, stride: usize, pad: usize) -> FloatTensor<B> {
    let [_, _, kd, kh, kw] = shape.dims();
    let (device, dtype) = (x.device(), x.dtype());
    let (xs, gs, elem, budget) = (x.shape(), grad.shape(), dtype.size(), tile_bytes());
    let grouped_ok = grouped_bytes(&xs, &gs, kd, elem) <= 4 * budget;
    let bytes = |name: &str| match name {
        "grouped" => grouped_bytes(&xs, &gs, kd, elem),
        "tiles" => tile_plan(&xs, &gs, kd * kh * kw, elem, budget).1,
        "kernel" => elem * xs.dims::<5>()[0] * gs.dims::<5>()[2] * shape.num_elements(),
        _ => 0,
    };
    let k = key::<B>("wgrad", &xs, &shape, stride, pad, &device);
    let n_forms = 2 + GEMM_FORMS.len() + usize::from(grouped_ok);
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
        let _ = pick::<B>(Op::WeightGrad, true, || k.clone(), &bytes, &device, probes);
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
    pick::<B>(Op::WeightGrad, B::tunes(), || k, &bytes, &device, forms)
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
        #[cfg(not(feature = "train-fusion"))]
        if !plain() && fused() && kernels_enabled() && tensor.dtype() == burn::tensor::DType::F32 && tensor.device() != Device::flex() {
            return cube::adam_step(lr, self.beta1, self.beta2, self.eps, tensor, grad, state);
        }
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
                let tiles_nchw = <Cube as Algo>::tiles_weight_grad(raw(&x), shape.clone(), raw(&g), stride, pad, budget).expect("f32 has slab im2col");
                close(&format!("tiles nchw budget={budget} {channels:?} k{kernel} s{stride} p{pad}"), &burn, &back(tiles_nchw));
            }
        }

        // Prime plane counts (e.g. batch=1, od=7 or 11) and large channel counts so grouped-K `tiles`
        // exercises both exact-divisor and remainder paths.
        for (channels, side, batch) in [([16, 32], [7, 5, 6], 1), ([1, 16], [11, 6, 5], 1)] {
            let x = Tensor::<5>::random([batch, channels[0], side[0], side[1], side[2]], normal, &flex);
            let g = Tensor::<5>::random([batch, channels[1], side[0], side[1], side[2]], normal, &flex);
            let shape = Shape::new([channels[1], channels[0], 3, 3, 3]);
            let w = Tensor::<5>::zeros(shape.clone(), &flex);
            let burn = from_flex(Flex::conv3d_weight_backward(flat(&x), flat(&w), flat(&g), options(1, 1)));
            let tiles = <Cube as Algo>::tiles_weight_grad(raw_ndhwc(&x), shape, raw_ndhwc(&g), 1, 1, usize::MAX).expect("f32 has slab im2col");
            close(&format!("tiles prime {channels:?} {side:?}"), &burn, &back(tiles));
        }

        // Zero-copy `to_nhwc` / `from_nhwc` invariants for `c == 1` and `c > 1`.
        {
            let x1 = Tensor::<5>::random([2, 1, 4, 5, 6], normal, &flex);
            let p1 = raw(&x1);
            let nhwc1 = cube::to_nhwc(p1);
            assert_eq!(nhwc1.meta.shape().dims::<5>(), [2, 4, 5, 6, 1]);
            assert_eq!(nhwc1.meta.strides()[4], 1, "c == 1 to_nhwc has unit inner stride without copying");
            let back1 = cube::from_nhwc(nhwc1);
            assert_eq!(back1.meta.shape().dims::<5>(), [2, 1, 4, 5, 6]);
            assert_eq!(back1.meta.strides()[4], 1, "c == 1 from_nhwc restores standard NCHW strides");
            close("c == 1 to_nhwc/from_nhwc roundtrip", &read(x1), &back(back1));

            let x4 = Tensor::<5>::random([2, 4, 3, 5, 6], normal, &flex);
            let nhwc4 = cube::to_nhwc(raw_ndhwc(&x4));
            assert_eq!(nhwc4.meta.strides()[4], 1, "NDHWC to_nhwc has unit inner stride");
            close("c == 4 to_nhwc/from_nhwc roundtrip", &read(x4), &back(cube::from_nhwc(nhwc4)));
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
        assert_eq!(read(pick::<Flex>(Op::Forward, false, key, &|_| 0, &device, forms())), 1.0);
        assert_eq!(read(pick::<Flex>(Op::Forward, true, key, &|_| 7, &device, forms())), 1.0 + 1e-5);
        assert_eq!(calls.get(), 3);
        assert_eq!(read(pick::<Flex>(Op::Forward, true, key, &|_| 7, &device, forms())), 1.0 + 1e-5);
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

                        // Evaluate `cubek`'s exact `Im2colLayout` + `NhwcLayout` coordinate rule
                        // (`pos = oz_local * stride + kz - pad_z`, in-bounds iff `0 <= pos < d_sub`)
                        // solely on the sliced `xs` and `gs` buffers and accumulate into `got`.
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
}
