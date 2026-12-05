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
    /// `a + b` followed by `leaky_relu(..., slope)` (`slope == 1.0`: plain sum).
    fn add_leaky(a: FloatTensor<Self>, b: FloatTensor<Self>, slope: f32) -> FloatTensor<Self> {
        let y = Self::float_add(a, b);
        if slope == 1.0 {
            y
        } else {
            Self::leaky(y, slope)
        }
    }
    /// Fold `3×3×3` `[C_out, C_in, 3, 3, 3]` kernel into exact 8-phase `2×2×2`
    /// polyphase kernel `[8 * C_out, C_in, 2, 2, 2]` for `conv3d(r, double(x))`.
    fn poly_fold_weight(weight: FloatTensor<Self>) -> FloatTensor<Self> {
        poly_fold_weight_plain::<Self>(weight)
    }
    /// Adjoint of `poly_fold_weight`: fold `[8 * C_out, C_in, 2, 2, 2]` gradient
    /// back into `[C_out, C_in, 3, 3, 3]`.
    fn poly_unfold_weight_grad(dw_hat: FloatTensor<Self>) -> FloatTensor<Self> {
        poly_unfold_weight_grad_plain::<Self>(dw_hat)
    }
    /// Gather 8 phases from `[B, 8 * C_out, D + 1, H + 1, W + 1]` into
    /// `[B, C_out, 2D, 2H, 2W]` with fused `+ bias` and `leaky_relu(..., slope)`.
    fn poly_phase_to_space(u: FloatTensor<Self>, bias: FloatTensor<Self>, slope: f32) -> FloatTensor<Self> {
        poly_phase_to_space_plain::<Self>(u, bias, slope)
    }
    /// Adjoint of `poly_phase_to_space`: fused `leaky_grad` + pack `[B, C_out, 2D, 2H, 2W]`
    /// into `[B, 8 * C_out, D + 1, H + 1, W + 1]`.
    fn poly_space_to_phase_grad(out: Option<FloatTensor<Self>>, grad: FloatTensor<Self>, slope: f32) -> FloatTensor<Self> {
        poly_space_to_phase_grad_plain::<Self>(out, grad, slope)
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
    use burn_cubecl::kernel::{into_contiguous, untile};
    use burn_cubecl::ops::numeric::{empty_device_contiguous_dtype, empty_device_dtype};
    use burn_cubecl::tensor::CubeTensor;

    /// CUDA answers a convolution it has no matrix kernel for with an error
    /// (and the caller takes another form). On wgpu (Metal, Vulkan) only
    /// what the device lists is tried: f32 matrix instructions.
    fn has(t: &CubeTensor) -> bool {
        if !t.client.name().starts_with("wgpu") {
            return true;
        }
        let f32 = ElemType::Float(FloatKind::F32);
        t.dtype == DType::F32
            && t.client
                .properties()
                .features
                .matmul
                .cmma
                .iter()
                .any(|c| c.a_type == f32 && c.b_type == f32 && c.cd_type == f32)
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
    fn fresh_contiguous(like: &CubeTensor, shape: Shape) -> CubeTensor {
        empty_device_contiguous_dtype(like.client.clone(), like.device.clone(), shape, DType::F32)
    }

    /// Whether a 5D `[N, C, D, H, W]` tensor is physically channels-last in memory.
    fn is_ndhwc(t: &CubeTensor) -> bool {
        t.meta.num_dims() == 5 && t.meta.shape()[1] > 1 && t.meta.strides()[1] == 1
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

    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_add_leaky<N: Size>(
        a: LinearView<'_, Vector<f32, N>>,
        b: LinearView<'_, Vector<f32, N>>,
        mut out: LinearViewMut<'_, Vector<f32, N>>,
        slope: f32,
    ) {
        if !out.is_in_bounds(ABSOLUTE_POS) {
            terminate!();
        }
        let v = a.read(ABSOLUTE_POS) + b.read(ABSOLUTE_POS);
        let zero = Vector::new(0.0f32);
        let res = if slope == 1.0f32 {
            v
        } else {
            select_many(v.less_than(&zero), v * Vector::new(slope), v)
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
    fn tmv_phase_to_space<N: Size>(
        u: LinearView<'_, Vector<f32, N>>,
        bias: LinearView<'_, Vector<f32, N>>,
        mut out: LinearViewMut<'_, Vector<f32, N>>,
        d: usize,
        h: usize,
        w: usize,
        iv: usize,
        slope: f32,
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
        let zero = Vector::new(0.0f32);
        let res = if slope == 1.0f32 {
            val
        } else {
            select_many(val.less_than(&zero), val * Vector::new(slope), val)
        };
        out.write(i, res);
    }

    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_space_to_phase_grad<N: Size>(
        out: LinearView<'_, Vector<f32, N>>,
        grad: LinearView<'_, Vector<f32, N>>,
        mut gu: LinearViewMut<'_, Vector<f32, N>>,
        d: usize,
        h: usize,
        w: usize,
        iv: usize,
        has_act: u32,
        slope: f32,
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

        let mut val = Vector::new(0.0f32);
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
                let zero = Vector::new(0.0f32);
                val = select_many(yv.less_than(&zero), gv * Vector::new(slope), gv);
            } else {
                val = gv;
            }
        }
        gu.write(i, val);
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

    /// Builds one slab of `tiles` columns `[m·n, oh·ow, taps·ci]` directly from
    /// contiguous NDHWC `x` `[n, d, h, w, ci]`.
    #[allow(clippy::too_many_arguments)]
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn tmv_im2col_slab<N: Size>(
        x: LinearView<'_, Vector<f32, N>>,
        mut cols: LinearViewMut<'_, Vector<f32, N>>,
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
            let (slabs, _) = tile_plan(&x.shape(), &grad.shape(), taps, 4, budget);
            let x_ndhwc = into_contiguous(Cube::float_permute(x, &[0, 2, 3, 4, 1]));
            let grad_dn = Cube::float_reshape(into_contiguous(Cube::float_permute(grad, &[2, 0, 1, 3, 4])), Shape::new([od, n, co, oh * ow]));
            let v_x = vec_size(&x_ndhwc);
            let mut sum: Option<CubeTensor> = None;
            for z0 in (0..od).step_by(slabs) {
                let z1 = (z0 + slabs).min(od);
                let m = z1 - z0;
                let cols = fresh_contiguous(&x_ndhwc, Shape::new([m * n, oh * ow, taps * ci]));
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
                    );
                }
                let slice = if z0 == 0 && z1 == od {
                    grad_dn.clone()
                } else {
                    Cube::float_slice(grad_dn.clone(), &[Slice::from(z0..z1), all(n), all(co), all(oh * ow)])
                };
                let part = Cube::float_reshape(slice, Shape::new([m * n, co, oh * ow]));
                let part = Cube::float_sum_dim(Cube::float_matmul(part, cols), 0);
                sum = Some(match sum {
                    Some(s) => Cube::float_add(s, part),
                    None => part,
                });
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
            // Channels last: when activations stay NDHWC across layers, into_contiguous is a no-op.
            let x = into_contiguous(Cube::float_permute(x, &[0, 2, 3, 4, 1]));
            let grad = into_contiguous(Cube::float_permute(grad, &[0, 2, 3, 4, 1]));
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
        fn add_leaky(a: CubeTensor, b: CubeTensor, slope: f32) -> CubeTensor {
            if !kernels_enabled() || a.dtype != DType::F32 || b.dtype != DType::F32 {
                let y = Cube::float_add(a, b);
                return if slope == 1.0 { y } else { Cube::leaky_relu(y, slope.into()) };
            }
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
                    );
                    b
                } else {
                    let out = empty_device_dtype(a.client.clone(), a.device.clone(), a.meta.shape().clone(), DType::F32);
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
            let out = fresh_contiguous(&w, Shape::new([8 * co, ci, 2, 2, 2]));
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
            let out = fresh_contiguous(&dw, Shape::new([co, ci, 3, 3, 3]));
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
            if !kernels_enabled() || u.dtype != DType::F32 || bias.dtype != DType::F32 {
                return poly_phase_to_space_plain::<Cube>(u, bias, slope);
            }
            let [b, co8, dp1, hp1, wp1] = u.meta.shape().dims();
            let (co, d, h, w) = (co8 / 8, dp1 - 1, hp1 - 1, wp1 - 1);
            if b * co * d * h * w == 0 {
                return poly_phase_to_space_plain::<Cube>(u, bias, slope);
            }
            let u_cl = into_contiguous(Cube::float_permute(u, &[0, 2, 3, 4, 1]));
            let bias_c = into_contiguous(Cube::float_reshape(bias, Shape::new([co])));
            let out = fresh_contiguous(&u_cl, Shape::new([b, 2 * d, 2 * h, 2 * w, co]));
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
                );
            }
            Cube::float_permute(out, &[0, 4, 1, 2, 3])
        }
        fn poly_space_to_phase_grad(out: Option<CubeTensor>, grad: CubeTensor, slope: f32) -> CubeTensor {
            if !kernels_enabled() || grad.dtype != DType::F32 || out.as_ref().is_some_and(|o| o.dtype != DType::F32) {
                return poly_space_to_phase_grad_plain::<Cube>(out, grad, slope);
            }
            let [b, co, d2, h2, w2] = grad.meta.shape().dims();
            let (d, h, w) = (d2 / 2, h2 / 2, w2 / 2);
            if b * co * d * h * w == 0 {
                return poly_space_to_phase_grad_plain::<Cube>(out, grad, slope);
            }
            let grad_cl = into_contiguous(Cube::float_permute(grad, &[0, 2, 3, 4, 1]));
            let out_cl = out.map(|o| into_contiguous(Cube::float_permute(o, &[0, 2, 3, 4, 1])));
            let gu = fresh_contiguous(&grad_cl, Shape::new([b, d + 1, h + 1, w + 1, 8 * co]));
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
                );
            }
            Cube::float_permute(gu, &[0, 4, 1, 2, 3])
        }
        fn gemm_forward(x: CubeTensor, weight: CubeTensor, bias: Option<CubeTensor>, options: ConvOptions<3>) -> Option<CubeTensor> {
            if !has(&x) {
                return None;
            }
            conv_forward::<3>(x, weight, bias, options, ConvStrategy::ImplicitGemm).ok()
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
            conv_weight_backward::<3>(x, grad, weight, options, ConvStrategy::ImplicitGemm).ok()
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
    /// Exact polyphase `leaky_relu(conv3d(double(x), weight, bias, stride=1, pad=1), slope)`.
    fn raise3d_grad(x: FloatTensor<Self>, weight: FloatTensor<Self>, bias: FloatTensor<Self>, slope: f32) -> FloatTensor<Self> {
        let w_hat = poly_fold_weight_plain::<Self>(weight);
        let u = Self::conv3d(x, w_hat, None, options(1, 1));
        poly_phase_to_space_plain::<Self>(u, bias, slope)
    }
    /// Split-input `leaky_relu(conv3d(cat(a, b), weight, bias, stride, pad), slope)`.
    fn conv3d_cat_grad(
        a: FloatTensor<Self>,
        b: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        stride: usize,
        pad: usize,
        slope: f32,
    ) -> FloatTensor<Self> {
        let ca = a.shape().dims::<5>()[1];
        let [co, c_tot, kd, kh, kw] = weight.shape().dims();
        let wa = Self::float_slice(weight.clone(), &[all(co), Slice::from(0..ca), all(kd), all(kh), all(kw)]);
        let wb = Self::float_slice(weight, &[all(co), Slice::from(ca..c_tot), all(kd), all(kh), all(kw)]);
        let ya = Self::conv3d(a, wa, Some(bias), options(stride, pad));
        let yb = Self::conv3d(b, wb, None, options(stride, pad));
        let y = Self::float_add(ya, yb);
        if slope == 1.0 {
            y
        } else {
            Self::leaky_relu(y, slope.into())
        }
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
    fn raise3d_grad(x: FloatTensor<Self>, weight: FloatTensor<Self>, bias: FloatTensor<Self>, slope: f32) -> FloatTensor<Self> {
        let w_hat = <Self as Algo>::poly_fold_weight(weight);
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
        let ca = a.shape().dims::<5>()[1];
        let [co, c_tot, kd, kh, kw] = weight.shape().dims();
        let wa = <Self as burn::backend::ops::FloatTensorOps<Self>>::float_slice(weight.clone(), &[all(co), Slice::from(0..ca), all(kd), all(kh), all(kw)]);
        let wb = <Self as burn::backend::ops::FloatTensorOps<Self>>::float_slice(weight, &[all(co), Slice::from(ca..c_tot), all(kd), all(kh), all(kw)]);
        let ya = forward_opt::<Self>(a, wa, Some(bias), stride, pad);
        let yb = forward_opt::<Self>(b, wb, None, stride, pad);
        <Self as Algo>::add_leaky(ya, yb, slope)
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

    fn raise3d_grad(x: FloatTensor<Self>, weight: FloatTensor<Self>, bias: FloatTensor<Self>, slope: f32) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct Raise3dGrad;

        impl<B: Algo> Backward<B, 3> for Raise3dGrad {
            type State = (FloatTensor<B>, FloatTensor<B>, Option<FloatTensor<B>>, Shape, f32);

            fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node_x, node_weight, node_bias] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let (x, w_hat, out, bias_shape, slope) = ops.state;
                let gu = B::poly_space_to_phase_grad(out, grad, slope);
                if let Some(node) = node_x {
                    grads.register::<B>(node.id, x_grad::<B>(x.clone(), w_hat.clone(), gu.clone(), 1, 1));
                }
                if let Some(node) = node_weight {
                    let dw_hat = weight_grad::<B>(x, w_hat.shape(), gu.clone(), 1, 1);
                    grads.register::<B>(node.id, B::poly_unfold_weight_grad(dw_hat));
                }
                if let Some(node) = node_bias {
                    let co = bias_shape.num_elements();
                    let bg8 = B::bias_grad(gu, Shape::new([8 * co, 1, 1, 1]));
                    let bg = B::float_reshape(B::float_sum_dim(B::float_reshape(bg8, Shape::new([8, co])), 0), bias_shape);
                    grads.register::<B>(node.id, bg);
                }
            }
        }

        match Raise3dGrad.prepare::<C>([x.node(), weight.node(), bias.node()]).compute_bound().stateful() {
            OpsKind::Tracked(prep) => {
                let (xp, wp, bp) = (x.primitive().clone(), weight.primitive().clone(), bias.primitive().clone());
                let bias_shape = bp.shape();
                let w_hat = B::poly_fold_weight(wp);
                let u = forward_opt::<B>(xp.clone(), w_hat.clone(), None, 1, 1);
                let out = B::poly_phase_to_space(u, bp, slope);
                prep.finish((xp, w_hat, (slope != 1.0).then(|| out.clone()), bias_shape, slope), out)
            }
            OpsKind::UnTracked(prep) => {
                let w_hat = B::poly_fold_weight(weight.into_primitive());
                let u = forward_opt::<B>(x.into_primitive(), w_hat, None, 1, 1);
                prep.finish(B::poly_phase_to_space(u, bias.into_primitive(), slope))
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
                usize,
                usize,
                f32,
            );

            fn backward(self, ops: Ops<Self::State, 4>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node_a, node_b, node_weight, node_bias] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let (a, b, wa, wb, out, bias_shape, stride, pad, slope) = ops.state;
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
                    grads.register::<B>(node.id, B::float_cat(vec![dwa, dwb], 1));
                }
                if let Some(node) = node_bias {
                    grads.register::<B>(node.id, B::bias_grad(grad, bias_shape));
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
                let ca = ap.shape().dims::<5>()[1];
                let [co, c_tot, kd, kh, kw] = wp.shape().dims();
                let wa = B::float_slice(wp.clone(), &[all(co), Slice::from(0..ca), all(kd), all(kh), all(kw)]);
                let wb = B::float_slice(wp, &[all(co), Slice::from(ca..c_tot), all(kd), all(kh), all(kw)]);
                let bias_shape = bias_p.shape();
                let ya = forward_opt::<B>(ap.clone(), wa.clone(), Some(bias_p), stride, pad);
                let yb = forward_opt::<B>(bp_in.clone(), wb.clone(), None, stride, pad);
                let out = B::add_leaky(ya, yb, slope);
                prep.finish(
                    (ap, bp_in, wa, wb, (slope != 1.0).then(|| out.clone()), bias_shape, stride, pad, slope),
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
}

fn all(n: usize) -> Slice {
    Slice::from(0..n)
}

/// The convolution of a training step, with optional bias.
fn forward_opt<B: Algo>(x: FloatTensor<B>, weight: FloatTensor<B>, bias: Option<FloatTensor<B>>, stride: usize, pad: usize) -> FloatTensor<B> {
    let (device, dtype) = (x.device(), x.dtype());
    let (xs, ws) = (x.shape(), weight.shape());
    let op_tag = if bias.is_some() { "fwd" } else { "fwd0" };
    let k = key::<B>(op_tag, &xs, &ws, stride, pad, &device);
    if needs_tune(Op::Forward, B::tunes(), 2, &k) {
        let dist = Distribution::Uniform(-1.0, 1.0);
        let px = B::float_random(xs.clone(), dist, &device, dtype.into());
        let pw = B::float_random(ws.clone(), dist, &device, dtype.into());
        let pb = bias.as_ref().map(|b| B::float_random(b.shape(), dist, &device, dtype.into()));
        let probes: Vec<Form<'_, B>> = vec![
            ("direct", Box::new(|| Some(B::conv3d(px.clone(), pw.clone(), pb.clone(), options(stride, pad))))),
            ("gemm", Box::new(|| B::gemm_forward(px.clone(), pw.clone(), pb.clone(), options(stride, pad)))),
        ];
        let _ = pick::<B>(Op::Forward, true, || k.clone(), &|_| 0, &device, probes);
    }
    let forms: Vec<Form<'_, B>> = vec![
        ("direct", Box::new(|| Some(B::conv3d(x.clone(), weight.clone(), bias.clone(), options(stride, pad))))),
        ("gemm", Box::new(|| B::gemm_forward(x.clone(), weight.clone(), bias.clone(), options(stride, pad)))),
    ];
    pick::<B>(Op::Forward, B::tunes(), || k, &|_| 0, &device, forms)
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
    let (xs, ws, gs) = (x.shape(), weight.shape(), grad.shape());
    let k = key::<B>("xgrad", &xs, &ws, stride, pad, &device);
    let single = stride != 1 || pad >= kd.min(kh).min(kw);
    if !single && needs_tune(Op::XGrad, B::tunes(), 3, &k) {
        let dist = Distribution::Uniform(-1.0, 1.0);
        let (pw, pg) = (
            B::float_random(ws.clone(), dist, &device, dtype.into()),
            B::float_random(gs, dist, &device, dtype.into()),
        );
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
        let _ = pick::<B>(Op::XGrad, true, || k.clone(), &|_| 0, &device, probes);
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
    let [_, _, od, oh, ow] = gs.dims();
    let grouped_ok = od >= kd && oh >= kh && ow >= kw && grouped_bytes(&xs, &gs, kd, elem) <= 4 * budget;
    let bytes = |name: &str| match name {
        "grouped" => grouped_bytes(&xs, &gs, kd, elem),
        "tiles" => tile_plan(&xs, &gs, kd * kh * kw, elem, budget).1,
        "kernel" => elem * xs.dims::<5>()[0] * gs.dims::<5>()[2] * shape.num_elements(),
        _ => 0,
    };
    let k = key::<B>("wgrad", &xs, &shape, stride, pad, &device);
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
        let _ = pick::<B>(Op::WeightGrad, true, || k.clone(), &bytes, &device, probes);
    }
    let mut forms: Vec<Form<'_, B>> = vec![];
    if grouped_ok {
        forms.push(("grouped", Box::new(|| Some(weight_grad_grouped::<B>(x.clone(), shape.clone(), grad.clone(), stride, pad)))));
    }
    forms.push(("tiles", Box::new(|| Some(weight_grad_tiles::<B>(x.clone(), shape.clone(), grad.clone(), stride, pad, budget)))));
    forms.push(("gemm", Box::new(|| B::gemm_weight_grad(x.clone(), grad.clone(), shape.clone(), options(stride, pad)))));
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
    #[cfg(feature = "train-cpu")]
    use burn::module::Module;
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

    #[test]
    fn polyphase_raise_and_skip_split_match_reference() {
        let _guard = TEST_LOCK.lock().unwrap();
        set_stock(false);
        set_fused(true);
        let dev = Device::flex();
        let ad = dev.clone().autodiff();
        let normal = Distribution::Normal(0.0, 1.0);
        let read5 = |t: Tensor<5>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let read1 = |t: Tensor<1>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();

        for (ci, co, side, batch, slope) in [
            (3, 4, [3, 5, 4], 2, 0.1f32),
            (1, 5, [4, 3, 2], 2, 0.1f32),
            (4, 3, [1, 2, 3], 1, 1.0f32),
        ] {
            let conv = Conv3dConfig::new([ci, co], [3, 3, 3]).with_padding(PaddingConfig3d::Same).init(&ad);
            let x = Tensor::<5>::random([batch, ci, side[0], side[1], side[2]], normal, &dev);
            let r = Tensor::<5>::random([batch, co, 2 * side[0], 2 * side[1], 2 * side[2]], normal, &dev);
            let run_raise = |poly: bool| {
                set_polyphase(poly);
                let xa = x.clone().autodiff().require_grad();
                let y = if poly {
                    raise3d_act(&conv, xa.clone(), slope)
                } else {
                    conv3d_act(&conv, double(xa.clone()), slope)
                };
                let grads = (y.clone() * r.clone().autodiff()).sum().backward();
                (
                    read5(y.inner()),
                    read5(xa.grad(&grads).unwrap()),
                    read5(conv.weight.val().grad(&grads).unwrap()),
                    read1(conv.bias.as_ref().unwrap().val().grad(&grads).unwrap()),
                )
            };
            let (want, got) = (run_raise(false), run_raise(true));
            let tag = format!("flex raise {ci}->{co} {side:?} b{batch} s{slope}");
            close(&format!("{tag} out"), &want.0, &got.0);
            close(&format!("{tag} xgrad"), &want.1, &got.1);
            close(&format!("{tag} wgrad"), &want.2, &got.2);
            close(&format!("{tag} bgrad"), &want.3, &got.3);

            let c_cat = Conv3dConfig::new([ci + co, co], [3, 3, 3]).with_padding(PaddingConfig3d::Same).init(&ad);
            let a_in = Tensor::<5>::random([batch, ci, side[0], side[1], side[2]], normal, &dev);
            let b_in = Tensor::<5>::random([batch, co, side[0], side[1], side[2]], normal, &dev);
            let rc = Tensor::<5>::random([batch, co, side[0], side[1], side[2]], normal, &dev);
            let run_cat = |split: bool| {
                set_skip_split(split);
                let aa = a_in.clone().autodiff().require_grad();
                let ba = b_in.clone().autodiff().require_grad();
                let y = if split {
                    conv3d_cat_act(&c_cat, aa.clone(), ba.clone(), slope)
                } else {
                    conv3d_act(&c_cat, cat_channels(aa.clone(), ba.clone()), slope)
                };
                let grads = (y.clone() * rc.clone().autodiff()).sum().backward();
                (
                    read5(y.inner()),
                    read5(aa.grad(&grads).unwrap()),
                    read5(ba.grad(&grads).unwrap()),
                    read5(c_cat.weight.val().grad(&grads).unwrap()),
                    read1(c_cat.bias.as_ref().unwrap().val().grad(&grads).unwrap()),
                )
            };
            let (want_c, got_c) = (run_cat(false), run_cat(true));
            let ctag = format!("flex skip_split ({ci}+{co})->{co} {side:?} b{batch} s{slope}");
            close(&format!("{ctag} out"), &want_c.0, &got_c.0);
            close(&format!("{ctag} agrad"), &want_c.1, &got_c.1);
            close(&format!("{ctag} bgrad_in"), &want_c.2, &got_c.2);
            close(&format!("{ctag} wgrad"), &want_c.3, &got_c.3);
            close(&format!("{ctag} bgrad"), &want_c.4, &got_c.4);
        }
        set_polyphase(true);
        set_skip_split(false);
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

        // Polyphase `raise3d_act` and split-input `conv3d_cat_act` on CubeCL CPU runtime
        // across awkward shapes (ci=1, odd/non-power-of-two channels & spatial dims, 4-aligned).
        let read1 = |t: Tensor<1>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        for (ci, co, side, batch, slope) in [
            (4, 8, [4, 5, 6], 2, 0.1f32),
            (3, 5, [3, 4, 5], 2, 0.1f32),
            (1, 4, [3, 5, 4], 1, 0.1f32),
            (4, 4, [1, 2, 3], 2, 1.0f32),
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
}
