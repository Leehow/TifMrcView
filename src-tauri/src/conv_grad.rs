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
//! Here each of the three has several forms, all of operations Burn already
//! has (nothing is compiled for one vendor):
//!
//! * forward: `direct`, or Burn's implicit-GEMM kernel (`gemm`) where the
//!   device has matrix instructions;
//! * input gradient (stride 1): the convolution of the output gradient by
//!   the flipped kernel with its channel axes swapped, through the direct
//!   kernel (`flip`) or the GEMM one (`flip-gemm`), or Burn's GEMM gradient
//!   (`gemm`);
//! * weight gradient: `grouped` (the depth axis in the groups of a 2D direct
//!   convolution: D times the threads, 1/D the loop; best for few channels),
//!   `tiles` (a matrix product per depth slice of the output gradient with
//!   the input's columns, the columns built slab by slab so that they never
//!   take more than `TMV_CONV_TILE_MB`, 256 by default), or Burn's GEMM
//!   gradient (`gemm`).
//!
//! Which is fastest depends on the layer and on the card, so on a GPU the
//! first call for a shape times each form once and the process keeps the
//! winner (`choices` lists them). Nothing is timed on the CPU of the unit
//! tests: there the first form of each list runs.
//!
//! The CubeCL kernels of this module (the `kernel` weight gradient, the
//! fused leaky ReLU and doubling) run only with TMV_CONV_KERNELS=1: on an
//! RTX 5080 they gave wrong results. Every form timed on a GPU is checked
//! against the first of its list before it can be kept (`TOLERANCE`).
//!
//! `TMV_CONV_GRAD=burn` (or `set_stock`) gives Burn's own backward pass back;
//! `TMV_CONV_FWD`, `TMV_CONV_XGRAD`, `TMV_CONV_WGRAD` (or `force`) name one
//! form for every layer. `examples/conv_bench.rs` times them all.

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
use burn::tensor::ops::ConvOptions;
use burn::tensor::{Shape, Slice, Tensor};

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
    all[op as usize].get_or_insert_with(|| std::env::var(OP_ENV[op as usize]).ok().map(|v| v.trim().to_ascii_lowercase()).filter(|v| !v.is_empty() && v != "auto")).clone()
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
            let mb = std::env::var("TMV_CONV_TILE_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&v| v > 0).unwrap_or(256);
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

impl Algo for Flex {}

#[cfg(feature = "train-fusion")]
impl Algo for Cube {}

#[cfg(not(feature = "train-fusion"))]
mod cube {
    use super::*;
    use burn::tensor::DType;
    use burn_cubecl::cubecl::ir::{ElemType, FloatKind};
    use burn::backend::ops::{ActivationOps, FloatTensorOps};
    use burn_cubecl::cubecl;
    use burn_cubecl::cubecl::prelude::*;
    use burn_cubecl::kernel::conv::{conv_data_backward, conv_forward, conv_weight_backward, ConvStrategy};
    use burn_cubecl::kernel::into_contiguous;
    use burn_cubecl::tensor::CubeTensor;

    /// CUDA answers a convolution it has no matrix kernel for with an error
    /// (and the caller takes another form). On wgpu (Metal, Vulkan) only
    /// what the device lists is tried: f32 matrix instructions.
    fn has(t: &CubeTensor) -> bool {
        if !t.client.name().starts_with("wgpu") {
            return true;
        }
        let f32 = ElemType::Float(FloatKind::F32);
        t.dtype == DType::F32 && t.client.properties().features.matmul.cmma.iter().any(|c| c.a_type == f32 && c.b_type == f32 && c.cd_type == f32)
    }

    #[cube(launch)]
    fn tmv_leaky(x: &[f32], out: &mut [f32], slope: f32) {
        let i = ABSOLUTE_POS;
        if i < out.len() {
            let v = x[i];
            let mut r = v;
            if v < 0.0 {
                r = v * slope;
            }
            out[i] = r;
        }
    }

    #[cube(launch)]
    fn tmv_leaky_grad(y: &[f32], grad: &[f32], out: &mut [f32], slope: f32) {
        let i = ABSOLUTE_POS;
        if i < out.len() {
            let mut r = grad[i];
            if y[i] < 0.0 {
                r *= slope;
            }
            out[i] = r;
        }
    }

    /// `x` is [BC, d, h, w], `out` [BC, 2d, 2h, 2w]; a thread an output voxel.
    #[cube(launch)]
    fn tmv_double(x: &[f32], out: &mut [f32], d: usize, h: usize, w: usize) {
        let i = ABSOLUTE_POS;
        if i < out.len() {
            let h2 = 2 * h;
            let w2 = 2 * w;
            let px = i % w2;
            let py = i / w2 % h2;
            let pz = i / (w2 * h2) % (2 * d);
            let c = i / (w2 * h2 * 2 * d);
            out[i] = x[((c * d + pz / 2) * h + py / 2) * w + px / 2];
        }
    }

    /// `grad` is [BC, 2d, 2h, 2w], `out` [BC, d, h, w]: sums of 2×2×2.
    #[cube(launch)]
    fn tmv_halve(grad: &[f32], out: &mut [f32], d: usize, h: usize, w: usize) {
        let i = ABSOLUTE_POS;
        if i < out.len() {
            let h2 = 2 * h;
            let w2 = 2 * w;
            let px = i % w;
            let py = i / w % h;
            let pz = i / (w * h) % d;
            let c = i / (w * h * d);
            let mut sum = 0.0f32;
            #[unroll]
            for a in 0..2usize {
                #[unroll]
                for b in 0..2usize {
                    let row = ((c * 2 * d + 2 * pz + a) * h2 + 2 * py + b) * w2 + 2 * px;
                    sum += grad[row] + grad[row + 1];
                }
            }
            out[i] = sum;
        }
    }

    /// The weight gradient of one depth slice of the output of one cube of
    /// the batch, for one tap, one input channel and one output channel.
    /// `x` is [N, D, H, W, C_in], `grad` [N, D', H', W', C_out], `out`
    /// [N·D', taps, C_in, C_out] (summed over its first axis afterwards).
    /// Threads are ordered so that a block works on one slice: all of its
    /// threads walk the same rows at the same time.
    #[cube(launch)]
    fn tmv_wgrad_1(x: &[f32], grad: &[f32], out: &mut [f32], d: usize, h: usize, w: usize, ci: usize, od: usize, oh: usize, ow: usize, co: usize, kd: usize, kh: usize, kw: usize, stride: usize, pad: usize) {
        let i = ABSOLUTE_POS;
        if i < out.len() {
            let taps = kd * kh * kw;
            let o = i % co;
            let c = i / co % ci;
            let tap = i / (co * ci) % taps;
            let p = i / (co * ci) / taps;
            let kx = tap % kw;
            let ky = tap / kw % kh;
            let kz = tap / (kw * kh);
            let z = p % od;
            let b = p / od;
            let mut sum = 0.0f32;
            let zz = z * stride + kz;
            if zz >= pad && zz < pad + d {
                for oy in 0..oh {
                    let yy = oy * stride + ky;
                    if yy >= pad && yy < pad + h {
                        let grow = ((b * od + z) * oh + oy) * ow;
                        let xrow = ((b * d + zz - pad) * h + yy - pad) * w;
                        for ox in 0..ow {
                            let xx = ox * stride + kx;
                            if xx >= pad && xx < pad + w {
                                sum += grad[(grow + ox) * co + o] * x[(xrow + xx - pad) * ci + c];
                            }
                        }
                    }
                }
            }
            out[i] = sum;
        }
    }

    /// As `tmv_wgrad_1`, a thread for 4 input channels times 4 output
    /// channels: 8 values read for 16 products.
    #[cube(launch)]
    fn tmv_wgrad_4(x: &[f32], grad: &[f32], out: &mut [f32], d: usize, h: usize, w: usize, ci: usize, od: usize, oh: usize, ow: usize, co: usize, kd: usize, kh: usize, kw: usize, stride: usize, pad: usize) {
        let i = ABSOLUTE_POS;
        let cq = ci / 4;
        let oq = co / 4;
        let taps = kd * kh * kw;
        if i < out.len() / 16 {
            let o = i % oq * 4;
            let c = i / oq % cq * 4;
            let tap = i / (oq * cq) % taps;
            let p = i / (oq * cq) / taps;
            let kx = tap % kw;
            let ky = tap / kw % kh;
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
                for oy in 0..oh {
                    let yy = oy * stride + ky;
                    if yy >= pad && yy < pad + h {
                        let grow = ((b * od + z) * oh + oy) * ow;
                        let xrow = ((b * d + zz - pad) * h + yy - pad) * w;
                        for ox in 0..ow {
                            let xx = ox * stride + kx;
                            if xx >= pad && xx < pad + w {
                                let gi = (grow + ox) * co + o;
                                let xi = (xrow + xx - pad) * ci + c;
                                let g0 = grad[gi];
                                let g1 = grad[gi + 1];
                                let g2 = grad[gi + 2];
                                let g3 = grad[gi + 3];
                                let x0 = x[xi];
                                let x1 = x[xi + 1];
                                let x2 = x[xi + 2];
                                let x3 = x[xi + 3];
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
                }
            }
            // [slice, tap, C_in, C_out]
            let at = ((p * taps + tap) * ci + c) * co + o;
            out[at] = a00;
            out[at + 1] = a01;
            out[at + 2] = a02;
            out[at + 3] = a03;
            out[at + co] = a10;
            out[at + co + 1] = a11;
            out[at + co + 2] = a12;
            out[at + co + 3] = a13;
            out[at + 2 * co] = a20;
            out[at + 2 * co + 1] = a21;
            out[at + 2 * co + 2] = a22;
            out[at + 2 * co + 3] = a23;
            out[at + 3 * co] = a30;
            out[at + 3 * co + 1] = a31;
            out[at + 3 * co + 2] = a32;
            out[at + 3 * co + 3] = a33;
        }
    }

    /// One thread for each of `units` pieces of work, 256 to a block.
    fn grid(units: usize) -> (CubeCount, CubeDim) {
        let groups = units.div_ceil(256) as u32;
        (CubeCount::Static(groups.min(65535), groups.div_ceil(65535), 1), CubeDim::new_1d(256))
    }

    /// The tensor's values in the order of its axes, as a buffer of floats.
    fn buffer(t: &CubeTensor) -> BufferArg {
        // The handle of a contiguous tensor holds exactly its elements.
        unsafe { BufferArg::from_raw_parts(t.handle.clone(), t.meta.shape().num_elements()) }
    }

    /// A new tensor whose values lie one after another, as the kernels
    /// write them. `float_empty` would not do: on CUDA (and HIP) CubeCL
    /// pads each row of a new tensor to an aligned pitch (a last axis of 48
    /// floats is stored as 64), and a kernel that writes value i at place i
    /// then leaves them in the wrong places. Metal and the CPU runtime do
    /// not pad, which is why the kernels were right there and wrong on the
    /// RTX 5080.
    fn fresh(like: &CubeTensor, shape: Shape) -> CubeTensor {
        burn_cubecl::ops::numeric::empty_device_contiguous_dtype(like.client.clone(), like.device.clone(), shape, DType::F32)
    }

    /// Whether this module's own CubeCL kernels run: only with
    /// TMV_CONV_KERNELS=1. On an RTX 5080 (CUDA) they gave wrong results
    /// and the training around them went wrong too (their outputs were
    /// allocated with padded rows: see `fresh`); until that fix has been
    /// checked on CUDA, Burn's operations.
    fn kernels() -> bool {
        static ON: AtomicU8 = AtomicU8::new(0);
        match ON.load(Ordering::Relaxed) {
            0 => {
                let on = std::env::var("TMV_CONV_KERNELS").is_ok_and(|v| v.trim() == "1");
                ON.store(if on { 1 } else { 2 }, Ordering::Relaxed);
                on
            }
            v => v == 1,
        }
    }

    /// Sizes each element-wise kernel was checked at, and whether it is
    /// still used: on its first call at a size, its result is compared with
    /// the tensor operations' (`deviation`); one that differs is not used
    /// again in this process.
    static CHECKED: Mutex<BTreeMap<(&'static str, usize), bool>> = Mutex::new(BTreeMap::new());

    fn checked(name: &'static str, len: usize, ours: impl FnOnce() -> CubeTensor, plain: impl FnOnce() -> CubeTensor) -> CubeTensor {
        let known = {
            let c = CHECKED.lock().unwrap();
            if c.iter().any(|((n, _), ok)| *n == name && !ok) {
                Some(false)
            } else {
                c.get(&(name, len)).copied()
            }
        };
        match known {
            Some(true) => ours(),
            Some(false) => plain(),
            None => {
                let want = plain();
                let got = ours();
                let d = deviation::<Cube>(&want, &got);
                let ok = d <= TOLERANCE;
                if !ok {
                    eprintln!("conv_grad: kernel {name} off by {d:.1e} at {len} values; the tensor operations are used instead");
                }
                CHECKED.lock().unwrap().insert((name, len), ok);
                if ok { got } else { want }
            }
        }
    }

    impl Algo for Cube {
        fn tunes() -> bool {
            true
        }
        fn kernel_weight_grad(x: CubeTensor, grad: CubeTensor, weight: Shape, stride: usize, pad: usize) -> Option<CubeTensor> {
            if !kernels() || x.dtype != DType::F32 || grad.dtype != DType::F32 {
                return None;
            }
            let [n, ci, d, h, w] = x.meta.shape().dims();
            let [_, co, od, oh, ow] = grad.meta.shape().dims();
            let [_, _, kd, kh, kw] = weight.dims();
            let taps = kd * kh * kw;
            // Channels last: the values a thread reads together lie together.
            let x = into_contiguous(Cube::float_permute(x, &[0, 2, 3, 4, 1]));
            let grad = into_contiguous(Cube::float_permute(grad, &[0, 2, 3, 4, 1]));
            let out = fresh(&x, Shape::new([n * od, taps * ci * co]));
            let four = ci % 4 == 0 && co % 4 == 0;
            let (count, dim) = grid(n * od * taps * ci * co / if four { 16 } else { 1 });
            if four {
                tmv_wgrad_4::launch(&x.client, count, dim, buffer(&x), buffer(&grad), buffer(&out), d, h, w, ci, od, oh, ow, co, kd, kh, kw, stride, pad);
            } else {
                tmv_wgrad_1::launch(&x.client, count, dim, buffer(&x), buffer(&grad), buffer(&out), d, h, w, ci, od, oh, ow, co, kd, kh, kw, stride, pad);
            }
            let sum = Cube::float_reshape(Cube::float_sum_dim(out, 0), Shape::new([kd, kh, kw, ci, co]));
            Some(Cube::float_permute(sum, &[4, 3, 0, 1, 2]))
        }
        fn leaky(x: CubeTensor, slope: f32) -> CubeTensor {
            if !kernels() || x.dtype != DType::F32 {
                return Cube::leaky_relu(x, slope.into());
            }
            let x = into_contiguous(x);
            let len = x.meta.shape().num_elements();
            checked("tmv_leaky", len, || {
                let out = fresh(&x, x.meta.shape().clone());
                let (count, dim) = grid(len);
                tmv_leaky::launch(&x.client, count, dim, buffer(&x), buffer(&out), slope);
                out
            }, || Cube::leaky_relu(x.clone(), slope.into()))
        }
        fn leaky_grad(y: CubeTensor, grad: CubeTensor, slope: f32) -> CubeTensor {
            if !kernels() || y.dtype != DType::F32 || grad.dtype != DType::F32 {
                return leaky_grad_plain::<Cube>(y, grad, slope);
            }
            let (y, grad) = (into_contiguous(y), into_contiguous(grad));
            let len = y.meta.shape().num_elements();
            checked("tmv_leaky_grad", len, || {
                let out = fresh(&y, y.meta.shape().clone());
                let (count, dim) = grid(len);
                tmv_leaky_grad::launch(&y.client, count, dim, buffer(&y), buffer(&grad), buffer(&out), slope);
                out
            }, || leaky_grad_plain::<Cube>(y.clone(), grad.clone(), slope))
        }
        fn double(x: CubeTensor) -> CubeTensor {
            if !kernels() || x.dtype != DType::F32 {
                return double_plain::<Cube>(x);
            }
            let [b, c, d, h, w] = x.meta.shape().dims();
            let x = into_contiguous(x);
            checked("tmv_double", b * c * d * h * w, || {
                let out = fresh(&x, Shape::new([b, c, 2 * d, 2 * h, 2 * w]));
                let (count, dim) = grid(out.meta.shape().num_elements());
                tmv_double::launch(&x.client, count, dim, buffer(&x), buffer(&out), d, h, w);
                out
            }, || double_plain::<Cube>(x.clone()))
        }
        fn halve(grad: CubeTensor) -> CubeTensor {
            if !kernels() || grad.dtype != DType::F32 {
                return halve_plain::<Cube>(grad);
            }
            let [b, c, d, h, w] = grad.meta.shape().dims();
            let grad = into_contiguous(grad);
            checked("tmv_halve", b * c * d * h * w, || {
                let out = fresh(&grad, Shape::new([b, c, d / 2, h / 2, w / 2]));
                let (count, dim) = grid(out.meta.shape().num_elements());
                tmv_halve::launch(&grad.client, count, dim, buffer(&grad), buffer(&out), d / 2, h / 2, w / 2);
                out
            }, || halve_plain::<Cube>(grad.clone()))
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
            if !has(&x) {
                return None;
            }
            conv_weight_backward::<3>(x, grad, weight, options, ConvStrategy::ImplicitGemm).ok()
        }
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
    block_on(B::float_into_data(t)).ok().and_then(|d| d.convert::<f32>().try_into_vec::<f32>().ok()).and_then(|v| v.first().copied()).map_or(f64::NAN, |v| v as f64)
}

/// How far `got` is from `want`: the largest difference over the largest
/// value of `want`; infinite for another shape or values that are not
/// finite (summed, so a NaN anywhere shows).
fn deviation<B: Backend>(want: &FloatTensor<B>, got: &FloatTensor<B>) -> f64 {
    if want.shape() != got.shape() {
        return f64::INFINITY;
    }
    let diff = B::float_abs(B::float_sub(want.clone(), got.clone()));
    let (worst, total, scale) = (scalar::<B>(B::float_max(diff.clone())), scalar::<B>(B::float_sum(diff)), scalar::<B>(B::float_max(B::float_abs(want.clone()))));
    if !(worst.is_finite() && total.is_finite() && scale.is_finite()) {
        return f64::INFINITY;
    }
    worst / scale.max(1e-30)
}

type Form<'a, B> = (&'static str, Box<dyn Fn() -> Option<FloatTensor<B>> + 'a>);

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
}

impl ConvGrad for Cube {}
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
                    grads.register::<B>(node.id, bias_grad::<B>(grad, bias_shape));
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
            OpsKind::UnTracked(prep) => prep.finish(act(B::conv3d(x.into_primitive(), weight.into_primitive(), Some(bias.into_primitive()), options(stride, pad)))),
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
}

fn all(n: usize) -> Slice {
    Slice::from(0..n)
}

/// The convolution of a training step.
fn forward<B: Algo>(x: FloatTensor<B>, weight: FloatTensor<B>, bias: FloatTensor<B>, stride: usize, pad: usize) -> FloatTensor<B> {
    let device = x.device();
    let (xs, ws) = (x.shape(), weight.shape());
    let forms: Vec<Form<'_, B>> = vec![
        ("direct", Box::new(|| Some(B::conv3d(x.clone(), weight.clone(), Some(bias.clone()), options(stride, pad))))),
        ("gemm", Box::new(|| B::gemm_forward(x.clone(), weight.clone(), Some(bias.clone()), options(stride, pad)))),
    ];
    pick::<B>(Op::Forward, B::tunes(), || key::<B>("fwd", &xs, &ws, stride, pad, &device), &|_| 0, &device, forms)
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
    let device = x.device();
    let (xs, ws) = (x.shape(), weight.shape());
    let forms: Vec<Form<'_, B>> = if stride != 1 || pad >= kd.min(kh).min(kw) {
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
    pick::<B>(Op::XGrad, B::tunes(), || key::<B>("xgrad", &xs, &ws, stride, pad, &device), &|_| 0, &device, forms)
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
    let device = x.device();
    let (xs, gs, elem, budget) = (x.shape(), grad.shape(), x.dtype().size(), tile_bytes());
    let mut forms: Vec<Form<'_, B>> = vec![];
    // Past four slabs' worth the grouped form's copies crowd the card.
    if grouped_bytes(&xs, &gs, kd, elem) <= 4 * budget {
        forms.push(("grouped", Box::new(|| Some(weight_grad_grouped::<B>(x.clone(), shape.clone(), grad.clone(), stride, pad)))));
    }
    forms.push(("tiles", Box::new(|| Some(weight_grad_tiles::<B>(x.clone(), shape.clone(), grad.clone(), stride, pad, budget)))));
    forms.push(("gemm", Box::new(|| B::gemm_weight_grad(x.clone(), grad.clone(), shape.clone(), options(stride, pad)))));
    forms.push(("kernel", Box::new(|| B::kernel_weight_grad(x.clone(), grad.clone(), shape.clone(), stride, pad))));
    let bytes = |name: &str| match name {
        "grouped" => grouped_bytes(&xs, &gs, kd, elem),
        "tiles" => tile_plan(&xs, &gs, kd * kh * kw, elem, budget).1,
        // Both tensors once more with the channels last, and the slices' sums.
        "kernel" => elem * (xs.num_elements() + gs.num_elements() + xs.dims::<5>()[0] * gs.dims::<5>()[2] * shape.num_elements()),
        _ => 0,
    };
    pick::<B>(Op::WeightGrad, B::tunes(), || key::<B>("wgrad", &xs, &shape, stride, pad, &device), &bytes, &device, forms)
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
///
/// dw[co, ci, kz, ky, kx] = Σ over n, z, y, x of
/// grad[n, co, z, y, x] · x[n, ci, s·z + kz − p, s·y + ky − p, s·x + kx − p].
/// For one kz and one z that is a 2D correlation of a slice of `x` by a
/// slice of `grad` (the gradient as the kernel, dilated by the stride). All
/// of them are one 2D convolution: batch (kz, ci), groups z, channels n
/// inside a group, filters (z, co); the sum over z follows.
fn weight_grad_grouped<B: Backend>(x: FloatTensor<B>, shape: Shape, grad: FloatTensor<B>, stride: usize, pad: usize) -> FloatTensor<B> {
    let [n, ci, d, h, w] = x.shape().dims();
    let [_, co, od, oh, ow] = grad.shape().dims();
    let [_, _, kd, kh, kw] = shape.dims();
    let (device, dtype) = (x.device(), x.dtype());
    // [C_in, D, N, H, W]; then for each kz the slices s·z + kz − p, zero
    // where that is outside the volume.
    let x = B::float_permute(x, &[1, 2, 0, 3, 4]);
    let mut image = B::float_zeros(Shape::new([kd * ci, od, n, h, w]), &device, dtype.into());
    for kz in 0..kd {
        let Some((first, last)) = inside(kz, d, stride, pad, 0, od) else { continue };
        let (from, to) = (stride * first + kz - pad, stride * last + kz - pad);
        let window = B::float_slice(x.clone(), &[all(ci), Slice::new(from as isize, Some(to as isize + 1), stride as isize), all(n), all(h), all(w)]);
        image = B::float_slice_assign(image, &[Slice::from(kz * ci..(kz + 1) * ci), Slice::from(first..last + 1), all(n), all(h), all(w)], window);
    }
    let image = B::float_reshape(image, Shape::new([kd * ci, od * n, h, w]));
    // [D', C_out, N, H', W'] → filters (z, co) over the channels n.
    let filters = B::float_reshape(B::float_permute(grad, &[2, 1, 0, 3, 4]), Shape::new([od * co, n, oh, ow]));
    let out = B::conv2d(image, filters, None, ConvOptions::new([1, 1], [pad, pad], [stride, stride], od));
    // A stride that does not divide the input leaves rows past the kernel.
    let [_, _, gh, gw] = out.shape().dims();
    let out = if gh != kh || gw != kw { B::float_slice(out, &[all(kd * ci), all(od * co), all(kh), all(kw)]) } else { out };
    let out = B::float_sum_dim(B::float_reshape(out, Shape::new([kd, ci, od, co, kh, kw])), 2);
    B::float_permute(B::float_reshape(out, Shape::new([kd, ci, co, kh, kw])), &[2, 1, 0, 3, 4])
}

/// The weight gradient as matrix products: for every depth slice z of the
/// output and every cube n of the batch, `grad[z, n]` as [C_out, H'·W']
/// times the input's columns [H'·W', taps·C_in] (the voxel each tap reads
/// for each output position, zero outside the volume); the sum over (z, n)
/// is the gradient. The products are one batched matmul, so the card works
/// on all slices at once, and the columns are built for as many slices at
/// a time as fit in `budget` bytes.
fn weight_grad_tiles<B: Backend>(x: FloatTensor<B>, shape: Shape, grad: FloatTensor<B>, stride: usize, pad: usize, budget: usize) -> FloatTensor<B> {
    let [n, ci, d, h, w] = x.shape().dims();
    let [_, co, od, oh, ow] = grad.shape().dims();
    let [_, _, kd, kh, kw] = shape.dims();
    let (device, dtype) = (x.device(), x.dtype());
    let taps = kd * kh * kw;
    let (slabs, _) = tile_plan(&x.shape(), &grad.shape(), taps, dtype.size(), budget);
    // Depth first, so that a slab is a run of memory: [D, N, 1, C_in, H, W]
    // and [D', N, C_out, H'·W'].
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
    // [C_out, (kz, ky, kx), C_in] → [C_out, C_in, kz, ky, kx].
    B::float_permute(B::float_reshape(sum.expect("an output has a depth"), Shape::new([co, kd, kh, kw, ci])), &[0, 4, 1, 2, 3])
}

/// The loss's gradient for the bias: the output gradient summed per channel.
fn bias_grad<B: Backend>(grad: FloatTensor<B>, shape: Shape) -> FloatTensor<B> {
    let [n, co, d, h, w] = grad.shape().dims();
    let grad = B::float_reshape(B::float_swap_dims(grad, 0, 1), Shape::new([co, n * d * h * w]));
    B::float_reshape(B::float_sum_dim(grad, 1), shape)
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
    // `Same` with an odd kernel and stride 1 is (k − 1)/2 on both sides.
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
            let y = Tensor::from_dispatch(<Dispatch as ConvGrad>::conv3d_grad(x.into_dispatch(), conv.weight.val().into_dispatch(), bias.val().into_dispatch(), s, p, inside));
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

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::ops::ModuleOps;
    use burn::nn::conv::Conv3dConfig;
    use burn::nn::PaddingConfig3d;
    use burn::tensor::{Device, Distribution};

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
        // The columns in one slab, and a slice at a time.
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
        // The network's layers: 3³ same, 2³ stride 2, 1³.
        layer([3, 4], 3, 1, true, [6, 5, 4], 2);
        layer([1, 4], 3, 1, true, [4, 6, 6], 4);
        layer([4, 4], 2, 2, false, [6, 4, 8], 2);
        layer([4, 1], 1, 1, false, [4, 4, 4], 3);
        // Others: no padding, a stride that leaves a remainder, a batch of one.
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
            // Weights that tell the eight copies of a voxel apart.
            let weights = Tensor::<5>::from_data(burn::tensor::TensorData::new((0..y.dims().iter().product::<usize>()).map(|i| ((i * 7919) % 13) as f32 - 6.0).collect::<Vec<f32>>(), y.dims()), &ad);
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
        // The kernels are off unless asked for.
        #[allow(unused_unsafe)]
        unsafe {
            std::env::set_var("TMV_CONV_KERNELS", "1")
        };
        let (flex, cube) = (Device::flex(), Device::cpu());
        let normal = Distribution::Normal(0.0, 1.0);
        let read = |t: Tensor<5>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let raw = |t: &Tensor<5>| t.clone().to_device(&cube).try_into_primitive::<Cube>().unwrap();
        let back = |t: FloatTensor<Cube>| read(Tensor::<5>::from_primitive::<Cube>(t));
        let flat = |t: &Tensor<5>| t.clone().try_into_primitive::<Flex>().unwrap();
        let from_flex = |t: FloatTensor<Flex>| read(Tensor::<5>::from_primitive::<Flex>(t));
        // Channels in fours and not; padding, a stride, a batch.
        for (channels, kernel, stride, pad, side, batch) in [([4, 8], 3, 1, 1, [5, 6, 4], 2), ([3, 4], 3, 1, 1, [4, 5, 6], 2), ([8, 4], 2, 2, 0, [6, 4, 8], 3), ([4, 4], 3, 1, 0, [5, 5, 6], 1), ([4, 1], 1, 1, 0, [3, 4, 5], 2)] {
            let out = side.map(|n: usize| (n + 2 * pad - kernel) / stride + 1);
            let x = Tensor::<5>::random([batch, channels[0], side[0], side[1], side[2]], normal, &flex);
            let g = Tensor::<5>::random([batch, channels[1], out[0], out[1], out[2]], normal, &flex);
            let shape = Shape::new([channels[1], channels[0], kernel, kernel, kernel]);
            let w = Tensor::<5>::zeros(shape.clone(), &flex);
            let burn = from_flex(Flex::conv3d_weight_backward(flat(&x), flat(&w), flat(&g), options(stride, pad)));
            let ours = <Cube as Algo>::kernel_weight_grad(raw(&x), raw(&g), shape, stride, pad).expect("f32 has the kernel");
            close(&format!("kernel {channels:?} k{kernel} s{stride} p{pad}"), &burn, &back(ours));
        }
        let x = Tensor::<5>::random([2, 3, 4, 2, 6], normal, &flex);
        close("leaky", &read(burn::tensor::activation::leaky_relu(x.clone(), 0.1)), &back(<Cube as Algo>::leaky(raw(&x), 0.1)));
        let g = Tensor::<5>::random([2, 3, 4, 2, 6], normal, &flex);
        close("leaky gradient", &from_flex(leaky_grad_plain::<Flex>(flat(&x), flat(&g), 0.1)), &back(<Cube as Algo>::leaky_grad(raw(&x), raw(&g), 0.1)));
        close("double", &from_flex(double_plain::<Flex>(flat(&x))), &back(<Cube as Algo>::double(raw(&x))));
        close("halve", &from_flex(halve_plain::<Flex>(flat(&x))), &back(<Cube as Algo>::halve(raw(&x))));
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
                ("slow", Box::new(|| {
                    std::thread::sleep(std::time::Duration::from_millis(30));
                    Some(one(1.0))
                })),
                ("missing", Box::new(|| None)),
                // Fastest of all, but wrong: left out.
                ("wrong", Box::new(|| Some(one(1.5)))),
                ("fast", Box::new(|| {
                    calls.set(calls.get() + 1);
                    Some(one(1.0 + 1e-5))
                })),
            ]
        };
        let key = || "test the_fastest_form_is_kept".to_string();
        // Not timed: the first form. Timed: each once to warm and twice on
        // the clock, checked against the first, the fastest kept;
        // afterwards only that one runs.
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
        // 4·27·16·48·48 floats a slice: 15.9 MB, so 16 slices in 256 MB.
        assert_eq!(tile_plan(&x, &g, 27, 4, 256 << 20), (16, 16 * 4 * 27 * 16 * 48 * 48 * 4));
        assert_eq!(tile_plan(&x, &g, 27, 4, 1).0, 1);
        assert_eq!(tile_plan(&x, &g, 27, 4, usize::MAX).0, 48);
        assert_eq!(inside(0, 6, 1, 1, 0, 6), Some((1, 5)));
        assert_eq!(inside(2, 6, 1, 1, 0, 6), Some((0, 4)));
        assert_eq!(inside(0, 6, 1, 1, 2, 4), Some((2, 3)));
        assert_eq!(inside(1, 7, 2, 0, 0, 3), Some((0, 2)));
    }
}
