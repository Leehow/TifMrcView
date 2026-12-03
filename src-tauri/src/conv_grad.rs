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
}

impl Algo for Flex {}

#[cfg(feature = "train-fusion")]
impl Algo for Cube {}

#[cfg(not(feature = "train-fusion"))]
mod cube {
    use super::*;
    use burn::tensor::DType;
    use burn_cubecl::cubecl::ir::{ElemType, FloatKind};
    use burn_cubecl::kernel::conv::{conv_data_backward, conv_forward, conv_weight_backward, ConvStrategy};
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

    impl Algo for Cube {
        fn tunes() -> bool {
            true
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
    let mut ms = vec![];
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
        ms.push((*name, took));
        if best.as_ref().is_none_or(|b| took < b.0) {
            best = Some((took, name, out));
        }
    }
    match best {
        Some((_, name, out)) => {
            CHOICES.lock().unwrap().insert(key, Choice { name, ms, bytes: bytes(name) });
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
    /// 3D convolution with a bias; `stride` and `pad` on every axis, no
    /// dilation, one group.
    fn conv3d_grad(x: FloatTensor<Self>, weight: FloatTensor<Self>, bias: FloatTensor<Self>, stride: usize, pad: usize) -> FloatTensor<Self> {
        Self::conv3d(x, weight, Some(bias), options(stride, pad))
    }
}

impl ConvGrad for Cube {}
impl ConvGrad for Flex {}

impl<B: Algo, C: CheckpointStrategy> ConvGrad for Autodiff<B, C> {
    fn conv3d_grad(x: FloatTensor<Self>, weight: FloatTensor<Self>, bias: FloatTensor<Self>, stride: usize, pad: usize) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct Conv3dGrad;

        impl<B: Algo> Backward<B, 3> for Conv3dGrad {
            /// Input, weight, the bias's shape, stride and padding.
            type State = (FloatTensor<B>, FloatTensor<B>, Shape, usize, usize);

            fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node_x, node_weight, node_bias] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let (x, weight, bias_shape, stride, pad) = ops.state;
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

        match Conv3dGrad.prepare::<C>([x.node(), weight.node(), bias.node()]).compute_bound().stateful() {
            OpsKind::Tracked(prep) => {
                let (xp, wp, bp) = (x.primitive().clone(), weight.primitive().clone(), bias.primitive().clone());
                let state = (xp.clone(), wp.clone(), bp.shape(), stride, pad);
                prep.finish(state, forward::<B>(xp, wp, bp, stride, pad))
            }
            OpsKind::UnTracked(prep) => prep.finish(B::conv3d(x.into_primitive(), weight.into_primitive(), Some(bias.into_primitive()), options(stride, pad))),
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
    let bytes = |name: &str| match name {
        "grouped" => grouped_bytes(&xs, &gs, kd, elem),
        "tiles" => tile_plan(&xs, &gs, kd * kh * kw, elem, budget).1,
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

/// `conv.forward(x)`, with this module's gradients where they apply (one
/// stride and one padding for all axes, no dilation, one group, a bias).
pub fn conv3d(conv: &Conv3d, x: Tensor<5>) -> Tensor<5> {
    use burn::nn::PaddingConfig3d::{Explicit, Same, Valid};
    let s = conv.stride[0];
    // `Same` with an odd kernel and stride 1 is (k − 1)/2 on both sides.
    let pad = match conv.padding {
        Valid => Some([0; 3]),
        Explicit(a, b, c) => Some([a, b, c]),
        Same if s == 1 && conv.kernel_size.iter().all(|k| k % 2 == 1) => Some(conv.kernel_size.map(|k| (k - 1) / 2)),
        Same => None,
    };
    let p = pad.map_or(0, |p| p[0]);
    let plain = conv.stride == [s; 3] && pad == Some([p; 3]) && conv.dilation == [1; 3] && conv.groups == 1;
    match &conv.bias {
        Some(bias) if plain && !cfg!(feature = "train-fusion") && !cfg!(feature = "train-tch") && !stock() => {
            Tensor::from_dispatch(<Dispatch as ConvGrad>::conv3d_grad(x.into_dispatch(), conv.weight.val().into_dispatch(), bias.val().into_dispatch(), s, p))
        }
        _ => conv.forward(x),
    }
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
                ("fast", Box::new(|| {
                    calls.set(calls.get() + 1);
                    Some(one(3.0))
                })),
            ]
        };
        let key = || "test the_fastest_form_is_kept".to_string();
        // Not timed: the first form. Timed: each once to warm and twice on
        // the clock, the fastest kept; afterwards only that one runs.
        assert_eq!(read(pick::<Flex>(Op::Forward, false, key, &|_| 0, &device, forms())), 1.0);
        assert_eq!(read(pick::<Flex>(Op::Forward, true, key, &|_| 7, &device, forms())), 3.0);
        assert_eq!(calls.get(), 3);
        assert_eq!(read(pick::<Flex>(Op::Forward, true, key, &|_| 7, &device, forms())), 3.0);
        assert_eq!(calls.get(), 4);
        let kept = choices().into_iter().find(|(k, _)| *k == key()).unwrap().1;
        assert_eq!((kept.name, kept.bytes, kept.ms.len()), ("fast", 7, 2));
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
