//! 3D convolutions for training on the GPU: Burn's forward pass, with a
//! backward pass that keeps the card busy.
//!
//! Burn's CubeCL backend picks its convolution kernels by autotuning, which
//! the app's builds leave off (it tunes every operation of every task at
//! first use). Without it, the two gradients of a convolution fall back to:
//!
//! * weights: "convolve the input by the output gradient" with the batch as
//!   channels, one direct convolution whose kernel is the whole feature map.
//!   The card runs one thread per weight (C_in·27·C_out/4: 1728 for a 16→16
//!   layer) and each walks every voxel of the batch in a serial loop (442 368
//!   steps at 48³, batch 4), so a few of its cores do all the work;
//! * input: a transposed convolution in NCDHW, one scalar thread per voxel
//!   and channel, with a division and a remainder for every tap.
//!
//! Here both gradients are written as forward convolutions of shapes the
//! direct kernel is good at, so they cost about what the forward pass costs:
//!
//! * weights: the depth axis goes into the groups of a 2D convolution, and
//!   the kernel's depth taps into its batch. One thread per (weight, slice),
//!   each over one slice of the batch: D times the threads, 1/D the loop.
//! * input (stride 1): the convolution of the output gradient by the
//!   flipped kernel with its channel axes swapped.
//!
//! The same code runs on every backend (Metal, Vulkan, CUDA and the CPU of
//! the unit tests): it only calls backend operations that exist everywhere.
//! `TMV_CONV_GRAD=burn` (or `set_stock`) gives Burn's own gradients back, to
//! compare (`examples/conv_bench.rs`).

use std::sync::atomic::{AtomicU8, Ordering};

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

#[backend_extension(Cube, Flex, Autodiff)]
pub trait ConvGrad: Backend {
    /// 3D convolution with a bias; `stride` and `pad` on every axis, no
    /// dilation, one group.
    fn conv3d_grad(x: FloatTensor<Self>, weight: FloatTensor<Self>, bias: FloatTensor<Self>, stride: usize, pad: usize) -> FloatTensor<Self> {
        Self::conv3d(x, weight, Some(bias), ConvOptions::new([stride; 3], [pad; 3], [1; 3], 1))
    }
}

impl ConvGrad for Cube {}
impl ConvGrad for Flex {}

impl<B: Backend, C: CheckpointStrategy> ConvGrad for Autodiff<B, C> {
    fn conv3d_grad(x: FloatTensor<Self>, weight: FloatTensor<Self>, bias: FloatTensor<Self>, stride: usize, pad: usize) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct Conv3dGrad;

        impl<B: Backend> Backward<B, 3> for Conv3dGrad {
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

        let options = ConvOptions::new([stride; 3], [pad; 3], [1; 3], 1);
        match Conv3dGrad.prepare::<C>([x.node(), weight.node(), bias.node()]).compute_bound().stateful() {
            OpsKind::Tracked(prep) => {
                let (xp, wp, bp) = (x.primitive().clone(), weight.primitive().clone(), bias.primitive().clone());
                let state = (xp.clone(), wp.clone(), bp.shape(), stride, pad);
                prep.finish(state, B::conv3d(xp, wp, Some(bp), options))
            }
            OpsKind::UnTracked(prep) => prep.finish(B::conv3d(x.into_primitive(), weight.into_primitive(), Some(bias.into_primitive()), options)),
        }
    }
}

fn all(n: usize) -> Slice {
    Slice::from(0..n)
}

/// The loss's gradient for the input `x` of `conv3d(x, weight)`, from the
/// gradient `grad` for its output.
fn x_grad<B: Backend>(x: FloatTensor<B>, weight: FloatTensor<B>, grad: FloatTensor<B>, stride: usize, pad: usize) -> FloatTensor<B> {
    let [_, _, kd, kh, kw] = weight.shape().dims();
    if stride != 1 || pad >= kd.min(kh).min(kw) {
        return B::conv3d_x_backward(x, weight, grad, ConvOptions::new([stride; 3], [pad; 3], [1; 3], 1));
    }
    // dx[ci, v] = Σ grad[co, v + pad − k] · w[co, ci, k]: a convolution by
    // the kernel turned around, [C_in, C_out, …].
    let turned = B::float_flip(B::float_swap_dims(weight, 0, 1), &[2, 3, 4]);
    B::conv3d(grad, turned, None, ConvOptions::new([1; 3], [kd - 1 - pad, kh - 1 - pad, kw - 1 - pad], [1; 3], 1))
}

/// The loss's gradient for the weight (of shape `shape`) of `conv3d(x, weight)`.
///
/// dw[co, ci, kz, ky, kx] = Σ over n, z, y, x of
/// grad[n, co, z, y, x] · x[n, ci, s·z + kz − p, s·y + ky − p, s·x + kx − p].
/// For one kz and one z that is a 2D correlation of a slice of `x` by a
/// slice of `grad` (the gradient as the kernel, dilated by the stride). All
/// of them are one 2D convolution: batch (kz, ci), groups z, channels n
/// inside a group, filters (z, co); the sum over z follows.
fn weight_grad<B: Backend>(x: FloatTensor<B>, shape: Shape, grad: FloatTensor<B>, stride: usize, pad: usize) -> FloatTensor<B> {
    let [n, ci, d, h, w] = x.shape().dims();
    let [_, co, od, oh, ow] = grad.shape().dims();
    let [_, _, kd, kh, kw] = shape.dims();
    let (device, dtype) = (x.device(), x.dtype());
    // [C_in, D, N, H, W]; then for each kz the slices s·z + kz − p, zero
    // where that is outside the volume.
    let x = B::float_permute(x, &[1, 2, 0, 3, 4]);
    let mut image = B::float_zeros(Shape::new([kd * ci, od, n, h, w]), &device, dtype.into());
    for kz in 0..kd {
        // z with 0 ≤ s·z + kz − p < D.
        let first = (pad.saturating_sub(kz)).div_ceil(stride);
        let last = ((d + pad - 1 - kz) / stride).min(od - 1);
        if pad + d <= kz || first > last {
            continue;
        }
        let from = stride * first + kz - pad;
        let to = stride * last + kz - pad;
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
    use burn::nn::conv::Conv3dConfig;
    use burn::nn::PaddingConfig3d;
    use burn::tensor::{Device, Distribution};

    /// Gradients of a sum of squares through one convolution, with Burn's
    /// backward pass and with this module's.
    fn both(channels: [usize; 2], kernel: usize, stride: usize, same: bool, side: [usize; 3], batch: usize) {
        let dev = Device::flex().autodiff();
        let mut config = Conv3dConfig::new(channels, [kernel; 3]).with_stride([stride; 3]);
        if same {
            config = config.with_padding(PaddingConfig3d::Same);
        }
        let conv = config.init(&dev);
        let x = Tensor::<5>::random([batch, channels[0], side[0], side[1], side[2]], Distribution::Normal(0.0, 1.0), &dev).require_grad();
        let run = |stock: bool| {
            set_stock(stock);
            let y = conv3d(&conv, x.clone());
            let grads = (y.clone() * y.clone()).sum().backward();
            let read = |t: Tensor<5>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            let bias = conv.bias.as_ref().unwrap().val().grad(&grads).unwrap().into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            (read(y.inner()), read(x.grad(&grads).unwrap()), read(conv.weight.val().grad(&grads).unwrap()), bias)
        };
        let (a, b) = (run(true), run(false));
        set_stock(false);
        let close = |name: &str, a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len(), "{name}");
            let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
            let worst = a.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
            assert!(worst <= 2e-4 * scale, "{name}: {worst} against a scale of {scale} ({channels:?}, kernel {kernel}, stride {stride}, same {same}, {side:?})");
        };
        close("output", &a.0, &b.0);
        close("input gradient", &a.1, &b.1);
        close("weight gradient", &a.2, &b.2);
        close("bias gradient", &a.3, &b.3);
    }

    #[test]
    fn gradients_match_burns() {
        // The network's layers: 3³ same, 2³ stride 2, 1³.
        both([3, 4], 3, 1, true, [6, 5, 4], 2);
        both([1, 4], 3, 1, true, [4, 6, 6], 4);
        both([4, 4], 2, 2, false, [6, 4, 8], 2);
        both([4, 1], 1, 1, false, [4, 4, 4], 3);
        // Others: no padding, a stride that leaves a remainder, a batch of one.
        both([2, 3], 3, 1, false, [5, 6, 7], 1);
        both([2, 2], 3, 2, false, [8, 6, 7], 2);
        both([2, 3], 2, 1, false, [4, 4, 5], 2);
    }
}
