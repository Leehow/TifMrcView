# Upstream Bug Notes: `cubek-convolution 0.3.1` Implicit-GEMM Weight Backward

Recorded per `conv-speed-handoff-20261204.md` §3.1 (do not open an upstream issue without asking the owner first).

## Observed Symptom

On RTX 5080 (CUDA, `burn 0.22.1` / `burn-cubecl 0.22.1` / `cubek-convolution 0.3.1`), calling:

```rust
burn_cubecl::kernel::conv::conv_weight_backward::<3>(
    x,        // [N, C_in, D, H, W] f32
    out_grad, // [N, C_out, D, H, W] f32
    Shape::new([C_out, C_in, 3, 3, 3]),
    ConvOptions::new([1, 1, 1], [1, 1, 1], [1, 1, 1], 1),
    ConvStrategy::ImplicitGemm,
)
```

produces large relative errors against `Direct` / CPU reference:

- `[8, 16, 24, 24, 24] -> C_out = 32, k = 3, s = 1, p = 1`: **relative error `0.67`–`0.94`**
- `[8, 1, 48, 48, 48] -> C_out = 16, k = 3, s = 1, p = 1`: **relative error `0.29`–`0.71`**
- `[8, 16, 48, 48, 48] -> C_out = 16, k = 3, s = 1, p = 1`: **relative error `3.2e-3`–`5.3e-3`**

Reproduce on GPU with:

```bash
TMV_CONV_WGRAD_GEMM=1 TMV_CONV_WGRAD=gemm cargo run --profile fast --no-default-features --features pro --example conv_check
```

## Root Causes in `cubek-convolution 0.3.1`

### 1. Swapped row/col bounds-check flags under `Transpose<WeightLayout>` and `Transpose<OutLayout>` (causes the `0.3`–`0.94` corruption)

In `cubek-convolution-0.3.1/src/kernels/backward_weight/args.rs`:

- Output layout (`lines 380–388`):
  ```rust
  type Layout = Chain<NhwcLayout, Transpose<WeightLayout>>;
  let layout = WeightLayoutLaunch::from_args(problem, blueprint.out_global_layout_config());
  let layout = ChainLaunch::new(global, TransposeLaunch::new(layout));
  ```
- `WeightLayout::from_args_out` (`src/components/global/layout/weight.rs:249-257`) sets:
  - `self.rows = shape_n` (`kd * kh * kw * padded_channels`, e.g. `27 * 16 = 432` or `27 * 4 = 108`)
  - `self.cols = shape_m` (`C_out`, e.g. `32` or `16`)
- `Transpose` swaps matmul output coordinates `(m, n)` to `(k = n, n_col = m)` before calling `WeightLayout::is_in_bounds`:
  ```rust
  fn is_in_bounds(&self, pos: Self::Coordinates) -> bool {
      let (_, k, n) = pos;
      let check_k = self.config.check_row_bounds;
      let check_n = self.config.check_col_bounds;
      (!check_k || k < self.rows) && (!check_n || n < self.cols)
  }
  ```
- However, `blueprint.out_global_layout_config()` (`cubek-matmul-0.3.1/src/multi_level/definition/blueprint.rs:71-76`) populates:
  - `check_row_bounds = self.check_m_bounds` (`!m.is_multiple_of(stage_m)`)
  - `check_col_bounds = self.check_n_bounds` (`!n.is_multiple_of(stage_n)`)

Because `Transpose` swapped the coordinates without swapping `check_row_bounds` and `check_col_bounds`, `k < shape_n` is guarded by `check_m_bounds` instead of `check_n_bounds`! Whenever `C_out` divides `stage_m` (`check_m_bounds == false`, e.g. `C_out = 32` or `16`) while `shape_n` (`432` or `108`) does not divide `stage_n`, `WeightLayout` skips bounds checking on `n`. Out-of-bounds lanes `n >= shape_n` compute `kz = 3`, pass `NhwcLayout` (which only enables `NhwcCheck::Channel`, not `NhwcCheck::Spatial`), and **overwrite the first taps of channel `m + 1`**.

The exact same swap exists in `OutLayout::from_args_wgrad` (`src/components/global/layout/out.rs:70-72, 104-109` + `args.rs:330-337`), where `self.rows = shape_k` and `self.cols = shape_m` are wrapped in `Transpose` while `lhs_global_layout_config()` sets `check_row_bounds = check_m_bounds` and `check_col_bounds = check_k_bounds`, combined with `NhwcLayoutLaunch::unchecked()`.

### 2. Additional `backward_weight` setup bugs

- `src/kernels/backward_weight/launch.rs:112-113`: `lhs_strides` is given `input.data().strides` and `rhs_strides` is given `out_grad.data().strides`, backwards from the actual `LHS = out_grad`, `RHS = input` operands.
- `src/kernels/backward_weight/selector/select_kernel.rs:40-47`: `A::expand_blueprint` runs before `Args::adjust_problem` rounds `problem.n` up to `taps * padded_channels` (e.g. `27 -> 108` when `C_in = 1`).

### 3. TF32 + unsplit `K` accumulation on large volumes (`3e-3`–`5e-3`)

In `cubek-matmul-0.3.1/src/multi_level/definition/blueprint.rs:96-104`, `adjust_dtypes` converts `f32` stage/register operands to `tf32` on CUDA `Cmma`, and `wgrad_gemm_simple_sync` accumulates the entire `K = N * D' * H' * W'` (`884,736` at `8 × 48³`) sequentially in a single CTA without split-K.

## Local Resolution

`conv_grad.rs` leaves `gemm_weight_grad` off unless `TMV_CONV_WGRAD_GEMM=1`, and replaces the host-side 27-slice column builder in `tiles` with a single vectorised CubeCL kernel (`tmv_im2col_slab`) feeding batched `B::float_matmul` per depth slice (`K = H' * W'`, reduced across `N * D'` in `f32`), giving accelerated matrix-core throughput on wide layers with `~1e-4` error (`< 1e-3`).
