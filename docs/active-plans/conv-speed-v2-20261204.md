# 3D U-Net (`wedge::Net`) 深度底层优化：发现、设想、验证与实验全记录（2026-12-04）

- **工作分支**：`agy/conv-speed-v2`（基于 `origin/claude/project-thread-uio9iy` @ `3e40d33`，已含第一阶段合并 `a495cbc`）
- **目标**：针对缺失楔 3D U-Net（`src-tauri/src/wedge.rs` 的 `Net`）做卷积算子级、U-Net 代数结构级与混合精度级底层优化，同时支持 **CUDA、Metal、Vulkan** 三大后端（纯 Rust + CubeCL / Burn，零外部 C++/Python 依赖），在不牺牲数值正确性与训练收敛质量的前提下追平乃至超越 PyTorch（含 `f16 AMP`）。
- **硬性验收底线（每一阶段均须全过）**：
  1. `cargo test --no-default-features --features train-cpu --lib conv_grad` 全绿。
  2. GPU `conv_check`（默认 `cube 48, base 16, levels 3, batch 8` 与大网 `cube 96, base 32, levels 4, batch 2`）最后一行严格为 `0 results off by more than 1e-3`。
  3. `wedge_d1` `phantom_shapes` seed 2（模式 a，1500 步）：`loss ≈ 0.89`、`held_frc ≈ 0.91`（无发散、无 NaN、各类别保真度不退化）。
  4. 迭代调优统一通过 `colab-mcp` 在 Colab GPU 上完成；全部调通后再上 `leehowpc` RTX 5080 做最终独占验收。

---

## 1. 实验 0（基线诊断）：同台 RTX 5080 逐层与整网对照（`a495cbc` vs PyTorch `2.7.1+cu128`）

- **测试时间与环境**：2026-12-04，`leehowpc`（WSL2，NVIDIA GeForce RTX 5080 16 GB，GPU 空闲独占），Rust `--release` vs `/home/box/rge-gen3d/venv/bin/python`（`torch 2.7.1+cu128`，`cudnn.benchmark = True`）。

### 1.1 整网单步耗时对照（batch = 4，单位：ms）

| 配置 | 我们当前 (`a495cbc`, `f32`) | PyTorch `f32` (`NCDHW`) | PyTorch `f32` (`channels_last`) | PyTorch `f16 AMP + channels_last` | 当前 / Torch `f32` | 当前 / Torch `AMP` |
|---|---:|---:|---:|---:|---:|---:|
| **cube 48**，base 16，3 层 | **30.6** (fwd 9.4, fb 29.3) | **19.2** (fwd 3.3, fb 19.0) | **19.5** (fwd 3.4, fb 20.5) | **9.3** (fwd 1.9, fb 8.1) | **1.59×** | **3.29×** |
| **cube 64**，base 16，3 层 | **70.4** (fwd 17.3, fb 67.9) | **46.4** (fwd 8.9, fb 46.3) | — | **16.2** (fwd 4.0, fb 14.8) | **1.52×** | **4.35×** |
| **cube 96**，base 32，4 层 | **611.7** (显存峰值 13,892 MiB) | **333.7** (fwd 88.9, 13,000 MiB) | **333.7** (fwd 82.9, 13,031 MiB) | **122.9** (fwd 41.7, 13,031 MiB) | **1.83×** | **4.98×** |

### 1.2 逐层关键对照（RTX 5080，`cube 48, b4` 与 `cube 64, b4`，单位：ms）

| 层形状 | 我们 `fwd` | Torch `f32 fwd` | Torch `AMP fwd` | 我们 `xgrad` | Torch `f32 xgrad` | Torch `AMP xgrad` | 我们 `wgrad` | Torch `f32 wgrad` | Torch `AMP wgrad` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1>16 @48 b4` | 0.22 | 0.12 | 0.13 | 0.26 | 0.10 | 0.21 | **1.92** | 0.28 | 0.38 |
| `16>16 @48 b4` | 0.68 | 0.27 | 0.14 | **0.59** | 1.71 | 0.13 | **2.64** | 0.62 | 0.48 |
| `32>16 @48 b4` | 1.40 | 0.52 | 0.28 | **0.67** | 2.26 | 0.33 | **3.63** | 0.83 | 0.41 |
| `16>32 @24 b4` | 0.18 | 0.13 | 0.17 | 0.24 | 0.06 | 0.03 | **0.70** | 0.29 | 0.49 |
| `32>32 @24 b4` | 0.27 | 0.12 | 0.18 | 0.26 | 0.23 | — | **1.12** | 0.29 | 0.52 |
| `64>32 @24 b4` | 0.44 | 0.21 | 0.12 | **0.01–0.44** | 0.31 | 0.03 | **1.10** | 0.40 | 0.36 |
| `1>16 @64 b4` | 0.39 | 0.30 | 0.13 | 0.57 | 0.34 | 0.60 | **7.84** | 0.72 | 0.50 |
| `16>16 @64 b4` | 1.47 | 0.82 | 0.34 | **1.49** | 4.50 | 0.60 | **10.78** | 1.76 | 0.79 |
| `32>16 @64 b4` | 3.15 | 1.43 | 0.66 | **1.64** | 4.69 | 0.77 | **11.81** | 2.31 | 1.19 |
| `32>32 @96 b2` | 5.76 | — | — | 5.13 | — | — | **38.67** | — | — |
| `64>32 @96 b2` | 11.37 | — | — | 8.48 | — | — | **46.32** | — | — |

### 1.3 实验 0 核心发现

1. **逐元素与优化器开销已被压干**：`cube 48` 全网 18 次卷积的前向单层之和为 `9.19 ms`，整网 `forward` 为 `9.4 ms`（激活+上采样+拼接合计仅 `0.21 ms`）；`FusedAdam` 仅 `1.3 ms`。
2. **`xgrad` 我们已大幅反超 PyTorch `f32`**：在最重的浅层（`16>16`、`32>16`），我们的 `NDHWC` 隐式 GEMM / `flip-gemm` 比 PyTorch `f32` 快 **2.9×–3.4×**。
3. **纯 `f32` 下的全部落后几乎集中于 `wgrad`（占整步 60%–70%）与单一保守的前向策略**：
   - `cube 48` 仅 4 个高分辨率卷积层的 `wgrad` 就比 PyTorch `f32` 慢 `+8.5 ms`（全网 `wgrad` 慢 `+12.5 ms`）；`cube 64` 全网 `wgrad` 慢 `+42.2 ms`；`cube 96` 单层 `64>32 @96` 的 `wgrad` 高达 `46.32 ms`（是同层 `xgrad` `8.48 ms` 的 **5.5 倍**）。
   - 原因是 `tmv_wgrad_4` 仅用标量 FP32 FMA（无 Tensor Core、无共享内存分块，算术强度仅 `0.5 FLOP/byte`），而 `tiles` 需要向全局显存物化 27 倍膨胀的 `im2col` 矩阵；上游 `cubek-convolution` 的隐式 GEMM `wgrad` 则因 `Transpose` 边界 bug 被禁用。
   - 同时 `burn-cubecl` 在不开启全局 autotune 时，前向/输入梯度只调用 `SimpleSyncCyclic + Cmma`，未尝试 `Mma`（`mma.sync`）或 `SimpleAsyncCyclic / Strided`（`cp.async` 异步流水线），且每次卷积都重新对权重做 `NCDHW -> NHWC` 排列与对齐拷贝。
4. **半精度 `f16` 硬件矩阵单元在三后端上的战略价值**：
   - 在 CUDA / Vulkan 上，`f16` 特征图令带宽减半、Tensor Core 吞吐翻倍（内部仍为 `f32` 累加器）；
   - 在 **Apple Silicon Metal** 上，排查 `conv_grad.rs:306` 确认 M1 Max 的 `simdgroup_matrix` **硬件仅支持 `f16`、不支持 `f32`**，当前 `f32` 在 Metal 上被迫退化为标量 `direct` 卷积。引入 `f16` 混合精度将同时在 Metal 上解锁硬件矩阵乘。

---

## 2. 三阶段优化路线图

| 阶段 | 核心设想 | 目标收益 | 跨后端覆盖 |
|---|---|---|---|
| **阶段 1** | 复用 `Cargo.lock` 已有 `cubek = 0.3.1`，通过 `Strategy::Forced` 强制三轴边界检查 + Split-K 修复并启用 Tensor Core 隐式 GEMM `wgrad`；同时放开 `fwd / xgrad / wgrad` 的 `Sync/Async × Cmma/Mma` 候选集由 `pick()` 自动择优 | 纯 `f32` 下大幅压缩 `wgrad` 与 `fwd`，逼近甚至追平 PyTorch `f32` | CUDA, Metal, Vulkan |
| **阶段 2** | **3D U-Net 专属代数结构优化**：(a) `double(x) + raise(3×3×3)` 精确多相分解为低分辨率 `(D,H,W)` 上的 8 相位 `2×2×2`（8 抽头）计算 + `depth_to_space`（FLOPs 降 70.4%，消去 `double/halve` 高分显存读写，且 `8·C_out` 填满矩阵块）；(b) 跳跃连接 `up.c1(cat(a, b))` 线性分解消去 `@48³/@96³` 的 `cat/split` 全图拷贝 | 突破通用算子库上限（连 PyTorch 也无法自动做此变换） | CUDA, Metal, Vulkan |
| **阶段 3** | **跨后端 `f16` 混合精度（AMP）**：`Net` 主权重/偏置、`head` 输出、残差、loss 与 `FusedAdam` 保持 `f32`；U-Net 主干激活与卷积走 `f16`（矩阵核 `f32` 累加）；单核 `tmv_adam` 内置动态 `LossScaler` 反缩放与 `Inf/NaN` 保护 | 激活带宽减半、Tensor Core 算力翻倍、Metal 解锁 `simdgroup_matrix`、`96³` 显存减半 | CUDA, Metal, Vulkan |

---

## 3. 阶段 1：解锁 Tensor Core 隐式 GEMM `wgrad` 与多策略调优

### 3.1 设计思路与数学/源码依据

1. **零外部修改修复 `cubek-convolution 0.3.1` `BackwardWeight` 越界 bug**：
   - 源码定位（`cubek-convolution-0.3.1/src/kernels/backward_weight/args.rs:139-201`）：`OutLayout` 与 `WeightLayout` 外包了 `Transpose`，但 `blueprint.lhs_global_layout_config()` 和 `out_global_layout_config()` 未交换 `check_row_bounds` / `check_col_bounds`，导致当 `C_out` 整除 `stage_m`（`check_m_bounds == false`）而 `N = 27 * padded_channels` 不整除 `stage_n` 时越界覆写相邻通道；此外 `select_kernel.rs` 在 `adjust_problem` 之前调用 `expand_blueprint`，使 `ci = 1` 时 `problem.n` 未对齐。
   - **修复构造**：在 `conv_grad.rs` 中直接引用 `Cargo.lock` 已有的 `cubek = 0.3.1`：
     1. 先按 `io_width / elem_bits` 计算 `padded_channels` 与 `shape_n = taps * padded_channels`；
     2. 调用对应 Routine 的 `expand_blueprint` 得到 `BatchMatmulBlueprint`；
     3. 强制设置 `blueprint.check_m_bounds = true; blueprint.check_n_bounds = true; blueprint.check_k_bounds = true;`（对称全开后，无论 `Transpose` 如何交换行列，边界检查恒生效）；
     4. 输出权重梯度用 `empty_device_contiguous_dtype` 紧凑分配，再经 `Strategy::Forced { algorithm, blueprint: ConvBlueprint::BackwardWeight(blueprint) }` 启动 `launch_ref::<3>`。
2. **零拷贝 Split-K 消除大体积 TF32 累加漂移**：
   - 当 $K = N \cdot D' H' W' > K_{\max}$（如 `131,072`）且元素为 `f32` 时，单 CTA 顺序累加 ~88 万项的 TF32 舍入误差可达 `3.5e-3`（超 `1e-3` 阈值）。
   - 在紧凑 `NDHWC`（`[N, D, H, W, C]`）布局下：
     - 若 $N > 1$，沿 batch 维切片 `[b0..b1, ..]` 是**纯指针偏移的零拷贝视图**；
     - 若 $N = 1$（或单样本仍超 $K_{\max}$），沿深度维 $D'$ 切成带 `pad` halo 的子段 `[0..1, in_z0..in_z1, ..]` 同样是 **`NDHWC` 下的零拷贝连续切片**！各段分别跑 Tensor Core `BackwardWeight` 得到微小的 `[C_out, 3, 3, 3, C_in]`（仅数千至数十万 float），最后在 `f32` 下相加，既压平 TF32 漂移又增加并行度。
3. **扩展 `fwd` / `xgrad` / `wgrad` 的 `cubek` 候选算法**：
   - `fwd`：`direct`、`gemm`（`SimpleSyncCyclic Cmma`）、`gemm-mma`（`SimpleSyncStrided Mma`）、`gemm-async`（`SimpleAsyncCyclic Cmma`）、`gemm-async-mma`（`SimpleAsyncStrided Mma`）。
   - `xgrad`：`flip`、`flip-gemm`（复用最快前向策略或异步 GEMM）、`gemm`（`Sync Cmma`）、`gemm-mma`、`gemm-async`、`gemm-async-mma`。
   - `wgrad`：`grouped`、`tiles`、`kernel`、`gemm`（修复后的安全 Split-K `Sync Cmma`）、`gemm-mma`、`gemm-async`、`gemm-async-mma`。
   - 所有候选均经过 `pick()` 在非零随机探针上测速并与参考实现比对 `deviation <= 1e-3`，不满足硬件约束返回 `Err` 时自动静默跳过。

### 3.2 验证方案

1. **单测**：`cargo test --no-default-features --features train-cpu --lib conv_grad`
2. **GPU 数值逐层+整网验证**：`conv_check`（默认 `48³ b8` + 大网 `96³ b2`，再加强制 `TMV_CONV_WGRAD=gemm` 专项验证所有曾出错层 `8x16x24³>32`、`8x1x48³>16`、`8x16x48³>16` 误差均 `< 1e-3`）。
3. **GPU 速度验证**：同台 Colab GPU 上对比 `3e40d33` 基线 vs 阶段 1 的 `conv_bench`（48/64/96）与 `wedge_speed`（48/64/96）及同机 PyTorch 对照。
4. **训练收敛验证**：`wedge_d1` `phantom_shapes` seed 2（1500 步）`loss ≈ 0.89`、`held_frc ≈ 0.91`。

### 3.3 实验记录：Track A（分支 `exp/s1-cubek-wgrad` @ `7c0118b`，Colab Slot 0：NVIDIA L4 24 GB SM 8.9）

- **测试环境**：NVIDIA L4（`23034 MiB`，Ada Lovelace SM 8.9，Driver `580.82.07`，CUDA `13.0`），12 vCPU Xeon @ 2.20GHz，`rustc 1.100.1`，PyTorch `2.14.1+cu130`（`cudnn.benchmark = True`），`flock` 独占 GPU 测速。
- **关键工程发现**：
  1. **修复 `cubek-matmul 0.3.1` 隐蔽陷阱（`BlueprintStrategy::Forced` 跳过 `adjust_dtypes`）**：`SimpleAlgorithm::expand_blueprint` 在 `Forced` 分支不执行 `f32 -> tf32` 阶段类型转换，若直接通过 `cubek::convolution::launch_ref(Strategy::Forced)` 启动会在所有 SM80+ GPU 上触发 `CmmaInstructionUnavailable`。正确做法是在预对齐 `problem.n = taps * padded_channels` 并修正 `lhs_strides / rhs_strides` 后，以 `BlueprintStrategy::Inferred` 调 `expand_blueprint` 生成正确的 `tf32 / f32 / f16` `dtypes`，再将 `expand_info.blueprint.check_{m,n,k}_bounds` 全部置 `true` 后传入 `prepare` + `launch_kernel`。
  2. **`gemm-mma`（PTX `mma.sync` + 128B Swizzled Shared Memory）全面击败默认 `gemm`（`Cmma`）**：在 Ada SM 8.9 上，`SimpleSyncStrided + Mma` 开启共享内存 swizzle，在 `fwd`、`flip-gemm-mma`（`xgrad`）与深层 `wgrad` 上较原 `SimpleSyncCyclic + Cmma` 提速 **1.35×–1.69×**。
  3. **`SPLIT_K = 65,536` 兼顾精度与速度最优**：将曾出错层（`8x16x24³>32` 原偏 `0.94`、`8x1x48³>16` 原偏 `0.71`、`8x16x48³>16` 原偏 `5.3e-3`）的最大相对误差压到 **`2.3e-4–4.0e-4`**（较 `131,072` 的 `6.5e-4–7.7e-4` 紧 2.5 倍，稳过 `1e-3` 底线），且整步耗时略优于 `131,072`（`48.1 ms` vs `48.5 ms`）。
  4. **`wgrad` 的通道数分界规律**：当 `C >= 64`（`M >= 64, N >= 1728`，覆盖 `cube 96` 19 层中的 12 层及 `48/64` 深层）时，`gemm-mma` 跑满 SM Tensor Core，较标量 `kernel` 快 **1.72×–2.75×** 且节省 `20–54 MB` 临时显存（多处反超 PyTorch cuDNN）；而当 `C <= 32`（如 `16>16 @48`：`M=16, N=432`）时，单次 GEMM 仅产生 4–7 个 CTA（SM 占用率 ~10%），沿深度维并行的 `kernel` 仍占优。
  5. **`c == 1` 零拷贝 `to_nhwc / from_nhwc` 与 `tiles` K 维分组**：消除首尾单通道层隐藏的整块 pitched 拷贝（`4x1x64³>16` 的 `wgrad` 从 `2.15 ms / 108 MB` 降至 `1.45 ms / 0 MB`，反超 PyTorch `1.55 ms`），深层 `tiles` 提速 **2.5×–3.2×**。

- **数值验证结果（全部通过）**：
  - `cargo test --no-default-features --features train-cpu --lib conv_grad`：`6 passed; 0 failed`（新增 `depth_slabs_match_full_weight_backward`）。
  - `conv_check`（默认 `48³ b8`、强制 `TMV_CONV_WGRAD=gemm`、大网 `96³ b2`）：三项最后一行均为 **`0 results off by more than 1e-3`**。

- **Track A 单变量速度收益表（NVIDIA L4，纯 `f32`）**：

| 指标 | `3e40d33` 基线 | Track A (`7c0118b`) | Track A 独立提速 | 同卡 PyTorch `f32` | 同卡 PyTorch `AMP` |
|---|---:|---:|---:|---:|---:|
| `wedge_speed` **cube 48** (`network`, ms/步) | 52.5 | **48.1** | **1.091×** (`-8.4%`) | — | — |
| `wedge_speed` **cube 64** (`network`, ms/步) | 128.5 | **115.6** | **1.112×** (`-10.0%`) | — | — |
| `wedge_speed` **cube 96** (`base 32, L4, b4`, ms/步) | 1451.4 | **1215.6** | **1.194×** (`-16.2%`, **省 235.8 ms/步**) | — | — |
| `conv_bench` **cube 48** `forward / step` (ms) | 14.1 / 54.8 | **10.6 / 48.6** | **前向 1.33× / 整步 1.13×** | 9.0 / 34.4 | 4.1 / 15.6 |
| `conv_bench` **cube 64** `forward / step` (ms) | 35.7 / 134.0 | **27.3 / 115.7** | **前向 1.31× / 整步 1.16×**（前向仅差 Torch `f32` 4%！） | 26.2 / 91.3 | 11.6 / 37.5 |

### 3.4 Track A（`7c0118b`）三大后端编译与 RTX 5080 老规矩全量验收记录（2026-12-05）

- **三大后端编译检查（全部 0 错误）**：
  - **macOS Metal (`pro`)**：`cargo check --no-default-features --features pro --example conv_check --example wedge_speed --example wedge_d1` 通过（0 errors）。
  - **Linux Vulkan (`train-vulkan`)**：`leehowpc` 上 `cargo check --no-default-features --features train-vulkan --example conv_check` 通过（0 errors）。
  - **Linux CUDA + Vulkan (`pro`, `--release`)**：5 个 example 全编译通过（注：WSL2 31 GB RAM 下并发 ThinLTO 链接 5 个大二进制会触发 OOM，采用 `CARGO_PROFILE_RELEASE_LTO=false` + `-j 4` 顺序编译稳定完成）。
- **RTX 5080（Blackwell SM 12.0）`conv_check` 数值检验（三项全 `0` 错）**：
  - `cube 48, base 16, L3, b8` 默认：`network out = 1.0e-7, xgrad = 7.1e-6`，`no-grad out = 1.0e-7` → **`0 results off by more than 1e-3`**。
  - `cube 48` 强制 `TMV_CONV_WGRAD=gemm`：`network out = 9.5e-8, xgrad = 8.3e-6` → **`0 results off by more than 1e-3`**。
  - `cube 96, base 32, L4, b2` 大网：`network out = 9.7e-8, xgrad = 9.2e-6` → **`0 results off by more than 1e-3`**。
- **RTX 5080 空闲独占背靠背速度对照（Track A `7c0118b` vs 基线 `3e40d33`，纯 `f32`，`P0 2610–2782 MHz`）**：

| 测速项（`batch = 4`） | 基线 (`3e40d33`, ms/步) | Track A (`7c0118b`, ms/步) | RTX 5080 实测提速 | 备注 |
|---|---:|---:|---:|---|
| `wedge_speed` **cube 48** `network` | 31.9 | **27.5** | **1.16×** (`-13.8%`) | `conv_bench` 前向 `9.4 -> 6.0 ms` (**1.57×**)，整步 `30.6 -> 27.4 ms` |
| `wedge_speed` **cube 64** `network` | 71.6 | **61.6** | **1.16×** (`-14.0%`) | `conv_bench` 前向 `17.3 -> 11.5 ms` (**1.50×**)，整步 `70.4 -> 61.9 ms` |
| `wedge_speed` **cube 96** (`b32, L4, b4`) | 632.5 | **535.9** | **1.18×** (**省 96.6 ms/步**) | 12/19 层走 `gemm-mma wgrad` |
| `wedge_speed` **cube 48** `refill`（完整训练步） | 48.8 | **42.4** | **1.15×** (`-13.1%`) | 含 GPU `turn/cut/noise/refill` |
| `wedge_speed` **cube 64** `refill`（完整训练步） | 99.4 | **85.0** | **1.17×** (`-14.5%`) | 含 GPU `turn/cut/noise/refill` |

  - *工程发现（待合流顺手修）*：在 `conv_bench 64` 探针中，`wgrad 4x16x64³>1 k1 s1 p0` 的 `gemm-mma` 耗时 `971 ms`（`M = 1` 仅 1 CTA，随后被 `pick()` 正确淘汰选回 `kernel 0.65 ms`）。合并阶段可在 `gemm_weight_grad_kind` 入口直接过滤 `co < 16 || (kd == 1 && kh == 1 && kw == 1)`，消去首次冷启动 ~1 s 探针开销。
- **模体 `phantom_shapes`（1500 步，seed 2，mode a）与真实电镜 `TS_01`（4200 步，`HOLDOUT_PRODUCT=1`）端到端验收**：
  - **`phantom_shapes` seed 2**：`loss = 0.8884`（基线 `0.8886`），`held_frc = 0.9094 ± 0.0032`（`shapes2` 3 种子基线均值 `0.9097`；`r5` `0.9135`；`r6` `0.9148`），`overall_corr = 0.9411`，`rods_fidelity = 0.7658`（`shapes2` 3 种子均值 `0.8040 ± 0.0771`），`blobs_fidelity = 0.6881`，无 NaN、无退化。
  - **`TS_01` holdout（4200 步）**：
    - `WBP`：`(0.05, 0.25) FRC = 0.362 ± 0.038`
    - `r5` 基线 `product (refill)`：`(0.05, 0.25) FRC = 0.729 ± 0.032`（4 频段 `0.922 / 0.790 / 0.747 / 0.463`；7 视角 `[0.831, 0.797, 0.764, 0.755, 0.697, 0.687, 0.575]`）
    - **Track A (`7c0118b`) `product (refill)`**：**`(0.05, 0.25) FRC = 0.732 ± 0.032`**（**高于基线 `+0.003`**；4 频段 `0.912 / 0.768 / 0.760 / 0.472`；7 视角 `[0.834, 0.801, 0.767, 0.752, 0.697, 0.695, 0.577]`，7 视角中 5 胜 1 平 1 微差 `0.003`；`clos_run.py`: `closure 0.91, pole 0.74, wedgeP 0.696` vs `r5` `0.94 / 0.84 / 0.76`）。

---

## 3.5 阶段 2（Track B 并行消融）：3D U-Net 专属代数优化（精确 8 抽头 `2×2×2` 多相 `raise3d_act` + 跳跃连接消 `cat/split`）

### 3.5.1 实验记录：Track B（分支 `exp/s2-polyphase-skip` @ `eced664`，Colab Slot 0：NVIDIA L4 24 GB SM 8.9）

- **测试环境**：NVIDIA L4（`23034 MiB`，SM 8.9，12 vCPU，`flock` 互斥、无 `rustc` 争用），PyTorch `2.14.1+cu130`。`Net` 参数结构与模型存档 **100% 零改动**。
- **数学构造与工程突破（`B1` 直接落地最优的 8 抽头 `2×2×2` 形式）**：
  - 沿每个空间轴，相位 $p_a \in \{0,1\}$ 与局部 2 抽头 $d_a \in \{0,1\}$ 将原 $3$-抽头 $[w_0,w_1,w_2]$ 线性映射为 $A = [[1,0,0],[0,1,1],[1,1,0],[0,0,1]]$。直接用折叠权重 $\hat W [8 C_{\text{out}}, C_{\text{in}}, 2, 2, 2]$（`tmv_poly_w_fold`）对低分辨率输入 `x` $[B, C_{\text{in}}, D, H, W]$ 做 **单次统一 `2×2×2`（`stride=1, pad=1`）卷积** 得 $U [B, 8 C_{\text{out}}, D+1, H+1, W+1]$，各相位 $(p_z, p_y, p_x)$ 精确对应子块 $[p_z..p_z+D, p_y..p_y+H, p_x..p_x+W]$！
  - **收益机理**：`raise` 的 MAC 计算量严格缩减 **3.375×**（`64` vs `216`），`im2col` 列矩阵缩小 **25.4×**，彻底消去高分辨率 `double(x)` 分配与反向 `halve`，且 $N = 8 C_{\text{out}}$（`128 / 256`）与 $K = 8 C_{\text{in}}$ 全是 2 的幂，正好打满 Tensor Core tile；并融合了 `tmv_phase_to_space`（重排+加偏置+LeakyReLU）与反向 `tmv_space_to_phase_grad`（Leaky 梯度+打包）及伴随折叠 `tmv_poly_dw_fold`（同时加速训练与 `refill / apply` 推理）。
  - 同时顺带修掉 `weight_grad_grouped` 在输出尺寸小于核尺寸时的潜在边界 bug。

- **数值验证结果（全部通过，接近浮点极限）**：
  - `cargo test --no-default-features --features train-cpu --lib conv_grad`：**`6 passed; 0 failed`**（新增 `polyphase_raise_and_skip_split_match_reference`）。
  - `conv_check`（`cube 48, batch 8` 与 `cube 96, batch 2`）：整网输出相对误差 **`9.4e-8` / `9.7e-8`**，输入梯度 **`7.5e-6` / `8.2e-6`**，最后一行均为 **`0 results off by more than 1e-3`**。

- **Track B 四组独立消融对比表（NVIDIA L4，纯 `f32`，ms/步）**：

| 配置 | `POLYPHASE (B1)` | `SKIP_SPLIT (B2)` | Cube `48³` `wedge_speed` (ms) | Cube `48³` `fwd / step` (ms) | Cube `64³` `wedge_speed` (ms) | Cube `64³` `fwd / step` (ms) | Cube `96³` (`b32, L4`) `wedge_speed` (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`3e40d33`)** | — | — | 52.5 | 14.1 / 54.8 | 128.5 | 35.7 / 134.0 | 1451.4 |
| **A0（双关对照）** | 0 | 0 | 55.2 | 14.3 / 55.5 | 135.6 | 36.0 / 133.6 | 1452.5 |
| **`B1` 独开（默认）** | **1** | **0** | **45.5** | **10.6 / 46.4** | **113.3** | **27.3 / 111.2** | **1192.6** (**省 259 ms，1.22×！**) |
| **`B2` 独开** | 0 | 1 | 55.8 | 13.8 / 56.4 | 136.2 | 35.1 / 134.9 | 1446.7 |
| **`B1 + B2`** | 1 | 1 | 47.0 | **10.5** / 47.0 | 113.5 | **26.1** / 112.5 | **1189.4** |
| **同卡 PyTorch `f32`** | — | — | — | 9.0 / 34.4 | — | 26.2 / 91.2 | 759.7 (`fwd 223.4`) |
| **同卡 PyTorch `AMP`** | — | — | — | 4.1 / 15.6 | — | 11.6 / 37.1 | 340.8 (`fwd 112.4`) |

- **逐层高亮 & 消融结论**：
  - `raise0`（`32->16 @48³`）总计从 `~11.8 ms` 暴降至 **`2.6 ms`（4.2× 提速！）**；
  - **`B1` 压倒性胜出**（全尺寸整步提速 `1.15×–1.22×`、前向提速 `1.32×–1.33×`，且消掉了高分 `double(x)` 显存），默认开启；
  - **`B2`（拆 `up.c1` 为两次卷积）实测结论**：前向微快 `0.5–1.2 ms` 且 `96³` 省 `905 MB` 显存，但因 `wgrad` 把 `grad` 从显存读了两遍（`48³/64³` 反向反慢 `0.6–1.3 ms`），故默认关闭、保留为 `TMV_CONV_SKIP_SPLIT=1` 省显存开关（未来更优解是把 `skip` 直接融进 `B1` 的 `tmv_phase_to_space` 输出核里，零拆卷积且零 `cat/split`！）。

---

## 4. 阶段 3（Track C 并行消融）：跨后端 `f16` 混合精度（AMP）+ 动态 `LossScaler` + 单核 `FusedAdam` 反缩放

### 4.1 实验记录：Track C（分支 `exp/s3-f16-amp` @ `408bb60`，Colab Slot 2：NVIDIA L4 24 GB SM 8.9）

- **测试环境**：独立 NVIDIA L4（`23034 MiB`，Ada Lovelace SM 8.9，12 vCPU，`855b7cfde673`），PyTorch `2.14.1+cu130`。
- **核心设计实现**：
  1. **三后端硬件 `f16` 矩阵单元检测**：`has_f16_mma` 检查 `cmma / mma / cube_mma` 对 `F16 × F16` 的支持，并同步更新 `wgpu` 的 `has(t)`，使 Apple Silicon Metal 的 `simdgroup_matrix<half>` 也能走硬件矩阵乘。`TMV_CONV_AMP=0` 可一键关闭。
  2. **100% `f32` 主权重与外部接口**：`Conv3d` 权重/偏置、`Net` 输入/输出、残差 `input + from_amp(head)`、MSE/频域损失、`AdamState (p, m1, m2)` 全留 `f32`；仅 U-Net 主干激活走 `f16`（所有自定义 CubeCL 内核泛型化为 `F: Float`，空间/通道归约在寄存器中以 `f32` 累加，权重梯度与偏置梯度直接输出 `f32`）。
  3. **三条关键 `f16` 底层发现与修复**：
     - `deviation()` 内强制先转 `f32` 再求和，解决 `>65M` 元素 `f16` 张量 `float_sum` 溢出 `65504 -> Inf` 的假报错；
     - `pick()` 中 `f16` 前向与 `xgrad` 改用未计时的 `f32` 探针作真值参考（`tol = 5e-3`），避免 `direct/flip` 在 `f16` 寄存器累加（`C_in = 128..512` 漂移 `1.5e-2–4.2e-2`）反把 `f32` 累加的精确 `ImplicitGemm` 踢出；
     - **发现 `cubek-convolution` 在 `f16` 且 `C_out >= 64` 时带 `Some(bias)` 触发 `64 KB > 48 KB` 共享内存超限回退 `direct`**：在 `gemm_forward` 中遇到该错误自动改调 `bias = None` 的 `ImplicitGemm` + 原地 8 路向量化 `NDHWC` 加偏置，解锁全部深层 `f16` Tensor Core，使 `cube 96` 整步从 `1645.5 ms` 骤降至 **`1026.1 ms`**。
  4. **动态 `LossScaler`（`init = 4096, max = 65536`）+ 单核 `tmv_adam` 零开销反缩放**：通过 `tmv_grad_bad` 单标量检测 `NaN/Inf`（遇溢出跳过更新并 `scale *= 0.5`），正常步直接把 `inv_scale` 传入 `tmv_adam` 寄存器相乘（零额外内核发射）。

- **数值与端到端训练收敛验证（全部通过）**：
  - `cargo test --no-default-features --features train-cpu --lib conv_grad`：**`5 passed; 0 failed`**。
  - `conv_check`（`cube 48, batch 8` 与 `cube 96, batch 2`）：
    - 严格 `f32` 检验：**`0 results off by more than 1e-3`**；
    - 专项 `f16 AMP` 检验：**`amp: 0 results off by more than 1.5e-2`**（全网残差误差 `8.8e-4–3.3e-3`，`scaler inf-skip: unchanged true, scale 2048, skipped 1`）。
  - **1500 步 `wedge_d1` `phantom_shapes` seed 2（模式 a，开启 `AMP=1`，全程 0 NaN、0 跳步）**：
    - **`loss = 0.88917`**（基线 `0.8886`）
    - **`held_frc = 0.9175 ± 0.0033`**（甚至高于 `f32` 基线 `0.9148`！`held_gain = +0.4347`）
    - `overall_corr = 0.9426`，`rods_fidelity = 0.9129`，`blobs_fidelity = 0.6969`，端到端含数据 `step_s = 0.0530 s`（L4 全程仅 `89.9 s`）。

- **Track C 单变量速度与显存收益表（NVIDIA L4，不含 Track A/B）**：

| 配置 (`batch = 4`) | `3e40d33` (`f32`) | `AMP=0` (`f32`) | **`AMP=1` (`f16`)** | 相对基线提速 | 峰值显存（`f32` → `AMP=1`） | PyTorch `f32` | PyTorch `AMP` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **cube 48** `wedge_speed` (ms) | 51.9 | 54.2 | **41.4** (`fwd 7.2`) | **1.25×**（前向 **1.90×**，反超 Torch `f32` `9.0 ms`） | `1978` → **`1800 MiB`** (`-9.0%`) | 34.3 (`fwd 9.0`) | 15.1 (`fwd 4.1`) |
| **cube 64** `wedge_speed` (ms) | 127.4 | 134.5 | **93.3** (`fwd 14.7`) | **1.37×**（前向 **2.43×**，反超 Torch `f32` `26.4 ms` **1.8×**！） | `4260` → **`3566 MiB`** (`-16.3%`) | 91.7 (`fwd 26.4`) | 36.5 (`fwd 11.7`) |
| **cube 96** `wedge_speed` (ms) | 1422.7 | 1453.5 | **1026.1** | **1.39×** | **`13424` → `9118 MiB` (`-32.1%`, `-4.3 GB`！比 PyTorch AMP `14198 MiB` 还省 5 GB！)** | 741.2 (`20750 MiB`) | 337.8 (`14198 MiB`) |

- **最振奋的逐层发现（Cube 64, batch 4）**：
  - `16>16 @64`：前向 **`1.07 ms`**（紧贴 PyTorch AMP `1.00 ms`），`xgrad` **`0.94 ms` 反超 PyTorch AMP cuDNN（`1.44 ms`）1.53×**！
  - `32>16 @64`：前向 **`2.21 ms`**（紧贴 PyTorch AMP `2.11 ms`），`xgrad` **`1.25 ms` 反超 PyTorch AMP cuDNN（`1.96 ms`）1.57×**！
  - **剩余唯一瓶颈彻底暴露**：在 `AMP=1` 整步 `93.5 ms` 中，前向仅 `14.7 ms`、`xgrad` 仅 `~12 ms`，而标量 `tmv_wgrad_4` 一项独吞 **`~64 ms`（占整步 68%！）**。一旦叠加 Track A 的 Tensor Core `wgrad` + Track B 的多相分解 + 面向 `C=16..32` 的并行 Split-K `f16` Tensor-Core `wgrad`，整步耗时将直接冲进 PyTorch AMP 同档甚至反超！

---

## 5. 阶段 4：合并分支（Tracks A + B + C，`agy/conv-speed-v2` @ `788acd1`）三后端与双卡实测验收

### 5.1 合并期实测抓出的关键大块精度问题（`788acd1`）

- **现象**：合并三轨在 Colab L4 跑 `96³ (base=32, L4, batch=4, AMP=1)` 时，`wgrad` 在 `K = 4 × 96³ = 3,538,944` 下 `gemm` 与 `gemm-mma` 同时相对 `tiles`/`kernel` 漂移 **`6.4e-3 ~ 6.8e-3`**（超过 `TOLERANCE_F16 = 5e-3` 被 `pick()` 剔除；而 `b=2` 时减半至 `~3.3e-3` 未触发）。
- **根因**：此前 `gemm_weight_grad_kind` 仅对 `DType::F32` 开启 Split-K；`f16` 走单次 kernel 沿 `K = 3.54M` 连续做 `221,184` 次 NVIDIA Tensor Core MMA（`f32` 累加采用 RTZ 向零截断），在 `|acc| ~ 10³` 量级上每步截断偏置累积到 `~6.6e-3`（若放大到 `256³`、`K = 16.8M` 将漂移 >3%）。
- **修复（`788acd1`）**：对 `f16` 同样开启零拷贝 Split-K，默认 `max_k = 262,144 (= 64³)`（保留 `TMV_CONV_WGRAD_SPLIT_K` 覆盖能力）：`48³`/`64³` 纯按 batch 切分无深度片开销，`96³–256³` 将单次 MMA 连续步数压到 `≤ 16,384`，RTZ 误差压至 `< 5e-4`（比容差低 10×）。修复后在 RTX 5080 全尺寸基准（含 `96³ b32 b4` 与 `128³ b32 b1`）下 **`0` 个 `wgrad left out`**。

### 5.2 三后端编译与正确性硬门禁结果（全部通过）

| 检查项 | 平台 / 后端 | 结果 |
|---|---|---|
| CPU 单元测试 `conv_grad` (`train-cpu`) | Linux x86_64 | **7 passed; 0 failed**（含 `f16` polyphase、`depth_slabs`、`LossScaler`） |
| macOS Metal 编译 (`--features pro`) | Apple Silicon | **0 errors**（无新增警告） |
| Linux Vulkan 编译 (`--features train-vulkan`) | Linux (`leehowpc`) | **0 errors** |
| Linux CUDA+Vulkan 编译 (`--release --features pro`) | Colab L4 & `leehowpc` | **0 errors**（WSL2 逐例 `LTO=false -j 4` 零 OOM） |
| `conv_check 48`（默认 & `wgrad=gemm`） | Colab L4 & RTX 5080 | **`f32: 0`（`<1e-3`），`amp: 0`（`<1.5e-2`）**（5080 `out 9.5e-7, xgrad 7.8e-6`） |
| `conv_check 96`（`base 32, L4`，默认 & `wgrad=gemm`） | Colab L4 (`b=2`) & RTX 5080 (`b=1`) | **`f32: 0`（`<1e-3`），`amp: 0`（`<1.5e-2`）**（5080 `out 2.7e-7, residual 8.4e-4, xgrad 9.3e-6`, `7.0 GB`） |

### 5.3 双卡实测速度与峰值显存（A + B + C 协同收益）

#### A. Colab NVIDIA L4（24 GB, SM 8.9）

| 配置 | Baseline `3e40d33` (`f32`) | A+B+C `f32` | **A+B+C `AMP=1`** | 相对基线提速 | 峰值显存（`f32` → `AMP=1`） |
|---|---:|---:|---:|---:|---:|
| `cube 48` (`b16 L3 b4`) | 52.5 ms | 40.0 ms (1.31×) | **30.3 ms** | **1.73×**（快过 PyTorch `f32` `34.3 ms`） | `2,058` → **`1,838 MiB`** |
| `cube 64` (`b16 L3 b4`) | 128.5 ms | 93.9 ms (1.37×) | **70.1 ms** | **1.83×**（快过 PyTorch `f32` `91.7 ms` 1.31×） | `4,428` → **`3,726 MiB`** |
| `cube 96` (`b32 L4 b4`) | 1451.4 ms | 991.7 ms (1.46×) | **679.8 ms** | **2.14×** | `14,440` → **`9,696 MiB` (`-4.74 GB`!)** |
| `cube 128` (`b16 L3 b1`) | — | — | **167.1 ms** | — | **`4,044 MiB`** |
| `cube 128` (`b32 L4 b1`) | — | — | **440.3 ms** | — | **`7,992 MiB`** |

#### B. 本地 RTX 5080（16 GB, Blackwell SM 12.0, `P0 2880 MHz`, `<12 GB` 安全守卫）

| 配置 | Baseline `3e40d33` (`f32`) | A+B+C `f32` | **A+B+C `AMP=1`** | 相对基线提速 | 峰值显存（`AMP=1`） | 备注 |
|---|---:|---:|---:|---:|---:|---|
| `cube 48` network (`b16 L3 b4`) | 31.9 ms | **23.9 ms** (1.33×) | 28.2 ms (`conv_bench`: `fwd 5.2 / fwd+bwd 21.5 / step 25.8`) | **1.33×** (`f32`) / **1.81× fwd** | `3,279 MiB` | `48³` 上 `LossScaler::all_finite` 同步占 `+4.3 ms`，后续可优化为异步/间隔检测 |
| `cube 64` network (`b16 L3 b4`) | 71.6 ms | 52.8 ms (1.36×) | **48.6 ms** | **1.47×** | `5,161 MiB` | 比 `f32` 省 `692 MiB` |
| `refill 48` card (`b16 L3 b4`) | 48.8 ms | **37.9 ms** (1.29×) | 39.0 ms | **1.29×** | `3,369 MiB` | — |
| `refill 64` card (`b16 L3 b4`) | 99.4 ms | 74.4 ms (1.34×) | **67.4 ms** | **1.47×** | `5,485 MiB` | 4200 步仅需 **~4.7 分钟** |
| `cube 96` network (`b16 L4 b4`) | — | — | **139.5 ms** | — | **`6,427 MiB`** | — |
| `refill 96` card (`b16 L4 b4`, `ctx96`) | — | — | **183.6 ms** | — | **`8,303 MiB`** | 4200 步仅需 **~12.8 分钟**，稳在 12 GB 红线内 |
| `cube 96` network (`b24 L4 b4`) | — | — | **246.8 ms** | — | **`9,323 MiB`** | 安全低于 12 GB |
| `cube 96` network (`b32 L4 b4`, IsoNet2 容量) | 632.5 ms (`14.9 GB` 蓝屏 `0x133`) | — | **341.3 ms** | **1.85×** | **`11,139 MiB`** | 省 ~3.8 GB，脱离蓝屏边缘；训练时 `b=2` 更宽裕 |
| `cube 128` network (`b16 L3 b1`) | — | — | **113.1 ms** | — | **`5,479 MiB`** | ~9 steps/s |
| `cube 128` network (`b32 L4 b1`) | — | — | **246.9 ms** | — | **`9,427 MiB`** | 4 steps/s，完整 4 层 `base=32` |

### 5.4 合并至 `claude/wedge-quality-1796439082`（`d76237e` / `bc70419`）全后端与端到端验收

- **补丁 `bc70419`**：修复 `conv_grad::tests::polyphase_raise_and_skip_split_match_reference` 在 `f16` `slope < 1` 零点变号时的随机单测抖动（与 `conv_check` 一致增加 `same_signs` 保护）。
- **macOS Metal 实卡验收**（Apple Silicon，`TMV_GPU=metal TMV_CHECK_BATCH=4`）：
  - `conv_check`：`f32: 0`（`out 4.9e-8, xgrad 5.1e-8`）、`amp: 0`（`out 2.0e-7, residual 7.1e-4, xgrad 6.6e-6`，`simdgroup_matrix<half>` 命中）。
  - `wedge_speed 48³ b2`：`f32 281.9 ms -> AMP 221.0 ms`（在 A+B 之上再提速 **1.28×**）。
- **CPU 单元测试**（Mac `train-cpu`）：`conv_grad::tests` **`7/7` PASS**、`wedge::tests` **`19/19` PASS**（2 ignored）。
- **端到端训练质量验收**（RTX 5080，驱动升级至 `621.47`，AMP 默认开启）：
  - `phantom_shapes c00`（3 seeds, 1500 steps, cube 48）：`held_frc = 0.9117`（基线 `0.9097`，`39.4 ms/step`，`59 s/seed`，峰值 `3.39 GB`）。
  - `TS_01 D1 c00`（2 seeds, 4200 steps, cube 64）：`held_frc = 0.7154`（`0.7185 / 0.7123`，高于 D1 基线 `0.705 ± 0.008`，`68 ms/step`，`4.8 min/seed`，峰值 `5.96 GB`）。
  - `TS_01` 产品 holdout（`HOLDOUT_PRODUCT=1 TMV_WEDGE_RESTORE_LOW=0`）：`held_frc = 0.720 ± 0.034`（基线 `0.725 ± 0.036`），全流程 **`322 s` (`5m22s`) vs 基线 `653 s`（2.03× 端到端提速）**，峰值 `5.84 GB`。
  - **大视野/大容量压力与质量检验（RTX 5080 驱动 `621.47` 零故障）**：
    - `ts01-ctx96-b16`（`96³, b16, L4, b4, count=120, FULL=1, 4200 steps, s1`）：`807 s`（`0.183 s/step`），峰值 **`7,701 MiB`**，`held_frc = 0.7040 ± 0.0315`（`0.2–0.35` 频段跌至 `0.396`）。
    - `ts01-ctx96-b32`（`96³, b32, L4, b4, count=120, FULL=1, 4200 steps, s1`，完整 IsoNet2 容量）：`1782 s`（`0.412 s/step`），峰值 **`13,883 MiB`**，连续 30 分钟 98% GPU 稳跑零崩溃；`held_frc = 0.7210 ± 0.0310`（仅比 `64³ full` 高 `+0.002`，说明与 IsoNet2 `0.799` 的 `+0.078` 差距根源并非容量/视野，而是训练管线、掩码与归一化结构差异）。

---

## 6. 阶段 5：零拷贝融合 `NDHWC` CubeCL `batch_norm3d_act`（`63ee40b`）全后端验证与精度突破

### 6.1 动机与设计

- **根因诊断**：在 `2d9780f` 接入原生 5D `BatchNorm3d` 后，`phantom_shapes` 与 `TS_01` 质量同步跃升（`rods_fidelity 0.743 -> 0.9694`，`TS_01 held_frc 0.7205 -> 0.7479`），但 Burn 默认 `batch_norm_train` / `batch_norm_train_backward` 每层做 4 次 `float_swap_dims(0, 1) + float_reshape`（触发 5D `NDHWC ↔ NCDHW` 全量转置拷贝）外加 `f16 ↔ f32` 5D 转型拷贝，导致 `64³ b16 L3` 训练从 `67.7 ms/step` 暴慢 8× 到 `546.9 ms/step`（38.5 min）。
- **设计（`63ee40b`）**：在 `src-tauri/src/conv_grad.rs` 中新增 6 个直接操作 contiguous `NDHWC` `f16`/`f32` 的 CubeCL kernel（`tmv_bn_stats_part`、`tmv_bn_stats_finalize`、`tmv_bn_fwd_act`、`tmv_bn_bwd_part`、`tmv_bn_bwd_reduce`、`tmv_bn_bwd_dx`）：
  - **单遍平移均值统计**（以 `anchor = x[0, ch]` 偏移，`f32` 累加），消除大直流偏置下的方差抵消误差；
  - **零拷贝保 `NDHWC`**：直接读写 `f16`/`f32` 激活，不产生 `NDHWC ↔ NCDHW` 转置和 5D `f16 ↔ f32` 拷贝；
  - **全部 kernel `≤ 5` 个 storage buffer**（将 `[mean, inv_std, gamma, beta(, dgamma, dbeta)]` 打包成 1D `[4C]/[6C]` `f32` 向量，部分和打包成 `[2*blocks, C]`），天然兼容 CUDA、Apple Metal、Linux/Windows Vulkan 与 WebGPU（`max_storage_buffers_per_shader_stage = 8`）；
  - 完整接入 `ConvGrad::{bn3d_train_act, bn3d_eval_act}`、`Autodiff` 反向传播（同时覆盖训练态与冻结/推理态）及 `wedge.rs::NormLayer::forward`。

### 6.2 全后端正确性硬门禁与加速验收（`63ee40b`）

| 检查项 | 平台 / 后端 | 结果 |
|---|---|---|
| CPU 单元测试 `conv_grad::tests`（含 `fused_batch_norm3d_act_matches_burn_reference`） | macOS `train-cpu` | **8 passed; 0 failed**（`f32 < 2e-4`、`f16 < 5e-3`，覆盖 `C=1/3/4/8/16`、NCHW/NDHWC、train/eval/frozen） |
| CPU 单元测试 `wedge::tests::net_with_group_norm_and_three_convs_trains_with_adamw` | macOS `train-cpu` | **PASS**（0.75 s） |
| Apple Silicon Metal `conv_check 32`（`TMV_GPU=metal TMV_CHECK_BATCH=4`） | macOS Metal | **`f32: 0`（`bn3d` `7e-8..3e-6`），`amp: 0`（`amp-bn3d` `0..5.0e-4`）** |
| Linux Vulkan 编译（`--features train-vulkan`） | Linux (`leehowpc`) | **0 errors**（7.46 s） |
| RTX 5080 CUDA `conv_check 48`（`TMV_CHECK_BATCH=4`） | RTX 5080 CUDA | **`f32: 0`（`bn3d` `6.7e-8..2.7e-6`），`amp: 0`（`amp-bn3d` `0..2.5e-4`）** |
| **端到端同配置加速与精度对照**（`TS_01` bin4 `64³ b16 L3 2c BN`, 4200 步, seed 1） | RTX 5080 CUDA | **未融合 `t6_bn_2c_64`**：`2310 s`（`546.9 ms/step`），峰值 `6,750 MiB`，`held_frc = 0.7479` <br> **融合版 `t6_fast_verify`**：**`390 s`（`90.0 ms/step`，提速 `6.08×`！）**，峰值 **`6,358 MiB`（`-392 MiB`）**，**`held_frc = 0.7710 ± 0.0228`**（**同尺度反超 IsoNet2 n2n 30 epochs `0.7599 ± 0.0234` 达 `+0.0111`**，`0.02–0.05 = 0.8998`，`0.1–0.2 = 0.7957`，`0.2–0.35 = 0.5094`，`used_frc = 0.8362`，`61.05° = 0.651`，训练耗时仅为 IsoNet2 `44.3 min` 的 **`1/6.8`**，参数量 `1.7M` 仅为 IsoNet2 `24M` 的 **`1/14`**！） |

---

## 7. 阶段 6：高频与低信噪比全维度突破（V2 → V2.6 → Grand-Slam `FREE=0.0`）与生产落地验收

在零拷贝融合 `BatchNorm3d` 解锁 `6.1×` 速度红利后，围绕「**大幅超越 IsoNet2（尤其 `0.10–0.35` 高频）、零过拟合、强鲁棒性（覆盖超低 SNR 与大体积 tomogram）、全后端更快更小**」目标，全部 GPU 消融在两台 Colab NVIDIA L4（24 GB）并行完成（全程不占用本地 RTX 5080），最终将所有验证胜出的物理与几何改进整合入生产代码（`bb51733`、`034bc9b`）。

### 7.1 最终 Grand-Slam 架构（8 项正交胜出技术）

1. **零插值八面体群对称旋转 `O_h`（`oct = true`，40 个非平凡正交置换+镜像）+ 关闭三线性任意角旋转（`free_turns = 0.0`）**：
   - `O_h` 40 项严格零插值变换单步消除三线性插值 $\text{sinc}^2(\pi f)$ 高频衰减，并彻底省去 `512 MiB` 旋转缓冲显存；在已开启 `oct = true` 后将 `free_turns` 从 `0.2 → 0.0`，`TS_01 bin4` `held_frc` 进一步跃升 `+0.0153`、`0.20–0.35` 跃升 `+0.0193`、`61.05°` 跃升 `+0.036`。
2. **纯 Wiener 半图 `FSC(r)` 频域加权损失（`freq_weight = -1.0`）**：
   - 从 `even/odd` 实测各向同性径向相关性估计每个空间频率壳层的信噪比权重 $W(r) = \operatorname{clamp}(\text{FSC}(r), 0.05, 1.0)$，自动压制角落纯噪声对梯度的污染、同时完整保护有信号的 `0.10–0.35` 高频（击败 `-0.5` 与 `0.0`，在 `TS_01 bin4 / bin2 / nav24` 全线胜出）。
3. **经验着色噪声注入（`color_noise = true`）**：
   - 从 `even - odd` 差谱实测径向噪声功率谱 $N(r)$ 生成匹配色散特性的重填噪声，替代白噪声，使网络在缺失楔边界面对与真实电镜一致的噪声统计。
4. **教师输入域严格对齐（`cut_refill = true`）**：
   - 在 `refill` 自训练阶段先对教师输入切除当前缺失楔再由 EMA 教师预测，使教师输入与学生训练分布严格一致（`2c +0.0085`、`3c +0.0064`、`bin2 +0.0025`）。
5. **EMA 教师（`ema = 0.995`）+ 推理分布对齐 `BatchNorm` 统计重校准**：
   - 训练结束时在未旋转、单缺失楔的真实推理分布上重新校准 EMA 网络的 `BatchNorm` 均值/方差，解决旋转双楔导致的 BN 统计漂移，多种子标准差减半（`2c`: `±0.0083 → ±0.0045`；`3c`: `±0.0109 → ±0.0035`）。
6. **通用 Friedel 对称 4 折测试时增强（`tta = 4`）**：
   - 利用三维实信号傅里叶共轭对称性，对单块 tile 原地执行 4 种精确保持任意非对称缺失楔的翻转平均（`[0,0,0] / [0,1,0] / [1,0,1] / [1,1,1]`），**零额外整卷内存开销**，同时适配对称与非对称倾角序列（如 `nav24` `-56°..+64°`）。
7. **物理 `SkipKind::Auto` 残差门控（`FSC(0.20) >= 0.55 → On`，否则 `Off`）**：
   - 取代收敛停滞的可学习标量门控，零额外参数与算力：高/中 SNR（`TS_01 bin4 = 0.857`、`bin2 = 0.664`）自动开启全局残差保高频细节，超低 SNR / 模体（`nav24 = 0.352`、`phantom = 0.493`）自动关闭残差避免透传低信噪比噪声。
8. **体积比自适应采样（`V > 40 × cube³` 启用粗 `bin8` 3D `SpecimenMask` + Best-of-6 `ContCropper` (`|v| > 12σ`)，紧凑体用 Top-1/6 `Bank`）**：
   - 修正早期 `ContCropper` `4.5σ` 阈值误杀高对比 HIV-1 衣壳的 bug（放宽至 `12σ` 仅拒金颗粒并升级 Best-of-6 锦标赛），使大体积 `TS_01 bin2`（`203×cube³`）跃升 `+0.0310`（`0.5633 → 0.5943`），同时保留紧凑体积 `TS_01 bin4`（`25×cube³`）的全局最优 `Bank` 采样。
- **已验证淘汰（不合入默认）**：`GroupNorm`、`FULL=1` 全谱损失、`freq_weight > 0` 反向高频白化、`resblock`、`APPLY_MASK=1` 默认推理掩膜（降 `nav24` `0.0474 → 0.0426`）、`MASK=envelope`、`SPEC_L1=0.5`、`96³ / batch=2` 默认与 `base=24` 默认（均更慢且不优于 `64³ / batch=4 / base=16`）。

### 7.2 `TS_01 bin4`（`wedge_d1` 同尺度，`HOLD=42,62`）消融演进与 IsoNet2 正面对决（Colab L4）

| 方案（均为 `64³ b16 L3 BN + AdamW(0.01)`，除非注明） | 参数量 | L4 耗时 | `held_frc` (`0.05–0.25`) | `0.02–0.05` | `0.05–0.10` | **`0.10–0.20`** | **`0.20–0.35`** | `used_frc` | **`61.05°`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **IsoNet2 n2n**（30 ep, `96³`, 9000 步） | 24.0M | 44.3 min | `0.7599 ± 0.0234` | `0.8985` | `0.8193` | `0.7838` | `0.4721` | `0.7935` | `0.642` |
| 阶段 5 融合 BN 基线 (`2c, 4.2k`, s1) | 1.7M | 6.5 min | `0.7710 ± 0.0228` | `0.8998` | — | `0.7957` | `0.5094` | `0.8362` | `0.651` |
| V2.5 `OCT=1` 独开 (`2c, 4.2k`, s1) | 1.7M | 6.9 min | `0.7801` | `0.8770` | `0.8101` | `0.8095` | `0.5210` | `0.8265` | `0.675` |
| V2.6 `bank + fsc(-0.5) + ema_recalib` (`2c, 4.2k`, s1–2) | 1.7M | 6.8 min | `0.7808 ± 0.0045` | `0.9164` | `0.8313` | `0.8021` | `0.5102` | `0.8305` | `0.653` |
| V2.6 `+ cut_refill` (`2c, 4.2k`, s1) | 1.7M | 7.0 min | `0.7938` | `0.9161` | `0.8286` | `0.8214` | `0.5263` | `0.8267` | `0.681` |
| V2.6 `+ freq_weight=-1.0` (`2c, 4.2k`, s1) | 1.7M | 6.9 min | `0.7981` | `0.9181` | `0.8405` | `0.8225` | `0.5284` | `0.8322` | `0.686` |
| V2.6 `+ FREE=0.0` (`2c, 4.2k`, `fsc=-0.5`, s1) | 1.7M | 6.9 min | `0.8006` | `0.9089` | `0.8344` | `0.8272` | `0.5350` | `0.8309` | `0.698` |
| V2.6 `3c 6k` (`fsc=-0.5, FREE=0.2`, 3 seeds) | 2.4M | 12.6 min | `0.8069 ± 0.0035` | `0.9192` | `0.8473` | `0.8287` | `0.5454` | `0.8285` | `0.719` |
| **Grand-Slam 速配 (`2c, 4.2k, FREE=0.0`, s1)** | **1.7M (`1/14`)** | **7.0 min (`6.3×` 快)** | **`0.8135`** | `0.9109` | `0.8467` | **`0.8400`** | **`0.5530`** | **`0.8314`** | **`0.738`** |
| **Grand-Slam 生产默认 (`3c, 6k, FREE=0.0`, 3 seeds)** | **2.4M (`1/10`)** | **12.7 min (`3.5×` 快)** | **`0.8079 ± 0.0058`**<br>*(s1 `0.8118` / s2 `0.7966` / s3 **`0.8154`**)* | **`0.9106 ± 0.0075`** | **`0.8283 ± 0.0156`** | **`0.8413 ± 0.0006`**<br>*(**`+0.0575`** vs IsoNet2)* | **`0.5545 ± 0.0019`**<br>*(**`+0.0824` / +17.5%**)* | **`0.8282 ± 0.0016`** | **`0.738`**<br>*(s3 **`0.750`**, **`+0.096`** vs IsoNet2)* |

### 7.3 全 4 基准泛化与防幻觉证明（同一套 `Grand-Slam 3c 6k FREE=0.0` 无特调参数）

| 基准数据集（尺寸 & 难度） | 自动判定（`SkipKind::Auto` / 采样模式） | V1 融合 BN 基线 | **Grand-Slam `3c 6k FREE=0.0`** | 净提升 / 门禁结论 |
|---|---|---|---|---|
| **`TS_01 bin4`**（`231×239×120`, 3 seeds） | `FSC(0.20)=0.857 → On` / `Bank` | `0.7710`（IsoNet2 `0.7599`） | **`0.8079 ± 0.0058`**（`0.20–0.35 = 0.5545`, `61.05° = 0.738`） | **`+0.0480` 超 IsoNet2**，`0.20–0.35` 暴涨 **`+0.0824`** |
| **`TS_01 bin2`**（`463×479×240`, s1） | `FSC(0.20)=0.664 → On` / `SpecimenMask + ContCropper` | `0.5654`（`61.05° = 0.459`） | **`0.5966 ± 0.0130`**（`0.05–0.10 = 0.8282`, `0.20–0.35 = 0.2730`, **`61.05° = 0.525`**） | **`+0.0312`**（`61.05° +0.066`，反超 `96³ L4` `0.5675` 达 `+0.0291`） |
| **`nav24`**（`512×512×152`, Falcon 4i 超低 SNR 非对称 `-56°..+64°`, 输入 `0.0320`） | `FSC(0.20)=0.352 → Off` / `SpecimenMask + ContCropper` | `0.0366`（`gain +0.0046`, `63.99° = 0.007`） | **`0.0475`**（**`gain +0.0155`**, `0.20–0.35 = 0.0262`, **`63.99° = 0.023`**） | **净增益 `3.37×` 基线**，最高倾角 `63.99°` 达 `3.3×` |
| **`phantom_shapes`**（`64³`, 3 seeds 防幻觉门禁） | `FSC(0.20)=0.493 → Off` / `Bank` | `overall 0.9508`, `missing 0.9171` | **`overall_corr = 0.9627 ± 0.0011`**, **`missing_corr = 0.9365 ± 0.0012`**, `rods_fidelity = 1.0235 ± 0.0148`, `held_frc = 0.9202 ± 0.0002` | **防幻觉门禁高分通过**（无过拟合、零幻觉） |

### 7.4 生产管线落地（`bb51733`、`034bc9b`）与 4 后端硬门禁实卡全量验收

- **生产代码改动**：
  - `src-tauri/src/wedge.rs`：扩展 `TrainConfig`（全部新增字段 `#[serde(default)]` 向后兼容，不破坏历史配置与旧单测），将全套 Grand-Slam 机制完整接入 `HalvesCard`、`halves_stretch`、`train_halves_and_apply_on`（支持单卡/多卡与 `Check` 断点续训）以及零额外整卷内存的逐 tile `apply_buf_tta`，新增端到端生产单测 `wedge::tests::trains_grand_slam_with_check_and_tta`。
  - `src-tauri/src/tomo/pipeline.rs`：`halves_config(card_mb)` 正式切换为 Grand-Slam 生产默认（`>=8 GB` GPU：`cube=64, 3×2000=6000 steps, batch=4, n_conv=3, free_turns=0.0, oct=true, tta=4, ema=0.995, color_noise=true, cut_refill=true, freq_weight=-1.0, skip=Auto, specimen_mask=true, auto_cont_crop=true`；Apple Metal：`cube=48, 3×1400=4200 steps`；`<8 GB`：`cube=48, 3×2000=6000 steps`）。
  - `src-tauri/examples/wedge_holdout.rs`：新增 `HOLDOUT_ODD=<path>` 支持，使 `HOLDOUT_PRODUCT=1` 可直接在真实电影帧奇偶半栈上端到端验证生产管线。

| 验收门禁项 | 平台 / 后端 | 实测结果 |
|---|---|---|
| 单元测试全套 (`wedge::tests` 23 + `wedge::bench` 5 + `conv_grad::tests` 5 + `tomo::pipeline` 8 + `wedge_d1::tests` 10) | macOS CPU (`--features pro`) | **51 passed; 0 failed**（`cargo check` 3 个 example 0 errors） |
| Apple Silicon 数值门禁 `conv_check`（`TMV_GPU=metal TMV_CHECK_BATCH=4 --release`） | macOS Metal | **`amp: 0`（`<1.5e-2`），`f32: 0`（`<1e-3`），0 BAD** |
| Linux Vulkan 编译门禁（`--no-default-features --features train-vulkan`） | Linux Vulkan | **0 errors**（`VULKAN_CHECK_OK`） |
| NVIDIA CUDA 数值门禁 `conv_check`（`TMV_GPU=cuda TMV_CHECK_BATCH=4 --release`） | Colab L4 CUDA | **`amp: 0`（`<1.5e-2`），`f32: 0`（`<1e-3`），0 BAD** |
| **生产 `HOLDOUT_PRODUCT=1`：`TS_01 bin4`（`RESTORE_LOW=0`, s1, `803 s`）** | Colab L4 CUDA | **`(0.05, 0.25) = 0.864 ± 0.011`**（WBP `0.362` → **`+0.502`**；旧生产 `r5` `0.729` → **`+0.135`**）；四频段 `0.933 / 0.880 / 0.887 / 0.642`（旧 `0.463` → **`+0.179`**）；`61.05° = 0.799` |
| **生产 `HOLDOUT_PRODUCT=1`：`TS_01 bin4`（`RESTORE_LOW=1` 生产默认, s1, `798 s`）** | Colab L4 CUDA | **`(0.05, 0.25) = 0.868 ± 0.011`**（WBP `0.362` → **`+0.506`**；旧生产 `r5` `0.729` → **`+0.139`**）；四频段 `0.928 / 0.895 / 0.887 / 0.643`；7 视角 `[0.888, 0.884, 0.881, 0.886, 0.868, 0.863, 0.803]`（**`61.05°` 破 `0.80` 达 `0.803`**！） |
| **生产 `HOLDOUT_PRODUCT=1`：`TS_01 bin2`（`463×479×240`, `RESTORE_LOW=0`, s1, `849 s`）** | Colab L4 CUDA | **`(0.05, 0.25) = 0.666 ± 0.014`**（WBP `0.199` → **`+0.467` / `3.35×`**）；四频段 `0.820 / 0.863 / 0.576 / 0.346`（`0.20–0.35` 为 WBP `0.081` 的 `4.27×`）；`61.05° = 0.587`；XZ 切片清晰还原 HIV-1 Gag 六聚体高频周期条纹 |
| **生产 `HOLDOUT_PRODUCT=1`：`nav24`（`512×512×152`, Falcon 4i 超低 SNR, `RESTORE_LOW=0`, s1, `821 s`）** | Colab L4 CUDA | **`(0.05, 0.25) = 0.072 ± 0.012`**（WBP `0.050` → **`+0.022` / +44%**，全频段胜过 `WBP+Gauss σ1` `0.061`）；四频段 `0.387 / 0.146 / 0.076 / 0.041 (+0.010±0.001, 10σ)`；11 留出视角 **11/11 全胜 WBP** |

---

## 8. 阶段 8：Wave 4–6 跨学科突破、1.71 GB 满分辨率两级金字塔与 Grand-Slam v2 正式合入验收（`bdc4120`）

> 目标：在守住「最大保真、零幻觉、跨形态鲁棒（病毒/薄膜/细纤维/空冰）、单卡 12–16 GB 消费级显卡可跑满分辨率 `bin1`」北极星的前提下，将 Wave 5–6 在 Colab **RTX PRO 6000 Blackwell (98 GB)** 上经过多基准消融与六维金标准验证的全部胜出创新合入生产管线，并果断彻底删除已证伪死代码（净减 **167 行**）。

### 8.1 Grand-Slam v2 生产合入 5 大核心创新（`bdc4120`）与证伪淘汰清单

1. **三段式物理自适应残差门控（`SkipKind::Auto`，零额外参数）**：
   - 基于偶/奇两半图在 `r = 0.20` 处的实测跨半图相干性 `FSC(0.20)` 自动切换三种物理通道：
     - **`FSC(0.20) >= 0.55`**（高/中 SNR，如 `TS_01 bin4 = 0.88`、`bin2 = 0.66`）→ **`SkipKind::On`**（全频直接残差保锐利高频细节；避免 `Wiener 7³` 在高 SNR 造成 `-0.012..-0.025` 过度平滑）；
     - **`0.25 <= FSC(0.20) < 0.55`**（中低/极低 SNR，如 `nav24 = 0.357` `-3.5 dB`）→ **`SkipKind::Wiener`**（冻结型 `7³` 实域对称维纳 FIR 滤波直连，仅透传高信噪比低中频、拦截高频散粒噪，实测同时击败 `On` 与 `Off`）；
     - **`FSC(0.20) < 0.25`**（极强噪/满分辨率细尺度，如 `TS_01 bin1 = 0.102`、`128³ phantom_shapes = 0.078`）→ **`SkipKind::Off`**（彻底关闭残差透传，防高频散粒噪泄漏）。
   - 金字塔粗尺度阶段内部设置 `coarse_wiener_skip`（`>= 0.25 → Wiener`），保证 `bin2` 低频骨架干净无噪。
2. **20 掩膜原位倾斜留出训练 `SSDU-tilt v2`（`ssdu_p = 0.25`，金字塔内自动置 `0.0`）**：
   - `25%` 训练步保持原生水平坐标系不旋转，随机施加 20 种物理缺失掩膜（14 种 `6°–26°` 高倾角边缘裁切 + 6 种内部扇区留出）与 Millard–Chiew `mean_sum_new` 频谱归一化，严格区分 `phys_keep` 物理实测源与补全目标，并升级柔和归一化样品掩膜权重 `(0.85 * m + 0.15).sqrt()`。
   - `1.71 GB bin1` 满分辨率金字塔内实测 `ssdu_p = 0.0` 显著胜过 `0.25`（`0.2968` vs `0.2719`，因 `5.4 Å/px` 下 `64³` 视野仅 `34 nm`，需 `100%` 步数投入完整 `O_h` 旋转重填），因此在自动金字塔内部自动置 `0.0`。
3. **紧凑块库 `70/20/10` 分层采样 + `p90` 去极值（`stratified = true`，仅紧凑 `Bank` 生效）**：
   - 仅在紧凑块库模式（`!use_cont`）启用 `signal_cubes_stratified`（70% 强样品 + 20% 膜/边过渡 + 10% 空冰负样本）与 `p90` 异常值滤除，且 `RadialSpectrum::measure` 始终严格只在强样品 Tier-1 块上测定以防空冰污染噪声谱。
   - 大体积连续裁切（`use_cont == true`，如 `bin2`/`nav24`/`bin1`）继续使用 `SpecimenMask + Best-of-6 ContCropper::sample`（实测 `ContCrop` 强行混入 30% 空冰会令 `bin2` 掉点 `-0.040..-0.080`）。
4. **满分辨率自动两级平滑高斯金字塔（`pyramid = true`，`bigbuf::Buf` 零爆内存）**：
   - 在 `train_halves_and_apply_on` 中当 `dims.iter().all(|&d| d >= 256) && len >= 128_000_000` 时自动启用：粗尺度 `bin2` 全步数 `64³` 重建大尺度三维骨架 → 通过自适应 `C_ref` 截止频率 `f_cut ∈ [0.08, 0.125]` 的平滑高斯窗 `fill_wedge_low` 无损移植至满分辨率缺失楔（保持实测锥零篡改）→ 细尺度 `bin1` 同样仅用 `64³` 精雕高频细节；且与 `Check` 断点续训严格零泄漏。
5. **大体积连续裁切诚实 `TrustMap` `seen` 追踪**：
   - `use_cont == true` 时实时记录最多 2048 个量化已训练块原点并返回给 `HalvesFit.origins`，修复 `TrustMap` 的 `seen` 标记覆盖。
- **已科学证伪并彻底删除的死代码（`-417` 行，严禁复辟）**：
  1. `Terwilliger-DC` 分块硬掩膜后处理（`terwilliger_dc_debiased`）：在体模、`bin1`、`bin4`、`bin2` 四套基准上四战四败（`bin4 tm_max` 由 `7.76` 跌至 `6.04`）→ 已删除。
  2. `SkipKind::WienerSep`（`25³` 可分离大核维纳残差）：在 `64³` 边界产生严重截断伪影且慢 2 倍，`bin1` 由 `0.244` 暴跌至 `0.203`、`sph 0.389` → 已删除。
  3. `fill_wedge_low_v2`（平顶 Tukey + `1.25×` 补偿窗）：中频过冲压低 `bin1` 球形度（`0.846 → 0.588`），实测不敌平滑高斯 `fill_wedge_low`（`0.2892` vs `0.2968`）→ 已删除。
  4. `Unroll=2` 作为默认：慢 2 倍，在 `bin4` 漏入噪声、在 `nav24` 导致振幅塌缩 → 不作为默认。

### 8.2 Wave 5–6 跨形态与满分辨率消融冠军汇总（Blackwell 98 GB，`wedge_d1` + `eval_6d`）

| 基准数据集 | 关键配置 | 耗时 | 核心指标（真值相关 / 留出 FRC） | 极端角 / 高频 / 幻觉 / 下游指标 |
|---|---|---:|---|---|
| **`128³ phantom_shapes`**（防幻觉真值） | `r3_ph_champ_L3` (`Auto→Off + SSDU v2 + ctx2n + Stratified`) | `104 s` | **`overall_corr = 0.8975`** (#1), `missing = 0.8106` | **`rods_missing = 0.9517`** (#1), **`rods_unrel = 0.0822`**（**幻觉 `-37%`** #1）, `sheets = 0.5131`, `held_frc_hi = 0.2329` (#1) |
| **`128³ phantom_shapes`**（超轻量 `L2`） | `ph_dream_L2`（仅 60 万参数） | `70 s` | `overall_corr = 0.8940`, `missing = 0.8098` | **`sheets_missing = 0.5458`**（**`+0.067`** #1）, **`sheets_fid = +0.0075`** (#1) |
| **`TS_01 bin4`**（`231×239×120`, `tilts`, `Bank 240, 6k`） | **`r3_b4_prod_tilts_on`**（`Auto→On + SSDU v2 + Stratified`） | `313 s` | **`held_frc = 0.8137`**（**`+0.0538` 超 IsoNet2 `0.7599`**；超 v1 均值 `0.8079`） | `0.02–0.05 = 0.9144`, `0.10–0.20 = 0.8411`, `0.20–0.35 = 0.5458`, **`61.05° = 0.730`**, **`3dfsc_z/xy = 1.0053`**, **`sph = 0.9728`**, `tm_max = 7.48` |
| **`TS_01 bin2`**（`463×479×240`, `ContCrop`） | **`r2_b2_ssdu_v2`**（`Auto→On + SSDU v2`, `STRATIFIED=0`） | `345 s` | **`held_frc = 0.5951`** | **`sph = 0.8242`**, `3dfsc_z/xy = 1.1034`, `tm9999 = 5.94`, `tm_max = 6.75`, `opt_gain = 1.023` |
| **`nav24`**（`512×512×152`, `-3.5 dB` 超低噪） | **`r3_nav24_wiener_champ`**（`Auto→Wiener 7³ + SSDU v2`） | `332 s` | **`held_frc = 0.0524`**（**净增益 `+0.0184`, `+26%` 破历史纪录！**） | **`used_frc = 0.2380`** (#1), **`cnr = 2.70`** (#1), `snr_db = -2.24 dB`, `beta = 1.012`, `opt_gain = 1.000`（胜过 `Off 0.0508`） |
| **`TS_01 bin1`**（`927×959×480`, `1.71 GB`, `5.4 Å/px`） | **`r3_b1_pyr_gauss_wiener`**（平滑高斯金字塔 `64³`, `coarse Wiener + fine Off`, `ssdu=0`） | `937 s` | **`held_frc = 0.2968`**（**`5.77×` WBP `0.0514`**, `+22%` 超单尺度 `64³` `0.2438`, 超大块 `96³` `0.2713` & `128³` `0.2525`！） | **`61.05° = 0.219`** (`+43%` #1), **`0.20–0.35 = 0.0524`** (`+33%` #1), **`tm_max = 6.93`** (#1), `snr_db = +1.03 dB` (#1), `cnr = 7.17`, `enl = 211.0`, `sph = 0.788` |

### 8.3 `bdc4120` 正式版全栈硬门禁验收（Apple Silicon Metal + Blackwell CUDA + `1.71 GB` 满分辨率自动金字塔）

| 验收门禁项 | 平台 / 后端 | 实测结果 |
|---|---|---|
| 单元测试全套 (`wedge::tests` + `wedge::bench` + `conv_grad::tests` + `tomo::pipeline` + `wedge_d1::tests`) | macOS CPU (`--features pro,cli`) | **56 passed; 0 failed**（含旧版 JSON 兼容校验；0 编译错误，0 新增告警） |
| Apple Silicon 数值门禁 `conv_check 32` (`TMV_GPU=metal TMV_CHECK_BATCH=4 --release`) | macOS Metal | **`amp: 0`（`<1.5e-2`），`f32: 0`（`<1e-3`），0 BAD** |
| NVIDIA CUDA 数值门禁 `conv_check 48` (`TMV_GPU=cuda TMV_CHECK_BATCH=4 --release`) | Colab Blackwell CUDA | **`amp: 0`（`<1.5e-2`），`f32: 0`（`<1e-3`），0 BAD** |
| **生产 `HOLDOUT_PRODUCT=1`：`TS_01 bin4`（`RESTORE_LOW=1` 生产默认, `330 s`）** | Colab Blackwell CUDA | **`(0.05, 0.25) = 0.861 ± 0.012`**（WBP `0.362` → **`+0.499`**）；四频段 `0.931 / 0.890 / 0.884 / 0.631`；7 视角 `[0.884, 0.881, 0.877, 0.881, 0.858, 0.858, 0.792]` |
| **生产 `HOLDOUT_PRODUCT=1`：`TS_01 bin2`（`463×479×240`, `RESTORE_LOW=0`, `352 s`）** | Colab Blackwell CUDA | **`(0.05, 0.25) = 0.662 ± 0.017`**（WBP `0.199` → **`+0.463` / `3.33×`**）；四频段 `0.816 / 0.866 / 0.572 / 0.333`；7 视角 `[0.715, 0.685, 0.664, 0.673, 0.666, 0.660, 0.569]` |
| **生产 `HOLDOUT_PRODUCT=1`：`nav24`（`512×512×152`, `-3.5 dB` 自动命中 `Wiener 7³`, `337 s`）** | Colab Blackwell CUDA | **`(0.05, 0.25) = 0.073 ± 0.011`**（WBP `0.052` / Gauss `0.061`，超 v1 `0.072`）；四频段 `0.345 / 0.150 (+0.027, 6.7σ) / 0.076 / 0.045`；**13/13 留出视角全胜 WBP** |
| **生产 `HOLDOUT_PRODUCT=1`：`TS_01 bin1`（`927×959×480`, `1.71 GB` 自动两级平滑高斯金字塔, `908 s`）** | Colab Blackwell CUDA | **`(0.05, 0.25) = 0.387 ± 0.020`**（WBP `0.080` → **`4.84×`** / Gauss `0.103` → **`3.76×`**）；四频段 **`0.865 (+0.559) / 0.592 (+0.426, 60σ!) / 0.326 (+0.258, 5.43×) / 0.080 (+0.059, 4.21×)`**；7 视角 `[0.457, 0.422, 0.396, 0.398, 0.382, 0.367, 0.288]`（**`61.05° = 0.288`, `4.50×` WBP `0.064`!**） |






