# 交接：缺失楔网络训练的 GPU 速度（2026-12-04）

给单独开 worktree 专门攻克速度问题的 agent。先读完这份，再读
`conv-speed-20261203.md`（前三轮做了什么、怎么测）和 `src-tauri/src/conv_grad.rs`
的模块注释。

## 1. 目标和底线

**目标**：在不出错的前提下，把缺失楔网络（`src/wedge.rs` 的 `Net`，3D U-Net）
训练一步的时间降下来。三个后端都要能跑：CUDA、Metal、Vulkan。用户不用 CPU 训练，
CPU 只跑单元测试。

| 指标（`wedge_speed`，`TMV_SPEED_ONLY=network`，秒/步） | Burn 原样 | 第三轮（结果有错） | PyTorch f32 | 要做到 |
|---|---|---|---|---|
| cube 48，base 16，3 层，batch 4 | 0.44 | 0.070 | 0.019 | ≤ 0.07，越接近 torch 越好 |
| cube 64 | 1.20 | 0.177 | — | ≤ 0.18 |
| cube 96，base 32，4 层，batch 4 | 9.6 | 1.13 | 约 0.3（IsoNet2 的整步） | ≤ 1.1 |

第三轮的数字是在自写内核还开着、结果有错的情况下量的，只能当参考。现在的
87c6726 还**没有**用 `wedge_speed` 量过，第一件事就是量它（见 §4）。

**底线（每次改动都要过，不过就不能合并）**：

1. `conv_check`（默认设置，再加一组 cube 96 / base 32 / levels 4 / batch 2）最后一行
   `0 results off by more than 1e-3`。说明见 §3.4。
2. `wedge_d1` 的 phantom_shapes seed 2（模式 a，1500 步，默认设置）：loss 约 0.89
   （87c6726 是 0.889，卷积改动前的 e020d84 是 0.88），held_frc 约 0.91（87c6726 是 0.914）。
   loss 停在 5 以上，或者出现 NaN，就是坏了。
3. CPU 单测：`cargo test --no-default-features --features train-cpu --lib conv_grad`。
4. Mac 上 Metal 能跑通 `conv_check`（Vulkan 有条件时也跑）。

只看速度、不跑 1 和 2，就是重复这次的错误：第三轮快了 6 倍，但有几层的梯度是错的，
训练在 phantom_shapes 上 6 次里 6 次发散，用它跑出来的对比结果全部作废。

## 2. 代码现状

分支 `claude/project-thread-uio9iy`（缺失楔新算法的主分支，还没合到 main）。
请从它的最新提交开一个自己的分支（例如 `agy/conv-speed`），做完再合回这个分支，
不要直接合到 main。

速度相关的提交，按顺序：

| 提交 | 内容 |
|---|---|
| 5be7e51、3b7a2a4 | 第一轮：`conv_grad.rs`，通过 Burn 的 `backend_extension` 自己写卷积的反向（grouped 权重梯度、flip 输入梯度） |
| f434ca5 | 第二轮：每层每种计算在设备上各量一次，留最快的（`pick`） |
| 0d7345c | 第三轮：自写 CubeCL 内核，包括权重梯度 `tmv_wgrad_1/4`、leaky ReLU 前向/反向、上采样 `double`、下采样梯度 `halve` |
| acd0d04 | `examples/conv_check.rs`：每层每种形式都和 Burn 自己的结果对比 |
| 5ce2c53 | `pick` 先拿列表里第一种形式当参考，偏差超过 `TOLERANCE`（1e-3）的不选；逐元素内核在每个尺寸第一次调用时自检（`checked`） |
| 87c6726 | 自写内核默认关掉，`TMV_CONV_KERNELS=1` 才开。训练恢复正常，但慢了多少还没量 |
| （本文档同一提交） | `conv_check` 在 slope 0.1 时只用输出判 BAD，见 §3.4 |

`conv_grad.rs` 的结构：

- `conv3d_act(conv, x, slope)`：卷积加 leaky ReLU，训练里每一层都走这里。
- 三种计算各有一组形式：
  - 前向：`direct`、`gemm`。
  - 输入梯度：`flip`、`flip-gemm`、`gemm`。
  - 权重梯度：`grouped`、`tiles`、`gemm`、`kernel`。
- `pick`：按形状计时，选最快的，并拒绝偏差大的。
- 环境变量：
  - `TMV_CONV_FWD`、`TMV_CONV_XGRAD`、`TMV_CONV_WGRAD`：强制某一种形式。
  - `TMV_CONV_GRAD=burn`：整套换回 Burn 自己的反向。
  - `TMV_CONV_KERNELS=1`：打开自写内核。
  - `TMV_CONV_FUSE=0`：激活和上采样不用融合内核。
  - `TMV_CONV_TILE_MB`：tiles 的列矩阵上限。

## 3. 已知事实和没解开的问题

### 3.1 Burn 的 implicit GEMM 权重梯度在一些形状上是错的

87c6726 上的 `conv_check` 记录到的偏差：

- `8x16x24³>32 k3`：0.67–0.94。
- `8x1x48³>16 k3`：0.29–0.69。
- `8x16x48³>1 k1` 和 `8x16x48³>16 k3`：约 3e-3–5e-3。

`pick` 现在会把它剔掉（stderr 打印 `conv_grad: gemm left out for wgrad …`）。

还不知道原因：是 cubek-convolution 0.3.1 的 bug，还是 CUDA 上用了 TF32、f16 一类的
低精度累加。值得查，因为在大层上 gemm 往往最快。如果是上游 bug，在本地写一个最小
复现，记下来；先不要去上游提 issue，问过用户再说。

### 3.2 自写内核到底有没有错，还没定论

- acd0d04 的 `conv_check`（内核开着）：`tmv_wgrad_1`（ci=1 的层）偏 1.3，`tmv_leaky` 偏约 1.6。
- 5ce2c53（内核开着，但每个尺寸先自检）：训练学不动，loss 6.4。还看到过一个
  "left out" 的形式仍被选中。
- 87c6726 加 `TMV_CONV_KERNELS=1`：`conv_check` 里 auto 选回了 `kernel`，但 stderr
  **没有**任何内核偏差的行，slope 1 的 auto 行也全对。所以单独看，内核像是对的。
- 正在跑的对照：87c6726 加 `TMV_CONV_KERNELS=1` 跑 phantom seed 2，结果会在 leehowpc 的
  `~/denoise-compare/round-20261204b/r4/repro_s2_k1.txt`。先看它：
  - 如果训练正常，问题出在 5ce2c53 之前的选形式逻辑，内核可以按原样重新打开，
    速度大概就回来了。
  - 如果训练还是坏的，就是内核的问题。

**新线索（87c6726 + `TMV_CONV_KERNELS=1` 的 `conv_check`，r4/cc_k1.txt）**：

- 强制 `wgrad=kernel` 时，slope 1 只有 down0.c1（`8x1x48³>16 k3`，输入通道 1，走
  `tmv_wgrad_1`）是错的，wgrad 偏 1.6。其余 17 层（走 `tmv_wgrad_4`，以及 head 那层
  co=1 也走 `tmv_wgrad_1`）误差都在 1e-6 到 3e-5。
- 但同一个文件里，`pick` 计时时 kernel 在这一层**没有**被剔除（stderr 没有 kernel 的
  left out 行），picked 列表里这一层还选了 kernel。也就是说，同样的输入，pick 里的
  结果和参考一致，强制跑一次却错。
- 两者的区别：pick 在每次计时前后都 `B::sync(device)`，比对时读回数值；强制和训练时
  没有同步，结果直接交给下一个 Burn 操作（`float_sum_dim`）。所以最像的解释是：
  **内核还没写完，下一个操作就读了它的输出**。也就是说，我们 launch 的内核没有被正确
  排进 Burn 和 CubeCL 的依赖顺序里，比如流不同，或者 handle 记的是创建它的流。
  down0.c1 那层的内核最慢（每个线程要循环 48×48），所以最容易暴露出来。逐元素内核在
  `checked` 里也是先同步再比，同样查不出这种错。
- 这也能解释 5ce2c53 的现象：自检全过，训练却坏了。
- 验证方法：强制 kernel，在 `kernel_weight_grad` 返回前加一次 `Cube::sync`，看
  down0.c1 是否变对。如果变对，就要找到不用全局同步也能让依赖正确的办法，例如照 Burn
  自己的内核写法 launch，或者用 `TensorArg`。另外，`pick` 的比对应该改成不同步时的
  结果，否则发现不了这类错。

读代码时注意到、但还没证实的几个疑点（`mod cube` 里的 `buffer()`、`grid()`、各 `launch`）：

1. `buffer()` 用 `BufferArg::from_raw_parts(handle, len)`，但 CubeCL 0.11.3 在
   `KernelLauncher::process_buffer` 里**不用**传进去的长度，内核里的 `out.len()` 取的是
   `handle.size_in_used() / elem_size`。如果 Burn 给的 handle 比张量大（内存池对齐、复用），
   `i < out.len()` 就挡不住越界：线程会读写张量后面的内存。这能解释为什么内核只跑一次
   自检，也会把别的张量写坏。修法：边界改用作为参数传进去的元素个数，或者改用
   `TensorArg`、`LinearView`。
2. 我们的内核用默认的 `#[cube(launch)]`。Burn 自己的内核
   （`burn-cubecl-0.22.1/src/ops/numeric.rs` 的 `full_kernel`）写法是
   `#[cube(launch_unchecked, address_type = "dynamic")]`，加
   `address_type!(tensor)`、`CubeDim::new(&client, units)`、
   `calculate_cube_count_elemwise`、`into_linear_view()`。照它的写法重写最稳。
3. `grid()` 用 `CubeCount::Static(min(groups, 65535), ceil(groups/65535), 1)`，
   `ABSOLUTE_POS` 在 CubeCL 里按 x、y 线性化，应该没问题，但大张量时要验证。
4. 流同步：内核和 Burn 的操作在不是同一个流上时，CubeCL 能否正确等待，没有查过。

### 3.3 速度数字不能混着比

- phantom 训练的 `step_s` 0.189（87c6726，wedge_d1，`--profile fast` 编译）包含数据
  生成和 refill，和 `wedge_speed` network 一列不是同一个量，不能拿来和 0.070 比。
  请用同一条 `wedge_speed` 命令比新旧。
- 量速度用 `--release`（或者确认 `--profile fast` 和 release 差多少）。`fast` 关了 LTO，
  codegen-units 256，主机侧开销可能更高，而小内核多的时候主机侧开销是要紧的。

### 3.4 conv_check 在 slope 0.1 时的 BAD 是比对方式造成的

各种形式的前向结果和 Burn 的差约 3e-4（矩阵单元的舍入），靠近 0 的输出会翻符号。
leaky 的导数在这些位置于 1 和 0.1 之间跳，梯度就会差 1e-2 到 2.5e-1，而内核本身没错。

87c6726 上，关内核、开内核、开内核但关融合，三组的 slope 0.1 行都是这样；整网那几行
是 0 BAD。所以本次提交把 slope 0.1 的判定改成只看输出：梯度超限时标 `(signs)`，
不算 BAD。slope 1 的四项照旧都要在 1e-3 以内。

## 4. 建议的顺序

1. **先量现状**（87c6726 和本提交，`--release`）。命令见 `conv-speed-20261203.md` §4.1。
   - `TMV_BENCH_BURN=0` 跑 `conv_bench` 的 48、64、96 三组，拿到逐层时间和 auto 选中的形式。
   - `TMV_SPEED_ONLY=network wedge_speed` 跑 48、64、96 三组。
   - 另跑一次 `TMV_CONV_KERNELS=1`，看关内核到底损失了多少，损失在哪些层。
2. 看 §3.2 的对照结果，决定内核是要修还是可以直接打开。修的话按 §3.2 的疑点 1、2
   用 Burn 的写法重写，然后每个内核单独加一个 GPU 上的对比（参考 `conv_check`），
   尺寸要包括非 256 倍数和 ci=1。
3. 再往下压（按预期收益排）：
   - **f16/bf16 张量核**：混合精度，f32 主权重，加 loss scaling。PyTorch 用 amp 加
     channels_last 是 11 ms，f32 是 19 ms。
   - **channels-last 贯穿全网**：现在权重梯度内核前后各有一次 permute 加 contiguous。
   - **逐元素融合**：Burn 的 fusion（`train-fusion` 特性）。现在这个分支编译不过，因为
     `nad_eed_gpu.rs`、`motion/sum_gpu.rs` 直接取 CubeBackend 的原始张量，要先改那两处。
   - **Adam 融合**成一个内核。
   - 修好 §3.1 后，大层用 gemm 权重梯度。
4. 每一步都过一遍 §1 的底线，记下 `wedge_speed` 的数字。

## 5. 环境和规矩

- **leehowpc**（WSL，RTX 5080，CUDA）：
  - 用 `--profile fast` 做测试编译。
  - 共用 `CARGO_TARGET_DIR=/home/box/tmv-target`，不要再开新的 target 目录，旧的用完删掉。
  - CUDA 的环境变量见 `conv-speed-20261203.md` §4.1。
  - 程序开头必须打印 `device CUDA`。
  - GPU 同时只跑一个计时任务。另一个线程可能正在用这块卡重跑缺失楔对比
    （`~/denoise-compare/round-20261204b/`）：先 `nvidia-smi` 看一眼，有人在用就等，
    不要停别人的任务。
- **amax 不要碰**：那台机器专门跑基准。
- **Mac**（M1 Max，Metal）：
  - 第三轮所有内核都在 WGSL 上编译过。Metal cube 48 的数字：0.30 s，Burn 原样 1.44 s。
  - 另一个线程在用 Mac 的 GPU 和 Pro app，跑 Metal 测试前先确认没冲突。
- **实现方式**：只用 Rust 加 CubeCL / Burn，不引入 PyTorch，也不拷贝别人的代码；方法可以参考。
- **提交信息**：开发中的推送加 `[skip ci]`。

## 6. 交回来的东西

- 一个分支加一段说明：每个改动前后的 `wedge_speed` 数字（48、64、96）、`conv_check`
  的最后一行、phantom seed 2 的 loss 和 held_frc。
- 把结果追加到本文件的 §7，或者写进 `conv-speed-20261203.md`。

## 7. 结果记录

（待填）
