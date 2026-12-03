# 3D 卷积训练为什么慢，改了什么，怎么在 GPU 上测

2026-12-03。给 leehowpc（WSL，RTX 5080）和 Mac（Metal）上的测试会话。
代码在 `Leehow/TifMrcView` 分支 `claude/project-thread-uio9iy-conv`（基于 `claude/project-thread-uio9iy` @30db09a；不要合并、不要开 PR、不要动 main）。

**第二轮（§2.2 以后）的速度数字都没有在 GPU 上测过。** 云端没有 GPU：只验证了能编译（`pro`，Linux）、CPU 上每种算法与 Burn 的梯度逐元素一致、`wedge` 单元测试通过、小尺寸基准能跑通。第一轮（提交 3b7a2a4）已在 5080 上实测，结果在 §0.1。"预期"是由实测的逐层数字加估算拼出来的，以实测为准。

---

## 0. 基线（已实测，RTX 5080 / CUDA / Burn 0.22.1，改动前）

`wedge_speed`，秒/步，三列 = 旧数据路径 / 新数据路径 / 纯网络（前向 + 反向 + Adam）：

| 配置 | host | card | network |
|---|---|---|---|
| cube 48, base 16, 3 层, batch 4（约 170 万参数） | 0.4447 | 0.4408 | 0.4399 |
| 同上 + equivariant（每步两次网络） | 0.872 | 0.870 | 0.435 |
| cube 64 | 1.210 | 1.211 | 1.198 |
| cube 96, base 32, 4 层 | 9.63 | 9.59 | 9.61 |

数据路径不是瓶颈，时间全在网络里。96³/base32/4 层比 IsoNet2（PyTorch，2400 万参数，96³，batch 2，约 0.3 秒/步）慢约 30 倍。

### 0.1 第一轮实测（3b7a2a4，RTX 5080 / CUDA）

整步毫秒，Burn 梯度 → 第一轮（grouped 权重梯度 + flip 输入梯度，前向 direct）：

| 配置 | burn | 第一轮 | PyTorch 2.7.1 f32（前向） | 差距 |
|---|---|---|---|---|
| cube 48, base 16, 3 层, batch 4 | 446.5 | 234.7（1.9×） | 19.1（3.3）；amp + channels_last 11.0 | 12× |
| cube 64 | 1212.7 | 569.1（2.1×） | — | — |
| cube 96, base 32, 4 层, batch 2 | 6025.6 | 9796.0（**更慢**） | 166.7（42.7） | 59× |

- cube 96 / base 32 / batch 4 的 `wedge_speed` 超过 20 秒/步（原 9.6），显存峰值 15.85 GB，几乎占满。
- 逐层（cube 48, batch 4，毫秒）：wgrad burn → grouped：1>16 39.1 → 4.9，16>16 41.6 → 14.4，32>16 46.1 → 25.2；xgrad 10.4 → 1.77，18.9 → 6.5。通道多的层 grouped 反而更慢：128>64 @48 batch 2 wgrad 145.9 → 339.8。
- Burn 的 implicit GEMM：**前向 0.34–1.37 ms（direct 0.22–3.73），f32 在 CUDA 上能用**；xgrad 0.64–0.73 ms；wgrad 在 48³ 的大层上 15.95–23.0 ms。
- 没有任何报错；48×48 核的分组 2D 卷积在 CUDA 上能编译、能跑。

结论：第一轮只解决了"权重梯度线程太少"；grouped 只在通道少时赢，前向 / 输入梯度该用 GEMM，大通道的权重梯度要另一种算法，显存要有上限。

## 1. 原因（读 Burn 0.22.1 / burn-cubecl / cubek-convolution 0.3.1 源码）

Burn 的 CubeCL 后端靠 **autotune** 在几种卷积核之间挑最快的。我们的发行构建没有开 `autotune`（它会在首次使用时把所有任务的所有算子都试一遍；SAM 在 M1 Max 上加载慢 15–20 倍）。不开的时候 `ConvStrategy::default()` = `Direct`，三条路径分别是：

| | 没开 autotune 时走的代码 | 问题 |
|---|---|---|
| 前向 | `cubek-convolution/src/kernels/forward/direct.rs`：NHWC，每个输出体素一个线程（输出通道按 4 向量化），循环 27×C_in | 直接卷积，没有分块和共享内存；能用，不是瓶颈 |
| **权重梯度** | `burn-cubecl/src/kernel/conv/backward_weight/fallback.rs` `conv_weight_grad_no_groups`：把 batch 当通道、把**输出梯度当卷积核**，再调一次直接卷积 | 卷积核 = 整个特征图。线程数只有 C_in·27·C_out/4（16→16 层：1728 个；第一层 1→16：108 个），每个线程串行走完 batch 的全部体素（48³×4 = 442 368 次）。显卡上万个核只有几个在干活。上游自己在 `im2col.rs` 的注释里写了："That is the worst shape a direct convolution kernel can be handed" |
| 输入梯度 | `backward_data/fallback.rs` → `conv_transpose3d.rs`：NCDHW 标量核，每个（体素, 通道）一个线程，内层每个 tap 一次整数除法和取余 | 比前向慢几倍 |

这解释了实测的三个现象：(1) 时间随体素数**超线性**增长（线程数不变、每线程循环变长、缓存命中变差）；(2) 网络越宽越不吃亏、分辨率越高越吃亏；(3) Vulkan 和 CUDA 一样慢（是算法形状问题，不是代码生成问题）。

上游的补救（`wgrad_im2col`、把收缩维切块的 `wgrad_im2col_1x1_split`、implicit GEMM）都只注册在 autotune 的候选里。其中 implicit GEMM 的权重梯度（M = C_out，N = 27·C_in，K = batch×体素）同样是 K 方向串行；`wgrad_im2col` 要把输入物化 27 份（3D）。CUDA 上 f32 没有 tensor core 组合（只有 f16/bf16/tf32），所以 f32 的 implicit GEMM 在 CUDA 上不可用，Metal 上可用。

网络本身（`wedge.rs` `Net`）没有别的大头：`double()` 是 3 次 `repeat_dim`，`leaky_relu` 是 3 个逐元素核（反向再几个），Adam 每个参数十来个小核。这些加起来估计十几毫秒量级，等卷积快了以后才值得看（见 §5）。

## 2. 改了什么

### 2.1 第一轮（5be7e51、3b7a2a4）

- `src-tauri/src/conv_grad.rs`：训练用 3D 卷积，用 Burn 的 backend extension（`#[backend_extension(Cube, Flex, Autodiff)]`）登记自己的反向；`wedge.rs` 的 `Net` / `Block` 改调 `conv_grad::conv3d`（模型结构、参数名、保存格式不变）；`Cargo.toml` 对所有平台打开 burn 的 `extension`，加了只给基准用的 `train-autotune`。
- 权重梯度 `grouped`：深度轴放进 2D 分组卷积的 groups。输入梯度 `flip`：输出梯度与翻转并交换通道轴的核做一次前向卷积。

### 2.2 第二轮：每层每种计算，在设备上量一次，取最快的

`conv_grad.rs` 现在对一层的三种计算各有几种"形式"，全部是 Burn 已有的算子（没有任何厂商专用代码）：

| 计算 | 形式 | 说明 |
|---|---|---|
| 前向 | `direct` | Burn 的直接卷积核 |
| | `gemm` | Burn 的 implicit GEMM（`conv_forward(…, ImplicitGemm)`）。CUDA 上直接试，不支持时它返回错误、换下一种；wgpu（Metal / Vulkan）上只在设备列出 f32 矩阵指令时才试 |
| 输入梯度（stride 1） | `flip` / `flip-gemm` | 翻转核的前向卷积，走 direct 或 GEMM |
| | `gemm` | Burn 的 GEMM 输入梯度（`conv_data_backward`） |
| 输入梯度（stride 2） | `burn` | 下采样层很小，仍用 Burn 的 |
| 权重梯度 | `grouped` | 第一轮的分组 2D 卷积；临时内存超过 4 × `TMV_CONV_TILE_MB` 时不参选（这就是 cube 96 把显存撑满的那部分） |
| | `tiles` | **新**：按"输出的深度切片 × batch"做批量矩阵乘：`grad[z, n]`（[C_out, H'·W']）× 输入的列（[H'·W', 27·C_in]），再对 (z, n) 求和。K 方向被切成 D'·N 段并行（48³ batch 4 = 192 段 × 2304），不再串行。列矩阵一个 slab 一个 slab 地建，一次不超过 `TMV_CONV_TILE_MB`（默认 256 MB），所以内存有上限 |
| | `gemm` | Burn 的 GEMM 权重梯度（K 方向串行，实测 16–23 ms） |

**选哪种**：在 GPU 上，某个形状（批大小 × 通道 × 体素 × 核 × stride × 设备）第一次出现时，每种形式先跑 1 次（编译核），同步，再计时跑 2 次，取最快的，本进程内一直用它（`conv_grad::choices()` 能列出来，`conv_bench` 会打印）。相当于只对这三种计算、按形状固定下来的 autotune，不全局打开 Burn 的 autotune，也不靠事先写死的表（Metal / Vulkan / CUDA 上最快的形式不一样）。代价：训练的第一步多花几秒（约 18 个形状 × 每种形式 3 次调用 + 核编译）。CPU（单元测试）不计时，用每个列表的第一种。

环境变量（对比用）：`TMV_CONV_GRAD=burn` 整个换回 Burn 的反向；`TMV_CONV_FWD` / `TMV_CONV_XGRAD` / `TMV_CONV_WGRAD` 给所有层指定一种形式；`TMV_CONV_TILE_MB` 列矩阵的上限。

只在训练的前向里用 GEMM；推理（`net.valid()`、整图 apply）仍是 Burn 的 direct，没有动。

正确性（云端 CPU 已验证）：`conv_grad::tests::gradients_match_burns` 对 7 种形状，把 `grouped`、`tiles`（一个 slab，和一次只放一个切片两种）、`flip`、以及经 autodiff 的整层（输出、输入梯度、权重梯度、偏置梯度）都和 Burn 的比，相对误差 ≤ 2e-4；`the_fastest_form_is_kept` 检查"量一次、记住、之后只跑最快的"；`slabs_fit_the_budget` 检查分块。`cargo test --no-default-features --features pro --lib -- wedge conv_grad`：31 通过。

**没有做的**（原因见 §5）：f16 / bf16 激活；GEMM 相关的三个函数在云端只编译过，没执行过（CPU 后端没有它们）。

## 3. 第二轮的预期（由 §0.1 的实测逐层数字 + 估算）

`tiles` 没有实测，它的成本主要是建列矩阵的内存流量（27 × 输入激活，写一遍读一遍）：16 通道 @48³ batch 4 约 0.76 GB，估 5–8 ms；所以下面每个数都给了"tiles 如估计"和"tiles 不赢（退回 grouped / gemm）"两种情况。

| 配置 | 现在（实测） | 预期整步 | 相对 PyTorch f32 |
|---|---|---|---|
| cube 48, base 16, 3 层, batch 4 | 234.7 ms（burn 446.5） | 110–160 ms；tiles 不赢时 150–190 ms | 6–10×（torch 19.1） |
| cube 64 | 569.1 ms（burn 1212.7） | 250–380 ms | — |
| cube 96, base 32, 4 层, batch 2 | 9796 ms（burn 6026） | 0.8–1.5 s，显存不再比 Burn 的路径多出几个 GB | 5–9×（torch 166.7） |

拆开看 cube 48（毫秒）：前向 GEMM 约 12，输入梯度 GEMM 约 10，权重梯度约 55（tiles）或 90（grouped / gemm），**其余 30–80 是逐元素算子和 Adam**（`leaky_relu` 每次 3 个核、`double()` 3 次复制、cat、偏置、每个参数十来个小核；实测整网前向 33–66 ms，而卷积本身用 direct 也只有约 25 ms）。

**所以这一轮到不了"PyTorch 的 2–3 倍以内"**（cube 48 要 40–57 ms）。剩下的两块都不是换一种现成算子能解决的，见 §5。

## 4. 测试步骤

### 4.1 leehowpc（WSL，CUDA）

```bash
nvidia-smi          # GPU 是否空闲；膜分割训练在跑：touch /opt/cryoet/membrane-run1/membrane.stop，用完告诉那个线程

export CUDA_HOME=/home/box/cryoet/tools/cuda-wsl/usr/local/cuda-12.8
export CUDA_PATH=$CUDA_HOME
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
ls $CUDA_HOME/nvvm/libdevice/libdevice.10.bc      # 必须存在
export TMV_GPU=cuda

git clone https://github.com/Leehow/TifMrcView.git ~/tmv-conv 2>/dev/null || true
cd ~/tmv-conv && git fetch origin claude/project-thread-uio9iy-conv && git checkout claude/project-thread-uio9iy-conv && git pull
git log --oneline -3          # 提交号写进报告
cd src-tauri
cargo build --release --no-default-features --features pro --example conv_bench --example wedge_speed
```

（编译卡在 `tracel-llvm-bundler`：见 `wedge-d1-howto-20261203.md` §1 的处理办法。首次编译 20–40 分钟。程序开头必须打印 `device CUDA`，打印 `device CPU` 就停下查环境变量。）

```bash
B=target/release/examples

# A. 逐层 + 整网（约 5–10 分钟；每层打印 fwd 2 种、xgrad 4 种、wgrad 4 种、auto 及其选中的形式和内存；
#    整网三行 burn / direct+flip+grouped（= 第一轮）/ auto，最后列出每个形状选了什么）
$B/conv_bench                         | tee ~/conv_bench_48.txt
TMV_BENCH_CUBE=64 $B/conv_bench       | tee ~/conv_bench_64.txt
TMV_BENCH_CUBE=96 TMV_BENCH_BASE=32 TMV_BENCH_LEVELS=4 TMV_BENCH_BATCH=2 TMV_BENCH_REPS=3 $B/conv_bench | tee ~/conv_bench_96.txt

# B. 真实训练步：与 §0 基线同一条命令，新旧各一次
TMV_SPEED_ONLY=network $B/wedge_speed                          # 新（auto；前 20 步不计时，量形式的那几秒在里面）
TMV_CONV_FWD=direct TMV_CONV_XGRAD=flip TMV_CONV_WGRAD=grouped TMV_SPEED_ONLY=network $B/wedge_speed   # 第一轮（应复现 0.236）
TMV_CONV_GRAD=burn TMV_SPEED_ONLY=network $B/wedge_speed       # Burn 的梯度（应复现 0.44）
$B/wedge_speed                                                 # host / card / network 三个数
TMV_SPEED_EQUI=2 $B/wedge_speed
TMV_SPEED_CUBE=64 $B/wedge_speed
TMV_SPEED_CUBE=96 TMV_SPEED_BASE=32 TMV_SPEED_LEVELS=4 TMV_SPEED_STEPS=40 TMV_SPEED_ONLY=network $B/wedge_speed   # 另开一个终端 watch -n1 nvidia-smi，记显存峰值
TMV_CONV_TILE_MB=64 TMV_BENCH_ONLY=layers $B/conv_bench        # 列矩阵上限调小，看 tiles 一列变多少

# C. PyTorch 对照（torch 2.7 cu128）
python3 ../scripts/conv_bench_torch.py                         | tee ~/torch_48.txt
python3 ../scripts/conv_bench_torch.py --amp --channels-last   | tee ~/torch_48_amp.txt
TMV_BENCH_CUBE=96 TMV_BENCH_BASE=32 TMV_BENCH_LEVELS=4 TMV_BENCH_BATCH=2 TMV_BENCH_REPS=3 python3 ../scripts/conv_bench_torch.py | tee ~/torch_96.txt

# D. 上游 autotune 能做到多少（另一个 target 目录，再编译一次；首次运行要调优，慢。第一轮查过这个特性能编译，第二轮没有重查）
cargo build --release --no-default-features --features train-autotune --example conv_bench --target-dir target-autotune
target-autotune/release/examples/conv_bench | tee ~/conv_bench_48_autotune.txt     # 跑两遍，报第二遍
# （train-fusion 在这个分支上本来就编译不过：nad_eed_gpu.rs、motion/sum_gpu.rs 直接取 CubeBackend 原始张量，与本次改动无关，所以没有 fusion 这一项。）

# E. 数值：训练结果没有变坏（CPU 单测，另需一次 debug 编译，约 3 分钟）
cargo test --no-default-features --features pro --lib conv_grad
cargo test --no-default-features --features pro --lib wedge
```

可选（Vulkan，Windows 原生；WSL 里没有 Vulkan）：同一分支在 `C:\Users\leeeh\code\` 下编译，`set TMV_GPU=vulkan`，跑 A 和 B 的前两条。

### 4.2 Mac（Metal）

```bash
cd <仓库>/src-tauri && git fetch origin claude/project-thread-uio9iy-conv && git checkout claude/project-thread-uio9iy-conv && git pull
cargo build --release --no-default-features --features pro --example conv_bench --example wedge_speed
B=target/release/examples
TMV_GPU=metal $B/conv_bench | tee ~/conv_bench_metal_48.txt          # 开头应为 device Metal
TMV_GPU=metal TMV_BENCH_CUBE=32 $B/conv_bench | tee ~/conv_bench_metal_32.txt
TMV_GPU=metal TMV_SPEED_ONLY=network TMV_SPEED_STEPS=40 $B/wedge_speed
TMV_GPU=metal TMV_CONV_GRAD=burn TMV_SPEED_ONLY=network TMV_SPEED_STEPS=40 $B/wedge_speed
python3 ../scripts/conv_bench_torch.py --device mps                  # 有 torch 的话
```

Metal 上要特别看：(1) 有没有核编译或执行报错（分组 2D 卷积的核是 48×48、tiles 的批量矩阵乘、三种 GEMM，都没在 Metal 上跑过这些形状）；(2) 三个 gemm 列有没有数（Metal 有 f32 矩阵指令）；(3) auto 选了什么。

### 4.3 要报的数

1. 每台机器、每个后端：`conv_bench` 的完整输出（逐层表、整网三行、每个形状选中的形式和各形式的毫秒数）。
2. `wedge_speed` 的 network 数：auto、第一轮、Burn（`TMV_CONV_GRAD=burn`），cube 48 / 64 / 96；以及 host / card / equivariant。
3. PyTorch 同一张表（f32；`--amp --channels-last`）。
4. autotune 构建的 `conv_bench`（第二遍）。
5. 任何 panic / 核编译错误的原文、显存峰值（`nvidia-smi` 看一眼 96³ 那次）。
6. 结论：auto / burn、auto / torch（整步）；逐层 tiles 对 grouped 对 gemm 谁赢；整网 fwd+back 减去逐层 auto 之和（= 逐元素开销）。

## 5. 还差的部分，和下一步（需要在有 GPU 的机器上开发）

1. **权重梯度不物化列矩阵**。`tiles` 的上限是 27 倍激活的内存流量；cuDNN 级别的做法是一个专门的核：每个线程块负责一段体素，把输入窗口读进共享内存，直接累加 [C_out × 27·C_in] 的部分和，最后再归并。这要写一个 CubeCL 核（仓库里已有先例：`nad_eed_gpu.rs`），同一份核在 Metal / Vulkan / CUDA 上都能跑，但必须边写边在 GPU 上量，云端做不了。预期把 cube 48 的权重梯度从约 55 ms 降到 10–15 ms。
2. **逐元素算子**。把"偏置 + leaky_relu"并进卷积这个自定义算子的前向和反向（各 1 个核，而不是 3 + 若干个），`double()` + 3³ 卷积改成低分辨率的相位分解卷积，Adam 的更新合成一个核；或者修好 fusion 构建（`nad_eed_gpu.rs` / `motion/sum_gpu.rs` 直接取 `CubeBackend` 张量，开 `train-fusion` 编译不过）再量。预期 30–80 ms → 10–20 ms。
3. **f16 / bf16（tensor core）**。这一轮没做，理由：(a) 实测 f32 的 GEMM 前向已经是 0.34–1.37 ms 一层，差距不在前向；PyTorch 的 amp 也只是 19.1 → 11.0；(b) 我们的损失是按元素平均的，输出梯度量级约 1e-6，低于 f16 的最小正规数 6e-5，直接转半精度会下溢成 0，必须先做逐层的梯度缩放（相当于 GradScaler），这要在 GPU 上验证数值；(c) Metal 的 f16 张量在 cubecl-wgpu 里是否可用没有查实。等 1、2 做完、卷积重新成为大头时再做，先在 `conv_bench` 里加一列 f16 的 GEMM 时间来决定值不值。
4. 如果 `conv_bench` 显示某个形状上 Burn autotune（`train-autotune` 构建）选的核比我们三种都快，把那个核加进对应的形式列表即可（`burn_cubecl::kernel::conv` 里公开的函数），量一次的机制不用变。

做完 1 和 2 后 cube 48 的估计是 12 + 10 + 15 + 15 ≈ 50 ms，才进入 PyTorch 的 2–3 倍以内。
