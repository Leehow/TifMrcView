# 3D 卷积训练为什么慢，改了什么，怎么在 GPU 上测

2026-12-03。给 leehowpc（WSL，RTX 5080）和 Mac（Metal）上的测试会话。
代码在 `Leehow/TifMrcView` 分支 `claude/project-thread-uio9iy-conv`（基于 `claude/project-thread-uio9iy` @30db09a；不要合并、不要开 PR、不要动 main）。

**本文的速度数字除"基线"一节外都没有在 GPU 上测过。** 云端没有 GPU：只验证了能编译、CPU 上新旧梯度逐元素一致、`wedge` 单元测试通过、小尺寸基准能跑通。下面的"预期"是读代码估出来的，以实测为准。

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

1. **`src-tauri/src/conv_grad.rs`（新）**：训练用的 3D 卷积。前向仍是 Burn 的 `conv3d`；反向用 Burn 的 backend extension 机制（`#[backend_extension(Cube, Flex, Autodiff)]`）登记自己的梯度，只调用各后端都有的通用算子，所以 Metal / Vulkan / CUDA / CPU 走同一份代码：
   - 权重梯度：把深度轴放进 2D 分组卷积的 groups，把卷积核的 3 个深度 tap 放进 batch：`image [kd·C_in, D'·N, H, W]`，`filters [D'·C_out, N, H', W']`，`groups = D'`，再对 D' 求和。线程数 ×D'，每线程循环 ÷D'（16→16@48³：82 944 个线程 × 2304 次，而不是 1728 × 442 368）。不物化 im2col，临时内存约 6 倍输入激活。
   - 输入梯度（stride 1）：输出梯度与"翻转并交换通道轴的卷积核"做一次前向直接卷积（NHWC 向量化核），不再走 `conv_transpose3d`。stride 2 的下采样层仍用 Burn 的（很小）。
   - 偏置梯度：按通道求和（与 Burn 相同）。
   - `TMV_CONV_GRAD=burn` 运行时切回 Burn 的梯度（对比用）。开 `train-fusion` / `train-tch` 时自动不用。
2. **`wedge.rs`**：`Net` / `Block` 里的 `conv.forward(x)` 换成 `conv_grad::conv3d(&conv, x)`。模型结构、参数名、保存格式都没变。
3. **`Cargo.toml`**：`burn` 的 `extension` 特性对所有平台打开（原来只有 macOS）；新增只给基准用的 `train-autotune = ["pro", "burn/autotune"]`。
4. **`src-tauri/examples/conv_bench.rs`**、**`scripts/conv_bench_torch.py`**：逐层和整网的计时表，Rust 和 PyTorch 同一张表。

正确性（云端 CPU 已验证）：`conv_grad::tests::gradients_match_burns` 对 7 种形状（3³ same、2³ stride 2、1³、无 padding、stride 除不尽、batch 1）比较输出、输入梯度、权重梯度、偏置梯度，新旧相对误差 ≤ 2e-4；`cargo test --no-default-features --features pro --lib wedge` 全过。

## 3. 预期（未实测）

- 权重梯度：48³ 的层从"几十毫秒一层"降到和前向同量级；这是 0.44 秒里最大的一块。
- 输入梯度：约等于一次前向。
- 整步 ≈ 3 × 前向 + 逐元素/Adam 开销。**估计 cube 48 从 0.44 秒/步降到 0.08–0.15 秒/步（3–6 倍），cube 64 / 96 的倍数更大**（原来的超线性部分没了）。
- **到 10 倍（0.044 秒/步）大概还不够**：f32 直接卷积核本身离 cuDNN 还有几倍。要再往下需要 §5 的后续步骤，先看 `conv_bench` 的"fwd"列和 torch 差多少再定。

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

# A. 逐层 + 整网（约 2–5 分钟；"burn" 行在 48³ 上很慢是预期的）
$B/conv_bench                         | tee ~/conv_bench_48.txt
TMV_BENCH_CUBE=64 $B/conv_bench       | tee ~/conv_bench_64.txt
TMV_BENCH_CUBE=96 TMV_BENCH_BASE=32 TMV_BENCH_LEVELS=4 TMV_BENCH_BATCH=2 TMV_BENCH_REPS=3 $B/conv_bench | tee ~/conv_bench_96.txt

# B. 真实训练步：与 §0 基线同一条命令，新旧各一次
TMV_SPEED_ONLY=network $B/wedge_speed                          # 新
TMV_CONV_GRAD=burn TMV_SPEED_ONLY=network $B/wedge_speed       # 旧（应复现 0.44）
$B/wedge_speed                                                 # host / card / network 三个数
TMV_SPEED_EQUI=2 $B/wedge_speed
TMV_SPEED_CUBE=64 $B/wedge_speed
TMV_SPEED_CUBE=96 TMV_SPEED_BASE=32 TMV_SPEED_LEVELS=4 TMV_SPEED_STEPS=40 $B/wedge_speed

# C. PyTorch 对照（torch 2.7 cu128）
python3 ../scripts/conv_bench_torch.py                         | tee ~/torch_48.txt
python3 ../scripts/conv_bench_torch.py --amp --channels-last   | tee ~/torch_48_amp.txt
TMV_BENCH_CUBE=96 TMV_BENCH_BASE=32 TMV_BENCH_LEVELS=4 TMV_BENCH_BATCH=2 TMV_BENCH_REPS=3 python3 ../scripts/conv_bench_torch.py | tee ~/torch_96.txt

# D. 上游 autotune 能做到多少（另一个 target 目录，再编译一次；首次运行要调优，慢）
cargo build --release --no-default-features --features train-autotune --example conv_bench --target-dir target-autotune
target-autotune/release/examples/conv_bench | tee ~/conv_bench_48_autotune.txt     # 跑两遍，报第二遍
# 可选：fusion
cargo build --release --no-default-features --features train-fusion --example conv_bench --target-dir target-fusion
target-fusion/release/examples/conv_bench | tee ~/conv_bench_48_fusion.txt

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

Metal 上要特别看：(1) 有没有核编译或执行报错（分组 2D 卷积的核是 48×48，以前没在 Metal 上跑过这种形状）；(2) "gemm f/w/x" 三列有数（Metal 有 f32 矩阵指令），和 "fwd"、"ours" 比谁快。

### 4.3 要报的数

1. 每台机器、每个后端：`conv_bench` 的完整输出（逐层表 + 整网三个数，burn / ours 两行）。
2. `wedge_speed` 的 network 数：新、旧（`TMV_CONV_GRAD=burn`），cube 48 / 64 / 96；以及 host / card / equivariant。
3. PyTorch 同一张表（f32；`--amp --channels-last`）。
4. autotune 构建的 `conv_bench`（第二遍）、可选 fusion。
5. 任何 panic / 核编译错误的原文、显存峰值（`nvidia-smi` 看一眼 96³ 那次）。
6. 结论三个比值：ours / burn（整步）、ours / torch（整步）、fwd(ours) / fwd(torch)（逐层）。

## 5. 如果还不到 10 倍，按 `conv_bench` 的结果选下一步

| 观察 | 下一步 |
|---|---|
| "fwd" 列本身比 torch 慢 5 倍以上 | 直接卷积核是上限。CUDA：半精度（f16/bf16）激活 + f32 主权重，走 tensor core 的 implicit GEMM（`gemm` 列在 f32/CUDA 上是 "-"，要先做 f16 才有数；Metal 的 f16 支持要另查）。损失（DFT 矩阵乘）必须留在 f32 |
| autotune 构建的 "burn" 行比 "ours" 快 | 看它选了什么（`wgrad_im2col` 还是 GEMM），把那个核固定调用（`burn_cubecl::kernel::conv` 的公开函数），仍然不全局开 autotune |
| Metal 上 "gemm f" 明显快于 "fwd" | 前向和输入梯度在 Metal 上改走 `ConvStrategy::ImplicitGemm`（`membrane/dynunet.rs` 的 `metal_conv32` 已经这样做了一个形状） |
| 整网的 fwd+back 远大于逐层之和 | 逐元素算子和 Adam 的小核：`leaky_relu` 合并成一个核、`double()` + 3³ 卷积改成低分辨率的相位分解卷积（少约 22% FLOPs）、或对训练图开 fusion |
| "ours" 的 wgrad 在第一层（1→16）仍然慢 | 该层只有 5184 个线程；把 H 也并进 groups，或给它单独写一个核 |
