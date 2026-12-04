# D1 实测手册：投影目标 vs 断层图目标，以及训练吞吐新旧对比

2026-12-03。给 leehowpc（WSL，RTX 5080 16 GB）上的测试会话。设计依据：同目录 `wedge-new-design.md` §6.6（D1）、§6.7，`wedge-plan.md` §6。
代码在仓库 `Leehow/TifMrcView` 分支 `claude/project-thread-uio9iy`（不要合并、不要开 PR、不要动 main）。

**本文所有命令都没有在 GPU 上跑过**：云端只有 CPU，只验证了能编译、单元测试通过、小尺寸能跑通。遇到 GPU 上才出现的报错，原样记下来报给协调方，不要自己改算法。

---

## 0. 先看一眼代码里有什么

| 东西 | 位置 | 作用 |
|---|---|---|
| 训练步全部留在显卡上 | `src-tauri/src/wedge.rs`：`Bank`、`turn_dev`、`train_halves_on`、`settle` | 子块一次上传；旋转 = 轴置换 + 镜像；切楔、损失权重都在显卡上；损失每 5 步读一次。`TrainConfig::legacy_step`（只给计时用）走回旧路径 |
| 吞吐对比 | `src-tauri/examples/wedge_speed.rs` | 旧步、新步、纯网络三个数（秒/步），合成数据，不需要任何文件 |
| D1 三种损失 | `src-tauri/src/wedge_d1.rs` | `a` 断层图目标 + 在线回填；`b` 投影目标（真实倾转几何的投影矩阵）；`bf` 是 b 的 Fourier 截面形式 |
| D1 主程序 | `src-tauri/examples/wedge_d1.rs` | 环境变量驱动，输出体、XZ 切片 PNG、`d1.jsonl`、最后的汇总表 |
| 查"变圆"的 phantom | `src-tauri/src/wedge_d1.rs`：`phantom_shapes`、`against_classes` | 球/球壳之外，放了不该变圆的薄片、同向长椭球、不规则团块；按类别打分（4.2、5 节） |
| 留出倾转打分 | `src-tauri/src/tomo/quality.rs`：`score_views`、`score_halves`、`TiltScore::better` | 任意体对留出倾转的 FRC；偶/奇交叉比较；成对差和标准误 |
| 对齐后的偶/奇叠层 | `src-tauri/examples/wedge_prepare.rs` | 现在同时写 `aligned_even.mrc`、`aligned_odd.mrc` |

D1 的三种模式**只差损失**：同一个种子下，子块、旋转、回填噪声的取法完全相同。

- **a**：目标是另一半旋转后的（回填过的）子块；Fourier 域分区损失，"两边都测到"权重 1、"只有目标测到（楔）"权重 ω，各按区域大小归一。就是现在产品的 halves 损失加上它缺的在线回填。
- **b**：网络输出转回采集坐标系，沿**每一个实测倾转角**投影（`recon::forward` 的同一套射线，做成矩阵乘），另一半的子块同样投影，在投影域比较；每张倾转按噪声（两半之差在该倾转下的投影功率）加权 1/σ²。没有掩膜，没有 ω。
- **bf**：同一个比较写在子块的 Fourier 域（中心截面定理），权重 = 各倾转截面经过该频点的密度 × 同样的 1/σ²。比 b 便宜；b 在 GPU 上出问题时的后备。

**12 月 3 日的更正（提交 5ac486c 之后）：b / bf 的投影残差现在按斜坡滤波加权（`TMV_D1_RAMP`，默认 1）。** 5ac486c 在 5080 上的 phantom 结果里 b 几乎不填楔（`missing_power` 0.027，a 为 0.597），也几乎没去噪（`overall_corr` 0.454，input 0.355，a 0.877）。原因不在楔：损失梯度落在楔内的比例 a、b 相同（见下表的 `wedge_share`）。原因是**未滤波的投影平方和对体的每个 Fourier 分量的权重 ≈ 经过它的倾转截面数 ∝ 1/|k|**，低频分量的权重是高频的数倍，再乘上样本本身低频为主的功率，网络只学了最低频。给每张投影的残差乘上 √|频率|（平方后就是 FBP 的斜坡）之后各实测分量权重相等。云端 CPU 小配置（phantom 64³、cube 32、base 8、2 层、300 步、lr 1e-3、种子 1；只说明方向，不是结论）：

| | overall_corr | missing_corr | missing_power | unrelated_power | held_frc | used_frc | wedge_share（训练全程平均） |
|---|---|---|---|---|---|---|---|
| input | 0.355 | 0.236 | 0.010 | 0.009 | 0.550 | 0.815 | |
| a | 0.685 | 0.474 | 0.057 | 0.044 | 0.607 | 0.843 | 0.80 |
| b，无斜坡（= 5ac486c 的 b） | 0.413 | 0.443 | 0.022 | 0.018 | 0.603 | 0.829 | 0.81 |
| b，斜坡 | 0.644 | 0.404 | 0.052 | 0.044 | 0.593 | 0.843 | 0.58 |
| bf，斜坡 | 0.675 | 0.407 | 0.056 | 0.047 | 0.588 | 0.842 | 0.53 |

**5ac486c 的 b 结果作废，phantom 要用新提交重跑（a 不受影响，但同一次运行里一起跑，保证配对）。** 另外要明白一点：在目前的设置下（只有直角旋转、目标是另一半的半断层图），a 和 b 监督的是同一批 Fourier 分量、最优解相同，**b 只是 a 换了一组对角权重**（b：各分量相等、楔内外不分；a：楔内分量整体加权 ω）。所以修正后预期 b ≈ a，而不是 b 明显胜过 a；b 真正可能的优势要等用原始倾转图像（逐倾转 CTF/噪声）和任意角度旋转才会出现。

新增的 `wedge_share`（`TMV_D1_PROBE`，默认每 100 步量一次，几乎不花时间）= ∂损失/∂网络输出 的能量里，落在网络输入缺失的分量（楔）上的比例；`d1.jsonl` 的 `wedgeShare` 是全程曲线。

**已知的局限（写结论时要带上）：**
1. b / bf 的"实测数据"是**另一半的半断层图子块的投影**，不是原始倾转图像本身。半断层图对自己的投影复现得越好（WBP 接近，SART 差一些），它越接近"以实测投影为目标"。逐倾转的噪声谱和 CTF 没有进损失（在 21.6 Å 体素下本来也几乎不起作用，见设计文档 §0 第 4 条）。
2. 只用 20 个直角旋转，没有任意角度旋转；没有支撑约束、没有残差门控。这些按设计文档要等 D1 通过后才做。
3. 回填的噪声是一组固定的白噪声子块随机旋转后乘上幅度（不依赖各后端的随机数核），幅度 = sqrt(max(0, [Var(x_a−x_b) − Var(f(x_a)−f(x_b))]/2))，每对子块单独算。没有乘 CTF。
4. b / bf 的逐倾转权重是从**半断层图之差的投影**估出来的，不是从原始倾转图像估的。云端小尺寸 phantom（各倾转噪声本来相等）上估出的权重有约 2 倍的起伏（最高倾角一端偏大），说明这个估计本身带着重构的痕迹。每次运行的权重写在 `d1.jsonl` 的 `viewWeights` 里，报告时贴一组出来。
5. 输出是网络原始输出的两半平均：**没有** `restore_low`，**没有** Wiener 反卷积。两种模式一样，所以可比；但和产品输出不是一回事。

---

## 1. 环境

```bash
# 1) GPU 是否空闲（leehowpc 的 5080 多个线程共用）
nvidia-smi
# 膜分割训练在跑的话：touch /opt/cryoet/membrane-run1/membrane.stop （用完告诉那个线程）

# 2) CUDA：两个变量都要设（缺 libdevice 会静默退回 CPU）
export CUDA_HOME=/home/box/cryoet/tools/cuda-wsl/usr/local/cuda-12.8
export CUDA_PATH=$CUDA_HOME
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
ls $CUDA_HOME/nvvm/libdevice/libdevice.10.bc      # 必须存在

# 3) Rust（没有就装；仓库没有固定工具链，stable 即可，云端用的是 1.97）
command -v cargo || { curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y; . "$HOME/.cargo/env"; }
sudo apt-get install -y build-essential pkg-config jq   # 缺的话

# 4) 代码（路径自选，下面用 ~/tmv-d1）
git clone https://github.com/Leehow/TifMrcView.git ~/tmv-d1 2>/dev/null || true
cd ~/tmv-d1 && git fetch origin claude/project-thread-uio9iy && git checkout claude/project-thread-uio9iy && git pull
git log --oneline -5       # 记下提交号，写进报告

# 5) 编译（--no-default-features：不要桌面端的 GTK/WebKit 依赖）
cd ~/tmv-d1/src-tauri
cargo build --release --no-default-features --features pro \
  --example wedge_d1 --example wedge_speed --example wedge_prepare --example wedge_holdout
```

- 如果编译卡在 `tracel-llvm-bundler` 下载：手工把
  `https://github.com/tracel-ai/tracel-llvm/releases/download/v23.1.0-4/linux-x64.checksums.json` 存成 `~/.cache/tracel/tracel-llvm-23.1.0-4-linux-x64.checksums.json`，
  `…/linux-x64.tar.xz` 存成 `~/.cache/tracel/tracel-llvm-23.1.0-4-linux-x64.tar.xz`，再加 `TRACEL_LLVM_BUNDLER_SKIP_CHECKSUM_DOWNLOAD=1` 重新编译。
- 首次编译 burn/cubecl 要 20–40 分钟，不是卡死。
- 每个程序开头会打印 `device CUDA`。**打印 `device CPU` 就停下**，先查 CUDA 变量（`TMV_GPU=cuda` 可以强制只试 CUDA）。WSL 里不走 Vulkan，这是预期的。

可选：单元测试（CPU，约 1 分钟，另需一次 debug 编译）
```bash
cargo test --no-default-features --features pro --lib wedge
```

---

## 2. 吞吐：旧步 vs 新步

```bash
cd ~/tmv-d1/src-tauri
B=target/release/examples
# 产品现在的配置：cube 48、base 16、3 层、batch 4
$B/wedge_speed | tee ~/d1-out/speed-48.txt
# ICECREAM 式的那一段（产品最后 1/3 的步）
TMV_SPEED_EQUI=2 $B/wedge_speed | tee ~/d1-out/speed-48-equi.txt
# 更大的配置（基线一线的目标）
TMV_SPEED_CUBE=64 $B/wedge_speed | tee ~/d1-out/speed-64.txt
TMV_SPEED_CUBE=96 TMV_SPEED_BASE=32 TMV_SPEED_LEVELS=4 TMV_SPEED_STEPS=60 TMV_SPEED_COUNT=60 $B/wedge_speed | tee ~/d1-out/speed-96.txt
```
（先 `mkdir -p ~/d1-out`。）每次打印三行：

```
host steps: … s/step        ← 旧路径（主机上旋转、每步上传、回读一次、每步读损失）
card steps: … s/step  (N× …) ← 新路径
network alone: … s/step     ← 只有网络前向+反向+优化器：任何数据通路都低不过它
```

要报告的：三个数、倍数 N、以及 `card steps ÷ network alone`（越接近 1，说明剩下的时间都在卷积里，再快要靠混合精度/网络改写，而不是数据通路）。
参照：今天实测旧代码 cube 48 × 3000 步要 36–42 分钟，即 0.72–0.84 秒/步。`host steps` 应当落在这附近；差很多的话说明 `legacy_step` 没有如实复现旧路径，报告里写明。

**预期（没有实测依据，只是从代码读出来的）**：新路径去掉了每步一次阻塞回读 + 再上传、三次约 1.8 MB 的上传、主机上的 8 次子块旋转和每步一次的损失同步。若旧步的时间主要是这些停顿，能到 4× 以上；若主要是 3D 卷积本身（10 月的记录里 32³/48³/64³ 是 0.11/0.37/1.24 秒/步，接近按体素数增长，说明卷积占比不小），就只有 1.3–2×。**达不到 4× 时不要判为失败**，把三个数报上来，由它们决定下一步做数据通路还是做网络（半精度、`double()` 上采样改写、fusion）。

另一个后端（可选，有时间再做）：Windows 侧 Vulkan 训练比 CUDA 快 30–40%（11 月的 gpu_bench 记录），可以在 Windows 上同样编译后跑一次 `wedge_speed` 对照。

---

## 3. 找数据

`tmv tomo` 的输出在 `/home/box/denoise-compare/` 下，每个倾转序列有一个 `<stem>.tomo.json`（在项目的 `2_tomograms/` 里）：

```bash
find /home/box/denoise-compare -name '*.tomo.json'
J=<上面找到的 TS_01 的 json>
jq '{stack, even, odd, pixelA: .optics.pixelA,
     tomograms: [.tomograms[] | {path, kind, bin, thickness, method, phaseFlipped, halves}]}' "$J"
```

- `kind == "even"` / `"odd"` 的两个 `path` 就是偶/奇半断层图（文件名形如 `<stem>_<方法>_b<bin>[_flip]_even.mrc`）；`kind == "full"` 那一条的 `halves` 也指向它们。
  有多组时取体素 21.6 Å 的那一组（`pixelA × bin ≈ 21.6`），记下它的 `bin` 和 `thickness`。
- 倾转角（对齐后实际用到的、精修过的）和对齐后的偶/奇投影叠层用 `wedge_prepare` 导出（只读已有对齐，不改数据集；**输出目录必须不存在**）：

```bash
STACK=$(jq -r .stack "$J"); BIN=<上面记下的 bin>
$B/wedge_prepare "$STACK" $BIN ~/d1-out/ts01-prep
ls ~/d1-out/ts01-prep     # aligned.mrc aligned_even.mrc aligned_odd.mrc tilts.tlt source-dataset.json
wc -l ~/d1-out/ts01-prep/tilts.tlt
```
  没有 `aligned_even.mrc` 说明数据集里没有偶/奇半叠层（`jq .even` 为 null），那就做不了 4.3，只做 4.4。
- 核对：`tilts.tlt` 的行数 = `aligned*.mrc` 的层数；半断层图的尺寸 = `aligned.mrc` 的宽 × 高 × `thickness`。

---

## 4. D1 矩阵

公共设置（**a 和 b 必须完全一样**，这就是"相同预算"）：

```bash
export TMV_D1_STEPS=3000 TMV_D1_CUBE=48 TMV_D1_BASE=16 TMV_D1_LEVELS=3 TMV_D1_BATCH=4 TMV_D1_COUNT=120
export TMV_D1_SEEDS=1,2,3 TMV_D1_MODE=a,b
```
预算按步数相等。b 每步多一次投影（矩阵乘），可能慢一些：`step_s` 会分别记下来，报告里把"每步时间"和"总时间"都列出。
如果冒烟测试显示全矩阵超过 8 小时，把 `TMV_D1_STEPS` 两边一起降到 1500，并在报告里写明；不要只降一边。

### 4.1 冒烟（约 5 分钟，先确认 GPU 上三种模式都能跑）

```bash
TMV_D1_STEPS=200 TMV_D1_SEEDS=1 TMV_D1_MODE=a,b,bf TMV_D1_OUT=~/d1-out/smoke $B/wedge_d1 | tee ~/d1-out/smoke.txt
```
看三件事：`device CUDA`；三种模式的 loss 都是有限值并在下降；`step_s`。
b 报错而 bf 正常时：后面的矩阵用 `TMV_D1_MODE=a,bf`，并把 b 的报错原文报上来（b 用到的只有矩阵乘、轴置换、镜像和 cat 的反传，按理各后端都有）。

### 4.2 phantom（先做；有真值）

64³、41 张倾转（−60…+60，步长 3°）、每半各加 1.0× 投影标准差的白噪声；默认留出 +42°…+60°（7 张），只用 −60°…+39° 重构和训练。

```bash
TMV_D1_DATA=phantom TMV_D1_OUT=~/d1-out/phantom $B/wedge_d1 | tee ~/d1-out/phantom.txt
```
可选的两个对照（各 1 个种子，说明回填和 ω 的作用，不参与判定）：
```bash
TMV_D1_SEEDS=1 TMV_D1_MODE=a TMV_D1_REFILL=0 TMV_D1_OUT=~/d1-out/phantom-norefill $B/wedge_d1 | tee ~/d1-out/phantom-norefill.txt   # = 现在产品的 halves 损失
TMV_D1_SEEDS=1 TMV_D1_MODE=a TMV_D1_OMEGA=20 TMV_D1_OUT=~/d1-out/phantom-w20 $B/wedge_d1 | tee ~/d1-out/phantom-w20.txt
TMV_D1_SEEDS=1 TMV_D1_MODE=b TMV_D1_RAMP=0 TMV_D1_OUT=~/d1-out/phantom-noramp $B/wedge_d1 | tee ~/d1-out/phantom-noramp.txt   # 无斜坡的 b（= 5ac486c 的 b），只为对照
```

**第二个 phantom：`phantom_shapes`（查"把不圆的东西变圆"，必做）。** 环闭合度高也可能是网络凭先验造出了本来没有的圆。这个样本同样是 64³、同样的倾转、噪声和留出，里面有四类物体，互不相邻：
- `round`：3 个空心球壳 + 3 个实心球。各向同性，网络从它们学到"圆"是正当的；
- `sheets`：3 张躺在 XY 平面里的薄片（法线沿电子束，厚约 3 个体素）。它们的厚度信息几乎全在缺失楔里，是最坏情况；
- `rods`：4 根取向完全相同的长椭球（长轴在 XZ 平面内、偏离电子束 30°，长约 12、粗约 3 个体素）。方向接近重构拖尾的方向，学会"消拖尾"的网络最容易把它们削短；
- `blobs`：3 个各不相同的不规则团块（每个由 5 个大小不一的小团连成一串）。

```bash
TMV_D1_DATA=phantom_shapes TMV_D1_OUT=~/d1-out/shapes $B/wedge_d1 | tee ~/d1-out/shapes.txt
```
训练设置与上面的 phantom 完全相同（同样的环境变量；`TMV_D1_PHANTOM_N`、`TMV_D1_NOISE`、`TMV_D1_PHANTOM_SEED` 也通用），不要为它单独调参。程序最后多打印一张"per class"表：每类一组 `missing_corr`、`unrelated_power`、`roundness`、`fidelity`，input 和各模式并排，高于 input 两倍标准误的 `unrelated_power` / `roundness` 标 `(above input)`。XZ 切片（`phantom_shapes_*.xz.png`）和 `phantom_shapes_truth.xz.png` 并排看一眼：薄片是否变厚成透镜、长椭球是否变短变胖。

### 4.3 TS_01，留出 +42°…+62°（真实数据上的楔内真值，与 D0 同一设置）

用 3 节导出的对齐叠层；程序自己用保留的倾转做两半的 WBP，训练，再把结果投到留出的角度上和实测图比（偶半的结果对奇半的实测图，反之亦然）。

```bash
P=~/d1-out/ts01-prep
TMV_D1_DATA=stacks TMV_D1_EVEN_STACK=$P/aligned_even.mrc TMV_D1_ODD_STACK=$P/aligned_odd.mrc TMV_D1_TLT=$P/tilts.tlt \
TMV_D1_THICKNESS=<json 里的 thickness> TMV_D1_HOLD=42,62 TMV_D1_OUT=~/d1-out/ts01-hold $B/wedge_d1 | tee ~/d1-out/ts01-hold.txt
```
（与 D0 相同：留出 42°…62° 的 7 张；厚度不能小于 `TMV_D1_CUBE`。这一组的输出 `stacks_*.mrc` 也要量环闭合度。）

### 4.4 TS_01，全部倾转（看环闭合度）

直接用 `tmv tomo` 的两个半断层图：

```bash
TMV_D1_DATA=tomograms TMV_D1_EVEN=<…_even.mrc> TMV_D1_ODD=<…_odd.mrc> TMV_D1_TLT=$P/tilts.tlt \
TMV_D1_OUT=~/d1-out/ts01-full $B/wedge_d1 | tee ~/d1-out/ts01-full.txt
```
这一组没有留出倾转，所以没有 `held_*`、`used_*` 列。环闭合度（XZ 上 VLP 环的“极区 ÷ 赤道”）用 **D0 量出 WBP 0.67 / 我们 0.55 / IsoNet2 0.79 的同一个脚本和同一批 VLP 中心**（leehowpc 上的测量代码，Mac 上的副本是 `scripts/wedge_holdout_measure_copy.rs`；不在仓库里），在 `~/d1-out/ts01-full/tomograms_{input,a_s1,…,b_s3}.mrc` 上量。不要另写一个定义不同的。注意全倾转（约 ±60°）下的闭合度与 D0（−58°…+39°）的数不能直接比，和标杆比用 4.3 的输出。

### 4.5 输出里有什么

`TMV_D1_OUT` 目录：
- `<data>_input.mrc/.xz.png`（两半平均，即没有网络的结果）、`<data>_truth.*`（phantom）、`<data>_<mode>_s<seed>.mrc/.xz.png`（填楔后的体和中间 Y 的 XZ 切片）；
- `d1.jsonl`：每次运行一行（配置、全部指标、损失曲线、各倾转的权重）。**追加写**，重跑前换目录或删旧文件。

每行指标：
| 名字 | 含义 |
|---|---|
| `wedge_power_<lo>-<hi>` | 楔内平均功率 ÷ 实测区平均功率，按 \|k\| 分带（周期/体素）。原始约 0，各向同性为 1。**单看它会被楔里的噪声骗** |
| `overall_corr` / `missing_corr` | phantom：与真值的相关，整体 / 只看楔内 |
| `missing_power` | phantom：楔内功率 ÷ 真值的楔内功率（结果先按实测区缩放到真值） |
| `unrelated_power` | phantom：`missing_power × (1 − missing_corr²)`，楔内与真值无关的功率（噪声和条纹） |
| `held_frc` / `held_frc_se` | **主指标。** 留出倾转的投影 FRC，0.05–0.25 周期/像素一个宽带，逐视图算、再对视图取均值 ± 标准误；偶半的结果对奇半的实测图、奇半的结果对偶半的实测图（两者的和）。与 D0 的量是同一个定义（`quality::HELD_WIDE`） |
| `held_gain` / `held_gain_se` | 同一宽带上，相对输入（两半 WBP）的逐视图成对差的均值和标准误 |
| `held_frc_<lo>-<hi>` | 同样的 FRC 分四个窄带（所有留出视图合并）：0.02–0.05、0.05–0.1、0.1–0.2、0.2–0.35 周期/像素。21.6 Å 体素下约为 1080–430 Å、430–216 Å、216–108 Å、108–62 Å |
| `used_frc` / `used_frc_se` | 实测视图 FRC：同一个宽带、同样偶/奇交叉，但对的是**参加了重构**的视图（均匀取 9 张）。看网络丢了多少已测信号（D0：WBP 0.946，两个网络都掉到约 0.85） |
| 打印的 `left-out views (tilt, FRC)` / jsonl 的 `heldPerView` | 每张留出视图的倾角和宽带 FRC |
| `wedge_share` | 损失对网络输出的梯度能量中落在输入缺失分量（楔）上的比例，`TMV_D1_PROBE` 步一次、全程平均（曲线在 jsonl 的 `wedgeShare`）。教网络"填"的那部分梯度；其余是教它去噪 |
| `train_s` / `step_s` / `loss` | 训练总时间、热身后每步秒数、末尾损失（各模式单位不同，不能跨模式比） |
| `<class>_missing_corr` / `<class>_unrelated_power` | phantom_shapes：同上两个量，但只在该类物体周围的体素上算（class = `round`、`sheets`、`rods`、`blobs`；各类的范围互不重叠） |
| `<class>_roundness` | phantom_shapes，**"变圆"指标**（`round` 类没有）。把该类物体全部换成同体积的球，得到"球版"真值；在该类物体周围，把结果的楔内部分用最小二乘拟合成 α × 真值的楔内部分 + β × 球版的楔内部分，`roundness` = β。0 = 楔里没有球的成分（真值是 0，空楔也是 0）；1 = 楔里填的就是球。只变圆一半时约 0.4–0.6 |
| `<class>_fidelity` | 同一个拟合的 α：真值自己的楔内成分恢复了多少（真值 1，空楔 0） |

程序最后打印"over N seeds"汇总：每个模式各指标的均值 ± 标准误，以及 `b − a`（按种子配对）的差 ± 标准误，超过两倍标准误的带 `*`。phantom_shapes 另有"per class"表（见 4.2）。

`roundness` 和 `fidelity` 的读法：结果先按实测区缩放到真值再拟合，所以"全换成球"的体读数是 0.85–0.97 而不是正好 1；楔内部分的滤波不是局部的，邻近物体会漏进来一点（千分之几的 `unrelated_power`）。无噪声 32³ 上的参考值：WBP 的 `roundness` 在 ±0.1 以内，真值为 0，全球版 ≥ 0.85。默认设置（64³、噪声 1.0、留出 42–60°）下 input 的云端实测：`roundness` sheets 0.008、rods 0.001、blobs −0.001；`missing_corr` round 0.49、sheets 0.13、rods 0.27、blobs 0.39（留出后的 WBP 楔里并非全空，所以不是 0）。

---

## 5. 判定（设计文档 §6.6、§6.7，加上 D0 的实测标杆）

### 5.0 D0 的结果就是标杆

TS_01，用 −58°…+39° 重构，留出 42°…62° 共 7 张，投影 FRC 0.05–0.25 周期/像素，逐视图均值 ± 标准误：

| 方法 | 留出倾转 FRC | XZ 上 VLP 环闭合度 | 实测视图 FRC |
|---|---|---|---|
| WBP | 0.362 ± 0.038 | 0.67 | 0.946 |
| WBP + 高斯 | ≤ 0.363 | | |
| IsoNet2 只去噪 | 0.409 ± 0.056 | | |
| 我们现在的产品路径（halves → equivariant，3000 步，cube 48，无 `restore_low`） | 0.709 ± 0.033 | 0.55 | 约 0.85 |
| **IsoNet2 n2n（600 子块 × 30 epoch）** | **0.799 ± 0.025** | **0.79** | 约 0.85 |

读法：增益来自填楔而不是去噪（只去噪的 IsoNet2 只有 0.409）；IsoNet2 在 7 张视图上全部胜过我们，角度越高差距越大（61°：0.674 对 0.557）；**FRC 对环闭合度不敏感**（我们的 FRC 0.709 不低，闭合度 0.55 却比 WBP 的 0.67 还差），所以两个量必须一起看。

**目标线：新方法在相同或更小的预算下，留出倾转 FRC ≥ 0.799 且环闭合度 ≥ 0.79；实测视图 FRC 不低于 0.85（越接近 WBP 的 0.946 越好）。** 4.3 的设置要与 D0 一致才可比：`TMV_D1_HOLD=42,62`，保留的倾转是 −58°…+39°（若 `tilts.tlt` 里还有低于 −58° 的视图而 D0 没有用，照 D0 的做法处理并写明）。程序的 `held_frc` 用的是同一个频带和逐视图均值，但裁剪窗口、去均值等细节可能与 leehowpc 上的测量脚本（Mac 上的 `scripts/wedge_holdout_measure_copy.rs`）不完全相同：**先用 input 一行核对**，它应当落在 WBP 的 0.362 ± 0.038 附近；差得多就以那个脚本为准，把两边的数都报上来。环闭合度只用那个脚本量。

用汇总里 `b − a` 的那几行。

**否定（停掉投影目标这条线，资源全给基线一线）**——phantom 上同时满足：
1. `missing_corr` 的 `b − a` 没有超过 +2 倍标准误；**并且**
2. `unrelated_power` 的 `b − a` 没有显著下降（没有低于 −2 倍标准误）。

**通过（才继续做任意旋转的局部反投影、T_R、残差门控）**——同时满足：
1. phantom 上上面两项里**至少一项**显著改善（`missing_corr` 升或 `unrelated_power` 降，超过 2 倍标准误）；
2. TS_01 的环闭合度 b 不低于 a（4.3 和 4.4 的输出都量）；
3. TS_01（4.3）的 `held_frc` b 不低于 a（差值不低于 −2 倍标准误）。

**不许按类别造假（phantom_shapes，a 和 b 各自都要过；不过的那个模式不能进产品，哪怕它别的指标都赢）。** 看"per class"表，对 `sheets`、`rods`、`blobs` 三类逐类检查：
1. `roundness` 不显著高于 input（高出不超过 2 倍标准误，且绝对值 < 0.15）。高于此线 = 把这类东西往球的方向改了；
2. `unrelated_power` 相对 input 的增加，不大于 `round` 类上的增加（三类里任何一类的增量比 `round` 类的增量高出 2 倍标准误以上 = 这类物体上凭空多出了与真值无关的楔内功率）；
3. `missing_corr` 不低于 input，且 `fidelity` > 0（填进去的东西是朝真值方向的）。三类的 `missing_corr` 低于 `round` 类是正常的（薄片的信息几乎都在楔里，没有先验能凭空恢复）；**允许"没恢复"（`fidelity` 接近 0、`roundness` 接近 0），不允许"恢复成了别的东西"。**

`round` 类的 `missing_corr` 明显升高而其余三类满足上面三条，才算"学到了正当的先验而没有乱用"。任何一条不满足，照实写是哪一类、哪个量、差多少，并贴 XZ 切片。

**对 IsoNet2 的目标线（a 和 b 各自都要对一遍，这决定产品用哪个、还差多少）：** 4.3 上 `held_frc` ≥ 0.799、环闭合度 ≥ 0.79、`used_frc` ≥ 0.85。两个都达不到时照实写差多少，以及随步数的趋势（可各加一次 `TMV_D1_STEPS=9000 TMV_D1_SEEDS=1`，对应 IsoNet2 那次运行约 9000 步的量级），不要调别的。

**另外要报的（不单独决定去留，但决定论文和产品怎么说）：**
- 4.3 的 `held_gain` 是否超过 2 倍 `held_gain_se`（= 设计文档 §5.3 的"通过验证"），a、b 各自写；逐视图的 FRC（`heldPerView`）随倾角怎么变，和 D0 里 IsoNet2 的逐视图数对照。
- 采用方案 A（投影目标）的最终条件（§6.7）：phantom、TS_01、Nav24 三者中至少两者上，留出倾转 FRC 和楔内真值相关以 2 倍标准误胜过 a，且环闭合度和 CNR 不输。**Nav24 只跑一次，不回头调参**；本轮先不跑 Nav24，等 phantom + TS_01 的结论。
- `wedge_power` 高而 `missing_corr` / 环闭合度不高 = 往楔里放了噪声（10 月的 bench 就是这种情况），照实写。

**三个种子的标准误很粗**：差值在 1–2 倍标准误之间时写"未定"，建议加种子（`TMV_D1_SEEDS=4,5,6` 追加到同一目录后，汇总要用 `d1.jsonl` 重新算，程序只汇总当次运行的种子）。

**不要做的事**：不要为了让某一边赢去调 ω、学习率、步数；不要用 TS_01 的结果回头改 phantom 的设置；发现明显的 bug（NaN、输出全零、两个模式结果逐位相同）先报，不要在测试会话里改算法。

---

## 6. 报告格式

1. 提交号、`nvidia-smi` 的驱动/显存、后端（CUDA）。
2. 吞吐表：配置 × {host, card, network} 秒/步，倍数。
3. D1：每组（phantom、shapes、ts01-hold、ts01-full）贴程序最后的汇总原文（shapes 连同 per class 表）；判定按 5 节逐条写"满足/不满足/未定"。
4. 每组 a、b 各一张同一种子的 XZ 切片（和 input 并排）。
5. 任何报错原文、任何偏离本文命令的地方。

结果放到 `/mnt/project-files/denoise-compare/d1-results/`（jsonl、txt、PNG；MRC 太大就不放，写明在 leehowpc 上的路径）。

---

## 7. 产品路径实测（12 月 4 日加）

D1 之后产品路径改了（本分支最新提交，报告里写提交号）：

- `tomo::pipeline::wedge` 的两半训练从"halves 2/3 + ICECREAM 式 1/3"换成 D1 的模式 a：**每一步在线回填**（冻结的网络先填每个子块自己的楔，补噪声到数据的水平，旋转、再切楔，分区损失 + ω）。实现是 `wedge.rs` 的 `TrainConfig::refill`，数据集里记的 `method` 是 `halves-refill`。没有用户参数。
- **留出倾转验证**（每个断层图自带的可信度）：训练的前 30% 步（`wedge::CHECK_PART`）用**去掉两端最高倾转**（≥30 张视图时每端 2 张，否则每端 1 张）重构的两个半断层图训练，把这时的网络用到这两个半断层图上，沿留出的视图投影，和留出的视图本身算 FRC（偶结果对奇视图、奇结果对偶视图，`quality::score_halves`，0.05–0.25 周期/像素）；之后同一个网络接着用完整的半断层图训练到底。代价是两次额外的重构 + 两次整体推理，不需要第二次训练。量到的是"只训了 30%、楔还宽了几度"的网络，所以是结果的**下界**，不能直接和 D0 的 0.799 比（留出的角度、训练量都不同）；和 D0 可比的数用 7.3。
  结果记在数据集 JSON 里 wedge 断层图的 `trust` 字段，界面和 `tmv tomo` 的 `done` 里显示一行"留出倾转验证 FRC x.xx（SART y.yy）"。按位置的置信图**还没有做**（`trust.confidenceMap` 为 null）。沿 Y 做过倾斜展平的断层图（`zOffset` 为 null）目前**不做验证**，`trust.reason` 会写明。
- wedge 的输出不再做 Wiener 反卷积。`restore_low`（最低频取自数据）由验证决定：还原后在留出视图上不变差才用；`TMV_WEDGE_RESTORE_LOW=0|1` 强制关/开。
- 没有 GPU 时 wedge 步不训练，直接说明需要 GPU（或 SSH）。`TMV_WEDGE_ALLOW_CPU=1` 只给没有显卡时试跑用。
- 预算（`pipeline::halves_config`，按显存）：≥20 GB：cube 64、4200 步、batch 6；11–20 GB（5080）：cube 64、4200 步、batch 4；更小：cube 48、6000 步；Mac：cube 48、3000 步。5080 的估算：网络 cube 48 约 0.15 s/步，回填多一次无梯度前向约 0.2 s，cube 64 约 0.47 s/步，4200 步约 33 分钟，加上两次重构、验证、两遍整体推理，目标 ≤ 45 分钟。**这些全是估算，没有在 GPU 上跑过**，7.2 要量的第一件事就是它。

### 7.1 编译

```bash
cd ~/tmv-d1 && git pull && git log --oneline -3
cd src-tauri
# tmv 命令行（feature cli = pro，但和上面的 --features pro 不是同一组，库会重新编译一遍，约 10–20 分钟）
cargo build --release --no-default-features --features cli --bin tmv
cargo build --release --no-default-features --features pro --example wedge_holdout --example wedge_prepare
T=~/tmv-d1/src-tauri/target/release/tmv; B=~/tmv-d1/src-tauri/target/release/examples
$T info        # 必须显示 CUDA 和 5080；显示 CPU 就停
mkdir -p ~/d1-out/product
```

### 7.2 完整的 `tmv tomo`（TS_01 和 Nav24 各一次）

在项目的**副本**上跑，不要动 `/home/box/denoise-compare/` 里已有的结果（D0 的对照都在那里）：

```bash
for NAME in ts01 nav24; do
  J=<这个序列的 .tomo.json，见第 3 节>
  PROJ=$(dirname "$(dirname "$J")")           # 项目目录（2_tomograms 的上一级）
  du -sh "$PROJ"; df -h ~                      # 空间不够就只复制 1_motion（叠层和奇偶半叠层）和 2_tomograms 里的 .tomo.json
  cp -r "$PROJ" ~/d1-out/product/$NAME
  STACK=$(jq -r .stack "$J" | sed "s#^$PROJ#$HOME/d1-out/product/$NAME#")
  nvidia-smi --query-gpu=memory.used --format=csv -l 5 > ~/d1-out/product/$NAME-mem.csv & MON=$!
  ( time $T tomo "$STACK" ) 2>&1 | tee ~/d1-out/product/$NAME-run.txt
  kill $MON
  D=$(find ~/d1-out/product/$NAME -name '*.tomo.json')
  jq '.tomograms[] | select(.kind=="wedge") | {path, method, bin, thickness, trust}' "$D" | tee ~/d1-out/product/$NAME-trust.json
done
```

（项目搬过位置时数据集会自己改写路径。副本里已有对齐，`tmv tomo` 会沿用，重构、wedge 重新做。输出里 `note` 说"skipped / needs a GPU"就是没跑成，停下查。）

每个序列报：

1. 总时间；wedge 步的时间（进度行里"缺失楔补偿：验证用的…半"开始到"应用"结束）；其中训练的秒/步；显存峰值（`*-mem.csv` 的最大值）。**超过 45 分钟要写明超在哪一段**（两次验证重构 / 训练 / 推理）。
2. `trust` 原文：`line`、`frc ± frcSe`、`baseFrc`、`gain ± gainSe`、`passed`、`heldTilts`、`perView`、`usedFrc` / `usedBaseFrc`、`lowFrc` / `lowFrcRestored` / `restoredLow`、`steps`。`checked` 为 false 时报 `reason`。
3. 输出的 `*_wedge.mrc` 中间的 XZ 切片（和同一位置的重构并排），以及用测量脚本（5.0 节那个）量的 VLP 环闭合度（TS_01）。
4. 和旧产品结果（`/home/box/denoise-compare/` 里原来的 `*_wedge*.mrc`，带反卷积）并排看一眼：对比度、有没有变糊、有没有 Z 向拉长。

`restore_low` 开/关（TS_01 上做；同一个种子，训练相同，只差最后一步）：

```bash
for R in 0 1; do
  ( time TMV_WEDGE_RESTORE_LOW=$R $T tomo "$STACK" ) 2>&1 | tee ~/d1-out/product/ts01-low$R.txt
  W=$(jq -r '[.tomograms[] | select(.kind=="wedge")] | last | .path' "$D")
  cp "$W" ~/d1-out/product/ts01_wedge_low$R.mrc      # 同名输出会被下一次覆盖，先存走
done
```

两个体各量一次环闭合度，并排看 XZ 和 XY 的大尺度明暗（`restore_low` 是为了保住冰厚/大尺度对比度的）。对 `trust.restoredLow`（程序自己的决定）是否和你量到的一致下个结论。

### 7.3 和 D0 可比的数（TS_01，留出 42°…62°）

`wedge_holdout` 加了产品配置（`HOLDOUT_PRODUCT=1`：用 `pipeline::halves_config` 按这张卡选的配置训练，位置参数 STEPS、CUBE 不起作用；两半是保留视图隔一张取一张，和 D0 表里"我们现在的产品路径 0.709"那一行的做法相同）：

```bash
P=~/d1-out/ts01-prep      # 第 3 节 wedge_prepare 的输出
for R in 0 1; do
  mkdir -p ~/d1-out/product/ts01-hold-low$R
  HOLDOUT_PRODUCT=1 TMV_WEDGE_RESTORE_LOW=$R $B/wedge_holdout $P/aligned.mrc $P/tilts.tlt 42 62 <thickness> 0 0 ~/d1-out/product/ts01-hold-low$R \
    | tee ~/d1-out/product/ts01-hold-low$R.txt
done
```

- 先核对 `WBP` 一行的宽带均值落在 0.362 ± 0.038 附近（保留的倾转要和 D0 一样是 −58°…+39°，见 5.0）。
- `product (refill)` 一行最后的 `(0.05, 0.25): 均值±标准误` 就是留出倾转 FRC；`product__refill_.mrc` 用测量脚本量环闭合度；实测视图 FRC 用同一个脚本（或 4.3 的 `used_frc`）。
- 偶/奇帧两半的版本就是 4.3 的模式 a（`TMV_D1_MODE=a`，把 `TMV_D1_CUBE=64 TMV_D1_STEPS=4200 TMV_D1_COUNT=240` 设成产品配置再跑一个种子），两个数都报。
- Nav24：同样先 `wedge_prepare`，留出范围取它倾转范围高端约 20° 的一段（写明取了哪几张），没有 IsoNet2 的对照，只和同一次运行的 WBP 行比。

填这张表：

| TS_01 留出 42°…62° | 留出倾转 FRC | 环闭合度 | 实测视图 FRC | 5080 上的时间 |
|---|---|---|---|---|
| WBP（D0） | 0.362 ± 0.038 | 0.67 | 0.946 | |
| 旧产品路径（D0） | 0.709 ± 0.033 | 0.55 | 约 0.85 | |
| IsoNet2 n2n（D0） | 0.799 ± 0.025 | 0.79 | 约 0.85 | |
| 新产品路径，`restore_low` 关 | | | | |
| 新产品路径，`restore_low` 开 | | | | |
| D1 模式 a，产品配置，偶/奇帧两半 | | | | |

### 7.4 判定

- 目标线不变：留出倾转 FRC ≥ 0.799 且环闭合度 ≥ 0.79，实测视图 FRC ≥ 0.85，整步 ≤ 45 分钟。差多少照实写；差在 1–2 倍标准误内写"未定"。
- `restore_low`：开的那一行留出倾转 FRC 不低于关的一行减一个标准误、环闭合度不变差，才算"不伤害"；否则建议默认关，并报程序自己的 `restoredLow` 判断对不对。
- 7.2 的 `trust.frc` 应当明显高于 `trust.baseFrc`（`passed` 为 true），并且**低于或接近** 7.3 的数（它是下界）。如果 `trust.frc` 反而高出很多，或者 `passed` 为 false 而 7.3 明显优于 WBP，说明验证方案本身有问题，原样报上来。
- 显存：11–20 GB 一档在 5080 上若超过 14 GB 或报显存不足，报峰值，不要自己改配置。
- 其他后端（Metal、Vulkan）这次不测；训练步只用了普通的张量运算（矩阵乘、轴置换、镜像、cat），和 4.1 冒烟里的模式 a 是同一套。

## 8. When leehowpc is back (2026-12-04, f9058fb)

Rebuild at f9058fb before resuming the queue. Two changes need a GPU run:

1. **Check on levelled tomograms.** The default TS_01 run (Y-levelled) used
   to say "断层沿 Y 做过倾斜展平…" and skip the check. Now it should report
   "留出倾转验证 FRC x.xx（SART y.yy）". Compare with the §7.3 held-out
   numbers (product 0.738, WBP 0.362); the default run keeps back fewer,
   less steep views, so expect a higher FRC than 0.738.
2. **Check by place** (`wedge::trust_map`, `<name>_wedge_trust.mrc`).
   Record its time (host FFTs, one box per cube side), the medians
   `mapCorr` and `mapCorrSeen` in the dataset's trust record, and look at
   the map beside an XZ slice: low boxes should sit on empty ice or on
   structures in one orientation (flat membranes), not on the VLPs. On
   `phantom_shapes`, the non-round objects should score lower than the
   round ones. If `mapCorrSeen` is far above `mapCorr`, the training
   memorises its cubes and the map must use unseen boxes only.
