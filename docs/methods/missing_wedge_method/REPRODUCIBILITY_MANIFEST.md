# Experimental Provenance, Hardware Conditions & Reproducibility Manifest

> 本清单按 *Nature Methods* / *Nature Communications* 的 **Methods + Reporting Summary + Supplementary Table S1** 标准整理，涵盖全部实验的硬件平台、软件精确版本/提交号、9 套数据集采集背景、超参/随机种子、防数据泄漏协议与评测口径。所有条目均来自实机 `nvidia-smi`/`lscpu`/`nvcc`、Git 提交记录及公开 EMPIAR/DataverseNL 元数据；院内未公开数据的少数电镜参数显式标注 `[待作者补充]`，绝不臆造。机器可读版同步保存在 [experiment_provenance.yaml](file:///Users/haoli/leehow/tifview/.claude/worktrees/agy-wedge-quality/docs/methods/missing_wedge_method/experiment_provenance.yaml)。

---

## 1. 计算硬件与软件环境（按节点逐一溯源，严守“组内同卡对比”）

| 节点编号 | 云平台 | 精确 GPU 型号 / 架构 / 显存 | CPU & 系统内存 | 驱动 / CUDA / 框架栈 | 对应实验（均保证同卡公平对比） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Node A (`colab_g4`)** | Google Colab Pro (G4) | **NVIDIA RTX PRO 6000 Blackwell Server Edition** (`sm_120`, `97,887 MiB ≈ 96 GB`)，单卡 `1× GPU` | `48 vCPUs`, `176 GiB RAM` | `CUDA 13.0 (V13.0.88)`, `PyTorch 2.14.1+cu130`, `Rust / Burn 0.22.1 / CubeCL 0.11.3` | **8 套主表权威对比**（`TifMrcView Pro v2 L3/L2` vs `IsoNet2 n2n` / `Denoise` / `DeepDeWedge` 全部同卡运行）；`SHREC 2021 SNR=1/2` 部分先导组 |
| **Node B (`colab_t4`)** | Google Colab Pro (T4) | **NVIDIA Tesla T4** (`sm_75`, `15,360 MiB ≈ 16 GB`)，单卡 `1× GPU` | `8× Intel Xeon @ 2.00 GHz` | `CUDA 13.0`, `Rust / Burn 0.22.1 / CubeCL 0.11.3` | **参数量缩放（`0.15M→5.4M`）与 Self-Wiener 消融**（同时实证 `TifMrcView Pro v2` 仅需 `6.1–13.0 GB` 显存可在 16 GB 消费/入门卡运行，而 `IsoNet2`/`DDW` 需 `39–48 GB` 直接 OOM） |
| **Node C (`colab_l4`)** | Google Colab Pro (L4) | **NVIDIA L4** (`sm_89`, `23,034 MiB ≈ 24 GB`, `72 W TDP`)，单卡 `1× GPU` | `12× Intel Xeon @ 2.20 GHz`, `52 GiB RAM`, `Ubuntu 24.04.4 LTS` (`Linux 6.6.159+`) | Driver `580.82.07`, `CUDA 13.0`, `cuDNN 9.2.8.1`, `Python 3.13.16`, `PyTorch 2.14.1+cu130`, `NumPy 2.4.6`, `SciPy 1.16.3`, `mrcfile 1.5.4`, `skimage 0.25.2`, `rustc 1.100.1` | **WUCON (2024) 全 3D 测试 + 同卡 L4 重测的 `TifMrcView Pro v2`**（同卡公平对比）；**`SHREC 2021` 6 组多体规模缩放与零样本泛化实验（`G0–G6`）** |
| **Node D (`colab_a100`)** | Google Colab Pro+ (A100) | **NVIDIA A100-SXM4-80GB** (`sm_80`, `81,920 MiB ≈ 80 GB`, `400 W TDP`)，单卡 `1× GPU` | `12× Intel Xeon @ 2.20 GHz`, `167 GiB RAM`, `Ubuntu 24.04.4 LTS` (`Linux 6.6.159+`) | Driver `580.82.07`, `CUDA 13.0`, `cuDNN 9.2.8.1`, `Python 3.13.16`, `PyTorch 2.14.1+cu130`, `Burn 0.22.1 / CubeCL 0.11.3 / cubek 0.3.1 (fft)` | **Task 1**（`EMPIAR-10164` 5 卷真数据队列缩放与跨离焦零样本 `E0–E5`）；**Task 2**（同卡算法 vs 算子速度归因消融 `R0–R8` + PyTorch+cuDNN 对齐）；**Task 3**（`bin4→bin2→bin1` 三层递归金字塔 + 校准 `RELION-5 3.32 Å` 六方 STA 评测）；**Task 4**（`Opt A–D` 算子优化、`S1–S2` 与 `M1–M5` 数学假设消融及 `M3 Wiener` STA 验证） |

---

## 2. 算法实现、上游仓库提交号与超参数审计

| 算法 | 代码来源与精确版本 | 参数量 | 精度 / 优化器 / 关键超参 | 公平性说明 |
| :--- | :--- | :---: | :--- | :--- |
| **TifMrcView Pro v2** (`Grand-Slam v2` + `Task 4 Opt A–D`) | `Leehow/TifMrcView` 分支 `claude/wedge-quality-1796439082`（Wave-7 `cd13275`, S0–S4 `a58c1d6`, Opt A–D `b38a7c6`, 归档 `f6eb86c`）；Burn `0.22.1` + CubeCL `0.11.3` + `cubek 0.3.1 (fft)`（`opt-level=3`） | `2.4M` (L3) / `0.6M` (L2) / `0.15M` (L1) / `5.4M` (L3-b24) | `cube=64`, `bs=4`, `steps=6000`（合成 `2000–3000`；多体长训 `18000`）, `AdamW lr=4e-4` 余弦衰减至 `0.1×`, `wd=0.01`, `BN (256-CTA smem) + LeakyReLU(0.01)`, `SkipKind::Auto`（`FSC@0.20≥0.55→On`，`FSC@0.05≥0.10→7³ Wiener FIR`，仅退化纯噪 `Off`）, `Opt A` (`patch2` GEMM `x_grad`), `Opt B` (`16³ CMMA` Split-K `w_grad`), `Opt D` (`cubek-fft` 3D RFFT + 解析反传), 2 GiB Z-slab `VolStore`, FP16 默认 / BF16 高速可选 | 全部数据零逐样本手调超参；`bin1` 支持 2 层或 3 层递归金字塔（`bin4→bin2→bin1`） |
| **IsoNet2** (`n2n` & `Denoise`) | `github.com/IsoNet-cryoET/IsoNet2`（2026-12-06 拉取最新主线） | `24M` | 官方 `n2n` 流程：`cube=96`, `batch=8`, `1200 subtomos`, `30 epochs`（Denoise：`800 subtomos`, `25 epochs`），FP16 AMP | 与 TifMrcView 同在 Node A (Blackwell) 运行 |
| **DeepDeWedge** | `github.com/MLI-lab/DeepDeWedge`（2026-12-06 拉取最新主线） | `19M` | 官方流程：`subtomo_size=96`, `target_steps=3600`, 每 10 epoch 离线无噪 refill, `mw_angle` 按实际留出角设置 | 与 TifMrcView 同在 Node A (Blackwell) 运行 |
| **WUCON (2024)** | `github.com/davevanveen/wucon` commit `5429625f`（原版 `CoordinateNet` 4×256 SIREN + `tv_loss` + `lr_log_schedule`） | `0.264M × N_chunks`（`16.9M` 合成 / `31.7M` bin4） | `[0,1]³` 坐标，`N_SLICES_PER_NET=2`，中心 `2001 ep`、邻片热启动 `401 ep`，`AdamW (amsgrad=True)`, `BF16` + 精确 cuBLAS Radon 矩阵（与 `recon.rs::forward` 误差 `<1e-5`） | 先通过无噪 sanity 校验（`GT_CC=0.888/0.974`），再分别测官方（`w0=30`）、扫描调优（`w0=10`）与非负神谕（`ReLU≥0`）三档，与 TifMrcView 同在 Node C (L4) 计时 |

---

## 3. 9 套评测数据集采集背景与实验分组表（Supplementary Table S1 底稿）

| 数据集 ID | 来源 / 公开编号 | 生物样本与电镜采集背景 | 尺寸 `(X×Y×Z)` & 体素 | 倾转范围 / 留出验证角 | 输入 SNR (dB) | 分析独立性标注 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `phantom_shapes_128` | 代码确定性生成（`seed=21`, `noise=1.0`） | 球体 + 水平薄片 + 细斜棒 + 不规则团块（专门检测“把非球体脑补成球”伪影） | `128×128×128`, `10.0 Å` | `±60°` (`3°`, 41 张) / 留出 `+42°..+60°` | `-3.83` | 合成真值基准 |
| `empiar10164_ts01_bin4` | **EMPIAR-10164** (`TS_01`) | 纯化未成熟 HIV-1 Gag 病毒样颗粒 + 10 nm 金珠；Titan Krios `300 kV`, K2 Summit + Quantum GIF (`20 eV`), 剂量对称 | `231×239×120`, `21.6 Å` | `-57.6°..+61.0°` (`3°`, 39 张) / 留出 `+42°..+61°` (7 张) | `+2.48` | 与 `bin2/bin1` 属同一套 `TS_01` 的多尺度视图（非独立样本） |
| `empiar10164_ts01_bin2` | **EMPIAR-10164** (`TS_01`) | 同上（中分辨率） | `463×479×240`, `10.8 Å` | 同上 / 留出 `+42°..+61°` | `-4.64` | 同上 |
| `empiar10164_ts01_bin1` | **EMPIAR-10164** (`TS_01`) | 同上（原生满分辨率 `1.71 GB`） | `927×959×480`, `5.4 Å` | 同上 / 留出 `+40°..+61°` (8 张) | `-10.63` | 同上 |
| `empiar10988_ts026` | **EMPIAR-10988** (`TS_026`, *Nat Methods* 2023) | 裂殖酵母 *S. pombe* 细胞 cryo-FIB 薄片（**无定位金珠**）；Titan Krios `300 kV`, K2 Summit + Quantum GIF | `479×463×168`, `27.0 Å` | 非对称留出 `+32°..+51°`（`116°` 巨型缺失楔） | `-0.52` | 独立细胞原位样本 |
| `empiar10045_ts05` | **EMPIAR-10045** (`IS002_291013_005`) | 纯化酿酒酵母 80S 核糖体（附 405 颗官方坐标）；Titan Krios `300 kV`, K2 Summit + Quantum GIF | `960×256×128`, `9.1 Å` | 奇偶帧独立双半图（评估极低信噪比、CNR 与 Thon 环 CTF 保真） | `-10.21` | 独立超低信噪比样本 |
| `shrec2021_snr50_cohort` | **SHREC 2021** (`doi:10.34894/XRTJMA`, 复现 *Nat Commun* 2024 Fig. 6) | 拥挤仿真细胞体（`model_0..3`，13 类真实 PDB 蛋白约 1,382 颗/卷 + 囊泡膜 + 金珠）；截切 `Z=[166..346]`，暗蛋白冷冻电镜极性 | `512×512×180` × 4 卷（`10.0 Å`） | `±60°` (`2°`, 61 张)，投影 `SNR=1/2`，独立奇偶 WBP（`seed=2026..2029`） | `-11.57` | `model_0` 内 1,382 颗粒属单卷内依赖观测；`G6` 严守 `model_1..3 → model_0` 跨卷零样本隔离 |
| `empiar10164_5tomo_cohort` | **EMPIAR-10164**（RELION-5 `job006` 5 卷：`TS_01/03/43/45/54`） | 未成熟 HIV-1 Gag VLPs 跨离焦队列；附 `TS_01` 的 `RELION-5 3.32 Å` 六聚体 STA 真值（`1,829` 颗，边界内 `1,808` 颗） | `400×400×200` × 5（`10.0 Å`） | 独立奇偶半图 + 跨卷零样本（`E5` 训 4 卷测未见 `TS_01`） | `+0.92` (`TS_01` 10 Å) | 5 卷来自同一电镜网格队列；单卷内 `1,808` 颗 STA 粒子属卷内依赖观测 |
| `lab_nav24_lowsnr` | 实验室内部实测数据 | `[待作者补充：生物样本名称、电镜型号、探测器、加速电压、总剂量、原始像素尺寸 Å/px]` | `512×512×152`, `[待补]` | 留出 `+42°..+64°` | `-3.56` | 独立院内低信噪比样本 |
| `lab_nav43_falcon4i_bin4` | 实验室内部实测数据 | Falcon 4i 稀疏冰层样本（约 75% 空冰）`[待作者补充：生物样本名称、电镜型号、能量过滤器、加速电压、总剂量、倾转方案]` | `512×512×152`, `30.5 Å` | 留出 `+42°..+64°` | `+0.09` | 独立院内稀疏冰层样本 |

---

## 4. 防泄漏协议、指标口径与 Reporting Summary 核查点

1. **零数据泄漏（Zero Data Leakage）**：
   - 留出真角（`+42°..+61°` 等）在 WBP 重建前即彻底剔除，任何算法的训练与推理全程不可见；
   - 奇偶帧双半图（Even / Odd）从头到尾严格独立重建、独立推理，3DFSC/SNR/CTF 均跨独立双半图计算；
   - 多体零样本测试（`G6`）仅在 `model_1..3` 上训练，在完全未见的 `model_0` 上做零微调直接推理。
2. **高频真实性与反“去噪作弊”审计（Dim 7 BioHF）**：
   - 所有对比同时汇报留出真角高频段 `held_frc [0.20–0.35]`、去除 `>5.5 σ` 金颗粒后的前景拉普拉斯相关 `FG_Lap_Corr`，以及**拆开汇报的横向 `FWHM_xy` 与轴向 `FWHM_z`**，防止过度平滑算法靠抬低频指标掩盖细节丢失。
3. **归档与代码可复现**：
   - 全部体数据、日志、检查点、A100 四项实验归档（`empiar10164_5tomo_cohort_wave7_20261207/`、`speed_attribution_a100_20261207/`、`pyramid3_sta_a100_20261207/`、`task4_a100_20261207/`）及编译后 CUDA 二进制（`bin/wedge_d1_cuda_task4_v2_b38a7c6`、`bin/conv_bench_cuda_task4_v2_b38a7c6`）均已归档至 Google Drive `cryoet_bench_results_20261206`（`1nKAihyWmPfIwJI8kkq9GBocIo3PXf7Wh`）；
   - 所有评测脚本、Tier-0 审计 JSON、绘图脚本与经视觉审查主图均已版本化提交至分支 `claude/wedge-quality-1796439082`。
