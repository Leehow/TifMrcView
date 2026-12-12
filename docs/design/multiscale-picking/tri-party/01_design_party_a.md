# Party A (Coordinator) Independent Design: Dual-Domain Band-Split Multi-Scale Particle Picking (`bin2` OctaWedge Proposal + `bin1` Raw/3D-CTF Slab Verification, De-blending & Bounded Supplement)

---

## 1. 核心论点与架构边界（Core Thesis & Radical Simplification）

### 1.1 最锋利的物理洞见：频带正交分离（Band-Split Dual-Domain Pyramid）
`bin2` OctaWedge（`4–8 Å/px`）与 `bin1` Raw 3D-CTF（`2–4 Å/px`）**不是同一信号的粗细重复，而是分布在两个互补且正交的物理频带与可信域上**：
- **`bin2` OctaWedge 统治中低频形态发现域（`25–150 Å`）**：8× 体素积分带来 $\sim 2.8\times$ 天然 SNR 增益，叠加 OctaWedge 消除 Z 向缺楔拖尾、切开上下叠影且体积缩小 8 倍，是**全局高召回候选发现与生物上下文（膜/细丝/大颗粒掩膜）定位的最优载体**。
- **`bin1` Raw 3D-CTF 统治实测楔内高频特异域（`8–25 Å`）与边界分辨域**：保留真实物理相位与精确缺失楔边界，没有去楔网络的缺楔区高频生成幻觉，能够以极高特异性完成**去伪存真、紧密集群拆粘连、亚体素精定位**，并在受限 ROI 内分辨 `bin2` 糊掉的 `6–14 nm` 小复合体。

因此，真正干净的架构不是把单尺度挑颗粒器机械复制两份，而是**严格按职责切分为两级流式管线**：
- **Stage 1（`CoarseProposalEngine`）**：在 `bin2` OctaWedge（或 `bin4` / 自动降采样兜底）上做**宽松高召回提案**，不仅输出中心点，还输出**团块物理足迹与各向异性特征（`ProposalFootprint`）**，主动标出疑似粘连集群；所有几何排除（金标/边界/空区）100% 锚定在已校验的 `RawVolRef`（复用 `d65ad25` Tier-0 铁律）。
- **Stage 2（`FineRawSlabEngine`）**：在 **未降噪 `bin1` Raw 3D-CTF**（或可用的最高分辨率 raw）上以**顺序 Z-Slab 流式扫描**（内存严格有界 `< 4 GB`）执行三个彼此正交、可独立开关消融的子算子：
  - **2A（`verify_raw`）**：实测楔内高频白化局部 6D 精验 + 双重本地零假设门控（同切片背景空区极值分布 + 局部旋转/镜像诱饵零假设），踢掉 OctaWedge 幻觉与非特异高密团块；
  - **2B（`deblend_raw`）**：仅对粘连嫌疑或残差超阈值的局部 ROI，用**已对齐的真实定向模板**做实测楔投影减除与次峰拆分（严禁对不对称单颗粒过拆分）；
  - **2C（`supplement_small_bin1`）**：仅在 `D_min < 14 nm` 或显式开启时，在**生物 ROI 壳层（膜 `±20 nm` / 细丝走廊）及已检出大颗粒残差区**内运行局部方差归一化 3D DoG + 楔补偿 Hessian 球度检测，补回小颗粒。

### 1.2 明确拒绝建造的复杂度（Radical Refusals）
1. **坚决不做全图 `bin1` 全局 6D 模板搜索**：`8×` 体素 × `200×` 细角度旋转属于算力黑洞，毫无工程性价比。
2. **坚决不在 `bin1` OctaWedge 上做高频验证或 STA 切块**：去楔缺楔区 `< 15–20 Å` 无真实物理相位，任何高频相关性或 `card.mrc` 初模绝对禁止读取 `domain != Raw` 的密度。
3. **坚决不引入需要训练的神经网络挑颗粒器**：保持 100% 纯 Rust + Burn/CubeCL/Rayon 零训练自包含，在任意新物种/新复合物上开箱即用。
4. **坚决不在内存里一次性加载整卷 `bin1`（10–54 GB）**：所有 `bin1` 访问一律通过按 Z 排序的 `Bin1SlabReader` 顺序切片流式读取，确保 16 GB Mac 与 24 GB 3090 都能稳跑 4K×4K×800 `bin1`。

---

## 2. 多尺度系统架构与体金字塔契约（Volume Pyramid Contract）

### 2.1 端到端架构流
```mermaid
flowchart TB
    IN[".tomo.json / CLI / MCP<br/>(bin4?, bin2_ow?, bin2_raw?, bin1_raw?, labels?, series?)"]
    IN --> PYR["sta::pyramid::resolve_pyramid()<br/>来源解析 + 8x粗3D-CC对齐验签 + 半体素仿射映射"]

    PYR --> EX["sta::exclusion::build() (Tier-0)<br/>永远在 RawCompanion 算 gold/blank/border"]
    PYR --> S1["Stage 1: CoarseProposalEngine (bin2 OctaWedge / fallback)<br/>Mode A: 宽松 FLCF(Tikhonov) + R0<br/>Mode B: 局部方差归一化 DoG → 仅从 Raw 切块生成 card.mrc<br/>Mode C: Bio-ROI 掩膜交集"]
    EX --> S1

    S1 -->|"Vec&lt;Proposal&gt; (center_nm, diam_nm, R0?, extent_nm, deblend_suspect)"| SLAB["Bin1SlabReader (Z-Sorted Sequential Slabs)<br/>单次顺序扫盘, slab_z=128..192 + halo, RAM <= 4 GB"]

    SLAB --> S2A["Stage 2A: Raw 3D-CTF High-Res Verify<br/>实测楔掩膜 + 中高频白化 + 局部6D锥精修<br/>双零假设门控: In-Slab Random Null + Local Decoy Null"]
    S2A -->|"Verified Primary Seeds"| S2B["Stage 2B: Crowded Cluster De-blending<br/>仅触发于 oversize/shoulder ROI<br/>定向模板实测楔减除 + IoU<0.15 非重叠门控 (K<=3)"]
    S2B -->|"Residual Mask (掩去大颗粒)"| S2C["Stage 2C: Targeted Small-Particle Supplement (6-14 nm)<br/>仅在 Bio-ROI Shell / Residual 区运行<br/>局部方差归一化 DoG + 楔感知 Hessian + 膜双层否决"]

    S2A & S2B & S2C --> MERGE["Cross-Stage NMS & Deterministic Sort<br/>(source_id, z, y, x, rot_idx) 决胜, 零静默截断"]
    MERGE --> OUT1["TMVSEED1 (sta::seeds::SeedFile)<br/>带 scale_origin / fine_z / polar_cone"]
    MERGE --> OUT2["TMVSCOR1 (ScoreTable) + picks.report.json<br/>桌面零IPC滑条 + 逐阶段漏斗审计"]
    OUT1 --> STA["Raw Tilt / Raw Vol Gold-Standard STA"]
```

### 2.2 统一半体素物理坐标契约（复用 `autoseg/pyramid.rs`）
所有跨尺度坐标换算在全局仅通过一个不可变结构 `VoxelFrame` 完成，彻底消灭半体素系统漂移：
- 任意体素中心物理坐标（nm）：
  $$\mathbf{p}_{\text{nm}} = \mathbf{o}_{\text{nm}} + (\mathbf{v} + 0.5)\odot \mathbf{a}_{\text{nm}}$$
- 从粗网格（`bin_c`，spacing $a_c$）映射到细网格（`bin_f`，spacing $a_f$，缩放比 $s_k = a_{c,k}/a_{f,k}$）：
  $$v_{f,k} = s_k (v_{c,k} + 0.5) - 0.5 + \Delta_{c\to f, k}$$
- 当存在奇数维度降采样裁边 `crop_end_vox` 时，边界钳制保留原物理原点 $\mathbf{o}_{\text{nm}}$ 不变。
- **跨文件强制验签**：`.tomo.json` 自动配对的任意 `(bin2_ow, bin1_raw)` 或 `(bin2_ow, bin2_raw)`，绑定前必须经 **8× 粗分箱归一化 3D CC** 校验主峰位于 `(0,0,0) ± 1` 体素且 `peak_z >= 5.0`（复用 `d65ad25` `sta::input`），杜绝 Y 翻转、`rotx` 错轴或不同 Z 裁切偏移。

### 2.3 体金字塔自动发现与优雅降级矩阵（`PyramidPlan`）
`resolve_pyramid()` 按 `.tomo.json` + CLI 标志自动组装最高可用层级，**绝不在缺层时崩溃**：

| 磁盘可用层级 | Stage 1 提案源 | Stage 2A/2B 精验/拆粘连源 | Stage 2C 小颗粒补充源 | 降级标记（写入 `picks.report.json`） |
| :--- | :--- | :--- | :--- | :--- |
| `bin2_ow` + `bin1_raw`（理想全金字塔） | `bin2_ow` | `bin1_raw`（若像素 `<2.5Å`，局部块按需 2× 到 `~4–5Å` 跑小颗粒或全 `bin1` 跑 2A） | `bin1_raw`（受限 ROI） | `FullPyramid` |
| `bin4_ow` + `bin2_raw`（中等金字塔） | `bin4_ow` | `bin2_raw` | `bin2_raw`（仅 `D >= 10 nm`） | `MidPyramidBin4ToBin2` |
| `bin2_ow` + `bin2_raw`（无 `bin1`） | `bin2_ow` | `bin2_raw`（同像素高保真 raw 验真 + 拆粘连） | `bin2_raw`（`D >= 10 nm`） | `SameBinDualDomain` |
| 仅有 `bin1_raw`（无去楔体） | 内存按块 box-bin 至 `~7–9 Å/px` | `bin1_raw` | `bin1_raw`（受限 ROI） | `RawSelfPyramid` |
| 仅有 `bin2_ow`（无任何 raw） | `bin2_ow`（Tier-2 FailOpen） | **跳过**（严禁拿去楔体自验！） | 跳过 | `CoarsePickOnlyNoRaw`（STA 拒跑并告警 `W_NO_RAW_VERIFY`） |
| 裸单 `.mrc`（无 `.tomo.json`） | 保持既有单尺度路径（或显式 `--multiscale auto` 时做 `RawSelfPyramid`） | 同左 | 仅显式开启 | `LegacySingleScale` |

---

## 3. 核心算法与精确数学（覆盖全部三种挑颗粒模式）

### 3.1 Stage 1：`bin2` OctaWedge 高召回提案（`CoarseProposalEngine`）
1. **Mode A（`--template` / `--marks`）**：
   - 在 `bin2_ow` 上以 `d65ad25` 架构（Tier-0 raw 掩膜 + 干净 `ok` 块 Tikhonov 白化 + per-tile 去均值）运行局部归一化 3D FLCF（工作体素 $a_1 \approx \min(D/14, 9\text{ Å})$，角度网格 $\Delta\theta_1 \approx 20^\circ$）。
   - **宽松召回门限（Relaxed Proposal Cut）**：将常规 `cutoff`（Otsu / `beyond_chance`）下调安全裕度 $\tau_{\text{prop}} = \max(\tau_{\text{std}} - 0.8\sigma_{\text{peak}},\, \mu_{\text{null}} + 2.5\sigma_{\text{null}})$，但按每 tomogram 体积密度设安全上限（如每 `1000×1000×300 nm³` 最多 `12,000` 提案，彻底废除跨 tomogram 零和的全局 `MOST_KEPT=3000`）。
   - **粘连嫌疑自动标注**：在相关性得分图 `score_map` 上，对每个局部极大值周围计算半高全宽（FWHM）连通域的主轴跨度 `extent_nm` 及二阶矩比；若 `extent_nm > 1.25 * D` 或在 `[0.65D, 1.35D]` 环带内存在未越过主 NMS 阈值的次级肩峰（`score >= 0.72 * peak`），标为 `deblend_suspect = true`。
2. **Mode B（无模板自动发现：`tmv sta --auto` / `cards` 与 `autoseg::particles`）**：
   - **彻底替换全局 MAD 为局部方差归一化 3D DoG**（解决 `Nav34` 高对比度细胞质压死微绒毛内部的问题）：
     $$Z_{\text{loc}}(\mathbf{x}; \sigma) = \frac{\text{DoG}_\sigma(\mathbf{x}) - \mu_{W}(\mathbf{x})}{\sqrt{\sigma_W^2(\mathbf{x}) + \epsilon_{\text{floor}}^2}}$$
     其中 $\mu_W, \sigma_W$ 在直径 $W = 3.5 D$ 的可分离盒式窗口内以 $O(N)$ 计算，$\epsilon_{\text{floor}} = 0.25 \cdot \text{MAD}_{\text{ok}}$ 防止纯空冰区除零放大噪声！
   - **Gold-Standard 隔离初模生成（`cards`）**：在 `bin2_ow` 上找到各尺寸梯度的候选中心后，**100% 映射回 `RawVolRef` 切块**做初始类平均生成 `card.mrc`；**绝不从 `bin2_ow` 切块进入 `card.mrc`**！随后用这组纯 raw `card.mrc` 自动转入 Mode A 的 Stage 2A/2B 精验与拆粘连！
3. **Mode C（生物 ROI 引导）**：
   - 支持直接接收 `autoseg` `.labels.tif` 或 `TMS-1` 产出的 mask/surfel 坐标，构造有符号距离壳层（例如膜表面 `[lo_nm, hi_nm]`），Stage 1 与 Stage 2C 的搜索掩膜与该 ROI 求交，直接把搜索体积再压掉 80–95%。

### 3.2 Stage 2A：`bin1` Raw 3D-CTF 局部高频验真与幻觉拦截（`verify_raw`）
核心挑战：**不能做全图 `bin1` FFT，那如何兼顾“高频精确匹配”与“无偏统计阈值标定”？**

1. **自适应工作分辨率与盒长（防止大颗粒在 `bin1` 爆算力）**：
   - 设目标验证高频上限 $d_{\text{hi}} = \max(2.4 a_{\text{fine}}, 10\text{ Å})$（大颗粒 80S 核糖体通常在 `12–16 Å` 频段已具备极强结构指纹，因此对 `bin1 = 2.17 Å/px` 的 10045，核糖体 2A 局部块可在 `bin1` 原始数据经无混叠 Fourier 裁切到 `~4.3 Å/px`、盒长 `L = 64³` 或原生 `L = 96³` 执行；对 `D <= 14 nm` 小颗粒保持原生 `bin1` `L = 48³–64³`）。
   - 严格保证 **FFT 盒长 $L \in \{48, 64, 96\}$** 且 `box_nm >= 1.6 * D + 2 * search_radius_nm`。
2. **实测楔掩膜 + 中高频白化局部 FLCF**：
   - 从 `bin1_raw` 活跃 Z-Slab 裁出 `L³` 局部立方体 $V_{\text{raw}}$，减局部均值，做 3D FFT 得 $\hat{V}(\mathbf{k})$。
   - 构造**仅覆盖实测楔内中高频带的联合滤波器**：
     $$H(\mathbf{k}) = M_{\text{wedge}}(\mathbf{k}; \theta_{\min}, \theta_{\max}) \cdot B_{\text{band}}(|\mathbf{k}|; k_{\text{lo}}, k_{\text{hi}}) \cdot \frac{1}{\sqrt{P_{\text{slab}}(|\mathbf{k}|) + \lambda P_{\text{mid}}}}$$
     - $M_{\text{wedge}}$：**精确单轴缺失楔掩膜**（零化未测量楔区，**彻底屏蔽 OctaWedge 曾伪造的楔内频段**！）；
     - $B_{\text{band}}$：平滑余弦带通，$k_{\text{lo}} = 1 / (0.75 D)$（抑制低频团块形状/膜梯度主导），$k_{\text{hi}} = 1 / d_{\text{hi}}$（止于有效 CTF / Nyquist 内）；
     - $P_{\text{slab}}(|\mathbf{k}|)$：由同 slab 内 `ok` 背景随机块估计的径向噪声功率谱 + Tikhonov 正则化 $\lambda = 0.02$（每 slab 仅算一次，耗时 `< 5 ms`）。
   - **局部 6D 锥精修**：
     - 旋转搜索：以 Stage 1 粗姿态 $R_0$ 为中心，在半径 $\alpha_{\max} = 20^\circ$ 的局部 SO(3) 锥内以 $\Delta\theta_2 = \text{clamp}(57.3^\circ \cdot d_{\text{hi}} / D,\, 3.5^\circ,\, 8^\circ)$ 采样（约 `60–180` 个局部旋转，**比全局 6D 少 50–200 倍！**；若 Stage 1 无姿态如 DoG，则先用 `15°` 粗搜再用 `5°` 细搜）。
     - 平移搜索：通过 3D IFFT 在 `±Δx = min(0.35 D, 5.0 nm)` 的局部窗内找极大值，并做 **3×3×3 二次多项式亚体素插值**得精修中心 $\mathbf{p}_1$。
     - 局部归一化：分母取模板球形掩膜下白化后 $V_{\text{raw}}$ 的精确局部标准差（与全局无异的 Roseman 局部归一化公式），保证致密污染块不会靠高振幅作弊。
3. **双零假设统计验真（Zero-Global-FFT Null Calibration）**：
   - **零假设 1 — 同卷背景极值分布（`InSlabNull`）**：在每套断层图的 `ok` 掩膜区内按固定种子均匀抽取 $M = 200$ 个随机位置（且避开已高分提案 `> 1.2 D`），用**完全相同的局部 6D 锥窗和最大池化**算出局部极大值样本 $\{c^{(0)}_m\}_{m=1}^{200}$，拟合稳健中位数与 MAD（或 Gumbel 位置/尺度 $(\mu_0, \sigma_0)$）：
     $$z_{\text{bg}} = \frac{c_{\text{fine}} - \mu_0}{\sigma_0}$$
   - **零假设 2 — 原位诱饵模板校验（`LocalDecoy`）**：在**同一个候选点 $\mathbf{p}_1$** 上，对模板做手性镜像或 `> 75°` 远角随机诱饵旋转评估 $K_d = 12$ 个不匹配姿态得分 $\{c^{\text{dec}}_j\}$，计算原位特异性裕度：
     $$z_{\text{spec}} = \frac{c_{\text{fine}} - \text{mean}(c^{\text{dec}})}{\max(\text{std}(c^{\text{dec}}), 0.5\sigma_0)}$$
     - **物理含义**：如果某个候选点是 OctaWedge 幻觉、膜交界瘤或致密污染团块，它在任何旋转下都会得到相近的“团块均值分”，因此 $z_{\text{spec}} \approx 0$ 被当场拦截；而真实大分子只有在正确姿态下高频内结构严丝合缝，同时满足 **$z_{\text{bg}} \ge \tau_{\text{bg}}$（默认 `3.5`）且 $z_{\text{spec}} \ge \tau_{\text{spec}}$（默认 `2.2`）**！
   - **无模板模式（Mode B 尚无高分辨模板时）的 2A 验真**：
     - 在 `bin1_raw` 局部块上计算**实测楔内多壳层径向 SNR**（仅积分 $M_{\text{wedge}}(\mathbf{k}) = 1$ 的实测傅里叶分量）+ **楔补偿 3D Hessian 球度** + **边缘/膜法向否决**；若 `cards` 已生成纯 raw 类平均模板，则自动升级走上述模板 2A 双零假设！

### 3.3 Stage 2B：局部紧密集群拆粘连（`deblend_raw`）
- **精准触发门禁**（避免对孤立颗粒浪费算力和误拆）：
  - 仅在 Stage 2A 验证通过的主颗粒周围，当 `proposal.deblend_suspect == true` **或** 在主颗粒外环 `[0.75 D, 1.5 D]` 内原始粗分数图存在 `>= 0.65 * score_primary` 的未分配能量时才触发。
- **定向模板实测楔投影减除（Oriented Template Residual Subtraction）**：
  - 关键防过拆分洞见：**绝不用球形高斯减除！**对不对称/长条状复合物，用球形减除会留下另一半真实亚基的残差，导致把 1 颗蛋白错误拆成 2 颗！
  - 正确做法：利用 2A 已经精修好的最优定向模板 $T_1 = \mathcal{F}^{-1}\{M_{\text{wedge}} \cdot \widehat{R_1 T}\}$ 在 $\mathbf{p}_1$ 处做最小二乘幅值投影并减除：
    $$\alpha^* = \frac{\langle V_{\text{raw}}, T_1 \rangle_{M_1}}{\langle T_1, T_1 \rangle_{M_1}}, \qquad V_{\text{res}} = V_{\text{raw}} - \max(\alpha^*, 0)\, T_1$$
  - 在 $V_{\text{res}}$ 的局部环形窗 `[0.78 D, 1.6 D]` 内搜索次峰（模板模式做局部旋转搜，无模板模式做局部归一化 DoG）。
- **四重防过拆分铁律**：
  1. **硬几何排斥**：新中心与已确认中心物理距离 `>= 0.78 * D`；
  2. **真实包络非重叠门控**：按定向模板有效密度支撑掩膜（90% 质量等值面）计算体素重叠率 $\text{IoU}(M_1, M_2) < 0.15$；
  3. **更高统计门槛**：次峰必须满足 $z_{\text{bg}} \ge \tau_{\text{bg}} + 0.5$ 且 $z_{\text{spec}} \ge \tau_{\text{spec}} + 0.3$；
  4. **单簇上限**：每个 Stage 1 粗提案最多拆分出 `K_max = 3` 颗粒子，全部带 `scale_origin = Bin1Deblended` 标签。

### 3.4 Stage 2C：`bin1` 受限区域小颗粒定向补充（`supplement_small_bin1`）
- **激活条件**：仅当目标直径下限 `< 14 nm`（或用户/MCP 显式指定 `--supplement-small auto|roi|residual`）且存在 `bin1_raw`（有效体素 `<= 5.0 Å/px`）时启用；**对 28 nm 核糖体模板任务默认跳过 2C**（零无效算力、零噪声污染）。
- **严格受限空间（绝不全图盲扫）**：
  - 在 `Bin1SlabReader` 当前 Z-Slab 内，先生成联合有效掩膜 `M_2c`：
    1. 交集于生物 ROI（若提供 `.labels.tif`：膜/囊泡表面 `[3 nm, 22 nm]` 壳层，或细丝外周 `[4 nm, 18 nm]` 走廊）；无 `.labels.tif` 时，限定在 `bin2` 低频标准差表明的“非空冰细胞区”内；
    2. 减去 **Tier-0 排除掩膜**（金标、边境、blank）；
    3. 减去 **Stage 1+2A/2B 已确认大颗粒掩膜**（半径 `0.60 * D_large`）以及 **膜双层核心体素**（距膜中心 `< 3.0 nm`），防止把膜本身局部厚度起伏误判为 6–8 nm 小颗粒！
- **小尺度检测器（`6–14 nm`）**：
  - 若 `bin1 < 3.0 Å/px`，先对当前 slab 无混叠 2× 降采样至 `~4–5 Å/px`（保证 `8 nm` 颗粒占 `16–20` 体素，兼顾信噪比与计算量）；
  - 运行**局部方差归一化 3D DoG**（尺度梯 `[6, 8, 10, 12, 14] nm`，窗口 $W = 3.5 D$）+ **楔感知 3D Hessian 球度过滤**（因为缺失楔导致 Z 向二阶导 $\lambda_z$ 天然偏弱，改为分别检查 XY 面内各向同性 $|\lambda_{xy,\min}|/|\lambda_{xy,\max}| \ge 0.35$ 且 Z 向主峰为负曲率，避免误杀真实小颗粒同时彻底拒绝线性微丝和平面膜片！）；
  - **严格空冰/相位扰动零假设门限**：每个小颗粒必须过 `z_small >= 4.8`（经同 slab 相位随机化标定保证纯噪声空卷 **0 FP**），标记为 `scale_origin = Bin1SmallSupplement`。

---

## 4. 有界内存 `bin1` 流式引擎与 GPU/CPU 批处理（Memory-Bounded Execution）

### 4.1 `Bin1SlabReader`：顺序 Z-Slab 流式 I/O（内存严格 `<= 4 GB`）
对于 `4096×4096×600` 的 `bin1` MRC（`40.2 GB` f32）：
1. **单次只读顺序扫描**：
   - 将所有 Stage 1 提案（含 `M=200` 个随机 `InSlabNull` 采样点）按 `z_fine_min` 排序，划分为不重叠核心区间 $[z_s, z_e)$，每次从 MRC 文件头偏移 `1024 + ext_hdr + z_lo * nx * ny * sizeof(T)` 直接 `pread`（或受限 `mmap` 窗口 + `MADV_SEQUENTIAL` + `MADV_DONTNEED`）读取含 halo 的连续 Z-Slab：$[z_s - h,\, z_e + h)$，其中 $h = L/2 + \Delta z_{\max}$。
   - 依据 `max_slab_bytes`（桌面默认 `1.5 GB`，服务器默认 `3.0 GB`）自动计算 slab 厚度：
     $$S_z = \max\!\left(L,\; \left\lfloor \frac{\text{max\_slab\_bytes}}{4 \cdot n_x \cdot n_y} \right\rfloor - 2h\right)$$
     例如 `4096×4096` 在 `1.5 GB` 预算下，`S_z ≈ 24`（加 halo 总占 `~1.5 GB`），整卷 `600` 层仅需顺序扫盘 1 次（SSD 读 `40 GB` 仅 ~10–15 s，且远低于任何随机 I/O 抖动！）。
   - **按需按块直读快路径（Sparse-Proposal Fast Path）**：当整卷提案数较少（如 EMPIAR-10045 单卷仅 `150–400` 个候选框，覆盖率 `< 10%` 体积）时，自动切换为按 Z 排序的**紧致包围盒局部 `pread` 聚簇读**，I/O 总量从 `40 GB` 骤降至 `< 1 GB`（`< 1 秒`读完！）。

### 4.2 GPU / CPU 混合批处理（Burn + CubeCL / Rayon）
- **模板频谱预计算**：所有局部旋转模板 $\widehat{R_q T}$ 在 `L³` 网格上仅预计算并乘以 $M_{\text{wedge}} \cdot B_{\text{band}}$ 一次（`120` 个 `64³` complex f32 仅占 `~250 MB` VRAM，完全常驻显存）。
- **批处理局部 6D IFFT**：每次打包 `B = 16–32` 个 `L³` 候选立方体上送 GPU（`< 400 MB` VRAM），与局部旋转锥模板库做批量频域点乘 + 批量 3D IFFT + GPU 端局部窗内 ArgMax 归约，只回传 `(best_score, best_rot, dx, dy, dz)` 标量给主机！
- **VRAM 峰值**：模板库 `~0.3 GB` + 批缓冲 `~1.5 GB` + FFT 临时区 `~1.5 GB` ≈ **`<= 3.5 GB` VRAM**，8 GB 消费卡与 24 GB 3090 都能满速吃满，无 GPU 时无缝退化到 Rayon 40 核 CPU 并行（同样按 Z-Slab 流式，峰值 RAM 仍 `< 4 GB`）。

---

## 5. 关键失效模式、边界陷阱与防御机制（≥ 6 项）

| # | 失效模式 / 物理陷阱 | 具体反例与后果 | 精确防御与逃生机制 |
| :---: | :--- | :--- | :--- |
| **F1** | **无模板模式（`--auto`）下 Stage 2A 缺少高分辨模板** | 直接拿 `bin2` DoG 找出的球去 `bin1` 跑高通匹配，没有内部特征会导致 `z_spec ≈ 0` 误杀真颗粒 | 明确两条路：① `cards` 必须先从 **`RawVolRef`** 切块聚出纯 raw `card.mrc` 后再进 2A 模板双零假设；② 尚未建卡的纯 `autoseg::particles` 2A 改走“实测楔内多壳层径向 SNR + 楔感知 Hessian 球度”，绝不拿球形假模板跑 `z_spec` |
| **F2** | **Z 高度相关离焦梯度导致 `bin1` 高频 CTF 倒相** | 厚细胞切片（200–300 nm）顶部与底部离焦差达 `0.3 μm`，若 `bin1` 未做 3D-CTF 校正直接高频匹配 `12 Å` 会正负相消把真颗粒毙掉 | `resolve_pyramid` 检查 `.tomo.json` 的 `ctf3d` 标记：仅对已 3D-CTF 相位翻转的 `bin1_raw` 放开 $d_{\text{hi}} = 10\text{–}12\text{ Å}$；若为未 3D-CTF 的旧 raw 重建，自动计算第一零点安全带限 $d_{\text{hi}} = \max(d_{\text{first\_zero}}(\Delta f, \Delta z), 22\text{ Å})$ 并发告警 `W_NO_3DCTF_BANDLIMIT` |
| **F3** | **不对称/双叶蛋白被 Stage 2B 过拆成两颗假颗粒** | 例如带柄 ATP 合酶或异二聚体，若用球形高斯减除，剩下一半密度会在 `0.8 D` 处触发伪次峰 | 2B 强制使用 **2A 对齐后的真实定向模板**做实测楔投影减除 + 定向包络体素 `IoU < 0.15` 门控 + `d >= 0.78 D` + 更高阈值；模板非球形（长宽比 `> 1.4`）时自动把 `d_min` 绑定到定向碰撞距离而非最小直径 |
| **F4** | **OctaWedge 跨断层图对比度漂移导致 Stage 1 漏提案** | 某些切片极厚/极低 SNR，固定粗阈值导致该套断层图 Stage 1 提案被砍光，Stage 2 无米下锅 | Stage 1 按**每套断层图独立**使用局部方差归一化 + 每体积保底高召回配额（如每 `10^8 nm³` 至少保留 top-K 宽松候选），将最终精细筛杀权交给 Stage 2A 的同卷双零假设 |
| **F5** | **半体素偏移或外部工具 Y-flip/rotx 错配导致 `bin1` 验真全军覆没** | 外部 `bin2_ow` 经 Python 导出发生 Y 翻转或 `±0.5 vox` 偏置，映射回 `bin1` 后错开 `> 5 nm`，2A 把真颗粒全毙掉 | 绑定前强制过 **8× 粗 3D CC 校验**（主峰 `(0,0,0) ± 1` 且 `peak_z >= 5.0`），不通过直接报 `E_PYRAMID_ALIGN_MISMATCH`；所有换算统一走 `VoxelFrame`，并在单元测试加入合成奇数维度（`101×103×67`）`bin1↔bin2↔bin4` 亚体素零漂移断言 |
| **F6** | **Stage 2C 小颗粒补充把膜双层波纹或核糖体边缘误检为小蛋白** | 细胞膜 `~4–5 nm` 双层在 `bin1` 局部曲率高，极易被 6–8 nm DoG 刷成串珠假阳性 | 2C 强制扣掉膜中心 `< 3.0 nm` 核心 + 已确认大颗粒 `0.60 D` 掩膜 + 楔感知 XY/Z 曲率门控 + 局部同 slab 相位扰动 `z_small >= 4.8`，在纯噪声卷和纯双层膜假体上硬性门禁 **`0 FP`** |
| **F7** | **仅有 `bin2` OctaWedge 无任何 Raw（如用户拖入单个去楔 MRC）** | 若强行在去楔体上自验或切 STA，会破坏 Gold-Standard 防火墙 | 明确进入 `CoarsePickOnlyNoRaw` 模式：只输出 `TMVSEED1` 坐标与复核切片（标记 `Bin2Fallback` + `W_NO_RAW_VERIFY`），请求执行 STA 精修时硬性拒跑并提示提供 `--raw` 或原始倾转栈 |

---

## 6. Rust 模块布局、生态集成、分阶段路线与量化消融协议

### 6.1 模块布局与接口契约（严格复用现有基础设施）
- **前置合并**：先将 `agy/denoised-picking`（`d65ad25`：`sta::input`, `sta::exclusion`, Tikhonov 白化, per-tile 去均值, `picks.report.json`）并入主开发分支，作为本设计的地基，绝不重复造轮子。
- **新增精简模块**（总计 ~1,600–2,200 行核心 Rust 代码）：
  - `src-tauri/src/sta/pyramid.rs`：体金字塔解析 `PyramidPlan`、统一半体素 `VoxelFrame`、`Bin1SlabReader`（支持 Z-Slab 顺序流与稀疏包围盒快路径）。
  - `src-tauri/src/sta/verify.rs`：Stage 2A 局部 6D 实测楔白化精验 + `InSlabNull` & `LocalDecoy` 双零假设 + 无模板多壳层楔内 SNR 验真。
  - `src-tauri/src/sta/deblend.rs`：Stage 2B 定向模板实测楔投影减除与非重叠次峰拆分（`K_max = 3`, `IoU < 0.15`）。
  - `src-tauri/src/sta/small_supp.rs`：Stage 2C 受限 Bio-ROI/残差区局部方差归一化 DoG + 楔感知 Hessian 小颗粒补充。
- **CLI / MCP / UI 无缝集成**：
  - CLI (`cli.rs`)：`tmv sta` 新增 `--multiscale auto|off`、`--fine-raw <file|dir>`、`--verify-raw auto|on|off`、`--deblend auto|on|off`、`--supplement-small auto|roi|residual|off`、`--bio-roi <labels.tif>`、`--slab-mb <N>`（所有消融开关一目了然！）。
  - `TMVSEED1` (`sta/seeds.rs`)：扩展每颗种子可选 provenance 位（`scale_origin`、`coarse_score`、`fine_z_bg`、`fine_z_spec`），保持二进制头向后兼容。
  - 桌面端 UI (`sta/selection/mod.rs` + `review.js`)：`TMVSCOR1` 直接携带 Stage 2 校准分，`?` 冲突/复核卡片优先展示 `Bin1Deblended` 与临界 `Bin1SmallSupplement`，用户零感知完成多尺度审核。
  - MCP (`script/registry.rs`)：在 `TMS-1` 新增受限原语 `sta.multiscale_pick(coarse, fine_raw, roi=..., template=..., opts=...) -> SeedSet`，让 Agent 在沙盒内直接串联自定义生物 ROI（如微绒毛膜壳层）与多尺度挑颗粒！

### 6.2 MVP 优先的分阶段实施路线
- **Phase 0（地基合入 + 坐标/流式契约，~1 天）**：
  - 合并 `d65ad25` 并通过全部既有单测；实现 `sta::pyramid`（`PyramidPlan`、`VoxelFrame`、`Bin1SlabReader`）+ 奇数维度合成假体零漂移与 `< 4 GB` 峰值 RSS 单测。
- **Phase 1（Stage 1 宽松提案 + Stage 2A 原始 `bin1` 局部高频验真，~2 天）**：
  - 打通 `bin2_ow → bin1_raw` 的 Mode A（`--template`/`--marks`）与 Mode B（`cards` 纯 raw 切块）全链路；
  - 合成假体单测：注入 100 颗真核糖体 + 40 颗“纯缺楔幻觉假峰” + 10 颗金标，要求 2A **真召回 ≥ 95%、幻觉拒杀率 ≥ 90%、纯噪声 0 FP**。
- **Phase 2（Stage 2B 拆粘连 + Stage 2C 小颗粒受限补充，~2 天）**：
  - 实现定向模板残差拆粘连（合成 30 对间距 `0.95 D` 紧贴双颗粒 + 30 颗长宽比 2:1 不对称单颗粒：要求**双颗粒拆出率 ≥ 80%、单颗粒误拆率 ≤ 2%**）；
  - 实现 2C 膜壳层/残差小颗粒补充（合成 `8 nm` 膜旁小颗粒 + `4.5 nm` 脂质双层 + 核糖体背景：要求**膜双层 0 FP、小颗粒召回 ≥ 75%**）；
  - 接入 `autoseg::particles`、`TMVSEED1`、`TMVSCOR1` 与 `picks.report.json`。
- **Phase 3（`amax` RTX 3090 真实数据消融与 STA 端到端分辨率验收）**：
  - 在三套真实数据集上按同一套 raw STA 精修管线跑严格消融（固定 STA 参数，只换挑颗粒策略）。

### 6.3 量化消融矩阵与硬性通过门槛（Pass/Fail Gates）
| 消融臂（Arm） | EMPIAR-10045（7 TS, 80S 纯化） | EMPIAR-10988（10 TS, 原位细胞） | 微绒毛 `Nav42/34` + 合成 `8nm` 假体 |
| :--- | :--- | :--- | :--- |
| **A0**: 旧单尺度 `raw` 基线 | 记录颗粒数、耗时、STA 分辨率（Å） | 记录颗粒数、耗时、STA 分辨率（Å） | 记录小颗粒召回 & 膜假阳性 |
| **A1**: `bin2` OctaWedge 单尺度（含 `d65ad25` 修复，无 `bin1`） | 对比召回与金标安全（`TS_08/09` 不崩） | 对比细胞内召回与假阳性 | 对比中大颗粒提升 |
| **A2**: `A1` + **Stage 2A（`bin1` Raw 高频验真）** | 纯度↑，幻觉/非核糖体假峰显著剔除，**最终 STA Å ≤ A0 且不逊于 A1** | 细胞复杂背景假阳性↓，**STA 分辨率改善 ≥ 0.3–1.0 Å** | — |
| **A3**: `A2` + **Stage 2B（`bin1` 拆粘连）** | 孤立样本误拆率 `< 2%`（几乎无膨胀） | 多聚核糖体有效真颗粒数 **+10–25%**，**STA Å 进一步提升或持平更优** | — |
| **A4**: `A3` + **Stage 2C（`bin1` Bio-ROI 小颗粒补充）** | （大颗粒模板自动跳过 2C，零开销） | 保持零回归 | `8–12 nm` 膜旁小颗粒召回 **≥ 75%**、纯噪声 & 膜双层 **0 FP** |

**硬性发布门槛**：
1. 任何开启 `bin1` 阶段的 arm，总额外耗时 `<= 2.0×` Stage 1，峰值额外 RAM `<= 4 GB`，VRAM `<= 6 GB`；
2. EMPIAR-10045 与 EMPIAR-10988 最终金标准 STA 分辨率（纯 raw 半图 FSC=0.143）必须 **严格不退化且在原位细胞（10988）上显著优于 A0/A1**；
3. 零参考偏置审计通过：`RawVolRef` / `RawSeriesRef` 编译期防火墙阻断任何去楔像素流入 STA。
