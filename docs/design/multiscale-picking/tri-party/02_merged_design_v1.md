# Merged Architecture Specification v1: Multi-Scale Automatic Particle Picking (`bin2` OctaWedge Proposal + `bin1` Raw/3D-CTF Verification, De-blending & Targeted Supplement)

> **Stage 2 Coordinator Synthesis (`tri-party-design`)**
> - **Inputs**: [00_context_pack.md](00_context_pack.md) | [01_design_party_a.md](01_design_party_a.md) (Party A / Gemini) | [01_design_claude.md](01_design_claude.md) (Party B / `claude-fable-5-2`) | [01_design_codex.md](01_design_codex.md) (Party C / `gpt-6.2-astra`)
> - **Status**: Unified v1 specification ready for blind Stage 3 adversarial review across all three model families. All numerical thresholds are initial pre-calibration defaults subject to P0/P1 empirical calibration.

---

## 1. Comparison Matrix Across the Three Blind Designs

| 架构维度 | Party A (Gemini) | Party B (`claude-fable-5-2`) | Party C (`gpt-6.2-astra`) | 合并裁决（v1 采用方案） |
| :--- | :--- | :--- | :--- | :--- |
| **核心物理定位** | 双域频带正交分离（`bin2` 形态发现 + `bin1` 实测高频验真/拆粘连/受限补搜） | 增强体只出坐标、Raw 独占证据；`bin1` 价值=Raw域+频带（Fourier-crop至 `d_hi/2.5`）；2A/2B/2C 统一 `RoiKernel` | 跨尺度基本单元为可检验假设 `Proposal`；严格区分“物体存在 / 结构身份 / STA入场”三层科学断言 | **三方高度一致并互补融合**：采用 Party B 统一 `RoiKernel` + Fourier-crop 降维 + Party C 三层断言分级 + Party A 双域频带表述 |
| **坐标与 `Look.offset` 契约** | `VoxelFrame` 半体素角原点 + 8× CC 守卫 | `PhysNm` + 8× CC + **运行时 `geometry_drift` 残差中位数自检** | 核查发现 **`9088430` `to_raw` 用中心索引 `Look.offset`**，转换须补 `offset_corner = Look.offset - (s-1)/2` | **合并采用 B+C**：唯一货币 `PhysNm` + `offset_corner` 适配修正 + 8× CC 错配否决 + 运行时 `geometry_drift` 自检 |
| **Stage 1 粗去重与姿态保留** | `20°` 搜 + 宽松阈值 + 标出 `deblend_suspect` | `10°–20°` 搜 + **top-3 互距 `>30°` `rot_hints`** + 物理堆积上界 | **一级去重仅合 `< 0.35 D`**（保住 `0.55–1.35 D` 相邻峰进 2B）+ 多姿态盆地 | **合并采用 B+C**：`< 0.35 D` 轻去重 + top-3 `rot_hints` + 物理堆积上界 + 局部方差归一化（含 Party A 的 `0.25·MAD_ok` 地板） |
| **Stage 2A 观测算子与零假设** | 单轴楔 `M(k)` + slab 功率谱 + `InSlabNull` + 远角诱饵 | 2×过采样模板 gather + **Z高度量化 `C_z`** + **ROI内金标噪声填充** + 两轮剪枝 + **Gumbel/BH + 手性镜像 `Δ_mirror`** | 逐倾角重建核 `H_p(k)` + **条件匹配负对照（≥256）+ 保谱随机相位模板** + 目标/诱饵 FDP `≤5%` | **融合最优**：`H_p(k)`/`C_z` 实测传递 + 金标 ROI 中性化 + 两轮局部锥剪枝 + **分层匹配 NullSet + 保谱随机相位诱饵**（主门）+ **手性自检通过时启用 `Δ_mirror`**（辅门） |
| **无模板（Mode B）2A 证据** | `cards` 回 raw 切块；纯 DoG 走实测楔内径向 SNR + Hessian | **三阶证据阶梯**：`BootstrapRef`（raw 切块, 限 `≥25Å`）→ `HalfCorr`（无参考半体相关）→ `BandEnergy` | **背景平面/膜片 vs 紧致体留出残差检验**（优先用独立 movie halves；次选隔离带 Fourier 分块，仅标 `RawMorphologySupported`） | **采用 B 阶梯 + C 语义护栏**：`BootstrapRef`（纯 raw 切块）→ `HalfCorr`（有 halves 时首选无参考检验）→ `RawMorphologySupported`（背景/膜片对比 + 楔内能量），严禁无模板时声明 `IdentityVerified` |
| **Stage 2B 拆粘连** | 定向模板楔投影减除 + `IoU < 0.15` + `K<=3` | 白化域 Matching Pursuit + 各向异性硬壳重叠 `< 0.15` + `ΔBIC > 0` + 幅度钳制 | 残差提名后**回原始 ROI 联合双分量非负拟合** + 孤立/双叶单体 `P99(ΔRSS)` 门限 + `K<=4` / `CrowdedUnresolved` | **采用 C 联合拟合 + B 硬壳/ΔBIC 门控**：双峰场景强制**联合拟合**消贪心偏移，`k=3..4` 逐粒加入重拟合；叠加硬壳重叠 `<0.15` 与单体 `P99(ΔRSS)` / `ΔBIC` 门限 |
| **Stage 2C 小颗粒补充与膜处理** | 膜壳层 `[3,22] nm`（硬挖 `<3 nm` 膜芯）+ 楔感知 XY/Z Hessian | `S_bio ∪ S_resid \ E`（上限 `15%`）+ **楔卷积 LoG 核** + 极性反转 FDR + 半体一致 | **先拟局部膜法向 1D 层状背景减除**（保住贴膜 0–5 nm 复合物！）+ 明确 `coverage_fraction` 预算（默认 5–15%） | **采用 C 的 1D 膜法向减除（不硬砍贴膜复合物）+ B 的楔卷积 LoG 核、Hessian 平板否决与半体一致 + 明确 ROI 覆盖率分母** |
| **`bin1` 流式 I/O** | 顺序 Z-Slab + 稀疏包围盒快路径 | 禁 `mmap`；`pread` + `512×512×64` `ChunkLru` (1.5 GB) + Z/Morton + HDD 自动切顺序扫描 | `read_at`/`seek_read` + 行段合并 + 双缓冲 `≤512 MiB` + 统一 RAM/VRAM 账本（兼容 unified memory） | **融合统一 `RoiStream`**：严禁 `mmap`；`read_exact_at` + Z-slab/Morton；按覆盖率与实测盘延迟自动在“行合并 ChunkLRU”与“顺序 Z-Slab”切换；统一内存账本 |
| **交接协议与 MCP 接入** | 扩展 `TMVSEED1` + `TMS-1` 原语 | 视 `seeds.rs` 定 `MSPV` 或旁车；MCP 3 工具 | **冻结 `TMVSEED1` 40B ABI** + 旁车 `decisions.ndjson` 哈希绑定；预锁 STA half-split 防模板偏置 | **采用 C 的 40B ABI 冻结 + 旁车绑定 + STA 低通初始化防偏置；MCP 严守 `≤2800` token 上限（零新增顶层工具，走 `tmv_op` + `TMS-1`）** |

---

## 2. 合并后系统整体架构（Merged Architecture v1）

### 2.1 三条核心架构公理
1. **双域职责隔离与编译期 Raw 防火墙（Party A/B/C 共识）**：
   - `bin2`（或 `bin4`）OctaWedge/IcoSym 仅担任 **Coordinate & Footprint Proposer（`PickVolRef`）**，输出纯几何提案，**零体素进入 Stage 2 裁决、`card.mrc` 或 STA 半图**。
   - Stage 2 所有内核入口仅接受经宿主验签的 **`RawVolRef` / `RawSeriesRef`**（复用 `agy/denoised-picking@d65ad25` 的私有构造器防火墙）。
2. **三层独立科学断言（Party C）**：
   - 严格区分 **① `RawMorphologySupported`**（实测 raw 中存在三维紧致物体）、**② `IdentityVerified`**（实测实频带高频结构与指定模板匹配且通过诱饵/手性检验）、**③ `StaEvidence`**（具备完整未降噪 raw 卷/倾转栈且按非重叠空间组预锁金标准 half-split、由共同低通带初始化 STA，严禁将高频模板拟合姿态锁死为真值注入 FSC）。
3. **单一流式算子内核与有效带宽降维（Party B）**：
   - `bin1` 的价值在于 **Raw 物理域 + 实测高频带**，而非盲目在 `2 Å/px` 上跑 `256³` FFT。2A/2B/2C 共用同一 **`RoiStream`**（有界 `pread` 读盘）与同一 **`RoiKernel`**（在每个 ROI 上按 `apix_eff = min(apix_fine_needed, d_hi / 2.5)` 无混叠 Fourier-crop，使核糖体验证固定在 `64³–96³`，仅 `6–14 nm` 小目标保留原生 `bin1` 采样）。

### 2.2 端到端数据流
```mermaid
flowchart TB
    IN[".tomo.json / CLI / Desktop / MCP<br/>(bin4?, bin2_ow?, bin2_raw?, bin1_raw?, labels?, series?)"]
    IN --> PLAN["multiscale::plan::resolve()<br/>发现可用层级 + Look.offset半体素适配 + 8x粗3D-CC验签"]
    PLAN --> EX["sta::exclusion::build() (d65ad25 Tier-0)<br/>永远在 RawCompanion 计算 gold / blank / border"]

    PLAN --> S1["Stage 1: Propose (RAM内, bin2_ow / fallback)<br/>Mode A: search_gpu(低通40Å, 10–20°, top-3 rot_hints)<br/>Mode B: 多尺度局部方差归一化LoG (D=6..48nm)<br/>Mode C: 与 Bio-ROI 壳层/走廊求交<br/>轻去重 <0.35D 保留邻峰与肩峰 + 分层 NullSet"]
    EX --> S1

    S1 -->|"ProposalSet(PhysNm) + NullSet"| IO["RoiStream (禁mmap, read_exact_at)<br/>Z-slab分桶 → XY Morton排序<br/>稀疏ChunkLRU / 稠密或HDD自动切顺序Z-Slab<br/>统一内存账本: 桌面<=3.5GB / 服务器<=8GB"]

    IO --> K2A["Stage 2A: RoiKernel — Raw 3D-CTF 局部验证<br/>金标ROI中性化 → Fourier-crop(d_hi/2.5) → 实测传递H_p(k)/C_z × 局部白化<br/>两轮局部SO(3)锥剪枝 → 分层匹配Null + 保谱随机相位诱饵 (+手性Δ_mirror)<br/>无模板走: BootstrapRef(Raw切块) → HalfCorr → RawMorphologySupported"]
    K2A -->|"主验证通过 + geometry_drift 自检"| K2B["Stage 2B: 拥挤集群拆粘连 (触发式)<br/>相邻峰/长轴>1.35D/残差峰触发<br/>残差提名 → 回原始ROI联合非负拟合(k=2..4)<br/>硬壳重叠<0.15 + 单体P99(ΔRSS)/ΔBIC 门控"]
    K2B -->|"大颗粒软占据掩膜"| K2C["Stage 2C: 6–14nm 小颗粒定向补充 (触发式)<br/>受限覆盖预算(默认<=10%有效体素)<br/>膜区先做1D法向层状背景减除 → 楔卷积LoG + 局部MAD<br/>Hessian平板否决 + 极性反转/负区校准 (+半体一致)"]

    K2A & K2B & K2C --> OUT["物理坐标全局硬壳NMS + 确定性决胜<br/>→ TMVSEED1 (保持40B ABI) + decisions.ndjson + particles.csv<br/>→ TMVSCOR1 (桌面零IPC滑条) + picks.report.json (分层漏斗)"]
    OUT --> STA["Gold-Standard STA (仅RawVolRef/RawSeriesRef, 共同低通初始化)"]
```

---

## 3. 详细技术契约与核心算法

### 3.1 坐标、对齐与降级矩阵（`plan.rs` + `geom.rs`）
1. **统一右手系物理坐标 `PhysNm([f64; 3])`**（复用 `autoseg/pyramid.rs`）：
   - 读入 MRC 时统一按 `MAPC/MAPR/MAPS` 规范轴序；设体素外角原点为 $\mathbf{o}$、尺度/方向矩阵为 $A$：
     $$\mathbf{p}_{\text{nm}} = \mathbf{o}_c + A_c(\mathbf{i}_c + \tfrac{1}{2}), \qquad \mathbf{i}_f = A_f^{-1}(\mathbf{p}_{\text{nm}} - \mathbf{o}_f) - \tfrac{1}{2}$$
   - **关键兼容修正（Party C 查实）**：现有 `9088430` 的 `sta::project::to_raw` 将 `Look.offset` 应用于**体素中心索引**（`i_raw = s * i_look + offset_center`）。适配器在构建 `LevelGeom` 时必须换算为外角偏移：
     $$\text{offset\_corner}_k = \text{Look.offset}_k - \frac{s_k - 1}{2}$$
     保证与既有 `.tomo.json` 零漂移无缝衔接，且复合变换只应用一次。奇数维度整数 `box_bin` 仅截正端 `crop_end_vox = n % k`，不平移原点。
2. **双层几何错配防线**：
   - **绑定前硬门（复用 `d65ad25`）**：跨文件对重叠区做 8× 粗分箱归一化 3D CC，须同时通过三道门：各轴偏移 `≤ 1` coarse voxel、`peak_z >= 5.0`、`peak_r >= 0.15`。离散 `.labels.tif` 通过其父密度绑定与网格摘要校验（绝不拿标签图直接与密度做 CC）。
   - **运行后亚体素自检（Party B）**：对 Stage 2A 接受的全部颗粒统计 $\Delta\mathbf{t} = \mathbf{p}_{\text{fine}} - \mathbf{p}_{\text{coarse}}$；若任一轴 $|\text{median}(\Delta t_k)| > 0.35\cdot a_{\text{coarse},k}$ 且同号率 `> 80%`，在 `picks.report.json` 写入 `geometry_drift_fail = true` 并发出强告警 `E_GEOMETRY_DRIFT`（CI 中视为硬失败）。
3. **优雅降级矩阵**：
   - `bin2_ow + bin1_raw(3D-CTF)` → `FullPyramid`（全链路 1 + 2A + 2B + 2C）。
   - `bin4_ow + bin2_raw` → `MidPyramid`（`4→2`，验证上限钳至 `max(2.5·apix_bin2, d_ctf)`，2C 仅限 `D >= 10 nm`）。
   - `bin2_ow + bin2_raw` → `SameBinDualDomain`（`s = 1`，跨密度域去幻觉/拆粘连，报告注明无采样升级）。
   - 仅 `bin1_raw`（无去楔体）→ `RawSelfPyramid`（流式 2×/4× box-bin 生成粗提案，再回 `bin1_raw` 精验/拆粘连/补搜）。
   - 仅增强图（无任何 Raw）→ `ProposalOnlyNoRaw`（输出 `Bin2Fallback` 与复核图，**硬禁止**构造 `StaEvidence` 或进入 `card.mrc`/STA）。
   - 裸 `.mrc`（无 `.tomo.json`、无显式 `--multiscale`）→ `LegacySingleScale`（与现状逐位兼容）。
   - 未相位翻转的 `Wbp` Raw → 按实测离焦自动限带 $d_{\text{hi}} \leftarrow \max(d_{\text{hi}}, 1.1\sqrt{\lambda\,\Delta f_{\max}})$，写入 `band_limited_by_ctf = true`，防止 CTF 倒相误杀真颗粒。

### 3.2 Stage 1：高召回多尺度提案（`propose.rs`）
1. **Mode A（`--template` / `--marks`）**：
   - 按目标直径 $D$ 自动选提案层（优先使 $D / a_p \in [10, 18]$ 且 $a_p \ge a_{\text{fine}}$，大核糖体落在 `bin2` 或重采样至 `~10–15 Å/px`），模板低通至 $d_{\text{lo},p} = \max(40\text{ Å}, 4 a_p)$，角步长 $\Delta\theta_p = \text{clamp}(57.3^\circ d_{\text{lo},p}/D,\, 10^\circ,\, 20^\circ)$，按对称性去重。
   - OctaWedge 提案体上复用 `d65ad25`（Tier-0 raw 掩膜 + 干净块 Tikhonov 白化 + per-tile 去均值）；宽松阈值 $z_{\text{coarse}} \ge 3.5$（并按每 tomogram 物理体积保底配额防极低对比度卷漏提案，彻底删除全局 `MOST_KEPT = 3000`）。
   - 每个峰保留 **top-3 互距 `> 30°` 的 `rot_hints`**。
   - **轻度一阶去重（Party C）**：Stage 1 只合并中心距 `< 0.35 D` 的重复响应，完整保留 `[0.55 D, 1.35 D]` 的相邻峰和肩峰，并记录 FWHM 主轴跨度供 Stage 2B 触发使用。
2. **Mode B（`--auto` / `cards` / `autoseg::particles` 统一入口 `propose_blobs`）**：
   - 物理尺度阶梯 $D_i \in \{6, 8, 10, 14, 18, 22, 28, 36, 48\}\text{ nm}$，每个 $D_i$ 仅在满足 $D_i / a \ge 8$ 的层计算；尺度归一化 LoG（$\sigma_i = D_i / (2\sqrt{3})$）配合**局部方差归一化**（积分图窗口 $W = 4 D_i$，噪声地板 $\epsilon_{\text{floor}} = 0.25 \cdot \text{MAD}_{\text{ok}}$，彻底解决 `Nav34` 高对比度胞质压死微绒毛内部的问题）。
   - `cards` 流程：**用 Stage 1 选出的坐标 100% 回到 `RawVolRef` 切块**做初始类平均生成纯 raw `card.mrc`，再按需无缝转入 Stage 2A/2B！
3. **Mode C（生物 ROI 引导）**：
   - 接收 `.labels.tif` 或 `TMS-1` 产出的有符号距离场/壳层/走廊，限制提案中心可行域，相关核仍读取边界外真实像素。
4. **分层 `NullSet` 生成**：
   - 按 `TS × D档 × ROI类型` 分层，每层生成 $N_{\text{null}} = \max(256, \min(1024, N_{\text{prop}}/4))$ 个确定性空位置（种子 `SHA256(selection_digest || source_id || "null")`），避开 Tier-0 掩膜且距任意提案 `≥ 1.5 D`，尽量匹配提案的局部方差/距膜距离分层。

### 3.3 Stage 2A：Raw 3D-CTF 局部高频验真（`verify.rs` + `weights.rs` + `kernel.rs`）
1. **ROI 构造与 Fourier-Crop 降维**：
   - 取边长 $\ge \max(2D + 2r_s, 1.8D + 2r_s)$ 的原始 raw 块（$r_s = \text{clamp}(0.2 D, 3.0, 6.0)\text{ nm}$）；
   - **金标中性化（Party B）**：将落入 ROI 内的 Tier-0 金标体素替换为局部均值 + 同方差确定性噪声，杜绝金标高频振铃污染邻近颗粒验证带；
   - **无混叠 Fourier-Crop**：对 `bin1` ROI 经 rFFT 裁切至有效体素 $a_{\text{eff}} = \max(a_{\text{fine}},\, d_{\text{hi}} / 2.5)$、盒长 $n_{\text{eff}} \in \{48, 64, 96\}$（80S 核糖体在 `d_hi = 14 Å` 时 $n_{\text{eff}} = 64\text{–}96$，计算量降低 8–16×；`6–14 nm` 小目标自动保持原生 `bin1`）。
2. **实测传递算子 $H_p(\mathbf{k})$ 与局部白化**：
   - 验证带通 $B(|\mathbf{k}|)$：默认 $[1/60,\, 1/d_{\text{hi}}]\text{ Å}^{-1}$（中大颗粒 $d_{\text{lo}} = \min(60\text{ Å}, D/3)$，$d_{\text{hi}} = \max(12\text{–}14\text{ Å}, 2.5 a_{\text{fine}}, d_{\text{ctf}})$，余弦平滑边缘；若有效频带为空则报 `InsufficientBand`）；
   - 实测楔与传递 $H_p(\mathbf{k})$：有 `.tomo.json` 倾转几何与对齐时，汇总实际使用倾角的切片核权重得 $M(\mathbf{k}) = \mathbb{1}[\sum_j |g_j(\mathbf{k})| > \varepsilon]$，乘以剂量权重及该颗粒 Z 高度（按 `20 nm` 量化缓存）的倾角平均 CTF 包络 $C_z(|\mathbf{k}|)$（已 3D-CTF 翻相取 `|CTF|`，未翻相取 signed CTF 或限带）；无 `series` 元数据时退化为单轴二值楔 $M(\mathbf{k})$ 与 $C_z \equiv 1$；
   - 局部噪声谱 $P(\mathbf{k})$：按 `(|k| 壳层, 仰角 4 档)` 在当前 Z-Slab 的 `NullSet` ROI 上取**中位数**（抗拥挤区信号污染；样本 `< 64` 时合并相邻 slab），加 Tikhonov 正则 $\lambda = 0.05 \cdot \text{median}(P_{\text{band}})$：
     $$W(\mathbf{k}) = \frac{B(\mathbf{k}) M(\mathbf{k})}{\sqrt{P(\mathbf{k}) + \lambda}}, \qquad s(R,\mathbf{t}) = \frac{\Re\langle W\hat{Y},\; W H_p \hat{T}_R e^{-2\pi i\mathbf{k}\cdot\mathbf{t}}\rangle}{\|W H_p \hat{T}_R\|\,\sigma_{\text{mask}}(\mathbf{t})}$$
     其中 $\sigma_{\text{mask}}(\mathbf{t})$ 为球形软掩膜下的 Roseman 局部标准差（每 ROI 仅多 2 次 FFT）。
3. **两轮局部 SO(3) 锥剪枝搜索（Party B）**：
   - **第一轮**：以 Stage 1 的 top-3 `rot_hints` 为中心，在半角 $1.0\,\Delta\theta_p$ 内按 `6°` 步长搜索（约 120–180 个旋转）；若 $z_1 < \tau - 3.0$ 直接拒绝，若三者都落在边界区间 `[\tau - 1.5, \tau)` 且占总候选 `< 10%`，追加一次 `12°` 全球面兜底防粗姿态伪对称误导；
   - **第二轮**：仅对 $z_1 \ge \tau - 1.5$ 的幸存者，在最优姿态 `±6°` 内按 $\Delta\theta_2 = \text{clamp}(57.3^\circ d_{\text{hi}}/D,\, 2.5^\circ,\, 5^\circ)$ 精修（~33 个旋转），并对 `|t| ≤ r_s` 内峰顶做 3×3×3 二次多项式亚体素拟合（要求 Hessian 负定且远离窗边界）。
4. **双零假设统计校准与手性辅门（融合 Party B + C）**：
   - **分层匹配背景 Null**：`NullSet` 走完全相同的两轮最大化搜索，截去顶部 10%（防漏挑真颗粒污染，若 NullSet 通过率 `> 5%` 则记 `null_contaminated` 并自动回灌为提案），用稳健中位数/MAD 与 Gumbel 拟合计算经验尾概率与 BH-FDR（默认 `q <= 0.05`）；
   - **原位保谱随机相位诱饵（通用主门）**：在同一候选位置 $\mathbf{p}_1$ 用保谱随机相位模板跑相同搜索，验证靶标/诱饵 FDP 上界 `≤ 5%`，拦截非特异高密团块；
   - **手性镜像辅门（条件启用）**：仅当 $d_{\text{hi}} \le 20\text{ Å}$ 且模板经预检确认为手性结构（验证带内镜像模板自相关 `< 0.85`）时，额外计算 $\Delta_{\text{mirror}} = s_{\max} - s_{\text{mirror}} \ge 1.0\,\beta$，一键拦下金珠残影与 OctaWedge 幻觉。
5. **无模板模式（Mode B）的三阶证据阶梯**：
   - **Tier 1 (`BootstrapRef`)**：`cards` 从 `RawVolRef` 切块做高分 top-15% 类平均模板，带限安全钳在 `max(25 Å, even/odd FSC=0.5)`，走上述模板 2A；
   - **Tier 2 (`HalfCorr`)**：无模板但磁盘存在独立 movie-frame `even/odd` Raw 半体时，在球掩膜内算带通白化后的半体互相关（完全无参考偏置！）；
   - **Tier 3 (`RawMorphologySupported`)**：既无模板也无半体时，在原始 ROI 内对比“局部背景平面/膜片”与“背景 + 紧致体（过 $H_p$）”的残差改善 + 楔内带通能量（由 NullSet 校准），`identity_score = null`，严禁宣称分子身份。

### 3.4 Stage 2B：拥挤集群联合拆粘连（`deblend.rs`）
- **精准触发条件**（孤立且无次峰颗粒 100% 跳过，零额外开销）：
  - Stage 1 相邻提案间距落入 `[0.35 D, 1.35 D]`（归入同一连通集群 ROI），**或** 粗峰主轴跨度 `> 1.35 D` / 体积比 `V_blob / V_D >= 1.6`，**或** 2A 单体拟合残差图上出现 `z_res >= 3.0` 的次峰。
- **残差提名 + 原始 ROI 联合非负拟合（Party C + B 融合）**：
  1. 簇 ROI 取并集包围盒加 `0.5 D`（Fourier-crop 后边长 `≤ 192`）；
  2. 先拟合最佳单体 $(R_1, \mathbf{t}_1, a_1)$，在白化残差 $r_1 = X_w - a_1 \text{shift}(T_w(R_1), \mathbf{t}_1)$ 中寻找次峰 $(R_2, \mathbf{t}_2)$；
  3. **回原始 ROI $X_w$ 对两个非负幅值与局部微移 $(a_1, a_2 \ge 0, \mathbf{t}_1, \mathbf{t}_2)$ 做联合最小二乘精修**（彻底消除贪心顺序减除在紧密接触双颗粒上的中心偏移！）；
  4. 超过 2 颗的致密簇逐粒追加并重做联合拟合，单簇预算上限 `K_max = 4`（超限残峰标 `CrowdedUnresolved` 供复核）；
- **四重防过拆分铁律**：
  1. **各向异性硬壳非重叠**：二值化定向模板硬壳（90% 质量等值面）体积重叠率 `< 0.15`，且中心距 `≥ 0.72 D_min`；
  2. **幅度合理性钳制**：每个分量幅值落在孤立已验证颗粒中位幅值的 `[0.45, 1.6]×` 内；
  3. **单体零分布与 BIC 双门槛**：留出残差改善 $\Delta = \text{RSS}_1 - \text{RSS}_2$ 须同时满足 $\Delta\text{BIC} > 0$（扣 7 自由度/粒）且高于同尺度孤立/双叶单体经同一过程所得的 `P99(Δ)`，同时每个子颗粒均须独立通过 2A 证据门；
  4. **无模板降级**：在 raw ROI 上用楔卷积 LoG 分水岭，要求鞍点/低峰比 `≤ 0.70` 且峰距 `≥ 0.85 D`（标 `BlobSplit`）。
- **原子提交与 Half-Split 锁**：同一集群的父项与子项共享 `group_id`；进入 STA 时，重叠 ROI 及其全部拆分子粒**强制锁定在同一金标准 half**！

### 3.5 Stage 2C：`6–14 nm` 小颗粒受限补充（`supplement.rs`）
- **激活门限**：仅当请求目标含 `D <= 14 nm`（Mode C 或显式 `--supplement 6:14`）且 `evidence.apix <= D / 8` 时运行；对大颗粒核糖体任务默认关闭。
- **有界覆盖域与显式分母（Party C）**：
  - 候选域 `ROI_2c = (S_bio ∪ S_resid) \ E`：
    - `S_bio`：用户/MCP 指定的膜侧壳层（如 `[0, 25] nm`，支持分侧）或细丝走廊（`±20 nm`）；
    - `S_resid`（无标签时）：由 Stage 1 划出的高局部方差残差块（**绝不把大颗粒外整幅胞质自动当 ROI**）；
    - `E`：Tier-0 金标（含实测晕圈硬膨胀 4 nm）、无效边界、已确认大颗粒软占据区（`0.65 D_large`）。
  - 覆盖预算上限默认 `10%` 有效体素（`--supplement-roi-frac`，优先保 `S_bio`），并在报告中**显式区分“ROI 覆盖率、补搜区召回率、全图召回率”**。
- **贴膜保护 + 楔卷积小目标检测（融合 Party B + C）**：
  1. **膜法向 1D 层状背景减除（Party C）**：在膜壳层 tile 内，先沿局部膜法向距离 $d$ 拟合 1D 平均双层膜轮廓 $b(d)$ 并从 raw 中减去，**既消除 4–5 nm 脂质双层假峰，又完整保留紧贴膜面（`0–5 nm`）的真实跨膜/膜结合复合物！**
  2. **楔卷积 LoG 匹配滤波（Party B）**：对 $D_i \in \{6, 8, 10.5, 14\}\text{ nm}$ 用核 $K_i(\mathbf{k}) = \text{LoG}_{\sigma_i}(\mathbf{k})\cdot M(\mathbf{k})\cdot B(\mathbf{k})/\sqrt{P+\lambda}$（天然容许缺失楔 Z 拉长）配合窗口 `5 D_i` 局部标准差归一化；若为 Mode A 小模板则复用同一 `RoiKernel` 做受限搜索。
  3. **三重假阳性控制**：Hessian 平板度否决（`|λ₂|/|λ₁| < 0.35` 拒绝膜褶皱）+ 金标密度尖峰硬否决 + **独立膜折点/丝交叉/空区负对照叠加极性反转 FDR（`≤ 0.10`）**；存在 `even/odd` 半体时追加半体一致性要求（两半各过 $\tau/\sqrt{2}$ 且峰距 `< 0.3 D`）。

---

## 4. 有界内存流式执行、交接协议与可复现事务

### 4.1 `RoiStream` 与统一内存账本（`roi_stream.rs` + `kernel.rs`）
- **严禁对 `bin1` 使用 `mmap`**：统一使用 `FileExt::read_exact_at`（Unix 循环补齐短读）/ `seek_read`（Windows），Linux 设 `POSIX_FADV_RANDOM`（稀疏模式）或 `POSIX_FADV_SEQUENTIAL`（顺序 slab 模式），macOS 设 `F_RDAHEAD`。校验 MRC endian/mode/轴序/`NSYMBT`/`u64` 偏移防越界。
- **自适应双模式读盘**：
  - 所有请求（proposals + NullSet + 2C tiles）按 Z-slab 分桶、桶内 XY Morton 排序；
  - 稀疏覆盖（slab 填充 `< 20%` 且实测读延迟 p95 `≤ 150 ms`）：使用合并行段读入 `ChunkLru`（chunk 尺寸 `512×512×64`，上限 `1.0–1.5 GB`）；
  - 稠密覆盖（`≥ 20%`）或 HDD/NAS 抖动（p95 `> 150 ms`）：自动切换为纯顺序 Z-Slab 双缓冲扫描（上限 `<= 1.0–1.5 GB`）。
- **统一 RAM / VRAM 预算账本（兼容 Apple Unified Memory）**：
  - 桌面 host 软限 `3.5 GB`、独显 VRAM 软限 `5.5 GB`（Apple Silicon 统一内存用同一总账本约束 `<= 4.0 GB` 增量）；
  - GPU 批调度（Burn/CubeCL）：按 `(n_eff, band, C_z_bin)` 组批，预留输入 + rFFT + 旋转模板缓存 + workspace 全部字节；OOM 时自动批大小减半重试一次，仍不足则无缝退化 Rayon CPU 参考实现（容差 `< 1e-4`）。
- **确定性与事务落盘**：
  - 逐粒 RNG 种子由 `(run_seed, source_id, proposal_id, test_id)` 派生；同分决胜 `(source_id, z, y, x, rot_idx)`；
  - 大规模多卷运行在 `<out>/multiscale/` 下按 slab 原子写入校验分片（临时文件 `sync_all -> rename`），支持中断续跑；绝不通过偷工减料漏算 NullSet 伪造加速。

### 4.2 零破坏交接协议（`TMVSEED1` + `decisions.ndjson` + `TMVSCOR1` + MCP）
1. **严格冻结 `TMVSEED1` 40 字节固定记录 ABI（Party C）**：
   - 坐标统一采用 `evidence` 层体素约定（`CornerHalf`），保留既有二进制结构与校验；无方向球形颗粒清除 `oriented`/`polar_cone` 标志。
   - 完整多尺度溯源（`scale_origin ∈ {Bin2Verified, Bin1Deblended, Bin1SmallSupplement, Bin2Fallback}`、`evidence_kind`、Euler 四元数、`z_coarse`、`z_fine`、`delta_mirror`、`verify_band_hi_A`、`group_id`、`parent_id`、`reject_reason`）写入旁车 **`decisions.ndjson`**，并以 `(source_idx, unit_id, patch_id)` 与 `TMVSEED1` / `particles.csv` 一一关联，同时将旁车相对路径与 SHA-256 写入 `TMVSEED1` 头 `producer` 字段与 `picks.report.json`。
2. **防模板挑选偏置的 STA 交接守卫（Party B + C）**：
   - 在 `picks.report.json` 与 `decisions.ndjson` 中显式记录 `verify_band_hi_A`；下游金标准 STA 精修必须从共同低通带 `max(40 Å, 2 * verify_band_hi_A)` 初始化，严禁把共享高频模板拟合出的精细姿态当作锁定真值直接合成 FSC 半图！
3. **`TMVSCOR1` 与 Desktop UI**：
   - `TMVSCOR1` 继续驱动 60 fps 零 IPC 阈值滑条（主分数列切为校准后的 `z_fine`），详情与拒收审计按 `patch_id` 从 `decisions.ndjson` 索引按需读取。
4. **CLI 与 MCP（严守 `standard ≤ 2,800` token 上限）**：
   - CLI：`tmv sta --multiscale auto|off|require [--proposal-look P] [--fine-raw F] [--verify-band 60:14] [--fdr 0.05] [--deblend auto|off] [--supplement off|roi|6:14] [--bio-roi <labels.tif>] [--ms-ram-gb 4] [--ms-vram-gb 6]` + `tmv pick plan <input>`；
   - MCP：**零新增顶层 MCP 工具**！复用到现有 `tmv_op` 动作表（`pick.plan`、`pick.multiscale`）以及 `TMS-1` 脚本沙盒原语 `sta.multiscale_pick(...)`，确保 `all_profiles_pass_strict_closed_schema_and_token_ceilings` 100% 绿灯。

---

## 5. 分阶段实现路线与量化消融门槛

### 5.1 Rust 模块布局（`src-tauri/src/sta/multiscale/`）
- 前置步骤：合并 `agy/denoised-picking`（`d65ad25`）进入主分支，直接复用 `sta::input`、`sta::exclusion`、Tikhonov 白化与 `picks.report.json`。
- 新增模块：`mod.rs`、`plan.rs`、`geom.rs`、`propose.rs`、`roi_stream.rs`、`weights.rs`、`kernel.rs`、`verify.rs`、`deblend.rs`、`supplement.rs`、`null.rs`、`export.rs`（目标 P0+P1+P2 总量 ~2,800–4,200 行核心 Rust，避免过度工程化）。

### 5.2 分阶段退出门槛（P0 → P3）
| 阶段 | 核心交付 | 硬性退出门槛 |
| :---: | :--- | :--- |
| **P0** | 合并 `d65ad25`；`plan` + `geom`（含 `Look.offset` 适配）+ `RoiStream` + `geometry_drift` 自检 + 合成 phantom 生成器 | 奇数维/非零原点/轴置换往返 `< 10⁻⁵ vox`；错配 8× CC 必拒；50 GB 合成 `bin1` 取 5,000 ROI 时额外 RSS `≤ 3.5 GB`；裸 MRC `--multiscale off` 与旧基线逐位回归 |
| **P1 (MVP)** | Mode A/B Stage 1 + CPU/GPU `RoiKernel` 2A 验证 + 分层 Null/保谱诱饵/条件手性门 + `TMVSEED1`/`decisions.ndjson`/`picks.report.json` | 合成 28 nm 假体纯楔内幻觉误收 `≤ 5%`、真召回 `≥ 95%`；CPU 与直接傅里叶求和误差 `< 10⁻⁴`；EMPIAR-10045 `TS_08/09` 召回不降且拒绝集 Raw 子平均**无清晰颗粒结构**（Party B 拒绝集审计门！） |
| **P2** | Stage 2B 联合拆粘连 + Mode B 证据阶梯（`BootstrapRef`/`HalfCorr`）+ `cards` 纯 Raw 切块改造 | 15×20 nm 细长/双叶单体过拆率 `≤ 2%`；1.05D 接触对双中心同时命中率提升 `≥ 15%`；EMPIAR-10988 有效颗粒数与 STA FSC 均严优或持平更优 |
| **P3** | Stage 2C 膜法向 1D 减除 + 楔卷积小目标补充 + `autoseg::particles` / `TMVSCOR1` / `TMS-1` 接入 + 冷盘基准 | 8/14 nm 膜壳合成假体 ROI 召回提升 `≥ 15%`、膜双层/纯噪声 `0 FP`；`Nav42/34` 胞质/微绒毛过检比 `≤ 1.3×`；全量 `T₂/T₁` 中位 `≤ 1.5`、P95 `≤ 2.5` |

### 5.3 消融矩阵（固定 Raw STA 精修参数，对比 `S0 / S1 / S2(raw-coarse) / S2(ow-coarse) / S3 / S4`）
- **S0**：现行单尺度 Raw 基线
- **S1**：仅 `bin2` OctaWedge（含 `d65ad25` 修复，无 `bin1` Stage 2）
- **S2-raw**：`bin2` Raw 粗提案 + Stage 2A（分离出“OctaWedge 相比 Raw 粗提案的净贡献”）
- **S2-ow**：`bin2` OctaWedge 粗提案 + Stage 2A（`bin1` Raw 高频验真）
- **S3**：`S2-ow` + Stage 2B（`bin1` 联合拆粘连）
- **S4**：`S3` + Stage 2C（`bin1` 受限 Bio-ROI 小颗粒补充）

---

## 6. 主动暴露的开放风险（交由 Stage 3 三方盲审重点攻防）

1. **合并复杂度膨胀风险**：把 Party B 的两轮剪枝/手性/极性反转/ChunkLRU 与 Party C 的逐倾角 `H_p(k)`/联合双分量非线性优化/分层匹配负对照/1D 膜法向减除全部合入 v1，是否会导致工程量失控或边界交互 Bug？哪些应该大胆裁剪或推迟到 P2/P3？
2. **Stage 2B 联合拟合的自由度与计算瓶颈**：在白化频域做双粒子 `(R1, t1, a1, R2, t2, a2)` 联合优化，如果旋转也联合优化会爆炸，若只固定 `(R1, R2)` 联合优化 `(a1, a2, t1, t2)` 在紧密接触双峰上是否足够？以及“同尺度孤立/双叶单体 `P99(ΔRSS)`”在真实未知样本上如何无监督标定（避免循环依赖）？
3. **`cards()` / 无模板 Mode B 在 `bin2_ow` 上的“鸡生蛋”问题**：如果用户在无模板模式下直接跑 `tmv sta --auto`，`bin2_ow` 找出的 blob 在回 `RawVolRef` 切块建 `card.mrc` 时，28 nm 核糖体的初模通常只有 `25–35 Å` 分辨率，此时 Stage 2A 验证带 `[60→14 Å]` 根本没有高频信息——该怎么防止 2A 在无高分辨模板时把好颗粒全毙掉或退化成无意义计算？
4. **单轴楔 `M(k)` vs 逐倾角重建核 `H_p(k)` 的实现鸿沟**：现行 `tomo/auto.rs` 的 3D-CTF WBP 重建和 `sta/tilt.rs` 是否真能精确导出逐倾角 `g_j(k)`，还是用解析单轴倾角离散投影楔 + `C_z` 近似已足够且更稳健？
5. **`d65ad25` 合入兼容性**：`d65ad25` 是基于 `claude/wedge-quality-1796439082` 较早节点分叉出来的，直接合入 `eb5e64c` 是否存在与 `sta/seeds.rs` / `sta/selection` / `cli.rs` 的冲突风险，以及 `circled.rs` / `search_gpu.rs` 复用边界是否清晰？
