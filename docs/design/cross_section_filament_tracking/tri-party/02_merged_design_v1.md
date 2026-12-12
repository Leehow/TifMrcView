# Stage 2 综合架构设计 v1：切向正交截面持续性注意力追踪系统（`TmvXSec`）

> 本文由协调者（Party A）在完整盲审三方独立设计（Party A、Party B `claude-fable-5-2`、Party C `gpt-6.2-astra`）后收敛而成。所有关键设计决策均显式标注来源、否决的替代方案及依据，并将未完全消解的高风险假设留待 Stage 3 三方盲评压力测试。

---

## 1. 三方方案对比矩阵（收敛点 vs 核心分歧）

| 架构维度 | Party A | Party B (`claude-fable-5-2`) | Party C (`gpt-6.2-astra`) | 融合裁决（v1 选型） |
| :--- | :--- | :--- | :--- | :--- |
| **核心数学定位** | 双向 `min(F,B)` 调制 `E_k = D_k + β·α·(F+B)/2` | **只读观测场 `Z` 的序贯 Track-Before-Detect（Ville 超鞅界）**；`A` 仅缩门、不乘 `Z` | 固定 `Spot` 图上的无反馈前/后向 DP 排序；`A` 仅排序不改 `Z` | **采纳 B + C**：强制只读 `Z`（**INV-1**），杜绝任何 `A` 写回 `Z` |
| **切片坐标系 (Q1)** | Corridor（Bishop 管）+ 稀疏 3-View 两套路径 | **统一 `SweepChart` 图册**（A `BundleChart` + B `SeedChart` ±120 nm 续接 + Phase 2 C `ModeChart` 46 向直方图） | 随轴 chart + 固定三视图混合路由（`r·κ < 0.5`） | **采纳 B 统一图册 + C 曲率安全护栏**：单一引擎同时覆盖微绒毛束与 `DS-10002` 网状断头，避免 `54.7°` 三视图斜切退化 |
| **重采样插值** | 三线性 | **预滤波三次 B-Spline**（规避三线性方差摩尔纹）+ 逐 slab MAD | 三线性 + **严格全邻域边界有效掩膜**（禁补零造假点） | **采纳 B + C**：三次 B-Spline + 严格全支持域边界有效判定 |
| **截面 PSF 与双点拆峰 (Q2)** | 解析椭圆 DoG + Z 向二阶导裂峰 | 边缘化 **`Σ⊥ = PᵀΣP` + 2D FFT 实测校准**；轨迹平均 `Z̄` 后做定形状 1 vs 2 高斯 `ΔLLR` 拆峰 | 边缘化 **`BᵀHB`**；同像素集上加权残差 `E_1 - E_2` 竞争 0/1/2 模板 + 置信区间分离；不可分退回 `UnresolvedBundle` | **采纳 B + C**：沿轨平均后在同有效像素集做 `Σ⊥` 定形状 1 vs 2 竞争检验，未达门限诚实保留 `UnresolvedBundle` |
| **零假设与防假阳性 (Q3)** | 刚度样条投影 + `V_verify` 不交分块 + 侧向诱饵 | **Ville 超鞅理论界 `h_theory`**（含 `vif` 校正）+ **chart 级相位随机化 surrogate `h_surr`** + 原体素 `verified_z` | 独立开发 phase twins 全卷最大值检验 `M_b` + 原生 disjoint-block + 真实膜/金珠/cleft 负对照 | **三方互补闭环**：`h = max(h_theory, h_surr)` + 刚度样条回原生 `V_verify` disjoint-block + 同走廊侧向诱饵 + 锁定全卷 `null42/null34` 硬断言 |
| **密排 20 丝追踪防换号 (Q4)** | 阻尼 Kalman + Hungarian + RTS | **束共动相位配准**（`Δu, Δv` 钳制 `< 0.4 d_nn`，屏蔽膜）+ 保守 Hungarian tracklet + DAG min-cost flow + Page CUSUM 端点检验 | 常速白加速度 Kalman + 稀疏二部图 Hungarian（最多 4 联合假设前瞻 12 nm）+ **对称交叉歧义显式终止（零猜测连线）** | **采纳 B 共动配准 + Page 端点检验 + C 歧义显式终止**：可辨区绝不换号，对称不可辨交叉宁断勿猜 |
| **3D 回映射与去重融合 (Q5)** | 3D 管状 Hausdorff 去重 | RTS 平滑坐标回映射 + `union-find` 合并 + `PointProv::Coasted` | **保留单帧实测中心 `q_fit` 写 `Detected`**（不被平滑覆盖）+ **禁止传递聚类（非传递峰归属裁切）** | **采纳 C 实测坐标保护与非传递峰归属裁切 + B 增量融合与 `Coasted` 枚举** |

---

## 2. 融合架构总览与不变量契约

### 2.1 一句话架构核心
`TmvXSec` 是一个**零权重、纯物理、增量式、可关闭**的切向正交截面 Track-Before-Detect（TBD）候选生成与续接引擎：它把「连续多帧出现就加注意力」严格实现为**只读白化观测场 `Z` 上的序贯似然比检验（`S_n`）与双侧前瞻门控注意力（`A_k`）**，在统一 `SweepChart` 图册上解耦纵向 36 nm 半螺距积分与横向 2.5–3.5 nm 椭圆分离，并经原体素场 `V_verify` 独立复验后无损并入 `TrackGraphV2`。

### 2.2 五条不可违背的架构不变量
- **INV-1（只读观测铁律 — 来自 Party B & C）**：每个 chart 的截面匹配滤波响应栈 `Z[k, v, u]` 生成后**严格只读（`Arc` 不可变）**。持久注意力 `A_k` 仅调节下一帧搜索门 `G_k` 尺寸（`[3, 8]` 个 PSF 分辨元）、排序候选与判定滑行资格，**严禁乘回或加回 `Z`**。
- **INV-2（严格实测溯源与端点纯洁 — 来自 Party B & C）**：
  - 凡标为 `PointProv::Detected` 的 3D 坐标必须来自单帧实际拟合中心 `q_fit`（`X = γ(s) + u_fit û + v_fit v̂`），**严禁被 Kalman/RTS 预测平滑坐标覆盖**；
  - 凡无单帧实测支持、靠注意力滑行补全的点统一标为新增变体 `PointProv::Coasted`（向后兼容旧读取端），且轨道两端点必须是 `Detected`，内部任何 `Coasted` 段两侧必须各有 `≥ 36 nm` 连续 `Detected` 且禁穿膜/禁入 `Outside`；
  - `tmv dock` 与 `STA` 继续严格仅消费 `PointProv::Detected`。
- **INV-3（边界全支持域有效 — 来自 Party C）**：三次 B-Spline 采样模板及匹配滤波核的所有支持邻点必须全部落在有效体素内；越界像素置 `valid = false`，禁止补零，禁止在越界残缺核上拟合或起轨。
- **INV-4（非传递峰归属去重 — 来自 Party C）**：3D 融合禁止 `union-find` 传递聚类（防止密排束 `A~B~C` 链式粘连），只对解释同一密度峰的成对重叠区间做切分与择优保留。
- **INV-5（增量零破坏与零假设锁定 — 来自三方共识）**：`--filament-xsec off` 时输出与现有 `Classical v5.2 + Pillar 0/1/2` 逐字节一致；Phase 1–2 仅作增量补充/断头续接；`null42` 与 `null34` 在冻结默认参数下必须严格全卷 `0` 轨迹、`0` 标签体素。

### 2.3 端到端流水线与 Rust 模块划分

```text
Input 3D Volume V (apix_a) + rods.rs Pre-tanh Whitened DoG W_lin & V_verify + Pillar 0/2 Priors + v5.2 TrackGraphV2
  │
  ▼  [1. chart.rs — 统一 SweepChart 图册规划]
  ├── Type A BundleChart : Pillar 2 管腔(r∈[25,85]nm) 或 Pillar 0 bin4 高向列序包络((λ1-λ2)/(λ1+ε)>0.45)
  ├── Type B SeedChart   : 每条 v5.2 track (含 UnresolvedBundle) 两端沿切向各延 120 nm (半宽 12 nm)
  └── Type C ModeChart   : [Phase 2] 96 nm 稀疏活跃块 46 向半二十面体双峰直方图 (补充 v5.2 全漏单丝)
  │    └── 统一构造双反射无扭转 RMF (ê, û, v̂)，强制 κ·(half_w + apron) ≤ 0.5，超限自动切分
  │
  ▼  [2. resample.rs + psf.rs + observe.rs — 截面重采样与只读匹配观测]
  ├── 预滤波三次 B-Spline 沿 γ(s) 切取 δ = 6 nm (或细尺度 3–4 nm) 薄层均值 + 严格全邻域 valid 掩膜
  ├── 边缘化 PSF Σ⊥ = PᵀΣP，经沿 s 平均 2D 功率谱实测校准并钳制于解析值 [0.7, 1.5]×
  └── 零均值椭圆匹配滤波 + 逐层非膜区 MAD 归一 -> 只读 SlabStack Z[k, v, u] ~ N(0,1)|H0
  │
  ▼  [3. link.rs + score.rs + surrogate.rs — 共动配准、序贯 TBD 追踪与零假设标定]
  ├── 相邻 slab 屏蔽膜区后做相位相关共动配准 (Δu, Δv 钳制 < 0.4 d_nn)，扣除整束刚体漂移
  ├── 逐层 2D 斑点提峰 (r_nms = 6.5 nm, 2D Hessian dotness λ2/λ1 ≥ 0.35 拒膜弧)
  ├── 常速白加速度 Kalman + 马氏门控 (d² ≤ 9.21, 物理 ≤ 4.8 nm) + 稀疏二部图 Hungarian
  ├── 双向序贯 LLR S_n、36 nm 半螺距窗 W36、Page CUSUM 端点终止、对称交叉歧义显式终止
  ├── [Phase 2] 沿轨迹平均 Z̄ 上对同有效像素集做定形状 Σ⊥ 的 0/1/2 高斯竞争拆峰
  └── 同一追踪器跑 K=4 个 chart 相位随机化 surrogate -> h = max(h_theory(vif), 1.25·max S̃)
  │
  ▼  [4. fuse.rs — 3D 反投影、独立双检与非传递融合]
  ├── Detected 点用原始 q_fit 回映 3D；Coasted 点用 RTS 插值回映；建刚度平滑样条 Γ_smooth (R ≥ 25 nm)
  ├── 独立复验：在原生 V_verify 上验 disjoint-block verified_z ≥ 5.4/4.8 + 同走廊侧向诱饵对比
  ├── 4 nm 空间哈希非传递峰归属去重，与 v5.2 增量融合，残留长缺口交由 Pillar 1 bridge.rs 裁决
  └── 原子写入 TrackGraphV2 (schema_minor = 1) + 16-bit .labels.tif + 审计 sidecar
```

**代码落点**：`src-tauri/src/autoseg/xsec/{mod,chart,resample,psf,observe,surrogate,link,score,fuse,audit}.rs`。
**CLI**：`tmv autoseg --filament-xsec off|audit|additive`（默认 `off`；`audit` 仅导出截面电影与 kymograph 供人眼/Agent 质检，不改动分割输出）。
**MCP L3 扩展**：`xsec.charts.plan`、`xsec.chart.slab`（输出原始/Z/A 切片及 PNG 审计图）、`xsec.track.run`、`xsec.track.explain`（返回单丝逐点 `z[k], w36[k], S[k], gate[k], h` 可解释审计）、`xsec.null.audit`（参数修改前置零假设门禁）。

---

## 3. 核心算法与决策日志（逐项回应 Q1–Q5）

### 3.1 Q1：坐标系与统一 `SweepChart` 图册
- **决策**：采用 Party B 的三源统一 `SweepChart`（A `BundleChart` + B `SeedChart` 为 Phase 0–1 主力；C `ModeChart` 为 Phase 2 补全），结合 Party C 的曲率折叠检查与 Party A 的管腔半径门控（`r_lumen ∈ [25, 85] nm` 才建管状中心线，防止微绒毛基部汇入开阔胞质时中心线被拖歪）。
- **为何否决固定 `YZ/XZ/XY` 三视图作为主路径**：Party B 指出固定三视图在斜角 `54.7°` 时每步横移 `1.41 px/px`、截面点拉长 `1.7×`，直接破坏“连续切片同一位置出现”的物理前提；`SeedChart` 沿每条现有丝切向延伸 `±120 nm`（零斜切畸变），在 `DS-10002` 等各向同性网状样品上精准补齐断头，成本比全局三视图低一个量级。
- **RMF 与防折叠**：采用 Wang (2008) 双反射 Rotation-Minimizing Frame（`O(h⁴)` 低扭转），初始 `v̂_0` 对齐投影 Z 轴使缺失楔主轴贴合 `v` 方向；任意位置若 `κ(s)·(half_w + apron) > 0.5` 自动在曲率峰处切分为两个重叠 `36 nm` 的子 chart，避免同一世界体素在弯道内侧被二次采样产生重影。

### 3.2 Q2：截面观测、缺失楔建模与 11–13 nm 双点拆峰
- **线性输入源**：从 `rods.rs` 取 `3.5 * tanh(...)` 压缩**之前**的 3D 分块方向白化 DoG 场 `W_lin`（保持 H0 零均值高斯线性特性，同时自动继承 WBP/Wiener/dewedged 跨模态频谱归一化！）。
- **边缘化 PSF `Σ⊥`**：对沿 `ê` 的长管状目标，3D 缺失楔 PSF `Σ = diag(σ_xy², σ_xy², σ_z²)` 在法平面 `P = [û v̂]` 的投影协方差为 `Σ⊥ = PᵀΣP = σ_xy² I₂ + (σ_z² − σ_xy²) w wᵀ`（`w = Pᵀẑ`）。每个 chart 计算沿 `s` 平均的 2D 功率谱拟合实测 `Σ⊥`，并钳制在解析值的 `[0.7, 1.5]` 倍内以防 Wiener/dewedged 失配。
- **Slab 厚度与匹配滤波**：在 `δ = 6.0 nm`（约半个丝间距、`1/6` 螺旋半螺距；Phase 0 同时消融 `δ = 3.0 nm` vs `6.0 nm`）薄层内用预滤波三次 B-Spline 采样并平均（且强制全邻域 `valid = true`），与零均值椭圆模板 `g = G(σ_f² I + Σ⊥) − ring_mean`（`σ_f = 2.2 nm`）相关后逐层非膜区 `1.4826·MAD` 归一，得到只读 `Z_k(u, v) ~ N(0,1)|H0`。
- **11–13 nm 密排丝拆峰（Phase 2 深化，Phase 0 先验证单峰可分性）**：
  - 横向（垂直于缺失楔拉伸方向）`σ_short ≈ 2.8 nm`，单层即可分离；
  - 沿 Z 拉伸方向 `σ_long ≈ 5–6 nm` 逼近 Sparrow 极限，单层强拆易把单丝旁瓣拆出伪双丝。统一采用 **沿候选轨迹 `Detected` 段剪切平均得高 SNR `Z̄(u,v)` -> 在完全相同的有效像素集上用正则化背景逆协方差 `W_noise` 比较 0/1/2 个定形状 `Σ⊥` 高斯模型 -> 同时满足 `ΔLLR = (E_1 - E_2) ≥ h_split`（误分裂率 ≤ 1%）、两中心置信区间分离、分裂后两子轨各自通过 `S ≥ h`**；否则诚实输出 `UnresolvedBundle`。

### 3.3 Q3：持续性注意力数学与多层零幻觉保证
- **数学机理（采纳 Party B 超鞅证明）**：
  - 单步增量：`Y_k = Z_k(x_k) − τ`，其中 `x_k = argmax_{x ∈ G_k} Z_k(x)`，预测门 `G_k` 严格 `F_{k-1}`-可测且面积钳制在 `M ∈ [3, 8]` 个 PSF 分辨元内；
  - 累计对数似然比：`S_n = Σ_{k=b}^n Y_k`；
  - 36 nm 螺旋半螺距匹配窗：`W36_k = (1/√m) Σ_{|s_j - s_k| ≤ 18nm} Z_j(x_j)`（跨完整半螺距抹平 crossover 凹陷）；
  - 双侧前瞻注意力：`A_k(x) = σ((min(S→_{k-1}(x), S←_{k+1}(x)) − μ_0)/T)`（采纳 Party A 的 `min` 双侧约束取代 `S→ + S←` 求和，保证真端点处单侧跌零即刻压灭注意力、阻止越界滑行；且严格遵守 **INV-1**，只调节 `G_k` 与 coast 资格，绝不改写 `Z_k`！）。
  - **Ville 超鞅上界**：当 `τ > √(2 ln M)` 且取 `θ* = τ + √(τ² − 2 ln M)` 时，`e^{θ* S_n}` 为非负超鞅，故 `FWER ≤ N_birth · exp(-θ* h / vif)`，其中 `vif = 1 + 2 Σ_j r_j` 为实测 slab 间残余自相关方差膨胀因子（若 `|r_1| > 0.2` 自动增大 slab 步长或计入 `vif`）。典型参数 `M = 8, τ = 2.6, θ* = 4.21, α = 10⁻⁶ -> h_theory ≈ 7–10`（弱丝 `z̄ = 3.2` 需连续 ~70–100 nm 才能过关，强丝 ~48 nm 即可确认，完美复现人眼“连续多帧才确认”的物理直觉）。
- **四层纵深零幻觉防线**：
  1. **理论界 `h_theory`**（按实际 `N_birth` 与 `vif` 动态计算，永不写死常数）；
  2. **同追踪器 Surrogate 实测界 `h_surr`**：对每个 chart 的 `Z` 栈做 `K = 4` 次 3D FFT 相位随机化，**原样跑一遍共动配准+追踪器+选峰门控**，自动精确抵消极值选择偏差，取 `h = max(h_theory, min(1.25 · max S̃, 1.5 · h_theory))`（Phase 2 可选 2-pass 残差 surrogate 防强信号抬高 PSD）；
  3. **刚度样条回原生体素复验**：把轨道投影到 `R ≥ 25 nm` 刚度平滑样条 `Γ_smooth`（粉碎高频锯齿追噪），回到**未经重采样的原生 `V_verify`** 跑现有 disjoint-block `verified_z ≥ 5.4 / 4.8` + 同走廊 `K=6` 侧向诱饵对比（防真实细胞纹理/条纹/膜伪持续）；
  4. **锁定全卷零误报硬门控**：冻结二进制完整运行 `null42` 与 `null34` 断言 `n_single == 0 && pred_vox == 0`（严禁按文件名短路或用锁定集调参；Phase 0 先用 20 份独立开发 phase twins 验证 `max S ≤ 0.6h` 裕度）。

### 3.4 Q4：20 丝密排核心关联与身份保持
- **前置共动配准（Party B）**：对相邻 slab（屏蔽膜环）做 2D 相位相关，估计共享刚体平移 `(Δu, Δv)`（钳制 `< 0.4 d_nn ≈ 4.4 nm` 防六方晶格整格滑移；低置信回退零位移），扣除整束漂移后再进单丝分配。
- **状态与指派**：4 维常速白加速度 Kalman `x = [u, v, u̇, v̇]ᵀ`（`σ_κ = 1/(3 R_min) = 0.0133 nm⁻¹`，螺旋摆动 `≲ 1 nm` 并入观测噪声 `R`）；稀疏二部图门控 `d_M² ≤ 9.21` 且物理距离 `≤ 4.8 nm`（严格 `< 0.5 d_nn`），连通分量内带 birth/miss/death 虚节点做 Hungarian（节点容量=1，永不合并）。
- **歧义终止与端点截断（Party B + C）**：
  - 若两轨在 12 nm 窗口内融合为不可分辨单斑或前 2 个联合假设代价差小于门限，**显式终止旧 ID、后续可分处新建 ID**（宁断勿猜，绝不制造假 ID-switch）；
  - 端点采用 Page CUSUM `D_k = max(0, D_{k-1} + τ − Z_k(x̂_k))`，`D_k > h_end = 4.0` 或遇膜/`Outside` 立即终止，回裁末端所有 `Coasted` 点保证 **INV-2**；
  - 明确的同轴短缺口（`≤ 45 nm` 且无竞争邻丝歧义）交由既有 Pillar 1 `bridge.rs` 1-DOF 圆弧 + 侧向诱饵检验统一裁决，避免重复造第二套长桥接器！

### 3.5 Q5：3D 反投影、非传递融合与 Schema 演进
- `PointProv::Detected` 点（满足 `W36_k ≥ 3.0 && z_k ≥ 1.5`）严格采用单帧原始亚像素中心 `q_fit` 经完整仿射反变换写入 `points_nm / points_vox`；内部滑行点写入新增变体 `PointProv::Coasted`（`TrackGraphV2` 升至 `schema_minor = 1`，旧读取端用 `#[serde(other)]` 兜底，`tmv dock` 现有 `== Detected` 过滤零改动即安全）。
- 3D 空间 4 nm 哈希查找竞争轨，仅在**重叠 ≥ 20 nm、共同段 ≥ 70% 点距 < 3 nm、`|t_1·t_2| > 0.94` 且解释同一密度峰**时裁掉重复段（优先保留切面更正交 `|t·ê|` 更大且方差更小者），**严禁传递聚类**。
- 与 `v5.2` 增量融合：重合段保留 `v5.2` ID 并双向延伸；覆盖两段 `v5.2` 断头时写 `MergedChain`；全新发现记 `ScaleOrigin::CrossSection`；交叉处记录 `Junction`。

---

## 4. 高风险开放议题（显式交给 Stage 3 三方盲审压力测试）

以下 5 处关键张力尚未在实测中验证，请 Stage 3 评审专家重点攻破：
1. **Slab 厚度 `δ` 的信噪比-倾角-相关性三重权衡**：`δ = 6 nm` 在 `Nav42`（`7.63 Å/px`）上跨 `~8` 体素，可能引入显著 slab 间自相关（`r_1 > 0.25`）且对 `30°` 斜丝造成 `3.5 nm` 截面拖尾；而 `δ = 3 nm` 又可能使 `Nav34` 弱丝的单 slab `z̄ < τ = 2.6` 导致 Ville 漂移为负！如何自适配？
2. **双侧注意力 `min(S→, S←)` 与超鞅 `F_{k-1}`-可测性的微妙冲突**：前向 `S→_{k-1}` 是 `F_{k-1}`-可测的，但后向 `S←_{k+1}` 用到了未来 slab 的观测信息！如果在前向追轨时用 `S←_{k+1}` 调节搜索门 `G_k`，**就会破坏 Ville 定理要求的 `F_{k-1}`-可测性（偷看未来！）**——Stage 3 必须给出精确修复方案（例如：前向追踪门控仅用 `S→_{k-1}`，后向仅用于独立反向追踪后取双向一致，或严格依赖全流程 surrogate 标定）。
3. **神经去楔纹理（`Nav42`）的伪持续风险**：相位随机化 surrogate 只消除相位相关性，无法检验神经 dewedging 本身可能生成的弱条纹纹理；是否有必要在默认流程中引入原始 WBP 双体积复核，还是靠 `dotness` + 同走廊侧向诱饵足够？
4. **原生 `V_verify` 对微绒毛内部极弱单丝的二次误杀风险**：如果 `TmvXSec` 靠 36 nm 纵向积分好不容易检出了 `Nav42/Nav34` 里 `z̄ = 3.0` 的真丝，回到 `V_verify` 上跑现有 `verified_z ≥ 5.4`（原本为 3D 单点起追标定）会不会又把新增真丝全砍掉？需要精确核对两道门的灵敏度匹配！
5. **189M vs 430.6M 体素分母口径与 `SeedChart` 数量爆炸**：`DS-10002 00012` 原始头是 `500×928×928 = 430.6M`（有效 Z-slab 为 `~189M`），共有 `1,165` 条 v5.2 track——若为全部 `1,165` 条各自建 `SeedChart` 并跑 `K=4` 次 3D FFT surrogate，能否控制在 `≤ 60 s` CPU 预算内？

---

## 5. 分阶段实现与验收路线（v1 草案）

- **Phase 0（Python 原型 + 视觉审计，1–2 天，~600 行）**：实现 `BundleChart` + `SeedChart` + 三次 B-Spline + `Σ⊥` 匹配滤波 + 共动配准 + Kalman/Hungarian + 理论/surrogate 标定；输出 `Nav42/Nav34` 拉直横截面追踪电影、kymograph 及逐丝 `z_k/S_k` 曲线，人工盲数 `Nav42` 5 根微绒毛 × 3 截面点数验证真实增益。
  - **Go 门控**：20 份独立开发 null twins 全部 `0` 轨且 `max S ≤ 0.6h`；`Nav42` 预注册截面对人工点 `precision ≥ 90%`、单丝召回较基线提升 `≥ +15 pt`；注入 `R = 25 nm` 弧中心 RMS `≤ 2 nm`；60 nm 真断口误桥接 `0/200`。
- **Phase 1（原生 Rust CPU `additive` 模式，~2,200 LOC）**：移植核心模块至 `src-tauri/src/autoseg/xsec/`，跨语言逐点误差 `< 0.25 vox`，全量锁定盲测：`null42/null34 == 0/0`、`00012 raw F1 > 0.2210`（目标 `≥ 0.245`）且 `skelR ≥ 71%`、`Nav42 med_len ≥ 165 nm`（`cleft=0`）、`Nav34` 实测连续段中位提升 `≥ +20%`（`Cyto ≤ 9,061, U1 = 0`）；新增耗时 `Nav34 ≤ 15 s / Nav42 ≤ 45 s / 00012 ≤ 60 s`。
- **Phase 2（`ModeChart` + Z 向 1-vs-2 定形状拆峰 + 残差二遍 surrogate，~1,400 LOC）**：进一步减少 `UnresolvedBundle ≥ 50%`（误分裂率 `≤ 1%`），推高 `00012 raw F1 ≥ 0.27`。
- **Phase 3（MCP L3 五算子 + 内容寻址 chart 缓存 + `tmv dock` 消费端回归 + 默认值评审，~900 LOC）**：确保 `TS_041_B` 膜零回归、缓存迭代 `< 3 s`，全部通过后方可评估切换默认 `--filament-xsec additive`。
