# Stage 4 最终硬化架构规范：`TmvXSec` 切向正交截面持续性追踪系统（Final Spec v2）

> 本规范基于三方盲设计（Party A、Party B `claude-fable-5-2`、Party C `gpt-6.2-astra`）与三方联合对抗盲审（`03_review_party_a.md`、`03_review_claude.md`、`03_review_codex.md`）全量收口定稿。全部 `BLOCKER` 与 `MAJOR` 级数学/工程缺陷均已在下方评审闭环矩阵中逐条关闭，并将 v1 融合过程中膨胀的过度设计裁剪为可直接落地的精干 MVP。

---

## 1. Stage 3 评审闭环矩阵（Review Closure Matrix）

| 缺陷编号与来源 | 严重度 | 核心问题 | 处置状态 | 最终精确修复方案 |
| :--- | :---: | :--- | :--- | :--- |
| **C1** (`Claude B1`, `Codex B2`) | `BLOCKER` | `null42/null34` 上 v5.2 与腔体均为 0，导致 XSec 零行执行、成为**空测** | **Accepted & Fixed** | 新增 **Forced-Chart Null 强制移植压力门**：把 `Nav42/Nav34/00012` 的全部 chart 几何、膜掩膜与 seed 起点（零继承信用 `S=0`）原样移植到对应 phase twin 上强跑全流程，断言 `0` 确认轨、`0` `Detected` 点 |
| **C2** (`Party A B1`, `Claude B2`, `Codex B1`) | `BLOCKER` | `S←` 偷看破坏 `F_{k-1}` 可测性；AR(1) 相关噪声下条件期望违背超鞅不等式；共动与 miss 帧破坏界 | **Accepted & Fixed** | **撤下 `FWER ≤ 10⁻⁶` 理论证明宣称**；`S_n` 定位为严格因果的序贯排序/提案分（每帧含 miss 均强制扣 `τ`），最终阈值由离线池化 Forced-Chart Null 经验标定；`h_theory` 仅留作下限健全性诊断 |
| **C3** (`Claude B3`) | `BLOCKER` | §3.3 门 `M=8 resel (r≈15 nm)` 与 §3.4 `r≤4.8 nm` 物理门自相矛盾且前者吞并邻丝 | **Accepted & Fixed** | 统一为**唯一独占 Voronoi 门**：`G_k = {d_M² ≤ 9.21} ∩ {r_phys ≤ 4.8 nm} ∩ Voronoi(track_i)`（严格 `< 5.5 nm` 半丝距），`Y_k` 取该独占门内最大值 |
| **C4** (`Claude B4, M6, M7`, `Codex B4`) | `BLOCKER` | `W36` 与 `6 nm` 厚 slab 端点借光+选峰偏置令纯噪声 `42%` 误标 `Detected`；新增 `Coasted` 枚举破坏已发布旧版读取器 | **Accepted & Fixed** | 1) **`Detected` 改为留一法（LOO）独立中心薄平面检验**：厚 slab 仅提案，`Detected` 须在 `≤ 2 nm` 中心薄切片、留一预测位 `x̂_{k\|¬k}` 满足 `Z_thin(x̂) ≥ z_det` 且 `‖q_fit - x̂‖ ≤ 1σ⊥`；<br>2) `points_nm` 写 `≤ 1σ⊥` 约束平滑中心线，`q_fit` 存 sidecar；<br>3) 内部滑行上限锁死 `≤ 18 nm`（超限交 `bridge.rs`）；<br>4) MVP **不动 schema**，内部滑行复用现有 `PointProv::Bridged`（sidecar 记 `reason="short_coast"`） |
| **C5** (`Party A B3`, `Claude B5`, `Codex B2`) | `BLOCKER` | 在线每 chart `K=4` surrogate 秩检验最小 `p=0.20`、`1.5·h_theory` 封顶在重尾时反向放水、`1,165` 窄 `SeedChart` 抬高 MAD 且爆算力 | **Accepted & Fixed** | **彻底删除在线逐 chart FFT surrogate 与封顶公式**；改为开发阶段按 `(apix, chart_type, \|w\|)` 分层池化 `≥ 500` 次全链路 Forced-Chart Null 标定冻结阈值表；`SeedChart` 复用所在 `96 nm` 块/`rods.rs` 池化 `bg_sd`，并限缩至悬空端点（`≤ 500`） |
| **C6** (`Party A B2`, `Claude B6`, `Codex B3`) | `BLOCKER` | 微绒毛内 `±14–22 nm` 侧移诱饵撞邻丝全杀核心束；强母轨 `verified_z` 掩护空延伸；`V_verify` 同噪声实现且 5.4/4.8 可能误杀新弱丝 | **Accepted & Fixed** | 1) **废除密排束内侧向平行诱饵**；<br>2) `SeedChart` 延伸**仅对新增延伸段独立计分**（零继承母轨信用）；<br>3) Phase 0 强制跑注入弱丝（`z̄∈{2.6,3.0,3.4}`）逐门损耗表，`V_verify` 定位为防重采样伪影一致性复核（仅检 `Detected` 块，要求对已确认注入弱丝损耗 `≤ 10%`） |
| **C7** (`Party A M1`) | `MAJOR` | 对已做过 3D DoG 的 `W_lin` 再做 2D 椭圆 DoG 产生四阶振铃与 `9–12 nm` 鬼点 | **Accepted & Fixed** | 从 `rods.rs` 新增只读预 DoG 白化场 `W_white`（不改 `off` 路径任何求值顺序，守护 INV-5），`observe.rs` 在 `W_white` 上**只做一次**单阶匹配滤波 |
| **C8** (`Claude M1`, `Codex M4`) | `MAJOR` | `diag(σ_xy²,σ_xy²,σ_z²)` 假设绕 Z 轴对称对单轴缺失楔错误；白化噪声 2D FFT 不含信号 PSF | **Accepted & Fixed** | 废除对称解析 PSF + 噪声谱拟合；改用**本卷高置信 v5.2 单丝截面按相对倾转轴方位角分桶平均**构建逐卷经验 2D 模板 `T_emp(φ)`（倾转轴由 3D 功率谱缺失楔估计，无 v5.2 轨时回退保守单轴楔解析模板） |
| **C9** (`Claude M2`) | `MAJOR` | 原始坐标 `λ2/λ1 ≥ 0.35` 会系统性误杀 `Nav34` 等 Z 向高拉伸真丝 | **Accepted & Fixed** | 改在模板白化坐标 `Σ⊥^{-1/2}` 下计算 2D Hessian 点状性 `λ2/λ1 ≥ 0.45`，精准杀膜弧而不伤 Z 拉伸真丝 |
| **C10** (`Claude M3`, `Codex M3`) | `MAJOR` | 直线 120 nm `SeedChart` 在 `R=25 nm` 弧上 `26 nm` 即出界；同半宽切 chart 不降 `κ·R` | **Accepted & Fixed** | `SeedChart` 改为**滚动因果 chart**（每 `24–36 nm` 用确认点重估切向续建，`apron ≥ 核半径`）；曲率超限 `κ·(half_w+apron) > 0.5` 时**缩窄有效 `half_w`** 或终止 |
| **C11** (`Party A M3`, `Claude M4`, `Codex M1`) | `MAJOR` | 缺失步长 `Δs` 定义导致重叠 slab 构造强相关；厚 slab vs 倾角拖尾需实测冻结 | **Accepted & Fixed** | 强制**无重叠步长 `Δs = δ`**，`vif` 钳制 `≥ 1.0`；窗归一用 `√(1ᵀC1)`；Phase 0 交叉实测 `δ ∈ {4.5, 6.0, 9.0, 12.0} nm` 后冻结（预期 `BundleChart` 8–12 nm、`SeedChart` 6–8 nm） |
| **C12** (`Party A #2`, `Claude M5`, `Codex M2`) | `MAJOR` | 全局 IIR B-Spline 预滤波耗内存且边界振铃；膜按硬无效处理会盲掉 `12/19` 外圈微绒毛丝 | **Accepted & Fixed** | 去掉 IIR 预滤波（Phase 0 对比局部三线性 vs 无预滤波局部三次 B-Spline，平滑传函自然吸收进经验模板 `T_emp`）；**双掩膜分离**：仅体边界/金珠硬无效，膜采用**掩膜归一化匹配滤波**（在有效非膜像素重算零均值与范数，要求有效权重 `≥ 0.70`） |
| **C13** (`Claude M8`, `Codex m1`, `Claude m5`) | `MAJOR/MINOR` | Page CUSUM 端点过冲 ~20 nm；融合/`bridge.rs` 可能复活歧义终止点；缺少确定性规范 | **Accepted & Fixed** | 1) 端点回裁至 CUSUM 变点 `D` 最后一次为 `0` 的位置；<br>2) 将歧义区间与竞争 ID 传给 `fuse.rs` / `bridge.rs` 显式禁连；<br>3) 固定 Rayon 归约序、确定性平局规则与 `(chart_hash, k)` 计数器 RNG |
| **C14** (`Party A §3`, `Claude §3`, `Codex §3`) | `SCOPE CUT` | v1 过度膨胀（DAG min-cost flow、4 假设前瞻、在线 surrogate、Zarr 缓存、`ModeChart`、5 个 MCP 算子） | **Accepted & Cut** | 全部移出 Phase 0–1 MVP；MVP 只保留最小闭环（见 §2 & §5），Phase 0 先交付可肉眼逐帧核对的 `YZ`/法向切片电影与注入损耗表 |

> **保留的实质性学术分歧（供 Phase 0 实测裁决）**：
> 1. **束内共动配准（Masked NCC）是否开启**：Party B 认为高分辨 `Nav42` 20 丝密束中扣除共享平移能显著降换号；Party A 与 Party C 担忧低 SNR/小腔体（`Nav34`）引入抖动与搜索偏置。**裁决方案**：MVP 默认关闭（依赖平滑 Bishop 中心线 `γ(s)`），在 Phase 0 作为独立消融开关仅于 `Nav42`（`apix ≤ 10 Å/px`, 无膜内径 `≥ 40 px`, 仅用 `≤ k-1` 外推）做头对头对比，实测降 ID-switch 才保留。
> 2. **局部三线性 vs 无预滤波局部三次 B-Spline**：Party B 担忧近轴向三线性方差摩尔纹；Party C 担忧三次核 64 邻域在近膜/边界处增大失明带。**裁决方案**：Phase 0 同步实测两者在常量场、近膜外圈丝与卷角斜丝上的方差调制与召回，数据定胜负。

---

## 2. 硬化后的最终精干架构（MVP v2）

### 2.1 核心架构原则（4 条不可违背不变量）
1. **INV-1（严格只读观测场 `Z` + 因果门控）**：截面匹配响应栈 `Z[k, v, u]` 生成后只读不可改；持久分数 `S_n` 仅作严格因果的追踪排序与阈值裁决（每帧含漏测均扣 `τ`），绝不写回 `Z`，绝不偷看未来帧。
2. **INV-2（薄平面无偏 `Detected` + 零破坏 Schema）**：仅当独立中心薄平面（`≤ 2 nm`）在留一预测位 `x̂_{k|¬k}` 通过无选择检验 `Z_thin(x̂) ≥ z_det` 且 `‖q_fit - x̂‖ ≤ 1σ⊥` 时才授 `PointProv::Detected`；内部短滑行严格限长 `≤ 18 nm` 并复用现有 `PointProv::Bridged`（`reason="short_coast"` 写审计 sidecar），端点回裁至 CUSUM 变点 `D=0`；`tmv dock` 与 `STA` 零改动即 100% 纯净消费 `Detected`。
3. **INV-3（双掩膜分离）**：体边界与金珠按硬无效（零补零、零残缺核拟合）；膜区域采用掩膜归一化匹配滤波（重算有效像素零均值与范数，有效权重 `≥ 0.70`），彻底保住贴膜外圈 12/19 根微绒毛真丝。
4. **INV-4（非传递峰归属去重 + 歧义禁复活 + 字节级向后兼容）**：3D 融合禁止 `union-find` 传递聚类，仅裁切解释同一密度峰的重叠段；对称不可辨交叉显式终止并把禁连区传给 `bridge.rs`；`--filament-xsec off` 时浮点求值序与输出同现有 `Classical v5.2 + Pillar 0/1/2` 逐字节一致。

### 2.2 精干流水线（零冗余部件）

```text
Input Volume V + rods.rs Pre-DoG Whitened W_white & V_verify + Pillar 0/2 Masks + v5.2 TrackGraphV2
  │
  ▼  [1. chart.rs — 双源 SweepChart 规划]
  ├── Type A BundleChart : 轻量 geom.tube_lumen (r∈[25,85]nm, 即使 --filament-anchor none 也自动建走廊!)
  │                        或 Pillar 0 bin4 高向列包络 -> 拟合平滑轴线 γ(s) + 双反射无扭转 RMF (ê, û, v̂)
  └── Type B SeedChart   : v5.2 悬空端点 (≤ 500 端/卷) -> 滚动因果 chart (每 24–36 nm 重估切向), apron ≥ 核半径
  │    └── 曲率护栏：κ·(half_w + apron) > 0.5 时缩窄 half_w 或终止
  │
  ▼  [2. template.rs + observe.rs — 经验单轴缺失楔模板 & 掩膜归一化单阶匹配]
  ├── 按相对倾转轴方位角分桶平均高置信 v5.2 单丝截面 -> 本卷经验 2D 模板 T_emp(φ) (无 v5.2 轨回退单轴楔模板)
  ├── 沿 γ(s) 以无重叠步长 Δs = δ 重采样薄层均值 (硬掩膜体边界/金珠) + 单层薄中心切片 (供 LOO Detected 复核)
  └── 在 W_white 上做掩膜归一化单阶 2D 匹配滤波 (有效权重 ≥ 0.70) + 池化 MAD 归一 -> 只读 Z[k, v, u]
  │
  ▼  [3. link.rs — 唯一独占 Voronoi 门 + 因果 TBD 关联 + 歧义终止]
  ├── 2D 亚像素提峰 (r_nms = 6.5 nm, 模板白化坐标 Hessian dotness λ2/λ1 ≥ 0.45 拒膜弧)
  ├── 4 维常速白加速度 Kalman + 唯一独占门 G_k = {d_M² ≤ 9.21} ∩ {r ≤ 4.8 nm} ∩ Voronoi(i) + 稀疏 Hungarian
  ├── 严格因果序贯 LLR S_n (起点 S=0, 每帧含 miss 扣 τ) + 离线池化 Forced-Chart Null 冻结阈值 h_cal
  ├── Page CUSUM 端点检测 (回裁至最后一次 D=0) + 内部滑行 ≤ 18 nm + 对称融合/交叉歧义显式终止
  └── LOO 中心薄切片裁定 PointProv::Detected vs Bridged(short_coast) + 1σ⊥ 约束平滑中心线
  │
  ▼  [4. fuse.rs — 增量段原生一致复核 + 非传递融合]
  ├── 仅对新增段 (SeedChart 延伸或 BundleChart 新丝) 的 Detected 块在原生 V_verify 做防伪影一致性复核
  ├── 4 nm 空间哈希非传递峰归属裁切 + 携带歧义禁连区交给 Pillar 1 bridge.rs 处理 18–45 nm 同轴缺口
  └── 原子写出 TrackGraphV2 (现有 schema 零破坏) + .labels.tif + audit.json (分列 header/active/sampled 体素)
```

### 2.3 代码落点与接口（仅保留 MVP 必需面）
- Rust 目录：`src-tauri/src/autoseg/xsec/{mod,chart,template,observe,link,fuse}.rs`（Phase 1 目标 ~1,600–2,000 LOC，比 v1 瘦身 ~35%）。
- CLI：`tmv autoseg --filament-xsec off|audit|additive`（默认 `off`；`audit` 只导出拉直横截面电影、对比原 `YZ` 切片及候选审计 JSON）。
- MCP L3（MVP 仅暴露 1 个高价值可视化原语）：`xsec.chart.slab`（按 chart/ROI 导出拉直截面与原始 `YZ` 对照 PNG，让人类和 Agent 肉眼验证）。其余 `ModeChart`、Z 向 1-vs-2 定形状拆峰、残差标定、内容缓存、多算子全部明确延后至 Phase 2–3（且须先过 Phase 0 Go 门！）。

---

## 3. 明确延后与裁剪清单（拒绝三方拼盘）

| 延后/裁剪项 | 原因 | 触发重启条件 |
| :--- | :--- | :--- |
| 在线逐 chart `K=4` FFT surrogate 与 `1.5·h_theory` 封顶 | 统计无效且拖垮 `DS-10002` 延迟 | 永久删除，由离线池化 Forced-Chart Null 替代 |
| DAG min-cost flow / Murty 4 假设前瞻 | 复杂且与“歧义即终止”冗余 | 仅当 Phase 1 确认短 tracklet 断裂率高且 `bridge.rs` 覆盖不足时再议 |
| 密排束内 `±14–22 nm` 侧移诱饵 | 在 12 nm 六方束内必撞邻丝误杀核心 | 永久删除 |
| 46 向半二十面体 `ModeChart` | 增复杂度，先靠 `BundleChart + SeedChart` 验证核心痛点 | Phase 1 后 `DS-10002` 若仍有大片无种子漏丝再进 Phase 2 |
| Z 向 1-vs-2 定形状拆峰 | 需先验证单峰+经验模板在 `Nav42` 截面上的实际可分上限 | Phase 0 电影确认存在大量 Z 向双丝融合再进 Phase 2 |
| `PointProv::Coasted` 新枚举与 `schema_minor=1` | 破坏旧版二进制/前端读回 | 延后至 Phase 3 全消费端回归后 |
| Zarr/blake3 磁盘缓存与 4 个额外 MCP 算子 | 与算法增益无关，单走廊内存重采样 `< 50 ms` | 延后至 Phase 3 |

---

## 4. MVP 优先分阶段实施与不可放水 Go/No-Go 门控

### Phase 0：最小 Python 原型 + 横截面电影视觉审计 + Forced-Chart Null（1–2 天）
- **最小范围**（绝不堆砌全栈）：
  1. 从现有 `tmv` 导出 `W_white` / `V_verify` / 膜掩膜 / v5.2 tracks；
  2. `Nav42` 上 3–5 根代表微绒毛的 `BundleChart`（含原始 `YZ` 对照 vs 沿轴拉直截面电影）；
  3. `Nav34` 微绒毛 `BundleChart` + `DS-10002 00012` 上 50 个悬空端点的滚动 `SeedChart`；
  4. 交叉实测 `δ ∈ {4.5, 6.0, 9.0, 12.0} nm`（`Δs = δ`）、三线性 vs 无预滤波三次 B-Spline、`Nav42` 束内 masked NCC 共动消融；
  5. **Forced-Chart Null 压力测试**（把 `Nav42/Nav34/00012` 全部 chart 原样移植到对应 phase twins 上强跑，零继承信用 `S=0`）；
  6. **合成注入弱丝（`z̄ ∈ {2.6, 3.0, 3.4}`）与 19 丝扭转六方束 + `5/15/30/45 nm` 真断口逐门损耗审计**。
- **Phase 0 硬性 Go 门控（全过才写 Rust！）**：
  1. **Forced-Chart Null 零误报**：移植全部 chart 到 `null42`、`null34` 及开发 null twins 上，**`0` 确认轨、`0` 个 `Detected` 点**（报告完整尾部分布与斜率）；
  2. **逐门损耗健康**：`V_verify` 一致性门对 XSec 已确认注入弱丝的损耗 **`≤ 10%`**；
  3. **真实可定位增益（肉眼 + 量化）**：在 `Nav42` 预注册截面上（先于算法看图冻结标记），沿轴截面电影肉眼可见清晰新增可追踪单丝中心，相对基线单丝召回提升 **`≥ +15 pt`**、精度不降（`≥ 90%`），且外圈贴膜丝无失明塌陷；
  4. **诚实端点与防假桥**：`5/15/30/45 nm` 注入真断口误桥率 `0%`，端点超伸 `≤ 1` 步，注入 `R = 25 nm` 弧中心线 RMS `≤ 2.0 nm`（全点计入，不能只算幸存点），19 丝六方束可辨区 ID-switch `≤ 1 / 1,000` 次实测转移。
- **No-Go 停损线**：若沿轴拉直截面在 `Nav42` Z 叠丝与 `Nav34` 弱丝上无法产生高于基线的新增实测中心（或只能靠滑行填空拉长），则立即止损，仅保留 `--filament-xsec audit` 截面可视化能力。

### Phase 1：原生 Rust/Rayon `additive` 引擎（~1,600–2,000 LOC，2–3 天）
- 移植至 `src-tauri/src/autoseg/xsec/`，固定 Rayon 归约序实现跨线程 100% 确定性；
- 跨语言逐点校验：仿射往返误差 `< 0.05 vox`，同一可定位点 Python vs Rust 偏差 `< 0.25 vox`；
- **锁定盲测一次验收（冻结参数，严禁用锁定集调参）**：
  - `off` 模式与现有 `Classical v5.2` **逐字节一致**；`TS_041_B` 膜分割零回退；
  - `null42` & `null34`：**全卷 `0` 轨、`0` 标签体素**（且 Forced-Chart Null 同步 `0/0`）；
  - `DS-10002 00012`：**`raw F1 > 0.2210`**（目标 `≥ 0.245`）、`skelR@3.5nm ≥ 70%`；
  - `Nav42`：单丝召回与实测最长连续段中位数显著超越基线（`med_len ≥ 160 nm`，同时报告每微米断点数与桥接长度占比防止刷分），`cleft = 0`；
  - `Nav34`：实测连续段中位数提升 `≥ +20%` 且 `MV` 实测覆盖不低于基线、`Cyto ≤ 9,061`、`U1 = 0`；
  - **M1 Max 新增耗时硬预算**（5 次配对中位数/最慢值，记录 header/active/sampled 体素与峰值 RSS）：`Nav34 ≤ 15 s (硬上限 30 s)`、`Nav42 ≤ 45 s (硬上限 60 s)`、`DS-10002 ≤ 60 s (硬上限 90 s)`，额外 RSS `≤ 2 GiB`。

### Phase 2–3（按 Phase 1 实测缺口驱动，绝不提前画饼）
- **Phase 2**：仅当 Phase 1 实测显示明确残余痛点时，才按需引入 Z 向 1-vs-2 定形状拆峰（带错拆/漏拆双报告）与 `ModeChart`；
- **Phase 3**：`tmv dock`（`6BNO.pdb`）与 STA 消费端严格回归验证 + `xsec.chart.slab` MCP L3 接入 + 全项超越后才评审默认切换 `--filament-xsec additive`。
