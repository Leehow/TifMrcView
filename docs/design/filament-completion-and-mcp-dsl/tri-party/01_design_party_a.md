# Party A (Antigravity) Independent Architecture Design
**主题**：低信噪比 Cryo-ET 3D 细丝弹性断口补全、通用解剖拓扑锚定与 L3 MCP 可编程公式/算子 DSL

---

## 1. 核心论点与架构边界（Core Thesis & Non-Goals）

### 最锋利的工程与数学洞见
当前 Cryo-ET 细丝分割陷入“灵敏度 vs 假阳性”死结的根本原因，是把**三个统计自由度完全不同的问题**混在了一个阈值里解决：
1. **全局盲搜检测（136 自由度）**：在全图寻找未知方向的细丝，必须承受极高的多重检验门槛（$Z \ge 5.0$），否则高密度细胞质和空冰必爆假阳性；
2. **已知共线端点的断口补全（1 自由度）**：两条已确认轨迹的端点几乎共线时，桥接路径 $\gamma(s)$ 与切向 $\dot\gamma(s)$ 已被弹性力学（Euler Elastica / 前向 Reeds-Shepp 曲线）完全锁死，只需做 **1 自由度定向假设检验**（门槛合法降至 $Z_{\text{1DOF}} \ge 1.6$），且必须保留 `detected` vs `bridged` 的逐段溯源标签；
3. **样品特定的解剖语义筛选（拓扑图查询）**：像“只保留从微绒毛管腔连出的 F-actin”或“只保留距膜 `< 40 nm` 的皮层肌动蛋白”，本质不是底层检测器的参数，而是**轨迹图 $G=(V,E)$ 与其他几何/分割场之间的声明式图论与标量公式查询**。

因此，**单一通用底座 + 声明式解剖锚定原语 + 原生 Rust 沙箱化 L3 公式算子（`vol.expr` + `track.filter` + `fil.*`）** 是唯一既能把自家微绒毛做到极高保真、又绝不过拟合自家样品、还能让全球客户自己的 AI Agent 自由拟合任意奇葩生物结构的架构。

### 明确拒绝做什么（Explicit Non-Goals）
1. **拒绝在 L1 默认检测器中硬编码任何“微绒毛/膜管专属规则”**：无 `--anchor` 时，对微绒毛、应力纤维（`DS-10002`）、分支网络、细菌丝完全一视同仁。
2. **拒绝在全图 3D 体积上直接跑密集 $\mathbb{R}^3 \times S^2$ PDE / Fast Marching**：$512^3 \times 136$ 方向场占用 `~72 GB` 内存，完全违背 `< 1.5 GB` 预算；**只在稀疏的已检测轨迹端点图上解析求解 3D 三次 Hermite / Euler Elastica 桥**，耗时 `< 50 ms`、内存 `< 10 MB`！
3. **拒绝引入 Python / Lua / WASM 通用脚本引擎作为 MCP 公式后端**：安全沙箱复杂、启动慢、且跨平台打包沉重；纯 Rust 手写有限深度无循环向量化 AST 求值器（`~450 LoC`）即可覆盖 99% 科学公式，且天然零安全漏洞、Rayon 多核 SIMD 速度 `< 0.2s`！
4. **拒绝把“插值补全的桥段”伪装成原始高信噪比电镜观测**：每条轨迹必须按点记录 `SegmentOrigin::{Detected, Bridged}`，让下游 STA 挑颗粒、分子 Docking 与长度统计可自由选择“仅实测段”或“含验证桥段”。

---

## 2. Pillar 1 — 科学诚实的 3D 细丝断口补全与轨迹图链接（Universal L1）

### 2.1 数学建模：端点共线图上的 1-DOF 衬度验证 Euler Elastica 桥接

设上游共享追踪器 `trace_filament_polylines` 输出原始轨迹集合 $\mathcal{T} = \{T_1, \dots, T_M\}$（每条轨迹为有序 3D 点列，端点状态 $(p_i^a, \mathbf{t}_i^a)$ 为向外单位切向，$a \in \{\text{start}, \text{end}\}$），并持有物理白化场 $V = \text{verify\_filt}$（已做 3D 分块分位数方向白化 + `3.5*tanh` 软饱和）与标定后的 1-DOF 单位长度噪声标准差 $\sigma_{\text{unit}}$。

#### 候选桥筛选（空间索引 + 弹性几何门槛）
用 3D 均匀体素网格空间哈希（格宽 `20 nm`）在 $O(M)$ 时间内枚举满足以下条件的端点对 $e = ((i, a), (j, b))$（$i \ne j$）：
1. **物理缺口长度**：$d = \|p_j^b - p_i^a\|_{\text{nm}} \in [4.0, \, d_{\max}]$，默认 $d_{\max} = 36\text{ nm}$（约 1 个 F-actin 半螺距，严格封顶防止跨越整个空腔连线）；
2. **前向共线性**：设弦向单位向量 $\mathbf{c} = (p_j^b - p_i^a)/d$，要求：
   - $\mathbf{t}_i^a \cdot \mathbf{c} \ge \cos\theta_{\max}$（默认 $\theta_{\max} = 24^\circ$，即 $\ge 0.914$），
   - $(-\mathbf{t}_j^b) \cdot \mathbf{c} \ge \cos\theta_{\max}$（两端都朝对方指，排除回头弯），
   - 端切向夹角 $\mathbf{t}_i^a \cdot (-\mathbf{t}_j^b) \ge \cos(28^\circ) \approx 0.883$；
3. **最大侧向偏移**：端点到对方延长线的最大垂直距离 $\delta_\perp \le 4.5\text{ nm}$（严格小于 `10 nm` 微绒毛束间距的一半，防止跨接到隔壁平行丝上！）。

#### 最小弯曲能量 3D 三次 Hermite 近似 Euler Elastica
对满足几何门槛的端点对，构造弧长参数化三次 Hermite 样条（对小转角 $< 28^\circ$，三次 Hermite 与精确 3D Euler Elastica 的最大位置偏差 $< 0.2\text{ nm}$）：
$$\gamma(u) = (2u^3 - 3u^2 + 1)p_0 + (u^3 - 2u^2 + u)d\,\mathbf{t}_0 + (-2u^3 + 3u^2)p_1 + (u^3 - u^2)d\,\mathbf{t}_1, \quad u \in [0, 1]$$
其精确弯曲能量近似为：
$$E_{\text{bend}}(\gamma) = \int_0^d \|\kappa(s)\|^2\,ds \approx \frac{4}{d}\Big(\|\mathbf{t}_0 - \mathbf{c}\|^2 + \|\mathbf{t}_1 - \mathbf{c}\|^2 + (\mathbf{t}_0 - \mathbf{c})\cdot(\mathbf{t}_1 - \mathbf{c})\Big)$$

#### 严格 1-DOF 真实电镜衬度验证（零幻觉护栏！）
沿 $\gamma(s)$ 按步长 `2.5 nm` 均匀采样 $K = \max(3, \lfloor d / 2.5 \rfloor)$ 个内部点 $\{q_k\}$ 与单位切向 $\{\mathbf{u}_k\}$，在物理白化场 $V$ 上检验 **4 条硬条件**（全部满足才允许建桥）：
1. **无排除区穿透**：桥上任何点都不落在 `excl`（已分割膜/微管）内（防止细丝穿墙连接膜两侧的两条无关丝！）；
2. **精确 1-DOF 锁向线积分 Z 分数**：
   $$Z_{\text{bridge}} = \frac{\frac{1}{K}\sum_{k=1}^K V(q_k)}{\sigma_{\text{eff}}(d)}, \qquad \sigma_{\text{eff}}(d) = \text{verify\_block\_sd} \cdot \sqrt{\frac{24.0}{\max(d, 8.0)}}$$
   要求 $Z_{\text{bridge}} \ge Z_{\text{bridge,min}}$（默认 **`1.65`**，对应单侧 1-DOF 零假设 $p < 0.05$；且在 `null42/null34` 上由于上游检测轨迹为 `0`，候选端点对为 `0`，绝对保持 `0` 假阳性！）；
3. **无深负沟谷截断**：桥上连续负值（$V(q_k) < -0.25$）跨度不得超过 `7.5 nm`，且正向采样点比例 $\ge 60\%$（防止“两端亮、中间纯空冰”的假桥）；
4. **横向脊峰存在性**：沿桥平均横向对比度 $\frac{1}{K}\sum_k \big(V(q_k) - \tfrac{1}{2}(V(q_k + 4.5\mathbf{w}_1) + V(q_k - 4.5\mathbf{w}_1))\big) \ge 0.25$（确保桥中间确实走在正密度细丝脊上，而不是穿过一片均匀亮噪声块）。

### 2.2 全局无冲突匹配：最大权度-1 端点匹配（防串接与分支破坏）
- **为什么不能贪心多对一合并**：在 `10 nm` 平行束中，端点 $A$ 可能同时看到本丝断段 $B$ 和斜对角邻丝 $C$；而在 Arp2/3 分支网络中，侧枝末端以 `~70°` 抵在母丝中段。
- **算法**：
  1. **分支保护**：仅在轨迹**端点对端点**之间建共线桥（$\theta \le 24^\circ$），天生不触碰 `70°` T-型 Arp2/3 分支（可选独立记录 `BranchJunction { parent_id, child_id, angle_deg, pos_vox }` 供定量网络分析，绝不把分支硬合成单条折线！）；
  2. **全局最优 1-to-1 端点配对**：给每条合法候选桥打分：
     $$w(e) = Z_{\text{bridge}}(e) - 0.04\,d(e) - 12.0\,E_{\text{bend}}(e) - 0.35\,\delta_\perp(e)$$
     对所有端点的无向二分/一般匹配图求解**最大权度-1 匹配**（每个端点最多连 1 条桥，且禁止连成环！工程上：先按连通分量分解——局部冲突簇通常 `< 8` 个端点——小簇用精确回溯/匈牙利算法，大簇用 2-opt 增广贪心匹配，`< 2 ms` 保证全局最优且确定性！）；
  3. **多跳接龙防漂移约束（Anti-Daisy-Chaining）**：一条合并后的总轨迹中，**总桥接长度占比不得超过 30%**（`bridged_nm / total_nm <= 0.30`），且**连续桥接次数不得超过 1 次（每段桥两端必须接有 $\ge 25\text{ nm}$ 的直接实测段）**，彻底杜绝噪音点接龙造出假长丝！

### 2.3 逐点溯源数据结构（Provenance-First）
```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum PointOrigin {
    Detected,       // 直接被上游检测器/追踪器实测支持
    ElasticaBridge, // 通过 1-DOF 衬度验证的弹性桥接段
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ThinFilamentTrack {
    pub id: u32,
    pub points_vox: Vec<[f32; 3]>,
    pub point_origin: Vec<PointOrigin>, // 与 points_vox 等长！
    pub length_nm: f32,
    pub detected_length_nm: f32,
    pub bridged_length_nm: f32,
    pub bridge_count: u16,
    pub straightness: f32,              // end_to_end / length_nm
    pub mean_score: f32,
    pub verified_z: f32,
    pub mean_flank_contrast: f32,
    pub local_nematic_order: f32,       // 局部 25 nm 邻域向列相序参数 S_2 in [0, 1]
    pub anchor_hops: Option<u16>,       // 距锚定区 A 的图跳数（0=起点在 A 内, Some(k)=经桥连出, None=不连通）
}
```
下游 `tmv dock --target track`、`tmv sta --marks` 默认**只采样 `PointOrigin::Detected` 点位**（也可显式开启 `--include-bridged`），彻底杜绝桥段污染原子拟合与颗粒平均！

---

## 3. Pillar 2 — 通用解剖/拓扑锚定抽象（Universal L2，零微绒毛过拟合）

### 3.1 核心难点：开放管腔 + 缺失楔顶底开口的 3D 膜掩膜如何求“内部”？
在 `Nav34` 和 `Nav42` 中，微绒毛膜有两个致命现实陷阱：
1. **管子一端开口**（微绒毛基部直接敞开通向细胞质末端网）；
2. **缺失楔导致膜在 $\pm Z$ 顶/底面存在破口**（传统 3D `flood_fill` 会瞬间从 Z 破口或基部开口全漏进空冰和细胞质！）。

### 3.2 通用数学解法：2D 切面有界射线围合度 + 管腔核心（Ray-Enclosure Lumen Field）
无需任何“微绒毛”假设，只需一个纯几何、对**微绒毛、纤毛、神经轴突、线粒体嵴、细菌胞体、内质网管、病毒衣壳**全部通用的算子 `geom.enclosed_lumen(membrane_mask, radius_range_nm=[15, 90])`：
1. 在 `~15–20 Å/px` 粗网格上，对每个非膜体素 $x$（且 `EDT(mem) ∈ [2 nm, R_max]`），沿 **XY 平面 16 个均匀方位角**（每 $22.5^\circ$ 一条射线，**避开缺失楔 Z 轴！**）发射最长 $R_{\max}$（默认 `95 nm`）的射线，记录命中 `membrane_mask` 的距离 $r_k(x)$ 与方向命中标记 $h_k \in \{0, 1\}$；
2. 定义 **XY 平面围合度（Planar Enclosure Fraction）** 与 **对向壁配对数（Opposite-Wall Pairs）**：
   - $\text{encl}(x) = \frac{1}{16}\sum_{k=0}^{15} h_k \in [0, 1]$，
   - $\text{opp}(x) = \frac{1}{8}\sum_{k=0}^{7} \mathbf{1}\big(h_k = 1 \land h_{k+8} = 1 \land r_k + r_{k+8} \in [D_{\min}, D_{\max}]\big)$；
   - **看它为何天生免疫缺失楔和一端开口**：
     - 在**微绒毛/轴突/纤毛管腔内**：垂直管轴方向有明确的双侧平行膜壁（对向命中 `opp >= 0.375`，且一端有圆顶封帽，总围合度 `encl >= 0.625`，双壁直径 `r_k + r_{k+8} ∈ [40, 160] nm`），**完全不怕 Z 顶底缺失楔破口（因为射线在 XY 平面内走）！也不怕基部开口（开口只占 1–2 个方位角扇区，`encl` 仍有 `0.75–0.88`！）**；
     - 在**两个相邻微绒毛之间的窄冰缝（如 `Nav34 U1`）**：两侧虽有膜，但一侧朝外完全敞向空冰（围合度低，且可通过可选**内/外侧密度对比检验**或**圆顶曲率朝向**区分：微绒毛管腔内平均密度显著高于空冰缝，且尖端曲率圆心指向管腔内！）；
     - 在**开放的右侧细胞质末端网**：只有左侧一侧有膜，向右全敞开，`opp ≈ 0, encl < 0.35` -> **100% 排除出管腔核心！**
3. 对满足 `encl >= 0.60 && opp >= 0.375` 的体素做 26-连通滤波（去掉小噪点）并轻微闭运算，得到**通用管腔锚定掩膜 `LumenMask`**（耗时 `< 80 ms` on `256×256×64` 粗网格！）。

### 3.3 声明式锚定原语与两阶段图传播（CLI / MCP / UI 统一）
定义统一的通用锚定枚举（绝不写死生物名词，全部是纯几何/拓扑原语）：
- `none`（默认！通用细丝模式，不做锚定裁剪）
- `enclosed_lumen(min_diam_nm=30, max_diam_nm=180)`（任何膜管/膜腔内部：微绒毛、轴突、纤毛、线粒体基质、囊泡内）
- `near_mask(mask, min_nm, max_nm)`（距任意膜/表面/掩膜的距离带：细胞皮层肌动蛋白、核纤层、突触致密区）
- `inside_roi(x0,y0,z0,x1,y1,z1)` 或 `inside_mask(path)`（任意 3D 框或用户/Agent 掩膜）

**锚定连通传播规则（Seed-Anchored Graph Propagation）**：
1. 对每条（弹性桥接后的）轨迹 $T_i$，计算其在锚定区 $A$ 内的重叠弧长占比 `in_anchor_frac` 与重叠长度 `in_anchor_nm`；
2. 凡满足 `in_anchor_nm >= 25 nm`（或 `in_anchor_frac >= 0.20`）的轨迹标记为 `anchor_hops = Some(0)`；
3. 若允许延伸（如微绒毛根部伸入细胞质末端网），沿共线低弯曲桥接图做有界 BFS（`max_hops` 默认 `1`，`max_ext_outside_nm` 默认 `180 nm`），仅将沿直线从管腔平滑伸出的根部丝标为 `anchor_hops = Some(1)`，而所有不连通的细胞质杂丝保持 `anchor_hops = None` 被精准滤除！

**UI / CLI / MCP 分层呈现**：
- **Desktop UI**：三个零术语预设下拉项——`通用细丝（全部）`、`膜管/腔内束状丝（微绒毛·纤毛·轴突）`、`仅保留近膜区域`，加一条简洁滑块`最短长度 (nm)`。
- **CLI**：`tmv autoseg vol.mrc --filament-anchor none|lumen|near-membrane:40|mask:foo.tif --filament-bridge-gap 35 --filament-min-len 80`。
- **MCP**：L2 通过 `tmv_autoseg` 参数透出；L3 通过原子算子自由拼装！

---

## 4. Pillar 3 — L3 MCP 可编程安全公式与细丝算子 DSL（`tmv_pipeline` / `tmv_op`）

### 4.1 强类型 `PortType` 与 `SlotValue` 扩展（兼容现有 `pipeline_dag/types.rs`）
在现有 8 种 `SlotValue` 基础上，仅增加 **2 个正交且高复用的一等类型**（保持类型系统极致简洁）：
1. **`PortType::VectorField3F32` / `SlotValue::VectorField { data: F32Buf, frame: VolumeFrame }`**
   - 长度 `3 * nx * ny * nz`（交错 `[ux, uy, uz]` 单位切向场，支持与 `Volume` 相同的 `F32Buf` 磁盘溢出机制）。
2. **`PortType::TrackSet` / `SlotValue::TrackSet { tracks: Vec<ThinFilamentTrack>, bridges: Vec<BridgeEdge>, frame: VolumeFrame }`**
   - 携带完整 3D 折线、逐点 `PointOrigin`、物理属性与 `VolumeFrame`（内存极小：1,000 条轨迹仅 `~1.5 MB`！支持直接导出 JSON / `.labels.tif` 掩膜 / 3D 网格）。

### 4.2 新增 L3 原子算子族（严格遵循现有 `OpSpec` 契约）
| Op ID | 输入 PortType | 输出 PortType | 功能与关键参数 |
|---|---|---|---|
| `fil.whiten_dog` | `VolumeF32` | `VolumeF32` | 3D 分块分位数方向白化 + 带通 DoG（`sigma1_nm`, `sigma2_nm`, `sat_sigma`） |
| `fil.line_scan` | `VolumeF32`, opt `MaskBool` | `ScoreFieldF32` (+ side outputs `dir1: VectorField3F32`, `off_rms: VolumeF32`, `lin2d: ScoreFieldF32`) | 136 方向线积分 + 偏轴 RMS + 2D 线性度（`length_nm`, `subsegments`, `off_axis_norm`） |
| `fil.net_score` | `VolumeF32` | `JsonValue`/multi-slot (`occ`, `center`, `mem`, `ribo: ScoreFieldF32`, opt `dir1: VectorField3F32`) | 原生 Burn `TmvSegNet-F`（单尺度或两级金字塔） |
| `geom.enclosed_lumen` | `MaskBool` (`membrane`) | `MaskBool` (+ `enclosure: ScoreFieldF32`) | 缺失楔免疫的 XY 射线围合管腔提取（`min_diam_nm`, `max_diam_nm`, `min_enclosure`, `min_opp_pairs`） |
| `fil.trace` | `ScoreFieldF32`, `VolumeF32` (`ridge`), `VectorField3F32` (`dir1`), `VolumeF32` (`verify_filt`), opt `MaskBool` (`excl`) | `TrackSet` | 共享连续 3D 折线追踪器（`z_seed`, `z_cont`, `min_arc_nm`, `min_straightness`, `min_verified_z`） |
| `fil.bridge` | `TrackSet`, `VolumeF32` (`verify_filt`), opt `MaskBool` (`excl`) | `TrackSet` | 1-DOF 衬度验证 Euler Elastica 断口补全（`max_gap_nm`, `max_angle_deg`, `max_lat_nm`, `min_bridge_z`, `max_bridge_frac`） |
| `fil.anchor_propagate` | `TrackSet`, `MaskBool` (`anchor`) | `TrackSet` | 计算每条轨迹的 `in_anchor_nm`、`anchor_hops`、外延长度并打标/筛选 |
| `fil.rasterize` | `TrackSet`, opt `MaskBool` (`excl`) | `MaskBool` / `LabelsU16` | 将 `TrackSet` 光栅化为体素掩膜或按 ID 着色的标签栈（`radius_nm`, `include_bridged: bool`） |
| **`vol.expr`** | `inputs: Map<Ident, VolumeF32 \| ScoreFieldF32 \| MaskBool>` | `VolumeF32` 或 `ScoreFieldF32` 或 `MaskBool`（由 `output_type` 显式声明！） | **安全沙箱化体数据向量公式求值器**（`expr: String`, `output_type: volume\|score\|mask`） |
| **`track.filter`** | `TrackSet`, opt `fields: Map<Ident, VolumeF32 \| MaskBool>` | `TrackSet` | **安全沙箱化轨迹表公式筛选与打分器**（`where: String`, opt `score_expr: String`, `top_k`） |

### 4.3 安全沙箱化公式 DSL 精确规范（`vol.expr` & `track.filter`）
**设计原则**：纯 Rust 递归下降解析器 -> 类型检查 + 常量折叠 -> 扁平化栈式字节码（`Vec<Instr>`）-> Rayon 按 Z-slice 分块求值（零堆分配、零动态代码、100% 终止保证）。

1. **严格无图灵完备文法（EBNF）**：
   - 字面量：`f32` 数值、`true`/`false`、显式物理常量（不支持隐式像素单位混算！）
   - 运算符：`+ - * /`（安全除法 `a / b` 在 `|b| < 1e-12` 时返 `0.0` 或由 `safe_div(a,b,fallback)` 控制，杜绝 NaN 扩散）、比较 `< <= > >= == !=`、逻辑 `&& || !`、三元 `cond ? a : b`
   - 确定性纯函数白名单（20 个数学/统计原子）：
     - 标量/逐体素：`abs, sqrt, exp, log, pow, min, max, clamp, sigmoid, logit, tanh, step, smoothstep, lerp, isfinite, nan_to_zero`
     - `track.filter` 专属轨迹采样聚合（只读 `fields` 沿轨迹采样）：`mean(f), median(f), min_along(f), max_along(f), frac_gt(f, thr), frac_in(mask), len_in(mask), start_in(mask), end_in(mask)`，以及内置只读轨迹字段：`length_nm, detected_length_nm, bridged_length_nm, bridge_frac, straightness, verified_z, mean_score, mean_flank_contrast, nematic_order, anchor_hops, abs_uz, az_deg, mean_x_nm, mean_y_nm, mean_z_nm`！
2. **物理单位与 `VolumeFrame` 强约束**：
   - `vol.expr` 执行前强制调用 `VolumeFrame::check_compatible_with` 验证所有输入体素场具有完全一致的 `dims` 与 `apix_a`（误差 `< 1e-3`）；
   - 所有长度/距离变量名强制带单位后缀（`_nm`, `_deg`），彻底防止 Agent 把 Å/nm/vox 搞混；
   - 输出接入 `seg.cut_unary` 等强类型节点时，强制要求显式声明 `output_type: "score"` + 走 `seg.score_to_logodds` 转换，绝不破坏现有强类型护栏！
3. **沙箱硬配额（Compile-Time 静态拒绝，运行前拦截）**：
   - 表达式长度 `<= 2048` 字节，AST 节点数 `<= 128`，嵌套深度 `<= 16`，输入绑定数 `<= 8`，**严禁循环、递归、赋值、文件/网络/环境变量访问**；
   - 内存预算纳入现有 `artifacts::memory::check_budget`（`vol.expr` 仅分配 1 个输出缓冲 `4 bytes/vox`，逐体素流式评估，对 `512×512×128` 耗时 `< 90 ms`！）；
   - **面向 Agent 的结构化自愈报错**：语法/类型/变量名错误返回精确列号 + 可用变量清单 + 合法函数白名单 JSON（如 `{"code":"E_EXPR_UNKNOWN_IDENT","col":14,"ident":"edtt","available":["occ","ctr","ribo","edt_mem"]}`），让外部 Agent 1 轮即可自动修正！
4. **配方序列化与批量复用**：
   - 整条 `tmv_pipeline` JSON（含 `vol.expr` / `track.filter` 公式字符串、模型 SHA256、物理像素尺寸）自动写入 `.autoseg.json` / `.tmv-meta.json`，用户/Agent 满意后直接 `tmv pipeline run recipe.json --bind input=tomo_001.mrc` 批量复跑 100 套数据！

---

## 5. 关键失效模式、边界陷阱与精确缓解（≥6 个）

| # | 具体陷阱与失效场景 | 精确缓解机制 |
|---|---|---|
| 1 | **缺失楔 Z 破口 + 管端开口导致 `flood_fill` 漏水**（微绒毛底端敞开、顶部缺失楔膜断裂，3D 泛洪瞬间淹没全图） | 放弃 3D 泛洪，采用 **XY 平面 16 射线围合度 + 对向壁直径配对**（`geom.enclosed_lumen`），天生免疫 Z 破口和单端开口；再叠加内/外中位密度差过滤空冰缝（如 `U1`）。 |
| 2 | **共线噪音接龙幻觉（Daisy-Chaining）**：高密度细胞质里 4 个短噪点碰巧排成一线被连成长丝 | 三重硬锁：(a) 1-DOF 桥接要求 $Z_{\text{bridge}} \ge 1.65$ + 连续负值跨度 $\le 7.5\text{ nm}$ + 横向脊峰对比度 $\ge 0.25$；(b) `bridged_nm / total_nm <= 0.30` 且禁止连续两桥相接；(c) 每次上线前必过 `null42/null34` 真实相位随机空测 `== 0` 轨迹门禁。 |
| 3 | **平行 10 nm 束跨丝误连（Track Hopping）**：断口处斜跨 `6–10 nm` 连到隔壁平行丝形成“之字形错链” | 严格限制侧向偏移 $\delta_\perp \le 4.5\text{ nm}$（$< 0.45 \times 10\text{ nm}$）、端点不穿 `excl`、且全局度-1 最大权匹配优先配对 $\delta_\perp \approx 0$ 的正对本丝断段。 |
| 4 | **破坏 Arp2/3 `70°` 分支与交叉微丝**：若允许大角度连接或强制共线合并，会砍断真实胞内网状分支 | 桥接仅在端点-端点且 $\theta \le 24^\circ$ 执行；大角度侧枝作为独立轨迹保留，额外输出只读 `BranchJunction` 拓扑边表，绝不破坏交叉与分支结构。 |
| 5 | **桥接段污染下游 STA 挑颗粒与分子 Docking**：把低信噪比插值桥段喂进 `tmv dock` 或 `tmv sta` 导致模型拟合到空冰上 | 逐点记录 `PointOrigin::{Detected, Bridged}`；`fil.rasterize` 与 `tmv dock --target track` 默认标注或仅在 `Detected` 段采样，且在 JSON 报告中公开 `bridgedLengthFraction`。 |
| 6 | **Agent 写错公式导致 NaN/Inf、除零、OOM 或单位错位**：外部 Agent 在 `vol.expr` 里写 `1 / edt_mem` 或把 `ScoreField` 直接塞给 `cut_unary` | 静态 AST 预算拦截（`<= 128` 节点、`<= 16` 深度、无循环）；安全除法 + 全程 `isfinite` 清洗；所有几何属性强制带 `_nm`/`_deg` 单位后缀；强类型 `PortType` 阻止未标定场直连 `cut_unary`；统一走 `memory::check_budget`。 |
| 7 | **相邻微绒毛之间的狭长空冰缝（`Nav34 U1`）被误判为管腔**：两根相邻微绒毛的外壁在中间夹出一条 50 nm 宽的冰缝，双侧也有平行膜 | `geom.enclosed_lumen` 增加**膜内/外侧物理极性检验**（微绒毛管腔内存在细胞质/蛋白填充，其 `mean(pos_std)` 显著高于空冰背景 `> +0.15 SD`，或利用微绒毛顶端圆帽凸面朝向指向管腔内侧），同时与 `enclosed_lumen` 连通的尖端封帽体素优先作为正锚点！ |

---

## 6. MVP 优先分阶段实现路线与量化验收标准

### 实施路线（紧接当前 M0–M3 消融闭环）
- **Phase 0（Day 1–2，~350 LoC）— L1 通用 1-DOF Euler Elastica 断口补全 (`rods.rs`)**：
  - 实现 `bridge_collinear_tracks(...)` + 最大权度-1 匹配 + `PointOrigin` 逐点溯源 + `local_nematic_order` 计算；
  - 加入当前消融矩阵，实测 `M_best` vs `M_best + ElasticaBridge` 在 `DS-10002 00012`、`Nav42`、`Nav34`、`null42`/`null34` 上的净提升！
- **Phase 1（Day 2–3，~300 LoC）— L2 通用缺失楔免疫管腔提取与声明式 `--anchor` (`autoseg/lumen.rs` + `rods.rs` + `cli.rs`)**：
  - 实现 `geom::extract_enclosed_lumen`（XY 16-射线围合度 + 对向壁配对 + 密度极性校验）+ 轨迹图有界 BFS 锚定传播；
  - 接入 `tmv autoseg --filament-anchor` 与 UI 3 个简洁预设。
- **Phase 2（Day 3–5，~800 LoC）— L3 MCP 沙箱公式求值器与细丝算子族 (`pipeline_dag/expr.rs` + `contract/ops.rs` + `pipeline_dag/ops_exec.rs`)**：
  - 新增 `PortType::{VectorField3F32, TrackSet}`；实现纯 Rust 字节码沙箱求值器 `vol.expr` & `track.filter`；注册 `fil.whiten_dog`, `fil.line_scan`, `fil.net_score`, `geom.enclosed_lumen`, `fil.trace`, `fil.bridge`, `fil.anchor_propagate`, `fil.rasterize`；更新 `docs/mcp.md` 与端到端 MCP 单测。
- **Phase 3（Day 5–6）— 全量真实数据回归 + 3D 论文出图 + Docking 复跑**：
  - 跑完整消融表、重出 `Nav42` / `Nav34` 3D 图与 `6BNO.pdb` docking、验证 `TS_041_B` 膜非回归 `SD@2nm >= 0.54`。

### 量化验收门禁（Hard Acceptance Gates）
1. **真实盲测 `DS-10002 Run 00012`（无锚定 L1 默认模式）**：`ElasticaBridge` 相比不桥接版本，中位单 ID 轨迹长度提升 `>= +15%`，`Skeleton Recall @ 3.5 nm >= 75%`，`Masked F1 >= 74%`（绝不掉点）。
2. **真实相位随机化空测（`null42` & `null34`）**：开启 `ElasticaBridge` 后仍严格 `<= 1` 条假轨迹（`< 0.05%` FP）。
3. **`Nav34` 微绒毛（L2 `--anchor lumen`）**：`MV1/MV2/MV3` 主干 + 根部连续丝回收 `>= 90%` 肉眼可见主丝，右侧非连通细胞质杂丝清零率 **`>= 95%`**，`U1` 冰缝 `= 0` 条。
4. **`Nav42` 微绒毛（7.63 Å/px）**：顶部与中部微绒毛内 10 nm 平行丝根根分明且端到端连通，无束间粘连。
5. **L3 `vol.expr` & `track.filter` 性能与安全**：`512×512×128` 体积求值 `< 0.25 s`，额外内存 `< 200 MB`；10+ 安全单测覆盖除零、NaN、深度超限、未知变量、跨 frame 拒绝与非法边类型拒绝。
6. **膜分割零回归**：`TS_041_B` `SurfaceDice@2nm >= 0.543`。
