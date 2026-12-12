# Stage 2 Merged Architecture Specification (`v1`)
**主题**：`tmv` 三级逐级继承残差金字塔（`bin4 -> bin2 -> bin1`）、1-DOF 衬度验证细丝断口补全、三态通用解剖锚定与 L3 MCP 沙箱公式 DSL

> 本融合稿综合三方盲设计（Party A: Antigravity, Party B: Claude `claude-fable-5-2`, Party C: Codex `gpt-6.2-astra`）并正式纳入用户最新明确的 **Pillar 0（`bin4 -> bin2 -> bin1` 逐级继承与残差查漏补缺金字塔）**，作为单一、自洽、可直接落地的工程规格提交 Stage 3 三方独立盲审。

---

## 1. 三方方案对比与冲突裁决矩阵

| 架构维度 | Party A (Antigravity) | Party B (Claude `fable`) | Party C (Codex `astra`) | **融合裁决与来源归属** |
|---|---|---|---|---|
| **核心数据抽象** | `ThinFilamentTrack` 扩展 `point_origin` | `TrackSet(v2)` + `FilGraph` + 静态列 schema | 不可变 `FilamentGraph` 严格分离三类事实：`Detected` / `VerifiedGap` / `TrackSelection` | **采纳 Codex + Claude**：不可变 `Detected` 片段 + 显式 `FilGraph` 边表 + 只读 `TrackSelection` 视图 + `TrackSet` 静态列 schema，彻底避免破坏原始检测。 |
| **断口补全候选与路径** | 端点空间哈希 + 3D 三次 Hermite（小转角 Elastica），无全图 PDE | 端点 PCA 12 nm + 三次 Hermite（含 `τ∈{0.7,1,1.3}` 与 `δ≤1.5nm` 局部搜索） | 端点 12 nm PCA + 稳定度检验 + **唯一冻结三次 Hermite 曲线**（冻结后禁重定位/调参） | **采纳 Codex 冻结曲线 + Claude 几何门控**：几何先定唯一冻结三次 Hermite 曲线（零路径自选择偏差，首版不做 `τ/δ` 搜索），侧向偏移门 `min(4.5 nm, 0.4·s_nn)` 严防平行束串道。 |
| **1-DOF 零假设标定** | 全局解析 `verify_block_sd * sqrt(24/d)` | **逐候选局部同取向确定性平移 Decoy Null**（32→256 条）+ BH-FDR + 10 nm 分块均匀性 | 离线域标定带状协方差 $C$ + 999 组合成负控体 + **端部溢出保护带 $h$** | **主采 Claude 局部确定性 Decoy Null + 融入 Codex 端部保护带 $h$ 与双半段/分块均匀性**：对陌生客户显微镜开箱零标定即可工作、自动抵消 `1.93×` 胞质噪底与缺失楔；离线合成/移植空缺口挑战集作为 CI 强验收门禁而非运行时阻塞依赖。 |
| **全局匹配与分支** | 端点度-1 最大权匹配 + 桥占比 ≤30% | 端点度-1 最大权匹配（≤16 边 bitmask DP）+ 独立 `Junction{Branch}` 边 | 端点度-1 一般图最大权匹配 + **次优边差值 `<0.5` 判 `Ambiguous`** + 独立 `JunctionCandidate` | **三方合璧**：端点度-1 确定性匹配 + Codex 歧义边退避（`Ambiguous` 留空）+ Claude/Codex 独立 `Junction` 边（保护 70° Arp2/3 分支，不合并 track）+ 防接龙约束（单桥 ≤ 任一支撑段长，总桥长 ≤30%，禁连续两桥）。 |
| **开口与缺失楔管腔提取** | XY 16 射线围合度 + 对向壁配对 + 密度极性 | **广义 Winding Number（GWN）**3 nm FFT Poisson 求解（`w=0.5` 开口自封，`w=0.67` 抗缺失楔）+ `geom.enclosure` 回退 | **三态 `AnchorRegion { inside, unknown, outside }`** + 局部截面鲁棒椭圆拟合（需粗轴/种子） | **采纳 Codex 三态区域语义 + Claude GWN 零点击主引擎 + Party A XY 围合度回退 + Codex 截面椭圆精修**：不写死微绒毛，零点击靠 GWN 识别开放管腔，歧义/薄弱边界诚实标 `unknown`，用户可选点选轴线精修。 |
| **L3 MCP 公式 DSL 与安全** | 纯 Rust 栈字节码 `vol.expr` + `track.filter` | 寄存器字节码 + **量纲指数向量 `Unit`** + 无 FMA 跨平台逐位一致 + `vol.as` 语义护栏 | Pratt 解析器 + **不可伪造 `VerifyField`** + `safe_div` + `nm/vox` 静态单位检查 `E_UNIT` + single-flight 缓存键 | **采纳 Claude + Codex 最严安全模型**：Pratt 解析 -> 类型与物理单位静态校验 -> 无循环寄存器字节码 -> CPU 4096-chunk 并行求值；`VerifyField` 不可伪造、`vol.expr` 降级为裸 `Volume` 需 `vol.as` 恢复、默认 `nan_policy=error` + `safe_div`。 |
| **多尺度金字塔（Pillar 0，用户新明确要求）** | （原未做逐级继承残差） | （原 Context 未含） | （原 Context 未含） | **新增 Pillar 0 核心主干**：真正的 **`bin4 -> bin2 -> bin1` 逐级继承 + 残差查漏补缺金字塔**（粗层定主干 -> 中层继承拆束+查漏补缺 -> 原生 `bin1` 继承主干+受限壳层高频微小结构查漏补缺），全流程显式保留 `ScaleOrigin` 溯源！ |

---

## 2. 系统总体架构与数据流

```text
                       同一进程原生 Rust 执行引擎（Tauri GUI / CLI / MCP 共用注册表）

┌─────────────────────────────── Pillar 0: bin4 → bin2 → bin1 逐级继承残差金字塔 ───────────────────────────────┐
│  [Level 0: bin4 ~15–20 Å/px]  高信噪比定主干: TmvSegNet-M(coarse) + WhitenedDoG/TmvSegNet-F(coarse)             │
│       │  输出: MacroMembrane, MacroTrunks(高置信主干), CoarseOrientationField                                 │
│       ▼  (向下继承不可丢弃的主干坐标与方向先验，绝不让高噪底层把主干切碎)                                      │
│  [Level 1: bin2 ~7.5–10 Å/px] 继承 + 拆束 + 中尺度查漏补缺:                                                   │
│       │  (a) 膜精细化 + 测地修补  (b) 主干包络内 10nm 平行束拆分  (c) 未覆盖区残差发现(细孤丝/弱膜尖端/分支)   │
│       ▼  输出: MesoMembrane, DetectedTracks(含 ScaleOrigin), VerifyField(域不变白化 DoG)                      │
│  [Level 2: bin1 ~3.8–5 Å/px, 可选/按需] 继承 + 壳层受限高频查漏补缺:                                          │
│       │  仅在 EDT(MesoMembrane ∪ MesoTracks) ≤ 25 nm 物理壳层内运行高频残差检出（3–6 nm 侧向桥/双层膜精修）   │
└───────┼──────────────────────────────────────────────────────────────────────────────────────────────────────┘
        ▼
┌─────────────────────────────── Pillar 1: L1 通用 1-DOF 断口补全与轨迹图 ──────────────────────────────────────┐
│  DetectedTracks(不可变) ──► fil.propose(冻结三次Hermite) ──► fil.verify(端部保护带h + 局部同向Decoy Null)     │
│                         ──► fil.link(度-1最大权匹配 + 歧义退避 + 独立Junction分支) ──► FilamentGraph          │
└───────┼──────────────────────────────────────────────────────────────────────────────────────────────────────┘
        ▼
┌─────────────────────────────── Pillar 2: L2 通用三态解剖锚定（默认关闭，零样品假设）──────────────────────────┐
│  MembraneMask ──► geom.tube_lumen(GWN主 / XY-enclosure回退 / section_lumen精修) ──► AnchorRegion{in,unk,out} │
│  FilamentGraph × AnchorRegion ──► fil.measure ──► fil.reach(有界BFS) ──► TrackSelection(带理由，不删原丝)     │
└───────┼──────────────────────────────────────────────────────────────────────────────────────────────────────┘
        ▼
┌─────────────────────────────── Pillar 3: L3 MCP 沙箱公式与可复现 Recipe ──────────────────────────────────────┐
│  tmv_pipeline / tmv_op: 全部上述原子算子 + vol.expr + track.expr + track.filter (Pratt+Unit静态校验+字节码)   │
│  产出: .labels.tif + .tracks.json + .autoseg.json + 可跨 100 套数据批量重放的 .tmv-recipe.json                │
└──────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

**明确拒绝（Non-Goals）**：
1. 拒绝全图 $\mathbb{R}^3 \times S^2$ Fast Marching（~100 GB 内存 + 路径自选择偏差）；拒绝纯 Tensor Voting 补全（无数据项易幻觉）；拒绝黑盒学习式 Linker；拒绝 NP-hard Multicut。
2. 拒绝在 `bin1` 全体积（动辄 `1024³` = 4 GB/份）盲跑 3D U-Net 或全图 136 方向扫描——`bin1` **严格限制在由 `bin4/bin2` 继承而来的解剖壳层 ROI 内做高频残差查漏补缺**！
3. 拒绝在 L1 默认流程里硬编码任何微绒毛/晶格间距常数；拒绝引入 Python/Lua/WASM 通用脚本后端。

---

## 3. Pillar 0 — `bin4 -> bin2 -> bin1` 逐级继承与残差查漏补缺金字塔

### 3.1 设计哲学：物理尺度自适应，逐级“继承不丢干 + 拆束 + 残差补漏”
输入体数据原生采样 $a_0$（Å/px）可能位于任意档位（如 `Nav34` 原生 `15.25 Å/px`，`Nav42` 原生 `7.63 Å/px`，`Nav42 bin1` / `B134 bin1` 原生 `3.81–7.21 Å/px`）。金字塔严格按**物理分辨率（Å/px）**而非文件名字自动激活对应层级，**绝不做无意义的低分辨率上采样**：

| 物理层级 | 目标采样 | 激活条件 | 继承关系与核心职责 | 内存与耗时预算 |
|---|---|---|---|---|
| **L0 (`bin4` 粗层)** | `15–20 Å/px` | 总是激活（若 $a_0 < 15\text{ Å}$，精确 `2×/4×` box-bin；若 $a_0 \ge 15\text{ Å}$ 直接运行） | **高信噪比定主干**：(1) 膜粗概率场与大骨架；(2) 域不变 3D 白化 DoG + 偏轴 RMS + 可选 `TmvSegNet-F(coarse)` 抓出高信噪比长主干 `Trunks_L0`、主束包络 `Env_L0` 和低噪主切向场 `Dir_L0`。 | `< 200 MB`, `< 8 s` |
| **L1 (`bin2` 中层)** | `7.5–11.5 Å/px` | 当 $a_0 \le 11.5\text{ Å/px}$ 激活 | **继承 + 拆束 + 中尺度残差查漏补缺**：<br>1. **膜继承精修**：已验证的 2 级膜金字塔（`TmvSegNet-M` + 测地恢复）；<br>2. **主干包络内拆束（Bundle Splitting）**：在 `Env_L0`（如 `Nav42` 微绒毛束内）利用 `Dir_L0` 锁定的主轴方向做高分辨 3D 白化 DoG + 横向脊峰 NMS 拆分，将 `bin4` 糊成一块的 10 nm 平行丝逐根分离并追踪；对于 `Env_L0` 中低信噪比单丝，因方向被 `Dir_L0` 约束在 $\pm 18^\circ$ 锥内（自由度从 136 降至 ~7），阈值合法降低且无杂毛；<br>3. **中尺度残差查漏补缺（Meso Residual Discovery）**：在 `Env_L0` 之外（排除已有膜/微管）独立运行完整 136 方向扫描 + 神经精检，把 `bin4` 均值化抹平的孤立细丝、短侧枝和弯曲末端补进 `TrackSet`；<br>4. **主干保底继承**：若某条高置信 `Trunks_L0` 在 `bin2` 因局部噪声未能拆出子丝，保留其 `Bin4Inherited` 标记作为粗主干（绝不因升分辨率反而丢主干！）。 | `< 1.2 GB`, `< 35 s` |
| **L2 (`bin1` 原生高频层)** | `3.5–6.0 Å/px` | 当 $a_0 \le 6.0\text{ Å/px}$ 且用户/模式开启高频细化时激活 | **继承主干 + 壳层受限高频残差发现**：<br>1. **只读继承 L0+L1 全部膜与细丝骨架**（锁定不破坏）；<br>2. **物理壳层门控 ROI**：仅在距已继承膜/细丝 `EDT <= 25 nm` 的薄壳层内分块（`128³` tile 流式）运行高频带通 DoG（`σ1=1.0 nm, σ2=2.0 nm`）与短跨桥/细连杆检测（`length ∈ [8, 35] nm`，专门捕获 `3–5 nm` 膜-微丝侧向桥联蛋白 myosin-1a、桥粒 cadherin 细杆、双层膜两叶边界精修）；<br>3. **严格单独归类与溯源**：`bin1` 新检出的 3–5 nm 短连杆记为 `Crosslinker / FineBridge` 独立子类或 `ScaleOrigin::Bin1Residual`，绝不混入长 F-actin 长度统计。 | `< 1.0 GB` 流式, `< 25 s` |

### 3.2 `TmvSegNet-F` 密度门控局部标注修复（配合金字塔训练）
针对先前实测发现的 `DS-10002` 40 nm 盲目忽略带导致网络退化为 40 nm 粗包络的缺陷，在训练管线中确立**密度门控局部标注不变量**：
- 真实 `DS-10002` 输入统一先过域不变 3D 分块分位数方向白化 DoG `w`；
- 有效监督掩膜改为：`valid_occ = (occ == 1) | (w < 0.15) | (dist_to_gt > 40 nm)`——所有 `w < 0.15` 的 5 nm 束间暗谷强制作为**明确负样本（0）**，仅忽略 `dist <= 40 nm` 且 `w >= 0.15` 的未标亮脊（忽略比例从 `61%` 精准收缩至 `~18%`）；
- 在真实已标微丝体素（`occ == 1`）上强制监督 `mem_target = 0, ribo_target = 0`，根除竞品头误压真丝；
- `TmvSegNet-F` 粗网（L0, `15–20 Å`）与细网（L1, `9–13.5 Å`）分别服务 L0 主干定位与 L1 拆束/残差查漏补缺，并在消融矩阵中与纯经典金字塔头对头 PK。

---

## 4. Pillar 1 — 科学诚实的 1-DOF 断口补全与轨迹图（Universal L1）

### 4.1 三事实分离的数据模型（不可变 `Detected` + 显式 `FilGraph` + 只读视图）
```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ScaleOrigin { Bin4Inherited, Bin2Split, Bin2Residual, Bin1Residual }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum PointProv { Detected, VerifiedBridge }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum EdgeKind { VerifiedGap, AmbiguousGap, RejectedGap, JunctionCandidate, ConfirmedJunction }

pub struct BridgeProof {
    pub id: u32,
    pub ends: [(u32, End); 2],
    pub curve_nm: CubicHermite3,      // 冻结路径，禁止验证阶段再拟合
    pub gap_nm: f32,
    pub usable_nm: f32,               // 扣除两端溢出保护带 h 后的有效检验弧长
    pub bend_deg: f32,
    pub kappa_max_inv_nm: f32,
    pub t_obs: f32,                   // 冻结路径 1-DOF 均值统计量
    pub decoy_med: f32,
    pub decoy_mad: f32,
    pub z_gap: f32,                   // (t_obs - decoy_med) / (1.4826 * decoy_mad)
    pub p_emp: f32,                   // 有限样本秩检验 (1 + #{T_decoy >= t_obs}) / (K_valid + 1)
    pub q_bh: f32,                    // 全体积 M 个候选 BH-FDR
    pub k_valid: u16,
    pub half_means: [f32; 2],         // 有效弧长两半段均值（须均为正）
    pub max_block_share: f32,         // 10 nm 分块最大单块贡献占比（<= 0.60）
    pub kind: EdgeKind,
    pub reject_reason: Option<RejectReason>,
}
```
- **不可变性**：原始 `Detected` 片段 ID、坐标与长度永久保留，只追加 `FilGraph { bridges, junctions }` 边表；每条拼接路径分别输出 `detected_nm`、`bridged_nm`、`span_nm`。
- **防下游污染**：`tmv sta --marks`、`tmv dock --target track` 与定量密度采样**默认仅消费 `PointProv::Detected`**；显式传 `--include-bridged` 才包含桥段且保留逐点来源；GUI 桥段以虚线绘制，点击显示 `BridgeProof`。

### 4.2 冻结三次 Hermite 候选生成（纯几何门控，零路径自选择偏差）
1. **稳定外向切向**：沿每条 `Detected` 片段末端 `12 nm` 弧长做 PCA 估计外向单位切向 $\mathbf{t}$；同时比较 `8 nm` 与 `12 nm` 估计夹角，差值 `> 15°` 判端点不稳定、退出桥候选。
2. **空间哈希候选枚举（格宽 `40 nm`）**：仅枚举不同轨迹的原始端点对 `(a, b)`，距离 $d = \|b - a\|_{\text{nm}}$、弦向 $\hat{\mathbf{c}} = (b-a)/d$，要求同时满足：
   - 间隙：$6\text{ nm} \le d \le \min(G_{\max}, \min(L_a, L_b))$（默认 $G_{\max} = 40\text{ nm}$，硬上限 `60 nm`；桥不得长于任一支撑片段）；
   - 共线弯折：$\angle(\mathbf{t}_a, \hat{\mathbf{c}}) \le \theta_{\max}$ 且 $\angle(-\mathbf{t}_b, \hat{\mathbf{c}}) \le \theta_{\max}$（默认 `22°`，源自 `FilamentClass` 预设，不绑定样品）；
   - 平行束防串道侧移：$\delta_\perp \le \min(4.0\text{ nm} + d\tan 8^\circ, \, 0.40 \cdot s_{\text{nn}})$（$s_{\text{nn}}$ 为 30 nm 内最近平行邻丝间距）；
   - 唯一冻结曲线：$\gamma(u) = h_{00}(u)a + h_{10}(u)d\mathbf{t}_a + h_{01}(u)b + h_{11}(u)d(-\mathbf{t}_b)$；检查无倒退、无穿 `excl`（膜/微管）、无距平行第三丝 `< 4.0 nm`、最大曲率 $\kappa_{\max} \le 1/R_{\min}$。**路径冻结后严禁做横向重定位或调 `τ` 追高分！**

### 4.3 端部保护带 + 局部同取向确定性 Decoy Null（开箱零标定 + 抗胞质/缺失楔）
1. **严格隔离端部溢出（Codex 护栏）**：从 `VerifyField`（不可伪造的 3D 白化 DoG + 偏轴 RMS 均衡场）沿冻结 $\gamma(s)$ 按 `≤ 1.0 nm` 三线性采样；**两端各裁掉 DoG 溢出保护带 $h = \max(3.5\text{ nm}, 1.5\sigma_2) \approx 4.8\text{ nm}$**，确保检验完全独立于端点检测数据。若裁剪后 `usable_nm < max(6.0 nm, 3 * vox_nm)`，直接返 `InsufficientEvidence`（粗采样下过短的缺口诚实弃权，绝不强判）。
2. **1-DOF 统计量与均匀性**：
   - 主统计量 $T_{\text{obs}} = \frac{1}{K}\sum_{k=1}^K \Big(V(\gamma(s_k)) - 0.5\big(V(\gamma(s_k)+r_\perp\mathbf{w}_1) + V(\gamma(s_k)-r_\perp\mathbf{w}_1)\big)\Big)$（带横向脊-谷对比的固定 1-DOF 线平均，$r_\perp = 4.5\text{ nm}$；单侧检验 $H_0: A \le 0$ vs $H_1: A > 0$）；
   - 均匀性双保险：有效弧长等分两半均需 `> 0`；按 `10 nm` 分块时 `min_b z_b >= -1.0` 且 `B >= 2` 时最大单块占比 `<= 0.60`（彻底击毙“空缺口正中一颗核糖体”假桥！）。
3. **局部同取向确定性平移 Decoy Null（Claude 护栏，无 RNG）**：
   - 将冻结曲线 $\gamma$ **纯平移（保持三维取向与缺失楔完全一致！）**到垂直于 $\hat{\mathbf{c}}$ 的局部圆环网格：一期 `r ∈ {12, 16, 20, 24} nm × 8 角 = 32` 条；通过初筛的候选加密至二期 `r ∈ [12..40] nm` 共 `192` 条；
   - 凡触碰 `excl`、越界或距任意已有 `Detected` 轨迹 `< 5 nm` 的 decoy 作废；若 `K_valid < 16` 诚实判 `Undetermined` 拒绝（fail-closed）；
   - 计算 $Z_{\text{gap}} = (T_{\text{obs}} - \text{med}_k T_k) / (1.4826\cdot \text{MAD}_k T_k)$ 与有限样本秩 p 值 $p_{\text{emp}} = (1 + \#\{T_k \ge T_{\text{obs}}\}) / (K_{\text{valid}} + 1)$；
   - **全部满足才进入匹配图**：(a) 全体积候选 BH-FDR `q <= 0.01`（配 `Z_gap >= 2.6`）；(b) `T_obs` 严格大于全部一期 32 条有效 decoy；(c) 通过双半段与分块均匀性检验。

### 4.4 冲突消解、歧义退避与分支保护
- **全局端点度-1 最大权匹配**：每条通过检验的桥赋权 $w_{ij} = Z_{\text{gap}} - 0.03\,d - 8.0\,E_{\text{bend}}$。连通分量 `<= 16` 边用确定性 bitmask DP 求全局最优，`> 16` 边用 `(w desc, id asc)` 确定性增广匹配。
- **歧义退避（Codex 护栏）**：对每条入选边 $e$，临时移除 $e$ 重算该连通分量最优权 $W_{-e}$；若 $W - W_{-e} < 0.5$（说明存在势均力敌的替代配对，如平行束歧义），将 $e$ 标为 `AmbiguousGap` 并留空，不强行编造拓扑！
- **防接龙（Anti-Daisy-Chain）**：只运行一轮匹配（桥中点绝不作新种子）；任一合并链 `bridged_nm / total_nm <= 0.30`，且两桥之间必须夹有 `>= max(24 nm, 相邻桥长)` 的 `Detected` 实测段。
- **交叉与 Arp2/3 分支保护**：交叉丝（`|dot| < 0.78`）独立保留 ID；端-侧邻近（`<= 10 nm`、夹角 `55°–85°`）记为独立 `JunctionCandidate` 边，绝不合并 track，也不拉直分支；直线度仅逐 `Detected` 段评估。

---

## 5. Pillar 2 — 通用三态解剖锚定（Universal L2，零微绒毛过拟合）

### 5.1 三态 `AnchorRegion` 抽象
```rust
#[repr(u8)]
pub enum RegionState { Outside = 0, Inside = 1, Unknown = 2 }

pub struct AnchorRegion {
    pub state: Vec<RegionState>,   // 与 VolumeFrame 对齐
    pub confidence: Option<F32Buf>,// 如 GWN 调和值 w(x) 或围合度
    pub frame: VolumeFrame,
    pub construction: RegionConstruction, // 完整构造参数与质量诊断
}
```
所有解剖约束统一表达为 `AnchorRegion × Relation × BoundedReach`，**零“微绒毛”专属代码**：
- **4 种通用区域构造器**：
  1. `geom.tube_lumen`（零点击默认）：**广义 Winding Number（GWN）**在 ~3 nm 降采样网格经 3D FFT 解 Poisson 方程 $\Delta w = \nabla\cdot(\mathbf{n}\delta_S)$（Claude 算法）：
     - `geom.surfels` 取膜中面法向 -> `geom.orient` 按切平面偏移 `<= 1.5 vox` 拆开贴合相邻膜并做 Hoppe MST 定向（凹侧判内，平面分量标 `Unoriented`）-> `geom.winding` 求 $w(x)$；
     - **三态映射**：`Inside: w >= 0.52`、`Unknown: 0.35 <= w < 0.52`（含开口过渡带与 `Unoriented` 邻域）、`Outside: w < 0.35`；
     - **自然免疫缺失楔与一端开口**：闭合腔 $w\approx 1$，开口基部端面 $w\approx 0.5$ 自然封口，$\pm 60^\circ$ 缺失楔丢失 1/3 管壁仍保持 $w\approx 0.67 > 0.52$，相邻两管之间的胞外窄冰缝（如 `Nav34 U1`）$w\approx 0$！
     - **自动回退**：若 GWN 定向失败（`Unoriented` 占比 >50%），自动切 `geom.enclosure`（剔除缺失楔 Z 锥的 XY 平面 16-射线围合度 + 对向壁配对 + 膜内外中位密度差验证，Party A 算法）并在诊断中明示。
  2. `geom.section_lumen`（轴线引导精修，Codex 算法）：当用户/Agent 提供粗轴或 2+ 管内点击点时，沿轴每 `2–3 nm` 建垂轴标架发 48 射线鲁棒拟合椭圆，显式输出 `VirtualEndPlane` 与边界 `Unknown` 不确定带。
  3. `geom.shell(mask, lo_nm, hi_nm)`：任意膜/表面的物理距离壳层（适用于皮层肌动蛋白、核纤层、线粒体膜旁、突触致密区）。
  4. `geom.region(mask | roi)`：任意闭合腔、手绘掩膜、外部导入标签或 `vol.expr` 布尔掩膜。

### 5.2 有界图连通传播（`fil.measure` + `fil.reach`）
- `fil.measure(FilamentGraph, AnchorRegion)` 以不可变 `Detected` 片段为行，计算 `detected_nm, inside_nm, unknown_nm, frac_in, min_surface_nm, start_in, end_in, local_nematic_order`；
- `fil.reach(FilamentGraph, seed_selection, via=[VerifiedGap], max_hops=1, max_outside_nm=200nm)` 从满足种子条件（如 `inside_nm >= 20nm && unknown_nm <= 10nm`）的片段出发，沿已验证桥（默认禁跨交叉和未确认分支）做有界 BFS；
- **非破坏式输出**：所有未入选轨迹仅标记 `selected=false`（GUI 淡显，CLI/JSON 保留完整原始表），随时可零重算切换筛选条件！
- **三界面统一**：Desktop UI 提供零术语句式`保留 [起始于|穿过|连接到|距边界≤__nm] [膜管内部|封闭腔内部|膜附近|手绘区域] 的丝` + `补全短断口（最大 __ nm）`；CLI `--filament-bridge auto|off --filament-anchor none|lumen|shell:0..40nm|mask:p.tif`；MCP L1 默认无锚点、仅在 `hints[]` 提示可选锚定，L2/L3 完整开放。

---

## 6. Pillar 3 — L3 MCP 沙箱化公式 DSL 与原子算子族

### 6.1 强类型 `PortType` / `SlotValue` 扩展（`contract/ops.rs` + `pipeline_dag/types.rs`）
在现有 8 种类型上新增 7 种语义严格隔离的类型（复用 `F32Buf` spill 机制与 `Arc<T>` 零拷贝共享）：
- `VerifyField`（**不可伪造物理验证场**：仅由 `fil.evidence` / `fil.detect` 构造，含预处理版本、极性、帧与噪声标定摘要；任意 `vol.expr` 绝不能冒充！）
- `VectorField3F32`（SoA `3×N` + `VecKind::{Axis, Normal}`）
- `TrackSet`（不可变 `Detected` 轨迹 + 静态列 schema + `ScaleOrigin` + `PointProv`）
- `FilamentGraph`（`TrackSet` + `BridgeProof` 边表 + `Junction` 表）
- `AnchorRegion`（三态 `inside/unknown/outside` + 构造元信息）
- `TrackTable`（强类型带单位表，绑定 `TrackSetId`）
- `TrackSelection`（只读选中 ID 集合 + 逐条入选理由）

### 6.2 原子算子注册表（复用现有 ≤32 节点 / ≤64 边 DAG 规划器）
```text
// Pillar 0 & 1 细丝与金字塔原子算子
fil.pyramid_detect(vol:Volume; levels, mode)           -> (TrackSet, VerifyField, VectorField)
fil.whiten_dog(vol:Volume; s1_nm, s2_nm, sat_sd)       -> Volume[sd]
fil.line_scan(vol:Volume, excl?:Mask; len_nm, off_rms) -> (ScoreField, VectorField, Volume[sd])
fil.net_score(vol:Volume; model, coarse_model?)        -> (occ, ctr, mem, ribo: ScoreField)
fil.trace(score, ridge, axis, verify, excl?; cfg)      -> TrackSet
fil.bridge(tracks:TrackSet, verify:VerifyField; cfg)   -> (FilamentGraph, Json)
fil.junctions(graph:FilamentGraph; cfg)                -> FilamentGraph
fil.rasterize(graph, sel?:TrackSelection; r_nm, prov)  -> Mask | Labels

// Pillar 2 通用几何与锚定算子
geom.tube_lumen(mem:Mask; grid_nm, hi, lo, fallback)   -> AnchorRegion
geom.section_lumen(mem:Mask; axis_nm, r_range_nm)      -> AnchorRegion
geom.shell(mask:Mask; lo_nm, hi_nm)                    -> AnchorRegion
geom.region(mask:Mask)                                 -> AnchorRegion
fil.measure(graph:FilamentGraph, region:AnchorRegion, fields?:Map) -> TrackTable
fil.reach(graph:FilamentGraph, seed:TrackSelection; via, max_hops, max_out_nm) -> TrackSelection

// Pillar 3 安全沙箱公式算子
vol.expr(inputs:Map<Ident, Vol|Score|LogOdds|Mask>, expr, out_unit) -> Volume | Mask
vol.as(vol:Volume; kind:score|logodds, range_check)                 -> ScoreField | LogOdds
track.expr(table:TrackTable; name, expr)                            -> TrackTable
track.filter(table:TrackTable; expr:Bool)                           -> TrackSelection
expr.check(schema, expr)                                            -> Json  // 零数据 dry-run
```

### 6.3 安全沙箱表达式文法、单位系统与执行保证
```ebnf
expr   = or ;
or     = and ( "||" and )* ;
and    = cmp ( "&&" cmp )* ;
cmp    = sum ( ( "<" | "<=" | ">" | ">=" | "==" | "!=" ) sum )? ;
sum    = prod ( ( "+" | "-" ) prod )* ;
prod   = unary ( ( "*" | "/" ) unary )* ;
unary  = ( "-" | "!" ) unary | atom ;
atom   = NUM UNIT? | "true" | "false" | IDENT | FN "(" arg_list ")" | "(" expr ")" ;
UNIT   = "nm" | "A" | "vox" | "deg" | "rad" | "sd" ;
```
1. **编译期静态单位与类型检查**：Pratt parser 编译为无回跳寄存器字节码（≤16 寄存器）；每个值携带 `Type::{Bool, F32(Unit{nm:i8, rad:i8, sd:i8, vox:i8})}`。`1 A = 0.1 nm`、`deg -> rad` 显式归一；`vox` 禁止在各向异性体或 `portable:true` recipe 中隐式转 `nm`；`length_nm > 100` 或 `inside_nm > 4vox` 在读任何体素前静态返回 `{code:"E_UNIT_MISMATCH", span, expected, actual, hint, available_symbols}`！
2. **纯函数白名单与 NaN 安全**：`abs, min, max, clamp, sqrt, exp, log, tanh, sigmoid, smoothstep, select(cond,a,b), safe_div(a,b,fallback), isfinite`。`exp/log/tanh/sigmoid` 要求无量纲且使用树内确定性实现（无平台 libm / FMA 差异）；默认 `nan_policy = error`（除零/溢出定位首个稳定坐标并失败，不静默传播 NaN）。
3. **硬安全与内存沙箱**：源码 `<= 2048 B`、AST 节点 `<= 128`、嵌套深度 `<= 16`、输入绑定 `<= 8`、**零循环/零递归/零动态函数/零 I/O**，终止性 $O(\text{nodes}\times N)$ 数学保底。按 4096 元素块在 CPU Rayon 并行求值（每线程 scratch `< 256 KB`），大输出计入现有 `artifacts::memory::check_budget`，优先单次融合逐点求值避免 `189M vox`（758 MB）双重驻留 OOM。
4. **确定性重放与 100 体批量配方**：`.tmv-recipe.json` 记录完整 DAG、规范化公式 AST 的 BLAKE3 摘要、模型/算子版本与物理单位参数（不存像素坐标与硬编码数据阈值）；支持 `tmv pipeline run recipe.json --inputs 'tomos/*.mrc'` 批量执行并把完整 `BridgeProof` 与 `recipe_sha256` 写入每套产物的 `.tmv-meta.json`。

---

## 7. 待 Stage 3 重点拷打的开放风险（Open Risks）

1. **Pillar 0 跨尺度融合的边界一致性**：`bin4` 粗主干与 `bin2` 拆分细丝重叠时，如何精确判定一条 `bin4` 主干已被 `bin2` 子丝“成功拆分替换”（避免重复双计）vs“在 `bin2` 丢失需要继承保底”？
2. **局部 Decoy Null 在极密集平行束（如 `Nav42` 微绒毛内 10 nm 间距）的 `K_valid` 退化风险**：如果 `r ∈ [12..40] nm` 圆环里全都是平行邻丝，`< 5 nm` 过滤后 `K_valid` 可能 `< 16` 导致真微绒毛内断口全部被判 `Undetermined` 漏补！如何安全解决？
3. **GWN 广义 Winding Number 在缺失楔超薄切片（如 `Nav34` Z 厚仅 128 像素、微绒毛近水平躺着）的法向定向稳定性**：若微绒毛顶/底膜因缺失楔断成两条孤立的左右平行薄片，`geom.orient` 能否可靠给出一致朝向而不被判成 `Unoriented`？
4. **L3 `vol.expr` 与 `189M vox`（`928×928×220`）的 1.5 GB 额外 RAM 预算张力**：单份 `f32` 输出已 758 MB，若 Agent 写两条串行 `vol.expr` 节点，调度器必须自动做算子融合或立即释放/spill 中间槽，否则极易撞墙。
5. **实施复杂度与 MVP 边界**：把 Pillar 0（三级金字塔）+ Pillar 1（桥接+Decoy）+ Pillar 2（GWN+三态区域）+ Pillar 3（完整单位推导公式引擎）合在一起约 5,000–6,500 LoC，哪些必须在第一版 MVP 立刻上线、哪些应该果断延后？

---

## 8. 分阶段 MVP 路线与验收指标（初版待审）

- **Phase 0（立即，紧接当前消融）**：修复 `TmvSegNet-F` 密度门控局部标注 + 跑完 `M0–M3` 消融；冻结 `Nav34`/`Nav42` 缺口与开放管腔挑战集 + 移植-null（把真实轨迹端点移植到 `null34`/`null42` 与真实细胞质空缺口挑战集）。
- **Phase 1（MVP 核心，~1,800 LoC）**：
  - Pillar 0 `bin4 -> bin2` 逐级继承拆分 + 残差查漏补缺（`Nav42` 顶部微绒毛 10 nm 束逐根清晰拆出，不丢主干）；
  - Pillar 1 `FilamentGraph` + 冻结三次 Hermite + 端部保护带 $h$ + 局部 Decoy Null + 度-1 歧义退避匹配 + `PointProv` 溯源；
  - 验收：`null42/null34` 0 误桥；移植-null 空缺口误连率 ≤ 1%；`DS-10002 Run 00012` `skelR@3.5nm >= 75%`, `masked F1 >= 73.5%`；`Nav42` 中位单 ID 丝长提升 ≥ 25%。
- **Phase 2（L2 通用锚定 + `bin1` 壳层残差，~1,600 LoC）**：
  - `AnchorRegion` 三态模型 + `geom.tube_lumen`（GWN 主 + XY 射线围合回退）+ `fil.measure` + `fil.reach` + UI/CLI/MCP 接入；
  - 可选 `bin1` 物理壳层受限高频残差发现（3–5 nm 侧向连杆）；
  - 验收：`Nav34` 锚定后右侧非连通胞质杂丝下降 ≥ 85%（同时微绒毛主干与根部保留 ≥ 90%、`U1 = 0`）；默认无锚点时 `DS-10002` 与 Phase 1 逐位一致；`TS_041_B` 膜 `SD@2nm >= 0.543`。
- **Phase 3（L3 MCP 沙箱公式与批处理，~1,800 LoC）**：
  - `expr/` Pratt + 单位推导 + 寄存器字节码求值器（`vol.expr`, `track.expr`, `track.filter`, `expr.check`）+ 全部 `fil.*`/`geom.*` 注册 + 100 体 recipe 批量重放与 fuzz/安全单测。
  - 验收：`512×512×128` 10 节点公式 `< 0.25 s`、`928×928×220` `< 1.0 s`、额外 RAM `< 1.5 GB`、外部 Agent 仅凭 `tmv_op` 描述与报错诊断 `<= 3` 轮写出 `Nav34` 完整 recipe。
