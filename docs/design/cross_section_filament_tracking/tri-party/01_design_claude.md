# 切向正交截面持续性注意力追踪（`xsec`）架构设计

## 1. 核心论点与架构边界

**核心洞见**：「连续出现就加注意力」在数学上就是 track-before-detect，即沿纤维轴做序贯似然比检验，不需要另造一种注意力机制。它要成立，必须同时满足三条约束：

1. **注意力只决定去哪里看，不改变看到什么。** 观测场 `Z` 一经生成即只读；注意力 `A` 只收窄下一截面的搜索门，不乘回 `Z`，也不参与 `Detected` 判定。在这个前提下，零幻觉可以用超鞅不等式证明（§3.3）。
2. **切片坐标系由粗取向场生成，而不是由样本类型决定。** 统一抽象为 `SweepChart`（沿曲线拉直的薄管）。微绒毛束、稀疏网络、v5.2 断头续接只是三种 chart 来源，追踪器不区分它们。
3. **持续性不等于纤维。** 膜、WBP 条纹、神经 dewedge 纹理同样沿 s 持续，所以还需要截面点状性检验，并回到原体素场做独立复验。

**明确拒绝**：

- 固定 `YZ/XZ/XY` 三视图扫描作主路径。最坏夹角 54.7°，截面漂移 `tanθ = 1.41 px/px`，点被拉长 1.7 倍，持续性前提失效。
- 任何把 `A` 写回输入场的闭环迭代。
- 2D+t 神经网络。Step 2 的 bundle-texture shortcut 教训不重复。
- 六方晶格硬先验。它会在空位处补出不存在的丝。
- Phase 1–2 删除或改写任何 v5.2 track。只做增量。

## 2. 系统架构与模块契约

```
whitened DoG field W (rods.rs, bg_sd=1)     Pillar0 envelope / Pillar2 lumen / v5.2 TrackGraphV2
        │                                              │
        │                         ┌────────────────────┴───────────────┐
        │                         │ chart.rs  ChartPlanner             │
        │                         │  A BundleChart  B SeedChart        │
        │                         │  C ModeChart (Phase 2)             │
        │                         └────────────────────┬───────────────┘
        ▼                                              ▼
 resample.rs ─ cubic B-spline 拉直 ─► S[s,v,u] ─► observe.rs: δ-slab + Σ⊥ matched filter ─► Z[k,v,u] (只读)
                                                        │                │
                               psf.rs (Σ⊥ 估计) ────────┘     surrogate.rs: K 个相位随机化 Z̃
                                                        ▼                ▼
                                          link.rs: 共动配准 + Kalman/Hungarian + min-cost-flow + RTS
                                                        ▼
                                          score.rs: LLR S、W36、dotness、h = max(h_theory, h_surr)
                                                        ▼
                               fuse.rs: chart→world，去重，与 v5.2 合并，verified_z 复验
                                                        ▼
                               tracks_v2.rs (schema_minor=1) ─► bridge.rs / tmv dock / MCP L3
```

**落点**：`src-tauri/src/autoseg/xsec/{mod,chart,resample,psf,observe,surrogate,link,score,fuse,audit}.rs`。每个文件对应一个概念，没有 `utils`。

**CLI**：`tmv autoseg --xsec off|audit|additive|primary`。默认 `off`；`audit` 只导出拉直栈和 kymograph，不改输出。

**核心类型**：

```rust
pub struct SweepChart {
    id: u32,
    source: ChartSource,          // Bundle | Seed{track_id} | Mode
    axis_nm: Vec<[f64; 3]>,       // γ(s)，步长 = voxel
    frame: Vec<[[f64; 3]; 3]>,    // (ê, û, v̂)，RMF
    half_w_nm: f32,
    apron_nm: f32,
    sigma_perp: [[f32; 2]; 2],    // Σ⊥
}

pub struct SlabStack {            // Z[k, v, u]，f32，Arc 只读
    z: Arc<Array3<f32>>,
    delta_nm: f32,
    vif: f32,
}

pub struct XsTrack {
    chart: u32,
    pts: Vec<XsPoint>,
    llr: f32,
    end: [EndReason; 2],          // TrueEnd | ChartEdge | Occluded
}

pub struct XsPoint {              // 状态 [u, v, u̇, v̇]
    k: u32,
    x: [f32; 4],
    z: f32,
    w36: f32,
    prov: PointProv,
}
```

**MCP L3（Pillar 3）**：

| op | 签名 |
| :--- | :--- |
| `xsec.charts.plan` | `{vol, tracks?} → [ChartSummary]` |
| `xsec.chart.slab` | `{chart_id, k0, k1, channel: "raw"｜"Z"｜"A"} → ndarray/PNG` |
| `xsec.track.run` | `{chart_ids?, params?} → TrackGraphV2 delta` |
| `xsec.track.explain` | `{track_id} → {z[k], w36[k], S[k], gate[k], h}` |
| `xsec.null.audit` | `{seeds: n} → {max_S, h, n_tracks}` |

Agent 用 `xsec.track.explain` 可以逐点审计一条丝为什么被接受。

## 3. 核心算法与正确性不变量（Q1–Q5）

### 3.1 Q1：坐标系构造

选方案 (c)，但统一成 chart 图册，而不是两套追踪器。

**Chart 来源**

- **A `BundleChart`**：Pillar 0 `bin4` 包络或 `geom.tube_lumen = Inside` 的连通域。取骨架，用三次平滑样条（λ 使 `R ≥ 50 nm`）得 γ(s)。半宽 = 包络半径 + 8 nm。
- **B `SeedChart`**：每条 v5.2 track（含 `UnresolvedBundle`）作轴，两端沿末端切向各延伸 120 nm，半宽 12 nm。这一类直接针对「断断续续」，因为 TBD 灵敏度高于 3D ridge 的单点阈值，可以越过断头继续搜索。这是 DS-10002 的主增益来源。
- **C `ModeChart`**（Phase 2）：96 nm 块，50% 重叠。在 `bin4` 结构张量上取线性度 `c_l = (λ2−λ3)/λ1`，投票到 46 方向半二十面体直方图，每块最多 2 个峰（相邻方向夹角 ≤ 20°，漂移 ≤ 0.36 px/px）。用于找 v5.2 完全漏掉的丝。

**逐项对比**

- 纯 (a) Bishop 管只适用于束，稀疏网络没有包络可用。
- 纯 (b) 固定视图的问题见 §1。
- B 加 C 让各向同性网络也能做切向正交截面，不需要退回 3 视图。

**Frame twist**：用 double-reflection RMF（Wang 2008），扭转率为 O(h⁴)。扭转对正确性没有影响，因为回映射 `X = γ(s) + u·û(s) + v·v̂(s)` 是逐片精确的；它只影响速度连续性，RMF 已经把这一项压到最小。

**折叠**：要求 `κ(s)·(half_w + apron) ≤ 0.5`，否则在曲率峰处切分 chart。违反时同一个世界点会被采样两次，产生重影点。

**边界**：apron = 门半径 + 核半径。apron 内禁止 birth。触边终止记 `EndReason::ChartEdge`，不算真端点，交给 `fuse.rs` 跨 chart 拼接。相邻 chart 沿 s 重叠 36 nm。

**重复计数**：chart 允许重叠，去重统一放在世界坐标里做（§3.5）。多 chart 只增加多重性常数 `N_birth`，这一项已计入阈值。

### 3.2 Q2：截面表示与 missing wedge

**PSF 投影**：线状物沿 ê 卷积 3D 高斯 PSF `Σ = diag(σxy², σxy², σz²)`，等价于对 ê 方向做边缘化。令 `P = [û v̂]`，`w = Pᵀẑ`，则

```
Σ⊥ = PᵀΣP = σxy²·I₂ + (σz² − σxy²)·w·wᵀ
|w|² = 1 − (ê·ẑ)²
```

面内纤维（`ê_z ≈ 0`）的截面点沿投影 z 方向拉长满 1.5–2.2 倍。高斯模型只是近似：垂直于倾转轴的丝，其傅里叶平面大半落在 wedge 内。所以 `psf.rs` 对每个 chart 实测，取沿 s 平均的 2D 功率谱 `⟨|FFT2(S_k)|²⟩_k`，拟合各向异性高斯得到 `Σ⊥`，再钳制到解析值的 [0.7, 1.5] 倍。

**观测通道**

- 证据通道只用一个：whitened DoG 场 `W`，取 tanh 压缩之前的版本以保持线性。经 cubic B-spline 重采样，在 δ = 6 nm 的 slab 内取均值，再与零均值模板 `g = G(σ_f²I + Σ⊥) − 环带均值` 做相关（`σ_f = 2.2 nm`）。每个 slab 用 `1.4826·MAD` 归一，得到 `Z_k(u,v) ~ N(0,1)|H0`。
- 3D ridge 响应不作证据，因为它与 `W` 相关，叠加会重复计数。
- 膜与 lumen 掩膜只作 birth 的排除通道，不进入得分。

**11–13 nm 点对分离**

- 沿短轴方向 `σ ≈ 2.8 nm`，单片即可分辨。
- 沿 w 方向 `σ_long ≈ 5–6 nm`，`d ≈ 2σ_long`，处于 Sparrow 极限，单片不可分。
- 做法是先持续性积分，再做定形状模型选择。对候选 track 的 `Detected` 段，沿它自己的轨迹做剪切平均，得到 `Z̄(u,v)`，噪声降 `√N_eff`。然后比较 1 个与 2 个固定形状 `Σ⊥` 高斯的拟合，`ΔLLR = (RSS₁ − RSS₂)/σ̄²`。
- 接受分裂需两个条件同时成立：`ΔLLR ≥ h_split`（由 surrogate 标定，目标误分裂率 ≤ 1%），且分裂后两条各自独立通过 `S ≥ h`。
- 不满足时输出 `UnresolvedBundle { n_est }`，不强行分裂。

### 3.3 Q3：持续性注意力的精确数学与零幻觉证明

**定义**。slab 索引 k，轨迹 `π = (x_b, …, x_e)`。

- 单步得分：`Y_k = Z_k(x_k) − τ`，其中 `x_k = argmax_{x ∈ G_k} Z_k(x)`。
- 累计 LLR：`S_n = Σ_{k=b}^{n} Y_k`。
- 搜索门 `G_k`：以 Kalman 预测为中心的椭圆，面积钳制在 `[M_min, M_max] = [3, 8]` 个 PSF 分辨元内。
- 注意力场：`A_k(x) = σ((S→_{k−1}(x) + S←_{k+1}(x) − h)/T)`，前向与后向各算一次。它只用于调节 `G_k` 的大小和 coast 预算，不乘 `Z`。
- 36 nm 匹配窗：`W36_k = Σ_{j=k−2}^{k+3} Z_j(x_j) / √6`。窗长等于一个 crossover 周期，所以对螺旋相位不敏感，crossover 腰部的凹陷不会造成断裂。

**定理（门可预测时的 Ville 界）**。设 H0 下 slab 间独立，`Z_k ~ N(0,1)`，`G_k` 是 `F_{k−1}`-可测的，且至多含 M 个分辨元。则

```
E[e^{θ·Y_k} | F_{k−1}] ≤ Σ_{i ≤ M} E[e^{θ(Z_i − τ)}] = M·exp(θ²/2 − θτ)
```

取 `θ* = τ + √(τ² − 2·ln M)`（要求 `τ > √(2·ln M)`），右端恰为 1，`e^{θ*·S_n}` 是非负超鞅。由 Ville 不等式：

```
P(sup_n S_n ≥ h) ≤ e^{−θ*·h}
```

对所有起点取并：`FWER ≤ N_birth·e^{−θ*·h}`。

**为什么没有确认偏误**：证明对任意可预测的门成立。注意力再强，也只是在前一步信息下选择 ≤ M 个格子，条件 MGF 仍然 ≤ 1。一旦把 `A` 乘回 `Z`，增量变成 `(1 + gA)·Z`，MGF 无界，超鞅性质破坏。这就是 `rx1 = 0.9` 噪声上自激的数学机理，也是只读 `Z` 被定为不变量 **INV-1** 的原因。

**数值**

| 量 | 取值 |
| :--- | :--- |
| M | 8 |
| τ | 2.6 |
| θ* | 4.21 |
| `N_birth`（Nav42，含多 chart） | ≈ 4×10⁶ |
| α | 10⁻⁶ |
| h | `ln(N_birth/α)/θ* ≈ 6.9` |

含义：

- `z̄ = 3.5` 的弱丝需要连续约 8 个 slab（约 48 nm）。
- `z̄ = 3.0` 需要约 108 nm。
- 同样的 FWER 下，单片阈值要 `z ≥ 7.4`。越弱的丝需要越长的持续才被确认，与用户的肉眼观察一致。

**两个假设的处理**

- **slab 间残余相关**。实测 `vif = 1 + 2·Σ_j r_j`，取 `θ_eff = θ*/vif`，h 落在 7–10。若 `|r(δ)| > 0.2`，自动加大 δ。
- **非高斯与非平稳**。对每个 chart 的 `Z` 栈做 K = 4 次 3D FFT 相位随机化，保留全部自相关，包括 slab 间相关。用同一个追踪器、同一套门逻辑跑一遍，取 `h_surr = 1.25·max S̃`。最终 `h = max(h_theory, h_surr)`。选择偏差在 surrogate 里被原样复制，因此自动抵消。

**关于「等于 0」的含义**：null42 和 null34 本身就是相位随机化的高斯平稳场，定理的前提精确成立，每个体积的 `P(n_single ≥ 1) ≤ 10⁻⁶` 量级。再加上固定 seed 与确定性 rayon 归约顺序，它成为可回归锁定的确定事实。这是概率界加确定性，不是绝对的数学零。Phase 0 用 20 个新的 null twin 实测 `max S ≤ 0.6h` 来留裕度。

**独立的第二道门**：融合后的 3D 折线回到原体素场 `W`，跑现有的 disjoint-block `verified_z ≥ 5.4/4.8`。这条路径不经过 chart 重采样，统计上是另一条通道。

### 3.4 Q4：多丝关联

**状态**：`x = [u, v, u̇, v̇]ᵀ`，常速度模型。

- 过程噪声由曲率定：`σ_κ = 1/(3·R_min) = 0.0133 nm⁻¹`，`Q = σ_κ²·[[δ³/3, δ²/2], [δ²/2, δ]] ⊗ I₂`。因此 `R ≥ 25 nm` 的真实曲率不会被拉直。
- 量测噪声 `R = (1.0 nm)²·Σ⊥/σxy²`。螺旋摆动（幅度 ≲ 1 nm）并入 R，不单独建模。
- 标量状态：`S`、`W36`、`coast_nm`、`D`（端点 CUSUM）。

**防 ID 交换的关键是束共动配准**。同一个 chart 内的丝共享刚体漂移。

- 对相邻 slab 的 `Z_k`（先屏蔽膜）做相位相关，估计 `(Δu, Δv, Δφ)`。位移钳制到 `< 0.4·d_nn` 以防晶格滑移；峰值置信度低时退回恒等变换。
- 扣除共动之后，单丝残余位移远小于间距的一半（6 nm）。门可以取 ≤ 4 nm，分配问题几乎没有歧义。
- 这一步只是平移坐标系。surrogate 里同样执行，对 null 中性。

**求解器**

1. 逐 slab 做门内 Hungarian，代价是马氏距离，矩阵规模 ≤ 30×30。每个节点容量为 1，所以不会合并。产出保守的短 tracklet。
2. 以 tracklet 为节点建 DAG，做 min-cost flow（successive shortest path）。边代价 = Kalman 外推失配 + 间隙罚。允许的间隙 ≤ 45 nm，与 `bridge.rs` 对齐。
3. 对结果做 RTS 平滑。

不用 MHT，因为假设树在 20 丝规模下预算不可控。不用稠密 Viterbi，因为速度态会使状态空间达到 `81 × HW`，超出预算。

**状态机**

```
Tentative ──(S ≥ h 且 dotness 通过)──► Confirmed ◄──► Coasting ──► Closed
    └──────────────(D > h_end)────────────────────────────────────► Closed
```

**端点规则（防止越过真端点 coast）**

- Page 检验：`D_k = max(0, D_{k−1} + τ − Z_k(x̂_k))`，`D > h_end = 4` 时终止。
- 终止后回缩到最后一个 `W36 ≥ 3.0` 的 slab。
- **INV-2**：track 两端必须是 `Detected`。内部的 `Coasted` 段两侧各需 ≥ 36 nm 的 `Detected`，并且不得穿越膜或 `Outside`。

### 3.5 Q5：3D 重建、融合与出处

**回映射**：RTS 平滑后的 `(s, u, v)` 经 `X(s,u,v)` 映射到世界坐标，再按 2 nm 弧长重采样。

**去重**：4 nm 空间哈希加 union-find。两条 track 合并的条件：

- 较短者 ≥ 60% 的点落在对方的 3 nm（xy）/ 5 nm（z）之内；
- 切向 `|cos| ≥ 0.9`。

冲突时取 `|t·ê|` 更大的 chart（切面更正交），再比 `S/len`。

**与 v5.2 的融合（增量式）**

| 情形 | 处理 |
| :--- | :--- |
| 重合 | 保留 v5.2 的 id，取并集延伸 |
| 一条 PA track 覆盖两条 v5.2 碎片的端部 | 写 `MergedChain`，中段逐点标出处 |
| 全新 | 新建 `TrackV2 { scale_origin: CrossSection }` |
| 交叉 | 各自在自己的 chart 中成轨，交点写 `Junction` |

**出处标注**

- `Detected`：`W36_k ≥ 3.0` 且单 slab `z_k ≥ 1.5`。
- 否则 `Coasted`。这是新增的枚举变体。

Schema 变更：`schema_minor = 1`，旧读取端用 `#[serde(other)]` 兜底。新增字段均带 `#[serde(default, skip_serializing_if)]`：

- `point_z36: Vec<f32>`
- `pa: Option<PaMeta { chart_id, llr, h, h_surr, n_det, n_coast }>`

`tmv dock` 现有的 `== Detected` 过滤不用改，STA 也只取 `Detected`。

**点状性检验**：对 `Z̄` 做经 `Σ⊥` 归一后的 Hessian，要求 `λ₂/λ₁ ≥ 0.5`。膜的截面是线，在这里被拒。

## 4. Agent 并发与高频迭代

- **并行模型**：chart 之间 `rayon::par_iter`，chart 内串行（结果确定）。`SlabStack` 是 `Arc` 只读，没有锁。
- **内存估算**（Nav42）：拉直体素约 30M，`Z` 栈约 4M，K = 4 个 surrogate 共 16M。
- **Chart 缓存**：`<vol>.xsec/<chart_hash>.zarr`，键为 `blake3(W 内容哈希 ‖ chart 几何 ‖ params)`。Agent 微调 `link` 或 `score` 参数时不用重采样，一轮迭代 < 3 s。
- **事务**：输出先写 `*.tracks.json.tmp`，再 `fsync` 加 `rename(2)`。`additive` 模式下可以用 `tmv tracks strip --origin CrossSection` 无损回滚到 v5.2。
- **多 worktree**：缓存按内容寻址，可共享。写入用 `O_EXCL` 临时文件加原子 rename，不需要 daemon。
- **Agent 闭环护栏**：`xsec.null.audit` 是所有参数变更的前置门，CI 与 MCP 共用。任何 `params` 差异都必须附带 `null42` 和 `null34` 的 `max_S/h` 报告，否则 `xsec.track.run` 拒绝写入默认输出。

## 5. 风险、陷阱与逃生舱

1. **膜或片层的伪持续**。膜沿 s 也持续。缓解：dotness 检验，birth 掩膜，共动配准前屏蔽膜环。
2. **插值摩尔纹**。trilinear 的方差随亚体素相位周期性起伏，ê 接近轴向时沿 s 相干，会伪造持续性，而平稳的 surrogate 不会复现它。缓解：强制使用带预滤波的 cubic B-spline，逐 slab 做 MAD 归一，轴向 chart 加 `1e-3` 的抖动旋转。
3. **神经 dewedge 幻觉纹理（Nav42）**。相位随机化的 null 覆盖不了网络生成的相干结构。缓解：`--evidence-volume <raw WBP>`，`Detected` 需要在原始 WBP 上 `W36 ≥ 2.0` 复核，否则降级为 `Coasted` 并打 `flag: dewedge_only`。
4. **六方晶格滑移**。配准错位一个晶格矢量（12 nm）会让全体 ID 系统性换位。缓解：位移钳制 `< 0.4·d_nn`，δ 取小（6 nm，25° 时漂移 2.8 nm），并检查与 Kalman 速度的一致性。
5. **轨迹劫持**。真端点之后被邻丝的点接管。缓解：节点容量 1，门 < 半间距，Page 检验，再用 INV-2 回缩。
6. **Surrogate 被强信号污染**。真实信号抬高 PSD，使 `h_surr` 过度保守，强丝旁边的弱丝被压掉。缓解：`h_surr` 的上限封顶为 `1.5·h_theory`；第二遍在扣除已确认 track 模型后的残差上做 surrogate。固定为 2 遍，不迭代。
7. **z̄ < τ 的丝原理上不可检**。此时漂移为负，持续性帮不上忙。逃生舱：沿速度做剪切的 12 nm slab（增益 √2），代价是对倾角更敏感。这是 Phase 0 的首要 kill criterion。
8. **WBP 射线条纹或金珠拖尾**。它们是真实持续的线状伪迹。缓解：切向落在 tilt 几何条纹方向 ±3° 内且 `Σ⊥` 长宽比 > 3 的 track 标 `Unknown`，不进入 `n_single`。
9. **N_birth 随体积和 chart 数增长**。h 按对数自动上调，运行日志打印 `N_birth` 和 `h`，禁止写死。

**总逃生舱**：`--xsec off` 时输出与 v5.2 逐字节一致，由 CI 断言。

## 6. 分阶段路线与验收

**Phase 0：Python 原型（1–2 天，约 800 行，`numpy/scipy/mrcfile`）**

- 只实现 A、B 两类 chart，拉直，`Z`，Kalman + Hungarian，`S/W36`，surrogate。
- 可视审计产物：
  - 每个 chart 的拉直 YZ 电影，叠加 track 和出处颜色；
  - `s–u` kymograph；
  - 逐 track 的 `z_k / S_k` 曲线；
  - Nav42 上 5 个微绒毛 × 3 个截面的人工数点表。
- 注入实验：在 null42 中注入螺旋调制的丝。

Go 条件（全部满足才进入 Phase 1）：

| 项目 | 门槛 |
| :--- | :--- |
| 20 个 null twin | 0 track，且 `max S ≤ 0.6h` |
| 人眼可见点的 slab `z̄` 中位数 | `> τ` |
| 注入 `R = 25 nm` 弧 | 中心线 RMS ≤ 2 nm |
| 注入 60 nm 真断口 | 误桥接 0/200 |
| 19 丝六方束（12 nm，沿 z 堆叠） | ID switch ≤ 1 / 100 丝·µm |
| Nav42 核心丝 | 对人工点 precision ≥ 90%，每截面中位数 ≥ 12 |

**Phase 1：Rust A + B，`additive` 模式（约 2,500 LOC）**

模块：`chart`、`resample`、`psf`、`observe`、`link`、`score`、`fuse`。

| 数据集 | 质量门槛 | 增量耗时 |
| :--- | :--- | :--- |
| 00012 | raw F1 ≥ 0.25，raw R ≥ 36%，P 下降 ≤ 2 pt，skelR ≥ 72% | ≤ 60 s |
| Nav42 | `med_len ≥ 200 nm`，每微绒毛解析丝中位数 ≥ 12，`cleft = 0` | ≤ 45 s |
| Nav34 | `med_len ≥ 190 nm`，Cyto 增幅 ≤ +5%，`U1 = 0` | ≤ 20 s |
| null42 / null34 | `0 / 0` | — |

**Phase 2：`surrogate` 残差二遍、`ModeChart`、z 向点对分裂、`--evidence-volume`（约 1,500 LOC）**

- 00012 raw F1 ≥ 0.28。
- Nav42 的 `UnresolvedBundle` 减少 ≥ 50%，误分裂率 ≤ 1%。

**Phase 3：MCP L3 五个 op、chart 缓存、Metal 重采样（可选）、`primary` 模式评审（约 1,000 LOC）**

- 缓存命中后的迭代 < 3 s。
- 盲测套件全部不劣于 Phase 2，之后才讨论是否改默认值。

**No-Go**：任一 null 不为 0，或者 00012 raw F1 ≤ 0.221，则停在 `audit` 模式，只保留可视化原语。