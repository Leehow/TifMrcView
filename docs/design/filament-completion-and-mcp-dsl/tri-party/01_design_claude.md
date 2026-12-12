# tmv 细丝断点补全 · 通用解剖锚定 · Agent 可编程算子 DSL —— 架构设计

## 1. 核心论点与非目标

**核心洞见：把“搜索”与“检验”分开，把“检测器”与“假设”分开。**

1. **断点补全是条件检验，不是再检测。** 全局 136 方向盲搜检验约 10⁸–10⁹ 个假设，所以必须 `Z≥5.0`。两个已通过验证的端点把候选路径几何基本定死，假设数塌缩到每体积 10²–10³ 个，FDR 控制下等效阈值降到 `Z≈2.8–3.3`。选择用的是 gap 外的数据，检验只用 gap 内的数据，两者独立，没有 double-dipping。
2. **Null 必须是局部、同取向的。** 胞质方差是冰区的 1.93×，缺失楔使噪声随方向各向异性。全局 σ 必然在胞质里幻觉、在冰里漏检。所以用同形状、同取向的平移 decoy 路径做逐候选经验 null。
3. **“只算微绒毛里的”是假设，不是检测器属性。** L1 默认检测器不做任何解剖学假设。解剖约束表达为 `Region × Relation × TrackSet` 的显式、可回放 recipe，默认关闭。
4. **DSL 只做逐点或逐对象的纯函数。** 邻域、传播、迭代全部在有界的原生算子里完成，终止性靠构造保证，不靠运行时计时器。

**明确拒绝：**
- 不做全体积 ℝ³×S² 各向异性 Fast Marching：189M vox × 136 方向 × 4 B ≈ 103 GB，超出 1.5 GB 预算；测地线自带“取最大证据路径”的选择偏差，null 无法标定。
- 不做 Tensor Voting 补全：它只传播几何、不看 gap 内对比度，等于制度化的幻觉。
- 不做学习式 linker（DIST 类）：不可审计。
- 不做 multicut：NP-hard，而端点度≤1 的匹配已足够。
- 不在默认路径里放任何 microvilli、晶格间距或样本专属常数。
- DSL 不提供循环、递归、用户函数、字符串、I/O、WASM。

## 2. 系统架构与模块契约

```
L1  tmv_autoseg ──► fil.evidence ─► fil.trace ─► fil.bridge ─► fil.junctions ─► TrackSet(v2, 带 provenance)
        (通用，默认 bridge=auto)                     ▲ verify_filt（仅读 gap 内）
L2  membrane_mask ─► geom.tube_lumen / geom.fill_closed / geom.sdf_nm ─► Region(Mask)
        TrackSet × Region ─► fil.measure ─► fil.anchor ─► track.filter      （opt-in，recipe 化）
L3  tmv_pipeline: 上述全部原子算子 + vol.expr / track.expr / track.filter（plan-time 类型、单位、内存检查）
```

模块布局（`src-tauri/src/`）：
```
filament/  trackset.rs graph.rs bridge.rs decoy.rs junction.rs anchor.rs measure.rs
geom/      surfel.rs orient.rs winding.rs enclosure.rs sdf.rs lumen.rs
expr/      lex.rs parse.rs unit.rs typeck.rs bytecode.rs eval_vol.rs eval_track.rs diag.rs
contract/  ops_fil.rs ops_geom.rs ops_expr.rs      pipeline_dag/types.rs（扩展）
```
`autoseg::segment_volume` 只在 `trace_filament_polylines` 之后追加一次 `bridge::run`。`ThinFilamentTrack` 保留为 `TrackSet` 的只读视图，旧调用方不改。

## 3. Pillar 1 — 诚实的断点补全与图连接

### 3.1 方案对比与选型

| 方案 | 内存/耗时 | null 可标定 | 交叉/分支 | 结论 |
|---|---|---|---|---|
| SR 测地线（ℝ³×S²） | ✗ 约 100 GB | ✗ 路径自选择 | ✓ | 拒绝 |
| Tensor voting | 中 | ✗ 无数据项 | 中 | 拒绝 |
| Multicut / DIST | 高 | ✗ | ✓ | 拒绝 |
| **端点条件 Hermite-elastica 候选 + 1-DOF 线积分检验 + decoy null + 端点匹配** | **O(M·K·L)，<1 s** | **✓ 逐候选** | **✓ 显式边类型** | **采用** |

### 3.2 候选生成（纯几何门控）

端点 `e=(p,t)`：`t` 是末端 12 nm 点列 PCA 得到的外向切向。配对 `(i,j)` 记 `d=|p_j−p_i|`、`û=(p_j−p_i)/d`，须同时满足：

- 间隙：`4 nm ≤ d ≤ min(G_max, min(L_i,L_j))`，`G_max` 默认 40 nm，硬上限 80 nm。桥不得长于支撑它的任一片段。
- 弯折：`∠(t_i,û) ≤ θ_max`、`∠(−t_j,û) ≤ θ_max`，`θ_max` 默认 20°。WLC 热弯折 `θ_rms=√(2d/L_p)` 在 40 nm 处只有约 5°，门限主要吸收端点切向的测量误差（约 7°）。
- 横向偏移：`ρ=|(p_j−p_i)−((p_j−p_i)·t_i)t_i| ≤ min(4 nm + d·tan10°, 0.4·s_nn)`。`s_nn` 是 30 nm 内最近平行邻丝（`|dot|≥0.78`）的间距，用来防止束内串道。
- 曲率：路径 `κ_max ≤ 1/R_min`。

`θ_max`、`R_min`、直径来自 `FilamentClass{diameter_nm, persistence_nm, min_radius_nm}` 预设（actin、MT、IF、custom），不绑定样本。

路径是三次 Hermite（小弯折下的 elastica 近似）：
`γ_τ(u)=h00·p_i + h10·τd·t_i + h01·p_j + h11·τd·(−t_j)`，`τ∈{0.7,1.0,1.3}`。

### 3.3 1-DOF 检验统计量与 null 标定

设 `v = verify_filt / verify_block_sd`（白化 DoG，已 `3.5·tanh` 软饱和）。沿 γ 以 `Δs=0.5 vox` 三线性采样，两端各裁掉 `ξ=3.2 nm`，保证与端点选择独立：

`T(γ) = (1/M) Σ_m v(γ(s_m))`

`T* = max_{τ, |δ|≤1.5 nm} T(γ_τ+δ)`，`δ` 是与 tracer 相同的阻尼横向重定心。

唯一的统计自由度是沿路径的平均幅度：`H0: μ=0`，`H1: μ>0`，单侧。τ 和 δ 是讨厌参数，偏差靠 decoy 做同样的最大化来抵消。

**Decoy null（确定性，无 RNG）：** `γ_k = γ + r_k(cosφ_k·e1 + sinφ_k·e2)`，`e1,e2 ⊥ û`。一期 `r∈{12,16,20,24} nm × 8 角 = 32` 条，通过后二期加密到 256 条（`r≤40 nm`）。只做平移，取向不变，缺失楔各向异性完全一致。每条 decoy 做同样的 `max_{τ,δ}`。落入 `excl`、膜 mask，或距任何已有 track 不足 5 nm 的 decoy 作废。`K_valid<16` 时判 `Undetermined` 并拒绝（fail-closed）。

`Z_gap = (T* − med_k T*_k) / (1.4826·MAD_k T*_k)`，`p = 1 − F_t(Z_gap; df=K_valid−1)`

**接受条件（全部满足）：**
1. 全体积 M 个候选做 BH-FDR，`q=0.01`。
2. `Z_gap ≥ 2.5`。
3. 秩守卫：`T*` 大于全部一期 decoy。
4. 均匀性：gap 按 10 nm 分 B 块，`min_b z_b ≥ −1.0`，且 `B≥2` 时最大块占比 ≤ 0.6。这一条拒绝“空 gap 中间一颗核糖体”。
5. 链约束：合并后链的 `Σ bridged / total ≤ 0.35`，且两桥之间的 detected 片段长度 ≥ 相邻 gap 和 24 nm 中的较大者。这一条防 daisy-chain。

**冲突消解：** 每个端点至多一条桥，是端点图上的最大权匹配，`w_ij = −ln p_ij − λ_κ·d·(κ̄·R_min)²`。连通分量 ≤16 条边时用 bitmask DP 求精确解，更大时按 `(w desc, id asc)` 贪心。结果完全确定。

### 3.4 交叉、分支、束

- **交叉（X）：** 桥路径可以穿过 `|dot|<0.78` 的第三条丝。距平行第三丝（`|dot|≥0.78`）不足 4 nm 时拒绝，原因记为 `AmbiguousLane`。
- **分支（Arp2/3）：** 独立边类型 `Junction{kind:Branch}`，是端到侧连接。条件是子丝端点距母丝体 ≤10 nm，夹角落在 `[angle_lo, angle_hi]`（actin 预设 70°±15°）。不合并 track，不生成几何，不参与直线度过滤。已有 Junction 的端点退出桥候选。
- 直线度 `≥0.88` 只对 detected span 逐段评估，不对合并后的链评估。

### 3.5 Provenance 数据模型

```rust
#[repr(u8)] pub enum PointProv { Detected = 0, Bridged = 1 }
pub struct BridgeRecord {
  id: u32, a: (u32, End), b: (u32, End), gap_nm: f32, bend_deg: f32, kappa_max_inv_nm: f32,
  tau: f32, t_star: f32, z_gap: f32, p: f32, q_bh: f32, k_valid: u16, min_block_z: f32,
  max_block_share: f32, verdict: Verdict /* Accepted|Rejected(Reason) */ }
pub struct Junction { id: u32, child: (u32, End), parent: u32, parent_arc_nm: f32, angle_deg: f32, kind: JunctionKind }
pub struct FilGraph { bridges: Vec<BridgeRecord>, junctions: Vec<Junction> }
```

被拒的候选也写入 `.autoseg.json`，保证可审计。每条 track 分别输出 `length_detected_nm` 和 `length_bridged_nm`。STA 取点和 `tmv dock` 默认只用 `Detected` 点，纳入桥接点须显式 `--include-bridged`。GUI 里桥接段用虚线画。

## 4. Pillar 2 — 通用解剖/拓扑锚定

### 4.1 抽象：`Region × Relation`

- **Region** 是 `Mask` 或 `Labels`，由通用构造器产生：`tube_interior`、`closed_interior`、`near_membrane(side, d_nm)`、`painted`、`mask_file`，或任意 `vol.expr` 结果。
- **Relation** 是 track 对 Region 的可测属性加图可达性：`fil.measure` 产出 `frac_in`、`len_in`、`start_in`、`end_in`、`dist_min`；`fil.anchor` 从种子集沿 `{bridge, junction, proximity(r_nm)}` 边做 BFS，`max_hops≤64`。

rootlet 不需要专门规则：它与 lumen 内的芯束是同一条（或桥接后的）track，随种子整条保留。未锚定的 track 只打标 `anchored=false` 并淡显，不删除，数据仍在。

同一套抽象的其他用法：
- cilia、axon：`tube_interior`。
- 线粒体 cristae、突触囊泡：`closed_interior`，或 `near_membrane(inside, 15nm)`。
- 皮层 actin、核纤层：`near_membrane(side=seed, 0–100nm)`。

### 4.2 开口管腔提取：广义 winding number（不做 flood-fill）

flood-fill 在开口基部和缺失楔 Z 盖处必漏；大半径 closing 会把相邻的管粘在一起。采用广义 winding number（Jacobson 2013；Barill 2018），它对开放曲面是良定义的调和函数：

`w(x) = Σ_i a_i · (p_i − x)·n_i / (4π|p_i − x|³)`

等价的 Poisson 形式是 `Δw = ∇·(n·δ_S)`。计划在约 3 nm 的降采样网格上用零填充 32 vox 的 FFT 求解（3 次正变换 + 1 次逆变换，预计 <1 s）；符号用合成球单测钉死（内 = 1）。

1. `geom.surfels`：对膜 mask 的 sheetness 做 NMS 取中面，得到 surfel `(p_i, ±n_i, a_i)`，`n` 取 Hessian 最大特征向量。
2. `geom.orient`：在 kNN 图上只连 `|n_i·n_j|≥0.8` 且切平面偏移 ≤1.5 vox 的边（把贴合的相邻膜拆开），再按 Hoppe 的 MST 做符号传播。每个分量的全局符号由凹侧判定：`c = Σ_i mean_{j∈N_20nm(i)} (p_j−p_i)·n_i`，令 `n` 背离凹侧。`|c|` 小于阈值的近平面分量标 `Unoriented`，不参与 lumen，在诊断里报告，仍可用于 `near_membrane`。
3. `geom.winding` 输出 `Volume[dimless]`。

理论值：
- 闭合腔 `w≈1`。
- 开口端平面上 `w≈0.5`，等值面自然封口。
- ±60° 倾转下，轴在 XY 平面内的管丢失 1/3 周长，`w≈2/3`。
- 管外（包括密排管之间的胞外隙）`w≈0`。

`lumen = hysteresis(w; hi=0.5, lo=0.4)`，再做 `geom.components(min_vol_nm3)`。可选的截面等效半径范围过滤由用户参数给出，不设默认值。

回退：`geom.enclosure`（剔除缺失楔锥内方向的 64 射线遮蔽率）和 `geom.fill_closed`。

### 4.3 三个界面

- **Desktop（无数学术语）：** 面板“只保留与某区域相关的丝”。句式是 `保留 [起始于 | 穿过 | 连接到 | 距离≤__nm] [膜管内部 | 封闭腔内部 | 膜的这一侧 | 手绘区域 | 导入 mask] 的丝`。另有开关“补全短断点（最大 __ nm）”。区域用半透明色显示，未锚定丝变灰，桥接段虚线。
- **CLI：** `tmv autoseg in.mrc --bridge auto --bridge-max-gap-nm 40 --region A=tube-interior --keep "anchored(A, via=bridge+junction, min_len_in=20nm)"`，或 `--recipe x.tmv-recipe.json`。
- **MCP T1：** `tmv_autoseg{bridge:"auto"|"off", anchor?:{region:{kind,…}, relation, via, max_hops}}`。当“短而交叉的 track 占比高且局部方差比 >1.5”时，只在 `hints[]` 里建议锚定，绝不自动启用。

## 5. Pillar 3 — L3 沙箱化公式与算子 DSL

### 5.1 类型扩展

```rust
pub enum PortType { /*existing*/ …, VectorField, TrackSet, Table }
pub enum SlotValue { /*existing*/ …,
  VectorField(F32Buf /*SoA 3×N*/, VolumeFrame, VecKind /*Axis(无向)|Normal(有向)*/),
  TrackSet(Arc<TrackSet>), Table(Arc<Table>) }
pub struct TrackSet { frame: VolumeFrame, points_nm: Vec<[f32;3]>, offsets: Vec<u32>,
  point_prov: Vec<PointProv>, point_cols: BTreeMap<String, Column>,
  track_cols: BTreeMap<String, Column>, graph: FilGraph }
pub struct Column { unit: Unit, data: ColData /* F32(Vec<f32>)|I32|Bool */ }
#[derive(Copy, Clone, PartialEq)] pub struct Unit { nm: i8, sigma: i8, rad: i8 }   // 量纲指数向量
```

`TrackSet` 的列 schema 是静态类型的一部分。每个 op 声明自己增删哪些列，所以 `track.filter` 引用不存在的列会在 plan-time 报错，此时还没分配任何体素。

### 5.2 原子算子签名

```
fil.evidence (vol:Volume) -> (score:ScoreField, verify:Volume, axis:VectorField)
fil.trace    (score, verify, axis, excl?:Mask; class, min_len_nm) -> TrackSet
fil.bridge   (tracks:TrackSet, verify:Volume; max_gap_nm, max_bend_deg, q, class) -> (TrackSet, report:Json)
fil.junctions(tracks; max_dist_nm, angle_lo_deg, angle_hi_deg) -> TrackSet
fil.measure  (tracks, field:Volume|Mask|Labels; stat:mean|min|max|frac|len_in|at_start|at_end, name) -> TrackSet
fil.anchor   (tracks; seed:Expr<Bool>, via:[bridge|junction|proximity], r_nm?, max_hops<=64) -> TrackSet  // +anchored, anchor_hops
fil.rasterize(tracks; radius_nm, prov:detected|bridged|all) -> Mask
track.expr   (tracks; name, expr) -> TrackSet        track.filter(tracks; expr:Bool) -> TrackSet
track.table  (tracks) -> Table
geom.surfels (mask) -> VectorField    geom.orient(VectorField) -> VectorField(Normal)
geom.winding (normals; grid_nm) -> Volume           geom.enclosure(mask; r_max_nm, wedge_deg) -> Volume
geom.tube_lumen(mask; hi, lo, min_vol_nm3) -> Mask  // 宏，展开为上面三步，计 1 节点
geom.fill_closed(mask) -> Mask   geom.sdf_nm(mask) -> Volume[nm]   geom.morph(mask; op, r_nm) -> Mask
geom.components(mask; min_vol_nm3) -> Labels
vol.expr     (a..h: Volume|ScoreField|LogOdds|Mask (<=8); expr; out_unit) -> Volume|Mask
vol.gauss    (vol; sigma_nm) -> Volume    vol.reduce(vol, mask?; stat) -> Json
vol.as       (vol; kind:score|logodds, check_range) -> ScoreField|LogOdds   // 语义标签须显式恢复
```

### 5.3 表达式语法与类型系统

```
expr := or ;  or := and ('||' and)* ;  and := cmp ('&&' cmp)*
cmp  := sum (('<'|'<='|'>'|'>='|'=='|'!=') sum)?
sum  := prod (('+'|'-') prod)* ;  prod := un (('*'|'/') un)* ;  un := ('-'|'!') un | pow
pow  := atom ('^' INT)? ;  atom := NUM UNIT? | IDENT | IDENT '(' expr (',' expr)* ')' | '(' expr ')'
UNIT := 'nm' | 'A' | 'vox' | 'deg' | 'rad' | 'sd'
```

- 类型是 `F32(Unit) | Bool`，没有隐式转换。Mask 输入是 Bool，分支用 `select(c,a,b)`。
- 白名单函数：`abs min max clamp sqrt exp log tanh select isfinite smoothstep`。
- `track.expr` 额外提供逐 track 聚合（`mean(p.col) min max frac(p.cond) first last`）和内建列（`length length_detected length_bridged straightness mean_score verified_z n_bridges tilt_to_z anchored`）。
- **单位规则：** 加减和比较要求量纲相同；乘除做指数加减；`exp/log/tanh` 要求无量纲；`A` 归一为 nm；`vox` 只在各向同性 frame 下允许，且 `portable:true` 的 recipe 禁用。`length > 100` 报 `E_UNIT_MISMATCH`。
- **沙箱界：** 源码 ≤2048 B，AST 深度 ≤32，节点 ≤256，输入 ≤8。无循环、无递归、无自定义函数，所以求值严格 O(nodes × N)。

### 5.4 执行、内存、确定性

- AST 编译为寄存器字节码（≤16 个临时寄存器），按 4096 元素分块，`rayon::par_chunks` 并行，SoA f32 自动向量化。每线程 scratch 为 16×4096×4 B = 256 KB。
- 唯一的大分配是输出：Volume 为 N×4 B（最大 758 MB），Mask 为 N×1 B。这笔预算在 plan-time 交给 `check_budget`。
- 只跑 CPU。`exp/log/tanh` 用树内实现，不依赖平台 libm；禁用 FMA 收缩；归约用固定形状的分块 pairwise 求和，结果与线程数无关。目标是 macOS 和 Linux 逐位一致。
- 非有限值：`nan_policy: error(默认) | zero | propagate`。`error` 时返回 `E_NONFINITE{count, first_index}`。
- 诊断是结构化 JSON，例如：
  `{code:"E_UNIT_MISMATCH", span:[9,12], expected:"nm", found:"dimensionless", hint:"write 100nm", symbols:[…]}`
- `tmv_op{op:"expr.check"}` 提供零数据的 dry-run。

### 5.5 Recipe 与回放

`.tmv-recipe.json` 字段：`{schema, portable, nodes[{op, op_version, params(带单位), expr_src, ast_blake3}], edges}`。

全部长度用 nm，decoy 无 RNG，阈值逐体积由数据自适应重算，recipe 里不存数值阈值。批量运行：`tmv pipeline run r.json --inputs 'ts/*.mrc' --jobs 2`。每个产物的 `.tmv-meta.json` 记录 recipe 哈希和 `BridgeRecord` 全表。

Nav34 的假设用 5 个节点表达：
`geom.tube_lumen → fil.measure(len_in→"li") → fil.anchor(seed="li >= 20nm") → track.filter("anchored && length >= 60nm") → fil.rasterize`

## 6. 失效模式与缓解

| # | 陷阱 | 精确缓解 |
|---|---|---|
| 1 | 开口基部 lumen 泄漏到胞质 | 不用 flood-fill；`w=0.5` 等值面在开口处自然封口；验收要求泄漏体积 ≤5% |
| 2 | 缺失楔 Z 盖孔洞 | winding 对孔洞稳健（`w≈0.67`）；滞后阈值 0.5/0.4；逐分量输出 `lumen_confidence = mean(w)` |
| 3 | 共线噪声 daisy-chain | 只用 gap 内证据做检验；桥长 ≤ 片段长；桥接占比 ≤0.35；验收用“移植 null”：把 Nav34 的 track 几何移植到 `null34` 上跑 `fil.bridge` |
| 4 | Arp2/3 分支被拉直或吞并 | Junction 是独立边类型，不合并；带 Junction 的端点不进桥候选；直线度只逐 detected span 评估 |
| 5 | 平行束串道 | 横向门 `≤0.4·s_nn`；平行第三丝 4 nm 内拒绝；端点匹配全局消解 |
| 6 | Decoy 被邻丝或核糖体污染 | 用 median/MAD；作废规则；`K_valid<16` 即拒绝。污染只会抬高 null，方向是保守的 |
| 7 | gap 中单个亮团通过均值检验 | tanh 软饱和；分块 `min z_b`；最大块占比 ≤0.6 |
| 8 | 相邻膜贴合导致法向翻转、lumen 反相 | 定向图按切平面偏移拆边；`Unoriented` 分量剔除；QC 失败时在诊断里建议 `geom.enclosure` 回退 |
| 9 | Agent 公式 OOM、NaN、除零、类型混淆 | plan-time 做单位、类型和内存检查；逐点语义；`nan_policy=error`；`vol.expr` 输出降级为裸 `Volume`，须经 `vol.as` 才能恢复语义标签 |
| 10 | Provenance 污染 STA 和 docking | `point_prov` 是 `TrackSet` 的不变量，所有 op 必须保持；导出默认只含 detected；长度分列报告 |
| 11 | 用户反复调 `q` 或锚定参数做 p-hacking | 参数全部进 meta；GUI 显示“桥接 n 段，FDR q=…”；null 回归进 CI |

## 7. 分阶段路线与验收

以下数字都是设计目标和估算，不是实测结果。

**Phase 0（1 周，约 900 LoC）：数据模型与基准。**
- 内容：`TrackSet`、`FilGraph`、provenance；移植-null 基准；衰减基准（在真实长丝上选 10–40 nm 段，以系数 α 与局部相位随机噪声混合，得到已知真值的分级 Z）。
- 验收：旧输出逐位不变。

**Phase 1（2–3 周，约 1800 LoC）：`bridge.rs`、`decoy.rs`、`junction.rs`，加 CLI 和导出。**
- `null42`、`null34`：0 track，0 bridge。
- 移植-null：候选接受率 ≤1%。
- 衰减基准：真值 `Z≥3` 的 gap 召回 ≥80%；`α=0`（真空 gap）接受率 ≤2%。
- `DS-10002 Run 00012`：recall@3.5nm 从 71.7% 提到 ≥75%，masked F1 ≥72.9%（不退化，目标 74%）。
- `Nav42`：中位丝长提升 ≥30%。
- 合成 70° 分支网络：分支保持率 ≥95%。
- 928×928×220：耗时 ≤1.0 s，额外 RAM ≤200 MB。

**Phase 2（3 周，约 2200 LoC）：`geom/*`、`anchor.rs`、`measure.rs`、UI 面板。**
- 合成管（开口，缺 1/3 周长）：lumen IoU ≥0.90。
- `Nav34`、`Nav42`：对人工标注 IoU ≥0.85，泄漏 ≤5%。
- `Nav34` 高灵敏度档：锚定集中的胞质杂丝从 126–272 条降到 ≤10 条，同时微绒毛丝保留 ≥44/46。
- `TS_041_B`：膜 `SD@2nm = 0.5434`，无回归。
- 默认关闭锚定时，所有数据集输出与 Phase 1 逐位一致。
- 耗时 ≤2 s，额外 RAM ≤1.0 GB。

**Phase 3（3 周，约 2600 LoC，其中 `expr/` 约 1500）：DSL、算子注册、recipe 回放。**
- `cargo-fuzz` 10⁷ 例：零 panic，零超预算分配。
- `vol.expr`（10 节点，189M vox，8 核）：≤0.8 s，额外 RAM = 输出 + ≤8 MB。
- macOS 与 Linux CPU 回放逐位一致。
- 100 个 tomogram 批量回放成功，meta 哈希稳定。
- 外部 agent 只凭 `tmv_op describe` 加错误诊断，在 ≤3 轮内写出 4.5 节的 Nav34 recipe。