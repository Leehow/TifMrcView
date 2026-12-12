## 1. 核心论点与架构边界

**把“这里检测到一段丝”“这两段可能属于同一根丝”“这根丝与指定结构相连”保存为三种不同的事实。** 第一种来自现有检测器，第二种需要缺口内部的独立证据，第三种取决于解剖假设。三者若合并成一张二值 mask，后续既无法解释为什么接上，也无法撤掉错误假设而保留原始检测。

建议以不可变的 `FilamentGraph` 为中心。L1 产生有证据的延续边，L2 根据用户指定的区域返回带理由的轨迹选择，L3 允许 Agent 组合相同的算子。保留原始 `ThinFilamentTrack.id`、坐标和 mask。首版不改变盲检阈值，不用微绒毛的方向、束间距或肌动蛋白持久长度约束其他样品，不将一条通过几何筛选的轨迹命名为 F-actin。宁可保留两个可审阅的片段，也不在无信号区自动补线。

```text
                             同一进程内的 Rust 执行库
现有 rods / filament_net ─→ DetectedTracks ─→ 固定候选曲线 ─┐
现有 verify_filt + 噪声模型 ─────────────────→ 缺口检验 ───┴→ FilamentGraph
现有 membrane_mask / 用户 ROI ─→ AnchorRegion ─────────────→ 选择 + 原因
                                                               │
Desktop / tmv autoseg / tmv_autoseg ─→ 版本化 recipe ──────────┤
tmv_op / tmv_pipeline ───────────────→ 同一类型检查器和算子 ────┘
```

不增设 daemon。Tauri、CLI 和 MCP 调用同一个注册表；原有 `seg.rods` 契约保持兼容。以下实现基线和已有测量取自共享材料，新增阈值均是待开发集冻结的设计值，验收数字均是目标。

## 2. 支柱一：固定路径、单幅度检验与图连接

**几何先提出唯一曲线，物理密度只有接受或拒绝的权力。** 在 3D 位置与方向空间求测地线能处理交叉，但在缺口内按信号寻找最低代价路径，相当于同时搜索未知路径，必须重新标定整个搜索。Tensor voting 适合产生候选，却可能让两侧强信号向空白中央投票。全局 multicut 能解决长程一致性，但不能证明单个缺口里有密度。首版选择固定曲线、单侧幅度检验和稀疏端点匹配；以后引入数据驱动曲线时使用新的检验版本。[Duits 等，3D Reeds–Shepp 路径](https://arxiv.org/abs/1612.06137)

**候选。** 将坐标转换到物理 nm。沿每条已检测片段末端最后 12 nm 按弧长均匀采样，用 PCA 估算朝外切向，并以末端 8 nm 与 12 nm 的估计夹角检查稳定性；差异超过 15° 就放弃该端。用边长 40 nm 的空间哈希枚举不同片段的原始端点。设端点为 \(a,b\)，距离 \(d\)，沿 \(a\to b\) 的切向为 \(u,v\)（后者取 \(b\) 朝外切向的反向）。初始配置要求 \(10\le d\le40\) nm，两切向各与弦方向夹角 ≤25°。取唯一三次 Hermite 曲线

\[
\gamma(t)=(2t^3-3t^2+1)a+(t^3-2t^2+t)du+
(-2t^3+3t^2)b+(t^3-t^2)dv,\quad 0\le t\le1.
\]

拒绝沿弦倒退、弧长超过 40 nm、偏离任一端切线超过 `max(2 nm, 0.15d)` 的候选。半径、最大转角和长度都是有版本的形态参数。曲线冻结后禁止横向重定位、试多种半径取最高分或翻转密度极性。

**检验。** 从 `verify_filt` 沿曲线按 ≤1 nm 间距三线性采样。设待检丝半径 \(r\)，每个正交截面的 \(y_i\) 取核心圆盘 \(0\ldots0.7r\) 与背景环 \(1.3r\ldots2r\) 的均值之差，符号由检测器配置预先固定。屏蔽与已检测片段重叠的截面；每端再剔除保护带 \(h\)。用强片段接空缺口的注入实验，按方向和预处理测出端部响应降至背景 SD 的 0.1 倍所需距离，冻结 \(h\)。剔除后若不足两个可分辨相关长度、背景环被邻丝占据过半或越界，则返回 `InsufficientEvidence`。这意味着某些 10 nm 缺口在粗采样体上本来就不可判。

模型 \(y=\mu+A\mathbf1+\epsilon,\ A\ge0\)。按体素尺寸、缺口长度、相对倾转轴方向及局部背景方差分层，从开发阴性样本估计均值 \(\mu\) 和带状收缩协方差 \(C\)，冻结后计算

\[
T=\frac{\mathbf1^\top C^{-1}(y-\mu)}
        {\sqrt{\mathbf1^\top C^{-1}\mathbf1}}.
\]

只有一个待检幅度 \(A\)。“1-DOF”描述拟合自由度，不能据此把插值点当作独立样本，或直接把 \(T\) 换算成标准正态尾概率。将有效弧长等分为两段，要求两段平均对比均为正；此门槛也进入标定流程。分层无覆盖、协方差病态、未知滤波版本均返回 `Uncalibrated`。

**把端点筛选也纳入零假设。** 离线为每个受支持采集域建立两组独立负控体：保持方向 PSD 的随机相位体，以及含真实密集胞质纹理、植入两段强片段但中央为空的负控。后者覆盖平行邻丝、膜边和不同缺口方向。每体重跑检测、端点选择、曲线门槛和检验，保存所有合格候选的最大 \(M_b=\max T\)，无候选记为 \(-\infty\)。按候选数/体积预定适用上限。每组至少 999 个独立重复，对观测候选计算 \(p_g=(1+\#\{M_b\ge T\})/(B_g+1)\)，取两组较大值，要求 ≤0.01。另在密集阴性 ROI 审核误连率。最大统计量校正体内多重搜索；秩检验的概率解释依赖同域可交换性，合成负控上的 1% 不能直接承诺给陌生样品。`null34/null42` 封存作最终回归；单纯在这两个体上找到零条原始轨迹，根本没有考验连接器。[Phipson 与 Smyth，有限随机化检验](https://arxiv.org/abs/1603.05766)

**匹配与交叉。** 对通过的候选按 \(w=T-q_{.99}-0.5\int\kappa^2ds\,(10\,\mathrm{nm})\) 赋权，\(q_{.99}\) 取两组最大统计量分位数的较大者。每个连通分量做一般图最大权匹配，允许不配，每个端点最多占用一次。去掉某条入选边重新求解，若最优总权重仅下降 <0.5，则标 `Ambiguous` 并留空；不以 ID 解开科学歧义。交叉处各轨迹维持独立身份，空间相交不建拓扑节点。端点靠近另一片段内部时可记录 `JunctionCandidate`，含夹角、接触距离与两臂 ID；70° 本身不足以确认 Arp2/3 分支。首版保留原臂，待人工确认才允许跨分支遍历。匹配只运行一轮，桥的中点不能成为新种子。

```rust
enum EdgeKind { Detected, VerifiedGap, JunctionCandidate, ConfirmedJunction }
struct GapProof {
    ends: [EndId; 2], curve: HermiteNm, usable_nm: f32,
    contrast_halves: [f32; 2], t: f64, p_max: f64,
    calib_id: Digest, evidence_id: Digest, recipe_id: Digest,
}
```

每条路径分别返回 `detected_nm`、`verified_gap_nm` 和 `span_nm`。GUI 以虚线绘桥，点击显示截面对比和负控排名。STA 取点、密度定量和 docking 默认只消费 `Detected` 弧段；即使显式允许桥上取点，也保留逐点来源。

## 3. 支柱二：通用区域、开放管腔与受限连通性

锚点采用带坐标系的三态 `AnchorRegion { inside, unknown, frame, construction }`，其余为 `outside`。区域可以来自人工 mask、闭合标签、到膜的物理距离壳层或开放管腔。查询原语只有“有多少已检测弧长在区域内”“距表面多少 nm”“沿哪些已确认边能到达”。没有丝极性数据时，产品应称“连接到区域”，不能从无向曲线推断生长起源。

**管腔按局部横截面建模。** 三维外部 flood-fill 在开放根部必然进入管内。建议接收一条粗轴线或两个以上内部点加半径范围；可靠的自动提案可替代手绘。自动提案可由 ROI 内膜点的局部法向矩阵 \(\sum nn^\top\) 最小特征向量给出轴向，在滑窗内用两侧相向膜点中点拟合轴；特征值无明显分离或相邻管归属冲突时请求种子。VMTK 以开放轮廓作为中心线端点，支持把开口显式建模；其输入已有管状表面，不能据此假定 cryo-ET 的断膜已闭合。[VMTK 中心线方法](https://vmtk.github.io/tutorials/Centerlines.html)

1. 沿粗轴每 `max(2 nm, 1 voxel 的最大物理边长)` 建平行移动标架；在垂轴面内发出 48 条射线，在指定半径窗寻找最近膜支持。由膜 mask 的物理 EDT 给亚体素容差，平滑限于相邻截面。一个射线有两个同样可信的管壁时标为歧义。
2. 用可见弧鲁棒拟合椭圆，约束轴心移动、半径变化和用户半径窗。初始要求至少 28/48 有支持，至少三象限有观测，最大连续缺弧 ≤100°，残差中位数 ≤`max(1 voxel, 0.1r)`。相邻合格截面仅在轴距 ≤一个局部半径时插值。用删除一个可见扇区后的拟合离散度估计边界不确定带；超出容差则整截面 `unknown`。沿 Z 的两片缺壁可留下可信的中央核心，大片缺失则诚实留空。
3. 合格截面间扫掠生成管腔，末端停在最后可靠截面。记录 `VirtualEndPlane` 和 `InferredWall` 供显示和复核，两者都不写回膜 mask。重叠管腔的身份不明处置 `unknown`。扁平膜、囊泡和核纤层直接采用距离壳或用户区域，无需套用椭圆管模型。

例如微绒毛任务可选“保留至少 15 nm 实测弧段在管内的丝，并沿已验证延续保留根部”。从满足条件的片段做有界图遍历，默认禁跨交叉和未确认分支，最多跨一条桥，支持设置区域外最大延伸距离。外侧根段依其连接被选中，孤立胞质轨迹仅从视图隐藏。桌面提供“画区域 / 点选管腔 → 预览可信范围 → 保留相连纤维”，逐条显示入选原因。CLI 示例 `tmv autoseg in.mrc --anchor-recipe lumen.json --track-selection connected`；`tmv_autoseg` 接收同结构 `anchor`、`selection` 可选对象。省略时所有样品使用相同的无锚点检测。

## 4. 支柱三：有界的 L3 算子与公式

在 `contract/ops.rs` 注册签名，在 `pipeline_dag/types.rs` 为下列语义类型新增同名 `PortType` 和 `SlotValue` 变体。稠密字段复用 `F32Buf`，稀疏产物用 `Arc<T>`；所有空间值携带 `FrameId`，所有逐轨表携带 `TrackSetId`、稳定行键和列单位。`VerifyField` 仅由可信检测适配器构造，含预处理、极性与校准域标识。普通 `Volume`、任意公式结果或 `Json` 均不能装成物理验证证据。

```text
新增类型  TrackSet, VerifyField, GapSet, TestedGaps, FilamentGraph,
          AnchorRegion, TrackTable, ScalarField<Unit>, TrackSelection
fil.detect(Volume, cfg)                        -> (TrackSet, VerifyField)
fil.propose(TrackSet, geom_cfg)                -> GapSet
fil.verify(GapSet, VerifyField, calib_id)      -> TestedGaps
fil.link(TrackSet, TestedGaps, match_cfg)       -> FilamentGraph
geom.region(Mask)                              -> AnchorRegion
geom.shell(Mask, lo:Nm, hi:Nm)                 -> AnchorRegion
geom.lumen(Mask, axis:PolylineNm, radii:NmRange)-> AnchorRegion
fil.measure(FilamentGraph, AnchorRegion)       -> TrackTable
track.expr(TrackTable, name, scalar_expr)      -> TrackTable
track.filter(TrackTable, bool_expr)            -> TrackSelection
fil.reach(FilamentGraph, TrackSelection, cfg)  -> TrackSelection
vol.expr(named_fields, expr)                   -> ScalarField<U> | Mask
```

`PolylineNm` 为有界、带 frame 的参数；`calib_id` 只允许引用注册的只读校准资产。`GapSet` 绑定原始轨迹及证据摘要，`fil.link` 校验输入同源。`fil.measure` 以原始片段为行，含 `id, detected_nm, inside_nm, unknown_nm, min_surface_nm`；图遍历独立于逐行筛选。第一版无需通用 `VectorField`，也无需用户编写迭代传播程序。

```ebnf
expr    = literal | field | "(" expr ")" | unary expr
        | expr binary expr | fn "(" expr { "," expr } ")" ;
literal = finite_decimal [ "nm" | "A" | "vox" | "deg" ] | "true" | "false" ;
unary   = "-" | "!" ;
binary  = "+" | "-" | "*" | "/" | "<" | "<=" | ">" | ">=" | "==" | "&&" | "||" ;
fn      = "abs" | "min" | "max" | "clamp" | "where" | "safe_div" ;
```

Pratt parser 固定优先级，字段名必须在输入 schema 内。编译为有类型、无跳回的 SSA 指令。长度统一 nm，`1 A = 0.1 nm`，角度归一至 rad；`vox` 保持索引单位，各向异性体禁止隐式转 nm。加减、比较、`where` 两分支要求单位相同；乘除组合量纲，逻辑只收 `Bool`。`ScoreField` 与 `LogOdds` 保留语义标签，无量纲也不能互换。`track.filter("inside_nm >= 15nm && unknown_nm <= 3nm")` 可运行；`inside_nm > 4vox` 在读取体素前返回 `E_UNIT`。`/0`、非有限输入或溢出默认整节点失败，错误含首个稳定坐标；`safe_div(a,b,fallback)` 显式指定同单位回退值。`where` 按 lane 惰性求值。

每公式 ≤4 KiB、128 AST 节点、深度 ≤16、≤8 个输入、≤16 个活跃寄存器；禁止索引、动态函数、循环、递归、文件及网络访问。沿连续 X 块用 CPU SIMD，固定舍入策略和比较规则；线程按固定块号输出，归约以固定次序用 f64。规划器将 `体素数 × 指令成本`、输出、块寄存器、跨节点存活区及并发作业一起预留，沿用 32 节点/64 边上限。例：189M 体素一个 f32 输出已约 758 MB，两个新全体输出同时驻留就超过十进制 1.5 GB；因此融合逐点消费、最后消费者释放，不能融合时按既有预算 spill 或在分配前报 `E_BUDGET`。图分量、候选数、遍历次数也必须限额。诊断统一返回 `{code,node,span,expected,actual,hint}`。

**并发与重放。** 每次调用持有不可变输入快照、私有输出和取消令牌。节点键含算子/模型/校准版本、规范 AST、参数、父产物摘要、完整坐标变换和数值后端；不能只用文件名。多 Agent 修改阈值时可共享只读 `TrackTable`，重算选择视图即可。相同键用 single-flight，取消一个订阅者不取消其他订阅者。导出先写同卷私有临时目录，经摘要核验后原子发布版本目录，再更新 manifest；中断只留下可回收临时件。`.tmv-meta.json` 存 recipe、资产摘要、接受/拒绝原因和数值配置，`.autoseg.json` 引用该次结果。批量 100 个体复用 recipe，各写输入绑定、域检查及状态。精确重放固定后端；跨后端按数值容差及边集合另验。

## 5. 具体失效与逃生舱

| 会踩的坑 | 触发时的行为 |
|---|---|
| 空冰相位负控无端点，得到虚假的零误连 | 单报候选分母；有端点的空缺口挑战集为独立硬门槛 |
| DoG 端部响应或密集核糖体抬高中央对比 | 标定端部保护带、分层协方差、密集纹理负控；有效内部长度不足即拒绝 |
| 平行束换轨，或多条弱桥串成一条长丝 | 切线偏移门、次优匹配差值、仅原始端参与；导出每条桥，锚点遍历默认限一桥 |
| Arp2/3 侧枝被直线规则抹去 | 延续匹配只增加边；原臂永久保留，待定岔口不传播身份 |
| 根部开口、Z 缺壁或相邻两管共享假壁 | 局部截面扫掠、虚拟端面、缺弧与身份歧义区转 `unknown`；接受手绘 ROI |
| MRC 轴序、origin、裁剪或 Å/nm 错位 | 入站统一物理轴序；若现有 `VolumeFrame` 无法表达变换则附变换摘要，未知或不一致返回 `E_FRAME` |
| Agent 用 NaN、巨大图或嵌套表达式耗尽内存 | 解析前限字节，分配前限工作量与并发内存；高密候选分量整组标待审，禁止静默截断后自动连线 |
| 发表图、STA 或 docking 消费了插值坐标 | 来源为边级必填；旧格式无法保留来源时默认只导出实测弧段，可另附桥表 |

## 6. 分阶段实施与验收

以下按新增 Rust 及测试代码粗估，不含盲标、采集和离线标定工时。先锁定样品切分、参数和校准资产，再解封留出数据；任何阶段均可独立停在“仅建议、人工审阅”。

| 阶段 | 模块与规模 | 放行条件 |
|---|---|---|
| **P0 基线与挑战集** | `autoseg/filament_graph/{types,eval}.rs`，约 700–1,000 行 | 同配置复核 DS-10002 Run 00012 的 `71.7%` skeleton recall@3.5 nm、`72.9%` partial-label masked F1，偏差 >0.5 个百分点先查原因。冻结 Nav34/42 的丝内缺口、平行错配、密集胞质阴性与开放管截面盲标；记录各类分母和评阅分歧。 |
| **P1 延续边** | `filament_graph/{propose,verify,match,proof}.rs`，约 1,600–2,400 行 | 消融“原始 / 仅几何 / 固定曲线加检验 / 再加匹配”。`null42/null34` 均须 0 个接受桥；至少 300 个独立、有强端点的阴性挑战中 0 次误连，对应单侧 95% 二项上界约 1%。Nav34/42 分别报告可判率、桥精度及召回，目标为盲审桥精度 ≥95%、全部标注 10–40 nm 真缺口召回 ≥50%（弃权计漏检）。DS-10002 masked F1 下降 ≤1 个百分点，另审错误换轨。 |
| **P2 区域与前端** | `autoseg/anchor/{section,region,reach}.rs` 与 UI/CLI/MCP，约 1,300–2,000 行 | Nav34 人工定义的无关胞质轨迹减少 ≥75%，Nav34、Nav42 已确认轴内丝与根段分别保留 ≥90%。按管报告可信核心 precision ≥95%、已标腔覆盖 ≥70%，防止全标未知过关。比较 3D flood-fill、局部截面和手绘金标。DS-10002 无锚点时检测结果不变；TS_041_B 同配置膜 mask 摘要不变，并复核材料中 `SD@2nm=0.5434`。 |
| **P3 类型化公式与批处理** | `pipeline_dag/{types,expr,planner}.rs`、`contract/ops.rs`，约 1,400–2,100 行 | 100 体同 recipe 重放，同输入、同后端的选择 ID 和边摘要一致；错单位、错 frame、损坏校准资产及超预算请求全部结构化失败。冷启动和已驻留分报，在指定 Mac/Linux 主机各测 30 次：已驻留 33M 体“提案→验证→选择”p95 <1 s，189M 体加一次三输入逐点筛选 p95 <3 s，额外峰值 RAM <1.5 GB；单报候选数、GPU 内存、spill、膜重建和输入读取耗时。 |

发布门槛以**新增连接是否正确**为先。补长的纳米数、变少的连通分量和更整齐的渲染都不能替代桥级盲审。若桥精度或域校准未达标，仍可交付原始轨迹、候选虚线、区域选择和公式系统，自动接受桥保持关闭。