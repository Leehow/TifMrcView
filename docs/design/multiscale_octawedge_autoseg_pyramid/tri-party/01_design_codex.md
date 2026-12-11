# True Multi-Volume OctaWedge → AutoSeg 级联设计

**核心决策：跨尺度传递带物理坐标的结构假设，每一级用本级真实密度决定哪些假设可以升级为测量。** `bin4` 给出膜面走向和束的覆盖范围，`bin2` 定位膜壁、独立发现单丝，`bin1` 修正边界、分裂和补漏。粗尺度已经看见、细尺度未能验证的结构仍可展示，但保留原始分辨率和证据等级。这样既能利用 `bin4` 的 Z 向闭合，也能防止一个粗体素在 `bin1` 上变成 64 个貌似独立的观测。

实现限定在 `src-tauri` 及其现有调用方。沿用 OctaWedge、TmvSegNet-M、Classical v5 和 `ParentCoverageLedger`。本期排除新模型训练、非刚性配准、常驻 Daemon、全局缓存和跨项目文件搜索。以下以指定提交 `0f40695` 为基线；当前工作树 HEAD 为 `eb5e64c`。已直接核对基线中的 `train_pyramid_coarse`、`apply_physical`、`f_cut` 分支。下文阈值、耗时和质量指标均为待验证的设计值。

## 1. 生产契约：在完整数据的物理量输出点旁路写盘

```text
              OctaWedge 同一训练任务
无 Check ── train_pyramid_coarse(完整 halves) ──┐
有 Check ── train(移除验证倾角) → 验证          │
                   └─ apply_physical(完整 halves) ─┤
                                                ↓
                                  FullPair → ScaleSink → MRC + manifest
                                                            ↓
CLI / Desktop / MCP → resolve → register → ValidatedPyramid
                                              ├─ sheets → 膜面 → vesicles
                                              └─ rods   → tracks + ledger
                                                        ↓
                                          目标网格 labels + 证据报告
```

新增私有类型 `FullPair<'a> { even: &'a [f32], odd: &'a [f32] }` 和 `ScaleSink::emit(level, grid, pair: FullPair<'_>)`。构造能力仅交给持有完整输入身份的执行路径。`Check` 训练递归传 `None`，即使产生了有效的 `[ca_out, cb_out]` 也没有写盘能力。无 `Check` 时，在每个递归层生成物理单位预测之后、父级标准化或消费 `prior` 之前借用两半。有 `Check` 时，只在验证结束后的完整输入重放中启用 sink，并将其传进子层。**必须覆盖 `f_cut <= 0`**：现有父级会跳过该子层的 `apply_physical`。若用户要求导出这个已训练层，则只补一次完整数据推理，仍禁止将它注入父级；分别记录 `train_steps`、`full_apply_calls` 和 `export_only_apply_calls`。零额外训练可验收，额外推理开销也能查清。

默认每级只写一份 mode 2 little-endian `f32` MRC，`rawHF=(even+odd)/2`，不持久化 halves。`--export-pyramid wiener` 使用**该级**完整两半和 spacing 拟合 Self-Wiener；拟合失败记录原因，禁止给原始均值挂 Wiener 名。`raw|wiener|both|off` 可显式选择。`bin1` 输出附带两级时，单变体增量为目标 `f32` 字节数的 `1/8+1/64=14.0625%`，双变体为 `28.125%`。

```text
3_clean/<target>.pyramid.json
3_clean/<target>.pyramid/<run_id>/bin4.rawHF.mrc
3_clean/<target>.pyramid/<run_id>/bin2.rawHF.mrc
2_tomograms/<stem>.tomo.json
```

manifest v1 包含 `run_id, series_id, target_sha256, full_input_halves_sha256, check_used, application_domain="full", levels[]`。各层记录 `absolute_bin, factor_from_target, dims_xyz, spacing_a, origin_a, dropped_high_xyz, variant, sha256, path, f_cut`；原始绝对 bin 未知时只声明相对倍率。目标 raw/Wiener 各自按文件哈希绑定。`Tomogram` 增加可缺省 `pyramid_manifest`，指向目标条目，保留原有独立重建条目的语义。文件写入同卷唯一临时目录，`sync_all` 后 `rename` 成不可变运行目录，最后原子发布 manifest 并同步父目录。项目 JSON 用项目写锁重读、合并再原子替换；并发覆盖同名目标必须核验目标哈希。项目索引更新失败时旁车仍能发现已提交输出。取消时清理本次未发布目录。

## 2. 消费契约、坐标和配准门

```rust
struct PyramidOpts {
    discover: bool,
    supplied: BTreeMap<u8, PathBuf>, // absolute bin 2 or 4
    variant: VariantPolicy,          // MatchTarget | RawHf | Wiener
    require_external: bool,
}
struct RegisteredLevel {
    source: VolumeReader,            // read_box(Box3, &mut [f32])
    grid: VolumeAffine,
    to_target_a: [f64; 3],           // source world + t = target world
    valid_target: Box3,
    evidence: AlignmentReport,
}
struct ValidatedPyramid {
    target: VolumeReader,
    levels: BTreeMap<u8, RegisteredLevel>,
}
```

只允许 `resolve_and_register()` 构造 `RegisteredLevel`。逐级候选优先级为显式路径、目标哈希匹配的旁车、同一 `<stem>.tomo.json` 的 wedge 条目、同项目 `3_clean/` 内严格匹配 series/stem 的名称。排除 trust、half、标签、未提交文件；同来源优先同变体，再选有声明的另一变体并记录。显式路径锁定该层，失败后不偷偷换文件。自动候选通过验证后才可入选；同优先级多个不同重建均合格且没有唯一身份依据，报告歧义。只有一路外部层合格时可混合使用，并逐层标 `external|boxBin|target`；全失效时走原单文件路径。`require_external` 将缺失或拒绝转为带原因的失败，供消融使用。

**坐标只有一套。** 解读 MRC 时先通过 `MAPC/MAPR/MAPS` 规范到 XYZ，校验字节序、标定、扩展头和数据长度。设源到目标的世界平移为 `t`，目标索引 `i` 对应源浮点索引

\[
u_s=\big[o_t+(i+0.5)s_t-t-o_s\big]/s_s-0.5 .
\]

逐轴计算，内部 `f64`，Å 到 nm 只在算法入口乘 `0.1`。同源二倍层 `o_s=o_t, t=0`，因此 `u_s=(i+0.5)/2-0.5`。`bin2_buf` 对完整 `2³` 块求均值，粗尺寸 `floor(n/2)`；奇数末端没有粗证据，仍由细级原生路径覆盖。禁止按两端点拉伸尺寸。MRC 的轴序可规范化，手性并不能仅由这三个字段证明；未知镜像不自动修正。[CCP-EM MRC2014 规范](https://www.ccpem.ac.uk/mrc-format/mrc2014/)

**把已知几何的验证与未知裁剪的位置搜索分开。** 同源旁车、显式 crop box 或有可靠原点的配对，固定预测变换，仅允许每轴 `≤0.5` 粗体素的残差；相同 FOV 的零原点配对也固定在零附近。只有物理尺寸确实呈包含关系、源大于目标且原点缺失或不可信时才搜索 crop translation。已知斜切参数冲突、逐轴 spacing 比偏离预期 `>1%`、目标有效交集 `<95%`，拒绝该配对。`z_offset` 只在重建几何可还原时参与预测，不能直接当成 MRC 原点再加一次。

1. 将目标抗混叠降至粗网格，在两体共同物理频段取 `DoG(2,8 nm)`；屏蔽非有限值、填充边框和饱和金珠，分块减中位数并按 `1.4826·MAD` 归一化。极性由生产元数据或显式约定优先确定。未知时仅在搜索块试验两种符号，整层固定一符号，并计入多重搜索。
2. 未知 crop 在抽稀代理上做 **valid linear ZNCC**。零填充 FFT 求分子，滑动和与平方和求局部方差，只枚举能容纳目标的位移。保留相距至少 8 粗体素的前 4 峰，在原粗网格 `±3` 体素复算，再局部二次拟合到 0.25 体素。已知位置直接核验。裸相位相关的 FFT 峰有周期歧义，低 SNR 也可能放大谱噪声。[scikit-image 配准实现说明](https://scikit-image.org/docs/stable/api/skimage.registration.html)
3. 搜索与复核使用空间分离、留保护带的块；验证块不参与排名。初始门限为至少 12 个有纹理的验证块、覆盖至少 3 个 Z 分带，块内 ZNCC 中位数 `≥0.35`、第 20 百分位 `≥0.15`、同频段梯度向量相关中位数 `≥0.20`、局部位移残差 P90 `≤1` 粗体素。搜索情形还要求首峰比次峰高 `≥0.08`。三真体时分别检验 `4↔2, 2↔1, 4↔1`，复合平移和直接平移相差 `≤1` 个 bin4 体素。注册拒绝发生在读取任何粗 mask/track 之前。
4. Nav42 的验收值是粗图中的 XYZ 偏移 `[256,768,32]`；两张零原点图应得到 `t=-offset*s_bin2`。位置匹配和证据独立是两件事：同源噪声经 box bin 也能得到很高 NCC。另一个可辨识性边界是，未标原点的合法 crop 与同一大体中的另一合法平移 crop 仅凭强度无法区分。移植检验必须区分**固定 FOV 故意错移**和**允许搜索的未知 crop**；后者要强制特定位置，须提供可信 crop box。

## 3. 膜与囊泡：逐级继承中面，细体决定壁厚

在每个真实层单独做一次膜检测。同外层融合连接时关闭该层内部的合成 coarse pass，避免同一粗先验重复投票。保留 `use_native_tmv`、10 Å 模型分析网格、体积分数及 Hessian 可信度检查和既有后备检测器。10 Å logits 上采样只能提供定位窗口；`bin1` 的亚模型网格边界位移必须有原始 `bin1` 密度支持。

- `bin4` 输出物理中面样本 `(p,n,score,parent_id)` 和覆盖范围。取沿法向 `±1.5, ±3 nm` 的局部峰，复用 `fuse_coarse_pyramid_ridge` 的 crest 判定。`bin2`、`bin1` 都在完整有效 FOV 运行本级原生种子检测，从而能发现父级完全漏掉的膜。
- 每个父中面点映到子层，沿法向在 `±min(3 nm, 2*s_parent_nm)` 搜索。子层定位分数建议 `S=L_native+0.5·clip(Z_sheet,-3,3)`，`Z_sheet` 为本级密度的有符号法向片状响应，相对邻近背景按 MAD 标准化。按 `S` 选局部极大；原生强种子 `L_native>0` 可独立保留，弱候选要求 `L_native≥-0.75`、`Z_sheet≥2`、与父法向 `|dot|≥0.7`，并通过对象级空模型门。两相邻平行壁抢同一候选时只归最近的匹配壁；歧义处停止提升。
- 每次提升级先用未融合细层 logits 调用 `is_cleft_sandwiched`。恢复沿用 `recover_sheet_geodesic` 的强弱阈值 `0/-0.75`、切向 `6 nm`、法向 `1.5 nm`。禁止不同锚点组件通过弱体素相连。最终半厚由本层法向响应回落位置决定，先设上限 `2 nm`。无细层支撑的 Z-wall 保留为 `coarseOnly` 中面供叠加查看，排除在细分辨率面积、厚度和定量 labels 外。囊泡从融合膜面拟合，记录闭合面积中 `coarseOnly` 的占比；依赖粗层封口的对象只报候选。

**内存上限必须从文件入口兑现。** 当前 `segment_file()` 在分派前即调用 `pipeline::load`，仅修改融合内核不能解决整幅 bin1。新路径先开 header，再用带界限的 `pread` reader；输出按 Z 写既有 TIFF 标签格式，大文件提前检查 writer 的 BigTIFF 支持。模型在分析网格按原推理步幅、padding 和重叠权重计算，每个 slab 完成全部重叠累加后再释放。子级原始密度、插值 logits 与细节响应只在 `128×128×64` 核心块及 halo 内驻留。上下文按**串行算子的支撑半径相加**，分别计算模型 overlap、密度滤波截断、9 nm cleft 检查和 geodesic 传播；不能统一取一个经验 halo。

强锚点先做 tile 内 26 连通，跨面、棱、角记录等价对并归并，再用全局组件 ID 作第二遍有限距离恢复；分块边缘不能自行决定两壁是否连通。临时掩膜按位、组件按行段存盘，病态行段数超预算则外排排序。调度器按实际含 halo 的字节数领取 permit，模型/GPU 工作区单独计入。禁止在分块结束后再拼成四个全尺寸 `Vec<f32>`：该 ROI 每个数组是 **2.00 GiB**，四个已达 8 GiB。

## 4. 丝：保留 bin2 原生追踪，在 bin1 增加独立发现通道

`rods.rs` 的主要改动是把 `box_bin_volume` 的供数点改为已验证层读取接口。各体独立使用固定全局 robust 统计量和已确定的密度极性；Wiener 图可引导位置，验真必须读取报告所列的本级图。不同滤波变体不能共享幅度阈值或充当独立重复证据。

| 层 | 候选与验证 | 输出 |
|---|---|---|
| L0 / bin4 | `build_classical_v5_evidence → trace_filament_polylines`，只裁目标物理域加 halo | `CoarseInherited` trunk，初态 `UnresolvedBundle` |
| L1 / bin2 | 全域运行既有 136° native pass；另在 trunk 的 12 nm 包络做 `extract_coarse_prior_splits`，以本级 `verify_filt` 和既有 Bonferroni 门确认 | 原生分支即使没有父束也保留；分裂丝记录 `parent_id` |
| L2 / bin1 | 引导轨迹加 20 nm 后分瓦片执行 DoG `1.5/2.6 nm`、`sep_r=5.0 nm`、`claim_r=5.4 nm`；另在全 FOV 流式寻找未认领的高响应脊线种子，再局部追踪 | `FineResidual` 加 `discovery=guidedSplit\|unguided`；父轨迹只有本级通过的弧段才升级 |

L2 全域种子通道解决“所有父级都漏掉的独立丝”。对密度脊计算切向连续性、中心与横截面背景环的局部对比，按验证弧长和方向对照等长、同方向的背景曲线。定位微调限制在法向平面 `≤2 nm`，得分下降则保留父层坐标与原验证层。瓦片重叠按弧长重合及切向一致性去重，不用端点距离吞并交叉丝。**粗膜占据体不能作为排除丝的硬掩膜**；只在最终标签栅格化时解决显示冲突，tracks 始终保留通过验证的几何。

世界坐标中以既有 4 nm 弧长格结算 `ParentCoverageLedger`，只让验证通过的 `SingleFilament` 子弧段销账；连续未解释 `≥24 nm` 仍输出 `UnresolvedBundle`。同一根 bin2 丝被 bin1 局部更新时保留逻辑 ID，附分段 `verifiedAtBin`，禁止双计。STA/dock 必须按 `kind` 和实际验证层筛选，粗束和仅供显示的继承项不得进入单丝集合。

**零 FP 的边界。** 注册失效可在代码层保证“贡献自该先验的对象数为零”；任意高斯噪声在任意随机种子下绝对零检测，同时对真实结构保持灵敏度，无法由有限统计阈值保证。发布门定义为冻结的 null 套件中实测零 FP。新增对象门按膜片连通面积及片状对比、丝弧长及管状对比分别评分；离线用全流程空体的**每体最大对象分数**校准，按网格尺寸、滤波变体、各向异性噪声及搜索分支分层，取联合最大统计量的 99.9% 分位作初值。校准、调参和最终 null 种子隔离。测试覆盖独立噪声、同源降采样相关噪声、保谱随机相位和 WBP 有色噪声。拒绝移植先验后仍执行目标单图路径；真实错位目标上可能有真结构，验收要求是零移植贡献，纯噪声目标才要求总输出为零。若旧单图路径本身在冻结 null 上失败，应报告兼容性与统计门的冲突，不能只在测试命令里清空 labels。

## 5. CLI、Desktop、MCP 与可追溯性

```text
tmv wedge ... --export-pyramid raw|wiener|both|off
tmv autoseg B1.mrc --out x.labels.tif
tmv autoseg B1.mrc --coarse-vol 4=B4.mrc --coarse-vol 2=B2.mrc \
    --no-auto-pyramid-volumes --require-pyramid-volumes
tmv autoseg B1.mrc --no-auto-pyramid-volumes --out single.labels.tif
```

`AutoSegOpts` 增加默认 `pyramid_volumes: PyramidOpts`；`discover=true`、`supplied={}`、`variant=MatchTarget`、`require_external=false`。`--no-auto-pyramid-volumes` 仅关闭发现，重复指定同一 bin 报错。原 `filament_pyramid` 继续控制追踪策略。Desktop `autoseg_run`、`tomo_wedge`、`tmv figure --autoseg` 共用同一解析器。UI 默认运行，仅显示 `真三层 / 混合 / 单图回退`；展开显示路径、物理偏移、变体、相关分数和拒绝理由。任务取消沿用现有 `AtomicBool`，按块检查。

- **L1** 保留 `tmv_autoseg({input,out?,classes?,...})` 和 `tmv_wedge(...)`，默认发现。**L2** 在相应 profile schema 增加 `pyramid_volumes?:{bin2?:string,bin4?:string,discover?:bool,require_external?:bool,variant?:"match"|"rawHF"|"wiener"}`，wedge 增加 `export_pyramid?`。复用路径保护和严格未知字段检查。
- **L3** 在既有 `PipelineSpec` 注册文件型节点 `{"id":"s","op":"seg.autoseg_pyramid","input":"B1.mrc","out":"x.labels.tif","pyramid_volumes":{"bin2":"B2.mrc","bin4":"B4.mrc","require_external":true}}`。`tmv_pipeline({nodes:[s],edges:[]})` 与 CLI 落到同一服务，DAG 不把三个 MRC 展开成驻留内存的张量。
- `<labels>.autoseg.json` 增加 `pyramid.{mode,levels,rejected,alignment,threshold_version,completed_stages,coverage}`，包含输入 SHA-256、世界变换、有效域、符号、验证块统计、模型指纹和资源峰值。膜的证据等级用可选同网格 `u8` 辅助栈保存，枚举 `none,bin4Only,bin2Verified,bin1Verified`；主 TIFF 维持既有类别编码。`.tracks.json` 仅增加 `sourceBin,verifiedAtBin,verifiedSpans,parentIds,discovery`。预算耗尽应报 `partial` 并列出未扫描范围，不能将未运行的 L2 标成“无新增”。

## 6. 实施顺序与发布门

| 阶段 | 改动位置与工作量估算 | 合入前必须取得的证据 |
|---|---|---|
| Phase 0 | `autoseg/grid.rs`、fixture、benchmark driver，约 350–550 行 | 固定六臂输入哈希、裁剪框、模型与随机种子；重跑单图基线；建立金珠、膜隙、70° 分支和独立丝的盲标 ROI |
| Phase 1 | `wedge.rs`、`tomo/{dataset,pipeline}.rs`、新 `autoseg/volume_set.rs`，约 900–1,400 行 | 两种 Check 模式、`f_cut=0`、两级递归、断电/取消均测试；训练步数不变；小体导出逐级与完整数据参考推理相符；Nav42 偏移误差 ≤0.5 粗体素，奇数尺寸坐标往返误差 <`1e-5` 体素 |
| Phase 2 | `membrane/mod.rs`、`autoseg/{mod,sheets,rods,pyramid,bridge}.rs`、分块 reader/writer，约 1,800–2,800 行 | 小体整幅与分块结果对照，跨块膜隙和分支拓扑一致；父轨迹不双计；L2 可找到无父独立丝；无 companion 单图回归；峰值统计包含输入、标签和设备工作区 |
| Phase 3 | `cli.rs`、`desktop.rs`、`mcp/{legacy,router,resources}.rs`、DAG 注册及两个 UI 入口，约 650–1,000 行 | 同一输入经 CLI/Desktop/MCP 产生相同选层、变换、来源与计数；旧测试绿色，逐臂持久化结果及失败记录 |

Nav42 六臂依次为 raw bin1 单图、bin4 单图、bin2 单图、去楔 bin1 单图、真三体、null。前四臂关闭发现，第五臂显式锁定两份 companion；第四、五臂均分开运行 rawHF/Wiener，比较时固定同一目标变体。每臂同一物理 ROI、classes、预算与硬件，记录冷启动一次及三次热运行中位数。四片 `Nav34/40/42/43` 完整 bin2 另验配准与规模，禁止拿 Nav42 同一批验证块既定阈值又证明低拒绝率。

**建议冻结的验收线**如下。三体 ROI 峰值 RSS 目标 `<12 GiB`、硬限 `<16 GiB`；完整 bin2 双体目标 `<16 GiB`、硬限 `<20 GiB`。同机 CPU 三体 ROI 耗时初始预算为实测去楔 bin1 单图的 `≤1.5×`，L2 必须完成全域种子扫描。有效配对全部通过并报告样本数；错误身份、固定 FOV 错移和随机相位移植全部拒绝。独立保留 300 个 null 体，要求零膜组件、零单丝、零粗束；即使全过，按独立试验推算的每体误报率单侧 95% 上界仍约为 1%。

科学验收按盲标的物理对象比较。要求已标注的 70° 分支全部保留，12–15 nm 膜隙新增桥接为零；与 bin2 基线配对的已确认单丝保留率目标 `≥95%`，并报告 bin1 新增丝的人工确认数、总数及边界定位误差。膜按表面积、法向距离和 Z-cap 连续性评价，单列粗层支撑面积。`90` 条轨迹、`2,210,765` 膜体素是复现实验的参照；增加轨迹数或膜体素数本身不能证明级联改善。