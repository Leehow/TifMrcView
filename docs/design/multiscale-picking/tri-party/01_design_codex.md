# TifMrcView Pro 多尺度自动挑颗粒设计

**建议把跨尺度工作的基本单位定为一个可检验的假设 `Proposal`。** 它描述“在物理坐标 \(p\) 附近，可能有一个直径 \(D\) 的颗粒”，允许中心不准、姿态未知、甚至两个颗粒共用一个粗峰。`bin2` OctaWedge 负责让这些假设尽量少漏；`bin1` raw 只回答三个问题：这里有没有实测信号、一个颗粒能否解释它、指定的小目标区域里还漏了什么。三者共用一个有界 ROI 读取器和一套实测频域算子。

这个划分有一个直接的科学收益：**“发现一个三维物体”“它符合某个已知结构”“它可以进入某项 STA 分析”是三个独立结论。** 无模板模式也能交付有价值的中心和拥挤区拆分，同时不会把局部高频能量解释成分子身份。整个设计不需要新模型训练、常驻 daemon、整图 `bin1` 六维搜索，也不改 OctaWedge 训练或 STA 迭代器。

## 1. 路由、坐标与证据边界

```text
.tomo.json / CLI 显式绑定 / GUI 当前项目 / MCP
                       │
                resolve → PickPlan
                       │
    bin4? ── bin2 look/raw ── Stage 1 ── Proposal 表（世界坐标、尺度、姿态候选）
                                           │
 raw/CTF + 实际倾转几何 ── RoiReader ───────┼─ 2A 局部验证
                                           ├─ 2B 拥挤组单体/双体比较
 labels/TMS-1 + 大颗粒占据区 ───────────────┴─ 2C 小目标补搜
                                                     │
                                  Decision 表 → 桌面复核 / CSV / TMVSEED1
 raw volume / raw series ────────── StaEvidence ──────────────→ card / STA
```

新增 `PickPlan { source_id, frames, proposal, evidence, measured_support, roi, capabilities }`。按显式路径、同一 `.tomo.json` 登记关系的顺序解析。`Dataset.stack/angles/alignment` 定义 acquisition；`Tomogram.kind/bin/method/phase_flipped/halves/look` 描述重建和 look 的关系。`labels` 由已绑定的分割产物或显式参数提供。相同 bin、尺寸或文件名前缀均不足以认定同源。显式绑定仍须通过几何检查。多个候选同等可信时返回路径列表及歧义原因。`plan` 阶段逐项输出 `raw_bin1/raw_bin2/look_bin2/look_bin4/labels/series`、来源、变换和各阶段可运行的理由。

**统一几何。** 内部采用右手系 `WorldNm([f64;3])`，在读入时处理 MRC `MAPC/MAPR/MAPS`、原点与轴向。令 \(o\) 为体素外角原点，\(A\) 为包含 voxel spacing 和轴方向的矩阵：

\[
p=o_c+A_c(i_c+\tfrac12),\qquad i_f=A_f^{-1}(p-o_f)-\tfrac12 .
\]

同轴时即 `i_f=s*(i_c+0.5)-0.5+offset_corner`。这里有一个已核对的实现陷阱：`9088430` 的 `sta::project::to_raw` 把 `Look.offset` 用在**中心索引**仿射 `raw_voxel=scale*look_voxel+offset` 上。因此同轴适配时 `offset_corner=Look.offset-(s-1)/2`；已有变换只组合一次。整数 box bin 的 `crop_end_vox=n%k` 只截正端，不平移原点。粗层覆盖外的细层尾带记为未覆盖。不同密度文件先按申明变换取重叠区，执行 `d65ad25` 的 coarse CC，保留各轴峰移 `≤1` coarse voxel、`peak_z≥5`、`peak_r≥0.15` 三道门。CC 用作错配否决；亚像素精度由确定的重建几何和往返测试保证。labels 通过其父密度的绑定及网格摘要校验，不能拿离散标签与密度直接做 CC。

| 可用输入 | 实际路线与输出语义 |
|---|---|
| `bin2 look + bin1 raw/3D-CTF` | 完整路线；`bin4` 可估背景或大目标尺度，不能作为 bin2 必须通过的前筛 |
| `bin4 look + bin2 raw` | `4→2`，按 bin2 Nyquist、CTF 和模板可用带宽裁剪验证频段，记录实际 fine bin |
| `bin2 look + bin2 raw` | 同网格、跨密度域验证；可以拒绝增强伪峰，无分辨率升级 |
| 仅登记的 `bin1 raw` | 流式 2× box bin 生成粗块，细查回同一源；缺采样几何则只交付形态证据 |
| 已知仅有增强图 | 允许 proposal 和复核，输出 `ProposalOnly`，禁止构造 `StaEvidence` 或 `card.mrc` |
| 裸 `.mrc`、无绑定、无新参数 | 保留现有单尺度入口与行为；显式请求多尺度时要求声明 raw 身份及像素尺寸，再启用可支持阶段 |

类型上延续 `RawVolRef / RawSeriesRef / PickVolRef / StaEvidence`。Stage 2 构造器只接受经 host 解析的 raw 引用；`card.mrc` 的全部像素来自 raw。按 TS 或互不重叠的空间组预先锁定 gold-standard half 归属，重叠提取框及其拆分子粒归同一组。精姿态作为 picking 产物保存。正式 FSC 流程从共同低通的允许频段初始化，禁止把基于共享高频模板拟合出的姿态当作锁定真值；另做独立留频带或留 TS 的模板偏差对照。单靠“最终重建读了 raw”无法验证选择偏差。

## 2. Stage 1：在增强图上保住弱候选和第二个峰

**Mode A，`--template / --marks`。** 外部模板记录来源、手性、对称性、像素尺寸和有效分辨率。圈选样例通过 `Look` 映回 raw 提取；候选若与样例来自同一区域，只能当训练样例展示。粗层匹配使用 35–45 Å 量级的低通、局部去均值和 Roseman 归一化相关。搜索网格按物理指标重采样，初值 `a_search≤min(D/16,d_coarse/2.5)`，不把原生 bin2 的每个体素都当搜索步长。SO(3) 粗覆盖半径按 `d_coarse/D` rad 设置，按模板对称性去重。先跑宽角网格时，须在候选邻域补足角采样。每峰保留最多三个互异姿态盆地以及实际覆盖半径；姿态分数接近时保留歧义。

**Mode B，`--auto / cards / autoseg particles`。** 三个入口调用同一 `propose_blobs`。默认物理直径阶梯 `6,8,10,14,18,22,28,36,48 nm`，仅启用当前网格能提供至少 8 个体素跨径的档位。按 \(D\) 取 \(\sigma=D/(2\sqrt3)\) 的尺度归一化 LoG，用邻域去趋势后的 `1.4826*MAD` 归一化，噪声下限取同 TS、同组织区有效背景分位数。3D 空间加尺度极大值给中心和直径；Hessian 三轴比值、峰宽和鞍点保留为特征。杆状邻膜目标可降低圆度权重。沿用 raw Tier-0 金珠遮罩并映到搜索网格，增强图只贡献粗响应。`cards` 用通过选择的坐标回 raw 切图。

**Mode C，结构约束。** 接收 TMS-1 物理距离场、带方向表面或 filament corridor。Stage 1 与 A/B 共用 detector，ROI 限制中心的可行域；相关核仍读取边界以外的真实邻域。跨 tile 用 halo 计算、core 唯一归属。第一次去重只合并间距 `<0.35D` 的同尺度响应族，其余邻峰、次峰及鞍点关系进入 Stage 2B。每 TS、组织区和直径档分别记录粗阈值与漏斗，无跨 TS 数量上限。

## 3. Stage 2：同一实测算子上的三种判决

### 2A　有模板验证结构，无模板验证物体

以粗中心取边长至少 `2D+2r` 的 raw ROI，`r=clamp(0.2D,3,6) nm`。外圈供背景估计，中心软窗用于拟合。精查默认频带 `1/25 Å⁻¹ ≤ |k| ≤ min(1/12,0.8*k_Nyquist,1/d_template,k_reliable)`，边缘余弦过渡；`k_reliable` 由独立 raw 半图或匹配背景的传递与噪声诊断设定。粗配准另用低频，空频带返回 `InsufficientBand`。可在抗混叠后以满足该上限的网格计算，再映回原生坐标。bin1 的价值来自可用实测信号，与输出坐标的小数位数无关。

从实际使用的每张 tilt、轴、对齐、重建插值核构造观测算子。在位置 \(p\)，令 \(g_j(k)\) 为 Fourier voxel 对第 \(j\) 张实测切片的重建核权重，`M(k)=1[Σ|g_j(k)|>ε]`，阈值与重建核截断一致。模板传递 `H_p(k)` 按同一重建归一化汇总 \(g_j\)、dose、方向性权重和局部 CTF；未翻相用 signed CTF，已翻相用实际翻相后的传递。带通 \(B\) 与局部背景功率谱 \(P\) 给出 `W=B*M/sqrt(P+λ)`，初值 `λ=0.1*median(P_in_band)`，功率按壳层及 tilt 方向稳健估计，稀疏区向同 TS 背景收缩。先旋转粒子模板，再乘实验室坐标系的 `H_p`。用同一软窗、padding 和局部均值处理数据与预测，计算

\[
s(R,t)=\frac{\Re\langle W Y,\ W H_p T_R e^{-2\pi i k\cdot t}\rangle}
{\|WY\|\;\|W H_p T_R\|}.
\]

候选姿态各在 `±15°–20°` 的 SO(3) 邻域内按 `Δθ≤d_eff/D` 精化，粗到细收缩，平移限于 `r`。峰值 Hessian 负定且峰远离搜索边界时才接受亚体素拟合。姿态盆地无法覆盖、CTF 手性未知、缺 tilt 几何或重建传递无法重现时，降为 `GeometryOnly/NeedsReview`，不合成“精确 wedge”。PyTom 的实测比较支持逐 tilt 的 PSF 和背景对照；2DTM 支持高频模板信号提供特异性，但其二维检出阈值不能直接迁移到已预选的三维 ROI。[PyTom 原始研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC12139429/)；[Lucas 等的独立模板实验](https://elifesciences.org/articles/90486)

**校准搜索后的最大值。** 按 `TS × D档 × ROI类型 × 模式` 分层，取 Stage 1 粗分、局部方差、距膜距离相匹配的负对照候选；在相同位置另跑保谱随机相位模板。两类对照各自走相同位置、旋转和多模板最大化。记录 `z=(s−median_null)/(1.4826*MAD_null)` 和经验尾概率 `(1+#null≥s)/(1+n_null)`。默认每层以至少 256 个对照起步，按尾部精度追加；用独立负区核验 target/decoy 所估 FDP，默认接受线为估计 FDP 上界 `≤5%`。匹配失败、样本量不足或两种对照明显失配，一律进入复核。报告中的 `z` 不解释为标准正态概率。

**无可信高分辨率模板时切换统计量。** 在 raw 上比较“局部背景平面/膜片”与“背景加一个可变轴长的紧致体”，预测均过 `H_p`。用留出观测上的残差改善判断三维物体支持度。有独立 movie-frame halves 时一半拟合一半评价，再交换；否则采用有隔离带的 Fourier 分块，对共轭频点成组划分并用相同窗、相同分割的空区校准。后者只给经验性 `RawMorphologySupported`，不宣称观测独立。通用模型不预测的高频细节不参与身份评分，`identity_score=null`，姿态不确定就不输出。`--marks` 只有同一颗样例、模板频带不足或存在自身匹配时也走此分支。

### 2B　拥挤区拆分必须击败最佳单体解释

仅在以下任一条件触发比较：粗峰间距 `0.55–1.35D`；或粗峰半高长轴 `>1.35D` 且 raw 单体拟合残差有第二个局部峰，局部 `z≥3`。连通邻峰共用一个 ROI。先拟合最佳单体，允许平移、旋转、非负幅度，以及无模板模型允许的轴长变化；在残差中提名第二中心，再回**原始 ROI** 联合拟合两个非负分量。子中心距默认 `0.65–1.35D`，双方都须通过 2A 相应证据门。

比较留出数据的 `Δ=RSS₁−RSS₂`，阈值取同尺度、同 SNR、含细长和双叶形状的已知孤立单体执行**同一选峰过程**后所得 `Δ` 的第 99 百分位。只有超过阈值才以两个子项替代父项。相邻多粒逐个加入，增益不达标立即停止；到每局部组默认四粒的计算预算时将余峰标 `CrowdedUnresolved`，可扩大该组重跑。父项、失败尝试与子项共享 `group_id`，一次性提交。孤立且无次峰的颗粒直接绕过拆分。

### 2C　小颗粒补搜必须有明确的覆盖分母

只对 `6–14 nm` 开启。候选域取用户指定膜侧的 `0–20 nm` 壳层、丝束走廊，或 Stage 1 明确划出的高残差块；扣除 raw 金珠、无效边界和已接受大颗粒的软占据区。无标签时默认使用有界残差块。大颗粒以外的整幅胞质不能自动算作一个 ROI。按物理 core 的并集计算覆盖率；默认预算为有效体积的 `5%`，超限按残差分层确定性排队，输出未搜体积和位置，支持续跑。

膜附近先拟合局部膜法向的一维层状背景，在残差上做多尺度 LoG 和局部 MAD 归一化，每个峰再回原 raw 与“仅有膜片/杆”的空模型比较。金珠本体及实测晕圈硬否决，膜表面仅作背景模型，保留贴膜颗粒。2C 使用单独的壳层空区、膜折点和丝束交叉点校准；按相同位置、尺度搜索最大值计入试验次数。与既有颗粒重叠的候选交给 2B 联合判决。输出明确区分“补搜区召回率”和“全 tomogram 召回率”。

## 4. 有界执行、交接与故障恢复

建议新增 `src-tauri/src/sta/multiscale/{mod,plan,frame,propose,roi_io,transfer,verify,deblend,supplement,calibrate,export}.rs`。核心接口为 `plan(InputSpec)->PickPlan`、`propose(&PickPlan)->ProposalStream`、`evaluate(RoiBatch,&RawEvidence)->DecisionBatch`。`autoseg::particles`、`cards`、CLI、Tauri、MCP 只做输入适配。CLI 增加 `--pick-scale auto|single|multi`、`--fine-raw`、`--pick-roi`、`--supplement off|roi`；沿用 `--raw/--template/--marks/--auto`。MCP 提供 `pick.plan/run/status/cancel`，返回计划、进度和 artifact 引用，避免通过 JSON 传输体数据。

- **磁盘读取。** `roi_io` 校验 MRC endian、mode、轴序、`NSYMBT`、文件长度及所有 `u64` 偏移。按文件轴顺序计算 `1024+NSYMBT+bytes_per_voxel*((s*ny+r)*nx+c)`。先按 section slab、再按平面 Morton 顺序排 ROI，合并邻接行段。Unix 用 `FileExt::read_at` 循环补齐短读，Windows 用 `seek_read`；稠密区域改连续读 slab。双缓冲总计 `≤512 MiB`，大文件不整体解码。粗层、CC 检查、Tier-0 和标签距离场也走分块，否则程序会在 fine kernel 启动前越过内存上限。
- **计算。** Rayon 负责解码和 CPU 基准实现；一个设备队列按 FFT 形状、频带及传递误差容限组批，缓存旋转模板，逐批归约最优姿态，不保存 `rotations × volume`。提交前为输入、R2C、回转、FFT workspace 和 staging 一并预留字节。桌面 host 软限 `3 GiB`，独显设备软限 `5.5 GiB`；Apple unified memory 用同一预算账本约束总增量。预算不足先缩批再回 CPU。用少量代表块估算 2A/B/C 与校准开销；超预算返回可续跑的 `Partial`，禁止用漏算对照或减少候选伪造加速。
- **事务与复现。** `runs/<run_id>/` 持有不可变 plan、输入摘要和按 slab 原子发布的 decision shard。键包含输入内容摘要、frame、tilt/CTF、mask、模板、频带、算法版本、seed 和数值后端；路径及 mtime 仅用于查找。不同 Agent 各写自己的 run；同一 run 单写，多读。临时文件 `sync_all → rename`，manifest 最后提交。取消后只复用校验通过的完整 shard。RNG 以 `(run_seed,source_id,proposal_id,test_id)` 派生。固定归约顺序，同分按 `(source_id,z,y,x,rot_idx)` 排列；阈值附近和后端浮点分歧区由固定 CPU 路径复判。
- **交接格式。** `9088430` 的 `TMVSEED1` 记录固定 **40 bytes**，只有法向，无法保存完整 Euler pose。保留 ABI。按粒径组与定向语义分文件，显式设置 `CornerHalf`、原点、手性及 flags；无方向颗粒清除默认 oriented/cone flags。逐粒来源、粗细分、单位、四元数、带宽、父子关系和拒绝原因写 `decisions.ndjson`，接受项同步写 `particles.csv`。用 `(source_idx,unit_id,patch_id)` 唯一关联；header `producer` 保存相对路径与摘要，host 校验后才认定绑定。需要独立流转的 seed 文件可将逐粒最小来源表直接嵌入 `producer`。`TMVSCOR1` 继续驱动 Patch 阈值拖动，详情按 ID 取；`picks.report.json` 提供每粒决策索引及分层漏斗，区分 `Bin2Verified/Bin1Deblended/Bin1SmallSupplement/Bin2Fallback`、`Rejected` 和 `Deferred`。高频姿态只在支持它的消费者显式读取后生效。

## 5. 实施顺序与硬验收门

以下是**拟议阈值，不是已有跑分**。约 `4,000–6,000` 行新增 Rust，最大不确定项是各后端 FFT workspace 与位置相关传递复现。先在 `d65ad25` 的 raw 域隔离上接入；`TMVSEED1/TMVSCOR1` 按 `9088430` 的协议测试。当前方案仅核对了指定提交的源码和方法文献，未运行数据集。

| 阶段 | 可独立交付项 | 进入下一阶段的条件 |
|---|---|---|
| P0，约 800–1,100 行 | resolver、frame、流式 reader、计划与兼容出口 | 奇数尺寸、非零原点、轴置换往返 `<10⁻⁵ voxel`；故意错配被拒；裸 MRC 单尺度结果与固定基线一致；增强域进入 STA 的负向测试全部通过 |
| P1，约 1,500–2,200 行 | 双模式 Stage 1、CPU 版 2A、校准与交接 | CPU 小 ROI 与直接傅里叶求和相关值差 `<10⁻⁴`；楔内注入信号不能提高 raw 验证分；逐粒来源可从导出反查 |
| P2，约 1,100–1,700 行 | 2B、2C、GPU 分批、桌面复核 | 通过下表拆分、补搜与假阳性门；8 GB 显卡和 16 GB unified-memory 机器完成规定负载 |
| P3，约 600–1,000 行 | 冷盘性能、跨后端复现、盲评及 STA 对照 | `4096×4096×600` 下桌面额外峰值 `≤4 GB`、服务器 `≤8 GB`、独显峰值 `≤6 GB`；完整无延期作业 `T₂/T₁` 中位 `≤1.5`、P95 `≤2.5`，计入 I/O、null 与导出 |

消融固定为 `S0=现行 raw 单尺度`、`S1=仅多尺度粗提案`、`S2=S1+2A`、`S3=S2+2B`、`S4=S3+2C`。额外跑 `S2(raw coarse)` 隔离增强图收益。所有组锁定 TS、直径、ROI、审阅集与计算预算，记录每阶段候选数、芯片型号、峰值内存、读取字节和冷盘时间。坐标用一对一匹配，容差 `0.25D`；真实数据在预先抽取的互盲复核区域计算指标，争议项单列。

| 数据与主比较 | 预注册 pass/fail |
|---|---|
| **10045，7 TS**；S0/S1/S2，单列 TS_08、TS_09 | S1 在复核阳性上的召回相对 S0 下降 `≤2` 个百分点；S2 保留 `≥95%` 的 S1 真阳性，金珠邻域 FP 减少 `≥50%`。任一富金 TS 的召回下降 `>5` 个百分点即失败；总 pick 数不能替代该指标。 |
| **10988，10 TS**；S2/S3，拥挤区和孤立区分别计数 | 对中心距 `1.0–1.1D` 的已确认双体，双中心同时命中率提高 `≥15` 个百分点；孤立单体过拆 `≤2%`，总体 precision 下降 `≤2` 个百分点。与 RELION-5/Warp-M 的分辨率比较须使用相同 raw、粒数、half 分组和 refinement；单独报告 FSC 与方向性，不从 picking 指标推断。 |
| **Nav42/Nav34**；S3/S4，分别统计膜壳、actin core、胞质 | 锁定整段结构作盲评；同一 precision `≥80%` 下，壳内 `6–14 nm` 形态目标 recall 提高 `≥10` 个百分点，膜折点负区 `FP/µm³` 增幅 `≤10%`。未独立鉴定者只报告形态类别。 |
| **合成 phantom**；`8/14/28 nm`，含真实倾角、CTF、金珠、双叶单体、成对颗粒及纯楔内伪峰 | 分直径报告 PR；`8/14 nm` ROI recall 比 S3 提高 `≥15` 个百分点；`28 nm` 中心误差中位数 `≤1 nm`；双叶单体过拆 `≤2%`；纯楔内伪峰误收 `≤5%`。在独立噪声种子和背景上重复，报告区间及最差组。 |

**首个值得交付的版本是 P1。** 它就能回答整项设计最重要的实验问题：在相同 raw 真阳性保留率下，`bin2` 增强图是否带来更多可复核候选，以及局部 raw 证据是否确实排除了增强伪峰。如果这个比较不过门，应先查候选召回、实测传递和负对照，暂缓为拆分与补搜增加 GPU 复杂度。