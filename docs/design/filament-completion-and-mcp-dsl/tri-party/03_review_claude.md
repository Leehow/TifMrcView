# Stage 3 独立盲审：`v1` 融合稿

## 1. 总体结论

**REVISE_BEFORE_IMPLEMENT**（其中 Pillar 0 的层级激活与继承规则需局部 REDESIGN）。

1. Pillar 1 的骨架是对的（不可变 `Detected`、冻结 Hermite、fail-closed），但统计门在数值上自相矛盾：按稿面参数，BH-FDR 要么一条桥都放不出来，要么在密集束里系统性反保守。
2. Pillar 0 是后贴上去的：层级激活表让 `DS-10002` 落入死区，“阈值合法降低”的推导高估约 2σ，去重与保底继承没有定义。
3. Pillar 2 的 GWN 三个招牌数字（`0.5` / `0.67` / `≈0`）只在法向全局一致且规范（gauge）固定时成立，而 `Nav34` 恰好两条都不满足。

以下数字均为我按稿面参数手算，未跑代码。

## 2. 分级缺陷清单

### BLOCKER

**B1｜§4.3 经验 p 值分辨率与 `q_bh <= 0.01` 不相容**
- **反例**：二期 192 条 decoy，`p_emp` 最小值为 `1/193 = 0.00518`。BH 要求 `p_(i) <= 0.01·i/M`，所以必须有 ≥51.8% 的候选同时取到最小 p 才有任何一条通过。设 `M=400`，其中 120 条是真断口且全部击败 192 条 decoy：阈值 `0.01×120/400 = 0.003 < 0.00518`，结果是 0 条桥。
- **连带**：`K_valid=16` 时 `p_min = 1/17 = 0.059`，永远过不了，所以“`K_valid >= 16`”这条下限形同虚设。
- **修复**：
  1. 改用池化对称标准化零分布。每个候选的 `K+1` 条曲线（观测 + decoy）各自对其余 `K` 条算 `z = (T − med)/(1.4826·MAD)`。
  2. 把全体 decoy 的 z 按 `(取向 bin, 局部 verify_block_sd bin, usable_nm bin, s_nn bin)` 分层入池，`N ≈ M·K ≈ 10⁴–10⁵`。
  3. `p = (1 + #{z_null >= z_obs})/(N_stratum + 1)`，再做 BH。层内 `N < 2000` 时返回 `Undetermined`。
  4. `BridgeProof` 增加 `null_stratum` 与 `n_null`。

**B2｜§4.3 decoy 的“距 `Detected` < 5 nm 作废”制造谷偏置，并且 `K_valid` 必然退化**
- **反例（`Nav42`，六方束，间距 10–12 nm）**：半径 5 nm 的排除盘在 10 nm 间距下覆盖约 91% 截面，12 nm 间距下约 63%。一期 32 条只剩约 3–12 条，全部 `Undetermined`，Phase 1 的“`Nav42` 中位丝长 +25%”无法达成。
- **更糟的一面**：幸存 decoy 全部落在丝间谷底。`T` 还要减去 `±4.5 nm` 侧点，而侧点正好踩在邻丝脊上，所以 `T_decoy` 强负。结果是束内任何零衬度的空 lane（一根丝真实终止，30 nm 后另一根同 lane 起始）都能“严格大于全部 decoy”，这是结构性幻觉桥。
- **接口缺口**：`w_1` 未定义，六方束里换个方位 `T` 就变。
- **修复**：
  1. 取消 5 nm 排除，只作废中心线与 `Detected` 重合（<2 nm 且 >50% 弧长）的 decoy。压到邻丝上的 decoy 保留，它只会让检验更保守。
  2. `T` 的侧向项改为 `r_⊥` 圆环 8 点均值，消除 `w_1` 任意性。
  3. `s_nn < 14 nm` 单独成层（配合 B1 的分层）。
  4. 密集束内功效下降要如实报告 `Undetermined` 率，把“丝长 +25%”改为实测项，不设目标。

**B3｜§3.1 层级激活表有死区，`ScaleOrigin` 语义不闭合**
- **反例 1（`DS-10002`，13.48–13.80 Å/px）**：`a_0 < 15` 触发 2× box-bin，得到 27 Å/px，超出 L0 的 15–20 Å 目标，7 nm 丝只剩 2.6 px。同时 `13.5 > 11.5`，L1 不激活。Phase 1 的验收数据集没有合法执行路径，且 §3.2 写的“细网 9–13.5 Å”与表中“7.5–11.5 Å”冲突。
- **反例 2（`Nav34`，15.25 Å/px）**：只有 L0 运行，但数据流图里 `DetectedTracks` 和 `VerifyField` 由 L1 产出。全部轨迹只能标成 `Bin4Inherited`，可它们明明是原生检出。
- **修复**：反转主从关系。
  1. 原生采样层永远跑现有 `M1 v5` / `M3` 全流程，记 `ScaleOrigin::Native`，保证回归安全。
  2. 更粗层 `a_0·2^k` 仅在落入 15–20 Å 时作为可选先验。
  3. 枚举改为 `{Native, CoarsePriorSplit, CoarseInherited, FineResidual}`，并记录实际 `apix`。

**B4｜§3.1 `Dir_L0` ±18° 锥：阈值推导错误，锥外是盲区，现有 null 测不到**
- **阈值**：方向数从 136 降到约 7，Bonferroni 只把 `Z=5.0`（p≈2.9e-7）放宽到约 `Z=4.4`。再乘 `Env_L0` 的体积占比（假设 5%）也只到约 3.7。稿面想靠它救回的是 `Z≈1.5–3.0` 的弱段，差约 2σ。
- **自证偏置**：`Dir_L0` 来自同一份数据的分箱。真主干旁边与之平行的噪声脊会在降阈后变成“拆出的子丝”，而这正是用户期望看到的图像。`null42` / `null34` 在 L0 没有主干，也就没有 `Env_L0`，所以对这条路径是空测。
- **盲区**：`Env_L0` 内、锥外的丝（Arp2/3 70° 支、根部散开的 rootlet、被分箱抹平的弯曲段）既不在锥内，又被“`Env_L0` 之外才跑 136 方向”排除，永远检不出。
- **修复**：
  1. `Env_L0` 内同时跑 136 方向全扫（原阈值 `Z >= 5`），与锥内结果取并集。锥只用于降阈。
  2. 降阈下限由包络移植 null 标定：把真实 `Env_L0` / `Dir_L0` 套到 `null42` / `null34` 上跑 L1，必须 0 轨迹。再加“null + 单根合成丝”测试，额外子丝必须为 0。
  3. `|κ|·18 nm > 0.3` 的弯曲段把锥放宽到 35°。

**B5｜§5.1 GWN 的规范未固定，逐分量符号任意，“全局 >50% 才回退”造成翻转**
- **规范**：周期边界下 FFT Poisson 的 DC 分量不定，`0.52` / `0.35` 这两个绝对阈值没有意义。微绒毛必然被体边界截断，周期镜像还会泄漏。
- **定向（`Nav34` 平躺管）**：顶底膜缺失后，左右壁是两个不连通分量。Hoppe MST 不跨分量传播，相对符号任意；局部尺度看又近似平面，会被判 `Unoriented`。
- **翻转推演**：若管 A 右壁被翻向，A 的腔内 `w ≈ 0`，而 A 右壁与 B 左壁之间的胞外冰缝 `w ≈ 0.67`，被判 `Inside`。这直接违反验收项 `U1 = 0`。
- **阈值余量**：两条平行壁在轴心的 `w = 2α/π`（α 为每壁保留的半张角）。理论 60° 给 0.667；膜网络在陡法向处召回衰减到约 45° 时 `w = 0.50`，落入 `Unknown`，种子条件 `unknown_nm <= 10nm` 全灭。
- **回退不一致**：全局 49% 和 51% 的 `Unoriented` 会切换整套引擎，而 `confidence` 的标度（`w` 与围合度）不同，却共用同一组阈值。
- **修复**：
  1. 用自由空间 Green 函数（Hockney，或 ≥2× 零填充）求解，并以远场 `w=0` 定规范。
  2. 分量级定向：对 ≥40 nm 的面片做鲁棒柱面/二次曲面拟合，弧矢高 ≥2 vox 才定向，法向指向曲率中心（47° 弧在 `R=50 nm` 时矢高约 16 nm，可测）。
  3. 对向壁配对后法向必须相反，否则该对贡献清零，其影响带强制为 `Unknown`。绝不允许带符号错误进入求和。
  4. 回退按连通区域逐个决定，`construction` 记录每个区域使用的引擎。
  5. 围合度标定为“等效立体角分数”后再套阈值。
  6. `w` 除以局部可恢复法向占比，做缺失楔归一。

### MAJOR

**M1｜§4.3 保护带把最常见的短断口全部拒掉**
- **反例**：`h ≈ 4.8 nm`，两端共扣 9.6 nm，又要求 `usable_nm >= 6`，所以 `d < 15.6 nm` 一律 `InsufficientEvidence`。Context 给的断口范围是 10–40 nm，10–15.6 nm 这一档直接归零。
- **修复**：
  1. Phase 0 先统计挑战集的 `d` 分布。
  2. 新增 `EdgeKind::ShortGapUntested`，只报告，不合并，不计入长度。
  3. 若该档占比 >30%，再做端点泄漏解析扣除（线源 ⊗ DoG 核）以缩短 `h`。

**M2｜§4.3 两期混用属于选择后推断，`M` 未定义**
- **反例**：零假设下通过一期的概率是 `1/33`。在通过者中，“击败全部 192 条”的条件概率是 `33/193 = 17%`，不是 `0.5%`。若 `M` 只数一期幸存者，BH 就建立在被选择过的 p 值上，是无效的。
- **修复**：明确 `M` 为全部几何候选，未过一期者记 `p=1`。或者采用 B1 的池化方案，二期只用于加密池，不再单独出 p 值。

**M3｜§3.1 L2 的 `bin1` 壳层既不“受限”，也没有 null**
- **反例**：微绒毛内部几乎处处距膜或丝 ≤25 nm，ROI 约等于整个细胞。`Nav42` 的 `bin1` 约 `1856×1856×440`，单份 f32 约 6 GB，光 `Vec<bool>` 壳层就 1.5 GB。
- **失真风险**：`σ=1–2 nm` 的频带贴近 CTF 首零点和双层膜叶间距，膜旁旁瓣会被当成“侧向桥”。目前没有任何 `bin1` 尺度的相位随机 null。
- **语义越界**：把检出物命名为 `myosin-1a` / `cadherin` 属于语义幻觉，违反 Zero Hallucination。
- **修复**：整体移出 Phase 2。前置条件是 `null_bin1` 加上膜移植 null 上为 0 检出。壳层在 `bin2` 计算并按 tile 上采。类别只叫 `FineBridge`。

**M4｜§6 `VectorField3F32` 与中间槽击穿 1.5 GB 预算**
- **反例**：在 189M vox 下，`3×N` 的 f32 是 2.27 GB。`fil.line_scan` 的三个输出合计 3.8 GB。两条串行 `vol.expr` 的中间槽和输出同时驻留是 1.52 GB。`AnchorRegion.confidence` 再加 758 MB。
- **修复**：
  1. 轴向场改存 136 方向码本的 `u8` 索引（189 MB）。
  2. 规划期做 `vol.expr` 链的 AST 内联（融合后节点上限 512）。
  3. 输入引用计数为 1 且类型相同时原地写。
  4. 增加 `out_dtype: f32|f16|u8`。
  5. 超预算时返回 `E_BUDGET{peak_bytes, largest_slots, hint}`。
  6. `confidence` 存 3 nm 粗网格。

**M5｜§6.1 只有 `VerifyField` 不可伪造是不够的**
- **反例**：Agent 用 `vol.expr → vol.as(score)` 画一条线，把它当 `score` / `ridge` 喂给 `fil.trace`，再传一个空的 `excl`，就能得到带 `PointProv::Detected` 的伪丝。另外，`VerifyField` 的构造器 `fil.evidence` / `fil.detect` 不在 §6.2 的注册表里。
- **修复**：`TrackSet` 和 `FilamentGraph` 携带 `evidence_lineage: Canonical | UserDerived` 污点并沿 DAG 传播。`UserDerived` 默认禁入 `tmv sta` / `tmv dock`，GUI 明示。

**M6｜§4.4 链约束不是匹配问题；歧义阈值低于估计噪声**
- **反例**：“桥占比 ≤30%、两桥间夹 ≥24 nm”是链级全局约束，超过 16 边的贪心增广既无法保证满足，也没有定义违规时删哪条。32 样本 MAD 的相对误差约 17%，`Z=6` 时抖动约 ±1，而歧义阈值是 `0.5`。`E_bend` 没有单位定义。
- **修复**：匹配后做确定性修剪（在违规链中删权重最低的桥，迭代到满足）。歧义判据改为 `ΔW < max(0.5, 0.2·Z_gap)`。

**M7｜§8 阶段依赖倒置，验收存在空测**
- **依赖倒置**：Phase 2 的 `fil.reach` 需要 `seed: TrackSelection`，而它只能由 Phase 3 的 `track.filter` 产生。应在 Phase 2 先交付固定字段的 `fil.select`。
- **空测**：“`null42/null34` 0 误桥”恒成立，因为没有轨迹就没有端点。移植 null 要证明 ≤1%，需要 ≥1000 个缺口。
- **缺召回基准**：缺少敲除基准，即把真实连续丝抹掉 10–40 nm 后测召回，并按 `d` 分层。
- **估算**：Pillar 0 加 Pillar 1 写 1,800 LoC 不现实。

### MINOR

- **m1｜§6.3 单位 `A`**：与输入绑定标识符冲突（`A * 2 A`），改成 `ang`。`arg_list` 与 `FN` 未定义。
- **m2｜§4.1 `BridgeProof.ends`**：无法表达端-侧 junction，需要弧长参数。`JunctionCandidate` 不该放在 `BridgeProof.kind` 里。
- **m3｜§6.3 “逐位一致”**：只对 CPU 表达式成立。上游 Burn 在 Metal 与 CUDA 间本来就有差异，重放保证必须限定在 `(backend, version)` 内并写入 meta。
- **m4｜§4.4 防接龙表述**：§1 写“禁连续两桥”，§4.4 写“夹 ≥24 nm”，两者不一致。
- **m5｜§3.1 保底主干语义**：`Bin4Inherited` 实际是束包络，不是单丝。需要 `TrackKind::BundleEnvelope`，禁止它参与桥接、STA 和长度统计。
- **m6｜§3.1 去重规则**：按弧长覆盖率判定（`R = 1.5·vox_L0`、`|dot| >= 0.9`），仅保留未覆盖 ≥24 nm 的区间，子丝记录 `parent_trunk_id`。

## 3. 过度设计与裁剪审计

| 组件 | 判断 | 处置 |
|---|---|---|
| Pillar 0 三级金字塔 | 未经消融就占据主干位置 | Phase 1 只在 `Native` 轨迹上做 Pillar 1。`bin4` 先验单独立项，先用包络移植 null 证明有增益 |
| L2 `bin1` 残差 | 见 M3 | 延后到 Phase 4 |
| 四套管腔引擎（GWN + enclosure + section_lumen + shell） | 三方拼盘 | MVP 只保留 `geom.shell`、`geom.region`，以及按 B5 修正后的一套零点击引擎。`geom.section_lumen` 延后 |
| `Unit{nm,rad,sd,vox}` 的 i8 指数向量 | MVP 不需要 nm² | 用平铺枚举 `{Len, Angle, Sd, None, Bool}`，乘除只允许“有量纲 × 无量纲”和同量纲相除。删掉 `vox` 字面量 |
| 无 FMA 的树内 `exp/log/tanh` | 收益小于成本 | 首版只开放 `abs/min/max/clamp/select/safe_div/sqrt` |
| `track.expr` 派生列 | 非必需 | `track.filter` 已够用，延后 |
| 一期/二期 decoy 加 `Z_gap >= 2.6` 加“严格大于 32 条”三重门 | 冗余且互相干扰 | 用 B1 的单一池化 p 值，加上均匀性检验 |
| `fil.junctions` 的 `ConfirmedJunction` | 没有确认判据 | 只保留 `JunctionCandidate` |

## 4. Day-1 实现阻塞盲区

**接口未定义**
- `End`、`CubicHermite3`、`RejectReason`、`FilamentClass` 预设表、`R_min`。
- `s_nn` 在没有邻丝时的取值。
- `Env_L0` 的构造方式（宽度、阈值）。
- `fil.pyramid_detect` 的 `mode`。
- `TrackSetId` 的生成规则（建议用内容哈希）。

**工具链与平台暗坑**
- `Vec<bool>` 和 `Vec<RegionState>` 每体素 1 字节，189M vox 就是 189 MB，建议位压缩。
- 3D FFT 需要选定 crate（如 `rustfft` 分轴）并把 padding 后的内存计入 `check_budget`。
- Rayon 下 `nan_policy=error` 的“首个坐标”要用最小索引归约才确定。
- `64³` Hann 块白化的支撑远大于 `h`，“检验独立于端点数据”需要实证，不能只声明。

**基准盲区**
- 缺 `d` 分层的敲除召回。
- 缺包络移植 null 和 `bin1` null。
- 缺密集束内空 lane 假桥的合成集（针对 B2）。
- `Nav34` 的 `U1 = 0` 需要逐管标注符号翻转。
- 性能验收没写硬件、核数、是否发生 spill。
- `DS-10002` 只用单个 run，没有方差，`+0.6` F1 不可判定。

## 5. 最值得保留的核心设计（Top 3）

1. **不可变 `Detected` + `FilGraph` 边表 + 只读 `TrackSelection`**，下游默认只消费 `PointProv::Detected`。这是科学可审计性的根基，一个字都不要动。
2. **冻结唯一 Hermite 曲线 + 端部保护带 + 同取向平移 decoy 的思路**。修正 B1、B2 的统计实现后，它是唯一真正开箱免标定又能抵消缺失楔各向异性的方案。
3. **三态 `AnchorRegion × Relation × BoundedReach` 与 fail-closed 的 `Unknown`**。零样品假设、非破坏式筛选，再加上 `expr.check` 的零数据 dry-run 诊断，是面向 Agent 的正确产品形态。