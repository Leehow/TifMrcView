# Stage 3 评审：`02_merged_design_v1.md`

> 依据仅为两份文档，未读源码；依赖源码事实的条目标注「需核码」。

## 1. 总体结论：**REVISE_BEFORE_IMPLEMENT**

1. 骨架正确：`ScaleStack{External|Synth}`、几何假设跨层、等 FOV 禁搜、10 Å `W` 网格都应保留，不需要 REDESIGN。
2. 两处核心逻辑自相矛盾：膜第二步折叠把 Z 闭合最差的 `bin1` 设为存在性裁判；"`--pyramid-gate off` 仍 0 轨"在 L1 上不成立。
3. 槽位语义、几何模式判定、单路径与基线可复现性各有空洞，文档还缺 Context Pack §5.5/§5.6 要求的 `AutoSegOpts`、≥6 失效陷阱和 Phase 计划。

## 2. 分级缺陷清单

### BLOCKER

**B1｜§3.3 步 2｜`bin1→10 Å` 当裁判，违背用户的"加法"意图。**
- 反例：L2 与 L1 都在 10 Å `W` 上推理（Nyquist 20 Å），`bin1` 在此带宽内没有任何分辨率优势，Z 闭合反而最差（24 nm 对 49 nm）。
- 一段被 `bin2` 高置信确认的侧壁（非 Z-cap），若 `l_f(bin1) < -0.75`，情形 1 不满足，情形 2 因 `|n_z|` 不满足，直接丢弃。Arm 5 的膜量可能低于 Arm 3。
- "沿粗法向 ±1 粗体素"在两层同为 `W` 时无定义。
- `fuse_ridge_cleft_safe` 只吃 logit；`F42` 作为 coarse 进入步 2 后，prov=2 如何存活没有定义。
- 修复：
  - 网络折叠只做一步 `F = fuse(fine=L_mid, coarse=L4)`；`L_mid` 取 `bin2` External，缺失时才用 `bin1→W`。
  - `bin1` 只做原生 3.8 Å 窄带收边、原生分辨率 cleft veto 和 `FineAdded`。它不能因"无信号"删除 prov=2，只有实测到间隙才可否决。
  - 签名改为 `fuse(fine, coarse, prov_in) -> (LogitVol, ProvVol)`，附完整 prov 状态转移表。

**B2｜§3.4 三重防线｜"gate off 仍 0 轨"不成立。**
- (a) `trunk_replicated()` 只管 L0。`gate off` 加移植 `bin2` 时，约 85 条 L1 `Native` 丝原样落到噪声 `bin1` 上。
- (b) 4 条 decoy 估方差后 `z≥2.0`，按 t(3) 估单条假通过率约 7–10%。22 条 trunk 期望残留约 2 条，再经 Ledger 以 `UnresolvedBundle` 写进 `tracks.json`。
- (c) 同一倾转序列各 bin 噪声同源。"低通到 bin4 带宽的 target"几乎等于 `Synth` L0，所以这个检验只能测移植，不是独立证据；真 `bin4` 独有的 Z 闭合增益还会被它筛掉。
- 修复：
  - 定位改为层级移植检测器：≥16 decoy 秩检验，再做层级聚合（复现比例低于校准阈值，整层降为 `Synth`）。L0 和 L1 都要过。
  - `--pyramid-gate off` 改名 `report-only`，仅限 debug。产物强制 `gateBypassed=true`，`tmv dock`/`tmv sta` 拒收。
  - 删除"0 轨"承诺。Arm 6b 以 strict 为验收，`report-only` 只报告检出功效。

**B3｜§2.1/§3.1/§3.3｜槽位是相对倍率，算法却按绝对 Å 写。**
- 反例 1：target 为 `bin2` 时，`mid_x2` 是 bin4；但文中写"目标为 bin2 时 `F=F42`"，把 ×2 槽当成了 L4。
- 反例 2：`bin2` 上跑 3 层 OctaWedge 会产出 bin8（30.5 Å），落入 `coarse_x4` 后超出 `use_native_tmv` 的 `[9,16.5]`。
- 反例 3：`train_pyramid_coarse` 是递归的，`bin_rel` 相对最终 target 需要显式传递（需核码）；文件名 `bin4_wiener.mrc` 却用了绝对 bin。
- 修复：
  - 槽位按物理间距定义，对齐 `ScaleRoute`：`Coarse∈(11.5,16.5] Å`，`Mid∈(6.0,11.5] Å`。`rel_factor` 为派生量，超出范围的层不入栈。
  - 递归加 `rel: u8` 参数。文件名用 `x{rel}_{flavor}.mrc`，绝对 bin 只写入 manifest。

**B4｜§2.1 公理 1｜"零双轨"会让 Arm 1–4 基线漂移。**
- 全 `Synth` 也改走 `W`+量化、新折叠、取消膨胀、新增"方向 PSD 白化"（未定义）。`Nav42 bin2` 的 `2,210,765` 体素和 90 轨将无法复现，消融被混淆。
- 修复：
  - Phase 0 先落 golden：全 `Synth` 对现版本膜 IoU ≥0.995，轨迹数与 `ScaleOrigin` 分布完全一致。
  - 行为变更（去膨胀、白化）逐个加开关，只在 `External` 时默认开启，各自单独消融。

**B5｜§3.2｜几何判定有空洞，功能会静默不触发。**
- G4 要求 ≥2 个 Z 分带、每带约 64 nm 且留保护带。`384×384×80@15.25 Å` 厚 122 nm，薄 lamella 必拒。
- "等 FOV（≤1.5 s_c）"与"严格小于（<0.92）"之间是无人区。例如 XY 相等而 target 的 Z 比伴生厚，两种模式都不命中，行为未定义。
- G2 的 95% 与文中"越界返回 `None`"的部分覆盖语义互相矛盾。
- 修复：
  - 改为假设枚举加验证：`{Header, tomo.json z_offset/thickness, 角对齐, 中心对齐}` 逐个过门，唯一通过者胜出。D6 应改成"元数据只作假设、不作结论"。
  - 都不过且满足包含关系才搜索，其余返回 `Synth{GeometryUnresolved}`。
  - Z 分带改为重叠厚度二等分（块最小 32 nm）。G2 改为重叠 ≥60% 并记录 `coverageFrac`。

### MAJOR

**M1｜§3.1｜`FullPair` 不是编译期保证。**
- `train_pyramid_coarse` 对两条路径都会执行 `FullPair::new`，防泄漏实际靠调用方传 `NullSink` 这一约定。"module-private"在 6700 行的 `wedge.rs` 里形同虚设。
- 修复：半图带幻象类型 `Halves<Full|HeldOut>`，`emit` 只对 `Full` 实现。构造器放进子模块 `wedge/pyramid_export.rs`。
- 加一条集成测试：Check 路径导出体必须等于全数据重放结果。

**M2｜§3.2 固定模式｜禁止亚体素修正会留下系统偏差。**
- 若外部重建用 Fourier-crop 分箱（体素中心对齐），角点偏移为 `(k-1)/(2k)` 粗体素。k=4 时是 0.375，约 5.7 Å。
- `±0.5` 容差会把它当成 0 接受。搜索模式里 0.375 又卡在 `1/k` 吸附阈 0.12 的边缘，带噪时会吸到 0.25。
- 修复：固定模式允许采用 G4 中位残差做 `|δ|<0.5` 的有界修正，不构成搜索攻击面。吸附集合扩为 `{n/k} ∪ {n/k+(k-1)/(2k)}`，阈值 0.06。

**M3｜§3.2 搜索与 G3｜三处问题。**
- 抽稀到约 46 Å/vox 后仍用 `σ1=max(1.2 s_c, 2.5 nm)`，通带几乎全在抽稀 Nyquist 之外。σ 必须按抽稀后的间距取。
- "差 ≥0.08 且比 ≥1.5"会误拒 `0.90/0.62` 和 `0.25/0.17`。改用 Fisher-z 显著差。
- PSR 的 decoy 取平移相关，测到的是自相关结构而非零分布。周期微绒毛会抬高 MAD，误拒真配准（R3）；噪声下 MAD 被 0.015 兜底，PSR 退化成 `r≥0.12`，与 `r≥0.20` 重复。改用相位随机化 target 代理体作零分布。

**M4｜§3.2 坐标｜`u_s∉[0,N_s-1]→None` 定义域错误。**
- 完美对齐时 `i=0,k=4` 得 `u=-0.375`，六个面各有半个粗体素的壳层永远没有粗证据。
- 修复：合法域为 `[-0.5, N_s-0.5]`，边缘 clamp；只有超出这个域才返回 `None`。

**M5｜§3.3 情形 2｜`CoarseOnly` 既会漏放也会误杀（R5）。**
- 漏放：lamella 上下表面的污染层或镀层是水平的，在 `bin4` 上衬度最强。它只要接触任一已验证膜就满足三个条件，测地延伸又没有距离上限，整片表面会被标成膜。
- 误杀：直径小于约 28 nm 的囊泡，已验证侧带面积低于 2000 nm²，顶底盖全部丢失。
- 修复：
  - 改相对判据：盖面积 ≤ 0.35 × 相连已验证面积，且盖边界 ≥60% 被已验证脊包围（补闭合而非外延）。
  - 距已验证边缘的测地距离 ≤40 nm。
  - 面积统一定义为 NMS 脊体素数 × 1 nm²。

**M6｜§3.3 `LogitVol`（R2）｜问题在饱和，不在量化台阶。**
- 量化噪声 σ≈0.018，可以忽略。但 ±8 截断会让高置信膜脊变成 1–2 体素宽的平顶，严格 NMS 要么找不到脊，要么出双脊。
- 修复：直接用 `i16`（步长 1/256，ROI 60 MB，全 `bin2` 670 MB），预算毫无压力。

**M7｜§3.1 Sink｜Self-Wiener 无法流式。**
- 它是全局 FFT。全 `bin1` 运行时 ×2 层为 2.81 GiB，加复数缓冲约 8 GiB 以上，叠在训练驻留内存之上。
- Check 路径的 `f_cut_out` 来自去视角数据，不描述导出体。
- 修复：emit 只把 even/odd 落到暂存区，训练释放后再做 Wiener。manifest 分别写 `fCutTrain` 和 `fscExport`。

**M8｜§3.1 指纹与目录｜两处问题。**
- "64 张 z-slice <25 ms"不成立：`3072²×4 B×64≈2.4 GB`。改为 64 个 64 KiB 定长块加 `len`，并把 `run_id` 写入 MRC label。
- 不可变的 `<run_id>/` 没有回收，每次重跑泄漏 14%。manifest 提交后应删除不再被引用的 run 目录，启动时清扫 `.tmp_*`，信号退出也要清理。

**M9｜§3.4 L2 unguided（R4）｜校正单位错，收益也存疑。**
- 按"瓦片数"做 Bonferroni，只有约 9 倍；真实检验数是种子数 × 方向数。
- `bin1` 的 FSC 是 31.3 Å，`bin2` 是 32.6 Å，新增有效信息极少。原始 `bin1` 基线只有 4 轨。
- 修复：延后到 Phase 3。阈值用相位随机化 target 的最大统计量经验标定。

**M10｜§4/§6｜缺"三尺度同源噪声"空模型。**
- 硬性要求是三尺度纯噪声 0 FP。同源噪声逐级分箱后门禁会合法通过，0 FP 只能靠各层检测器。
- 修复：补 Arm 6c-coherent 和 6c-independent。

**M11｜R6 裁决。**
- 保留 `SingleFilament`、`verifiedOnBin=2`，不降级。同一份数据在更差的单体素 SNR 上"复验失败"不构成反证。
- `targetVerifiedZ` 只作信息字段，`dock`/`sta` 放行并附 `positionSigmaNm`。
- 居中修正改为沿丝的平滑偏移曲线，不逐点吸附噪声极大值。

**M12｜R1 与 slab｜三处问题。**
- `memmap2` 在 SMB 或 Drive-FUSE 上、或文件被重跑覆盖时会 SIGBUS，拖垮 Tauri 进程。文件映射页还会污染 `peakRssMib`。
- 修复：统一 `trait SlabSource { read_z(z0,z1,&mut [f32]) }`。默认 `pread`；`mmap` 只用于本地 LE mode-2 XYZ 的 CLI；其余回退 `bigbuf::Buf`。
- median/MAD 用确定性跨步抽样（约 4M 样本）。
- "单 slab <120 MB"算错：`72×1024²×4 B≈302 MB` 每场，全 `bin1` 约 2.7 GB 每场，必须加 XY 瓦片。rayon 并发瓦片数要限流。

### MINOR

- **m1**：标题写 `G1–G6`，表里有 G7。G7 的 1 个 bin4 体素（4 个 bin1 体素）比 G4 松，形同虚设。
- **m2**：阈值 `-0.40` 不在量化格点上。
- **m3**："335M 体素 26-CC <0.3 s"不实，秒级。还需 `u32` 标签 1.3 GB，要计入预算。
- **m4**：四个重叠 flag 合并为 `--pyramid-volumes p[@x,y,z][:pixelA]`。伴生体目前没有 `--pixel` 通道，G1 的 `spacing_calibrated` 会卡死外部文件。
- **m5**：`is_cleft_sandwiched` 只查 6 个轴向，45° 的 15 nm 间隙壁距 10.6 nm，超过 9 nm 会漏检。
- **m6**：External 细丝层没写要裁到 target 盒加 pad，否则会整载 2.81 GiB 的全 `bin2`。

## 3. 过度设计裁剪

| 组件 | 处置 | 理由 |
|---|---|---|
| `BlockTrustMap` | 砍 | 同序列刚性体不存在局部错位；局部块失败是低纹理。它还造成"内外粗层双缺"的局部退化。整层接受或拒绝即可 |
| G4 梯度向量相关、G7 三角 | 延后 | 与 DoG-ZNCC 冗余；多一次配准。校准数据证明需要再加 |
| G5 自动翻极性 | MVP 改为拒绝并提示 | 假设检验数翻倍，自家管线不会反相 |
| `3_clean` stem 扫描 | 砍 | 文件名 token 启发式脆弱，manifest、`tomo.json`、显式指定已够 |
| 双 manifest | 合并 | 单个 `…_wedge.pyramid.json` 内放 `targets[]` |
| `EmitPyramid::Both`、L3 两节点、Resin 同构折叠、方向 PSD 白化 | 延后 | 没有验收臂覆盖 |
| L2 unguided、膜 `FineAdded` | Phase 3，带开关 | 规格不足（空模型、延伸上限未定），FP 风险高于收益 |

保留 `tmv pyramid check`，它是阈值校准的唯一工具。

## 4. Day-1 阻塞盲区

1. **文档缺件**：`AutoSegOpts` 字段、manifest JSON schema、prov 状态表、Phase 计划与验收数值全部缺失。
2. **需核码**：
   - `apply_physical` 是否逐层同时持有 `ca_out` 和 `cb_out`。
   - `f_cut<=0` 的层是否仍被推理。
   - `small` 是否恒等于 `dims/2`（有无 pad 或 `sloped` 裁剪）。
   - 金字塔内粗层的训练步数是否与独立 `bin4` 运行相当。
3. **输出顺序**：膜要先于丝（排除掩膜），丝再回写标签，"直接流式写 `labels.tif`"做不到单遍。ROI 可常驻 `u16`（1 GiB）；全 `bin1` 需要未压缩 TIFF 加 `pwrite`。
4. **实测几何**：先用 `tmv pyramid check` 跑通 `Nav42` 三个文件的真实物理盒。若 `bin4` 是 `384×384×80`，其 Z 只有 122 nm，小于 ROI 的 195 nm，现行 G2 直接拒绝，Arm 5 跑不起来。
5. **OS 与文件系统**：macOS 的 `sync_all` 走 `F_FULLFSYNC`，GB 级文件要秒级。Drive-FUSE 和 exFAT 的目录 `rename` 不保证原子。
6. **基准盲区**：
   - 缺 Arm 5b（OctaWedge 自产伴生体对独立重建）。
   - Arm 6b 需拆成相位随机、固定模式平移 {1,2,8} 粗体素、异源 `Nav40 bin1` 三种。
   - 只有 4 个 lamella，阈值"独立集校准"无从谈起，要用留一法加合成平移。
   - Arm 5 需写明对 Arm 3 的非劣效判据。

## 5. 最值得保留的 Top 3

1. **`ScaleStack{External|Synth}` 加几何假设跨层**：`RegisteredLevel` 只能由 `resolve_and_register()` 构造，粗厚度不下传。前提是修掉 B3 和 B4。
2. **等 FOV 禁搜，门禁先于读取任何粗特征**：这是防 Transplanted-Prior 的正确结构，只需补上 B5 的假设枚举。
3. **10 Å `W` 网格承载全部膜融合，加 L6703 全数据重放时顺路收集**：前者从根上消除 `4×2.15 GiB`（换成 `i16`），后者零额外训练且 Check 安全。D2（`f_cut<=0` 不导出）和 D3（拒绝分块 CC）的裁决也都正确。