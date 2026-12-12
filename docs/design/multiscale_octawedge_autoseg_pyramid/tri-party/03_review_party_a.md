# Stage 3 盲态对抗性评审 — Party A（Host Agent）

> **隔离声明**：本评审严格基于 `00_context_pack.md` 与 `02_merged_design_v1.md` 独立撰写，未读取 Party B（Claude）或 Party C（Codex）的 Stage 3 评审意见。

---

## 1. 总体结论

**`REVISE_BEFORE_IMPLEMENT`**

`02_merged_design_v1.md` 的大方向（`ScaleStack` 统一抽象、`FullPair` 防 `Check` 泄漏、10 Å 融合网格 `W` 与 `G1–G7` 配准门）非常扎实，但存在 **2 个会直接打坏算法物理逻辑与落盘正确性的 BLOCKER**（① 膜融合左折叠错误地把同在 10 Å 网格的 `bin2` OctaWedge 当作“粗层”压进仅脊线提议，反而在低信噪比 `bin1 rawHF` 上砍掉 `bin2` 的高置信膜壁；② `wedge.rs` 递归导出未显式传递相对倍率 `bin_rel` 且缺少 `fill_one` 消费前发射顺序契约），外加 5 个必须先收紧的 `MAJOR` 内存/耗时/阈值暗坑。修完后即可直接高质量落地。

---

## 2. 分级缺陷清单（BLOCKER / MAJOR / MINOR）

### [B1] 膜融合步 2 错误地把高信噪比 `bin2` OctaWedge 当成“粗层”做脊线受限左折叠（目标章节：§3.3）
- **具体失效场景 / 反例推演**：
  1. §3.3 将膜融合写成两步同构左折叠：`F42 = fuse_ridge_cleft_safe(fine=L2, coarse=L4)`，然后 `F = fuse_ridge_cleft_safe(fine=L1, coarse=F42)`。
  2. 设目标为 `Nav42 bin1 rawHF`（3.813 Å/px，高噪声），外部伴生体为 `Nav42 bin2 wiener`（7.626 Å/px，高信噪比，已实测检出 2.21M 完整微绒毛膜）与 `bin4 wiener`。
  3. 注意：`TmvSegNet-M` 对 `bin2 (7.63 Å)` 与 `bin1 (3.81 Å)` **全部重采样到完全相同的 `10.0 Å/px` 网格 `W`**！`bin2` 在 `W` 网格上**根本不是粗于 10 Å 的低分辨率层**，反而是**信噪比更高、感受野（49 nm vs 24 nm）更大、失楔闭合更好的同尺度主观测**！
  4. 按 v1 规范第 2 步，`F42` 会被迫降级为 `coarse` 输入：凡是 `bin1` 上因为噪声偏弱（例如微绒毛倾斜侧壁 `L1 = -0.9`）的地方，哪怕 `L2 (bin2) = +2.5`，也会被 `l_f >= -0.75` 门槛和“只保留近 Z 轴 `|n_z|>=cos 35°`”规则**直接丢弃**！结果真三体积 Arm 5 的膜完整性反而可能**劣于**单图 `bin2`（Arm 3）！
- **精确修复方案**：
  - 区分**真正的跨尺度粗先验**（`L4` @ 15.25 Å > `W` 网格 10 Å）与**同网格高分辨率对等观测**（`L2` @ 7.63 Å 与 `L1` @ 3.81 Å，两者采样均细于 `W` 10 Å）：
    1. 在 `W`（10 Å）上，先构造**高分辨率对等底座 `F_hi`**：
       - 若 `L2`（外部 `bin2` OctaWedge）与 `L1`（目标 `bin1`）均通过独立可信度门，则两者在 `W` 上执行**间隙保护的加性并集**：
         - `L1 > 0` 的体素直接归为 `bin1Verified`（保留 `bin1` 新分辨的细膜）；
         - `L2 > 0` 且 `!is_cleft_sandwiched(L1, v)`（`bin1` 未清晰判为双壁间隙）的体素直接保留为 `bin2Verified`（100% 继承 `bin2` OctaWedge 的完整侧壁，绝不被噪 `bin1` 误杀！）；
         - `F_hi = max(L1, L2)`（仅在 `L1` 判为间隙处锁定为 `L1`）。
    2. 再用**唯一的真粗层 `L4`（15.25 Å）** 对 `F_hi` 执行**一次** `fuse_ridge_cleft_safe(fine = F_hi, coarse = L4, trust = align_trust_4)`，只负责把 98 nm 感受野闭合出的缺失楔 Z-cap 与断裂弱壁嫁接进来！
  - 好处：逻辑更干净（1 次脊面折叠代替 2 次）、零误差衰减、在 `rawHF` 与 `wiener` 上均严格不劣于 `bin2` 基线！

### [B2] `wedge.rs::train_pyramid_coarse` 递归层倍率 `bin_rel` 与 `pa/pb` 所有权发射时机未定义（目标章节：§3.1）
- **具体失效场景 / 反例推演**：
  1. 现有 `train_pyramid_coarse` 参数只有 `depth_remaining: usize`（初值 3），对 `bin2` 目标体递归 1 层即停止，对 `bin1` 目标体递归 2 层；且子层返回 `[pa, pb]` 后在 `wedge.rs:6464` 立刻被 `fill_one(ba, pa)` **按值消费并 `drop`**，最终只向上返回父层的 `[ca_out, cb_out]`。
  2. 如果实现者误用 `depth_remaining` 算 `bin_rel`，`bin2` 任务的唯一粗层会被标成 `bin4` 或 `bin8`；如果在父层返回后才 emit，子层 `bin4` 早已在 `fill_one` 里被 `drop`！
- **精确修复方案**：
  - 给 `train_pyramid_coarse` 与 `CoarseHierarchy::apply_physical_collect` 显式增加参数 **`bin_rel_from_target: u8`**（首次调用传 `2`，向更粗子层递归时传 `bin_rel_from_target * 2`）。
  - 明确发射点：每层刚计算完本层的 `(ca_out, cb_out)` 与 `eff_known = measure_pyramid_fcut(...)` 后、返回给父层之前，**就地**执行 `if eff_known > 0.0 { sink.emit(PyramidLevelExport { bin_rel: bin_rel_from_target, ... })?; }`。这样自底向上依次精确发射 `bin_rel = 4`、再发射 `bin_rel = 2`，不额外持有任何 `Buf` 内存！

### [M1] `LogitVol` `i8` 量化破坏 `fuse_coarse_pyramid_ridge` 二阶导数与法向精度（目标章节：§3.3 / R2）
- **具体失效场景**：
  - `i8` 量化步长 `0.0625` 在 `l_c ∈ [0, 3]` 的平缓过渡带产生离散阶梯，直接进入 `sheet_normal_from_hessian`（有限差分二阶导）会产生方向抖动与假局部极大脊点。
  - 同时，在 `Nav42` ROI（`390×390×195`）上 `f32` 也仅 `118 MB`，同时存活 2 个网格仅 `236 MB`，完全没必要牺牲精度去换 88 MB！
- **精确修复方案**：
  - `W` 网格体素数 `<= 120M`（涵盖全部 `bin1` ROI 与常规断层）直接使用 `Vec<f32>`；仅当 `W > 120M`（如整幅未裁 `bin2` `1171²×244 = 335M`）时采用 `i16` 定点量化（步长 `1/1024 ≈ 0.001`，每场 670 MB，二阶导数零台阶误差），在平滑与 Hessian 计算前即时解量化！

### [M2] `L2 unguided` 全域 `bin1` 扫描违背 `1.5×` CPU 耗时预算且埋下高维多重检验假阳性雷（目标章节：§3.4 / R4）
- **具体失效场景**：
  - `1024×1024×512 = 537M` 体素，即使按瓦片做 3D DoG + 136 向扫描，CPU 耗时动辄 180–300 s（仅 L2 就超过整个 `bin1` 基线 192 s），而且 537M 个测试位点使 Bonferroni 门槛被迫抬到极高或产生零星噪点 FP。
- **精确修复方案**：
  - 用 **两级稀疏候选触发** 取代盲目全域 `bin1` 扫描：
    1. 在已算好的 `L1 (bin2)` 白化证据场 `ev_l1` 上（仅 67M 体素、已现成在内存！），收集所有**未被 `L1` 认领但局部方向得分处于亚阈值带**（`score ∈ [0.65 * z_seed, z_seed)` 或 `verify_filt > 2.2σ` 的连续脊簇）的稀疏锚点，聚簇成不超过 `N_max = 12` 个小型 `bin1` 候选子盒（单盒 `<= 16M` 体素，总预算严格封顶 `<= 64M` 体素），再对这些候选盒运行 `build_bin1_fine_evidence_roi` + 局部追踪！
    2. 既能真正抓回 `bin2` 因分辨率不足而略微低于阈值漏掉的独立细丝（`discovery = "unguided"`），又把 L2 总 CPU 时间稳稳锁在 `< 25 s` 内且控制多重检验族大小！

### [M3] `CoarseOnly` Z-cap 面积门槛 `>= 2000 nm²` 会误杀中小囊泡顶/底盖（目标章节：§3.3 / R5）
- **具体失效场景**：
  - 直径 25–30 nm 的真实突触/分泌囊泡总表面积仅 `1960–2820 nm²`，被 ±60° 缺失楔切掉上下 35° 极冠后，可见赤道带面积仅 `1100–1600 nm²`；`2000 nm²` 门槛会一刀切掉所有中小囊泡的 `bin4` 封口！
- **精确修复方案**：
  - 将相连的 `FineVerified/MidVerified` 组件面积下限降至 **`600 nm²`**，同时增加拓扑约束：**该 `CoarseOnly` 极冠补丁的外边界必须至少有 30% 周长与已验证膜直接接触**（既放行 20+ nm 囊泡和微绒毛顶端封口，又彻底拦截漂浮孤立噪点）。

### [M4] `G4` 3D 梯度向量相关在“原始 `bin1` WBP ↔ `bin4` OctaWedge”上会被缺失楔 Z 轴伪影误拒（目标章节：§3.2 / R3）
- **具体失效场景**：
  - 原始 `bin1` WBP 的 Z 方向充满斜向星芒伪影，而 `bin4` OctaWedge 已经补齐了缺失楔；两者在 Z 方向梯度 $g_z$ 差异显著，强行算 3D 全向梯度向量相关会把真实配准拉低甚至误拒 Arm 1 / 低 SNR 原始数据！
- **精确修复方案**：
  - `G4` 梯度相关仅计算 **XY 平面梯度 $(g_x, g_y)$**（两者在 $k_z \approx 0$ 实测扇区内物理一致！），并将 `G3` 全局门槛回调至 `|r_global| >= 0.15`（配合 `PSR >= 8.0` 与 `G4` 块一致率 `>= 65%`），对极噪原始 WBP 零误拒，对 Transplanted-Prior 依然 100% 拦截。

### [M5] `segment_file()` 流式抽象边界不清晰 + `membrane_prov.tif` 未声明压缩（目标章节：§3.3 & §5 / R1）
- **具体失效场景**：
  - 直接大改 `segment_file()` 的所有上游格式（TIFF、大端 MRC、轴置换 MRC）极易引入回归；同时 `1024×1024×512` 无压缩 `u8` `membrane_prov.tif` 高达 **512 MB**（比 `.labels.tif` 压缩后大 100 倍！）。
- **精确修复方案**：
  - 引入轻量的 `VolumeSource` trait/enum：标准 little-endian XYZ mode-2 MRC 且体素数 `> 128M` 时走 `MmapMrcF32` 零拷贝 slab 读取；其余（TIFF / 小体 / 非标准轴序）沿用现有内存路径，零侵入现有生态。
  - `<labels>.membrane_prov.tif` **强制使用 Deflate/LZW 压缩**（稀疏膜体仅 2–5 MB），且仅在启用多体积融合时写出（单文件模式保持输出文件列表零变化）。

### [m1] `G7` 三角一致性无需重跑 `4↔1` 全图搜索（目标章节：§3.2）
- 已有 `4↔2` 与 `2↔1` 后，直接把复合偏移 $T_{41} = T_{42} \circ T_{21}$ 代入 `4↔1` 的固定验证块核验（`< 0.2 s`），不必再跑一次独立的 `4↔1` 盲搜。

---

## 3. 过度设计与裁剪审计

1. **裁剪/简化 L2 全域盲扫 → 改用 L1 亚阈值稀疏候选触发（见 M2）**：避免写一套昂贵又高 FP 风险的全图 537M 体素 `bin1` 扫描器，MVP 速度提升 10×。
2. **明确 `L1 (bin2)` 已配准单丝在 `bin1` 上 `targetVerifiedZ` 偏低时的语义（关闭 R6 歧义）**：既然 `bin2` 已通过 `G1–G7` 严格证实为**同一物理断层**，其独立发现的高置信 F-actin（`vz >= 6.4`）本身就是物理真实结构——绝不应因为 `bin1` 局部噪点被删掉！保持 `TrackKind::SingleFilament` + `verifiedOnBin = 2` + 实测 `targetVerifiedZ` 字段即可；下游 `tmv sta` / `tmv dock` 若只要 `bin1` 高频锚定丝，直接按 `verifiedOnBin == 1 || targetVerifiedZ >= 4.0` 过滤，诚实且零损失！
3. **暂缓 `MCP L3` 的独立 `seg.fuse_membrane_logits` 细粒度节点**：保留 `seg.autoseg_pyramid` 与 `vol.register_scale_companion` 两个高价值稳定节点即可，避免暴露内部 `LogitVol` 表示格式锁死后续演进。

---

## 4. Day-1 实现阻塞盲区

1. **`TmvSegNet-M` 现有 API 不支持 `disable_internal_coarse` 且把 `segment_with_cancel` 与原生尺寸上采样耦合在一起**：必须先从 `membrane/mod.rs` 抽出一套只返回 `W`（10 Å 或原生 9–16.5 Å）原始 logits 的内部函数 `infer_logits_on_grid(...)`，否则上层无法在 `W` 上做多体积融合。
2. **`examples/wedge_d1.rs`（Colab L4 实跑脚本所用的入口）与 `pipeline.rs::wedge` 都要接入 `PyramidSink`**：别只改 `pipeline.rs` 忘了 `wedge_d1.rs`，否则 L4 批量去楔仍不产伴生金字塔！
3. **多连通子 ROI 的跨盒重复轨迹去重**：将 `L0 ∪ L1` 轨迹拆分为多个 `L2` 子盒后，相邻微绒毛的 `+20 nm` padding 可能重叠，必须把所有子盒产出的 `FineResidual` 在目标世界坐标（nm）下按现有 `sep_r_nm = 5.0` 做一次全局去重（只保留 `verified_z` 更高者），防止盒边界双计。

---

## 5. 最值得保留的核心设计（Top 3）

1. **`ScaleStack { External | Synth }` + `FullPair<'a>` 编译期防 `Check` 泄漏**：彻底消除双轨代码与留出视角泄漏这两类最隐蔽的系统级 Bug。
2. **固定 FOV 禁搜 + 未知子 ROI Valid Linear ZNCC + `G1–G6` 分块投票 + `trunk_replicated()` 双保险**：把 Transplanted-Prior 造假风险在配准层和特征层双双封死。
3. **10 Å 统一工作网格 `W` 全局融合 + `CoarseOnly` 严格不进细丝排除掩膜**：同时拿下 `bin1` OOM 治理、12–15 nm 间隙守恒与微绒毛外圈 F-actin 防吞噬三大关键指标。
