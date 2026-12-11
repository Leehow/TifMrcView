# Final Hardened Architecture Specification: Multi-Scale Automatic Particle Picking (`bin2` OctaWedge Proposal + Raw/3D-CTF Verification, De-blending & Targeted Supplement)

> **Tri-Party Design Provenance (`tri-party-design` 5-stage loop)**
> - **Party A (Coordinator)**: Gemini — [01_design_party_a.md](01_design_party_a.md), [03_review_party_a.md](03_review_party_a.md)
> - **Party B**: `claude-fable-5-2` — [01_design_claude.md](01_design_claude.md), [03_review_claude.md](03_review_claude.md)
> - **Party C**: `gpt-6.2-astra` — [01_design_codex.md](01_design_codex.md), [03_review_codex.md](03_review_codex.md)
> - **Shared Ground Truth**: [00_context_pack.md](00_context_pack.md) | **Merged Draft v1**: [02_merged_design_v1.md](02_merged_design_v1.md)
> - **Target Baseline Commit**: `claude/wedge-quality-1796439082` (`eb5e64c`) + surgical cherry-pick of `agy/denoised-picking` (`d65ad25`).

---

## 1. Executive Thesis & Radical Simplification

### 1.1 核心架构公理
1. **双域职责隔离与编译期 Raw 防火墙**：`bin2`（或 `bin4`）OctaWedge/IcoSym 仅担任**高召回几何提案层（`PickVolRef`）**，绝不向 Stage 2 高频裁决、`card.mrc` 或 STA 半图注入任何增强体像素；Stage 2 所有内核入口仅接受经宿主验签的 **`RawVolRef` / `RawSeriesRef`**。
2. **按频带选最粗合格 Raw 证据层（`bin1` 的价值是 Raw 域与实测频带，而非盲目读满 50 GB）**：`pick_evidence_level(d_hi)` 自动选择满足 `apix_raw <= d_hi / 2.5` 的**最粗 Raw 同胞**。对于 EMPIAR-10045（80S 核糖体，`d_hi = 14 Å → 5.6 Å`），`bin2_raw`（`4.34 Å/px`）已满足要求，无需徒读 `bin1`；对于 EMPIAR-10988（`bin2 = 6.74 Å > 5.6 Å`，`bin1 = 3.37 Å`）及 `6–14 nm` 小复合物（`Nav42/34` `bin1 = 3.81 Å`），自动路由到 `bin1_raw`。
3. **三层独立科学断言与无偏金标准载体**：严格区分 **`RawMorphologySupported`**（实测 raw 中存在三维紧致物体）、**`IdentityVerified`**（独立高频带通过高分辨相位替换诱饵校验）与 **`StaEvidence`**（具备完整未降噪 raw 证据、按空间保护组预锁 `half_of` 并经现有 `SeedRecord::flags` 透传至 `sta::refine::align_from_halves`，且 STA 入场仅由低频带 `d >= d_sel` 决策，严禁将高频模板拟合姿态或高频挑选偏置注入金标准 FSC）。

### 1.2 经三方评审彻底裁剪的复杂度（Anti-Frankenbuild）
为确保 P0/P1/P2 紧凑、可验证、可归因，明确**砍掉或延后**以下从首轮合并中渗入的过度设计：
- **砍掉**：逐倾角插值核 `g_j(k)` 重放与 20 nm 分档 `C_z`（改用解析倾角楔 `M(k)` + 显式 `ctf_3d` 校验与第一零点限带）；逐粒手性门 `Δ_mirror`（降为数据集级诊断）；`ΔBIC` 惩罚项；Gumbel 尾部外推、Null 顶部 10% 截断与 Null 回灌规则；两轮启发式旋转剪枝与 12° 全球兜底（改用单一冻结局部 SO(3) 锥表）；极性反转 FDR（降为诊断）；多 slab 断点续跑分片守护框架；`ChunkLru` 延迟自适应双读盘器。

---

## 2. Stage 3 Review Closure Matrix（全部 BLOCKER 与 MAJOR 闭环表）

| ID（来源） | 级别 | 缺陷摘要 | 处置 | 最终规范中的精确闭环位置 |
| :--- | :---: | :--- | :---: | :--- |
| **A-B1 / B-M4 / C-B4** | `BLOCKER` | Stage 2A `σ_mask(t)` 在低方差空冰除零放大、未定义白化域；金标填白噪声改变频谱；未核实 `ctf_3d` 标记 | **Accepted & Fixed** | §3.3：在白化带通场 `y_w` 上计算 `σ_mask` 并做单侧拥挤惩罚 `max(1.0, σ_mask/σ_slab)`；金标采用掩膜加权相关（掩膜内无效占比 `>10%` 标 `GoldContaminated`）；读取 `.tomo.json` 显式 `ctf_3d`（或 CLI `--ctf-flipped`），未翻相按离焦第一零点限带 |
| **A-B2 / B-B3 / B-B4 / C-B1 / B-M1 / C-M1** | `BLOCKER` | 三套零假设叠算 3× 算力；Null 远离提案 `≥1.5D` + 截顶 10% + 回灌破坏可交换性；全频随机相位诱饵拦不住紧致金标/膜结；`[60,14]Å` 验证带被低频主导 | **Accepted & Fixed** | §3.3：拆分 `s_lo(60–30Å)` 与独立高频增量 `s_hi(30–d_hi)`；**主特异性门统一为原位高分辨相位替换诱饵（RELION-style：`k > 1/d_rand` 相位随机化，保留低频包络与支撑，`K = 8` 确定性种子）**；NullSet 改为对半交叉专职估计 `P(k)` 与漂移监控（不截顶、不回灌、不宣称未证交换性的 FDP 上界） |
| **B-B1 / C-B3 / B-M6** | `BLOCKER` | `D=28 nm` 视场需 `120` 格击穿 `n_eff ≤ 96` 且 `96` 非 radix-2；`310³` 单 ROI 爆 `ChunkLru`；GPU OOM 不可靠捕获 | **Accepted & Fixed** | §3.1 & §4.1：引入 `pick_evidence_level(d_hi)` 选最粗合格 Raw 层；`n_eff = next_power_of_two(ceil((1.35D + 2r_s)/a_eff))`（严格 `64`/`128` 适配现行 `spa::fourier::ft3`）；事前统一字节预算，不做 OOM 重试 |
| **B-B2 / A-M2 / C-B5** | `BLOCKER` | `2048²×400` `bin2` 已达 6.71 GB、3D f64 积分图需 27 GB、4K×64 slab 占 4 GB，预算只管了读盘器 | **Accepted & Fixed** | §3.2 & §4.1：Stage 1 先按 `a_p = clamp(D/20, a_ow, 12 Å)` 流式 box-bin 入内存，且用逐 tile 可分离 f64 滑动盒滤波替代整卷积分图；Stage 1 完成后显式 `drop` 整卷再启 Stage 2；全局 `MemBudget` 动态反推 slab 深度 `S_z` 与批大小 |
| **B-B5 / C-B2** | `BLOCKER` | 高频选粒制造 FSC 参考偏置；`BootstrapRef` 自相关循环；`seeds.rs` 转 `Drawn` 丢 `half_of` 致 `refine.rs` 回退 `i % 2` | **Accepted & Fixed** | §3.1 & §4.2：核实 `sta::refine::align_from_halves` 已支持外部 `half_of`；在现行 40B `SeedRecord::flags` 预留 `HALF_LOCKED | HALF_B` 位并透传至 `run_seeds → align_from_halves`；STA 入场仅用 `≥ d_sel`（默认 30 Å）分带分，高频 `s_hi` 仅审计/独立验证；`BootstrapRef` 改为预锁 half 两折交叉建卡 |
| **B-B6 / C-M5** | `BLOCKER` | `geometry_drift` `0.35·a_coarse` 检不出 `s=2` 的 `0.25·a_coarse` 半体素错；`SeedRecord.pos_world_a` 实为 Å 非 evidence 体素 | **Accepted & Fixed** | §3.1 & §4.2：核实 `SeedRecord.pos_world_a` 为 Å，`to_raw` 为中心索引偏移；导出边界严格 `PhysNm * 10.0 -> Å` 并端到端过 `tmv sta --seeds` 测试；`geometry_drift` 改为 bootstrap 95% CI 不含 0 且 `> 0.1·a_coarse` + 注入 0.5 vox 漂移必报单测 |
| **A-B3 / B-B7 / C-M3** | `BLOCKER` | `[0.35D, 1.35D]` 连通簇会在 10988 多聚核糖体上渗流；先过单体门会丢掉双体；`ΔBIC` 恒真；未知样本无孤立单体标定 `P99(Δ)` | **Accepted & Fixed** | §3.4：放弃无界连通簇，改为**以每个粗提案为中心的局部联合拟合窗口**（仅纳入 `1.35D` 内邻峰作协同分量，Stage 1 宽峰/肩峰直接进 2B）；删 `ΔBIC`；用**同模板单拷贝注入本卷 NullSet ROI 跑同一流程**实现无循环 `P99(ΔRSS)` 标定；2 轮块坐标微调 + 精确 `k×k` NNLS |
| **C-M2 / B-M2 / A-M1** | `MAJOR` | 两轮剪枝存在 `[τ-3, τ-1.5)` 黑洞且批内 `<10%` 兜底破坏单点确定性；逐倾角 `H_p(k)` 与 `C_z` P1 过重 | **Accepted & Fixed** | §3.3：P1 采用单一冻结确定性局部 SO(3) 搜索表（无批依赖兜底）+ 解析倾角楔 `M(k)`（无角度元数据时降级 `WedgeUnknown` 形态证据） |
| **A-M3 / B-M5 / C-M4** | `MAJOR` | Stage 1 阶梯与 2C 重叠；膜法向 1D 减除在尖端/窄缝/高密同向膜蛋白处失真；高方差 `S_resid` 会漏掉 `Nav34` 低对比微绒毛 | **Accepted & Fixed** | §3.5：Stage 1 直径下限 `max(14 nm, 8 a_p)`，与 2C（`6–14 nm`）零重叠；1D 膜轮廓按法向仰角分档、用旁侧中位数且在 `|∇d|<0.85` 或 `|κ|>1/25 nm⁻¹` 奇点回退 `|d|<2.5 nm` 软核抑制；无标签覆盖按生物区/方差分层分配；极性反转降为诊断 |
| **B-M7 / C-m1 / A-M4** | `MAJOR` | 4 值 `scale_origin` 表达不全；`d65ad25` 并入风险 | **Accepted & Fixed** | §4.2 & §5.1：结构化溯源 `{proposal_bin, evidence_bin, stage_op, evidence_kind}`（`evidence_kind` 由模板来源类型在编译期决定）；P0 仅精准 `cherry-pick` 单提交 `d65ad25`（14 文件）而非合并旧分叉树 |
| **B-M8 / C-M6** | `MAJOR` | 验收门缺 `S2-ow@bin2_raw` vs `S2-ow@bin1_raw` 关键对照、缺绝对墙钟、0 FP 无统计上界、10045 无真值 | **Accepted & Fixed** | §5.3：补齐 **`S2-ow@bin2_raw` vs `S2-ow@bin1_raw`** 核心对照、单 ROI 微基准与绝对墙钟门槛、等粒数 Rosenthal-Henderson / STA 对比、以及带阴性体积分母的 `FP/µm³` 95% 上界 |

> **Preserved Minority Dissent**: Party C 建议在 P1 即合成逐倾角精确插值核 `H_p(k)` 以消除 WBP 径向权重误差；Party A 与 Party B 认为 P1 先用解析倾角楔 + `ctf_3d` 显式门控可兼容外部重构软件并规避高脆性依赖，将逐倾角精确核留作 P3 可选消融臂（本终稿采纳 A+B 裁决，并在 `TransferModel` 预留 trait 扩展点）。

---

## 3. 最终硬化技术规范（Final Hardened Spec）

### 3.1 金字塔解析、坐标与防火墙（`plan.rs` + `geom.rs`）
1. **最粗合格证据层选择（`pick_evidence_level`）**：
   - 给定目标直径 $D$ 与验证高频上限 $d_{\text{hi}}$（默认大颗粒 `14 Å`、小颗粒 `min(12 Å, D/6)`）：
     - `evidence` = `.tomo.json` 中 `domain == Raw` 且满足 $a_{\text{raw}} \le d_{\text{hi}} / 2.5$ 的**最粗**同胞（若都不满足则取最细 `Raw` 同胞，并将 $d_{\text{hi}} \leftarrow \max(d_{\text{hi}}, 2.5\,a_{\text{raw}})$）。
     - `proposal` = 优先 `OctaWedge` > `IcoSym` > `Raw`，工作网格目标体素 $a_p = \text{clamp}(D / 20,\, a_{\text{ow}},\, 12\text{ Å})$，通过流式整数 `box_bin` 缩放到 $a_p$ 再入内存（确保 2K×2K×400 `bin2` 在 `10–12 Å/px` 下仅占 `< 400 MB` RAM！）。
   - **显式 CTF 门控**：直接检查 `.tomo.json` 的 `ctf_3d`（核实 `tomo/auto.rs:637` 写为 `use_wbp_3d && has_fitted_ctf`）及 CLI `--ctf-flipped auto|true|false`；未 3D 翻相时自动将 $d_{\text{hi}}$ 钳在第一 CTF 零点 $1.1\sqrt{\lambda\,\Delta f_{\max}}$ 并置 `band_limited_by_ctf = true`（若 `d_hi >= 28 Å` 则自动降级断言为 `RawMorphologySupported`）。
2. **统一半体素物理坐标 `PhysNm([f64; 3])`**：
   - `p_nm = origin_nm + (vox + 0.5) * apix_nm`；
   - 与现行 `sta::project::to_raw`（中心索引偏移）精确对接：`offset_corner = Look.offset - (s - 1) / 2`（P0 必须用真实 `to_raw` golden fixture 逐位验证 `< 1e-6 vox`）；
   - 跨文件绑定须通过 `d65ad25` 粗 3D CC 检查 + 运行后 `geometry_drift` 自检（2A 接受集的 `Δt = p_fine - p_coarse` 中位数 bootstrap 95% CI 不含 0 且 `> 0.1 * a_coarse` 时报 `E_GEOMETRY_DRIFT`）。
3. **编译期 Raw 防火墙与 Half-Split 载体**：
   - `RawVolRef` / `RawSeriesRef` 延续 `d65ad25` 私有构造器；无任何 Raw 时进入 `ProposalOnlyNoRaw`（可导出坐标复核，硬禁止进入 `card.mrc` 与 STA）。
   - **预锁 Gold-Standard Half**：在建卡与任何验证前，按 TS 或带 `≥ 1.5 D` 保护带的非重叠空间块为每个候选簇锁定 `half ∈ {0, 1}`，并在 `SeedRecord::flags`（现行 40 字节结构，**零 ABI 破坏**）中写入 `FLAG_HALF_LOCKED = 1 << 4`、`FLAG_HALF_B = 1 << 5`；`sta::seeds::run_seeds` 读出 `half_of` 直接传入已存在的 `sta::refine::align_from_halves`。

### 3.2 Stage 1：有界内存高召回提案（`propose.rs`）
- **Mode A（`--template` / `--marks`）**：
  - 在缩放到 $a_p$ 的 `proposal` 体上跑 `d65ad25` 路径（Tier-0 Raw 掩膜 + 干净块 Tikhonov 白化 + per-tile 去均值），模板低通至 $d_{\text{lo},p} = \max(40\text{ Å}, 4 a_p)$，角步长 $\Delta\theta_p = \text{clamp}(57.3^\circ d_{\text{lo},p}/D,\, 12^\circ,\, 20^\circ)$。
  - 宽松阈值 `z_coarse >= 3.5`（单断层物理体积安全上界替代全局 `MOST_KEPT=3000`），保留 top-3 互距 `> 30°` 的 `rot_hints`，**一阶轻去重只合并 `< 0.35 D`**，保留 `[0.35 D, 1.35 D]` 的相邻峰/肩峰及 FWHM 宽峰标记（供 2B 直接触发）。
  - `--marks` 自动排除样例自身位置及 `0.75 D` 邻域避免自匹配。
- **Mode B（`--auto` / `cards` / `autoseg::particles` 统一 `propose_blobs`）**：
  - Stage 1 直径下限固定为 `max(14 nm, 8 a_p)`（阶梯 `14, 18, 22, 28, 36, 48 nm`，与 Stage 2C `6–14 nm` 严格零重叠！）；
  - 尺度归一化 LoG + **逐 tile 可分离 f64 滑动盒局部方差归一化**（窗口 `4 D_i`，地板 $\epsilon_{\text{floor}} = 0.25\cdot\text{MAD}_{\text{ok}}$，内存仅数 MB，彻底摒弃 27 GB 积分图）；
  - `cards` 流程：**按预锁 half 两折交叉从 `RawVolRef` 切块建纯 raw 模板**（Half-A 建卡验证 Half-B，反之亦然，带限钳在 `max(30 Å, half_fsc_0p5)`，根除自相关与参考偏置！）。
- **Mode C（生物 ROI）**：中心可行域与 `.labels.tif` / `TMS-1` ROI 求交，相关核仍读边界外真实像素。
- **阶段生命周期屏障**：Stage 1 结束后、进入 Stage 2 前，**显式 `drop` 所有 Stage 1 整卷数组**，仅保留紧凑 `ProposalSet` + Tier-0 位图与 `NullSet`（`N_null = 256` 分层采样，对半交叉用于 `P(k)` 估计，不做顶部 10% 截断、不做回灌）。

### 3.3 Stage 2A：Raw 局部独立高频验真（`verify.rs` + `kernel.rs`）
1. **动态 Power-of-2 盒长（完全适配现行 `spa::fourier::ft3`）**：
   - 局部物理视场 $L_{\text{phys}} = 1.35 D + 2 r_s$（$r_s = \text{clamp}(0.2 D, 3.0, 5.5)\text{ nm}$）；
   - 目标证据网格满足 $a_{\text{eff}} \le d_{\text{hi}} / 2.5$，取最小 2 的幂盒长 $n_{\text{eff}} = \text{next\_pow2}(\lceil L_{\text{phys}} / a_{\text{eff}} \rceil) \in \{64, 128\}$（例如 80S `D=28 nm, r_s=5.5 nm → L_phys=48.8 nm`，在 `bin2 = 4.34 Å` 上 `113` 格，完美落入 `128³`；10988 `bin1 = 3.37 Å` Fourier-crop 至 `~4.8 Å` 为 `102` 格，也完美落入 `128³`！）。
2. **金标掩膜加权 + 解析倾角楔 + 分带白化相关**：
   - 金标处理：不填白噪声！ROI 内 Tier-0 金标体素记入无效掩膜，粒子球掩膜内无效占比 `> 10%` 直接标 `GoldContaminated` 拒收；
   - 实测楔 $M(\mathbf{k})$：由 `.tomo.json` 倾角表与倾轴构造解析单轴楔掩膜（无元数据时降级 `WedgeUnknown` 形态证据）；
   - 噪声功率谱 $P(\mathbf{k})$：由当前 Z-Slab 交叉半 `NullSet` 按 `(|k|壳层, 仰角4档)` 取中位数 + Tikhonov 正则 $\lambda = 0.05\cdot\text{median}(P_{\text{band}})$；
   - **独立双频带打分（杜绝低频混水摸鱼）**：
     - **定位与 STA 入场带（`BandLo`）**：`[60 Å → d_sel]`（默认 `d_sel = 30 Å`），在单一冻结确定性局部 SO(3) 锥表（围绕 top-3 `rot_hints`、`±18°`、步长 `Δθ_2 = clamp(57.3° d_hi / D, 4°, 6°)`，对称性去重，无批依赖兜底）中确定最优姿态与亚体素中心 `(R*, t*)`；
     - **独立高频身份带（`BandHi`）**：冻结 `(R*, t*)`（仅允许 `±1 vox` 微调），在保护间隔之上的独立高频带 `[d_sel → d_hi]`（如 `30 → 14 Å`）计算单侧拥挤惩罚归一化匹配分：
       $$s_{\text{hi}} = \frac{\Re\langle W_{\text{hi}}\hat{Y},\; W_{\text{hi}} M \hat{T}_{R^*} e^{-2\pi i\mathbf{k}\cdot\mathbf{t}^*}\rangle}{\|W_{\text{hi}} M \hat{T}_{R^*}\|\cdot \max\!\left(1.0,\; \sigma_{\text{mask}}(y_{w,\text{hi}}; \mathbf{t}^*) / \sigma_{0,\text{slab}}\right)}$$
3. **单一原位高分辨相位替换诱饵（RELION-Style High-Res Noise Substitution）**：
   - 预生成 `K = 8` 个确定性诱饵模板 $T^{\text{dec}}_k$：**`k <= 1/d_sel`（≤ 30 Å 低频包络与质量支撑）100% 原样保留，仅对 `k > 1/d_sel` 做保幅随机相位替换**！
   - 对每个候选在相同 `(R*, t*)` 与局部微窗内计算 $s_{\text{dec}, k}$，定义**高频特异性增量**：
     $$\Delta_{\text{hi}} = s_{\text{hi}} - \max_{k=1..8} s_{\text{dec}, k}, \qquad z_{\text{hi}} = \frac{s_{\text{hi}} - \text{median}_k(s_{\text{dec}, k})}{\max(1.4826\cdot\text{MAD}_k,\; \sigma_{\text{hi,null}})}$$
   - **双重语义清晰**：
     - **金标准 STA 入场**：仅依据 `BandLo`（`≥ 30 Å`）通过门限 + Tier-0 洁净，**完全不把高频挑选偏置带入 `< 30 Å` FSC**！
     - **`IdentityVerified` 徽章 / 复核过滤**：额外要求高频增量 $\Delta_{\text{hi}} > 0$ 且 $z_{\text{hi}} \ge \tau_{\text{hi}}$（默认 `2.5`，由 P1 独立负区冻结标定）；（可选数据集级手性符号诊断 `Δ_mirror` 仅写入报告，不作逐粒杀门）。
4. **无模板（Mode B）证据阶梯**：
   - `BootstrapRef`（预锁 half 两折交叉 Raw 切块，带限 `≥ 30 Å`，产出 `RawMorphologySupported` / `BootstrapVerified`，**类型系统禁止产出 `IdentityVerified`**）→ `HalfCorr`（有 `even/odd` 半体时作辅助形态可复现检验）→ `RawMorphologySupported`（背景对比 + 楔内带通能量）。

### 3.4 Stage 2B：局部中心窗口联合拆粘连（`deblend.rs`）
- **废除无界连通簇（彻底解决多聚核糖体渗流）**：改为以每个**触发候选**为中心的固定物理窗口（边长 `min(2.6 D, 128 * a_eff)`）：
  - **直接从 Stage 1 触发（不强迫先过单体门！）**：凡 Stage 1 存在 `[0.35 D, 1.35 D]` 近邻峰、或 FWHM 主轴 `> 1.35 D`、或 2A 单体拟合残差高于 NullSet 残差 99 分位的提案直接进入 2B；孤立窄峰 100% 跳过。
- **局部联合非负拟合（最多纳入中心 + 2–3 个邻峰作协同分量，只发射归属中心区的粒子）**：
  1. 用白化残差提名次峰，对中心粒及 `1.35 D` 内邻峰做 2 轮轻量块坐标微调（扣除其他分量后在 `±2 vox`、`±6°` 内更新单粒），每步解精确 $k\times k$（$k \le 4$）Gram 矩阵 NNLS（耗时 `< 2 µs`）；
  2. **无循环合成模板单体门限**：启动 2B 前，将当前模板 `T` 单拷贝（取实测中位幅值 `a_med`）随机姿态注入本卷 `N = 64` 个 `NullSet` 真实噪声 ROI，跑完全相同的 2B 流程直接测出本模板（无论球形或双叶/细长！）的 **`P99(ΔRSS)`**；
  3. 仅当 $\text{RSS}_1 - \text{RSS}_2 > P_{99}(\Delta\text{RSS})$、各分量定向硬壳重叠 `< 0.15`、中心距 `≥ 0.72 D_min` 且幅值在 `[0.45, 1.6]·a_med` 内才接受拆分，全部子粒强制继承同一 `half` 与 `group_id`；超窗/未解标 `CrowdedUnresolved`。
  4. 无模板模式走 Raw 楔卷积 LoG 分水岭（鞍点/低峰比 `≤ 0.70` 且峰距 `≥ 0.85 D`，标 `BlobSplit`）。

### 3.5 Stage 2C：`6–14 nm` 小颗粒受限补充（`supplement.rs`）
- 仅在明确请求 `D <= 14 nm` 且 `apix_raw <= D / 8` 时运行（大核糖体默认跳过）；与 Stage 1（`≥ 14 nm`）零尺度重叠。
- **有界分层覆盖预算（默认 `<= 10–15%` 有效体素）**：优先分配 `S_bio`（用户/MCP 指定膜壳或丝束走廊）；无标签时按生物区与方差**分层抽样**（避免高方差胞质把低对比微绒毛核心全挤掉！），显式报告 `roi_coverage_frac` 与未覆盖区。
- **防奇点膜背景减除 + 楔卷积 LoG**：
  - 在膜壳层内按局部法向仰角分档，用旁侧膜窗中位数估计 1D 双层轮廓 $b(d)$ 并做亚体素偏移拟合减除；在曲率奇点/中轴区（$|\nabla d| < 0.85$ 或 $|\kappa| > 1/25\text{ nm}^{-1}$）自动回退为 `|d| < 2.5 nm` 软抑制；
  - 对 $D_i \in \{6, 8, 10.5, 14\}\text{ nm}$ 用楔卷积 LoG + `5 D_i` 局部方差归一化 + Hessian 平板否决（`|λ₂|/|λ₁| < 0.35`）+ 金标密度硬否决 + 真实膜折点/丝交叉负对照校准（极性反转仅作诊断），有 `even/odd` 半体时叠加半体峰位一致检验。

---

## 4. 有界流式执行、交接协议与集成

### 4.1 统一内存账本与 `RoiStream`（`roi_stream.rs`）
- **单一 `MemBudget` 贯穿全流程**（从 `resolve` → Stage 1 → Tier-0 → `RoiStream` → `RoiKernel` → export）：桌面默认总增量软限 `3.5 GB`（含统一内存）、独显 VRAM `5.5 GB`、服务器 host `8 GB`。
- **统一顺序 Z-Slab + 合并行段 `read_exact_at`（严禁 `mmap`）**：
  - 严格校验 MRC endian、mode（`0/1/2/6/12`）、`MAPC/MAPR/MAPS`、`NSYMBT` 与 `u64` 偏移（支持 `> 4 GiB`）；Unix `FileExt::read_exact_at` 循环补齐短读，Windows `seek_read`；
  - 每次从 `MemBudget` 剩余额度反推最大 slab 厚度 $S_z$ 与并发批大小 `B`（绝不写死 `64` 层或 `1.8 GB` 队列），读出后随读随做整数降采样/Fourier-crop 至 `n_eff³`；
  - CPU Rayon + `spa::fourier::ft3` 作为比特级黄金参考实现（阈值灰区统一由 CPU 复判保证跨设备确定性），GPU（Burn/CubeCL）在 P1b/P2 作为同接口加速后端（容差 `< 1e-4`）。

### 4.2 零破坏交接（`TMVSEED1` + `decisions.ndjson` + `TMVSCOR1` + MCP）
- **`TMVSEED1` 40B ABI 严格不变**：`pos_world_a` 导出边界严格由 `PhysNm * 10.0` 转 Å；`flags` 低位保持现有语义，新增 `FLAG_HALF_LOCKED (1<<4)` 与 `FLAG_HALF_B (1<<5)` 并透传至 `run_seeds → align_from_halves`。
- **结构化溯源（`decisions.ndjson` + `particles.csv` + `picks.report.json`）**：每条记录携带 `{proposal_bin, evidence_bin, stage_op, evidence_kind, half_id, group_id, z_coarse, s_lo, s_hi, delta_hi, z_hi, verify_band_hi_a, reject_reason}`，以 `(source_idx, unit_id, patch_id)` 与 `TMVSEED1` 精确绑定并写入 `producer` 摘要。
- **MCP 严守 `≤ 2,800` token 上限**：零新增顶层 MCP 工具，通过现有 `tmv_op`（`pick.plan` / `pick.multiscale`）及 `TMS-1` `sta.multiscale_pick` 暴露。
- **CLI**：`tmv sta --multiscale auto|off|require [--proposal-look P] [--fine-raw F] [--ctf-flipped auto|true|false] [--verify-band 60:30:14] [--deblend auto|off] [--supplement off|roi|6:14] [--bio-roi <labels.tif>] [--ms-ram-gb 4]` + `tmv pick plan <input>`。

---

## 5. 分阶段实现计划与量化消融矩阵

### 5.1 务实实施顺序（立即执行）
- **P0（基线合入 + 坐标/流式地基）**：
  1. 精准 `cherry-pick d65ad25` 到当前 `eb5e64c` 分支，零冲突跑通全部既有单测（`sta::seeds`, `sta::selection`, `mcp::tests`, `denoised-picking` 单测）；
  2. 实现 `sta::multiscale::{mod, plan, geom, roi_stream}` + `SeedRecord` `half_of` 透传到 `align_from_halves`；
  3. 单测验收：奇数维/非零原点/轴置换往返 `< 1e-6 vox` + `to_raw` 逐位一致 + 注入 `0.5 vox` 漂移必报 `E_GEOMETRY_DRIFT` + 真实 `tmv sta --seeds` 坐标与 `half_of` 往返 + 非立方跨模式 MRC `read_exact_at` 校验 + 裸 MRC `--multiscale off` 零回归。
- **P1（Stage 1 + Stage 2A 核心闭环 + 单 ROI 微基准）**：
  1. 实现 `propose.rs`（Mode A/B/C + `<0.35D` 轻去重 + 逐 tile f64 局部方差 LoG）、`weights.rs`、`kernel.rs`（CPU Rayon `ft3` 黄金内核）、`verify.rs`（`BandLo` + `BandHi` 独立分带 + `K=8` 高分辨相位替换诱饵 + 金标加权掩膜）与 `export.rs`（`TMVSEED1` + `decisions.ndjson` + `picks.report.json`）；
  2. 合成 28 nm 假体端到端测试（注入真实颗粒 + 纯楔内幻觉峰 + 金标 + 双叶单体），验证楔内幻觉拒杀率 `≥ 95%`、真召回 `≥ 95%`、纯噪声测试零假阳性上界。
- **P2（Stage 2B 局部联合拆粘连 + Stage 2C 受限小颗粒补充）**：
  1. 实现 `deblend.rs`（中心局部联合 NNLS + 合成自模板单拷贝注入 `P99(ΔRSS)` 标定 + `half` 继承）；合成 1.05D 接触对 + 15×20 nm 细长单体单测（接触对双命中 `≥ 85%`、细长单体过拆 `≤ 2%`）；
  2. 实现 `supplement.rs`（受限分层覆盖 + 防奇点 1D 膜法向减除 + 楔卷积 LoG）；合成 `8/14 nm` 膜壳小颗粒假体单测。
- **P3（`amax` RTX 3090 真实数据消融与 STA 分辨率验收）**：
  - 同步到 `amax` 独立构建 `bin/tmv_multiscale`，等 GPU 空闲后跑完整消融并输出 `picks.report.json` 与最终金标准 STA FSC₀.₁₄₃ 报告。

### 5.2 真实数据与合成假体消融矩阵（固定 Raw STA 精修参数与等粒数对照）
| 消融臂 | 含义 | 核心检验问题 |
| :--- | :--- | :--- |
| **S0** | 现行单尺度 Raw 基线 | 传统单尺度参照 |
| **S1** | 仅 `bin2` OctaWedge（含 `d65ad25` 修复） | OctaWedge 单纯提升粗召回的净收益与假阳性代价 |
| **S2-raw** | `bin2` Raw 粗提案 + Stage 2A Raw 高频验真 | 隔离“多尺度”本身 vs “OctaWedge”的净贡献 |
| **S2-ow@bin2_raw** | `bin2` OW 提案 + `bin2` Raw 2A 验真 | **直接回答用户核心问题**：仅靠 `bin2_raw` 验真能做到多好？ |
| **S2-ow@bin1_raw** | `bin2` OW 提案 + `bin1` Raw 2A 验真 | **直接回答用户核心问题**：升到 `bin1_raw` 在 10988/小目标上净增了什么？ |
| **S3** | `S2-ow` + Stage 2B（局部联合拆粘连） | 10988 多聚核糖体接触对双命中净增 vs 孤立/细长单体过拆率（`≤ 2%`） |
| **S4** | `S3` + Stage 2C（`6–14 nm` Bio-ROI 补充） | `Nav42/34` 与合成 `8/14 nm` 膜壳内召回净增 vs 膜折点/阴性体积 `FP/µm³` 上界 |

**硬性发布门禁**：
1. EMPIAR-10045（7 TS，单列 `TS_08/09`）：S2 在金标邻域 FP 显著下降且 `TS_08/09` 召回不退化，等粒数 Raw STA 分辨率不劣于 S0，且 **2A 拒绝集 Raw 子平均无清晰核糖体结构**；
2. EMPIAR-10988（10 TS）：S3 接触对双中心同时命中率显著提升、孤立单体过拆 `≤ 2%`，等粒数与全量 Raw STA 金标准 FSC₀.₁₄₃ 均不劣于且力争优于 S0/S1；
3. 资源与时间：记录单 ROI 实测毫秒数与全卷冷盘绝对墙钟，桌面额外峰值 RAM `≤ 3.5 GB`、服务器 `≤ 8 GB`、GPU VRAM `≤ 5.5 GB`，同种子两次运行 `TMVSEED1` SHA-256 逐位一致。
