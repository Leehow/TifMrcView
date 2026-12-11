# Stage 4 Final Hardened Architecture Specification (`v2 — Final`)
**主题**：`tmv` 物理尺度自适应逐级继承金字塔（`bin4 -> bin2`）、科学诚实 1-DOF 细丝断口补全、三态通用解剖锚定与 L3 MCP 沙箱公式 DSL

> **三方设计闭环状态**：
> - **Stage 0**：[`00_context_pack.md`](00_context_pack.md) · [`run_manifest.json`](run_manifest.json)（Party A: Antigravity, Party B: Claude `claude-fable-5-2`, Party C: Codex `gpt-6.2-astra`）
> - **Stage 1（盲设计）**：[`01_design_party_a.md`](01_design_party_a.md) · [`01_design_claude.md`](01_design_claude.md) · [`01_design_codex.md`](01_design_codex.md)
> - **Stage 2（融合稿 v1）**：[`02_merged_design_v1.md`](02_merged_design_v1.md)
> - **Stage 3（三方盲审）**：[`03_review_party_a.md`](03_review_party_a.md) · [`03_review_claude.md`](03_review_claude.md) · [`03_review_codex.md`](03_review_codex.md)（三方独立一致给出 `REVISE_BEFORE_IMPLEMENT`，共同精准狙击全部 5 大结构性阻断缺陷）
> - **Stage 4（本文档）**：全部 `BLOCKER`（14 项归并为 5 族）与 `MAJOR`（15 项）100% 闭环硬化，显式保留少数派异议，冻结 Day-1 Rust 模块布局、数据契约与可量化验收门禁。

---

## 1. Stage 3 盲审闭环矩阵（Review Closure Matrix）

| 缺陷族 | 提出方与编号 | 核心致命问题 | 处置状态 | 最终硬化方案（对应章节） |
|---|---|---|---|---|
| **R1. 经验秩检验 + BH-FDR 数学死锁 & 偷看偏置** | A:`B1`, B:`B1,M2`, C:`B2` | `K=192` 的 `p_min=1/193=0.00518` 使 BH-FDR `q<=0.01` 在任何稀疏真桥集上必拒 100% 真桥；两期 `32->192` 筛选破坏选择后推断；端点取自同卷使局部 decoy 不严格满足零假设可交换性。 | **Accepted & Fixed** | 取消两期筛选，改为**单阶段固定 `K=64` 确定性同取向同隔室 decoy 池**；统计量诚实定性为**局部衬度显著度 `z_gap`** + **按 `(仰角, 局部SD, 有效弧长, 束密度)` 分层池化经验 p 值**（`N_stratum >= 2000`，消除 `1/193` 下界死锁）；自动接受门由独立留出完整管线空缺口挑战集（`>= 300` 独立缺口）实证标定，绝不虚标有限样本精确 FDR。（§4.3） |
| **R2. 密束 `< 5 nm` 排斥造成 `K_valid` 塌缩与束间暗谷偏置** | A:`B1`, B:`B2`, C:`B3` | `Nav42` `10–12 nm` 六方束中 5 nm 排斥盘覆盖 `63–91%` 截面导致 `K_valid<16`；幸存 decoy 全落入负 DoG 暗谷（且 `±4.5 nm` 翼踩在邻丝脊上），使 `T_decoy` 强负 -> **空 lane 变结构性假桥**；外扩至 40 nm 穿膜进空冰虚高 Z 分；`w_1` 未定义。 | **Accepted & Fixed** | **取消 `< 5 nm` 邻丝排斥**（仅剔除与已检丝重合 `< 2 nm` 且超 `50%` 弧长的 decoy，以及穿过 `excl` 膜壁跨入空冰的 decoy——压到邻丝的 decoy 保留，使检验严格更保守、彻底消灭暗谷偏置！）；`T_obs` 直接取 3D 各向同性白化 DoG `VerifyField` 沿线 1-DOF 均值（彻底消除 `w_1` 任意性与 Z 翼污染）；密束 `s_nn < 14 nm` 单独分层并如实报告 `Undetermined` 率，取消“中位丝长 +25%”硬目标。（§4.3, §8） |
| **R3. Pillar 0 激活死区、父子计数失衡、`±18°` 锥自证偏置与盲区** | A:`B2`, B:`B3,B4,m5,m6`, C:`B1,M1` | `DS-10002`（`13.5–13.8 Å`）落入 L0/L1 激活死区；`Nav34`（`15.25 Å`）原生结果被错标为 `Bin4Inherited`；一对多拆束缺少弧长账本（整条留=双计，整条删=丢两头）；`±18°` 锥屏蔽 `70°` 分支且 `Z=5->4.4` 降阈推导高估 2σ、`null42` 无 `Env_L0` 等于空测；缺半像素仿射契约。 | **Accepted & Fixed** | **反转主从**：`ScaleOrigin::Native` 永远在原生分辨率（`6–22 Å/px`）跑完整 136 方向检测，保证全数据集 0 死区、0 回归；当 `a_0 <= 11.5 Å` 时启用 `2×` 粗先验（`CoarsePriorSplit`）在 `Env_L0` 内**并集叠加**拆束，阈值由**包络移植 null** 标定为 0 假丝；建立 **`ParentCoverageLedger(parent_id, [s0,s1], child_ids)`**，未解析区显式归类 `TrackKind::UnresolvedBundle`（单列覆盖长度，**严禁进入单丝计数/桥端点/STA**）；统一半像素物理坐标 `p_nm = origin + (idx + 0.5)*apix`。（§3） |
| **R4. GWN 周期边界规范不定、平躺截断双墙定向坍塌、全局 50% 切换翻转** | A:`B3`, B:`B5`, C:`B4` | 周期 FFT Poisson 的 DC 不定且截断微绒毛有镜像泄漏；`Nav34` 缺失楔水平截断微绒毛退化为两片孤立竖直薄墙，Hoppe MST 无法定相对符号（相消或翻转把胞外冰缝 `U1` 判成 `Inside`）；远处无关膜可令全卷 `Unoriented` 跨越 50% 引发整卷翻判。 | **Accepted & Fixed** | 改用**2× 零填充自由空间 Hockney FFT**（远场 `w=0` 定唯一规范）；**仅对满足弧矢高 `>= 2 vox` 的曲面分量做凹侧定向**，平坦墙不硬猜；废除全卷 50% 回退，改为**逐局部管段/连通区域融合**：垂轴/XY 截面检验对向壁配对 + 法向相对符号一致性（同号清零判 `Unknown`）+ 双凸窄缝否决（`U1=0`）+ 缺失楔可恢复立体角归一；无法判别符号处诚实标 `Unknown` 并支持单点种子消歧。（§5） |
| **R5. `189M vox`（758 MB/层）爆穿 1.5 GiB 额外 RAM & `VectorField3F32` 2.27 GB** | A:`B4`, B:`M4`, C:`B5` | 单层 `f32` `757.8 MB`，双层即 `1.516 GB > 1.5 GB`；`VectorField3F32` 独占 `2.27 GB`；`AnchorRegion.confidence` 再占 `758 MB`；`Vec<RegionState>` 占 `189 MB`。 | **Accepted & Fixed** | (1) 轴向场改用 **`AxisFieldU8`（136 方向码本 `u8` = `189 MB`，降 12×）**；(2) `AnchorRegion.confidence` 存 3 nm 粗网格（`< 8 MB`），`RegionState` 2-bit 位压缩（`47 MB`）；(3) 明确定义 `1.5 GiB` 二进制额外驻留预算契约，强制 Planner 执行**单消费者 `vol.expr` AST 内联融合** + **Last-Use 原地复用** + **超预算分块流式 Mmap/Spill 或分配前报 `E_BUDGET`**；支持 `out_dtype: f32|f16|u8`。（§6.1, §6.3） |
| **R6. 短断口保护带死区 (`6–15.6 nm`)** | A:`M1`, B:`M1`, C:`M3` | `2h = 9.6 nm` + `usable >= 6 nm` 令 `10–15.6 nm` 全部归零。 | **Accepted & Fixed** | 保护带按 DoG 正主瓣收紧为 `h = max(2.2 nm, 1.1*σ1) ≈ 2.2 nm`（并在 Phase 0 亮端空心夹具实测验证残留 `< 0.1σ`）；`usable_nm >= 6.0 nm`（`d >= 10.4 nm`）走完整检验，`5.0 <= d < 10.4 nm` 显式标 `EdgeKind::ShortGapUntested`（只汇报虚线候选，不自动合并、不计长度）。（§4.2, §4.3） |
| **R7. 匹配贪心破坏 `W - W_{-e}` & 链约束未闭合** | A:`M2`, B:`M6`, C:`M3` | `>16` 边贪心回退无最优保证导致 `W - W_{-e}` 为负；`0.5` 小于 MAD 噪声；链占比 `<=30%` 与间隔 `>=24 nm` 未纳入。 | **Accepted & Fixed** | `<=16` 边 bitmask DP，`17..64` 边内置纯 Rust **精确确定性 Edmonds Blossom**（`i64` 定点权 + ID 破平局），`>64` 边分量 fail-closed `Undetermined`；歧义门调至 `ΔW < max(0.75, 0.20 * z_gap)`；匹配后执行确定性最低权边修剪满足链约束，并在同一链约束下复算 `W_{-e}`。（§4.4） |
| **R8. `VerifyField` 溯源绕过漏洞** | B:`M5`, C:`M4` | Agent 可把 `vol.expr` 伪造场送进 `fil.trace` 或 `fil.pyramid_detect` 冒充 `PointProv::Detected`。 | **Accepted & Fixed** | 引入文件加载边界签发的不可伪造 `SourceHandle { blake3, frame, preproc_ver }` + 沿 DAG 传播的 **`EvidenceLineage::{Canonical, UserDerived}`** 污点标记；派生体允许探索但永久标 `UserDerived`，默认禁入 `tmv sta` / `tmv dock`；冻结唯一生产者 `fil.evidence`。（§6.1, §6.2） |
| **R9. `bin1` 壳层残差过早上线 + 语义幻觉 + 训练掩膜偏差** | A:`M3`, B:`M3`, C:`M2` | `31 Å` 分辨率下 `σ=1–2 nm` 易检膜 CTF 旁瓣；命名 `myosin-1a` 属语义越界；`Nav42 bin1` 全卷掩膜占 1.5 GB；`dist>40nm` 与 `w<0.15` 需作为独立消融。 | **Accepted & Fixed** | `bin1` 残差发现整体移至 **Phase 4 实验开关**（前置 `null_bin1` + 膜旁瓣 null = 0，壳层在 `bin2` 计算按 tile 上采，类目只叫 `FineLinearCandidate`）；训练掩膜 `w < 0.0`（严格负 DoG 暗谷）+ 真丝 `mem=0,ribo=0` 作为独立消融对照验证。（§3.2, §8） |
| **R10. 阶段依赖倒置、空测验收与 DSL 裁剪** | A:`m1`, B:`M7,m1-m4`, C:`M5,m1-m2` | Phase 2 `fil.reach` 依赖 Phase 3 `track.filter`；`null42/34` 0 轨等于空测；`A` 单位撞变量名；`start_in` 依赖无极性点序；4D 单位代数/自研 libm/`track.expr` 过重。 | **Accepted & Fixed** | Phase 2 交付固定参数 **`fil.select`**；Phase 0 锁定 `>= 300` 独立缺口移植空缺口挑战集 + 敲除召回基准；默认锚定关系改为无极性 **`either_end_in`**；DSL 裁剪为**平铺一阶单位枚举**（`ang` 替 `A`，删 `vox` 字面量，删 `exp/log/tanh` 与 `track.expr`，延后 `geom.section_lumen`）；统一侧移门 `min(4.5 nm, 0.40 * s_nn)`，分离 `JunctionRecord`。（§4–§8） |

### 保留的少数派实质异议（Preserved Minority Dissent）
1. **Pillar 0 `bin4` 先验上线节奏**：Party B 与 Party C 建议 Phase 1 仅在 `Native` 轨迹上交付 Pillar 1，把 `bin4 -> bin2` 金字塔拆成独立消融后再合入主干；但用户明确要求逐级继承金字塔能力。**最终折中**：Phase 1 拆为 **Phase 1A（`Native` 轨迹 + Pillar 1 断口补全）** 与 **Phase 1B（`bin4 -> bin2` 逐级继承拆束 + 弧长父子账本 + 包络移植 null 门禁）**——两者零耦合，Phase 1B 必须通过包络移植 null（0 假丝）与真实拆束收益消融后才设默认开启。
2. **Phase 2 零点击管腔 vs 人工种子截面法顺序**：Party C 建议 Phase 2 先交付人工种子截面法，将自动 GWN 设为实验开关；Party A 与 Party B 认为桌面端需要零点击能力。**最终折中**：Phase 2 交付 `geom.region` + `geom.shell` + 局部一致性硬化版 `geom.tube_lumen`（遇歧义严格 fail-closed 标 `Unknown` 并支持单点种子覆盖），且自动锚定默认关闭（`--filament-anchor none`），`geom.tube_lumen` 必须通过四项对抗夹具（法向翻转、Z 裁切、加远处无关膜、90° 旋转）才在 GUI 开放默认推荐。

---

## 2. 系统总体架构与数据契约

```text
                       同一进程原生 Rust 执行引擎（Tauri GUI / CLI / MCP 共用注册表）

  Raw Tomogram (.mrc/.tif) ──► SourceHandle { blake3, VolumeFrame, preproc_ver }  [仅加载边界签发]
         │
         ▼
┌────────────────────── Pillar 0: 物理尺度自适应逐级继承金字塔（P1B，零死区回归安全）────────────────────────┐
│  [Native 层: a_0 ∈ [6, 22] Å/px]  必跑全 136 方向检测（M1 v5.2 / M3） -> Native Tracks + VerifyField       │
│  [Coarse 先验层: 仅当 a_0 <= 11.5 Å/px 激活, 2× box-bin 到 12–23 Å/px]                                     │
│     1. 粗层高信噪比提 CoarseTrunks(BundleEnvelope) + Env_L0 + Dir_L0                                        │
│     2. 原生层全 136 方向(保 70°分支/交叉) ∪ Env_L0 内 Dir_L0 拆束(包络移植 null 标定阈) -> CoarsePriorSplit  │
│     3. ParentCoverageLedger 按 4nm 弧长记账: 已解析区间只计子丝; 未解析>=24nm 记 TrackKind::UnresolvedBundle │
│  [bin1 高频层: a_0 <= 6.0 Å/px]  默认降采样至 bin2 作检测基准; 短杆残差发现延至 Phase 4(实验开关 + bin1 null)│
└────────┼───────────────────────────────────────────────────────────────────────────────────────────────────┘
         ▼
┌────────────────────── Pillar 1: L1 通用 1-DOF 断口补全与不可变轨迹图（P1A）────────────────────────────────┐
│  TrackSet(Detected 不可变) ──► fil.propose(冻结唯一三次 Hermite, 统一侧移门)                                │
│                           ──► fil.verify(h=2.2nm 保护带 + 单阶段 K=64 同隔室同取向 Decoy + 分层池化显著度)   │
│                           ──► fil.link(精确 bitmask/Blossom 匹配 + 链约束修剪 + 歧义退避) ──► FilamentGraph  │
└────────┼───────────────────────────────────────────────────────────────────────────────────────────────────┘
         ▼
┌────────────────────── Pillar 2: L2 通用三态解剖锚定（P2，默认关闭，零样品假设）──────────────────────────────┐
│  MembraneMask ──► geom.region | geom.shell | geom.tube_lumen(2×零填自由空间GWN + 局部对向壁一致 + 双凸否决)   │
│               ──► AnchorRegion{Inside|Unknown|Outside (2-bit压缩), coarse_conf(3nm)}                        │
│  FilamentGraph × AnchorRegion ──► fil.measure ──► fil.select(无极性 either_end_in) ──► fil.reach ──► Selection│
└────────┼───────────────────────────────────────────────────────────────────────────────────────────────────┘
         ▼
┌────────────────────── Pillar 3: L3 MCP 沙箱公式与批处理（P3，1.5 GiB 内存硬守卫）────────────────────────────┐
│  tmv_pipeline / tmv_op: fil.* + geom.* + vol.expr(AST融合+原地写+流式spill) + track.filter + expr.check      │
│  污点传递: EvidenceLineage::{Canonical, UserDerived}  |  产出: .labels.tif + .tracks.json(v2) + .tmv-recipe │
└────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Pillar 0 — 物理尺度自适应逐级继承金字塔（硬化版）

### 3.1 统一物理坐标与尺度路由表（零死区、零半像素漂移）
- **半像素物理坐标不变量**：所有尺度、轨迹、膜面与锚定区域一律以体素中心物理坐标表示：
  $$\mathbf{p}_{\text{nm}} = \mathbf{o}_{\text{nm}} + (\mathbf{i}_{\text{vox}} + 0.5) \cdot \mathbf{a}_{\text{nm}}$$
  `2×2×2` box-bin 严格保持 $\mathbf{o}_{\text{nm}}$ 不变、$\mathbf{a}_{\text{nm}} \leftarrow 2\mathbf{a}_{\text{nm}}$；奇数维度向下取整截去末层并把 `crop_end_vox` 写入 `VolumeFrame`。往返坐标误差 `< 1e-4 nm`。
- **物理采样路由矩阵（消除 `DS-10002` 死区）**：

| 输入原生像素尺寸 $a_0$ | 代表数据集 | 实际执行尺度路径 | `VerifyField` 采样 | 产出 `ScaleOrigin` |
|---|---|---|---|---|
| `11.5 < a_0 <= 22.0 Å/px` | `DS-10002` (`13.48–13.80 Å`), `Nav34` (`15.25 Å`) | **Native 单层主路**（全 136 方向 + 可选神经金字塔 `M2b`/`M3`） | `a_0` 原生白化 DoG | `Native` |
| `6.0 < a_0 <= 11.5 Å/px` | `Nav42` (`7.63 Å`) | **Coarse (`2×a_0 = 15.25 Å`) 先验 + Native (`7.63 Å`) 拆束与残差并集** | `a_0` 原生白化 DoG | `Native`, `CoarsePriorSplit`, `CoarseInherited`（仅 `UnresolvedBundle`） |
| `a_0 <= 6.0 Å/px` | `Nav42 bin1` (`3.81 Å`), `B134 bin1` (`7.21` / `3.6 Å`) | 默认精确 `2×`（或 `4×`）bin 至 `7.5–11.5 Å/px` 走上行主路；`bin1` 短杆残差发现保留为 Phase 4 实验开关（`FineLinearCandidate`） | 检测基准层白化 DoG | 同上（Phase 4 可追加 `FineResidual`） |

### 3.2 并集拆束、包络移植 Null 与弧长父子账本
1. **双路并集杜绝 `70°` 分支盲区**：在 `Nav42`（`a_0 <= 11.5 Å`）上：
   - **主路（`Native`）**：全卷（包括 `Env_L0` 内外）运行标准全 136 方向检测（阈值 `Z >= 5.0`），确保任意 `70°` Arp2/3 分支、交叉丝与孤立细丝 100% 不受 `Dir_L0` 干扰。
   - **拆束路（`CoarsePriorSplit`）**：仅在 `Env_L0 = (EDT(CoarseTrunks) <= 12 nm)` 内沿 `Dir_L0 ± 18°`（若粗轨局部曲率 `|κ|·18 nm > 0.3` 则自动放宽至 `±35°`）执行高分辨横向 NMS（最小丝心距 `>= 6.5 nm` 防止在 `5 nm` 暗谷出重影），且**验收阈值 `Z_split` 严禁拍脑袋降 2σ**，必须由 **包络移植 Null（把真实 `Nav42` 的 `Env_L0`/`Dir_L0` 坐标原样套在 `null42` 以及“null + 单根合成丝”体数据上跑 L1，强制假丝与假子丝均为 0）** 实证标定！
2. **精确弧长父子账本（彻底消灭双计与身份伪造）**：
   ```rust
   #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
   #[serde(rename_all = "camelCase")]
   pub enum TrackKind { SingleFilament, UnresolvedBundle }

   #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
   #[serde(rename_all = "camelCase")]
   pub enum ScaleOrigin { Native, CoarsePriorSplit, CoarseInherited, FineResidual }

   pub struct ParentCoverageInterval {
       pub parent_trunk_id: u32,
       pub s0_nm: f32,
       pub s1_nm: f32,
       pub child_track_ids: Vec<u32>, // 允许 1-to-many，空则该区间为未解析区
   }
   ```
   - 对每条 `CoarseTrunk` 按 `4 nm` 步长重采样；点 $p$ 记为被某条原生/拆束子丝 $c$ 覆盖当且仅当横向距 `<= max(8.0 nm, 1.5 * apix_coarse_nm)` 且切向一致 `|t(p)·t(c)| >= 0.85` 且连续重叠 `>= 16 nm`。
   - **严格隔离计数语义**：已解析区间只计子丝（父几何只读存档于 `coarse_trunks[]`）；连续未解析 `>= 24 nm` 的父区间生成独立记录并标记 `TrackKind::UnresolvedBundle` + `ScaleOrigin::CoarseInherited`——**仅作宏束覆盖率统计与可选半透明包络展示，严禁计入单丝数量/长度、严禁作为 Pillar 1 桥端点、严禁喂给 `tmv sta` / `tmv dock`！**

### 3.3 `TmvSegNet-F` 密度门控局部标注独立消融
- 真实 `DS-10002` 训练采用严格负 DoG 暗谷门控 `valid_occ = (occ == 1) | (w < 0.0) | (dist_to_gt > 40 nm)`（保留 `w >= 0.0` 的弱未标亮脊为 ignore，仅把暗谷与远场判负）+ 真实已标微丝体素强制监督 `mem = 0, ribo = 0` + 深监督下采样使用 `min`-validity 保持局部标注不变量；作为 Phase 0 独立消融组与纯经典 `M1 v5.2` 在 `DS-10002` / `Nav42` / `Nav34` / `null42` / `null34` 上头对头 PK，择优晋级。

---

## 4. Pillar 1 — 科学诚实的 1-DOF 断口补全与轨迹图（硬化版）

### 4.1 不可变三事实分离与独立 Junction 记录
```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum End { Start, End }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum PointProv { Detected, VerifiedBridge }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum EdgeKind { VerifiedGap, AmbiguousGap, ShortGapUntested, Undetermined, RejectedGap }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum EvidenceLineage { Canonical, UserDerived }

pub struct CubicHermite3 {
    pub p0_nm: [f32; 3], pub t0: [f32; 3], // 外向单位切向
    pub p1_nm: [f32; 3], pub t1: [f32; 3], // 指向 p1 的单位切向 (-t_end1)
    pub chord_nm: f32,
}

pub struct BridgeProof {
    pub id: u32,
    pub ends: [(u32, End); 2],
    pub curve_nm: CubicHermite3,           // 冻结几何路径，验证阶段禁止重定位
    pub gap_nm: f32,
    pub usable_nm: f32,
    pub bend_deg: f32,
    pub kappa_max_inv_nm: f32,
    pub t_obs: f32,                        // 冻结路径 VerifyField 1-DOF 均值
    pub decoy_med: f32,
    pub decoy_mad: f32,
    pub z_gap: f32,                        // 局部衬度显著度（明确标定为局部显著度而非精确有限样本FDR）
    pub p_pool: Option<f32>,               // 分层池化经验 p 值（仅当 N_stratum >= 2000 才填写）
    pub null_stratum: Option<u16>,
    pub n_null: u32,
    pub k_valid: u16,
    pub half_means: Option<[f32; 2]>,
    pub max_block_share: Option<f32>,
    pub kind: EdgeKind,
    pub reject_reason: Option<RejectReason>,
}

pub struct JunctionRecord {                // 与 BridgeProof 彻底分离，表达端-侧 70° 分支
    pub id: u32,
    pub tip: (u32, End),
    pub target_track_id: u32,
    pub target_s_nm: f32,
    pub dist_nm: f32,
    pub angle_deg: f32,                    // 默认 [55°, 85°]
}
```
- **下游零污染硬契约**：`.labels.tif` 类别 ID 保持 `1=mem, 2=mt, 3=actin, 4=ribo` 完全向后兼容；新增 `.tracks.json`（`schema_version: 2`）持久化 `TrackSet`、`bridges[]`、`junctions[]`、`parent_coverage[]` 与 `selection`。`tmv sta --marks` 与 `tmv dock` **默认强制仅消费 `PointProv::Detected` 且 `EvidenceLineage::Canonical` 且 `TrackKind::SingleFilament`**。

### 4.2 冻结三次 Hermite 候选生成与 `FilamentClass` 预设
- **端点稳健切向**：末端 `12 nm` 弧长 PCA 得外向单位切向 $\mathbf{t}$；比较 `8 nm` 与 `12 nm` 切向夹角，差值 `> 15°` 判端点不稳定（`RejectReason::UnstableTip`）。仅 `TrackKind::SingleFilament` 参与端点候选。
- **统一物理预设表（零样品绑定）**：
  - `Actin`（默认）：`G_max = 40 nm`（硬顶 `60 nm`）、`θ_max = 22°`、`R_min = 45 nm`、`d_min = 5.0 nm`；
  - `Microtubule`：`G_max = 60 nm`、`θ_max = 12°`、`R_min = 120 nm`、`d_min = 8.0 nm`；
  - `Flexible`：`G_max = 30 nm`、`θ_max = 30°`、`R_min = 25 nm`、`d_min = 5.0 nm`。
- **唯一侧移门（消除文档冲突）**：
  $$\delta_\perp \le \min\big(4.5\text{ nm},\; 0.40 \cdot s_{\text{nn}}\big)$$
  其中 $s_{\text{nn}}$ 为 `30 nm` 内平行邻丝（`|dot| >= 0.85`）最近间距；无平行邻丝时 $s_{\text{nn}} = +\infty$（即上限 `4.5 nm`）。
- **冻结曲线合法性**：间隙 $d \le \min(G_{\max}, \min(L_a, L_b))$；三次 Hermite 曲线无倒退、不穿 `excl`（膜/微管）、与第三条平行丝间距 `>= 4.0 nm`、$\kappa_{\max} \le 1/R_{\min}$。曲线冻结后严禁任何横向微调。

### 4.3 保护带 + 零暗谷偏置单阶段 Decoy 检验 + 分层池化显著度
1. **DoG 正主瓣保护带**：沿冻结 $\gamma(s)$ 按 `<= 1.0 nm` 在 `VerifyField`（3D 方向白化各向同性 DoG + 偏轴 RMS 均衡场，自带墨西哥帽负环减背景）三线性采样，两端各裁掉 $h = \max(2.2\text{ nm}, 1.1\sigma_1) \approx 2.2\text{ nm}$（Phase 0 亮端空心夹具实测验证残留 `< 0.1σ`）。
   - 若 `d < 10.4 nm`（`usable_nm < 6.0 nm`）：**标为 `EdgeKind::ShortGapUntested`**（在报告中可见，绝不强行自动合并或计入丝长）。
   - 若 `usable_nm >= max(6.0 nm, 3.0 * apix_nm)`：进入完整 1-DOF 检验。
2. **纯粹 1-DOF 统计量与均匀性**：
   - $T_{\text{obs}} = \frac{1}{K}\sum_{k=1}^K V(\gamma(s_k))$（彻底消除任意 $\mathbf{w}_1$ 选择与缺失楔 Z-翼干扰）。
   - 均匀性双保险：有效弧长两半均值均须 `> 0`；按 `10 nm` 分块（当块数 `B >= 2`）须满足 `min_b z_b >= -1.0` 且 `max_block_share <= 0.60`（根除单颗核糖体假桥）。
3. **无暗谷偏置、无跨膜泄露、无偷看偏置的单阶段确定性 Decoy 池**：
   - 每个几何候选统一执行**单阶段固定 `K = 64` 条纯平移同取向 decoy**（垂直 $\hat{\mathbf{c}}$ 的确定性圆环 `r ∈ {10, 15, 20, 28} nm × 16 角`，零 RNG）。
   - **仅两条剔除规则**：
     1. 越界或触碰 `excl`、或从缺口中点到 decoy 中点的 8 步射线穿过 `excl` 膜壁（**严禁跨膜采空冰方差**）；
     2. 中心线与任意已检丝**重合**（横向距 `< 2.0 nm` 且超 `50%` 弧长）。
     - **刻意保留与邻丝相交或贴近邻丝（`2–5 nm`）的 decoy**：彻底消灭密束暗谷负偏置，使密束检验严格趋于保守！
   - 若 `K_valid < 16`，诚实标 `EdgeKind::Undetermined`（`p_pool = None`），绝不外扩凑数。
4. **分层池化经验 p 值 + 离线空缺口挑战集硬标定**：
   - 对每个候选及其有效 decoy 做对称标准化：$z_j = (T_j - \text{med}_{-j}) / \max(1.4826\cdot\text{MAD}_{-j}, \sigma_{\text{floor}})$；
   - 将全体积全部有效 decoy 的 $z$ 按 4 维分桶入池：`(仰角 |c_z| 3 档 × local_sd 3 档 × usable_nm 3 档 × 束密度 s_nn < 14nm / >= 14nm)`；当目标层样本量 `N_stratum >= 2000` 时计算 `p_pool = (1 + #{z_null >= z_obs}) / (N_stratum + 1)`（低密度/小体积若 `N_stratum < 2000`，仅允许保守 `z_gap >= z_strict` 或标 `Undetermined`）。
   - **诚实统计声明**：`z_gap` 与 `p_pool` 明确记为**局部衬度显著度**，最终自动放行门 `(z_min, p_pool_max)` 必须在 Phase 0 的**全流程移植空缺口挑战集（含密集束空 lane 负例，`>= 300` 独立缺口）**上验证实测误桥率 `<= 1%` 后才开启自动合并；未过门则只输出虚线候选！

### 4.4 精确一般图最大权匹配、链约束修剪与分支保护
- 候选权值 $w_{ij} = z_{\text{gap}} - 0.03\,d_{\text{nm}} - 8.0\,\int_0^d \kappa(s)^2\,ds\cdot r_0$（无量纲，标尺 $r_0 = 10\text{ nm}$ 显式写入文档）。
- **精确确定性求解**：按端点连通分量拆分：`<= 16` 边用 bitmask DP；`17..64` 边用内置 ~200 行纯 Rust **精确 Edmonds Blossom**（权重定点化为 `i64` 并按边 ID 破平局）；`> 64` 边超高密冲突分量直接 fail-closed 标 `Undetermined`。
- **链约束修剪（Anti-Daisy-Chain）**：单轮执行（桥绝不作新种子）；任一链若违反 `bridged_nm / total_nm <= 0.30` 或两桥间实测段 `< max(24 nm, 相邻桥长)`，确定性循环删除该链中权重最低的桥直至全部约束满足。
- **同约束歧义退避**：对每条最终入选边 $e$，在**同一套匹配 + 链修剪算子**下移除 $e$ 重算分量总权 $W_{-e}$；若端点存在其他合法候选边且 $W - W_{-e} < \max(0.75, 0.20\cdot z_{\text{gap}})$，将 $e$ 降级为 `EdgeKind::AmbiguousGap` 并留空。
- **独立分支表**：交叉丝（`|dot| < 0.78`）独立保留 ID；端-侧邻近（`<= 10 nm`、`55°–85°`）独立写入 `junctions[]`（全部记为候选，不合并 track，不拉直分支）。

---

## 5. Pillar 2 — 通用三态解剖锚定（硬化版）

### 5.1 内存紧凑的三态 `AnchorRegion`
```rust
#[repr(u8)]
pub enum RegionState { Outside = 0, Inside = 1, Unknown = 2 } // 持久化/内存用 2-bit 位压缩（189M vox 仅占 47 MB）

pub struct AnchorRegion {
    pub state_2bit: Vec<u8>,               // 4 vox/byte，严格对齐 VolumeFrame
    pub coarse_conf: Option<(Vec<f32>, VolumeFrame)>, // 3 nm 粗网格（189M vox 仅占 ~6 MB）
    pub frame: VolumeFrame,
    pub construction: RegionConstruction,  // 逐区域记录使用引擎、定向比例与诊断码
}
```

### 5.2 统一构造器与缺失楔硬化管腔引擎（无全卷 50% 切换陷阱）
Phase 2 首批交付 **3 个零样品假设构造器**（`geom.section_lumen` 延后至 Phase 3.5）：
1. `geom.region(mask | roi)`：任意手绘、导入标签或 `vol.expr` 掩膜，直接映射 `Inside / Outside`（零歧义基线）。
2. `geom.shell(mask, lo_nm, hi_nm)`：基于已有 `edt_3d_nm` 的物理距离壳层（通用覆盖皮层肌动蛋白、核纤层、线粒体膜旁、突触致密区）。
3. `geom.tube_lumen(mem:Mask; d_range_nm=[40,220], grid_nm=3.0, seeds?:Vec<[f32;3]>)`（**局部一致性硬化版**）：
   - **步骤 1（自由空间 GWN 规范定标）**：在 ~3 nm 粗网格做 **2× 零填充自由空间 Hockney 3D FFT**（依赖 `rustfft` 分轴 1D FFT，远场 `w = 0` 唯一固定规范，彻底消除周期镜像泄漏与 DC 漂移；零填内存显式计入 `check_budget`）。
   - **步骤 2（曲面分量级可靠定向）**：抽取膜面片后，仅对面积跨度 `>= 40 nm` 且二次/柱面鲁棒拟合弧矢高 `>= 2 vox` 的弯曲面片赋予指向曲率中心的内向法向；近平面无曲率竖直墙标为 `Unoriented`（**绝不靠噪声乱猜方向**）。
   - **步骤 3（局部管段一致性验证 + 缺失楔归一 + 双凸窄缝否决）**：
     - 对 GWN 场除以局部缺失楔可恢复法向立体角占比（`±60°` 缺失楔下 `45°–60°` 残壁不再跌出阈值）；
     - 沿无缺失楔 XY 主平面检验对向壁配对 `[d_min, d_max]`：(a) 若两侧定向法向**同号而非相对**，将该对 GWN 贡献清零并标 `Unknown`；(b) 若两侧局部曲率均**背离中间空隙**且正交射线逃逸至低方差空冰（典型两管间的胞外冰缝 `U1`），触发**双凸窄缝否决**强制标 `Outside`；(c) 若两侧皆为无曲率平坦竖直墙且无 U 形端帽（无法区分内外），诚实标 **`Unknown`** 并写入 `diagnostic = "flat_parallel_sheets_ambiguous"`！
   - **步骤 4（单点种子局部消歧）**：用户/Agent 可选传入 `seeds`（如 GUI 在截断管内点 1 下），仅在对应 `Unknown` 连通管段内解除歧义，不影响全卷其他区域。

### 5.3 无极性选择与有界连通传播（消除 Phase 2/3 依赖倒置）
- `fil.measure(FilamentGraph, AnchorRegion)` 计算 `detected_nm, inside_nm, unknown_nm, frac_in, min_surface_nm, either_end_in, both_ends_in, local_nematic_order`（**默认提供无极性 `either_end_in`，仅当轨迹携带显式极性来源时才启用 `start_in`**）。
- **Phase 2 独立交付 `fil.select(table; relation, min_inside_nm, max_unknown_nm, min_len_nm)`**：彻底解除对 Phase 3 `track.filter` 的反向依赖！`Unknown` 体素永不可作传播种子。
- `fil.reach(graph, seed, via=[VerifiedGap], max_hops=1, max_out_nm=200nm)` 仅沿 `VerifiedGap` 做有界 BFS（默认不跨交叉丝与 `JunctionCandidate`），非破坏式输出 `TrackSelection`（未入选轨迹标 `selected=false` 淡显，随时零重算切换）。
- **三界面默认安全**：Desktop UI 提供自然语言条件行（默认关闭）；CLI `--filament-bridge auto|off --filament-anchor none|lumen|shell:0..40nm|mask:p.tif`；MCP L1 默认 `anchor=none` 仅在 `hints[]` 提示。

---

## 6. Pillar 3 — L3 MCP 沙箱公式 DSL、污点溯源与 1.5 GiB 硬预算（硬化版）

### 6.1 强类型 `PortType` / `SlotValue` 与内存紧凑表示
在现有 8 种类型上新增 7 种语义隔离类型（全部遵守 `Arc<T>` 共享与 `check_budget`）：
1. `SourceHandle`（仅文件加载边界签发：`blake3_digest, frame, preproc_ver`）
2. `VerifyField`（**不可伪造物理验证场**：仅由 `fil.evidence` 接收 `SourceHandle`-backed 原始 `Volume` 签发，绑定源摘要与白化参数）
3. `AxisFieldU8`（**136 方向二十面体码本 `u8` 索引**：`189M vox` 仅占 `189 MB`，取代 `2.27 GB` 的 `VectorField3F32`！）
4. `TrackSet`（不可变 `Detected` 轨迹 + `TrackKind` + `ScaleOrigin` + `ParentCoverageLedger` + `EvidenceLineage` + 内容哈希 `TrackSetId`）
5. `FilamentGraph`（`TrackSet` + `BridgeProof[]` + `JunctionRecord[]` + 继承 `EvidenceLineage`）
6. `AnchorRegion`（2-bit 压缩三态体 + 3 nm 粗网格 `coarse_conf`）
7. `TrackTable` & `TrackSelection`（强类型带单位表 + 只读选中集合与理由）

- **端到端污点传播（封闭绕过漏洞）**：任意经 `vol.expr` 派生的体数据打标 `EvidenceLineage::UserDerived`；若被送入 `fil.trace` / `fil.bridge`，污点自动传播至下游 `TrackSet` / `FilamentGraph`；`tmv sta` / `tmv dock` 默认拒绝 `UserDerived` 产物（除非显式传 `--allow-derived` 并写入审计报告）。

### 6.2 冻结原子算子注册表（唯一生产者，无孤儿算子）
```text
// Pillar 0 & 1 细丝原子算子（零歧义唯一生产者）
fil.evidence(vol:Volume; s1_nm, s2_nm, off_rms)             -> (VerifyField, ScoreField, AxisFieldU8)
fil.pyramid_detect(vol:Volume; mode:native|pyramid|hybrid)  -> (TrackSet, VerifyField, AxisFieldU8)
fil.trace(score, ridge, axis:AxisFieldU8, verify, excl?; cfg) -> TrackSet
fil.bridge(tracks:TrackSet, verify:VerifyField; cfg)        -> (FilamentGraph, Json)
fil.junctions(graph:FilamentGraph; cfg)                     -> FilamentGraph
fil.rasterize(graph, sel?:TrackSelection; r_nm, prov)       -> Mask | Labels

// Pillar 2 通用几何与锚定算子（Phase 2 独立可闭环）
geom.region(mask:Mask)                                      -> AnchorRegion
geom.shell(mask:Mask; lo_nm, hi_nm)                         -> AnchorRegion
geom.tube_lumen(mem:Mask; d_range_nm, grid_nm, seeds?)      -> AnchorRegion
fil.measure(graph:FilamentGraph, region:AnchorRegion)       -> TrackTable
fil.select(table:TrackTable; relation, min_in_nm, min_len_nm) -> TrackSelection
fil.reach(graph:FilamentGraph, seed:TrackSelection; via, max_hops, max_out_nm) -> TrackSelection

// Pillar 3 精简安全沙箱公式算子（Phase 3）
vol.expr(inputs:Map<Ident, Vol|Score|Mask>, expr, out_dtype:f32|f16|u8) -> Volume | Mask
vol.as(vol:Volume; kind:score|logodds, range_check)         -> ScoreField | LogOdds
track.filter(table:TrackTable; expr:Bool)                   -> TrackSelection
expr.check(schema, expr)                                    -> Json   // 零数据静态校验
```

### 6.3 MVP 精简安全 DSL 与 1.5 GiB 额外内存硬守卫
```ebnf
expr     = or ;
or       = and ( "||" and )* ;
and      = cmp ( "&&" cmp )* ;
cmp      = sum ( ( "<" | "<=" | ">" | ">=" | "==" | "!=" ) sum )? ;
sum      = prod ( ( "+" | "-" ) prod )* ;
prod     = unary ( ( "*" | "/" ) unary )* ;
unary    = ( "-" | "!" ) unary | atom ;
atom     = NUM UNIT? | "true" | "false" | IDENT | FN "(" arg_list? ")" | "(" expr ")" ;
arg_list = expr ( "," expr )* ;
UNIT     = "nm" | "ang" | "deg" | "rad" | "sd" ;
FN       = "abs" | "min" | "max" | "clamp" | "sqrt" | "smoothstep" | "select" | "safe_div" | "isfinite" ;
```
1. **平铺一阶强单位类型系统（告别 4D 指数向量过度设计）**：
   - 类型枚举 `Type::{Bool, Scalar, LengthNm, AngleRad, ScoreSd}`；`ang -> 0.1 nm`、`deg -> π/180 rad` 静态折叠；**取消 `A`（防变量名冲突）与 `vox` 字面量（防跨采样不可移植配方）**。
   - 算术规则：同量纲加减/比较、`T * Scalar -> T`、`T / Scalar -> T`、`T / T -> Scalar`，其他非法组合静态报 `E_UNIT_MISMATCH { span, expected, actual, hint, available_symbols }`。
2. **硬安全与确定性执行**：源码 `<= 2048 B`、单节点 AST `<= 128`（融合后 `<= 256`）、嵌套 `<= 16`、输入 `<= 8`、无循环/无递归/无 I/O；默认 `nan_policy = error` 在 Rayon 并行下采用**最小线性索引确定性归约**上报首个非法坐标；重放确定性在 `.tmv-meta.json` 中显式限定于 `(backend, operator_version, model_sha256, recipe_blake3)`。
3. **1.5 GiB（`1,610,612,736 B`）额外内存三层硬防线**：
   - **基线契约**：额外峰值内存 = 进程工作集峰值 − 只读输入 `Volume` 常驻字节，逐项计入活槽、输出、线程 scratch 与临时映射页。
   - **防线 1（AST 内联融合）**：Planner 自动把 `out_degree == 1` 的串行 `vol.expr` 链路合并为单一寄存器字节码内核，消灭中间 `758 MB` 槽。
   - **防线 2（Last-Use 原地覆写）**：拓扑序预计算 `last_use_node`；对 `Arc::strong_count == 1` 且类型/尺寸一致的输入 `F32Buf` 原地覆写（额外 `0 B`）。
   - **防线 3（分块流式 Spill / 分配前 `E_BUDGET`）**：菱形扇出或不可融合消费者超出 `1.5 GiB` 时，自动切换 `262,144`-element（1 MB/通道）流式分块读写盘模式（额外驻留 `< 64 MB`）；磁盘不足或不可流式算子超限时**分配前结构化返回 `E_BUDGET { peak_bytes, largest_slots, hint }`**，绝不写半成品或 OOM。

---

## 7. Rust 模块布局与分阶段 MVP 实施路线

### 7.1 模块边界（`src-tauri/src/`）
```text
src-tauri/src/
├── autoseg/
│   ├── mod.rs                # SourceHandle 绑定、ScaleOrigin 路由与 .tracks.json(v2) 写出
│   ├── rods.rs               # 现有经典白化 DoG + 偏轴 RMS + 轨迹追踪（保持回归兼容）
│   ├── filament_net.rs       # 现有 Burn TmvSegNet-F（可选神经/混合后端）
│   ├── pyramid.rs            # [P1B] bin4->bin2 粗先验、并集拆束、ParentCoverageLedger
│   ├── bridge.rs             # [P1A] 冻结 Hermite、保护带、K=64 同隔室 Decoy、池化显著度
│   ├── matching.rs           # [P1A] 确定性 bitmask DP + Edmonds Blossom + 链修剪 + 歧义退避
│   └── lumen.rs              # [P2]  2-bit AnchorRegion、2×零填 Hockney GWN、局部双壁一致与双凸否决
├── pipeline_dag/
│   ├── types.rs              # 新增 7 种强类型 SlotValue、AxisFieldU8、EvidenceLineage
│   ├── planner.rs            # AST 融合 pass、last_use_node、1.5 GiB 精确内存记账与流式调度
│   └── expr/                 # [P3] lexer.rs + parser.rs + typecheck.rs + vm.rs（平铺单位+字节码）
└── contract/
    └── ops.rs                # 冻结 fil.* / geom.* / vol.expr / track.filter / expr.check 注册
```

### 7.2 分阶段实施路线与严谨验收门禁

| 阶段 | 核心交付 | 预计规模 | 不可妥协的量化验收门禁（零空测！） |
|---|---|---|---|
| **Phase 0（立即执行）** | 1. 跑完密度门控局部标注 `TmvSegNet-F` 消融（`M0–M3` PK）；<br>2. 构建**四类对抗验证夹具**：<br>   - **(a) 移植空缺口挑战集**（将 `00012`/`Nav42` 真实断点移植到 `null42`/`null34`、密束空 lane 与亮端空心体，**`>= 300` 独立缺口**以支持 95% 二项上界 `<= 1%`）；<br>   - **(b) 人工敲除召回集**（真实连续丝抹掉 `10–40 nm` 按 `d` 分层）；<br>   - **(c) 包络移植 Null**（真实 `Nav42 Env_L0/Dir_L0` 套在 `null42` 与单丝合成体）；<br>   - **(d) 膜对抗四件套**（`Nav34` 法向翻转、Z 裁切、远处加无关膜、90° 旋转）。 | Python + Rust 测试夹具 (~400 LoC) | 全部 4 类夹具基线固化并入版本化验证报告；确定默认检测引擎胜者（经典 vs 混合）。 |
| **Phase 1A（MVP 核心：L1 断口补全）** | `bridge.rs` + `matching.rs` + `FilamentGraph` + `JunctionRecord` + `.tracks.json(v2)` + `PointProv` 隔离（基于 `Native` 轨迹）。 | ~1,400 LoC | 1. `>= 300` 移植空缺口（含密束空 lane）**实测误桥率 `<= 1.0%`**；<br>2. 人工敲除 `12–35 nm` 真缺口按 `d` 分层召回达标且 `ShortGapUntested` 与 `Undetermined` 如实分报；<br>3. `DS-10002 Run 00012` 严格单次最终盲测验证非回归 + 桥精度人工盲审达标；<br>4. `tmv dock` / `tmv sta` 单元测试确认默认 100% 跳过 `VerifiedBridge`。 |
| **Phase 1B（Pillar 0 金字塔拆束）** | `pyramid.rs`：`bin4 -> bin2` 粗先验 + 并集拆束 + `ParentCoverageLedger` + `TrackKind::UnresolvedBundle` 隔离 + 偏心坐标往返测试。 | ~850 LoC | 1. 包络移植 Null（`Nav42 Env_L0` 套 `null42` + 单丝合成体）**假子丝 = 0**；<br>2. `Nav42` 10 nm 微绒毛束拆出更多清晰单丝且无双计、无 `70°` 交叉丝丢失；<br>3. 偏离原点细丝跨层坐标往返误差 `< 1e-4 nm`。 |
| **Phase 2（L2 三态通用锚定）** | `lumen.rs` + `geom.region` / `geom.shell` / `geom.tube_lumen` + `fil.measure` / `fil.select` / `fil.reach` + UI/CLI/MCP 接入。 | ~1,500 LoC | 1. `Nav34` 锚定后右侧非连通胞质杂丝下降 `>= 85%`，已确认微绒毛轴内丝与根部保留 `>= 90%`，**胞外冰缝 `U1 = 0`**；<br>2. 通过膜对抗四件套（法向翻转/Z 裁切/无关膜/旋转不翻判）；<br>3. 默认 `anchor=none` 时 `DS-10002` 与 Phase 1 逐位一致；`TS_041_B` 膜回归 `SD@2nm >= 0.543`。 |
| **Phase 3（L3 MCP 沙箱公式与批处理）** | `pipeline_dag/expr/` + AST 融合/原地写/流式 Spill + `EvidenceLineage` 污点 + `fil.*`/`geom.*` 注册 + 100 体 recipe 重放 + fuzz/安全单测 + 重新生成 `docs/mcp.md`。 | ~1,600 LoC | 1. 固定主机（M1 Max / Linux CUDA / CPU）分报冷读与已驻留：已驻留 33M 体 10 节点公式 p95 `< 0.3 s`；189M 体链式+菱形扇出额外峰值 RAM 严格 **`< 1.5 GiB`**（或流式 spill 无 OOM / 分配前报 `E_BUDGET`）；<br>2. 100 体同 recipe 重放 `(backend, version)` 下确定性一致；错单位/NaN/污点/超限单测 100% PASS。 |
| **Phase 4（实验扩展，按需开启）** | `bin1` 壳层残差（`FineLinearCandidate`，需先过 `null_bin1` + 膜旁瓣 null = 0）+ `geom.section_lumen` 交互椭圆精修 + `track.expr`。 | ~900 LoC | 严格以 `null_bin1 = 0` 与分辨率门控为发布前置。 |

---

## 8. 发布红线（Ship Criteria）
1. **科学诚实压倒视觉美观**：新增桥的盲审精确率、空缺口/密束空 lane 误连率 `<= 1%`、以及胞外冰缝 `U1 = 0` 是硬门禁；补长了多少纳米或 3D 图是否更整齐**不能**替代负控检验。若任一自动模块未过门，系统必须保持默认关闭并只输出可审计的虚线候选与 `Unknown` 区域。
2. **全量回归与文档同步**：每次代码合入必须通过 `--release` 全套单元测试、`cargo check --features pro --lib` 以及 `docs/mcp.md` 自动同步。
