# Stage 4 终版硬化工程规范：`04_final_design.md`

> **主题**：True Multi-Volume (`bin4 + bin2 + bin1`) OctaWedge → AutoSeg Cascading Inheritance Pyramid  
> **状态**：**APPROVED FOR IMPLEMENTATION**（已完整闭环三方 Stage 3 盲态评审 [Party A](03_review_party_a.md) / [Party B `claude-fable-5-2`](03_review_claude.md) / [Party C `gpt-6.2-astra`](03_review_codex.md) 的全部 `BLOCKER` 与 `MAJOR` 缺陷）  
> **基线提交**：`/Users/haoli/leehow/tifview/.claude/worktrees/agy-wedge-quality` (`0f40695`)

---

## 1. 评审闭环矩阵（Review Closure Matrix — 100% Blocker & Major Coverage）

| 评审来源 | 编号 | 核心问题摘要 | 处置状态 | 终版规范精确修复 |
|---|---|---|---|---|
| **A-B1 / B-B1 / C-B3** | **CR-1 (BLOCKER)** | 膜两步左折叠误把同在 10 Å 网格的 `bin2` 降格为粗层，导致噪 `bin1 rawHF` 砍掉高置信 `bin2` 侧壁；`prov` 不可三线性插值 | **Accepted & Fixed** | 在 `W`（10 Å）上 `L2 (bin2)` 与 `L1 (bin1)` 为**同尺度对等高分辨观测**，先构造间隙保护并集 `F_hi`（`bin1` 绝不因无信号删除 `bin2` 实测壁，仅实测 cleft 可否决），再用**唯一真粗层 `L4 (15.25 Å)`** 执行**单次**脊面折叠 `fuse(F_hi, L4, prov_in)`；`prov` 严格离散最近邻赋值（§3.3） |
| **A-B2 / B-B3 / C-B1** | **CR-2 (BLOCKER)** | `bin_rel`（相对倍率）、绝对 bin 与算法层混用；`bin2` 目标的 `×2` 实为 `bin4`；递归 `depth` 反序且 `pa/pb` 在 `fill_one` 被消费前需发射 | **Accepted & Fixed** | 消费端槽位严格按 **物理间距 + `ScaleRoute`** 定义：`Coarse ∈ (11.5, 18.0] Å`、`Mid ∈ (6.0, 11.5] Å`、`Fine ≤ 6.0 Å`（超出范围不入栈）；生产端显式传 `rel_factor: u8`（首层 2、逐层 ×2），落盘命名 `x{rel}_{flavor}.mrc`，在每层 `apply_coarse` / `apply_physical_collect` 返回前、父级消费前发射（§3.1–3.2） |
| **B-M4 / C-B2** | **CR-3 (BLOCKER)** | 合法域判据 `u_s ∈ [0, N_s - 1]` 错误截掉完美对齐时六个边界半体素壳（如 `i=0, k=2 ⇒ u=-0.25`） | **Accepted & Fixed** | 合法域修正为**面坐标 `0.0 ≤ u_s + 0.5 < N_s`**（即 `u_s ∈ [-0.5, N_s - 0.5)`），域内三线性插值在 `[0, N_s - 1]` 钳位，域外返回 `None`；单测覆盖奇尺寸端面、实裁块与 Å↔nm 写回（§3.2） |
| **B-B2 / C-B4** | **CR-4 (BLOCKER)** | 公开 `--pyramid-gate off` 可让移植 `bin2` 绕过 L0 trunk 检验直接输出 85 条假 `Native` 单丝；Arm 6b 平移真实 `bin1` 的验收判据混淆 | **Accepted & Fixed** | **正式移除生产 CLI 的 `--pyramid-gate off`**（门禁常开不可绕过；消融诊断统一由 `tmv pyramid check` 打印门前原始分数）；Arm 6b 明确拆分为：① 噪声/相位随机目标 ⇒ 外源贡献=0 且总输出=0 FP；② 固定 FOV 错移真实目标 ⇒ 外源贡献=0 且输出等价于同目标单文件基线；L0 与 L1 层级纵深复现检验均用 `≥16` decoy 秩检验（§3.2, §3.4） |
| **B-B4 / C-B6** | **CR-5 (BLOCKER)** | “零双轨”若让全 `Synth` 改走新折叠/去膨胀会漂移 Arm 1–4 基线；膜阶段直接提交 TIFF 破坏与丝/囊泡的统一标签合成顺序 | **Accepted & Fixed** | **单文件严格零漂移契约**：当所有外部槽位均为 `Synth` 时，100% 走既有 `segment_volume_with_provenance` 算子与阈值（Arm 1–4 逐位/IoU≥0.999 复现 `Nav42 bin2` 90 轨 / 2.21M 膜体素）；多体积路径保留紧凑膜掩膜 + 离散 `prov`，待囊泡/细丝/颗粒全部完成后统一合成 `.labels.tif`（§2.1, §3.3） |
| **B-B5** | **CR-6 (BLOCKER)** | 等 FOV（≤1.5 vox）与严格子 ROI（<0.92）存在无人区；薄 lamella（122 nm）被 `≥2×64 nm` Z 分带误拒；95% 包含率与部分覆盖矛盾 | **Accepted & Fixed** | 改为**确定性假设枚举 + 过门验证**（`{Manifest, Asserted, Header, 角对齐, 中心对齐}`，仅当无固定假设通过且严格包含时才启用 `Searched`）；Z 分带改为重叠厚度二等分（块最小 `32 nm`）；G2 重叠下限调整为 `≥60%` 并如实记录 `coverageFrac`（§3.2） |
| **C-B5 / B-M12 / A-M5** | **CR-7 (BLOCKER)** | 入口全量加载 + `48+24` 层 `1024²` slab 实占 `288 MB/场`（算错 `<120 MB`）；`memmap2` 在 FUSE/SMB 易 `SIGBUS`；无压缩 `membrane_prov.tif` 达 512 MB | **Accepted & Fixed** | 统一 `SlabSource` 抽象（默认安全 `pread` 按箱/块读标准 LE mode-2 XYZ MRC，无 `SIGBUS` 风险；其余格式/小体回退内存）；`bin1` 精修改用 **XY 瓦片（`512×512×32` + halo 8，单块仅 ~48 MB）** 并限流并发数；`<labels>.membrane_prov.tif` 强制 Deflate/LZW 压缩（~3 MB）且仅多体积模式写出；写明逐阶段同时存活缓冲预算表（§3.3） |
| **B-M1 / C-M2** | **CR-8 (MAJOR)** | `FullPair` 公开字段未实现编译期隔离；父层 `f_cut ≤ 0` 跳过子层重放未显式记录 | **Accepted & Fixed** | 移入独立子模块 `wedge/pyramid_export.rs`，`FullPair` 字段全部私有，仅全数据入口签发；manifest 明确区分 `emitted`、`abstained` 与 `notReplayedAncestorAbstained`（§3.1） |
| **A-M1 / B-M6 / C-M3** | **CR-9 (MAJOR)** | `LogitVol` `i8` 在 ±8 饱和形成平顶且损失近 0 符号精度 | **Accepted & Fixed** | `W ≤ 120M` 体素（含所有 `bin1` ROI，~118 MB）直接用 **`f32`**；仅 `W > 120M`（如全 `bin2` 335M）采用 **`i16`（步长 `1/256`，范围 `±128`，670 MB，零平顶饱和、零导数台阶）**（§3.3） |
| **A-M3 / B-M5 / C-M3** | **CR-10 (MAJOR)** | `CoarseOnly` Z-cap `≥2000 nm²` 误杀小囊泡，且无距离上限易被水平碳/冰污染层淹没；囊泡闭合比例误判小缺口大膜 | **Accepted & Fixed** | 改相对与拓扑双判据：距已验证边缘测地距离 `≤ 40 nm`、盖面积 `≤ 0.35 × 相连已验证面积`（且相连面积 `≥ 500 nm²`）、盖外边界 `≥ 50%` 接触已验证膜壁、固定 5 nm 厚度；囊泡在含/去 `CoarseOnly` 掩膜上双判闭合，仅靠加盖才封闭者一律标 `closedByCoarseOnly = true`（§3.3） |
| **A-M4 / B-M2 / B-M3 / C-M1** | **CR-11 (MAJOR)** | 搜索抽稀层 σ 错用未抽稀间距；平移 decoy 在周期微绒毛上虚高 MAD；3D 梯度在 Z 失楔误拒原始 WBP；固定模式无法吸收 Fourier-crop 半体素偏置 | **Accepted & Fixed** | 抽稀层 DoG σ 严格按抽稀后间距计算；**G3 零分布改用相位随机化目标代理体**（不受微绒毛周期自相关干扰！）；**裁剪高冗余的 3D 梯度相关与 G7 重复搜索**；固定模式允许在验证通过后用 G4 中位残差做有界 `|δ| < 0.5 vox` 亚体素微调；吸附集合覆盖 `{n/k} ∪ {n/k + (k-1)/(2k)}`（容差 `0.06`）（§3.2） |
| **A-M2 / B-M9 / C-M5** | **CR-12 (MAJOR)** | `L2 unguided` 全域盲扫 537M 体素超 1.5× 耗时且按瓦片数做 Bonferroni 统计错误 | **Accepted & Fixed** | **Phase 2 MVP** 中 `L2` 专注多连通子盒引导劈分（`FineResidual/guidedSplit`）+ L1 亚阈值稀疏候选触发子盒（总预算封顶 `≤ 64M` 体素，按整卷相位随机化最大统计量校准阈值，耗时 `< 25 s`）；全图无锚点扫瞄与膜 `FineAdded` 移入可选开关（Phase 3 独立消融）（§3.4） |
| **B-M7 / B-M8 / C-m1** | **CR-13 (MAJOR)** | Sink 在训练期内存峰值做大体积全局 FFT Self-Wiener；64 切片指纹在全 `bin1` 上要读 2.4 GB；旧 `<run_id>` 目录无 GC | **Accepted & Fixed** | `PyramidSink` 在训练期间只流式写出原始均值/暂存半图，**待训练释放网络与全尺寸 `va/vb` 缓冲后再对小体积粗层做 Self-Wiener**；快速指纹改为 **`blake3(file_len || 1024B_header || 64 × 64 KiB strided blocks)`**（固定上限 4 MiB I/O）；manifest 原子提交后立即 GC 未引用旧 `<run_id>` 目录，启动清扫 `.tmp_*`（§3.1） |
| **B-M10 / B-M11 / C-M4** | **CR-14 (MAJOR)** | 缺三尺度同源噪声空模型（Arm 6c）；`bin2` 确认丝在噪 `bin1` 下归属与 `dock/sta` 资格未定 | **Accepted & Fixed** | 增补 **Arm 6c-coherent（同源分箱噪声）与 Arm 6c-independent（独立三层噪声）**；配准通过的 `bin2` 高置信丝保留 `SingleFilament` + `verifiedOnBin = 2`（不因 `bin1` 单体素低 SNR 删除），同时按弧段记录 `targetVerifiedZ` 与 `positionSigmaNm`，`tmv dock`/`tmv sta` 支持按 `verifiedOnBin` / `targetVerifiedZ` 过滤；居中吸附用沿弧长平滑偏移曲线而非逐点追噪（§3.4, §5） |
| **A-裁剪 / B-裁剪 / C-裁剪** | **CR-15 (Scope Cut)** | 裁剪过度设计：`BlockTrustMap`、G4 梯度向量、G7 重复搜索、G5 自动反极性、`3_clean` 启发式 stem 盲扫、双份冗余 manifest、重叠 CLI flags | **Accepted & Cut** | 全部砍除或精简为清晰单接口：整层接受/拒绝（砍 `BlockTrustMap`）；极性反相默认**拒绝并报 `PolarityInverted`**（用户显式 `--bright-density` 或翻转输入解决）；发现仅限 `Explicit > 单份 .pyramid.json (targets[]) > .tomo.json`；CLI 合并为 `--pyramid-volumes <path[@x,y,z][:pixelA]>`（可重复）+ `--no-auto-pyramid-volumes` + `--require-pyramid-volumes` + `tmv pyramid check`（§2.2, §4） |

---

## 2. 终版系统架构（Hardened Architecture）

### 2.1 三大核心不变量
1. **单文件绝对零回归（Single-File Bit/Metric Invariance）**：当不存在外部通过门禁的伴生体积（所有粗槽均为 `Synth`，包括 Arm 1–4 与全部现有用户调用）时，直接执行现有单文件 `sheets` + `rods` 路径，确保 `Nav42 bin2`（90 轨 / 2.21M 膜体素）与所有既有单测零漂移。
2. **物理尺度槽位统一路由（Physical Spacing Slots aligned with `ScaleRoute`）**：
   - `Coarse` 槽：物理间距 `(11.5, 18.0] Å/px`（如 `bin4 ≈ 15.25 Å/px`）
   - `Mid` 槽：物理间距 `(6.0, 11.5] Å/px`（如 `bin2 ≈ 7.63 Å/px`）
   - `Fine` 槽：物理间距 `≤ 6.0 Å/px`（如 `bin1 ≈ 3.81 Å/px`）
   - 目标体根据自身物理间距自动落位，超出 `(1.5, 18.0]`（例如 `bin8 = 30.5 Å/px`）的粗输出不进入分割栈：
     - 目标在 `Coarse`：仅运行单层原生；
     - 目标在 `Mid`（如 `bin2`）：执行表 `[L0=Coarse(Ext|Synth), L1=Target(Mid)]`；
     - 目标在 `Fine`（如 `bin1`）：执行表 `[L0=Coarse(Ext|Synth), L1=Mid(Ext|Synth), L2=Target(Fine)]`。
3. **几何假设跨层、证据本级决断**：配准层唯一几何输出是重定标到目标世界系的 `VolumeAffine`；粗层只传递世界坐标下的膜脊面 / `CoarseOnly` 顶盖与细丝 `coarse_trunks`；所有存在性判定、缝隙保护与单丝计数都绑定清晰可追溯的 `verifiedOnBin` / `membrane_prov`。

### 2.2 精简端到端流水线

```text
[OctaWedge: wedge.rs + wedge/pyramid_export.rs + tomo/pipeline.rs + examples/wedge_d1.rs]
  FullHalves (private module token, compile-time Check-safe!)
   ├─ No Check: train_pyramid_coarse(rel_factor=2, 4...) -> emit FullPair before fill_one
   └─ Check:    train(NullSink) -> L6703 apply_physical_collect(rel_factor=2, 4...) -> emit FullPair
  After training drops net/va/vb:
   └─ compute Self-Wiener (default) or rawHF -> atomic dir:
      3_clean/<stem>_<sfx>_wedge.pyramid/<run_id>/x{2,4}_{wiener|rawHF}.mrc
      + single atomic manifest: 3_clean/<stem>_<sfx>_wedge.pyramid.json (targets: [raw, wiener])
      + GC stale <run_id> dirs + Tomogram.pyramid_manifest

[Resolver & Firewall: autoseg/scale_stack.rs + autoseg/register.rs]
  Discovery per physical slot (Coarse, Mid):
    Explicit (--pyramid-volumes) > .pyramid.json (targets[] fp match) > <stem>.tomo.json
  Geometry:
    1. Enumerate fixed hypotheses {Manifest, Asserted, Header, CornerAlign, CenterAlign} -> verify G1–G6
    2. Only if none pass AND strict containment (origin missing/zero) -> Masked Valid Linear ZNCC search
  Mandatory Gates G1–G6 (ALWAYS ON; no public gate-off!):
    G1 spacing ≤1% | G2 overlap ≥60% | G3 global ZNCC + phase-randomized null Z ≥ 8 + peak Fisher-z
    G4 block voting (≥8 textured blocks, ≥32nm Z-halves, ≥65% agree, |med δ|≤0.5)
    G5 polarity match (reject PolarityInverted) | G6 fast 4 MiB blake3 fingerprint

[Membranes: membrane/mod.rs + autoseg/sheets.rs]  (when ≥1 External companion accepted)
  Canonical 10 Å Working Grid W (f32 if ≤120M vox else i16 step 1/256):
    1. Disable TmvSegNet-M internal coarse pass when External Coarse exists!
    2. Peer high-res base F_hi on W: L2(bin2 External) + L1(bin1 Target) cleft-safe union (L1 never drops prov=2!)
    3. Single ridge fold: fuse_coarse_pyramid_ridge(F_hi, L4, prov) -> (LogitVol, ProvVol)
    4. Hardened CoarseOnly Z-cap (|nz|≥cos35°, geodesic ≤40nm, area ≤0.35×attached, rim ≥50%, fixed 5nm)
    5. Global geodesic + 26-CC on W -> XY-tiled (512²×32) bin1 ±3nm narrow-band edge sharpening
    6. Keep compact mask + discrete prov (CoarseOnly EXCLUDED from rod exclusion mask!)

[Filaments: autoseg/rods.rs + autoseg/pyramid.rs]
  L0 (Coarse External|Synth, cropped to target+pad) -> classical_v5 -> coarse_trunks
     + Level-level replication check (≥16 lateral decoys, aggregate pass or demote slot!)
  L1 (Mid External|Synth, cropped to target+pad) -> 136° Native (70° branches!) + Env_L0 split
  L2 (Target Fine bin1, clustered multi-box sub-ROIs ≤64M/box):
     (a) FineResidual/guidedSplit (DoG 1.5/2.6nm, sep_r=5.0, claim_r=5.4) + cross-box 5nm dedup
     (b) L1 sub-threshold sparse candidate sub-ROIs (capped ≤64M total, calibrated threshold)
     (c) Smooth centerline bin1 ridge refinement (≤1.5nm) + per-span targetVerifiedZ (ID preserved!)
  4 nm ParentCoverageLedger -> SingleFilament vs UnresolvedBundle -> unified final .labels.tif write
```

---

## 3. 核心组件精确契约

### 3.1 Producer：`src-tauri/src/wedge/pyramid_export.rs` & `wedge.rs`

#### 编译期防 `Check` 泄漏与延迟 Self-Wiener（关闭 CR-2, CR-8, CR-13）
- 新增子模块 `src-tauri/src/wedge/pyramid_export.rs`：
  - `pub struct FullPair<'a> { even: &'a [f32], odd: &'a [f32] }` — 字段私有，唯一构造函数 `pub(in crate::wedge) fn from_full_halves(...)` 仅由无 `Check` 分支和 `apply_physical_collect` 持有。
  - `pub enum EmitPyramid { Wiener, RawHf, Off }`（默认 `EmitPyramid::Wiener`；`Both` 延后至后续按需开启）。
  - `pub struct ExportedLevelRecord { pub rel_factor: u8, pub dims: [usize; 3], pub f_cut_train: f32, pub status: ExportStatus }`，其中 `ExportStatus = Emitted { path, flavor, fsc0143_a, fp } | Abstained | NotReplayedAncestorAbstained`。
- **递归倍率传递与发射时机**：
  - `train_pyramid_coarse` 与 `CoarseHierarchy::apply_physical_collect` 显式增加 `rel_factor: u8`（入口 `2`，每次递归 `rel_factor * 2`）。
  - 在每层算完 `[ca_out, cb_out]` 与 `eff_known` 后、返回给父层（父层 `fill_one` 消费）之前：
    - 若 `eff_known <= 0.0`：记录 `ExportStatus::Abstained`，不落盘；
    - 若 `eff_known > 0.0` 且处于全数据路径：若 `emit == RawHf`，流式写 `0.5*(ca+cb)` 到临时 MRC；若 `emit == Wiener` 且体素数 `≤ 64M`（如 `512×512×256` ROI 仅 256 MB）直接就地计算 Self-Wiener 写盘；若体素数 `> 64M`（如全 `bin1` 的 `bin2` 层 2.81 GiB），先将 `[ca_out, cb_out]` 暂存 `bigbuf` 临时文件，**待 `train_halves_and_apply_full` 释放主训练网络和 `va/vb` 后再逐层运行 Self-Wiener 写盘**，彻底避免峰值 RAM 叠加！
- **单份 Manifest 绑定双目标 + 原子提交 + GC**：
  - 统一写一份 `<stem>_<sfx>_wedge.pyramid.json`（schema `tmv.pyramid/1`），内部包含：
    ```json
    {
      "schema": "tmv.pyramid/1",
      "runId": "20261211T151000Z_a1b2c3",
      "targets": [
        { "path": "Nav42_b1_wedge.mrc", "flavor": "rawHF", "dims": [1024,1024,512], "spacingA": [3.813,3.813,3.813], "originA": [0,0,0], "fp": "blake3:..." },
        { "path": "Nav42_b1_wedge_wiener.mrc", "flavor": "wiener", "dims": [1024,1024,512], "spacingA": [3.813,3.813,3.813], "originA": [0,0,0], "fp": "blake3:..." }
      ],
      "checkActive": true,
      "exportedFrom": "apply_physical_full",
      "levels": [
        { "relFactor": 2, "path": "Nav42_b1_wedge.pyramid/20261211T151000Z_a1b2c3/x2_wiener.mrc", "flavor": "wiener", "dims": [512,512,256], "spacingA": [7.626,7.626,7.626], "originA": [0,0,0], "fCutTrain": 0.312, "status": "emitted", "fp": "blake3:..." },
        { "relFactor": 4, "path": "Nav42_b1_wedge.pyramid/20261211T151000Z_a1b2c3/x4_wiener.mrc", "flavor": "wiener", "dims": [256,256,128], "spacingA": [15.252,15.252,15.252], "originA": [0,0,0], "fCutTrain": 0.405, "status": "emitted", "fp": "blake3:..." }
      ]
    }
    ```
  - 解析器给定 `foo_wedge_wiener.mrc` 时，先查 `<stem_without_wiener>.pyramid.json` 再查 `<target>.pyramid.json`，校验 `targets[]` 中匹配 `path` 的 `fp`（固定 4 MiB 抽样 `blake3`：`file_len_le64 || 1024B_header || 64 × 64 KiB` 等距块，`< 5 ms`）。
  - 所有 MRC 先落同卷 `.tmp_<runId>/` → `rename` 至 `<runId>/` → 写 `pyramid.json.tmp` → `rename` 提交；提交后自动清理该 `.pyramid/` 下非当前 `<runId>` 的旧目录，启动时清扫遗留 `.tmp_*`。
  - `examples/wedge_d1.rs` 与 `pipeline.rs::wedge` 共用同一导出函数，确保 Colab L4 批跑同样生成标准金字塔！

---

### 3.2 发现、精确面坐标与配准防火墙：`autoseg/scale_stack.rs` & `autoseg/register.rs`

#### 精确面坐标域契约（关闭 CR-3）
```rust
/// Exact continuous coarse voxel coordinate for fine voxel index `i` (half-voxel center convention).
/// Valid domain is face-coordinate `0.0 <= u + 0.5 < n_coarse as f64` (i.e. `u in [-0.5, n_coarse - 0.5)`).
/// Inside the valid domain, trilinear sampling clamps `u` to `[0.0, (n_coarse - 1) as f64]`;
/// outside the valid domain (e.g. odd-dimension truncated tail voxel), returns `None`.
#[inline]
pub fn fine_to_coarse_coord(
    i: f64,
    origin_f: f64,
    spacing_f: f64,
    origin_c_aligned: f64,
    spacing_c: f64,
    n_coarse: usize,
) -> Option<f64> {
    let world = origin_f + (i + 0.5) * spacing_f;
    let q = (world - origin_c_aligned) / spacing_c; // face coordinate in [0, n_coarse)
    if q < 0.0 || q >= n_coarse as f64 {
        return None;
    }
    Some((q - 0.5).clamp(0.0, (n_coarse.saturating_sub(1)) as f64))
}
```
- 验证：`k=2, n_f=5, n_c=2, o_f=o_c=0` 时，`i=0..3` 的面坐标 `q = 0.25, 0.75, 1.25, 1.75 ∈ [0, 2)` 全部合法（仅 `i=4` 得 `q=2.25` 返回 `None`）；`Nav42` `bin1` 索引 `0` 精确映到 `bin2` 面坐标 `256.25`（中心坐标 `255.75`）！

#### 发现与几何假设枚举（关闭 CR-6, CR-11, CR-15）
- 发现优先级（每物理槽独立解析，砍掉脆弱 `3_clean` 文件名盲扫）：
  1. `Explicit`（`--pyramid-volumes <path[@x,y,z][:pixelA]>`，重复指定同物理槽报错，校验失败不静默换文件）
  2. `<target>` 对应 `.pyramid.json`（校验 G6 指纹）
  3. 项目 `<stem>.tomo.json` 中同 `Dataset`、`kind == "wedge"`、`phase_flipped` 一致的条目（优先同 `wiener`/`raw` 变体）
- 几何解析两阶段：
  1. **固定假设枚举验证（绝不盲搜等 FOV 错移！）**：按序构造候选偏移 `{Manifest(0), Asserted(user_off), Header(origin_diff), CornerAlign(0), CenterAlign((N_c - N_t/k)/2)}`（仅当 `origin` 缺失且尺寸不完全相等时测试 `CornerAlign` 与 `CenterAlign`；等 FOV 仅测 `0`！），逐个运行 G1–G6 验证，唯一通过者胜出；通过后允许用 G4 块中位残差做有界 `|δ| < 0.5 vox` 亚体素微调（吸收 Fourier-crop 半体素偏置）。
  2. **未知子 ROI 搜索（`Searched`）**：仅当固定假设均未通过 **且** 至少一轴满足严格包含（$N_t s_t < 0.95 N_c s_c$，其余轴 $\le N_c s_c + 1.5 s_c$）时启用：
     - 将目标流式降采样到伴生网格得代理体 `P`，两者再同步 `box_bin` 抽稀 $m$ 倍使伴生长边 $\le 256$；
     - 在**抽稀网格间距 $s_{\text{dec}} = m \cdot s_c$** 下做带通 `DoG(σ_1 = 1.2 s_dec, σ_2 = 4.0 s_dec)` + `4.5*tanh(z/4.5)`；
     - 计算 **Masked Valid Linear ZNCC**（零填充 FFT 分子 + 滑动局部方差，仅枚举目标完全落在伴生内的合法位移）；
     - 取相距 $\ge 8$ 抽稀体素的前 4 峰，要求主峰与次峰满足 **Fisher-z 显著差**（$\Delta z_F = \operatorname{atanh}(r_1) - \operatorname{atanh}(r_2) \ge 0.08$ 且 $r_1 - r_2 \ge 0.06$）；
     - 回到伴生原生分辨率，在 `±(m+2)` 内以 8 个高纹理 64³ 搜索块做直接 ZNCC 精搜 + 三点抛物线亚体素拟合，距 `{n/k} ∪ {n/k + (k-1)/(2k)}` 容差 `≤ 0.06` 时吸附。

#### 强制安全门禁 `G1–G6`（常开不可绕过；关闭 CR-4, CR-6, CR-11, CR-15）
- **G1（尺度标定）**：逐轴 $|s_c / (k \cdot s_t) - 1| \le 0.01$；`spacing_calibrated == true`（支持 CLI `:pixelA` 覆盖）。
- **G2（有效重叠）**：目标物理盒落在伴生域内的覆盖率 `coverageFrac ≥ 0.60`（全 FOV/标准子 ROI 通常 `≥ 0.98`）。
- **G3（全局带通 ZNCC + 相位随机化零分布）**：在伴生原生间距共同重叠区（留出与搜索块空间不重叠的验证子集）上计算带通 ZNCC `r_global`；用目标代理体的 **8 次 3D 相位随机化零分布**（保持精确功率谱但打乱全部空间相位，彻底免疫微绒毛周期自相关！）估计 null 均值 $\mu_0$ 与标准差 $\sigma_0$：
  - 要求 $r_{\text{global}} \ge 0.15$ 且 $Z_{\text{phase}} = (r_{\text{global}} - \mu_0) / \max(\sigma_0, 0.01) \ge 8.0$。
- **G4（空间分块投票，兼容薄 lamella）**：按重叠厚度二等分 Z 分带，切分为边长 `clamp(64 nm, 32 nm, thickness/2)` 的验证块；剔除低纹理块（方差 $< 0.25\times$ 中位方差）后要求信息块 $\ge 8$ 个，其中 $\ge 65\%$ 块在 `±3 vox` 局部微搜下满足峰值残差 $\|\delta\|_\infty \le 1$ 且块 ZNCC $\ge 0.10$，且全局中位残差 $\|\text{med}\,\delta\|_\infty \le 0.5$。
- **G5（极性检查）**：若 $r_{\text{global}} \le -0.15$（其他项以反号通过），**MVP 直接拒绝并报 `RejectedReason::PolarityInverted`**（明确提示用户检查反相或 `--bright-density`，避免静默翻转引入假设检验翻倍）。
- **G6（防陈旧指纹）**：Manifest 路径下校验目标与伴生 4 MiB `blake3` 指纹一致。

---

### 3.3 膜与囊泡多体积融合：`membrane/mod.rs` & `autoseg/sheets.rs`（关闭 CR-1, CR-5, CR-7, CR-9, CR-10）

#### 内存预算与 `SlabSource` 契约
- 引入 `SlabSource` 枚举：
  - `PreadMrcF32 { path, dims, data_offset, ... }`：针对体素数 `> 128M`（`> 512 MiB`）的标准 little-endian XYZ MRC Mode 2 文件，直接用安全 `pread` 按箱/Z-slab 读取（零 `memmap2` `SIGBUS` 风险！不污染 RSS！）。
  - `InMemory(Arc<Vec<f32>>)`：小体、TIFF 或非标准 MRC 沿用现有高速内存路径。
- **峰值内存预算表（`Nav42` 三体积 ROI `1024×1024×512` `bin1`）**：
  - 阶段 1（配准 + `W` 降采样）：代理体 `512×512×256`（256 MB）+ `W` 降采样缓冲（118 MB）→ **峰值 < 1.5 GiB**。
  - 阶段 2（10 Å `W` 网格推理 + 融合）：`L1`/`L2`/`L4` 在 `W`（`390×390×195`）上用 `f32`（每场 118 MB，同时存活最多 2 场 + `prov` 30 MB + `comp_id` 118 MB + U-Net 推理工作区 ~1.2 GiB）→ **峰值 < 2.2 GiB**（整幅 `bin2` `335M` 时切换 `i16` 定点步长 `1/256` 670 MB/场，总计 `< 5 GiB`）。
  - 阶段 3（`bin1` XY-tile 窄带收边）：`512×512×32` + halo 8 瓦片（单块 `f32` 仅 ~48 MB，并发度限 4 线程 = 200 MB）→ 写入紧凑位/压缩膜掩膜（`bool` 512 MB 或 bitset 64 MB）与离散 `prov` → **总进程峰值 RSS 目标 `< 6 GiB`、硬限 `< 12 GiB`**！

#### 精确融合与 `Prov` 状态转移表
1. **单文件零漂移**：若 `ScaleStack` 中 `Coarse` 与 `Mid` 均为 `Synth`，直接调用原 `sheets::detect_membranes`（零改动）。
2. **多体积路径**：抽出 `membrane::infer_logits_on_grid(dev, net, vol, dims, apix_a, target_grid_dims, pass, cancel)`（不跑内部合成 coarse pass、不做全分辨率上采样！）：
   - 对有效外部 `Coarse`（`bin4` @ 15.25 Å）原生推理后经 `aligned_affine` 重采样至 `W` → `L4`；
   - 对有效外部 `Mid`（`bin2` @ 7.63 Å）裁目标重叠盒并降采样至 `W` 推理 → `L2`；
   - 对目标 `Fine`（`bin1` @ 3.81 Å）流式降采样至 `W` 推理 → `L1`；
   - 各层分别执行独立可信度检验（`frac ∈ [0.0003, 0.35]` & Hessian 片状度比 `≥ 1.05`；不通过者退出）。
3. **步骤 A（同网格高分辨对等底座 `F_hi`，仅当 `L2` 与 `L1` 均在 `W` 上有效时）**：
   - `L1(v) > 0.0` ⇒ `F_hi(v) = L1(v).max(L2(v))`, `prov(v) = 1 (bin1Verified)`；
   - `L1(v) ≤ 0.0 && L2(v) > 0.0 && !is_cleft_sandwiched(L1, v)` ⇒ `F_hi(v) = L2(v)`, `prov(v) = 2 (bin2Verified)`（**100% 保护 `bin2` 高信噪比清晰侧壁不被噪 `bin1` 误删！**）；
   - `L1(v) ≤ 0.0 && L2(v) > 0.0 && is_cleft_sandwiched(L1, v)` ⇒ `F_hi(v) = L1(v)`, `prov(v) = 0`（`bin1` 实测间隙硬否决！）；
   - 其余 `F_hi(v) = L1(v).max(L2(v))`, `prov(v) = 0`。
   - 若无外部 `Mid`（目标为 `bin2` 或 `Mid=Synth`），直接 `F_hi = L_target`，正值标 `prov = target_bin`（`1` 或 `2`）。
4. **步骤 B（唯一真粗层 `L4` 单次脊面折叠到 `F_hi`）**：
   - 调用升级版 `fuse_coarse_pyramid_ridge_with_prov(&F_hi, &L4, &prov_in, W_dims, 10.0)`：
     - 仅 `L4(v) ≥ +1.0` 且沿 `L4` Hessian 主法向 NMS 脊点可提案；
     - **分支 1（弱支撑脊吸附 → `prov = 3 CoarseSupported`）**：沿法向 `±1` 粗体素内存在 `v'` 满足 `F_hi(v') ≥ -0.75` 且 `!is_cleft_sandwiched(F_hi, v')` → 晋升落于 `v'`；
     - **分支 2（硬化 `CoarseOnly` 缺失楔顶底盖 → `prov = 4 CoarseOnly`）**：`F_hi < -0.75` 时须同时满足：① `|n_z| ≥ cos(35°)`；② `!is_cleft_sandwiched(F_hi, v)`；③ 测地连接至某已验证膜组件（面积 `≥ 500 nm²`）且距已验证膜边缘测地距离 `≤ 40 nm`；④ 该补丁脊面积 `≤ 0.35 × 相连已验证面积` 且外边界 `≥ 50%` 接触已验证壁；以固定名义 5 nm 厚度（半厚 2.5 nm）保留。
5. **步骤 C（`W` 全局测地恢复 + 26-CC + `bin1` XY-tile 窄带收边）**：
   - 在 `W` 上对 `prov ∈ {1,2,3}` 运行一次 `recover_sheet_geodesic(0.0, -0.75, 6.0, 1.5)` + `clean(MIN_NM3)`（严禁跨越不同锚点组件桥连），再合并未否决的 `prov = 4`；
   - 目标为 `bin1` 时，按 `512×512×32`（halo 8）XY 瓦片从 `SlabSource` 流式读取 `bin1` 密度，在 `F ∈ [-0.35, +0.55]` 的 `±3 nm` 过渡壳层内，用轻平滑（$\sigma = 1.4\text{ nm}$）`bin1` 标准化密度精修零交界（最大位移 `≤ 2.0 nm`）；`prov` 严格按**最近邻离散赋值**（严禁插值出假枚举值！）。
   - **下游隔离**：传给细丝检测器的膜排除掩膜只取 **`prov ∈ {1, 2, 3}`（严格排除 `4 = CoarseOnly`）**；囊泡检测对比含/去 `prov = 4` 两次闭合判定，仅靠加盖封闭的囊泡显式标记 `closedByCoarseOnly = true`；最终所有类别结束后统一合成主 `.labels.tif` 与 Deflate/LZW 压缩的 `<labels>.membrane_prov.tif`。

---

### 3.4 细丝多体积金字塔：`autoseg/rods.rs` & `pyramid.rs`（关闭 CR-4, CR-5, CR-12, CR-14）

- **单文件零漂移**：所有外部槽均为 `Synth` 时，完整保留现有 `rods.rs:2573–2760` 行为。
- **多体积路径（按物理槽位驱动）**：
  - **L0（`Coarse` `bin4` External，裁至目标物理盒 + 24 nm halo）**：
    - 独立 `robust_median_mad` + `4.5*tanh` → `build_classical_v5_evidence` → `trace_filament_polylines` → `coarse_trunks`（所有点按 `aligned_affine` 转全局世界 nm）。
    - **层级移植复现检验（升级版 `verify_level_replication`，关闭 CR-4）**：对 `coarse_trunks` 在低通至 `bin4` 带宽的目标代理体上沿 6 nm 管径积分，对比 **16 条**侧移（`±15..45 nm`）decoy 做非参秩检验；若层级整体复现率显著低于基线（例如中位秩 `< 0.70` 或零条达标），整层降级为 `Synth` 防止任何异常先验漏网；单条极低分 trunk 剔除并记入 `droppedTrunks`。
  - **L1（`Mid` `bin2` External，裁至目标物理盒 + 20 nm halo）**：
    - 独立 `robust_median_mad` + `build_classical_v5_evidence` → ① 全域 136° `Native` 追踪（100% 保留 70° Arp2/3 分支与游离细丝）；② `Env_L0`（12 nm）引导劈分 `extract_coarse_prior_splits`（在本级 `verify_filt` 验证）。
    - 同样记录 `verifiedOnBin = 2` 与 `levelSource = "external"`。
  - **L2（目标 `Fine` `bin1`，仅目标 `≤ 6.0 Å/px` 时）**：
    1. **多连通子 ROI 聚簇（修复单一大 bbox 爆内存）**：将 `L0 ∪ L1` 轨迹按 3D 空间距离（`< 40 nm`）聚簇为若干独立子盒（每盒 `+20 nm` pad，单盒上限 `≤ 64M` 体素，超大簇沿长轴切分并留 24 nm 重叠），逐盒从 `SlabSource` 读取 `bin1` 数据并运行 `build_bin1_fine_evidence_roi` + `extract_fine_residual_splits`（`sep_r_nm=5.0, claim_r_nm=5.4` → `ScaleOrigin::FineResidual`, `discovery="guidedSplit"`, `verifiedOnBin=1`）。
    2. **L1 亚阈值稀疏候选触发（MVP 独立补漏，总预算封顶 `≤ 64M` 体素）**：扫描已现成的 `L1` 证据场 `ev_l1` 中未被认领但 `score ∈ [0.70 * z_seed, z_seed)` 的连通脊簇（最多取前 12 个强簇、每盒 `≤ 8M` 体素），在 `bin1` 对应子盒内运行严格 `bin1` 追踪验证（`verifiedOnBin=1`, `discovery="unguided"`），低开销补抓 `bin2` 边缘漏掉的独立细丝。
    3. **跨盒世界坐标去重**：所有子盒产出的 `FineResidual` 在世界坐标（nm）下按 `sep_r_nm = 5.0` 去重（保留 `verified_z` 更高者）。
    4. **L1 轨迹目标域审计 + 平滑居中（关闭 CR-14）**：对每条 `L1 (bin2)` 单丝保留原逻辑 ID、`TrackKind::SingleFilament` 与 `verifiedOnBin = 2`，在对应 `bin1` 子盒上逐 24 nm 弧段计算实测 `targetVerifiedZ`（写入 `verifiedSpans`）；横向居中以沿弧长 20 nm 窗口平滑偏移曲线限制在 `≤ 1.5 nm`（绝不逐点追噪，得分下降则保持原坐标）。
  - **4 nm `ParentCoverageLedger`**：语义严格保持不变，下游 `tmv dock`/`tmv sta` 优先支持 `verifiedOnBin == 1 || targetVerifiedZ >= 4.0` 过滤并暴露 `positionSigmaNm`。

---

## 4. 精简接口规范（CLI / Desktop / MCP）

### 4.1 `AutoSegOpts` 增量字段（`src-tauri/src/autoseg/mod.rs`）
```rust
#[derive(Clone, Debug, PartialEq)]
pub struct CompanionSpec {
    pub path: PathBuf,
    pub offset_vox: Option<[f32; 3]>,
    pub pixel_a_override: Option<f32>,
}

#[derive(Clone, Debug)]
pub struct PyramidVolumeOpts {
    /// Automatically discover companion OctaWedge scales via `.pyramid.json` / `.tomo.json` (default: true).
    pub auto_discover: bool,
    /// Explicit companion volumes (auto-slotted by physical spacing; locked per slot).
    pub explicit: Vec<CompanionSpec>,
    /// Abort with error if any explicitly supplied companion fails registration gates (default: false).
    pub require_external: bool,
}
impl Default for PyramidVolumeOpts {
    fn default() -> Self {
        Self { auto_discover: true, explicit: vec![], require_external: false }
    }
}
```

### 4.2 CLI、Desktop 与 MCP 统一契约（关闭 CR-15）
- **CLI**：
  - `tmv wedge ... [--emit-pyramid wiener|raw|off]`（默认 `wiener`）
  - `tmv autoseg <target.mrc> --out <labels.tif> [--pyramid-volumes <path[@x,y,z][:pixelA]>]... [--no-auto-pyramid-volumes] [--require-pyramid-volumes]`（`--pyramid-volumes` 可重复或逗号分隔；默认 `auto_discover = true`）
  - `tmv pyramid check <target.mrc> [companions...]`（独立快速诊断命令，打印完整配准偏移、G1–G6 门前原始分数与通过/拒绝理由 JSON）
- **Desktop UI**：零配置默认开启；结果卡片显示清晰徽章（`真 3 体积金字塔：bin4+bin2+bin1 ✓` / `混合金字塔` / `单文件金字塔`），悬浮展示伴生路径、偏移与 ZNCC；OctaWedge 步骤⑤默认勾选“保存金字塔伴生体（+14% 磁盘）”。
- **MCP（3 层）**：
  - **L1**：`tmv_autoseg` / `tmv_wedge` 原签名零变化，默认全自动启用并返回 `pyramid` 溯源报告。
  - **L2**：`tmv_autoseg` 新增 `pyramid: { auto_discover?: bool, volumes?: [{ path, offset_vox?, pixel_a? }], require_external?: bool }`；`tmv_wedge` 新增 `emit_pyramid?: "wiener"|"raw"|"off"`。
  - **L3**：`tmv_pipeline` 注册文件型节点 `seg.autoseg_pyramid`（零内存驻留多 MRC 张量）。

---

## 5. 分阶段实现与 6-Arm 验收路线

| 阶段 | 模块与变更清单 | 关键单元测试与验收线 |
|---|---|---|
| **Phase 1：Producer + `ScaleStack` + 配准防火墙** | 新 `wedge/pyramid_export.rs`；改 `wedge.rs`, `tomo/{dataset,pipeline}.rs`, `examples/wedge_d1.rs`；新 `autoseg/{scale_stack,register}.rs`；`cli.rs`（含 `tmv pyramid check`） | ① `check_no_leak` & `f_cut=0` 弃权测试；② `fine_to_coarse_coord` 奇尺寸端面 `i=0`/`tail` 往返误差 `<1e-5` vox；③ 合成裁块 `[256,768,32]` + 半整数偏移精确找回；④ `G1–G6` 拒绝相位随机、固定 FOV 平移 `{1,2,8}` vox、异源体积、极性反相，零误拒带噪真实 `bin1` |
| **Phase 2：多体积膜 + 细丝融合** | 改 `membrane/mod.rs`（抽 `infer_logits_on_grid` + `W` 同网格对等底座 `F_hi` + 单次 `L4` 脊折 + 硬化 `CoarseOnly` Z-cap + XY-tile `bin1` 收边）、`autoseg/{sheets,rods,pyramid,bridge,mod}.rs` | ① 全 `Synth` 单文件零漂移回归（所有既有 `autoseg` & `membrane` 单测全绿）；② 12 nm 双壁间隙 0 桥接 + 25 nm 小囊泡成功封口且标 `closedByCoarseOnly` + 水平污染面不泛滥；③ 合成 `bin1` 3 根 10.5 nm 平行丝 3/3 全中、0 Z-flank 双胞胎；④ **Arm 6a/6b/6c**（纯噪声、移植先验、同源三层噪声）观测 **0 FP**，错移真实目标外源贡献 **= 0** |
| **Phase 3：CLI / Desktop / MCP + 实测 6-Arm 消融** | 改 `cli.rs`, `desktop.rs`, `mcp/{legacy,router,resources}.rs`, `ui/pro/{figure,post}.js`；在 Colab L4 & 本地运行完整消融并目视审查全部 QC 渲染图 | ① **Arm 5（`Nav42` 真 3 体积）vs Arm 4（单文件 `bin1`）vs Arm 3（`bin2` 基线）vs Arm 1（原始 `bin1` WBP）**：膜完整性 ≥ Arm 3 的 95% 且 0 间隙粘连、单丝覆盖不劣于 Arm 3 且 `FineResidual` 优于 Arm 4、实测 ROI 峰值 RSS `< 12 GiB`（硬限 `< 16 GiB`）；② Arm 6a/6b/6c 全过；③ 全 4 套 `Nav34/40/42/43` `bin2` OctaWedge + 分割视觉核验通过后重打最新 macOS `.app` |
