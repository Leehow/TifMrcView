# Stage 2 融合架构规范 v1：`02_merged_design_v1.md`

> **主题**：True Multi-Volume (`bin4 + bin2 + bin1`) OctaWedge → AutoSeg Cascading Inheritance Pyramid  
> **融合基础**：三份完全盲态独立的 Stage 1 设计稿 — [01_design_party_a.md](01_design_party_a.md)（Party A / Host）、[01_design_claude.md](01_design_claude.md)（Party B / `claude-fable-5-2`）、[01_design_codex.md](01_design_codex.md)（Party C / `gpt-6.2-astra`），严格对齐 [00_context_pack.md](00_context_pack.md)。

---

## 1. 三方方案对比矩阵（Convergence & Divergence Matrix）

| 架构维度 | Party A (Host) | Party B (`claude-fable-5-2`) | Party C (`gpt-6.2-astra`) | 融合决策（采纳来源与理由） |
|---|---|---|---|---|
| **核心抽象** | 3 槽物理尺度栈 `PyramidStack` + 细尺度主权 | 一等数据对象 `ScaleStack{External \| Synth}`；**跨层只传世界坐标几何，不传强度**；配准唯一产出是修正后的 `VolumeAffine` | `ValidatedPyramid` + 结构假设逐级升格为本级测量 | **采纳 B + C**：统一 `ScaleStack`（单文件回退即全 `Synth`，零双轨代码）+ “跨层传世界坐标几何假设、细层决定存在性与壁厚”原则 |
| **OctaWedge 防 `Check` 泄漏机制** | `check.is_some()` 时关闭收集，仅 L6703 重放收集 | 类型级门禁 `FullData<T>`（私有构造）+ `PyramidSink`，仅无 Check 路径与 `apply_physical_collect` 可构造 | 类型级 `FullPair<'a>` + `ScaleSink`，特别指出 **`f_cut <= 0` 分支** | **采纳 B + C**：`FullPair<'a>` 编译期防泄漏 + `PyramidSink`；明确 `f_cut <= 0` 粗层视为自检弃权（abstained），记录于 manifest 但**不导出为可信伴生体**（零额外推理、防低质先验注入） |
| **伴生体默认变体与落盘布局** | `wiener` 优先，mode-2 `f32`，写 sidecar + `Tomogram` | 默认仅存 `wiener`（+14.1%），`*.tmp → rename`，manifest 最后提交，`blake3` 切片指纹；`companion_of` | 默认 `rawHF`，独立不可变目录 `<target>.pyramid/<run_id>/bin{2,4}.mrc`，`--export-pyramid raw\|wiener\|both\|off` | **融合 A + B + C**：默认 `--emit-pyramid wiener`（+14.1% 磁盘，分割 SNR 最高，可选 `raw\|both\|off`）；采用 C 的不可变 `<run_id>` 目录 + B 的原子 manifest commit + **双目标共享目录**（`_wedge.mrc.pyramid.json` 与 `_wedge_wiener.mrc.pyramid.json` 共享同一份 coarse 目录，各绑各自指纹，0 重复磁盘！） |
| **子 ROI 偏移搜索与防错位门禁** | 已知 FOV vs FFT-NCC 搜未知裁剪；8 象限 + 26 平移对照 PSR + 极性检测 | 明确区分 `Manifest/Header`（等 FOV 禁搜！）与 `Searched`（仅严格包含且无原点时用 masked Padfield FFT-NCC + 1/k 吸附）；`G1–G6` 门 + 局部 `align_trust` 块图 | 强调 `valid linear ZNCC`（防裸相位相关周期歧义）、空间分离的搜索/验证块、梯度向量相关、三层三角闭合误差 `≤1 bin4 vox` | **融合 B + C**：① 等 FOV 严禁盲搜（锁死固定偏移错移攻击）；② 未知子 ROI 采用 **valid linear ZNCC（Padfield 零填充 FFT + 滑动方差）** + 主/次峰比（防微绒毛周期误锁）+ 亚体素拟合 + `1/k` 吸附；③ 强制 `G1–G6` 全链路门禁（含空间分块投票、梯度向量相关、3 层三角一致、极性 `G5`、快速指纹 `G6`） |
| **膜多尺度融合与 OOM 治理** | 统一 10 Å 工作网格 `M_mem`（118 MB/场），32 层 Z-slab 流式 `bin1` 窄带锐化 | 10 Å 工作网格 `W` + **`i8` 量化 `LogitVol`**（30 MB/场！）；左折叠 `fuse_coarse_pyramid_ridge`；**`CoarseOnly` Z-cap 物理规则**（`\|n_z\| ≥ cos 35°` + 固定 5 nm 厚度 + 严禁进丝排除掩膜）+ `membrane_prov.tif` | 入口就去全量 `pipeline::load` 改 `pread`/mmap；外部粗层接入时**关停 TmvSegNet-M 内部合成 coarse pass**；提出分块 26-CC 等价表外排 | **采纳 A + B + C（拒绝 C 的分块 26-CC 过度工程）**：① 入口改 `memmap2`/流式降采样不一次性吃 2×2 GiB；② 外部 `bin4` 存在时关闭 TmvSegNet-M 内部合成 coarse pass（防重复投票！）；③ 全部融合、geodesic 与全局 26-CC 留在 10 Å `W` 网格（`i8` 仅 30 MB，无需复杂分块 CC 外排！）；④ 采纳 B 的 `CoarseOnly` Z-cap 规则 + `membrane_prov.tif`（u8）；⑤ `bin1` 仅按 slab 流式做 `±5 nm` 窄带 Hessian 边界精修 + `FineAdded` |
| **细丝多尺度融合与 `bin1` 补漏** | `L0 bin4 → L1 bin2 → L2 bin1` 多连通子 ROI 拆分 + 近膜皮层补漏 + `±1.5 nm` 居中 + `targetVerifiedZ` | 复用 `rods.rs` 槽位切换 + **`trunk_replicated()` 纵深防线**（4 条侧移 decoy，哪怕 `--pyramid-gate off` 在噪声上仍 0 轨！） | 增加 **L2 全域未认领高响应脊线种子通道**（捕获所有父级都漏的独立丝）+ **粗膜绝不进丝硬排除掩膜** + 同丝升级保逻辑 ID 不双计 | **融合 A + B + C**：① `ScaleStack` 驱动 `L0(bin4)→L1(bin2)→L2(bin1)`；② `CoarseOnly` 膜绝不排除细丝；③ `L2` 同时执行多连通子 ROI 引导劈分（`FineResidual/guidedSplit`）+ 轻量分块全域未认领脊线扫描（`FineResidual/unguided`，含 Bonferroni 校正）；④ 强制 `trunk_replicated()` 纵深防线 + `ParentCoverageLedger` + `verifiedOnBin` / `targetVerifiedZ` 审计字段 |
| **接口与诊断工具** | CLI flags + UI 徽章 + MCP L1/L2/L3（含配准/融合算子） | 新增 `tmv pyramid check` 独立诊断命令 + `--pyramid-gate strict\|off` 消融开关 | 新增 `--require-pyramid-volumes`（消融硬失败）+ L3 `seg.autoseg_pyramid` 文件型节点避免 DAG 驻留 3 份张量 | **全部整合**：L1 零配置自动发现；L2 暴露显式伴生体/偏移/严格门禁；L3 暴露文件型 `seg.autoseg_pyramid` 与 `vol.register_scale_companion`；CLI 增加 `tmv pyramid check` |

---

## 2. 融合架构总览（Merged Architecture）

### 2.1 两条核心架构公理
1. **统一尺度栈（Unified `ScaleStack`，来自 Party B）**：多体积金字塔是一等数据抽象 `ScaleStack { target, mid_x2, coarse_x4 }`，每一粗层为 `External(RegisteredLevel)` 或 `Synth(SynthReason)`。单文件模式就是所有粗层为 `Synth` 的特例——全系统仅维护一条主代码路径，无双轨漂移。
2. **几何假设跨层、证据本级决断（Geometry-Only Proposal, Native-Level Authority，来自 Party B & C）**：
   - 粗层向细层只交付**目标世界坐标（Å）下的几何假设**（膜脊面与 `CoarseOnly` Z-cap、细丝 `coarse_trunks` 中心线与方向包络），绝不直接叠加粗/细图像强度，绝不把粗体素厚度复制到细网格。
   - 配准模块的唯一几何产出是将伴生体的 `VolumeAffine::origin_a` 规范化到目标世界系（`origin_c' = origin_t - offset_vox * spacing_c`），下游算法完全屏蔽子 ROI 裁剪细节。
   - **粗层专属结构（`CoarseOnly` 膜、`UnresolvedBundle` 束）显式降级标记**，严禁冒充细尺度实测密度进入 F-actin 排除掩膜、`tmv dock` 或 `tmv sta`。

### 2.2 端到端数据流图

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ 1. PRODUCER: OctaWedge (src-tauri/src/wedge.rs, tomo/pipeline.rs)          │
│    No Check: train_pyramid_coarse(full even/odd) ─► FullPair ─►            │
│    Check:    train(held-out, NullSink) ─► L6703 apply_physical_collect ─►  │
│      PyramidSink (skips f_cut <= 0 abstained levels):                      │
│        avg = 0.5*(ca+cb) ─► Self-Wiener(default) / rawHF ─► mode-2 f32 MRC │
│        atomic dir: 3_clean/<stem>_<sfx>_wedge.pyramid/<run_id>/bin{2,4}.mrc│
│        atomic commit manifests beside BOTH _wedge.mrc & _wedge_wiener.mrc  │
│        + Tomogram.pyramid_manifest (backward-compatible serde(default))    │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ (or independent multi-bin reconstructions)
                                    ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 2. DISCOVERY & REGISTRATION FIREWALL (autoseg/scale_stack.rs, register.rs) │
│    Per-slot priority: Explicit > .pyramid.json > .tomo.json > 3_clean stem │
│    Geometry mode:                                                          │
│      - Manifest / Asserted / Equal-FOV Header ─► FIXED offset (NO search!) │
│      - Strict Sub-ROI w/ zero/missing ORIGIN  ─► Masked Valid Linear ZNCC  │
│    Mandatory Safety Gates G1–G6 (before reading any coarse mask/tracks!):  │
│      G1 spacing | G2 ≥95% overlap | G3 global ZNCC + PSR + peak margin     │
│      G4 block voting (≥8 textured blocks, Z-stratified, grad-vec corr)     │
│      G5 polarity sign check | G6 fast blake3 header+64-slice fingerprint   │
│      + 3-way triangle consistency (4↔2, 2↔1, 4↔1 ≤ 1 bin4 vox)             │
└──────────────────┬───────────────────────────────────────┬─────────────────┘
                   ▼                                       ▼
┌────────────────────────────────────────┐ ┌─────────────────────────────────┐
│ 3. MEMBRANES (membrane/mod.rs,         │ │ 4. FILAMENTS (autoseg/rods.rs,  │
│    autoseg/sheets.rs)                  │ │    pyramid.rs, bridge.rs)       │
│  Canonical 10 Å Working Grid W         │ │  L0 (bin4 External|Synth):      │
│  (i8 LogitVol: 30 MB ROI / 335 MB b2)  │ │    classical_v5 -> coarse_trunks│
│  - Disable TmvSegNet-M internal coarse │ │    + trunk_replicated() defense │
│    when External bin4 is present!      │ │  L1 (bin2 External|Synth):      │
│  - L4(native) -> L2(10Å) -> L1(10Å)    │ │    full-136° Native (70° OK!)   │
│    left-fold fuse_coarse_pyramid_ridge │ │    + Env_L0 guided split        │
│    (cleft veto ALWAYS on finer layer!) │ │  L2 (target bin1, tiled ≤64M):  │
│  - CoarseOnly Z-cap rule (|nz|≥cos35°, │ │    (a) clustered guide sub-ROIs │
│    attached ≥2000nm², fixed 5nm wall)  │ │        -> FineResidual/guided   │
│  - Global geodesic + 26-CC on W        │ │    (b) streamed full-FOV ridge  │
│  - Z-slab streamed bin1 refinement     │ │        seeds -> FineResidual/   │
│    (±5 nm Hessian edge snap + FineAdd) │ │        unguided (Bonferroni)    │
│  - Outputs: labels + membrane_prov.tif │ │    (c) ±1.5nm snap + target_vz  │
│    (CoarseOnly excluded from rod mask!)│ │  4 nm ParentCoverageLedger      │
└────────────────────────────────────────┘ └─────────────────────────────────┘
```

---

## 3. 核心模块详细规范

### 3.1 Producer：OctaWedge 零额外训练金字塔导出（`wedge.rs`, `tomo/pipeline.rs`, `tomo/dataset.rs`）

#### 类型级防 `Check` 泄漏契约（采纳 Party B & C）
```rust
/// Compile-time capability token proving `[even, odd]` were inferred on the FULL
/// tilt series (never held-out `Check` halves). Constructor is module-private to `wedge.rs`.
pub struct FullPair<'a> {
    pub even: &'a [f32],
    pub odd: &'a [f32],
}

pub struct PyramidLevelExport<'a> {
    /// Relative integer downsampling factor vs target output (`2` or `4`).
    pub bin_rel: u8,
    pub dims: [usize; 3],
    pub f_cut_out: f32,
    pub pair: FullPair<'a>,
}

pub trait PyramidSink {
    fn emit(&mut self, level: PyramidLevelExport<'_>) -> Result<()>;
}
```
- **无 `Check` 路径**：在 `train_pyramid_coarse` 每层完成 `ca_out = apply_coarse(ca_in)`、`cb_out = apply_coarse(cb_in)` 与 `eff_known = measure_pyramid_fcut(...)` 之后：
  - 若 `eff_known > 0.0`：调用 `sink.emit(PyramidLevelExport { bin_rel, dims: small, f_cut_out: eff_known, pair: FullPair::new(&ca_out, &cb_out) })`（零拷贝借用，紧接在传递给父级 `fill_wedge_low_dual` 或释放之前）。
  - 若 `eff_known <= 0.0`：该粗层在半图自检中弃权（abstained），**绝不导出为有效伴生文件**，仅在 `PyramidStage` 与 manifest 中记为 `abstained: true, fCutOut: 0.0`（采纳 Party C 发现并按“不注入劣质粗层”原则裁决）。
- **有 `Check` 路径**：`train_pyramid_coarse` 固定传 `&mut NullSink`（编译期封死持留视角半图落盘）。到 L6703 处升级 `hier.apply_physical` 为 `hier.apply_physical_collect(dev, even, odd, dims, tilts, sink)`，在完整 `even/odd` 自底向上重放过程中依次 `emit` 每一通过 `f_cut > 0.0` 的层。**零额外训练步数、零额外推理。**

#### 落盘策略、原子提交与双目标共享（采纳 Party A + B + C）
- **配置枚举**：`pub enum EmitPyramid { Wiener, RawHf, Both, Off }`（在 `halves_config()` 默认 `EmitPyramid::Wiener`）。
  - 每个导出层立刻在 `PyramidSink::emit` 内完成 `avg = 0.5 * (even + odd)` + 现有零重训 Self-Wiener（若拟合失败则记录 `wienerFallbackReason` 并标真实 `flavor: "rawHF"`，**严禁挂羊头卖狗肉**！），立即流式写标准 MRC Mode 2 little-endian `f32` 并释放缓冲。
  - MRC 头严格写入 `origin_a = target_origin_a`、`spacing_a = bin_rel * target_spacing_a`、`dims = small`（精确奇数端截断）。
- **原子目录与双目标共享**：
  ```text
  3_clean/<stem>_<sfx>_wedge.pyramid/<run_id>/bin4_wiener.mrc
  3_clean/<stem>_<sfx>_wedge.pyramid/<run_id>/bin2_wiener.mrc
  3_clean/<stem>_<sfx>_wedge.mrc.pyramid.json         # bound to _wedge.mrc fp
  3_clean/<stem>_<sfx>_wedge_wiener.mrc.pyramid.json  # bound to _wedge_wiener.mrc fp
  ```
  - 所有 MRC 先写入同卷 `.tmp_<run_id>/`，`sync_all()` 后原子 `rename` 到 `<run_id>/`，最后写 `*.pyramid.json.tmp` → `sync_all()` → `rename` 作为提交点；中断/取消时清理未提交临时目录。
  - 两个主目标（`_wedge.mrc` 和 `_wedge_wiener.mrc`）通过各自 manifest 共享同一份 `<run_id>/` 粗尺度目录，**额外磁盘开销恒定为 `1/8 + 1/64 = 14.06%`**（双变体 `Both` 为 `28.12%`）。
- **快速防陈旧指纹 `fp`（采纳 Party B）**：
  - `fp = blake3(file_len_le64 || 1024B_mrc_header || 64 evenly-spaced z-slices)`（读 10 GB 文件仅耗时 `< 25 ms`，防 target 被用户重跑覆盖后加载陈旧金字塔）。
- **`Tomogram` 向后兼容扩展（`tomo/dataset.rs`）**：
  - 仅追加 `#[serde(default, skip_serializing_if = "Option::is_none")] pub pyramid_manifest: Option<String>`，避免在 UI 断层列表里塞入一堆粗伴生条目（不污染现有 `tomograms` 列表，UI 零适配破坏）。

---

### 3.2 发现、物理坐标系与配准防火墙（`autoseg/scale_stack.rs`, `autoseg/register.rs`）

#### 核心类型（仅 `resolve_and_register()` 可构造 `RegisteredLevel`）
```rust
#[derive(Clone, Debug)]
pub enum PyramidVolumePolicy {
    Auto,
    Explicit(Vec<CompanionSpec>),
    Off,
}

#[derive(Clone, Debug)]
pub struct CompanionSpec {
    pub path: PathBuf,
    /// Optional user-asserted offset of target corner in companion voxels.
    pub offset_vox: Option<[f32; 3]>,
}

pub enum LevelSource {
    External(RegisteredLevel),
    Synth { reason: SynthReason }, // NoCandidate | GateFailed(String) | StaleManifest | Disabled
}

pub struct RegisteredLevel {
    pub path: PathBuf,
    pub rel_factor: u8,          // 2 or 4 relative to target
    pub flavor: String,          // "wiener" | "rawHF" | "unknown"
    /// Companion affine rewritten into target world frame:
    /// `origin_c' = origin_t - offset_vox * spacing_c`.
    pub aligned_affine: VolumeAffine,
    pub raw_offset_vox: [f32; 3],
    pub polarity_flipped: bool,
    pub geom_source: GeomSource, // Manifest | Asserted | Header | Searched
    pub gate: AlignmentGateReport,
    /// Per-block (~64 nm) alignment trust map from G4 (blocks failing local check disable coarse prior locally).
    pub align_trust: BlockTrustMap,
}
```

#### 逐槽位发现优先级（允许混合，例如 L0 External + L1 Synth）
按槽位（`×2` 中层、`×4` 粗层）独立查找：
1. `PyramidVolumePolicy::Off` → 全 `Synth{Disabled}`。
2. `Explicit` → 按物理 spacing 比值自动归槽到 `×2` 或 `×4`；同一槽位重复指定直接报错；显式伴生体**锁定该槽位**（校验失败时不偷偷换目录中其他文件，报拒绝原因或在 `require_external` 时直接失败）。
3. `<target>.pyramid.json` → 校验 `G6` 目标与伴生 `fp`；过期则降级为 `Synth{StaleManifest}`。
4. `<stem>.tomo.json` → 查找同 `Dataset` 下 `kind == "wedge"`、`phase_flipped` 匹配、`bin` 满足 `2×` 或 `4×` 的条目（优先同 `wiener`/`raw` 变体；**不盲目从 `z_offset`/`thickness` 强算偏移**，统一走 3.2.2 几何判定 + 门禁，采纳 Party B 陷阱 #11）。
5. 同目录 `3_clean/` 受限 stem 扫描 → 仅匹配去除 bin/Å token 后同 stem 前缀且非 `trust/even/odd/labels` 的 `.mrc`；若同优先级出现多个候选均通过门禁且无唯一主次依据，报歧义并降级 `Synth{Ambiguous}`（采纳 Party C）。

#### 坐标数学与几何模式分离（绝不“好心重配准”错移全视野！）
- 统一采用 `f64` 内部计算的半体素中心契约（MRC 读取先按 `MAPC/MAPR/MAPS` 规范到 XYZ）：
  $$u_s = \frac{o_t + (i + 0.5) s_t - o_s'}{s_s} - 0.5, \qquad o_s' = o_t - \mathbf{\Delta}_{\text{vox}} \odot \mathbf{s}_s$$
  奇数维截断末端 $u_s \notin [0, N_s - 1]$ 时返回 `None`（语义为“无粗证据”，由细层原生接管，严禁按两端点拉伸尺寸！）。
- **严格区分固定几何核验 vs 未知子 ROI 搜索（采纳 Party B & C）**：
  - **固定模式（严禁搜索！）**：`Manifest`、`Asserted`、双非零 `ORIGIN` 的 `Header`、以及**物理外延相等**（各轴 $|N_t s_t - N_c s_c| \le 1.5 s_c$）的零原点配对 → 直接锁定预测 `offset_vox`（允许 `±0.5` 粗体素验证容差），**确保“同视野空间平移的 Transplanted-Prior”绝不会被搜索器纠偏蒙混过关！**
  - **搜索模式（`Searched`）**：**仅当** `origin_t == 0 || origin_c == 0` 且目标物理盒**严格小于**伴生盒（至少一轴 $N_t s_t < 0.92 N_c s_c$，其余轴 $\le N_c s_c + 1.5 s_c$，如 `Nav42 bin1 1024×1024×512` 位于 `bin2 1536×1536×320` 内部）时启用：
    1. 流式将 `target` 按 `box_bin` 降到伴生间距得代理体 `P`，在共同物理带通 `DoG(σ_1=max(1.2 s_c, 2.5 nm), σ_2=8.0 nm)` 上去局部均值并 `4.5*tanh(z/4.5)` 软限幅（压制金珠与背景坡度）。
    2. 在抽稀网格（伴生最长边 $\le 256$）上计算 **Masked Valid Linear ZNCC**（零填充 FFT 算分子 + 滑动和/平方和算局部方差，只枚举完全容纳目标的合法平移，彻底消除循环卷积混叠与裸相位相关噪声放大！）。
    3. 保留相互距离 $\ge 8$ 粗体素的前 4 个峰；要求**主峰与次峰 ZNCC 差 $\ge 0.08$ 且比值 $\ge 1.5$**（防止微绒毛 100 nm 周期阵列锁到相邻微绒毛！）。
    4. 回到伴生原生分辨率，用 8 个高纹理 64³ 子块在 `±(m+2)` 范围内做直接 ZNCC 精搜 + 三点抛物线亚体素拟合，距 `1/k` 整数倍 $\le 0.12$ 时精确吸附（裁剪必落在细体素整数格点上）。
    - 若搜索期极性未知，仅在抽稀层测正负两符号并取 `|ZNCC|` 最大值，整层锁定单一极性符号（记入多重检验统计）。

#### 强制安全门禁 `G1–G6`（对所有路径强制执行，包括 `Manifest` 和 `Asserted`！）
在**独立于搜索块的空间验证块**（~64 nm 立方块，保留保护带）上评估：

| 门禁 | 精确判据（初值，Phase 1 在独立集上校准冻结） | 防护目标 |
|---|---|---|
| **G1 尺度与轴序** | 逐轴 $\|s_c / (k \cdot s_t) - 1\| \le 0.01$；`spacing_calibrated == true`（除非用户显式传入 `--pixel`） | 物理标定错误 / 各向异性误配 |
| **G2 包含率** | 目标物理盒落在伴生合法域内的体积占比 $\ge 95\%$ | 半重叠截断 / 尺寸倒置 |
| **G3 全局相关与锐度** | $\|r_{\text{global}}\| \ge 0.20$ 且 `PSR` $= (|r_0| - \text{med}(r_{\text{decoy}})) / \max(1.4826\cdot\text{MAD}, 0.015) \ge 8.0$（32 个 $\ge 16$ 粗体素平移 decoy）；搜索模式额外要求首/次峰差 $\ge 0.08$ | 纯噪声 / 相位随机 / 异源断层 / 周期误锁 |
| **G4 空间分块投票 + 梯度一致** | 剔除低纹理块（方差 $< 0.25\times$ 中位方差）后至少 8 个信息块且覆盖 $\ge 2$ 个 Z 分带；$\ge 70\%$ 信息块满足局部 `±3 vox` 峰值残差 $\|\delta\|_\infty \le 1$、块 ZNCC $\ge 0.12$ 且带通 3D 梯度向量余弦相关中位数 $\ge 0.18$；中位偏移残差 $\|\text{med}\,\delta\|_\infty \le 0.5$ | 单颗金珠伪相关 / 局部形变 / 平移 $\ge 1$ 粗体素的固定 FOV 错移 |
| **G5 极性一致** | 若 $r_{\text{global}} < 0$ 且 G1–G4 均以反号通过：整层取反并记 `polarityFlipped = true`（`--strict-polarity` 可改判拒） | 外部重建密度反相 |
| **G6 指纹防陈旧** | Manifest 路径下目标与伴生 `fp` 均与当前磁盘文件一致 | 覆盖重跑后遗留旧金字塔 |
| **G7 三角一致性** | 当 `bin4` 与 `bin2` 均外部存在时，三边配准 `4↔2`、`2↔1`、`4↔1` 的复合世界平移与直接平移差 $\le 1.0$ 个 `bin4` 体素 | 跨级链式误配 |

- G4 产出的空间块通过图保存为 `align_trust: BlockTrustMap`：少数局部损坏块（如冰污染）不否决整卷，但在该块内自动禁用粗先验提升。
- 门禁拒绝发生在读取任何粗膜掩膜或粗细丝轨迹**之前**，并将完整指标写入 `.autoseg.json::pyramid.rejected`。

---

### 3.3 膜与囊泡 3 级金字塔（`membrane/mod.rs`, `autoseg/sheets.rs`）

#### 根治 `bin1` 内存爆炸的两步组合拳（采纳 Party A + B + C）
1. **入口去全量常驻（采纳 Party C & B）**：对于超大 `bin1` 体积（体素数 $> 128\text{M}$，即 `> 512 MB` `f32`），`segment_file()` 通过 `memmap2` 只读映射（或只读 header + Z-slab `pread` reader）流式计算全局 `median/MAD` 与 `10 Å` 下采样输入，避免在入口即同时常驻 `raw_vol (2 GiB) + pos_std (2 GiB)`！中小体积（$\le 128\text{M}$）沿用内存快速路径。
2. **统一 10 Å 工作网格 `W` + `i8` 量化 `LogitVol`（采纳 Party A & B）**：
   - `TmvSegNet-M` 对 `< 9 Å/px` 输入本就先重采样至 `PIXEL_A = 10.0 Å`，全 `bin1` 网格上的 logit 不含任何新信息！
   - 定义 `W` 为覆盖目标物理盒的 10 Å 网格（`Nav42 bin1` ROI 为 `390×390×195 ≈ 29.6M` 体素；全 `bin2` `1536×1536×320` 为 `1171×1171×244 ≈ 335M` 体素）。
   - Logit 量化为 `LogitVol { affine: VolumeAffine, q: Vec<i8> }`（范围 `[-8.0, +7.9375]`，步长 `1/16 = 0.0625`）：`Nav42` 每场仅 **29.6 MB**，全 `bin2` 每场仅 **335 MB**！（较原版 `4 × 2.15 GiB = 8.6 GiB` 狂降 **70–290 倍**！）

#### 逐级融合算法（`bin4 → bin2 → bin1`）
1. **关闭重复内部金字塔（采纳 Party C）**：当 `ScaleStack` 中已有 `External` 的 `bin4` 时，向 `TmvSegNet-M` 传入 `disable_internal_coarse = true`，彻底消除合成 `bin4` 与真实 `bin4` 的重复投票！
2. **逐层独立推理 + 独立可信度门**：
   - `L4`（若存在外部 `bin4`）：在 `bin4` 原生分辨率（`15.25 Å ∈ [9, 16.5]`，`use_native_tmv`，`Pass::Copies(2)`，仅 3–5 s）推理，经 `aligned_affine` 仅裁目标重叠区并三线性重采样至 `W` 存为 `LogitVol`。若无外部 `bin4`，保留原单文件合成 `15 Å` 路径。
   - `L2`（若存在外部 `bin2`）：从 `bin2` 重叠区流式下采样至 `W`（10 Å）推理，存为 `LogitVol`。
   - `L1`（目标 `bin1`）：从 `bin1` 流式下采样至 `W`（10 Å）推理，存为 `LogitVol`。
   - **目标域独立可信度门**：目标层（`L1` 或 `L2`）必须独立通过现有 `frac ∈ [0.0003, 0.35]` 与本级 Hessian 片状度富集比（Cryo $\ge 1.05$ / Resin $\ge 1.80$）。外部粗层同样各自检验，不通过的层直接退出折叠。
3. **两步缝隙安全脊面左折叠（在 `W` 上执行）**：
   - 步 1：`F42 = fuse_ridge_cleft_safe(fine = L2, coarse = L4, trust = align_trust_4)`
   - 步 2：`F = fuse_ridge_cleft_safe(fine = L1, coarse = F42, trust = align_trust_2)`（目标为 `bin2` 时直接 `F = F42`）。
   - **单步晋升规则（融合 Party B 吸附 + Party A 细层补漏）**：
     - 细层原生强体素 `l_f > 0.0` 直接保留（归类 `FineVerified` 或 `MidVerified`，自动保留细层新发现的膜！）。
     - 粗层仅允许**严格沿 Hessian 主法向的非极大值抑制脊点**（`l_c >= +1.0` 且 `align_trust == true`）提出晋升：
       - **情形 1（细层弱支撑吸附 → `CoarseSupported`, prov=3）**：沿粗法向 `±1` 粗体素内存在细层脊点 `v'` 满足 `l_f(v') >= -0.75` 且 `!is_cleft_sandwiched(l_f, v')`（缝隙否决**永远在更细层未融合 logit 上评估**，保护 12–15 nm 间隙！），将晋升精确落在细层脊点 `v'` 上，彻底消除 staircase 肥大！
       - **情形 2（粗层独有 Z-cap → `CoarseOnly`, prov=4，采纳 Party B）**：当 `l_f < -0.75` 时，**仅当同时满足**：① 法向近 Z 轴 `|n_z| >= cos(35°)`（缺失楔物理盲区顶/底盖）；② 与某个面积 $\ge 2000\text{ nm}^2$ 的 `FineVerified/MidVerified` 连通域在 `W` 上测地相连；③ `!is_cleft_sandwiched(l_f, v)`；才允许以**固定名义 5 nm 半厚 = 2.5 nm** 保留为 `CoarseOnly`！其余无细层支撑的粗提议一律丢弃。
4. **全局测地恢复与连通域清理（在 `W` 上一次完成，零分块复杂度！）**：
   - 在 `W` 上对非 `CoarseOnly` 融合场运行一次 `recover_sheet_geodesic(0.0, -0.75, 6.0 nm, 1.5 nm)`（严禁跨越不同强锚点组件桥接间隙！），再做 3D 26-连通最小体积清理（`MIN_NM3`）。
5. **流式 `bin1` 窄带边缘精修与细微补漏（仅目标 `< 6.0 Å/px` 时，Z-slab=48 层 + halo=12 层，单 slab `< 120 MB`）**：
   - 将 `W` 上的 `(F, prov_W)` 三线性映射至当前 `bin1` Z-slab。
   - **窄带收边（±3.0 nm 过渡壳层）**：在 `F(p) ∈ [-0.40, +0.60]` 边界壳内，结合该 slab 上轻平滑（$\sigma = 1.4\text{ nm}$）的 `bin1` 标准化正向密度与法向片状响应微调零交界点（最大位移 $\le 2.0\text{ nm}$），使最终 `bin1` 膜壁紧贴真实 3.81 Å 脂双层边缘，不吞噬 8–10 nm 外的 F-actin！
   - **`FineAdded` 细层补漏（prov=5）**：在 `W` 掩膜外但紧邻已验证膜的 `bin1` 高信噪比 Hessian 片状脊（`σ = 1.6 nm`，经本级空模型阈值校准）允许通过受限测地延伸补入极薄膜尖端，记为 `FineAdded`。
   - 直接流式写入目标 `u16` `.labels.tif` 与轻量 `u8` 溯源伴生图 `<labels>.membrane_prov.tif`（`0=none, 1=bin1Verified, 2=bin2Verified, 3=coarseSupported, 4=coarseOnly, 5=bin1FineAdded`）。
6. **下游隔离契约（核心防吞丝与防囊泡幻觉！）**：
   - **细丝排除掩膜**：仅包含 `prov ∈ {1, 2, 3, 5}`（**严格排除 `4=CoarseOnly`！**），且不再施加破坏性的粗体素膨胀，杜绝粗膜抹杀微绒毛外圈 F-actin。
   - **囊泡检测（`vesicles::find`）**：运行在融合膜面上，并在 `vesicles.csv` / `.autoseg.json` 中为每个囊泡记录 `closedByCoarseOnlyFrac`（高占比标记为候选而非全实测封闭囊泡）。
   - **Resin / 无模型回退**：同样在 `W` 网格上对三层 `compute_sheetness_field` 做同构左折叠 + 窄带收边。

---

### 3.4 细丝 3 级多体积金字塔（`autoseg/rods.rs`, `pyramid.rs`, `bridge.rs`）

保持 `rods.rs:2573–2760` 已验证的统计追踪核心，将供数层升级为 `ScaleStack` 并补齐 `bin1` 多连通子 ROI 与独立补漏通道：

| 层级 | 输入来源 | 执行算子 | 产出与归属标记 |
|---|---|---|---|
| **L0 (`bin4`, ~15 Å)** | `External` 真 `bin4` OctaWedge（无则 `Synth` `box_bin`），独立 MAD + `4.5*tanh` | `build_classical_v5_evidence → trace_filament_polylines` → **`trunk_replicated()` 纵深检验**（在低通至 `bin4` 带宽的目标体上沿 6 nm 管径积分，对比 4 条 `±15 / ±30 nm` 侧移 decoy，要求 $z \ge 2.0$，未通过者记 `droppedTrunks` 并彻底丢弃！） | `coarse_trunks`（`TrackKind::UnresolvedBundle`, `ScaleOrigin::CoarseInherited`, IDs `100_000+`） |
| **L1 (`bin2`, ~7.6 Å)** | `External` 真 `bin2` OctaWedge（无则 `Synth` `box_bin`），独立 MAD + 方向 PSD 白化 | ① **全域 136 向 Native 追踪**（保留 100% 70° Arp2/3 分支与游离细丝）；② **`Env_L0`（12 nm）引导束内劈分**（`extract_coarse_prior_splits`，在本级 `verify_filt` 上过 Bonferroni + 24 nm 分块验证） | `SingleFilament`（`ScaleOrigin::Native` / `CoarsePriorSplit`，`verifiedOnBin: 2`, `levelSource: external\|synth`） |
| **L2 (`bin1`, ~3.8 Å，仅目标 `≤ 6.0 Å` 时)** | 目标 `bin1`（按子盒/瓦片从 mmap 流式读取，单块 $\le 64\text{M}$ 体素） | ① **多连通子 ROI 引导残差劈分**（将 `L0 ∪ L1` 轨迹按空间聚簇拆分为多个独立 `+20 nm` 子盒，彻底修复旧版单一大 bbox 爆内存问题；执行 DoG `1.5/2.6 nm`、`sep_r=5.0 nm, claim_r=5.4 nm` → `FineResidual/guidedSplit`）；② **轻量分块全域未认领高响应脊线补漏**（按瓦片在未认领区扫描高连续性线性脊种子并局部追踪，按瓦片数做 Bonferroni 校正 → `FineResidual/unguided`, `parent=None`）；③ **L1 轨迹目标域实证审计 + `±1.5 nm` 阻尼居中**（每条 L1 丝在 `bin1` 计算实测 `targetVerifiedZ`；仅当 `bin1` 局部脊峰 SNR $> 2.5\sigma$ 且得分不降时沿法向微调 $\le 1.5\text{ nm}$，保持原逻辑 ID 不双计！） | `SingleFilament`（新增 `FineResidual` 条目 `verifiedOnBin: 1`；L1 丝保留原 ID 并附加 `targetVerifiedZ` 与 `verifiedSpans`） |

- **精确 `ParentCoverageLedger`（4 nm 弧长桶）**：保持不变，在目标世界坐标（nm）下仅由 `SingleFilament` 子弧段销账，未覆盖连续段 $\ge 24\text{ nm}$ 输出 `TrackKind::UnresolvedBundle`（严禁进入单丝计数与 `tmv dock`/`tmv sta`）。
- **零假阳性三重纵深防线**：
  1. `G1–G7` 全局与分块配准门禁（在读取任何粗特征前即拦下移植/错位/噪声伴生体）；
  2. `trunk_replicated()` 纵深检验（即使显式传 `--pyramid-gate off`，纯噪声/移植 `bin1` 上依然产出 **0 条轨迹**、`droppedTrunks > 0`！）；
  3. 每一条 `SingleFilament` 必须在其产出层（及 L2 独立扫描瓦片）的真实密度 `verify_filt` 上通过不重叠 24 nm 分块检验 + 横向脊峰对比检验。

---

## 4. 关键分歧决策日志（Decision Log）

| 决策项 | 采纳方案 | 否决/延后备选 | 决策理由 |
|---|---|---|---|
| **D1. OctaWedge 伴生体默认变体** | 默认 `wiener`（+14.1% 磁盘），且 `_wedge.mrc` 与 `_wedge_wiener.mrc` 双 manifest 共享同一 `<run_id>/` 目录；提供 `raw\|both\|off` | Party C 的默认 `rawHF` 或双变体默认全写（+28.1%） | 粗层核心职责是提供最高衬度宏观拓扑；`Nav42` 实测基线即 `wiener`（90 条单丝）；双 manifest 共享目录让用户无论打开哪个主文件都自动命中且零重复磁盘 |
| **D2. `f_cut <= 0` 粗层的导出策略** | 记录 `abstained: true` 于 manifest，**不导出文件**，也不触发额外推理 | Party C 的补跑一次 export-only 推理 | `f_cut <= 0` 意味着该粗层连自己的半图 FSC 门都没过（如极小体或极端噪声），强行导出反而污染下游分割；不导出既保质量又保绝对零额外推理 |
| **D3. 膜连通域计算架构** | 全部在 10 Å 工作网格 `W`（`i8` 仅 30 MB ROI / 335 MB 全 `bin2`）上跑**全局** 26-CC 与 geodesic，仅回写 `bin1` 时按 Z-slab 流式精修 | Party C 的分块 26-CC + 跨面/棱/角等价表 + 外排归并 | 在 `W` 网格上哪怕整卷 `bin2` 也仅 335 MB，全局 26-CC 耗时 < 0.3 s 且 100% 拓扑精确，省去 ~800 行高风险分块并查集与外排代码 |
| **D4. `bin1` 全域独立丝补漏（L2 unguided）** | **Phase 2 实现**（按瓦片流式扫描未认领区 + Bonferroni 校正），但在预算紧张或 `quality=Fast` 时可优雅降级并在 `.autoseg.json` 标注 `completedStages` | 仅做引导 ROI（Party A 偏向近膜皮层）或推迟至 Phase 3（Party B） | 真实微绒毛/细胞质中可能存在 `bin2` 遗漏的游离短细丝；分块流式扫描仅在高 DoG 候选点触发局部追踪，耗时可控且不局限于膜附近 |
| **D5. 防陈旧文件指纹算法** | `blake3(len || 1024B header || 64 evenly-spaced z-slices)`（`< 25 ms`） | Party C 的整文件 SHA-256（10 GB 需数秒读盘） | 大型 `bin1` MRC 全盘哈希拖慢交互体验；64 个等距切片 + 头 + 长度已能 100% 捕获重跑覆盖 |
| **D6. `.tomo.json` 伴生体偏移推导** | **绝不**直接用 `z_offset`/`thickness` 强推偏移，统一归入 `Header`（若 MRC ORIGIN 非零）或 `Searched` + `G1–G7` 门禁 | Party A 的通过 `z_offset` 推算相对原点 | 历史重构中 `sloped` / 手动裁剪 / IMOD 外部重采样常导致 `z_offset` 与文件原点不一致，实测配准 + 门禁远比脆弱元数据推算安全 |

---

## 5. CLI、Desktop UI、三层 MCP 与可追溯 Schema

- **CLI**：
  - `tmv wedge ... [--emit-pyramid wiener|raw|both|off]`（默认 `wiener`）
  - `tmv autoseg <target.mrc> --out <labels.tif> [--pyramid-volumes <p1>[,<p2>]] [--coarse-vol <p>] [--mid-vol <p>] [--pyramid-offset <path>=x,y,z] [--no-auto-pyramid-volumes] [--require-pyramid-volumes] [--pyramid-gate strict|off]`
  - `tmv pyramid check <target.mrc> [companions...]`（快速诊断发现、偏移求解与 `G1–G7` 门禁 JSON 报告）
- **Desktop UI**：零配置默认开启；结果角标展示 `多尺度金字塔：OctaWedge bin4+bin2+bin1 ✓` / `混合金字塔` / `单文件回退（原因）`；悬浮/展开可查各层路径、偏移与相关系数；OctaWedge 面板默认勾选“保存金字塔伴生体（+14% 磁盘）”。
- **MCP 3 层**：
  - **L1**：`tmv_autoseg` 与 `tmv_wedge` 签名不变，默认全自动启用并返回 `pyramid` 溯源对象。
  - **L2**：`tmv_autoseg` 增加 `pyramid: { mode?, volumes?: [{path, offset_vox?}], require_external?, gate? }`；`tmv_wedge` 增加 `emit_pyramid`。
  - **L3**：`tmv_pipeline` 注册文件型节点 `seg.autoseg_pyramid`（避免把 3 个 3D MRC 张量驻留 DAG 内存）与底层配准算子 `vol.register_scale_companion`。
- **增量溯源输出（100% 向后兼容）**：
  - `<labels>.autoseg.json` 追加 `pyramid: { mode, levels, rejected, triangleErrorBin4Vox, gateBypassed, droppedTrunks, completedStages, membraneFusionGridA, peakRssMib }`。
  - `<labels>.membrane_prov.tif`（可选 u8 同网格溯源栈：`0..5`）。
  - `<labels>.tracks.json` 每条轨迹增量追加 `verifiedOnBin`, `levelSource`, `discovery`（`"native"|"guidedSplit"|"unguided"|"coarseInherited"`）, `targetVerifiedZ`, `trunkReplicationZ`。

---

## 6. 开放风险（请 Stage 3 三方盲态评审重点猛攻！）

1. **R1（入口 `segment_file()` 与大 `bin1` 内存真实路径）**：现有 `autoseg::segment_file` 调用全量加载，若重构为 `memmap2` / slab 流式，需要同时兼容压缩 TIFF、非标准字节序 MRC 与 `MAPC/MAPR/MAPS` 轴置换——是否会引入过重重构风险，还是可以分层（标准 little-endian XYZ MRC 走 `mmap` 零拷贝，其余回退 `bigbuf::Buf`）？
2. **R2（`LogitVol` `i8` 量化对 `fuse_coarse_pyramid_ridge` 局部法向 Hessian 的精度影响）**：`1/16 = 0.0625` 量化台阶在平滑 `σ = 1.8 nm` 后的二阶导数上是否会产生伪脊峰或台阶噪声？还是 `f16`（60 MB）/ 局部滑窗 `f32` 更稳？
3. **R3（`G3/G4` 门禁阈值与未知子 ROI 周期微绒毛误锁边界）**：在低 SNR 原始 `bin1` WBP（Arm 1 类极端噪声）与强周期微绒毛阵列（间距 100 nm）并存时，`r_global >= 0.20`、`peak_ratio >= 1.5`、`r_delta >= 0.08` 是否存在误拒真实 `Nav34/40/42/43` 数据或放过周期跳格的风险？
4. **R4（`L2 unguided` 全域 `bin1` 扫描的计算时间与假阳性预算）**：在 `1024×1024×512` `bin1` 上 CPU 跑全域脊线扫描会不会突破 `1.5×` 耗时预算或在低 SNR WBP 上诱发 FP？是否应该设定严格的算力封顶或两级稀疏触发门？
5. **R5（`CoarseOnly` Z-cap 规则的几何误伤）**：微绒毛侧壁或囊泡侧面若恰好平行于失楔方向（`|n_z| >= cos 35°`）但周围没有足够大的 `>= 2000 nm²` `FineVerified` 连通域（比如小囊泡表面积仅 ~1200 nm²！），`2000 nm²` 门槛会不会误杀所有小囊泡的顶底盖？
6. **R6（外部 `bin2` OctaWedge 发现的 `SingleFilament` 在 `bin1` 上完全无信号时的归类歧义）**：当用户跑真 3 体积 `bin4+bin2+bin1` 时，一条在**已配准** `bin2` OctaWedge 上高置信（`vz=9.0`）、但在噪 `bin1` 上仅 `targetVerifiedZ=1.8` 的真实 F-actin，到底应该保留为 `SingleFilament (verifiedOnBin=2)` 还是降级？两者在 `bin1` 下游 STA 与可视化上边界怎么划才最诚实无坑？
