# 真多体积（bin4 + bin2 + bin1）OctaWedge → AutoSeg 级联继承金字塔：架构设计

本文是纯设计稿，未读代码、未跑实验：函数内部行为按 Context Pack 描述推定，所有阈值是待 Phase 1 标定的初值。

## 1. 核心论点与激进简化

**论点 1：金字塔是一等数据对象 `ScaleStack`，不是算法内部临时变量。**
OctaWedge 已经算出 bin4/bin2 复原体，AutoSeg 已经消费一座用 `box_bin` 合成的金字塔。缺的只是一个契约：每层要么是 `External`（真实去楔体积），要么是 `Synth`（`box_bin`）。单文件回退就是所有粗层都为 `Synth` 的 `ScaleStack`，因此全系统只有一条代码路径，回退不是分支。

**论点 2：跨层只传几何，不传强度。**
粗层向细层只交付世界坐标（Å）下的几何提议：膜的脊面（ridge crest）和丝的 polyline。厚度、亚像素定位和“是否存在”的判定都由细层在自己的体积、自己的 null 标定下完成。粗层有、细层证实不了的结构只能以显式 `CoarseOnly` / `UnresolvedBundle` 出现。这一条同时解决四个问题：

- staircase 膨胀：粗层厚度从不落到细网格上。
- Wiener 与 rawHF 强度不可比：强度不跨层。
- 极性翻转：只需在配准门里判一次符号。
- Transplanted-Prior：几何提议在细层找不到证据，自然落空。

**论点 3：配准的唯一输出是一个修正过的 `VolumeAffine`。**
把伴随体积的 `origin_a` 改写到 target 世界系后，下游不知道 offset、ROI 或“谁是谁的裁剪”。

**明确拒绝：**

- 新网络或重训 `TmvSegNet-M`。
- 非刚性或旋转配准。
- 强度融合出“超级体积”。
- Zarr/OME 新容器。
- 任意 N 层泛化（只做相对 target 的 ×2、×4）。
- 任何 bin1 全分辨率 `f32` logit 数组。
- f16 落盘。

## 2. 端到端架构与 Producer–Consumer 契约

```
tmv wedge ── train_pyramid_coarse / apply_physical
               │ FullData<[Buf;2]>（零额外推理）
               ▼
          PyramidSink ─► 3_clean/<stem>_<sfx>_wedge_x2.mrc, _x4.mrc
                        + <stem>_<sfx>_wedge.pyramid.json（最后 rename，作为 commit 点）
                        + <stem>.tomo.json 追加条目（companion_of）
───────────────────────────────────────────────────────────────
tmv autoseg ─► discover.rs（显式 > manifest > tomo.json > 3_clean glob）
             ─► register.rs（GridTx 求解 + G1–G6 门，逐层独立）
             ─► ScaleStack{ levels: [L2 target, L1, L0] 各为 External | Synth }
                  ├─► membrane：W 网格（10 Å）上 i8 logit 左折叠 → bin1 slab 流式精修
                  └─► rods：L0 trunks → L1 native + split → L2 residual → Ledger
             ─► labels.tif + membrane_prov.tif + tracks.json + autoseg.json
```

### 2.1 Producer（`wedge.rs`）

```rust
pub struct FullData<T>(T);            // 构造函数私有，仅全数据路径可调用
pub struct PyramidLevelOut { pub rel: u8 /*2|4*/, pub dims: [usize;3],
                             pub halves: FullData<[Buf;2]> }
pub trait PyramidSink { fn push(&mut self, l: PyramidLevelOut) -> Result<()>; }
```

- **无 `Check`**：`train_pyramid_coarse(.., sink)` 在每层递归的 `fill_wedge_low_dual` 之后，把 `[ca_out, cb_out]` 的所有权移交给 sink，替代原来的 `drop()`。
- **有 `Check`**：训练期传 `NullSink`。新增 `CoarseHierarchy::apply_physical_collect(dev, even, odd, dims, tilts, sink)`，在 L6703 这次本来就要做的全数据重放里，把各层粗输出 push 出去。
- **防泄漏靠类型**：`FullData::new` 只在这两处可见，held-out 缺视角的中间量在类型上无法落盘。
- **零额外开销**：两条路径都不增加训练或推理。

Sink 的落盘步骤：

1. 计算 `avg = 0.5(a+b)`。
2. 复用现有 Self-Wiener：对 `FSC_out(r)` 做单峰高斯拟合，施加到 `avg`。
3. 流式写 MRC mode 2，随即释放。

**Flavor 选择**：粗层默认只存 `wiener`，因为粗层的职责是衬度，且 Nav42 bin2 实测基线用的就是 `_wiener`。`tmv wedge --emit-pyramid wiener|raw|both|none` 可改。

**磁盘**：默认档增加 1/8 + 1/64 ≈ 14.1%，`both` 为 28%。

**MRC 头**：`ORIGIN` 等于 target 的 origin，spacing 为 `k·s_t`，`dims_c = floor(dims_f/2)` 逐级截断。

**Manifest `tmv.pyramid/1`**：

```json
{"schema":"tmv.pyramid/1","run_id":"…",
 "target":{"path":"…_wedge.mrc","bin":1,"spacing_a":3.813,"dims":[1024,1024,512],
           "origin_a":[0,0,0],"fp":"blake3:…"},
 "levels":[{"rel":2,"bin":2,"path":"…_wedge_x2.mrc","flavor":"wiener",
            "dims":[512,512,256],"grid_tx":{"k":2,"offset_vox":[0,0,0]},
            "fsc0143_a":32.6,"fp":"blake3:…"}, {"rel":4, …}],
 "check":{"active":true,"exported_from":"apply_physical_full"}}
```

- `fp = blake3(1024B header ‖ 等距 64 个 z-slice)`，用于检测 target 被重写后的陈旧伴随。
- 所有文件先写 `*.tmp` 再 `rename(2)`，manifest 最后写。没有 manifest 就等于没有金字塔，崩溃安全。
- `Tomogram` 追加 `#[serde(default)] companion_of: Option<String>`，UI 列表过滤掉这类条目。

### 2.2 发现优先级

逐层独立解析，允许混合（如 L0 为 External、L1 为 Synth）：

| 序 | 来源 | 几何来源 `GeomSource` |
|---|---|---|
| 0 | `--no-auto-pyramid-volumes` | 全 `Synth` |
| 1 | `--pyramid-volumes a.mrc,b.mrc`（按 spacing 自动排序）加可选 `--pyramid-offset path=x,y,z` | `Asserted` 或 `Searched` |
| 2 | `<target>.pyramid.json` | `Manifest`（offset 为 0） |
| 3 | `<stem>.tomo.json`：同 stem、`kind="wedge"`、`bin ∈ {2b, 4b}`、`phase_flipped` 一致，优先同 `method` | `Header` 或 `Searched` |
| 4 | `3_clean/<stem>_*_wedge*.mrc`，且 spacing 比通过 G1 | 同上 |

任一层找不到或没过门，该层降级为 `Synth{reason}`。

## 3. 物理配准与失配安全门

### 3.1 坐标数学

```rust
pub struct GridTx { pub k: u8, pub offset: [f32;3] }  // target 角点在伴随体素系中的位置
// 细 → 粗连续索引（体素中心约定）：
//   j = (i + 0.5)/k − 0.5 + offset
// 伴随 affine 改写（下游唯一可见产物）：
//   origin_c' = origin_t − offset · s_c
```

- **验证**：`k=2, offset=o` 时，细体素 {0,1} 的盒中心是 `origin_t + 0.5·s_c`，粗体素 `o` 的中心是 `origin_c' + (o+0.5)·s_c`，两者相等。
- **半体素漂移**：所有旧的 `i/k`、`i*k` 一律换成 `LevelGrid::{to_world, from_world}`。`j = i/k` 会漂 `(k−1)/(2k)` 个粗体素（bin4 为 0.375 voxel，约 5.7 Å）。
- **奇数维**：`dims_c = floor(dims_f/2)`，尾部细体素没有粗父。采样返回 `None`，语义是“无粗证据”，不是 0。

### 3.2 offset 求解

1. **`Manifest` / `Asserted`**：直接采用。
2. **`Header`**：
   - 两者 ORIGIN 都非零时，用 ORIGIN 之差。
   - 物理外延相等（差不超过 1 个粗体素）时，断言全视场 `offset=0`，**不搜索**。空间平移过的同尺寸 bin1 因此无法被“好心重配准”。
3. **`Searched`**：仅在 target 外延严格小于伴随且 ORIGIN 不可信时使用（Nav42 就是这种情形）。
   1. `P = box_bin^{log2 k}(T)`。
   2. P 和 C 同时再 box-bin `m` 倍，使 C 最长边不超过 256。两者做 DoG 带通（λ ∈ [max(4s_c, 50 Å), 400 Å]）并 z-score，然后做 masked NCC（Padfield FFT）。要求主峰与次峰（±2 voxel 外）之比不低于 1.5。
   3. 回到伴随分辨率，用 8 个 64³ 子块在 `±(m+1)` 范围内做直接 NCC 穷举，再做三点抛物线亚体素拟合。
   4. 离 `1/k` 整数倍不超过 0.1 时吸附。裁剪发生在细网格整数体素上，所以 offset 一定是 `1/k` 的倍数。
   - Nav42 预期解为 `[256, 768, 32]`，耗时秒级，内存低于 1 GB。分数 offset 天然支持，因为下游全走世界坐标加三线性采样。

### 3.3 安全门

始终执行，包括 `Manifest` 路径。统一在 P 与 C 的同一带通上计算：

| 门 | 判据 |
|---|---|
| G1 尺度 | `\|s_c/(k·s_t) − 1\| ≤ 0.005`，且两者 `spacing_calibrated`（否则只接受显式指定） |
| G2 包含 | target 盒有不少于 98% 落在伴随盒内 |
| G3 全局 | `\|ncc0\| ≥ 0.15` 且 `psr ≥ 8` |
| G4 块投票 | 约 64 nm 立方块，信息块不少于 8 个；其中不少于 70% 的块在 ±3 voxel 内局部 argmax 满足 `‖δ‖∞ ≤ 1` 且 `ncc_b ≥ 0.08`；`‖median δ‖∞ ≤ 0.5` |
| G5 极性 | `ncc0 < 0` 且其余门通过时，伴随取负，并记 `polarity_flipped` |
| G6 指纹 | manifest 中的 `fp` 与文件一致 |

- **psr 定义**：`psr = (ncc0 − median(ncc_decoy)) / (1.4826·MAD)`，decoy 是 32 个 `‖δ‖ ≥ 16` 粗体素的循环平移。
- **信息块定义**：C 的块方差不低于 0.25 倍中位块方差。真空和冰区不参与投票。
- **误拒率估计**：512²×256 在该带通内的有效独立样本约 5×10⁵，null 的 σ 约 0.0015。即使 raw bin1 WBP 的 `ncc0` 只有 0.15，也约为 100σ。psr 自标定，不依赖绝对衬度。
- **检出能力**：相位随机、纯噪声或异源 bin1 的 `ncc0` 约为 0，被 G3 拒。平移不小于 0.5 粗体素的 bin1 被 G4 拒。小于 0.5 粗体素的漂移由融合阶段的 ±1 voxel 脊吸附吸收。
- **局部降级**：G4 的块图保留为 `align_trust`，不可信块内粗先验局部禁用。
- **链式校验**：分别校验 bin2↔bin1 和 bin4↔bin2；bin2 为 `Synth` 时改校验 bin4↔bin1。

## 4. 级联融合算法

### 4.1 膜

**关键事实**：`TmvSegNet-M` 对 `<9 Å/px` 的输入本来就重采样到 `PIXEL_A=10`。网络从不看细于 10 Å 的数据，所以 bin1 网格上的 logit 不含任何额外信息。4 × 2.15 GiB 的 OOM 纯属上采样浪费。

**工作网格 W**：与 target 外延对齐的 10 Å 网格。Nav42 ROI 为 390×390×195，f32 约 119 MB。logit 量化为 `i8`（clamp ±8，步长 1/16）：

```rust
pub struct LogitVol { pub g: VolumeAffine, pub q: Vec<i8> }
```

全 bin2 的 W 为 1171²×244，每个数组约 335 MB。

**步骤：**

1. **逐层独立推理**：
   - `l4`：bin4 原生推理（15.25 Å 落在 9–16.5 Å 范围内，`use_native_tmv`），三线性重采样到 W。
   - `l2`、`l1`：各自体积重采样到 10 Å 后分块推理。bin1 用 `memmap2` 读取，按 slab 降采样，全程不整体载入。
   - 每层单独过现有可信度门（`frac ∈ [0.0003, 0.35]` 且 sheetness ≥ 1.05）。不过的层退出折叠。
2. **左折叠**，复用现有函数，只是把粗输入从合成的换成真实的：
   - `f42 = fuse_coarse_pyramid_ridge(l2, l4)`
   - `f = fuse_coarse_pyramid_ridge(l1, f42)`
3. **逐体素晋升规则**（粗层只贡献脊面）。全部满足才晋升：
   - `l_c(v) ≥ +1.0`。
   - `v` 是 `l_c` 沿 Hessian 主法向 `n` 的非极大值抑制脊点。
   - 沿 `n` 的 ±1 粗体素内存在细层脊点 `v'`，且 `l_f(v') ≥ −0.75`。晋升落在 `v'` 上，即吸附到细层脊，消除 staircase 和残余漂移。
   - `!is_cleft_sandwiched(l_f, v')`。cleft 否决永远在更细层上评估，保护 12–15 nm 的间隙。
   - `align_trust(v)` 为真。
4. **粗层有、细层无（`l_f < −0.75`）** 时成为 `CoarseOnly`，必须同时满足以下三条，否则丢弃：
   - `|n_z| ≥ cos 35°`。这是细层缺失楔必然看不见的顶盖和底盖。
   - 与某个 `FineVerified` 连通域测地相连，且该连通域面积不小于 2000 nm²。
   - cleft 否决通过。
   - 画出的厚度固定为名义 5 nm，绝不使用粗层厚度。
5. **bin1 精修与添加**（slab 流式，z=64 加 halo 12，xy tile 512²）：
   - 把 W 上的 `f` 三线性上采样到 tile。
   - 只在距 W 掩膜 `|d| ≤ 6 nm` 的窄带内，用 bin1 的 Hessian sheetness（σ=1.9 nm）沿法向重定位边界。
   - bin1 添加漏项：对窄带外的 sheetness 脊做 `recover_sheet_geodesic`，种子只取已验证掩膜，标记为 `FineAdded`。
   - 直接写出 `u8` 标签。

**溯源层 `*.membrane_prov.tif`（u8）**：`1=FineVerified(bin1)`、`2=MidVerified(bin2)`、`3=CoarseSupported`、`4=CoarseOnly`、`5=FineAdded`。

**下游约定：**

- 丝的膜排除掩膜只使用 prov ∈ {1,2,3,5} 并膨胀 2 nm。`CoarseOnly` 不能否决丝，防止粗膜吞掉 F-actin。
- 囊泡记录带 `closedByCoarseOnlyFrac`。

**峰值 RSS 估算（Nav42 三体积）**：W 数组约 0.5 GB，tile 临时量约 0.6 GB，u8 标签 0.5 GB，mmap 页可回收。预计不超过 6 GB，待实测。

### 4.2 丝

**层映射**（`rods.rs:2573–2760` 的状态机不变，只把 `box_bin_volume` 调用换成 `stack.level(i)`）：

| 层 | 来源 | 流程 | 产出 |
|---|---|---|---|
| L0 | External bin4 | `build_classical_v5_evidence` → `trace_filament_polylines` | `coarse_trunks`（`UnresolvedBundle` / `CoarseInherited`，ID 100_000+） |
| L1 | External bin2 | 全 136° `Native` 通道（保留 70° Arp2/3 分支）加 `Env_L0`（12 nm）内的 `extract_coarse_prior_splits` | `Native`、`CoarsePriorSplit` |
| L2 | target bin1 | mmap ROI 裁剪（guide 加 20 nm pad）→ `build_bin1_fine_evidence_roi` → `extract_fine_residual_splits`（5.0 / 5.4 nm） | `FineResidual` |

- **target 为 bin2 时**：L0 为 External bin4，L1 为 target，沿用 `CoarsePriorAndNativeSplit`。
- **L2 的 ROI**：内存有界性已由现有 ROI 机制保证。
- **bin1 添加漏项（Phase 3）**：对 L1 未认领区域做 bin1 分块 native 扫描。显著性按 tile 数做 Bonferroni 校正，标记为 `FineResidual` 且 `parent=None`。

**归一化：**

- 每层体积先按 G5 做极性规范化，再做 `z = (x − median)/(1.4826·MAD)`。
- 每层的 `verify_filt` 阈值只用本层的 null 标定。
- polyline 一律以 target 世界系的 Å 存储，层间只通过 `LevelGrid` 换算。

**零假阳性的三道防线：**

1. §3.3 的全局门。
2. 任何 `SingleFilament` 必须在**它自己那层**的体积上通过 `verify_filt`。这是现有不变量，继续保持。
3. 新增 trunk 复现检验 `trunk_replicated()`：
   - 把细层体积低通到粗层带宽，沿 trunk polyline 取管状积分（半径 6 nm）。
   - 对照侧移 ±15 和 ±30 nm 的 4 条 decoy。
   - z < 2.0 的 trunk 不输出，连 `UnresolvedBundle` 也不输出，并计入 `droppedTrunks`。
   - 这道防线保证即使门被 `--pyramid-gate off` 绕过，移植来的粗先验在噪声 bin1 上也是 0 条轨迹。

**`ParentCoverageLedger`**：语义不变，仍是 4 nm 弧长桶、只统计 `SingleFilament` 子代、不小于 24 nm 的未覆盖段显式输出为 `UnresolvedBundle`。父代现在来自真实 bin4。新增的轨迹字段见 §5.2。

## 5. 接口与失败陷阱

### 5.1 CLI

```
tmv autoseg <target.mrc> --out labels.tif [--classes membrane,filament]
    [--pyramid-volumes <p1>[,<p2>]]      # 等价于可重复的 --coarse-vol <p>
    [--pyramid-offset <path>=x,y,z]      # 粗体素单位，Asserted
    [--no-auto-pyramid-volumes]
    [--pyramid-gate strict|off]          # off 仅供消融，结果打 gateBypassed
tmv wedge … [--emit-pyramid wiener|raw|both|none]    # 默认 wiener
tmv pyramid check <target> <companion>…              # 只跑发现和门，输出 JSON
```

### 5.2 Rust 结构与输出字段

```rust
pub enum PyramidMode { Auto, Explicit(Vec<CompanionSpec>), Off }
pub struct CompanionSpec { pub path: PathBuf, pub offset_vox: Option<[f32;3]> }
pub struct PyramidOpts { pub mode: PyramidMode, pub gate: GatePolicy }  // AutoSegOpts.pyramid，Default = Auto + Strict
pub enum LevelSource { External{ path, flavor, tx: GridTx, geom: GeomSource, gate: GateReport },
                       Synth{ reason: SynthReason } }
pub struct ScaleStack { pub levels: Vec<Level> }   // [target, ×2, ×4]
```

`.autoseg.json` 追加：

```json
"pyramid":{"mode":"auto","levels":[
  {"bin":1,"source":"target"},
  {"bin":2,"source":"external","path":"…","flavor":"wiener","geom":"searched",
   "offsetVox":[256,768,32],"gate":{"ncc0":0.41,"psr":212,"blockAgree":0.93,"polarityFlipped":false}},
  {"bin":4,"source":"synth","reason":"gate_failed:G4","gate":{…}}],
 "fallback":false,"gateBypassed":false,"droppedTrunks":0}
```

`.tracks.json` 每条轨迹追加：

- `verifiedOnBin: 1|2|4`
- `levelSource: "external"|"synth"`
- `trunkReplicationZ`

全部为可选字段，旧读者不受影响。

### 5.3 Desktop 与 MCP

- **Desktop**：零配置。
  - `autoseg_run` 结果带徽章，例如“真实 3 体积金字塔 ✓”或“单文件回退：bin4 未过对齐门（G4）”。
  - `tomo_wedge` 增加“保存金字塔伴随（+14% 磁盘）”复选框，默认勾选。
- **MCP L1** `tmv_autoseg{input, classes}`：全自动。
- **MCP L2**：增加 `pyramid:{mode:"auto"|"explicit"|"off", volumes:[{path, offset_vox?}], gate}`。
- **MCP L3** `tmv_pipeline`：wedge 步骤带 `emit_pyramid`，autoseg 步骤通过 manifest 隐式衔接。
- 三层的返回都带 `pyramid` 报告。

### 5.4 失败陷阱

| # | 陷阱 | 缓解 |
|---|---|---|
| 1 | 层间极性翻转（外部重建反衬度） | G5 符号判定后取负。强度不跨层 |
| 2 | Wiener 与 rawHF 的谱不匹配让阈值失效 | 逐层 MAD 归一化加逐层 null。manifest 记录 `flavor` |
| 3 | 奇数维或 `i/k` 半体素漂移 | 统一用 `LevelGrid`。单测覆盖 dims 为 `[1023,1025,511]` 的往返。尾体素采样返回 `None` |
| 4 | bin1 峰值 RSS 爆炸 | W 网格加 `i8` logit、mmap、slab 流式。CI 用 `getrusage` 做 RSS 断言 |
| 5 | `Check` 的 held-out 泄漏 | `FullData<T>` 类型门。训练期用 `NullSink`。单测断言 Check 下 sink 只被 `apply_physical_collect` 调用 |
| 6 | 粗膜掩膜吞掉细丝 | 粗层只给脊面，厚度固定 5 nm。`CoarseOnly` 不进入丝的排除掩膜 |
| 7 | target 被重写后伴随陈旧 | G6 的 `fp` 不符时降级为 `Synth{stale}` |
| 8 | 周期性结构（微绒毛阵列间距 100 nm）导致搜索锁到错误周期 | 要求主峰与次峰比不低于 1.5，再加 G4 块投票。失败时要求用户提供 `--pyramid-offset` |
| 9 | 同尺寸但被平移的 bin1 被搜索“修好” | 外延相等时断言 `offset=0`，禁止搜索 |
| 10 | 写盘中途崩溃留下半截伴随 | `*.tmp` 加 `rename`，manifest 最后提交 |
| 11 | `z_offset` / `thickness` 语义与假设不符 | 第 3、4 级发现不从这两个字段推导 offset，一律走 `Header` 或 `Searched` 再过门 |

## 6. 分阶段实现与验收

| Phase | 内容 | 文件 | 约 LoC |
|---|---|---|---|
| 0 行为不变的重构 | `ScaleStack`（只有 `Synth`）和 `LevelGrid`。`rods.rs`、`pyramid.rs`、`membrane` 改为从 stack 取层 | 新 `autoseg/scale_stack.rs`；改 `rods.rs`、`pyramid.rs`、`membrane/mod.rs`、`grid.rs` | 450 |
| 1 生产、发现与门 | `PyramidSink`、`FullData`、`apply_physical_collect`、manifest、`companion_of`、发现、配准、`tmv pyramid check` | `wedge.rs`、`tomo/dataset.rs`；新 `autoseg/{discover,register}.rs`；`cli.rs` | 950 |
| 2 多体积融合 | W 网格 `LogitVol`、左折叠、`CoarseOnly`、prov 层、slab 精修、丝的 External 层、`trunk_replicated` | `membrane/mod.rs`、`sheets.rs`、`rods.rs`、`bridge.rs` | 1100 |
| 3 接口与消融 | Desktop 徽章、MCP 三层、`tmv bench pyramid-ablation`（一键 6 臂）、bin1 native 添加 | `desktop.rs`、`mcp/*`、`ui/pro/*` | 600 |

**单元测试：**

- `roi_offset_roundtrip`：从合成体裁出 `[256,768,32]`，搜索必须精确找回；半整数 offset 也要覆盖。
- `odd_dim_affine`：奇数维往返。
- `gate_rejects_{phase_random, shifted_3vox, other_tomo, noise}`。
- `gate_accepts_raw_wbp_bin1`：在 4 个 lamella 上误拒为 0。
- `check_no_leak`：`Check` 下的类型门与调用路径。
- `transplanted_null_zero_fp`：分别在门开启和 `--pyramid-gate off` 下运行。
- `fold_no_cleft_bridge`：合成 12 nm 间隙。
- `coarse_only_fixed_thickness`。
- `synth_stack_bit_identical`：Phase 0 的回归。

**验收指标（目标值，不是实测）：**

- **Phase 0**：现有单测全绿，Arm 1、3、4 的输出逐位不变。
- **Phase 1**：
  - wedge 墙钟增加不超过 2%。
  - 磁盘增加不超过 15%。
  - Nav42 的 offset 解为 `[256,768,32]`。
  - 配准加门的耗时不超过 10 s。
- **Phase 2，Arm 5**：
  - 膜：`FineVerified + MidVerified` 折合 bin2 体素数不低于 Arm 3 的 95%（≥ 2.10 M），cleft 桥接数为 0。
  - 丝：`singleFilament` 不少于 90 条，总长不低于 12,395 nm（不劣于 Arm 3），且 `FineResidual` 多于 Arm 4。
  - 资源：峰值 RSS 不超过 12 GB，全 bin2 加 bin4 不超过 16 GB；CPU 耗时不超过 Arm 4 的 1.5 倍。
- **Arm 6a / 6b**：
  - 膜体素为 0，轨迹为 0。
  - 6b 的 `.autoseg.json` 必须出现 `source:"synth"` 和 `reason:"gate_failed:*"`。
  - `--pyramid-gate off` 下仍是 0 条轨迹，且 `droppedTrunks > 0`。