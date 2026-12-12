# Stage 1 独立架构设计 — Party A（Host Agent）

> **主题**：True Multi-Volume (`bin4 + bin2 + bin1`) OctaWedge → AutoSeg Cascading Inheritance Pyramid  
> **隔离声明**：本方案完全基于 `00_context_pack.md` 独立撰写，撰写时未读取 Party B（Claude）或 Party C（Codex）任何输出。

---

## 1. 核心论点与架构边界（Core Thesis & Radical Simplification）

### 1.1 最锋利的架构洞见：**物理尺度分工 + 零额外训练金字塔伴生输出 + 强验证物理坐标系（Scale-Role Separation with Zero-Cost Pyramid Emission）**
当前 `OctaWedge` 与 `tmv autoseg` 之间存在一道人为的“单文件墙”：`OctaWedge` 在 `wedge.rs::train_pyramid_coarse` 里**已经**逐级算出了高质量、大感受野的 `bin4`（~98 nm FOV）与 `bin2`（~49 nm FOV）去楔半体积 `[ca_out, cb_out]`，用完即丢；而 `tmv autoseg` 却只能读入单个 `bin1` 文件再粗暴 `box_bin` 降采样，白白丢掉了 `bin4/bin2` 独立去楔的 Z 轴缺失楔闭合优势与高信噪比。同时，`membrane/mod.rs` 对 `bin1` 直接在全分辨率 `1024×1024×512` 网格上物化 4 份 `f32` logit 场（~8.6 GiB），既浪费内存又产生粗尺度马赛克外扩。

本设计的核心统一抽象是 **3 槽物理尺度栈 `PyramidStack { coarse: L0(~15Å), mid: L1(~7.5Å), fine: L2(~3.8Å) }`**：
1. **生产者零成本化**：`OctaWedge` 在一次 `bin1`/`bin2` 训练推理中，零额外 GPU 训练步数地持久化全数据伴生粗尺度体积（`wiener` 优先）与轻量级 `<target>.pyramid.json` 清单，严格避开 `Check` 留出视图泄漏。
2. **消费者统一抽象**：`autoseg` 的膜检测与细丝检测都面向同一个经过**物理坐标配准 + 跨尺度带通 NCC 防错位门禁**认证的 `ResolvedScalePyramid` 运行：有外部真去楔伴生图就用真去楔图，没有或校验失败就无缝回退到 `InternalBoxBin`。
3. **精细尺度主权 + 有界内存（Fine-Scale Authority & Bounded Memory）**：
   - **膜分割**的所有跨尺度 logit 融合（`bin4 → bin2 → bin1`）统一收敛在 **`~10 Å/px` 物理融合网格 `M_mem`**（120 MB 而非 8.6 GiB！），最终仅通过 **Z-slab 流式窄带（±2.5 nm）`bin1` 边界锐化**映射回 `bin1` 掩膜，彻底根治 OOM 与粗体素阶梯吞噬邻近肌动蛋白的问题。
   - **细丝分割**保持 `L0(bin4真去楔) → L1(bin2真去楔全136向+引导劈分) → L2(bin1真去楔ROI高频补漏+亚纳米居中)` 的逐级增量继承，严格区分“目标尺度实证单丝 (`SingleFilament`)”与“仅粗尺度束状主干 (`UnresolvedBundle`)”。

### 1.2 明确拒绝构建的过度设计
- **拒绝非刚性/弹性 3D 配准**：同一倾转序列的多 bin 重构只存在刚体/轴对齐裁剪与整数/半体素偏移，不引入复杂弹性形变场。
- **拒绝全分辨率 `bin1` 多份 `f32` 全局场常驻内存**：严禁同时分配 `l_fine` / `l_c` / `fused` / `c_smooth` 全尺寸 `bin1` 数组。
- **拒绝跨尺度无门禁硬并集（Blind OR-Union）**：粗尺度掩膜/轨迹绝不允许未经对齐检验、缝隙否决（cleft veto）与细尺度实证检查就强行覆盖 `bin1`。
- **拒绝新建多尺度神经网络权重**：100% 复用现有 `tmv-seg-m-v1.safetensors`、3D Hessian、Classical v5 与可选 `TmvSegNet-F`。

---

## 2. 端到端架构与生产者-消费者契约

```
┌────────────────────────────────────────────────────────────────────────────┐
│ Producer A: OctaWedge (wedge.rs + pipeline.rs)                             │
│  train_pyramid_coarse / hier.apply_physical_all (FULL tilts only!)         │
│   ├─ L0 bin4 [ca_out, cb_out] ─▶ avg / Self-Wiener ─▶ *_wedge_pyr_b4.mrc   │
│   ├─ L1 bin2 [ca_out, cb_out] ─▶ avg / Self-Wiener ─▶ *_wedge_pyr_b2.mrc   │
│   └─ L2 bin1 [raw, wiener]    ─▶ primary .mrc + <primary>.pyramid.json     │
│                                  + Tomogram.pyramid_companions (tomo.json) │
└───────────────────────────────┬────────────────────────────────────────────┘
                                │ (or Producer B: independent bin4/bin2/bin1)
                                ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ Scale Resolver & Safety Firewall (autoseg/multiscale.rs)                   │
│  Priority: 1. Explicit CLI/MCP -> 2. .pyramid.json -> 3. .tomo.json        │
│            -> 4. 3_clean/ sibling scan -> 5. InternalBoxBin fallback       │
│  For each candidate companion C vs target F:                               │
│   [VolumeAffine check] -> [Exact FOV or FFT-NCC Sub-ROI Offset Recovery]   │
│   -> [Band-Limited Global + Octant NCC + Peak Sharpness + Polarity Gate]   │
│   -> Accepted(AlignedScale) | Rejected(reason logged in .autoseg.json)     │
└───────────────┬─────────────────────────────────────────┬──────────────────┘
                ▼                                         ▼
┌───────────────────────────────────────┐ ┌──────────────────────────────────┐
│ Membrane 3-Scale Cascade (sheets.rs   │ │ Filament 3-Scale Cascade         │
│  + membrane/mod.rs)                   │ │ (rods.rs + pyramid.rs)           │
│  M_mem (~10 Å/px, ~120 MB):           │ │  L0 (bin4): coarse_trunks (Env0) │
│   1. bin4 native -> L_b4              │ │  L1 (bin2): 136° Native +        │
│   2. bin2@10Å -> L_b2                 │ │     Env0 guided split (Split)    │
│      + cleft-safe ridge fuse(L_b4)    │ │  L2 (bin1 ROI + cortex shell):   │
│   3. bin1@10Å -> L_b1                 │ │     sharp DoG(1.5/2.6nm)         │
│      + additive missed sheets &       │ │     FineResidual split + ±1.5nm  │
│        cleft veto -> geodesic recover │ │     ridge snap + target_vz audit │
│  Z-slab streaming to bin1 (64 MB):    │ │  ParentCoverageLedger (4nm) ->   │
│   ±2.5 nm shell bin1 edge sharpening  │ │   SingleFilament vs Unresolved   │
└───────────────────────────────────────┘ └──────────────────────────────────┘
```

### 2.1 OctaWedge 中间金字塔尺度持久化（`wedge.rs` & `pipeline.rs`）

#### 关键防泄漏不变量（`wedge::Check` Safety）
在 `wedge.rs:6628–6716` 中：
- 若 `check.is_none()`：`train_pyramid_coarse` 直接在**完整** `even/odd` 半体积上运行并返回 `[ca_out, cb_out]`。
- 若 `check.is_some()`：`train_pyramid_coarse` 先在**剔除留出倾转角**的 `c.even/c.odd` 上训练并返回缓存；直到 L6703 才调用 `hier.apply_physical(dev, even, odd, dims, tilts)` 对**完整** `even/odd` 推理。
- **契约规则**：**严禁导出 `check` 阶段的 `[ca_out, cb_out]`！**
  - 在 `HalvesDual` 中新增字段：
    ```rust
    pub struct PyramidLevelOut {
        /// Relative integer binning vs primary output (2 = bin2 when target is bin1; 4 = bin4).
        pub bin_rel: usize,
        pub dims: [usize; 3],
        pub f_cut_out: f32,
        /// Full-bandwidth average 0.5*(ca + cb) in physical units.
        pub raw: crate::bigbuf::Buf,
        /// Zero-retrain Self-Wiener companion computed from [ca, cb] FSC_out(r).
        pub wiener: Option<crate::bigbuf::Buf>,
    }
    ```
  - 给 `HalvesDual` 增加 `pub pyramid_levels: Vec<PyramidLevelOut>`，由 `cfg.save_pyramid_levels: bool`（在 `halves_config()` 中默认 `true`！）控制。
  - **零额外训练实现**：
    - `check.is_none()` 时，在 `train_pyramid_coarse` 每一层 `apply_coarse` 得出 `(ca_out, cb_out)` 后、丢弃前，顺手合成 `raw = 0.5*(ca_out+cb_out)` 与可选 `wiener = self_wiener_from_halves(&ca_out, &cb_out, small)` 存入 `levels: Vec<PyramidLevelOut>`（仅在 `depth` 合法时保留，约占主输出 14% 空间，使用 `bigbuf::Buf` 不压爆 RAM）。
    - `check.is_some()` 时，`train_pyramid_coarse` 设 `collect_levels = false`（不保留缺角结果）；到 L6703 时将 `hier.apply_physical(...)` 升级为 `hier.apply_physical_with_levels(...)`，在一次自底向上推理完整 `even/odd` 时自然产出每一层的 `[ca_out, cb_out]` → 合成 `PyramidLevelOut`！**零额外训练、零额外推理、100% 无留出视图泄漏。**

#### 落盘命名、Sidecar Manifest 与 `Tomogram` 注册
- 文件格式：继续写标准 **MRC Mode 2 (`f32`)**（保证 ChimeraX / IMOD / `tmv` 100% 零兼容问题；磁盘开销仅 `1/8 + 1/64 = 14.1%`，如 2.0 GiB `bin1` 仅增加 288 MiB）。
- 落盘路径（在 `pipeline.rs::wedge` 中，写入 `3_clean/`，并且 `wedge_d1` 示例也复用同一 writer）：
  - 主全带宽输出：`<suffix>_wedge.mrc`
  - 主 Wiener 展示输出：`<suffix>_wedge_wiener.mrc`
  - 伴生粗尺度输出（按 `variant` 对应）：
    - `<suffix>_wedge_pyr_b{bin_rel}.mrc`（全带宽）
    - `<suffix>_wedge_wiener_pyr_b{bin_rel}.mrc`（Self-Wiener，默认优先供 `autoseg` 使用）
  - 写入轻量级 JSON sidecar `<primary_path>.pyramid.json`（同时为 `_wedge.mrc` 和 `_wedge_wiener.mrc` 各写一份指向同 variant 粗尺度的 sidecar，体积 < 1 KB）：
    ```json
    {
      "schema": "tmv.octawedge.pyramid.v1",
      "primary": { "path": "Nav42_b1_wedge_wiener.mrc", "dims": [1024,1024,512], "apixA": [3.813,3.813,3.813], "originA": [0,0,0], "variant": "wiener" },
      "levels": [
        { "binRel": 2, "path": "Nav42_b1_wedge_wiener_pyr_b2.mrc", "dims": [512,512,256], "apixA": [7.626,7.626,7.626], "originA": [0,0,0], "fCutOut": 0.312, "variant": "wiener" },
        { "binRel": 4, "path": "Nav42_b1_wedge_wiener_pyr_b4.mrc", "dims": [256,256,128], "apixA": [15.252,15.252,15.252], "originA": [0,0,0], "fCutOut": 0.405, "variant": "wiener" }
      ]
    }
    ```
  - 注意：`path` 优先存**相对于 sidecar 所在目录的相对路径**，这样整个项目文件夹拷贝到外接盘或 Colab Drive 后仍 100% 可解析！
  - 在 `tomo/dataset.rs::Tomogram` 中新增向后兼容的可选字段：
    ```rust
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pyramid_companions: Vec<PyramidCompanion>,
    ```
  - **独立多 bin 重构支持**：若用户先后用 `tmv` 对同一倾转序列分别跑了 `bin4`、`bin2`、`bin1` OctaWedge，`2_tomograms/<stem>.tomo.json` 的 `tomograms` 数组里会存在多条 `kind == "wedge"` 记录（不同 `bin`、`z_offset`、`thickness`），自动发现层可直接利用它们！

### 2.2 自动发现优先级（Deterministic Discovery Order）
给定主输入 `target_path`（其物理间距记作 `a_target`）：
1. **关闭开关**：`opts.pyramid_volumes_mode == PyramidVolumesMode::Off` 或 `filament_pyramid == Off` → 跳过外部伴生发现（仍可走单文件内部 `box_bin`）。
2. **显式覆盖（最高优先级）**：CLI `--pyramid-vols <p1,p2>` 或 `--coarse-vol <p>` / `--mid-vol <p>`（或 MCP L2 参数）。按像素间距自动归槽到 `coarse (~11.5–22 Å/px)` 或 `mid (~6.0–11.5 Å/px)`；任何显式传入体积都**必须**通过第 3 节配准与 NCC 门禁。
3. **同目录 Sidecar Manifest**：检查 `<target_path>.pyramid.json`（如 `foo_wedge_wiener.mrc.pyramid.json`），加载同 variant 的 `levels`。
4. **项目 `<stem>.tomo.json` 关联发现**：从 `target_path` 向上最多找 2 层定位 `2_tomograms/*.tomo.json`（匹配 `tomograms.iter().any(|t| same_file(&t.path, target_path))`），收集同一 `Dataset` 中所有 `kind == "wedge"` 且 `apix_candidate > 1.5 * apix_target` 的粗尺度体积（优先同 `wiener`/`raw` variant、同 `sloped`，并读取两者 `z_offset` / `thickness` 计算精确 Z 物理原点差！）。
5. **同目录受限命名发现（仅同 stem 前缀）**：若既无 sidecar 又无 `.tomo.json`，仅扫描同目录下与 `target_path` 共享前导 stem（剔除 `_bin1`/`_3p81A` 等 token 后匹配）且像素尺寸接近 `2×` 或 `4×` 的 `.mrc`；**绝不**胡乱抓取目录中无关样品，且全部受第 3 节严格门禁约束。
6. **无可用/全部被拒 → 无缝单文件回退**：记录 `scaleSources` 与 `rejectedCompanions` 于 `.autoseg.json`，自动启用现有 `box_bin_volume` 内部金字塔。

---

## 3. 物理配准、子 ROI 对齐与防错位安全门禁

### 3.1 统一物理坐标系与精确映射
采用 `grid.rs::VolumeAffine` 的半体素中心契约：
$$\mathbf{w}(\mathbf{v}) = \mathbf{o} + (\mathbf{v} + 0.5)\odot \mathbf{a}, \qquad \mathbf{v}(\mathbf{w}) = (\mathbf{w} - \mathbf{o})\oslash \mathbf{a} - 0.5$$
对于任意候选粗尺度体积 `C`（尺寸 $N_C$, 间距 $\mathbf{a}_C$, 原点 $\mathbf{o}_C$）与目标细尺度体积 `F`（尺寸 $N_F$, 间距 $\mathbf{a}_F$, 原点 $\mathbf{o}_F$），令尺度比 $r_d = a_{C,d} / a_{F,d}$（要求 $r_d \in [1.5, 5.0]$ 且各向同性比差 $< 5\%$）。

存在三种几何情形，按确定性顺序判定：
- **Case A（精确全视野金字塔，例如 OctaWedge sidecar 或同视野多 bin）**：
  - 条件：$|N_{F,d} / r_d - N_{C,d}| \le 1.5$（兼容奇数尺寸 `dims / 2` 截断）且 $\|\mathbf{o}_F - \mathbf{o}_C\|_\infty \le 0.5 \max(\mathbf{a}_C)$。
  - 映射：偏移 $\Delta \mathbf{v}_C = (0, 0, 0)$，物理边界截断完全由 `VolumeAffine` 精确保持（注意：偶数 bin 截断发生在高索引端，`origin_a` 严格不变！）。
- **Case B（带标定原点或 `.tomo.json` 几何的已知子 ROI）**：
  - 条件：MRC `ORIGIN` 非全零（或从 `.tomo.json` 中两个 `Tomogram` 的 `z_offset` / `thickness` 计算出相对原点），且 `F` 的物理包围盒覆盖在 `C` 内部 $\ge 80\%$。
  - 映射：直接由 $\Delta \mathbf{v}_C = (\mathbf{o}_F - \mathbf{o}_C) \oslash \mathbf{a}_C$ 截取 `C` 对应物理窗口，再送入 3.2 节门禁（允许 `±2` 粗体素局域 NCC 微调以修正整数四舍五入）。
- **Case C（无标定 `ORIGIN=[0,0,0]` 的外部裁剪子 ROI，如 `Nav42 bin1 1024×1024×512` 位于 `bin2 1536×1536×320` 内部）**：
  - 条件：$\mathbf{o}_F = \mathbf{o}_C = \mathbf{0}$，且存在某轴 $N_{F,d} \cdot a_{F,d} < 0.92 \cdot N_{C,d} \cdot a_{C,d}$（明确为子 ROI），且用户未指定 `--roi-offset`。
  - **确定性快速 3D FFT-NCC 偏移恢复（< 0.8 s）**：
    1. 将 `F` 通过 `box_bin`/重采样降到与 `C` 相同的物理间距 $\mathbf{a}_C$ 得 `F_c`（如 `512×512×256`）。
    2. 为速度，若 `C` 体素数 $> 16\text{M}$，将 `C` 与 `F_c` 再同时 `2×` 降采样到探索网格 `S`（如 `768×768×160` 降为 `384×384×80`，`F_c` 降为 `256×256×128` 裁剪或零填充对齐）。
    3. 对 `C_s` 与 `F_s` 做 3D 带通滤波（高通去均值/大背景坡度 $\sigma_{\text{hp}} = 25\text{ nm}$ + 低通抗 `bin1` 噪声 $\sigma_{\text{lp}} = 3.0\text{ nm}$），用现有 `crate::fft::Fft` 计算有效重叠区内的快速局部零均值归一化互相关（或基于积分图 + FFT 互相关），找到峰值偏移 $\hat{\Delta}_s$ 及次峰高度。
    4. 映射回 `C` 原生网格并在 $\pm 3$ 粗体素邻域内精确评估真实零均值 NCC，锁定最优整数偏移 $\hat{\Delta}_C = (\Delta x_C, \Delta y_C, \Delta z_C)$（在 `Nav42` 上将精确恢复 `[256, 768, 32]`！）。
    5. 同时支持用户显式 `--roi-offset x,y,z`（或 `x,y,z` 物理 Å）绕过盲搜，但**依然强制执行 3.2 节验证门禁**！

### 3.2 双层防错位与极性安全防火墙（Anti-Transplanted-Prior Gate）
在任何伴生体 `C`（无论是自动发现、sidecar 还是用户显式传入）进入分割流水线前，**必须在重叠物理区域上以目标体 `F` 为基准执行以下 4 项刚性量化校验**：
1. **共尺度带通重采样**：将 `F` 抗混叠降采样至 `C` 重叠子网格 $G_C$（若 $G_C$ 体素数 $> 8\text{M}$，再均匀降采样至 $\le 8\text{M}$ 用于检验），对两者均施加相同物理带宽带通（抑制 DC 背景斜率、高通截止 $80\text{ nm}$、低通 $\sigma = \max(1.2 a_C, 2.5\text{ nm})$），并做 `4.5 * tanh(z / 4.5)` 软限幅防止单个金颗粒主导相关性！
2. **极性校验（Polarity Sign Check）**：计算全局零均值相关 $r_{\text{global}}$。
   - 若 $r_{\text{global}} \le -0.25$：判定伴生体极性与目标体相反（例如某次外部处理反相了密度）。**默认不静默反转**，而是记录警告并自动对伴生体取反后重测（仅当 $|r_{\text{global}}|$ 与分块校验全过时接受，并标注 `polarityFlipped: true`；或通过 `--strict-polarity` 直接拒绝）。
3. **全局 + 空间分块（8 象限）一致性校验**：
   - 将重叠体切为 $2\times 2\times 2 = 8$ 个空间象限，剔除近空象限（方差 $< 0.15\times$ 中位方差），计算有效象限的相关系数中位数 $r_{\text{oct,med}}$ 与通过比例 $p_{\text{oct}}$（$r_{\text{oct}} \ge 0.15$ 的象限占比）。
   - **接受硬阈值**：
     - $r_{\text{global}} \ge 0.25$
     - $r_{\text{oct,med}} \ge 0.18$ 且 $p_{\text{oct}} \ge 0.50$（彻底封死“单颗金标巧合对齐”或“局部拼接错误”！）
4. **平移对照峰锐度校验（Shift-Control Sharpness / PSR）**：
   - 在 $G_C$ 上额外抽样 26 个平移对照偏移（$\Delta \in \{-6, 0, +6\}^3 \setminus \{\mathbf{0}\}$ 粗体素，约 $\ge 45\text{–}90\text{ nm}$ 位移），计算对照组均值 $\mu_{\text{shift}}$ 与标准差 $\sigma_{\text{shift}}$ 以及最大值 $r_{\text{shift,max}}$。
   - 要求：
     - $r_{\text{global}} - r_{\text{shift,max}} \ge 0.12$
     - $Z_{\text{align}} = \frac{r_{\text{global}} - \mu_{\text{shift}}}{\max(\sigma_{\text{shift}}, 0.02)} \ge 6.0$
- **数学证明（为什么它既不误杀真实低 SNR `bin1`，又 100% 拦截 Transplanted-Prior）**：
  - 真实 `Nav42` 实测 `bin1 ↔ bin2` 相关高达 `0.863`；哪怕是最噪的原始 `bin1` WBP，降采样 $4\times 4\times 4$ 到 `bin4` 后 64 体素平均带来 $8\times$ 幅度信噪比增益，低频结构相关仍 $> 0.45$、$Z_{\text{align}} > 20$。
  - 而 Transplanted-Prior Null（真 `Nav42 bin4/bin2` + 纯噪声 `bin1` / 相位随机化 `bin1` / 平移 $\ge 20\text{ nm}$ 的 `bin1` / 另一个断层 `Nav34` 的 `bin1`），其 $r_{\text{global}} \approx 0 \pm 0.02$、$Z_{\text{align}} < 2$，**100% 在进入膜与细丝融合前就被门禁拦截拒绝**！

---

## 4. 多体积逐级继承融合算法（膜 + 细丝）

### 4.1 膜/片状结构 3 级金字塔（`bin4 → bin2 → bin1`）—— 内存有界 + 缝隙守恒 + 窄带锐化

#### 根治现有 `bin1` OOM 缺陷的核心设计
现状 `membrane/mod.rs:895–919` 在 `bin1 (1024×1024×512)` 上把 10 Å 推理结果立刻线性上采样回 `537M` 体素，导致 `l_fine`, `l_c`, `fused`, `c_smooth` 同时吃掉 **8.6 GiB**（外加原图/标准化图共 13 GiB）。
**新设计**：引入 **统一 10 Å/px 膜融合工作网格 $M_{\text{mem}}$**（对应 `Nav42 bin1` ROI 仅为 `390×390×195 ≈ 29.6M` 体素，每张 `f32` logit 仅 **118 MB**！即使整张未裁剪 `bin1` 也不超过 `~1.1 GB`）。

#### 逐级推理与融合流程（`sheets::detect_membranes_multiscale`）
设经过第 3 节认证的有效体积栈为 $(V_4?, V_2?, V_1)$（若目标为 `bin2`，则只有 $(V_4?, V_2)$；缺省伴生体则按需用 `box_bin` 生成）：
1. **Stage M0（`bin4` 最高衬度宏观底座，$V_4$ @ ~15.25 Å/px）**：
   - 若有真 `bin4` OctaWedge 体积 $V_4$（且落在目标物理重叠区）：直接截取重叠子块并标准化，在 `bin4` 原生分辨率（`15.25 Å/px ∈ [9, 16.5]`）运行 `TmvSegNet-M`（`Pass::Copies(2)`，仅 3–5 秒，获得最完整的 Z 轴闭合与宏大连续膜拓扑），产生 `logits_b4_native`，重采样到融合网格 $M_{\text{mem}}$ 得 `L_b4`（118 MB）。
   - 若无 $V_4$ 且目标 $< 11.5\text{ Å/px}$：回退到从 $V_2$（或 $V_1$）box-bin 得到的 `15 Å/px` 推理，与现有单文件行为完全一致。
2. **Stage M1（`bin2` 中尺度查漏补缺与清晰化，$V_2$ @ ~7.63 Å/px）**：
   - 将真 `bin2` OctaWedge 体积 $V_2$（若无则用目标 $V_1$）重采样到 $M_{\text{mem}}$（`10 Å/px`），运行 `TmvSegNet-M` 得 `L_b2`（118 MB）。
   - 在 $M_{\text{mem}}$ 上调用现有经验证的 **`fuse_coarse_pyramid_ridge(&L_b2, &L_b4, M_mem, 10.0)`**！
     - **物理效果**：保留 `L_b2` 的全部清晰壁与 12–15 nm 绒毛间隙（`is_cleft_sandwiched` 6 向 2–9 nm 硬否决），同时把 `L_b4` 凭借 98 nm 感受野闭合出的 Z 轴缺失顶底膜/弱衬度连续膜，以严格法向脊线（`±2.0 nm` 薄带）嫁接进来，得到 `L_01` 与 `prom_01`，随即 `drop(L_b4)`！
3. **Stage M2（`bin1` 目标尺度高频补漏与间隙校准，$V_1$ @ ~3.81 Å/px，仅当目标为 `bin1` 时）**：
   - 将 `bin1` 目标体 $V_1$ 抗混叠重采样到 $M_{\text{mem}}$，运行 `TmvSegNet-M`（`Pass::Copies(2)` 或按 `quality` 设定）得 `L_b1`（118 MB）。
   - **细尺度补漏与否决融合（`L_01 + L_b1 → L_final` on $M_{\text{mem}}$）**：
     - **补漏（Add missed fine membranes）**：对于 `L_b1 > +0.30` 且 `L_01 <= 0.0` 的体素，若其在 `V_1` 自身的局域 3D Hessian 片状度（`σ = 1.6, 2.8 nm`）超过背景中位数 `1.5×` 且非孤立噪点，则直接采纳 `L_final = L_b1`（把 `bin1` 新分辨出的薄膜/微突起补进来）。
     - **间隙保护（Fine cleft veto）**：对于仅来自 `L_b4` 提升（`prom_01 == true` 且 `L_b2 <= 0`）的体素，若 `L_b1 < -1.2` 且在 `L_b1` 中满足 `is_cleft_sandwiched`，则撤销该粗尺度提升（避免 `bin4` 粘连 `bin1` 已清晰分开的双层膜间隙）。
     - **稳健合成**：对重叠正区域取 `L_final = L_01.max(L_b1)`，随即 `drop(L_b2); drop(L_b1)`！
   - 在 $M_{\text{mem}}$ 上执行**一次** `recover_sheet_geodesic(&L_final, M_mem, 10.0, 0.0, -0.75, 6.0, 1.5)` 并并入未否决的 `prom_01`，做 3D 最小体积连通域清理（`MIN_NM3`），得紧凑的 10 Å 膜掩膜 `mask_mem`（仅 30 MB `bool`）与 `L_final`（118 MB `f32`）。
4. **Stage M3（流式 `bin1` 窄带边缘锐化 — 彻底杜绝 4×4×4 马赛克吞噬 F-actin！）**：
   - 将 `(mask_mem, L_final)` 映射回目标原生网格 `N`（`bin1` 为 `1024×1024×512`）：
   - 按 **32 层 Z-slab 流式并行处理**（每批工作集 `< 64 MB`）：
     - 内部核心区（`L_final(p) > +0.60` 且属于保留连通域）：直接设为 `true`。
     - 外部背景区（`L_final(p) < -0.40` 或距 `mask_mem` $> 2.5\text{ nm}$）：直接设为 `false`。
     - **±2.5 nm 边界过渡壳层**（`L_final(p) ∈ [-0.40, +0.60]`）：采样目标 `V_1` 在轻微平滑（$\sigma = 1.0\text{ nm}$）后的局部标准化正向密度 $I_1(p)$：
       $$M_{\text{fine}}(p) = \big(L_{\text{final}}(p) + 0.25 \cdot \operatorname{clamp}(I_1(p) - 0.5,\; -1.5,\; +1.5) > 0\big) \land \text{near\_kept\_comp}(p)$$
     - 这样，膜掩膜在 `bin1` 上既继承了 `bin4` 的完整 Z-闭合与 `bin2` 的高信噪比，又沿着 `bin1` 的真实 3.81 Å 脂双层边缘精确收边，**绝不向外肥大吞掉紧邻膜内侧 8–10 nm 的 F-actin 细丝**！
5. **目标体可信度与防幻觉守门（Target-Anchored Credibility Gate）**：
   - 与现有 `sheets.rs:281–335` 一致，**必须在目标体 `pos_std_vol` 自身上**计算种子区 Hessian 片状度富集比 `sheetness_ratio`（以及前景占比 `frac ∈ [0.0003, 0.35]`）。若目标 `bin1` 是纯噪声，即使有外部伴生体（已被第 3 节拦截，这是第二道纵深防御），也会触发 fallback 到 `detect_hessian_sheets` 并输出 **0 体素**！
   - 若未安装 `TmvSegNet-M` 或处于 `Resin` 模式，则对纯数学 `detect_hessian_sheets` 采用完全同构的 `M_mem` 三尺度片状度最大响应 + 窄带收边融合。

### 4.2 细丝/F-actin 3 级多体积金字塔（`bin4 → bin2 → bin1`）

将当前 `rods.rs:2573–2760` 从“单文件内部 `box_bin`”升级为“**认证多体积物理槽位驱动**”，同时保持零死区与 0-FP 严谨性：

#### 统一跨尺度数据接口（`FilamentScaleInputs`）
```rust
pub struct ScaleVolumeView<'a> {
    /// Foreground-positive, robust median/MAD standardized volume in its OWN scale calibration.
    pub pos_std: Cow<'a, [f32]>,
    pub affine: VolumeAffine,
    pub origin: ScaleSourceKind, // ExternalOctaWedge | InternalBoxBin
    pub alignment_ncc: Option<f32>,
}
pub struct FilamentPyramidInputs<'a> {
    pub target: ScaleVolumeView<'a>,          // always present (bin1 or bin2 or bin4)
    pub mid_bin2: Option<ScaleVolumeView<'a>>, // true bin2 OctaWedge (when target is bin1)
    pub coarse_bin4: Option<ScaleVolumeView<'a>>, // true bin4 OctaWedge (when target is bin1 or bin2)
}
```
**关键归一化原则**：各尺度体积独立做自己的 `robust_median_mad` + `4.5 * tanh(z / 4.5)` 软限幅与 `block_quantile_whitened_dog_3d` 白化——因此 `bin4` Wiener、`bin2` Wiener 与 `bin1` rawHF 之间即使灰度增益/对比度/滤波带宽不同，其白化后的方向 Z-score 统计量也天然在同一零均值单位方差标尺下！

#### 三级级联执行流（当目标为 `bin1 ≤ 6.0 Å/px`；目标为 `bin2` 时自动执行 L0+L1）
1. **L0（`bin4` ~15.25 Å/px 宏观主干发现）**：
   - 输入：优先使用经第 3 节认证并裁切到目标物理重叠盒的 **真 `bin4` OctaWedge 体积**；无则回退 `box_bin_volume(L1_vol, 2)`。
   - 膜排除掩膜：将目标 3 级融合膜掩膜 `sheet_mask`（精确在物理坐标系下按 `VolumeAffine` 投影到 `L0` 网格，**注意：用紧凑收边后的膜掩膜，不额外膨胀 2 粗体素吃掉微绒毛内腔！**）作为 `c_excl`。
   - 运行 `build_classical_v5_evidence` + `trace_filament_polylines` → 输出 `coarse_trunks`（`TrackKind::UnresolvedBundle`, `ScaleOrigin::CoarseInherited`, IDs `100_000+`），所有点立刻经 `VolumeAffine::voxel_to_world_a` 统一转为全局物理 `nm` 坐标。
2. **L1（`bin2` ~7.63 Å/px 全景单丝发现 + 束内引导劈分）**：
   - 输入：优先使用经第 3 节认证并裁切到目标物理重叠盒的 **真 `bin2` OctaWedge 体积**；无则回退 `box_bin_volume(target_bin1, base_bin)`。
   - **Pass L1a（全景 136 向 Native）**：运行完整 136 方向追踪（保留 100% 70° Arp2/3 分支与游离细胞质细丝），产出 `SingleFilament`（若输入来自外部真 `bin2` OctaWedge，标记 `scale_origin = ScaleOrigin::MidVolumeNative` 或保留 `Native` + 新增 `source_scale: "bin2_external"` 保持现有枚举向后兼容！——**强烈建议新增独立 `source_scale: ScaleVolumeSource` 字段而非破坏已有 `ScaleOrigin` 语义**）。
   - **Pass L1b（`Env_L0` 束内引导劈分）**：在 `L0` `coarse_trunks` 的 `±12 nm` 物理管状包络 `Env_L0` 内，运行 Bonferroni 校准的 `extract_coarse_prior_splits`（严格在 `L1` `verify_filt` 上通过不重叠 24 nm 分块验证），把 `bin4` 中糊成一团的微绒毛核心劈分成单根 F-actin（`ScaleOrigin::CoarsePriorSplit`）。
3. **L2（`bin1` ~3.81 Å/px 目标尺度高频补漏、细密劈分与亚纳米校准）**：
   - 覆盖区域（两类物理 ROI，均按分块上限 `<= 64M` 体素/块流式执行，防止整卷 `bin1` 内存爆炸）：
     - **ROI-A（引导束包络）**：所有 `L0 coarse_trunks ∪ L1 SingleFilament` 外扩 `±20 nm` 的包围盒（多个远距连通盒拆分为独立子盒而非合并成一个巨型全局包围盒！——**修掉当前 `rods.rs:2654` 全局单个 bbox 在分散微绒毛时几乎等于整个 `bin1` 体积的内存暗坑！**）。
     - **ROI-B（近膜皮层补漏区，可选/默认开当 `quality != Fast`）**：仅当某区域无 `L1` 轨迹但位于膜外侧/内侧 `4..28 nm` 窄带且在 `bin1` 快速局部 DoG 能量高于背景 `P95` 时，生成候选小 ROI 块，专门捕获 `bin2` 漏掉的极细皮层微丝。
   - 在每个 `bin1` 子盒上运行 `build_bin1_fine_evidence_roi`（锐利 DoG `1.5 / 2.6 nm`）：
     1. **Pass L2a（高频残差劈分与补漏 `ScaleOrigin::FineResidual`）**：调用 `extract_fine_residual_splits`（`sep_r_nm = 5.0, claim_r_nm = 5.4`），严格在 `bin1` 自身的 `verify_filt` 上做 24 nm 不重叠分块验证，把 `bin2` 仍粘在一起的 8–10 nm 双丝劈开并补出漏掉的高频短/细丝。
     2. **Pass L2b（`L1` 轨迹目标域审计 + 亚纳米居中校准）**：
        - 对每一条来自 `L1 (bin2)` 的 `SingleFilament`，在其物理路径上计算 **目标 `bin1` 实测验证分数 `target_verified_z`**（记录进 JSON 供下游 STA/Docking 过滤！）。
        - 当某采样点在 `bin1` `ridge` 场上的垂直剖面信噪比 $> 2.5\sigma$ 时，将其坐标沿横向最大偏移 $\le 1.5\text{ nm}$ 平滑吸附至 `bin1` 真实高分辨率脊峰（阻尼权重 0.5 + 曲率约束保证不锯齿）。
        - **重要反幻觉保护**：若 `L1` 来自外部 `bin2` OctaWedge，但目标 `bin1` 上 `target_verified_z` 极低（例如某段在 `bin1` 处被冰污染或缺失）：绝不静默伪造为 `FineResidual`，而在 `.tracks.json` 中如实保留 `source_scale: "mid_octawedge"` 与实测 `target_verified_z`；如果整个 `bin1` 是纯噪声，第 3 节门禁早已拒绝外部 `bin2`/`bin4`，随后内部回退在纯噪声上检出 **0 条轨迹**！
4. **ParentCoverageLedger（4 nm 弧长核算）**：
   - 保持现有 `reconcile_parent_child_coverage` 不变：把 `L0` `coarse_trunks` 与全部 `L1 + L2` 的 `SingleFilament` 对账；已被单丝覆盖的区段只计子单丝（零重复计数），仍未劈开的 $\ge 24\text{ nm}$ 连续区段显式记为 `TrackKind::UnresolvedBundle`（`ScaleOrigin::CoarseInherited`），严格排除在单丝计数与 `tmv dock` / `tmv sta` 之外。

---

## 5. CLI、桌面 UI、三层 MCP 接口与关键失效模式

### 5.1 接口契约（向后兼容 + 零配置默认开启）

#### Rust 核心配置（`autoseg/mod.rs`）
```rust
#[derive(Clone, Debug, Default)]
pub struct MultiScaleVolumeOpts {
    /// Auto-discover sibling bin4/bin2 OctaWedge volumes (default: true).
    pub auto_discover: bool,
    /// Explicit companion scale volumes (auto-slotted by calibrated apix_a).
    pub explicit_volumes: Vec<PathBuf>,
    /// Optional manual ROI offset in coarse-volume voxels `[ox, oy, oz]` (bypasses blind search, still NCC-gated).
    pub roi_offset_vox: Option<[isize; 3]>,
    /// If true, abort with error if an explicitly supplied companion fails the alignment gate (default: false -> reject & fallback).
    pub strict_alignment: bool,
}
```
在 `AutoSegOpts` 中新增 `pub multiscale: MultiScaleVolumeOpts`（`Default` 时 `auto_discover: true`）。

#### CLI（`src-tauri/src/cli.rs`）
- `tmv wedge`: 默认启用 `save_pyramid_levels = true`（可选 `--no-save-pyramid` 关闭节省 14% 磁盘）。
- `tmv autoseg <target.mrc> --out <labels.tif>`:
  - 默认自动发现伴生 `bin4/bin2` OctaWedge 体积并运行多体积金字塔。
  - 新增显式与消融开关：
    - `--pyramid-vols <path1,path2>`（或重复 `--coarse-vol <path>` / `--mid-vol <path>`）：显式指定伴生去楔体积（完美支撑 `Nav42` 6-Arm 消融！）。
    - `--no-auto-pyramid-vols`：关闭自动伴生发现（强制单文件内部 `box_bin` 对照 Arm 4！）。
    - `--roi-offset <x,y,z>`：可选手动子 ROI 偏移（仍走 NCC 门禁）。
    - `--strict-pyramid`：显式伴生体对齐门禁失败时直接非零退出（CI/自动化脚本用）。

#### 完整可审计溯源（`.autoseg.json` & `.tracks.json`）
在 `.autoseg.json` 新增 `pyramidVolumes` 块：
```json
"pyramidVolumes": {
  "mode": "multi_volume_3scale",
  "scales": {
    "coarseBin4": { "source": "external_octawedge", "path": "...", "apixA": 15.252, "offsetVox": [128,384,16], "nccGlobal": 0.78, "nccOctMed": 0.74, "zAlign": 19.4, "polarityFlipped": false },
    "midBin2":    { "source": "external_octawedge", "path": "...", "apixA": 7.626,  "offsetVox": [256,768,32], "nccGlobal": 0.86, "nccOctMed": 0.83, "zAlign": 27.1, "polarityFlipped": false },
    "fineBin1":   { "source": "target", "path": "...", "apixA": 3.813 }
  },
  "rejectedCompanions": [],
  "membraneFusionGridA": 10.0,
  "peakRssMib": 4820
}
```
在 `.tracks.json` 每条轨迹上**增量**添加 `sourceScale`（`"bin4_octawedge" | "bin2_octawedge" | "bin1_target" | "internal_box_bin"`）与 `targetVerifiedZ: Option<f32>`（100% 向后兼容）。

#### Desktop UI（`desktop.rs`, `ui/pro/figure.js`, `ui/pro/cryoet/post.js`）
- **人类零心智负担**：用户在桌面端对任意 `bin1`/`bin2` OctaWedge 结果点“一键自动分割”，后端默认 `auto_discover = true` 自动串起 `bin4 + bin2 + bin1`；进度面板与结果角标清晰展示透明徽章：
  - `多尺度金字塔：OctaWedge bin4 + bin2 + bin1`（或 `单文件自动金字塔`），鼠标悬停可看各尺度路径与对齐相关系数 $r$。
- **不堆砌手动文件选择框**：仅在“高级设置”折叠区提供开关 `使用多尺度 OctaWedge 伴生体（默认开）`，需要指定外部文件时可展开选配。

#### 3 层 MCP 设计（`src-tauri/src/mcp/`）
- **L1 (`tmv_autoseg` 默认参数)**：完全自动发现伴生多尺度 OctaWedge，返回 `pyramidVolumes` 溯源摘要，弱模型零参数即可获得最佳效果。
- **L2 (`tmv_autoseg` 进阶参数)**：暴露 `pyramid_vols: string[]`, `auto_discover_pyramid: boolean`, `roi_offset_vox: [int,int,int]`, `strict_pyramid: boolean`；`tmv_wedge` 暴露 `save_pyramid_levels: boolean`。
- **L3 (`tmv_pipeline` 底层算子)**：新增 `vol.register_scale_companion`（输入细体 + 粗体，返回精确 `offset_vox`, `ncc_global`, `ncc_oct_med`, `z_align`, `accepted`）与 `seg.fuse_membrane_logits`（供强 Agent 自定义多尺度验证或搭建自有分割工作流）。

### 5.2 至少 6 个具体失效陷阱与精确缓解方案

| # | 具体失效陷阱 | 破坏后果 | 精确缓解方案 |
|---|--------------|----------|--------------|
| **T1** | **`wedge::Check` 留出视图污染伴生体** | `train_pyramid_coarse` 在 `check: Some` 时用的是剔除高倾角视图的 `c.even/c.odd`，若直接落盘会输出缺角劣质伴生体且破坏验证隔离 | `check: Some` 时禁收集；仅在 L6703 对完整 `even/odd` 执行 `apply_physical_with_levels` 时收集并落盘 |
| **T2** | **奇数维度 `dims/2` 截断导致半体素级联漂移** | 如 `513 -> 256 -> 128` 若按比例缩放 `dims_fine / dims_coarse` 会产生跨视野累积偏移（末端错位 > 2 nm，劈裂对齐全崩） | 严禁按 `dims` 比例反推 spacing！强制执行 `VolumeAffine` 精确 `apix_c = k * apix_f` 且 `origin_a` 不变，截断仅在高索引端；单测验证奇尺寸往返误差 `< 1e-4 nm` |
| **T3** | **`bin1` 膜推理 `4 × 2.15 GiB` 内存爆炸 OOM** | 在 32 GB Mac 或未裁剪 `bin1` 上 `l_fine + l_c + fused + c_smooth` 瞬间吃爆 13–30 GB RAM 触发 OOM Kill | 全部多尺度膜 logit 融合锁定在 10 Å/px 网格 `M_mem`（~120 MB/场），映射回 `bin1` 采用 32 层 Z-slab 流式窄带锐化（< 64 MB） |
| **T4** | **分散微绒毛导致 `L2` 单一全局 ROI 退化为全 `bin1` 体** | 当前 `rods.rs:2654` 取全部轨迹的单一外接盒，若图像四角都有丝，`roi_vol` 退化为整张 `bin1`（2+ GiB + 8 分钟 CPU） | 将 `L0 ∪ L1` 轨迹按空间连通/3D 网格聚簇拆分为多个独立子 ROI 盒（每盒体素上限 `<= 64M`），按盒流式提取 `bin1` 证据 |
| **T5** | **伴生体积与目标体积密度极性相反或滤波差异过大（Wiener vs rawHF）** | 极性相反导致直接反相相关、漏检/误检；Wiener 与 rawHF 灰度方差差 5 倍破坏跨尺度阈值 | 门禁显式检测 `r_global <= -0.25` 并处理极性；膜和细丝各尺度**独立做 `robust_median_mad` + 软限幅 + 方向 PSD 白化**，彻底解耦绝对灰度标度 |
| **T6** | **粗 `bin4` 膜掩膜盲目上采样肥大，吞噬紧邻 8–10 nm 的 F-actin** | `bin4` 1 体素 = 1.52 nm，经 `box` 上采样 + 膨胀后侵占微绒毛内壁 3–5 nm，把最外圈肌动蛋白直接当成 `exclude_mask` 抹掉 | 膜融合经 10 Å `fuse_coarse_pyramid_ridge`（±2.0 nm 薄带 + 6 向缝隙否决）后再经 `bin1` 窄带边缘锐化收边；传给细丝 `L0/L1/L2` 的排除掩膜绝不额外做粗体素二次膨胀 |
| **T7** | **Transplanted-Prior 欺骗（真 `bin4/bin2` + 噪声或另一断层 `bin1`）** | 若细丝或膜盲信粗先验，会在纯噪声 `bin1` 上凭空“复印”出完整微绒毛结构（学术造假级灾难） | 双重防火墙：① 第 3 节 4 项量化对齐门禁（`r_global>=0.25`, `r_oct_med>=0.18`, `r_delta>=0.12`, `Z>=6`）直接拒绝错配伴生体；② 膜目标域 Hessian 可信度门禁 + 细丝 `bin1` 独立 `verify_filt` 验证 |

---

## 6. MVP 优先分阶段实现路线与可量化验收指标

### Phase 1 — 核心基建与配准防火墙（~550 LoC，Day 1）
- **新增 `src-tauri/src/autoseg/multiscale.rs`**：实现 `MultiScaleVolumeOpts`、`PyramidManifest` 解析、5 级自动发现器、`VolumeAffine` 精确重叠裁切、3D FFT-NCC 子 ROI 偏移恢复、以及 4 项量化防错位门禁（含极性检测与拒绝审计日志）。
- **验收单测**：
  1. 奇数尺寸 + 非零 `origin_a` 坐标往返误差 `< 1e-4 nm`；
  2. 人工裁剪未知偏移子 ROI（模拟 `Nav42` `[256, 768, 32]`）偏移恢复误差 `== 0 vox`；
  3. **Transplanted-Prior Null**（真实结构 `bin4/bin2` + 纯噪声 / 平移 20 nm / 相位打乱 `bin1`）100% 被门禁拒绝。

### Phase 2 — OctaWedge 零成本伴生输出 + 内存有界多体积膜/细丝融合（~750 LoC，Day 1–2）
- **`src-tauri/src/wedge.rs` & `tomo/pipeline.rs` & `tomo/dataset.rs` & `examples/wedge_d1.rs`**：新增 `PyramidLevelOut`、`apply_physical_with_levels`（`Check`-safe）、落盘 `*_pyr_b{2,4}.mrc` + `<primary>.pyramid.json` + `Tomogram.pyramid_companions`。
- **`src-tauri/src/membrane/mod.rs` & `autoseg/sheets.rs`**：将多尺度膜融合重构至 10 Å `M_mem` + Z-slab 流式 `bin1` 窄带锐化（支持真 `bin4 + bin2 + bin1` 与单文件回退）。
- **`src-tauri/src/autoseg/rods.rs` & `pyramid.rs` & `autoseg/mod.rs`**：接入 `FilamentPyramidInputs`，实现真 `bin4 → bin2 → bin1` 细丝多体积级联、多连通子盒 ROI 拆分、`target_verified_z` 标注与 `±1.5 nm` 脊线居中。
- **验收单测**：
  1. `bin1` 合成 3 根紧密平行 10.5 nm F-actin + 双层膜 + 13 nm 间隙：3/3 细丝全中、0 间隙桥连、0 Z-flank 双胞胎；
  2. 纯噪声 `bin1` + Transplanted-Prior Null：**0 膜体素 Flood，0 条细丝（0 FP）**；
  3. 完整 `cargo test --lib autoseg` & `membrane` 全绿。

### Phase 3 — CLI / Desktop UI / MCP 接入与 6-Arm `Nav42` 真实消融（~350 LoC，Day 2）
- **`cli.rs`, `desktop.rs`, `mcp/{legacy,router,resources}.rs`, `ui/pro/figure.js`**：贯通 CLI flags、MCP L1/L2/L3 与 UI 透明徽章。
- **6-Arm `Nav42` 消融量化验收目标**：
  - **Arm 5（True 3-Volume `bin4+bin2+bin1` OctaWedge）vs Arm 4（Single-File `bin1` `box_bin`）**：
    - 膜覆盖与 Z-连续性显著高于 Arm 4 且零间隙粘连；
    - 细丝单丝检出数与总连续长度显著优于 Arm 4 与 Arm 1（Raw `bin1` WBP 仅 4 条），并能分出 `bin2` 漏掉/粘连的 `FineResidual` 细丝；
    - `1024×1024×512` `bin1` 峰值 RSS `< 10 GiB`（较旧版 ~13+ GiB 明显下降），CPU 端总耗时较旧版不增反降或持平；
  - **Arm 6a & 6b（纯噪声 + Transplanted-Prior Null）**：**严格 0 FP**，且 `.autoseg.json` 准确记录 `rejectedCompanions` 与实测 `nccGlobal / zAlign`。
