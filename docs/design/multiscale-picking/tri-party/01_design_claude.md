# 多尺度自动挑颗粒架构设计：`bin2` 提名 · Raw 裁决

设计方：Claude Fable。目标代码基：`9088430` + `agy/denoised-picking@d65ad25`。文中所有阈值都是待 P0 标定的初值，不是实测结论。

---

## 1. 核心论点与激进简化

**论点一：增强体只输出坐标，证据只来自 Raw。**
OctaWedge/IcoSym 的 `bin2` 体只回答"哪里可能有东西"，产物是 `Proposal{p_nm, σ_nm, rot_hints, z_coarse}`，不带任何体素。颗粒是否成立，一律由 Raw / 3D-CTF 体在实测楔内、白化后的带通统计量裁决。防火墙做成类型约束：Stage 2 的入口只接受 `RawVolRef`，`RawRoi` 只能由 `RawVolRef` 构造，`PickVolRef` 进不了 `multiscale::kernel`。

**论点二：`bin1` 的价值是"Raw 域 + 频带"，不是像素数。**
对 28 nm 核糖体，验证带 `60→14 Å` 只需 `apix_eff ≈ 5.6 Å/px`。`bin1` ROI 读出后立即 Fourier-crop 到 `apix_eff = d_hi/2.5`（核糖体约 96³）。只有 6–14 nm 小目标才真正用到 `bin1` 的原生采样。这直接决定了成本可控。

**论点三：2A/2B/2C 是同一个算子的三种配置。**
唯一算子是 `RoiKernel`：读 Raw ROI → 楔掩膜 × 带通 × 局部白化 → 在局部平移和局部旋转锥内算匹配滤波 SNR → 用同一流程在空位置上做零分布标定。

| 阶段 | 配置 |
|---|---|
| 2A 验证 | 单假设检验 |
| 2B 解混 | 同一 ROI 内的 matching pursuit |
| 2C 小颗粒补充 | 模板换成楔卷积 LoG，ROI 换成生物壳层 tile |

**明确拒绝做的事：**
- 全 `bin1` 全局 6D 搜索。
- 任何全体积 `bin1` FFT 或整体分配。
- 监督式网络挑选器。
- 在增强体上做高频打分。
- 跨断层的全局 `MOST_KEPT` 上限。
- 第二套坐标约定（只复用 `autoseg/pyramid.rs`）。
- 为 2B/2C 各写一套 I/O 或 GPU 管线。

---

## 2. 架构与金字塔契约

```
.tomo.json / CLI ──► pyramid::resolve() ──► PickPyramid{proposal:PickVolRef, evidence:RawVolRef?, coarse?, labels?, series?}
                         │  8× 3D CC guard（两两绑定；失败则中止）
                         ▼
 Stage1 propose (bin2/bin4 look, RAM 内)        Tier-0 raw exclusion (d65ad25)
   Mode A: search_gpu 低通 40Å, 15–20° ─┐              │
   Mode B: 多尺度 LoG + 局部方差归一    ─┼─► ProposalSet(PhysNm) ◄┘
   Mode C: 上述 ∩ ROI shell             ─┘        │ + NullSet（分层随机空位置）
                         ▼
 RoiStream（Z-slab→Morton 排序，chunk LRU，pread）──► RoiKernel(GPU/CPU)
                         ▼
   2A verify ──► 2B deblend（触发式）──► 2C supplement（ROI tile，触发式）
                         ▼
   物理坐标全局 NMS ──► TMVSEED1 + TMVSCOR1 列 + picks.report.json(funnel)
```

### 2.1 发现规则 `pyramid::resolve`

1. `evidence` 取 `.tomo.json` 中 `domain == Raw` 且 `kind ∈ {Ctf3dWbp, Wbp}` 的最细 bin。
2. `proposal` 取 `look` 域（OctaWedge 优先于 IcoSym）。按"每直径 8–16 体素"规则选层：`bin_p = argmin |D/apix − 12|`，且 `bin_p ≥ bin_evidence`。
3. `labels` 取 `.labels.tif`，`series` 取倾角和 CTF 元数据。
4. CLI 可覆盖：`--proposal-look <mrc> --fine <mrc>`。
5. `tmv pick plan <tomo.json>`（MCP 工具 `pick.plan`）只解析不执行，打印选中的层级和降级原因。

### 2.2 坐标

内部唯一货币是 `PhysNm([f64;3])`：

- `p = origin_nm + (v + 0.5)·apix_nm`
- 层间换算：`v_f = s·(v_c + 0.5) − 0.5 + offset`
- 每层带 `LevelGeom{apix_nm, origin_nm, dims, crop_end_vox}`。奇数维 box-bin 时尾部裁剪记入 `crop_end_vox`，`origin` 不变。
- 体素索引只在 `RoiStream` 读盘和 Stage 1 出峰两处与 `PhysNm` 互转。亚体素偏移用 Fourier 相位斜坡实现，不做重采样插值。

### 2.3 降级矩阵

| 磁盘上的组合 | proposal | evidence | 行为 / `scale_origin` |
|---|---|---|---|
| bin2 OW + bin1 Raw | bin2 OW | bin1 Raw | 全流程 |
| bin4 OW + bin2 Raw | bin4 OW | bin2 Raw | 2A/2B 可用；`d_hi ≥ 2.5·apix_bin2`；2C 仅 D ≥ 10 nm |
| bin2 OW + bin2 Raw | bin2 OW | bin2 Raw | 同上，`s = 1` |
| 仅 bin1 Raw | 流式 `box_bin_volume` 生成 bin2/bin4 | bin1 Raw | proposal 在 Raw 上做，z 阈值走 Raw 标定 |
| 仅 OW，无任何 Raw | OW | 无 | 只输出 `Bin2Fallback`、`evidence=None`；`--multiscale require` 时报错 |
| 裸 `.mrc`，无 `.tomo.json` | — | — | `--multiscale auto` 等价于 `off`，走旧路径，输出与现状逐位一致 |
| Raw 未做相位翻转（`kind=Wbp`） | — | 同上 | `d_hi := max(d_hi, 1.1·√(λ·Δf_max))`（300 kV、4 µm 时约 31 Å），报告 `band_limited_by_ctf` |

---

## 3. 核心算法

### 3.1 Stage 1：高召回提名

**Mode A（`--template` / `--marks`）**
- 复用 `search_gpu`，输入换成 proposal 体。
- 模板低通到 `d_lo_p = max(40 Å, 4·apix_p)`，角步长 `Δθ = clamp(57.3°·d_lo_p/D, 10°, 20°)`。
- OctaWedge 体视为各向同性，模板不乘楔掩膜。
- 每个峰保留 top-3 且互距大于 30° 的朝向，作为 `rot_hints`。
- 阈值降到 `z_coarse ≥ 3.5`。
- 数量上限是物理堆积界 `N_max = 0.74·V_tomo/(πD³/6)`，不是 3000。被截断时写入 funnel。

**Mode B（`--auto` / `cards` / `autoseg particles`）**
- 尺度阶梯 `D_i = 8·1.3^i nm`（8 到 49 nm），取代 `SEARCH_VOXEL=16`、`LADDER` 和 `[14,20,26,32]`。
- 每个 `D_i` 在满足 `D_i/apix ∈ [8,16]` 的金字塔层上计算，总成本约为单层的 1.3 倍。
- 响应为尺度归一化 LoG：`L_i = σ_i²·∇²G_{σ_i} * V`，`σ_i = D_i/(2√3)`。
- 局部归一：`z = (L − μ_loc)/σ_loc`，窗口 `4D_i`，用 box-filter 积分图实现。这是把 `rods.rs` 的经验制度化。
- 过滤条件：Hessian 各向同性 `|λ₁|/|λ₃| ≥ 0.22`。
- 在 `(x, y, z, log σ)` 上做 4D NMS。

**Mode C**：Stage 1 结果与 ROI 求交，并且必然触发 2C。

**NullSet**：每个断层取 `N_null = max(256, N_prop/4)` 个空位置，按 Z-slab 分层随机（`seed = SHA256(selection_digest ‖ "null")`）。空位置要求离任何 proposal 至少 `1.5D`，且在 Tier-0 掩膜之外。

### 3.2 Stage 2A：Raw 局部验证

对每个 ROI（边长 `n = good_fft((D + 2r_s + 0.4D)/apix_eff)`，`r_s = max(4 nm, 1.5·apix_p)`）：

1. **Tier-0 填充**：ROI 内的金珠体素换成局部均值加同方差噪声（种子确定）。这样金珠的高频振铃不会进入验证带。
2. **频域权重**：`X_w(k) = X(k)·M(k)·B(k)/√(P(k)+ε)`。
   - `M` 是真实楔掩膜：由 `series` 的倾角和倾轴算出的二值楔，可选乘剂量权重。`M=0` 的频率不参与任何求和。
   - `B` 是 `[d_lo, d_hi]` 的余弦边带通。默认 `d_lo = min(60 Å, D/3)`，`d_hi = max(14 Å, 2.5·apix_fine)`。
   - `P` 是 slab 局部噪声谱，按 `(|k| 壳层, 仰角 4 档)` 分箱，在该 Z-slab 的 NullSet ROI 上取中位数。取中位数是为了抗拥挤区的信号污染。
   - `ε = 0.05·median(P)`，即 Tikhonov 正则。
3. **模板**：2× 过采样的模板 FT 在 GPU 上三线性 gather 得到 `T_R(k)`，再做 `T_w = T_R·M·B·C_z/√(P+ε)`。`C_z(|k|)` 是该颗粒 Z 高度上倾角平均的 `|CTF|` 包络，离焦取自 `sta::tilt` 几何。没有 `series` 时 `C_z ≡ 1`。
4. **统计量**：`s(R,t) = IFFT[conj(T_w)·X_w](t) / (‖T_w‖·σ_mask(t))`。`σ_mask` 是球形软掩膜下的 Roseman 局部标准差。球掩膜旋转不变，所以每个 ROI 只多算 2 次 FFT。
5. **搜索范围**：
   - 平移：`|t| ≤ r_s`。
   - 旋转第一轮：以每个 `rot_hint` 为中心、半角 `1.0×Δθ_coarse` 的 SO(3) 球，6° 步长，约 150 个旋转。
   - 旋转第二轮：在最佳点 ±6° 内以 `57.3°·d_hi/D`（核糖体约 3°）精修，约 33 个旋转。
   - 序贯剪枝：第一轮 `z < τ−3` 直接拒绝；只有 `z ≥ τ−1.5` 才进入第二轮。
6. **零分布标定**：NullSet 走同一搜索，得到最大值样本。按 slab 截去最高 10%（防止漏挑的真颗粒污染），拟合 Gumbel `(μ_s, β_s)`。`z_fine = (s_max − μ_s)/β_s`，经验 p 值经 Benjamini–Hochberg 控制到 `q = 0.05`（`--fdr`）。全程不做全局 `bin1` FFT。
7. **手性对照**：同一 ROI、同一搜索，用镜像模板算 `s_mirror`，取 `Δ_mirror = s_max − s_mirror`。镜像模板的径向功率谱与真模板相同。金珠、膜结和 OctaWedge 幻觉对两者响应相当，真颗粒在高频带应满足 `Δ_mirror > 0`。接受条件是 BH 通过且 `Δ_mirror ≥ 1.0 β`。否则拒绝，`reject_reason ∈ {BelowFdr, AchiralBlob, GoldOverlap, OutOfBounds}`。
8. **输出**：亚体素中心（三维抛物线峰拟合）、精细 Euler 角、`z_fine`。

**Mode B 没有模板时的证据阶梯**（写入 `evidence_kind`）：

- `BootstrapRef`：把 `cards()` 改成"坐标来自 look，体素只从 `RawVolRef` 提取"，取每个尺度类里 `z_coarse` 最高的 15% 做 Raw 类平均。用它做模板时，验证带上限钳到 `max(25 Å, 该类 even/odd FSC=0.5 处)`。
- `HalfCorr`：有 even/odd Raw 半体时，算球掩膜内带通白化后的半体互相关。这个检验不需要参考。
- `BandEnergy`：`e = (⟨y²⟩_{r<D/2} − ⟨y²⟩_null)/σ_null`，同样用 NullSet 标定。

三者按可用性降级。`BandEnergy` 不能区分金珠，所以必须和 Tier-0 掩膜配合使用。

### 3.3 Stage 2B：拥挤簇解混

**触发条件**（任一成立，否则完全不运行）：
- Stage 1 blob 体积 `V_blob/V_D ≥ 1.6`；
- 主轴延伸大于 `1.35·D_max`；
- proposal 最近邻距离小于 `1.3D`；
- 2A 接受后，减去最佳拟合的残差图上仍有 `z ≥ τ` 的峰。

**算法**：在簇 ROI（并集包围盒加 `0.5D`，Fourier-crop 后边长不超过 192）内，对白化域做 matching pursuit：

```
r₀ = X_w; S = {}
loop: (R*,t*) = argmax s(R,t | r_k)              // 2A 同一 kernel，旋转取簇内全部 hints 的并集
      拒绝并终止 if z_fine < τ + 0.5
      拒绝该峰   if overlap(mask_{R*,t*}, S) > 0.15   // 二值化模板硬壳的体积重叠，对非球形颗粒各向异性
      ΔBIC = s*² − 7·ln(N_eff) ≤ 0 → 终止          // 7 = 3 平移 + 3 旋转 + 幅度
      a = clamp(LS 幅度, 0.5..1.5 × a_med_isolated)
      r_{k+1} = r_k − a·shift(T_w(R*), t*);  S ∪= {·}
      终止 if |S| ≥ ⌈V_cluster/(0.6·V_D)⌉
```

`N_eff` 是带内且楔内的独立 Fourier 系数个数。

**防止重复挑选**：
- 子峰与父 proposal 距离小于 `0.5·D_min` 时视为精修，替换父项（`Bin2Verified`）。否则新增为 `Bin1Deblended{parent_id}`。
- 最后在 `PhysNm` 上用同一硬壳重叠准则做全局 NMS。平局按 `(source_id, z, y, x, rot_idx)` 排序。

**无模板降级**：在 Raw ROI 上用 `σ_D` 的 LoG 做分水岭。只有当鞍点与较低峰之比不超过 0.7、且峰距不小于 `0.85D` 时才分裂，标 `evidence_kind = BlobSplit`。

### 3.4 Stage 2C：小颗粒定向补充（6–14 nm）

**触发条件**：目标 `D ≤ 14 nm`（Mode C，或 `--supplement 6:14`），且 `evidence.apix ≤ D/8`。

**ROI 构成**：

`ROI = (S_bio ∪ S_resid) \ E`

- `S_bio`：`labels` 的膜符号距离在 `[−5, +25] nm` 内，或丝状体走廊 `±20 nm`。由 `obj.dist` 在 bin4 上算出，三线性上采样成 tile 级位图。
- `S_resid`（没有 labels 时）：bin2 局部方差 `z > 1` 的样品内 tile。
- `E`（排除区）：Tier-0 金珠膨胀 4 nm；已接受的大颗粒硬壳膨胀 `0.6·D_small`；膜芯 `|d| < 3 nm`。

**体积预算**：ROI 不超过 `bin1` 体素的 15%（`--supplement-roi-frac`）。超出时按 `S_bio` 优先裁剪，并写入报告。绝不静默丢弃。

**检测器**（160³ tile，halo 24，同一 `RoiStream`）：
- 核为 `K_i(k) = LoG_{σ_i}(k)·M(k)·B(k)/√(P+ε)`，即楔卷积后的 blob 匹配滤波，天然容许 Z 向拉长。`D_i ∈ {6, 8, 10.5, 14} nm`。
- 响应除以窗口 `5D_i` 的局部标准差。
- 膜否决：Hessian 平板度 `|λ₂|/|λ₁| < 0.35` 时拒绝。
- 金珠否决：半径 3 nm 内 Raw 密度低于 `med − 6·MAD` 时拒绝。

**假阳性控制**：
- 对极性取反的同一 tile 跑同一检测器。噪声对称，蛋白极性固定，因此 `FDR(τ) ≈ N_inv(τ)/N_fwd(τ)`。取使该值不超过 0.10 的最小 `τ`。
- 这只是噪声假阳性的下界估计，膜和 Fresnel 条纹不对称，所以必须与上面的两个否决叠加。
- 有 even/odd 半体时追加一致性要求：两半各自 `z ≥ τ/√2`，且峰位相差小于 `0.3D`。

**Mode A 的小目标**：把 LoG 核换成模板 kernel，在 ROI tile 内做受限的局部搜索（15° 全球面），再对通过者做 2A 精修。输出 `Bin1SmallSupplement`。

---

## 4. 内存有界的流式执行引擎

**`RoiStream`（`roi_stream.rs`）**

- 对 `bin1` 不用 `mmap`，避免 RSS 和页缓存不可控。用 `FileExt::read_exact_at`（即 `pread`）。
- 偏移量：`1024 + nsymbt + ((z·ny + y)·nx + x)·bpp`。支持 mode 0/1/2/6/12。
- Linux 上设 `posix_fadvise(POSIX_FADV_RANDOM)`，macOS 上设 `fcntl(F_RDAHEAD, 0)`。
- chunk 网格为 `512×512×64`（f32 时 67 MB）。行段占比小于 25% 时逐行 `pread`，否则整带读入后裁剪。
- `ChunkLru` 预算 1.5 GB，可由 `--ms-ram-gb` 调整。
- 调度：所有请求（proposal、null、tile）先按 Z-slab（厚度等于 ROI 边长）分桶，桶内按 XY Morton 码排序。相邻 ROI 的 chunk 命中率目标不低于 70%。
- 4 个 I/O 线程通过 `crossbeam` 有界通道（容量 64）向 GPU 批次施加背压。
- 压缩 MRC 或 TIFF 作为 evidence 时不支持，降级到下一可用 Raw 层并写入报告。

**`RoiKernel`（`kernel.rs`，Burn/CubeCL）**

1. 上传 `B` 个原始 ROI（f32），rFFT，Fourier-crop 到 `n_eff³`，乘权重得 `X_w`。
2. 每批 32 个旋转：模板 gather → 乘共轭 → IFFT → 在 `|t| ≤ r_s` 内 argmax。只回传 `(s, t, rot_idx)`。
3. `VramBudget` 按 `--ms-vram-gb`（默认 6）自动缩放 `B` 和旋转批大小。OOM 时批大小减半并重试一次，再失败就走 CPU 路径（`rayon` + `rustfft`），结果容差 1e-4。
4. 同一设备、同一批序下结果逐位确定。argmax 平局取最小线性索引。

**预算核算**（4096²×600 `bin1`，10988 量级）：

| 项目 | 估算 |
|---|---|
| RAM | chunk LRU 1.5 GB + ROI 队列 64×192³×4 B ≈ 1.8 GB + 位图和表 < 0.3 GB，合计约 3.6 GB，低于 4 GB 上限 |
| VRAM | 16×192³ 复数 ≈ 0.9 GB + 32×96³ 复数 ≈ 0.23 GB + 模板 2× 过采样 < 0.3 GB，远低于 6 GB |
| 计算量 | 约 7500 个 ROI × 约 190 个旋转（剪枝后均值约 110）≈ 8×10⁵ 次 96³ IFFT |

墙钟时间是推算，3090 上预计几分钟，需 P0 实测。

---

## 5. 陷阱与缓解

1. **无模板运行没有高分辨参考**。用 3.2 的证据阶梯。`BootstrapRef` 只由 Raw 构建，带宽钳到 25 Å 以上。每颗粒记录 `evidence_kind`，UI 默认只对 `TemplateBand` 和 `BootstrapRef` 显示 FDR。
2. **半体素漂移**。8× CC 守卫只能分辨约 8 个细体素，查不出 0.5 体素的约定错误。增加 `geometry_drift` 自检：统计 2A 接受颗粒的 `Δt = p_fine − p_coarse`。任一轴 `|median| > 0.35·apix_p` 且符号一致率大于 80% 时，在 `picks.report.json` 标 `FAIL` 并返回非零退出码。CI 里用已知坐标的 phantom，对奇数维 + `crop_end_vox` 做往返测试，容差 1e-6 体素。
3. **CTF 和离焦随 Z 变化**。Z 高度相差 100 nm 就会移动 14 Å 附近的 CTF 零点。`C_z` 按颗粒 Z 计算，量化到 20 nm 一档并缓存。未相位翻转的 Raw 走降级矩阵末行钳带。`handedness` 取自 `.tomo.json`。P0 加离焦符号翻转的 phantom 测试：符号错了 `z_fine` 必须显著下降。
4. **把一个细长或非对称复合体拆成两个**。靠三样东西防：各向异性硬壳重叠准则、ΔBIC 终止、幅度钳制。`BlobSplit` 路径另加鞍点比和 `0.85D` 距离门槛。验收用 15×20 nm 圆柱 phantom，过分裂率不超过 2%。
5. **只有 OctaWedge、没有 Raw**。输出 `Bin2Fallback`、`evidence=None`，`TMVSEED1` 照常写出。`StaEvidence` 缺失时，沿用 `d65ad25` 的行为拒绝进入半图。
6. **跨断层分数漂移**。下游阈值的单位是按断层、按 slab 的 `z_fine`/BH-q，不是原始 CC。删除全局 `MOST_KEPT`。每个断层的 funnel 记录：`proposed → tier0_masked → verified → deblended(+) → supplemented(+) → nms → emitted`，以及各 `reject_reason` 的计数。
7. **噪声谱被信号污染**（细胞拥挤区）。`P(k)` 取 NullSet 的中位数而不是均值，并加 Tikhonov。NullSet 有效样本不足 64 个时合并相邻 slab，并记录 `psd_pooled`。
8. **粗朝向提示错误**（低分辨伪对称）。保留 top-3 hints。三个都落在 `[τ−1.5, τ)` 的边界候选，再做一次全球面 12° 补搜，预算不超过候选数的 10%。
9. **零分布被漏挑的真颗粒污染**。Gumbel 拟合前截去最高 10%，用中位数和 MAD 估计。若 NullSet 的 BH 通过率大于 5%，报告 `null_contaminated`，并自动把这些位置回灌为 proposal。
10. **挑选偏置（Einstein-from-noise）**。`verify_band_hi_A` 写入 provenance。STA 初始参考的低通必须不细于 `max(40 Å, 2×verify_band_hi)`。高于验证带的分辨率声明才不受挑选偏置影响，报告里要注明。
11. **HDD/NAS 上随机读抖动**。测得 chunk 读延迟 p95 大于 200 ms 时，自动切换成纯 Z 顺序的 slab 扫描，并加大 chunk Z 厚度。
12. **衬度极性**。在 `pyramid::resolve` 阶段用 Tier-0 金珠的符号（金珠必为高密度）判定并统一极性。没有金珠时，取 Stage 1 最高 5% 响应的符号，写入报告。

---

## 6. 模块、集成、路线与消融

### 6.1 模块布局

```
src-tauri/src/sta/multiscale/
  mod.rs          // run(plan) 编排；MsConfig；与 sta::input 的 RawVolRef/PickVolRef 对接
  pyramid.rs      // resolve() → PickPyramid；降级矩阵；CC guard 调用
  geom.rs         // PhysNm, LevelGeom；复用 autoseg::pyramid 契约
  propose.rs      // Mode A/B/C 的 Stage 1；NullSet
  roi_stream.rs   // ChunkLru, pread, Z-slab/Morton 调度
  weights.rs      // wedge mask M, band B, PSD P, CTF 包络 C_z
  kernel.rs       // RoiKernel（GPU + CPU 参考实现）
  verify.rs / deblend.rs / supplement.rs
  null.rs         // Gumbel/BH、镜像对照、极性反转 FDR
  provenance.rs   // ScaleOrigin, EvidenceKind, RejectReason
  report.rs       // picks.report.json funnel 扩展
```

单一 `RoiKernel` 让 2A/2B/2C 内聚在同一概念下，所以文件按职责切分，不按阶段复制管线。

### 6.2 集成

**CLI**
```
tmv sta --multiscale auto|off|require
        [--proposal-look P] [--fine F]
        [--verify-band 60:14] [--fdr 0.05]
        [--deblend auto|off] [--supplement 6:14]
        [--roi membrane:-5:25] [--ms-ram-gb 4] [--ms-vram-gb 6]
```
`tmv autoseg` 的 `particles` 类改为调用 `propose::mode_b`，加可选的 2A。

**MCP**：`pick.plan`、`pick.run`、`pick.report`。`TMS-1` 新增 `sta.seeds_multiscale(roi_obj, cfg)`。

**`TMVSEED1`**
- 坐标一律写 evidence 层的体素约定，种子记录本体不变。
- provenance 的写法取决于格式本身：我没有读到 `seeds.rs` 的扩展机制。若格式允许扩展块，写成版本化可选块 `MSPV`。若不允许，写旁车 `<seeds>.msprov.json`，用 `selection_digest` 绑定。P0 第一件事就是确认这一点。
- 字段：`scale_origin, evidence_kind, z_coarse, z_fine, delta_mirror, parent_id, verify_band_hi_A, reject_reason`。被拒者只进 report，不进 seeds。

**`TMVSCOR1`**：新增列 `z_fine, delta_mirror, origin`。桌面端阈值滑杆改拖 `z_fine`，保持零 IPC。被拒候选以灰点显示，可审计。

### 6.3 分阶段路线

| 阶段 | 内容 | 估算 LOC | 退出门槛 |
|---|---|---|---|
| P0 | `pyramid`、`geom`、`roi_stream`、CPU 版 `kernel`、phantom 生成器、漂移自检、确认 `TMVSEED1` 扩展性 | 约 2.2k | 坐标往返 1e-6 体素；53 GB 合成 `bin1` 取 5000 个 ROI 时 RSS ≤ 4 GB；`off` 路径逐位回归 |
| P1 | Mode A 的 Stage 1 + 2A（GPU）+ null/BH/镜像对照 + provenance/report + 降级矩阵 | 约 3.0k | 下表 10045 行和 phantom-28 行 |
| P2 | 2B 解混；Mode B 多尺度 LoG + 证据阶梯；`cards` 改从 Raw 提取 | 约 2.5k | 10988 行；过分裂率 ≤ 2% |
| P3 | 2C 小颗粒补充、Mode C ROI、UI/MCP、HDD 自适应 | 约 2.3k | 微绒毛和 phantom-8/14 行 |

### 6.4 消融协议

配置：
- **S0**：现行单尺度 Raw
- **S1**：仅 bin2 OW（`d65ad25` 路径）
- **M1**：S1 + 2A
- **M2**：M1 + 2B
- **M3**：M2 + 2C

| 数据集 | 指标 | 硬门槛 |
|---|---|---|
| Phantom 28 nm（含 1.05D 接触对、金珠、膜） | P/R@0.5D；中心 RMSE | M2：R ≥ 0.92，P ≥ 0.95；RMSE ≤ 0.5·apix_bin1；接触对分离率 ≥ 0.85；金珠假阳性为 0 |
| Phantom 14 / 8 nm（膜壳内） | P/R@0.5D | M3：14 nm 时 R ≥ 0.80、P ≥ 0.85；8 nm 时 R ≥ 0.60、P ≥ 0.75；M2 在 8 nm 上的 R 作为对照，预期明显更低 |
| 细长 phantom 15×20 nm | 过分裂率 | ≤ 2% |
| EMPIAR-10045（7 TS） | 颗粒数；`TS_08/09` 保留率；STA FSC₀.₁₄₃ | M1 颗粒数 ≥ S0 基线（708–1050）的 95%；`TS_08/09` 不低于 S0 的 90%；同迭代数下分辨率不劣于 S0；M1 拒绝集的子平均必须无结构 |
| EMPIAR-10988（10 TS） | 每断层颗粒数；STA 分辨率与 B-factor；重复挑选率 | M2 颗粒数 ≥ 1.15× S1；同颗粒数下分辨率不劣于 S1；NMS 后 `<0.8D` 的对为 0；各断层 `emitted/proposed` 的变异系数低于 S1 |
| `Nav42` / `Nav34` | 微绒毛内外密度比；人工抽检 200 点精度 | M3 的胞质/微绒毛过检比从 2–3× 降到 ≤ 1.3×；抽检精度 ≥ 0.8 |
| 全部数据集 | 资源 | Stage 2 墙钟 ≤ 2.5× Stage 1；RSS 增量 ≤ 4 GB（服务器 8 GB）；VRAM ≤ 8 GB；同种子两次运行 seeds 的 SHA-256 相同 |

**拒绝集审计**：对每个数据集，把 2A 拒绝的候选单独做 Raw 子平均。若出现可辨认的结构，说明 `τ` 过严或 `C_z`/极性有错，直接判 P1 不过。

### 6.5 尚未核实的假设

- `search_gpu` 已有可复用的 3D FFT kernel。
- `cards()` 内部能改造成"坐标来自 look、体素来自 Raw"。
- `TMVSEED1` 的扩展机制（见 6.2）。

三项都是按上下文包的描述推断的，需在 P0 开工时对照源码确认。