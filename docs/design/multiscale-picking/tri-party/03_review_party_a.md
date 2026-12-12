# Party A (Coordinator) Independent Adversarial Review of `02_merged_design_v1.md`

---

## 1. 总体结论

**`REVISE_BEFORE_IMPLEMENT`**

`02_merged_design_v1.md` 在核心物理方向（`bin2` 提案 + Raw 局部高频裁决、`Look.offset` 半体素修正、`TMVSEED1` 40B ABI 冻结、单 `RoiKernel` + Fourier-crop 降维）上非常扎实，但作为三方合并稿出现了明显的**算子叠加膨胀与三处数学/内存硬伤**：
1. Stage 2A 的归一化公式中 `σ_mask(t)` 对静默空冰区缺少单侧下界保护，且无剪枝地叠加三套零假设（NullSet + 保谱随机相位 + 手性镜像）会让计算量暴涨 3–4× 并引入三个互相打架的阈值；
2. Stage 2B 的“孤立/双叶单体 `P99(ΔRSS)`”在未知真实样本上存在循环标定陷阱，联合非线性平移/幅值优化算法也未收口；
3. 阶段间峰值内存账本漏算了 Stage 1 `bin2` 体与 Stage 2 ROI 队列并存，且 `H_p(k)` 逐倾角重建核在 P1 属于严重过工程化。

---

## 2. 分级缺陷清单（BLOCKER / MAJOR / MINOR）

### `[A-B1]` BLOCKER — Stage 2A 匹配滤波归一化分母在低方差空冰区产生除零尖峰，且与频域白化耦合未定义（目标：§3.3）
- **具体失效场景**：§3.3 定义 $s(R,\mathbf{t}) = \Re\langle W\hat{Y}, W H_p \hat{T}_R e^{-2\pi i\mathbf{k}\cdot\mathbf{t}}\rangle / (\|W H_p \hat{T}_R\|\cdot \sigma_{\text{mask}}(\mathbf{t}))$。存在两处实操隐患：
  1. 未指明 $\sigma_{\text{mask}}(\mathbf{t})$ 是算在**原始未白化 $Y$** 还是**白化带通后实空间 $y_w = \mathcal{F}^{-1}(W\hat{Y})$** 上。若算在原始 $Y$ 上，低频膜梯度/冰厚变化会主导 $\sigma_{\text{mask}}$，直接压垮带通信号；
  2. 即便算在 $y_w$ 上，当某空冰局部区域的白化方差偶然低于 slab 均值（如 $\sigma_{\text{mask}} = 0.35\,\sigma_{\text{null}}$）时，直接除以 $\sigma_{\text{mask}}(\mathbf{t})$ 会把纯空冰噪声峰值人为放大 $2.8\times$，污染整个 `NullSet` 尾部与真阳性判定！
- **精确修复方案**：
  1. 明确 $\sigma_{\text{mask}}(\mathbf{t})$ 必须计算在**同一白化带通楔掩膜实空间场 $y_w = \mathcal{F}^{-1}(W\hat{Y})$** 的球形软掩膜内，且以同 slab `NullSet` 的典型单位方差 $\sigma_{0,\text{slab}}$ 归一化为无量纲局部拥挤惩罚因子：
     $$\tilde{\sigma}_{\text{mask}}(\mathbf{t}) = \max\!\left(1.0,\; \frac{\sigma_{\text{mask}}(y_w; \mathbf{t})}{\sigma_{0,\text{slab}}}\right)$$
     **单侧钳制在 $\ge 1.0$**：高密度杂物/金标/膜区仍被严格惩罚（压低分数），但低方差空冰区绝不会被放大产生假尖峰！
  2. 模板掩膜必须先在实空间做软球掩膜再做 FFT 并乘 $W H_p$，分母能量 $\|W H_p \hat{T}_R\|$ 严格在同一实测楔集合 $M(\mathbf{k}) = 1$ 上求和。

### `[A-B2]` BLOCKER — Stage 2A 同时叠加三套独立零假设导致 3× 算力爆炸与三阈值冲突（目标：§3.3, §4.1）
- **具体失效场景**：§3.3 要求对每个提案同时运行：① `NullSet`（256–1024 ROI × 150 旋转）+ BH-FDR、② **同位置保谱随机相位诱饵**（每个提案再跑 150 旋转 = `+100%` 算力）、③ **手性镜像模板**（每个提案再跑 150 旋转 = `+100%` 算力）。在 EMPIAR-10988（10 TS × ~7,500 提案）上，Stage 2A 实际 IFFT 次数直接膨胀到 `2.5×–3.0×`，直接击穿 `T₂/T₁ ≤ 1.5–2.5` 墙钟目标；更糟的是，如果用户面对三个不同单位的拒绝门（BH `q=0.05` vs 诱饵 FDP `5%` vs `Δ_mirror ≥ 1.0 β`），调参和消融归因会一团乱麻。
- **精确修复方案**：
  1. **合并同位置诱饵为唯一 `DecoyTemplate`**：在模板预处理阶段只做一次自检——若 $d_{\text{hi}} \le 20\text{ Å}$ 且模板在验证带内与自身手性镜像的归一化最大互相关 `< 0.85`，则 `DecoyTemplate = Mirror(T)`（与真模板完全同谱、同质量包络，专杀金标/膜结/幻觉）；否则（对称/低分辨模板）自动退化为 `DecoyTemplate = RandomPhase(T)`（保留精确径向功率谱，确定性种子）。**绝不同时跑两套同位置诱饵！**
  2. **延后到 Round-1 剪枝之后运行诱饵**：70–80% 的明显噪声提案在 Round-1 粗锥（`z_1 < τ - 1.5`）就被直接拒绝，**只对进入 Round-2 的幸存者计算 `DecoyTemplate`**，且在最优姿态邻域内只需 ~30–60 旋转，使诱饵总开销压到 `< 15%`！

### `[A-B3]` BLOCKER — Stage 2B“孤立/双叶单体 `P99(ΔRSS)`”在未知真实样本上存在循环标定陷阱，且联合优化算法未定义（目标：§3.4）
- **具体失效场景**：
  1. §3.4 要求把拥挤簇的 $\Delta = \text{RSS}_1 - \text{RSS}_2$ 与“同尺度、同 SNR、含细长和双叶形状的已知孤立单体经同一选峰过程所得 `P99(Δ)`”比较。在真实未知细胞切片（如 10988 或微绒毛新复合物）上，程序根本不知道哪些真实颗粒是“已知孤立单体”——若直接抽 Stage 2A 最高分颗粒当孤立单体，在多聚核糖体密集区会混入双体，或因高 SNR 偏差导致门限失准；
  2. “回原始 ROI 对 $(a_1, a_2 \ge 0, \mathbf{t}_1, \mathbf{t}_2)$ 做联合最小二乘精修”未定义优化器：若把非线性平移放进通用 L-BFGS，实现复杂且极易局部震荡。
- **精确修复方案**：
  1. **零循环合成模板单体标定（Synthetic Self-Template Monomer Calibration）**：我们在每套断层图上已经同时拥有精确的当前模板 $T$（含真实非球形/双叶形状！）、精确观测传递 $H_p$、中位幅值 $a_{\text{med}}$ 和实测 slab 噪声谱 $P(\mathbf{k})$！在每套断层图启动 2B 前，用 `< 50 ms` 生成 $N = 64$ 个确定性合成孤立单体 ROI（$a_{\text{med}}\, H_p T_{R_i} + \mathcal{N}(0, P)$），跑同一套 2B 拆分逻辑，直接测得**该模板形状下精确无循环的 `P99(ΔRSS)`**！
  2. **闭式交替坐标 + 精确 NNLS**：固定 $(R_1, R_2)$，做 2 轮轻量交替微调（减除分量 $j$ 后在 `±2 vox` 内更新 $\mathbf{t}_i$），每步直接解 $k\times k$（$k \le 4$）Gram 矩阵 $G_{ij} = \langle T_{w,i}, T_{w,j}\rangle$、$b_i = \langle X_w, T_{w,i}\rangle$ 的**精确非负最小二乘（NNLS，耗时 `< 2 µs`）**！确定、快速、零超参、可证明收敛。

### `[A-M1]` MAJOR — Stage 2A 逐倾角精确重建核 `H_p(k)` 在 P1 属于高风险过度设计（目标：§3.3）
- **具体失效场景**：不同重构器（`tmv tomo` 3D-CTF WBP、3 轮 SART、外部 IMOD/AreTomo）的插值核和径向滤波器各有差异；在 P1 就试图从 `.tomo.json` 重建逐体素精确插值核 $g_j(\mathbf{k})$ 会卡死开发周期，且面对外部工具重构的 raw MRC 毫无意义。
- **精确修复方案**：P1 采用**解析实测楔 + 倾角离散投影支持（可选）+ Z 量化 CTF 包络 `C_z`** 两档模型：
  - 有倾转角列表与 CTF 参数：单轴精确缺楔掩膜 $M(\mathbf{k}; \theta_{\min}, \theta_{\max}, \text{tilt\_axis})$ × 剂量权重 × 20 nm 分档 `C_z(|k|)`；
  - 无 CTF 参数或未翻相 WBP：自动限带至第一 CTF 零点。将逐倾角精确插值核 $g_j(\mathbf{k})$ 推迟到 P3 作为可选增强。

### `[A-M2]` MAJOR — `RoiStream` 与 Stage 1 共享内存账本存在隐性超限风险（目标：§4.1）
- **具体失效场景**：在 16 GB unified-memory Mac 上，如果 Stage 1 读入的 `bin2` OctaWedge 卷（`2048×2048×400` f32 = `6.7 GB`）未在进入 Stage 2 前显式释放，或者 `RoiStream` 同时持有 `1.5 GB` `ChunkLru` + `64×192³×4 B = 1.8 GB` 队列 + GPU 统一内存缓冲 `1.5 GB`，总增量直接冲上 `11 GB` 导致 macOS 剧烈 swap 甚至 OOM。
- **精确修复方案**：
  1. **硬阶段生命周期屏障**：Stage 1 完成后、Stage 2 `RoiStream` 初始化前，必须显式 `drop()` 全部 Stage 1 整卷数组（只保留 `< 50 MB` 的 `ProposalSet` + 压缩位图 Tier-0 掩膜）；
  2. 收缩并发在途 ROI 队列上限为 `B_queue = 16`（Fourier-crop 后的 `n_eff <= 96` 占 `< 64 MB`，未 crop 原始块在读线程内随读随 crop，绝不在通道里囤积 `64×192³` 未裁切大块！）。

### `[A-M3]` MAJOR — Stage 2C 膜法向 1D 层状减除在微绒毛尖端/窄缝/高曲率囊泡处会产生假残差峰（目标：§3.5）
- **具体失效场景**：`Nav42` 微绒毛尖端曲率半径仅 ~40–50 nm，且相邻微绒毛胞外窄缝仅 25–30 nm 宽，距离场 $d(\mathbf{x})$ 在中轴线（medial axis）存在梯度奇点（$|\nabla d| < 0.8$）。若用整 tile 共享的 1D 膜剖面 $b(d)$ 去减除，双层膜在高曲率弯折处和窄缝中轴处必然留下尖锐正残差，被 6–8 nm LoG 当成一排“膜尖小颗粒”。
- **精确修复方案**：
  1. 1D 剖面 $b(d)$ 按局部切面块估计，且仅对平滑膜区（$|\nabla d| \ge 0.85$ 且局部主曲率 $|\kappa| \le 1/25\text{ nm}^{-1}$）执行层状减除；
  2. 在高曲率奇点/中轴区自动回退为 `|d| < 2.5 nm` 膜芯软抑制 + 更高 Hessian 平板否决门限，并在 `Nav42` 微绒毛尖端设专门负对照审计区。

### `[A-M4]` MAJOR — `d65ad25` 并入 `eb5e64c` 的代码漂移与接口归并盲区（目标：§5.1）
- **具体失效场景**：`agy/denoised-picking@d65ad25` 改动了 `cli.rs`、`sta/project.rs`、`sta/search.rs`、`sta/search_gpu.rs`、`sta/circled.rs` 等 14 个文件，而 `eb5e64c` 在此之后又合入了 `157ad05`、`1b41308`（`sta/seeds.rs`, `sta/selection`, `script/`）与 `0f40695`。若 P0 未规划好精准迁移边界，第一天就会陷在 merge conflict 和回退风险里。
- **精确修复方案**：P0 明确采用“**模块化搬运 + 最小侵入接线**”：优先将 `d65ad25` 中高度自包含的 `sta/input.rs`、`sta/exclusion.rs` 以及 `search.rs`/`search_gpu.rs` 的 Tikhonov 白化与 per-tile 去均值补丁移植到 `eb5e64c`，先跑通全量现有测试（22 Rust/MCP + 7 UI + `denoised-picking` 单测），再建 `sta::multiscale`。

### `[A-m1]` MINOR — 无模板 `BootstrapRef` 带宽与 `Δ_mirror` 交互需显式写死（目标：§3.3）
- **问题**：无模板 `cards` 产出的初模通常只有 `25–35 Å` 分辨率，不可触发 `Δ_mirror` 且需要自动降权到 `BootstrapRef + HalfCorr`。
- **修复**：在 `VerifyConfig` 构造期硬编码规则：`if d_hi > 20.0 { enable_mirror_decoy = false }`；对 `BootstrapRef` 强制跑成员半集 FSC 并将 `d_hi = max(25.0, fsc_0p5_a)`。

---

## 3. 过度设计与裁剪审计（Scope Cut Audit）

以下 4 项是从三方合并中渗入的过度复杂组件，**强烈建议裁剪或推迟到 P3 之后**：
1. **砍掉 P1 里的逐倾角插值核精确重放 `g_j(k)`**：改用解析单轴缺失楔 + 20 nm 分档 `C_z`，省去 ~600 行高脆性代码且兼容任意外部重构软件；
2. **砍掉 P1 里的“多 slab 断点续跑事务引擎（`runs/<run_id>/shards` + `sync_all` + manifest 锁）”**：一次 10-TS 挑颗粒在 3090 上总共几分钟，做成轻量幂等写出 `<out>/multiscale/picks.report.json` + 原子写最终 `TMVSEED1`/`decisions.ndjson` 即可，断点续跑完全没有必要塞进 P0/P1；
3. **砍掉同时运行三套零假设**：合并为 `1` 套分层背景 `NullSet` + `1` 套 Round-2 幸存者同位置 `DecoyTemplate`（手性优先、对称退化随机相位）；
4. **砍掉 `ChunkLru` 内部 4 线程 `crossbeam` 复杂背压框架的 P0 过度抽象**：P0/P1 直接用单线程有序 Z-Slab 预读 + Rayon 批处理（SSD 顺序读远快于计算瓶颈），等 P2 实测 I/O 占比 `> 20%` 再加双缓冲异步预取线程。

---

## 4. Day-1 实现阻塞盲区

1. **`search_gpu.rs` 的 FFT 接口粒度**：现行 `search_gpu.rs` 是针对 `TILE = 64` 全局滑窗写的，并不直接暴露批量 `B × L³` 局部 ROI rFFT + 旋转模板 gather；P0/P1 必须先写清晰、比特级可验证的 **CPU Rayon + `rustfft`（或现有 `spa::fourier`）`RoiKernel` 黄金参考实现**，GPU 批加速在 P1b/P2 作为同接口 drop-in 后端接入并以 `< 1e-4` 误差验收。
2. **MRC 轴序 `MAPC/MAPR/MAPS` 与 `tomo::output` 读写对齐**：需在 Day 1 核实 `src-tauri/src/formats/mrc.rs` 与 `tomo/pipeline.rs` 的轴序/mode/endian 处理，直接复用现有 MRC 头解析而非重写一套解析器。
3. **真实 `bin1` 数据的 `3D-CTF` 状态检测**：`amax` 上已有 EMPIAR-10045/10988 的 `.tomo.json` 可能还未记录 `phase_flipped: true` 字段（旧版生成）；必须同时支持 CLI 显式 `--ctf-flipped auto|true|false` 避免误限带到 `31 Å` 导致消融失真。

---

## 5. 最值得保留的核心设计（Top 3）

1. **编译期 Raw 防火墙 + `bin1` ROI Fourier-Crop 降维（`d_hi / 2.5`）**：既守死了 Gold-Standard 零偏置底线，又把 28 nm 大颗粒的 `bin1` 计算量压低一个数量级，是整个方案能落地且跑快的基石。
2. **`Look.offset` 中心索引陷阱修正 + 运行时 `geometry_drift` 残差自检**：提前拦住了最隐蔽、最致命的跨尺度半体素静默漂移 Bug。
3. **冻结 `TMVSEED1` 40B ABI + 旁车 `decisions.ndjson` + P1 拒绝集 Raw 子平均审计门**：不破坏已有桌面/STA 生态，同时用“拒绝集不能出结构”这一极其诚实的物理测试直接堵死假阴性阈值漂移。
