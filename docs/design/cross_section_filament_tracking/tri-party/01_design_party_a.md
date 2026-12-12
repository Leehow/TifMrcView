# Party A 独立架构设计：基于粗定位主轴与法向连续切片持久注意力的三维 F-actin 追踪架构（CSPAT）

## 1. 核心论点与架构边界

### 1.1 最锋利的工程与物理洞见
当前 Cryo-ET F-actin 追踪（包括 `Classical v5.2` 局部 3D 脊线追踪与 `TmvSegNet-F v2` 3D U-Net）在微绒毛核心束与低信噪比区域普遍出现“断断续续”和“密排丝粘连”，其根本矛盾在于**各向同性 3D 局部算子的尺度耦合悖论**：
- F-actin 在**横截面方向**尺度极细（单丝直径 `~7 nm`，微绒毛 fimbrin 交联六方密排中心距仅 `11–13 nm`），横向滤波半径一旦 `> 4 nm` 就会把相邻单丝糊成一团；
- 但在**纵向纤维轴方向**，F-actin 具有极长持续长度（`L_p ≈ 10 μm`）同时叠加 **~36 nm 半螺距双螺旋交叉（crossover）周期调制**（表观宽度在 `4.5–7.0 nm` 周期起伏），单点或 `±3 nm` 局部 3D 滤波在低信噪比谷值与螺旋交叉节点处必然断线。

**核心解耦论点（Cross-Sectional Persistence-Attention Tracking, CSPAT）**：
利用粗尺度定位先解出局部纤维/丝束的 3D 主轴方向 `ê(s)`，将三维体数据沿 `ê(s)` 重采样为一系列正交二维横截面电影 `I(k, u, v)`（`Δs ≈ 3.0 nm`），彻底把**纵向大尺度积分（18–36 nm，跨过完整半螺距，SNR 提升 `3×–4×`）**与**横向超高分辨分离（2.5–3.5 nm 椭圆 PSF 匹配滤波，精准切开 11–13 nm 密排丝点）**数学解耦。三维断裂纤维分割由此转化为**带双向持久注意力的 2D+t 多目标追踪（MOT）**，最后精确反投影拼回连续 3D 单丝骨架。

### 1.2 明确拒绝做什么（防过度设计与防幻觉红线）
1. **明确拒绝迭代自反馈注意力回路**（如 `I^{(m+1)} = I^{(0)} + α·Smooth(ReLU(I^{(m)}))`）：在相关噪声（Wiener `rx1 ≈ 0.90`）下，非线性整流叠加反馈会引发正反馈自激，必然攻破 `null42/null34 == 0` 铁律。
2. **明确拒绝在 Phase 0–2 引入端到端学习型 2D+t Transformer/RNN 检测器**：Step 2 已实证神经模型在有限标注下会学到“高密丝束纹理捷径”而在低信噪比单丝（`Nav34`）塌陷。核心算法坚持**纯物理零权重、可解析证明零假设稳定性**。
3. **明确拒绝全局硬编码 `YZ(x)` 扫描或全 189M 体素盲扫**：实测 `Nav42` 仅 `28%` 丝满足 `|t_x|>0.7`，`DS-10002` 仅 `16%`。必须支持任意 3D 方向，且只在粗定位活跃走廊/候选带内重采样以控死 CPU 耗时。
4. **明确拒绝用注意力和滑行插值污染 `STA / tmv dock`**：所有因螺旋节点或低 SNR 滑行补全的点必须严格打标为 `PointProv::Bridged`（绝不冒充 `PointProv::Detected`）。

---

## 2. 系统整体架构与模块契约

### 2.1 端到端数据流架构

```text
Raw/Dewedged 3D Volume V (apix_a) + Membrane/Lumen Mask (Pillar 2) + Coarse bin4 Field (Pillar 0)
  │
  ▼  [Stage 1: 3D Block-Quantile Directional Whitening (复用 rods.rs)]
  ├── V_verify : 原始白化 DoG 场 (2.0/3.2 nm, 绝不参与注意力反馈，专供最终零假设检验!)
  ├── V_raw_w  : 白化后带通前体数据 (用于 2D 横截面各向异性椭圆 PSF 匹配滤波)
  │
  ▼  [Stage 2: Dual-Mode Coarse Localization & Frame Builder (xsec_frame.rs)]
  ├── Mode A [Bundle Corridor Mode]: Pillar 2 管状腔体 (Inside) 或 Coarse bin4 高向列序区域 (S_nem >= 0.55)
  │     └── 拟合平滑 3D 中心线 c(s) -> 无扭转 Bishop 平行输运标架 (ê(s), û(s), v̂(s)), v̂ 对齐投影 Z 轴
  └── Mode B [Sparse 3-View Cone Mode]: 各向同性网状区 (如 DS-10002), 仅在 coarse_active 稀疏掩膜内
        └── 按主轴三分锥归属 |t_x| / |t_y| / |t_z| 分别切 YZ(x) / XZ(y) / XY(z) 稀疏切片
  │
  ▼  [Stage 3: 2D Anisotropic Cross-Section + Bidirectional Persistence Attention (xsec_attn.rs)]
  ├── 每帧 k 计算 2D 缺失楔椭圆 PSF 匹配滤波 D_k(u, v) (剔除膜掩膜 M_excl)
  ├── 单次前向 F_k(u, v) + 后向 B_k(u, v) 对称截断持久累加 (τ_p = 18 nm -> 双向覆盖 36 nm 半螺距)
  ├── 双侧几何持久注意力 α_k(u, v) = σ((min(F_k, B_k) - μ_0)/s_0)  (单次无反馈，端点骤降、中段稳锁!)
  └── 调制响应 E_k(u, v) = D_k(u, v) + β · α_k(u, v) · 0.5(F_k + B_k)
  │
  ▼  [Stage 4: 2D Multi-Strand Kalman-Hungarian-RTS Tracker (xsec_track.rs)]
  ├── 椭圆 2D NMS 提亚像素点 (r_u=6.5 nm, r_v=6.5 nm < 11 nm 间距，绝不压邻丝)
  ├── 马氏距离门控 + Jonker-Volgenant Hungarian 帧间匹配 (d_M² <= 9.0, 防密排束 ID 交换)
  ├── 注意力门控短距滑行 Coasting (仅当 α_k >= 0.35 且连断 <= 36 nm, 严格标为 PointProv::Bridged)
  └── RTS 后向平滑 + 物理刚度三次 B-Spline (消去逐帧贪心追噪锯齿!)
  │
  ▼  [Stage 5: 3D Back-Projection, Null-Calibrated Verification & Fusion (xsec_fuse.rs)]
  ├── p_3d(k) = c(s_k) + u_k û(s_k) + v_k v̂(s_k)
  ├── 在未加注意力的平滑 B-Spline 轨道上用 V_verify 做严格三关验收 (Z_disj + 侧向诱饵 + 正块占比)
  ├── 复用 Pillar 1 (bridge.rs) 做残留断口 1-DOF 圆弧接续
  └── 与 Classical v5.2 轨道做 3D 管状去重融合 -> 输出标准 TrackGraphV2 (.tracks.json + .labels.tif)
```

### 2.2 Rust 模块与接口契约（无缝接入现有 `src-tauri/src/autoseg/`）
- 新增子模块 `src-tauri/src/autoseg/xsec/`：
  - `frame.rs`：`struct CrossSectionCorridor { id, origin_samples: Vec<[f32; 3]>, t: Vec<[f32; 3]>, u: Vec<[f32; 3]>, v: Vec<[f32; 3]>, ds_nm: f32, du_nm: f32, nu: usize, nv: usize, z_elong: f32 }`
  - `attention.rs`：纯 Rayon 并行的 2D 椭圆 DoG + 前后向持久注意力计算（按 corridor 并发，单 corridor 仅 `~3–15 MB` 内存，极度缓存友好）
  - `tracker.rs`：2D 状态空间 Kalman + Hungarian + RTS 平滑器，输出 `Vec<XSecTrack>`（逐点携带 `PointProv::Detected | PointProv::Bridged`）
  - `fuse.rs`：3D 反投影、刚度样条化、`V_verify` 零假设验收、与 `rods.rs` 3D 轨道的 Hausdorff/重叠去重融合
- CLI 与 MCP L3 接入（零破坏向后兼容）：
  - CLI：`tmv autoseg --filament-xsec auto|corridor|multiview|off`（Phase 0–1 阶段默认 `off`，盲测胜出后切 `auto`）
  - MCP L3 新增两个可组合底层算子：`geom.bundle_frames`（输出走廊标架与横截面切片栈供 Agent/UI 可视化检查）与 `seg.xsec_track`（输入体数据+标架输出 `TrackGraphV2`）。

---

## 3. 核心算法、数学公式与零幻觉正确性证明

### 3.1 无扭转 Bishop 平行输运与缺失楔 Z 轴投影
给定粗定位中心线采样点 `c_0, ..., c_{S-1}`（间隔 `Δs = 3.0 nm`），切向量 `ê_k = normalize(c_{k+1} - c_{k-1})`：
1. **初始标架**：把全局断层 Z 轴 `ẑ = (0, 0, 1)` 投影到初始截面 `v_0 = normalize(ẑ - (ẑ·ê_0)ê_0)`（若 `|ẑ·ê_0| > 0.95` 则取 `ŷ`），`û_0 = v̂_0 × ê_0`。
2. **Bishop 平行输运**：第 `k-1 -> k` 步计算最小角旋转 `R_k` 将 `ê_{k-1}` 旋到 `ê_k`（当 `ê_{k-1}·ê_k > 1 - 1e-6` 取单位阵），令 `û_k = R_k û_{k-1}`，`v̂_k = ê_k × û_k`。**不变量**：相邻帧截面坐标旋转角严格为 `0`（彻底消除 Frenet 标架在直段拐点处的 180° 翻转导致多目标 ID 全体错乱！）。
3. **动态椭圆 PSF 参数**：在每帧截面上，缺失楔拉长方向在截面内的投影向量为 `p_z(k) = [ẑ·û_k, ẑ·v̂_k]^T`。实测 3D 体数据自身 Z/XY 自相关长度比 `e_z = clip(L_z / L_xy, 1.0, 2.2)`（无须人工输入倾转角；去楔良好如 `Nav42` 自动测得 `e_z ≈ 1.35`，原始 WBP 如 `DS-10002` 自动测得 `e_z ≈ 1.85`）。截面 2D 协方差矩阵：
   $$\Sigma_{\text{in}}(k) = \sigma_1^2 I_2 + \sigma_1^2 (e_z^2 - 1) p_z p_z^T, \quad \Sigma_{\text{out}}(k) = \sigma_2^2 I_2 + \sigma_2^2 (e_z^2 - 1) p_z p_z^T$$
   取 `σ_1 = 2.2 nm`（匹配 7 nm 丝核），`σ_2 = 4.6 nm`（负旁瓣半径恰好落在 `~6 nm`，专门在 `11–13 nm` 间距的相邻六方密排丝之间刻出深谷！），2D 截面匹配滤波响应：
   $$D_k(u, v) = \frac{1}{\hat{\sigma}_{D,k}} \left( G_{\Sigma_{\text{in}}} * I_k - G_{\Sigma_{\text{out}}} * I_k \right)$$
   其中 `\hat{\sigma}_{D,k}` 取当前帧截面非膜区域 MAD，消除 Z 深度衬度梯度。

### 3.2 双向非反馈持久注意力（Persistence Attention）与零幻觉证明
为消除“36 nm 螺旋交叉点断线”同时绝对杜绝相关噪声自激：
1. **对称零均值裁剪**：`ψ(z) = clip(z, -2.5, 4.0)`（**绝不用 ReLU**！在对称零均值噪声下 `E[ψ(D)] = 0`，避免正偏置累积）。
2. **前向与后向局部容摆持久累加**（单次扫描，零迭代）：
   $$F_k(u,v) = (1-\lambda)\psi(D_k(u,v)) + \lambda \max_{\|\delta\| \le r_w} \left[ F_{k-1}(u-\delta_u, v-\delta_v) - \gamma \|\delta\|^2 \right]$$
   $$B_k(u,v) = (1-\lambda)\psi(D_k(u,v)) + \lambda \max_{\|\delta\| \le r_w} \left[ B_{k+1}(u-\delta_u, v-\delta_v) - \gamma \|\delta\|^2 \right]$$
   参数物理锚定：
   - 衰减因子 `λ = exp(-Δs / τ_p)`，取 `τ_p = 18.0 nm`（前后向合并有效积分窗口 `2τ_p = 36 nm`，精准对应 **1 个 F-actin 半螺距**！）；
   - 单步最大横移 `r_w = 2.0 nm`（Corridor 模式，允许约 `34°` 相对走廊倾角 + `~1.5 nm` 螺旋微摆；3-View 模式取 `r_w = 3.8 nm` 以覆盖 `55°` 主轴锥），二次曲率罚 `γ = 0.08 nm⁻²`。
3. **双侧最小持久门控（Anti-Overshoot & Anti-Noise Magic）**：
   $$\alpha_k(u,v) = \sigma\!\left(\frac{\min(F_k(u,v), B_k(u,v)) - \mu_0}{s_0}\right), \quad E_k(u,v) = D_k(u,v) + \beta \alpha_k(u,v)\cdot \frac{F_k+B_k}{2}$$
   - **螺旋交叉点（中段）**：左右两侧均连续存在，`F_k` 与 `B_k` 同高 -> `min(F_k, B_k)` 保持高位 -> 注意力稳锁横跨断口；
   - **真实丝端点**：单侧中断使 `min(F_k, B_k) -> 0` -> 注意力瞬间归零，**天然阻止虚假滑行越界**！

**零幻觉数学证明与防选择偏差（Selection-Bias）闭环**：
- **陷阱分析**：上述 `max_{‖δ‖≤r_w}` 动态规划算子在纯噪声中存在“极值选择偏置”（每步从邻域 9–25 个像素里挑最大噪声点，导致路径平均得分存在正偏移 `b_sel > 0`）。若直接用 `E_k` 或追踪点序列均值验收，`null42`（`rx1=0.90`）必出假阳性！
- **两道绝对防线（解耦提案与验收）**：
  1. **防线 A（物理刚度样条投影破坏贪心追噪）**：追踪器输出的离散折线 `(s_k, u_k, v_k)` 在进入统计验收前，先拟合一条**高刚度惩罚三次平滑样条**（截止波长 `λ_c = 30 nm`，对应 F-actin 物理曲率下界 `R ≥ 25 nm`）。在真实丝上，点列围绕平滑中心线摆幅 `≤ 1.5 nm`，投影到样条后依然精准落在 7 nm 丝核内；在纯噪声中，`max` 算子是靠高频 `3–6 nm` 锯齿乱跳去蹭亮噪点，一旦拉直成 `30 nm` 平滑样条，采样点立刻掉出噪声局部峰，期望值退回 `0`！
  2. **防线 B（独立原始白化场 `V_verify` 三关零假设验收）**：沿刚度平滑样条 `Γ_smooth` 直接采样**完全未经注意力与 `max` 处理的原始白化 3D DoG 场 `V_verify`**，并强制同时通过：
     - (i) **不交分块零假设 Z 分数**：按 `12 nm` 不重叠分块计算 `Z_disj(Γ_smooth) = (Σ b_m) / (√M · σ_blk) ≥ 5.4`（细尺度）/ `4.8`（粗尺度），其中 `σ_blk` 直接由 3D 实测自相关核给出（与 `rods.rs` 相同，已验证对 `rx1=0.90` 零假设严格守恒）；
     - (ii) **正块连续占比门控**：`≥ 68%` 的 `12 nm` 分块满足 `b_m > 0`，且连续低信号缺口长度 `≤ 36 nm`；
     - (iii) **同走廊侧向平行诱饵对比**：将 `Γ_smooth` 在截面内侧向平移 `±14–22 nm`（避开膜和已检出丝）构造 `K=6` 条诱饵轨道，要求 `Z_disj(Γ_smooth) - median(Z_decoy) ≥ 3.8`。
  - **结论**：因为最终验收统计量完全在**平滑固定几何曲线 + 原始无反馈白化场 `V_verify`** 上评估，注意力与 `max` 仅负责“找回本来就存在但局部断开的真丝”，绝无可能凭空放大纯噪声，从数学机理保证 `null42 == 0, null34 == 0`！

### 3.3 密排 20 丝核心的 2D 状态空间追踪与防换号（ID-Swap Prevention）
- **2D 亚像素提峰**：在 `E_k(u, v)` 上执行 `r_nms = 6.5 nm` 2D 局部极大值抑制（严格小于六方密排 `11–13 nm` 间距，绝不把相邻两根丝合并！），要求 `E_k ≥ e_cand` 且避开膜掩膜 `M_excl`，二次曲面拟合亚像素坐标 `(u_i, v_i)`。
- **4 维状态 Kalman 滤波**：状态 `x_k = [u, v, v_u, v_v]^T`（`v_u = du/ds, v_v = dv/ds`），状态转移带速度阻尼 `v_k = 0.80 v_{k-1}`（防止滑行时速度飘逸射出微绒毛），过程噪声明确建模螺旋摆动 `σ_pos = 1.2 nm / step`。
- **帧间指派**：以马氏距离 `d_M² ≤ 9.0` 且物理距离 `√((Δu)² + (Δv/e_z)²) ≤ 4.8 nm`（严格 `< 5.5 nm`，即最小丝间距的一半！）做硬门控，用 Jonker-Volgenant Hungarian 求解全局最小代价匹配，杜绝密排平行丝交叉换号。
- **滑行（Coasting）与溯源打标**：
  - 匹配成功且原始截面响应 `D_k(u_i, v_i) ≥ 1.2` -> `PointProv::Detected`；
  - 匹配缺失但 `α_k(û, v̂) ≥ 0.35` 且连续滑行 `≤ 36 nm`（且总滑行占比 `< 28%`）-> Kalman 预测推进并打标 `PointProv::Bridged`；
  - 一旦 `α_k < 0.35` 或连续滑行超限，立即终止轨道并回裁末尾全部连续 `Bridged` 尾巴（绝不留悬空假尾！）；
  - 轨道结束后跑 **RTS 后向平滑器**消除前向滤波滞后，进入 Stage 5 刚度样条 + `V_verify` 验收。

---

## 4. 关键失效场景、边界陷阱与逃生舱（6 大实测暗坑）

1. **陷阱 1：截面垂直方向存在膜双层切线伪点（微绒毛内壁紧贴外围 F-actin，距离仅 ~8–10 nm）**
   - *场景*：如果膜掩膜膨胀过宽（如 `> 5 nm`），会吃掉贴膜最外圈的 F-actin；如果膜掩膜漏检一小段，膜壁在横截面里会形成高对比度弧线被误判为多个紧密排列的丝点。
   - *缓解*：横截面内仅做 **紧致 `2.5 nm` 膜核屏蔽**，并在 2D 截面峰检测时加一道**局部 2D Hessian 斑点性判据（blobness `λ_2 / λ_1 ≥ 0.25`）**——F-actin 截面是紧凑圆/椭圆斑点（两特征值同号且接近），而漏检膜截面是细长条带（`λ_2 / λ_1 ≈ 0`），直接把残留膜弧一刀切干净且不伤贴膜真丝！
2. **陷阱 2：高倾角纤维穿越走廊截面（相对走廊主轴偏角 `> 45°`，例如微绒毛根部终端网 terminal web 横向交联丝）**
   - *场景*：横向丝在 `YZ` 截面上呈拉长条纹而非圆点，导致 Corridor 模式漏检或沿膜乱跳。
   - *缓解*：Corridor 模式显式限定速度上界 `‖v‖ ≤ 0.70`（约 `35°` 锥角），专门负责微绒毛主束；超出该锥角的横向/网状丝由 **Mode B 稀疏 3-View + Classical v5.2 3D 融合** 完整兜底，各管各的锥区，互不干扰。
3. **陷阱 3：两根平行丝在缺失楔 Z 方向正上下叠放（`Δu ≈ 0, Δv_z ≈ 11 nm`）**
   - *场景*：`Nav34`（`15.25 Å/px`）上 `11 nm` 仅 `7.2 px`，叠加 Z 拉伸后容易融合成一个竖长斑点。
   - *缓解*：用实测 `e_z` 构造椭圆 DoG 匹配滤波，且在 `v` 轴做 1D 二阶导曲率裂峰（仅当 Z 轴向出现双谷夹峰或 FWHM `> 1.75 × PSF_z` 时做 2-Gaussian 峰分裂）；若确实低于瑞利分辨率极限，诚实保持为 `UnresolvedBundle`（严禁硬劈出伪丝）。
4. **陷阱 4：微绒毛弯曲/分叉处 Bishop 标架走廊截断或重叠**
   - *场景*：微绒毛基部汇入细胞顶膜时腔体突然变宽，PCA 单轴拟合被胞质带偏。
   - *缓解*：用 Pillar 2 `geom.tube_lumen` 3D 距离变换（EDT）的局域半径过滤走廊段——仅在管腔半径 `r_lumen ∈ [25, 85] nm` 且局部纵横比 `≥ 2.5` 的管状区拟合 Bishop 中心线，超过 `85 nm` 的开阔胞质区自动切回 Mode B 稀疏 3-View，防止中心线被胞质拖歪。
5. **陷阱 5：单根丝在 3-View 锥界（如 `|t_x| ≈ |t_y| ≈ 0.707`）反复横跳导致两视图各切一半**
   - *场景*：45° 丝在 `YZ` 和 `XZ` 视图都被追踪到，造成重复计数或在中点被截断。
   - *缓解*：3-View 允许 `±10°` 滞回重叠追踪（不硬切边界），到 Stage 5 统一在 3D 空间按管状中心线距离（`≤ 5.5 nm` 重叠率 `≥ 55%`）做 **Global 3D Track NMS**，保留 `Z_disj` 更高、长度更完整的胜出轨道（并尝试用 `bridge.rs` 接续互补端）。
6. **陷阱 6：大体积内存与耗时失控（`DS-10002 00012` 为 `189M` 体素）**
   - *场景*：若对 `500×928×928` 全图做三视图高密度 2D 滤波和 DP，耗时将突破 180s。
   - *缓解*：Mode A 走廊总体积不到全图 `5%`（`< 1s`）；Mode B 严格只在 `V_verify` 粗网格块最大响应 `> 2.0` 的稀疏活跃 `64³` tile 内运行（跳空 `> 80%` 空白冰层），且 `F_k/B_k` 采用单线程每走廊、Rayon 跨走廊/跨 tile 并行，总新增耗时控制在 `Nav34 ≤ 6 s`、`Nav42 ≤ 12 s`、`DS-10002 ≤ 25 s`。

---

## 5. 多视图 / AI Agent 协同与可观测性设计

1. **视觉自检电影导出（为人类与 Agent 同步调试）**：支持一键导出任意走廊的横截面 QC 拼接图（左：原始 `YZ`/法向切片；中：椭圆 DoG + 持久注意力热力图 `α_k`；右：彩色 ID 编号的 2D 追踪点 + 轨迹拖尾），直接用肉眼核验“是不是每根黑点都被稳稳锁住、有没有换号、有没有追噪声”。
2. **MCP L3 原子化暴露**：
   - `geom.bundle_frames`：从腔体或粗特征提取 Bishop 走廊标架；
   - `seg.xsec_track`：在指定标架和参数（`tau_p_nm`, `max_coast_nm`, `r_nms_nm`）下跑连续切片追踪——如果用户样品是**微管（25 nm 直径、间距 > 30 nm）**或**肌节粗肌丝（15 nm）**，Agent 只需改 `sigma1/sigma2/r_nms/tau_p` 即可零代码适配任意直径的生物纤维！

---

## 6. MVP 优先的分阶段实现路线与硬性验收指标

| 阶段 | 核心交付 | 预估工作量 | 硬性量化验收门控（Go / No-Go） |
| :--- | :--- | :--- | :--- |
| **Phase 0：Python 快速原型 + 肉眼 QC 验证** | 独立脚本 `proto_xsec_track.py`（约 350 行），先在 `Nav42` 微绒毛走廊 + `Nav34` 腔体走廊 + `null42/null34` 跑通 Mode A（Bishop 截面 + 双向 `min(F,B)` 注意力 + Kalman/Hungarian/RTS + 刚度样条 `V_verify` 验收），导出 `YZ` 切片追踪拼接 QC 图逐帧肉眼审计 | 0.5 天 | 1. **`null42 == 0` 且 `null34 == 0`**（同默认参数零假阳性）<br>2. `Nav42` 微绒毛单丝数较基线 `116` 提升 `≥ +30%` 且中位长度 `≥ 160 nm`（基线 `130.1 nm`），裂隙 `cleft = 0`<br>3. `Nav34` 腔内 `MV` 覆盖提升 `≥ +35%` 且中位长度提升 `≥ +25%`，`U1 = 0` |
| **Phase 1：Mode B 稀疏 3-View 原型 + `DS-10002 00012` 盲测** | 扩充 3-View 稀疏锥追踪 + 3D Track NMS 融合，跑满全套 5 基准（`00012`, `Nav42`, `Nav34`, `null42`, `null34`）并肉眼核验全部 QC 图 | 0.5 天 | `DS-10002 00012` **`raw F1 ≥ 0.240`**（超越当前 `0.2210`），`skelR@3.5nm ≥ 72%`，`null42/34 == 0/0` |
| **Phase 2：原生 Rust/Rayon 移植与 `TrackGraphV2` 集成** | 实现 `src-tauri/src/autoseg/xsec/{mod,frame,attention,tracker,fuse}.rs`（约 1,100 行 Rust），接入 `autoseg` + `bridge.rs` + 严格 `PointProv::Detected/Bridged` 隔离 + Phase 0 对抗单测 | 2 天 | 1. 新增耗时：`Nav34 ≤ 8 s`、`Nav42 ≤ 15 s`、`DS-10002 ≤ 30 s`<br>2. 与 Python 原型指标一致，34+ `--release` 单测全过，`TS_041_B` 膜无回退 |
| **Phase 3：3D/Docking 升级 + MCP L3 算子 + 默认切换** | 暴露 `geom.bundle_frames` / `seg.xsec_track`，重出 `Nav42/Nav34` 3D 渲染图与 `6BNO.pdb` 原子对接（验证仅用 `Detected` 点且丝束更完整连贯），通过后将 `--filament-xsec` 默认切为 `auto` | 1 天 | 肉眼确认微绒毛 3D 核心束连续单丝根数显著增加、`6BNO` 拟合无穿膜漂移、`docs/mcp.md` 同步 |
