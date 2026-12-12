# 审计结论：`OctaWedge -> AutoSeg` 多体金字塔 v2

> 说明：以下全部基于贴出的代码片段静态推演，未运行；依赖未贴出代码的判断已标"待确认"。

## 1. 总体结论：REVISE_BEFORE_IMPLEMENT

1. v2 对缺陷 #3（tilt-axis FP）的修法在数学上打不中病灶：`6a` 相位随机化保留了完全相同的 3D PSD 却是 0 FP，说明这 4 条 FP 来自相位相干、非平稳的结构。任何由 `s_eff_blk` 推出的 per-direction SD 都只是把阈值抬高几个百分点。
2. `build_bundle_continuation_prior` 的球形 stamp 会越过膜，把 `min_verified_z` 从 6.40 降到 5.55，位置正好是 FP 所在的胞外间隙，方向正好与 tilt-axis 同向。v2 因此可能放大 #3。
3. bin1 的 wrap-around（#4）和静默降采样（#2）都只修了一半，全体积物化直接违反 4 GB RSS 不变量。

## 2. 分级缺陷清单

### BLOCKER

**B1｜"1-DOF zero-mean null" 不成立，Stouffer 独立性在条纹方向失效**（`rods.rs:2051-2079, 2208-2232, 2329-2374, 1665-1667, 2040`）

- **方向双重使用（待确认）**：`dir1` 是同一 `filt_med` 上 136 方向的 argmax。`direction_locked_z` 又沿这个 argmax 方向在 `verify_filt` 上取线积分。若 `verify_med` 就是 `filt_med`（docstring `:118` 如此暗示），null 均值大于 0。
- **recenter 选择偏置**：`:2213-2225` 在 15 个候选点里取 `ridge` 最大者。L1 的 `ridge = 0.5*fine_dog + 0.5*verify_fine`（`:1666`），bin1 的 `ridge = verify_filt.clone()`（`:2040`）。也就是在被检验的场上先取 max 再检验。
- **块间相关**：`verified_z = Σbz/√n`（`:2371`）假设块独立，而条纹沿 Y 的相关长度远大于 24 nm。
- **反例**：设每块偏置 μ=0.9、块间相关 ρ=0.3、n=4。null 均值为 0.9×√4=1.8，SD 为 √(1+3×0.3)=1.38。此时 6.40 的门槛只相当于 (6.4−1.8)/1.38≈3.3σ。四条 FP 的 vz 为 6.43–6.52，与此吻合。
- **`verify_sd_for_dir` 修不了**：它只校准单块的边缘方差，且 `sd.max(0.85*base)`（`:167`）只需 Y 向 SD 抬高 2% 就能"修好"这 4 条，这是过拟合。
- **修复**：
  - (a) 验证场与选向、recenter 解耦：recenter 只用 `fine_dog`，验证在未偏移的 `pred` 上采样。
  - (b) 用整条线长的解析 SD 代替分块 Stouffer。
  - (c) 加局部同向经验 null，用下半分布估尺度，避免束内邻丝抬高尺度造成自抑制。

```rust
// (b) 全长线 SD：taps 覆盖整条 arc，协方差自动计入
let sd_l = analytical_line_sd(&ev.s_eff, ev.blk_dims, ev.apix_nm, tr_u, arc_nm, 2.0);
// (c) 局部同向对照：K=48 条同 u、同长度、横向随机偏移 12..80 nm 的平行线
let (med, p16) = quantiles(&ctrl_z, 0.50, 0.16);
let scale = (med - p16).max(1.0);
if (line_mean / sd_l - med) / scale < cfg.min_verified_z { continue; }
```

**B2｜continuation prior 的包络越膜，guided split 降阈值正中 #3**（`pyramid.rs:330-360, 382-419, 454-459`）

- 膜检查只测中心线体素 `qidx`（`:413-417`）。stamp 半径为 `ext_r=11.9 nm`，主体半径 14 nm。
- **反例**：
  1. 微绒毛最外层 actin 距膜约 6 nm，膜掩膜厚约 5 nm。
  2. `stamp_track_body` 半径 14 nm，所以 `env_mask` 伸到膜外 14−6−5=3 nm。
  3. 相邻两根微绒毛从两侧夹击，约 20 nm 的胞外间隙大部分被覆盖。
  4. `split_excl` 只排除膜体素本身。间隙内 `dir_field` 沿微绒毛轴，约等于 Y，即 tilt axis，±18° 的 cone 全部通过。
  5. 门槛按 6.40−0.85 计为 5.55，原来 6.43–6.52 的 FP 余量扩大到约 0.9σ。
- `transplanted_env` null 是各向同性噪声，测不到这个问题。
- **修复**：stamp 时做视线遮挡测试。

```rust
// stamp_point 内，写入 env_mask[idx] 之前
let los_clear = (1..=4).all(|k| {
    let f = k as f32 / 5.0;
    let s = [vox[0] + f * (xx as f32 - vox[0]),
             vox[1] + f * (yy as f32 - vox[1]),
             vox[2] + f * (zz as f32 - vox[2])];
    !excl_mask[(s[2].round() as usize * ny + s[1].round() as usize) * nx + s[0].round() as usize]
});
if !los_clear || excl_mask[idx] { continue; }
```

需要把 `excl_mask` 传进闭包。轴向延伸的步长同时从 3 nm 改为不超过 0.5 voxel（见 M3）。

**B3｜`analytical_verify_dir_sds` 的频率抽样重新引入 wrap-around；Z 轴块仍小于线长**（`rods.rs:994-1001, 484-497`）

- `step=4` 且 `bx=128` 时，只取每第 4 个频点，等价于把自相关按 128/4=32 voxel 周期化。在 0.6 nm/px 下周期是 19.2 nm，小于 24 nm 的 tap 跨度。
- **推演**：lag 为 20 nm 的 tap 对有两组，(−12,+8) 和 (−8,+12)。它们混叠到 0.8 nm，相关系数约 0.9。方差增加约 2×2×0.9/49=0.073，独立基线约 1/7=0.143，即方差 +50%、SD +22%。z 被系统性压低，5.50 的门槛等效于约 6.7。"0 FineResidual" 会继续出现。
- `step` 只按 `bx` 决定，却同样用于 `by` 和 `bz`。当 `bz=64` 时周期只有 16 voxel，即 9.6 nm。
- `pick_blk` 逐轴选块。候选 ROI 由 `pyramid.rs:1476-1477` 给出，`half_z=22 nm`，即 117 vox@3.813，换到 6 Å 约 74，于是 `bz=64`，即 38.4 nm，小于 56–64 nm 的线长。XY 向 201 vox 换算后是 127.7，取整落在 127 还是 128 是临界的；贴边被 clamp 的 ROI 必然小于 128，回落到 `bx=64`。
- **修复**：
  - 去掉频率抽样。7 tap × 136 方向 × 128³ 的量可以先按 `k·u` 预分箱，或把 `s_eff` 做 IFFT 得到自相关后直接查 lag。
  - `half_z_nm` 提到 40 nm 以上，XY 提到 44 nm 以上。
  - `pick_blk` 改为断言 `b*apix >= 1.15*l_nm`，不满足时对 ROI 做 mirror-pad 或返回 `None` 并记 warning。不能静默继续。

**B4｜RSS 与静默降采样**（`rods.rs:3377-3378, 3398, 3201, 3255`；`pyramid.rs:572-584`）

- **全体积物化**：1536×1536×320 的 `raw_t` 是 3.0 GB，`standardize_pos_std_scale` 的输出又是 3.0 GB，`want_mt` 时 `l1_raw_dark` 再加 3.0 GB，`Vec<bool>` 掩膜 5 份各 0.75 GB。第一个 tile 开始前就超过 10 GB，而不变量是 4 GB。
- **tile 内克隆**：`split_ev` 克隆了 `ridge` 和 `verify_filt`，并新建全零的 `dir2`（每体素 12 B）。fine 网格 56M 体素时，`ev`、`split_ev`、prior、claim 缓冲合计约 6 GB。
- **tile 尺寸没算 overlap**：3×3 的中间 tile 是 616×616×320。
  - medium 网格为 408²×212=35.4M，距 36M 上限只有 1.7%。体积换成 1600² 就是 37.8M，会静默降采样。
  - fine 网格 @9.5 Å 为 494.5²×257=62.8M，超过 56M（前提是 `m_fine` 仍按 9.5 Å / 56M 上限，待确认）。这样 9 个 tile 里有 5 个 fine 网格被静默放粗，4 个角 tile 不变，各 tile 分辨率和阈值不一致。
- **修复**：
  - 逐 tile 调 `read_box_xyz`，标准化直接用已传入的 `target_med_sd`。
  - 掩膜改 bitset；`dir1`/`dir2` 存 `u8` 码本索引；`split_ev` 用借用视图。
  - `n_tiles` 循环递增，直到含 overlap 的 medium 和 fine 都不超上限。
  - tile 内加硬断言：

```rust
anyhow::ensure!((med_apix_a[0] / 11.5 - 1.0).abs() < 0.01, "silent grid degrade");
```

### MAJOR

**M1｜stitch 把"3 点接触"当成同一条丝**（`pyramid.rs:1181-1211`）

- **反例**：A 沿 x 从 0 到 200，y=0。B 为 y=0.4(x−100)，x 从 −60 到 260，夹角 21.8°，cos=0.928，过了 0.92 的门槛。
  1. 交点附近 |y|≤4.5 的范围约 22 nm，`hit_cnt≈8`，`ov_nm=200`，判定通过。
  2. prefix 取 B 在 x<−1.5 的一段（y 从 −64 到 −40.6），直接接到 A 的起点 (0,0) 前面，产生 40 nm 的横向跳变。suffix 同理。
  3. B 的本体被 `used[j]=true` 删除。`verified_z` 取 max，没有重新验证。
- 束内两条丝只要并拢 7.5 nm，也会整条丢失一条，直接损害 shaft recall。
- **修复**：只允许端区对接。

```rust
let junction_ok = |end: [f32; 3]| b_pts.iter().any(|&p| norm3(sub3(p, end)) <= sep_r_nm);
let frac = hit_cnt as f32 / b_pts.len() as f32;
if !(frac >= 0.5 || (extended && (junction_ok(a_first) || junction_ok(a_last)))) { continue; }
```

并要求 B 的命中点都落在 A 末端 40 nm 内、接缝处切向点积不低于 0.95。合并后重算 `verified_z`。

**M2｜各 tile 独立校准**（`rods.rs:3255, 3297`）

- `p_bg`、`shell_med`、`g_sphere` 的 MAD、`verify_dir_sds` 都是每个 tile 自己估的。同一根丝在重叠区的 z 两边不同，冰多的 tile 和胞质多的 tile 增益不同，会出现缝依赖的截断。
- prior 只用本 tile 的 native 轨迹，邻 tile 强轨迹的延伸锥看不到。
- **修复**：全局抽样估一次 `WhiteningModel { p_bg, shell_med, dir_sds }` 传入各 tile。分两遍：全部 native 完成并 stitch 后，再用全局 native 跑 split。加一个 tile 原点平移 37 vox 的不变性测试。

**M3｜膜与细丝耦合**（`rods.rs:1563-1570, 2063-2073, 2238`；`pyramid.rs:404`）

- `excl_fine` 是点采样，从 7.6 Å 到 9.5 Å 会在薄膜或斜膜上漏洞。tracer 每 2.5 nm 只测一个最近体素，prior 每 3 nm 测一次，都可能跨过膜。
- `direction_locked_z` 的 ±12 nm tap 不避开 `excl`。膜在 DoG 里是强正脊，贴膜或终止于膜的线会被抬高 z。
- **修复**：分两张掩膜。`excl_seed` 保持现在的紧掩膜，`excl_wall` 用 any-pool 生成，专用于穿越测试，按不超过 0.5 voxel 的子步检查。`direction_locked_z` 里落在 `excl` 上的 tap 跳过，不计入 `cnt`。

**M4｜SD 所在网格与实际使用的场不一致**（`rods.rs:1602, 1134, 1033-1044`）

- 解析 SD 在 medium 网格、tanh 之前算出。实际验证用的是 trilinear 上采样并经过 tanh 的 `verify_fine`，方差随亚体素相位变化。
- `clamp(0.30,1.15)`、`med.clamp(0.42,0.92)`、`:1012` 的常数回退 0.55 都会静默掩盖标定失败。
- `:140` 的 `!= 136` 在码本改动后会静默退回标量 SD。
- **修复**：在最终 `verify_filt` 上做一次经验校正，对非 `excl` 的随机线求 MAD，与解析值比。偏差超过 10% 报 warning。clamp 改成断言。

**M5｜膜的可信度门循环论证**（`sheets.rs:547-588`）

- logits 和 sheetness 都来自同一个 target 体。任何与暗脊相关的掩膜都能让 `ratio>=1.05`。
- `6d` 的安全完全取决于网络阳性率是否低于 0.03%。
- **修复**：`ratio` 与同一 `W` 网格的 `phase_randomize_3d` surrogate 上的 ratio 对比，再加连通域的物理面积下限。

### MINOR

- **m1**（`rods.rs:1395`）：`z_vert` 用 `dir_sds[best_k]` 归一，应该用 Z 方向那一项。
- **m2**（`rods.rs:2115-2123`）：seed NMS 只沿 `w1` 做。补上 `w2` 方向 ±2.4 nm，否则"0 Z-flank duplicates"在 missing-wedge 拉长下不稳。
- **m3**（`rods.rs:531-534`）：`block_starts` 抽稀后可能丢掉 `dim-b` 那一块。
- **m4**（`rods.rs:3172` 注释）：tiling 触发线是 42M，上限是 36M。36–42M 之间仍会静默放粗约 5%。
- **m5**（`rods.rs:3283`）：`verified_on_bin: Some(2)` 写死，synth b=4 时是错的。
- **m6**（`pyramid.rs:1149-1153`）：base 的 AABB 在 j 循环里重复计算，应外提。
- **m7**（`register.rs:59-60, 101-117`）：`z_cols` 是整份拷贝。零填充到 pow2 且不加窗，surrogate 的 PSD 被 box-sinc 卷积。
- **m8**（`rods.rs:1618, 2219-2269`）：ridge 混合了两个量纲不同的场，却用绝对阈值 0.12/0.45/0.28/0.38。

## 3. 过度设计与裁剪审计

- **`neural_primary` / Hybrid 分支、`TMV_ROD_CFAR`**：没有 null 覆盖的死路径。发版前删除，或用 `cfg(feature)` 隔离。
- **四级串联 nuisance gate 加 fine gate**（`rods.rs:1371-1447, 1608-1652`）：十几个魔数相乘压低 recall。shaft 的 DoG p95 与冰相同（1.79 对 1.83），逐体素门槛在这里没有统计功效。建议保留 4-subsegment 和 sphere 两项，其余降级为记录特征，决策交给全长线统计。
- **`stitch` 的 3-pass 贪心**：改成端点对端点的匹配，或"seed 落在哪个 core 就归哪个 tile"。
- **`audit_and_refine_l1_track_on_l2`、candidate boxes、`FineResidual`**：B3 修好并且 bin1 null 直方图标定之前，建议先关掉，只发 L0+L1。
- **prior 的轴向延伸（45 nm）**：B2 修好前设 `axial_ext_nm=0`。

## 4. Day-1 实现阻塞盲区

- **坐标约定未定义**：`vox_to_nm` / `nm_to_vox` 是否带 +0.5。若按角点处理，bin4 到 bin2 有 0.38 nm 的系统偏移。`project_excl_mask_world` 用的是中心约定。需要跨三个网格的往返单元测试。
- **未贴出、需确认的接口**：`verify_med` 是否等于 `filt_med`；`work_grid_dims` 的取整和返回的 apix；`trans_offsets` 的距离；`p_bg` 用的分位数。
- **null 的盲区**：`6a`–`6d` 都是平稳高斯，测不到条纹。建议新增：
  - `6e`：局部 128³ 块内相位随机化，保留非平稳 PSD。
  - `6f`：点源卷积 wedge PSF 的合成条纹。
  - `6g`：real 数据加跨膜 prior。
- **基准缺口**：要输出 `verify_dir_sds[Y]/median`；胞外冰上 `direction_locked_z` 和 `verified_z` 的经验直方图；逐阶段的峰值 RSS。
- **generality 疑点**：`t_cur[2]>0.78` 和 chord 0.72 的硬拒（`rods.rs:2258, 2320`）会丢掉所有与 XY 面夹角超过 46° 的丝。需要在文档里声明这是 wedge 约束，并由 tilt 范围参数化。

## 5. 最值得保留的核心设计（Top 3）

1. **`FilamentEvidenceField` 加不相交物理块验证**：证据与追踪解耦的方向是对的。只需把 null 改成全长线解析 SD 加局部经验对照。
2. **`resolve_and_register` 作为唯一构造器，加 G1–G6 和 `6a`–`6d` null 套件**：补上条纹类 null 后，就是完整的安全边界。
3. **不膨胀的物理最近邻 `excl` 投影加 `3.5·tanh` 软饱和**：保住了贴膜的外圈 actin，也挡住金珠和膜边劫持线积分。再配上 `excl_wall` 双掩膜即可。